#include <cuda_runtime.h>
#include "json_state.cuh"

namespace json {

__device__ bool consume(Cursor& cursor, const Record& token) {
    // Only visible bytes can advance the grammar. Stops are handled separately.
    if (token.special)
        return false;

    for (uint i = 0; i < token.length; ++i) {
        if (!cursor.step(token.bytes[i]))
            return false;
    }

    return true;
}

// Compile all stack-independent mask bits once, without request data.
extern "C" __global__ void prepare(const Record* vocab, uint size, Mask* table) {
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    uint context = blockIdx.y;
    State state = {Mode(context / 2), context % 2, 0};
    Cursor cursor = {state, nullptr, 0, {}, false};
    bool accepted = id < size && consume(cursor, vocab[id]);
    Mask word = {__ballot_sync(~0u, accepted && !cursor.dynamic),
                 __ballot_sync(~0u, cursor.dynamic)};
    if (id < size && id % 32 == 0)
        table[context * words_for(size) + id / 32] = word;
}

// A request owns a persistent row until it leaves the runner. Stop tokens
// include generation-config overrides, which can differ between requests.
struct Slot {
    State& state;
    uint* markers;
    uint* stops;
    uint* stack;
    uint capacity;

    __device__ Slot(uint* base, uint words, uint stride)
        : state(*reinterpret_cast<State*>(base)), markers(base + state_words),
          stops(markers + words), stack(stops + words),
          capacity((stride - 2 * words - state_words) * 32) {}
};

__device__ bool advance(State& state, uint* stack, uint capacity, const Slot& slot,
                        const Record* vocab, uint size, uint id) {
    if (id >= size)
        return false;

    if (state.mode == Reasoning) {
        if ((slot.markers[id / 32] >> (id % 32)) & 1)
            state.mode = Root;

        return true;
    }

    if (state.mode == Stopped)
        return false;

    if ((slot.stops[id / 32] >> (id % 32)) & 1) {
        if (state.mode != Complete)
            return false;

        state.mode = Stopped;

        return true;
    }

    Cursor cursor = {state, stack, state.depth, {}, false};
    if (!consume(cursor, vocab[id]) || cursor.state.depth > capacity)
        return false;

    for (uint j = cursor.inherited; j < cursor.state.depth; ++j)
        set_frame(stack, j, cursor.is_array(j));

    state = cursor.state;

    return true;
}

__device__ void set_bits(uint* bits, const int* ids, uint count) {
    for (uint i = 0; i < count; ++i) {
        uint id = ids[i];
        bits[id / 32] |= 1u << (id % 32);
    }
}

extern "C" __global__ void admit(const Record* vocab, uint size, uint* row, uint stride,
                                 const int* data, uint markers, uint stops, uint history) {
    Slot slot(row, words_for(size), stride);

    for (uint i = threadIdx.x; i < words_for(size); i += blockDim.x) {
        slot.markers[i] = 0;
        slot.stops[i] = 0;
    }

    __syncthreads();
    if (threadIdx.x)
        return;

    slot.state = {markers ? Reasoning : Root, 0, 0};
    set_bits(slot.markers, data, markers);
    set_bits(slot.stops, data + markers, stops);

    // Rebuild a preempted request from generated IDs only.
    const int* generated = data + markers + stops;
    for (uint i = 0; i < history; ++i) {
        if (!advance(slot.state, slot.stack, slot.capacity, slot, vocab, size, generated[i]))
            __trap();
    }
}

__device__ void copy_suffix(State& state, const uint* source, uint* dest, uint words) {
    uint end = words_for(state.depth);
    uint first = end > words ? end - words : 0;

    for (uint i = first; i < end; ++i)
        dest[i - first] = source[i];

    state.depth -= first * 32;
}

// Walk each draft prefix without touching committed state. A masked draft
// cannot be accepted, so all later positions in that window are unused.
extern "C" __global__ void plan(const Record* vocab, uint size, uint* rows, uint stride,
                                const long long* mapping, const int* offsets, const int* inputs,
                                const long long* indices, uint* scratch, Snapshot* out) {
    uint r = blockIdx.x;
    uint index = mapping[r];
    uint begin = offsets[r], end = offsets[r + 1];
    Slot slot(rows + index * stride, words_for(size), stride);
    State state = slot.state;
    uint* stack = scratch + begin * scratch_words;
    uint count = end - begin;
    uint capacity = count * scratch_words * 32;
    if (count > 1 && state.mode != Disabled)
        copy_suffix(state, slot.stack, stack, count * suffix_words);

    for (uint i = begin; i < end; ++i) {
        if (i > begin && state.mode != Disabled &&
            !advance(state, stack, capacity, slot, vocab, size, inputs[indices[i]]))
            state.mode = Disabled;
        Snapshot& snap = out[i];
        snap.slot = index;
        snap.state = state;
        if (state.mode != Disabled && state.mode != Reasoning)
            copy_suffix(snap.state, count > 1 ? stack : slot.stack, snap.stack, suffix_words);
    }
}

extern "C" __global__ void masks(const Record* vocab, uint size, uint* rows, uint stride,
                                 const Mask* table, const long long* mapping,
                                 const Snapshot* snapshots, uint* output) {
    uint words = words_for(size);
    uint col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= words)
        return;

    const Snapshot* snap = snapshots ? snapshots + blockIdx.y : nullptr;
    uint index = snap ? snap->slot : mapping[blockIdx.y];
    Slot slot(rows + index * stride, words, stride);
    State state = snap ? snap->state : slot.state;
    uint& result = output[blockIdx.y * words + col];
    if (state.mode == Disabled || state.mode == Reasoning) {
        result = ~0u;
        return;
    }

    uint stops = slot.stops[col];
    if (state.mode == Complete || state.mode == Stopped) {
        result = stops;
        return;
    }

    Mask word = table[(2 * state.mode + state.key) * words + col];

    while (word.dynamic) {
        uint bit = __ffs(word.dynamic) - 1;
        word.dynamic &= word.dynamic - 1;
        Cursor cursor = {state, snap ? snap->stack : slot.stack, state.depth, {}, false};
        if (consume(cursor, vocab[col * 32 + bit]))
            word.accepted |= 1u << bit;
    }

    result = word.accepted & ~stops;
}

extern "C" __global__ void commit(const Record* vocab, uint size, uint* rows, uint stride,
                                  const long long* mapping, const long long* samples, uint width,
                                  const int* counts) {
    uint r = blockIdx.x;
    Slot slot(rows + mapping[r] * stride, words_for(size), stride);
    if (slot.state.mode == Disabled)
        return;

    if (uint(counts[r]) > width)
        __trap();

    for (int i = 0; i < counts[r] && slot.state.mode != Stopped; ++i) {
        if (!advance(slot.state, slot.stack, slot.capacity, slot, vocab, size,
                     samples[r * width + i]))
            __trap();
    }
}
} // namespace json
