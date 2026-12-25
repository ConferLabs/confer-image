// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "buckets.cuh"
#include "merge_table.cuh"

namespace gbpe {

// A warp owns one span of 32 or 64 bytes. Every lane participates in
// every shuffle and ballot. Unused slots carry TOKEN_DEAD and RANK_NONE.

// Each ballot covers one row. Mask out the current lane and its predecessors
// before looking for the first live slot, crossing into the second row if needed.
__device__ __forceinline__ uint32_t next_alive_after(uint32_t low, uint32_t high, uint32_t from) {
    const auto later = ~1u << (from % WARP_SIZE);
    if (from < WARP_SIZE) {
        if (low & later)
            return __ffs(low & later) - 1;
    } else {
        high &= later;
    }

    return high ? WARP_SIZE + __ffs(high) - 1 : UINT32_MAX;
}

__device__ __forceinline__ uint32_t prev_alive_before(uint32_t low, uint32_t high, uint32_t from) {
    const auto earlier = (1u << (from % WARP_SIZE)) - 1;
    if (from >= WARP_SIZE) {
        if (high & earlier)
            return 2 * WARP_SIZE - 1 - __clz(high & earlier);
    } else {
        low &= earlier;
    }

    return low ? WARP_SIZE - 1 - __clz(low) : UINT32_MAX;
}

// All lanes must shuffle each row before choosing the requested slot.
template <int Rows>
__device__ __forceinline__ uint32_t slot_value(uint32_t first, uint32_t second, uint32_t slot) {
    const auto lane = slot % WARP_SIZE;
    const auto low = __shfl_sync(UINT32_MAX, first, lane);
    if constexpr (Rows == 1)
        return low;

    const auto high = __shfl_sync(UINT32_MAX, second, lane);

    return slot < WARP_SIZE ? low : high;
}

struct NeighborPairs {
    ProbeResult previous;
    ProbeResult next;
};

// One lane owns one slot per row. Its candidate is the merge with the
// next live slot, even when the two lie in different rows.
struct WarpSymbol {
    uint32_t index;
    uint32_t id;
    ProbeResult candidate{RANK_NONE, TOKEN_DEAD};

    // The loader bounds ranks to 26 bits. Six low bits break ties by position.
    __device__ uint32_t priority() const {
        return candidate.rank == RANK_NONE ? UINT32_MAX : (candidate.rank << 6) | index;
    }

    __device__ void merge(uint32_t left, uint32_t right, uint32_t result) {
        if (index == left)
            id = result;
        if (index == right) {
            id = TOKEN_DEAD;
            candidate = {RANK_NONE, TOKEN_DEAD};
        }
    }

    __device__ void refresh(uint32_t before, uint32_t left, NeighborPairs neighbors) {
        if (index == before)
            candidate = neighbors.previous;
        if (index == left)
            candidate = neighbors.next;
    }

    __device__ void write(uint32_t* row, uint32_t live) const {
        if (id == TOKEN_DEAD)
            return;

        const uint32_t lane = index % WARP_SIZE;
        const uint32_t earlier = live & ((1u << lane) - 1u);
        row[__popc(earlier)] = id;
    }
};

// Only the pairs adjoining the merged symbol change. Issue both probes
// before waiting for either result.
template <typename Slot>
__device__ __forceinline__ NeighborPairs probe_neighbors(typename Slot::Args table, uint32_t prior,
                                                         uint32_t result, uint32_t following) {
    typename Slot::Pending previous, next;
    if (prior != TOKEN_DEAD)
        Slot::issue(table, prior, result, previous);
    if (following != TOKEN_DEAD)
        Slot::issue(table, result, following, next);

    const ProbeResult missing{RANK_NONE, TOKEN_DEAD};

    return {
        prior == TOKEN_DEAD ? missing : Slot::finish(table, previous),
        following == TOKEN_DEAD ? missing : Slot::finish(table, next),
    };
}

template <int Rows, typename Slot>
__device__ __forceinline__ void merge_warp(const uint8_t* bytes, uint32_t size,
                                           const uint32_t* byte_to_id, typename Slot::Args table,
                                           uint32_t* output, uint32_t* count) {
    static_assert(Rows == 1 || Rows == 2);
    const auto lane = threadIdx.x % WARP_SIZE;
    auto load = [&](uint32_t i) {
        return i < size ? byte_to_id[bytes[i]] : TOKEN_DEAD;
    };
    WarpSymbol first{lane, load(lane)};
    WarpSymbol second{lane + WARP_SIZE, TOKEN_DEAD};
    uint32_t low = __ballot_sync(UINT32_MAX, first.id != TOKEN_DEAD);
    uint32_t high = 0;
    if constexpr (Rows == 2) {
        second.id = load(second.index);
        high = __ballot_sync(UINT32_MAX, second.id != TOKEN_DEAD);
    }

    // All lanes shuffle, including those without a neighbor. Their result is ignored.
    auto symbol = [&](uint32_t i) {
        // Slot zero always survives and provides a valid source for edge shuffles.
        const auto value = slot_value<Rows>(first.id, second.id, i == UINT32_MAX ? 0 : i);

        return i == UINT32_MAX ? TOKEN_DEAD : value;
    };
    auto initialize = [&](WarpSymbol& current) {
        const auto next = next_alive_after(low, high, current.index);
        const auto right = symbol(next);
        if (current.id != TOKEN_DEAD && right != TOKEN_DEAD)
            current.candidate = probe_pair<Slot>(table, current.id, right);
    };
    initialize(first);
    if constexpr (Rows == 2)
        initialize(second);

#pragma unroll 1
    for (int step = 1; step < Rows * WARP_SIZE; ++step) {
        auto best = first.priority();
        if constexpr (Rows == 2)
            best = min(best, second.priority());
        best = __reduce_min_sync(UINT32_MAX, best);
        if (best == UINT32_MAX)
            break;

        const auto left = best & 63u;
        const auto right = next_alive_after(low, high, left);
        const auto before = prev_alive_before(low, high, left);
        const auto result = slot_value<Rows>(first.candidate.new_id, second.candidate.new_id, left);
        first.merge(left, right, result);
        if constexpr (Rows == 2)
            second.merge(left, right, result);
        if (right < WARP_SIZE)
            low &= ~(1u << right);
        else if constexpr (Rows == 2)
            high &= ~(1u << (right - WARP_SIZE));

        const auto after = next_alive_after(low, high, left);
        const auto prior = symbol(before);
        const auto following = symbol(after);
        const auto neighbors = probe_neighbors<Slot>(table, prior, result, following);
        first.refresh(before, left, neighbors);
        if constexpr (Rows == 2)
            second.refresh(before, left, neighbors);
    }

    first.write(output, low);
    if constexpr (Rows == 2)
        second.write(output + __popc(low), high);
    if (lane == 0)
        *count = __popc(low) + __popc(high);
}

// Budget for 32 resident warps per SM. With the pinned SM90 compiler
// this keeps both widths and both merge table layouts in registers.
constexpr int merge_blocks_per_sm = 32 / WARPS_PER_BLOCK;

template <int Width, typename Slot>
__global__ __launch_bounds__(BLOCK_THREADS, merge_blocks_per_sm) void bpe_kernel(
    const uint8_t* input, BucketRows rows, const uint32_t* __restrict__ byte_to_id,
    typename Slot::Args table, DirectLookup direct, uint32_t* __restrict__ tokens,
    uint32_t* __restrict__ counts) {
    static_assert(Width == WARP_SIZE || Width == 2 * WARP_SIZE);
    const uint32_t start = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP_SIZE;
    const uint32_t stride = gridDim.x * WARPS_PER_BLOCK;
    const uint32_t live = min(rows.capacity, *rows.count);

    for (uint32_t row = start; row < live; row += stride) {
        const auto offset = rows.starts[row];
        const auto size = rows.lengths[row];
        if constexpr (Width == MAX_PRETOKEN_LEN_SHORT) {
            if (size == BucketRows::literal_length)
                continue;
        }

        const auto* bytes = input + offset;
        auto* output = tokens + offset;
        auto* count = counts + rows.original[row];
        if (!emit_direct(direct, input, offset, size, output, count))
            merge_warp<Width / WARP_SIZE, Slot>(bytes, size, byte_to_id, table, output, count);
    }
}

} // namespace gbpe
