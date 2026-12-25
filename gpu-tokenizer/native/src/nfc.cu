// Normalize and split one prompt on the device before BPE.
#include "nfc.h"

#include <cub/cub.cuh>
#include <thrust/iterator/transform_iterator.h>

namespace gbpe {
namespace {
constexpr uint32_t empty_slot = 0xffffffff;
static_assert(sizeof(Decomposition) == (max_decomposition + 2) * sizeof(uint32_t));
static_assert(sizeof(Composition) == 3 * sizeof(uint32_t));

__device__ bool starts_segment(const Decomposition* table, uint32_t cp) {
    const Decomposition& first = table[table[cp].nfd[0]];
    return !first.combining_class && !first.can_compose_with_starter;
}

__device__ uint32_t compose(const Composition* pairs, int count, uint32_t a, uint32_t b) {
    int lo = 0, hi = count;

    while (lo < hi) {
        int mid = (lo + hi) / 2;
        Composition p = pairs[mid];
        if (p.first == a && p.second == b)
            return p.value;

        if (p.first < a || (p.first == a && p.second < b))
            lo = mid + 1;
        else
            hi = mid;
    }

    return empty_slot;
}

// Canonical ordering is stable among equal combining classes. A starter
// (class zero) terminates the preceding run of combining marks.
__device__ int append_decomposition(const Decomposition* table, uint32_t scalar, uint32_t* segment,
                                    int length) {
    const auto& mapping = table[scalar].nfd;

    for (int i = 0; i < max_decomposition && (i == 0 || mapping[i]); ++i) {
        const uint32_t current = mapping[i];
        const uint32_t order = table[current].combining_class;
        int position = length++;

        while (order && position && table[segment[position - 1]].combining_class > order) {
            segment[position] = segment[position - 1];
            --position;
        }

        segment[position] = current;
    }

    return length;
}

__device__ void recompose(const Decomposition* table, const Composition* pairs, int count,
                          uint32_t* segment, int length) {
    int starter = -1;
    int written = 0;
    uint32_t previous_order = 0;

    for (int i = 0; i < length; ++i) {
        const uint32_t current = segment[i];
        const uint32_t order = table[current].combining_class;
        const bool blocked = previous_order && previous_order >= order;
        if (starter >= 0 && !blocked && table[current].can_compose_with_starter) {
            const uint32_t combined = compose(pairs, count, segment[starter], current);
            if (combined != empty_slot) {
                segment[starter] = combined;
                continue;
            }
        }

        if (!order)
            starter = written;
        previous_order = order;
        segment[written++] = current;
    }

    while (written < length)
        segment[written++] = empty_slot;
}

// Each segment owns four scratch slots per input scalar, so workers cannot
// overlap. Stable sorting and composition happen within a segment only.
__global__ void normalize_segments(const Decomposition* table, const Composition* pairs, int count,
                                   const uint32_t* input, int n, uint32_t* scratch, uint32_t* error,
                                   const uint32_t* owners) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    // Each literal scalar is an ASCII starter. Force a new segment directly
    // after it so even a combining overlay cannot change the raw literal.
    auto starts = [&](int j) {
        return (owners && owners[j - 1]) || starts_segment(table, input[j]);
    };
    if (i && !starts(i))
        return;

    uint32_t* segment = scratch + max_decomposition * i;
    int length = 0;

    for (int j = i; j < n && (j == i || !starts(j)); ++j) {
        if (j - i >= max_segment_scalars) {
            atomicExch(error, nfc_segment_exceeded);
            return;
        }

        length = append_decomposition(table, input[j], segment, length);
    }

    recompose(table, pairs, count, segment, length);
}

struct Utf8Width {
    __host__ __device__ uint32_t operator()(uint32_t x) const {
        return x == empty_slot ? 0 : 1 + (x >= 0x80) + (x >= 0x800) + (x >= 0x10000);
    }
};

// Each retained scalar owns a disjoint range in GraphTok's UTF-8 input.
__global__ void write_utf8(const uint32_t* scalars, const uint32_t* ends, int n,
                           Utf8Buffer output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    if (i == 0) {
        const uint32_t size = ends[n - 1];
        if (!*output.error && size > output.capacity)
            *output.error = nfc_capacity_exceeded;
        // Downstream graph nodes must never read a partial input.
        output.header->reset(*output.error ? 0 : size);
    }

    uint32_t cp = scalars[i];
    if (cp == empty_slot || ends[i] > output.capacity)
        return;

    uint32_t width = Utf8Width{}(cp);
    uint8_t* out = output.bytes + (ends[i] - width);

    for (uint32_t j = width - 1; j; --j) {
        out[j] = 0x80 | (cp & 0x3f);
        cp >>= 6;
    }

    constexpr uint8_t prefix[] = {0, 0xc0, 0xe0, 0xf0};
    out[0] = prefix[width - 1] | cp;
}

// Python str.isspace includes the four information separators in addition
// to the Unicode White_Space property used by the regex.
__device__ bool python_space(uint32_t c) {
    return (c >= 9 && c <= 13) || (c >= 28 && c <= 32) || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f ||
           c == 0x205f || c == 0x3000;
}

// A warp covers 32 scalars. Only the run entering the warp can reach
// the limit, and a fixed window always starts at a warp boundary.
__global__ void split_rank_windows(const uint32_t* input, const uint32_t* ends, uint32_t length,
                                   TextHeader* header) {
    constexpr uint32_t width = 32;
    static_assert(rank_window % width == 0 && rank_run_limit >= width);
    uint32_t windows = 1;
    uint32_t run_start = 0;

    for (uint32_t base = 0; base < length; base += width) {
        const auto i = base + threadIdx.x;
        const bool starts_run =
            i < length &&
            (i % rank_window == 0 || python_space(input[i]) != python_space(input[i - 1]));
        const auto starts = __ballot_sync(UINT32_MAX, starts_run);
        const auto first_start = base + __clz(__brev(starts));
        const auto limit = run_start + rank_run_limit;
        const bool fixed_cut = base && base % rank_window == 0;
        const bool run_cut = limit < length && limit < first_start;
        if (fixed_cut || run_cut) {
            run_start = fixed_cut ? base : limit;
            if (threadIdx.x == 0)
                header->offsets[windows] = ends[run_start - 1];
            ++windows;
        }

        if (starts)
            run_start = base + width - 1 - __clz(starts);
    }

    if (threadIdx.x == 0) {
        header->windows = windows;
        header->offsets[windows] = header->byte_count;
    }
}

// Reuse the owner buffer in byte coordinates. Accepted matches are
// disjoint, and their ASCII contents cannot expand during normalization.
__global__ void relocate_literals(RawMatches raw, const uint32_t* ends, uint32_t n,
                                  const uint32_t* size) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !raw.lengths[i] || !*size)
        return;

    uint32_t start = ends[max_decomposition * i] - 1;
    raw.byte_ids[start] = raw.ids[i];

    for (uint32_t j = 0; j < raw.lengths[i]; ++j)
        raw.owners[start + j] = start + 1;
}

} // namespace

NormalizationTables::NormalizationTables(const uint32_t* decompositions,
                                         const uint32_t* compositions, int count)
    : pair_count(count) {
    buffers.allocate(table, unicode_size);
    buffers.allocate(pairs, pair_count);
    check_cuda(cudaMemcpy(table, decompositions, unicode_size * sizeof(Decomposition),
                          cudaMemcpyHostToDevice));
    check_cuda(
        cudaMemcpy(pairs, compositions, pair_count * sizeof(Composition), cudaMemcpyHostToDevice));
}

Normalizer::Normalizer(const NormalizationTables& tables, uint32_t max_input) : tables(tables) {
    buffers.allocate(input, max_input);
    size_t slots = max_input;
    if (tables.table) {
        slots *= max_decomposition;
        buffers.allocate(scratch, slots);
    }

    buffers.allocate(byte_ends, slots);
    auto widths = thrust::make_transform_iterator(scratch ? scratch : input, Utf8Width{});
    check_cuda(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, widths, byte_ends,
                                             static_cast<int>(slots)));
    buffers.allocate(scan_workspace, scan_bytes);
}

void Normalizer::stage(const std::u32string& text, Utf8Buffer output, cudaStream_t stream,
                       bool split_runs, const RawMatches& raw) {
    const int length = static_cast<int>(text.size());
    check_cuda(cudaMemcpyAsync(input, text.data(), length * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, stream));
    check_cuda(cudaMemsetAsync(output.error, 0, sizeof(uint32_t), stream));

    if (tables.table) {
        normalize(length, output, stream, raw);
    } else {
        encode_utf8(input, length, output, stream);
        if (split_runs && length > rank_run_limit)
            split_rank_windows<<<1, 32, 0, stream>>>(input, byte_ends, length, output.header);
    }

    check_cuda(cudaGetLastError());
}

void Normalizer::normalize(int length, Utf8Buffer output, cudaStream_t stream,
                           const RawMatches& raw) {
    if (raw.vocab)
        raw.match(input, length, output, stream);

    const int slots = length * max_decomposition;
    check_cuda(cudaMemsetAsync(scratch, 0xff, slots * sizeof(uint32_t), stream));
    const int blocks = (length + 255) / 256;
    normalize_segments<<<blocks, 256, 0, stream>>>(tables.table, tables.pairs, tables.pair_count,
                                                   input, length, scratch, output.error,
                                                   raw.vocab ? raw.owners : nullptr);
    check_cuda(cudaGetLastError());
    encode_utf8(scratch, slots, output, stream);

    if (raw.vocab) {
        check_cuda(cudaMemsetAsync(raw.owners, 0, output.capacity * sizeof(uint32_t), stream));
        relocate_literals<<<blocks, 256, 0, stream>>>(raw, byte_ends, length,
                                                      &output.header->byte_count);
    }
}

void Normalizer::encode_utf8(const uint32_t* scalars, int count, Utf8Buffer output,
                             cudaStream_t stream) {
    auto widths = thrust::make_transform_iterator(scalars, Utf8Width{});
    size_t available = scan_bytes;
    check_cuda(
        cub::DeviceScan::InclusiveSum(scan_workspace, available, widths, byte_ends, count, stream));
    write_utf8<<<(count + 255) / 256, 256, 0, stream>>>(scalars, byte_ends, count, output);
}

} // namespace gbpe
