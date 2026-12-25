// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "scans.cuh"
#include "byte_scan.cuh"
#include "split_rules.cuh"
#include "buckets.cuh"
#include "token_output.h"

#include <cuda/std/functional>

namespace gbpe {

// Fuse the smallest bucket into one block. Larger buckets use device-wide scans.
constexpr uint32_t TINY_PRETOK_THREADS = 1024;

// Warp scans keep the fused kernel within its register budget on SM90.
template <typename T>
using TinyBlockScan = cub::BlockScan<T, TINY_PRETOK_THREADS, cub::BLOCK_SCAN_WARP_SCANS>;

// Each scan ends with a barrier so the next scan can reuse the same storage.
union TinyScanStorage {
    TinyBlockScan<uint32_t>::TempStorage counts;
    TinyBlockScan<BucketCounts>::TempStorage offsets;
};

enum class ScanMode { Exclusive, Inclusive };

// Each thread reduces its own chunk and rescans it from its prefix.
// No other thread reads that chunk, so input and output may coincide.
template <typename T, typename Op>
__device__ __forceinline__ void block_scan(typename TinyBlockScan<T>::TempStorage& storage,
                                           uint32_t count, const T* input, T* output, ScanMode mode,
                                           Op combine) {
    const uint32_t chunk = (count + TINY_PRETOK_THREADS - 1) / TINY_PRETOK_THREADS;
    const uint32_t begin = threadIdx.x * chunk;
    const uint32_t end = min(count, begin + chunk);

    T total{};

    for (uint32_t i = begin; i < end; ++i)
        total = combine(total, input[i]);

    T prefix;
    TinyBlockScan<T>(storage).ExclusiveScan(total, prefix, T{}, combine);

    for (uint32_t i = begin; i < end; ++i) {
        const T next = combine(prefix, input[i]);
        output[i] = mode == ScanMode::Exclusive ? prefix : next;
        prefix = next;
    }

    __syncthreads();
}

struct TinyPretokArgs {
    TextInput input;
    Buckets buckets;
    LiteralTrie trie;
    uint32_t* byte_scalars;
    uint32_t* scalars;
    PretokKind kind;
    bool group_marks;
};

// Keep the scan sentinel and shared-memory bank offsets identical across
// launches. sizeof(TinyWorkspace) is also the allocation size on the host.
struct TinyWorkspace {
    static constexpr size_t words = tiny_capacity + 1;
    static constexpr size_t bytes = (tiny_capacity + 4) & ~3u;
    uint32_t literal_ids[words];
    uint32_t run_starts[words];
    uint32_t lengths[words];
    uint32_t split_seeds[words];
    uint32_t span_indices[words];
    uint32_t is_start[words];
    uint32_t cp_index[words];
    uint32_t byte_positions[words];
    uint32_t window_starts[words];
    uint32_t is_boundary[words];
    BucketCounts rows[words];
    uint8_t byte_class[bytes];
    uint8_t classes[bytes];
    uint8_t leading_bytes[bytes];
};

__device__ __forceinline__ void tiny_codepoints(const TinyPretokArgs& args, TinyWorkspace& work,
                                                TinyScanStorage& scan) {
    const LiteralMatches matches{work.literal_ids, work.lengths, work.span_indices};
    const ByteScan bytes{work.is_start, work.byte_class, args.byte_scalars, work.cp_index};
    const Codepoints output{
        .classes = work.classes,
        .positions = work.byte_positions,
        .leading_bytes = work.leading_bytes,
        .window_starts = work.window_starts,
        .digit_seeds = needs_digit_scan(args.kind) ? work.split_seeds : nullptr,
        .scalars = args.scalars,
    };

    if (threadIdx.x == 0) {
        work.is_start[tiny_capacity] = 0;
        *args.buckets.overflow.count = 0;
        *args.buckets.errors = 0;
    }

    // The digit scan reads the full capacity, including the unused tail.
    for (uint32_t i = threadIdx.x; i < tiny_capacity; i += TINY_PRETOK_THREADS) {
        work.split_seeds[i] = 0;
        matches.find(i, args.input, args.trie);
    }

    __syncthreads();

    for (uint32_t i = threadIdx.x; i < tiny_capacity; i += TINY_PRETOK_THREADS)
        matches.expand(i, tiny_capacity);
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < tiny_capacity; i += TINY_PRETOK_THREADS)
        bytes.classify(i, args.input, matches.owners, args.group_marks);
    __syncthreads();
    block_scan<uint32_t>(scan.counts, tiny_capacity + 1, bytes.starts, bytes.indices,
                         ScanMode::Exclusive, cuda::std::plus<>{});

    for (uint32_t i = threadIdx.x; i < tiny_capacity; i += TINY_PRETOK_THREADS)
        output.gather(i, args.input, bytes, folds_long_s(args.kind));
    __syncthreads();
    if (output.digit_seeds) {
        block_scan<uint32_t>(scan.counts, tiny_capacity, output.digit_seeds, work.run_starts,
                             ScanMode::Inclusive, MaxOp{});
    }
}

template <PretokKind kind>
__device__ inline void tiny_words(const WordInput& words, uint32_t* boundary) {
    for (uint32_t c = threadIdx.x; c < tiny_capacity; c += TINY_PRETOK_THREADS)
        boundary[c] = words.boundary<kind>(c);
}

__device__ __forceinline__ void tiny_boundaries(const TinyPretokArgs& args, TinyWorkspace& work,
                                                TinyScanStorage& scan) {
    const auto count = *args.input.codepoints;
    const WordInput words{work.classes, work.leading_bytes, work.run_starts, work.window_starts,
                          args.input.codepoints};

    switch (args.kind) {
    case PretokKind::DigitTriplets:
        tiny_words<PretokKind::DigitTriplets>(words, work.is_boundary);
        break;
    case PretokKind::SingleDigit:
        tiny_words<PretokKind::SingleDigit>(words, work.is_boundary);
        break;
    case PretokKind::GPT2:
        tiny_words<PretokKind::GPT2>(words, work.is_boundary);
        break;
    case PretokKind::NumberCjkSpans:
        for (uint32_t c = threadIdx.x; c < tiny_capacity; c += TINY_PRETOK_THREADS)
            work.split_seeds[c] = c < count ? span_seed(c, args.scalars, work.classes,
                                                        work.run_starts, work.window_starts)
                                            : 0;
        __syncthreads();
        block_scan<uint32_t>(scan.counts, tiny_capacity, work.split_seeds, work.run_starts,
                             ScanMode::Inclusive, MaxOp{});

        for (uint32_t c = threadIdx.x; c < tiny_capacity; c += TINY_PRETOK_THREADS)
            work.is_boundary[c] = span_boundary(c, args.scalars, work.run_starts, count);
        break;
    default:
        if (threadIdx.x == 0)
            *args.buckets.errors = 1;

        for (uint32_t c = threadIdx.x; c < tiny_capacity; c += TINY_PRETOK_THREADS)
            work.is_boundary[c] = 0;
    }

    __syncthreads();
}

__device__ __forceinline__ void tiny_spans(const TinyPretokArgs& args, TinyWorkspace& work,
                                           TinyScanStorage& scan) {
    block_scan<uint32_t>(scan.counts, tiny_capacity, work.is_boundary, work.span_indices,
                         ScanMode::Exclusive, cuda::std::plus<>{});
    const BucketPlan plan{
        .boundary = work.is_boundary,
        .byte_pos = work.byte_positions,
        .original = work.span_indices,
        .classes = work.classes,
        .literal_ids = work.literal_ids,
        .lengths = work.lengths,
        .rows = work.rows,
        .overflow_index = work.run_starts,
    };

    for (uint32_t c = threadIdx.x; c < tiny_capacity; c += TINY_PRETOK_THREADS)
        classify_span(c, args.input, plan, args.buckets);
    __syncthreads();
    block_scan<BucketCounts>(scan.offsets, tiny_capacity, work.rows, work.rows, ScanMode::Inclusive,
                             cuda::std::plus<>{});

    for (uint32_t c = threadIdx.x; c < tiny_capacity; c += TINY_PRETOK_THREADS)
        materialize_span(c, args.input, plan, args.buckets);
}

__global__ __launch_bounds__(TINY_PRETOK_THREADS) void pretok_tiny_kernel(TinyPretokArgs args) {
    extern __shared__ TinyWorkspace workspace[];
    __shared__ TinyScanStorage scan;
    tiny_codepoints(args, workspace[0], scan);
    tiny_boundaries(args, workspace[0], scan);
    tiny_spans(args, workspace[0], scan);
}

// One thread copies each short or long row. Overflow rows use a full warp.
__global__ __launch_bounds__(TINY_PRETOK_THREADS, 1) void tiny_tail_kernel(TokenOutput output) {
    constexpr uint32_t threads = TINY_PRETOK_THREADS;
    __shared__ TinyScanStorage scan;
    block_scan<uint32_t>(scan.counts, tiny_capacity + 1, output.counts, output.offsets,
                         ScanMode::Exclusive, cuda::std::plus<>{});
    const auto tid = threadIdx.x;
    if (tid == 0)
        output.publish_size();
    output.copy_rows(output.short_rows, tid, threads, 0, 1);
    output.copy_rows(output.long_rows, tid, threads, 0, 1);
    output.copy_rows(output.overflow, tid / WARP_SIZE, threads / WARP_SIZE, tid % WARP_SIZE,
                     WARP_SIZE);
}

} // namespace gbpe
