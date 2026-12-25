// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "ordered_bpe.cuh"
#include "merge_round.h"

namespace gbpe {

constexpr uint32_t OVERFLOW_LONG_BLOCKS = 128;
constexpr uint32_t OVERFLOW_BPE_GRID = OVERFLOW_BPE_BLOCKS + OVERFLOW_LONG_BLOCKS;
constexpr uint32_t OVERFLOW_LONG_MAX_UNPRODUCTIVE = 4;

__device__ __forceinline__ uint32_t overflow_add_op(uint32_t a, uint32_t b) {
    return a + b;
}

__device__ __forceinline__ uint32_t overflow_block_min(uint32_t value, uint32_t* warp_minima) {
    const auto lane = threadIdx.x % WARP_SIZE;
    const auto warp = threadIdx.x / WARP_SIZE;
    const auto minimum = __reduce_min_sync(UINT32_MAX, value);
    if (lane == 0)
        warp_minima[warp] = minimum;
    __syncthreads();

    auto result = warp_minima[0];

#pragma unroll
    for (uint32_t i = 1; i < OVERFLOW_BPE_WARPS_PER_BLOCK; ++i)
        result = min(result, warp_minima[i]);
    __syncthreads();

    return result;
}

struct ScanResult {
    uint32_t prefix;
    uint32_t total;
};

// The segmented run counter is associative but order-sensitive.
template <typename Op>
__device__ __forceinline__ ScanResult overflow_block_scan(uint32_t value, Op combine,
                                                          uint32_t* warp_totals) {
    const auto lane = threadIdx.x % WARP_SIZE;
    const auto warp = threadIdx.x / WARP_SIZE;
    auto inclusive = value;

#pragma unroll
    for (uint32_t offset = 1; offset < WARP_SIZE; offset <<= 1) {
        const auto prior = __shfl_up_sync(UINT32_MAX, inclusive, offset);
        if (lane >= offset)
            inclusive = combine(prior, inclusive);
    }

    const auto exclusive = __shfl_up_sync(UINT32_MAX, inclusive, 1);
    if (lane == WARP_SIZE - 1)
        warp_totals[warp] = inclusive;
    __syncthreads();

    uint32_t prefix = 0;
    uint32_t total = 0;

#pragma unroll
    for (uint32_t i = 0; i < OVERFLOW_BPE_WARPS_PER_BLOCK; ++i) {
        const auto part = warp_totals[i];
        if (i < warp)
            prefix = combine(prefix, part);
        total = combine(total, part);
    }

    __syncthreads();

    return {lane == 0 ? prefix : combine(prefix, exclusive), total};
}

template <typename Slot>
__device__ __forceinline__ uint32_t compact_round(const MergeSlice& slice, uint32_t rank,
                                                  typename Slot::Args table, PairBuffer output,
                                                  uint32_t* warp_totals) {
    const auto runs = overflow_block_scan(slice.trailing_run(rank), combine_runs, warp_totals);
    slice.select(rank, runs.prefix);
    __syncthreads();

    const auto limit = overflow_block_min(slice.last_safe_merge<Slot>(rank, table), warp_totals);
    const auto survivors =
        overflow_block_scan(slice.survivors(limit), overflow_add_op, warp_totals);
    slice.compact(limit, output, survivors.prefix);
    __syncthreads();

    return survivors.total;
}

// A whole block owns this span. Direct vocabulary matches are impossible
// above the loader's maximum token length.
template <typename Slot>
__device__ __forceinline__ void
parallel_bpe(const uint8_t* bytes, uint32_t length, const uint32_t* byte_to_id,
             typename Slot::Args table, MergeStorage global, WarpStorage& shared,
             uint32_t* warp_totals, uint32_t* count, uint32_t* errors) {
    static_assert(OVERFLOW_SMEM_MAX_LEN >= MAX_TOKEN_BYTES);
    // The ordered merge tree is idle during parallel rounds. Each input
    // byte reserves eight words there. The two buffers and selection use four.
    auto* selected = reinterpret_cast<uint32_t*>(global.tree);
    PairBuffer current{global.symbols, global.next, selected + 2 * length};
    PairBuffer output{global.prev, selected + length, selected + 3 * length};

    for (uint32_t i = threadIdx.x; i < length; i += OVERFLOW_BPE_THREADS) {
        current.symbols[i] = byte_to_id[bytes[i]];
        current.ranks[i] = OVERFLOW_RANK_STALE;
    }

    __syncthreads();

    uint32_t size = length;
    uint32_t sparse_rounds = 0;

    for (;;) {
        const auto chunk = (size + OVERFLOW_BPE_THREADS - 1) / OVERFLOW_BPE_THREADS;
        const auto begin = min(threadIdx.x * chunk, size);
        const auto end = min(begin + chunk, size);
        const MergeSlice slice{current, selected, size, begin, end};
        const auto rank = overflow_block_min(slice.minimum<Slot>(table), warp_totals);
        if (rank == RANK_NONE) {
            if (current.symbols != global.symbols) {
                for (uint32_t i = threadIdx.x; i < size; i += OVERFLOW_BPE_THREADS)
                    global.symbols[i] = current.symbols[i];
            }

            if (threadIdx.x == 0)
                *count = size;
            break;
        }

        const auto survivors = compact_round<Slot>(slice, rank, table, output, warp_totals);
        const auto merges = size - survivors;
        if (merges < 2 || merges * 1024 < size)
            ++sparse_rounds;
        size = survivors;
        current = output;
        output = slice.input;

        // Repeated full scans are expensive on non-repetitive text.
        // Allow a few sparse rounds before handing the rest to one warp.
        if (sparse_rounds < OVERFLOW_LONG_MAX_UNPRODUCTIVE)
            continue;

        if (threadIdx.x < WARP_SIZE) {
            auto work = size <= OVERFLOW_SMEM_MAX_LEN ? shared.view() : global;
            ordered_bpe<Slot>(
                work, [&](uint32_t i) { return current.symbols[i]; }, size, table, global.symbols,
                count, errors);
        }

        break;
    }

    __syncthreads();
}

} // namespace gbpe
