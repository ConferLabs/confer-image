// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "parallel_bpe.cuh"

namespace gbpe {

// Blocks visit interleaved rows. A warp ballot selects long spans so the
// entire block can cooperate on one selected span at a time.
template <typename Slot>
__device__ __forceinline__ void
merge_long_rows(const uint8_t* input, BucketRows rows, const uint32_t* byte_to_id,
                typename Slot::Args table, MergeStorage storage, WarpStorage& shared,
                uint32_t* counts, uint32_t* errors) {
    __shared__ uint32_t warp_totals[OVERFLOW_BPE_WARPS_PER_BLOCK];
    __shared__ uint32_t masks[OVERFLOW_BPE_WARPS_PER_BLOCK];
    constexpr auto stride = OVERFLOW_LONG_BLOCKS;
    const auto block = blockIdx.x - OVERFLOW_BPE_BLOCKS;
    const auto count = *rows.count;

    for (uint32_t base = block; base < count; base += OVERFLOW_BPE_THREADS * stride) {
        const auto row = base + threadIdx.x * stride;
        const bool selected = row < count && rows.lengths[row] > OVERFLOW_SMEM_MAX_LEN;
        const auto mask = __ballot_sync(UINT32_MAX, selected);
        if (threadIdx.x % WARP_SIZE == 0)
            masks[threadIdx.x / WARP_SIZE] = mask;
        __syncthreads();

        for (uint32_t warp = 0; warp < OVERFLOW_BPE_WARPS_PER_BLOCK; ++warp) {
            auto pending = masks[warp];

            while (pending) {
                const auto thread = warp * WARP_SIZE + __ffs(pending) - 1;
                pending &= pending - 1;
                const auto index = base + thread * stride;
                const auto start = rows.starts[index];
                parallel_bpe<Slot>(input + start, rows.lengths[index], byte_to_id, table,
                                   storage.at(start), shared, warp_totals,
                                   counts + rows.original[index], errors);
            }
        }

        __syncthreads();
    }
}

template <typename Slot>
__global__ __launch_bounds__(OVERFLOW_BPE_THREADS, 5) void overflow_bpe_kernel(
    const uint8_t* input, BucketRows rows, const uint32_t* byte_to_id, typename Slot::Args table,
    DirectLookup direct, MergeStorage storage, uint32_t* counts, uint32_t* errors) {
    __shared__ WarpStorage shared[OVERFLOW_BPE_WARPS_PER_BLOCK];
    if (blockIdx.x >= OVERFLOW_BPE_BLOCKS) {
        merge_long_rows<Slot>(input, rows, byte_to_id, table, storage, shared[0], counts, errors);
        return;
    }

    const auto warp = threadIdx.x / WARP_SIZE;
    const auto first = blockIdx.x * OVERFLOW_BPE_WARPS_PER_BLOCK + warp;
    constexpr auto stride = OVERFLOW_BPE_BLOCKS * OVERFLOW_BPE_WARPS_PER_BLOCK;
    const auto count = *rows.count;

    for (uint32_t row = first; row < count; row += stride) {
        const auto size = rows.lengths[row];
        if (size > OVERFLOW_SMEM_MAX_LEN)
            continue;

        const auto start = rows.starts[row];
        const auto* bytes = input + start;
        auto* output = storage.symbols + start;
        auto* written = counts + rows.original[row];
        if (emit_direct(direct, input, start, size, output, written))
            continue;

        ordered_bpe<Slot>(
            shared[warp].view(), [&](uint32_t i) { return byte_to_id[bytes[i]]; }, size, table,
            output, written, errors);
    }
}

} // namespace gbpe
