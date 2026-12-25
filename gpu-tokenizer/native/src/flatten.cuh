// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "token_output.h"
#include "tokenizer.cuh"

namespace gbpe {

// A warp handles each short or long row. Overflow spans get a whole block.
__global__ void flatten_all_kernel(TokenOutput output, uint32_t short_blocks, uint32_t long_blocks,
                                   uint32_t overflow_blocks) {
    if (blockIdx.x == 0 && threadIdx.x == 0)
        output.publish_size();

    const auto lane = threadIdx.x % WARP_SIZE;
    const auto warp = threadIdx.x / WARP_SIZE;
    const auto warps = blockDim.x / WARP_SIZE;
    auto block = blockIdx.x;
    if (block < short_blocks) {
        output.copy_rows(output.short_rows, block * warps + warp, short_blocks * warps, lane,
                         WARP_SIZE);
        return;
    }

    block -= short_blocks;
    if (block < long_blocks) {
        output.copy_rows(output.long_rows, block * warps + warp, long_blocks * warps, lane,
                         WARP_SIZE);
        return;
    }

    block -= long_blocks;
    output.copy_rows(output.overflow, block, overflow_blocks, threadIdx.x, blockDim.x);
}

} // namespace gbpe
