// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "codepoints.h"

namespace gbpe {

__global__ void match_literals(TextInput input, LiteralTrie trie, LiteralMatches matches) {
    matches.find(blockIdx.x * blockDim.x + threadIdx.x, input, trie);
}

// One warp visits candidate starts in ascending byte order. The trie already
// selected the longest match at each start. Only accepted spans claim bytes.
__global__ void filter_overlaps(uint32_t* lengths, const uint32_t* size) {
    uint32_t next = 0;

    for (uint32_t base = 0; base < *size; base += 32) {
        uint32_t i = base + threadIdx.x;
        uint32_t len = i < *size ? lengths[i] : 0;
        unsigned candidates = __ballot_sync(0xffffffff, len != 0);

        while (candidates) {
            int lane = __ffs(candidates) - 1;
            uint32_t width = __shfl_sync(0xffffffff, len, lane);
            if (base + lane >= next)
                next = base + lane + width;
            else if (threadIdx.x == lane)
                lengths[i] = 0;
            candidates &= candidates - 1;
        }
    }
}

__global__ void expand_literals(LiteralMatches matches, uint32_t capacity) {
    matches.expand(blockIdx.x * blockDim.x + threadIdx.x, capacity);
}

__global__ void classify_bytes(TextInput input, ByteScan bytes, const uint32_t* owners,
                               bool group_marks, uint32_t* overflow_count, uint32_t* errors) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        *overflow_count = 0;
        *errors = 0;
    }

    bytes.classify(i, input, owners, group_marks);
}

__global__ void gather_codepoints(TextInput input, ByteScan bytes, Codepoints output,
                                  bool fold_long_s) {
    output.gather(blockIdx.x * blockDim.x + threadIdx.x, input, bytes, fold_long_s);
}

} // namespace gbpe
