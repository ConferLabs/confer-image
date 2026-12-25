// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "span_rules.cuh"
#include "case_rules.cuh"

namespace gbpe {

__global__ void case_properties(const uint32_t* cp, const uint8_t* cls, const uint32_t* windows,
                                const uint32_t* count, unsigned cap, unsigned* props,
                                unsigned* boundary, bool separate_han) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cap)
        return;

    boundary[i] = 0;
    if (i >= *count)
        return;

    props[i] = case_flags(cp, cls, windows, i, separate_han);
}

__global__ void case_boundaries(const unsigned* cp, const unsigned* props, const unsigned* count,
                                unsigned* boundary, bool separate_han) {
    unsigned start = blockIdx.x * blockDim.x + threadIdx.x;
    if (start >= *count || !(props[start] & CUT))
        return;

    scan_case_run(cp, props, *count, boundary, separate_han, start);
}

template <PretokKind kind>
__global__ void split_words(WordInput input, uint32_t capacity, uint32_t* boundary) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < capacity)
        boundary[i] = input.boundary<kind>(i);
}

__global__ void seed_spans(const uint32_t* cp, const uint8_t* classes, const uint32_t* digits,
                           const uint32_t* count, uint32_t capacity, uint32_t* seeds,
                           const uint32_t* windows) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < capacity)
        seeds[i] = i < *count ? span_seed(i, cp, classes, digits, windows) : 0;
}

__global__ void split_spans(const uint32_t* count, uint32_t capacity, uint32_t* boundary,
                            const uint32_t* cp, const uint32_t* starts) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < capacity)
        boundary[i] = span_boundary(i, cp, starts, *count);
}

} // namespace gbpe
