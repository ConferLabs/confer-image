// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "pretok_boundary.h"
#include "scans.cuh"
#include "tokenizer.cuh"

namespace gbpe {

// Each tile reads its original boundaries before adding independent cuts.
// A whole-token vocabulary match must remain possible for ignore_merges.
__global__ void split_independent(TextInput input, const uint32_t* positions,
                                  const MergeBoundaries* edges, uint32_t* boundary,
                                  uint32_t* starts) {
    const auto c = blockIdx.x * blockDim.x + threadIdx.x;
    const bool outside = c >= *input.codepoints || (threadIdx.x && boundary[c]);
    if (__syncthreads_or(outside))
        return;

    if (threadIdx.x < 3 || threadIdx.x + 2 >= blockDim.x)
        return;

    const auto offset = positions[c];
    if (edges->independent(input.text + offset)) {
        boundary[c] = 1;
        starts[offset] = synthetic_start;
    }
}

// Both graph paths scan the row counts in place. At a span boundary the
// inclusive count is the one-based row number in the selected bucket.
struct BucketPlan {
    const uint32_t* boundary;
    const uint32_t* byte_pos;
    const uint32_t* original;
    const uint8_t* classes;
    const uint32_t* literal_ids;
    uint32_t* lengths;
    BucketCounts* rows;
    uint32_t* overflow_index;

    __device__ uint32_t span_length(const TextInput& input, uint32_t c) const {
        const auto count = *input.codepoints;
        const auto next = pretok_next_boundary(boundary, original, c, count);
        const auto end = next < count ? byte_pos[next] : input.header->byte_count;
        const auto start = byte_pos[c];

        return min(end, input.window_end(start)) - start;
    }
};

__device__ inline void store_span(BucketRows bucket, uint32_t row, uint32_t original,
                                  uint32_t start, uint32_t length, uint32_t* errors) {
    if (row >= bucket.capacity) {
        atomicAdd(errors, 1u);
        return;
    }

    bucket.starts[row] = start;
    bucket.lengths[row] = length;
    bucket.original[row] = original;
}

struct Buckets {
    BucketRows short_rows;
    BucketRows long_rows;
    BucketRows overflow;
    uint32_t* total;
    uint32_t capacity;
    uint32_t* errors;
    uint32_t* token_counts;
    uint32_t* symbols;

    __device__ void publish_counts(const BucketPlan& plan, uint32_t last) const {
        const auto [small, large] = plan.rows[last];
        const uint32_t all = plan.original[last] + plan.boundary[last];
        if (small > short_rows.capacity || large > long_rows.capacity ||
            *overflow.count > overflow.capacity || all > capacity ||
            small + large + *overflow.count != all) {
            // Later nodes still run after an error in a captured graph.
            atomicAdd(errors, 1u);
            *short_rows.count = *long_rows.count = *total = *overflow.count = 0;
            return;
        }

        *short_rows.count = small;
        *long_rows.count = large;
        *total = all;
    }
};

__device__ __forceinline__ void classify_span(uint32_t c, const TextInput& input,
                                              const BucketPlan& plan, const Buckets& out) {
    if (c >= input.capacity)
        return;

    plan.rows[c] = {};
    if (c >= *input.codepoints || !plan.boundary[c])
        return;

    if (plan.classes[c] == CLS_ADDED) {
        const auto start = plan.byte_pos[c];
        out.symbols[start] = plan.literal_ids[start];
        out.token_counts[plan.original[c]] = 1;
        plan.lengths[c] = BucketRows::literal_length;
        plan.rows[c].short_rows = 1;
        return;
    }

    const auto size = plan.span_length(input, c);
    plan.lengths[c] = size;
    if (size <= MAX_PRETOKEN_LEN_SHORT)
        plan.rows[c].short_rows = 1;
    else if (size <= MAX_PRETOKEN_LEN_LONG)
        plan.rows[c].long_rows = 1;
    else
        plan.overflow_index[c] = atomicAdd(out.overflow.count, 1u);
}

__device__ __forceinline__ void materialize_span(uint32_t c, const TextInput& input,
                                                 const BucketPlan& plan, const Buckets& out) {
    if (c == 0)
        out.publish_counts(plan, input.capacity - 1);
    if (c >= *input.codepoints || !plan.boundary[c])
        return;

    const auto index = plan.original[c];
    const auto start = plan.byte_pos[c];
    const auto size = plan.lengths[c];
    if (size <= MAX_PRETOKEN_LEN_SHORT)
        store_span(out.short_rows, plan.rows[c].short_rows - 1, index, start, size, out.errors);
    else if (size <= MAX_PRETOKEN_LEN_LONG)
        store_span(out.long_rows, plan.rows[c].long_rows - 1, index, start, size, out.errors);
    else
        store_span(out.overflow, plan.overflow_index[c], index, start, size, out.errors);
}

__global__ void classify_spans(TextInput input, BucketPlan plan, Buckets out) {
    classify_span(blockIdx.x * blockDim.x + threadIdx.x, input, plan, out);
}

__global__ void materialize_spans(TextInput input, BucketPlan plan, Buckets out) {
    materialize_span(blockIdx.x * blockDim.x + threadIdx.x, input, plan, out);
}

} // namespace gbpe
