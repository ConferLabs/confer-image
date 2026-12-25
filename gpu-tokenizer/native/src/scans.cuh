// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include <cub/cub.cuh>

namespace gbpe {

// CUB changed the name of its maximum operator between CUDA 12 and 13.
struct MaxOp {
    template <typename T> __host__ __device__ T operator()(const T& a, const T& b) const {
        return a > b ? a : b;
    }
};

// One inclusive scan assigns the short and long buckets their row numbers.
struct BucketCounts {
    uint32_t short_rows, long_rows;

    __host__ __device__ BucketCounts operator+(const BucketCounts& other) const {
        return BucketCounts{short_rows + other.short_rows, long_rows + other.long_rows};
    }
};

} // namespace gbpe
