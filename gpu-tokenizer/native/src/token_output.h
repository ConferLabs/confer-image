// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "rule_types.h"

namespace gbpe {

// The scan assigns each pre-token a disjoint interval in the final output.
// The fused and multi-block kernels differ only in how they divide the work.
struct TokenRows {
    const uint32_t* starts;
    const uint32_t* original;
    const uint32_t* count;
};

struct TokenOutput {
    TokenRows short_rows;
    TokenRows long_rows;
    TokenRows overflow;
    const uint32_t* symbols;
    const uint32_t* counts;
    uint32_t* offsets;
    const uint32_t* spans;
    uint32_t* size;
    uint32_t* tokens;

    GBPE_RULE void publish_size() const {
        // The scan includes one sentinel after the last live span.
        *size = offsets[*spans];
    }

    GBPE_RULE void copy_rows(TokenRows bucket, uint32_t worker, uint32_t workers, uint32_t lane,
                             uint32_t lanes) const {
        const auto live = *bucket.count;

        for (uint32_t i = worker; i < live; i += workers) {
            const auto span = bucket.original[i];
            const auto count = counts[span];
            const auto* source = symbols + bucket.starts[i];
            auto* destination = tokens + offsets[span];

            for (uint32_t k = lane; k < count; k += lanes)
                destination[k] = source[k];
        }
    }
};

} // namespace gbpe
