// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "rule_types.h"

namespace gbpe {

constexpr uint32_t OVERFLOW_SEG_BREAK = 0x80000000u;
constexpr uint32_t OVERFLOW_RANK_STALE = 0xFFFFFFFEu; // never a real rank

// The low bits count matching pairs after the last break. A break in
// the right slice discards the left run. Otherwise addition preserves
// the left break flag because even a full input fits in 31 bits.
GBPE_RULE inline uint32_t combine_runs(uint32_t left, uint32_t right) {
    return (right & OVERFLOW_SEG_BREAK) ? right : left + right;
}

// A round merges a prefix of the pairs sequential BPE would choose.
// Cache both the rank and the resulting symbol until either neighbor changes.
struct PairBuffer {
    uint32_t* symbols;
    uint32_t* ranks;
    uint32_t* results;
};

struct MergeSlice {
    PairBuffer input;
    uint32_t* selected;
    uint32_t size;
    uint32_t begin;
    uint32_t end;
    uint32_t pair_end;

    GBPE_RULE MergeSlice(PairBuffer buffer, uint32_t* choices, uint32_t length, uint32_t first,
                         uint32_t last)
        : input(buffer), selected(choices), size(length), begin(first), end(last),
          pair_end(last < length ? last : length - 1) {}

    // Issue independent lookups together to overlap table reads.
    static constexpr uint32_t batch = 4;

    template <typename Slot> GBPE_RULE uint32_t minimum(typename Slot::Args table) const {
        uint32_t best = RANK_NONE;

        for (uint32_t base = begin; base < pair_end; base += batch) {
            typename Slot::Pending pending[batch];
            uint32_t ranks[batch];

#pragma unroll
            for (uint32_t k = 0; k < batch; ++k) {
                const auto i = base + k;
                ranks[k] = i < pair_end ? input.ranks[i] : RANK_NONE;
                if (ranks[k] == OVERFLOW_RANK_STALE)
                    Slot::issue(table, input.symbols[i], input.symbols[i + 1], pending[k]);
            }

#pragma unroll
            for (uint32_t k = 0; k < batch; ++k) {
                if (ranks[k] == OVERFLOW_RANK_STALE) {
                    const auto pair = Slot::finish(table, pending[k]);
                    input.ranks[base + k] = ranks[k] = pair.rank;
                    input.results[base + k] = pair.new_id;
                }

                if (ranks[k] < best)
                    best = ranks[k];
            }
        }

        return best;
    }

    // Equal-ranked pairs can overlap. Select even positions in each run,
    // including runs crossing thread and warp boundaries.
    GBPE_RULE uint32_t trailing_run(uint32_t rank) const {
        uint32_t tail = 0;

        for (uint32_t i = begin; i < pair_end; ++i)
            tail = input.ranks[i] == rank ? tail + 1 : OVERFLOW_SEG_BREAK;

        return tail;
    }

    GBPE_RULE void select(uint32_t rank, uint32_t prefix) const {
        auto run = prefix & ~OVERFLOW_SEG_BREAK;

        for (uint32_t i = begin; i < pair_end; ++i) {
            const bool match = input.ranks[i] == rank;
            selected[i] = match && !(run & 1u) ? input.results[i] : TOKEN_DEAD;
            run = match ? run + 1 : 0;
        }
    }

    // Stop immediately after the first merge that creates a competing pair.
    // The left neighbor may already be merged. The right one never is.
    template <typename Slot>
    GBPE_RULE uint32_t last_safe_merge(uint32_t rank, typename Slot::Args table) const {
        for (uint32_t base = begin; base < pair_end; base += batch) {
            typename Slot::Pending left[batch], right[batch];
            bool check_left[batch], check_right[batch];

#pragma unroll
            for (uint32_t k = 0; k < batch; ++k) {
                const auto i = base + k;
                const auto result = i < pair_end ? selected[i] : TOKEN_DEAD;
                check_left[k] = result != TOKEN_DEAD && i > 0;
                check_right[k] = result != TOKEN_DEAD && i + 2 < size;
                if (check_left[k]) {
                    const auto prior = i >= 2 ? selected[i - 2] : TOKEN_DEAD;
                    Slot::issue(table, prior != TOKEN_DEAD ? prior : input.symbols[i - 1], result,
                                left[k]);
                }

                if (check_right[k])
                    Slot::issue(table, result, input.symbols[i + 2], right[k]);
            }

#pragma unroll
            for (uint32_t k = 0; k < batch; ++k) {
                if ((check_left[k] && Slot::finish(table, left[k]).rank <= rank) ||
                    (check_right[k] && Slot::finish(table, right[k]).rank <= rank))
                    return base + k;
            }
        }

        return size;
    }

    GBPE_RULE bool merged(uint32_t i, uint32_t limit) const {
        return i < size - 1 && i <= limit && selected[i] != TOKEN_DEAD;
    }

    GBPE_RULE uint32_t survivors(uint32_t limit) const {
        uint32_t kept = 0;

        for (uint32_t i = begin; i < end; ++i)
            kept += i == 0 || !merged(i - 1, limit);

        return kept;
    }

    GBPE_RULE void compact(uint32_t limit, PairBuffer output, uint32_t dest) const {
        for (uint32_t i = begin; i < end; ++i) {
            if (i > 0 && merged(i - 1, limit))
                continue;

            const bool combine = merged(i, limit);
            const bool reuse = !combine && i + 1 < size && !merged(i + 1, limit);
            output.symbols[dest] = combine ? selected[i] : input.symbols[i];
            output.ranks[dest] = reuse ? input.ranks[i] : OVERFLOW_RANK_STALE;
            if (reuse)
                output.results[dest] = input.results[i];

            ++dest;
        }
    }
};

} // namespace gbpe
