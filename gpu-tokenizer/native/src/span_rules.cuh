// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "classification.cuh"

namespace gbpe {

// An inclusive maximum of these seeds isolates number triplets, CJK runs,
// literal tokens and rank windows before applying the final expression.
GBPE_RULE inline uint32_t span_seed(uint32_t i, const uint32_t* cp, const uint8_t* classes,
                                    const uint32_t* digits, const uint32_t* windows) {
    if (i == windows[i] || classes[i] == CLS_ADDED || classes[i - 1] == CLS_ADDED)
        return i;

    if (unicode_properties(cp[i]) & GBPE_WB_N)
        return (i - digits[i]) % 3 == 0 ? i : 0;

    if (unicode_properties(cp[i - 1]) & GBPE_WB_N)
        return i;

    return in_cjk_range(cp[i]) != in_cjk_range(cp[i - 1]) ? i : 0;
}

// Accessors treat both edges of the span as ends of the input. The first
// two splits may have separated adjacent letters in the original string.
struct SplitSpan {
    const uint32_t* cp;
    const uint32_t* starts;
    int size;
    int first;

    GBPE_RULE bool contains(int i) const {
        return i >= first && i < size && starts[i] == static_cast<uint32_t>(first);
    }

    GBPE_RULE bool has(int i, uint8_t mask) const {
        return contains(i) && (unicode_properties(cp[i]) & mask);
    }

    GBPE_RULE bool newline(int i) const { return contains(i) && (cp[i] == '\r' || cp[i] == '\n'); }

    GBPE_RULE bool punctuation(int i) const { return has(i, GBPE_WB_P | GBPE_WB_SY); }

    GBPE_RULE bool word(int i) const { return has(i, GBPE_WB_L | GBPE_WB_M); }

    GBPE_RULE bool space(int i) const { return has(i, GBPE_WB_WS); }

    GBPE_RULE bool gap(int i) const {
        constexpr auto covered =
            GBPE_WB_L | GBPE_WB_M | GBPE_WB_N | GBPE_WB_P | GBPE_WB_SY | GBPE_WB_WS;
        return contains(i) && !has(i, covered);
    }

    // ASCII punctuation followed by ASCII letters takes priority over a
    // general word unless the punctuation was consumed by the previous run.
    GBPE_RULE bool ascii_prefix(int i) const {
        return contains(i) && ascii_punctuation(cp[i]) && contains(i + 1) &&
               ascii_letter(cp[i + 1]) && (i == first || (!punctuation(i - 1) && cp[i - 1] != ' '));
    }

    GBPE_RULE bool starts_word(int i) const {
        if (!word(i - 1))
            return newline(i - 1) || (punctuation(i - 1) && !ascii_prefix(i - 1));

        // Only the transition out of ASCII can end a prefixed ASCII run.
        if (ascii_letter(cp[i]) || !ascii_letter(cp[i - 1]))
            return false;

        int j = i - 1;

        while (j > first && ascii_letter(cp[j - 1]))
            --j;
        return ascii_prefix(j - 1);
    }

    GBPE_RULE bool boundary(int i) const {
        if (i == first)
            return true;

        if (has(i, GBPE_WB_N))
            return false;

        if (word(i))
            return starts_word(i);

        if (punctuation(i))
            return !punctuation(i - 1) && cp[i - 1] != ' ';

        if (space(i))
            return starts_whitespace(*this, i);

        return !gap(i) || !gap(i - 1) || word(i + 1);
    }
};

GBPE_RULE inline bool span_boundary(uint32_t i, const uint32_t* cp, const uint32_t* starts,
                                    uint32_t count) {
    if (i >= count)
        return false;

    const SplitSpan span{cp, starts, static_cast<int>(count), static_cast<int>(starts[i])};

    return span.boundary(i);
}

} // namespace gbpe
