// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "classification.cuh"

namespace gbpe {

// Each hard split starts an independent scanner. No alternative can consume
// a space/tab after a non-whitespace character as part of the preceding match.
constexpr unsigned CUT = 256, HAN = 512, LITERAL = 1024;

GBPE_RULE inline unsigned case_flags(const uint32_t* cp, const uint8_t* cls,
                                     const uint32_t* windows, unsigned i, bool separate_han) {
    unsigned bits = unicode_properties(cp[i]);
    if (separate_han && gbpe_is_han(cp[i]))
        bits = (bits & ~(GBPE_WB_UP | GBPE_WB_LOW)) | HAN;

    if (cls[i] == CLS_ADDED)
        bits = LITERAL;

    if (!i || windows[i] == i || cls[i] == CLS_ADDED || cls[i - 1] == CLS_ADDED ||
        ((cp[i] == ' ' || cp[i] == '\t') && !(unicode_properties(cp[i - 1]) & GBPE_WB_WS)))
        bits |= CUT;
    return bits;
}

struct CaseRun {
    const uint32_t* cp;
    const uint32_t* flags;
    uint32_t end;
    bool separate_han;

    GBPE_RULE bool has(uint32_t i, uint32_t mask) const { return i < end && (flags[i] & mask); }

    GBPE_RULE bool newline(uint32_t i) const { return i < end && (cp[i] == '\r' || cp[i] == '\n'); }

    GBPE_RULE uint32_t contraction_end(uint32_t i) const {
        if (i + 1 >= end || cp[i] != '\'')
            return i;

        const auto first = cp[i + 1] == 0x17f ? 's' : cp[i + 1];
        const auto second = i + 2 < end ? cp[i + 2] : 0;
        const auto length = contraction_length<true>(first, second);

        return length ? i + 1 + length : i;
    }

    GBPE_RULE uint32_t word_end(uint32_t start) const {
        constexpr auto letters = GBPE_WB_UP | GBPE_WB_LOW;
        uint32_t i = start;
        if (!newline(i) && !has(i, GBPE_WB_L | GBPE_WB_N) && has(i + 1, letters))
            ++i;

        if (!has(i, letters))
            return start;

        // Try upper* lower+ before upper+ lower*. A combining mark can
        // satisfy the required suffix even when taken as the optional prefix.
        uint32_t suffix = i > start && has(start, GBPE_WB_LOW) ? i : 0;

        while (has(i, GBPE_WB_UP)) {
            if (has(i, GBPE_WB_LOW))
                suffix = i + 1;

            ++i;
        }

        if (!has(i, GBPE_WB_LOW) && suffix)
            i = suffix;

        while (has(i, GBPE_WB_LOW))
            ++i;

        return contraction_end(i);
    }

    GBPE_RULE uint32_t next(uint32_t start) const {
        uint32_t i = start;
        if (has(i, HAN)) {
            while (has(i, HAN))
                ++i;

            return i;
        }

        const auto word = word_end(start);
        if (word > start)
            return word;

        if (has(i, GBPE_WB_N)) {
            while (i < start + 3 && has(i, GBPE_WB_N))
                ++i;

            return i;
        }

        constexpr auto stop = GBPE_WB_WS | GBPE_WB_L | GBPE_WB_N;
        if (cp[i] == ' ')
            ++i;

        if (i < end && !has(i, stop)) {
            while (i < end && !has(i, stop))
                ++i;

            while (newline(i) || (!separate_han && i < end && cp[i] == '/'))
                ++i;

            return i;
        }

        uint32_t last_line = 0;
        i = start;

        while (has(i, GBPE_WB_WS)) {
            if (newline(i))
                last_line = i + 1;

            ++i;
        }

        if (last_line)
            return last_line;

        return i < end && i > start + 1 ? i - 1 : i;
    }
};

GBPE_RULE inline void scan_case_run(const unsigned* cp, const unsigned* props, unsigned count,
                                    unsigned* boundary, bool separate_han, unsigned start) {
    unsigned end = start + 1;

    while (end < count && !(props[end] & CUT))
        ++end;

    const CaseRun run{cp, props, end, separate_han};

    for (unsigned i = start; i < end; i = run.next(i)) {
        boundary[i] = 1;
        if (props[i] & LITERAL)
            return;
    }
}

} // namespace gbpe
