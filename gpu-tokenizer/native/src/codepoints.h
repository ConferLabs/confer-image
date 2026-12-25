// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "classification.cuh"
#include "text_input.h"

namespace gbpe {

// The input is valid UTF-8. Never read past the end of the current window.
GBPE_RULE inline uint32_t decode_scalar(const uint8_t* p, uint32_t avail) {
    uint8_t b0 = p[0];
    if (b0 < 0x80) {
        return b0;
    }

    if ((b0 & 0xE0) == 0xC0 && avail >= 2) {
        return ((b0 & 0x1Fu) << 6) | (p[1] & 0x3Fu);
    }

    if ((b0 & 0xF0) == 0xE0 && avail >= 3) {
        return ((b0 & 0x0Fu) << 12) | ((p[1] & 0x3Fu) << 6) | (p[2] & 0x3Fu);
    }

    if ((b0 & 0xF8) == 0xF0 && avail >= 4) {
        return ((b0 & 0x07u) << 18) | ((p[1] & 0x3Fu) << 12) | ((p[2] & 0x3Fu) << 6) |
               (p[3] & 0x3Fu);
    }

    return b0;
}

struct ByteScan {
    uint32_t* starts;
    uint8_t* classes;
    uint32_t* scalars;
    uint32_t* indices;

    GBPE_RULE void classify(uint32_t i, const TextInput& input, const uint32_t* owners,
                            bool group_marks) const {
        if (i >= input.capacity)
            return;

        if (i >= input.header->byte_count) {
            starts[i] = 0;
            classes[i] = CLS_CONT;
            return;
        }

        if (owners[i]) {
            const bool first = owners[i] == i + 1;
            starts[i] = first;
            classes[i] = first ? CLS_ADDED : CLS_CONT;
            scalars[i] = 0;
            return;
        }

        const bool lead = (input.text[i] & 0xC0) != 0x80;
        starts[i] = lead;
        if (!lead) {
            classes[i] = CLS_CONT;
            return;
        }

        const auto cp = decode_scalar(input.text + i, input.window_end(i) - i);
        const bool mark = group_marks && (unicode_properties(cp) & GBPE_WB_M);
        classes[i] = mark ? CLS_L : character_class(cp);
        scalars[i] = cp;
    }
};

struct Codepoints {
    uint8_t* classes;
    uint32_t* positions;
    uint8_t* leading_bytes;
    uint32_t* window_starts;
    uint32_t* digit_seeds;
    uint32_t* scalars;

    // The exclusive scan assigns each leading byte its code point index.
    GBPE_RULE void gather(uint32_t i, const TextInput& input, const ByteScan& bytes,
                          bool fold_long_s) const {
        if (i == 0)
            *input.codepoints = bytes.indices[input.capacity];
        if (i >= input.header->byte_count || !bytes.starts[i])
            return;

        const auto c = bytes.indices[i];
        const auto window = input.window(i);
        classes[c] = bytes.classes[i];
        positions[c] = i;
        scalars[c] = bytes.scalars[i];
        window_starts[c] = bytes.indices[input.header->offsets[window]];

        // An inclusive maximum tracks the start of each digit run.
        if (digit_seeds) {
            const auto start = window_starts[c] == c ? c : 0;
            digit_seeds[c] = classes[c] == CLS_N ? start : c + 1;
        }

        // U+017F is the only non-ASCII fold in the contraction rules.
        const bool long_s = fold_long_s && scalars[c] == 0x017F;
        const auto first = long_s ? static_cast<uint8_t>('s') : input.text[i];
        leading_bytes[c] = classes[c] == CLS_ADDED ? 0 : first;
    }
};

} // namespace gbpe
