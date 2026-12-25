// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

// Pure boundary predicates over the dense codepoint arrays. CUDA kernels
// and the standalone boundary tests use the same implementation.
#pragma once

#include "rule_types.h"

namespace gbpe {

constexpr uint8_t CLS_L = 0, CLS_N = 1, CLS_S = 2, CLS_O = 3, CLS_CONT = 4, CLS_ADDED = 5;

// Punctuation owns its trailing line breaks. Otherwise whitespace consumes
// through the last line break, leaving a final prefix before non-whitespace.
// Only a transition out of a line break needs to inspect the rest of a run.
template <typename Span> GBPE_RULE inline bool starts_whitespace(const Span& span, int i) {
    if (span.newline(i))
        return !span.punctuation(i - 1) && !span.space(i - 1);

    if (!span.space(i - 1))
        return true;

    if (!span.newline(i - 1))
        return span.contains(i + 1) && !span.space(i + 1);

    int j = i - 1;

    while (j > span.first && span.newline(j - 1))
        --j;
    if (span.punctuation(j - 1))
        return true;

    for (int k = i + 1; span.space(k); ++k)
        if (span.newline(k))
            return false;

    return true;
}

// Number of letters consumed after the apostrophe, excluding the apostrophe.
template <bool fold> GBPE_RULE inline int contraction_length(int first, int second) {
    if constexpr (fold) {
        first |= 32;
        second |= 32;
    }

    if (first == 's' || first == 't' || first == 'm' || first == 'd')
        return 1;

    if ((first == 'r' || first == 'v') && second == 'e')
        return 2;

    return first == 'l' && second == 'l' ? 2 : 0;
}

// A literal or a rank-window edge acts as end of input for its neighbors.
struct WordWindow {
    const uint8_t* classes;
    const uint8_t* lead;
    const uint32_t* windows;
    int size;
    int first;

    GBPE_RULE bool contains(int i) const {
        return i >= first && i < size && windows[i] == static_cast<uint32_t>(first) &&
               classes[i] != CLS_ADDED;
    }

    GBPE_RULE int category(int i) const { return contains(i) ? classes[i] : -1; }

    GBPE_RULE int byte(int i) const { return contains(i) ? lead[i] : -1; }

    GBPE_RULE bool space(int i) const { return category(i) == CLS_S; }

    GBPE_RULE bool punctuation(int i) const { return category(i) == CLS_O; }

    GBPE_RULE bool newline(int i) const { return byte(i) == '\r' || byte(i) == '\n'; }

    // An apostrophe consumed by a punctuation run cannot start a contraction.
    template <bool fold> GBPE_RULE int contraction(int i) const {
        if (byte(i) != '\'' || punctuation(i - 1) || byte(i - 1) == ' ')
            return 0;

        return contraction_length<fold>(byte(i + 1), byte(i + 2));
    }

    template <PretokKind kind> GBPE_RULE bool boundary(int i, const uint32_t* digits) const {
        if (i == first || classes[i] == CLS_ADDED || classes[i - 1] == CLS_ADDED)
            return true;

        constexpr bool legacy = kind == PretokKind::GPT2;
        const auto current = classes[i];
        const auto previous = classes[i - 1];
        if (current == CLS_S) {
            if constexpr (legacy)
                return previous != CLS_S || (contains(i + 1) && !space(i + 1));

            return starts_whitespace(*this, i);
        }

        if (current == CLS_N) {
            if constexpr (legacy)
                return previous != CLS_N && lead[i - 1] != ' ';

            if constexpr (kind == PretokKind::DigitTriplets)
                return (i - digits[i]) % 3 == 0;

            return true;
        }

        if (current == CLS_O)
            return previous != CLS_O && lead[i - 1] != ' ';

        if (previous == CLS_L) {
            // The first letter after a contraction starts a new word.
            return contraction<!legacy>(i - 2) == 1 || contraction<!legacy>(i - 3) == 2;
        }

        if (previous == CLS_S)
            return legacy ? lead[i - 1] != ' ' : newline(i - 1);

        if (previous != CLS_O)
            return true;

        if constexpr (legacy)
            return contraction<false>(i - 1) == 0;

        // A lone non-digit, non-newline prefix attaches to a word.
        return punctuation(i - 2) || byte(i - 2) == ' ';
    }
};

struct WordInput {
    const uint8_t* classes;
    const uint8_t* lead;
    const uint32_t* digits;
    const uint32_t* windows;
    const uint32_t* count;

    template <PretokKind kind> GBPE_RULE bool boundary(uint32_t i) const {
        // The fixed-width scan includes the inactive tail of every graph.
        if (i >= *count)
            return false;

        const WordWindow window{classes, lead, windows, int(*count), int(windows[i])};

        return window.boundary<kind>(i, digits);
    }
};

// Find the next pre-token start, or n for the final span. The caller
// supplies a known boundary and the exclusive prefix sum of boundary flags.
GBPE_HD GBPE_FORCEINLINE uint32_t pretok_next_boundary(const uint32_t* boundary,
                                                       const uint32_t* prefix, uint32_t start,
                                                       uint32_t n) {
    constexpr uint32_t window = 64;
    uint32_t next = start + 1;

    while (next < n && next - start <= window && !boundary[next])
        ++next;
    if (next == n || next - start <= window)
        return next;

    // prefix stays constant through the next boundary itself. Bracket its
    // last occurrence exponentially, then bisect the remaining interval.
    const uint32_t target = prefix[start] + 1;
    uint32_t lo = next - 1;
    uint32_t hi = n;

    for (uint32_t step = window; step < n - lo; step *= 2) {
        if (prefix[lo + step] > target) {
            hi = lo + step;
            break;
        }

        lo += step;
    }

    while (hi - lo > 1) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (prefix[mid] > target)
            hi = mid;
        else
            lo = mid;
    }

    return boundary[lo] ? lo : n;
}

} // namespace gbpe
