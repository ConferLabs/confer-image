// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "rule_types.h"

namespace gbpe {

inline constexpr uint32_t max_scalars = 1u << 20;
inline constexpr uint32_t rank_window = 400000;
inline constexpr uint32_t rank_run_limit = 25000;

struct TextHeader {
    // Each fixed window and each full whitespace or non-whitespace run
    // adds at most one cut. The last offset is the end of the input.
    static constexpr uint32_t max_windows =
        1 + max_scalars / rank_window + max_scalars / rank_run_limit;
    uint32_t byte_count;
    uint32_t windows;
    uint32_t offsets[max_windows + 1];

    GBPE_HD void reset(uint32_t size) {
        byte_count = size;
        windows = 1;
        offsets[0] = 0;
        offsets[1] = size;
    }
};

struct TextInput {
    const uint8_t* text;
    const TextHeader* header;
    uint32_t capacity;
    uint32_t* codepoints = nullptr;

    // Each rank window is independent. Find the last offset at or before i.
    GBPE_RULE uint32_t window(uint32_t i) const {
        uint32_t first = 0;
        uint32_t last = header->windows - 1;

        while (first < last) {
            const auto mid = first + (last - first + 1) / 2;
            if (header->offsets[mid] <= i)
                first = mid;
            else
                last = mid - 1;
        }

        return first;
    }

    GBPE_RULE uint32_t window_end(uint32_t i) const { return header->offsets[window(i) + 1]; }
};

constexpr uint32_t ADDED_MISS = UINT32_MAX;

struct LiteralTrie {
    uint32_t* root = nullptr;
    uint32_t* edge_begin = nullptr;
    uint16_t* edge_count = nullptr;
    uint32_t* terminal = nullptr;
    uint64_t* edges = nullptr;
    uint32_t nodes = 0;
    uint32_t max_bytes = 0;

    // Edges are sorted by byte and packed as (next_node << 8) | byte.
    GBPE_RULE uint32_t child(uint32_t node, uint8_t byte) const {
        uint32_t first = edge_begin[node];
        uint32_t last = first + edge_count[node];

        while (last - first > 8) {
            const auto mid = first + (last - first) / 2;
            const auto key = static_cast<uint8_t>(edges[mid]);
            if (key < byte)
                first = mid + 1;
            else if (key > byte)
                last = mid;
            else
                return static_cast<uint32_t>(edges[mid] >> 8);
        }

        for (uint32_t i = first; i < last; ++i) {
            const auto edge = edges[i];
            const auto key = static_cast<uint8_t>(edge);
            if (key == byte)
                return static_cast<uint32_t>(edge >> 8);

            if (key > byte)
                break;
        }

        return ADDED_MISS;
    }
};

struct LiteralMatches {
    uint32_t* ids;
    uint32_t* lengths;
    uint32_t* owners;

    // The last terminal visited is the longest match inside this window.
    GBPE_RULE void find(uint32_t i, const TextInput& input, const LiteralTrie& trie) const {
        if (i >= input.capacity)
            return;

        ids[i] = ADDED_MISS;
        lengths[i] = 0;
        owners[i] = 0;
        if (i >= input.header->byte_count || !trie.nodes)
            return;

        auto node = trie.root[input.text[i]];
        if (node >= trie.nodes)
            return;

        const auto available = input.window_end(i) - i;
        const auto limit = available < trie.max_bytes ? available : trie.max_bytes;
        auto best = trie.terminal[node];
        uint32_t length = best == ADDED_MISS ? 0 : 1;

        for (uint32_t offset = 1; offset < limit; ++offset) {
            node = trie.child(node, input.text[i + offset]);
            if (node >= trie.nodes)
                break;

            if (trie.terminal[node] != ADDED_MISS) {
                best = trie.terminal[node];
                length = offset + 1;
            }
        }

        ids[i] = best;
        lengths[i] = length;
    }

    // Only disjoint matches reach this stage. Zero denotes an unclaimed byte.
    GBPE_RULE void expand(uint32_t i, uint32_t capacity) const {
        if (i >= capacity)
            return;

        const auto end = lengths[i] <= capacity - i ? i + lengths[i] : capacity;

        for (auto pos = i; pos < end; ++pos)
            owners[pos] = i + 1;
    }
};

} // namespace gbpe
