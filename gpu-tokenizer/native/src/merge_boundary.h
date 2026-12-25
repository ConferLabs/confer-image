#pragma once

#include "rule_types.h"

#include <algorithm>
#include <vector>

namespace gbpe {

// After the byte scan, distinguish new cuts from original code point starts.
constexpr uint32_t synthetic_start = 2;

struct MergeBoundaries {
    struct Edge {
        uint32_t earliest = RANK_NONE;
        uint32_t pair = RANK_NONE;

        GBPE_RULE bool forces_pair(uint32_t before, uint32_t after) const {
            return pair < before && pair < after;
        }
    };

    Edge edges[256][256];

    // Index the last three bytes of each left operand and the first three
    // of its right operand. A hash collision only prevents a possible cut.
    static constexpr unsigned hash_bits = 24;
    uint32_t crossings[(1u << hash_bits) / 32] = {};

    GBPE_HD static uint32_t hash(uint32_t left, uint32_t right) {
        const uint64_t key = (uint64_t{left} << 32) | right;
        return (key * 0x9e3779b97f4a7c15ULL) >> (64 - hash_bits);
    }

    void record(const std::vector<uint8_t>& left, const std::vector<uint8_t>& right,
                uint32_t rank) {
        auto& edge = edges[left.back()][right.front()];
        edge.earliest = std::min(edge.earliest, rank);
        if (left.size() == 1 && right.size() == 1)
            edge.pair = rank;

        // Build outwards from the cut. The leading one preserves zero bytes.
        uint32_t suffix = 1, prefix = 1;
        for (size_t i = 0; i < 3 && i < left.size(); ++i)
            suffix = (suffix << 8) | left[left.size() - 1 - i];
        for (size_t i = 0; i < 3 && i < right.size(); ++i)
            prefix = (prefix << 8) | right[i];

        const auto bit = hash(suffix, prefix);
        crossings[bit / 32] |= 1u << (bit % 32);
    }

    GBPE_RULE bool independent(const uint8_t* cut) const {
        const auto& edge = edges[cut[-1]][cut[0]];
        if (edge.earliest == RANK_NONE)
            return true;

        // A pair that outranks every possible overlap must merge first.
        // Any later crossing must include both bytes on that side.
        const auto& left = edges[cut[-2]][cut[-1]];
        const auto& right = edges[cut[0]][cut[1]];
        const int min_left =
            left.forces_pair(edges[cut[-3]][cut[-2]].earliest, edge.earliest) ? 2 : 1;
        const int min_right =
            right.forces_pair(edge.earliest, edges[cut[1]][cut[2]].earliest) ? 2 : 1;

        uint32_t suffix = 1;
        for (int i = 1; i <= 3; ++i) {
            suffix = (suffix << 8) | cut[-i];
            if (i < min_left)
                continue;

            uint32_t prefix = 1;
            for (int j = 1; j <= 3; ++j) {
                prefix = (prefix << 8) | cut[j - 1];
                if (j < min_right)
                    continue;

                const auto bit = hash(suffix, prefix);
                if (crossings[bit / 32] & (1u << (bit % 32)))
                    return false;
            }
        }

        return true;
    }
};

} // namespace gbpe
