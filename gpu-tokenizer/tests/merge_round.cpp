// Compare the device's per-thread decisions with one-at-a-time greedy BPE.
// Host loops supply the block scans and reductions, including empty lanes.
#include "merge_boundary.h"
#include "merge_round.h"

#include <algorithm>
#include <array>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace gbpe;
using Symbols = std::vector<uint32_t>;

struct Pair {
    uint32_t rank = RANK_NONE;
    uint32_t new_id = TOKEN_DEAD;
};

using Table = std::array<std::array<Pair, 32>, 32>;

struct TestSlot {
    using Args = const Table&;
    using Pending = Pair;

    static void issue(Args table, uint32_t left, uint32_t right, Pair& result) {
        result = table.at(left).at(right);
    }

    static Pair finish(Args, Pair result) { return result; }
};

Symbols greedy(Symbols ids, const Table& table) {
    for (;;) {
        Pair best;
        size_t index = 0;

        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            const auto pair = table[ids[i]][ids[i + 1]];
            if (pair.rank < best.rank) {
                best = pair;
                index = i;
            }
        }

        if (best.rank == RANK_NONE)
            return ids;

        ids[index] = best.new_id;
        ids.erase(ids.begin() + index + 1);
    }
}

Symbols batched(Symbols ids, const Table& table, uint32_t lanes) {
    uint32_t size = ids.size();
    Symbols ranks(size, OVERFLOW_RANK_STALE), results(size), choices(size);
    Symbols next_ids(size), next_ranks(size), next_results(size);
    PairBuffer input{ids.data(), ranks.data(), results.data()};
    PairBuffer output{next_ids.data(), next_ranks.data(), next_results.data()};

    while (true) {
        const auto width = (size + lanes - 1) / lanes;
        std::vector<MergeSlice> slices;
        uint32_t rank = RANK_NONE;

        for (uint32_t lane = 0; lane < lanes; ++lane) {
            auto& slice =
                slices.emplace_back(input, choices.data(), size, std::min(size, lane * width),
                                    std::min(size, (lane + 1) * width));
            rank = std::min(rank, slice.minimum<TestSlot>(table));
        }

        if (rank == RANK_NONE)
            return Symbols(input.symbols, input.symbols + size);

        uint32_t prefix = 0;

        for (const auto& slice : slices) {
            slice.select(rank, prefix);
            prefix = combine_runs(prefix, slice.trailing_run(rank));
        }

        uint32_t limit = size;

        for (const auto& slice : slices)
            limit = std::min(limit, slice.last_safe_merge<TestSlot>(rank, table));
        uint32_t written = 0;

        for (const auto& slice : slices) {
            slice.compact(limit, output, written);
            written += slice.survivors(limit);
        }

        if (!written || written >= size)
            throw std::runtime_error("Merge round failed to shrink");

        std::swap(input, output);
        size = written;
    }
}

Symbols partitioned(const Symbols& input, const MergeBoundaries& edges, const Table& table) {
    const std::vector<uint8_t> bytes(input.begin(), input.end());
    Symbols result;
    size_t start = 0;

    for (size_t end = 1; end <= bytes.size(); ++end) {
        if (end < bytes.size() &&
            (end < 3 || end + 3 > bytes.size() || !edges.independent(bytes.data() + end)))
            continue;

        const auto part = greedy(Symbols(input.begin() + start, input.begin() + end), table);
        result.insert(result.end(), part.begin(), part.end());
        start = end;
    }

    return result;
}

int main() {
    std::mt19937 random(42);

    for (uint32_t trial = 0; trial < 1000; ++trial) {
        // Shuffle priorities independently of symbol creation so a new
        // neighbor can outrank the pair that produced it.
        std::array<uint32_t, 28> ranks;
        std::iota(ranks.begin(), ranks.end(), 0);
        std::shuffle(ranks.begin(), ranks.end(), random);
        Table table{};
        std::array<std::vector<uint8_t>, 32> bytes;
        auto edges = std::make_unique<MergeBoundaries>();

        for (uint8_t id = 0; id < 4; ++id)
            bytes[id] = {id};

        const auto add = [&](uint32_t left, uint32_t right, uint32_t id) {
            const auto rank = ranks[id - 4];
            table[left][right] = {rank, id};
            bytes[id] = bytes[left];
            bytes[id].insert(bytes[id].end(), bytes[right].begin(), bytes[right].end());
            edges->record(bytes[left], bytes[right], rank);
        };

        add(0, 0, 4);
        add(4, 0, 5);
        add(4, 4, 6);

        for (uint32_t id = 7; id < 32; ++id) {
            uint32_t left, right;
            do {
                left = random() % id;
                right = random() % id;
            } while (table[left][right].rank != RANK_NONE);

            add(left, right, id);
        }

        Symbols input(trial < 3 ? 511 + trial : 1 + random() % 256);
        if (trial % 3)
            for (auto& id : input)
                id = random() % 4;
        const auto expected = greedy(input, table);

        if (partitioned(input, *edges, table) != expected)
            throw std::runtime_error("Partitioned and greedy BPE disagree");

        for (uint32_t lanes : {1, 3, 32, 96})
            if (batched(input, table, lanes) != expected)
                throw std::runtime_error("Parallel and greedy BPE disagree");
    }
}
