// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "warp_bpe.cuh"

namespace gbpe {

// Spans longer than 64 bytes use a tournament tree. Each greedy merge
// invalidates at most three paths to the root. Comparing (rank, index)
// preserves left-to-right tie breaking when two pairs have the same rank.
//
// Each warp reserves 8 KiB for the tree and 6 KiB for symbols and links.
// Three warps fit within the 48 KiB static shared memory limit. Longer
// spans use the global-memory path in parallel_bpe.cuh.
constexpr uint32_t OVERFLOW_BPE_WARPS_PER_BLOCK = 3;
constexpr uint32_t OVERFLOW_BPE_BLOCKS = 264;
constexpr uint32_t OVERFLOW_BPE_THREADS = WARP_SIZE * OVERFLOW_BPE_WARPS_PER_BLOCK;

constexpr uint32_t OVERFLOW_SMEM_MAX_LEN = 512;

struct WarpStorage {
    uint32_t symbols[OVERFLOW_SMEM_MAX_LEN];
    uint32_t prev[OVERFLOW_SMEM_MAX_LEN];
    uint32_t next[OVERFLOW_SMEM_MAX_LEN];
    uint64_t tree[2 * OVERFLOW_SMEM_MAX_LEN];

    __device__ MergeStorage view() { return {symbols, prev, next, tree}; }
};

__device__ __forceinline__ uint64_t pack_rank_idx(uint32_t rank, uint32_t idx) {
    return (static_cast<uint64_t>(rank) << 32) | static_cast<uint64_t>(idx);
}

__device__ inline void update_parent(uint64_t* tree, uint32_t parent) {
    const auto left = tree[2 * parent];
    const auto right = tree[2 * parent + 1];
    tree[parent] = left < right ? left : right;
}

struct ChangedLeaves {
    uint32_t right = UINT32_MAX;
    uint32_t before = UINT32_MAX;
};

// Lanes 0, 1 and 2 trace the winner, its removed neighbor and its predecessor.
// When paths meet, only the lowest lane writes the shared parent.
__device__ __forceinline__ void rebuild_paths(uint64_t* tree, uint32_t leaf_count, uint32_t lane,
                                              uint32_t left, ChangedLeaves changed) {
    __syncwarp();
    const auto right = __shfl_sync(UINT32_MAX, changed.right, 0);
    const auto before = __shfl_sync(UINT32_MAX, changed.before, 0);
    uint32_t node = 0;
    if (lane == 0)
        node = leaf_count + left;
    if (lane == 1 && right != UINT32_MAX)
        node = leaf_count + right;
    if (lane == 2 && before != UINT32_MAX)
        node = leaf_count + before;

    for (uint32_t width = leaf_count; width > 1; width >>= 1) {
        const uint32_t parent = node >> 1;
        const uint32_t parent0 = __shfl_sync(UINT32_MAX, parent, 0);
        const uint32_t parent1 = __shfl_sync(UINT32_MAX, parent, 1);
        const bool owns_parent =
            parent != 0 && (lane == 0 || parent != parent0) && (lane < 2 || parent != parent1);
        if (owns_parent)
            update_parent(tree, parent);
        __syncwarp();
        node = parent;
    }
}

template <typename Slot>
__device__ __forceinline__ void build_merge_tree(MergeStorage work, uint32_t len,
                                                 uint32_t leaf_count, uint32_t lane,
                                                 typename Slot::Args table) {
    auto* tree = work.tree;
    // Initial adjacent-pair ranks become the tree leaves. Padding leaves
    // carry RANK_NONE so they can never win a real reduction.
    for (uint32_t i = lane; i < leaf_count; i += WARP_SIZE) {
        uint32_t rank = RANK_NONE;
        if (i + 1 < len) {
            rank = probe_pair<Slot>(table, work.symbols[i], work.symbols[i + 1]).rank;
        }

        tree[leaf_count + i] = pack_rank_idx(rank, i);
    }

    __syncwarp();

    // Build one complete-tree level at a time. Every child level is fully
    // visible before any lane consumes it to build the next parent level.
    for (uint32_t width = leaf_count >> 1; width > 0; width >>= 1) {
        for (uint32_t i = lane; i < width; i += WARP_SIZE)
            update_parent(tree, width + i);
        __syncwarp();
    }
}

// Only lane zero mutates the linked list and the three affected leaves.
template <typename Slot>
__device__ __forceinline__ ChangedLeaves merge_winner(MergeStorage work, uint32_t size,
                                                      uint32_t leaf_count, uint32_t left,
                                                      typename Slot::Args table, uint32_t* errors) {
    auto [symbols, prev, next, tree] = work;
    auto* leaves = tree + leaf_count;
    const auto right = next[left];
    if (right >= size || symbols[right] == TOKEN_DEAD) {
        // Invalidate the leaf so replay can finish and report the error.
        atomicAdd(errors, 1u);
        leaves[left] = pack_rank_idx(RANK_NONE, left);

        return {};
    }

    const auto before = prev[left];
    const auto after = next[right];
    const auto result = probe_pair<Slot>(table, symbols[left], symbols[right]).new_id;
    symbols[left] = result;
    symbols[right] = TOKEN_DEAD;
    next[left] = after;
    if (after != UINT32_MAX)
        prev[after] = left;

    const auto rank =
        after == UINT32_MAX ? RANK_NONE : probe_pair<Slot>(table, result, symbols[after]).rank;
    leaves[left] = pack_rank_idx(rank, left);
    leaves[right] = pack_rank_idx(RANK_NONE, right);
    if (before != UINT32_MAX) {
        const auto prior = probe_pair<Slot>(table, symbols[before], result);
        leaves[before] = pack_rank_idx(prior.rank, before);
    }

    return {right, before};
}

template <typename Slot>
__device__ __forceinline__ void merge_in_order(MergeStorage work, uint32_t size, uint32_t leaves,
                                               uint32_t lane, typename Slot::Args table,
                                               uint32_t* errors) {
    build_merge_tree<Slot>(work, size, leaves, lane, table);

    for (uint32_t step = 1; step < size; ++step) {
        const uint64_t root = lane == 0 ? work.tree[1] : 0;
        const auto best = __shfl_sync(UINT32_MAX, root, 0);
        if (static_cast<uint32_t>(best >> 32) == RANK_NONE)
            break;

        const auto left = static_cast<uint32_t>(best);
        ChangedLeaves changed;
        if (lane == 0)
            changed = merge_winner<Slot>(work, size, leaves, left, table, errors);
        rebuild_paths(work.tree, leaves, lane, left, changed);
    }
}

// One warp performs ordered merges. Input may be raw bytes or symbols
// left over from parallel rounds. Read each symbol before reusing its slot.
template <typename Slot, typename ReadSymbol>
__device__ __forceinline__ void ordered_bpe(MergeStorage work, ReadSymbol read, uint32_t size,
                                            typename Slot::Args table, uint32_t* output,
                                            uint32_t* count, uint32_t* errors) {
    const auto lane = threadIdx.x % WARP_SIZE;

    for (uint32_t i = lane; i < size; i += WARP_SIZE) {
        const uint32_t symbol = read(i);
        work.symbols[i] = symbol;
        work.prev[i] = i == 0 ? UINT32_MAX : i - 1;
        work.next[i] = i + 1 < size ? i + 1 : UINT32_MAX;
    }

    __syncwarp();
    uint32_t leaves = 1;

    while (leaves < size)
        leaves *= 2;
    merge_in_order<Slot>(work, size, leaves, lane, table, errors);
    if (lane == 0) {
        // In-place compaction is safe because the write cursor never overtakes i.
        uint32_t written = 0;

        for (uint32_t i = 0; i < size; ++i) {
            const auto symbol = work.symbols[i];
            if (symbol != TOKEN_DEAD)
                output[written++] = symbol;
        }

        *count = written;
    }

    __syncwarp();
}

} // namespace gbpe
