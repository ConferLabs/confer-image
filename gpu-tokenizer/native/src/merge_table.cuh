// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "tokenizer.cuh"

namespace gbpe {

struct ProbeResult {
    uint32_t rank;
    uint32_t new_id;
};

// Both layouts separate the first load from collision handling so the
// warp can issue both neighboring lookups before waiting for either result.
// Slot64 packs the pair, result and rank into one word.
struct Slot64 {
    struct Args {
        const uint64_t* __restrict__ slots;
        uint32_t mask;
    };

    struct Pending {
        uint32_t target;
        uint32_t index;
        uint64_t slot;
    };

    static __device__ __forceinline__ void issue(Args table, uint32_t left_id, uint32_t right_id,
                                                 Pending& pending) {
        pending.target = pack_key32(left_id, right_id);
        pending.index = merge_hash_key32(pending.target, table.mask);
        pending.slot = table.slots[pending.index];
    }

    static __device__ __forceinline__ ProbeResult finish(Args table, const Pending& pending) {
        uint32_t index = pending.index;
        uint64_t slot = pending.slot;

#pragma unroll 4
        for (uint32_t probe = 0; probe < merge_probe_limit; ++probe) {
            if (probe > 0)
                slot = table.slots[index];
            uint32_t rank = static_cast<uint32_t>(slot & UINT16_MAX);
            if (rank == UINT16_MAX)
                return {RANK_NONE, TOKEN_DEAD};

            uint32_t key = static_cast<uint32_t>(slot >> 32);
            if (key == pending.target) {
                return {rank, static_cast<uint32_t>((slot >> 16) & UINT16_MAX)};
            }

            index = (index + 1) & table.mask;
        }

        return {RANK_NONE, TOKEN_DEAD};
    }
};

// Slot128 keeps the key and value in separate words for larger vocabularies.
struct Slot128 {
    struct Args {
        const uint64_t* __restrict__ keys;
        const uint64_t* __restrict__ values;
        uint32_t mask;
    };

    struct Pending {
        uint64_t target;
        uint32_t index;
        uint64_t value;
        uint64_t key;
    };

    static __device__ __forceinline__ void issue(Args table, uint32_t left_id, uint32_t right_id,
                                                 Pending& pending) {
        pending.target = pack_key64(left_id, right_id);
        pending.index = merge_hash_key64(pending.target, table.mask);
        // Both loads issue together: the probe waits on one memory latency
        // instead of two in series. keys[index] is in bounds for an empty slot
        // too, and its value is ignored there.
        pending.value = table.values[pending.index];
        pending.key = table.keys[pending.index];
    }

    static __device__ __forceinline__ ProbeResult finish(Args table, const Pending& pending) {
        uint32_t index = pending.index;
        uint64_t value = pending.value, key = pending.key;

#pragma unroll 4
        for (uint32_t probe = 0; probe < merge_probe_limit; ++probe) {
            if (probe > 0) {
                value = table.values[index];
                key = table.keys[index];
            }

            uint32_t rank = static_cast<uint32_t>(value & UINT32_MAX);
            if (rank == UINT32_MAX)
                return {RANK_NONE, TOKEN_DEAD};

            if (key == pending.target) {
                return {rank, static_cast<uint32_t>(value >> 32)};
            }

            index = (index + 1) & table.mask;
        }

        return {RANK_NONE, TOKEN_DEAD};
    }
};

template <typename Slot>
__device__ __forceinline__ ProbeResult probe_pair(typename Slot::Args table, uint32_t left,
                                                  uint32_t right) {
    typename Slot::Pending pending;
    Slot::issue(table, left, right, pending);

    return Slot::finish(table, pending);
}

struct DirectLookup {
    DirectTokens table;
    const uint32_t* starts;
};

// With ignore_merges, a complete vocabulary entry wins before BPE.
// All lanes in the warp take the same path.
__device__ inline bool emit_direct(const DirectLookup& direct, const uint8_t* input, uint32_t start,
                                   uint32_t size, uint32_t* output, uint32_t* count) {
    const auto& table = direct.table;
    if (!table.ids || !size)
        return false;
    if (direct.starts &&
        (direct.starts[start] == synthetic_start || direct.starts[start + size] == synthetic_start))
        return false;

    const bool leader = threadIdx.x % WARP_SIZE == 0;
    const auto id = leader ? table.lookup(input + start, size) : TOKEN_DEAD;
    const auto token = __shfl_sync(UINT32_MAX, id, 0);
    if (token == TOKEN_DEAD)
        return false;

    if (leader) {
        *output = token;
        *count = 1;
    }

    return true;
}

} // namespace gbpe
