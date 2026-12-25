// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "device_buffers.h"
#include "merge_boundary.h"
#include "rule_types.h"
#include "text_input.h"

#include <cstdint>
#include <string>
#include <vector>

namespace gbpe {

// Insertion and lookup must agree on how far a merge can be displaced.
inline constexpr uint32_t merge_probe_limit = 64;

enum class NormalizerKind : uint8_t {
    None = 0,
    NFC = 1,
};

// Byte-level BPE vocabulary decoded from tokenizer.json.
struct HostVocab {
    std::vector<std::vector<uint8_t>> token_bytes;
    uint32_t model_vocab_size = 0; // excludes added-only decoder entries

    // Seed each pre-token with the vocabulary ID for each input byte.
    std::vector<uint32_t> byte_to_id; // size 256

    // Merge rules in rank order: merges[r] = (left_id, right_id, new_id).
    struct Merge {
        uint32_t left_id;
        uint32_t right_id;
        uint32_t new_id;
    };

    std::vector<Merge> merges;

    bool ranked = false;
    bool group_marks = false;
    PretokKind regex_kind = PretokKind::GPT2;

    // HF normalizer applied before pre-tokenization.
    NormalizerKind normalizer_kind = NormalizerKind::None;

    // HF BPE `ignore_merges`: when true, a complete pre-token already present
    // in the model vocabulary is emitted directly before ordinary greedy BPE.
    bool ignore_merges = false;

    // Literal tokens recognized before byte-level splitting.
    struct Literal {
        uint32_t id;
        std::string content;
    };

    std::vector<Literal> added_tokens;
};

HostVocab load_vocabulary(const std::string& asset);

// Slot64: both ids fit in 16 bits, rank fits in 16 bits.
//   slot = (left << 48) | (right << 32) | (new_id << 16) | rank
inline GBPE_HD uint32_t pack_key32(uint32_t left, uint32_t right) {
    return (left << 16) | (right & UINT16_MAX);
}

inline GBPE_HD uint64_t pack_slot64(uint32_t left, uint32_t right, uint32_t new_id, uint32_t rank) {
    uint64_t key = static_cast<uint64_t>(pack_key32(left, right)) << 32;
    uint64_t val = (static_cast<uint64_t>(new_id & 0xFFFFu) << 16) | (rank & 0xFFFFu);

    return key | val;
}

// Murmur3-style integer finalizer on the 32-bit key.
inline GBPE_HD uint32_t merge_hash_key32(uint32_t key, uint32_t mask) {
    uint32_t x = key;
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;

    return x & mask;
}

// Slot128 stores each pair and its result in separate 64-bit words.
inline GBPE_HD uint64_t pack_key64(uint32_t left, uint32_t right) {
    return (uint64_t{left} << 32) | right;
}

inline GBPE_HD uint64_t pack_val64(uint32_t new_id, uint32_t rank) {
    return (uint64_t{new_id} << 32) | rank;
}

// 64-bit Murmur3-style finalizer.
inline GBPE_HD uint32_t merge_hash_key64(uint64_t key, uint32_t mask) {
    uint64_t x = key;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;

    return static_cast<uint32_t>(x) & mask;
}

inline GBPE_HD uint64_t raw_token_hash64(const uint8_t* bytes, uint32_t len) {
    uint64_t h = 1469598103934665603ULL;

    for (uint32_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ULL;
    }

    h ^= static_cast<uint64_t>(len);
    h *= 0x9E3779B185EBCA87ULL;

    return h;
}

inline GBPE_HD uint32_t raw_token_hash_slot(uint64_t hash, uint32_t mask) {
    return merge_hash_key64(hash, mask);
}

// Small vocabularies pack each merge into one word. Larger ones store
// keys and values in separate arrays.
enum class SlotKind : uint8_t { Slot64, Slot128 };

struct DirectTokens {
    uint64_t* hashes = nullptr;
    uint32_t* ids = nullptr;
    uint32_t mask = 0;
    uint8_t* bytes = nullptr;
    uint32_t* offsets = nullptr;
    uint16_t* lengths = nullptr;

    // A hash hit is only a candidate. Check the complete pre-token.
    GBPE_RULE uint32_t lookup(const uint8_t* text, uint32_t size) const {
        const auto hash = raw_token_hash64(text, size);
        auto slot = raw_token_hash_slot(hash, mask);

        for (uint32_t probe = 0; probe <= mask; ++probe) {
            const auto id = ids[slot];
            if (id == TOKEN_DEAD)
                break;

            if (hashes[slot] == hash && matches(id, text, size))
                return id;

            slot = (slot + 1) & mask;
        }

        return TOKEN_DEAD;
    }

  private:
    GBPE_RULE bool matches(uint32_t id, const uint8_t* text, uint32_t size) const {
        if (lengths[id] != size)
            return false;

        const auto* candidate = bytes + offsets[id];

        for (uint32_t i = 0; i < size; ++i)
            if (candidate[i] != text[i])
                return false;

        return true;
    }
};

struct VocabPack {
    PretokKind pretok_kind = PretokKind::GPT2;
    bool ranked = false;
    bool group_marks = false;
    bool overlapping_literals = false;
    bool raw_literals = false;
    LiteralTrie literals;

    uint32_t vocab_size = 0;
    uint32_t* byte_to_id = nullptr;
    MergeBoundaries* boundaries = nullptr;
    SlotKind kind = SlotKind::Slot64;
    uint32_t merge_table_mask = 0;
    uint64_t* slots64 = nullptr;
    uint64_t* keys128 = nullptr;
    uint64_t* vals128 = nullptr;

    DirectTokens direct;
};

// The graph contexts borrow this storage and must be destroyed first.
struct DeviceVocabulary {
    VocabPack pack{};
    explicit DeviceVocabulary(const HostVocab& host);
    DeviceVocabulary(const DeviceVocabulary&) = delete;
    DeviceVocabulary& operator=(const DeviceVocabulary&) = delete;

  private:
    DeviceBuffers buffers;
};

} // namespace gbpe
