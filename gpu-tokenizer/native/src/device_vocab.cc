// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#include "vocab.h"
#include "cuda_check.h"

#include <algorithm>
#include <memory>
#include <map>
#include <string_view>
#include <stdexcept>

namespace gbpe {
namespace {

// Keep both open-addressed tables at most half full.
uint32_t table_capacity(size_t entries) {
    if (entries > (size_t{1} << 30))
        throw std::length_error("Device table too large");

    uint32_t capacity = 4;

    while (capacity / 2 < entries)
        capacity *= 2;
    return capacity;
}

template <typename IsEmpty> uint32_t merge_slot(uint32_t slot, uint32_t mask, IsEmpty empty) {
    for (uint32_t probe = 0; probe < merge_probe_limit; ++probe) {
        if (empty(slot))
            return slot;

        slot = (slot + 1) & mask;
    }

    throw std::invalid_argument("Merge exceeds the device probe limit");
}

void upload_merges(DeviceBuffers& buffers, VocabPack& vocab, const HostVocab& host) {
    const auto capacity = table_capacity(host.merges.size());
    const auto mask = capacity - 1;
    vocab.merge_table_mask = mask;

    // Rank tables assign one priority to every split of the same result.
    const auto priority = [&](uint32_t index) {
        return host.ranked ? host.merges[index].new_id : index;
    };

    auto boundaries = std::make_unique<MergeBoundaries>();
    for (uint32_t i = 0; i < host.merges.size(); ++i) {
        const auto& rule = host.merges[i];
        const auto& left = host.token_bytes[rule.left_id];
        const auto& right = host.token_bytes[rule.right_id];
        boundaries->record(left, right, priority(i));
    }

    buffers.allocate(vocab.boundaries, 1);
    check_cuda(cudaMemcpy(vocab.boundaries, boundaries.get(), sizeof(MergeBoundaries),
                          cudaMemcpyHostToDevice));

    if (vocab.vocab_size <= UINT16_MAX && host.merges.size() <= UINT16_MAX) {
        vocab.kind = SlotKind::Slot64;
        std::vector<uint64_t> slots(capacity, UINT16_MAX);

        for (uint32_t i = 0; i < host.merges.size(); ++i) {
            const auto& [left, right, result] = host.merges[i];
            const auto start = merge_hash_key32(pack_key32(left, right), mask);
            const auto slot =
                merge_slot(start, mask, [&](uint32_t j) { return slots[j] == UINT16_MAX; });
            slots[slot] = pack_slot64(left, right, result, priority(i));
        }

        buffers.upload(vocab.slots64, slots);
        return;
    }

    vocab.kind = SlotKind::Slot128;
    std::vector<uint64_t> keys(capacity);
    std::vector<uint64_t> values(capacity, UINT32_MAX);

    for (uint32_t i = 0; i < host.merges.size(); ++i) {
        const auto& [left, right, result] = host.merges[i];
        const auto key = pack_key64(left, right);
        const auto start = merge_hash_key64(key, mask);
        const auto slot =
            merge_slot(start, mask, [&](uint32_t j) { return values[j] == UINT32_MAX; });
        keys[slot] = key;
        values[slot] = pack_val64(result, priority(i));
    }

    buffers.upload(vocab.keys128, keys);
    buffers.upload(vocab.vals128, values);
}

struct TrieNode {
    std::map<uint8_t, uint32_t> children;
    uint32_t token = ADDED_MISS;
};

void insert_literal(std::vector<TrieNode>& nodes, const HostVocab::Literal& literal) {
    uint32_t node = 0;

    for (uint8_t byte : literal.content) {
        const auto [child, inserted] = nodes[node].children.emplace(byte, nodes.size());
        node = child->second;
        if (inserted)
            nodes.emplace_back();
    }

    if (nodes[node].token != ADDED_MISS)
        throw std::invalid_argument("Duplicate literal");

    nodes[node].token = literal.id;
}

// Another match can start inside a literal only if one of its interior
// bytes is also a root edge.
bool may_overlap(const std::vector<HostVocab::Literal>& literals,
                 const std::vector<uint32_t>& root) {
    for (const auto& literal : literals) {
        for (uint8_t byte : std::string_view(literal.content).substr(1)) {
            if (root[byte] != ADDED_MISS)
                return true;
        }
    }

    return false;
}

void upload_literals(DeviceBuffers& buffers, VocabPack& vocab, const HostVocab& host) {
    if (host.added_tokens.empty())
        return;

    auto& trie = vocab.literals;
    std::vector<TrieNode> nodes(1);

    for (const auto& literal : host.added_tokens) {
        insert_literal(nodes, literal);
        trie.max_bytes = std::max(trie.max_bytes, static_cast<uint32_t>(literal.content.size()));
    }

    std::vector<uint32_t> root(256, ADDED_MISS);

    for (const auto& [byte, child] : nodes.front().children)
        root[byte] = child;
    vocab.overlapping_literals = may_overlap(host.added_tokens, root);

    std::vector<uint32_t> edge_begin(nodes.size());
    std::vector<uint16_t> edge_count(nodes.size());
    std::vector<uint32_t> terminal(nodes.size());
    std::vector<uint64_t> edges;
    edges.reserve(nodes.size() - 1);

    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& node = nodes[i];
        edge_begin[i] = static_cast<uint32_t>(edges.size());
        edge_count[i] = static_cast<uint16_t>(node.children.size());
        terminal[i] = node.token;

        for (const auto& [byte, child] : node.children)
            edges.push_back((uint64_t{child} << 8) | byte);
    }

    trie.nodes = static_cast<uint32_t>(nodes.size());
    buffers.upload(trie.root, root);
    buffers.upload(trie.edge_begin, edge_begin);
    buffers.upload(trie.edge_count, edge_count);
    buffers.upload(trie.terminal, terminal);
    buffers.upload(trie.edges, edges);
}

// With ignore_merges a complete vocabulary match wins over greedy BPE.
// Store the original bytes to verify hits in the direct lookup table.
void upload_direct_tokens(DeviceBuffers& buffers, DirectTokens& direct, const HostVocab& host) {
    const auto capacity = table_capacity(host.token_bytes.size());
    const auto mask = capacity - 1;
    std::vector<uint64_t> hashes(capacity);
    std::vector<uint32_t> ids(capacity, TOKEN_DEAD);
    std::vector<uint32_t> offsets(host.token_bytes.size());
    std::vector<uint16_t> lengths(host.token_bytes.size());
    std::vector<uint8_t> bytes;

    for (uint32_t id = 0; id < host.model_vocab_size; ++id) {
        const auto& token = host.token_bytes.at(id);
        if (token.size() > UINT16_MAX || bytes.size() > UINT32_MAX - token.size())
            throw std::invalid_argument("Token data exceeds device capacity");

        offsets[id] = static_cast<uint32_t>(bytes.size());
        lengths[id] = static_cast<uint16_t>(token.size());
        bytes.insert(bytes.end(), token.begin(), token.end());

        const auto hash = raw_token_hash64(token.data(), lengths[id]);
        auto slot = raw_token_hash_slot(hash, mask);

        while (ids[slot] != TOKEN_DEAD)
            slot = (slot + 1) & mask;
        hashes[slot] = hash;
        ids[slot] = id;
    }

    buffers.upload(direct.bytes, bytes);
    buffers.upload(direct.offsets, offsets);
    buffers.upload(direct.lengths, lengths);
    buffers.upload(direct.hashes, hashes);
    buffers.upload(direct.ids, ids);
    direct.mask = mask;
}

} // namespace

DeviceVocabulary::DeviceVocabulary(const HostVocab& host) {
    pack.vocab_size = static_cast<uint32_t>(host.token_bytes.size());
    pack.raw_literals = host.normalizer_kind == NormalizerKind::NFC && !host.added_tokens.empty();
    pack.ranked = host.ranked;
    pack.group_marks = host.group_marks;
    pack.pretok_kind = host.regex_kind;

    upload_merges(buffers, pack, host);
    buffers.upload(pack.byte_to_id, host.byte_to_id);
    upload_literals(buffers, pack, host);
    if (host.ignore_merges)
        upload_direct_tokens(buffers, pack.direct, host);
}

} // namespace gbpe
