// Link with vocab.cc, device_vocab.cc and CUDA headers only. Simulate every failed allocation
// and copy independently, including partial initialization of the added trie.
#include "cuda_check.h"
#include "vocab.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace {
int calls;
int fail_at;
int live;
} // namespace

cudaError_t cudaMalloc(void** out, size_t bytes) {
    if (++calls == fail_at)
        return cudaErrorMemoryAllocation;

    *out = std::malloc(bytes);
    if (!*out)
        throw std::bad_alloc();

    ++live;

    return cudaSuccess;
}

cudaError_t cudaFree(void* ptr) {
    if (ptr)
        --live;
    std::free(ptr);

    return cudaSuccess;
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t size, cudaMemcpyKind) {
    if (++calls == fail_at)
        return cudaErrorInvalidValue;

    std::memcpy(dst, src, size);

    return cudaSuccess;
}

const char* cudaGetErrorString(cudaError_t) {
    return "injected failure";
}

gbpe::HostVocab merge_vocabulary(size_t vocabulary_size) {
    gbpe::HostVocab model;
    model.token_bytes = {{'a'}, {'b'}, {'a', 'b'}};
    model.token_bytes.resize(vocabulary_size);

    return model;
}

// A single rule occupies its initial slot, with no collision probes.
void check_merge_priority(size_t vocabulary_size, bool ranked, uint32_t expected) {
    auto model = merge_vocabulary(vocabulary_size);
    model.regex_kind = gbpe::PretokKind::HanSplit;
    model.ranked = ranked;
    model.merges.push_back({0, 1, 2});
    gbpe::DeviceVocabulary vocabulary(model);

    const auto& table = vocabulary.pack;
    const auto mask = table.merge_table_mask;
    uint32_t priority;
    if (table.kind == gbpe::SlotKind::Slot64) {
        const auto index = gbpe::merge_hash_key32(gbpe::pack_key32(0, 1), mask);
        priority = table.slots64[index] & UINT16_MAX;
    } else {
        const auto index = gbpe::merge_hash_key64(gbpe::pack_key64(0, 1), mask);
        priority = table.vals128[index] & UINT32_MAX;
    }

    if (priority != expected)
        throw std::logic_error("Incorrect merge priority");
}

// Identical keys force the longest possible probe chain in both layouts.
void check_probe_limit(size_t vocabulary_size) {
    auto model = merge_vocabulary(vocabulary_size);
    model.merges.resize(gbpe::merge_probe_limit, {0, 1, 2});
    gbpe::DeviceVocabulary accepted(model);

    model.merges.push_back({0, 1, 2});
    try {
        gbpe::DeviceVocabulary rejected(model);
    } catch (const std::invalid_argument&) {
        return;
    }

    throw std::logic_error("Accepted an unreachable merge");
}

void check_direct_collision() {
    gbpe::HostVocab model;
    model.token_bytes = {{'a', 'x'}, {'a', 'b'}};
    model.model_vocab_size = 2;
    model.ignore_merges = true;
    gbpe::DeviceVocabulary vocabulary(model);

    // Force two candidates with the same hash and length into adjacent slots.
    const auto& table = vocabulary.pack.direct;
    const uint8_t text[] = {'a', 'b'};
    const auto hash = gbpe::raw_token_hash64(text, sizeof(text));
    const auto first = gbpe::raw_token_hash_slot(hash, table.mask);
    const auto second = (first + 1) & table.mask;
    table.hashes[first] = table.hashes[second] = hash;
    table.ids[first] = 0;
    table.ids[second] = 1;
    if (table.lookup(text, sizeof(text)) != 1)
        throw std::logic_error("Direct lookup accepted a hash collision");
}

void check_literal_windows() {
    gbpe::HostVocab model;
    model.added_tokens = {{0, "a"}, {1, "ab"}, {2, "abc"}};
    gbpe::DeviceVocabulary vocabulary(model);

    const uint8_t text[] = {'a', 'b', 'c', 'a', 'b', 'c'};
    constexpr uint32_t length = std::size(text);
    const gbpe::TextHeader header{length, 2, {0, 2, 6}};
    const gbpe::TextInput input{text, &header, length};
    uint32_t ids[length], lengths[length], owners[length];
    const gbpe::LiteralMatches matches{ids, lengths, owners};

    for (uint32_t i = 0; i < length; ++i)
        matches.find(i, input, vocabulary.pack.literals);

    for (uint32_t i = 0; i < length; ++i)
        matches.expand(i, length);

    if (ids[0] != 1 || lengths[0] != 2 || owners[2] != 0)
        throw std::logic_error("Literal crossed a window boundary");

    if (ids[3] != 2 || lengths[3] != 3 || owners[5] != 4)
        throw std::logic_error("Expected the longest literal");
}

int main(int argc, char** argv) {
    if (argc != 2)
        return 1;

    check_direct_collision();
    check_literal_windows();

    for (size_t size : {256, 65536}) {
        check_merge_priority(size, false, 0);
        check_merge_priority(size, true, 2);
        check_probe_limit(size);
    }

    std::ifstream file(argv[1]);
    std::string asset(std::istreambuf_iterator<char>(file), {});
    auto model = gbpe::load_vocabulary(asset);

    for (bool direct : {false, true}) {
        model.ignore_merges = direct;

        for (fail_at = 1;; ++fail_at) {
            calls = 0;
            bool failed = false;
            try {
                gbpe::DeviceVocabulary vocabulary(model);
            } catch (const gbpe::DeviceError&) {
                failed = true;
            }

            if (live != 0 || failed != (calls == fail_at))
                return 2;

            if (!failed)
                break;
        }

        std::cout << "Verified " << calls << " failure points and clean teardown\n";
    }
}
