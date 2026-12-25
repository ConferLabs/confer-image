// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "cuda_resources.h"
#include "nfc.h"
#include "vocab.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gbpe {

inline constexpr uint32_t tiny_capacity = 2048;

// Warp kernels hold one or two symbols per lane. Larger runs use the overflow path.
constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = 2;
constexpr int BLOCK_THREADS = WARP_SIZE * WARPS_PER_BLOCK;
constexpr int MAX_PRETOKEN_LEN_SHORT = WARP_SIZE;
constexpr int MAX_PRETOKEN_LEN_LONG = 2 * WARP_SIZE;

struct TokenRows;

// Rows describe disjoint ranges in the original UTF-8 input. A merge only
// reduces the symbol count, so the same ranges also bound the scratch output.
struct BucketRows {
    // Literals already have a symbol and contribute no bytes to BPE.
    static constexpr uint32_t literal_length = 0;

    uint32_t capacity;
    uint32_t* starts;
    uint32_t* lengths;
    uint32_t* original;
    uint32_t* count;

    void allocate(DeviceBuffers& buffers, uint32_t rows);
    TokenRows output() const;
};

struct MergeStorage {
    uint32_t* symbols;
    uint32_t* prev;
    uint32_t* next;
    uint64_t* tree;

    // A complete tree has fewer than four slots per input byte even
    // after rounding the number of leaves up to a power of two.
    static constexpr size_t nodes_per_byte = 4;

    GBPE_RULE MergeStorage at(uint32_t base) const {
        return {symbols + base, prev + base, next + base, tree + base * nodes_per_byte};
    }
};

struct BucketCounts;
struct Buckets;

// Each input capacity owns one captured graph and its fixed device workspaces.
class TokenizerCtx {
  public:
    TokenizerCtx(const VocabPack& vocab, uint32_t capacity);
    std::vector<uint32_t> encode(const std::u32string& text, Normalizer& normalizer);

  private:
    void allocate_input();
    void allocate_buckets();
    void allocate_scans();
    void allocate_output();

    struct LaunchConfig {
        uint32_t short_grid = 0;
        uint32_t long_grid = 0;
        uint32_t short_flatten_grid = 0;
        uint32_t long_flatten_grid = 0;
        uint32_t pretok_grid = 0;
        bool tiny_pretok = false;
    };

    LaunchConfig prepare_launch_config() const;
    bool configure_tiny_kernel(int device) const;
    void capture_graph();
    Buckets bucket_views() const;
    void launch_pretokenizer(const LaunchConfig& config);
    void launch_codepoints(TextInput input, uint32_t grid);
    void launch_boundaries(uint32_t grid);
    void launch_spans(TextInput input, Buckets buckets, uint32_t grid);

    struct MergeStreams {
        cudaStream_t long_rows;
        cudaStream_t overflow;
    };

    void launch_merges(const LaunchConfig& config, MergeStreams streams);
    template <typename Slot>
    void launch_buckets(const LaunchConfig& config, MergeStreams streams,
                        typename Slot::Args slots);
    void launch_output(const LaunchConfig& config);
    std::vector<uint32_t> read_output();

    DeviceBuffers buffers;
    const VocabPack vocab;
    // Every span and every output token consumes at least one input byte.
    const uint32_t cap_input_bytes;

    uint8_t* d_text_bytes = nullptr;
    TextHeader* d_header = nullptr;

    // The exclusive scan maps each leading byte to its code point.
    uint32_t* d_is_start = nullptr;
    uint8_t* d_byte_class = nullptr;
    uint32_t* d_byte_scalars = nullptr;
    uint32_t* d_cp_index = nullptr;
    uint32_t* d_literal_ids = nullptr;
    uint32_t* d_lengths = nullptr; // Literal lengths, then span lengths after splitting.

    uint32_t* d_codepoint_count = nullptr;
    uint8_t* d_classes = nullptr;
    uint32_t* d_window_starts = nullptr;
    uint32_t* d_byte_positions = nullptr;
    uint8_t* d_leading_bytes = nullptr;
    uint32_t* d_scalars = nullptr;
    uint32_t* d_split_seeds = nullptr;
    uint32_t* d_run_starts = nullptr;

    // Each boundary starts a span. Its index preserves the original order
    // when the three buckets are flattened back into one sequence.
    uint32_t* d_is_boundary = nullptr;
    uint32_t* d_span_indices = nullptr;
    uint32_t* d_span_count = nullptr;
    BucketCounts* d_bucket_rows = nullptr;

    BucketRows short_rows{};
    BucketRows long_rows{};
    BucketRows overflow_rows{};
    MergeStorage merge_storage{};

    // The device returns the count and both errors in one copy.
    struct EncodeStatus {
        uint32_t token_count;
        uint32_t bucket_error;
        uint32_t normalization_error;

        uint32_t checked_count(uint32_t capacity) const;
    };

    EncodeStatus* d_status = nullptr;
    PinnedBuffer<EncodeStatus> host_status;
    PinnedBuffer<uint32_t> host_tokens;

    // The exclusive scan assigns one output range per original span.
    uint32_t* d_token_counts = nullptr;
    uint32_t* d_token_offsets = nullptr;
    uint32_t* d_out_tokens = nullptr;

    uint8_t* d_scan_temp = nullptr;
    size_t scan_temp_bytes = 0;

    Stream stream;
    ExecutableGraph graph;
};

} // namespace gbpe
