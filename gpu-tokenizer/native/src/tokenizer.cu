// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#include "tokenizer.cuh"

#include "cuda_check.h"
#include "scans.cuh"
#include "byte_scan.cuh"
#include "split_rules.cuh"
#include "buckets.cuh"
#include "warp_bpe.cuh"
#include "overflow_bpe.cuh"
#include "flatten.cuh"
#include "tiny.cuh"

#include <algorithm>
#include <stdexcept>

namespace gbpe {

static uint32_t work_grid_scale(uint32_t capacity_rows) {
    constexpr uint32_t reference_rows = 1u << 19;
    const uint32_t ratio = (capacity_rows + reference_rows - 1) / reference_rows;
    uint32_t scale = 1;

    while (scale * scale < ratio)
        ++scale;

    return scale;
}

TokenizerCtx::TokenizerCtx(const VocabPack& vocabulary, uint32_t capacity)
    : vocab(vocabulary), cap_input_bytes(capacity) {
    allocate_input();
    allocate_buckets();
    allocate_scans();
    allocate_output();
    check_cuda(cudaStreamCreateWithFlags(stream.out(), cudaStreamNonBlocking));

    // The workspace was initialized on the default stream. Capture runs on
    // nonblocking streams and must see an empty input during warmup.
    check_cuda(cudaStreamSynchronize(nullptr));
    capture_graph();
}

// The raw trie accepts only ASCII. Map other scalars to an impossible
// literal byte, preserving scalar positions until the UTF-8 scan.
__global__ void prepare_literals(const uint32_t* input, uint32_t count, Utf8Buffer output) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        output.bytes[i] = input[i] < 128 ? input[i] : 255;

    if (i == 0)
        output.header->reset(count);
}

static void launch_literals(TextInput input, const VocabPack& vocab, LiteralMatches matches,
                            cudaStream_t stream) {
    const auto grid = (input.capacity + 255) / 256;
    match_literals<<<grid, 256, 0, stream>>>(input, vocab.literals, matches);
    if (vocab.overlapping_literals)
        filter_overlaps<<<1, WARP_SIZE, 0, stream>>>(matches.lengths, &input.header->byte_count);

    expand_literals<<<grid, 256, 0, stream>>>(matches, input.capacity);
}

void RawMatches::match(const uint32_t* input, uint32_t count, Utf8Buffer output,
                       cudaStream_t stream) const {
    const auto grid = (count + 255) / 256;
    prepare_literals<<<grid, 256, 0, stream>>>(input, count, output);
    const TextInput raw{output.bytes, output.header, count};
    launch_literals(raw, *vocab, {ids, lengths, owners}, stream);
    check_cuda(cudaGetLastError());
}

void TokenizerCtx::allocate_input() {
    const size_t bytes = cap_input_bytes;
    buffers.allocate(d_text_bytes, bytes);

    const TextHeader empty{0, 1, {0, 0}};
    buffers.allocate(d_header, 1);
    check_cuda(cudaMemcpy(d_header, &empty, sizeof(empty), cudaMemcpyHostToDevice));

    // The exclusive scan includes a sentinel for the total code point count.
    buffers.allocate_zeroed(d_is_start, bytes + 1);
    buffers.allocate(d_byte_class, bytes);
    buffers.allocate(d_cp_index, bytes + 1);
    buffers.allocate(d_byte_scalars, bytes);

    buffers.allocate_zeroed(d_codepoint_count, 1);
    buffers.allocate_zeroed(d_window_starts, bytes);
    buffers.allocate(d_classes, bytes);
    buffers.allocate(d_byte_positions, bytes);
    buffers.allocate(d_leading_bytes, bytes);
    buffers.allocate(d_scalars, bytes);
    buffers.allocate(d_literal_ids, bytes);
    buffers.allocate(d_lengths, bytes);

    // The digit scan includes the unused tail, even on the empty warmup.
    buffers.allocate_zeroed(d_split_seeds, bytes);
    buffers.allocate(d_run_starts, bytes);
    buffers.allocate(d_is_boundary, bytes);
    buffers.allocate(d_span_indices, bytes);
}

void BucketRows::allocate(DeviceBuffers& buffers, uint32_t rows) {
    capacity = rows;
    buffers.allocate_zeroed(count, 1);
    buffers.allocate(starts, rows);
    buffers.allocate(lengths, rows);
    buffers.allocate(original, rows);
}

TokenRows BucketRows::output() const {
    return {starts, original, count};
}

void TokenizerCtx::allocate_buckets() {
    buffers.allocate(d_bucket_rows, cap_input_bytes);
    buffers.allocate_zeroed(d_span_count, 1);

    // Capacity divided by the shortest possible span bounds each row count.
    short_rows.allocate(buffers, cap_input_bytes);
    long_rows.allocate(buffers, cap_input_bytes / (MAX_PRETOKEN_LEN_SHORT + 1));
    overflow_rows.allocate(buffers, cap_input_bytes / (MAX_PRETOKEN_LEN_LONG + 1));

    buffers.allocate(merge_storage.symbols, cap_input_bytes);
    buffers.allocate(merge_storage.prev, cap_input_bytes);
    buffers.allocate(merge_storage.next, cap_input_bytes);
    buffers.allocate(merge_storage.tree, cap_input_bytes * MergeStorage::nodes_per_byte);
}

void TokenizerCtx::allocate_scans() {
    buffers.allocate_zeroed(d_token_counts, cap_input_bytes + 1);
    buffers.allocate(d_token_offsets, cap_input_bytes + 1);

    // All scans run in order on the same stream. Query CUB once per
    // operation and reserve enough scratch space for the largest one.
    size_t output = 0;
    check_cuda(cub::DeviceScan::ExclusiveSum(nullptr, output, d_token_counts, d_token_offsets,
                                             cap_input_bytes + 1));
    const int count = static_cast<int>(cap_input_bytes);
    size_t starts = 0, boundaries = 0, buckets = 0, digits = 0;
    check_cuda(cub::DeviceScan::ExclusiveSum(nullptr, starts, d_is_start, d_cp_index, count + 1));
    check_cuda(
        cub::DeviceScan::ExclusiveSum(nullptr, boundaries, d_is_boundary, d_span_indices, count));
    check_cuda(
        cub::DeviceScan::InclusiveSum(nullptr, buckets, d_bucket_rows, d_bucket_rows, count));
    check_cuda(cub::DeviceScan::InclusiveScan(nullptr, digits, d_split_seeds, d_run_starts, MaxOp{},
                                              count));
    scan_temp_bytes = std::max({output, starts, boundaries, buckets, digits});
    buffers.allocate(d_scan_temp, scan_temp_bytes);
}

void TokenizerCtx::allocate_output() {
    buffers.allocate(d_out_tokens, cap_input_bytes);
    buffers.allocate_zeroed(d_status, 1);
    check_cuda(cudaMallocHost(host_status.out(), sizeof(EncodeStatus)));
    check_cuda(cudaMallocHost(host_tokens.out(), size_t{cap_input_bytes} * sizeof(uint32_t)));
}

TokenizerCtx::LaunchConfig TokenizerCtx::prepare_launch_config() const {
    int device, sm_count;
    check_cuda(cudaGetDevice(&device));
    check_cuda(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));

    // Each warp owns a row. Limit grid growth to the square root of capacity.
    const auto scale = work_grid_scale(cap_input_bytes);
    const auto merge_limit = sm_count * (192u + 160u * (scale - 1));
    const auto flatten_limit = sm_count * (24u + 20u * (scale - 1));
    const auto blocks = [](uint32_t rows) {
        return (rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    };
    const auto short_blocks = blocks(short_rows.capacity);
    const auto long_blocks = blocks(long_rows.capacity);

    return {
        .short_grid = std::min(short_blocks, merge_limit),
        .long_grid = std::min(long_blocks, merge_limit),
        .short_flatten_grid = std::min(short_blocks, flatten_limit),
        .long_flatten_grid = std::min(long_blocks, flatten_limit),
        .pretok_grid = (cap_input_bytes + 255) / 256,
        .tiny_pretok = configure_tiny_kernel(device),
    };
}

bool TokenizerCtx::configure_tiny_kernel(int device) const {
    if (cap_input_bytes != tiny_capacity || vocab.raw_literals || vocab.overlapping_literals ||
        vocab.pretok_kind == PretokKind::CaseSplit || vocab.pretok_kind == PretokKind::HanSplit)
        return false;

    // The kernel's static block scans share the limit with its dynamic workspace.
    int limit;
    cudaFuncAttributes attributes;
    check_cuda(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    check_cuda(cudaFuncGetAttributes(&attributes, pretok_tiny_kernel));
    if (sizeof(TinyWorkspace) + attributes.sharedSizeBytes > static_cast<size_t>(limit))
        return false;

    check_cuda(cudaFuncSetAttribute(pretok_tiny_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    sizeof(TinyWorkspace)));

    return true;
}

void TokenizerCtx::capture_graph() {
    const auto config = prepare_launch_config();
    const auto main = stream.get();

    // Load all kernels on one stream with an empty input before capture.
    auto warmup = config;
    warmup.short_grid = warmup.long_grid = 1;
    warmup.short_flatten_grid = warmup.long_flatten_grid = 1;
    launch_pretokenizer(warmup);
    launch_merges(warmup, {main, main});
    launch_output(warmup);
    check_cuda(cudaGetLastError());
    check_cuda(cudaStreamSynchronize(main));

    CaptureBranch long_branch, overflow_branch;
    Event fork;
    check_cuda(cudaEventCreateWithFlags(fork.out(), cudaEventDisableTiming));
    graph.capture(main, [&] {
        launch_pretokenizer(config);
        check_cuda(cudaEventRecord(fork.get(), main));
        launch_merges(config, {long_branch.after(fork.get()), overflow_branch.after(fork.get())});
        long_branch.join(main);
        overflow_branch.join(main);
        launch_output(config);
    });
}

Buckets TokenizerCtx::bucket_views() const {
    return {
        .short_rows = short_rows,
        .long_rows = long_rows,
        .overflow = overflow_rows,
        .total = d_span_count,
        .capacity = cap_input_bytes,
        .errors = &d_status->bucket_error,
        .token_counts = d_token_counts,
        .symbols = merge_storage.symbols,
    };
}

void TokenizerCtx::launch_pretokenizer(const LaunchConfig& config) {
    const TextInput input{d_text_bytes, d_header, cap_input_bytes, d_codepoint_count};
    const auto buckets = bucket_views();
    if (config.tiny_pretok) {
        const TinyPretokArgs args{
            .input = input,
            .buckets = buckets,
            .trie = vocab.literals,
            .byte_scalars = d_byte_scalars,
            .scalars = d_scalars,
            .kind = vocab.pretok_kind,
            .group_marks = vocab.group_marks,
        };
        pretok_tiny_kernel<<<1, TINY_PRETOK_THREADS, sizeof(TinyWorkspace), stream.get()>>>(args);

        return;
    }

    if (!vocab.raw_literals)
        launch_literals(input, vocab, {d_literal_ids, d_lengths, d_span_indices}, stream.get());

    launch_codepoints(input, config.pretok_grid);
    launch_boundaries(config.pretok_grid);

    // Only subdivide a direct-match span once it exceeds every vocabulary entry.
    constexpr auto direct_tile = 2 * MAX_TOKEN_BYTES;
    static_assert(direct_tile <= 1024 && tiny_capacity % direct_tile == 0);
    const auto tile = vocab.direct.ids ? direct_tile : WARP_SIZE;
    split_independent<<<cap_input_bytes / tile, tile, 0, stream.get()>>>(
        input, d_byte_positions, vocab.boundaries, d_is_boundary, d_is_start);

    launch_spans(input, buckets, config.pretok_grid);
}

void TokenizerCtx::launch_codepoints(TextInput input, uint32_t grid) {
    const ByteScan bytes{d_is_start, d_byte_class, d_byte_scalars, d_cp_index};
    classify_bytes<<<grid, 256, 0, stream.get()>>>(input, bytes, d_span_indices, vocab.group_marks,
                                                   overflow_rows.count, &d_status->bucket_error);
    check_cuda(cub::DeviceScan::ExclusiveSum(d_scan_temp, scan_temp_bytes, bytes.starts,
                                             bytes.indices, static_cast<int>(input.capacity + 1),
                                             stream.get()));

    const Codepoints output{
        .classes = d_classes,
        .positions = d_byte_positions,
        .leading_bytes = d_leading_bytes,
        .window_starts = d_window_starts,
        .digit_seeds = needs_digit_scan(vocab.pretok_kind) ? d_split_seeds : nullptr,
        .scalars = d_scalars,
    };
    gather_codepoints<<<grid, 256, 0, stream.get()>>>(input, bytes, output,
                                                      folds_long_s(vocab.pretok_kind));
    if (output.digit_seeds)
        check_cuda(cub::DeviceScan::InclusiveScan(d_scan_temp, scan_temp_bytes, output.digit_seeds,
                                                  d_run_starts, MaxOp{},
                                                  static_cast<int>(input.capacity), stream.get()));
}

void TokenizerCtx::launch_boundaries(uint32_t grid) {
    const auto capacity = cap_input_bytes;
    const WordInput words{d_classes, d_leading_bytes, d_run_starts, d_window_starts,
                          d_codepoint_count};
    const bool separate_han = vocab.pretok_kind == PretokKind::HanSplit;

    switch (vocab.pretok_kind) {
    case PretokKind::CaseSplit:
    case PretokKind::HanSplit:
        case_properties<<<grid, 256, 0, stream.get()>>>(d_scalars, d_classes, d_window_starts,
                                                        d_codepoint_count, capacity, d_split_seeds,
                                                        d_is_boundary, separate_han);
        case_boundaries<<<grid, 256, 0, stream.get()>>>(d_scalars, d_split_seeds, d_codepoint_count,
                                                        d_is_boundary, separate_han);
        break;
    case PretokKind::DigitTriplets:
        split_words<PretokKind::DigitTriplets>
            <<<grid, 256, 0, stream.get()>>>(words, capacity, d_is_boundary);
        break;
    case PretokKind::SingleDigit:
        split_words<PretokKind::SingleDigit>
            <<<grid, 256, 0, stream.get()>>>(words, capacity, d_is_boundary);
        break;
    case PretokKind::NumberCjkSpans: {
        seed_spans<<<grid, 256, 0, stream.get()>>>(d_scalars, d_classes, d_run_starts,
                                                   d_codepoint_count, capacity, d_split_seeds,
                                                   d_window_starts);
        check_cuda(cub::DeviceScan::InclusiveScan(d_scan_temp, scan_temp_bytes, d_split_seeds,
                                                  d_run_starts, MaxOp{}, static_cast<int>(capacity),
                                                  stream.get()));
        split_spans<<<grid, 256, 0, stream.get()>>>(d_codepoint_count, capacity, d_is_boundary,
                                                    d_scalars, d_run_starts);
        break;
    }
    case PretokKind::GPT2:
        split_words<PretokKind::GPT2>
            <<<grid, 256, 0, stream.get()>>>(words, capacity, d_is_boundary);
        break;
    default:
        throw std::logic_error("Unsupported pre-tokenizer");
    }
}

void TokenizerCtx::launch_spans(TextInput input, Buckets buckets, uint32_t grid) {
    const auto capacity = input.capacity;
    check_cuda(cub::DeviceScan::ExclusiveSum(d_scan_temp, scan_temp_bytes, d_is_boundary,
                                             d_span_indices, static_cast<int>(capacity),
                                             stream.get()));
    const BucketPlan plan{
        .boundary = d_is_boundary,
        .byte_pos = d_byte_positions,
        .original = d_span_indices,
        .classes = d_classes,
        .literal_ids = d_literal_ids,
        .lengths = d_lengths,
        .rows = d_bucket_rows,
        .overflow_index = d_run_starts,
    };
    classify_spans<<<grid, 256, 0, stream.get()>>>(input, plan, buckets);

    check_cuda(cub::DeviceScan::InclusiveSum(d_scan_temp, scan_temp_bytes, plan.rows, plan.rows,
                                             static_cast<int>(capacity), stream.get()));
    materialize_spans<<<grid, 256, 0, stream.get()>>>(input, plan, buckets);
}

void TokenizerCtx::launch_merges(const LaunchConfig& config, MergeStreams streams) {
    if (vocab.kind == SlotKind::Slot64) {
        launch_buckets<Slot64>(config, streams, {vocab.slots64, vocab.merge_table_mask});
    } else {
        launch_buckets<Slot128>(config, streams,
                                {vocab.keys128, vocab.vals128, vocab.merge_table_mask});
    }
}

template <typename Slot>
void TokenizerCtx::launch_buckets(const LaunchConfig& config, MergeStreams streams,
                                  typename Slot::Args slots) {
    const DirectLookup direct{vocab.direct, config.tiny_pretok ? nullptr : d_is_start};
    bpe_kernel<MAX_PRETOKEN_LEN_SHORT, Slot><<<config.short_grid, BLOCK_THREADS, 0, stream.get()>>>(
        d_text_bytes, short_rows, vocab.byte_to_id, slots, direct, merge_storage.symbols,
        d_token_counts);
    bpe_kernel<MAX_PRETOKEN_LEN_LONG, Slot>
        <<<config.long_grid, BLOCK_THREADS, 0, streams.long_rows>>>(
            d_text_bytes, long_rows, vocab.byte_to_id, slots, direct, merge_storage.symbols,
            d_token_counts);
    overflow_bpe_kernel<Slot><<<OVERFLOW_BPE_GRID, OVERFLOW_BPE_THREADS, 0, streams.overflow>>>(
        d_text_bytes, overflow_rows, vocab.byte_to_id, slots, direct, merge_storage, d_token_counts,
        &d_status->bucket_error);
}

void TokenizerCtx::launch_output(const LaunchConfig& config) {
    const TokenOutput output{
        .short_rows = short_rows.output(),
        .long_rows = long_rows.output(),
        .overflow = overflow_rows.output(),
        .symbols = merge_storage.symbols,
        .counts = d_token_counts,
        .offsets = d_token_offsets,
        .spans = d_span_count,
        .size = &d_status->token_count,
        .tokens = d_out_tokens,
    };
    if (config.tiny_pretok) {
        tiny_tail_kernel<<<1, TINY_PRETOK_THREADS, 0, stream.get()>>>(output);
        return;
    }

    check_cuda(cub::DeviceScan::ExclusiveSum(d_scan_temp, scan_temp_bytes, d_token_counts,
                                             d_token_offsets, cap_input_bytes + 1, stream.get()));
    constexpr uint32_t threads = BLOCK_THREADS;
    const auto short_blocks = config.short_flatten_grid;
    const auto long_blocks = config.long_flatten_grid;
    const auto blocks = short_blocks + long_blocks + OVERFLOW_BPE_BLOCKS;
    flatten_all_kernel<<<blocks, threads, 0, stream.get()>>>(output, short_blocks, long_blocks,
                                                             OVERFLOW_BPE_BLOCKS);
}

std::vector<uint32_t> TokenizerCtx::encode(const std::u32string& text, Normalizer& normalizer) {
    const auto main = stream.get();
    // Raw matching ends before the byte scan and bucketing reuse these arrays.
    const RawMatches raw{
        .vocab = vocab.raw_literals ? &vocab : nullptr,
        .ids = d_byte_scalars,
        .lengths = d_lengths,
        .owners = d_span_indices,
        .byte_ids = d_literal_ids,
    };
    const Utf8Buffer output{d_text_bytes, cap_input_bytes, d_header,
                            &d_status->normalization_error};
    normalizer.stage(text, output, main, vocab.ranked, raw);
    graph.replay(main);

    return read_output();
}

uint32_t TokenizerCtx::EncodeStatus::checked_count(uint32_t capacity) const {
    if (normalization_error == nfc_capacity_exceeded)
        throw NfcCapacity();

    if (normalization_error == nfc_segment_exceeded)
        throw std::length_error("NFC segment overflow");

    if (normalization_error || bucket_error || !token_count || token_count > capacity)
        throw DeviceError("Invalid GPU encoder output");

    return token_count;
}

std::vector<uint32_t> TokenizerCtx::read_output() {
    auto* status = host_status.get();
    check_cuda(cudaMemcpyAsync(status, d_status, sizeof(EncodeStatus), cudaMemcpyDeviceToHost,
                               stream.get()));
    check_cuda(cudaStreamSynchronize(stream.get()));
    const auto count = status->checked_count(cap_input_bytes);

    auto* tokens = host_tokens.get();
    std::vector<uint32_t> ids;
    ids.reserve(count);
    check_cuda(cudaMemcpyAsync(tokens, d_out_tokens, count * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, stream.get()));
    check_cuda(cudaStreamSynchronize(stream.get()));
    ids.assign(tokens, tokens + count);
    std::fill_n(tokens, count, 0u);

    return ids;
}

} // namespace gbpe
