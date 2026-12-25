// Exercise both output schedules with interleaved buckets and stale padding.
#include "token_output.h"

#include <array>
#include <numeric>
#include <stdexcept>

using namespace gbpe;

void check_output(uint32_t row_lanes, uint32_t overflow_lanes) {
    // Each token ID is its expected position. Spans alternate between
    // short, overflow, literal, long, short, long and overflow.
    const uint32_t counts[]{2, 77, 1, 48, 1, 3, 4};
    uint32_t offsets[]{0, 2, 79, 80, 128, 129, 132, 136};
    const uint32_t short_spans[]{0, 2, 4};
    const uint32_t long_spans[]{3, 5};
    const uint32_t overflow_spans[]{6, 1};
    const uint32_t short_starts[]{0, 80, 129};
    const uint32_t long_starts[]{81, 130};
    const uint32_t overflow_starts[]{163, 2};
    const uint32_t spans = 7, short_count = 3, long_count = 2, overflow_count = 2;

    // The first two rows touch. The last row starts after a 33-byte span
    // that contracted to three IDs, leaving a gap in the symbol buffer.
    std::array<uint32_t, 228> symbols;
    symbols.fill(UINT32_MAX);
    std::iota(symbols.begin(), symbols.begin() + 79, 0);
    symbols[80] = 79; // Literal
    std::iota(symbols.begin() + 81, symbols.begin() + 133, 80);
    std::iota(symbols.begin() + 163, symbols.begin() + 167, 132);

    std::array<uint32_t, 137> result;
    result.fill(UINT32_MAX);
    uint32_t size = 0;
    TokenOutput output{
        .short_rows = {short_starts, short_spans, &short_count},
        .long_rows = {long_starts, long_spans, &long_count},
        .overflow = {overflow_starts, overflow_spans, &overflow_count},
        .symbols = symbols.data(),
        .counts = counts,
        .offsets = offsets,
        .spans = &spans,
        .size = &size,
        .tokens = result.data(),
    };
    // A single worker must also handle subsequent rows in its bucket.
    for (uint32_t lane = 0; lane < row_lanes; ++lane) {
        output.copy_rows(output.short_rows, 0, 1, lane, row_lanes);
        output.copy_rows(output.long_rows, 0, 1, lane, row_lanes);
    }

    for (uint32_t lane = 0; lane < overflow_lanes; ++lane)
        output.copy_rows(output.overflow, 0, 1, lane, overflow_lanes);
    output.publish_size();
    if (size != 136 || result.back() != UINT32_MAX)
        throw std::runtime_error("Invalid output extent");

    for (uint32_t i = 0; i < size; ++i)
        if (result[i] != i)
            throw std::runtime_error("Tokens out of order");
}

int main() {
    check_output(1, 32);
    check_output(32, 64);
}
