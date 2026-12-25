// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include <cstdint>

// Only the standalone C++ differential tests compile device rules on the host.
#ifdef __CUDACC__
#define GBPE_RULE __device__
#define GBPE_HD __host__ __device__
#define GBPE_FORCEINLINE __forceinline__
#else
#define GBPE_RULE
#define GBPE_HD
#define GBPE_FORCEINLINE inline
#endif

namespace gbpe {

constexpr uint32_t MAX_TOKEN_BYTES = 512;

enum class PretokKind : uint8_t {
    GPT2 = 0,
    DigitTriplets = 1,
    SingleDigit = 2,
    NumberCjkSpans = 3,
    CaseSplit,
    HanSplit
};

GBPE_HD constexpr bool folds_long_s(PretokKind kind) {
    return kind == PretokKind::DigitTriplets || kind == PretokKind::SingleDigit;
}

GBPE_HD constexpr bool needs_digit_scan(PretokKind kind) {
    return kind == PretokKind::DigitTriplets || kind == PretokKind::NumberCjkSpans;
}

// All ones denotes a missing rank or a symbol consumed by a merge.
constexpr uint32_t RANK_NONE = 0xFFFFFFFFu;
constexpr uint32_t TOKEN_DEAD = 0xFFFFFFFFu;

} // namespace gbpe
