// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#pragma once

#include "pretok_boundary.h"

namespace gbpe {

#include "gbpe_class_table.h"

// These ranges follow the split expressions, independently of Unicode categories.
GBPE_RULE inline bool in_cjk_range(uint32_t cp) {
    return (cp >= 0x4e00 && cp <= 0x9fa5) || (cp >= 0x3040 && cp <= 0x30ff);
}

GBPE_RULE inline bool ascii_letter(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

GBPE_RULE inline bool ascii_punctuation(uint32_t cp) {
    return (cp >= 0x21 && cp <= 0x2f) || (cp >= 0x3a && cp <= 0x40) || (cp >= 0x5b && cp <= 0x60) ||
           (cp >= 0x7b && cp <= 0x7e);
}

// Each block covers 256 code points. Narrow leaves pack four classes per byte.
GBPE_RULE GBPE_FORCEINLINE uint8_t character_class(uint32_t cp) {
    if (cp > GBPE_CLASS_MAX_CP)
        return CLS_O;

    const auto leaf = gbpe_class_blocks[cp >> 8];
    const auto offset = cp & 0xffu;
    const auto packed = gbpe_class_leaves[leaf * 64 + offset / 4];

    return (packed >> (2 * (offset % 4))) & 3u;
}

GBPE_RULE GBPE_FORCEINLINE uint8_t unicode_properties(uint32_t cp) {
    if (cp > GBPE_CLASS_MAX_CP)
        return 0;

    const auto leaf = gbpe_wide_blocks[cp >> 8];

    return gbpe_wide_leaves[leaf * 256 + (cp & 0xffu)];
}

} // namespace gbpe
