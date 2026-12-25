#pragma once

#include "rule_types.h"

namespace json {

using uint = unsigned int;

enum Mode : uint {
    Disabled,
    Reasoning,
    Root,
    Object,
    Array,
    Key,
    Colon,
    Value,
    After,
    Complete,
    Stopped,
    String,
    Escape,
    Hex4,
    Hex3,
    Hex2,
    Hex1,
    Utf3,
    Utf2,
    Utf1,
    Minus,
    Zero,
    Integer,
    Dot,
    Fraction,
    Exponent,
    Sign,
    Digits,
    TrueR,
    TrueU,
    TrueE,
    FalseA,
    FalseL,
    FalseS,
    FalseE,
    NullU,
    NullL,
    NullEnd,
    ModeCount
};

struct State {
    Mode mode;
    uint key;
    uint depth; // One stack bit per container, set for arrays.
};

struct Record {
    int id;
    unsigned short length;
    unsigned char special;
    unsigned char bytes[gbpe::MAX_TOKEN_BYTES];
};

struct Mask {
    uint accepted;
    uint dynamic;
};

GBPE_HD constexpr uint words_for(uint bits) {
    return (bits + 31) / 32;
}

constexpr uint context_count = 2 * ModeCount; // Key and value strings.
constexpr uint state_words = sizeof(State) / sizeof(uint);
constexpr uint token_words = words_for(gbpe::MAX_TOKEN_BYTES);

// One extra word keeps a truncated suffix distinct from the root.
// Drafts may both inspect inherited frames and push a full token of new ones.
constexpr uint suffix_words = token_words + 1;
constexpr uint scratch_words = 2 * suffix_words;

struct Snapshot {
    State state;
    uint slot;
    uint stack[suffix_words];
};

constexpr uint snapshot_words = sizeof(Snapshot) / sizeof(uint);

static_assert(sizeof(State) == state_words * sizeof(uint));
static_assert(sizeof(Snapshot) == snapshot_words * sizeof(uint));
static_assert(sizeof(Mask) == 2 * sizeof(uint));

} // namespace json
