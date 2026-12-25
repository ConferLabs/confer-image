// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the GraphTok contributors
// Modified by Confer for the single-document, device-only encoder.

#include "vocab.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace gbpe {

namespace {

// ByteLevel leaves printable bytes unchanged and maps the rest in order
// starting at U+0100. JSON parsing has already validated UTF-8.
constexpr auto byte_alphabet() {
    std::array<int, 512> bytes{};

    for (auto& value : bytes)
        value = -1;
    int next = 256;

    for (int byte = 0; byte < 256; ++byte) {
        const bool visible =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        bytes[visible ? byte : next++] = byte;
    }

    return bytes;
}

std::vector<uint8_t> decode_token(std::string_view name) {
    static constexpr auto alphabet = byte_alphabet();
    std::vector<uint8_t> bytes;
    bytes.reserve(name.size());

    for (size_t i = 0; i < name.size(); ++i) {
        uint32_t scalar = static_cast<uint8_t>(name[i]);
        if (scalar >= 0x80) {
            // Only one- and two-byte UTF-8 sequences can belong to this alphabet.
            if ((scalar & 0xE0) != 0xC0 || i + 1 == name.size())
                return {};

            scalar = ((scalar & 0x1F) << 6) | (name[++i] & 0x3F);
        }

        if (scalar >= alphabet.size() || alphabet[scalar] < 0)
            return {};

        bytes.push_back(static_cast<uint8_t>(alphabet[scalar]));
    }

    return bytes;
}

// Each kernel implements a specific split rule. Even a small regex change
// can move token boundaries, so require an exact match.
constexpr const char* kDigitTripletsPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d))"
    R"(|[^\r\n\p{L}\p{N}]?\p{L}+)"
    R"(|\p{N}{1,3})"
    R"(| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

constexpr const char* kSingleDigitMarksPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d))"
    R"(|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+)"
    R"(|\p{N})"
    R"(| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

constexpr const char* kTripletMarksPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d))"
    R"(|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+)"
    R"(|\p{N}{1,3})"
    R"(| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

constexpr const char* kSingleDigitPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d))"
    R"(|[^\r\n\p{L}\p{N}]?\p{L}+)"
    R"(|\p{N})"
    R"(| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

constexpr const char* kCasePattern = R"([^\r\n\p{L}\p{N}]?)"
                                     R"([\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*)"
                                     R"([\p{Ll}\p{Lm}\p{Lo}\p{M}]+)"
                                     R"((?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
                                     R"(|[^\r\n\p{L}\p{N}]?)"
                                     R"([\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+)"
                                     R"([\p{Ll}\p{Lm}\p{Lo}\p{M}]*)"
                                     R"((?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
                                     R"(|\p{N}{1,3})"
                                     R"(| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

constexpr const char* kHanPattern = R"([\p{Han}]+)"
                                    R"(|[^\r\n\p{L}\p{N}]?)"
                                    R"([\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*)"
                                    R"([\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+)"
                                    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
                                    R"(|[^\r\n\p{L}\p{N}]?)"
                                    R"([\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+)"
                                    R"([\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*)"
                                    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
                                    R"(|\p{N}{1,3})"
                                    R"(| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

constexpr const char* kSpanDigitPattern = "\\p{N}{1,3}";
constexpr const char* kSpanCjkPattern = "[一-龥぀-ゟ゠-ヿ]+";
constexpr const char* kSpanMainPattern = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|"
                                         "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|"
                                         " ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

bool string_field_is(const nlohmann::json& obj, const char* key, const char* expected) {
    auto it = obj.find(key);
    return it != obj.end() && it->is_string() && *it == expected;
}

bool bool_field_is(const nlohmann::json& obj, const char* key, bool expected, bool default_value) {
    auto it = obj.find(key);
    if (it == obj.end())
        return default_value == expected;

    return it->is_boolean() && it->get<bool>() == expected;
}

bool is_regex_split(const nlohmann::json& step, const char* pattern, bool removed = false) {
    if (!step.is_object() || !string_field_is(step, "type", "Split") ||
        !string_field_is(step, "behavior", removed ? "Removed" : "Isolated") ||
        !bool_field_is(step, "invert", removed, false)) {
        return false;
    }

    auto expression = step.find("pattern");

    return expression != step.end() && expression->is_object() &&
           string_field_is(*expression, "Regex", pattern);
}

bool is_byte_level(const nlohmann::json& step, bool use_regex) {
    return string_field_is(step, "type", "ByteLevel") &&
           bool_field_is(step, "add_prefix_space", false, true) &&
           bool_field_is(step, "use_regex", use_regex, true);
}

bool is_empty_sequence(const nlohmann::json& norm) {
    auto it = norm.find("normalizers");
    return norm.is_object() && string_field_is(norm, "type", "Sequence") && it != norm.end() &&
           it->is_array() && it->empty();
}

bool model_options_supported(const nlohmann::json& model, PretokKind kind) {
    auto null_or_absent = [&](const char* key) {
        auto it = model.find(key);
        return it == model.end() || it->is_null();
    };
    auto empty_or_absent = [&](const char* key) {
        auto it = model.find(key);
        return it == model.end() || it->is_null() ||
               (it->is_string() && it->get_ref<const std::string&>().empty());
    };
    if (!null_or_absent("dropout") || !empty_or_absent("continuing_subword_prefix") ||
        !empty_or_absent("end_of_word_suffix")) {
        return false;
    }

    const bool direct = kind == PretokKind::DigitTriplets || kind == PretokKind::HanSplit;
    if (!bool_field_is(model, "byte_fallback", false, false) ||
        !bool_field_is(model, "fuse_unk", false, false) ||
        !bool_field_is(model, "ignore_merges", direct, false)) {
        return false;
    }

    return null_or_absent("unk_token");
}

bool select_split(const nlohmann::json& split, HostVocab& out) {
    const bool nfc = out.normalizer_kind == NormalizerKind::NFC;
    const bool single = is_regex_split(split, kSingleDigitMarksPattern);
    const bool triple = is_regex_split(split, kTripletMarksPattern);
    out.group_marks = single || triple;

    if (nfc && is_regex_split(split, kCasePattern, true))
        out.regex_kind = PretokKind::CaseSplit;
    else if (!nfc && is_regex_split(split, kHanPattern))
        out.regex_kind = PretokKind::HanSplit;
    else if (single || is_regex_split(split, kSingleDigitPattern))
        out.regex_kind = PretokKind::SingleDigit;
    else if (triple || is_regex_split(split, kDigitTripletsPattern))
        out.regex_kind = PretokKind::DigitTriplets;
    else
        return false;

    return true;
}

bool select_pipeline(const nlohmann::json& asset, HostVocab& out) {
    const auto& pre = asset.at("pre_tokenizer");
    const auto norm = asset.value("normalizer", nlohmann::json(nullptr));

    // A standalone ByteLevel step runs the built-in GPT-2 split.
    if (norm.is_null() && is_byte_level(pre, true)) {
        out.regex_kind = PretokKind::GPT2;
        return bool_field_is(pre, "trim_offsets", true, true);
    }

    if (!string_field_is(pre, "type", "Sequence"))
        return false;

    const auto& steps = pre.at("pretokenizers");
    if (!steps.is_array() || steps.empty() || !is_byte_level(steps.back(), false))
        return false;

    if (steps.size() == 4) {
        out.regex_kind = PretokKind::NumberCjkSpans;
        return is_empty_sequence(norm) && is_regex_split(steps[0], kSpanDigitPattern) &&
               is_regex_split(steps[1], kSpanCjkPattern) &&
               is_regex_split(steps[2], kSpanMainPattern) &&
               bool_field_is(steps.back(), "trim_offsets", true, true);
    }

    // A single explicit split may trim offsets either way. Only IDs are served.
    if (steps.size() != 2)
        return false;

    const auto trim = steps.back().find("trim_offsets");
    if (trim != steps.back().end() && !trim->is_boolean())
        return false;

    if (string_field_is(norm, "type", "NFC"))
        out.normalizer_kind = NormalizerKind::NFC;
    else if (!norm.is_null() && !is_empty_sequence(norm))
        return false;

    return select_split(steps.front(), out);
}

// The parsed JSON owns the token names for the lifetime of this index.
using TokenIds = std::unordered_map<std::string_view, uint32_t>;

bool parse_vocabulary(const nlohmann::json& vocab, HostVocab& out, TokenIds& ids) {
    ids.reserve(vocab.size());
    out.model_vocab_size = static_cast<uint32_t>(vocab.size());
    out.token_bytes.resize(vocab.size());
    out.byte_to_id.assign(256, TOKEN_DEAD);
    std::vector<bool> assigned(vocab.size());

    for (const auto& [token, value] : vocab.items()) {
        if (token.empty() || !value.is_number_unsigned() || value.get<uint64_t>() >= vocab.size())
            return false;

        const auto id = value.get<uint32_t>();
        if (assigned[id])
            return false;

        assigned[id] = true;
        ids.emplace(token, id);
        auto& bytes = out.token_bytes[id];
        bytes = decode_token(token);
        if (bytes.size() == 1)
            out.byte_to_id[bytes.front()] = id;
    }

    return std::find(out.byte_to_id.begin(), out.byte_to_id.end(), TOKEN_DEAD) ==
           out.byte_to_id.end();
}

// Tokenizers serializes each rule as either "left right" or ["left", "right"].
using MergePair = std::pair<std::string, std::string>;

std::optional<MergePair> merge_pair(const nlohmann::json& rule) {
    if (rule.is_array() && rule.size() == 2)
        return rule.get<MergePair>();

    if (!rule.is_string())
        return std::nullopt;

    const auto& text = rule.get_ref<const std::string&>();
    const auto space = text.find(' ');
    if (space == std::string::npos)
        return std::nullopt;

    return MergePair{text.substr(0, space), text.substr(space + 1)};
}

bool parse_merges(const nlohmann::json& merges, const TokenIds& ids, HostVocab& out) {
    std::unordered_set<uint64_t> pairs;
    pairs.reserve(merges.size());
    out.merges.reserve(merges.size());

    for (const auto& rule : merges) {
        const auto pair = merge_pair(rule);
        if (!pair)
            return false;

        const auto& [left, right] = *pair;
        const auto first = ids.find(left);
        const auto second = ids.find(right);
        const auto result = ids.find(left + right);
        if (first == ids.end() || second == ids.end() || result == ids.end())
            return false;

        if (!pairs.insert(pack_key64(first->second, second->second)).second)
            return false;

        out.merges.push_back({first->second, second->second, result->second});
    }

    return true;
}

bool supported_literal(const nlohmann::json& entry, std::string_view content, NormalizerKind norm) {
    if (content.empty() || content.size() > 128 || entry.value("single_word", false) ||
        entry.value("lstrip", false) || entry.value("rstrip", false))
        return false;

    if (norm == NormalizerKind::None)
        return true;

    // Before NFC each literal byte must correspond to exactly one scalar.
    return !entry.value("normalized", false) &&
           std::all_of(content.begin(), content.end(),
                       [](unsigned char byte) { return byte < 0x80; });
}

// A shared ID must decode identically as a literal and a base token.
// Special tokens outside the byte alphabet have no base payload.
bool add_literal_bytes(const HostVocab::Literal& literal, bool special, const TokenIds& ids,
                       HostVocab& out) {
    const auto& [id, content] = literal;
    std::vector<uint8_t> payload(content.begin(), content.end());
    const auto base = ids.find(content);
    if (base != ids.end()) {
        if (id != base->second)
            return false;

        if (!out.token_bytes[id].empty())
            return out.token_bytes[id] == payload;

        if (!special)
            return false;
    } else {
        if (id != out.token_bytes.size())
            return false;

        const auto decoded = decode_token(content);
        if (!decoded.empty() && decoded != payload)
            return false;

        out.token_bytes.emplace_back();
    }

    out.token_bytes[id] = std::move(payload);

    return true;
}

// Tokenizers extracts raw literals first. A single trie is equivalent only
// when a longer or earlier normalized match cannot hide a raw literal.
bool shadows_raw(std::string_view normalized, std::string_view raw) {
    if (normalized.find(raw) != std::string_view::npos)
        return true;

    for (size_t i = 1; i < normalized.size(); ++i) {
        if (normalized.substr(i) == raw.substr(0, normalized.size() - i))
            return true;
    }

    return false;
}

bool parse_literals(const nlohmann::json& literals, const TokenIds& ids, HostVocab& out) {
    std::unordered_set<std::string> contents;
    std::unordered_set<uint32_t> assigned;
    std::vector<std::string_view> raw;
    std::vector<std::string_view> normalized;
    out.added_tokens.reserve(literals.size());

    for (const auto& entry : literals) {
        const auto& id = entry.at("id");
        if (!id.is_number_unsigned() ||
            id.get<uint64_t>() >= out.model_vocab_size + literals.size())
            return false;

        HostVocab::Literal literal{id.get<uint32_t>(), entry.at("content").get<std::string>()};
        if (!supported_literal(entry, literal.content, out.normalizer_kind))
            return false;

        if (!contents.insert(literal.content).second || !assigned.insert(literal.id).second)
            return false;

        if (!add_literal_bytes(literal, entry.value("special", false), ids, out))
            return false;

        out.added_tokens.push_back(std::move(literal));
        auto& group = entry.value("normalized", false) ? normalized : raw;
        group.push_back(out.added_tokens.back().content);
    }

    for (auto text : normalized) {
        for (auto token : raw) {
            if (shadows_raw(text, token))
                return false;
        }
    }

    return true;
}

bool parse_asset(const std::string& asset, HostVocab& out) {
    const auto config = nlohmann::json::parse(asset);
    const auto& model = config.at("model");
    const auto& vocab = model.at("vocab");
    const auto& merges = model.at("merges");
    // The warp reduction packs a 26-bit priority and a 6-bit position.
    // Both rule indices and result IDs must fit the priority field.
    constexpr size_t max_vocabulary = 1u << 20;
    constexpr size_t max_merges = 1u << 21;
    static_assert(max_vocabulary < (1u << 26) && max_merges < (1u << 26));
    const auto type = model.at("type").get<std::string>();
    out.ranked = type == "RankedBPE";
    if (type != "BPE" && !out.ranked)
        return false;

    if (!vocab.is_object() || vocab.size() < 256 || vocab.size() > max_vocabulary ||
        !merges.is_array() || merges.size() > max_merges)
        return false;

    if (!select_pipeline(config, out) || !model_options_supported(model, out.regex_kind))
        return false;

    if (out.ranked && out.regex_kind != PretokKind::HanSplit)
        return false;

    out.ignore_merges = model.value("ignore_merges", false);

    TokenIds ids;
    if (!parse_vocabulary(vocab, out, ids) || !parse_merges(merges, ids, out))
        return false;

    if (config.contains("added_tokens")) {
        const auto& literals = config.at("added_tokens");
        if (!literals.is_array() || literals.size() > (1u << 16) ||
            !parse_literals(literals, ids, out))
            return false;
    }

    return std::all_of(out.token_bytes.begin(), out.token_bytes.end(), [](const auto& bytes) {
        return !bytes.empty() && bytes.size() <= MAX_TOKEN_BYTES;
    });
}

} // namespace

HostVocab load_vocabulary(const std::string& asset) {
    try {
        HostVocab host;
        if (parse_asset(asset, host))
            return host;
    } catch (const nlohmann::json::exception&) {
        // Parse diagnostics may contain vocabulary entries.
    }

    throw std::invalid_argument("Unsupported tokenizer asset");
}

} // namespace gbpe
