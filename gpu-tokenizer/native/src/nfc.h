#pragma once

#include "device_buffers.h"
#include "text_input.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace gbpe {

inline constexpr int unicode_size = 0x110000;
inline constexpr int max_decomposition = 4;
inline constexpr int max_segment_scalars = 256;

inline constexpr uint32_t nfc_segment_exceeded = 1;
inline constexpr uint32_t nfc_capacity_exceeded = 2;

struct NfcCapacity : std::length_error {
    NfcCapacity() : std::length_error("Normalized UTF-8 exceeds bucket capacity") {}
};

struct Utf8Buffer {
    uint8_t* bytes;
    uint32_t capacity;
    TextHeader* header;
    uint32_t* error;
};

struct VocabPack;

struct RawMatches {
    const VocabPack* vocab;
    uint32_t* ids;
    uint32_t* lengths;
    uint32_t* owners;
    uint32_t* byte_ids;

    void match(const uint32_t* input, uint32_t count, Utf8Buffer output, cudaStream_t stream) const;
};

// Rows of the Unicode tables built by confer_gpu.nfc.
struct Decomposition {
    uint32_t nfd[max_decomposition];
    uint32_t combining_class;
    uint32_t can_compose_with_starter;
};

struct Composition {
    uint32_t first, second, value;
};

// The tables are immutable once uploaded. Each graph has independent scratch.
struct NormalizationTables {
    NormalizationTables() = default;
    NormalizationTables(const uint32_t* decompositions, const uint32_t* compositions, int count);

    DeviceBuffers buffers;
    Decomposition* table = nullptr;
    Composition* pairs = nullptr;
    int pair_count = 0;
};

class Normalizer {
  public:
    Normalizer(const NormalizationTables& tables, uint32_t max_input);

    void stage(const std::u32string& text, Utf8Buffer output, cudaStream_t stream, bool split_runs,
               const RawMatches& raw);

  private:
    void normalize(int length, Utf8Buffer output, cudaStream_t stream, const RawMatches& raw);
    void encode_utf8(const uint32_t* scalars, int count, Utf8Buffer output, cudaStream_t stream);

    DeviceBuffers buffers;
    const NormalizationTables& tables;
    uint32_t* input = nullptr;
    uint32_t* scratch = nullptr;
    uint32_t* byte_ends = nullptr;
    uint8_t* scan_workspace = nullptr;
    size_t scan_bytes = 0;
};

} // namespace gbpe
