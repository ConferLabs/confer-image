#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the GraphTok contributors
# Rewritten by Confer to generate only the tables used by the device encoder.
"""Compile Unicode properties into deduplicated blocks for CUDA constant memory."""

import hashlib
import struct
import sys
from pathlib import Path

from tokenizers import Regex, pre_tokenizers

# Bit order is part of the device ABI. The two case properties intentionally overlap.
PROPERTIES = {
    "L": r"\p{L}",
    "N": r"\p{N}",
    "WS": r"\s",
    "M": r"\p{M}",
    "P": r"\p{P}",
    "SY": r"\p{S}",
    "UP": r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]",
    "LOW": r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]",
}
# Digest of the reviewed narrow and wide arrays followed by the Han ranges.
EXPECTED = "58852d4f8f24ee15c9c1141ce7a0141f455d5fc2b89aca15e5ff2278ad0e3cb7"


def ranges_for(pattern, alphabet):
    split = pre_tokenizers.Split(Regex(pattern + "+"), "removed", invert=True)

    return [span for _, span in split.pre_tokenize_str(alphabet)]


def classify(alphabet):
    properties = bytearray(len(alphabet))

    for bit, pattern in enumerate(PROPERTIES.values()):
        for start, end in ranges_for(pattern, alphabet):
            for index in range(start, end):
                properties[index] |= 1 << bit

    return properties


def pack_classes(properties):
    """Pack four two-bit classes per byte in letter, number, space, other order."""
    packed = bytearray(len(properties) // 4)

    for index, bits in enumerate(properties):
        if bits & 1:
            category = 0
        elif bits & 2:
            category = 1
        elif bits & 4:
            category = 2
        else:
            category = 3

        packed[index // 4] |= category << (2 * (index % 4))

    return packed


def compact(data, block_size):
    """Each index covers 256 code points. Identical blocks share storage."""
    leaves = {}
    blocks = []

    for start in range(0, len(data), block_size):
        block = bytes(data[start : start + block_size])
        blocks.append(leaves.setdefault(block, len(leaves)))

    return b"".join(leaves), blocks


def array(name, element_type, values):
    rows = [", ".join(map(str, values[i : i + 16])) for i in range(0, len(values), 16)]
    contents = ",\n    ".join(rows)

    return f"GBPE_TABLE {element_type} {name}[] = {{\n    {contents}\n}};"


def generate():
    # Preserve code point offsets without passing surrogates to the UTF-8 engine.
    alphabet = "".join(chr(cp) if not 0xD800 <= cp <= 0xDFFF else "\0" for cp in range(0x110000))
    properties = classify(alphabet)
    ranges = ranges_for(r"\p{Han}", alphabet)
    conditions = " ||\n        ".join(f"(cp >= {a}u && cp < {b}u)" for a, b in ranges)

    lines = ["constexpr uint32_t GBPE_CLASS_MAX_CP = 0x10ffff;"]
    for bit, name in enumerate(PROPERTIES):
        lines.append(f"constexpr uint8_t GBPE_WB_{name} = 1u << {bit};")

    lines.append(f"GBPE_HD inline bool gbpe_is_han(uint32_t cp) {{\n    return {conditions};\n}}")

    # nvcc initializes constant memory with the module. The host differential
    # test compiles the identical arrays with a standard C++ compiler.
    lines.extend(
        [
            "#ifdef __CUDACC__",
            "#define GBPE_TABLE __constant__",
            "#else",
            "#define GBPE_TABLE constexpr",
            "#endif",
        ]
    )

    digest = hashlib.sha256()
    for name, data, size in (("class", pack_classes(properties), 64), ("wide", properties, 256)):
        leaves, blocks = compact(data, size)
        digest.update(leaves)
        digest.update(struct.pack(f"<{len(blocks)}H", *blocks))

        lines.append(array(f"gbpe_{name}_leaves", "uint8_t", leaves))
        lines.append(array(f"gbpe_{name}_blocks", "uint16_t", blocks))

    lines.append("#undef GBPE_TABLE")

    for start, end in ranges:
        digest.update(struct.pack("<II", start, end))

    if digest.hexdigest() != EXPECTED:
        raise ValueError("Generated Unicode data differs from the reviewed version")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.write_text(generate(), encoding="ascii")
