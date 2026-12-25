"""Small, deterministic Compute Sanitizer workload for tokenization and JSON masks."""

import sys
from pathlib import Path

from confer_gpu.encoder import DeviceEncoder
from confer_gpu.vocab import byte_alphabet, load_asset
from reference import reference_encoder
from test_grammar import check_special_tokens


def overlapping_literals(literals):
    # A rejected start must not suppress the next valid match in a chain.
    for left in literals:
        for length in range(1, len(left)):
            suffix = left[-length:]
            right = next((token for token in literals if token.startswith(suffix)), None)
            if right:
                yield (left + right[length:]) * 3
                break


def probes(asset):
    texts = [
        "hello world",
        "👋🏾\r\n 1234 πé" * 52,
        "a" * 513,
        "abcdefghijklmnopqrstuvwxyz" * 160,
        "ab cd" * 512,
        "中" * 12000,
        "a\x00b",
    ]
    literals = [entry["content"] for entry in asset.get("added_tokens", [])]
    yield from texts
    # Adjacent spans share the symbol buffer across all three merge streams.
    separator = literals[-1] if literals else "1"
    mixed = "a" * 32 + separator + "b" * 33 + "2" + "c" * 65
    yield mixed
    yield mixed * 8
    yield from literals[-2:]
    yield from overlapping_literals(literals)
    if not asset.get("normalizer") and asset["model"].get("ignore_merges"):
        yield "a1" * 12499 + "ABCDEF"


def check_short_inputs():
    # Some assets disable the fused kernel. A plain byte vocabulary is eligible.
    asset = {
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "model": {"type": "BPE", "vocab": byte_alphabet(), "merges": []},
    }
    device = DeviceEncoder(asset, 0)

    for text in ("abc", "👋🏾 123", "a" * 63):
        if device.encode(text) != list(text.encode()):
            raise RuntimeError("Byte vocabulary mismatch")


def check_direct_matches(pre_tokenizer):
    # Neither end of a subdivided span is eligible for a whole-token match.
    asset = {
        "pre_tokenizer": pre_tokenizer,
        "model": {
            "type": "BPE",
            "vocab": {**byte_alphabet(), "aaa": 256, "aa": 257},
            "merges": [],
            "ignore_merges": True,
        },
    }
    device = DeviceEncoder(asset, 0)
    text = "a" * 2048 + "1aaa"
    expected = [ord("a")] * 2048 + [ord("1"), 256]

    if device.encode(text) != expected:
        raise RuntimeError("Direct match applied to a span fragment")


def check(directory):
    asset = load_asset(directory)
    if asset["model"].get("ignore_merges"):
        check_direct_matches(asset["pre_tokenizer"])

    reference = reference_encoder(directory, asset)
    device = DeviceEncoder(asset, 0)

    for index, text in enumerate(probes(asset)):
        if device.encode(text) != reference(text):
            raise RuntimeError(f"Token mismatch in probe {index}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Provide one or more tokenizer directories")

    check_short_inputs()
    check_special_tokens()

    for directory in sys.argv[1:]:
        check(Path(directory))

    print("Device probes passed")
