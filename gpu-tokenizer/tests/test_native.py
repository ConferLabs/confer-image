"""Build-time checks on the installed native module. No GPU required."""

import json
import unittest
from pathlib import Path

from confer_gpu import _native
from confer_gpu._native import Tokenizer
from confer_gpu.records import MAX_BYTES, RECORD
from confer_gpu.vocab import byte_alphabet


class NativeTests(unittest.TestCase):
    def setUp(self):
        model = {"type": "BPE", "vocab": byte_alphabet(), "merges": []}
        byte_level = {"type": "ByteLevel", "add_prefix_space": False}
        self.asset = {"pre_tokenizer": byte_level, "model": model}

    def test_grammar_binary(self):
        self.assertEqual(MAX_BYTES, _native.json_layout.MAX_TOKEN_BYTES)
        self.assertEqual(RECORD.size, _native.json_layout.RECORD_BYTES)
        self.assertTrue(Path(_native.__file__).with_name("json.cubin").is_file())

    def test_device_only(self):
        public = {name for name in dir(Tokenizer) if not name.startswith("_")}

        self.assertEqual(public, {"encode_device"})
        self.assertFalse(hasattr(_native, "Normalizer"))

    def test_identity_tokenizer_rejects_nfc_tables_before_cuda(self):
        with self.assertRaisesRegex(ValueError, "Unexpected normalization tables"):
            Tokenizer(json.dumps(self.asset), (None, None))

    def test_nfc_requires_raw_ascii_literals_before_cuda(self):
        pattern = (
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
            r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )
        split = {"type": "Split", "behavior": "Isolated", "pattern": {"Regex": pattern}}
        byte_level = self.asset["pre_tokenizer"] | {"use_regex": False}
        self.asset["normalizer"] = {"type": "NFC"}
        self.asset["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": [split, byte_level]}

        # A valid literal reaches the NFC table check without initializing CUDA.
        literal = {"id": 256, "content": "<end>", "normalized": False}
        self.asset["added_tokens"] = [literal]

        with self.assertRaisesRegex(ValueError, "Missing NFC tables"):
            Tokenizer(json.dumps(self.asset))

        for change in ({"content": "é"}, {"normalized": True}):
            self.asset["added_tokens"] = [literal | change]

            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Unsupported"):
                Tokenizer(json.dumps(self.asset))

    def test_literal_must_preserve_token_bytes_and_id(self):
        # Ġ represents a space in the byte alphabet but has its own UTF-8 spelling.
        for index, content in ((32, "Ġ"), (256, "!"), (33, "<end>"), (256, "Ġabc")):
            literal = {"id": index, "content": content, "special": True}
            self.asset["added_tokens"] = [literal]

            with self.subTest(literal=literal), self.assertRaisesRegex(ValueError, "Unsupported"):
                Tokenizer(json.dumps(self.asset), (None, None))

    def test_normalized_literals_cannot_shadow_raw_matches(self):
        for raw in ("ab", "bc!", "c!d"):
            self.asset["added_tokens"] = [
                {"id": 256, "content": "abc!", "normalized": True},
                {"id": 257, "content": raw, "normalized": False},
            ]

            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "Unsupported"):
                Tokenizer(json.dumps(self.asset), (None, None))

    def test_prefix_space_must_be_disabled(self):
        for step in ({"type": "ByteLevel"}, {"type": "ByteLevel", "add_prefix_space": True}):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "Unsupported"):
                Tokenizer(json.dumps(self.asset | {"pre_tokenizer": step}), (None, None))

    def test_invalid_assets_rejected_before_cuda(self):
        model = self.asset["model"]
        vocab = model["vocab"]

        for bad in (
            {"vocab": {**vocab, "!": -1}},
            {"vocab": {**vocab, "!": 4294967295}},
            {"vocab": {**vocab, "!": 1}},
            {"vocab": {**vocab, "!": "0"}},
            {"vocab": {**vocab, "🙂": 256}},
            {"merges": [[1, 2]]},
            {"vocab": vocab | {"ab": 256}, "merges": [["a", "b"], "a b"]},
            {"byte_fallback": True},
            {"dropout": 0.1},
        ):
            with self.assertRaisesRegex(ValueError, "^Unsupported tokenizer asset$"):
                Tokenizer(json.dumps({**self.asset, "model": {**model, **bad}}))

        with self.assertRaisesRegex(ValueError, "^Unsupported tokenizer asset$"):
            Tokenizer("{")


if __name__ == "__main__":
    unittest.main()
