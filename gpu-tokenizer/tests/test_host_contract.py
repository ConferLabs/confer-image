import json
import tempfile
import unittest
from pathlib import Path

from confer_gpu.added_tokens import merge_added_tokens
from confer_gpu.parser import ParserSamples, SampleView
from confer_gpu.records import (
    MAX_BYTES,
    RECORD,
    Sample,
    accepted_prefix,
    packed_table,
    sampled_bytes,
    unpack,
)
from confer_gpu.tools import StringFields, field_schema, find_named
from confer_gpu.vocab import Token, TokenIndex, load_asset, vocabulary


class RecordTests(unittest.TestCase):
    def test_packed_table_has_one_record_per_token(self):
        tokens = (Token(b"hello", False), Token(b"<end>", True))
        data = packed_table(tokens)

        self.assertEqual(
            unpack([0, 1], data),
            [Sample(0, b"hello"), Sample(1, b"<end>", special=True)],
        )

    def test_invalid_payload_sizes(self):
        for size in (0, MAX_BYTES + 1):
            with self.subTest(size=size), self.assertRaises(ValueError):
                packed_table([Token(b"x" * size, False)])

    def test_device_count_must_fit_the_sample_row(self):
        row = memoryview(b"abc")

        self.assertEqual(sampled_bytes(row, 2), b"ab")

        for count in (-1, 4):
            with self.assertRaises(RuntimeError):
                sampled_bytes(row, count)

    def test_speculative_prefix(self):
        first = RECORD.pack(7, 1, 0, b"a")
        second = RECORD.pack(8, 1, 1, b"b")

        self.assertEqual(accepted_prefix(first + second, 1), first)
        self.assertEqual(accepted_prefix(first, 0), b"")
        self.assertEqual(
            unpack([7, 8], first + second), [Sample(7, b"a"), Sample(8, b"b", special=True)]
        )

        for data, count in ((first, -1), (first, 2), (first + b"x", 1)):
            with self.assertRaises(RuntimeError):
                accepted_prefix(data, count)

        for ids, data in (([8], first), ([7], None), ([7], first + second)):
            with self.assertRaises(RuntimeError):
                unpack(ids, data)

    def test_rejects_invalid_id_marker(self):
        with self.assertRaisesRegex(RuntimeError, "Invalid GPU token record"):
            unpack([-1], b"\xff" * RECORD.size)

    def test_invalid_second_record_rejects_the_entire_step(self):
        first = RECORD.pack(7, 1, 0, b"a")

        for index, size, flag in ((9, 1, 0), (8, 0, 0), (8, 513, 0), (8, 1, 2)):
            last = RECORD.pack(index, size, flag, b"b")

            with self.subTest(index=index, size=size, flag=flag), self.assertRaises(RuntimeError):
                unpack([7, 8], first + last)


class VocabularyTests(unittest.TestCase):
    def test_decoder_cannot_override_an_explicit_id(self):
        entry = {"id": 1, "content": "<end>", "special": True}

        self.assertEqual(merge_added_tokens([entry], {"1": entry}), [entry])

        for key in ("0", "01", "-1"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                merge_added_tokens([], {key: entry})

    def test_numeric_flags_cannot_masquerade_as_booleans(self):
        valid = {"id": 1, "content": "<end>", "special": True, "normalized": False}

        for change in ({"special": 1}, {"normalized": 0}):
            invalid = valid | change

            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    merge_added_tokens([valid], {"1": invalid})

                with self.assertRaises(ValueError):
                    merge_added_tokens([invalid], {"1": valid})

    def test_metadata_and_output_table_reject_the_same_invalid_ids(self):
        for invalid in (False, 0.0, -1, 1, 1 << 40):
            config = {"model": {"vocab": {"a": invalid}}}

            for build in (TokenIndex, vocabulary):
                with self.subTest(value=invalid, build=build), self.assertRaises(ValueError):
                    build(config)

    def test_vocabulary_cannot_alias_or_renumber_tokens(self):
        for name, index in (("a", 1), ("b", 0), ("b", 2), ("", 1), (42, 1)):
            entry = {"content": name, "id": index, "special": True}
            config = {"model": {"vocab": {"a": 0}}, "added_tokens": [entry]}

            with self.subTest(name=name, index=index), self.assertRaises(ValueError):
                TokenIndex(config)

    def test_added_tokens_follow_reference_order_and_byte_decoding(self):
        first = {"id": 1, "content": "<one>", "special": True}
        second = {"id": 2, "content": "<two>", "special": True}

        for entries in ([second, first], [first | {"content": "Ġabc"}]):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                vocabulary({"model": {"vocab": {"a": 0}}, "added_tokens": entries})

    def test_added_token_cannot_repair_an_invalid_base_id(self):
        entry = {"content": "a", "id": 0, "special": True}
        config = {"model": {"vocab": {"a": False}}, "added_tokens": [entry]}

        with self.assertRaisesRegex(ValueError, "Invalid token ID"):
            TokenIndex(config)

    def test_same_ids_can_hide_a_different_base_vocabulary(self):
        added = [{"content": "b", "id": 1, "special": True}]
        first = TokenIndex({"model": {"vocab": {"a": 0}}, "added_tokens": added})
        second = TokenIndex({"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": added})

        self.assertEqual(first.ids, second.ids)

        with self.assertRaisesRegex(ValueError, "vocabulary disagree"):
            first.require_matches(second)

    def test_invalid_asset(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                load_asset(temp)

            (Path(temp) / "tokenizer.json").write_text("{}")

            with self.assertRaises(ValueError):
                load_asset(temp)

    def test_pipeline_rejects_implicit_changes_to_token_ids(self):
        byte_level = {"type": "ByteLevel"}
        config = {
            "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
            "decoder": byte_level,
            "post_processor": {"type": "Sequence", "processors": [byte_level]},
        }

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer.json"
            path.write_text(json.dumps(config))

            self.assertEqual(load_asset(temp), config)

            for change in (
                {"padding": {}},
                {"truncation": {}},
                {"decoder": []},
                {"post_processor": {}},
                {"post_processor": {"type": "TemplateProcessing"}},
                {"post_processor": {"type": "Sequence", "processors": [None]}},
            ):
                path.write_text(json.dumps(config | change))

                with self.subTest(change=change), self.assertRaises(ValueError):
                    load_asset(temp)

    def test_literal_requires_matching_metadata(self):
        config = {"model": {"vocab": {"<｜>": 0}}}

        with self.assertRaisesRegex(ValueError, "Invalid byte alphabet"):
            vocabulary(config)

        config["added_tokens"] = [{"id": 0, "content": "<｜>", "special": True}]

        self.assertEqual(vocabulary(config), (Token("<｜>".encode(), True),))

    def test_literal_cannot_change_the_bytes_of_a_base_token(self):
        literal = {"id": 0, "content": "Ġ", "special": True}
        config = {"model": {"vocab": {"Ġ": 0}}, "added_tokens": [literal]}

        with self.assertRaisesRegex(ValueError, "Conflicting added token"):
            vocabulary(config)

    def test_wide_records(self):
        data = vocabulary({"model": {"vocab": {"a" * 512: 0}}})[0].payload

        self.assertEqual(RECORD.size, 520)
        self.assertEqual(RECORD.unpack(RECORD.pack(0, len(data), 0, data)), (0, 512, 0, data))

    def test_independent_vocabularies(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer.json"

            for first, second in (("x", "y"), ("z", "a")):
                config = {
                    "model": {"type": "BPE", "vocab": {first: 0, second: 1}, "merges": []},
                    "decoder": {"type": "ByteLevel"},
                }
                path.write_text(json.dumps(config))

                self.assertEqual(load_asset(temp), config)
                self.assertEqual(vocabulary(config)[0].payload, first.encode())

    def test_special_token_cannot_hide_a_fallback_byte(self):
        closing = {"id": 0, "content": "}", "special": True}

        with self.assertRaisesRegex(ValueError, "single-byte"):
            vocabulary({"model": {"vocab": {"}": 0}}, "added_tokens": [closing]})

    def test_invalid_base_vocabulary(self):
        oversized = "x" * (MAX_BYTES + 1)

        for invalid in ({"a": False}, {"a": -1}, {"a": 0, "b": 0}, {"a": 1}, {oversized: 0}):
            with self.subTest(vocab=invalid), self.assertRaises(ValueError):
                vocabulary({"model": {"vocab": invalid}})

    def test_additional_tokens_in_model_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            first = {"id": 1, "content": "<one>", "special": True}
            config = {
                "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
                "decoder": {"type": "ByteLevel"},
                "added_tokens": [first],
            }
            (Path(temp) / "tokenizer.json").write_text(json.dumps(config))

            decoder = {
                "1": {"content": "<one>", "special": True},
                "2": {"content": "<two>", "special": True},
            }
            metadata = Path(temp) / "tokenizer_config.json"
            metadata.write_text(json.dumps({"added_tokens_decoder": decoder}))

            tokens = vocabulary(load_asset(temp))

            self.assertEqual(
                tokens, (Token(b"a", False), Token(b"<one>", True), Token(b"<two>", True))
            )

            decoder["1"]["special"] = False
            metadata.write_text(json.dumps({"added_tokens_decoder": decoder}))

            with self.assertRaisesRegex(ValueError, "Conflicting"):
                load_asset(temp)


class ToolSchemaTests(unittest.TestCase):
    def test_first_match_still_consumes_every_declaration(self):
        declarations = iter([("lookup", 1), ("other", 2), ("lookup", 3)])

        self.assertEqual(find_named(declarations, "lookup"), ("lookup", 1))
        self.assertEqual(list(declarations), [])

    def test_generated_keys_need_no_hash_lookup(self):
        class Key(str):
            __hash__ = None

        properties = {"text": ["string"], "count": ["integer"]}

        self.assertEqual(field_schema(properties, Key("count")), ["integer"])
        self.assertIsNone(field_schema(properties, Key("missing")))

        fields = StringFields(properties, tuple)
        self.assertIn(Key("text"), fields)
        self.assertNotIn(Key("count"), fields)
        self.assertNotIn(Key("missing"), fields)


class ParserTests(unittest.TestCase):
    def test_parser_view_stops_at_delivery(self):
        history = [Sample(1, b"x")]
        view = SampleView(history)
        history.append(Sample(2, b"y"))

        self.assertEqual(view.pieces([1]), [b"x"])

        with self.assertRaises(RuntimeError):
            view.pieces([2])

        with self.assertRaises(RuntimeError):
            view.pieces([1, 2])

    def test_parser_failure_releases_only_its_own_view(self):
        first, second = ParserSamples(), ParserSamples()

        with first.read(SampleView([Sample(1, b"x")])):
            with (
                self.assertRaisesRegex(RuntimeError, "alignment"),
                second.read(SampleView([Sample(1, b"y")])),
            ):
                self.assertEqual(first.pieces([1]), [b"x"])
                self.assertEqual(second.pieces([1]), [b"y"])
                second.pieces([2])

            with self.assertRaises(RuntimeError):
                second.pieces([1])

            self.assertEqual(first.pieces([1]), [b"x"])


if __name__ == "__main__":
    unittest.main()
