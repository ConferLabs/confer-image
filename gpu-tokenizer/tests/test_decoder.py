"""Run with the patched vLLM package and no model weights."""

import unittest
from types import SimpleNamespace

from confer_gpu.decoder import GpuDetokenizer
from confer_gpu.parser import ParserSamples
from confer_gpu.records import RECORD
from vllm.outputs import CompletionOutput
from vllm.parser.engine.incremental_lexer import IncrementalLexer, terminals_from_literals
from vllm.parser.engine.token_id_scanner import PreLexedTerminal, TextChunk, TokenIDScanner


def decoder(skip=True, stop=None, prompt=None):
    params = SimpleNamespace(
        skip_special_tokens=skip, stop=stop, min_tokens=0, include_stop_str_in_output=False
    )

    return GpuDetokenizer(SimpleNamespace(sampling_params=params, prompt_token_ids=prompt))


def update(d, *pieces, stopped=False):
    records = [RECORD.pack(i, len(b), b == b"<end>", b) for i, b in enumerate(pieces)]

    return d.update_from_output(
        SimpleNamespace(new_token_ids=list(range(len(pieces))), new_token_bytes=b"".join(records)),
        stopped,
    )


class ToolParsingTests(unittest.TestCase):
    def test_tool_lookup_visits_all_declarations_and_keeps_the_first_match(self):
        from vllm.tool_parsers.utils import ChatCompletionToolsParam, find_tool_properties

        tools = [
            ChatCompletionToolsParam(
                type="function",
                function={"name": name, "parameters": {"properties": {str(i): {}}}},
            )
            for i, name in enumerate(("first", "first", "last"))
        ]

        for name, expected in (("first", {"0": {}}), ("last", {"2": {}}), ("missing", {})):
            with self.subTest(name=name):
                declarations = iter(tools)

                self.assertEqual(find_tool_properties(declarations, name), expected)
                self.assertEqual(list(declarations), [])

    def test_schema_scan_preserves_streaming_and_coercion(self):
        from vllm.parser.engine.parser_engine import ParserEngine

        class Schema(dict):
            def get(self, key):
                raise AssertionError("Generated name used for schema lookup")

        schema = Schema(text={"type": "string"}, count={"type": "integer"})
        keys = ParserEngine._streamable_string_keys(schema)

        self.assertIsNone(ParserEngine._streamable_string_keys({}))
        self.assertIn("text", keys)
        self.assertNotIn("count", keys)
        self.assertEqual(ParserEngine._safe_arg_prefix('{"text":"abc', keys), '{"text":"abc')
        self.assertEqual(ParserEngine._safe_arg_prefix('{"count":"42', keys), '{"count":')

        args, changed = ParserEngine._coerce_dict({"count": "42", "extra": "x"}, schema)
        self.assertTrue(changed)
        self.assertEqual(args, {"count": 42, "extra": "x"})


class DecoderTests(unittest.TestCase):
    def test_parser_views(self):
        first, second = decoder(), decoder()
        update(first, b"a", b"b")
        snapshot = first.gpu_history

        update(first, b"x")
        update(second, b"c")

        self.assertEqual(snapshot.pieces([0, 1]), [b"a", b"b"])
        self.assertEqual(snapshot.pieces([1]), [b"b"])
        self.assertEqual(first.gpu_history.pieces([0]), [b"x"])
        self.assertEqual(second.gpu_history.pieces([0]), [b"c"])

        with self.assertRaises(RuntimeError):
            snapshot.pieces([2])

    def test_partial_control_symbol_waits_for_the_longer_match(self):
        lexer = IncrementalLexer(terminals_from_literals({"SHORT": "<x>", "LONG": "<x>!"}))

        self.assertEqual(lexer.feed("<x>"), [])
        self.assertEqual([token.terminal for token in lexer.feed("!")], ["LONG"])

        self.assertEqual(lexer.feed("<x>"), [])
        self.assertEqual([token.terminal for token in lexer.flush()], ["SHORT"])

    def test_scanner_reads_only_the_delivered_output(self):
        class UnhashableId(int):
            __hash__ = None

        tokenizer = SimpleNamespace(confer_gpu=True, samples=ParserSamples())
        parser = SimpleNamespace(model_tokenizer=tokenizer)
        scanner = TokenIDScanner({1: "END"}, tokenizer)

        stream = decoder()
        update(stream, b"a", b"<end>")

        output = CompletionOutput(
            index=0,
            text="a<end>",
            token_ids=[UnhashableId(0), UnhashableId(1)],
            cumulative_logprob=None,
            logprobs=None,
            gpu_history=stream.gpu_history,
        )

        update(stream, b"b")

        with output.parser_scope(parser):
            items = scanner.scan(output.text, output.token_ids)

        self.assertEqual(items, [TextChunk("a", ("a",), 1), PreLexedTerminal("END", 1, "<end>")])

        with self.assertRaisesRegex(RuntimeError, "No GPU samples"):
            scanner.scan("a", [0])

    def test_response_never_replays_prompt_bytes(self):
        d = decoder(prompt=list("foo�".encode()))
        update(d, b"!")
        self.assertEqual(d.output_text, "!")

        # Generated continuation bytes cannot finish a prompt character.
        d = decoder(prompt=[0xE2])
        update(d, b"\x82", b"\xac", b"!")
        self.assertEqual(d.output_text, "��!")

    def test_split_sequences(self):
        a, b = decoder(), decoder()

        update(a, b"a\xf0")
        update(b, b"\xe4\xbd")
        self.assertEqual(a.output_text, "")

        update(a, b"\x9f", b"\x91\x8b")
        update(b, b"\xa0")
        self.assertEqual((a.output_text, b.output_text), ("a👋", "你"))

        update(a, "�".encode())
        self.assertEqual(a.output_text, "a👋")

        update(a, b"x")
        self.assertEqual(a.output_text, "a👋�x")

    def test_stops(self):
        d = decoder(stop=["end"])
        update(d, b"s", b"<end>", b"e")

        self.assertEqual(update(d, b"nd"), "end")
        self.assertEqual(d.output_text, "s")

        d = decoder(False)
        update(d, b"<end>", b"x", stopped=True)

        self.assertEqual(d.output_text, "<end>")

    def test_full_record(self):
        d = decoder()
        update(d, b"x" * 512)

        self.assertEqual(d.output_text, "x" * 512)

    def test_invalid_tail_leaves_the_previous_step_intact(self):
        d = decoder()
        update(d, b"a")
        valid = RECORD.pack(1, 1, 0, b"b")
        wrong_id = RECORD.pack(3, 1, 0, b"c")
        output = SimpleNamespace(new_token_ids=[1, 2], new_token_bytes=valid + wrong_id)

        with self.assertRaisesRegex(RuntimeError, "Invalid GPU token record"):
            d.update_from_output(output, False)

        self.assertEqual(len(d.gpu_history), 1)
        self.assertEqual(d.gpu_history.pieces([0]), [b"a"])
        self.assertEqual(d.output_text, "a")

    def test_invalid_record(self):
        d = decoder()

        for data in [
            None,
            b"x",
            RECORD.pack(1, 1, 0, b"a"),
            RECORD.pack(0, 0, 0, b""),
            RECORD.pack(0, 513, 0, b"x"),
            RECORD.pack(0, 1, 2, b"x"),
        ]:
            with self.assertRaises(RuntimeError):
                d.update_from_output(
                    SimpleNamespace(new_token_ids=[0], new_token_bytes=data), False
                )

        self.assertEqual(d.output_text, "")


if __name__ == "__main__":
    unittest.main()
