"""Exercise the installed metadata backend and Transformers without a GPU."""

import asyncio
import copy
import json
import pickle
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tokenizers import Tokenizer, decoders, models, normalizers
from transformers import ProcessorMixin
from vllm.tokenizers.hf import maybe_make_thread_pool

from confer_gpu.metadata import MetadataTokenizer, require_metadata
from confer_gpu.parser import SampleView
from confer_gpu.records import Sample
from confer_gpu.vocab import byte_alphabet


class TextProcessor(ProcessorMixin):
    def __init__(self, tokenizer):
        super().__init__(tokenizer)


class RecordingEncoder:
    def __init__(self):
        self.calls = []
        self.lock = Lock()  # Device handles cannot be deep-copied or serialized.

    def encode(self, text):
        self.calls.append(text)

        return [7]


class RendererTests(unittest.TestCase):
    def setUp(self):
        from vllm.renderers.hf import HfRenderer

        from confer_gpu.renderer import GpuRenderer

        # With one token per byte the real round-trip check can run on the host.
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        reference = Tokenizer(models.BPE(byte_alphabet(), []))
        reference.decoder = decoders.ByteLevel()
        reference.save(str(directory / "tokenizer.json"))
        self.tokenizer = MetadataTokenizer.from_pretrained(directory)
        model = SimpleNamespace(
            tokenizer=directory,
            enable_prompt_embeds=False,
            hf_config=SimpleNamespace(model_type="test"),
        )
        self.config = SimpleNamespace(model_config=model, use_v2_model_runner=True)

        resources = self.enterContext(ExitStack())
        self.enterContext(patch.object(HfRenderer, "_resources", resources, create=True))
        self.enterContext(patch.object(HfRenderer, "__init__", return_value=None))
        self.get_tokenizer = self.enterContext(
            patch.object(HfRenderer, "get_tokenizer", return_value=self.tokenizer)
        )
        self.warmup = self.enterContext(patch.object(HfRenderer, "warmup"))
        self.enterContext(patch("torch.cuda.device", return_value=nullcontext()))
        native = self.enterContext(patch("confer_gpu.encoder.Tokenizer"))
        self.encode = native.return_value.encode_device
        self.encode.side_effect = lambda text: list(text.encode())
        self.renderer = GpuRenderer(self.config, self.tokenizer)

    def test_short_prompt_can_finish_while_long_prompt_is_blocked(self):
        from vllm.renderers.params import TokenizeParams

        self.renderer.tokenizer = self.tokenizer
        self.renderer._executor = self.enterContext(ThreadPoolExecutor(max_workers=1))
        params = TokenizeParams(max_total_tokens=None)

        async def exercise():
            loop = asyncio.get_running_loop()
            started = asyncio.Event()
            release = Event()

            def encode(prompt, params):
                if len(prompt["prompt"]) > 32_768:
                    loop.call_soon_threadsafe(started.set)
                    if not release.wait(5):
                        raise TimeoutError("Long prompt blocked the renderer")

                return {"prompt_token_ids": [len(prompt["prompt"])]}

            tokenize = self.renderer.tokenize_prompt_async
            with patch.object(self.renderer, "_tokenize_prompt", encode):
                pending = asyncio.create_task(tokenize({"prompt": "a" * 32_769}, params))
                try:
                    await asyncio.wait_for(started.wait(), 5)
                    short = await tokenize({"prompt": "hello"}, params)
                    self.assertEqual(short["prompt_token_ids"], [5])
                    self.assertFalse(pending.done())
                finally:
                    release.set()

                long = await pending
                self.assertEqual(long["prompt_token_ids"], [32_769])

        asyncio.run(exercise())

    def test_special_tokens_must_be_registered_in_the_asset(self):
        directory = self.config.model_config.tokenizer

        for options in ({"eos_token": "a"}, {"split_special_tokens": True}):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "Special tokens"),
            ):
                MetadataTokenizer.from_pretrained(directory, **options)

    def test_rejects_harmony_rendering(self):
        from confer_gpu.renderer import GpuRenderer

        self.config.model_config.hf_config.model_type = "gpt_oss"

        with self.assertRaisesRegex(ValueError, "Harmony"):
            GpuRenderer(self.config, self.tokenizer)

    def test_rejects_an_unverified_encoder_before_warmup(self):
        self.tokenizer.encoder = RecordingEncoder()

        with self.assertRaisesRegex(RuntimeError, "healthy GPU encoder"):
            self.renderer.warmup(None)

        self.warmup.assert_not_called()

    def test_bad_probe_revokes_readiness(self):
        self.renderer.warmup(None)

        self.assertTrue(self.renderer.ready)

        for ids in ([-1], [256], [0]):
            with self.subTest(ids=ids):
                self.encode.side_effect = None
                self.encode.return_value = ids

                with self.assertRaises(RuntimeError):
                    self.renderer.warmup(None)

                self.assertFalse(self.renderer.ready)

    def test_readiness_is_bound_to_the_verified_tokenizer(self):
        self.renderer.warmup(None)
        self.get_tokenizer.return_value = self.tokenizer.for_parser()

        self.assertFalse(self.renderer.ready)

    def test_probe_cannot_replace_the_tokenizer(self):
        def replace_tokenizer(text):
            self.get_tokenizer.return_value = self.tokenizer.for_parser()

            return list(text.encode())

        self.encode.side_effect = replace_tokenizer

        with self.assertRaisesRegex(RuntimeError, "changed during verification"):
            self.renderer.warmup(None)

        self.assertFalse(self.renderer.ready)

    def test_warmup_cannot_replace_the_encoder(self):
        def replace_encoder(params):
            self.tokenizer.encoder = RecordingEncoder()

        self.warmup.side_effect = replace_encoder

        with self.assertRaisesRegex(RuntimeError, "changed during warmup"):
            self.renderer.warmup(None)

        self.assertFalse(self.renderer.ready)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(temp)
        self.reference = Tokenizer(models.BPE({"a": 0}, []))
        self.reference.decoder = decoders.ByteLevel()
        self.reference.save(str(self.directory / "tokenizer.json"))
        self.tokenizer = MetadataTokenizer.from_pretrained(self.directory)
        self.encoder = RecordingEncoder()
        self.tokenizer.encoder = self.encoder

    def test_no_host_backend_survives_loading_or_copying(self):
        tokenizer = self.tokenizer

        self.assertIs(maybe_make_thread_pool(tokenizer, 2), tokenizer)

        for other in (
            tokenizer,
            copy.copy(tokenizer),
            copy.deepcopy(tokenizer),
            pickle.loads(pickle.dumps(tokenizer)),
        ):
            require_metadata(other)

            self.assertEqual(other.convert_tokens_to_ids("a"), 0)

            with self.assertRaisesRegex(RuntimeError, "CPU token ID lookup"):
                other.convert_ids_to_tokens(0)

            if other is not tokenizer:
                self.assertIsNone(other.encoder)

            self.assertFalse(hasattr(other, "backend_tokenizer"))
            self.assertFalse(any(isinstance(v, Tokenizer) for v in vars(other).values()))

        with self.assertRaises(RuntimeError):
            require_metadata(self.reference)

    def test_parser_copies_share_only_model_state(self):
        first = self.tokenizer.for_parser()
        second = self.tokenizer.for_parser()

        self.assertIs(first.encoder, self.encoder)
        self.assertIsNone(self.tokenizer.samples)

        with first.samples.read(SampleView([Sample(7, b"x")])):
            with second.samples.read(SampleView([Sample(7, b"y")])):
                self.assertEqual(first.decode([7]), "x")
                self.assertEqual(second.decode([7]), "y")
                self.assertIsNone(copy.copy(first).samples)
                self.assertIsNone(pickle.loads(pickle.dumps(first)).samples)

            with self.assertRaises(RuntimeError):
                second.decode([7])

            self.assertEqual(first.decode([7]), "x")

    def test_parser_decodes_only_delivered_samples(self):
        parser = self.tokenizer.for_parser()
        samples = [Sample(1, b"\xe2"), Sample(2, b"\x82\xac"), Sample(1, b"\xe2")]

        with parser.samples.read(SampleView(samples)):
            self.assertEqual(parser.decode((1, 2, 1)), "€\ufffd")

            with self.assertRaisesRegex(RuntimeError, "alignment"):
                parser.decode([1, 1, 2])

    def test_remote_code_is_rejected_before_loading(self):
        with self.assertRaisesRegex(ValueError, "Local tokenizer metadata"):
            MetadataTokenizer.from_pretrained(self.directory, trust_remote_code=True)

    def test_chat_template_is_rendered_without_encoding(self):
        messages = [{"role": "user", "content": "a"}]
        result = self.tokenizer.apply_chat_template(
            messages, chat_template="{{ messages[0].content }}", tokenize=False
        )

        self.assertEqual(result, "a")
        self.assertEqual(self.encoder.calls, [])

    def test_legacy_special_tokens_are_specific_to_rank_assets(self):
        config = {"additional_special_tokens": ["<reserved>"], "extra_special_tokens": {}}
        (self.directory / "tokenizer_config.json").write_text(json.dumps(config))
        standard = MetadataTokenizer.from_pretrained(self.directory)

        self.assertEqual(standard.all_special_ids, [])

        ranks = self.directory / "rank-only"
        ranks.mkdir()
        (ranks / "tokenizer_config.json").write_text(json.dumps(config))

        asset = {
            "model": {"vocab": {"a": 0}},
            "added_tokens": [{"id": 1, "content": "<reserved>", "special": True}],
        }

        with patch("confer_gpu.metadata.load_asset", return_value=asset):
            tokenizer = MetadataTokenizer.from_pretrained(ranks)

        self.assertEqual(tokenizer.all_special_ids, [1])

        with self.assertRaisesRegex(RuntimeError, "CPU token ID lookup"):
            tokenizer.convert_ids_to_tokens([1], skip_special_tokens=True)

    def test_independent_tokenizers_are_unchanged(self):
        self.assertEqual(self.reference.encode("a").ids, [0])
        self.assertEqual(self.reference.decode([0]), "a")
        self.assertEqual(normalizers.NFC().normalize_str("e\u0301"), "é")

    def test_metadata_cannot_run_host_decoding_or_tokenization(self):
        with self.assertRaises(ValueError):
            self.tokenizer.decode([0])

        with self.assertRaises(RuntimeError):
            self.tokenizer.tokenize("a")

        with self.assertRaises(ValueError):
            self.tokenizer(["a"], truncation=True)

        with self.assertRaises(ValueError):
            self.tokenizer("a", return_offsets_mapping=True)

        with self.assertRaises(ValueError):
            self.tokenizer("a", return_tensors="pt")

        self.assertEqual(self.encoder.calls, [])

    def test_renderer_and_direct_encoding_share_device_truncation(self):
        self.encoder.encode = Mock(return_value=[1, 2, 3])
        options = {"truncation": True, "max_length": 2, "add_special_tokens": False}

        for side, expected in (("left", [2, 3]), ("right", [1, 2])):
            self.tokenizer.truncation_side = side

            self.assertEqual(self.tokenizer.encode("a", **options), expected)
            self.assertEqual(self.tokenizer("a", **options), {"input_ids": expected})

        with self.assertRaises(ValueError):
            self.tokenizer.encode("a", truncation=True)

        self.assertEqual(self.encoder.encode.call_count, 4)

    def test_device_failures_propagate_without_host_retry(self):
        self.encoder.encode = Mock(side_effect=RuntimeError("device unavailable"))

        with self.assertRaisesRegex(RuntimeError, "device unavailable"):
            self.tokenizer.encode("a")

        with self.assertRaisesRegex(RuntimeError, "device unavailable"):
            self.tokenizer(["a"])

        self.assertEqual(self.encoder.encode.call_count, 2)

    def test_profiling_checks_the_reloaded_vocabulary_before_cuda(self):
        self.tokenizer.encoder = None
        changed = Tokenizer(models.BPE({"b": 0}, []))
        changed.decoder = decoders.ByteLevel()
        changed.save(str(self.directory / "tokenizer.json"))

        with self.assertRaisesRegex(ValueError, "vocabulary disagree"):
            self.tokenizer.encode("a")

    def test_processor_can_forward_padding_side_without_padding(self):
        for side in ("left", "right"):
            tokenizer = MetadataTokenizer.from_pretrained(self.directory, padding_side=side)
            tokenizer.encoder = self.encoder
            processor = TextProcessor(tokenizer)

            with self.subTest(side=side):
                self.assertEqual(processor(text=["a"])["input_ids"], [[7]])

            with self.assertRaises(ValueError):
                tokenizer(["a"], padding=True, padding_side=side)

    def test_processor_and_profiling_use_the_supplied_encoder(self):
        processor = TextProcessor.from_pretrained(self.directory, tokenizer=self.tokenizer)

        self.assertIs(processor.tokenizer, self.tokenizer)

        result = processor(text=["a", "aa"])
        self.assertEqual(result["input_ids"], [[7], [7]])
        self.assertEqual(result["attention_mask"], [[1], [1]])
        self.assertEqual(self.tokenizer.encode("dummy", truncation=False), [7])
        self.assertEqual(self.encoder.calls, ["a", "aa", "dummy"])


if __name__ == "__main__":
    unittest.main()
