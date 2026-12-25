"""Run against the installed image packages."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from vllm.plugins import load_endpoint_plugins, load_general_plugins
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.registry import TokenizerRegistry


class TokenizationEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_unsupported_requests_stop_before_rendering(self):
        from vllm.entrypoints.serve.tokenize.serving import ServingTokenization

        service = SimpleNamespace(
            model_config=SimpleNamespace(tokenizer_mode="confer_gpu"),
            _check_model=AsyncMock(return_value=None),
            create_error_response=ServingTokenization.create_error_response,
        )

        for handler, request in (
            (ServingTokenization.create_tokenize, SimpleNamespace(return_token_strs=True)),
            (ServingTokenization.create_detokenize, SimpleNamespace(tokens=[1])),
        ):
            with self.subTest(handler=handler.__name__):
                response = await handler(service, request, None)

                self.assertEqual(response.error.code, 400)


class InstalledPluginTests(unittest.TestCase):
    def test_wrong_tokenizer_rejected_before_construction(self):
        from vllm.tokenizers import registry

        backend = Mock()
        resolved = ("confer_gpu", "/model", (), {})

        with (
            patch.object(registry, "cached_resolve_tokenizer_args", return_value=resolved),
            self.assertRaisesRegex(ValueError, "GPU metadata tokenizer"),
        ):
            registry.get_tokenizer("/model", tokenizer_cls=backend)

        backend.from_pretrained.assert_not_called()

    def test_device_failure_invalidates_encoder(self):
        from confer_gpu._native import DeviceError
        from confer_gpu.encoder import DeviceEncoder

        for failure in (DeviceError, RuntimeError):
            with (
                self.subTest(failure=failure),
                patch("torch.cuda.device", return_value=nullcontext()),
                patch("confer_gpu.encoder.Tokenizer") as native,
            ):
                encoder = DeviceEncoder({}, 0)
                encode = native.return_value.encode_device

                encode.side_effect = ValueError("input limit")
                with self.assertRaises(ValueError):
                    encoder.encode("a")
                self.assertTrue(encoder.healthy)

                encode.side_effect = failure("device unavailable")
                with self.assertRaises(failure):
                    encoder.encode("a")
                self.assertFalse(encoder.healthy)

                with self.assertRaisesRegex(RuntimeError, "restart"):
                    encoder.encode("a")
                self.assertEqual(encode.call_count, 2)

    def test_multimodal_processor_must_keep_the_supplied_tokenizer(self):
        from vllm.multimodal.processing.context import InputProcessingContext

        model = Mock(tokenizer_mode="confer_gpu")
        model.get_multimodal_config.return_value.merge_mm_processor_kwargs.side_effect = dict
        tokenizer = object()
        context = InputProcessingContext(model, tokenizer)

        with patch("vllm.multimodal.processing.context.cached_processor_from_config") as load:
            load.return_value = SimpleNamespace(tokenizer=tokenizer)

            self.assertIs(context.get_hf_processor(), load.return_value)
            self.assertIs(load.call_args.kwargs["tokenizer"], tokenizer)

            for processor in (SimpleNamespace(), SimpleNamespace(tokenizer=object())):
                load.return_value = processor

                with self.assertRaisesRegex(ValueError, "retain the GPU tokenizer"):
                    context.get_hf_processor()

    def test_gpu_warmup_requires_every_enabled_input_path(self):
        from vllm.renderers.base import BaseRenderer

        for path in ("chat", "media", "readonly"):
            with self.subTest(path=path):
                renderer = Mock()
                renderer.model_config.tokenizer_mode = "confer_gpu"
                renderer.mm_processor = object() if path == "media" else None
                renderer._readonly_mm_processor = object() if path == "readonly" else None
                warmup = renderer.render_chat if path == "chat" else renderer._warmup_mm_processor
                warmup.side_effect = RuntimeError("input path unavailable")

                with self.assertRaisesRegex(RuntimeError, "input path unavailable"):
                    BaseRenderer.warmup(renderer, Mock())

                renderer.model_config.tokenizer_mode = "auto"
                BaseRenderer.warmup(renderer, Mock())

                self.assertEqual(warmup.call_count, 2)

    def test_discovery(self):
        load_general_plugins()

        from confer_gpu.metadata import MetadataTokenizer
        from confer_gpu.plugin import GpuPolicy
        from confer_gpu.renderer import GpuRenderer

        self.assertEqual([type(p) for p in load_endpoint_plugins(("generate",))], [GpuPolicy])
        self.assertIs(TokenizerRegistry.load_tokenizer_cls("confer_gpu"), MetadataTokenizer)
        self.assertIs(RENDERER_REGISTRY.load_renderer_cls("confer_gpu"), GpuRenderer)


if __name__ == "__main__":
    unittest.main()
