"""Exercise vLLM registration without importing the GPU runtime."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from confer_gpu.plugin import GpuPolicy, RequireGpuPolicy, register


class ChatTests(unittest.TestCase):
    def test_json_gate(self):
        from confer_gpu.policy import json_start, prepare_json

        config = SimpleNamespace(disable_any_whitespace=False)
        manager = Mock(vllm_config=SimpleNamespace(structured_outputs_config=config))
        supplied = {"confer_gpu.json_start": 42, "other": 1}
        params = SimpleNamespace(structured_outputs=None, extra_args=supplied)
        request = SimpleNamespace(sampling_params=params)

        self.assertIsNone(json_start(params))

        params.structured_outputs = SimpleNamespace(json_object=True)
        manager.should_fill_bitmask.return_value = True
        prepare_json(manager, request)

        self.assertEqual(json_start(params), [])
        self.assertEqual(params.extra_args["other"], 1)
        self.assertEqual(supplied["confer_gpu.json_start"], 42)

        manager.should_fill_bitmask.return_value = False
        manager.tokenizer.get_added_vocab.return_value = {"end": 7, "tool": 8, "other": 9}
        reasoner = Mock()
        reasoner.is_reasoning_end_streaming.side_effect = lambda ids, delta: ids == delta == [8]
        request.structured_output_request = SimpleNamespace(reasoner=reasoner)
        manager.reasoning_end_token_id.return_value = 7
        prepare_json(manager, request)

        self.assertEqual(json_start(params), [7, 8])

        manager.reasoning_end_token_id.return_value = None
        with self.assertRaises(ValueError):
            prepare_json(manager, request)

    def test_json_requires_an_engine_marker(self):
        from confer_gpu.policy import json_start

        params = SimpleNamespace(structured_outputs=SimpleNamespace(json_object=True))

        for args in (None, {}, {"confer_gpu.json_start": True}):
            params.extra_args = args

            with self.assertRaises(RuntimeError):
                json_start(params)

    def test_chat_constraints(self):
        from confer_gpu.policy import supports_chat_constraints

        function = SimpleNamespace(strict=None)
        request = SimpleNamespace(
            response_format=SimpleNamespace(type="json_object"),
            tools=[SimpleNamespace(function=function)],
            tool_choice="auto",
        )

        self.assertTrue(supports_chat_constraints(request))

        request.tool_choice = "none"
        self.assertTrue(supports_chat_constraints(request))

        request.tool_choice = "required"
        self.assertFalse(supports_chat_constraints(request))

        request.tool_choice = "auto"
        function.strict = True
        self.assertFalse(supports_chat_constraints(request))

        function.strict = None
        request.response_format.type = "json_schema"
        self.assertFalse(supports_chat_constraints(request))


class SamplingTests(unittest.TestCase):
    def setUp(self):
        exceptions = SimpleNamespace(VLLMValidationError=ValueError)
        self.enterContext(patch.dict(sys.modules, {"vllm.exceptions": exceptions}))
        self.params = SimpleNamespace(
            repetition_penalty=1.0,
            logit_bias=None,
            logprobs=None,
            prompt_logprobs=None,
            logprob_token_ids=None,
            trace_decode_token_ids=None,
            bad_words=None,
            min_tokens=0,
            ignore_eos=False,
            stop=[],
            stop_token_ids=[],
            include_stop_str_in_output=False,
            thinking_token_budget=None,
            structured_outputs=None,
            allowed_token_ids=None,
        )

    def assert_rejected(self, target, **changes):
        from confer_gpu.policy import validate_sampling

        for field, value in changes.items():
            with (
                self.subTest(field=field, value=value),
                patch.object(target, field, value),
                self.assertRaises(ValueError),
            ):
                validate_sampling(self.params, 7)

    def test_json_sampling(self):
        from confer_gpu.policy import validate_sampling

        constraint = SimpleNamespace(
            json_object=True, disable_any_whitespace=False, whitespace_pattern=None
        )
        self.params.structured_outputs = constraint
        validate_sampling(self.params, 7)

        self.assert_rejected(
            constraint, json_object=False, disable_any_whitespace=True, whitespace_pattern=" "
        )
        self.assert_rejected(
            self.params,
            allowed_token_ids=[1],
            stop=["}"],
            stop_token_ids=[7],
            include_stop_str_in_output=True,
            thinking_token_budget=0,
            min_tokens=1,
            ignore_eos=True,
        )

    def test_masked_logits_require_finite_scaling(self):
        for penalty in (1e-50, 1e50, float("nan")):
            self.assert_rejected(self.params, repetition_penalty=penalty)

        for bias in (-1e50, 1e50, float("nan")):
            self.assert_rejected(self.params, logit_bias={1: bias})

    def test_constraints(self):
        from confer_gpu.policy import validate_sampling

        self.params.stop_token_ids = [7]
        self.params.allowed_token_ids = [0, 7]
        validate_sampling(self.params, 7)

        self.assert_rejected(self.params, logprobs=0, prompt_logprobs=0, logprob_token_ids=[1])
        self.assert_rejected(self.params, trace_decode_token_ids=[1], bad_words=["a"])

        for invalid in (-1, 8):
            self.assert_rejected(self.params, allowed_token_ids=[invalid], stop_token_ids=[invalid])


class PluginTests(unittest.TestCase):
    def setUp(self):
        self.tokenizers = {}
        self.renderers = {}
        tokenizer = SimpleNamespace(
            tokenizers=self.tokenizers, register=self.registration(self.tokenizers)
        )
        renderer = SimpleNamespace(
            renderers=self.renderers, register=self.registration(self.renderers)
        )
        modules = {
            "vllm.tokenizers.registry": SimpleNamespace(TokenizerRegistry=tokenizer),
            "vllm.renderers.registry": SimpleNamespace(RENDERER_REGISTRY=renderer),
        }
        self.enterContext(patch.dict(sys.modules, modules))

    def registration(self, entries):
        def add(mode, module, name):
            self.assertNotIn(mode, entries)
            entries[mode] = (module, name)

        return add

    def test_repeat_registration(self):
        register()
        register()

        self.assertEqual(
            self.tokenizers, {"confer_gpu": ("confer_gpu.metadata", "MetadataTokenizer")}
        )
        self.assertEqual(self.renderers, {"confer_gpu": ("confer_gpu.renderer", "GpuRenderer")})
        self.assertNotIn("confer_gpu.renderer", sys.modules)

    def test_conflicts_leave_both_registries_unchanged(self):
        for registry in (self.tokenizers, self.renderers):
            registry["confer_gpu"] = ("other", "Other")
            before = self.tokenizers.copy(), self.renderers.copy()

            with self.assertRaises(RuntimeError):
                register()

            self.assertEqual((self.tokenizers, self.renderers), before)
            registry.clear()


class FakeRenderer:
    ready = True


class EndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = SimpleNamespace(
            model_config=SimpleNamespace(tokenizer_mode="confer_gpu"),
            renderer=FakeRenderer(),
        )
        self.state = SimpleNamespace(
            engine_client=self.engine, server=SimpleNamespace(should_exit=False)
        )
        self.scope = {
            "app": SimpleNamespace(state=self.state),
            "type": "http",
            "path": "/v1/chat/completions",
        }
        self.handler = AsyncMock()
        self.guard = RequireGpuPolicy(self.handler)
        renderer = SimpleNamespace(GpuRenderer=FakeRenderer)
        self.enterContext(patch.dict(sys.modules, {"confer_gpu.renderer": renderer}))

    async def assert_unavailable(self):
        send = AsyncMock()
        receive = AsyncMock(return_value={"type": "lifespan.startup"})
        await self.guard(dict(self.scope, type="lifespan"), receive, send)
        receive.assert_awaited_once()
        self.assertEqual(send.await_args.args[0]["type"], "lifespan.startup.failed")

        send.reset_mock()
        await self.guard(self.scope, None, send)

        self.assertEqual(send.await_args_list[0].args[0]["status"], 503)
        self.assertEqual(send.await_args.args[0], {"type": "http.response.body", "body": b""})

        send.reset_mock()
        await self.guard(dict(self.scope, type="websocket"), None, send)
        send.assert_awaited_once_with({"type": "websocket.close", "code": 1011})
        self.handler.assert_not_awaited()

    async def test_routes_without_parser_samples_are_rejected(self):
        await GpuPolicy().init_state(self.engine, self.state, None)

        for path in (
            "/v1/responses",
            "/v1/chat/completions/batch",
            "/v1/chat/completions/derender",
            "/v1/completions/derender",
        ):
            send = AsyncMock()
            await self.guard(dict(self.scope, path=path), None, send)

            self.assertEqual(send.await_args_list[0].args[0]["status"], 400)
            self.handler.assert_not_awaited()

    async def test_missing_plugin(self):
        await self.assert_unavailable()

    async def test_unrecognized_session(self):
        self.state.confer_gpu = Mock()
        await self.assert_unavailable()

    async def test_failed_activation(self):
        plugin = GpuPolicy()
        self.engine.model_config.tokenizer_mode = "hf"

        with self.assertRaises(RuntimeError):
            await plugin.init_state(self.engine, self.state, None)

        self.assertFalse(hasattr(self.state, "confer_gpu"))

        self.engine.model_config.tokenizer_mode = "confer_gpu"
        self.engine.renderer.ready = False

        with self.assertRaises(RuntimeError):
            await plugin.init_state(self.engine, self.state, None)

        await self.assert_unavailable()

    async def test_second_engine_cannot_replace_the_first(self):
        plugin = GpuPolicy()
        await plugin.init_state(self.engine, self.state, None)

        replacement = SimpleNamespace(
            model_config=self.engine.model_config, renderer=FakeRenderer()
        )

        with self.assertRaisesRegex(RuntimeError, "already active"):
            await plugin.init_state(replacement, self.state, None)

        await self.guard(self.scope, None, None)
        self.handler.assert_awaited_once()

    async def test_encoder_failure_requests_server_restart(self):
        await GpuPolicy().init_state(self.engine, self.state, None)

        async def fail(scope, receive, send):
            self.engine.renderer.ready = False
            raise RuntimeError("Encoder failed")

        self.handler.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "Encoder failed"):
            await self.guard(self.scope, None, None)

        self.assertTrue(self.state.server.should_exit)

    async def test_device_failure_withdraws_readiness(self):
        await GpuPolicy().init_state(self.engine, self.state, None)

        self.engine.renderer.ready = False
        await self.assert_unavailable()
        self.assertTrue(self.state.server.should_exit)

    async def test_only_verified_engine_can_serve(self):
        await GpuPolicy().init_state(self.engine, self.state, None)
        await self.guard(self.scope, None, None)
        self.handler.assert_awaited_once()

        self.handler.reset_mock()

        self.engine.model_config.tokenizer_mode = "hf"
        await self.assert_unavailable()

        self.engine.model_config.tokenizer_mode = "confer_gpu"
        self.engine.renderer = FakeRenderer()
        await self.assert_unavailable()

        self.state.engine_client = object()
        await self.assert_unavailable()


if __name__ == "__main__":
    unittest.main()
