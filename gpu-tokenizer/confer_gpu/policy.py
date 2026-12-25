"""Enforce the GPU-only serving contract at worker and API boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.engine.protocol import EngineClient

    from .renderer import GpuRenderer


@dataclass(frozen=True)
class ServingSession:
    """The engine and renderer that passed warmup in this API process."""

    engine: EngineClient
    renderer: GpuRenderer

    def ready_for(self, engine):
        return (
            engine is self.engine
            and engine.renderer is self.renderer
            and engine.model_config.tokenizer_mode == "confer_gpu"
            and self.renderer.ready
        )


def supports_chat_constraints(request) -> bool:
    output = request.response_format
    if output is not None and output.type not in ("text", "json_object"):
        return False

    if request.tool_choice not in (None, "auto", "none"):
        return False

    return not any(tool.function.strict for tool in request.tools or ())


def validate_generation(params, tokenizer):
    """Reject unsupported options before HTTP streaming commits the status."""
    from vllm.exceptions import VLLMValidationError
    from vllm.sampling_params import BeamSearchParams

    if isinstance(params, BeamSearchParams):
        raise VLLMValidationError("GPU mode excludes beam search")

    validate_sampling(params, tokenizer.max_token_id)


def validate_sampling(params, max_token_id):
    from vllm.exceptions import VLLMValidationError

    # V2 scales masked logits in FP32. Leave exponent headroom for both
    # the scale and its reciprocal so masked infinities cannot become NaNs.
    if not 2**-63 <= params.repetition_penalty <= 2**63:
        raise VLLMValidationError("Repetition penalty outside GPU sampling range")

    if params.logit_bias and any(not -100 <= bias <= 100 for bias in params.logit_bias.values()):
        raise VLLMValidationError("Logit bias outside the supported range")

    if params.structured_outputs is not None:
        _validate_json_sampling(params)

    logprobs = (params.logprobs, params.prompt_logprobs, params.logprob_token_ids)
    if any(option is not None for option in logprobs):
        raise VLLMValidationError("GPU mode excludes logprobs")

    if params.bad_words or params.trace_decode_token_ids is not None:
        raise VLLMValidationError("GPU mode excludes bad words and trace replay")

    for ids in (params.allowed_token_ids, params.stop_token_ids):
        if any(not 0 <= token <= max_token_id for token in ids or ()):
            raise VLLMValidationError("Token constraint outside tokenizer vocabulary")


def _validate_json_sampling(params):
    from vllm.exceptions import VLLMValidationError

    constraint = params.structured_outputs
    if (
        constraint.json_object is not True
        or constraint.disable_any_whitespace
        or constraint.whitespace_pattern is not None
    ):
        raise VLLMValidationError("GPU structured output requires JSON object mode")

    if (
        params.allowed_token_ids is not None
        or params.stop
        or params.stop_token_ids
        or params.include_stop_str_in_output
        or params.thinking_token_budget is not None
        or params.min_tokens
        or params.ignore_eos
    ):
        raise VLLMValidationError("Conflicting sampling constraints for JSON output")


_JSON_START = "confer_gpu.json_start"


def prepare_json(manager, request) -> None:
    """Resolve the reasoning boundary before scheduling, overriding any client value."""
    params = request.sampling_params
    if (
        params.structured_outputs.json_object is not True
        or manager.vllm_config.structured_outputs_config.disable_any_whitespace
    ):
        raise ValueError("Unsupported GPU grammar")

    markers = [] if manager.should_fill_bitmask(request) else _reasoning_ends(manager, request)
    params.extra_args = {**(params.extra_args or {}), _JSON_START: markers}


def _reasoning_ends(manager, request):
    primary = manager.reasoning_end_token_id(request)
    if primary is None:
        raise ValueError("GPU JSON requires a reasoning-end token")

    # A parser can also leave reasoning on another control token. Probe
    # its public transition rule once at admission, never on sampled IDs.
    reasoner = request.structured_output_request.reasoner
    alternates = [
        token
        for token in manager.tokenizer.get_added_vocab().values()
        if token != primary and reasoner.is_reasoning_end_streaming([token], [token])
    ]

    return [primary, *alternates]


def json_start(params) -> list[int] | None:
    """None selects plain text. An empty list starts JSON immediately."""
    if params is None or params.structured_outputs is None:
        return None

    markers = (params.extra_args or {}).get(_JSON_START)
    if not isinstance(markers, list) or any(type(token) is not int for token in markers):
        raise RuntimeError("Missing GPU grammar configuration")

    return markers
