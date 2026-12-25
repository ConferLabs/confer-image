"""Register the metadata backend and GPU renderer without initializing CUDA."""

from . import policy

_MODE = "confer_gpu"
_TOKENIZER = ("confer_gpu.metadata", "MetadataTokenizer")
_RENDERER = ("confer_gpu.renderer", "GpuRenderer")


def register():
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    # vLLM allows overwrites. Accept only an exact repeat in this process.
    tokenizer = TokenizerRegistry.tokenizers.get(_MODE)
    renderer = RENDERER_REGISTRY.renderers.get(_MODE)

    if (tokenizer, renderer) == (_TOKENIZER, _RENDERER):
        return

    if tokenizer is not None or renderer is not None:
        raise RuntimeError("Conflicting GPU tokenizer registration")

    TokenizerRegistry.register(_MODE, *_TOKENIZER)
    RENDERER_REGISTRY.register(_MODE, *_RENDERER)


class GpuPolicy:
    """Activate the GPU renderer after vLLM finishes renderer warmup."""

    name = _MODE
    required_tasks = None

    def attach_router(self, app):
        # This plugin adds no routes.
        pass

    async def init_state(self, engine_client, state, args):
        from .renderer import GpuRenderer

        if engine_client is None or engine_client.model_config.tokenizer_mode != _MODE:
            raise RuntimeError("GPU tokenizer mode required")

        if hasattr(state, "confer_gpu"):
            raise RuntimeError("GPU serving session already active")

        renderer = engine_client.renderer
        if type(renderer) is not GpuRenderer or not renderer.ready:
            raise RuntimeError("A verified GPU renderer is required")

        state.confer_gpu = policy.ServingSession(engine_client, renderer)


# These handlers construct parsers without binding the GPU samples.
_UNSUPPORTED_ROUTES = (
    "/v1/responses",
    "/v1/chat/completions/batch",
    "/v1/chat/completions/derender",
    "/v1/completions/derender",
)


async def _reject(send, status):
    await send({"type": "http.response.start", "status": status, "headers": []})
    await send({"type": "http.response.body", "body": b""})


class RequireGpuPolicy:
    """Mandatory ASGI guard since vLLM skips undiscoverable endpoint plugins."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        state = scope["app"].state
        engine = getattr(state, "engine_client", None)
        session = getattr(state, "confer_gpu", None)

        if type(session) is not policy.ServingSession:
            await _unavailable(scope, receive, send)
            return

        try:
            if not session.ready_for(engine):
                await _unavailable(scope, receive, send)
            elif scope["type"] == "http" and scope["path"].rstrip("/") in _UNSUPPORTED_ROUTES:
                await _reject(send, 400)
            else:
                await self.app(scope, receive, send)
        finally:
            # vLLM watches the engine. A failed frontend encoder also
            # needs a fresh process from the service manager.
            if not session.ready_for(engine):
                state.server.should_exit = True


async def _unavailable(scope, receive, send):
    # Uvicorn can treat an exception during startup as an unsupported
    # lifespan protocol. Explicit failure prevents the server from starting.
    message = "GPU tokenizer unavailable"
    if scope["type"] == "lifespan":
        await receive()
        await send({"type": "lifespan.startup.failed", "message": message})
    elif scope["type"] == "http":
        await _reject(send, 503)
    elif scope["type"] == "websocket":
        await send({"type": "websocket.close", "code": 1011})
    else:
        raise RuntimeError(message)
