import asyncio
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from vllm.renderers.hf import HfRenderer

from ._native import SHORT_SCALARS
from .encoder import DeviceEncoder
from .metadata import require_metadata
from .vocab import load_encoder_asset


class GpuRenderer(HfRenderer):
    def __init__(self, config, tokenizer):
        model = config.model_config
        if not config.use_v2_model_runner or model.enable_prompt_embeds:
            raise ValueError("confer_gpu requires V2 and no prompt embeddings")

        if model.hf_config.model_type == "gpt_oss":
            raise ValueError("Harmony renders tokens outside the GPU encoder")

        require_metadata(tokenizer)

        self.tokenizer_path = model.tokenizer
        super().__init__(config, tokenizer)
        require_metadata(self.get_tokenizer())
        self._verified = None

        self._long_prompts = ThreadPoolExecutor(max_workers=1)
        self._resources.callback(self._long_prompts.shutdown, wait=False, cancel_futures=True)

        # vLLM calls this after text validation and before token truncation.
        self._tokenize_prompt_async = self._schedule_encoding

    async def _schedule_encoding(self, prompt, params):
        # Reserve the default renderer worker for the four smallest graphs.
        executor = self._long_prompts if len(prompt["prompt"]) > SHORT_SCALARS else self._executor
        loop = asyncio.get_running_loop()

        return await loop.run_in_executor(executor, self._tokenize_prompt, prompt, params)

    @property
    def ready(self):
        if self._verified is None:
            return False

        return self._is_bound(*self._verified)

    def _is_bound(self, tokenizer, encoder):
        return (
            self.get_tokenizer() is tokenizer and tokenizer.encoder is encoder and encoder.healthy
        )

    def _text_only(self, params):
        if params.return_assistant_tokens_mask:
            raise ValueError("Assistant token masks require token offsets")

        # Supplying the local template keeps vLLM from discovering a second
        # tokenizer through AutoProcessor during chat template resolution.
        options = params.chat_template_kwargs
        template = self.get_tokenizer().get_chat_template(
            params.chat_template, tools=options.get("tools")
        )

        return replace(
            params, chat_template=template, chat_template_kwargs={**options, "tokenize": False}
        )

    def render_messages(self, messages, params):
        return super().render_messages(messages, self._text_only(params))

    async def render_messages_async(self, messages, params):
        return await super().render_messages_async(messages, self._text_only(params))

    def _bind_encoder(self, tokenizer):
        require_metadata(tokenizer)
        asset = load_encoder_asset(self.tokenizer_path, tokenizer.index)
        if tokenizer.encoder is None:
            tokenizer.encoder = DeviceEncoder(asset, 0)

        encoder = tokenizer.encoder
        if type(encoder) is not DeviceEncoder or not encoder.healthy:
            raise RuntimeError("Expected a healthy GPU encoder")

        return encoder

    def warmup(self, chat_params):
        # A failed second warmup must revoke the previous verification.
        self._verified = None
        tokenizer = self.get_tokenizer()
        encoder = self._bind_encoder(tokenizer)

        super().warmup(chat_params)
        if not self._is_bound(tokenizer, encoder):
            raise RuntimeError("GPU tokenizer changed during warmup")

        _verify_encoding(tokenizer, encoder.uses_nfc)
        if not self._is_bound(tokenizer, encoder):
            raise RuntimeError("GPU tokenizer changed during verification")

        self._verified = (tokenizer, encoder)


def _verify_encoding(tokenizer, uses_nfc):
    tokens = tokenizer.index.tokens()
    probe = "cafe\u0301 你好👋🏾\r\n 01234"
    expected = unicodedata.normalize("NFC", probe) if uses_nfc else probe

    ids = tokenizer.encode(probe, add_special_tokens=False)
    if any(type(i) is not int or not 0 <= i < len(tokens) for i in ids):
        raise RuntimeError("Invalid GPU token ID during warmup")

    if b"".join(tokens[i].payload for i in ids) != expected.encode():
        raise RuntimeError("GPU tokenizer round trip failed")
