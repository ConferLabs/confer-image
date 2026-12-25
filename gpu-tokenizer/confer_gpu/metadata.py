"""Transformers adapter for template rendering and GPU-only encoding."""

import copy
import json
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

from tokenizers import AddedToken
from transformers import PreTrainedTokenizerBase

from .parser import ParserSamples
from .vocab import TokenIndex, load_asset, load_encoder_asset


class MetadataTokenizer(PreTrainedTokenizerBase):
    """Expose vocabulary and template metadata before the encoder is attached."""

    confer_gpu = True
    is_fast = False
    model_input_names: ClassVar[list[str]] = ["input_ids", "attention_mask"]

    @classmethod
    def from_pretrained(
        cls, path_or_repo_id, *args, trust_remote_code=False, download_dir=None, **kwargs
    ):
        directory = Path(path_or_repo_id)
        if trust_remote_code or not directory.is_dir():
            raise ValueError("Local tokenizer metadata required")

        # Rank-only assets use the legacy list of reserved tokens. An empty
        # named-token map would hide it during Transformers' config migration.
        if not (directory / "tokenizer.json").is_file():
            config = json.loads((directory / "tokenizer_config.json").read_bytes())
            if not config.get("extra_special_tokens") and config.get("additional_special_tokens"):
                kwargs["extra_special_tokens"] = config["additional_special_tokens"]

        kwargs["local_files_only"] = True
        return super().from_pretrained(directory, *args, **kwargs)

    def __init__(self, *, name_or_path, **kwargs):
        super().__init__(name_or_path=name_or_path, **kwargs)

        self.index = TokenIndex(load_asset(name_or_path))
        specials = {entry["content"] for entry in self.index.added.values() if entry["special"]}
        if self.split_special_tokens or not specials.issuperset(self.all_special_tokens):
            raise ValueError("Special tokens must match the GPU vocabulary")

        self._added = {}

        for index, entry in self.index.added.items():
            options = entry.copy()
            del options["id"]
            self._added[index] = AddedToken(**options)

        self.max_token_id = len(self.index.names) - 1
        self.max_chars_per_token = max(map(len, self.index.ids))

        self.encoder = None
        self.samples = None

    def __len__(self):
        return len(self.index.ids)

    @property
    def vocab_size(self):
        return self.index.base_size

    def get_vocab(self):
        return MappingProxyType(self.index.ids)

    def get_added_vocab(self):
        return {str(token): index for index, token in self._added.items()}

    @property
    def added_tokens_decoder(self):
        return self._added.copy()

    def convert_tokens_to_ids(self, tokens):
        if tokens is None:
            return None

        unknown = self.index.ids.get(self.unk_token)
        if isinstance(tokens, str):
            return self.index.ids.get(tokens, unknown)

        return [self.index.ids.get(token, unknown) for token in tokens]

    def convert_ids_to_tokens(self, ids, skip_special_tokens=False):
        raise RuntimeError("CPU token ID lookup is disabled")

    def num_special_tokens_to_add(self, pair=False):
        # Supported assets leave all special-token insertion to the template.
        return 0

    def for_parser(self):
        # Share the read-only vocabulary and the device encoder. Each parser
        # gets a separate sample reader, even for two choices of one request.
        tokenizer = copy.copy(self)
        tokenizer.encoder = self.encoder
        tokenizer.samples = ParserSamples()

        return tokenizer

    def __getstate__(self):
        # Processor construction and worker serialization copy only metadata.
        return {**vars(self), "encoder": None, "samples": None}

    def _device_encoder(self):
        if self.encoder is not None:
            return self.encoder

        # Profiling workers have no API renderer. Release their scratch buffers
        # after each synthetic batch so they do not compete with the KV cache.
        import torch

        from .encoder import DeviceEncoder

        asset = load_encoder_asset(self.name_or_path, self.index)

        return DeviceEncoder(asset, torch.cuda.current_device())

    def encode(self, text, *, truncation=False, max_length=None, add_special_tokens=True):
        # vLLM supplies max_length + 1 to detect overlong multimodal prompts.
        if not isinstance(text, str):
            raise ValueError("Expected a single string")

        if truncation and (type(max_length) is not int or max_length < 1):
            raise ValueError("Truncation requires a positive token limit")

        ids = self._device_encoder().encode(text)
        if not truncation:
            return ids

        return ids[-max_length:] if self.truncation_side == "left" else ids[:max_length]

    def __call__(
        self,
        text,
        *,
        add_special_tokens=True,
        max_length=None,
        padding=False,
        padding_side=None,
        truncation=False,
        return_offsets_mapping=False,
        return_token_type_ids=False,
        return_tensors=None,
    ):
        if padding or return_offsets_mapping or return_token_type_ids:
            raise ValueError("GPU tokenization does not support padding, offsets or type IDs")

        # vLLM's sync and async renderers both request a single list of IDs.
        if isinstance(text, str):
            if return_tensors is not None:
                raise ValueError("Single prompts return token IDs as a list")

            ids = self.encode(
                text,
                add_special_tokens=add_special_tokens,
                truncation=truncation,
                max_length=max_length,
            )

            return {"input_ids": ids}

        # ProcessorMixin batches media placeholders and converts the merged
        # output to tensors itself. Truncation would break placeholder alignment.
        if not isinstance(text, list) or not all(isinstance(t, str) for t in text):
            raise ValueError("Expected a batch of multimodal placeholders")

        if truncation or max_length is not None or return_tensors not in (None, "pt"):
            raise ValueError("Unsupported multimodal tokenization options")

        encoder = self._device_encoder()
        ids = [encoder.encode(t) for t in text]

        return {"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]}

    def tokenize(self, *args, **kwargs):
        raise RuntimeError("Token strings and offsets are unavailable in GPU mode")

    def convert_tokens_to_string(self, tokens):
        raise RuntimeError("Decoding requires GPU sample records")

    def decode(self, token_ids):
        if self.samples is None:
            raise ValueError("Cannot decode supplied token IDs")

        return b"".join(self.samples.pieces(token_ids)).decode("utf-8", "replace")


def require_metadata(tokenizer):
    if type(tokenizer) is not MetadataTokenizer:
        raise RuntimeError("GPU serving requires a metadata-only tokenizer")
