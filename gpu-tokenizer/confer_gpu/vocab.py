"""Validate byte-level tokenizer assets and build the GPU decode table."""

import json
from pathlib import Path
from typing import NamedTuple

from .added_tokens import index_added_tokens, merge_added_tokens, token_id
from .records import MAX_BYTES, WORDS, packed_table


def load_asset(directory):
    directory = Path(directory)
    tokenizer = directory / "tokenizer.json"
    ranks = directory / "tiktoken.model"

    if not tokenizer.exists() and ranks.is_file():
        from .ranks import convert

        return convert(ranks, byte_alphabet())

    config = json.loads(tokenizer.read_bytes())
    _validate_pipeline(config)

    metadata = directory / "tokenizer_config.json"
    if metadata.is_file():
        decoder = json.loads(metadata.read_bytes()).get("added_tokens_decoder", {})
        config["added_tokens"] = merge_added_tokens(config.get("added_tokens", []), decoder)

    return config


def load_encoder_asset(directory, index):
    asset = load_asset(directory)
    index.require_matches(TokenIndex(asset))

    return asset


def _validate_pipeline(config):
    match config:
        case {
            "model": {"type": "BPE", "vocab": dict() as vocab, "merges": list()},
            "decoder": {"type": "ByteLevel"},
        } if vocab:
            if config.get("padding") is not None or config.get("truncation") is not None:
                raise ValueError("Tokenizer padding and truncation must be disabled")

            _validate_post_processor(config.get("post_processor"))
        case _:
            raise ValueError("Expected a byte-level BPE tokenizer")


def _validate_post_processor(processor):
    match processor:
        case None | {"type": "ByteLevel"}:
            return
        case {"type": "Sequence", "processors": list() as steps}:
            if all(isinstance(step, dict) and step.get("type") == "ByteLevel" for step in steps):
                return

    raise ValueError("Unsupported tokenizer post-processor")


def byte_alphabet():
    # ByteLevel maps the non-printing bytes to code points starting at U+0100.
    alphabet = {}
    next_symbol = 256

    for byte in range(256):
        if 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174:
            alphabet[chr(byte)] = byte
        else:
            alphabet[chr(next_symbol)] = byte
            next_symbol += 1

    return alphabet


class Token(NamedTuple):
    payload: bytes
    special: bool


class TokenIndex:
    """One ordering for Transformers and the device output table."""

    def __init__(self, config):
        base = config["model"]["vocab"]
        if not isinstance(base, dict) or not base:
            raise ValueError("Expected a nonempty base vocabulary")

        self.base_size = len(base)
        self.ids = dict(base)
        self.added = index_added_tokens(config.get("added_tokens", []))

        for index, entry in self.added.items():
            name = entry["content"]
            if name not in self.ids and index != len(self.ids):
                raise ValueError("Added tokens must follow vocabulary order")

            if self.ids.setdefault(name, index) != index:
                raise ValueError("Conflicting token ID")

        self.names = self._ordered_names(base)

    def _ordered_names(self, base):
        # Allocate by entry count. Base tokens must occupy a contiguous prefix
        # even when the same token also appears in the added vocabulary.
        names = [""] * len(self.ids)

        for name, index in self.ids.items():
            limit = self.base_size if name in base else len(names)
            if not name or token_id(index) >= limit or names[index]:
                raise ValueError("Expected unique contiguous token IDs")

            names[index] = name

        return names

    def require_matches(self, other):
        if self.base_size != other.base_size or self.ids != other.ids or self.added != other.added:
            raise ValueError("Renderer and device vocabulary disagree")

    def tokens(self) -> tuple[Token, ...]:
        alphabet = byte_alphabet()

        return tuple(self._token(i, name, alphabet) for i, name in enumerate(self.names))

    def _token(self, index, name, alphabet):
        entry = self.added.get(index)
        special = entry is not None and entry["special"]

        payload = _decode_bytes(name, alphabet, special or index >= self.base_size)
        if entry is not None and payload != name.encode():
            raise ValueError("Conflicting added token")

        if not 0 < len(payload) <= MAX_BYTES:
            raise ValueError("Token outside record capacity")

        if special and len(payload) == 1:
            raise ValueError("JSON byte fallback requires visible single-byte tokens")

        return Token(payload, special)


def _decode_bytes(name, alphabet, allow_literal):
    try:
        return bytes(alphabet[char] for char in name)
    except KeyError:
        if allow_literal:
            return name.encode()

        raise ValueError("Invalid byte alphabet") from None


def vocabulary(config) -> tuple[Token, ...]:
    return TokenIndex(config).tokens()


def device_vocabulary(tokens, vocab_size, device):
    import torch

    if len(tokens) > vocab_size:
        raise ValueError("Model vocabulary is smaller than the tokenizer")

    rows = torch.frombuffer(packed_table(tokens), dtype=torch.int32)
    max_opens = max(t.payload.count(b"{") + t.payload.count(b"[") for t in tokens)

    return rows.view(-1, WORDS).to(device), max_opens
