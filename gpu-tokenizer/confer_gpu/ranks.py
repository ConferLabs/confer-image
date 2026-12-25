"""Ranked byte-pair assets with a separate Han split."""

import base64
import hashlib
import json
from io import BytesIO

from .added_tokens import decoder_entries

# Rank files omit both the regex and the reserved-ID layout. Bind the
# translation to verified bytes instead of guessing from a file name.
RANK_DIGEST = "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103"
RESERVED_COUNT = 256

HAN_PATTERN = (
    r"[\p{Han}]+"
    r"|[^\r\n\p{L}\p{N}]?"
    r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?"
    r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def convert(path, alphabet):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != RANK_DIGEST:
        raise ValueError("Unrecognized rank table")

    metadata = json.loads(path.with_name("tokenizer_config.json").read_bytes())
    if metadata.get("tokenizer_class") != "TikTokenTokenizer":
        raise ValueError("Unsupported rank metadata")

    model = _bpe_model(_ranked_tokens(data, alphabet))
    added = _reserved_tokens(metadata.get("added_tokens_decoder"), len(model["vocab"]))

    return _tokenizer(model, added)


def _ranked_tokens(data, alphabet):
    symbols = {byte: char for char, byte in alphabet.items()}

    for line in BytesIO(data):
        encoded, rank = line.split()
        token = base64.b64decode(encoded, validate=True)

        yield int(rank), "".join(symbols[byte] for byte in token)


def _bpe_model(tokens):
    vocab = {}
    by_rank = []
    merges = []

    for rank, token in tokens:
        if rank != len(vocab):
            raise ValueError("Expected consecutive ranks starting at zero")

        if token in vocab:
            raise ValueError("Duplicate ranked token")

        merges.extend(_lower_ranked_splits(token, vocab, by_rank))
        vocab[token] = rank
        by_rank.append(token)

    return {"type": "RankedBPE", "ignore_merges": True, "merges": merges, "vocab": vocab}


def _lower_ranked_splits(token, vocab, by_rank):
    # Reuse the existing strings for every decomposition of this token.
    for cut in range(1, len(token)):
        left = vocab.get(token[:cut])
        if left is None:
            continue

        right = vocab.get(token[cut:])
        if right is not None:
            yield [by_rank[left], by_rank[right]]


def _reserved_tokens(decoder, first_id):
    entries = decoder_entries(decoder)
    reserved = range(first_id, first_id + RESERVED_COUNT)
    if any(index not in reserved for index in entries):
        raise ValueError("Unexpected reserved ID")

    tokens = [_reserved_token(index, entries.get(index)) for index in reserved]
    if len({token["content"] for token in tokens}) != len(tokens):
        raise ValueError("Duplicate reserved literal")

    return tokens


def _reserved_token(index, entry):
    if entry is None:
        entry = {"content": f"<|reserved_token_{index}|>", "special": False, "id": index}

    return {
        "normalized": False,
        "lstrip": False,
        "rstrip": False,
        "single_word": False,
        **entry,
    }


def _tokenizer(model, added):
    byte_level = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": True,
        "use_regex": False,
    }

    split = {
        "type": "Split",
        "pattern": {"Regex": HAN_PATTERN},
        "behavior": "Isolated",
        "invert": False,
    }

    return {
        "model": model,
        "added_tokens": added,
        "decoder": byte_level,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [split, byte_level]},
    }
