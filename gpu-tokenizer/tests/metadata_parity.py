"""Offline comparison with Transformers and XGrammar. No GPU required."""

import argparse
import json
from pathlib import Path

import xgrammar as xgr
from confer_gpu.metadata import MetadataTokenizer
from confer_gpu.vocab import load_asset, vocabulary
from tokenizers import Tokenizer
from transformers import TokenizersBackend


def reference(directory):
    if (directory / "tokenizer.json").is_file():
        return TokenizersBackend.from_pretrained(directory, local_files_only=True)

    # Transformers needs the converted BPE for rank-only assets. Device
    # parity separately checks the conversion against tiktoken.
    asset = load_asset(directory)
    asset["model"]["type"] = "BPE"
    backend = Tokenizer.from_str(json.dumps(asset, ensure_ascii=False))
    config = json.loads((directory / "tokenizer_config.json").read_bytes())
    keys = (
        "bos_token",
        "eos_token",
        "pad_token",
        "unk_token",
        "model_max_length",
        "additional_special_tokens",
        "chat_template",
    )
    options = {key: config[key] for key in keys if key in config}
    template = directory / "chat_template.jinja"
    if template.is_file():
        options["chat_template"] = template.read_text(encoding="utf-8")

    return TokenizersBackend(tokenizer_object=backend, **options)


def check(directory):
    actual = MetadataTokenizer.from_pretrained(directory)
    expected = reference(directory)
    if (
        actual.get_vocab() != expected.get_vocab()
        or actual.get_added_vocab() != expected.get_added_vocab()
    ):
        raise RuntimeError("Vocabulary mismatch")

    for field in (
        "vocab_size",
        "special_tokens_map",
        "all_special_ids",
        "chat_template",
        "model_max_length",
        "padding_side",
        "truncation_side",
    ):
        if getattr(actual, field) != getattr(expected, field):
            raise RuntimeError(f"Metadata mismatch in {field}")

    check_bytes(expected, actual.index.tokens())


def check_bytes(tokenizer, tokens):
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=len(tokenizer))
    if info.decoded_vocab != [t.payload for t in tokens]:
        raise RuntimeError("GPU and reference vocabulary bytes disagree")

    return info


def grammar_reference(directory):
    tokens = vocabulary(load_asset(directory))

    return check_bytes(reference(directory), tokens), tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)

    for directory in parser.parse_args().directories:
        check(directory)

    print("Metadata and grammar parity passed")
