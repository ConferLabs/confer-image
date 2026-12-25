"""CPU references for device and loopback parity tests."""

import json
from pathlib import Path

from tokenizers import Tokenizer


def reference_encoder(directory: Path, config):
    path = directory / "tokenizer.json"
    if not path.exists():
        return _rank_encoder(directory)

    reference = Tokenizer.from_file(str(path))
    # A literal supplied only by tokenizer_config.json may reuse a base ID.
    # In that case its matching behavior changes without growing the vocabulary.
    if len(reference.get_added_tokens_decoder()) != len(config.get("added_tokens", [])):
        reference = Tokenizer.from_str(json.dumps(config, ensure_ascii=False))

    return lambda text: reference.encode(text, add_special_tokens=False).ids


def _rank_encoder(root):
    import tiktoken
    from confer_gpu.ranks import HAN_PATTERN
    from tiktoken.load import load_tiktoken_bpe

    ranks = load_tiktoken_bpe(str(root / "tiktoken.model"))
    metadata = json.loads((root / "tokenizer_config.json").read_bytes())
    literals = metadata["added_tokens_decoder"]
    specials = {
        literals.get(str(i), {}).get("content", f"<|reserved_token_{i}|>"): i
        for i in range(len(ranks), len(ranks) + 256)
    }
    reference = tiktoken.Encoding(
        name="reference", pat_str=HAN_PATTERN, mergeable_ranks=ranks, special_tokens=specials
    )

    def encode(text):
        result = []

        for chunk in rank_chunks(text):
            result.extend(reference.encode(chunk, allowed_special="all"))

        return result

    return encode


def rank_chunks(text):
    window_size = 400_000
    run_limit = 25_000

    for start in range(0, len(text), window_size):
        window = text[start : start + window_size]
        run = offset = 0

        for i, char in enumerate(window):
            if i and char.isspace() != window[i - 1].isspace():
                run = 0

            if run == run_limit:
                yield window[offset:i]
                offset = i
                run = 0

            run += 1

        yield window[offset:]
