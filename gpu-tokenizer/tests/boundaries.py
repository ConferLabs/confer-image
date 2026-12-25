"""Exercise byte-level splitting separately from normalization and BPE."""

import ctypes
import itertools
import json
import random
import sys
from enum import IntEnum
from pathlib import Path

from tokenizers import Regex, pre_tokenizers


def check_span_search(check_span):
    check_span.argtypes = (ctypes.c_uint32,)
    check_span.restype = ctypes.c_bool
    # Exercise both sides of each doubling, including the linear scan cutoff.
    lengths = {2**power + delta for power in range(6, 20) for delta in (-1, 0, 1)}

    for length in sorted(lengths | {1, 2, 25000, 400000, 1048576}):
        if not check_span(length):
            raise ValueError(f"Span search failed at length {length}")


class Rule(IntEnum):
    """Mirrors PretokKind in rule_types.h."""

    BYTE_LEVEL = 0
    TRIPLETS = 1
    SINGLE = 2
    SPANS = 3
    CASE = 4
    HAN = 5


def corpus():
    yield "\u0301AA"
    yield "\u3040\u3040"
    yield "\u088f'something"
    yield "a'REd 'ſ! \t'sa ’s12345"
    yield "!\r\n \n  a \r \n\tb"

    for chars in itertools.product("a1! \r\n\u0301\u093f's", repeat=5):
        yield "".join(chars)

    for fragment in ("!", "a", "\n", "\r\n ", "\t", "\u200d", "漢", "ア・", "1"):
        yield "!" + fragment * 1024 + "é"

    rng = random.Random(42)
    alphabet = "aBAeRél々〇〸ʻⅠⅰ'ſ! #/\t\n\r-。字ア・ガ١5²\u2060\u200d\u0301👍🏾"

    for _ in range(10000):
        yield "".join(rng.choices(alphabet, k=48))


def reference_for(path):
    if path.name == "tiktoken.model":
        from confer_gpu.ranks import HAN_PATTERN

        patterns = [HAN_PATTERN]
    else:
        pipeline = json.loads(path.read_bytes())["pre_tokenizer"]
        if pipeline["type"] == "ByteLevel":
            return Rule.BYTE_LEVEL, False, pre_tokenizers.ByteLevel(add_prefix_space=False)
        patterns = [
            step["pattern"]["Regex"]
            for step in pipeline["pretokenizers"]
            if step["type"] == "Split"
        ]

    pattern = patterns[0]
    if len(patterns) == 3:
        rule = Rule.SPANS
    elif r"\p{Han}" in pattern:
        rule = Rule.HAN
    elif r"\p{Lu}" in pattern:
        rule = Rule.CASE
    else:
        rule = Rule.TRIPLETS if "{1,3}" in pattern else Rule.SINGLE

    steps = [pre_tokenizers.Split(Regex(p), "isolated") for p in patterns]

    return rule, r"\p{M}" in pattern, pre_tokenizers.Sequence(steps)


def main():
    rule, marks, reference = reference_for(Path(sys.argv[1]))
    library = ctypes.CDLL(sys.argv[2])
    check_span_search(library.check_span)
    boundaries = library.boundaries
    words = ctypes.POINTER(ctypes.c_uint32)
    boundaries.argtypes = (words, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_bool, words)
    boundaries.restype = None

    for count, text in enumerate(corpus(), 1):
        array = ctypes.c_uint32 * len(text)
        result = array()
        boundaries(array(*map(ord, text)), len(text), rule, marks, result)
        actual = [i for i, v in enumerate(result) if v]
        expected = [i for _, (i, _) in reference.pre_tokenize_str(text)]
        if actual != expected:
            raise ValueError(f"Boundary mismatch in case {count}")

    print(f"Matched {count} pre-tokenizer cases")


if __name__ == "__main__":
    main()
