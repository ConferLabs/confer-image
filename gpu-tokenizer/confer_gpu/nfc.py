"""Build the device's canonical decomposition and composition tables at startup."""

import unicodedata

import numpy as np
from tokenizers.normalizers import NFC, NFD

# Decomposition in nfc.h stores four scalars followed by two properties.
MAX_NFD = 4
COMBINING_CLASS = MAX_NFD
CAN_COMPOSE = MAX_NFD + 1


def _is_known_mark(char, nfd):
    # A mark unknown to Tokenizers acts as a starter, preventing the
    # surrounding marks (classes 240 and 1) from reordering.
    probe = "\u0345" + char + "\u0334"
    return nfd.normalize_str(probe) != probe


def _composition(char, decomposition, nfc):
    """Return a canonical pair only if the pinned tokenizer recomposes it."""
    if "\uac00" <= char <= "\ud7a3":
        # Hangul syllables compose algorithmically and have no mapping string.
        return unicodedata.normalize("NFC", decomposition[:-1]), decomposition[-1]

    mapping = unicodedata.decomposition(char)
    if not mapping or mapping.startswith("<"):
        return None

    parts = mapping.split()
    if len(parts) != 2:
        return None

    first, second = (chr(int(part, 16)) for part in parts)
    if nfc.normalize_str(first + second) == char:
        return first, second

    return None


def tables():
    if unicodedata.unidata_version != "15.0.0":
        raise RuntimeError("Use Python 3.12 with Unicode 15.0.0")

    table = np.zeros((0x110000, MAX_NFD + 2), dtype=np.uint32)
    table[:, 0] = np.arange(len(table), dtype=np.uint32)
    pairs = []
    nfd, nfc = NFD(), NFC()

    for codepoint in range(len(table)):
        char = chr(codepoint)
        if unicodedata.normalize("NFD", char) == char:
            combining = unicodedata.combining(char)
            if combining and _is_known_mark(char, nfd):
                table[codepoint, COMBINING_CLASS] = combining
            continue

        decomposition = nfd.normalize_str(char)
        if len(decomposition) > MAX_NFD:
            raise ValueError("NFD exceeds scratch space")

        table[codepoint, : len(decomposition)] = list(map(ord, decomposition))

        pair = _composition(char, decomposition, nfc)
        if pair is not None:
            first, second = map(ord, pair)
            pairs.append((first, second, codepoint))
            table[second, CAN_COMPOSE] = 1

    # The kernel binary-searches pairs in lexicographic order.
    return table, np.asarray(sorted(pairs), dtype=np.uint32)
