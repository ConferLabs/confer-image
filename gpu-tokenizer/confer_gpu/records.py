"""Binary contract between the sampler, scheduler and streaming decoder."""

import struct
from typing import NamedTuple

MAX_BYTES = 512
# int32 token ID, uint16 length, uint8 special flag, payload, word alignment.
RECORD = struct.Struct(f"<iHB{MAX_BYTES}sx")
WORDS = RECORD.size // 4


class Sample(NamedTuple):
    token_id: int
    payload: bytes
    special: bool = False


def packed_table(tokens):
    rows = bytearray(len(tokens) * RECORD.size)

    for index, (payload, special) in enumerate(tokens):
        if not 0 < len(payload) <= MAX_BYTES:
            raise ValueError("Token outside record capacity")

        RECORD.pack_into(rows, index * RECORD.size, index, len(payload), special, payload)

    return rows


def split_samples(rows, counts):
    """Expose the ID column to vLLM and keep only accepted records for decoding."""
    payloads = [sampled_bytes(row, count) for row, count in zip(rows, counts, strict=True)]

    return rows[..., 0], payloads


def sampled_bytes(row, count: int) -> bytes:
    """Validate the device count before slicing a fixed-width speculative row."""
    if not 0 <= count <= len(row):
        raise RuntimeError("Invalid GPU sample count")

    return row[:count].tobytes()


def accepted_prefix(data: bytes, count: int) -> bytes:
    """Stop handling can shorten a speculative step after the GPU has sampled it."""
    end = count * RECORD.size
    if not 0 <= end <= len(data) or len(data) % RECORD.size:
        raise RuntimeError("Invalid GPU sample length")

    return data[:end]


def unpack(ids, data) -> list[Sample]:
    """Validate the whole step before mutating a request's decoder history."""
    if data is None or len(data) != len(ids) * RECORD.size:
        raise RuntimeError("Missing GPU token bytes")

    records = []

    for expected, record in zip(ids, RECORD.iter_unpack(data), strict=True):
        actual, size, special, payload = record
        if actual < 0 or actual != expected or not 0 < size <= MAX_BYTES or special > 1:
            raise RuntimeError("Invalid GPU token record")

        records.append(Sample(expected, payload[:size], bool(special)))

    return records
