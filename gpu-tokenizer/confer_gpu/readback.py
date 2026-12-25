"""Gather only accepted samples, with a distinct marker for invalid IDs."""

import torch
import triton
import triton.language as tl

from .records import WORDS


@triton.jit
def _gather(
    ids,
    counts,
    table,
    out,
    rows,
    stride0,
    stride1,
    count_stride,
    S: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    req = i // S
    slot = i % S

    count = tl.load(counts + req * count_stride)
    valid = slot < count
    token = tl.load(ids + req * stride0 + slot * stride1, mask=valid, other=-1)

    col = tl.arange(0, BLOCK)
    inside = (token >= 0) & (token < rows)
    index = tl.where(inside, token, 0).to(tl.int64)
    data = tl.load(table + index * WORDS + col, mask=inside & (col < WORDS), other=-1)
    tl.store(out + i * WORDS + col, tl.where(valid, data, 0), mask=col < WORDS)


def gather(ids, counts, table):
    batch, width = ids.shape
    if not ids.is_cuda or counts.device != ids.device or table.device != ids.device:
        raise ValueError("Sample IDs, counts and decode table must share a CUDA device")

    if width == 0 or counts.shape != (batch,):
        raise ValueError("Invalid GPU sample dimensions")

    integers = (torch.int32, torch.int64)
    if ids.dtype not in integers or counts.dtype not in integers:
        raise ValueError("Expected integer sample IDs and counts")

    if table.dtype != torch.int32 or table.ndim != 2 or table.shape[1] != WORDS:
        raise ValueError("Invalid GPU decode table layout")

    if not table.is_contiguous():
        raise ValueError("GPU decode table must be contiguous")

    out = table.new_empty((batch, width, WORDS))

    if batch:
        _gather[(batch * width,)](
            ids,
            counts,
            table,
            out,
            table.shape[0],
            *ids.stride(),
            counts.stride(0),
            width,
            WORDS,
            BLOCK=triton.next_power_of_2(WORDS),
            num_warps=1,
        )

    return out
