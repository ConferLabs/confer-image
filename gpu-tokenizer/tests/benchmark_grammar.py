"""Time repeated string-content steps after grammar preparation."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import xgrammar as xgr
from metadata_parity import grammar_reference
from test_grammar import batch, grammar

PREFIX = b'{"k":"'


def time_steps(run, *, prepare=None, synchronize=None, count=100):
    samples = []

    for _ in range(8):
        if prepare:
            prepare()
        if synchronize:
            synchronize()

        start = perf_counter_ns()

        for _ in range(count):
            run()
        if synchronize:
            synchronize()

        samples.append((perf_counter_ns() - start) / (1000 * count))

    return median(samples[1:])


def benchmark_batch(info, tokens, ctx, ids, rows):
    token = ids[b"a"]
    gpu = grammar(info, tokens, rows, 4096)
    current = batch(range(rows))
    counts = torch.ones(rows, dtype=torch.int32, device="cuda")

    for byte in PREFIX:
        prefix = torch.full((rows, 1), ids[bytes([byte])], device="cuda")
        gpu.update(current, prefix, counts)

    step = torch.full((rows, 1), token, device="cuda")
    reference = [xgr.GrammarMatcher(ctx) for _ in range(rows)]
    output = xgr.allocate_token_bitmask(rows, info.vocab_size)

    def reset():
        for matcher in reference:
            matcher.reset()
            if not matcher.accept_string(PREFIX):
                raise RuntimeError("Invalid reference prefix")

    def host():
        for i, matcher in enumerate(reference):
            matcher.fill_next_token_bitmask(output, i)
            if not matcher.accept_token(token):
                raise RuntimeError("Invalid reference step")

    def resident():
        gpu.masks(current, rows)
        gpu.update(current, step, counts)

    cpu_time = time_steps(host, prepare=reset)
    gpu_time = time_steps(resident, synchronize=torch.cuda.synchronize)
    print(
        rows,
        round(gpu.mask_table.nbytes / 2**20, 2),
        round(cpu_time, 2),
        round(gpu_time, 2),
        flush=True,
    )


def benchmark(info, tokens):
    compiler = xgr.GrammarCompiler(info, max_threads=1)
    ctx = compiler.compile_json_schema('{"type":"object"}', any_whitespace=True)
    ids = {p: i for i, p in enumerate(info.decoded_vocab)}
    print("rows table_MiB serial_xgrammar_us gpu_us", flush=True)

    for rows in (1, 8, 64):
        benchmark_batch(info, tokens, ctx, ids, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    benchmark(*grammar_reference(args.directory))
