"""Differential GPU sampler gather test, including stale and rejected MTP slots."""

import statistics
import sys
from time import perf_counter_ns

import torch
from confer_gpu.readback import gather
from confer_gpu.vocab import device_vocabulary, load_asset, vocabulary


def latency(fn):
    for _ in range(8):
        fn()

    samples = []

    for _ in range(100):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        samples.append((perf_counter_ns() - start) / 1000)

    return round(statistics.median(samples), 2)


def check_batch(table, batch, width):
    size = len(table)
    ids = torch.randint(size, (batch, width), device="cuda", dtype=torch.int32)
    counts = torch.randint(width + 1, (batch,), device="cuda", dtype=torch.int32)

    def baseline():
        indices = ids.flatten()

        return table.index_select(0, indices).view(batch, width, -1)

    def masked():
        return gather(ids, counts, table)

    expected = baseline()
    expected[torch.arange(width, device="cuda") >= counts[:, None]] = 0
    torch.testing.assert_close(masked(), expected)
    print(batch, width, latency(baseline), latency(masked))


def check_invalid_ids(table):
    size = len(table)
    ids = torch.tensor(
        [[-1, 0, size - 1, size, size + 2, 77, 33]], device="cuda", dtype=torch.int32
    )
    counts = torch.tensor([5], device="cuda", dtype=torch.int32)
    out = gather(ids, counts, table)
    expected = torch.zeros_like(out)
    expected[0, [0, 3, 4]] = -1
    expected[0, 1] = table[0]
    expected[0, 2] = table[-1]
    torch.testing.assert_close(out, expected)


def main(directory):
    torch.manual_seed(17)
    tokens = vocabulary(load_asset(directory))
    table, _ = device_vocabulary(tokens, len(tokens) + 1, "cuda")
    check_invalid_ids(table)
    print("batch width index_select_us gather_us")

    for batch in (1, 8, 64):
        for width in (1, 3, 5):
            check_batch(table, batch, width)


if __name__ == "__main__":
    main(sys.argv[1])
