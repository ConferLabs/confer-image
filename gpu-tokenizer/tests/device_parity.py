"""Compare GPU token IDs with the reference tokenizer."""

import argparse
import random
import statistics
import string
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from confer_gpu.encoder import DeviceEncoder
from confer_gpu.vocab import load_asset
from reference import reference_encoder


def corpus(config, rounds):
    yield ""
    yield "a\x00b\r\n"
    yield "cafe\u0301 안녕하세요 你好 👋🏾\u200d🚀\u2028"
    yield " \t'ſ 'll \r\n" * 257
    yield "ABC漢字DEF's They'll Mélanie.../\r\n/ 1234567"
    yield "\u0301AA"

    for size in (31, 32, 33, 63, 64, 65, 511, 512, 513, 4097):
        yield "a" * size
        yield " " * size
        yield ("abcde" * size)[:size]
    # Alternate 65-byte words and symbols to fill the overflow bucket.
    for repeats in (15, 60):
        yield ("𐐨" * 16 + "a" + "👋" * 16 + "!") * repeats

    if config["model"].get("ignore_merges") and not config.get("normalizer"):
        for length in (24_999, 25_000, 25_001):
            yield "é" * length + " " + "a" * 25_001

        yield " " * 25_001
        yield "1!" * 12499 + "ABCdef"
        yield "abc " * 99999 + "AbCdefgh"

    for token in config.get("added_tokens", []):
        yield "a" + token["content"] * 2 + "b"
        yield "e\u0301" + token["content"] + "\u0338"

    for length in (32, 64, 512, 2048, 8192, 32768, 131072, 524288, 1048576):
        for delta in (-1, 0, 1):
            n = length + delta
            if n <= 1048576:
                yield ("a1! " * (n // 4 + 1))[:n]

    yield from normalization_cases(rounds)


def normalization_cases(rounds):
    rng = random.Random(1234)
    chars = [
        chr(cp)
        for cp in range(0x110000)
        if unicodedata.combining(chr(cp)) or unicodedata.normalize("NFD", chr(cp)) != chr(cp)
    ]
    rng.shuffle(chars)

    for i in range(0, len(chars), 1024):
        text = "".join(chars[i : i + 1024])
        yield text
        yield unicodedata.normalize("NFD", text)

    alphabet = "a!\x00\u0301\u0327\u0345\u0300\u093f\u1100\u1161\u11a8👋\u09c7\u09be"

    for _ in range(rounds):
        yield "".join(rng.choices(alphabet, k=rng.randrange(1, 1024)))


def benchmark(cpu, gpu):
    sources = {
        "english": (
            "Review the following changes and give three concrete examples "
            "of how they affect the results. "
        ),
        "code": "def square(value: int) -> int:\n    return value ** 2\n\n",
        "mixed": "cafe\u0301 你好 👋🏾\r\n 01234 ",
    }
    rng = random.Random(42)
    print("profile scalars tokens cpu_p50_us cpu_p95_us gpu_p50_us gpu_p95_us")

    for profile, source in sources.items():
        for length in (128, 2048, 16384):
            text = (source * (1 + length // len(source)))[:length]
            ids = cpu(text)
            if ids != gpu(text):
                raise RuntimeError(f"Benchmark mismatch for {profile} at {length}")

            timings = measure(text, cpu, gpu, rng)
            print(profile, length, len(ids), *timings)


def measure(text, cpu, gpu, rng):
    warmup = 5
    samples = {cpu: [], gpu: []}

    for trial in range(warmup + 100):
        order = [cpu, gpu]
        rng.shuffle(order)

        for encode in order:
            start = time.perf_counter_ns()
            encode(text)
            elapsed = time.perf_counter_ns() - start
            if trial >= warmup:
                samples[encode].append(elapsed / 1000)

    for times in samples.values():
        yield round(statistics.median(times))
        yield round(sorted(times)[94])


def check_inputs(config, rounds, cpu, gpu):
    for count, text in enumerate(corpus(config, rounds), 1):
        if gpu(text) != cpu(text):
            raise RuntimeError(f"Token mismatch in case {count}")

    print(f"Matched {count} sequential requests")


def check_recovery(config, cpu, gpu):
    invalid = ["a" * 1048577]
    if config.get("normalizer") == {"type": "NFC"}:
        invalid.append("a" + "\u0301" * 256)

    for text in invalid:
        try:
            gpu(text)
        except ValueError:
            pass
        else:
            raise RuntimeError("Missing input bound")

        if gpu("ok") != cpu("ok"):
            raise RuntimeError("Encoder did not recover after rejected input")


def check_concurrency(cpu, gpu):
    requests = [f"{i} 👋\u0301 " * (i % 137 + 1) for i in range(512)]
    # Exercise every graph concurrently, including a retry after NFC expansion.
    rng = random.Random(17)
    lengths = (524289, 131073, 32769, 8193, 2049, 513, 512)
    words = ["".join(rng.choices(string.ascii_lowercase, k=n)) for n in lengths]
    requests = [*words, "\U0001d160" * 10_923, *requests]
    expected = [cpu(s) for s in requests]

    with ThreadPoolExecutor(max_workers=8) as workers:
        if list(workers.map(gpu, requests)) != expected:
            raise RuntimeError("Concurrent encoding mismatch")

    print(f"Matched {len(requests)} concurrent requests")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--benchmark", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    config = load_asset(args.directory)
    cpu = reference_encoder(args.directory, config)
    torch.cuda.init()
    free, _ = torch.cuda.mem_get_info(0)
    start = time.perf_counter()
    device = DeviceEncoder(config, 0)
    torch.cuda.synchronize(0)
    allocated = free - torch.cuda.mem_get_info(0)[0]
    print(
        "Startup seconds",
        round(time.perf_counter() - start, 3),
        "device memory delta MiB",
        round(allocated / (1 << 20), 2),
    )

    check_inputs(config, args.rounds, cpu, device.encode)
    check_recovery(config, cpu, device.encode)
    check_concurrency(cpu, device.encode)
    print(
        "Post-workload device memory delta MiB",
        round((free - torch.cuda.mem_get_info(0)[0]) / (1 << 20), 2),
    )
    if args.benchmark:
        benchmark(cpu, device.encode)


if __name__ == "__main__":
    main()
