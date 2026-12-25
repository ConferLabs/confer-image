"""Test concurrent requests, stream cancellation and recovery on loopback."""

import math
import statistics
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from staging import StagingServer, server_arguments


def check_tokenization(server, text):
    expected = server.reference(text)
    start = perf_counter()

    with server.post("/tokenize", prompt=text) as response:
        response.raise_for_status()
        if response.json()["tokens"] != expected:
            raise RuntimeError("Tokenization mismatch")

    return (perf_counter() - start) * 1000


def check_decode(server, text):
    with server.repeat(text, 16) as response:
        response.raise_for_status()
        if response.json()["choices"][0]["message"]["content"] != "a" * 16:
            raise RuntimeError("Decode mismatch")


def cancel_stream(server, text):
    with server.repeat(text, 512, stream=True) as response:
        response.raise_for_status()
        if not next(response.iter_lines(), b"").startswith(b"data: "):
            raise RuntimeError("Stream failed before cancellation")


def run_load(server, count):
    literal = server.literals[-1] if server.literals else "test"

    def request(index):
        chunk = f"{literal} 👋🏾 a\u0301 \r\n" if index % 2 else "hello world "
        text = chunk * (index % 97 + 1)
        if index % 50 == 0:
            return cancel_stream(server, text)

        if index % 10 == 0:
            return check_decode(server, text)

        return check_tokenization(server, text)

    start = perf_counter()

    with ThreadPoolExecutor(max_workers=16) as workers:
        times = [t for t in workers.map(request, range(count)) if t is not None]

    print(count, "requests in", round(perf_counter() - start, 2), "seconds")
    print(
        "Tokenization p50/p95 ms",
        round(statistics.median(times), 2),
        round(sorted(times)[math.ceil(len(times) * 0.95) - 1], 2),
    )


def check_recovery(server):
    for path, body in (
        ("/tokenize", {"prompt": "x", "return_token_strs": True}),
        ("/detokenize", {"tokens": server.forced_ids}),
        ("/v1/completions", {"prompt": "a", "logprobs": 1}),
        ("/tokenize", {"prompt": "a" * 1_048_577}),
    ):
        with server.post(path, **body) as response:
            if response.status_code != 400:
                raise RuntimeError(f"Unexpected rejection status {response.status_code} on {path}")

    server.check_health()
    check_decode(server, "Repeat a.")


def main():
    parser = server_arguments()
    parser.add_argument("--requests", type=int, default=5000)
    args = parser.parse_args()
    if args.requests < 50 or args.requests % 50:
        parser.error("Use a positive multiple of 50 requests")

    server = StagingServer(args)
    run_load(server, args.requests)
    check_recovery(server)
    print("Recovery passed")


if __name__ == "__main__":
    main()
