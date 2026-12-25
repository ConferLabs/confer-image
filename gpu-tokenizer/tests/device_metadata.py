"""Compare tokenizer metadata with GPU sample records."""

import sys

import torch
from confer_gpu.metadata import MetadataTokenizer, require_metadata
from confer_gpu.readback import gather
from confer_gpu.records import RECORD
from confer_gpu.vocab import device_vocabulary, load_asset, vocabulary


def check(directory):
    tokenizer = MetadataTokenizer.from_pretrained(directory, local_files_only=True)
    require_metadata(tokenizer)
    config = load_asset(directory)
    vocab = dict(config["model"]["vocab"])
    vocab.update((entry["content"], entry["id"]) for entry in config.get("added_tokens", []))
    if tokenizer.get_vocab() != vocab:
        raise RuntimeError("Metadata vocabulary mismatch")

    entries = vocabulary(config)
    table, _ = device_vocabulary(entries, len(entries), "cuda")
    longest = max(range(len(entries)), key=lambda i: len(entries[i].payload))
    probes = [0, len(entries) - 1, longest]
    ids = torch.tensor([[*probes, len(entries), -1]], device="cuda")
    counts = torch.tensor([len(probes) + 1], device="cuda")
    data = gather(ids, counts, table).cpu().numpy().tobytes()

    expected = bytearray()

    for index in probes:
        payload, special = entries[index]
        expected.extend(RECORD.pack(index, len(payload), special, payload))

    expected.extend(b"\xff" * RECORD.size)  # Accepted invalid ID.
    expected.extend(bytes(RECORD.size))  # Unused speculative slot.
    if data != expected:
        raise RuntimeError("Sample record mismatch")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Provide one or more tokenizer directories")

    for directory in sys.argv[1:]:
        check(directory)

    print("Metadata and sample records passed")
