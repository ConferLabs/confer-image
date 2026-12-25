"""Run on CUDA with the full patch stack and VLLM_CC_LAZY_READBACK=1."""

import sys
from types import SimpleNamespace

import torch
from confer_gpu.records import RECORD, WORDS
from confer_gpu.vocab import device_vocabulary, load_asset, vocabulary
from vllm.v1.worker.gpu.async_utils import AsyncOutput, async_copy_to_np
from vllm.v1.worker.gpu.sample.output import SamplerOutput


def expected_record(entries, token_id):
    entry = entries[token_id]

    return RECORD.pack(token_id, len(entry.payload), entry.special, entry.payload)


def check_output(output, expected, entries):
    result = output.get_output()
    if result.sampled_token_ids != expected:
        raise AssertionError("Sample IDs changed after buffer reuse")

    for data, tokens in zip(result.sampled_token_bytes, expected, strict=True):
        if data != b"".join(expected_record(entries, token) for token in tokens):
            raise AssertionError("Sample bytes disagree with token IDs")


def sample(ids, counts, table, copy_stream, expected):
    rows = [tokens + [-1] * (ids.size(1) - len(tokens)) for tokens in expected]
    ids.copy_(torch.tensor(rows))
    counts.copy_(torch.tensor([len(tokens) for tokens in expected]))
    output = AsyncOutput(
        model_runner_output=SimpleNamespace(prompt_logprobs_dict={}),
        sampler_output=SamplerOutput(ids, None, None, counts),
        num_sampled_tokens=counts,
        main_stream=torch.cuda.current_stream(),
        copy_stream=copy_stream,
        decode_table=table,
    )
    if output._lazy is None:
        raise AssertionError("Deferred readback was disabled")

    return output


def check_staging_reuse():
    records = torch.arange(32 * 4 * WORDS, dtype=torch.int32, device="cuda").view(32, 4, WORDS)
    expected = records.cpu()
    pointers = set()

    # Distinct batch sizes in the same capacity bucket must reuse storage.
    for batch in range(17, 33):
        result = async_copy_to_np(records[:batch])
        torch.cuda.current_stream().synchronize()
        torch.testing.assert_close(torch.from_numpy(result), expected[:batch])
        pointers.add(result.ctypes.data)

    if len(pointers) == 16:
        raise AssertionError("Pinned storage grew with every batch size")


@torch.inference_mode()
def main(directory):
    check_staging_reuse()
    entries = vocabulary(load_asset(directory))
    table, _ = device_vocabulary(entries, len(entries), "cuda")
    copy_stream = torch.cuda.Stream()
    ids = torch.empty((3, 3), dtype=torch.int32, device="cuda")
    counts = torch.empty(3, dtype=torch.int32, device="cuda")
    pending = []

    for expected in ([[64, 65], [], [66]], [[67, 68], [], [69]]):
        output = sample(ids, counts, table, copy_stream, expected)
        pending.append((output, expected))

    ids.zero_()
    counts.zero_()

    for output, expected in pending:
        check_output(output, expected, entries)

    print("Deferred readback passed after sampler buffer reuse")


if __name__ == "__main__":
    main(sys.argv[1])
