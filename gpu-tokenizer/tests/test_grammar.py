"""Compare packed masks and token transitions with the pinned vLLM JSON grammar."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
import xgrammar as xgr

from confer_gpu.grammar import JsonGrammar
from confer_gpu.records import MAX_BYTES
from confer_gpu.vocab import Token, device_vocabulary
from metadata_parity import grammar_reference


def synthetic():
    vocab = [bytes([i]) for i in range(256)]
    vocab.extend([b'{"x":', b'":', b"[]}", b'},"y":', b'"}', b'"} ', b"]]", b"{}"])
    vocab.extend([b"[" * MAX_BYTES, b"]" * MAX_BYTES, b"<end>"])

    return xgr.TokenizerInfo(vocab, vocab_size=len(vocab) + 3, stop_token_ids=[len(vocab) - 1])


def segment(data, vocab):
    # Exercise merged tokens spanning multiple JSON boundaries.
    while data:
        length = min(len(data), MAX_BYTES)

        while data[:length] not in vocab:
            length -= 1
            if not length:
                raise ValueError("Missing byte token")

        yield vocab[data[:length]]
        data = data[length:]


def check_mask(actual, expected, size):
    # XGrammar may set unused bits beyond the last vocabulary ID.
    delta = (expected ^ actual).tolist()
    if size % 32:
        delta[-1] &= (1 << (size % 32)) - 1

    if any(delta):
        errors = [j for j in range(size) if delta[j // 32] >> (j % 32) & 1]
        raise AssertionError(f"{len(errors)} mask differences, first IDs {errors[:12]}")


def batch(slots, drafts=None):
    inputs = []
    offsets = [0]

    for row in range(len(slots)):
        inputs.append(0)
        if drafts:
            inputs.extend(drafts[row])

        offsets.append(len(inputs))

    return SimpleNamespace(
        num_reqs=len(slots),
        idx_mapping=torch.tensor(slots, dtype=torch.int64, device="cuda"),
        cu_num_logits=torch.tensor(offsets, dtype=torch.int32, device="cuda"),
        input_ids=torch.tensor(inputs, dtype=torch.int32, device="cuda"),
        logits_indices=torch.arange(len(inputs), device="cuda"),
    )


def request(info, markers=(), history=()):
    return SimpleNamespace(
        prompt_len=1,
        prefill_token_ids=[0, *history],
        sampling_params=SimpleNamespace(
            all_stop_token_ids=info.stop_token_ids,
            structured_outputs=SimpleNamespace(json_object=True),
            extra_args={"confer_gpu.json_start": list(markers)},
        ),
    )


def grammar(info, tokens, rows, steps):
    table, max_opens = device_vocabulary(tokens, info.vocab_size, "cuda")
    gpu = JsonGrammar(table, max_opens, rows, steps)

    for slot in range(rows):
        gpu.add(slot, request(info))

    return gpu


def check_special_tokens():
    tokens = [Token(b"{", False), Token(b"}", False), Token(b"{}", True), Token(b"<end>", True)]
    table, max_opens = device_vocabulary(tokens, len(tokens), "cuda")
    gpu = JsonGrammar(table, max_opens, 1, 3)
    gpu.add(0, request(SimpleNamespace(stop_token_ids=[3])))

    trial = batch([0], [[0, 1]])
    masks = gpu.masks(trial, 3)
    if masks[:, 0].tolist() != [1, 2, 8]:
        raise AssertionError("Expected visible braces followed by the stop token")


def check_padding(gpu):
    logits = torch.zeros((1, gpu.size + 1), device="cuda")
    gpu.apply(logits, batch([0]))
    if not logits[:, : gpu.size].eq(0).all() or not logits[:, gpu.size :].isneginf().all():
        raise AssertionError("Incorrect vocabulary padding for unconstrained text")


def visible_mask(info, tokens):
    # XGrammar can allow invisible special tokens inside strings. Only
    # explicit stops may be sampled without contributing visible bytes.
    words = [-1] * ((info.vocab_size + 31) // 32)
    stops = set(info.stop_token_ids)

    for index, token in enumerate(tokens):
        if token.special and index not in stops:
            words[index // 32] &= ~(1 << (index % 32))

    return torch.tensor(words).int()


def check_drafts(gpu, ctx, singles, info, visible):
    def ids(data):
        return [singles[c] for c in data]

    drafts = [ids(b'{"x'), [*ids(b"{}"), info.stop_token_ids[0]], ids(b'{]"'), ids(b"[]"), []]
    slots = [2, 0, 4, 1, 3]
    trial = batch(slots, drafts)
    before = gpu.rows.clone()
    masks = gpu.masks(trial, len(trial.logits_indices)).cpu()
    torch.testing.assert_close(gpu.rows, before)
    expected = xgr.allocate_token_bitmask(1, info.vocab_size)
    offset = 0

    for window in drafts:
        matcher = xgr.GrammarMatcher(ctx)

        for position, token in enumerate([*window, -1]):
            if matcher.is_terminated():
                break

            matcher.fill_next_token_bitmask(expected, 0)
            check_mask(masks[offset + position], expected[0] & visible, info.vocab_size)
            if token == -1 or not matcher.accept_token(token):
                break

        offset += len(window) + 1


def check_reasoning_boundary(gpu, singles, info):
    gpu.remove(1)
    gpu.remove(2)
    opening = singles[ord("{")]
    quote = singles[ord('"')]
    markers = [singles[ord("!")], singles[ord("?")]]
    gpu.add(1, request(info, markers))
    trial = batch([2, 1], [[], [markers[1], opening]])
    logits = torch.zeros((4, info.vocab_size), device="cuda")
    gpu.apply(logits, trial)
    size = len(info.decoded_vocab)
    if (
        not logits[:, size:].isneginf().all()
        or not logits[:2, :size].eq(0).all()
        or not logits[2, opening].isfinite()
        or logits[2, quote].isfinite()
    ):
        raise AssertionError("Incorrect reasoning boundary")

    boundary = gpu.masks(trial, 4)[3]
    samples = torch.tensor([[0, 0, 0], [markers[1], opening, quote]], device="cuda")
    gpu.update(trial, samples, torch.tensor([0, 2], device="cuda", dtype=torch.int32))
    gpu.add(2, request(info, markers, [markers[0], opening]))
    actual = gpu.masks(batch([1, 2]), 2)
    torch.testing.assert_close(actual[0], actual[1])
    torch.testing.assert_close(actual[0], boundary)

    for slot in (1, 2):
        gpu.remove(slot)
        gpu.add(slot, request(info))


def compare(info, tokens):
    visible = visible_mask(info, tokens)
    compiler = xgr.GrammarCompiler(info, max_threads=1)
    ctx = compiler.compile_json_schema('{"type":"object"}', any_whitespace=True)
    singles = {p[0]: i for i, p in enumerate(info.decoded_vocab) if len(p) == 1}
    inputs = [
        b'{"x":[true,false,null,0,-1.23e+45,6E-1,{"y":"hi"}]}',
        b'{ "a\\u1234": "abc\\n\\t\\/\\\\\\"\\uAabc", "b": [ ] }',
        '{"雪": "é🙂"}'.encode(),
        b'{"a":' + b"[" * 80 + b"0" + b"]" * 80 + b"}",
        b"{}",
        b'{"a": [1, {"b": [ ]}, []], "c": true}',
        b'{"a":-0.25E0, "b": -12e3, "c": 1.1e-2}',
        b'{"a":' + b"[" * 32 + b'{"b":1}' + b"]" * 32 + b"}",
    ]
    rows = [[singles[b] for b in data] for data in inputs]
    vocabulary = {token.payload: i for i, token in enumerate(tokens) if not token.special}
    rows.extend(list(segment(data, vocabulary)) for data in inputs)
    stop = info.stop_token_ids[0]
    if b"[" * MAX_BYTES in vocabulary:
        nested = b'{"x":' + b"[" * MAX_BYTES + b"0" + b"]" * MAX_BYTES + b"}"
        rows.append(list(segment(nested, vocabulary)))

    steps_per_row = max(map(len, rows)) + 1
    gpu = grammar(info, tokens, len(rows), steps_per_row)
    current = batch(range(len(rows)))
    gpu.warmup(torch.bfloat16, info.vocab_size)
    check_drafts(gpu, ctx, singles, info, visible)
    check_reasoning_boundary(gpu, singles, info)
    matchers = [xgr.GrammarMatcher(ctx) for row in rows]
    expected = xgr.allocate_token_bitmask(len(rows), info.vocab_size)
    steps = 0

    for step in range(steps_per_row):
        ids = []
        actual = gpu.masks(current, len(rows)).cpu()

        for i, (matcher, row) in enumerate(zip(matchers, rows, strict=True)):
            if step > len(row):
                ids.append(-1)
                continue

            matcher.fill_next_token_bitmask(expected, i)
            check_mask(actual[i], expected[i] & visible, info.vocab_size)
            token = row[step] if step < len(row) else stop
            if not matcher.accept_token(token):
                raise AssertionError("Reference rejected test input")

            ids.append(token)
            steps += 1

        samples = torch.tensor(ids, device="cuda").view(-1, 1)
        gpu.update(current, samples, (samples[:, 0] >= 0).int())

    for slot in range(len(rows)):
        gpu.remove(slot)

    check_padding(gpu)
    print(info.vocab_size, steps, "masks and transitions matched", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path, nargs="*")
    args = parser.parse_args()
    check_special_tokens()
    info = synthetic()
    compare(info, [Token(payload, False) for payload in info.decoded_vocab])

    for path in args.profiles:
        compare(*grammar_reference(path))
