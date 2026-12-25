"""Device-resident JSON masks and committed parser state for the V2 sampler."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from cuda.core import LaunchConfig, ObjectCode, launch

from ._native import json_layout
from .policy import json_start
from .records import MAX_BYTES, RECORD, WORDS
from .vocab import device_vocabulary, load_asset, vocabulary


@triton.jit
def _apply(logits, stride, masks, words, size, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    start = tl.program_id(1) * BLOCK

    columns = start // 32 + tl.arange(0, BLOCK // 32)
    bits = tl.load(masks + row * words + columns, mask=columns < words, other=0)
    blocked = ((bits[:, None] >> tl.arange(0, 32)[None, :]) & 1) == 0

    ids = start + tl.arange(0, BLOCK)
    tl.store(logits + row * stride + ids, -float("inf"), mask=(ids < size) & blocked.reshape(BLOCK))


@lru_cache(maxsize=128)
def _config(grid, block):
    return LaunchConfig(grid=grid, block=block)


def _launch(kernel, grid, block, *args):
    config = _config(grid, block)
    params = (arg.data_ptr() if isinstance(arg, torch.Tensor) else arg for arg in args)

    launch(torch.cuda.current_stream(), config, kernel, *params)


class JsonGrammar:
    """One row per persistent runner slot. Only verified samples mutate a row."""

    @classmethod
    def from_model(cls, model, device, slots, max_steps):
        tokens = vocabulary(load_asset(model.tokenizer))
        vocab, max_opens = device_vocabulary(tokens, model.get_vocab_size(), device)

        return cls(vocab, max_opens, slots, max_steps)

    def __init__(self, vocab, max_opens, slots, max_steps):
        if MAX_BYTES != json_layout.MAX_TOKEN_BYTES or RECORD.size != json_layout.RECORD_BYTES:
            raise RuntimeError("Incompatible GPU token record layout")

        if (
            not vocab.is_cuda
            or vocab.dtype != torch.int32
            or vocab.shape[1:] != (WORDS,)
            or not vocab.is_contiguous()
        ):
            raise ValueError("Invalid GPU vocabulary layout")

        self.vocab = vocab
        self.device = vocab.device
        self.size = len(vocab)
        self.words = triton.cdiv(self.size, 32)

        stack_words = triton.cdiv(max_steps * max_opens, 32)
        self.stride = json_layout.STATE_WORDS + 2 * self.words + stack_words
        if not stack_words or slots * self.stride >= 2**32:
            raise ValueError("Invalid GPU grammar capacity")

        self.module = ObjectCode.from_cubin(Path(__file__).with_name("json.cubin"))
        self.admit = self.module.get_kernel("admit")
        self.plan = self.module.get_kernel("plan")
        self.mask = self.module.get_kernel("masks")
        self.commit = self.module.get_kernel("commit")

        self.active = set()
        self.rows = vocab.new_zeros((slots, self.stride))
        self.layout = (vocab, self.size, self.rows, self.stride)

        contexts = json_layout.CONTEXTS
        self.mask_table = vocab.new_empty((contexts, self.words, 2))

        _launch(
            self.module.get_kernel("prepare"),
            (triton.cdiv(self.size, 128), contexts, 1),
            128,
            vocab,
            self.size,
            self.mask_table,
        )

    def warmup(self, dtype, vocab_size):
        """Compile the logit filter before the first constrained request."""
        logits = torch.empty((1, vocab_size), device=self.device, dtype=dtype)
        self._filter(logits, self.rows.new_zeros((1, self.words)))

    def remove(self, slot):
        if slot in self.active:
            self.rows[slot].zero_()
            self.active.remove(slot)

    def add(self, slot, request):
        from vllm.v1.worker.gpu.buffer_utils import async_copy_to_gpu

        markers = json_start(request.sampling_params)
        if markers is None:
            return

        stops = request.sampling_params.all_stop_token_ids
        if not stops or any(not 0 <= token < self.size for token in stops):
            raise ValueError("Invalid JSON stop tokens")

        if any(not 0 <= token < self.size for token in markers):
            raise ValueError("Invalid JSON reasoning marker")

        history = request.prefill_token_ids[request.prompt_len :]
        data = np.array([*markers, *stops, *history], dtype=np.int32)
        initial = async_copy_to_gpu(data, device=self.device)

        _launch(
            self.admit,
            1,
            128,
            self.vocab,
            self.size,
            self.rows[slot],
            self.stride,
            initial,
            len(markers),
            len(stops),
            len(history),
        )

        self.active.add(slot)

    def _draft_states(self, batch, count, mapping):
        snapshots = self.rows.new_empty((count, json_layout.SNAPSHOT_WORDS))
        scratch = self.rows.new_empty((count, json_layout.SCRATCH_WORDS))

        _launch(
            self.plan,
            batch.num_reqs,
            1,
            *self.layout,
            mapping,
            batch.cu_num_logits,
            batch.input_ids,
            batch.logits_indices.long(),
            scratch,
            snapshots,
        )

        return snapshots

    def masks(self, batch, count):
        mapping = batch.idx_mapping.long().contiguous()
        snapshots = self._draft_states(batch, count, mapping) if count > batch.num_reqs else 0
        masks = self.rows.new_empty((count, self.words))

        _launch(
            self.mask,
            (triton.cdiv(self.words, 128), count, 1),
            128,
            *self.layout,
            self.mask_table,
            mapping,
            snapshots,
            masks,
        )

        return masks

    def apply(self, logits, batch):
        if logits.shape[1] < self.size or logits.stride(1) != 1:
            raise ValueError("Invalid logits layout")

        # Padding is unsampleable even when the batch contains only plain text.
        logits[:, self.size :].fill_(-float("inf"))

        if self.active and batch.num_reqs:
            self._filter(logits, self.masks(batch, logits.shape[0]))

    def _filter(self, logits, masks):
        _apply[(logits.shape[0], triton.cdiv(self.size, 4096))](
            logits, logits.stride(0), masks, self.words, self.size, BLOCK=4096
        )

    def update(self, batch, samples, counts):
        if not self.active or not batch.num_reqs:
            return

        if (
            samples.ndim != 2
            or samples.shape[0] != batch.num_reqs
            or counts.shape != (batch.num_reqs,)
        ):
            raise ValueError("Invalid sampled JSON batch")

        _launch(
            self.commit,
            batch.num_reqs,
            1,
            *self.layout,
            batch.idx_mapping.long().contiguous(),
            samples.long().contiguous(),
            samples.shape[1],
            counts.int().contiguous(),
        )
