import codecs

from vllm.v1.engine.detokenizer import BaseIncrementalDetokenizer

from .parser import SampleView
from .records import unpack


class GpuDetokenizer(BaseIncrementalDetokenizer):
    """Use vLLM's stop handling with bytes gathered in the sampler worker."""

    def __init__(self, request):
        super().__init__(request)

        self.skip_special = request.sampling_params.skip_special_tokens
        self.history = []
        self.pending = []
        self.step = iter(())
        self.utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")

    @property
    def gpu_history(self):
        return SampleView(self.history)

    def update_from_output(self, output, stop_terminated):
        ids = output.new_token_ids
        if not ids:
            return None

        records = unpack(ids, output.new_token_bytes)
        self.history.extend(records)
        self.step = iter(records)

        return super().update(ids, stop_terminated)

    def decode_next(self, next_token_id):
        sample = next(self.step)
        if sample.token_id != next_token_id:
            raise RuntimeError("Decoder consumed GPU records out of order")

        if sample.special and self.skip_special:
            return ""

        text = self.utf8.decode(sample.payload)
        if not text:
            return ""

        # HF DecodeStream withholds a step ending in U+FFFD, including
        # a literal replacement character or an incomplete UTF-8 sequence.
        self.pending.append(text)
        if self.utf8.getstate()[0] or text.endswith("�"):
            return ""

        result = "".join(self.pending)
        self.pending.clear()

        return result
