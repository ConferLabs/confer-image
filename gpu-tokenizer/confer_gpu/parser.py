"""A parser reads only the samples delivered to its own completion choice."""

from collections.abc import Sequence
from contextlib import contextmanager

from .records import Sample


class SampleView:
    """Freeze the delivery position without copying an ever-growing history."""

    __slots__ = ("_end", "_records")

    def __init__(self, records: Sequence[Sample]):
        self._records = records
        self._end = len(records)

    def __len__(self):
        return self._end

    def pieces(self, ids: Sequence[int]) -> list[bytes]:
        # Parsers consume either the entire output or a suffix of the latest delta.
        start = self._end - len(ids)
        if start < 0:
            raise RuntimeError("Parser requested more tokens than were sampled")

        result = []

        for i, expected in enumerate(ids, start):
            sample = self._records[i]
            if sample.token_id != expected:
                raise RuntimeError("GPU parser token alignment failed")

            result.append(sample.payload)

        return result


class ParserSamples:
    """One instance per parser, shared by its reasoning and tool scanners."""

    def __init__(self):
        self._view = None

    @contextmanager
    def read(self, view: SampleView):
        if self._view is not None:
            raise RuntimeError("Parser already processing a completion")

        self._view = view
        try:
            yield
        finally:
            self._view = None

    def pieces(self, ids):
        if self._view is None:
            raise RuntimeError("No GPU samples for this parser")

        return self._view.pieces(ids)
