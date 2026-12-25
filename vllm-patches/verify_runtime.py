"""Exercise the installed plugin in the final guest without loading weights."""

import unicodedata
from importlib.metadata import entry_points

from confer_gpu import plugin
from confer_gpu._native import Tokenizer


def check_entry_point(group, expected):
    entries = entry_points(group=group, name="confer_gpu")
    if len(entries) != 1 or next(iter(entries)).load() is not expected:
        raise RuntimeError(f"Invalid confer_gpu registration in {group}")


def verify():
    check_entry_point("vllm.general_plugins", plugin.register)
    check_entry_point("vllm.endpoint_plugins", plugin.GpuPolicy)

    public_methods = {name for name in dir(Tokenizer) if not name.startswith("_")}
    if public_methods != {"encode_device"}:
        raise RuntimeError("Unexpected native tokenizer interface")

    if unicodedata.unidata_version != "15.0.0":
        raise RuntimeError("GPU normalization requires Unicode 15.0.0")


if __name__ == "__main__":
    verify()
