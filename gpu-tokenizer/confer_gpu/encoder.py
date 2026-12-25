import json

from ._native import MAX_SCALARS, Tokenizer


class DeviceEncoder:
    def __init__(self, asset, device):
        import torch

        tables = ()
        self.uses_nfc = (asset.get("normalizer") or {}).get("type") == "NFC"

        if self.uses_nfc:
            from . import nfc

            tables = nfc.tables()

        self.healthy = True
        self.device = device

        with torch.cuda.device(device):
            self.tokenizer = Tokenizer(json.dumps(asset, ensure_ascii=False), tables)

    def encode(self, text):
        import torch

        if not self.healthy:
            raise RuntimeError("GPU tokenizer requires restart")

        if len(text) > MAX_SCALARS:
            raise ValueError("GPU tokenizer input exceeds character limit")

        try:
            with torch.cuda.device(self.device):
                return self.tokenizer.encode_device(text)
        except RuntimeError:
            # A device failure requires a restart. Input errors raise ValueError.
            self.healthy = False
            raise
