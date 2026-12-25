import base64
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from confer_gpu.vocab import load_asset


class RankTableTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.table = self.directory / "tiktoken.model"

    def load(self, tokens, decoder):
        data = b"".join(
            base64.b64encode(token) + f" {rank}\n".encode() for rank, token in enumerate(tokens)
        )
        self.table.write_bytes(data)
        metadata = {"tokenizer_class": "TikTokenTokenizer", "added_tokens_decoder": decoder}
        (self.directory / "tokenizer_config.json").write_text(json.dumps(metadata))

        with patch("confer_gpu.ranks.RANK_DIGEST", hashlib.sha256(data).hexdigest()):
            return load_asset(self.directory)

    def test_unrecognized_rank_table(self):
        self.table.write_bytes(b"YQ== 0")

        with self.assertRaisesRegex(ValueError, "Unrecognized rank"):
            load_asset(self.directory)

    def test_duplicates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate ranked token"):
            self.load([b"a", b"a"], {})

    def test_all_lower_ranked_splits_share_a_result(self):
        asset = self.load([b"a", b"b", b"ab", b"ba", b"aba"], {})

        self.assertEqual(asset["model"]["type"], "RankedBPE")
        self.assertEqual(
            asset["model"]["merges"], [["a", "b"], ["b", "a"], ["a", "ba"], ["ab", "a"]]
        )

    def test_later_tokens_cannot_form_earlier_merges(self):
        asset = self.load([b"a", b"b", b"ab", b"aba", b"ba"], {})

        self.assertNotIn(["a", "ba"], asset["model"]["merges"])

    def test_reserved_ids_follow_the_byte_vocabulary(self):
        stop = {"content": "<stop>", "special": True}
        asset = self.load([b" ", b"a", b" a"], {"4": stop})

        self.assertEqual(asset["model"]["vocab"], {"Ġ": 0, "a": 1, "Ġa": 2})

        tokens = asset["added_tokens"]
        self.assertEqual([token["id"] for token in tokens], list(range(3, 259)))
        self.assertEqual(tokens[0]["content"], "<|reserved_token_3|>")
        self.assertFalse(tokens[0]["special"])
        self.assertEqual(tokens[1]["content"], "<stop>")
        self.assertTrue(tokens[1]["special"])

    def test_invalid_reserved_entries(self):
        stop = {"content": "<stop>", "special": True}

        for decoder in (
            {"0": stop},
            {"257": stop},
            {"1": None},
            {"1": {**stop, "id": 2}},
            {"1": stop, "2": stop},
        ):
            with self.subTest(decoder=decoder), self.assertRaises(ValueError):
                self.load([b"a"], decoder)
