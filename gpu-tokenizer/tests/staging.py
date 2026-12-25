"""Loopback client for vLLM integration tests."""

import argparse
import json
from pathlib import Path

import requests
from confer_gpu.vocab import load_asset
from reference import reference_encoder


def server_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("served_name")
    parser.add_argument("port", type=int)
    # Forced output cannot emit a reasoning-end marker.
    parser.add_argument(
        "--chat-template-kwargs", type=json.loads, default={"enable_thinking": False}
    )

    return parser


class StagingServer:
    def __init__(self, args):
        self.url = f"http://127.0.0.1:{args.port}"
        self.model = args.served_name
        if not isinstance(args.chat_template_kwargs, dict):
            raise ValueError("Expected a JSON object for chat template options")

        self.template_kwargs = args.chat_template_kwargs
        asset = load_asset(args.model_dir)
        self.reference = reference_encoder(args.model_dir, asset)
        self.forced_ids = self.reference("a")
        self.literals = [entry["content"] for entry in asset.get("added_tokens", [])]
        if len(self.forced_ids) != 1:
            raise ValueError("Expected a single ASCII token")

    def check_health(self):
        with requests.get(self.url + "/health", timeout=10) as response:
            response.raise_for_status()

    def post(self, path, **body):
        return requests.post(
            self.url + path,
            json={"model": self.model, **body},
            stream=body.get("stream", False),
            timeout=90,
        )

    def chat(self, **body):
        return self.post("/v1/chat/completions", chat_template_kwargs=self.template_kwargs, **body)

    def repeat(self, content, count, *, stream=False):
        """Force a known output so the test measures decoding independently of model quality."""
        return self.chat(
            messages=[{"role": "user", "content": content}],
            temperature=0,
            allowed_token_ids=self.forced_ids,
            max_tokens=count,
            stream=stream,
        )
