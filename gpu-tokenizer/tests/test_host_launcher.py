"""Exercise the actual launcher, capturing env's argv without starting vLLM."""

import subprocess
import unittest
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[2] / "mkosi.skeleton/usr/local/bin/confer-vllm"


class LauncherTests(unittest.TestCase):
    def launch(self, status=0, **options):
        # Shadow Bash's exec builtin so the real script builds the argument vector.
        capture = r'''exec() { printf '%s\0' "$@"; }
source "$1"'''
        env = {
            "VLLM_MODEL": "/model",
            "VLLM_PORT": "8000",
            "VLLM_SERVED_MODEL_NAME": "test",
            "VLLM_GPU_MEMORY": "0.5",
            "VLLM_TENSOR_PARALLEL_SIZE": "1",
            "VLLM_MAX_MODEL_LEN": "1024",
            "VLLM_MAX_NUM_SEQS": "1",
            "VLLM_MAX_NUM_BATCHED_TOKENS": "1024",
            "VLLM_TOOL_CALL_PARSER": "test_tools",
            "VLLM_REASONING_PARSER": "test_reasoning",
            "VLLM_TOKENIZER_MODE": "untrusted",
            "VLLM_USE_V2_MODEL_RUNNER": "0",
            **options,
        }
        result = subprocess.run(
            ["/bin/bash", "-p", "-c", capture, "launcher", LAUNCHER], env=env, capture_output=True
        )

        self.assertEqual(result.returncode, status, result.stderr)
        if status:
            self.assertEqual(result.stdout, b"")

            return None

        args = result.stdout.decode().rstrip("\0").split("\0")

        self.assertEqual(args[:2], ["env", "-i"])
        self.assertNotIn("VLLM_TOKENIZER_MODE=untrusted", args)

        return args

    def test_mandatory(self):
        args = self.launch()

        for value in ("0", "1", "false", "", "1 --host"):
            self.assertEqual(args, self.launch(VLLM_GPU_TOKENIZER=value))

        for plugins in ("", "other", "confer_gpu,other"):
            self.assertEqual(args, self.launch(VLLM_PLUGINS=plugins))

        self.assertEqual(
            [a for a in args if a.startswith("VLLM_PLUGINS=")], ["VLLM_PLUGINS=confer_gpu"]
        )
        self.assertEqual(args.count("--middleware"), 1)
        self.assertEqual(args[args.index("--middleware") + 1], "confer_gpu.plugin.RequireGpuPolicy")
        self.assertEqual(args.count("--tokenizer-mode"), 1)
        self.assertEqual(args[args.index("--tokenizer-mode") + 1], "confer_gpu")
        self.assertIn("VLLM_USE_V2_MODEL_RUNNER=1", args)
        self.assertNotIn("VLLM_USE_V2_MODEL_RUNNER=0", args)

    def test_tokenizer_uses_model_directory(self):
        model = "/test/local checkpoint"
        args = self.launch(VLLM_MODEL=model, VLLM_TOKENIZER="/test/other")

        for option in ("--model", "--tokenizer"):
            self.assertEqual(args.count(option), 1)
            self.assertEqual(args[args.index(option) + 1], model)

    def test_requires_v2_runner(self):
        for runner in ("v1", "", "unknown"):
            with self.subTest(runner=runner):
                self.launch(64, VLLM_MODEL_RUNNER=runner)


if __name__ == "__main__":
    unittest.main()
