"""Offline controls for depth calibration, streaming accounting and error reporting."""
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "run_decode_depth.py"
spec = importlib.util.spec_from_file_location("decode_depth", SCRIPT)
depth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(depth)


class Response:
    def __init__(self, events):
        self.lines = [f"data: {json.dumps(event)}\n".encode() for event in events]
        self.lines.append(b"data: [DONE]\n")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.lines)


class Tests(unittest.TestCase):
    def test_calibration_uses_actual_count_with_nonce(self):
        class Tokenizer:
            def count(self, text):
                # Simulate multi-token vocabulary, not one token per input word.
                return 2 * len(text.split()) + 1
        prompt, count = depth.calibrated_prompt(Tokenizer(), 8192, "first-request")
        self.assertEqual(count, Tokenizer().count(prompt))
        self.assertLessEqual(count, 8192)
        self.assertLess(8192 - count, 3)
        self.assertTrue(prompt.startswith("Depth benchmark request first-request"))

    def test_stream_ignores_empty_events_and_uses_server_usage(self):
        events = [
            {"choices": [{"text": ""}]},
            {"choices": [{"text": "First"}]},
            {"choices": [{"text": " second"}]},
            {"choices": [{"text": "", "finish_reason": "length"}]},
            {"choices": [], "usage": {"prompt_tokens": 8192, "completion_tokens": 5}},
        ]
        with patch.object(depth.urllib.request, "urlopen", return_value=Response(events)), \
                patch.object(depth.time, "perf_counter", side_effect=[10., 12., 13., 13.5]):
            row = depth.trial("http://test.invalid", "model", "input", 8191, 5, 1., True)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["prompt_tokens"], 8192)
        self.assertEqual(row["prompt_token_source"], "server_usage")
        self.assertEqual(row["completion_tokens"], 5)
        self.assertEqual(row["output_text"], "First second")
        self.assertEqual(row["ttft_s"], 2.)
        self.assertEqual(row["decode_tps"], 4.)
        self.assertAlmostEqual(row["legacy_decode_tps"], 5 / 1.5)
        self.assertEqual(len(row["response_events"]), len(events))
        self.assertEqual(row["content_event_timings"][0]["elapsed_s"], 2.)
        self.assertTrue(row["stream_complete"])

    def test_usage_is_required_instead_of_retokenizing_output(self):
        events = [{"choices": [{"text": "a"}]}, {"choices": [{"text": "b"}]}]
        with patch.object(depth.urllib.request, "urlopen", return_value=Response(events)), \
                patch.object(depth.time, "perf_counter", side_effect=[0., 1., 2., 3.]):
            row = depth.trial("http://test.invalid", "model", "input", 100, 5, 1., True)
        self.assertEqual(row["status"], "error")
        self.assertIsNone(row["completion_tokens"])
        self.assertIsNone(row["decode_tps"])
        self.assertEqual(row["output_text"], "ab")

    def test_short_output_and_stream_error_are_retained(self):
        events = [{"choices": [{"text": "a"}]}, {"choices": [{"text": "b"}]},
                  {"usage": {"completion_tokens": 2}}]
        with patch.object(depth.urllib.request, "urlopen", return_value=Response(events)), \
                patch.object(depth.time, "perf_counter", side_effect=[0., 1., 2., 3.]):
            row = depth.trial("http://test.invalid", "model", "input", 100, 5, 1., True)
        self.assertEqual(row["status"], "short_output")
        self.assertEqual(row["prompt_token_source"], "tokenizer")
        with patch.object(depth.urllib.request, "urlopen", return_value=Response([
                {"choices": [{"text": "partial"}]}, {"error": "Engine stopped"}])), \
                patch.object(depth.time, "perf_counter", side_effect=[0., 1., 2.]):
            row = depth.trial("http://test.invalid", "model", "input", 100, 5, 1., True)
        self.assertEqual(row["status"], "error")
        self.assertIn("Engine stopped", row["error"])
        self.assertEqual(row["output_text"], "partial")

    def test_abrupt_stream_with_usage_is_not_success(self):
        response = Response([{"choices": [{"text": "a"}]},
                             {"choices": [{"text": "b"}]},
                             {"usage": {"completion_tokens": 5}}])
        response.lines.pop()  # No DONE or finish reason: transport ended early.
        with patch.object(depth.urllib.request, "urlopen", return_value=response), \
                patch.object(depth.time, "perf_counter", side_effect=[0., 1., 2., 3.]):
            row = depth.trial("http://test.invalid", "model", "input", 100, 5, 1., True)
        self.assertEqual(row["status"], "error")
        self.assertFalse(row["stream_complete"])
        self.assertIn("without DONE", row["error"])

    def test_output_paths_preserve_dotted_run_names_and_full_identity(self):
        first = Path("runs/20261204T010203.123456Z_depth.v1")
        second = Path("runs/20261204T010203.123457Z_depth.v2")
        for extension in [".jsonl", ".metadata.json", ".summary.json", ".md"]:
            self.assertEqual(depth.output_path(first, extension).name, first.name + extension)
            self.assertNotEqual(depth.output_path(first, extension),
                                depth.output_path(second, extension))

    def test_warmup_and_skipped_rows_do_not_inflate_measured_success(self):
        rows = [{"target_prompt_tokens": 512, "phase": "warmup", "status": "ok",
                 "decode_tps": 999},
                {"target_prompt_tokens": 512, "phase": "measured", "status": "ok",
                 "decode_tps": 100},
                {"target_prompt_tokens": 512, "phase": "measured", "status": "skipped_after_error"}]
        result = depth.aggregates(rows)[0]
        self.assertEqual(result["planned_measured_trials"], 2)
        self.assertEqual(result["measured_trials"], 1)
        self.assertEqual(result["successful_trials"], 1)
        self.assertEqual(result["decode_tps"], 100)

    def test_main_records_unsupported_depth_without_requesting_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            argv = ["run_decode_depth.py", "--url", "http://test.invalid", "--model", "model",
                    "--max-model-len", "131072", "--depths", "131072", "--out-dir", str(out)]
            with patch.object(depth, "model_info", return_value={"id": "model"}), \
                    patch.object(depth, "trial") as trial, patch.object(sys, "argv", argv):
                self.assertEqual(depth.main(), 0)
            trial.assert_not_called()
            metadata = json.loads(next(out.glob("*.metadata.json")).read_text())
            rows = [json.loads(line) for line in next(out.glob("*.jsonl")).read_text().splitlines()]
            self.assertEqual(rows[0]["status"], "skipped_context_limit")
            self.assertEqual(metadata["engine_prefix_cache"], "unknown")
            self.assertEqual(metadata["successful_measured_trials"], 0)


if __name__ == "__main__":
    unittest.main()
