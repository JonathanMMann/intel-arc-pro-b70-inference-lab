"""Offline concurrency measurement controls; never contacts a model endpoint."""
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("concurrency_sweep", ROOT / "run_concurrency_sweep.py")
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


def item():
    payload = {"model": "local", "messages": [{"role": "user", "content": "test"}], "max_tokens": 5}
    return {"request": payload, "request_sha256": sweep.sha(payload), "tokenizer_prompt_tokens": 100}


def response(events, done=True):
    lines = ["data: " + json.dumps(e) for e in events]
    if done:
        lines.append("data: [DONE]")
    return io.BytesIO(("\n".join(lines) + "\n").encode())


def row(start, end, first, last, tokens=100):
    return {"status": "ok", "started_monotonic_s": start, "ended_monotonic_s": end,
            "ttft_s": first, "last_content_s": last, "e2e_s": end-start,
            "decode_tps": (tokens-1)/(last-first), "completion_tokens": tokens,
            "cached_tokens": 90, "prompt_tokens": 100}


class Tests(unittest.TestCase):
    def test_batch_rate_uses_wall_time_including_staggered_prefill(self):
        rows = [row(10, 15, 1, 4), row(10.1, 17, 3, 6)]
        result = sweep.batch_summary(rows, 10)
        self.assertAlmostEqual(result["aggregate_e2e_output_tps"], 200/7)
        self.assertEqual(result["peak_overlapping_output_windows"], 2)
        self.assertAlmostEqual(result["submit_spread_s"], .1)
        self.assertEqual(result["p95_e2e_s"], 6.9)
        # Summing individual decode rates is not the combined E2E rate.
        self.assertNotEqual(result["aggregate_e2e_output_tps"], sum(r["decode_tps"] for r in rows))

    def test_failed_stream_suppresses_batch_throughput(self):
        rows = [row(10, 15, 1, 4), {**row(10, 17, 2, 6), "status": "error"}]
        result = sweep.batch_summary(rows, 10)
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["aggregate_e2e_output_tps"])

    def test_cache_state_requires_actual_reported_counts(self):
        for cached, expected in [(None, "unreported"), (0, "fresh"), (50, "partial"), (90, "cached")]:
            self.assertEqual(sweep.cache_class({"cached_tokens": cached, "prompt_tokens": 100}), expected)

    def test_contaminated_cold_and_warmups_do_not_enter_rates(self):
        base = {**sweep.batch_summary([row(0, 4, 1, 3)], 0), "target_prompt_tokens": 8192,
                "concurrency": 1, "phase": "measured", "cache_mode": "fresh"}
        good = {**base, "cache_classes": ["fresh"], "aggregate_e2e_output_tps": 25}
        warmup = {**good, "phase": "warmup", "aggregate_e2e_output_tps": 999}
        result = sweep.summarize([base, good, warmup])[0]
        self.assertEqual(result["verified_bursts"], 1)
        self.assertEqual(result["measured_bursts"], 2)
        self.assertEqual(result["cache_unverified_bursts"], 1)
        self.assertEqual(result["aggregate_e2e_output_tps"], 25)

    def test_reasoning_timing_usage_and_credential(self):
        events = [{"choices": [{"delta": {"role": "assistant"}}]},
                  {"choices": [{"delta": {"reasoning_content": "reason"}}]},
                  {"choices": [{"delta": {"content": "answer"}}]},
                  {"choices": [{"delta": {}, "finish_reason": "length"}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 5,
                             "prompt_tokens_details": {"cached_tokens": 96}}}]
        with patch.dict(os.environ, {"INFERENCE_BENCH_API_KEY": "offline-secret"}), \
                patch.object(sweep.urllib.request, "urlopen", return_value=response(events)) as opened, \
                patch.object(sweep.time, "perf_counter", side_effect=[10, 11, 12, 13, 14, 15]):
            result = sweep.stream("http://offline.invalid", item(), 1)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["ttft_s"], 2)
        self.assertEqual(result["decode_tps"], 4)
        self.assertEqual(result["cached_tokens"], 96)
        self.assertEqual(opened.call_args.args[0].get_header("Authorization"), "Bearer offline-secret")
        self.assertNotIn("offline-secret", json.dumps(result))

    def test_incomplete_short_and_missing_usage_are_failures(self):
        events = [{"choices": [{"delta": {"content": "a"}}]},
                  {"choices": [{"delta": {"content": "b"}, "finish_reason": "length"}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 5}}]
        for kind in ("abrupt", "short", "missing_usage", "count_mismatch"):
            changed = json.loads(json.dumps(events))
            if kind == "short":
                changed[-1]["usage"]["completion_tokens"] = 2
            if kind == "missing_usage":
                del changed[-1]["usage"]
            if kind == "count_mismatch":
                changed[-1]["usage"]["prompt_tokens"] = 99
            with self.subTest(kind=kind), patch.object(sweep.urllib.request, "urlopen", return_value=response(changed, done=kind!="abrupt")), \
                    patch.object(sweep.time, "perf_counter", side_effect=[0, 1, 2, 3]):
                result = sweep.stream("http://offline.invalid", item(), 1)
            self.assertEqual(result["status"], "error")
            self.assertIsNone(result["decode_tps"])

    def test_prepare_only_does_not_generate_and_replay_rejects_changed_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "prepare"
            with patch.object(sweep.depth, "model_info", return_value={"id": "local", "max_model_len": 131072}), \
                    patch.object(sweep, "hardware", return_value={}), patch.object(sweep, "prepare", return_value=item()), \
                    patch.object(sweep, "burst") as burst:
                result = sweep.main(["--url", "http://offline.invalid", "--out-dir", str(out),
                                     "--levels", "1,2", "--depths", "8192", "--repeats", "1", "--warmup", "0", "--prepare-only"])
                self.assertEqual(result, 0)
                burst.assert_not_called()
                workload = json.loads((out/"workload.json").read_text())
                workload["cells"][0]["items"][0]["request"]["max_tokens"] = 10
                changed = Path(directory)/"changed.json"
                changed.write_text(json.dumps(workload))
                with self.assertRaisesRegex(ValueError, "digest"):
                    sweep.main(["--url", "http://offline.invalid", "--out-dir", str(Path(directory)/"replay"), "--workload", str(changed)])
                burst.assert_not_called()

    def test_same_prepared_workload_is_replayed_for_fresh_and_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            workload = Path(directory)/"input.json"
            workload.write_text(json.dumps({"cells": [{"concurrency": 1, "target_prompt_tokens": 8192,
                "phase": "measured", "repeat": 1, "items": [item()]}]}))
            a = {**sweep.batch_summary([row(0, 4, 1, 3, 5)], 0), "cache_classes": ["fresh"]}
            b = {**a, "cache_classes": ["cached"]}
            with patch.object(sweep.depth, "model_info", return_value={"id": "local", "max_model_len": 131072}), \
                    patch.object(sweep, "hardware", return_value={}), patch.object(sweep, "burst", side_effect=[(a, []), (b, [])]) as burst:
                self.assertEqual(sweep.main(["--url", "http://offline.invalid", "--out-dir", str(Path(directory)/"out"), "--workload", str(workload)]), 0)
            self.assertEqual(burst.call_args_list[0].args[1], burst.call_args_list[1].args[1])

    def test_native_chat_calibration_counts_actual_messages(self):
        def token_count(base, route, timeout, payload):
            self.assertEqual(route, "/tokenize")
            self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
            return {"count": len(payload["messages"][0]["content"]) // 4 + 7}
        with patch.object(sweep.depth, "get_json", side_effect=token_count):
            prepared = sweep.prepare("http://offline.invalid", "local", 8192, "fixed-case", 512,
                                     {"enable_thinking": False}, 1)
        self.assertEqual(prepared["tokenizer_prompt_tokens"], 8192)
        self.assertIn("fixed-case", prepared["request"]["messages"][0]["content"])
        self.assertEqual(prepared["request_sha256"], sweep.sha(prepared["request"]))

    def test_common_runner_dispatches_optional_stage_without_changing_v1_cells(self):
        import run_openai_suite as common
        with tempfile.TemporaryDirectory() as directory:
            suite = Path(directory)/"suite.json"
            cells = [{"id": "historical", "endpoint": "chat", "prompt_tokens": 512,
                      "output_tokens": 128, "concurrency": 1}]
            suite.write_text(json.dumps({"version": "unchanged-v1", "cells": cells}))
            args = ["run_openai_suite.py", "--url", "http://offline.invalid", "--model", "local",
                    "--suite", str(suite), "--out-dir", directory, "--repeats", "1",
                    "--concurrency-sweep", "--sweep-max-model-len", "262144", "--engine-prefix-cache", "enabled"]
            result = {"cell": "historical", "error": None, "ttft_s": 1, "decode_tokens_per_s": 10}
            with patch.object(sys, "argv", args), patch.object(common, "trial", return_value=result) as trial, \
                    patch.object(common, "hardware", return_value={}), \
                    patch.object(common.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
                self.assertEqual(common.main(), 0)
            self.assertEqual(trial.call_args.args[2], cells[0])
            command = run.call_args.args[0]
            self.assertIn(str(ROOT/"run_concurrency_sweep.py"), command)
            self.assertIn("--max-model-len", command)
            self.assertIn("262144", command)
            meta = json.loads(next(Path(directory).glob("*.metadata.json")).read_text())
            self.assertEqual(meta["suite_version"], "unchanged-v1")
            self.assertEqual(meta["concurrency_sweep"]["returncode"], 0)


if __name__ == "__main__":
    unittest.main()
