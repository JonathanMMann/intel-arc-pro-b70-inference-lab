"""Offline controls for chart populations and native phase aggregation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from concurrency_results import aggregate_interference, chart_specs, native_rate


class Tests(unittest.TestCase):
    def test_native_counts_use_actual_tick_bounds_and_preserve_incumbent_slots(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            result = {"incumbents": 1, "phases": {"before": {"streams": [{"slot": 4}]},
                      "all_decoding": {"start": 10, "end": 14}}}
            ticks = [{"received": t, "tick": {"t_ms": t * 1000, "slots": [
                {"slot": 4, "state": "decode", "tokens": n},
                {"slot": 8, "state": "decode", "tokens": n * 2}]}}
                for t, n in [(9.9, 0), (10.25, 100), (13.75, 450), (14.1, 9999)]]
            (root / "native-ticks.jsonl").write_text("\n".join(map(json.dumps, ticks)))
            self.assertEqual(native_rate(root, result), 100)
            self.assertEqual(native_rate(root, result, include_arrival=True), 300)
            result["phases"]["all_decoding"]["end"] = 10.3
            self.assertIsNone(native_rate(root, result))

    def test_phase_ratios_are_paired_and_pauses_are_maxima(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            for i, before, during, pause in [(0, 100, 50, .1), (1, 1000, 100, .2)]:
                phases = {name: {"start": 10, "end": 14, "aggregate_incumbent_tps": before if name == "before" else during,
                                "worst_incumbent_silence_s": pause, "fraction_of_before": during / before,
                                "streams": [{"slot": 4}]} for name in ("before", "arrival_wait", "all_decoding", "recovery")}
                rows.append({"incumbent_prompt_tokens": 32768, "incumbents": 1, "arrival_prompt_tokens": 32768,
                             "arrival_cache_mode": "fresh", "verified_cache_mode": "fresh", "repeat": i,
                             "scenario": i, "arrival_ttft_s": 2, "phases": phases})
                scenario = root / f"scenario-{i:02d}"; scenario.mkdir()
                (scenario / "native-ticks.jsonl").write_text("")
            (root / "summary.json").write_text(json.dumps(rows))
            result = aggregate_interference(root)[0]
            self.assertAlmostEqual(result["arrival_wait_fraction_of_before"], .3)
            self.assertEqual(result["arrival_wait_max_pause_s"], .2)
            self.assertIsNone(result["all_decoding_total_tps"])
            rows[-1]["verified_cache_mode"] = "unverified"
            (root / "summary.json").write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                aggregate_interference(root)

    def test_pressure_case_is_separate_and_combined_rate_is_not_decode_sum(self):
        def row(kind, pressure=False):
            return {"id": "sample", "configuration": {"concurrency": 4}, "workload": {"prompt_tokens": 32768},
                    "series": {"kind": kind, "cache_mode": "cached", "pressure_case": pressure, "incumbents": 3},
                    "metrics": {"decode_tps": 100, "aggregate_e2e_output_tps": 250,
                                "incumbent_arrival_fraction": .7, "max_incumbent_pause_seconds": .12, "ttft_seconds": 2}}
        specs = chart_specs([row("concurrency_sweep"), row("prefill_interference"), row("prefill_interference", True)])
        combined = next(s for s in specs if s["slug"] == "combined")
        self.assertEqual(next(iter(combined["series"].values()))[0][1], 250)
        pauses = next(s for s in specs if s["slug"] == "arrival-pauses")
        self.assertEqual(sum(map(len, pauses["series"].values())), 1)
        self.assertEqual(next(iter(pauses["series"].values()))[0][1], 120)


if __name__ == "__main__":
    unittest.main()
