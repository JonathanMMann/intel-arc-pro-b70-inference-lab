"""Canonical concurrency records, phase aggregation and shared chart definitions."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median
import sys


def load(path):
    return json.loads(Path(path).read_text())


def native_rate(directory, result, phase="all_decoding", seconds=None, include_arrival=False):
    bounds = result["phases"][phase]
    start, end = bounds["start"], bounds["end"] if seconds is None else bounds["start"] + seconds
    slots = {s["slot"] for s in result["phases"]["before"]["streams"]}
    ticks = [json.loads(line) for line in (directory / "native-ticks.jsonl").read_text().splitlines()]
    candidates = []
    for tick in ticks:
        positions = {s["slot"]: s["tokens"] for s in tick["tick"]["slots"] if s["state"] == "decode"}
        if start <= tick["received"] <= end and slots.issubset(positions):
            if not include_arrival or len(positions) == result["incumbents"] + 1:
                candidates.append((tick, positions))
    if len(candidates) < 2:
        return None
    (first, a), (last, b) = candidates[0], candidates[-1]
    if include_arrival:
        if set(a) != set(b):
            return None
        slots = set(a)
    dt = (last["tick"]["t_ms"] - first["tick"]["t_ms"]) / 1000
    return sum(b[s] - a[s] for s in slots) / dt if dt > 0 else None


def nullable_median(values):
    values = [v for v in values if v is not None]
    return median(values) if values else None


def aggregate_interference(root):
    groups = {}
    for result in load(root / "summary.json"):
        if result["verified_cache_mode"] != result["arrival_cache_mode"]:
            raise ValueError("Unverified interference cache state")
        key = (result["incumbent_prompt_tokens"], result["incumbents"],
               result["arrival_prompt_tokens"], result["arrival_cache_mode"])
        groups.setdefault(key, []).append(result)
    rows = []
    for (depth, count, target, mode), group in sorted(groups.items()):
        if len({r["repeat"] for r in group}) != len(group):
            raise ValueError("Duplicate interference repeat")
        row = {"incumbent_prompt_tokens": depth, "incumbents": count,
               "arrival_prompt_tokens": target, "cache_mode": mode, "repeats": len(group),
               "median_arrival_ttft_s": median(r["arrival_ttft_s"] for r in group),
               "all_decoding_total_tps": nullable_median(native_rate(
                   root / f"scenario-{r['scenario']:02d}", r, include_arrival=True) for r in group),
               "first_four_seconds_incumbent_tps": nullable_median(native_rate(
                   root / f"scenario-{r['scenario']:02d}", r, phase="arrival_wait", seconds=4) for r in group)}
        for phase in ("before", "arrival_wait", "all_decoding", "recovery"):
            row[phase + "_incumbent_tps"] = nullable_median(r["phases"][phase]["aggregate_incumbent_tps"] for r in group)
            row[phase + "_max_pause_s"] = max(r["phases"][phase]["worst_incumbent_silence_s"] for r in group)
            if phase != "before":
                row[phase + "_fraction_of_before"] = nullable_median(r["phases"][phase]["fraction_of_before"] for r in group)
        rows.append(row)
    return rows


def canonical_records(artifact, relative, config, system_id, run_id, label):
    metadata = load(artifact / "sweep/metadata.json")
    sweep = load(artifact / "sweep/summary.json")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from run_concurrency_sweep import cache_class, summarize
    batches = [json.loads(line) for line in (artifact / "sweep/batches.jsonl").read_text().splitlines()]
    if summarize(batches) != sweep["cells"]:
        raise ValueError("Sweep summary differs from measured synchronized bursts")
    requests = [json.loads(line) for line in (artifact / "sweep/requests.jsonl").read_text().splitlines()]
    if len(requests) != 464 or any(r["status"] != "ok" or r["completion_tokens"] != 512 or
                                   cache_class(r) != r["cache_mode"] for r in requests):
        raise ValueError("Invalid completed sweep streams or cache classifications")
    if sum(r["phase"] == "measured" for r in requests) != 348:
        raise ValueError("Unexpected measured/warmup request split")
    profile = load(config / "profile.json")
    if metadata["state"] != "complete" or load(artifact / "interference/metadata.json")["state"] != "complete":
        raise ValueError("Cannot publish an incomplete run")
    deployment = metadata["deployment"]
    shared = {
        "result_class": "owner_measurement", "status": "accepted", "comparison_eligible": False,
        "date": metadata["created_utc"][:10], "system_id": system_id,
        "gpu": {"name": "Intel Arc Pro B70", "vram_bytes": deployment["devices"][0]["memory_bytes"],
                "pcie_generation": None, "pcie_width": None},
        "model": {"name": profile["model_repo"], "revision": profile["model_revision"],
                  "quantization": "AutoRound INT4 g128 routed experts; INT8 dense/PLE"},
        "backend": {"name": "Xenithium", "version": deployment["build"],
                    "commit": profile["engine_source_revision"], "runtime_or_container": profile["image"]},
        "configuration": {"context_tokens": 262144, "kv_format": "int8-v4", "batch_size": 4096,
                          "ubatch_size": None, "mtp": "DFlash2; lookup4; adaptive_depth0; 16 slots; file PLE; prefill share0.33; stall100ms",
                          "concurrency": None, "prefix_cache": True,
                          "raw_command": "See configs/qwen4-autoround-xenithium-b70/profile.json"},
    }
    records = []
    for cell in sweep["cells"]:
        if cell["verified_bursts"] != cell["measured_bursts"] or cell["stream_failures"] or cell["cache_unverified_bursts"]:
            raise ValueError("Cannot publish failed or unverified sweep cells")
        target, count, mode = cell["target_prompt_tokens"], cell["concurrency"], cell["cache_mode"]
        record = json.loads(json.dumps(shared))
        record.update(id=f"{run_id}-sweep-p{target}-c{count}-{mode}",
                      series={"kind": "concurrency_sweep", "run_id": run_id, "label": label,
                              "cache_mode": mode, "repeats": cell["measured_bursts"], "excluded_warmup_bursts": 1},
                      workload={"scenario": "Synchronized fresh/cached concurrency sweep; synthetic numbered cache notes; thinking off",
                                "prompt_tokens": target, "completion_tokens": 512, "warm_state": "warm"},
                      metrics={"prefill_tps": None, "decode_tps": cell["median_decode_tps"], "aggregate_decode_tps": None,
                               "ttft_seconds": cell["median_ttft_s"], "vram_bytes": None,
                               "aggregate_e2e_output_tps": cell["aggregate_e2e_output_tps"]},
                      provenance={"evidence": [relative + "/README.md", relative + "/sweep/summary.json",
                                               relative + "/sweep/batches.jsonl", relative + "/sweep/requests.jsonl",
                                               "configs/qwen4-autoround-xenithium-b70/profile.json"],
                                  "verification": "Completed fixed 512-token replies; native usage and fresh/cached classifications verified; one excluded warmup plus three measured bursts.",
                                  "notes": "Per-stream decode=(N-1)/(last-first content event). Combined end-to-end output=all output tokens/burst wall time, including prompt wait; it is not aggregate decode. Distinct saved leading markers across concurrency cohorts. Accepted timing evidence, not a task-quality grade or cross-GPU comparison."})
        record["configuration"]["concurrency"] = count
        records.append(record)
    for row in aggregate_interference(artifact / "interference"):
        target, count, mode, depth = row["arrival_prompt_tokens"], row["incumbents"], row["cache_mode"], row["incumbent_prompt_tokens"]
        record = json.loads(json.dumps(shared))
        record.update(id=f"{run_id}-arrival-d{depth}-c{count}-p{target}-{mode}",
                      series={"kind": "prefill_interference", "run_id": run_id, "label": label, "cache_mode": mode,
                              "repeats": row["repeats"], "incumbents": count, "incumbent_prompt_tokens": depth,
                              "pressure_case": depth != 32768},
                      workload={"scenario": "One prompt arrives while cached conversations decode; native per-slot progress; intentional cancellation after observation windows; thinking off",
                                "prompt_tokens": target, "completion_tokens": None, "warm_state": "warm"},
                      metrics={"prefill_tps": None, "decode_tps": None, "aggregate_decode_tps": row["all_decoding_total_tps"],
                               "ttft_seconds": row["median_arrival_ttft_s"], "vram_bytes": None,
                               "incumbent_before_tps": row["before_incumbent_tps"],
                               "incumbent_arrival_tps": row["arrival_wait_incumbent_tps"],
                               "incumbent_arrival_fraction": row["arrival_wait_fraction_of_before"],
                               "incumbent_all_decoding_tps": row["all_decoding_incumbent_tps"],
                               "incumbent_recovery_tps": row["recovery_incumbent_tps"],
                               "incumbent_first_four_seconds_tps": row["first_four_seconds_incumbent_tps"],
                               "max_incumbent_pause_seconds": row["arrival_wait_max_pause_s"]},
                      provenance={"evidence": [relative + "/README.md", relative + "/interference/summary.json",
                                               relative + "/interference/results.jsonl", relative + "/interference/aggregate.json",
                                               "configs/qwen4-autoround-xenithium-b70/profile.json"],
                                  "verification": "Two independently observed repeats; fresh/cached counters verified; native 2048-token counter validation passed. Per-slot deltas use actual sampled tick bounds.",
                                  "notes": "TTFT includes preparation, queue and prefill. Phase rates are medians; longest pause is the maximum across streams/repeats. Incumbent arrival fraction is the median paired fraction of its own preceding baseline. Four-second before/all-decoding/recovery windows. Cached wait rates may be unavailable. Aggregate decode includes the newcomer after prefill. Synthetic bounded test; speculative acceptance changes during responses. Separate 192K pressure case is excluded from standard-depth chart lines."})
        record["configuration"]["concurrency"] = count + 1
        records.append(record)
    return records


def runs(data):
    result = {}
    for row in data["records"]:
        if "series" in row:
            result.setdefault(row["series"]["run_id"], []).append(row)
    return result


def chart_specs(rows):
    sweep = [r for r in rows if r["series"]["kind"] == "concurrency_sweep"]
    arrivals = [r for r in rows if r["series"]["kind"] == "prefill_interference" and not r["series"]["pressure_case"]]
    specs = []
    for slug, title, ylabel, metric, source, scale in [
        ("per-stream", "Per-agent decode speed", "Tokens / second / stream", "decode_tps", sweep, 1),
        ("combined", "Combined output, including prompt wait", "Output tokens / second", "aggregate_e2e_output_tps", sweep, 1),
        ("arrival-throughput", "Existing streams during a new prompt", "Throughput / own preceding baseline (%)", "incumbent_arrival_fraction", arrivals, 100),
        ("arrival-pauses", "Longest existing-stream pause during arrival", "Worst visible gap (milliseconds)", "max_incumbent_pause_seconds", arrivals, 1000),
        ("arrival-wait", "New request: time to first output", "Seconds", "ttft_seconds", arrivals, 1),
    ]:
        series = {}
        for row in source:
            mode, target = row["series"]["cache_mode"], row["workload"]["prompt_tokens"]
            if slug == "per-stream" and mode != "cached":
                continue
            name = f"{target:,} tokens · {mode}"
            value = row["metrics"].get(metric)
            if value is not None:
                x = row["configuration"]["concurrency"] if source is sweep else row["series"]["incumbents"]
                series.setdefault(name, []).append([x, value * scale, row["id"]])
        specs.append({"slug": slug, "title": title, "ylabel": ylabel,
                      "xlabel": "Concurrent clients" if source is sweep else "Existing streams before newcomer",
                      "series": {name: sorted(points) for name, points in sorted(series.items())}})
    return specs
