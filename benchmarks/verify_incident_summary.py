#!/usr/bin/env python3
"""Verify exported incident counts, cache accounting and matched weighted scores offline."""
import argparse
import hashlib
import json
from pathlib import Path

from incident_weighted import weighted_cohort


def model_map(document, name):
    rows = document["models"][name]["trials"]
    result = {row["trial_id"]: {**row["grades"], "elapsed_seconds": row["elapsed_seconds"]} for row in rows}
    assert len(result) == len(rows), "Duplicate trial ID"
    return result


def check_scores(actual, expected):
    assert set(actual) == set(expected)
    for name, row in actual.items():
        assert row["n"] == expected[name]["n"]
        for key in ["score", "quality_only_scaled_100"]:
            assert abs(row[key] - expected[name][key]) < 1e-10, (name, key)
        for key, value in row["components"].items():
            assert abs(value - expected[name]["components"][key]) < 1e-10, (name, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    document = json.loads(args.summary.read_text())
    assert document["verification"]["valid"]
    expected_hash = document["weighted"]["implementation_sha256"]
    assert hashlib.sha256(Path(__file__).with_name("incident_weighted.py").read_bytes()).hexdigest() == expected_hash
    maps = {name: model_map(document, name) for name in document["models"]}
    full = {name: maps[name] for name in ["xenithium", "qwen4_vllm_high"]}
    keys = sorted(full["xenithium"])
    assert len(keys) == 50 and set(keys) == set(full["qwen4_vllm_high"])
    check_scores(weighted_cohort(full, keys), document["weighted"]["full_high50"]["weighted"])
    partial_keys = sorted(maps["exl3_native_xhigh"])
    assert len(partial_keys) == 28 and set(partial_keys) <= set(keys)
    partial = {name: {key: rows[key] for key in partial_keys} for name, rows in maps.items()}
    check_scores(weighted_cohort(partial, partial_keys), document["weighted"]["matched_partial28"]["weighted"])

    selected = document["models"]["xenithium"]["trials"]
    turns = [turn for trial in selected for turn in trial["turn_usage"]]
    audit = document["selected_cache_accounting"]
    assert all(type(turn["cached_tokens"]) is int for turn in turns)
    assert len(turns) == audit["responses"] == 1309
    assert sum(turn["cached_tokens"] > 0 for turn in turns) == audit["responses_with_cache_hits"]
    assert sum(turn["cached_tokens"] for turn in turns) == audit["cached_tokens"] == audit["engine_prefix_hits_delta"]
    assert sum(turn["prompt_tokens"] for turn in turns) == audit["prompt_tokens"] == audit["engine_prefix_queries_delta"]
    for name, rows in full.items():
        rates = document["weighted"]["full_high50"]["rates"][name]
        assert sum(row["task_completed"] for row in rows.values()) == rates["strict"]
        assert sum(row["step_limit_reached"] for row in rows.values()) == rates["turn_limit"]
    print("Verified: High50 and matched28 scores, strict counts, per-turn cache totals and engine deltas.")


if __name__ == "__main__":
    main()
