#!/usr/bin/env python3
"""Review/export a complete default concurrency run, then register canonical rows.

No server requests are made. The input is a local measurement directory; its
absolute location is never written to the public export.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from concurrency_results import aggregate_interference, canonical_records, load

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=None if compact else 2, separators=(",", ":") if compact else None) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--system-id", required=True)
    p.add_argument("--artifact-dir", default="artifacts/b70-benchmarks/qwen4-autoround-concurrency-20270101")
    args = p.parse_args()
    source, destination = args.source.resolve(), ROOT / args.artifact_dir
    if destination.exists():
        raise ValueError("Export destination already exists; do not overwrite reviewed evidence")
    destination.resolve().relative_to(ROOT / "artifacts")
    sweep = load(source / "sweep/summary.json")
    expected = {(d, c, m) for d in (8192, 32768) for c in (1, 2, 3, 4, 5, 6, 8) for m in ("fresh", "cached")}
    if {(r["target_prompt_tokens"], r["concurrency"], r["cache_mode"]) for r in sweep["cells"]} != expected:
        raise ValueError("This publisher expects the complete default v1 matrix")
    rows = [json.loads(line) for line in (source / "sweep/requests.jsonl").read_text().splitlines()]
    if len(rows) != 464 or any(r["status"] != "ok" for r in rows):
        raise ValueError("Expected 464 completed sweep requests")
    interference = load(source / "interference/summary.json")
    if len(interference) != 26:
        raise ValueError("Expected 24 standard plus two pressure scenarios")
    manifest = {"source_run": source.name, "run_id": args.run_id,
                "policy": "Original numeric values and client/server timestamps retained. JSON compacted; duplicate request bodies replaced by SHA-256 references into saved workloads. Absolute output paths replaced with portable placeholders. Full PCI inventory and raw Docker environment/mount details omitted. No 50 ms tuning runs are included.",
                "files": []}
    payloads = {}
    def collect(value):
        if isinstance(value, dict):
            if "request" in value and "request_sha256" in value:
                payloads[value["request_sha256"]] = value["request"]
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)
    for rel in ("sweep/workload.json", "interference/workload.json"):
        collect(load(source / rel))
    extras = {}
    def clean(value):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if key == "request" and "request_sha256" in value:
                    sha = value["request_sha256"]
                    expected_sha = hashlib.sha256(json.dumps(item, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                    if sha != expected_sha:
                        raise ValueError("Request payload hash mismatch")
                    if sha not in payloads:
                        extras[sha] = item
                    continue
                if key == "lspci_nn":
                    continue
                result[key] = clean(item)
            return result
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str):
            return value.replace(str(source), "<run-dir>").replace(str(source.parents[2]), "<workspace>")
        return value
    paths = [source / rel for rel in ("sweep/metadata.json", "sweep/summary.json", "sweep/batches.jsonl", "sweep/requests.jsonl",
             "interference/metadata.json", "interference/summary.json", "interference/results.jsonl", "interference/native-validation.json",
             "interference/validation-native-ticks.jsonl", "measurement-complete.json", "restored.json", "qwen-started.json")]
    paths += [f for f in (source / "interference").glob("scenario-*/*")
              if f.name in ("native-ticks.jsonl", "metrics.jsonl", "stages.json", "summary.json", "arrival.json")
              or (f.name.startswith("incumbent-") and f.name.endswith(".json") and "warmup" not in f.name)]
    for path in sorted(paths):
        relative = path.relative_to(source)
        target = destination / relative
        if path.suffix == ".jsonl":
            target.parent.mkdir(parents=True, exist_ok=True)
            with path.open() as original, target.open("w") as output:
                for line in original:
                    output.write(json.dumps(clean(json.loads(line)), separators=(",", ":")) + "\n")
        else:
            write(target, clean(load(path)), compact=True)
        manifest["files"].append({"path": str(relative), "source_sha256": digest(path), "export_sha256": digest(target)})
    # Keep the exact replay corpora intact, including their own payload hashes.
    for relative in ("sweep/workload.json", "interference/workload.json"):
        write(destination / relative, load(source / relative), compact=True)
        manifest["files"].append({"path": relative, "source_sha256": digest(source / relative), "export_sha256": digest(destination / relative)})
    write(destination / "extra-requests.json", extras, compact=True)
    write(destination / "interference/aggregate.json", aggregate_interference(destination / "interference"))
    manifest["verification"] = {"sweep_requests": 464, "measured_requests": 348, "warmup_requests": 116,
                                "interference_scenarios": 26, "sweep_cells": 28, "interference_cells": 13,
                                "request_bodies_available_by_hash": True}
    write(destination / "export-manifest.json", manifest)
    config = ROOT / "configs/qwen4-autoround-xenithium-b70"
    records = canonical_records(destination, args.artifact_dir, config, args.system_id, args.run_id, args.label)
    dataset = load(ROOT / "data/benchmarks.json")
    if any(r.get("series", {}).get("run_id") == args.run_id for r in dataset["records"]):
        raise ValueError("Run already registered")
    dataset["records"].extend(records)
    write(ROOT / "data/benchmarks.json", dataset)
    subprocess.run([sys.executable, ROOT / "tools/generate_tables.py"], check=True)
    print(json.dumps({"records_added": len(records), "exported_files": len(manifest["files"]), "artifact_dir": args.artifact_dir}))


if __name__ == "__main__":
    main()
