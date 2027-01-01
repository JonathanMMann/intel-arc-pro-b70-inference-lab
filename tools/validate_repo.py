#!/usr/bin/env python3
"""Offline publication checks for canonical data, docs, source, and artifacts."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ERRORS: list[str] = []
REQUIRED_RECORD_KEYS = {
    "id", "result_class", "status", "comparison_eligible", "date", "system_id",
    "gpu", "model", "backend", "configuration", "workload", "metrics", "provenance",
}
CLASSES = {"owner_measurement", "external_community", "reference_control", "estimate"}
STATUSES = {"accepted", "experimental", "negative_result", "superseded", "blocked"}


def error(message: str) -> None:
    ERRORS.append(message)


def load_json(relative: str):
    try:
        return json.loads((ROOT / relative).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        error(f"invalid JSON {relative}: {exc}")
        return None


def validate_data() -> None:
    benchmarks = load_json("data/benchmarks.json")
    systems = load_json("data/systems.json")
    profiling = load_json("data/research/bonsai-profiling.json")
    models = load_json("data/models.json")
    load_json("data/schema/benchmark.schema.json")
    if not all(value is not None for value in (benchmarks, systems, profiling, models)):
        return
    if benchmarks.get("schema_version") != "1.0.0":
        error("data/benchmarks.json schema_version must be 1.0.0")
    system_ids = {item.get("id") for item in systems.get("systems", [])}
    seen: set[str] = set()
    for index, record in enumerate(benchmarks.get("records", [])):
        label = record.get("id", f"record[{index}]")
        missing = REQUIRED_RECORD_KEYS - record.keys()
        if missing:
            error(f"{label}: missing keys {sorted(missing)}")
            continue
        if label in seen:
            error(f"duplicate benchmark id: {label}")
        seen.add(label)
        if record["result_class"] not in CLASSES:
            error(f"{label}: invalid result_class")
        if record["status"] not in STATUSES:
            error(f"{label}: invalid status")
        if record["system_id"] not in system_ids:
            error(f"{label}: unknown system_id {record['system_id']}")
        if record["result_class"] == "reference_control" and record["comparison_eligible"]:
            error(f"{label}: reference control may not be comparison eligible")
        if record["gpu"]["name"].startswith("NVIDIA") and record["comparison_eligible"]:
            error(f"{label}: RTX/NVIDIA record lacks required comparison exclusion")
        if record["result_class"] == "estimate":
            for key, value in record["metrics"].items():
                if value is not None:
                    error(f"{label}: estimate populates measured metric {key}")
        evidence = record["provenance"].get("evidence", [])
        if not evidence:
            error(f"{label}: no provenance evidence")
        for source in evidence:
            if source.startswith(("http://", "https://")):
                continue
            path_text = source.split("#", 1)[0]
            candidate = ROOT / path_text
            if not candidate.exists():
                error(f"{label}: missing evidence path {path_text}")
    handles = profiling.get("recovery_handles", {})
    for short, full in handles.items():
        if not full.startswith(short) or not re.fullmatch(r"[0-9a-f]{40}", full):
            error(f"invalid Bonsai recovery handle {short} -> {full}")
    for model in models.get("models", []):
        for source in model.get("evidence", []):
            if source.startswith(("http://", "https://")):
                continue
            path_text = source.split("#", 1)[0].rstrip("/")
            if not (ROOT / path_text).exists():
                error(f"{model.get('id', 'model')}: missing catalog evidence {path_text}")


def validate_publication_claims() -> None:
    readme = (ROOT / "README.md").read_text()
    if readme.count("## My Favorite Configuration") != 1:
        error("README must contain exactly one My Favorite Configuration section")
    for prohibited in ("best prefill", "best long-context", "best limited-vram", "best quality"):
        if prohibited in readme.lower():
            error(f"README contains prohibited artificial favorite category: {prohibited}")
    required_readme = (
        "Intel Arc Pro B70 32 GB", "Qwen3.8-27B EXL3", "262,144", "FP8 KV",
        "MTP3", "Prefix caching is enabled", "0.93", "single-stream", "jonathanmann.tech",
        "configs/qwen38-exl3-xpu/README.md", "Historical GPTQ configuration",
        "My current daily driver", "My measurements",
    )
    for claim in required_readme:
        if claim not in readme:
            error(f"README missing required headline/configuration claim: {claim}")

    profiling = load_json("data/research/bonsai-profiling.json")
    if profiling is not None:
        profiles = {item.get("id"): item for item in profiling.get("real_runtime_profiles", [])}
        expected = {
            "b70-bonsai-prefill-2k-20260921": ("pq2_share_percent", 98.9, 0.05),
            "b70-bonsai-matched-decode-20260921": ("pq2_share_percent", 75.2, 0.05),
        }
        for profile_id, (field, value, tolerance) in expected.items():
            actual = profiles.get(profile_id, {}).get(field)
            if actual is None or abs(actual - value) > tolerance:
                error(f"Bonsai profile {profile_id} does not preserve approximately {value}")
        bandwidth = profiling.get("bandwidth", {})
        if bandwidth.get("measured_d2d_gb_s") != 562.36:
            error("Bonsai profiling record must preserve measured 562.36 GB/s D2D")
        if bandwidth.get("equivalent_packed_decode_payload_gb_s") != 146.0:
            error("Bonsai profiling record must preserve approximately 146 GB/s packed payload")

    ledger = (ROOT / "research/bonsai2-vllm-xpu/negative-results.md").read_text().lower()
    required_ledger_terms = (
        "q8", "esimd", "slm", "xmx", "dpas", "graph", "compile", "gdn",
        "tiling", "contiguous", "scale-once", "repack", "paired", "vector",
    )
    for term in required_ledger_terms:
        if term not in ledger:
            error(f"negative-results ledger missing required experiment family: {term}")

    web_app = (ROOT / "web/assets/app.js").read_text()
    if "../data/benchmarks.json" not in web_app:
        error("web report must read canonical data/benchmarks.json directly")
    if (ROOT / "web/data/report-data.json").exists() or (ROOT / "web/data/curated-b70-records.json").exists():
        error("stale hand-maintained web benchmark data is present")


def validate_jsonl() -> None:
    for path in ROOT.glob("artifacts/**/*.jsonl"):
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError as exc:
                error(f"invalid JSONL {path.relative_to(ROOT)}:{line_number}: {exc}")


def validate_artifact_hashes() -> None:
    sums = ROOT / "artifacts/SHA256SUMS"
    if not sums.is_file():
        error("missing artifacts/SHA256SUMS")
        return
    result = subprocess.run(
        ["sha256sum", "--check", str(sums)], cwd=ROOT, capture_output=True, text=True,
    )
    if result.returncode:
        error(f"artifact checksum failure: {result.stdout.strip() or result.stderr.strip()}")


def validate_source_and_shell() -> None:
    for path in ROOT.rglob("*.sh"):
        result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
        if result.returncode:
            error(f"shell syntax {path.relative_to(ROOT)}: {result.stderr.strip()}")
    for path in ROOT.rglob("*.py"):
        try:
            ast.parse(path.read_text(), filename=str(path))
        except (SyntaxError, UnicodeDecodeError) as exc:
            error(f"Python syntax {path.relative_to(ROOT)}: {exc}")
    node = shutil.which("node")
    if node:
        for path in ROOT.rglob("*.js"):
            result = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
            if result.returncode:
                error(f"JavaScript syntax {path.relative_to(ROOT)}: {result.stderr.strip()}")


def validate_generated() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/generate_tables.py"), "--check"],
        cwd=ROOT, capture_output=True, text=True,
    )
    if result.returncode:
        error(result.stdout.strip() or result.stderr.strip() or "generated-table check failed")


def validate_concurrency() -> None:
    from concurrency_results import aggregate_interference, canonical_records, load, runs
    data = load(ROOT / "data/benchmarks.json")
    for run_id, rows in runs(data).items():
        try:
            first = rows[0]
            relative = str(Path(first["provenance"]["evidence"][0]).parent)
            artifact = ROOT / relative
            for item in load(artifact / "export-manifest.json")["files"]:
                if hashlib.sha256((artifact / item["path"]).read_bytes()).hexdigest() != item["export_sha256"]:
                    error(f"{run_id}: export hash mismatch: {item['path']}")
            expected = canonical_records(artifact, relative, ROOT / "configs/qwen4-autoround-xenithium-b70",
                                         first["system_id"], run_id, first["series"]["label"])
            if sorted(rows, key=lambda r: r["id"]) != sorted(expected, key=lambda r: r["id"]):
                error(f"{run_id}: canonical series differs from raw timing evidence")
            if aggregate_interference(artifact / "interference") != load(artifact / "interference/aggregate.json"):
                error(f"{run_id}: stale grouped interference results")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            error(f"{run_id}: invalid concurrency evidence: {exc}")


def validate_links() -> None:
    pattern = re.compile(r"(?<!!)\[[^]]+\]\(([^)]+)\)")
    for path in ROOT.rglob("*.md"):
        text = path.read_text(errors="replace")
        for target in pattern.findall(text):
            target = target.strip().strip("<>").split("#", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            if any(char in target for char in ("*", "{")):
                continue
            candidate = (path.parent / target).resolve()
            try:
                candidate.relative_to(ROOT)
            except ValueError:
                error(f"link escapes repository: {path.relative_to(ROOT)} -> {target}")
                continue
            if not candidate.exists():
                error(f"broken link: {path.relative_to(ROOT)} -> {target}")


def validate_safety() -> None:
    from publication_privacy import publication_paths, scan
    credential = re.compile(
        r"gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
        r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"
    )
    private_path = re.compile(r"/(?:home|Users)/[^/\s]+/")
    private_narrative = re.compile(
        r"\b(?:collected|gathered) from (?:the )?(?:stopped |saved |local )+container\b|"
        r'"(?:inspection_method|inspected_at)"\s*:', re.IGNORECASE,
    )
    forbidden_suffixes = {".so", ".o", ".pyc", ".dll", ".bin", ".gguf", ".safetensors"}
    for path in publication_paths(ROOT):
        if not path.is_file() or ".git" in path.parts:
            continue
        relative = path.relative_to(ROOT)
        if path.suffix.lower() in forbidden_suffixes:
            error(f"generated/model binary: {relative}")
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            error(f"unreviewed binary file: {relative}")
            continue
        if credential.search(text):
            error(f"possible credential: {relative}")
        if private_path.search(text):
            error(f"private path: {relative}")
        if private_narrative.search(text):
            error(f"operational collection details: {relative}")
    for path, rule, line in scan(ROOT):
        error(f"publication privacy: {path}:{line}: {rule}")


def validate_provenance_hashes() -> None:
    manifest_path = ROOT / "docs/provenance-manifest.json"
    if not manifest_path.exists():
        error("missing docs/provenance-manifest.json")
        return
    manifest = load_json("docs/provenance-manifest.json")
    if manifest is None:
        return
    for item in manifest.get("excluded_from_public_tree", []):
        if "path" in item or not {"path_class", "reason"} <= item.keys():
            error("provenance exclusions must describe excluded classes, not included file hashes")
    for item in manifest.get("files", []):
        required = {"path", "sha256", "classification", "source_repository", "source_path", "source_commit", "license", "local_modifications"}
        missing = required - item.keys()
        if missing:
            error(f"provenance entry missing fields for {item.get('path', '<unknown>')}: {sorted(missing)}")
            continue
        path = ROOT / item["path"]
        if not path.is_file():
            error(f"provenance manifest missing file: {item['path']}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            error(f"provenance hash mismatch: {item['path']}")


def main() -> int:
    validate_data()
    validate_publication_claims()
    validate_jsonl()
    validate_artifact_hashes()
    validate_source_and_shell()
    validate_generated()
    validate_concurrency()
    validate_links()
    validate_safety()
    validate_provenance_hashes()
    if ERRORS:
        print("Validation failed:\n" + "\n".join(f"- {item}" for item in ERRORS))
        return 1
    print("Validation passed: canonical data, generated tables, links, syntax, provenance, and safety checks are clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
