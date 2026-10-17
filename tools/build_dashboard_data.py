#!/usr/bin/env python3
"""Build the static dashboard dataset from retained raw artifacts.

Only rows with explicit source evidence belong here. This script is intentionally
conservative: source files remain authoritative and unsupported fields are null.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


CURATED = [
    {
        "id": "b70-qwen38-vllm-p512-g128",
        "platform": "Intel Arc Pro B70 32 GB", "family": "Qwen3.8-27B", "backend": "vLLM XPU",
        "scenario": "single request, no prefix cache", "prompt_tokens": 512, "completion_tokens": 128,
        "decode_tps": 84.56, "ttft_s": 0.352, "prefill_tps": None, "context": 131072,
        "quantization": "GPTQ Int4 symmetric G128", "speculation": "MTP4, BF16 draft layers",
        "evidence_status": "historical owner measurement", "comparison_eligible": True, "accepted": True,
        "source": "README.md#my-favorite-configuration",
        "note": "Headline p512/g128 single-stream cell. Prompt-specific evidence; not a multi-user guarantee.",
    },
    {
        "id": "b70-bonsai-native-cold-p512", "platform": "Intel Arc Pro B70 32 GB", "family": "Bonsai Qwen3.5",
        "backend": "out-of-tree vLLM XPU", "scenario": "cold prefill, deterministic one-token", "prompt_tokens": 512,
        "completion_tokens": 1, "decode_tps": None, "ttft_s": 15.328, "prefill_tps": 33.4, "context": None,
        "quantization": "PQ2_0 packed", "speculation": None, "evidence_status": "historical experimental",
        "comparison_eligible": False, "accepted": True, "source": "research/bonsai2-vllm-xpu/BENCHMARKS.md#phase-3-xe2-dpas-staged-record-prefill",
        "note": "Cold cache-salted native Bonsai integration result; experimental and not comparable to production GPTQ.",
    },
    {
        "id": "b70-bonsai-native-cold-p2048", "platform": "Intel Arc Pro B70 32 GB", "family": "Bonsai Qwen3.5",
        "backend": "out-of-tree vLLM XPU", "scenario": "cold prefill, deterministic one-token", "prompt_tokens": 2048,
        "completion_tokens": 1, "decode_tps": None, "ttft_s": 66.193, "prefill_tps": 30.9, "context": None,
        "quantization": "PQ2_0 packed", "speculation": None, "evidence_status": "historical experimental",
        "comparison_eligible": False, "accepted": True, "source": "research/bonsai2-vllm-xpu/BENCHMARKS.md#phase-3-xe2-dpas-staged-record-prefill",
        "note": "Cold cache-salted native Bonsai integration result; experimental and not comparable to production GPTQ.",
    },
    {
        "id": "b70-bonsai-native-cold-p8191", "platform": "Intel Arc Pro B70 32 GB", "family": "Bonsai Qwen3.5",
        "backend": "out-of-tree vLLM XPU", "scenario": "cold prefill, deterministic one-token", "prompt_tokens": 8191,
        "completion_tokens": 1, "decode_tps": None, "ttft_s": 267.436, "prefill_tps": 30.6, "context": None,
        "quantization": "PQ2_0 packed", "speculation": None, "evidence_status": "historical experimental",
        "comparison_eligible": False, "accepted": True, "source": "research/bonsai2-vllm-xpu/BENCHMARKS.md#phase-3-xe2-dpas-staged-record-prefill",
        "note": "Cold cache-salted native Bonsai integration result; experimental and not comparable to production GPTQ.",
    },
    {
        "id": "b70-bonsai-cyclic-gdn-rejected", "platform": "Intel Arc Pro B70 32 GB", "family": "Bonsai Qwen3.5",
        "backend": "out-of-tree vLLM XPU", "scenario": "cold prefill, rejected cyclic GDN adapter", "prompt_tokens": 512,
        "completion_tokens": 1, "decode_tps": None, "ttft_s": None, "prefill_tps": 21.55, "context": None,
        "quantization": "PQ2_0 packed", "speculation": None, "evidence_status": "negative result",
        "comparison_eligible": False, "accepted": False, "source": "research/bonsai2-vllm-xpu/BENCHMARKS.md#phase-4-gdn-adapter-investigation-2026-09-20-rejected",
        "note": "Mean of two 512-token cold trials (21.7 and 21.4 tok/s); correct but slower than accepted reference-GDN path.",
    },
]


def raw_records(root: Path) -> list[dict]:
    rows = []
    for path in sorted((root / "artifacts" / "rtx3080-benchmarks").glob("*.jsonl")):
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            value = json.loads(line)
            rows.append({
                "id": f"rtx3080-{path.stem}-{line_number}", "platform": "NVIDIA RTX 3080", "family": "Bonsai 2 27B",
                "backend": "server cache benchmark", "scenario": value.get("scenario"), "prompt_tokens": value.get("prompt_tokens"),
                "completion_tokens": value.get("completion_tokens"), "decode_tps": value.get("decode_tps"),
                "ttft_s": None, "prefill_tps": value.get("prompt_tps"), "context": None, "quantization": "unknown",
                "speculation": "MTP acceptance recorded when applicable", "cache_tokens": value.get("cache_n"),
                "new_prompt_tokens": value.get("prompt_n"), "mtp_draft_tokens": value.get("draft_n"),
                "mtp_accepted_tokens": value.get("draft_accepted"), "evidence_status": "raw reference control",
                "comparison_eligible": False, "accepted": None,
                "source": f"artifacts/rtx3080-benchmarks/{path.name}:{line_number}",
                "note": "Raw retained RTX control. PCIe capture is post-hoc/idle, so it is not eligible for cross-GPU conclusions.",
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("web/data/benchmark-records.json")); args = parser.parse_args()
    root, output = args.root.resolve(), args.output
    if not output.is_absolute(): output = root / output
    payload = {"schema_version": "dashboard-records-v1", "generated_from": ["README.md", "research/bonsai2-vllm-xpu/BENCHMARKS.md", "artifacts/rtx3080-benchmarks/*.jsonl"], "records": CURATED + raw_records(root)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(payload['records'])} records to {output}")


if __name__ == "__main__": main()
