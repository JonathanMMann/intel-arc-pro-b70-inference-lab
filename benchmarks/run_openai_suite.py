#!/usr/bin/env python3
"""Run a versioned OpenAI-compatible benchmark suite against an existing server.

This runner never launches, stops, or reconfigures the target server. It writes raw
JSONL, companion metadata JSON, and a generated Markdown report for every run.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def request_headers(accept: str = "application/json") -> dict[str, str]:
    """Keep the optional local-server credential out of run metadata."""
    headers = {"Accept": accept, "Content-Type": "application/json"}
    key = os.environ.get("INFERENCE_BENCH_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def model_for(base: str, supplied: str | None, timeout: float) -> str:
    if supplied:
        return supplied
    request = urllib.request.Request(base + "/v1/models", headers=request_headers())
    with urllib.request.urlopen(request, timeout=timeout) as response:
        models = json.loads(response.read().decode("utf-8")).get("data", [])
    if not models:
        raise RuntimeError("/v1/models returned no models; pass --model")
    return str(models[0]["id"])


def trial(base: str, model: str, cell: dict[str, Any], timeout: float, chat_template_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    endpoint = str(cell.get("endpoint", "completions"))
    prompt_size, output_size = int(cell["prompt_tokens"]), int(cell["output_tokens"])
    prompt = ("benchmark " * prompt_size).strip()
    if endpoint == "chat":
        path = "/v1/chat/completions"
        payload: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": output_size}
        if chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = chat_template_kwargs
    elif endpoint == "completions":
        path = "/v1/completions"
        payload = {"model": model, "prompt": prompt, "max_tokens": output_size}
    else:
        raise ValueError(f"unsupported endpoint: {endpoint}")
    payload.update({"temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "cache_prompt": False})
    started, first, chars, usage, error = time.perf_counter(), None, 0, None, None
    try:
        request = urllib.request.Request(base + path, data=json.dumps(payload).encode(), method="POST", headers=request_headers("text/event-stream"))
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: ") or line[6:] == "[DONE]":
                    continue
                try:
                    event = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
                usage = event.get("usage") or usage
                choices = event.get("choices") or []
                if choices:
                    value = (choices[0].get("delta") or {}).get("content") or choices[0].get("text") or ""
                    if value:
                        chars += len(value)
                        first = first or time.perf_counter()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    ended = time.perf_counter()
    tokens = (usage or {}).get("completion_tokens")
    return {"cell": cell["id"], "endpoint": endpoint, "requested_prompt_tokens": prompt_size, "requested_output_tokens": output_size,
            "cache_prompt": False, "started_at": now(), "elapsed_s": round(ended-started, 6),
            "ttft_s": None if first is None else round(first-started, 6), "completion_tokens": tokens,
            "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "usage": usage,
            "token_count_source": "server_usage" if tokens is not None else "unavailable", "output_chars": chars,
            "decode_tokens_per_s": None if not tokens or first is None else round(tokens / max(ended-first, .000001), 4), "error": error}


def hardware() -> dict[str, Any]:
    links = {}
    for path in Path("/sys/class/drm").glob("card*/device/current_link_*"):
        try: links[str(path)] = path.read_text().strip()
        except OSError: pass
    try: lspci = subprocess.run(["lspci", "-nn"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError): lspci = None
    return {"os": platform.platform(), "kernel": platform.release(), "python": sys.version.split()[0], "pci_link_sysfs": links, "lspci_nn": lspci}


def report(path: Path, meta: dict[str, Any], records: list[dict[str, Any]]) -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records: groups[row["cell"]].append(row)
    lines = ["# OpenAI-compatible benchmark run", "", f"- Run ID: `{meta['run_id']}`", f"- UTC: `{meta['started_at']}`", f"- Endpoint: `{meta['base_url']}`", f"- Model: `{meta['model']}`", "- Request cache flag: `cache_prompt:false`; engine prefix-cache state is unverified.", "", "| Cell | Trials | Successes | Median TTFT (s) | Median decode tok/s | Errors |", "|---|---:|---:|---:|---:|---:|"]
    for cell, rows in groups.items():
        good = [r for r in rows if not r["error"]]
        ttft = [r["ttft_s"] for r in good if r["ttft_s"] is not None]
        speed = [r["decode_tokens_per_s"] for r in good if r["decode_tokens_per_s"] is not None]
        lines.append(f"| {cell} | {len(rows)} | {len(good)} | {statistics.median(ttft) if ttft else 'n/a'} | {statistics.median(speed) if speed else 'n/a'} | {len(rows)-len(good)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--model", help="Server model ID; defaults to first /v1/models entry")
    parser.add_argument("--suite", type=Path, default=Path("benchmarks/suites/openai-local-standard-v1.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/runs")); parser.add_argument("--run-name", default="local")
    parser.add_argument("--repeats", type=int, default=3); parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--backend", default="unknown"); parser.add_argument("--runtime", default="unknown")
    parser.add_argument("--command", default="unknown", help="Review for secrets/private paths before publication")
    parser.add_argument("--chat-template-kwargs", help="Explicit JSON object for chat requests; omitted by default")
    parser.add_argument("--concurrency-sweep", action="store_true", help="Also run the versioned fresh/cached chat sweep after the historical cells")
    parser.add_argument("--sweep-workload", type=Path, help="Replay an exact saved concurrency workload")
    parser.add_argument("--sweep-max-model-len", type=int, help="Context ceiling when /v1/models does not advertise it")
    parser.add_argument("--engine-prefix-cache", choices=["enabled", "disabled", "unknown"], default="unknown", help="Operator declaration for the optional sweep")
    args = parser.parse_args()
    chat_kwargs = None
    if args.chat_template_kwargs is not None:
        try:
            chat_kwargs = json.loads(args.chat_template_kwargs)
        except json.JSONDecodeError as exc:
            parser.error(f"invalid chat-template-kwargs JSON: {exc}")
        if not isinstance(chat_kwargs, dict):
            parser.error("chat-template-kwargs must be a JSON object")
    if args.repeats < 1: parser.error("--repeats must be at least 1")
    base, suite = args.url.rstrip("/"), json.loads(args.suite.read_text())
    cells = suite.get("cells", [])
    if not cells or len({cell.get("id") for cell in cells}) != len(cells): raise ValueError("suite cells require unique id values")
    model = model_for(base, args.model, args.timeout)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"); run_id = f"{stamp}_{args.run_name}"
    args.out_dir.mkdir(parents=True, exist_ok=True); prefix = args.out_dir / run_id
    meta = {"schema_version": "openai-suite-run-v1", "run_id": run_id, "started_at": now(), "base_url": base, "model": model, "suite": str(args.suite), "suite_version": suite.get("version"), "backend": args.backend, "runtime": args.runtime, "server_command": args.command, "repeats": args.repeats, "cache_prompt": False, "hardware": hardware()}
    meta["chat_template_kwargs"] = chat_kwargs
    meta["state"] = "running"
    prefix.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    records = []
    with prefix.with_suffix(".jsonl").open("w", buffering=1) as output:
        for cell in cells:
            for repeat in range(args.repeats):
                with concurrent.futures.ThreadPoolExecutor(max_workers=int(cell.get("concurrency", 1))) as pool:
                    for worker, future in enumerate([pool.submit(trial, base, model, cell, args.timeout, chat_kwargs) for _ in range(int(cell.get("concurrency", 1)))], 1):
                        row = future.result(); row.update({"run_id": run_id, "repeat": repeat+1, "worker": worker}); records.append(row)
                        output.write(json.dumps(row, sort_keys=True) + "\n")
                report(prefix.with_suffix(".md"), meta, records)
    meta["finished_at"] = now()
    meta["state"] = "complete"
    prefix.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    report(prefix.with_suffix(".md"), meta, records); print(prefix.with_suffix(".jsonl"))
    if any(row["error"] for row in records):
        return 2
    if args.concurrency_sweep:
        sweep_out = prefix.parent / (prefix.name + "-concurrency")
        command = [sys.executable, str(Path(__file__).resolve().parent / "run_concurrency_sweep.py"),
                   "--url", base, "--model", model, "--out-dir", str(sweep_out),
                   "--timeout", str(args.timeout), "--engine-prefix-cache", args.engine_prefix_cache,
                   "--backend", args.backend, "--runtime", args.runtime, "--command", args.command]
        if args.sweep_workload:
            command += ["--workload", str(args.sweep_workload)]
        if args.sweep_max_model_len:
            command += ["--max-model-len", str(args.sweep_max_model_len)]
        if chat_kwargs is not None:
            command += ["--chat-template-kwargs", json.dumps(chat_kwargs)]
        sweep = {"out_dir": str(sweep_out), "state": "running"}
        meta["concurrency_sweep"] = sweep
        prefix.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        try:
            completed = subprocess.run(command, check=False)
            sweep.update(state="complete" if completed.returncode == 0 else "failed_or_unverified",
                         returncode=completed.returncode)
        except BaseException:
            sweep["state"] = "interrupted"
            raise
        finally:
            prefix.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        return completed.returncode
    return 0


if __name__ == "__main__": raise SystemExit(main())
