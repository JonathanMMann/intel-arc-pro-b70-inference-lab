#!/usr/bin/env python3
"""Measure client concurrency without starting or reconfiguring a server.

Save the generated workload and reuse --workload for comparisons. Fresh prompts
have distinct leading markers; cached bursts replay the identical request. A new
workload's UUID is saved once, never regenerated during replay. Run on a quiet
endpoint: this runner does not own, pause, or exclude other clients.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import statistics
import threading
import time
import urllib.request
import uuid

import run_decode_depth as depth
from run_openai_suite import hardware

DEFAULT_SUITE = Path(__file__).resolve().parent / "suites/openai-concurrency-sweep-v1.json"
TASK = ("\nUsing the reference notes, explain a thread-safe TTL/LRU cache design, "
        "including eviction, expiry, concurrent updates, invariants and detailed tests. "
        "Write a long technical answer with concrete examples.")


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def identity(info):
    # Some servers set created to the query's wall clock, not the build date.
    return {k: v for k, v in info.items() if k != "created"}


def integers(value):
    result = [int(x) for x in value.split(",")]
    if not result or any(x < 1 for x in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("expected distinct positive integers")
    return result


def prompt_for(marker, characters):
    # Numbered records avoid a tiny, repeating word loop dominating prompt lookup.
    records = []
    for i in range(characters // 110 + 2):
        records.append(f"Record {i}: cache key item_{i * 17 + 3}; ttl {i % 97 + 1} seconds; "
                       f"capacity {i % 251 + 16}; verify expiry before eviction and serialize shared state.\n")
    return f"Independent concurrency case {marker}.\nReference notes:\n" + "".join(records)[:characters] + TASK


def prepare(base, model, target, marker, gen, chat_kwargs, timeout):
    def messages(n):
        return [{"role": "user", "content": prompt_for(marker, n)}]

    def count(n):
        return depth.counted_tokens(depth.get_json(base, "/tokenize", timeout, {
            "model": model, "messages": messages(n), "chat_template_kwargs": chat_kwargs,
            "add_generation_prompt": True}))

    lo, hi, best = 0, target * 8, None
    if count(0) > target:
        raise ValueError("Prompt target is smaller than the instructions")
    while count(hi) < target:
        hi *= 2
        if hi > target * 64:
            raise ValueError("Could not bracket native chat token count")
    while lo <= hi:
        middle = (lo + hi) // 2
        size = count(middle)
        if size <= target:
            best = (middle, size)
            lo = middle + 1
        else:
            hi = middle - 1
    if best is None or target - best[1] > max(8, int(target * .005)):
        raise ValueError("Native chat calibration missed the target")
    payload = {"model": model, "messages": messages(best[0]), "max_tokens": gen,
               "temperature": 0, "ignore_eos": True, "stream": True,
               "stream_options": {"include_usage": True}, "chat_template_kwargs": chat_kwargs}
    return {"request": payload, "tokenizer_prompt_tokens": best[1], "request_sha256": sha(payload)}


def stream(base, item, timeout, on_event=None, stop_event=None):
    payload = item["request"]
    row = {"request": payload, "request_sha256": sha(payload),
           "tokenizer_prompt_tokens": item["tokenizer_prompt_tokens"], "events": []}
    start = time.perf_counter()
    first = last = None
    usage, parts, finish, done, failure = {}, [], None, False, None
    cancelled = False
    try:
        req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                     headers=depth.request_headers("text/event-stream"))
        with urllib.request.urlopen(req, timeout=timeout) as response:
            for raw in response:
                if stop_event is not None and stop_event.is_set():
                    cancelled = True
                    break
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                value = line[5:].strip()
                if value == "[DONE]":
                    done = True
                    break
                event = json.loads(value)
                elapsed = time.perf_counter() - start
                row["events"].append({"elapsed_s": elapsed, "event": event})
                if on_event is not None:
                    on_event(start + elapsed, event)
                if event.get("error"):
                    raise ValueError(str(event["error"]))
                usage.update(event.get("usage") or {})
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    text = "".join(delta.get(k) or "" for k in ("reasoning_content", "reasoning", "content"))
                    if text:
                        first = elapsed if first is None else first
                        last = elapsed
                        parts.append(text)
                    finish = choice.get("finish_reason") or finish
        if cancelled:
            pass  # The interference runner deliberately disconnects after its observation windows.
        elif not done or finish is None:
            raise ValueError("Incomplete SSE stream")
        if not cancelled and (type(usage.get("completion_tokens")) is not int or usage["completion_tokens"] != payload["max_tokens"]):
            raise ValueError("Missing usage or fixed output length not produced")
        if not cancelled and usage.get("prompt_tokens") != item["tokenizer_prompt_tokens"]:
            raise ValueError("Native chat count differs from generation usage")
        if not cancelled and (first is None or last <= first):
            raise ValueError("Fewer than two timed generated-text events")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        failure = f"{type(exc).__name__}: {exc}"
    end = time.perf_counter()
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    row.update(status="error" if failure else "cancelled_by_design" if cancelled else "ok", error=failure, usage=usage,
               prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
               cached_tokens=cached if type(cached) is int else None,
               started_monotonic_s=start, ended_monotonic_s=end, e2e_s=end-start,
               ttft_s=first, last_content_s=last, finish_reason=finish, stream_done=done,
               output_text="".join(parts), decode_tps=None)
    if not failure and not cancelled:
        row["decode_tps"] = (usage["completion_tokens"] - 1) / (last - first)
    return row


def cache_class(row):
    cached, prompt = row.get("cached_tokens"), row.get("prompt_tokens")
    if type(cached) is not int or type(prompt) is not int or prompt <= 0:
        return "unreported"
    if cached == 0:
        return "fresh"
    return "cached" if cached / prompt >= .9 else "partial"


def percentile(values, quantile):
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * quantile) - 1)] if values else None


def batch_summary(rows, released):
    good = all(r["status"] == "ok" for r in rows)
    wall = max(r["ended_monotonic_s"] for r in rows) - released
    result = {"clients": len(rows), "successful_streams": sum(r["status"] == "ok" for r in rows),
              "status": "ok" if good else "error", "wall_s": wall,
              "submit_spread_s": max(r["started_monotonic_s"] for r in rows) - min(r["started_monotonic_s"] for r in rows),
              "cache_classes": [cache_class(r) for r in rows]}
    for key in ("ttft_s", "e2e_s", "decode_tps"):
        values = [r[key] for r in rows if r["status"] == "ok"]
        result["median_" + key] = statistics.median(values) if values else None
        if key != "decode_tps":
            result["p95_" + key] = percentile(values, .95)
    result["aggregate_e2e_output_tps"] = sum(r["completion_tokens"] for r in rows) / wall if good else None
    intervals = sorted([(r["started_monotonic_s"] + r["ttft_s"], 1)
                        for r in rows if r["status"] == "ok"] +
                       [(r["started_monotonic_s"] + r["last_content_s"], -1)
                        for r in rows if r["status"] == "ok"])
    active = peak = 0
    for _, change in intervals:
        active += change
        peak = max(peak, active)
    result["peak_overlapping_output_windows"] = peak
    return result


def burst(base, items, timeout):
    barrier = threading.Barrier(len(items) + 1, timeout=30)
    rows = []
    def worker(index, item):
        barrier.wait()
        return {**stream(base, item, timeout), "worker": index}
    with ThreadPoolExecutor(max_workers=len(items)) as pool:
        futures = [pool.submit(worker, i, item) for i, item in enumerate(items)]
        released = time.perf_counter()
        barrier.wait()
        for future in as_completed(futures):
            rows.append(future.result())
    rows.sort(key=lambda r: r["worker"])
    return batch_summary(rows, released), rows


def summarize(batches):
    groups = {}
    for row in batches:
        if row["phase"] != "measured":
            continue
        key = (row["target_prompt_tokens"], row["concurrency"], row["cache_mode"])
        groups.setdefault(key, []).append(row)
    result = []
    for (target, concurrency, mode), rows in groups.items():
        valid = [r for r in rows if r["status"] == "ok" and all(c == mode for c in r["cache_classes"])]
        item = {"target_prompt_tokens": target, "concurrency": concurrency, "cache_mode": mode,
                "measured_bursts": len(rows), "verified_bursts": len(valid),
                "stream_failures": sum(r["status"] != "ok" for r in rows),
                "cache_unverified_bursts": sum(r["status"] == "ok" and r not in valid for r in rows)}
        for key in ("wall_s", "median_ttft_s", "median_e2e_s", "median_decode_tps", "aggregate_e2e_output_tps", "peak_overlapping_output_windows"):
            item[key] = statistics.median(r[key] for r in valid) if valid else None
        result.append(item)
    return result


def report(out, meta, batches):
    summary = summarize(batches)
    save(out / "summary.json", {"metadata": meta, "cells": summary})
    lines = ["# Client concurrency sweep", "", f"Model: `{meta['model']}`; state: `{meta['state']}`.", "",
             "Fresh requires zero reported cached tokens; cached requires at least 90% prompt reuse. Missing cache counters are unverified. Only verified complete bursts enter rates; warmups are excluded.", "",
             "Combined output = all completion tokens / synchronized batch wall time, including prompt waiting. Per-stream decode = (completion tokens − 1) / first-to-last generated-text event span, including reasoning. Overlapping output windows do not prove active engine slot count.", "",
             "| Prompt target | Clients | Cache | Verified / measured bursts | Combined tok/s | Per-stream tok/s | Median TTFT s | Batch s |",
             "|---:|---:|---|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return "unverified" if value is None else f"{value:.2f}"
    for r in summary:
        lines.append(f"| {r['target_prompt_tokens']} | {r['concurrency']} | {r['cache_mode']} | {r['verified_bursts']}/{r['measured_bursts']} | "
                     + " | ".join(fmt(r[k]) for k in ("aggregate_e2e_output_tps", "median_decode_tps", "median_ttft_s", "wall_s")) + " |")
    lines += ["", "Reuse workload.json on a fresh deployment for matched configuration comparisons. If rerun on the same cache, fresh rows can become contaminated and are excluded. Different concurrency cells have distinct leading markers; this is a workload-family scaling test, not identical-token kernel timing. Other clients and speculative acceptance can change results. Skips and failure details are retained in metadata and batches.jsonl."]
    (out / "README.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True); p.add_argument("--model")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    p.add_argument("--levels", type=integers); p.add_argument("--depths", type=integers)
    p.add_argument("--gen", type=int); p.add_argument("--repeats", type=int); p.add_argument("--warmup", type=int)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--engine-prefix-cache", choices=["enabled", "disabled", "unknown"], default="unknown")
    p.add_argument("--workload", type=Path, help="Replay an exact saved workload on another deployment")
    p.add_argument("--prepare-only", action="store_true", help="Native tokenization only; no generation")
    p.add_argument("--chat-template-kwargs", default='{"enable_thinking":false}')
    p.add_argument("--backend", default="unknown"); p.add_argument("--runtime", default="unknown")
    p.add_argument("--command", default="unknown")
    args = p.parse_args(argv)
    suite = json.loads(args.suite.read_text())
    levels = args.levels or suite["concurrency"]
    targets = args.depths or suite["prompt_tokens"]
    gen = suite["output_tokens"] if args.gen is None else args.gen
    repeats = suite["repeats"] if args.repeats is None else args.repeats
    warmup = suite["warmup"] if args.warmup is None else args.warmup
    if gen < 2 or repeats < 1 or warmup < 0 or args.timeout <= 0:
        p.error("gen >= 2, repeats >= 1, warmup >= 0 and timeout > 0 required")
    kwargs = json.loads(args.chat_template_kwargs)
    if not isinstance(kwargs, dict):
        p.error("chat-template-kwargs must be an object")
    base = args.url.rstrip("/")
    info = depth.model_info(base, args.model, args.timeout)
    model = info["id"]
    ceiling = args.max_model_len or info.get("max_model_len") or info.get("max_context_length")
    if type(ceiling) is not int or ceiling < 1:
        p.error("supply --max-model-len when the server does not advertise its context ceiling")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    meta = {"schema": suite["version"], "created_utc": depth.now(), "model": model,
            "deployment": identity(info), "max_model_len": ceiling, "engine_prefix_cache": args.engine_prefix_cache,
            "backend": args.backend, "runtime": args.runtime, "server_command": args.command,
            "hardware": hardware(), "state": "preparing", "skips": []}
    save(args.out_dir / "metadata.json", meta)
    batches = []
    try:
        if args.workload:
            workload = json.loads(args.workload.read_text())
            for cell in workload["cells"]:
                for item in cell["items"]:
                    if item["request"].get("model") != model or sha(item["request"]) != item["request_sha256"]:
                        raise ValueError("Workload model mismatch or changed request digest")
        else:
            workload = {"schema": suite["version"], "corpus_id": uuid.uuid4().hex, "cells": []}
            # Calibrate every distinct marker through the native chat tokenizer.
            for target in targets:
                for concurrency in levels:
                    if target + gen + 32 > ceiling:
                        meta["skips"].append({"target_prompt_tokens": target, "concurrency": concurrency,
                                              "reason": "prompt plus output and margin exceed context ceiling"})
                        continue
                    for repeat in range(warmup + repeats):
                        cell = {"target_prompt_tokens": target, "concurrency": concurrency,
                                "phase": "warmup" if repeat < warmup else "measured", "repeat": repeat, "items": []}
                        for worker in range(concurrency):
                            marker = f"{workload['corpus_id']}-{target}-{concurrency}-{repeat}-{worker}"
                            cell["items"].append(prepare(base, model, target, marker, gen, kwargs, args.timeout))
                        workload["cells"].append(cell)
                        save(args.out_dir / "workload.json", workload)
        save(args.out_dir / "workload.json", workload)
        meta["workload_sha256"] = sha(workload)
        if not workload["cells"]:
            raise ValueError("No supported concurrency cells")
        for cell in workload["cells"]:
            if len(cell["items"]) != cell["concurrency"] or cell["concurrency"] < 1:
                raise ValueError("Invalid workload cohort size")
            for item in cell["items"]:
                if item["tokenizer_prompt_tokens"] + item["request"]["max_tokens"] + 32 > ceiling:
                    raise ValueError("Saved workload does not fit this deployment")
        meta["state"] = "prepared" if args.prepare_only else "running"
        save(args.out_dir / "metadata.json", meta)
        if args.prepare_only:
            return 0
        with (args.out_dir / "requests.jsonl").open("w", buffering=1) as requests, (args.out_dir / "batches.jsonl").open("w", buffering=1) as output:
            for cell in workload["cells"]:
                tags = {k: cell[k] for k in ("target_prompt_tokens", "concurrency", "phase", "repeat")}
                for mode in (["fresh"] if args.engine_prefix_cache == "disabled" else ["fresh", "cached"]):
                    if identity(depth.model_info(base, model, args.timeout)) != meta["deployment"]:
                        raise ValueError("Deployment identity changed")
                    result, rows = burst(base, cell["items"], args.timeout)
                    result.update(tags, cache_mode=mode)
                    for row in rows:
                        requests.write(json.dumps({**tags, "cache_mode": mode, **row}) + "\n")
                    batches.append(result)
                    output.write(json.dumps(result) + "\n")
                    report(args.out_dir, meta, batches)
                    print(json.dumps(result), flush=True)
                    if result["status"] != "ok":
                        raise ValueError("Incomplete burst; stopping further requests")
        meta["state"] = "complete"
        return 0 if all(r["verified_bursts"] == r["measured_bursts"] for r in summarize(batches)) else 2
    except Exception as exc:
        meta.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        meta["finished_utc"] = depth.now()
        save(args.out_dir / "metadata.json", meta)
        report(args.out_dir, meta, batches)


if __name__ == "__main__":
    raise SystemExit(main())
