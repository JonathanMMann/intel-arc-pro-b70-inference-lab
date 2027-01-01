#!/usr/bin/env python3
"""Serial 120K public-code background throughput control; no accuracy grading."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
import urllib.request
import uuid

import argparse

BASE = "http://127.0.0.1:8000"
MODEL = "qwen4-xenithium"
OUT = None
SOURCE = None
CACHE_STATE = "unknown"


def request_headers(accept="application/json"):
    headers = {"Content-Type": "application/json", "Accept": accept}
    key = os.environ.get("INFERENCE_BENCH_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    return headers


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def identity():
    request = urllib.request.Request(BASE + "/v1/models", headers=request_headers())
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)
    model = next((item for item in data.get("data", []) if item.get("id") == MODEL), None)
    if model is None:
        raise RuntimeError("requested model is not served")
    return {key: model.get(key) for key in ("id", "build", "max_model_len", "drafter", "oneapi")}


def check_deployment(expected):
    if identity() != expected:
        raise RuntimeError("served model identity changed during the run")


REVISION = "ef30542bbd7c4f1a3e9e35d90d9673c3b69f4c6d"
TASK = ("Write a complete, production-quality Python module ttl_cache.py that implements a thread-safe LRU cache with "
        "per-entry time-to-live expiry. Include: a TTLCache class (get, set, delete, clear, __len__, __contains__, "
        "stats), a cached(maxsize, ttl) decorator for functions, type hints and docstrings everywhere, and then a full "
        "pytest test file covering expiry, eviction order, thread safety and the decorator. Output only code.")


def post(path, payload):
    request = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(), headers=request_headers())
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.load(response)


def background():
    names = subprocess.check_output(["git", "-C", str(SOURCE), "ls-tree", "-r", "--name-only", REVISION, "src"], text=True).splitlines()
    chunks, records = [], []
    for name in sorted(n for n in names if n.endswith(".cpp")):
        content = subprocess.check_output(["git", "-C", str(SOURCE), "show", f"{REVISION}:{name}"], text=True)
        chunk = f"\n// File: {name}\n{content}\n"
        records.append({"relative_path": name, "sha256": hashlib.sha256(content.encode()).hexdigest(), "background_offset": sum(map(len, chunks)), "characters": len(chunk)})
        chunks.append(chunk)
    return "".join(chunks), records


def calibrate(code, nonce):
    attempts = []

    def messages(n):
        return [{"role": "user", "content": f"Run nonce: {nonce}\nReference source documents from Xenithium commit {REVISION}:\n" + code[:n] + "\nEnd of reference documents.\n\n" + TASK}]

    def count(n):
        payload = {"model": MODEL, "messages": messages(n), "chat_template_kwargs": {"enable_thinking": False}, "add_generation_prompt": True}
        result = post("/tokenize", payload)
        assert type(result.get("count")) is int and len(result.get("tokens", [])) == result["count"]
        attempts.append({"background_characters": n, "native_prompt_tokens": result["count"]})
        return result["count"]

    low, high, best_n, best_count = 0, min(len(code), 700000), None, None
    while count(high) < 120000:
        assert high < len(code), "Public source insufficient for native 120K calibration"
        high = min(len(code), high*2)
    while low <= high:
        middle = (low + high)//2
        tokens = count(middle)
        if tokens <= 120000:
            best_n, best_count = middle, tokens
            low = middle+1
        else:
            high = middle-1
    assert best_n is not None and 0 <= 120000-best_count <= 8
    return messages(best_n), best_count, best_n, attempts


def stream(payload, calibrated):
    record = {"request": payload, "started_at": datetime.now(timezone.utc).isoformat(), "native_prompt_tokens": calibrated,
              "response_lines": [], "response_events": [], "content_event_timings": []}
    request = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(payload).encode(), headers=request_headers("text/event-stream"))
    start, first, last = time.perf_counter(), None, None
    usage, finish, parts, done = {}, None, [], False
    try:
        with urllib.request.urlopen(request, timeout=1800) as response:
            for raw in response:
                elapsed = time.perf_counter()-start
                line = raw.decode("utf-8").strip()
                record["response_lines"].append({"elapsed_s": elapsed, "line": line})
                if not line.startswith("data:"):
                    continue
                value = line[5:].strip()
                if value == "[DONE]":
                    done = True
                    break
                event = json.loads(value)
                record["response_events"].append(event)
                assert not event.get("error"), event
                usage.update(event.get("usage") or {})
                for choice in event.get("choices", []):
                    text = (choice.get("delta") or {}).get("content") or ""
                    if text:
                        first = elapsed if first is None else first
                        last = elapsed
                        parts.append(text)
                        record["content_event_timings"].append(elapsed)
                    finish = choice.get("finish_reason") or finish
        elapsed = time.perf_counter()-start
        assert done and finish is not None, "Incomplete SSE stream"
        assert usage.get("completion_tokens") == 1024, "Fixed 1024-token output not produced"
        assert usage.get("prompt_tokens") == calibrated, "Native count versus actual chat usage differs"
        assert first is not None and last > first
        record.update(status="ok", error=None, usage=usage, finish_reason=finish, stream_done=done,
                      completion_tokens=usage["completion_tokens"], prompt_tokens=usage["prompt_tokens"],
                      cached_tokens=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                      output_text="".join(parts), ttft_s=first, e2e_s=elapsed,
                      decode_tps=1023/(last-first), legacy_decode_tps=1024/(elapsed-first),
                      publisher_decode_tps=1024/(last-first))
    except Exception as exc:
        record.update(status="error", error=repr(exc), usage=usage, stream_done=done, finish_reason=finish, output_text="".join(parts))
    return record


def main():
    global BASE, MODEL, OUT, SOURCE, CACHE_STATE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=BASE)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--source-dir", type=Path, required=True, help="Pinned Xenithium Git checkout")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--engine-prefix-cache", choices=["enabled", "disabled", "unknown"], default="unknown")
    args = parser.parse_args()
    BASE, MODEL, OUT, SOURCE = args.url.rstrip("/"), args.model, args.out_dir, args.source_dir
    CACHE_STATE = args.engine_prefix_cache
    OUT.mkdir(parents=True, exist_ok=False)
    deployment = identity()
    code, files = background()
    metadata = {"label": "practical-code-document-120k-v1", "target_prompt_tokens": 120000, "output_tokens": 1024,
                "temperature": .6, "top_p": .95, "top_k": 20, "thinking": False, "ignore_eos": True,
                "measured_seeds": [1,2,3], "warmup_seed": 0, "trailing_task": TASK,
                "source_revision": REVISION, "source_files": files, "deployment": deployment,
                "engine_prefix_cache": CACHE_STATE,
                "cache_method": "Unique leading nonce per trial; actual cached counts recorded",
                "caveat": "Separate practical throughput workload, not an accuracy score. Generated code is retained and never executed. Client timing uses speculative content events."}
    atomic_json(OUT / "metadata.json", metadata)
    rows = []
    with (OUT / "results.jsonl").open("w") as output:
        for phase, seed in [("warmup",0), ("measured",1), ("measured",2), ("measured",3)]:
            check_deployment(deployment)
            nonce = uuid.uuid4().hex
            messages, count, characters, attempts = calibrate(code, nonce)
            payload = {"model": MODEL, "messages": messages, "temperature": .6, "top_p": .95, "top_k": 20,
                       "seed": seed, "max_tokens": 1024, "ignore_eos": True, "stream": True,
                       "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
            row = stream(payload, count)
            row.update(phase=phase, seed=seed, nonce=nonce, target_prompt_tokens=120000,
                       background_characters=characters, calibration_attempts=attempts,
                       used_source_files=[f for f in files if f["background_offset"] < characters])
            output.write(json.dumps(row, ensure_ascii=False)+"\n"); output.flush()
            rows.append(row)
            print(json.dumps({k:row.get(k) for k in ["phase","seed","status","prompt_tokens","completion_tokens","cached_tokens","ttft_s","decode_tps","error"]}), flush=True)
            if row["status"] != "ok":
                atomic_json(OUT / "verification.json", {"valid": False, "error": row["error"], "completed_trials": len(rows)})
                raise RuntimeError(row["error"])
    measured = [r for r in rows if r["phase"] == "measured"]
    report = {"valid": True, "warmups": 1, "measured": 3, "errors": 0, "fixed_outputs_1024": 4, "all_streams_done": True,
              "actual_prompt_tokens": [r["prompt_tokens"] for r in measured], "cached_tokens": [r["cached_tokens"] for r in measured]}
    for key in ["ttft_s", "decode_tps", "legacy_decode_tps", "e2e_s"]:
        report["median_"+key] = statistics.median(r[key] for r in measured)
        report[key] = [r[key] for r in measured]
    atomic_json(OUT / "verification.json", report)
    check_deployment(deployment)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
