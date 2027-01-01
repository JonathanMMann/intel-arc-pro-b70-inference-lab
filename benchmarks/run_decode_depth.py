#!/usr/bin/env python3
"""Measure streaming completion decode at tokenizer-verified prompt depths.

Uses an existing server only. Engine prefix-cache state is an operator declaration,
not something the cache_prompt request option can verify or change in vLLM.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

WORDS = ("routing gate expert tensor kernel batch prefill decode latency throughput "
         "quantized attention residual embedding token context scheduler bandwidth "
         "cache logits sampler layer weights matmul").split()
TAIL = ("\nExplain how a Mixture of Experts router selects experts, then describe "
        "why active parameter count differs from total parameter count. Be detailed.")
DEFAULT_SUITE = Path(__file__).resolve().parent / "suites/openai-decode-depth-v1.json"


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def request_headers(accept: str = "application/json") -> dict[str, str]:
    """Keep the optional local-server credential out of recorded requests."""
    headers = {"Content-Type": "application/json", "Accept": accept}
    key = os.environ.get("INFERENCE_BENCH_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def output_path(prefix: Path, extension: str) -> Path:
    return prefix.parent / (prefix.name + extension)


def get_json(base: str, path: str, timeout: float,
             payload: dict[str, Any] | None = None) -> Any:
    request = urllib.request.Request(
        base + path, data=None if payload is None else json.dumps(payload).encode(),
        headers=request_headers())
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def model_info(base: str, supplied: str | None, timeout: float) -> dict[str, Any]:
    models = get_json(base, "/v1/models", timeout).get("data", [])
    matches = [m for m in models if not supplied or m.get("id") == supplied]
    if len(matches) != 1:
        raise ValueError("Specify --model matching exactly one entry in /v1/models")
    return matches[0]


def counted_tokens(data: dict[str, Any]) -> int:
    for key in ("count", "tokens", "token_ids", "ids"):
        value = data.get(key)
        if isinstance(value, list):
            return len(value)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    raise ValueError("/tokenize returned no token count or token list")


class Tokenizer:
    def __init__(self, base: str, model: str, timeout: float):
        self.base, self.model, self.timeout = base, model, timeout
        self.style: str | None = None

    def count(self, prompt: str) -> int:
        # vLLM and llama.cpp use different /tokenize request shapes.
        for style in ([self.style] if self.style else ["vllm", "llamacpp"]):
            payload = ({"model": self.model, "prompt": prompt,
                        "add_special_tokens": False} if style == "vllm"
                       else {"content": prompt, "add_special": False})
            try:
                result = counted_tokens(get_json(
                    self.base, "/tokenize", self.timeout, payload))
                if result < 1:
                    raise ValueError("/tokenize returned zero tokens for a nonempty prompt")
                self.style = style
                return result
            except (urllib.error.HTTPError, ValueError, KeyError) as exc:
                if self.style or style == "llamacpp":
                    raise ValueError("A working /tokenize endpoint is required") from exc
        raise ValueError("A working /tokenize endpoint is required")


def prompt_for(words: int, nonce: str) -> str:
    # Nonce precedes the synthetic content, limiting accidental shared-prefix reuse.
    filler = " ".join(WORDS[i % len(WORDS)] for i in range(words))
    return f"Depth benchmark request {nonce}.\n{filler}{TAIL}"


def calibrated_prompt(tokenizer: Tokenizer, target: int, nonce: str) -> tuple[str, int]:
    """Find the largest sampled word count below target; record the actual size."""
    low, high, best_words, best_count = 0, target, 0, 0
    empty_count = tokenizer.count(prompt_for(0, nonce))
    if empty_count > target:
        raise ValueError("Target depth is smaller than the benchmark instructions")
    best_count = empty_count
    while tokenizer.count(prompt_for(high, nonce)) < target:
        high *= 2
        if high > target * 16:
            raise ValueError("Could not bracket tokenizer target")
    while low <= high:
        middle = (low + high) // 2
        count = tokenizer.count(prompt_for(middle, nonce))
        if count <= target:
            best_words, best_count = middle, count
            low = middle + 1
        else:
            high = middle - 1
    if target - best_count > max(8, int(target * .005)):
        raise ValueError(f"Tokenizer calibration too far from target: {best_count}/{target}")
    return prompt_for(best_words, nonce), best_count


def trial(base: str, model: str, prompt: str, calibrated_tokens: int,
          output_tokens: int, timeout: float, ignore_eos: bool) -> dict[str, Any]:
    payload = {"model": model, "prompt": prompt, "max_tokens": output_tokens,
               "temperature": 0, "stream": True,
               "stream_options": {"include_usage": True}, "cache_prompt": False,
               "add_special_tokens": False, "ignore_eos": ignore_eos}
    # Preserve the exact synthetic input and every decoded server event for review.
    request_body = json.dumps(payload, separators=(",", ":"))
    row: dict[str, Any] = {
        "started_at": now(), "request": payload,
        "request_sha256": digest(request_body), "prompt_sha256": digest(prompt),
        "tokenizer_prompt_tokens": calibrated_tokens, "response_events": [],
        "content_event_timings": []}
    start = time.perf_counter()
    first = last = None
    usage: dict[str, Any] = {}
    parts, finish, failure = [], None, None
    stream_done = False
    try:
        request = urllib.request.Request(
            base + "/v1/completions", data=request_body.encode(),
            headers=request_headers("text/event-stream"))
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                value = line[5:].strip()
                if value == "[DONE]":
                    stream_done = True
                    break
                event = json.loads(value)
                row["response_events"].append(event)
                if event.get("error"):
                    raise ValueError(f"Server stream error: {event['error']}")
                usage.update(event.get("usage") or {})
                choices = event.get("choices") or []
                if choices:
                    text = choices[0].get("text") or ""
                    finish = choices[0].get("finish_reason") or finish
                    if text:
                        current = time.perf_counter()
                        if first is None:
                            first = current
                        last = current
                        row["content_event_timings"].append({
                            "response_event_index": len(row["response_events"]) - 1,
                            "elapsed_s": current - start, "characters": len(text)})
                        parts.append(text)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        failure = f"{type(exc).__name__}: {exc}"
    end = time.perf_counter()
    actual = usage.get("prompt_tokens")
    prompt_source = "server_usage" if isinstance(actual, int) else "tokenizer"
    if not isinstance(actual, int):
        actual = calibrated_tokens
    tokens = usage.get("completion_tokens")
    valid_tokens = isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0
    decode_window = None if first is None or last is None else last - first
    status = "error" if failure else "ok"
    if not failure and not (stream_done or finish is not None):
        status, failure = "error", "Stream ended without DONE or a finish reason"
    if not failure and (not valid_tokens or first is None):
        status, failure = "error", "Missing streamed server completion usage or content"
    if status == "ok" and (decode_window is None or decode_window <= 0):
        status, failure = "error", "Only one timed content event; decode window unavailable"
    if status == "ok" and ignore_eos and tokens != output_tokens:
        status, failure = "short_output", "Server did not produce the requested fixed output length"
    ttft = None if first is None else first - start
    row.update({
        "status": status, "error": failure, "usage": usage,
        "prompt_tokens": actual, "prompt_token_source": prompt_source,
        "completion_tokens": tokens if valid_tokens else None,
        "completion_token_source": "server_usage" if valid_tokens else "unavailable",
        "requested_output_tokens": output_tokens, "finish_reason": finish,
        "stream_done": stream_done, "stream_complete": stream_done or finish is not None,
        "output_text": "".join(parts), "e2e_s": end - start, "ttft_s": ttft,
        "decode_window_s": decode_window,
        "prefill_tps": actual / ttft if ttft and ttft > 0 else None,
        # This is a client estimate: speculative tokens can arrive in chunks.
        "decode_tps": ((tokens - 1) / decode_window
                       if valid_tokens and decode_window and decode_window > 0 else None),
        "legacy_decode_tps": (tokens / (end - first)
                              if valid_tokens and first is not None and end > first else None),
        "e2e_output_tps": tokens / (end - start) if valid_tokens and end > start else None,
    })
    return row


def aggregates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for depth in dict.fromkeys(row["target_prompt_tokens"] for row in rows):
        selected = [r for r in rows if r["target_prompt_tokens"] == depth]
        planned = [r for r in selected if r["phase"] == "measured"]
        measured = [r for r in planned if not r["status"].startswith("skipped")]
        good = [r for r in measured if r["status"] == "ok"]
        item: dict[str, Any] = {
            "target_prompt_tokens": depth, "planned_measured_trials": len(planned),
            "measured_trials": len(measured),
            "successful_trials": len(good),
            "failed_trials": len(measured) - len(good),
            "skipped": any(r["status"].startswith("skipped") for r in selected),
            "warmup_failures": sum(r["phase"] == "warmup" and r["status"] != "ok"
                                   and not r["status"].startswith("skipped") for r in selected)}
        for key in ("prompt_tokens", "completion_tokens", "ttft_s", "prefill_tps",
                    "decode_tps", "legacy_decode_tps", "e2e_s", "e2e_output_tps"):
            values = [r[key] for r in good if r.get(key) is not None]
            item[key] = statistics.median(values) if values else None
        result.append(item)
    return result


def write_report(path: Path, meta: dict[str, Any], summary: list[dict[str, Any]]) -> None:
    lines = ["# Decode at depth", "", f"- Run ID: `{meta['run_id']}`",
             f"- Model: `{meta['model']}`; context ceiling: {meta['max_model_len']}",
             f"- Engine prefix cache: operator-reported **{meta['engine_prefix_cache']}**.",
             "- Request `cache_prompt:false` does not disable vLLM engine caching.",
             "- Prefill is effective prompt tokens / TTFT, including host/queue overhead.",
             "- Decode is (server completion tokens - 1) / first-to-last content-event span.",
             "- Speculative chunks limit token-level timing precision; legacy rate is retained in JSON.",
             "- Warmup trials are retained but excluded from medians.", "",
             "| Target | Actual prompt | Output | Measured / successful | TTFT s | Prefill tok/s | Decode tok/s | E2E s | Skipped |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    def value(number: Any) -> str:
        return "n/a" if number is None else f"{number:.3f}"
    for row in summary:
        lines.append("| " + " | ".join([
            str(row["target_prompt_tokens"]), value(row["prompt_tokens"]),
            value(row["completion_tokens"]),
            f"{row['measured_trials']} / {row['successful_trials']}",
            *(value(row[k]) for k in ("ttft_s", "prefill_tps", "decode_tps", "e2e_s")),
            str(row["skipped"]),
        ]) + " |")
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--depths", help="Override comma-separated target prompt token counts")
    parser.add_argument("--max-model-len", type=int, help="Actual running server ceiling; otherwise /v1/models")
    parser.add_argument("--gen", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--engine-prefix-cache", choices=["disabled", "enabled", "unknown"], default="unknown")
    parser.add_argument("--allow-eos", action="store_true", help="Allow short output; default requests ignore_eos")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--backend", default="unknown")
    parser.add_argument("--runtime", default="unknown")
    parser.add_argument("--command", default="unknown")
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/runs"))
    parser.add_argument("--run-name", default="decode-depth")
    args = parser.parse_args()
    suite = json.loads(args.suite.read_text())
    depths = ([int(x) for x in args.depths.split(",")] if args.depths
              else suite["prompt_depths"])
    gen = args.gen if args.gen is not None else suite["output_tokens"]
    repeats = args.repeats if args.repeats is not None else suite["repeats"]
    warmup = args.warmup if args.warmup is not None else suite["warmup"]
    if not depths or any(not isinstance(d, int) or d < 1 for d in depths):
        parser.error("depths must be positive integer token counts")
    if len(set(depths)) != len(depths) or min(gen, repeats) < 1 or warmup < 0 or args.timeout <= 0:
        parser.error("unique depths, positive gen/repeats/timeout and nonnegative warmup required")
    if not args.run_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in args.run_name):
        parser.error("run-name must contain only letters, digits, dot, underscore or hyphen")
    base = args.url.rstrip("/")
    info = model_info(base, args.model, args.timeout)
    maximum = args.max_model_len if args.max_model_len is not None else info.get("max_model_len")
    if not isinstance(maximum, int) or maximum <= 0:
        parser.error("--max-model-len is required when /v1/models does not report the running ceiling")
    margin = int(suite.get("context_margin_tokens", 32))
    if margin < 0 or maximum <= gen + margin:
        parser.error("server context ceiling must leave room for prompt, output and margin")
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + args.run_name
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.out_dir / run_id
    meta = {"schema_version": "decode-depth-run-v1", "run_id": run_id,
            "started_at": now(), "base_url": base, "model": info["id"],
            "suite_version": suite["version"], "suite_sha256": digest(args.suite.read_text()),
            "suite": suite, "resolved_depths": depths, "output_tokens": gen,
            "repeats": repeats, "warmup": warmup, "max_model_len": maximum,
            "context_limit_source": "operator" if args.max_model_len else "/v1/models",
            "context_margin_tokens": margin, "engine_prefix_cache": args.engine_prefix_cache,
            "cache_state_source": "operator declaration; not independently verified",
            "cache_prompt_request": False, "allow_eos": args.allow_eos,
            "backend": args.backend, "runtime": args.runtime, "server_command": args.command,
            "request_serialization": "json.dumps(payload, separators=(',', ':'))",
            "prompt_family": "synthetic cyclic MoE vocabulary with request-specific leading nonce"}
    metadata_path = output_path(prefix, ".metadata.json")
    metadata_path.write_text(json.dumps(meta, indent=2) + "\n")
    tokenizer = Tokenizer(base, info["id"], args.timeout)
    rows, failed, halted = [], False, False
    with output_path(prefix, ".jsonl").open("w") as output:
        for depth in depths:
            plan = [("warmup", n + 1) for n in range(warmup)] + [("measured", n + 1) for n in range(repeats)]
            if depth + gen + margin > maximum:
                plan = [("skip", 0)]
            for phase, repeat in plan:
                identity = {"run_id": run_id, "target_prompt_tokens": depth,
                            "phase": phase, "repeat": repeat}
                if phase == "skip":
                    row = {"status": "skipped_context_limit", "error": None,
                           "reason": "Target plus output and safety margin exceeds running server ceiling"}
                elif halted:
                    row = {"status": "skipped_after_error", "error": None,
                           "reason": "Earlier trial failed; use --continue-on-error to continue"}
                else:
                    try:
                        nonce = f"{run_id}-{depth}-{phase}-{repeat}"
                        prompt, count = calibrated_prompt(tokenizer, depth, nonce)
                        row = trial(base, info["id"], prompt, count, gen, args.timeout, not args.allow_eos)
                        if row["prompt_tokens"] + gen > maximum:
                            row.update(status="error", error="Server usage exceeded declared context budget")
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        row = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                    if row["status"] != "ok":
                        failed = True
                        halted = not args.continue_on_error
                row.update(identity)
                rows.append(row)
                output.write(json.dumps(row) + "\n")
                output.flush()
                print(json.dumps({k: row.get(k) for k in (
                    "target_prompt_tokens", "phase", "repeat", "status", "prompt_tokens",
                    "completion_tokens", "ttft_s", "decode_tps", "error")}), flush=True)
    summary = aggregates(rows)
    meta.update(finished_at=now(), tokenizer_request_style=tokenizer.style,
                successful_measured_trials=sum(r["status"] == "ok" and r["phase"] == "measured" for r in rows),
                failed_trials=sum(r["status"] in ("error", "short_output") for r in rows),
                skipped_trials=sum(r["status"].startswith("skipped") for r in rows))
    metadata_path.write_text(json.dumps(meta, indent=2) + "\n")
    output_path(prefix, ".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_report(output_path(prefix, ".md"), meta, summary)
    print(output_path(prefix, ".md"))
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
