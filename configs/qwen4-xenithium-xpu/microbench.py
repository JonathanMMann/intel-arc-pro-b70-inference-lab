#!/usr/bin/env python3
"""Retain streamed requests and timing for a small prompt-sensitive decode mix."""
import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

PROMPTS = {
    "chat": "Explain how a heat pump works in a cold climate. Give a detailed practical explanation of at least 800 words.",
    "code": "Write a complete Python module implementing a thread-safe TTL LRU cache, with type annotations, docstrings and pytest tests. Include the code and tests in full.",
    "math": "Solve these problems with full working: the birthday probability for 30 people; sum of integers 1 to 1000 divisible by 3 or 5; a three-equation linear system you construct; two pipes filling a tank in 4 and 6 hours; derivative and integral of x*x*exp(x).",
    "prose": "Write an original 1200-word story about a lighthouse keeper who discovers a message from the future. Use vivid descriptions and dialogue.",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="qwen4-xenithium")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with a.out.open("w") as handle:
        for name, prompt in PROMPTS.items():
            for repeat in range(a.repeats):
                body = {"model": a.model, "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": repeat + 1,
                        "max_tokens": 512, "ignore_eos": True, "stream": True,
                        "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
                row = {"case": name, "repeat": repeat + 1, "request": body, "events": []}
                start = time.perf_counter()
                first = last = None
                usage = None
                text = ""
                done = False
                req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as response:
                    for line in response:
                        if not line.startswith(b"data: "):
                            continue
                        value = line[6:].strip()
                        if value == b"[DONE]":
                            done = True
                            continue
                        event = json.loads(value)
                        elapsed = time.perf_counter() - start
                        row["events"].append({"elapsed_s": elapsed, "event": event})
                        usage = event.get("usage") or usage
                        for choice in event.get("choices", []):
                            part = choice.get("delta", {}).get("content")
                            if part:
                                first = elapsed if first is None else first
                                last = elapsed
                                text += part
                tokens = (usage or {}).get("completion_tokens")
                if not done or tokens != 512 or first is None or last <= first:
                    row.update(valid=False, usage=usage, done=done, text=text)
                    handle.write(json.dumps(row) + "\n"); handle.flush()
                    raise RuntimeError("incomplete fixed-output stream")
                row.update(valid=True, usage=usage, done=done, text=text, ttft_s=first,
                           decode_tps=(tokens - 1) / (last - first), elapsed_s=time.perf_counter() - start)
                handle.write(json.dumps(row) + "\n"); handle.flush()
                rows.append(row)
                print(name, repeat + 1, round(row["decode_tps"], 1), "tok/s", flush=True)
    summary = {"cases": {name: {"median_decode_tps": statistics.median(r["decode_tps"] for r in rows if r["case"] == name),
                                "median_ttft_s": statistics.median(r["ttft_s"] for r in rows if r["case"] == name)} for name in PROMPTS},
               "median_decode_tps": statistics.median(r["decode_tps"] for r in rows), "trials": len(rows)}
    a.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
