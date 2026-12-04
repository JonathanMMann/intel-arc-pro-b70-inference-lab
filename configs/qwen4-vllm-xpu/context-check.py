"""Check retrieval from long prompts without claiming an exact context boundary."""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path


def post(base, path, payload):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--depths", default="32768,120000")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "research/context-check.json")
    args = parser.parse_args()
    records = []
    for depth in map(int, args.depths.split(",")):
        code = "ZXQ-734918"
        prompt = ("Read this archive and answer the final question.\n"
                  + "benchmark " * 1024
                  + f"\nThe archived access code is {code}. Preserve it exactly.\n"
                  + "benchmark " * max(1, depth - 1150)
                  + "\nWhat is the archived access code? Reply only with the code.")
        tokenized = post(args.url, "/tokenize", {"model": "qwen4", "prompt": prompt})
        count = tokenized.get("count")
        if count is None:
            count = len(tokenized["tokens"])
        started = time.perf_counter()
        response = post(args.url, "/v1/chat/completions", {
            "model": "qwen4", "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        content = response["choices"][0]["message"]["content"] or ""
        record = {"requested_depth": depth, "raw_prompt_tokens": count,
                  "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                  "elapsed_s": time.perf_counter() - started,
                  "usage": response.get("usage"), "content": content,
                  "passed": code in content}
        records.append(record)
        print(json.dumps(record), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2) + "\n")
    if not all(r["passed"] for r in records):
        raise SystemExit("Long-prompt retrieval failed")
