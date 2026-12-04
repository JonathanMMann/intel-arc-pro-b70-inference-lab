"""Check answer isolation while new prefills overlap speculative decode."""
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path


def trial(spec):
    words, a, b = spec
    prompt = "benchmark " * words + f"\nCompute {a} * {b}. Reply only with the integer."
    payload = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": 64,
               "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request("http://127.0.0.1:8094/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as response:
        result = json.load(response)
    content = result["choices"][0]["message"]["content"] or ""
    return {"filler_words": words, "expression": f"{a}*{b}", "expected": a*b,
            "content": content, "elapsed_s": time.perf_counter()-start,
            "passed": str(a*b) in content, "usage": result.get("usage")}


if __name__ == "__main__":
    rows = []
    for round_index in range(2):
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            batch = list(pool.map(trial, [(32,17,23), (512,19,27), (2048,43,11), (8192,29,13)]))
        rows.extend(batch)
        print(json.dumps({"round": round_index+1, "trials": batch}), flush=True)
    path = Path(__file__).parent / "research/concurrency-check.json"
    path.write_text(json.dumps(rows, indent=2) + "\n")
    if not all(row["passed"] for row in rows):
        raise SystemExit("Mixed-request semantic check failed")
