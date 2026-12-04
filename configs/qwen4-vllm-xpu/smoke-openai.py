"""Check real Qwen4 answers, repeated greedy output, and native tool parsing."""
import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def request(base, path, payload=None, timeout=300):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8094")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "research/real-model-smoke.json")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    deadline = time.monotonic() + 600
    while True:
        try:
            models = request(args.url, "/v1/models", timeout=2)
            assert [m["id"] for m in models["data"]] == ["qwen4"]
            break
        except (OSError, urllib.error.URLError):
            if time.monotonic() >= deadline:
                raise SystemExit("Qwen4 readiness timeout")
            time.sleep(2)
    rows = []
    for prompt, wanted in [
        ("What is 17 * 23? Reply with just the integer.", "391"),
        ("What is the capital of Australia? Reply with just the city name.", "Canberra"),
        ("Return only JSON with keys sum and product for the numbers 7 and 8.", None),
    ]:
        response = request(args.url, "/v1/chat/completions", {
            "model": "qwen4", "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        content = response["choices"][0]["message"]["content"]
        if wanted:
            passed = wanted.casefold() in (content or "").casefold()
        else:
            try:
                body = json.loads(content.strip().removeprefix("```json").removesuffix("```").strip())
                passed = body.get("sum") == 15 and body.get("product") == 56
            except (ValueError, AttributeError):
                passed = False
        rows.append({"prompt": prompt, "response": response, "passed": passed})
        print(json.dumps({"prompt": prompt, "content": content, "passed": passed}), flush=True)
    repeated = []
    for _ in range(5):
        response = request(args.url, "/v1/chat/completions", {
            "model": "qwen4", "messages": [{"role": "user", "content": "Write a Python function that returns the square of its input. Return only the function."}],
            "temperature": 0, "max_tokens": 128, "seed": 7,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        repeated.append(response["choices"][0]["message"]["content"])
    stable = len(set(repeated)) == 1
    print("repeated greedy outputs stable:", stable, flush=True)
    parity = True
    if args.reference:
        reference = json.loads(args.reference.read_text())
        parity = repeated[0] == reference["repeated_outputs"][0]
        print("greedy coding output matches reference:", parity, flush=True)
    tool_response = request(args.url, "/v1/chat/completions", {
        "model": "qwen4", "messages": [{"role": "user", "content": "Use get_weather to get the weather in Tokyo in celsius."}],
        "temperature": 0, "max_tokens": 256, "tool_choice": "auto",
        "chat_template_kwargs": {"enable_thinking": False},
        "tools": [{"type": "function", "function": {
            "name": "get_weather", "description": "Get current weather for a city.",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                "required": ["city", "unit"], "additionalProperties": False},
        }}],
    })
    calls = tool_response["choices"][0]["message"].get("tool_calls") or []
    tool_ok = False
    if calls and calls[0]["function"]["name"] == "get_weather":
        body = json.loads(calls[0]["function"]["arguments"])
        tool_ok = body.get("city", "").casefold() == "tokyo" and body.get("unit") == "celsius"
    print("native tool parsing:", tool_ok, flush=True)
    result = {"basic_checks": rows, "repeated_outputs": repeated, "greedy_text_stable": stable,
              "tool_response": tool_response, "tool_check": tool_ok,
              "reference_text_parity": parity,
              "all_passed": all(r["passed"] for r in rows) and stable and tool_ok and parity}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if not result["all_passed"]:
        raise SystemExit("Qwen4 smoke checks failed; do not treat this runtime as validated")


if __name__ == "__main__":
    main()
