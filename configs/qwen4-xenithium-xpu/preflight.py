#!/usr/bin/env python3
"""Check native token counts, reasoning controls and basic serving correctness."""
import argparse
import json
import urllib.request
from pathlib import Path


def call(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="qwen4-xenithium")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = {"models": call(a.url, "/v1/models"), "checks": []}
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def record(name, ok, **evidence):
        report["checks"].append({"name": name, "ok": bool(ok), **evidence})
        a.out.write_text(json.dumps(report, indent=2) + "\n")
        print(name, "PASS" if ok else "FAIL", flush=True)
        if not ok:
            raise RuntimeError(name)

    record("model-identity", any(m.get("id") == a.model for m in report["models"].get("data", [])))
    probes = {}
    for mode in ("off", "low", "high"):
        extra = {"enable_thinking": mode != "off", "preserve_thinking": True}
        request = {"model": a.model, "messages": [{"role": "user", "content": "Return only the integer 42, the answer to 6 times 7."}],
                   "temperature": 0, "max_tokens": 256, "chat_template_kwargs": extra}
        if mode != "off":
            request["reasoning_effort"] = mode
        count = call(a.url, "/tokenize", request)
        response = call(a.url, "/v1/chat/completions", request)
        probes[mode] = count["tokens"]
        record(f"{mode}-count-and-answer", count["count"] == response["usage"]["prompt_tokens"] and
               "42" in (response["choices"][0]["message"].get("content") or ""), request=request, count=count, response=response)
    record("distinct-reasoning-prompts", len({tuple(v) for v in probes.values()}) == 3)

    for prompt in ["Compute 17 * 19. Return only 323.", "What is the capital of France? Reply only Paris."]:
        request = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                   "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False}}
        response = call(a.url, "/v1/chat/completions", request)
        expected = "323" if "17" in prompt else "Paris"
        record(expected, expected in response["choices"][0]["message"].get("content", ""), request=request, response=response)

    request = {"model": a.model, "messages": [{"role": "user", "content": "Use the lookup_weather tool to get the weather in Paris. Do not answer without calling the tool."}],
               "tools": [{"type": "function", "function": {"name": "lookup_weather", "description": "Get weather for a city.",
               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
               "tool_choice": "auto", "temperature": 0, "max_tokens": 256,
               "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": True}}
    count = call(a.url, "/tokenize", request)
    response = call(a.url, "/v1/chat/completions", request)
    calls = response["choices"][0]["message"].get("tool_calls") or []
    record("native-tool-parser", count["count"] == response["usage"]["prompt_tokens"] and len(calls) == 1 and
           calls[0]["function"]["name"] == "lookup_weather" and json.loads(calls[0]["function"]["arguments"])["city"] == "Paris",
           request=request, count=count, response=response)
    request = {"model": a.model, "messages": [{"role": "user", "content":
               "Read this reference document, then reply only READY.\n" + "A reference sentence about safe database maintenance.\n" * 512}],
               "temperature": 0, "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False}}
    first = call(a.url, "/v1/chat/completions", request)
    second = call(a.url, "/v1/chat/completions", request)
    cached = second["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    record("prefix-cache-hit", cached > 0, request=request, first=first, second=second)
    report["valid"] = True
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
