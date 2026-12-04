# Benchmark methodology

## Evidence classes

Every canonical record has one of four classes: `owner_measurement`, `external_community`, `reference_control`, or `estimate`. Estimates are never rendered as measured results. RTX 3080 Bonsai runs are reference controls only. Experimental Bonsai measurements are not comparable with the daily-driver Qwen configuration.

## Timing rules

- Record prompt and completion token counts from server usage when available; otherwise retain requested counts and label them.
- TTFT is request start to first streamed token. Decode rate excludes the first token unless the source harness explicitly reports another definition.
- Cold, warm, and mixed states are separate. Warm/prefix-cached values never replace the no-prefix-cache p512/g128 cell.
- JIT, graph capture, and prefix reuse must be described. A first request is not silently averaged with warmed requests.
- Concurrency means active requests, not configured scheduler capacity. Both are retained when evidence supports them.
- Failed, superseded, and rejected experiments remain in the research ledger but are not promoted to accepted headline results.

## Required metadata

The canonical schema supports GPU/VRAM, negotiated PCIe generation/width, CPU/RAM, OS/kernel, drivers, backend version/commit, model revision, quantization, context, KV format, batch/ubatch, MTP, concurrency, prefill, decode, TTFT, VRAM usage, command/configuration, date, and provenance. Unknown values stay `null`; a motherboard slot or later run is never used to fill another run's missing field.

## Common suite

[`benchmarks/run_openai_suite.py`](../benchmarks/run_openai_suite.py) runs the versioned small suite against an already-running OpenAI-compatible endpoint. Its `cache_prompt:false` request is not a vLLM engine cache toggle; server cache state must be recorded independently. It does not start or reconfigure the server. Move a run into `artifacts/` only after reviewing paths, commands, URLs, and secrets; then add a canonical record to [`data/benchmarks.json`](../data/benchmarks.json) and regenerate tables with `python3 tools/generate_tables.py`.

## Acceptance gates

An optimization must pass deterministic correctness, a relevant microbenchmark, and a real-runtime test. Bonsai changes additionally must preserve packed weights and the Paris oracle. A throughput claim requires raw output or an authoritative owner article with enough configuration detail to interpret the result.


## Depth throughput

[`run_decode_depth.py`](../benchmarks/run_decode_depth.py) runs the separate
[`openai-decode-depth-v1`](../benchmarks/suites/openai-decode-depth-v1.json) suite.
Prompts are calibrated by the server tokenizer and actual server usage is retained
when available. A nominal depth is a target, not a substituted token count.
Output space and a safety margin must fit the actual running context ceiling;
unsupported depths are explicit skips. Engine prefix-cache state is an operator
`disabled` / `enabled` / `unknown` declaration, not inferred from request flags.

Every warmup/measured attempt retains raw request, response events, output, usage,
status and timing. No sampled output-token counts or IDs are reconstructed from
decoded text. Missing completion usage, abrupt streams, and unsuccessful fixed
output lengths are failures, not throughput wins. Warmups and skipped/unattempted
trials are excluded from measured medians.

Depth decode estimates use `(completion_tokens - 1) / (last content event - first
content event)`; a separately labeled legacy rate uses `completion_tokens /
(response end - first content event)` for historical accounting. Content events
may contain speculative bursts, so these are client timing estimates. Effective
prefill `actual_prompt_tokens / TTFT` includes non-device overhead. Depth sweeps
measure generation speed; retrieval and task correctness need separate controls.
