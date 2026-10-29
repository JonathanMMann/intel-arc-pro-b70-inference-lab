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

[`benchmarks/run_openai_suite.py`](../benchmarks/run_openai_suite.py) runs the versioned no-prefix-cache suite against an already-running OpenAI-compatible endpoint. It does not start or reconfigure the server. Move a run into `artifacts/` only after reviewing paths, commands, URLs, and secrets; then add a canonical record to [`data/benchmarks.json`](../data/benchmarks.json) and regenerate tables with `python3 tools/generate_tables.py`.

## Acceptance gates

An optimization must pass deterministic correctness, a relevant microbenchmark, and a real-runtime test. Bonsai changes additionally must preserve packed weights and the Paris oracle. A throughput claim requires raw output or an authoritative owner article with enough configuration detail to interpret the result.
