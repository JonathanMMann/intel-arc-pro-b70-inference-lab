# Qwen4 B70 owner measurements, December 4, 2026

Experimental one-card source port; [portable recipe](../../../configs/qwen4-vllm-xpu/README.md). The selected broader-INT4 profile uses MTP2, graphs, BF16 KV, disk PLE, 128K configured context, four slots, batch budget 2048 and utilization 0.92. Exact checkpoint revision, image ID, effective arguments and Python source hashes are in `lowlatency/launch.json`. The source overlay is upstream c427d05c39366c0dad282b195642c8a307a242e9 plus the retained ten-file patch; it is not stock XPU vLLM support.

## Contents and interpretation

- `lowlatency/results.jsonl`: unchanged historical six-cell harness aggregates, except any private path scrubbing. Single stream: three measured repetitions after one warmup. C4: one measured batch after a single-request warmup. C4 includes shape-specific JIT/warmup effects; the chat batch emitted 491 tokens, so do not assume 512.
- `lowlatency/repo-suite/`: the unchanged repository suite, 36 measured trial rows / six workload cells, three repetitions, zero request errors. Prompts and timing accounting differ from the historical harness. Its short chat ends at 71 tokens; do not compare it as a forced 128-token run. Keep these trial results separate from the historical aggregate table.
- `lowlatency/context.json`: correct archived-code retrieval at 32,710 and 119,942 actual prompt tokens. 131072 is the configured ceiling, not a tested exact boundary or guarantee for concurrent maximum-length prompts.
- `lowlatency/smoke.json`: arithmetic, geography, JSON, five stable greedy code responses, same-quantization MTP0 coding text parity, native tool call parsing. These are basic controls, not a broad accuracy evaluation.
- `reference/`: final experts-only INT4 / BF16-dense, 64K context alternative, both full suites plus semantic controls and 59,942-token retrieval. Exact measured configuration is in its launch receipt.
- `dense-baseline/`: fresh existing Qwen3.8-27B EXL3 MTP3 control. Its engine prefix cache was enabled. The request's `cache_prompt:false` is not an engine toggle; these are not certified cache-free comparisons. Short chat ended early at 75 tokens. Metadata records its pinned container but model revision was not independently reverified.
- `tuning/`: short eager/graph/MTP0/1/2/3 and quantization comparisons with launch receipts. Most sweeps used 16K context, 2048 tokens/batch, utilization 0.88. The 8192-budget run has four short/8K cells but failed near 120K; it is not a full successful final configuration.
- `concurrency-check.json`: eight heterogeneous semantic requests, all passed, on the **rejected 8192 / .94** setting. It demonstrates that particular overlap test only, not additional selected-preset semantic concurrency coverage. Both selected presets separately ran C4 benchmark workloads.
- `negative-batch8192.json`: exact larger-batch rejection. Top-k requested 640 MiB with 615 MiB free during 119,942-token retrieval. Default remains 2048 / .92.
- `decode-profile-summary.json`: short MTP2 broader-INT4 workload; approximately 53% generic GEMM, 22% INT4 MoE, 2.7% sparse attention kernel time. Full local trace is not included; this is not a long-prefill profile.
- `port-manifest.json`, official config copies, weight verification receipts, and isolated kernel/rotary check logs record source/artifact/correctness evidence. Final patch reproduces all ten changed Python files with zero fuzz. One post-run change shortened only the Engram validator error message; measured launch hashes preserve the earlier spelling.

Only private paths in retained text copies are replaced with `$AI_SCRIPTS`, `$REPO` or `$HOME`; numerical measurements, request outputs and source hashes are unchanged. Original local files remain under ignored `benchmarks/runs/` and the owner checkout. No model weights, environment dumps, binary caches or container layers are included. Artifact SHA-256 values are in the parent manifest.

## Matched historical-harness comparison

| Workload | Dense EXL3 MTP3 | Qwen4 broader INT4 MTP2 |
|---|---:|---:|
| Short completions decode |101.8 tok/s|146.0 tok/s|
| 8K completions decode |97.2 tok/s|134.7 tok/s|
| Short completions TTFT |0.340372 s|0.251773 s|
| 8K completions TTFT |3.140928 s|5.201104 s|
| 8K completions total |4.458493 s|6.150900 s|
| C4 completions aggregate including prefill |212.2 tok/s|273.4 tok/s|

Short completion decode improves 43.4%, but 8K total latency regresses 38.0%. Native tokenizers/templates, engine prefix-cache differences and stream chunking limit interpretation. Do not claim universal speedup, equivalent model quality, or production certification. All new canonical records remain experimental and comparison-ineligible.

Checkpoint hashes match pinned revisions, but the broader checkpoint quantizes additional dense projections. The author reports reduced reference agreement and unresolved repeat variation on their runtime; passing local basic controls does not resolve model-wide quality questions. The experts-only alternative preserves more BF16 weights.
