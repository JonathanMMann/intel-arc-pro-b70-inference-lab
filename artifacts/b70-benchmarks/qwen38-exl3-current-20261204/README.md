# Current EXL3 setup and retained owner benchmarks

On December 4, 2026 the saved EXL3 container was inspected with `docker inspect` and read-only `docker cp`. It remained stopped. [settings-inspection.json](settings-inspection.json) and the [portable profile](../../../configs/qwen38-exl3-xpu/profile.json) retain the pinned image, checkpoint revision and effective settings. No EXL3 GPU benchmark was rerun for this documentation update. Private host paths and addresses were omitted.

## December 4 control

The already-completed Qwen4 investigation retained a fresh EXL3 dense control: [raw results](../qwen4-20261204/dense-baseline/results.jsonl), [summary](../qwen4-20261204/dense-baseline/results.md) and [metadata](../qwen4-20261204/dense-baseline/metadata.json). This used the current pinned image and a 0.93 memory reservation. The original metadata did not independently verify the checkpoint revision; the later inspection does not retroactively change that receipt.

| Workload | Decode tok/s | TTFT s | Accounting |
|---|---:|---:|---|
| Short completion | 101.8 | 0.340372 | 529 prompt / 128 output; median of three after warmup |
| 8K completion | 97.2 | 3.140928 | 8,210 prompt / 128 output; median of three after warmup |
| Four concurrent short completions | 212.2 aggregate | — | 512 total output / 2.412971 s batch wall time, including prefill; one batch |

The EXL3 engine had prefix caching enabled. Request `cache_prompt:false` does not disable vLLM's engine cache. These are not certified cache-free results and are not interchangeable with the older depth sweep or the new 256-output-token depth runner.

## October 17 depth sweep

[Original CSV](depth-20261017.csv), with [scrubbed captured profile](depth-profile-20261017.json). One measurement per depth, no warmup, 128 requested output tokens, 0.94 memory reservation. The older harness retokenizes generated text; its reported output counts and decode metric are preserved. Its `cold` label is not proof of a flushed or disabled engine cache.

| Requested depth | Actual prompt tokens | Reported output tokens | Prefill tok/s | Decode tok/s | Wall s |
|---:|---:|---:|---:|---:|---:|
| 512 | 479 | 128 | 1388.1 | 60.2 | 2.5 |
| 8,192 | 7,319 | 128 | 2259.5 | 57.4 | 5.5 |
| 32,768 | 29,214 | 128 | 1973.9 | 47.7 | 17.5 |
| 65,536 | 58,278 | 128 | 1646.8 | 48.1 | 38.0 |
| 131,072 | 116,867 | 126 | 1365.3 | 46.9 | 88.3 |
| 262,144 | 234,031 | 126 | 940.2 | 31.6 | 252.9 |

This demonstrates generation at 234,031 actual prompt tokens, not an exact 262,144-token boundary test, retrieval quality, or a matched Qwen4 speed comparison. The CSV does not retain direct TTFT, so canonical TTFT remains unknown.

## October 16 prefix reuse

[Raw 15-request receipt](prefix-cache-20261016.jsonl), [original summary](prefix-cache-20261016.md), and [scrubbed profile](prefix-cache-profile-20261016.json). Five repetitions per scenario, 17,429 prompt tokens, 32 output tokens, 0.94 reservation:

| Scenario | Median TTFT s | Median end-to-end s |
|---|---:|---:|
| Cold | 8.2245 | 8.7243 |
| Populate | 1.5619 | 2.0633 |
| Cached | 1.5911 | 2.0205 |

The latency change is consistent with prefix reuse. The old receipt does not expose a direct per-request cached-token count. Canonical records preserve the original scenario names without treating them as verified cache-state measurements.
