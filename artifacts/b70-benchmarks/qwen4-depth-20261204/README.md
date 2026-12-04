# Qwen4 decode at depth on one B70, 2026-12-04

Fresh owner measurement: **15/15 measured trials successful**, plus 5 warmups. Driver benchmark exit: 0; original dense service restored and arithmetic control passed.

The selected broader-INT4 preset was unchanged: Twu31/Qwen4-35B-A3B-INT4-W4A16-LowLatency at revision `197e3a855bda4aa9eee13d2bd52ae5c3c3978297`, MTP2, XPU graphs, BF16 activations/KV, disk-backed FP8 PLE, configured context 131072, four scheduler slots, 2048 batched tokens, utilization 0.92. Prefix caching was explicitly disabled in the recorded launch arguments. This sweep used one active request.

Runtime: pinned vLLM XPU 0.34.0 distribution / Torch 2.15.0+xpu, day-zero source `c427d05c39366c0dad282b195642c8a307a242e9` plus local XPU patch, XPU kernels 0.1.18. Exact image ID and full Python source hashes are in `launch.json`.

| Target prompt | Actual prompt median | Output | TTFT s | Effective prefill tok/s | Decode tok/s | Legacy decode tok/s | E2E s | Trials ok |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 512 | 256 | 0.262 | 1953.0 | 90.1 | 90.4 | 3.084 | 3/3 |
| 8192 | 8191 | 256 | 5.215 | 1570.7 | 107.2 | 107.6 | 7.593 | 3/3 |
| 32768 | 32768 | 256 | 24.308 | 1348.0 | 94.2 | 94.5 | 27.060 | 3/3 |
| 65536 | 65535 | 256 | 52.543 | 1247.3 | 88.9 | 89.3 | 55.411 | 3/3 |
| 120000 | 120000 | 256 | 106.167 | 1130.3 | 119.4 | 119.9 | 108.304 | 3/3 |

Each supported depth used one warmup and three measured trials; medians exclude warmups. Synthetic cyclic MoE vocabulary was calibrated through /tokenize for each unique leading request nonce. Server usage supplies actual prompt/completion counts. Fixed 256-token generation was requested with ignore_eos:true. Output space and a 32-token margin were reserved under the configured ceiling.

**Timing definitions:** decode is `(completion_tokens - 1) / (last content event - first content event)`. The separate legacy estimate is `completion_tokens / (response end - first content event)`. MTP emits speculative chunks; both are client estimates, not precise per-token device timing. TTFT starts at request submission and waits for non-empty generated content. Effective prefill is actual prompt tokens / TTFT, including host, lookup and queue overhead. E2E includes prefill and all response handling.

This is a new synthetic prompt family and a 256-token output workload. Do not directly substitute its decode figures for the earlier p512/g128 six-cell result (146 tok/s), the historical EXL3 depth numbers, or real coding-agent performance. It does not test retrieval, answer quality, concurrent load, or an exact 131072-token context boundary. Kernel warmup and OS/file-cache warmth remain distinct from engine prefix caching.

The JSONL contains exact synthetic requests, raw response events, per-content-event relative timings, generated text, usage and failures. Metadata, suite definition and SHA are retained beside the summary; launch receipt records the actual artifact/runtime. Only private paths were replaced with `$AI_SCRIPTS`, `$REPO` or `$HOME`. Original files and full server logs remain unchanged in the ignored local session. No commits or pushes were performed.
