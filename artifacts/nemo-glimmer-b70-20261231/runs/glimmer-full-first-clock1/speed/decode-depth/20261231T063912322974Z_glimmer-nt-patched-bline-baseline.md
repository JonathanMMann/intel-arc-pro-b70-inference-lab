# Decode at depth

- Run ID: `20261231T063912322974Z_glimmer-nt-patched-bline-baseline`
- Model: `muse-glimmer-1.5-30b`; context ceiling: 524288
- Engine prefix cache: operator-reported **disabled**.
- Request `cache_prompt:false` does not disable vLLM engine caching.
- Prefill is effective prompt tokens / TTFT, including host/queue overhead.
- Decode is (server completion tokens - 1) / first-to-last content-event span.
- Speculative chunks limit token-level timing precision; legacy rate is retained in JSON.
- Warmup trials are retained but excluded from medians.

| Target | Actual prompt | Output | Measured / successful | TTFT s | Prefill tok/s | Decode tok/s | E2E s | Skipped |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 512 | 512.000 | 256.000 | 3 / 3 | 0.134 | 3828.578 | 319.678 | 0.932 | False |
| 8192 | 8192.000 | 256.000 | 3 / 3 | 2.287 | 3581.912 | 146.734 | 4.026 | False |
| 32768 | 32768.000 | 256.000 | 3 / 3 | 9.859 | 3323.623 | 236.694 | 10.942 | False |
| 65536 | 65536.000 | 256.000 | 3 / 3 | 21.439 | 3056.813 | 201.375 | 22.705 | False |
| 120000 | 120000.000 | 256.000 | 3 / 3 | 44.195 | 2715.228 | 216.705 | 45.374 | False |
