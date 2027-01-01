# Decode at depth

- Run ID: `20261231T111200611793Z_nemo-f9-ref-uncompressed-wide64k`
- Model: `nemochonk-exl3`; context ceiling: 524288
- Engine prefix cache: operator-reported **disabled**.
- Request `cache_prompt:false` does not disable vLLM engine caching.
- Prefill is effective prompt tokens / TTFT, including host/queue overhead.
- Decode is (server completion tokens - 1) / first-to-last content-event span.
- Speculative chunks limit token-level timing precision; legacy rate is retained in JSON.
- Warmup trials are retained but excluded from medians.

| Target | Actual prompt | Output | Measured / successful | TTFT s | Prefill tok/s | Decode tok/s | E2E s | Skipped |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 512 | 512.000 | 256.000 | 3 / 3 | 0.213 | 2399.827 | 269.334 | 1.161 | False |
| 8192 | 8192.000 | 256.000 | 3 / 3 | 1.698 | 4824.138 | 124.513 | 3.752 | False |
| 32768 | 32768.000 | 256.000 | 3 / 3 | 7.138 | 4590.379 | 260.813 | 8.125 | False |
| 65536 | 65536.000 | 256.000 | 3 / 3 | 15.141 | 4328.265 | 255.199 | 16.142 | False |
| 120000 | 120000.000 | 256.000 | 3 / 3 | 29.879 | 4016.230 | 249.197 | 30.903 | False |
