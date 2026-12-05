# Decode at depth

- Run ID: `20261205T044726148771Z_qwen4-xenithium-selected-adaptive-off-depth`
- Model: `qwen4-xenithium`; context ceiling: 262144
- Engine prefix cache: operator-reported **enabled**.
- Request `cache_prompt:false` does not disable vLLM engine caching.
- Prefill is effective prompt tokens / TTFT, including host/queue overhead.
- Decode is (server completion tokens - 1) / first-to-last content-event span.
- Speculative chunks limit token-level timing precision; legacy rate is retained in JSON.
- Warmup trials are retained but excluded from medians.

| Target | Actual prompt | Output | Measured / successful | TTFT s | Prefill tok/s | Decode tok/s | E2E s | Skipped |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 512 | 512.000 | 256.000 | 3 / 3 | 0.078 | 6585.444 | 503.365 | 0.584 | False |
| 8192 | 8192.000 | 256.000 | 3 / 3 | 1.300 | 6302.864 | 439.762 | 1.880 | False |
| 32768 | 32768.000 | 256.000 | 3 / 3 | 5.447 | 6015.725 | 359.330 | 6.157 | False |
| 65536 | 65536.000 | 256.000 | 3 / 3 | 11.258 | 5821.521 | 457.168 | 11.831 | False |
| 120000 | 120000.000 | 256.000 | 3 / 3 | 21.343 | 5622.558 | 551.289 | 21.882 | False |
| 192000 | 192000.000 | 256.000 | 3 / 3 | 35.568 | 5398.147 | 217.599 | 36.740 | False |
| 240000 | 239999.000 | 256.000 | 3 / 3 | 45.533 | 5270.885 | 204.658 | 46.802 | False |
