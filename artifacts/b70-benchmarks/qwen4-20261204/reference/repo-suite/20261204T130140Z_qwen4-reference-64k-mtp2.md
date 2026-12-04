# OpenAI-compatible benchmark run

- Run ID: `20261204T130140Z_qwen4-reference-64k-mtp2`
- UTC: `2026-12-04T13:01:40+00:00`
- Endpoint: `http://127.0.0.1:8094`
- Model: `qwen4`
- Prefix cache: disabled (`cache_prompt: false`)

| Cell | Trials | Successes | Median TTFT (s) | Median decode tok/s | Errors |
|---|---:|---:|---:|---:|---:|
| chat_p512_g128_single | 3 | 3 | 0.268154 | 87.1641 | 0 |
| completions_p512_g128_single | 3 | 3 | 0.228528 | 125.1827 | 0 |
| chat_p8192_g128_single | 3 | 3 | 5.180245 | 85.2901 | 0 |
| completions_p8192_g128_single | 3 | 3 | 5.0983 | 115.7779 | 0 |
| chat_p512_g128_parallel4 | 12 | 12 | 0.5277019999999999 | 66.577 | 0 |
| completions_p512_g128_parallel4 | 12 | 12 | 0.5006265000000001 | 97.21170000000001 | 0 |
