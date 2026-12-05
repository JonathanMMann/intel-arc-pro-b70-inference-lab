# OpenAI-compatible benchmark run

- Run ID: `20261205T044650Z_qwen4-xenithium-selected-adaptive-off`
- UTC: `2026-12-05T04:46:50+00:00`
- Endpoint: `http://127.0.0.1:8000`
- Model: `qwen4-xenithium`
- Request cache flag: `cache_prompt:false`; engine prefix-cache state is unverified.

| Cell | Trials | Successes | Median TTFT (s) | Median decode tok/s | Errors |
|---|---:|---:|---:|---:|---:|
| chat_p512_g128_single | 3 | 3 | 0.078297 | 310.6482 | 0 |
| completions_p512_g128_single | 3 | 3 | 0.069167 | 776.4795 | 0 |
| chat_p8192_g128_single | 3 | 3 | 0.023946 | 282.4818 | 0 |
| completions_p8192_g128_single | 3 | 3 | 0.582718 | 737.2584 | 0 |
| chat_p512_g128_parallel4 | 12 | 12 | 0.117069 | 162.82565 | 0 |
| completions_p512_g128_parallel4 | 12 | 12 | 0.20192 | 297.4405 | 0 |
