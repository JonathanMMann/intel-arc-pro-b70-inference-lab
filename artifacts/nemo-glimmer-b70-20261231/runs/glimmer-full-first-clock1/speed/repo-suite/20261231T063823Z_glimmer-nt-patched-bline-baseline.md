# OpenAI-compatible benchmark run

- Run ID: `20261231T063823Z_glimmer-nt-patched-bline-baseline`
- UTC: `2026-12-31T06:38:23+00:00`
- Endpoint: `http://127.0.0.1:8002`
- Model: `muse-glimmer-1.5-30b`
- Request cache flag: `cache_prompt:false`; engine prefix-cache state is unverified.

| Cell | Trials | Successes | Median TTFT (s) | Median decode tok/s | Errors |
|---|---:|---:|---:|---:|---:|
| chat_p512_g128_single | 3 | 3 | 0.772545 | 520.7614 | 0 |
| completions_p512_g128_single | 3 | 3 | 0.126592 | 189.5098 | 0 |
| chat_p8192_g128_single | 3 | 3 | 3.166151 | 2922.3537 | 0 |
| completions_p8192_g128_single | 3 | 3 | 2.154471 | 57.4938 | 0 |
| chat_p512_g128_parallel4 | 12 | 12 | 2.1977875 | 520.4239 | 0 |
| completions_p512_g128_parallel4 | 12 | 12 | 1.3313565 | 189.31145 | 0 |
