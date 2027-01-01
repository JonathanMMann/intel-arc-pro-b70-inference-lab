# OpenAI-compatible benchmark run

- Run ID: `20261223T170717Z_strata-chat-standard`
- UTC: `2026-12-23T17:07:17+00:00`
- Endpoint: `http://127.0.0.1:8091`
- Model: `qwen4-35b-a3b-ud-iq4_xs`
- Request cache flag: `cache_prompt:false`; engine prefix-cache state is unverified.

| Cell | Trials | Successes | Median TTFT (s) | Median decode tok/s | Errors |
|---|---:|---:|---:|---:|---:|
| chat_p512_g128_single | 3 | 3 | 2.987018 | 1.6269 | 0 |
| chat_p8192_g128_single | 3 | 3 | 4.454789 | 1.5203 | 0 |
| chat_p512_g128_parallel4 | 12 | 12 | 83.833414 | 2.09015 | 0 |
