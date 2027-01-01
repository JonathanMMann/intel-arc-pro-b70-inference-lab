# OpenAI-compatible benchmark run

- Run ID: `20261227T171110Z_strata-chat-standard`
- UTC: `2026-12-27T17:11:10+00:00`
- Endpoint: `http://127.0.0.1:8091`
- Model: `qwen4-35b-a3b-ud-iq4_xs`
- Request cache flag: `cache_prompt:false`; engine prefix-cache state is unverified.

| Cell | Trials | Successes | Median TTFT (s) | Median decode tok/s | Errors |
|---|---:|---:|---:|---:|---:|
| chat_p512_g128_single | 3 | 3 | 0.115139 | 108.5119 | 0 |
| chat_p8192_g128_single | 3 | 3 | 0.128099 | 120.262 | 0 |
| chat_p512_g128_parallel4 | 12 | 12 | 2.2009325 | 108.37485000000001 | 0 |
