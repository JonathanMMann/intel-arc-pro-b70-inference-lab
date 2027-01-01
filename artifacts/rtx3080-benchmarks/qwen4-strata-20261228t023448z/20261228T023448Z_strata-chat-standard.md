# OpenAI-compatible benchmark run

- Run ID: `20261228T023448Z_strata-chat-standard`
- UTC: `2026-12-28T02:34:48+00:00`
- Endpoint: `http://127.0.0.1:8091`
- Model: `qwen4-35b-a3b-ud-iq4_xs`
- Request cache flag: `cache_prompt:false`; engine prefix-cache state is unverified.

| Cell | Trials | Successes | Median TTFT (s) | Median decode tok/s | Errors |
|---|---:|---:|---:|---:|---:|
| chat_p512_g128_single | 3 | 3 | 0.120296 | 110.6642 | 0 |
| chat_p8192_g128_single | 3 | 3 | 0.13011 | 111.5908 | 0 |
| chat_p512_g128_parallel4 | 12 | 12 | 2.0048655 | 111.4345 | 0 |
