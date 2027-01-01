# OpenAI-compatible benchmark run

- Run ID: `20261224T132545Z_strata-chat-standard`
- UTC: `2026-12-24T13:25:45+00:00`
- Endpoint: `http://127.0.0.1:8091`
- Model: `qwen4-35b-a3b-ud-iq4_xs`
- Request cache flag: `cache_prompt:false`; engine prefix-cache state is unverified.

| Cell | Trials | Successes | Median TTFT (s) | Median decode tok/s | Errors |
|---|---:|---:|---:|---:|---:|
| chat_p512_g128_single | 3 | 3 | 0.118553 | 116.2408 | 0 |
| chat_p8192_g128_single | 3 | 3 | 0.128143 | 115.9863 | 0 |
| chat_p512_g128_parallel4 | 12 | 12 | 2.028829 | 119.5697 | 0 |
