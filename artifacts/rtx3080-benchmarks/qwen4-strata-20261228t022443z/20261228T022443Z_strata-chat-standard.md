# OpenAI-compatible benchmark run

- Run ID: `20261228T022443Z_strata-chat-standard`
- UTC: `2026-12-28T02:24:43+00:00`
- Endpoint: `http://127.0.0.1:8091`
- Model: `qwen4-35b-a3b-ud-iq4_xs`
- Request cache flag: `cache_prompt:false`; engine prefix-cache state is unverified.

| Cell | Trials | Successes | Median TTFT (s) | Median decode tok/s | Errors |
|---|---:|---:|---:|---:|---:|
| chat_p512_g128_single | 3 | 3 | 0.121608 | 110.6709 | 0 |
| chat_p8192_g128_single | 3 | 3 | 0.129986 | 105.0628 | 0 |
| chat_p512_g128_parallel4 | 12 | 12 | 2.0447005000000003 | 116.25755000000001 | 0 |
