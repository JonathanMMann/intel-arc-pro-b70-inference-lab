# OpenAI-compatible benchmark run

- Run ID: `20261228T201821Z_strata-chat-standard`
- UTC: `2026-12-28T20:18:21+00:00`
- Endpoint: `http://127.0.0.1:8091`
- Model: `qwen4-35b-a3b-ud-iq4_xs`
- Request cache flag: `cache_prompt:false`; engine prefix-cache state is unverified.

| Cell | Trials | Successes | Median TTFT (s) | Median decode tok/s | Errors |
|---|---:|---:|---:|---:|---:|
| chat_p512_g128_single | 3 | 3 | 0.132492 | 89.5389 | 0 |
| chat_p8192_g128_single | 3 | 3 | 0.156913 | 80.8471 | 0 |
| chat_p512_g128_parallel4 | 12 | 12 | 1.885815 | 86.96965 | 0 |
