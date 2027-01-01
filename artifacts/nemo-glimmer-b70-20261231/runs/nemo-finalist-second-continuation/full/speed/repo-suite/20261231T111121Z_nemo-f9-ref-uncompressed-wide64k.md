# OpenAI-compatible benchmark run

- Run ID: `20261231T111121Z_nemo-f9-ref-uncompressed-wide64k`
- UTC: `2026-12-31T11:11:21+00:00`
- Endpoint: `http://127.0.0.1:8001`
- Model: `nemochonk-exl3`
- Request cache flag: `cache_prompt:false`; engine prefix-cache state is unverified.

| Cell | Trials | Successes | Median TTFT (s) | Median decode tok/s | Errors |
|---|---:|---:|---:|---:|---:|
| chat_p512_g128_single | 3 | 3 | 0.191832 | 127.5683 | 0 |
| completions_p512_g128_single | 3 | 3 | 0.136367 | 146.91 | 0 |
| chat_p8192_g128_single | 3 | 3 | 1.800754 | 118.5216 | 0 |
| completions_p8192_g128_single | 3 | 3 | 1.61162 | 140.6218 | 0 |
| chat_p512_g128_parallel4 | 12 | 12 | 1.215541 | 132.1566 | 0 |
| completions_p512_g128_parallel4 | 12 | 12 | 1.574477 | 152.32725 | 0 |
