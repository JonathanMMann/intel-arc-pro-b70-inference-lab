# OpenAI-compatible benchmark run

- Run ID: `20261204T124232Z_qwen4-lowlatency-128k-mtp2`
- UTC: `2026-12-04T12:42:32+00:00`
- Endpoint: `http://127.0.0.1:8094`
- Model: `qwen4`
- Prefix cache: disabled (`cache_prompt: false`)

| Cell | Trials | Successes | Median TTFT (s) | Median decode tok/s | Errors |
|---|---:|---:|---:|---:|---:|
| chat_p512_g128_single | 3 | 3 | 0.27549 | 108.4714 | 0 |
| completions_p512_g128_single | 3 | 3 | 0.232861 | 147.2409 | 0 |
| chat_p8192_g128_single | 3 | 3 | 5.204618 | 96.8276 | 0 |
| completions_p8192_g128_single | 3 | 3 | 5.138289 | 134.4334 | 0 |
| chat_p512_g128_parallel4 | 12 | 12 | 0.576101 | 79.5658 | 0 |
| completions_p512_g128_parallel4 | 12 | 12 | 0.5129285 | 108.53890000000001 | 0 |
