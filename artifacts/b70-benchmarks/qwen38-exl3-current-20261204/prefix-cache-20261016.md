# Qwen3.8 EXL3 server prefix-cache benchmark

- endpoint: http://127.0.0.1:8080/v1/chat/completions
- model: qwen3.8-27b-exl3
- repetitions: 5
- evidence: median time-to-first-token (TTFT); vLLM does not expose llama.cpp-style per-request `cache_n`.

| scenario | prompt tokens | completion tokens | median TTFT (s) | median E2E (s) |
|---|---:|---:|---:|---:|
| cold | 17429 | 32 | 8.2245 | 8.7243 |
| populate | 17429 | 32 | 1.5619 | 2.0633 |
| cached | 17429 | 32 | 1.5911 | 2.0205 |

Cached TTFT is 0.193× the cold TTFT (lower demonstrates prefix reuse).
