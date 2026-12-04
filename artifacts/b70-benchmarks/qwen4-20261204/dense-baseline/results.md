# openai_local_standard_v1

- backend: exl3-xpu-qwen38-27b-mtp3-fp8kv-current
- url: http://127.0.0.1:8080
- model: qwen3.8-27b-exl3

## Results

| case | kind | endpoint | prompt | gen | prefill t/s | decode t/s | aggregate decode t/s |
|---|---|---:|---:|---:|---:|---:|---:|
| chat_p512_g128_single | single_stream | chat | 540 | 75 | 1562.9 | 69.1 |  |
| completions_p512_g128_single | single_stream | completions | 529 | 128 | 1554.2 | 101.8 |  |
| chat_p8192_g128_single | single_stream | chat | 8221 | 128 | 2606.8 | 64.8 |  |
| completions_p8192_g128_single | single_stream | completions | 8210 | 128 | 2613.9 | 97.2 |  |
| chat_p512_g128_parallel4 | parallel | chat |  |  | 536.0 | 58.3 | 154.2 |
| completions_p512_g128_parallel4 | parallel | completions |  |  | 647.4 | 80.9 | 212.2 |
