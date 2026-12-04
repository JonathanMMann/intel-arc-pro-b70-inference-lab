# openai_local_standard_v1

- backend: qwen4-xpu-experimental
- url: http://127.0.0.1:8094
- model: qwen4

## Results

| case | kind | endpoint | prompt | gen | prefill t/s | decode t/s | aggregate decode t/s |
|---|---|---:|---:|---:|---:|---:|---:|
| chat_p512_g128_single | single_stream | chat | 551 | 128 | 2024.6 | 98.3 |  |
| completions_p512_g128_single | single_stream | completions | 529 | 128 | 2101.1 | 146.0 |  |
| chat_p8192_g128_single | single_stream | chat | 8232 | 128 | 1564.1 | 92.8 |  |
| completions_p8192_g128_single | single_stream | completions | 8210 | 128 | 1578.5 | 134.7 |  |
| chat_p512_g128_parallel4 | parallel | chat |  |  | 441.6 | 68.7 | 153.5 |
| completions_p512_g128_parallel4 | parallel | completions |  |  | 782.9 | 108.0 | 273.4 |
