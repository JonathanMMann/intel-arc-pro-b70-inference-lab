# openai_local_standard_v1

- backend: qwen4-xpu-experimental
- url: http://127.0.0.1:8094
- model: qwen4

## Results

| case | kind | endpoint | prompt | gen | prefill t/s | decode t/s | aggregate decode t/s |
|---|---|---:|---:|---:|---:|---:|---:|
| chat_p512_g128_single | single_stream | chat | 551 | 128 | 1913.1 | 90.1 |  |
| completions_p512_g128_single | single_stream | completions | 529 | 128 | 2152.3 | 125.4 |  |
| chat_p8192_g128_single | single_stream | chat | 8232 | 128 | 1574.7 | 82.1 |  |
| completions_p8192_g128_single | single_stream | completions | 8210 | 128 | 1589.1 | 115.9 |  |
| chat_p512_g128_parallel4 | parallel | chat |  |  | 1004.0 | 67.6 | 201.9 |
| completions_p512_g128_parallel4 | parallel | completions |  |  | 811.9 | 96.5 | 256.9 |
