# openai_local_standard_v1

- backend: qwen4-xpu-graph-mtp2
- url: http://127.0.0.1:8094
- model: qwen4

## Results

| case | kind | endpoint | prompt | gen | prefill t/s | decode t/s | aggregate decode t/s |
|---|---|---:|---:|---:|---:|---:|---:|
| chat_p512_g128_single | single_stream | chat | 551 | 128 | 1935.1 | 90.3 |  |
| completions_p512_g128_single | single_stream | completions | 529 | 128 | 2141.2 | 125.5 |  |
