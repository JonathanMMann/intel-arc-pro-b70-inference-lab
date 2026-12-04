# openai_local_standard_v1

- backend: qwen4-xpu-eager-mtp0
- url: http://127.0.0.1:8094
- model: qwen4

## Results

| case | kind | endpoint | prompt | gen | prefill t/s | decode t/s | aggregate decode t/s |
|---|---|---:|---:|---:|---:|---:|---:|
| chat_p512_g128_single | single_stream | chat | 551 | 128 | 1836.4 | 19.2 |  |
| completions_p512_g128_single | single_stream | completions | 529 | 128 | 1895.0 | 19.3 |  |
