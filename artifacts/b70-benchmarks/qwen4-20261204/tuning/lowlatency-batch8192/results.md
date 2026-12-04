# openai_local_standard_v1

- backend: qwen4-xpu-lowlatency-128k-batch8192
- url: http://127.0.0.1:8094
- model: qwen4

## Results

| case | kind | endpoint | prompt | gen | prefill t/s | decode t/s | aggregate decode t/s |
|---|---|---:|---:|---:|---:|---:|---:|
| chat_p512_g128_single | single_stream | chat | 551 | 128 | 2021.5 | 98.5 |  |
| completions_p512_g128_single | single_stream | completions | 529 | 128 | 2075.9 | 146.5 |  |
| chat_p8192_g128_single | single_stream | chat | 8232 | 128 | 1660.0 | 95.9 |  |
| completions_p8192_g128_single | single_stream | completions | 8210 | 128 | 1680.4 | 135.0 |  |
