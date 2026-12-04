# Historical Qwen3.8-27B GPTQ vLLM XPU configuration

These GPTQ MTP4 launchers preserve the earlier setup. The owner's current daily driver uses the separate [EXL3-XPU MTP3 recipe](../qwen38-exl3-xpu/README.md), FP8 KV and a 262,144-token configured context.

Both launchers pin the base container, model revision, patch hashes, GPTQ target, FP8 KV, 131,072-token configured context, MTP4, XPU graphs, and one B70. They patch only the disposable container filesystem at startup.

Download `SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16` at revision `9d189a60e4c0ad7f9f47cd94bfa393ca10b3924e`, then set `MODEL_DIR`.

```bash
export MODEL_DIR=/path/to/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16
./configs/qwen38-vllm-xpu/launch.sh
```

`launch.sh` is the no-prefix-cache, one-active-request benchmark endpoint used to reproduce the p512/g128 shape. `launch-daily-driver.sh` is separate: it enables prefix caching, ten images per prompt, `qwen3_xml` automatic tool calling, the `qwen3` reasoning parser, FCFS scheduling, and the validated mixed-split-v5 patch with five scheduler slots.

The 84.56 tok/s historical cell predates mixed-split v5 and used only one active request despite a larger configured scheduler capacity. The historical daily-driver's cached/warm performance must not be attributed to that uncached cell.

The MTP launch modes are performance configurations, not deterministic-output guarantees. Later fixed real-code testing produced multiple greedy completion hashes at every MTP depth, including eager/cache-off MTP4. For correctness-sensitive work, disable speculation and validate the target-only path in the chosen runtime; do not infer correctness from the throughput cell.
