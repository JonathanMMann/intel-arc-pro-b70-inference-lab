# Intel Arc Pro B70 Inference Lab

Reproducible LLM inference configurations, benchmark evidence, and experimental Bonsai 2 / vLLM XPU research centered on the **Intel Arc Pro B70 32 GB**. The B70 is the primary platform; RTX 3080 data is retained only as a non-comparable reference control.

## My Favorite Configuration

**Qwen3.8-27B on Intel Arc Pro B70 with vLLM XPU.** The documented p512/g128, single-request, no-prefix-cache cell measured **84.56 tok/s median decode** and **0.352 s median TTFT** with MTP4 and BF16 draft layers. This is prompt-specific, single-stream evidence—not a multi-user guarantee.

| Setting | Value |
|---|---|
| Model | `SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16` |
| Runtime | vLLM XPU `0.27.2rc1.dev77+gac7509e2b.xpu` |
| Context / KV | 131072 / FP8 |
| Speculation | MTP4, BF16 draft behavior |
| Endpoint limit | one active request |

The uncached benchmark launcher is [`configs/qwen38-vllm-xpu/launch.sh`](configs/qwen38-vllm-xpu/launch.sh). The cached, vision/tool/reasoning daily-driver configuration is separate in [`launch-daily-driver.sh`](configs/qwen38-vllm-xpu/launch-daily-driver.sh).

## Evidence and research

- [`research/bonsai2-vllm-xpu`](research/bonsai2-vllm-xpu) contains the retained packed PQ2_0 implementation, FWHT/GDN research notes, tests, and negative-results record.
- [`artifacts/rtx3080-benchmarks`](artifacts/rtx3080-benchmarks) contains raw RTX benchmark output. It is **not eligible for cross-GPU comparison**: its available PCIe capture was post-hoc and idle.
- Bonsai’s packed model invariant is approximately **6.83 GiB**. No permanent expansion/repacking is accepted.

## Validation

```bash
python3 tools/validate_repo.py
```

This reconstruction was assembled after an ephemeral working directory was cleaned. It preserves available source evidence and explicitly distinguishes historical results from fresh reruns.
