# Intel Arc Pro B70 Inference Lab

Reproducible local-LLM configurations, benchmark evidence, and kernel research centered on the **Intel Arc Pro B70 32 GB**. The B70 is the primary platform. NVIDIA hardware may appear only as a clearly labeled reference/control, never as an implied apples-to-apples result.

This repository answers three practical questions: what works on a B70, how to reproduce it, and where the remaining performance work actually is. Canonical results live in [`data/benchmarks.json`](data/benchmarks.json), the complete model/configuration catalog is generated in [`docs/generated/model-catalog.md`](docs/generated/model-catalog.md), and raw reviewed artifacts stay under [`artifacts/`](artifacts).

Related owner articles:

- [How Well Does Qwen3.8-27B Run on the Intel Arc Pro B70?](https://jonathanmann.tech/blog/qwen38-intel-arc-b70/)
- [Don't trust your old benchmarks: a weekend of testing on the Intel Arc B70](https://jonathanmann.tech/blog/intel-arc-b70-llama-cpp-benchmarks/)
- [Intel Arc B70 context decay and KV-cache testing](https://jonathanmann.tech/blog/intel-arc-b70-context-decay-kv-cache/)
- [Running Qwen3.6 locally on the Intel Arc Pro B70](https://jonathanmann.tech/blog/intel-arc-pro-b70-local-llm-llamacpp-qwen3/)

## My Favorite Configuration

**Qwen3.8-27B on Intel Arc Pro B70 with vLLM XPU.** The validated historical p512/g128 cell used one active request, no prefix cache, MTP4, and BF16 draft layers. Five measured runs produced **84.56 tok/s median client-side post-first-token decode** and **0.352 s median TTFT**. It is a prompt-specific single-stream result, not a concurrency guarantee.

| Setting | Validated value |
|---|---|
| GPU | Intel Arc Pro B70 32 GB |
| Model | `SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16` |
| Quantization | GPTQ INT4 symmetric group-128 target; unquantized BF16 MTP draft layers |
| Container | `vllm/vllm-openai-xpu@sha256:f01e24f6c7ff01f1e0662234255a1372297d1dbd89d003cf13c8fad3eab1ba4f` |
| Runtime | vLLM XPU `0.27.2rc1.dev77+gac7509e2b.xpu` |
| Context / KV | 131,072 configured tokens / FP8 KV |
| MTP | four speculative tokens; audited environment-gated BF16 draft patch |
| Benchmark | p512/g128, warmup then five measured streaming runs, prefix cache off |
| Safe endpoint policy | `--max-num-seqs 1`; historical run configured 64 slots but kept one request active |
| Primary evidence | [owner article with exact samples and configuration](https://jonathanmann.tech/blog/qwen38-intel-arc-b70/#the-final-vllm-mtp4-result) |

The no-prefix-cache reproduction wrapper is [`configs/qwen38-vllm-xpu/launch.sh`](configs/qwen38-vllm-xpu/launch.sh). The separate daily-driver wrapper, [`launch-daily-driver.sh`](configs/qwen38-vllm-xpu/launch-daily-driver.sh), enables prefix caching, image input, Qwen XML tool parsing, and the Qwen reasoning parser. Cached/warm measurements are not substituted for the published no-cache cell.

**Correctness limitation:** later fixed-prompt testing found two distinct greedy outputs under every tested MTP depth (1–4), including MTP4 with XPU graphs and prefix caching disabled. MTP-off was deterministic in the local controls. The favorite remains an honestly measured performance configuration, but it is not a correctness-certified choice for coding-agent or bit-reproducible work. See the [scrubbed follow-up evidence](artifacts/b70-benchmarks/qwen38-mtp-correctness-20260915.md).

## What works today

- Qwen3.8-27B GPTQ on the pinned vLLM XPU stack is the documented historical B70 daily-driver family. A later mixed-split-v5 run has five retained raw repetitions at 86.1 tok/s, but it remains an experimental canonical record rather than replacing the 84.56 tok/s article result. Use MTP-off when the local evidence requires deterministic greedy output.
- Reproducible Vulkan/SYCL llama.cpp results cover Qwen3.6 and Qwen3.8 across KV formats, context depths, and concurrency. See the generated [model catalog](docs/generated/model-catalog.md) and [benchmark table](docs/generated/benchmarks.md).
- Another B70 owner can run the common OpenAI-compatible suite using [`benchmarks/run_openai_suite.py`](benchmarks/run_openai_suite.py), then contribute canonical metadata plus raw evidence.

Single-stream limits matter. The original MTP4 stack could fail when speculative decode overlapped another request's prompt. Later mixed-split-v5 tests improved controlled C2/C5 behavior, but that does not retroactively turn the favorite historical cell into a multi-user guarantee. Exact 131,072-token boundary correctness was also not established by that cell.

## Experimental Bonsai 2 research

[`research/bonsai2-vllm-xpu/`](research/bonsai2-vllm-xpu/) is a clearly labeled experimental project. It retains packed PQ2_0 inference, native PQ2 linear, FWHT, cyclic GDN, deterministic correctness tests, detailed profiling, and the complete research chronology.

The accepted checkout preserves approximately **6.83 GiB** of packed weights. A representative real 2K prefill trace spent **98.90%** of synchronized XPU time in packed PQ2; matched decode accounting attributed **75.18%** of the added token step to PQ2. The B70 measured **562.36 GB/s** device-to-device while the equivalent packed decode payload rate was only about **146 GB/s**. The current limit is unpack/convert/accumulate and instruction-path efficiency, not merely raw VRAM bandwidth.

RTX 3080 Bonsai artifacts are reference controls only. The historical output identifies a GeForce RTX 3080 with 9,874 MiB reported VRAM, but no trustworthy under-load negotiated PCIe generation/width capture was recovered. Every RTX record therefore remains `comparison_eligible: false`, and this repository makes no cross-GPU performance conclusion.

## Reproduce and contribute

- [Benchmark methodology](docs/benchmark-methodology.md)
- [Test systems](docs/test-systems.md)
- [Contributing benchmark results](docs/contributing-results.md)
- [Contributing Bonsai kernels](docs/contributing-kernels.md)
- [External B70 and Bonsai prior art](docs/external-prior-art.md)
- [Licensing and provenance](docs/licensing-and-provenance.md)
- [Research status and known blockers](docs/research-status.md)

Run the offline publication checks from the repository root:

```bash
python3 tools/generate_tables.py --check
python3 tools/validate_repo.py
```

Runtime tests requiring the physical B70, model weights, Docker, oneAPI, or the unavailable historical environment are reported separately; they are never silently marked verified.
