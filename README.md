# Intel Arc Pro B70 Inference Lab

This is my lab for local-LLM configurations, benchmarks, and kernel research on the **Intel Arc Pro B70 32 GB**. I focus on the B70 and label NVIDIA runs as reference controls, with their comparison limits stated explicitly.

I use this repository to answer three practical questions: what works on a B70, how to reproduce it, and where the remaining performance work actually is. Canonical results live in [`data/benchmarks.json`](data/benchmarks.json), the complete model/configuration catalog is generated in [`docs/generated/model-catalog.md`](docs/generated/model-catalog.md), and raw reviewed artifacts stay under [`artifacts/`](artifacts).

My related articles:

- [How Well Does Qwen3.8-27B Run on the Intel Arc Pro B70?](https://jonathanmann.tech/blog/qwen38-intel-arc-b70/)
- [Don't trust your old benchmarks: a weekend of testing on the Intel Arc B70](https://jonathanmann.tech/blog/intel-arc-b70-llama-cpp-benchmarks/)
- [Intel Arc B70 context decay and KV-cache testing](https://jonathanmann.tech/blog/intel-arc-b70-context-decay-kv-cache/)
- [Running Qwen3.6 locally on the Intel Arc Pro B70](https://jonathanmann.tech/blog/intel-arc-pro-b70-local-llm-llamacpp-qwen3/)

## My Favorite Configuration

**My current daily driver is Qwen3.8-27B EXL3 4.00 bpw on one Intel Arc Pro B70 32 GB**, using the EXL3-XPU vLLM plugin, **MTP3, FP8 KV and a 262,144-token configured context window**. Prefix caching is enabled.

| Setting | Configuration |
|---|---|
| GPU | Intel Arc Pro B70 32 GB |
| Model / revision | `turboderp/Qwen3.8-27B-exl3` / `113cf7ab958054860e43fb7f3063b1af19171095` |
| Quantization | EXL3 `mul1`: main linears and MTP 4 bits, output head 6 bits; selected components remain BF16 |
| Container | `ghcr.io/0xsero/exl3xpu@sha256:21412bdd7535e9c653eeb3d099dce3bc79a83d440def2cd9556111c79c870fa8` |
| Runtime | vLLM XPU `0.26.1.dev0+g568afb3a1.d20260907.xpu`, Torch `2.12.0+xpu` |
| Context / KV | **262,144 configured tokens / FP8 KV**; historical generation measured at 234,031 actual prompt tokens |
| MTP / graphs | Three draft tokens; XPU decode graphs |
| Scheduling | 16 sequence slots, 4,096 batched tokens, aligned GDN state cache |
| Prefix cache | **Enabled** |
| Memory reservation | **0.93**, explicitly overriding the image recipe's 0.965 default |
| Prefill | EXL3 INT8 prefill linears and oneDNN attention enabled |
| Inputs / parsing | Image/video enabled; `qwen3_coder` tool parser and `qwen3` reasoning parser |
| API model ID | `qwen3.8-27b-exl3`; example backend port 8080 |

The [EXL3 recipe and settings](configs/qwen38-exl3-xpu/README.md) document this setup. Sixteen configured slots are capacity, not a guarantee that sixteen maximum-length requests fit simultaneously. Benchmarks remain experimental evidence rather than model-wide correctness certification.

My measurements, with separate workloads and dates:

| Measurement | Result | Evidence / interpretation |
|---|---:|---|
| Short completions, December 4 | **101.8 tok/s**, 0.340 s TTFT | Three measured single-stream repetitions after warmup; 529 prompt / 128 output tokens |
| 8K completions, December 4 | **97.2 tok/s**, 3.141 s TTFT | 8,210 prompt / 128 output tokens |
| Four concurrent short completions, December 4 | **212.2 aggregate tok/s** | One four-request batch; includes prefill |
| Long-context generation, October 17 | **31.6 tok/s** at **234,031 prompt tokens** | Historical synthetic depth sweep; 126 reported output tokens, one measurement at this depth |
| Prefix reuse, October 16 | **8.225 s → 1.591 s TTFT** | 17,429-token shared context; five repetitions per scenario |

[Full evidence and limitations](artifacts/b70-benchmarks/qwen38-exl3-current-20261204/README.md) retain the date and accounting of each run. The EXL3 engine had prefix caching enabled: a request's `cache_prompt:false` does not disable vLLM caching, so the throughput/depth results are not certified cache-free. The October profile recorded a 0.94 reservation; the EXL3 profile and December control use 0.93. These are existing measurements, rather than a new performance run.

## Historical GPTQ configuration

The older Qwen3.8-27B GPTQ MTP4 configuration used a 131,072-token context and FP8 KV. Its published no-prefix-cache p512/g128 cell measured **84.56 tok/s** and **0.352 s** TTFT. [Historical launchers](configs/qwen38-vllm-xpu/README.md), [my article](https://jonathanmann.tech/blog/qwen38-intel-arc-b70/#the-final-vllm-mtp4-result), and [correctness follow-up](artifacts/b70-benchmarks/qwen38-mtp-correctness-20260915.md) remain available. Those measurements and MTP observations belong to that GPTQ stack, rather than the current EXL3 recipe.

## What works today

- Qwen3.8-27B EXL3-XPU is my current daily-driver setup: MTP3, prefix caching, FP8 KV and 262,144 configured context. The pinned recipe and my benchmark evidence are linked above.
- Qwen4-35B-A3B is an [experimental local XPU port](configs/qwen4-vllm-xpu/README.md). The broader INT4/MTP2 preset has a 131,072-token ceiling and completed generation at 120,000 actual prompt tokens. Its [depth results](artifacts/b70-benchmarks/qwen4-depth-20261204/README.md) and [EXL3-to-Qwen4 settings comparison](docs/exl3-to-qwen4.md) describe the current limits.
- I am also testing [Qwen4 on Xenithium with DFlash2](configs/qwen4-xenithium-xpu/README.md), using a local RTN conversion of the official weights and NVMe-backed embedding tables. The selected profile measures 333 tok/s on the short-prompt mix and 354 tok/s on a 120K public-code prompt. Its full High incident benchmark passed 32/50 versus the earlier vLLM setup's 42/50, so it remains experimental; numerical gates and task quality are explicit in the results.
- Reproducible Vulkan/SYCL llama.cpp results cover Qwen3.6 and Qwen3.8 across KV formats, context depths, and concurrency. See the generated [model catalog](docs/generated/model-catalog.md) and [benchmark table](docs/generated/benchmarks.md).
- Anyone with a B70 can run the common OpenAI-compatible suite using [`benchmarks/run_openai_suite.py`](benchmarks/run_openai_suite.py), then contribute canonical metadata plus raw evidence.

Single-stream and concurrent measurements are separate. The old GPTQ MTP4 stack had overlap and nondeterminism investigations; their results do not certify the different EXL3 or Qwen4 runtimes. Configured context ceilings likewise remain distinct from tested prompt depths.

The January 1 [Qwen4 AutoRound concurrency run](artifacts/b70-benchmarks/qwen4-autoround-concurrency-20270101/README.md)
adds a complete C1/C2/C3/C4/C5/C6/C8 fresh/cached sweep and prompt-arrival
interference measurements on the B70, using Xenithium `4acc33f-tokenize1` and
the original 100 ms prefill stall budget. The [generated charts and tables](docs/generated/concurrency.md)
and [web run selector](web/index.html) share canonical result records, with raw
timing evidence and the [pinned configuration](configs/qwen4-autoround-xenithium-b70/README.md).

## Experimental Bonsai 2 research

[`research/bonsai2-vllm-xpu/`](research/bonsai2-vllm-xpu/) is a clearly labeled experimental project. It retains packed PQ2_0 inference, native PQ2 linear, FWHT, cyclic GDN, deterministic correctness tests, detailed profiling, and the complete research chronology.

The accepted checkout preserves approximately **6.83 GiB** of packed weights. A representative real 2K prefill trace spent **98.90%** of synchronized XPU time in packed PQ2; matched decode accounting attributed **75.18%** of the added token step to PQ2. The B70 measured **562.36 GB/s** device-to-device while the equivalent packed decode payload rate was only about **146 GB/s**. The current limit is unpack/convert/accumulate and instruction-path efficiency, not merely raw VRAM bandwidth.

RTX 3080 Bonsai artifacts are reference controls only. The historical output identifies a GeForce RTX 3080 with 9,874 MiB reported VRAM, but no trustworthy under-load negotiated PCIe generation/width capture was recovered. Every RTX record therefore remains `comparison_eligible: false`, and this repository makes no cross-GPU performance conclusion.

## RTX 3080 Strata control

The [Qwen4 UD-IQ4_XS CUDA profile](configs/qwen4-strata-cuda/README.md) uses the
existing guarded controller alongside B70. Software buffer reuse, active RAM
cache tracking and a192-token CPU prompt-work cutoff improve fresh TTFT from
3.306→2.817s short,9.792→8.744s4K,30.063→27.340s16K and57.257→52.024s32K.
Short generation improves103.81→110.79tok/s. High default, MTP4,64K, model/quant,
resource guards and B70 services are preserved. The wider slot is blocked;
relocation is ruled out.

[All38 diagnostic/control measurements and rejected settings](artifacts/rtx3080-benchmarks/qwen4-strata-fixed-link-20261227/README.md) and
[the selected complete lab and pinned performance suite](artifacts/rtx3080-benchmarks/qwen4-strata-20261228t023448z/README.md)
retain every run, actual token counts, ranges and observed settings. The external
465ms result remains unmatched. No new ProxBench/128K result is claimed; these
NVIDIA reference controls are not a matched B70 performance comparison.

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
python3 -m pip install -r tools/requirements.txt
python3 tools/generate_tables.py --check
python3 tools/validate_repo.py
```

Runtime tests requiring the physical B70, model weights, Docker, oneAPI, or the unavailable historical environment are reported separately; they are never silently marked verified.
