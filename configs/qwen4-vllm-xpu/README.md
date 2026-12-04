# Qwen4-35B-A3B: experimental one-B70 XPU port

Measured on December 4, 2026, Intel Arc Pro B70 32 GB / Ryzen 7 7700X. The selected **broader INT4, graphs, MTP2** preset completed both full six-cell suites, including 36 measured requests in this repository's runner with zero request errors. Short completion decode reached **146.0 tok/s**, versus **101.8 tok/s** for the fresh Qwen3.8-27B EXL3 dense control using the same historical harness. Longer-prompt prefill was slower: 8K completion TTFT **5.201 s versus 3.141 s**, and end-to-end **6.151 s versus 4.458 s**. Treat these as workload-specific experimental measurements.

[Raw evidence, receipts and detailed limitations](../../artifacts/b70-benchmarks/qwen4-20261204/README.md) are retained separately from historical favorite results. Canonical records in `data/benchmarks.json` remain experimental and excluded from accepted comparisons. No weights, binary extensions, compiled caches or full environment dumps are included.

## Architecture verified

The release is **Qwen4-35B-A3B**. The [official vLLM announcement](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) explicitly confirms **Qwen3.8-Flash-Next architecture**. Official configs retained in the evidence directory confirm 3:1 linear/sparse attention, indexer top-k 2048/compression 4, HC count four, trigram PLE at layer ID 2 and one MTP layer. Qwen4 is smaller: 40 layers / hidden size 2048 / 256 experts / top eight; Flash-Next 48 / 2560 / 512 / top ten. Its XPU porting work is relevant, but its memory settings and speed do not transfer automatically. The [community Flash-Next XPU report](https://github.com/vllm-project/vllm/issues/54595) informed the investigation; its larger two-B70 configuration is not a speed prediction for this one-card Qwen4 run.

## Presets

| File | Checkpoint | Quantization | Configured context |
|---|---|---|---:|
| `profile.json`, `profile-lowlatency.json` | [Twu31 LowLatency](https://huggingface.co/Twu31/Qwen4-35B-A3B-INT4-W4A16-LowLatency) | group-128 GPTQ experts plus selected attention/shared projections; BF16 head/MTP; FP8 PLE | 131072 |
| `profile-reference.json` | [Tech2wild W4A16 FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE) | group-32 INT4 experts; BF16 dense weights; FP8 PLE | 65536 |

Both use BF16 KV/activations, disk-backed PLE, MTP2 with shared index selection, XPU graphs, four scheduler slots, 2048 batched tokens and utilization 0.92. **Serving defaults now enable prefix caching on port 8000**; the earlier throughput and depth measurements used it disabled. A [live repeated-prompt check](../../artifacts/b70-benchmarks/qwen4-serving-20261204/README.md) confirmed actual cached-token hits. Exact artifact revisions are in the JSON profiles; all 63/34 safetensors shards respectively were SHA-256 verified. Broader INT4 target weights occupied 18.94 GiB and experts-only 22.29 GiB before MTP/cache. They download approximately 43.32/45.76 GB including the large PLE table. Four slots do not imply four simultaneous maximum-context requests.

The broader quantization author reports lower reference agreement and unresolved repetition variation on their stack. Local basic controls passed, but no broad accuracy suite has been run. Keep the experts-only alternative for evaluation.

## Pinned runtime

Stock image `vllm/vllm-openai-xpu@sha256:cb55d8cffeb1851c552c4b002a5e8be21daa99a51a678d53c57f271e7c16b3f0` reports distribution vLLM 0.34.0+xpu / Torch 2.15.0+xpu but cannot load the production model. This recipe overlays [PR #71659](https://github.com/vllm-project/vllm/pull/71659) source at commit `c427d05c39366c0dad282b195642c8a307a242e9` with the local ten-file [XPU patch](xpu-port.patch), and pins XPU kernels 0.1.18 by wheel SHA-256 in [Dockerfile.xpu](Dockerfile.xpu). This is **local experimental support**, not ordinary stock 0.34.0 support.

The patch enables XPU device guards and disk PLE; defers an unused CUDA-only import; initializes XPU buffers; dispatches native XPU rotary; supplies masked torch top-k with valid selections before padding; and tolerates kernel weight-packing API differences. Core scheduling is unchanged. Sparse attention/GDN use existing Triton/SYCL paths. The pinned upstream archive is Apache-2.0; upstream source is fetched during preparation rather than vendored. The patch includes upstream context and retains Apache-2.0 provenance. Checkpoint licensing is governed by the linked model cards. The archive lacks generated version metadata, so the source reports `dev` even though the base distribution metadata reports 0.34.0+xpu.

## Reproduction

The current port is text-only. [Comparison with the saved EXL3 setup](../../docs/exl3-to-qwen4.md) records the remaining context, FP8 KV, multimodal and gateway differences.

The commands below use the current cache-enabled serving default. To reproduce the historical cache-off server configuration, launch with `serve --no-prefix-caching` and record that option in the benchmark's `--command` metadata.

From repository root, with Docker GPU access and `hf` installed:

```bash
python3 configs/qwen4-vllm-xpu/prepare-runtime.py
docker build -f configs/qwen4-vllm-xpu/Dockerfile.xpu \
  -t qwen4-xpu:kernels-0.1.18 configs/qwen4-vllm-xpu
python3 configs/qwen4-vllm-xpu/launch.py check
python3 configs/qwen4-vllm-xpu/launch.py download
# Free the B70 first; the isolated launcher refuses to compete with lsv.
python3 configs/qwen4-vllm-xpu/launch.py serve
python3 configs/qwen4-vllm-xpu/smoke-openai.py
python3 configs/qwen4-vllm-xpu/context-check.py
python3 benchmarks/run_openai_suite.py \
  --suite benchmarks/suites/openai-local-standard-v1.json \
  --url http://127.0.0.1:8000 --model qwen4 \
  --backend vllm-xpu-qwen4-experimental \
  --runtime 'c427d05c + local XPU patch + kernels 0.1.18' \
  --command 'configs/qwen4-vllm-xpu/launch.py serve' \
  --out-dir benchmarks/runs/qwen4 --run-name qwen4
```

`prepare-runtime.py` verifies the pinned source archive and applies the patch with zero fuzz; it refuses to overwrite source. To use the alternative, pass `--profile-file configs/qwen4-vllm-xpu/profile-reference.json` to download/serve and use `context-check.py --depths 60000`. `--replace` explicitly replaces only the named container after preflight. `dry-run` prints the command without service changes. `runs/latest-launch.json` records effective arguments, artifact revision, image ID and full source hashes. Startups can take minutes for JIT; use fast local storage for PLE.

The original AI Scripts launcher integrates these as menu options 14/15, preserving its existing service name, port and bind addresses. Existing default selection is unchanged. This portable directory does not depend on that outer checkout.

## Optimization limits

The experts-only short-prompt graph sweep measured completion decode 56.6 / 93.9 / 125.5 / 135.0 tok/s for MTP0/1/2/3; chat favored MTP2 (90.3 versus 82.1 for MTP3). Broader INT4 increased MTP2 completion decode to 147.9 in the 16K tuning run and 146.0 in the final 128K run. Eager experts-only MTP0 reached only 19.3. Retained tuning receipts include effective launch metadata.

An 8192-token budget at utilization 0.94 lowered 8K completion TTFT to 4.886 s but failed the 119942-token retrieval with XPU OOM during top-k. It is rejected for 128K use. The selected 2048 / 0.92 preset passed that retrieval and both complete suites. FP8 KV was not validated. This is the best configuration tested, not an exhaustive search.
