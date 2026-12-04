# Saved EXL3 setup compared with Qwen4

The EXL3 configuration was collected from the stopped saved container on December 4, 2026. See its [full profile](../configs/qwen38-exl3-xpu/profile.json) and [owner evidence](../artifacts/b70-benchmarks/qwen38-exl3-current-20261204/README.md). The Qwen4 column describes the current broader-INT4 serving preset; earlier Qwen4 throughput and depth runs had prefix caching disabled.

| Item | Saved EXL3 daily driver | Current Qwen4 preset | Follow-up |
|---|---|---|---|
| Checkpoint | Qwen3.8-27B EXL3, 4 bpw main linears / 6 bpw head | Qwen4-35B-A3B GPTQ INT4, BF16 head/MTP, FP8 PLE | Different architectures and quantization kernels; no drop-in EXL3 conversion validated on B70 |
| Prefix caching | Enabled | **Enabled by default**, live repeat-prompt hit check passed | Restored parity; older benchmark receipts stay cache-off |
| Context ceiling | **262,144** | **131,072** | Qwen4 generation tested at 120,000 actual prompt tokens; 256K remains unvalidated |
| KV precision | **FP8** | **BF16** | FP8 KV is a worthwhile Qwen4 capacity experiment; not validated in this XPU port |
| Speculation | MTP3, pruned draft head: 512/1,940 padded vocabulary blocks; full-vocabulary target verification | Native Qwen4 MTP2, shared index selection | EXL3 pruning was confirmed loaded in retained logs; Qwen4 has a different implementation |
| Scheduler capacity | 16 sequences / 4,096 batched tokens | 4 sequences / 2,048 batched tokens | Higher Qwen4 budget previously caused near-120K OOM; keep the passing default until retested |
| GPU reservation | 0.93 | 0.92 | Current values are measured setup choices, not portable optima |
| GDN cache | `align`, exact-block plugin control | Qwen4 runtime-managed state | Plugin-specific implementation; do not copy environment names |
| Graphs | XPU decode graphs, explicit capture sizes | XPU graphs | Both enabled; their runtime versions differ |
| Prefill | EXL3 INT8 linears, oneDNN attention | XPU INT4 linears / MoE, sparse attention / GDN paths | EXL3 flags do not activate equivalent Qwen4 kernels; Qwen4 long-prompt prefill needs separate tuning |
| Input modes | Image/video configured | **Text only** (`--language-model-only`) | Vision support is a separate unvalidated capability in the current port |
| Tools / reasoning | `qwen3_coder` / `qwen3` | `qwen4` / `qwen4`, thinking defaults off | Keep model-specific parsers; choose thinking mode per workload |
| API | `qwen3.8-27b-exl3`, saved direct port 8080; gateway alias `qwen38` | `qwen4`, direct port **8000** | Read-only gateway inspection confirms the EXL3 route; no Qwen4 route is configured yet |
| Host-backed model data | Dense EXL3 model, no Qwen4 PLE | Disk-backed FP8 PLE; expert and attention weights on GPU | This is PLE placement, not expert offload; host RAM/page-cache and disk state can affect performance |

Prefix caching was the immediately applicable missing serving setting. It is now enabled in all Qwen4 profiles. The [functional receipt](../artifacts/b70-benchmarks/qwen4-serving-20261204/README.md) records actual cache-hit counters. The full suite has not been rerun with caching enabled, and its earlier numbers retain their original configuration.

FP8 KV and a larger context ceiling are the main capacity experiments suggested by EXL3. They require their own startup, correctness, near-limit memory and decode-at-depth checks before adoption. Increasing scheduler capacity, turning on vision, or importing EXL3 kernel flags would change multiple independent constraints. No such changes were made as part of configuration collection.
