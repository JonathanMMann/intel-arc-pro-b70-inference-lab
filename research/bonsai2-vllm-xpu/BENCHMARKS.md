# Bonsai vLLM/XPU benchmarks

## Phase 1 policy

No performance claims are made yet. The first implementation deliberately
materializes fp32 weights and uses normal PyTorch matmul after the FWHT. It is
expected to be far slower and use far more memory than a fused implementation.

## Phase 2 load preflight (2026-09-19)

The isolated B70 probe reported 34,242,297,856 bytes total and only
4,988,088,320 bytes free. The production container `lsv` is actively serving
the existing Qwen GPTQ configuration and owns the remaining XPU allocation.
The 6.8 GiB Bonsai GGUF therefore must **not** be uploaded while that service is
running: even packed model bytes alone exceed currently free memory. No model
load, generation, or performance result has been recorded under this state.

After the user stopped `lsv`, a disposable B70 container uploaded all 851 GGUF
tensors in their native on-disk dtypes, with no PQ2_0 decode:

| measurement | bytes | GiB |
| --- | ---: | ---: |
| GGUF source tensors | 7,195,047,936 | 6.70 |
| PQ2_0 records (402 tensors) | 7,137,280,000 | 6.65 |
| F32 tensors (353) | 10,582,016 | 0.01 |
| F16 tensors (96) | 47,185,920 | 0.04 |
| XPU allocated after upload | 7,235,448,832 | 6.74 |
| XPU reserved after upload | 7,719,616,512 | 7.19 |
| XPU free after upload | 25,344,913,408 | 23.60 |

This is a packed-storage audit only, not a vLLM model-load or throughput
benchmark. It proves the model can remain within B70 VRAM when its PQ2_0 bytes
are not permanently expanded.

## Phase 2 correctness-first baseline (2026-09-19)

The isolated out-of-tree `bonsai_gguf` vLLM server successfully constructed and
loaded the complete Qwen3.5 Bonsai model on B70. vLLM reported 6.82 GiB model
weights loaded in roughly 16--17 seconds. Its startup memory accounting
reported 9.45 GiB consumed by weights/non-torch allocations, 15.22 GiB peak
activation memory, and a 3.2 GiB KV-cache allocation at 0.92 utilization
(`max_model_len=1024`, 13,198 cache tokens). The packed tensor audit above
remains the authoritative confirmation that no PQ2_0 parameter was permanently
expanded.

The out-of-tree GDN reference recurrence is now enabled for Bonsai-tagged GDN
layers only.  With raw prompt `The capital of France is`, temperature 0, and
one generated token, both Prism and vLLM return ` Paris`.  The 16-token vLLM
run remained finite and returned ` Paris, the, the, the, the, the, the, the,`.

| case | prompt tokens | completion | wall time | cold prefill rate |
| --- | ---: | ---: | ---: | ---: |
| raw correctness prompt | 5 | 1 | 1.54 s | 3.25 tok/s |
| cold prefill | 512 | 1 | 8.61 s | 59.5 tok/s |
| cold prefill | 2,048 | 1 | 25.90 s | 79.1 tok/s |
| cold prefill | 8,191 | 1 | 72.00 s | 113.8 tok/s |

The 5+16-token run took 22.08 s end-to-end; this slow PyTorch reference path
is deliberately not an optimization target. GPU utilization was not available
from the current container runtime. A CPU-only Prism build could not load the
model in the remaining host memory while vLLM was resident, so the multi-token
Prism comparison remains a follow-up validation; no claim of an unmeasured
full-sequence Prism match is made.

The largest individual reference operation, `output.weight` (248,320 × 5,120),
was also executed on B70 directly from its real flat GGUF row layout. It
returned finite fp32 logits of shape `[1, 248320]`. After the call, 338,728,960
bytes remained allocated for the packed head, while XPU reserved 16,934,502,400
bytes for the transient decoder/matmul workspace. This is still not a
throughput measurement; it is an upper-bound warning for the slow reference
path and confirms no decoded head was retained as a parameter.

## Correctness gate

Before recording throughput, all of the following must pass in the isolated
environment:

```bash
python -m pytest -q
```

| check | required tolerance | status in this checkout |
| --- | --- | --- |
| PQ2_0 unpack vs Prism `dequantize_row_pq2_0` | exact fp32 equality | implemented |
| PTQ1_0 unpack vs Prism `dequantize_row_ptq1_0` | exact fp32 equality | implemented |
| signed normalized FWHT + linear vs Prism decoded W | atol 2e-6, rtol 0 | implemented |
| XPU fallback vs CPU fallback | atol/rtol 1e-4 | implemented; requires XPU runtime |

## Measurement template after the gate passes

Record these separately; do not compare them with the user's production GPTQ
results until model quality and generation parity have been established.

| device | format | shape (M,N,K) | prefill/decode | ms | tokens/s | peak XPU memory | commit |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| Arc Pro B70 | PQ2_0 reference | | | | | | |
| Arc Pro B70 | PTQ1_0 reference | | | | | | |

The future optimized baseline should use the same packed bytes, metadata, and
test vectors as this reference implementation. It must not silently convert
the model to GPTQ/Q2_0 or omit the activation rotation.

## Phase 3 direct packed baseline (superseded by the tiled path)

The first isolated SYCL operator reads the 34-byte PQ2_0 records directly and
never creates a decoded-weight tensor. It is correct for BF16 `M=1` and
`M=128` oracle cases, but is only a decode baseline: it uses one work-item per
output and has not yet introduced subgroup/tile accumulation for prefill.

| M | native packed ms | full reference ms | result |
| ---: | ---: | ---: | --- |
| 1 | 0.181 | 1.458 | 8.0x faster |
| 128 | 3.772 | 1.607 | slower; needs tiled kernel |
| 512 | 14.779 | 2.647 | slower; needs tiled kernel |
| 2048 | 66.886 | 7.579 | slower; needs tiled kernel |

These are warmed, synchronized B70 timings for a representative 5120 x 5120
PQ2_0 linear, with the reference including dequantization on every iteration.
The 248320 x 5120 output head ran packed at M=1 in 180.7 ms and allocated only
its 496,640-byte BF16 output; peak allocation was 338.2 MB. It was not compared
to the pathological reference head again because that path had already reserved
about 15.8 GiB of transient workspace in Phase 2.

## Phase 3 Xe2 DPAS staged-record prefill (2026-09-19)

The current out-of-tree native operator remains packed: two 16-lane Xe2
subgroups own one 16x16 output tile.  For each output-column tile, each of its
16 PQ2_0 rows is read once as a 34-byte K=128 record, expanded only into a
transient 128x16 BF16 SLM tile, then reused by eight K=16 `joint_matrix` DPAS
operations. There is no global decoded-weight tensor, INT4 repacking, or
persistent expanded allocation. The operator selects this route by default
for aligned BF16 prefill and falls back to the proven scalar packed path for
decode and shapes not divisible by the 16x16 tile.

The B70 correctness fixture covers required M=1, 128, 512, and 2048 cases,
plus M=8 to exercise the unaligned scalar fallback. It compares the BF16
operator output with the FP32 dequantization oracle after its required final
BF16 rounding: `atol=0.5, rtol=1e-2`. All cases passed. The tolerance reflects
one BF16-scale/tile accumulation unit; it is not a claim of bitwise FP32
equality.

| M | staged packed DPAS ms | reference dequant+GEMM ms | peak temporary bytes |
| ---: | ---: | ---: | ---: |
| 1 | 0.377 | 1.680 | 6,983,680 |
| 128 | 1.256 | 1.327 | 9,584,640 |
| 512 | 2.240 | 2.216 | 17,448,960 |
| 2048 | 9.027 | 6.071 | 48,906,240 |

The staged-record DPAS schedule is 5.7x faster at M=512 and 5.8x at M=2048
than the prior scalar packed prefill mapping, and matches the expanded
reference at M=128/512 on this fixture; M=2048 is still 1.49x slower than that
reference. A later repeat while an isolated full model was resident measured
0.654/3.960/8.079/23.157 ms respectively (and 9.183/6.685/12.328/15.290 ms
for reference), so this microbenchmark is sensitive to concurrent XPU load.
The staged path is selected for aligned BF16 prefill in the integrated native
operator; the scalar packed mapping remains the intentional correctness path
for unaligned batches and decode.

The separate packed output-head traversal benchmark (M=1, N=248,320,
K=5,120) completed in 2.213 ms with a valid 34-byte-record allocation (FP16
scale 1.0, packed zero codes).  It produced a 496,640-byte BF16 output and
reported 338,222,080 bytes peak XPU allocation.  This is a packed traversal
measurement only; it deliberately does not construct the impossible FP32 head.

After staging each entire K=128 record only once, the isolated native vLLM
server completed a deterministic 8,191-token prompt (`" r"` repeated,
temperature 0, one output token) in **48.669 s**, or **168.3 prompt tok/s**,
and emitted ` r`. That request was useful as an integration result but later
inspection showed nonzero prefix-cache history, so it is not used as the cold
prefill baseline below. It remains an end-to-end server wall-clock result that
includes scheduling, FWHT, GDN, attention, and the packed output head.

The same isolated server then ran cache-salted, distinct-token cold requests
one at a time (temperature 0, one generated token). The short 512-token
request has disproportionate fixed vLLM, GDN, and output-head overhead; do not
extrapolate its rate to long prefill.

| prompt tokens | wall time | cold prompt rate | deterministic output |
| ---: | ---: | ---: | --- |
| 512 | 15.328 s | 33.4 tok/s | ` s` |
| 2,048 | 66.193 s | 30.9 tok/s | ` t` |
| 8,191 | 267.436 s | 30.6 tok/s | ` u` |

For the raw five-token correctness prompt, a one-token native request took
279 ms end-to-end and produced token ID `11751` (` Paris`), matching Prism's
known-good result. A subsequent deterministic 16-token request returned token
IDs `[11751, 11, 279, 11, 279, 11, 279, 11, 279, 11, 279, 11, 279, 11, 279,
11]` and text ` Paris, the, the, the, the, the, the, the,` in 2.802 s. That is
5.71 aggregate completion tok/s; subtracting the separately measured first
token request gives an approximate 6.32 tok/s incremental single-stream
decode rate. GPU/CPU utilization was not exposed by this container runtime.

## Phase 4 decode optimization (2026-09-19, in progress)

The original packed decode kernel assigned one work-item to each output and
therefore traversed all 5,120 K values serially. The output head is especially
pathological at `M=1, N=248320`. The accepted subgroup reduction keeps every
34-byte record packed, distributes records across 16 Xe2 lanes, and reduces
FP32 partials. It passed the B70 native oracle suite.

| operation | before | after | result |
| --- | ---: | ---: | --- |
| packed output head, M=1 N=248320 K=5120 | 180.7 ms full-model trace | 2.72 ms full-model trace; 4.00 ms isolated | 45x--66x faster |
| raw prompt, 16 deterministic tokens | 2.802 s | 2.572 s | identical token IDs/text |

The modest end-to-end decode gain correctly reflects the profile: after the
head is fixed, recurrent GDN and the many remaining packed M=1 projections
dominate. The rejected stock/cyclic GDN experiments are not included as
benchmark improvements because they failed the first-token correctness gate.

## Phase 4 GDN adapter investigation (2026-09-20, rejected)

The stock XPU GDN kernel implements grouped GQA (`value_head // ratio`), while
Bonsai Qwen3.5 uses cyclic GQA (`value_head % num_key_heads`).  A corrected
out-of-tree adapter was able to permute the transient V/Z and beta/alpha axes,
the small convolution and recurrence parameter axes, and the cache handoff.
Its native-prefill/reference-decode hybrid passed the full deterministic
16-token oracle exactly:

` Paris, the, the, the, the, the, the, the,`

It is nevertheless rejected as an optimization.  The two isolated cold
512-token prefill runs were 23.601 s and 23.942 s (21.7 and 21.4 tok/s), worse
than the accepted 15.328--15.798 s reference-GDN baseline.  The cache-order
handoff and the stock kernel's launch behavior outweigh its recurrence gain at
this stage.  These measurements are retained as negative results, not adopted
throughput claims.

An attempt to build a four-site cyclic-head correction directly into a
disposable copy of `vllm-xpu-kernels` was also rejected for the development
environment: even `cmake --build build/temp -j1 --target _xpu_C` pulls the
large grouped-GEMM/attention dependency graph and was OOM-killed (container
exit 137).  No installed vLLM package, production environment, or host GPU
runtime was modified.

## Phase 4 standalone GDN recurrence (2026-09-20, correctness only)

A compact out-of-tree SYCL operator was then added to the existing Bonsai
extension. It owns one FP32 state row per work-item and performs the same
decay, state update, and readout arithmetic as the Python oracle; the B70
unit oracle passed for both output and final state. Real vLLM with
`BONSAI_NATIVE_GDN=1` produced the complete deterministic 16-token sequence
exactly, in 2.645 s.

It is **not** an accepted speedup. A cache-cold 512-token real-server run took
25.988 s (19.7 prompt tok/s), below the reference baseline. The one-workgroup-
per-head mapping does not expose enough parallelism for long sequences. It is
kept disabled by default as a correctness/algorithmic reference for a
future tiled state-update kernel, and is not included in final throughput.

A follow-up subgroup version split each state row across 16 Xe2 lanes and
preserved the same B70 state/output oracle and 16-token real-vLLM output. It
reduced that 16-token run to 2.560 s, but its 512-token prefill was still
25.320 s (20.2 prompt tok/s). It is likewise rejected for production prefill:
parallelizing a row dot product alone cannot overcome the time-serial state
transition schedule.

## Phase 4 loader-mapped tiled GDN (2026-09-20, provisional)

This experiment preserved packed PQ2 QKVZ weights and used a native packed-row
map to put V/Z into Xe2's grouped-head order without materializing a reordered
weight matrix.  A first attempt incorrectly assumed beta/alpha used the same
packed linear method.  A layer-0 capture proved QKVZ was bit-identical to the
known-good transient adapter while BA was not; BA is an ordinary F32 merged
linear.  Applying only its 96-element activation permutation fixed the issue.

The corrected real-vLLM path passed the deterministic 16-token sequence
exactly.  The historical 15.328 s baseline used a different cache/scheduler
configuration and is not a valid A/B comparison.  Under an identical bounded
one-stream harness (4 GiB KV, `max_num_seqs=1`, 1024 scheduled tokens), the
512-token one-output reference request was 19.640 s, while loader-mapped tiled
GDN completed in **18.033 s** (**28.4 prompt tok/s**): an 8.2% end-to-end
improvement.  At 2,048 tokens under the same harness, the reference was
**84.928 s** (**24.1 prompt tok/s**) and tiled GDN was **67.937 s** (**30.1
prompt tok/s**), a **20.0%** end-to-end improvement.  Both requests produced
the same deterministic one-token output ` t`; the tiled path separately passed
the full 16-token deterministic oracle.  At 8,191 tokens with the same 4 GiB
KV cache, chunked 1,024-token scheduling, and cold/JIT conditions, reference
was **352.687 s** (**23.2 prompt tok/s**) while tiled was **286.650 s**
(**28.6 prompt tok/s**): an **18.7%** wall-time reduction, with identical
output ` u`.  It remains opt-in pending repeatability, but the required
matched 512/2K/8K functional/performance gates are now positive.  The packed
row-map microtest passed on B70 for both M=5 and M=16, proving the mapping
operator itself is not the regression.

### Safe chunked 8K prefill validation (2026-09-20)

The first manual long-context attempt scheduled an 8,192-token warmup batch.
It remained CPU-bound in vLLM initialization for over nine minutes after model
load and was stopped before it could consume additional resources.  It is a
rejected harness configuration, not a model or XPU out-of-memory event.

The retry used the guarded one-stream container: 18 GiB host-memory/swap
cgroup, fixed 4 GiB KV cache, `max_model_len=9216`, and chunked
`max_num_batched_tokens=1024`.  It loaded the packed model in 17.079 s,
reported 28.72 GiB free XPU memory before the explicitly bounded KV allocation,
and initialized 49,834 KV tokens in 39.70 s.  The observed container peak was
below 7.7 GiB.  A cold deterministic 8,191-token, one-output request completed
with output ` u` in **286.650 s** (**28.6 prompt tok/s**).  The first request
also compiled `layer_norm_fwd_kernel` and `batch_memcpy_kernel`, so this is a
cold safe-harness measurement, not a steady-state optimization claim.

This establishes that 8K processing works without host or driver pressure.
Its matched reference run completed in 352.687 s (23.2 prompt tok/s), so the
tiled 286.650 s result is an 18.7% end-to-end improvement.  Repeatability is
still required before changing the default path.

### Decode attribution and rejected native-FWHT probe (2026-09-20)

An opt-in synchronized two-token trace of the five-token Prism oracle remained
correct (` Paris,`) and attributed cumulative work across the prefill and one
decode step as follows: GDN recurrence 96.96 ms, GDN QKVZ 86.36 ms, GDN output
projection/norm 68.44 ms, FWHT at K=5120 74.23 ms, and the output head 5.33
ms.  The latter confirms the accepted packed output-head subgroup kernel is no
longer the decode limiter.

A disposable local-memory SYCL FWHT candidate passed only a single 1024-wide
block but failed the B70 multi-block 5120-wide oracle.  It was removed without
being enabled in vLLM; no result from it is treated as a performance claim.

The persistent grouped-GDN decode candidate (`BONSAI_USE_TILED_CYCLIC_GDN=1`)
was also rejected.  Its 16-token request completed in 2.177 s but diverged at
token 2 (` Paris.` rather than the oracle's ` Paris,`).  The safe prefill-only
handoff remains the only correct tiled-GDN configuration.

A layer-0 M=1 state audit then established the boundary precisely.  After
prefill, handoff and persistent grouped paths had bit-identical QKVZ, BA,
core, recurrent state, and convolution cache.  On the following decode,
QKVZ/BA still matched exactly after the documented head permutation, but the
stock XPU core diverged (core max abs 0.892; recurrent-state max abs 14.207).
Therefore this is a semantic mismatch in the stock Xe2 decode-core transition,
not a packed-row map or simple cache-axis error.  Persistent stock-GDN decode
cannot be adopted without fixing that upstream kernel path.

### Accepted K=5120 native FWHT decode path (2026-09-20)

The 5120-wide activation FWHT was the largest non-GDN decode cost.  The
accepted native operator owns all five 1024-wide FWHT blocks for one activation
row in a single Xe2 workgroup and uses a transient 1024-FP32 local tile.  It
does not access, expand, or cache model weights.  B70 oracles passed for M=1
and M=5 against the PyTorch FWHT reference.  With `BONSAI_NATIVE_FWHT=1`, the
real vLLM 16-token Prism oracle remained exact and improved from 2.572 s to
**2.431 s** (5.5%; approximately 6.77 aggregate completion tok/s).  Grouped
GDN's distinct 6144-wide transform deliberately remains on the reference path.

With both accepted paths enabled (native K=5120 FWHT plus loader-mapped tiled
prefill), a bounded cold 512-token/one-output server request completed in
**14.535 s** (**35.2 prompt tok/s**) with finite output and no memory error.
The generated token was a stop token for this synthetic repeated-`s` prompt,
so this is retained as a prefill measurement rather than a text-parity claim.
A corresponding 2,048-token cold run returned the expected ` t` in 69.133 s
(29.6 prompt tok/s).  It includes first-use `layer_norm`/`batch_memcpy` JIT and
is within run-to-run noise of the earlier 67.937 s tiled result; it is a
correctness/robustness validation, not claimed as an additional FWHT speedup.
The corresponding 8,191-token cold run returned the expected ` u` in 284.709
s (28.8 prompt tok/s), versus the earlier 286.650 s tiled-only cold run.  This
small difference is within long-run/JIT variance; it verifies native-FWHT
correctness and bounded long-context operation rather than establishing a
separate 8K speedup claim.

### Accepted K=6144 grouped-GDN FWHT (2026-09-20)

The same one-workgroup-per-row design was added for GDN's 6144-wide grouped
activation transform, preserving the reference `[rep, key_head, head_dim]`
reorder before applying the six 1024-wide blocks.  M=1 and M=5 B70 oracles
passed.  The complete real-vLLM 16-token Prism sequence remained exact and
completed in **2.239 s**, versus 2.431 s with only K=5120 native FWHT and
2.572 s before either native FWHT path (7.9% and 13.0% reductions,
respectively).

### Accepted decode-only local-vector cyclic GDN recurrence (2026-09-20)

The prior native subgroup recurrence reread the same 128-element normalized
key and query vectors for every one of a head's 128 state rows.
`gdn_recurrence_local` stages exactly those two vectors (1 KiB total) in Xe2
local memory once per head/token. State remains the existing FP32
`[head,128,128]` tensor, and the arithmetic and cyclic Qwen3.5 head mapping
are unchanged.

Both output and final-state FP32 B70 oracles pass. Real vLLM passed the full
16-token Prism oracle and a deterministic 2,048-token prefill returned the
expected ` t`. Isolated recurrence timing improved by 1.17x at M=1 and 1.18x
at M=128. For a warmed, prefix-cached real-vLLM single-stream decode of the
same 16 completion tokens, five reference samples averaged **1,804 ms**
(`1856, 1788, 1792, 1789, 1794`) and five local-staged samples averaged
**1,669 ms** (`1670, 1674, 1669, 1665, 1667`): a **7.5%** full-model decode
reduction with exact text parity.

The operator is deliberately enabled only for `tokens == 1`. Earlier native
recurrence variants were substantially slower for full prefills; prefill
therefore continues to use the accepted loader-mapped tiled-GDN route. This
preserves its measured 512/2K/8K behavior while taking the verified decode
win.

### Rejected eight-subgroup PQ2 decode workgroup (2026-09-20)

A correctness-preserving launch experiment bundled eight independent
16-lane output-column subgroups into one 128-thread Xe2 workgroup to reduce
the workgroup count. All 16 B70 native tests passed, but it regressed the
critical `M=1, N=34816, K=5120` packed projection to **1.121 ms**, versus
approximately **0.404 ms/call** in the synchronized accepted-path trace. The
output-head microbenchmark was 3.271 ms and did not compensate for the GDN
projection regression. The source was restored before any full-model run;
the accepted single-subgroup M=1 launch remains in use.

### Rejected two-subgroup PQ2 decode workgroup (2026-09-20)

A narrower follow-up kept two independent 16-lane output columns in one
32-thread workgroup for only the `N=34,816,K=5,120` row-map-free projection.
It was bit-identical to the accepted direct kernel. The original full-model
startup failure was traced to a wrapper bug: this post-FWHT layer is FP32, but
the first candidate wrapper accepted only BF16. The corrected FP32 operator
passed its oracle and measured **1.352/0.642 ms** direct/two-subgroup in the
representative isolated B70 fixture.

The corrected retained, 18 GiB-capped vLLM server reached readiness and
preserved the complete 16-token Prism text. Its warmed completion times were
1.700, 1.659, 1.659, 1.657, and 1.659 s (mean **1.667 s**), within noise of
the accepted 1.669 s baseline. It therefore has no measurable end-to-end win
and was removed. The accepted one-subgroup decoder remains the production
path.

### Rejected native GDN decode convolution (2026-09-20)

A channel-parallel SYCL implementation fused the four-tap depthwise decode
convolution, SiLU, and in-place three-token BF16 cache update. It passed the
standalone cache/output oracle and measured **0.006 ms** versus **0.082 ms**
for the isolated reference sequence (13.5x). It also preserved the full
16-token Prism output. However, five warmed full-model decode samples averaged
**1,681 ms** (`1728, 1665, 1673, 1673, 1668`), slightly slower than the
accepted local-recurrence path's **1,669 ms** average. The candidate was
removed rather than enabled: the isolated gain is hidden by full-model launch
and scheduling costs.

### Rejected forced PQ2 record unrolling (2026-09-20)

Forcing compiler unrolling of the fixed 32-byte decoder loop did not improve
the B70 M=1 kernel: `N=34816,K=5120` moved from **0.999 ms** to **1.019 ms**.
The output-head fixture changed from 3.348 to 3.317 ms, within noise and not
enough to offset the primary regression. The pragma was removed.

### Rejected padded-DPAS decode (2026-09-20)

Padding a single decode row to M=16 and reusing the existing packed DPAS
prefill kernel looked promising in separate runs, but an apples-to-apples B70
comparison disproved it. Direct M=1 versus padded-DPAS (ms) was: N=5120
0.128/0.218, N=14336 0.256/0.479, N=16384 0.224/0.379, and N=34816
0.402/0.622. The 16x redundant output work overwhelms DPAS throughput at
decode; no dispatch change was made.

### Rejected XPU graph/compile runtime (2026-09-20)

An isolated single-GPU run removed `--enforce-eager` and enabled
`VLLM_XPU_ENABLE_XPU_GRAPH=1`. vLLM entered compile mode with full/piecewise
XPU graph capture sizes 1 and 2, but engine-core initialization failed before
the model could serve a request. The initial blockers were repaired locally by
loading the native library before model execution and adding symbolic Meta
kernels for every Bonsai custom op.  This allowed a B70 server to complete AOT
compilation, piecewise capture sizes 1 and 2, and full decode capture size 1
within a 4.46 GiB/18 GiB host cgroup.

It is nevertheless rejected for production: a deterministic 16-token request
for `The capital of France is` produced ` of OF OF ...` under graph mode,
where the established Prism/eager oracle is ` Paris, the, the, ...`. The
incorrect graph server was stopped immediately. Its 0.958 s request time is
not a valid performance result. Eager mode remains required for the
out-of-tree Bonsai integration.

### Rejected compile-only vLLM mode (2026-09-20)

To distinguish graph replay from compiler behavior, an isolated B70 server
used `CompilationMode.VLLM_COMPILE=3` with `cudagraph_mode=NONE`. It completed
the same AOT compile and warmup without capturing any XPU graph, but the
identical deterministic request again produced ` of OF OF ...` rather than
the Prism/eager ` Paris, the, the, ...` sequence. Its 1.018 s request time is
therefore invalid and not compared with eager performance. The container was
stopped. This proves that Inductor-compiled execution around the current
out-of-tree SYCL custom operations is itself not correctness-safe; the
production Bonsai launcher must remain eager-only.

Follow-up B70 microdiagnostics showed the packed PQ2+FWHT bundle is exactly
equal eager versus `torch.compile` (finite valid PQ2 blocks, maximum absolute
difference 0), and the mutable native GDN recurrence likewise has zero output
and state difference. Thus the full-model compiled divergence is attributed to
the Python-level cyclic-GDN/forward-context integration, rather than PQ2,
FWHT, or the recurrence operator in isolation. This also rules out the XPU
top-k fallback as the deterministic decode bottleneck: vLLM exits to greedy
argmax before random sampling when temperature is zero.

### Rejected cached FP32 GDN parameters (2026-09-20)

Caching each layer's small, immutable FP32 convolution, normalization, and
recurrence parameters removed repeated casts without expanding PQ2 weights.
It preserved the full deterministic Prism sequence, but five warmed
16-token completions were 1.705, 1.660, 1.658, 1.661, and 1.660 s (mean
**1.669 s**), indistinguishable from the accepted 1.669 s baseline. The
candidate was removed rather than retained as complexity without a measurable
full-model benefit.

### Rejected fused cyclic GDN decode core (2026-09-20)

An opt-in Xe2 decode core fused direct BF16 cache access, the four-tap GDN
convolution, cyclic Q/K normalization, and the recurrence into one launch per
value head. It did not expand PQ2 weights or introduce model-scale temporary
storage. The standalone state/cache oracle passed within one BF16 ULP, and a
guarded real-vLLM run generated the exact 16-token Prism sequence ` Paris,
the, the, the, the, the, the, the,`.

Its five warmed 16-token request times were 1.704, 1.680, 1.667, 1.664, and
1.658 s (mean **1.675 s**), compared with the accepted **1.669 s** baseline.
The small apparent micro-level launch reduction did not create a measurable
model-level win, so the native operator, dispatch, and test were removed.

### Rejected direct BF16-state GDN cache update (2026-09-20)

A decode-only native recurrence variant consumed the vLLM BF16 GDN state cache
directly, performed the existing FP32 recurrence, and wrote BF16 state back in
place. It avoided the accepted path's per-layer BF16-to-FP32 state conversion
and its temporary FP32 state tensor, without touching packed PQ2 weights. The
standalone cache/output check matched the accepted recurrence after its normal
BF16 state rounding; its isolated B70 time fell from **0.2850 ms** to
**0.1537 ms** (1.85x). It also preserved the full deterministic Prism text.

That microbenchmark did not carry through to the model: five warmed 16-token
completions were 1.707, 1.656, 1.659, 1.658, and 1.661 s (mean **1.668 s**),
within noise of the accepted 1.669 s baseline. The direct-cache operator and
its dispatch were removed rather than retaining an unmeasurable full-model
change.

### Rejected fused GDN decode normalization (2026-09-20)

A one-workgroup-per-head local-memory fused RMS-normalization/SiLU candidate
was stopped at the standalone B70 oracle: 6,142 of 6,144 FP32 elements
diverged, with maximum absolute error 5.484. It was removed before a vLLM
run. A distinct one-subgroup-per-head, eight-elements-per-lane reduction had
the identical failure after replacing `rsqrt` with explicit `1/sqrt`; it was
also removed. The existing PyTorch normalization remains the correctness path.

### Current default-path 512-token refresh (2026-09-20)

After the accepted decode-only local-vector GDN change, the guarded
9,216-context server (4 GiB fixed KV cache, one sequence, 1,024-token chunk
limit) completed a fresh 512-token/one-output request in **14.566 s**
(**35.2 prompt tok/s**), with a finite stop output and no memory error. This
matches the earlier 14.535 s result within noise. The native recurrence is
decode-only, so this is expected to retain the validated tiled-GDN prefill
behavior; the historical fully captured 2K and 8K results remain the current
long-context reference measurements.

### Accepted K=17408 MLP FWHT (2026-09-20)

The remaining standard Bonsai transform is the 17,408-wide MLP gate/up input.
It consists of 17 independent 1,024-element transforms.  `fwht_17408_xpu`
uses the same bounded Xe2 design as the accepted 5,120- and 6,144-wide paths:
one 256-thread workgroup owns one activation row, serially reuses a single
1,024-FP32 local-memory tile, and writes the final result directly.  It has no
model-weight allocation or global full-width staging buffer.

On the physical B70, reference comparisons passed for M=1 and M=5.  Isolated
post-warmup timing (milliseconds per call; FP32 input) was:

| M | native | PyTorch reference | speedup |
|---:|---:|---:|---:|
| 1 | 0.084 | 0.203 | 2.41x |
| 128 | 0.054 | 0.782 | 14.56x |
| 512 | 0.188 | 5.061 | 26.95x |

The real constrained vLLM 16-token Prism oracle remained exactly ` Paris, the,
the, the, the, the, the, the,` after enabling this dispatch.  This establishes
the full-model correctness gate; a separate full prefill/decode timing is
still needed before attributing an end-to-end speedup to this individual
change.

### Refreshed accepted-path decode attribution (2026-09-21)

A fresh guarded B70 server (6.83 GiB packed model, 4 GiB fixed KV, eager
mode) produced the exact 16-token Prism completion ` Paris, the, the, ...`.
An explicitly enabled synchronized trace is attribution only—not a throughput
benchmark—because every measured operation waits for XPU completion. Across
the request it recorded:

| operation | cumulative time | calls | mean/call |
|---|---:|---:|---:|
| packed PQ2 linear | 1.108 s | 4,112 | 0.269 ms |
| GDN QKVZ projection | 0.303 s | 720 | 0.421 ms |
| GDN norm/output projection | 0.291 s | 720 | 0.404 ms |
| GDN 6144 FWHT | 0.111 s | 1,024 | 0.108 ms |
| ordinary 5120 FWHT | 0.100 s | 2,064 | 0.049 ms |
| GDN convolution | 0.084 s | 720 | 0.117 ms |
| MLP 17408 FWHT | 0.075 s | 1,024 | 0.073 ms |
| GDN recurrence | 0.053 s | 720 | 0.074 ms |

This reaffirms that broad packed-linear launch/dispatch behavior dominates
aggregate decode time. The server was stopped after the trace; host memory
remained healthy.

### Shape-resolved accepted decode attribution (2026-09-21)

The same accepted eager native-PQ2 path was repeated inside the tightened
12 GiB host cgroup (6.83 GiB packed XPU model, 4 GiB fixed KV cache,
128-token scheduler budget).  It again generated the exact Prism completion
` Paris, the, the, the, the, the, the, the,`.  This is synchronized
attribution rather than throughput timing.  Splitting the packed-linear label
by logical shape shows that the output head is no longer the main decode cost:

| packed PQ2 shape | cumulative time | calls | mean/call |
|---|---:|---:|---:|
| M=1, N=34,816, K=5,120 | 0.388 s | 960 | 0.404 ms |
| M=1, N=5,120, K=17,408 | 0.230 s | 960 | 0.240 ms |
| M=1, N=16,384, K=5,120 | 0.149 s | 720 | 0.206 ms |
| M=1, N=5,120, K=6,144 | 0.100 s | 960 | 0.104 ms |
| M=1, N=14,336, K=5,120 | 0.044 s | 240 | 0.185 ms |
| M=1, N=248,320, K=5,120 (output head) | 0.043 s | 16 | 2.659 ms |

The 34,816x5,120 gate/up projection and 5,120x17,408 down projection each
occur 60 times per generated token and are the only sensible next packed-PQ2
decode targets.  The output head is expensive per call but occurs once per
token, so resurrecting its previously rejected BF16-output micro-optimization
is not expected to materially improve full-model decode.

### Accepted paired-code PQ2 decode unpacking (2026-09-21)

The accepted one-subgroup B70 decode geometry originally read the 32-byte
PQ2 code payload one byte at a time.  Every 34-byte record is naturally
two-byte aligned after its FP16 scale, so the selected implementation reads
the code stream as sixteen `uint16` pairs and decodes the same eight 2-bit
values per pair.  It preserves the on-device 34-byte record, FP32
accumulation, output rounding, and all prefill dispatches; it allocates no
expanded or repacked weight representation.  The old byte loader remains
available only as `BONSAI_PQ2_DECODE_DIRECT_BYTES=1` for diagnosis.

Physical B70 isolated FP32 M=1 measurements showed:

| shape | direct-byte | paired-code | change |
|---|---:|---:|---:|
| N=34,816, K=5,120 | 0.879 ms | 0.733 ms | 16.6% faster |
| N=5,120, K=17,408 | 0.206 ms | 0.187 ms | 9.2% faster |

Both paths were then measured through separate, otherwise identical real
vLLM servers: 12 GiB host cgroup, 4 GiB fixed KV cache, 128-token scheduling
budget, native FWHT/local-GDN/tiled-GDN enabled, one warmup, then five
temperature-zero 16-token completions for `The capital of France is`.
Every candidate and control completion exactly matched the Prism oracle.

| path | five request times (s) | mean (s) | 16-token completion rate |
|---|---|---:|---:|
| direct-byte control | 1.674, 1.671, 1.671, 1.671, 1.672 | 1.672 | 9.57 tok/s |
| paired-code default | 1.617, 1.617, 1.621, 1.619, 1.619 | 1.618 | 9.89 tok/s |

This is a **3.2%** matched full-model decode reduction.  The candidate passed
all 17 native PQ2/FWHT/GDN B70 tests before being selected as the default.

### 512-token prefill attribution and rejected paired-DPAS unpacking (2026-09-21)

An exact 512-token (`" hello" * 512`) real-vLLM request was traced in the
12 GiB-capped accepted runtime with 128-token chunking.  The trace is
synchronized attribution, not wall-clock throughput.  Its key totals were:

| operation | cumulative time | calls |
|---|---:|---:|
| M=128, N=34,816, K=5,120 packed PQ2 | 3.672 s | 192 |
| M=128, N=5,120, K=17,408 packed PQ2 | 2.336 s | 192 |
| M=128, N=16,384, K=5,120 packed PQ2 | 1.323 s | 144 |
| tiled GDN QKVZ projection | 1.820 s | 240 |
| tiled GDN norm/output projection | 0.828 s | 240 |
| tiled GDN core | 0.203 s | 240 |

This identifies packed DPAS projection expansion—not the already rejected GDN
experiments—as the primary prefill target.  A paired-`uint16` version of the
transient per-record DPAS SLM expansion passed all 17 native B70 tests and
improved isolated M=128 measurements: 4.938→4.275 ms for 34,816x5,120 and
3.074→2.566 ms for 5,120x17,408.  It was nevertheless rejected and removed:
matched full vLLM 512-token requests were **11.900 s** paired versus
**11.804 s** direct-byte, with both producing the same deterministic
one-token output ` hello`.  No prefill dispatch changed, and the accepted
M=1 paired-code decode remains intact.

### Rejected N=32 Xe2 DPAS prefill tile (2026-09-21)

An opt-in 16x32 DPAS workgroup reused each A fragment across two adjacent
16-column DPAS accumulators and retained only a 10 KiB transient local-memory
workspace.  It compiled and passed all 17 native B70 tests, but isolated
M=128 results were mixed: the dominant 34,816x5,120 projection regressed
from **3.897 ms** to **4.254 ms** (9.2%), while 5,120x17,408 improved from
**2.438 ms** to **2.344 ms** (3.9%).  Because the regression affects the
largest traced prefill contributor, the candidate was removed before a
full-model run.  The accepted 16x16 DPAS path remains selected.

### Rejected M=32 Xe2 DPAS prefill tile (2026-09-21)

An opt-in four-subgroup 32x16 tile reused the same 128x16 transient SLM
weight expansion across twice as many activation rows.  It passed all 17 B70
native tests and improved isolated M=128 measurements substantially:
34,816x5,120 fell from **5.195 ms** to **3.119 ms**, and 5,120x17,408 fell
from **2.474 ms** to **1.972 ms**.  The required real-vLLM test nevertheless
completed the exact 512-token prompt in **11.856 s**, versus the matched
accepted M=16 control at **11.804 s**; both emitted ` hello`.  The candidate
was removed, not selected on microbenchmark evidence alone.

### Rejected M=8 DPAS decode tile (2026-09-21)

An M=8xN=16 DPAS decode prototype duplicated a BF16 activation fragment only
in local memory, reducing redundant decode work relative to the previously
rejected M=16 padding.  It compiled and passed the native suite, and its
BF16-only gate/up microbenchmark was faster.  Real Bonsai decode activations
for the repeated 34,816x5,120 projection are FP32 after FWHT, however.  The
FP32-gated variant required transient BF16 operand rounding and failed both
gates on B70: **1.805 ms** versus **0.682 ms** direct, with only **54.6%**
agreement after BF16 output rounding (mean absolute error 0.1230).  It was
removed before vLLM integration; the selected FP32 direct packed decode is
unchanged.

### Rejected direct BF16-output PQ2 decode (2026-09-21)

A native FP32-input/BF16-output variant matched the existing packed decode
followed by PyTorch's final BF16 rounding exactly. On the representative
34,816x5,120 projection it reduced the isolated sequence from **1.153 ms** to
**0.380 ms**. The guarded full model retained exact Prism text, but five warm
completions (1.698, 1.657, 1.656, 1.664, 1.657 s; mean **1.666 s**) were within
noise of the accepted 1.669 s baseline. The operator and dispatch were
removed rather than accepted without a measurable end-to-end win.

### Rejected partial compiled runtime around cyclic GDN (2026-09-21)

To isolate the known compiled-mode divergence, the cyclic Python GDN adapter
was marked Dynamo-disabled while the remainder of the model used vLLM compile
mode 3 with XPU graph capture explicitly disabled. The retained 18 GiB-capped
server failed during the startup profile before any request. Its exact error
was `torch._dynamo.exc.Unsupported: Skip calling torch.compiler.disable()`:
vLLM's AOT path requires a full graph and cannot resume around this graph
break. This is a compiler contract limitation, not a memory or XPU failure.
The opt-in code was removed; eager remains required.

### Real-runtime XPU attribution: representative ~2K prefill (2026-09-21)

An actual guarded vLLM request (2,048 repetitions of ` hello`, one generated
token, 3,072-token context, 1,024-token chunking) recorded **70.045 s** of
synchronized XPU time with vLLM's built-in Torch XPU profiler.

| Component | XPU time | Calls | Mean | Share |
|---|---:|---:|---:|---:|
| Native packed PQ2 prefill launch | 69.274 s | 768 | 90.20 ms | 98.90% |
| GDN attention core | 129.1 ms | 144 | 0.90 ms | 0.18% |
| FWHT 17,408 | 49.7 ms | 192 | 0.26 ms | 0.07% |
| FWHT 5,120 | 29.1 ms | 387 | 0.08 ms | 0.04% |
| Flash attention | 15.6 ms | 48 | 0.33 ms | 0.02% |
| Device-to-device copies | 1.5 ms | 1,014 | 0.001 ms | <0.01% |

The trace also recorded 19,145 kernel-launch API calls (0.507 s aggregate CPU
launch time), but launch overhead is not the prefill limiter: packed PQ2 alone
accounts for more than 98% of synchronized device time.

### Decode attribution and rejected direct Q8/MMQ port (2026-09-21)

The initial warmed comparison suggested that a generated token adds roughly
51 ms of packed-PQ2 work.  The following matched-control trace supersedes that
estimate and resolves the remaining attribution.

### Matched real-runtime decode accounting (2026-09-21)

Two fresh, otherwise identical, 12 GiB-capped eager servers (6.83 GiB packed
model, 4 GiB fixed KV cache, one sequence, 128-token scheduler budget, native
FWHT/local-GDN and vector-load packed decode enabled) were warmed once.  One
then profiled `The capital of France is` with one output token and the other
with two. Both used temperature zero and seed zero and produced the expected
` Paris` / ` Paris,` deterministic prefixes. The respective synchronized XPU
totals were 194.151 and 261.423 ms, so the complete additional generated-token
step is **67.272 ms**.

| Component (two-token minus one-token trace) | ms/token | share | additional calls | mean additional call |
|---|---:|---:|---:|---:|
| All native packed-PQ2 projections | 50.577 | 75.18% | 257 | 0.197 ms |
| Dtype/copy operations (`aten::copy_`) | 5.677 | 8.44% | 1,986 | 0.0029 ms |
| Native FWHT 17,408 | 2.547 | 3.79% | 64 | 0.040 ms |
| Native FWHT 5,120 | 1.293 | 1.92% | 129 | 0.010 ms |
| Native FWHT 6,144 | 0.703 | 1.05% | 48 | 0.015 ms |
| **Measured subtotal** | **60.797** | **90.37%** | — | — |
| Other GDN/attention/elementwise/dispatch variation | 6.475 | 9.63% | — | — |

The individual torch-profiler rows show no material positive incremental GDN
or attention cost at this five-token prompt (their small differences are
run-to-run timing noise); the step's 257 added PQ2 launches are therefore the
only credible high-impact target. The earlier shape-resolved synchronized
trace identifies their dominant repeated forms: 60 calls/token each to
34,816x5,120 (24.24 ms at 0.404 ms/call) and 5,120x17,408 (14.40 ms at
0.240 ms/call), followed by 45 calls/token to 16,384x5,120. The output head is
one call/token and is not the primary decode optimization target.

Prism's CUDA PQ2 path transiently quantizes activations into 32-element Q8_1
blocks, expands PQ2 symbols into VNNI/MMQ tiles, executes integer DP4A, then
applies Q8 and PQ2 scales. Arc B70 supports signed-int8 XMX DPAS through Intel
ESIMD but not the standard `joint_matrix` int8 abstraction. A direct per-output
tile ESIMD port was rejected before a model run: it measured **8.997 ms** on
34,816x5,120 versus **0.689 ms** selected packed FP32 decode and had ~1.0%
mean relative activation-quantization error. Its source and dispatch were
removed. A viable MMQ design must amortize VNNI reconstruction across a wider
tile; reusing the rejected per-workitem construction is prohibited.

### Rejected workgroup-staged ESIMD Q8/MMQ decode (2026-09-21)

A second architectural probe addressed the direct-port failure correctly at
the data-layout level: 16 work-items cooperatively expanded one N=16/K=32
packed-PQ2 tile into exactly 512 bytes of SLM VNNI storage, then one work-item
issued signed-int8 ESIMD XMX DPAS. Activations were quantized once per call to
transient Q8 blocks and per-32-element scales; there was no model-weight
expansion, repack, or persistent cache. The physical B70 oracle was finite
and had 0.70% mean relative error against FP32 packed decode, which is the
expected Q8 activation approximation.

It still failed the performance gate before any vLLM run. On M=1,
N=34,816,K=5,120—including transient Q8 quantization—the staged candidate
averaged **6.402 ms** versus **1.521 ms** for accepted direct packed decode
(4.2x slower). The source, registration, and dispatch were removed. The
reason is that a single DPAS consumer serializes each N=16 tile behind 16
producer work-items and two workgroup barriers for every K=32 slice; it does
not yet overlap/parallelize enough XMX work to repay expansion and scale
application. Do not retry that geometry unchanged.

### Accepted FP32 vector-load decode (2026-09-21)

The frequent decode path enters packed PQ2 after an FP32 FWHT. The selected
variant retains the same 34-byte PQ2 records, paired `uint16` code reads, and
FP32 accumulation, but loads each eight-element activation span as two
`sycl::vec<float, 4>` values. It is used only for M=1 FP32 activation calls;
BF16 and prefill dispatch are unchanged. On B70 it was bit-exact against the
accepted paired-code path for 34,816x5,120 and passed all 17 native tests.

The microbenchmark alternated control and candidate calls: 34,816x5,120 was
**1.478→1.369 ms**, the 248,320x5,120 output head was **2.636→2.486 ms**,
and 5,120x17,408 was effectively neutral (**0.348→0.352 ms**). The required
adjacent capped vLLM A/B generated the exact deterministic 16-token Prism
completion in every request. Excluding the cold first request, the candidate
averaged **1.603 s** over four requests versus **1.645 s** for the immediately
subsequent matched control: a **2.5%** full-model completion-latency
improvement. `BONSAI_PQ2_DECODE_VEC4=1` selects this narrow diagnostic path;
the subsequent guarded-launch verification promoted it to the default for the
isolated launcher (with `BONSAI_PQ2_DECODE_VEC4=0` retaining the adjacent
control). The defaulted 12 GiB-capped server loaded 6.83 GiB of packed model
weights and again returned the exact 16-token Prism completion
` Paris, the, the, the, the, the, the, the,`. It was stopped immediately
after the check.

### Rejected direct packed-U2 XMX decode (2026-09-21)

The oneAPI 2026.1 ESIMD XMX API was verified on the physical B70 for direct
U2×S8 DPAS: a 32-element Q8 activation by 16 packed U2 columns produced the
expected integer result. A register-only candidate then quantized the 32-wide
activation blocks transiently, used `dot(q, code) - sum(q)` to map PQ2 codes
`{0,1,2,3}` to weights `{-1,0,1,2}`, and applied the existing per-128 PQ2
scales after DPAS. It never expanded or repacked model weights.

The candidate was numerically finite (16×128 random packed oracle: mean
absolute error 0.0410, mean relative error 0.40%, expected Q8 error), but it
failed decisively at the dominant real shape. The bounded M=1, N=34,816,
K=5,120 packed probe measured **9.697 ms** versus **0.328 ms** for the
accepted direct FP32 path. Per-tile register VNNI assembly dominates; direct
U2 DPAS is therefore not a viable architecture without a hardware-supported
packed/VNNI load mechanism. It was not integrated into vLLM or a full-model
run.

### B70 bandwidth ceiling versus packed-PQ2 decode (2026-09-21)

Intel specifies **608 GB/s** of graphics memory bandwidth for Arc Pro B70.
A bounded isolated XPU copy probe on this machine allocated two 512 MiB
`uint8` buffers, warmed five D2D copies, then timed twenty synchronized
copies: **562.36 GB/s**. The host cgroup was 2 GiB; there was no model or
server process.

The accepted real-vLLM one-token attribution measures 50.577 ms in packed PQ2
projections. Dividing the 6.83 GiB packed model payload by that time gives
about **146 GB/s** equivalent payload rate (24% of specification and 26% of
the measured copy rate). The current decode gap is not explained by a general
VRAM bandwidth ceiling. Streaming the packed model once per token has a
11.96 ms ideal-copy lower bound (83.6 tok/s before non-linear work), so 60
tok/s requires an architecture that eliminates most scalar unpack, scale, and
scheduling overhead while approaching streaming bandwidth.

### Rejected two-consumer packed-U2 XMX prefill (2026-09-21)

The physical B70 verified U2×S8 XMX DPAS at RepeatCount=8/K=32/N=16, so an
opt-in M=16,N=16 workgroup candidate was built. It transiently quantized
activations to Q8 and staged only 128 bytes of packed U2 VNNI data per K=32
slice; the two 8-row DPAS consumers reused that tile. PQ2 model records stayed
in their original 34-byte layout and no weight expansion or repack persisted.

It was finite but had expected Q8 approximation error (M=16,N=16,K=128:
0.058 mean absolute BF16 difference). The representative B70 M=128,
N=34,816,K=5,120 packed benchmark rejected it conclusively: **759.04 ms**
versus **3.93 ms** for the accepted BF16 DPAS path (193× slower, 4.55% mean
relative error). Scalar Q8 gathers and per-workitem VNNI construction defeat
the tile reuse. The source, dispatch, and benchmark probe were removed before
any vLLM integration.

### Refreshed guarded 512-token runtime baseline (2026-09-21)

The current accepted checkout (native packed PQ2, native FWHT, accepted
local-GDN and vector-load decode settings) was loaded through the isolated
launcher in an 11 GiB host cgroup with a 4 GiB fixed KV cache, maximum model
length 1,024, and 128-token chunking. Model load reported 6.83 GiB device
weights. An exactly 512-token prompt (`" hello"` repeated), temperature zero,
seed zero, and one output token completed in **11.758 s** end to end, or
**43.5 prompt tokens/s** when divided by the 512 prompt tokens. It returned
the deterministic token text ` hello`. This includes one decode step and HTTP
overhead, so it is a conservative request-level baseline rather than isolated
prefill throughput. The capped server was stopped immediately afterwards.

### Guarded 2K real-vLLM runtime baseline (2026-09-21)

The same accepted checkout and isolated 11 GiB cgroup launcher were used with
`max_model_len=3072`, 1,024-token chunked prefill, a fixed 4 GiB KV cache, and
the default accepted vector-load decode setting. A persistent client ran
*inside* the already-running container, so the terminal harness could not reap
an in-flight request. The request was exactly 2,048 repetitions of
`" hello"`, `temperature=0`, `seed=0`, and one completion token.

| prompt tokens | completion tokens | end-to-end wall time | conservative prompt rate | output |
| ---: | ---: | ---: | ---: | --- |
| 2,048 | 1 | 38.041 s | 53.8 tok/s | ` hello` |

This cold request includes first-use `layer_norm_fwd_kernel` and
`batch_memcpy_kernel` JIT compilation plus one decode token and HTTP, so it is
not an isolated prefill figure. The response reported 2,048 prompt tokens,
was finite, and exited successfully. The container was stopped immediately
after result collection; no Bonsai model server remains running.

### Rejected overlapped-unpack DPAS prefill pipeline (2026-09-21)

An opt-in candidate double-buffered two transient 128×16 BF16 SLM tiles. It
assigned one Xe2 subgroup to consume the current tile while the other unpacked
the next exact 34-byte PQ2 records. It preserved the original packed model
bytes, used no persistent conversion, compiled in the isolated oneAPI image,
and passed all 15 native XPU tests.

The adjacent same-container B70 control rejected it before any full-model
launch: it added workgroup phase barriers and left one subgroup idle in each
phase, which exceeded the unpack it attempted to hide.

| M | accepted DPAS (ms) | pipelined candidate (ms) | result |
| ---: | ---: | ---: | --- |
| 128 | 0.869 | 1.015 | 16.8% slower |
| 512 | 2.329 | 4.044 | 73.6% slower |
| 2,048 | 9.326 | 16.089 | 72.5% slower |

The candidate source and dispatch were removed completely. This rules out
subgroup-to-subgroup producer/consumer pipelining at this tile granularity;
future work must avoid the added workgroup synchronization rather than merely
rearranging the same two phases.

### Guarded 8K real-vLLM runtime baseline (2026-09-21)

The accepted checkout was launched through the isolated safe launcher with an
11 GiB host cgroup, 8 GiB host reserve, 4 GiB fixed KV cache,
`max_model_len=9216`, and 1,024-token chunked prefill. The loaded packed model
reported 6.83 GiB. One persistent in-container request used exactly 8,192
repetitions of `" hello"`, `temperature=0`, `seed=0`, and one output token.

| prompt tokens | completion tokens | end-to-end wall time | conservative prompt rate | output |
| ---: | ---: | ---: | ---: | --- |
| 8,192 | 1 | 287.231 s | 28.5 tok/s | ` hello` |

The HTTP response reported all 8,192 prompt tokens, was finite, and exited
successfully. As with the other guarded cold requests, this includes first-use
`layer_norm_fwd_kernel` and `batch_memcpy_kernel` JIT, one decode step, and
HTTP. The server stayed within 5.214 GiB of its 11 GiB host cgroup while the
request ran and was stopped immediately after collection.

### Rejected contiguous-record four-output decode schedule (2026-09-21)

The accepted decode kernel distributes one output row's records cyclically over
16 lanes. An opt-in candidate instead assigned four output rows to a subgroup,
with four lanes per row each traversing a contiguous quarter of that row's
packed records. It retained the exact 34-byte records and FP32 accumulation;
the only numerical difference was reduction order. All 15 native B70 tests
passed, and the full model produced the exact established deterministic
16-token completion.

Its isolated shape results were promising: 34,816×5,120 fell from 1.5987 to
0.7637 ms, 5,120×17,408 from 0.1994 to 0.1408 ms, and the 248,320×5,120 head
from 2.5720 to 1.9986 ms. However, the required real-vLLM adjacent control
rejected it. Five warm deterministic 16-token requests on the candidate
averaged **1.544 s**; the accepted vector-load control averaged **1.543 s**
after its one-time first request. This is no measurable full-model gain.

The candidate source, dispatcher, launcher switch, and benchmark were removed
completely. The result shows that the currently measured packed projections do
not compose independently into wall-time savings at this scheduling point;
the next design must remove or overlap the remaining model-level dependency,
not just improve a standalone projection.

### Rejected scale-once packed-PQ2 decode algebra (2026-09-21)

Prism's CUDA dot path accumulates each 128-element PQ2 block before applying
its FP16 scale. An opt-in XPU variant applied the same algebra directly to the
existing 34-byte records, eliminating 127 per-element scale multiplications
per block without repacking or expanding weights. It passed all 15 native B70
tests and produced the exact established real-vLLM deterministic completion.

On synthetic B70 decode shapes, its MLP projection result was large:
34,816×5,120 improved from 1.9376 to 0.5378 ms. The 5,120×17,408 projection
was essentially unchanged (0.1992 to 0.1939 ms), and the output head regressed
(2.5641 to 2.8176 ms). The full model is decisive: five warm 16-token requests
averaged **1.650 s**, slower than the adjacent accepted-control mean of
**1.543 s**. The candidate therefore failed the real-vLLM performance gate.

Its source, dispatch, launcher switch, and benchmark were removed completely.
This proves that reducing per-record scalar arithmetic alone is insufficient:
the present end-to-end bottleneck includes execution effects that isolated
packed-linear timings do not capture.

### Rejected vector payload load for DPAS prefill (2026-09-21)

The DPAS prefill unpacker was given an opt-in aligned `uint16x16` load for the
32-byte PQ2 payload of each record, followed by the unchanged symbol decode
and transient BF16 SLM tile. It retained every packed byte and passed all 15
native B70 tests. The adjacent same-container benchmark rejected it before
vLLM integration: M=128 regressed from 0.719 to 0.752 ms, M=512 from 2.334 to
2.502 ms, and M=2,048 from 9.287 to 9.877 ms. The compiler's existing scalar
loads are therefore already preferable on this Xe2 path. The candidate source
and dispatch were removed completely.
