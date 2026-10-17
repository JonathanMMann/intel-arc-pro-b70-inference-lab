# Bonsai 2 → vLLM/XPU: correctness notes

Status: Phase 1 reference implementation. This checkout is intentionally
separate from both the user's production launcher and the `vllm-xpu-kernels`
clone. No vLLM package, kernel, model, or container image has been modified.

## Reference revisions studied

| repository | revision | relevant implementation |
| --- | --- | --- |
| PrismML-Eng/Bonsai-demo | `17b143e` | selects Bonsai 2 `*-PQ2_0.gguf` artifacts |
| PrismML-Eng/llama.cpp | `9a9394a` | GGUF loader, CPU/CUDA codecs, FWHT graph path |
| vllm-project/vllm-xpu-kernels | `d7c35d2` | PyTorch custom-op/XPU extension conventions |

## What differs from ordinary Qwen inference

This is not a Qwen GPTQ checkpoint. A conventional vLLM Qwen GPTQ path reads
HF tensor files, applies its GPTQ group scales/zero-points, and sends supported
linear layers to its quantized GEMM path. Bonsai 2 is a Prism GGUF checkpoint
with two additional requirements:

1. It uses Prism-private GGML tensor types and byte layouts, not GPTQ's packed
   `int32` tensors.
2. Selected weights have been *Hadamard folded*. The compatible runtime must
   apply a metadata-directed transform to the activation before each such
   matmul. Merely dequantizing the weights produces incorrect model math.

The published 27B artifact is `qwen35`, a dense Qwen3.5 hybrid: 64 layers with
Gated Delta Net linear-attention layers and a full-attention layer every fourth
block. It is not an ordinary Qwen3 decoder. The pinned XPU vLLM image already
contains `Qwen3_5ForCausalLM` and its GDN implementation, so the integration
must instantiate that model from the generated `model-config/config.json`, not
port a new architecture. Every folded Q/K/V/O, GDN, and FFN projection must
route through a Hadamard-aware linear. Prism's loader accepts `LLM_ARCH_QWEN3`,
QWEN3MOE, QWEN35, QWEN35MOE and QWEN3NEXT for this feature. It explicitly allows Qwen-style attention and FFN names,
including `attn_q`, `attn_k`, `attn_v`, `attn_qkv`, `attn_output`, `ffn_gate`,
`ffn_up`, `ffn_down`, their MoE variants, and `output.weight`.

### PQ2_0

`GGML_TYPE_PQ2_0` is type ID 142. A 128-weight block is exactly 34 bytes:

| bytes | contents |
| --- | --- |
| 0..1 | little-endian fp16 `d` scale |
| 2..33 | 32 bytes, four two-bit codes per byte, low bits first |

For element `j`, `q = (qs[j/4] >> (2*(j%4))) & 3`; the decoded value is
`(q - 1) * d`. Codes represent `{-1, 0, +1, +2}`. This is the Q2_0 codec with
one scale over 128 weights rather than Q2_0's upstream group of 64, for 2.125
bits/weight including the fp16 scale.

### PTQ1_0

`GGML_TYPE_PTQ1_0` is type ID 143. A 128-weight block is exactly 28 bytes:

| bytes | contents |
| --- | --- |
| 0..23 | `qs`: 120 ternary values, byte-scaled base-3 coding |
| 24..25 | `qh`: remaining eight ternary values |
| 26..27 | little-endian fp16 `d` scale |

The codec uses 32/16/8 byte stages for `qs`. For each byte `b` and trit
position `n`, its trit is `(((b * 3^n) * 3) >> 8) - 1`; Prism emits `n` first,
then the bytes in the stage. `qh` uses the same expression for `n=0..3`. The
decoded values are in `{-d, 0, +d}`. Its group-128 scale makes it lossless for
group-128 ternary checkpoints; it is 1.75 bits/weight including the fp16 scale.

### Hadamard/FWHT and scales

The GGUF metadata is versioned as `prism.hadamard.version = 1` and requires a
power-of-two `prism.hadamard.block_size`, transform
`normalized-sylvester-walsh-hadamard`, and axis `input-last-dimension`.
For a folded weight, Prism optionally multiplies an explicit +/-1 sign vector,
then applies a normalized FWHT independently to each final-dimension block:
`H(x) / sqrt(block_size)`. It memoizes the transformed activation for weights
sharing the same rotation. `identity` sign mode has no sign vector. Metadata
also supports inverse rotation after `token_embd.weight` lookup.

The transform is separate from PQ2_0/PTQ1_0's per-128-weight fp16 scales. The
scales are applied during dequantization; they are **not** activation scales and
must not be folded into the FWHT normalization.

## One linear layer, end to end

```text
x [tokens, K]
  → optional metadata signs (+1/-1), final dimension
  → normalized blockwise Sylvester FWHT, H(x)/sqrt(B)
  → load packed [N, K/128, 34] PQ2_0 or [N, K/128, 28] PTQ1_0 bytes
  → unpack codes/trits and multiply each 128-value group by fp16 d
  → W_dequant [N, K]
  → y = x_hadamard @ W_dequant.T (+ optional bias)
```

Prism's graph implements this at `llm_graph_context::build_lora_mm` and
`build_lora_mm_id`: it finds folded `w`, signs `cur` when needed, creates a
Hadamard-hinted matmul with the prebuilt rotation, then executes `ggml_mul_mat`.
The CPU source of truth is `ggml-quants.c`; CUDA supplies `PQ2_0 × Q8_1` and
`PTQ1_0 × Q8_1` vec-dot/MMQ paths (`ggml-cuda/vecdotq.cuh`) plus full-row
conversion (`convert.cu`). CUDA can avoid materializing fp32 weights by
unpacking inside its tile/dot-product code. That optimization is deliberately
out of scope here.

## Smallest safe vLLM/XPU change

Do not alter existing GPTQ linear code. Add a separate Bonsai quantization
method with a GGUF importer:

1. Register an out-of-tree `bonsai_gguf` loader plus `bonsai` quantization
   method. The pinned vLLM exposes registration APIs for both.
2. Read GGUF tensor type 142/143 byte records and the `prism.hadamard.*`
   metadata into packed `BonsaiLinear` parameters.
3. Instantiate existing `Qwen3_5ForCausalLM`; replace only metadata-listed
   folded linear paths and apply the inverse after token lookup when listed.
   Retain existing GDN, attention, scheduling, and cache code.
4. Dispatch `BonsaiLinear.forward` first to this PyTorch implementation on
   `xpu`, which dequantizes then uses `torch.nn.functional.linear`.
5. The completed out-of-tree `torch.ops.bonsai_xpu.pq2_linear` dispatches
   packed PQ2_0 layers after the existing signs/FWHT handling. It preserves
   byte order and FP16 scale interpretation while avoiding a decoded weight
   parameter; signs and FWHT deliberately remain separate for oracle parity.

This isolates unsupported GGUF/Bonsai loading from the existing production
GPTQ stack and gives an exact fallback for correctness debugging.

## Phase 2 artifact inventory

The isolated checkout contains the public 6.8 GiB
`Ternary-Bonsai-2-27B-PQ2_0.gguf` plus Qwen tokenizer assets. The strict reader
in `bonsai_vllm/gguf.py` validates the discovered model contract: `qwen35`,
file type 141, a 1024-wide Hadamard block, folded `output.weight`, and
inverse-folded `token_embd.weight`. This prevents routing it through GPTQ or
the ordinary Qwen3 loader.

### B70 load preflight

At the Phase 2 probe, B70 reported 34,242,297,856 bytes total and
4,988,088,320 bytes free. The user's existing `lsv` vLLM production container
is serving Qwen GPTQ and occupies the balance. A packed-only Bonsai model is
6.8 GiB on disk, so it cannot safely be loaded concurrently. This is a resource
constraint, not a reason to alter or stop the production configuration.

Once the user explicitly stopped `lsv`, an isolated XPU upload of all 851 GGUF
tensors consumed 7,235,448,832 allocated bytes (7.72 GB reserved) and left
25,344,913,408 bytes free. The upload preserved 402 PQ2_0 tensors as raw bytes;
the only non-PQ2 tensors were 353 F32 tensors (10,582,016 bytes) and 96 F16
tensors (47,185,920 bytes). No packed tensor was dequantized or expanded.

## Files in this checkout

`bonsai_vllm/reference.py` is the reference path. It supports both packed
formats, explicit signs, normalized FWHT, and a linear wrapper. Its inputs use
the exact on-disk block layout (`uint8 [out, K/128, record_bytes]`).

`tests/test_reference.py` builds a disposable shared library directly from the
checked-out Prism `ggml-quants.c` and compares full dequantized rows bit-exactly
in fp32. It then compares the complete FWHT + PQ2_0 linear result. The XPU test
is enabled automatically on an XPU-capable PyTorch runtime.

## Phase 2 implementation and current correctness state

The isolated checkout now registers `bonsai_gguf` and `bonsai` through vLLM's
public loader/quantization registration APIs (`sitecustomize.py` imports the
plugin). No installed or production vLLM file is modified. The loader maps all
851 GGUF tensors to the pinned `Qwen3_5ForCausalLM` implementation, retaining
all 402 PQ2_0 payloads as `uint8` packed parameters. It uses the normal vLLM
paths for the 353 F32 and 96 F16 tensors, including GDN and full-attention
parameters. Fused QKV, gate/up, beta/alpha, and the GDN output layout are
mapped explicitly.

`BonsaiLinearMethod` applies signs then normalized FWHT, temporarily decodes
PQ2_0 to FP32, performs `F.linear`, and returns the caller's activation dtype.
The embedding method does the inverse Prism lookup transform in the required
order: `H(z)` followed by signs. The GDN `ssm_out` path performs Prism's tiled
to grouped feature reorder before its transform.

The first execution divergence was isolated to vLLM's existing XPU GDN path.
The out-of-tree plugin now dispatches Bonsai-tagged GDN layers to
`bonsai_vllm/gdn_reference.py`, a correctness-first PyTorch/XPU recurrence;
non-Bonsai vLLM modules are untouched. Prism's raw `/completion` endpoint and
vLLM use identical raw-prompt token IDs for `The capital of France is`:
`[760, 6511, 314, 9338, 369]`. At temperature 0, both return the same first
token/text, ` Paris`; 7 XPU tests pass and repeated vLLM requests remain finite.

The complete 27B PQ2_0 model has therefore loaded and generated correctly on
the isolated B70 reference harness. A CPU-only build of the cloned Prism fork
was unable to remain resident alongside vLLM for the 16-token reference run,
so the exact first-token result is the completed Prism parity evidence and a
full multi-token Prism comparison remains explicitly recorded follow-up work.
No performance optimization has been performed.

## Phase 3A isolated SYCL toolchain

Native PQ2 work uses the disposable Docker image `bonsai-oneapi-xpu-dev`, not
the production vLLM environment. It is built reproducibly from the pinned XPU
vLLM image plus Intel's `intel/oneapi:latest` image (digest
`sha256:e9db518398753434ee5aab9740a25f1d3134396a30be1569cfad8f8b0d90740c`):

```bash
docker build -t bonsai-oneapi-xpu-dev -f /tmp/Dockerfile.bonsai-oneapi-dev /tmp
docker run --rm --entrypoint bash --device=/dev/dri -v /dev/dri:/dev/dri:ro \
  bonsai-oneapi-xpu-dev -lc 'icpx --version; sycl-ls'
```

The verified compiler is Intel oneAPI DPC++/C++ Compiler 2026.1.0
(`2026.1.0.20260617`). It sees the Arc Pro B70 through Level Zero and compiled
and ran a minimal `single_task` SYCL kernel which returned `42`. The dev image
uses PyTorch `2.13.0+xpu`; it does not install or alter host drivers, Level
Zero, production PyTorch, or the production vLLM container.

Prism CUDA's PQ2_0 path treats a row as K/128 records of 34 bytes: a
little-endian FP16 scale plus 32 bytes with four consecutive 2-bit codes each.
It converts codes 0..3 to -1..2 in the dot-product tile, accumulates scaled
partial sums in FP32, and does not materialize an FP32 row. CUDA MMQ processes
the group as four 32-value chunks and uses quantized-activation dot products;
the Xe2 implementation maps this to subgroup-local K tiles, coalesced record
loads, FP32 accumulation, and a final BF16 store. The initial
one-work-item-per-output prefill kernel is retained only as the documented
baseline; the integrated path below uses tiled DPAS prefill.

### Phase 3A Xe2 native operator

`bonsai_vllm/native/pq2_linear_xpu.cpp` registers the out-of-tree
`torch.ops.bonsai_xpu.pq2_linear` XPU operation.  Its decode path reads the
packed 34-byte records directly, maps each 2-bit code `0..3` to `-1..2`,
interprets the record's first two bytes as a little-endian FP16 scale, and
accumulates FP32 before returning the caller's activation dtype.  It does not
allocate a decoded weight matrix.

For BF16 prefill whose M and N dimensions are multiples of 16, the default
path maps two Xe2 16-lane subgroups to a 16x16 output tile. Each workgroup
reads one 34-byte K=128 record for each of its 16 output columns, expands only
that 128x16 tile into local BF16 memory, and reuses it for eight K=16 BF16
DPAS `joint_matrix_mad` steps with FP32 accumulators. The BF16 local tile is
transient workgroup memory, not a model tensor; packed weights remain the only
persistent representation. Other shapes use the verified scalar packed
implementation. The separate native dispatch test exercises
`BonsaiLinearMethod.apply` with `BONSAI_NATIVE_PQ2=1`; the FWHT remains
outside the operator, preserving the Prism ordering.

Reproducible B70 correctness command (inside only the disposable image):

```bash
export CXX=icpx TORCH_EXTENSIONS_DIR=/tmp/bonsai-torch-extensions
export PYTHONPATH=/work BONSAI_NATIVE_PQ2_TEST=1
pytest -q /work/tests/test_native_pq2_xpu.py
```

The extension is compiled with `-fsycl -O3` and linked with `-fsycl`; the link
flag is required for the PyTorch XPU extension. Intel's supported
`joint_matrix` BF16 8x16x16 probe passed on the physical B70 before this code
was added.  An early raw SYCL-TLA inline-DPAS experiment returned zeros and is
not used by this implementation.

Build the exact plugin-loadable library, again only in the disposable image:

```bash
export CXX=icpx PYTHONPATH=/work
cd /work && python scripts/build_native_pq2_xpu.py
```

The script emits the ignored local artifact
`bonsai_vllm/native/build/bonsai_pq2_xpu/bonsai_pq2_xpu.so`; the plugin loads
that artifact only when `BONSAI_NATIVE_PQ2=1`. Nothing is installed into the
host Python, production vLLM, or the host Intel runtime.

On the physical B70, the final native test command passed six cases: direct
PQ2_0 oracle comparisons at M=1, 8, 128, 512, and 2048 plus the out-of-tree
`BonsaiLinearMethod` native-dispatch test. The Prism C dequantization oracle,
GGUF contract, and vLLM registration suite passed seven additional cases when
the sibling Prism checkout was mounted read-only at `/bonsai/prism-llama.cpp`.
The Phase 3 server used the built native library with `BONSAI_NATIVE_PQ2=1`;
the reference path was not selected for its PQ2_0 linear layers.

## Phase 4 profiling findings (in progress)

### Full-model launch safety

The isolated launcher is `scripts/run_bonsai_vllm_safe.sh`.  It always passes
`--quantization bonsai`; this is not optional.  A rejected 2026-09-20 launch
omitted it, and vLLM reported `quantization=None` before attempting to build
ordinary BF16 linear layers.  The run then failed during loading because
`lm_head.packed_weight` did not exist.  That launch is invalid for Bonsai and
must not be used for measurements.  The guarded launcher uses a disposable
container with an explicit 18 GiB host-memory/swap cgroup ceiling and a
conservative 0.75 XPU-memory-utilization ceiling by default, so an accidental
unpacked allocation is contained to the experiment rather than risking host
memory pressure.  It mounts the checkout read-only and touches neither the
production vLLM container nor host driver/runtime.

The launcher also explicitly sets `max_num_seqs=1`,
`max_num_batched_tokens=1024`, and `kv_cache_memory_bytes=4G`.  These are
necessary containment controls: current vLLM V1 defaults are 256 sequences
and 2048 scheduled tokens, which are inappropriate for this single-stream
correctness/optimization harness and can make startup warmup consume resources
unrelated to the requested prompt.

As of the current safety hardening, user-provided launcher overrides are also
bounded: XPU utilization must remain in `[0.25, 0.75]`, the host cgroup limit
may not exceed 16 GiB (12 GiB by default), model length may not exceed 9,216,
and the container is limited to 512 processes.  The launcher additionally
refuses to start unless `MemAvailable` can cover the requested cgroup limit
plus an 8 GiB host reserve.  The B70 host has no swap; this preflight prevents
a full-model container from consuming memory required by the desktop or driver.
These are deliberately harness constraints rather than performance settings.
They prevent an accidental return to the rejected unquantized/BF16 launch
shape from placing unbounded allocation pressure on the host or B70.  No XPU
experiment container is currently running.

The tightened default was smoke-tested on the physical B70 on 2026-09-21.
The accepted eager native-PQ2 configuration loaded its 6.83 GiB model in
16.624 s inside the 12 GiB cgroup without a host OOM or a GPU reset.  The
intentional test shutdown occurred during post-load warmup, before serving a
request; it is a containment validation, not a new performance result.

For the next attribution run, `BONSAI_PROFILE_LINEAR_SHAPES=1` extends the
existing opt-in synchronized profiler's `linear.native_pq2` labels with its
logical `M`, `N`, and `K`.  It is deliberately eager/diagnostic-only: normal
and compiled execution retains the constant label and does not specialize a
symbolic shape merely for profiling.

`BONSAI_MAX_MODEL_LEN` may raise context length, but
`BONSAI_MAX_BATCHED_TOKENS` is validated to be an integer in `[1, 1024]`.
Long prompts therefore use chunked prefill rather than causing an oversized
startup/profile batch.  This guard was added after a manually launched
8,192-token batch remained CPU-bound in initialization for more than nine
minutes.  That disposable container was stopped; it was not an XPU OOM and did
not modify the host runtime.

The guarded launch was verified on B70 with `quantization=bonsai`: packed model
load was 6.83 GiB and host memory remained within the cgroup.  With
`max_model_len=9216`, its manually fixed 4.0 GiB KV cache yielded 49,834
tokens and a cold 8,191-token request completed safely in 286.650 s (28.6
prompt tok/s, including first-use JIT).  The launcher now enables the verified
native K=5120 FWHT and tiled cyclic-GDN prefill paths by default; each may be
explicitly disabled with its environment variable for A/B diagnosis.  Its
matched B70 comparisons are positive: 84.928 s reference versus 67.937 s tiled at
2,048 tokens (20.0% reduction), and 352.687 s versus 286.650 s at 8,191
tokens (18.7% reduction), with identical deterministic output.  This remains
insufficient to make it the default path without repeatability coverage.

Request-only synchronized B70 timing on the raw five-token prompt attributed
the original native decode bottleneck to the packed output head: its scalar-K
mapping spent 180.7 ms on the `M=1, N=248320, K=5120` call alone. The native
operator now assigns its K/128 records across one 16-lane Xe2 subgroup and
reduces FP32 partial sums. The same full-model trace measured 2.72 ms for the
head, while the isolated packed traversal measured 4.00 ms. No weights are
expanded or repacked.

The remaining measured decode costs are distributed across many M=1 packed
projections, FWHT calls, and the 48 Qwen3.5 GDN layers. The reference GDN
recurrence is intentionally correctness-first and serial over tokens. The
stock XPU GDN candidate was tested and rejected: it maps value head `p` to key
head `p / 3`, whereas Bonsai Qwen3.5 requires `p % 16`; it emitted token 369
(` is`) rather than the known-good token 11751 (` Paris`). An experimental
ephemeral cyclic-head permutation adapter also failed the same parity gate
(token 248046). Neither candidate is selected by default.

On 2026-09-20 the cyclic adapter was completed far enough to demonstrate the
missing parameter/cache transformations: besides V/Z and beta/alpha
activations, the V-channel depthwise-convolution rows, `A_log`, `dt_bias`, and
the recurrent/conv cache axes must follow the same grouped-to-cyclic
permutation. A guarded native-prefill/reference-decode handoff then produced
the complete 16-token deterministic Prism sequence exactly. It is not the
selected path: its 512-token cold prefills were slower than the reference
baseline, so it remains opt-in experimental code only.

The more direct solution is a four-site `p / ratio` to `p % num_k_heads`
change in `vllm-xpu-kernels`' GDN recurrence source. It was made only in
`/tmp/vllm-xpu-kernels-cyclic`, never upstream or production. A serial
`cmake --build build/temp -j1 --target _xpu_C` attempt was OOM-killed because
that target builds unrelated Xe2 grouped-GEMM and attention dependencies.
Consequently, that patched extension was not installed or exercised, and the
next implementation step is a standalone out-of-tree GDN operator with a
much smaller build graph.

### Loader-mapped tiled GDN result

The loader-time arrangement keeps the large PQ2 QKVZ projections packed and
uses `pq2_linear_rows` to select physical V/Z rows directly.  A B70 microtest
proved this operation exactly equals normal packed projection followed by an
activation permutation for M=5 and M=16.  Beta/alpha are F32 merged-linear
weights, so they require a small 96-value activation permutation; treating
them as packed rows caused the initial divergence.  With that correction, the
real vLLM 16-token deterministic sequence exactly matches the established
oracle.  With matching bounded one-stream settings, reference GDN takes 19.640
s at 512 tokens while this path takes 18.033 s (28.4 tok/s), an 8.2%
end-to-end improvement.  At 2,048 tokens it is likewise positive: 84.928 s
reference versus 67.937 s tiled (20.0% wall-time reduction) with identical
deterministic output.  The matched 8,191-token result is 352.687 s reference
versus 286.650 s tiled (18.7% reduction), also with identical output.  It
remains opt-in pending repeatability.

### Decode attribution

The synchronized five-token/two-output trace shows that the remaining decode
cost is principally the 48 cyclic GDN layers and activation FWHTs, not packed
weight expansion or the output head.  A local-memory native FWHT probe was
tested in a disposable B70 extension cache and rejected after its multi-block
5120-wide oracle failed.  The source and dispatch hook were removed; the
reference FWHT remains the correctness path.

Persistent grouped-GDN decode was tested separately and rejected: although it
kept the first token, its cache/state ordering diverged at token 2.  The
prefill-only grouped-to-cyclic cache handoff is therefore required for parity.
A layer-0 audit refined this: the prefill state is bit-identical between the
two grouped paths, and M=1 QKVZ/BA inputs match after permutation, but the
stock core itself produces different core/state/cache values at decode.  A
native upstream decode-core correction is required before persistent grouped
GDN can be used.

### Native K=5120 FWHT

`BONSAI_NATIVE_FWHT=1` enables a verified Xe2/SYCL operator only for ordinary
5120-wide, 1024-block FWHTs.  One workgroup performs the five independent
blocks serially in a 1024-FP32 local tile, avoiding the reference path's chain
of global tensor temporaries.  It never expands PQ2 weights.  The B70 M=1/M=5
oracle and the complete vLLM 16-token deterministic sequence passed; the
measured completion time is 2.431 s versus 2.572 s without this path.

The same verified local-tile approach now also covers GDN's grouped 6144-wide
activation transform, after exactly the reference feature reorder.  Its M=1/M=5
oracles and full 16-token vLLM oracle passed; combined native FWHT latency is
2.239 s.

### Decode-only native cyclic GDN recurrence

`gdn_recurrence_local` is the accepted native decode recurrence. One
128-thread workgroup owns an FP32 state matrix for a value head; its eight
16-lane subgroups retain the exact state-row update/readout decomposition.
The head's normalized K and Q vectors are loaded into two 128-FP32 local
arrays once per token and reused by all rows. This is only 1 KiB of transient
local memory and does not expand or rearrange model weights or persistent
caches.

The safe launcher enables `BONSAI_NATIVE_GDN=1` and
`BONSAI_NATIVE_GDN_LOCAL=1`. Dispatch is explicitly restricted to a true
single-token GDN call (`tokens == 1`); prefill calls remain on the
loader-mapped tiled-GDN/reference-validated path. The local-vector candidate
passed standalone state/output oracles, full 16-token vLLM/Prism parity, a 2K
deterministic prefill check, and repeatable cached full-model decode timing
(7.5% reduction); detailed figures are in `BENCHMARKS.md`.

The ordinary 17,408-wide MLP gate/up transform is also dispatched natively
when `BONSAI_NATIVE_FWHT=1`.  `fwht_17408_xpu` performs 17 serial 1,024-wide
FWHT blocks per row in one 256-thread Xe2 workgroup and reuses a fixed
1,024-FP32 local tile.  It does not construct a full-width temporary, expand
PQ2 weights, or change the packed GGUF contract.  B70 M=1/M=5 reference
oracles and the full deterministic 16-token vLLM/Prism sequence passed.  The
isolated native/reference timings at M=1/128/512 are recorded in
`BENCHMARKS.md`; no full-model end-to-end improvement is claimed until a
matched workload is measured.

An eight-subgroup packed-PQ2 decode workgroup was evaluated and rejected. It
preserved numerical results but was slower on B70 for the common 34,816-row
decode projection. The current one-subgroup-per-output-column decode geometry
is therefore intentional, not an untested simplification.

A two-subgroup follow-up was also removed. Its initial startup failure was
traced to an FP32 post-FWHT activation passed to a BF16-only wrapper, rather
than to memory pressure. The corrected FP32 operator passed its isolated
oracle, reached full-model readiness under the same 18 GiB cap, and preserved
the Prism sequence, but its 1.667 s decode mean was within noise of the 1.669
s accepted baseline. The accepted one-subgroup decoder remains selected.

A native four-tap GDN decode convolution was also rejected after full-model
measurement. It passed its cache/output oracle and was much faster in
isolation, but its five-sample real decode average was slightly slower than
the accepted path. The reference convolution remains selected; details are in
`BENCHMARKS.md`.

A direct-BF16-state variant of the native recurrence was also tested and
removed. It avoided allocating the accepted path's temporary FP32 recurrence
state, passed the standalone post-BF16-rounding and full Prism sequence
oracles, and was 1.85x faster in isolation. Its five-repeat real-model mean
was nevertheless 1.668 s versus the accepted 1.669 s baseline, so it does not
justify a production dispatch branch. The accepted recurrence continues to
use its explicit FP32 state for the established numerical contract.

Forced unrolling of the PQ2 record decoder was likewise removed after its
critical M=1 projection regressed on B70.

Padding M=1 decode activations to invoke the existing M=16 DPAS path was
measured and rejected at every real projection width; the direct packed decode
kernel remains selected.

XPU graph/compile mode is currently not correctness-safe for this out-of-tree
Bonsai runtime. The original startup error was repaired locally by loading the
extension before model forwards and registering symbolic Meta kernels for all
Bonsai custom ops. B70 then completed AOT compilation plus piecewise and full
decode graph capture, but its first deterministic completion diverged from the
Prism/eager oracle. The likely remaining incompatibility is that the direct
SYCL queue submissions inside the custom operations are not safely replayed by
the XPU graph runtime. A separate compile-only `cudagraph_mode=NONE` run had
the same deterministic divergence, so compiled Inductor execution—not only
graph replay—is currently unsafe around this out-of-tree SYCL path. Both
servers were stopped immediately; the guarded launcher deliberately retains
`--enforce-eager` and does not expose either path.

A fused decode GDN normalization attempt failed its standalone FP32 oracle
and was removed before model integration. A separate subgroup-reduction
implementation failed identically. No approximate normalisation path is
selected.

A later fused cyclic-GDN decode-core candidate was fully checked and rejected.
It fused BF16 cache access, convolution, cyclic normalization, and recurrence,
preserved the complete Prism deterministic sequence in the guarded vLLM
server, and retained packed PQ2 weights. Its five-repeat full-model mean was
1.675 s versus the accepted 1.669 s baseline, however, so its source and
dispatch were removed. The isolated cgroup limits were retained throughout
that check; the experiment container was stopped immediately afterward.

The 2026-09-21 synchronized accepted-path attribution trace places aggregate
packed-PQ2 linear dispatch ahead of every GDN component. Its per-call times
are recorded in `BENCHMARKS.md`. Since the trace synchronizes each operation,
it must guide bottleneck selection only and must not be interpreted as an
end-to-end latency measurement.

An attempted partial compiled runtime that forced only cyclic GDN eager was
also rejected. vLLM's mode-3 AOT compiler requires a full graph and refuses
the resulting Dynamo graph break before serving a request. This makes the
current cyclic adapter incompatible with partial compilation; eager remains
the supported Bonsai runtime.

Direct BF16 output from the FP32 packed decode was also rejected after a full
parity run: it was exact and substantially faster in isolation, but did not
produce a measurable full-model decode improvement. Its source and dispatch
were removed.

The subsequent shape-resolved accepted-path trace was run in the 12 GiB
cgroup and again matched the full deterministic Prism completion.  It shows
that the repeated 34,816x5,120 gate/up and 5,120x17,408 down projections,
rather than the once-per-token vocabulary head, dominate packed-PQ2 decode.
The next PQ2 investigation must therefore target those repeated shapes while
keeping the current 34-byte records packed.  The profiling server was stopped
immediately after its single request; only the CPU Prism reference remains
resident.

The selected follow-up is a paired-code decode unpacker in
`native/pq2_linear_xpu.cpp`.  Its only layout assumption is already guaranteed
by PQ2_0: a 34-byte record comprises a two-byte FP16 scale plus a 32-byte code
payload, so each code payload has two-byte alignment.  It loads sixteen
`uint16` values and decodes the identical little-endian pairs of packed code
bytes, retaining FP32 dot-product accumulation and the normal activation
dtype output.  It is now the default B70 M=1 path, including row-mapped GDN
projections; `BONSAI_PQ2_DECODE_DIRECT_BYTES=1` selects the retained old path
for diagnostic comparison.  BF16 aligned M>1 continues to use the existing
DPAS prefill implementation without a representation change.

This choice was made only after an 8 GiB-capped oneAPI build passed all 17
physical-B70 native PQ2/FWHT/GDN tests, each full-model candidate/control
completion exactly matched Prism, and a matched 12 GiB-capped real-vLLM run
reduced the five-request mean from 1.672 s to 1.618 s.  Both servers were
stopped after the measurements.  No production vLLM package, driver, or host
GPU runtime was modified.

The 512-token prefill trace subsequently added explicit boundaries around the
already accepted loader-mapped tiled Xe2 GDN call.  It attributes most
synchronized prefill time to the M=128 packed PQ2 projections—especially
34,816x5,120 and 5,120x17,408—rather than the tiled GDN core.  A paired-code
transient DPAS SLM-expansion experiment was therefore tested.  It passed the
full native suite and improved isolated shape timings, but the required
real-vLLM check regressed slightly (11.900 s versus 11.804 s for an otherwise
identical exact 512-token request).  That experiment was removed completely;
the established direct-byte DPAS prefill remains selected.  Candidate and
control servers were explicitly stopped and no host runtime changed.

A separate 16x32 DPAS tile was also compiled and passed the native suite.  It
used two 16-column accumulators per subgroup to reuse A fragments, but
regressed the dominant M=128 34,816x5,120 microbenchmark by 9.2% despite a
small 5,120x17,408 gain.  It was removed before vLLM integration, leaving no
inactive prefill dispatches or alternative weight layouts in the checkout.

The separate M=32 DPAS tile passed native correctness and had strong isolated
results, but its guarded real-vLLM exact-512-token request was 11.856 s versus
11.804 s for the matched accepted M=16 path.  Its full source and dispatch
were removed after that parity-preserving regression.  The isolated checkout
therefore retains only the selected M=16 DPAS prefill path and M=1 paired-code
decode improvement.

An M=8 DPAS decode tile was also investigated without a full-model launch.
While BF16 standalone inputs were correct, real Bonsai gate/up activations are
FP32 after FWHT.  The FP32 candidate's transient BF16 operand conversion was
both slower and numerically unsuitable (54.6% BF16-rounded agreement against
the direct FP32 oracle), so its source and dispatch were removed immediately.

### Accepted vectorized FP32 packed decode

`pq2_linear_xpu.cpp` now contains a narrow Xe2-safe M=1 FP32 specialization.
It preserves paired `uint16` PQ2 unpacking, direct 34-byte records, FP32
scaling, and FP32 subgroup reduction. Only the eight contiguous FP32
activations corresponding to one code pair are loaded as two
`sycl::vec<float, 4>` values. It introduces no weight staging buffer,
conversion, repack, or arithmetic change: B70 output was bit-exact. It is
the isolated safe launcher's default (`BONSAI_PQ2_DECODE_VEC4=1`); a zero
override retains the matched control. Matched 12 GiB-capped vLLM runs gave
1.603 s versus 1.645 s warm completion latency with exact deterministic text.
A fresh capped server using that default loaded the 6.83 GiB packed model and
returned the same complete 16-token Prism oracle before it was stopped.

### System-level PQ2 performance finding

The first full vLLM XPU trace removed ambiguity about the bottleneck. A real
~2K-token request spent 69.274 of 70.045 synchronized XPU seconds in native
packed PQ2 prefill launches (768 calls). GDN, FWHT, FlashAttention, memory
copies and kernel-launch CPU work are not plausible primary explanations for
the current prefill rate. A later matched one- versus two-token real-server
trace measures one complete generated-token step as 67.272 ms. Packed PQ2 is
50.577 ms (75.18%, 257 calls) and PQ2 plus copies plus the three FWHT paths is
60.797 ms (90.37%). This meets the full-runtime accounting gate without
inferring totals from a microbenchmark.

Prism's CUDA implementation uses Q8_1 activations and integer MMQ/DP4A;
ours performs scalar FP32 activation-by-symbol arithmetic. Intel Arc B70's
standard SYCL `joint_matrix` rejects signed int8 at the required shape, but
Intel ESIMD XMX DPAS does execute it and its K=32,N=16 VNNI mapping was
verified on physical hardware. A direct ESIMD prototype was rejected because
it rebuilt VNNI registers independently for every output tile, overwhelming
the DPAS gain (8.997 ms versus 0.689 ms on the largest decode shape). Future
MMQ work must stage and reuse packed expansion across a workgroup; it must not
reuse that per-workitem scheme or create permanent expanded weights.

The architectural gap is now explicit. The current Xe2 operator assigns one
subgroup to each output column (or each 16x16 BF16 prefill tile) and repeatedly
does scalar FP32 activation-by-2-bit-symbol multiply-adds. Prism instead
quantizes each activation row once to 32-element Q8_1 blocks, performs packed
symbol expansion with byte-permutation operations, and feeds integer DP4A/MMQ
tiles; scale products are applied only after integer accumulation. Its MMQ
path stages reusable activation and unpacked-weight tile fragments rather than
reconstructing a VNNI operand in every output work item. The valid Xe2 follow-
up is consequently a workgroup-staged, vectorized packed-to-VNNI expansion
feeding ESIMD int8 DPAS, with ephemeral tile storage only. It must retain the
34-byte global records and Q8 activations must be transient; no full expanded
weight matrix, INT4 repack, or permanent cache is allowed.

That design was then tested rather than assumed. A 16-producer/one-consumer
SLM-VNNI ESIMD candidate was finite and had 0.70% mean relative error against
the FP32 packed oracle, but its complete 34,816x5,120 decode operation was
6.402 ms versus 1.521 ms direct. Two workgroup barriers per K=32 slice and a
single DPAS consumer serialized the tile. It was removed before vLLM
integration. Any future XMX design must use enough concurrent DPAS consumers
or a larger reusable tile to amortize that synchronization; the rejected
16-producer/one-consumer geometry must not be revived unchanged.

Prism's SYCL backend also contains a direct Q8/`dp4a` vector-dot style that
avoids SLM barriers. Its vendored `dpct::dp4a` helper was inspected: it is not
a hardware integer-dot intrinsic—it explicitly sign/zero extends four bytes
and executes four scalar multiplications. The oneAPI 2026.1 ESIMD `dp4a` API
was also checked directly on this B70 and both signed and unsigned packed-byte
controls returned their source operand rather than the known dot product.
Consequently neither form is a verified hardware acceleration route in this
PyTorch/oneAPI environment: the DPCT form retains the scalar work we are
trying to remove, and the bare ESIMD form is unsuitable until its semantics are
resolved. Do not port the DPCT helper as a performance optimization or build a
production candidate on the unverified ESIMD intrinsic.

### Measured bandwidth headroom

The B70's official 608 GB/s memory specification is materially available in
this isolated runtime: a 1 GiB, synchronized device-to-device copy probe
measured 562.36 GB/s. By contrast, the real-vLLM 50.577 ms packed-PQ2 decode
total corresponds to only about 146 GB/s when normalized by the 6.83 GiB
packed model payload. The main gap is consequently scalar packed-symbol work
and insufficient memory concurrency in the projection architecture, not PCIe,
driver overhead, or a raw GDDR limitation.

### Current packed eager-path limit (2026-09-21)

The server was checked to load the exact out-of-tree native shared library
rebuilt from this checkout. Recent full-model candidate results are therefore
not stale-extension or PyTorch-fallback artifacts. Contiguous-record decode
scheduling and scale-once block algebra passed native and deterministic model
parity, but failed adjacent eager-server controls; the prefill vector-payload
load and SLM producer/consumer pipeline also regressed their bounded B70
controls. Details and measurements are recorded in `BENCHMARKS.md`.

Under the no-repack constraint, the remaining route to a major gain requires
a Xe2 implementation that reads 34-byte records through a hardware-supported
packed/VNNI load path and feeds multiple concurrent XMX consumers. Standard
SYCL joint-matrix lacks the required U2/S8 operand, and the tested ESIMD paths
must construct VNNI data scalarly. vLLM compile/XPU-graph execution is also
incorrect for the cyclic Bonsai GDN integration. The accepted eager path is
therefore the sole correctness-safe implementation until that packed-load
capability becomes available.
