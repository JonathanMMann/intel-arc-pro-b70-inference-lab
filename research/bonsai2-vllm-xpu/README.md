# Bonsai 2 on vLLM/XPU (experimental)

This is an experimental, out-of-tree Bonsai 2 integration for Intel Arc Pro B70. It is not an upstream vLLM feature and it is not the repository's recommended daily-driver configuration. The accepted checkout preserves the public model's packed PQ2_0 representation, applies the required FWHT transforms, implements Bonsai's cyclic Qwen3.5 GDN semantics, and has historically passed the deterministic physical-B70 oracle.

## What works

- The 34-byte PQ2_0 records stay packed. A guarded full-model load reports approximately **6.83 GiB** of device weights; no permanent expanded or repacked model is accepted.
- [`bonsai_vllm/native/pq2_linear_xpu.cpp`](bonsai_vllm/native/pq2_linear_xpu.cpp) contains the accepted native packed linear, Xe2 DPAS prefill, FWHT, row mapping, and GDN primitives.
- [`bonsai_vllm/vllm_plugin.py`](bonsai_vllm/vllm_plugin.py) registers the out-of-tree `bonsai_gguf` loader and `bonsai` quantization method without changing installed vLLM files.
- The deterministic prompt `The capital of France is` historically returns the exact 16-token oracle ` Paris, the, the, the, the, the, the, the,` on the accepted B70 eager path.
- The current historical guarded request baselines are 11.758 s for p512/g1, 38.041 s for p2048/g1, and 287.231 s for p8192/g1. These are cold/JIT-inclusive experimental request timings, not production claims.

The canonical profile is [`data/research/bonsai-profiling.json`](../../data/research/bonsai-profiling.json). The long-form chronological evidence is in [`BENCHMARKS.md`](BENCHMARKS.md) and [`BONSAI_VLLM_NOTES.md`](BONSAI_VLLM_NOTES.md).

## What is slow

Real-runtime profiling makes the main limit unambiguous:

- Packed PQ2 accounted for **69.274 of 70.045 synchronized XPU seconds (98.90%)** in a representative 2K prefill trace.
- In matched one-token versus two-token traces, packed PQ2 accounted for **50.577 of 67.272 ms (75.18%)** of the added decode step.
- A bounded device-to-device copy probe measured **562.36 GB/s**, while the packed decode payload corresponds to only about **146 GB/s**.

The bottleneck is therefore unpack/convert/accumulate work, packed-symbol instruction-path efficiency, and insufficient concurrency in the projection schedule. It is not simply PCIe or raw GDDR bandwidth.

## Accepted state and recovery anchors

The source was imported from owner-controlled checkout `vllm-bonsai-xpu` at full commit `a80bafe1ef99b2a9938ec6726fd519a8fd01ce0c`. Important recovery handles are:

| Handle | Full commit | Meaning |
|---|---|---|
| `1756709` | `17567093b3ac54cb925b5de2c3e08a02865457ff` | correctness-first PyTorch/XPU reference |
| `22893f6` | `22893f6455455647d39c3d83f72329575d3e86a1` | vLLM XPU integration |
| `a3ec76c` | `a3ec76cf2c73851bc7cd1471e73f359d280e8368` | native packed PQ2 linear |
| `e81f0db` | `e81f0dbbd602bacb65a72ad51d51e7835d6dab15` | packed decode unpack optimization |
| `b570e25` | `b570e2528af3ef79e6a566e9f2e549c07d1d79d8` | full-runtime PQ2 accounting |
| `4b4afe8` | `4b4afe81712f5c95998b0e94887234e3ffed99dc` | B70 integer-dot probe |
| `62b4be9` | `62b4be9b40f3746023d73b32ebb8b4cf44cfa95d` | guarded 512-token baseline |

## Reproduce correctness

Model weights, tokenizer assets, generated shared libraries, and upstream source trees are intentionally not redistributed. Set paths to reviewed local copies:

```bash
cd research/bonsai2-vllm-xpu
export PRISM_LLAMA_CPP=/path/to/PrismML-Eng/llama.cpp
export BONSAI_GGUF_PATH=/path/to/Ternary-Bonsai-2-27B-PQ2_0.gguf
pytest -q tests/test_reference.py tests/test_gguf_contract.py tests/test_vllm_registration.py
```

For the physical B70 native suite, use the pinned oneAPI development image, source `/opt/intel/oneapi/setvars.sh`, select `CC=icx CXX=icpx`, build with [`scripts/build_native_pq2_xpu.py`](scripts/build_native_pq2_xpu.py), set `BONSAI_NATIVE_PQ2_TEST=1`, and run `pytest -q tests/test_native_pq2_xpu.py tests/test_native_gdn_xpu.py`. Start the bounded real server only through [`scripts/run_bonsai_vllm_safe.sh`](scripts/run_bonsai_vllm_safe.sh). That launcher performs the same compiler initialization, requires explicit external paths, copies the public source into disposable container storage, builds the native extension there, caps host/XPU allocations, binds the endpoint to loopback, forces one sequence, and forces eager execution. It does not write generated binaries into the checkout.

## Do not repeat unchanged

The complete ledger is [`negative-results.md`](negative-results.md). It includes Q8/ESIMD/SLM, XMX/DPAS, compile/graph, alternate GDN, tiling, contiguous-record, scale-once, cache/repack, paired-`uint16`, and vector-load work. Some narrow variants were accepted (paired-code and vector-load decode); similarly named prefill or scheduling variants were rejected. Read the exact entry before reviving an idea.

## Highest-value remaining work

1. Find a hardware-supported packed/VNNI load path that retains the 34-byte global records and feeds multiple concurrent XMX consumers.
2. Amortize transient unpacking and activation quantization across a useful output tile without the rejected one-consumer SLM geometry.
3. Reduce the many small eager packed-linear dispatches while keeping the exact cyclic-GDN oracle. Current `torch.compile`/XPU-graph execution is incorrect for the integration.
4. Re-run the full accepted oracle, native suite, 512/2K/8K guarded requests, and synchronized profiles on a clean current environment before claiming a new accepted state.

Contributions must include deterministic correctness, isolated kernel measurements, and a real-vLLM result. A microbenchmark win alone is not an acceptance gate.
