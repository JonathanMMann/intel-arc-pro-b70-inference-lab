# External B70 and Bonsai prior art

These projects are external work. Their measurements, implementations, and correctness claims are not results from this repository and are not merged into its canonical benchmark table.

## OpenVINO INTERNARY Bonsai path

The independently published [Bonsai 27B INTERNARY OpenVINO Arc model card](https://huggingface.co/Wondernutts/Bonsai-27B-INTERNARY-OpenVINO-Arc) describes a newer B70 implementation built around a custom OpenVINO 2026.2 Intel GPU plugin. It keeps the language projections packed at two bits per weight, uses native signed-U2 × signed-I8 DPAS for prefill, and a separate W2A16 decode path. Its published implementation pin is OpenVINO fork commit [`6339785dcd5a4356a01e8647afdac5a994363af7`](https://github.com/Wondernuttz/openvino/commit/6339785dcd5a4356a01e8647afdac5a994363af7), based on OpenVINO commit `52ddc07385712456dd9f8c5ecf05d7e49c6da329`.

That work reports clean-card Arc Pro B70 measurements and its own deterministic correctness and retrieval tests. It requires a patched plugin and is not stock OpenVINO. None of its throughput numbers are reproduced, imported, or presented here as Jonathan's measurement. Architecturally it is important prior art because it demonstrates that a wider graph/plugin integration and native packed U2 DPAS prefill can escape the scalar unpack/convert path that dominates this repository's vLLM/XPU experiment.

## Upstream llama.cpp backends

The [upstream llama.cpp OpenVINO backend documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENVINO.md) describes graph translation and compilation for Intel CPU, GPU, and NPU targets. The [upstream SYCL documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md) documents the separate oneAPI/SYCL backend. These are distinct from the out-of-tree vLLM/XPU Bonsai implementation in this repository.

The upstream [Intel-GPU SYCL performance discussion](https://github.com/ggml-org/llama.cpp/discussions/23313) contains community B70 results. Those results use different models, backends, versions, and harnesses; they are useful ecosystem context but are not directly comparable to the canonical owner measurements here.

## Comparison policy

External results enter this repository only as `external_community` records with their original methodology and provenance. They are never silently converted into owner measurements. No external Bonsai result is currently in `data/benchmarks.json`; the links above are a prior-art index, not a leaderboard.
