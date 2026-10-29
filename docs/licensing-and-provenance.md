# Licensing and provenance

Repository-original documentation, data, wrappers, and tooling are MIT licensed. The file-level audit is machine-readable in [`provenance-manifest.json`](provenance-manifest.json); it records classification, source repository, exact source path/commit, license, SHA-256, and public-tree modifications for every imported source file.

The concise upstream notice index is [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

The Bonsai implementation comes from the owner-controlled `vllm-bonsai-xpu` checkout at `a80bafe1ef99b2a9938ec6726fd519a8fd01ce0c`. Every commit in that checkout is authored by Jonathan Mann. Public-layout changes are limited to externalizing model/upstream paths, recovering the runnable package layout, pinning the recovered image digest, and preserving safety limits. The accepted implementation bytes are otherwise matched against the source checkout and hashed in the manifest.

The implementation is informed by, but does not vendor source trees from:

| Upstream | Revision | License | Use |
|---|---|---|---|
| PrismML-Eng/Bonsai-demo | `17b143e` | Apache-2.0 | model/artifact selection and Bonsai behavior reference |
| PrismML-Eng/llama.cpp | `9a9394a895b96003ca842a6041cb28ac49a108f7` | MIT | PQ2/PTQ1 byte layouts, FWHT ordering, CPU oracle, CUDA/SYCL prior art |
| vllm-project/vllm | `4cc15f2121b3421478f3186aac38de901b4a44ef` | Apache-2.0 | public loader, model, and quantization interfaces |
| vllm-project/vllm-xpu-kernels | `d7c35d281cf50564996fb0b9c41676b64f13f970` | Apache-2.0 | XPU custom-op conventions and GDN behavior reference |

No third-party-unmodified source file is currently redistributed. Model weights, tokenizer/model assets, compiled extensions, containers, and full upstream checkouts remain outside the public tree. Files whose origin or redistribution permission has not been reviewed remain excluded even when technically useful.

Git object recovery found unreachable commit `b8cd8cc43db1cadec2229211f50842043d2568f8`, an early correctness-first integration snapshot that embedded tokenizer and model-configuration assets. It is not part of the accepted `a80bafe…` history, and none of those assets were imported. Their redistribution status was not needed or assumed.
