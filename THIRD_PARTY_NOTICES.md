# Third-party references and notices

This repository does not redistribute unmodified upstream source trees, model weights, tokenizer assets, compiled extensions, container layers, or OpenVINO plugins.

The original and adapted Bonsai integration is informed by these separately licensed projects:

| Project | Revision | License |
|---|---|---|
| PrismML-Eng/Bonsai-demo | `17b143e` | Apache-2.0 |
| PrismML-Eng/llama.cpp | `9a9394a895b96003ca842a6041cb28ac49a108f7` | MIT |
| vllm-project/vllm | `4cc15f2121b3421478f3186aac38de901b4a44ef` | Apache-2.0 |
| vllm-project/vllm-xpu-kernels | `d7c35d281cf50564996fb0b9c41676b64f13f970` | Apache-2.0 |
| nxtlvlyt/qwen4-b70-xenithium (unofficial port of Niluthon/Xenithium) | `ef30542bbd7c4f1a3e9e35d90d9673c3b69f4c6d` | Apache-2.0 |
| Niluthon/Xenithium (AutoRound concurrency run) | `4acc33f37174a05d2a7ad1612480ff121a3c6e0c` | Apache-2.0 |

Their names identify interfaces, formats, and research provenance only; they do not imply endorsement. See [`docs/licensing-and-provenance.md`](docs/licensing-and-provenance.md) and its machine-readable manifest for file-level classification. Users download model artifacts and upstream runtimes separately under their respective terms.

The Xenithium token-count patch retains its upstream license and notices in
[`configs/qwen4-xenithium-xpu/`](configs/qwen4-xenithium-xpu/README.md).
The public-code document benchmark's request artifacts contain excerpts of that
pinned engine's source, under the same Apache-2.0 license and upstream notices.

The Nemo/Glimmer workflow downloads xe-serve, B-Line, and the public Glimmer
B70 recipe separately. The HTTP and native-counting patches are adapted
Apache-2.0 source; their license and attribution are in
[`configs/nemo-glimmer-b70/patches/`](configs/nemo-glimmer-b70/patches/NATIVE-TOKENIZE-NOTICE.md).
The Glimmer recipe is MIT licensed, and its engine patches retain Apache-2.0
terms. The QAT pack manifest contains file names, sizes and hashes only.
Model checkpoints, tokenizers and derived weight packs are downloaded into
the private runtime workspace under their publishers' terms.

The AutoRound configuration includes a native-tokenization compatibility patch
against the pinned upstream Xenithium revision. Its source identity and patch
hash are recorded in [the configuration](configs/qwen4-autoround-xenithium-b70/README.md).
The Apache-2.0 license text is retained with the [earlier Xenithium configuration](configs/qwen4-xenithium-xpu/LICENSE.upstream).
