# Qwen4 AutoRound on Intel Arc Pro B70: January 1 run

This configuration identifies the measured run; it does not change the older
RTN configuration in `../qwen4-xenithium-xpu/`.

- GPU: one Intel Arc Pro B70, advertised 32 GB; reported device memory 33,557,450,752 bytes.
- Model: `nxtlvltech/Qwen4-35B-A3B-B-Line-int4`, revision `031439bdcdaacf3a9ff8b741cd2f23fef68917bd`.
- Weights identity: `98f669903ba207b9f216407331b8a51ddcb94790d8ac3401549662f325b8593f`.
- Engine: `Niluthon/Xenithium` at `4acc33f37174a05d2a7ad1612480ff121a3c6e0c`, build `4acc33f-tokenize1`.
- Runtime: oneAPI 2026.2, NEO 26.44.40734.8. The local image identity is pinned in [source-lock.json](source-lock.json); it is not a public registry download reference.
- DFlash2 drafter revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`, lookup4, adaptive depth0.
- 262,144-token per-request ceiling, 16 slots, 1,048,576-token shared KV pool observed, `int8-v4` KV, file PLE and 4 GiB prefix cache.
- Prefill chunk4096, ESIMD GEMM, XMX QSA, sample threads8, reserve2.5 GiB, `XEN_PREFILL_SHARE=0.33`, original default prefill stall100 ms.

[profile.json](profile.json) contains the exact environment and server arguments,
with the native tokenizer patch path made relative. [tokenize.patch](tokenize.patch)
adds native text-only token counts; generation kernels are unchanged. It is
adapted against the Apache-2.0 Xenithium source. The patch hash is retained in
the profile and source lock. No model weights or runtime binaries are vendored.

The profile's omitted `--prefill-stall-ms` selects this pinned build's original
100 ms default. The January 1 measurements use thinking off in the request,
with fresh and cached controls explicitly verified.

[Run evidence](../../artifacts/b70-benchmarks/qwen4-autoround-concurrency-20270101/README.md)
· [Generated charts and tables](../../docs/generated/concurrency.md)
· [Browser view](../../web/index.html)
