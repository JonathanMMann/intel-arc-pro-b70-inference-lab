# Bonsai 2 negative-results ledger

The detailed chronological ledger is retained in [`BENCHMARKS.md`](BENCHMARKS.md) and [`BONSAI_VLLM_NOTES.md`](BONSAI_VLLM_NOTES.md). Do not retry these approaches unchanged:

| Experiment | Outcome | Decision |
|---|---|---|
| Q8 activation / ESIMD / SLM path | correctness-valid but slower | rejected |
| DPAS/XMX tile variants | correctness or real-vLLM performance failure | rejected |
| Tiled cyclic GDN | correct but slower end-to-end | rejected |
| Permanent cache/repack/expansion | violates packed-model constraint | rejected by design |
| Paired `uint16` loads | exact output and kernel improvement | accepted |
| Vector-load FP32 decode | exact output and real-vLLM improvement | accepted |
