# RTX 3080 Strata performance diagnostics

**Target approximately100 generation tokens/sec: not met.** Strata and the long benchmark continuation are stopped. No alternative model was downloaded or loaded.

These are short diagnostics, kept separately from the completed original suite. The original1.85 tok/s result is retained as a negative result. Different prompts/reasoning prevent a matched speedup ratio.

| Probe | Output tokens per run | Client decode tok/s, every run |
|---|---|---|
| adaptive-ram-14g | 512, 512 | 17.75, 34.51 |
| auto-workers-code-baseline | 512 | 23.04 |
| auto-workers-code-baseline-repeat | 512 | 30.37 |
| auto-workers-code-shorter-drafts | 512 | 26.12 |
| automatic-workers-14g | 512, 512 | 18.70, 34.46 |
| direct-14g-expert-7g | 128, 128 | 9.96, 19.34 |
| io-unlimited-10g | 128, 128 | 5.35, 6.22 |
| ram-14g-expert-7g | 128, 128 | 7.22, 12.09 |

The draft-confidence/PCIe coding candidate is bracketed by baseline requests. Its26.12 tok/s sits between23.04 and30.37 tok/s baseline samples during warmup; no tuning win is claimed. Automatic CPU workers likewise did not improve the warm sort result.

B70 and Blender stayed running. Small B70 liveness responses remained responsive; this is not a B70 performance non-interference benchmark. The host/GPU/IO are shared, and the earlier B70 file-cache reduction remains a limitation.

Raw public JSON is scrubbed for private credentials, local home/workspace paths, and GPU UUID. Source hashes and every measured run are in summary.json. Logs and complete resource telemetry remain private. No benchmark or quality score is fabricated for the cancelled full ProxBench.
