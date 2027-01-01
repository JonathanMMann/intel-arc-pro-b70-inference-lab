# RTX 3080 software optimization on the existing connection — 2026-12-27

Selected software settings on the existing Gen3x1 connection: active RAM-cache tracking, official scratch-buffer reuse (STRATA_PF_ALIAS=1), and a192-token CPU prompt-work cutoff. Matched normal control versus validated candidate TTFT: short3.306→2.817s,4K9.792→8.744s,16K30.063→27.340s,32K57.257→52.024s. Short generation103.81→110.79tok/s. Every tested depth improves first-token latency without a material generation loss versus the normal control. Both candidates completed the full lab suite and publication gates; the final combination is selected for the normal preset. Model/revision/UD-IQ4_XS, High, MTP4,64K,512MiB VRAM reserve,4GiB host reserve and B70 configuration remain unchanged. The wider slot is physically blocked and relocation is ruled out. The465ms/179.9tok/s reference remains unmatched; no new ProxBench or128K validation is claimed.

| Profile | Prompt size | Runs | TTFT median (range), s | Generation median, tok/s | Instrumented |
|---|---|---:|---:|---:|---|
| alias-screen | short | 2 | 2.934 (2.842–3.025) | 101.77 | False |
| alias-screen | 4000 | 2 | 9.139 (9.125–9.154) | 105.69 | False |
| cutoff192-screen | short | 2 | 2.902 (2.836–2.968) | 108.68 | False |
| cutoff192-screen | 4000 | 2 | 8.788 (8.741–8.835) | 106.69 | False |
| matched-normal | short | 5 | 3.306 (3.211–3.368) | 103.81 | False |
| matched-normal | 4000 | 2 | 9.792 (9.774–9.810) | 100.35 | False |
| matched-normal | 16000 | 2 | 30.063 (30.052–30.073) | 96.88 | False |
| matched-normal | 32000 | 2 | 57.257 (57.091–57.423) | 91.76 | False |
| owned-alias-screen | short | 2 | 3.008 (2.962–3.053) | 82.41 | False |
| owned-alias-screen | 4000 | 2 | 8.227 (8.140–8.314) | 88.43 | False |
| ram-prompt-long | short | 5 | 3.088 (3.045–3.331) | 111.13 | False |
| ram-prompt-long | 4000 | 2 | 9.683 (9.675–9.691) | 106.51 | False |
| ram-prompt-long | 16000 | 2 | 29.744 (29.675–29.813) | 101.49 | False |
| ram-prompt-long | 32000 | 2 | 56.370 (56.334–56.407) | 93.68 | False |
| stage64-screen | short | 2 | 3.199 (3.198–3.200) | 107.17 | False |
| stage64-screen | 4000 | 2 | 9.801 (9.797–9.804) | 104.26 | False |

## Interpretation

- Primary metric is request start to first reasoning/content token. High server default, MTP4, same model revision and UD-IQ4_XS throughout.
- Every prompt starts with a fresh nonce; actual token counts and every measured run are retained. The 64K window is capacity, not benchmark prompt depth.
- Two-run arms are screening diagnostics; five-run standard-1 arms use one warmup and five measured requests. Depth screens use two measured requests per depth.
- Native timers, STRATA_TRACE and the CUDA copy counter are diagnostic instrumentation. Their measurements are excluded from canonical clean throughput records.
- Native phase labels include host/submission stalls between CUDA events. The combine bucket includes CPU completion waits and CPU-result transfers; it is not pure GPU arithmetic.
- The host staging field can be cumulative across requests. It must not be added to the GPU timeline or interpreted as a disjoint per-request stage.
- B70, gateway and router remain running. CPU/RAM/SSD are shared. Sampled resource telemetry can miss peaks; continued B70 uptime is not a matched B70 performance measurement.
- The external 465ms report is a short standard workload. It does not establish 4K/16K/32K reference first-token times.
- Existing full-suite and ProxBench artifacts keep their frozen configurations. This diagnostic artifact does not relabel those results.

## Findings

The user confirmed the wider slot is blocked. This pass keeps the existing Gen3x1 connection. The selected software settings make RAM-cache adaptation active, reuse temporary GPU buffers across disjoint lifetimes, and balance CPU prompt work with a192-token expert cutoff. The GPU cache keeps2839 slots; the4K temporary cache loan falls from948 slots (1.50GiB) to750 (1.19GiB). No model weights or quantization changed; no custom engine was built.

| Prompt target | Normal TTFT, s | Selected TTFT, s | Reduction | Normal generation, tok/s | Selected generation, tok/s |
|---|---:|---:|---:|---:|---:|
| short | 3.306 | 2.817 | 14.8% | 103.81 | 110.79 |
| 4000 | 9.792 | 8.744 | 10.7% | 100.35 | 107.78 |
| 16000 | 30.063 | 27.340 | 9.1% | 96.88 | 99.07 |
| 32000 | 57.257 | 52.024 | 9.1% | 91.76 | 93.47 |

Short workloads use five measured requests after a warmup. The matched depth control uses two measured requests per depth; selected full-suite depths use three. Actual prompt depths vary slightly and are retained in comparison.json and every raw sample. All performance rows here use High default and MTP4; the established18-run lab chat subset explicitly uses thinking off.

[Selected complete lab and pinned performance suite](../qwen4-strata-20261228t023448z/README.md). Both memory-reuse candidates passed functional and Pi/Hermes checks and the unchanged lab publication gates. The64K window remains capacity, not a filled64K test. No new ProxBench/128K result is claimed. The earlier byte counter described the preceding preset; it was not rerun for these new settings.

[Official released memory-reuse rules](https://github.com/Niko1221/Strata/blob/v0.2.41/engine/include/strata/core/pf_alias.hpp) are identified by URL/hash in source-receipt.json. The38 measured diagnostic/control requests and all rejected settings remain in this artifact; full-suite samples are frozen in their separate canonical artifacts.
