# RTX 3080 short-prompt latency diagnostics — 2026-12-28

Under-one-second target remains unmet. Best exploratory short result: 1.385s median (five runs,1.368–1.415s),111.35tok/s, but4K TTFT regressed to13.587s versus the retained8.744s. Independent input-only cache calibration:1.476s short and13.403s4K; rejected. No candidate adopted. Retained released0.1.93 profile restored, seven functional checks and Pi/Hermes checks passed; protected service IDs/start times unchanged and desktop services restored. A default-off CPU-result transfer patch is prepared but unbuilt; explicit user authorization is required to override the original no-custom-engine instruction.

| Profile | Prompt size | Runs | TTFT median (range), s | Generation median, tok/s | Instrumented |
|---|---|---:|---:|---:|---|
| aux-core7-recheck | short | 2 | 1.515 (1.486–1.545) | 119.57 | False |
| batch-buffered-long | short | 2 | 1.924 (1.898–1.951) | 111.70 | False |
| batch-buffered-long | 4000 | 2 | 10.473 (9.861–11.085) | 114.18 | False |
| buf-aux-auto | short | 2 | 1.497 (1.486–1.508) | 118.83 | False |
| buf-aux-core7 | short | 2 | 1.509 (1.483–1.536) | 124.59 | False |
| buf-avx2 | short | 2 | 1.522 (1.506–1.539) | 113.81 | False |
| buf-combined-five | short | 5 | 1.385 (1.368–1.415) | 111.35 | False |
| buf-combined-five | 4000 | 2 | 13.587 (13.549–13.625) | 110.50 | False |
| buf-dep0 | short | 2 | 1.564 (1.515–1.613) | 110.95 | False |
| buf-engine0194-prepared | short | 2 | 1.469 (1.444–1.495) | 116.20 | False |
| buf-layer-major-long | short | 2 | 1.471 (1.441–1.502) | 108.60 | False |
| buf-layer-major-long | 4000 | 2 | 13.632 (13.614–13.649) | 110.52 | False |
| buf-nohost | short | 2 | 1.563 (1.545–1.580) | 113.87 | False |
| buf-rtxexact | short | 2 | 1.426 (1.405–1.446) | 112.14 | False |
| buf-share05 | short | 2 | 5.565 (5.551–5.578) | 114.21 | False |
| buf-share075 | short | 2 | 3.099 (3.082–3.117) | 113.57 | False |
| buf-spin50 | short | 2 | 1.483 (1.475–1.491) | 115.99 | False |
| buf-tasks128 | short | 2 | 1.445 (1.430–1.459) | 117.37 | False |
| buf-workers11 | short | 2 | 1.814 (1.776–1.852) | 107.73 | False |
| corpus-balanced | short | 2 | 2.515 (2.479–2.552) | 93.69 | False |
| corpus-balanced | 4000 | 2 | 9.260 (8.603–9.918) | 105.04 | False |
| corpus-short-five | short | 5 | 1.476 (1.445–1.551) | 97.49 | False |
| corpus-short-five | 4000 | 2 | 13.403 (13.394–13.412) | 94.68 | False |
| current-breakdown | short | 2 | 2.882 (2.853–2.911) | 108.22 | True |
| current-breakdown | 4000 | 2 | 8.843 (8.812–8.873) | 103.82 | True |
| cutoff128 | short | 2 | 2.902 (2.823–2.980) | 107.80 | False |
| cutoff128 | 4000 | 2 | 8.921 (8.867–8.975) | 117.06 | False |
| cutoff160 | short | 2 | 2.907 (2.877–2.938) | 109.33 | False |
| cutoff160 | 4000 | 2 | 8.827 (8.810–8.845) | 96.24 | False |
| dot0-copy-screen | short | 2 | 2.312 (2.282–2.343) | 125.14 | True |
| gpu-learning | short | 5 | 2.769 (2.662–2.961) | 114.82 | False |
| gpu-learning | 4000 | 2 | 8.650 (8.602–8.699) | 113.61 | False |
| gpu-learning-after-mixed | short | 5 | 2.646 (2.608–2.691) | 135.44 | False |
| gpu-learning-after-mixed | 4000 | 2 | 8.865 (8.840–8.890) | 121.16 | False |
| os-balanced | short | 2 | 2.531 (2.492–2.569) | 117.57 | False |
| os-balanced | 4000 | 2 | 9.155 (8.839–9.470) | 112.09 | False |
| os-cache-five | short | 5 | 1.403 (1.361–1.437) | 108.05 | False |
| os-cache-five | 4000 | 2 | 13.511 (13.482–13.540) | 114.29 | False |
| own1024-exact | short | 2 | 2.305 (2.285–2.325) | 117.98 | False |
| own4096-exact | short | 2 | 2.686 (2.652–2.720) | 106.89 | False |
| own4096-exact | 4000 | 2 | 7.682 (7.674–7.690) | 96.17 | False |
| own640-buffered | short | 2 | 1.484 (1.464–1.505) | 114.16 | False |
| own640-buffered-trace | short | 2 | 1.498 (1.482–1.515) | 113.33 | True |
| own640-exact | short | 2 | 1.640 (1.620–1.660) | 119.47 | False |
| own640-nt512 | short | 2 | 1.647 (1.620–1.673) | 122.95 | False |
| owned-input-learned | short | 2 | 1.844 (1.805–1.884) | 121.82 | False |
| owned-input-learned | 4000 | 2 | 13.742 (13.721–13.764) | 118.76 | False |
| prefill-frozen-avx2 | short | 2 | 2.325 (2.319–2.330) | 122.58 | False |
| prefill-frozen-avx2 | 4000 | 2 | 8.492 (8.492–8.492) | 118.18 | False |
| prefill-frozen-dot0 | short | 5 | 2.312 (2.291–2.329) | 121.73 | False |
| prefill-frozen-dot0 | 4000 | 2 | 8.421 (8.394–8.448) | 118.05 | False |
| prefill-learning-heldout | short | 5 | 2.445 (2.416–2.692) | 118.70 | False |
| prefill-learning-heldout | 4000 | 2 | 8.446 (8.444–8.448) | 136.38 | False |
| prefill-learning-start | short | 2 | 2.666 (2.578–2.754) | 133.57 | False |
| routing-screen | short | 2 | 2.567 (2.550–2.584) | 113.08 | True |
| unpinned-resident | short | 2 | 1.385 (1.371–1.399) | 116.91 | False |
| window-dot0-cpus10 | short | 2 | 2.309 (2.294–2.325) | 123.27 | False |
| window-dot0-cpus10 | 4000 | 2 | 8.381 (8.374–8.387) | 122.75 | False |
| window-native-phase | short | 2 | 2.388 (2.362–2.414) | 116.11 | True |
| window16 | short | 2 | 2.625 (2.609–2.641) | 153.64 | False |
| window16 | 4000 | 2 | 8.697 (8.665–8.728) | 145.36 | False |
| window16-workers11 | short | 2 | 2.684 (2.680–2.687) | 154.94 | False |
| window16-workers11 | 4000 | 2 | 8.998 (8.985–9.011) | 146.08 | False |
| windowread-learned | short | 2 | 2.712 (2.688–2.737) | 152.85 | False |
| windowread-learned | 4000 | 2 | 8.713 (8.712–8.714) | 136.29 | False |

## Interpretation

- Primary metric is request start to first reasoning/content token. High server default, MTP enabled with the observed per-group settings, same model revision and UD-IQ4_XS throughout.
- Every prompt starts with a fresh nonce; actual token counts and every measured run are retained. The 64K window is capacity, not benchmark prompt depth.
- Two-run arms are screening diagnostics; five-run standard-1 arms use one warmup and five measured requests. Depth screens use two measured requests per depth.
- Native timers, STRATA_TRACE and the CUDA copy counter are diagnostic instrumentation. Their measurements are excluded from canonical clean throughput records.
- Native phase labels include host/submission stalls between CUDA events. The combine bucket includes CPU completion waits and CPU-result transfers; it is not pure GPU arithmetic.
- The host staging field can be cumulative across requests. It must not be added to the GPU timeline or interpreted as a disjoint per-request stage.
- B70, gateway and router remain running. CPU/RAM/SSD are shared. Sampled resource telemetry can miss peaks; continued B70 uptime is not a matched B70 performance measurement.
- The external 465ms report is a short standard workload. It does not establish 4K/16K/32K reference first-token times.
- Existing full-suite and ProxBench artifacts keep their frozen configurations. This diagnostic artifact does not relabel those results.
- This is a tuning cohort. Earlier adaptive expert placements had benchmark exposure; fresh nonces prevent prefix reuse but do not make those placements independent. The historical folder name prefill-learning-heldout is not a held-out-validation claim.
- Only corpus-short-five and corpus-balanced use the separate 20-text, input-only placement frozen before these measurements; its corpus has no 12-word overlap with the pinned passage. Model weights are unchanged.
- The 1.385-second exploratory short result regresses 4K TTFT. It was rejected for adoption. No configuration here reaches the under-one-second goal.

## Findings

The short-prompt target is still unmet. The best exploratory five-run result is **1.385s** (1.368–1.415s) with **111.35tok/s** generation. Its 4K latency is **13.587s**, compared with the retained profile's **8.744s**, so it was not adopted. The early learned placement had benchmark exposure; fresh request prefixes do not make it an independent validation. A separate cache profile calibrated only on 20 independent texts, frozen before measurement, achieved **1.476s** short and **13.403s** at4K. It also failed the goal.

The useful changes for the exploratory short path were retaining the GPU expert cache while using a smaller dedicated prompt workspace, buffered expert reads, and measured released runtime scheduling options. They trade away long-prompt performance. More workers, alternative CPU shares, affinity changes, larger RAM requests, and the newer released0.1.94 engine did not provide a qualifying improvement. The older0.1.77 test was rejected before scoring because it changed requested MTP4 toMTP3. The10.5GiB resident-budget attempt was rejected by the unmodified startup RAM guard.

The copy counter measured roughly384–387MB CPU→GPU and195MB GPU→CPU before the first token in the smaller-workspace path. About150MB of additional default-direction copies is unclassified and must not be counted as CPU→GPU. Native timing puts about88% of the remaining timeline in combine, which includes waiting for CPU experts and uploading their results. These are instrumented diagnostics, not clean benchmark results.

A bounded affinity test confirmed new per-layer helpers inherit the host-core mask, but moving those helpers to a spare core failed to improve latency. CPU sampling also found substantial worker idle/spin time; that is sampled CPU activity, not a proof that it occupies the same fraction of wall time. OS-managed expert mappings made more RAM reclaimable but did not solve first-token latency. No cache flush, driver change, PCIe register tweak, hardware relocation, or B70 restart was performed.

The next concrete proposal combines CPU expert contributions before uploading them and reuses Strata's existing peer-combine kernel. It preserves model weights and quantization but regroups FP32 arithmetic. Only its standalone CPU helper has been tested; no custom engine has been built or loaded. The original guide forbids a custom engine, so an explicit exception is pending before that experiment. It is not a measured inference improvement.

The retained official server has been restored and passed functional and Pi/Hermes checks. This artifact freezes the completed diagnostic cohort; it does not close the under-one-second goal, supersede the earlier full suite, or claim a new ProxBench result.
