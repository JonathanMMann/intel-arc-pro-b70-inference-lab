# RTX 3080 first-token bottleneck — 2026-12-27

The main delay is model-data movement and the restoration of borrowed GPU expert-cache workspace. Dedicated prompt workspace reduced the short standard workload to 2.176s, but regressed4K to 12.839s and16K to 48.991s. A narrower cached CPU cutoff measured 2.374s at 99.95tok/s and passed seven functional checks, but4K rose to 11.154s. Both remain diagnostic alternatives. The normal preset was restored: five measured standard requests gave 3.226s TTFT and 106.27tok/s;4K gave 9.752s. No candidate delivered an overall first-token improvement across the measured depths.

| Profile | Prompt size | Runs | TTFT median (range), s | Generation median, tok/s | Instrumented |
|---|---|---:|---:|---:|---|
| adaptive-cached-clean | short | 2 | 2.940 (2.836–3.043) | 101.50 | False |
| adaptive-cached-clean | 4000 | 2 | 11.072 (11.007–11.137) | 100.57 | False |
| cached-share-trace | short | 2 | 3.206 (2.652–3.760) | 101.68 | True |
| cached-share-trace | 4000 | 2 | 13.776 (13.408–14.144) | 92.29 | True |
| current-trace | short | 2 | 3.302 (3.241–3.364) | 100.63 | True |
| current-trace | 4000 | 2 | 9.765 (9.761–9.770) | 100.23 | True |
| cutoff128-clean | short | 5 | 2.374 (2.324–2.527) | 99.95 | False |
| cutoff128-clean | 4000 | 2 | 11.154 (11.145–11.163) | 97.54 | False |
| final-control | short | 5 | 3.226 (3.211–3.323) | 106.27 | False |
| final-control | 4000 | 2 | 9.752 (9.749–9.755) | 104.89 | False |
| matched-current | short | 2 | 3.375 (3.258–3.493) | 107.04 | False |
| matched-current | 4000 | 2 | 9.794 (9.768–9.820) | 104.08 | False |
| native-share-trace | short | 2 | 3.298 (3.275–3.322) | 105.84 | True |
| native-share-trace | 4000 | 2 | 9.789 (9.780–9.798) | 103.50 | True |
| owned-balanced-clean | short | 2 | 2.952 (2.467–3.437) | 81.32 | False |
| owned-balanced-clean | 4000 | 2 | 9.434 (9.410–9.457) | 77.86 | False |
| owned-direct-clean | short | 2 | 3.938 (3.933–3.944) | 67.88 | False |
| owned-direct-clean | 4000 | 2 | 8.829 (8.788–8.871) | 70.88 | False |
| owned-shared-clean | short | 5 | 2.176 (2.026–2.431) | 89.41 | False |
| owned-shared-clean | 4000 | 2 | 12.839 (12.508–13.170) | 87.21 | False |
| owned-shared-clean | 16000 | 2 | 48.991 (48.791–49.190) | 88.63 | False |
| owned1024-trace | short | 2 | 1.971 (1.966–1.976) | 89.75 | True |
| owned1024-trace | 4000 | 2 | 14.039 (14.015–14.064) | 103.80 | True |

## Interpretation

- Primary metric is request start to first reasoning/content token. High server default, MTP4, same model revision and UD-IQ4_XS throughout.
- Every prompt starts with a fresh nonce; actual token counts and every measured run are retained. The 64K window is capacity, not benchmark prompt depth.
- Two-run arms are screening diagnostics; five-run standard-1 arms use one warmup and five measured requests. Depth screens use two measured requests per depth.
- Native prefill timers and STRATA_TRACE are diagnostic instrumentation. Their measurements are excluded from canonical clean throughput records.
- Native phase labels include host/submission stalls between CUDA events. The combine bucket includes CPU completion waits and CPU-result transfers; it is not pure GPU arithmetic.
- The host staging field can be cumulative across requests. It must not be added to the GPU timeline or interpreted as a disjoint per-request stage.
- B70, gateway and router remain running. CPU/RAM/SSD are shared. Sampled resource telemetry can miss peaks; continued B70 uptime is not a matched B70 performance measurement.
- The external 465ms report is a short standard workload. It does not establish 4K/16K/32K reference first-token times.
- Existing full-suite and ProxBench artifacts keep their frozen configurations. This diagnostic artifact does not relabel those results.
