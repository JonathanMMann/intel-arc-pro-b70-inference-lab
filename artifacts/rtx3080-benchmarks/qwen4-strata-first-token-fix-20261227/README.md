# RTX 3080 measured transfer bottleneck — 2026-12-27

Normal preset retained unchanged. Clean final control: 3.234s short TTFT, 9.771s at4K, 105.69tok/s short generation. RAM tracking produced only a modest short-prompt improvement with essentially unchanged4K; it is not validated at longer depths. Official engine0.1.94 and helper affinity did not resolve the bottleneck. A diagnostic byte counter measured1.74–1.80GB requested host-to-GPU copies before the first token; this current Gen3x1 request path cannot carry that volume within the reference465ms. The next decisive test is a physical move to the available Gen4x4 port, subject to physical clearance and separately authorized shutdown/restart. No B70 interruption or shutdown was performed. The latency target is not fixed.

| Profile | Prompt size | Runs | TTFT median (range), s | Generation median, tok/s | Instrumented |
|---|---|---:|---:|---:|---|
| copy-counter | short | 2 | 3.211 (3.141–3.282) | 108.11 | True |
| copy-counter | 4000 | 2 | 9.744 (9.699–9.789) | 103.01 | True |
| engine0194 | short | 5 | 3.233 (3.205–3.244) | 101.87 | False |
| engine0194 | 4000 | 2 | 9.818 (9.776–9.861) | 101.85 | False |
| final-control-fix | short | 5 | 3.234 (3.219–3.240) | 105.69 | False |
| final-control-fix | 4000 | 2 | 9.771 (9.766–9.777) | 99.28 | False |
| helper-spread | short | 2 | 3.153 (3.137–3.169) | 105.68 | False |
| helper-spread | 4000 | 2 | 9.714 (9.684–9.743) | 105.11 | False |
| ram-prompt | short | 5 | 3.037 (3.003–3.153) | 114.37 | False |
| ram-prompt | 4000 | 2 | 9.694 (9.690–9.699) | 112.88 | False |
| ram-tracking | short | 5 | 3.127 (3.016–3.263) | 107.01 | False |
| ram-tracking | 4000 | 2 | 9.656 (9.621–9.691) | 105.29 | False |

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

## Measured transfer volume and next test

A successful-copy counter measured 1.74–1.80GB of host-to-device submissions before the first streamed token for fresh 594–595-token prompts. The Gen3x1 encoding-only ceiling is 0.985GB/s, implying 1.77–1.82s just to carry that volume. A separate 3,609–3,610-token diagnostic measured 6.37–6.41GB, implying 6.47–6.51s of transfers; observed TTFT was 9.22–9.24s. Zero CUDA copy failures and zero CPU quota throttling were recorded. Bytes are decimal GB. Submissions are a diagnostic lower bound on API-visible requested traffic, not a complete bus counter; see copy-transfer-analysis.json for scope and timing caveats.

Read-only PCIe topology confirms the current chipset port itself supports only Gen3x1. The board is ASUS B650E MAX GAMING WIFI W; its PCIEX16(G4) expansion slot supports Gen4x4 and its corresponding software port appears empty. Physical clearance remains unknown. The next decisive test is to move only the3080 to that slot during separately authorized maintenance, then remeasure and retune CPU/GPU prompt sharing. B70 stays in its primary slot. No BIOS/driver changes or shutdown were performed.

[ASUS expansion-slot specifications](https://www.asus.com/motherboards-components/motherboards/others/b650e-max-gaming-wifi/techspec/).

Enabling usage tracking makes RAM adaptation active; the clean short-prompt screening median improved modestly to3.037s, while4K remained9.694s. It has not been validated at16K/32K and is not adopted. The verified official0.1.94 CUDA13 engine did not improve performance (3.233s short,9.818s4K). Spreading helper threads did not help either. The original normal profile is retained. None of these measurements reproduces the reference465ms TTFT or179.9tok/s generation; no new full suite or ProxBench is implied.
