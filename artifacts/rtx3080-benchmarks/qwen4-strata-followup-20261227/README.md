# RTX 3080 follow-up — 2026-12-27

The original CUDA13 preset is retained. With the desktop panel restored, five fresh standard-1 runs with default High thinking measured 105.91tok/s median (95.78–113.46) and 3.801s median TTFT. MTP is active. The179.9tok/s/465ms external reference remains unmatched. No tested change gave a reproducible overall improvement.

| Test | Measured runs | Generation median (range), tok/s | Fresh TTFT median, s | Instrumented |
|---|---:|---:|---:|---|
| async-launch | 2 | 100.07 (98.37–101.78) | 3.956 | False |
| balanced-control | 5 | 102.98 (100.81–107.16) | 3.839 | False |
| cuda12 | 5 | 99.33 (96.29–109.89) | 3.836 | False |
| dedicated-helpers | 2 | 97.01 (96.59–97.42) | 3.864 | False |
| final-control | 5 | 105.91 (95.78–113.46) | 3.801 | False |
| force-avx2-settled | 5 | 97.20 (95.00–101.95) | 3.880 | False |
| full-ram (RAM request clamped) | 5 | 105.59 (98.03–107.26) | 3.677 | False |
| gpu-stage-trace | 2 | 95.09 (94.79–95.38) | 3.895 | True |
| mtp2 | 2 | 100.99 (100.75–101.24) | 3.922 | False |
| mtp3 | 5 | 102.23 (98.34–108.47) | 3.828 | False |
| mtp6 | 2 | 95.70 (94.47–96.94) | 3.907 | False |
| performance-hold | 5 | 101.44 (100.43–102.61) | 3.789 | False |
| prefill1024 | 2 | 102.44 (100.28–104.60) | 3.923 | False |
| prefill640 | 2 | 98.05 (97.87–98.22) | 3.826 | False |
| ram11 (RAM request clamped) | 5 | 105.05 (100.33–109.19) | 3.690 | False |
| reference0177-standard | 5 | 103.49 (98.97–113.58) | 4.263 | False |
| tasks8 | 2 | 100.05 (98.31–101.80) | 3.925 | False |
| zero-copy | 2 | 102.84 (95.13–110.55) | 3.924 | False |

The 18GiB-cap ram11 and full-ram requests were clamped by the engine to about10.2GiB. They are not full-residency tests. The separate20GiB-cap attempt actually loaded11.75GiB, but the host-RAM guard stopped it. Its two partial measured runs and three failures are retained in full-ram20g-client.json and excluded from clean throughput records.

- Same base-model GGUF revision, UD-IQ4_XS, no adapter. MTP enabled; default High reasoning for llamaperf.
- Five measured runs plus one warmup are standard-1; two-run screens are custom diagnostics.
- Reference engine0.1.77 and its matching Terminal were recovered unchanged from hash-verified official release layers. The base container remains the current official CUDA image.
- The old launcher sets MTP spec3. A current-engine spec3 arm provides the matched comparison; other runtime defaults can still differ.
- B70, gateway and router remain running on the shared host; optional desktop apps were closed. This is not an isolated B70 comparison.
- Resource telemetry is sampled every five seconds and can miss shorter peaks. Instrumented runs are excluded from clean throughput records.
- No physical PCIe x1-versus-x16 comparison was performed. This session does not establish a universal lane-width penalty.
