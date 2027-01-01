# Qwen4 IQ4_XS: official engine comparison

Same requested model/revision/quantization; no adapter. This is a short diagnostic comparison, not the full benchmark suite.

| Engine / prompt | Decode tok/s, every run | Warm median tok/s | TTFT seconds, every run |
|---|---|---:|---|
| engine0189-clean-sort | 17.99, 32.24, 31.82 | 32.03 | 1.292, 0.198, 0.194 |
| engine0189-clean-code | 22.85, 28.61, 30.59 | 29.60 | 1.828, 0.180, 0.180 |
| engine0193-sort | 17.99, 34.37, 32.87 | 33.62 | 1.188, 0.200, 0.191 |
| engine0193-code | 21.88, 31.65, 33.83 | 32.74 | 1.888, 0.182, 0.176 |

The approximately100tok/s goal remains unmet.

Full per-request token usage, timings, sampled PCIe RX/TX, exact charged NVMe read deltas and source hashes are retained. Private effective run configs and full engine logs remain local; no alternate quant was downloaded or loaded.

One shared host; B70 actively serving; recorded CPU/IO may differ between runs.
Fresh engine processes but no host page-cache flush; first request and repeated-prefix samples separated.
NVML reports sampled20ms windows. These are not exact PCIe byte totals; the observer is present in both arms.
These are not the original high-reasoning llamaperf standard-1 workload; do not claim a speedup ratio against1.85tok/s.

## Additional settings tested and rejected

| Probe | Every decode sample, tok/s | Warm median, tok/s |
|---|---|---:|
| engine0193-cache-sort | 17.25, 28.79, 31.12 | 29.95 |
| engine0193-cache-code | 19.37, 29.59, 31.37 | 30.48 |
| engine0193-mtp2-sort | 15.61, 28.51, 28.99 | 28.75 |
| engine0193-mtp2-code | 16.90, 26.74, 28.97 | 27.85 |

Both variants were slower on these prompts and were discarded. No quantization change was made.

## Verified updated default

The normal64K preset is running on official0.2.41 / Control0.1.93 / Qwen4 engine0.1.93 with the requested IQ4_XS unchanged. All functional and Pi/Hermes compatibility checks passed; no client configuration was written. Missing credentials returned401, valid credentials200. Native MTP proposals were accepted. See verification.json, functional-0193.json and default-runtime.json.

The six preliminary old-engine requests affected by registry extraction are retained separately in excluded-attempts-summary.json and excluded-* files; they are not pooled with the clean comparison.
