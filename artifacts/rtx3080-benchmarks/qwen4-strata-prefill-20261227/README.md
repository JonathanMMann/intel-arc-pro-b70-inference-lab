# RTX 3080 prompt processing — 2026-12-27

The validated prompt-processing preset is now the normal profile. With High thinking and MTP4 unchanged, full-suite median fresh TTFT measured 9.775s at4K and 30.005s at16K, versus the matched control's 19.971s and 41.551s. The32K median was 57.059s. Standard-1 generation remained 104.45tok/s with 3.252s TTFT. The normal service was restarted, reverified and left running with the desktop panel restored.

[Validated full standard/depth suite](../qwen4-strata-20261227t203727z/README.md).

| Configuration | Request size | Measured runs | TTFT median (range), s | Prompt tok/s | Generation tok/s |
|---|---|---:|---:|---:|---:|
| baseline16k | short | 2 | 3.857 (3.724–3.990) | 151.61 | 102.70 |
| baseline16k | 16000 | 2 | 41.546 (41.288–41.804) | 384.83 | 95.30 |
| baseline4k | short | 2 | 3.967 (3.880–4.053) | 147.55 | 103.87 |
| baseline4k | 4000 | 2 | 19.934 (19.902–19.966) | 200.74 | 97.14 |
| cache20-4k | short | 2 | 3.951 (3.939–3.963) | 147.42 | 98.83 |
| cache20-4k | 4000 | 2 | 20.222 (20.159–20.285) | 198.18 | 105.05 |
| cpu-share-long16k | short | 2 | 3.296 (3.242–3.351) | 177.06 | 103.75 |
| cpu-share-long16k | 16000 | 2 | 30.198 (30.166–30.229) | 528.73 | 101.94 |
| cpu-share-long4k | short | 2 | 3.356 (3.347–3.365) | 174.02 | 102.76 |
| cpu-share-long4k | 4000 | 2 | 9.874 (9.851–9.897) | 403.34 | 101.24 |
| matched-control | short | 2 | 3.978 (3.835–4.121) | 147.26 | 101.23 |
| matched-control | 4000 | 2 | 19.971 (19.902–20.041) | 199.41 | 97.81 |
| matched-control | 16000 | 2 | 41.551 (41.348–41.755) | 382.68 | 93.89 |
| workspace896-16k | short | 2 | 3.616 (3.541–3.691) | 161.44 | 97.11 |
| workspace896-16k | 16000 | 2 | 32.056 (32.016–32.095) | 496.76 | 88.00 |

- Same base model, UD-IQ4_XS revision and MTP4; no adapter. High thinking remains the server default.
- Nonce at the beginning forces fresh prompt processing. Configured64K is a context capacity, not a filled benchmark prompt.
- Screening arms use two measured standard requests after one warmup, plus two measured requests at each requested depth. Every sample and actual token count is retained.
- The existing contiguous expert pack contains byte-identical experts from the same GGUF; the prior all-expert verification is included.
- B70 and gateway stay running. CPU, RAM and SSD are shared; uptime does not prove zero performance interference.
- Resource measurements are sampled every five seconds and can miss shorter peaks. File cache is reclaimable and is not additional pinned expert residency.
- Earlier full ProxBench results retain their frozen original configuration; this artifact does not relabel them as candidate results.
