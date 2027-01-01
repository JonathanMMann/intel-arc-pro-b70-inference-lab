# Qwen4 Strata RTX 3080 measurements

**Rejected configuration:** throughput was unacceptable. The imposed RAM and SSD read limits caused heavy expert paging. Retained as a negative result; the long ProxBench continuation was cancelled. Short diagnostics are being kept separately.

NVIDIA reference control, excluded from matched B70 comparisons. These results describe the bounded shared-host profile.

| Workload | Successful runs | Decode median (range), tok/s | TTFT median (range), s |
|---|---:|---|---|
| chat_p512_g128_single | 3 | 1.627 (1.001–1.783) | 2.987 (2.784–19.188) |
| chat_p8192_g128_single | 3 | 1.520 (1.359–1.564) | 4.455 (4.350–39.507) |
| chat_p512_g128_parallel4 | 12 | 2.090 (1.564–2.359) | 83.833 (3.601–170.159) |
| llamaperf-standard-1 | 5 | 1.845 (1.722–1.938) | 30.702 (29.804–31.085) |
| llamaperf-depth-4000 | 3 | 1.711 (1.685–1.863) | 44.607 (41.590–44.992) |
| llamaperf-depth-16000 | 3 | 1.787 (1.776–1.788) | 87.330 (85.639–87.689) |
| llamaperf-depth-32000 | 3 | 1.496 (1.380–1.508) | 138.900 (137.465–145.546) |

See summary.json and the retained raw JSON/JSONL for every sample, exact input/output counts, failures and source hashes.

The configured window is 65,536; the depth sweep targets are approximately4K/16K/32K, with actual counts reported per run. Lab chat uses thinking off and its existing N/time formula; llamaperf uses its documented standard-1 and (N-1)/time formula. Canonical llamaperf prompt counts are medians of actual server counts; per-run token-count ranges are retained in summary.json. The four-client lab cell shares one decode slot; admission failures remain in the evidence. 

The existing B70 Qwen4 service, gateway, and Blender remained open. B70 file-cache occupancy decreased during image/model acquisition, preparation and sustained benchmarking; the first/last measurement samples are retained in summary.json. Preserving its running process does not establish zero cache or I/O impact. Resource samples cover the measurement interval at five-second resolution; short peaks can be missed. No host cache flush was performed.

An initial broadly worded conversation-recall check failed. A clearer two-request ACK/codeword replay passed with actual prefix reuse. Both the failure and the successful replay are retained; API compatibility is not a claim of reliable task accuracy.

No automatic reboot startup or restart is configured. Model adapter: none. See effective-settings.json for bounded RAM, CPU, SSD and CUDA settings.
