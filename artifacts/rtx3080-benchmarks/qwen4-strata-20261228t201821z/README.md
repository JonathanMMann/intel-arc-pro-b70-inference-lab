# Qwen4 Strata RTX 3080 measurements

NVIDIA reference control, excluded from matched B70 comparisons. These results describe the bounded shared-host profile.

| Workload | Successful runs | Decode median (range), tok/s | TTFT median (range), s |
|---|---:|---|---|
| chat_p512_g128_single | 3 | 89.539 (83.757–92.161) | 0.132 (0.132–1.154) |
| chat_p8192_g128_single | 3 | 80.847 (77.267–83.382) | 0.157 (0.144–9.379) |
| chat_p512_g128_parallel4 | 12 | 86.970 (78.600–102.888) | 1.886 (0.133–3.798) |
| llamaperf-standard-1 | 5 | 98.984 (90.320–101.533) | 1.041 (0.999–1.112) |
| llamaperf-depth-4000 | 3 | 102.214 (100.895–102.641) | 6.903 (6.722–7.028) |
| llamaperf-depth-16000 | 3 | 96.550 (87.120–105.602) | 25.314 (25.162–27.398) |
| llamaperf-depth-32000 | 3 | 87.389 (81.850–91.373) | 47.996 (47.728–60.758) |

See summary.json and the retained raw JSON/JSONL for every sample, exact input/output counts, failures and source hashes.

The configured window is 65,536; the depth sweep targets are approximately4K/16K/32K, with actual counts reported per run. Lab chat uses thinking off and its existing N/time formula; llamaperf uses its documented standard-1 and (N-1)/time formula. Canonical llamaperf prompt counts are medians of actual server counts; per-run token-count ranges are retained in summary.json. The four-client lab cell shares one decode slot; admission failures remain in the evidence. 

The existing B70 Qwen4 service and gateway remained running. The measured desktop process snapshot is in effective-settings.json; the profile records whether applications were closed for this cohort. B70 file-cache occupancy can change during image/model acquisition, preparation and sustained benchmarking; the first/last measurement samples are retained in summary.json. Preserving its running process does not establish zero cache or I/O impact. Resource samples cover the measurement interval at five-second resolution; short peaks can be missed. No host cache flush was performed.

An initial broadly worded conversation-recall check failed. A clearer two-request ACK/codeword replay passed with actual prefix reuse. Both the failure and the successful replay are retained; API compatibility is not a claim of reliable task accuracy.

No automatic reboot startup or restart is configured. Model adapter: none. See effective-settings.json for bounded RAM, CPU, SSD and CUDA settings.
