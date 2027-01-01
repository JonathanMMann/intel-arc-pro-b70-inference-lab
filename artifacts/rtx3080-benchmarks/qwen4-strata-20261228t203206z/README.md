# Qwen4 Strata RTX 3080 measurements

NVIDIA reference control, excluded from matched B70 comparisons. These results describe the bounded shared-host profile.

| Workload | Successful runs | Decode median (range), tok/s | TTFT median (range), s |
|---|---:|---|---|
| chat_p512_g128_single | 3 | 88.348 (88.195–88.723) | 0.132 (0.132–1.120) |
| chat_p8192_g128_single | 3 | 80.846 (74.690–84.572) | 0.164 (0.144–9.295) |
| chat_p512_g128_parallel4 | 12 | 86.385 (82.147–102.710) | 2.089 (0.132–4.028) |
| llamaperf-standard-1 | 5 | 93.664 (91.632–102.922) | 1.001 (0.974–1.025) |
| llamaperf-depth-4000 | 3 | 99.678 (95.029–106.258) | 6.713 (6.478–6.717) |
| llamaperf-depth-16000 | 3 | 91.587 (91.321–93.841) | 25.482 (24.865–26.449) |
| llamaperf-depth-32000 | 3 | 89.684 (89.311–90.104) | 47.564 (47.222–57.568) |

See summary.json and the retained raw JSON/JSONL for every sample, exact input/output counts, failures and source hashes.

The configured window is 65,536; the depth sweep targets are approximately4K/16K/32K, with actual counts reported per run. Lab chat uses thinking off and its existing N/time formula; llamaperf uses its documented standard-1 and (N-1)/time formula. Canonical llamaperf prompt counts are medians of actual server counts; per-run token-count ranges are retained in summary.json. The four-client lab cell shares one decode slot; admission failures remain in the evidence. 

The existing B70 Qwen4 service and gateway remained running. The measured desktop process snapshot is in effective-settings.json; the profile records whether applications were closed for this cohort. B70 file-cache occupancy can change during image/model acquisition, preparation and sustained benchmarking; the first/last measurement samples are retained in summary.json. Preserving its running process does not establish zero cache or I/O impact. Resource samples cover the measurement interval at five-second resolution; short peaks can be missed. No host cache flush was performed.

An initial broadly worded conversation-recall check failed. A clearer two-request ACK/codeword replay passed with actual prefix reuse. Both the failure and the successful replay are retained; API compatibility is not a claim of reliable task accuracy.

No automatic reboot startup or restart is configured. Model adapter: none. See effective-settings.json for bounded RAM, CPU, SSD and CUDA settings.
