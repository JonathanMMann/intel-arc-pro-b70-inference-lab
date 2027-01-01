# Qwen4 Strata RTX 3080 measurements

NVIDIA reference control, excluded from matched B70 comparisons. These results describe the bounded shared-host profile.

| Workload | Successful runs | Decode median (range), tok/s | TTFT median (range), s |
|---|---:|---|---|
| chat_p512_g128_single | 3 | 110.671 (90.794–114.721) | 0.122 (0.119–2.491) |
| chat_p8192_g128_single | 3 | 105.063 (91.807–109.450) | 0.130 (0.130–9.196) |
| chat_p512_g128_parallel4 | 12 | 116.258 (111.833–121.274) | 2.045 (0.119–4.803) |
| llamaperf-standard-1 | 5 | 107.010 (94.371–115.287) | 2.837 (2.786–2.866) |
| llamaperf-depth-4000 | 3 | 112.987 (102.583–116.273) | 9.214 (9.104–9.229) |
| llamaperf-depth-16000 | 3 | 103.659 (102.075–104.189) | 28.820 (28.788–28.871) |
| llamaperf-depth-32000 | 3 | 94.227 (89.493–97.376) | 55.364 (55.099–55.498) |

See summary.json and the retained raw JSON/JSONL for every sample, exact input/output counts, failures and source hashes.

The configured window is 65,536; the depth sweep targets are approximately4K/16K/32K, with actual counts reported per run. Lab chat uses thinking off and its existing N/time formula; llamaperf uses its documented standard-1 and (N-1)/time formula. Canonical llamaperf prompt counts are medians of actual server counts; per-run token-count ranges are retained in summary.json. The four-client lab cell shares one decode slot; admission failures remain in the evidence. 

The existing B70 Qwen4 service, gateway, and Blender remained open. B70 file-cache occupancy decreased during image/model acquisition, preparation and sustained benchmarking; the first/last measurement samples are retained in summary.json. Preserving its running process does not establish zero cache or I/O impact. Resource samples cover the measurement interval at five-second resolution; short peaks can be missed. No host cache flush was performed.

An initial broadly worded conversation-recall check failed. A clearer two-request ACK/codeword replay passed with actual prefix reuse. Both the failure and the successful replay are retained; API compatibility is not a claim of reliable task accuracy.

No automatic reboot startup or restart is configured. Model adapter: none. See effective-settings.json for bounded RAM, CPU, SSD and CUDA settings.
