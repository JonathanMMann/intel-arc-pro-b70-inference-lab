# Qwen4 Strata RTX 3080 measurements

NVIDIA reference control, excluded from matched B70 comparisons. These results describe the bounded shared-host profile.

| Workload | Successful runs | Decode median (range), tok/s | TTFT median (range), s |
|---|---:|---|---|
| chat_p512_g128_single | 3 | 116.241 (101.495–116.374) | 0.119 (0.114–3.044) |
| chat_p8192_g128_single | 3 | 115.986 (97.693–118.583) | 0.128 (0.126–22.833) |
| chat_p512_g128_parallel4 | 12 | 119.570 (105.324–119.858) | 2.029 (0.116–5.484) |
| llamaperf-standard-1 | 5 | 103.377 (101.790–107.179) | 3.804 (3.772–3.999) |
| llamaperf-depth-4000 | 3 | 106.439 (98.434–110.151) | 19.625 (19.623–19.630) |
| llamaperf-depth-16000 | 3 | 96.294 (93.123–103.131) | 41.235 (41.225–41.262) |
| llamaperf-depth-32000 | 3 | 90.807 (88.353–94.098) | 80.459 (80.434–80.467) |

See summary.json and the retained raw JSON/JSONL for every sample, exact input/output counts, failures and source hashes.

The configured window is 65,536; the depth sweep targets are approximately4K/16K/32K, with actual counts reported per run. Lab chat uses thinking off and its existing N/time formula; llamaperf uses its documented standard-1 and (N-1)/time formula. Canonical llamaperf prompt counts are medians of actual server counts; per-run token-count ranges are retained in summary.json. The four-client lab cell shares one decode slot; admission failures remain in the evidence. 

The existing B70 Qwen4 service and gateway remained open; desktop apps and Blender were closed by user authorization. B70 file-cache occupancy decreased during image/model acquisition, preparation and sustained benchmarking; the first/last measurement samples are retained in summary.json. Preserving its running process does not establish zero cache or I/O impact. Resource samples cover the measurement interval at five-second resolution; short peaks can be missed. No host cache flush was performed.

An initial broadly worded conversation-recall check failed. A clearer two-request ACK/codeword replay passed with actual prefix reuse. Both the failure and the successful replay are retained; API compatibility is not a claim of reliable task accuracy.

No automatic reboot startup or restart is configured. Model adapter: none. See effective-settings.json for bounded RAM, CPU, SSD and CUDA settings.
