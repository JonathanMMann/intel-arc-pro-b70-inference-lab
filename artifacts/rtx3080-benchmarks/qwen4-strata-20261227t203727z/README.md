# Qwen4 Strata RTX 3080 measurements

NVIDIA reference control, excluded from matched B70 comparisons. These results describe the bounded shared-host profile.

| Workload | Successful runs | Decode median (range), tok/s | TTFT median (range), s |
|---|---:|---|---|
| chat_p512_g128_single | 3 | 116.488 (97.626–116.634) | 0.114 (0.114–2.664) |
| chat_p8192_g128_single | 3 | 112.521 (100.067–118.154) | 0.126 (0.126–9.970) |
| chat_p512_g128_parallel4 | 12 | 116.283 (98.310–117.038) | 2.150 (0.116–5.223) |
| llamaperf-standard-1 | 5 | 104.455 (103.684–106.577) | 3.252 (3.226–3.284) |
| llamaperf-depth-4000 | 3 | 102.625 (96.869–103.438) | 9.775 (9.752–9.790) |
| llamaperf-depth-16000 | 3 | 96.861 (87.688–98.514) | 30.005 (29.939–30.073) |
| llamaperf-depth-32000 | 3 | 90.181 (90.061–90.542) | 57.059 (56.793–57.239) |

See summary.json and the retained raw JSON/JSONL for every sample, exact input/output counts, failures and source hashes.

The configured window is 65,536; the depth sweep targets are approximately4K/16K/32K, with actual counts reported per run. Lab chat uses thinking off and its existing N/time formula; llamaperf uses its documented standard-1 and (N-1)/time formula. Canonical llamaperf prompt counts are medians of actual server counts; per-run token-count ranges are retained in summary.json. The four-client lab cell shares one decode slot; admission failures remain in the evidence. 

The existing B70 Qwen4 service and gateway remained open; desktop apps and Blender were closed by user authorization. B70 file-cache occupancy decreased during image/model acquisition, preparation and sustained benchmarking; the first/last measurement samples are retained in summary.json. Preserving its running process does not establish zero cache or I/O impact. Resource samples cover the measurement interval at five-second resolution; short peaks can be missed. No host cache flush was performed.

An initial broadly worded conversation-recall check failed. A clearer two-request ACK/codeword replay passed with actual prefix reuse. Both the failure and the successful replay are retained; API compatibility is not a claim of reliable task accuracy.

No automatic reboot startup or restart is configured. Model adapter: none. See effective-settings.json for bounded RAM, CPU, SSD and CUDA settings.
