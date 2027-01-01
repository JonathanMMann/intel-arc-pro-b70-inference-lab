# Qwen4 Strata RTX 3080 measurements

NVIDIA reference control, excluded from matched B70 comparisons. These results describe the bounded shared-host profile.

| Workload | Successful runs | Decode median (range), tok/s | TTFT median (range), s |
|---|---:|---|---|
| chat_p512_g128_single | 3 | 110.664 (91.760–115.048) | 0.120 (0.118–2.367) |
| chat_p8192_g128_single | 3 | 111.591 (98.187–116.598) | 0.130 (0.130–9.129) |
| chat_p512_g128_parallel4 | 12 | 111.434 (105.069–126.589) | 2.005 (0.120–4.830) |
| llamaperf-standard-1 | 5 | 110.786 (104.068–113.233) | 2.817 (2.757–2.857) |
| llamaperf-depth-4000 | 3 | 107.779 (105.220–111.564) | 8.744 (8.722–8.781) |
| llamaperf-depth-16000 | 3 | 99.068 (97.557–107.663) | 27.340 (27.330–27.520) |
| llamaperf-depth-32000 | 3 | 93.467 (89.431–97.896) | 52.024 (51.997–52.562) |

See summary.json and the retained raw JSON/JSONL for every sample, exact input/output counts, failures and source hashes.

The configured window is 65,536; the depth sweep targets are approximately4K/16K/32K, with actual counts reported per run. Lab chat uses thinking off and its existing N/time formula; llamaperf uses its documented standard-1 and (N-1)/time formula. Canonical llamaperf prompt counts are medians of actual server counts; per-run token-count ranges are retained in summary.json. The four-client lab cell shares one decode slot; admission failures remain in the evidence. 

The existing B70 Qwen4 service, gateway, and Blender remained open. B70 file-cache occupancy decreased during image/model acquisition, preparation and sustained benchmarking; the first/last measurement samples are retained in summary.json. Preserving its running process does not establish zero cache or I/O impact. Resource samples cover the measurement interval at five-second resolution; short peaks can be missed. No host cache flush was performed.

An initial broadly worded conversation-recall check failed. A clearer two-request ACK/codeword replay passed with actual prefix reuse. Both the failure and the successful replay are retained; API compatibility is not a claim of reliable task accuracy.

No automatic reboot startup or restart is configured. Model adapter: none. See effective-settings.json for bounded RAM, CPU, SSD and CUDA settings.
