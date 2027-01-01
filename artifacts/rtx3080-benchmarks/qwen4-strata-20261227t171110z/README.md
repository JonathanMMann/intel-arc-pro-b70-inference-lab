# Qwen4 Strata RTX 3080 measurements

NVIDIA reference control, excluded from matched B70 comparisons. These results describe the bounded shared-host profile.

| Workload | Successful runs | Decode median (range), tok/s | TTFT median (range), s |
|---|---:|---|---|
| chat_p512_g128_single | 3 | 108.512 (105.769–111.043) | 0.115 (0.115–2.482) |
| chat_p8192_g128_single | 3 | 120.262 (80.623–122.874) | 0.128 (0.128–25.017) |
| chat_p512_g128_parallel4 | 12 | 108.375 (102.872–111.542) | 2.201 (0.117–5.407) |
| llamaperf-standard-1 | 5 | 100.888 (93.281–106.658) | 3.389 (3.385–3.399) |
| llamaperf-depth-4000 | 3 | 96.737 (93.586–101.003) | 21.309 (21.281–21.324) |
| llamaperf-depth-16000 | 3 | 89.443 (89.101–91.920) | 44.095 (44.093–44.128) |
| llamaperf-depth-32000 | 3 | 86.013 (83.931–86.062) | 83.329 (83.326–83.356) |

See summary.json and the retained raw JSON/JSONL for every sample, exact input/output counts, failures and source hashes.

The configured window is 65,536; the depth sweep targets are approximately4K/16K/32K, with actual counts reported per run. Lab chat uses thinking off and its existing N/time formula; llamaperf uses its documented standard-1 and (N-1)/time formula. Canonical llamaperf prompt counts are medians of actual server counts; per-run token-count ranges are retained in summary.json. The four-client lab cell shares one decode slot; admission failures remain in the evidence. 

The existing B70 Qwen4 service and gateway remained open; desktop apps and Blender were closed by user authorization. B70 file-cache occupancy decreased during image/model acquisition, preparation and sustained benchmarking; the first/last measurement samples are retained in summary.json. Preserving its running process does not establish zero cache or I/O impact. Resource samples cover the measurement interval at five-second resolution; short peaks can be missed. No host cache flush was performed.

An initial broadly worded conversation-recall check failed. A clearer two-request ACK/codeword replay passed with actual prefix reuse. Both the failure and the successful replay are retained; API compatibility is not a claim of reliable task accuracy.

No automatic reboot startup or restart is configured. Model adapter: none. See effective-settings.json for bounded RAM, CPU, SSD and CUDA settings.
