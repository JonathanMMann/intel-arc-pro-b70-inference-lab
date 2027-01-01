# Qwen4 IQ4_XS: larger expert RAM cache

The user authorized closing optional desktop apps and an idle Codex terminal to free RAM for this test. B70 and the gateway retained their original container identities and start times.

| Profile | Actual expert RAM, MiB | Decode median (range), tok/s | TTFT median, s | Minimum available host RAM, GiB |
|---|---:|---:|---:|---:|
| expert-ram10g | 10239 | 46.31 (45.18–54.73) | 4.119 | 4.65 |
| closed-app-control | 6435 | 42.56 (40.49–46.72) | 6.350 | 8.42 |

All five measured samples, actual input/output counts, source hashes, effective runtime and sampled resources are retained. Each arm used the unchanged standard-1 defaults with a separate warmup. No public benchmark submission was made.

The larger cache reduced storage reads and prompt latency, but did not establish a path to100tok/s generation. The lighter original profile was restored. Complete off-GPU expert residency remains untested; the10GiB cache still leaves approximately1.7GiB in the file tier.

This narrows the earlier diagnosis: SSD expert reads are a prompt-latency bottleneck, but this RAM increase does not account for the missing generation throughput. No numeric PCIex1 penalty or single remaining cause is established.

## Conditions and limits

- Brave, Signal, JetBrains Toolbox, Manjaro Hello, Baloo and an older idle Codex terminal closed by explicit user authorization.
- B70, gateway, desktop and current agent session retained; no host-cache flush or unrelated inference restart.
- Candidate measured first; original RAM profile measured second, each with a fresh engine and one benchmark warmup.
- Same official engine0.1.93, CUDA image, model files,64K context,INT8 KV,MTP3,3CPU workers,direct expert reads and RAM_ADAPT1.
- Both arms observed2839 GPU expert slots/4613MiB,16384 GPU KV cells,prefill8192 and MTP maximum3.
- Pinned llamaperf-bench1.1.0 standard-1:450words,256output tokens,one warmup,five measured; default high reasoning.
- Per-request nonces cause small input token-count differences; actual server counts retained.
- Single shared host and sequential arms; active B70 load can vary. No matched B70 comparison or isolated hardware-penalty claim.
- Resource peaks sampled every5seconds during benchmark interval including warmup; peaks between samples may be missed.
- Raw client autodetection says llama.cpp; frozen runtime receipts establish that the actual engine is official Strata.
- The candidate has10GiB expert RAM, not complete11.74GiB CPU-complement residency. This does not rule out benefits from complete residency.
