# Qwen4 UD-IQ4_XS on RTX 3080: isolated CUDA control

## Software optimization on the existing connection — December27

The normal preset now uses active RAM-cache tracking, official temporary GPU
buffer reuse (`STRATA_PF_ALIAS=1`), and a192-token CPU prompt-work cutoff.
The wider slot is physically blocked; the3080 stays on its existing connection.

| Prompt target | Normal control TTFT, s | Selected TTFT, s | Reduction |
|---|---:|---:|---:|
| short | 3.306 | 2.817 | 14.8% |
| 4000 | 9.792 | 8.744 | 10.7% |
| 16000 | 30.063 | 27.340 | 9.1% |
| 32000 | 57.257 | 52.024 | 9.1% |

Short generation improved from103.81 to110.79tok/s. All tested depths improve
first-token latency versus the matched normal control. The selected settings
passed the established18-run lab chat subset, pinned standard-1 and4K/16K/32K
suite, seven functional/capability checks, Pi/Hermes checks and publication gates.
The lab chat subset uses thinking off; standard/depth performance uses High.
Depth targets are approximate; every actual token count and every run is saved.

The temporary4K cache loan falls from948 to750 slots (1.50→1.19GiB), leaving
more cached model data in the GPU while reading a prompt. Model/revision and
UD-IQ4_XS, High default, MTP4,64K context, INT8 KV, one slot, vision off,18GiB
host-memory cap,10GiB resident experts,512MiB VRAM reserve,4GiB host reserve
and the shared GPU lease remain in place. B70/gateway/router and driver are
preserved; no other apps were closed in this pass. No reboot autostart is enabled.

The465ms/179.9tok/s reference remains unmatched. No new ProxBench score or128K
validation is claimed for these settings. The preceding byte-counter probe used
the previous preset and was not rerun on the selected configuration.

[All38 diagnostic/control measurements and rejected settings](../../artifacts/rtx3080-benchmarks/qwen4-strata-fixed-link-20261227/README.md) and
[selected full-suite results](../../artifacts/rtx3080-benchmarks/qwen4-strata-20261228t023448z/README.md).

Normal menu/start/status/stop commands are unchanged. Rollback settings are
`profile-before-fixedlink20261227.json` in the local profile directory; stop the
current service before choosing a different profile.

## Measured transfer bottleneck — December27 follow-up

The preceding preset was verified at **3.234s short TTFT,
9.771s at4K,105.69tok/s short generation**. High thinking, MTP4 and64K remain
enabled. B70/gateway/router identities and start times are unchanged; final
available host RAM was4.64GiB. The temporary copy counter is removed.

The diagnostic counter measured1.74–1.80GB of host-to-GPU copy submissions
before the first token for fresh594–595-token prompts. The Gen3x1 encoding-only
ceiling implies1.77–1.82s to carry that volume. A separate3,609–3,610-token
diagnostic submitted6.37–6.41GB, corresponding to6.47–6.51s of transfers;
observed TTFT was9.22–9.24s. These observations include instrumentation and
count successful runtime submissions, not every bus transaction.

The current chipset port supports only Gen3x1. The ASUS B650E MAX GAMING WIFI W
also has a PCIEX16(G4), Gen4x4 slot whose software port appears empty. Physical
clearance was subsequently confirmed blocked by the user. Relocation is ruled
out; follow-up work optimizes the existing Gen3x1 connection. No shutdown or B70
interruption was performed. Wider-slot performance remains unmeasured.

RAM tracking screened at3.037s short /9.694s4K, a modest improvement lacking
longer-depth validation. Official engine0.1.94 screened at3.233s /9.818s;
helper-thread changes did not help. None replaces the normal preset. The
reference465ms remains unmatched; no new full suite or ProxBench is claimed.

[All36 benchmark requests, five additional observed requests, ranges, byte-counter source and topology](../../artifacts/rtx3080-benchmarks/qwen4-strata-first-token-fix-20261227/README.md).

## First-token investigation — December27

The normal preset is retained. Native traces identify weight-copy waits and
restoring borrowed GPU expert-cache slots as the largest delays. A fresh short
prompt spends about1s waiting for copies and about0.68s restoring the cache;
at4K, copy waits consume about half the timed prompt pass and restoration adds
about2s. These timing buckets include host waits, not only GPU arithmetic.

| Configuration | Short TTFT, s | 4K TTFT, s | Short generation, tok/s |
|---|---:|---:|---:|
| Restored normal preset, five short runs | 3.226 | 9.752 | 106.27 |
| Dedicated workspace, five short runs | 2.176 | 12.839 | 89.41 |
| Cached weights / cutoff128, five short runs | 2.374 | 11.154 | 99.95 |

The dedicated-workspace candidate also regressed16K to48.991s, compared with the
normal preset's earlier validated30.005s. The cutoff128 candidate passed seven
functional checks, but remains an optional short-prompt diagnostic because4K
is slower. No candidate replaces the normal all-depth preset. High, MTP4,64K,
model/revision/quantization, the shared GPU lease and host reserve are preserved.
The desktop panel stayed running; B70/gateway/router identities did not change.
The final normal preset passed the functional and authentication checks.

[All55 measured benchmark requests, ranges, timing traces and CPU/IO probes](../../artifacts/rtx3080-benchmarks/qwen4-strata-first-token-20261227/README.md).
The traffic probes are separate observed diagnostics with about591–594 tokens;
CPU quota throttling was absent. No new full suite or ProxBench was run for these
candidates; prior full-suite results retain their frozen configuration.

The optional cutoff128 profile uses the same controller. Stop the current
profile before selecting it, and retain the4GiB host reserve:

```sh
python3 manage.py stop
STRATA_3080_PROFILE=profile-ttft-cutoff128.json python3 manage.py start
```

Return to the normal preset with `python3 manage.py stop`, then
`python3 manage.py start`. The normal menu option and its default are unchanged.

## Prompt-processing preset — December27

The normal preset now uses more CPU work while reading prompts, reducing repeated
expert-weight transfers to the3080. The base model/revision and UD-IQ4_XS remain
unchanged; the contiguous expert pack was verified byte-for-byte against all
10,240 source experts. High thinking, MTP4 and the64K context remain enabled.

The validated full suite measured **9.775s fresh TTFT at4K** and **30.005s at16K**,
versus the matched original control's19.971s and41.551s. At32K it measured57.059s;
the older December24 full suite measured80.459s. Standard-1 generation remained
**104.45tok/s**, with3.252s TTFT. The18 lab chat runs and the pinned standard/depth
suite completed; functional and Pi/Hermes checks passed. ProxBench has not been
rerun for this preset. The179.9tok/s external reference remains unmatched.

Prompt chunks are4096 tokens; this does not reduce the65,536-token context.
The prompt-only settings are `STRATA_PREFILL_CPU_SHARE=1.0`,
`STRATA_PREFILL_CPU_SHARE_NT=256` and `STRATA_PREFILL_CPU_SHARE_MAX=8192`.
The18GiB container limit,10GiB resident expert budget,4GiB host reserve,
512MiB VRAM reserve and shared GPU lease remain in place. B70/gateway settings,
driver and existing client configurations were preserved. The normal service
was restarted and reverified; the desktop panel is restored.

[Prompt comparisons and every rejected test](../../artifacts/rtx3080-benchmarks/qwen4-strata-prefill-20261227/README.md) and
[the validated full suite](../../artifacts/rtx3080-benchmarks/qwen4-strata-20261227t203727z/README.md).
The previous normal profile is saved as `profile-before-prefill20261227.json`.
Normal start/status/stop commands and option17 in vllm-server.sh are unchanged.

## Earlier December27 follow-up

The original CUDA13 preset is retained. With the desktop panel restored, five
fresh standard-1 runs with High thinking measured **105.91tok/s median**
(95.78–113.46) and **3.801s TTFT**. MTP is active. The179.9tok/s reference
remains unmatched. Driver, B70, gateway and client configurations are unchanged.

The matching official0.1.77 engine measured103.49tok/s; same-version CUDA12,
CPU power/scheduling changes, MTP depths and smaller prompt buffers gave no
consistent improvement. Requested larger expert-RAM budgets under the18GiB
cap were silently clamped to about10.2GiB. A20GiB-cap test actually loaded
11.75GiB, but the4GiB host reserve stopped it. Its two partial samples near
111tok/s are retained and excluded from clean throughput results.

[Every follow-up measurement and stopped attempt](../../artifacts/rtx3080-benchmarks/qwen4-strata-followup-20261227/README.md).
The normal server and desktop panel are restored; CPU power policy is balanced.
The earlier full-suite and ProxBench results retain their original settings.

This is an NVIDIA reference control alongside the existing B70 deployment.
It is not a B70 configuration or a matched cross-GPU performance comparison.
Measurement evidence is added under `artifacts/rtx3080-benchmarks/` after review.

## Earlier December27 optimization review

The original preset is retained. A fresh five-run standard-1 repeat with default
High reasoning measured**103.66tok/s median** and**3.831s fresh TTFT**.
The179.9tok/s reference remains unmatched. MTP is active; disabling thinking did
not improve the matched diagnostic. The desktop panel has been restored.

The byte-identical contiguous expert pack passed functional checks and the full
standard/depth suite, but did not give a consistent overall improvement. It remains
a separate optional test pack; the default uses the original prepared data.
The initial0.1.77 download was incomplete. The later follow-up recovered and
verified the official release from the local image cache; its completed comparison
is linked above. No unverified component was installed.

[Optimization evidence](../../artifacts/rtx3080-benchmarks/qwen4-strata-optimization-20261227/README.md)
and [the candidate full suite](../../artifacts/rtx3080-benchmarks/qwen4-strata-20261227t171110z/README.md) retain
all measured runs and limitations. The prior completed100-trial ProxBench used the
retained inference settings; rejected candidates do not relabel that result.

## Current optimized runtime: official0.2.41 / Qwen4 engine0.1.93

The requested Unsloth UD-IQ4_XS model/revision remains unchanged, with no adapter.
The official CUDA13 image is pinned to
`ghcr.io/niko1221/strata@sha256:c68fb8aff36cdc62dd0691d28fbf1c1b915db94ee6d9d6b860740c8484df8a65`.
Control and the loaded Qwen4 engine are0.1.93. Driver,kernel,B70 and client
configurations were preserved.

The optimized profile measured107.08tok/s median (97.23–110.78) on the unchanged
pinned standard-1 workload. A clean control with the same fixed GPU cache,
7workers,10GiB expert RAM and MTP4, but automatic0.1 miss streaming, measured
65.20tok/s. [Raw results, configuration and timing diagnosis](../../artifacts/rtx3080-benchmarks/qwen4-strata-generation-policy-20261224/README.md).
The approximately100tok/s standard-1 goal is met; other workloads and the
external179.9tok/s report are not implied.

Settings:64K context,INT8 KV,one slot,vision off,MTP maximum4/confidence0.5,
prompt lookup12. The container has18GiB RAM,no swap,8CPU equivalents and7pool
workers,10GiB requested/observed expert RAM and about4.5GiB GPU expert cache.
`adapt-every=0` fixes the GPU cache; `pcie-frac=0` computes uncached experts on
the CPU while the3080 retains dense/cached-expert/MTP work. PLE and cold expert
reads use direct IO, with no imposed read throttle; writes retain64MiB/s and
2000IOPS limits. Profiling variables are absent and checked before benchmarks.

Admission requires19.5GiB available host RAM; the monitor retains4GiB and yields
the shared GPU lease to existing render/generation jobs. Blender and optional
desktop apps were closed by explicit user authorization. The14GiB coexistence
fallback remains prepared. No reboot autostart or automatic restart is set.

Earlier diagnostic evidence remains unchanged in
[the runtime comparison](../../artifacts/rtx3080-benchmarks/qwen4-strata-engine0193-20261223/README.md),
[the initial reference check](../../artifacts/rtx3080-benchmarks/qwen4-strata-reference-standard1-20261223/README.md)
and [the RAM-only comparison](../../artifacts/rtx3080-benchmarks/qwen4-strata-ram-residency-20261224/README.md).
The full suite and ProxBench workflow require the current deployment's verified
API checks and validated baseline publication before continuing.

## Historical0.2.40 configuration: rejected for poor performance

The runtime is the official Strata 0.2.40 CUDA Docker image, pinned as
`ghcr.io/niko1221/strata@sha256:64495e6e6cf18ee9bcb4b896436e229e43ecaa743746e45ed87aa81a2532092f`.
Control is 0.1.92. The packaged Qwen4 engine identifies as 0.1.89; the general
engine component is 0.1.91 and is not the loaded Qwen4 engine. The linked CUDA
runtime reports 13.0, with driver 610.57.04; bundled Python is 3.12.15.
The model is `unsloth/Qwen4-35B-A3B-GGUF`, revision
`252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`, quantization UD-IQ4_XS.
There is no LoRA adapter. The PLE shard is shared among supported Strata quants;
its Q4_K_XL filename does not change the UD-IQ4_XS trunk selection.
The bundled preparation fetches the MTP layer from `Qwen/Qwen4-35B-A3B` at
`e45bb9529f2e6c3f4c2c91984926a3e1619f296d` and converts it to native Q8_0/Q8_0
in `mtp-rt`. Temporary BF16 inputs are no longer retained.

## Configuration

- Expose only the selected RTX 3080 UUID through Docker's `--gpus device=...`.
  Do not pass the B70's DRI devices.
- Start with 65,536 context, INT8 KV, one request slot, MTP, vision off, tuning
  skipped, and the default VRAM reserve. A separate 131,072-token test preset
  is necessary for the complete ProxBench 100K context matrix.
- Limit only the new container to 10 GiB host memory, including charged file
  cache, with the same memory-swap limit. Use four CPU equivalents and three
  CPU expert pool workers plus their host thread.
- Set `resident-budget-gib=3` and `ple-io=direct` through Strata's supported
  `--set` mechanism. Verify their effective engine arguments and placement.
- Use the released `STRATA_UNBUFFERED_LOAD=0` cached expert-read path and
  `prefill=auto`. The engine retains its default resident-memory safety margin.
- Bound new-container NVMe I/O to 256 MiB/s reads, 64 MiB/s writes, 65,536 read
  IOPS and 2,000 write IOPS. Preliminary 6 GiB/80 MiB/s trials left no resident
  expert cache after the engine's safety margin and stalled tiny functional
  requests. Those attempts are diagnostic evidence, excluded from benchmarks.
  The 10 GiB cap adds4 GiB while observed host available RAM was about13 GiB;
  a monitor still stops only Strata on sustained host headroom below6 GiB.
  These coexistence bounds are not tuned maximum-performance settings. Driver,
  kernel, and existing B70 settings stay intact.
- Publish only loopback port 8091, require a private API key, and disable
  automatic restarts and boot autostart.

The live workspace's engine menu dispatches this profile to its own controller.
Start refuses active GPU work and low host RAM. An explicitly confirmed idle
Blender session can remain open, and a separate monitor stops only Strata if
another 3080 compute workload appears or host available RAM stays below 6 GiB.

## Measurement contract

Strata exposes `/v1/chat/completions` and native `/tokenize`, but does not expose
legacy `/v1/completions`. Use `openai-chat-standard-v1.json`, the three unchanged
chat cells from the repository standard, and label that subset explicitly.
The four-client cell queues at the single engine slot. It does not demonstrate
four concurrent decodes. Native usage supplies actual prompt/output counts.

The separate pinned `llamaperf-bench@1.1.0` standard-1 run keeps its default
450-word prompt, 256-token cap, one warmup, and five measured trials, followed
by its 4K/16K/32K chat depth sweep with three measured runs per depth. Its depth
targets are approximate; record actual server prompt-token counts. Its sampling
and reasoning behavior follows that tool's request and the effective server
defaults (temperature 0, Qwen4 high reasoning), separate from the thinking-off
repository chat cells. JSON mode sends the report to stdout, retained as
`llamaperf.json`; `llamaperf.console.log` retains stderr and can be empty.

Retain errors, per-run samples, medians and ranges, cache/speculation settings,
loaded engine version, under-load PCIe telemetry, peak RAM/VRAM, and coexisting
B70 activity. Do not equate a configured context ceiling with a measured prompt.
Do not flush the B70's cache to manufacture cold measurements.

ProxBench uses its existing simulated administration tools and frozen grading.
Its full historical matrix is five incidents, off/minimal reasoning, 32K/100K
initial contexts, and five trials per cell: 100 trials, one worker. Native token
counts must match the first actual inference usage. No real administration tool
is exposed to generated model actions.
