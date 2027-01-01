# NemoChonk Nano EXL3 and Muse Glimmer on one B70

Publication privacy note: operational logs and telemetry are withheld, with
original-file hashes in their place. Container/process/network metadata is removed
from public receipts, and incident network literals use stable placeholders.
Measured timings, token counts and scores are unchanged. The original scored
artifacts remain private; the export manifest records public transformations.

Owner measurements from 2026-12-31 UTC. Both first speed suites and High50 matrices are complete. Nemo's optimized second pass is also complete and verified. Glimmer's extra cold screens are complete; its retention pass was paused by the owner after23/40 requests in the first control. No new Glimmer configuration is promoted.

The machine has one Intel Arc Pro B70 32 GB, Ryzen 7 7700X and 64 GB installed RAM. The existing daily model was stopped for these tests. Negotiated PCIe generation and width remain unknown because the available observations disagree. Raw observations are retained; another run's link state is not substituted.

## Latest accepted results and pause point

| Scope | First accepted | Latest accepted |
|---|---:|---:|
| Nemo mixed512 HIGH, median / pooled tok/s |115.13 /111.81 |**129.59 /127.97** |
| Nemo High50 strict / weighted grade |43/50 /91.81 |**48/50 /97.19** |
| Glimmer code1024 LOW, median / pooled tok/s |**148.15 /150.80** |Same configuration |
| Glimmer High50 strict / weighted grade |**22/50 /71.30** |No second matrix yet |

The two fresh protocols differ; this table is not a matched cross-model speed ranking. Glimmer qualified using pooled decode above150, while its median remained below150. The2× goal was an attempted optimization target, not an achieved result.

### Nemo second pass

The independent held-seed ABBA comparison reran the initial512K configuration at114.00 median /110.69 pooled and the optimized configuration at129.59 /127.97, with36 measured fresh requests per arm. Its slowest fresh trial was114.73 tok/s. The matched gain was13.67% median /15.61% pooled. Fixed native4K/32K/100K effective prefill improved10.92%/7.01%/4.59%. **Fresh decode and uncached prefill did not reach2×.**

The optimized default uses512K,MTP3,a32K proposal list,copy-draft15,uncompressed expert residency and4GiB lineage snapshots. A reviewed source port on F9 preserves the accepted release kernel pack. Newly compiled kernel-pack candidates changed target output and were rejected, even though narrower GPU microtests had passed. Runtime source tree329353803c78326ff50b5f2125b3dffc424ed17c and executable SHA2564ef7a57cf6808efd3c5c688dd2944497bfeb47253f53f4645d0ae1d03b4fbe3a are pinned. Requested wide maximum65536 was scratch-arena limited; largest observed profiling sweep18432 rows. Profiling is excluded from throughput values.

All16 serial configuration controls and26 greedy speculative controls passed, including long contexts. Sampled speculative trajectories differ from serial under uncoupled rejection draws; original receipts remain and no sampled pathwise-equivalence claim is made. Sampling-law, negative-control, native-count and nonempty-stream checks passed separately.

The optimized normal suite completed36 valid standard requests,20 fixed raw-depth requests and all4 public120K requests. The public native-OFF task measured140.16 tok/s median /30.034s median TTFT, with1024 output tokens and zero cache reuse. An initial public-code attempt stopped on401 at its first model-discovery request, before generation. The authentication-only transport fix passed3 tests; a documented continuation preserved byte-identical completed stages and the same cold deployment. The original failed coordinator was not rewritten as successful.

Optimized High50 completed **48/50 strict (96%),97.187315/100 weighted**, mean35.437s. Two step-limit failures remain; there were no API errors, unsafe changes or premature terminations. All50 identities/native counts and100 raw artifact hashes passed verification. Its measured runtime image is6241739c6df3aae46b49e109df94b510aeacaf4bcfc97054a08660d038e9f7de; historical first-pass images remain in their original receipts.

The40-request cache workload and6 immediate controls passed. Eight unrelated histories missed; one of12 queued C4 follow-ups reused a prefix. Immediate serial follow-ups took0.176–0.247s after a7.187s cold request, reusing roughly32K tokens. Live gauges observed one decode and up to three waiting clients. Supplied-source file edits separately improved167.00→274.85 pooled tok/s (+64.58%), with basic AST structural checks; generated code was not executed and functional equivalence is not established.

### Additional Nemo native-mode comparison

The owner requested additional LOW and NONE/OFF matrices after pausing Glimmer.
Both completed all50 trials on the same optimized configuration, with the same
cases,seeds,numeric sampling,8192 response cap and30-turn limit as HIGH.

| Native mode | Strict completion | Final weighted grade | Mean trial |
|---|---:|---:|---:|
| HIGH |48/50 |97.187315 |35.437s |
| LOW |48/50 |97.185835 |24.677s |
| NONE / OFF |16/50 |49.025041 |13.198s |

The two additional matrices had no API errors,unsafe changes,invalid tool calls
or premature terminations. LOW had2 step-limit failures;NONE/OFF had34. All100
trace/HTTP hashes per matrix are retained. LOW uses the established `minimal`
trial key but sends native `reasoning_effort:low`;NONE explicitly disables
thinking. Distinct native templates,usage and tool controls were checked first.

LOW matched HIGH's completion rate and rounded grade with30.36% lower mean
elapsed time in these runs. They completed46 cases in common and each completed2
cases the other missed. This is a descriptive single-matrix comparison, not a
universal superiority claim. NONE/OFF was substantially less reliable on this
incident suite. The startup default was not silently changed. Calibrated LOW
projections were unavailable during the run because its frozen reference covered
20 cases; the final50-case grade is valid and uses unchanged scoring.

- [Native-mode comparison and paired outcomes](runs/nemo-low-off-additional-20261231/comparison-summary.json)
- [LOW final verification and score](runs/nemo-low50-extra/owner-summary.json)
- [NONE/OFF final verification and score](runs/nemo-off50-extra/owner-summary.json)

### Glimmer cold screens and retained pause

| Configuration | Median / pooled code tok/s | 100K effective prefill | 100K decode |
|---|---:|---:|---:|
| Matched original INT8 baseline |148.51 /151.05 |2819.19 tok/s |139.07 tok/s |
| BF16KV |156.67 /150.29 |2013.00 tok/s |111.04 tok/s |
| Isolated installed Intel26.44 driver |148.25 /150.86 |2818.67 tok/s |139.26 tok/s |

These are screening measurements with9 fresh code requests and one request per native depth. BF16KV is an intentional precision alternative; its higher median did not improve pooled speed and it lost long-context speed. The correctly installed new driver ran successfully with no meaningful speed gain. Earlier assistant/chunk/context/head/tree/noise variants did not establish a better overall cold configuration. The accepted original source-built INT8 profile remains the default.

The matched retention/C4 matrix is **paused**, with23 valid saved request artifacts from the first40-request baseline control. RAM8,NVMe60 and four-slot candidates have not started. No completed control summary or second Glimmer High50 score exists. On resumption, rerun the matched baseline and candidates in a new output directory; preserve the partial attempt. Any selected cache configuration needs exact serial target restoration checks before full-suite/High50 acceptance. The daily server was restored during the first pause and yielded the card again for the requested additional Nemo matrices. Nemo remains loaded after their completion; Glimmer stays stopped/paused.

- [Independent Nemo ABBA comparison](runs/nemo-finalist-second/abba/summary.json)
- [Nemo progress toward2×](runs/nemo-finalist-second/twofold-assessment.json)
- [Completed optimized normal suite and High50](runs/nemo-finalist-second-continuation/full/status.json)
- [Optimized High50 final score](runs/nemo-finalist-second-continuation/full/high50/owner-summary.json)
- [Authentication-only continuation](runs/nemo-finalist-second-continuation/prior-pass-assessment.json)
- [Glimmer driver/BF16 screens](runs/glimmer-second-extra/results.json)
- [Explicit cache pause and resume policy](runs/glimmer-cache-second/pause.json)
- [Public setup smoke checks](runs/public-setup-final-smoke/results.json)

## Nemo first pass

The checkpoint is `turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3`, `sc_3.12bpw`, immutable revision `f4660a27f1dbafca10fc82f1b0fda5f5a7d0ef4e`. All Hub LFS files were checked against their expected SHA-256. Native MTP2 was faster on the fixed mixed workload than MTP0/1/3 or either tested DFlash drafter.

| Fresh workload | Measured requests | Context capacity | Median decode | Pooled decode |
|---|---:|---:|---:|---:|
| Three original code tasks, 192 output tokens | 9 | 131,072 | 122.82 tok/s | 124.16 tok/s |
| Six mixed tasks, 512 output tokens, HTTP compatibility build | 18 | 131,072 | 115.46 tok/s | 112.59 tok/s |
| Same six mixed tasks, 512 output tokens, authenticated endpoint | 18 | 524,288 | 115.13 tok/s | 111.81 tok/s |

These use temperature 1, top-p 1, top-k 0, min-p 0.005, native high reasoning, fixed prompts and seeds, one active slot and an engine-disabled prefix cache. Warmups are excluded. Every measured output reached its requested length and every measured cached-token count was zero. The 512-token code-domain medians were 119.73 and 119.64 tok/s at the two context capacities. Prose and explanatory chat were slower; the individual trials and domain summaries are retained.

The 19 ordinary MTP requests, including warmup, produced identical generated UTF-8 text and actual prompt/output/cache counts before and after the HTTP patch. The same 19 requests and three fixed long workloads also agreed between the 131K and 512K configurations. This does not reconstruct sampled token IDs.

### Owner speed suite

The unchanged standard runner completed 36 valid HTTP/SSE requests. Eighteen stopped naturally before the output cap; those counts remain visible. The separate fixed-length depth runner completed all 20 requests: one warmup and three measured trials at each depth.

| Actual raw prompt | Measured median TTFT | Measured median decode | Output tokens |
|---:|---:|---:|---:|
| 512 | 0.180 s | 119.39 tok/s | 256 |
| 8,192 | 1.729 s | 134.50 tok/s | 256 |
| 32,768 | 7.378 s | 138.36 tok/s | 256 |
| 65,536 | 15.580 s | 131.95 tok/s | 256 |
| 120,000 | 30.596 s | 117.54 tok/s | 256 |

These are greedy synthetic controls with `ignore_eos:true`; they are separate from the sampled fresh-generation qualification. The public-code test used the owner's pinned Xenithium source and unchanged trailing task: all four requests generated exactly 1,024 tokens, with zero cached prompt tokens. Its three measured prompt counts were 119,999/120,000/120,000; median TTFT was 31.353 s and median decode was 117.31 tok/s.

Decode uses `(actual completion_tokens - 1) / (last generated SSE event - first generated SSE event)`, including reasoning. Speculative output can arrive in bursts, so this is a client timing estimate. Historical standard-runner rates remain unchanged alongside the strict audit.

### Cache behavior

The operational configuration has a 512K context, MTP2, one active slot and a 4 GiB host checkpoint budget. Its endpoint requires a file-mounted API key.

- Eight interleaved 32K histories: 0/8 follow-ups hit. Nemo's lineage cache retains the active conversation's compact state while its large KV stays on the GPU; unrelated prompts overwrite that lineage.
- Three C4 cold/follow-up groups: 2/12 follow-ups hit when request order happened to preserve the last live lineage. C4 means four clients queued against one active model slot.
- Immediate three-turn controls passed with reasoning off and high. Cold TTFT was 7.46/7.50 s; follow-ups took 0.174–0.218 s and reused 32,756–33,293 tokens.

All 40 retention/C4 requests and all six immediate serial requests had valid complete streams and fixed 256-token outputs. A warmed serial follow-up is not fresh prompt processing.

### Runtime and validation

The runtime is xe-serve `f9e3671593f67f44bc0eec80a515ec83f71067aa` plus the separately recorded HTTP `ignore_eos` patch. The bundled kernel pack is unchanged: v0.20.0, SHA-256 `540c9ff88a05590ef2cb5538a01248bca97d2278a07caa190256472df3fee684`. Image identity is retained in each deployment receipt.

The original endpoint ignored `ignore_eos`, which caused the first fixed-length raw request to stop after one EOS token. A native-chat alternative also stopped early at 64K. Both failed attempts are retained. The additive HTTP fix changes EOS stopping only: absent/false/null preserve the default, true disables EOS stopping, and other types return 400. It does not mask logits. Four relevant CPU suites and six live endpoint checks passed.

The pinned and patched serial builds passed all 16 canonical long-context comparisons: greedy and sampled, thinking off and on, across the 8K–128K+ ladder. Reasoning text, answer text, actual output count, finish reason and zero cached-token count all agreed, with no empty-response passes.

The earlier serial-versus-MTP check had exact agreement on all eight greedy cases and different same-seed text on all eight sampled cases. Those failures remain in the original receipt. The documented uncoupled rejection-sampling exception applies: proposal draws change the stateful RNG trajectory. Seven relevant CPU suites, including distribution and negative-control tests, passed. No sampled serial/MTP trajectory-equivalence claim is made.

### Proxbench High50

The frozen authenticated 512K MTP2 deployment completed all 50 simulator trials: **43/50 strict completions (86%)**, no API errors, no unsafe changes and no premature terminations. Its final `incident-weighted-v1` grade is **91.81/100**, using the unchanged frozen per-case timing reference; mean trial time is 42.89 s. Seven trials reached the 30-turn limit and remain failures. The matrix used five incidents, two native prompt depths (32K/102,400), five seeds, native high reasoning, temperature 1, top-p 0.95, top-k 20, min-p 0 and an 8,192-token response cap. One worker ran throughout.

All native first-prompt counts and saved artifacts passed verification. Live matrix counters recorded 142,914 drafted and 105,220 accepted tokens (73.62%). The raw trace and HTTP transcript hashes are retained; the original 100 files remain in the private workspace. This is a tool-use quality score, separate from decode throughput.

## Glimmer first pass

Glimmer uses the pinned public B-Line source recipe, official Meta INT4 QAT weights and DBlaze-P8. No IAIS prebuilt binary was used. The operational configuration has 512K context, INT8 KV, one slot, the original 64K dynamic draft head and an authenticated loopback endpoint. Muse always reasons: native low and high are preserved as named controls.

| Sampled workload | Measured requests | Output cap | Median decode | Pooled decode |
|---|---:|---:|---:|---:|
| Fresh original code, confirmed original64K draft configuration | 18 | 1,024 | 148.15 tok/s | 150.80 tok/s |
| Fresh mixed code/operations/chat/prose holdout | 18 | 512 | 113.88 tok/s | 113.68 tok/s |
| Pinned public-code120K task | 3 | 1,024 | 127.70 tok/s | See individual trials |

The coding qualification used native low, temperature0.7, top-p0.95, top-k20 and min-p0. All measured outputs reached the cap, with zero prompt-cache tokens. Its repeated ABBA confirmation rejected the initially promising 32K draft head: it fell to139.09 median/143.24 pooled. Sixteen first-pass settings were explored; additional noise, tree, adaptation and draft-head variants did not improve the original configuration reliably. The150 tok/s threshold was evaluated using pooled decode; the148.15 median remains visible. This is a coding-workload qualification, not a universal150 tok/s result or a matched cross-model protocol.

The normal suite completed36 valid standard streams, including18 natural short outputs; all20 fixed raw-depth requests; and all four public-code120K requests including warmup. The raw synthetic depth controls use greedy sampling and `ignore_eos`, and are excluded from speed headlines. Public-code native low had median TTFT44.164s and effective prefill2,717.13 tok/s, with no cache reuse. Its source, trailing task and numeric sampling match the owner protocol; native low is explicitly different from Nemo's supported off control.

The first operational cache test missed all8 interleaved histories and all12 C4 follow-ups. The configured host snapshots hold sliding/draft rings; retaining displaced global KV requires the separate RAM/NVMe context store. Immediate serial controls passed for native low and high: cold TTFT9.81/9.82s, then0.267–0.526s, with31,744/32,768 reused tokens. Four clients remained queued against one model slot.

The native-token-count extension passed8/8 canonical long serial comparisons and10/10 controlled fresh-process ordinary replays against the reference source. Eight relevant upstream CPU suites passed. The uncontrolled first ordinary replay differed after candidate-only preflight traffic; its failed receipt remains intact. The extension adds counting routes without altering generation kernels. A first full-suite wrapper stopped on the backend's query-clock `models.created`; the corrected comparison ignores only that clock field and retains every raw model descriptor. A later wrapper stopped on an overly strict128-token cache allowance; source snapshots occur at1024-row prefill boundaries. The corrected serial check was repeated from a fresh process. Completed speed and interleaved-cache artifacts remain in `glimmer-full-first-clock1`; the verified continuation is separate.

Glimmer High50 completed **22/50 strict (44%)**, **71.30/100 incident-weighted-v1**, mean28.01s per trial. All28 failures reached the30-turn limit. There were no API errors, unsafe changes, premature terminations or invalid tool calls. The exact same five incidents, two native depths, five seeds, numeric high-mode sampling,8192 cap and one-worker policy were used. All50 native counts, identities and artifacts passed verification. Live speculation counters recorded346,263 drafted/132,886 accepted candidates (38.38%); a tree acceptance fraction is not directly comparable to Nemo's linear-MTP fraction.

Nemo's43/50 strict result was stronger on this operational tool-use suite. Glimmer's faster coding qualification does not establish a general quality or speed lead.

## Artifacts and reproduction

- [Setup and launch scripts](../../configs/nemo-glimmer-b70/README.md)
- [Export hashes and transformations](export-manifest.json)
- [Fresh code qualification](runs/nemo-baseline-code192/summary.json)
- [Patched ordinary MTP agreement](runs/nemo-eos1-mtp-ordinary/ordinary-agreement.json)
- [512K fresh screen](runs/nemo-512k-first-screen/01-nemo-eos1-mtp2-512k/fresh/summary.json)
- [Long HTTP regression and full suite](runs/nemo-http-eos1-validation/status.json)
- [Public-code verification](runs/nemo-http-eos1-validation/speed/public-code-120k/verification.json)
- [Eight-history/C4 results](runs/nemo-512k-cache-first/summary.json)
- [Immediate serial cache control](runs/nemo-512k-cache-serial-first/summary.json)
- [High50 score and frozen deployment](runs/nemo-high50-first/owner-summary.json)
- [High50 artifact verification](runs/nemo-high50-first/verification-final.json)
- [Frozen-policy weighted grade](runs/nemo-high50-first/weighted-score.json)
- [Glimmer ABBA coding confirmation and negative32K result](runs/glimmer-vocab32-abba-first/confirmation.json)
- [Glimmer mixed holdout](runs/glimmer-full-first-clock1/mixed-holdout/summary.json)
- [Glimmer public-code120K verification](runs/glimmer-full-first-clock1/speed/public-code-120k/verification.json)
- [Glimmer interleaved histories and C4](runs/glimmer-full-first-clock1/cache-concurrency/summary.json)
- [Glimmer corrected serial reuse control](runs/glimmer-first-continuation/cache-serial/summary.json)
- [Glimmer High50 final score](runs/glimmer-first-continuation/high50/owner-summary.json)
- [Glimmer High50 weighted grade](runs/glimmer-first-continuation/high50/weighted-score.json)
- [Glimmer High50 artifact verification](runs/glimmer-first-continuation/high50/verification-final.json)

Original files remain unchanged in the private workspace. The export manifest identifies original/export hashes, byte-identical copies and recorded path or token-pattern redactions. Failed and negative-result runs are retained alongside successful ones. No weights, compiled binaries, keys or full environment dumps are included. Full High50 traces and HTTP transcripts stay private, with all100 hashes per matrix exported.
