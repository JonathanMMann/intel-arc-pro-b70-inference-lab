# Qwen4 Xenithium on one B70: experimental results

I tested the unofficial Xenithium Qwen4 port on one Intel Arc Pro B70 32GB,
with 32GB system RAM and NVMe-backed PLE embedding tables. This is a separate
runtime and local quantization from my earlier Qwen4 vLLM/GPTQ configuration.
The [portable setup](../../../configs/qwen4-xenithium-xpu/README.md) pins the
engine, official target weights, draft weights and build dependencies.

These are performance results, not a quality certification. The original MoE
numerical gate still fails four assertions; no tolerance was relaxed. The full
50-case High incident benchmark completed with prefix caching enabled: **32/50
strict passes**, versus **42/50** for my earlier Qwen4 vLLM High configuration.
This quality regression prevents adopting it as my daily driver.

## Selected configuration

- Official `Qwen/Qwen4-35B-A3B`, revision `849378c8db0d4537b7c6731738147378729d8920`.
- Local RTN INT4 group-128 experts, INT8 dense weights at load, INT8 PLE rows.
  Source-weight hashes matched the pinned publisher metadata.
- Engine `ef30542bbd7c4f1a3e9e35d90d9673c3b69f4c6d` plus the native text token-count patch.
  Runtime image ID `sha256:7785d409b8159e4857d253d839e93b54f224d83089f308a1783bcaea30d0dac5`.
- DFlash2, up to seven proposals, target verification with confidence cut zero,
  prompt lookup four, fixed draft depth (`adaptive_depth=0`).
- 16 scheduler slots; 1,048,576-token shared KV pool; INT8 keys/INT4 values;
  262,144-token per-request ceiling; 4,096-token prefill chunks; eight sampling threads.
- Prefix caching enabled, 1GiB host budget; `kv-lend-pressure=lru`.
  PLE file reads use NVMe and the operating-system page cache. CPU expert computation is off.
- Native reasoning effort is honored (`effort_raise=0`); throughput tests disable thinking.

## Short-prompt controls and optimization

The publisher workload is six prompts, three repeats each, 512 generated tokens
per request. `publisher-*.jsonl` retains exact requests, answers, usage and timestamped
streams. Reported publisher throughput is `N/(last-first content event)`; the
excluding-first rate is also retained. Speculative output arrives in blocks, so
these client event timings do not measure individual device token latency.

| Phase | Slots | Adaptive depth | Median tok/s |
|---|---:|---|---:|
| Initial drafting-on control | 4 | on | 333.45 |
| Initial drafting/lookup-off control | 4 | on | 142.75 |
| After full depth sweep, negative candidate | 16 | on | 251.4 |
| Fixed-depth stability control, before long traffic | 16 | off | 332.95 |
| Same fixed-depth control, after long traffic | 16 | off | 337.05 |
| Selected profile, after complete repeated depth sweep | 16 | off | **333.2** |

All 18 initial drafting-on/off answers were identical, and matched the publisher's
checked-in answers. All 18 selected answers also matched. The fixed-depth stress
control inserted two 120K and two 240K prompts between its short-prompt phases.
The adaptive scheduling package is the changed setting; I have not isolated each
internal heuristic as a cause. Page-cache state may also affect NVMe results.
This is a tested stable profile, rather than an exhaustive global optimum.

Selected per-case medians: chat 270.1, greedy chat 288.1, code 393.6,
greedy code 427.2, maths 421.5, prose 194.6 tok/s. Generated content and draft
acceptance strongly affect throughput.

## Decode at depth

The synthetic completion sweep used one warmup and three measured requests at
each depth, with 256 fixed output tokens. All 28 streams finished, with exact
native count/usage agreement and zero cached prompt tokens. The selected table
uses `(N-1)/(last-first content event)` and excludes warmups.

| Actual prompt tokens (median) | First token, seconds | Decode tok/s |
|---:|---:|---:|
| 512 | 0.078 | 503.36 |
| 8,192 | 1.300 | 439.76 |
| 32,768 | 5.447 | 359.33 |
| 65,536 | 11.258 | 457.17 |
| 120,000 | 21.343 | 551.29 |
| 192,000 | 35.568 | 217.60 |
| 239,999 | 45.533 | 204.66 |

Different continuations have different speculative acceptance. The uneven decode
curve does not show that adding context improves throughput. The maximum tested
prompt is distinct from the configured 262,144-token ceiling and from retrieval accuracy.
Full requests, events, summaries and verification are in `depth/`.

## Separate 120K public-code throughput control

A public source-document background from the pinned engine revision precedes a
fixed Python TTL/LRU cache task. A unique leading nonce limits reuse; native
token calibration and streamed usage both report exactly 120,000 prompt tokens.
One warmup and three measured replies each generated exactly 1,024 tokens, with
temperature 0.6, top-p 0.95, top-k 20, thinking off and zero cached tokens.

Median results were **353.61 tok/s**, **21.583 seconds** to first token, and
**24.483 seconds** end to end. This is a throughput control; generated code was
retained and never executed or quality-graded. `practical-code-120k/` includes
the source hashes, exact requests and responses. The portable runner is
[`run_code_document_depth.py`](../../../benchmarks/run_code_document_depth.py).
Source excerpts retain the engine's [Apache-2.0 license](../../../configs/qwen4-xenithium-xpu/LICENSE.upstream)
and [notices](../../../configs/qwen4-xenithium-xpu/NOTICE.upstream).

## Common suite and validation limits

The common six-cell suite completed all 36 streams with zero errors. Eighteen
chat replies ended naturally before the 128-token cap. The suite recorded
31,488 reused prompt tokens. Its repetitive completion prompts reach unusually
high lookup-assisted rates; I do not present these as normal task throughput or
compare cached first-token latency with cold prefill. Raw audit and usage
evidence remains in `repo-suite/`.

Native preflight verifies text token counts, off/low/high reasoning controls,
tools and arithmetic, plus a 4,544-of-4,642-token prefix hit. Host gates passed
30/31; the known `thinking-budget-host` failure concerns a disabled feature.
Selected GPU gates passed 9/10. `gpu-gates.log` retains the four original MoE
assertion failures. `moe-diagnostic.json` retains the numerical investigation:
all 375 tested rows selected identical expert IDs/order/sets, but one raw router
reduction crossed a BF16 rounding midpoint. Other output discrepancies remain
beyond routing. These synthetic findings do not certify production accuracy.

## Full incident benchmark: quality and caching

The completed incident benchmark uses native High, 8,192 maximum response tokens,
one worker, five incidents, exact 32,768/102,400 initial prompt tokens and five
seeds per incident/context. Numeric sampling matches the earlier tuned run:
temperature 1, top-p 0.95, top-k 20, min-p 0, presence penalty 0 and repetition
penalty 1. Previous reasoning is preserved. These are simulated incident tools.

| Full 50-trial comparison | Xenithium High | Earlier Qwen4 vLLM High |
|---|---:|---:|
| Strict completions | **32/50 (64%)** | **42/50 (84%)** |
| Correct diagnosis | 48/50 | 49/50 |
| Successful repair | 48/50 | 50/50 |
| Complete verification | 43/50 | 45/50 |
| Reached 30-turn limit | 18/50 | 8/50 |
| Median whole-task seconds | **20.599** | **125.560** |
| Weighted score, same two-model cohort | 80.51 | 84.07 |
| Speed-excluded weighted score /100 | 80.76 | 90.95 |

There were zero API errors, invalid tool calls, premature terminations or unsafe
simulator actions. Eighteen selected failures exhausted the turn budget. The
paired outcomes include seven cases won only by Xenithium, seventeen won only
by vLLM, twenty-five completed by both and one completed by neither. The result
is a material observed task-quality regression, not a blanket failure on every task.

| Incident, ten trials each | Xenithium strict | Earlier vLLM strict |
|---|---:|---:|
| PostgreSQL startup | 4/10 | 9/10 |
| Pool exhaustion | 4/10 | 10/10 |
| Nginx stale upstream | 10/10 | 10/10 |
| VLAN drift | 6/10 | 8/10 |
| Docker DNS | 8/10 | 5/10 |

Prefix caching remained enabled. Of 1,309 responses, **1,299 had hits**;
**90,409,216 of 91,466,258 prompt tokens** were reused. Raw per-response usage
exactly matched the engine's before/after cache-counter deltas. Whole-task time
includes prefill, reasoning and tool-loop decisions; it is not isolated decode speed.
Historical vLLM and EXL3 traces lack per-response cached-token counts, so matching
their actual cache reuse with this run remains unverified. Missing counts do not
mean their caches were disabled.

The separately matched **28-case EXL3 subset** completed 19/28 on Xenithium,
26/28 on earlier Qwen4 vLLM, and 25/28 on Qwen3.8 EXL3. EXL3 used native xhigh;
Qwen4 used native High. This is partial EXL3 coverage, not a projected full score.

Weighted scores preserve the historical 30 completion / 40 progress / 10 workflow /
15 speed / 5 safety rubric. The speed term is normalized within the stated
matched cohort. The older vLLM score of 90.6 used a different speed comparison;
it is not interchangeable with the 84.07 above. Removing speed scales the
remaining 85 points to 100. No missing EXL3 trials are projected.

`quality-summary.json` retains all 50 selected and 50 earlier Qwen4 per-trial
grades, the 28 EXL3 grades, per-turn token/cache usage, payload hashes and exact
retained trace hashes. The original grades are unchanged. Quantization, KV format
and speculative engine differ between configurations; this result does not
isolate which difference caused the regression.

The separate offline `template-parity.json` audit reconstructed 116 requests:
native C++ and Jinja text/special segments matched the official Python encoder,
including turns after null reasoning. No prompt-rendering mismatch was found.
That rules out the audited template mismatch, without certifying numerical,
quantization, speculative execution or cache correctness.

## Five-seed target-only diagnostic

I repeated the five 32K PostgreSQL startup seeds with DFlash2 and prompt lookup
both disabled. Other target settings, native High controls, the 1GiB prefix-cache
budget and the explicit 1,048,576-token shared pool were preserved. Initial request
payload hashes matched. The diagnostic is separate from High50.

Both configurations passed **2/5**, with the same pass/fail/fail/fail/pass sequence.
All **139 responses** matched in content, reasoning and parsed tool-function
arguments after excluding generated call IDs and response metadata. Median
whole-task time increased from **19.426 to 29.645 seconds** without drafting.
This sample provides no quality gain from disabling speculative execution; it
supports keeping drafting enabled, without establishing parity on untested cases.

Removing the drafter changes memory placement and prefix snapshot capacity even
with the same KV pool and cache budget. `target-only-diagnostic.json` retains
these consequences, per-turn cache counts and trace hashes. Actual reuse was
4,781,888 of 4,852,712 prompt tokens, matching engine counters; speculative and
lookup step deltas were both zero. The original selected profile remains the
serving default. The broader quantization/KV/numerical quality question remains unresolved.

Recompute both matched weighted comparisons and audit the exported cache totals
without contacting a model, from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/verify_incident_summary.py \
  artifacts/b70-benchmarks/qwen4-xenithium-20261205/quality-summary.json
```

Public artifacts redact example home paths in generated text and machine-specific
filesystem prefixes. Timing and token usage are unchanged; `publication-redactions.json`
retains original and exported depth-file hashes.
