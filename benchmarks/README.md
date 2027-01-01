# Reproducible OpenAI-compatible benchmarks

`run_openai_suite.py` is the repository's common measurement format for a running local vLLM, llama.cpp, or other OpenAI-compatible server. It does not start, stop, download, or reconfigure anything.

The versioned suite sends `cache_prompt: false`. This is a request option, not proof that engine prefix caching is disabled: vLLM must be configured separately. Record the actual server cache configuration before claiming a cold/no-cache measurement.

```bash
python3 benchmarks/run_openai_suite.py \
  --url http://127.0.0.1:8000 \
  --model YOUR_SERVER_MODEL_ID \
  --backend vllm-xpu \
  --runtime 'vLLM X.Y / oneAPI X.Y / driver X.Y' \
  --command 'reviewed server command with no tokens or private paths'
```

Every run emits a `.jsonl` with one raw record per worker/repeat/cell, a `.metadata.json` with supplied settings and read-only hardware/PCIe evidence, and a generated `.md` table. The runner returns nonzero if any trial errors.

Runs are ignored by Git until reviewed. Move only selected, scrubbed artifacts into `artifacts/`, then add curated measurements to `data/benchmarks.json`.

For an authenticated endpoint, supply its key through `INFERENCE_BENCH_API_KEY`.
The standard, decode-depth, and public-code runners send it in the Authorization header; it is excluded from metadata
and saved request bodies. Other API-key environment variables are not read.

Chat-only servers can use `--suite benchmarks/suites/openai-chat-standard-v1.json`.
This explicitly named subset preserves the three chat cells of the six-cell
standard, including their request sizes and concurrency. It omits legacy raw
completion endpoints rather than translating them into chat requests. Record
the backend's unsupported routes and keep the subset label in all comparisons.
With one server slot, its four-client cell measures queued requests, not four
simultaneous engine decodes. The raw-completion depth runner requires a backend
that actually exposes that endpoint; a separate chat depth harness must retain
its own name, prompt-depth accounting, and methodology.

This is adapted from my earlier benchmark harness: `benchmark-suite-openai.py` supplied the fixed suite/output convention, `benchmark-openai.py` the streaming approach, and `orchestrate-benchmarks.py` the metadata contract. Process-management logic is intentionally excluded.

Synthetic word counts are stable inputs, not tokenizer-verified prompt token counts. `requested_prompt_tokens` means the cell size; completion throughput is reported only when the server supplies streamed usage.

Use `--chat-template-kwargs '{"enable_thinking":false}'` when the server needs
an explicit request to disable thinking. The option applies only to chat cells
and is recorded in run metadata. Omitting it preserves the historical requests.


## Decode at depth

[`run_decode_depth.py`](run_decode_depth.py) ports my deeper context-sweep
workflow into a separate portable runner. It leaves the existing six-cell v1 suite
unchanged. [`suites/openai-decode-depth-v1.json`](suites/openai-decode-depth-v1.json)
defines single-stream **completion** requests at 512, 8192, 32768, 65536 and
120000 prompt tokens, with 256 output tokens, one warmup and three measured trials
per supported depth. It measures throughput, not retrieval correctness or code quality.

Example for an already-running Qwen4 server configured with a 131072-token ceiling:

```bash
python3 benchmarks/run_decode_depth.py \
  --url http://127.0.0.1:8000 --model qwen4 \
  --max-model-len 131072 --engine-prefix-cache enabled \
  --backend vllm-xpu-qwen4-experimental \
  --runtime 'pinned source/image/patch identifiers from the launch receipt' \
  --command 'configs/qwen4-vllm-xpu/launch.py serve' \
  --out-dir benchmarks/runs/qwen4-depth --run-name qwen4-depth
```

`--engine-prefix-cache enabled` **declares an independently configured server
setting**; the runner does not change or verify it. The default declaration is
`unknown`. A unique leading request nonce limits prefix reuse but does not prove
cold engine state. The runner never starts/stops a server, flushes its cache or
changes its configuration.

The Qwen4 serving presets now enable prefix caching. The published December 4
depth run used it disabled: reproducing that setting requires launching with
`serve --no-prefix-caching`, declaring `--engine-prefix-cache disabled`, and
retaining the launch option in `--command` metadata.

The running context ceiling comes from `--max-model-len` or `/v1/models`; an
unknown ceiling requires the explicit argument. Targets that cannot fit output
plus the suite's 32-token margin are recorded as skipped. For the 64K alternative,
use `--max-model-len 65536 --depths 512,8192,32768,60000`. For a 256K dense server,
use its actual ceiling and, for example,
`--depths 512,8192,32768,65536,120000,240000`. A configured ceiling is not evidence
that every model/depth can allocate or generate successfully.

The runner calibrates each synthetic prompt using `/tokenize`, records the
actual count (within 0.5% or eight tokens below the target), and prefers the
server's prompt usage when supplied. `/tokenize` is required; vLLM and llama.cpp
request shapes are supported. It never estimates sampled output tokens by
retokenizing generated text. Missing streamed completion usage, incomplete
streams, errors and short fixed-length outputs remain explicit failures.
`ignore_eos:true` requests the fixed output length; use `--allow-eos` only when
variable output length is intended or the backend cannot honor it.

Each run writes incrementally flushed `.jsonl` trials with exact synthetic
requests, server events, event timing, generated text and usage; `.metadata.json`;
`.summary.json` medians; and a `.md` report. Warmups are retained separately and
excluded from medians. Default behavior stops further requests after an error;
`--continue-on-error` is available. Unsupported depths and unattempted trials
are not counted as successful measurements. Generation, repetitions and warmup
can be overridden with `--gen`, `--repeats` and `--warmup`.

The main decode estimate is `(server completion tokens - 1) / (last content event
- first content event)`. The old `completion tokens / (response end - first
content event)` rate is retained as `legacy_decode_tps` for interpreting historical
reports. Empty/role/usage events do not start TTFT. Speculative decoding can emit
several tokens in one event; neither metric is exact per-token device latency.
Effective prefill is actual prompt tokens / TTFT and includes host/queue overhead.

## Concurrency scaling

The historical six-cell v1 suite tests C1 and C4 only. It is not a concurrency
sweep; the eight-history cache-retention check is sequential. Older llama.cpp
Qwen3.6 C1/C4/C8 and vLLM Qwen3.8 C2/C5 measurements do not establish the scaling
of Qwen4/Xenithium.

Add the versioned sweep to the common runner with `--concurrency-sweep`:

```bash
python3 benchmarks/run_openai_suite.py \
  --url http://127.0.0.1:8000 --model qwen4-xenithium \
  --concurrency-sweep --sweep-max-model-len 262144 \
  --engine-prefix-cache enabled --timeout 900 \
  --chat-template-kwargs '{"enable_thinking":false}'
```

This runs the historical cells unchanged, then the separate
[`openai-concurrency-sweep-v1`](suites/openai-concurrency-sweep-v1.json) stage:
**C1, C2, C3, C4, C5, C6 and C8 at 8K/32K native chat prompt tokens**, with 512
output tokens, one warmup and three measured bursts per cell. Each synchronized
fresh burst is followed by an exact-request cache replay. The complete default
matrix is 348 measured and 116 warmup generation requests when cache replay is
enabled. Run it on a quiet endpoint; the runner cannot exclude other clients.
The companion stage has its own output directory and status in common-suite
metadata. Neither runner launches, stops or reconfigures a server.

The standalone runner supports `--levels`, `--depths`, `--gen`, `--repeats`,
`--warmup`, `--max-model-len`, `--workload` and `--prepare-only`. Preparation uses
native chat `/tokenize` only; no generation. Save and reuse its `workload.json`
with `--workload` (or `--sweep-workload` on the common runner) for matched
configuration comparisons. No timestamps or new nonces are inserted on replay.
Different concurrency cohorts use distinct saved leading markers and therefore
measure a workload family, not identical-token kernel scaling. Rerunning a saved
fresh workload against an already populated cache can contaminate fresh cells.

Actual usage must show zero cached tokens for a verified fresh result, or at
least 90% prompt reuse for a verified cached result. Unreported cache counts,
partial hits and replay misses are explicit and excluded from those rates;
the runner exits nonzero for unverified measured cells. Declaring
`--engine-prefix-cache disabled` omits cache replay; it does not turn caching off.
Missing usage, short fixed outputs, incomplete streams and native-count mismatch
remain errors, and further generation stops after an erroneous burst.

`requests.jsonl` retains exact payloads, hashes, timed server events, generated
text (including reasoning), usage and errors. `batches.jsonl` records synchronized
wall time, combined end-to-end output throughput, per-stream decode, TTFT and
response-time median/p95, launch spread and peak overlapping output windows.
`summary.json` and `README.md` summarize verified measured bursts only. Combined
throughput divides all output tokens by batch wall time, including prompt wait;
it is never inferred by adding per-stream rates. Client count and overlapping
output windows do not establish simultaneous engine slot count. Unsupported
per-request context sizes are recorded as skips; shared KV capacity can still
queue a burst. Supply launch receipts to interpret that behavior.

The separate `b70-nemo-glimmer/full_speed.py` orchestration also accepts
`--concurrency-sweep` and `--sweep-workload`. Historical invocations keep their
original stages. Its frozen deployment/idle checks surround the new stage too.

### Prompt arrival during ongoing decode

`run_prefill_interference.py` adds a separate Xenithium-specific experiment for
the temporary slowdown when a new agent submits a long prompt:

```bash
python3 benchmarks/run_prefill_interference.py \
  --url http://127.0.0.1:8000 --model qwen4-xenithium \
  --out-dir benchmarks/runs/prefill-interference
```

Default incumbent counts are 1/3/5/7, each with a 32K prompt already cached and
generating. A newcomer submits a fresh 32K or 120K prompt; a cached 32K arrival
provides a control. Two passes reverse incumbent-count order. Each scenario
measures four-second windows before arrival, with everybody decoding after the
arrival's first token, and after the newcomer disconnects. It separately measures
the entire arrival-to-first-token wait, which includes CPU preparation and queue
time as well as prefill. There are 24 standard scenarios plus two separate
memory-pressure scenarios: three 192K incumbent contexts (576K total) followed
by a 120K arrival. These distinguish stream count from the pressure of large
retained contexts. Use `--skip-pressure-case` to omit that separate check. This
is a bounded experiment, not a task-completion soak.

The runner uses the native `/xenithium/v1/events` slot context-position counters
at 250 ms intervals. With incumbent slots held in decode, changes in those
positions give native token progress. A completed 2048-token validation response
must match the global generation counter, and slot progress must be observed,
before interference scenarios run. No sampled text is retokenized, no logprobs
are requested, and generation tracing remains disabled. An initial validation
found that traced text chunks can omit annotations for buffered tokens; those
annotations are therefore not used to reconstruct token counts.

Incumbents and newcomers are deliberately disconnected after the observation
windows; their partial streams are labeled `cancelled_by_design`, with no invented
final usage. Actual token rates come from native slot progress. Per-stream and
combined incumbent rates, longest observed silences, raw timed chunks, and 10 Hz
server counters are retained. Counter deltas distinguish prefill, decode and
cache restoration time and verify whether the newcomer was fresh or cached.
Raw arrival-wait statistics should not be described as pure GPU kernel timings.
Rates use first/last native ticks wholly inside each phase, without interpolation.
Phases shorter than two ticks have unavailable token rates; their client-visible
silence is still recorded. Output gaps use client event times and include network
and buffering effects. The raw server ticks also show actual prefill/decode slots.

`--incumbents`, `--arrival-depths`, `--incumbent-depth`, `--seconds`, `--repeats`
and `--timeout` customize the matrix; `--validate-only` checks native counters and
slot telemetry only. The runner requires an already-running, otherwise quiet
Xenithium server and never starts or reconfigures it.

Use `--workload path/to/workload.json` to replay saved incumbent requests and
arrival cells exactly, including their leading cache markers. With this option,
the saved cells determine the matrix instead of the matrix flags, and prompt
calibration is skipped. A smaller saved workload can select only relevant cells
for a setting comparison. The runner verifies request hashes, model IDs and
incumbent counts, records the source workload digest, and still runs the native
counter validation and fresh/cached checks.

Offline verification, requiring no GPU or live server:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s benchmarks/tests -v
```

## Public-code document throughput

[`run_code_document_depth.py`](run_code_document_depth.py) measures a separate
120K prompt with public source documents and a fixed code-writing task. It uses
the pinned Xenithium checkout as its source corpus, requires native chat token
counting at `/tokenize`, and retains exact requests, streams and source hashes.
One warmup and three measured requests each generate 1,024 tokens with thinking
off. The runner never executes or grades generated code. Prefix-cache state is
declared with `--engine-prefix-cache`; actual cached-token usage is recorded.

```bash
python3 benchmarks/run_code_document_depth.py --url http://127.0.0.1:8000 \
  --model qwen4-xenithium --source-dir /path/to/pinned-xenithium-checkout \
  --out-dir benchmarks/runs/code-document-120k --engine-prefix-cache enabled
```

## Proxbench run visibility

Incident runs must use the shared runner's automatic dashboard registration before
model requests, including runs in custom output folders. New wrappers register
their output and full plan at creation; the common lifecycle independently
enforces registration and fails before inference if it cannot register. Live
projected scores and final verified grades remain distinct. See the
[registration invariant](../docs/benchmark-methodology.md#proxbench-dashboard-registration).
The separate speed/cache suites above are not Proxbench incident matrices.
