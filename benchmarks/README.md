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

Offline verification, requiring no GPU or live server:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s benchmarks/tests -p 'test_decode_depth.py' -v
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
