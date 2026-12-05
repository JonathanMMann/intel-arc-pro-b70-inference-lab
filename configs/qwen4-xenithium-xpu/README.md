# Qwen4 on Xenithium: experimental single-B70 setup

I am testing the unofficial [Qwen4 Xenithium port](https://github.com/nxtlvlyt/qwen4-b70-xenithium)
on one B70 with 32GB system RAM. This is a separate engine from vLLM.
The embedding table stays file-backed on NVMe (`XEN_PLE_RESIDENT=0`).
Prefix caching is enabled with a 1GiB host budget. Experts execute on the GPU;
CPU expert computation is disabled. This profile serves text requests.

The serving profile uses 16 scheduler slots, a 262,144-token per-request ceiling,
4,096-token prefill chunks, eight sampling threads and 1.6GiB reserved VRAM.
The slots share a KV pool; they do not promise 16 simultaneous 256K requests.
Under memory pressure, `--kv-lend-pressure lru` discards older parked prefixes
before lending GPU expert storage back to KV. This is a cache policy choice,
not a separately isolated performance claim.

The target is converted locally from official `Qwen/Qwen4-35B-A3B`, revision
`849378c8db0d4537b7c6731738147378729d8920`. All 33 source-weight hashes and
the draft-model hash matched their pinned publisher metadata before conversion.
Quantization is RTN INT4 symmetric group-128 experts, INT8 dense weights at load,
and INT8 row-scaled embedding tables. KV uses INT8 keys and INT4 values.
The draft model is `RadixArk/Qwen4-35B-A3B-Dflash2`, revision
`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`. The target verifies every proposal
(`--drafter-cut 0`); prompt lookup drafting is enabled.

## Status

Initial integration checks pass: native token counts equal generation usage,
off/low/high reasoning requests have distinct native prompts, arithmetic and
tool parsing work, and repeated prompts produce prefix-cache hits.
The configured ceiling is 262,144 tokens. The completed depth sweep reached
239,999 actual prompt tokens plus 256 generated tokens, with no cache reuse
in those trials. It does not establish long-context answer accuracy.

Initial 32K/120K screens compared prefill chunks of 2,048, 4,096 and 8,192.
Their 120K first-token times were 22.00, 21.29 and 21.49 seconds, respectively.
I kept 4,096 for repeated validation; these one-shot screens do not establish
an exhaustive optimum. Decode varied with the generated continuation and
speculative acceptance, so I did not select a chunk by its highest decode rate.

The publisher's exact short-prompt mix reproduced at **333.4 tok/s median**
over 18 runs, versus **142.8 tok/s** without drafting. All 18 paired answers
were identical text. These are short prompts with 512-token replies, thinking
off; speed depends strongly on the generated content. They are not a
long-context or task-accuracy result.

This remains experimental: 30/31 host gates passed, with the fork's documented
`thinking-budget-host` failure; that feature is disabled. Nine of ten selected
GPU gates passed. The MoE gate failed four prefill-versus-decode equivalence
assertions; its deterministic numerical discrepancies remain under investigation.
No tolerance was relaxed. The full 50-trial High incident benchmark completed
with prefix caching enabled: **32/50 strict passes**, versus **42/50** for my
earlier Qwen4 vLLM High setup. Median task time was 20.60 versus 125.56 seconds.
This quality regression prevents adopting it as my daily-driver replacement.

The selected profile disables adaptive draft depth (`--adaptive-depth 0`).
With adaptive depth enabled, the 16-slot short-prompt median fell to 251.4 tok/s
after the complete depth sweep. Fixed depth held 332.9 before and 337.1 after
a separate long-context stress control, then **333.2 tok/s** after the full
selected sweep; all 18 final answers matched the publisher. This changes the
adaptive scheduling package, without changing quantization or kernels.

A separate public-code-document workload at exactly 120,000 prompt tokens
produced **353.6 tok/s**, **21.58 s** first-token latency and **24.48 s** total
latency (three measured 1,024-token replies). Generated code was not executed
or graded. The common suite completed 36 streams and the depth suite completed
21 measured trials plus seven warmups. See the [raw results and limits](../../artifacts/b70-benchmarks/qwen4-xenithium-20261205/README.md).

## Reproduce

Choose a work directory on fast local storage. Source weights, conversion output
and build images require substantial disk space; the official download is about
114GB. Docker and the Hugging Face `hf` CLI are required.

```bash
XEN_WORK_DIR=../qwen4-xenithium-work
python3 configs/qwen4-xenithium-xpu/prepare.py source --work-dir "$XEN_WORK_DIR"
python3 configs/qwen4-xenithium-xpu/prepare.py download --work-dir "$XEN_WORK_DIR"
python3 configs/qwen4-xenithium-xpu/prepare.py build --work-dir "$XEN_WORK_DIR"
python3 configs/qwen4-xenithium-xpu/prepare.py bake --work-dir "$XEN_WORK_DIR"
python3 configs/qwen4-xenithium-xpu/launch.py --work-dir "$XEN_WORK_DIR"
python3 configs/qwen4-xenithium-xpu/preflight.py --out "$XEN_WORK_DIR/runs/preflight.json"
```

The server model ID is `qwen4-xenithium`, on `http://127.0.0.1:8000/v1`.
`--replace` replaces only the experiment container. The launcher requires the
B70 to be free of the existing EXL3/vLLM servers. `--dry-run` prints its command.
`--ple-resident` is an optional future RAM-resident configuration; it was not
used for the NVMe measurements.

The runtime pins engine commit `ef30542bbd7c4f1a3e9e35d90d9673c3b69f4c6d`,
oneAPI 2026.2 and the unpacked Intel compute runtime 26.44.40734.8.
It runs inside Docker. The host kernel and system driver packages are not changed.
`tokenize.patch` adds a text-only `/tokenize` route using the existing native
prompt preparation, without submitting generation. Its host test checks token
counts against generation usage. Generation algorithms are unchanged by this patch.

For the common repository suite, explicitly disable thinking in chat requests:

```bash
python3 benchmarks/run_openai_suite.py --url http://127.0.0.1:8000 \
  --model qwen4-xenithium --backend xenithium-xpu \
  --chat-template-kwargs '{"enable_thinking":false}'
python3 benchmarks/run_decode_depth.py --url http://127.0.0.1:8000 \
  --model qwen4-xenithium --max-model-len 262144 \
  --engine-prefix-cache enabled --backend xenithium-xpu \
  --depths 512,8192,32768,65536,120000,192000,240000
```

For the separate public-code throughput control (requires the native `/tokenize` route):

```bash
python3 benchmarks/run_code_document_depth.py --url http://127.0.0.1:8000 \
  --model qwen4-xenithium --source-dir "$XEN_WORK_DIR/source" \
  --out-dir "$XEN_WORK_DIR/runs/code-document-120k" --engine-prefix-cache enabled
```

Xenithium is Niluthon's engine; this port is by nxtlvltech and is not endorsed
by upstream. See [upstream license](LICENSE.upstream) and
[upstream notices](NOTICE.upstream). Model weights and draft weights are
downloaded separately and are not included in this repository.
