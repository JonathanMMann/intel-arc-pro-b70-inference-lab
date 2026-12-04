# Research status

| Area | Status |
|---|---|
| Current Qwen3.8 EXL3 daily driver | stopped-container configuration inspected December 4; pinned 4 bpw/MTP3/FP8 KV/262144-context recipe and existing benchmarks documented; no new EXL3 GPU run |
| Historical Qwen3.8 GPTQ MTP4 | owner measurements and pinned launchers retained separately from current EXL3 |
| Qwen4 experimental XPU port | both quantizations completed standard suites; broader INT4 depth sweep completed through 120000 actual prompt tokens; serving now defaults to prefix cache enabled on port 8000 with a direct hit-counter check |
| Bonsai packed PQ2_0 implementation | accepted checkout `a80bafe1…` imported in runnable package layout; packed 34-byte records preserved |
| Bonsai native correctness | 17 native PQ2/row-map/FWHT/GDN tests passed on the physical B70 in a fresh process after building the extension in a writable temporary copy |
| Bonsai reference/contract tests | pinned-container run: 6 passed, 1 XPU-only reference test skipped because that non-device container intentionally exposed no GPU |
| Bonsai real-vLLM oracle | historical accepted evidence retained; no fresh rerun claimed; B70 currently serves the Qwen4 experiment and the EXL3 container is preserved stopped |
| Bonsai performance/profiling | accepted historical p512/p2048/p8192 and matched profiler evidence reconciled; no fresh throughput rerun claimed |
| RTX 3080 controls | raw results included; physical 10 GiB identity and a fresh separate Gen3 x1 observation captured; historical runs remain comparison-ineligible |
| Publication | repository published on GitHub; offline source/evidence checks remain required for updates; unrun runtime gates are not represented as passes |

The offline validator checks canonical data, generated tables, evidence paths, JSONL parsing, shell/Python syntax, links, provenance hashes, secrets/private paths, and unreviewed binaries. Runtime and environment blockers are reported rather than converted into passes.

Exact commands, environments, and results are summarized in [`validation-report.md`](validation-report.md).
