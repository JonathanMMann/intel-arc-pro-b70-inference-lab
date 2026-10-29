# Research status

| Area | Status |
|---|---|
| Qwen3.8 B70 vLLM XPU favorite configuration | historical owner measurement reconciled to the owner article; pinned benchmark and daily-driver launchers included |
| Bonsai packed PQ2_0 implementation | accepted checkout `a80bafe1…` imported in runnable package layout; packed 34-byte records preserved |
| Bonsai native correctness | 17 native PQ2/row-map/FWHT/GDN tests passed on the physical B70 in a fresh process after building the extension in a writable temporary copy |
| Bonsai reference/contract tests | pinned-container run: 6 passed, 1 XPU-only reference test skipped because that non-device container intentionally exposed no GPU |
| Bonsai real-vLLM oracle | historical accepted evidence retained; fresh rerun blocked while production `lsv` owns B70 VRAM |
| Bonsai performance/profiling | accepted historical p512/p2048/p8192 and matched profiler evidence reconciled; no fresh throughput rerun claimed |
| RTX 3080 controls | raw results included; physical 10 GiB identity and a fresh separate Gen3 x1 observation captured; historical runs remain comparison-ineligible |
| Publication | blocked pending fresh B70 real-runtime gate, clean-clone review, final commit, and remote creation |

The offline validator checks canonical data, generated tables, evidence paths, JSONL parsing, shell/Python syntax, links, provenance hashes, secrets/private paths, and unreviewed binaries. Runtime and environment blockers are reported rather than converted into passes.

Exact commands, environments, and results are summarized in [`validation-report.md`](validation-report.md).
