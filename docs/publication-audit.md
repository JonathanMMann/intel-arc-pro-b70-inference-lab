# Publication audit

Status as of 2026-10-29. `PASS` means the current working tree has direct evidence; `PENDING` is an ordered release step; `BLOCKED` names the external state that must change. This file is updated before the final commit.

| # | Status | Evidence / remaining action |
|---:|---|---|
| 1 | PENDING | Local directory and title are exact; GitHub description/topics wait for repository creation. |
| 2 | PASS | [`README.md`](../README.md) centers B70, explains controls, and links the owner articles. |
| 3 | PASS | README has exactly one `My Favorite Configuration` section and the validator enforces it. |
| 4 | PASS | Favorite table pins runtime, model, quantization, KV, context, MTP, concurrency caveat, shape, evidence, and later correctness limitation. |
| 5 | PASS | [`data/models.json`](../data/models.json) and the generated catalog cover every discovered owner-tested model/checkpoint family. |
| 6 | PASS | Canonical benchmark records link raw artifacts or authoritative owner articles and carry evidence classes. |
| 7 | PASS | No estimate has populated metrics; superseded/failed work is confined to clearly labeled research history. |
| 8 | PASS | The benchmark schema and records support the requested hardware/runtime/model/launch/metric fields; unavailable values are null. |
| 9 | PASS | Methodology explicitly prohibits inferring link state, revisions, or other metadata. |
| 10 | PASS | Canonical JSON validates; generated Markdown and the web view read the same source. |
| 11 | PASS | Pinned Qwen and bounded Bonsai launchers are documented. |
| 12 | PASS | Daily-driver mode restores prefix caching, vision limit, `qwen3_xml`, `qwen3`, FCFS, FP8 KV, MTP4, and mixed-split v5. |
| 13 | PASS | Warm/cache observations are separate; the favorite is explicitly no-prefix-cache; JIT/cache limits are documented. |
| 14 | PASS | Bonsai is labeled experimental throughout. |
| 15 | PASS | Accepted source retains packed native PQ2, DPAS prefill, FWHT, cyclic GDN, deterministic tests, runtime history, and profiling. |
| 16 | PASS | Packed 34-byte records and the approximately 6.83 GiB model invariant are enforced in documentation and policy. |
| 17 | BLOCKED | Fresh 17-test native suite passed; fresh full Paris real-vLLM oracle requires temporary B70 release from active `lsv`. Historical exact tokens are retained. |
| 18 | PASS | [`data/research/bonsai-profiling.json`](../data/research/bonsai-profiling.json) preserves 98.90%, 75.18%, 562.36 GB/s, and approximately 146 GB/s. |
| 19 | PASS | README and contributor entry explain unpack/convert/accumulate and instruction-path efficiency as the bottleneck. |
| 20 | PASS | The complete chronological experiment ledger records hypothesis, correctness, microbenchmark, real-runtime result, outcome, and reason. |
| 21 | PASS | Ledger explicitly covers Q8/ESIMD/SLM, XMX/DPAS, graph/compile, GDN, tiling, contiguous, scale-once, cache/repack, paired, and vector paths. |
| 22 | PASS | All seven requested short handles resolve to full SHAs in the research README and profiling JSON. |
| 23 | PASS | Current 11.758/38.041/287.231-second guarded results supersede earlier cells; chronology labels both. |
| 24 | PASS | Research README states what works, what is slow, attempted paths, and highest-value next problems. |
| 25 | PASS | [`external-prior-art.md`](external-prior-art.md) attributes newer OpenVINO signed-U2 DPAS work as external. |
| 26 | PASS | RTX results are `reference_control` only. |
| 27 | PASS | Physical RTX 3080 10 GiB identity and fresh separate Gen3 x1 capture are documented; historical rows keep link fields null and comparison disabled. |
| 28 | PASS | Methodology, reproducibility, contribution, systems, experimental status, and kernel guides exist. |
| 29 | PASS | Contribution paths cover benchmark execution, canonical metadata/raw evidence, and experimental kernel work. |
| 30 | PASS | Benchmarks, configs, systems/data, experiments, artifacts, and docs are separated. |
| 31 | PASS | Raw evidence is unchanged and protected by [`artifacts/SHA256SUMS`](../artifacts/SHA256SUMS). |
| 32 | PASS | File-level audit and excluded-material review are recorded before publication. |
| 33 | PASS | [`provenance-manifest.json`](provenance-manifest.json) records classification, source path/repo/commit, license, hash, and modifications for imported source. |
| 34 | PASS | No upstream tree is vendored; exact revisions/licenses and notices are retained in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). |
| 35 | PASS | Unreachable tokenizer/config snapshot and other uncertain assets remain excluded with reasons. |
| 36 | BLOCKED | Offline/schema/generated/link/syntax/secret/binary/provenance/checksum gates, 6+1 reference/contract tests, and 17 native B70 tests pass; full real-vLLM oracle remains. See [`validation-report.md`](validation-report.md). |
| 37 | PASS | Unrerun historical runtime cells and current blockers are explicitly labeled. |
| 38 | PASS | Validator scans credentials, private paths, model/generated binaries, and JSONL; imported artifacts are individually reviewed/hashed. |
| 39 | PASS | A publication-candidate commit was created with no unrelated modifications; it will be amended only for the pending runtime result/publication metadata. |
| 40 | PASS | Separate local clones of the candidate passed generated-table, validator, diff, and clean-status checks; repeat after any final amendment. |
| 41 | PASS | The clean-clone review confirmed the README states what works, experimental status, headline results, concurrency/correctness limits, reproduction, and contribution entry points. |
| 42 | BLOCKED | Create/push follows gates 17/36. Read-only probes found no GitHub SSH key, helper credential, CLI, or browser session; owner authentication is required before remote creation. |
| 43 | PENDING | Final response will cite this audit, tests, URL, SHA, and documented limitations. |
