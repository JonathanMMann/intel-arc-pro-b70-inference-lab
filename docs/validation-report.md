# Validation report

Date: 2026-10-29. Runtime image for Bonsai tests: `bonsai-oneapi-xpu-dev@sha256:e8b4bda2c96c9068e1413711685cf96b0cf85b33d1c6840b2cb5995435f45a71`.

## Offline publication gate

From the repository root:

```bash
python3 tools/generate_tables.py --check
python3 tools/validate_repo.py
git diff --check
```

Result: pass. The validator covers canonical JSON structure/classes/evidence, model-catalog evidence, required README claims, Bonsai profiling invariants and recovery handles, negative-ledger families, JSONL parsing, artifact SHA-256 checks, shell/Python/JavaScript syntax, generated tables, internal links, provenance hashes/fields, credentials, private paths, and unreviewed/model binaries.

## Bonsai reference and contract tests

The pinned container mounted the public research tree read-only, the exact Prism checkout read-only, and the reviewed GGUF read-only. It ran:

```bash
python -m pytest -ra \
  tests/test_reference.py \
  tests/test_gguf_contract.py \
  tests/test_vllm_registration.py
```

Result: **6 passed, 1 skipped in 9.82 seconds**. The skipped case was the explicitly XPU-only PyTorch fallback comparison; this container intentionally exposed no device. Prism C dequantization equality, FWHT/linear behavior, flat rows, GGUF contract, and out-of-tree vLLM registration passed.

## Bonsai native B70 tests

The public tree was copied from a read-only mount into disposable container storage. The run sourced oneAPI, selected `CC=icx CXX=icpx`, built the native extension, set `BONSAI_NATIVE_PQ2_TEST=1`, and executed:

```bash
python -m pytest -ra \
  tests/test_native_pq2_xpu.py \
  tests/test_native_gdn_xpu.py
```

Result: **17 passed in 1.75 seconds** on the physical Intel Arc Pro B70. This covers the packed PQ2 shapes, row mapping, accepted FWHT paths, and native cyclic-GDN primitives. The build emitted only the documented compiler-compatibility and deprecated-SYCL-accessor warnings. The first bootstrap attempt used the shell's default GCC and correctly failed on `-fsycl`; the public launcher was then fixed to initialize oneAPI and select `icpx`, after which the unchanged source built and all tests passed.

The active `lsv` service remained running throughout these small-tensor tests.

## Web view

A temporary loopback server returned HTTP 200 for `web/`, `data/benchmarks.json`, and `web/assets/app.js`. The JSON parsed successfully and Node syntax checking passed. The page reads canonical benchmark JSON directly.

## Pending real-runtime gate

The full 6.83 GiB Bonsai real-vLLM load and deterministic 16-token Paris oracle cannot coexist with the active B70 `lsv` allocation. It remains pending explicit authority for a stop-test-restart interruption. Historical accepted-checkout token IDs and text remain retained but are not mislabeled as freshly rerun.

## Clean-clone/new-owner review

The publication candidate was cloned into new temporary directories without local object sharing. In those clones:

- `python3 tools/generate_tables.py --check` passed;
- `python3 tools/validate_repo.py` passed;
- `git diff --check` passed;
- `git status --porcelain` was empty;
- README discovery, reproduction, limitations, and contribution links were reviewed from a new-owner perspective.

This check must be repeated if the candidate is amended after the real-runtime gate.
