# Contributing benchmark results

1. Fork the repository and run the existing OpenAI suite or an explicitly documented equivalent harness.
2. Keep raw output unchanged. Add a scrubbed copy under `artifacts/` and record its SHA-256 when possible.
3. Add one record per interpretable result to [`data/benchmarks.json`](../data/benchmarks.json). Use `null` for unknown metadata; do not infer PCIe link state, model revisions, or runtime versions.
4. Classify the result honestly: my measurements use `owner_measurement`; contributions from others normally use `external_community`. Reference controls and estimates have separate classes.
5. Run `python3 tools/generate_tables.py` and `python3 tools/validate_repo.py`.
6. In the pull request, state whether the run was cold/warm, prefix-cached, JIT-affected, single-stream/concurrent, and whether the exact command can be published.

Do not commit model weights, container layers, compiled extensions, credentials, private endpoints, home-directory paths, or full environment dumps.
