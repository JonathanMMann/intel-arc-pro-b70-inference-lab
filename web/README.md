# Evidence Report

This is a buildless, source-backed static report. It has three intentional layers:

1. **Primary B70 evidence**: the current publication view, repeated p512/g128 records, and the six standard-suite cells.
2. **RTX 3080 reference**: the three valid Bonsai llama-bench repetitions, displayed beside B70 but explicitly blocked from cross-GPU comparison.
3. **Bonsai R&D ledger**: selected accepted, experimental, and rejected results. It is not a flat list of raw attempts.

Data is loaded directly in the browser:

- `data/report-data.json` is the small audited report manifest. Every entry carries an exact repository source path.
- `data/rtx-jsonl-sources.json` lists retained raw cache-session JSONL artifacts; they load only when **Include raw RTX cache trials** is enabled.
- `artifacts/b70-benchmarks/` retains the imported B70 raw repetitions and standard-suite output referenced by the report.

For local viewing, serve the repository root:

```bash
python3 -m http.server 8000
# http://127.0.0.1:8000/web/
```

Do not promote a raw cache observation, invalid command attempt, partial run, or Bonsai microbenchmark to a headline benchmark. Update `report-data.json` only after reviewing its cited raw evidence and metadata.
