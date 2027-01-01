# Canonical evidence web view

Serve the repository root, not this directory alone:

```bash
python -m http.server 8000
```

Then open `http://127.0.0.1:8000/web/`. The page reads `data/benchmarks.json` directly. It deliberately contains no hand-maintained benchmark copy, so the generated Markdown table and web view share one canonical source. Raw artifacts remain under `artifacts/` and are linked through each record's provenance.

Concurrency runs are discovered from canonical records with a `series.run_id`.
The run selector identifies GPU, model configuration, engine and date. Its five
SVG charts are generated from those same records by `tools/generate_tables.py`;
the Markdown tables and chart regeneration checks share that command. Per-stream
decode and combined end-to-end output have separate columns and axes. The 192K
context-pressure case is kept in the full table rather than mixed into the
standard 32K incumbent chart lines.
