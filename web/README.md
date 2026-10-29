# Canonical evidence web view

Serve the repository root, not this directory alone:

```bash
python -m http.server 8000
```

Then open `http://127.0.0.1:8000/web/`. The page reads `data/benchmarks.json` directly. It deliberately contains no hand-maintained benchmark copy, so the generated Markdown table and web view share one canonical source. Raw artifacts remain under `artifacts/` and are linked through each record's provenance.
