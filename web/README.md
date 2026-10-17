# Evidence Explorer

`index.html` is a dependency-free static dashboard. It reads source files directly in the browser—there is no build step and no generated aggregate dataset:

- `data/curated-b70-records.json` holds the small, manually audited B70/Bonsai records backed by README and research notes.
- `data/rtx-jsonl-sources.json` lists each retained raw RTX JSONL file.
- The browser fetches each listed artifact directly from `../artifacts/rtx3080-benchmarks/` and normalizes it in memory for filtering, sorting, detail, and comparison.

When a reviewed raw RTX JSONL artifact is added, add its filename to `data/rtx-jsonl-sources.json`. When an explicit B70/Bonsai measurement is approved, add its source-backed record to `data/curated-b70-records.json`.

For local viewing, serve the repository root rather than opening `index.html` directly:

```bash
python3 -m http.server 8000
# http://127.0.0.1:8000/web/
```

RTX entries remain comparison-ineligible until the required negotiated PCIe link evidence is recovered.
