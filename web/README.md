# Evidence Explorer

`index.html` is a dependency-free static dashboard for the repository's benchmark evidence. It supports filtering, sortable columns, row-level source detail, and a two-record comparison panel that preserves the `comparison_eligible` gate.

Regenerate the data whenever reviewed raw RTX JSONL artifacts change:

```bash
python3 tools/build_dashboard_data.py
```

For local viewing, serve the repository root rather than opening `index.html` directly:

```bash
python3 -m http.server 8000
# http://127.0.0.1:8000/web/
```

The dashboard only embeds source-backed B70 records that are explicitly documented in the README/Bonsai benchmark notes. It reads all retained RTX JSONL trials as reference controls and never marks them comparison-eligible until appropriate negotiated-link evidence is recovered.
