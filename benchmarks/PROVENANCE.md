# Harness provenance

| Repository path | Classification | Source / license status |
|---|---|---|
| `run_openai_suite.py` | Adapted owner-authored work | Derived from `AI Scripts/inference-bench/benchmark-suite-openai.py` and `benchmark-openai.py`; rewritten with only the Python standard library and no server process management. |
| `suites/openai-local-standard-v1.json` | Adapted owner-authored work | Normalized from `AI Scripts/inference-bench/standard-suite.json`. |
| `profiles/qwen38-b70.example.json` | Original template | Contains no local paths, credentials, or personal endpoints. |

The source `inference-bench/results/` reports are not imported because configuration captures can contain private local paths. New raw runs remain ignored until explicitly reviewed for publication.
