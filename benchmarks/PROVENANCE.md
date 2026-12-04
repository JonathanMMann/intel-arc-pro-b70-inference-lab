# Harness provenance

| Repository path | Classification | Source / license status |
|---|---|---|
| `run_openai_suite.py` | Adapted from my work | Derived from `inference-bench/benchmark-suite-openai.py` and `benchmark-openai.py`; rewritten with only the Python standard library and no server process management. |
| `suites/openai-local-standard-v1.json` | Adapted from my work | Normalized from `inference-bench/standard-suite.json`. |
| `run_decode_depth.py` | Adapted from my work | Portable extension of `vllm-depth-bench.py` and the EXL3 depth wrapper; tokenizer calibration, raw streaming evidence and explicit cache declarations replace older ambiguous accounting. |
| `suites/openai-decode-depth-v1.json`, `tests/test_decode_depth.py` | My original work | Versioned deeper workload and offline controls for calibration, streaming/token accounting and output identity. |
| `profiles/qwen38-b70.example.json` | Original template | Contains no local paths, credentials, or personal endpoints. |

The source `inference-bench/results/` reports are not imported because configuration captures can contain private local paths. New raw runs remain ignored until explicitly reviewed for publication.
