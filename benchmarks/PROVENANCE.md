# Harness provenance

| Repository path | Classification | Source / license status |
|---|---|---|
| `run_openai_suite.py` | Adapted owner-authored work | Derived from `AI Scripts/inference-bench/benchmark-suite-openai.py` and `benchmark-openai.py`; rewritten with only the Python standard library and no server process management. |
| `suites/openai-local-standard-v1.json` | Adapted owner-authored work | Normalized from `AI Scripts/inference-bench/standard-suite.json`. |
| `run_decode_depth.py` | Adapted owner-authored work | Portable extension of `AI Scripts/vllm-depth-bench.py` and the EXL3 depth wrapper; tokenizer calibration, raw streaming evidence and explicit cache declarations replace older ambiguous accounting. |
| `suites/openai-decode-depth-v1.json`, `tests/test_decode_depth.py` | Original owner-authorized work | Versioned deeper workload and offline controls for calibration, streaming/token accounting and output identity. |
| `profiles/qwen38-b70.example.json` | Original template | Contains no local paths, credentials, or personal endpoints. |

The source `inference-bench/results/` reports are not imported because configuration captures can contain private local paths. New raw runs remain ignored until explicitly reviewed for publication.
