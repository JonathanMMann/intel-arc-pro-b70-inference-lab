# Reproducible OpenAI-compatible benchmarks

`run_openai_suite.py` is the repository's common measurement format for a running local vLLM, llama.cpp, or other OpenAI-compatible server. It does not start, stop, download, or reconfigure anything.

The versioned suite is deliberately no-prefix-cache: every request sends `cache_prompt: false`. It remains distinct from the Qwen daily-driver's warm/cached behavior.

```bash
python3 benchmarks/run_openai_suite.py \
  --url http://127.0.0.1:8000 \
  --model YOUR_SERVER_MODEL_ID \
  --backend vllm-xpu \
  --runtime 'vLLM X.Y / oneAPI X.Y / driver X.Y' \
  --command 'reviewed server command with no tokens or private paths'
```

Every run emits a `.jsonl` with one raw record per worker/repeat/cell, a `.metadata.json` with supplied settings and read-only hardware/PCIe evidence, and a generated `.md` table. The runner returns nonzero if any trial errors.

Runs are ignored by Git until reviewed. Move only selected, scrubbed artifacts into `artifacts/`, then add curated measurements to `data/benchmarks.json`.

This is adapted from owner-authored `AI Scripts/inference-bench`: `benchmark-suite-openai.py` supplied the fixed suite/output convention, `benchmark-openai.py` the streaming approach, and `orchestrate-benchmarks.py` the metadata contract. Process-management logic is intentionally excluded.

Synthetic word counts are stable inputs, not tokenizer-verified prompt token counts. `requested_prompt_tokens` means the cell size; completion throughput is reported only when the server supplies streamed usage.
