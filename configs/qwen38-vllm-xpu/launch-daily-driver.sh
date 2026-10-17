#!/usr/bin/env bash
set -euo pipefail
: "${B70_PATCHED_IMAGE:?Set the audited patched vLLM XPU image}"
: "${MODEL_DIR:?Set the Qwen3.8 model directory}"
docker run --rm --device /dev/dri --group-add video --ipc=host -p '127.0.0.1:8080:8080' \
  -e B70_MTP_BF16_DRAFT=1 -e VLLM_XPU_ENABLE_XPU_GRAPH=1 \
  -v "${MODEL_DIR}:/model:ro" "$B70_PATCHED_IMAGE" vllm serve /model \
  --quantization gptq --dtype float16 --max-model-len 131072 --gpu-memory-utilization 0.88 \
  --kv-cache-dtype fp8 --max-num-seqs 5 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --limit-mm-per-prompt '{"image":10}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
