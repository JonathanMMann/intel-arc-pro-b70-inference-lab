#!/usr/bin/env bash
set -euo pipefail
source /opt/xenithium/scripts/oneapi-env.sh
source /opt/xenithium/scripts/b70/env-neo.sh
export LD_LIBRARY_PATH=/opt/xenithium/build:$LD_LIBRARY_PATH
export XEN_PLE_RESIDENT=${PLE_RESIDENT:-0} XEN_EFFORT_RAISE=0 XEN_QWEN38_MROPE=1 XEN_REQ_LOG=1
args=(--model /models/baked --served-model-name qwen4-xenithium
      --host 0.0.0.0 --port 8000 --tp 1 --card 0
      --context "${CONTEXT:-262144}" --slots "${SLOTS:-16}"
      --kv int8-v4 --kv-pool-tokens auto --reserve "${RESERVE:-1.6}"
      --vision off --moe-cpu off --graphs 1
      --prefill-chunk "${PREFILL_CHUNK:-4096}" --sample-threads "${SAMPLE_THREADS:-8}"
      --prefix-cache 1 --prefix-cache-gib "${PREFIX_CACHE_GIB:-1}"
      --kv-lend-pressure "${KV_LEND_PRESSURE:-lru}"
      --drafter "${DRAFTER:-1}" --drafter-cut 0 --step-rows 32
      --adaptive-depth "${ADAPTIVE_DEPTH:-0}"
      --lookup "${LOOKUP:-4}" --effort-raise 0)
if [[ ${DRAFTER:-1} == 1 ]]; then
  args+=(--drafter-model /models/dflash2 --drafter-feat-tap 1)
fi
exec /opt/xenithium/build/xenithium-server "${args[@]}" "$@"
