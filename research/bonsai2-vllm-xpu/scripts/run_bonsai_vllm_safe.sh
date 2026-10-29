#!/usr/bin/env bash
# Conservative one-stream B70 launcher for the accepted packed eager path.
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${BONSAI_GGUF_PATH:?Set BONSAI_GGUF_PATH to the reviewed PQ2_0 GGUF}"
: "${BONSAI_MODEL_CONFIG_DIR:?Set BONSAI_MODEL_CONFIG_DIR to reviewed model/tokenizer config assets}"
: "${PRISM_LLAMA_CPP:?Set PRISM_LLAMA_CPP to PrismML-Eng/llama.cpp at 9a9394a895b96003ca842a6041cb28ac49a108f7}"

image=${BONSAI_IMAGE:-bonsai-oneapi-xpu-dev@sha256:e8b4bda2c96c9068e1413711685cf96b0cf85b33d1c6840b2cb5995435f45a71}
name=${BONSAI_CONTAINER_NAME:-bonsai-vllm-safe}
port=${BONSAI_PORT:-8096}
gpu_fraction=${BONSAI_GPU_MEMORY_UTILIZATION:-0.75}
host_limit=${BONSAI_HOST_MEMORY_LIMIT:-12g}
host_reserve_gib=${BONSAI_HOST_MEMORY_RESERVE_GIB:-8}
max_model_len=${BONSAI_MAX_MODEL_LEN:-1024}
max_batched_tokens=${BONSAI_MAX_BATCHED_TOKENS:-1024}

for path in "$BONSAI_GGUF_PATH" "$BONSAI_MODEL_CONFIG_DIR" "$PRISM_LLAMA_CPP"; do
    if [[ ! -e "$path" ]]; then
        echo "required path does not exist: $path" >&2
        exit 2
    fi
done
if ! [[ "$max_batched_tokens" =~ ^[0-9]+$ ]] || (( max_batched_tokens < 1 || max_batched_tokens > 1024 )); then
    echo "BONSAI_MAX_BATCHED_TOKENS must be an integer in [1, 1024]" >&2
    exit 2
fi
if ! [[ "$max_model_len" =~ ^[0-9]+$ ]] || (( max_model_len < max_batched_tokens || max_model_len > 9216 )); then
    echo "BONSAI_MAX_MODEL_LEN must be between BONSAI_MAX_BATCHED_TOKENS and 9216" >&2
    exit 2
fi
if ! [[ "$gpu_fraction" =~ ^0\.[0-9]+$ ]] || ! awk -v value="$gpu_fraction" 'BEGIN { exit !(value >= 0.25 && value <= 0.75) }'; then
    echo "BONSAI_GPU_MEMORY_UTILIZATION must be in [0.25, 0.75]" >&2
    exit 2
fi
if ! [[ "$host_limit" =~ ^[0-9]+[gG]$ ]] || (( ${host_limit%[gG]} > 16 )); then
    echo "BONSAI_HOST_MEMORY_LIMIT must be an integer GiB value no greater than 16g" >&2
    exit 2
fi
if ! [[ "$host_reserve_gib" =~ ^[0-9]+$ ]] || (( host_reserve_gib < 8 )); then
    echo "BONSAI_HOST_MEMORY_RESERVE_GIB must be an integer of at least 8" >&2
    exit 2
fi
available_gib=$(awk '/MemAvailable:/ { print int($2 / 1024 / 1024) }' /proc/meminfo)
required_gib=$((${host_limit%[gG]} + host_reserve_gib))
if (( available_gib < required_gib )); then
    echo "refusing to launch: ${available_gib} GiB available; need ${required_gib} GiB" >&2
    exit 2
fi
if docker ps -a --format '{{.Names}}' | grep -Fxq "$name"; then
    echo "refusing to reuse existing container $name; remove it explicitly" >&2
    exit 2
fi

exec docker run --rm --name "$name" \
    --memory="$host_limit" --memory-swap="$host_limit" --pids-limit=512 \
    --device=/dev/dri -v /dev/dri:/dev/dri:ro -p "127.0.0.1:$port:8000" \
    -v "$repo_dir:/source:ro" \
    -v "$PRISM_LLAMA_CPP:/prism:ro" \
    -v "$BONSAI_GGUF_PATH:/model/Ternary-Bonsai-2-27B-PQ2_0.gguf:ro" \
    -v "$BONSAI_MODEL_CONFIG_DIR:/model-config:ro" \
    -w /tmp \
    -e PYTHONPATH=/tmp/bonsai:/prism/gguf-py \
    -e BONSAI_GGUF_PATH=/model/Ternary-Bonsai-2-27B-PQ2_0.gguf \
    -e BONSAI_NATIVE_PQ2=1 \
    -e BONSAI_PQ2_DECODE_VEC4="${BONSAI_PQ2_DECODE_VEC4:-1}" \
    -e BONSAI_NATIVE_FWHT="${BONSAI_NATIVE_FWHT:-1}" \
    -e BONSAI_NATIVE_GDN="${BONSAI_NATIVE_GDN:-1}" \
    -e BONSAI_NATIVE_GDN_LOCAL="${BONSAI_NATIVE_GDN_LOCAL:-1}" \
    -e BONSAI_USE_TILED_CYCLIC_GDN_PREFILL="${BONSAI_USE_TILED_CYCLIC_GDN_PREFILL:-1}" \
    --entrypoint /bin/bash "$image" -lc \
    'set -e; source /opt/intel/oneapi/setvars.sh >/dev/null; export CC=icx CXX=icpx; cp -a /source /tmp/bonsai; cd /tmp/bonsai; python scripts/build_native_pq2_xpu.py; exec vllm serve "$@"' \
    launcher /model-config --tokenizer /model-config \
    --load-format bonsai_gguf --quantization bonsai --device 0 \
    --dtype bfloat16 --max-model-len "$max_model_len" \
    --max-num-seqs 1 --max-num-batched-tokens "$max_batched_tokens" \
    --kv-cache-memory-bytes 4G \
    --gpu-memory-utilization "$gpu_fraction" --enforce-eager
