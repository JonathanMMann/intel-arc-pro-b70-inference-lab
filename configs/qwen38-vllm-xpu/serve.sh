#!/usr/bin/env bash
# Pinned Qwen3.8-27B vLLM XPU launcher for Intel Arc Pro B70.
set -euo pipefail

mode=${1:-}
if [[ "$mode" != "benchmark" && "$mode" != "daily-driver" ]]; then
    echo "usage: $0 {benchmark|daily-driver}" >&2
    exit 2
fi

config_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
patch_dir="$config_dir/patches"
: "${MODEL_DIR:?Set MODEL_DIR to Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16 revision 9d189a60e4c0ad7f9f47cd94bfa393ca10b3924e}"
if [[ ! -d "$MODEL_DIR" ]]; then
    echo "MODEL_DIR does not exist: $MODEL_DIR" >&2
    exit 2
fi

image=${B70_XPU_IMAGE:-vllm/vllm-openai-xpu@sha256:f01e24f6c7ff01f1e0662234255a1372297d1dbd89d003cf13c8fad3eab1ba4f}
container_name=${B70_CONTAINER_NAME:-qwen38-b70}
model_revision=${MODEL_REVISION:-9d189a60e4c0ad7f9f47cd94bfa393ca10b3924e}
expected_revision=9d189a60e4c0ad7f9f47cd94bfa393ca10b3924e
if [[ "$model_revision" != "$expected_revision" ]]; then
    echo "MODEL_REVISION must remain pinned to $expected_revision" >&2
    exit 2
fi

declare -A patch_hashes=(
    [patch_mtp_bf16_draft_safe.py]=90e03470a9b8766df5325fb36ed18953534247227b46b5f421339b1cac783197
    [patch_mtp_boundary_safe.py]=4ade587c4bfee69dbf213181707f0da26045a025c571bf4adc4102689609325d
    [patch_gdn_mixed_split_v5.py]=8e4a3cbe5f424f308af74ff215d0fcb8d31f63ac3f07cf359ed2269956c3fc80
)
for patch_name in "${!patch_hashes[@]}"; do
    actual=$(sha256sum "$patch_dir/$patch_name" | awk '{print $1}')
    if [[ "$actual" != "${patch_hashes[$patch_name]}" ]]; then
        echo "patch hash mismatch: $patch_name" >&2
        exit 2
    fi
done

if docker ps -a --format '{{.Names}}' | grep -Fxq "$container_name"; then
    echo "refusing to replace existing container $container_name; choose B70_CONTAINER_NAME or remove it explicitly" >&2
    exit 2
fi

port=${B70_PORT:-8000}
max_num_seqs=1
serve_args=(
    --quantization gptq
    --dtype float16
    --max-model-len 131072
    --gpu-memory-utilization 0.88
    --kv-cache-dtype fp8
    --host 0.0.0.0
    --port 8000
    --max-num-batched-tokens 8192
    --scheduling-policy fcfs
    --served-model-name qwen38
    --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
)
bootstrap='set -e; python /patches/patch_mtp_bf16_draft_safe.py; if python /patches/patch_mtp_boundary_safe.py --check >/dev/null 2>&1; then python /patches/patch_mtp_boundary_safe.py; else echo "[B70] optional boundary patch not compatible; skipped"; fi'

if [[ "$mode" == "benchmark" ]]; then
    serve_args+=(--max-num-seqs 1 --no-enable-prefix-caching)
else
    max_num_seqs=5
    serve_args+=(
        --max-num-seqs 5
        --enable-prefix-caching
        --limit-mm-per-prompt '{"image":10}'
        --enable-auto-tool-choice
        --tool-call-parser qwen3_xml
        --reasoning-parser qwen3
    )
    bootstrap+='; python /patches/patch_gdn_mixed_split_v5.py'
fi
bootstrap+='; exec vllm serve /model "$@"'

render_gid=$(stat -c '%g' /dev/dri/render* 2>/dev/null | sort -u | head -1 || true)
group_args=()
if [[ -n "$render_gid" ]]; then
    group_args+=(--group-add "$render_gid")
fi

echo "Starting $mode: image=$image model_revision=$model_revision max_num_seqs=$max_num_seqs port=$port"
exec docker run --rm --name "$container_name" \
    --device=/dev/dri -v /dev/dri:/dev/dri:ro "${group_args[@]}" \
    --shm-size=32g -p "127.0.0.1:$port:8000" \
    -v "$MODEL_DIR:/model:ro" -v "$patch_dir:/patches:ro" \
    -e VLLM_TARGET_DEVICE=xpu \
    -e ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE \
    -e ZE_AFFINITY_MASK=0 \
    -e B70_MTP_BF16_DRAFT=1 \
    -e VLLM_XPU_ENABLE_XPU_GRAPH=1 \
    -e PYTORCH_ALLOC_CONF=expandable_segments:True \
    --entrypoint /bin/bash "$image" \
    -lc "$bootstrap" launcher "${serve_args[@]}"
