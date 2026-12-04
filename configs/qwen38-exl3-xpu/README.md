# Current Qwen3.8-27B EXL3-XPU setup

This is the owner's current daily-driver configuration, collected from the **stopped** saved container on December 4, 2026. The container was not started for this inspection. [profile.json](profile.json) records the resolved settings and their evidence; [benchmark evidence](../../artifacts/b70-benchmarks/qwen38-exl3-current-20261204/README.md) separates historical runs from current configuration inspection.

The stack uses the EXL3-XPU vLLM plugin in the pinned image below. It does not use the historical GPTQ MTP4 launchers or their mixed-split patches.

| Item | Saved configuration |
|---|---|
| Model | `turboderp/Qwen3.8-27B-exl3`, revision `113cf7ab958054860e43fb7f3063b1af19171095` |
| Quantization | EXL3 1.4.2 `mul1`; main linears and MTP 4 bpw, output head 6 bpw; selected components BF16 |
| Image | `ghcr.io/0xsero/exl3xpu@sha256:21412bdd7535e9c653eeb3d099dce3bc79a83d440def2cd9556111c79c870fa8` |
| Runtime | vLLM `0.26.1.dev0+g568afb3a1.d20260907.xpu`, Torch `2.12.0+xpu`, from retained control metadata for this image |
| Context / KV | 262,144 configured tokens; FP8 KV; aligned GDN state cache |
| Speculation / execution | `qwen3_5_mtp`, three draft tokens; XPU decode graphs |
| Scheduler | 16 sequence slots; 4,096 batched tokens |
| GPU reservation | **0.93**, explicitly overriding the recipe's **0.965** |
| Prefix caching | Enabled in both the recipe and saved command |
| Prefill | `EXL3_INT8_PREFILL=1`, `EXL3_ONEDNN_ATTN=1` |
| Tools / reasoning | Automatic tools, `qwen3_coder` tool parser, `qwen3` reasoning parser |
| Multimodal limits | 32 images / 4 videos per prompt; processor size limits retained in JSON |
| API | `qwen3.8-27b-exl3`, direct backend port 8080 |
| Docker | GPU 0, 32 GiB shared-memory limit, read-only checkpoint mount |

`EXL3_DRAFT_VOCAB={model_dir}/draft_vocab.json` resolves to the recipe directory inside the image, independently of the checkpoint mount. The file contains 65,536 draft tokens; retained December 4 startup logs confirm **512 of 1,940 padded vocabulary blocks (26.4%)** loaded for the MTP draft head. Target verification still uses the full vocabulary. `EXL3_KV_BLOCK_EXACT=1` is also configured. These are plugin-specific controls; their names should not be copied into an unrelated Qwen4 runtime.

Sixteen slots do not guarantee that sixteen maximum-context requests fit simultaneously: retained EXL3 startup logs reported 284,111 KV-cache tokens and approximately 1.08 full-length requests. A configured 262,144-token limit is distinct from the historical sweep's largest actual prompt of 234,031 tokens. The recipe also enables `trust_remote_code`; the revision is pinned above.

The owner's gateway maps the `qwen38` alias to this EXL3 backend on 8080. It does not yet have a Qwen4 route; Qwen4 is currently available directly on port 8000. Configuration collection did not change gateway routes.

For a future reproduction on a free B70, download the pinned model revision and point `MODEL_DIR` to that checkout. This command reconstructs the saved launcher arguments with portable paths and a loopback binding; it is documentation, not a claim of a fresh clean-machine rerun:

```bash
export MODEL_DIR=/path/to/Qwen3.8-27B-exl3
docker run -d --name qwen38-exl3-xpu \
  --device=/dev/dri --shm-size=32g \
  -p 127.0.0.1:8080:8080 \
  -v "$MODEL_DIR:/models:ro" \
  --workdir /opt/exl3xpu --entrypoint python3 \
  ghcr.io/0xsero/exl3xpu@sha256:21412bdd7535e9c653eeb3d099dce3bc79a83d440def2cd9556111c79c870fa8 \
  scripts/serve.py models/qwen3.8-27b-exl3-4.00bpw \
  --gpu 0 --port 8080 --model-path /models \
  --set vllm.gpu_memory_utilization=0.93 \
  -- --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

The image's model recipe supplies the context, KV, MTP, graph, scheduler and environment settings. The saved container command overrides the GPU reservation. Historical October benchmark profiles instead recorded 0.94; those runs remain labeled with their original settings. Private host paths and network addresses are omitted.

See the [EXL3-to-Qwen4 comparison](../../docs/exl3-to-qwen4.md) before carrying settings across runtimes.
