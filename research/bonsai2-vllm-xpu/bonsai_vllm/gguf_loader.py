"""Strict, TP=1 Bonsai-2 Qwen3.5 GGUF loader for the reference fallback.

PQ2 payload bytes are copied directly into vLLM-owned uint8 parameters;
decoding is deferred until a linear operation executes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path

import torch

from .gguf import BonsaiGGUFInfo, read_bonsai_gguf
from .reference import PQ2_BYTES


@dataclass(frozen=True)
class _Target:
    parameter: str
    row_offset: int = 0
    special: str | None = None


def _target_for(name: str) -> _Target:
    """Map one published Prism GGUF name to pinned-vLLM Qwen3.5."""
    if name == "token_embd.weight":
        return _Target("model.embed_tokens.packed_weight", special="embedding")
    if name == "output.weight":
        return _Target("lm_head.packed_weight", special="head")
    if name == "output_norm.weight":
        return _Target("model.norm.weight")
    parts = name.split(".")
    if len(parts) not in (3, 4) or parts[0] != "blk":
        raise ValueError(f"unrecognized GGUF tensor name: {name}")
    layer, kind = int(parts[1]), parts[2]
    suffix = parts[3] if len(parts) == 4 else None
    base = f"model.layers.{layer}"
    table = {
        ("attn_norm", "weight"): _Target(f"{base}.input_layernorm.weight"),
        ("attn_post_norm", "weight"): _Target(f"{base}.post_attention_layernorm.weight"),
        ("post_attention_norm", "weight"): _Target(f"{base}.post_attention_layernorm.weight"),
        ("ffn_down", "weight"): _Target(f"{base}.mlp.down_proj.packed_weight"),
        ("ffn_gate", "weight"): _Target(f"{base}.mlp.gate_up_proj.packed_weight", 0),
        ("ffn_up", "weight"): _Target(f"{base}.mlp.gate_up_proj.packed_weight", 17408),
        ("attn_qkv", "weight"): _Target(f"{base}.linear_attn.in_proj_qkvz.packed_weight", 0),
        ("attn_gate", "weight"): _Target(f"{base}.linear_attn.in_proj_qkvz.packed_weight", 10240),
        ("ssm_out", "weight"): _Target(f"{base}.linear_attn.out_proj.packed_weight", special="gdn_out"),
        ("attn_q", "weight"): _Target(f"{base}.self_attn.qkv_proj.packed_weight", 0),
        ("attn_k", "weight"): _Target(f"{base}.self_attn.qkv_proj.packed_weight", 12288),
        ("attn_v", "weight"): _Target(f"{base}.self_attn.qkv_proj.packed_weight", 13312),
        ("attn_output", "weight"): _Target(f"{base}.self_attn.o_proj.packed_weight"),
        ("attn_q_norm", "weight"): _Target(f"{base}.self_attn.q_norm.weight"),
        ("attn_k_norm", "weight"): _Target(f"{base}.self_attn.k_norm.weight"),
        ("ssm_conv1d", "weight"): _Target(f"{base}.linear_attn.conv1d.weight", special="conv"),
        ("ssm_dt", "bias"): _Target(f"{base}.linear_attn.dt_bias"),
        ("ssm_a", None): _Target(f"{base}.linear_attn.A_log"),
        ("ssm_beta", "weight"): _Target(f"{base}.linear_attn.in_proj_ba.weight", 0),
        ("ssm_alpha", "weight"): _Target(f"{base}.linear_attn.in_proj_ba.weight", 48),
        ("ssm_norm", "weight"): _Target(f"{base}.linear_attn.norm.weight"),
    }
    try:
        return table[(kind, suffix)]
    except KeyError as exc:
        raise ValueError(f"unmapped Qwen3.5 GGUF tensor: {name}") from exc


def _set_hadamard(module: torch.nn.Module, info: BonsaiGGUFInfo, source_name: str) -> None:
    if source_name not in info.folded_weight_names:
        return
    width = module.packed_weight.shape[1] // PQ2_BYTES * 128
    if width not in info.signs_by_width:
        raise ValueError(f"no Prism sign vector for folded width {width}")
    module.bonsai_hadamard = True
    module.bonsai_hadamard_block_size = info.hadamard_block_size
    module.bonsai_signs = torch.tensor(info.signs_by_width[width], dtype=torch.float32,
                                       device=module.packed_weight.device)


def _replace_unquantized_token_embedding(model: torch.nn.Module) -> None:
    """Qwen3.5 omits quant_config when constructing embed_tokens upstream."""
    embedding = model.model.embed_tokens
    if hasattr(embedding, "packed_weight"):
        return
    from .vllm_plugin import BonsaiEmbeddingMethod
    if "weight" not in embedding._parameters:
        raise ValueError("expected Qwen3.5 token embedding weight is absent")
    del embedding._parameters["weight"]
    embedding.quant_method = BonsaiEmbeddingMethod()
    embedding.quant_method.create_weights(
        embedding, embedding.embedding_dim, [embedding.num_embeddings_per_partition],
        embedding.embedding_dim, embedding.num_embeddings_padded,
        params_dtype=embedding.params_dtype, weight_loader=embedding.weight_loader,
    )


def _tensor_data_as_torch(tensor) -> torch.Tensor:
    """GGUFReader exposes F16 payloads as raw bytes; retain PQ2 as bytes."""
    source = torch.from_numpy(tensor.data)
    if tensor.tensor_type == 30:  # GGML_TYPE_F16
        if source.dtype != torch.uint8 or source.shape[-1] % 2:
            raise ValueError(f"invalid F16 GGUF payload for {tensor.name}")
        source = source.contiguous().view(torch.float16)
    return source


def _uses_one_plus_norm(parameter: str) -> bool:
    """Whether pinned Qwen3.5 represents this GGUF gamma as ``1 + weight``."""
    return parameter == "model.norm.weight" or parameter.endswith((
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        ".self_attn.q_norm.weight",
        ".self_attn.k_norm.weight",
    ))


def _install_trace_hooks(model: torch.nn.Module) -> None:
    """Write small layer-0 summaries when explicitly debugging parity.

    This intentionally avoids retaining activations or altering forward values.
    It is never enabled by the normal launcher.
    """
    trace_path = os.environ.get("BONSAI_TRACE_PATH")
    if not trace_path:
        return
    modules = dict(model.named_modules())

    tensor_path = os.environ.get("BONSAI_TRACE_TENSORS_PATH")

    def record(label: str):
        def hook(_module, _inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            if not isinstance(value, torch.Tensor):
                return
            summary = value.float()
            with open(trace_path, "a", encoding="utf-8") as trace:
                trace.write(
                    f"{label} shape={tuple(value.shape)} dtype={value.dtype} "
                    f"sum={summary.sum().item():.6f} "
                    f"first={summary.reshape(-1)[0].item():.6f} "
                    f"last={summary.reshape(-1)[-1].item():.6f}\n"
                )
        return hook

    for name, label in (
        ("model.embed_tokens", "embedding"),
        ("model.layers.0.input_layernorm", "layer0.attn_norm"),
        ("model.layers.0.linear_attn.in_proj_qkvz", "layer0.qkvz"),
        ("model.layers.0.linear_attn.norm", "layer0.gdn_norm"),
        ("model.layers.0.linear_attn", "layer0.gdn_out"),
    ):
        if name not in modules:
            raise ValueError(f"Bonsai trace target is absent: {name}")
        modules[name].register_forward_hook(record(label))

    if tensor_path:
        # A bounded diagnostic capture for one short prompt.  It is opt-in and
        # intentionally captures only layer-0's small projected activations,
        # never a model weight or an entire hidden-state stream.
        captures: dict[str, torch.Tensor] = {}
        # This small normal (96 x 5120) parameter is captured solely for the
        # fused-BA loader audit.  It is opt-in with the tensor trace and is
        # never retained by the normal server path.
        ba_module = modules["model.layers.0.linear_attn.in_proj_ba"]
        captures["ba_weight"] = ba_module.weight.detach().float().cpu()
        torch.save(captures, tensor_path)

        def capture(label: str):
            def hook(_module, _inputs, output):
                value = output[0] if isinstance(output, tuple) else output
                # Model profiling invokes synthetic 256-token calls before
                # serving.  Capture only a deliberately short real request.
                if (isinstance(value, torch.Tensor) and value.shape[0] <= 16
                        and label not in captures):
                    captures[label] = value.detach().float().cpu()
                    torch.save(captures, tensor_path)
            return hook

        def capture_input(label: str):
            def hook(_module, inputs):
                value = inputs[0] if inputs else None
                if (isinstance(value, torch.Tensor) and value.shape[0] <= 16
                        and label not in captures):
                    captures[label] = value.detach().float().cpu()
                    torch.save(captures, tensor_path)
            return hook

        for name, label in (
            ("model.layers.0.linear_attn.in_proj_qkvz", "qkvz"),
            ("model.layers.0.linear_attn.in_proj_ba", "ba"),
        ):
            modules[name].register_forward_hook(capture(label))
        modules["model.layers.0.linear_attn.in_proj_ba"].register_forward_pre_hook(
            capture_input("ba_input"))


@torch.no_grad()
def load_bonsai_gguf_weights(model: torch.nn.Module, model_path: str) -> None:
    """Load every tensor from one validated PQ2 Qwen3.5 GGUF exactly once."""
    info = read_bonsai_gguf(model_path)
    if info.file_type != 141:
        raise ValueError("Phase-2 reference loader currently supports PQ2_0 only")
    if any(getattr(module, "tp_size", 1) != 1 for module in model.modules()):
        raise NotImplementedError("Bonsai reference loader supports tensor_parallel_size=1 only")
    _replace_unquantized_token_embedding(model)
    from gguf import GGUFReader
    reader = GGUFReader(str(Path(model_path).resolve()), "r")
    params, modules = dict(model.named_parameters()), dict(model.named_modules())
    seen, filled = set(), Counter()
    for tensor in reader.tensors:
        if tensor.name in seen:
            raise ValueError(f"duplicate GGUF tensor: {tensor.name}")
        seen.add(tensor.name)
        target = _target_for(tensor.name)
        if target.parameter not in params:
            raise ValueError(f"vLLM parameter absent for {tensor.name}: {target.parameter}")
        source, destination = _tensor_data_as_torch(tensor), params[target.parameter]
        if tensor.tensor_type == 142:
            if not target.parameter.endswith("packed_weight") or source.dtype != torch.uint8 or source.ndim != 2:
                raise ValueError(f"invalid PQ2 mapping for {tensor.name}")
            stop = target.row_offset + source.shape[0]
            if stop > destination.shape[0] or destination.shape[1] != source.shape[1]:
                raise ValueError(f"packed placement mismatch for {tensor.name}")
            destination[target.row_offset:stop].copy_(source.to(destination.device))
            filled[target.parameter] += source.shape[0]
            module = modules[target.parameter.rsplit(".packed_weight", 1)[0]]
            _set_hadamard(module, info, tensor.name)
            if target.special == "gdn_out":
                module.bonsai_gdn_v_grouped = True
            if target.special == "embedding":
                module.bonsai_inverse_embedding = True
                module.bonsai_hadamard_block_size = info.hadamard_block_size
                module.bonsai_signs = torch.tensor(info.signs_by_width[5120], dtype=torch.float32,
                                                   device=destination.device)
            continue
        if target.parameter.endswith("packed_weight"):
            raise ValueError(f"non-PQ2 source mapped to packed parameter: {tensor.name}")
        # vLLM's Qwen3.5 standard norms are GemmaRMSNorm instances, whose
        # runtime gamma is (1 + stored_weight). Prism GGUF stores gamma itself.
        # GDN's RMSNormGated is not a Gemma norm and deliberately remains raw.
        if _uses_one_plus_norm(target.parameter):
            source = source - 1
        if target.special == "conv":
            source = source.unsqueeze(1)
        # BA's beta source begins at offset zero but is still only the first
        # half of vLLM's fused [beta, alpha] parameter.
        is_fused_normal = target.parameter.endswith(".in_proj_ba.weight")
        if is_fused_normal:
            # This is a MergedColumnParallelLinear.  Use its native shard
            # loader rather than treating the concatenated parameter as a
            # plain tensor: it owns the logical [beta, alpha] layout and is
            # the same contract used by ordinary Qwen3.5 checkpoints.
            module = modules[target.parameter.rsplit(".weight", 1)[0]]
            shard_id = 0 if target.row_offset == 0 else 1
            module.weight_loader(
                destination,
                source.to(destination.device, destination.dtype),
                shard_id,
            )
            filled[target.parameter] += source.shape[0]
            continue
        if target.row_offset:
            stop = target.row_offset + source.shape[0]
            if source.ndim != 2 or stop > destination.shape[0] or destination.shape[1] != source.shape[1]:
                raise ValueError(f"fused normal placement mismatch for {tensor.name}")
            destination[target.row_offset:stop].copy_(source.to(destination.device, destination.dtype))
            filled[target.parameter] += source.shape[0]
        else:
            if tuple(destination.shape) != tuple(source.shape):
                raise ValueError(f"shape mismatch for {tensor.name}: GGUF {tuple(source.shape)} != vLLM {tuple(destination.shape)}")
            destination.copy_(source.to(destination.device, destination.dtype))
            filled[target.parameter] += destination.shape[0] if destination.ndim else 1
    if len(seen) != len(reader.tensors):
        raise AssertionError("GGUF tensor accounting failure")
    packed = {name for name in params if name.endswith("packed_weight")}
    missing = [name for name in packed if filled[name] != params[name].shape[0]]
    if missing:
        raise ValueError(f"packed vLLM parameters not completely filled: {missing}")
    model.bonsai_gguf_load_report = {
        "tensor_count": len(seen), "packed_parameter_count": len(packed),
        "packed_bytes": sum(params[name].numel() for name in packed),
    }
    # The stock XPU GDN op implements Qwen3-Next's grouped recurrence
    # assumptions.  Bonsai 2 is Qwen3.5; tag only these loaded modules for
    # the adapter's deliberately slow PyTorch/XPU recurrence.
    for layer in model.model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.bonsai_reference_gdn = True
    if (os.environ.get("BONSAI_USE_TILED_CYCLIC_GDN") == "1"
            or os.environ.get("BONSAI_USE_TILED_CYCLIC_GDN_PREFILL") == "1"):
        _configure_tiled_cyclic_gdn(model)
    _install_trace_hooks(model)


def _configure_tiled_cyclic_gdn(model: torch.nn.Module) -> None:
    """Adapt Qwen3.5 cyclic GQA to the stock Xe2 grouped GDN core.

    PQ2 records stay in place: the two input projections carry tiny output-row
    maps consumed directly by the packed kernel. Only the small FP parameters
    that name a value head are permuted once at load.
    """
    for layer in model.model.layers:
        if not hasattr(layer, "linear_attn"):
            continue
        gdn = layer.linear_attn
        nk, nv, hd = gdn.num_k_heads, gdn.num_v_heads, gdn.head_k_dim
        perm = torch.tensor([h + j * nk for h in range(nk) for j in range(nv // nk)],
                            device=gdn.A_log.device, dtype=torch.long)
        qkv_map = torch.arange(gdn.in_proj_qkvz.packed_weight.shape[0],
                               device=perm.device, dtype=torch.long)
        qdim, vdim = nk * hd, nv * hd
        for base in (2 * qdim, 2 * qdim + vdim):
            rows = (base + perm[:, None] * hd + torch.arange(hd, device=perm.device)).reshape(-1)
            qkv_map[base:base + vdim] = rows
        gdn.in_proj_qkvz.bonsai_output_row_map = qkv_map
        # beta/alpha are normal FP parameters, not PQ2 records.  Their
        # MergedColumnParallelLinear uses vLLM's unquantized method, so an
        # output-row map would be ignored; forward_tiled_cyclic_xpu_gdn applies
        # this tiny 96-element permutation after that projection instead.
        qk_channels = 2 * qdim
        with torch.no_grad():
            # Keep only the small FP tensors needed to switch back to the
            # correctness decoder after a tiled prefill.  PQ2 bytes are never
            # copied or reordered.
            gdn._bonsai_tiled_gdn_original = {
                "conv_weight": gdn.conv1d.weight.detach().clone(),
                "conv_bias": (gdn.conv1d.bias.detach().clone()
                              if gdn.conv1d.bias is not None else None),
                "A_log": gdn.A_log.detach().clone(),
                "dt_bias": gdn.dt_bias.detach().clone(),
            }
            vrows = gdn.conv1d.weight[qk_channels:].view(nv, hd, -1)
            gdn.conv1d.weight[qk_channels:].copy_(vrows.index_select(0, perm).reshape_as(
                gdn.conv1d.weight[qk_channels:]))
            gdn.A_log.copy_(gdn.A_log.index_select(0, perm))
            gdn.dt_bias.copy_(gdn.dt_bias.index_select(0, perm))
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(nv, device=perm.device)
        gdn.register_buffer("bonsai_cyclic_inverse", inverse, persistent=False)
        # Save the maps separately: setting the live buffers to None makes
        # subsequent scalar-reference decode read the original cyclic rows.
        gdn._bonsai_tiled_qkv_row_map = qkv_map
        gdn.bonsai_tiled_cyclic_gdn = True
