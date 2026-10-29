"""Out-of-tree vLLM registration points for the Bonsai GGUF adapter.

This file intentionally uses vLLM's public registration APIs. Import it via
``sitecustomize.py``; no installed or upstream vLLM source is edited.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from torch import nn

from .gguf import read_bonsai_gguf
from .reference import PQ2_BYTES, dequantize_pq2_0, fwht, gdn_grouped_fwht
from .native import load_pq2_operator
from .profiling import measure

from vllm.config import ModelConfig
from vllm.config.load import LoadConfig
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.layers.quantization import (
    QuantizationConfig,
    register_quantization_config,
)
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader

# Dynamo's whole-model capture cannot trace pathlib/os.stat.  Resolve the
# optional library before any model forward instead of probing it per linear.
NATIVE_PQ2_AVAILABLE = load_pq2_operator()


def _install_bonsai_gdn_fallback() -> None:
    """Patch only loader-tagged modules; installed vLLM files stay unchanged."""
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    from .gdn_reference import (_enable_tiled_loader_gdn, forward_cyclic_xpu_gdn,
                                forward_reference_gdn, forward_tiled_cyclic_xpu_gdn)
    original = QwenGatedDeltaNetAttention.forward_xpu
    if getattr(QwenGatedDeltaNetAttention, "_bonsai_reference_installed", False):
        return
    def dispatch(self, hidden_states):
        if (getattr(self, "bonsai_tiled_cyclic_gdn", False)
                and os.environ.get("BONSAI_USE_TILED_CYCLIC_GDN_PREFILL") == "1"):
            from vllm.forward_context import get_forward_context
            attn_metadata = get_forward_context().attn_metadata
            if attn_metadata is None:
                return forward_reference_gdn(self, hidden_states)
            metadata = attn_metadata[self.prefix]
            # This is deliberately a one-way handoff: Xe2's tiled prefill is
            # used only where it is valid, then its grouped cache is converted
            # once to the canonical cyclic layout consumed by the oracle.
            if metadata.num_prefills > 0 and metadata.num_decodes == 0:
                _enable_tiled_loader_gdn(self)
                return forward_tiled_cyclic_xpu_gdn(self, hidden_states,
                                                    handoff_reference=True)
            return forward_reference_gdn(self, hidden_states)
        if (getattr(self, "bonsai_tiled_cyclic_gdn", False)
                and os.environ.get("BONSAI_USE_TILED_CYCLIC_GDN") == "1"):
            return forward_tiled_cyclic_xpu_gdn(self, hidden_states)
        if (getattr(self, "bonsai_reference_gdn", False)
                and os.environ.get("BONSAI_USE_CYCLIC_GDN_PREFILL") == "1"):
            from vllm.forward_context import get_forward_context
            attn_metadata = get_forward_context().attn_metadata
            # vLLM's memory-profile warmup deliberately has no attention
            # metadata.  The reference path has the required zero-output
            # behavior for that probe.
            if attn_metadata is None:
                return forward_reference_gdn(self, hidden_states)
            metadata = attn_metadata[self.prefix]
            # The native adapter is presently validated for a pure prefill.
            # Mixed batches retain the reference recurrence to avoid mixing
            # grouped and cyclic cache layouts.
            if metadata.num_prefills > 0 and metadata.num_decodes == 0:
                return forward_cyclic_xpu_gdn(self, hidden_states)
            return forward_reference_gdn(self, hidden_states)
        if (getattr(self, "bonsai_reference_gdn", False)
                and os.environ.get("BONSAI_USE_CYCLIC_GDN") == "1"):
            return forward_cyclic_xpu_gdn(self, hidden_states)
        if (getattr(self, "bonsai_reference_gdn", False)
                and os.environ.get("BONSAI_USE_UPSTREAM_GDN") != "1"):
            return forward_reference_gdn(self, hidden_states)
        return original(self, hidden_states)
    QwenGatedDeltaNetAttention.forward_xpu = dispatch
    QwenGatedDeltaNetAttention._bonsai_reference_installed = True


_install_bonsai_gdn_fallback()


class BonsaiLinearMethod(LinearMethodBase):
    """Packed PQ2_0 linear fallback. Decode is temporary and correctness-first."""

    def create_weights(self, layer: nn.Module, input_size_per_partition: int,
                       output_partition_sizes: list[int], input_size: int,
                       output_size: int, params_dtype: torch.dtype, **_: Any) -> None:
        if input_size_per_partition % 128:
            raise ValueError("Bonsai PQ2_0 input width must be divisible by 128")
        rows = sum(output_partition_sizes)
        payload = input_size_per_partition // 128 * PQ2_BYTES
        device = torch.device("xpu") if torch.xpu.is_available() else None
        layer.register_parameter("packed_weight", nn.Parameter(
            torch.empty((rows, payload), dtype=torch.uint8, device=device),
            requires_grad=False))
        # The GGUF loader fills these fields after it has matched metadata.
        layer.bonsai_hadamard = False
        layer.bonsai_hadamard_block_size = 0
        layer.bonsai_signs = None
        layer.bonsai_gdn_v_grouped = False
        layer.register_buffer("bonsai_output_row_map", None, persistent=False)

    def apply(self, layer: nn.Module, x: torch.Tensor,
              bias: torch.Tensor | None = None) -> torch.Tensor:
        output_dtype = x.dtype
        if getattr(layer, "bonsai_hadamard", False):
            finish = measure(f"linear.fwht.K{x.shape[-1]}")
            transform = gdn_grouped_fwht if getattr(layer, "bonsai_gdn_v_grouped", False) else fwht
            signs = getattr(layer, "bonsai_signs", None)
            if (os.environ.get("BONSAI_NATIVE_FWHT") == "1"
                    and not getattr(layer, "bonsai_gdn_v_grouped", False)
                    and x.ndim == 2 and x.shape[-1] == 5120
                    and layer.bonsai_hadamard_block_size == 1024
                    and signs is not None and NATIVE_PQ2_AVAILABLE):
                x = torch.ops.bonsai_xpu.fwht_5120(x.float().contiguous(),
                                                   signs.float().contiguous())
            elif (os.environ.get("BONSAI_NATIVE_FWHT") == "1"
                    and not getattr(layer, "bonsai_gdn_v_grouped", False)
                    and x.ndim == 2 and x.shape[-1] == 17408
                    and layer.bonsai_hadamard_block_size == 1024
                    and signs is not None and NATIVE_PQ2_AVAILABLE):
                x = torch.ops.bonsai_xpu.fwht_17408(x.float().contiguous(),
                                                    signs.float().contiguous())
            elif (os.environ.get("BONSAI_NATIVE_FWHT") == "1"
                    and getattr(layer, "bonsai_gdn_v_grouped", False)
                    and x.ndim == 2 and x.shape[-1] == 6144
                    and layer.bonsai_hadamard_block_size == 1024
                    and signs is not None and NATIVE_PQ2_AVAILABLE):
                # Same grouped [rep, key_head, head_dim] ordering as
                # gdn_grouped_fwht, followed by the native block transform.
                x = x.reshape(x.shape[0], 3, 16, 128).transpose(1, 2).reshape_as(x)
                x = torch.ops.bonsai_xpu.fwht_6144(x.float().contiguous(),
                                                   signs.float().contiguous())
            else:
                x = transform(x.float(), layer.bonsai_hadamard_block_size, signs)
            finish()
        if os.environ.get("BONSAI_NATIVE_PQ2") == "1" and NATIVE_PQ2_AVAILABLE:
            # Do not stringify symbolic batch dimensions here: vLLM's XPU
            # graph compiler marks them dynamic and a profiling label must
            # not specialize them during guard generation.
            profile_label = "linear.native_pq2"
            # Eager-only diagnostic: resolve shapes only when explicitly
            # requested.  This gives a profiler trace enough information to
            # select a real full-model bottleneck without perturbing the
            # normal or compiled paths.
            if os.environ.get("BONSAI_PROFILE_LINEAR_SHAPES") == "1":
                profile_label = (f"{profile_label}.M{int(x.shape[0])}"
                                 f".N{int(layer.packed_weight.shape[0])}"
                                 f".K{int(x.shape[-1])}")
            finish = measure(profile_label)
            row_map = getattr(layer, "bonsai_output_row_map", None)
            if row_map is None:
                output = torch.ops.bonsai_xpu.pq2_linear(
                    x.contiguous(), layer.packed_weight.contiguous())
            else:
                output = torch.ops.bonsai_xpu.pq2_linear_rows(
                    x.contiguous(), layer.packed_weight.contiguous(),
                    row_map.contiguous())
            finish()
            if bias is not None:
                output = output + bias
            return output.to(output_dtype)
        weight = dequantize_pq2_0(layer.packed_weight, x.shape[-1])
        return torch.nn.functional.linear(x, weight, bias).to(output_dtype)


class BonsaiEmbeddingMethod(BonsaiLinearMethod):
    """Packed PQ2 table lookup plus the inverse post-lookup rotation."""

    def embedding(self, layer: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
        rows = layer.packed_weight[input_ids]
        values = dequantize_pq2_0(rows.reshape(-1, rows.shape[-1]), layer.embedding_dim)
        values = values.reshape(*input_ids.shape, layer.embedding_dim)
        if getattr(layer, "bonsai_inverse_embedding", False):
            # Prism's lookup-side inverse is H(z) followed by the signs;
            # folded linear activations use the opposite signs-then-H order.
            values = fwht(values, layer.bonsai_hadamard_block_size)
            signs = getattr(layer, "bonsai_signs", None)
            if signs is not None:
                values = values * signs.to(values.device, values.dtype)
        return values.to(layer.params_dtype)


@register_quantization_config("bonsai")
class BonsaiConfig(QuantizationConfig):
    """Minimal config selecting packed PQ2_0 fallback for vLLM LinearBase."""

    def __init__(self) -> None:
        super().__init__()
        # This is deliberately supplied by the isolated launcher, before vLLM
        # constructs modules. Returning a Bonsai method for every linear would
        # incorrectly turn normal F32/F16 GDN tensors into PQ2 buffers.
        gguf_path = os.environ.get("BONSAI_GGUF_PATH")
        self.packed_prefixes: set[str] = set()
        if gguf_path:
            self.packed_prefixes = _packed_module_prefixes(read_bonsai_gguf(gguf_path))

    def get_name(self) -> str:
        return "bonsai"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "BonsaiConfig":
        return cls()

    def get_quant_method(self, layer: nn.Module, prefix: str):
        if prefix not in self.packed_prefixes:
            # vLLM requires a method for every LinearBase once a quantization
            # config is active. These tensors retain the normal BF16/FP32 path.
            return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
        if isinstance(layer, VocabParallelEmbedding):
            return BonsaiEmbeddingMethod()
        return BonsaiLinearMethod() if isinstance(layer, LinearBase) else None


def _packed_module_prefixes(info) -> set[str]:
    """Translate only the GGUF PQ2 tensors to vLLM module prefixes."""
    prefixes = {"model.embed_tokens", "lm_head"}
    for name in info.folded_weight_names:
        if name == "output.weight":
            continue
        parts = name.split(".")
        if len(parts) != 4 or parts[0] != "blk" or parts[-1] != "weight":
            raise ValueError(f"unsupported folded Bonsai name: {name}")
        layer, kind = int(parts[1]), parts[2]
        base = f"model.layers.{layer}"
        table = {
            "attn_qkv": f"{base}.linear_attn.in_proj_qkvz",
            "attn_gate": f"{base}.linear_attn.in_proj_qkvz",
            "ssm_out": f"{base}.linear_attn.out_proj",
            "ffn_gate": f"{base}.mlp.gate_up_proj",
            "ffn_up": f"{base}.mlp.gate_up_proj",
            "ffn_down": f"{base}.mlp.down_proj",
            "attn_q": f"{base}.self_attn.qkv_proj",
            "attn_k": f"{base}.self_attn.qkv_proj",
            "attn_v": f"{base}.self_attn.qkv_proj",
            "attn_output": f"{base}.self_attn.o_proj",
        }
        try:
            prefixes.add(table[kind])
        except KeyError as exc:
            raise ValueError(f"unsupported folded Bonsai kind: {kind}") from exc
    return prefixes


@register_model_loader("bonsai_gguf")
class BonsaiGGUFModelLoader(BaseModelLoader):
    """Loader registration shell; tensor mapping lives in ``gguf_loader.py``."""

    def download_model(self, model_config: ModelConfig) -> None:
        # The only supported Phase-2 artifact is a local, prevalidated GGUF.
        return

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        from .gguf_loader import load_bonsai_gguf_weights
        gguf_path = os.environ.get("BONSAI_GGUF_PATH")
        if not gguf_path:
            raise ValueError(
                "BONSAI_GGUF_PATH must point to the local PQ2_0 GGUF before "
                "using --load-format bonsai_gguf"
            )
        load_bonsai_gguf_weights(model, gguf_path)
