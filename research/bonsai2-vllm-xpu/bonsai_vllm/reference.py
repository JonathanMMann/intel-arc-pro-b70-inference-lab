"""Slow, transparent PyTorch implementation of Prism Bonsai GGUF linears.

The packed layout is deliberately retained until ``forward``.  This is a
correctness oracle, not a production quantization method or XPU kernel.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor

BLOCK_SIZE = 128
PQ2_BYTES = 34  # fp16 d, followed by 32 bytes holding four 2-bit codes each
PTQ1_BYTES = 28  # qs[24], qh[2], fp16 d


def _scales_from_le_f16(raw: Tensor) -> Tensor:
    """Interpret a final dimension of two uint8 values as little-endian fp16."""
    if raw.dtype != torch.uint8 or raw.shape[-1] != 2:
        raise ValueError("scale bytes must be uint8 with final dimension 2")
    # GGUF is little endian. view() is supported by CPU and XPU tensors.
    return raw.contiguous().view(torch.float16).squeeze(-1)


def _as_block_records(packed: Tensor, width: int, record_size: int) -> Tensor:
    """Normalize GGUF's flat row payload to explicit 128-value records."""
    if packed.dtype != torch.uint8:
        raise ValueError("packed weights must use uint8 storage")
    if width % BLOCK_SIZE:
        raise ValueError("in_features must be divisible by 128")
    blocks = width // BLOCK_SIZE
    if packed.ndim == 2 and packed.shape[1] == blocks * record_size:
        packed = packed.reshape(packed.shape[0], blocks, record_size)
    if packed.ndim != 3 or packed.shape[1:] != (blocks, record_size):
        raise ValueError("packed tensor does not match the requested width or format")
    return packed


def dequantize_pq2_0(packed: Tensor, in_features: int) -> Tensor:
    """Decode Prism GGML_TYPE_PQ2_0 to ``[out_features, in_features]`` fp32.

    Each byte encodes four consecutive values at bits 0--1, 2--3, 4--5, 6--7.
    The code domain 0..3 maps to {-1, 0, 1, 2} and is multiplied by one fp16
    scale for the entire 128-value block.
    """
    packed = _as_block_records(packed, in_features, PQ2_BYTES)
    scale = _scales_from_le_f16(packed[..., :2]).float()
    codes = packed[..., 2:].to(torch.int32)
    shifts = torch.arange(4, device=packed.device, dtype=torch.int32) * 2
    values = ((codes.unsqueeze(-1) >> shifts) & 3) - 1
    return (values.reshape(*values.shape[:2], BLOCK_SIZE).float()
            * scale.unsqueeze(-1)).reshape(packed.shape[0], in_features)


def dequantize_ptq1_0(packed: Tensor, in_features: int) -> Tensor:
    """Decode Prism GGML_TYPE_PTQ1_0 to ``[out_features, in_features]`` fp32.

    PTQ1_0 uses Prism's byte-scaled base-3 codec exactly as
    ``dequantize_row_ptq1_0``.  Its 120 low trits live in qs[24], traversed in
    32/16/8 byte stages; the final eight trits live in qh[2].
    """
    packed = _as_block_records(packed, in_features, PTQ1_BYTES)
    scale = _scales_from_le_f16(packed[..., 26:28]).float()
    powers = torch.tensor([1, 3, 9, 27, 81], device=packed.device,
                          dtype=torch.int32)
    pieces: list[Tensor] = []
    offset = 0
    # The source's 32/16/8 staging loop skips a stage that does not fit the
    # 24-byte qs payload. For PTQ1_0 that is the 32-byte stage, then 16 and 8.
    for count in (32, 16, 8):
        if offset + count > 24:
            continue
        encoded = packed[..., offset:offset + count].to(torch.int32)
        # Prism emits n-major then m-major, preserving its CPU reference order.
        # C assigns this product to uint8_t before multiplying by three.
        trits = (((((encoded.unsqueeze(-1) * powers) & 0xff) * 3) >> 8) - 1)
        pieces.append(trits.permute(0, 1, 3, 2).reshape(*trits.shape[:2], -1))
        offset += count
    high = packed[..., 24:26].to(torch.int32)
    high_trits = (((((high.unsqueeze(-1) * powers[:4]) & 0xff) * 3) >> 8) - 1)
    pieces.append(high_trits.permute(0, 1, 3, 2).reshape(*high_trits.shape[:2], -1))
    values = torch.cat(pieces, dim=-1)
    return (values.float() * scale.unsqueeze(-1)).reshape(packed.shape[0], in_features)


def fwht(x: Tensor, block_size: int, signs: Tensor | None = None) -> Tensor:
    """Normalized Sylvester Walsh-Hadamard transform on the final dimension."""
    if block_size <= 0 or block_size & (block_size - 1):
        raise ValueError("block_size must be a positive power of two")
    if x.shape[-1] % block_size:
        raise ValueError("activation width must be divisible by block_size")
    if signs is not None:
        if signs.shape != (x.shape[-1],):
            raise ValueError("sign vector must match activation width")
        x = x * signs.to(dtype=x.dtype, device=x.device)
    num_blocks = x.shape[-1] // block_size
    work = x.reshape(-1, num_blocks, block_size)
    width = 1
    while width < block_size:
        work = work.reshape(-1, num_blocks, block_size // (2 * width), 2, width)
        left, right = work.unbind(dim=-2)
        work = torch.stack((left + right, left - right), dim=-2).reshape(
            -1, num_blocks, block_size)
        width *= 2
    return (work / math.sqrt(block_size)).reshape_as(x)


def gdn_grouped_fwht(x: Tensor, block_size: int, signs: Tensor | None = None,
                     *, head_dim: int = 128, key_heads: int = 16,
                     value_heads: int = 48) -> Tensor:
    """Prism's GDN ``ssm_out`` activation transform.

    Qwen3.5 emits its value features in tiled ``[head_dim, key_heads, rep]``
    order.  Bonsai folds ``ssm_out`` in grouped ``[head_dim, rep, key_heads]``
    order, so the reorder occurs *before* sign flips and FWHT.  This mirrors
    ``llm_graph_context::build_lora_mm`` in Prism llama.cpp.
    """
    if value_heads % key_heads:
        raise ValueError("value_heads must be a multiple of key_heads")
    rep = value_heads // key_heads
    width = head_dim * key_heads * rep
    if x.shape[-1] != width:
        raise ValueError(f"expected GDN width {width}, got {x.shape[-1]}")
    grouped = x.reshape(*x.shape[:-1], rep, key_heads, head_dim)
    # Torch's last dimension is the reverse of ggml's feature-axis notation:
    # ggml [hd, nk, rep] -> [hd, rep, nk] is this transpose.
    grouped = grouped.permute(*range(x.ndim - 1), -2, -3, -1)
    return fwht(grouped.reshape_as(x), block_size, signs)


class BonsaiLinear(torch.nn.Module):
    """Reference linear: optional signs -> normalized FWHT -> dequant -> GEMM."""

    def __init__(self, packed_weight: Tensor, in_features: int,
                 format: Literal["pq2_0", "ptq1_0"], hadamard_block_size: int,
                 signs: Tensor | None = None, bias: Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer("signs", signs)
        self.register_buffer("bias", bias)
        self.in_features = in_features
        self.format = format
        self.hadamard_block_size = hadamard_block_size

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError("input width does not match packed weight")
        transformed = fwht(x.float(), self.hadamard_block_size, self.signs)
        if self.format == "pq2_0":
            weight = dequantize_pq2_0(self.packed_weight, self.in_features)
        elif self.format == "ptq1_0":
            weight = dequantize_ptq1_0(self.packed_weight, self.in_features)
        else:
            raise ValueError(f"unsupported Bonsai format: {self.format}")
        return torch.nn.functional.linear(transformed, weight, self.bias)
