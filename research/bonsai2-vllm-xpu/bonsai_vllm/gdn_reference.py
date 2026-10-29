"""Correctness-first Qwen3.5 GDN recurrence for the Bonsai adapter.

This is intentionally scalar-over-time PyTorch code.  It is selected only for
modules tagged by the Bonsai GGUF loader and avoids changing upstream vLLM.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .native import load_pq2_operator
from .profiling import measure

NATIVE_PQ2_AVAILABLE = load_pq2_operator()


def _capture_gdn_compare(self, mode: str, qkvz: torch.Tensor,
                         ba: torch.Tensor, core: torch.Tensor | None = None) -> None:
    """Persist one tiny layer-0 diagnostic only when explicitly requested."""
    path = os.environ.get("BONSAI_GDN_COMPARE_PATH")
    if not path or self.prefix != "model.layers.0.linear_attn":
        return
    payload = {"qkvz": qkvz.detach().float().cpu(), "ba": ba.detach().float().cpu()}
    if core is not None:
        payload["core"] = core.detach().float().cpu()
    torch.save(payload, f"{path}.{mode}.pt")


def _cyclic_permutation(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return grouped-position -> Qwen3.5 cyclic-position and its inverse."""
    nk, nv = self.num_k_heads, self.num_v_heads
    perm = torch.tensor([h + j * nk for h in range(nk) for j in range(nv // nk)],
                        device=device, dtype=torch.long)
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(nv, device=device)
    return perm, inverse


def _restore_cyclic_gdn_parameters(self) -> None:
    """Restore non-PQ GDN parameters after a native prefill handoff."""
    original = getattr(self, "_bonsai_cyclic_gdn_original", None)
    if original is None:
        return
    with torch.no_grad():
        self.conv1d.weight.copy_(original["conv_weight"])
        if self.conv1d.bias is not None:
            self.conv1d.bias.copy_(original["conv_bias"])
        self.A_log.copy_(original["A_log"])
        self.dt_bias.copy_(original["dt_bias"])
    self._bonsai_cyclic_gdn_prepared = False


def _grouped_cache_to_cyclic(self, slots: torch.Tensor, inverse: torch.Tensor) -> None:
    """Turn stock grouped-GQA cache state back into Qwen3.5 cyclic order."""
    conv_cache, state_cache = self.kv_cache
    nk, hd = self.num_k_heads, self.head_k_dim
    qk_channels = 2 * nk * hd
    unique_slots = torch.unique(slots.to(torch.long))
    # Do not touch vLLM's padded/sentinel slot if it is present in metadata.
    unique_slots = unique_slots[(unique_slots >= 0) &
                                (unique_slots < conv_cache.shape[0])]
    if unique_slots.numel() == 0:
        return
    with torch.no_grad():
        states = state_cache.index_select(0, unique_slots)
        state_cache.index_copy_(0, unique_slots, states.index_select(1, inverse))
        conv = conv_cache.index_select(0, unique_slots)
        v = conv[..., qk_channels:].view(*conv.shape[:-1], self.num_v_heads, hd)
        conv[..., qk_channels:].copy_(v.index_select(-2, inverse).reshape_as(
            conv[..., qk_channels:]))
        conv_cache.index_copy_(0, unique_slots, conv)


def _enable_tiled_loader_gdn(self) -> None:
    """Enable loader-mapped grouped execution for one pure prefill."""
    original = getattr(self, "_bonsai_tiled_gdn_original", None)
    if original is None or getattr(self, "_bonsai_tiled_gdn_enabled", False):
        return
    perm, _ = _cyclic_permutation(self, self.A_log.device)
    nk, nv, hd = self.num_k_heads, self.num_v_heads, self.head_k_dim
    qk_channels = 2 * nk * hd
    with torch.no_grad():
        vrows = original["conv_weight"][qk_channels:].view(nv, hd, -1)
        self.conv1d.weight[qk_channels:].copy_(vrows.index_select(0, perm).reshape_as(
            self.conv1d.weight[qk_channels:]))
        if self.conv1d.bias is not None:
            vbias = original["conv_bias"][qk_channels:].view(nv, hd)
            self.conv1d.bias[qk_channels:].copy_(vbias.index_select(0, perm).reshape_as(
                self.conv1d.bias[qk_channels:]))
        self.A_log.copy_(original["A_log"].index_select(0, perm))
        self.dt_bias.copy_(original["dt_bias"].index_select(0, perm))
    self.in_proj_qkvz.bonsai_output_row_map = self._bonsai_tiled_qkv_row_map
    self._bonsai_tiled_gdn_enabled = True


def _disable_tiled_loader_gdn(self) -> None:
    """Return to canonical cyclic tensors and projection rows for decode."""
    original = getattr(self, "_bonsai_tiled_gdn_original", None)
    if original is None:
        return
    with torch.no_grad():
        self.conv1d.weight.copy_(original["conv_weight"])
        if self.conv1d.bias is not None:
            self.conv1d.bias.copy_(original["conv_bias"])
        self.A_log.copy_(original["A_log"])
        self.dt_bias.copy_(original["dt_bias"])
    self.in_proj_qkvz.bonsai_output_row_map = None
    self._bonsai_tiled_gdn_enabled = False


def forward_tiled_cyclic_xpu_gdn(self, hidden_states: torch.Tensor,
                                 handoff_reference: bool = False) -> torch.Tensor:
    """Stock Xe2 GDN core with loader-time cyclic-to-grouped adaptation."""
    finish = measure("gdn.tiled.in_proj_qkvz")
    qkvz, _ = self.in_proj_qkvz(hidden_states)
    finish()
    finish = measure("gdn.tiled.in_proj_ba")
    ba, _ = self.in_proj_ba(hidden_states)
    finish()
    # in_proj_ba is deliberately F32, so its standard vLLM linear method does
    # not consume BonsaiLinear's packed row map.  Retain this very small
    # activation permutation; it is exactly the beta/alpha part of the
    # established transient adapter while the large PQ2 QKVZ output remains
    # loader-mapped.
    perm, _ = _cyclic_permutation(self, ba.device)
    beta, alpha = ba.chunk(2, dim=-1)
    ba = torch.cat((beta.index_select(1, perm), alpha.index_select(1, perm)),
                   dim=-1).contiguous()
    tokens = hidden_states.size(0)
    core = torch.zeros((tokens, self.num_v_heads, self.head_v_dim),
                       dtype=hidden_states.dtype, device=hidden_states.device)
    z = torch.empty_like(core)
    finish = measure("gdn.tiled.core")
    torch.ops.vllm.gdn_attention_core_xpu(core, z, qkvz, ba, self.prefix)
    finish()
    _capture_gdn_compare(self, "loader_mapped", qkvz, ba, core)
    inverse = self.bonsai_cyclic_inverse
    core = core.index_select(1, inverse)
    z = z.index_select(1, inverse)
    finish = measure("gdn.tiled.norm_out_proj")
    normalized = self.norm(core.reshape(-1, core.shape[-1]), z.reshape(-1, z.shape[-1]))
    output, _ = self.out_proj(normalized.reshape_as(core).flatten(-2))
    finish()
    if handoff_reference:
        from vllm.forward_context import get_forward_context
        metadata = get_forward_context().attn_metadata[self.prefix]
        _grouped_cache_to_cyclic(self, metadata.non_spec_state_indices_tensor,
                                 inverse)
        _disable_tiled_loader_gdn(self)
    return output


def forward_cyclic_xpu_gdn(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Use the stock Xe2 GDN op after adapting Qwen3.5 cyclic GQA ordering.

    The XPU kernel associates value head ``p`` with key head ``p // ratio``.
    Qwen3.5/Bonsai associates it with ``p % num_k_heads``.  Permuting only
    the short-lived V/Z and beta/alpha head axes maps the two conventions;
    state is then consistently stored in the kernel's grouped order.
    """
    # The stock XPU op uses grouped GQA (value p -> key p // ratio), while
    # Qwen3.5 uses cyclic GQA (value p -> key p % num_k_heads).  Input-side
    # activation permutation alone is insufficient: the depthwise-conv rows
    # and the per-value-head recurrence parameters name the same head axis.
    # Convert those small, non-PQ parameters once.  Packed projection rows
    # remain untouched and are rearranged below as transient activations.
    if not getattr(self, "_bonsai_cyclic_gdn_prepared", False):
        with torch.no_grad():
            perm_cpu, _ = _cyclic_permutation(self, self.A_log.device)
            if not hasattr(self, "_bonsai_cyclic_gdn_original"):
                self._bonsai_cyclic_gdn_original = {
                    "conv_weight": self.conv1d.weight.detach().clone(),
                    "conv_bias": (self.conv1d.bias.detach().clone()
                                  if self.conv1d.bias is not None else None),
                    "A_log": self.A_log.detach().clone(),
                    "dt_bias": self.dt_bias.detach().clone(),
                }
            hd = self.head_k_dim
            nk, nv = self.num_k_heads, self.num_v_heads
            # conv1d has one row per raw q/k/v channel; q/k stay grouped by
            # key head, while its V rows follow the value-head axis.
            qk_channels = 2 * nk * hd
            v_rows = self.conv1d.weight[qk_channels:].view(nv, hd, -1)
            self.conv1d.weight[qk_channels:].copy_(
                v_rows.index_select(0, perm_cpu).reshape_as(
                    self.conv1d.weight[qk_channels:]))
            if self.conv1d.bias is not None:
                v_bias = self.conv1d.bias[qk_channels:].view(nv, hd)
                self.conv1d.bias[qk_channels:].copy_(
                    v_bias.index_select(0, perm_cpu).reshape_as(
                        self.conv1d.bias[qk_channels:]))
            self.A_log.copy_(self.A_log.index_select(0, perm_cpu))
            self.dt_bias.copy_(self.dt_bias.index_select(0, perm_cpu))
        self._bonsai_cyclic_gdn_prepared = True

    qkvz, _ = self.in_proj_qkvz(hidden_states)
    ba, _ = self.in_proj_ba(hidden_states)
    nk, nv, hd = self.num_k_heads, self.num_v_heads, self.head_k_dim
    ratio = nv // nk
    qdim, vdim = nk * hd, nv * hd
    # grouped position h*ratio+j receives cyclic Qwen3.5 head h+j*nk.
    perm, inverse = _cyclic_permutation(self, qkvz.device)
    q, k, v, z = qkvz.split((qdim, qdim, vdim, vdim), dim=-1)
    v = v.view(-1, nv, hd).index_select(1, perm).reshape(v.shape)
    z = z.view(-1, nv, hd).index_select(1, perm).reshape(z.shape)
    b, a = ba.chunk(2, dim=-1)
    grouped_qkvz = torch.cat((q, k, v, z), dim=-1).contiguous()
    grouped_ba = torch.cat((b.index_select(1, perm), a.index_select(1, perm)),
                           dim=-1).contiguous()
    core = torch.zeros((qkvz.shape[0], nv, hd), dtype=hidden_states.dtype,
                       device=hidden_states.device)
    z_out = torch.empty_like(core)
    torch.ops.vllm.gdn_attention_core_xpu(core, z_out, grouped_qkvz,
                                          grouped_ba, self.prefix)
    _capture_gdn_compare(self, "transient_mapped", grouped_qkvz, grouped_ba,
                         core)
    core = core.index_select(1, inverse)
    z_out = z_out.index_select(1, inverse)
    shape = core.shape
    normalized = self.norm(core.reshape(-1, hd), z_out.reshape(-1, hd))
    result, _ = self.out_proj(normalized.reshape(shape).flatten(-2))
    # A pure-prefill hybrid hands its caches to the scalar reference decode.
    # Convert cache axes and restore the canonical tiny parameters before that
    # handoff; packed projection weights are never changed.
    if os.environ.get("BONSAI_CYCLIC_GDN_HANDOFF_REFERENCE") == "1":
        from vllm.forward_context import get_forward_context
        metadata = get_forward_context().attn_metadata[self.prefix]
        _grouped_cache_to_cyclic(self, metadata.non_spec_state_indices_tensor,
                                 inverse)
        _restore_cyclic_gdn_parameters(self)
    return result


def forward_reference_gdn(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Execute Qwen3.5's non-interleaved GDN layout without the XPU custom op."""
    from vllm.forward_context import get_forward_context

    finish = measure("gdn.in_proj_qkvz")
    qkvz, _ = self.in_proj_qkvz(hidden_states)
    finish()
    finish = measure("gdn.in_proj_ba")
    ba, _ = self.in_proj_ba(hidden_states)
    finish()
    ctx = get_forward_context()
    # vLLM's memory-profile warmup has no GDN metadata.  Mirror the stock
    # XPU custom-op early return so profiling can size the KV cache.
    if ctx.attn_metadata is None:
        return torch.zeros_like(hidden_states)
    metadata = ctx.attn_metadata[self.prefix]
    starts = metadata.non_spec_query_start_loc
    slots = metadata.non_spec_state_indices_tensor
    initial = metadata.has_initial_state
    if starts is None or slots is None:
        raise RuntimeError("Bonsai reference GDN requires non-spec metadata")

    tokens, dtype, device = qkvz.shape[0], hidden_states.dtype, hidden_states.device
    nk, nv, hd = self.num_k_heads, self.num_v_heads, self.head_k_dim
    qdim, vdim = nk * hd, nv * hd
    out = torch.empty((tokens, nv, hd), device=device, dtype=torch.float32)
    z_out = torch.empty_like(out)
    conv_cache, state_cache = self.kv_cache
    conv_w = self.conv1d.weight.view(self.conv1d.weight.size(0), -1).float()
    gamma = self.norm.weight.float()
    # vLLM's RMSNormGated exposes this as ``eps`` (unlike several of the
    # ordinary RMSNorm implementations, which use ``variance_epsilon``).
    eps = float(self.norm.eps)
    for batch in range(starts.numel() - 1):
        begin, end, slot = (int(starts[batch]), int(starts[batch + 1]),
                            int(slots[batch]))
        has_state = bool(initial[batch]) if initial is not None else False
        projected = qkvz[begin:end].float()
        raw, z = projected.split((2 * qdim + vdim, vdim), dim=-1)
        history = conv_cache[slot, : self.conv_kernel_size - 1].float() if has_state else torch.zeros(
            (self.conv_kernel_size - 1, raw.shape[-1]), device=device)
        sequence = torch.cat((history, raw), dim=0)
        conv_cache[slot, : self.conv_kernel_size - 1].copy_(sequence[-(self.conv_kernel_size - 1):].to(conv_cache.dtype))
        finish = measure("gdn.conv")
        conved = F.silu(F.conv1d(sequence.T.unsqueeze(0), conv_w.unsqueeze(1),
                                 groups=raw.shape[-1]).squeeze(0).T)
        finish()
        q, k, v = conved.split((qdim, qdim, vdim), dim=-1)
        q, k, v = q.view(-1, nk, hd), k.view(-1, nk, hd), v.view(-1, nv, hd)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) / hd**0.5
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        # Qwen3.5 repeats its key-head sequence cyclically, unlike Qwen3-Next.
        q, k = q.repeat((1, nv // nk, 1)), k.repeat((1, nv // nk, 1))
        beta, alpha = ba[begin:end].float().chunk(2, dim=-1)
        state = state_cache[slot].float() if has_state else torch.zeros((nv, hd, hd), device=device)
        finish = measure("gdn.recurrence")
        # The local-vector recurrence is accepted only for true M=1 decode.
        # Long prefill keeps the separately verified tiled-GDN path: the
        # time-serial candidate is not a prefill optimization.
        if (tokens == 1
                and os.environ.get("BONSAI_NATIVE_GDN") == "1"
                and NATIVE_PQ2_AVAILABLE
                and hasattr(torch.ops.bonsai_xpu, "gdn_recurrence")):
            recurrence = (torch.ops.bonsai_xpu.gdn_recurrence_local
                          if os.environ.get("BONSAI_NATIVE_GDN_LOCAL") == "1"
                          else torch.ops.bonsai_xpu.gdn_recurrence)
            out[begin:end] = recurrence(
                q.contiguous(), k.contiguous(), v.contiguous(),
                beta.contiguous(), alpha.contiguous(),
                self.A_log.float().contiguous(), self.dt_bias.float().contiguous(),
                state)
        else:
            for i in range(end - begin):
                decay = torch.exp(-torch.exp(self.A_log.float()) * F.softplus(alpha[i] + self.dt_bias.float()))
                state.mul_(decay[:, None, None])
                memory = torch.einsum("vhk,vk->vh", state, k[i])
                delta = (v[i] - memory) * torch.sigmoid(beta[i])[:, None]
                state.add_(torch.einsum("vh,vk->vhk", delta, k[i]))
                out[begin + i] = torch.einsum("vhk,vk->vh", state, q[i])
        finish()
        state_cache[slot].copy_(state.to(state_cache.dtype))
        z_out[begin:end] = z.view(-1, nv, hd)
    finish = measure("gdn.norm_out_proj")
    normalized = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + eps)
    normalized = normalized * gamma.view(1, 1, -1) * F.silu(z_out)
    result, _ = self.out_proj(normalized.reshape(tokens, -1))
    finish()
    return result.to(dtype)
