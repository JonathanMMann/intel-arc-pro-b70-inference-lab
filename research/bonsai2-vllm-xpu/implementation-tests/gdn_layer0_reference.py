"""One-off, reproducible diagnostic for XPU GDN layer-0 parity.

Run inside the isolated vLLM image after capturing a short request with
``BONSAI_TRACE_TENSORS_PATH``.  This deliberately uses only PyTorch CPU
operations and the published GGUF tensors.
"""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F
from gguf import GGUFReader


def _tensor(reader: GGUFReader, name: str) -> torch.Tensor:
    item = next(t for t in reader.tensors if t.name == name)
    source = torch.from_numpy(item.data)
    if item.tensor_type == 30:
        source = source.contiguous().view(torch.float16)
    return source.float()


def main(gguf_path: str, projected_path: str) -> None:
    reader = GGUFReader(gguf_path, "r")
    captured = torch.load(projected_path, weights_only=True)
    qkvz, ba = captured["qkvz"], captured["ba"]
    t, heads, dim, ratio = qkvz.shape[0], 16, 128, 3
    q, k, v, z = qkvz.split((heads * dim, heads * dim, heads * ratio * dim,
                             heads * ratio * dim), dim=-1)
    # Prism's native Qwen3.5 layout broadcasts K heads alternately across
    # value heads: k0->v0,v2,v4 rather than consecutive v0,v1,v2.
    q = q.reshape(t, heads, dim)
    k = k.reshape(t, heads, dim)
    v = v.reshape(t, heads * ratio, dim)
    conv_in = torch.cat((q.reshape(t, -1), k.reshape(t, -1),
                         v.reshape(t, -1)), dim=-1)
    beta, alpha = ba.chunk(2, dim=-1)
    beta, alpha = beta.reshape(t, heads * ratio), alpha.reshape(t, heads * ratio)

    conv_w = _tensor(reader, "blk.0.ssm_conv1d.weight")
    assert tuple(conv_w.shape) == (heads * (2 * dim + ratio * dim), 4)
    # Causal depthwise convolution begins with three all-zero history rows.
    conv_input = torch.cat((torch.zeros(3, conv_in.shape[-1]), conv_in), dim=0)
    conved = F.conv1d(conv_input.T[None], conv_w[:, None],
                      groups=conv_in.shape[-1]).squeeze(0).T
    conved = F.silu(conved)
    q, k, v = conved.split((heads * dim, heads * dim, heads * ratio * dim), dim=-1)
    q, k = q.reshape(t, heads, dim), k.reshape(t, heads, dim)
    v = v.reshape(t, heads * ratio, dim)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) / dim**0.5
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    # Qwen3.5 broadcasts [k0, k1, ..., k15] cyclically across its 48
    # value heads.  ``repeat_interleave`` is Qwen3-Next's different layout.
    q, k = q.repeat((1, ratio, 1)), k.repeat((1, ratio, 1))
    a_log = _tensor(reader, "blk.0.ssm_a")
    dt = _tensor(reader, "blk.0.ssm_dt.bias")
    state = torch.zeros(heads * ratio, dim, dim)
    out = []
    for i in range(t):
        decay = torch.exp(-torch.exp(a_log) * F.softplus(alpha[i] + dt))
        state.mul_(decay[:, None, None])
        memory = torch.einsum("vhk,vk->vh", state, k[i])
        delta = (v[i] - memory) * torch.sigmoid(beta[i])[:, None]
        state.add_(torch.einsum("vh,vk->vhk", delta, k[i]))
        out.append(torch.einsum("vhk,vk->vh", state, q[i]))
    out = torch.stack(out)
    gamma = _tensor(reader, "blk.0.ssm_norm.weight")
    gated = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + 1e-6)
    gated = gated * gamma.reshape(1, 1, dim) * F.silu(z.reshape(t, heads * ratio, dim))
    print("conv", float(conved.sum()), "q", float(q.sum()), "k", float(k.sum()), "v", float(v.sum()))
    print("ref core", tuple(out.shape), float(out.sum()), float(out.flatten()[0]), float(out.flatten()[-1]))
    print("ref gated", tuple(gated.shape), float(gated.sum()), float(gated.flatten()[0]), float(gated.flatten()[-1]))


if __name__ == "__main__":
    main(*sys.argv[1:])
