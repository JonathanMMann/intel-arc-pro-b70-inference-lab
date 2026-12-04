"""Compare the experimental XPU selection, cache and attention paths to references."""
import json

import torch

from vllm.models.qwen4_exp.nvidia.ops.hc import grouped_gemma_rmsnorm
from vllm.models.qwen4_exp.nvidia.ops.qsa import (
    qsa_sparse_paged_attention,
    qsa_store_cache_rows,
)
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _topk


def main():
    torch.manual_seed(7)
    device = "xpu"
    print("device", torch.xpu.get_device_name(0), flush=True)
    for width, k in [(16, 8), (64, 512), (1024, 512)]:
        logits_cpu = torch.randn(5, width)
        visible_cpu = torch.tensor([0, 1, min(7, width), width - 1, width], dtype=torch.int32)
        logits = logits_cpu.to(device)
        visible = visible_cpu.to(device)
        out = torch.empty(5, k, dtype=torch.int32, device=device)
        _topk(logits, visible, k * 4, 4, out, torch.empty(0, device=device), "auto", False)
        actual = out.cpu()
        for row, n in enumerate(visible_cpu.tolist()):
            count = min(k, n)
            expected = logits_cpu[row, :n].topk(count).indices
            assert set(actual[row, :count].tolist()) == set(expected.tolist())
            assert (actual[row, count:] == -1).all()
    print("topk: valid selection, short rows, empty rows and padding passed", flush=True)

    x = torch.randn(7, 8192, dtype=torch.bfloat16, device=device)
    weight = torch.randn(8192, dtype=torch.bfloat16, device=device)
    actual = grouped_gemma_rmsnorm(x, weight, 1e-6, 4)
    grouped = x.float().reshape(7, 4, 2048)
    expected = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + 1e-6)
    expected = (expected.reshape_as(x) * (1 + weight.float())).to(x.dtype)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    print("hyperconnection grouped norm: reference passed", flush=True)

    cache = torch.zeros(2, 16, 1, 128, device=device, dtype=torch.bfloat16)
    rows = torch.randn(4, 1, 128, device=device, dtype=torch.bfloat16)
    slots = torch.tensor([0, 17, -1, 31], dtype=torch.long, device=device)
    qsa_store_cache_rows(cache, slots, rows)
    expected_cache = torch.zeros_like(cache).cpu()
    for row, slot in [(0, 0), (1, 17), (3, 31)]:
        expected_cache.reshape(-1, 128)[slot] = rows[row, 0].cpu()
    torch.testing.assert_close(cache.cpu(), expected_cache, rtol=0, atol=0)
    print("sparse cache stores: reference and invalid-slot guard passed", flush=True)

    for prefill in [False, True]:
        q = torch.randn(3, 16, 256, device=device, dtype=torch.bfloat16)
        kv = torch.randn(2, 64, 2, 512, device=device, dtype=torch.bfloat16)
        keys, values = kv.split(256, dim=-1)
        gate = torch.randn_like(q)
        selected = torch.tensor([[0, 1, -1], [0, 2, -1], [1, 3, -1]], device=device, dtype=torch.int32)
        positions = torch.tensor([11, 14, 19], device=device, dtype=torch.long)
        table = torch.tensor([[1, 0]], device=device, dtype=torch.int32)
        requests = torch.zeros(3, device=device, dtype=torch.int32)
        actual = qsa_sparse_paged_attention(
            q, keys, values, selected, table, requests, prefill,
            output_gate=gate, positions=positions, compress_ratio=4,
        )
        q_cpu, k_cpu, v_cpu, gate_cpu = (t.float().cpu() for t in (q, keys, values, gate))
        expected_rows = []
        for row, position in enumerate(positions.cpu().tolist()):
            ids = []
            for block in selected[row].cpu().tolist():
                if block >= 0:
                    ids.extend(range(block * 4, min((block + 1) * 4, position + 1)))
            ids.extend(range(((position + 1) // 4) * 4, position + 1))
            ids = sorted(set(ids))
            # All selected logical rows here map to page-table entry zero.
            key = k_cpu[1, ids].repeat_interleave(8, dim=1)
            value = v_cpu[1, ids].repeat_interleave(8, dim=1)
            scores = torch.einsum("hd,thd->ht", q_cpu[row], key) / 16
            output = torch.einsum("ht,thd->hd", scores.softmax(-1), value)
            expected_rows.append(output * gate_cpu[row].sigmoid())
        expected = torch.stack(expected_rows).to(torch.bfloat16)
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-2, atol=2e-2)
    print(json.dumps({"status": "passed", "sparse_attention": "BF16 prefill and decode match dense reference"}), flush=True)


if __name__ == "__main__":
    main()
