"""B70 oracle tests for the standalone native GDN recurrence."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from bonsai_vllm.native import load_pq2_operator


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires Intel XPU")
def test_native_gdn_recurrence_matches_fp32_oracle() -> None:
    if not load_pq2_operator() or not hasattr(torch.ops.bonsai_xpu, "gdn_recurrence"):
        pytest.skip("native Bonsai operator was not built")
    torch.manual_seed(17)
    tokens, heads, width = 5, 3, 128
    q = torch.randn(tokens, heads, width, device="xpu", dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    beta = torch.randn(tokens, heads, device="xpu", dtype=torch.float32)
    alpha = torch.randn_like(beta)
    a_log = torch.randn(heads, device="xpu", dtype=torch.float32)
    dt_bias = torch.randn_like(a_log)
    initial = torch.randn(heads, width, width, device="xpu", dtype=torch.float32)

    expected_state = initial.clone()
    expected = torch.empty_like(q)
    for t in range(tokens):
        decay = torch.exp(-torch.exp(a_log) * F.softplus(alpha[t] + dt_bias))
        expected_state.mul_(decay[:, None, None])
        memory = torch.einsum("vhk,vk->vh", expected_state, k[t])
        delta = (v[t] - memory) * torch.sigmoid(beta[t])[:, None]
        expected_state.add_(torch.einsum("vh,vk->vhk", delta, k[t]))
        expected[t] = torch.einsum("vhk,vk->vh", expected_state, q[t])

    actual_state = initial.clone()
    actual = torch.ops.bonsai_xpu.gdn_recurrence(
        q, k, v, beta, alpha, a_log, dt_bias, actual_state)
    torch.xpu.synchronize()
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=2e-4, rtol=2e-5)
    torch.testing.assert_close(actual_state.cpu(), expected_state.cpu(),
                               atol=2e-4, rtol=2e-5)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires Intel XPU")
def test_native_gdn_recurrence_local_matches_fp32_oracle() -> None:
    if not load_pq2_operator() or not hasattr(torch.ops.bonsai_xpu, "gdn_recurrence_local"):
        pytest.skip("native Bonsai operator was not built")
    torch.manual_seed(23)
    tokens, heads, width = 5, 3, 128
    q = torch.randn(tokens, heads, width, device="xpu", dtype=torch.float32)
    k = torch.randn_like(q); v = torch.randn_like(q)
    beta = torch.randn(tokens, heads, device="xpu", dtype=torch.float32)
    alpha = torch.randn_like(beta)
    a_log = torch.randn(heads, device="xpu", dtype=torch.float32)
    dt_bias = torch.randn_like(a_log)
    initial = torch.randn(heads, width, width, device="xpu", dtype=torch.float32)
    expected_state = initial.clone(); expected = torch.empty_like(q)
    for t in range(tokens):
        decay = torch.exp(-torch.exp(a_log) * F.softplus(alpha[t] + dt_bias))
        expected_state.mul_(decay[:, None, None])
        memory = torch.einsum("vhk,vk->vh", expected_state, k[t])
        delta = (v[t] - memory) * torch.sigmoid(beta[t])[:, None]
        expected_state.add_(torch.einsum("vh,vk->vhk", delta, k[t]))
        expected[t] = torch.einsum("vhk,vk->vh", expected_state, q[t])
    actual_state = initial.clone()
    actual = torch.ops.bonsai_xpu.gdn_recurrence_local(
        q, k, v, beta, alpha, a_log, dt_bias, actual_state)
    torch.xpu.synchronize()
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=2e-4, rtol=2e-5)
    torch.testing.assert_close(actual_state.cpu(), expected_state.cpu(),
                               atol=2e-4, rtol=2e-5)
