from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from bonsai_vllm.reference import dequantize_pq2_0, fwht


def _load_native() -> None:
    # The vLLM plugin eagerly loads the production shared object so Dynamo
    # never sees a filesystem probe during a model forward.  Re-registering a
    # TORCH_LIBRARY in this process aborts, so reuse it when package import
    # has already installed the schemas.
    if hasattr(torch.ops, "bonsai_xpu") and hasattr(torch.ops.bonsai_xpu, "pq2_linear"):
        return
    from torch.utils.cpp_extension import load

    source = Path(__file__).parents[1] / "bonsai_vllm/native/pq2_linear_xpu.cpp"
    load(
        name="bonsai_pq2_xpu",
        sources=[str(source)],
        extra_cflags=["-fsycl", "-O3"],
        extra_ldflags=["-fsycl"],
        is_python_module=False,
        verbose=False,
    )


def _pack_pq2(weight: torch.Tensor) -> torch.Tensor:
    assert weight.ndim == 2 and weight.shape[1] % 128 == 0
    rows, width = weight.shape
    groups = width // 128
    packed = torch.empty((rows, groups, 34), dtype=torch.uint8)
    blocks = weight.reshape(rows, groups, 128)
    scale = blocks.abs().amax(-1).to(torch.float16)
    packed[..., :2] = scale.view(torch.uint8).reshape(rows, groups, 2)
    codes = (blocks / scale.float().unsqueeze(-1)).round().to(torch.int32) + 1
    codes = codes.clamp_(0, 3).reshape(rows, groups, 32, 4)
    packed[..., 2:] = (codes[..., 0] | (codes[..., 1] << 2) |
                       (codes[..., 2] << 4) | (codes[..., 3] << 6)).to(torch.uint8)
    return packed.reshape(rows, -1)


def test_native_operators_have_meta_kernels() -> None:
    """Graph capture must infer all custom-op output shapes without XPU work."""
    _load_native()
    activations = torch.empty((3, 5120), dtype=torch.bfloat16, device="meta")
    packed = torch.empty((7, 5120 // 128 * 34), dtype=torch.uint8, device="meta")
    transformed = torch.ops.bonsai_xpu.fwht_5120(
        activations.float(), torch.empty((5120,), device="meta"))
    output = torch.ops.bonsai_xpu.pq2_linear(activations, packed)
    assert transformed.device.type == "meta" and transformed.shape == activations.shape
    assert output.device.type == "meta" and output.shape == (3, 7)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
@pytest.mark.parametrize("m", [1, 8, 128, 512, 2048])
def test_native_pq2_matches_reference(m: int) -> None:
    if not os.environ.get("BONSAI_NATIVE_PQ2_TEST"):
        pytest.skip("set BONSAI_NATIVE_PQ2_TEST=1 in the oneAPI development image")
    # This exercises the default aligned-BF16 Xe2 DPAS prefill route. Unaligned
    # shapes intentionally remain on the packed scalar fallback.
    _load_native()
    torch.manual_seed(7)
    k, n = 512, 256
    packed_cpu = _pack_pq2(torch.randn(n, k))
    activation = torch.randn(m, k, dtype=torch.bfloat16, device="xpu")
    packed = packed_cpu.to("xpu")
    actual = torch.ops.bonsai_xpu.pq2_linear(activation, packed).float()
    # BonsaiLinear returns the activation dtype.  Compare after the oracle's
    # final BF16 rounding rather than against an unrealizable FP32 output.
    expected = (activation.float() @ dequantize_pq2_0(packed, k).T).bfloat16().float()
    # DPAS consumes transient BF16 tiles; relative to the FP32-scale oracle
    # this is bounded by one BF16 output ulp on this fixture.
    torch.testing.assert_close(actual, expected, atol=0.5, rtol=1e-2)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
def test_vllm_bonsai_linear_dispatches_native_operator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the out-of-tree vLLM method, not only torch.ops directly."""
    if not os.environ.get("BONSAI_NATIVE_PQ2_TEST"):
        pytest.skip("set BONSAI_NATIVE_PQ2_TEST=1 in the oneAPI development image")
    _load_native()
    from bonsai_vllm.vllm_plugin import BonsaiLinearMethod

    torch.manual_seed(11)
    k, n = 128, 64
    packed = _pack_pq2(torch.randn(n, k)).to("xpu")
    layer = torch.nn.Module()
    layer.register_parameter("packed_weight", torch.nn.Parameter(packed, requires_grad=False))
    layer.bonsai_hadamard = False
    layer.bonsai_gdn_v_grouped = False
    monkeypatch.setenv("BONSAI_NATIVE_PQ2", "1")
    activation = torch.randn(1, k, dtype=torch.bfloat16, device="xpu")
    actual = BonsaiLinearMethod().apply(layer, activation).float()
    expected = (activation.float()
                @ dequantize_pq2_0(packed, k).T).bfloat16().float()
    torch.testing.assert_close(actual, expected, atol=0.5, rtol=1e-2)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
@pytest.mark.parametrize("m", [5, 16])
def test_native_row_map_matches_post_projection_permutation(m: int) -> None:
    """A loader-time GDN row map must equal the old activation permutation.

    This covers both the scalar short-prefill route used by a five-token
    correctness prompt and the aligned DPAS route.  It deliberately compares
    packed traversal with a normal packed projection followed by index_select;
    neither side ever expands the model weight matrix.
    """
    if not os.environ.get("BONSAI_NATIVE_PQ2_TEST"):
        pytest.skip("set BONSAI_NATIVE_PQ2_TEST=1 in the oneAPI development image")
    _load_native()
    torch.manual_seed(29 + m)
    k, n = 512, 96
    packed = _pack_pq2(torch.randn(n, k)).to("xpu")
    activation = torch.randn(m, k, dtype=torch.bfloat16, device="xpu")
    row_map = torch.randperm(n, device="xpu", dtype=torch.long)
    actual = torch.ops.bonsai_xpu.pq2_linear_rows(activation, packed, row_map)
    expected = torch.ops.bonsai_xpu.pq2_linear(activation, packed).index_select(
        1, row_map)
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
@pytest.mark.parametrize("m", [1, 5])
def test_native_fwht_5120_matches_reference(m: int) -> None:
    if not os.environ.get("BONSAI_NATIVE_PQ2_TEST"):
        pytest.skip("set BONSAI_NATIVE_PQ2_TEST=1 in the oneAPI development image")
    _load_native()
    torch.manual_seed(101 + m)
    activation = torch.randn(m, 5120, device="xpu", dtype=torch.float32)
    signs = torch.where(torch.rand(5120, device="xpu") > 0.5, 1.0, -1.0)
    actual = torch.ops.bonsai_xpu.fwht_5120(activation, signs)
    expected = fwht(activation, 1024, signs)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
@pytest.mark.parametrize("m", [1, 5])
def test_native_fwht_6144_matches_reference(m: int) -> None:
    if not os.environ.get("BONSAI_NATIVE_PQ2_TEST"):
        pytest.skip("set BONSAI_NATIVE_PQ2_TEST=1 in the oneAPI development image")
    _load_native()
    torch.manual_seed(151 + m)
    activation = torch.randn(m, 6144, device="xpu", dtype=torch.float32)
    signs = torch.where(torch.rand(6144, device="xpu") > 0.5, 1.0, -1.0)
    actual = torch.ops.bonsai_xpu.fwht_6144(activation, signs)
    expected = fwht(activation, 1024, signs)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
@pytest.mark.parametrize("m", [1, 5])
def test_native_fwht_17408_matches_reference(m: int) -> None:
    if not os.environ.get("BONSAI_NATIVE_PQ2_TEST"):
        pytest.skip("set BONSAI_NATIVE_PQ2_TEST=1 in the oneAPI development image")
    _load_native()
    torch.manual_seed(201 + m)
    activation = torch.randn(m, 17408, device="xpu", dtype=torch.float32)
    signs = torch.where(torch.rand(17408, device="xpu") > 0.5, 1.0, -1.0)
    actual = torch.ops.bonsai_xpu.fwht_17408(activation, signs)
    expected = fwht(activation, 1024, signs)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
