"""Compare the PyTorch fallback with Prism's actual ggml C dequantizers."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from bonsai_vllm.reference import (BonsaiLinear, dequantize_pq2_0,
                                   dequantize_ptq1_0, fwht)

PROJECT = Path(__file__).resolve().parents[1]
PRISM = Path(os.environ.get("PRISM_LLAMA_CPP", PROJECT.parent / "prism-llama.cpp"))


@pytest.fixture(scope="session")
def prism_oracle(tmp_path_factory):
    """Build directly from Prism's checked-out ggml-quants.c, never a copy."""
    if not PRISM.exists():
        pytest.skip("Prism llama.cpp sibling checkout is required")
    output = tmp_path_factory.mktemp("prism") / "libprismquants.so"
    command = ["cc", "-shared", "-fPIC", "-O2", "-I", str(PRISM / "ggml/include"),
               "-I", str(PRISM / "ggml/src"), "-I", str(PRISM / "ggml/src/ggml-cpu"),
               str(PRISM / "ggml/src/ggml-quants.c"), "-o", str(output), "-lm"]
    subprocess.run(command, check=True)
    # The source also contains quantizers not exercised here, whose helpers are
    # normally supplied by the full ggml library. Lazy binding keeps this test
    # focused on Prism's exported row dequantizers without copying their code.
    return ctypes.CDLL(str(output), mode=os.RTLD_LAZY)


def prism_dequantize(oracle, name: str, packed):
    fn = getattr(oracle, name)
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    fn.restype = None
    source = (ctypes.c_ubyte * packed.numel()).from_buffer_copy(
        bytes(packed.cpu().reshape(-1).tolist()))
    out = (ctypes.c_float * (packed.shape[0] * packed.shape[1] * 128))()
    fn(source, out, len(out))
    return torch.tensor(list(out), dtype=torch.float32).reshape(packed.shape[0], -1)


@pytest.mark.parametrize(("format", "decoder", "record", "oracle_name"), [
    ("pq2_0", dequantize_pq2_0, 34, "dequantize_row_pq2_0"),
    ("ptq1_0", dequantize_ptq1_0, 28, "dequantize_row_ptq1_0"),
])
def test_dequantization_matches_prism(format, decoder, record, oracle_name, prism_oracle):
    # Random bytes deliberately exercise all codec paths; overwrite half scales
    # with valid finite fp16 bit patterns so numerical comparison is meaningful.
    packed = torch.randint(0, 256, (3, 2, record), dtype=torch.uint8)
    scale = torch.tensor([0.5, 1.25, 2.0, 3.5, 0.75, 1.5], dtype=torch.float16)
    scale_bytes = scale.view(torch.uint8).reshape(3, 2, 2)
    if format == "pq2_0":
        packed[..., :2] = scale_bytes
    else:
        packed[..., 26:28] = scale_bytes
    expected = prism_dequantize(prism_oracle, oracle_name, packed)
    torch.testing.assert_close(decoder(packed, 256), expected, rtol=0, atol=0)


def test_hadamard_is_orthonormal_and_linear_uses_transformed_input(prism_oracle):
    x = torch.randn(2, 128)
    signs = torch.where(torch.arange(128) % 2 == 0, 1., -1.)
    transformed = fwht(x, 128, signs)
    torch.testing.assert_close(fwht(transformed, 128), x * signs, rtol=0, atol=2e-6)

    packed = torch.randint(0, 256, (4, 1, 34), dtype=torch.uint8)
    packed[..., :2] = torch.tensor([1.0], dtype=torch.float16).view(torch.uint8)
    linear = BonsaiLinear(packed, 128, "pq2_0", 128, signs=signs)
    oracle_weight = prism_dequantize(prism_oracle, "dequantize_row_pq2_0", packed)
    torch.testing.assert_close(linear(x), transformed @ oracle_weight.T, rtol=0, atol=2e-6)


def test_flat_gguf_rows_are_accepted():
    packed = torch.zeros((2, 34), dtype=torch.uint8)
    packed[:, :2] = torch.tensor([1.0], dtype=torch.float16).view(torch.uint8)
    assert dequantize_pq2_0(packed, 128).shape == (2, 128)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires Intel XPU")
def test_xpu_reference_matches_cpu():
    packed = torch.randint(0, 256, (4, 1, 28), dtype=torch.uint8)
    packed[..., 26:28] = torch.tensor([1.0], dtype=torch.float16).view(torch.uint8)
    x = torch.randn(3, 128)
    cpu = BonsaiLinear(packed, 128, "ptq1_0", 128)(x)
    xpu = BonsaiLinear(packed.xpu(), 128, "ptq1_0", 128)(x.xpu()).cpu()
    torch.testing.assert_close(xpu, cpu, rtol=1e-4, atol=1e-4)
