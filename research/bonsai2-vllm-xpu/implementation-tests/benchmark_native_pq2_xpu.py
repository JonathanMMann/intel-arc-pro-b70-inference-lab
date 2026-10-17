"""Reproducible microbenchmark for the packed PQ2_0 XPU operator.

Run only in the isolated oneAPI development image, for example:

  BONSAI_NATIVE_PQ2_TEST=1 python tests/benchmark_native_pq2_xpu.py
"""
from __future__ import annotations

import time
import os
import argparse

import torch

from bonsai_vllm.reference import dequantize_pq2_0
from tests.test_native_pq2_xpu import _load_native, _pack_pq2


def _elapsed_ms(fn, iterations: int = 10) -> float:
    for _ in range(3):
        fn()
    torch.xpu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.xpu.synchronize()
    return (time.perf_counter() - start) * 1_000 / iterations


def _interleaved_decode_ab(k: int, n: int, output_head: bool = False) -> None:
    """Compare default and opt-in FP32 decode without clock-order bias."""
    if output_head:
        packed = torch.zeros((n, (k // 128) * 34), dtype=torch.uint8,
                             device="xpu")
        packed[:, 1::34] = 0x3C
    else:
        packed = _pack_pq2(torch.randn(n, k)).to("xpu")
    activation = torch.randn(1, k, dtype=torch.float32, device="xpu")
    def run(vec4: bool) -> torch.Tensor:
        if vec4:
            os.environ["BONSAI_PQ2_DECODE_VEC4"] = "1"
        else:
            os.environ.pop("BONSAI_PQ2_DECODE_VEC4", None)
        return torch.ops.bonsai_xpu.pq2_linear(activation, packed)

    # Verify that timing a candidate never substitutes for numerical parity.
    control, candidate = run(False), run(True)
    torch.xpu.synchronize()
    assert torch.equal(control, candidate), (control - candidate).abs().max()
    samples = [[], []]
    for index in range(24):
        variant = index & 1
        start = time.perf_counter()
        run(bool(variant))
        torch.xpu.synchronize()
        samples[variant].append((time.perf_counter() - start) * 1_000)
    print(f"fp32_decode_ab, N={n}, K={k}, "
          f"u16_ms={sum(samples[0]) / len(samples[0]):.3f}, "
          f"vec4_ms={sum(samples[1]) / len(samples[1]):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-head", action="store_true")
    parser.add_argument("--fp32-decode-ab", action="store_true")
    args = parser.parse_args()
    os.environ["BONSAI_PQ2_DPAS_PREFILL"] = "1"
    _load_native()
    torch.manual_seed(7)
    if args.fp32_decode_ab:
        _interleaved_decode_ab(5_120, 34_816)
        _interleaved_decode_ab(17_408, 5_120)
        _interleaved_decode_ab(5_120, 248_320, output_head=True)
        return
    if args.output_head:
        # 248320 x 5120 in the exact PQ2 on-device row layout: 40 records per
        # row, each with FP16 scale 1.0 and zero codes.  This measures packed
        # traversal/allocation without constructing an FP32 head.
        k, n = 5_120, 248_320
        packed = torch.zeros((n, (k // 128) * 34), dtype=torch.uint8, device="xpu")
        packed[:, 1::34] = 0x3C  # little-endian FP16 1.0 scale
        activation = torch.randn(1, k, dtype=torch.bfloat16, device="xpu")
        torch.xpu.reset_peak_memory_stats()
        native_ms = _elapsed_ms(
            lambda: torch.ops.bonsai_xpu.pq2_linear(activation, packed), iterations=5)
        print("M, N, K, native_ms, output_bytes, peak_bytes")
        print(f"1, {n}, {k}, {native_ms:.3f}, {n * 2}, {torch.xpu.max_memory_allocated()}")
        return
    k, n = 5_120, 5_120
    packed = _pack_pq2(torch.randn(n, k)).to("xpu")
    print("M, native_ms, reference_ms, native_peak_bytes, reference_peak_bytes")
    for m in (1, 128, 512, 2048):
        activation = torch.randn(m, k, dtype=torch.bfloat16, device="xpu")
        torch.xpu.reset_peak_memory_stats()
        native_ms = _elapsed_ms(lambda: torch.ops.bonsai_xpu.pq2_linear(activation, packed))
        native_peak = torch.xpu.max_memory_allocated()
        torch.xpu.reset_peak_memory_stats()
        reference_ms = _elapsed_ms(
            lambda: activation.float() @ dequantize_pq2_0(packed, k).T)
        reference_peak = torch.xpu.max_memory_allocated()
        print(f"{m}, {native_ms:.3f}, {reference_ms:.3f}, {native_peak}, {reference_peak}")


if __name__ == "__main__":
    main()
