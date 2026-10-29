"""Optional native PQ2_0 XPU operator loader."""

from __future__ import annotations

from pathlib import Path

import torch

_native_pq2_available: bool | None = None


def load_pq2_operator() -> bool:
    """Load once at module initialization, never from a model forward."""
    global _native_pq2_available
    if _native_pq2_available is not None:
        return _native_pq2_available
    if hasattr(torch.ops, "bonsai_xpu") and hasattr(torch.ops.bonsai_xpu, "pq2_linear"):
        _native_pq2_available = True
        return True
    library = Path(__file__).parent / "build/bonsai_pq2_xpu/bonsai_pq2_xpu.so"
    if not library.is_file():
        _native_pq2_available = False
        return False
    torch.ops.load_library(str(library))
    _native_pq2_available = hasattr(torch.ops.bonsai_xpu, "pq2_linear")
    return _native_pq2_available
