"""Opt-in synchronized timing for isolated Bonsai XPU investigations."""
from __future__ import annotations

import os
import time
from collections import defaultdict
from pathlib import Path

import torch


_totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])


def enabled() -> bool:
    path = os.environ.get("BONSAI_PROFILE_PATH")
    # Startup/profile warmup must not be part of a request attribution trace.
    # The isolated harness creates this sentinel only after health is ready.
    return bool(path and Path(f"{path}.enable").is_file())


def measure(name: str):
    """Return a completion callback that records synchronized device time."""
    if not enabled():
        return lambda: None
    path = Path(os.environ["BONSAI_PROFILE_PATH"])
    reset = Path(f"{path}.reset")
    if reset.exists():
        _totals.clear()
        reset.unlink()
    torch.xpu.synchronize()
    start = time.perf_counter()

    def finish() -> None:
        torch.xpu.synchronize()
        total = _totals[name]
        total[0] += time.perf_counter() - start
        total[1] += 1
        with path.open("w", encoding="utf-8") as output:
            for label, (seconds, calls) in sorted(_totals.items()):
                output.write(f"{label}\t{seconds:.9f}\t{int(calls)}\n")

    return finish
