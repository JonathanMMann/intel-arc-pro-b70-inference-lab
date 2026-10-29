# Test systems

Canonical machine-readable system records are in [`data/systems.json`](../data/systems.json).

## Primary platform

The primary platform is an Intel Arc Pro B70 32 GB (`8086:e223`) in a Ryzen 7 7700X system. A fresh 2026-10-29 read-only probe recorded Manjaro Linux, kernel `6.18.49-1-MANJARO`, 32,757,821,440 bytes of system RAM, and the `xe` driver. Historical results retain their own runtime metadata because the rolling software stack changed between runs.

The available unprivileged capture did not expose negotiated PCIe generation/width. Those fields remain unknown until a trustworthy per-environment capture is retained.

## RTX 3080 reference control

Historical llama.cpp output identifies an NVIDIA GeForce RTX 3080, compute capability 8.6, with 9,874 MiB usable VRAM. A fresh container-visible `nvidia-smi` probe identifies the physical 10,240 MiB card and driver 610.57.04. During a separate fresh 512-token control request it reported P2 and negotiated PCIe Gen3 x1. This current capture is retained in [`artifacts/hardware/rtx3080-current-probe-20261029.md`](../artifacts/hardware/rtx3080-current-probe-20261029.md), but it cannot be assigned retroactively to the historical September benchmark environment.

No historical under-load PCIe generation/width capture was recovered. Therefore every RTX record remains `comparison_eligible: false`, and this repository makes no cross-GPU performance conclusion.
