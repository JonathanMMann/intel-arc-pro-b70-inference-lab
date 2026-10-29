# RTX 3080 current hardware probe — 2026-10-29

This is a fresh hardware observation, not evidence for the historical Bonsai benchmark records.

- GPU: NVIDIA GeForce RTX 3080
- physical framebuffer: 10,240 MiB
- driver: 610.57.04
- maximum PCIe capability reported by the driver: Gen3 x16
- negotiated link during a separate 512-token Bonsai control request: Gen3 x1
- performance state during that request: P2
- observed utilization during sampling: 90–99%

The request used the already-running local reference-control server. The historical llama.cpp artifacts report 9,874 MiB usable VRAM but do not preserve an under-load PCIe link capture. Consequently, this fresh capture does not make the historical RTX records comparison-eligible and supports no cross-GPU conclusion.

Commands used through the existing container-visible NVIDIA runtime were equivalent to:

```text
nvidia-smi --query-gpu=name,memory.total,driver_version,pstate,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,utilization.gpu --format=csv,noheader
```
