"""Executed inside the selected container; never allocates model weights."""
import json
import sys
from importlib.metadata import version

import torch
from vllm.model_executor.models import ModelRegistry

architecture = sys.argv[1]
print(json.dumps({
    "vllm": version("vllm"), "torch": torch.__version__,
    "devices": [torch.xpu.get_device_name(i) for i in range(torch.xpu.device_count())],
    "requested_architecture": architecture,
    "registered_qwen4_architectures": sorted(a for a in ModelRegistry.get_supported_archs() if "Qwen4" in a),
}), flush=True)
if not torch.xpu.device_count():
    raise SystemExit("BLOCKED: no Intel XPU visible")
entry = ModelRegistry.models.get(architecture)
if entry is None:
    # Diagnose the architectural predecessor too, but never substitute its
    # class/config for the production Qwen4 checkpoint.
    predecessor = ModelRegistry.models.get("Qwen4ExpForConditionalGeneration")
    if predecessor is not None:
        try:
            predecessor.load_model_cls()
        except Exception as exc:
            print(f"Flash-Next family: {type(exc).__name__}: {exc}", flush=True)
    raise SystemExit(f"BLOCKED: {architecture} is not registered in this image")
entry.load_model_cls()  # Triggers the platform gate and dependency imports.
print("Architecture import passed. Weight loading, kernels and correctness still require validation.", flush=True)
