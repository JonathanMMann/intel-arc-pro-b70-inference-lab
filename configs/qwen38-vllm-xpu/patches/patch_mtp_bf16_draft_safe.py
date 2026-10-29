#!/usr/bin/env python3
"""Enable preserved BF16 MTP layers in the pinned vLLM XPU build.

Target: vLLM 0.27.2rc1.dev77+gac7509e2b
Use --check to verify compatibility without modifying anything.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

EXPECTED_VERSION = "0.27.2rc1.dev77+gac7509e2b"
MARKER = "B70_SAFE_BF16_MTP_DRAFT"

OLD = (
    "        original_quant = vllm_config.quant_config\n"
    '        if quant_config and quant_config.get_name() not in ("modelopt_fp4",):\n'
    '            hf_qc = getattr(model_config.hf_config, "quantization_config", None)\n'
    "            if isinstance(hf_qc, dict):\n"
    '                dynamic = hf_qc.get("dynamic", {})\n'
    '                if any(k.startswith("-:") and "mtp" in k for k in dynamic):\n'
    "                    vllm_config.quant_config = None\n"
)

NEW = (
    "        original_quant = vllm_config.quant_config\n"
    '        if quant_config and quant_config.get_name() not in ("modelopt_fp4",):\n'
    '            hf_qc = getattr(model_config.hf_config, "quantization_config", None)\n'
    '            if os.environ.get("B70_MTP_BF16_DRAFT") == "1":\n'
    '                print("[B70] MTP draft: using unquantized BF16 layers")\n'
    "                vllm_config.quant_config = None\n"
    "            elif isinstance(hf_qc, dict):\n"
    '                dynamic = hf_qc.get("dynamic") or {}\n'
    '                if any(k.startswith("-:") and "mtp" in k for k in dynamic):\n'
    "                    vllm_config.quant_config = None\n"
    f"        # {MARKER}\n"
)


def atomic_write(path: Path, text: str) -> None:
    mode = path.stat().st_mode
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.chmod(temporary, mode)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    try:
        installed = version("vllm")
    except PackageNotFoundError as exc:
        raise SystemExit("vLLM is not installed") from exc
    if installed != EXPECTED_VERSION and installed != f"{EXPECTED_VERSION}.xpu":
        raise SystemExit(
            f"Refusing to patch vLLM {installed}; expected {EXPECTED_VERSION} or {EXPECTED_VERSION}.xpu"
        )

    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("Cannot locate the vLLM package")
    root = Path(next(iter(spec.submodule_search_locations)))
    path = root / "model_executor/models/qwen3_5_mtp.py"
    if not path.is_file():
        raise SystemExit(f"Target file not found: {path}")

    source = path.read_text(encoding="utf-8")
    if MARKER in source:
        print(f"Already patched: {path}")
        return
    if source.count(OLD) != 1:
        raise SystemExit("Expected MTP source block was not found exactly once")

    patched = source.replace(OLD, NEW, 1)
    if "\nimport os\n" not in patched and not patched.startswith("import os\n"):
        if patched.count("import torch\n") != 1:
            raise SystemExit("Cannot safely add the required os import")
        patched = patched.replace("import torch\n", "import os\nimport torch\n", 1)
    compile(patched, str(path), "exec")

    if args.check:
        print(f"Compatible; would patch: {path}")
        return
    atomic_write(path, patched)
    print(f"Patched: {path}")


if __name__ == "__main__":
    main()
