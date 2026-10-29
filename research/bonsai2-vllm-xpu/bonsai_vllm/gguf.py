"""Strict, read-only GGUF inspection used by the Bonsai vLLM loader.

The actual tensor upload is intentionally separate from this parser so a bad
or non-Bonsai GGUF cannot be mistaken for a supported vLLM checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BonsaiGGUFInfo:
    path: Path
    architecture: str
    file_type: int
    hadamard_block_size: int
    folded_weight_names: tuple[str, ...]
    inverse_weight_names: tuple[str, ...]
    signs_by_width: dict[int, tuple[int, ...]]


def read_bonsai_gguf(path: str | Path) -> BonsaiGGUFInfo:
    """Validate the metadata contract needed by the Phase-2 vLLM adapter."""
    try:
        from gguf import GGUFReader
    except ImportError as exc:  # pragma: no cover - environment configuration
        raise RuntimeError(
            "GGUF support requires Prism's gguf-py on PYTHONPATH; see "
            "scripts/run_bonsai_vllm_reference.sh"
        ) from exc

    model_path = Path(path).resolve()
    reader = GGUFReader(str(model_path), "r")
    fields = {field.name: field.contents() for field in reader.fields.values()}
    required = {
        "general.architecture",
        "general.file_type",
        "prism.hadamard.version",
        "prism.hadamard.block_size",
        "prism.hadamard.weight_names",
        "prism.hadamard.inverse_weight_names",
    }
    missing = required - fields.keys()
    if missing:
        raise ValueError(f"not a Bonsai 2 GGUF; missing metadata: {sorted(missing)}")
    if fields["general.architecture"] != "qwen35":
        raise ValueError("Phase 2 supports only qwen35 Bonsai GGUF files")
    if fields["general.file_type"] not in (141, 143):
        raise ValueError("expected Bonsai PQ2_0 (141) or PTQ1_0 (143) file type")
    if fields["prism.hadamard.version"] != 1:
        raise ValueError("unsupported Prism Hadamard metadata version")
    widths = fields.get("prism.hadamard.sign_widths", [])
    values = fields.get("prism.hadamard.sign_values", [])
    signs_by_width: dict[int, tuple[int, ...]] = {}
    offset = 0
    for width in widths:
        width = int(width)
        values_for_width = tuple(int(v) for v in values[offset : offset + width])
        if len(values_for_width) != width or any(v not in (-1, 1) for v in values_for_width):
            raise ValueError("invalid Prism Hadamard sign metadata")
        signs_by_width[width] = values_for_width
        offset += width
    if offset != len(values):
        raise ValueError("Prism Hadamard sign metadata has a trailing payload")
    return BonsaiGGUFInfo(
        path=model_path,
        architecture=fields["general.architecture"],
        file_type=fields["general.file_type"],
        hadamard_block_size=fields["prism.hadamard.block_size"],
        folded_weight_names=tuple(fields["prism.hadamard.weight_names"]),
        inverse_weight_names=tuple(fields["prism.hadamard.inverse_weight_names"]),
        signs_by_width=signs_by_width,
    )
