import os
from pathlib import Path

import pytest

from bonsai_vllm.gguf import read_bonsai_gguf


MODEL = Path(os.environ.get(
    "BONSAI_GGUF_PATH",
    Path(__file__).resolve().parents[1] / "models" / "Ternary-Bonsai-2-27B-PQ2_0.gguf",
))


@pytest.mark.skipif(not MODEL.exists(), reason="requires isolated Bonsai 2 GGUF")
def test_bonsai_27b_gguf_contract():
    info = read_bonsai_gguf(MODEL)
    assert info.architecture == "qwen35"
    assert info.file_type == 141
    assert info.hadamard_block_size == 1024
    assert "output.weight" in info.folded_weight_names
    assert info.inverse_weight_names == ("token_embd.weight",)
