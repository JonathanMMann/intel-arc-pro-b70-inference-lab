import importlib.util

import pytest


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None, reason="requires vLLM runtime"
)


def test_out_of_tree_loader_and_quantization_are_registered():
    import bonsai_vllm.vllm_plugin  # noqa: F401
    from vllm.config.load import LoadConfig
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.model_executor.model_loader import get_model_loader

    assert get_quantization_config("bonsai").__name__ == "BonsaiConfig"
    assert type(get_model_loader(LoadConfig(load_format="bonsai_gguf"))).__name__ == (
        "BonsaiGGUFModelLoader"
    )
