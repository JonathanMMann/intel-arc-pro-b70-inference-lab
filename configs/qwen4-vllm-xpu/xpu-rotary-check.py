"""Compare the draft indexer's 1D rotary path with explicit FP32 math."""
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.qwen4_exp.nvidia.qsa_indexer import apply_qsa_rope


if __name__ == "__main__":
    torch.manual_seed(17)
    with set_current_vllm_config(VllmConfig()):
        rope = get_rope(
            head_size=128, max_position=256,
            rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                             "partial_rotary_factor": 0.5},
            dtype=torch.bfloat16,
        ).to("xpu")
        x = torch.randn(7, 4, 128, dtype=torch.bfloat16, device="xpu")
        positions = torch.tensor([0, 1, 2, 7, 16, 63, 127], dtype=torch.long, device="xpu")
        actual = apply_qsa_rope(rope, positions, x)
        dim = rope.rotary_dim
        cos, sin = rope.cos_sin_cache[positions].float().cpu().chunk(2, dim=-1)
        before = x.float().cpu()
        left, right = before[..., :dim].chunk(2, dim=-1)
        expected = torch.cat((left * cos[:, None] - right * sin[:, None],
                              right * cos[:, None] + left * sin[:, None],
                              before[..., dim:]), dim=-1).to(torch.bfloat16)
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-2, atol=2e-2)
        print("PASS: XPU 1D draft rotary matches explicit reference; unrotated suffix preserved")
