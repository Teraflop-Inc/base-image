"""SwiGLU activation, silu(gate) * up, as in Qwen3 / Llama MLPs (intermediate 12288, bf16)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

# Shapes from Qwen/Qwen3-8B config.json: intermediate_size 12288, torch_dtype bfloat16.
# The input is the fused gate_up projection output, [tokens, 2 * intermediate], as in vLLM's
# SiluAndMul. Change these to match the model you care about.
INTERMEDIATE = 12288
TOKENS = 4096
PRECISION = torch.bfloat16


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up


def get_inputs():
    return [torch.randn(TOKENS, 2 * INTERMEDIATE)]


def get_init_inputs():
    return []
