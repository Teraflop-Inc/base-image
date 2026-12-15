"""RMSNorm as in Qwen3 / Llama (hidden 4096, bf16, 4096 tokens): a memory-bound op in every layer."""
import torch
import torch.nn as nn

# Shapes from Qwen/Qwen3-8B config.json: hidden_size 4096, rms_norm_eps 1e-6, torch_dtype bfloat16.
# 4096 tokens is one prefill batch. Change these to match the model you care about.
HIDDEN = 4096
TOKENS = 4096
EPS = 1e-6
PRECISION = torch.bfloat16


class Model(nn.Module):
    def __init__(self, hidden, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(1.0 + 0.1 * torch.randn(hidden))

    def forward(self, x):
        # Same math as transformers' Qwen3RMSNorm: normalize in fp32, cast back, then scale.
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dtype)


def get_inputs():
    return [torch.randn(TOKENS, HIDDEN)]


def get_init_inputs():
    return [HIDDEN, EPS]
