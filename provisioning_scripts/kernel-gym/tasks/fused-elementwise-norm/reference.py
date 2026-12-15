"""A chain of elementwise ops, layernorm and softmax (fp16): about ten memory passes in eager mode."""
import torch
import torch.nn as nn
import torch.nn.functional as F

ROWS = 16384
COLS = 4096
PRECISION = torch.float16


class Model(nn.Module):
    def __init__(self, cols):
        super().__init__()
        self.scale = nn.Parameter(torch.randn(cols))
        self.shift = nn.Parameter(torch.randn(cols))
        self.ln = nn.LayerNorm(cols)

    def forward(self, x):
        y = x * self.scale + self.shift
        y = F.gelu(y)
        y = y * torch.sigmoid(y)
        y = self.ln(y)
        y = torch.tanh(y) + 0.5 * y
        return torch.softmax(y, dim=-1)


def get_inputs():
    return [torch.randn(ROWS, COLS)]


def get_init_inputs():
    return [COLS]
