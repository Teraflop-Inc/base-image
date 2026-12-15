"""Linear layer, then bias, GELU and softmax fused after it (fp16, 4096 x 4096)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

TOKENS = 4096
HIDDEN = 4096
PRECISION = torch.float16


class Model(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        # nn.Linear's default init scales the weights by 1/sqrt(hidden). With unscaled randn
        # weights the softmax is nearly one-hot and fp16 rounding alone fails allclose, so a
        # correct fused kernel would be marked wrong.
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, x):
        return torch.softmax(F.gelu(self.proj(x)), dim=-1)


def get_inputs():
    return [torch.randn(TOKENS, HIDDEN)]


def get_init_inputs():
    return [HIDDEN]
