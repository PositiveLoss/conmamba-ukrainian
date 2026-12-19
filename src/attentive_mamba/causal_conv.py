"""Depth-wise causal Q/K/V convolution (paper Eq. 4)."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def causal_depthwise_conv(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None):
    """x: (B, T, C); weight: (C, K) in conv1d order, i.e. weight[:, K-1] multiplies x_t.

    Eq. (4) index i (the lag) maps to weight[:, K-1-i]. Frames before t=0 are zero, the
    same convention as Mamba2's own causal convolution.
    """
    k = weight.shape[-1]
    y = F.conv1d(F.pad(x.transpose(1, 2), (k - 1, 0)), weight.unsqueeze(1), bias, groups=x.shape[-1])
    return y.transpose(1, 2)


class CausalQKVConv(nn.Module):
    """theta = {W^q, W^k, W^v}, stored as one (3, C, K) parameter.

    Eq. (4) has no bias term, so ``bias`` defaults to False.
    """

    def __init__(self, channels: int, kernel_size: int, bias: bool = False, device=None, dtype=None):
        super().__init__()
        self.channels, self.kernel_size = channels, kernel_size
        self.weight = nn.Parameter(torch.empty(3, channels, kernel_size, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(3, channels, device=device, dtype=dtype)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Identical distribution to nn.Conv1d's default for a depth-wise kernel (fan_in = K).
        bound = 1 / math.sqrt(self.kernel_size)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward_separate(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Three literal depth-wise convolutions."""
        b = self.bias if self.bias is not None else (None, None, None)
        q, k, v = (causal_depthwise_conv(x, self.weight[s], b[s]) for s in range(3))
        return q, k, v

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One grouped convolution with three outputs per channel; same maths, one kernel launch."""
        bsz, t, c = x.shape
        w = self.weight.transpose(0, 1).reshape(3 * c, 1, self.kernel_size)
        b = self.bias.transpose(0, 1).reshape(3 * c) if self.bias is not None else None
        y = F.conv1d(F.pad(x.transpose(1, 2), (self.kernel_size - 1, 0)), w, b, groups=c)
        q, k, v = y.view(bsz, c, 3, t).permute(2, 0, 3, 1).unbind(0)
        return q, k, v
