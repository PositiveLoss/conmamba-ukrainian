"""Causal convolutional channel-wise local attention (paper Eqs. 4-5).

u_t = sum_{j=t-w+1..t} softmax_j(q_t . k_j / sqrt(C)) v_j

One scalar score per (t, j): the dot product runs over all C channels; the softmax runs over
the w time steps of the window. Indices j < 0 do not exist and are excluded from the softmax
(they are NOT zero-valued tokens that receive probability mass).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .causal_conv import CausalQKVConv

BACKENDS = ("auto", "reference", "unfold", "offset", "sdpa", "triton")


def local_attention_reference(q, k, v, window: int):
    """Literal double loop over Eq. (5). Slow; the correctness oracle."""
    t_max, c = q.shape[1], q.shape[2]
    out = []
    for t in range(t_max):
        lo = max(0, t - window + 1)
        score = torch.stack([(q[:, t] * k[:, j]).sum(-1) for j in range(lo, t + 1)], -1) / math.sqrt(c)
        a = torch.exp(score - score.amax(-1, keepdim=True))
        a = a / a.sum(-1, keepdim=True)
        out.append(sum(a[:, j - lo, None] * v[:, j] for j in range(lo, t + 1)))
    return torch.stack(out, 1)


def _score_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def local_attention_unfold(q, k, v, window: int):
    """Materialise (B, T, W, C) windows (the starter implementation's layout)."""
    _, t, c = q.shape
    kw = F.pad(k, (0, 0, window - 1, 0)).unfold(1, window, 1)  # B,T,C,W; last index = current
    vw = F.pad(v, (0, 0, window - 1, 0)).unfold(1, window, 1)
    with torch.autocast(q.device.type, enabled=False):
        dt = _score_dtype(q)
        s = torch.einsum("btc,btcw->btw", q.to(dt), kw.to(dt)) / math.sqrt(c)
        lag = torch.arange(window - 1, -1, -1, device=q.device)
        s = s.masked_fill(lag > torch.arange(t, device=q.device)[:, None], -torch.inf)
        return torch.einsum("btw,btcw->btc", s.softmax(-1), vw.to(dt)).to(v.dtype)


def local_attention_offset(q, k, v, window: int):
    """Iterate over the w lags using views only; never materialises windows."""
    _, t, c = q.shape
    with torch.autocast(q.device.type, enabled=False):
        dt = _score_dtype(q)
        scores = []
        for lag in range(min(window, t)):
            s = (q[:, lag:].to(dt) * k[:, : t - lag].to(dt)).sum(-1)
            scores.append(F.pad(s, (lag, 0), value=-torch.inf))
        a = (torch.stack(scores, -1) / math.sqrt(c)).softmax(-1)
        out = a[..., :1] * v.to(dt)
        for lag in range(1, len(scores)):
            out = out + F.pad(a[:, lag:, lag, None] * v[:, : t - lag].to(dt), (0, 0, lag, 0))
        return out.to(v.dtype)


def local_attention_sdpa(q, k, v, window: int):
    """PyTorch SDPA, one head of size C (its scale is 1/sqrt(C), as in Eq. 5), banded mask.

    Exact, but O(T^2) in scores. FlashAttention kernels do not accept an arbitrary mask.
    """
    t = q.shape[1]
    i = torch.arange(t, device=q.device)
    d = i[:, None] - i[None, :]
    mask = (d >= 0) & (d < window)
    return F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], attn_mask=mask)[:, 0]


_QKV_FNS = {
    "reference": local_attention_reference,
    "unfold": local_attention_unfold,
    "offset": local_attention_offset,
    "sdpa": local_attention_sdpa,
}


class ChannelWiseLocalAttention(nn.Module):
    """(B, T, C) -> (B, T, C).

    window: w in Eq. (5). kernel_size: conv width; None ties it to ``window`` as Eq. (4) does.
    backend: "auto" = fused Triton kernel on CUDA, "offset" elsewhere.
    """

    def __init__(
        self,
        channels: int,
        window: int = 4,
        kernel_size: int | None = None,
        bias: bool = False,
        backend: str = "auto",
        device=None,
        dtype=None,
    ):
        super().__init__()
        if channels <= 0 or window <= 0:
            raise ValueError("channels and window must be positive")
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.channels, self.window, self.backend = channels, window, backend
        self.qkv = CausalQKVConv(channels, window if kernel_size is None else kernel_size, bias, device, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.channels:
            raise ValueError(f"Expected (batch, time, {self.channels}), got {tuple(x.shape)}")
        backend = self.backend
        if backend == "auto":
            fusable = x.is_cuda and self.qkv.bias is None and x.dtype != torch.float64
            backend = "triton" if fusable else "offset"
        if backend == "triton":
            from .triton_attention import fused_local_attention

            if self.qkv.bias is not None:
                raise ValueError("the triton backend implements Eq. (4), which has no bias")
            return fused_local_attention(x, self.qkv.weight, self.window)
        if backend == "reference":
            return local_attention_reference(*self.qkv.forward_separate(x), self.window)
        return _QKV_FNS[backend](*self.qkv(x), self.window)

    def extra_repr(self) -> str:
        return f"channels={self.channels}, window={self.window}, backend={self.backend}"
