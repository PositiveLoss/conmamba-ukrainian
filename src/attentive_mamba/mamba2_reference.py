# Portions adapted from mamba_ssm/modules/mamba2.py, https://github.com/state-spaces/mamba (v2.3.2.post1),
# Copyright (c) 2024 Tri Dao, Albert Gu, Apache License 2.0 (LICENSES/Apache-2.0-mamba.txt).
# Changes: rewritten in plain PyTorch with a sequential scan and a selectable local mixer; the
# parameter layout and initialisation follow the original.
"""Pure-PyTorch Mamba2 / AttentiveMamba2. No CUDA kernels, any dtype, any device.

Every step is written out from the maths; the SSM is the literal recurrence of Eq. (3)/(6)
with the official discretisation (A_bar = exp(dt*A), B_bar = dt*B, as in Mamba2.step). With
``local_mixer="conv"`` this must equal the official Mamba2, which anchors the oracle: the
attentive variant then differs from a verified baseline only in the local mixer.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .attention import ChannelWiseLocalAttention
from .causal_conv import causal_depthwise_conv


def ssd_recurrence(x, dt, A, B, C, D):
    """x: (b,l,h,p) dt: (b,l,h) A: (h,) B,C: (b,l,g,n) D: (h,) or (h,p). Sequential scan."""
    b, length, h, p = x.shape
    g, n = B.shape[2:]
    B = B.repeat_interleave(h // g, dim=2)  # b,l,h,n
    C = C.repeat_interleave(h // g, dim=2)
    D = D[:, None] if D.dim() == 1 else D
    state = x.new_zeros(b, h, p, n)
    ys = []
    for t in range(length):
        decay = torch.exp(dt[:, t] * A)[..., None, None]
        state = decay * state + (dt[:, t, :, None] * x[:, t])[..., None] * B[:, t, :, None, :]
        ys.append((state * C[:, t, :, None, :]).sum(-1) + D * x[:, t])
    return torch.stack(ys, 1)


def ssd_quadratic(x, dt, A, B, C, D):
    """ssd_recurrence in closed form, the SSD "attention" form (Mamba2 paper, Sec. 3): no loop over time, so it
    exports to ONNX with a dynamic length. y_t = sum_{s<=t} (C_t . B_s) exp(sum_{s<r<=t} dt_r A) dt_s x_s + D x_t.
    O(T^2) time and memory: ~110 MB per layer for 30 s of audio (T = 750 frames, 24 heads, both directions)."""
    length, h = x.shape[1:3]
    g = B.shape[2]
    B = B.repeat_interleave(h // g, dim=2)  # b,l,h,n
    C = C.repeat_interleave(h // g, dim=2)
    D = D[:, None] if D.dim() == 1 else D
    cs = (dt * A).cumsum(1)  # b,l,h: log of the decay accumulated up to each step
    t = torch.arange(length, device=x.device)
    causal = (t[:, None] >= t[None, :])[None, :, :, None]  # 1,t,s,1
    decay = torch.exp((cs[:, :, None] - cs[:, None]).masked_fill(~causal, -torch.inf))  # b,t,s,h
    scores = torch.einsum("bthn,bshn->btsh", C, B) * decay * dt[:, None]
    return torch.einsum("btsh,bshp->bthp", scores, x) + D * x


class _GatedRMSNorm(nn.Module):
    def __init__(self, dim, group_size, eps=1e-5, norm_before_gate=False, **kw):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, **kw))
        self.group_size, self.eps, self.norm_before_gate = group_size, eps, norm_before_gate

    def forward(self, x, z):
        if not self.norm_before_gate:
            x = x * F.silu(z)
        y = x.unflatten(-1, (-1, self.group_size))
        y = (y / torch.sqrt(y.square().mean(-1, keepdim=True) + self.eps)).flatten(-2) * self.weight
        return y * F.silu(z) if self.norm_before_gate else y


class Mamba2Reference(nn.Module):
    """State-dict compatible with mamba_ssm.Mamba2 ("conv") and AttentiveMamba2 ("attention")."""

    def __init__(
        self,
        d_model,
        d_state=64,
        d_conv: int | None = None,
        expand=2,
        window=4,
        headdim=64,
        ngroups=1,
        local_mixer="attention",
        post_activation: str | None = "silu",
        qkv_bias=False,
        A_init_range=(1, 16),
        D_has_hdim=False,
        rmsnorm=True,
        norm_before_gate=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        dt_limit=(0.0, float("inf")),
        bias=False,
        conv_bias=True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        kw: dict[str, Any] = {"device": device, "dtype": dtype}
        assert local_mixer in ("conv", "attention") and post_activation in ("silu", None)
        self.d_model, self.d_state, self.headdim, self.ngroups = d_model, d_state, headdim, ngroups
        self.d_ssm = expand * d_model
        assert self.d_ssm % headdim == 0
        self.nheads = self.d_ssm // headdim
        self.dt_limit, self.rmsnorm = dt_limit, rmsnorm
        self.D_has_hdim = D_has_hdim
        self.local_mixer, self.post_activation = local_mixer, post_activation
        self.scan = "recurrence"  # or "quadratic": the same maths without a loop over time (ONNX export)
        self.conv_dim = self.d_ssm + 2 * ngroups * d_state
        self.in_proj = nn.Linear(d_model, self.d_ssm + self.conv_dim + self.nheads, bias=bias, **kw)
        if local_mixer == "conv":
            k = d_conv or 4
            self.conv1d = nn.Conv1d(
                self.conv_dim, self.conv_dim, k, groups=self.conv_dim, padding=k - 1, bias=conv_bias, **kw
            )
        else:
            self.local_attn = ChannelWiseLocalAttention(self.conv_dim, window, d_conv, qkv_bias, "reference", **kw)
        dt = torch.exp(torch.rand(self.nheads, **kw) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=dt_init_floor)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(self.nheads, **kw).uniform_(*A_init_range).log())
        self.D = nn.Parameter(torch.ones(self.d_ssm if D_has_hdim else self.nheads, **kw))
        for p in (self.dt_bias, self.A_log, self.D):
            p._no_weight_decay = True  # pyright: ignore[reportAttributeAccessIssue]
        if rmsnorm:
            self.norm = _GatedRMSNorm(self.d_ssm, self.d_ssm // ngroups, norm_before_gate=norm_before_gate, **kw)
        self.out_proj = nn.Linear(self.d_ssm, d_model, bias=bias, **kw)

    def forward(self, hidden_states, padding_mask=None):
        if padding_mask is not None:
            hidden_states = hidden_states.masked_fill(padding_mask[..., None], 0)
        z, xBC, dt = self.in_proj(hidden_states).split([self.d_ssm, self.conv_dim, self.nheads], -1)
        if self.local_mixer == "conv":
            xBC = causal_depthwise_conv(xBC, self.conv1d.weight[:, 0], self.conv1d.bias)
        else:
            xBC = self.local_attn(xBC)
        if self.post_activation == "silu":
            xBC = F.silu(xBC)
        gs = self.ngroups * self.d_state
        x, B, C = xBC.split([self.d_ssm, gs, gs], -1)
        dt = F.softplus(dt + self.dt_bias).clamp(*self.dt_limit)
        D = self.D.unflatten(0, (self.nheads, self.headdim)) if self.D_has_hdim else self.D
        y = (ssd_quadratic if self.scan == "quadratic" else ssd_recurrence)(
            x.unflatten(-1, (self.nheads, self.headdim)),
            dt,
            -torch.exp(self.A_log),
            B.unflatten(-1, (self.ngroups, self.d_state)),
            C.unflatten(-1, (self.ngroups, self.d_state)),
            D,
        ).flatten(-2)
        y = self.norm(y, z) if self.rmsnorm else y * F.silu(z)
        out = self.out_proj(y)
        return out if padding_mask is None else out.masked_fill(padding_mask[..., None], 0)
