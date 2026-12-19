"""Self-attention baselines for the same encoder slot: Transformer and Conformer layers.

Transformer: Vaswani et al. 2017 encoder layer, pre-norm. Absolute sinusoidal positions (added once by
             Encoder), or optionally the Conformer's relative attention.
Conformer:   Gulati et al. 2020, half-step FFNs, Transformer-XL relative positions, BatchNorm in the conv module.
ConMamba:    the Conformer with its self-attention replaced by a bidirectional Mamba2-family mixer.
All take (x, lengths, pad) like EncoderLayer, see the whole utterance, and ignore padding at inference.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig


def sinusoids(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """(N,) positions, possibly negative -> (N, dim)."""
    freq = torch.exp(torch.arange(0, dim, 2, device=positions.device) * (-math.log(10000.0) / dim))
    angle = positions[:, None].float() * freq
    return torch.stack([angle.sin(), angle.cos()], -1).flatten(1)


class SelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, relative: bool):
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.heads, self.dropout = cfg.n_heads, cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)
        self.relative = relative
        if relative:
            self.pos = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.u = nn.Parameter(torch.zeros(cfg.n_heads, 1, cfg.d_model // cfg.n_heads))
            self.v = nn.Parameter(torch.zeros(cfg.n_heads, 1, cfg.d_model // cfg.n_heads))
            for p in (self.u, self.v):
                p._no_weight_decay = True  # pyright: ignore[reportAttributeAccessIssue]

    def relative_scores(self, q: torch.Tensor) -> torch.Tensor:
        """(B, H, T, D) queries -> (B, H, T, T); entry (t, j) is (q_t + v) . W r_{t-j} / sqrt(D)."""
        b, h, t, d = q.shape
        table = sinusoids(torch.arange(t - 1, -t, -1, device=q.device), h * d)  # offsets T-1 .. -(T-1)
        p = self.pos(table.to(self.pos.weight.dtype)).view(2 * t - 1, h, d).transpose(0, 1)
        s = (q + self.v) @ p.mT  # (B, H, T, 2T-1)
        # Row t needs columns T-1-t .. 2T-2-t: pad one column and re-read the buffer with a shifted stride.
        s = F.pad(s, (1, 0)).view(b, h, 2 * t, t)[:, :, 1:].reshape(b, h, t, 2 * t - 1)[..., :t]
        return s / math.sqrt(d)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D). pad: (B, T, 1), True on padding."""
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        blocked = pad[:, None, None, :, 0]
        p = self.dropout if self.training else 0.0
        if self.relative:
            # Content and position scores are summed before softmax; in bf16 that sum is too coarse once they grow.
            with torch.autocast(x.device.type, enabled=False):
                dtype = self.u.dtype
                q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
                mask = self.relative_scores(q).masked_fill(blocked, float("-inf"))
                y = F.scaled_dot_product_attention(q + self.u, k, v, attn_mask=mask, dropout_p=p)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=~blocked, dropout_p=p)
        return self.out(y.transpose(1, 2).reshape(b, t, c))


def feed_forward(cfg: ModelConfig, activation: nn.Module) -> nn.Sequential:
    if not cfg.ffn_mult:
        raise ValueError(f"{cfg.architecture} needs model.ffn_mult > 0")
    return nn.Sequential(
        nn.LayerNorm(cfg.d_model),
        nn.Linear(cfg.d_model, cfg.ffn_mult * cfg.d_model),
        activation,
        nn.Dropout(cfg.dropout),
        nn.Linear(cfg.ffn_mult * cfg.d_model, cfg.d_model),
        nn.Dropout(cfg.dropout),
    )


class TransformerLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.d_model)
        if cfg.positions not in ("absolute", "relative"):
            raise ValueError("model.positions must be absolute or relative")
        self.attn = SelfAttention(cfg, relative=cfg.positions == "relative")
        self.dropout = nn.Dropout(cfg.dropout)
        self.ffn = feed_forward(cfg, nn.ReLU())

    def forward(self, x, lengths, pad):
        x = x + self.dropout(self.attn(self.norm(x), pad))
        return (x + self.ffn(x)).masked_fill(pad, 0)


class ConvModule(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.conv_kernel % 2 == 0:
            raise ValueError("conv_kernel must be odd")
        d = cfg.d_model
        self.norm = nn.LayerNorm(d)
        self.expand = nn.Linear(d, 2 * d)
        # No bias: BatchNorm cancels it, so its gradient is pure rounding noise, which Adam turns into full steps.
        # Kept off for LayerNorm too, whose own shift follows the conv.
        self.depthwise = nn.Conv1d(d, d, cfg.conv_kernel, padding=cfg.conv_kernel // 2, groups=d, bias=False)
        if cfg.conv_norm not in ("batchnorm", "layernorm"):
            raise ValueError(f"conv_norm must be batchnorm or layernorm, not {cfg.conv_norm}")
        self.batch_norm = nn.BatchNorm1d(d) if cfg.conv_norm == "batchnorm" else None
        self.layer_norm = nn.LayerNorm(d) if cfg.conv_norm == "layernorm" else None
        self.project = nn.Linear(d, d)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, pad):
        x = F.glu(self.expand(self.norm(x)), dim=-1).masked_fill(pad, 0)
        x = self.depthwise(x.mT)
        x = self.batch_norm(x).mT if self.batch_norm is not None else self.layer_norm(x.mT)  # type: ignore[misc]
        x = F.silu(x)
        return self.dropout(self.project(x))


class BidirectionalMixer(nn.Module):
    """One Mamba2-family mixer run forward and on the reversed sequence, outputs added ("shared" mode)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        from dataclasses import replace

        from .encoder import build_mixer

        self.mixer = build_mixer(replace(cfg, architecture=cfg.conformer_mixer))

    def forward(self, x, lengths, pad):
        from .encoder import reverse_valid

        x = x.masked_fill(pad, 0)
        f, b = self.mixer(torch.cat([x, reverse_valid(x, lengths)])).chunk(2)
        return f + reverse_valid(b, lengths)


class ConformerLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ffn_in, self.ffn_out = feed_forward(cfg, nn.SiLU()), feed_forward(cfg, nn.SiLU())
        self.norm = nn.LayerNorm(cfg.d_model)
        if cfg.conformer_mixer == "attention":
            self.attn = SelfAttention(cfg, relative=True)
        elif cfg.conformer_mixer in ("attentive_mamba", "mamba2"):
            self.attn = BidirectionalMixer(cfg)
        else:
            raise ValueError("model.conformer_mixer must be attention, attentive_mamba or mamba2")
        self.dropout = nn.Dropout(cfg.dropout)
        self.conv = ConvModule(cfg)
        self.norm_out = nn.LayerNorm(cfg.d_model)

    def forward(self, x, lengths, pad):
        x = x + 0.5 * self.ffn_in(x)
        h = self.norm(x)
        h = self.attn(h, lengths, pad) if isinstance(self.attn, BidirectionalMixer) else self.attn(h, pad)
        x = x + self.dropout(h)
        x = x + self.conv(x, pad)
        return self.norm_out(x + 0.5 * self.ffn_out(x)).masked_fill(pad, 0)
