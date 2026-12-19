"""Uni/bidirectional Mamba2-family encoder: x + dropout(mixer(norm(x))) per layer.

The Transformer and Conformer baselines replace the layers and keep everything else."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .attention_baselines import ConformerLayer, TransformerLayer, sinusoids
from .config import ModelConfig
from .frontend import lengths_to_padding_mask


def build_mixer(cfg: ModelConfig) -> nn.Module:
    common: dict[str, Any] = dict(d_state=cfg.d_state, expand=cfg.expand, headdim=cfg.headdim)
    attentive = {"attentive_mamba": True, "mamba2": False}[cfg.architecture]
    if cfg.implementation == "reference":
        from .mamba2_reference import Mamba2Reference

        return Mamba2Reference(
            cfg.d_model,
            d_conv=cfg.d_conv,
            window=cfg.attention_window,
            local_mixer="attention" if attentive else "conv",
            post_activation=cfg.post_activation if attentive else "silu",
            **common,
        )
    if attentive:
        from .mamba2 import AttentiveMamba2

        return AttentiveMamba2(
            cfg.d_model, d_conv=cfg.d_conv, window=cfg.attention_window, post_activation=cfg.post_activation, **common
        )
    from mamba_ssm import Mamba2

    return Mamba2(cfg.d_model, d_conv=cfg.d_conv or 4, **common)


def reverse_valid(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse each sequence within its own length; padding stays on the right. Self-inverse."""
    t = torch.arange(x.shape[1], device=x.device)[None]
    idx = torch.where(t < lengths[:, None], lengths[:, None] - 1 - t, t)
    return x.gather(1, idx[..., None].expand_as(x))


class EncoderLayer(nn.Module):
    """Bidirectional modes (the paper only says "bidirectional"):

    shared:    one mixer runs on x and on reversed x. Parameter count equals unidirectional,
               as Table 4 reports (18.7M -> 18.7M).
    separate:  two mixers per layer.
    alternate: one mixer per layer, direction flips every layer.
    """

    def __init__(self, cfg: ModelConfig, index: int):
        super().__init__()
        if cfg.bidirectional_mode not in ("shared", "separate", "alternate") or cfg.bidirectional_merge not in (
            "add",
            "concat",
        ):
            raise ValueError("unknown bidirectional configuration")
        norm = {"rmsnorm": nn.RMSNorm, "layernorm": nn.LayerNorm}[cfg.norm]
        self.mode = cfg.bidirectional_mode if cfg.bidirectional else "forward"
        self.backward_only = self.mode == "alternate" and index % 2 == 1
        self.norm = norm(cfg.d_model, eps=1e-5)
        self.mixer = build_mixer(cfg)
        self.mixer_bwd = build_mixer(cfg) if self.mode == "separate" else None
        both = self.mode in ("shared", "separate")
        self.merge = nn.Linear(2 * cfg.d_model, cfg.d_model) if both and cfg.bidirectional_merge == "concat" else None
        self.dropout = nn.Dropout(cfg.dropout)
        self.ffn = None
        if cfg.ffn_mult:
            self.ffn = nn.Sequential(
                norm(cfg.d_model, eps=1e-5),
                nn.Linear(cfg.d_model, cfg.ffn_mult * cfg.d_model),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.ffn_mult * cfg.d_model, cfg.d_model),
                nn.Dropout(cfg.dropout),
            )

    def mix(self, x, lengths):
        if self.mode == "forward" or (self.mode == "alternate" and not self.backward_only):
            return self.mixer(x)
        r = reverse_valid(x, lengths)
        if self.mode == "alternate":
            return reverse_valid(self.mixer(r), lengths)
        if self.mode == "shared":
            f, b = self.mixer(torch.cat([x, r])).chunk(2)
        else:
            assert self.mixer_bwd is not None
            f, b = self.mixer(x), self.mixer_bwd(r)
        b = reverse_valid(b, lengths)
        return f + b if self.merge is None else self.merge(torch.cat([f, b], -1))

    def forward(self, x, lengths, pad):
        x = x + self.dropout(self.mix(self.norm(x), lengths))
        if self.ffn is not None:
            x = x + self.ffn(x)
        return x.masked_fill(pad, 0)


def build_layer(cfg: ModelConfig, index: int) -> nn.Module:
    if cfg.architecture not in ("transformer", "conformer"):
        return EncoderLayer(cfg, index)
    if not cfg.bidirectional:
        raise ValueError(f"the {cfg.architecture} baseline is implemented for full context only")
    return TransformerLayer(cfg) if cfg.architecture == "transformer" else ConformerLayer(cfg)


class Encoder(nn.Module):
    """(B, T, d_model), (B,) lengths -> (B, T, d_model). Output at valid frames ignores padding."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.layers = nn.ModuleList(build_layer(cfg, i) for i in range(cfg.n_layers))
        self.norm = {"rmsnorm": nn.RMSNorm, "layernorm": nn.LayerNorm}[cfg.norm](cfg.d_model, eps=1e-5)
        self.dropout = nn.Dropout(cfg.dropout)
        self.grad_checkpoint = cfg.grad_checkpoint
        self.absolute_positions = cfg.architecture == "transformer" and cfg.positions == "absolute"

    def forward(self, x, lengths, inter_layer=None):
        """With inter_layer (1-based), also returns that layer's output: (out, intermediate)."""
        pad = lengths_to_padding_mask(lengths, x.shape[1])[..., None]
        if self.absolute_positions:
            x = x * x.shape[-1] ** 0.5 + sinusoids(torch.arange(x.shape[1], device=x.device), x.shape[-1]).to(x.dtype)
        x = self.dropout(x).masked_fill(pad, 0)
        inter = None
        for k, layer in enumerate(self.layers, 1):
            if self.grad_checkpoint and self.training:
                x = checkpoint(layer, x, lengths, pad, use_reentrant=False)
            else:
                x = layer(x, lengths, pad)
            if k == inter_layer:
                inter = x
        return self.norm(x) if inter_layer is None else (self.norm(x), inter)
