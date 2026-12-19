# Portions adapted from mamba_ssm/modules/mamba2.py, https://github.com/state-spaces/mamba (v2.3.2.post1),
# Copyright (c) 2024 Tri Dao, Albert Gu, Apache License 2.0 (LICENSES/Apache-2.0-mamba.txt).
# Changes: the causal convolution is replaced by channel-wise local attention; forward() is
# restructured, a padding mask is added, and inference caching and tensor parallelism are removed.
"""AttentiveMamba2: the official CUDA Mamba2 with its causal conv replaced by local attention.

Subclassing ``mamba_ssm.Mamba2`` means in_proj, dt/A/D parameterisation and initialisation, the
SSD kernels, the gated RMSNorm and out_proj are the official objects, not copies. Only the local
mixer between in_proj and the (x, B, C) split changes (paper Fig. 1):

    u -> in_proj -> [z | xBC | dt]
                         xBC -> local attention (Eqs. 4-5) -> SiLU -> split x, B, C -> SSD -> ...
"""

from __future__ import annotations

import torch
from einops import rearrange
from mamba_ssm.modules.mamba2 import Mamba2 as OfficialMamba2
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined
from torch.nn import functional as F

from .attention import ChannelWiseLocalAttention


class AttentiveMamba2(OfficialMamba2):
    """
    window: attention window w (Eq. 5).
    d_conv: Q/K/V kernel width. None (default) ties it to ``window``, as Eq. (4) does.
    post_activation: "silu" keeps the SiLU Mamba2 applies after its conv; None removes it.
        The paper does not say which it uses (docs/PAPER_ANALYSIS.md, ambiguity A1).
    use_mem_eff_path: True runs the official fused scan+gate+norm+out_proj kernel; the conv
        inside it is given an identity kernel so it only applies the activation. False uses the
        separate official ops.
    """

    _identity_conv: torch.Tensor

    def __init__(
        self,
        d_model,
        d_state=64,
        d_conv=None,
        expand=2,
        window=4,
        headdim=64,
        post_activation: str | None = "silu",
        qkv_bias=False,
        attn_backend="auto",
        use_mem_eff_path=True,
        device=None,
        dtype=None,
        **official_kwargs,
    ):
        if post_activation not in ("silu", None):
            raise ValueError("post_activation must be 'silu' or None")
        if official_kwargs.get("process_group") is not None or official_kwargs.get("d_ssm") is not None:
            raise NotImplementedError("tensor parallelism and d_ssm are not supported")
        super().__init__(
            d_model,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            use_mem_eff_path=use_mem_eff_path,
            device=device,
            dtype=dtype,
            **official_kwargs,
        )
        conv_dim = self.conv1d.in_channels
        del self.conv1d
        self.local_attn = ChannelWiseLocalAttention(conv_dim, window, d_conv, qkv_bias, attn_backend, device, dtype)
        self.window, self.d_conv = window, self.local_attn.qkv.kernel_size
        self.post_activation = post_activation
        identity = torch.zeros(conv_dim, 2, device=device, dtype=torch.float32)
        identity[:, -1] = 1.0
        self.register_buffer("_identity_conv", identity, persistent=False)

    def forward(self, hidden_states, padding_mask=None):  # pyright: ignore[reportIncompatibleMethodOverride]
        """hidden_states: (B, T, d_model). padding_mask: (B, T), True on *right* padding.

        The block is causal, so right padding cannot influence valid frames; the mask only
        zeroes padded inputs and outputs.
        """
        if padding_mask is not None:
            hidden_states = hidden_states.masked_fill(padding_mask[..., None], 0)
        z, xBC, dt = self.in_proj(hidden_states).split([self.d_ssm, self._identity_conv.shape[0], self.nheads], -1)
        xBC = self.local_attn(xBC)
        A = -torch.exp(self.A_log.float())
        D = rearrange(self.D, "(h p) -> h p", p=self.headdim) if self.D_has_hdim else self.D
        limit = {} if self.dt_limit == (0.0, float("inf")) else {"dt_limit": self.dt_limit}
        if self.use_mem_eff_path:
            out = mamba_split_conv1d_scan_combined(
                torch.cat([z, xBC, dt], -1),
                self._identity_conv,
                None,
                self.dt_bias,
                A,
                D=D,
                chunk_size=self.chunk_size,
                activation=self.post_activation,  # pyright: ignore[reportArgumentType]  # None is supported
                rmsnorm_weight=self.norm.weight if self.rmsnorm else None,
                rmsnorm_eps=self.norm.eps if self.rmsnorm else 1e-6,
                outproj_weight=self.out_proj.weight,
                outproj_bias=self.out_proj.bias,
                headdim=None if self.D_has_hdim else self.headdim,
                ngroups=self.ngroups,
                norm_before_gate=self.norm_before_gate,
                **limit,
            )
        else:
            if self.post_activation == "silu":
                xBC = F.silu(xBC)
            gs = self.ngroups * self.d_state
            x, B, C = xBC.split([self.d_ssm, gs, gs], -1)
            y = mamba_chunk_scan_combined(
                rearrange(x, "b l (h p) -> b l h p", p=self.headdim),
                dt,
                A,
                rearrange(B, "b l (g n) -> b l g n", g=self.ngroups),
                rearrange(C, "b l (g n) -> b l g n", g=self.ngroups),
                chunk_size=self.chunk_size,
                D=D,
                z=None if self.rmsnorm else rearrange(z, "b l (h p) -> b l h p", p=self.headdim),
                dt_bias=self.dt_bias,
                dt_softplus=True,
                **limit,
            )
            y = rearrange(y, "b l h p -> b l (h p)")
            out = self.out_proj(self.norm(y, z) if self.rmsnorm else y)
        assert out is not None  # autograd.Function.apply is typed as Optional
        return out if padding_mask is None else out.masked_fill(padding_mask[..., None], 0)

    def step(self, *args, **kwargs):
        raise NotImplementedError("streaming inference is not implemented for AttentiveMamba2")

    allocate_inference_cache = step
