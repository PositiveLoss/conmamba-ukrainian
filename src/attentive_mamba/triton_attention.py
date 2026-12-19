"""Fused Triton forward/backward for Eqs. (4)-(5).

Autograd keeps only x (a view the SSM retains anyway) and the (B, T, W) attention weights.
Q/K/V are transient: produced, consumed, and recomputed in backward. Scores, softmax and all
accumulations are float32 whatever the input precision.
"""

# Triton types compile-time arguments as tl.constexpr although callers pass plain ints.
# pyright: reportArgumentType=false
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

BLOCK_T, BLOCK_C = 16, 64


@triton.jit
def _qkv_fwd(x, w, out, sxb, sxt, sob, sot, sos, T, C, K: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    b, pt, pc = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t = pt * BT + tl.arange(0, BT)
    c = pc * BC + tl.arange(0, BC)
    cm = c < C
    q = tl.zeros((BT, BC), tl.float32)
    k = tl.zeros((BT, BC), tl.float32)
    v = tl.zeros((BT, BC), tl.float32)
    for lag in tl.static_range(K):
        s = t - lag
        xv = tl.load(
            x + b * sxb + s[:, None] * sxt + c[None, :], mask=((s >= 0) & (s < T))[:, None] & cm[None, :], other=0.0
        ).to(tl.float32)
        wp = w + c * K + (K - 1 - lag)
        q += xv * tl.load(wp, mask=cm, other=0.0).to(tl.float32)[None, :]
        k += xv * tl.load(wp + C * K, mask=cm, other=0.0).to(tl.float32)[None, :]
        v += xv * tl.load(wp + 2 * C * K, mask=cm, other=0.0).to(tl.float32)[None, :]
    p = out + b * sob + t[:, None] * sot + c[None, :]
    m = (t < T)[:, None] & cm[None, :]
    tl.store(p, q, mask=m)
    tl.store(p + sos, k, mask=m)
    tl.store(p + 2 * sos, v, mask=m)


@triton.jit
def _attn_fwd(
    qkv, a_out, u_out, sb, st, ss, T, C, scale, W: tl.constexpr, WP: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr
):
    b, pt = tl.program_id(0), tl.program_id(1)
    t = pt * BT + tl.arange(0, BT)
    tm = t < T
    lags = tl.arange(0, WP)
    s = tl.zeros((BT, WP), tl.float32)
    base = qkv + b * sb
    for c0 in range(0, C, BC):
        c = c0 + tl.arange(0, BC)
        cm = c < C
        q = tl.load(base + t[:, None] * st + c[None, :], mask=tm[:, None] & cm[None, :], other=0.0).to(tl.float32)
        for lag in tl.static_range(W):
            j = t - lag
            k = tl.load(
                base + ss + j[:, None] * st + c[None, :], mask=((j >= 0) & tm)[:, None] & cm[None, :], other=0.0
            ).to(tl.float32)
            s += tl.where(lags[None, :] == lag, tl.sum(q * k, axis=1)[:, None], 0.0)
    valid = (lags[None, :] < W) & (lags[None, :] <= t[:, None])
    s = tl.where(valid, s * scale, float("-inf"))
    e = tl.exp(s - tl.max(s, axis=1)[:, None])
    a = e / tl.sum(e, axis=1)[:, None]
    tl.store(a_out + (b * T + t[:, None]) * W + lags[None, :], a, mask=tm[:, None] & (lags[None, :] < W))
    for c0 in range(0, C, BC):
        c = c0 + tl.arange(0, BC)
        cm = c < C
        u = tl.zeros((BT, BC), tl.float32)
        for lag in tl.static_range(W):
            j = t - lag
            v = tl.load(
                base + 2 * ss + j[:, None] * st + c[None, :], mask=((j >= 0) & tm)[:, None] & cm[None, :], other=0.0
            ).to(tl.float32)
            u += v * tl.sum(tl.where(lags[None, :] == lag, a, 0.0), axis=1)[:, None]
        tl.store(u_out + b * sb + t[:, None] * st + c[None, :], u, mask=tm[:, None] & cm[None, :])


@triton.jit
def _attn_bwd_scores(
    g,
    qkv,
    a_in,
    ds_out,
    sgb,
    sgt,
    sb,
    st,
    ss,
    T,
    C,
    scale,
    W: tl.constexpr,
    WP: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """ds = d loss / d (q_t . k_j), i.e. the softmax Jacobian applied to <g_t, v_j>, times scale."""
    b, pt = tl.program_id(0), tl.program_id(1)
    t = pt * BT + tl.arange(0, BT)
    tm = t < T
    lags = tl.arange(0, WP)
    da = tl.zeros((BT, WP), tl.float32)
    for c0 in range(0, C, BC):
        c = c0 + tl.arange(0, BC)
        cm = c < C
        gv = tl.load(g + b * sgb + t[:, None] * sgt + c[None, :], mask=tm[:, None] & cm[None, :], other=0.0).to(
            tl.float32
        )
        for lag in tl.static_range(W):
            j = t - lag
            v = tl.load(
                qkv + b * sb + 2 * ss + j[:, None] * st + c[None, :],
                mask=((j >= 0) & tm)[:, None] & cm[None, :],
                other=0.0,
            ).to(tl.float32)
            da += tl.where(lags[None, :] == lag, tl.sum(gv * v, axis=1)[:, None], 0.0)
    p = (b * T + t[:, None]) * W + lags[None, :]
    m = tm[:, None] & (lags[None, :] < W)
    a = tl.load(a_in + p, mask=m, other=0.0)
    ds = a * (da - tl.sum(a * da, axis=1)[:, None]) * scale
    tl.store(ds_out + p, ds, mask=m)


@triton.jit
def _attn_bwd_qkv(
    g, qkv, a_in, ds_in, out, sgb, sgt, sb, st, ss, T, C, W: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr
):
    b, pt, pc = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t = pt * BT + tl.arange(0, BT)
    c = pc * BC + tl.arange(0, BC)
    cm = c < C
    tm = t < T
    dq = tl.zeros((BT, BC), tl.float32)
    dk = tl.zeros((BT, BC), tl.float32)
    dv = tl.zeros((BT, BC), tl.float32)
    base = qkv + b * sb
    for lag in tl.static_range(W):
        j = t - lag
        m = (j >= 0) & tm
        ds = tl.load(ds_in + (b * T + t) * W + lag, mask=m, other=0.0)
        dq += ds[:, None] * tl.load(
            base + ss + j[:, None] * st + c[None, :], mask=m[:, None] & cm[None, :], other=0.0
        ).to(tl.float32)
        f = t + lag
        m = f < T
        ds = tl.load(ds_in + (b * T + f) * W + lag, mask=m, other=0.0)
        a = tl.load(a_in + (b * T + f) * W + lag, mask=m, other=0.0)
        dk += ds[:, None] * tl.load(base + f[:, None] * st + c[None, :], mask=m[:, None] & cm[None, :], other=0.0).to(
            tl.float32
        )
        dv += a[:, None] * tl.load(
            g + b * sgb + f[:, None] * sgt + c[None, :], mask=m[:, None] & cm[None, :], other=0.0
        ).to(tl.float32)
    p = out + b * sb + t[:, None] * st + c[None, :]
    m2 = tm[:, None] & cm[None, :]
    tl.store(p, dq, mask=m2)
    tl.store(p + ss, dk, mask=m2)
    tl.store(p + 2 * ss, dv, mask=m2)


@triton.jit
def _qkv_bwd(
    x,
    w,
    d,
    dx_out,
    dw_out,
    sxb,
    sxt,
    sb,
    st,
    ss,
    T,
    C,
    K: tl.constexpr,
    KP: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """One program per (batch, channel block); dw is accumulated over time, summed over batch later."""
    b, pc = tl.program_id(0), tl.program_id(1)
    c = pc * BC + tl.arange(0, BC)
    cm = c < C
    lags = tl.arange(0, KP)
    dwq = tl.zeros((BC, KP), tl.float32)
    dwk = tl.zeros((BC, KP), tl.float32)
    dwv = tl.zeros((BC, KP), tl.float32)
    for t0 in range(0, T, BT):
        t = t0 + tl.arange(0, BT)
        tm = t < T
        dx = tl.zeros((BT, BC), tl.float32)
        base = d + b * sb + t[:, None] * st + c[None, :]
        m0 = tm[:, None] & cm[None, :]
        dq0 = tl.load(base, mask=m0, other=0.0).to(tl.float32)
        dk0 = tl.load(base + ss, mask=m0, other=0.0).to(tl.float32)
        dv0 = tl.load(base + 2 * ss, mask=m0, other=0.0).to(tl.float32)
        for lag in tl.static_range(K):
            f = t + lag
            mf = (f < T)[:, None] & cm[None, :]
            pf = d + b * sb + f[:, None] * st + c[None, :]
            wp = w + c * K + (K - 1 - lag)
            dx += (
                tl.load(pf, mask=mf, other=0.0).to(tl.float32) * tl.load(wp, mask=cm, other=0.0).to(tl.float32)[None, :]
            )
            dx += (
                tl.load(pf + ss, mask=mf, other=0.0).to(tl.float32)
                * tl.load(wp + C * K, mask=cm, other=0.0).to(tl.float32)[None, :]
            )
            dx += (
                tl.load(pf + 2 * ss, mask=mf, other=0.0).to(tl.float32)
                * tl.load(wp + 2 * C * K, mask=cm, other=0.0).to(tl.float32)[None, :]
            )
            s = t - lag
            xv = tl.load(
                x + b * sxb + s[:, None] * sxt + c[None, :], mask=((s >= 0) & tm)[:, None] & cm[None, :], other=0.0
            ).to(tl.float32)
            hit = lags[None, :] == (K - 1 - lag)
            dwq += tl.where(hit, tl.sum(dq0 * xv, axis=0)[:, None], 0.0)
            dwk += tl.where(hit, tl.sum(dk0 * xv, axis=0)[:, None], 0.0)
            dwv += tl.where(hit, tl.sum(dv0 * xv, axis=0)[:, None], 0.0)
        tl.store(dx_out + b * sb + t[:, None] * st + c[None, :], dx, mask=m0)
    p = dw_out + b * 3 * C * K + c[:, None] * K + lags[None, :]
    m = cm[:, None] & (lags[None, :] < K)
    tl.store(p, dwq, mask=m)
    tl.store(p + C * K, dwk, mask=m)
    tl.store(p + 2 * C * K, dwv, mask=m)


def _pow2(n):
    return 1 << (n - 1).bit_length()


def _qkv(x, w):
    b, t, c = x.shape
    out = torch.empty(3, b, t, c, device=x.device, dtype=x.dtype)
    grid = (b, triton.cdiv(t, BLOCK_T), triton.cdiv(c, BLOCK_C))
    _qkv_fwd[grid](
        x, w, out, x.stride(0), x.stride(1), t * c, c, b * t * c, t, c, K=w.shape[-1], BT=BLOCK_T, BC=BLOCK_C
    )
    return out


class _FusedLocalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, window):
        b, t, c = x.shape
        w = weight.contiguous()
        qkv = _qkv(x, w)
        a = torch.empty(b, t, window, device=x.device, dtype=torch.float32)
        u = torch.empty(b, t, c, device=x.device, dtype=x.dtype)
        _attn_fwd[(b, triton.cdiv(t, BLOCK_T))](
            qkv, a, u, t * c, c, b * t * c, t, c, 1 / math.sqrt(c), W=window, WP=_pow2(window), BT=BLOCK_T, BC=BLOCK_C
        )
        ctx.save_for_backward(x, w, a)
        ctx.window = window
        return u

    @staticmethod
    @once_differentiable
    def backward(ctx, g):  # pyright: ignore[reportIncompatibleMethodOverride]
        x, w, a = ctx.saved_tensors
        window, k = ctx.window, w.shape[-1]
        b, t, c = x.shape
        qkv = _qkv(x, w)
        ds = torch.empty_like(a)
        sb, st, ss = t * c, c, b * t * c
        gt, gc = triton.cdiv(t, BLOCK_T), triton.cdiv(c, BLOCK_C)
        _attn_bwd_scores[(b, gt)](
            g,
            qkv,
            a,
            ds,
            g.stride(0),
            g.stride(1),
            sb,
            st,
            ss,
            t,
            c,
            1 / math.sqrt(c),
            W=window,
            WP=_pow2(window),
            BT=BLOCK_T,
            BC=BLOCK_C,
        )
        d = torch.empty_like(qkv)
        _attn_bwd_qkv[(b, gt, gc)](
            g, qkv, a, ds, d, g.stride(0), g.stride(1), sb, st, ss, t, c, W=window, BT=BLOCK_T, BC=BLOCK_C
        )
        del qkv
        dx = torch.empty(b, t, c, device=x.device, dtype=x.dtype)
        dw = torch.empty(b, 3, c, k, device=x.device, dtype=torch.float32)
        _qkv_bwd[(b, gc)](
            x, w, d, dx, dw, x.stride(0), x.stride(1), sb, st, ss, t, c, K=k, KP=_pow2(k), BT=BLOCK_T, BC=BLOCK_C
        )
        return dx, dw.sum(0).to(w.dtype), None


def fused_local_attention(x: torch.Tensor, weight: torch.Tensor, window: int) -> torch.Tensor:
    """x: (B, T, C), any batch/time strides; weight: (3, C, K) as in CausalQKVConv."""
    if x.stride(-1) != 1:
        x = x.contiguous()
    out = _FusedLocalAttention.apply(x, weight, window)
    assert out is not None  # apply is typed as Optional
    return out
