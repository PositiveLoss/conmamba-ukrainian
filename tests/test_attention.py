import math

import pytest
import torch
from conftest import cuda, grad

from attentive_mamba import ChannelWiseLocalAttention
from attentive_mamba.causal_conv import CausalQKVConv

CPU_BACKENDS = ["reference", "unfold", "offset", "sdpa"]


def scalar_eq4_eq5(x, weight, window):
    """Eqs. (4)-(5) with Python scalars and no shared code. x: (T, C), weight: (3, C, K)."""
    T, C, K = x.shape[0], x.shape[1], weight.shape[-1]
    s = torch.zeros(3, T, C, dtype=torch.float64)
    for n in range(3):
        for t in range(T):
            for c in range(C):
                s[n, t, c] = sum(weight[n, c, K - 1 - i].item() * x[t - i, c].item() for i in range(K) if t - i >= 0)
    q, k, v = s
    u = torch.zeros(T, C, dtype=torch.float64)
    for t in range(T):
        js = range(max(0, t - window + 1), t + 1)
        e = [math.exp(sum((q[t, c] * k[j, c]).item() for c in range(C)) / math.sqrt(C)) for j in js]
        for a, j in zip(e, js, strict=True):
            u[t] += a / sum(e) * v[j]
    return u


@pytest.mark.parametrize("backend", CPU_BACKENDS)
@pytest.mark.parametrize("window,kernel", [(1, None), (2, None), (4, None), (8, None), (4, 3)])
def test_matches_scalar_equations(backend, window, kernel):
    m = ChannelWiseLocalAttention(5, window, kernel, backend=backend).double()
    x = torch.randn(2, 11, 5, dtype=torch.float64)
    expect = torch.stack([scalar_eq4_eq5(xi, m.qkv.weight.detach(), window) for xi in x])
    torch.testing.assert_close(m(x).detach(), expect, rtol=1e-10, atol=1e-10)


def test_default_kernel_is_tied_to_window_and_bias_free():
    m = ChannelWiseLocalAttention(16, window=8)
    assert m.qkv.weight.shape == (3, 16, 8)
    assert m.qkv.bias is None


@pytest.mark.parametrize("bias", [False, True])
def test_fused_qkv_conv_equals_three_convs(bias):
    m = CausalQKVConv(7, 4, bias=bias).double()
    x = torch.randn(2, 9, 7, dtype=torch.float64)
    for a, b in zip(m(x), m.forward_separate(x), strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("backend", CPU_BACKENDS)
def test_sequence_start(backend):
    """u_0 = v_0 exactly, and u_t for t < w-1 is a convex combination of real frames only."""
    m = ChannelWiseLocalAttention(6, 4, backend=backend).double()
    x = torch.randn(1, 3, 6, dtype=torch.float64)  # also T < window
    _, _, v = m.qkv(x)
    u = m(x)
    torch.testing.assert_close(u[:, 0], v[:, 0])
    with torch.no_grad():  # constant V => output is that constant iff weights sum to 1 over real frames
        m.qkv.weight[2] = 0
        m.qkv.weight[2, :, -1] = 1
    const = torch.ones(1, 10, 6, dtype=torch.float64)
    torch.testing.assert_close(m(const), const)


def test_softmax_is_over_time_not_channels():
    """Scores are scalars per (t, j): scaling one channel of V must not alter other channels."""
    m = ChannelWiseLocalAttention(6, 4, backend="offset").double()
    x = torch.randn(1, 10, 6, dtype=torch.float64)
    a = m(x)
    with torch.no_grad():
        m.qkv.weight[2, 0] *= 3
    b = m(x)
    torch.testing.assert_close(b[..., 0], 3 * a[..., 0])
    torch.testing.assert_close(b[..., 1:], a[..., 1:])


def test_large_scores_stay_finite_in_half_precision():
    m = ChannelWiseLocalAttention(64, 4, backend="offset")
    x = torch.randn(1, 12, 64) * 100
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.isfinite(m(x)).all()


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        ChannelWiseLocalAttention(8)(torch.randn(1, 5, 7))
    with pytest.raises(ValueError):
        ChannelWiseLocalAttention(8, window=0)


@cuda
@pytest.mark.parametrize("backend", ["unfold", "offset", "sdpa", "triton"])
@pytest.mark.parametrize(
    "b,t,c,window,kernel",
    [
        (2, 1, 64, 4, None),
        (2, 3, 64, 4, None),
        (3, 37, 70, 2, None),
        (2, 100, 640, 4, None),
        (2, 65, 640, 8, None),
        (1, 50, 96, 3, None),
        (2, 33, 130, 5, 2),
        (2, 20, 64, 1, None),
    ],
)
def test_cuda_backends_match_float64_reference(backend, b, t, c, window, kernel):
    ref = ChannelWiseLocalAttention(c, window, kernel, backend="reference").cuda().double()
    opt = ChannelWiseLocalAttention(c, window, kernel, backend=backend).cuda()
    opt.load_state_dict(ref.state_dict())
    x = torch.randn(b, t, c, device="cuda", dtype=torch.float64, requires_grad=True)
    xf = x.detach().float().requires_grad_()
    g = torch.randn(b, t, c, device="cuda", dtype=torch.float64)
    y, yf = ref(x), opt(xf)
    y.backward(g)
    yf.backward(g.float())
    for a, e in [(yf, y), (grad(xf), grad(x)), (grad(opt.qkv.weight), grad(ref.qkv.weight))]:
        torch.testing.assert_close(a.double(), e, rtol=2e-5, atol=2e-5)


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_triton_accepts_strided_half_views(dtype):
    """The block passes a slice of in_proj's output: non-contiguous and half precision."""
    ref = ChannelWiseLocalAttention(128, 4, backend="reference").cuda().double()
    opt = ChannelWiseLocalAttention(128, 4, backend="triton").cuda()
    opt.load_state_dict(ref.state_dict())
    big = torch.randn(2, 40, 200, device="cuda", dtype=dtype, requires_grad=True)
    x = big[..., 50:178]
    y = opt(x)
    assert y.dtype == dtype
    xd = x.detach().double().requires_grad_()
    yd = ref(xd)
    g = torch.randn_like(yd).to(dtype)
    y.backward(g)
    yd.backward(g.double())
    tol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    assert grad(opt.qkv.weight).dtype == torch.float32
    for a, e in [(y, yd), (grad(big)[..., 50:178], grad(xd)), (grad(opt.qkv.weight), grad(ref.qkv.weight))]:
        assert (a.double() - e).norm() / e.norm() < tol
    assert grad(big)[..., :50].abs().sum() == 0
