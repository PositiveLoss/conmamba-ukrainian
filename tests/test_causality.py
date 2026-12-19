import pytest
import torch
from conftest import cuda, grad

from attentive_mamba import ChannelWiseLocalAttention, Mamba2Reference


@pytest.mark.parametrize("backend", ["reference", "unfold", "offset", "sdpa"])
@pytest.mark.parametrize("window", [2, 4, 8])
def test_receptive_field_is_exact(backend, window):
    """u_t depends on x_{t-2(w-1)} .. x_t and nothing else: w-1 lags of attention on w-1 of conv."""
    m = ChannelWiseLocalAttention(6, window, backend=backend).double()
    x = torch.randn(1, 30, 6, dtype=torch.float64, requires_grad=True)
    t = 22
    m(x)[0, t].sum().backward()
    hit = grad(x)[0].abs().sum(-1) > 0
    assert hit.nonzero().flatten().tolist() == list(range(t - 2 * (window - 1), t + 1))


def test_reference_block_is_causal():
    m = Mamba2Reference(32, d_state=8, headdim=16).double()
    x = torch.randn(1, 20, 32, dtype=torch.float64)
    x2 = x.clone()
    x2[:, 12:] += 5
    a, b = m(x), m(x2)
    torch.testing.assert_close(a[:, :12], b[:, :12])
    assert not torch.allclose(a[:, 12:], b[:, 12:])


@cuda
@pytest.mark.parametrize("fused", [True, False])
def test_optimized_block_is_causal(fused):
    from attentive_mamba import AttentiveMamba2

    m = AttentiveMamba2(128, use_mem_eff_path=fused).cuda()
    x = torch.randn(1, 300, 128, device="cuda")
    x2 = x.clone()
    x2[:, 120:] += 5
    torch.testing.assert_close(m(x)[:, :120], m(x2)[:, :120], rtol=1e-5, atol=1e-5)
