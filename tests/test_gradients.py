import pytest
import torch
from conftest import cuda, grad

from attentive_mamba import ChannelWiseLocalAttention, Mamba2Reference


@pytest.mark.parametrize("backend", ["reference", "unfold", "offset", "sdpa"])
def test_attention_gradcheck(backend):
    m = ChannelWiseLocalAttention(3, 3, backend=backend).double()
    x = torch.randn(1, 6, 3, dtype=torch.float64, requires_grad=True)
    w = m.qkv.weight.detach().clone().requires_grad_()
    assert torch.autograd.gradcheck(lambda x, w: torch.func.functional_call(m, {"qkv.weight": w}, x), (x, w))


@pytest.mark.parametrize("mixer", ["conv", "attention"])
def test_reference_block_gradcheck(mixer):
    m = Mamba2Reference(4, d_state=2, headdim=4, window=2, local_mixer=mixer).double()
    x = torch.randn(1, 5, 4, dtype=torch.float64, requires_grad=True)
    names = [n for n, _ in m.named_parameters()]
    ps = tuple(p.detach().clone().requires_grad_() for p in m.parameters())
    assert torch.autograd.gradcheck(
        lambda x, *p: torch.func.functional_call(m, dict(zip(names, p, strict=True)), x), (x, *ps), atol=1e-4
    )


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fused", [True, False])
def test_mixed_precision_gradients(dtype, fused):
    """Autocast gradients point the same way as float32 ones, for every parameter."""
    from attentive_mamba import AttentiveMamba2

    m = AttentiveMamba2(256, use_mem_eff_path=fused).cuda()
    x = torch.randn(2, 200, 256, device="cuda")
    tgt = torch.randn_like(x)

    def grads(enabled):
        m.zero_grad()
        xi = x.clone().requires_grad_()
        with torch.autocast("cuda", dtype=dtype, enabled=enabled):
            y = m(xi)
        ((y.float() * tgt).mean() * 1024).backward()
        return {"input": grad(xi), **{n: grad(p).clone() for n, p in m.named_parameters()}}

    full, half = grads(False), grads(True)
    for n in full:
        assert torch.isfinite(half[n]).all(), n
        rel = ((half[n] - full[n]).norm() / full[n].norm()).item()
        assert rel < (0.06 if dtype == torch.bfloat16 else 0.02), (n, rel)


@cuda
def test_activation_checkpointing_is_exact():
    from torch.utils.checkpoint import checkpoint

    from attentive_mamba import AttentiveMamba2

    m = AttentiveMamba2(128).cuda()
    x = torch.randn(2, 90, 128, device="cuda", requires_grad=True)
    m(x).square().sum().backward()
    g = [grad(x).clone()] + [grad(p).clone() for p in m.parameters()]
    x.grad = None
    m.zero_grad()
    y = checkpoint(m, x, use_reentrant=False)
    assert y is not None
    y.square().sum().backward()
    for a, b in zip(g, [grad(x)] + [grad(p) for p in m.parameters()], strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
