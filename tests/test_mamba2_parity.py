"""official Mamba2 == reference(conv); reference(attention) == AttentiveMamba2(every path)."""

import pytest
import torch
from conftest import TF32, cuda, grad

from attentive_mamba import Mamba2Reference

pytestmark = cuda
TOL = dict(rtol=3e-3, atol=3e-3) if TF32 else dict(rtol=2e-5, atol=2e-5)
GRAD_TOL = 5e-3 if TF32 else 3e-5


def compare(opt, ref, d_model, t, tol=TOL):
    x = torch.randn(2, t, d_model, device="cuda")
    g = torch.randn_like(x)
    xf, xd = x.clone().requires_grad_(), x.double().requires_grad_()
    yf, yd = opt(xf), ref(xd)
    torch.testing.assert_close(yf.double(), yd, **tol)
    yf.backward(g)
    yd.backward(g.double())
    ref_grads = {n: grad(p) for n, p in ref.named_parameters()}
    items = {"input": (grad(xf), grad(xd))} | {n: (grad(p), ref_grads[n]) for n, p in opt.named_parameters()}
    for n, (a, e) in items.items():
        rel = ((a.double() - e).norm() / e.norm().clamp_min(1e-12)).item()
        assert rel < GRAD_TOL, f"{n}: relative gradient error {rel:.2e}"


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("t", [1, 5, 130, 300])
def test_reference_reproduces_official_mamba2(fused, t):
    from mamba_ssm import Mamba2

    # The official conv kernel needs an in_proj width divisible by 8, i.e. nheads % 8 == 0.
    opt = Mamba2(256, d_state=64, use_mem_eff_path=fused).cuda()
    ref = Mamba2Reference(256, d_state=64, local_mixer="conv").cuda().double()
    ref.load_state_dict(opt.state_dict())
    compare(opt, ref, 256, t)


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("backend", ["triton", "offset", "sdpa"])
@pytest.mark.parametrize("t,window", [(1, 4), (3, 4), (130, 2), (300, 4), (130, 8)])
def test_attentive_matches_reference(fused, backend, t, window):
    from attentive_mamba import AttentiveMamba2

    opt = AttentiveMamba2(128, window=window, attn_backend=backend, use_mem_eff_path=fused).cuda()
    ref = Mamba2Reference(128, window=window).cuda().double()
    ref.load_state_dict(opt.state_dict())
    compare(opt, ref, 128, t)


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize(
    "kw",
    [
        dict(post_activation=None),
        dict(d_conv=3),
        dict(rmsnorm=False),
        dict(norm_before_gate=True),
        dict(ngroups=2),
        dict(D_has_hdim=True),
    ],
)
def test_options_match_reference(fused, kw):
    from attentive_mamba import AttentiveMamba2

    opt = AttentiveMamba2(128, use_mem_eff_path=fused, **kw).cuda()
    ref = Mamba2Reference(128, **kw).cuda().double()
    ref.load_state_dict(opt.state_dict())
    compare(opt, ref, 128, 70)


def test_only_the_local_mixer_changes():
    from mamba_ssm import Mamba2

    from attentive_mamba import AttentiveMamba2

    off = {n: p.shape for n, p in Mamba2(256, d_state=64).named_parameters()}
    att = {n: p.shape for n, p in AttentiveMamba2(256).named_parameters()}
    assert {n: s for n, s in off.items() if not n.startswith("conv1d")} == {
        n: s for n, s in att.items() if not n.startswith("local_attn")
    }
    assert att["local_attn.qkv.weight"] == (3, 2 * 256 + 2 * 64, 4)


def test_delta_attention_recovers_official_mamba2():
    """With window=1 softmax is trivially 1, so u = v = causal conv: must equal official Mamba2."""
    from mamba_ssm import Mamba2

    from attentive_mamba import AttentiveMamba2

    off = Mamba2(256, d_state=64, conv_bias=False).cuda()
    att = AttentiveMamba2(256, window=1, d_conv=4).cuda()
    sd = {k: v for k, v in off.state_dict().items() if k != "conv1d.weight"}
    att.load_state_dict(sd | {"local_attn.qkv.weight": off.conv1d.weight[:, 0].detach()[None].repeat(3, 1, 1)})
    x = torch.randn(2, 150, 256, device="cuda")
    torch.testing.assert_close(att(x), off(x), rtol=1e-5, atol=1e-5)


def test_padding_is_invisible():
    from attentive_mamba import AttentiveMamba2

    m = AttentiveMamba2(128).cuda()
    x = torch.randn(1, 80, 128, device="cuda")
    padded = torch.cat([x, torch.randn(1, 40, 128, device="cuda")], 1)
    mask = torch.arange(120, device="cuda")[None] >= 80
    y = m(padded, padding_mask=mask)
    torch.testing.assert_close(y[:, :80], m(x), rtol=1e-5, atol=1e-5)
    assert y[:, 80:].abs().sum() == 0
