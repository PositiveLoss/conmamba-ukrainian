import pytest
import torch
from conftest import cuda, grad

from attentive_mamba.config import Config
from attentive_mamba.ctc import CTCModel, ctc_loss_sum, edit_distance, greedy_decode, word_errors
from attentive_mamba.data import BucketBatchSampler, CharTokenizer
from attentive_mamba.encoder import reverse_valid
from attentive_mamba.frontend import Conv2dSubsampling, LogMel


def small(**model):
    return Config.from_dict(
        {"model": dict(d_model=32, n_layers=2, d_state=8, headdim=16, dropout=0.0, implementation="reference") | model}
    )


MODES = (
    [dict(bidirectional=False)]
    + [dict(bidirectional_mode=m) for m in ("shared", "separate", "alternate")]
    + [dict(bidirectional_merge="concat"), dict(ffn_mult=4), dict(norm="layernorm"), dict(architecture="mamba2")]
    + [dict(architecture=a, ffn_mult=4, norm="layernorm") for a in ("transformer", "conformer")]
    + [dict(architecture="transformer", ffn_mult=4, positions="relative")]
    + [dict(architecture="conformer", ffn_mult=4, conformer_mixer=m, d_conv=4) for m in ("attentive_mamba", "mamba2")]
    + [dict(architecture="conformer", ffn_mult=4, conformer_mixer="attentive_mamba", conv_norm="layernorm")]
)


@pytest.mark.parametrize("kw", MODES)
def test_padding_invariance_and_gradients_cpu(kw):
    """Batching with a longer utterance must not change an utterance's output."""
    model = CTCModel(small(**kw), 29).double().eval()
    a, b = torch.randn(9000), torch.randn(14000)
    wav = torch.zeros(2, 14000)
    wav[0, :9000], wav[1] = a, b
    wav[0, 9000:] = 7.0  # garbage in padding must be ignored
    model.features.float()
    model.features.register_forward_hook(lambda m, i, o: (o[0].double(), o[1]))
    lp, n = model(wav, torch.tensor([9000, 14000]))
    alone, n0 = model(a[None], torch.tensor([9000]))
    assert n[0] == n0[0] == alone.shape[1]
    torch.testing.assert_close(lp[0, :n0], alone[0], rtol=1e-4, atol=1e-4)
    ctc_loss_sum(lp, n, torch.randint(1, 29, (2, 4)), torch.tensor([4, 3])).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name


@pytest.mark.parametrize("bidirectional,sees_future", [(False, False), (True, True)])
def test_directionality(bidirectional, sees_future):
    from attentive_mamba.encoder import Encoder

    enc = Encoder(small(bidirectional=bidirectional).model).eval()
    x = torch.randn(1, 20, 32, requires_grad=True)
    enc(x, torch.tensor([20]))[0, 8].sum().backward()
    assert grad(x)[0, 8].abs().sum() > 0
    assert bool(grad(x)[0, 9:].abs().sum() > 0) == sees_future


@pytest.mark.parametrize("arch", ["transformer", "conformer", "attentive_mamba", "mamba2"])
def test_attention_baselines_see_full_context(arch):
    from attentive_mamba.encoder import Encoder

    kw = (
        dict(architecture=arch)
        if arch in ("transformer", "conformer")
        else dict(architecture="conformer", conformer_mixer=arch)
    )
    enc = Encoder(small(ffn_mult=4, **kw).model).eval()
    x = torch.randn(1, 20, 32, requires_grad=True)
    # A weighted sum: the plain sum of a LayerNorm output is constant, so its gradient would be zero.
    (enc(x, torch.tensor([20]))[0, 8] * torch.randn(32)).sum().backward()
    assert (grad(x)[0].abs().sum(-1) > 0).all()


@cuda
def test_conformer_bf16_gradients_match_float32():
    """Also guards against parameters whose true gradient is zero: Adam amplifies their rounding noise."""
    from attentive_mamba.encoder import Encoder

    cfg = Config.from_dict({"model": dict(architecture="conformer", n_layers=2, ffn_mult=4, dropout=0.0)}).model
    enc = Encoder(cfg).cuda()
    x, n = torch.randn(4, 200, 256, device="cuda"), torch.tensor([200, 150, 200, 90], device="cuda")
    target, grads = torch.randn_like(x), []
    for enabled in (False, True):
        enc.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled):
            y = enc(x, n)
        (y.float() * target).sum().backward()
        grads.append({k: grad(p).clone() for k, p in enc.named_parameters()})
    for k, g in grads[0].items():
        assert (grads[1][k] - g).norm() / g.norm() < 0.1, k


def test_relative_scores_match_definition():
    from attentive_mamba.attention_baselines import SelfAttention, sinusoids

    m = SelfAttention(small().model, relative=True)
    torch.nn.init.normal_(m.v)
    q = torch.randn(2, 4, 7, 8)
    s = m.relative_scores(q)
    for t in range(7):
        for j in range(7):
            r = m.pos(sinusoids(torch.tensor([t - j]), 32)).view(4, 8)
            e = ((q[:, :, t] + m.v[:, 0]) * r).sum(-1) / 8**0.5
            torch.testing.assert_close(s[:, :, t, j], e, rtol=1e-4, atol=1e-5)


def test_shared_bidirectional_adds_no_parameters():
    def count(**k):
        return sum(p.numel() for p in CTCModel(small(**k), 29).parameters())

    assert count(bidirectional=False) == count(bidirectional_mode="shared") == count(bidirectional_mode="alternate")
    assert count(bidirectional_mode="separate") > count(bidirectional_mode="shared")


def test_reverse_valid_respects_lengths():
    x = torch.arange(10.0).view(2, 5, 1)
    n = torch.tensor([3, 5])
    r = reverse_valid(x, n)
    assert r[..., 0].tolist() == [[2, 1, 0, 3, 4], [9, 8, 7, 6, 5]]
    assert torch.equal(reverse_valid(r, n), x)


def test_frontend_rates():
    cfg = Config().audio
    mel, n = LogMel(cfg)(torch.randn(1, 16000), torch.tensor([16000]))
    assert mel.shape == (1, 98, 80) and n.item() == 98  # 25 ms / 10 ms
    sub = Conv2dSubsampling(80, 32)
    y, m = sub(mel, n)
    assert y.shape == (1, m.item(), 32) and m.item() == 23  # 4x


def test_decoding_and_wer():
    tok = CharTokenizer()
    ids = tok.encode("HELLO")
    path = [0, ids[0], ids[0], ids[1], ids[2], 0, ids[3], ids[4], 0, ids[0]]
    lp = torch.nn.functional.one_hot(torch.tensor([path]), tok.vocab_size).float()
    assert tok.decode(greedy_decode(lp, torch.tensor([9]))[0]) == "HELLO"
    assert edit_distance(["a", "b", "c"], ["a", "x", "c", "d"]) == 2
    assert word_errors(["A B C", "D"], ["A C", "D"]) == (1, 4)


def test_batch_sampler_is_deterministic_balanced_and_resumable():
    secs = torch.rand(999).mul(15).add(1).tolist()
    ranks = [BucketBatchSampler(secs, 100, 3, r, 2) for r in range(2)]
    for s in ranks:
        s.set_epoch(5)
    a, b = map(list, ranks)
    assert len(a) == len(b) == len(ranks[0])
    flat = [i for x in a + b for i in x]
    assert len(flat) == len(set(flat)) > 950
    assert all(max(secs[i] for i in x) * len(x) <= 100 for x in a + b)
    ranks[0].set_epoch(5, skip=4)
    assert list(ranks[0]) == a[4:]
    full = [BucketBatchSampler(secs, 100, rank=r, world=2, shuffle=False) for r in range(2)]
    assert sorted(i for s in full for x in s for i in x) == list(range(999))


@cuda
@pytest.mark.parametrize("arch", ["attentive_mamba", "mamba2"])
def test_full_size_model_matches_reference_and_checkpoints(arch):
    """Table 1 dimensions, optimized vs reference encoder, plus gradient checkpointing."""

    def make(**kw):
        torch.manual_seed(1)
        return CTCModel(Config.from_dict({"model": dict(architecture=arch, n_layers=3, dropout=0.0) | kw}), 257).cuda()

    opt, ref, ck = make(), make(implementation="reference"), make(grad_checkpoint=True)
    ref.load_state_dict(opt.state_dict())
    ck.load_state_dict(opt.state_dict())
    wav, n = torch.randn(2, 32000, device="cuda"), torch.tensor([20000, 32000], device="cuda")
    tgt, tn = torch.randint(1, 257, (2, 5), device="cuda"), torch.tensor([5, 4], device="cuda")
    grads = []
    for m in (opt, ref, ck):
        m.augment.eval()
        m.train()
        m.augment.training = False
        lp, k = m(wav, n)
        ctc_loss_sum(lp, k, tgt, tn).backward()
        grads.append(({n: p.grad for n, p in m.named_parameters()}, lp.detach()))
    for g, lp in grads[1:]:
        torch.testing.assert_close(lp[1], grads[0][1][1], rtol=2e-3, atol=2e-3)
        for name in g:
            e = grads[0][0][name]
            assert (g[name] - e).norm() / e.norm() < 1e-2, name
