"""Greedy vs KenLM beam search (flashctc) for a yodas run, on FLEURS dev (tuning) and test.

Usage: lm_eval.py RUN [--ckpt best.pt] [--onnx MODEL.onnx] [--lang uk] [--lm lm-wiki] [--alphas ...] [--betas ...]
                   [--beam 64] [--workers 20] [--threads 4]

Log-probs of the checkpoint are computed once on the GPU, or with --onnx by that model (experiments/export_onnx.py)
on the CPU, one clip at a time; --lang keeps one language's clips. Alpha and beta are tuned on fleurs-dev by Ukrainian
WER (the target), then fleurs-test is decoded with the chosen pair. Writes RUN/lm_<lm>[_<onnx name>].json and the
hypotheses next to it.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from attentive_mamba.config import Config
from attentive_mamba.ctc import CTCModel, greedy_decode
from attentive_mamba.data import BucketBatchSampler, SpeechDataset, collate
from attentive_mamba.lm import LmDecoder
from attentive_mamba.train import AMP, build_tokenizer, load_valid, score

W2V = Path("data/w2v-bert-v6")  # experiments/download_assets.sh
_dec: LmDecoder | None = None
_lps: list[np.ndarray] = []


def onnx_log_probs(path, threads, cfg, tok, items):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    ds = SpeechDataset(cfg.data.root, items, tok)
    lps, greedy = [], []
    for i in range(len(items)):
        w = ds[i][1].numpy()[None]
        lp, n = sess.run(None, {"wav": w, "wav_lengths": np.array([w.shape[1]])})
        lps.append(lp[0, : n[0]])
        greedy += greedy_decode(torch.from_numpy(lp), torch.from_numpy(n))
    return items, lps, greedy


@torch.no_grad()
def log_probs(model, cfg, tok, items, amp):
    ds = SpeechDataset(cfg.data.root, items, tok)
    dl = DataLoader(
        ds,
        batch_sampler=BucketBatchSampler([i["seconds"] for i in items], 400, shuffle=False),
        collate_fn=collate,
        num_workers=8,
    )
    lps: list[np.ndarray | None] = [None] * len(items)
    greedy: list[list[int] | None] = [None] * len(items)
    for b in dl:
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            lp, n = model(b["wav"].cuda(), b["wav_lengths"].cuda())
        for k, (i, h) in enumerate(zip(b["index"], greedy_decode(lp, n), strict=True)):
            lps[i], greedy[i] = lp[k, : n[k]].cpu().numpy(), h
    return items, lps, greedy


def _work(args):
    i, alpha, beta = args
    assert _dec is not None
    if (_dec.decoder._language_model.alpha, _dec.decoder._language_model.beta) != (alpha, beta):
        _dec.decoder.reset_params(alpha=alpha, beta=beta)
    return _dec.decode(_lps[i])


def beam_texts(pool, n, alpha, beta):
    return pool.map(_work, [(i, alpha, beta) for i in range(n)], chunksize=8)


def scored(items, hyps):
    class Plain:  # score() decodes ids; here the hypotheses are already text
        def decode(self, h):
            return h

    r = score(items, hyps, Plain())
    return {k: round(v, 2) for k, v in r.items() if k == "wer" or k.endswith("/wer")}


def main():
    global _dec, _lps
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--lm", default="lm-wiki")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.5, 0.8, 1.0, 1.3, 1.6, 2.0])
    ap.add_argument("--betas", type=float, nargs="+", default=[-1.0, 0.0, 1.0, 2.0])
    ap.add_argument("--beam", type=int, default=64)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--onnx", type=Path, default=None)
    ap.add_argument("--lang", default=None)
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime threads")
    a = ap.parse_args()
    run = Path(a.run)
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=True)
    cfg = Config.from_dict(ck["config"])
    tok = build_tokenizer(cfg, run, None)
    splits = {
        s: [i for i in load_valid(cfg, s) if a.lang in (None, i["language"])] for s in ("fleurs-dev", "fleurs-test")
    }
    if a.onnx:
        data = {s: onnx_log_probs(a.onnx, a.threads, cfg, tok, items) for s, items in splits.items()}
    else:
        model = CTCModel(cfg, tok.vocab_size)
        model.load_state_dict(ck["model"])
        model.cuda().eval()
        amp = AMP[cfg.train.precision]
        data = {s: log_probs(model, cfg, tok, items, amp) for s, items in splits.items()}
        del model
        torch.cuda.empty_cache()
    name = f"lm_{a.lm}" + (f"_{a.onnx.name.removesuffix('.onnx').replace('.', '_')}" if a.onnx else "")

    res = dict(run=run.name, ckpt=a.ckpt, onnx=str(a.onnx), lm=a.lm, beam=a.beam, step=ck["step"], greedy={}, trials=[])
    for s, (items, _, greedy) in data.items():
        res["greedy"][s] = scored(items, [tok.decode(h) for h in greedy])
        print("greedy", s, res["greedy"][s], flush=True)

    _dec = LmDecoder(W2V / "tokenizer.model", W2V / a.lm, alpha=a.alphas[0], beta=a.betas[0], beam=a.beam)
    ctx = mp.get_context("fork")  # workers share the loaded KenLM and the log-probs
    items, _lps, _ = data["fleurs-dev"]
    with ctx.Pool(a.workers) as pool:
        for alpha in a.alphas:
            for beta in a.betas:
                t0 = time.time()
                r = scored(items, beam_texts(pool, len(items), alpha, beta))
                res["trials"].append(dict(alpha=alpha, beta=beta, seconds=round(time.time() - t0, 1)) | r)
                print("dev", res["trials"][-1], flush=True)
    best = min(res["trials"], key=lambda t: t["uk/wer"])
    res["best"] = best
    alpha, beta = best["alpha"], best["beta"]
    for s, (items, lps, _) in data.items():
        _lps = lps
        with ctx.Pool(a.workers) as pool:
            hyps = beam_texts(pool, len(items), alpha, beta)
        res[f"lm_{s}"] = scored(items, hyps)
        print("lm", s, alpha, beta, res[f"lm_{s}"], flush=True)
        (run / f"{name}_hyp_{s}.jsonl").write_text(
            "".join(
                json.dumps(dict(id=i["id"], language=i["language"], ref=i["text"], hyp=h), ensure_ascii=False) + "\n"
                for i, h in zip(items, hyps, strict=True)
            )
        )
    (run / f"{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
