"""WER, real-time factor, latency and size of a checkpoint (greedy CTC, no language model)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .config import Config
from .ctc import CTCModel, greedy_decode
from .data import BucketBatchSampler, SpeechDataset, collate
from .train import AMP, build_tokenizer, evaluate, load_valid


@torch.no_grad()
def single_stream(model, ds, amp, device, n=200):
    """One utterance at a time, including features and decoding, excluding file reads."""
    pick = list(range(0, len(ds), max(1, len(ds) // n)))[:n]
    wavs = [ds[i][1] for i in pick]
    lat = []
    for k, w in enumerate(wavs[:10] + wavs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            lp, m = model(w[None].to(device), torch.tensor([len(w)], device=device))
        greedy_decode(lp, m)
        if k >= 10:
            lat.append(time.perf_counter() - t0)
    lat_t = torch.tensor(lat)
    return dict(
        rtf=sum(lat) / (sum(map(len, wavs)) / 16000),
        latency_ms_p50=1e3 * lat_t.median().item(),
        latency_ms_p95=1e3 * lat_t.quantile(0.95).item(),
        n=len(lat),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training output directory")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--splits", nargs="+", default=["dev-clean", "dev-other", "test-clean", "test-other"])
    ap.add_argument("--max-utts", type=int, default=None, help="per split; default: all")
    ap.add_argument("--batch-seconds", type=float, default=400)
    a = ap.parse_args()
    run, device = Path(a.run), torch.device("cuda")
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=True)
    cfg = Config.from_dict(ck["config"])
    cfg.data.max_valid_utts = a.max_utts
    tok = build_tokenizer(cfg, run, None)
    model = CTCModel(cfg, tok.vocab_size)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    amp = AMP[cfg.train.precision]
    res: dict[str, Any] = dict(
        run=run.name,
        ckpt=a.ckpt,
        step=ck["step"],
        params=sum(p.numel() for p in model.parameters()),
        weights_mb_fp32=sum(p.numel() for p in model.parameters()) * 4 / 1e6,
        splits={},
    )
    for s in a.splits:
        items = load_valid(cfg, s)
        ds = SpeechDataset(cfg.data.root, items, tok)
        dl = DataLoader(
            ds,
            batch_sampler=BucketBatchSampler([i["seconds"] for i in items], a.batch_seconds, shuffle=False),
            collate_fn=collate,
            num_workers=8,
        )
        torch.cuda.reset_peak_memory_stats()
        r = evaluate(model, dl, ds, tok, amp, device, run / f"hyp_{s}.jsonl")
        model.eval()
        r.pop("samples")
        res["splits"][s] = r | dict(utts=len(items), peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        if s == a.splits[0]:
            res["single_stream"] = single_stream(model, ds, amp, device)
        print(s, res["splits"][s], flush=True)
    (run / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
