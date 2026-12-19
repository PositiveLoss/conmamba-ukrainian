"""Greedy hypotheses with their language segments, for analysis (experiments/analyze.py).

Usage: dump_hyps.py RUN [--ckpt best.pt] [--splits fleurs-test test test-cs]

Writes RUN/hyps/<split>.jsonl, one line per clip: {id, language, seconds, ref, ref_segments: [[lang, text], ...],
hyp, hyp_segments: [[lang or null, text], ...]}. Reference segments are the clip itself, or the parts of a spliced
piece.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from attentive_mamba.config import Config
from attentive_mamba.ctc import CTCModel, greedy_decode
from attentive_mamba.data import BucketBatchSampler, SpeechDataset, collate
from attentive_mamba.train import AMP, build_tokenizer, load_valid


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--splits", nargs="+", default=["fleurs-test", "test", "test-cs"])
    a = ap.parse_args()
    run = Path(a.run)
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=True)
    cfg = Config.from_dict(ck["config"])
    cfg.data.max_valid_utts = None
    tok = build_tokenizer(cfg, run, None)
    model = CTCModel(cfg, tok.vocab_size)
    model.load_state_dict(ck["model"])
    model.cuda().eval()
    amp = AMP[cfg.train.precision]
    (run / "hyps").mkdir(exist_ok=True)
    for split in a.splits:
        items = load_valid(cfg, split)
        ds = SpeechDataset(cfg.data.root, items, tok)
        dl = DataLoader(
            ds,
            batch_sampler=BucketBatchSampler([i["seconds"] for i in items], 400, shuffle=False),
            collate_fn=collate,
            num_workers=8,
        )
        hyps: list = [None] * len(items)
        for b in dl:
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                lp, n = model(b["wav"].cuda(), b["wav_lengths"].cuda())
            for i, h in zip(b["index"], greedy_decode(lp, n), strict=True):
                hyps[i] = h
        with open(run / "hyps" / f"{split}.jsonl", "w") as f:
            for it, h in zip(items, hyps, strict=True):
                segs = it.get("segments", [it])
                row = dict(
                    id=it["id"],
                    language=it.get("language"),
                    seconds=it["seconds"],
                    ref=it["text"],
                    ref_segments=[[s.get("language"), s["text"]] for s in segs],
                    hyp=tok.decode(h),
                    hyp_segments=[list(s) for s in tok.segments(h)] if hasattr(tok, "segments") else None,
                )
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(split, len(items), flush=True)


if __name__ == "__main__":
    main()
