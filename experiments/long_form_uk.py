"""Long-input recognition for the 1313 h models: consecutive test clips joined into longer pieces.

Two sets, re-cut for every target length so all lengths are scored on the same words:
  yodas:     YODAS test clips (uk, ru, en) of one recording in time order: real, unsegmented YouTube speech with the
             gaps between subtitles removed; WER overall and for Ukrainian recordings;
  fleurs-uk: FLEURS test Ukrainian in sentence order (read Wikipedia text, several speakers per piece).
Usage: long_form_uk.py OUT.json RUN_DIR[:CKPT] ...   (one GPU; results are kept per run, finished runs are skipped)
"""

import json
import sys
import time
from itertools import groupby
from pathlib import Path

import soundfile as sf
import torch

from attentive_mamba.config import Config
from attentive_mamba.ctc import CTCModel, greedy_decode, word_errors
from attentive_mamba.data import normalize_for_wer
from attentive_mamba.train import AMP, build_tokenizer

ROOT = Path("data/yodas-xl")  # experiments/prepare_all.sh
TARGETS = (0, 30, 60, 120, 240, 480, 960)  # seconds; 0 = the original clips
BATCH_SECONDS = 400


def load_sets():
    test = [json.loads(x) for x in (ROOT / "test.jsonl").read_text().splitlines()]
    for i in test:
        i["group"] = i["recording_id"]
    test.sort(key=lambda i: (i["recording_id"], i["start"]))
    fleurs = [json.loads(x) for x in (ROOT / "fleurs-test.jsonl").read_text().splitlines()]
    fleurs = [i for i in fleurs if i["language"] == "uk"]
    for i in fleurs:
        i["group"] = "all"
    fleurs.sort(key=lambda i: (int(i["id"].split("_")[4]), i["id"]))  # sentence id, then speaker
    return {"yodas": test, "fleurs-uk": fleurs}


def segments(items, target):
    """Consecutive clips of each group, packed until each piece reaches ``target`` seconds."""
    out = []
    for _, grp in groupby(items, key=lambda i: i["group"]):
        grp, cur, pieces = list(grp), [], []
        for it in grp:
            cur.append(it)
            if sum(i["seconds"] for i in cur) >= target:
                pieces.append(cur)
                cur = []
        if cur:  # a short remainder joins the previous piece of the same group
            if pieces and target:
                pieces[-1] += cur
            else:
                pieces.append(cur)
        out += pieces
    return out


def wer(refs, hyps):
    e, w = word_errors([normalize_for_wer(r) for r in refs], [normalize_for_wer(h) for h in hyps])
    return 100 * e / max(w, 1), w


@torch.no_grad()
def score(model, amp, tok, audio, segs):
    order = sorted(range(len(segs)), key=lambda k: -sum(i["seconds"] for i in segs[k]))
    hyps, t0 = [""] * len(segs), time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    k = 0
    while k < len(order):
        longest = sum(i["seconds"] for i in segs[order[k]])
        batch = order[k : k + max(1, int(BATCH_SECONDS // longest))]
        wavs = [torch.cat([audio[i["id"]] for i in segs[j]]) for j in batch]
        n = torch.tensor([len(w) for w in wavs], device="cuda")
        x = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True).cuda()
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            lp, m = model(x, n)
        for j, h in zip(batch, greedy_decode(lp, m), strict=True):
            hyps[j] = tok.decode(h)
        k += len(batch)
    torch.cuda.synchronize()
    refs = [" ".join(i["text"] for i in s) for s in segs]
    w, words = wer(refs, hyps)
    r = dict(wer=w, words=words, segments=len(segs), mean_seconds=sum(i["seconds"] for s in segs for i in s) / len(segs),
             max_seconds=max(sum(i["seconds"] for i in s) for s in segs), seconds=time.perf_counter() - t0,
             peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    uk = [k for k, s in enumerate(segs) if all(i["language"] == "uk" for i in s)]
    if len(uk) < len(segs):
        r["uk/wer"], r["uk/words"] = wer([refs[k] for k in uk], [hyps[k] for k in uk])
    return r, [dict(ids=[i["id"] for i in s], ref=refs[k], hyp=hyps[k]) for k, s in enumerate(segs)]


def main():
    out = Path(sys.argv[1])
    results = json.loads(out.read_text()) if out.exists() else {}
    sets = load_sets()
    audio = {i["id"]: torch.from_numpy(sf.read(ROOT / i["path"], dtype="float32")[0]) for s in sets.values() for i in s}
    for spec in sys.argv[2:]:
        run, _, ckpt = spec.partition(":")
        run, ckpt = Path(run), ckpt or "best.pt"
        if spec in results:
            continue
        ck = torch.load(run / ckpt, map_location="cpu", weights_only=True)
        cfg = Config.from_dict(ck["config"])
        tok = build_tokenizer(cfg, run, None)
        model = CTCModel(cfg, tok.vocab_size)
        model.load_state_dict(ck["model"])
        model.cuda().eval()
        res = dict(step=ck["step"])
        for name, items in sets.items():
            for t in TARGETS:
                try:
                    r, hyps = score(model, AMP[cfg.train.precision], tok, audio, segments(items, t))
                    hp = out.parent / f"{out.stem}_hyp" / f"{run.name}_{name}@{t}.jsonl"
                    hp.parent.mkdir(exist_ok=True)
                    hp.write_text("".join(json.dumps(h, ensure_ascii=False) + "\n" for h in hyps))
                except torch.OutOfMemoryError:
                    r = dict(error="OOM", peak_gib=torch.cuda.max_memory_allocated() / 2**30)
                torch.cuda.empty_cache()
                res[f"{name}@{t}"] = r
                print(run.name, name, t, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        results[spec] = res
        out.write_text(json.dumps(results, indent=1))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
