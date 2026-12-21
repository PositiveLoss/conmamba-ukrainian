# ruff: noqa: RUF001, RUF002, RUF003  (Cyrillic word pairs)
"""Statistics and error analysis of the published runs, for the paper: bootstrap confidence intervals, error types,
WER by length, language identification and code-switching.

Usage: analyze.py OUT.json [--w2v DIR] [--xl RUN]   (run from the directory that holds runs/)

Inputs: greedy hypotheses with language segments (experiments/dump_hyps.py, RUN/hyps/*.jsonl), beam-search
hypotheses (experiments/lm_eval.py, RUN/lm_*_hyp_*.jsonl), and optionally w2v-bert-v6 hypotheses on FLEURS test
(DIR/hyps.jsonl, DIR/lm_hyps.jsonl). All scores use normalize_for_wer, as in training and evaluation.

The 1313 h comparison (key "xl_controls") pairs the encoders trained with the same recipe: Conformer, the plain
Mamba2 mixer, Attentive ConMamba without tags and the 37M model on 1313 h, each at its last checkpoint (epoch 20).
Its inputs are the hypotheses of evaluate.py (RUN/hyp_*.jsonl, or RUN/eval_last/ when the best checkpoint by FLEURS
dev was an earlier one) and of lm_eval.py, as listed in CONTROLS.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from attentive_mamba.data import clean_target, normalize_for_wer

XL, TAGS, NOTAGS = (
    Path("runs/yodas_xl_conmamba/tags"),
    Path("runs/yodas_conmamba/tags"),
    Path("runs/yodas_conmamba/notags"),
)
TRAIN = Path.home() / "data/yodas-xl"
# 1313 h encoders at their last checkpoint: (directory of greedy hyp_*.jsonl, lm-wiki hypotheses on FLEURS test).
# "attentive" is the --xl run (its greedy hypotheses are those of evaluate.py, its LM ones in the run directory).
R = Path("runs/yodas_xl_conmamba")
CONTROLS = {
    "conformer": (R / "conformer", R / "conformer/lm_lm-wiki_model_hyp_fleurs-test.jsonl"),
    "mamba2": (R / "mamba2", R / "mamba2/lm_lm-wiki_model_hyp_fleurs-test.jsonl"),
    "notags": (R / "notags/eval_last", R / "notags/lm_lm-wiki_last_hyp_fleurs-test.jsonl"),
    "37M 1313h": (R / "small/eval_last", R / "small/lm_lm-wiki_last_hyp_fleurs-test.jsonl"),
}
# (a, b): a - b, negative when a is better.
CONTROL_PAIRS = [
    ("conformer", "attentive"),
    ("mamba2", "attentive"),
    ("mamba2", "conformer"),
    ("notags", "attentive"),
    ("37M 1313h", "37M 156h"),  # data, size fixed
    ("attentive", "37M 1313h"),  # size, data fixed
]
BOOT, SEED = 2000, 0


def read(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def align(ref: list[str], hyp: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein alignment: (op, ref word, hyp word), op in C (correct), S, D, I."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("C" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def errors(ref: str, hyp: str, norm=True) -> tuple[int, int]:
    r, h = (normalize_for_wer(ref), normalize_for_wer(hyp)) if norm else (clean_target(ref), hyp)
    ops = align(r.split(), h.split())
    return sum(o != "C" for o, _, _ in ops), len(r.split())


def wer(e, n) -> float:
    return round(100 * float(np.sum(e)) / max(float(np.sum(n)), 1), 2)


def bootstrap(systems: dict[str, tuple[np.ndarray, np.ndarray]], pairs: list[tuple[str, str]]) -> dict:
    """Utterance-level bootstrap; WER and its 95% interval per system, and the paired difference (a - b)."""
    rng = np.random.default_rng(SEED)
    k = len(next(iter(systems.values()))[1])
    idx = rng.integers(0, k, size=(BOOT, k))
    out: dict = {}
    samples = {}
    for name, (e, n) in systems.items():
        samples[name] = 100 * e[idx].sum(1) / n[idx].sum(1)
        lo, hi = np.percentile(samples[name], [2.5, 97.5])
        out[name] = dict(wer=wer(e, n), ci95=[round(lo, 2), round(hi, 2)])
    for a, b in pairs:
        diff = samples[a] - samples[b]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        out[f"{a} - {b}"] = dict(
            diff=round(out[a]["wer"] - out[b]["wer"], 2),
            ci95=[round(lo, 2), round(hi, 2)],
            p_a_not_better=round(float((diff >= 0).mean()), 4),
        )
    return out


def per_utt(rows: dict[str, dict], ids: list[str], key="hyp") -> tuple[np.ndarray, np.ndarray]:
    en = np.array([errors(rows[i]["ref"], rows[i][key]) for i in ids], dtype=np.float64)
    return en[:, 0], en[:, 1]


def tags(segments) -> list:
    seq = [lang for lang, _ in segments]
    return [x for k, x in enumerate(seq) if k == 0 or seq[k - 1] != x]


def vocab(path: Path) -> set[str]:
    words: set[str] = set()
    for line in path.read_text().splitlines():
        words.update(normalize_for_wer(json.loads(line)["text"]).split())
    return words


def error_analysis(rows: dict[str, dict], ids: list[str], uk_vocab: set[str]) -> dict:
    ops_all = [
        o
        for i in ids
        for o in align(normalize_for_wer(rows[i]["ref"]).split(), normalize_for_wer(rows[i]["hyp"]).split())
    ]
    kinds = Counter(o for o, _, _ in ops_all)
    ref_ops = [(o, r) for o, r, _ in ops_all if r is not None]

    def rate(sel):
        sel = list(sel)
        return dict(words=len(sel), error_rate=round(100 * sum(o != "C" for o, _ in sel) / max(len(sel), 1), 2))

    digit = re.compile(r"\d")
    subs = Counter((r, h) for o, r, h in ops_all if o == "S")
    # Ukrainian euphonic alternation (у/в, і/й, з/із/зі): spelling variants the reference may choose either way.
    alt = {frozenset(p) for p in [("у", "в"), ("і", "й"), ("з", "із"), ("з", "зі"), ("із", "зі")]}
    alternations = sum(c for (r, h), c in subs.items() if frozenset((r, h)) in alt)
    cased = [errors(rows[i]["ref"], rows[i]["hyp"], norm=False) for i in ids]
    return dict(
        words=sum(kinds[k] for k in "CSD"),
        substitutions=kinds["S"],
        deletions=kinds["D"],
        insertions=kinds["I"],
        ref_words_with_digits=rate((o, r) for o, r in ref_ops if digit.search(r)),
        ref_words_in_train_vocab=rate((o, r) for o, r in ref_ops if r in uk_vocab),
        ref_words_not_in_train_vocab=rate((o, r) for o, r in ref_ops if r not in uk_vocab),
        euphonic_alternation_substitutions=alternations,
        top_substitutions=subs.most_common(20),
        wer_cased_punctuated=wer(*map(np.array, zip(*cased, strict=True))),
    )


RU_ONLY, UK_ONLY = set("ыэъё"), set("іїєґ")


def letter_leaks(rows: dict[str, dict]) -> dict:
    """Hypotheses with letters of the other Cyrillic language: Russian-only letters in Ukrainian clips and the
    reverse (case folded; ё counts as Russian)."""
    out = {}
    for lang, other in (("uk", RU_ONLY), ("ru", UK_ONLY)):
        sel = [r for r in rows.values() if r["language"] == lang]
        bad = [r for r in sel if other & set(r["hyp"].lower())]
        refs = [r for r in sel if other & set(r["ref"].lower())]
        out[lang] = dict(
            clips=len(sel),
            hyp_with_other_letters=len(bad),
            ref_with_other_letters=len(refs),
            examples=[[r["ref"], r["hyp"]] for r in bad[:3]],
        )
    return out


def unk_yo(rows: dict[str, dict]) -> dict:
    """The w2v-bert-v6 tokenizer has no piece for ё, so targets with it hold <unk> and the model learns to emit
    <unk> (decoded as ⁇) where ё is heard. Russian WER as is, and with each ⁇ glued to its neighbours as е."""
    sel = [r for r in rows.values() if r["language"] == "ru"]
    ids = [r["id"] for r in sel]
    fixed = {r["id"]: dict(r, hyp=re.sub(r"\s*⁇\s*", "е", r["hyp"])) for r in sel}
    return dict(
        clips=len(sel),
        hyp_with_unk=sum("⁇" in r["hyp"] for r in sel),
        ref_with_yo=sum("ё" in r["ref"].lower() for r in sel),
        wer=wer(*per_utt(rows, ids)),
        wer_unk_as_ye=wer(*per_utt(fixed, ids)),
    )


def by_length(rows_by_model: dict[str, dict], ids: list[str]) -> dict:
    bins = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 60)]
    out = {}
    for lo, hi in bins:
        sel = [i for i in ids if lo <= next(iter(rows_by_model.values()))[i]["seconds"] < hi]
        out[f"{lo}-{hi}s"] = {"clips": len(sel)} | {m: wer(*per_utt(r, sel)) for m, r in rows_by_model.items()}
    return out


def lid(rows: dict[str, dict]) -> dict:
    conf: Counter = Counter()
    spurious = 0
    for r in rows.values():
        t = tags(r["hyp_segments"])
        conf[(r["language"], t[0] if t else None)] += 1
        spurious += len(t) > 1
    langs = sorted({r["language"] for r in rows.values()})
    return dict(
        confusion={a: {str(b): conf[(a, b)] for b in [*langs, None] if conf[(a, b)]} for a in langs},
        accuracy=round(100 * sum(v for (a, b), v in conf.items() if a == b) / len(rows), 2),
        spurious_switch_rate=round(100 * spurious / len(rows), 2),
    )


def codeswitch(rows: dict[str, dict]) -> dict:
    exact, by_parts, missed, extra, wrong = 0, Counter(), 0, 0, 0
    trans_ref: Counter = Counter()
    trans_hit: Counter = Counter()
    for r in rows.values():
        ref, hyp = tags(r["ref_segments"]), tags(r["hyp_segments"])
        ok = ref == hyp
        exact += ok
        by_parts[(len(ref), ok)] += 1
        if not ok and len(ref) > 1:
            missed += len(hyp) < len(ref)
            extra += len(hyp) > len(ref)
            wrong += len(hyp) == len(ref)
        hyp_tr = Counter(itertools.pairwise(hyp))
        for t in itertools.pairwise(ref):
            trans_ref[t] += 1
            if hyp_tr[t] > 0:
                hyp_tr[t] -= 1
                trans_hit[t] += 1
    mixed = [k for k in by_parts if k[0] > 1]
    n_mixed = sum(by_parts[k] for k in mixed)
    return dict(
        pieces=len(rows),
        mixed_pieces=n_mixed,
        exact_tag_sequence_mixed=round(100 * sum(by_parts[k] for k in mixed if k[1]) / max(n_mixed, 1), 2),
        by_parts={
            str(k): dict(
                pieces=by_parts[(k, True)] + by_parts[(k, False)],
                exact=round(100 * by_parts[(k, True)] / max(by_parts[(k, True)] + by_parts[(k, False)], 1), 2),
            )
            for k in sorted({k for k, _ in by_parts})
        },
        wrong_mixed_pieces=dict(fewer_switches=missed, more_switches=extra, same_count_other_languages=wrong),
        switch_recall={f"{a}->{b}": round(100 * trans_hit[(a, b)] / c, 1) for (a, b), c in sorted(trans_ref.items())},
    )


def controls(xl: Path) -> dict:
    """Paired bootstrap of the 1313 h encoders (CONTROL_PAIRS): greedy on FLEURS test uk/ru/en, YODAS test uk and the
    spliced pieces of test-cs; with lm-wiki on FLEURS test uk/ru/en."""
    greedy_dirs = {"attentive": xl, "37M 156h": TAGS} | {k: d for k, (d, _) in CONTROLS.items()}
    lm_files = {
        "attentive": xl / "lm_lm-wiki_hyp_fleurs-test.jsonl",
        "37M 156h": TAGS / "lm_lm-wiki_hyp_fleurs-test.jsonl",
    }
    lm_files |= {k: f for k, (_, f) in CONTROLS.items()}

    def greedy(name: str, split: str) -> dict[str, dict]:
        d = greedy_dirs[name]
        f = d / f"hyp_{split}.jsonl"
        return read(f if f.exists() else d / f"hyps/{split}.jsonl")

    def compare(rows: dict[str, dict[str, dict]], lang: str) -> dict:
        ids = sorted(i for i, r in rows["attentive"].items() if r["language"] == lang)
        pairs = [(a, b) for a, b in CONTROL_PAIRS if a in rows and b in rows]
        return dict(utterances=len(ids)) | bootstrap({n: per_utt(r, ids) for n, r in rows.items()}, pairs)

    out: dict = {"greedy": {}, "lm-wiki": {}}
    for split, langs in (("fleurs-test", ("uk", "ru", "en")), ("test", ("uk",)), ("test-cs", ("mixed",))):
        rows = {n: greedy(n, split) for n in greedy_dirs}
        if split == "test":  # the 156 h model was tested on the held-out videos of the 50h set only
            rows.pop("37M 156h")
        for lang in langs:
            out["greedy"][f"{split}/{lang}"] = compare(rows, lang)
    rows = {n: read(f) for n, f in lm_files.items()}
    for lang in ("uk", "ru", "en"):
        out["lm-wiki"][f"fleurs-test/{lang}"] = compare(rows, lang)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--w2v", type=Path, default=None)
    ap.add_argument("--xl", type=Path, default=XL, help="107M run: hyps/ (dump_hyps.py) and lm_*_hyp_*.jsonl")
    a = ap.parse_args()
    xl_run = a.xl
    res: dict = {}

    # FLEURS test, per language: bootstrap of every system on the same utterances.
    xl = read(xl_run / "hyps/fleurs-test.jsonl")
    systems_rows = {
        "107M greedy": xl,
        "107M lm-wiki": read(xl_run / "lm_lm-wiki_hyp_fleurs-test.jsonl"),
        "107M lm (YouTube)": read(xl_run / "lm_lm_hyp_fleurs-test.jsonl"),
        "37M greedy": read(TAGS / "hyps/fleurs-test.jsonl"),
        "37M lm-wiki": read(TAGS / "lm_lm-wiki_hyp_fleurs-test.jsonl"),
        "37M no tags greedy": read(NOTAGS / "hyps/fleurs-test.jsonl"),
        "37M no tags lm-wiki": read(NOTAGS / "lm_lm-wiki_hyp_fleurs-test.jsonl"),
    }
    if a.w2v:
        systems_rows["w2v-bert-v6 int8 greedy"] = read(a.w2v / "hyps.jsonl")
        if (a.w2v / "lm_hyps.jsonl").exists():
            systems_rows["w2v-bert-v6 int8 lm-wiki"] = read(a.w2v / "lm_hyps.jsonl")
    int8 = read(xl_run / "lm_lm-wiki_model_int8_hyp_fleurs-test.jsonl")
    res["fleurs_test"] = {}
    for lang in ("uk", "ru", "en"):
        ids = sorted(i for i, r in xl.items() if r["language"] == lang)
        systems = {name: per_utt(rows, ids) for name, rows in systems_rows.items()}
        pairs = [
            ("107M lm-wiki", "107M greedy"),
            ("107M lm-wiki", "107M lm (YouTube)"),
            ("107M greedy", "37M greedy"),
            ("37M greedy", "37M no tags greedy"),
        ]
        if lang == "uk":
            systems["107M int8 lm-wiki"] = per_utt(int8, ids)
            pairs.append(("107M int8 lm-wiki", "107M lm-wiki"))
        if a.w2v:
            pairs.append(("107M greedy", "w2v-bert-v6 int8 greedy"))
            if "w2v-bert-v6 int8 lm-wiki" in systems:
                pairs.append(("107M lm-wiki", "w2v-bert-v6 int8 lm-wiki"))
        res["fleurs_test"][lang] = dict(utterances=len(ids)) | bootstrap(systems, pairs)
        print(
            lang,
            {k: v.get("wer", v.get("diff")) for k, v in res["fleurs_test"][lang].items() if isinstance(v, dict)},
            flush=True,
        )

    # Spliced code-switched pieces: tags against no tags.
    cs = {m: read(p / "hyps/test-cs.jsonl") for m, p in [("107M", xl_run), ("37M", TAGS), ("37M no tags", NOTAGS)]}
    ids = sorted(i for i, r in cs["107M"].items() if r["language"] == "mixed")  # pieces of 2-3 languages
    res["test_cs"] = dict(pieces=len(ids)) | bootstrap(
        {m: per_utt(r, ids) for m, r in cs.items()}, [("37M", "37M no tags"), ("107M", "37M")]
    )
    res["codeswitch"] = {m: codeswitch(cs[m]) for m in ("107M", "37M")}

    # Language identification on single-language clips.
    res["lid"] = {split: lid(read(xl_run / f"hyps/{split}.jsonl")) for split in ("fleurs-test", "test")}

    # Error types of the 107M model on FLEURS test uk, greedy and with lm-wiki.
    uk_vocab = vocab(TRAIN / "train-uk.jsonl")
    uk_ids = sorted(i for i, r in xl.items() if r["language"] == "uk")
    res["errors_uk"] = {
        "greedy": error_analysis(xl, uk_ids, uk_vocab),
        "lm-wiki": error_analysis(systems_rows["107M lm-wiki"], uk_ids, uk_vocab),
    }
    res["train_vocab_uk"] = len(uk_vocab)
    res["unk_yo_ru"] = {"fleurs-test": unk_yo(xl), "test": unk_yo(read(xl_run / "hyps/test.jsonl"))}
    res["letter_leaks"] = {"fleurs-test": letter_leaks(xl), "test": letter_leaks(read(xl_run / "hyps/test.jsonl"))}

    # WER by clip length, FLEURS test uk.
    res["by_length_uk"] = by_length({"107M": xl, "37M": systems_rows["37M greedy"]}, uk_ids)

    # The 1313 h encoders trained with the same recipe, each at its last checkpoint.
    res["xl_controls"] = controls(xl_run)
    for kind, v in res["xl_controls"].items():
        for cut, r in v.items():
            diffs = {k: (x["diff"], [float(c) for c in x["ci95"]]) for k, x in r.items() if " - " in k}
            print(kind, cut, diffs, flush=True)

    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
