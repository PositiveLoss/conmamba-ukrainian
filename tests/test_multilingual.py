"""Code-switch mixing, the pretrained SentencePiece tokenizer with language tags, WER normalisation, scoring."""

import itertools
import random
from pathlib import Path

import pytest

from attentive_mamba.data import PretrainedSPTokenizer, SpeechDataset, mix_languages, normalize_for_wer
from attentive_mamba.train import score

SPM = Path(__file__).parents[1] / "data/w2v-bert-v6/tokenizer.model"
needs_spm = pytest.mark.skipif(not SPM.exists(), reason="w2v-bert-v6 tokenizer not downloaded")


def clips(n=300):
    rng = random.Random(0)
    return [
        dict(id=f"c{k}", path=f"{k}.flac", seconds=rng.uniform(1, 15), text=f"w{k}", language=["uk", "ru", "en"][k % 3])
        for k in range(n)
    ]


def test_mixing_uses_every_clip_once_and_switches_language():
    src = clips()
    out = mix_languages(src, 0.3, 30.0, seed=0)
    flat = sorted(p for o in out for p in o.get("paths", [o.get("path")]))
    assert flat == sorted(i["path"] for i in src)
    mixed = [o for o in out if "segments" in o]
    assert mixed and len(mixed) < len(out)
    for o in mixed:
        langs = [s["language"] for s in o["segments"]]
        assert all(a != b for a, b in itertools.pairwise(langs)) and 2 <= len(langs) <= 3
        assert o["seconds"] <= 30.0 and o["language"] == "mixed"
        assert o["text"] == " ".join(s["text"] for s in o["segments"])
    assert mix_languages(src, 0.3, 30.0, seed=0) == out
    assert mix_languages(src, 0.0, 30.0, seed=0) is src


def test_normalize_for_wer():
    assert normalize_for_wer("Всё ЁЖ") == "все еж"
    assert (
        normalize_for_wer(". Учені стверджують, що каштаново-коричневим!")
        == "учені стверджують що каштаново коричневим"
    )
    assert normalize_for_wer("Пам\u2019ять «М'ята» 'quoted'") == "пам'ять м'ята quoted"  # noqa: RUF001


@needs_spm
def test_tags_roundtrip_and_dataset_tokens():
    tok = PretrainedSPTokenizer(str(SPM), ["uk", "ru", "en"])
    assert tok.vocab_size == 1804 and tok.tag_id == {"uk": 1801, "ru": 1802, "en": 1803}
    ids = tok.encode(">> Привіт, світ!", "uk")
    assert ids[0] == 1801 and 1 not in ids  # no <unk>
    assert tok.decode(ids) == "Привіт, світ!"
    item = dict(
        id="a+b", paths=[], text="", segments=[dict(text="Привіт", language="uk"), dict(text="Hi", language="en")]
    )
    t = SpeechDataset("/", [item], tok).tokens[0]
    assert t[0] == 1801 and 1803 in t
    assert [lang for lang, _ in tok.segments(t)] == ["uk", "en"] and tok.decode(t) == "Привіт Hi"
    assert tok.segments([*tok.sp.encode("Hi")]) == [(None, "Hi")]


@needs_spm
def test_score_reports_languages_and_tags():
    tok = PretrainedSPTokenizer(str(SPM), ["uk", "ru", "en"])
    items = [
        dict(text="Привіт, світ.", language="uk"),
        dict(text="Hello world", language="en"),
        dict(
            text="Так Yes",
            language="mixed",
            segments=[dict(text="Так", language="uk"), dict(text="Yes", language="en")],
        ),
    ]
    hyps = [
        tok.encode("привіт світ", "uk"),
        tok.encode("hello word", "ru"),
        tok.encode("Так", "uk") + tok.encode("Yes", "en"),
    ]
    r = score(items, hyps, tok)
    assert r["uk/wer"] == 0 and r["en/wer"] == 50 and r["mixed/wer"] == 0
    assert r["wer"] == pytest.approx(100 / 6)
    assert r["lid_acc"] == 50 and r["cs_tag_seq_acc"] == 100 and r["spurious_switch_rate"] == 0
