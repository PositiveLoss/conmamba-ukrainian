"""Manifests (LibriSpeech, or prepared JSONL), tokenizers, code-switch mixing, and length-bucketed batching."""

from __future__ import annotations

import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sentencepiece as spm
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler


def load_manifest(root: str, split: str) -> list[dict]:
    """[{id, path, seconds, text}], cached as <root>/<split>.jsonl."""
    cache = Path(root) / f"{split}.jsonl"
    if not cache.exists():
        items = []
        for trans in sorted((Path(root) / split).rglob("*.trans.txt")):
            for line in trans.read_text().splitlines():
                uid, text = line.split(" ", 1)
                items.append(
                    dict(id=uid, path=str((trans.parent / f"{uid}.flac").relative_to(root)), text=text.strip())
                )
        if not items:
            raise FileNotFoundError(f"no transcripts under {Path(root) / split}")
        with ThreadPoolExecutor(16) as ex:
            for it, info in zip(items, ex.map(lambda i: sf.info(str(Path(root) / i["path"])), items), strict=True):
                assert info.samplerate == 16000
                it["seconds"] = info.frames / 16000
        tmp = cache.with_suffix(f".tmp{random.getrandbits(32)}")
        tmp.write_text("".join(json.dumps(i) + "\n" for i in items))
        tmp.rename(cache)
    return [json.loads(x) for x in cache.read_text().splitlines()]


def pack_consecutive(items: list[dict], prob: float, max_seconds: float, seed: int) -> list[dict]:
    """Join consecutive utterances of one chapter into longer training pieces.

    Walking each chapter in id order, a piece starts with probability ``prob`` and then takes the following
    utterances until it reaches a target drawn uniformly from [max_seconds / 4, max_seconds] (never exceeding
    ``max_seconds``); otherwise the utterance stays alone. The total audio is unchanged, and the packing is fixed
    for the whole run, so it depends only on ``seed``.
    """
    if prob <= 0:
        return items
    rng = random.Random(seed)
    chapters: dict[str, list[dict]] = {}
    for it in sorted(items, key=lambda i: i["id"]):
        chapters.setdefault(it["id"].rsplit("-", 1)[0], []).append(it)
    out = []
    for group in chapters.values():
        i = 0
        while i < len(group):
            piece, i = [group[i]], i + 1
            if rng.random() < prob:
                target = rng.uniform(max_seconds / 4, max_seconds)
                total = piece[0]["seconds"]
                while i < len(group) and total < target and total + group[i]["seconds"] <= max_seconds:
                    piece.append(group[i])
                    total += group[i]["seconds"]
                    i += 1
            if len(piece) == 1:
                out.append(piece[0])
            else:
                out.append(
                    dict(
                        id=piece[0]["id"],
                        paths=[p["path"] for p in piece],
                        seconds=sum(p["seconds"] for p in piece),
                        text=" ".join(p["text"] for p in piece),
                    )
                )
    return out


def mix_languages(items: list[dict], prob: float, max_seconds: float, seed: int) -> list[dict]:
    """Synthetic code-switching: join clips of different languages into one training piece.

    In a seeded random order, an unused clip starts a mixed piece with probability ``prob``; the piece then takes
    one or two further unused clips, each in a language other than the one before it, while it stays within
    ``max_seconds``. Every clip is used exactly once, so the total audio is unchanged. A mixed piece keeps its
    parts in ``segments`` ([{text, language}]) so each part gets its own language tag.
    """
    if prob <= 0:
        return items
    rng = random.Random(seed)
    order = list(range(len(items)))
    rng.shuffle(order)
    by_lang: dict[str, list[int]] = {}
    for i in order:
        by_lang.setdefault(items[i]["language"], []).append(i)
    ptr = dict.fromkeys(by_lang, 0)
    used = [False] * len(items)

    def take(lang, room):
        q = by_lang[lang]
        while ptr[lang] < len(q) and used[q[ptr[lang]]]:
            ptr[lang] += 1
        k = ptr[lang]
        if k < len(q) and items[q[k]]["seconds"] <= room:
            used[q[k]] = True
            return items[q[k]]
        return None

    out = []
    for i in order:
        if used[i]:
            continue
        used[i] = True
        piece = [items[i]]
        if rng.random() < prob:
            for _ in range(rng.choice((1, 2))):
                others = [lang for lang in by_lang if lang != piece[-1]["language"]]
                if not others:
                    break
                nxt = take(rng.choice(others), max_seconds - sum(p["seconds"] for p in piece))
                if nxt is None:
                    break
                piece.append(nxt)
        if len(piece) == 1:
            out.append(piece[0])
        else:
            out.append(
                dict(
                    id="+".join(p["id"] for p in piece),
                    paths=[p["path"] for p in piece],
                    seconds=sum(p["seconds"] for p in piece),
                    text=" ".join(p["text"] for p in piece),
                    language="mixed",
                    segments=[dict(text=p["text"], language=p["language"]) for p in piece],
                )
            )
    return out


_APOSTROPHES = str.maketrans(
    {"\u2019": "'", "\u02bc": "'", "\u2018": "'", "`": "'", "\u00ab": '"', "\u00bb": '"', "\u201c": '"', "\u201d": '"'}
)  # right/left single quotation marks, modifier apostrophe, grave; guillemets and curly double quotes


def clean_target(text: str) -> str:
    """Training transcript: unified apostrophes and quotes, no ``>>`` speaker-turn marks, single spaces."""
    return " ".join(text.translate(_APOSTROPHES).replace(">>", " ").split())


def normalize_for_wer(text: str) -> str:
    """Lower case, no punctuation; hyphens split words; apostrophes kept inside words (w2v-bert-v6's rules)."""
    text = text.replace("\u0451", "\u0435").replace("\u0401", "\u0415")  # yo -> ye (Cyrillic)
    text = (
        text.translate(_APOSTROPHES).lower().replace("-", " ").replace("\u2013", " ").replace("\u2014", " ")
    )  # en, em dash
    text = re.sub(r"[^\w' ]", " ", text).replace("_", " ")
    return " ".join(w.strip("'") for w in text.split() if w.strip("'"))


class CharTokenizer:
    chars = " 'ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    vocab_size = len(chars) + 1  # 0 = CTC blank

    def encode(self, text, language=None):
        return [self.chars.index(c) + 1 for c in text]

    def decode(self, ids):
        return "".join(self.chars[i - 1] for i in ids).strip()


class BPETokenizer:
    def __init__(self, model: str):
        self.sp = spm.SentencePieceProcessor(model_file=model)
        self.vocab_size = self.sp.vocab_size() + 1

    @staticmethod
    def train(texts, vocab_size: int, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            spm.SentencePieceTrainer.train(
                sentence_iterator=iter(texts),
                model_writer=f,
                vocab_size=vocab_size,
                model_type="bpe",
                character_coverage=1.0,
                bos_id=-1,
                eos_id=-1,
                minloglevel=2,
            )

    def encode(self, text, language=None):
        return [i + 1 for i in self.sp.encode(text)]

    def decode(self, ids):
        return self.sp.decode([i - 1 for i in ids]).strip()


class PretrainedSPTokenizer:
    """A SentencePiece model used as is (here w2v-bert-v6's), its ``<pad>`` (id 0) serving as the CTC blank.

    With ``languages``, one tag per language is appended after the vocabulary and each transcript (each segment
    of a mixed piece) starts with its language's tag; ``segments`` recovers them from a decoded sequence.
    """

    def __init__(self, model: str, languages=()):
        self.sp = spm.SentencePieceProcessor(model_file=model)
        if self.sp.pad_id() != 0:
            raise ValueError("expects <pad> at id 0, used as the CTC blank")
        n = self.sp.vocab_size()
        self.languages = list(languages)
        self.tag_id = {lang: n + k for k, lang in enumerate(self.languages)}
        self.id_lang = {i: lang for lang, i in self.tag_id.items()}
        self.vocab_size = n + len(self.languages)

    def encode(self, text, language=None):
        ids = self.sp.encode(clean_target(text))
        return [self.tag_id[language], *ids] if self.languages else ids

    def segments(self, ids) -> list[tuple[str | None, str]]:
        """[(language or None before any tag, text)], one entry per tag in the hypothesis."""
        out: list[tuple[str | None, list[int]]] = [(None, [])]
        for i in ids:
            if i in self.id_lang:
                out.append((self.id_lang[i], []))
            else:
                out[-1][1].append(i)
        if not out[0][1] and len(out) > 1:
            out.pop(0)
        return [(lang, self.sp.decode(p).strip()) for lang, p in out]

    def decode(self, ids):
        return " ".join(t for _, t in self.segments(ids) if t)


class SpeechDataset(Dataset):
    def __init__(self, root, items, tokenizer):
        self.root, self.items = Path(root), items
        self.tokens = [
            [t for seg in i.get("segments", [i]) for t in tokenizer.encode(seg["text"], seg.get("language"))]
            for i in items
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        parts = [sf.read(str(self.root / p), dtype="float32")[0] for p in it.get("paths", [it.get("path")])]
        return i, torch.from_numpy(np.concatenate(parts)), torch.tensor(self.tokens[i])


def collate(batch):
    idx, wavs, toks = zip(*batch, strict=True)
    pad = torch.nn.utils.rnn.pad_sequence
    return dict(
        index=list(idx),
        wav=pad(list(wavs), batch_first=True),
        wav_lengths=torch.tensor([len(w) for w in wavs]),
        targets=pad(list(toks), batch_first=True),
        target_lengths=torch.tensor([len(t) for t in toks]),
    )


class BucketBatchSampler(Sampler):
    """Batches of similar duration whose padded size stays under ``batch_seconds``.

    The batch list depends only on (seed, epoch), so training can resume mid-epoch exactly.
    Consecutive groups of ``world`` batches have similar duration and go to different ranks,
    which keeps DDP ranks balanced; every rank sees the same number of batches.
    """

    def __init__(self, seconds, batch_seconds, seed=0, rank=0, world=1, shuffle=True, sorted_epochs=0):
        """sorted_epochs: in the first epochs batches go from shortest to longest (SortaGrad), not shuffled."""
        self.seconds, self.batch_seconds = np.asarray(seconds), batch_seconds
        self.seed, self.rank, self.world, self.shuffle = seed, rank, world, shuffle
        self.sorted_epochs = sorted_epochs
        self.epoch = self.skip = 0

    def set_epoch(self, epoch, skip=0):
        self.epoch, self.skip = epoch, skip

    def _batches(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        key = self.seconds * rng.uniform(0.95, 1.05, len(self.seconds)) if self.shuffle else self.seconds
        batches, cur, longest = [], [], 0.0
        for i in np.argsort(key, kind="stable"):
            longest_new = max(longest, self.seconds[i])
            if cur and longest_new * (len(cur) + 1) > self.batch_seconds:
                batches.append(cur)
                cur, longest_new = [], self.seconds[i]
            cur.append(int(i))
            longest = longest_new
        batches.append(cur)
        if not self.shuffle:
            return batches[self.rank :: self.world]
        groups = [batches[i : i + self.world] for i in range(0, len(batches) - self.world + 1, self.world)]
        order = range(len(groups)) if self.epoch < self.sorted_epochs else rng.permutation(len(groups))
        return [groups[g][self.rank] for g in order]

    def __iter__(self):
        return iter(self._batches()[self.skip :])

    def __len__(self):
        return len(self._batches())
