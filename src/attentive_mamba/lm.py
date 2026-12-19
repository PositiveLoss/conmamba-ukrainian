# ruff: noqa: RUF001, RUF002  (vendored: the apostrophe and Cyrillic characters are deliberate)
"""CTC beam search with a word KenLM (shallow fusion), via flashctc.

Adapted from decode_lm.py of the Space Yehor/w2v-bert-uk-v6 (itself from lm/decode_lm.py of speech-uk/w2v-bert-v6,
Apache-2.0), for the w2v-bert-v6 tokenizer and its language models (lm-wiki/, lm/): each hypothesis word is
normalised as the LM's training text (case folded, no punctuation, ё -> е, one apostrophe form) before the LM scores
it, so the output keeps the acoustic model's case and punctuation. Changes: ``log_probs`` takes this repository's
log-probabilities, and folds the language tags (ids past the SentencePiece vocabulary) into the blank.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import kenlm
import numpy as np
import sentencepiece as spm
from flashctc import BeamSearchDecoderCTC
from flashctc.alphabet import Alphabet
from flashctc.constants import LOG_BASE_CHANGE_FACTOR
from flashctc.language_model import LanguageModel, MultiLanguageModel

_MARKER = re.compile(r"\[[^\]]*\]")


def words_of(text: str) -> list[str]:
    """Words as the scoring rules see them."""
    text = _MARKER.sub(" ", text).replace("ё", "е").replace("Ё", "Е")
    folded = unicodedata.normalize("NFKC", text).casefold().replace("'", "ʼ").replace("’", "ʼ")
    return re.findall(r"[\wʼ]+", folded)


# punctuation between letters inside one hypothesis "word" (pieces without the word-start mark), e.g.
# "штабі,міноборони.-це": penalised like an unknown word, else the beam search glues words through punctuation
# (the LM scores the parts as words anyway) and the text loses its spaces. Hyphens and apostrophes inside words are
# fine ("каштаново-коричневим", "подвір'я").
_GLUED = re.compile(r"[^\W\d_][^\w\s'’ʼ-]+[^\W\d_]|[^\W\d_]-[^\w\s]|[^\w\s'’ʼ]-[^\W\d_]")


class NormalisedLM(LanguageModel):
    """KenLM scoring of words normalised as the LM's training text (case folded, no punctuation)."""

    def score_partial_token(self, partial_token: str) -> float:
        if _GLUED.search(partial_token):
            return self.unk_score_offset
        words = words_of(partial_token)
        return super().score_partial_token(words[-1]) if words else 0.0

    def score(self, prev_state, word: str, is_last_word: bool = False):
        words = words_of(word)
        if not words:  # punctuation only
            if is_last_word:
                return self.alpha * self._get_raw_end_score(prev_state.state) * LOG_BASE_CHANGE_FACTOR, prev_state
            return 0.0, prev_state
        total, state = 0.0, prev_state
        for i, w in enumerate(words):
            s, state = super().score(state, w, is_last_word and i == len(words) - 1)
            total += s
        if _GLUED.search(word):  # words joined by punctuation without a space: not a word
            total += self.alpha * self.unk_score_offset * LOG_BASE_CHANGE_FACTOR
        return total, state


class LmDecoder:
    def __init__(
        self,
        tokenizer,
        lm_dir,
        alpha=0.5,
        beta: float = -0.5,
        beam: int = 64,
        unk_offset: float = -10.0,
        max_unigrams: int = 500_000,
    ):
        sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
        labels = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]  # id 0 (<pad>) = the CTC blank
        self.vocab_size = len(labels)
        self.masked = [i for i in range(1, len(labels)) if sp.is_unknown(i) or sp.is_control(i)]
        dirs = [Path(d) for d in (lm_dir if isinstance(lm_dir, (list, tuple)) else [lm_dir])]
        alphas = list(alpha) if isinstance(alpha, (list, tuple)) else [alpha] * len(dirs)
        if len(alphas) != len(dirs):
            raise ValueError(f"{len(alphas)} alphas for {len(dirs)} language models")
        lms = []
        for d, al in zip(dirs, alphas, strict=True):
            with open(d / "unigrams.txt", encoding="utf-8") as f:
                unigrams = [w for w in (next(f, "").strip() for _ in range(max_unigrams)) if w]
            # MultiLanguageModel averages the scores of its models: alpha * n undoes that
            lms.append(
                NormalisedLM(
                    kenlm.Model(str(d / "lm.bin")),
                    unigrams,
                    alpha=float(al) * len(dirs),
                    beta=float(beta),
                    unk_score_offset=unk_offset,
                )
            )
        self.lm = lms[0] if len(lms) == 1 else MultiLanguageModel(lms)
        self.decoder = BeamSearchDecoderCTC(Alphabet.build_alphabet(labels), self.lm)
        self.beam = beam

    def log_probs(self, log_probs: np.ndarray) -> np.ndarray:
        """(frames, V) log-probs -> (frames, SentencePiece vocabulary): language tags (ids >= the vocabulary size)
        are folded into the blank, and <unk> and the control tokens are never emitted."""
        x = log_probs.astype(np.float32)
        n = self.vocab_size
        if x.shape[1] > n:
            x = np.concatenate([np.logaddexp.reduce(np.concatenate([x[:, :1], x[:, n:]], 1), 1)[:, None], x[:, 1:n]], 1)
        x[:, self.masked] = -1e4
        return x

    def decode(self, logits: np.ndarray) -> str:
        return " ".join(self.decoder.decode(self.log_probs(logits), beam_width=self.beam).split())

    def decode_words(self, logits: np.ndarray) -> tuple[str, list[tuple[str, int, int]]]:
        """The best hypothesis and its words with (start, end) logit frames, end exclusive."""
        beam = self.decoder.decode_beams(self.log_probs(logits), beam_width=self.beam)[0]
        return beam.text, [(word, start, end) for word, (start, end) in beam.text_frames]
