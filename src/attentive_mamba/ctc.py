"""CTC acoustic model, objective, and greedy decoding."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .config import Config
from .encoder import Encoder
from .frontend import Conv2dSubsampling, LogMel, SpecAugment

BLANK = 0


class CTCModel(nn.Module):
    def __init__(self, cfg: Config, vocab_size: int):
        """vocab_size includes the blank at index 0."""
        super().__init__()
        if cfg.audio.feature_type != "log_mel" or cfg.audio.subsampling != "conv2d_4x":
            raise ValueError("only log_mel features with conv2d_4x subsampling are implemented")
        self.features = LogMel(cfg.audio)
        self.augment = SpecAugment(cfg.audio)
        self.subsample = Conv2dSubsampling(cfg.audio.n_mels, cfg.model.d_model, cfg.audio.subsampling_channels)
        self.encoder = Encoder(cfg.model)
        self.head = nn.Linear(cfg.model.d_model, vocab_size)
        m = cfg.model
        self.inter_layer = (m.inter_ctc_layer or m.n_layers // 2) if m.inter_ctc_weight > 0 else None
        self.inter_norm = nn.LayerNorm(m.d_model) if self.inter_layer else None

    def forward(self, wav, wav_lengths, inter=False):
        """(B, samples), (B,) -> float32 log-probs (B, T, V), (B,) lengths.
        With inter (and model.inter_ctc_weight > 0), also the intermediate layer's log-probs from the same head."""
        x, n = self.features(wav, wav_lengths)
        x, n = self.subsample(self.augment(x, n), n)
        if not (inter and self.inter_layer):
            return self.head(self.encoder(x, n)).float().log_softmax(-1), n
        x, mid = self.encoder(x, n, self.inter_layer)
        lp = self.head(x).float().log_softmax(-1)
        return lp, n, self.head(self.inter_norm(mid)).float().log_softmax(-1)


def ctc_loss_sum(log_probs, lengths, targets, target_lengths):
    """Summed NLL. Utterances too short for their transcript contribute zero, not inf."""
    return F.ctc_loss(
        log_probs.transpose(0, 1), targets, lengths, target_lengths, blank=BLANK, reduction="sum", zero_infinity=True
    )


def greedy_decode(log_probs, lengths) -> list[list[int]]:
    out = []
    for path, n in zip(log_probs.argmax(-1).cpu(), lengths.tolist(), strict=True):
        out.append([i for i in torch.unique_consecutive(path[:n]).tolist() if i != BLANK])
    return out


def edit_distance(ref: list, hyp: list) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        diag, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            diag, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diag + (r != h))
    return row[-1]


def word_errors(refs: list[str], hyps: list[str]) -> tuple[int, int]:
    """(errors, reference words); WER = errors / words."""
    return (
        sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps, strict=True)),
        sum(len(r.split()) for r in refs),
    )
