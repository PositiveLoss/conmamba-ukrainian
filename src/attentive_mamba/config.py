"""Typed configuration. Fields marked (A#) are not specified by the paper; see docs/PAPER_ANALYSIS.md."""

from __future__ import annotations

import dataclasses as dc
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml


@dc.dataclass
class ModelConfig:
    architecture: str = "attentive_mamba"  # attentive_mamba | mamba2 | transformer | conformer
    d_model: int = 256
    n_layers: int = 18
    d_state: int = 64
    expand: int = 2
    attention_window: int = 4
    dropout: float = 0.1
    bidirectional: bool = True
    d_conv: int | None = None  # Q/K/V width; None = attention_window (Eq. 4). Baseline conv: 4
    headdim: int = 64  # (A2) Mamba2 default
    post_activation: str | None = "silu"  # (A1)
    bidirectional_mode: str = "shared"  # (A3) shared | separate | alternate
    bidirectional_merge: str = "add"  # (A3) add | concat
    ffn_mult: int = 0  # (A4) 0 = none; the paper mentions no feed-forward module
    norm: str = "rmsnorm"  # (A5) rmsnorm | layernorm
    implementation: str = "optimized"  # optimized (CUDA) | reference (any device, slow)
    grad_checkpoint: bool = False
    # Not in the paper: intermediate CTC (Lee & Watanabe 2021), the shared head on a normed middle layer.
    inter_ctc_weight: float = 0.0  # loss = (1 - w) * final CTC + w * intermediate CTC; 0 = off
    inter_ctc_layer: int | None = None  # output of this layer (1-based); None = n_layers // 2
    n_heads: int = 4  # transformer and conformer baselines only
    conv_kernel: int = 31  # conformer baseline only
    conformer_mixer: str = "attention"  # attention | attentive_mamba | mamba2 (bidirectional, shared, as above)
    conv_norm: str = "batchnorm"  # batchnorm | layernorm, after the Conformer depthwise conv
    positions: str = "absolute"  # transformer baseline only: absolute (sinusoidal) | relative (Transformer-XL)


@dc.dataclass
class AudioConfig:
    sample_rate: int = 16000
    feature_type: str = "log_mel"
    n_mels: int = 80
    win_ms: float = 25.0
    hop_ms: float = 10.0
    n_fft: int = 512  # (A6)
    normalize: str = "utterance"  # (A6) utterance | none
    subsampling: str = "conv2d_4x"
    subsampling_channels: int | None = None  # (A6) None = d_model
    freq_masks: int = 2  # (A7) SpecAugment
    freq_width: int = 27
    time_masks: int = 10
    time_ratio: float = 0.05


@dc.dataclass
class DataConfig:
    root: str = "data/LibriSpeech"
    train: list[str] = dc.field(default_factory=lambda: ["train-clean-100"])
    valid: list[str] = dc.field(default_factory=lambda: ["dev-clean"])
    tokenizer: str = "bpe"  # (A8) bpe | char | pretrained (SentencePiece model at tokenizer_model, used as is)
    tokenizer_model: str | None = None
    languages: list[str] = dc.field(default_factory=list)  # pretrained only: one tag token per language
    vocab_size: int = 256
    min_seconds: float = 1.0
    max_seconds: float = 17.0
    max_train_utts: int | None = None
    max_valid_utts: int | None = None
    # Not in the paper: training pieces made of consecutive utterances of one chapter (see data.pack_consecutive).
    concat_prob: float = 0.0
    concat_max_seconds: float = 120.0
    # Not in the paper: synthetic code-switching, clips of different languages joined (see data.mix_languages).
    codeswitch_prob: float = 0.0
    codeswitch_max_seconds: float = 30.0
    valid_codeswitch: str | None = None  # a valid split to also score as fully mixed pieces ("<split>-cs")
    num_workers: int = 6


@dc.dataclass
class TrainConfig:  # (A7) nothing here is reported by the paper
    seed: int = 0
    epochs: int = 30
    batch_seconds: float = 400.0  # padded audio seconds per GPU per micro-batch
    grad_accum: int = 1
    lr: float = 1e-3
    warmup_steps: int = 1000
    min_lr_ratio: float = 0.01
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.98)
    clip_norm: float = 1.0
    precision: str = "bf16"  # bf16 | fp16 | fp32
    log_every: int = 50
    save_every: int = 1000
    valid_every_epochs: int = 1
    init_from: str | None = None  # model weights to start from (not optimizer state); ignored when resuming
    sorted_epochs: int = 0  # SortaGrad: the first epochs go from short to long batches, unshuffled
    max_steps: int | None = None  # stop early without changing the LR schedule
    select_metric: str | None = None  # best.pt by this valid metric, e.g. "fleurs-dev/uk/wer"; None = first split's wer


@dc.dataclass
class Config:
    model: ModelConfig = dc.field(default_factory=ModelConfig)
    audio: AudioConfig = dc.field(default_factory=AudioConfig)
    data: DataConfig = dc.field(default_factory=DataConfig)
    train: TrainConfig = dc.field(default_factory=TrainConfig)

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        sections: dict[str, Any] = {
            "model": ModelConfig,
            "audio": AudioConfig,
            "data": DataConfig,
            "train": TrainConfig,
        }
        if unknown := set(d) - set(sections):
            raise ValueError(f"unknown config sections: {unknown}")
        return cls(**{k: t(**(d.get(k) or {})) for k, t in sections.items()})

    @classmethod
    def load(cls, path: str | Path, overrides: Sequence[str] = ()) -> Config:
        """overrides: ["model.attention_window=8", ...]"""
        d = yaml.safe_load(Path(path).read_text()) or {}
        for o in overrides:
            key, value = o.split("=", 1)
            section, name = key.split(".")
            d.setdefault(section, {})[name] = yaml.safe_load(value)
        return cls.from_dict(d)

    def to_dict(self) -> dict:
        return dc.asdict(self)
