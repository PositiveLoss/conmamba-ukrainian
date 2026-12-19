"""Log-Mel features, SpecAugment, and the two-layer stride-2 Conv2d subsampler."""

from __future__ import annotations

import torch
import torchaudio
from torch import nn

from .config import AudioConfig


def lengths_to_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """True on padded positions."""
    return torch.arange(max_len, device=lengths.device)[None] >= lengths[:, None]


class LogMel(nn.Module):
    """(B, samples) -> (B, T, n_mels), always float32. Frames lie entirely inside valid audio."""

    def __init__(self, cfg: AudioConfig):
        super().__init__()
        self.win, self.hop = round(cfg.sample_rate * cfg.win_ms / 1000), round(cfg.sample_rate * cfg.hop_ms / 1000)
        self.n_fft, self.normalize = cfg.n_fft, cfg.normalize
        self.register_buffer("window", torch.hann_window(self.win), persistent=False)
        fb = torchaudio.functional.melscale_fbanks(
            cfg.n_fft // 2 + 1, 20.0, cfg.sample_rate / 2, cfg.n_mels, cfg.sample_rate
        )
        self.register_buffer("fb", fb, persistent=False)

    def forward(self, wav, lengths):
        with torch.autocast(wav.device.type, enabled=False):
            frames = wav.float().unfold(1, self.win, self.hop)
            frames = (frames - frames.mean(-1, keepdim=True)) * self.window
            mel = torch.log((torch.fft.rfft(frames, self.n_fft).abs().square() @ self.fb).clamp_min(1e-10))
            out_len = (lengths - self.win) // self.hop + 1
            pad = lengths_to_padding_mask(out_len, mel.shape[1])[..., None]
            if self.normalize == "utterance":
                n = out_len[:, None, None]
                mean = mel.masked_fill(pad, 0).sum(1, keepdim=True) / n
                var = (mel - mean).square().masked_fill(pad, 0).sum(1, keepdim=True) / n
                mel = (mel - mean) / (var + 1e-5).sqrt()
            return mel.masked_fill(pad, 0), out_len


class SpecAugment(nn.Module):
    """Frequency masks plus length-adaptive time masks. Zero equals the utterance mean."""

    def __init__(self, cfg: AudioConfig):
        super().__init__()
        self.cfg = cfg

    def forward(self, x, lengths):
        if not self.training:
            return x
        c, (b, t, f) = self.cfg, x.shape
        mask = torch.zeros(b, t, f, dtype=torch.bool, device=x.device)
        pos_f, pos_t = torch.arange(f, device=x.device), torch.arange(t, device=x.device)
        u = torch.rand(4, b, max(c.freq_masks, c.time_masks, 1), 1, device=x.device)
        for i in range(c.freq_masks):
            w = u[0, :, i] * min(c.freq_width, f)
            s = u[1, :, i] * (f - w)
            mask |= ((pos_f >= s) & (pos_f < s + w))[:, None, :]
        for i in range(c.time_masks):
            w = u[2, :, i] * c.time_ratio * lengths[:, None]
            s = u[3, :, i] * (lengths[:, None] - w)
            mask |= ((pos_t >= s) & (pos_t < s + w))[:, :, None]
        return x.masked_fill(mask, 0)


class Conv2dSubsampling(nn.Module):
    """Two unpadded 3x3 stride-2 Conv2d layers: 10 ms -> 40 ms frames."""

    def __init__(self, n_mels: int, d_model: int, channels: int | None = None):
        super().__init__()
        ch = channels or d_model
        self.conv = nn.Sequential(nn.Conv2d(1, ch, 3, 2), nn.ReLU(), nn.Conv2d(ch, ch, 3, 2), nn.ReLU())
        self.proj = nn.Linear(ch * self.out_length(n_mels), d_model)

    @staticmethod
    def out_length(n):
        return ((n - 1) // 2 - 1) // 2

    def forward(self, x, lengths):
        y = self.conv(x[:, None])
        return self.proj(y.transpose(1, 2).flatten(2)), self.out_length(lengths)
