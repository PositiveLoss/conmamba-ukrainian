"""Attentive Mamba. CUDA-only pieces are imported lazily so the reference works anywhere."""

from typing import TYPE_CHECKING

from .attention import ChannelWiseLocalAttention
from .mamba2_reference import Mamba2Reference

if TYPE_CHECKING:
    from .mamba2 import AttentiveMamba2

__all__ = ["AttentiveMamba2", "ChannelWiseLocalAttention", "Mamba2Reference"]


def __getattr__(name):
    if name == "AttentiveMamba2":
        from .mamba2 import AttentiveMamba2

        return AttentiveMamba2
    raise AttributeError(name)
