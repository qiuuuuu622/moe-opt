"""Hopper SM90a Universal Single-Kernel Persistent W4A16 MegaMoE backend."""

from __future__ import annotations

from typing import Any

from .jit import has_monomoe
from .repack import (
    interleave_w13_block8,
    prepare_w4a16_weights,
    repack_scales_wgmma,
    repack_w4a16_wgmma,
)

__all__ = [
    "fused_moe",
    "get_launch_config",
    "has_monomoe",
    "interleave_w13_block8",
    "prepare_w4a16_weights",
    "repack_scales_wgmma",
    "repack_w4a16_wgmma",
]


def __getattr__(name: str) -> Any:
    if name in ("fused_moe", "get_launch_config"):
        from . import moe

        return getattr(moe, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
