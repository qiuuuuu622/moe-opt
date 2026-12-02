"""W4A16 weight repacking for the Hopper SM90a Single-Kernel MegaMoE backend.

Shares the exact 128B-aligned WGMMA layout and Block-8 SwiGLU gate/up interleaving
with ``moe_opt.cute_backend.repack`` so weights can be used interchangeably across
both Hopper backends without re-repacking.
"""

from __future__ import annotations

import torch

from ..cute_backend.repack import (
    interleave_w13_block8,
    repack_scales_wgmma,
    repack_w4a16_wgmma,
)


def prepare_w4a16_weights(
    w13_packed: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scales: torch.Tensor,
    fuse_swiglu: bool = True,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack W13 and W2 weights and scales for the Hopper SM90a MegaMoE backend.

    Args:
        w13_packed: ``[E, 2I, H // 2]`` uint8 packed symmetric INT4 gate+up weights.
        w13_scales: ``[E, 2I, H // group_size]`` bf16 group scales.
        w2_packed: ``[E, H, I // 2]`` uint8 packed symmetric INT4 down weights.
        w2_scales: ``[E, H, I // group_size]`` bf16 group scales.
        fuse_swiglu: Must be ``True`` (MegaMoE fuses Block-8 register SwiGLU in GEMM1).
        group_size: Quantization group size along K (must be a multiple of 128).
    """
    if not fuse_swiglu:
        raise ValueError("monomoe_backend always fuses Block-8 SwiGLU; pass fuse_swiglu=True")
    w13_p = interleave_w13_block8(w13_packed)
    w13_s = interleave_w13_block8(w13_scales)
    w13_wgmma = repack_w4a16_wgmma(w13_p, group_size=group_size)
    w13_s_wgmma = repack_scales_wgmma(w13_s)
    w2_wgmma = repack_w4a16_wgmma(w2_packed, group_size=group_size)
    w2_s_wgmma = repack_scales_wgmma(w2_scales)
    return w13_wgmma, w13_s_wgmma, w2_wgmma, w2_s_wgmma


__all__ = [
    "interleave_w13_block8",
    "prepare_w4a16_weights",
    "repack_scales_wgmma",
    "repack_w4a16_wgmma",
]
