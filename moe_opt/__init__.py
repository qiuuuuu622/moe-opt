"""Hopper (SM90) W4A16 Fused Mixture-of-Experts kernels.

Public API:
    - ``prepare_w4a16_weights(..., backend="cute" | "triton" | "monomoe")``
    - ``fused_moe(..., backend="cute" | "triton" | "monomoe")``
    - ``fused_moe_ref``
    - ``moe_align_block_size`` / ``silu_and_mul``
"""

from __future__ import annotations

from typing import Literal

import torch

from .reference import dequantize_int4_expert, fused_moe_ref

Backend = Literal["cute", "triton", "monomoe"]


def prepare_w4a16_weights(
    w13_packed: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scales: torch.Tensor,
    *,
    backend: Backend = "cute",
    fuse_swiglu: bool = True,
    group_size: int = 128,
    block_size_k: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack compressed-tensors INT4 weights and scales for the selected backend."""
    if backend == "cute":
        from .cute_backend.repack import prepare_w4a16_weights as _prep_cute

        return _prep_cute(
            w13_packed,
            w13_scales,
            w2_packed,
            w2_scales,
            fuse_swiglu=fuse_swiglu,
            group_size=group_size,
        )
    if backend == "triton":
        from .triton_backend.repack import prepare_w4a16_weights as _prep_triton

        return _prep_triton(
            w13_packed,
            w13_scales,
            w2_packed,
            w2_scales,
            fuse_swiglu=fuse_swiglu,
            block_size_k=block_size_k,
        )
    if backend == "monomoe":
        from .monomoe_backend.repack import prepare_w4a16_weights as _prep_monomoe

        return _prep_monomoe(
            w13_packed,
            w13_scales,
            w2_packed,
            w2_scales,
            fuse_swiglu=fuse_swiglu,
            group_size=group_size,
        )
    raise ValueError(f"Unknown backend: {backend!r} (expected 'cute', 'triton', or 'monomoe')")


def fused_moe(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    w13_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    backend: Backend = "cute",
    **kwargs,
) -> torch.Tensor:
    """Run W4A16 Fused MoE using the selected backend."""
    if backend == "cute":
        from .cute_backend.moe import fused_moe as _fused_cute

        return _fused_cute(hidden, w13, w13_scales, w2, w2_scales, topk_weights, topk_ids, **kwargs)
    if backend == "triton":
        from .triton_backend.moe import fused_moe as _fused_triton

        return _fused_triton(
            hidden, w13, w13_scales, w2, w2_scales, topk_weights, topk_ids, **kwargs
        )
    if backend == "monomoe":
        from .monomoe_backend.moe import fused_moe as _fused_monomoe

        return _fused_monomoe(
            hidden, w13, w13_scales, w2, w2_scales, topk_weights, topk_ids, **kwargs
        )
    raise ValueError(f"Unknown backend: {backend!r} (expected 'cute', 'triton', or 'monomoe')")


def __getattr__(name: str):
    if name == "moe_align_block_size":
        from .ops.align import moe_align_block_size

        return moe_align_block_size
    if name == "silu_and_mul":
        from .ops.activation import silu_and_mul

        return silu_and_mul
    if name == "fused_moe_cute":
        from .cute_backend.moe import fused_moe

        return fused_moe
    if name == "fused_moe_triton":
        from .triton_backend.moe import fused_moe

        return fused_moe
    if name == "fused_moe_monomoe":
        from .monomoe_backend.moe import fused_moe

        return fused_moe
    if name == "prepare_w4a16_weights_cute":
        from .cute_backend.repack import prepare_w4a16_weights as _fn

        return _fn
    if name == "prepare_w4a16_weights_triton":
        from .triton_backend.repack import prepare_w4a16_weights as _fn

        return _fn
    if name == "prepare_w4a16_weights_monomoe":
        from .monomoe_backend.repack import prepare_w4a16_weights as _fn

        return _fn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Backend",
    "dequantize_int4_expert",
    "fused_moe",
    "fused_moe_cute",
    "fused_moe_monomoe",
    "fused_moe_ref",
    "fused_moe_triton",
    "moe_align_block_size",
    "prepare_w4a16_weights",
    "prepare_w4a16_weights_cute",
    "prepare_w4a16_weights_monomoe",
    "prepare_w4a16_weights_triton",
    "silu_and_mul",
]
