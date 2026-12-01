"""Hopper SM90 CuTe DSL W4A16 Fused MoE backend."""

from .repack import (
    interleave_w13_block8,
    prepare_w4a16_weights,
    repack_scales_wgmma,
    repack_w4a16_wgmma,
)


def __getattr__(name: str):
    if name in ("fused_moe", "invoke_cute_moe_gemm"):
        from . import moe

        return getattr(moe, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "fused_moe",
    "interleave_w13_block8",
    "invoke_cute_moe_gemm",
    "prepare_w4a16_weights",
    "repack_scales_wgmma",
    "repack_w4a16_wgmma",
]
