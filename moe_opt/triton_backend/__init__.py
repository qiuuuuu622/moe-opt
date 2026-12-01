"""Triton SM90 PTX W4A16 Fused MoE backend."""

from .repack import interleave_w13, prepare_w4a16_weights, repack_w4a16_kn


def __getattr__(name: str):
    if name == "invoke_fused_moe_gemm":
        from .gemm import invoke_fused_moe_gemm

        return invoke_fused_moe_gemm
    if name in ("fused_moe", "select_split_k"):
        from . import moe

        return getattr(moe, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "fused_moe",
    "interleave_w13",
    "invoke_fused_moe_gemm",
    "prepare_w4a16_weights",
    "repack_w4a16_kn",
    "select_split_k",
]
