"""Offline weight repacking for the Triton W4A16 MoE backend."""

from __future__ import annotations

import torch


def repack_w4a16_kn(w_packed: torch.Tensor, block_size_k: int = 64) -> torch.Tensor:
    """Repack compressed-tensors ``[E, N, K // 8]`` int32 to ``[E, K // 2, N]`` uint8.

    Within each ``block_size_k`` slice, the low nibble stores ``[0, block_size_k // 2)``
    and the high nibble stores ``[block_size_k // 2, block_size_k)``, with ``N`` contiguous
    for coalesced loads and direct two-half dequantization.
    """
    u8 = w_packed.contiguous().view(torch.uint8)
    num_experts, n_dim, k_half = u8.shape
    k_dim = k_half * 2
    assert block_size_k % 32 == 0 and k_dim % block_size_k == 0, (
        f"K={k_dim} must be divisible by block_size_k={block_size_k} (multiple of 32)"
    )
    half_bk = block_size_k // 2

    lo = u8 & 0xF
    hi = (u8 >> 4) & 0xF
    q = torch.stack((lo, hi), dim=-1).reshape(num_experts, n_dim, k_dim // block_size_k, 2, half_bk)
    packed = (q[..., 0, :] | (q[..., 1, :] << 4)).reshape(num_experts, n_dim, k_half)
    return packed.transpose(1, 2).contiguous()


def interleave_w13(w13: torch.Tensor) -> torch.Tensor:
    """Interleave ``[E, 2I, K]`` as ``[g0, u0, g1, u1, ...]`` for fused SwiGLU epilogue."""
    num_experts, two_i, k_dim = w13.shape
    return w13.view(num_experts, 2, two_i // 2, k_dim).transpose(1, 2).reshape(num_experts, two_i, k_dim).contiguous()


def prepare_w4a16_weights(
    w13_packed: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scales: torch.Tensor,
    fuse_swiglu: bool = True,
    block_size_k: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack W13 and W2 weights and scales to ``[E, K // 2, N]`` / ``[E, K // g, N]``."""
    if fuse_swiglu:
        w13_u8 = repack_w4a16_kn(interleave_w13(w13_packed), block_size_k=block_size_k)
        w13_s = interleave_w13(w13_scales).transpose(1, 2).contiguous()
    else:
        w13_u8 = repack_w4a16_kn(w13_packed, block_size_k=block_size_k)
        w13_s = w13_scales.transpose(1, 2).contiguous()

    w2_u8 = repack_w4a16_kn(w2_packed, block_size_k=block_size_k)
    w2_s = w2_scales.transpose(1, 2).contiguous()
    return w13_u8, w13_s, w2_u8, w2_s
