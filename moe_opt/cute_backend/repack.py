"""Offline weight and scale repacking for Hopper SM90 WGMMA m64n8k16 RS W4A16 MoE.

The kernel computes the transposed product ``D^T[BN, BM] = W[BN, BK] @ A^T[BK, BM]``:
- Operand A (RMEM): dequantized weights ``W`` (K-major, ``M_wgmma = 64`` along ``N``).
- Operand B (SMEM): activations ``A`` (K-major, ``N_wgmma = BM = 8`` along token dimension).

For each ``m64n8k16`` atom, warpgroup thread ``tid = warp*32 + g*4 + t`` holds 8 INT4 weights
packed into one ``uint32`` whose nibble order matches the 4 ``bf16x2`` operand registers
``(a0, a1, a2, a3)`` directly after bitwise unpacking.
"""

from __future__ import annotations

import torch


def interleave_w13_block8(w13: torch.Tensor) -> torch.Tensor:
    """Interleave ``[E, 2I, ...]`` in 8-row blocks: ``[gate_0..7, up_0..7, ...]``.

    Matches the ``wgmma.m64n8k16`` accumulator thread layout where each thread owns
    ``(row, row + 8)`` as ``(d0, d2)`` and ``(d1, d3)``, enabling register-only SwiGLU
    without warp shuffles or shared memory.
    """
    num_experts, two_i = w13.shape[:2]
    rest = w13.shape[2:]
    intermediate_size = two_i // 2
    assert intermediate_size % 8 == 0, f"I={intermediate_size} must be divisible by 8"
    w = w13.view(num_experts, 2, intermediate_size // 8, 8, *rest)
    return w.permute(0, 2, 1, 3, *range(4, w.ndim)).reshape(num_experts, two_i, *rest).contiguous()


def repack_w4a16_wgmma(w_packed: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Repack compressed-tensors ``[E, N, K // 8]`` int32 to ``[E, N // 64, K // 16, 128]`` uint32.

    Each ``(e, m_blk, k_blk)`` atom occupies 512 B (128 B TMA aligned). Element ``tid`` in
    ``[0, 128)`` stores the 8 unsigned 4-bit weights (offset +8) consumed by warpgroup thread ``tid``:
      - bits ``[ 3: 0], [19:16]`` -> ``a0`` ``(m = 16*w + g,     k = 2*t + {0, 1})``
      - bits ``[ 7: 4], [23:20]`` -> ``a2`` ``(m = 16*w + g,     k = 2*t + {8, 9})``
      - bits ``[11: 8], [27:24]`` -> ``a1`` ``(m = 16*w + g + 8, k = 2*t + {0, 1})``
      - bits ``[15:12], [31:28]`` -> ``a3`` ``(m = 16*w + g + 8, k = 2*t + {8, 9})``
    """
    u8 = w_packed.contiguous().view(torch.uint8)
    num_experts, n_dim, k_half = u8.shape
    k_dim = k_half * 2
    assert n_dim % 64 == 0, f"N={n_dim} must be divisible by 64"
    assert k_dim % 16 == 0 and k_dim % group_size == 0, (
        f"K={k_dim} must be divisible by 16 and group_size={group_size}"
    )

    lo = u8 & 0xF
    hi = (u8 >> 4) & 0xF
    q = torch.stack((lo, hi), dim=-1).reshape(num_experts, n_dim, k_dim)

    # Split N -> (N//64, warp=4, half_m=2, g=8) and K -> (K//16, half_k=2, t=4, pair=2).
    q = q.view(num_experts, n_dim // 64, 4, 2, 8, k_dim // 16, 2, 4, 2)
    # Order as [E, N//64, K//16, warp, g, t, pair, half_m, half_k].
    q = q.permute(0, 1, 5, 2, 4, 7, 8, 3, 6).contiguous()

    q8 = q.reshape(num_experts, n_dim // 64, k_dim // 16, 128, 8).to(torch.int64)
    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=q.device)
    packed_i32 = (q8 << shifts).sum(dim=-1).to(torch.int32).contiguous()
    if hasattr(torch, "uint32"):
        return packed_i32.view(torch.uint32)
    return packed_i32


def repack_scales_wgmma(scales: torch.Tensor) -> torch.Tensor:
    """Repack ``[E, N, K // g]`` bf16 scales to 128B-aligned ``[E, N // 64, K // g, 64]`` bf16."""
    num_experts, n_dim, num_groups = scales.shape
    assert n_dim % 64 == 0, f"N={n_dim} must be divisible by 64"
    return scales.view(num_experts, n_dim // 64, 64, num_groups).permute(0, 1, 3, 2).contiguous()


def prepare_w4a16_weights(
    w13_packed: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scales: torch.Tensor,
    fuse_swiglu: bool = True,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack W13 and W2 weights and scales for the Hopper SM90 CuTe DSL backend."""
    if fuse_swiglu:
        w13_p = interleave_w13_block8(w13_packed)
        w13_s = interleave_w13_block8(w13_scales)
    else:
        w13_p = w13_packed
        w13_s = w13_scales

    w13_wgmma = repack_w4a16_wgmma(w13_p, group_size=group_size)
    w13_s_wgmma = repack_scales_wgmma(w13_s)
    w2_wgmma = repack_w4a16_wgmma(w2_packed, group_size=group_size)
    w2_s_wgmma = repack_scales_wgmma(w2_scales)
    return w13_wgmma, w13_s_wgmma, w2_wgmma, w2_s_wgmma
