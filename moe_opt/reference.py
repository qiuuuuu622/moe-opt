"""FP32 reference implementation for compressed-tensors symmetric INT4 W4A16 MoE."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def dequantize_int4_expert(
    w_packed_e: torch.Tensor,
    w_scale_e: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Dequantize a single expert's packed INT4 weight to FP32.

    Args:
        w_packed_e: ``[N, K // 8]`` int32 packed nibbles (offset +8, little-endian).
        w_scale_e: ``[N, K // group_size]`` bf16/fp16/fp32 group scales.
        group_size: Quantization group size along ``K``.

    Returns:
        ``[N, K]`` float32 weight matrix.
    """
    u8 = w_packed_e.contiguous().view(torch.uint8)
    n_dim, half_k = u8.shape
    k_dim = half_k * 2
    lo = (u8 & 0xF).to(torch.float32) - 8.0
    hi = ((u8 >> 4) & 0xF).to(torch.float32) - 8.0
    w_q = torch.stack((lo, hi), dim=-1).reshape(n_dim, k_dim // group_size, group_size)
    return (w_q * w_scale_e.float().unsqueeze(-1)).reshape(n_dim, k_dim)


def fused_moe_ref(
    hidden: torch.Tensor,
    w13_packed: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Reference W4A16 SwiGLU MoE computed in FP32 and cast back to ``hidden.dtype``.

    Args:
        hidden: ``[T, H]`` activation tensor.
        w13_packed: ``[E, 2I, H // 8]`` int32 gate+up weights.
        w13_scales: ``[E, 2I, H // group_size]`` scales.
        w2_packed: ``[E, H, I // 8]`` int32 down weights.
        w2_scales: ``[E, H, I // group_size]`` scales.
        topk_weights: ``[T, top_k]`` routing weights.
        topk_ids: ``[T, top_k]`` expert indices.
        group_size: Quantization group size along ``K``.
    """
    num_tokens, hidden_size = hidden.shape
    out = torch.zeros((num_tokens, hidden_size), dtype=torch.float32, device=hidden.device)
    for eid in topk_ids.unique().tolist():
        tok, k_idx = (topk_ids == eid).nonzero(as_tuple=True)
        w13_e = dequantize_int4_expert(w13_packed[eid], w13_scales[eid], group_size)
        w2_e = dequantize_int4_expert(w2_packed[eid], w2_scales[eid], group_size)
        gate_up = hidden[tok].float() @ w13_e.T
        gate, up = gate_up.chunk(2, dim=-1)
        down = (F.silu(gate) * up) @ w2_e.T
        out.index_add_(0, tok, down * topk_weights[tok, k_idx, None].float())
    return out.to(hidden.dtype)
