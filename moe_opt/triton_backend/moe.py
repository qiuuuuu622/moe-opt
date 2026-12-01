"""End-to-end Triton W4A16 Fused MoE entrypoint."""

from __future__ import annotations

from contextlib import nullcontext

import torch
import triton

from ..ops.activation import silu_and_mul
from ..ops.align import moe_align_block_size
from .gemm import invoke_fused_moe_gemm


def _nvtx_range(name: str, enabled: bool):
    return torch.cuda.nvtx.range(name) if enabled else nullcontext()


def select_split_k(
    num_tokens: int,
    top_k: int,
    n_dim: int,
    k_dim: int,
    bn: int,
    bk: int,
    num_sms: int,
) -> int:
    """Choose a power-of-two Split-K factor to maintain >= 2 CTAs/SM while keeping >= 4 K-iters/split."""
    est_ctas = num_tokens * top_k * triton.cdiv(n_dim, bn)
    if est_ctas >= num_sms * 2:
        return 1
    max_sk = max(1, k_dim // (4 * bk))
    target_sk = triton.next_power_of_2(triton.cdiv(num_sms * 2, max(est_ctas, 1)))
    return min(target_sk, max_sk, 8)


def fused_moe(
    hidden: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    group_size: int = 128,
    fuse_swiglu: bool = True,
    block_size_m: int = 16,
    block_size_n: int = 128,
    block_size_k: int = 64,
    split_k1: int | None = None,
    split_k2: int | None = None,
    nvtx: bool = False,
) -> torch.Tensor:
    """Run end-to-end W4A16 SwiGLU MoE with the Triton SM90 PTX backend.

    Args:
        hidden: ``[T, H]`` bf16 activations.
        w13_u8: ``[E, H // 2, 2I]`` uint8 repacked gate+up weights.
        w13_scales: ``[E, H // g, 2I]`` bf16 scales.
        w2_u8: ``[E, I // 2, H]`` uint8 repacked down weights.
        w2_scales: ``[E, I // g, H]`` bf16 scales.
        topk_weights: ``[T, top_k]`` fp32 routing weights.
        topk_ids: ``[T, top_k]`` int32 expert indices.
    """
    num_tokens, hidden_size = hidden.shape
    top_k = topk_ids.shape[1]
    num_experts, _, two_i = w13_u8.shape
    intermediate_size = two_i // 2
    num_tasks = num_tokens * top_k

    num_sms = torch.cuda.get_device_properties(hidden.device).multi_processor_count
    if split_k1 is None:
        split_k1 = select_split_k(num_tokens, top_k, two_i, hidden_size, block_size_n, block_size_k, num_sms)
    if split_k2 is None:
        split_k2 = select_split_k(num_tokens, top_k, hidden_size, intermediate_size, block_size_n, block_size_k, num_sms)

    with _nvtx_range("triton_align", nvtx):
        sorted_ids, blk_eids, n_pad = moe_align_block_size(topk_ids, block_size_m, num_experts)
    tw = topk_weights.reshape(-1).contiguous()
    common = dict(
        sorted_task_ids=sorted_ids,
        block_expert_ids=blk_eids,
        num_padded_rows=n_pad,
        group_size=group_size,
        block_size_m=block_size_m,
        block_size_n=block_size_n,
        block_size_k=block_size_k,
    )

    if split_k1 > 1:
        cache1 = torch.zeros((num_tasks, two_i), dtype=torch.float32, device=hidden.device)
        with _nvtx_range("triton_gemm1_splitk", nvtx):
            invoke_fused_moe_gemm(
                hidden,
                w13_u8,
                w13_scales,
                cache1,
                tw,
                top_k_div=top_k,
                mul_routed_weight=False,
                fuse_swiglu=False,
                split_k=split_k1,
                out_top_k_div=1,
                **common,
            )
        with _nvtx_range("triton_silu_mul", nvtx):
            act = silu_and_mul(cache1, interleaved=fuse_swiglu, out_dtype=hidden.dtype)
    elif fuse_swiglu:
        act = torch.empty((num_tasks, intermediate_size), dtype=hidden.dtype, device=hidden.device)
        with _nvtx_range("triton_gemm1_fused", nvtx):
            invoke_fused_moe_gemm(
                hidden,
                w13_u8,
                w13_scales,
                act,
                tw,
                top_k_div=top_k,
                mul_routed_weight=False,
                fuse_swiglu=True,
                split_k=1,
                out_top_k_div=1,
                **common,
            )
    else:
        cache1 = torch.empty((num_tasks, two_i), dtype=hidden.dtype, device=hidden.device)
        with _nvtx_range("triton_gemm1", nvtx):
            invoke_fused_moe_gemm(
                hidden,
                w13_u8,
                w13_scales,
                cache1,
                tw,
                top_k_div=top_k,
                mul_routed_weight=False,
                fuse_swiglu=False,
                split_k=1,
                out_top_k_div=1,
                **common,
            )
        with _nvtx_range("triton_silu_mul", nvtx):
            act = silu_and_mul(cache1, interleaved=False)

    if split_k2 > 1:
        out_fp32 = torch.zeros((num_tokens, hidden_size), dtype=torch.float32, device=hidden.device)
        with _nvtx_range("triton_gemm2_splitk", nvtx):
            invoke_fused_moe_gemm(
                act,
                w2_u8,
                w2_scales,
                out_fp32,
                tw,
                top_k_div=1,
                mul_routed_weight=True,
                fuse_swiglu=False,
                split_k=split_k2,
                out_top_k_div=top_k,
                **common,
            )
        with _nvtx_range("triton_cast_out", nvtx):
            return out_fp32.to(hidden.dtype)

    out = torch.empty((num_tasks, hidden_size), dtype=hidden.dtype, device=hidden.device)
    with _nvtx_range("triton_gemm2", nvtx):
        invoke_fused_moe_gemm(
            act,
            w2_u8,
            w2_scales,
            out,
            tw,
            top_k_div=1,
            mul_routed_weight=True,
            fuse_swiglu=False,
            split_k=1,
            out_top_k_div=1,
            **common,
        )
    with _nvtx_range("triton_reduce_sum", nvtx):
        return out.view(num_tokens, top_k, hidden_size).sum(dim=1)
