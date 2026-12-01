"""Autotuned Triton W4A16 Indexed-MoE GEMM with SM90 PTX bf16x2 dequantization."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _dequant_lo_bf16x2(b_packed, b_scale_2d):
    """Dequantize low nibbles of two uint8 values to bf16x2: ``((q & 0xF) - 8) * scale``."""
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 x, t, mask, base, zp, zero;
            mov.b32       zero, 0;
            mov.b32       mask, 0x000F000F;
            mov.b32       base, 0x43004300;
            mov.b32       zp,   0x43084308;
            cvt.u32.u16   x, $1;
            prmt.b32      t, x, zero, 0x4140;
            lop3.b32      t, t, mask, base, 0xEA;
            sub.bf16x2    t, t, zp;
            mul.bf16x2    $0, t, $2;
        }
        """,
        constraints="=r,h,r",
        args=[b_packed, b_scale_2d],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _dequant_hi_bf16x2(b_packed, b_scale_2d):
    """Dequantize high nibbles of two uint8 values to bf16x2: ``(((q >> 4) & 0xF) - 8) * scale``."""
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 x, t, mask, base, zp, zero;
            mov.b32       zero, 0;
            mov.b32       mask, 0x000F000F;
            mov.b32       base, 0x43004300;
            mov.b32       zp,   0x43084308;
            cvt.u32.u16   x, $1;
            prmt.b32      t, x, zero, 0x4140;
            shr.b32       t, t, 4;
            lop3.b32      t, t, mask, base, 0xEA;
            sub.bf16x2    t, t, zp;
            mul.bf16x2    $0, t, $2;
        }
        """,
        constraints="=r,h,r",
        args=[b_packed, b_scale_2d],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=2,
    )


def _get_autotune_configs() -> list[triton.Config]:
    return [
        triton.Config({"BLOCK_SIZE_N": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_SIZE_N": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_SIZE_N": 128, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_SIZE_N": 128, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_SIZE_N": 128, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE_N": 128, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_SIZE_N": 256, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE_N": 256, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=4),
    ]


@triton.autotune(
    configs=_get_autotune_configs(),
    key=["N", "K", "EM", "FUSE_SWIGLU", "SPLIT_K"],
    reset_to_zero=["c_ptr"],
)
@triton.jit
def fused_moe_kernel(
    a_ptr,
    b_ptr,
    b_scale_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_task_ids_ptr,
    block_expert_ids_ptr,
    num_padded_rows_ptr,
    N,
    K,
    EM,
    num_valid_tasks,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_cm,
    stride_cn,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    QUANT_GROUP_SIZE: tl.constexpr,
    FUSE_SWIGLU: tl.constexpr,
    TOP_K_DIV: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    OUT_TOP_K_DIV: tl.constexpr,
):
    """Indexed-MoE W4A16 GEMM with optional Split-K reduction and fused SwiGLU epilogue."""
    pid = tl.program_id(axis=0)
    pid_k = tl.program_id(axis=1)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(GROUP_SIZE_M, num_pid_m - first_pid_m)
    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_padded_rows = tl.load(num_padded_rows_ptr)
    if pid_m * BLOCK_SIZE_M >= num_padded_rows:
        return

    eid = tl.load(block_expert_ids_ptr + pid_m).to(tl.int64)
    if eid == -1:
        return

    k_per_split = tl.cdiv(K // BLOCK_SIZE_K, SPLIT_K) * BLOCK_SIZE_K
    k_begin = pid_k * k_per_split
    if k_begin >= K:
        return
    k_end = tl.minimum(k_begin + k_per_split, K)
    k_begin_i64 = k_begin.to(tl.int64)

    offs_slot = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    task_ids = tl.load(sorted_task_ids_ptr + offs_slot).to(tl.int64)
    task_mask = task_ids < num_valid_tasks

    half_bk: tl.constexpr = BLOCK_SIZE_K // 2
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k0 = tl.arange(0, half_bk).to(tl.int64)
    offs_k1 = half_bk + offs_k0

    a_ptrs0 = a_ptr + (task_ids // TOP_K_DIV)[:, None] * stride_am + (k_begin_i64 + offs_k0)[None, :] * stride_ak
    a_ptrs1 = a_ptr + (task_ids // TOP_K_DIV)[:, None] * stride_am + (k_begin_i64 + offs_k1)[None, :] * stride_ak
    b_ptrs = b_ptr + eid * stride_be + (k_begin_i64 // 2 + offs_k0)[:, None] * stride_bk + offs_n[None, :] * stride_bn
    b_scale_base = b_scale_ptr + eid * stride_bse + offs_n * stride_bsn

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k_start in range(k_begin, k_end, BLOCK_SIZE_K):
        a0 = tl.load(a_ptrs0, mask=task_mask[:, None], other=0.0, eviction_policy="evict_last")
        a1 = tl.load(a_ptrs1, mask=task_mask[:, None], other=0.0, eviction_policy="evict_last")
        b_packed = tl.load(b_ptrs, eviction_policy="evict_first")

        g_idx = k_start // QUANT_GROUP_SIZE
        b_scale = tl.load(b_scale_base + g_idx * stride_bsk, eviction_policy="evict_last")
        b_scale_2d = tl.broadcast_to(b_scale[None, :], (half_bk, BLOCK_SIZE_N))

        b0 = _dequant_lo_bf16x2(b_packed, b_scale_2d)
        acc = tl.dot(a0, b0, acc=acc)

        b1 = _dequant_hi_bf16x2(b_packed, b_scale_2d)
        acc = tl.dot(a1, b1, acc=acc)

        a_ptrs0 += BLOCK_SIZE_K * stride_ak
        a_ptrs1 += BLOCK_SIZE_K * stride_ak
        b_ptrs += half_bk * stride_bk

    if SPLIT_K > 1:
        if MUL_ROUTED_WEIGHT:
            w = tl.load(topk_weights_ptr + task_ids, mask=task_mask, other=0.0).to(tl.float32)
            acc = acc * w[:, None]
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
        row_ids = task_ids // OUT_TOP_K_DIV
        c_ptrs = c_ptr + row_ids[:, None] * stride_cm + offs_cn[None, :] * stride_cn
        c_mask = task_mask[:, None] & (offs_cn < N)[None, :]
        tl.atomic_add(c_ptrs, acc, mask=c_mask)

    elif FUSE_SWIGLU:
        gate, up = tl.split(tl.reshape(acc, (BLOCK_SIZE_M, BLOCK_SIZE_N // 2, 2)))
        out = (gate * up / (1.0 + tl.exp(-gate))).to(c_ptr.dtype.element_ty)
        offs_cn = pid_n * (BLOCK_SIZE_N // 2) + tl.arange(0, BLOCK_SIZE_N // 2).to(tl.int64)
        c_ptrs = c_ptr + task_ids[:, None] * stride_cm + offs_cn[None, :] * stride_cn
        c_mask = task_mask[:, None] & (offs_cn < N // 2)[None, :]
        tl.store(c_ptrs, out, mask=c_mask)

    else:
        if MUL_ROUTED_WEIGHT:
            w = tl.load(topk_weights_ptr + task_ids, mask=task_mask, other=0.0).to(tl.float32)
            acc = acc * w[:, None]
        acc = acc.to(c_ptr.dtype.element_ty)

        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
        c_ptrs = c_ptr + task_ids[:, None] * stride_cm + offs_cn[None, :] * stride_cn
        c_mask = task_mask[:, None] & (offs_cn < N)[None, :]
        tl.store(c_ptrs, acc, mask=c_mask)


def invoke_fused_moe_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    c: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_task_ids: torch.Tensor,
    block_expert_ids: torch.Tensor,
    num_padded_rows: torch.Tensor,
    top_k_div: int,
    mul_routed_weight: bool,
    fuse_swiglu: bool = False,
    group_size: int = 128,
    block_size_m: int = 16,
    block_size_n: int = 128,
    block_size_k: int = 64,
    group_size_m: int = 8,
    split_k: int = 1,
    out_top_k_div: int = 1,
) -> None:
    """Launch ``fused_moe_kernel`` for a single MoE projection.

    Args:
        a: ``[T, H]`` or ``[num_tasks, I]`` bf16 activations.
        b: ``[E, K // 2, N]`` uint8 repacked weights (``N`` contiguous).
        b_scale: ``[E, K // group_size, N]`` bf16 group scales.
        c: ``[num_tasks, N]`` (or ``[num_tasks, N // 2]`` when ``fuse_swiglu=True``;
            zeroed fp32 buffer when ``split_k > 1``).
        block_size_n: Ignored at runtime (selected by ``@triton.autotune``); kept for API symmetry.
        group_size_m: Ignored at runtime (selected by ``@triton.autotune``); kept for API symmetry.
    """
    del block_size_n, group_size_m
    assert b.dtype == torch.uint8, f"Expected packed uint8 weight, got {b.dtype}"
    assert a.dtype == torch.bfloat16 and b_scale.dtype == torch.bfloat16, "PTX bf16x2 dequant requires bfloat16"
    num_experts, k_half, n_dim = b.shape
    k_dim = k_half * 2
    assert block_size_k % 32 == 0 and k_dim % block_size_k == 0
    assert group_size % block_size_k == 0 and k_dim % group_size == 0
    assert b_scale.shape == (num_experts, k_dim // group_size, n_dim)
    if split_k > 1:
        assert not fuse_swiglu, "SPLIT_K > 1 cannot fuse SwiGLU inside GEMM1"
        assert c.dtype == torch.float32, "SPLIT_K > 1 expects a zeroed float32 output buffer"

    em = sorted_task_ids.numel()
    num_valid_tasks = topk_weights.numel()
    assert c.shape[0] * out_top_k_div == num_valid_tasks

    def grid(meta):
        return (
            triton.cdiv(em, meta["BLOCK_SIZE_M"]) * triton.cdiv(n_dim, meta["BLOCK_SIZE_N"]),
            meta["SPLIT_K"],
        )

    fused_moe_kernel[grid](
        a,
        b,
        b_scale,
        c,
        topk_weights,
        sorted_task_ids,
        block_expert_ids,
        num_padded_rows,
        n_dim,
        k_dim,
        em,
        num_valid_tasks,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(2),
        b.stride(1),
        b_scale.stride(0),
        b_scale.stride(1),
        b_scale.stride(2),
        c.stride(0),
        c.stride(1),
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        FUSE_SWIGLU=fuse_swiglu,
        TOP_K_DIV=top_k_div,
        QUANT_GROUP_SIZE=group_size,
        BLOCK_SIZE_M=block_size_m,
        BLOCK_SIZE_K=block_size_k,
        SPLIT_K=split_k,
        OUT_TOP_K_DIV=out_top_k_div,
    )
