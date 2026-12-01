import torch
import triton
import triton.language as tl


@triton.jit
def fused_moe_kernel(
    a_ptr, b_ptr, b_scale_str, c_ptr,
    topk_weights_ptr,       # [num_tasks]
    sorted_task_ids_ptr,    # [EM]
    block_expert_ids_ptr,   # [EM // BLOCK_SIZE_M]
    num_padded_rows_ptr,    # [1]
    N, K, EM,
    num_valid_tasks,        # num_tasks = T * top_k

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

    HALF_BK: tl.constexpr = BLOCK_SIZE_K // 2
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k0 = tl.arange(0, HALF_BK).to(tl.int64)
    offs_k1 = HALF_BK + offs_k0

    # Indexed GEMM 间接寻址；b 为 [E, K // 2, N]（N 维连续）
    a_ptrs0 = a_ptr + (task_ids // TOP_K_DIV)[:, None] * stride_am + (k_begin_i64 + offs_k0)[None, :] * stride_ak
    a_ptrs1 = a_ptr + (task_ids // TOP_K_DIV)[:, None] * stride_am + (k_begin_i64 + offs_k1)[None, :] * stride_ak
    b_ptrs = b_ptr + eid * stride_be + (k_begin_i64 // 2 + offs_k0)[:, None] * stride_bk + offs_n[None, :] * stride_bn
    # b_scale 为 [E, K // g, N]
    b_scale_base = b_scale_str + eid * stride_bse + offs_n * stride_bsn

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k_start in range(k_begin, k_end, BLOCK_SIZE_K):
        a0 = tl.load(a_ptrs0, mask=task_mask[:, None], other=0.0)
        a1 = tl.load(a_ptrs1, mask=task_mask[:, None], other=0.0)
        b_packed = tl.load(b_ptrs)

        g_idx = k_start // QUANT_GROUP_SIZE
        b_scale = tl.load(b_scale_base + g_idx * stride_bsk)

        # 零 I2F 位运算反量化（BF16 指数位注入 0x4300 = 128.0，减 136.0 = 128 + 8）
        b0 = (
            ((b_packed & 0xF).to(tl.uint16) | 0x4300).to(tl.bfloat16, bitcast=True)
            - 136.0
        ) * b_scale[None, :]
        acc = tl.dot(a0, b0.to(a_ptr.dtype.element_ty), acc=acc)

        b1 = (
            (((b_packed >> 4) & 0xF).to(tl.uint16) | 0x4300).to(tl.bfloat16, bitcast=True)
            - 136.0
        ) * b_scale[None, :]
        acc = tl.dot(a1, b1.to(a_ptr.dtype.element_ty), acc=acc)

        a_ptrs0 += BLOCK_SIZE_K * stride_ak
        a_ptrs1 += BLOCK_SIZE_K * stride_ak
        b_ptrs += HALF_BK * stride_bk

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
    a: torch.Tensor,            # [T, H] or [num_tasks, I]
    b: torch.Tensor,            # [E, K // 2, N] uint8 (N contiguous)
    b_scale: torch.Tensor,      # [E, K // group_size, N]
    c: torch.Tensor,            # [num_tasks, N] or [T, H] fp32 when split_k > 1 & out_top_k_div = top_k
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
):
    assert b.dtype == torch.uint8, f"Expected packed uint8 weight, got {b.dtype}"
    assert a.dtype == torch.bfloat16 and b_scale.dtype == torch.bfloat16, "BF16 bit-hack dequant requires bfloat16"
    E, K_half, N = b.shape
    K = K_half * 2
    assert block_size_k % 32 == 0 and K % block_size_k == 0
    assert group_size % block_size_k == 0 and K % group_size == 0
    assert b_scale.shape == (E, K // group_size, N)
    if split_k > 1:
        assert not fuse_swiglu, "SPLIT_K > 1 cannot fuse SwiGLU inside GEMM1"
        assert c.dtype == torch.float32, "SPLIT_K > 1 expects a zeroed float32 output buffer"

    EM = sorted_task_ids.numel()
    num_valid_tasks = topk_weights.numel()
    assert c.shape[0] * out_top_k_div == num_valid_tasks

    grid = (
        triton.cdiv(EM, block_size_m) * triton.cdiv(N, block_size_n),
        split_k,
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
        N,
        K,
        EM,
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
        BLOCK_SIZE_N=block_size_n,
        BLOCK_SIZE_K=block_size_k,
        GROUP_SIZE_M=group_size_m,
        SPLIT_K=split_k,
        OUT_TOP_K_DIV=out_top_k_div,
        num_warps=4,
        num_stages=3,
    )
