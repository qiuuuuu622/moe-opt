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
):
    
    pid = tl.program_id(axis=0)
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
    
    offs_slot = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    task_ids = tl.load(sorted_task_ids_ptr + offs_slot).to(tl.int64)
    task_mask = task_ids < num_valid_tasks
    
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
    offs_k_half = tl.arange(0, BLOCK_SIZE_K // 2).to(tl.int64)
    
    # Indexed gemm 间接寻址
    a_ptrs = a_ptr + (task_ids // TOP_K_DIV)[:, None] * stride_am + offs_k[None, :] * stride_ak
    # b shape [E, N, K//2]
    b_ptrs = b_ptr + eid * stride_be + offs_n[:, None] * stride_bn + offs_k_half[None, :] * stride_bk
    # b scale [E, K//g, N] 
    b_scale_base = b_scale_str + eid * stride_bse + offs_n * stride_bsn
    
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    
    for k_start in range(0, K, BLOCK_SIZE_K):
        k_mask = (k_start + offs_k) < K
        k_half_mask = (k_start // 2 + offs_k_half) < K // 2
        a = tl.load(a_ptrs, mask = task_mask[:, None] & k_mask[None, :], other = 0.0)
        b_packed = tl.load(b_ptrs, mask = k_half_mask[None, :], other = 0) # [BN, BK//2] uint8
        
        b_lo = b_packed & 0xF
        b_hi = (b_packed >> 4) & 0xF
        b_u4 = tl.interleave(b_lo, b_hi).T  #  [BK, BN]
        
        g_idx = k_start // QUANT_GROUP_SIZE # 属于第一个量化组
        b_scale = tl.load(b_scale_base + g_idx * stride_bsk) # [BN]
        b = ((b_u4.to(a.dtype) - 8.0) * b_scale[None, :]).to(a.dtype)
        
        acc = tl.dot(a, b, acc = acc)
        a_ptrs += stride_ak * BLOCK_SIZE_K
        b_ptrs += stride_bk * (BLOCK_SIZE_K // 2)
    
    
    if FUSE_SWIGLU:
        gate, up = tl.split(tl.reshape(acc, (BLOCK_SIZE_M, BLOCK_SIZE_N // 2, 2)))
        out = (gate * up / (1.0 + tl.exp(-gate))).to(c_ptr.dtype.element_ty)  # silu(g) * u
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
    a: torch.Tensor,            # [T, H] 
    b: torch.Tensor,            # [E, N, K // 2] 
    b_scale: torch.Tensor,      # [E, K // group_size, N]
    c: torch.Tensor,            # [num_tasks, N]
    topk_weights: torch.Tensor,
    sorted_task_ids: torch.Tensor,
    block_expert_ids: torch.Tensor,
    num_padded_rows: torch.Tensor,
    top_k_div: int,
    mul_routed_weight: bool,
    fuse_swiglu: bool = False,
    group_size: int = 128,
    block_size_m: int = 16,
    block_size_n: int = 64,
    block_size_k: int = 64,
    group_size_m: int = 8,
):
    assert b.dtype == torch.uint8, f"Expected packed uint8 weight, got {b.dtype}"
    E, N, K_half = b.shape
    K = K_half * 2                                 
    assert group_size % block_size_k == 0 and K % group_size == 0
    assert b_scale.shape == (E, K // group_size, N)

    EM = sorted_task_ids.numel()
    num_valid_tasks = c.shape[0]
    grid = (triton.cdiv(EM, block_size_m) * triton.cdiv(N, block_size_n),)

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
        b.stride(1),
        b.stride(2),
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
        num_warps=4,
        num_stages=3,
    )    
    