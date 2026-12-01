import torch
import triton
import triton.language as tl


@triton.jit
def _align_hist_and_init_kernel(
    topk_ids_ptr,            # [num_tasks]
    expert_counts_ptr,       # [num_experts]（已清零）
    sorted_task_ids_ptr,     # [max_padded_rows]
    block_expert_ids_ptr,    # [max_num_m_blocks]
    num_tasks,
    max_padded_rows,
    max_num_m_blocks,
    NUM_EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """一次并行完成：刷哨兵值 (sorted_task_ids=num_tasks, block_expert_ids=-1) + O(N) 原子直方图计数。"""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)

    tl.store(sorted_task_ids_ptr + offs, num_tasks, mask=offs < max_padded_rows)
    tl.store(block_expert_ids_ptr + offs, -1, mask=offs < max_num_m_blocks)

    task_mask = offs < num_tasks
    eid = tl.load(topk_ids_ptr + offs, mask=task_mask, other=-1).to(tl.int32)
    valid = task_mask & (eid >= 0) & (eid < NUM_EXPERTS)
    tl.atomic_add(expert_counts_ptr + eid, 1, mask=valid)


@triton.jit
def _align_scan_kernel(
    expert_counts_ptr,       # [num_experts]
    seg_start_ptr,           # [num_experts]（只读副本，供填 block_expert_ids）
    seg_end_ptr,             # [num_experts]
    write_cursor_ptr,        # [num_experts]（scatter 原子游标初始值 = seg_start）
    num_padded_rows_ptr,     # [1]
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """单 CTA 无循环 O(E) 前缀和：计算每个专家对齐后的段起止下标和总填充行数。"""
    e = tl.arange(0, BLOCK_E)
    e_mask = e < NUM_EXPERTS
    cnt = tl.load(expert_counts_ptr + e, mask=e_mask, other=0)
    padded = (cnt + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M * BLOCK_SIZE_M
    seg_end = tl.cumsum(padded, axis=0)
    seg_start = seg_end - padded
    num_padded_rows = tl.sum(padded, axis=0)

    tl.store(seg_start_ptr + e, seg_start, mask=e_mask)
    tl.store(seg_end_ptr + e, seg_end, mask=e_mask)
    tl.store(write_cursor_ptr + e, seg_start, mask=e_mask)
    tl.store(num_padded_rows_ptr, num_padded_rows)


@triton.jit
def _align_scatter_and_blocks_kernel(
    topk_ids_ptr,            # [num_tasks]
    seg_start_ptr,           # [num_experts]
    seg_end_ptr,             # [num_experts]
    write_cursor_ptr,        # [num_experts]
    sorted_task_ids_ptr,     # [max_padded_rows]
    block_expert_ids_ptr,    # [max_num_m_blocks]
    num_tasks,
    n_scatter_ctas,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """前 n_scatter_ctas 个 CTA 并行原子 scatter 写 sorted_task_ids；
    后 NUM_EXPERTS 个 CTA 每专家 1 个，直接写出对应的 block_expert_ids（零 2D 比较矩阵）。
    """
    pid = tl.program_id(0)
    if pid < n_scatter_ctas:
        idx = pid * BLOCK_S + tl.arange(0, BLOCK_S)
        mask = idx < num_tasks
        eid = tl.load(topk_ids_ptr + idx, mask=mask, other=-1).to(tl.int32)
        valid = mask & (eid >= 0) & (eid < NUM_EXPERTS)
        dst = tl.atomic_add(write_cursor_ptr + eid, 1, mask=valid)
        tl.store(sorted_task_ids_ptr + dst, idx, mask=valid)
    else:
        e = pid - n_scatter_ctas
        start_blk = tl.load(seg_start_ptr + e) // BLOCK_SIZE_M
        end_blk = tl.load(seg_end_ptr + e) // BLOCK_SIZE_M
        for blk in range(start_blk, end_blk, BLOCK_S):
            offs = blk + tl.arange(0, BLOCK_S)
            tl.store(block_expert_ids_ptr + offs, e, mask=offs < end_blk)


def moe_align_block_size(topk_ids: torch.Tensor, block_size: int, num_experts: int):
    assert topk_ids.is_cuda
    topk_flat = topk_ids.reshape(-1).contiguous()
    num_tasks = topk_flat.numel()

    max_padded_rows = max(min(num_tasks + num_experts * (block_size - 1), num_tasks * block_size), 1)
    max_num_m_blocks = triton.cdiv(max_padded_rows, block_size)

    dev = topk_ids.device
    sorted_task_ids = torch.empty(max_padded_rows, dtype=torch.int32, device=dev)
    block_expert_ids = torch.empty(max_num_m_blocks, dtype=torch.int32, device=dev)
    num_padded_rows = torch.empty(1, dtype=torch.int32, device=dev)

    expert_counts = torch.zeros(num_experts, dtype=torch.int32, device=dev)
    seg_start = torch.empty(num_experts, dtype=torch.int32, device=dev)
    seg_end = torch.empty(num_experts, dtype=torch.int32, device=dev)
    write_cursor = torch.empty(num_experts, dtype=torch.int32, device=dev)

    BLOCK_INIT = 256
    n_init_ctas = triton.cdiv(max(num_tasks, max_padded_rows, max_num_m_blocks), BLOCK_INIT)
    _align_hist_and_init_kernel[(n_init_ctas,)](
        topk_flat, expert_counts, sorted_task_ids, block_expert_ids,
        num_tasks, max_padded_rows, max_num_m_blocks,
        NUM_EXPERTS=num_experts, BLOCK=BLOCK_INIT, num_warps=4,
    )

    BLOCK_E = max(16, triton.next_power_of_2(num_experts))
    _align_scan_kernel[(1,)](
        expert_counts, seg_start, seg_end, write_cursor, num_padded_rows,
        NUM_EXPERTS=num_experts, BLOCK_SIZE_M=block_size, BLOCK_E=BLOCK_E,
        num_warps=4 if BLOCK_E >= 128 else 2,
    )

    BLOCK_S = 128
    n_scatter_ctas = triton.cdiv(num_tasks, BLOCK_S)
    _align_scatter_and_blocks_kernel[(n_scatter_ctas + num_experts,)](
        topk_flat, seg_start, seg_end, write_cursor, sorted_task_ids, block_expert_ids,
        num_tasks, n_scatter_ctas,
        NUM_EXPERTS=num_experts, BLOCK_SIZE_M=block_size, BLOCK_S=BLOCK_S,
        num_warps=2,
    )
    return sorted_task_ids, block_expert_ids, num_padded_rows
