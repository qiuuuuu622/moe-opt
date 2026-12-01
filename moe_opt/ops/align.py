"""O(N + E) three-kernel MoE token-to-expert block alignment."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _align_hist_and_init_kernel(
    topk_ids_ptr,
    expert_counts_ptr,
    sorted_task_ids_ptr,
    block_expert_ids_ptr,
    num_tasks,
    max_padded_rows,
    max_num_m_blocks,
    NUM_EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Initialize sentinel entries and accumulate per-expert token histograms."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)

    tl.store(sorted_task_ids_ptr + offs, num_tasks, mask=offs < max_padded_rows)
    tl.store(block_expert_ids_ptr + offs, -1, mask=offs < max_num_m_blocks)

    task_mask = offs < num_tasks
    eid = tl.load(topk_ids_ptr + offs, mask=task_mask, other=-1).to(tl.int32)
    valid = task_mask & (eid >= 0) & (eid < NUM_EXPERTS)
    tl.atomic_add(expert_counts_ptr + eid, 1, mask=valid)


@triton.jit
def _align_scan_kernel(
    expert_counts_ptr,
    seg_start_ptr,
    seg_end_ptr,
    write_cursor_ptr,
    num_padded_rows_ptr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Single-CTA prefix sum computing block-aligned segment bounds per expert."""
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
    topk_ids_ptr,
    seg_start_ptr,
    seg_end_ptr,
    write_cursor_ptr,
    sorted_task_ids_ptr,
    block_expert_ids_ptr,
    num_tasks,
    n_scatter_ctas,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Scatter task IDs into expert segments and populate per-block expert IDs."""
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


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group routed token-expert assignments into ``block_size``-aligned blocks.

    Args:
        topk_ids: ``[T, top_k]`` int32 expert indices on CUDA.
        block_size: M-tile alignment granularity.
        num_experts: Total number of experts ``E``.

    Returns:
        Tuple ``(sorted_task_ids, block_expert_ids, num_padded_rows)`` where:
        - ``sorted_task_ids``: ``[max_padded_rows]`` int32 task indices (padded with ``num_tasks``).
        - ``block_expert_ids``: ``[max_num_m_blocks]`` int32 expert ID per M-block (padded with ``-1``).
        - ``num_padded_rows``: ``[1]`` int32 active padded row count.
    """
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

    block_init = 256
    n_init_ctas = triton.cdiv(max(num_tasks, max_padded_rows, max_num_m_blocks), block_init)
    _align_hist_and_init_kernel[(n_init_ctas,)](
        topk_flat,
        expert_counts,
        sorted_task_ids,
        block_expert_ids,
        num_tasks,
        max_padded_rows,
        max_num_m_blocks,
        NUM_EXPERTS=num_experts,
        BLOCK=block_init,
        num_warps=4,
    )

    block_e = max(16, triton.next_power_of_2(num_experts))
    _align_scan_kernel[(1,)](
        expert_counts,
        seg_start,
        seg_end,
        write_cursor,
        num_padded_rows,
        NUM_EXPERTS=num_experts,
        BLOCK_SIZE_M=block_size,
        BLOCK_E=block_e,
        num_warps=4 if block_e >= 128 else 2,
    )

    block_s = 128
    n_scatter_ctas = triton.cdiv(num_tasks, block_s)
    _align_scatter_and_blocks_kernel[(n_scatter_ctas + num_experts,)](
        topk_flat,
        seg_start,
        seg_end,
        write_cursor,
        sorted_task_ids,
        block_expert_ids,
        num_tasks,
        n_scatter_ctas,
        NUM_EXPERTS=num_experts,
        BLOCK_SIZE_M=block_size,
        BLOCK_S=block_s,
        num_warps=2,
    )
    return sorted_task_ids, block_expert_ids, num_padded_rows
