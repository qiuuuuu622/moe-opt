import torch
import triton
import triton.language as tl


@triton.jit
def _load_task_tile(topk_ids_ptr, tile_start, num_tasks,
                    NUM_EXPERTS: tl.constexpr, BLOCK_E: tl.constexpr, ROW_TILE: tl.constexpr):

    task_idx = tile_start + tl.arange(0, ROW_TILE)
    eid = tl.load(topk_ids_ptr + task_idx, mask=task_idx < num_tasks, other=-1).to(tl.int32)
    eid = tl.where(eid < NUM_EXPERTS, eid, -1)                    
    one_hot = (eid[:, None] == tl.arange(0, BLOCK_E)[None, :]).to(tl.int32)  # [ROW_TILE, BLOCK_E]
    return task_idx, eid, one_hot


@triton.jit
def moe_align_block_size_kernel(
    topk_ids_ptr,            # [num_tasks]          输入：展平路由表
    sorted_task_ids_ptr,     # [max_padded_rows]    输出：按专家分段的 task 下标，空位填 num_tasks
    block_expert_ids_ptr,    # [max_num_m_blocks]   输出：每个 M-block 的专家，无效块填 -1
    num_padded_rows_ptr,     # [1]                  输出：对齐后总行数
    num_tasks,               # num_tokens * top_k（兼作哨兵）
    max_padded_rows,
    max_num_m_blocks,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_E: tl.constexpr,       # >= NUM_EXPERTS 的 2 的幂
    ROW_TILE: tl.constexpr,      # 2D tile 的行数（task 扫描 / M-block 写出共用）
    PAD_TILE: tl.constexpr,      # 填空洞时每轮的列数
    FILL_TILE: tl.constexpr,     # 尾部刷哨兵每轮长度
):

    task_cnt = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for tile_start in range(0, num_tasks, ROW_TILE):
        _, _, one_hot = _load_task_tile(topk_ids_ptr, tile_start, num_tasks, NUM_EXPERTS, BLOCK_E, ROW_TILE)
        task_cnt += tl.sum(one_hot, axis=0)
    
    
    padded_cnt = (task_cnt + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M * BLOCK_SIZE_M
    seg_end = tl.cumsum(padded_cnt, axis=0)
    num_padded_rows = tl.sum(padded_cnt, axis=0)
    tl.store(num_padded_rows_ptr, num_padded_rows)
    
    
    write_cursor = seg_end - padded_cnt
    # one_hot [task_tile, expert_tile] 
    for tile_start in range(0, num_tasks, ROW_TILE):
        task_idx, eid, one_hot = _load_task_tile(topk_ids_ptr, tile_start, 
                                                 num_tasks, NUM_EXPERTS, BLOCK_E, ROW_TILE)
        rank = tl.cumsum(one_hot, axis = 0)
        dst = tl.sum((write_cursor[None,:] + rank) * one_hot, axis = 1) - 1
        tl.store(sorted_task_ids_ptr + dst, task_idx, mask=eid >= 0)
        write_cursor += tl.sum(one_hot, axis=0)
    
    
    hole_len = seg_end - write_cursor
    for start in range(0, BLOCK_SIZE_M, PAD_TILE):
        offs = start + tl.arange(0, PAD_TILE)
        tl.store(sorted_task_ids_ptr + write_cursor[:, None] + offs[None, :], num_tasks, # num_tasks是哨兵值
                 mask = offs[None, :] < hole_len[:, None])
    
    
    for start in range(num_padded_rows, max_padded_rows, FILL_TILE):
        offs = start + tl.arange(0, FILL_TILE)
        tl.store(sorted_task_ids_ptr + offs, num_tasks, 
            mask = offs < max_padded_rows)
    

    seg_end_blk = seg_end // BLOCK_SIZE_M
    num_m_blocks = num_padded_rows // BLOCK_SIZE_M
    for blk_start in range(0, max_num_m_blocks, ROW_TILE):
        blk = blk_start + tl.arange(0, ROW_TILE)
        # 每个块跨过几根分界线,就属于专家几
        owner = tl.sum((blk[:, None] >= seg_end_blk[None, :]).to(tl.int32), axis=1)
        tl.store(block_expert_ids_ptr + blk, tl.where(blk < num_m_blocks, owner, -1), 
                 mask = blk < max_num_m_blocks)
        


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

    BLOCK_E = max(16, triton.next_power_of_2(num_experts))
    TILE_ELEMS = 4096
    ROW_TILE = max(16, min(256, TILE_ELEMS // BLOCK_E))
    PAD_TILE = min(triton.next_power_of_2(block_size), max(1, TILE_ELEMS // BLOCK_E))

    moe_align_block_size_kernel[(1,)](
        topk_flat, sorted_task_ids, block_expert_ids, num_padded_rows,
        num_tasks, max_padded_rows, max_num_m_blocks,
        NUM_EXPERTS=num_experts, BLOCK_SIZE_M=block_size, BLOCK_E=BLOCK_E,
        ROW_TILE=ROW_TILE, PAD_TILE=PAD_TILE, FILL_TILE=1024,
        num_warps=8 if BLOCK_E >= 128 else 4,
    )
    return sorted_task_ids, block_expert_ids, num_padded_rows
