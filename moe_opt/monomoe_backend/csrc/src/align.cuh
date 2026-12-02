/*
 * Phase 1: In-kernel O(T * top_k + E) routing alignment (Block 0 SMEM).
 *
 * Groups routed tasks by expert, pads each expert's segment to a multiple of BM=8 using
 * a 2-expert-per-thread 8-warp prefix scan (supports E <= 512), fills padded slots with
 * sentinel num_tasks, and publishes active_m_blocks to all co-resident CTAs via release-acquire.
 */

#ifndef MONOMOE_W4A16_ALIGN_CUH
#define MONOMOE_W4A16_ALIGN_CUH

#pragma once

#include <cstdint>

#include "config.h"
#include "ptx_utils.h"
#include "workspace.h"

namespace monomoe_w4a16 {

__device__ static __forceinline__ int run_phase1_align(
    SharedStorage* shm,
    const std::int32_t* __restrict__ topk_ids,
    const MegaMoEWorkspaceView& ws,
    int num_tasks,
    int num_experts,
    std::uint32_t parity,
    int bidx,
    int tidx,
    int warp_idx,
    int lane_idx) {
  if (bidx == 0) {
    for (int e = tidx; e < num_experts; e += THREADS_PER_CTA) {
      shm->u.align.counts[e] = 0;
      shm->u.align.cursor[e] = 0;
    }
    __syncthreads();

    for (int i = tidx; i < num_tasks; i += THREADS_PER_CTA) {
      const int e = topk_ids[i];
      if (e >= 0 && e < num_experts) {
        atomicAdd(&shm->u.align.counts[e], 1);
      }
    }
    __syncthreads();

    // 2-expert-per-thread warp-level inclusive prefix scan of BM-rounded block counts.
    const int e0 = 2 * tidx;
    const int e1 = e0 + 1;
    const int b0 = (e0 < num_experts) ? ((shm->u.align.counts[e0] + BM - 1) / BM) : 0;
    const int b1 = (e1 < num_experts) ? ((shm->u.align.counts[e1] + BM - 1) / BM) : 0;
    const int pair_blocks = b0 + b1;

    int w_incl = pair_blocks;
#pragma unroll
    for (int off = 1; off < WARP_SIZE; off <<= 1) {
      const int n = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
      if (lane_idx >= off) {
        w_incl += n;
      }
    }
    const int w_excl = w_incl - pair_blocks;
    if (lane_idx == WARP_SIZE - 1) {
      shm->u.align.warp_totals[warp_idx] = w_incl;
    }
    __syncthreads();

    // Warp 0 scans the 8 warp totals -> exclusive warp base offsets + total active_m_blocks.
    if (warp_idx == 0) {
      constexpr int NUM_WARPS = THREADS_PER_CTA / WARP_SIZE;
      const int w_val = (lane_idx < NUM_WARPS) ? shm->u.align.warp_totals[lane_idx] : 0;
      int scan = w_val;
#pragma unroll
      for (int off = 1; off < NUM_WARPS; off <<= 1) {
        const int n = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane_idx >= off) {
          scan += n;
        }
      }
      if (lane_idx < NUM_WARPS) {
        shm->u.align.warp_totals[lane_idx] = scan - w_val;
      }
      if (lane_idx == NUM_WARPS - 1) {
        shm->active_m_blocks_smem = scan;
      }
    }
    __syncthreads();

    const int warp_base = shm->u.align.warp_totals[warp_idx];
    const int start_blk_0 = warp_base + w_excl;
    const int end_blk_0 = start_blk_0 + b0;
    const int start_blk_1 = end_blk_0;
    const int end_blk_1 = start_blk_1 + b1;

    if (e0 < num_experts) {
      shm->u.align.seg_start[e0] = start_blk_0 * BM;
      for (int blk = start_blk_0; blk < end_blk_0; ++blk) {
        ws.block_expert_ids[blk] = e0;
      }
    }
    if (e1 < num_experts) {
      shm->u.align.seg_start[e1] = start_blk_1 * BM;
      for (int blk = start_blk_1; blk < end_blk_1; ++blk) {
        ws.block_expert_ids[blk] = e1;
      }
    }

    const int total_m_blocks = shm->active_m_blocks_smem;
    const int total_padded_rows = total_m_blocks * BM;
    for (int r = tidx; r < total_padded_rows; r += THREADS_PER_CTA) {
      ws.sorted_task_ids[r] = num_tasks;
    }
    __syncthreads();

    for (int i = tidx; i < num_tasks; i += THREADS_PER_CTA) {
      const int e = topk_ids[i];
      if (e >= 0 && e < num_experts) {
        const int pos = shm->u.align.seg_start[e] + atomicAdd(&shm->u.align.cursor[e], 1);
        ws.sorted_task_ids[pos] = i;
      }
    }
    __syncthreads();

    if (tidx == 0) {
      ws.active_m_blocks[0] = total_m_blocks;
    }
    ptx_fence_acq_rel_gpu();
    __syncthreads();
    if (tidx == 0) {
      ptx_st_release_gpu_u32(&ws.align_ready[parity], 1u);
    }
  } else {
    if (tidx == 0) {
      while (ptx_ld_acquire_gpu_u32(&ws.align_ready[parity]) == 0u) {
      }
      shm->active_m_blocks_smem = ws.active_m_blocks[0];
    }
  }
  __syncthreads();
  return shm->active_m_blocks_smem;
}

}  // namespace monomoe_w4a16

#endif  // MONOMOE_W4A16_ALIGN_CUH
