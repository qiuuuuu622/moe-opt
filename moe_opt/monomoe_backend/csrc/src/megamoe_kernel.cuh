/*
 * Top-level Universal Single-Kernel Persistent W4A16 MegaMoE orchestrator (Hopper SM90a).
 *
 * Executes all 4 phases inside ONE physically co-resident grid (grid_x = num_sms * 3 CTAs/SM):
 *   Prologue : Parity flip, mbarrier init, TMA descriptor prefetch, next-parity scalar reset.
 *   Phase 1  : In-kernel Block-0 routing align (align.cuh) -> align_ready[parity].
 *   Phase 2  : GEMM1 + Block-8 register SwiGLU -> L2 temp_act (pipeline.cuh) -> up_done[parity].
 *   Phase 3  : GEMM2 + routed weight + L2 FP32 reduction -> down_partial_out -> down_done[parity].
 *   Phase 4  : Coalesced FP32 -> BF16 writeback + in-place zeroing of down_partial_out.
 */

#ifndef MONOMOE_W4A16_MEGAMOE_KERNEL_CUH
#define MONOMOE_W4A16_MEGAMOE_KERNEL_CUH

#pragma once

#include <cuda.h>
#include <cuda_bf16.h>

#include <cstdint>

#include "align.cuh"
#include "config.h"
#include "pipeline.cuh"
#include "ptx_utils.h"
#include "workspace.h"

namespace monomoe_w4a16 {

template <int kH = 0, int kI = 0, int kTopK = 0, int kGroupSize = 0>
__global__ void __launch_bounds__(THREADS_PER_CTA, 2) megamoe_w4a16_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const __grid_constant__ CUtensorMap tma_w13,
    const __grid_constant__ CUtensorMap tma_s13,
    const __grid_constant__ CUtensorMap tma_w2,
    const __grid_constant__ CUtensorMap tma_s2,
    const float* __restrict__ topk_weights,
    const std::int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ out,
    const __grid_constant__ MegaMoEWorkspaceView ws,
    int num_tokens,
    int top_k,
    int num_experts,
    int hidden_size,
    int inter_size,
    int group_size,
    int num_sms) {
  extern __shared__ char smem_raw[];
  SharedStorage* shm = reinterpret_cast<SharedStorage*>(smem_raw);

  const int tidx = static_cast<int>(threadIdx.x);
  const int bidx = static_cast<int>(blockIdx.x);
  const int gdimx = static_cast<int>(gridDim.x);
  const int warp_idx = tidx / WARP_SIZE;
  const int lane_idx = tidx % WARP_SIZE;
  const int wg_idx = tidx / THREADS_PER_WG;
  const int H = (kH > 0) ? kH : hidden_size;
  const int I = (kI > 0) ? kI : inter_size;
  const int TK = (kTopK > 0) ? kTopK : top_k;
  const int GS = (kGroupSize > 0) ? kGroupSize : group_size;
  const int num_tasks = num_tokens * TK;

  // ── Prologue: Per-CTA launch parity, mbarrier init, next-parity scalar reset ─

  const std::uint32_t flip = ws.launch_flip[bidx];
  const std::uint32_t parity = flip & 1u;
  const std::uint32_t next_parity = parity ^ 1u;

  if (tidx == 0) {
    ws.launch_flip[bidx] = flip + 1u;
    tma_prefetch_desc(tma_w13);
    tma_prefetch_desc(tma_s13);
    tma_prefetch_desc(tma_w2);
    tma_prefetch_desc(tma_s2);

#pragma unroll
    for (int s = 0; s < NUM_STAGES; ++s) {
      mbarrier_init(&shm->w_mbar_full[s], 1u);
      mbarrier_init(&shm->w_mbar_empty[s], static_cast<std::uint32_t>(WARPS_PER_WG));
      mbarrier_init(&shm->a_mbar_full[s], static_cast<std::uint32_t>(THREADS_PER_WG));
      mbarrier_init(&shm->a_mbar_empty[s], static_cast<std::uint32_t>(WARPS_PER_WG));
    }
    fence_mbarrier_init_release_cluster();

    if (bidx == 0) {
      ws.align_ready[next_parity] = 0u;
      ws.up_done[next_parity] = 0u;
      ws.down_done[next_parity] = 0u;
    }
  }
  __syncthreads();

  // ── Phase 1: In-Kernel Routing Align ───────────────────────────────────────

  const int active_m_blocks = run_phase1_align(shm, topk_ids, ws, num_tasks, num_experts, parity,
                                               bidx, tidx, warp_idx, lane_idx);
  const int up_n_dim = 2 * I;

  // ── Phases 2 & 3: Warp-Specialized Persistent WGMMA Stages ─────────────────

  if (wg_idx == 0) {
    warpgroup_reg_dealloc<PRODUCER_REGS>();

    constexpr int A_CHUNKS_PER_ROW = BK / 8;  // 16
    const int a_row = tidx / A_CHUNKS_PER_ROW;
    const int a_chunk = tidx % A_CHUNKS_PER_ROW;
    const int a_col = a_chunk * 8;
    const int a_tile_k = a_chunk >> 3;
    const int a_swiz_col = ((a_chunk & 7) ^ a_row) * 8;

    ProducerRingState ring{};
    run_producer_stage<0>(shm, hidden, tma_w13, tma_s13, ws, active_m_blocks, up_n_dim, H,
                          num_tasks, TK, GS, bidx, gdimx, num_sms, tidx, a_row, a_col,
                          a_tile_k, a_swiz_col, ring);

    // Phase 2 -> Phase 3 CTA-level barrier: wait until all CTAs finish GEMM1 temp_act writes.
    if (tidx == 0) {
      while (ptx_ld_acquire_gpu_u32(&ws.up_done[parity]) < static_cast<std::uint32_t>(gdimx)) {
      }
    }
    named_barrier_sync<2, THREADS_PER_WG>();

    run_producer_stage<1>(shm, ws.temp_act, tma_w2, tma_s2, ws, active_m_blocks, H,
                          I, num_tasks, TK, GS, bidx, gdimx, num_sms, tidx,
                          a_row, a_col, a_tile_k, a_swiz_col, ring);
  } else {
    warpgroup_reg_alloc<CONSUMER_REGS>();

    const int tid_wg = tidx - THREADS_PER_WG;
    ConsumerRingState ring{};

    run_consumer_stage<0>(shm, topk_weights, ws, active_m_blocks, up_n_dim, H, num_tasks,
                          TK, H, I, bidx, gdimx, num_sms, tid_wg, ring);

    // Publish all GEMM1 temp_act writes for this CTA once (1 fence + 1 atomic per CTA).
    ptx_fence_acq_rel_gpu();
    named_barrier_sync<1, THREADS_PER_WG>();
    if (tid_wg == 0) {
      ptx_atom_add_acq_rel_u32(&ws.up_done[parity], 1u);
    }

    run_consumer_stage<1>(shm, topk_weights, ws, active_m_blocks, H, I,
                          num_tasks, TK, H, I, bidx, gdimx, num_sms, tid_wg,
                          ring);
  }

  // ── Phase 4: FP32 -> BF16 Writeback & Self-Clean ───────────────────────────

  ptx_fence_acq_rel_gpu();
  __syncthreads();
  if (tidx == 0) {
    ptx_atom_add_acq_rel_u32(&ws.down_done[parity], 1u);
  }

  const int total_out_elems = num_tokens * H;
  const int needed_wb_ctas = (total_out_elems + THREADS_PER_CTA - 1) / THREADS_PER_CTA;
  const int wb_ctas = needed_wb_ctas < gdimx ? needed_wb_ctas : gdimx;

  if (bidx < wb_ctas) {
    if (tidx == 0) {
      while (ptx_ld_acquire_gpu_u32(&ws.down_done[parity]) < static_cast<std::uint32_t>(gdimx)) {
      }
    }
    __syncthreads();

    const int stride = wb_ctas * THREADS_PER_CTA;
    for (int idx = bidx * THREADS_PER_CTA + tidx; idx < total_out_elems; idx += stride) {
      const float v = ptx_ld_global_cg_f32(&ws.down_partial_out[idx]);
      out[idx] = __float2bfloat16(v);
      ptx_st_global_cg_f32(&ws.down_partial_out[idx], 0.0f);
    }
  }
}

}  // namespace monomoe_w4a16

#endif  // MONOMOE_W4A16_MEGAMOE_KERNEL_CUH
