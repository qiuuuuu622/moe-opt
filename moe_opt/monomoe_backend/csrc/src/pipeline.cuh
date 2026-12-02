/*
 * Phases 2 & 3: Warp-specialized Hopper WGMMA RS m64n8k16 Producer/Consumer pipeline.
 *
 * Components:
 *   - RingState: continuous 4-stage mbarrier ring-buffer state shared across GEMM1 & GEMM2.
 *   - run_producer_stage<Stage>: 3D TMA weights/scales + 128-thread cp.async K_SW128 gather.
 *   - wgmma_k_tile_accumulate: 8-substep RS WGMMA + 11-inst INT4->bf16x2 + FP32 group scale.
 *   - reduce_streamk_split_tile: lock-free self-cleaning L2 scratchpad for split GEMM1 tiles.
 *   - run_consumer_stage<Stage>: WGMMA mainloop + Block-8 SwiGLU (Stage 0) or L2 reduce (Stage 1).
 */

#ifndef MONOMOE_W4A16_PIPELINE_CUH
#define MONOMOE_W4A16_PIPELINE_CUH

#pragma once

#include <cuda.h>
#include <cuda_bf16.h>

#include <cstdint>

#include "config.h"
#include "ptx_utils.h"
#include "schedule.cuh"
#include "workspace.h"

namespace monomoe_w4a16 {

// ── Continuous 4-Stage Ring-Buffer State ─────────────────────────────────────

struct ProducerRingState {
  int stage = 0;
  std::uint32_t empty_parity = 1u;
  int issued = 0;

  __device__ __forceinline__ void advance() {
    ++issued;
    ++stage;
    if (stage == NUM_STAGES) {
      stage = 0;
      empty_parity ^= 1u;
    }
  }
};

struct ConsumerRingState {
  int stage = 0;
  std::uint32_t full_parity = 0u;

  __device__ __forceinline__ void advance() {
    ++stage;
    if (stage == NUM_STAGES) {
      stage = 0;
      full_parity ^= 1u;
    }
  }
};

// ── Producer Stage: 3D TMA Weights/Scales + 128-Thread cp.async Gather ───────

template <int Stage>
__device__ static __forceinline__ void run_producer_stage(
    SharedStorage* shm,
    const __nv_bfloat16* __restrict__ a_base,
    const CUtensorMap& tma_w,
    const CUtensorMap& tma_s,
    const MegaMoEWorkspaceView& ws,
    int active_m_blocks,
    int n_dim,
    int k_dim,
    int num_tasks,
    int top_k,
    int group_size,
    int bidx,
    int gdimx,
    int num_sms,
    int tidx,
    int a_row,
    int a_col,
    int a_tile_k,
    int a_swiz_col,
    ProducerRingState& ring) {
  const StageSchedule sch =
      compute_stage_schedule(active_m_blocks, n_dim, k_dim, bidx, gdimx, num_sms);
  const int m_atoms_per_expert = n_dim / WGMMA_M;
  TileCursor cursor(sch, bidx, gdimx);

  while (cursor.has_next()) {
    const TileSlice slice = cursor.pop();
    const int eid = ws.block_expert_ids[slice.pid_m];
    const int task_id = ws.sorted_task_ids[slice.pid_m * BM + a_row];
    const bool is_valid = task_id < num_tasks;
    const std::int32_t src_bytes = is_valid ? 16 : 0;

    int safe_row = 0;
    if (is_valid) {
      if constexpr (Stage == 0) {
        safe_row = task_id / top_k;
      } else {
        safe_row = task_id;
      }
    }
    const __nv_bfloat16* a_row_ptr =
        a_base + static_cast<std::int64_t>(safe_row) * static_cast<std::int64_t>(k_dim);
    const std::int32_t tma_crd2 = eid * m_atoms_per_expert + slice.pid_n * NUM_M_ATOMS;

    for (int k_tile = slice.k_start; k_tile < slice.k_end; ++k_tile) {
      if (tidx == 0) {
        if (ring.issued >= NUM_STAGES) {
          mbarrier_wait_parity(&shm->w_mbar_empty[ring.stage], ring.empty_parity);
        }
        mbarrier_arrive_expect_tx(&shm->w_mbar_full[ring.stage],
                                  static_cast<std::uint32_t>(TMA_TX_BYTES));
        const std::int32_t g_idx = (k_tile * BK) / group_size;
        tma_load_3d(tma_w, 0, k_tile * NUM_K_ATOMS, tma_crd2,
                    &shm->u.gemm.sW[ring.stage][0][0][0], &shm->w_mbar_full[ring.stage]);
        tma_load_3d(tma_s, 0, g_idx, tma_crd2, &shm->u.gemm.sS[ring.stage][0][0],
                    &shm->w_mbar_full[ring.stage]);
      }

      if (ring.issued >= NUM_STAGES) {
        mbarrier_wait_parity(&shm->a_mbar_empty[ring.stage], ring.empty_parity);
      }
      const __nv_bfloat16* gmem_ptr = a_row_ptr + k_tile * BK + a_col;
      __nv_bfloat16* smem_ptr = &shm->u.gemm.sA[ring.stage][a_tile_k][a_row][a_swiz_col];
      ptx_cp_async_cg_16b_zero(smem_ptr, gmem_ptr, src_bytes);
      ptx_cp_async_mbarrier_arrive_noinc(&shm->a_mbar_full[ring.stage]);

      ring.advance();
    }
  }
}

// ── WGMMA Inner K-Tile Compute (8 Substeps + FP32 Group Scale) ───────────────

__device__ static __forceinline__ void wgmma_k_tile_accumulate(
    SharedStorage* shm, int w_stage, int a_stage, int tid_wg, float accs[NUM_M_ATOMS][4]) {
  // sA[a_stage][1] lies +1024 B (+64 in 16B descriptor address units) after sA[a_stage][0].
  const std::uint64_t desc_b0 =
      make_wgmma_desc(&shm->u.gemm.sA[a_stage][0][0][0], 16ULL, 1024ULL, 1u);

  float group_accs[NUM_M_ATOMS][4];
  wgmma_fence();

  // k_sub == 0: immediate scale_d = 0 overwrites group_accs (no zero-init required).
  {
#pragma unroll
    for (int m_i = 0; m_i < NUM_M_ATOMS; ++m_i) {
      std::uint32_t a0, a1, a2, a3;
      ptx_unpack_u32_to_4x_bf16x2(shm->u.gemm.sW[w_stage][m_i][0][tid_wg], a0, a1, a2, a3);
      wgmma_m64n8k16_rs_bf16_f32<0>(a0, a1, a2, a3, desc_b0, group_accs[m_i][0],
                                    group_accs[m_i][1], group_accs[m_i][2], group_accs[m_i][3]);
    }
    wgmma_commit_group();
    wgmma_wait_group<1>();
  }

  // k_sub == 1..7: immediate scale_d = 1 accumulates into group_accs.
#pragma unroll
  for (int k_sub = 1; k_sub < NUM_K_ATOMS; ++k_sub) {
    const std::uint64_t desc_b =
        desc_b0 + static_cast<std::uint64_t>((k_sub < 4 ? 0 : 64) + (k_sub & 3) * 2);
#pragma unroll
    for (int m_i = 0; m_i < NUM_M_ATOMS; ++m_i) {
      std::uint32_t a0, a1, a2, a3;
      ptx_unpack_u32_to_4x_bf16x2(shm->u.gemm.sW[w_stage][m_i][k_sub][tid_wg], a0, a1, a2, a3);
      wgmma_m64n8k16_rs_bf16_f32<1>(a0, a1, a2, a3, desc_b, group_accs[m_i][0],
                                    group_accs[m_i][1], group_accs[m_i][2], group_accs[m_i][3]);
    }
    wgmma_commit_group();
    wgmma_wait_group<1>();
  }
  wgmma_wait_group<0>();

  const int row0 = (tid_wg >> 5) * 16 + ((tid_wg & 31) >> 2);
#pragma unroll
  for (int m_i = 0; m_i < NUM_M_ATOMS; ++m_i) {
    const float s0 = __bfloat162float(shm->u.gemm.sS[w_stage][m_i][row0]);
    const float s1 = __bfloat162float(shm->u.gemm.sS[w_stage][m_i][row0 + 8]);
    accs[m_i][0] += group_accs[m_i][0] * s0;
    accs[m_i][1] += group_accs[m_i][1] * s0;
    accs[m_i][2] += group_accs[m_i][2] * s1;
    accs[m_i][3] += group_accs[m_i][3] * s1;
  }
}

// ── Self-Cleaning L2 Stream-K Scratchpad Reduction (Split GEMM1 Tiles) ───────

__device__ static __forceinline__ bool reduce_streamk_split_tile(
    SharedStorage* shm,
    const MegaMoEWorkspaceView& ws,
    const StageSchedule& sch,
    int tile_end,
    int seg_len,
    int tid_wg,
    float accs[NUM_M_ATOMS][4]) {
  const int slot = compute_streamk_slot(sch, tile_end);
  float* slot_ptr =
      ws.sk_partials + static_cast<std::int64_t>(slot) * (NUM_M_ATOMS * THREADS_PER_WG * 4);

#pragma unroll
  for (int m_i = 0; m_i < NUM_M_ATOMS; ++m_i) {
    float* thr_ptr = slot_ptr + (m_i * THREADS_PER_WG + tid_wg) * 4;
    ptx_red_global_add_f32(thr_ptr + 0, accs[m_i][0]);
    ptx_red_global_add_f32(thr_ptr + 1, accs[m_i][1]);
    ptx_red_global_add_f32(thr_ptr + 2, accs[m_i][2]);
    ptx_red_global_add_f32(thr_ptr + 3, accs[m_i][3]);
  }

  ptx_fence_acq_rel_gpu();
  named_barrier_sync<1, THREADS_PER_WG>();

  if (tid_wg == 0) {
    std::int32_t* cnt_ptr = &ws.sk_counters[slot];
    const std::int32_t old_cnt = ptx_atom_add_acq_rel_s32(cnt_ptr, seg_len);
    const std::int32_t is_last = (old_cnt + seg_len == sch.total_k_tiles) ? 1 : 0;
    shm->sk_is_last[0] = is_last;
    if (is_last == 1) {
      ptx_st_global_cg_s32(cnt_ptr, 0);
    }
  }

  named_barrier_sync<1, THREADS_PER_WG>();
  const bool do_write = (shm->sk_is_last[0] != 0);

  if (do_write) {
#pragma unroll
    for (int m_i = 0; m_i < NUM_M_ATOMS; ++m_i) {
      float* thr_ptr = slot_ptr + (m_i * THREADS_PER_WG + tid_wg) * 4;
      accs[m_i][0] = ptx_ld_global_cg_f32(thr_ptr + 0);
      accs[m_i][1] = ptx_ld_global_cg_f32(thr_ptr + 1);
      accs[m_i][2] = ptx_ld_global_cg_f32(thr_ptr + 2);
      accs[m_i][3] = ptx_ld_global_cg_f32(thr_ptr + 3);
      ptx_st_global_cg_f32(thr_ptr + 0, 0.0f);
      ptx_st_global_cg_f32(thr_ptr + 1, 0.0f);
      ptx_st_global_cg_f32(thr_ptr + 2, 0.0f);
      ptx_st_global_cg_f32(thr_ptr + 3, 0.0f);
    }
  }
  return do_write;
}

// ── Consumer Stage: WGMMA Mainloop + Fused Epilogue ──────────────────────────

template <int Stage>
__device__ static __forceinline__ void run_consumer_stage(
    SharedStorage* shm,
    const float* __restrict__ topk_weights,
    const MegaMoEWorkspaceView& ws,
    int active_m_blocks,
    int n_dim,
    int k_dim,
    int num_tasks,
    int top_k,
    int hidden_size,
    int inter_size,
    int bidx,
    int gdimx,
    int num_sms,
    int tid_wg,
    ConsumerRingState& ring) {
  constexpr int SWIGLU_COLS_PER_ATOM = WGMMA_M / 2;  // 32
  constexpr int SWIGLU_COLS_PER_WARP = 8;

  const StageSchedule sch =
      compute_stage_schedule(active_m_blocks, n_dim, k_dim, bidx, gdimx, num_sms);
  TileCursor cursor(sch, bidx, gdimx);

  while (cursor.has_next()) {
    const TileSlice slice = cursor.pop();
    float accs[NUM_M_ATOMS][4];
#pragma unroll
    for (int m_i = 0; m_i < NUM_M_ATOMS; ++m_i) {
      accs[m_i][0] = 0.0f;
      accs[m_i][1] = 0.0f;
      accs[m_i][2] = 0.0f;
      accs[m_i][3] = 0.0f;
    }

    for (int k_tile = slice.k_start; k_tile < slice.k_end; ++k_tile) {
      mbarrier_wait_parity(&shm->w_mbar_full[ring.stage], ring.full_parity);
      mbarrier_wait_parity(&shm->a_mbar_full[ring.stage], ring.full_parity);

      wgmma_k_tile_accumulate(shm, ring.stage, ring.stage, tid_wg, accs);

      // Lock-free per-warp mbarrier release (4 Consumer warps arrive independently).
      __syncwarp();
      if ((tid_wg & 31) == 0) {
        mbarrier_arrive(&shm->w_mbar_empty[ring.stage]);
        mbarrier_arrive(&shm->a_mbar_empty[ring.stage]);
      }
      ring.advance();
    }

    const int warp_wg = tid_wg >> 5;
    const int lane = tid_wg & 31;
    const int g_lane = lane >> 2;
    const int tok_0 = (lane & 3) * 2;
    const int tok_1 = tok_0 + 1;
    const int row_in_atom_0 = warp_wg * 16 + g_lane;
    const int row_in_atom_1 = row_in_atom_0 + 8;

    if constexpr (Stage == 0) {
      const int seg_len = slice.k_end - slice.k_start;
      const bool do_write =
          (seg_len == sch.total_k_tiles) ||
          reduce_streamk_split_tile(shm, ws, sch, slice.tile_end, seg_len, tid_wg, accs);

      if (do_write) {
        const int tid0 = ws.sorted_task_ids[slice.pid_m * BM + tok_0];
        const int tid1 = ws.sorted_task_ids[slice.pid_m * BM + tok_1];
        const bool v0 = tid0 < num_tasks;
        const bool v1 = tid1 < num_tasks;
        const int col_base = (slice.pid_n * BN) / 2 + warp_wg * SWIGLU_COLS_PER_WARP + g_lane;

#pragma unroll
        for (int m_i = 0; m_i < NUM_M_ATOMS; ++m_i) {
          const int col = col_base + m_i * SWIGLU_COLS_PER_ATOM;
          if (v0) {
            ptx_st_global_cg_b16(
                &ws.temp_act[static_cast<std::int64_t>(tid0) * inter_size + col],
                __float2bfloat16(ptx_fast_silu_mul_f32(accs[m_i][0], accs[m_i][2])));
          }
          if (v1) {
            ptx_st_global_cg_b16(
                &ws.temp_act[static_cast<std::int64_t>(tid1) * inter_size + col],
                __float2bfloat16(ptx_fast_silu_mul_f32(accs[m_i][1], accs[m_i][3])));
          }
        }
      }
    } else {
      const int tid0 = ws.sorted_task_ids[slice.pid_m * BM + tok_0];
      const int tid1 = ws.sorted_task_ids[slice.pid_m * BM + tok_1];
      const bool v0 = tid0 < num_tasks;
      const bool v1 = tid1 < num_tasks;
      const float w0 = v0 ? topk_weights[tid0] : 0.0f;
      const float w1 = v1 ? topk_weights[tid1] : 0.0f;
      const int n_base = slice.pid_n * BN;

      float* out_row0 =
          v0 ? (ws.down_partial_out + static_cast<std::int64_t>(tid0 / top_k) * hidden_size)
             : nullptr;
      float* out_row1 =
          v1 ? (ws.down_partial_out + static_cast<std::int64_t>(tid1 / top_k) * hidden_size)
             : nullptr;

#pragma unroll
      for (int m_i = 0; m_i < NUM_M_ATOMS; ++m_i) {
        const int col0 = n_base + m_i * WGMMA_M + row_in_atom_0;
        const int col1 = n_base + m_i * WGMMA_M + row_in_atom_1;
        if (v0) {
          ptx_red_global_add_f32(out_row0 + col0, accs[m_i][0] * w0);
          ptx_red_global_add_f32(out_row0 + col1, accs[m_i][2] * w0);
        }
        if (v1) {
          ptx_red_global_add_f32(out_row1 + col0, accs[m_i][1] * w1);
          ptx_red_global_add_f32(out_row1 + col1, accs[m_i][3] * w1);
        }
      }
    }
  }
}

}  // namespace monomoe_w4a16

#endif  // MONOMOE_W4A16_PIPELINE_CUH
