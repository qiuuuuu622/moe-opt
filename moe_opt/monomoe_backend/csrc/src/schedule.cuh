/*
 * Universal SM-law Hybrid Data-Parallel + Stream-K tile scheduler and cursor.
 *
 * Full waves run data-parallel (strided bidx += gdimx for cross-CTA L2 activation reuse);
 * under-occupied grids or tail waves below SK_UTIL_NUM / SK_UTIL_DEN (0.8) split across K.
 * Shared identically by Producer and Consumer WGs so mbarrier counts stay 1:1 lockstep.
 */

#ifndef MONOMOE_W4A16_SCHEDULE_CUH
#define MONOMOE_W4A16_SCHEDULE_CUH

#pragma once

#include "config.h"

namespace monomoe_w4a16 {

struct StageSchedule {
  int num_n_tiles;
  int total_k_tiles;
  int dp_tiles;
  int sk_tiles;
  int sk_grid;
  int sk_iter_begin;
  int sk_iter_end;
};

struct TileSlice {
  int pid_m;
  int pid_n;
  int k_start;
  int k_end;
  int tile_end;
};

__device__ static __forceinline__ StageSchedule compute_stage_schedule(
    int active_m_blocks, int n_dim, int k_dim, int bidx, int gdimx, int num_sms) {
  StageSchedule sch{};
  sch.num_n_tiles = n_dim / BN;
  sch.total_k_tiles = k_dim / BK;
  const int num_tiles = active_m_blocks * sch.num_n_tiles;

  int dp_tiles = (num_tiles / gdimx) * gdimx;
  int sk_tiles = num_tiles - dp_tiles;
  int sk_grid = gdimx;

  if (num_tiles <= gdimx) {
    if (num_tiles * SK_UTIL_DEN >= num_sms * SK_UTIL_NUM) {
      dp_tiles = num_tiles;
      sk_tiles = 0;
    } else {
      dp_tiles = 0;
      sk_tiles = num_tiles;
      sk_grid = num_sms;
    }
  } else if (sk_tiles * SK_UTIL_DEN >= gdimx * SK_UTIL_NUM) {
    dp_tiles = num_tiles;
    sk_tiles = 0;
  }

  const int sk_total_iters = sk_tiles * sch.total_k_tiles;
  const int base_iters = sk_total_iters / sk_grid;
  const int rem_iters = sk_total_iters % sk_grid;

  int sk_iter_begin = 0;
  int sk_iter_end = 0;
  if (bidx < sk_grid) {
    sk_iter_begin = bidx * base_iters + (bidx < rem_iters ? bidx : rem_iters);
    sk_iter_end = sk_iter_begin + base_iters + (bidx < rem_iters ? 1 : 0);
  }

  sch.dp_tiles = dp_tiles;
  sch.sk_tiles = sk_tiles;
  sch.sk_grid = sk_grid;
  sch.sk_iter_begin = sk_iter_begin;
  sch.sk_iter_end = sk_iter_end;
  return sch;
}

struct TileCursor {
  const StageSchedule& sch;
  int dp_tile_id;
  int sk_cur;
  int gdimx;

  __device__ __forceinline__ TileCursor(const StageSchedule& s, int bidx, int grid_x)
      : sch(s), dp_tile_id(bidx), sk_cur(s.sk_iter_begin), gdimx(grid_x) {}

  __device__ __forceinline__ bool has_next() const {
    return (dp_tile_id < sch.dp_tiles) || (sk_cur < sch.sk_iter_end);
  }

  __device__ __forceinline__ TileSlice pop() {
    TileSlice out{};
    int tile_id = 0;
    if (dp_tile_id < sch.dp_tiles) {
      tile_id = dp_tile_id;
      out.k_start = 0;
      out.k_end = sch.total_k_tiles;
      out.tile_end = 0;
      dp_tile_id += gdimx;
    } else {
      const int sk_local_tile = sk_cur / sch.total_k_tiles;
      tile_id = sch.dp_tiles + sk_local_tile;
      out.k_start = sk_cur % sch.total_k_tiles;
      out.tile_end = (sk_local_tile + 1) * sch.total_k_tiles;
      const int seg_end = out.tile_end < sch.sk_iter_end ? out.tile_end : sch.sk_iter_end;
      out.k_end = out.k_start + (seg_end - sk_cur);
      sk_cur = seg_end;
    }
    out.pid_n = tile_id % sch.num_n_tiles;
    out.pid_m = tile_id / sch.num_n_tiles;
    return out;
  }
};

// Map a split Stream-K boundary tile to its unique owning scratchpad slot in [0, sk_grid).
__device__ static __forceinline__ int compute_streamk_slot(const StageSchedule& sch, int tile_end) {
  const int sk_total_iters = sch.sk_tiles * sch.total_k_tiles;
  const int base_iters = sk_total_iters / sch.sk_grid;
  const int rem_iters = sk_total_iters % sch.sk_grid;
  const int sk_cutoff = rem_iters * (base_iters + 1);
  const int sk_base_safe = base_iters > 0 ? base_iters : 1;
  const int last_it = tile_end - 1;
  return (last_it < sk_cutoff) ? (last_it / (base_iters + 1))
                               : (rem_iters + (last_it - sk_cutoff) / sk_base_safe);
}

}  // namespace monomoe_w4a16

#endif  // MONOMOE_W4A16_SCHEDULE_CUH
