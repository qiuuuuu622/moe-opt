/*
 * Single source of truth for Hopper SM90a tile geometry, register budgets,
 * Universal SM-law Stream-K threshold, and CTA SharedStorage layout.
 */

#ifndef MONOMOE_W4A16_CONFIG_H
#define MONOMOE_W4A16_CONFIG_H

#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace monomoe_w4a16 {

// ── Warp / Warpgroup / CTA Geometry ──────────────────────────────────────────

constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_WG = 4;
constexpr int THREADS_PER_WG = WARP_SIZE * WARPS_PER_WG;          // 128
constexpr int NUM_WARPGROUPS = 2;                                 // WG0=Producer, WG1=Consumer
constexpr int THREADS_PER_CTA = NUM_WARPGROUPS * THREADS_PER_WG;  // 256

// ── WGMMA m64n8k16 Tile & Pipeline Geometry ──────────────────────────────────

constexpr int BM = 8;
constexpr int BN = 256;
constexpr int BK = 128;
constexpr int WGMMA_M = 64;
constexpr int WGMMA_K = 16;
constexpr int NUM_M_ATOMS = BN / WGMMA_M;   // 4
constexpr int NUM_K_ATOMS = BK / WGMMA_K;   // 8
constexpr int NUM_STAGES = 3;
constexpr int MAX_EXPERTS = 512;

// Dynamic Hopper setmaxnreg budgets: (32 + 224) / 2 = 128 regs/thread -> 2 CTAs/SM on H100.
constexpr int PRODUCER_REGS = 32;
constexpr int CONSUMER_REGS = 224;

// TMA payload per pipeline stage: sW (16384 B) + sS (512 B) = 16896 B.
constexpr int W_STAGE_BYTES = THREADS_PER_WG * NUM_K_ATOMS * NUM_M_ATOMS * sizeof(std::uint32_t);
constexpr int S_STAGE_BYTES = WGMMA_M * NUM_M_ATOMS * sizeof(__nv_bfloat16);
constexpr int TMA_TX_BYTES = W_STAGE_BYTES + S_STAGE_BYTES;

// Universal SM-law wave utilization threshold = 0.8 (4/5), matching cute_backend/kernel.py.
constexpr int SK_UTIL_NUM = 4;
constexpr int SK_UTIL_DEN = 5;

// ── Shared Memory Layout (58368 B = 57.0 KB -> fits 2 CTAs/SM on H100) ───────

struct alignas(1024) SharedStorage {
  std::uint64_t w_mbar_full[NUM_STAGES];
  std::uint64_t w_mbar_empty[NUM_STAGES];
  std::uint64_t a_mbar_full[NUM_STAGES];
  std::uint64_t a_mbar_empty[NUM_STAGES];
  std::int32_t sk_is_last[4];
  std::int32_t active_m_blocks_smem;

  // Phase 1 align scratchpad reuses Phase 2/3 GEMM ring-buffer storage.
  union alignas(1024) {
    struct {
      std::int32_t counts[MAX_EXPERTS];
      std::int32_t seg_start[MAX_EXPERTS];
      std::int32_t cursor[MAX_EXPERTS];
      std::int32_t warp_totals[THREADS_PER_CTA / WARP_SIZE];
    } align;

    struct {
      // 3 * 4 * 8 * 128 * 4 B = 49152 B (1024B-aligned for TMA)
      alignas(1024) std::uint32_t sW[NUM_STAGES][NUM_M_ATOMS][NUM_K_ATOMS][THREADS_PER_WG];
      // 3 * 2 * 8 * 64 * 2 B = 6144 B (each [stage][tile_k] is 1024B-aligned for K_SW128)
      alignas(1024) __nv_bfloat16 sA[NUM_STAGES][2][BM][64];
      // 3 * 4 * 64 * 2 B = 1536 B (128B-aligned for TMA)
      alignas(128) __nv_bfloat16 sS[NUM_STAGES][NUM_M_ATOMS][WGMMA_M];
    } gemm;
  } u;
};

static_assert(sizeof(SharedStorage) == 58368, "SharedStorage must remain exactly 58368 bytes");

}  // namespace monomoe_w4a16

#endif  // MONOMOE_W4A16_CONFIG_H
