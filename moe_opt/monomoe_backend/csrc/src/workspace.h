/*
 * Persistent self-cleaning workspace descriptor for the Universal W4A16 MegaMoE kernel.
 *
 * All buffers are zero-initialized once on allocation. All three inter-phase barriers
 * (align_ready[2], up_done[2], down_done[2]) use launch-parity double buffering keyed by
 * launch_flip[bidx] & 1, while Stream-K partials and down_partial_out are zeroed in place
 * by their last consumer — requiring zero host cudaMemset across CUDA Graph replays.
 */

#ifndef MONOMOE_W4A16_WORKSPACE_H
#define MONOMOE_W4A16_WORKSPACE_H

#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace monomoe_w4a16 {

struct MegaMoEWorkspaceView {
  // Phase 1 (in-kernel align) outputs.
  std::int32_t* sorted_task_ids;   // [max_padded_rows]
  std::int32_t* block_expert_ids;  // [max_m_blocks]
  std::int32_t* active_m_blocks;   // [1]

  // Phase 2 -> Phase 3 L2-resident intermediate SwiGLU activation.
  __nv_bfloat16* temp_act;         // [max_tasks, I]

  // Self-cleaning Stream-K L2 partial-tile scratchpad for GEMM1 split boundary tiles.
  float* sk_partials;              // [grid_x, NUM_M_ATOMS, 128, 4]
  std::int32_t* sk_counters;       // [grid_x]

  // Phase 3 -> Phase 4 FP32 output accumulator (self-cleaned during Phase 4 BF16 writeback).
  float* down_partial_out;         // [max_tokens, H]

  // Per-CTA launch counter and symmetric parity double-buffered phase barriers.
  std::uint32_t* launch_flip;      // [grid_x]
  std::uint32_t* align_ready;      // [2] Phase 1 -> Phase 2
  std::uint32_t* up_done;          // [2] Phase 2 -> Phase 3
  std::uint32_t* down_done;        // [2] Phase 3 -> Phase 4
};

}  // namespace monomoe_w4a16

#endif  // MONOMOE_W4A16_WORKSPACE_H
