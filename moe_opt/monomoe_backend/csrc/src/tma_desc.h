/*
 * Host-side 3D TMA CUtensorMap factory declarations for W4A16 WGMMA weights and group scales.
 */

#ifndef MONOMOE_W4A16_TMA_DESC_H
#define MONOMOE_W4A16_TMA_DESC_H

#pragma once

#include <cuda.h>

#include <cstdint>

namespace monomoe_w4a16 {

// Weight layout: [E, N / 64, K / 16, 128] uint32 (viewed as 3D [E * (N / 64), K / 16, 128]).
// Box: (128 uint32, 8 k-atoms, num_m_atoms) -> 8 KB per TMA issue for BN=128 (num_m_atoms=2).
CUtensorMap create_w4a16_weight_tma_desc(const void* weights_ptr, std::uint32_t num_experts,
                                         std::uint32_t n_dim, std::uint32_t k_dim,
                                         std::uint32_t num_m_atoms);

// Scale layout: [E, N / 64, K / group_size, 64] bf16 (viewed as 3D [E * (N / 64), K / g, 64]).
// Box: (64 bf16, 1 group, num_m_atoms) -> 256 B per TMA issue for BN=128 (num_m_atoms=2).
CUtensorMap create_w4a16_scale_tma_desc(const void* scales_ptr, std::uint32_t num_experts,
                                        std::uint32_t n_dim, std::uint32_t num_groups,
                                        std::uint32_t num_m_atoms);

}  // namespace monomoe_w4a16

#endif  // MONOMOE_W4A16_TMA_DESC_H
