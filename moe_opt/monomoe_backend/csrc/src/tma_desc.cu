/*
 * Host-side 3D TMA CUtensorMap factories for W4A16 WGMMA weights and group scales.
 */

#include <cuda.h>
#include <torch/extension.h>

#include "tma_desc.h"

namespace monomoe_w4a16 {

CUtensorMap create_w4a16_weight_tma_desc(const void* weights_ptr, std::uint32_t num_experts,
                                         std::uint32_t n_dim, std::uint32_t k_dim,
                                         std::uint32_t num_m_atoms) {
  TORCH_CHECK(n_dim % 64u == 0u, "N=", n_dim, " must be divisible by 64");
  TORCH_CHECK(k_dim % 128u == 0u, "K=", k_dim, " must be divisible by 128");
  const std::uint64_t k_atoms = static_cast<std::uint64_t>(k_dim / 16u);
  const std::uint64_t total_m_atoms =
      static_cast<std::uint64_t>(num_experts) * static_cast<std::uint64_t>(n_dim / 64u);

  CUtensorMap desc{};
  constexpr std::uint32_t kRank = 3;
  // Innermost-first: dim0 = 128 threads (uint32), dim1 = K/16, dim2 = E * (N/64).
  std::uint64_t global_dim[kRank] = {128ULL, k_atoms, total_m_atoms};
  std::uint64_t global_strides[kRank - 1] = {
      128ULL * sizeof(std::uint32_t),
      k_atoms * 128ULL * sizeof(std::uint32_t),
  };
  std::uint32_t box_dim[kRank] = {128u, 8u, num_m_atoms};
  std::uint32_t elem_strides[kRank] = {1u, 1u, 1u};

  const CUresult res = cuTensorMapEncodeTiled(
      &desc, CU_TENSOR_MAP_DATA_TYPE_UINT32, kRank, const_cast<void*>(weights_ptr), global_dim,
      global_strides, box_dim, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuTensorMapEncodeTiled failed for W4A16 weights: CUresult=", static_cast<int>(res),
              " (E=", num_experts, ", N=", n_dim, ", K=", k_dim, ")");
  return desc;
}

CUtensorMap create_w4a16_scale_tma_desc(const void* scales_ptr, std::uint32_t num_experts,
                                        std::uint32_t n_dim, std::uint32_t num_groups,
                                        std::uint32_t num_m_atoms) {
  TORCH_CHECK(n_dim % 64u == 0u, "N=", n_dim, " must be divisible by 64");
  const std::uint64_t total_m_atoms =
      static_cast<std::uint64_t>(num_experts) * static_cast<std::uint64_t>(n_dim / 64u);

  CUtensorMap desc{};
  constexpr std::uint32_t kRank = 3;
  // Innermost-first: dim0 = 64 rows (bf16), dim1 = K/group_size, dim2 = E * (N/64).
  std::uint64_t global_dim[kRank] = {64ULL, static_cast<std::uint64_t>(num_groups), total_m_atoms};
  std::uint64_t global_strides[kRank - 1] = {
      64ULL * sizeof(std::uint16_t),
      static_cast<std::uint64_t>(num_groups) * 64ULL * sizeof(std::uint16_t),
  };
  std::uint32_t box_dim[kRank] = {64u, 1u, num_m_atoms};
  std::uint32_t elem_strides[kRank] = {1u, 1u, 1u};

  const CUresult res = cuTensorMapEncodeTiled(
      &desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, kRank, const_cast<void*>(scales_ptr), global_dim,
      global_strides, box_dim, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuTensorMapEncodeTiled failed for W4A16 scales: CUresult=", static_cast<int>(res),
              " (E=", num_experts, ", N=", n_dim, ", groups=", num_groups, ")");
  return desc;
}

}  // namespace monomoe_w4a16
