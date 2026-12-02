/*
 * Standalone PyTorch C++ extension binding for the Universal W4A16 Single-Kernel MegaMoE.
 *
 * Exports:
 *   - megamoe_w4a16_max_grid(device_id) -> (grid_x, num_sms, active_blocks_per_sm)
 *   - megamoe_w4a16_forward(...)        -> launches the single persistent MegaMoE kernel
 */

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <mutex>
#include <tuple>
#include <vector>

#include "src/megamoe_kernel.cuh"
#include "src/tma_desc.h"
#include "src/workspace.h"

namespace {

using namespace monomoe_w4a16;

struct DeviceLaunchConfig {
  int device_id = -1;
  int num_sms = 0;
  int active_blocks_per_sm = 0;
  int grid_x = 0;
};

DeviceLaunchConfig query_device_launch_config(int device_id) {
  static std::mutex mu;
  static std::vector<DeviceLaunchConfig> cache;

  std::lock_guard<std::mutex> lock(mu);
  for (const auto& cfg : cache) {
    if (cfg.device_id == device_id) {
      return cfg;
    }
  }

  c10::cuda::CUDAGuard guard(device_id);

  cudaError_t err = cudaFuncSetAttribute(megamoe_w4a16_kernel<0, 0, 0, 0>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(sizeof(SharedStorage)));
  TORCH_CHECK(err == cudaSuccess,
              "cudaFuncSetAttribute(generic, MaxDynamicSharedMemorySize=", sizeof(SharedStorage),
              ") failed: ", cudaGetErrorString(err));
  err = cudaFuncSetAttribute(megamoe_w4a16_kernel<2048, 512, 8, 128>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(SharedStorage)));
  TORCH_CHECK(err == cudaSuccess,
              "cudaFuncSetAttribute(specialized, MaxDynamicSharedMemorySize=",
              sizeof(SharedStorage), ") failed: ", cudaGetErrorString(err));

  int num_sms = 0;
  err = cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_id);
  TORCH_CHECK(err == cudaSuccess && num_sms > 0,
              "cudaDeviceGetAttribute(MultiProcessorCount) failed: ", cudaGetErrorString(err));

  int active_blocks_per_sm = 0;
  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_per_sm, megamoe_w4a16_kernel<2048, 512, 8, 128>, THREADS_PER_CTA,
      sizeof(SharedStorage));
  TORCH_CHECK(err == cudaSuccess && active_blocks_per_sm > 0,
              "cudaOccupancyMaxActiveBlocksPerMultiprocessor failed: ", cudaGetErrorString(err),
              " (active_blocks_per_sm=", active_blocks_per_sm, ")");

  DeviceLaunchConfig cfg;
  cfg.device_id = device_id;
  cfg.num_sms = num_sms;
  cfg.active_blocks_per_sm = active_blocks_per_sm;
  cfg.grid_x = num_sms * active_blocks_per_sm;
  cache.push_back(cfg);
  return cfg;
}

struct TmaCacheKey {
  const void* w13_ptr;
  const void* s13_ptr;
  const void* w2_ptr;
  const void* s2_ptr;
  int num_experts;
  int hidden_size;
  int inter_size;
  int group_size;

  bool operator==(const TmaCacheKey& o) const {
    return w13_ptr == o.w13_ptr && s13_ptr == o.s13_ptr && w2_ptr == o.w2_ptr &&
           s2_ptr == o.s2_ptr && num_experts == o.num_experts && hidden_size == o.hidden_size &&
           inter_size == o.inter_size && group_size == o.group_size;
  }
};

struct TmaBundle {
  TmaCacheKey key;
  CUtensorMap w13;
  CUtensorMap s13;
  CUtensorMap w2;
  CUtensorMap s2;
};

TmaBundle get_or_create_tma_bundle(const TmaCacheKey& key) {
  static std::mutex mu;
  static std::vector<TmaBundle> cache;
  constexpr std::size_t MAX_CACHE_ENTRIES = 16;

  std::lock_guard<std::mutex> lock(mu);
  for (const auto& entry : cache) {
    if (entry.key == key) {
      return entry;
    }
  }

  const std::uint32_t E = static_cast<std::uint32_t>(key.num_experts);
  const std::uint32_t H = static_cast<std::uint32_t>(key.hidden_size);
  const std::uint32_t I = static_cast<std::uint32_t>(key.inter_size);
  const std::uint32_t g = static_cast<std::uint32_t>(key.group_size);

  TmaBundle bundle;
  bundle.key = key;
  bundle.w13 = create_w4a16_weight_tma_desc(key.w13_ptr, E, 2u * I, H, NUM_M_ATOMS);
  bundle.s13 = create_w4a16_scale_tma_desc(key.s13_ptr, E, 2u * I, H / g, NUM_M_ATOMS);
  bundle.w2 = create_w4a16_weight_tma_desc(key.w2_ptr, E, H, I, NUM_M_ATOMS);
  bundle.s2 = create_w4a16_scale_tma_desc(key.s2_ptr, E, H, I / g, NUM_M_ATOMS);

  if (cache.size() >= MAX_CACHE_ENTRIES) {
    cache.erase(cache.begin());
  }
  cache.push_back(bundle);
  return bundle;
}

std::tuple<int, int, int> megamoe_w4a16_max_grid(int device_id) {
  const DeviceLaunchConfig cfg = query_device_launch_config(device_id);
  return std::make_tuple(cfg.grid_x, cfg.num_sms, cfg.active_blocks_per_sm);
}

void megamoe_w4a16_forward(
    torch::Tensor hidden,            // [T, H] bf16
    torch::Tensor w13_wgmma,         // [E, 2I/64, H/16, 128] u32/i32
    torch::Tensor w13_scales,        // [E, 2I/64, H/g, 64] bf16
    torch::Tensor w2_wgmma,          // [E, H/64, I/16, 128] u32/i32
    torch::Tensor w2_scales,         // [E, H/64, I/g, 64] bf16
    torch::Tensor topk_weights,      // [T, top_k] fp32
    torch::Tensor topk_ids,          // [T, top_k] int32
    torch::Tensor out,               // [T, H] bf16
    torch::Tensor sorted_task_ids,   // [max_padded_rows] int32
    torch::Tensor block_expert_ids,  // [max_m_blocks] int32
    torch::Tensor active_m_blocks,   // [1] int32
    torch::Tensor temp_act,          // [max_tasks, I] bf16
    torch::Tensor sk_partials,       // [grid_x, 2, 128, 4] fp32
    torch::Tensor sk_counters,       // [grid_x] int32
    torch::Tensor down_partial_out,  // [max_tokens, H] fp32
    torch::Tensor launch_flip,       // [grid_x] int32 (used as u32)
    torch::Tensor align_ready,       // [2] int32 (used as u32)
    torch::Tensor up_done,           // [2] int32 (used as u32)
    torch::Tensor down_done,         // [2] int32 (used as u32)
    int64_t group_size) {
  TORCH_CHECK(hidden.is_cuda() && hidden.is_contiguous(), "hidden must be contiguous CUDA");
  TORCH_CHECK(hidden.scalar_type() == torch::kBFloat16, "hidden must be bfloat16");
  TORCH_CHECK(hidden.dim() == 2, "hidden must have shape [T, H]");

  const int num_tokens = static_cast<int>(hidden.size(0));
  if (num_tokens == 0) {
    return;
  }

  const int hidden_size = static_cast<int>(hidden.size(1));
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() &&
                  topk_ids.scalar_type() == torch::kInt32,
              "topk_ids must be contiguous int32 CUDA");
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.is_contiguous() &&
                  topk_weights.scalar_type() == torch::kFloat32,
              "topk_weights must be contiguous float32 CUDA");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == num_tokens,
              "topk_ids must have shape [T, top_k]");
  TORCH_CHECK(topk_weights.sizes() == topk_ids.sizes(),
              "topk_weights shape must match topk_ids");

  const int top_k = static_cast<int>(topk_ids.size(1));

  TORCH_CHECK(w13_wgmma.is_cuda() && w13_wgmma.is_contiguous() && w13_wgmma.element_size() == 4,
              "w13_wgmma must be contiguous 32-bit CUDA tensor");
  TORCH_CHECK(w2_wgmma.is_cuda() && w2_wgmma.is_contiguous() && w2_wgmma.element_size() == 4,
              "w2_wgmma must be contiguous 32-bit CUDA tensor");
  TORCH_CHECK(w13_scales.is_cuda() && w13_scales.is_contiguous() &&
                  w13_scales.scalar_type() == torch::kBFloat16,
              "w13_scales must be contiguous bfloat16 CUDA");
  TORCH_CHECK(w2_scales.is_cuda() && w2_scales.is_contiguous() &&
                  w2_scales.scalar_type() == torch::kBFloat16,
              "w2_scales must be contiguous bfloat16 CUDA");
  TORCH_CHECK(w13_wgmma.dim() == 4 && w2_wgmma.dim() == 4,
              "w13_wgmma and w2_wgmma must be 4D [E, N/64, K/16, 128]");

  const int num_experts = static_cast<int>(w13_wgmma.size(0));
  const int up_n_dim = static_cast<int>(w13_wgmma.size(1)) * WGMMA_M;
  const int inter_size = up_n_dim / 2;

  TORCH_CHECK(num_experts > 0 && num_experts <= MAX_EXPERTS,
              "num_experts=", num_experts, " must be in [1, ", MAX_EXPERTS, "]");
  TORCH_CHECK(hidden_size % BN == 0 && hidden_size % BK == 0,
              "hidden_size=", hidden_size, " must be divisible by ", BN);
  TORCH_CHECK(up_n_dim % BN == 0 && inter_size % BK == 0,
              "2*I=", up_n_dim, ", I=", inter_size, " must be divisible by ", BN);
  TORCH_CHECK(group_size > 0 && (group_size % BK == 0) && (hidden_size % group_size == 0) &&
                  (inter_size % group_size == 0),
              "group_size=", group_size, " must be a multiple of ", BK,
              " and divide both H=", hidden_size, " and I=", inter_size);
  TORCH_CHECK(static_cast<int>(w13_wgmma.size(2)) * WGMMA_K == hidden_size &&
                  w13_wgmma.size(3) == THREADS_PER_WG,
              "w13_wgmma shape mismatch with H=", hidden_size);
  TORCH_CHECK(w2_wgmma.size(0) == num_experts &&
                  static_cast<int>(w2_wgmma.size(1)) * WGMMA_M == hidden_size &&
                  static_cast<int>(w2_wgmma.size(2)) * WGMMA_K == inter_size &&
                  w2_wgmma.size(3) == THREADS_PER_WG,
              "w2_wgmma shape mismatch with E=", num_experts, ", H=", hidden_size,
              ", I=", inter_size);
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kBFloat16 &&
                  out.sizes() == hidden.sizes(),
              "out must be contiguous bfloat16 CUDA with shape [T, H]");

  const int device_id = hidden.get_device();
  c10::cuda::CUDAGuard guard(device_id);
  const DeviceLaunchConfig cfg = query_device_launch_config(device_id);

  TORCH_CHECK(launch_flip.numel() >= cfg.grid_x && sk_counters.numel() >= cfg.grid_x &&
                  sk_partials.numel() >= static_cast<int64_t>(cfg.grid_x) * NUM_M_ATOMS *
                                             THREADS_PER_WG * 4,
              "workspace grid buffers too small for grid_x=", cfg.grid_x);

  const int max_m_blocks = static_cast<int>(block_expert_ids.numel());
  const int required_max_m_blocks = (num_tokens * top_k + num_experts * (BM - 1) + BM - 1) / BM;
  TORCH_CHECK(max_m_blocks >= required_max_m_blocks,
              "workspace max_m_blocks=", max_m_blocks,
              " < required=", required_max_m_blocks);
  TORCH_CHECK(sorted_task_ids.numel() >= static_cast<int64_t>(max_m_blocks) * BM &&
                  temp_act.numel() >= static_cast<int64_t>(num_tokens) * top_k * inter_size &&
                  down_partial_out.numel() >= static_cast<int64_t>(num_tokens) * hidden_size &&
                  align_ready.numel() >= 2 && up_done.numel() >= 2 && down_done.numel() >= 2,
              "workspace activation/routing/barrier buffers too small");

  const TmaCacheKey key{
      w13_wgmma.data_ptr(), w13_scales.data_ptr(), w2_wgmma.data_ptr(), w2_scales.data_ptr(),
      num_experts,          hidden_size,           inter_size,          static_cast<int>(group_size),
  };
  const TmaBundle tma = get_or_create_tma_bundle(key);

  MegaMoEWorkspaceView ws{};
  ws.sorted_task_ids = sorted_task_ids.data_ptr<std::int32_t>();
  ws.block_expert_ids = block_expert_ids.data_ptr<std::int32_t>();
  ws.active_m_blocks = active_m_blocks.data_ptr<std::int32_t>();
  ws.temp_act = reinterpret_cast<__nv_bfloat16*>(temp_act.data_ptr());
  ws.sk_partials = sk_partials.data_ptr<float>();
  ws.sk_counters = sk_counters.data_ptr<std::int32_t>();
  ws.down_partial_out = down_partial_out.data_ptr<float>();
  ws.launch_flip = reinterpret_cast<std::uint32_t*>(launch_flip.data_ptr());
  ws.align_ready = reinterpret_cast<std::uint32_t*>(align_ready.data_ptr());
  ws.up_done = reinterpret_cast<std::uint32_t*>(up_done.data_ptr());
  ws.down_done = reinterpret_cast<std::uint32_t*>(down_done.data_ptr());

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_id);
  if (hidden_size == 2048 && inter_size == 512 && top_k == 8 && group_size == 128) {
    megamoe_w4a16_kernel<2048, 512, 8, 128>
        <<<cfg.grid_x, THREADS_PER_CTA, sizeof(SharedStorage), stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()),
            tma.w13,
            tma.s13,
            tma.w2,
            tma.s2,
            topk_weights.data_ptr<float>(),
            topk_ids.data_ptr<std::int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            ws,
            num_tokens,
            top_k,
            num_experts,
            hidden_size,
            inter_size,
            static_cast<int>(group_size),
            cfg.num_sms);
  } else {
    megamoe_w4a16_kernel<0, 0, 0, 0>
        <<<cfg.grid_x, THREADS_PER_CTA, sizeof(SharedStorage), stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()),
            tma.w13,
            tma.s13,
            tma.w2,
            tma.s2,
            topk_weights.data_ptr<float>(),
            topk_ids.data_ptr<std::int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            ws,
            num_tokens,
            top_k,
            num_experts,
            hidden_size,
            inter_size,
            static_cast<int>(group_size),
            cfg.num_sms);
  }

  const cudaError_t launch_err = cudaGetLastError();
  TORCH_CHECK(launch_err == cudaSuccess,
              "megamoe_w4a16_kernel launch failed: ", cudaGetErrorString(launch_err));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("megamoe_w4a16_max_grid", &megamoe_w4a16_max_grid,
        "Query co-resident (grid_x, num_sms, active_blocks_per_sm) for MegaMoE W4A16 on SM90a");
  m.def("megamoe_w4a16_forward", &megamoe_w4a16_forward,
        "Single-kernel persistent Hopper SM90a W4A16 MegaMoE forward pass");
}
