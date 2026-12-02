/*
 * Hopper SM90a inline PTX primitives for the Universal W4A16 Single-Kernel MegaMoE.
 *
 * Covers:
 *   - 11-instruction symmetric INT4 -> 4x bf16x2 unpacking (exact integers in [-8, 7])
 *   - RS-mode BF16 WGMMA m64n8k16 + warpgroup fence/commit/wait
 *   - 3D TMA bulk tensor copy (weights & group scales)
 *   - Non-blocking 16B cp.async with hardware zero-fill + mbarrier arrive noinc
 *   - Hopper setmaxnreg dynamic register reallocation
 *   - GPU-scope acquire/release atomics, fences, L2 cache-bypass loads/stores, and L2 FP32 reduction
 */

#ifndef MONOMOE_W4A16_PTX_UTILS_H
#define MONOMOE_W4A16_PTX_UTILS_H

#pragma once

#include <cuda.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace monomoe_w4a16 {

// ── Shared-memory pointer conversion ─────────────────────────────────────────

__device__ static __forceinline__ std::uint32_t smem_ptr_to_u32(const void* ptr) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

// ── Dynamic register reallocation (SM90a) ────────────────────────────────────

template <std::uint32_t RegCount>
__device__ static __forceinline__ void warpgroup_reg_alloc() {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(RegCount));
#endif
}

template <std::uint32_t RegCount>
__device__ static __forceinline__ void warpgroup_reg_dealloc() {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(RegCount));
#endif
}

// ── Named warpgroup barrier (128 threads) ────────────────────────────────────

template <std::uint32_t BarrierId, std::uint32_t NumThreads>
__device__ static __forceinline__ void named_barrier_sync() {
  asm volatile("bar.sync %0, %1;\n" : : "n"(BarrierId), "n"(NumThreads) : "memory");
}

// ── 11-instruction INT4 -> 4x bf16x2 unpacking (exact [-8, 7]) ──────────────

__device__ static __forceinline__ std::uint32_t ptx_unpack_pair_noshift(std::uint32_t q) {
  std::uint32_t out;
  asm("{\n"
      "  .reg .b32 t, zp;\n"
      "  mov.b32 zp, 0x43084308;\n"
      "  lop3.b32 t, %1, 0x000F000F, 0x43004300, 0xEA;\n"
      "  sub.bf16x2 %0, t, zp;\n"
      "}\n"
      : "=r"(out)
      : "r"(q));
  return out;
}

template <std::uint32_t Shift>
__device__ static __forceinline__ std::uint32_t ptx_unpack_pair_shr(std::uint32_t q) {
  std::uint32_t out;
  asm("{\n"
      "  .reg .b32 t, zp;\n"
      "  mov.b32 zp, 0x43084308;\n"
      "  shr.b32 t, %1, %2;\n"
      "  lop3.b32 t, t, 0x000F000F, 0x43004300, 0xEA;\n"
      "  sub.bf16x2 %0, t, zp;\n"
      "}\n"
      : "=r"(out)
      : "r"(q), "n"(Shift));
  return out;
}

__device__ static __forceinline__ void ptx_unpack_u32_to_4x_bf16x2(std::uint32_t q,
                                                                   std::uint32_t& a0,
                                                                   std::uint32_t& a1,
                                                                   std::uint32_t& a2,
                                                                   std::uint32_t& a3) {
  a0 = ptx_unpack_pair_noshift(q);
  a2 = ptx_unpack_pair_shr<4>(q);
  a1 = ptx_unpack_pair_shr<8>(q);
  a3 = ptx_unpack_pair_shr<12>(q);
}

// ── Hopper WGMMA RS BF16 m64n8k16 ────────────────────────────────────────────

__device__ static __forceinline__ std::uint64_t make_wgmma_desc(const void* addr,
                                                                std::uint64_t lbo,
                                                                std::uint64_t sbo,
                                                                std::uint32_t swizzle_mode) {
  std::uint64_t shm_addr = static_cast<std::uint64_t>(__cvta_generic_to_shared(addr));
  std::uint64_t desc = 0;
  desc |= (shm_addr >> 4) & 0x3FFFULL;
  desc |= ((lbo >> 4) & 0x3FFFULL) << 16;
  desc |= ((sbo >> 4) & 0x3FFFULL) << 32;
  desc |= (static_cast<std::uint64_t>(swizzle_mode) & 0x3ULL) << 62;
  return desc;
}

__device__ static __forceinline__ void wgmma_fence() {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

__device__ static __forceinline__ void wgmma_commit_group() {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}

template <std::uint32_t N>
__device__ static __forceinline__ void wgmma_wait_group() {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" : : "n"(N) : "memory");
#endif
}

template <int ScaleD>
__device__ static __forceinline__ void wgmma_m64n8k16_rs_bf16_f32(std::uint32_t a0,
                                                                  std::uint32_t a1,
                                                                  std::uint32_t a2,
                                                                  std::uint32_t a3,
                                                                  std::uint64_t desc_b, float& d0,
                                                                  float& d1, float& d2, float& d3) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, %9, 1, 1, 0;\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "n"(ScaleD));
#else
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)desc_b;
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
#endif
}

// ── Hopper mbarrier & TMA 3D ─────────────────────────────────────────────────

__device__ static __forceinline__ void mbarrier_init(std::uint64_t* bar,
                                                     std::uint32_t arrival_count) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
               :
               : "r"(smem_ptr_to_u32(bar)), "r"(arrival_count));
#endif
}

__device__ static __forceinline__ void fence_mbarrier_init_release_cluster() {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}

__device__ static __forceinline__ void mbarrier_arrive_expect_tx(std::uint64_t* bar,
                                                                 std::uint32_t tx_bytes) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :
               : "r"(smem_ptr_to_u32(bar)), "r"(tx_bytes)
               : "memory");
#endif
}

__device__ static __forceinline__ void mbarrier_arrive(std::uint64_t* bar) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"
               :
               : "r"(smem_ptr_to_u32(bar))
               : "memory");
#endif
}

__device__ static __forceinline__ void mbarrier_wait_parity(std::uint64_t* bar,
                                                            std::uint32_t parity) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  const std::uint32_t bar_addr = smem_ptr_to_u32(bar);
  asm volatile(
      "{\n"
      "  .reg .pred P;\n"
      "  WAIT_LOOP_%=:\n"
      "  mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n"
      "  @!P bra WAIT_LOOP_%=;\n"
      "}\n"
      :
      : "r"(bar_addr), "r"(parity)
      : "memory");
#endif
}

__device__ static __forceinline__ void tma_prefetch_desc(CUtensorMap const& desc) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile("prefetch.tensormap [%0];\n" : : "l"(reinterpret_cast<std::uint64_t>(&desc)));
#endif
}

__device__ static __forceinline__ void tma_load_3d(CUtensorMap const& desc, std::int32_t crd0,
                                                   std::int32_t crd1, std::int32_t crd2,
                                                   void* dst_smem, std::uint64_t* bar_smem) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4, %5}], [%2];\n"
      :
      : "r"(smem_ptr_to_u32(dst_smem)), "l"(reinterpret_cast<std::uint64_t>(&desc)),
        "r"(smem_ptr_to_u32(bar_smem)), "r"(crd0), "r"(crd1), "r"(crd2)
      : "memory");
#endif
}

// ── Non-blocking cp.async + mbarrier.arrive.noinc ────────────────────────────

__device__ static __forceinline__ void ptx_cp_async_cg_16b_zero(void* smem_ptr,
                                                                const void* gmem_ptr,
                                                                std::int32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_ptr_to_u32(smem_ptr)), "l"(gmem_ptr), "r"(src_bytes)
               : "memory");
}

__device__ static __forceinline__ void ptx_cp_async_mbarrier_arrive_noinc(std::uint64_t* bar) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"
               :
               : "r"(smem_ptr_to_u32(bar))
               : "memory");
#endif
}

// ── Cross-CTA GPU-scope synchronization, L2 reductions, and fast SiLU ────────

__device__ static __forceinline__ void ptx_fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
}

__device__ static __forceinline__ std::uint32_t ptx_ld_acquire_gpu_u32(const std::uint32_t* addr) {
  std::uint32_t val;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(val) : "l"(addr) : "memory");
  return val;
}

__device__ static __forceinline__ void ptx_st_release_gpu_u32(std::uint32_t* addr,
                                                              std::uint32_t val) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;\n" : : "l"(addr), "r"(val) : "memory");
}

__device__ static __forceinline__ std::uint32_t ptx_atom_add_acq_rel_u32(std::uint32_t* addr,
                                                                         std::uint32_t val) {
  std::uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n"
               : "=r"(old)
               : "l"(addr), "r"(val)
               : "memory");
  return old;
}

__device__ static __forceinline__ std::int32_t ptx_atom_add_acq_rel_s32(std::int32_t* addr,
                                                                        std::int32_t val) {
  std::int32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
               : "=r"(old)
               : "l"(addr), "r"(val)
               : "memory");
  return old;
}

__device__ static __forceinline__ float ptx_ld_global_cg_f32(const float* addr) {
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(addr) : "memory");
  return val;
}

__device__ static __forceinline__ void ptx_st_global_cg_f32(float* addr, float val) {
  asm volatile("st.global.cg.f32 [%0], %1;\n" : : "l"(addr), "f"(val) : "memory");
}

__device__ static __forceinline__ void ptx_st_global_cg_s32(std::int32_t* addr, std::int32_t val) {
  asm volatile("st.global.cg.s32 [%0], %1;\n" : : "l"(addr), "r"(val) : "memory");
}

__device__ static __forceinline__ void ptx_st_global_cg_b16(__nv_bfloat16* addr,
                                                            __nv_bfloat16 val) {
  const std::uint16_t bits = *reinterpret_cast<const std::uint16_t*>(&val);
  asm volatile("st.global.cg.u16 [%0], %1;\n" : : "l"(addr), "h"(bits) : "memory");
}

__device__ static __forceinline__ void ptx_red_global_add_f32(float* addr, float val) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" : : "l"(addr), "f"(val) : "memory");
}

__device__ static __forceinline__ float ptx_fast_silu_mul_f32(float gate, float up) {
  float out;
  asm("{\n"
      "  .reg .f32 neg_g, e, denom, inv, sig;\n"
      "  mul.f32        neg_g, %1, 0fBFB8AA3B;\n"
      "  ex2.approx.f32 e, neg_g;\n"
      "  add.f32        denom, e, 0f3F800000;\n"
      "  rcp.approx.f32 inv, denom;\n"
      "  mul.f32        sig, %1, inv;\n"
      "  mul.f32        %0, sig, %2;\n"
      "}\n"
      : "=f"(out)
      : "f"(gate), "f"(up));
  return out;
}

}  // namespace monomoe_w4a16

#endif  // MONOMOE_W4A16_PTX_UTILS_H
