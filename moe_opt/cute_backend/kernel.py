"""Hopper SM90 Warp-Specialized Hybrid Stream-K W4A16 Indexed-MoE kernel (CuTe DSL).

Architecture overview:
- Schedule: Universal SM-law hybrid DP + Stream-K over ``num_tiles = active_m_blocks * num_n_tiles``.
  Full waves execute data-parallel (strided ``bidx += gdimx`` for cross-CTA L2 activation sharing);
  under-occupied grids or tail waves below ``streamk_min_wave_util`` split across ``K`` via Stream-K.
- Producer WG (128 threads): Warp 0 issues TMA bulk loads for packed weights and group scales;
  all 128 threads issue 16B ``cp.async`` gather loads for activations and signal via
  ``cp_async_mbarrier_arrive_noinc``.
- Consumer WG (128 threads): Transposed WGMMA RS ``m64n8k16`` (``BM=8``) with 11-instruction
  INT4->bf16x2 unpacking and per-group FP32 accumulator scaling (``BK`` dividing ``group_size``).
- Epilogue: Register-only Block-8 SwiGLU (GEMM1), L2 ``red.add.f32`` routed-weight reduction
  (GEMM2), or BF16 store. Split GEMM1 tiles reduce through a lock-free self-cleaning L2 scratchpad.

Note: Do not add ``from __future__ import annotations`` to this module; CuTe DSL
evaluates ``@cute.jit`` / ``@cute.kernel`` annotations at decoration time.
"""

from fractions import Fraction

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from .ptx import (
    ptx_atom_add_acq_rel_s32,
    ptx_cp_async_cg_16b_zero,
    ptx_fast_silu_mul_f32,
    ptx_fence_acq_rel_gpu,
    ptx_ld_global_cg_f32,
    ptx_ptr_to_i64,
    ptx_red_global_add_f32,
    ptx_st_global_cg_f32,
    ptx_st_global_cg_s32,
    ptx_unpack_u32_to_4x_bf16x2,
)

# Hopper SM90 architectural & WGMMA m64n8k16 ISA constants.
WARP_SIZE = 32
WARPS_PER_WG = 4
THREADS_PER_WG = WARP_SIZE * WARPS_PER_WG  # 128
NUM_WARPGROUPS = 2  # 1 producer WG + 1 consumer WG
THREADS_PER_CTA = NUM_WARPGROUPS * THREADS_PER_WG  # 256

WGMMA_M = 64
WGMMA_N = 8
WGMMA_K = 16
WGMMA_LANE_GROUP_SIZE = 4  # 32 lanes = 8 row-groups x 4 token-pairs
WGMMA_ROWS_PER_WARP = WGMMA_M // WARPS_PER_WG  # 16
WGMMA_HALF_M_ROWS = WGMMA_ROWS_PER_WARP // 2  # 8
WGMMA_TOKS_PER_THREAD = 2
WGMMA_ACC_VALS_PER_THREAD = (WGMMA_M * WGMMA_N) // THREADS_PER_WG  # 4 fp32 accumulators

SM90_REGS_PER_SM = 65536
SM90_MAX_WARPS_PER_SM = 64
SM90_REG_ALLOC_GRANULARITY = 8
SM90_MAX_SETMAXNREG_PER_THREAD = 232

TMA_ALIGN_BYTES = 128
SMEM_BUFFER_ALIGN_BYTES = 1024
CP_ASYNC_BYTES = 16
K_SW128_BYTES = 128
MBAR_PAIRS_PER_STAGE = 2
SK_FLAG_SLOTS = 4

SIZEOF_BF16 = 2
SIZEOF_I32 = 4
SIZEOF_U32 = 4
SIZEOF_F32 = 4
SIZEOF_I64 = 8

K_SW128_TILE_K_ELEMS = K_SW128_BYTES // SIZEOF_BF16  # 64 bf16 elements
K_SW128_CHUNK_ELEMS = CP_ASYNC_BYTES // SIZEOF_BF16  # 8 bf16 elements (16B)


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


class HopperW4A16MoEKernel:
    """Hopper SM90 Warp-Specialized Hybrid Stream-K W4A16 MoE GEMM kernel."""

    def __init__(
        self,
        bn: int = 128,
        bk: int = 128,
        bm: int = WGMMA_N,
        num_stages: int = 4,
        group_size: int = 128,
        mul_routed_weight: bool = False,
        fuse_swiglu: bool = False,
        top_k_div: int = 1,
        out_top_k_div: int = 1,
        fused_atomic_out: bool = False,
        producer_regs: int = 32,
        consumer_base_regs: int = 64,
        consumer_regs_per_atom: int = 32,
        streamk_min_wave_util: float = 0.8,
    ):
        assert bm == WGMMA_N, f"HopperW4A16MoEKernel targets WGMMA m64n8k16 (BM={WGMMA_N})"
        assert bn >= WGMMA_M and bn % WGMMA_M == 0, f"BN={bn} must be a positive multiple of {WGMMA_M}"
        assert bk % WGMMA_K == 0 and bk % K_SW128_TILE_K_ELEMS == 0, (
            f"BK={bk} must be a multiple of {K_SW128_TILE_K_ELEMS} for K_SW128 WGMMA"
        )
        assert bm * bk == THREADS_PER_WG * K_SW128_CHUNK_ELEMS, (
            f"BM*BK ({bm * bk}) must equal 1 cp.async chunk per producer thread "
            f"({THREADS_PER_WG * K_SW128_CHUNK_ELEMS})"
        )
        assert group_size % bk == 0, f"group_size={group_size} must be divisible by BK={bk}"
        assert producer_regs % SM90_REG_ALLOC_GRANULARITY == 0
        assert 0.0 < streamk_min_wave_util <= 1.0

        self.bm = bm
        self.bn = bn
        self.bk = bk
        self.num_m_atoms = bn // WGMMA_M
        self.num_k_atoms = bk // WGMMA_K
        self.num_stages = num_stages
        self.group_size = group_size
        self.mul_routed_weight = mul_routed_weight
        self.fuse_swiglu = fuse_swiglu
        self.top_k_div = top_k_div
        self.out_top_k_div = out_top_k_div
        self.use_atomic_out = fused_atomic_out

        # Convert wave-utilization threshold to an exact integer ratio for device code.
        util_ratio = Fraction(streamk_min_wave_util).limit_denominator(100)
        self.sk_util_num = util_ratio.numerator
        self.sk_util_den = util_ratio.denominator

        # Compute exact SharedStorage footprint matching @cute.struct layout and alignments.
        w_stage_bytes = THREADS_PER_WG * self.num_k_atoms * self.num_m_atoms * SIZEOF_U32
        s_stage_bytes = WGMMA_M * self.num_m_atoms * SIZEOF_BF16
        a_stage_bytes = self.bm * self.bk * SIZEOF_BF16
        self.w_stage_bytes = w_stage_bytes
        self.s_stage_bytes = s_stage_bytes

        smem_offset = (
            2 * self.num_stages * MBAR_PAIRS_PER_STAGE * SIZEOF_I64
            + SK_FLAG_SLOTS * SIZEOF_I32
        )
        smem_offset = _align_up(smem_offset, SMEM_BUFFER_ALIGN_BYTES) + w_stage_bytes * self.num_stages
        smem_offset = _align_up(smem_offset, TMA_ALIGN_BYTES) + s_stage_bytes * self.num_stages
        smem_offset = _align_up(smem_offset, SMEM_BUFFER_ALIGN_BYTES) + a_stage_bytes * self.num_stages
        cta_smem_bytes = smem_offset

        # Derive max concurrent CTAs/SM and Hopper setmaxnreg budgets from SM90 hardware limits.
        smem_cap = utils.get_smem_capacity_in_bytes("sm_90")
        assert cta_smem_bytes <= smem_cap, (
            f"CTA SMEM ({cta_smem_bytes} B) exceeds SM90 capacity ({smem_cap} B)"
        )
        max_ctas = min(
            SM90_MAX_WARPS_PER_SM // (THREADS_PER_CTA // WARP_SIZE),
            smem_cap // cta_smem_bytes,
        )
        est_cons_regs = consumer_base_regs + consumer_regs_per_atom * self.num_m_atoms

        chosen_ctas = 1
        chosen_cons_regs = SM90_MAX_SETMAXNREG_PER_THREAD
        for ctas in range(max_ctas, 0, -1):
            regs_per_thr = (
                (SM90_REGS_PER_SM // (ctas * THREADS_PER_CTA)) // SM90_REG_ALLOC_GRANULARITY
            ) * SM90_REG_ALLOC_GRANULARITY
            avail_cons = min(
                SM90_MAX_SETMAXNREG_PER_THREAD,
                regs_per_thr * NUM_WARPGROUPS - producer_regs,
            )
            if avail_cons >= est_cons_regs:
                chosen_ctas = ctas
                chosen_cons_regs = (
                    avail_cons // SM90_REG_ALLOC_GRANULARITY
                ) * SM90_REG_ALLOC_GRANULARITY
                break

        self.min_blocks_per_mp = chosen_ctas
        self.producer_reg_limit = producer_regs
        self.consumer_reg_limit = chosen_cons_regs

        # Consumer-WG-only barrier for Stream-K partial-tile handoff.
        self.cons_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=THREADS_PER_WG
        )

    def _build_mma_and_layouts(self):
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(WGMMA_M, self.bm),
            a_source=warpgroup.OperandSource.RMEM,
        )

        a_smem_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_SW128,
            cutlass.BFloat16,
        )
        a_smem_layout_staged = cute.tile_to_shape(
            a_smem_atom,
            (self.bm, self.bk, self.num_stages),
            order=(0, 1, 2),
        )

        w_smem_layout_stage = cute.make_layout(
            (THREADS_PER_WG, self.num_k_atoms, self.num_m_atoms),
            stride=(1, THREADS_PER_WG, THREADS_PER_WG * self.num_k_atoms),
        )
        w_smem_layout_staged = cute.make_layout(
            (THREADS_PER_WG, self.num_k_atoms, self.num_m_atoms, self.num_stages),
            stride=(
                1,
                THREADS_PER_WG,
                THREADS_PER_WG * self.num_k_atoms,
                THREADS_PER_WG * self.num_k_atoms * self.num_m_atoms,
            ),
        )

        s_smem_layout_stage = cute.make_layout(
            (WGMMA_M, 1, self.num_m_atoms),
            stride=(1, WGMMA_M, WGMMA_M),
        )
        s_smem_layout_staged = cute.make_layout(
            (WGMMA_M, 1, self.num_m_atoms, self.num_stages),
            stride=(1, WGMMA_M, WGMMA_M, WGMMA_M * self.num_m_atoms),
        )

        return (
            tiled_mma,
            a_smem_layout_staged,
            w_smem_layout_stage,
            w_smem_layout_staged,
            s_smem_layout_stage,
            s_smem_layout_staged,
        )

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mW: cute.Tensor,
        mS: cute.Tensor,
        mC: cute.Tensor,
        mTopkWeights: cute.Tensor,
        mSortedIds: cute.Tensor,
        mBlockEids: cute.Tensor,
        mNumPadded: cute.Tensor,
        mSkPartials: cute.Tensor,
        mSkCounters: cute.Tensor,
        N: cutlass.Int32,
        K: cutlass.Int32,
        num_m_blocks: cutlass.Int32,
        num_valid_tasks: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        (
            tiled_mma,
            a_smem_layout_staged,
            w_smem_layout_stage,
            w_smem_layout_staged,
            s_smem_layout_stage,
            s_smem_layout_staged,
        ) = self._build_mma_and_layouts()

        tma_atom_w, tma_tensor_w = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mW,
            w_smem_layout_stage,
            (THREADS_PER_WG, self.num_k_atoms, self.num_m_atoms),
        )
        tma_atom_s, tma_tensor_s = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mS,
            s_smem_layout_stage,
            (WGMMA_M, 1, self.num_m_atoms),
        )

        @cute.struct
        class SharedStorage:
            w_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_stages * MBAR_PAIRS_PER_STAGE]
            a_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_stages * MBAR_PAIRS_PER_STAGE]
            sk_is_last: cute.struct.MemRange[cutlass.Int32, SK_FLAG_SLOTS]
            sW: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, cute.cosize(w_smem_layout_staged)],
                SMEM_BUFFER_ALIGN_BYTES,
            ]
            sS: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(s_smem_layout_staged)],
                TMA_ALIGN_BYTES,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(a_smem_layout_staged)],
                SMEM_BUFFER_ALIGN_BYTES,
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            mA,
            tma_atom_w,
            tma_tensor_w,
            tma_atom_s,
            tma_tensor_s,
            mC,
            mTopkWeights,
            mSortedIds,
            mBlockEids,
            mNumPadded,
            mSkPartials,
            mSkCounters,
            N,
            K,
            num_m_blocks,
            num_valid_tasks,
            tiled_mma,
            a_smem_layout_staged,
            w_smem_layout_staged,
            s_smem_layout_staged,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(THREADS_PER_CTA, 1, 1),
            cluster=(1, 1, 1),
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        tma_atom_w: cute.CopyAtom,
        mW_tma: cute.Tensor,
        tma_atom_s: cute.CopyAtom,
        mS_tma: cute.Tensor,
        mC: cute.Tensor,
        mTopkWeights: cute.Tensor,
        mSortedIds: cute.Tensor,
        mBlockEids: cute.Tensor,
        mNumPadded: cute.Tensor,
        mSkPartials: cute.Tensor,
        mSkCounters: cute.Tensor,
        N: cutlass.Int32,
        K: cutlass.Int32,
        num_m_blocks: cutlass.Int32,
        num_valid_tasks: cutlass.Int32,
        tiled_mma: cute.TiledMma,
        a_smem_layout_staged: cute.ComposedLayout,
        w_smem_layout_staged: cute.Layout,
        s_smem_layout_staged: cute.Layout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = cute.arch.make_warp_uniform(tidx // THREADS_PER_WG)

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_w)
            cpasync.prefetch_descriptor(tma_atom_s)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        sW = storage.sW.get_tensor(w_smem_layout_staged)
        sS = storage.sS.get_tensor(s_smem_layout_staged)
        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sSkIsLast = storage.sk_is_last.get_tensor(cute.make_layout((SK_FLAG_SLOTS,)))

        tma_tx_bytes = self.w_stage_bytes + self.s_stage_bytes

        # TMA pipeline for weights + scales: 1 elected producer thread, WARPS_PER_WG consumer signaling warps.
        w_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.w_mbar_ptr.data_ptr(),
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, WARPS_PER_WG),
            tx_count=tma_tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )

        # Async pipeline for cp.async activation gather: all THREADS_PER_WG producer threads signal via noinc arrive.
        a_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.a_mbar_ptr.data_ptr(),
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, THREADS_PER_WG),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, THREADS_PER_WG),
            defer_sync=True,
        )

        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        # Hybrid DP + Stream-K work partitioning using streamk_min_wave_util = sk_util_num / sk_util_den.
        num_padded_rows = mNumPadded[0]
        active_m_blocks = (num_padded_rows + self.bm - 1) // self.bm
        if active_m_blocks > num_m_blocks:
            active_m_blocks = num_m_blocks
        num_n_tiles = N // self.bn
        total_k_tiles = K // self.bk
        num_tiles = active_m_blocks * num_n_tiles
        num_sms_hw = gdimx // self.min_blocks_per_mp

        dp_tiles = (num_tiles // gdimx) * gdimx
        sk_tiles = num_tiles - dp_tiles
        sk_grid = gdimx

        if num_tiles <= gdimx:
            if num_tiles * self.sk_util_den >= num_sms_hw * self.sk_util_num:
                dp_tiles = num_tiles
                sk_tiles = cutlass.Int32(0)
            else:
                dp_tiles = cutlass.Int32(0)
                sk_tiles = num_tiles
                sk_grid = num_sms_hw
        elif sk_tiles * self.sk_util_den >= gdimx * self.sk_util_num:
            dp_tiles = num_tiles
            sk_tiles = cutlass.Int32(0)

        sk_total_iters = sk_tiles * total_k_tiles
        base_iters = sk_total_iters // sk_grid
        rem_iters = sk_total_iters % sk_grid
        sk_iter_begin = cutlass.Int32(0)
        sk_iter_end = cutlass.Int32(0)
        if bidx < sk_grid:
            sk_iter_begin = bidx * base_iters + (bidx if bidx < rem_iters else rem_iters)
            sk_iter_end = sk_iter_begin + base_iters + (1 if bidx < rem_iters else 0)
        sk_cutoff = rem_iters * (base_iters + 1)
        sk_base_safe = base_iters if base_iters > 0 else cutlass.Int32(1)

        gW_tiled = cute.local_tile(
            mW_tma,
            (THREADS_PER_WG, self.num_k_atoms, self.num_m_atoms),
            (0, None, None, None),
        )
        tWsW, tWgW = cpasync.tma_partition(
            tma_atom_w,
            0,
            cute.make_layout(1),
            cute.group_modes(sW, 0, 3),
            cute.group_modes(gW_tiled, 0, 3),
        )
        gS_tiled = cute.local_tile(
            mS_tma,
            (WGMMA_M, 1, self.num_m_atoms),
            (0, None, None, None),
        )
        tSsS, tSgS = cpasync.tma_partition(
            tma_atom_s,
            0,
            cute.make_layout(1),
            cute.group_modes(sS, 0, 3),
            cute.group_modes(gS_tiled, 0, 3),
        )

        # Producer WG: TMA weights/scales + THREADS_PER_WG non-blocking cp.async activation gather.
        if wg_idx == 0:
            cute.arch.setmaxregister_decrease(self.producer_reg_limit)

            w_prod_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_stages
            )
            a_prod_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_stages
            )

            # Explicit K_SW128 Swizzle<3,3,3> element offset for sA[bm, bk].
            a_chunks_per_row = self.bk // K_SW128_CHUNK_ELEMS
            a_chunks_per_swiz_tile = K_SW128_TILE_K_ELEMS // K_SW128_CHUNK_ELEMS
            a_swiz_tile_elems = self.bm * K_SW128_TILE_K_ELEMS
            a_stage_elems = self.bm * self.bk

            a_row = tidx // a_chunks_per_row
            a_chunk = tidx % a_chunks_per_row
            a_col = a_chunk * K_SW128_CHUNK_ELEMS
            a_tile_k = a_chunk // a_chunks_per_swiz_tile
            a_swiz_chunk = (a_chunk % a_chunks_per_swiz_tile) ^ a_row
            a_stage_elem_off = (
                a_tile_k * a_swiz_tile_elems
                + a_row * K_SW128_TILE_K_ELEMS
                + a_swiz_chunk * K_SW128_CHUNK_ELEMS
            )
            sA_base_ptr = storage.sA.data_ptr()

            a_base_ptr_i64 = ptx_ptr_to_i64(mA.iterator)
            a_row_stride_bytes = cutlass.Int64(K) * SIZEOF_BF16

            dp_tile_id = bidx
            cur = sk_iter_begin
            has_work = (
                cutlass.Int32(1)
                if (dp_tile_id < dp_tiles)
                else (cutlass.Int32(1) if (cur < sk_iter_end) else cutlass.Int32(0))
            )
            while has_work != 0:
                tile_id = cutlass.Int32(0)
                k_start = cutlass.Int32(0)
                k_end = cutlass.Int32(0)
                if dp_tile_id < dp_tiles:
                    tile_id = dp_tile_id
                    k_end = total_k_tiles
                    dp_tile_id += gdimx
                else:
                    sk_local_tile = cur // total_k_tiles
                    tile_id = dp_tiles + sk_local_tile
                    k_start = cur % total_k_tiles
                    tile_end = (sk_local_tile + 1) * total_k_tiles
                    seg_end = tile_end if tile_end < sk_iter_end else sk_iter_end
                    k_end = k_start + (seg_end - cur)
                    cur = seg_end

                pid_n = tile_id % num_n_tiles
                pid_m = tile_id // num_n_tiles
                eid = mBlockEids[pid_m]

                if eid >= 0:
                    task_id = mSortedIds[pid_m * self.bm + a_row]
                    is_valid = task_id < num_valid_tasks
                    src_bytes = cutlass.Int32(CP_ASYNC_BYTES) if is_valid else cutlass.Int32(0)
                    safe_row = (task_id // self.top_k_div) if is_valid else cutlass.Int32(0)
                    a_row_ptr_i64 = a_base_ptr_i64 + cutlass.Int64(safe_row) * a_row_stride_bytes

                    for k_tile in range(k_start, k_end):
                        if warp_idx == 0:
                            w_pipeline.producer_acquire(w_prod_state)
                            mbar_w = w_pipeline.producer_get_barrier(w_prod_state)
                            g_idx = (k_tile * self.bk) // self.group_size
                            cute.copy(
                                tma_atom_w,
                                tWgW[(None, k_tile, pid_n, eid)],
                                tWsW[(None, w_prod_state.index)],
                                tma_bar_ptr=mbar_w,
                            )
                            cute.copy(
                                tma_atom_s,
                                tSgS[(None, g_idx, pid_n, eid)],
                                tSsS[(None, w_prod_state.index)],
                                tma_bar_ptr=mbar_w,
                            )
                            w_pipeline.producer_commit(w_prod_state)
                            w_prod_state.advance()

                        a_pipeline.producer_acquire(a_prod_state)
                        stage_idx = a_prod_state.index
                        gmem_addr = a_row_ptr_i64 + cutlass.Int64(k_tile * self.bk + a_col) * SIZEOF_BF16
                        sA_elem_ptr = sA_base_ptr + (stage_idx * a_stage_elems + a_stage_elem_off)
                        ptx_cp_async_cg_16b_zero(sA_elem_ptr, gmem_addr, src_bytes)
                        cute.arch.cp_async_mbarrier_arrive_noinc(
                            a_pipeline.producer_get_barrier(a_prod_state)
                        )
                        a_prod_state.advance()

                has_work = (
                    cutlass.Int32(1)
                    if (dp_tile_id < dp_tiles)
                    else (cutlass.Int32(1) if (cur < sk_iter_end) else cutlass.Int32(0))
                )

            if warp_idx == 0:
                w_pipeline.producer_tail(w_prod_state)
            a_pipeline.producer_tail(a_prod_state)

        # Consumer WG: WGMMA RS m64n8k16 mainloop, FP32 group acc-scale, and fused epilogue.
        else:
            cute.arch.setmaxregister_increase(self.consumer_reg_limit)

            tid_wg = tidx - THREADS_PER_WG
            warp_wg = tid_wg // WARP_SIZE
            lane = tid_wg % WARP_SIZE
            g_lane = lane // WGMMA_LANE_GROUP_SIZE
            t_lane = lane % WGMMA_LANE_GROUP_SIZE
            row_in_atom_0 = warp_wg * WGMMA_ROWS_PER_WARP + g_lane
            row_in_atom_1 = row_in_atom_0 + WGMMA_HALF_M_ROWS
            tok_0 = WGMMA_TOKS_PER_THREAD * t_lane
            tok_1 = tok_0 + 1

            thr_mma = tiled_mma.get_slice(tid_wg)
            tCsA = thr_mma.partition_B(sA)
            tCrA = tiled_mma.make_fragment_B(tCsA)

            dummy_a_layout = cute.make_layout((WGMMA_M, WGMMA_K), stride=(WGMMA_K, 1))
            rW_shape = thr_mma.partition_A(
                cute.make_rmem_tensor(dummy_a_layout, cutlass.BFloat16)
            ).shape
            rW_bf16 = cute.make_rmem_tensor(rW_shape, cutlass.BFloat16)
            rW_u32 = cute.recast_tensor(rW_bf16, cutlass.Uint32)

            dummy_c_layout = cute.make_layout((WGMMA_M, self.bm))
            acc_atom_shape = thr_mma.partition_C(
                cute.make_rmem_tensor(dummy_c_layout, cutlass.Float32)
            ).shape

            accs = [
                cute.make_rmem_tensor(acc_atom_shape, cutlass.Float32)
                for _ in range(self.num_m_atoms)
            ]
            group_accs = [
                cute.make_rmem_tensor(acc_atom_shape, cutlass.Float32)
                for _ in range(self.num_m_atoms)
            ]

            w_cons_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_stages
            )
            a_cons_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_stages
            )

            c_base_ptr_i64 = ptx_ptr_to_i64(mC.iterator)
            c_n_dim = N // 2 if self.fuse_swiglu else N
            c_elem_bytes = SIZEOF_F32 if self.use_atomic_out else SIZEOF_BF16
            c_row_stride_bytes = cutlass.Int64(c_n_dim) * c_elem_bytes

            sk_part_base_i64 = ptx_ptr_to_i64(mSkPartials.iterator)
            sk_cnt_base_i64 = ptx_ptr_to_i64(mSkCounters.iterator)
            sk_thr_bytes = WGMMA_ACC_VALS_PER_THREAD * SIZEOF_F32
            sk_slot_stride_bytes = cutlass.Int64(self.num_m_atoms * THREADS_PER_WG * sk_thr_bytes)

            swiglu_cols_per_atom = WGMMA_M // 2
            swiglu_cols_per_warp = WGMMA_ROWS_PER_WARP // 2

            dp_tile_id = bidx
            cur = sk_iter_begin
            has_work = (
                cutlass.Int32(1)
                if (dp_tile_id < dp_tiles)
                else (cutlass.Int32(1) if (cur < sk_iter_end) else cutlass.Int32(0))
            )
            while has_work != 0:
                tile_id = cutlass.Int32(0)
                k_start = cutlass.Int32(0)
                k_end = cutlass.Int32(0)
                tile_end = cutlass.Int32(0)
                if dp_tile_id < dp_tiles:
                    tile_id = dp_tile_id
                    k_end = total_k_tiles
                    dp_tile_id += gdimx
                else:
                    sk_local_tile = cur // total_k_tiles
                    tile_id = dp_tiles + sk_local_tile
                    k_start = cur % total_k_tiles
                    tile_end = (sk_local_tile + 1) * total_k_tiles
                    seg_end = tile_end if tile_end < sk_iter_end else sk_iter_end
                    k_end = k_start + (seg_end - cur)
                    cur = seg_end

                seg_len = k_end - k_start
                pid_n = tile_id % num_n_tiles
                pid_m = tile_id // num_n_tiles
                eid = mBlockEids[pid_m]

                if eid >= 0:
                    for m_i in cutlass.range_constexpr(self.num_m_atoms):
                        accs[m_i].fill(0.0)

                    for k_tile in range(k_start, k_end):
                        w_pipeline.consumer_wait(w_cons_state)
                        a_pipeline.consumer_wait(a_cons_state)
                        w_stage = w_cons_state.index
                        a_stage = a_cons_state.index

                        warpgroup.fence()
                        for k_sub in cutlass.range_constexpr(self.num_k_atoms):
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, k_sub != 0)
                            tCrA_sub = tCrA[(None, None, k_sub, a_stage)]
                            for m_i in cutlass.range_constexpr(self.num_m_atoms):
                                q_u32 = sW[(tid_wg, k_sub, m_i, w_stage)]
                                a0, a1, a2, a3 = ptx_unpack_u32_to_4x_bf16x2(q_u32)
                                rW_u32[0] = a0
                                rW_u32[1] = a1
                                rW_u32[2] = a2
                                rW_u32[3] = a3
                                cute.gemm(
                                    tiled_mma,
                                    group_accs[m_i],
                                    rW_bf16[(None, None, 0)],
                                    tCrA_sub,
                                    group_accs[m_i],
                                )
                            warpgroup.commit_group()
                            warpgroup.wait_group(1)

                        warpgroup.wait_group(0)

                        for m_i in cutlass.range_constexpr(self.num_m_atoms):
                            s0_f32 = cutlass.Float32(sS[(row_in_atom_0, 0, m_i, w_stage)])
                            s1_f32 = cutlass.Float32(sS[(row_in_atom_1, 0, m_i, w_stage)])
                            ga = group_accs[m_i]
                            ta = accs[m_i]
                            ta[0] = ta[0] + ga[0] * s0_f32
                            ta[1] = ta[1] + ga[1] * s0_f32
                            ta[2] = ta[2] + ga[2] * s1_f32
                            ta[3] = ta[3] + ga[3] * s1_f32

                        w_pipeline.consumer_release(w_cons_state)
                        a_pipeline.consumer_release(a_cons_state)
                        w_cons_state.advance()
                        a_cons_state.advance()

                    # Reduce split boundary tiles through the self-cleaning L2 scratchpad when output is non-atomic.
                    do_write = cutlass.Boolean(True)
                    if cutlass.const_expr(not self.use_atomic_out):
                        if seg_len < total_k_tiles:
                            last_it = tile_end - 1
                            slot = (
                                last_it // (base_iters + 1)
                                if last_it < sk_cutoff
                                else rem_iters + (last_it - sk_cutoff) // sk_base_safe
                            )
                            slot_base_i64 = sk_part_base_i64 + cutlass.Int64(slot) * sk_slot_stride_bytes
                            for m_i in cutlass.range_constexpr(self.num_m_atoms):
                                acc_m = accs[m_i]
                                thr_off = cutlass.Int64((m_i * THREADS_PER_WG + tid_wg) * sk_thr_bytes)
                                for v_i in cutlass.range_constexpr(WGMMA_ACC_VALS_PER_THREAD):
                                    ptx_red_global_add_f32(
                                        slot_base_i64 + thr_off + v_i * SIZEOF_F32, acc_m[v_i]
                                    )

                            ptx_fence_acq_rel_gpu()
                            self.cons_sync_barrier.arrive_and_wait()

                            if tid_wg == 0:
                                cnt_addr = sk_cnt_base_i64 + cutlass.Int64(slot) * SIZEOF_I32
                                old_cnt = ptx_atom_add_acq_rel_s32(cnt_addr, seg_len)
                                is_last_i32 = (
                                    cutlass.Int32(1)
                                    if (old_cnt + seg_len == total_k_tiles)
                                    else cutlass.Int32(0)
                                )
                                sSkIsLast[0] = is_last_i32
                                if is_last_i32 == 1:
                                    ptx_st_global_cg_s32(cnt_addr, cutlass.Int32(0))

                            self.cons_sync_barrier.arrive_and_wait()
                            do_write = sSkIsLast[0] != 0

                            if do_write:
                                zero_f32 = cutlass.Float32(0.0)
                                for m_i in cutlass.range_constexpr(self.num_m_atoms):
                                    acc_m = accs[m_i]
                                    thr_off = cutlass.Int64((m_i * THREADS_PER_WG + tid_wg) * sk_thr_bytes)
                                    for v_i in cutlass.range_constexpr(WGMMA_ACC_VALS_PER_THREAD):
                                        addr = slot_base_i64 + thr_off + v_i * SIZEOF_F32
                                        acc_m[v_i] = ptx_ld_global_cg_f32(addr)
                                        ptx_st_global_cg_f32(addr, zero_f32)

                    if do_write:
                        tid0 = mSortedIds[pid_m * self.bm + tok_0]
                        tid1 = mSortedIds[pid_m * self.bm + tok_1]
                        v0 = tid0 < num_valid_tasks
                        v1 = tid1 < num_valid_tasks
                        w_route0 = mTopkWeights[tid0] if (self.mul_routed_weight and v0) else cutlass.Float32(1.0)
                        w_route1 = mTopkWeights[tid1] if (self.mul_routed_weight and v1) else cutlass.Float32(1.0)
                        n_base = pid_n * self.bn

                        for m_i in cutlass.range_constexpr(self.num_m_atoms):
                            acc_m = accs[m_i]
                            d0 = acc_m[0]
                            d1 = acc_m[1]
                            d2 = acc_m[2]
                            d3 = acc_m[3]
                            if cutlass.const_expr(self.fuse_swiglu):
                                col = (
                                    (n_base // 2)
                                    + m_i * swiglu_cols_per_atom
                                    + warp_wg * swiglu_cols_per_warp
                                    + g_lane
                                )
                                if v0:
                                    mC[(tid0, col)] = cutlass.BFloat16(ptx_fast_silu_mul_f32(d0, d2))
                                if v1:
                                    mC[(tid1, col)] = cutlass.BFloat16(ptx_fast_silu_mul_f32(d1, d3))
                            elif cutlass.const_expr(self.use_atomic_out):
                                if cutlass.const_expr(self.mul_routed_weight):
                                    d0 = d0 * w_route0
                                    d2 = d2 * w_route0
                                    d1 = d1 * w_route1
                                    d3 = d3 * w_route1
                                col0 = n_base + m_i * WGMMA_M + row_in_atom_0
                                col1 = n_base + m_i * WGMMA_M + row_in_atom_1
                                if v0:
                                    out_r0 = tid0 // self.out_top_k_div
                                    rp0 = c_base_ptr_i64 + cutlass.Int64(out_r0) * c_row_stride_bytes
                                    ptx_red_global_add_f32(rp0 + cutlass.Int64(col0) * SIZEOF_F32, d0)
                                    ptx_red_global_add_f32(rp0 + cutlass.Int64(col1) * SIZEOF_F32, d2)
                                if v1:
                                    out_r1 = tid1 // self.out_top_k_div
                                    rp1 = c_base_ptr_i64 + cutlass.Int64(out_r1) * c_row_stride_bytes
                                    ptx_red_global_add_f32(rp1 + cutlass.Int64(col0) * SIZEOF_F32, d1)
                                    ptx_red_global_add_f32(rp1 + cutlass.Int64(col1) * SIZEOF_F32, d3)
                            else:
                                if cutlass.const_expr(self.mul_routed_weight):
                                    d0 = d0 * w_route0
                                    d2 = d2 * w_route0
                                    d1 = d1 * w_route1
                                    d3 = d3 * w_route1
                                col0 = n_base + m_i * WGMMA_M + row_in_atom_0
                                col1 = n_base + m_i * WGMMA_M + row_in_atom_1
                                if v0:
                                    mC[(tid0, col0)] = cutlass.BFloat16(d0)
                                    mC[(tid0, col1)] = cutlass.BFloat16(d2)
                                if v1:
                                    mC[(tid1, col0)] = cutlass.BFloat16(d1)
                                    mC[(tid1, col1)] = cutlass.BFloat16(d3)

                has_work = (
                    cutlass.Int32(1)
                    if (dp_tile_id < dp_tiles)
                    else (cutlass.Int32(1) if (cur < sk_iter_end) else cutlass.Int32(0))
                )
