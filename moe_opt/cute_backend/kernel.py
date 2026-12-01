"""Hopper SM90 Warp-Specialized Hybrid Stream-K W4A16 Indexed-MoE kernel (CuTe DSL).

Architecture overview:
- Schedule: Universal SM-law hybrid DP + Stream-K over ``num_tiles = active_m_blocks * num_n_tiles``.
  Full waves execute data-parallel (strided ``bidx += gdimx`` for cross-CTA L2 activation sharing);
  under-occupied grids or tail waves (< 80% wave utilization) split across ``K`` via Stream-K.
- Producer WG (128 threads): Warp 0 issues TMA bulk loads for packed weights and group scales;
  all 128 threads issue 16B ``cp.async`` gather loads for activations and signal via
  ``cp_async_mbarrier_arrive_noinc``.
- Consumer WG (128 threads): Transposed WGMMA RS ``m64n8k16`` (``BM=8``) with 11-instruction
  INT4->bf16x2 unpacking and per-group FP32 accumulator scaling (``BK = 128 = group_size``).
- Epilogue: Register-only Block-8 SwiGLU (GEMM1), L2 ``red.add.f32`` routed-weight reduction
  (GEMM2), or BF16 store. Split GEMM1 tiles reduce through a lock-free self-cleaning L2 scratchpad.

Note: Do not add ``from __future__ import annotations`` to this module; CuTe DSL
evaluates ``@cute.jit`` / ``@cute.kernel`` annotations at decoration time.
"""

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


class HopperW4A16MoEKernel:
    """Hopper SM90 Warp-Specialized Hybrid Stream-K W4A16 MoE GEMM kernel."""

    def __init__(
        self,
        bn: int = 128,
        bk: int = 128,
        bm: int = 8,
        num_stages: int = 4,
        group_size: int = 128,
        mul_routed_weight: bool = False,
        fuse_swiglu: bool = False,
        top_k_div: int = 1,
        out_top_k_div: int = 1,
        fused_atomic_out: bool = False,
    ):
        assert bm == 8, "HopperW4A16MoEKernel targets WGMMA m64n8k16 (BM=8)"
        assert bn % 64 == 0 and bn in (64, 128, 256), f"Unsupported BN={bn}"
        assert bk == 128 and group_size % bk == 0, f"BK must be 128 and divide group_size={group_size}"

        self.bm = bm
        self.bn = bn
        self.bk = bk
        self.num_m_atoms = bn // 64
        self.num_k_atoms = bk // 16
        self.num_stages = num_stages
        self.group_size = group_size
        self.mul_routed_weight = mul_routed_weight
        self.fuse_swiglu = fuse_swiglu
        self.top_k_div = top_k_div
        self.out_top_k_div = out_top_k_div
        self.use_atomic_out = fused_atomic_out

        self.num_threads_per_wg = 128
        self.threads_per_cta = 256
        self.buffer_align_bytes = 1024

        # Derive occupancy and setmaxnreg budgets from SM90 register file and SMEM capacity.
        sm_regs = 65536
        smem_cap = utils.get_smem_capacity_in_bytes("sm_90")
        stage_smem_bytes = (
            128 * self.num_k_atoms * self.num_m_atoms * 4
            + 64 * self.num_m_atoms * 2
            + self.bm * self.bk * 2
        )
        cta_smem_bytes = stage_smem_bytes * self.num_stages + 4096
        est_cons_regs = 64 + 32 * self.num_m_atoms
        prod_regs = 32

        chosen_ctas = 1
        chosen_cons_regs = 232
        for ctas in (4, 3, 2, 1):
            if ctas * cta_smem_bytes > smem_cap:
                continue
            regs_per_thr = ((sm_regs // (ctas * self.threads_per_cta)) // 8) * 8
            avail_cons = min(232, regs_per_thr * 2 - prod_regs)
            if avail_cons >= est_cons_regs:
                chosen_ctas = ctas
                chosen_cons_regs = (avail_cons // 8) * 8
                break

        self.min_blocks_per_mp = chosen_ctas
        self.producer_reg_limit = prod_regs
        self.consumer_reg_limit = chosen_cons_regs

        # Consumer-WG-only barrier for Stream-K partial-tile handoff.
        self.cons_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=self.num_threads_per_wg
        )

    def _build_mma_and_layouts(self):
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(64, self.bm),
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
            (128, self.num_k_atoms, self.num_m_atoms),
            stride=(1, 128, 128 * self.num_k_atoms),
        )
        w_smem_layout_staged = cute.make_layout(
            (128, self.num_k_atoms, self.num_m_atoms, self.num_stages),
            stride=(
                1,
                128,
                128 * self.num_k_atoms,
                128 * self.num_k_atoms * self.num_m_atoms,
            ),
        )

        s_smem_layout_stage = cute.make_layout(
            (64, 1, self.num_m_atoms),
            stride=(1, 64, 64),
        )
        s_smem_layout_staged = cute.make_layout(
            (64, 1, self.num_m_atoms, self.num_stages),
            stride=(1, 64, 64, 64 * self.num_m_atoms),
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
            (128, self.num_k_atoms, self.num_m_atoms),
        )
        tma_atom_s, tma_tensor_s = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mS,
            s_smem_layout_stage,
            (64, 1, self.num_m_atoms),
        )

        @cute.struct
        class SharedStorage:
            w_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            a_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            sk_is_last: cute.struct.MemRange[cutlass.Int32, 4]
            sW: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, cute.cosize(w_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sS: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(s_smem_layout_staged)],
                128,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(a_smem_layout_staged)],
                self.buffer_align_bytes,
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
            block=(self.threads_per_cta, 1, 1),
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
        wg_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_wg)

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
        sSkIsLast = storage.sk_is_last.get_tensor(cute.make_layout((4,)))

        w_stage_bytes = 128 * self.num_k_atoms * self.num_m_atoms * 4
        s_stage_bytes = 64 * self.num_m_atoms * 2
        tma_tx_bytes = w_stage_bytes + s_stage_bytes

        # TMA pipeline for weights + scales: 1 elected producer thread, 4 consumer signaling warps.
        w_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.w_mbar_ptr.data_ptr(),
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
            tx_count=tma_tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )

        # Async pipeline for cp.async activation gather: all 128 producer threads signal via noinc arrive.
        a_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.a_mbar_ptr.data_ptr(),
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_threads_per_wg),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_threads_per_wg),
            defer_sync=True,
        )

        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        # Hybrid DP + Stream-K work partitioning:
        # - num_tiles < 0.8 * num_sms: Stream-K over 1 wave (num_sms CTAs).
        # - 0.8 * num_sms <= num_tiles <= gdimx: pure DP.
        # - num_tiles > gdimx: full DP waves + Stream-K tail when tail < 0.8 * gdimx.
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
            if num_tiles * 10 >= num_sms_hw * 8:
                dp_tiles = num_tiles
                sk_tiles = cutlass.Int32(0)
            else:
                dp_tiles = cutlass.Int32(0)
                sk_tiles = num_tiles
                sk_grid = num_sms_hw
        elif sk_tiles * 10 >= gdimx * 8:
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
            (128, self.num_k_atoms, self.num_m_atoms),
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
            (64, 1, self.num_m_atoms),
            (0, None, None, None),
        )
        tSsS, tSgS = cpasync.tma_partition(
            tma_atom_s,
            0,
            cute.make_layout(1),
            cute.group_modes(sS, 0, 3),
            cute.group_modes(gS_tiled, 0, 3),
        )

        # Producer WG: TMA weights/scales + 128-thread non-blocking cp.async activation gather.
        if wg_idx == 0:
            cute.arch.setmaxregister_decrease(self.producer_reg_limit)

            w_prod_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_stages
            )
            a_prod_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_stages
            )

            # Explicit K_SW128 Swizzle<3,3,3> element offset for 128 threads x 16B = sA[8, 128].
            a_row = tidx // 16
            a_chunk = tidx % 16
            a_col = a_chunk * 8
            a_tile_k = a_chunk // 8
            a_swiz_chunk = (a_chunk % 8) ^ a_row
            a_stage_elem_off = a_tile_k * 512 + a_row * 64 + a_swiz_chunk * 8
            sA_base_ptr = storage.sA.data_ptr()

            a_base_ptr_i64 = ptx_ptr_to_i64(mA.iterator)
            a_row_stride_bytes = cutlass.Int64(K) * 2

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
                    src_bytes = cutlass.Int32(16) if is_valid else cutlass.Int32(0)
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
                        gmem_addr = a_row_ptr_i64 + cutlass.Int64(k_tile * self.bk + a_col) * 2
                        sA_elem_ptr = sA_base_ptr + (stage_idx * 1024 + a_stage_elem_off)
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

            tid_wg = tidx - self.num_threads_per_wg
            warp_wg = tid_wg // 32
            lane = tid_wg % 32
            g_lane = lane // 4
            t_lane = lane % 4
            row_in_atom_0 = warp_wg * 16 + g_lane
            row_in_atom_1 = row_in_atom_0 + 8
            tok_0 = 2 * t_lane
            tok_1 = tok_0 + 1

            thr_mma = tiled_mma.get_slice(tid_wg)
            tCsA = thr_mma.partition_B(sA)
            tCrA = tiled_mma.make_fragment_B(tCsA)

            dummy_a_layout = cute.make_layout((64, 16), stride=(16, 1))
            rW_shape = thr_mma.partition_A(
                cute.make_rmem_tensor(dummy_a_layout, cutlass.BFloat16)
            ).shape
            rW_bf16 = cute.make_rmem_tensor(rW_shape, cutlass.BFloat16)
            rW_u32 = cute.recast_tensor(rW_bf16, cutlass.Uint32)

            dummy_c_layout = cute.make_layout((64, self.bm))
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
            c_row_stride_bytes = cutlass.Int64(c_n_dim) * (4 if self.use_atomic_out else 2)

            sk_part_base_i64 = ptx_ptr_to_i64(mSkPartials.iterator)
            sk_cnt_base_i64 = ptx_ptr_to_i64(mSkCounters.iterator)
            sk_slot_stride_bytes = cutlass.Int64(self.num_m_atoms * 128 * 4 * 4)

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
                                thr_off = cutlass.Int64((m_i * 128 + tid_wg) * 16)
                                ptx_red_global_add_f32(slot_base_i64 + thr_off + 0, acc_m[0])
                                ptx_red_global_add_f32(slot_base_i64 + thr_off + 4, acc_m[1])
                                ptx_red_global_add_f32(slot_base_i64 + thr_off + 8, acc_m[2])
                                ptx_red_global_add_f32(slot_base_i64 + thr_off + 12, acc_m[3])

                            ptx_fence_acq_rel_gpu()
                            self.cons_sync_barrier.arrive_and_wait()

                            if tid_wg == 0:
                                old_cnt = ptx_atom_add_acq_rel_s32(
                                    sk_cnt_base_i64 + cutlass.Int64(slot) * 4, seg_len
                                )
                                is_last_i32 = (
                                    cutlass.Int32(1)
                                    if (old_cnt + seg_len == total_k_tiles)
                                    else cutlass.Int32(0)
                                )
                                sSkIsLast[0] = is_last_i32
                                if is_last_i32 == 1:
                                    ptx_st_global_cg_s32(
                                        sk_cnt_base_i64 + cutlass.Int64(slot) * 4,
                                        cutlass.Int32(0),
                                    )

                            self.cons_sync_barrier.arrive_and_wait()
                            do_write = sSkIsLast[0] != 0

                            if do_write:
                                zero_f32 = cutlass.Float32(0.0)
                                for m_i in cutlass.range_constexpr(self.num_m_atoms):
                                    acc_m = accs[m_i]
                                    thr_off = cutlass.Int64((m_i * 128 + tid_wg) * 16)
                                    acc_m[0] = ptx_ld_global_cg_f32(slot_base_i64 + thr_off + 0)
                                    acc_m[1] = ptx_ld_global_cg_f32(slot_base_i64 + thr_off + 4)
                                    acc_m[2] = ptx_ld_global_cg_f32(slot_base_i64 + thr_off + 8)
                                    acc_m[3] = ptx_ld_global_cg_f32(slot_base_i64 + thr_off + 12)
                                    ptx_st_global_cg_f32(slot_base_i64 + thr_off + 0, zero_f32)
                                    ptx_st_global_cg_f32(slot_base_i64 + thr_off + 4, zero_f32)
                                    ptx_st_global_cg_f32(slot_base_i64 + thr_off + 8, zero_f32)
                                    ptx_st_global_cg_f32(slot_base_i64 + thr_off + 12, zero_f32)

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
                                col = (n_base // 2) + m_i * 32 + warp_wg * 8 + g_lane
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
                                col0 = n_base + m_i * 64 + row_in_atom_0
                                col1 = n_base + m_i * 64 + row_in_atom_1
                                if v0:
                                    out_r0 = tid0 // self.out_top_k_div
                                    rp0 = c_base_ptr_i64 + cutlass.Int64(out_r0) * c_row_stride_bytes
                                    ptx_red_global_add_f32(rp0 + cutlass.Int64(col0) * 4, d0)
                                    ptx_red_global_add_f32(rp0 + cutlass.Int64(col1) * 4, d2)
                                if v1:
                                    out_r1 = tid1 // self.out_top_k_div
                                    rp1 = c_base_ptr_i64 + cutlass.Int64(out_r1) * c_row_stride_bytes
                                    ptx_red_global_add_f32(rp1 + cutlass.Int64(col0) * 4, d1)
                                    ptx_red_global_add_f32(rp1 + cutlass.Int64(col1) * 4, d3)
                            else:
                                if cutlass.const_expr(self.mul_routed_weight):
                                    d0 = d0 * w_route0
                                    d2 = d2 * w_route0
                                    d1 = d1 * w_route1
                                    d3 = d3 * w_route1
                                col0 = n_base + m_i * 64 + row_in_atom_0
                                col1 = n_base + m_i * 64 + row_in_atom_1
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
