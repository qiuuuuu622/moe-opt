"""CUDA-Graph-safe launcher and end-to-end entrypoint for the Hopper SM90 CuTe DSL backend.

Note: Do not add ``from __future__ import annotations`` to this module; CuTe DSL
evaluates ``@cute.jit`` wrapper annotations at decoration time.
"""

from contextlib import nullcontext
from functools import lru_cache

import torch


def _nvtx_range(name: str, enabled: bool):
    return torch.cuda.nvtx.range(name) if enabled else nullcontext()


@lru_cache(maxsize=16)
def _get_streamk_workspace(
    device_index: int, max_ctas: int, num_m_atoms: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate and cache the self-cleaning L2 Stream-K partial-tile scratchpad.

    Initialized to zero once; the last CTA finishing each split tile reads the
    reduced partial sum and resets its slot to zero in place before writing output.
    """
    dev = torch.device("cuda", device_index)
    sk_partials = torch.zeros((max_ctas, num_m_atoms, 128, 4), dtype=torch.float32, device=dev)
    sk_counters = torch.zeros((max_ctas,), dtype=torch.int32, device=dev)
    return sk_partials, sk_counters


@lru_cache(maxsize=64)
def _get_compiled_launcher(
    num_experts: int,
    n_dim: int,
    k_dim: int,
    group_size: int,
    bn: int,
    bk: int,
    bm: int,
    num_stages: int,
    mul_routed_weight: bool,
    fuse_swiglu: bool,
    top_k_div: int,
    out_top_k_div: int,
    fused_atomic_out: bool,
):
    """Compile and cache a raw-pointer ``@cute.jit`` launcher keyed on static problem shape."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from .kernel import HopperW4A16MoEKernel

    kernel_obj = HopperW4A16MoEKernel(
        bn=bn,
        bk=bk,
        bm=bm,
        num_stages=num_stages,
        group_size=group_size,
        mul_routed_weight=mul_routed_weight,
        fuse_swiglu=fuse_swiglu,
        top_k_div=top_k_div,
        out_top_k_div=out_top_k_div,
        fused_atomic_out=fused_atomic_out,
    )

    c_n_dim = n_dim // 2 if fuse_swiglu else n_dim
    k_atoms = k_dim // 16
    n_atoms = n_dim // 64
    num_m_atoms = bn // 64
    num_groups = k_dim // group_size

    @cute.jit
    def _launch_wrapper(
        a_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        s_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        tw_ptr: cute.Pointer,
        sids_ptr: cute.Pointer,
        beids_ptr: cute.Pointer,
        npad_ptr: cute.Pointer,
        sk_part_ptr: cute.Pointer,
        sk_cnt_ptr: cute.Pointer,
        num_a_rows: cutlass.Int32,
        num_c_rows: cutlass.Int32,
        em_rows: cutlass.Int32,
        num_m_blocks: cutlass.Int32,
        num_valid_tasks: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        mA = cute.make_tensor(a_ptr, cute.make_layout((num_a_rows, k_dim), stride=(k_dim, 1)))
        mW = cute.make_tensor(
            w_ptr,
            cute.make_layout(
                (128, k_atoms, n_atoms, num_experts),
                stride=(1, 128, 128 * k_atoms, 128 * k_atoms * n_atoms),
            ),
        )
        mS = cute.make_tensor(
            s_ptr,
            cute.make_layout(
                (64, num_groups, n_atoms, num_experts),
                stride=(1, 64, 64 * num_groups, 64 * num_groups * n_atoms),
            ),
        )
        mC = cute.make_tensor(c_ptr, cute.make_layout((num_c_rows, c_n_dim), stride=(c_n_dim, 1)))
        mTopkWeights = cute.make_tensor(tw_ptr, cute.make_layout((num_valid_tasks,)))
        mSortedIds = cute.make_tensor(sids_ptr, cute.make_layout((em_rows,)))
        mBlockEids = cute.make_tensor(beids_ptr, cute.make_layout((num_m_blocks,)))
        mNumPadded = cute.make_tensor(npad_ptr, cute.make_layout((1,)))
        mSkPartials = cute.make_tensor(
            sk_part_ptr,
            cute.make_layout(
                (grid_x, num_m_atoms, 128, 4),
                stride=(num_m_atoms * 128 * 4, 128 * 4, 4, 1),
            ),
        )
        mSkCounters = cute.make_tensor(sk_cnt_ptr, cute.make_layout((grid_x,)))

        kernel_obj(
            mA,
            mW,
            mS,
            mC,
            mTopkWeights,
            mSortedIds,
            mBlockEids,
            mNumPadded,
            mSkPartials,
            mSkCounters,
            cutlass.Int32(n_dim),
            cutlass.Int32(k_dim),
            num_m_blocks,
            num_valid_tasks,
            grid_x,
            stream,
        )

    return _launch_wrapper, kernel_obj.min_blocks_per_mp


def invoke_cute_moe_gemm(
    a: torch.Tensor,
    w_wgmma: torch.Tensor,
    w_scales: torch.Tensor,
    c: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_task_ids: torch.Tensor,
    block_expert_ids: torch.Tensor,
    num_padded_rows: torch.Tensor,
    top_k_div: int,
    mul_routed_weight: bool,
    fuse_swiglu: bool = False,
    group_size: int = 128,
    block_size_m: int = 8,
    block_size_n: int | None = None,
    block_size_k: int = 128,
    num_stages: int = 4,
    out_top_k_div: int = 1,
    fused_atomic_out: bool = False,
) -> None:
    """Launch a single Hopper SM90 Hybrid Stream-K W4A16 MoE GEMM.

    Args:
        a: ``[T, H]`` or ``[num_tasks, I]`` bf16 activations.
        w_wgmma: ``[E, N // 64, K // 16, 128]`` uint32 repacked weights.
        w_scales: ``[E, N // 64, K // group_size, 64]`` bf16 group scales.
        c: ``[num_tasks, N]`` (or ``N // 2`` with ``fuse_swiglu=True``) bf16,
            or zeroed ``[T, H]`` fp32 when ``fused_atomic_out=True``.
    """
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    assert a.dtype == torch.bfloat16 and w_scales.dtype == torch.bfloat16
    num_experts, n_atoms, k_atoms, thr_dim = w_wgmma.shape
    assert thr_dim == 128
    n_dim = n_atoms * 64
    k_dim = k_atoms * 16
    bn = 128 if block_size_n is None else block_size_n
    if fused_atomic_out:
        assert c.dtype == torch.float32, "fused_atomic_out=True requires a zeroed fp32 output buffer"
    else:
        assert c.dtype == torch.bfloat16

    launcher, ctas_per_sm = _get_compiled_launcher(
        num_experts=num_experts,
        n_dim=n_dim,
        k_dim=k_dim,
        group_size=group_size,
        bn=bn,
        bk=block_size_k,
        bm=block_size_m,
        num_stages=num_stages,
        mul_routed_weight=mul_routed_weight,
        fuse_swiglu=fuse_swiglu,
        top_k_div=top_k_div,
        out_top_k_div=out_top_k_div,
        fused_atomic_out=fused_atomic_out,
    )

    num_sms = torch.cuda.get_device_properties(a.device).multi_processor_count
    grid_x = num_sms * ctas_per_sm
    num_m_blocks = block_expert_ids.numel()
    sk_partials, sk_counters = _get_streamk_workspace(a.device.index, grid_x, bn // 64)

    c_elem_ty = cutlass.Float32 if fused_atomic_out else cutlass.BFloat16
    stream = cuda.CUstream(torch.cuda.current_stream(a.device).cuda_stream)

    launcher(
        make_ptr(cutlass.BFloat16, a.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint32, w_wgmma.data_ptr(), cute.AddressSpace.gmem, assumed_align=128),
        make_ptr(cutlass.BFloat16, w_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=128),
        make_ptr(c_elem_ty, c.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, sorted_task_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, block_expert_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, num_padded_rows.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Float32, sk_partials.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, sk_counters.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        a.shape[0],
        c.shape[0],
        sorted_task_ids.numel(),
        num_m_blocks,
        topk_weights.numel(),
        grid_x,
        stream,
    )


def fused_moe(
    hidden: torch.Tensor,
    w13_wgmma: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_wgmma: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    group_size: int = 128,
    fuse_swiglu: bool = True,
    block_size_m: int = 8,
    block_size_n: int | None = None,
    block_size_k: int = 128,
    num_stages: int = 4,
    nvtx: bool = False,
) -> torch.Tensor:
    """Run end-to-end W4A16 SwiGLU MoE with the Hopper SM90 CuTe DSL backend.

    Args:
        hidden: ``[T, H]`` bf16 activations.
        w13_wgmma: ``[E, 2I // 64, H // 16, 128]`` uint32 repacked gate+up weights.
        w13_scales: ``[E, 2I // 64, H // group_size, 64]`` bf16 scales.
        w2_wgmma: ``[E, H // 64, I // 16, 128]`` uint32 repacked down weights.
        w2_scales: ``[E, H // 64, I // group_size, 64]`` bf16 scales.
        topk_weights: ``[T, top_k]`` fp32 routing weights.
        topk_ids: ``[T, top_k]`` int32 expert indices.
    """
    from ..ops.activation import silu_and_mul
    from ..ops.align import moe_align_block_size

    num_tokens, hidden_size = hidden.shape
    top_k = topk_ids.shape[1]
    num_experts, two_i_atoms, _, _ = w13_wgmma.shape
    two_i = two_i_atoms * 64
    intermediate_size = two_i // 2
    num_tasks = num_tokens * top_k

    with _nvtx_range("cute_align", nvtx):
        sorted_ids, blk_eids, n_pad = moe_align_block_size(topk_ids, block_size_m, num_experts)
    tw = topk_weights.reshape(-1).contiguous()

    common = dict(
        sorted_task_ids=sorted_ids,
        block_expert_ids=blk_eids,
        num_padded_rows=n_pad,
        group_size=group_size,
        block_size_m=block_size_m,
        block_size_n=block_size_n,
        block_size_k=block_size_k,
        num_stages=num_stages,
    )

    if fuse_swiglu:
        act = torch.empty((num_tasks, intermediate_size), dtype=hidden.dtype, device=hidden.device)
        with _nvtx_range("cute_gemm1_fused", nvtx):
            invoke_cute_moe_gemm(
                hidden,
                w13_wgmma,
                w13_scales,
                act,
                tw,
                top_k_div=top_k,
                mul_routed_weight=False,
                fuse_swiglu=True,
                out_top_k_div=1,
                fused_atomic_out=False,
                **common,
            )
    else:
        cache1 = torch.empty((num_tasks, two_i), dtype=hidden.dtype, device=hidden.device)
        with _nvtx_range("cute_gemm1", nvtx):
            invoke_cute_moe_gemm(
                hidden,
                w13_wgmma,
                w13_scales,
                cache1,
                tw,
                top_k_div=top_k,
                mul_routed_weight=False,
                fuse_swiglu=False,
                out_top_k_div=1,
                fused_atomic_out=False,
                **common,
            )
        with _nvtx_range("cute_silu_mul", nvtx):
            act = silu_and_mul(cache1, interleaved=False)

    out_fp32 = torch.zeros((num_tokens, hidden_size), dtype=torch.float32, device=hidden.device)
    with _nvtx_range("cute_gemm2_reduce", nvtx):
        invoke_cute_moe_gemm(
            act,
            w2_wgmma,
            w2_scales,
            out_fp32,
            tw,
            top_k_div=1,
            mul_routed_weight=True,
            fuse_swiglu=False,
            out_top_k_div=top_k,
            fused_atomic_out=True,
            **common,
        )
    with _nvtx_range("cute_cast_out", nvtx):
        return out_fp32.to(hidden.dtype)
