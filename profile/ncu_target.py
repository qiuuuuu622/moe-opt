"""Nsight Compute (ncu) / Nsight Systems (nsys) profiling target for W4A16 MoE kernels.

All weight generation, repacking, JIT compilation, and warmup run before
``cudaProfilerStart``. By default, a 256 MB L2 flush executes outside each NVTX range
to measure cold-weight decode HBM bandwidth on Hopper (50 MB L2).
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from moe_opt.ops.align import moe_align_block_size
from moe_opt.triton_backend import (
    fused_moe as fused_moe_triton,
    invoke_fused_moe_gemm,
    prepare_w4a16_weights as prepare_triton_weights,
)
from test.utils import make_activations, make_raw_w4a16_weights


def _flush_l2(buf: torch.Tensor | None) -> None:
    if buf is not None:
        buf.zero_()


def main() -> None:
    parser = argparse.ArgumentParser(description="NCU/NSYS profiling target for W4A16 MoE")
    parser.add_argument(
        "--mode",
        type=str,
        default="all_gemms",
        choices=[
            "all_gemms",
            "all_e2e",
            "ours_gemm1",
            "ours_gemm1_fused",
            "ours_gemm2",
            "ours_e2e",
            "humming_gemm1",
            "humming_gemm2",
            "humming_e2e",
            "cute_e2e",
            "cute_vs_humming_e2e",
        ],
    )
    parser.add_argument("--T", type=int, default=8)
    parser.add_argument("--H", type=int, default=2048)
    parser.add_argument("--I", type=int, default=512)
    parser.add_argument("--E", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--block-m", type=int, default=16)
    parser.add_argument("--ours-only", action="store_true")
    parser.add_argument("--no-flush-l2", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    need_humming = (not args.ours_only) and (
        args.mode
        in ("all_gemms", "all_e2e", "humming_gemm1", "humming_gemm2", "humming_e2e", "cute_vs_humming_e2e")
    )
    need_cute = args.mode in ("cute_e2e", "cute_vs_humming_e2e")
    need_triton = args.mode in ("all_gemms", "all_e2e", "ours_gemm1", "ours_gemm1_fused", "ours_gemm2", "ours_e2e")
    if args.ours_only and args.mode.startswith("humming_"):
        raise ValueError(f"--ours-only cannot be combined with --mode {args.mode}")

    two_i = 2 * args.I
    num_tasks = args.T * args.top_k

    raw_weights = make_raw_w4a16_weights(args.H, args.I, args.E, group_size=args.group_size, seed=42)
    hidden, tw, tids = make_activations(args.T, args.H, args.E, args.top_k, seed=100 + args.T)
    act = torch.randn((num_tasks, args.I), dtype=hidden.dtype, device=hidden.device) * 0.1
    tw_flat = tw.reshape(-1).contiguous()

    triton_unfused = triton_fused = None
    o_sids = o_beids = o_npad = None
    out_o_g1_u = out_o_g1_f = out_o_g2 = None
    if need_triton:
        triton_unfused = prepare_triton_weights(*raw_weights, fuse_swiglu=False)
        triton_fused = prepare_triton_weights(*raw_weights, fuse_swiglu=True)
        o_sids, o_beids, o_npad = moe_align_block_size(tids, args.block_m, args.E)
        out_o_g1_u = torch.empty((num_tasks, two_i), dtype=hidden.dtype, device=hidden.device)
        out_o_g1_f = torch.empty((num_tasks, args.I), dtype=hidden.dtype, device=hidden.device)
        out_o_g2 = torch.empty((num_tasks, args.H), dtype=hidden.dtype, device=hidden.device)

    humming_moe = None
    h_sids_1 = h_beids_1 = h_npad_1 = None
    h_sids_2 = h_beids_2 = h_npad_2 = None
    out_h_g1 = out_h_g2 = None
    if need_humming:
        from test.baselines import HummingW4A16MoE

        humming_moe = HummingW4A16MoE(*raw_weights, group_size=args.group_size, dtype=torch.bfloat16)
        h_bm1, h_bm2 = humming_moe.get_block_m(args.T, args.top_k)
        h_sids_1, h_beids_1, h_npad_1 = humming_moe.align_block_size(tids, h_bm1)
        if h_bm2 == h_bm1:
            h_sids_2, h_beids_2, h_npad_2 = h_sids_1, h_beids_1, h_npad_1
        else:
            h_sids_2, h_beids_2, h_npad_2 = humming_moe.align_block_size(tids, h_bm2)
        out_h_g1 = torch.empty((num_tasks, two_i), dtype=hidden.dtype, device=hidden.device)
        out_h_g2 = torch.empty((num_tasks, args.H), dtype=hidden.dtype, device=hidden.device)

    cute_w_fused = None
    fused_moe_cute = None
    if need_cute:
        from moe_opt.cute_backend import (
            fused_moe as _fused_moe_cute,
            prepare_w4a16_weights as prepare_cute_weights,
        )

        fused_moe_cute = _fused_moe_cute
        cute_w_fused = prepare_cute_weights(*raw_weights, fuse_swiglu=True, group_size=args.group_size)

    # 256 MB flush buffer exceeds H100 50 MB L2 capacity.
    l2_buf = None if args.no_flush_l2 else torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device="cuda")

    def run_ours_gemm1():
        w13_u8_u, w13_s_u, _, _ = triton_unfused
        invoke_fused_moe_gemm(
            hidden,
            w13_u8_u,
            w13_s_u,
            out_o_g1_u,
            tw_flat,
            o_sids,
            o_beids,
            o_npad,
            top_k_div=args.top_k,
            mul_routed_weight=False,
            fuse_swiglu=False,
            group_size=args.group_size,
            block_size_m=args.block_m,
        )

    def run_ours_gemm1_fused():
        w13_u8_f, w13_s_f, _, _ = triton_fused
        invoke_fused_moe_gemm(
            hidden,
            w13_u8_f,
            w13_s_f,
            out_o_g1_f,
            tw_flat,
            o_sids,
            o_beids,
            o_npad,
            top_k_div=args.top_k,
            mul_routed_weight=False,
            fuse_swiglu=True,
            group_size=args.group_size,
            block_size_m=args.block_m,
        )

    def run_ours_gemm2():
        _, _, w2_u8, w2_s = triton_unfused
        invoke_fused_moe_gemm(
            act,
            w2_u8,
            w2_s,
            out_o_g2,
            tw_flat,
            o_sids,
            o_beids,
            o_npad,
            top_k_div=1,
            mul_routed_weight=True,
            fuse_swiglu=False,
            group_size=args.group_size,
            block_size_m=args.block_m,
        )

    def run_ours_e2e(nvtx: bool = False):
        fused_moe_triton(
            hidden,
            *triton_fused,
            tw,
            tids,
            group_size=args.group_size,
            fuse_swiglu=True,
            block_size_m=args.block_m,
            nvtx=nvtx,
        )

    def run_humming_gemm1():
        assert humming_moe is not None
        humming_moe.forward_gemm1(
            hidden, h_sids_1, h_beids_1, h_npad_1, top_k=args.top_k, valid_shape_m=num_tasks, outputs=out_h_g1
        )

    def run_humming_gemm2():
        assert humming_moe is not None
        humming_moe.forward_gemm2(
            act, h_sids_2, h_beids_2, h_npad_2, valid_shape_m=num_tasks, outputs=out_h_g2
        )

    def run_humming_e2e(nvtx: bool = False):
        assert humming_moe is not None
        humming_moe.forward(hidden, tw, tids, nvtx=nvtx)

    def run_cute_e2e(nvtx: bool = False):
        assert fused_moe_cute is not None and cute_w_fused is not None
        fused_moe_cute(hidden, *cute_w_fused, tw, tids, group_size=args.group_size, fuse_swiglu=True, nvtx=nvtx)

    tasks: list[tuple[str, callable]] = []
    if args.mode == "all_gemms":
        tasks = [
            ("ours_gemm1", run_ours_gemm1),
            ("ours_gemm1_fused", run_ours_gemm1_fused),
            ("ours_gemm2", run_ours_gemm2),
        ]
        if need_humming:
            tasks += [("humming_gemm1", run_humming_gemm1), ("humming_gemm2", run_humming_gemm2)]
    elif args.mode == "all_e2e":
        tasks = [("ours_e2e", lambda: run_ours_e2e(nvtx=True))]
        if need_humming:
            tasks.append(("humming_e2e", lambda: run_humming_e2e(nvtx=True)))
    elif args.mode == "ours_gemm1":
        tasks = [("ours_gemm1", run_ours_gemm1)]
    elif args.mode == "ours_gemm1_fused":
        tasks = [("ours_gemm1_fused", run_ours_gemm1_fused)]
    elif args.mode == "ours_gemm2":
        tasks = [("ours_gemm2", run_ours_gemm2)]
    elif args.mode == "ours_e2e":
        tasks = [("ours_e2e", lambda: run_ours_e2e(nvtx=True))]
    elif args.mode == "humming_gemm1":
        tasks = [("humming_gemm1", run_humming_gemm1)]
    elif args.mode == "humming_gemm2":
        tasks = [("humming_gemm2", run_humming_gemm2)]
    elif args.mode == "humming_e2e":
        tasks = [("humming_e2e", lambda: run_humming_e2e(nvtx=True))]
    elif args.mode == "cute_e2e":
        tasks = [("cute_e2e", lambda: run_cute_e2e(nvtx=True))]
    elif args.mode == "cute_vs_humming_e2e":
        tasks = [
            ("cute_e2e", lambda: run_cute_e2e(nvtx=True)),
            ("humming_e2e", lambda: run_humming_e2e(nvtx=True)),
        ]

    for _ in range(args.warmup):
        for _, fn in tasks:
            fn()
    torch.cuda.synchronize()

    active_e = tids.unique().numel()
    print(
        f"[NCU Target] mode={args.mode} | T={args.T} | ActE={active_e} | "
        f"tasks={[name for name, _ in tasks]} | flush_l2={not args.no_flush_l2}"
    )

    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    for name, fn in tasks:
        _flush_l2(l2_buf)
        torch.cuda.nvtx.range_push(name)
        fn()
        torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    cudart.cudaProfilerStop()


if __name__ == "__main__":
    main()
