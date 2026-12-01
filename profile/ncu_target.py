"""Nsight Compute (ncu) / Nsight Systems (nsys) 专用打点靶标脚本。

设计原则：
  1. 权重生成、离线预处理、Humming transform、JIT 编译、warmup 全部放在 cudaProfilerStart 之前；
  2. 正式打点阶段默认在每个算子前执行 256MB L2 Cache Flush（位于 NVTX range 外部，不污染 kernel 列表），
     确保 H100 (50MB L2) 测到的是真实 Decode 冷权重 HBM 带宽；
  3. 仅在目标单次执行外包裹 cudaProfilerStart / Stop + 独立 NVTX range，配合
     `ncu --profile-from-start off --nvtx --nvtx-include ...` 几秒即可完成抓取。

NVTX Range 命名约定：
  - 单算子对比 (--mode all_gemms):
      ours_gemm1 -> ours_gemm1_fused -> ours_gemm2 -> humming_gemm1 -> humming_gemm2
      (若加 --ours-only，仅跑前 3 个)
  - 端到端对比 (--mode ours_e2e / humming_e2e / all_e2e):
      ours_e2e (含 ours_align / ours_gemm1_fused / ours_gemm2 / ours_reduce_sum)
      humming_e2e (含 humming_align / humming_gemm1 / humming_silu_mul / humming_gemm2 / humming_reduce_sum)
"""

import argparse
import os
import sys
import torch

_PROFILE_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_PROFILE_DIR)
_TEST_DIR = os.path.join(_REPO_ROOT, "test")
for _p in (_TEST_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from moe_opt.fused_moe import fused_moe
from moe_opt.moe_align_block_size import moe_align_block_size
from moe_opt.moe_gemm import invoke_fused_moe_gemm
from test_fused_moe import make_activations, make_w4a16_weights


def flush_l2(buf: torch.Tensor | None):
    if buf is not None:
        buf.zero_()


def main():
    parser = argparse.ArgumentParser(description="NCU/NSYS 专用 MoE W4A16 抓取靶标")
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
        ],
    )
    parser.add_argument("--T", type=int, default=8, help="Decode batch tokens (建议测 1, 8, 32)")
    parser.add_argument("--H", type=int, default=2048)
    parser.add_argument("--I", type=int, default=512)
    parser.add_argument("--E", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--block-m", type=int, default=16)
    parser.add_argument("--ours-only", action="store_true", help="只跑自研 Triton，跳过 Humming")
    parser.add_argument("--no-flush-l2", action="store_true", help="关闭冷 L2 flush（默认开启 256MB flush）")
    parser.add_argument("--warmup", type=int, default=3, help="profiler 开启前的 warmup 次数")
    args = parser.parse_args()

    need_humming = (not args.ours_only) and (
        args.mode in ("all_gemms", "all_e2e", "humming_gemm1", "humming_gemm2", "humming_e2e")
    )
    if args.ours_only and args.mode.startswith("humming_"):
        raise ValueError(f"--ours-only cannot be combined with --mode {args.mode}")

    two_i = 2 * args.I
    num_tasks = args.T * args.top_k

    # -------- 1. 数据与权重准备（在 profiler 之外） --------
    weights = make_w4a16_weights(args.H, args.I, args.E, group_size=args.group_size, seed=42)
    hidden, tw, tids = make_activations(args.T, args.H, args.E, args.top_k, seed=100 + args.T)
    act = torch.randn((num_tasks, args.I), dtype=hidden.dtype, device=hidden.device) * 0.1
    tw_flat = tw.reshape(-1).contiguous()

    w13_u8_u, w13_s_u, w2_u8, w2_s = weights["unfused"]
    w13_u8_f, w13_s_f, _, _ = weights["fused"]

    o_sids, o_beids, o_npad = moe_align_block_size(tids, args.block_m, args.E)
    out_o_g1_u = torch.empty((num_tasks, two_i), dtype=hidden.dtype, device=hidden.device)
    out_o_g1_f = torch.empty((num_tasks, args.I), dtype=hidden.dtype, device=hidden.device)
    out_o_g2 = torch.empty((num_tasks, args.H), dtype=hidden.dtype, device=hidden.device)

    humming_moe = None
    h_sids_1 = h_beids_1 = h_npad_1 = None
    h_sids_2 = h_beids_2 = h_npad_2 = None
    out_h_g1 = out_h_g2 = None
    if need_humming:
        from humming_baseline import HummingW4A16MoE

        humming_moe = HummingW4A16MoE(*weights["raw"], group_size=args.group_size, dtype=torch.bfloat16)
        h_bm1, h_bm2 = humming_moe.get_block_m(args.T, args.top_k)
        h_sids_1, h_beids_1, h_npad_1 = humming_moe.align_block_size(tids, h_bm1)
        if h_bm2 == h_bm1:
            h_sids_2, h_beids_2, h_npad_2 = h_sids_1, h_beids_1, h_npad_1
        else:
            h_sids_2, h_beids_2, h_npad_2 = humming_moe.align_block_size(tids, h_bm2)
        out_h_g1 = torch.empty((num_tasks, two_i), dtype=hidden.dtype, device=hidden.device)
        out_h_g2 = torch.empty((num_tasks, args.H), dtype=hidden.dtype, device=hidden.device)

    # 256MB L2 flush buffer (远超 H100 50MB L2)
    l2_buf = None if args.no_flush_l2 else torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device="cuda")

    def run_ours_gemm1():
        invoke_fused_moe_gemm(
            hidden, w13_u8_u, w13_s_u, out_o_g1_u, tw_flat,
            o_sids, o_beids, o_npad,
            top_k_div=args.top_k, mul_routed_weight=False, fuse_swiglu=False,
            group_size=args.group_size, block_size_m=args.block_m,
        )

    def run_ours_gemm1_fused():
        invoke_fused_moe_gemm(
            hidden, w13_u8_f, w13_s_f, out_o_g1_f, tw_flat,
            o_sids, o_beids, o_npad,
            top_k_div=args.top_k, mul_routed_weight=False, fuse_swiglu=True,
            group_size=args.group_size, block_size_m=args.block_m,
        )

    def run_ours_gemm2():
        invoke_fused_moe_gemm(
            act, w2_u8, w2_s, out_o_g2, tw_flat,
            o_sids, o_beids, o_npad,
            top_k_div=1, mul_routed_weight=True, fuse_swiglu=False,
            group_size=args.group_size, block_size_m=args.block_m,
        )

    def run_ours_e2e(nvtx: bool = False):
        fused_moe(
            hidden, *weights["fused"], tw, tids,
            group_size=args.group_size, fuse_swiglu=True, block_size_m=args.block_m, nvtx=nvtx,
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

    # 决定本次要抓取的 (nvtx_name, fn) 列表（固定顺序，便于解析脚本一一映射）
    tasks: list[tuple[str, callable]] = []
    if args.mode == "all_gemms":
        tasks = [
            ("ours_gemm1", run_ours_gemm1),
            ("ours_gemm1_fused", run_ours_gemm1_fused),
            ("ours_gemm2", run_ours_gemm2),
        ]
        if need_humming:
            tasks += [
                ("humming_gemm1", run_humming_gemm1),
                ("humming_gemm2", run_humming_gemm2),
            ]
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

    # -------- 2. Warmup（JIT 编译全部在此完成，不计入 NCU） --------
    for _ in range(args.warmup):
        for _, fn in tasks:
            fn()
    torch.cuda.synchronize()

    active_e = tids.unique().numel()
    print(
        f"[NCU Target] mode={args.mode} | T={args.T} | ActE={active_e} | "
        f"tasks={[name for name, _ in tasks]} | flush_l2={not args.no_flush_l2}"
    )

    # -------- 3. 精确打点抓取区（配合 ncu --profile-from-start off） --------
    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    for name, fn in tasks:
        flush_l2(l2_buf)
        torch.cuda.nvtx.range_push(name)
        fn()
        torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    cudart.cudaProfilerStop()


if __name__ == "__main__":
    main()
