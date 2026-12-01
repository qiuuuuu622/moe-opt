import argparse
import csv
import os
import sys
import torch
import triton

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TEST_DIR)
for _p in (_TEST_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from moe_opt.fused_moe import _select_split_k, fused_moe, fused_moe_ref
from moe_opt.moe_align_block_size import moe_align_block_size
from moe_opt.moe_gemm import invoke_fused_moe_gemm
from humming_baseline import HummingW4A16MoE
from test_fused_moe import (
    bench_cuda_graph,
    check_accuracy,
    detect_gpu_peak_bw_gbs,
    make_activations,
    make_w4a16_weights,
    moe_int4_weight_bytes,
)


def single_gemm_int4_bytes(active_experts: int, N: int, K: int, group_size: int = 128) -> float:
    params = active_experts * N * K
    return params * 0.5 + (params / group_size) * 2.0


def run_accuracy_compare(
    weights: dict,
    humming_moe: HummingW4A16MoE,
    H: int,
    E: int,
    top_k: int,
    group_size: int,
    bm: int,
    acc_tokens: list[int],
):
    print("=" * 104)
    print(f"1. 三方精度对拍: Ref (FP32) vs Ours (Triton W4A16) vs Humming (W4A16) | BLOCK_M={bm}")
    print("=" * 104)
    for T in acc_tokens:
        bm1, bm2 = humming_moe.get_block_m(T, top_k)
        print(f"  T = {T} (Humming heuristic BLOCK_M: gemm1={bm1}, gemm2={bm2}):")
        hidden, tw, tids = make_activations(T, H, E, top_k, seed=42 + T)
        ref = fused_moe_ref(hidden, *weights["raw"], tw, tids, group_size=group_size)
        out_f = fused_moe(
            hidden, *weights["unfused"], tw, tids, group_size=group_size, fuse_swiglu=False, block_size_m=bm
        )
        out_t = fused_moe(
            hidden, *weights["fused"], tw, tids, group_size=group_size, fuse_swiglu=True, block_size_m=bm
        )
        out_h = humming_moe.forward(hidden, tw, tids)

        check_accuracy(out_f, ref, "Ours(F) vs Ref")
        check_accuracy(out_t, ref, "Ours(T) vs Ref")
        check_accuracy(out_h, ref, "Humming vs Ref")
        check_accuracy(out_t, out_h, "Ours(T) vs Humming")


def run_single_gemm_compare(
    weights: dict,
    humming_moe: HummingW4A16MoE,
    H: int,
    I: int,
    E: int,
    top_k: int,
    group_size: int,
    bm: int,
    token_list: list[int],
    gpu_name: str,
    peak_bw_gbs: float,
    csv_rows: list[dict],
):
    two_i = 2 * I
    w13_u8_u, w13_s_u, w2_u8, w2_s = weights["unfused"]
    w13_u8_f, w13_s_f, _, _ = weights["fused"]

    # ---- 2A. GEMM1 (Gate + Up) ----
    print("\n" + "=" * 124)
    print(
        f"2A. 单算子 GEMM1 对比 (CUDA Graph) | N=2I={two_i}, K=H={H}, E={E}, top_k={top_k}, g={group_size} "
        f"| {gpu_name}, 峰值={peak_bw_gbs:.0f} GB/s"
    )
    print("=" * 124)
    hdr1 = (
        f"{'T':>4} | {'ActE':>4} | {'H_BM':>4} | {'INT4(MB)':>8} | {'Roof(us)':>8} | "
        f"{'Ours_U(us)':>10} | {'Ours_F(us)':>10} | {'Humming(us)':>11} | "
        f"{'Ours_F BW%':>10} | {'Hum BW%':>7} | {'Ours_F/Hum':>10}"
    )
    print(hdr1)
    print("-" * len(hdr1))

    for T in token_list:
        hidden, tw, tids = make_activations(T, H, E, top_k, seed=100 + T)
        active_experts = tids.unique().numel()
        num_tasks = T * top_k
        tw_flat = tw.reshape(-1).contiguous()

        # Ours align
        o_sids, o_beids, o_npad = moe_align_block_size(tids, bm, E)
        # Humming align (严格复现 vLLM HummingIndexedExperts)
        h_bm1, _ = humming_moe.get_block_m(T, top_k)
        h_sids, h_beids, h_npad = humming_moe.align_block_size(tids, h_bm1)

        out_u = torch.empty((num_tasks, two_i), dtype=hidden.dtype, device=hidden.device)
        out_f = torch.empty((num_tasks, I), dtype=hidden.dtype, device=hidden.device)
        out_h = torch.empty((num_tasks, two_i), dtype=hidden.dtype, device=hidden.device)

        fn_ours_u = lambda: invoke_fused_moe_gemm(
            hidden, w13_u8_u, w13_s_u, out_u, tw_flat,
            o_sids, o_beids, o_npad,
            top_k_div=top_k, mul_routed_weight=False, fuse_swiglu=False,
            group_size=group_size, block_size_m=bm,
        )
        fn_ours_f = lambda: invoke_fused_moe_gemm(
            hidden, w13_u8_f, w13_s_f, out_f, tw_flat,
            o_sids, o_beids, o_npad,
            top_k_div=top_k, mul_routed_weight=False, fuse_swiglu=True,
            group_size=group_size, block_size_m=bm,
        )
        fn_hum = lambda: humming_moe.forward_gemm1(
            hidden, h_sids, h_beids, h_npad, top_k=top_k, valid_shape_m=num_tasks, outputs=out_h
        )

        # Warmup JIT
        fn_ours_u()
        fn_ours_f()
        fn_hum()
        torch.cuda.synchronize()

        t_ours_u = bench_cuda_graph(fn_ours_u) * 1e3
        t_ours_f = bench_cuda_graph(fn_ours_f) * 1e3
        t_hum = bench_cuda_graph(fn_hum) * 1e3

        w_bytes = single_gemm_int4_bytes(active_experts, two_i, H, group_size=group_size)
        w_mb = w_bytes / (1024 * 1024)
        roof_us = w_bytes / (peak_bw_gbs * 1e9) * 1e6
        ours_bw_pct = (w_bytes / (t_ours_f * 1e-6) / 1e9) / peak_bw_gbs * 100.0
        hum_bw_pct = (w_bytes / (t_hum * 1e-6) / 1e9) / peak_bw_gbs * 100.0
        ratio = t_ours_f / t_hum

        print(
            f"{T:>4} | {active_experts:>4} | {h_bm1:>4} | {w_mb:>8.2f} | {roof_us:>8.2f} | "
            f"{t_ours_u:>10.2f} | {t_ours_f:>10.2f} | {t_hum:>11.2f} | "
            f"{ours_bw_pct:>9.1f}% | {hum_bw_pct:>6.1f}% | {ratio:>9.2f}x"
        )
        csv_rows.append(
            {
                "stage": "gemm1",
                "T": T,
                "active_experts": active_experts,
                "humming_bm": h_bm1,
                "int4_mb": round(w_mb, 3),
                "roof_us": round(roof_us, 3),
                "ours_unfused_graph_us": round(t_ours_u, 3),
                "ours_fused_graph_us": round(t_ours_f, 3),
                "humming_graph_us": round(t_hum, 3),
                "ours_fused_bw_pct": round(ours_bw_pct, 2),
                "humming_bw_pct": round(hum_bw_pct, 2),
                "ours_vs_humming_ratio": round(ratio, 3),
            }
        )

    # ---- 2B. GEMM2 (Down) ----
    print("\n" + "=" * 112)
    print(
        f"2B. 单算子 GEMM2 对比 (CUDA Graph) | N=H={H}, K=I={I}, E={E}, top_k={top_k}, g={group_size} "
        f"| {gpu_name}, 峰值={peak_bw_gbs:.0f} GB/s"
    )
    print("=" * 112)
    hdr2 = (
        f"{'T':>4} | {'ActE':>4} | {'H_BM':>4} | {'INT4(MB)':>8} | {'Roof(us)':>8} | "
        f"{'Ours(us)':>10} | {'Humming(us)':>11} | "
        f"{'Ours BW%':>9} | {'Hum BW%':>7} | {'Ours/Hum':>9}"
    )
    print(hdr2)
    print("-" * len(hdr2))

    for T in token_list:
        hidden, tw, tids = make_activations(T, H, E, top_k, seed=100 + T)
        active_experts = tids.unique().numel()
        num_tasks = T * top_k
        tw_flat = tw.reshape(-1).contiguous()
        act = torch.randn((num_tasks, I), dtype=hidden.dtype, device=hidden.device) * 0.1

        o_sids, o_beids, o_npad = moe_align_block_size(tids, bm, E)
        _, h_bm2 = humming_moe.get_block_m(T, top_k)
        h_sids, h_beids, h_npad = humming_moe.align_block_size(tids, h_bm2)

        out_o = torch.empty((num_tasks, H), dtype=hidden.dtype, device=hidden.device)
        out_h = torch.empty((num_tasks, H), dtype=hidden.dtype, device=hidden.device)

        fn_ours = lambda: invoke_fused_moe_gemm(
            act, w2_u8, w2_s, out_o, tw_flat,
            o_sids, o_beids, o_npad,
            top_k_div=1, mul_routed_weight=True, fuse_swiglu=False,
            group_size=group_size, block_size_m=bm,
        )
        fn_hum = lambda: humming_moe.forward_gemm2(
            act, h_sids, h_beids, h_npad, valid_shape_m=num_tasks, outputs=out_h
        )

        fn_ours()
        fn_hum()
        torch.cuda.synchronize()

        t_ours = bench_cuda_graph(fn_ours) * 1e3
        t_hum = bench_cuda_graph(fn_hum) * 1e3

        w_bytes = single_gemm_int4_bytes(active_experts, H, I, group_size=group_size)
        w_mb = w_bytes / (1024 * 1024)
        roof_us = w_bytes / (peak_bw_gbs * 1e9) * 1e6
        ours_bw_pct = (w_bytes / (t_ours * 1e-6) / 1e9) / peak_bw_gbs * 100.0
        hum_bw_pct = (w_bytes / (t_hum * 1e-6) / 1e9) / peak_bw_gbs * 100.0
        ratio = t_ours / t_hum

        print(
            f"{T:>4} | {active_experts:>4} | {h_bm2:>4} | {w_mb:>8.2f} | {roof_us:>8.2f} | "
            f"{t_ours:>10.2f} | {t_hum:>11.2f} | "
            f"{ours_bw_pct:>8.1f}% | {hum_bw_pct:>6.1f}% | {ratio:>8.2f}x"
        )
        csv_rows.append(
            {
                "stage": "gemm2",
                "T": T,
                "active_experts": active_experts,
                "humming_bm": h_bm2,
                "int4_mb": round(w_mb, 3),
                "roof_us": round(roof_us, 3),
                "ours_unfused_graph_us": round(t_ours, 3),
                "ours_fused_graph_us": round(t_ours, 3),
                "humming_graph_us": round(t_hum, 3),
                "ours_fused_bw_pct": round(ours_bw_pct, 2),
                "humming_bw_pct": round(hum_bw_pct, 2),
                "ours_vs_humming_ratio": round(ratio, 3),
            }
        )


    # ---- 2C. moe_align_block_size 对比 (Ours Triton vs SGLang CUDA) ----
    print("\n" + "=" * 88)
    print(f"2C. moe_align_block_size 对比 (CUDA Graph) | E={E}, top_k={top_k}, Ours_BM={bm}")
    print("=" * 88)
    hdr_a = f"{'T':>4} | {'Tasks':>5} | {'H_BM':>4} | {'Ours_Align(us)':>14} | {'SGL_Align(us)':>13} | {'Ours/SGL':>9}"
    print(hdr_a)
    print("-" * len(hdr_a))
    for T in token_list:
        _, _, tids = make_activations(T, H, E, top_k, seed=100 + T)
        h_bm1, _ = humming_moe.get_block_m(T, top_k)
        fn_oa = lambda: moe_align_block_size(tids, bm, E)
        fn_sa = lambda: humming_moe.align_block_size(tids, h_bm1)
        fn_oa()
        fn_sa()
        torch.cuda.synchronize()
        t_oa = bench_cuda_graph(fn_oa) * 1e3
        t_sa = bench_cuda_graph(fn_sa) * 1e3
        print(f"{T:>4} | {T * top_k:>5} | {h_bm1:>4} | {t_oa:>14.2f} | {t_sa:>13.2f} | {t_oa / t_sa:>8.2f}x")


def run_e2e_compare(
    weights: dict,
    humming_moe: HummingW4A16MoE,
    H: int,
    I: int,
    E: int,
    top_k: int,
    group_size: int,
    bm: int,
    token_list: list[int],
    gpu_name: str,
    peak_bw_gbs: float,
    csv_rows: list[dict],
):
    print("\n" + "=" * 154)
    print(
        f"3. 端到端 Fused MoE 对比 (Eager + CUDA Graph): Ours (Triton W4A16) vs SGLang + Humming (W4A16) | "
        f"H={H}, I={I}, E={E}, top_k={top_k}, g={group_size}, Ours_BM={bm} | {gpu_name}, 峰值={peak_bw_gbs:.0f} GB/s"
    )
    print("=" * 154)
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    hdr = (
        f"{'T':>4} | {'ActE':>4} | {'SK1/2':>5} | {'INT4(MB)':>8} | {'Roof(us)':>8} | "
        f"{'Eager Ours_F':>12} | {'Eager SGL+H':>11} | "
        f"{'Graph Ours_U':>12} | {'Graph Ours_F':>12} | {'Graph SGL+H':>11} | "
        f"{'Ours_F BW%':>10} | {'SGL+H BW%':>9} | {'Ours/SGL+H':>10}"
    )
    print(hdr)
    print("-" * len(hdr))

    for T in token_list:
        hidden, tw, tids = make_activations(T, H, E, top_k, seed=100 + T)
        active_experts = tids.unique().numel()
        h_bm1, _ = humming_moe.get_block_m(T, top_k)
        sk1 = _select_split_k(T, top_k, 2 * I, H, 128, 64, num_sms)
        sk2 = _select_split_k(T, top_k, H, I, 128, 64, num_sms)

        fn_ours_u = lambda: fused_moe(
            hidden, *weights["unfused"], tw, tids, group_size=group_size, fuse_swiglu=False, block_size_m=bm
        )
        fn_ours_f = lambda: fused_moe(
            hidden, *weights["fused"], tw, tids, group_size=group_size, fuse_swiglu=True, block_size_m=bm
        )
        fn_hum = lambda: humming_moe.forward(hidden, tw, tids)

        fn_ours_u()
        fn_ours_f()
        fn_hum()
        torch.cuda.synchronize()

        eager_of = triton.testing.do_bench(fn_ours_f, warmup=25, rep=200) * 1e3
        eager_h = triton.testing.do_bench(fn_hum, warmup=25, rep=200) * 1e3
        graph_ou = bench_cuda_graph(fn_ours_u, warmup=25, rep=200) * 1e3
        graph_of = bench_cuda_graph(fn_ours_f, warmup=25, rep=200) * 1e3
        graph_h = bench_cuda_graph(fn_hum, warmup=25, rep=200) * 1e3

        w_bytes = moe_int4_weight_bytes(active_experts, H, I, group_size=group_size)
        w_mb = w_bytes / (1024 * 1024)
        roof_us = w_bytes / (peak_bw_gbs * 1e9) * 1e6
        ours_bw_pct = (w_bytes / (graph_of * 1e-6) / 1e9) / peak_bw_gbs * 100.0
        hum_bw_pct = (w_bytes / (graph_h * 1e-6) / 1e9) / peak_bw_gbs * 100.0
        ratio = graph_of / graph_h

        print(
            f"{T:>4} | {active_experts:>4} | {f'{sk1}/{sk2}':>5} | {w_mb:>8.2f} | {roof_us:>8.2f} | "
            f"{eager_of:>10.2f}us | {eager_h:>9.2f}us | "
            f"{graph_ou:>10.2f}us | {graph_of:>10.2f}us | {graph_h:>9.2f}us | "
            f"{ours_bw_pct:>9.1f}% | {hum_bw_pct:>8.1f}% | {ratio:>9.2f}x"
        )
        csv_rows.append(
            {
                "stage": "e2e",
                "T": T,
                "active_experts": active_experts,
                "humming_bm": h_bm1,
                "int4_mb": round(w_mb, 3),
                "roof_us": round(roof_us, 3),
                "ours_unfused_graph_us": round(graph_ou, 3),
                "ours_fused_graph_us": round(graph_of, 3),
                "humming_graph_us": round(graph_h, 3),
                "ours_fused_bw_pct": round(ours_bw_pct, 2),
                "humming_bw_pct": round(hum_bw_pct, 2),
                "ours_vs_humming_ratio": round(ratio, 3),
                "ours_fused_eager_us": round(eager_of, 3),
                "humming_eager_us": round(eager_h, 3),
            }
        )


def save_csv(path: str, rows: list[dict]):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fieldnames = [
        "stage",
        "T",
        "active_experts",
        "humming_bm",
        "int4_mb",
        "roof_us",
        "ours_unfused_graph_us",
        "ours_fused_graph_us",
        "humming_graph_us",
        "ours_fused_bw_pct",
        "humming_bw_pct",
        "ours_vs_humming_ratio",
        "ours_fused_eager_us",
        "humming_eager_us",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[Saved] 对比数据已写入: {path}")


def main():
    parser = argparse.ArgumentParser(description="Ours Triton W4A16 vs Humming W4A16 MoE 对比测试")
    parser.add_argument("--H", type=int, default=2048)
    parser.add_argument("--I", type=int, default=512)
    parser.add_argument("--E", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--block-m", type=int, default=16)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--acc-tokens", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--peak-bw", type=float, default=None, help="手动覆盖 GPU HBM 峰值带宽 (GB/s)")
    parser.add_argument("--skip-acc", action="store_true")
    parser.add_argument("--skip-single", action="store_true")
    parser.add_argument("--save-csv", type=str, default=None, help="保存对比结果到 CSV 文件")
    args = parser.parse_args()

    gpu_name, peak_bw_gbs = detect_gpu_peak_bw_gbs(args.peak_bw)
    print(f"[Env] GPU={gpu_name} | Peak HBM BW={peak_bw_gbs:.0f} GB/s | Torch={torch.__version__} | Triton={triton.__version__}")

    print("[Init] 正在生成 W4A16 权重并构建 Humming W4A16 MoE 层（首次运行会 JIT 编译 Humming kernel）...")
    weights = make_w4a16_weights(args.H, args.I, args.E, group_size=args.group_size, seed=42)
    humming_moe = HummingW4A16MoE(*weights["raw"], group_size=args.group_size, dtype=torch.bfloat16)

    if not args.skip_acc:
        run_accuracy_compare(
            weights, humming_moe, args.H, args.E, args.top_k, args.group_size, args.block_m, args.acc_tokens
        )

    csv_rows: list[dict] = []
    if not args.skip_single:
        run_single_gemm_compare(
            weights,
            humming_moe,
            args.H,
            args.I,
            args.E,
            args.top_k,
            args.group_size,
            args.block_m,
            args.tokens,
            gpu_name,
            peak_bw_gbs,
            csv_rows,
        )

    run_e2e_compare(
        weights,
        humming_moe,
        args.H,
        args.I,
        args.E,
        args.top_k,
        args.group_size,
        args.block_m,
        args.tokens,
        gpu_name,
        peak_bw_gbs,
        csv_rows,
    )

    if args.save_csv:
        save_csv(args.save_csv, csv_rows)


if __name__ == "__main__":
    main()
