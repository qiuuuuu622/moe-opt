"""Accuracy verification and decode benchmark for the Triton W4A16 MoE backend."""

from __future__ import annotations

import argparse
import os
import sys

import torch
import triton

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from moe_opt.reference import fused_moe_ref
from moe_opt.triton_backend import fused_moe, prepare_w4a16_weights
from test.utils import (
    bench_cuda_graph,
    check_accuracy,
    detect_gpu_peak_bw_gbs,
    make_activations,
    make_raw_w4a16_weights,
    moe_int4_weight_bytes,
)


def _prepare_triton_fixture(
    hidden_size: int, intermediate_size: int, num_experts: int, group_size: int, seed: int
) -> dict:
    raw = make_raw_w4a16_weights(hidden_size, intermediate_size, num_experts, group_size=group_size, seed=seed)
    unfused = prepare_w4a16_weights(*raw, fuse_swiglu=False)
    fused = prepare_w4a16_weights(*raw, fuse_swiglu=True)
    return {"raw": raw, "unfused": unfused, "fused": fused}


def run_decode_accuracy(
    hidden_size: int, intermediate_size: int, num_experts: int, top_k: int, group_size: int, bm: int
) -> dict:
    print("=" * 96)
    print(f"1. Triton W4A16 Accuracy (INT4 symmetric, g={group_size}, BLOCK_M={bm})")
    print("=" * 96)

    print(f"\n[Small Edge Case] H=256, I=128, E=8, top_k=2, g={group_size}")
    small_w = _prepare_triton_fixture(256, 128, 8, group_size=group_size, seed=7)
    for num_tokens in (1, 7):
        print(f"  T = {num_tokens}:")
        hidden, tw, tids = make_activations(num_tokens, 256, 8, 2, seed=7 + num_tokens)
        ref = fused_moe_ref(hidden, *small_w["raw"], tw, tids, group_size=group_size)
        out_f = fused_moe(
            hidden, *small_w["unfused"], tw, tids, group_size=group_size, fuse_swiglu=False, block_size_m=bm
        )
        out_t = fused_moe(
            hidden, *small_w["fused"], tw, tids, group_size=group_size, fuse_swiglu=True, block_size_m=bm
        )
        check_accuracy(out_f, ref, "fuse_swiglu=False")
        check_accuracy(out_t, ref, "fuse_swiglu=True")
        check_accuracy(out_t, out_f, "fused vs unfused")
    del small_w
    torch.cuda.empty_cache()

    print(f"\n[Qwen3.6-35B-A3B] H={hidden_size}, I={intermediate_size}, E={num_experts}, top_k={top_k}, g={group_size}")
    weights = _prepare_triton_fixture(hidden_size, intermediate_size, num_experts, group_size=group_size, seed=42)
    for num_tokens in (1, 4, 16, 64):
        print(f"  T = {num_tokens}:")
        hidden, tw, tids = make_activations(num_tokens, hidden_size, num_experts, top_k, seed=42 + num_tokens)
        ref = fused_moe_ref(hidden, *weights["raw"], tw, tids, group_size=group_size)
        out_f = fused_moe(
            hidden, *weights["unfused"], tw, tids, group_size=group_size, fuse_swiglu=False, block_size_m=bm
        )
        out_t = fused_moe(
            hidden, *weights["fused"], tw, tids, group_size=group_size, fuse_swiglu=True, block_size_m=bm
        )
        check_accuracy(out_f, ref, "fuse_swiglu=False")
        check_accuracy(out_t, ref, "fuse_swiglu=True")
        check_accuracy(out_t, out_f, "fused vs unfused")
    return weights


def run_decode_benchmark(
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    group_size: int,
    bm: int,
    token_list: list[int],
    peak_bw_gbs: float | None,
    weights: dict | None = None,
) -> None:
    gpu_name, peak_bw_gbs = detect_gpu_peak_bw_gbs(peak_bw_gbs)
    print("\n" + "=" * 144)
    print(
        f"2. Triton W4A16 Decode Benchmark (H={hidden_size}, I={intermediate_size}, E={num_experts}, "
        f"top_k={top_k}, g={group_size}, BLOCK_M={bm} | {gpu_name}, {peak_bw_gbs:.0f} GB/s)"
    )
    print("=" * 144)
    header = (
        f"{'T':>4} | {'ActE':>4} | {'Ref(us)':>9} | "
        f"{'Eager False':>11} | {'Eager True':>10} | {'Eager d':>9} | "
        f"{'Graph False':>11} | {'Graph True':>10} | {'Graph d':>9} | "
        f"{'INT4(MB)':>8} | {'Roof(us)':>8} | {'Eff BW(GB/s)':>12} | {'BW%':>5}"
    )
    print(header)
    print("-" * len(header))

    if weights is None:
        weights = _prepare_triton_fixture(hidden_size, intermediate_size, num_experts, group_size=group_size, seed=42)

    for num_tokens in token_list:
        hidden, tw, tids = make_activations(num_tokens, hidden_size, num_experts, top_k, seed=100 + num_tokens)
        active_experts = tids.unique().numel()

        fn_ref = lambda: fused_moe_ref(hidden, *weights["raw"], tw, tids, group_size=group_size)
        fn_false = lambda: fused_moe(
            hidden, *weights["unfused"], tw, tids, group_size=group_size, fuse_swiglu=False, block_size_m=bm
        )
        fn_true = lambda: fused_moe(
            hidden, *weights["fused"], tw, tids, group_size=group_size, fuse_swiglu=True, block_size_m=bm
        )

        fn_ref()
        fn_false()
        fn_true()
        torch.cuda.synchronize()

        ref_us = triton.testing.do_bench(fn_ref, warmup=10, rep=50) * 1e3
        eager_f = triton.testing.do_bench(fn_false, warmup=25, rep=200) * 1e3
        eager_t = triton.testing.do_bench(fn_true, warmup=25, rep=200) * 1e3
        graph_f = bench_cuda_graph(fn_false, warmup=25, rep=200) * 1e3
        graph_t = bench_cuda_graph(fn_true, warmup=25, rep=200) * 1e3

        w_bytes = moe_int4_weight_bytes(active_experts, hidden_size, intermediate_size, group_size=group_size)
        w_mb = w_bytes / (1024 * 1024)
        roof_us = w_bytes / (peak_bw_gbs * 1e9) * 1e6
        eff_bw = w_bytes / (graph_t * 1e-6) / 1e9
        bw_pct = eff_bw / peak_bw_gbs * 100.0

        print(
            f"{num_tokens:>4} | {active_experts:>4} | {ref_us:>9.1f} | "
            f"{eager_f:>9.2f}us | {eager_t:>8.2f}us | {eager_f - eager_t:>+7.2f}us | "
            f"{graph_f:>9.2f}us | {graph_t:>8.2f}us | {graph_f - graph_t:>+7.2f}us | "
            f"{w_mb:>8.2f} | {roof_us:>8.2f} | {eff_bw:>12.1f} | {bw_pct:>4.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Triton W4A16 MoE accuracy and decode benchmark")
    parser.add_argument("--H", type=int, default=2048)
    parser.add_argument("--I", type=int, default=512)
    parser.add_argument("--E", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--block-m", type=int, default=16)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--peak-bw", type=float, default=None)
    parser.add_argument("--skip-acc", action="store_true")
    args = parser.parse_args()

    weights = None
    if not args.skip_acc:
        weights = run_decode_accuracy(args.H, args.I, args.E, args.top_k, args.group_size, args.block_m)
    run_decode_benchmark(
        args.H, args.I, args.E, args.top_k, args.group_size, args.block_m, args.tokens, args.peak_bw, weights=weights
    )


if __name__ == "__main__":
    main()
