"""Verification and benchmark suite for the Hopper SM90 CuTe DSL W4A16 MoE backend.

Modes:
- ``--cpu-only`` (auto-enabled without CUDA): bit-exact CPU emulation of WGMMA m64n8k16
  weight/scale repacking, 11-instruction PTX bf16x2 unpacking, and Block-8 register SwiGLU.
- GPU mode (H100 SM90): accuracy against FP32 reference plus single-GEMM and end-to-end
  CUDA Graph comparison against SGLang + Humming.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from moe_opt.cute_backend.repack import (
    interleave_w13_block8,
    prepare_w4a16_weights,
    repack_scales_wgmma,
    repack_w4a16_wgmma,
)
from test.utils import quantize_pack_int4


def _emulate_ptx_bf16x2_unpack(q_u32: torch.Tensor, shift: int) -> tuple[torch.Tensor, torch.Tensor]:
    q_i64 = q_u32.to(torch.int64) & 0xFFFFFFFF
    t_i64 = ((q_i64 >> shift) & 0x000F000F) | 0x43004300
    lo_u16 = (t_i64 & 0xFFFF).to(torch.int16).view(torch.bfloat16)
    hi_u16 = ((t_i64 >> 16) & 0xFFFF).to(torch.int16).view(torch.bfloat16)
    zp = torch.tensor(136.0, dtype=torch.bfloat16)
    return (lo_u16 - zp).to(torch.bfloat16), (hi_u16 - zp).to(torch.bfloat16)


def verify_cpu_bit_exact() -> None:
    print("=" * 84)
    print("1. CPU Bit-Exact Layout & PTX Verification (WGMMA m64n8k16 + Block-8 SwiGLU)")
    print("=" * 84)
    torch.manual_seed(42)

    num_experts, hidden_size, intermediate_size, group_size = 2, 256, 128, 128
    n_dim = 2 * intermediate_size
    w13_bf16 = torch.randn((num_experts, n_dim, hidden_size), dtype=torch.bfloat16) * (hidden_size ** -0.5)
    w13_packed, w13_scales = quantize_pack_int4(w13_bf16, group_size=group_size)

    w_wgmma = repack_w4a16_wgmma(w13_packed, group_size=group_size)
    s_wgmma = repack_scales_wgmma(w13_scales)
    assert w_wgmma.shape == (num_experts, n_dim // 64, hidden_size // 16, 128)
    assert s_wgmma.shape == (num_experts, n_dim // 64, hidden_size // group_size, 64)

    recon = torch.empty((num_experts, n_dim, hidden_size), dtype=torch.float32)
    for e in range(num_experts):
        for m_blk in range(n_dim // 64):
            for k_blk in range(hidden_size // 16):
                g_idx = (k_blk * 16) // group_size
                q_all = w_wgmma[e, m_blk, k_blk]
                for tid in range(128):
                    warp = tid // 32
                    lane = tid % 32
                    g_lane = lane // 4
                    t_lane = lane % 4
                    r0 = warp * 16 + g_lane
                    r1 = r0 + 8
                    s_g = s_wgmma[e, m_blk, g_idx, r0].float()
                    s_g8 = s_wgmma[e, m_blk, g_idx, r1].float()
                    q_t = q_all[tid]

                    a0_lo, a0_hi = _emulate_ptx_bf16x2_unpack(q_t, 0)
                    a2_lo, a2_hi = _emulate_ptx_bf16x2_unpack(q_t, 4)
                    a1_lo, a1_hi = _emulate_ptx_bf16x2_unpack(q_t, 8)
                    a3_lo, a3_hi = _emulate_ptx_bf16x2_unpack(q_t, 12)

                    m0 = m_blk * 64 + r0
                    m1 = m_blk * 64 + r1
                    k0 = k_blk * 16 + 2 * t_lane
                    recon[e, m0, k0 + 0] = a0_lo.float() * s_g
                    recon[e, m0, k0 + 1] = a0_hi.float() * s_g
                    recon[e, m0, k0 + 8] = a2_lo.float() * s_g
                    recon[e, m0, k0 + 9] = a2_hi.float() * s_g
                    recon[e, m1, k0 + 0] = a1_lo.float() * s_g8
                    recon[e, m1, k0 + 1] = a1_hi.float() * s_g8
                    recon[e, m1, k0 + 8] = a3_lo.float() * s_g8
                    recon[e, m1, k0 + 9] = a3_hi.float() * s_g8

    u8 = w13_packed.view(torch.uint8)
    lo = (u8 & 0xF).float() - 8.0
    hi = ((u8 >> 4) & 0xF).float() - 8.0
    w_q = torch.stack((lo, hi), dim=-1).reshape(num_experts, n_dim, hidden_size // group_size, group_size)
    ref_w = (w_q * w13_scales.float().unsqueeze(-1)).reshape(num_experts, n_dim, hidden_size)

    diff_w = (recon - ref_w).abs()
    cos_w = F.cosine_similarity(recon.double().reshape(-1), ref_w.double().reshape(-1), dim=0).item()
    print(f"  [PASS] WGMMA Repack + PTX bf16x2 Unpack + FP32 Acc-Scale | max_abs={diff_w.max().item():.3e} | cos={cos_w:.7f}")
    assert diff_w.max().item() == 0.0 and cos_w > 0.9999999

    w13_i8_p = interleave_w13_block8(w13_packed)
    w13_i8_s = interleave_w13_block8(w13_scales)
    act_in = torch.randn((8, hidden_size), dtype=torch.bfloat16) * 0.1
    out_sim = torch.empty((8, intermediate_size), dtype=torch.bfloat16)

    u8_i = w13_i8_p[0].view(torch.uint8)
    w_i_q = torch.stack(((u8_i & 0xF).float() - 8.0, ((u8_i >> 4) & 0xF).float() - 8.0), dim=-1)
    w_interleaved = (
        w_i_q.reshape(n_dim, hidden_size // group_size, group_size) * w13_i8_s[0].float().unsqueeze(-1)
    ).reshape(n_dim, hidden_size)
    d_t = w_interleaved @ act_in.float().T

    for m_blk in range(n_dim // 64):
        for tid in range(128):
            warp = tid // 32
            lane = tid % 32
            g_lane = lane // 4
            t_lane = lane % 4
            row0 = m_blk * 64 + warp * 16 + g_lane
            row1 = row0 + 8
            col = m_blk * 32 + warp * 8 + g_lane
            out_sim[2 * t_lane + 0, col] = (F.silu(d_t[row0, 2 * t_lane + 0]) * d_t[row1, 2 * t_lane + 0]).to(
                torch.bfloat16
            )
            out_sim[2 * t_lane + 1, col] = (F.silu(d_t[row0, 2 * t_lane + 1]) * d_t[row1, 2 * t_lane + 1]).to(
                torch.bfloat16
            )

    h_ref = act_in.float() @ ref_w[0].T
    g_ref, u_ref = h_ref.chunk(2, dim=-1)
    y_ref = (F.silu(g_ref) * u_ref).to(torch.bfloat16)

    max_err = (out_sim.float() - y_ref.float()).abs().max().item()
    print(f"  [PASS] Block-8 Register-Only SwiGLU Epilogue             | max_abs={max_err:.3e}")
    assert max_err == 0.0
    print("\nAll CPU bit-exact layout and PTX math tests passed.\n")


def run_gpu_tests_and_bench(args: argparse.Namespace) -> None:
    from moe_opt.cute_backend import fused_moe, invoke_cute_moe_gemm
    from moe_opt.ops.align import moe_align_block_size
    from moe_opt.reference import fused_moe_ref
    from test.baselines import HummingW4A16MoE
    from test.utils import (
        bench_cuda_graph,
        check_accuracy,
        detect_gpu_peak_bw_gbs,
        make_activations,
        make_raw_w4a16_weights,
        moe_int4_weight_bytes,
        single_gemm_int4_bytes,
    )

    hidden_size, intermediate_size, num_experts, top_k, group_size = (
        args.H,
        args.I,
        args.E,
        args.top_k,
        args.group_size,
    )
    two_i = 2 * intermediate_size
    raw_weights = make_raw_w4a16_weights(hidden_size, intermediate_size, num_experts, group_size=group_size, seed=42)
    cute_w_unfused = prepare_w4a16_weights(*raw_weights, fuse_swiglu=False, group_size=group_size)
    cute_w_fused = prepare_w4a16_weights(*raw_weights, fuse_swiglu=True, group_size=group_size)
    humming = HummingW4A16MoE(*raw_weights, group_size=group_size)

    print("=" * 96)
    print(
        f"2. H100 SM90 CuTe vs SGLang+Humming Accuracy "
        f"(H={hidden_size}, I={intermediate_size}, E={num_experts}, top_k={top_k}, g={group_size}, BM=8)"
    )
    print("=" * 96)
    for num_tokens in (1, 4, 16, 64):
        print(f"  T = {num_tokens}:")
        hidden, tw, tids = make_activations(num_tokens, hidden_size, num_experts, top_k, seed=42 + num_tokens)
        ref = fused_moe_ref(hidden, *raw_weights, tw, tids, group_size=group_size)
        out_u = fused_moe(
            hidden, *cute_w_unfused, tw, tids, group_size=group_size, fuse_swiglu=False, block_size_n=args.bn
        )
        out_f = fused_moe(
            hidden, *cute_w_fused, tw, tids, group_size=group_size, fuse_swiglu=True, block_size_n=args.bn
        )
        out_h = humming.forward(hidden, tw, tids)
        cos_u = check_accuracy(out_u, ref, "cute unfused", atol=2e-3, rtol=2e-2)
        cos_f = check_accuracy(out_f, ref, "cute fused", atol=2e-3, rtol=2e-2)
        check_accuracy(out_h, ref, "sglang+humming", atol=2e-3, rtol=2e-2)
        assert cos_u > 0.99998 and cos_f > 0.99998

    gpu_name, peak_bw = detect_gpu_peak_bw_gbs(None)
    rows: list[dict] = []

    print("\n" + "=" * 120)
    print(f"3A. GEMM1 (W13: N={two_i}, K={hidden_size}) | CuTe vs Humming ({gpu_name}, {peak_bw:.0f} GB/s, CUDA Graph)")
    print("=" * 120)
    print(f"{'T':>4} | {'ActE':>4} | {'Roof(us)':>8} | {'CuTe Fused':>11} | {'Humming':>10} | {'CuTe BW%':>8} | {'Hum BW%':>8} | {'CuTe/Hum':>8}")
    print("-" * 84)
    for num_tokens in args.tokens:
        hidden, tw, tids = make_activations(num_tokens, hidden_size, num_experts, top_k, seed=100 + num_tokens)
        act_e = tids.unique().numel()
        num_tasks = num_tokens * top_k
        tw_flat = tw.reshape(-1).contiguous()

        sids, beids, npad = moe_align_block_size(tids, 8, num_experts)
        out_c = torch.empty((num_tasks, intermediate_size), dtype=hidden.dtype, device=hidden.device)
        fn_c = lambda: invoke_cute_moe_gemm(
            hidden,
            cute_w_fused[0],
            cute_w_fused[1],
            out_c,
            tw_flat,
            sids,
            beids,
            npad,
            top_k_div=top_k,
            mul_routed_weight=False,
            fuse_swiglu=True,
            group_size=group_size,
            block_size_m=8,
            block_size_n=args.bn,
            block_size_k=128,
            out_top_k_div=1,
            fused_atomic_out=False,
        )

        h_bm1, _ = humming.get_block_m(num_tokens, top_k)
        h_sids, h_eids, h_ntok = humming.align_block_size(tids, h_bm1)
        out_h = torch.empty((num_tasks, two_i), dtype=hidden.dtype, device=hidden.device)
        fn_h = lambda: humming.forward_gemm1(
            hidden, h_sids, h_eids, h_ntok, top_k=top_k, valid_shape_m=num_tasks, outputs=out_h
        )

        fn_c()
        fn_h()
        torch.cuda.synchronize()
        tc = bench_cuda_graph(fn_c) * 1e3
        th = bench_cuda_graph(fn_h) * 1e3
        w_bytes = single_gemm_int4_bytes(act_e, two_i, hidden_size, group_size)
        roof_us = w_bytes / (peak_bw * 1e9) * 1e6
        bw_c = (w_bytes / (tc * 1e-6) / 1e9) / peak_bw * 100.0
        bw_h = (w_bytes / (th * 1e-6) / 1e9) / peak_bw * 100.0
        print(f"{num_tokens:>4} | {act_e:>4} | {roof_us:>8.2f} | {tc:>9.2f}us | {th:>8.2f}us | {bw_c:>7.1f}% | {bw_h:>7.1f}% | {tc/th:>7.2f}x")
        rows.append(
            dict(
                stage="gemm1",
                T=num_tokens,
                act_e=act_e,
                roof_us=round(roof_us, 3),
                cute_us=round(tc, 3),
                humming_us=round(th, 3),
                cute_bw_pct=round(bw_c, 2),
                humming_bw_pct=round(bw_h, 2),
                ratio=round(tc / th, 3),
            )
        )

    print("\n" + "=" * 120)
    print(f"3B. GEMM2 (W2: N={hidden_size}, K={intermediate_size}) | CuTe vs Humming ({gpu_name}, {peak_bw:.0f} GB/s, CUDA Graph)")
    print("=" * 120)
    print(f"{'T':>4} | {'ActE':>4} | {'Roof(us)':>8} | {'CuTe Fused':>11} | {'Humming':>10} | {'CuTe BW%':>8} | {'Hum BW%':>8} | {'CuTe/Hum':>8}")
    print("-" * 84)
    for num_tokens in args.tokens:
        hidden, tw, tids = make_activations(num_tokens, hidden_size, num_experts, top_k, seed=100 + num_tokens)
        act_e = tids.unique().numel()
        num_tasks = num_tokens * top_k
        tw_flat = tw.reshape(-1).contiguous()
        act = torch.randn((num_tasks, intermediate_size), dtype=hidden.dtype, device=hidden.device) * 0.1

        sids, beids, npad = moe_align_block_size(tids, 8, num_experts)
        out_c = torch.zeros((num_tokens, hidden_size), dtype=torch.float32, device=hidden.device)
        fn_c = lambda: invoke_cute_moe_gemm(
            act,
            cute_w_fused[2],
            cute_w_fused[3],
            out_c,
            tw_flat,
            sids,
            beids,
            npad,
            top_k_div=1,
            mul_routed_weight=True,
            fuse_swiglu=False,
            group_size=group_size,
            block_size_m=8,
            block_size_n=args.bn,
            block_size_k=128,
            out_top_k_div=top_k,
            fused_atomic_out=True,
        )

        _, h_bm2 = humming.get_block_m(num_tokens, top_k)
        h_sids, h_eids, h_ntok = humming.align_block_size(tids, h_bm2)
        out_h = torch.empty((num_tasks, hidden_size), dtype=hidden.dtype, device=hidden.device)
        fn_h = lambda: humming.forward_gemm2(
            act, h_sids, h_eids, h_ntok, valid_shape_m=num_tasks, outputs=out_h
        )

        fn_c()
        fn_h()
        torch.cuda.synchronize()
        tc = bench_cuda_graph(fn_c) * 1e3
        th = bench_cuda_graph(fn_h) * 1e3
        w_bytes = single_gemm_int4_bytes(act_e, hidden_size, intermediate_size, group_size)
        roof_us = w_bytes / (peak_bw * 1e9) * 1e6
        bw_c = (w_bytes / (tc * 1e-6) / 1e9) / peak_bw * 100.0
        bw_h = (w_bytes / (th * 1e-6) / 1e9) / peak_bw * 100.0
        print(f"{num_tokens:>4} | {act_e:>4} | {roof_us:>8.2f} | {tc:>9.2f}us | {th:>8.2f}us | {bw_c:>7.1f}% | {bw_h:>7.1f}% | {tc/th:>7.2f}x")
        rows.append(
            dict(
                stage="gemm2",
                T=num_tokens,
                act_e=act_e,
                roof_us=round(roof_us, 3),
                cute_us=round(tc, 3),
                humming_us=round(th, 3),
                cute_bw_pct=round(bw_c, 2),
                humming_bw_pct=round(bw_h, 2),
                ratio=round(tc / th, 3),
            )
        )

    print("\n" + "=" * 120)
    print(f"3C. End-to-End (CUDA Graph) | CuTe SM90 vs SGLang + Humming ({gpu_name}, {peak_bw:.0f} GB/s)")
    print("=" * 120)
    print(f"{'T':>4} | {'ActE':>4} | {'Roof(us)':>8} | {'CuTe SM90':>11} | {'SGLang+Hum':>11} | {'CuTe BW%':>8} | {'SGL BW%':>8} | {'CuTe/SGL':>8}")
    print("-" * 92)
    for num_tokens in args.tokens:
        hidden, tw, tids = make_activations(num_tokens, hidden_size, num_experts, top_k, seed=100 + num_tokens)
        act_e = tids.unique().numel()
        w_bytes = moe_int4_weight_bytes(act_e, hidden_size, intermediate_size, group_size=group_size)
        roof_us = w_bytes / (peak_bw * 1e9) * 1e6

        fn_c = lambda: fused_moe(
            hidden, *cute_w_fused, tw, tids, group_size=group_size, fuse_swiglu=True, block_size_n=args.bn
        )
        fn_h = lambda: humming.forward(hidden, tw, tids)
        fn_c()
        fn_h()
        torch.cuda.synchronize()

        tc = bench_cuda_graph(fn_c) * 1e3
        th = bench_cuda_graph(fn_h) * 1e3
        bw_c = (w_bytes / (tc * 1e-6) / 1e9) / peak_bw * 100.0
        bw_h = (w_bytes / (th * 1e-6) / 1e9) / peak_bw * 100.0
        print(f"{num_tokens:>4} | {act_e:>4} | {roof_us:>8.2f} | {tc:>9.2f}us | {th:>9.2f}us | {bw_c:>7.1f}% | {bw_h:>7.1f}% | {tc/th:>7.2f}x")
        rows.append(
            dict(
                stage="e2e",
                T=num_tokens,
                act_e=act_e,
                roof_us=round(roof_us, 3),
                cute_us=round(tc, 3),
                humming_us=round(th, 3),
                cute_bw_pct=round(bw_c, 2),
                humming_bw_pct=round(bw_h, 2),
                ratio=round(tc / th, 3),
            )
        )

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved benchmark CSV to: {args.csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hopper SM90 CuTe DSL W4A16 MoE verification and benchmark")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--H", type=int, default=2048)
    parser.add_argument("--I", type=int, default=512)
    parser.add_argument("--E", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--bn", type=int, default=None, help="Override BN (default: 128)")
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    verify_cpu_bit_exact()
    if args.cpu_only or not torch.cuda.is_available():
        if not args.cpu_only:
            print("No CUDA GPU detected; skipping GPU benchmark.")
        return
    run_gpu_tests_and_bench(args)


if __name__ == "__main__":
    main()
