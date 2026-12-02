"""Verification and benchmark suite for the Hopper SM90a Single-Kernel W4A16 MegaMoE backend.

Modes:
- ``--cpu-only`` (auto-enabled without CUDA): verifies 100% W4A16 weight sharing with
  ``cute_backend``, bit-exact WGMMA m64n8k16 repack + PTX bf16x2 unpack + Block-8 SwiGLU,
  Phase-1 2-expert-per-thread in-kernel align math, and Universal SM-law Stream-K coverage.
- GPU mode (H100 SM90a): accuracy vs FP32 reference across T=1..64, multi-replay CUDA Graph
  parity/self-cleaning contamination test, and E2E CUDA Graph benchmark comparing
  MonoMoE W4A16 (1 kernel) vs CuTe SM90 vs SGLang + Humming.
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

from moe_opt import prepare_w4a16_weights
from moe_opt.monomoe_backend import (
    has_monomoe,
    interleave_w13_block8,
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


def _emulate_phase1_align(topk_ids: torch.Tensor, num_experts: int, bm: int = 8):
    """Exact CPU mirror of megamoe_kernel.cuh Phase 1 (2-expert/thread 8-warp scan)."""
    flat = topk_ids.reshape(-1).tolist()
    num_tasks = len(flat)
    counts = [0] * num_experts
    for e in flat:
        if 0 <= e < num_experts:
            counts[e] += 1

    seg_start = [0] * num_experts
    block_expert_ids: list[int] = []
    cur_blk = 0
    for e in range(num_experts):
        n_blk = (counts[e] + bm - 1) // bm
        seg_start[e] = cur_blk * bm
        for _ in range(n_blk):
            block_expert_ids.append(e)
        cur_blk += n_blk

    active_m_blocks = cur_blk
    sorted_task_ids = [num_tasks] * (active_m_blocks * bm)
    cursor = [0] * num_experts
    for i, e in enumerate(flat):
        if 0 <= e < num_experts:
            sorted_task_ids[seg_start[e] + cursor[e]] = i
            cursor[e] += 1
    return sorted_task_ids, block_expert_ids, active_m_blocks


def _emulate_stage_schedule_coverage(
    active_m_blocks: int, n_dim: int, k_dim: int, gdimx: int, num_sms: int, bn: int = 128, bk: int = 128
) -> None:
    """Verify every (tile_id, k_tile) pair is executed exactly once across all CTAs."""
    num_n_tiles = n_dim // bn
    total_k_tiles = k_dim // bk
    num_tiles = active_m_blocks * num_n_tiles
    dp_tiles = (num_tiles // gdimx) * gdimx
    sk_tiles = num_tiles - dp_tiles
    sk_grid = gdimx
    if num_tiles <= gdimx:
        if num_tiles * 5 >= num_sms * 4:
            dp_tiles, sk_tiles = num_tiles, 0
        else:
            dp_tiles, sk_tiles, sk_grid = 0, num_tiles, num_sms
    elif sk_tiles * 5 >= gdimx * 4:
        dp_tiles, sk_tiles = num_tiles, 0

    sk_total_iters = sk_tiles * total_k_tiles
    base_iters = sk_total_iters // sk_grid
    rem_iters = sk_total_iters % sk_grid
    sk_cutoff = rem_iters * (base_iters + 1)
    sk_base_safe = max(base_iters, 1)

    covered: set[tuple[int, int]] = set()
    sk_tile_slots: dict[int, set[int]] = {}
    for bidx in range(gdimx):
        sk_begin = (
            bidx * base_iters + min(bidx, rem_iters) if bidx < sk_grid else 0
        )
        sk_end = (
            sk_begin + base_iters + (1 if bidx < rem_iters else 0) if bidx < sk_grid else 0
        )
        dp_id = bidx
        cur = sk_begin
        while dp_id < dp_tiles or cur < sk_end:
            if dp_id < dp_tiles:
                tile_id, k_start, k_end, tile_end = dp_id, 0, total_k_tiles, 0
                dp_id += gdimx
            else:
                sk_local = cur // total_k_tiles
                tile_id = dp_tiles + sk_local
                k_start = cur % total_k_tiles
                tile_end = (sk_local + 1) * total_k_tiles
                seg_end = min(tile_end, sk_end)
                k_end = k_start + (seg_end - cur)
                cur = seg_end
                if k_end - k_start < total_k_tiles:
                    last_it = tile_end - 1
                    slot = (
                        last_it // (base_iters + 1)
                        if last_it < sk_cutoff
                        else rem_iters + (last_it - sk_cutoff) // sk_base_safe
                    )
                    assert 0 <= slot < sk_grid
                    sk_tile_slots.setdefault(slot, set()).add(tile_id)
            for k in range(k_start, k_end):
                key = (tile_id, k)
                assert key not in covered, f"Duplicate work item {key}"
                covered.add(key)

    assert len(covered) == num_tiles * total_k_tiles, (
        f"Coverage mismatch: got {len(covered)}, expected {num_tiles * total_k_tiles}"
    )
    for slot, tiles in sk_tile_slots.items():
        assert len(tiles) == 1, f"Stream-K slot collision at slot={slot}: tiles={tiles}"


def verify_cpu_contract() -> None:
    print("=" * 84)
    print("1. CPU Contract, Weight Sharing, PTX Math, Align & Stream-K Schedule Verification")
    print("=" * 84)
    torch.manual_seed(42)

    num_experts, hidden_size, inter_size, group_size = 4, 256, 128, 128
    w13_bf16 = torch.randn((num_experts, 2 * inter_size, hidden_size), dtype=torch.bfloat16) * (
        hidden_size**-0.5
    )
    w2_bf16 = torch.randn((num_experts, hidden_size, inter_size), dtype=torch.bfloat16) * (
        inter_size**-0.5
    )
    w13_p, w13_s = quantize_pack_int4(w13_bf16, group_size=group_size)
    w2_p, w2_s = quantize_pack_int4(w2_bf16, group_size=group_size)

    # 1a. Verify 100% bit-exact weight sharing with cute_backend.
    w_mono = prepare_w4a16_weights(
        w13_p, w13_s, w2_p, w2_s, backend="monomoe", fuse_swiglu=True, group_size=group_size
    )
    w_cute = prepare_w4a16_weights(
        w13_p, w13_s, w2_p, w2_s, backend="cute", fuse_swiglu=True, group_size=group_size
    )
    for idx, (tm, tc) in enumerate(zip(w_mono, w_cute)):
        assert tm.shape == tc.shape and tm.dtype == tc.dtype
        assert torch.equal(tm, tc), f"Weight tensor {idx} diverged between monomoe and cute!"
    print("  [PASS] 100% Bit-Exact Weight Sharing (monomoe == cute WGMMA tensors)")

    # Verify fuse_swiglu=False is explicitly rejected.
    try:
        prepare_w4a16_weights(
            w13_p, w13_s, w2_p, w2_s, backend="monomoe", fuse_swiglu=False, group_size=group_size
        )
        raise AssertionError("Expected ValueError for fuse_swiglu=False")
    except ValueError:
        pass

    # 1b. Bit-exact WGMMA repack + 11-inst PTX unpack + Block-8 SwiGLU.
    w_wgmma = repack_w4a16_wgmma(interleave_w13_block8(w13_p), group_size=group_size)
    s_wgmma = repack_scales_wgmma(interleave_w13_block8(w13_s))
    n_dim = 2 * inter_size
    recon = torch.empty((n_dim, hidden_size), dtype=torch.float32)
    for m_blk in range(n_dim // 64):
        for k_blk in range(hidden_size // 16):
            g_idx = (k_blk * 16) // group_size
            q_all = w_wgmma[0, m_blk, k_blk]
            for tid in range(128):
                warp, lane = tid // 32, tid % 32
                g_lane, t_lane = lane // 4, lane % 4
                r0, r1 = warp * 16 + g_lane, warp * 16 + g_lane + 8
                s0 = s_wgmma[0, m_blk, g_idx, r0].float()
                s1 = s_wgmma[0, m_blk, g_idx, r1].float()
                a0_lo, a0_hi = _emulate_ptx_bf16x2_unpack(q_all[tid], 0)
                a2_lo, a2_hi = _emulate_ptx_bf16x2_unpack(q_all[tid], 4)
                a1_lo, a1_hi = _emulate_ptx_bf16x2_unpack(q_all[tid], 8)
                a3_lo, a3_hi = _emulate_ptx_bf16x2_unpack(q_all[tid], 12)
                m0, m1 = m_blk * 64 + r0, m_blk * 64 + r1
                k0 = k_blk * 16 + 2 * t_lane
                recon[m0, k0 + 0] = a0_lo.float() * s0
                recon[m0, k0 + 1] = a0_hi.float() * s0
                recon[m0, k0 + 8] = a2_lo.float() * s0
                recon[m0, k0 + 9] = a2_hi.float() * s0
                recon[m1, k0 + 0] = a1_lo.float() * s1
                recon[m1, k0 + 1] = a1_hi.float() * s1
                recon[m1, k0 + 8] = a3_lo.float() * s1
                recon[m1, k0 + 9] = a3_hi.float() * s1

    u8 = interleave_w13_block8(w13_p)[0].view(torch.uint8)
    w_q = torch.stack(((u8 & 0xF).float() - 8.0, ((u8 >> 4) & 0xF).float() - 8.0), dim=-1)
    ref_w = (
        w_q.reshape(n_dim, hidden_size // group_size, group_size)
        * interleave_w13_block8(w13_s)[0].float().unsqueeze(-1)
    ).reshape(n_dim, hidden_size)
    max_diff = (recon - ref_w).abs().max().item()
    assert max_diff == 0.0, f"Repack/unpack mismatch: {max_diff}"
    print(f"  [PASS] WGMMA Repack + PTX bf16x2 Unpack + FP32 Scale     | max_abs={max_diff:.3e}")

    # 1c. Phase-1 align math check across E=256 and E=512 (boundary of 2-expert/thread scan).
    for e_cnt in (256, 512):
        for t in (1, 8, 64):
            tids = torch.randint(0, e_cnt, (t, 8), dtype=torch.int32)
            sids, beids, act_m = _emulate_phase1_align(tids, e_cnt, bm=8)
            assert len(beids) == act_m and len(sids) == act_m * 8
            seen = []
            for m, eid in enumerate(beids):
                for r in range(8):
                    tid = sids[m * 8 + r]
                    if tid < t * 8:
                        assert int(tids.reshape(-1)[tid]) == eid
                        seen.append(tid)
            assert sorted(seen) == list(range(t * 8))
    print("  [PASS] Phase-1 In-Kernel Align & Sentinel Padding        | E={256,512}, T={1,8,64}")

    # 1d. Universal SM-law DP + Stream-K schedule exact coverage & slot-collision freedom.
    for act_m in (8, 16, 31, 52, 103, 170, 256):
        _emulate_stage_schedule_coverage(act_m, 1024, 2048, gdimx=396, num_sms=132)
        _emulate_stage_schedule_coverage(act_m, 2048, 512, gdimx=396, num_sms=132)
    print("  [PASS] Universal SM-Law DP + Stream-K Exact Coverage     | 396 CTAs (132 SMs x 3)")
    print("\nAll CPU contract, weight-sharing, and schedule tests passed.\n")


def _make_routed_activations(
    num_tokens: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    *,
    zipf_alpha: float = 0.0,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate BF16 activations with uniform (alpha=0) or Zipfian skewed routing."""
    from test.utils import make_activations

    if zipf_alpha <= 0.0:
        return make_activations(num_tokens, hidden_size, num_experts, top_k, seed=seed)

    gen = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.1
    ranks = torch.arange(1, num_experts + 1, dtype=torch.float32, device="cuda")
    probs = ranks.pow(-zipf_alpha)
    probs = probs / probs.sum()
    u = torch.rand((num_tokens, num_experts), device="cuda", generator=gen).clamp(min=1e-7)
    gumbel = -torch.log(-torch.log(u))
    scores = torch.log(probs.unsqueeze(0) + 1e-12) + gumbel
    top_vals, top_ids = torch.topk(scores, k=top_k, dim=-1)
    top_ids = top_ids.to(torch.int32).contiguous()
    top_weights = torch.softmax(top_vals, dim=-1).to(torch.float32).contiguous()
    return hidden, top_weights, top_ids


def run_gpu_tests_and_bench(args: argparse.Namespace) -> None:
    from moe_opt.cute_backend import fused_moe as cute_fused_moe
    from moe_opt.monomoe_backend import fused_moe as mono_fused_moe
    from moe_opt.monomoe_backend import get_launch_config
    from moe_opt.reference import fused_moe_ref
    from test.utils import (
        bench_cuda_graph,
        check_accuracy,
        detect_gpu_peak_bw_gbs,
        make_raw_w4a16_weights,
        moe_int4_weight_bytes,
    )

    if not has_monomoe():
        print("Hopper SM90a + nvcc required for monomoe_backend GPU tests; skipping.")
        return

    hidden_size, inter_size, num_experts, top_k, group_size = (
        args.H,
        args.I,
        args.E,
        args.top_k,
        args.group_size,
    )

    grid_x, num_sms, active_blocks = get_launch_config()
    print("=" * 100)
    print(
        f"2. Hopper SM90a MonoMoE W4A16 Single-Kernel Launch Config: "
        f"grid_x={grid_x} ({num_sms} SMs x {active_blocks} co-resident CTAs/SM)"
    )
    print(
        f"   Workload: H={hidden_size}, I={inter_size}, E={num_experts}, "
        f"top_k={top_k}, group_size={group_size}"
    )
    print("=" * 100)

    raw_weights = make_raw_w4a16_weights(
        hidden_size, inter_size, num_experts, group_size=group_size, seed=42
    )
    # Single shared weight set used directly by BOTH monomoe_backend and cute_backend!
    shared_w = prepare_w4a16_weights(
        *raw_weights, backend="monomoe", fuse_swiglu=True, group_size=group_size
    )

    # 2a. Accuracy across all decode batch sizes T = 1..64.
    routing_desc = f"Zipf alpha={args.zipf_alpha:g}" if args.zipf_alpha > 0.0 else "Uniform"
    print(f"\n2A. Accuracy vs FP32 Reference ({routing_desc}, T = 1, 2, 4, 8, 16, 32, 64):")
    for num_tokens in (1, 2, 4, 8, 16, 32, 64):
        hidden, tw, tids = _make_routed_activations(
            num_tokens,
            hidden_size,
            num_experts,
            top_k,
            zipf_alpha=args.zipf_alpha,
            seed=42 + num_tokens,
        )
        ref = fused_moe_ref(hidden, *raw_weights, tw, tids, group_size=group_size)
        out_m = mono_fused_moe(
            hidden, *shared_w, tw, tids, group_size=group_size, fuse_swiglu=True
        )
        out_c = cute_fused_moe(
            hidden, *shared_w, tw, tids, group_size=group_size, fuse_swiglu=True
        )
        print(f"  T = {num_tokens:>2}:")
        cos_m = check_accuracy(out_m, ref, "monomoe w4a16 (1 kernel)", atol=2e-3, rtol=2e-2)
        cos_c = check_accuracy(out_c, ref, "cute sm90 (baseline)", atol=2e-3, rtol=2e-2)
        assert cos_m > 0.99998 and cos_c > 0.99998, (
            f"Accuracy below threshold at T={num_tokens}: mono={cos_m}, cute={cos_c}"
        )

    # 2b. CUDA Graph multi-replay contamination & parity-flip verification.
    print("\n2B. CUDA Graph Multi-Replay Contamination Check (5 replays x different inputs):")
    for num_tokens in (1, 16, 64):
        h_buf, tw_buf, tids_buf = _make_routed_activations(
            num_tokens,
            hidden_size,
            num_experts,
            top_k,
            zipf_alpha=args.zipf_alpha,
            seed=900 + num_tokens,
        )
        # Warmup before capture.
        _ = mono_fused_moe(h_buf, *shared_w, tw_buf, tids_buf, group_size=group_size)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf = mono_fused_moe(h_buf, *shared_w, tw_buf, tids_buf, group_size=group_size)
        torch.cuda.synchronize()

        for rep in range(5):
            h_new, tw_new, tids_new = _make_routed_activations(
                num_tokens,
                hidden_size,
                num_experts,
                top_k,
                zipf_alpha=args.zipf_alpha,
                seed=1000 + num_tokens * 10 + rep,
            )
            h_buf.copy_(h_new)
            tw_buf.copy_(tw_new)
            tids_buf.copy_(tids_new)
            g.replay()
            torch.cuda.synchronize()
            ref_rep = fused_moe_ref(h_new, *raw_weights, tw_new, tids_new, group_size=group_size)
            cos_rep = F.cosine_similarity(
                out_buf.float().reshape(-1), ref_rep.float().reshape(-1), dim=0
            ).item()
            assert cos_rep > 0.99998, (
                f"CUDA Graph replay {rep} contaminated at T={num_tokens}: cos={cos_rep:.7f}"
            )
        print(f"  [PASS] T={num_tokens:>2} | 5 consecutive CUDA Graph replays bit-clean (cos > 0.99998)")

    # Optional SGLang + Humming baseline.
    humming = None
    try:
        from test.baselines import HummingW4A16MoE

        humming = HummingW4A16MoE(*raw_weights, group_size=group_size)
    except Exception:
        humming = None

    gpu_name, peak_bw = detect_gpu_peak_bw_gbs(None)
    rows: list[dict] = []

    print("\n" + "=" * 128)
    print(
        f"3. End-to-End CUDA Graph Benchmark ({routing_desc}) | MonoMoE W4A16 (1 kernel) vs CuTe SM90"
        f"{' vs SGLang+Humming' if humming is not None else ''} ({gpu_name}, {peak_bw:.0f} GB/s)"
    )
    print("=" * 128)
    if humming is not None:
        print(
            f"{'T':>4} | {'ActE':>4} | {'MaxT/E':>6} | {'Roof(us)':>8} | {'Mono(1-K)':>10} | {'CuTe SM90':>10} | "
            f"{'SGL+Hum':>10} | {'Mono BW%':>8} | {'Mono/CuTe':>9} | {'Mono/SGL':>8}"
        )
        print("-" * 109)
    else:
        print(
            f"{'T':>4} | {'ActE':>4} | {'MaxT/E':>6} | {'Roof(us)':>8} | {'Mono(1-K)':>10} | {'CuTe SM90':>10} | "
            f"{'Mono BW%':>8} | {'CuTe BW%':>8} | {'Mono/CuTe':>9}"
        )
        print("-" * 95)

    for num_tokens in args.tokens:
        hidden, tw, tids = _make_routed_activations(
            num_tokens,
            hidden_size,
            num_experts,
            top_k,
            zipf_alpha=args.zipf_alpha,
            seed=100 + num_tokens,
        )
        counts = torch.bincount(tids.reshape(-1), minlength=num_experts)
        act_e = int((counts > 0).sum().item())
        max_tok_e = int(counts.max().item())
        w_bytes = moe_int4_weight_bytes(act_e, hidden_size, inter_size, group_size=group_size)
        roof_us = w_bytes / (peak_bw * 1e9) * 1e6

        fn_m = lambda: mono_fused_moe(
            hidden, *shared_w, tw, tids, group_size=group_size, fuse_swiglu=True
        )
        fn_c = lambda: cute_fused_moe(
            hidden, *shared_w, tw, tids, group_size=group_size, fuse_swiglu=True
        )
        fn_m()
        fn_c()
        if humming is not None:
            fn_h = lambda: humming.forward(hidden, tw, tids)
            fn_h()
        torch.cuda.synchronize()

        tm = bench_cuda_graph(fn_m) * 1e3
        tc = bench_cuda_graph(fn_c) * 1e3
        bw_m = (w_bytes / (tm * 1e-6) / 1e9) / peak_bw * 100.0
        bw_c = (w_bytes / (tc * 1e-6) / 1e9) / peak_bw * 100.0

        row = dict(
            routing=routing_desc,
            T=num_tokens,
            act_e=act_e,
            max_tok_per_e=max_tok_e,
            roof_us=round(roof_us, 3),
            monomoe_us=round(tm, 3),
            cute_us=round(tc, 3),
            monomoe_bw_pct=round(bw_m, 2),
            cute_bw_pct=round(bw_c, 2),
            mono_vs_cute=round(tm / tc, 3),
        )
        if humming is not None:
            th = bench_cuda_graph(fn_h) * 1e3
            row["humming_us"] = round(th, 3)
            row["mono_vs_humming"] = round(tm / th, 3)
            print(
                f"{num_tokens:>4} | {act_e:>4} | {max_tok_e:>6} | {roof_us:>8.2f} | {tm:>8.2f}us | {tc:>8.2f}us | "
                f"{th:>8.2f}us | {bw_m:>7.1f}% | {tm/tc:>8.2f}x | {tm/th:>7.2f}x"
            )
        else:
            print(
                f"{num_tokens:>4} | {act_e:>4} | {max_tok_e:>6} | {roof_us:>8.2f} | {tm:>8.2f}us | {tc:>8.2f}us | "
                f"{bw_m:>7.1f}% | {bw_c:>7.1f}% | {tm/tc:>8.2f}x"
            )
        rows.append(row)

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved benchmark CSV to: {args.csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hopper SM90a Single-Kernel W4A16 MegaMoE verification and benchmark"
    )
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--H", type=int, default=2048)
    parser.add_argument("--I", type=int, default=512)
    parser.add_argument("--E", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument(
        "--zipf-alpha",
        type=float,
        default=0.0,
        help="Zipf routing skew exponent (0.0=uniform, 1.0=moderate hot experts, 1.5=heavy skew)",
    )
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    verify_cpu_contract()
    if args.cpu_only or not torch.cuda.is_available():
        if not args.cpu_only:
            print("No CUDA GPU detected; skipping GPU benchmark.")
        return
    run_gpu_tests_and_bench(args)


if __name__ == "__main__":
    main()
