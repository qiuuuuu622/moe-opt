"""Qwen3.6-35B-A3B Decode 场景专用 W4A16 (compressed-tensors 对称 INT4) 精度对拍 & 性能压测脚本。

Qwen3.6-35B-A3B MoE 层配置：
    hidden_size (H)           = 2048
    moe_intermediate_size (I) = 512
    num_experts (E)           = 256
    num_experts_per_tok (K)   = 8
    quantization              = compressed-tensors, pack-quantized, INT4 symmetric, group_size=128
"""

import argparse
import torch
import torch.nn.functional as F
import triton

from moe_opt.fused_moe import fused_moe, fused_moe_ref, prepare_w4a16_weights


def quantize_pack_int4(w_bf16: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """按 compressed-tensors (pack_to_int32, symmetric INT4, offset=+8) 规范离线量化打包：
    输入:  w_bf16 [E, N, K] bf16
    输出:  weight_packed [E, N, K // 8] int32, weight_scale [E, N, K // group_size] bf16
    """
    E, N, K = w_bf16.shape
    assert K % group_size == 0 and K % 8 == 0, f"K={K} must be divisible by group_size={group_size} and 8"
    w = w_bf16.float().view(E, N, K // group_size, group_size)
    scales = (w.abs().amax(dim=-1) / 7.0).clamp(min=1e-6)                         # [E, N, K // g]
    q = (torch.round(w / scales.unsqueeze(-1)).clamp(-8, 7) + 8).to(torch.uint8)  # 偏移 +8 -> [0, 15]
    q = q.reshape(E, N, K // 2, 2)
    u8 = (q[..., 0] | (q[..., 1] << 4)).contiguous()                              # 低4位=偶数k, 高4位=奇数k
    weight_packed = u8.view(torch.int32)                                          # 小端序逐位等价 pack_to_int32
    return weight_packed, scales.to(w_bf16.dtype).contiguous()


def make_w4a16_weights(
    H: int, I: int, E: int, group_size: int = 128, dtype=torch.bfloat16, seed: int = 42
):
    """生成原始 compressed-tensors 权重 + 两种模式 (fuse_swiglu=False/True) 的预处理权重。"""
    torch.manual_seed(seed)
    device = "cuda"

    w13_bf16 = torch.randn((E, 2 * I, H), dtype=dtype, device=device) * (H ** -0.5)
    w13_packed, w13_scales = quantize_pack_int4(w13_bf16, group_size=group_size)
    del w13_bf16

    w2_bf16 = torch.randn((E, H, I), dtype=dtype, device=device) * (I ** -0.5)
    w2_packed, w2_scales = quantize_pack_int4(w2_bf16, group_size=group_size)
    del w2_bf16

    # 离线预处理（分别准备 fuse_swiglu=False 和 fuse_swiglu=True 所需的布局；w2 两者共用）
    w13_u8_unfused, w13_s_unfused, w2_u8, w2_s = prepare_w4a16_weights(
        w13_packed, w13_scales, w2_packed, w2_scales, fuse_swiglu=False
    )
    w13_u8_fused, w13_s_fused, _, _ = prepare_w4a16_weights(
        w13_packed, w13_scales, w2_packed, w2_scales, fuse_swiglu=True
    )

    return {
        "raw": (w13_packed, w13_scales, w2_packed, w2_scales),
        "unfused": (w13_u8_unfused, w13_s_unfused, w2_u8, w2_s),
        "fused": (w13_u8_fused, w13_s_fused, w2_u8, w2_s),
    }


def make_activations(T: int, H: int, E: int, top_k: int, dtype=torch.bfloat16, seed: int = 42):
    torch.manual_seed(seed)
    device = "cuda"
    hidden = torch.randn((T, H), dtype=dtype, device=device) * 0.1
    logits = torch.randn((T, E), dtype=torch.float32, device=device)
    topk_vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = F.softmax(topk_vals, dim=-1).to(torch.float32)
    topk_ids = topk_ids.to(torch.int32).contiguous()
    return hidden, topk_weights, topk_ids


def moe_int4_weight_bytes(active_experts: int, H: int, I: int, group_size: int = 128) -> float:
    """计算被激活的唯一专家的 W4A16 (对称 INT4 + BF16 scale) 显存读取字节数：
    - qweight: 3 * I * H * 0.5 B
    - scale:   (3 * I * H / group_size) * 2 B
    """
    params = active_experts * (2 * I * H + H * I)
    return params * 0.5 + (params / group_size) * 2.0


def check_accuracy(out: torch.Tensor, ref: torch.Tensor, label: str, atol: float = 2e-2, rtol: float = 2e-2):
    diff = (out.float() - ref.float()).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    rel_l2 = (diff.norm() / (ref.float().norm() + 1e-12)).item()
    cos_sim = F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0).item()
    ok = torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol)
    print(
        f"  [{'PASS' if ok else 'FAIL'}] {label:<18} | max_abs={max_abs:.3e} | mean_abs={mean_abs:.3e} "
        f"| rel_l2={rel_l2:.3e} | cos={cos_sim:.6f}"
    )
    if not ok:
        raise AssertionError(f"{label} accuracy check failed! max_abs={max_abs:.3e}, rel_l2={rel_l2:.3e}")


def run_decode_accuracy(H: int, I: int, E: int, top_k: int, group_size: int, bm: int):
    print("=" * 96)
    print(f"1. W4A16 (compressed-tensors INT4, g={group_size}) 精度对拍")
    print("=" * 96)

    # 1A. 小尺寸边界测试（覆盖 E < 16 的 BLOCK_E 补齐、单 token、奇数 T）
    print(f"\n[Small Edge Case] H=256, I=128, E=8, top_k=2, g={group_size}, BLOCK_M={bm}")
    small_w = make_w4a16_weights(256, 128, 8, group_size=group_size, seed=7)
    for T in [1, 7]:
        print(f"  T = {T}:")
        hidden, tw, tids = make_activations(T, 256, 8, 2, seed=7 + T)
        ref = fused_moe_ref(hidden, *small_w["raw"], tw, tids, group_size=group_size)
        out_f = fused_moe(hidden, *small_w["unfused"], tw, tids, group_size=group_size, fuse_swiglu=False, block_size_m=bm)
        out_t = fused_moe(hidden, *small_w["fused"], tw, tids, group_size=group_size, fuse_swiglu=True, block_size_m=bm)
        check_accuracy(out_f, ref, "fuse_swiglu=False")
        check_accuracy(out_t, ref, "fuse_swiglu=True")
        check_accuracy(out_t, out_f, "fused vs unfused")
    del small_w
    torch.cuda.empty_cache()

    # 1B. Qwen3.6-35B-A3B 真实 MoE 层尺寸 Decode 对拍
    print(f"\n[Qwen3.6-35B-A3B] H={H}, I={I}, E={E}, top_k={top_k}, g={group_size}, BLOCK_M={bm}")
    weights = make_w4a16_weights(H, I, E, group_size=group_size, seed=42)
    for T in [1, 4, 16, 64]:
        print(f"  T = {T}:")
        hidden, tw, tids = make_activations(T, H, E, top_k, seed=42 + T)
        ref = fused_moe_ref(hidden, *weights["raw"], tw, tids, group_size=group_size)
        out_f = fused_moe(hidden, *weights["unfused"], tw, tids, group_size=group_size, fuse_swiglu=False, block_size_m=bm)
        out_t = fused_moe(hidden, *weights["fused"], tw, tids, group_size=group_size, fuse_swiglu=True, block_size_m=bm)
        check_accuracy(out_f, ref, "fuse_swiglu=False")
        check_accuracy(out_t, ref, "fuse_swiglu=True")
        check_accuracy(out_t, out_f, "fused vs unfused")
    return weights


def bench_cuda_graph(fn, warmup: int = 25, rep: int = 200) -> float:
    """用 CUDA Graph 录制 fn 并测纯 GPU Replay 延迟（返回单位：ms）。"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _out = fn()
    torch.cuda.synchronize()

    return triton.testing.do_bench(lambda: g.replay(), warmup=warmup, rep=rep)


def detect_gpu_peak_bw_gbs(override: float | None = None) -> tuple[str, float]:
    """根据当前 CUDA 设备名自动匹配理论 HBM 峰值带宽 (GB/s)，支持 --peak-bw 覆盖。"""
    gpu_name = torch.cuda.get_device_name(0)
    if override is not None:
        return gpu_name, override
    upper = gpu_name.upper()
    if "H100" in upper and "NVL" in upper:
        return gpu_name, 3900.0
    if "H100" in upper and "PCIE" in upper:
        return gpu_name, 2000.0
    if "H100" in upper:  # H100 SXM5 80GB HBM3
        return gpu_name, 3350.0
    if "H200" in upper:
        return gpu_name, 4800.0
    if "H20" in upper:
        return gpu_name, 4000.0
    return gpu_name, 3350.0


def run_decode_benchmark(
    H: int,
    I: int,
    E: int,
    top_k: int,
    group_size: int,
    bm: int,
    token_list: list[int],
    peak_bw_gbs: float | None,
    weights: dict | None = None,
):
    gpu_name, peak_bw_gbs = detect_gpu_peak_bw_gbs(peak_bw_gbs)
    print("\n" + "=" * 144)
    print(
        f"2. Qwen3.6-35B-A3B Decode W4A16 性能对比 "
        f"(H={H}, I={I}, E={E}, top_k={top_k}, g={group_size}, BLOCK_M={bm} | {gpu_name}, 峰值={peak_bw_gbs:.0f} GB/s)"
    )
    print("=" * 144)
    header = (
        f"{'T':>4} | {'ActE':>4} | {'Ref(us)':>9} | "
        f"{'Eager False':>11} | {'Eager True':>10} | {'Eager Δ':>9} | "
        f"{'Graph False':>11} | {'Graph True':>10} | {'Graph Δ':>9} | "
        f"{'INT4(MB)':>8} | {'Roof(us)':>8} | {'Eff BW(GB/s)':>12} | {'BW%':>5}"
    )
    print(header)
    print("-" * len(header))

    if weights is None:
        weights = make_w4a16_weights(H, I, E, group_size=group_size, seed=42)

    for T in token_list:
        hidden, tw, tids = make_activations(T, H, E, top_k, seed=100 + T)
        active_experts = tids.unique().numel()

        fn_ref = lambda: fused_moe_ref(hidden, *weights["raw"], tw, tids, group_size=group_size)
        fn_false = lambda: fused_moe(
            hidden, *weights["unfused"], tw, tids, group_size=group_size, fuse_swiglu=False, block_size_m=bm
        )
        fn_true = lambda: fused_moe(
            hidden, *weights["fused"], tw, tids, group_size=group_size, fuse_swiglu=True, block_size_m=bm
        )

        # Warmup JIT 编译
        fn_ref()
        fn_false()
        fn_true()
        torch.cuda.synchronize()

        ref_us = triton.testing.do_bench(fn_ref, warmup=10, rep=50) * 1e3
        eager_f = triton.testing.do_bench(fn_false, warmup=25, rep=200) * 1e3
        eager_t = triton.testing.do_bench(fn_true, warmup=25, rep=200) * 1e3
        graph_f = bench_cuda_graph(fn_false, warmup=25, rep=200) * 1e3
        graph_t = bench_cuda_graph(fn_true, warmup=25, rep=200) * 1e3

        w_bytes = moe_int4_weight_bytes(active_experts, H, I, group_size=group_size)
        w_mb = w_bytes / (1024 * 1024)
        roof_us = w_bytes / (peak_bw_gbs * 1e9) * 1e6
        eff_bw = w_bytes / (graph_t * 1e-6) / 1e9
        bw_pct = eff_bw / peak_bw_gbs * 100.0

        print(
            f"{T:>4} | {active_experts:>4} | {ref_us:>9.1f} | "
            f"{eager_f:>9.2f}us | {eager_t:>8.2f}us | {eager_f - eager_t:>+7.2f}us | "
            f"{graph_f:>9.2f}us | {graph_t:>8.2f}us | {graph_f - graph_t:>+7.2f}us | "
            f"{w_mb:>8.2f} | {roof_us:>8.2f} | {eff_bw:>12.1f} | {bw_pct:>4.1f}%"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--H", type=int, default=2048, help="hidden_size (Qwen3.6-35B-A3B = 2048)")
    parser.add_argument("--I", type=int, default=512, help="moe_intermediate_size (Qwen3.6-35B-A3B = 512)")
    parser.add_argument("--E", type=int, default=256, help="num_experts (Qwen3.6-35B-A3B = 256)")
    parser.add_argument("--top-k", type=int, default=8, help="num_experts_per_tok (Qwen3.6-35B-A3B = 8)")
    parser.add_argument("--group-size", type=int, default=128, help="INT4 沿 K 维分组大小")
    parser.add_argument("--block-m", type=int, default=16, help="Decode BLOCK_SIZE_M")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument(
        "--peak-bw",
        type=float,
        default=None,
        help="覆盖 GPU 理论 HBM 带宽 GB/s（默认按卡型自动识别：H100 SXM=3350, H100 PCIe=2000, H100 NVL=3900）",
    )
    parser.add_argument("--skip-acc", action="store_true")
    args = parser.parse_args()

    weights = None
    if not args.skip_acc:
        weights = run_decode_accuracy(args.H, args.I, args.E, args.top_k, args.group_size, args.block_m)
    run_decode_benchmark(
        args.H,
        args.I,
        args.E,
        args.top_k,
        args.group_size,
        args.block_m,
        args.tokens,
        args.peak_bw,
        weights=weights,
    )


if __name__ == "__main__":
    main()
