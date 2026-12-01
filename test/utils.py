"""Shared fixtures, quantization helpers, accuracy checks, and CUDA Graph benchmarking."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def quantize_pack_int4(w_bf16: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[E, N, K]`` weights to compressed-tensors symmetric INT4 (offset +8, packed int32).

    Returns:
        Tuple ``(weight_packed, weight_scale)`` with shapes ``[E, N, K // 8] int32``
        and ``[E, N, K // group_size] w_bf16.dtype``.
    """
    num_experts, n_dim, k_dim = w_bf16.shape
    assert k_dim % group_size == 0 and k_dim % 8 == 0, (
        f"K={k_dim} must be divisible by group_size={group_size} and 8"
    )
    w = w_bf16.float().view(num_experts, n_dim, k_dim // group_size, group_size)
    scales = (w.abs().amax(dim=-1) / 7.0).clamp(min=1e-6)
    q = (torch.round(w / scales.unsqueeze(-1)).clamp(-8, 7) + 8).to(torch.uint8)
    q = q.reshape(num_experts, n_dim, k_dim // 2, 2)
    u8 = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    return u8.view(torch.int32), scales.to(w_bf16.dtype).contiguous()


def make_raw_w4a16_weights(
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    group_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate synthetic compressed-tensors INT4 weights ``(w13_packed, w13_scales, w2_packed, w2_scales)``."""
    torch.manual_seed(seed)
    w13_bf16 = torch.randn((num_experts, 2 * intermediate_size, hidden_size), dtype=dtype, device=device) * (
        hidden_size ** -0.5
    )
    w13_packed, w13_scales = quantize_pack_int4(w13_bf16, group_size=group_size)
    del w13_bf16

    w2_bf16 = torch.randn((num_experts, hidden_size, intermediate_size), dtype=dtype, device=device) * (
        intermediate_size ** -0.5
    )
    w2_packed, w2_scales = quantize_pack_int4(w2_bf16, group_size=group_size)
    del w2_bf16
    return w13_packed, w13_scales, w2_packed, w2_scales


def make_activations(
    num_tokens: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate synthetic ``(hidden, topk_weights, topk_ids)`` inputs."""
    torch.manual_seed(seed)
    hidden = torch.randn((num_tokens, hidden_size), dtype=dtype, device=device) * 0.1
    logits = torch.randn((num_tokens, num_experts), dtype=torch.float32, device=device)
    topk_vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = F.softmax(topk_vals, dim=-1).to(torch.float32)
    return hidden, topk_weights, topk_ids.to(torch.int32).contiguous()


def single_gemm_int4_bytes(active_experts: int, n_dim: int, k_dim: int, group_size: int = 128) -> float:
    """Return total HBM bytes for active experts' INT4 weights and BF16 group scales in one GEMM."""
    params = active_experts * n_dim * k_dim
    return params * 0.5 + (params / group_size) * 2.0


def moe_int4_weight_bytes(
    active_experts: int, hidden_size: int, intermediate_size: int, group_size: int = 128
) -> float:
    """Return total HBM bytes for active experts' W13 + W2 INT4 weights and BF16 group scales."""
    params = active_experts * (2 * intermediate_size * hidden_size + hidden_size * intermediate_size)
    return params * 0.5 + (params / group_size) * 2.0


def check_accuracy(
    out: torch.Tensor,
    ref: torch.Tensor,
    label: str,
    atol: float = 2e-2,
    rtol: float = 2e-2,
) -> float:
    """Print error statistics, assert ``torch.allclose``, and return cosine similarity."""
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
        raise AssertionError(f"{label} accuracy check failed: max_abs={max_abs:.3e}, rel_l2={rel_l2:.3e}")
    return cos_sim


def bench_cuda_graph(fn, warmup: int = 25, rep: int = 200) -> float:
    """Capture ``fn`` into a CUDA Graph and return median replay latency in milliseconds."""
    import triton

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _out = fn()
    torch.cuda.synchronize()

    return triton.testing.do_bench(graph.replay, warmup=warmup, rep=rep)


def detect_gpu_peak_bw_gbs(override: float | None = None) -> tuple[str, float]:
    """Return ``(gpu_name, peak_hbm_bw_gbs)`` from the active CUDA device name or ``override``."""
    gpu_name = torch.cuda.get_device_name(0)
    if override is not None:
        return gpu_name, override
    upper = gpu_name.upper()
    if "H100" in upper and "NVL" in upper:
        return gpu_name, 3900.0
    if "H100" in upper and "PCIE" in upper:
        return gpu_name, 2000.0
    if "H100" in upper:
        return gpu_name, 3350.0
    if "H200" in upper:
        return gpu_name, 4800.0
    if "H20" in upper:
        return gpu_name, 4000.0
    return gpu_name, 3350.0
