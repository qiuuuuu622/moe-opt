from contextlib import nullcontext
import torch
import triton
from .moe_align_block_size import moe_align_block_size
from .moe_gemm import invoke_fused_moe_gemm
from .silu_and_mul import silu_and_mul


def _nvtx_range(name: str, enabled: bool):
    return torch.cuda.nvtx.range(name) if enabled else nullcontext()


def _select_split_k(T: int, top_k: int, N: int, K: int, bn: int, bk: int, num_sms: int) -> int:
    est_ctas = T * top_k * triton.cdiv(N, bn)
    if est_ctas >= num_sms * 2:
        return 1
    max_sk = max(1, K // (4 * bk))  # 每段至少保留 4 轮 K-loop，确保软件流水线满转
    target_sk = triton.next_power_of_2(triton.cdiv(num_sms * 2, max(est_ctas, 1)))
    return min(target_sk, max_sk, 8)


def repack_w4a16_kn(
    w_packed: torch.Tensor,
    block_size_k: int = 64,
) -> torch.Tensor:
    """
    将 compressed-tensors [E, N, K // 8] int32 重排为 [E, K // 2, N] uint8 (N 连续)：
    对每个 block_size_k：低 4 位存前一半 [0, half_bk)，高 4 位存后一半 [half_bk, block_size_k)。
    """
    u8 = w_packed.contiguous().view(torch.uint8)
    E, N, K_half = u8.shape
    K = K_half * 2
    assert block_size_k % 32 == 0 and K % block_size_k == 0, (
        f"K={K} must be divisible by block_size_k={block_size_k} (multiple of 32)"
    )
    half_bk = block_size_k // 2

    lo = u8 & 0xF
    hi = (u8 >> 4) & 0xF
    q = torch.stack((lo, hi), dim=-1).reshape(E, N, K // block_size_k, 2, half_bk)

    packed = (q[..., 0, :] | (q[..., 1, :] << 4)).reshape(E, N, K_half)  # [E, N, K // 2]
    return packed.transpose(1, 2).contiguous()                           # [E, K // 2, N]


def interleave_w13(
    w13: torch.Tensor
):
    E, I, K = w13.shape
    return w13.view(E, 2, I // 2, K).transpose(1, 2).reshape(E, I, K).contiguous()


def prepare_w4a16_weights(
    w13_packed: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scales: torch.Tensor,
    fuse_swiglu: bool = True,
    block_size_k: int = 64,
):
    if fuse_swiglu:
        w13_u8 = repack_w4a16_kn(interleave_w13(w13_packed), block_size_k=block_size_k)  # [E, H // 2, 2I]
        w13_s = interleave_w13(w13_scales).transpose(1, 2).contiguous()
    else:
        w13_u8 = repack_w4a16_kn(w13_packed, block_size_k=block_size_k)                  # [E, H // 2, 2I]
        w13_s = w13_scales.transpose(1, 2).contiguous()

    w2_u8 = repack_w4a16_kn(w2_packed, block_size_k=block_size_k)                        # [E, I // 2, H]
    w2_s = w2_scales.transpose(1, 2).contiguous()
    return w13_u8, w13_s, w2_u8, w2_s


def fused_moe(
    hidden: torch.Tensor,       # [T, H] bf16
    w13_u8: torch.Tensor,       # [E, H // 2, 2I] uint8
    w13_scales: torch.Tensor,   # [E, H // g, 2I] bf16
    w2_u8: torch.Tensor,        # [E, I // 2, H] uint8
    w2_scales: torch.Tensor,    # [E, I // g, H] bf16
    topk_weights: torch.Tensor, # [T, top_k] fp32
    topk_ids: torch.Tensor,     # [T, top_k] int32
    group_size: int = 128,
    fuse_swiglu: bool = True,
    block_size_m: int = 16,
    block_size_n: int = 128,
    block_size_k: int = 64,
    split_k1: int | None = None,
    split_k2: int | None = None,
    nvtx: bool = False,
) -> torch.Tensor:
    T, H = hidden.shape
    top_k = topk_ids.shape[1]
    E, _, two_i = w13_u8.shape
    I = two_i // 2
    num_tasks = T * top_k

    num_sms = torch.cuda.get_device_properties(hidden.device).multi_processor_count
    if split_k1 is None:
        split_k1 = _select_split_k(T, top_k, two_i, H, block_size_n, block_size_k, num_sms)
    if split_k2 is None:
        split_k2 = _select_split_k(T, top_k, H, I, block_size_n, block_size_k, num_sms)

    with _nvtx_range("ours_align", nvtx):
        sorted_ids, blk_eids, n_pad = moe_align_block_size(topk_ids, block_size_m, E)
    tw = topk_weights.reshape(-1).contiguous()
    common = dict(
        sorted_task_ids=sorted_ids,
        block_expert_ids=blk_eids,
        num_padded_rows=n_pad,
        group_size=group_size,
        block_size_m=block_size_m,
        block_size_n=block_size_n,
        block_size_k=block_size_k,
    )

    if split_k1 > 1:
        cache1 = torch.zeros((num_tasks, two_i), dtype=torch.float32, device=hidden.device)
        with _nvtx_range("ours_gemm1_splitk", nvtx):
            invoke_fused_moe_gemm(
                hidden, w13_u8, w13_scales, cache1, tw,
                top_k_div=top_k, mul_routed_weight=False, fuse_swiglu=False,
                split_k=split_k1, out_top_k_div=1, **common,
            )
        with _nvtx_range("ours_silu_mul", nvtx):
            act = silu_and_mul(cache1, interleaved=fuse_swiglu, out_dtype=hidden.dtype)
    elif fuse_swiglu:
        act = torch.empty((num_tasks, I), dtype=hidden.dtype, device=hidden.device)
        with _nvtx_range("ours_gemm1_fused", nvtx):
            invoke_fused_moe_gemm(
                hidden, w13_u8, w13_scales, act, tw,
                top_k_div=top_k, mul_routed_weight=False, fuse_swiglu=True,
                split_k=1, out_top_k_div=1, **common,
            )
    else:
        cache1 = torch.empty((num_tasks, two_i), dtype=hidden.dtype, device=hidden.device)
        with _nvtx_range("ours_gemm1", nvtx):
            invoke_fused_moe_gemm(
                hidden, w13_u8, w13_scales, cache1, tw,
                top_k_div=top_k, mul_routed_weight=False, fuse_swiglu=False,
                split_k=1, out_top_k_div=1, **common,
            )
        with _nvtx_range("ours_silu_mul", nvtx):
            act = silu_and_mul(cache1, interleaved=False)

    if split_k2 > 1:
        out_fp32 = torch.zeros((T, H), dtype=torch.float32, device=hidden.device)
        with _nvtx_range("ours_gemm2_splitk", nvtx):
            invoke_fused_moe_gemm(
                act, w2_u8, w2_scales, out_fp32, tw,
                top_k_div=1, mul_routed_weight=True, fuse_swiglu=False,
                split_k=split_k2, out_top_k_div=top_k, **common,
            )
        with _nvtx_range("ours_cast_out", nvtx):
            return out_fp32.to(hidden.dtype)

    out = torch.empty((num_tasks, H), dtype=hidden.dtype, device=hidden.device)
    with _nvtx_range("ours_gemm2", nvtx):
        invoke_fused_moe_gemm(
            act, w2_u8, w2_scales, out, tw,
            top_k_div=1, mul_routed_weight=True, fuse_swiglu=False,
            split_k=1, out_top_k_div=1, **common,
        )
    with _nvtx_range("ours_reduce_sum", nvtx):
        return out.view(T, top_k, H).sum(dim=1)


def _dequant_single_expert(w_packed_e: torch.Tensor, w_scale_e: torch.Tensor, group_size: int) -> torch.Tensor:
    u8 = w_packed_e.contiguous().view(torch.uint8)       # [N, K // 2]
    N, half_k = u8.shape
    K = half_k * 2
    lo = (u8 & 0xF).to(torch.float32) - 8.0
    hi = ((u8 >> 4) & 0xF).to(torch.float32) - 8.0
    w_q = torch.stack((lo, hi), dim=-1).reshape(N, K // group_size, group_size)
    return (w_q * w_scale_e.float().unsqueeze(-1)).reshape(N, K)


def fused_moe_ref(
    hidden: torch.Tensor,       # [T, H] bf16
    w13_packed: torch.Tensor,   # [E, 2I, H // 8] int32
    w13_scales: torch.Tensor,   # [E, 2I, H // g] bf16
    w2_packed: torch.Tensor,    # [E, H,  I // 8] int32
    w2_scales: torch.Tensor,    # [E, H,  I // g] bf16
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    T, H = hidden.shape
    out = torch.zeros((T, H), dtype=torch.float32, device=hidden.device)
    for e in topk_ids.unique().tolist():
        tok, k = (topk_ids == e).nonzero(as_tuple=True)
        w13_e = _dequant_single_expert(w13_packed[e], w13_scales[e], group_size)  # [2I, H] fp32
        w2_e = _dequant_single_expert(w2_packed[e], w2_scales[e], group_size)     # [H, I]  fp32
        h = hidden[tok].float() @ w13_e.T
        g, u = h.chunk(2, dim=-1)
        y = (torch.nn.functional.silu(g) * u) @ w2_e.T
        out.index_add_(0, tok, y * topk_weights[tok, k, None].float())
    return out.to(hidden.dtype)
