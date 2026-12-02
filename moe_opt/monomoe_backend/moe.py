"""End-to-end W4A16 Single-Kernel Persistent MegaMoE entry point (Hopper SM90a)."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch

from .jit import get_monomoe_module

_BM = 8
_NUM_M_ATOMS = 2
_THREADS_PER_WG = 128


def _nvtx_range(name: str, enabled: bool):
    return torch.cuda.nvtx.range(name) if enabled else nullcontext()


def _token_bucket(num_tokens: int) -> int:
    """Round token count up to a power-of-2 bucket (>= 16) to reuse persistent workspaces."""
    b = 16
    while b < num_tokens:
        b <<= 1
    return b


@dataclass(frozen=True)
class _MegaMoEWorkspace:
    """Self-cleaning persistent GPU workspace (zero cudaMemset across CUDA Graph replays)."""

    sorted_task_ids: torch.Tensor
    block_expert_ids: torch.Tensor
    active_m_blocks: torch.Tensor
    temp_act: torch.Tensor
    sk_partials: torch.Tensor
    sk_counters: torch.Tensor
    down_partial_out: torch.Tensor
    launch_flip: torch.Tensor
    align_ready: torch.Tensor
    up_done: torch.Tensor
    down_done: torch.Tensor


_WORKSPACE_CACHE: dict[tuple[int, int, int, int, int, int], _MegaMoEWorkspace] = {}


def _get_workspace(
    device_index: int,
    num_experts: int,
    hidden_size: int,
    inter_size: int,
    top_k: int,
    num_tokens: int,
    grid_x: int,
) -> _MegaMoEWorkspace:
    bucket = _token_bucket(num_tokens)
    key = (device_index, num_experts, hidden_size, inter_size, top_k, bucket)
    ws = _WORKSPACE_CACHE.get(key)
    if ws is not None:
        return ws

    dev = torch.device("cuda", device_index)
    max_tasks = bucket * top_k
    max_m_blocks = (max_tasks + num_experts * (_BM - 1) + _BM - 1) // _BM
    max_padded_rows = max_m_blocks * _BM

    ws = _MegaMoEWorkspace(
        sorted_task_ids=torch.empty((max_padded_rows,), dtype=torch.int32, device=dev),
        block_expert_ids=torch.empty((max_m_blocks,), dtype=torch.int32, device=dev),
        active_m_blocks=torch.zeros((1,), dtype=torch.int32, device=dev),
        temp_act=torch.empty((max_tasks, inter_size), dtype=torch.bfloat16, device=dev),
        sk_partials=torch.zeros(
            (grid_x, _NUM_M_ATOMS, _THREADS_PER_WG, 4), dtype=torch.float32, device=dev
        ),
        sk_counters=torch.zeros((grid_x,), dtype=torch.int32, device=dev),
        down_partial_out=torch.zeros((bucket, hidden_size), dtype=torch.float32, device=dev),
        launch_flip=torch.zeros((grid_x,), dtype=torch.int32, device=dev),
        align_ready=torch.zeros((2,), dtype=torch.int32, device=dev),
        up_done=torch.zeros((2,), dtype=torch.int32, device=dev),
        down_done=torch.zeros((2,), dtype=torch.int32, device=dev),
    )
    _WORKSPACE_CACHE[key] = ws
    return ws


def get_launch_config(device: int | torch.device | None = None) -> tuple[int, int, int]:
    """Return ``(grid_x, num_sms, active_blocks_per_sm)`` guaranteed co-resident on SM90a."""
    mod = get_monomoe_module()
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, torch.device):
        dev_idx = torch.cuda.current_device() if device.index is None else device.index
    else:
        dev_idx = int(device)
    grid_x, num_sms, active_blocks_per_sm = mod.megamoe_w4a16_max_grid(dev_idx)
    return int(grid_x), int(num_sms), int(active_blocks_per_sm)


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
    nvtx: bool = False,
) -> torch.Tensor:
    """Run end-to-end W4A16 SwiGLU MoE in ONE persistent Hopper SM90a CUDA kernel.

    Interface and weight layout are 100% aligned with ``moe_opt.cute_backend.fused_moe``:

    Args:
        hidden: ``[T, H]`` bf16 activations (supports all decode batch sizes ``T = 1..64+``).
        w13_wgmma: ``[E, 2I // 64, H // 16, 128]`` uint32 repacked Block-8 gate+up weights.
        w13_scales: ``[E, 2I // 64, H // group_size, 64]`` bf16 scales.
        w2_wgmma: ``[E, H // 64, I // 16, 128]`` uint32 repacked down weights.
        w2_scales: ``[E, H // 64, I // group_size, 64]`` bf16 scales.
        topk_weights: ``[T, top_k]`` fp32 routing weights.
        topk_ids: ``[T, top_k]`` int32 expert indices.
        group_size: Symmetric INT4 quantization group size along K (multiple of 128).
        fuse_swiglu: Must be ``True`` (Block-8 SwiGLU is always fused inside Phase 2).
        nvtx: Wrap the single kernel launch in an NVTX range when ``True``.
    """
    if not fuse_swiglu:
        raise ValueError("monomoe_backend always fuses Block-8 SwiGLU; pass fuse_swiglu=True")

    hidden = hidden.contiguous()
    topk_weights = topk_weights.contiguous()
    topk_ids = topk_ids.contiguous()
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.float()
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)

    num_tokens, hidden_size = hidden.shape
    out = torch.empty_like(hidden)
    if num_tokens == 0:
        return out

    top_k = topk_ids.shape[1]
    num_experts, two_i_atoms, _, _ = w13_wgmma.shape
    inter_size = (two_i_atoms * 64) // 2

    mod = get_monomoe_module()
    dev_idx = hidden.device.index
    grid_x, _, _ = mod.megamoe_w4a16_max_grid(dev_idx)
    ws = _get_workspace(
        dev_idx, num_experts, hidden_size, inter_size, top_k, num_tokens, int(grid_x)
    )

    with _nvtx_range("monomoe_w4a16_single_kernel", nvtx):
        mod.megamoe_w4a16_forward(
            hidden,
            w13_wgmma,
            w13_scales,
            w2_wgmma,
            w2_scales,
            topk_weights,
            topk_ids,
            out,
            ws.sorted_task_ids,
            ws.block_expert_ids,
            ws.active_m_blocks,
            ws.temp_act,
            ws.sk_partials,
            ws.sk_counters,
            ws.down_partial_out,
            ws.launch_flip,
            ws.align_ready,
            ws.up_done,
            ws.down_done,
            int(group_size),
        )
    return out
