"""SGLang + Humming W4A16 (TP1, GemmType.INDEXED) baseline wrapper.

Replicates the 5-step SGLang ``HummingRunnerCore._run_indexed_gemm`` path:
1. ``sgl_kernel.moe_align_block_size`` (falls back to vLLM or local Triton align)
2. ``humming_forward`` for W13
3. ``sgl_kernel.silu_and_mul`` (falls back to Humming ``may_process_input``)
4. ``humming_forward`` for W2
5. ``moe_fused_mul_sum`` weighted reduction with ping-pong workspace reuse
"""

from __future__ import annotations

from contextlib import nullcontext
import json

import torch
import triton

from moe_opt.ops.align import moe_align_block_size as _local_moe_align_block_size
from .sglang_mul_sum import moe_fused_mul_sum as _sglang_moe_fused_mul_sum

_FAST_EXP_FTZ = (
    "[](float x) { float y; "
    'asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f)); '
    "return y; }"
)
_HUMMING_SILU_AND_MUL_IMPL = f"(__fdividef(a, 1.f + {_FAST_EXP_FTZ}(-a))) * b"


def _nvtx_range(name: str, enabled: bool):
    return torch.cuda.nvtx.range(name) if enabled else nullcontext()


def _try_import_sgl_kernel_ops():
    sgl_align = None
    sgl_silu = None
    try:
        from sgl_kernel import moe_align_block_size as _sgl_align

        sgl_align = _sgl_align
    except Exception:
        pass
    try:
        from sgl_kernel import silu_and_mul as _sgl_silu

        sgl_silu = _sgl_silu
    except Exception:
        pass
    return sgl_align, sgl_silu


def _try_import_vllm_align():
    try:
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size as _vllm_align,
        )

        return _vllm_align
    except Exception:
        return None


def _pick_block_m(tuning_list: list, valid_shape_m: int) -> int:
    for min_m, max_m, cfg in tuning_list:
        if min_m < valid_shape_m <= max_m:
            return int(cfg["block_shape"][0])
    return 64


def sgl_kernel_moe_align_block_size(
    sgl_align_fn,
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invoke ``sgl_kernel.moe_align_block_size`` using SGLang's sentinel expert convention."""
    numel = topk_ids.numel()
    # sgl_kernel reserves the last expert slot as a sentinel.
    sgl_num_experts = num_experts + 1
    max_num_tokens_padded = numel + sgl_num_experts * (block_size - 1)
    if numel < sgl_num_experts:
        max_num_tokens_padded = numel * block_size
    max_num_tokens_padded = (max_num_tokens_padded + 3) // 4 * 4
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)

    dev = topk_ids.device
    sorted_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device=dev)
    sorted_ids.fill_(numel)
    expert_ids = torch.zeros((max_num_m_blocks,), dtype=torch.int32, device=dev)
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=dev)
    cumsum_buffer = torch.zeros((sgl_num_experts + 1,), dtype=torch.int32, device=dev)

    sgl_align_fn(
        topk_ids,
        sgl_num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        pad_sorted_token_ids=True,
    )
    return sorted_ids, expert_ids, num_tokens_post_pad


class HummingW4A16MoE:
    """SGLang + Humming W4A16 Indexed-MoE baseline."""

    def __init__(
        self,
        w13_packed: torch.Tensor,
        w13_scales: torch.Tensor,
        w2_packed: torch.Tensor,
        w2_scales: torch.Tensor,
        group_size: int = 128,
        dtype: torch.dtype = torch.bfloat16,
    ):
        try:
            from humming.config import GemmType
            from humming.forward import humming_forward, may_process_input
            from humming.ops.utils import init_humming_launcher
            from humming.schema.compressed_tensors import CompressedTensorsWeightSchema
            from humming.transform import prepare_layer_config, transform_humming_tensors
            from humming.tune import get_heuristics_config
        except ImportError as e:
            raise ImportError(
                'humming-kernels is required. Install with: uv pip install "humming-kernels[cu12]"'
            ) from e

        init_humming_launcher()
        self._humming_forward = humming_forward
        self._may_process_input = may_process_input
        self._sgl_align, self._sgl_silu = _try_import_sgl_kernel_ops()
        self._vllm_align = None if self._sgl_align is not None else _try_import_vllm_align()

        num_experts, two_i, h_div_8 = w13_packed.shape
        hidden_size = h_div_8 * 8
        intermediate_size = two_i // 2
        self.E = num_experts
        self.H = hidden_size
        self.I = intermediate_size
        self.two_i = two_i
        self.group_size = group_size
        self.dtype = dtype
        device = w13_packed.device

        schema = CompressedTensorsWeightSchema(
            format="pack-quantized",
            type="int",
            num_bits=4,
            strategy="group",
            symmetric=True,
            group_size=group_size,
        )
        hschema = schema.to_humming_schema(dtype)

        self.cfg_w13 = prepare_layer_config(
            shape_n=two_i,
            shape_k=hidden_size,
            weight_schema=hschema,
            num_experts=num_experts,
            torch_dtype=dtype,
            device=device,
        )
        t_w13 = transform_humming_tensors(
            self.cfg_w13,
            {"weight": w13_packed.contiguous(), "weight_scale": w13_scales.contiguous()},
        )
        self.w13_weight = t_w13["weight"]
        self.w13_scale = t_w13["weight_scale"]

        self.cfg_w2 = prepare_layer_config(
            shape_n=hidden_size,
            shape_k=intermediate_size,
            weight_schema=hschema,
            num_experts=num_experts,
            torch_dtype=dtype,
            device=device,
        )
        t_w2 = transform_humming_tensors(
            self.cfg_w2,
            {"weight": w2_packed.contiguous(), "weight_scale": w2_scales.contiguous()},
        )
        self.w2_weight = t_w2["weight"]
        self.w2_scale = t_w2["weight_scale"]

        self.locks = torch.zeros((4096,), dtype=torch.int32, device=device)

        self.tuning_w13 = get_heuristics_config(
            layer_config=self.cfg_w13,
            use_f16_accum=False,
            use_batch_invariant=False,
            gemm_type=GemmType.INDEXED,
        )
        self.tuning_w2 = get_heuristics_config(
            layer_config=self.cfg_w2,
            use_f16_accum=False,
            use_batch_invariant=False,
            gemm_type=GemmType.INDEXED,
        )
        self.tuning_w13_str = json.dumps(self.tuning_w13)
        self.tuning_w2_str = json.dumps(self.tuning_w2)
        self.compute_config_str = json.dumps(
            {
                "use_batch_invariant": False,
                "use_f16_accum": False,
                "gemm_type": GemmType.INDEXED.value,
            }
        )

        align_desc = (
            "sgl_kernel CUDA"
            if self._sgl_align is not None
            else ("vLLM CUDA" if self._vllm_align is not None else "local Triton fallback")
        )
        act_desc = (
            "sgl_kernel CUDA silu_and_mul"
            if self._sgl_silu is not None
            else "Humming CUDA process_input"
        )
        print(
            "[Baseline] SGLang + Humming (GemmType.INDEXED) | "
            f"align={align_desc} | act={act_desc} | reduce=moe_fused_mul_sum"
        )

    @property
    def has_sgl_align(self) -> bool:
        return self._sgl_align is not None

    def get_block_m(self, num_tokens: int, top_k: int) -> tuple[int, int]:
        valid_shape_m = num_tokens * top_k
        return _pick_block_m(self.tuning_w13, valid_shape_m), _pick_block_m(self.tuning_w2, valid_shape_m)

    def align_block_size(self, topk_ids: torch.Tensor, block_size: int):
        if self._sgl_align is not None:
            return sgl_kernel_moe_align_block_size(self._sgl_align, topk_ids, block_size, self.E)
        if self._vllm_align is not None:
            return self._vllm_align(topk_ids=topk_ids, block_size=block_size, num_experts=self.E)
        return _local_moe_align_block_size(topk_ids, block_size, self.E)

    def forward_gemm1(
        self,
        hidden: torch.Tensor,
        sorted_ids: torch.Tensor,
        blk_eids: torch.Tensor,
        n_pad: torch.Tensor,
        top_k: int,
        valid_shape_m: int | None = None,
        outputs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if valid_shape_m is None:
            valid_shape_m = hidden.size(0) * top_k
        return self._humming_forward(
            self.cfg_w13,
            inputs=hidden,
            weight=self.w13_weight,
            weight_scale=self.w13_scale,
            outputs=outputs,
            sorted_ids=sorted_ids,
            expert_ids=blk_eids,
            num_tokens_padded=n_pad,
            locks=self.locks,
            compute_config=self.compute_config_str,
            tuning_config=self.tuning_w13_str,
            top_k=top_k,
            valid_shape_m=valid_shape_m,
        )

    def forward_activation(
        self,
        gate_up_out: torch.Tensor,
        outputs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._sgl_silu is not None:
            return self._sgl_silu(gate_up_out, out=outputs)
        act, _, _ = self._may_process_input(
            self.cfg_w2,
            inputs=gate_up_out,
            outputs=outputs,
            layout="normal",
            activation_type="binary_split",
            activation_impl=_HUMMING_SILU_AND_MUL_IMPL,
        )
        return act

    def forward_gemm2(
        self,
        act: torch.Tensor,
        sorted_ids: torch.Tensor,
        blk_eids: torch.Tensor,
        n_pad: torch.Tensor,
        valid_shape_m: int | None = None,
        outputs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if valid_shape_m is None:
            valid_shape_m = act.size(0)
        return self._humming_forward(
            self.cfg_w2,
            inputs=act,
            weight=self.w2_weight,
            weight_scale=self.w2_scale,
            outputs=outputs,
            sorted_ids=sorted_ids,
            expert_ids=blk_eids,
            num_tokens_padded=n_pad,
            locks=self.locks,
            compute_config=self.compute_config_str,
            tuning_config=self.tuning_w2_str,
            top_k=1,
            valid_shape_m=valid_shape_m,
        )

    def forward_reduce(
        self,
        down_out: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens, top_k = topk_ids.shape
        hidden_size = down_out.size(-1)
        if output is None:
            output = torch.empty((num_tokens, hidden_size), dtype=down_out.dtype, device=down_out.device)
        return _sglang_moe_fused_mul_sum(
            inputs=down_out.view(num_tokens, top_k, hidden_size),
            topk_weights=topk_weights,
            outputs=output,
            topk_ids=topk_ids,
            is_ep=False,
        )

    def _prepare_pingpong_buffers(
        self, num_tokens: int, top_k: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
        num_tasks = num_tokens * top_k
        ws0_elems = max(num_tasks * self.I, num_tokens * self.H)
        ws1_elems = max(num_tasks * self.two_i, num_tasks * self.H)
        ws0 = torch.empty((ws0_elems,), dtype=self.dtype, device=device)
        ws1 = torch.empty((ws1_elems,), dtype=self.dtype, device=device)
        return {
            "gate_up_output": ws1[: num_tasks * self.two_i].view(num_tasks, self.two_i),
            "activation_output": ws0[: num_tasks * self.I].view(num_tasks, self.I),
            "down_output": ws1[: num_tasks * self.H].view(num_tasks, self.H),
            "output": ws0[: num_tokens * self.H].view(num_tokens, self.H),
        }

    def forward(
        self,
        hidden: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        nvtx: bool = False,
    ) -> torch.Tensor:
        num_tokens, _ = hidden.shape
        top_k = topk_ids.shape[1]
        num_tasks = num_tokens * top_k
        bm1, bm2 = self.get_block_m(num_tokens, top_k)
        buffers = self._prepare_pingpong_buffers(num_tokens, top_k, hidden.device)

        with _nvtx_range("humming_sgl_align", nvtx):
            sorted_ids_1, blk_eids_1, n_pad_1 = self.align_block_size(topk_ids, bm1)

        with _nvtx_range("humming_gemm1", nvtx):
            self.forward_gemm1(
                hidden,
                sorted_ids_1,
                blk_eids_1,
                n_pad_1,
                top_k=top_k,
                valid_shape_m=num_tasks,
                outputs=buffers["gate_up_output"],
            )

        with _nvtx_range("humming_sgl_silu_mul", nvtx):
            act = self.forward_activation(
                buffers["gate_up_output"], outputs=buffers["activation_output"]
            )

        if bm2 == bm1:
            sorted_ids_2, blk_eids_2, n_pad_2 = sorted_ids_1, blk_eids_1, n_pad_1
        else:
            with _nvtx_range("humming_sgl_align_2", nvtx):
                sorted_ids_2, blk_eids_2, n_pad_2 = self.align_block_size(topk_ids, bm2)

        with _nvtx_range("humming_gemm2", nvtx):
            self.forward_gemm2(
                act,
                sorted_ids_2,
                blk_eids_2,
                n_pad_2,
                valid_shape_m=num_tasks,
                outputs=buffers["down_output"],
            )

        with _nvtx_range("humming_sgl_mul_sum", nvtx):
            return self.forward_reduce(
                buffers["down_output"], topk_weights, topk_ids, output=buffers["output"]
            )
