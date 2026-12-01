"""严格对齐最新 SGLang 主线 Humming W4A16 MoE (TP1 / 无 EP, GemmType.INDEXED) 真实生产执行路径。

对照 SGLang 主线源码：
  - python/sglang/srt/layers/moe/moe_runner/humming.py :: HummingRunnerCore._run_indexed_gemm()
  - python/sglang/kernels/aot/python/sgl_kernel/moe.py :: moe_align_block_size
  - python/sglang/kernels/aot/python/sgl_kernel/elementwise.py :: silu_and_mul
  - python/sglang/kernels/ops/moe/moe_fused_mul_sum.py :: moe_fused_mul_sum

在 TP1 (use_ep=False) + W4A16 (compressed-tensors uint4 symmetric, group_size=128, BF16 activation) 下，
SGLang 主线的真实 5 步生产执行路径为：
  1. sgl_kernel.moe_align_block_size  (CUDA C++ Shared-Memory 单核；若未装 sgl-kernel 则回退到 vLLM / 本地 Triton)
  2. humming_forward("w13")           (Humming SM90 WGMMA Indexed MoE GEMM1, top_k=top_k, valid_shape_m=T*top_k)
  3. sgl_kernel.silu_and_mul          (CUDA C++ 向量化 SiLU*Mul；若未装 sgl-kernel 则回退到 Humming CUDA process_input)
  4. humming_forward("w2")            (Humming SM90 WGMMA Indexed MoE GEMM2, top_k=1, valid_shape_m=T*top_k)
  5. moe_fused_mul_sum                (SGLang 主线原版融合加权求和 kernel，与 SGLang 源码逐行一致)

同时复现 SGLang `prepare_buffers()` 的双 workspace ping-pong 显存复用，确保对比 100% 公平。
"""

from contextlib import nullcontext
import json
import torch
import triton

from moe_opt.moe_align_block_size import moe_align_block_size as _local_moe_align_block_size
from sglang_moe_fused_mul_sum import moe_fused_mul_sum as _sglang_moe_fused_mul_sum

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
    """严格对齐 SGLang `moe_align_block_size` 对 `sgl_kernel.moe_align_block_size` 的调用。

    注意：sgl_kernel 0.3.x 约定最后 1 个槽位为 sentinel/invalid expert，
    因此实际传入 `sgl_num_experts = num_experts + 1`（否则最后一个有效专家 E-1 会被截断）。
    """
    numel = topk_ids.numel()
    sgl_num_experts = num_experts + 1
    max_num_tokens_padded = numel + sgl_num_experts * (block_size - 1)
    if numel < sgl_num_experts:
        max_num_tokens_padded = numel * block_size
    # sgl_kernel 使用 int4 向量化填充，要求 4 对齐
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
    """对齐 SGLang 主线 `HummingRunnerCore._run_indexed_gemm` 的 W4A16 生产全栈基线。"""

    def __init__(
        self,
        w13_packed: torch.Tensor,  # [E, 2I, H // 8] int32
        w13_scales: torch.Tensor,  # [E, 2I, H // g] bf16
        w2_packed: torch.Tensor,   # [E, H,  I // 8] int32
        w2_scales: torch.Tensor,   # [E, H,  I // g] bf16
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
                "未检测到 humming-kernels，请先在 GPU 机器安装：\n"
                '  uv pip install "humming-kernels[cu13]"  # 或 [cu12]'
            ) from e

        init_humming_launcher()
        self._humming_forward = humming_forward
        self._may_process_input = may_process_input
        self._sgl_align, self._sgl_silu = _try_import_sgl_kernel_ops()
        self._vllm_align = None if self._sgl_align is not None else _try_import_vllm_align()

        E, two_i, h_div_8 = w13_packed.shape
        H = h_div_8 * 8
        I = two_i // 2
        self.E = E
        self.H = H
        self.I = I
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

        # GEMM1 (w13): [T, H] x [E, 2I, H]^T -> [T * top_k, 2I]
        self.cfg_w13 = prepare_layer_config(
            shape_n=two_i,
            shape_k=H,
            weight_schema=hschema,
            num_experts=E,
            torch_dtype=dtype,
            device=device,
        )
        t_w13 = transform_humming_tensors(
            self.cfg_w13,
            {"weight": w13_packed.contiguous(), "weight_scale": w13_scales.contiguous()},
        )
        self.w13_weight = t_w13["weight"]
        self.w13_scale = t_w13["weight_scale"]

        # GEMM2 (w2): [T * top_k, I] x [E, H, I]^T -> [T * top_k, H]
        self.cfg_w2 = prepare_layer_config(
            shape_n=H,
            shape_k=I,
            weight_schema=hschema,
            num_experts=E,
            torch_dtype=dtype,
            device=device,
        )
        t_w2 = transform_humming_tensors(
            self.cfg_w2,
            {"weight": w2_packed.contiguous(), "weight_scale": w2_scales.contiguous()},
        )
        self.w2_weight = t_w2["weight"]
        self.w2_scale = t_w2["weight_scale"]

        # Stream-K / Split-K 同步锁 buffer（SGLang/Humming 共享 locks）
        self.locks = torch.zeros((4096,), dtype=torch.int32, device=device)

        # 与 SGLang HummingRunnerCore.get_humming_gemm_configs(GemmType.INDEXED) 完全一致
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
            else ("vLLM CUDA" if self._vllm_align is not None else "local Triton fallback (install sgl-kernel!)")
        )
        act_desc = (
            "sgl_kernel CUDA silu_and_mul"
            if self._sgl_silu is not None
            else "Humming CUDA process_input(silu_and_mul)"
        )
        print(
            "[SGLang + Humming Baseline] Path=SGLang HummingRunnerCore._run_indexed_gemm (GemmType.INDEXED) | "
            f"align={align_desc} | act={act_desc} | reduce=SGLang moe_fused_mul_sum"
        )

    @property
    def has_sgl_align(self) -> bool:
        return self._sgl_align is not None

    def get_block_m(self, T: int, top_k: int) -> tuple[int, int]:
        valid_shape_m = T * top_k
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
        """优先调用 SGLang 主线 `sgl_kernel.silu_and_mul`，否则回退到 Humming CUDA process_input。"""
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
        down_out: torch.Tensor,      # [T * top_k, H]
        topk_weights: torch.Tensor,  # [T, top_k]
        topk_ids: torch.Tensor,      # [T, top_k]
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T, top_k = topk_ids.shape
        H = down_out.size(-1)
        if output is None:
            output = torch.empty((T, H), dtype=down_out.dtype, device=down_out.device)
        return _sglang_moe_fused_mul_sum(
            inputs=down_out.view(T, top_k, H),
            topk_weights=topk_weights,
            outputs=output,
            topk_ids=topk_ids,
            is_ep=False,
        )

    def _prepare_pingpong_buffers(self, T: int, top_k: int, device: torch.device) -> dict[str, torch.Tensor]:
        """对齐 SGLang `HummingRunnerCore.prepare_buffers()` 的双 workspace 复用逻辑。"""
        num_tasks = T * top_k
        # 顺序: gate_up_output(ws1) -> activation_output(ws0) -> down_output(ws1) -> output(ws0)
        ws0_elems = max(num_tasks * self.I, T * self.H)
        ws1_elems = max(num_tasks * self.two_i, num_tasks * self.H)
        ws0 = torch.empty((ws0_elems,), dtype=self.dtype, device=device)
        ws1 = torch.empty((ws1_elems,), dtype=self.dtype, device=device)
        return {
            "gate_up_output": ws1[: num_tasks * self.two_i].view(num_tasks, self.two_i),
            "activation_output": ws0[: num_tasks * self.I].view(num_tasks, self.I),
            "down_output": ws1[: num_tasks * self.H].view(num_tasks, self.H),
            "output": ws0[: T * self.H].view(T, self.H),
        }

    def forward(
        self,
        hidden: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        nvtx: bool = False,
    ) -> torch.Tensor:
        T, H = hidden.shape
        top_k = topk_ids.shape[1]
        num_tasks = T * top_k
        bm1, bm2 = self.get_block_m(T, top_k)
        buffers = self._prepare_pingpong_buffers(T, top_k, hidden.device)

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
            act = self.forward_activation(buffers["gate_up_output"], outputs=buffers["activation_output"])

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
