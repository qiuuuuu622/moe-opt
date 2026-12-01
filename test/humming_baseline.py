"""严格对齐最新 vLLM `--moe-backend humming` (TP1 / 无 EP, W4A16) 真实执行路径的对标封装。

对照 vLLM 源码：
  - vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py :: HummingIndexedExperts.apply()
  - vllm/model_executor/layers/quantization/utils/humming/activation.py :: get_humming_activation(SILU)
  - vllm/model_executor/layers/fused_moe/moe_fused_mul_sum.py :: moe_fused_mul_sum

在 TP1 (use_ep=False) + W4A16 (compressed-tensors uint4 symmetric, group_size=128, BF16 activation) 下，
最新 vLLM 的真实 5 步执行路径为：
  1. moe_align_block_size          (vLLM CUDA 算子；若环境未装 vLLM 则回退到本地 moe_align_block_size)
  2. process_input("w13")          (W4A16 BF16 激活为 no-op，0 kernel)
  3. humming_forward("w13")        (Humming 官方 CUDA Indexed MoE GEMM1, top_k=top_k, valid_shape_m=T*top_k)
  4. process_input("w2", SILU)     (Humming 官方 CUDA process_input: binary_split + fast PTX ex2.approx.ftz SiLU)
  5. humming_forward("w2")         (Humming 官方 CUDA Indexed MoE GEMM2, top_k=1, valid_shape_m=T*top_k)
  6. moe_fused_mul_sum             (vLLM 融合加权求和算子；若未装 vLLM 则回退到同逻辑实现)
"""

from contextlib import nullcontext
import json
import torch

from moe_opt.moe_align_block_size import moe_align_block_size as _local_moe_align_block_size

# 与 vllm/model_executor/layers/quantization/utils/humming/activation.py 逐字符一致的 SiLU 表达式
_VLLM_EXP_FTZ = (
    "[](float x) { float y; "
    'asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f)); '
    "return y; }"
)
_VLLM_SILU_AND_MUL_IMPL = f"(__fdividef(a, 1.f + {_VLLM_EXP_FTZ}(-a))) * b"


def _nvtx_range(name: str, enabled: bool):
    return torch.cuda.nvtx.range(name) if enabled else nullcontext()


def _try_import_vllm_moe_helpers():
    vllm_align = None
    vllm_mul_sum = None
    try:
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size as _vllm_align,
        )

        vllm_align = _vllm_align
    except Exception:
        pass
    try:
        from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import (
            moe_fused_mul_sum as _vllm_mul_sum,
        )

        vllm_mul_sum = _vllm_mul_sum
    except Exception:
        pass
    return vllm_align, vllm_mul_sum


def _pick_block_m(tuning_list: list, valid_shape_m: int) -> int:
    for min_m, max_m, cfg in tuning_list:
        if min_m < valid_shape_m <= max_m:
            return int(cfg["block_shape"][0])
    return 64


class HummingW4A16MoE:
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
            from humming.forward import may_process_input
            from humming.layer import HummingLayer
            from humming.tune import get_heuristics_config
        except ImportError as e:
            raise ImportError(
                "未检测到 humming-kernels，请先在 GPU 机器安装：\n"
                "  pip install humming-kernels\n"
                "或：\n"
                "  pip install git+https://github.com/vllm-project/humming.git"
            ) from e

        self._may_process_input = may_process_input
        self._vllm_align, self._vllm_mul_sum = _try_import_vllm_moe_helpers()

        E, two_i, h_div_8 = w13_packed.shape
        H = h_div_8 * 8
        I = two_i // 2
        self.E = E
        self.H = H
        self.I = I
        self.two_i = two_i
        self.group_size = group_size
        self.dtype = dtype

        weight_cfg = {
            "dtype": "uint4",
            "group_size": group_size,
            "scale_dtype": "bfloat16" if dtype == torch.bfloat16 else "float16",
            "has_zero_point": False,
        }
        input_cfg = {"dtype": "bfloat16" if dtype == torch.bfloat16 else "float16"}

        # GEMM1 (w13): [T, H] x [E, 2I, H]^T -> [T * top_k, 2I]
        self.layer_w13 = HummingLayer(
            shape_n=two_i,
            shape_k=H,
            num_experts=E,
            weight_config=dict(weight_cfg),
            input_config=dict(input_cfg),
            torch_dtype=dtype,
        ).to(w13_packed.device)
        self.layer_w13.load_from_tensors(
            {"weight": w13_packed.contiguous(), "weight_scale": w13_scales.contiguous()}
        )
        self.layer_w13.transform()

        # GEMM2 (w2): [T * top_k, I] x [E, H, I]^T -> [T * top_k, H]
        self.layer_w2 = HummingLayer(
            shape_n=H,
            shape_k=I,
            num_experts=E,
            weight_config=dict(weight_cfg),
            input_config=dict(input_cfg),
            torch_dtype=dtype,
        ).to(w2_packed.device)
        self.layer_w2.load_from_tensors(
            {"weight": w2_packed.contiguous(), "weight_scale": w2_scales.contiguous()}
        )
        self.layer_w2.transform()

        # 与 vLLM HummingExpertsBase.init_humming_moe() 完全一致的启发式配置
        self.tuning_w13 = get_heuristics_config(
            layer_config=self.layer_w13.humming_config,
            use_f16_accum=False,
            use_batch_invariant=False,
            gemm_type=GemmType.INDEXED,
        )
        self.tuning_w2 = get_heuristics_config(
            layer_config=self.layer_w2.humming_config,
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

        print(
            "[Humming Baseline] Path=vLLM HummingIndexedExperts (GemmType.INDEXED) | "
            f"align={'vLLM CUDA' if self._vllm_align is not None else 'local Triton fallback'} | "
            "act=Humming CUDA process_input(binary_split+ex2_ftz_silu) | "
            f"reduce={'vLLM moe_fused_mul_sum' if self._vllm_mul_sum is not None else 'PyTorch fallback'}"
        )

    def get_block_m(self, T: int, top_k: int) -> tuple[int, int]:
        """返回 vLLM HummingIndexedExperts 在 valid_shape_m = T * top_k 下为 w13/w2 选定的 BLOCK_M。"""
        valid_shape_m = T * top_k
        return _pick_block_m(self.tuning_w13, valid_shape_m), _pick_block_m(self.tuning_w2, valid_shape_m)

    def align_block_size(self, topk_ids: torch.Tensor, block_size: int):
        if self._vllm_align is not None:
            sorted_ids, expert_ids, num_tokens_padded = self._vllm_align(
                topk_ids=topk_ids,
                block_size=block_size,
                num_experts=self.E,
            )
            return sorted_ids, expert_ids, num_tokens_padded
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
        return self.layer_w13(
            inputs=hidden,
            outputs=outputs,
            sorted_ids=sorted_ids,
            expert_ids=blk_eids,
            num_tokens_padded=n_pad,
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
        """与 vLLM HummingIndexedExperts.process_input('w2', activation=SILU) 一致的 Humming CUDA 激活算子。"""
        act, _, _ = self._may_process_input(
            self.layer_w2.humming_config,
            inputs=gate_up_out,
            outputs=outputs,
            layout="normal",
            activation_type="binary_split",
            activation_impl=_VLLM_SILU_AND_MUL_IMPL,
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
        return self.layer_w2(
            inputs=act,
            outputs=outputs,
            sorted_ids=sorted_ids,
            expert_ids=blk_eids,
            num_tokens_padded=n_pad,
            compute_config=self.compute_config_str,
            tuning_config=self.tuning_w2_str,
            top_k=1,
            valid_shape_m=valid_shape_m,
        )

    def forward_reduce(
        self,
        down_out: torch.Tensor,  # [T * top_k, H]
        topk_weights: torch.Tensor,  # [T, top_k]
        topk_ids: torch.Tensor,  # [T, top_k]
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T, top_k = topk_ids.shape
        H = down_out.size(-1)
        if output is None:
            output = torch.empty((T, H), dtype=down_out.dtype, device=down_out.device)
        if self._vllm_mul_sum is not None:
            self._vllm_mul_sum(
                inputs=down_out.view(T, top_k, H),
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                expert_map=None,
                outputs=output,
                num_valid_tokens=None,
            )
            return output
        return down_out.view(T, top_k, H).mul_(topk_weights.to(down_out.dtype).unsqueeze(-1)).sum(dim=1)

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

        with _nvtx_range("humming_align", nvtx):
            sorted_ids_1, blk_eids_1, n_pad_1 = self.align_block_size(topk_ids, bm1)

        cache1 = torch.empty((num_tasks, self.two_i), dtype=hidden.dtype, device=hidden.device)
        with _nvtx_range("humming_gemm1", nvtx):
            self.forward_gemm1(
                hidden,
                sorted_ids_1,
                blk_eids_1,
                n_pad_1,
                top_k=top_k,
                valid_shape_m=num_tasks,
                outputs=cache1,
            )

        act_buf = torch.empty((num_tasks, self.I), dtype=hidden.dtype, device=hidden.device)
        with _nvtx_range("humming_process_input_silu", nvtx):
            act = self.forward_activation(cache1, outputs=act_buf)

        if bm2 == bm1:
            sorted_ids_2, blk_eids_2, n_pad_2 = sorted_ids_1, blk_eids_1, n_pad_1
        else:
            with _nvtx_range("humming_align_2", nvtx):
                sorted_ids_2, blk_eids_2, n_pad_2 = self.align_block_size(topk_ids, bm2)

        down_out = torch.empty((num_tasks, H), dtype=hidden.dtype, device=hidden.device)
        with _nvtx_range("humming_gemm2", nvtx):
            self.forward_gemm2(
                act,
                sorted_ids_2,
                blk_eids_2,
                n_pad_2,
                valid_shape_m=num_tasks,
                outputs=down_out,
            )

        final_out = torch.empty((T, H), dtype=hidden.dtype, device=hidden.device)
        with _nvtx_range("humming_moe_fused_mul_sum", nvtx):
            return self.forward_reduce(down_out, topk_weights, topk_ids, output=final_out)
