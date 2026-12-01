import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

_REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _REPO_ROOT)

import torch
import torch.distributed as dist

import deep_gemm
import gc_moe
assert Path(gc_moe.__file__).resolve().is_relative_to(Path(_REPO_ROOT).resolve()), gc_moe.__file__
from deep_gemm.utils import per_token_cast_to_fp4, per_token_cast_to_fp8


DEFAULT_TOKENS_PER_RANK: List[int] = [
    1, 2, 4, 8, 16, 32, 64, 128, 256,
]
FP4_BLOCK = 32


def ref_moe_forward(
    x,
    topk_idx,
    topk_weights,
    w1_bf16_full,
    w2_bf16_full,
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    activation_alpha: float = 1.0,
) -> torch.Tensor:
    
    T, hidden = x.shape
    E, two_n, _ = w1_bf16_full.shape  # fusion gate and up
    intermediate_dim = two_n // 2
    
    out = torch.zeros((T, hidden), dtype=torch.float32, device=x.device)
    x_f = x.float()
    
    for e in range(E):
        sel = (topk_idx==e)
        
        if not bool(sel.any()):
            continue
        rows, slots = sel.nonzero(as_tuple=True)
        
        x_s = x_f[rows] # 选择了这个专家的token需要和对应的专家权重相乘
        w1_e = w1_bf16_full[e].float()
        w2_e = w2_bf16_full[e].float()
        
        l1 = x_s @ w1_e.T
        gate, up = l1[:intermediate_dim], l1[intermediate_dim:, ] # swiglu激活的两条分支拼在一起
        
        if activation_clamp is not None:
            gate = gate.clamp(max=activation_clamp)
            up = up.clamp(-activation_clamp, activation_clamp)
        if activation == "swiglu":
            silu_gate = gate * torch.sigmoid(gate)
            mid = silu_gate * up
        elif activation == "swiglu_oai":
            mid = gate * torch.sigmoid(activation_alpha * gate) * (up + 1)
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        
        l2 = mid @ w2_e.T
        wgts = topk_weights[rows, slots].float().unsqueeze(1)
        
        out.index_add_(0, rows, wgts * l2) # 把 wgts * l2 的每一行，按 rows 指定的行号，原地累加到 out 对应的行里
        
    return out.to(x.dtype)
        
        
        
    
    

