# moe-opt

Hopper (SM90) W4A16 Fused Mixture-of-Experts kernels targeting `compressed-tensors` symmetric INT4 (`group_size=128`, BF16 activations) decode workloads (e.g. Qwen3.6-35B-A3B: `H=2048, I=512, E=256, top_k=8`).

## Architecture

```text
moe_opt/
├── __init__.py             # Unified API: prepare_w4a16_weights, fused_moe, fused_moe_ref
├── reference.py            # FP32 dequantization and reference MoE
├── ops/
│   ├── align.py            # O(N + E) 3-kernel moe_align_block_size
│   └── activation.py       # Fused silu_and_mul (split & interleaved layouts)
├── cute_backend/           # Primary Hopper SM90 CuTe DSL backend
│   ├── repack.py           # WGMMA m64n8k16 RS weight/scale repack & block-8 interleave
│   ├── ptx.py              # SM90 inline PTX (INT4->bf16x2, cp.async, L2 red, fast SiLU)
│   ├── kernel.py           # Warp-specialized Hybrid Stream-K WGMMA kernel
│   └── moe.py              # CUDA-Graph-safe launcher and self-cleaning L2 workspace
└── triton_backend/         # Portable Triton SM90 PTX backend
    ├── repack.py           # [E, K//2, N] uint8 weight repack & pair-interleave
    ├── gemm.py             # Autotuned Indexed-MoE GEMM with PTX bf16x2 dequantization
    └── moe.py              # Dynamic Split-K selection and end-to-end entrypoint
```

### CuTe SM90 Backend Highlights

- **Transposed WGMMA RS (`m64n8k16`, `BM=8`)**: Treats dequantized weights as RMEM Operand A (`M=64` along `N`) and gathered activations as SMEM Operand B (`N=8` along tokens), matching low-batch decode granularity.
- **FP32 Group Accumulator Scaling**: Unpacks 8 INT4 weights per thread into 4 exact `bf16x2` registers in 11 PTX instructions (`1.375 inst/weight`) and applies group scales once per `BK = 128 = group_size` in FP32.
- **Hardware-Derived Occupancy**: Computes `min_blocks_per_mp` and Hopper `setmaxnreg` budgets directly from SM90 register file (65536 regs/SM) and shared memory limits (`3 CTAs/SM`, `32/128` regs at `BN=128`).
- **Hybrid DP + Stream-K Schedule**: Full waves run data-parallel with strided assignment for cross-CTA L2 activation sharing; under-occupied grids and tail waves split across `K` using a lock-free, self-cleaning L2 scratchpad (zero memset during CUDA Graph replay).
- **Register-Only Block-8 SwiGLU & L2 Atomic Reduce**: GEMM1 fuses `silu(gate) * up` directly in WGMMA accumulator registers; GEMM2 fuses routed-weight multiplication and `top_k` summation via `red.relaxed.gpu.global.add.f32`.

## Usage

```python
from moe_opt import fused_moe, prepare_w4a16_weights

# Offline weight preparation (backend="cute" or "triton")
w13, w13_s, w2, w2_s = prepare_w4a16_weights(
    w13_packed, w13_scales, w2_packed, w2_scales,
    backend="cute", fuse_swiglu=True, group_size=128,
)

# Online inference
out = fused_moe(
    hidden, w13, w13_s, w2, w2_s, topk_weights, topk_ids,
    backend="cute", group_size=128, fuse_swiglu=True,
)
```

## Verification & Benchmarks

```bash
# CPU bit-exact layout, PTX unpack, and Block-8 SwiGLU test (no GPU required)
python3 test/test_cute_moe.py --cpu-only

# H100 CuTe SM90 accuracy & CUDA Graph benchmark vs SGLang + Humming
python3 test/test_cute_moe.py

# H100 Triton backend accuracy & decode benchmark
python3 test/test_triton_moe.py

# H100 Nsight Compute profiling
TOKENS="1 64" bash profile/run_ncu_compare.sh
```

### H100 80GB HBM3 SXM5 Results (Qwen3.6-35B-A3B, CUDA Graph E2E)

`H=2048, I=512, E=256, top_k=8, group_size=128`, accuracy vs FP32 reference: `cos = 0.999997` (SGLang+Humming: `cos = 0.999989`).

| `T` | Active Experts | HBM Roofline (us) | CuTe SM90 (us) | SGLang + Humming (us) | CuTe BW% | CuTe / SGLang+Hum |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 3.87 | **34.34** | 36.13 | 11.3% | **0.95x** |
| 2 | 16 | 7.75 | **39.22** | 40.87 | 19.8% | **0.96x** |
| 4 | 31 | 15.01 | **48.31** | 49.09 | 31.1% | **0.98x** |
| 8 | 52 | 25.18 | 65.00 | **63.61** | 38.7% | 1.02x |
| 16 | 103 | 49.87 | **95.85** | 101.21 | 52.0% | **0.95x** |
| 32 | 170 | 82.31 | **135.32** | 138.12 | 60.8% | **0.98x** |
| 64 | 225 | 108.94 | **164.87** | 171.86 | 66.1% | **0.96x** |
