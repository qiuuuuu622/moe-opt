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
├── cute_backend/           # Primary Hopper SM90 CuTe DSL W4A16 backend
│   ├── repack.py           # WGMMA m64n8k16 RS weight/scale repack & block-8 interleave
│   ├── ptx.py              # SM90 inline PTX (INT4->bf16x2, cp.async, L2 red, fast SiLU)
│   ├── kernel.py           # Warp-specialized Hybrid Stream-K WGMMA kernel
│   └── moe.py              # CUDA-Graph-safe launcher and self-cleaning L2 workspace
├── monomoe_backend/        # Universal Single-Kernel Persistent W4A16 MegaMoE (SM90a, T=1..64+)
│   ├── repack.py           # Shared WGMMA m64n8k16 weight/scale repack (bit-identical to cute)
│   ├── jit.py              # Standalone PyTorch C++/CUDA SM90a JIT builder
│   ├── moe.py              # Zero-memset self-cleaning persistent workspace & fused_moe API
│   └── csrc/               # Modular SM90a kernel: config/ptx/tma/schedule/align/pipeline/kernel
└── triton_backend/         # Portable Triton SM90 PTX W4A16 backend
    ├── repack.py           # [E, K//2, N] uint8 weight repack & pair-interleave
    ├── gemm.py             # Autotuned Indexed-MoE GEMM with PTX bf16x2 dequantization
    └── moe.py              # Dynamic Split-K selection and end-to-end entrypoint
```

### MonoMoE W4A16 Single-Kernel Backend Highlights

- **Motivation**: Even under CUDA Graph, a multi-kernel MoE layer (align × 4 + GEMM1 + zero-fill + GEMM2 + BF16 cast = 8 kernels) pays ~15–20 µs of inter-kernel launch/drain bubbles and auxiliary global-memory round-trips — dominating low-batch decode latency (`T = 1..8`) and still taxing `T = 16..64`.
- **4-Phase Persistent Cooperative Execution (1 Kernel Launch, `396` Co-Resident CTAs = `132 SMs × 3 CTAs/SM`)**:
  - **Prologue**: Per-CTA `launch_flip[bidx] & 1` parity double-buffering initializes 4-stage `mbarrier`s and resets `next_parity` scalar flags (`align_ready`, `up_done`, `down_done`) — zero host `cudaMemset` across CUDA Graph replays.
  - **Phase 1 (`align.cuh`)**: Block 0 performs $O(T \cdot k + E)$ histogram, 2-expert/thread 8-warp Blelloch prefix scan rounded to `BM=8` (`E <= 512`), sentinel fill, and task scatter inside SMEM (reusing GEMM SMEM via `union`), then publishes `active_m_blocks` via `align_ready[parity]`.
  - **Phase 2 (`pipeline.cuh`, GEMM1 + Block-8 SwiGLU)**: All 396 CTAs run Universal SM-law Hybrid DP + Stream-K with 3D TMA weights/scales, 16B `cp.async` `K_SW128` gather, 11-inst INT4→4×`bf16x2` RS WGMMA (`m64n8k16`), and lock-free per-warp `mbarrier_arrive` (`0 B` register spills, `80 regs/thr` via `setmaxnreg 32/128`), streaming SwiGLU output directly to L2 `temp_act` via `st.global.cg.u16`.
  - **Phase 2 → 3 Barrier**: One CTA-level `fence.acq_rel.gpu` + `atom_add(&up_done[parity], 1)` per CTA (396 total instead of thousands of per-tile fences/polls), keeping all 396 CTAs at full HBM3 TMA memory-level parallelism.
  - **Phase 3 (`pipeline.cuh`, GEMM2 + L2 Reduce)**: Reuses the exact same 4-stage ring buffer continuously (no `mbarrier_init`), multiplies routed `topk_weights`, and accumulates via `red.relaxed.gpu.global.add.f32` into L2 `down_partial_out`.
  - **Phase 4 (`megamoe_kernel.cuh`)**: Writeback CTAs wait for `down_done[parity] == grid_x`, stream `down_partial_out` → BF16 `out`, and zero `down_partial_out` in place via `ld/st.global.cg.f32`.
- **Tradeoffs & Scope**:
  - **Strengths**: 100% bit-identical repacked weights shared with `cute_backend`; zero external TVM-FFI/CUTLASS header dependencies; beats both `cute_backend` (`0.83x–0.97x`) and `SGLang + Humming` (`0.81x–0.93x`) across all `T = 1..64`.
  - **Constraints**: Targets Hopper SM90a (`sm_90a`), `E <= 512`, `fuse_swiglu=True`, and `H, I, group_size` multiples of `128`; requires physically co-resident grid (`grid_x` queried via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`).

### CuTe SM90 Backend Highlights

- **Transposed WGMMA RS (`m64n8k16`, `BM=8`)**: Treats dequantized weights as RMEM Operand A (`M=64` along `N`) and gathered activations as SMEM Operand B (`N=8` along tokens), matching low-batch decode granularity.
- **FP32 Group Accumulator Scaling**: Unpacks 8 INT4 weights per thread into 4 exact `bf16x2` registers in 11 PTX instructions (`1.375 inst/weight`) and applies group scales once per `BK = 128 = group_size` in FP32.
- **Hardware-Derived Occupancy**: Computes `min_blocks_per_mp` and Hopper `setmaxnreg` budgets directly from SM90 register file (65536 regs/SM) and shared memory limits (`3 CTAs/SM`, `32/128` regs at `BN=128`).
- **Hybrid DP + Stream-K Schedule**: Full waves run data-parallel with strided assignment for cross-CTA L2 activation sharing; under-occupied grids and tail waves split across `K` using a lock-free, self-cleaning L2 scratchpad (zero memset during CUDA Graph replay).
- **Register-Only Block-8 SwiGLU & L2 Atomic Reduce**: GEMM1 fuses `silu(gate) * up` directly in WGMMA accumulator registers; GEMM2 fuses routed-weight multiplication and `top_k` summation via `red.relaxed.gpu.global.add.f32`.

## Usage

```python
from moe_opt import fused_moe, prepare_w4a16_weights

# Offline weight preparation (backend="cute", "monomoe", or "triton")
# Note: "cute" and "monomoe" share the exact same repacked W4A16 tensors!
w13, w13_s, w2, w2_s = prepare_w4a16_weights(
    w13_packed, w13_scales, w2_packed, w2_scales,
    backend="monomoe", fuse_swiglu=True, group_size=128,
)

# Online inference
out = fused_moe(
    hidden, w13, w13_s, w2, w2_s, topk_weights, topk_ids,
    backend="monomoe", group_size=128, fuse_swiglu=True,
)
```

## Verification & Benchmarks

```bash
# CPU bit-exact layout, weight sharing, PTX unpack, align & Stream-K tests (no GPU required)
python3 test/test_monomoe.py --cpu-only
python3 test/test_cute_moe.py --cpu-only

# H100 MonoMoE W4A16 (1 kernel) vs CuTe SM90 vs SGLang + Humming (uniform or Zipf-skewed routing)
python3 test/test_monomoe.py
python3 test/test_monomoe.py --zipf-alpha 1.0
python3 test/test_monomoe.py --zipf-alpha 1.5

# H100 CuTe SM90 accuracy & CUDA Graph benchmark vs SGLang + Humming
python3 test/test_cute_moe.py

# H100 Triton backend accuracy & decode benchmark
python3 test/test_triton_moe.py

# H100 Nsight Compute profiling
TOKENS="1 64" bash profile/run_ncu_compare.sh
```

### H100 80GB HBM3 SXM5 Results (Qwen3.6-35B-A3B, CUDA Graph E2E)

`H=2048, I=512, E=256, top_k=8, group_size=128`, accuracy vs FP32 reference: `cos = 0.999997` (MonoMoE W4A16 single-kernel & CuTe SM90 share bit-identical repacked weights; 0 bytes stack spill, `396` co-resident CTAs = `132 SMs × 3 CTAs/SM`).

| `T` | Active Experts | HBM Roofline (us) | **MonoMoE W4A16 (1-Kernel)** | CuTe SM90 (us) | SGLang + Humming (us) | Mono / CuTe | Mono / SGL+Hum |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 3.87 | **31.17** | 37.55 | 38.35 | **0.83x** | **0.81x** |
| 2 | 16 | 7.75 | **36.81** | 41.46 | 42.53 | **0.89x** | **0.87x** |
| 4 | 31 | 15.01 | **45.53** | 51.97 | 49.97 | **0.88x** | **0.91x** |
| 8 | 52 | 25.18 | **63.59** | 68.24 | 65.60 | **0.93x** | **0.97x** |
| 16 | 103 | 49.87 | **93.62** | 100.79 | 105.84 | **0.93x** | **0.88x** |
| 32 | 170 | 82.31 | **133.32** | 141.65 | 144.81 | **0.94x** | **0.92x** |
| 64 | 225 | 108.94 | **165.96** | 171.81 | 178.58 | **0.97x** | **0.93x** |

#### Skewed / Hot-Expert Routing (Zipf `α = 1.0` & `α = 1.5`, CUDA Graph E2E)

Under realistic Zipfian hot-expert routing (`α = 1.0`, up to 56 tokens hitting a single expert at `T=64`), fewer active experts shrink total compute so eliminating multi-kernel launch/drain overhead yields even stronger speedups (`0.82x–0.94x` vs CuTe SM90 and `0.82x–0.96x` vs SGLang+Humming):

| Routing | `T` | ActE | MaxTok/E | Roofline (us) | **MonoMoE (1-K)** | CuTe SM90 (us) | SGLang + Humming (us) | Mono / CuTe | Mono / SGL+Hum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zipf `α=1.0` | 1 | 8 | 1 | 3.87 | **31.24** | 37.89 | 38.31 | **0.82x** | **0.82x** |
| Zipf `α=1.0` | 8 | 44 | 7 | 21.30 | **55.13** | 62.03 | 62.03 | **0.89x** | **0.89x** |
| Zipf `α=1.0` | 16 | 69 | 12 | 33.41 | **75.64** | 82.45 | 86.32 | **0.92x** | **0.88x** |
| Zipf `α=1.0` | 32 | 107 | 27 | 51.81 | **99.64** | 107.34 | 103.27 | **0.93x** | **0.96x** |
| Zipf `α=1.0` | 64 | 155 | 56 | 75.05 | **126.88** | 134.68 | 135.11 | **0.94x** | **0.94x** |
| Zipf `α=1.5` | 8 | 35 | 8 | 16.95 | **47.01** | 54.53 | 58.75 | **0.86x** | **0.80x** |
| Zipf `α=1.5` | 32 | 71 | 32 | 34.38 | **80.14** | 87.52 | 82.51 | **0.92x** | **0.97x** |
| Zipf `α=1.5` | 64 | 95 | 64 | 46.00 | **103.74** | 109.80 | **102.68** | **0.94x** | 1.01x |
