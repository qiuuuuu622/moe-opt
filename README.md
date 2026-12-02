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
- **4-Phase Persistent Cooperative Execution (1 Kernel Launch, `264` Co-Resident CTAs = `132 SMs × 2 CTAs/SM`)**:
  - **Prologue**: Per-CTA `launch_flip[bidx] & 1` parity double-buffering initializes 3-stage `mbarrier`s and resets `next_parity` scalar flags (`align_ready`, `up_done`, `down_done`) — zero host `cudaMemset` across CUDA Graph replays.
  - **Phase 1 (`align.cuh`)**: Block 0 performs $O(T \cdot k + E)$ histogram, 2-expert/thread 8-warp Blelloch prefix scan rounded to `BM=8` (`E <= 512`), sentinel fill, and task scatter inside SMEM (reusing GEMM SMEM via `union`), then publishes `active_m_blocks` via `align_ready[parity]`.
  - **Phase 2 (`pipeline.cuh`, GEMM1 + Block-8 SwiGLU)**: All 264 CTAs run Universal SM-law Hybrid DP + Stream-K (`BN=256`, `NUM_STAGES=3`, `57.0 KB` SMEM) with 3D TMA weights/scales, 16B `cp.async` `K_SW128` gather, 11-inst INT4→4×`bf16x2` RS WGMMA (`m64n8k16`), compile-time shape specialization (`<2048, 512, 8, 128>` fast path + generic fallback), and lock-free per-warp `mbarrier_arrive` (`0 B` register spills, `128 regs/thr` via `setmaxnreg 32/224`), streaming SwiGLU output directly to L2 `temp_act` via `st.global.cg.u16`.
  - **Phase 2 → 3 Barrier**: One CTA-level `fence.acq_rel.gpu` + `atom_add(&up_done[parity], 1)` per CTA (264 total instead of thousands of per-tile fences/polls), keeping all 264 CTAs at full HBM3 TMA memory-level parallelism.
  - **Phase 3 (`pipeline.cuh`, GEMM2 + L2 Reduce)**: Reuses the exact same 3-stage ring buffer continuously (no `mbarrier_init`), multiplies routed `topk_weights`, and accumulates via `red.relaxed.gpu.global.add.f32` into L2 `down_partial_out`.
  - **Phase 4 (`megamoe_kernel.cuh`)**: Writeback CTAs wait for `down_done[parity] == grid_x`, stream `down_partial_out` → BF16 `out`, and zero `down_partial_out` in place via `ld/st.global.cg.f32`.
- **Tradeoffs & Scope**:
  - **Strengths**: 100% bit-identical repacked weights shared with `cute_backend`; zero external TVM-FFI/CUTLASS header dependencies; beats both `cute_backend` (`0.83x–0.97x`) and `SGLang + Humming` (`0.81x–0.96x`) across all `T = 1..64` (Uniform and Zipf `α = 1.0 / 1.5`).
  - **Constraints**: Targets Hopper SM90a (`sm_90a`), `E <= 512`, `fuse_swiglu=True`, and `H, I, group_size` multiples of `128` (`N` multiples of `256`); requires physically co-resident grid (`grid_x` queried via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`).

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

### H100 80GB HBM3 SXM5 Results (Qwen3.6-35B-A3B, CUDA Graph E2E, 1980 MHz)

`H=2048, I=512, E=256, top_k=8, group_size=128`, accuracy vs FP32 reference: `cos = 0.999997` (MonoMoE W4A16 single-kernel & CuTe SM90 share bit-identical repacked weights; 0 bytes stack spill, `264` co-resident CTAs = `132 SMs × 2 CTAs/SM`, `BN=256, STAGES=3`, compile-time shape specialization).

| `T` | Active Experts | HBM Roofline (us) | **MonoMoE W4A16 (1-Kernel)** | CuTe SM90 (us) | SGLang + Humming (us) | Mono / CuTe | Mono / SGL+Hum |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 3.87 | **29.43** | 35.61 | 36.13 | **0.83x** | **0.81x** |
| 2 | 16 | 7.75 | **36.36** | 38.93 | 40.79 | **0.93x** | **0.89x** |
| 4 | 31 | 15.01 | **46.03** | 49.89 | 48.13 | **0.92x** | **0.96x** |
| 8 | 52 | 25.18 | **57.87** | 66.44 | 63.23 | **0.87x** | **0.92x** |
| 16 | 103 | 49.87 | **93.56** | 96.84 | 100.28 | **0.97x** | **0.93x** |
| 32 | 170 | 82.31 | **129.65** | 136.57 | 138.55 | **0.95x** | **0.94x** |
| 64 | 225 | 108.94 | **160.28** | 165.77 | 173.76 | **0.97x** | **0.92x** |

#### Skewed / Hot-Expert Routing (Zipf `α = 1.0` & `α = 1.5`, CUDA Graph E2E, 1980 MHz)

Under realistic Zipfian hot-expert routing (`α = 1.0`, up to 58 tokens hitting a single expert at `T=64`, and extreme `α = 1.5`, up to 64 tokens hitting a single expert), MonoMoE beats both CuTe SM90 (`0.83x–0.95x`) and SGLang + Humming (`0.80x–0.98x`) across the entire range:

| Routing | `T` | ActE | MaxTok/E | Roofline (us) | **MonoMoE (1-K)** | CuTe SM90 (us) | SGLang + Humming (us) | Mono / CuTe | Mono / SGL+Hum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zipf `α=1.0` | 1 | 8 | 1 | 3.87 | **29.23** | 35.32 | 36.38 | **0.83x** | **0.80x** |
| Zipf `α=1.0` | 8 | 43 | 5 | 20.82 | **52.42** | 58.70 | 58.52 | **0.89x** | **0.90x** |
| Zipf `α=1.0` | 16 | 60 | 15 | 29.05 | **62.20** | 72.78 | 69.37 | **0.85x** | **0.90x** |
| Zipf `α=1.0` | 32 | 110 | 27 | 53.26 | **98.45** | 103.74 | 100.94 | **0.95x** | **0.98x** |
| Zipf `α=1.0` | 64 | 146 | 58 | 70.69 | **120.78** | 127.40 | 125.30 | **0.95x** | **0.96x** |
| Zipf `α=1.5` | 8 | 31 | 8 | 15.01 | **46.16** | 49.78 | 54.41 | **0.93x** | **0.85x** |
| Zipf `α=1.5` | 32 | 68 | 32 | 32.92 | **72.70** | 81.07 | 77.86 | **0.90x** | **0.93x** |
| Zipf `α=1.5` | 64 | 91 | 64 | 44.06 | **88.55** | 102.92 | 95.80 | **0.86x** | **0.92x** |
