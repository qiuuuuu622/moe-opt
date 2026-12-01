import torch
import triton
import triton.language as tl


@triton.jit
def silu_and_mul_kernel(
    x_ptr,
    y_ptr,
    I,
    stride_xm,
    stride_ym,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,       # I % BLOCK_N == 0 时去掉全部 mask
    INTERLEAVED: tl.constexpr,  # True: [g0, u0, g1, u1, ...]; False: [g0..g_{I-1}, u0..u_{I-1}]
):
    row = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    out_ptrs = y_ptr + row * stride_ym + cols

    if INTERLEAVED:
        pair_cols = pid_n * (2 * BLOCK_N) + tl.arange(0, 2 * BLOCK_N)
        pair_ptrs = x_ptr + row * stride_xm + pair_cols
        if EVEN_N:
            pair = tl.load(pair_ptrs, eviction_policy="evict_first")
        else:
            pair = tl.load(pair_ptrs, mask=pair_cols < 2 * I, other=0.0, eviction_policy="evict_first")
        gate, up = tl.split(tl.reshape(pair, (BLOCK_N, 2)))
    else:
        gate_ptrs = x_ptr + row * stride_xm + cols
        up_ptrs = gate_ptrs + I
        if EVEN_N:
            gate = tl.load(gate_ptrs, eviction_policy="evict_first")
            up = tl.load(up_ptrs, eviction_policy="evict_first")
        else:
            mask = cols < I
            gate = tl.load(gate_ptrs, mask=mask, other=0.0, eviction_policy="evict_first")
            up = tl.load(up_ptrs, mask=mask, other=0.0, eviction_policy="evict_first")

    gate = gate.to(tl.float32)
    up = up.to(tl.float32)
    out = (gate * up / (1.0 + tl.exp(-gate))).to(y_ptr.dtype.element_ty)   # silu(g) * u

    if EVEN_N:
        tl.store(out_ptrs, out)
    else:
        tl.store(out_ptrs, out, mask=cols < I)


def silu_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    interleaved: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    assert x.is_cuda and x.stride(-1) == 1 and x.shape[-1] % 2 == 0
    x2d = x.reshape(-1, x.shape[-1])
    num_rows, two_i = x2d.shape
    I = two_i // 2
    if out is None:
        out = torch.empty((num_rows, I), dtype=out_dtype or x.dtype, device=x.device)
    if num_rows == 0:
        return out.view(*x.shape[:-1], I)

    # 每线程 16B：BLOCK_N / num_warps / 32 * elem_size == 16
    vec = max(1, 16 // x.element_size())
    BLOCK_N = min(1024, triton.next_power_of_2(I))
    # decode 小 batch：CTA 太少时缩小块，让更多 SM 参与
    num_sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    while BLOCK_N > 256 and num_rows * triton.cdiv(I, BLOCK_N) < 2 * num_sms:
        BLOCK_N //= 2
    num_warps = max(1, min(8, BLOCK_N // (32 * vec)))

    grid = (num_rows, triton.cdiv(I, BLOCK_N))
    silu_and_mul_kernel[grid](
        x2d, out, I, x2d.stride(0), out.stride(0),
        BLOCK_N=BLOCK_N, EVEN_N=(I % BLOCK_N == 0), INTERLEAVED=interleaved, num_warps=num_warps,
    )
    return out.view(*x.shape[:-1], I)