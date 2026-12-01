"""Hopper SM90 inline PTX primitives for CuTe DSL W4A16 MoE kernels.

Note: Do not add ``from __future__ import annotations`` to this module; CuTe DSL
evaluates ``@dsl_user_op`` type annotations at decoration time.
"""

from cutlass import Constexpr
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import Float32, Int32, Int64, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op


@dsl_user_op
def ptx_unpack_pair_noshift(q_u32: Uint32, *, loc=None, ip=None) -> Uint32:
    """Unpack bits ``[3:0]`` and ``[19:16]`` into exact bf16x2 integers in ``[-8, 7]``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(q_u32).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b32 t, zp;
                mov.b32 zp, 0x43084308;
                lop3.b32 t, $1, 0x000F000F, 0x43004300, 0xEA;
                sub.bf16x2 $0, t, zp;
            }""",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ptx_unpack_pair_shr(q_u32: Uint32, shift: Constexpr[int], *, loc=None, ip=None) -> Uint32:
    """Right-shift by ``shift`` and unpack two INT4 nibbles into exact bf16x2 integers in ``[-8, 7]``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(q_u32).ir_value(loc=loc, ip=ip)],
            f"""{{
                .reg .b32 t, zp;
                mov.b32 zp, 0x43084308;
                shr.b32 t, $1, {int(shift)};
                lop3.b32 t, t, 0x000F000F, 0x43004300, 0xEA;
                sub.bf16x2 $0, t, zp;
            }}""",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def ptx_unpack_u32_to_4x_bf16x2(q_u32: Uint32) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Unpack 8 packed INT4 weights into the 4 bf16x2 registers ``(a0, a1, a2, a3)`` for ``wgmma.m64n8k16``.

    Group scales are applied in FP32 after accumulating each ``BK = group_size`` tile.
    """
    a0 = ptx_unpack_pair_noshift(q_u32)
    a2 = ptx_unpack_pair_shr(q_u32, 4)
    a1 = ptx_unpack_pair_shr(q_u32, 8)
    a3 = ptx_unpack_pair_shr(q_u32, 12)
    return a0, a1, a2, a3


@dsl_user_op
def ptx_cp_async_cg_16b_zero(
    smem_ptr,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """16B async G2S copy with L2 128B prefetch; zero-fills SMEM when ``src_bytes == 0``."""
    smem_addr = llvm.ptrtoint(T.i32(), smem_ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [
            smem_addr,
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ptx_fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    """GPU-scope acquire-release fence ordering cross-CTA L2 writes."""
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ptx_atom_add_acq_rel_s32(gmem_addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    """GPU-scope atomic int32 add with acquire-release semantics."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(gmem_addr).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ptx_ld_global_cg_f32(gmem_addr: Int64, *, loc=None, ip=None) -> Float32:
    """L1-bypassing L2 global load (``ld.global.cg.f32``) for cross-CTA partial readback."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ptx_st_global_cg_f32(gmem_addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    """L1-bypassing L2 global store (``st.global.cg.f32``) for scratchpad self-cleaning."""
    llvm.inline_asm(
        None,
        [
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ptx_st_global_cg_s32(gmem_addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    """L1-bypassing L2 global store (``st.global.cg.s32``) for counter self-cleaning."""
    llvm.inline_asm(
        None,
        [
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ptx_ptr_to_i64(ptr, *, loc=None, ip=None) -> Int64:
    """Cast a GMEM ``cute.Pointer`` to a 64-bit integer address."""
    return Int64(llvm.ptrtoint(T.i64(), ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def ptx_red_global_add_f32(gmem_addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    """Fire-and-forget GPU-scope L2 FP32 reduction (``red.relaxed.gpu.global.add.f32``)."""
    llvm.inline_asm(
        None,
        [
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.add.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ptx_fast_silu_mul_f32(gate: Float32, up: Float32, *, loc=None, ip=None) -> Float32:
    """Fast FP32 ``silu(gate) * up`` using ``ex2.approx.f32`` and ``rcp.approx.f32``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(gate).ir_value(loc=loc, ip=ip),
                Float32(up).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f32 neg_g, e, denom, inv, sig;
                mul.f32        neg_g, $1, 0fBFB8AA3B;
                ex2.approx.f32 e, neg_g;
                add.f32        denom, e, 0f3F800000;
                rcp.approx.f32 inv, denom;
                mul.f32        sig, $1, inv;
                mul.f32        $0, sig, $2;
            }""",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )
