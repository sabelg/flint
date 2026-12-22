"""AArch64 lowering for a metered sum of read-only searches.

Named calls track adaptive search costs. Scopes need only result and fuel.
x0 is live linear memory, x1 the byte length or scoped trip limit,
x2 the fuel balance. x3..x7
hold the sum, remaining rows, record, inner base and adaptive score.
x9 is the optional reference, x12 and x13 hold comparison masks.
"""
from flint.wasm_jit.arm64 import Arm64Emitter
from flint.wasm_jit.arm64_search import LeafIR, Search
from flint.wasm_jit.arm64_reduction import Reduction
from flint.wasm_jit.arm64_row_math import RowValues
from flint.wasm_jit.arm64_row_predicate import PairSchedule, emit_pool
from flint.wasm_jit.arm64_sign import SignGuard, sign_guard
from flint.wasm_jit.exec_mem import RowLimits, WasmJitCompiledModule


def _addr(mut e: Arm64Emitter, dst: UInt32, offset: Int):
    if offset < 4096:
        e.add_x_imm(dst, 0, UInt32(offset))
    elif offset < (1 << 24):
        e.emit(0x91400000 | (UInt32(offset >> 12) << 10) | dst)
        if offset % 4096:
            e.add_x_imm(dst, dst, UInt32(offset % 4096))
    else:
        e.mov_imm32(dst, UInt32(offset))
        e.add_x(dst, 0, dst)


def _accumulate(mut e: Arm64Emitter, row: Reduction, result: Int, mut mismatches: List[Int]):
    if row.check >= 0:
        e.cmp_w_imm(9, UInt32(result))
        mismatches.append(e.b_cond(1))
    if result:
        e.emit(0x11000063 | (UInt32(result) << 10))  # ADD W3, W3, #result


def _last_pair(
    adaptive: Bool,
    mut e: Arm64Emitter, row: Reduction, s: Search, mut mismatches: List[Int],
):
    # X12 is the first rejection mask, X13 the union. Both are 0 or -1.
    # A rejection costs three score points vs success, plus one for lane 0.
    # The seven-instruction sentinel difference applies once, even if both
    # lanes reject. MSUB on a negative mask refunds the selected cost.
    if adaptive:
        e.add_x_imm(7, 7, UInt32(s.count))
        e.add_x(7, 7, 12)
        e.add_x(7, 7, 13)
        e.emit(0x8B0D04E7)  # ADD X7, X7, X13, LSL #1
    e.mov_imm32(15, UInt32(s.body_cost))
    e.msub_x(2, 12, 15, 2)
    # Union mask is 0 or -1. Its low three bits are the sentinel refund.
    e.emit(0x924009AF)  # AND X15, X13, #7
    e.add_x(2, 2, 15)
    # Select the guest's two i32 constants without branching on either
    # lane. Adjacent values need only the final ADD.
    var delta = s.success - s.failure
    if delta != 1:
        e.mov_imm32(15, UInt32(delta))
        e.mul_w(13, 13, 15)
    if s.success:
        e.emit(0x110001AD | (UInt32(s.success) << 10))  # ADD W13, W13, #success
    if row.check >= 0:
        e.cmp_w(9, 13)
        mismatches.append(e.b_cond(1))
    e.add_w(3, 3, 13)


def add_reduction(
    mut m: WasmJitCompiledModule, fi: Int, ir: LeafIR, start: Int, code_limit: Int,
) raises:
    var s = Search(ir, start)
    var g = sign_guard(s.op, s.lhs, s.rhs, s.bits, s.compare, s.left, s.right)
    if not g.valid or len(g.varying) != 1:
        raise Error("no single sufficient guard")
    var row = Reduction(ir, start, s)
    var e = Arm64Emitter(256)
    var scoped = _emit_loop(e, s, row, g, True)
    var offset = (len(m.code_bytes) + 63) & ~63
    var end = offset + 4*e.pc()
    if e.overflow or e.pc() > 2048 or end > code_limit:
        raise Error("row code budget")

    # Scopes never consume the adaptation bit. Avoid its dependency
    # chains when we can afford a dedicated loop. With a tight code
    # budget the original shared entry is still valid. Complete both
    # lowerings before publishing any offsets into the module.
    var lean = Arm64Emitter(256)
    var entry = _emit_loop(lean, s, row, g, False)
    var aligned = (end + 63) & ~63
    var use_lean = (not lean.overflow and aligned - offset + 4*lean.pc() <= 8192
                    and aligned + 4*lean.pc() <= code_limit)
    while len(m.code_bytes) < offset:
        m.code_bytes.append(0)
    m.code_bytes.extend(e.to_bytes())
    m.pair_offsets[fi] = offset
    if use_lean:
        while len(m.code_bytes) < aligned:
            m.code_bytes.append(0)
        scoped = (aligned - offset) // 4 + entry
        m.code_bytes.extend(lean.to_bytes())
    m.row_limits.append(RowLimits(fi, offset + 4*scoped, row.header+4, row.base,
                                  row.stride, row.fixed, row.per_row))


def _emit_loop(
    mut e: Arm64Emitter, s: Search, row: Reduction, g: SignGuard, adaptive: Bool,
) raises -> Int:
    var retry = List[Int]()
    var mismatches = List[Int]()
    var empty = -1
    var ready = -1
    if adaptive:
        # Named callers supply the original fuel and extent. Check the header
        # before reading, then prove the entire remaining region with widened
        # products. There are no guest effects before any retry branch.
        e.mov_imm32(8, UInt32(row.header + 4))
        e.cmp_x(1, 8)
        retry.append(e.b_cond(3))
        _addr(e, 6, row.header)
        e.emit(0xB94000C4)  # LDR W4, [X6]
        e.cmp_w_imm(4, 0)
        empty = e.b_cond(13)
        e.mov_imm32(12, UInt32(row.stride))
        e.mov_imm32(8, UInt32(row.base))
        e.emit(0x9B0C2089)  # MADD X9, X4, X12, X8
        e.cmp_x(9, 1)
        retry.append(e.b_cond(8))
        e.emit(0xD360FD28)  # LSR X8, X9, #32
        retry.append(e.cbnz_x(8))
        e.mov_imm32(14, UInt32(row.per_row))
        e.mov_imm32(15, UInt32(row.fixed))
        e.emit(0x9B0E3C8D)  # MADD X13, X4, X14, X15
        e.emit(0xEB0D0042)  # SUBS X2, X2, X13
        retry.append(e.b_cond(11))
        ready = e.b()

    # A binding proves the header, both constant ranges and a maximum
    # positive count once. Negative counts also retry (unsigned compare).
    var scoped = e.pc()
    if row.header % 4 == 0 and row.header < 16384:
        e.emit(0xB9400004 | (UInt32(row.header // 4) << 10))
    else:
        _addr(e, 6, row.header)
        e.emit(0xB94000C4)
    e.cmp_w(4, 1)
    retry.append(e.b_cond(8))
    var zero = e.cbz_w(4)
    e.mov_imm32(14, UInt32(row.per_row))
    e.msub_x(2, 4, 14, 2)
    if adaptive:
        e.patch_b_or_bl(ready, e.pc())
    # Form related addresses in parallel when they share a high part.
    # In particular, the first row can issue loads without waiting for
    # the final low adjustment of the search base.
    if row.base >> 12 == s.first_byte >> 12 and row.base < (1 << 24):
        var base = UInt32(0)
        if row.base >= 4096:
            _addr(e, 6, row.base & ~4095)
            base = 6
        e.add_x_imm(5, base, UInt32(row.base & 4095))
        if base == 0 or s.first_byte & 4095:
            e.add_x_imm(6, base, UInt32(s.first_byte & 4095))
    else:
        _addr(e, 6, s.first_byte)
        if row.base - s.first_byte < 4096:
            e.add_x_imm(5, 6, UInt32(row.base - s.first_byte))
        else:
            _addr(e, 5, row.base)
    e.mov_imm32(3, UInt32(row.initial))
    if adaptive:
        e.mov_imm32(7, 1)
    var again = e.pc()
    var values = RowValues(e, row, s, g)
    var groups = s.count // 2
    var starts = List[Int]()
    var misses = List[Int]()
    var pairs = List[PairSchedule](capacity=groups)
    for k in range(groups):
        starts.append(e.pc())
        var pair = PairSchedule(e, s, values, g.varying[0], 2 * k * s.stride)
        pair.emit_guard(e, values, g.varying[0])
        pairs.append(pair^)
        misses.append(e.b_cond(11))  # LT also catches unordered
    if adaptive:
        e.add_x_imm(7, 7, UInt32(s.count))
    _accumulate(e, row, s.success, mismatches)
    var advance = e.pc()
    _advance(e, row, again)
    var done = e.pc()
    _finish(e, adaptive)

    # Each guard miss has a direct continuation. The pair index is known
    # at compile time, including the unused suffix on an early exit.
    var rejected = List[Int]()
    for k in range(groups):
        e.patch_cond_or_cbz(misses[k], e.pc())
        pairs[k].emit_full(e, values, s)
        e.orr_x(13, 12, 13)
        if k + 1 == groups:
            _last_pair(adaptive, e, row, s, mismatches)
            # Fall through to the next iteration or return directly.
            # Avoid chaining two taken branches on the full predicate.
            _advance(e, row, again)
            _finish(e, adaptive)
        else:
            _ = e.cbz_x(13, starts[k+1] - e.pc())
            e.mov_imm32(15, UInt32(s.body_cost))
            e.msub_x(2, 12, 15, 2)
            e.add_x_imm(2, 2, UInt32((s.count - 2*k - 2) * s.body_cost + 7))
            if adaptive:
                e.add_x(7, 7, 12)
                if k == 0:
                    e.sub_x_imm(7, 7, 1)
                else:
                    e.add_x_imm(7, 7, UInt32(2*k - 1))
            rejected.append(e.b())
    if len(rejected):
        for j in rejected:
            e.patch_b_or_bl(j, e.pc())
        if row.check >= 0 and s.failure == 0:
            _ = e.cbz_w(9, advance - e.pc())  # Nonzero falls through to mismatch.
        else:
            _accumulate(e, row, s.failure, mismatches)
            _ = e.b(advance - e.pc())
    if row.check >= 0:
        for j in mismatches:
            e.patch_cond_or_cbz(j, e.pc())
        e.emit(0x9B0E0882)  # MADD X2, X4, X14, X2
        e.sub_x_imm(2, 2, UInt32(row.per_row - row.mismatch_refund))
        if row.mismatch == 0xFFFF_FFFF:
            e.emit(0x12800003)  # MOVN W3, #0
        else:
            e.mov_imm32(3, UInt32(row.mismatch))
        _ = e.b(done - e.pc())
    var empty_ok = -1
    if adaptive:
        e.patch_cond_or_cbz(empty, e.pc())
        e.subs_x_imm(2, 2, UInt32(row.empty))
        retry.append(e.b_cond(11))
        empty_ok = e.b()
    e.patch_cond_or_cbz(zero, e.pc())
    e.add_x_imm(2, 2, UInt32(row.fixed - row.empty))
    if adaptive:
        e.patch_b_or_bl(empty_ok, e.pc())
    e.mov_imm32(3, UInt32(row.empty_result))
    e.emit(0xAA028060)
    e.ret()
    for j in retry:
        e.patch_cond_or_cbz(j, e.pc())
    e.movz_x(0, 0x4000, 3)
    e.ret()
    emit_pool(e, pairs)
    return scoped


def _advance(mut e: Arm64Emitter, row: Reduction, again: Int):
    e.add_x_imm(5, 5, UInt32(row.stride))
    e.subs_x_imm(4, 4, 1)
    _ = e.b_cond(1, again - e.pc())


def _finish(mut e: Arm64Emitter, adaptive: Bool):
    e.emit(0xAA028060)  # ORR X0, X3, X2, LSL #32
    if adaptive:
        e.emit(0x924100E7)  # AND X7, X7, #1<<63
        e.emit(0xAA070000)  # ORR X0, X0, X7
    e.ret()
