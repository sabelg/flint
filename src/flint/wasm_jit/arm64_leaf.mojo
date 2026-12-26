"""Optional no-frame entry points for pure, register-resident () -> i32 exports.

Use only AAPCS64 caller-saved registers. No Wasm calls, stack spills, stores,
mutable globals, tables or growth are eligible. All slow exits precede observable
effects and retry via the ordinary metered entry with the original budget.
"""
from flint.wasm_jit.arm64 import Arm64Emitter
from flint.wasm_jit.arm64_rows import add_reduction
from flint.wasm_jit.arm64_search import LeafIR, Search
from flint.wasm_jit.arm64_predicate import emit_broadcasts, emit_guard_prefix, emit_predicate
from flint.wasm_jit.arm64_sign import sign_guard
from flint.wasm_jit.exec_mem import WasmJitCompiledModule
from flint.wasm_jit.types import WASM_VT_F64, WASM_VT_I32, WasmJitModuleInput


# x0,x1,x11,x12 are integer temporaries. x2 records the balance of complete
# pairs versus early exits. x3..9 hold locals. x10..14 are scan scratch,
# x15..17 are memory base, byte limit and fuel. x18 is platform-reserved.
comptime _BASE: UInt32 = 15
comptime _SIZE: UInt32 = 16
comptime _GAS: UInt32 = 17
comptime _FP: UInt32 = 0xFFFF00FF
comptime _INT: UInt32 = 0x1803


def _first(mask: UInt32) raises -> UInt32:
    for i in range(32):
        if (mask >> UInt32(i)) & 1:
            return UInt32(i)
    raise Error("register pressure requires a frame")


@fieldwise_init
struct _Operand(Copyable, ImplicitlyCopyable, Movable):
    var reg: UInt32
    var fp: Bool


struct _Leaf(Movable):
    var e: Arm64Emitter
    var retry: List[Int]
    var regs: List[Int]
    var fp_pinned: UInt32
    var stack: List[_Operand]
    var checked: Int
    var checked_end: Int
    var paired: Bool
    var branch_cond: Int

    def __init__(out self, ir: LeafIR, start: Int, stop: Int, paired: Bool) raises:
        self.e = Arm64Emitter(128)
        self.retry = List[Int]()
        self.regs = List[Int](length=len(ir.kinds), fill=-1)
        self.fp_pinned = 0
        self.stack = List[_Operand]()
        self.checked = -1
        self.checked_end = 0
        self.paired = paired
        self.branch_cond = -1
        var needed = UInt64(0)
        for i in range(len(ir.ins)):
            var q = ir.ins[i]
            if i == start:
                needed |= ir.live[i] | ir.live[stop]
                needed |= UInt64(1) << UInt64(ir.ins[i + 1].arg)
            if i < start or i >= stop:
                if q.op >= 0x20 and q.op <= 0x22:
                    needed |= UInt64(1) << UInt64(q.arg)
        var next_int = 3
        for i in range(len(ir.kinds)):
            if ((needed >> UInt64(i)) & 1) == 0:
                continue
            if ir.kinds[i] == WASM_VT_F64:
                var reg = _first(_FP & ~self.fp_pinned)
                self.fp_pinned |= UInt32(1) << reg
                self.regs[i] = Int(reg)
                if (ir.live[0] >> UInt64(i)) & 1:
                    self.e.fmov_d_from_x(reg, 31)
            else:
                if next_int > 9:
                    raise Error("too many live integers")
                self.regs[i] = next_int
                if (ir.live[0] >> UInt64(i)) & 1:
                    self.e.mov_w(UInt32(next_int), 31)
                next_int += 1
        self.e.mov_x(_BASE, 0)
        self.e.mov_x(_SIZE, 1)
        self.e.mov_x(_GAS, 2)
        if paired:
            # +2 per complete pair, -2 or -1 for a rejection in the first
            # or second lane. One isolated second-lane exit is neutral.
            self.e.mov_imm32(2, 1)

    def charge(mut self, cost: Int) raises:
        if cost < 1 or cost > 4095:
            raise Error("oversize fuel span")
        self.e.subs_x_imm(_GAS, _GAS, UInt32(cost))
        self.retry.append(self.e.b_cond(11))  # LT

    def pop(mut self, fp: Bool) raises -> UInt32:
        if not len(self.stack):
            raise Error("bad stack")
        var t = self.stack.pop()
        if fp != t.fp:
            raise Error("bad operand type")
        return t.reg

    def dest(self, ir: LeafIR, i: Int, fp: Bool) raises -> UInt32:
        # Fold the following set/tee directly into a producer where the
        # previous value is not still referenced deeper on the operand stack.
        var free = (_FP & ~self.fp_pinned) if fp else _INT
        if i + 1 < len(ir.ins):
            var q = ir.ins[i + 1]
            if (q.op == 0x21 or q.op == 0x22) and (ir.kinds[q.arg] == WASM_VT_F64) == fp:
                if self.regs[q.arg] >= 0:
                    free = UInt32(1) << UInt32(self.regs[q.arg])
        for t in self.stack:
            if t.fp == fp:
                free &= ~(UInt32(1) << t.reg)
        return _first(free)

    def load(mut self, ir: LeafIR, i: Int) raises:
        var q = ir.ins[i]
        var fp = q.op == 0x2B
        var width = 8 if fp else 4
        var addr = self.pop(False)
        var dest = self.dest(ir, i, fp)
        if q.arg % width or q.arg // width > 4095:
            raise Error("unencodable load displacement")
        if i > 0 and ir.ins[i - 1].op == 0x41 and ir.ins[i - 1].arg == 0:
            _ = self.e.words.pop()
            self.e.mov_imm32(14, UInt32(q.arg + width))
            self.e.cmp_x(14, _SIZE)
            self.retry.append(self.e.b_cond(8))
            var word = UInt32(0xFD400000) if fp else UInt32(0xB9400000)
            self.e.emit(word | (UInt32(q.arg // width) << 10) | (_BASE << 5) | dest)
            self.stack.append(_Operand(dest, fp))
            return
        var base = -1
        if i > 0 and ir.ins[i - 1].op == 0x20:
            base = ir.ins[i - 1].arg
        if base < 0 or self.checked != base or self.checked_end < q.arg + width:
            var hi = q.arg + width
            if base >= 0:
                # One proof for a straight-line read group. On failure the
                # standard entry finds the first fault and its precise fuel.
                for k in range(i + 1, min(i + 128, len(ir.ins))):
                    var next = ir.ins[k]
                    if next.op < 0x20 or (
                        (next.op == 0x21 or next.op == 0x22) and next.arg == base
                    ):
                        break
                    if (
                        (next.op == 0x2B or next.op == 0x28)
                        and ir.ins[k - 1].op == 0x20
                        and ir.ins[k - 1].arg == base
                    ):
                        hi = max(hi, next.arg + (8 if next.op == 0x2B else 4))
            if hi > 0xFFFF_FFFF:
                raise Error("wide displacement")
            if hi < 4096:
                self.e.add_x_imm(14, addr, UInt32(hi))
            else:
                self.e.mov_imm32(14, UInt32(hi))
                self.e.add_x(14, addr, 14)
            self.e.cmp_x(14, _SIZE)
            self.retry.append(self.e.b_cond(8))  # HI
            self.e.add_x(13, _BASE, addr)
            self.checked = base
            self.checked_end = hi
        var opcode = UInt32(0xFD400000) if fp else UInt32(0xB9400000)
        self.e.emit(opcode | (UInt32(q.arg // width) << 10) | (UInt32(13) << 5) | dest)
        self.stack.append(_Operand(dest, fp))

    def scalar(mut self, ir: LeafIR, i: Int) raises:
        var q = ir.ins[i]
        var op = q.op
        if op >= 0x20 and op <= 0x22:
            var fp = ir.kinds[q.arg] == WASM_VT_F64
            var reg = UInt32(self.regs[q.arg])
            if op != 0x20:
                var src = self.pop(fp)
                if src != reg:
                    for t in self.stack:
                        if t.fp == fp and t.reg == reg:
                            raise Error("live copy of overwritten local")
                    if fp:
                        self.e.fp_un(0x1E204000, True, reg, src)
                    else:
                        self.e.mov_w(reg, src)
                if q.arg == self.checked:
                    self.checked = -1
            if op != 0x21:
                self.stack.append(_Operand(reg, fp))
        elif op == 0x28 or op == 0x2B:
            self.load(ir, i)
        elif op == 0x41 or op == 0x44:
            var fp = op == 0x44
            var dst = self.dest(ir, i, fp)
            if fp:
                self.e.mov_imm64(14, q.bits)
                self.e.fmov_d_from_x(dst, 14)
            else:
                self.e.mov_imm32(dst, UInt32(q.arg))
            self.stack.append(_Operand(dst, fp))
        elif op == 0xFC:
            var src = self.pop(True)
            var dst = self.dest(ir, i, False)
            if q.arg == 2:
                self.e.fcvtzs(False, True, dst, src)
            else:
                self.e.fcvtzu(False, True, dst, src)
            self.stack.append(_Operand(dst, False))
        elif op == 0x99 or op == 0x9A:
            var src = self.pop(True)
            var dst = self.dest(ir, i, True)
            self.e.fp_un(UInt32(0x1E20C000 if op == 0x99 else 0x1E214000), True, dst, src)
            self.stack.append(_Operand(dst, True))
        elif op >= 0xA0 and op <= 0xA2:
            var b = self.pop(True)
            var a = self.pop(True)
            var dst = self.dest(ir, i, True)
            var opcode = UInt32(
                0x1E202800 if op == 0xA0 else (0x1E203800 if op == 0xA1 else 0x1E200800)
            )
            self.e.fp_bin(opcode, True, dst, a, b)
            self.stack.append(_Operand(dst, True))
        elif op >= 0x6A and op <= 0x6C:
            var b = self.pop(False)
            var a = self.pop(False)
            var dst = self.dest(ir, i, False)
            if op != 0x6C and ir.ins[i - 1].op == 0x41 and ir.ins[i - 1].arg < 4096:
                _ = self.e.words.pop()  # preceding MOVZ of a single-use immediate
                var word = UInt32(0x11000000 if op == 0x6A else 0x51000000)
                self.e.emit(word | (UInt32(ir.ins[i - 1].arg) << 10) | (a << 5) | dst)
            elif op == 0x6A:
                self.e.add_w(dst, a, b)
            elif op == 0x6B:
                self.e.sub_w(dst, a, b)
            else:
                self.e.mul_w(dst, a, b)
            self.stack.append(_Operand(dst, False))
        else:
            var cond: UInt32 = 0
            if op == 0x45:
                var src = self.pop(False)
                self.e.cmp_w_imm(src, 0)
            elif op >= 0x46 and op <= 0x4F:
                var b = self.pop(False)
                var a = self.pop(False)
                if ir.ins[i - 1].op == 0x41 and ir.ins[i - 1].arg < 4096:
                    _ = self.e.words.pop()
                    self.e.cmp_w_imm(a, UInt32(ir.ins[i - 1].arg))
                else:
                    self.e.cmp_w(a, b)
                var cc: List[UInt32] = [0, 1, 11, 3, 12, 8, 13, 9, 10, 2]
                cond = cc[op - 0x46]
            elif op == 0x63 or op == 0x64:
                var b = self.pop(True)
                var a = self.pop(True)
                self.e.fcmp(True, a, b)
                cond = UInt32(4 if op == 0x63 else 12)
            else:
                raise Error("unsupported scalar operation")
            var dst = self.dest(ir, i, False)
            if i + 1 < len(ir.ins) and ir.ins[i + 1].op == 0x0D:
                self.branch_cond = Int(cond)
            else:
                self.e.cset_w(dst, cond)
            self.stack.append(_Operand(dst, False))

    def scan(mut self, ir: LeafIR, i: Int, s: Search) raises:
        self.checked = -1
        var iteration_guard = sign_guard(s.op, s.lhs, s.rhs, s.bits, s.compare, s.left, s.right)
        var occupied = UInt32(0)
        for k in range(len(ir.kinds)):
            if ir.kinds[k] == WASM_VT_F64 and (ir.live[i] >> UInt64(k)) & 1:
                occupied |= UInt32(1) << UInt32(self.regs[k])
        # A bounded, read-only scan can reserve its complete budget once.
        # Refund the exact untaken suffix on either early exit. If the
        # reservation fails the ordinary entry sees the original budget.
        var lanes = 2 if self.paired else 1
        var tail = s.count % lanes
        var worst = 4 + s.body_cost * s.count + 11
        var reserve = worst <= 4095
        self.charge(worst if reserve else 4)
        self.e.mov_imm64(14, UInt64(s.last_byte))
        self.e.cmp_x(14, _SIZE)
        self.retry.append(self.e.b_cond(8))
        self.e.mov_imm32(11, UInt32(s.first_byte))
        self.e.add_x(11, _BASE, 11)
        var broadcasts = UInt32(0)
        if self.paired and iteration_guard.valid:
            if len(iteration_guard.invariant):
                # FMIN propagates NaN. GE also rejects unordered inputs.
                var r = UInt32(self.regs[Int(s.bits[iteration_guard.invariant[0]])])
                for j in range(1, len(iteration_guard.invariant)):
                    var next = UInt32(self.regs[Int(s.bits[iteration_guard.invariant[j]])])
                    var tmp = _first(_FP & ~occupied)
                    self.e.fp_bin(0x1E205800, True, tmp, r, next)
                    r = tmp
                self.e.emit(UInt32(0x1E602008) | (r << 5))  # fcmp Dn, #0.0
                self.e.cset_w(12, 10)
            broadcasts = emit_broadcasts(self.e, s.op, s.lhs, s.rhs, s.bits, self.regs, iteration_guard)
        var reuse = List[Int]()
        var fast_success = -1
        if (
            self.paired
            and reserve
            and s.invert
            and not tail
            and iteration_guard.valid
            and len(iteration_guard.varying) == 1
            and 4 <= s.count <= 8
            and len(s.op) >= 16
        ):
            fast_success = emit_guard_prefix(
                self.e,
                s.op,
                s.lhs,
                s.rhs,
                s.bits,
                self.regs,
                occupied,
                s.stride,
                iteration_guard,
                broadcasts,
                s.count // lanes,
                reuse,
            )
        else:
            self.e.mov_imm32(10, UInt32(s.count // lanes))
        var again = self.e.pc()
        if not reserve:
            self.charge(s.body_cost)
        emit_predicate(
            self.e,
            s.op,
            s.lhs,
            s.rhs,
            s.bits,
            s.compare,
            s.left,
            s.right,
            self.regs,
            occupied,
            s.stride,
            self.paired,
            iteration_guard,
            broadcasts,
            reuse,
        )
        var first_exit = self.e.cbnz_x(13) if s.invert else self.e.cbz_x(13)
        var second_exit = -1
        if self.paired:
            if not reserve:
                self.charge(s.body_cost)
            second_exit = self.e.cbnz_x(14) if s.invert else self.e.cbz_x(14)
            self.e.add_x_imm(2, 2, 2)
        self.e.add_x_imm(11, 11, UInt32(s.stride * lanes))
        self.e.subs_x_imm(10, 10, 1)
        _ = self.e.b_cond(1, again - self.e.pc())
        var tail_exit = -1
        if tail:
            if not reserve:
                self.charge(s.body_cost)
            emit_predicate(
                self.e,
                s.op,
                s.lhs,
                s.rhs,
                s.bits,
                s.compare,
                s.left,
                s.right,
                self.regs,
                occupied,
                s.stride,
                False,
                iteration_guard,
            )
            tail_exit = self.e.cbnz_x(13) if s.invert else self.e.cbz_x(13)
        # The sentinel executes the untaken header branch and the explicit
        # constant/set/br arm. Early exit executes end/constant/set/end.
        if not reserve:
            self.charge(11)
        if fast_success >= 0:
            self.e.patch_b_or_bl(fast_success, self.e.pc())
        var result = UInt32(self.regs[s.iv])
        self.e.mov_imm32(result, UInt32(s.success))
        var done = self.e.b(0)
        self.e.patch_cond_or_cbz(first_exit, self.e.pc())
        if self.paired:
            self.e.sub_x_imm(2, 2, 1)
            if reserve:
                self.e.add_x_imm(_GAS, _GAS, UInt32(s.body_cost))
            self.e.patch_cond_or_cbz(second_exit, self.e.pc())
            self.e.sub_x_imm(2, 2, 1)
        if reserve:
            # x10 includes the current group. The first lane of a pair has
            # already received its extra refund. A scalar tail has no groups.
            self.e.mov_imm32(14, UInt32(lanes * s.body_cost))
            self.e.emit(0x9B0E4540 | _GAS)  # madd x17, x10, x14, x17
            self.e.sub_x_imm(_GAS, _GAS, UInt32((lanes - tail) * s.body_cost))
        if tail_exit >= 0:
            self.e.patch_cond_or_cbz(tail_exit, self.e.pc())
        if reserve:
            self.e.add_x_imm(_GAS, _GAS, 7)  # 11 sentinel ops minus four exit ops
        else:
            self.charge(4)
        self.e.mov_imm32(result, UInt32(s.failure))
        self.e.patch_b_or_bl(done, self.e.pc())

    def finish(mut self, ir: LeafIR, start: Int) raises:
        var n = len(ir.ins)
        var addr = List[Int](length=n, fill=-1)
        var patches = List[Tuple[Int, Int, Bool]]()
        var i = 0
        var new_span = True
        while i < n:
            addr[i] = self.e.pc()
            if i == start:
                if len(self.stack):
                    raise Error("nonempty scan entry")
                var s = Search(ir, i)
                self.scan(ir, i, s)
                i = s.end
                new_span = True
                continue
            var q = ir.ins[i]
            if new_span:
                self.checked = -1
                var end = i
                while end < n and end != start:
                    end += 1
                    if ir.ins[end - 1].op < 0x20 and ir.ins[end - 1].op != 2:
                        break
                self.charge(end - i)
                new_span = False
            if q.op < 0x20:
                new_span = q.op != 2
                if q.op == 0x0C:
                    patches.append((self.e.b(0), q.target, False))
                    if i + 1 >= n or ir.ins[i + 1].op != 0x0B:
                        raise Error("unreachable suffix")
                elif q.op == 0x0D:
                    var test = self.pop(False)
                    if self.branch_cond >= 0:
                        patches.append((self.e.b_cond(UInt32(self.branch_cond)), q.target, True))
                        self.branch_cond = -1
                    else:
                        patches.append((self.e.cbnz_w(test), q.target, True))
                if i != n - 1 and len(self.stack):
                    raise Error("stack value crosses a control edge")
            else:
                self.scalar(ir, i)
            i += 1
        if len(self.stack) != 1:
            raise Error("expected one i32")
        var out = self.pop(False)
        for patch in patches:
            var target = addr[patch[1]]
            if target < 0:
                raise Error("unresolved leaf branch")
            if patch[2]:
                self.e.patch_cond_or_cbz(patch[0], target)
            else:
                self.e.patch_b_or_bl(patch[0], target)
        # Bits 0..31 result, 32..55 fuel left, 62 retry, 63 sample bias.
        self.e.emit(UInt32(0xAA008000) | (_GAS << 16) | (out << 5))
        if self.paired:
            self.e.emit(0x92410042)  # and x2, x2, #0x8000000000000000
            self.e.emit(0xAA020000)  # orr x0, x0, x2
        self.e.ret()
        for fixup in self.retry:
            self.e.patch_cond_or_cbz(fixup, self.e.pc())
        self.e.movz_x(0, 0x4000, 3)
        self.e.ret()
        if self.e.overflow or self.e.pc() > 8192:
            raise Error("leaf code size budget")


def _append(mut m: WasmJitCompiledModule, mut entry: _Leaf) -> Int:
    while len(m.code_bytes) % 16:
        m.code_bytes.append(0)
    var start = len(m.code_bytes)
    m.code_bytes.extend(entry.e.to_bytes())
    return start


def add_leaf_entries(mut m: WasmJitCompiledModule, mod: WasmJitModuleInput):
    """Append optional alternate targets before W^X sealing. Refuse on any miss."""
    if not m.valid or len(mod.import_type_indices) or mod.n_globals or mod.has_table:
        return
    var n = len(mod.functions)
    m.leaf_offsets = List[Int](length=n, fill=-1)
    m.pair_offsets = List[Int](length=n, fill=-1)
    m.pair_cooldown = List[UInt8](length=n, fill=0)
    # Keep optional copies bounded even in modules with many tiny helpers.
    # Any remaining functions still have their ordinary metered entries.
    var code_limit = len(m.code_bytes) + (1 << 20)
    for fi in range(n):
        if len(m.code_bytes) >= code_limit:
            break
        if not m.is_func_compiled(fi):
            continue
        ref f = mod.functions[fi]
        ref sig = mod.types[f.type_idx]
        if len(sig.params) or len(sig.results) != 1 or sig.results[0] != WASM_VT_I32:
            continue
        try:
            var ir = LeafIR(f.code, f.local_types)
            var start = -1
            var stop = -1
            for i in range(len(ir.ins) - 16):
                if ir.ins[i].op == 0x41 and ir.ins[i + 2].op == 2 and ir.ins[i + 3].op == 3:
                    try:
                        var s = Search(ir, i)
                        start = i
                        stop = s.end
                        break
                    except:
                        continue
            var single = _Leaf(ir, start, stop, False)
            single.finish(ir, start)
            if len(m.code_bytes) + 15 + 4 * single.e.pc() > code_limit:
                break
            var offset = _append(m, single)
            m.leaf_offsets[fi] = offset
            if start >= 0:
                try:
                    add_reduction(m, fi, ir, start, code_limit)
                    continue
                except:
                    pass
                var pair = _Leaf(ir, start, stop, True)
                pair.finish(ir, start)
                if len(m.code_bytes) + 15 + 4 * pair.e.pc() > code_limit:
                    break
                var paired_offset = _append(m, pair)
                m.pair_offsets[fi] = paired_offset
        except:
            continue
