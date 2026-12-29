"""Lower a pure, already bounds-checked f64 expression DAG to one or two lanes.

x11 addresses the first record. Neither loads nor arithmetic may trap. The
caller proves both paths leave all expression temporaries dead, preserves
the original control and fuel order and abandons the region on any error.
"""
from flint.wasm_jit.arm64 import Arm64Emitter, COND_GE, COND_LT, _float_condition
from flint.wasm_jit.arm64_neon import _binary, _unary
from flint.wasm_jit.arm64_sign import SignGuard


@fieldwise_init
struct _Node(Copyable, ImplicitlyCopyable, Movable):
    var code: Int
    var a: Int
    var b: Int
    var bits: UInt64
    var local_reg: Int
    var demand: Int
    var uses: Int
    var cached: Int


def _mask(r: UInt32) -> UInt32:
    return UInt32(1) << r


def _address(mut e: Arm64Emitter, off: Int):
    if off < 4096:
        e.add_x_imm(0, 11, UInt32(off))
    else:
        e.mov_imm64(0, UInt64(off))
        e.add_x(0, 11, 0)


struct _Tree(Movable):
    var nodes: List[_Node]
    var owner: Array[Int, 32]
    var allowed: UInt32
    var broadcasts: UInt32
    var stride: Int
    var paired: Bool
    var limit: Int

    def __init__(
        out self,
        op: List[Int],
        lhs: List[Int],
        rhs: List[Int],
        bits: List[UInt64],
        locals: List[Int],
        occupied: UInt32,
        stride: Int,
        paired: Bool,
        start: Int,
        broadcasts: UInt32,
    ) raises:
        var n = len(op)
        if (
            n == 0
            or n > 256
            or n != len(lhs)
            or n != len(rhs)
            or n != len(bits)
            or (paired and (stride <= 0 or stride > 0xFFFF_FFFF))
        ):
            raise Error("Invalid f64 predicate graph")
        self.nodes = List[_Node](capacity=n)
        self.owner = Array[Int, 32](fill=-1)
        self.allowed = ~occupied & 0xFFFF_00FF
        self.broadcasts = broadcasts & occupied if paired else UInt32(0)
        self.stride = stride
        self.paired = paired
        self.limit = start + 1024
        for i in range(n):
            var code = op[i]
            var a = lhs[i]
            var b = rhs[i]
            var reg = -1
            var demand = 1
            if code == 0x20 or code == 0x2B or code == 0x44:
                if a != -1 or b != -1:
                    raise Error("Invalid f64 predicate leaf")
                if code == 0x20:
                    if bits[i] >= UInt64(len(locals)):
                        raise Error("Bad f64 predicate local index")
                    reg = locals[Int(bits[i])]
                    if reg < 0 or reg >= 32 or (occupied & _mask(UInt32(reg))) == 0:
                        raise Error("Missing pinned f64 predicate local")
                    if not paired or (self.broadcasts & _mask(UInt32(reg))) != 0:
                        demand = 0
                elif code == 0x2B and bits[i] > 0xFFFF_FFFF:
                    raise Error("Invalid f64 predicate load offset")
            elif code == 0x99 or code == 0x9A or code == 0x9F:
                if a < 0 or a >= i or b != -1:
                    raise Error("Invalid f64 predicate unary input")
                demand = max(1, self.nodes[a].demand)
                self.nodes[a].uses += 1
            elif code >= 0xA0 and code <= 0xA3:
                if a < 0 or b < 0 or a >= i or b >= i:
                    raise Error("Invalid f64 predicate binary inputs")
                # Comparison-only tree. Swapping the two factors preserves
                # the finite result, zero sign, infinity and unordered cases.
                # No NaN result bits can escape this tree.
                if paired and code == 0xA2 and self.nodes[a].code == 0x20 and self.nodes[b].code != 0x20:
                    var old = a
                    a = b
                    b = old
                var da = self.nodes[a].demand
                var db = self.nodes[b].demand
                if paired and code == 0xA2 and self.nodes[b].code == 0x20:
                    db = 0
                demand = max(1, max(da, db) + Int(da == db and a != b))
                self.nodes[a].uses += 1
                self.nodes[b].uses += 1
            else:
                raise Error("Unsupported f64 predicate operation")
            self.nodes.append(_Node(code, a, b, bits[i], reg, demand, 0, -1))

    def forget(mut self, r: Int):
        var prev = self.owner[r]
        if prev >= 0:
            self.nodes[prev].cached = -1
            self.owner[r] = -1

    def cache(mut self, i: Int, r: UInt32):
        self.owner[Int(r)] = i
        self.nodes[i].cached = Int(r)

    def take(mut self, hold: UInt32) raises -> UInt32:
        # A held result is an operand of a pending ancestor. All other
        # cached nodes are safe to recompute from the immutable leaves.
        var candidates = self.allowed & ~hold
        var chosen = -1
        var best = 1000
        for r in range(32):
            if (candidates & _mask(UInt32(r))) == 0:
                continue
            var id = self.owner[r]
            if id < 0:
                return UInt32(r)
            var score = 0
            if self.nodes[id].uses > 1:
                score = self.nodes[id].demand + 1
            if score < best:
                chosen = r
                best = score
        if chosen < 0:
            raise Error("f64 predicate would spill")
        self.forget(chosen)
        return UInt32(chosen)

    def preload(mut self, mut e: Arm64Emitter, row_offset: Int = -1) raises -> UInt32:
        # Four adjacent declared f64 loads in each of two records can use
        # two LDPs and four ZIPs. Never read a gap or extend either record.
        if not self.paired or self.stride % 16 != 0 or self.stride > 1008:
            return 0
        var ids = Array[Int, 4](fill=-1)
        var start = 1024
        for i in range(len(self.nodes)):
            if self.nodes[i].code == 0x2B:
                start = min(start, Int(self.nodes[i].bits))
        if start % 16 != 0 or start + self.stride > 1008:
            return 0
        for i in range(len(self.nodes)):
            if self.nodes[i].code == 0x2B:
                var delta = Int(self.nodes[i].bits) - start
                if delta >= 0 and delta < 32 and delta % 8 == 0:
                    ids[delta // 8] = i
        for i in range(4):
            if ids[i] < 0:
                return 0
        var regs = Array[UInt32, 7](fill=0)
        var count = 0
        for i in range(32):
            if (self.allowed & _mask(UInt32(i))) != 0:
                regs[count] = UInt32(i)
                count += 1
                if count == 7:
                    break
        if count < 5:
            return 0
        # Unrolled row scans keep the invariant base in X6. Scalar host
        # writes to the tail fields can feed D loads without a wider reload.
        # LDP D has a signed, scaled 7-bit displacement, measured in bytes
        # here. Fall back to the original X11 transpose for larger offsets
        # or if two extra temporary registers are unavailable.
        if row_offset >= 0:
            var off = start + row_offset
            if count == 7 and off + self.stride + 16 <= 504:
                var a = regs[0]
                var c = regs[1]
                var b = regs[2]
                var d = regs[3]
                var tmp = regs[4]
                var u = regs[5]
                var v = regs[6]
                e.emit(0x3DC000C0 | (UInt32(off // 16) << 10) | a)  # LDR Q
                e.emit(0x3DC000C0 | (UInt32((off + self.stride) // 16) << 10) | b)
                e.emit(0x6D4000C0 | (UInt32((off + 16) // 8) << 15) | (d << 10) | c)
                e.emit(0x6D4000C0 | (UInt32((off + self.stride + 16) // 8) << 15) | (v << 10) | u)
                e.emit(0x4EC03800 | (b << 16) | (a << 5) | tmp)  # ZIP1
                e.emit(0x4EC07800 | (b << 16) | (a << 5) | a)    # ZIP2
                e.emit(0x4EC03800 | (u << 16) | (c << 5) | b)
                e.emit(0x4EC03800 | (v << 16) | (d << 5) | c)
                self.cache(ids[0], tmp)
                self.cache(ids[1], a)
                self.cache(ids[2], b)
                self.cache(ids[3], c)
                return _mask(tmp) | _mask(a) | _mask(b) | _mask(c)
            if row_offset < 4096:
                e.add_x_imm(11, 6, UInt32(row_offset))
            else:
                e.mov_imm32(11, UInt32(row_offset))
                e.add_x(11, 6, 11)
        var frozen = UInt32(0)
        for k in range(2):
            var off = UInt32((start + k * self.stride) // 16)
            e.emit(0xAD400160 | (off << 15) | (regs[2 * k + 1] << 10) | regs[2 * k])
        for k in range(2):
            var lo = regs[k]
            var hi = regs[k + 2]
            var tmp = regs[4] if k == 0 else regs[2]
            e.emit(0x4EC03800 | (hi << 16) | (lo << 5) | tmp)
            e.emit(0x4EC07800 | (hi << 16) | (lo << 5) | lo)
            self.cache(ids[2 * k], tmp)
            self.cache(ids[2 * k + 1], lo)
            frozen |= _mask(tmp) | _mask(lo)
        return frozen

    def leaf(mut self, mut e: Arm64Emitter, node: _Node, dst: UInt32):
        if node.code == 0x20:
            # DUP Vd.2D, Vn.D[0]. Scalar locals use their pinned D register.
            e.emit(0x4E080400 | (UInt32(node.local_reg) << 5) | dst)
        elif node.code == 0x44:
            e.mov_imm64(0, node.bits)
            if self.paired:
                e.emit(0x4E080C00 | dst)
            else:
                e.fmov_d_from_x(dst, 0)
        else:
            var off = Int(node.bits)
            if off % 8 == 0 and off <= 32760:
                e.emit(0xFD400160 | (UInt32(off // 8) << 10) | dst)
            elif off < 256:
                e.emit(0xFC400160 | (UInt32(off) << 12) | dst)
            else:
                _address(e, off)
                e.emit(0xFD400000 | dst)
            if self.paired:
                _address(e, off + self.stride)
                e.emit(0x4D408400 | dst)  # LD1 {Vd.D}[1], [x0]

    def value(mut self, mut e: Arm64Emitter, i: Int, hold: UInt32) raises -> UInt32:
        if e.pc() >= self.limit:
            raise Error("Exceeded f64 predicate code budget")
        var node = self.nodes[i]
        if node.cached >= 0:
            return UInt32(node.cached)
        if node.code == 0x20 and node.demand == 0:
            return UInt32(node.local_reg)
        var a = node.a
        var b = node.b
        var rn = UInt32(0)
        var rm = UInt32(0)
        var lane = self.paired and node.code == 0xA2 and self.nodes[b].code == 0x20
        # Choose evaluation order by pressure, never change operand order.
        if b >= 0 and not lane and self.nodes[b].demand > self.nodes[a].demand:
            rm = self.value(e, b, hold)
            rn = self.value(e, a, hold | _mask(rm))
        elif a >= 0:
            rn = self.value(e, a, hold)
            if lane:
                rm = UInt32(self.nodes[b].local_reg)
            elif b >= 0:
                rm = self.value(e, b, hold | _mask(rn))
        # The result can overwrite either input but no pending ancestor.
        var dst = self.take(hold)
        if a < 0:
            self.leaf(e, node, dst)
        elif b < 0:
            var word = _unary(node.code)
            if not self.paired:
                word = UInt32(
                    0x1E60C000 if node.code
                    == 0x99 else (0x1E614000 if node.code == 0x9A else 0x1E61C000)
                )
            e.emit(word | (rn << 5) | dst)
        else:
            var word = _binary(node.code)
            if lane:
                word = 0x4FC09000
            elif not self.paired:
                var scalar: Array[UInt32, 4] = [0x1E602800, 0x1E603800, 0x1E600800, 0x1E601800]
                word = scalar[node.code - 0xA0]
            e.emit(word | (rm << 16) | (rn << 5) | dst)
        self.cache(i, dst)
        return dst

    def compare(
        mut self,
        mut e: Arm64Emitter,
        code: Int,
        left: Int,
        right: Int,
    ) raises:
        var rn: UInt32
        var rm: UInt32
        if self.nodes[right].demand > self.nodes[left].demand:
            rm = self.value(e, right, 0)
            rn = self.value(e, left, _mask(rm))
        else:
            rn = self.value(e, left, 0)
            rm = self.value(e, right, _mask(rn))
        if not self.paired:
            e.fcmp(True, rn, rm)
            e.cset_w(13, _float_condition(code - 0x61))
            return
        # FCMGT/FCMGE use swapped operands for LT/LE. Only NE inverts
        # a mask, keeping all other unordered comparisons false.
        if code == 0x63 or code == 0x65:
            var old = rn
            rn = rm
            rm = old
        var word = UInt32(0x4E60E400)
        if code == 0x63 or code == 0x64:
            word = 0x6EE0E400
        elif code == 0x65 or code == 0x66:
            word = 0x6E60E400
        # A hoisted broadcast may be a comparison operand. Never overwrite
        # that pinned source when materializing either comparison mask.
        var dst = self.take(0)
        e.emit(word | (rm << 16) | (rn << 5) | dst)
        if code == 0x62:
            e.emit(0x6E205800 | (dst << 5) | dst)
        e.fmov_x_from_d(13, dst)
        e.emit(0x4E183C0E | (dst << 5))


def emit_broadcasts(
    mut e: Arm64Emitter,
    op: List[Int],
    lhs: List[Int],
    rhs: List[Int],
    bits: List[UInt64],
    locals: List[Int],
    iteration_guard: SignGuard,
) -> UInt32:
    """Broadcast loop-invariant guard inputs whose upper lanes are dead.

    Only emit for a paired loop. The caller must reserve all returned
    registers across the loop and allow their high lanes to be overwritten.
    One local factor of FMUL already uses a by-element instruction.
    """
    var n = len(op)
    if (
        not iteration_guard.valid
        or not len(iteration_guard.varying)
        or n == 0
        or n > 256
        or n != len(lhs)
        or n != len(rhs)
        or n != len(bits)
    ):
        return 0
    var needed = List[Bool](length=n, fill=False)
    for id in iteration_guard.varying:
        if id < 0 or id >= n:
            return 0
        needed[id] = True
    var mask = UInt32(0)
    for i in range(n - 1, -1, -1):
        if not needed[i]:
            continue
        var a = lhs[i]
        var b = rhs[i]
        if a < -1 or a >= i or b < -1 or b >= i:
            return 0
        if a >= 0 and not (op[i] == 0xA2 and b >= 0 and op[a] == 0x20 and op[b] != 0x20):
            needed[a] = True
        if b >= 0 and not (op[i] == 0xA2 and op[b] == 0x20):
            needed[b] = True
        if op[i] == 0x20:
            if bits[i] >= UInt64(len(locals)):
                return 0
            var r = locals[Int(bits[i])]
            if r < 0 or r >= 32 or (r >= 8 and r < 16):
                return 0
            mask |= _mask(UInt32(r))
    for i in range(32):
        var reg = UInt32(i)
        if (mask & _mask(reg)) != 0:
            e.emit(0x4E080400 | (reg << 5) | reg)  # DUP Vn.2D, Vn.D[0]
    return mask


def emit_guard_prefix(
    mut e: Arm64Emitter,
    op: List[Int],
    lhs: List[Int],
    rhs: List[Int],
    bits: List[UInt64],
    locals: List[Int],
    occupied: UInt32,
    stride: Int,
    iteration_guard: SignGuard,
    broadcasts: UInt32,
    groups: Int,
    mut reuse: List[Int],
) raises -> Int:
    """Unroll only the inexpensive sufficient test on short full-pair scans.

    A failed test resumes at the first unproven pair with its original address
    and correct loop counter. No speculative branch can skip a possible hit.
    """
    var misses = List[Int]()
    var invalid = -1
    if len(iteration_guard.invariant):
        invalid = e.cbz_x(12)
    var start = e.pc()
    for k in range(groups):
        var tree = _Tree(op, lhs, rhs, bits, locals, occupied, stride, True, start, broadcasts)
        var frozen = tree.preload(e)
        var src = tree.value(e, iteration_guard.varying[0], frozen)
        var dst = tree.take(frozen)
        e.emit(0x7EF0F800 | (src << 5) | dst)  # FMINP across both lanes
        e.emit(0x1E602008 | (dst << 5))
        misses.append(e.b_cond(COND_LT))
        if k + 1 < groups:
            e.add_x_imm(11, 11, UInt32(2 * stride))
    e.add_x_imm(2, 2, UInt32(2 * groups))
    var success = e.b()
    for k in range(groups - 1, -1, -1):
        e.patch_cond_or_cbz(misses[k], e.pc())
        if k:
            e.add_x_imm(2, 2, UInt32(2 * k))
        e.mov_imm32(10, UInt32(groups - k))
        reuse.append(e.b())
    if invalid >= 0:
        e.patch_cond_or_cbz(invalid, e.pc())
    e.mov_imm32(10, UInt32(groups))
    return success


def emit_predicate(
    mut e: Arm64Emitter,
    op: List[Int],
    lhs: List[Int],
    rhs: List[Int],
    bits: List[UInt64],
    compare: Int,
    left: Int,
    right: Int,
    locals: List[Int],
    occupied: UInt32,
    stride: Int,
    paired: Bool,
    iteration_guard: SignGuard,
    broadcasts: UInt32 = 0,
    reuse: List[Int] = List[Int](),
) raises:
    """Emit x13/x14 comparison results. Scalar mode returns just x13."""
    if (
        compare < 0x61
        or compare > 0x66
        or left < 0
        or right < 0
        or left >= len(op)
        or right >= len(op)
    ):
        raise Error("Invalid f64 predicate comparison")
    var tree = _Tree(op, lhs, rhs, bits, locals, occupied, stride, paired, e.pc(), broadcasts)
    var frozen = tree.preload(e)
    var done = -1
    if paired and iteration_guard.valid:
        if compare != 0x63 and compare != 0x64:
            raise Error("Sign guard requires an ordered strict predicate")
        var miss = List[Int]()
        if len(iteration_guard.invariant) > 0:
            miss.append(e.cbz_x(12))
        e.mov_x(13, 31)
        e.mov_x(14, 31)
        for j in range(len(iteration_guard.varying)):
            var id = iteration_guard.varying[j]
            if id < 0 or id >= len(op):
                raise Error("Invalid f64 predicate guard")
            var src = tree.value(e, id, frozen)
            var dst = tree.take(frozen)
            # FMINP propagates NaNs. GE excludes unordered FCMP results.
            e.emit(0x7EF0F800 | (src << 5) | dst)
            e.emit(0x1E602008 | (dst << 5))
            if j + 1 == len(iteration_guard.varying):
                done = e.b_cond(COND_GE)
            else:
                miss.append(e.b_cond(COND_LT))
        if len(iteration_guard.varying) == 0:
            done = e.b()
        for j in range(len(miss)):
            e.patch_cond_or_cbz(miss[j], e.pc())
        # All entries to the full path agree only on the preloaded inputs.
        for r in range(32):
            if (frozen & _mask(UInt32(r))) == 0:
                tree.forget(r)
    # Every prefix group uses the same preload assignment and protects
    # those registers. On failure only that assignment is still live.
    for branch in reuse:
        e.patch_b_or_bl(branch, e.pc())
    tree.compare(e, compare, left, right)
    if done >= 0:
        if len(iteration_guard.varying) == 0:
            e.patch_b_or_bl(done, e.pc())
        else:
            e.patch_cond_or_cbz(done, e.pc())
