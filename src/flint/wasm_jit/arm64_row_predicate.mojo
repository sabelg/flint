"""A guard and its full comparison for a pair of read-only records.

Each continuation consumes values left live by its own guard.
Track last uses across the split, including uses by the guard itself. A value
that is still needed by the full expression cannot be evicted or overwritten.
"""
from flint.wasm_jit.arm64 import Arm64Emitter
from flint.wasm_jit.arm64_neon import _binary, _unary
from flint.wasm_jit.arm64_predicate import _Tree, _mask
from flint.wasm_jit.arm64_row_math import RowValues
from flint.wasm_jit.arm64_search import Search


struct PairSchedule(Movable):
    var tree: _Tree
    var hot: List[Bool]
    var depth: List[Int]
    var emitted: List[Bool]
    var scalar_literal: List[Bool]
    var literals: List[Tuple[Int, UInt64, Bool]]
    var live: UInt32

    def __init__(out self, mut e: Arm64Emitter, s: Search, row: RowValues, iteration_guard: Int,
                 offset: Int) raises:
        self.tree = _Tree(s.op, s.lhs, s.rhs, s.bits, row.locals, row.occupied,
                          s.stride, True, e.pc(), 0)
        var n = len(s.op)
        self.hot = List[Bool](length=n, fill=False)
        self.emitted = List[Bool](length=n, fill=False)
        self.depth = List[Int](length=n, fill=0)
        self.literals = List[Tuple[Int, UInt64, Bool]]()
        self.scalar_literal = List[Bool](length=n, fill=False)
        self.live = self.tree.preload(e, offset)
        self.tree.nodes[s.left].uses += 1
        self.tree.nodes[s.right].uses += 1
        self.tree.nodes[iteration_guard].uses += 1
        self.hot[iteration_guard] = True
        for i in range(n-1, -1, -1):
            var q = self.tree.nodes[i]
            if q.code == 0x2B:
                if q.cached < 0:
                    raise Error("record not fully transposed")
                self.emitted[i] = True
            elif q.code == 0x20:
                if i == iteration_guard or i == s.left or i == s.right:
                    raise Error("scalar comparison input")
                self.emitted[i] = True
            elif q.code == 0x44 and self.hot[i]:
                raise Error("hot path cannot replicate literal relocations")
            if q.a >= 0:
                if s.op[q.a] == 0x20:
                    raise Error("expected by-element scalar")
                self.hot[q.a] |= self.hot[i]
                self.depth[q.a] = max(self.depth[q.a], self.depth[i] + 1)
            if q.b >= 0:
                if s.op[q.b] == 0x20 and q.code != 0xA2:
                    raise Error("scalar operand requires broadcast")
                # A single-use right-hand factor needs just one literal lane.
                if q.code == 0xA2 and s.op[q.b] == 0x44 and self.tree.nodes[q.b].uses == 1:
                    self.scalar_literal[q.b] = True
                self.hot[q.b] |= self.hot[i]
                self.depth[q.b] = max(self.depth[q.b], self.depth[i] + 1)

    def read(self, k: Int) raises -> UInt32:
        var r = self.tree.nodes[k].cached
        if r < 0 or not (self.live & _mask(UInt32(r))):
            raise Error("missing live value")
        return UInt32(r)

    def consume(mut self, k: Int) raises:
        self.tree.nodes[k].uses -= 1
        if self.tree.nodes[k].uses < 0:
            raise Error("unbalanced uses")
        if self.tree.nodes[k].uses == 0 and self.tree.nodes[k].code != 0x20:
            self.live &= ~_mask(self.read(k))

    def emit_phase(mut self, mut e: Arm64Emitter, row: RowValues, hot: Bool) raises:
        # Schedule ready nodes by longest remaining dependency chain.
        # Prefer an instruction that releases a register under pressure.
        var n = len(self.emitted)
        for _ in range(n):
            var best = -1
            var score = -1
            for i in range(n):
                if self.emitted[i] or self.hot[i] != hot:
                    continue
                var q = self.tree.nodes[i]
                if (q.a >= 0 and not self.emitted[q.a]) or (q.b >= 0 and not self.emitted[q.b]):
                    continue
                var rank = self.depth[i] * 2
                if not (self.tree.allowed & ~self.live):
                    if (q.a >= 0 and self.tree.nodes[q.a].uses == 1) or (
                        q.b >= 0 and self.tree.nodes[q.b].uses == 1 and self.tree.nodes[q.b].code != 0x20
                    ):
                        rank += 1024
                if rank > score:
                    best = i
                    score = rank
            if best < 0:
                break
            var node = self.tree.nodes[best]
            var word: UInt32
            if node.a < 0:
                if node.code != 0x44:
                    raise Error("unexpected predicate source")
                var wide = not self.scalar_literal[best]
                self.literals.append((e.pc(), node.bits, wide))
                word = UInt32(0x9C000000 if wide else 0x5C000000)  # LDR Q/D literal
            else:
                var rn = self.read(node.a)
                self.consume(node.a)
                if node.b < 0:
                    word = _unary(node.code) | (rn << 5)
                else:
                    var factor = self.tree.nodes[node.b]
                    if factor.code == 0x20:
                        var h = UInt32(row.high[Int(factor.bits)])
                        word = 0x4FC09000 | (UInt32(factor.local_reg) << 16) | (h << 11) | (rn << 5)
                    else:
                        var op = UInt32(0x4FC09000) if self.scalar_literal[node.b] else _binary(node.code)
                        word = op | (self.read(node.b) << 16) | (rn << 5)
                    self.consume(node.b)
            var dst = self.tree.take(self.live)
            e.emit(word | dst)
            self.tree.cache(best, dst)
            self.live |= _mask(dst)
            self.emitted[best] = True

    def emit_guard(mut self, mut e: Arm64Emitter, row: RowValues, iteration_guard: Int) raises:
        self.emit_phase(e, row, True)
        var src = self.read(iteration_guard)
        self.consume(iteration_guard)
        var tmp = self.tree.take(self.live)
        if row.minimum >= 0:
            e.emit(0x4EE0F400 | (UInt32(row.minimum) << 16) | (src << 5) | tmp)
            src = tmp
        e.emit(0x7EF0F800 | (src << 5) | tmp)  # FMINP propagates unordered
        e.emit(0x1E602008 | (tmp << 5))  # FCMP #0.0

    def emit_full(mut self, mut e: Arm64Emitter, row: RowValues, s: Search) raises:
        self.emit_phase(e, row, False)
        var rn = self.read(s.right if s.compare == 0x63 else s.left)
        var rm = self.read(s.left if s.compare == 0x63 else s.right)
        var dst = self.tree.take(0)
        e.emit(0x6EE0E400 | (rm << 16) | (rn << 5) | dst)
        e.fmov_x_from_d(12, dst)
        e.emit(0x4E183C0D | (dst << 5))  # UMOV x13, Vd.d[1]


def emit_pool(mut e: Arm64Emitter, pairs: List[PairSchedule]) raises:
    """All pairs schedule the same predicate. Share each literal across copies."""
    if e.pc() % 2:
        e.emit(0)
    for k in range(len(pairs[0].literals)):
        var item = pairs[0].literals[k]
        for i in range(len(pairs)):
            ref pair = pairs[i]
            if len(pair.literals) != len(pairs[0].literals):
                raise Error("inconsistent row literal count")
            var use = pair.literals[k]
            if use[1] != item[1] or use[2] != item[2]:
                raise Error("inconsistent row literal")
            e.words[use[0]] |= UInt32(e.pc() - use[0]) << 5
        for _ in range(2 if item[2] else 1):
            e.emit(UInt32(item[1]))
            e.emit(UInt32(item[1] >> 32))
