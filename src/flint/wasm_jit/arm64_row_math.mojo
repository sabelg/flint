"""Pack parallel row expressions without reassociation or fused arithmetic.

Recognize sums of shared inputs times adjacent weights, with optional bias.
Pair compatible sums in NEON lanes. Preserve any unpaired outputs as scalars.
Registers live into the inner loop remain pinned across every continuation.
"""
from flint.wasm_jit.arm64 import Arm64Emitter
from flint.wasm_jit.arm64_reduction import Reduction
from flint.wasm_jit.arm64_search import Search
from flint.wasm_jit.arm64_sign import SignGuard
from flint.wasm_jit.arm64_predicate import _mask


def _take(mut used: UInt32) raises -> UInt32:
    for k in range(32):
        var r = UInt32(k)
        if not (used & _mask(r)):
            used |= _mask(r)
            return r
    raise Error("row arithmetic requires a spill")


struct _Sum(Movable):
    var root: Int
    var factors: List[Int]
    var weights: List[Int]
    var bias: Int
    var mate: Int
    var high: Bool

    def __init__(out self, row: Reduction, root: Int) raises:
        self.root = root
        self.mate = -1
        self.high = False
        self.bias = -1
        self.factors = List[Int]()
        self.weights = List[Int]()
        var i = root
        # Collect terms from last to first. Never flatten a right-hand sum.
        if row.expr[i].code == 0xA0 and row.expr[row.expr[i].b].code == 0x2B:
            self.bias = row.expr[i].b
            i = row.expr[i].a
        while True:
            var q = row.expr[i]
            var p = row.expr[q.b] if q.code == 0xA0 else q
            if (p.code != 0xA2 or row.expr[p.a].code != 0x2B or row.expr[p.b].code != 0x2B
                    or len(self.factors) >= 8):
                raise Error("not a sum of products")
            self.factors.append(p.a)
            self.weights.append(p.b)
            if q.code != 0xA0:
                break
            i = q.a

    def adjacent(self, row: Reduction, other: _Sum) -> Bool:
        if len(self.weights) != len(other.weights) or (self.bias < 0) != (other.bias < 0):
            return False
        if self.bias >= 0 and row.expr[self.bias].a + 8 != row.expr[other.bias].a:
            return False
        for k in range(len(self.weights)):
            if (self.factors[k] != other.factors[k]
                    or row.expr[self.weights[k]].a + 8 != row.expr[other.weights[k]].a):
                return False
        return True


@fieldwise_init
struct Lane(Copyable, ImplicitlyCopyable, Movable):
    var reg: UInt32
    var high: Bool


struct RowValues(Movable):
    var locals: List[Int]
    var high: List[Bool]
    var occupied: UInt32
    var minimum: Int

    def __init__(out self, mut e: Arm64Emitter, row: Reduction, s: Search, g: SignGuard) raises:
        self.locals = List[Int](length=len(row.defs), fill=-1)
        self.high = List[Bool](length=len(row.defs), fill=False)
        self.occupied = 0
        self.minimum = -1
        var n = len(row.expr)
        var sums = List[_Sum]()
        var roots = List[Bool](length=n, fill=False)
        for k in range(len(s.op)):
            if s.op[k] == 0x20:
                var id = row.defs[Int(s.bits[k])]
                if not roots[id] and row.expr[id].code != 0x2B:
                    sums.append(_Sum(row, id))
                roots[id] = True
        # A required low/high pair constrains two adjacent loads. A scalar
        # weight or conversion needs its own low lane. Validate all requests
        # against the final allocation even when several sums share a load.
        var scalar = List[Bool](length=n, fill=False)
        if row.check >= 0:
            scalar[row.check] = True
        var low = List[Bool](length=n, fill=False)
        for i in range(len(sums)):
            if sums[i].mate >= 0:
                continue
            for j in range(len(sums)):
                if i == j or sums[j].mate >= 0 or not sums[i].adjacent(row, sums[j]):
                    continue
                sums[i].mate = j
                sums[j].mate = i
                sums[j].high = True
                break
        for i in range(len(sums)):
            ref q = sums[i]
            if not q.high:
                for w in q.weights:
                    if q.mate >= 0:
                        low[w] = True
                    else:
                        scalar[w] = True
                if q.bias >= 0:
                    if q.mate >= 0:
                        low[q.bias] = True
                    else:
                        scalar[q.bias] = True

        var values = List[Lane](length=n, fill=Lane(32, False))
        var used = UInt32(0x0000_FF00)  # AAPCS64 callee-saved D registers
        var slots = Array[Int, 32](fill=-1)
        for i in range(n):
            if row.expr[i].code == 0x2B:
                slots[row.expr[i].a // 8] = i
        var pending = -1
        var wide = False
        var pos = 0
        while pos < 32:
            var id = slots[pos]
            if id < 0:
                pos += 1
                continue
            var r = _take(used)
            values[id] = Lane(r, False)
            var pair = False
            if pos < 31 and slots[pos+1] >= 0:
                var other = slots[pos+1]
                pair = not scalar[id] and not low[other] and not scalar[other]
                if pair:
                    values[other] = Lane(r, True)
            if low[id] and not pair:
                raise Error("incompatible row packs")
            var step = 2 if pair else 1
            # Replace consecutive loads of the same width by LDP. x5 is
            # the current record. All selected bytes are declared loads.
            # Keep the independently written reference in its own D load.
            if (pending >= 0 and wide == pair and pos == pending + step
                    and pending % step == 0 and id != row.check and slots[pending] != row.check):
                _ = e.words.pop()
                var ldp = UInt32(0xAD4000A0 if pair else 0x6D4000A0)
                e.emit(ldp | (UInt32(pending // step) << 15) | (r << 10) | values[slots[pending]].reg)
                pending = -1
            else:
                if pair:
                    e.emit(0x3CC000A0 | (UInt32(pos * 8) << 12) | r)  # LDUR Q
                else:
                    e.emit(0xFD4000A0 | (UInt32(pos) << 10) | r)
                pending = pos
                wide = pair
            pos += step
        if row.check >= 0:
            if row.unsigned_check:
                e.fcvtzu(False, True, 9, values[row.check].reg)
            else:
                e.fcvtzs(False, True, 9, values[row.check].reg)
        # Issue independent products before their dependent adds. The
        # original left fold is preserved for each separate output.
        var products = List[List[UInt32]]()
        for _ in range(len(sums)):
            products.append(List[UInt32]())
        for k in range(8):
            for i in range(len(sums)):
                ref q = sums[i]
                var j = len(q.weights) - 1 - k
                if q.high or j < 0:
                    continue
                var x = values[q.factors[j]]
                var w = values[q.weights[j]]
                var dst = _take(used)
                var word = UInt32(0x4FC09000 if q.mate >= 0 else 0x5FC09000)
                e.emit(word | (x.reg << 16) | (UInt32(x.high) << 11) | (w.reg << 5) | dst)
                products[i].append(dst)
        for k in range(1, 9):
            for i in range(len(sums)):
                ref q = sums[i]
                if q.high or k > len(q.weights):
                    continue
                var r = products[i][0]
                var word = UInt32(0x4E60D400 if q.mate >= 0 else 0x1E602800)
                if k < len(q.weights):
                    e.emit(word | (products[i][k] << 16) | (r << 5) | r)
                else:
                    if q.bias >= 0:
                        e.emit(word | (values[q.bias].reg << 16) | (r << 5) | r)
                    values[q.root] = Lane(r, False)
                    if q.mate >= 0:
                        values[sums[q.mate].root] = Lane(r, True)
        for id in range(len(s.op)):
            if s.op[id] == 0x20:
                var idx = Int(s.bits[id])
                var loc = values[row.defs[idx]]
                if loc.reg >= 32:
                    raise Error("missing row value")
                self.locals[idx] = Int(loc.reg)
                self.high[idx] = loc.high
                self.occupied |= _mask(loc.reg)
        # Fold invariant guards into one vector. Its horizontal minimum
        # is tested together with each varying guard. Never mix in an
        # adjacent lane unless it too was proven to be a required input.
        var lo = UInt32(0)
        var hi = UInt32(0)
        for id in g.invariant:
            var k = Int(s.bits[id])
            if self.high[k]:
                hi |= _mask(UInt32(self.locals[k]))
            else:
                lo |= _mask(UInt32(self.locals[k]))
        used = self.occupied | 0xFF00
        for i in range(32):
            var r = UInt32(i)
            var bit = _mask(r)
            if ((lo | hi) & bit) == 0:
                continue
            var src = r
            if ((lo & hi) & bit) == 0:
                src = _take(used)
                var dup = UInt32(0x4E180400 if hi & bit else 0x4E080400)
                e.emit(dup | (r << 5) | src)
            if self.minimum >= 0:
                var dst = _take(used)
                e.emit(0x4EE0F400 | (src << 16) | (UInt32(self.minimum) << 5) | dst)
                used &= self.occupied | 0xFF00 | _mask(dst)
                src = dst
            self.minimum = Int(src)
        if self.minimum >= 0:
            self.occupied |= _mask(UInt32(self.minimum))
