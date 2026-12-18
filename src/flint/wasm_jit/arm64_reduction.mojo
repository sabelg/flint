"""Recognize checked and unchecked sums of fixed-length predicate searches.

The outer induction visits a live signed count of fixed-stride records. Its
only state is the pointer, index, count and i32 sum. Decode the row prelude
to a DAG of loads, products and ordered additions. The predicate may use
any of these values. No store, carried f64 or escaping temporary is legal.
"""
from flint.wasm_jit.arm64_search import LeafIR, Search, Instr
from flint.wasm_jit.types import WASM_VT_F64, WASM_VT_I32


def _match(a: List[Instr], i: Int, ops: List[Int]) raises:
    if i < 0 or i + len(ops) > len(a):
        raise Error("short reduction")
    for k in range(len(ops)):
        if a[i + k].op != ops[k]:
            raise Error("not a row reduction")


@fieldwise_init
struct RowExpr(Copyable, ImplicitlyCopyable, Movable):
    var code: Int
    var a: Int
    var b: Int


struct Reduction(Movable):
    var header: Int
    var base: Int
    var stride: Int
    var empty_result: Int
    var initial: Int
    var check: Int
    var unsigned_check: Bool
    var mismatch: Int
    var fixed: Int
    var empty: Int
    var per_row: Int
    var mismatch_refund: Int
    var defs: List[Int]
    var expr: List[RowExpr]

    def load(mut self, off: Int) raises -> Int:
        if off + 8 > self.stride or off % 8 or off > 248:
            raise Error("unsupported row displacement")
        for i in range(len(self.expr)):
            if self.expr[i].code == 0x2B and self.expr[i].a == off:
                return i
        self.expr.append(RowExpr(0x2B, off, -1))
        return len(self.expr) - 1

    def __init__(out self, ir: LeafIR, start: Int, scan: Search) raises:
        ref a = ir.ins
        # sum = empty; block { if (count = load(header)) < 1: exit
        # sum = initial; p = base; i = 0; loop { ... }
        _match(a, 0, [0x41, 0x21, 2, 0x41, 0x28, 0x22, 0x41, 0x48, 0x0D,
                      0x41, 0x21, 0x41, 0x21, 0x41, 0x21, 3])
        var begin = 16
        var total = a[1].arg
        var count = a[5].arg
        var ptr = a[12].arg
        var index = a[14].arg
        var state: List[Int] = [total, count, ptr, index, scan.iv]
        for k in range(len(state)):
            if ir.kinds[state[k]] != WASM_VT_I32:
                raise Error("non-integer state")
            for j in range(k):
                if state[j] == state[k]:
                    raise Error("overlapping induction state")
        self.header = a[3].arg + a[4].arg
        self.empty_result = a[0].arg
        self.initial = a[9].arg
        self.base = a[11].arg
        if (start < begin or start - begin > 192 or a[6].arg != 1
                or a[8].target != len(a) - 2 or a[10].arg != total or a[13].arg != 0
                or self.header + 4 > self.base or scan.last_byte > self.base
                or self.base > 0xFFFF_FFFF or not scan.invert or scan.count % 2
                or scan.count > 8 or scan.success > 4095 or scan.failure > 4095):
            raise Error("unproved header, range or scan exit")
        var end = scan.end
        self.check = -1
        self.unsigned_check = False
        self.mismatch = 0
        self.mismatch_refund = 0
        var check_offset = -1
        if end < len(a) and a[end].op == 2:
            # Optional equality check against a saturating conversion, with
            # an immediate return through the outer block on mismatch.
            _match(a, end, [2, 0x20, 0x20, 0x2B, 0xFC, 0x46, 0x0D, 0x41, 0x21, 0x0C, 0x0B])
            if (a[end+1].arg != scan.iv or a[end+2].arg != ptr or a[end+6].target != end+11
                    or a[end+8].arg != total or a[end+9].target != len(a)-2):
                raise Error("unproved early return")
            check_offset = a[end+3].arg
            self.unsigned_check = a[end+4].arg == 3
            self.mismatch = a[end+7].arg
            end += 11
        _match(a, end, [0x20, 0x41, 0x6A, 0x21, 0x20, 0x20, 0x6A, 0x21,
                        0x20, 0x41, 0x6A, 0x22, 0x20, 0x47, 0x0D, 0x0B, 0x0B, 0x20, 0x0B])
        self.stride = a[end+1].arg
        if (end + 19 != len(a) or a[end].arg != ptr or a[end+3].arg != ptr
                or a[end+4].arg != scan.iv or a[end+5].arg != total or a[end+7].arg != total
                or a[end+8].arg != index or a[end+9].arg != 1 or a[end+11].arg != index
                or a[end+12].arg != count or a[end+14].target != begin or a[end+17].arg != total
                or self.stride < 8 or self.stride > 4095):
            raise Error("unproved reduction exit")
        # The scan verifier checks temporary liveness at both exits. Also
        # reject any write to the outer induction variables explicitly.
        for i in range(start, scan.end):
            if a[i].op == 0x21 or a[i].op == 0x22:
                for j in range(4):
                    if a[i].arg == state[j]:
                        raise Error("scan clobbers row state")
        # br_if skips the target block end. The last normal iteration alone
        # executes the two enclosing ends, then local.get and function end.
        var tail = len(a) - (end + 15)
        self.empty = 9 + 2
        self.fixed = begin + tail
        self.per_row = start - begin + 4 + scan.body_cost * scan.count + 11 + 15
        if check_offset >= 0:
            self.per_row += 7
            self.mismatch_refund = 15 + tail - (3 + 2)
        if self.per_row > 4095:
            raise Error("row cost too large")
        self.defs = List[Int](length=len(ir.kinds), fill=-1)
        self.expr = List[RowExpr]()
        var stack = List[Int]()
        var k = begin
        while k < start:
            var q = a[k]
            if q.op == 0x20 and q.arg == ptr and k + 1 < start and a[k+1].op == 0x2B:
                k += 1
                stack.append(self.load(a[k].arg))
            elif q.op == 0x20 and self.defs[q.arg] >= 0:
                stack.append(self.defs[q.arg])
            elif (q.op == 0x21 or q.op == 0x22) and len(stack) and ir.kinds[q.arg] == WASM_VT_F64:
                self.defs[q.arg] = stack[len(stack)-1]
                if q.op == 0x21:
                    _ = stack.pop()
            elif (q.op == 0xA0 or q.op == 0xA2) and len(stack) >= 2:
                var y = stack.pop()
                var x = stack.pop()
                self.expr.append(RowExpr(q.op, x, y))
                stack.append(len(self.expr)-1)
            else:
                raise Error("unsupported row operation or dependency")
            k += 1
        if len(stack):
            raise Error("row stack crosses scan")
        for i in range(len(scan.op)):
            if scan.op[i] == 0x20 and self.defs[Int(scan.bits[i])] < 0:
                raise Error("unknown scan input")
        if check_offset >= 0:
            self.check = self.load(check_offset)
