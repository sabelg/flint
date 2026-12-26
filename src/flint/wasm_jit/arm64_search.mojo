"""Prove independent iterations of a counted, read-only Wasm predicate loop.

We consume original instructions, before range folding or scheduling. A miss
leaves the ordinary back end in charge. Every absorbed local is either dead
on both exits or explicitly reconstructed, including the result of the scan.
"""
from flint.wasm_jit.types import (
    WASM_VT_I32,
    WASM_VT_F64,
    WASM_BT_VOID,
    jit_read_i32_leb,
    jit_read_u32_leb,
    jit_read_u64_le,
)


@fieldwise_init
struct Instr(Copyable, ImplicitlyCopyable, Movable):
    var op: Int
    var arg: Int
    var bits: UInt64
    var target: Int


def _bit(i: Int) -> UInt64:
    return UInt64(1) << UInt64(i)


struct LeafIR(Movable):
    var ins: List[Instr]
    var live: List[UInt64]
    var kinds: List[UInt8]

    def __init__(out self, code: List[UInt8], types: List[UInt8]) raises:
        self.ins = List[Instr]()
        self.live = List[UInt64]()
        self.kinds = types.copy()
        if len(types) > 64 or len(code) > 4096 or not len(code):
            raise Error("leaf size budget")
        for t in types:
            if t != WASM_VT_I32 and t != WASM_VT_F64:
                raise Error("unsupported local")
        var blocks = List[Int]()
        var pc = 0
        while pc < len(code):
            var op = Int(code[pc])
            pc += 1
            var arg = 0
            var bits = UInt64(0)
            var target = -1
            if op == 2 or op == 3:
                if pc >= len(code) or code[pc] != WASM_BT_VOID:
                    raise Error("non-void block")
                pc += 1
                blocks.append(len(self.ins))
            elif op == 0x0B:
                if len(blocks):
                    var start = blocks.pop()
                    self.ins[start].target = len(self.ins) + 1
                    if pc == len(code):
                        raise Error("missing final end")
                elif pc != len(code):
                    raise Error("misplaced end")
            elif op == 0x0C or op == 0x0D:
                arg = Int(jit_read_u32_leb(code, pc))
                if arg >= len(blocks):
                    raise Error("branch to function label")
                target = blocks[len(blocks) - 1 - arg]
            elif op >= 0x20 and op <= 0x22:
                arg = Int(jit_read_u32_leb(code, pc))
                if arg >= len(types):
                    raise Error("bad local")
            elif op == 0x28 or op == 0x2B:
                _ = jit_read_u32_leb(code, pc)
                arg = Int(jit_read_u32_leb(code, pc))
            elif op == 0x41:
                arg = Int(UInt32(jit_read_i32_leb(code, pc)))
            elif op == 0x44:
                if pc + 8 > len(code):
                    raise Error("short constant")
                bits = jit_read_u64_le(code, pc)
            elif op == 0xFC:
                arg = Int(jit_read_u32_leb(code, pc))
                if arg != 2 and arg != 3:
                    raise Error("not saturating f64 to i32")
            elif not (
                (op >= 0x45 and op <= 0x4F)
                or (op >= 0x6A and op <= 0x6C)
                or op == 0x63
                or op == 0x64
                or op == 0x99
                or op == 0x9A
                or (op >= 0xA0 and op <= 0xA2)
            ):
                raise Error("unsupported or effectful instruction")
            self.ins.append(Instr(op, arg, bits, target))
        var n = len(self.ins)
        if len(blocks) or not n or self.ins[n - 1].op != 0x0B:
            raise Error("malformed control")
        for i in range(n):
            var q = self.ins[i]
            if q.op == 0x0C or q.op == 0x0D:
                var label = self.ins[q.target]
                self.ins[i].target = q.target + 1 if label.op == 3 else label.target
        self.live = List[UInt64](length=n + 1, fill=0)
        # Compute exact local liveness at every edge, including enclosing
        # backedges. Bound analysis work even for deeply nested loops.
        for _ in range(16):
            var changed = False
            for i in range(n - 1, -1, -1):
                var q = self.ins[i]
                var mask = self.live[i + 1]
                if q.op == 0x0C:
                    mask = self.live[q.target]
                elif q.op == 0x0D:
                    mask |= self.live[q.target]
                elif q.op == 0x20:
                    mask |= _bit(q.arg)
                elif q.op == 0x21 or q.op == 0x22:
                    mask &= ~_bit(q.arg)
                if mask != self.live[i]:
                    self.live[i] = mask
                    changed = True
            if not changed:
                return
        raise Error("liveness iteration budget")


@fieldwise_init
struct _Term(Copyable, ImplicitlyCopyable, Movable):
    # 0 = i32 constant, 1 = affine offset, 2 = f64 expression, -1 = undefined
    var kind: Int
    var value: Int


struct Search(Movable):
    var op: List[Int]
    var lhs: List[Int]
    var rhs: List[Int]
    var bits: List[UInt64]
    var left: Int
    var right: Int
    var compare: Int
    var invert: Bool
    var end: Int
    var iv: Int
    var success: Int
    var failure: Int
    var stride: Int
    var count: Int
    var body_cost: Int
    var first_byte: Int
    var last_byte: Int

    def node(mut self, op: Int, a: Int = -1, b: Int = -1, bits: UInt64 = 0) -> _Term:
        self.op.append(op)
        self.lhs.append(a)
        self.rhs.append(b)
        self.bits.append(bits)
        return _Term(2, len(self.op) - 1)

    def __init__(out self, ir: LeafIR, i: Int) raises:
        self.op = List[Int]()
        self.lhs = List[Int]()
        self.rhs = List[Int]()
        self.bits = List[UInt64]()
        self.left = -1
        self.right = -1
        self.first_byte = 0x1_0000_0000
        self.last_byte = 0
        ref a = ir.ins
        # init; block { loop { block { next = iv + positive step
        #   if next != limit: body; else: iv = sentinel; exit }
        #   ... iv = next; if predicate: continue }; iv = failure }
        var head: List[Int] = [
            0x41,
            0x21,
            2,
            3,
            2,
            0x20,
            0x41,
            0x6A,
            0x22,
            0x41,
            0x47,
            0x0D,
            0x41,
            0x21,
            0x0C,
            0x0B,
        ]
        if i + len(head) >= len(a):
            raise Error("short search")
        for k in range(len(head)):
            if a[i + k].op != head[k]:
                raise Error("not a counted search")
        self.iv = a[i + 1].arg
        var nxt = a[i + 8].arg
        var first = a[i].arg
        self.stride = a[i + 6].arg
        var limit = a[i + 9].arg
        self.success = a[i + 12].arg
        self.end = a[i + 2].target
        var back = self.end - 5
        if (
            a[i + 5].arg != self.iv
            or a[i + 13].arg != self.iv
            or nxt == self.iv
            or ir.kinds[nxt] != WASM_VT_I32
            or ir.kinds[self.iv] != WASM_VT_I32
            or a[i + 11].target != i + 16
            or a[i + 14].target != self.end
            or self.stride <= 0
            or self.stride > 2047
            or limit <= first
            or (limit - first) % self.stride
            or back <= i + 16
            or back > i + 272
            or a[back].op != 0x0D
            or a[back].target != i + 4
            or a[back + 1].op != 0x0B
            or a[back + 2].op != 0x41
            or a[back + 3].op != 0x21
            or a[back + 3].arg != self.iv
            or a[back + 4].op != 0x0B
        ):
            raise Error("unproven loop bounds or exit")
        self.failure = a[back + 2].arg
        self.count = (limit - first) // self.stride - 1
        if self.count < 2 or self.count > 65535:
            raise Error("trip count outside budget")
        # Eight instructions in the taken header. br_if skips the block end.
        self.body_cost = 8 + back + 1 - (i + 16)
        self.invert = a[back - 1].op == 0x45
        var cmp = back - 2 if self.invert else back - 1
        self.compare = a[cmp].op
        if self.compare != 0x63 and self.compare != 0x64:
            raise Error("expected ordered predicate")
        var defs = List[_Term](length=len(ir.kinds), fill=_Term(-1, 0))
        defs[self.iv] = _Term(1, first)
        defs[nxt] = _Term(1, first + self.stride)
        var writes = _bit(nxt)
        var reads = UInt64(0)
        var updated = False
        var stack = List[_Term]()
        for k in range(i + 16, cmp):
            var q = a[k]
            var op = q.op
            if op == 0x20:
                var t = defs[q.arg]
                if t.kind == -1:
                    if ir.kinds[q.arg] != WASM_VT_F64:
                        raise Error("unknown address")
                    reads |= _bit(q.arg)
                    t = self.node(op, bits=UInt64(q.arg))
                    defs[q.arg] = t
                stack.append(t)
            elif op == 0x41:
                stack.append(_Term(0, q.arg))
            elif op == 0x44:
                stack.append(self.node(op, bits=q.bits))
            elif op == 0x21 or op == 0x22:
                if not len(stack) or q.arg == nxt or (reads & _bit(q.arg)) != 0:
                    raise Error("loop-carried dependence")
                var t = stack[len(stack) - 1]
                if (t.kind == 2) != (ir.kinds[q.arg] == WASM_VT_F64):
                    raise Error("local type mismatch")
                if q.arg == self.iv:
                    if updated or t.kind != 1 or t.value != first + self.stride:
                        raise Error("unproven induction")
                    updated = True
                else:
                    writes |= _bit(q.arg)
                defs[q.arg] = t
                if op == 0x21:
                    _ = stack.pop()
            elif op == 0x2B:
                if not len(stack):
                    raise Error("missing address")
                var addr = stack.pop()
                var lo = addr.value + q.arg
                var hi = lo + self.stride * (self.count - 1) + 8
                if addr.kind != 1 or hi > 0x1_0000_0000:
                    raise Error("non-affine or wrapping range")
                self.first_byte = min(self.first_byte, lo)
                self.last_byte = max(self.last_byte, hi)
                stack.append(self.node(op, bits=UInt64(lo)))
            elif op == 0x99 or op == 0x9A:
                if not len(stack):
                    raise Error("missing unary operand")
                var x = stack.pop()
                if x.kind != 2:
                    raise Error("not f64")
                stack.append(self.node(op, x.value))
            elif op == 0x6A or (op >= 0xA0 and op <= 0xA2):
                if len(stack) < 2:
                    raise Error("missing operands")
                var y = stack.pop()
                var x = stack.pop()
                if op == 0x6A:
                    var sum = x.value + y.value
                    if x.kind + y.kind != 1 or sum + self.stride * (self.count - 1) > 0xFFFF_FFFF:
                        raise Error("unsupported address calculation")
                    stack.append(_Term(1, sum))
                else:
                    if x.kind != 2 or y.kind != 2:
                        raise Error("not f64")
                    stack.append(self.node(op, x.value, y.value))
            else:
                raise Error("unsupported predicate operation")
        if (
            not updated
            or len(stack) != 2
            or stack[0].kind != 2
            or stack[1].kind != 2
            or self.last_byte == 0
            or (writes & ir.live[self.end]) != 0
        ):
            raise Error("unresolved loop effects")
        self.left = stack[0].value
        self.right = stack[1].value
        for k in range(len(self.op)):
            if self.op[k] == 0x2B:
                self.bits[k] -= UInt64(self.first_byte)
