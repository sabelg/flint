"""Two-lane SLP for pure f64 expression trees in the AArch64 Wasm compiler.

Match identical postfix trees feeding an ordered sum or adjacent local writes.
The only leaves are locals. Loads, calls, tees, conversions and control flow
break a region, so no guest access or trap can move past another instruction.
"""
from flint.wasm_jit.types import WASM_VT_F64, jit_read_u32_leb
from flint.wasm_jit.arm64_ranges import skip_immediate


@fieldwise_init
struct _Loop(Copyable, ImplicitlyCopyable, Movable):
    var start: Int
    var end: Int
    var writes: UInt32


def _inner_loops(code: List[UInt8], kinds: List[UInt8], pinned: List[UInt32]) -> List[_Loop]:
    # Writes anywhere in the loop, including the untaken arm of an if, must
    # exclude the affected register from preheader packing. A nested loop
    # supersedes its parent, so no two intervals ever share a live pack.
    var loops = List[_Loop]()
    var level = 0
    var root = -1
    var start = 0
    var writes: UInt32 = 0
    var pc = 0
    while pc < len(code):
        var op = code[pc]
        pc += 1
        if op >= 0x02 and op <= 0x04:
            level += 1
            if op == 0x03:
                start = pc - 1
                root = level
                writes = 0
            pc += 1
        elif op == 0x0B:
            if root == level and root > 0:
                loops.append(_Loop(start, pc - 1, writes))
                root = -1
            level -= 1
        elif root > 0 and (op == 0x21 or op == 0x22):
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx < len(pinned) and kinds[idx] == WASM_VT_F64:
                writes |= UInt32(1) << pinned[idx]
        else:
            skip_immediate(code, pc, op)
    return loops^


@fieldwise_init
struct _Token(Copyable, ImplicitlyCopyable, Movable):
    var pc: Int
    var value: Int  # local index, or negative opcode


@fieldwise_init
struct NeonGroup(Movable):
    var start: Int
    var end: Int
    var first: Int  # -1 for an ordered horizontal add
    var second: Int
    var words: List[UInt32]


@fieldwise_init
struct _Pack(Copyable, ImplicitlyCopyable, Movable):
    var loop_pc: Int
    var word: UInt32


def _binary(op: Int) -> UInt32:
    if op == 0xA0:
        return 0x4E60D400  # FADD .2D
    if op == 0xA1:
        return 0x4EE0D400  # FSUB .2D
    if op == 0xA2:
        return 0x6E60DC00  # FMUL .2D
    return 0x6E60FC00  # FDIV .2D


def _unary(op: Int) -> UInt32:
    if op == 0x99:
        return 0x4EE0F800  # FABS .2D
    if op == 0x9A:
        return 0x6EE0F800  # FNEG .2D
    return 0x6EE1F800  # FSQRT .2D


struct NeonPlan:
    var groups: List[NeonGroup]
    var packs: List[_Pack]
    var next_group: Int
    var next_pack: Int

    def __init__(out self, code: List[UInt8], kinds: List[UInt8], pinned: List[UInt32]):
        self.groups = List[NeonGroup]()
        self.packs = List[_Pack]()
        self.next_group = 0
        self.next_pack = 0
        if len(code) < 12 or WASM_VT_F64 not in kinds or UInt8(0x20) not in code:
            return
        var loops = _inner_loops(code, kinds, pinned)
        var loop_index = 0
        var partners = Array[UInt32, 32](fill=0)
        # Stack entries point to the first token of each pure subtree. An
        # unsupported operation ends the window. Only consecutive assignments
        # can share a pair, and only when the second tree is independent.
        var tokens = List[_Token]()
        var stack = List[Int]()
        var prev = -1
        var prev_start = 0
        var pc = 0
        while pc < len(code):
            var begin = pc
            var op = code[pc]
            pc += 1
            if loop_index < len(loops) and begin >= loops[loop_index].end:
                loop_index += 1
                partners = Array[UInt32, 32](fill=0)
            var loop = _Loop(-1, -1, 0)
            if loop_index < len(loops) and begin > loops[loop_index].start:
                loop = loops[loop_index]
            if op == 0x20 or op == 0x21:
                var idx = Int(jit_read_u32_leb(code, pc))
                if idx < len(kinds) and kinds[idx] == WASM_VT_F64:
                    if op == 0x20:
                        stack.append(len(tokens))
                        tokens.append(_Token(begin, idx))
                        continue
                    if len(stack) == 1 and pinned[idx] != 0:
                        var start = stack.pop()
                        if prev >= 0 and idx != prev:
                            self.try_pair(tokens, prev_start, start, pc, prev, idx, pinned, loop, partners)
                        prev = idx
                        prev_start = start
                        continue
            elif (op == 0x99 or op == 0x9A or op == 0x9F) and len(stack) >= 1:
                tokens.append(_Token(begin, -Int(op)))
                continue
            elif op >= 0xA0 and op <= 0xA3 and len(stack) >= 2:
                var mid = stack.pop()
                if op == 0xA0:
                    self.try_pair(tokens, stack[len(stack) - 1], mid, pc, -1, -1, pinned, loop, partners)
                tokens.append(_Token(begin, -Int(op)))
                continue
            elif op >= 0x02 and op <= 0x04:
                pc += 1
            else:
                skip_immediate(code, pc, op)
            tokens.clear()
            stack.clear()
            prev = -1

    def try_pair(
        mut self, tokens: List[_Token], start: Int, mid: Int, end: Int,
        first: Int, second: Int, pinned: List[UInt32], loop: _Loop,
        mut partners: Array[UInt32, 32],
    ):
        var length = mid - start
        if length < 4 or length > 48 or length != len(tokens) - mid:
            return
        var begin = tokens[start].pc
        if len(self.groups) > 0 and self.groups[len(self.groups) - 1].end > begin:
            return
        # v0..v2 are the only scratch registers. Never evict a cached stack
        # operand or pinned scalar for SIMD. Reject trees that would spill.
        var regs = Array[UInt32, 3](fill=0)
        var count = 0
        var code = List[UInt32]()
        var hoist = List[UInt32]()
        var pending = partners.copy()
        var scalar = 0
        var i = 0
        while i < length:
            var a = tokens[start + i].value
            var b = tokens[mid + i].value
            i += 1
            if a < 0:
                if a != b:
                    return
                scalar += 2
                if -a >= 0xA0:
                    if count < 2:
                        return
                    count -= 1
                    code.append(_binary(-a) | (regs[count] << 16) | (regs[count - 1] << 5) | UInt32(count - 1))
                else:
                    if count == 0:
                        return
                    code.append(_unary(-a) | (regs[count - 1] << 5) | UInt32(count - 1))
                regs[count - 1] = UInt32(count - 1)
                continue
            if b < 0 or b == first:
                return  # second assignment depends on the first
            var lo = pinned[a]
            var hi = pinned[b]
            # A common right factor can be read directly from the low lane.
            if (lo != 0 and a == b and count > 0 and i < length
                    and tokens[start + i].value == -0xA2 and tokens[mid + i].value == -0xA2):
                code.append(0x4FC09000 | (lo << 16) | (regs[count - 1] << 5) | UInt32(count - 1))
                regs[count - 1] = UInt32(count - 1)
                i += 1
                scalar += 2
                continue
            if count == 3:
                return
            var dst = UInt32(count)
            regs[count] = dst
            count += 1
            if lo == 0 or hi == 0:
                # Two adjacent 8-byte frame slots, never guest linear memory.
                var slot = min(a, b)
                if lo != 0 or hi != 0 or abs(a - b) != 1 or slot % 2 != 0:
                    return
                code.append(0x3DC002E0 | (UInt32(slot // 2) << 10) | dst)
                if a > b:
                    code.append(0x6E004000 | (dst << 16) | (dst << 5) | dst)
                scalar += 2
            elif lo == hi:
                code.append(0x4E080400 | (lo << 5) | dst)  # DUP
            else:
                # ZIP1 into the low source preserves its scalar bits. Only its
                # high half becomes a cached copy of the second scalar.
                var zip = UInt32(0x4EC03800) | (hi << 16) | (lo << 5)
                var mask = (UInt32(1) << lo) | (UInt32(1) << hi)
                if (loop.start >= 0 and (loop.writes & mask) == 0
                        and (pending[Int(lo)] == 0 or pending[Int(lo)] == hi)):
                    if pending[Int(lo)] == 0:
                        hoist.append(zip | lo)
                        pending[Int(lo)] = hi
                    regs[count - 1] = lo
                else:
                    code.append(zip | dst)
        # The terminal reduction costs one instruction either way. Direct
        # scalar producers can already write locals, so charge for extracting
        # both lanes when pairing two assignments. Permit an equal instruction
        # count for independent assignments that share FP execution lanes.
        var extra = 0 if first < 0 else 2
        if count != 1 or regs[0] != 0 or len(code) + extra > scalar:
            return
        if len(code) + extra == scalar and first < 0:
            return
        partners = pending^
        for j in range(len(hoist)):
            self.packs.append(_Pack(loop.start, hoist[j]))
        self.groups.append(NeonGroup(begin, end, first, second, code^))

    def enter_loop(mut self, mut words: List[UInt32], pc: Int, live: Bool):
        while self.next_pack < len(self.packs) and self.packs[self.next_pack].loop_pc <= pc:
            ref pack = self.packs[self.next_pack]
            if live and pack.loop_pc == pc and pack.word != 0:
                words.append(pack.word)
            self.next_pack += 1
