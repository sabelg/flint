"""Schedule independent f64 expressions within a checked ARM64 load group.

The graph is bounded and local to a straight-line region. All guest loads have
the same unmodified i32 base. A single widened guard precedes every instruction
in the region. No calls, other traps, stores or control transfers can intervene.
"""
from flint.wasm_jit.types import (
    WASM_VT_F64, WASM_VT_I32, jit_read_u32_leb, jit_read_u64_le,
)
from flint.wasm_jit.arm64_ranges import skip_immediate
from flint.wasm_jit.arm64_neon import NeonPlan, _binary, _unary, _inner_loops, _Loop, _Pack


# Node indices refer to earlier definitions, including a local.tee's exact
# value at that point in the program. No algebraic reassociation is allowed.
@fieldwise_init
struct _Value(Copyable, ImplicitlyCopyable, Movable):
    var op: UInt8
    var a: Int
    var b: Int
    var level: Int
    var dest: Int
    var reg: Int
    var last: Int
    var broadcast: Bool


struct _Region(Movable):
    var start: Int
    var end: Int
    var base: Int
    var limit: UInt32
    var nodes: List[_Value]
    var results: List[Int]
    var words: List[UInt32]
    var needs_emission: Bool

    def __init__(out self, pc: Int):
        self.start = pc
        self.end = pc
        self.base = -1
        self.limit = 0
        self.nodes = List[_Value]()
        self.results = List[Int]()
        self.words = List[UInt32]()
        self.needs_emission = False

    def parse(
        mut self, code: List[UInt8], kinds: List[UInt8],
        mut values: List[Int], mut touched: List[Int],
    ) -> Bool:
        var pc = self.start
        var loads = 0
        var math = 0
        while pc < len(code) and len(self.nodes) < 96 and pc - self.start < 1024:
            var start = pc
            var op = code[pc]
            pc += 1
            var a: Int
            var b = -1
            var level = 0
            if op >= 0x20 and op <= 0x22:
                var idx = Int(jit_read_u32_leb(code, pc))
                if idx >= len(kinds):
                    return False
                if kinds[idx] == WASM_VT_I32 and op == 0x20 and pc < len(code) and code[pc] == 0x2B:
                    if self.base != -1 and self.base != idx:
                        pc = start
                        break
                    self.base = idx
                    pc += 1
                    _ = jit_read_u32_leb(code, pc)
                    a = Int(jit_read_u32_leb(code, pc))
                    if a > 32760 or a % 8 != 0:
                        return False
                    self.limit = max(self.limit, UInt32(a + 8))
                    op = 0x2B
                    loads += 1
                elif kinds[idx] != WASM_VT_F64:
                    pc = start
                    break
                elif op == 0x20:
                    if values[idx] != -1:
                        self.results.append(values[idx])
                        continue
                    touched.append(idx)
                    values[idx] = len(self.nodes)
                    a = idx
                else:
                    if len(self.results) == 0:
                        return False
                    var value = self.results[len(self.results) - 1]
                    # Never overwrite a live input to the graph or give one
                    # computed value multiple externally visible destinations.
                    if values[idx] >= 0:
                        if self.nodes[values[idx]].op == 0x20:
                            return False
                        self.nodes[values[idx]].dest = -1
                    if self.nodes[value].dest >= 0 or self.nodes[value].op == 0x20:
                        return False
                    if values[idx] < 0:
                        touched.append(idx)
                    values[idx] = value
                    self.nodes[value].dest = idx
                    if op == 0x21:
                        _ = self.results.pop()
                    continue
            elif op == 0x44:
                a = pc
                pc += 8
            elif op == 0x99 or op == 0x9A or op == 0x9F or (op >= 0xA0 and op <= 0xA3):
                if op >= 0xA0:
                    if len(self.results) < 2:
                        return False
                    b = self.results.pop()
                    level = self.nodes[b].level
                if len(self.results) == 0:
                    return False
                a = self.results.pop()
                level = max(level, self.nodes[a].level) + 1
                math += 1
            else:
                pc = start
                break
            self.results.append(len(self.nodes))
            self.nodes.append(_Value(op, a, b, level, -1, -1, -1, False))
        if loads < 2 or math < 4 or len(self.nodes) == 96 or pc - self.start >= 1024:
            return False
        if len(self.results) != 0:
            if len(self.results) != 2 or pc >= len(code) or code[pc] < 0x61 or code[pc] > 0x66:
                return False
        self.end = pc
        return True

    def pair(
        self, x: Int, y: Int, mut mates: List[Int], mut high: List[Bool],
        mut changes: List[Int],
    ) -> Bool:
        # The transaction is committed only if the entire pair is legal.
        # Each successful join has equal depth, so no lane depends on its peer.
        if x == y:
            return False
        if mates[x] >= 0 or mates[y] >= 0:
            return mates[x] == y and not high[x]
        var one = self.nodes[x]
        var two = self.nodes[y]
        if one.op != two.op or one.level != two.level:
            return False
        if one.op == 0x2B:
            # No gap, widening past the proven end, or unencodable displacement.
            if two.a != one.a + 8 or (one.a > 255 and one.a % 16 != 0):
                return False
        elif one.op == 0x20:
            pass
        elif one.op < 0x99:
            return False
        else:
            if one.a == two.a:
                if one.op != 0xA2 or one.b == two.b or self.nodes[one.a].op != 0x2B:
                    return False
            elif not self.pair(one.a, two.a, mates, high, changes):
                return False
            if one.b >= 0:
                if one.b == two.b:
                    if one.op != 0xA2:
                        return False
                elif not self.pair(one.b, two.b, mates, high, changes):
                    return False
        mates[x] = y
        mates[y] = x
        high[y] = True
        changes.append(x)
        return True

    def try_pair(self, x: Int, y: Int, mut mates: List[Int], mut high: List[Bool]):
        if x == y or mates[x] >= 0 or mates[y] >= 0 or self.nodes[x].level == 0:
            return
        var changes = List[Int]()
        if not self.pair(x, y, mates, high, changes):
            for i in range(len(changes)):
                var lo = changes[i]
                var hi = mates[lo]
                high[hi] = False
                mates[hi] = -1
                mates[lo] = -1

    def build(
        mut self, code: List[UInt8], reader: List[Int], pinned: List[UInt32],
        literals: List[UInt64], loop: _Loop, mut partners: Array[UInt32, 32],
        mut packs: List[_Pack],
    ) -> Bool:
        if pinned[self.base] == 0:
            return False
        var n = len(self.nodes)
        var mates = List[Int](length=n, fill=-1)
        var high = List[Bool](length=n, fill=False)
        var outputs = List[Int]()
        for i in range(n):
            ref v = self.nodes[i]
            if v.dest >= 0 and reader[v.dest] == -1:
                v.dest = -1
            if v.dest >= 0:
                if pinned[v.dest] == 0 or v.op == 0x44:
                    return False
                outputs.append(i)
            if v.op == 0x20:
                if pinned[v.a] == 0:
                    return False
                v.reg = Int(pinned[v.a])
            elif v.op == 0x44:
                var pos = v.a
                var bits = jit_read_u64_le(code, pos)
                for j in range(len(literals)):
                    if literals[j] == bits:
                        v.reg = 23 - j
                if v.reg < 0:
                    return False

        # Prefer larger trees and shared subexpressions. A second reduction
        # can reuse products already paired for the first reduction.
        for i in range(n - 1, -1, -1):
            var v = self.nodes[i]
            if mates[i] < 0 and v.op == 0xA0:
                self.try_pair(v.a, v.b, mates, high)
        # Consecutive independent outputs may be separated by assignments
        # to intermediates. Prefer the order of adjacent source fields.
        for i in range(len(outputs) - 1, -1, -1):
            var x = outputs[i]
            if mates[x] < 0 and self.nodes[x].level >= 2:
                for j in range(i - 1, max(-1, i - 12), -1):
                    var y = outputs[j]
                    if self.nodes[y].level == self.nodes[x].level:
                        self.try_pair(x, y, mates, high)
                        self.try_pair(y, x, mates, high)
                        if mates[x] >= 0:
                            break

        # Issue independent chains at the same depth together. Compute live
        # intervals in *instruction* order. Waiting until the end of a level
        # to recycle scratch registers needlessly forces large trees to spill.
        var depth = 0
        var vector_ops = 0
        var scalar_cost = 0
        for i in range(n):
            if self.nodes[i].level > 0 or self.nodes[i].op == 0x2B:
                scalar_cost += 1
            depth = max(depth, self.nodes[i].level)
            if high[i] and self.nodes[i].level > 0:
                vector_ops += 1
        if vector_ops < 2:
            return False
        # Within each level, start the longest remaining dependency chain
        # first. Both lanes share one instruction and one scheduling priority.
        var height = List[Int](length=n, fill=0)
        for level in range(depth, 0, -1):
            for i in range(n):
                var v = self.nodes[i]
                if v.level != level:
                    continue
                var weight = height[i]
                if mates[i] >= 0:
                    weight = max(weight, height[mates[i]])
                    height[i] = weight
                height[v.a] = max(height[v.a], weight + 1)
                if v.b >= 0:
                    height[v.b] = max(height[v.b], weight + 1)

        # All reads are inside the same checked range. Issue adjacent
        # scalar loads together, before arithmetic or vector shuffles.
        var order = List[Int](capacity=n)
        for i in range(n):
            if self.nodes[i].op == 0x2B and mates[i] < 0:
                var pos = len(order)
                order.append(i)
                while pos > 0 and self.nodes[order[pos - 1]].a > self.nodes[i].a:
                    order[pos] = order[pos - 1]
                    pos -= 1
                order[pos] = i
        var scalar_loads = len(order)
        for level in range(depth + 1):
            var first = len(order)
            for i in range(n):
                if high[i] or self.nodes[i].level != level:
                    continue
                if level == 0 and self.nodes[i].op == 0x2B and mates[i] < 0:
                    continue
                var pos = len(order)
                order.append(i)
                while level > 0 and pos > first and height[order[pos - 1]] < height[i]:
                    order[pos] = order[pos - 1]
                    pos -= 1
                order[pos] = i
        for pos in range(len(order)):
            var i = order[pos]
            var v = self.nodes[i]
            if v.level > 0:
                self.nodes[v.a].last = pos
                if mates[i] >= 0 and mates[v.a] < 0 and self.nodes[mates[i]].a == v.a:
                    self.nodes[v.a].broadcast = True
                if v.b >= 0:
                    self.nodes[v.b].last = pos
        for k in range(len(self.results)):
            self.nodes[self.results[k]].last = len(order)
        for i in range(n):
            if high[i]:
                var low = mates[i]
                self.nodes[low].last = max(self.nodes[low].last, self.nodes[i].last)

        # Only the three scratch and eight empty expression registers are
        # borrowed. Refuse a schedule if any live interval would spill.
        var busy = Array[Int, 11](fill=-1)
        # A contiguous prefix of shared left factors can use one LDnR.
        # Allocate these live inputs to consecutive scratch registers.
        var splats = 0
        for pos in range(scalar_loads):
            ref input = self.nodes[order[pos]]
            if pos < 3 and pos == splats and input.broadcast and input.a == pos * 8 and input.dest < 0:
                splats += 1
            else:
                input.broadcast = False
        var pending = partners.copy()
        var extra = List[_Pack]()
        for pos in range(len(order)):
            var i = order[pos]
            var v = self.nodes[i]
            var hi = mates[i]
            var dst = v.reg
            if v.dest >= 0:
                dst = Int(pinned[v.dest])
            if v.op == 0x20 and hi >= 0:
                var other = UInt32(self.nodes[hi].reg)
                var mask = (UInt32(1) << UInt32(dst)) | (UInt32(1) << other)
                var zip = UInt32(0x4EC03800) | (other << 16) | (UInt32(dst) << 5)
                if (loop.start >= 0 and (loop.writes & mask) == 0
                        and (pending[dst] == 0 or pending[dst] == other)):
                    if pending[dst] == 0:
                        extra.append(_Pack(loop.start, zip | UInt32(dst)))
                        pending[dst] = other
                else:
                    dst = -1
            if dst < 0:
                for slot in range(11):
                    if busy[slot] < pos:
                        busy[slot] = v.last
                        dst = slot if slot < 3 else slot + 21
                        break
                if dst < 0:
                    return False
            self.nodes[i].reg = dst
            if hi >= 0:
                self.nodes[hi].reg = dst
            if pos < splats:
                if dst != pos:
                    return False
                if pos == 0:
                    var replicate: Array[UInt32, 3] = [0x4D40CC20, 0x4D60CC20, 0x4D40EC20]
                    self.words.append(replicate[splats - 1])
                continue
            if pos < scalar_loads and pos > splats and v.a <= 512 and len(self.words) > 0:
                # LDP Dlo, Dhi, [x1, #imm7 * 8]. Match only a scalar
                # predecessor, with two distinct destinations.
                var prev = self.words[len(self.words) - 1]
                var offset = UInt32(v.a >> 3)
                if (offset != 0 and (prev & 31) != UInt32(dst)
                        and (prev & 0xFFFF_FFE0) == (0xFD400020 | ((offset - 1) << 10))):
                    self.words[len(self.words) - 1] = (
                        0x6D400020 | ((offset - 1) << 15) | (UInt32(dst) << 10) | (prev & 31)
                    )
                    continue
            if not self.emit_node(i, v, UInt32(dst), mates, high, pinned):
                return False
        for k in range(len(self.results)):
            var idx = self.results[k]
            if high[idx]:
                return False
            self.results[k] = self.nodes[idx].reg
        # Do not pay more for shuffles and extraction than we save in
        # loads and arithmetic, even on the first trip through the loop.
        if len(self.words) + len(extra) >= scalar_cost:
            return False
        partners = pending^
        packs.extend(extra^)
        return True

    def forward_packs(
        mut self, code: List[UInt8], kinds: List[UInt8], pinned: List[UInt32],
        reader: List[Int], consumer: Int, loop: _Loop, first: Int, mut packs: List[_Pack],
        inputs: Array[UInt32, 32],
    ) -> Bool:
        # The producer must dominate the loop. Cross only opening void
        # blocks and integer initialization, never a join, call or FP write.
        if len(self.words) == 0 or len(self.results) != 0 or self.end > loop.start:
            return False
        var pc = self.end
        while pc < loop.start:
            var op = code[pc]
            pc += 1
            if op == 0x02 and code[pc] == 0x40:
                pc += 1
            elif op == 0x41:
                skip_immediate(code, pc, op)
                if pc >= loop.start or code[pc] != 0x21:
                    return False
                pc += 1
                var idx = Int(jit_read_u32_leb(code, pc))
                if idx >= len(kinds) or kinds[idx] != WASM_VT_I32:
                    return False
            else:
                return False
        if pc != loop.start:
            return False

        # A high scalar can disappear only if every external read is in
        # this consumer. No other graph or scalar path may depend on it.
        var sole_reader = Array[Bool, 32](fill=False)
        var load_only = Array[Bool, 32](fill=False)
        for i in range(len(self.nodes)):
            var v = self.nodes[i]
            if v.dest >= 0 and reader[v.dest] == consumer:
                var reg = Int(pinned[v.dest])
                sole_reader[reg] = True
                load_only[reg] = v.op == 0x2B and v.last < 0

        # Record the source of each MOV Dhi,Vlo.D[1]. Only pinned outputs
        # survive to loop entry. A scratch vector cannot be forwarded.
        var parent = Array[Int, 32](fill=-1)
        var extract = Array[Int, 32](fill=-1)
        for i in range(len(self.words)):
            var word = self.words[i]
            if (word & 0xFFFFFC00) == 0x5E180400:
                var src = Int((word >> 5) & 31)
                var dst = Int(word & 31)
                if src >= 3 and src < 24:
                    parent[dst] = src
                    extract[dst] = i

        var changed = False
        var transposes = List[UInt32]()
        for j in range(first, len(packs)):
            var pack = packs[j].word
            var lo = Int(pack & 31)
            var hi = Int((pack >> 16) & 31)
            if parent[hi] == lo:
                # The producer already wrote the requested vector.
                if sole_reader[hi] and inputs[hi] == UInt32(lo):
                    self.words[extract[hi]] = 0
            elif parent[lo] >= 0 and parent[hi] >= 0:
                # Transpose high lanes before ZIP1 overwrites either input.
                transposes.append(0x4EC07800 | (UInt32(parent[hi]) << 16)
                                  | (UInt32(parent[lo]) << 5) | UInt32(lo))
                self.words[extract[lo]] = 0
                if sole_reader[hi] and inputs[hi] == UInt32(lo):
                    self.words[extract[hi]] = 0
            elif load_only[hi] and inputs[hi] == UInt32(lo):
                # LDP Dlo,Dhi,[X1,#off] -> LDR Qlo,[X1,#off]. The
                # adjacent 16 bytes are covered by the original guard.
                var found = False
                for k in range(len(self.words)):
                    var w = self.words[k]
                    if (w & 0xFFE07FFF) != (0x6D400020 | (UInt32(hi) << 10) | UInt32(lo)):
                        continue
                    var off = ((w >> 15) & 63) << 3
                    if off % 16 == 0:
                        self.words[k] = 0x3DC00020 | ((off >> 4) << 10) | UInt32(lo)
                    elif off < 256:
                        self.words[k] = 0x3CC00020 | (off << 12) | UInt32(lo)
                    else:
                        continue
                    found = True
                    break
                if not found:
                    continue
            else:
                continue
            packs[j].word = 0
            changed = True
        if changed:
            var kept = 0
            for j in range(len(self.words)):
                if self.words[j] != 0:
                    self.words[kept] = self.words[j]
                    kept += 1
            while len(self.words) > kept:
                _ = self.words.pop()
            self.words.extend(transposes^)
        return changed

    def emit_node(
        mut self, i: Int, v: _Value, dst: UInt32, mates: List[Int],
        high: List[Bool], pinned: List[UInt32],
    ) -> Bool:
        var hi = mates[i]
        var pair = hi >= 0
        if v.op == 0x20:
            if pair and dst != UInt32(v.reg):
                var other = pinned[self.nodes[hi].a]
                self.words.append(0x4EC03800 | (other << 16) | (UInt32(v.reg) << 5) | dst)
            return True
        if v.op == 0x44:
            return True
        if v.op == 0x2B:
            var off = UInt32(v.a)
            if not pair:
                self.words.append(0xFD400020 | ((off >> 3) << 10) | dst)
            elif off % 16 == 0:
                self.words.append(0x3DC00020 | ((off >> 4) << 10) | dst)
            else:
                self.words.append(0x3CC00020 | (off << 12) | dst)
        else:
            if high[v.a]:
                return False
            var lhs = UInt32(self.nodes[v.a].reg)
            if v.b < 0:
                var unary = _unary(Int(v.op))
                if not pair:
                    unary = UInt32(0x1E60C000 if v.op == 0x99 else (0x1E614000 if v.op == 0x9A else 0x1E61C000))
                self.words.append(unary | (lhs << 5) | dst)
            elif pair:
                var rhs = UInt32(self.nodes[v.b].reg)
                if self.nodes[hi].b == v.b:
                    # FMUL by element keeps the ordered left operand intact.
                    var lane = UInt32(0x800) if high[v.b] else UInt32(0)
                    self.words.append(0x4FC09000 | lane | (rhs << 16) | (lhs << 5) | dst)
                else:
                    if self.nodes[hi].a == v.a and not self.nodes[v.a].broadcast:
                        # Broadcast into the destination rather than swapping
                        # FP operands (including the NaN propagation order).
                        self.words.append(0x4E080400 | (lhs << 5) | dst)
                        lhs = dst
                    self.words.append(_binary(Int(v.op)) | (rhs << 16) | (lhs << 5) | dst)
            elif v.op == 0xA0 and mates[v.a] == v.b:
                self.words.append(0x7E70D800 | (lhs << 5) | dst)
            else:
                if high[v.b]:
                    return False
                var rhs = UInt32(self.nodes[v.b].reg)
                var scalar: Array[UInt32, 4] = [0x1E602800, 0x1E603800, 0x1E600800, 0x1E601800]
                self.words.append(scalar[Int(v.op) - 0xA0] | (rhs << 16) | (lhs << 5) | dst)
        if pair and self.nodes[hi].dest >= 0:
            self.words.append(0x5E180400 | (dst << 5) | pinned[self.nodes[hi].dest])
        return True


struct FloatSchedule:
    var regions: List[_Region]
    var reader: List[Int]
    var packs: List[_Pack]
    var next: Int
    var pack_index: Int
    var loop_width: UInt32

    def __init__(out self, code: List[UInt8], kinds: List[UInt8]):
        self.regions = List[_Region]()
        self.packs = List[_Pack]()
        self.next = 0
        self.pack_index = 0
        self.loop_width = 0
        # -1 means no outside reads, -2 means scalar or multiple readers.
        # Otherwise the index identifies the sole consuming region.
        self.reader = List[Int](length=len(kinds), fill=-1)
        if WASM_VT_F64 not in kinds or UInt8(0x2B) not in code:
            return
        # Clear only modified entries between candidates. A large local
        # space must not multiply the cost of every failed pattern match.
        var values = List[Int](length=len(kinds), fill=-1)
        var touched = List[Int]()
        var pc = 0
        while pc < len(code):
            var start = pc
            var op = code[pc]
            pc += 1
            if op == 0x20:
                var idx = Int(jit_read_u32_leb(code, pc))
                if idx >= len(kinds):
                    continue
                if kinds[idx] == WASM_VT_I32 and pc < len(code) and code[pc] == 0x2B:
                    var region = _Region(start)
                    var accepted = region.parse(code, kinds, values, touched)
                    for i in range(len(touched)):
                        values[touched[i]] = -1
                    touched.clear()
                    if accepted:
                        # Every omitted local read was resolved to a definition
                        # in this very region, even if it later lowers scalar.
                        for j in range(len(region.nodes)):
                            var node = region.nodes[j]
                            if node.op == 0x20:
                                self.reader[node.a] = len(self.regions) if self.reader[node.a] == -1 else -2
                        pc = region.end
                        self.regions.append(region^)
                        continue
                self.reader[idx] = -2
            elif op >= 0x02 and op <= 0x04:
                pc += 1
            else:
                skip_immediate(code, pc, op)

    def plan(
        mut self, code: List[UInt8], kinds: List[UInt8], pinned: List[UInt32],
        literals: List[UInt64], mut neon: NeonPlan, forward: Bool,
    ):
        if len(self.regions) == 0:
            return
        var loops = _inner_loops(code, kinds, pinned)
        var index = 0
        var pack = 0
        var partners = Array[UInt32, 32](fill=0)
        for i in range(len(self.regions)):
            ref region = self.regions[i]
            while index < len(loops) and region.start >= loops[index].end:
                index += 1
                partners = Array[UInt32, 32](fill=0)
            var first = len(self.packs)
            var loop = _Loop(-1, -1, 0)
            if index < len(loops) and region.start > loops[index].start:
                loop = loops[index]
                # Share the high halves reserved by the expression planner.
                while pack < len(neon.packs) and neon.packs[pack].loop_pc <= loop.start:
                    if neon.packs[pack].loop_pc == loop.start:
                        var word = neon.packs[pack].word
                        partners[Int(word & 31)] = (word >> 16) & 31
                        # One owner for the loop's preheader. Both planners
                        # may need the same pair, including on scalar fallback.
                        self.packs.append(neon.packs[pack])
                        neon.packs[pack].word = 0
                    pack += 1
            if not region.build(code, self.reader, pinned, literals, loop, partners, self.packs):
                region.words.clear()
                continue
            if loop.start >= 0 and region.limit < 4096 and self.loop_width == 0:
                self.loop_width = region.limit
            if forward and i > 0 and first < len(self.packs):
                # A planned pack may also serve a different expression.
                # Only eliminate a scalar if this graph actually reads it
                # from the high half of the corresponding pinned register.
                var inputs = Array[UInt32, 32](fill=0)
                for j in range(len(self.regions[i].nodes)):
                    var v = self.regions[i].nodes[j]
                    if v.op == 0x20:
                        inputs[Int(pinned[v.a])] = UInt32(v.reg)
                if self.regions[i - 1].forward_packs(
                    code, kinds, pinned, self.reader, i, loop, first, self.packs, inputs
                ):
                    self.regions[i - 1].needs_emission = True
                    self.regions[i].needs_emission = True

    def missing_link(self) -> Bool:
        for i in range(len(self.regions)):
            if self.regions[i].needs_emission:
                return True
        return False

    def enter_loop(mut self, mut words: List[UInt32], pc: Int, live: Bool):
        while self.pack_index < len(self.packs) and self.packs[self.pack_index].loop_pc <= pc:
            ref pack = self.packs[self.pack_index]
            if live and pack.loop_pc == pc and pack.word != 0:
                words.append(pack.word)
            self.pack_index += 1
