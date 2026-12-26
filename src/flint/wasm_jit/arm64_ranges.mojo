"""Conservative range proofs for Wasm32 counted loops before ARM64 emission."""
from flint.wasm_jit.types import (
    WASM_BT_VOID, jit_read_i32_leb, jit_read_u32_leb,
)
from flint.wasm_jit.metering import skip_immediate


def _take(code: List[UInt8], mut pc: Int, op: UInt8) -> Bool:
    if pc >= len(code) or code[pc] != op:
        return False
    pc += 1
    return True


def _uleb(mut result: List[UInt8], var value: Int):
    while value >= 128:
        result.append(UInt8(value & 127) | 128)
        value >>= 7
    result.append(UInt8(value))


def _sleb32(mut result: List[UInt8], var value: Int):
    while True:
        var part = UInt8(value & 127)
        value >>= 7
        if (value == 0 and part < 64) or (value == -1 and part >= 64):
            result.append(part)
            return
        result.append(part | 128)


def _fold(
    code: List[UInt8], touches: List[Int], var pc: Int,
    mut output: List[UInt8], mut copied: Int, mut costs: List[Tuple[Int, Int]],
):
    """Prove a single-entry increasing induction variable, then share derived bases.

    The loop exits when next == limit. Prove the limit is reached exactly
    before any wrap. Only a single, unconditional update may feed the backedge.
    All matching and rewriting is local to the emitter. Unknown shapes keep
    their original Wasm operations and individually checked addresses.
    """
    var init_pc = pc
    var initial = Int(UInt32(jit_read_i32_leb(code, pc)))
    var after_init = pc
    if not _take(code, pc, 0x21):
        return
    var iv = Int(jit_read_u32_leb(code, pc))
    var enclosed = pc < len(code) and code[pc] == 0x02
    while _take(code, pc, 0x02):
        if not _take(code, pc, WASM_BT_VOID):
            return
    if not _take(code, pc, 0x03) or not _take(code, pc, WASM_BT_VOID):
        return
    var nested = _take(code, pc, 0x02)
    if nested and not _take(code, pc, WASM_BT_VOID):
        return
    var update = pc
    if not _take(code, pc, 0x20) or Int(jit_read_u32_leb(code, pc)) != iv or not _take(code, pc, 0x41):
        return
    var step = Int(jit_read_i32_leb(code, pc))
    if step <= 0 or not _take(code, pc, 0x6A) or not _take(code, pc, 0x22):
        return
    var tee_index = pc
    var nxt = Int(jit_read_u32_leb(code, pc))
    var after_tee = pc
    if nxt == iv or not _take(code, pc, 0x41):
        return
    var limit = Int(UInt32(jit_read_i32_leb(code, pc)))
    if limit <= initial or (limit - initial) % step != 0:
        return
    var exit_defines_iv = False
    var exit_arm = 0
    var exit_end = 0
    var exits_parent = False
    if nested:
        # br_if 0 on ne skips the exit arm. That arm must leave this loop.
        if not _take(code, pc, 0x47) or not _take(code, pc, 0x0D) or jit_read_u32_leb(code, pc) != 0:
            return
        exit_arm = pc
        while _take(code, pc, 0x41):
            _ = jit_read_i32_leb(code, pc)
            if not _take(code, pc, 0x21):
                return
            if Int(jit_read_u32_leb(code, pc)) == iv:
                exit_defines_iv = True
        exit_end = pc
        if not _take(code, pc, 0x0C):
            return
        var label = jit_read_u32_leb(code, pc)
        exits_parent = label == 2
        if label < 2 or not _take(code, pc, 0x0B):
            return
    elif not _take(code, pc, 0x46) or not _take(code, pc, 0x0D) or jit_read_u32_leb(code, pc) < 1:
        return

    # Each address temp must have exactly one definition and one read in
    # the entire function. Neither can be observed outside this region.
    var start = pc
    var offsets = List[Int](length=len(touches), fill=-1)
    var low = 0x1_0000_0000
    var base = -1
    var base_start = 0
    var base_end = 0
    var pending = 0
    var after_update: Int
    while True:
        var begin = pc
        if not _take(code, pc, 0x20):
            return
        var src = Int(jit_read_u32_leb(code, pc))
        if src == nxt:
            if not _take(code, pc, 0x21) or Int(jit_read_u32_leb(code, pc)) != iv:
                return
            after_update = pc
            pc = begin
            break
        if src != iv or not _take(code, pc, 0x41):
            return
        var offset = Int(UInt32(jit_read_i32_leb(code, pc)))
        if offset + limit > 0xFFFF_FFFF or not _take(code, pc, 0x6A) or not _take(code, pc, 0x21):
            return
        var dest = Int(jit_read_u32_leb(code, pc))
        if dest == iv or dest == nxt or dest >= len(touches) or touches[dest] != 2 or offsets[dest] >= 0:
            return
        offsets[dest] = offset
        pending += 1
        if offset < low:
            low = offset
            base = dest
            base_start = begin
            base_end = pc
    if pending < 2:
        return
    var derived_ops = 4 * pending

    # Every load follows iv = next. Use that same value as its base when
    # offset - step is nonnegative and fits a scaled f64 displacement.
    # There are no intervening writes to iv. The non-wrap proof above covers
    # the original arithmetic and the rebased, widened effective address.
    var rebase = low >= step and low - step <= 32760
    var combine = rebase and touches[nxt] == 2 and (
        exit_defines_iv or touches[iv] == pending + 3
    )
    # Turn the counter into a running address only when neither exit can
    # observe its biased value. For a conditional backedge, recognize an
    # immediate overwrite on fallthrough in the enclosing void block.
    var tail = after_update
    var rotate = False
    if nested and enclosed and combine and exits_parent and exit_defines_iv:
        while tail < len(code):
            var insn = code[tail]
            tail += 1
            if insn < 0x1A:
                if (insn == 0x0D and jit_read_u32_leb(code, tail) == 0
                        and _take(code, tail, 0x0B) and _take(code, tail, 0x41)):
                    _ = jit_read_i32_leb(code, tail)
                    if _take(code, tail, 0x21) and Int(jit_read_u32_leb(code, tail)) == iv:
                        rotate = tail < len(code) and code[tail] == 0x0B
                break
            if insn == 0x20:
                if Int(jit_read_u32_leb(code, tail)) == iv:
                    break
            else:
                skip_immediate(code, tail, insn)
    var bias = low - step if rotate else 0
    if rebase:
        low = step + bias
        base = iv
    if combine:
        # The old iv is dead on both arms. Make the tee itself the update.
        pc = after_update
    var body = List[UInt8]()
    var cursor = pc
    var updated = combine
    while pc < len(code):
        var begin = pc
        var op = code[pc]
        pc += 1
        if op == 0x0D or op == 0x0C:
            if jit_read_u32_leb(code, pc) != 0 or not _take(code, pc, 0x0B):
                return
            if pending != 0 or not updated:
                return
            if rotate:
                # Keep the hot edge straight through. The old loop head's
                # exit arm runs at the end of the inner block. Record each
                # source cost on the edge that actually executed it.
                for i in range(copied, init_pc):
                    output.append(code[i])
                # Compare and load from the current address independently.
                # Advance it only after the last read, before the backedge.
                # low + limit was proven to fit in u32 for every address.
                _sleb32(output, Int(Int32(initial + low)))
                for i in range(after_init, update):
                    output.append(code[i])
                # The original seven-op test becomes four instructions.
                costs.append((len(output), 3))
                output.append(0x20)
                _uleb(output, iv)
                output.append(0x41)
                _sleb32(output, Int(Int32(limit + bias)))
                output.extend([UInt8(0x46), 0x0D, 0])
                # The enter-body edge consumed the derived addresses and
                # the two-op counter copy before the first possible fault.
                costs.append((len(output), derived_ops + 2))
                output.extend(body^)
                for i in range(cursor, begin):
                    output.append(code[i])
                # The inserted four-op update was paid at the loop head.
                costs.append((len(output), -4))
                for i in range(update, tee_index - 1):  # get iv, const step, add
                    output.append(code[i])
                output.append(0x21)
                _uleb(output, iv)
                output.extend([UInt8(0x0D), 1])
                # Only the fallthrough used to fetch the loop's end.
                costs.append((len(output), 1))
                for i in range(pc, tail):
                    output.append(code[i])
                output.extend([UInt8(0x0C), 2, 0x0B])
                for i in range(exit_arm, exit_end):
                    output.append(code[i])
                # The taken exit now falls through two closing ends.
                # Its original branch out of the outer block cost one.
                costs.append((len(output), -1))
                output.append(0x0B)
                copied = tail
                return
            if combine:
                for i in range(copied, tee_index):
                    output.append(code[i])
                _uleb(output, iv)
                copied = after_tee
            for i in range(copied, start):
                output.append(code[i])
            var removed = derived_ops - (0 if rebase else 4) + (2 if combine else 0)
            costs.append((len(output), removed))
            if not rebase:
                for i in range(base_start, base_end):
                    output.append(code[i])
            output.extend(body^)
            for i in range(cursor, pc):
                output.append(code[i])
            copied = pc
            return
        if op < 0x1A:
            return  # No other control flow or calls.
        if op == 0x21 or op == 0x22:
            var target = Int(jit_read_u32_leb(code, pc))
            if target == iv:
                if updated or op != 0x21:
                    return
                updated = True  # first instructions proved to be get next, set iv
        elif op == 0x20:
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx >= len(offsets):
                return
            if offsets[idx] < 0:
                continue
            if pc >= len(code) or code[pc] < 0x28 or code[pc] > 0x35:
                return
            var load = code[pc]
            pc += 1
            var align = Int(jit_read_u32_leb(code, pc))
            var off = Int(jit_read_u32_leb(code, pc)) + offsets[idx] - low
            if off > 0xFFFF_FFFF:
                return
            for i in range(cursor, begin):
                body.append(code[i])
            body.append(0x20)
            _uleb(body, base)
            body.append(load)
            _uleb(body, align)
            _uleb(body, off)
            cursor = pc
            pending -= 1
        else:
            skip_immediate(code, pc, op)


def fold_loop_addresses(code: List[UInt8], locals: Int) -> List[UInt8]:
    """Inspect the rewritten bytecode without its metering annotations."""
    var costs = List[Tuple[Int, Int]]()
    return fold_loop_addresses(code, locals, costs)


def fold_loop_addresses(
    code: List[UInt8], locals: Int, mut costs: List[Tuple[Int, Int]],
) -> List[UInt8]:
    """Return folded code and sparse (output PC, original opcode delta) pairs."""
    var result = List[UInt8]()
    if locals < 4 or UInt8(0x03) not in code:
        return result^
    var touches = List[Int](length=locals, fill=0)
    var candidates = List[Int]()
    var pc = 0
    while pc < len(code):
        var op = code[pc]
        pc += 1
        if op >= 0x20 and op <= 0x22:
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx >= locals:
                return result^
            touches[idx] += 1
        elif op >= 0x02 and op <= 0x04:
            pc += 1
        else:
            var operand = pc
            skip_immediate(code, pc, op)
            if op == 0x41 and pc < len(code) and code[pc] == 0x21:
                candidates.append(operand)
    var copied = 0
    for i in range(len(candidates)):
        if candidates[i] > copied:
            _fold(code, touches, candidates[i], result, copied, costs)
    if copied != 0:
        for i in range(copied, len(code)):
            result.append(code[i])
    return result^


def required_zeroes(code: List[UInt8], count: Int) -> List[Bool]:
    """A local needs its initial zero only if some read lacks a dominating write.

    A loop enters its body at least once. At an else or end, forget definitions
    made in that arm or block. This admits extra clears at joins, never a read
    of a stale register or frame slot. Each definition is popped at most once.
    """
    var needed = List[Bool](length=count, fill=False)
    var defined = List[Bool](length=count, fill=False)
    var trail = List[Int]()
    var marks = List[Int]()
    var pc = 0
    while pc < len(code):
        var op = code[pc]
        pc += 1
        if op >= 0x02 and op <= 0x04:
            marks.append(len(trail))
            pc += 1
        elif op == 0x05 or op == 0x0B:
            if len(marks) == 0:
                break
            while len(trail) > marks[len(marks) - 1]:
                defined[trail.pop()] = False
            if op == 0x0B:
                _ = marks.pop()
        elif op >= 0x20 and op <= 0x22:
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx < count and not defined[idx]:
                if op == 0x20:
                    needed[idx] = True
                else:
                    defined[idx] = True
                    trail.append(idx)
        else:
            skip_immediate(code, pc, op)
    return needed^
