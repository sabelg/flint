"""Exact per-fetched-opcode Wasm fuel, shared by both native backends."""
from flint.wasm_jit.types import (
    jit_skip_immediate,
    jit_read_u32_leb,
)


def skip_immediate(code: List[UInt8], mut pc: Int, op: UInt8):
    jit_skip_immediate(code, pc, op)


def _terminal(op: UInt8) -> Bool:
    # Include the terminal opcode in its own charge. Nothing earlier in
    # the span can trap, change guest-visible state, call or transfer control.
    # Plain block has no incoming edge. Its end does, just after the delimiter.
    return (
        op == 0x00
        or (op >= 0x03 and op <= 0x05)
        or (op >= 0x0B and op <= 0x13)
        or (op >= 0x24 and op <= 0x26)
        or (op >= 0x28 and op <= 0x3E)
        or op == 0x40
        or (op >= 0x6D and op <= 0x70)
        or (op >= 0x7F and op <= 0x82)
        or (op >= 0xA8 and op <= 0xAB)
        or (op >= 0xAE and op <= 0xB1)
    )


struct WasmFuelPlan(Movable):
    """The first PC of a span pays for it. Other byte offsets have zero cost.

    A short budget must trap before the terminal opcode. Its affordable prefix
    has no visible effects, so a single failure edge can consume the remainder.
    Incoming branches to loop bodies and past else/end land on a fresh charge.
    """

    var cost: List[Int]

    def __init__(
        out self,
        code: List[UInt8],
        changes: List[Tuple[Int, Int]] = List[Tuple[Int, Int]](),
    ):
        self.cost = List[Int](length=len(code), fill=0)
        var pc = 0
        var start = 0
        var change = 0
        var count = 0
        while pc < len(code):
            if change < len(changes) and changes[change][0] == pc:
                count += changes[change][1]
                change += 1
            var op = code[pc]
            pc += 1
            count += 1
            var terminal = _terminal(op)
            if op == 0xFC:
                # Saturating conversions are pure. Bulk memory is an effect.
                var pos = pc
                terminal = jit_read_u32_leb(code, pos) >= 8
            elif op == 0xFD:
                # Only v128.load and v128.store can fault or write memory.
                var pos = pc
                var sub = jit_read_u32_leb(code, pos)
                terminal = sub == 0 or sub == 11
            jit_skip_immediate(code, pc, op)
            if terminal or pc >= len(code):
                self.cost[start] = count
                start = pc
                count = 0
