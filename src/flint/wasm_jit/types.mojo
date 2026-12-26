"""Shared ABI types, trap codes, and module input descriptors for Flint's Pure-Mojo Wasm 2.0 JIT (`flint.wasm_jit`).

Architecture inspired by `cleverlang/clever-wasm` (Apache License v2.0 with LLVM Exceptions):
  - Zero C/C++ wrapper libraries (100% Pure Mojo 1.2)
  - Strict W^X executable memory (`PROT_READ|PROT_WRITE` -> `mprotect(PROT_READ|PROT_EXEC)`)
  - Exact 64-bit widened linear memory bounds checks (`ea = u64(base) + u64(offset); ea + width <= mem_size`)
  - Register-pinned deterministic fuel metering & zero-overhead `entry_sp` trap unwind
"""
from std.collections import List
from std.sys.defines import is_defined


# ---------------------------------------------------------------------------
# Structured Trap Codes (exact parity with `flint.app.mod_sandbox.TRAP_*`)
# ---------------------------------------------------------------------------

comptime WASM_TRAP_NONE: UInt64 = 0
comptime WASM_TRAP_OUT_OF_FUEL: UInt64 = 1
comptime WASM_TRAP_CAPABILITY_DENIED: UInt64 = 2
comptime WASM_TRAP_DIV_BY_ZERO: UInt64 = 3
comptime WASM_TRAP_INVALID_OP: UInt64 = 4
comptime WASM_TRAP_BOUNDS: UInt64 = 5
comptime WASM_TRAP_MEMORY_OOB: UInt64 = 6
comptime WASM_TRAP_STACK_OVERFLOW: UInt64 = 7
comptime WASM_TRAP_UNREACHABLE: UInt64 = 8
comptime WASM_TRAP_INVALID_MODULE: UInt64 = 9
comptime WASM_TRAP_SIGNATURE_INVALID: UInt64 = 10
comptime WASM_TRAP_INT_OVERFLOW: UInt64 = 11

# Wasm value / block type encodings
comptime WASM_VT_I32: UInt8 = 0x7F
comptime WASM_VT_I64: UInt8 = 0x7E
comptime WASM_VT_F32: UInt8 = 0x7D
comptime WASM_VT_F64: UInt8 = 0x7C
comptime WASM_VT_V128: UInt8 = 0x7B
comptime WASM_VT_FUNCREF: UInt8 = 0x70
comptime WASM_VT_EXTERNREF: UInt8 = 0x6F
comptime WASM_BT_VOID: UInt8 = 0x40


@always_inline
def jit_is_scalar_valtype(vt: UInt8) -> Bool:
    """Returns True iff `vt` is one of the 4 numeric scalar Wasm types supported by native JIT."""
    return vt == WASM_VT_I32 or vt == WASM_VT_I64 or vt == WASM_VT_F32 or vt == WASM_VT_F64


@always_inline
def jit_is_supported_valtype(vt: UInt8) -> Bool:
    """Returns True iff `vt` is supported by native JIT (4 numeric scalars + Wasm 2.0 `v128` SIMD)."""
    return jit_is_scalar_valtype(vt) or vt == WASM_VT_V128


@always_inline
def jit_valtype_slots(vt: UInt8) -> Int:
    """Returns the number of 8-byte vstack/local slots occupied by `vt` (2 for `v128`, 1 for scalars)."""
    return 2 if vt == WASM_VT_V128 else 1

# Hard runtime limits matching `ModSandboxVm`
# Set only by tools that run the developer's own code (`flint web run`), never for other people's mods.
comptime OWN_WASM: Bool = is_defined["FLINT_OWN_WASM"]()
comptime JIT_MAX_CALL_DEPTH: Int = 1024 if OWN_WASM else 64
comptime JIT_VSTACK_SLOTS: Int = 1 << 18 if OWN_WASM else 4096
comptime JIT_MAX_LOCALS: Int = 256
comptime JIT_MAX_PARAMS: Int = 64
comptime JIT_MAX_RESULTS: Int = 16

# Bulk-memory helper opcodes passed to `ctx.mem_bulk_fn`
comptime JIT_BULK_OP_COPY: UInt64 = 1
comptime JIT_BULK_OP_FILL: UInt64 = 2


# ---------------------------------------------------------------------------
# Fixed Byte Offsets of `WasmJitCtx` (every field is 8-byte aligned UInt64/Int)
# ---------------------------------------------------------------------------

comptime JCTX_MEM_BASE: Int = 0
comptime JCTX_MEM_SIZE: Int = 8
comptime JCTX_GLOBALS_PTR: Int = 16
comptime JCTX_FUEL: Int = 24
comptime JCTX_ARGS_PTR: Int = 32
comptime JCTX_RESULTS_PTR: Int = 40
comptime JCTX_VSTACK_PTR: Int = 48
comptime JCTX_TABLE_PTR: Int = 56
comptime JCTX_TABLE_LEN: Int = 64
comptime JCTX_FUNC_TYPES_PTR: Int = 72
comptime JCTX_CALL_DEPTH: Int = 80
comptime JCTX_TRAP_CODE: Int = 88
comptime JCTX_ENTRY_SP: Int = 96
comptime JCTX_HOST_CALL_FN: Int = 104
comptime JCTX_MEM_GROW_FN: Int = 112
comptime JCTX_MEM_BULK_FN: Int = 120
comptime JCTX_VM_ADDR: Int = 128
comptime JCTX_HOST_HANDLE: Int = 136
comptime JCTX_EXPOSED_TIDS_ADDR: Int = 144
comptime JCTX_MEM_CAP_PAGES: Int = 152
comptime JCTX_FUNC_ADDRS_PTR: Int = 160
comptime JCTX_N_IMPORTS: Int = 168
comptime JCTX_N_TOTAL_FUNCS: Int = 176
comptime JCTX_BYTES: Int = 184


struct WasmJitCtx(Copyable, ImplicitlyCopyable, Movable):
    """Flat C-ABI execution context passed in `x28` (ARM64) / `r15` (x86_64) to native JIT code.
    All 23 fields are 8-byte aligned `Int`/`UInt64`/`Int64` matching `JCTX_*` byte offsets exactly."""
    var mem_base: Int            # +0
    var mem_size: UInt64         # +8
    var globals_ptr: Int         # +16
    var fuel: Int64              # +24
    var args_ptr: Int            # +32
    var results_ptr: Int         # +40
    var vstack_ptr: Int          # +48
    var table_ptr: Int           # +56
    var table_len: UInt64        # +64
    var func_types_ptr: Int      # +72
    var call_depth: Int64        # +80
    var trap_code: UInt64        # +88
    var entry_sp: Int            # +96
    var host_call_fn: Int        # +104
    var mem_grow_fn: Int         # +112
    var mem_bulk_fn: Int         # +120
    var vm_addr: Int             # +128
    var host_handle: Int64       # +136
    var exposed_tids_addr: Int   # +144
    var mem_cap_pages: UInt64    # +152
    var func_addrs_ptr: Int      # +160
    var n_imports: UInt64        # +168
    var n_total_funcs: UInt64    # +176

    def __init__(out self):
        self.mem_base = 0
        self.mem_size = UInt64(0)
        self.globals_ptr = 0
        self.fuel = Int64(0)
        self.args_ptr = 0
        self.results_ptr = 0
        self.vstack_ptr = 0
        self.table_ptr = 0
        self.table_len = UInt64(0)
        self.func_types_ptr = 0
        self.call_depth = Int64(0)
        self.trap_code = WASM_TRAP_NONE
        self.entry_sp = 0
        self.host_call_fn = 0
        self.mem_grow_fn = 0
        self.mem_bulk_fn = 0
        self.vm_addr = 0
        self.host_handle = Int64(0)
        self.exposed_tids_addr = 0
        self.mem_cap_pages = UInt64(0)
        self.func_addrs_ptr = 0
        self.n_imports = UInt64(0)
        self.n_total_funcs = UInt64(0)


# ---------------------------------------------------------------------------
# Self-Contained Module Input Descriptors (Decoupled from `mod_sandbox.mojo`)
# ---------------------------------------------------------------------------

struct WasmJitTypeSig(Copyable, Movable):
    var params: List[UInt8]
    var results: List[UInt8]

    def __init__(out self):
        self.params = List[UInt8]()
        self.results = List[UInt8]()

    def __init__(out self, var params: List[UInt8], var results: List[UInt8]):
        self.params = params^
        self.results = results^

    def __init__(out self, *, copy: Self):
        self.params = copy.params.copy()
        self.results = copy.results.copy()

    def equals(self, other: Self) -> Bool:
        if len(self.params) != len(other.params) or len(self.results) != len(other.results):
            return False
        for i in range(len(self.params)):
            if self.params[i] != other.params[i]:
                return False
        for j in range(len(self.results)):
            if self.results[j] != other.results[j]:
                return False
        return True


struct WasmJitFuncInput(Copyable, Movable):
    var type_idx: Int
    var local_types: List[UInt8]
    var code: List[UInt8]

    def __init__(out self, type_idx: Int = 0):
        self.type_idx = type_idx
        self.local_types = List[UInt8]()
        self.code = List[UInt8]()

    def __init__(out self, *, copy: Self):
        self.type_idx = copy.type_idx
        self.local_types = copy.local_types.copy()
        self.code = copy.code.copy()


struct WasmJitModuleInput(Copyable, Movable):
    """Self-contained validated Wasm module representation consumed by ARM64 & x86_64 JIT compilers."""
    var types: List[WasmJitTypeSig]
    var import_type_indices: List[Int]
    var functions: List[WasmJitFuncInput]
    var n_globals: Int
    var global_types: List[UInt8]
    var has_memory: Bool
    var has_table: Bool

    def __init__(out self):
        self.types = List[WasmJitTypeSig]()
        self.import_type_indices = List[Int]()
        self.functions = List[WasmJitFuncInput]()
        self.n_globals = 0
        self.global_types = List[UInt8]()
        self.has_memory = False
        self.has_table = False

    def __init__(out self, *, copy: Self):
        self.types = copy.types.copy()
        self.import_type_indices = copy.import_type_indices.copy()
        self.functions = copy.functions.copy()
        self.n_globals = copy.n_globals
        self.global_types = copy.global_types.copy()
        self.has_memory = copy.has_memory
        self.has_table = copy.has_table

    def canonical_type_id(self, type_idx: Int) -> Int:
        """Structural canonical type ID (identical signatures map to the same canonical ID for `call_indirect`)."""
        if type_idx < 0 or type_idx >= len(self.types):
            return -1
        for i in range(type_idx):
            if self.types[i].equals(self.types[type_idx]):
                return i
        return type_idx

    def func_type_idx(self, global_fidx: Int) -> Int:
        var n_imp = len(self.import_type_indices)
        if global_fidx < 0:
            return -1
        if global_fidx < n_imp:
            return self.import_type_indices[global_fidx]
        var loc = global_fidx - n_imp
        if loc < len(self.functions):
            return self.functions[loc].type_idx
        return -1


# ---------------------------------------------------------------------------
# Inline LEB128 Helpers for JIT Codegen (total / non-raising on validated code)
# ---------------------------------------------------------------------------

def jit_read_u32_leb(code: List[UInt8], mut pc: Int) -> UInt32:
    var result: UInt32 = 0
    var shift: UInt32 = 0
    var n = len(code)
    var steps = 0
    while pc < n and steps < 5:
        var b = code[pc]
        pc += 1
        steps += 1
        result |= UInt32(b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    return result


def jit_read_i32_leb(code: List[UInt8], mut pc: Int) -> Int32:
    var result: Int64 = 0
    var shift: Int = 0
    var n = len(code)
    var b: UInt8 = 0
    var steps = 0
    while pc < n and steps < 5:
        b = code[pc]
        pc += 1
        steps += 1
        result |= Int64(b & 0x7F) << Int64(shift)
        shift += 7
        if (b & 0x80) == 0:
            break
    if shift < 32 and (b & 0x40) != 0:
        result |= Int64(-1) << Int64(shift)
    return Int32(result)


def jit_read_i64_leb(code: List[UInt8], mut pc: Int) -> Int64:
    var result: UInt64 = 0
    var shift: UInt64 = 0
    var n = len(code)
    var b: UInt8 = 0
    var steps = 0
    while pc < n and steps < 10:
        b = code[pc]
        pc += 1
        steps += 1
        result |= UInt64(b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            break
    if shift < 64 and (b & 0x40) != 0:
        result |= (~UInt64(0)) << shift
    return Int64(result)


def jit_read_s33_leb(code: List[UInt8], mut pc: Int) -> Int64:
    """Decodes a Wasm 2.0 `s33` signed LEB128 blocktype immediate (up to 5 bytes)."""
    var result: UInt64 = 0
    var shift: UInt64 = 0
    var n = len(code)
    var b: UInt8 = 0
    var steps = 0
    while pc < n and steps < 5:
        b = code[pc]
        pc += 1
        steps += 1
        result |= UInt64(b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            break
    if shift < 64 and (b & 0x40) != 0:
        result |= (~UInt64(0)) << shift
    return Int64(result)


def jit_sig_param_slots(sig: WasmJitTypeSig) -> Int:
    var total = 0
    for pi in range(len(sig.params)):
        total += jit_valtype_slots(sig.params[pi])
    return total


def jit_sig_result_slots(sig: WasmJitTypeSig) -> Int:
    var total = 0
    for ri in range(len(sig.results)):
        total += jit_valtype_slots(sig.results[ri])
    return total


def jit_type_sig_supported(sig: WasmJitTypeSig) -> Bool:
    """Returns True iff `sig` fits within JIT param/result slot bounds and uses only numeric/v128 valtypes."""
    var np = len(sig.params)
    var nr = len(sig.results)
    if np > JIT_MAX_PARAMS or nr > JIT_MAX_RESULTS:
        return False
    var p_slots = 0
    for pi in range(np):
        if not jit_is_supported_valtype(sig.params[pi]):
            return False
        p_slots += jit_valtype_slots(sig.params[pi])
    var r_slots = 0
    for ri in range(nr):
        if not jit_is_supported_valtype(sig.results[ri]):
            return False
        r_slots += jit_valtype_slots(sig.results[ri])
    if p_slots > JIT_MAX_PARAMS or r_slots > JIT_MAX_RESULTS:
        return False
    return True


def jit_decode_blocktype(
    mod: WasmJitModuleInput, code: List[UInt8], mut pc: Int
) -> Tuple[Bool, Int, Int]:
    """Decodes a Wasm 2.0 blocktype (`0x40`, numeric/`v128` valtype, or `s33 >= 0` type index).
    Returns `(ok, param_slots, result_slots)`, rejecting non-scalar ref types and arity overflows."""
    if pc >= len(code):
        return (False, 0, 0)
    var b0 = code[pc]
    if b0 == WASM_BT_VOID:
        pc += 1
        return (True, 0, 0)
    if jit_is_supported_valtype(b0):
        pc += 1
        return (True, 0, jit_valtype_slots(b0))
    if b0 == WASM_VT_FUNCREF or b0 == WASM_VT_EXTERNREF:
        pc += 1
        return (False, 0, 0)
    var tidx = Int(jit_read_s33_leb(code, pc))
    if tidx < 0 or tidx >= len(mod.types):
        return (False, 0, 0)
    ref bt_sig = mod.types[tidx]
    if not jit_type_sig_supported(bt_sig):
        return (False, 0, 0)
    return (True, jit_sig_param_slots(bt_sig), jit_sig_result_slots(bt_sig))


def jit_read_u32_le(code: List[UInt8], mut pc: Int) -> UInt32:
    if pc + 4 > len(code):
        pc = len(code)
        return UInt32(0)
    var v = (
        UInt32(code[pc])
        | (UInt32(code[pc + 1]) << 8)
        | (UInt32(code[pc + 2]) << 16)
        | (UInt32(code[pc + 3]) << 24)
    )
    pc += 4
    return v


def jit_read_u64_le(code: List[UInt8], mut pc: Int) -> UInt64:
    var lo = UInt64(jit_read_u32_le(code, pc))
    var hi = UInt64(jit_read_u32_le(code, pc))
    return lo | (hi << 32)


def jit_skip_immediate(code: List[UInt8], mut pc: Int, op: UInt8):
    """Advance over a validated opcode's operands, including s33 types and SIMD."""
    if op >= 0x02 and op <= 0x04:
        _ = jit_read_s33_leb(code, pc)
    elif op == 0x0E:
        var count = Int(jit_read_u32_leb(code, pc))
        for _ in range(min(count + 1, len(code) - pc)):
            _ = jit_read_u32_leb(code, pc)
    elif op == 0x0C or op == 0x0D or op == 0x10 or op == 0x12 or (op >= 0x20 and op <= 0x26) or op == 0xD2:
        _ = jit_read_u32_leb(code, pc)
    elif op == 0xD0:
        pc += 1
    elif op == 0xD1:
        pass
    elif op == 0x11 or op == 0x13:
        _ = jit_read_u32_leb(code, pc)
        _ = jit_read_u32_leb(code, pc)
    elif op == 0x1C:
        var nv = Int(jit_read_u32_leb(code, pc))
        pc += nv
    elif op >= 0x28 and op <= 0x3E:
        _ = jit_read_u32_leb(code, pc)
        _ = jit_read_u32_leb(code, pc)
    elif op == 0x3F or op == 0x40:
        pc += 1
    elif op == 0x41:
        _ = jit_read_i32_leb(code, pc)
    elif op == 0x42:
        _ = jit_read_i64_leb(code, pc)
    elif op == 0x43:
        pc += 4
    elif op == 0x44:
        pc += 8
    elif op == 0xFC:
        var sub = Int(jit_read_u32_leb(code, pc))
        if sub == 10:
            pc += 2
        elif sub == 11:
            pc += 1
        elif sub == 8:
            _ = jit_read_u32_leb(code, pc)
            pc += 1
        elif sub == 9 or sub == 13 or (sub >= 15 and sub <= 17):
            _ = jit_read_u32_leb(code, pc)
        elif sub == 12 or sub == 14:
            _ = jit_read_u32_leb(code, pc)
            _ = jit_read_u32_leb(code, pc)
    elif op == 0xFD:
        var sub = Int(jit_read_u32_leb(code, pc))
        if sub == 0 or sub == 11:
            _ = jit_read_u32_leb(code, pc)
            _ = jit_read_u32_leb(code, pc)
        elif sub == 12 or sub == 13:
            pc += 16
        elif sub >= 21 and sub <= 34:
            pc += 1


def jit_count_entry_bb_ops(code: List[UInt8]) -> Int:
    """Counts Wasm instructions in the function's entry basic block (capped to `[1, 255]`)
    for single-instruction prologue fuel metering matching interpreter per-op quotas."""
    var pc = 0
    var n = len(code)
    var count = 0
    while pc < n and count < 255:
        var op = code[pc]
        pc += 1
        count += 1
        # Stop at structured control-flow boundaries (including loop/block/if/br/return/return_call/end)
        if (
            op == 0x00
            or (op >= 0x02 and op <= 0x05)
            or (op >= 0x0B and op <= 0x0F)
            or op == 0x12
            or op == 0x13
        ):
            break
        jit_skip_immediate(code, pc, op)
    return max(1, count)


def jit_compute_max_stack_depth(code: List[UInt8], n_params: Int) -> Int:
    """Computes a conservative upper bound on operand value-stack slots pushed by `code`
    so JIT prologues can guard against vstack heap overflow in O(1)."""
    var pc = 0
    var n = len(code)
    var depth = 0
    var max_depth = max(0, n_params)
    var block_depths = List[Int](capacity=16)
    var block_arities = List[Int](capacity=16)
    while pc < n:
        var op = code[pc]
        pc += 1
        if op == 0x02 or op == 0x03 or op == 0x04:
            var bt = code[pc] if pc < n else WASM_BT_VOID
            var b_arity: Int
            if bt == WASM_BT_VOID:
                pc += 1
                b_arity = 0
            elif (
                jit_is_supported_valtype(bt)
                or bt == WASM_VT_FUNCREF
                or bt == WASM_VT_EXTERNREF
            ):
                pc += 1
                b_arity = jit_valtype_slots(bt)
            else:
                _ = jit_read_s33_leb(code, pc)
                b_arity = JIT_MAX_RESULTS  # Conservative upper bound without signature table
            if op == 0x04 and depth > 0:
                depth -= 1
            block_depths.append(depth)
            block_arities.append(b_arity)
        elif op == 0x05:
            if len(block_depths) > 0:
                depth = block_depths[len(block_depths) - 1]
        elif op == 0x0B:
            if len(block_depths) > 0:
                var bd = block_depths.pop()
                var ba = block_arities.pop()
                depth = bd + ba
            else:
                break
        elif op == 0x0C:
            _ = jit_read_u32_leb(code, pc)
        elif op == 0x0D:
            _ = jit_read_u32_leb(code, pc)
            if depth > 0:
                depth -= 1
        elif op == 0x0E:
            var cnt = Int(jit_read_u32_leb(code, pc))
            if cnt < 0 or cnt >= n - pc or cnt > 16384:
                break
            for _ in range(cnt + 1):
                _ = jit_read_u32_leb(code, pc)
            if depth > 0:
                depth -= 1
        elif op == 0x10 or op == 0x12:
            _ = jit_read_u32_leb(code, pc)
            depth += JIT_MAX_RESULTS  # Conservative upper bound for multi-value calls
        elif op == 0x11 or op == 0x13:
            _ = jit_read_u32_leb(code, pc)
            _ = jit_read_u32_leb(code, pc)
            depth += JIT_MAX_RESULTS
        elif op == 0x1A:
            if depth > 0:
                depth -= 1
        elif op == 0x1B or op == 0x1C:
            if op == 0x1C:
                var nv = Int(jit_read_u32_leb(code, pc))
                pc += nv
            depth = max(1, depth - 2)
        elif op == 0x20 or op == 0x23:
            _ = jit_read_u32_leb(code, pc)
            depth += 1
        elif op == 0x21 or op == 0x24:
            _ = jit_read_u32_leb(code, pc)
            if depth > 0:
                depth -= 1
        elif op == 0x22 or op == 0x25:
            _ = jit_read_u32_leb(code, pc)
        elif op == 0x26:
            _ = jit_read_u32_leb(code, pc)
            depth = max(0, depth - 2)
        elif op == 0xD0:
            pc += 1
            depth += 1
        elif op == 0xD1:
            pass
        elif op == 0xD2:
            _ = jit_read_u32_leb(code, pc)
            depth += 1
        elif op >= 0x28 and op <= 0x35:
            _ = jit_read_u32_leb(code, pc)
            _ = jit_read_u32_leb(code, pc)
        elif op >= 0x36 and op <= 0x3E:
            _ = jit_read_u32_leb(code, pc)
            _ = jit_read_u32_leb(code, pc)
            depth = max(0, depth - 2)
        elif op == 0x3F:
            pc += 1
            depth += 1
        elif op == 0x40:
            pc += 1
        elif op == 0x41:
            _ = jit_read_i32_leb(code, pc)
            depth += 1
        elif op == 0x42:
            _ = jit_read_i64_leb(code, pc)
            depth += 1
        elif op == 0x43:
            pc += 4
            depth += 1
        elif op == 0x44:
            pc += 8
            depth += 1
        elif (
            (op >= 0x46 and op <= 0x4F)
            or (op >= 0x51 and op <= 0x66)
            or (op >= 0x6A and op <= 0x78)
            or (op >= 0x7C and op <= 0x8A)
            or (op >= 0x92 and op <= 0x98)
            or (op >= 0xA0 and op <= 0xA6)
        ):
            if depth > 1:
                depth -= 1
        elif op == 0xFC:
            var sub = Int(jit_read_u32_leb(code, pc))
            if sub == 10:
                pc += 2
                depth = max(0, depth - 3)
            elif sub == 11:
                pc += 1
                depth = max(0, depth - 3)
            elif sub == 8:
                _ = jit_read_u32_leb(code, pc)
                pc += 1
                depth = max(0, depth - 3)
            elif sub == 9 or sub == 13:
                _ = jit_read_u32_leb(code, pc)
            elif sub == 12 or sub == 14:
                _ = jit_read_u32_leb(code, pc)
                _ = jit_read_u32_leb(code, pc)
                depth = max(0, depth - 3)
            elif sub == 15:
                _ = jit_read_u32_leb(code, pc)
                depth = max(0, depth - 1)
            elif sub == 16:
                _ = jit_read_u32_leb(code, pc)
                depth += 1
            elif sub == 17:
                _ = jit_read_u32_leb(code, pc)
                depth = max(0, depth - 3)
        elif op == 0xFD:
            var sub = Int(jit_read_u32_leb(code, pc))
            if sub == 0:  # v128.load: pop i32(1), push v128(2) -> +1
                _ = jit_read_u32_leb(code, pc)
                _ = jit_read_u32_leb(code, pc)
                depth += 1
            elif sub == 11:  # v128.store: pop v128(2) + i32(1) -> -3
                _ = jit_read_u32_leb(code, pc)
                _ = jit_read_u32_leb(code, pc)
                depth = max(0, depth - 3)
            elif sub == 12:  # v128.const: push v128(2) -> +2
                pc += 16
                depth += 2
            elif sub == 13:  # i8x16.shuffle
                pc += 16
                depth = max(0, depth - 2)
            elif sub == 17 or sub == 19:  # splat: pop scalar(1), push v128(2) -> +1
                depth += 1
            elif sub == 27 or sub == 31:  # extract_lane: pop v128(2), push scalar(1) -> -1
                pc += 1
                depth = max(0, depth - 1)
            elif sub == 28 or sub == 32:  # replace_lane: pop scalar(1)+v128(2), push v128(2) -> -1
                pc += 1
                depth = max(0, depth - 1)
            elif sub >= 21 and sub <= 34:
                pc += 1
            elif sub == 82:  # bitselect: pop 3*v128(6), push v128(2) -> -4
                depth = max(0, depth - 4)
            elif (
                sub == 78
                or sub == 80
                or sub == 81
                or sub == 174
                or sub == 177
                or sub == 181
                or (sub >= 228 and sub <= 233)
            ):
                depth = max(0, depth - 2)
        if depth > max_depth:
            max_depth = depth
    return max_depth
