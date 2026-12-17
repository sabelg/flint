"""Pure-Mojo 1.2 Native ARM64 (AArch64) WebAssembly 2.0 JIT Compiler (`flint.wasm_jit.arm64`).

Architecture inspired by `cleverlang/clever-wasm` (Apache License v2.0 with LLVM Exceptions):
  - Zero C/C++ wrappers; emits raw AArch64 machine code directly into a Pure-Mojo `List[UInt32]`,
    then seals into strict W^X (`PROT_READ|PROT_EXEC`) memory via `WasmJitCompiledModule`.
  - Exact 64-bit widened linear memory bounds checks (`u64(base) + u64(offset) + width <= mem_size`)
    eliminating 32-bit wraparound attacks (`0xFFFFFFF0 + 16`).
  - Register-pinned deterministic fuel metering (`x25`), exact trap codes (`WASM_TRAP_*`) via
    zero-overhead `entry_sp` unwind, checked div/rem, IEEE-754 FP + native `FCVTZS/U` `trunc_sat`,
    bulk-memory (`memory.copy`/`memory.fill`), `memory.grow`, `call`/`call_indirect`, and live
    host-import C-ABI trampolines back into `ModSandboxVm`.
  - Clean per-function fallback (`func_entry_offsets[f] = -1`) if any function exceeds static
    frame/locals budgets or uses an uncompiled opcode.
"""
from std.collections import List
from flint.wasm_jit.types import (
    JCTX_ARGS_PTR,
    JCTX_CALL_DEPTH,
    JCTX_ENTRY_SP,
    JCTX_FUEL,
    JCTX_FUNC_ADDRS_PTR,
    JCTX_FUNC_TYPES_PTR,
    JCTX_GLOBALS_PTR,
    JCTX_HOST_CALL_FN,
    JCTX_MEM_BASE,
    JCTX_MEM_BULK_FN,
    JCTX_MEM_GROW_FN,
    JCTX_MEM_SIZE,
    JCTX_N_IMPORTS,
    JCTX_N_TOTAL_FUNCS,
    JCTX_TABLE_LEN,
    JCTX_TABLE_PTR,
    JCTX_TRAP_CODE,
    JCTX_VSTACK_PTR,
    JIT_BULK_OP_COPY,
    JIT_BULK_OP_FILL,
    JIT_MAX_CALL_DEPTH,
    JIT_MAX_LOCALS,
    JIT_MAX_PARAMS,
    JIT_MAX_RESULTS,
    JIT_VSTACK_SLOTS,
    WASM_TRAP_BOUNDS,
    WASM_TRAP_DIV_BY_ZERO,
    WASM_TRAP_INT_OVERFLOW,
    WASM_TRAP_INVALID_OP,
    WASM_TRAP_MEMORY_OOB,
    WASM_TRAP_OUT_OF_FUEL,
    WASM_TRAP_STACK_OVERFLOW,
    WASM_TRAP_UNREACHABLE,
    WASM_VT_I32,
    WASM_VT_V128,
    WasmJitModuleInput,
    jit_count_entry_bb_ops,
    jit_decode_blocktype,
    jit_is_scalar_valtype,
    jit_is_supported_valtype,
    jit_read_i32_leb,
    jit_read_i64_leb,
    jit_read_u32_le,
    jit_read_u32_leb,
    jit_read_u64_le,
    jit_sig_param_slots,
    jit_sig_result_slots,
    jit_type_sig_supported,
    jit_valtype_slots,
)
from flint.wasm_jit.exec_mem import WasmJitCompiledModule


# ---------------------------------------------------------------------------
# ARM64 Register & Condition Constants
# ---------------------------------------------------------------------------

comptime _R0: UInt32 = 0
comptime _R1: UInt32 = 1
comptime _R2: UInt32 = 2
comptime _R3: UInt32 = 3
comptime _R4: UInt32 = 4
comptime _R5: UInt32 = 5   # Tier-2 local pin / basic-block cache reg 0
comptime _R6: UInt32 = 6   # Tier-2 local pin / basic-block cache reg 1
comptime _R7: UInt32 = 7   # Tier-2 local pin / basic-block cache reg 2
comptime _R8: UInt32 = 8   # Tier-2 basic-block cache reg 3
comptime _R9: UInt32 = 9
comptime _R10: UInt32 = 10
comptime _R11: UInt32 = 11
comptime _R12: UInt32 = 12
comptime _R13: UInt32 = 13
comptime _R14: UInt32 = 14
comptime _R15: UInt32 = 15
comptime _R16: UInt32 = 16
comptime _R17: UInt32 = 17
# Never touch x18 (Apple Silicon platform register)
comptime _R19: UInt32 = 19
comptime _R20: UInt32 = 20  # globals_ptr
comptime _R21: UInt32 = 21  # call_depth
comptime _R22: UInt32 = 22  # vstack_limit
comptime _R23: UInt32 = 23  # locals_base (saved/restored per Wasm function)
comptime _R24: UInt32 = 24  # vstack_sp (grows up by +8 bytes/val)
comptime _R25: UInt32 = 25  # fuel_remaining
comptime _R26: UInt32 = 26  # mem_size
comptime _R27: UInt32 = 27  # mem_base
comptime _R28: UInt32 = 28  # ctx_ptr
comptime _FP: UInt32 = 29
comptime _LR: UInt32 = 30
comptime _SP: UInt32 = 31
comptime _XZR: UInt32 = 31

# AArch64 condition codes
comptime COND_EQ: UInt32 = 0x0
comptime COND_NE: UInt32 = 0x1
comptime COND_CS: UInt32 = 0x2  # unsigned >= (HS)
comptime COND_CC: UInt32 = 0x3  # unsigned < (LO)
comptime COND_MI: UInt32 = 0x4  # minus / FP <
comptime COND_PL: UInt32 = 0x5  # plus / >= 0
comptime COND_VS: UInt32 = 0x6  # overflow / FP unordered (NaN)
comptime COND_VC: UInt32 = 0x7  # no overflow / FP ordered
comptime COND_HI: UInt32 = 0x8  # unsigned >
comptime COND_LS: UInt32 = 0x9  # unsigned <=
comptime COND_GE: UInt32 = 0xA  # signed >=
comptime COND_LT: UInt32 = 0xB  # signed <
comptime COND_GT: UInt32 = 0xC  # signed >
comptime COND_LE: UInt32 = 0xD  # signed <=


# ---------------------------------------------------------------------------
# Pure-Mojo AArch64 Machine-Code Emitter
# ---------------------------------------------------------------------------

struct Arm64Emitter(Copyable, Movable):
    """Zero-C AArch64 instruction encoder emitting 32-bit little-endian instruction words."""
    var words: List[UInt32]
    var overflow: Bool

    def __init__(out self, capacity: Int = 1024):
        self.words = List[UInt32](capacity=capacity)
        self.overflow = False

    def __init__(out self, *, copy: Self):
        self.words = copy.words.copy()
        self.overflow = copy.overflow

    @always_inline
    def pc(self) -> Int:
        return len(self.words)

    @always_inline
    def emit(mut self, insn: UInt32):
        self.words.append(insn)

    def to_bytes(self) -> List[UInt8]:
        var out = List[UInt8](capacity=len(self.words) * 4)
        for i in range(len(self.words)):
            var w = self.words[i]
            out.append(UInt8(w & 0xFF))
            out.append(UInt8((w >> 8) & 0xFF))
            out.append(UInt8((w >> 16) & 0xFF))
            out.append(UInt8((w >> 24) & 0xFF))
        return out^

    # --- Moves & Immediates ---
    def mov_x(mut self, rd: UInt32, rm: UInt32):
        # ORR Xd, XZR, Xm
        self.emit(UInt32(0xAA0003E0) | (rm << 16) | rd)

    def mov_w(mut self, rd: UInt32, rm: UInt32):
        # ORR Wd, WZR, Wm (zero-extends low 32 bits into Xd!)
        self.emit(UInt32(0x2A0003E0) | (rm << 16) | rd)

    def mov_sp_to_x(mut self, rd: UInt32):
        # ADD Xd, SP, #0
        self.emit(UInt32(0x910003E0) | rd)

    def mov_x_to_sp(mut self, rn: UInt32):
        # ADD SP, Xn, #0
        self.emit(UInt32(0x9100001F) | (rn << 5))

    def movz_x(mut self, rd: UInt32, imm16: UInt32, hw: UInt32 = 0):
        self.emit(UInt32(0xD2800000) | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movk_x(mut self, rd: UInt32, imm16: UInt32, hw: UInt32):
        self.emit(UInt32(0xF2800000) | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def mov_imm64(mut self, rd: UInt32, val: UInt64):
        var h0 = UInt32(val & 0xFFFF)
        var h1 = UInt32((val >> 16) & 0xFFFF)
        var h2 = UInt32((val >> 32) & 0xFFFF)
        var h3 = UInt32((val >> 48) & 0xFFFF)
        self.movz_x(rd, h0, 0)
        if h1 != 0:
            self.movk_x(rd, h1, 1)
        if h2 != 0:
            self.movk_x(rd, h2, 2)
        if h3 != 0:
            self.movk_x(rd, h3, 3)

    def mov_imm32(mut self, rd: UInt32, val: UInt32):
        self.movz_x(rd, val & 0xFFFF, 0)
        var hi = (val >> 16) & 0xFFFF
        if hi != 0:
            self.movk_x(rd, hi, 1)

    # --- Integer ALU ---
    def add_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x8B000000) | (rm << 16) | (rn << 5) | rd)

    def add_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x0B000000) | (rm << 16) | (rn << 5) | rd)

    def add_x_imm(mut self, rd: UInt32, rn: UInt32, imm12: UInt32):
        self.emit(UInt32(0x91000000) | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd)

    def add_w_imm(mut self, rd: UInt32, rn: UInt32, imm12: UInt32):
        self.emit(UInt32(0x11000000) | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd)

    def add_sp_reg(mut self, rm: UInt32):
        # Extended-register ADD SP, SP, Xm, UXTX #0 (never use shifted-register add_x where reg 31 is XZR!)
        self.emit(UInt32(0x8B2063FF) | ((rm & 31) << 16))

    def sub_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0xCB000000) | (rm << 16) | (rn << 5) | rd)

    def sub_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x4B000000) | (rm << 16) | (rn << 5) | rd)

    def sub_x_imm(mut self, rd: UInt32, rn: UInt32, imm12: UInt32):
        self.emit(UInt32(0xD1000000) | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd)

    def sub_w_imm(mut self, rd: UInt32, rn: UInt32, imm12: UInt32):
        self.emit(UInt32(0x51000000) | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd)

    def sub_sp_reg(mut self, rm: UInt32):
        # Extended-register SUB SP, SP, Xm, UXTX #0 (never use shifted-register sub_x where reg 31 is XZR!)
        self.emit(UInt32(0xCB2063FF) | ((rm & 31) << 16))

    def subs_x_imm(mut self, rd: UInt32, rn: UInt32, imm12: UInt32):
        self.emit(UInt32(0xF1000000) | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd)

    def mul_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x9B007C00) | (rm << 16) | (rn << 5) | rd)

    def mul_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x1B007C00) | (rm << 16) | (rn << 5) | rd)

    def sdiv_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x9AC00C00) | (rm << 16) | (rn << 5) | rd)

    def sdiv_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x1AC00C00) | (rm << 16) | (rn << 5) | rd)

    def udiv_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x9AC00800) | (rm << 16) | (rn << 5) | rd)

    def udiv_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x1AC00800) | (rm << 16) | (rn << 5) | rd)

    def msub_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32, ra: UInt32):
        self.emit(UInt32(0x9B008000) | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def msub_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32, ra: UInt32):
        self.emit(UInt32(0x1B008000) | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def and_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x8A000000) | (rm << 16) | (rn << 5) | rd)

    def and_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x0A000000) | (rm << 16) | (rn << 5) | rd)

    def orr_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0xAA000000) | (rm << 16) | (rn << 5) | rd)

    def orr_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x2A000000) | (rm << 16) | (rn << 5) | rd)

    def eor_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0xCA000000) | (rm << 16) | (rn << 5) | rd)

    def eor_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x4A000000) | (rm << 16) | (rn << 5) | rd)

    def lslv_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x9AC02000) | (rm << 16) | (rn << 5) | rd)

    def lslv_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x1AC02000) | (rm << 16) | (rn << 5) | rd)

    def lsrv_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x9AC02400) | (rm << 16) | (rn << 5) | rd)

    def lsrv_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x1AC02400) | (rm << 16) | (rn << 5) | rd)

    def asrv_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x9AC02800) | (rm << 16) | (rn << 5) | rd)

    def asrv_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x1AC02800) | (rm << 16) | (rn << 5) | rd)

    def rorv_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x9AC02C00) | (rm << 16) | (rn << 5) | rd)

    def rorv_w(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x1AC02C00) | (rm << 16) | (rn << 5) | rd)

    def lsl_x_imm(mut self, rd: UInt32, rn: UInt32, shift: UInt32):
        # UBFM Xd, Xn, #(64-shift)%64, #(63-shift)
        var immr = (UInt32(64) - shift) & 63
        var imms = (UInt32(63) - shift) & 63
        self.emit(UInt32(0xD3400000) | (immr << 16) | (imms << 10) | (rn << 5) | rd)

    def clz_x(mut self, rd: UInt32, rn: UInt32):
        self.emit(UInt32(0xDAC01000) | (rn << 5) | rd)

    def clz_w(mut self, rd: UInt32, rn: UInt32):
        self.emit(UInt32(0x5AC01000) | (rn << 5) | rd)

    def rbit_x(mut self, rd: UInt32, rn: UInt32):
        self.emit(UInt32(0xDAC00000) | (rn << 5) | rd)

    def rbit_w(mut self, rd: UInt32, rn: UInt32):
        self.emit(UInt32(0x5AC00000) | (rn << 5) | rd)

    def popcnt_x(mut self, rd: UInt32, rn: UInt32):
        # fmov d0, Xn ; cnt v0.8b, v0.8b ; addv b0, v0.8b ; umov Wd, v0.b[0]
        self.fmov_d_from_x(0, rn)
        self.emit(UInt32(0x0E205800))  # cnt v0.8b, v0.8b
        self.emit(UInt32(0x0E31B800))  # addv b0, v0.8b
        self.emit(UInt32(0x0E013C00) | rd)  # umov Wd, v0.b[0]

    def sxtb_w(mut self, rd: UInt32, rn: UInt32):
        self.emit(UInt32(0x13001C00) | (rn << 5) | rd)

    def sxth_w(mut self, rd: UInt32, rn: UInt32):
        self.emit(UInt32(0x13003C00) | (rn << 5) | rd)

    def sxtb_x(mut self, rd: UInt32, rn: UInt32):
        self.emit(UInt32(0x93401C00) | (rn << 5) | rd)

    def sxth_x(mut self, rd: UInt32, rn: UInt32):
        self.emit(UInt32(0x93403C00) | (rn << 5) | rd)

    def sxtw_x(mut self, rd: UInt32, rn: UInt32):
        self.emit(UInt32(0x93407C00) | (rn << 5) | rd)

    def cmp_x(mut self, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0xEB00001F) | (rm << 16) | (rn << 5))

    def cmp_w(mut self, rn: UInt32, rm: UInt32):
        self.emit(UInt32(0x6B00001F) | (rm << 16) | (rn << 5))

    def cmp_x_imm(mut self, rn: UInt32, imm12: UInt32):
        self.emit(UInt32(0xF100001F) | ((imm12 & 0xFFF) << 10) | (rn << 5))

    def cmp_w_imm(mut self, rn: UInt32, imm12: UInt32):
        self.emit(UInt32(0x7100001F) | ((imm12 & 0xFFF) << 10) | (rn << 5))

    def cset_w(mut self, rd: UInt32, cond: UInt32):
        self.emit(UInt32(0x1A9F07E0) | (((cond ^ 1) & 0xF) << 12) | rd)

    def csel_x(mut self, rd: UInt32, rn: UInt32, rm: UInt32, cond: UInt32):
        self.emit(UInt32(0x9A800000) | (rm << 16) | ((cond & 0xF) << 12) | (rn << 5) | rd)

    # --- Memory ---
    def ldr_x(mut self, rt: UInt32, rn: UInt32, byte_off: Int = 0):
        var imm12 = UInt32(byte_off // 8) & 0xFFF
        self.emit(UInt32(0xF9400000) | (imm12 << 10) | (rn << 5) | rt)

    def str_x(mut self, rt: UInt32, rn: UInt32, byte_off: Int = 0):
        var imm12 = UInt32(byte_off // 8) & 0xFFF
        self.emit(UInt32(0xF9000000) | (imm12 << 10) | (rn << 5) | rt)

    def ldr_x_pre(mut self, rt: UInt32, rn: UInt32, simm9: Int):
        self.emit(UInt32(0xF8400C00) | ((UInt32(simm9) & 0x1FF) << 12) | (rn << 5) | rt)

    def str_x_post(mut self, rt: UInt32, rn: UInt32, simm9: Int):
        self.emit(UInt32(0xF8000400) | ((UInt32(simm9) & 0x1FF) << 12) | (rn << 5) | rt)

    def ldr_x_reg(mut self, rt: UInt32, rn: UInt32, rm: UInt32):
        # LDR Xt, [Xn, Xm, LSL #3]
        self.emit(UInt32(0xF8607800) | (rm << 16) | (rn << 5) | rt)

    def ldrsw_x_reg(mut self, rt: UInt32, rn: UInt32, rm: UInt32):
        # LDRSW Xt, [Xn, Xm, LSL #2]
        self.emit(UInt32(0xB8A07800) | (rm << 16) | (rn << 5) | rt)

    def str_x_reg(mut self, rt: UInt32, rn: UInt32, rm: UInt32):
        # STR Xt, [Xn, Xm, LSL #3]
        self.emit(UInt32(0xF8207800) | (rm << 16) | (rn << 5) | rt)

    def ldrb_w(mut self, rt: UInt32, rn: UInt32):
        self.emit(UInt32(0x39400000) | (rn << 5) | rt)

    def ldrsb_w(mut self, rt: UInt32, rn: UInt32):
        self.emit(UInt32(0x39C00000) | (rn << 5) | rt)

    def ldrsb_x(mut self, rt: UInt32, rn: UInt32):
        self.emit(UInt32(0x39800000) | (rn << 5) | rt)

    def ldrh_w(mut self, rt: UInt32, rn: UInt32):
        self.emit(UInt32(0x79400000) | (rn << 5) | rt)

    def ldrsh_w(mut self, rt: UInt32, rn: UInt32):
        self.emit(UInt32(0x79C00000) | (rn << 5) | rt)

    def ldrsh_x(mut self, rt: UInt32, rn: UInt32):
        self.emit(UInt32(0x79800000) | (rn << 5) | rt)

    def ldr_w(mut self, rt: UInt32, rn: UInt32):
        self.emit(UInt32(0xB9400000) | (rn << 5) | rt)

    def ldrsw_x(mut self, rt: UInt32, rn: UInt32):
        self.emit(UInt32(0xB9800000) | (rn << 5) | rt)

    def strb_w(mut self, rt: UInt32, rn: UInt32):
        self.emit(UInt32(0x39000000) | (rn << 5) | rt)

    def strh_w(mut self, rt: UInt32, rn: UInt32):
        self.emit(UInt32(0x79000000) | (rn << 5) | rt)

    def ldur_x(mut self, rt: UInt32, rn: UInt32, simm9: Int):
        var imm = UInt32(simm9) & 0x1FF
        self.emit(UInt32(0xF8400000) | (imm << 12) | (rn << 5) | rt)

    def str_w(mut self, rt: UInt32, rn: UInt32):
        self.emit(UInt32(0xB9000000) | (rn << 5) | rt)

    def stp_pre_sp(mut self, rt1: UInt32, rt2: UInt32, byte_off: Int):
        var imm7 = UInt32(byte_off // 8) & 0x7F
        self.emit(UInt32(0xA9800000) | (imm7 << 15) | (rt2 << 10) | (_SP << 5) | rt1)

    def ldp_post_sp(mut self, rt1: UInt32, rt2: UInt32, byte_off: Int):
        var imm7 = UInt32(byte_off // 8) & 0x7F
        self.emit(UInt32(0xA8C00000) | (imm7 << 15) | (rt2 << 10) | (_SP << 5) | rt1)

    def stp_off_sp(mut self, rt1: UInt32, rt2: UInt32, byte_off: Int):
        var imm7 = UInt32(byte_off // 8) & 0x7F
        self.emit(UInt32(0xA9000000) | (imm7 << 15) | (rt2 << 10) | (_SP << 5) | rt1)

    def ldp_off_sp(mut self, rt1: UInt32, rt2: UInt32, byte_off: Int):
        var imm7 = UInt32(byte_off // 8) & 0x7F
        self.emit(UInt32(0xA9400000) | (imm7 << 15) | (rt2 << 10) | (_SP << 5) | rt1)

    # --- Branches & Calls ---
    def b(mut self, rel_words: Int = 0) -> Int:
        var idx = self.pc()
        if rel_words < -33554432 or rel_words > 33554431:
            self.overflow = True
        self.emit(UInt32(0x14000000) | (UInt32(rel_words) & 0x03FFFFFF))
        return idx

    def bl(mut self, rel_words: Int = 0) -> Int:
        var idx = self.pc()
        if rel_words < -33554432 or rel_words > 33554431:
            self.overflow = True
        self.emit(UInt32(0x94000000) | (UInt32(rel_words) & 0x03FFFFFF))
        return idx

    def b_cond(mut self, cond: UInt32, rel_words: Int = 0) -> Int:
        var idx = self.pc()
        if rel_words < -262144 or rel_words > 262143:
            self.overflow = True
        self.emit(UInt32(0x54000000) | ((UInt32(rel_words) & 0x7FFFF) << 5) | (cond & 0xF))
        return idx

    def cbz_w(mut self, rn: UInt32, rel_words: Int = 0) -> Int:
        var idx = self.pc()
        if rel_words < -262144 or rel_words > 262143:
            self.overflow = True
        self.emit(UInt32(0x34000000) | ((UInt32(rel_words) & 0x7FFFF) << 5) | rn)
        return idx

    def cbnz_w(mut self, rn: UInt32, rel_words: Int = 0) -> Int:
        var idx = self.pc()
        if rel_words < -262144 or rel_words > 262143:
            self.overflow = True
        self.emit(UInt32(0x35000000) | ((UInt32(rel_words) & 0x7FFFF) << 5) | rn)
        return idx

    def cbz_x(mut self, rn: UInt32, rel_words: Int = 0) -> Int:
        var idx = self.pc()
        if rel_words < -262144 or rel_words > 262143:
            self.overflow = True
        self.emit(UInt32(0xB4000000) | ((UInt32(rel_words) & 0x7FFFF) << 5) | rn)
        return idx

    def cbnz_x(mut self, rn: UInt32, rel_words: Int = 0) -> Int:
        var idx = self.pc()
        if rel_words < -262144 or rel_words > 262143:
            self.overflow = True
        self.emit(UInt32(0xB5000000) | ((UInt32(rel_words) & 0x7FFFF) << 5) | rn)
        return idx

    def adr(mut self, rd: UInt32, rel_bytes: Int = 0) -> Int:
        var idx = self.pc()
        if rel_bytes < -1048576 or rel_bytes > 1048575:
            self.overflow = True
        var imm = UInt32(rel_bytes) & 0x1FFFFF
        var immlo = imm & 3
        var immhi = (imm >> 2) & 0x7FFFF
        self.emit(UInt32(0x10000000) | (immlo << 29) | (immhi << 5) | (rd & 31))
        return idx

    def patch_adr(mut self, patch_idx: Int, target_word: Int):
        var rel_bytes = (target_word - patch_idx) * 4
        if rel_bytes < -1048576 or rel_bytes > 1048575:
            self.overflow = True
            return
        var rd = self.words[patch_idx] & 31
        var imm = UInt32(rel_bytes) & 0x1FFFFF
        var immlo = imm & 3
        var immhi = (imm >> 2) & 0x7FFFF
        self.words[patch_idx] = UInt32(0x10000000) | (immlo << 29) | (immhi << 5) | rd

    def br(mut self, rn: UInt32):
        self.emit(UInt32(0xD61F0000) | ((rn & 31) << 5))

    def blr(mut self, rn: UInt32):
        self.emit(UInt32(0xD63F0000) | (rn << 5))

    def ret(mut self):
        self.emit(UInt32(0xD65F03C0))

    def patch_b_or_bl(mut self, patch_idx: Int, target_word: Int):
        var rel = target_word - patch_idx
        if rel < -33554432 or rel > 33554431:
            self.overflow = True
            return
        var old = self.words[patch_idx]
        self.words[patch_idx] = (old & UInt32(0xFC000000)) | (UInt32(rel) & 0x03FFFFFF)

    def patch_cond_or_cbz(mut self, patch_idx: Int, target_word: Int):
        var rel = target_word - patch_idx
        if rel < -262144 or rel > 262143:
            self.overflow = True
            return
        var old = self.words[patch_idx]
        self.words[patch_idx] = (old & UInt32(0xFF00001F)) | ((UInt32(rel) & 0x7FFFF) << 5)

    # --- IEEE-754 Scalar Floating Point (S = f32, D = f64) ---
    def fmov_s_from_w(mut self, sd: UInt32, wn: UInt32):
        self.emit(UInt32(0x1E270000) | (wn << 5) | sd)

    def fmov_w_from_s(mut self, wd: UInt32, sn: UInt32):
        self.emit(UInt32(0x1E260000) | (sn << 5) | wd)

    def fmov_d_from_x(mut self, dd: UInt32, xn: UInt32):
        self.emit(UInt32(0x9E670000) | (xn << 5) | dd)

    def fmov_x_from_d(mut self, xd: UInt32, dn: UInt32):
        self.emit(UInt32(0x9E660000) | (dn << 5) | xd)

    def fp_bin(mut self, base: UInt32, is_f64: Bool, rd: UInt32, rn: UInt32, rm: UInt32):
        var ftype = UInt32(0x00400000) if is_f64 else UInt32(0)
        self.emit(base | ftype | (rm << 16) | (rn << 5) | rd)

    def fp_un(mut self, base: UInt32, is_f64: Bool, rd: UInt32, rn: UInt32):
        var ftype = UInt32(0x00400000) if is_f64 else UInt32(0)
        self.emit(base | ftype | (rn << 5) | rd)

    def fcmp(mut self, is_f64: Bool, rn: UInt32, rm: UInt32):
        var ftype = UInt32(0x00400000) if is_f64 else UInt32(0)
        self.emit(UInt32(0x1E202000) | ftype | (rm << 16) | (rn << 5))

    def fcvt_s_from_d(mut self, sd: UInt32, dn: UInt32):
        self.emit(UInt32(0x1E624000) | (dn << 5) | sd)

    def fcvt_d_from_s(mut self, dd: UInt32, sn: UInt32):
        self.emit(UInt32(0x1E22C000) | (sn << 5) | dd)

    def scvtf(mut self, dst_f64: Bool, src_i64: Bool, fd: UInt32, rn: UInt32):
        var sf = UInt32(0x80000000) if src_i64 else UInt32(0)
        var ft = UInt32(0x00400000) if dst_f64 else UInt32(0)
        self.emit(UInt32(0x1E220000) | sf | ft | (rn << 5) | fd)

    def ucvtf(mut self, dst_f64: Bool, src_i64: Bool, fd: UInt32, rn: UInt32):
        var sf = UInt32(0x80000000) if src_i64 else UInt32(0)
        var ft = UInt32(0x00400000) if dst_f64 else UInt32(0)
        self.emit(UInt32(0x1E230000) | sf | ft | (rn << 5) | fd)

    def fcvtzs(mut self, dst_i64: Bool, src_f64: Bool, rd: UInt32, fn_: UInt32):
        var sf = UInt32(0x80000000) if dst_i64 else UInt32(0)
        var ft = UInt32(0x00400000) if src_f64 else UInt32(0)
        self.emit(UInt32(0x1E380000) | sf | ft | (fn_ << 5) | rd)

    def fcvtzu(mut self, dst_i64: Bool, src_f64: Bool, rd: UInt32, fn_: UInt32):
        var sf = UInt32(0x80000000) if dst_i64 else UInt32(0)
        var ft = UInt32(0x00400000) if src_f64 else UInt32(0)
        self.emit(UInt32(0x1E390000) | sf | ft | (fn_ << 5) | rd)

    # --- ARM64 Advanced SIMD / NEON (128-bit Q / V.4S / V.16B) ---
    def ldr_q_uoff(mut self, qt: UInt32, rn: UInt32, imm12_16b: UInt32 = 0):
        self.emit(UInt32(0x3DC00000) | ((imm12_16b & 0xFFF) << 10) | (rn << 5) | qt)

    def str_q_uoff(mut self, qt: UInt32, rn: UInt32, imm12_16b: UInt32 = 0):
        self.emit(UInt32(0x3D800000) | ((imm12_16b & 0xFFF) << 10) | (rn << 5) | qt)

    def ldur_q(mut self, qt: UInt32, rn: UInt32, simm9: Int):
        self.emit(UInt32(0x3CC00000) | ((UInt32(simm9) & 0x1FF) << 12) | (rn << 5) | qt)

    def stur_q(mut self, qt: UInt32, rn: UInt32, simm9: Int):
        self.emit(UInt32(0x3C800000) | ((UInt32(simm9) & 0x1FF) << 12) | (rn << 5) | qt)

    def ldr_q_pre(mut self, qt: UInt32, rn: UInt32, simm9: Int):
        self.emit(UInt32(0x3CC00C00) | ((UInt32(simm9) & 0x1FF) << 12) | (rn << 5) | qt)

    def str_q_post(mut self, qt: UInt32, rn: UInt32, simm9: Int):
        self.emit(UInt32(0x3C800400) | ((UInt32(simm9) & 0x1FF) << 12) | (rn << 5) | qt)

    def ins_v_d(mut self, vd: UInt32, lane: UInt32, rn: UInt32):
        # INS Vd.D[lane], Xn
        self.emit(UInt32(0x4E081C00) | ((lane & 1) << 20) | (rn << 5) | vd)

    def dup_v4s(mut self, vd: UInt32, rn: UInt32):
        # DUP Vd.4S, Wn
        self.emit(UInt32(0x4E040C00) | (rn << 5) | vd)

    def umov_w_vs(mut self, rd: UInt32, vn: UInt32, lane: UInt32):
        # UMOV Wd, Vn.S[lane] (zero-extends Wd -> Xd)
        var imm5 = ((lane & 3) << 3) | UInt32(4)
        self.emit(UInt32(0x0E003C00) | (imm5 << 16) | (vn << 5) | rd)

    def ins_v_s(mut self, vd: UInt32, lane: UInt32, rn: UInt32):
        # INS Vd.S[lane], Wn
        var imm5 = ((lane & 3) << 3) | UInt32(4)
        self.emit(UInt32(0x4E001C00) | (imm5 << 16) | (rn << 5) | vd)

    def not_v16b(mut self, vd: UInt32, vn: UInt32):
        self.emit(UInt32(0x6E205800) | (vn << 5) | vd)

    def and_v16b(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        self.emit(UInt32(0x4E201C00) | (vm << 16) | (vn << 5) | vd)

    def orr_v16b(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        self.emit(UInt32(0x4EA01C00) | (vm << 16) | (vn << 5) | vd)

    def eor_v16b(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        self.emit(UInt32(0x6E201C00) | (vm << 16) | (vn << 5) | vd)

    def bsl_v16b(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        # Vd = (Vn & Vd) | (Vm & ~Vd)
        self.emit(UInt32(0x6E601C00) | (vm << 16) | (vn << 5) | vd)

    def add_v4s(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        self.emit(UInt32(0x4EA08400) | (vm << 16) | (vn << 5) | vd)

    def sub_v4s(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        self.emit(UInt32(0x6EA08400) | (vm << 16) | (vn << 5) | vd)

    def mul_v4s(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        self.emit(UInt32(0x4EA09C00) | (vm << 16) | (vn << 5) | vd)

    def fabs_v4s(mut self, vd: UInt32, vn: UInt32):
        self.emit(UInt32(0x4EA0F800) | (vn << 5) | vd)

    def fneg_v4s(mut self, vd: UInt32, vn: UInt32):
        self.emit(UInt32(0x6EA0F800) | (vn << 5) | vd)

    def fsqrt_v4s(mut self, vd: UInt32, vn: UInt32):
        self.emit(UInt32(0x6EA1F800) | (vn << 5) | vd)

    def fadd_v4s(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        self.emit(UInt32(0x4E20D400) | (vm << 16) | (vn << 5) | vd)

    def fsub_v4s(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        self.emit(UInt32(0x4EA0D400) | (vm << 16) | (vn << 5) | vd)

    def fmul_v4s(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        self.emit(UInt32(0x6E20DC00) | (vm << 16) | (vn << 5) | vd)

    def fdiv_v4s(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        self.emit(UInt32(0x6E20FC00) | (vm << 16) | (vn << 5) | vd)

    def fmin_v4s(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        self.emit(UInt32(0x4EA0F400) | (vm << 16) | (vn << 5) | vd)

    def fmax_v4s(mut self, vd: UInt32, vn: UInt32, vm: UInt32):
        self.emit(UInt32(0x4E20F400) | (vm << 16) | (vn << 5) | vd)


# ---------------------------------------------------------------------------
# Control-Flow Label Bookkeeping
# ---------------------------------------------------------------------------

comptime _CTRL_FUNC: Int = 0
comptime _CTRL_BLOCK: Int = 1
comptime _CTRL_LOOP: Int = 2
comptime _CTRL_IF: Int = 3


struct _Arm64CtrlBlock(Copyable, Movable):
    var kind: Int
    var param_arity: Int
    var result_arity: Int
    var stack_depth: Int
    var start_word: Int           # For LOOP target
    var else_patch_idx: Int       # For IF false-branch -> else/end
    var end_patches: List[Int]    # All forward `b` patches targeting `end`
    var unreachable: Bool
    var bt_pc: Int                # Byte offset of blocktype immediate (for v128 result tracking)

    def __init__(
        out self,
        kind: Int,
        param_arity: Int,
        result_arity: Int,
        stack_depth: Int,
        start_word: Int,
        bt_pc: Int = -1,
    ):
        self.kind = kind
        self.param_arity = param_arity
        self.result_arity = result_arity
        self.stack_depth = stack_depth
        self.start_word = start_word
        self.else_patch_idx = -1
        self.end_patches = List[Int]()
        self.unreachable = False
        self.bt_pc = bt_pc

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.param_arity = copy.param_arity
        self.result_arity = copy.result_arity
        self.stack_depth = copy.stack_depth
        self.start_word = copy.start_word
        self.else_patch_idx = copy.else_patch_idx
        self.end_patches = copy.end_patches.copy()
        self.unreachable = copy.unreachable
        self.bt_pc = copy.bt_pc


# ---------------------------------------------------------------------------
# JIT Helper Emitters (vstack push/pop, traps, bounds, fuel, calls)
# ---------------------------------------------------------------------------

def _emit_push_x(mut e: Arm64Emitter, reg: UInt32):
    # *x24++ = reg
    e.str_x_post(reg, _R24, 8)


def _emit_pop_x(mut e: Arm64Emitter, reg: UInt32):
    # reg = *--x24
    e.ldr_x_pre(reg, _R24, -8)


def _emit_push_q(mut e: Arm64Emitter, qreg: UInt32):
    # *q(x24)++ = qreg (16 bytes contiguous little-endian)
    e.str_q_post(qreg, _R24, 16)


def _emit_pop_q(mut e: Arm64Emitter, qreg: UInt32):
    # qreg = *--q(x24)
    e.ldr_q_pre(qreg, _R24, -16)


def _emit_load_local_q(mut e: Arm64Emitter, qreg: UInt32, byte_off: Int):
    if byte_off <= 240:
        e.ldur_q(qreg, _R23, byte_off)
    else:
        e.add_x_imm(_R9, _R23, UInt32(byte_off))
        e.ldr_q_uoff(qreg, _R9, 0)


def _emit_store_local_q(mut e: Arm64Emitter, qreg: UInt32, byte_off: Int):
    if byte_off <= 240:
        e.stur_q(qreg, _R23, byte_off)
    else:
        e.add_x_imm(_R9, _R23, UInt32(byte_off))
        e.str_q_uoff(qreg, _R9, 0)


def _arm64_func_has_calls(code: List[UInt8]) -> Bool:
    """Scans Wasm bytecode once to detect any call or host-helper invocation (`0x10..0x13`, `0x40`, `0xFC 10/11`)."""
    var pc = 0
    var n = len(code)
    while pc < n:
        var op = code[pc]
        pc += 1
        if op == 0x10 or op == 0x11 or op == 0x12 or op == 0x13 or op == 0x40:
            return True
        if op == 0x02 or op == 0x03 or op == 0x04:
            if pc < n:
                var bt = code[pc]
                if bt == 0x40 or jit_is_supported_valtype(bt) or bt == 0x70 or bt == 0x6F:
                    pc += 1
                else:
                    _ = jit_read_i32_leb(code, pc)
        elif op == 0x0C or op == 0x0D or (op >= 0x20 and op <= 0x26) or op == 0xD2:
            _ = jit_read_u32_leb(code, pc)
        elif op == 0xD0 or op == 0x3F:
            pc += 1
        elif op == 0x0E:
            var cnt = Int(jit_read_u32_leb(code, pc))
            if cnt < 0 or cnt >= n - pc or cnt > 16384:
                return True
            for _ in range(cnt + 1):
                _ = jit_read_u32_leb(code, pc)
        elif op == 0x1C:
            var nv = Int(jit_read_u32_leb(code, pc))
            pc += nv
        elif op >= 0x28 and op <= 0x3E:
            _ = jit_read_u32_leb(code, pc)
            _ = jit_read_u32_leb(code, pc)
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
            if sub == 10 or sub == 11:
                return True
            if sub == 8:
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
    return False


struct _Arm64LocalCache(Copyable, Movable):
    """Tier-2 basic-block write-through scalar local register cache (`x5..x8`) for non-leaf functions.
    Strictly invalidated at every control-flow merge, branch, or call boundary."""
    var enabled: Bool
    var loc0: Int
    var loc1: Int
    var loc2: Int
    var loc3: Int
    var next_slot: Int

    def __init__(out self, enabled: Bool):
        self.enabled = enabled
        self.loc0 = -1
        self.loc1 = -1
        self.loc2 = -1
        self.loc3 = -1
        self.next_slot = 0

    def __init__(out self, *, copy: Self):
        self.enabled = copy.enabled
        self.loc0 = copy.loc0
        self.loc1 = copy.loc1
        self.loc2 = copy.loc2
        self.loc3 = copy.loc3
        self.next_slot = copy.next_slot

    @always_inline
    def invalidate(mut self):
        self.loc0 = -1
        self.loc1 = -1
        self.loc2 = -1
        self.loc3 = -1
        self.next_slot = 0

    @always_inline
    def _slot_reg(self, slot: Int) -> UInt32:
        if slot == 0: return _R5
        if slot == 1: return _R6
        if slot == 2: return _R7
        return _R8

    def _find_slot(self, idx: Int) -> Int:
        if not self.enabled:
            return -1
        if self.loc0 == idx: return 0
        if self.loc1 == idx: return 1
        if self.loc2 == idx: return 2
        if self.loc3 == idx: return 3
        return -1

    def _set_slot(mut self, slot: Int, idx: Int):
        if slot == 0: self.loc0 = idx
        elif slot == 1: self.loc1 = idx
        elif slot == 2: self.loc2 = idx
        else: self.loc3 = idx

    def read_scalar_reg(
        mut self,
        mut e: Arm64Emitter,
        idx: Int,
        pin_regs: List[Int],
        local_offsets: List[Int],
        fallback_reg: UInt32,
        avoid_reg: UInt32 = _XZR,
    ) -> UInt32:
        var preg = pin_regs[idx]
        if preg >= 0:
            return UInt32(preg)
        var s = self._find_slot(idx)
        if s >= 0:
            return self._slot_reg(s)
        if self.enabled:
            var slot = self.next_slot & 3
            if self._slot_reg(slot) == avoid_reg:
                slot = (slot + 1) & 3
            self.next_slot = (slot + 1) & 3
            var reg = self._slot_reg(slot)
            e.ldr_x(reg, _R23, local_offsets[idx])
            self._set_slot(slot, idx)
            return reg
        e.ldr_x(fallback_reg, _R23, local_offsets[idx])
        return fallback_reg

    def write_scalar(
        mut self,
        mut e: Arm64Emitter,
        idx: Int,
        src_reg: UInt32,
        pin_regs: List[Int],
        local_offsets: List[Int],
    ):
        var preg = pin_regs[idx]
        if preg >= 0:
            if UInt32(preg) != src_reg:
                e.mov_x(UInt32(preg), src_reg)
            return
        e.str_x(src_reg, _R23, local_offsets[idx])
        if self.enabled:
            var s = self._find_slot(idx)
            if s < 0:
                s = self.next_slot & 3
                self.next_slot = (s + 1) & 3
                self._set_slot(s, idx)
            var creg = self._slot_reg(s)
            if creg != src_reg:
                e.mov_x(creg, src_reg)


def _arm64_i32_cmp_cond(op: UInt8) -> UInt32:
    if op == 0x46: return COND_EQ
    if op == 0x47: return COND_NE
    if op == 0x48: return COND_LT
    if op == 0x49: return COND_CC
    if op == 0x4A: return COND_GT
    if op == 0x4B: return COND_HI
    if op == 0x4C: return COND_LE
    if op == 0x4D: return COND_LS
    if op == 0x4E: return COND_GE
    return COND_CS


def _arm64_trim_v128_depths(mut v128_depths: List[Int], max_d: Int):
    while len(v128_depths) > 0 and v128_depths[len(v128_depths) - 1] > max_d:
        _ = v128_depths.pop()


def _arm64_top_is_v128(v128_depths: List[Int], depth: Int) -> Bool:
    return len(v128_depths) > 0 and v128_depths[len(v128_depths) - 1] == depth


def _arm64_record_block_results(
    mut v128_depths: List[Int],
    mod: WasmJitModuleInput,
    code: List[UInt8],
    bt_pc: Int,
    base_depth: Int,
):
    """Records any `v128` result slot positions for a block/if/loop ending at `base_depth`."""
    _arm64_trim_v128_depths(v128_depths, base_depth)
    if bt_pc < 0 or bt_pc >= len(code):
        return
    var b0 = code[bt_pc]
    if b0 == 0x40:
        return
    if b0 == WASM_VT_V128:
        v128_depths.append(base_depth + 2)
        return
    if jit_is_scalar_valtype(b0):
        return
    var tpc = bt_pc
    var tidx = Int(jit_read_i32_leb(code, tpc))
    if tidx >= 0 and tidx < len(mod.types):
        ref sig = mod.types[tidx]
        var cur = base_depth
        for ri in range(len(sig.results)):
            var rty = sig.results[ri]
            cur += jit_valtype_slots(rty)
            if rty == WASM_VT_V128:
                v128_depths.append(cur)


def _emit_trap(mut e: Arm64Emitter, trap_code: UInt64, trap_exit_word: Int):
    e.movz_x(_R0, UInt32(trap_code & 0xFFFF), 0)
    _ = e.b(trap_exit_word - e.pc())


def _emit_fuel_check(mut e: Arm64Emitter, cost: Int, trap_exit_word: Int):
    if cost <= 0:
        return
    e.subs_x_imm(_R25, _R25, UInt32(cost))
    var p_ok = e.b_cond(COND_GE, 0)
    _emit_trap(e, WASM_TRAP_OUT_OF_FUEL, trap_exit_word)
    e.patch_cond_or_cbz(p_ok, e.pc())


def _emit_mem_addr_checked(
    mut e: Arm64Emitter,
    offset_u32: UInt32,
    width: UInt32,
    trap_exit_word: Int,
):
    """Expects Wasm `base_i32` in `w0`. Performs exact 64-bit widened bounds check:
    `ea = u64(base_u32) + u64(offset_u32); if ea + width > mem_size: trap(MEMORY_OOB)`.
    On success, leaves host pointer `mem_base + ea` in `x0`."""
    e.mov_w(_R0, _R0)  # zero-extend 32-bit base into 64-bit x0
    if offset_u32 != 0:
        e.mov_imm32(_R1, offset_u32)
        e.add_x(_R0, _R0, _R1)
    e.add_x_imm(_R2, _R0, width)
    e.cmp_x(_R2, _R26)  # unsigned compare (ea + width) vs mem_size
    var p_ok = e.b_cond(COND_LS, 0)
    _emit_trap(e, WASM_TRAP_MEMORY_OOB, trap_exit_word)
    e.patch_cond_or_cbz(p_ok, e.pc())
    e.add_x(_R0, _R27, _R0)


def _emit_branch_unwind(
    mut e: Arm64Emitter,
    cur_depth: Int,
    target_depth: Int,
    arity: Int,
):
    """Unwinds operand stack (`x24`) on branch from `cur_depth` to `target_depth + arity`,
    preserving the top `arity` values (0..`JIT_MAX_PARAMS`/`JIT_MAX_RESULTS`) overlap-safely.
    Uses only scratch regs `x12..x15` so caller values in `x0..x11` remain intact."""
    if arity > JIT_MAX_PARAMS:
        e.overflow = True
        return
    var drop_slots = cur_depth - (target_depth + arity)
    if drop_slots <= 0:
        return
    var drop_bytes = drop_slots * 8
    if arity <= 0:
        if drop_bytes < 4096:
            e.sub_x_imm(_R24, _R24, UInt32(drop_bytes))
        else:
            e.mov_imm32(_R13, UInt32(drop_bytes))
            e.sub_x(_R24, _R24, _R13)
    elif arity == 1:
        _emit_pop_x(e, _R12)
        if drop_bytes < 4096:
            e.sub_x_imm(_R24, _R24, UInt32(drop_bytes))
        else:
            e.mov_imm32(_R13, UInt32(drop_bytes))
            e.sub_x(_R24, _R24, _R13)
        _emit_push_x(e, _R12)
    else:
        # Ascending copy (low -> high) when shifting downward by drop_bytes > 0 is 100% overlap-safe!
        var arity_bytes = arity * 8
        if arity_bytes < 4096:
            e.sub_x_imm(_R13, _R24, UInt32(arity_bytes))  # x13 = src_base
        else:
            e.mov_imm32(_R15, UInt32(arity_bytes))
            e.sub_x(_R13, _R24, _R15)
        if drop_bytes < 4096:
            e.sub_x_imm(_R24, _R24, UInt32(drop_bytes))
        else:
            e.mov_imm32(_R15, UInt32(drop_bytes))
            e.sub_x(_R24, _R24, _R15)
        if arity_bytes < 4096:
            e.sub_x_imm(_R14, _R24, UInt32(arity_bytes))  # x14 = dst_base
        else:
            e.mov_imm32(_R15, UInt32(arity_bytes))
            e.sub_x(_R14, _R24, _R15)
        for i in range(arity):
            e.ldr_x(_R12, _R13, i * 8)
            e.str_x(_R12, _R14, i * 8)


def _emit_tail_teardown(mut e: Arm64Emitter, frame_bytes: Int):
    """Tears down the current Wasm stack frame in preparation for a tail-call `B`/`BR`."""
    e.sub_x_imm(_R21, _R21, 1)  # call_depth -= 1 (callee prologue increments it back)
    if frame_bytes > 0:
        if frame_bytes < 4096:
            e.add_x_imm(_SP, _SP, UInt32(frame_bytes))
        else:
            e.mov_imm32(_R13, UInt32(frame_bytes))
            e.add_sp_reg(_R13)
    e.ldp_post_sp(_R23, _R19, 16)
    e.ldp_post_sp(_FP, _LR, 16)


def _emit_return_epilogue(
    mut e: Arm64Emitter,
    frame_bytes: Int,
    cur_depth: Int,
    result_arity: Int,
):
    if cur_depth > result_arity:
        _emit_branch_unwind(e, cur_depth, 0, result_arity)
    _emit_tail_teardown(e, frame_bytes)
    e.ret()


def _emit_fp_trunc_checked(
    mut e: Arm64Emitter,
    dst_i64: Bool,
    dst_signed: Bool,
    src_f64: Bool,
    trap_exit_word: Int,
):
    """Checked Wasm trapping float-to-int truncation (`0xA8..0xBF`): traps with `TRAP_INT_OVERFLOW`
    on NaN or out-of-range float, else emits exact `FCVTZS`/`FCVTZU`."""
    # d0 / s0 holds input float
    e.fcmp(src_f64, 0, 0)
    var p_not_nan = e.b_cond(COND_VC, 0)
    _emit_trap(e, WASM_TRAP_INT_OVERFLOW, trap_exit_word)
    e.patch_cond_or_cbz(p_not_nan, e.pc())

    # Range check using exact exclusive bounds (in f64 for full precision across i32/u32/i64/u64!)
    if not src_f64:
        e.fcvt_d_from_s(1, 0)  # d1 = f64(s0)
    else:
        e.fmov_x_from_d(_R9, 0)
        e.fmov_d_from_x(1, _R9)

    var lo_bits: UInt64
    var hi_bits: UInt64
    if not dst_i64 and dst_signed:
        # i32.trunc_s: valid if -2147483649.0 < x < 2147483648.0
        lo_bits = UInt64(0xC1E0000000200000)  # -2147483649.0
        hi_bits = UInt64(0x41E0000000000000)  # +2147483648.0
    elif not dst_i64 and not dst_signed:
        # i32.trunc_u: valid if -1.0 < x < 4294967296.0
        lo_bits = UInt64(0xBFF0000000000000)  # -1.0
        hi_bits = UInt64(0x41F0000000000000)  # +4294967296.0
    elif dst_i64 and dst_signed:
        # i64.trunc_s: valid if -2^63 <= x < 2^63 (note: -2^63 is exact in f64; use >= lo, < hi)
        lo_bits = UInt64(0xC3E0000000000000)  # -9223372036854775808.0
        hi_bits = UInt64(0x43E0000000000000)  # +9223372036854775808.0
    else:
        # i64.trunc_u: valid if -1.0 < x < 2^64
        lo_bits = UInt64(0xBFF0000000000000)  # -1.0
        hi_bits = UInt64(0x43F0000000000000)  # +18446744073709551616.0

    e.mov_imm64(_R9, lo_bits)
    e.fmov_d_from_x(2, _R9)
    e.fcmp(True, 1, 2)
    var p_lo_ok = e.b_cond(COND_GE if (dst_i64 and dst_signed) else COND_GT, 0)
    _emit_trap(e, WASM_TRAP_INT_OVERFLOW, trap_exit_word)
    e.patch_cond_or_cbz(p_lo_ok, e.pc())

    e.mov_imm64(_R9, hi_bits)
    e.fmov_d_from_x(2, _R9)
    e.fcmp(True, 1, 2)
    var p_hi_ok = e.b_cond(COND_MI, 0)  # strictly less than hi
    _emit_trap(e, WASM_TRAP_INT_OVERFLOW, trap_exit_word)
    e.patch_cond_or_cbz(p_hi_ok, e.pc())

    if dst_signed:
        e.fcvtzs(dst_i64, src_f64, _R0, 0)
    else:
        e.fcvtzu(dst_i64, src_f64, _R0, 0)
    if not dst_i64:
        e.mov_w(_R0, _R0)


# ---------------------------------------------------------------------------
# Whole-Module ARM64 Wasm 2.0 JIT Compiler
# ---------------------------------------------------------------------------

def _compile_arm64_func(
    mut e: Arm64Emitter,
    mod: WasmJitModuleInput,
    local_fidx: Int,
    trap_exit_word: Int,
    mut call_patches: List[Tuple[Int, Int]],
) -> Bool:
    """Compiles one validated Wasm function into ARM64 native instructions.
    Returns `False` (rolling back emitted words) if the function uses an unsupported opcode or exceeds frame budget."""
    var saved_pc = e.pc()
    var prev_overflow = e.overflow
    e.overflow = False
    ref fb = mod.functions[local_fidx]
    if fb.type_idx < 0 or fb.type_idx >= len(mod.types):
        e.overflow = prev_overflow
        return False
    ref ft = mod.types[fb.type_idx]
    var n_params = len(ft.params)
    var n_results_vals = len(ft.results)
    var n_locals = n_params + len(fb.local_types)
    if n_params > JIT_MAX_PARAMS or n_locals > JIT_MAX_LOCALS or n_results_vals > JIT_MAX_RESULTS:
        e.overflow = prev_overflow
        return False
    # Reject reference/unsupported params, results, or locals (prevents forged funcref(0) via zero-init)
    var param_slots = 0
    for pi in range(n_params):
        if not jit_is_supported_valtype(ft.params[pi]):
            e.overflow = prev_overflow
            return False
        param_slots += jit_valtype_slots(ft.params[pi])
    var n_results = 0
    for ri in range(n_results_vals):
        if not jit_is_supported_valtype(ft.results[ri]):
            e.overflow = prev_overflow
            return False
        n_results += jit_valtype_slots(ft.results[ri])
    if param_slots > JIT_MAX_PARAMS or n_results > JIT_MAX_RESULTS:
        e.overflow = prev_overflow
        return False

    var all_local_types = List[UInt8](capacity=n_locals)
    for pi in range(n_params):
        all_local_types.append(ft.params[pi])
    for li in range(len(fb.local_types)):
        if not jit_is_supported_valtype(fb.local_types[li]):
            e.overflow = prev_overflow
            return False
        all_local_types.append(fb.local_types[li])

    # Tier-2 Hot-Local Register Allocation:
    # - `x19` is already saved/restored in every function prologue/epilogue -> pin scalar local 0 at ZERO cost!
    # - In leaf functions (`!has_calls`, `n_locals <= 32`), pin up to 4 hot scalar locals (`x19, x5, x6, x7`)!
    # - In non-leaf functions, use `x5..x8` as a basic-block write-through cache (invalidated at merge/call points).
    var has_calls = _arm64_func_has_calls(fb.code)
    var pin_regs = List[Int](length=n_locals, fill=-1)
    if n_locals <= 32:
        if n_locals >= 1 and all_local_types[0] != WASM_VT_V128:
            pin_regs[0] = Int(_R19)
        if not has_calls:
            var leaf_regs = List[Int]()
            leaf_regs.append(Int(_R5))
            leaf_regs.append(Int(_R6))
            leaf_regs.append(Int(_R7))
            var next_leaf = 0
            var scan_lim = min(n_locals, 4)
            for li in range(1, scan_lim):
                if all_local_types[li] != WASM_VT_V128 and next_leaf < len(leaf_regs):
                    pin_regs[li] = leaf_regs[next_leaf]
                    next_leaf += 1

    # Compute stack frame offsets for unpinned locals (1 slot = 8B for scalars, 2 slots = 16B for v128)
    var local_offsets = List[Int](length=n_locals, fill=0)
    var unpinned_slots = 0
    for li in range(n_locals):
        if pin_regs[li] < 0:
            local_offsets[li] = unpinned_slots * 8
            unpinned_slots += jit_valtype_slots(all_local_types[li])
    if unpinned_slots > JIT_MAX_LOCALS:
        e.overflow = prev_overflow
        return False

    # 1. Function Prologue
    e.stp_pre_sp(_FP, _LR, -16)
    e.mov_sp_to_x(_FP)
    e.stp_pre_sp(_R23, _R19, -16)

    # Check call depth <= JIT_MAX_CALL_DEPTH and vstack_sp + (max_depth + 4) * 8 <= vstack_limit
    e.add_x_imm(_R21, _R21, 1)
    e.cmp_x_imm(_R21, UInt32(JIT_MAX_CALL_DEPTH))
    var p_depth_ok = e.b_cond(COND_LS, 0)
    _emit_trap(e, WASM_TRAP_STACK_OVERFLOW, trap_exit_word)
    e.patch_cond_or_cbz(p_depth_ok, e.pc())
    var vstk_need_patch = e.pc()
    e.movz_x(_R9, 0, 0)  # Patched after compile to (max_depth + 4) * 8
    e.add_x(_R10, _R24, _R9)
    e.cmp_x(_R10, _R22)
    var p_vstk_ok = e.b_cond(COND_LS, 0)
    _emit_trap(e, WASM_TRAP_STACK_OVERFLOW, trap_exit_word)
    e.patch_cond_or_cbz(p_vstk_ok, e.pc())

    # Entry basic-block fuel tick (single `subs` matching interpreter op quota)
    _emit_fuel_check(e, jit_count_entry_bb_ops(fb.code), trap_exit_word)

    # Allocate 16-byte aligned local frame on hardware SP; pin base in x23
    var frame_bytes = ((unpinned_slots * 8 + 15) // 16) * 16
    if frame_bytes > 0:
        if frame_bytes < 4096:
            e.sub_x_imm(_SP, _SP, UInt32(frame_bytes))
        else:
            e.mov_imm32(_R13, UInt32(frame_bytes))
            e.sub_sp_reg(_R13)
        e.mov_sp_to_x(_R23)

    # Pop parameters from vstack in reverse order into pinned regs or local frame
    for pi in range(n_params - 1, -1, -1):
        if all_local_types[pi] == WASM_VT_V128:
            _emit_pop_q(e, 0)
            _emit_store_local_q(e, 0, local_offsets[pi])
        elif pin_regs[pi] >= 0:
            _emit_pop_x(e, UInt32(pin_regs[pi]))
        else:
            _emit_pop_x(e, _R9)
            e.str_x(_R9, _R23, local_offsets[pi])
    # Zero-initialize non-param locals
    for li in range(n_params, n_locals):
        if all_local_types[li] == WASM_VT_V128:
            e.str_x(_XZR, _R23, local_offsets[li])
            e.str_x(_XZR, _R23, local_offsets[li] + 8)
        elif pin_regs[li] >= 0:
            e.movz_x(UInt32(pin_regs[li]), 0, 0)
        else:
            e.str_x(_XZR, _R23, local_offsets[li])

    # 2. Single-pass structured Wasm bytecode -> ARM64 codegen
    var ctrl = List[_Arm64CtrlBlock](capacity=16)
    ctrl.append(_Arm64CtrlBlock(_CTRL_FUNC, 0, n_results, 0, saved_pc))
    var lcache = _Arm64LocalCache(enabled=has_calls)
    var v128_depths = List[Int]()
    var depth = 0
    var max_depth = 0
    ref code = fb.code
    var pc = 0
    var clen = len(code)
    var ok = True
    var n_imports = len(mod.import_type_indices)

    while pc < clen and ok:
        var op = code[pc]
        pc += 1
        var top_idx = len(ctrl) - 1
        var is_dead = ctrl[top_idx].unreachable

        # Structured control flow must still be parsed cleanly when unreachable
        if op == 0x02 or op == 0x03 or op == 0x04:  # block / loop / if
            var bt_pc = pc
            var bt_res = jit_decode_blocktype(mod, code, pc)
            if not bt_res[0]:
                ok = False
                break
            var param_arity = bt_res[1]
            var result_arity = bt_res[2]
            lcache.invalidate()
            if op == 0x04:  # if
                if not is_dead:
                    _emit_pop_x(e, _R0)
                    depth -= 1
                    _arm64_trim_v128_depths(v128_depths, depth)
                var base_depth = depth - param_arity if not is_dead else depth
                if not is_dead and base_depth < 0:
                    ok = False
                    break
                var b_else = -1
                if not is_dead:
                    b_else = e.cbz_w(_R0, 0)
                    _emit_fuel_check(e, 1, trap_exit_word)
                var blk = _Arm64CtrlBlock(_CTRL_IF, param_arity, result_arity, base_depth, e.pc(), bt_pc)
                blk.else_patch_idx = b_else
                blk.unreachable = is_dead
                ctrl.append(blk^)
            elif op == 0x03:  # loop
                var base_depth = depth - param_arity if not is_dead else depth
                if not is_dead and base_depth < 0:
                    ok = False
                    break
                var loop_start = e.pc()
                if not is_dead:
                    _emit_fuel_check(e, 1, trap_exit_word)
                var blk = _Arm64CtrlBlock(_CTRL_LOOP, param_arity, result_arity, base_depth, loop_start, bt_pc)
                blk.unreachable = is_dead
                ctrl.append(blk^)
            else:  # block
                var base_depth = depth - param_arity if not is_dead else depth
                if not is_dead and base_depth < 0:
                    ok = False
                    break
                if not is_dead:
                    _emit_fuel_check(e, 1, trap_exit_word)
                var blk = _Arm64CtrlBlock(_CTRL_BLOCK, param_arity, result_arity, base_depth, e.pc(), bt_pc)
                blk.unreachable = is_dead
                ctrl.append(blk^)
            continue

        if op == 0x05:  # else
            if top_idx < 0 or ctrl[top_idx].kind != _CTRL_IF:
                ok = False
                break
            lcache.invalidate()
            if not is_dead:
                ctrl[top_idx].end_patches.append(e.b(0))
            if ctrl[top_idx].else_patch_idx >= 0:
                e.patch_cond_or_cbz(ctrl[top_idx].else_patch_idx, e.pc())
                ctrl[top_idx].else_patch_idx = -1
            depth = ctrl[top_idx].stack_depth + ctrl[top_idx].param_arity
            _arm64_trim_v128_depths(v128_depths, depth)
            var parent_dead = ctrl[top_idx - 1].unreachable if top_idx > 0 else False
            ctrl[top_idx].unreachable = parent_dead
            if not parent_dead:
                _emit_fuel_check(e, 1, trap_exit_word)
            continue

        if op == 0x0B:  # end
            var blk = ctrl.pop()
            lcache.invalidate()
            if blk.kind == _CTRL_FUNC:
                if not blk.unreachable and depth > n_results:
                    _emit_branch_unwind(e, depth, 0, n_results)
                var end_pc = e.pc()
                for pi in range(len(blk.end_patches)):
                    e.patch_b_or_bl(blk.end_patches[pi], end_pc)
                if not blk.unreachable or len(blk.end_patches) > 0:
                    _emit_return_epilogue(e, frame_bytes, n_results, n_results)
                break
            if blk.else_patch_idx >= 0:
                e.patch_cond_or_cbz(blk.else_patch_idx, e.pc())
            var end_pc = e.pc()
            for pi in range(len(blk.end_patches)):
                e.patch_b_or_bl(blk.end_patches[pi], end_pc)
            depth = blk.stack_depth + blk.result_arity
            _arm64_record_block_results(v128_depths, mod, code, blk.bt_pc, blk.stack_depth)
            if depth > max_depth:
                max_depth = depth
            continue

        # Skip unreachable dead-code immediates cleanly
        if is_dead:
            if (
                op == 0x0C
                or op == 0x0D
                or op == 0x10
                or op == 0x12
                or (op >= 0x20 and op <= 0x26)
                or op == 0xD2
            ):
                _ = jit_read_u32_leb(code, pc)
            elif op == 0xD0:
                pc += 1
            elif op == 0xD1:
                pass
            elif op == 0x0E:
                var n_t = Int(jit_read_u32_leb(code, pc))
                if n_t < 0 or n_t >= clen - pc or n_t > 16384:
                    ok = False
                    break
                for _ in range(n_t + 1):
                    _ = jit_read_u32_leb(code, pc)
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
            continue

        # Live opcodes
        if op == 0x00:  # unreachable
            lcache.invalidate()
            _emit_trap(e, WASM_TRAP_UNREACHABLE, trap_exit_word)
            ctrl[top_idx].unreachable = True
        elif op == 0x01:  # nop
            pass
        elif op == 0x0C:  # br
            lcache.invalidate()
            var lidx = Int(jit_read_u32_leb(code, pc))
            var ti = top_idx - lidx
            if ti < 0:
                ok = False
                break
            var t_kind = ctrl[ti].kind
            var t_arity = ctrl[ti].param_arity if t_kind == _CTRL_LOOP else ctrl[ti].result_arity
            _emit_branch_unwind(e, depth, ctrl[ti].stack_depth, t_arity)
            if t_kind == _CTRL_LOOP:
                _ = e.b(ctrl[ti].start_word - e.pc())
            else:
                ctrl[ti].end_patches.append(e.b(0))
            ctrl[top_idx].unreachable = True
        elif op == 0x0D:  # br_if
            lcache.invalidate()
            var lidx = Int(jit_read_u32_leb(code, pc))
            var ti = top_idx - lidx
            if ti < 0:
                ok = False
                break
            _emit_pop_x(e, _R0)
            depth -= 1
            _arm64_trim_v128_depths(v128_depths, depth)
            var p_skip = e.cbz_w(_R0, 0)
            var t_kind = ctrl[ti].kind
            var t_arity = ctrl[ti].param_arity if t_kind == _CTRL_LOOP else ctrl[ti].result_arity
            _emit_branch_unwind(e, depth, ctrl[ti].stack_depth, t_arity)
            if t_kind == _CTRL_LOOP:
                _ = e.b(ctrl[ti].start_word - e.pc())
            else:
                ctrl[ti].end_patches.append(e.b(0))
            e.patch_cond_or_cbz(p_skip, e.pc())
        elif op == 0x0E:  # br_table (O(1) PC-relative jump table for >= 4 cases!)
            lcache.invalidate()
            var n_t = Int(jit_read_u32_leb(code, pc))
            if n_t < 0 or n_t >= clen - pc or n_t > 16384:
                ok = False
                break
            var labels = List[Int](capacity=n_t + 1)
            for _ in range(n_t + 1):
                labels.append(Int(jit_read_u32_leb(code, pc)))
            for li in range(n_t + 1):
                if top_idx - labels[li] < 0:
                    ok = False
                    break
            if not ok:
                break
            _emit_pop_x(e, _R0)  # selector index in w0
            depth -= 1
            if n_t >= 4 and n_t <= 16384:
                # O(1) bounds-clamped PC-relative jump table:
                #   x0 = min_u(u32(w0), n_t)
                #   adr x1, table
                #   ldrsw x2, [x1, x0, lsl #2]
                #   add x1, x1, x2
                #   br x1
                e.mov_w(_R0, _R0)
                e.mov_imm32(_R1, UInt32(n_t))
                e.cmp_x(_R0, _R1)
                e.csel_x(_R0, _R0, _R1, COND_CC)
                var adr_idx = e.adr(_R1, 0)
                e.ldrsw_x_reg(_R2, _R1, _R0)
                e.add_x(_R1, _R1, _R2)
                e.br(_R1)
                var table_word = e.pc()
                e.patch_adr(adr_idx, table_word)
                for _ in range(n_t + 1):
                    e.emit(UInt32(0))
                # Deduplicate target stubs by unique label depth
                var uniq_labels = List[Int]()
                var uniq_stubs = List[Int]()
                for ci in range(n_t + 1):
                    var lbl_d = labels[ci]
                    var found_stub = -1
                    for ui in range(len(uniq_labels)):
                        if uniq_labels[ui] == lbl_d:
                            found_stub = uniq_stubs[ui]
                            break
                    if found_stub < 0:
                        var ti = top_idx - lbl_d
                        var t_kind = ctrl[ti].kind
                        var t_arity = ctrl[ti].param_arity if t_kind == _CTRL_LOOP else ctrl[ti].result_arity
                        if t_kind == _CTRL_LOOP and depth == ctrl[ti].stack_depth + t_arity:
                            found_stub = ctrl[ti].start_word
                        else:
                            found_stub = e.pc()
                            _emit_branch_unwind(e, depth, ctrl[ti].stack_depth, t_arity)
                            if t_kind == _CTRL_LOOP:
                                _ = e.b(ctrl[ti].start_word - e.pc())
                            else:
                                ctrl[ti].end_patches.append(e.b(0))
                        uniq_labels.append(lbl_d)
                        uniq_stubs.append(found_stub)
                    var rel_bytes = (found_stub - table_word) * 4
                    e.words[table_word + ci] = UInt32(Int32(rel_bytes))
            else:
                for case_i in range(n_t):
                    e.mov_imm32(_R1, UInt32(case_i))
                    e.cmp_w(_R0, _R1)
                    var p_next = e.b_cond(COND_NE, 0)
                    var ti = top_idx - labels[case_i]
                    var t_kind = ctrl[ti].kind
                    var t_arity = ctrl[ti].param_arity if t_kind == _CTRL_LOOP else ctrl[ti].result_arity
                    _emit_branch_unwind(e, depth, ctrl[ti].stack_depth, t_arity)
                    if t_kind == _CTRL_LOOP:
                        _ = e.b(ctrl[ti].start_word - e.pc())
                    else:
                        ctrl[ti].end_patches.append(e.b(0))
                    e.patch_cond_or_cbz(p_next, e.pc())
                var def_ti = top_idx - labels[n_t]
                var dt_kind = ctrl[def_ti].kind
                var dt_arity = ctrl[def_ti].param_arity if dt_kind == _CTRL_LOOP else ctrl[def_ti].result_arity
                _emit_branch_unwind(e, depth, ctrl[def_ti].stack_depth, dt_arity)
                if dt_kind == _CTRL_LOOP:
                    _ = e.b(ctrl[def_ti].start_word - e.pc())
                else:
                    ctrl[def_ti].end_patches.append(e.b(0))
            ctrl[top_idx].unreachable = True
        elif op == 0x0F:  # return
            lcache.invalidate()
            _emit_return_epilogue(e, frame_bytes, depth, n_results)
            ctrl[top_idx].unreachable = True
        elif op == 0x10:  # call
            lcache.invalidate()
            var callee_global = Int(jit_read_u32_leb(code, pc))
            var c_tidx = mod.func_type_idx(callee_global)
            if c_tidx < 0 or c_tidx >= len(mod.types):
                ok = False
                break
            ref c_sig = mod.types[c_tidx]
            if not jit_type_sig_supported(c_sig):
                ok = False
                break
            var c_np = jit_sig_param_slots(c_sig)
            var c_nr = jit_sig_result_slots(c_sig)
            if depth < c_np:
                ok = False
                break
            if callee_global < n_imports:
                # Host imports only accept scalar params/results
                for pi in range(len(c_sig.params)):
                    if not jit_is_scalar_valtype(c_sig.params[pi]):
                        ok = False
                for ri in range(len(c_sig.results)):
                    if not jit_is_scalar_valtype(c_sig.results[ri]):
                        ok = False
                if not ok:
                    break
                # Live host-import C-ABI call: new_vsp = host_call_fn(ctx_addr, import_idx, vstack_sp)
                e.str_x(_R25, _R28, JCTX_FUEL)
                e.mov_x(_R0, _R28)
                e.mov_imm32(_R1, UInt32(callee_global))
                e.mov_x(_R2, _R24)
                e.ldr_x(_R16, _R28, JCTX_HOST_CALL_FN)
                e.blr(_R16)
                e.mov_x(_R24, _R0)
                # Refresh fuel/mem_base/mem_size & check trap_code
                e.ldr_x(_R25, _R28, JCTX_FUEL)
                e.ldr_x(_R27, _R28, JCTX_MEM_BASE)
                e.ldr_x(_R26, _R28, JCTX_MEM_SIZE)
                e.ldr_x(_R0, _R28, JCTX_TRAP_CODE)
                var p_no_trap = e.cbz_x(_R0, 0)
                _ = e.b(trap_exit_word - e.pc())
                e.patch_cond_or_cbz(p_no_trap, e.pc())
            else:
                var callee_local = callee_global - n_imports
                call_patches.append((e.bl(0), callee_local))
            var call_base = depth - c_np
            _arm64_trim_v128_depths(v128_depths, call_base)
            var cur_d = call_base
            for ri in range(len(c_sig.results)):
                var rty = c_sig.results[ri]
                cur_d += jit_valtype_slots(rty)
                if rty == WASM_VT_V128:
                    v128_depths.append(cur_d)
            depth = call_base + c_nr
        elif op == 0x11:  # call_indirect
            lcache.invalidate()
            var exp_tidx = Int(jit_read_u32_leb(code, pc))
            _ = jit_read_u32_leb(code, pc)  # table idx (0)
            if exp_tidx < 0 or exp_tidx >= len(mod.types):
                ok = False
                break
            ref c_sig = mod.types[exp_tidx]
            if not jit_type_sig_supported(c_sig):
                ok = False
                break
            var exp_canon = mod.canonical_type_id(exp_tidx)
            var c_np = jit_sig_param_slots(c_sig)
            var c_nr = jit_sig_result_slots(c_sig)
            if depth < c_np + 1:
                ok = False
                break
            _emit_pop_x(e, _R0)  # table index in w0
            depth -= 1
            e.mov_w(_R0, _R0)
            # Bounds check against ctx.table_len
            e.ldr_x(_R1, _R28, JCTX_TABLE_LEN)
            e.cmp_x(_R0, _R1)
            var p_tb_ok = e.b_cond(COND_CC, 0)
            _emit_trap(e, WASM_TRAP_BOUNDS, trap_exit_word)
            e.patch_cond_or_cbz(p_tb_ok, e.pc())
            # Load global_fidx = table_ptr[idx]
            e.ldr_x(_R2, _R28, JCTX_TABLE_PTR)
            e.ldr_x_reg(_R0, _R2, _R0)  # x0 = global_fidx (-1 if null)
            # Check non-negative and < n_total_funcs
            e.ldr_x(_R1, _R28, JCTX_N_TOTAL_FUNCS)
            e.cmp_x(_R0, _R1)
            var p_fn_ok = e.b_cond(COND_CC, 0)  # unsigned < catches negative -1 too!
            _emit_trap(e, WASM_TRAP_UNREACHABLE, trap_exit_word)
            e.patch_cond_or_cbz(p_fn_ok, e.pc())
            # Check canonical type ID matches expected
            e.ldr_x(_R2, _R28, JCTX_FUNC_TYPES_PTR)
            e.ldr_x_reg(_R3, _R2, _R0)
            e.mov_imm32(_R4, UInt32(exp_canon))
            e.cmp_x(_R3, _R4)
            var p_sig_ok = e.b_cond(COND_EQ, 0)
            _emit_trap(e, WASM_TRAP_INVALID_OP, trap_exit_word)
            e.patch_cond_or_cbz(p_sig_ok, e.pc())
            # Dispatch import vs compiled defined function
            e.ldr_x(_R1, _R28, JCTX_N_IMPORTS)
            e.cmp_x(_R0, _R1)
            var p_is_defined = e.b_cond(COND_CS, 0)
            # Import dispatch via host_call_fn
            e.str_x(_R25, _R28, JCTX_FUEL)
            e.mov_x(_R1, _R0)
            e.mov_x(_R0, _R28)
            e.mov_x(_R2, _R24)
            e.ldr_x(_R16, _R28, JCTX_HOST_CALL_FN)
            e.blr(_R16)
            e.mov_x(_R24, _R0)
            e.ldr_x(_R25, _R28, JCTX_FUEL)
            e.ldr_x(_R27, _R28, JCTX_MEM_BASE)
            e.ldr_x(_R26, _R28, JCTX_MEM_SIZE)
            e.ldr_x(_R0, _R28, JCTX_TRAP_CODE)
            var p_imp_ok = e.cbz_x(_R0, 0)
            _ = e.b(trap_exit_word - e.pc())
            e.patch_cond_or_cbz(p_imp_ok, e.pc())
            var p_done_ind = e.b(0)
            # Defined function dispatch via ctx.func_addrs_ptr[global_fidx]
            e.patch_cond_or_cbz(p_is_defined, e.pc())
            e.ldr_x(_R2, _R28, JCTX_FUNC_ADDRS_PTR)
            e.ldr_x_reg(_R16, _R2, _R0)
            var p_addr_ok = e.cbnz_x(_R16, 0)
            _emit_trap(e, WASM_TRAP_BOUNDS, trap_exit_word)
            e.patch_cond_or_cbz(p_addr_ok, e.pc())
            e.blr(_R16)
            e.patch_b_or_bl(p_done_ind, e.pc())
            var call_base = depth - c_np
            _arm64_trim_v128_depths(v128_depths, call_base)
            var cur_d = call_base
            for ri in range(len(c_sig.results)):
                var rty = c_sig.results[ri]
                cur_d += jit_valtype_slots(rty)
                if rty == WASM_VT_V128:
                    v128_depths.append(cur_d)
            depth = call_base + c_nr
        elif op == 0x12:  # return_call (Wasm 3.0 true tail call!)
            lcache.invalidate()
            var callee_global = Int(jit_read_u32_leb(code, pc))
            var c_tidx = mod.func_type_idx(callee_global)
            if c_tidx < 0 or c_tidx >= len(mod.types):
                ok = False
                break
            ref c_sig = mod.types[c_tidx]
            if not jit_type_sig_supported(c_sig):
                ok = False
                break
            var c_np = jit_sig_param_slots(c_sig)
            var c_nr = jit_sig_result_slots(c_sig)
            if c_nr != n_results or len(c_sig.results) != n_results_vals or depth < c_np:
                ok = False
                break
            var res_match = True
            for ri in range(len(c_sig.results)):
                if c_sig.results[ri] != ft.results[ri]:
                    res_match = False
                    break
            if not res_match:
                ok = False
                break
            if c_nr > max_depth:
                max_depth = c_nr
            if depth > c_np:
                _emit_branch_unwind(e, depth, 0, c_np)
            if callee_global < n_imports:
                for pi in range(len(c_sig.params)):
                    if not jit_is_scalar_valtype(c_sig.params[pi]):
                        ok = False
                for ri in range(len(c_sig.results)):
                    if not jit_is_scalar_valtype(c_sig.results[ri]):
                        ok = False
                if not ok:
                    break
                e.str_x(_R25, _R28, JCTX_FUEL)
                e.mov_x(_R0, _R28)
                e.mov_imm32(_R1, UInt32(callee_global))
                e.mov_x(_R2, _R24)
                e.ldr_x(_R16, _R28, JCTX_HOST_CALL_FN)
                e.blr(_R16)
                e.mov_x(_R24, _R0)
                e.ldr_x(_R25, _R28, JCTX_FUEL)
                e.ldr_x(_R27, _R28, JCTX_MEM_BASE)
                e.ldr_x(_R26, _R28, JCTX_MEM_SIZE)
                e.ldr_x(_R0, _R28, JCTX_TRAP_CODE)
                var p_no_trap = e.cbz_x(_R0, 0)
                _ = e.b(trap_exit_word - e.pc())
                e.patch_cond_or_cbz(p_no_trap, e.pc())
                _emit_return_epilogue(e, frame_bytes, c_nr, c_nr)
            else:
                _emit_tail_teardown(e, frame_bytes)
                call_patches.append((e.b(0), callee_global - n_imports))
            ctrl[top_idx].unreachable = True
        elif op == 0x13:  # return_call_indirect (Wasm 3.0 true indirect tail call!)
            lcache.invalidate()
            var exp_tidx = Int(jit_read_u32_leb(code, pc))
            _ = jit_read_u32_leb(code, pc)  # table idx (0)
            if exp_tidx < 0 or exp_tidx >= len(mod.types):
                ok = False
                break
            ref c_sig = mod.types[exp_tidx]
            if not jit_type_sig_supported(c_sig):
                ok = False
                break
            var exp_canon = mod.canonical_type_id(exp_tidx)
            var c_np = jit_sig_param_slots(c_sig)
            var c_nr = jit_sig_result_slots(c_sig)
            if c_nr != n_results or len(c_sig.results) != n_results_vals or depth < c_np + 1:
                ok = False
                break
            var res_match = True
            for ri in range(len(c_sig.results)):
                if c_sig.results[ri] != ft.results[ri]:
                    res_match = False
                    break
            if not res_match:
                ok = False
                break
            if c_nr > max_depth:
                max_depth = c_nr
            _emit_pop_x(e, _R0)  # table index in w0
            depth -= 1
            e.mov_w(_R0, _R0)
            e.ldr_x(_R1, _R28, JCTX_TABLE_LEN)
            e.cmp_x(_R0, _R1)
            var p_tb_ok = e.b_cond(COND_CC, 0)
            _emit_trap(e, WASM_TRAP_BOUNDS, trap_exit_word)
            e.patch_cond_or_cbz(p_tb_ok, e.pc())
            e.ldr_x(_R2, _R28, JCTX_TABLE_PTR)
            e.ldr_x_reg(_R0, _R2, _R0)
            e.ldr_x(_R1, _R28, JCTX_N_TOTAL_FUNCS)
            e.cmp_x(_R0, _R1)
            var p_fn_ok = e.b_cond(COND_CC, 0)
            _emit_trap(e, WASM_TRAP_UNREACHABLE, trap_exit_word)
            e.patch_cond_or_cbz(p_fn_ok, e.pc())
            e.ldr_x(_R2, _R28, JCTX_FUNC_TYPES_PTR)
            e.ldr_x_reg(_R3, _R2, _R0)
            e.mov_imm32(_R4, UInt32(exp_canon))
            e.cmp_x(_R3, _R4)
            var p_sig_ok = e.b_cond(COND_EQ, 0)
            _emit_trap(e, WASM_TRAP_INVALID_OP, trap_exit_word)
            e.patch_cond_or_cbz(p_sig_ok, e.pc())
            # Unwind vstack preserving c_np args (only clobbers x12..x15; x0 stays intact!)
            if depth > c_np:
                _emit_branch_unwind(e, depth, 0, c_np)
            e.ldr_x(_R1, _R28, JCTX_N_IMPORTS)
            e.cmp_x(_R0, _R1)
            var p_is_defined = e.b_cond(COND_CS, 0)
            # Import path
            e.str_x(_R25, _R28, JCTX_FUEL)
            e.mov_x(_R1, _R0)
            e.mov_x(_R0, _R28)
            e.mov_x(_R2, _R24)
            e.ldr_x(_R16, _R28, JCTX_HOST_CALL_FN)
            e.blr(_R16)
            e.mov_x(_R24, _R0)
            e.ldr_x(_R25, _R28, JCTX_FUEL)
            e.ldr_x(_R27, _R28, JCTX_MEM_BASE)
            e.ldr_x(_R26, _R28, JCTX_MEM_SIZE)
            e.ldr_x(_R0, _R28, JCTX_TRAP_CODE)
            var p_imp_ok = e.cbz_x(_R0, 0)
            _ = e.b(trap_exit_word - e.pc())
            e.patch_cond_or_cbz(p_imp_ok, e.pc())
            _emit_return_epilogue(e, frame_bytes, c_nr, c_nr)
            # Defined function true indirect tail jump via BR x16
            e.patch_cond_or_cbz(p_is_defined, e.pc())
            e.ldr_x(_R2, _R28, JCTX_FUNC_ADDRS_PTR)
            e.ldr_x_reg(_R16, _R2, _R0)
            var p_addr_ok = e.cbnz_x(_R16, 0)
            _emit_trap(e, WASM_TRAP_BOUNDS, trap_exit_word)
            e.patch_cond_or_cbz(p_addr_ok, e.pc())
            _emit_tail_teardown(e, frame_bytes)
            e.br(_R16)
            ctrl[top_idx].unreachable = True
        elif op == 0x1A:  # drop
            if _arm64_top_is_v128(v128_depths, depth):
                _ = v128_depths.pop()
                e.sub_x_imm(_R24, _R24, 16)
                depth -= 2
            else:
                e.sub_x_imm(_R24, _R24, 8)
                depth -= 1
        elif op == 0x1B or op == 0x1C:  # select / select t*
            var sel_is_v128 = False
            if op == 0x1C:
                var nv = Int(jit_read_u32_leb(code, pc))
                if nv != 1 or pc >= clen or not jit_is_supported_valtype(code[pc]):
                    ok = False
                    break
                sel_is_v128 = code[pc] == WASM_VT_V128
                pc += nv
            _emit_pop_x(e, _R2)  # cond
            depth -= 1
            if op == 0x1B:
                sel_is_v128 = _arm64_top_is_v128(v128_depths, depth)
            if sel_is_v128:
                _emit_pop_q(e, 1)  # val2
                _emit_pop_q(e, 0)  # val1
                depth -= 4
                _arm64_trim_v128_depths(v128_depths, depth)
                var p_keep = e.cbnz_w(_R2, 0)
                e.orr_v16b(0, 1, 1)  # v0 = v1
                e.patch_cond_or_cbz(p_keep, e.pc())
                _emit_push_q(e, 0)
                depth += 2
                v128_depths.append(depth)
            else:
                _emit_pop_x(e, _R1)  # val2
                _emit_pop_x(e, _R0)  # val1
                e.cmp_w_imm(_R2, 0)
                e.csel_x(_R0, _R0, _R1, COND_NE)
                _emit_push_x(e, _R0)
                depth -= 1
        elif op == 0x20:  # local.get (+ Tier-2 Peephole Fusion!)
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx < 0 or idx >= n_locals:
                ok = False
                break
            if all_local_types[idx] == WASM_VT_V128:
                _emit_load_local_q(e, 0, local_offsets[idx])
                _emit_push_q(e, 0)
                depth += 2
                v128_depths.append(depth)
            else:
                var fused = False
                # Pattern 3a: local.get a; local.set dst (direct reg/local copy, zero vstack traffic)
                if pc < clen and code[pc] == 0x21:
                    var p2 = pc + 1
                    var dst = Int(jit_read_u32_leb(code, p2))
                    if dst >= 0 and dst < n_locals and all_local_types[dst] != WASM_VT_V128:
                        var ra = lcache.read_scalar_reg(e, idx, pin_regs, local_offsets, _R0)
                        lcache.write_scalar(e, dst, ra, pin_regs, local_offsets)
                        pc = p2
                        fused = True
                # Patterns 1 & 2 (i32 hot-loop peepholes):
                #   local.get a; (local.get b | i32.const k); (i32.cmp + if/br_if | i32.add/sub/mul [+ set/tee])
                if not fused and all_local_types[idx] == WASM_VT_I32 and pc < clen:
                    var op2 = code[pc]
                    if op2 == 0x20 or op2 == 0x41:
                        var p2 = pc + 1
                        var rhs_is_const = op2 == 0x41
                        var rhs_idx = -1
                        var rhs_imm: Int32 = 0
                        var rhs_ok: Bool
                        if rhs_is_const:
                            rhs_imm = jit_read_i32_leb(code, p2)
                            rhs_ok = True
                        else:
                            rhs_idx = Int(jit_read_u32_leb(code, p2))
                            rhs_ok = (
                                rhs_idx >= 0
                                and rhs_idx < n_locals
                                and all_local_types[rhs_idx] == WASM_VT_I32
                            )
                        if rhs_ok and p2 < clen:
                            var op3 = code[p2]
                            var p3 = p2 + 1
                            # Pattern 1: local.get a + (local.get b | i32.const k) + i32.<cmp> + (if | br_if)
                            if op3 >= 0x46 and op3 <= 0x4F and p3 < clen:
                                var op4 = code[p3]
                                if op4 == 0x04:  # fused cmp + if
                                    var bt_pc_f = p3 + 1
                                    var p4 = bt_pc_f
                                    var bt_res = jit_decode_blocktype(mod, code, p4)
                                    if bt_res[0] and depth - bt_res[1] >= 0:
                                        var ra = lcache.read_scalar_reg(e, idx, pin_regs, local_offsets, _R0)
                                        if rhs_is_const:
                                            var iv = Int(rhs_imm)
                                            if iv >= 0 and iv <= 4095:
                                                e.cmp_w_imm(ra, UInt32(iv))
                                            else:
                                                e.mov_imm32(_R1, UInt32(rhs_imm))
                                                e.cmp_w(ra, _R1)
                                        else:
                                            var rb = lcache.read_scalar_reg(
                                                e, rhs_idx, pin_regs, local_offsets, _R1, avoid_reg=ra
                                            )
                                            e.cmp_w(ra, rb)
                                        lcache.invalidate()
                                        var inv_cond = _arm64_i32_cmp_cond(op3) ^ 1
                                        var b_else = e.b_cond(inv_cond, 0)
                                        _emit_fuel_check(e, 1, trap_exit_word)
                                        var base_depth = depth - bt_res[1]
                                        var blk = _Arm64CtrlBlock(
                                            _CTRL_IF, bt_res[1], bt_res[2], base_depth, e.pc(), bt_pc_f
                                        )
                                        blk.else_patch_idx = b_else
                                        blk.unreachable = False
                                        ctrl.append(blk^)
                                        pc = p4
                                        fused = True
                                elif op4 == 0x0D:  # fused cmp + br_if
                                    var p4 = p3 + 1
                                    var lidx = Int(jit_read_u32_leb(code, p4))
                                    var ti = top_idx - lidx
                                    if ti >= 0:
                                        var ra = lcache.read_scalar_reg(e, idx, pin_regs, local_offsets, _R0)
                                        if rhs_is_const:
                                            var iv = Int(rhs_imm)
                                            if iv >= 0 and iv <= 4095:
                                                e.cmp_w_imm(ra, UInt32(iv))
                                            else:
                                                e.mov_imm32(_R1, UInt32(rhs_imm))
                                                e.cmp_w(ra, _R1)
                                        else:
                                            var rb = lcache.read_scalar_reg(
                                                e, rhs_idx, pin_regs, local_offsets, _R1, avoid_reg=ra
                                            )
                                            e.cmp_w(ra, rb)
                                        lcache.invalidate()
                                        var inv_cond = _arm64_i32_cmp_cond(op3) ^ 1
                                        var p_skip = e.b_cond(inv_cond, 0)
                                        var t_kind = ctrl[ti].kind
                                        var t_arity = (
                                            ctrl[ti].param_arity if t_kind == _CTRL_LOOP else ctrl[ti].result_arity
                                        )
                                        _emit_branch_unwind(e, depth, ctrl[ti].stack_depth, t_arity)
                                        if t_kind == _CTRL_LOOP:
                                            _ = e.b(ctrl[ti].start_word - e.pc())
                                        else:
                                            ctrl[ti].end_patches.append(e.b(0))
                                        e.patch_cond_or_cbz(p_skip, e.pc())
                                        pc = p4
                                        fused = True
                            # Pattern 2: local.get a + (local.get b | i32.const k) + i32.{add,sub,mul} [+ set/tee]
                            elif op3 == 0x6A or op3 == 0x6B or op3 == 0x6C:
                                var ra = lcache.read_scalar_reg(e, idx, pin_regs, local_offsets, _R0)
                                var dst_set = -1
                                var dst_tee = -1
                                var p_after = p3
                                if p3 < clen and (code[p3] == 0x21 or code[p3] == 0x22):
                                    var p4 = p3 + 1
                                    var d = Int(jit_read_u32_leb(code, p4))
                                    if d >= 0 and d < n_locals and all_local_types[d] == WASM_VT_I32:
                                        if code[p3] == 0x21:
                                            dst_set = d
                                        else:
                                            dst_tee = d
                                        p_after = p4
                                # Choose result register directly into pinned dst when possible!
                                var out_reg = _R0
                                if dst_set >= 0 and pin_regs[dst_set] >= 0:
                                    out_reg = UInt32(pin_regs[dst_set])
                                elif dst_tee >= 0 and pin_regs[dst_tee] >= 0:
                                    out_reg = UInt32(pin_regs[dst_tee])
                                if rhs_is_const:
                                    var iv = Int(rhs_imm)
                                    if op3 == 0x6A and iv >= 0 and iv <= 4095:
                                        e.add_w_imm(out_reg, ra, UInt32(iv))
                                    elif op3 == 0x6B and iv >= 0 and iv <= 4095:
                                        e.sub_w_imm(out_reg, ra, UInt32(iv))
                                    else:
                                        e.mov_imm32(_R1, UInt32(rhs_imm))
                                        if op3 == 0x6A:
                                            e.add_w(out_reg, ra, _R1)
                                        elif op3 == 0x6B:
                                            e.sub_w(out_reg, ra, _R1)
                                        else:
                                            e.mul_w(out_reg, ra, _R1)
                                else:
                                    var rb = lcache.read_scalar_reg(
                                        e, rhs_idx, pin_regs, local_offsets, _R1, avoid_reg=ra
                                    )
                                    if op3 == 0x6A:
                                        e.add_w(out_reg, ra, rb)
                                    elif op3 == 0x6B:
                                        e.sub_w(out_reg, ra, rb)
                                    else:
                                        e.mul_w(out_reg, ra, rb)
                                if dst_set >= 0:
                                    lcache.write_scalar(e, dst_set, out_reg, pin_regs, local_offsets)
                                    pc = p_after
                                    fused = True
                                elif dst_tee >= 0:
                                    lcache.write_scalar(e, dst_tee, out_reg, pin_regs, local_offsets)
                                    # Pattern 2b: ... local.tee d; local.get c; i32.{add,sub,mul}; local.set dst2!
                                    var chained = False
                                    if p_after < clen and code[p_after] == 0x20:
                                        var p5 = p_after + 1
                                        var idx_c = Int(jit_read_u32_leb(code, p5))
                                        if (
                                            idx_c >= 0
                                            and idx_c < n_locals
                                            and all_local_types[idx_c] == WASM_VT_I32
                                            and p5 < clen
                                            and (code[p5] == 0x6A or code[p5] == 0x6B or code[p5] == 0x6C)
                                        ):
                                            var op_ch = code[p5]
                                            var p6 = p5 + 1
                                            if p6 < clen and code[p6] == 0x21:
                                                var p7 = p6 + 1
                                                var dst2 = Int(jit_read_u32_leb(code, p7))
                                                if dst2 >= 0 and dst2 < n_locals and all_local_types[dst2] == WASM_VT_I32:
                                                    var rc = lcache.read_scalar_reg(
                                                        e, idx_c, pin_regs, local_offsets, _R1, avoid_reg=out_reg
                                                    )
                                                    var out2 = (
                                                        UInt32(pin_regs[dst2]) if pin_regs[dst2] >= 0 else _R0
                                                    )
                                                    if op_ch == 0x6A:
                                                        e.add_w(out2, out_reg, rc)
                                                    elif op_ch == 0x6B:
                                                        e.sub_w(out2, out_reg, rc)
                                                    else:
                                                        e.mul_w(out2, out_reg, rc)
                                                    lcache.write_scalar(e, dst2, out2, pin_regs, local_offsets)
                                                    pc = p7
                                                    chained = True
                                    if not chained:
                                        _emit_push_x(e, out_reg)
                                        depth += 1
                                        pc = p_after
                                    fused = True
                                else:
                                    _emit_push_x(e, out_reg)
                                    depth += 1
                                    pc = p_after
                                    fused = True
                if not fused:
                    var r = lcache.read_scalar_reg(e, idx, pin_regs, local_offsets, _R0)
                    _emit_push_x(e, r)
                    depth += 1
        elif op == 0x21:  # local.set
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx < 0 or idx >= n_locals:
                ok = False
                break
            if all_local_types[idx] == WASM_VT_V128:
                _emit_pop_q(e, 0)
                _emit_store_local_q(e, 0, local_offsets[idx])
                depth -= 2
                _arm64_trim_v128_depths(v128_depths, depth)
            else:
                if pin_regs[idx] >= 0:
                    _emit_pop_x(e, UInt32(pin_regs[idx]))
                else:
                    _emit_pop_x(e, _R0)
                    lcache.write_scalar(e, idx, _R0, pin_regs, local_offsets)
                depth -= 1
        elif op == 0x22:  # local.tee
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx < 0 or idx >= n_locals:
                ok = False
                break
            if all_local_types[idx] == WASM_VT_V128:
                e.ldur_q(0, _R24, -16)
                _emit_store_local_q(e, 0, local_offsets[idx])
            else:
                if pin_regs[idx] >= 0:
                    e.ldur_x(UInt32(pin_regs[idx]), _R24, -8)
                else:
                    e.ldur_x(_R0, _R24, -8)
                    lcache.write_scalar(e, idx, _R0, pin_regs, local_offsets)
        elif op == 0x23:  # global.get
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx < 0 or idx >= mod.n_globals:
                ok = False
                break
            if idx < len(mod.global_types) and mod.global_types[idx] == WASM_VT_V128:
                ok = False
                break
            if idx < 4096:
                e.ldr_x(_R0, _R20, idx * 8)
            else:
                e.mov_imm32(_R1, UInt32(idx))
                e.ldr_x_reg(_R0, _R20, _R1)
            _emit_push_x(e, _R0)
            depth += 1
        elif op == 0x24:  # global.set
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx < 0 or idx >= mod.n_globals:
                ok = False
                break
            if idx < len(mod.global_types) and mod.global_types[idx] == WASM_VT_V128:
                ok = False
                break
            _emit_pop_x(e, _R0)
            if idx < 4096:
                e.str_x(_R0, _R20, idx * 8)
            else:
                e.mov_imm32(_R1, UInt32(idx))
                e.str_x_reg(_R0, _R20, _R1)
            depth -= 1
        # --- Linear Memory Loads (0x28..0x35) ---
        elif op >= 0x28 and op <= 0x35:
            _ = jit_read_u32_leb(code, pc)  # align
            var off = jit_read_u32_leb(code, pc)
            _emit_pop_x(e, _R0)  # base
            var width: UInt32 = 4
            if op == 0x29 or op == 0x2B:
                width = 8
            elif op == 0x2C or op == 0x2D or op == 0x30 or op == 0x31:
                width = 1
            elif op == 0x2E or op == 0x2F or op == 0x32 or op == 0x33:
                width = 2
            _emit_mem_addr_checked(e, off, width, trap_exit_word)
            if op == 0x28 or op == 0x2A:  # i32.load / f32.load
                e.ldr_w(_R0, _R0)
            elif op == 0x29 or op == 0x2B:  # i64.load / f64.load
                e.ldr_x(_R0, _R0, 0)
            elif op == 0x2C:  # i32.load8_s
                e.ldrsb_w(_R0, _R0)
            elif op == 0x2D:  # i32.load8_u
                e.ldrb_w(_R0, _R0)
            elif op == 0x2E:  # i32.load16_s
                e.ldrsh_w(_R0, _R0)
            elif op == 0x2F:  # i32.load16_u
                e.ldrh_w(_R0, _R0)
            elif op == 0x30:  # i64.load8_s
                e.ldrsb_x(_R0, _R0)
            elif op == 0x31:  # i64.load8_u
                e.ldrb_w(_R0, _R0)
            elif op == 0x32:  # i64.load16_s
                e.ldrsh_x(_R0, _R0)
            elif op == 0x33:  # i64.load16_u
                e.ldrh_w(_R0, _R0)
            elif op == 0x34:  # i64.load32_s
                e.ldrsw_x(_R0, _R0)
            elif op == 0x35:  # i64.load32_u
                e.ldr_w(_R0, _R0)
            _emit_push_x(e, _R0)
        # --- Linear Memory Stores (0x36..0x3E) ---
        elif op >= 0x36 and op <= 0x3E:
            _ = jit_read_u32_leb(code, pc)  # align
            var off = jit_read_u32_leb(code, pc)
            _emit_pop_x(e, _R9)  # value
            _emit_pop_x(e, _R0)  # base
            depth -= 2
            var width: UInt32 = 4
            if op == 0x37 or op == 0x39:
                width = 8
            elif op == 0x3A or op == 0x3C:
                width = 1
            elif op == 0x3B or op == 0x3D:
                width = 2
            _emit_mem_addr_checked(e, off, width, trap_exit_word)
            if op == 0x36 or op == 0x38 or op == 0x3E:  # i32/f32/i64.store32
                e.str_w(_R9, _R0)
            elif op == 0x37 or op == 0x39:  # i64/f64.store
                e.str_x(_R9, _R0, 0)
            elif op == 0x3A or op == 0x3C:  # store8
                e.strb_w(_R9, _R0)
            elif op == 0x3B or op == 0x3D:  # store16
                e.strh_w(_R9, _R0)
        elif op == 0x3F:  # memory.size
            pc += 1  # mem idx 0
            # pages = mem_size >> 16
            e.mov_imm32(_R1, 16)
            e.lsrv_x(_R0, _R26, _R1)
            _emit_push_x(e, _R0)
            depth += 1
        elif op == 0x40:  # memory.grow
            lcache.invalidate()
            pc += 1  # mem idx 0
            _emit_pop_x(e, _R1)  # delta pages
            e.mov_w(_R1, _R1)
            e.mov_x(_R0, _R28)
            e.ldr_x(_R16, _R28, JCTX_MEM_GROW_FN)
            e.blr(_R16)
            # Refresh mem_base & mem_size after possible Vec reallocation!
            e.ldr_x(_R27, _R28, JCTX_MEM_BASE)
            e.ldr_x(_R26, _R28, JCTX_MEM_SIZE)
            e.mov_w(_R0, _R0)
            _emit_push_x(e, _R0)
        # --- Constants (0x41..0x44) ---
        elif op == 0x41:  # i32.const (+ fused i32.const; local.set!)
            var v = UInt32(jit_read_i32_leb(code, pc))
            if pc < clen and code[pc] == 0x21:
                var p2 = pc + 1
                var dst = Int(jit_read_u32_leb(code, p2))
                if dst >= 0 and dst < n_locals and all_local_types[dst] == WASM_VT_I32:
                    if pin_regs[dst] >= 0:
                        e.mov_imm32(UInt32(pin_regs[dst]), v)
                    else:
                        e.mov_imm32(_R0, v)
                        lcache.write_scalar(e, dst, _R0, pin_regs, local_offsets)
                    pc = p2
                    continue
            e.mov_imm32(_R0, v)
            _emit_push_x(e, _R0)
            depth += 1
        elif op == 0x42:  # i64.const
            var v = UInt64(jit_read_i64_leb(code, pc))
            e.mov_imm64(_R0, v)
            _emit_push_x(e, _R0)
            depth += 1
        elif op == 0x43:  # f32.const
            var bits = jit_read_u32_le(code, pc)
            e.mov_imm32(_R0, bits)
            _emit_push_x(e, _R0)
            depth += 1
        elif op == 0x44:  # f64.const
            var bits = jit_read_u64_le(code, pc)
            e.mov_imm64(_R0, bits)
            _emit_push_x(e, _R0)
            depth += 1
        # --- i32 Comparisons (0x45..0x4F) ---
        elif op == 0x45:  # i32.eqz
            _emit_pop_x(e, _R0)
            e.cmp_w_imm(_R0, 0)
            e.cset_w(_R0, COND_EQ)
            _emit_push_x(e, _R0)
        elif op >= 0x46 and op <= 0x4F:
            _emit_pop_x(e, _R1)
            _emit_pop_x(e, _R0)
            depth -= 1
            e.cmp_w(_R0, _R1)
            var cond = COND_EQ
            if op == 0x47:
                cond = COND_NE
            elif op == 0x48:
                cond = COND_LT
            elif op == 0x49:
                cond = COND_CC
            elif op == 0x4A:
                cond = COND_GT
            elif op == 0x4B:
                cond = COND_HI
            elif op == 0x4C:
                cond = COND_LE
            elif op == 0x4D:
                cond = COND_LS
            elif op == 0x4E:
                cond = COND_GE
            elif op == 0x4F:
                cond = COND_CS
            e.cset_w(_R0, cond)
            _emit_push_x(e, _R0)
        # --- i64 Comparisons (0x50..0x5A) ---
        elif op == 0x50:  # i64.eqz
            _emit_pop_x(e, _R0)
            e.cmp_x_imm(_R0, 0)
            e.cset_w(_R0, COND_EQ)
            _emit_push_x(e, _R0)
        elif op >= 0x51 and op <= 0x5A:
            _emit_pop_x(e, _R1)
            _emit_pop_x(e, _R0)
            depth -= 1
            e.cmp_x(_R0, _R1)
            var cond = COND_EQ
            if op == 0x52:
                cond = COND_NE
            elif op == 0x53:
                cond = COND_LT
            elif op == 0x54:
                cond = COND_CC
            elif op == 0x55:
                cond = COND_GT
            elif op == 0x56:
                cond = COND_HI
            elif op == 0x57:
                cond = COND_LE
            elif op == 0x58:
                cond = COND_LS
            elif op == 0x59:
                cond = COND_GE
            elif op == 0x5A:
                cond = COND_CS
            e.cset_w(_R0, cond)
            _emit_push_x(e, _R0)
        # --- f32 / f64 Comparisons (0x5B..0x66) ---
        elif op >= 0x5B and op <= 0x66:
            var is_f64 = op >= 0x61
            var sub = Int(op - 0x61) if is_f64 else Int(op - 0x5B)
            _emit_pop_x(e, _R1)
            _emit_pop_x(e, _R0)
            depth -= 1
            if is_f64:
                e.fmov_d_from_x(0, _R0)
                e.fmov_d_from_x(1, _R1)
            else:
                e.fmov_s_from_w(0, _R0)
                e.fmov_s_from_w(1, _R1)
            e.fcmp(is_f64, 0, 1)
            # IEEE-754 ARM64 NZCV mapping after FCMP:
            # eq: EQ | ne: NE (true on NaN!) | lt: MI | gt: GT | le: LS | ge: GE
            var cond = COND_EQ
            if sub == 1:
                cond = COND_NE
            elif sub == 2:
                cond = COND_MI
            elif sub == 3:
                cond = COND_GT
            elif sub == 4:
                cond = COND_LS
            elif sub == 5:
                cond = COND_GE
            e.cset_w(_R0, cond)
            _emit_push_x(e, _R0)
        # --- i32 Unary & Binary ALU (0x67..0x78) ---
        elif op == 0x67:  # i32.clz
            _emit_pop_x(e, _R0)
            e.clz_w(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op == 0x68:  # i32.ctz
            _emit_pop_x(e, _R0)
            e.rbit_w(_R0, _R0)
            e.clz_w(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op == 0x69:  # i32.popcnt
            _emit_pop_x(e, _R0)
            e.mov_w(_R0, _R0)  # zero upper 32 bits before 8B NEON popcnt!
            e.popcnt_x(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op >= 0x6A and op <= 0x78:
            _emit_pop_x(e, _R1)
            _emit_pop_x(e, _R0)
            depth -= 1
            if op == 0x6A:
                e.add_w(_R0, _R0, _R1)
            elif op == 0x6B:
                e.sub_w(_R0, _R0, _R1)
            elif op == 0x6C:
                e.mul_w(_R0, _R0, _R1)
            elif op == 0x6D:  # i32.div_s (checked!)
                var p_nz = e.cbnz_w(_R1, 0)
                _emit_trap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_word)
                e.patch_cond_or_cbz(p_nz, e.pc())
                # Check INT32_MIN / -1
                e.mov_imm32(_R2, UInt32(0x80000000))
                e.cmp_w(_R0, _R2)
                var p_no_ovf1 = e.b_cond(COND_NE, 0)
                e.mov_imm32(_R3, UInt32(0xFFFFFFFF))
                e.cmp_w(_R1, _R3)
                var p_no_ovf2 = e.b_cond(COND_NE, 0)
                _emit_trap(e, WASM_TRAP_INT_OVERFLOW, trap_exit_word)
                e.patch_cond_or_cbz(p_no_ovf1, e.pc())
                e.patch_cond_or_cbz(p_no_ovf2, e.pc())
                e.sdiv_w(_R0, _R0, _R1)
            elif op == 0x6E:  # i32.div_u
                var p_nz = e.cbnz_w(_R1, 0)
                _emit_trap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_word)
                e.patch_cond_or_cbz(p_nz, e.pc())
                e.udiv_w(_R0, _R0, _R1)
            elif op == 0x6F:  # i32.rem_s (INT32_MIN % -1 == 0!)
                var p_nz = e.cbnz_w(_R1, 0)
                _emit_trap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_word)
                e.patch_cond_or_cbz(p_nz, e.pc())
                e.sdiv_w(_R2, _R0, _R1)
                e.msub_w(_R0, _R2, _R1, _R0)
            elif op == 0x70:  # i32.rem_u
                var p_nz = e.cbnz_w(_R1, 0)
                _emit_trap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_word)
                e.patch_cond_or_cbz(p_nz, e.pc())
                e.udiv_w(_R2, _R0, _R1)
                e.msub_w(_R0, _R2, _R1, _R0)
            elif op == 0x71:
                e.and_w(_R0, _R0, _R1)
            elif op == 0x72:
                e.orr_w(_R0, _R0, _R1)
            elif op == 0x73:
                e.eor_w(_R0, _R0, _R1)
            elif op == 0x74:
                e.lslv_w(_R0, _R0, _R1)
            elif op == 0x75:
                e.asrv_w(_R0, _R0, _R1)
            elif op == 0x76:
                e.lsrv_w(_R0, _R0, _R1)
            elif op == 0x77:  # i32.rotl = ror(x, -shift)
                e.sub_w(_R1, _XZR, _R1)
                e.rorv_w(_R0, _R0, _R1)
            elif op == 0x78:  # i32.rotr
                e.rorv_w(_R0, _R0, _R1)
            _emit_push_x(e, _R0)
        # --- i64 Unary & Binary ALU (0x79..0x8A) ---
        elif op == 0x79:  # i64.clz
            _emit_pop_x(e, _R0)
            e.clz_x(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op == 0x7A:  # i64.ctz
            _emit_pop_x(e, _R0)
            e.rbit_x(_R0, _R0)
            e.clz_x(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op == 0x7B:  # i64.popcnt
            _emit_pop_x(e, _R0)
            e.popcnt_x(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op >= 0x7C and op <= 0x8A:
            _emit_pop_x(e, _R1)
            _emit_pop_x(e, _R0)
            depth -= 1
            if op == 0x7C:
                e.add_x(_R0, _R0, _R1)
            elif op == 0x7D:
                e.sub_x(_R0, _R0, _R1)
            elif op == 0x7E:
                e.mul_x(_R0, _R0, _R1)
            elif op == 0x7F:  # i64.div_s (checked!)
                var p_nz = e.cbnz_x(_R1, 0)
                _emit_trap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_word)
                e.patch_cond_or_cbz(p_nz, e.pc())
                e.mov_imm64(_R2, UInt64(0x8000000000000000))
                e.cmp_x(_R0, _R2)
                var p_no_ovf1 = e.b_cond(COND_NE, 0)
                e.mov_imm64(_R3, UInt64(0xFFFFFFFFFFFFFFFF))
                e.cmp_x(_R1, _R3)
                var p_no_ovf2 = e.b_cond(COND_NE, 0)
                _emit_trap(e, WASM_TRAP_INT_OVERFLOW, trap_exit_word)
                e.patch_cond_or_cbz(p_no_ovf1, e.pc())
                e.patch_cond_or_cbz(p_no_ovf2, e.pc())
                e.sdiv_x(_R0, _R0, _R1)
            elif op == 0x80:  # i64.div_u
                var p_nz = e.cbnz_x(_R1, 0)
                _emit_trap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_word)
                e.patch_cond_or_cbz(p_nz, e.pc())
                e.udiv_x(_R0, _R0, _R1)
            elif op == 0x81:  # i64.rem_s
                var p_nz = e.cbnz_x(_R1, 0)
                _emit_trap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_word)
                e.patch_cond_or_cbz(p_nz, e.pc())
                e.sdiv_x(_R2, _R0, _R1)
                e.msub_x(_R0, _R2, _R1, _R0)
            elif op == 0x82:  # i64.rem_u
                var p_nz = e.cbnz_x(_R1, 0)
                _emit_trap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_word)
                e.patch_cond_or_cbz(p_nz, e.pc())
                e.udiv_x(_R2, _R0, _R1)
                e.msub_x(_R0, _R2, _R1, _R0)
            elif op == 0x83:
                e.and_x(_R0, _R0, _R1)
            elif op == 0x84:
                e.orr_x(_R0, _R0, _R1)
            elif op == 0x85:
                e.eor_x(_R0, _R0, _R1)
            elif op == 0x86:
                e.lslv_x(_R0, _R0, _R1)
            elif op == 0x87:
                e.asrv_x(_R0, _R0, _R1)
            elif op == 0x88:
                e.lsrv_x(_R0, _R0, _R1)
            elif op == 0x89:  # i64.rotl
                e.sub_x(_R1, _XZR, _R1)
                e.rorv_x(_R0, _R0, _R1)
            elif op == 0x8A:  # i64.rotr
                e.rorv_x(_R0, _R0, _R1)
            _emit_push_x(e, _R0)
        # --- f32 Unary & Binary Ops (0x8B..0x98) ---
        elif op >= 0x8B and op <= 0x91:
            _emit_pop_x(e, _R0)
            e.fmov_s_from_w(0, _R0)
            if op == 0x8B:
                e.fp_un(UInt32(0x1E20C000), False, 0, 0)  # fabs
            elif op == 0x8C:
                e.fp_un(UInt32(0x1E214000), False, 0, 0)  # fneg
            elif op == 0x8D:
                e.fp_un(UInt32(0x1E24C000), False, 0, 0)  # ceil (frintp)
            elif op == 0x8E:
                e.fp_un(UInt32(0x1E254000), False, 0, 0)  # floor (frintm)
            elif op == 0x8F:
                e.fp_un(UInt32(0x1E25C000), False, 0, 0)  # trunc (frintz)
            elif op == 0x90:
                e.fp_un(UInt32(0x1E244000), False, 0, 0)  # nearest (frintn)
            elif op == 0x91:
                e.fp_un(UInt32(0x1E21C000), False, 0, 0)  # sqrt
            e.fmov_w_from_s(_R0, 0)
            _emit_push_x(e, _R0)
        elif op >= 0x92 and op <= 0x98:
            _emit_pop_x(e, _R1)
            _emit_pop_x(e, _R0)
            depth -= 1
            if op == 0x98:  # f32.copysign (bitwise!)
                e.mov_imm32(_R2, UInt32(0x7FFFFFFF))
                e.and_w(_R0, _R0, _R2)
                e.mov_imm32(_R3, UInt32(0x80000000))
                e.and_w(_R1, _R1, _R3)
                e.orr_w(_R0, _R0, _R1)
            else:
                e.fmov_s_from_w(0, _R0)
                e.fmov_s_from_w(1, _R1)
                if op == 0x92:
                    e.fp_bin(UInt32(0x1E202800), False, 0, 0, 1)  # fadd
                elif op == 0x93:
                    e.fp_bin(UInt32(0x1E203800), False, 0, 0, 1)  # fsub
                elif op == 0x94:
                    e.fp_bin(UInt32(0x1E200800), False, 0, 0, 1)  # fmul
                elif op == 0x95:
                    e.fp_bin(UInt32(0x1E201800), False, 0, 0, 1)  # fdiv
                elif op == 0x96:
                    e.fp_bin(UInt32(0x1E205800), False, 0, 0, 1)  # fmin
                elif op == 0x97:
                    e.fp_bin(UInt32(0x1E204800), False, 0, 0, 1)  # fmax
                e.fmov_w_from_s(_R0, 0)
            _emit_push_x(e, _R0)
        # --- f64 Unary & Binary Ops (0x99..0xA6) ---
        elif op >= 0x99 and op <= 0x9F:
            _emit_pop_x(e, _R0)
            e.fmov_d_from_x(0, _R0)
            if op == 0x99:
                e.fp_un(UInt32(0x1E20C000), True, 0, 0)
            elif op == 0x9A:
                e.fp_un(UInt32(0x1E214000), True, 0, 0)
            elif op == 0x9B:
                e.fp_un(UInt32(0x1E24C000), True, 0, 0)
            elif op == 0x9C:
                e.fp_un(UInt32(0x1E254000), True, 0, 0)
            elif op == 0x9D:
                e.fp_un(UInt32(0x1E25C000), True, 0, 0)
            elif op == 0x9E:
                e.fp_un(UInt32(0x1E244000), True, 0, 0)
            elif op == 0x9F:
                e.fp_un(UInt32(0x1E21C000), True, 0, 0)
            e.fmov_x_from_d(_R0, 0)
            _emit_push_x(e, _R0)
        elif op >= 0xA0 and op <= 0xA6:
            _emit_pop_x(e, _R1)
            _emit_pop_x(e, _R0)
            depth -= 1
            if op == 0xA6:  # f64.copysign
                e.mov_imm64(_R2, UInt64(0x7FFFFFFFFFFFFFFF))
                e.and_x(_R0, _R0, _R2)
                e.mov_imm64(_R3, UInt64(0x8000000000000000))
                e.and_x(_R1, _R1, _R3)
                e.orr_x(_R0, _R0, _R1)
            else:
                e.fmov_d_from_x(0, _R0)
                e.fmov_d_from_x(1, _R1)
                if op == 0xA0:
                    e.fp_bin(UInt32(0x1E202800), True, 0, 0, 1)
                elif op == 0xA1:
                    e.fp_bin(UInt32(0x1E203800), True, 0, 0, 1)
                elif op == 0xA2:
                    e.fp_bin(UInt32(0x1E200800), True, 0, 0, 1)
                elif op == 0xA3:
                    e.fp_bin(UInt32(0x1E201800), True, 0, 0, 1)
                elif op == 0xA4:
                    e.fp_bin(UInt32(0x1E205800), True, 0, 0, 1)
                elif op == 0xA5:
                    e.fp_bin(UInt32(0x1E204800), True, 0, 0, 1)
                e.fmov_x_from_d(_R0, 0)
            _emit_push_x(e, _R0)
        # --- Conversions & Sign-Extension (0xA7..0xC4) ---
        elif op == 0xA7:  # i32.wrap_i64
            _emit_pop_x(e, _R0)
            e.mov_w(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op >= 0xA8 and op <= 0xAB:  # i32.trunc_{f32,f64}_{s,u}
            _emit_pop_x(e, _R0)
            var is_f64 = op == 0xAA or op == 0xAB
            var is_signed = op == 0xA8 or op == 0xAA
            if is_f64:
                e.fmov_d_from_x(0, _R0)
            else:
                e.fmov_s_from_w(0, _R0)
            _emit_fp_trunc_checked(e, False, is_signed, is_f64, trap_exit_word)
            _emit_push_x(e, _R0)
        elif op == 0xAC:  # i64.extend_i32_s
            _emit_pop_x(e, _R0)
            e.sxtw_x(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op == 0xAD:  # i64.extend_i32_u
            _emit_pop_x(e, _R0)
            e.mov_w(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op >= 0xAE and op <= 0xB1:  # i64.trunc_{f32,f64}_{s,u}
            _emit_pop_x(e, _R0)
            var is_f64 = op == 0xB0 or op == 0xB1
            var is_signed = op == 0xAE or op == 0xB0
            if is_f64:
                e.fmov_d_from_x(0, _R0)
            else:
                e.fmov_s_from_w(0, _R0)
            _emit_fp_trunc_checked(e, True, is_signed, is_f64, trap_exit_word)
            _emit_push_x(e, _R0)
        elif op >= 0xB2 and op <= 0xB5:  # f32.convert_i{32,64}_{s,u}
            _emit_pop_x(e, _R0)
            var src_i64 = op == 0xB4 or op == 0xB5
            if op == 0xB2 or op == 0xB4:
                e.scvtf(False, src_i64, 0, _R0)
            else:
                e.ucvtf(False, src_i64, 0, _R0)
            e.fmov_w_from_s(_R0, 0)
            _emit_push_x(e, _R0)
        elif op == 0xB6:  # f32.demote_f64
            _emit_pop_x(e, _R0)
            e.fmov_d_from_x(0, _R0)
            e.fcvt_s_from_d(0, 0)
            e.fmov_w_from_s(_R0, 0)
            _emit_push_x(e, _R0)
        elif op >= 0xB7 and op <= 0xBA:  # f64.convert_i{32,64}_{s,u}
            _emit_pop_x(e, _R0)
            var src_i64 = op == 0xB9 or op == 0xBA
            if op == 0xB7 or op == 0xB9:
                e.scvtf(True, src_i64, 0, _R0)
            else:
                e.ucvtf(True, src_i64, 0, _R0)
            e.fmov_x_from_d(_R0, 0)
            _emit_push_x(e, _R0)
        elif op == 0xBB:  # f64.promote_f32
            _emit_pop_x(e, _R0)
            e.fmov_s_from_w(0, _R0)
            e.fcvt_d_from_s(0, 0)
            e.fmov_x_from_d(_R0, 0)
            _emit_push_x(e, _R0)
        elif op >= 0xBC and op <= 0xBF:  # reinterpret (no-op on 64-bit vstack!)
            pass
        elif op == 0xC0:  # i32.extend8_s
            _emit_pop_x(e, _R0)
            e.sxtb_w(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op == 0xC1:  # i32.extend16_s
            _emit_pop_x(e, _R0)
            e.sxth_w(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op == 0xC2:  # i64.extend8_s
            _emit_pop_x(e, _R0)
            e.sxtb_x(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op == 0xC3:  # i64.extend16_s
            _emit_pop_x(e, _R0)
            e.sxth_x(_R0, _R0)
            _emit_push_x(e, _R0)
        elif op == 0xC4:  # i64.extend32_s
            _emit_pop_x(e, _R0)
            e.sxtw_x(_R0, _R0)
            _emit_push_x(e, _R0)
        # --- Wasm 2.0 0xFC Prefix: Saturating Trunc (`0..7`) & Bulk Memory (`10..11`) ---
        elif op == 0xFC:
            var sub = Int(jit_read_u32_leb(code, pc))
            if sub >= 0 and sub <= 7:
                # ARM64 FCVTZS / FCVTZU natively implement Wasm 2.0 saturating truncation + NaN->0!
                _emit_pop_x(e, _R0)
                var dst_i64 = sub >= 4
                var src_f64 = (sub & 2) != 0
                var is_signed = (sub & 1) == 0
                if src_f64:
                    e.fmov_d_from_x(0, _R0)
                else:
                    e.fmov_s_from_w(0, _R0)
                if is_signed:
                    e.fcvtzs(dst_i64, src_f64, _R0, 0)
                else:
                    e.fcvtzu(dst_i64, src_f64, _R0, 0)
                if not dst_i64:
                    e.mov_w(_R0, _R0)
                _emit_push_x(e, _R0)
            elif sub == 10 or sub == 11:  # memory.copy / memory.fill
                lcache.invalidate()
                if sub == 10:
                    pc += 2  # dst_mem=0, src_mem=0
                else:
                    pc += 1  # mem=0
                _emit_pop_x(e, _R4)  # n
                _emit_pop_x(e, _R3)  # src or val
                _emit_pop_x(e, _R2)  # dst
                depth -= 3
                e.str_x(_R25, _R28, JCTX_FUEL)
                e.mov_w(_R4, _R4)
                e.mov_w(_R3, _R3)
                e.mov_w(_R2, _R2)
                e.mov_imm32(_R1, UInt32(JIT_BULK_OP_COPY if sub == 10 else JIT_BULK_OP_FILL))
                e.mov_x(_R0, _R28)
                e.ldr_x(_R16, _R28, JCTX_MEM_BULK_FN)
                e.blr(_R16)
                e.ldr_x(_R25, _R28, JCTX_FUEL)
                var p_bulk_ok = e.cbz_x(_R0, 0)
                _ = e.b(trap_exit_word - e.pc())
                e.patch_cond_or_cbz(p_bulk_ok, e.pc())
            else:
                ok = False
                break
        # --- Wasm 2.0 0xFD Prefix: Native ARM64 NEON SIMD `v128` Core Subset ---
        elif op == 0xFD:
            var sub = Int(jit_read_u32_leb(code, pc))
            if sub == 0:  # v128.load
                _ = jit_read_u32_leb(code, pc)  # align
                var off = jit_read_u32_leb(code, pc)
                _emit_pop_x(e, _R0)  # base
                depth -= 1
                _emit_mem_addr_checked(e, off, 16, trap_exit_word)
                e.ldr_q_uoff(0, _R0, 0)
                _emit_push_q(e, 0)
                depth += 2
                v128_depths.append(depth)
            elif sub == 11:  # v128.store
                _ = jit_read_u32_leb(code, pc)  # align
                var off = jit_read_u32_leb(code, pc)
                _emit_pop_q(e, 0)    # value
                _emit_pop_x(e, _R0)  # base
                depth -= 3
                _arm64_trim_v128_depths(v128_depths, depth)
                _emit_mem_addr_checked(e, off, 16, trap_exit_word)
                e.str_q_uoff(0, _R0, 0)
            elif sub == 12:  # v128.const
                if pc + 16 > clen:
                    ok = False
                    break
                var lo = jit_read_u64_le(code, pc)
                var hi = jit_read_u64_le(code, pc)
                e.mov_imm64(_R0, lo)
                e.mov_imm64(_R1, hi)
                e.ins_v_d(0, 0, _R0)
                e.ins_v_d(0, 1, _R1)
                _emit_push_q(e, 0)
                depth += 2
                v128_depths.append(depth)
            elif sub == 17 or sub == 19:  # i32x4.splat / f32x4.splat
                _emit_pop_x(e, _R0)
                depth -= 1
                e.dup_v4s(0, _R0)
                _emit_push_q(e, 0)
                depth += 2
                v128_depths.append(depth)
            elif sub == 27 or sub == 31:  # i32x4.extract_lane / f32x4.extract_lane
                if pc >= clen:
                    ok = False
                    break
                var lane = UInt32(code[pc])
                pc += 1
                if lane >= 4:
                    ok = False
                    break
                _emit_pop_q(e, 0)
                depth -= 2
                _arm64_trim_v128_depths(v128_depths, depth)
                e.umov_w_vs(_R0, 0, lane)
                _emit_push_x(e, _R0)
                depth += 1
            elif sub == 28 or sub == 32:  # i32x4.replace_lane / f32x4.replace_lane
                if pc >= clen:
                    ok = False
                    break
                var lane = UInt32(code[pc])
                pc += 1
                if lane >= 4:
                    ok = False
                    break
                _emit_pop_x(e, _R0)  # scalar lane value
                _emit_pop_q(e, 0)    # v128
                depth -= 3
                _arm64_trim_v128_depths(v128_depths, depth)
                e.ins_v_s(0, lane, _R0)
                _emit_push_q(e, 0)
                depth += 2
                v128_depths.append(depth)
            elif sub == 77 or sub == 224 or sub == 225 or sub == 227:
                # Unary v128: v128.not / f32x4.abs / f32x4.neg / f32x4.sqrt
                _emit_pop_q(e, 0)
                if sub == 77:
                    e.not_v16b(0, 0)
                elif sub == 224:
                    e.fabs_v4s(0, 0)
                elif sub == 225:
                    e.fneg_v4s(0, 0)
                else:
                    e.fsqrt_v4s(0, 0)
                _emit_push_q(e, 0)
            elif (
                sub == 78
                or sub == 80
                or sub == 81
                or sub == 174
                or sub == 177
                or sub == 181
                or (sub >= 228 and sub <= 233)
            ):
                # Binary v128 ops
                _emit_pop_q(e, 1)  # b
                _emit_pop_q(e, 0)  # a
                depth -= 4
                _arm64_trim_v128_depths(v128_depths, depth)
                if sub == 78:
                    e.and_v16b(0, 0, 1)
                elif sub == 80:
                    e.orr_v16b(0, 0, 1)
                elif sub == 81:
                    e.eor_v16b(0, 0, 1)
                elif sub == 174:
                    e.add_v4s(0, 0, 1)
                elif sub == 177:
                    e.sub_v4s(0, 0, 1)
                elif sub == 181:
                    e.mul_v4s(0, 0, 1)
                elif sub == 228:
                    e.fadd_v4s(0, 0, 1)
                elif sub == 229:
                    e.fsub_v4s(0, 0, 1)
                elif sub == 230:
                    e.fmul_v4s(0, 0, 1)
                elif sub == 231:
                    e.fdiv_v4s(0, 0, 1)
                elif sub == 232:
                    e.fmin_v4s(0, 0, 1)
                else:
                    e.fmax_v4s(0, 0, 1)
                _emit_push_q(e, 0)
                depth += 2
                v128_depths.append(depth)
            elif sub == 82:  # v128.bitselect(v1, v2, c)
                _emit_pop_q(e, 2)  # c (mask)
                _emit_pop_q(e, 1)  # v2
                _emit_pop_q(e, 0)  # v1
                depth -= 6
                _arm64_trim_v128_depths(v128_depths, depth)
                e.bsl_v16b(2, 0, 1)  # v2 = (v0 & v2) | (v1 & ~v2)
                _emit_push_q(e, 2)
                depth += 2
                v128_depths.append(depth)
            else:
                ok = False
                break
        else:
            ok = False
            break
        if depth > max_depth:
            max_depth = depth

    if max_depth >= JIT_VSTACK_SLOTS - 4:
        ok = False
    if ok:
        var need_bytes = (max_depth + 4) * 8
        if need_bytes < 0 or need_bytes > 0xFFFF:
            ok = False
        else:
            e.words[vstk_need_patch] = UInt32(0xD2800000) | ((UInt32(need_bytes) & 0xFFFF) << 5) | _R9

    if not ok or e.overflow or len(ctrl) != 0:
        while len(e.words) > saved_pc:
            _ = e.words.pop()
        e.overflow = prev_overflow
        return False
    e.overflow = prev_overflow
    return True


def jit_compile_arm64(mod: WasmJitModuleInput) -> WasmJitCompiledModule:
    """Compiles a validated `WasmJitModuleInput` into a native AArch64 `WasmJitCompiledModule`."""
    var out = WasmJitCompiledModule("aarch64")
    var n_imports = len(mod.import_type_indices)
    var n_defs = len(mod.functions)
    var n_total = n_imports + n_defs

    out.canonical_func_types = List[Int64](capacity=n_total)
    for fi in range(n_total):
        out.canonical_func_types.append(Int64(mod.canonical_type_id(mod.func_type_idx(fi))))

    var e = Arm64Emitter(capacity=max(256, n_defs * 96))

    # 1. Trampoline Entry: `def(ctx_addr: x0, target_fn_addr: x1) -> UInt32`
    out.trampoline_offset = e.pc() * 4
    # Save callee-saved x29, x30, x19..x28 (12 regs = 96 bytes, 16-byte aligned)
    e.stp_pre_sp(_FP, _LR, -96)
    e.mov_sp_to_x(_FP)
    e.stp_off_sp(_R19, _R20, 16)
    e.stp_off_sp(_R21, _R22, 32)
    e.stp_off_sp(_R23, _R24, 48)
    e.stp_off_sp(_R25, _R26, 64)
    e.stp_off_sp(_R27, _R28, 80)

    e.mov_x(_R28, _R0)  # ctx
    e.mov_sp_to_x(_R9)
    e.str_x(_R9, _R28, JCTX_ENTRY_SP)
    e.ldr_x(_R27, _R28, JCTX_MEM_BASE)
    e.ldr_x(_R26, _R28, JCTX_MEM_SIZE)
    e.ldr_x(_R20, _R28, JCTX_GLOBALS_PTR)
    e.ldr_x(_R25, _R28, JCTX_FUEL)
    e.ldr_x(_R24, _R28, JCTX_VSTACK_PTR)
    e.ldr_x(_R21, _R28, JCTX_CALL_DEPTH)
    e.ldr_x(_R22, _R28, JCTX_ARGS_PTR)
    e.mov_imm32(_R9, UInt32(JIT_VSTACK_SLOTS * 8))
    e.add_x(_R22, _R22, _R9)

    # Invoke target compiled Wasm function
    e.blr(_R1)

    # Normal return epilogue
    e.str_x(_R25, _R28, JCTX_FUEL)
    e.str_x(_R24, _R28, JCTX_VSTACK_PTR)
    e.str_x(_XZR, _R28, JCTX_TRAP_CODE)
    e.movz_x(_R0, 0, 0)
    var p_tramp_restore = e.b(0)

    # 2. Shared `trap_exit` stub (`w0` = trap_code): instant zero-overhead SP unwind!
    var trap_exit_word = e.pc()
    e.str_x(_R0, _R28, JCTX_TRAP_CODE)
    e.str_x(_R25, _R28, JCTX_FUEL)
    e.ldr_x(_R9, _R28, JCTX_ENTRY_SP)
    e.mov_x_to_sp(_R9)

    # Shared callee-saved restore & return to Mojo
    e.patch_b_or_bl(p_tramp_restore, e.pc())
    e.ldp_off_sp(_R19, _R20, 16)
    e.ldp_off_sp(_R21, _R22, 32)
    e.ldp_off_sp(_R23, _R24, 48)
    e.ldp_off_sp(_R25, _R26, 64)
    e.ldp_off_sp(_R27, _R28, 80)
    e.ldp_post_sp(_FP, _LR, 96)
    e.ret()

    # 3. Compile every defined Wasm function (per-function fallback on unsupported opcodes)
    out.func_entry_offsets = List[Int](length=n_defs, fill=-1)
    var call_patches = List[Tuple[Int, Int]]()
    for fi in range(n_defs):
        var fn_word = e.pc()
        var pre_patches = len(call_patches)
        if _compile_arm64_func(e, mod, fi, trap_exit_word, call_patches):
            out.func_entry_offsets[fi] = fn_word * 4
            out.compiled_func_count += 1
        else:
            out.func_entry_offsets[fi] = -1
            out.fallback_func_count += 1
            while len(call_patches) > pre_patches:
                _ = call_patches.pop()

    # 4. Patch intra-module direct `BL` call targets (if a callee fell back, mark caller fallback too)
    var all_patches_ok = True
    for pi in range(len(call_patches)):
        var patch_word = call_patches[pi][0]
        var callee_local = call_patches[pi][1]
        if callee_local < 0 or callee_local >= n_defs or out.func_entry_offsets[callee_local] < 0:
            all_patches_ok = False
            break
        e.patch_b_or_bl(patch_word, out.func_entry_offsets[callee_local] // 4)

    if not all_patches_ok or e.overflow:
        # Invalidate any function that had an unresolved direct callee or branch range overflow so ModSandboxVm cleanly falls back
        for fi in range(n_defs):
            out.func_entry_offsets[fi] = -1
        out.compiled_func_count = 0
        out.fallback_func_count = n_defs
        out.valid = False
        return out^

    out.code_bytes = e.to_bytes()
    out.valid = out.compiled_func_count > 0
    return out^
