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
    WASM_VT_F32,
    WASM_VT_F64,
    WASM_VT_I64,
    WASM_VT_I32,
    WASM_VT_V128,
    WasmJitModuleInput,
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
from flint.wasm_jit.arm64_neon import NeonPlan
from flint.wasm_jit.arm64_schedule import FloatSchedule
from flint.wasm_jit.arm64_ranges import fold_loop_addresses, required_zeroes
from flint.wasm_jit.metering import WasmFuelPlan, skip_immediate
from flint.wasm_jit.exec_mem import JitStackBudget, WasmJitCompiledModule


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

    def movi_v16b_zero(mut self, vd: UInt32):
        # MOVI Vd.16B, #0
        self.emit(UInt32(0x4F00E400) | vd)

    def dup_v4s_elem(mut self, vd: UInt32, vn: UInt32, lane: UInt32):
        # DUP Vd.4S, Vn.S[lane]
        var imm5 = ((lane & 3) << 3) | UInt32(4)
        self.emit(UInt32(0x4E000400) | (imm5 << 16) | (vn << 5) | vd)

    def dup_s_elem(mut self, sd: UInt32, vn: UInt32, lane: UInt32):
        # DUP Sd, Vn.S[lane] (scalar extract, zeroes upper 96 bits)
        var imm5 = ((lane & 3) << 3) | UInt32(4)
        self.emit(UInt32(0x5E000400) | (imm5 << 16) | (vn << 5) | sd)

    def ins_vs_elem0(mut self, vd: UInt32, lane: UInt32, vn: UInt32):
        # INS Vd.S[lane], Vn.S[0]
        var imm5 = ((lane & 3) << 3) | UInt32(4)
        self.emit(UInt32(0x6E000400) | (imm5 << 16) | (vn << 5) | vd)

    def fcmp_zero(mut self, is_f64: Bool, rn: UInt32):
        # FCMP Dn/Sn, #0.0
        var base = UInt32(0x1E602008) if is_f64 else UInt32(0x1E202008)
        self.emit(base | (rn << 5))

    def add_w_lsl2(mut self, rd: UInt32, rn: UInt32, rm: UInt32):
        # ADD Wd, Wn, Wm, LSL #2
        self.emit(UInt32(0x0B000800) | (rm << 16) | (rn << 5) | rd)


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
    var end_patches: List[Int]    # Forward B and B.cond targeting the block end
    var unreachable: Bool
    var bt_pc: Int                # Byte offset of blocktype immediate (for v128 result tracking)
    var ctrl_id: Int              # Unique block id for out-of-line cold-exit `br` resolution

    def __init__(
        out self,
        kind: Int,
        param_arity: Int,
        result_arity: Int,
        stack_depth: Int,
        start_word: Int,
        bt_pc: Int = -1,
        ctrl_id: Int = 0,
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
        self.ctrl_id = ctrl_id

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
        self.ctrl_id = copy.ctrl_id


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


def _subtract_fuel(mut e: Arm64Emitter, cost: Int):
    if cost < 4096:
        e.subs_x_imm(_R25, _R25, UInt32(cost))
    else:
        e.mov_imm64(_R2, UInt64(cost))
        e.emit(UInt32(0xEB000000) | (_R2 << 16) | (_R25 << 5) | _R25)  # SUBS X25,X25,X2


def _debit(mut e: Arm64Emitter, cost: Int, exhausted: Int):
    if cost > 0:
        _subtract_fuel(e, cost)
        if e.pc() - exhausted <= 262144:
            _ = e.b_cond(COND_LT, exhausted - e.pc())
        else:
            _ = e.b_cond(COND_GE, 2)
            _ = e.b(exhausted - e.pc())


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
    elif arity == 2 and drop_bytes < 4096:
        # 16-byte v128 or 2-scalar unwind without clobbering x14/x15
        _emit_pop_x(e, _R12)
        _emit_pop_x(e, _R13)
        e.sub_x_imm(_R24, _R24, UInt32(drop_bytes))
        _emit_push_x(e, _R13)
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

# ARM64 register allocation. The stack cache is a typed suffix of the Wasm
# operand stack. Only its prefix lives at x24. Always materialize the suffix
# in original order before joining another path or entering a call.
#
#   x0..2, d0..2                   scratch
#   x3,x4,x9,x12,x13, d24..31      expression temporaries
#   x5..8,x10,x11,x14..17, d3..23  leaf locals and loop constants
#
# x18 and all of the VM's pinned registers are excluded. During a
# cached expression only x0..2/d0..2 can be used by the helper emitters.
def _gp_slot(slot: Int) -> UInt32:
    if slot < 2:
        return UInt32(slot + 3)
    if slot == 2:
        return _R9
    return UInt32(slot + 9)


comptime _SLOT_GP: UInt8 = 0
comptime _SLOT_FP: UInt8 = 1
comptime _SLOT_V128: UInt8 = 2


def _is_fp(kind: UInt8) -> Bool:
    return kind == WASM_VT_F32 or kind == WASM_VT_F64


def _is_vec_or_fp(kind: UInt8) -> Bool:
    return kind == WASM_VT_F32 or kind == WASM_VT_F64 or kind == WASM_VT_V128


def _is_pure_fd_for_reads(sub: Int) -> Bool:
    return (
        sub == 19
        or sub == 31
        or sub == 77
        or sub == 78
        or sub == 80
        or sub == 81
        or sub == 82
        or sub == 174
        or sub == 177
        or sub == 181
        or sub == 224
        or sub == 225
        or sub == 227
        or (sub >= 228 and sub <= 233)
    )


def _span_ends_at_pure_ctrl(code: List[UInt8], start_pc: Int) -> Bool:
    """Returns True if the fuel span starting at `start_pc` ends at a non-trapping,
    non-mutating control-flow terminal (`loop`, `if`, `br`, `br_if`, `return`)."""
    var p = start_pc
    var n = len(code)
    while p < n:
        var op = code[p]
        p += 1
        var is_term = (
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
        if op == 0xFC:
            var pos = p
            is_term = jit_read_u32_leb(code, pos) >= 8
        elif op == 0xFD:
            var pos = p
            var sub = jit_read_u32_leb(code, pos)
            is_term = sub == 0 or sub == 11
        skip_immediate(code, p, op)
        if is_term:
            return op == 0x03 or op == 0x04 or op == 0x0C or op == 0x0D or op == 0x0F
    return False


def _int_condition(index: Int) -> UInt32:
    var conditions: Array[UInt32, 10] = [
        COND_EQ, COND_NE, COND_LT, COND_CC, COND_GT,
        COND_HI, COND_LE, COND_LS, COND_GE, COND_CS,
    ]
    return conditions[index]


def _float_condition(index: Int) -> UInt32:
    # MI, GT, LS and GE exclude unordered comparisons.
    var conditions: Array[UInt32, 6] = [COND_EQ, COND_NE, COND_MI, COND_GT, COND_LS, COND_GE]
    return conditions[index]


@fieldwise_init
struct _ReadFailure(Movable):
    """Out-of-line reconstruction of the earliest failing load in a read group."""
    var branch: Int
    var base: UInt32
    var thresholds: List[Tuple[UInt32, Int]]


@fieldwise_init
struct _ColdIfExit(Copyable, ImplicitlyCopyable, Movable):
    """Out-of-line cold-exit `if (void) ... (return|br|unreachable) end` stub."""
    var branch_word: Int
    var body_start: Int
    var body_end: Int
    var entry_depth: Int
    var br_ctrl_id: Int     # -1 if return/unreachable, else target ctrl_id
    var br_is_loop: Bool
    var br_target_word: Int
    var br_stack_depth: Int
    var br_arity: Int


struct _Arm64Registers:
    var fuel: WasmFuelPlan
    var exhausted: Int
    var failures: List[_ReadFailure]
    var cold_exits: List[_ColdIfExit]
    var oob: Int
    var reads: Int
    var source: Array[UInt32, 8]
    var kinds: List[UInt8]
    var offsets: List[Int]
    var pinned: List[UInt32]
    var literals: List[UInt64]
    var count: Int
    var slot_kind: Array[UInt8, 8]
    var branch_cc: Int
    var schedule: FloatSchedule
    var spare_limit: Bool
    var loop_limit: UInt32
    var has_v128: Bool
    var fp_used: Int
    var lc_active: Bool
    var lc_count: Int
    var lc_offs: Array[UInt32, 4]

    def __init__(
        out self, params: List[UInt8], locals: List[UInt8], code: List[UInt8],
        costs: List[Tuple[Int, Int]], scheduled: Bool, has_v128: Bool = False,
    ):
        self.fuel = WasmFuelPlan(code, costs)
        self.exhausted = -1
        self.failures = List[_ReadFailure]()
        self.cold_exits = List[_ColdIfExit]()
        self.oob = -1
        self.reads = 0
        self.source = Array[UInt32, 8](fill=0)
        self.kinds = params.copy()
        for i in range(len(locals)):
            self.kinds.append(locals[i])
        self.offsets = List[Int](length=len(self.kinds), fill=0)
        for i in range(len(self.kinds)):
            self.offsets[i] = i * 8
        self.pinned = List[UInt32](length=len(self.kinds), fill=0)
        self.literals = List[UInt64]()
        self.count = 0
        self.slot_kind = Array[UInt8, 8](fill=_SLOT_GP)
        self.branch_cc = -1
        self.loop_limit = 0
        self.spare_limit = False
        self.has_v128 = has_v128
        self.fp_used = 0
        self.lc_active = False
        self.lc_count = 0
        self.lc_offs = Array[UInt32, 4](fill=0)
        if scheduled:
            if has_v128:
                self.schedule = FloatSchedule(List[UInt8](), self.kinds)
            else:
                self.schedule = FloatSchedule(code, self.kinds)
            self.plan(code)
        else:
            self.schedule = FloatSchedule(List[UInt8](), self.kinds)

    # A local-relative scalar/vector load can share the previous guard only within
    # a straight-line region in which x1 and the source local are unchanged.
    def scan_reads(
        self, code: List[UInt8], pc: Int, base: Int, first_end: UInt32,
    ) -> Tuple[Int, UInt32, Int]:
        # Accept straight-line runs of f32/f64/v128 loads from one unchanged
        # i32 local, interleaved with pure FP/NEON arithmetic and FP/v128 local access.
        # The guard consumes the combined charge only after proving all reads.
        var end = first_end
        var after_load = pc
        var cursor = pc
        var reads = 0
        while cursor < len(code):
            var op = code[cursor]
            cursor += 1
            if (op >= 0x8B and op <= 0x97) or (op >= 0x99 and op <= 0xA5):
                continue
            if op == 0x43:
                cursor += 4
                continue
            if op == 0x44:
                cursor += 8
                continue
            if op == 0xFD:
                var sub = Int(jit_read_u32_leb(code, cursor))
                if _is_pure_fd_for_reads(sub):
                    if sub == 31:
                        cursor += 1
                    continue
                break
            if op < 0x20 or op > 0x22:
                break
            var i = Int(jit_read_u32_leb(code, cursor))
            if i >= len(self.kinds):
                break
            if _is_vec_or_fp(self.kinds[i]):
                continue
            if i != base or op != 0x20 or cursor >= len(code):
                break
            var lop = code[cursor]
            if lop == 0x2A or lop == 0x2B:
                cursor += 1
                _ = jit_read_u32_leb(code, cursor)
                var off = jit_read_u32_leb(code, cursor)
                var elem_w = UInt32(4 if lop == 0x2A else 8)
                var max_off = UInt32(16380 if lop == 0x2A else 32760)
                if off > max_off or (off & (elem_w - 1)) != 0:
                    break
                end = max(end, off + elem_w)
                reads += 1
                after_load = cursor
            elif lop == 0xFD:
                var pos = cursor + 1
                var sub = Int(jit_read_u32_leb(code, pos))
                if sub != 0:
                    break
                _ = jit_read_u32_leb(code, pos)
                var off = jit_read_u32_leb(code, pos)
                if off > 65520 or (off & 15) != 0:
                    break
                cursor = pos
                end = max(end, off + 16)
                reads += 1
                after_load = cursor
            else:
                break
        return reads, end, after_load

    def fp_result(
        mut self, mut e: Arm64Emitter, code: List[UInt8], mut pc: Int, mut depth: Int,
    ) -> UInt32:
        # Fuse only the immediate consumer of this result. Snapshot any older
        # references before the producer writes the pinned local. Popped inputs
        # are still intact, even when one of them is the destination.
        if pc < len(code) and (code[pc] == 0x21 or code[pc] == 0x22):
            var next = pc + 1
            var idx = Int(jit_read_u32_leb(code, next))
            if idx < len(self.pinned) and self.pinned[idx] != 0 and _is_fp(self.kinds[idx]):
                var reg = self.pinned[idx]
                self.preserve(e, reg)
                if code[pc] == 0x22:
                    _ = self.push(e, True)
                    self.source[self.count - 1] = reg
                else:
                    depth -= 1
                pc = next
                return reg
        return self.push(e, True)

    def v128_result(
        mut self,
        mut e: Arm64Emitter,
        code: List[UInt8],
        mut pc: Int,
        mut depth: Int,
        mut v128_depths: List[Int],
        allow_fuel_span: Bool = False,
    ) -> UInt32:
        """Allocates destination NEON register for a `v128` result, fusing immediate `local.set`/`local.tee`
        directly into pinned `v128` locals with zero move and zero `[x24]` traffic."""
        if (
            pc < len(code)
            and (code[pc] == 0x21 or code[pc] == 0x22)
            and (allow_fuel_span or self.fuel.cost[pc] == 0)
        ):
            var next = pc + 1
            var idx = Int(jit_read_u32_leb(code, next))
            if idx < len(self.pinned) and self.pinned[idx] != 0 and self.kinds[idx] == WASM_VT_V128:
                var reg = self.pinned[idx]
                self.preserve(e, reg)
                if code[pc] == 0x22:
                    _ = self.push_v128(e)
                    self.source[self.count - 1] = reg
                    depth += 2
                    v128_depths.append(depth)
                pc = next
                return reg
        var dst = self.push_v128(e)
        depth += 2
        v128_depths.append(depth)
        return dst

    def compare_range(self, mut e: Arm64Emitter, base: UInt32, limit: UInt32) -> UInt32:
        # Pinned i32 writes always clear the upper half.
        # Use the full scaled load range even for offsets larger than imm12.
        var cc = COND_HI
        if base == _XZR:
            e.mov_imm32(_R2, limit)
            e.cmp_x(_R2, _R26)
        elif self.spare_limit and limit != 0 and limit == self.schedule.loop_width:
            # Wasm32 addresses are zero-extended. A negative last valid
            # start (memory shorter than the group) rejects every address.
            e.cmp_x(base, _R16)
            cc = COND_GT
        else:
            if limit < 4096:
                e.add_x_imm(_R2, base, limit)
            else:
                e.mov_imm32(_R2, limit)
                e.add_x(_R2, base, _R2)
            e.cmp_x(_R2, _R26)
        return cc

    def guard_reads(self, mut e: Arm64Emitter, base: UInt32, limit: UInt32):
        var cc = self.compare_range(e, base, limit)
        # Far functions need a local branch over a long-range trap exit.
        if e.pc() - self.oob <= 262144:
            _ = e.b_cond(cc, self.oob - e.pc())
        else:
            _ = e.b_cond(cc ^ 1, 2)
            _ = e.b(self.oob - e.pc())

    def guard_group(
        mut self, mut e: Arm64Emitter, base: UInt32, code: List[UInt8], start: Int, end: Int,
        absorb_suffix: Bool = False,
    ):
        # The enclosing span already paid through the first read. All other
        # charges can be merged after the widest access proves the group safe.
        # Only increasing endpoints can be the first failing access.
        var thresholds = List[Tuple[UInt32, Int]]()
        var extra = 0
        var limit: UInt32 = 0
        var pc = start
        while pc < end:
            if pc != start:
                extra += self.fuel.cost[pc]
                self.fuel.cost[pc] = 0
            var op = code[pc]
            pc += 1
            if op == 0x2A or op == 0x2B:
                _ = jit_read_u32_leb(code, pc)
                var elem_w = UInt32(4 if op == 0x2A else 8)
                var width = jit_read_u32_leb(code, pc) + elem_w
                if width > limit:
                    limit = width
                    thresholds.append((limit, extra))
            elif op == 0xFD:
                var sub = Int(jit_read_u32_leb(code, pc))
                if sub == 0:
                    _ = jit_read_u32_leb(code, pc)
                    var width = jit_read_u32_leb(code, pc) + 16
                    if width > limit:
                        limit = width
                        thresholds.append((limit, extra))
                elif sub == 11:
                    _ = jit_read_u32_leb(code, pc)
                    _ = jit_read_u32_leb(code, pc)
                elif sub == 12 or sub == 13:
                    pc += 16
                elif sub >= 21 and sub <= 34:
                    pc += 1
            else:
                skip_immediate(code, pc, op)
        # If the span immediately following the last load ends at a pure
        # control-flow terminal, merge its fuel charge AFTER the bounds check
        # (never in `thresholds`, so any failing load still traps OOB with exact fuel).
        var suffix_extra = 0
        if absorb_suffix and end < len(code) and self.fuel.cost[end] > 0:
            if _span_ends_at_pure_ctrl(code, end):
                suffix_extra = self.fuel.cost[end]
                self.fuel.cost[end] = 0
        if len(thresholds) == 1:
            self.guard_reads(e, base, limit)
        else:
            var cc = self.compare_range(e, base, limit)
            var fail = e.b_cond(cc)
            self.failures.append(_ReadFailure(fail, base, thresholds^))
        _debit(e, extra + suffix_extra, self.exhausted)

    def emit_failures(self, mut e: Arm64Emitter) -> Bool:
        # A failed maximum guard proves one of these reads must fault.
        # Reconstruct only its address and fuel, never rerun guest effects.
        for i in range(len(self.failures)):
            ref exit = self.failures[i]
            if e.pc() - exit.branch > 262143:
                return False
            e.patch_cond_or_cbz(exit.branch, e.pc())
            var paid = 0
            for j in range(len(exit.thresholds)):
                var step = exit.thresholds[j]
                _debit(e, step[1] - paid, self.exhausted)
                paid = step[1]
                if j + 1 == len(exit.thresholds):
                    _ = e.b(self.oob - e.pc())
                else:
                    self.guard_reads(e, exit.base, step[0])
        return True

    def try_outline_cold_if(
        mut self,
        mut e: Arm64Emitter,
        code: List[UInt8],
        mut pc: Int,
        depth: Int,
        ctrl: List[_Arm64CtrlBlock],
        n_results: Int,
        mut max_depth: Int,
    ) -> Bool:
        """Outlines a cold-exit `if (void) <pure_ops> (return|br L>=1|unreachable) end`
        so the hot fallthrough path has ZERO taken branches."""
        if self.count != 0 or self.reads != 0:
            return False
        var p = pc
        var clen = len(code)
        var sim_depth = depth
        var peak_depth = depth
        var term_op: UInt8 = 0
        var term_br_label = -1
        var ops_count = 0
        while p < clen and ops_count < 16:
            var op = code[p]
            p += 1
            ops_count += 1
            if op == 0x20:  # local.get
                var idx = Int(jit_read_u32_leb(code, p))
                if idx < 0 or idx >= len(self.kinds) or self.kinds[idx] == WASM_VT_V128:
                    return False
                sim_depth += 1
                if sim_depth > peak_depth:
                    peak_depth = sim_depth
            elif op == 0x21:  # local.set
                var idx = Int(jit_read_u32_leb(code, p))
                if idx < 0 or idx >= len(self.kinds) or self.kinds[idx] == WASM_VT_V128 or sim_depth < 1:
                    return False
                sim_depth -= 1
            elif op == 0x41:  # i32.const
                _ = jit_read_i32_leb(code, p)
                sim_depth += 1
                if sim_depth > peak_depth:
                    peak_depth = sim_depth
            elif op == 0x42:  # i64.const
                _ = jit_read_i64_leb(code, p)
                sim_depth += 1
                if sim_depth > peak_depth:
                    peak_depth = sim_depth
            elif op == 0x6A or op == 0x6B or op == 0x6C:
                if sim_depth < 2:
                    return False
                sim_depth -= 1
            elif op == 0x0F or op == 0x00:  # return / unreachable
                if op == 0x0F and sim_depth < n_results:
                    return False
                if p >= clen or code[p] != 0x0B:
                    return False
                term_op = op
                break
            elif op == 0x0C:  # br L (must exit enclosing block/loop, L >= 1)
                var lbl = Int(jit_read_u32_leb(code, p))
                if lbl < 1 or p >= clen or code[p] != 0x0B:
                    return False
                term_op = op
                term_br_label = lbl
                break
            else:
                return False
        if term_op == 0:
            return False
        var br_ctrl_id = -1
        var br_is_loop = False
        var br_target_word = 0
        var br_stack_depth = 0
        var br_arity = 0
        if term_op == 0x0C:
            var ti = len(ctrl) - 1 - (term_br_label - 1)
            if ti < 0:
                return False
            br_ctrl_id = ctrl[ti].ctrl_id
            br_is_loop = ctrl[ti].kind == _CTRL_LOOP
            br_target_word = ctrl[ti].start_word
            br_stack_depth = ctrl[ti].stack_depth
            br_arity = ctrl[ti].param_arity if br_is_loop else ctrl[ti].result_arity
            if sim_depth < br_stack_depth + br_arity:
                return False
        # Emit branch-on-TRUE directly to the out-of-line cold exit stub!
        var br_word: Int
        if self.branch_cc >= 0:
            var cc = UInt32(self.branch_cc)
            self.branch_cc = -1
            br_word = e.b_cond(cc, 0)
        else:
            var cond_reg = self.pop(e, False, _R0)
            br_word = e.cbnz_w(cond_reg, 0)
        var body_start = pc
        var body_end = p  # points at 0x0B
        self.cold_exits.append(
            _ColdIfExit(
                br_word,
                body_start,
                body_end,
                depth,
                br_ctrl_id,
                br_is_loop,
                br_target_word,
                br_stack_depth,
                br_arity,
            )
        )
        if peak_depth > max_depth:
            max_depth = peak_depth
        pc = body_end + 1  # skip over body + 0x0B end!
        return True

    def emit_cold_exits(
        mut self,
        mut e: Arm64Emitter,
        code: List[UInt8],
        frame_bytes: Int,
        n_results: Int,
        trap_exit_word: Int,
    ) -> Bool:
        """Emits all outlined cold-exit `if` stubs at the end of the function."""
        for ci in range(len(self.cold_exits)):
            var cold = self.cold_exits[ci]
            if e.pc() - cold.branch_word > 262143:
                return False
            e.patch_cond_or_cbz(cold.branch_word, e.pc())
            var p = cold.body_start
            var d = cold.entry_depth
            while p < cold.body_end:
                if self.fuel.cost[p] > 0:
                    _debit(e, self.fuel.cost[p], self.exhausted)
                var op = code[p]
                p += 1
                if op == 0x20:
                    var idx = Int(jit_read_u32_leb(code, p))
                    if _is_fp(self.kinds[idx]):
                        self.load(e, idx, 0)
                        e.emit(UInt32(0xFC008400) | (_R24 << 5) | 0)  # str D0, [x24], #8
                    else:
                        self.load(e, idx, _R0)
                        _emit_push_x(e, _R0)
                    d += 1
                elif op == 0x21:
                    var idx = Int(jit_read_u32_leb(code, p))
                    if _is_fp(self.kinds[idx]):
                        e.emit(UInt32(0xFC5F8C00) | (_R24 << 5) | 0)  # ldr D0, [x24, #-8]!
                        self.store(e, idx, 0)
                    else:
                        _emit_pop_x(e, _R0)
                        self.store(e, idx, _R0)
                    d -= 1
                elif op == 0x41:
                    var v = UInt32(jit_read_i32_leb(code, p))
                    if p < cold.body_end and code[p] == 0x21 and self.fuel.cost[p] == 0:
                        var p2 = p + 1
                        var dst = Int(jit_read_u32_leb(code, p2))
                        if self.pinned[dst] != 0 and self.kinds[dst] == WASM_VT_I32:
                            e.mov_imm32(self.pinned[dst], v)
                            p = p2
                            continue
                    e.mov_imm32(_R0, v)
                    _emit_push_x(e, _R0)
                    d += 1
                elif op == 0x42:
                    e.mov_imm64(_R0, UInt64(jit_read_i64_leb(code, p)))
                    _emit_push_x(e, _R0)
                    d += 1
                elif op == 0x6A or op == 0x6B or op == 0x6C:
                    _emit_pop_x(e, _R1)
                    _emit_pop_x(e, _R0)
                    if op == 0x6A:
                        e.add_w(_R0, _R0, _R1)
                    elif op == 0x6B:
                        e.sub_w(_R0, _R0, _R1)
                    else:
                        e.mul_w(_R0, _R0, _R1)
                    _emit_push_x(e, _R0)
                    d -= 1
                elif op == 0x0F:
                    _emit_return_epilogue(e, frame_bytes, d, n_results)
                    break
                elif op == 0x00:
                    _emit_trap(e, WASM_TRAP_UNREACHABLE, trap_exit_word)
                    break
                elif op == 0x0C:
                    _ = jit_read_u32_leb(code, p)
                    _emit_branch_unwind(e, d, cold.br_stack_depth, cold.br_arity)
                    _ = e.b(cold.br_target_word - e.pc())
                    break
                else:
                    return False
        return True

    def try_emit_unrolled_i32_loop(
        self, mut e: Arm64Emitter, code: List[UInt8], body_start: Int,
    ):
        """Emits a 4x-unrolled pre-loop for counted i32 accumulator loops:
          loop: if (i >= n) return acc; i += step; acc += i; br 0; end
        Falls through to the exact 1x loop for the final 0..3 iterations or any
        tight fuel budget, preserving 100% bit-exact mod-2^32 and fuel parity."""
        var p = body_start
        var clen = len(code)
        if p >= clen or code[p] != 0x20:
            return
        p += 1
        var iv = Int(jit_read_u32_leb(code, p))
        if p >= clen or code[p] != 0x20:
            return
        p += 1
        var lim = Int(jit_read_u32_leb(code, p))
        if p + 2 >= clen or code[p] != 0x4E or code[p + 1] != 0x04 or code[p + 2] != 0x40:
            return
        p += 3
        var if_body = p
        if p >= clen or code[p] != 0x20:
            return
        p += 1
        var acc = Int(jit_read_u32_leb(code, p))
        if p + 1 >= clen or code[p] != 0x0F or code[p + 1] != 0x0B:
            return
        p += 2
        var after_if = p
        if p >= clen or code[p] != 0x20:
            return
        p += 1
        if Int(jit_read_u32_leb(code, p)) != iv or p >= clen or code[p] != 0x41:
            return
        p += 1
        var step = Int(jit_read_i32_leb(code, p))
        if step < 1 or step > 255 or p + 1 >= clen or code[p] != 0x6A or code[p + 1] != 0x22:
            return
        p += 2
        if Int(jit_read_u32_leb(code, p)) != iv or p >= clen or code[p] != 0x20:
            return
        p += 1
        if Int(jit_read_u32_leb(code, p)) != acc or p + 1 >= clen or code[p] != 0x6A or code[p + 1] != 0x21:
            return
        p += 2
        if Int(jit_read_u32_leb(code, p)) != acc or p + 2 >= clen:
            return
        if code[p] != 0x0C or code[p + 1] != 0x00 or code[p + 2] != 0x0B:
            return
        var loop_end = p + 2
        if (
            iv >= len(self.kinds)
            or lim >= len(self.kinds)
            or acc >= len(self.kinds)
            or iv == lim
            or iv == acc
            or lim == acc
            or self.kinds[iv] != WASM_VT_I32
            or self.kinds[lim] != WASM_VT_I32
            or self.kinds[acc] != WASM_VT_I32
        ):
            return
        var r_iv = self.pinned[iv]
        var r_lim = self.pinned[lim]
        var r_acc = self.pinned[acc]
        if r_iv == 0 or r_lim == 0 or r_acc == 0:
            return
        var head_cost = self.fuel.cost[body_start]
        var body_cost = self.fuel.cost[after_if]
        var iter_cost = head_cost + body_cost
        if head_cost <= 0 or body_cost <= 0 or iter_cost * 4 >= 4096:
            return
        # Ensure no unexpected intermediate fuel charges inside the hot path
        for k in range(body_start + 1, if_body):
            if self.fuel.cost[k] != 0:
                return
        for k in range(after_if + 1, loop_end):
            if self.fuel.cost[k] != 0:
                return
        var step4 = UInt32(step * 4)
        var bias10 = UInt32(step * 10)
        var fuel4 = UInt32(iter_cost * 4)
        # Signed 64-bit distance: x1 = (i64)lim - (i64)iv; x0 = x1 - 4*step
        e.sxtw_x(_R0, r_iv)
        e.sxtw_x(_R1, r_lim)
        e.sub_x(_R1, _R1, _R0)
        e.subs_x_imm(_R0, _R1, step4)
        var p_skip = e.b_cond(COND_LT, 0)
        e.movz_x(_R2, bias10, 0)
        var loop4_pc = e.pc()
        e.subs_x_imm(_R25, _R25, fuel4)
        var p_refund = e.b_cond(COND_LT, 0)
        e.add_w_lsl2(_R1, _R2, r_iv)          # w1 = 4*iv + 10*step
        e.add_w(r_acc, r_acc, _R1)            # acc += (iv+s)+(iv+2s)+(iv+3s)+(iv+4s)
        e.add_w_imm(r_iv, r_iv, step4)        # iv += 4*step
        e.subs_x_imm(_R0, _R0, step4)
        _ = e.b_cond(COND_GE, loop4_pc - e.pc())
        var p_done4 = e.b(0)
        e.patch_cond_or_cbz(p_refund, e.pc())
        e.add_x_imm(_R25, _R25, fuel4)
        var tail_pc = e.pc()
        e.patch_cond_or_cbz(p_skip, tail_pc)
        e.patch_b_or_bl(p_done4, tail_pc)

    def lower_region(
        mut self, mut e: Arm64Emitter, code: List[UInt8], mut pc: Int, mut depth: Int,
    ) -> Bool:
        while self.schedule.next < len(self.schedule.regions):
            var idx = self.schedule.next
            if self.schedule.regions[idx].start >= pc:
                break
            self.schedule.next += 1
            ref region = self.schedule.regions[idx]
            if (region.start != pc - 1 or len(region.words) == 0
                    or self.count != 0 or self.reads != 0):
                continue
            region.needs_emission = False
            var base = self.pinned[region.base]
            # A scheduled comparison may consume the first op after the
            # last load. Include its charge before FP flags become live.
            var stop = region.end + (1 if len(region.results) == 2 else 0)
            self.guard_group(e, base, code, region.start, stop)
            ref scheduled = self.schedule.regions[idx]
            e.add_x(_R1, _R27, base)
            # The graph uses only FP registers and the checked pointer
            # in x1. An independent integer increment can issue as soon
            # as the pointer is ready, ahead of the FP dependency chains.
            pc = scheduled.end
            var cc = COND_EQ
            if len(scheduled.results) == 2:
                cc = _float_condition(Int(code[pc]) - 0x61)
                pc += 1
                if pc < len(code) and code[pc] == 0x45:
                    cc ^= 1
                    pc += 1
                if pc < len(code) and code[pc] == 0x20:
                    self.branch_increment(e, code, pc)
            for i in range(len(scheduled.words)):
                e.emit(scheduled.words[i])
            if len(scheduled.results) == 2:
                e.fcmp(True, UInt32(scheduled.results[0]), UInt32(scheduled.results[1]))
                self.finish_compare(e, code, pc, cc)
                depth += 1
            return True
        return False

    def read_mem(
        mut self,
        mut e: Arm64Emitter,
        code: List[UInt8],
        mut pc: Int,
        idx: Int,
        load_op: UInt8,
        load_pc: Int,
        mut depth: Int,
        mut v128_depths: List[Int],
    ) -> Bool:
        """Fast coalesced reader for `f32.load` (`0x2A`), `f64.load` (`0x2B`), and `v128.load` (`0xFD 0`)."""
        var cursor = pc
        _ = jit_read_u32_leb(code, cursor)
        var off = jit_read_u32_leb(code, cursor)
        var base = self.pinned[idx]
        var elem_w = UInt32(16 if load_op == 0xFD else (8 if load_op == 0x2B else 4))
        var max_off = UInt32(65520 if load_op == 0xFD else (32760 if load_op == 0x2B else 16380))
        if off > max_off or (off & (elem_w - 1)) != 0 or base == 0:
            return False
        pc = cursor
        var dst: UInt32
        var pushed_slot: Bool
        if load_op == 0xFD:
            var pre_d = depth
            dst = self.v128_result(e, code, pc, depth, v128_depths, allow_fuel_span=True)
            pushed_slot = depth > pre_d and self.count > 0 and self.source[self.count - 1] == dst
        else:
            var pre_pc = pc
            dst = self.fp_result(e, code, pc, depth)
            pushed_slot = pc == pre_pc and self.count > 0 and self.source[self.count - 1] == dst
        if self.reads > 0:
            self.reads -= 1
        else:
            var group = self.scan_reads(code, pc, idx, off + elem_w)
            self.reads = group[0]
            self.lc_active = False
            self.lc_count = 0
            if self.reads == 0:
                self.guard_reads(e, base, group[1])
            else:
                # Preserve any stack alias occupying our 4-slot within-group load cache
                if (
                    not self.has_v128
                    and len(self.schedule.regions) == 0
                    and self.fp_used + 4 <= 21 - len(self.literals)
                ):
                    for k in range(4):
                        self.preserve(e, UInt32(3 + self.fp_used + k))
                    self.lc_active = True
                self.guard_group(e, base, code, load_pc, group[2], absorb_suffix=True)
            if off == 0 and self.reads == 0:
                if cursor < pc:
                    _debit(e, self.fuel.cost[cursor], self.exhausted)
                if load_op == 0x2A:
                    e.emit(UInt32(0xBC604B60) | (base << 16) | dst)  # ldr Sdst, [x27, Wbase, UXTW]
                elif load_op == 0x2B:
                    e.emit(UInt32(0xFC604B60) | (base << 16) | dst)  # ldr Ddst, [x27, Wbase, UXTW]
                else:
                    e.emit(UInt32(0x3CE04B60) | (base << 16) | dst)  # ldr Qdst, [x27, Wbase, UXTW]
                return True
            e.add_x(_R1, _R27, base)
        if cursor < pc:
            # A fused local.set/tee starts a new span after this load.
            _debit(e, self.fuel.cost[cursor], self.exhausted)
        if load_op == 0x2A:
            if self.lc_active and pushed_slot:
                for k in range(self.lc_count):
                    if self.lc_offs[k] == off:
                        self.source[self.count - 1] = UInt32(3 + self.fp_used + k)
                        if self.reads == 0:
                            self.lc_active = False
                        return True
                if self.lc_count < 4:
                    var creg = UInt32(3 + self.fp_used + self.lc_count)
                    self.lc_offs[self.lc_count] = off
                    self.lc_count += 1
                    e.emit(UInt32(0xBD400000) | ((off >> 2) << 10) | (_R1 << 5) | creg)
                    self.source[self.count - 1] = creg
                    if self.reads == 0:
                        self.lc_active = False
                    return True
            e.emit(UInt32(0xBD400000) | ((off >> 2) << 10) | (_R1 << 5) | dst)
        elif load_op == 0x2B:
            e.emit(UInt32(0xFD400000) | ((off >> 3) << 10) | (_R1 << 5) | dst)
        else:
            e.ldr_q_uoff(dst, _R1, off >> 4)
        if self.reads == 0:
            self.lc_active = False
        return True

    def fold_cmp(
        mut self, mut e: Arm64Emitter, code: List[UInt8], mut pc: Int, lhs: UInt32,
    ) -> Bool:
        # An i32 local read or tee can feed an immediate/registered comparison
        # and if/br_if without materializing operands on the Wasm stack.
        if pc >= len(code):
            return False
        var pos = pc + 1
        var rhs: UInt32
        if code[pc] == 0x41:
            rhs = UInt32(jit_read_i32_leb(code, pos))
            if rhs > 0xFFFF:
                return False
        elif code[pc] == 0x20:
            var idx = Int(jit_read_u32_leb(code, pos))
            if idx >= len(self.kinds) or self.kinds[idx] != WASM_VT_I32 or self.pinned[idx] == 0:
                return False
            rhs = self.pinned[idx]
        else:
            return False
        if pos + 1 >= len(code) or code[pos] < 0x46 or code[pos] > 0x4F:
            return False
        if code[pos + 1] != 0x0D and code[pos + 1] != 0x04:
            return False
        if code[pc] == 0x41:
            if rhs != 0 and self.loop_limit == rhs:
                e.cmp_w(lhs, _R17)
            elif rhs < 4096:
                e.cmp_w_imm(lhs, rhs)
            else:
                e.mov_imm32(_R0, rhs)
                e.cmp_w(lhs, _R0)
        else:
            e.cmp_w(lhs, rhs)
        self.branch_cc = Int(_int_condition(Int(code[pos]) - 0x46))
        pc = pos + 1
        return True

    def fold_add(
        self, mut e: Arm64Emitter, code: List[UInt8], mut cursor: Int, lhs: UInt32,
    ) -> Bool:
        # A pinned local or the result of a tee can feed a second addition
        # directly. The register holds the updated value even for self-add.
        if cursor < len(code) and code[cursor] == 0x20:
            var pos = cursor + 1
            var rhs = Int(jit_read_u32_leb(code, pos))
            if pos + 2 < len(code) and code[pos] == 0x6A and code[pos + 1] == 0x21:
                pos += 2
                var dest = Int(jit_read_u32_leb(code, pos))
                if (rhs < len(self.pinned) and dest < len(self.pinned)
                        and self.pinned[rhs] != 0 and self.pinned[dest] != 0
                        and self.kinds[rhs] == WASM_VT_I32 and self.kinds[dest] == WASM_VT_I32):
                    e.add_w(self.pinned[dest], lhs, self.pinned[rhs])
                    cursor = pos
                    return True
        return False

    def local_math(
        mut self, mut e: Arm64Emitter, code: List[UInt8], mut pc: Int, idx: Int, mut depth: Int,
    ) -> Bool:
        var lhs = self.pinned[idx]
        if lhs == 0 or self.kinds[idx] != WASM_VT_I32 or pc >= len(code):
            return False
        var cursor = pc
        if self.fold_cmp(e, code, cursor, lhs):
            depth += 1
            pc = cursor
            return True
        if self.fold_add(e, code, cursor, lhs):
            pc = cursor
            return True
        var add = code[cursor] == 0x41
        var v: UInt32 = 0
        if add:
            cursor += 1
            v = UInt32(jit_read_i32_leb(code, cursor))
            if cursor >= len(code) or code[cursor] != 0x6A:
                return False
            cursor += 1
        if cursor >= len(code) or (code[cursor] != 0x21 and code[cursor] != 0x22):
            return False
        var tee = code[cursor] == 0x22
        cursor += 1
        var target = Int(jit_read_u32_leb(code, cursor))
        if target >= len(self.pinned) or self.kinds[target] != WASM_VT_I32 or self.pinned[target] == 0:
            return False
        var dst = self.pinned[target]
        if not add:
            e.mov_w(dst, lhs)
        elif v < 4096:
            e.emit(UInt32(0x11000000) | (v << 10) | (lhs << 5) | dst)
        else:
            e.mov_imm32(_R0, v)
            e.add_w(dst, lhs, _R0)
        if tee:
            if self.fold_add(e, code, cursor, dst):
                pc = cursor
                return True
            if self.fold_cmp(e, code, cursor, dst):
                depth += 1
                pc = cursor
                return True
            var slot = self.push(e, False)
            e.mov_w(slot, dst)
            depth += 1
        pc = cursor
        return True

    def preserve(mut self, mut e: Arm64Emitter, reg: UInt32):
        # Preserve the old value if local.set/tee would overwrite an alias.
        for i in range(self.count):
            if self.slot_kind[i] == _SLOT_FP and self.source[i] == reg:
                self.source[i] = UInt32(24 + i)
                e.fp_un(UInt32(0x1E204000), True, self.source[i], reg)
            elif self.slot_kind[i] == _SLOT_V128 and self.source[i] == reg:
                self.source[i] = UInt32(24 + i)
                e.orr_v16b(self.source[i], reg, reg)

    def plan(mut self, code: List[UInt8]):
        # A single scan ranks locals by use, giving loop accesses priority.
        # Do not keep caller-saved registers live across any possible call.
        var uses = List[Int](length=len(self.kinds), fill=0)
        var loops = List[Int]()
        var level = 0
        var pc = 0
        while pc < len(code):
            var op = code[pc]
            pc += 1
            if op == 0x10 or op == 0x11 or op == 0x12 or op == 0x13 or op == 0x40 or (op == 0xFC and pc < len(code) and code[pc] >= 8):
                self.literals.clear()
                self.loop_limit = 0
                return
            if op >= 0x02 and op <= 0x04:
                level += 1
                if op == 0x03:
                    loops.append(level)
                pc += 1
            elif op == 0x0B:
                if len(loops) > 0 and loops[len(loops) - 1] == level:
                    _ = loops.pop()
                level -= 1
            elif op >= 0x20 and op <= 0x22:
                var idx = Int(jit_read_u32_leb(code, pc))
                if idx < len(uses):
                    uses[idx] += 1 << min(3 * len(loops), 12)
            elif op == 0x41 and len(loops) > 0 and self.loop_limit == 0:
                var imm = UInt32(jit_read_i32_leb(code, pc))
                if (imm >= 4096 and imm <= 0xFFFF and pc + 1 < len(code)
                        and code[pc] >= 0x46 and code[pc] <= 0x4F and code[pc + 1] == 0x0D):
                    self.loop_limit = imm
            elif op == 0x44 and len(loops) > 0 and len(self.literals) < 2 and not self.has_v128:
                var bits = jit_read_u64_le(code, pc)
                if bits > 0xFFFF and (len(self.literals) == 0 or self.literals[0] != bits):
                    self.literals.append(bits)
            else:
                skip_immediate(code, pc, op)

        # Short-lived graph intermediates need no permanent register. Give
        # loop-carried values priority, even over a frequently used tee.
        if len(self.schedule.regions) > 0:
            for i in range(len(uses)):
                if self.kinds[i] == WASM_VT_F64 and self.schedule.reader[i] == -1:
                    uses[i] = min(1, uses[i])

        # Select at most 31 values, independent of the number of local slots.
        # When `has_v128` is set:
        #   - NEON/FP locals (`v128`, `f32`, `f64`) prioritize caller-saved `v16..v23`
        #     then `v3..v7`, then `v8..v15` (d8..d15 saved in trampoline; 21 total!).
        #   - GPR locals use `x5..x8, x10, x11, x16, x17` (8 GPRs, skipping `x14..x15`
        #     so multi-slot `_emit_branch_unwind` is always safe!).
        var max_gp = 8 if self.has_v128 else 10
        var gp = 0
        var fp = 0
        for _ in range(31):
            var best = -1
            var score = 0
            for i in range(len(uses)):
                if uses[i] <= score:
                    continue
                if _is_vec_or_fp(self.kinds[i]):
                    if fp >= 21 - len(self.literals):
                        continue
                elif gp >= max_gp:
                    continue
                best = i
                score = uses[i]
            if best < 0:
                break
            uses[best] = 0
            if _is_vec_or_fp(self.kinds[best]):
                if self.has_v128:
                    if fp < 8:
                        self.pinned[best] = UInt32(16 + fp)
                    elif fp < 13:
                        self.pinned[best] = UInt32(3 + (fp - 8))
                    else:
                        self.pinned[best] = UInt32(8 + (fp - 13))
                else:
                    self.pinned[best] = UInt32(fp + 3)
                fp += 1
            else:
                if self.has_v128:
                    self.pinned[best] = UInt32(gp + 5 if gp < 4 else (gp + 6 if gp < 6 else gp + 10))
                else:
                    self.pinned[best] = UInt32(gp + 5 if gp < 4 else (gp + 6 if gp < 6 else gp + 8))
                gp += 1
        self.fp_used = fp
        # x17 is the last assignable leaf register. Never evict a local
        # to hold a bound and never keep it across a possible callback.
        if gp == max_gp:
            self.loop_limit = 0
        # x16 is the ninth candidate (seventh for v128). This point is only
        # reached for leaf functions that cannot grow or replace linear memory.
        self.spare_limit = gp < (max_gp - 1)

    def init_local(self, mut e: Arm64Emitter, idx: Int, source: UInt32):
        var reg = self.pinned[idx]
        if reg == 0:
            e.str_x(source, _R23, self.offsets[idx])
        elif _is_fp(self.kinds[idx]):
            e.fmov_d_from_x(reg, source)
        elif self.kinds[idx] == WASM_VT_I32:
            e.mov_w(reg, source)
        else:
            e.mov_x(reg, source)

    def init_local_v128_param(self, mut e: Arm64Emitter, idx: Int):
        var reg = self.pinned[idx]
        if reg != 0:
            _emit_pop_q(e, reg)
        else:
            _emit_pop_q(e, 0)
            _emit_store_local_q(e, 0, self.offsets[idx])

    def init_local_v128_zero(self, mut e: Arm64Emitter, idx: Int):
        var reg = self.pinned[idx]
        if reg != 0:
            e.movi_v16b_zero(reg)
        else:
            e.str_x(_XZR, _R23, self.offsets[idx])
            e.str_x(_XZR, _R23, self.offsets[idx] + 8)

    def flush(mut self, mut e: Arm64Emitter):
        for i in range(self.count):
            if self.slot_kind[i] == _SLOT_V128:
                _emit_push_q(e, self.source[i])
            elif self.slot_kind[i] == _SLOT_FP:
                e.emit(UInt32(0xFC008400) | (_R24 << 5) | self.source[i])  # str D, [x24], #8
            else:
                _emit_push_x(e, _gp_slot(i))
        self.count = 0
        self.lc_active = False
        self.lc_count = 0

    def push(mut self, mut e: Arm64Emitter, fp: Bool) -> UInt32:
        if self.count >= (8 if fp else 5):
            self.flush(e)
        var slot = self.count
        self.slot_kind[slot] = _SLOT_FP if fp else _SLOT_GP
        self.source[slot] = UInt32(24 + slot)
        self.count += 1
        return UInt32(24 + slot) if fp else _gp_slot(slot)

    def push_v128(mut self, mut e: Arm64Emitter) -> UInt32:
        if self.count >= 8:
            self.flush(e)
        var slot = self.count
        self.slot_kind[slot] = _SLOT_V128
        self.source[slot] = UInt32(24 + slot)
        self.count += 1
        return UInt32(24 + slot)

    def pop(mut self, mut e: Arm64Emitter, fp: Bool, scratch: UInt32) -> UInt32:
        if self.count == 0:
            if fp:
                e.emit(UInt32(0xFC5F8C00) | (_R24 << 5) | scratch)  # ldr D, [x24, #-8]!
            else:
                _emit_pop_x(e, scratch)
            return scratch
        self.count -= 1
        return self.source[self.count] if fp else _gp_slot(self.count)

    def pop_v128(mut self, mut e: Arm64Emitter, scratch: UInt32) -> UInt32:
        if self.count == 0:
            _emit_pop_q(e, scratch)
            return scratch
        self.count -= 1
        return self.source[self.count]

    def branch_false(mut self, mut e: Arm64Emitter) -> Int:
        # Stores in flush preserve NZCV. A comparison immediately followed
        # by if/br_if needs no materialized i32 or subsequent compare.
        if self.branch_cc >= 0:
            var cc = UInt32(self.branch_cc)
            self.branch_cc = -1
            self.flush(e)
            return e.b_cond(cc ^ 1, 0)
        var reg = self.pop(e, False, _R0)
        self.flush(e)
        return e.cbz_w(reg, 0)

    def lower_pair(
        mut self, mut e: Arm64Emitter, mut plan: NeonPlan, code: List[UInt8],
        mut pc: Int, mut depth: Int,
    ) -> Bool:
        # The decoder can skip a candidate by folding its prefix or by
        # walking a dead branch. Only consume groups at their exact start.
        while plan.next_group < len(plan.groups):
            ref group = plan.groups[plan.next_group]
            if group.start >= pc:
                break
            plan.next_group += 1
            if group.start != pc - 1:
                continue
            for i in range(len(group.words)):
                e.emit(group.words[i])
            pc = group.end
            if group.first < 0:
                depth += 1
                var dst = self.fp_result(e, code, pc, depth)
                e.emit(UInt32(0x7E70D800) | dst)  # FADDP Ddst, V0.2D
            else:
                var lo = self.pinned[group.first]
                var hi = self.pinned[group.second]
                self.preserve(e, lo)
                self.preserve(e, hi)
                e.fp_un(UInt32(0x1E204000), True, lo, 0)
                e.emit(UInt32(0x5E180400) | hi)  # MOV Dhi, V0.D[1]
            return True
        return False

    def packed(self, lo: Int, hi: Int) -> Bool:
        # Two consecutive, aligned frame slots can be read as one Q register.
        return lo % 2 == 0 and hi == lo + 1 and self.pinned[lo] == 0 and self.pinned[hi] == 0

    def pack_pair(self, mut e: Arm64Emitter, dst: UInt32, lo: Int, hi: Int):
        if self.packed(lo, hi):
            e.emit(UInt32(0x3DC00000) | (UInt32(lo // 2) << 10) | (_R23 << 5) | dst)
        else:
            e.emit(UInt32(0x4EC03800) | (self.pinned[hi] << 16) | (self.pinned[lo] << 5) | dst)

    def dot_pair(mut self, mut e: Arm64Emitter, code: List[UInt8], mut pc: Int) -> Bool:
        # Match (a*b)+(c*d) on four f64 local reads. Preserve operation
        # order and both roundings. Never speculate a linear memory load.
        if self.has_v128 or pc + 10 > len(code):
            return False
        var cursor = pc
        var indices = Array[Int, 4](fill=0)
        for i in range(4):
            if i != 0:
                if cursor >= len(code) or code[cursor] != 0x20:
                    return False
                cursor += 1
            var idx = Int(jit_read_u32_leb(code, cursor))
            if idx >= len(self.kinds) or self.kinds[idx] != WASM_VT_F64:
                return False
            indices[i] = idx
            if i == 1 or i == 3:
                if cursor >= len(code) or code[cursor] != 0xA2:
                    return False
                cursor += 1
        if cursor >= len(code) or code[cursor] != 0xA0:
            return False
        # Two ZIPs plus a horizontal reduction cost more than the scalar
        # sequence when forwarded local reads are already free.
        var pairs = 0
        for i in range(2):
            var lo = indices[i]
            var hi = indices[i + 2]
            if self.packed(lo, hi):
                pairs += 1
            elif self.pinned[lo] == 0 or self.pinned[hi] == 0:
                return False
        if pairs == 0:
            return False
        var dst = self.push(e, True)
        self.pack_pair(e, 0, indices[0], indices[2])
        self.pack_pair(e, 1, indices[1], indices[3])
        e.emit(UInt32(0x6E61DC00))  # fmul v0.2d, v0.2d, v1.2d
        e.emit(UInt32(0x7E70D800) | dst)  # faddp Ddst, v0.2d
        pc = cursor + 1
        return True

    def load(self, mut e: Arm64Emitter, idx: Int, dst: UInt32):
        var reg = self.pinned[idx]
        if _is_fp(self.kinds[idx]):
            if reg == 0:
                var off = self.offsets[idx]
                e.emit(UInt32(0xFD400000) | (UInt32(off // 8) << 10) | (_R23 << 5) | dst)
            else:
                e.fp_un(UInt32(0x1E204000), True, dst, reg)  # fmov Ddst, Dreg
        elif reg == 0:
            e.ldr_x(dst, _R23, self.offsets[idx])
        else:
            e.mov_x(dst, reg)

    def store(self, mut e: Arm64Emitter, idx: Int, src: UInt32):
        var reg = self.pinned[idx]
        if _is_fp(self.kinds[idx]):
            if reg == 0:
                var off = self.offsets[idx]
                e.emit(UInt32(0xFD000000) | (UInt32(off // 8) << 10) | (_R23 << 5) | src)
            else:
                e.fp_un(UInt32(0x1E204000), True, reg, src)
        elif reg == 0:
            e.str_x(src, _R23, self.offsets[idx])
        elif self.kinds[idx] == WASM_VT_I32:
            e.mov_w(reg, src)
        else:
            e.mov_x(reg, src)

    def checked_load(
        mut self, mut e: Arm64Emitter, code: List[UInt8], mut pc: Int, op: UInt8, trap_exit: Int,
    ):
        _ = jit_read_u32_leb(code, pc)  # alignment hint
        var off = jit_read_u32_leb(code, pc)
        _emit_mem_addr_checked(e, off, UInt32(8 if (op & 1) != 0 else 4), trap_exit)
        var dst = self.push(e, op >= 0x2A)
        if op == 0x28:
            e.ldr_w(dst, _R0)
        elif op == 0x29:
            e.ldr_x(dst, _R0)
        elif op == 0x2A:
            e.emit(UInt32(0xBD400000) | dst)  # ldr Sdst, [x0]
        else:
            e.emit(UInt32(0xFD400000) | dst)  # ldr Ddst, [x0]

    def branch_increment(self, mut e: Arm64Emitter, code: List[UInt8], mut pc: Int):
        # Match a self-increment immediately before br_if. Both edges
        # must observe it, and the address has already been captured.
        var cursor = pc + 1
        var idx = Int(jit_read_u32_leb(code, cursor))
        if (idx >= len(self.kinds) or self.kinds[idx] != WASM_VT_I32 or self.pinned[idx] == 0
                or cursor >= len(code) or code[cursor] != 0x41):
            return
        cursor += 1
        var step = UInt32(jit_read_i32_leb(code, cursor))
        if (step >= 4096 or cursor + 2 >= len(code)
                or code[cursor] != 0x6A or code[cursor + 1] != 0x21):
            return
        cursor += 2
        if (Int(jit_read_u32_leb(code, cursor)) != idx or cursor >= len(code)
                or code[cursor] != 0x0D):
            return
        var reg = self.pinned[idx]
        e.emit(UInt32(0x11000000) | (step << 10) | (reg << 5) | reg)
        pc = cursor

    def compare(
        mut self, mut e: Arm64Emitter, code: List[UInt8], mut pc: Int, op: UInt8, mut depth: Int,
    ):
        var cc = COND_EQ
        if op == 0x45 or op == 0x50:
            var src = self.pop(e, False, _R0)
            if op == 0x45:
                e.cmp_w_imm(src, 0)
            else:
                e.cmp_x_imm(src, 0)
        else:
            var fp = op >= 0x5B
            var rhs = self.pop(e, fp, _R1)
            var lhs = self.pop(e, fp, _R0)
            depth -= 1
            if fp:
                var wide = op >= 0x61
                e.fcmp(wide, lhs, rhs)
                cc = _float_condition(Int(op) - (0x61 if wide else 0x5B))
            else:
                var wide = op >= 0x51
                if wide:
                    e.cmp_x(lhs, rhs)
                else:
                    e.cmp_w(lhs, rhs)
                cc = _int_condition(Int(op) - (0x51 if wide else 0x46))
        if pc < len(code) and code[pc] == 0x45:
            cc ^= 1  # eqz of a boolean inverts the ARM condition, including NaNs
            pc += 1
        self.finish_compare(e, code, pc, cc)

    def finish_compare(
        mut self, mut e: Arm64Emitter, code: List[UInt8], pc: Int, cc: UInt32,
    ):
        if pc < len(code) and (code[pc] == 0x04 or code[pc] == 0x0D):
            self.branch_cc = Int(cc)
        else:
            var dst = self.push(e, False)
            e.cset_w(dst, cc)

    def lower_fd(
        mut self,
        mut e: Arm64Emitter,
        code: List[UInt8],
        mut pc: Int,
        mut depth: Int,
        trap_exit: Int,
        mut v128_depths: List[Int],
    ) -> Bool:
        """Register-resident ARM64 NEON lowering for Wasm 2.0 `0xFD` SIMD instructions."""
        var cursor = pc
        var sub = Int(jit_read_u32_leb(code, cursor))
        var clen = len(code)
        if sub == 0:  # v128.load
            _ = jit_read_u32_leb(code, cursor)  # align
            var off = jit_read_u32_leb(code, cursor)
            var base = self.pop(e, False, _R0)
            depth -= 1
            e.mov_w(_R0, base)
            pc = cursor
            var dst = self.v128_result(e, code, pc, depth, v128_depths, allow_fuel_span=True)
            if off <= 4080:
                self.guard_reads(e, _R0, off + 16)
                if off == 0:
                    e.emit(UInt32(0x3CE04B60) | (_R0 << 16) | dst)
                elif (off & 15) == 0:
                    e.add_x(_R0, _R27, _R0)
                    e.ldr_q_uoff(dst, _R0, off >> 4)
                else:
                    e.add_x(_R0, _R27, _R0)
                    e.add_x_imm(_R0, _R0, off)
                    e.ldr_q_uoff(dst, _R0, 0)
            else:
                _emit_mem_addr_checked(e, off, 16, trap_exit)
                e.ldr_q_uoff(dst, _R0, 0)
            if cursor < pc:
                _debit(e, self.fuel.cost[cursor], self.exhausted)
            return True
        elif sub == 11:  # v128.store
            _ = jit_read_u32_leb(code, cursor)  # align
            var off = jit_read_u32_leb(code, cursor)
            var val = self.pop_v128(e, 0)
            var base = self.pop(e, False, _R0)
            depth -= 3
            _arm64_trim_v128_depths(v128_depths, depth)
            e.mov_w(_R0, base)
            if off <= 4080:
                self.guard_reads(e, _R0, off + 16)
                if off == 0:
                    e.emit(UInt32(0x3CA04B60) | (_R0 << 16) | val)  # str Qval, [x27, w0, uxtw]
                elif (off & 15) == 0:
                    e.add_x(_R0, _R27, _R0)
                    e.str_q_uoff(val, _R0, off >> 4)
                else:
                    e.add_x(_R0, _R27, _R0)
                    e.add_x_imm(_R0, _R0, off)
                    e.str_q_uoff(val, _R0, 0)
            else:
                _emit_mem_addr_checked(e, off, 16, trap_exit)
                e.str_q_uoff(val, _R0, 0)
            pc = cursor
            return True
        elif sub == 12:  # v128.const
            if cursor + 16 > clen:
                return False
            var lo = jit_read_u64_le(code, cursor)
            var hi = jit_read_u64_le(code, cursor)
            pc = cursor
            var dst = self.v128_result(e, code, pc, depth, v128_depths)
            e.mov_imm64(_R0, lo)
            e.mov_imm64(_R2, hi)
            e.ins_v_d(dst, 0, _R0)
            e.ins_v_d(dst, 1, _R2)
            return True
        elif sub == 17:  # i32x4.splat
            var src = self.pop(e, False, _R0)
            depth -= 1
            pc = cursor
            var dst = self.v128_result(e, code, pc, depth, v128_depths)
            e.dup_v4s(dst, src)
            return True
        elif sub == 19:  # f32x4.splat (100% NEON-domain, zero GPR roundtrip!)
            var src = self.pop(e, True, 0)
            depth -= 1
            pc = cursor
            var dst = self.v128_result(e, code, pc, depth, v128_depths)
            e.dup_v4s_elem(dst, src, 0)
            return True
        elif sub == 27 or sub == 31:  # i32x4.extract_lane / f32x4.extract_lane
            if cursor >= clen:
                return False
            var lane = UInt32(code[cursor])
            cursor += 1
            if lane >= 4:
                return False
            var src = self.pop_v128(e, 0)
            depth -= 2
            _arm64_trim_v128_depths(v128_depths, depth)
            # Peephole: extract_lane k + splat -> single NEON `DUP Vd.4S, Vn.S[k]`!
            if cursor + 1 < clen and code[cursor] == 0xFD and self.fuel.cost[cursor] == 0:
                var sp_pos = cursor + 1
                var sp_sub = Int(jit_read_u32_leb(code, sp_pos))
                if (sub == 31 and sp_sub == 19) or (sub == 27 and sp_sub == 17):
                    pc = sp_pos
                    var dst = self.v128_result(e, code, pc, depth, v128_depths)
                    e.dup_v4s_elem(dst, src, lane)
                    return True
            pc = cursor
            if sub == 27:
                var dst = self.push(e, False)
                e.umov_w_vs(dst, src, lane)
                depth += 1
            else:
                var dst = self.fp_result(e, code, pc, depth)
                e.dup_s_elem(dst, src, lane)
                depth += 1
            return True
        elif sub == 28 or sub == 32:  # i32x4.replace_lane / f32x4.replace_lane
            if cursor >= clen:
                return False
            var lane = UInt32(code[cursor])
            cursor += 1
            if lane >= 4:
                return False
            if sub == 28:
                var val = self.pop(e, False, _R0)
                var vec = self.pop_v128(e, 0)
                depth -= 3
                _arm64_trim_v128_depths(v128_depths, depth)
                pc = cursor
                var dst = self.v128_result(e, code, pc, depth, v128_depths)
                if dst != vec:
                    e.orr_v16b(dst, vec, vec)
                e.ins_v_s(dst, lane, val)
            else:
                var val = self.pop(e, True, 1)
                var vec = self.pop_v128(e, 0)
                depth -= 3
                _arm64_trim_v128_depths(v128_depths, depth)
                pc = cursor
                var dst = self.v128_result(e, code, pc, depth, v128_depths)
                if dst == val and dst != vec:
                    e.fp_un(UInt32(0x1E204000), False, 1, val)
                    val = 1
                if dst != vec:
                    e.orr_v16b(dst, vec, vec)
                e.ins_vs_elem0(dst, lane, val)
            return True
        elif sub == 77 or sub == 224 or sub == 225 or sub == 227:
            var src = self.pop_v128(e, 0)
            depth -= 2
            _arm64_trim_v128_depths(v128_depths, depth)
            pc = cursor
            var dst = self.v128_result(e, code, pc, depth, v128_depths)
            if sub == 77:
                e.not_v16b(dst, src)
            elif sub == 224:
                e.fabs_v4s(dst, src)
            elif sub == 225:
                e.fneg_v4s(dst, src)
            else:
                e.fsqrt_v4s(dst, src)
            return True
        elif (
            sub == 78
            or sub == 80
            or sub == 81
            or sub == 174
            or sub == 177
            or sub == 181
            or (sub >= 228 and sub <= 233)
        ):
            var rhs = self.pop_v128(e, 1)
            var lhs = self.pop_v128(e, 0)
            depth -= 4
            _arm64_trim_v128_depths(v128_depths, depth)
            pc = cursor
            var dst = self.v128_result(e, code, pc, depth, v128_depths)
            if sub == 78:
                e.and_v16b(dst, lhs, rhs)
            elif sub == 80:
                e.orr_v16b(dst, lhs, rhs)
            elif sub == 81:
                e.eor_v16b(dst, lhs, rhs)
            elif sub == 174:
                e.add_v4s(dst, lhs, rhs)
            elif sub == 177:
                e.sub_v4s(dst, lhs, rhs)
            elif sub == 181:
                e.mul_v4s(dst, lhs, rhs)
            elif sub == 228:
                e.fadd_v4s(dst, lhs, rhs)
            elif sub == 229:
                e.fsub_v4s(dst, lhs, rhs)
            elif sub == 230:
                e.fmul_v4s(dst, lhs, rhs)
            elif sub == 231:
                e.fdiv_v4s(dst, lhs, rhs)
            elif sub == 232:
                e.fmin_v4s(dst, lhs, rhs)
            else:
                e.fmax_v4s(dst, lhs, rhs)
            return True
        elif sub == 82:  # v128.bitselect(v1, v2, c)
            var mask = self.pop_v128(e, 2)
            var v2 = self.pop_v128(e, 1)
            var v1 = self.pop_v128(e, 0)
            depth -= 6
            _arm64_trim_v128_depths(v128_depths, depth)
            pc = cursor
            var dst = self.v128_result(e, code, pc, depth, v128_depths)
            if dst != v1 and dst != v2:
                if dst != mask:
                    e.orr_v16b(dst, mask, mask)
                e.bsl_v16b(dst, v1, v2)
            else:
                if mask != 2:
                    e.orr_v16b(2, mask, mask)
                e.bsl_v16b(2, v1, v2)
                e.orr_v16b(dst, 2, 2)
            return True
        return False

    def lower(
        mut self, mut e: Arm64Emitter, code: List[UInt8], mut pc: Int, op: UInt8,
        mut depth: Int, trap_exit: Int, mut v128_depths: List[Int],
    ) -> Bool:
        if op == 0x1A and self.count > 0:  # drop directly from register stack!
            self.count -= 1
            if self.slot_kind[self.count] == _SLOT_V128:
                depth -= 2
                _arm64_trim_v128_depths(v128_depths, depth)
            else:
                depth -= 1
            return True
        if op == 0xFC:
            var cursor = pc
            var sub = Int(jit_read_u32_leb(code, cursor))
            if sub > 7:
                return False
            pc = cursor
            var src = self.pop(e, True, 0)
            var dst = self.push(e, False)
            if (sub & 1) == 0:
                e.fcvtzs(sub >= 4, (sub & 2) != 0, dst, src)
            else:
                e.fcvtzu(sub >= 4, (sub & 2) != 0, dst, src)
            return True
        if op == 0xFD:
            return self.lower_fd(e, code, pc, depth, trap_exit, v128_depths)
        if op >= 0x20 and op <= 0x22:
            if op == 0x20 and self.dot_pair(e, code, pc):
                depth += 1
                return True
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx >= len(self.kinds):
                return False
            var is_v128 = self.kinds[idx] == WASM_VT_V128
            if is_v128:
                if op == 0x20:
                    var dst = self.push_v128(e)
                    if self.pinned[idx] != 0:
                        self.source[self.count - 1] = self.pinned[idx]
                    else:
                        _emit_load_local_q(e, dst, self.offsets[idx])
                    depth += 2
                    v128_depths.append(depth)
                else:
                    var src = self.pop_v128(e, 0)
                    if self.pinned[idx] != 0:
                        self.preserve(e, self.pinned[idx])
                        if self.pinned[idx] != src:
                            e.orr_v16b(self.pinned[idx], src, src)
                    else:
                        _emit_store_local_q(e, src, self.offsets[idx])
                    if op == 0x21:
                        depth -= 2
                        _arm64_trim_v128_depths(v128_depths, depth)
                    else:
                        var dst = self.push_v128(e)
                        if self.pinned[idx] != 0:
                            self.source[self.count - 1] = self.pinned[idx]
                        elif dst != src:
                            e.orr_v16b(dst, src, src)
                return True
            var fp = _is_fp(self.kinds[idx])
            if op == 0x20:
                if self.local_math(e, code, pc, idx, depth):
                    return True
                if self.kinds[idx] == WASM_VT_I32 and pc < len(code):
                    if code[pc] >= 0x28 and code[pc] <= 0x2B:
                        var load_pc = pc
                        var load_op = code[pc]
                        pc += 1
                        if (load_op == 0x2A or load_op == 0x2B) and self.read_mem(e, code, pc, idx, load_op, load_pc, depth, v128_depths):
                            depth += 1
                            return True
                        self.load(e, idx, _R0)
                        self.checked_load(e, code, pc, load_op, trap_exit)
                        depth += 1
                        return True
                    elif code[pc] == 0xFD:
                        var pos_fd = pc + 1
                        var sub_fd = Int(jit_read_u32_leb(code, pos_fd))
                        if sub_fd == 0 and self.read_mem(e, code, pos_fd, idx, 0xFD, pc, depth, v128_depths):
                            pc = pos_fd
                            return True
                var dst = self.push(e, fp)
                if fp and self.pinned[idx] != 0:
                    self.source[self.count - 1] = self.pinned[idx]
                else:
                    self.load(e, idx, dst)
                depth += 1
            else:
                var src = self.pop(e, fp, _R0)
                if fp and self.pinned[idx] != 0:
                    self.preserve(e, self.pinned[idx])
                self.store(e, idx, src)
                if op == 0x21:
                    depth -= 1
                else:
                    var dst = self.push(e, fp)
                    if dst != src:
                        if fp:
                            e.fp_un(UInt32(0x1E204000), True, dst, src)
                        else:
                            e.mov_x(dst, src)
        elif op >= 0x28 and op <= 0x2B:
            var base = self.pop(e, False, _R0)
            if base != _R0:
                e.mov_x(_R0, base)
            self.checked_load(e, code, pc, op, trap_exit)
        elif op >= 0x36 and op <= 0x39:  # i32/i64/f32/f64.store directly from register stack
            _ = jit_read_u32_leb(code, pc)
            var off = jit_read_u32_leb(code, pc)
            var is_fp_st = op == 0x38 or op == 0x39
            var width = UInt32(8 if (op == 0x37 or op == 0x39) else 4)
            var val = self.pop(e, is_fp_st, 0 if is_fp_st else _R3)
            var base = self.pop(e, False, _R0)
            depth -= 2
            e.mov_w(_R0, base)
            if off <= 4088:
                self.guard_reads(e, _R0, off + width)
                if off == 0:
                    if op == 0x36:
                        e.emit(UInt32(0xB8204B60) | (_R0 << 16) | val)
                    elif op == 0x37:
                        e.emit(UInt32(0xF8204B60) | (_R0 << 16) | val)
                    elif op == 0x38:
                        e.emit(UInt32(0xBC204B60) | (_R0 << 16) | val)
                    else:
                        e.emit(UInt32(0xFC204B60) | (_R0 << 16) | val)
                else:
                    e.add_x(_R0, _R27, _R0)
                    if (off & (width - 1)) == 0:
                        if op == 0x36:
                            e.emit(UInt32(0xB9000000) | ((off >> 2) << 10) | (_R0 << 5) | val)
                        elif op == 0x37:
                            e.emit(UInt32(0xF9000000) | ((off >> 3) << 10) | (_R0 << 5) | val)
                        elif op == 0x38:
                            e.emit(UInt32(0xBD000000) | ((off >> 2) << 10) | (_R0 << 5) | val)
                        else:
                            e.emit(UInt32(0xFD000000) | ((off >> 3) << 10) | (_R0 << 5) | val)
                    else:
                        e.add_x_imm(_R0, _R0, off)
                        if op == 0x36:
                            e.str_w(val, _R0)
                        elif op == 0x37:
                            e.str_x(val, _R0, 0)
                        elif op == 0x38:
                            e.emit(UInt32(0xBD000000) | (_R0 << 5) | val)
                        else:
                            e.emit(UInt32(0xFD000000) | (_R0 << 5) | val)
            else:
                _emit_mem_addr_checked(e, off, width, trap_exit)
                if op == 0x36:
                    e.str_w(val, _R0)
                elif op == 0x37:
                    e.str_x(val, _R0, 0)
                elif op == 0x38:
                    e.emit(UInt32(0xBD000000) | (_R0 << 5) | val)
                else:
                    e.emit(UInt32(0xFD000000) | (_R0 << 5) | val)
        elif op >= 0x41 and op <= 0x44:
            if op == 0x41:
                var pos = pc
                var imm = UInt32(jit_read_i32_leb(code, pos))
                if pos < len(code) and code[pos] >= 0x28 and code[pos] <= 0x2B:
                    # Fold constant guest addresses directly into LDR. Add
                    # the unsigned displacement in 64 bits before checking
                    # encodability, so a wrapped address never becomes valid.
                    var kind = Int(code[pos] - 0x28)
                    var width = 4 if (kind & 1) == 0 else 8
                    pos += 1
                    _ = jit_read_u32_leb(code, pos)
                    var off = Int(imm) + Int(jit_read_u32_leb(code, pos))
                    if off % width == 0 and off // width < 4096:
                        self.guard_reads(e, _XZR, UInt32(off + width))
                        var reg = self.push(e, kind >= 2)
                        var load: Array[UInt32, 4] = [0xB9400000, 0xF9400000, 0xBD400000, 0xFD400000]
                        e.emit(load[kind] | (UInt32(off // width) << 10) | (_R27 << 5) | reg)
                        pc = pos
                        depth += 1
                        return True
                elif pos < len(code) and code[pos] == 0xFD:
                    var fd_pos = pos + 1
                    var fd_sub = Int(jit_read_u32_leb(code, fd_pos))
                    if fd_sub == 0:  # constant-address v128.load!
                        _ = jit_read_u32_leb(code, fd_pos)
                        var off = Int(imm) + Int(jit_read_u32_leb(code, fd_pos))
                        if off % 16 == 0 and off // 16 < 4096:
                            self.guard_reads(e, _XZR, UInt32(off + 16))
                            var pre_fd = fd_pos
                            var dst = self.v128_result(e, code, fd_pos, depth, v128_depths, allow_fuel_span=True)
                            if pre_fd < fd_pos:
                                _debit(e, self.fuel.cost[pre_fd], self.exhausted)
                            e.ldr_q_uoff(dst, _R27, UInt32(off // 16))
                            pc = fd_pos
                            return True
                elif pos < len(code) and code[pos] == 0x21:
                    pos += 1
                    var dest = Int(jit_read_u32_leb(code, pos))
                    if (dest < len(self.pinned) and self.pinned[dest] != 0
                            and self.kinds[dest] == WASM_VT_I32):
                        e.mov_imm32(self.pinned[dest], imm)
                        pc = pos
                        return True
            if op == 0x43:
                var bits = jit_read_u32_le(code, pc)
                if (
                    bits == 0
                    and pc < len(code)
                    and code[pc] >= 0x5B
                    and code[pc] <= 0x60
                    and self.fuel.cost[pc] == 0
                ):
                    var cmp_op = code[pc]
                    pc += 1
                    var lhs = self.pop(e, True, 0)
                    e.fcmp_zero(False, lhs)
                    var cc = _float_condition(Int(cmp_op) - 0x5B)
                    if pc < len(code) and code[pc] == 0x45 and self.fuel.cost[pc] == 0:
                        cc ^= 1
                        pc += 1
                    self.finish_compare(e, code, pc, cc)
                    return True
                var dst = self.push(e, True)
                depth += 1
                if bits == 0:
                    e.fmov_s_from_w(dst, _XZR)
                else:
                    e.mov_imm32(_R0, bits)
                    e.fmov_s_from_w(dst, _R0)
                return True
            if op == 0x44:
                var bits = jit_read_u64_le(code, pc)
                if (
                    bits == 0
                    and pc < len(code)
                    and code[pc] >= 0x61
                    and code[pc] <= 0x66
                    and self.fuel.cost[pc] == 0
                ):
                    var cmp_op = code[pc]
                    pc += 1
                    var lhs = self.pop(e, True, 0)
                    e.fcmp_zero(True, lhs)
                    var cc = _float_condition(Int(cmp_op) - 0x61)
                    if pc < len(code) and code[pc] == 0x45 and self.fuel.cost[pc] == 0:
                        cc ^= 1
                        pc += 1
                    self.finish_compare(e, code, pc, cc)
                    return True
                var dst = self.push(e, True)
                depth += 1
                for i in range(len(self.literals)):
                    if self.literals[i] == bits:
                        self.source[self.count - 1] = UInt32(23 - i)
                        return True
                if bits == 0:
                    e.fmov_d_from_x(dst, _XZR)
                else:
                    e.mov_imm64(_R0, bits)
                    e.fmov_d_from_x(dst, _R0)
                return True
            var dst = self.push(e, False)
            depth += 1
            if op == 0x41:
                e.mov_imm32(dst, UInt32(jit_read_i32_leb(code, pc)))
            else:
                e.mov_imm64(dst, UInt64(jit_read_i64_leb(code, pc)))
        elif op >= 0x45 and op <= 0x66:
            self.compare(e, code, pc, op, depth)
        elif (op >= 0x6A and op <= 0x6C) or (op >= 0x7C and op <= 0x7E):
            var rhs = self.pop(e, False, _R1)
            var lhs = self.pop(e, False, _R0)
            var dst = self.push(e, False)
            depth -= 1
            if op == 0x6A:
                e.add_w(dst, lhs, rhs)
            elif op == 0x6B:
                e.sub_w(dst, lhs, rhs)
            elif op == 0x6C:
                e.mul_w(dst, lhs, rhs)
            elif op == 0x7C:
                e.add_x(dst, lhs, rhs)
            elif op == 0x7D:
                e.sub_x(dst, lhs, rhs)
            else:
                e.mul_x(dst, lhs, rhs)
        elif (op >= 0x8B and op <= 0x97) or (op >= 0x99 and op <= 0xA5):
            var wide = op >= 0x99
            var index = Int(op) - (0x99 if wide else 0x8B)
            if index < 7:
                # abs, neg, ceil, floor, trunc, nearest, sqrt
                var unary: Array[UInt32, 7] = [
                    0x1E20C000, 0x1E214000, 0x1E24C000, 0x1E254000,
                    0x1E25C000, 0x1E244000, 0x1E21C000,
                ]
                var src = self.pop(e, True, 0)
                var dst = self.fp_result(e, code, pc, depth)
                e.fp_un(unary[index], wide, dst, src)
            else:
                # add, sub, mul, div, min, max
                var binary: Array[UInt32, 6] = [
                    0x1E202800, 0x1E203800, 0x1E200800, 0x1E201800, 0x1E205800, 0x1E204800,
                ]
                var rhs = self.pop(e, True, 1)
                var lhs = self.pop(e, True, 0)
                var dst = self.fp_result(e, code, pc, depth)
                depth -= 1
                e.fp_bin(binary[index - 7], wide, dst, lhs, rhs)
        else:
            return False
        return True


def _func_uses_v128(mod: WasmJitModuleInput, fi: Int) -> Bool:
    ref f = mod.functions[fi]
    ref sig = mod.types[f.type_idx]
    for t in sig.params:
        if t == WASM_VT_V128:
            return True
    for t in sig.results:
        if t == WASM_VT_V128:
            return True
    for t in f.local_types:
        if t == WASM_VT_V128:
            return True
    var pc = 0
    ref code = f.code
    while pc < len(code):
        var op = code[pc]
        pc += 1
        if op == 0xFD:
            return True
        skip_immediate(code, pc, op)
    return False


def _can_schedule(mod: WasmJitModuleInput, fi: Int) -> Bool:
    """Leaf scalar & v128 SIMD functions qualify for the register-resident scheduled lowering.

    Reference, multi-value typed block, call/tail-call, global and multi-result functions
    stay on the general lowering. Both paths share validation and exact fuel checks.
    """
    ref f = mod.functions[fi]
    if f.type_idx < 0 or f.type_idx >= len(mod.types) or not len(f.code):
        return False
    ref sig = mod.types[f.type_idx]
    if len(sig.results) > 1 or len(sig.params) + len(f.local_types) > JIT_MAX_LOCALS:
        return False
    for t in sig.params:
        if not jit_is_supported_valtype(t):
            return False
    for t in sig.results:
        if not jit_is_supported_valtype(t):
            return False
    for t in f.local_types:
        if not jit_is_supported_valtype(t):
            return False
    ref code = f.code
    var pc = 0
    while pc < len(code):
        var op = code[pc]
        pc += 1
        if op >= 0x02 and op <= 0x04:
            if pc >= len(code) or (code[pc] != 0x40 and not jit_is_supported_valtype(code[pc])):
                return False
        elif op >= 0x10 and op <= 0x13 or op >= 0x23 and op <= 0x26 or op >= 0xD0:
            if op == 0xFC:
                if pc >= len(code) or code[pc] > 7:
                    return False
            elif op == 0xFD:
                pass
            else:
                return False
        skip_immediate(code, pc, op)
    return True


def _compile_arm64_func(
    mut e: Arm64Emitter, mod: WasmJitModuleInput, local_fidx: Int,
    trap_exit_word: Int, load_trap_word: Int, mut budget: JitStackBudget,
    mut call_patches: List[Tuple[Int, Int]],
) -> Bool:
    ref fb = mod.functions[local_fidx]
    var costs = List[Tuple[Int, Int]]()
    if _can_schedule(mod, local_fidx):
        var has_v128 = _func_uses_v128(mod, local_fidx)
        var n = len(mod.types[fb.type_idx].params) + len(fb.local_types)
        var folded = List[UInt8]() if has_v128 else fold_loop_addresses(fb.code, n, costs)
        var saved = len(call_patches)
        if len(folded):
            if _emit_arm64_func(e, mod, local_fidx, trap_exit_word, load_trap_word, budget, call_patches, folded, costs, True):
                return True
        elif _emit_arm64_func(e, mod, local_fidx, trap_exit_word, load_trap_word, budget, call_patches, fb.code, costs, True):
            return True
        while len(call_patches) > saved:
            _ = call_patches.pop()
        costs.clear()
    return _emit_arm64_func(e, mod, local_fidx, trap_exit_word, load_trap_word, budget, call_patches, fb.code, costs, False)


def _emit_arm64_func(
    mut e: Arm64Emitter,
    mod: WasmJitModuleInput,
    local_fidx: Int,
    trap_exit_word: Int,
    load_trap_word: Int,
    mut budget: JitStackBudget,
    mut call_patches: List[Tuple[Int, Int]],
    code: List[UInt8],
    costs: List[Tuple[Int, Int]],
    scheduled: Bool,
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

    var has_v128 = False
    for li in range(n_locals):
        if all_local_types[li] == WASM_VT_V128:
            has_v128 = True
            break
    if not has_v128:
        for ri in range(n_results_vals):
            if ft.results[ri] == WASM_VT_V128:
                has_v128 = True
                break
    if not has_v128 and scheduled:
        var spc = 0
        while spc < len(code):
            var sop = code[spc]
            spc += 1
            if sop == 0xFD:
                has_v128 = True
                break
            skip_immediate(code, spc, sop)

    var regs = _Arm64Registers(ft.params, fb.local_types, code, costs, scheduled, has_v128)
    regs.oob = load_trap_word

    # Tier-2/3 Hot-Local Register Allocation:
    # - Scheduled leaf functions: up to 10 GPRs (`x5..x8, x10..x11, x14..x17`) + up to 21 NEON/FP
    #   locals (`v16..v23`, `v3..v15`) via `_Arm64Registers`, zero frame bytes when all locals are pinned.
    # - Unscheduled leaf functions (`!has_calls`, `n_locals <= 32`): pin up to 7 GPRs
    #   (`x19, x5, x6, x7, x8, x10, x11`) AND up to 12 `v128` locals in caller-saved `v16..v27`!
    # - Non-leaf functions: pin scalar local 0 in `x19` + use `x5..x8` basic-block write-through cache.
    var has_calls = not scheduled and _arm64_func_has_calls(code)
    var pin_regs = List[Int](length=n_locals, fill=-1)
    var v128_pin_regs = List[Int](length=n_locals, fill=-1)
    if not scheduled and n_locals <= 32:
        if n_locals >= 1 and all_local_types[0] != WASM_VT_V128:
            pin_regs[0] = Int(_R19)
        if not has_calls:
            var leaf_regs: Array[Int, 6] = [Int(_R5), Int(_R6), Int(_R7), Int(_R8), Int(_R10), Int(_R11)]
            var next_leaf = 0
            var next_v128 = 0
            for li in range(n_locals):
                if all_local_types[li] == WASM_VT_V128:
                    if next_v128 < 12:
                        v128_pin_regs[li] = 16 + next_v128
                        next_v128 += 1
                elif pin_regs[li] < 0 and next_leaf < 6:
                    pin_regs[li] = leaf_regs[next_leaf]
                    next_leaf += 1

    # Compute stack frame offsets for unpinned locals (1 slot = 8B for scalars, 2 slots = 16B for v128)
    var local_offsets = List[Int](length=n_locals, fill=0)
    var unpinned_slots = 0
    if scheduled:
        var any_unpinned = False
        for li in range(n_locals):
            if regs.pinned[li] == 0:
                any_unpinned = True
                break
        if any_unpinned:
            if not has_v128:
                # Preserve direct `idx * 8` addressing for `arm64_neon.mojo` aligned pair loads
                for li in range(n_locals):
                    local_offsets[li] = li * 8
                    regs.offsets[li] = li * 8
                unpinned_slots = n_locals
            else:
                for li in range(n_locals):
                    if regs.pinned[li] == 0:
                        local_offsets[li] = unpinned_slots * 8
                        regs.offsets[li] = unpinned_slots * 8
                        unpinned_slots += jit_valtype_slots(all_local_types[li])
    else:
        for li in range(n_locals):
            if pin_regs[li] < 0 and v128_pin_regs[li] < 0:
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

    var p_body = e.b(0)
    regs.exhausted = e.pc()
    e.mov_x(_R25, _XZR)
    _emit_trap(e, WASM_TRAP_OUT_OF_FUEL, trap_exit_word)
    e.patch_b_or_bl(p_body, e.pc())

    # Allocate 16-byte aligned local frame on hardware SP; pin base in x23
    var frame_bytes = ((unpinned_slots * 8 + 15) // 16) * 16
    if frame_bytes > 0:
        if frame_bytes < 4096:
            e.sub_x_imm(_SP, _SP, UInt32(frame_bytes))
        else:
            e.mov_imm32(_R13, UInt32(frame_bytes))
            e.sub_sp_reg(_R13)
        e.mov_sp_to_x(_R23)

    var neon: NeonPlan
    if scheduled:
        if has_v128:
            neon = NeonPlan(List[UInt8](), regs.kinds, regs.pinned)
        else:
            neon = NeonPlan(code, regs.kinds, regs.pinned)
            regs.schedule.plan(code, regs.kinds, regs.pinned, regs.literals, neon, True)
        if regs.loop_limit != 0:
            e.mov_imm32(_R17, regs.loop_limit)
        if regs.spare_limit and regs.schedule.loop_width != 0:
            e.sub_x_imm(_R16, _R26, regs.schedule.loop_width)
        for i in range(len(regs.literals)):
            e.mov_imm64(_R0, regs.literals[i])
            e.fmov_d_from_x(UInt32(23 - i), _R0)
        # Pop parameters from vstack in reverse order into locals[0..n_params-1]
        for pi in range(n_params - 1, -1, -1):
            if all_local_types[pi] == WASM_VT_V128:
                regs.init_local_v128_param(e, pi)
            else:
                _emit_pop_x(e, _R9)
                regs.init_local(e, pi, _R9)
        if n_locals > n_params:
            var zero = required_zeroes(code, n_locals)
            for li in range(n_params, n_locals):
                if zero[li]:
                    if all_local_types[li] == WASM_VT_V128:
                        regs.init_local_v128_zero(e, li)
                    else:
                        regs.init_local(e, li, _XZR)

    else:
        neon = NeonPlan(List[UInt8](), regs.kinds, regs.pinned)
        # Pop parameters from vstack in reverse order into pinned regs or local frame
        for pi in range(n_params - 1, -1, -1):
            if all_local_types[pi] == WASM_VT_V128:
                if v128_pin_regs[pi] >= 0:
                    _emit_pop_q(e, UInt32(v128_pin_regs[pi]))
                else:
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
                if v128_pin_regs[li] >= 0:
                    e.movi_v16b_zero(UInt32(v128_pin_regs[li]))
                else:
                    e.str_x(_XZR, _R23, local_offsets[li])
                    e.str_x(_XZR, _R23, local_offsets[li] + 8)
            elif pin_regs[li] >= 0:
                e.movz_x(UInt32(pin_regs[li]), 0, 0)
            else:
                e.str_x(_XZR, _R23, local_offsets[li])

    # 2. Single-pass structured Wasm bytecode -> ARM64 codegen
    var ctrl = List[_Arm64CtrlBlock](capacity=16)
    var next_ctrl_id = 1
    ctrl.append(_Arm64CtrlBlock(_CTRL_FUNC, 0, n_results, 0, saved_pc, -1, 0))
    var lcache = _Arm64LocalCache(enabled=has_calls)
    var v128_depths = List[Int]()
    var depth = 0
    var max_depth = 0
    var max_retained = 0
    var pc = 0
    var clen = len(code)
    var ok = True
    var n_imports = len(mod.import_type_indices)

    while pc < clen and ok:
        var op = code[pc]
        pc += 1
        var top_idx = len(ctrl) - 1
        var is_dead = ctrl[top_idx].unreachable
        if not is_dead:
            if regs.fuel.cost[pc - 1] > 0:
                if regs.branch_cc >= 0:
                    ok = False
                    break
                _debit(e, regs.fuel.cost[pc - 1], regs.exhausted)
            if scheduled:
                if ((op == 0x20 and regs.lower_region(e, code, pc, depth))
                        or (op == 0x20 and regs.lower_pair(e, neon, code, pc, depth))
                        or regs.lower(e, code, pc, op, depth, trap_exit_word, v128_depths)):
                    max_depth = max(max_depth, depth)
                    continue
                if op != 0x04 and op != 0x0D:
                    regs.flush(e)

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
                    depth -= 1
                    _arm64_trim_v128_depths(v128_depths, depth)
                var base_depth = depth - param_arity if not is_dead else depth
                if not is_dead and base_depth < 0:
                    ok = False
                    break
                if (
                    scheduled
                    and not is_dead
                    and param_arity == 0
                    and result_arity == 0
                    and regs.try_outline_cold_if(e, code, pc, depth, ctrl, n_results, max_depth)
                ):
                    continue
                var b_else = -1
                if not is_dead:
                    b_else = regs.branch_false(e)
                var cid = next_ctrl_id
                next_ctrl_id += 1
                var blk = _Arm64CtrlBlock(_CTRL_IF, param_arity, result_arity, base_depth, e.pc(), bt_pc, cid)
                blk.else_patch_idx = b_else
                blk.unreachable = is_dead
                ctrl.append(blk^)
            elif op == 0x03:  # loop
                var base_depth = depth - param_arity if not is_dead else depth
                if not is_dead and base_depth < 0:
                    ok = False
                    break
                if scheduled:
                    # The backedge skips invariant packs but pays for the next body.
                    neon.enter_loop(e.words, bt_pc - 1, not is_dead)
                    regs.schedule.enter_loop(e.words, bt_pc - 1, not is_dead)
                    if not is_dead and param_arity == 0 and result_arity == 0 and depth == 0 and regs.count == 0:
                        regs.try_emit_unrolled_i32_loop(e, code, pc)
                var loop_start = e.pc()
                var cid = next_ctrl_id
                next_ctrl_id += 1
                var blk = _Arm64CtrlBlock(_CTRL_LOOP, param_arity, result_arity, base_depth, loop_start, bt_pc, cid)
                blk.unreachable = is_dead
                ctrl.append(blk^)
            else:  # block
                var base_depth = depth - param_arity if not is_dead else depth
                if not is_dead and base_depth < 0:
                    ok = False
                    break
                var cid = next_ctrl_id
                next_ctrl_id += 1
                var blk = _Arm64CtrlBlock(_CTRL_BLOCK, param_arity, result_arity, base_depth, e.pc(), bt_pc, cid)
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
                var has_cold_br = False
                for ci in range(len(regs.cold_exits)):
                    if regs.cold_exits[ci].br_ctrl_id == blk.ctrl_id and not regs.cold_exits[ci].br_is_loop:
                        regs.cold_exits[ci].br_target_word = end_pc
                        has_cold_br = True
                if not blk.unreachable or len(blk.end_patches) > 0 or has_cold_br:
                    _emit_return_epilogue(e, frame_bytes, n_results, n_results)
                break
            if blk.else_patch_idx >= 0:
                e.patch_cond_or_cbz(blk.else_patch_idx, e.pc())
            var end_pc = e.pc()
            for pi in range(len(blk.end_patches)):
                var patch = blk.end_patches[pi]
                if (e.words[patch] & 0xFF000010) == 0x54000000:
                    e.patch_cond_or_cbz(patch, end_pc)
                else:
                    e.patch_b_or_bl(patch, end_pc)
            for ci in range(len(regs.cold_exits)):
                if regs.cold_exits[ci].br_ctrl_id == blk.ctrl_id and not regs.cold_exits[ci].br_is_loop:
                    regs.cold_exits[ci].br_target_word = end_pc
            depth = blk.stack_depth + blk.result_arity
            _arm64_record_block_results(v128_depths, mod, code, blk.bt_pc, blk.stack_depth)
            if depth > max_depth:
                max_depth = depth
            continue

        # Skip unreachable dead-code immediates cleanly
        if is_dead:
            skip_immediate(code, pc, op)
            continue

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
            depth -= 1
            _arm64_trim_v128_depths(v128_depths, depth)
            if (
                regs.branch_cc >= 0 and ctrl[ti].kind == _CTRL_LOOP
                and depth == ctrl[ti].stack_depth
                and e.pc() + regs.count - ctrl[ti].start_word <= 262144
            ):
                regs.flush(e)
                _ = e.b_cond(UInt32(regs.branch_cc), ctrl[ti].start_word - e.pc())
                regs.branch_cc = -1
                continue
            # Short functions can skip the inverted condition and long B.
            # Keep the long form for large bodies and nontrivial stack unwinds.
            if (regs.branch_cc >= 0 and ctrl[ti].kind == _CTRL_BLOCK and clen <= 2048
                    and depth == ctrl[ti].stack_depth and ctrl[ti].result_arity == 0):
                regs.flush(e)
                ctrl[ti].end_patches.append(e.b_cond(UInt32(regs.branch_cc)))
                regs.branch_cc = -1
                continue
            var p_skip = regs.branch_false(e)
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
            max_retained = max(max_retained, call_base)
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
            max_retained = max(max_retained, call_base)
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
                if v128_pin_regs[idx] >= 0:
                    _emit_push_q(e, UInt32(v128_pin_regs[idx]))
                else:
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
                if v128_pin_regs[idx] >= 0:
                    _emit_pop_q(e, UInt32(v128_pin_regs[idx]))
                else:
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
                if v128_pin_regs[idx] >= 0:
                    e.ldur_q(UInt32(v128_pin_regs[idx]), _R24, -16)
                else:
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

    if scheduled and ok:
        # A skipped consumer must never observe half a forwarded lane pair.
        ok = (
            not regs.schedule.missing_link()
            and regs.emit_failures(e)
            and regs.emit_cold_exits(e, code, frame_bytes, n_results, trap_exit_word)
        )
    if not ok or e.overflow or len(ctrl) != 0:
        while len(e.words) > saved_pc:
            _ = e.words.pop()
        e.overflow = prev_overflow
        return False
    e.overflow = prev_overflow
    budget.account(max_retained, param_slots, max_depth)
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
    # Preserve the low halves of v8..v15 per AAPCS64. Trap unwinding
    # restores the same entry SP and uses the same epilogue as normal returns.
    for r in range(8, 16, 2):
        e.emit(UInt32(0x6DBF0000) | (UInt32(r + 1) << 10) | (UInt32(31) << 5) | UInt32(r))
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
    for r in range(14, 7, -2):
        e.emit(UInt32(0x6CC10000) | (UInt32(r + 1) << 10) | (UInt32(31) << 5) | UInt32(r))
    e.ret()

    # Shared cold target keeps successful checked loads on the fall-through path.
    var load_trap_word = e.pc()
    _emit_trap(e, WASM_TRAP_MEMORY_OOB, trap_exit_word)

    # 3. Compile every defined Wasm function (per-function fallback on unsupported opcodes)
    out.func_entry_offsets = List[Int](length=n_defs, fill=-1)
    var call_patches = List[Tuple[Int, Int]]()
    for fi in range(n_defs):
        var fn_word = e.pc()
        var pre_patches = len(call_patches)
        if _compile_arm64_func(e, mod, fi, trap_exit_word, load_trap_word, out.stack_budget, call_patches):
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
    from flint.wasm_jit.arm64_leaf import add_leaf_entries
    add_leaf_entries(out, mod)
    return out^
