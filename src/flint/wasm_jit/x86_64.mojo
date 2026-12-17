"""Pure-Mojo 1.2 Native x86_64 (AMD64) WebAssembly 2.0 JIT Compiler (`flint.wasm_jit.x86_64`).

Architecture inspired by `cleverlang/clever-wasm` (Apache License v2.0 with LLVM Exceptions):
  - Zero C/C++ wrappers; emits raw System V AMD64 machine code directly into a Pure-Mojo
    `List[UInt8]`, then seals into strict W^X (`PROT_READ|PROT_EXEC`) memory via `WasmJitCompiledModule`.
  - Exact 64-bit widened linear memory bounds checks (`u64(base) + u64(offset) + width <= mem_size`)
    eliminating 32-bit wraparound attacks (`0xFFFFFFF0 + 16`).
  - Callee-saved register pinning (`r15=ctx`, `r14=mem_base`, `r13=mem_size`, `r12=fuel`,
    `rbx=vstack_sp`, `rbp=locals_base`), zero-overhead `entry_sp` trap unwind, checked div/rem
    (preventing x86 `#DE` on `INT_MIN / -1` and `INT_MIN % -1`), IEEE-754 SSE2/SSE4.1 math,
    Wasm 2.0 sign-extension, saturating `trunc_sat`, bulk memory, `call_indirect`, and live
    host-import C-ABI callbacks back into `ModSandboxVm`.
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
# x86_64 Register & Condition Constants
# ---------------------------------------------------------------------------

comptime _RAX: UInt8 = 0
comptime _RCX: UInt8 = 1
comptime _RDX: UInt8 = 2
comptime _RBX: UInt8 = 3  # Pinned: vstack_sp
comptime _RSP: UInt8 = 4
comptime _RBP: UInt8 = 5  # Pinned: locals_base (saved per function)
comptime _RSI: UInt8 = 6
comptime _RDI: UInt8 = 7
comptime _R8: UInt8 = 8
comptime _R9: UInt8 = 9
comptime _R10: UInt8 = 10
comptime _R11: UInt8 = 11
comptime _R12: UInt8 = 12  # Pinned: fuel
comptime _R13: UInt8 = 13  # Pinned: mem_size
comptime _R14: UInt8 = 14  # Pinned: mem_base
comptime _R15: UInt8 = 15  # Pinned: ctx_addr

# Condition codes for Jcc / SETcc / CMOVcc (low 4 bits of 0x80+cc / 0x90+cc / 0x40+cc)
comptime _CC_B: UInt8 = 0x2    # unsigned < (CF=1)
comptime _CC_AE: UInt8 = 0x3   # unsigned >= (CF=0)
comptime _CC_E: UInt8 = 0x4    # == (ZF=1)
comptime _CC_NE: UInt8 = 0x5   # != (ZF=0)
comptime _CC_BE: UInt8 = 0x6   # unsigned <= (CF=1 or ZF=1)
comptime _CC_A: UInt8 = 0x7    # unsigned > (CF=0 and ZF=0)
comptime _CC_P: UInt8 = 0xA    # parity / unordered NaN (PF=1)
comptime _CC_NP: UInt8 = 0xB   # not parity / ordered (PF=0)
comptime _CC_L: UInt8 = 0xC    # signed <
comptime _CC_GE: UInt8 = 0xD   # signed >=
comptime _CC_LE: UInt8 = 0xE   # signed <=
comptime _CC_G: UInt8 = 0xF    # signed >


# ---------------------------------------------------------------------------
# Pure-Mojo x86_64 Instruction Encoder
# ---------------------------------------------------------------------------

struct X86_64Emitter(Copyable, Movable):
    """Minimal, self-contained Pure-Mojo x86_64 (System V AMD64) machine code emitter."""
    var bytes: List[UInt8]

    def __init__(out self, capacity: Int = 512):
        self.bytes = List[UInt8](capacity=capacity)

    def pc(self) -> Int:
        return len(self.bytes)

    def b(mut self, v: UInt8):
        self.bytes.append(v)

    def u32(mut self, v: UInt32):
        self.bytes.append(UInt8(v & 0xFF))
        self.bytes.append(UInt8((v >> 8) & 0xFF))
        self.bytes.append(UInt8((v >> 16) & 0xFF))
        self.bytes.append(UInt8((v >> 24) & 0xFF))

    def i32(mut self, v: Int):
        self.u32(UInt32(Int32(v)))

    def u64(mut self, v: UInt64):
        self.u32(UInt32(v & 0xFFFFFFFF))
        self.u32(UInt32((v >> 32) & 0xFFFFFFFF))

    def patch_rel32(mut self, disp_offset: Int, target_pc: Int):
        var rel = target_pc - (disp_offset + 4)
        var u = UInt32(Int32(rel))
        self.bytes[disp_offset] = UInt8(u & 0xFF)
        self.bytes[disp_offset + 1] = UInt8((u >> 8) & 0xFF)
        self.bytes[disp_offset + 2] = UInt8((u >> 16) & 0xFF)
        self.bytes[disp_offset + 3] = UInt8((u >> 24) & 0xFF)

    def _rex(mut self, w: Bool, reg: UInt8, idx: UInt8, rm: UInt8):
        var v: UInt8 = 0x40
        if w:
            v |= 0x08
        if reg >= 8:
            v |= 0x04
        if idx >= 8:
            v |= 0x02
        if rm >= 8:
            v |= 0x01
        if v != 0x40:
            self.b(v)

    def _rex_force(mut self, w: Bool, reg: UInt8, idx: UInt8, rm: UInt8):
        var v: UInt8 = 0x40
        if w:
            v |= 0x08
        if reg >= 8:
            v |= 0x04
        if idx >= 8:
            v |= 0x02
        if rm >= 8:
            v |= 0x01
        self.b(v)

    def _modrm_reg(mut self, reg: UInt8, rm: UInt8):
        self.b(0xC0 | ((reg & 7) << 3) | (rm & 7))

    def _modrm_mem(mut self, reg: UInt8, base: UInt8, disp: Int):
        var b3 = base & 7
        var r3 = (reg & 7) << 3
        if disp == 0 and b3 != 5:
            self.b(r3 | b3)
            if b3 == 4:
                self.b(0x24)  # SIB for RSP/R12 base
        elif disp >= -128 and disp <= 127:
            self.b(0x40 | r3 | b3)
            if b3 == 4:
                self.b(0x24)
            self.b(UInt8(Int8(disp)))
        else:
            self.b(0x80 | r3 | b3)
            if b3 == 4:
                self.b(0x24)
            self.i32(disp)

    def _modrm_sib_scaled8(mut self, reg: UInt8, base: UInt8, index: UInt8):
        """Encodes `[base + index*8]` (index must not be RSP)."""
        var b3 = base & 7
        var i3 = index & 7
        var r3 = (reg & 7) << 3
        if b3 == 5:
            self.b(0x40 | r3 | 4)
            self.b(0xC0 | (i3 << 3) | b3)
            self.b(0)
        else:
            self.b(r3 | 4)
            self.b(0xC0 | (i3 << 3) | b3)

    # --- Stack & Control ---
    def push(mut self, r: UInt8):
        if r >= 8:
            self.b(0x41)
        self.b(0x50 + (r & 7))

    def pop(mut self, r: UInt8):
        if r >= 8:
            self.b(0x41)
        self.b(0x58 + (r & 7))

    def ret(mut self):
        self.b(0xC3)

    def jmp_rel32(mut self) -> Int:
        self.b(0xE9)
        var off = self.pc()
        self.i32(0)
        return off

    def jmp_to(mut self, target_pc: Int):
        var off = self.jmp_rel32()
        self.patch_rel32(off, target_pc)

    def jcc_rel32(mut self, cc: UInt8) -> Int:
        self.b(0x0F)
        self.b(0x80 | (cc & 0xF))
        var off = self.pc()
        self.i32(0)
        return off

    def call_rel32(mut self) -> Int:
        self.b(0xE8)
        var off = self.pc()
        self.i32(0)
        return off

    def call_reg(mut self, r: UInt8):
        self._rex(False, 0, 0, r)
        self.b(0xFF)
        self._modrm_reg(2, r)

    def jmp_reg(mut self, r: UInt8):
        self._rex(False, 0, 0, r)
        self.b(0xFF)
        self._modrm_reg(4, r)

    # --- Moves & Loads/Stores ---
    def mov_rr64(mut self, dst: UInt8, src: UInt8):
        self._rex(True, src, 0, dst)
        self.b(0x89)
        self._modrm_reg(src, dst)

    def mov_rr32(mut self, dst: UInt8, src: UInt8):
        """32-bit move (also zero-extends `dst` to 64 bits)."""
        self._rex(False, src, 0, dst)
        self.b(0x89)
        self._modrm_reg(src, dst)

    def mov_ri32(mut self, dst: UInt8, val: UInt32):
        self._rex(False, 0, 0, dst)
        self.b(0xB8 + (dst & 7))
        self.u32(val)

    def mov_ri64(mut self, dst: UInt8, val: UInt64):
        if val <= UInt64(0xFFFFFFFF):
            self.mov_ri32(dst, UInt32(val))
            return
        self._rex(True, 0, 0, dst)
        self.b(0xB8 + (dst & 7))
        self.u64(val)

    def mov_rm64(mut self, dst: UInt8, base: UInt8, disp: Int = 0):
        self._rex(True, dst, 0, base)
        self.b(0x8B)
        self._modrm_mem(dst, base, disp)

    def mov_rm32(mut self, dst: UInt8, base: UInt8, disp: Int = 0):
        self._rex(False, dst, 0, base)
        self.b(0x8B)
        self._modrm_mem(dst, base, disp)

    def mov_rm64_sib8(mut self, dst: UInt8, base: UInt8, index: UInt8):
        self._rex(True, dst, index, base)
        self.b(0x8B)
        self._modrm_sib_scaled8(dst, base, index)

    def mov_mr64(mut self, base: UInt8, disp: Int, src: UInt8):
        self._rex(True, src, 0, base)
        self.b(0x89)
        self._modrm_mem(src, base, disp)

    def mov_mr32(mut self, base: UInt8, disp: Int, src: UInt8):
        self._rex(False, src, 0, base)
        self.b(0x89)
        self._modrm_mem(src, base, disp)

    def mov_mr16(mut self, base: UInt8, disp: Int, src: UInt8):
        self.b(0x66)
        self._rex(False, src, 0, base)
        self.b(0x89)
        self._modrm_mem(src, base, disp)

    def mov_mr8(mut self, base: UInt8, disp: Int, src: UInt8):
        if src >= 4:
            self._rex_force(False, src, 0, base)
        else:
            self._rex(False, src, 0, base)
        self.b(0x88)
        self._modrm_mem(src, base, disp)

    def movzx_r32_m8(mut self, dst: UInt8, base: UInt8, disp: Int = 0):
        self._rex(False, dst, 0, base)
        self.b(0x0F)
        self.b(0xB6)
        self._modrm_mem(dst, base, disp)

    def movzx_r32_m16(mut self, dst: UInt8, base: UInt8, disp: Int = 0):
        self._rex(False, dst, 0, base)
        self.b(0x0F)
        self.b(0xB7)
        self._modrm_mem(dst, base, disp)

    def movsx_r32_m8(mut self, dst: UInt8, base: UInt8, disp: Int = 0):
        self._rex(False, dst, 0, base)
        self.b(0x0F)
        self.b(0xBE)
        self._modrm_mem(dst, base, disp)

    def movsx_r32_m16(mut self, dst: UInt8, base: UInt8, disp: Int = 0):
        self._rex(False, dst, 0, base)
        self.b(0x0F)
        self.b(0xBF)
        self._modrm_mem(dst, base, disp)

    def movsx_r64_m8(mut self, dst: UInt8, base: UInt8, disp: Int = 0):
        self._rex(True, dst, 0, base)
        self.b(0x0F)
        self.b(0xBE)
        self._modrm_mem(dst, base, disp)

    def movsx_r64_m16(mut self, dst: UInt8, base: UInt8, disp: Int = 0):
        self._rex(True, dst, 0, base)
        self.b(0x0F)
        self.b(0xBF)
        self._modrm_mem(dst, base, disp)

    def movsxd_r64_m32(mut self, dst: UInt8, base: UInt8, disp: Int = 0):
        self._rex(True, dst, 0, base)
        self.b(0x63)
        self._modrm_mem(dst, base, disp)

    def movsx_r32_r8(mut self, dst: UInt8, src: UInt8):
        if src >= 4:
            self._rex_force(False, dst, 0, src)
        else:
            self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(0xBE)
        self._modrm_reg(dst, src)

    def movsx_r32_r16(mut self, dst: UInt8, src: UInt8):
        self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(0xBF)
        self._modrm_reg(dst, src)

    def movsx_r64_r8(mut self, dst: UInt8, src: UInt8):
        self._rex(True, dst, 0, src)
        self.b(0x0F)
        self.b(0xBE)
        self._modrm_reg(dst, src)

    def movsx_r64_r16(mut self, dst: UInt8, src: UInt8):
        self._rex(True, dst, 0, src)
        self.b(0x0F)
        self.b(0xBF)
        self._modrm_reg(dst, src)

    def movsxd_r64_r32(mut self, dst: UInt8, src: UInt8):
        self._rex(True, dst, 0, src)
        self.b(0x63)
        self._modrm_reg(dst, src)

    def lea_disp(mut self, dst: UInt8, base: UInt8, disp: Int):
        self._rex(True, dst, 0, base)
        self.b(0x8D)
        self._modrm_mem(dst, base, disp)

    def lea_rip_rel32(mut self, dst: UInt8) -> Int:
        """Emits `lea r64, [rip + disp32]` and returns the byte offset of `disp32` for `patch_rel32`."""
        self._rex(True, dst, 0, 0)
        self.b(0x8D)
        self.b(((dst & 7) << 3) | 5)
        var off = self.pc()
        self.i32(0)
        return off

    def movsxd_r64_m32_sib4(mut self, dst: UInt8, base: UInt8, index: UInt8):
        """Emits `movsxd dst, dword ptr [base + index*4]` (index must not be RSP)."""
        self._rex(True, dst, index, base)
        self.b(0x63)
        var b3 = base & 7
        var i3 = index & 7
        var r3 = (dst & 7) << 3
        if b3 == 5:
            self.b(0x40 | r3 | 4)
            self.b(0x80 | (i3 << 3) | b3)
            self.b(0)
        else:
            self.b(r3 | 4)
            self.b(0x80 | (i3 << 3) | b3)

    # --- Integer ALU ---
    def alu_rr(mut self, w: Bool, op: UInt8, dst: UInt8, src: UInt8):
        self._rex(w, src, 0, dst)
        self.b(op)
        self._modrm_reg(src, dst)

    def add_rr64(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(True, 0x01, dst, src)

    def sub_rr64(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(True, 0x29, dst, src)

    def and_rr64(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(True, 0x21, dst, src)

    def or_rr64(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(True, 0x09, dst, src)

    def xor_rr64(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(True, 0x31, dst, src)

    def cmp_rr64(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(True, 0x39, dst, src)

    def test_rr64(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(True, 0x85, dst, src)

    def add_rr32(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(False, 0x01, dst, src)

    def sub_rr32(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(False, 0x29, dst, src)

    def and_rr32(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(False, 0x21, dst, src)

    def or_rr32(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(False, 0x09, dst, src)

    def xor_rr32(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(False, 0x31, dst, src)

    def cmp_rr32(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(False, 0x39, dst, src)

    def test_rr32(mut self, dst: UInt8, src: UInt8):
        self.alu_rr(False, 0x85, dst, src)

    def alu_ri(mut self, w: Bool, ext: UInt8, dst: UInt8, val: Int):
        self._rex(w, 0, 0, dst)
        if val >= -128 and val <= 127:
            self.b(0x83)
            self._modrm_reg(ext, dst)
            self.b(UInt8(Int8(val)))
        else:
            self.b(0x81)
            self._modrm_reg(ext, dst)
            self.i32(val)

    def add_ri64(mut self, dst: UInt8, val: Int):
        self.alu_ri(True, 0, dst, val)

    def sub_ri64(mut self, dst: UInt8, val: Int):
        self.alu_ri(True, 5, dst, val)

    def add_ri32(mut self, dst: UInt8, val: Int):
        self.alu_ri(False, 0, dst, val)

    def sub_ri32(mut self, dst: UInt8, val: Int):
        self.alu_ri(False, 5, dst, val)

    def cmp_ri64(mut self, dst: UInt8, val: Int):
        self.alu_ri(True, 7, dst, val)

    def cmp_ri32(mut self, dst: UInt8, val: Int):
        self.alu_ri(False, 7, dst, val)

    def xor_ri32(mut self, dst: UInt8, val: Int):
        self.alu_ri(False, 6, dst, val)

    def xor_ri64(mut self, dst: UInt8, val: Int):
        self.alu_ri(True, 6, dst, val)

    def imul_rr(mut self, w: Bool, dst: UInt8, src: UInt8):
        self._rex(w, dst, 0, src)
        self.b(0x0F)
        self.b(0xAF)
        self._modrm_reg(dst, src)

    def cdq(mut self):
        self.b(0x99)

    def cqo(mut self):
        self.b(0x48)
        self.b(0x99)

    def idiv(mut self, w: Bool, r: UInt8):
        self._rex(w, 0, 0, r)
        self.b(0xF7)
        self._modrm_reg(7, r)

    def div(mut self, w: Bool, r: UInt8):
        self._rex(w, 0, 0, r)
        self.b(0xF7)
        self._modrm_reg(6, r)

    def shift_cl(mut self, w: Bool, ext: UInt8, dst: UInt8):
        """Shift/rotate `dst` by `CL`: 0=ROL, 1=ROR, 4=SHL, 5=SHR, 7=SAR."""
        self._rex(w, 0, 0, dst)
        self.b(0xD3)
        self._modrm_reg(ext, dst)

    def shift_imm(mut self, w: Bool, ext: UInt8, dst: UInt8, cnt: UInt8):
        self._rex(w, 0, 0, dst)
        self.b(0xC1)
        self._modrm_reg(ext, dst)
        self.b(cnt)

    def bsf(mut self, w: Bool, dst: UInt8, src: UInt8):
        self._rex(w, dst, 0, src)
        self.b(0x0F)
        self.b(0xBC)
        self._modrm_reg(dst, src)

    def bsr(mut self, w: Bool, dst: UInt8, src: UInt8):
        self._rex(w, dst, 0, src)
        self.b(0x0F)
        self.b(0xBD)
        self._modrm_reg(dst, src)

    def setcc(mut self, cc: UInt8, dst: UInt8):
        if dst >= 4:
            self._rex_force(False, 0, 0, dst)
        else:
            self._rex(False, 0, 0, dst)
        self.b(0x0F)
        self.b(0x90 | (cc & 0xF))
        self._modrm_reg(0, dst)

    def movzx_r32_r8(mut self, dst: UInt8, src: UInt8):
        if src >= 4:
            self._rex_force(False, dst, 0, src)
        else:
            self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(0xB6)
        self._modrm_reg(dst, src)

    def cmovcc64(mut self, cc: UInt8, dst: UInt8, src: UInt8):
        self._rex(True, dst, 0, src)
        self.b(0x0F)
        self.b(0x40 | (cc & 0xF))
        self._modrm_reg(dst, src)

    # --- SSE2 / SSE4.1 Floating-Point ---
    def movd_xmm_r32(mut self, xmm: UInt8, gpr: UInt8):
        self.b(0x66)
        self._rex(False, xmm, 0, gpr)
        self.b(0x0F)
        self.b(0x6E)
        self._modrm_reg(xmm, gpr)

    def movd_r32_xmm(mut self, gpr: UInt8, xmm: UInt8):
        self.b(0x66)
        self._rex(False, xmm, 0, gpr)
        self.b(0x0F)
        self.b(0x7E)
        self._modrm_reg(xmm, gpr)

    def movq_xmm_r64(mut self, xmm: UInt8, gpr: UInt8):
        self.b(0x66)
        self._rex(True, xmm, 0, gpr)
        self.b(0x0F)
        self.b(0x6E)
        self._modrm_reg(xmm, gpr)

    def movq_r64_xmm(mut self, gpr: UInt8, xmm: UInt8):
        self.b(0x66)
        self._rex(True, xmm, 0, gpr)
        self.b(0x0F)
        self.b(0x7E)
        self._modrm_reg(xmm, gpr)

    def sse_bin(mut self, is_f64: Bool, op: UInt8, dst: UInt8, src: UInt8):
        """58=add, 5C=sub, 59=mul, 5E=div, 51=sqrt, 5D=min, 5F=max."""
        self.b(UInt8(0xF2) if is_f64 else UInt8(0xF3))
        self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(op)
        self._modrm_reg(dst, src)

    def ucomis(mut self, is_f64: Bool, a: UInt8, b: UInt8):
        if is_f64:
            self.b(0x66)
        self._rex(False, a, 0, b)
        self.b(0x0F)
        self.b(0x2E)
        self._modrm_reg(a, b)

    def rounds(mut self, is_f64: Bool, dst: UInt8, src: UInt8, mode: UInt8):
        """SSE4.1 ROUNDSS/ROUNDSD: mode 0=nearest, 1=floor, 2=ceil, 3=trunc."""
        self.b(0x66)
        self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(0x3A)
        self.b(UInt8(0x0B) if is_f64 else UInt8(0x0A))
        self._modrm_reg(dst, src)
        self.b(mode | 0x08)

    def cvtss2sd(mut self, dst: UInt8, src: UInt8):
        self.b(0xF3)
        self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(0x5A)
        self._modrm_reg(dst, src)

    def cvtsd2ss(mut self, dst: UInt8, src: UInt8):
        self.b(0xF2)
        self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(0x5A)
        self._modrm_reg(dst, src)

    def cvtsi2s(mut self, is_f64: Bool, src_i64: Bool, dst_xmm: UInt8, src_gpr: UInt8):
        self.b(UInt8(0xF2) if is_f64 else UInt8(0xF3))
        self._rex(src_i64, dst_xmm, 0, src_gpr)
        self.b(0x0F)
        self.b(0x2A)
        self._modrm_reg(dst_xmm, src_gpr)

    def cvtts2si(mut self, is_f64: Bool, dst_i64: Bool, dst_gpr: UInt8, src_xmm: UInt8):
        self.b(UInt8(0xF2) if is_f64 else UInt8(0xF3))
        self._rex(dst_i64, dst_gpr, 0, src_xmm)
        self.b(0x0F)
        self.b(0x2C)
        self._modrm_reg(dst_gpr, src_xmm)

    # --- SSE2 / SSE4.1 128-bit Packed SIMD (`v128`) ---
    def movdqu_xm(mut self, xmm: UInt8, base: UInt8, disp: Int = 0):
        self.b(0xF3)
        self._rex(False, xmm, 0, base)
        self.b(0x0F)
        self.b(0x6F)
        self._modrm_mem(xmm, base, disp)

    def movdqu_mx(mut self, base: UInt8, disp: Int, xmm: UInt8):
        self.b(0xF3)
        self._rex(False, xmm, 0, base)
        self.b(0x0F)
        self.b(0x7F)
        self._modrm_mem(xmm, base, disp)

    def movaps_xx(mut self, dst: UInt8, src: UInt8):
        self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(0x28)
        self._modrm_reg(dst, src)

    def pshufd(mut self, dst: UInt8, src: UInt8, imm8: UInt8):
        self.b(0x66)
        self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(0x70)
        self._modrm_reg(dst, src)
        self.b(imm8)

    def pinsrd(mut self, dst_xmm: UInt8, src_gpr: UInt8, lane: UInt8):
        """SSE4.1 `pinsrd xmm, r32, imm8`."""
        self.b(0x66)
        self._rex(False, dst_xmm, 0, src_gpr)
        self.b(0x0F)
        self.b(0x3A)
        self.b(0x22)
        self._modrm_reg(dst_xmm, src_gpr)
        self.b(lane & 3)

    def sse_int_xx(mut self, op: UInt8, dst: UInt8, src: UInt8):
        """0xDB=pand, 0xDF=pandn, 0xEB=por, 0xEF=pxor, 0x76=pcmpeqd, 0xFE=paddd, 0xFA=psubd."""
        self.b(0x66)
        self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(op)
        self._modrm_reg(dst, src)

    def pmulld(mut self, dst: UInt8, src: UInt8):
        """SSE4.1 `pmulld xmm, xmm` (`i32x4.mul`)."""
        self.b(0x66)
        self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(0x38)
        self.b(0x40)
        self._modrm_reg(dst, src)

    def sse_ps_xx(mut self, op: UInt8, dst: UInt8, src: UInt8):
        """Packed f32x4: 51=sqrtps, 54=andps, 56=orps, 57=xorps, 58=addps, 59=mulps, 5C=subps, 5D=minps, 5E=divps, 5F=maxps."""
        self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(op)
        self._modrm_reg(dst, src)

    def cmpps(mut self, dst: UInt8, src: UInt8, imm8: UInt8):
        """SSE `cmpps xmm, xmm, imm8` (3 = unordered/NaN)."""
        self._rex(False, dst, 0, src)
        self.b(0x0F)
        self.b(0xC2)
        self._modrm_reg(dst, src)
        self.b(imm8)


# ---------------------------------------------------------------------------
# Structured Control-Flow Frame Tracking
# ---------------------------------------------------------------------------

comptime _XCTRL_FUNC: UInt8 = 0
comptime _XCTRL_BLOCK: UInt8 = 1
comptime _XCTRL_LOOP: UInt8 = 2
comptime _XCTRL_IF: UInt8 = 3


struct _X64CtrlBlock(Copyable, Movable):
    var kind: UInt8
    var param_arity: Int
    var result_arity: Int
    var stack_depth: Int
    var start_pc: Int
    var else_patch: Int
    var end_patches: List[Int]
    var unreachable: Bool
    var bt_pc: Int

    def __init__(
        out self,
        kind: UInt8,
        param_arity: Int,
        result_arity: Int,
        stack_depth: Int,
        start_pc: Int,
        bt_pc: Int = -1,
    ):
        self.kind = kind
        self.param_arity = param_arity
        self.result_arity = result_arity
        self.stack_depth = stack_depth
        self.start_pc = start_pc
        self.else_patch = -1
        self.end_patches = List[Int]()
        self.unreachable = False
        self.bt_pc = bt_pc

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.param_arity = copy.param_arity
        self.result_arity = copy.result_arity
        self.stack_depth = copy.stack_depth
        self.start_pc = copy.start_pc
        self.else_patch = copy.else_patch
        self.end_patches = copy.end_patches.copy()
        self.unreachable = copy.unreachable
        self.bt_pc = copy.bt_pc


# ---------------------------------------------------------------------------
# Codegen Helpers
# ---------------------------------------------------------------------------

def _xpush(mut e: X86_64Emitter, r: UInt8):
    e.mov_mr64(_RBX, 0, r)
    e.add_ri64(_RBX, 8)


def _xpop(mut e: X86_64Emitter, r: UInt8):
    e.sub_ri64(_RBX, 8)
    e.mov_rm64(r, _RBX, 0)


def _xpush_xmm(mut e: X86_64Emitter, xmm: UInt8):
    e.movdqu_mx(_RBX, 0, xmm)
    e.add_ri64(_RBX, 16)


def _xpop_xmm(mut e: X86_64Emitter, xmm: UInt8):
    e.sub_ri64(_RBX, 16)
    e.movdqu_xm(xmm, _RBX, 0)


def _x64_func_has_calls(code: List[UInt8]) -> Bool:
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


struct _X64LocalCache(Copyable, Movable):
    """Tier-2 basic-block write-through scalar local cache (`rsi`, `rdi`, `r8`) for non-leaf functions.
    Strictly invalidated at every control-flow merge, branch, or call boundary."""
    var enabled: Bool
    var loc0: Int
    var loc1: Int
    var loc2: Int
    var next_slot: Int

    def __init__(out self, enabled: Bool):
        self.enabled = enabled
        self.loc0 = -1
        self.loc1 = -1
        self.loc2 = -1
        self.next_slot = 0

    def __init__(out self, *, copy: Self):
        self.enabled = copy.enabled
        self.loc0 = copy.loc0
        self.loc1 = copy.loc1
        self.loc2 = copy.loc2
        self.next_slot = copy.next_slot

    @always_inline
    def invalidate(mut self):
        self.loc0 = -1
        self.loc1 = -1
        self.loc2 = -1
        self.next_slot = 0

    @always_inline
    def _slot_reg(self, slot: Int) -> UInt8:
        if slot == 0: return _RSI
        if slot == 1: return _RDI
        return _R8

    def _find_slot(self, idx: Int) -> Int:
        if not self.enabled:
            return -1
        if self.loc0 == idx: return 0
        if self.loc1 == idx: return 1
        if self.loc2 == idx: return 2
        return -1

    def _set_slot(mut self, slot: Int, idx: Int):
        if slot == 0: self.loc0 = idx
        elif slot == 1: self.loc1 = idx
        else: self.loc2 = idx

    def read_scalar_reg(
        mut self,
        mut e: X86_64Emitter,
        idx: Int,
        pin_regs: List[Int],
        local_offsets: List[Int],
        fallback_reg: UInt8,
        avoid_reg: UInt8 = _RSP,
    ) -> UInt8:
        var preg = pin_regs[idx]
        if preg >= 0:
            return UInt8(preg)
        var s = self._find_slot(idx)
        if s >= 0:
            return self._slot_reg(s)
        if self.enabled:
            var slot = self.next_slot % 3
            if self._slot_reg(slot) == avoid_reg:
                slot = (slot + 1) % 3
            self.next_slot = (slot + 1) % 3
            var reg = self._slot_reg(slot)
            e.mov_rm64(reg, _RBP, local_offsets[idx])
            self._set_slot(slot, idx)
            return reg
        e.mov_rm64(fallback_reg, _RBP, local_offsets[idx])
        return fallback_reg

    def write_scalar(
        mut self,
        mut e: X86_64Emitter,
        idx: Int,
        src_reg: UInt8,
        pin_regs: List[Int],
        local_offsets: List[Int],
    ):
        var preg = pin_regs[idx]
        if preg >= 0:
            if UInt8(preg) != src_reg:
                e.mov_rr64(UInt8(preg), src_reg)
            return
        e.mov_mr64(_RBP, local_offsets[idx], src_reg)
        if self.enabled:
            var s = self._find_slot(idx)
            if s < 0:
                s = self.next_slot % 3
                self.next_slot = (s + 1) % 3
                self._set_slot(s, idx)
            var creg = self._slot_reg(s)
            if creg != src_reg:
                e.mov_rr64(creg, src_reg)


def _x64_i32_cmp_cc(op: UInt8) -> UInt8:
    if op == 0x46: return _CC_E
    if op == 0x47: return _CC_NE
    if op == 0x48: return _CC_L
    if op == 0x49: return _CC_B
    if op == 0x4A: return _CC_G
    if op == 0x4B: return _CC_A
    if op == 0x4C: return _CC_LE
    if op == 0x4D: return _CC_BE
    if op == 0x4E: return _CC_GE
    return _CC_AE


def _x64_trim_v128_depths(mut v128_depths: List[Int], max_d: Int):
    while len(v128_depths) > 0 and v128_depths[len(v128_depths) - 1] > max_d:
        _ = v128_depths.pop()


def _x64_top_is_v128(v128_depths: List[Int], depth: Int) -> Bool:
    return len(v128_depths) > 0 and v128_depths[len(v128_depths) - 1] == depth


def _x64_record_block_results(
    mut v128_depths: List[Int],
    mod: WasmJitModuleInput,
    code: List[UInt8],
    bt_pc: Int,
    base_depth: Int,
):
    _x64_trim_v128_depths(v128_depths, base_depth)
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


def _xtrap(mut e: X86_64Emitter, code: UInt64, trap_exit_pc: Int):
    e.mov_ri32(_RAX, UInt32(code))
    e.jmp_to(trap_exit_pc)


def _xfuel(mut e: X86_64Emitter, cost: Int, trap_exit_pc: Int):
    e.sub_ri64(_R12, cost)
    var p_ok = e.jcc_rel32(_CC_GE)
    _xtrap(e, WASM_TRAP_OUT_OF_FUEL, trap_exit_pc)
    e.patch_rel32(p_ok, e.pc())


def _xmem_addr_checked(mut e: X86_64Emitter, offset_u32: UInt32, width: Int, trap_exit_pc: Int):
    """Input: `rax` holds base u32. Output: `rax` holds checked host address `mem_base + ea`."""
    e.mov_rr32(_RAX, _RAX)  # zero-extend base u32 -> u64
    if offset_u32 != 0:
        e.mov_ri32(_RDX, offset_u32)
        e.add_rr64(_RAX, _RDX)
    e.lea_disp(_RDX, _RAX, width)
    e.cmp_rr64(_RDX, _R13)
    var p_ok = e.jcc_rel32(_CC_BE)
    _xtrap(e, WASM_TRAP_MEMORY_OOB, trap_exit_pc)
    e.patch_rel32(p_ok, e.pc())
    e.add_rr64(_RAX, _R14)


def _xbranch_unwind(mut e: X86_64Emitter, cur_depth: Int, target_depth: Int, arity: Int):
    """Unwinds operand stack (`rbx`) preserving the top `arity` values (0..`JIT_MAX_PARAMS`/`JIT_MAX_RESULTS`)
    in overlap-safe ascending order. Clobbers only `r9`, `r10`, `r11` (leaves `rax` intact!)."""
    var drop_slots = cur_depth - (target_depth + arity)
    if drop_slots <= 0:
        return
    var drop_bytes = drop_slots * 8
    if arity <= 0:
        e.sub_ri64(_RBX, drop_bytes)
    elif arity == 1:
        _xpop(e, _R11)
        e.sub_ri64(_RBX, drop_bytes)
        _xpush(e, _R11)
    else:
        var arity_bytes = arity * 8
        e.lea_disp(_R10, _RBX, -arity_bytes)  # r10 = src_base
        e.sub_ri64(_RBX, drop_bytes)
        e.lea_disp(_R11, _RBX, -arity_bytes)  # r11 = dst_base
        for i in range(arity):
            e.mov_rm64(_R9, _R10, i * 8)
            e.mov_mr64(_R11, i * 8, _R9)


def _xtail_teardown(mut e: X86_64Emitter, frame_bytes: Int):
    """Tears down the current Wasm frame for a native tail-call `jmp` (leaves `r11` intact)."""
    e.mov_rm64(_R10, _R15, JCTX_CALL_DEPTH)
    e.sub_ri64(_R10, 1)
    e.mov_mr64(_R15, JCTX_CALL_DEPTH, _R10)
    if frame_bytes > 0:
        e.add_ri64(_RSP, frame_bytes)
    e.pop(_RBP)


def _xreturn_epilogue(mut e: X86_64Emitter, frame_bytes: Int, cur_depth: Int, result_arity: Int):
    if cur_depth > result_arity:
        _xbranch_unwind(e, cur_depth, 0, result_arity)
    _xtail_teardown(e, frame_bytes)
    e.ret()


def _xemit_host_call_import_imm(
    mut e: X86_64Emitter,
    import_idx: Int,
    win64_abi: Bool,
    trap_exit_pc: Int,
):
    """Emits a C-ABI host import call `host_call_fn(ctx, import_idx, vstack_sp)` for SysV or Win64."""
    e.mov_mr64(_R15, JCTX_FUEL, _R12)
    if win64_abi:
        e.mov_rr64(_RCX, _R15)
        e.mov_ri32(_RDX, UInt32(import_idx))
        e.mov_rr64(_R8, _RBX)
        e.sub_ri64(_RSP, 32)  # 32-byte Microsoft x64 shadow/home space (RSP stays 16B aligned)
        e.mov_rm64(_R11, _R15, JCTX_HOST_CALL_FN)
        e.call_reg(_R11)
        e.add_ri64(_RSP, 32)
    else:
        e.mov_rr64(_RDI, _R15)
        e.mov_ri32(_RSI, UInt32(import_idx))
        e.mov_rr64(_RDX, _RBX)
        e.mov_rm64(_R11, _R15, JCTX_HOST_CALL_FN)
        e.call_reg(_R11)
    e.mov_rr64(_RBX, _RAX)
    e.mov_rm64(_R12, _R15, JCTX_FUEL)
    e.mov_rm64(_R14, _R15, JCTX_MEM_BASE)
    e.mov_rm64(_R13, _R15, JCTX_MEM_SIZE)
    e.mov_rm64(_RAX, _R15, JCTX_TRAP_CODE)
    e.test_rr64(_RAX, _RAX)
    var p_ok = e.jcc_rel32(_CC_E)
    e.jmp_to(trap_exit_pc)
    e.patch_rel32(p_ok, e.pc())


def _xemit_host_call_import_rax(
    mut e: X86_64Emitter,
    win64_abi: Bool,
    trap_exit_pc: Int,
):
    """Emits a C-ABI host import call with `import_idx` in `rax` for SysV or Win64."""
    e.mov_mr64(_R15, JCTX_FUEL, _R12)
    if win64_abi:
        e.mov_rr64(_RDX, _RAX)
        e.mov_rr64(_RCX, _R15)
        e.mov_rr64(_R8, _RBX)
        e.sub_ri64(_RSP, 32)
        e.mov_rm64(_R11, _R15, JCTX_HOST_CALL_FN)
        e.call_reg(_R11)
        e.add_ri64(_RSP, 32)
    else:
        e.mov_rr64(_RSI, _RAX)
        e.mov_rr64(_RDI, _R15)
        e.mov_rr64(_RDX, _RBX)
        e.mov_rm64(_R11, _R15, JCTX_HOST_CALL_FN)
        e.call_reg(_R11)
    e.mov_rr64(_RBX, _RAX)
    e.mov_rm64(_R12, _R15, JCTX_FUEL)
    e.mov_rm64(_R14, _R15, JCTX_MEM_BASE)
    e.mov_rm64(_R13, _R15, JCTX_MEM_SIZE)
    e.mov_rm64(_RAX, _R15, JCTX_TRAP_CODE)
    e.test_rr64(_RAX, _RAX)
    var p_ok = e.jcc_rel32(_CC_E)
    e.jmp_to(trap_exit_pc)
    e.patch_rel32(p_ok, e.pc())


def _xpopcnt64(mut e: X86_64Emitter):
    """Portable SWAR 64-bit popcnt on `rax` -> `rax` (clobbers `rcx`, `rdx`)."""
    e.mov_rr64(_RCX, _RAX)
    e.shift_imm(True, 5, _RCX, 1)  # shr rcx, 1
    e.mov_ri64(_RDX, UInt64(0x5555555555555555))
    e.and_rr64(_RCX, _RDX)
    e.sub_rr64(_RAX, _RCX)

    e.mov_ri64(_RDX, UInt64(0x3333333333333333))
    e.mov_rr64(_RCX, _RAX)
    e.and_rr64(_RAX, _RDX)
    e.shift_imm(True, 5, _RCX, 2)
    e.and_rr64(_RCX, _RDX)
    e.add_rr64(_RAX, _RCX)

    e.mov_rr64(_RCX, _RAX)
    e.shift_imm(True, 5, _RCX, 4)
    e.add_rr64(_RAX, _RCX)
    e.mov_ri64(_RDX, UInt64(0x0F0F0F0F0F0F0F0F))
    e.and_rr64(_RAX, _RDX)

    e.mov_ri64(_RDX, UInt64(0x0101010101010101))
    e.imul_rr(True, _RAX, _RDX)
    e.shift_imm(True, 5, _RAX, 56)


def _xemit_fp_trunc(
    mut e: X86_64Emitter,
    dst_i64: Bool,
    dst_signed: Bool,
    src_f64: Bool,
    saturating: Bool,
    trap_exit_pc: Int,
):
    """Emits exact Wasm trapping or saturating float-to-int truncation from `xmm0` -> `rax`."""
    # Promote to f64 in xmm1 for unified exact boundary comparisons
    if not src_f64:
        e.cvtss2sd(1, 0)
    else:
        e.movq_r64_xmm(_R9, 0)
        e.movq_xmm_r64(1, _R9)

    var lo_bits: UInt64
    var hi_bits: UInt64
    var sat_min: UInt64
    var sat_max: UInt64
    if not dst_i64 and dst_signed:
        lo_bits = UInt64(0xC1E0000000200000)  # -2147483649.0
        hi_bits = UInt64(0x41E0000000000000)  # +2147483648.0
        sat_min = UInt64(0x80000000)
        sat_max = UInt64(0x7FFFFFFF)
    elif not dst_i64 and not dst_signed:
        lo_bits = UInt64(0xBFF0000000000000)  # -1.0
        hi_bits = UInt64(0x41F0000000000000)  # +4294967296.0
        sat_min = 0
        sat_max = UInt64(0xFFFFFFFF)
    elif dst_i64 and dst_signed:
        lo_bits = UInt64(0xC3E0000000000000)  # -2^63
        hi_bits = UInt64(0x43E0000000000000)  # +2^63
        sat_min = UInt64(0x8000000000000000)
        sat_max = UInt64(0x7FFFFFFFFFFFFFFF)
    else:
        lo_bits = UInt64(0xBFF0000000000000)  # -1.0
        hi_bits = UInt64(0x43F0000000000000)  # +2^64
        sat_min = 0
        sat_max = UInt64(0xFFFFFFFFFFFFFFFF)

    # Check NaN (ucomisd xmm1, xmm1 -> PF=1 if NaN)
    e.ucomis(True, 1, 1)
    var p_not_nan = e.jcc_rel32(_CC_NP)
    var p_done_nan = -1
    if saturating:
        e.mov_ri32(_RAX, 0)
        p_done_nan = e.jmp_rel32()
    else:
        _xtrap(e, WASM_TRAP_INT_OVERFLOW, trap_exit_pc)
    e.patch_rel32(p_not_nan, e.pc())

    # Check lower bound
    e.mov_ri64(_R9, lo_bits)
    e.movq_xmm_r64(2, _R9)
    e.ucomis(True, 1, 2)
    var p_lo_ok = e.jcc_rel32(_CC_AE if (dst_i64 and dst_signed) else _CC_A)
    var p_done_lo = -1
    if saturating:
        e.mov_ri64(_RAX, sat_min)
        p_done_lo = e.jmp_rel32()
    else:
        _xtrap(e, WASM_TRAP_INT_OVERFLOW, trap_exit_pc)
    e.patch_rel32(p_lo_ok, e.pc())

    # Check upper bound
    e.mov_ri64(_R9, hi_bits)
    e.movq_xmm_r64(2, _R9)
    e.ucomis(True, 1, 2)
    var p_hi_ok = e.jcc_rel32(_CC_B)
    var p_done_hi = -1
    if saturating:
        e.mov_ri64(_RAX, sat_max)
        p_done_hi = e.jmp_rel32()
    else:
        _xtrap(e, WASM_TRAP_INT_OVERFLOW, trap_exit_pc)
    e.patch_rel32(p_hi_ok, e.pc())

    # Exact in-range conversion
    if dst_i64 and not dst_signed:
        # u64: if x < 2^63 use cvttsd2si directly; else subtract 2^63, cvttsd2si, add 2^63
        e.mov_ri64(_R9, UInt64(0x43E0000000000000))  # 2^63
        e.movq_xmm_r64(2, _R9)
        e.ucomis(True, 1, 2)
        var p_ge_2p63 = e.jcc_rel32(_CC_AE)
        e.cvtts2si(True, True, _RAX, 1)
        var p_u64_done = e.jmp_rel32()
        e.patch_rel32(p_ge_2p63, e.pc())
        e.sse_bin(True, 0x5C, 1, 2)  # subsd xmm1, 2^63
        e.cvtts2si(True, True, _RAX, 1)
        e.mov_ri64(_R9, UInt64(0x8000000000000000))
        e.or_rr64(_RAX, _R9)
        e.patch_rel32(p_u64_done, e.pc())
    elif not dst_i64 and not dst_signed:
        # u32 fits cleanly in signed i64!
        e.cvtts2si(True, True, _RAX, 1)
        e.mov_rr32(_RAX, _RAX)
    elif not dst_i64:
        e.cvtts2si(True, False, _RAX, 1)
        e.mov_rr32(_RAX, _RAX)
    else:
        e.cvtts2si(True, True, _RAX, 1)

    if p_done_nan >= 0:
        e.patch_rel32(p_done_nan, e.pc())
    if p_done_lo >= 0:
        e.patch_rel32(p_done_lo, e.pc())
    if p_done_hi >= 0:
        e.patch_rel32(p_done_hi, e.pc())


def _xemit_fp_minmax(mut e: X86_64Emitter, is_f64: Bool, is_max: Bool):
    """Exact Wasm IEEE-754 f32/f64 min/max: propagates canonical qNaN on either NaN,
    and preserves -0.0 sign (`min(-0.0, +0.0) = -0.0`, `max(-0.0, +0.0) = +0.0`).
    Expects operand bits in `rax` (a) and `rcx` (b), and float values in `xmm0` (a) and `xmm1` (b);
    writes result bits into `rax`."""
    e.ucomis(is_f64, 0, 1)
    var p_nan = e.jcc_rel32(_CC_P)
    var p_eq = e.jcc_rel32(_CC_E)
    # Ordered & unequal: SSE min/max is exact
    e.sse_bin(is_f64, UInt8(0x5F) if is_max else UInt8(0x5D), 0, 1)
    if is_f64:
        e.movq_r64_xmm(_RAX, 0)
    else:
        e.movd_r32_xmm(_RAX, 0)
    var p_done1 = e.jmp_rel32()
    # NaN -> canonical qNaN
    e.patch_rel32(p_nan, e.pc())
    if is_f64:
        e.mov_ri64(_RAX, UInt64(0x7FF8000000000000))
    else:
        e.mov_ri32(_RAX, UInt32(0x7FC00000))
    var p_done2 = e.jmp_rel32()
    # Equal (including -0.0 and +0.0): min -> bitwise OR, max -> bitwise AND
    e.patch_rel32(p_eq, e.pc())
    if is_f64:
        if is_max:
            e.and_rr64(_RAX, _RCX)
        else:
            e.or_rr64(_RAX, _RCX)
    else:
        if is_max:
            e.and_rr32(_RAX, _RCX)
        else:
            e.or_rr32(_RAX, _RCX)
    e.patch_rel32(p_done1, e.pc())
    e.patch_rel32(p_done2, e.pc())


# ---------------------------------------------------------------------------
# Whole-Module x86_64 Wasm 2.0 JIT Compiler
# ---------------------------------------------------------------------------

def _compile_x64_func(
    mut e: X86_64Emitter,
    mod: WasmJitModuleInput,
    local_fidx: Int,
    trap_exit_pc: Int,
    mut call_patches: List[Tuple[Int, Int]],
    win64_abi: Bool = False,
) -> Bool:
    var saved_pc = e.pc()
    ref fb = mod.functions[local_fidx]
    if fb.type_idx < 0 or fb.type_idx >= len(mod.types):
        return False
    ref ft = mod.types[fb.type_idx]
    var n_params = len(ft.params)
    var n_results_vals = len(ft.results)
    var n_locals = n_params + len(fb.local_types)
    if n_params > JIT_MAX_PARAMS or n_locals > JIT_MAX_LOCALS or n_results_vals > JIT_MAX_RESULTS:
        return False
    # Reject reference/unsupported params, results, or locals (prevents forged funcref(0) via zero-init)
    var param_slots = 0
    for pi in range(n_params):
        if not jit_is_supported_valtype(ft.params[pi]):
            return False
        param_slots += jit_valtype_slots(ft.params[pi])
    var n_results = 0
    for ri in range(n_results_vals):
        if not jit_is_supported_valtype(ft.results[ri]):
            return False
        n_results += jit_valtype_slots(ft.results[ri])
    if param_slots > JIT_MAX_PARAMS or n_results > JIT_MAX_RESULTS:
        return False

    var all_local_types = List[UInt8](capacity=n_locals)
    for pi in range(n_params):
        all_local_types.append(ft.params[pi])
    for li in range(len(fb.local_types)):
        if not jit_is_supported_valtype(fb.local_types[li]):
            return False
        all_local_types.append(fb.local_types[li])

    # Tier-2 Hot-Local Register Allocation (x86_64):
    # - In leaf functions (`!has_calls`, `n_locals <= 32`), pin up to 3 scalar locals in `rsi, rdi, r8`!
    # - In non-leaf functions, use `rsi, rdi, r8` as a basic-block write-through cache (strictly invalidated on calls/merges).
    var has_calls = _x64_func_has_calls(fb.code)
    var pin_regs = List[Int](length=n_locals, fill=-1)
    if not has_calls and n_locals <= 32:
        var leaf_regs = List[Int]()
        leaf_regs.append(Int(_RSI))
        leaf_regs.append(Int(_RDI))
        leaf_regs.append(Int(_R8))
        var next_leaf = 0
        var scan_lim = min(n_locals, 4)
        for li in range(scan_lim):
            if all_local_types[li] != WASM_VT_V128 and next_leaf < len(leaf_regs):
                pin_regs[li] = leaf_regs[next_leaf]
                next_leaf += 1

    var local_offsets = List[Int](length=n_locals, fill=0)
    var unpinned_slots = 0
    for li in range(n_locals):
        if pin_regs[li] < 0:
            local_offsets[li] = unpinned_slots * 8
            unpinned_slots += jit_valtype_slots(all_local_types[li])
    if unpinned_slots > JIT_MAX_LOCALS:
        return False

    # 1. Function Prologue (call pushed 8B ret addr; push rbp -> 16B aligned!)
    e.push(_RBP)

    # Check call depth <= JIT_MAX_CALL_DEPTH & vstack_sp + (max_depth + 4) * 8 <= vstack_limit
    e.mov_rm64(_R10, _R15, JCTX_CALL_DEPTH)
    e.add_ri64(_R10, 1)
    e.mov_mr64(_R15, JCTX_CALL_DEPTH, _R10)
    e.cmp_ri64(_R10, JIT_MAX_CALL_DEPTH)
    var p_depth_ok = e.jcc_rel32(_CC_BE)
    _xtrap(e, WASM_TRAP_STACK_OVERFLOW, trap_exit_pc)
    e.patch_rel32(p_depth_ok, e.pc())

    e.mov_rm64(_R10, _R15, JCTX_ARGS_PTR)
    e.add_ri64(_R10, JIT_VSTACK_SLOTS * 8)
    e.mov_ri32(_R11, 0)  # Patched after compile to (max_depth + 4) * 8
    var vstk_need_imm_off = e.pc() - 4
    e.add_rr64(_R11, _RBX)
    e.cmp_rr64(_R11, _R10)
    var p_stk_ok = e.jcc_rel32(_CC_BE)
    _xtrap(e, WASM_TRAP_STACK_OVERFLOW, trap_exit_pc)
    e.patch_rel32(p_stk_ok, e.pc())

    _xfuel(e, jit_count_entry_bb_ops(fb.code), trap_exit_pc)

    # 16-byte aligned local frame on RSP; pin base in RBP
    var frame_bytes = ((unpinned_slots * 8 + 15) // 16) * 16
    if frame_bytes > 0:
        e.sub_ri64(_RSP, frame_bytes)
        e.mov_rr64(_RBP, _RSP)

    # Pop parameters into pinned regs or local frame
    for pi in range(n_params - 1, -1, -1):
        if all_local_types[pi] == WASM_VT_V128:
            _xpop_xmm(e, 0)
            e.movdqu_mx(_RBP, local_offsets[pi], 0)
        elif pin_regs[pi] >= 0:
            _xpop(e, UInt8(pin_regs[pi]))
        else:
            _xpop(e, _R10)
            e.mov_mr64(_RBP, local_offsets[pi], _R10)
    if n_locals > n_params:
        var zeroed_r10 = False
        for li in range(n_params, n_locals):
            if all_local_types[li] == WASM_VT_V128:
                if not zeroed_r10:
                    e.xor_rr32(_R10, _R10)
                    zeroed_r10 = True
                e.mov_mr64(_RBP, local_offsets[li], _R10)
                e.mov_mr64(_RBP, local_offsets[li] + 8, _R10)
            elif pin_regs[li] >= 0:
                var pr = UInt8(pin_regs[li])
                e.xor_rr32(pr, pr)
            else:
                if not zeroed_r10:
                    e.xor_rr32(_R10, _R10)
                    zeroed_r10 = True
                e.mov_mr64(_RBP, local_offsets[li], _R10)

    # 2. Bytecode -> x86_64 codegen
    var ctrl = List[_X64CtrlBlock](capacity=16)
    ctrl.append(_X64CtrlBlock(_XCTRL_FUNC, 0, n_results, 0, saved_pc))
    var lcache = _X64LocalCache(enabled=has_calls)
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

        if op == 0x02 or op == 0x03 or op == 0x04:  # block / loop / if
            var bt_pc = pc
            var bt_res = jit_decode_blocktype(mod, code, pc)
            if not bt_res[0]:
                ok = False
                break
            var param_arity = bt_res[1]
            var result_arity = bt_res[2]
            lcache.invalidate()
            if op == 0x04:
                var p_else = -1
                if not is_dead:
                    _xpop(e, _RAX)
                    depth -= 1
                    _x64_trim_v128_depths(v128_depths, depth)
                var base_depth = depth - param_arity if not is_dead else depth
                if not is_dead and base_depth < 0:
                    ok = False
                    break
                if not is_dead:
                    e.test_rr32(_RAX, _RAX)
                    p_else = e.jcc_rel32(_CC_E)
                    _xfuel(e, 1, trap_exit_pc)
                var blk = _X64CtrlBlock(_XCTRL_IF, param_arity, result_arity, base_depth, e.pc(), bt_pc)
                blk.else_patch = p_else
                blk.unreachable = is_dead
                ctrl.append(blk^)
            elif op == 0x03:
                var base_depth = depth - param_arity if not is_dead else depth
                if not is_dead and base_depth < 0:
                    ok = False
                    break
                var loop_start = e.pc()
                if not is_dead:
                    _xfuel(e, 1, trap_exit_pc)
                var blk = _X64CtrlBlock(_XCTRL_LOOP, param_arity, result_arity, base_depth, loop_start, bt_pc)
                blk.unreachable = is_dead
                ctrl.append(blk^)
            else:
                var base_depth = depth - param_arity if not is_dead else depth
                if not is_dead and base_depth < 0:
                    ok = False
                    break
                if not is_dead:
                    _xfuel(e, 1, trap_exit_pc)
                var blk = _X64CtrlBlock(_XCTRL_BLOCK, param_arity, result_arity, base_depth, e.pc(), bt_pc)
                blk.unreachable = is_dead
                ctrl.append(blk^)
            continue

        if op == 0x05:  # else
            if top_idx < 0 or ctrl[top_idx].kind != _XCTRL_IF:
                ok = False
                break
            lcache.invalidate()
            if not is_dead:
                ctrl[top_idx].end_patches.append(e.jmp_rel32())
            if ctrl[top_idx].else_patch >= 0:
                e.patch_rel32(ctrl[top_idx].else_patch, e.pc())
                ctrl[top_idx].else_patch = -1
            depth = ctrl[top_idx].stack_depth + ctrl[top_idx].param_arity
            _x64_trim_v128_depths(v128_depths, depth)
            var parent_dead = ctrl[top_idx - 1].unreachable if top_idx > 0 else False
            ctrl[top_idx].unreachable = parent_dead
            if not parent_dead:
                _xfuel(e, 1, trap_exit_pc)
            continue

        if op == 0x0B:  # end
            var blk = ctrl.pop()
            lcache.invalidate()
            if blk.kind == _XCTRL_FUNC:
                if not blk.unreachable and depth > n_results:
                    _xbranch_unwind(e, depth, 0, n_results)
                var end_pc = e.pc()
                for pi in range(len(blk.end_patches)):
                    e.patch_rel32(blk.end_patches[pi], end_pc)
                if not blk.unreachable or len(blk.end_patches) > 0:
                    _xreturn_epilogue(e, frame_bytes, n_results, n_results)
                break
            if blk.else_patch >= 0:
                e.patch_rel32(blk.else_patch, e.pc())
            var end_pc = e.pc()
            for pi in range(len(blk.end_patches)):
                e.patch_rel32(blk.end_patches[pi], end_pc)
            depth = blk.stack_depth + blk.result_arity
            _x64_record_block_results(v128_depths, mod, code, blk.bt_pc, blk.stack_depth)
            if depth > max_depth:
                max_depth = depth
            continue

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

        if op == 0x00:  # unreachable
            lcache.invalidate()
            _xtrap(e, WASM_TRAP_UNREACHABLE, trap_exit_pc)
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
            var t_arity = ctrl[ti].param_arity if t_kind == _XCTRL_LOOP else ctrl[ti].result_arity
            _xbranch_unwind(e, depth, ctrl[ti].stack_depth, t_arity)
            if t_kind == _XCTRL_LOOP:
                e.jmp_to(ctrl[ti].start_pc)
            else:
                ctrl[ti].end_patches.append(e.jmp_rel32())
            ctrl[top_idx].unreachable = True
        elif op == 0x0D:  # br_if
            lcache.invalidate()
            var lidx = Int(jit_read_u32_leb(code, pc))
            var ti = top_idx - lidx
            if ti < 0:
                ok = False
                break
            _xpop(e, _RAX)
            depth -= 1
            _x64_trim_v128_depths(v128_depths, depth)
            e.test_rr32(_RAX, _RAX)
            var p_skip = e.jcc_rel32(_CC_E)
            var t_kind = ctrl[ti].kind
            var t_arity = ctrl[ti].param_arity if t_kind == _XCTRL_LOOP else ctrl[ti].result_arity
            _xbranch_unwind(e, depth, ctrl[ti].stack_depth, t_arity)
            if t_kind == _XCTRL_LOOP:
                e.jmp_to(ctrl[ti].start_pc)
            else:
                ctrl[ti].end_patches.append(e.jmp_rel32())
            e.patch_rel32(p_skip, e.pc())
        elif op == 0x0E:  # br_table (O(1) RIP-relative jump table for >= 2 targets!)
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
            _xpop(e, _RAX)
            depth -= 1
            _x64_trim_v128_depths(v128_depths, depth)
            if n_t >= 2 and n_t <= 16384:
                # O(1) bounds-clamped RIP-relative jump table:
                #   mov eax, eax                      (zero-extend u32 index -> rax)
                #   mov edx, n_t
                #   cmp eax, edx
                #   cmova rax, rdx                    (unsigned clamp index to n_t)
                #   lea r10, [rip + disp32]           (4C 8D 15 <disp32> -> table base)
                #   movsxd r11, dword ptr [r10+rax*4] (4D 63 1C 82)
                #   add r10, r11                      (4D 01 DA)
                #   jmp r10                           (41 FF E2)
                e.mov_rr32(_RAX, _RAX)
                e.mov_ri32(_RDX, UInt32(n_t))
                e.cmp_rr32(_RAX, _RDX)
                e.cmovcc64(_CC_A, _RAX, _RDX)
                var lea_disp = e.lea_rip_rel32(_R10)
                e.movsxd_r64_m32_sib4(_R11, _R10, _RAX)
                e.add_rr64(_R10, _R11)
                e.jmp_reg(_R10)
                var table_pc = e.pc()
                e.patch_rel32(lea_disp, table_pc)
                for _ in range(n_t + 1):
                    e.i32(0)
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
                        var t_arity = (
                            ctrl[ti].param_arity if t_kind == _XCTRL_LOOP else ctrl[ti].result_arity
                        )
                        if t_kind == _XCTRL_LOOP and depth == ctrl[ti].stack_depth + t_arity:
                            found_stub = ctrl[ti].start_pc
                        else:
                            found_stub = e.pc()
                            _xbranch_unwind(e, depth, ctrl[ti].stack_depth, t_arity)
                            if t_kind == _XCTRL_LOOP:
                                e.jmp_to(ctrl[ti].start_pc)
                            else:
                                ctrl[ti].end_patches.append(e.jmp_rel32())
                        uniq_labels.append(lbl_d)
                        uniq_stubs.append(found_stub)
                    var rel_u = UInt32(Int32(found_stub - table_pc))
                    var off_b = table_pc + ci * 4
                    e.bytes[off_b] = UInt8(rel_u & 0xFF)
                    e.bytes[off_b + 1] = UInt8((rel_u >> 8) & 0xFF)
                    e.bytes[off_b + 2] = UInt8((rel_u >> 16) & 0xFF)
                    e.bytes[off_b + 3] = UInt8((rel_u >> 24) & 0xFF)
            else:
                for ci in range(n_t):
                    e.cmp_ri32(_RAX, ci)
                    var p_next = e.jcc_rel32(_CC_NE)
                    var ti = top_idx - labels[ci]
                    var t_kind = ctrl[ti].kind
                    var t_arity = ctrl[ti].param_arity if t_kind == _XCTRL_LOOP else ctrl[ti].result_arity
                    _xbranch_unwind(e, depth, ctrl[ti].stack_depth, t_arity)
                    if t_kind == _XCTRL_LOOP:
                        e.jmp_to(ctrl[ti].start_pc)
                    else:
                        ctrl[ti].end_patches.append(e.jmp_rel32())
                    e.patch_rel32(p_next, e.pc())
                var def_ti = top_idx - labels[n_t]
                var dt_kind = ctrl[def_ti].kind
                var dt_arity = ctrl[def_ti].param_arity if dt_kind == _XCTRL_LOOP else ctrl[def_ti].result_arity
                _xbranch_unwind(e, depth, ctrl[def_ti].stack_depth, dt_arity)
                if dt_kind == _XCTRL_LOOP:
                    e.jmp_to(ctrl[def_ti].start_pc)
                else:
                    ctrl[def_ti].end_patches.append(e.jmp_rel32())
            ctrl[top_idx].unreachable = True
        elif op == 0x0F:  # return
            lcache.invalidate()
            _xreturn_epilogue(e, frame_bytes, depth, n_results)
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
                for pi in range(len(c_sig.params)):
                    if not jit_is_scalar_valtype(c_sig.params[pi]):
                        ok = False
                for ri in range(len(c_sig.results)):
                    if not jit_is_scalar_valtype(c_sig.results[ri]):
                        ok = False
                if not ok:
                    break
                _xemit_host_call_import_imm(e, callee_global, win64_abi, trap_exit_pc)
            else:
                call_patches.append((e.call_rel32(), callee_global - n_imports))
            var call_base = depth - c_np
            _x64_trim_v128_depths(v128_depths, call_base)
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
            _ = jit_read_u32_leb(code, pc)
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
            _xpop(e, _RAX)
            depth -= 1
            e.mov_rr32(_RAX, _RAX)
            e.mov_rm64(_RCX, _R15, JCTX_TABLE_LEN)
            e.cmp_rr64(_RAX, _RCX)
            var p_tb = e.jcc_rel32(_CC_B)
            _xtrap(e, WASM_TRAP_BOUNDS, trap_exit_pc)
            e.patch_rel32(p_tb, e.pc())
            e.mov_rm64(_RDX, _R15, JCTX_TABLE_PTR)
            e.mov_rm64_sib8(_RAX, _RDX, _RAX)  # global_fidx
            e.mov_rm64(_RCX, _R15, JCTX_N_TOTAL_FUNCS)
            e.cmp_rr64(_RAX, _RCX)
            var p_fn = e.jcc_rel32(_CC_B)
            _xtrap(e, WASM_TRAP_UNREACHABLE, trap_exit_pc)
            e.patch_rel32(p_fn, e.pc())
            e.mov_rm64(_RDX, _R15, JCTX_FUNC_TYPES_PTR)
            e.mov_rm64_sib8(_R8, _RDX, _RAX)
            e.mov_ri32(_R9, UInt32(exp_canon))
            e.cmp_rr64(_R8, _R9)
            var p_sig = e.jcc_rel32(_CC_E)
            _xtrap(e, WASM_TRAP_INVALID_OP, trap_exit_pc)
            e.patch_rel32(p_sig, e.pc())
            e.mov_rm64(_RCX, _R15, JCTX_N_IMPORTS)
            e.cmp_rr64(_RAX, _RCX)
            var p_def = e.jcc_rel32(_CC_AE)
            # Import path
            _xemit_host_call_import_rax(e, win64_abi, trap_exit_pc)
            var p_ind_done = e.jmp_rel32()
            # Defined function path
            e.patch_rel32(p_def, e.pc())
            e.mov_rm64(_RDX, _R15, JCTX_FUNC_ADDRS_PTR)
            e.mov_rm64_sib8(_R11, _RDX, _RAX)
            e.test_rr64(_R11, _R11)
            var p_aok = e.jcc_rel32(_CC_NE)
            _xtrap(e, WASM_TRAP_BOUNDS, trap_exit_pc)
            e.patch_rel32(p_aok, e.pc())
            e.call_reg(_R11)
            e.patch_rel32(p_ind_done, e.pc())
            var call_base = depth - c_np
            _x64_trim_v128_depths(v128_depths, call_base)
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
                _xbranch_unwind(e, depth, 0, c_np)
            if callee_global < n_imports:
                for pi in range(len(c_sig.params)):
                    if not jit_is_scalar_valtype(c_sig.params[pi]):
                        ok = False
                for ri in range(len(c_sig.results)):
                    if not jit_is_scalar_valtype(c_sig.results[ri]):
                        ok = False
                if not ok:
                    break
                _xemit_host_call_import_imm(e, callee_global, win64_abi, trap_exit_pc)
                _xreturn_epilogue(e, frame_bytes, c_nr, c_nr)
            else:
                _xtail_teardown(e, frame_bytes)
                call_patches.append((e.jmp_rel32(), callee_global - n_imports))
            ctrl[top_idx].unreachable = True
        elif op == 0x13:  # return_call_indirect (Wasm 3.0 true indirect tail call!)
            lcache.invalidate()
            var exp_tidx = Int(jit_read_u32_leb(code, pc))
            _ = jit_read_u32_leb(code, pc)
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
            _xpop(e, _RAX)
            depth -= 1
            e.mov_rr32(_RAX, _RAX)
            e.mov_rm64(_RCX, _R15, JCTX_TABLE_LEN)
            e.cmp_rr64(_RAX, _RCX)
            var p_tb = e.jcc_rel32(_CC_B)
            _xtrap(e, WASM_TRAP_BOUNDS, trap_exit_pc)
            e.patch_rel32(p_tb, e.pc())
            e.mov_rm64(_RDX, _R15, JCTX_TABLE_PTR)
            e.mov_rm64_sib8(_RAX, _RDX, _RAX)  # global_fidx in rax
            e.mov_rm64(_RCX, _R15, JCTX_N_TOTAL_FUNCS)
            e.cmp_rr64(_RAX, _RCX)
            var p_fn = e.jcc_rel32(_CC_B)
            _xtrap(e, WASM_TRAP_UNREACHABLE, trap_exit_pc)
            e.patch_rel32(p_fn, e.pc())
            e.mov_rm64(_RDX, _R15, JCTX_FUNC_TYPES_PTR)
            e.mov_rm64_sib8(_R8, _RDX, _RAX)
            e.mov_ri32(_R9, UInt32(exp_canon))
            e.cmp_rr64(_R8, _R9)
            var p_sig = e.jcc_rel32(_CC_E)
            _xtrap(e, WASM_TRAP_INVALID_OP, trap_exit_pc)
            e.patch_rel32(p_sig, e.pc())
            # Unwind vstack preserving c_np args (clobbers only r9..r11; rax stays intact!)
            if depth > c_np:
                _xbranch_unwind(e, depth, 0, c_np)
            e.mov_rm64(_RCX, _R15, JCTX_N_IMPORTS)
            e.cmp_rr64(_RAX, _RCX)
            var p_def = e.jcc_rel32(_CC_AE)
            # Import path
            _xemit_host_call_import_rax(e, win64_abi, trap_exit_pc)
            _xreturn_epilogue(e, frame_bytes, c_nr, c_nr)
            # Defined function true indirect tail jump via jmp r11
            e.patch_rel32(p_def, e.pc())
            e.mov_rm64(_RDX, _R15, JCTX_FUNC_ADDRS_PTR)
            e.mov_rm64_sib8(_R11, _RDX, _RAX)
            e.test_rr64(_R11, _R11)
            var p_aok = e.jcc_rel32(_CC_NE)
            _xtrap(e, WASM_TRAP_BOUNDS, trap_exit_pc)
            e.patch_rel32(p_aok, e.pc())
            _xtail_teardown(e, frame_bytes)
            e.jmp_reg(_R11)
            ctrl[top_idx].unreachable = True
        elif op == 0x1A:  # drop
            if _x64_top_is_v128(v128_depths, depth):
                _ = v128_depths.pop()
                e.sub_ri64(_RBX, 16)
                depth -= 2
            else:
                e.sub_ri64(_RBX, 8)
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
            _xpop(e, _RDX)  # cond
            depth -= 1
            if op == 0x1B:
                sel_is_v128 = _x64_top_is_v128(v128_depths, depth)
            if sel_is_v128:
                _xpop_xmm(e, 1)  # val2
                _xpop_xmm(e, 0)  # val1
                depth -= 4
                _x64_trim_v128_depths(v128_depths, depth)
                e.test_rr32(_RDX, _RDX)
                var p_keep = e.jcc_rel32(_CC_NE)
                e.movaps_xx(0, 1)
                e.patch_rel32(p_keep, e.pc())
                _xpush_xmm(e, 0)
                depth += 2
                v128_depths.append(depth)
            else:
                _xpop(e, _RCX)  # val2
                _xpop(e, _RAX)  # val1
                e.test_rr32(_RDX, _RDX)
                e.cmovcc64(_CC_E, _RAX, _RCX)
                _xpush(e, _RAX)
                depth -= 1
        elif op == 0x20:  # local.get (+ Tier-2 Peephole Fusion!)
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx < 0 or idx >= n_locals:
                ok = False
                break
            if all_local_types[idx] == WASM_VT_V128:
                e.movdqu_xm(0, _RBP, local_offsets[idx])
                _xpush_xmm(e, 0)
                depth += 2
                v128_depths.append(depth)
            else:
                var fused = False
                # Pattern 3a: local.get a; local.set dst
                if pc < clen and code[pc] == 0x21:
                    var p2 = pc + 1
                    var dst = Int(jit_read_u32_leb(code, p2))
                    if dst >= 0 and dst < n_locals and all_local_types[dst] != WASM_VT_V128:
                        var ra = lcache.read_scalar_reg(e, idx, pin_regs, local_offsets, _RAX)
                        lcache.write_scalar(e, dst, ra, pin_regs, local_offsets)
                        pc = p2
                        fused = True
                # Patterns 1 & 2 (i32 hot-loop peepholes)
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
                                        var ra = lcache.read_scalar_reg(e, idx, pin_regs, local_offsets, _RAX)
                                        if rhs_is_const:
                                            e.cmp_ri32(ra, Int(rhs_imm))
                                        else:
                                            var rb = lcache.read_scalar_reg(
                                                e, rhs_idx, pin_regs, local_offsets, _RCX, avoid_reg=ra
                                            )
                                            e.cmp_rr32(ra, rb)
                                        lcache.invalidate()
                                        var inv_cc = _x64_i32_cmp_cc(op3) ^ 1
                                        var p_else = e.jcc_rel32(inv_cc)
                                        _xfuel(e, 1, trap_exit_pc)
                                        var base_depth = depth - bt_res[1]
                                        var blk = _X64CtrlBlock(
                                            _XCTRL_IF, bt_res[1], bt_res[2], base_depth, e.pc(), bt_pc_f
                                        )
                                        blk.else_patch = p_else
                                        blk.unreachable = False
                                        ctrl.append(blk^)
                                        pc = p4
                                        fused = True
                                elif op4 == 0x0D:  # fused cmp + br_if
                                    var p4 = p3 + 1
                                    var lidx = Int(jit_read_u32_leb(code, p4))
                                    var ti = top_idx - lidx
                                    if ti >= 0:
                                        var ra = lcache.read_scalar_reg(e, idx, pin_regs, local_offsets, _RAX)
                                        if rhs_is_const:
                                            e.cmp_ri32(ra, Int(rhs_imm))
                                        else:
                                            var rb = lcache.read_scalar_reg(
                                                e, rhs_idx, pin_regs, local_offsets, _RCX, avoid_reg=ra
                                            )
                                            e.cmp_rr32(ra, rb)
                                        lcache.invalidate()
                                        var inv_cc = _x64_i32_cmp_cc(op3) ^ 1
                                        var p_skip = e.jcc_rel32(inv_cc)
                                        var t_kind = ctrl[ti].kind
                                        var t_arity = (
                                            ctrl[ti].param_arity if t_kind == _XCTRL_LOOP else ctrl[ti].result_arity
                                        )
                                        _xbranch_unwind(e, depth, ctrl[ti].stack_depth, t_arity)
                                        if t_kind == _XCTRL_LOOP:
                                            e.jmp_to(ctrl[ti].start_pc)
                                        else:
                                            ctrl[ti].end_patches.append(e.jmp_rel32())
                                        e.patch_rel32(p_skip, e.pc())
                                        pc = p4
                                        fused = True
                            # Pattern 2: local.get a + (local.get b | i32.const k) + i32.{add,sub,mul} [+ set/tee]
                            elif op3 == 0x6A or op3 == 0x6B or op3 == 0x6C:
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
                                var ra = lcache.read_scalar_reg(e, idx, pin_regs, local_offsets, _RAX)
                                if ra != _RAX:
                                    e.mov_rr32(_RAX, ra)
                                if rhs_is_const:
                                    if op3 == 0x6A:
                                        e.add_ri32(_RAX, Int(rhs_imm))
                                    elif op3 == 0x6B:
                                        e.sub_ri32(_RAX, Int(rhs_imm))
                                    else:
                                        e.mov_ri32(_RCX, UInt32(rhs_imm))
                                        e.imul_rr(False, _RAX, _RCX)
                                else:
                                    var rb = lcache.read_scalar_reg(
                                        e, rhs_idx, pin_regs, local_offsets, _RCX, avoid_reg=_RAX
                                    )
                                    if op3 == 0x6A:
                                        e.add_rr32(_RAX, rb)
                                    elif op3 == 0x6B:
                                        e.sub_rr32(_RAX, rb)
                                    else:
                                        e.imul_rr(False, _RAX, rb)
                                if dst_set >= 0:
                                    lcache.write_scalar(e, dst_set, _RAX, pin_regs, local_offsets)
                                    pc = p_after
                                    fused = True
                                elif dst_tee >= 0:
                                    lcache.write_scalar(e, dst_tee, _RAX, pin_regs, local_offsets)
                                    # Pattern 2b: ... local.tee d; local.get c; i32.{add,sub,mul}; local.set dst2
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
                                                        e, idx_c, pin_regs, local_offsets, _RCX, avoid_reg=_RAX
                                                    )
                                                    if op_ch == 0x6A:
                                                        e.add_rr32(_RAX, rc)
                                                    elif op_ch == 0x6B:
                                                        e.sub_rr32(_RAX, rc)
                                                    else:
                                                        e.imul_rr(False, _RAX, rc)
                                                    lcache.write_scalar(e, dst2, _RAX, pin_regs, local_offsets)
                                                    pc = p7
                                                    chained = True
                                    if not chained:
                                        _xpush(e, _RAX)
                                        depth += 1
                                        pc = p_after
                                    fused = True
                                else:
                                    _xpush(e, _RAX)
                                    depth += 1
                                    pc = p_after
                                    fused = True
                if not fused:
                    var r = lcache.read_scalar_reg(e, idx, pin_regs, local_offsets, _RAX)
                    _xpush(e, r)
                    depth += 1
        elif op == 0x21:  # local.set
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx < 0 or idx >= n_locals:
                ok = False
                break
            if all_local_types[idx] == WASM_VT_V128:
                _xpop_xmm(e, 0)
                e.movdqu_mx(_RBP, local_offsets[idx], 0)
                depth -= 2
                _x64_trim_v128_depths(v128_depths, depth)
            else:
                if pin_regs[idx] >= 0:
                    _xpop(e, UInt8(pin_regs[idx]))
                else:
                    _xpop(e, _RAX)
                    lcache.write_scalar(e, idx, _RAX, pin_regs, local_offsets)
                depth -= 1
        elif op == 0x22:  # local.tee
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx < 0 or idx >= n_locals:
                ok = False
                break
            if all_local_types[idx] == WASM_VT_V128:
                e.movdqu_xm(0, _RBX, -16)
                e.movdqu_mx(_RBP, local_offsets[idx], 0)
            else:
                if pin_regs[idx] >= 0:
                    e.mov_rm64(UInt8(pin_regs[idx]), _RBX, -8)
                else:
                    e.mov_rm64(_RAX, _RBX, -8)
                    lcache.write_scalar(e, idx, _RAX, pin_regs, local_offsets)
        elif op == 0x23:  # global.get
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx < 0 or idx >= mod.n_globals:
                ok = False
                break
            if idx < len(mod.global_types) and mod.global_types[idx] == WASM_VT_V128:
                ok = False
                break
            e.mov_rm64(_RDX, _R15, JCTX_GLOBALS_PTR)
            e.mov_rm64(_RAX, _RDX, idx * 8)
            _xpush(e, _RAX)
            depth += 1
        elif op == 0x24:  # global.set
            var idx = Int(jit_read_u32_leb(code, pc))
            if idx < 0 or idx >= mod.n_globals:
                ok = False
                break
            if idx < len(mod.global_types) and mod.global_types[idx] == WASM_VT_V128:
                ok = False
                break
            _xpop(e, _RAX)
            e.mov_rm64(_RDX, _R15, JCTX_GLOBALS_PTR)
            e.mov_mr64(_RDX, idx * 8, _RAX)
            depth -= 1
        # --- Loads (0x28..0x35) ---
        elif op >= 0x28 and op <= 0x35:
            _ = jit_read_u32_leb(code, pc)
            var off = jit_read_u32_leb(code, pc)
            _xpop(e, _RAX)
            var width = 4
            if op == 0x29 or op == 0x2B:
                width = 8
            elif op == 0x2C or op == 0x2D or op == 0x30 or op == 0x31:
                width = 1
            elif op == 0x2E or op == 0x2F or op == 0x32 or op == 0x33:
                width = 2
            _xmem_addr_checked(e, off, width, trap_exit_pc)
            if op == 0x28 or op == 0x2A or op == 0x35:
                e.mov_rm32(_RAX, _RAX, 0)
            elif op == 0x29 or op == 0x2B:
                e.mov_rm64(_RAX, _RAX, 0)
            elif op == 0x2C:
                e.movsx_r32_m8(_RAX, _RAX, 0)
            elif op == 0x2D or op == 0x31:
                e.movzx_r32_m8(_RAX, _RAX, 0)
            elif op == 0x2E:
                e.movsx_r32_m16(_RAX, _RAX, 0)
            elif op == 0x2F or op == 0x33:
                e.movzx_r32_m16(_RAX, _RAX, 0)
            elif op == 0x30:
                e.movsx_r64_m8(_RAX, _RAX, 0)
            elif op == 0x32:
                e.movsx_r64_m16(_RAX, _RAX, 0)
            elif op == 0x34:
                e.movsxd_r64_m32(_RAX, _RAX, 0)
            _xpush(e, _RAX)
        # --- Stores (0x36..0x3E) ---
        elif op >= 0x36 and op <= 0x3E:
            _ = jit_read_u32_leb(code, pc)
            var off = jit_read_u32_leb(code, pc)
            _xpop(e, _RCX)  # val
            _xpop(e, _RAX)  # base
            depth -= 2
            var width = 4
            if op == 0x37 or op == 0x39:
                width = 8
            elif op == 0x3A or op == 0x3C:
                width = 1
            elif op == 0x3B or op == 0x3D:
                width = 2
            _xmem_addr_checked(e, off, width, trap_exit_pc)
            if op == 0x36 or op == 0x38 or op == 0x3E:
                e.mov_mr32(_RAX, 0, _RCX)
            elif op == 0x37 or op == 0x39:
                e.mov_mr64(_RAX, 0, _RCX)
            elif op == 0x3A or op == 0x3C:
                e.mov_mr8(_RAX, 0, _RCX)
            elif op == 0x3B or op == 0x3D:
                e.mov_mr16(_RAX, 0, _RCX)
        elif op == 0x3F:  # memory.size
            pc += 1
            e.mov_rr64(_RAX, _R13)
            e.shift_imm(True, 5, _RAX, 16)
            _xpush(e, _RAX)
            depth += 1
        elif op == 0x40:  # memory.grow
            lcache.invalidate()
            pc += 1
            if win64_abi:
                _xpop(e, _RDX)
                e.mov_rr32(_RDX, _RDX)
                e.mov_rr64(_RCX, _R15)
                e.sub_ri64(_RSP, 32)
                e.mov_rm64(_R11, _R15, JCTX_MEM_GROW_FN)
                e.call_reg(_R11)
                e.add_ri64(_RSP, 32)
            else:
                _xpop(e, _RSI)
                e.mov_rr32(_RSI, _RSI)
                e.mov_rr64(_RDI, _R15)
                e.mov_rm64(_R11, _R15, JCTX_MEM_GROW_FN)
                e.call_reg(_R11)
            e.mov_rm64(_R14, _R15, JCTX_MEM_BASE)
            e.mov_rm64(_R13, _R15, JCTX_MEM_SIZE)
            e.mov_rr32(_RAX, _RAX)
            _xpush(e, _RAX)
        # --- Constants ---
        elif op == 0x41:  # i32.const (+ fused i32.const; local.set!)
            var v = UInt32(jit_read_i32_leb(code, pc))
            if pc < clen and code[pc] == 0x21:
                var p2 = pc + 1
                var dst = Int(jit_read_u32_leb(code, p2))
                if dst >= 0 and dst < n_locals and all_local_types[dst] == WASM_VT_I32:
                    if pin_regs[dst] >= 0:
                        e.mov_ri32(UInt8(pin_regs[dst]), v)
                    else:
                        e.mov_ri32(_RAX, v)
                        lcache.write_scalar(e, dst, _RAX, pin_regs, local_offsets)
                    pc = p2
                    continue
            e.mov_ri32(_RAX, v)
            _xpush(e, _RAX)
            depth += 1
        elif op == 0x42:
            e.mov_ri64(_RAX, UInt64(jit_read_i64_leb(code, pc)))
            _xpush(e, _RAX)
            depth += 1
        elif op == 0x43:
            e.mov_ri32(_RAX, jit_read_u32_le(code, pc))
            _xpush(e, _RAX)
            depth += 1
        elif op == 0x44:
            e.mov_ri64(_RAX, jit_read_u64_le(code, pc))
            _xpush(e, _RAX)
            depth += 1
        # --- i32 Comparisons (0x45..0x4F) ---
        elif op == 0x45:
            _xpop(e, _RAX)
            e.test_rr32(_RAX, _RAX)
            e.setcc(_CC_E, _RAX)
            e.movzx_r32_r8(_RAX, _RAX)
            _xpush(e, _RAX)
        elif op >= 0x46 and op <= 0x4F:
            _xpop(e, _RCX)
            _xpop(e, _RAX)
            depth -= 1
            e.cmp_rr32(_RAX, _RCX)
            var cc = _CC_E
            if op == 0x47:
                cc = _CC_NE
            elif op == 0x48:
                cc = _CC_L
            elif op == 0x49:
                cc = _CC_B
            elif op == 0x4A:
                cc = _CC_G
            elif op == 0x4B:
                cc = _CC_A
            elif op == 0x4C:
                cc = _CC_LE
            elif op == 0x4D:
                cc = _CC_BE
            elif op == 0x4E:
                cc = _CC_GE
            elif op == 0x4F:
                cc = _CC_AE
            e.setcc(cc, _RAX)
            e.movzx_r32_r8(_RAX, _RAX)
            _xpush(e, _RAX)
        # --- i64 Comparisons (0x50..0x5A) ---
        elif op == 0x50:
            _xpop(e, _RAX)
            e.test_rr64(_RAX, _RAX)
            e.setcc(_CC_E, _RAX)
            e.movzx_r32_r8(_RAX, _RAX)
            _xpush(e, _RAX)
        elif op >= 0x51 and op <= 0x5A:
            _xpop(e, _RCX)
            _xpop(e, _RAX)
            depth -= 1
            e.cmp_rr64(_RAX, _RCX)
            var cc = _CC_E
            if op == 0x52:
                cc = _CC_NE
            elif op == 0x53:
                cc = _CC_L
            elif op == 0x54:
                cc = _CC_B
            elif op == 0x55:
                cc = _CC_G
            elif op == 0x56:
                cc = _CC_A
            elif op == 0x57:
                cc = _CC_LE
            elif op == 0x58:
                cc = _CC_BE
            elif op == 0x59:
                cc = _CC_GE
            elif op == 0x5A:
                cc = _CC_AE
            e.setcc(cc, _RAX)
            e.movzx_r32_r8(_RAX, _RAX)
            _xpush(e, _RAX)
        # --- f32/f64 Comparisons (0x5B..0x66) ---
        elif op >= 0x5B and op <= 0x66:
            var is_f64 = op >= 0x61
            var sub = Int(op - 0x61) if is_f64 else Int(op - 0x5B)
            _xpop(e, _RCX)
            _xpop(e, _RAX)
            depth -= 1
            if is_f64:
                e.movq_xmm_r64(0, _RAX)
                e.movq_xmm_r64(1, _RCX)
            else:
                e.movd_xmm_r32(0, _RAX)
                e.movd_xmm_r32(1, _RCX)
            if sub == 2 or sub == 4:
                # lt / le: compare (b, a) so unordered PF=1 makes A/AE cleanly false!
                e.ucomis(is_f64, 1, 0)
                e.setcc(_CC_A if sub == 2 else _CC_AE, _RAX)
                e.movzx_r32_r8(_RAX, _RAX)
            elif sub == 3 or sub == 5:
                e.ucomis(is_f64, 0, 1)
                e.setcc(_CC_A if sub == 3 else _CC_AE, _RAX)
                e.movzx_r32_r8(_RAX, _RAX)
            elif sub == 0:  # eq: ZF=1 and PF=0
                e.ucomis(is_f64, 0, 1)
                e.setcc(_CC_E, _RAX)
                e.setcc(_CC_NP, _RCX)
                e.and_rr32(_RAX, _RCX)
                e.movzx_r32_r8(_RAX, _RAX)
            else:  # ne: ZF=0 or PF=1
                e.ucomis(is_f64, 0, 1)
                e.setcc(_CC_NE, _RAX)
                e.setcc(_CC_P, _RCX)
                e.or_rr32(_RAX, _RCX)
                e.movzx_r32_r8(_RAX, _RAX)
            _xpush(e, _RAX)
        # --- i32 ALU (0x67..0x78) ---
        elif op == 0x67:  # i32.clz
            _xpop(e, _RCX)
            e.test_rr32(_RCX, _RCX)
            var p_z = e.jcc_rel32(_CC_E)
            e.bsr(False, _RAX, _RCX)
            e.xor_ri32(_RAX, 31)
            var p_d = e.jmp_rel32()
            e.patch_rel32(p_z, e.pc())
            e.mov_ri32(_RAX, 32)
            e.patch_rel32(p_d, e.pc())
            _xpush(e, _RAX)
        elif op == 0x68:  # i32.ctz
            _xpop(e, _RCX)
            e.test_rr32(_RCX, _RCX)
            var p_z = e.jcc_rel32(_CC_E)
            e.bsf(False, _RAX, _RCX)
            var p_d = e.jmp_rel32()
            e.patch_rel32(p_z, e.pc())
            e.mov_ri32(_RAX, 32)
            e.patch_rel32(p_d, e.pc())
            _xpush(e, _RAX)
        elif op == 0x69:  # i32.popcnt
            _xpop(e, _RAX)
            e.mov_rr32(_RAX, _RAX)
            _xpopcnt64(e)
            _xpush(e, _RAX)
        elif op >= 0x6A and op <= 0x78:
            _xpop(e, _RCX)
            _xpop(e, _RAX)
            depth -= 1
            if op == 0x6A:
                e.add_rr32(_RAX, _RCX)
            elif op == 0x6B:
                e.sub_rr32(_RAX, _RCX)
            elif op == 0x6C:
                e.imul_rr(False, _RAX, _RCX)
            elif op == 0x6D:  # i32.div_s
                e.test_rr32(_RCX, _RCX)
                var p_nz = e.jcc_rel32(_CC_NE)
                _xtrap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_pc)
                e.patch_rel32(p_nz, e.pc())
                e.mov_ri32(_RDX, UInt32(0x80000000))
                e.cmp_rr32(_RAX, _RDX)
                var p_o1 = e.jcc_rel32(_CC_NE)
                e.cmp_ri32(_RCX, -1)
                var p_o2 = e.jcc_rel32(_CC_NE)
                _xtrap(e, WASM_TRAP_INT_OVERFLOW, trap_exit_pc)
                e.patch_rel32(p_o1, e.pc())
                e.patch_rel32(p_o2, e.pc())
                e.cdq()
                e.idiv(False, _RCX)
                e.mov_rr32(_RAX, _RAX)
            elif op == 0x6E:  # i32.div_u
                e.test_rr32(_RCX, _RCX)
                var p_nz = e.jcc_rel32(_CC_NE)
                _xtrap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_pc)
                e.patch_rel32(p_nz, e.pc())
                e.xor_rr32(_RDX, _RDX)
                e.div(False, _RCX)
                e.mov_rr32(_RAX, _RAX)
            elif op == 0x6F:  # i32.rem_s (INT32_MIN % -1 == 0 without #DE!)
                e.test_rr32(_RCX, _RCX)
                var p_nz = e.jcc_rel32(_CC_NE)
                _xtrap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_pc)
                e.patch_rel32(p_nz, e.pc())
                e.cmp_ri32(_RCX, -1)
                var p_not_m1 = e.jcc_rel32(_CC_NE)
                e.xor_rr32(_RAX, _RAX)
                var p_rem_done = e.jmp_rel32()
                e.patch_rel32(p_not_m1, e.pc())
                e.cdq()
                e.idiv(False, _RCX)
                e.mov_rr32(_RAX, _RDX)
                e.patch_rel32(p_rem_done, e.pc())
            elif op == 0x70:  # i32.rem_u
                e.test_rr32(_RCX, _RCX)
                var p_nz = e.jcc_rel32(_CC_NE)
                _xtrap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_pc)
                e.patch_rel32(p_nz, e.pc())
                e.xor_rr32(_RDX, _RDX)
                e.div(False, _RCX)
                e.mov_rr32(_RAX, _RDX)
            elif op == 0x71:
                e.and_rr32(_RAX, _RCX)
            elif op == 0x72:
                e.or_rr32(_RAX, _RCX)
            elif op == 0x73:
                e.xor_rr32(_RAX, _RCX)
            elif op == 0x74:
                e.shift_cl(False, 4, _RAX)
            elif op == 0x75:
                e.shift_cl(False, 7, _RAX)
            elif op == 0x76:
                e.shift_cl(False, 5, _RAX)
            elif op == 0x77:
                e.shift_cl(False, 0, _RAX)
            elif op == 0x78:
                e.shift_cl(False, 1, _RAX)
            _xpush(e, _RAX)
        # --- i64 ALU (0x79..0x8A) ---
        elif op == 0x79:  # i64.clz
            _xpop(e, _RCX)
            e.test_rr64(_RCX, _RCX)
            var p_z = e.jcc_rel32(_CC_E)
            e.bsr(True, _RAX, _RCX)
            e.xor_ri64(_RAX, 63)
            var p_d = e.jmp_rel32()
            e.patch_rel32(p_z, e.pc())
            e.mov_ri32(_RAX, 64)
            e.patch_rel32(p_d, e.pc())
            _xpush(e, _RAX)
        elif op == 0x7A:  # i64.ctz
            _xpop(e, _RCX)
            e.test_rr64(_RCX, _RCX)
            var p_z = e.jcc_rel32(_CC_E)
            e.bsf(True, _RAX, _RCX)
            var p_d = e.jmp_rel32()
            e.patch_rel32(p_z, e.pc())
            e.mov_ri32(_RAX, 64)
            e.patch_rel32(p_d, e.pc())
            _xpush(e, _RAX)
        elif op == 0x7B:  # i64.popcnt
            _xpop(e, _RAX)
            _xpopcnt64(e)
            _xpush(e, _RAX)
        elif op >= 0x7C and op <= 0x8A:
            _xpop(e, _RCX)
            _xpop(e, _RAX)
            depth -= 1
            if op == 0x7C:
                e.add_rr64(_RAX, _RCX)
            elif op == 0x7D:
                e.sub_rr64(_RAX, _RCX)
            elif op == 0x7E:
                e.imul_rr(True, _RAX, _RCX)
            elif op == 0x7F:  # i64.div_s
                e.test_rr64(_RCX, _RCX)
                var p_nz = e.jcc_rel32(_CC_NE)
                _xtrap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_pc)
                e.patch_rel32(p_nz, e.pc())
                e.mov_ri64(_RDX, UInt64(0x8000000000000000))
                e.cmp_rr64(_RAX, _RDX)
                var p_o1 = e.jcc_rel32(_CC_NE)
                e.cmp_ri64(_RCX, -1)
                var p_o2 = e.jcc_rel32(_CC_NE)
                _xtrap(e, WASM_TRAP_INT_OVERFLOW, trap_exit_pc)
                e.patch_rel32(p_o1, e.pc())
                e.patch_rel32(p_o2, e.pc())
                e.cqo()
                e.idiv(True, _RCX)
            elif op == 0x80:  # i64.div_u
                e.test_rr64(_RCX, _RCX)
                var p_nz = e.jcc_rel32(_CC_NE)
                _xtrap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_pc)
                e.patch_rel32(p_nz, e.pc())
                e.xor_rr32(_RDX, _RDX)
                e.div(True, _RCX)
            elif op == 0x81:  # i64.rem_s
                e.test_rr64(_RCX, _RCX)
                var p_nz = e.jcc_rel32(_CC_NE)
                _xtrap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_pc)
                e.patch_rel32(p_nz, e.pc())
                e.cmp_ri64(_RCX, -1)
                var p_not_m1 = e.jcc_rel32(_CC_NE)
                e.xor_rr32(_RAX, _RAX)
                var p_rd = e.jmp_rel32()
                e.patch_rel32(p_not_m1, e.pc())
                e.cqo()
                e.idiv(True, _RCX)
                e.mov_rr64(_RAX, _RDX)
                e.patch_rel32(p_rd, e.pc())
            elif op == 0x82:  # i64.rem_u
                e.test_rr64(_RCX, _RCX)
                var p_nz = e.jcc_rel32(_CC_NE)
                _xtrap(e, WASM_TRAP_DIV_BY_ZERO, trap_exit_pc)
                e.patch_rel32(p_nz, e.pc())
                e.xor_rr32(_RDX, _RDX)
                e.div(True, _RCX)
                e.mov_rr64(_RAX, _RDX)
            elif op == 0x83:
                e.and_rr64(_RAX, _RCX)
            elif op == 0x84:
                e.or_rr64(_RAX, _RCX)
            elif op == 0x85:
                e.xor_rr64(_RAX, _RCX)
            elif op == 0x86:
                e.shift_cl(True, 4, _RAX)
            elif op == 0x87:
                e.shift_cl(True, 7, _RAX)
            elif op == 0x88:
                e.shift_cl(True, 5, _RAX)
            elif op == 0x89:
                e.shift_cl(True, 0, _RAX)
            elif op == 0x8A:
                e.shift_cl(True, 1, _RAX)
            _xpush(e, _RAX)
        # --- f32 Ops (0x8B..0x98) ---
        elif op >= 0x8B and op <= 0x91:
            _xpop(e, _RAX)
            if op == 0x8B:  # abs
                e.mov_ri32(_RCX, UInt32(0x7FFFFFFF))
                e.and_rr32(_RAX, _RCX)
            elif op == 0x8C:  # neg
                e.mov_ri32(_RCX, UInt32(0x80000000))
                e.xor_rr32(_RAX, _RCX)
            else:
                e.movd_xmm_r32(0, _RAX)
                if op == 0x8D:
                    e.rounds(False, 0, 0, 2)  # ceil
                elif op == 0x8E:
                    e.rounds(False, 0, 0, 1)  # floor
                elif op == 0x8F:
                    e.rounds(False, 0, 0, 3)  # trunc
                elif op == 0x90:
                    e.rounds(False, 0, 0, 0)  # nearest
                elif op == 0x91:
                    e.sse_bin(False, 0x51, 0, 0)  # sqrt
                e.movd_r32_xmm(_RAX, 0)
            _xpush(e, _RAX)
        elif op >= 0x92 and op <= 0x98:
            _xpop(e, _RCX)
            _xpop(e, _RAX)
            depth -= 1
            if op == 0x98:  # copysign
                e.mov_ri32(_RDX, UInt32(0x7FFFFFFF))
                e.and_rr32(_RAX, _RDX)
                e.mov_ri32(_R10, UInt32(0x80000000))
                e.and_rr32(_RCX, _R10)
                e.or_rr32(_RAX, _RCX)
            else:
                e.movd_xmm_r32(0, _RAX)
                e.movd_xmm_r32(1, _RCX)
                if op == 0x96:
                    _xemit_fp_minmax(e, False, False)
                elif op == 0x97:
                    _xemit_fp_minmax(e, False, True)
                else:
                    if op == 0x92:
                        e.sse_bin(False, 0x58, 0, 1)
                    elif op == 0x93:
                        e.sse_bin(False, 0x5C, 0, 1)
                    elif op == 0x94:
                        e.sse_bin(False, 0x59, 0, 1)
                    elif op == 0x95:
                        e.sse_bin(False, 0x5E, 0, 1)
                    e.movd_r32_xmm(_RAX, 0)
            _xpush(e, _RAX)
        # --- f64 Ops (0x99..0xA6) ---
        elif op >= 0x99 and op <= 0x9F:
            _xpop(e, _RAX)
            if op == 0x99:
                e.mov_ri64(_RCX, UInt64(0x7FFFFFFFFFFFFFFF))
                e.and_rr64(_RAX, _RCX)
            elif op == 0x9A:
                e.mov_ri64(_RCX, UInt64(0x8000000000000000))
                e.xor_rr64(_RAX, _RCX)
            else:
                e.movq_xmm_r64(0, _RAX)
                if op == 0x9B:
                    e.rounds(True, 0, 0, 2)
                elif op == 0x9C:
                    e.rounds(True, 0, 0, 1)
                elif op == 0x9D:
                    e.rounds(True, 0, 0, 3)
                elif op == 0x9E:
                    e.rounds(True, 0, 0, 0)
                elif op == 0x9F:
                    e.sse_bin(True, 0x51, 0, 0)
                e.movq_r64_xmm(_RAX, 0)
            _xpush(e, _RAX)
        elif op >= 0xA0 and op <= 0xA6:
            _xpop(e, _RCX)
            _xpop(e, _RAX)
            depth -= 1
            if op == 0xA6:
                e.mov_ri64(_RDX, UInt64(0x7FFFFFFFFFFFFFFF))
                e.and_rr64(_RAX, _RDX)
                e.mov_ri64(_R10, UInt64(0x8000000000000000))
                e.and_rr64(_RCX, _R10)
                e.or_rr64(_RAX, _RCX)
            else:
                e.movq_xmm_r64(0, _RAX)
                e.movq_xmm_r64(1, _RCX)
                if op == 0xA4:
                    _xemit_fp_minmax(e, True, False)
                elif op == 0xA5:
                    _xemit_fp_minmax(e, True, True)
                else:
                    if op == 0xA0:
                        e.sse_bin(True, 0x58, 0, 1)
                    elif op == 0xA1:
                        e.sse_bin(True, 0x5C, 0, 1)
                    elif op == 0xA2:
                        e.sse_bin(True, 0x59, 0, 1)
                    elif op == 0xA3:
                        e.sse_bin(True, 0x5E, 0, 1)
                    e.movq_r64_xmm(_RAX, 0)
            _xpush(e, _RAX)
        # --- Conversions & Sign-Extension (0xA7..0xC4) ---
        elif op == 0xA7:  # i32.wrap_i64
            _xpop(e, _RAX)
            e.mov_rr32(_RAX, _RAX)
            _xpush(e, _RAX)
        elif op >= 0xA8 and op <= 0xAB:
            _xpop(e, _RAX)
            var is_f64 = op == 0xAA or op == 0xAB
            var is_signed = op == 0xA8 or op == 0xAA
            if is_f64:
                e.movq_xmm_r64(0, _RAX)
            else:
                e.movd_xmm_r32(0, _RAX)
            _xemit_fp_trunc(e, False, is_signed, is_f64, False, trap_exit_pc)
            _xpush(e, _RAX)
        elif op == 0xAC:  # i64.extend_i32_s
            _xpop(e, _RAX)
            e.movsxd_r64_r32(_RAX, _RAX)
            _xpush(e, _RAX)
        elif op == 0xAD:  # i64.extend_i32_u
            _xpop(e, _RAX)
            e.mov_rr32(_RAX, _RAX)
            _xpush(e, _RAX)
        elif op >= 0xAE and op <= 0xB1:
            _xpop(e, _RAX)
            var is_f64 = op == 0xB0 or op == 0xB1
            var is_signed = op == 0xAE or op == 0xB0
            if is_f64:
                e.movq_xmm_r64(0, _RAX)
            else:
                e.movd_xmm_r32(0, _RAX)
            _xemit_fp_trunc(e, True, is_signed, is_f64, False, trap_exit_pc)
            _xpush(e, _RAX)
        elif op >= 0xB2 and op <= 0xB5:  # f32.convert_i{32,64}_{s,u}
            _xpop(e, _RAX)
            if op == 0xB2:  # i32_s
                e.cvtsi2s(False, False, 0, _RAX)
            elif op == 0xB3:  # i32_u (zero-extended in rax -> convert as i64!)
                e.mov_rr32(_RAX, _RAX)
                e.cvtsi2s(False, True, 0, _RAX)
            elif op == 0xB4:  # i64_s
                e.cvtsi2s(False, True, 0, _RAX)
            else:  # i64_u
                e.test_rr64(_RAX, _RAX)
                var p_neg = e.jcc_rel32(_CC_L)
                e.cvtsi2s(False, True, 0, _RAX)
                var p_d = e.jmp_rel32()
                e.patch_rel32(p_neg, e.pc())
                e.mov_rr64(_RCX, _RAX)
                e.shift_imm(True, 5, _RAX, 1)
                e.mov_ri32(_RDX, 1)
                e.and_rr64(_RCX, _RDX)
                e.or_rr64(_RAX, _RCX)
                e.cvtsi2s(False, True, 0, _RAX)
                e.sse_bin(False, 0x58, 0, 0)
                e.patch_rel32(p_d, e.pc())
            e.movd_r32_xmm(_RAX, 0)
            _xpush(e, _RAX)
        elif op == 0xB6:  # f32.demote_f64
            _xpop(e, _RAX)
            e.movq_xmm_r64(0, _RAX)
            e.cvtsd2ss(0, 0)
            e.movd_r32_xmm(_RAX, 0)
            _xpush(e, _RAX)
        elif op >= 0xB7 and op <= 0xBA:  # f64.convert_i{32,64}_{s,u}
            _xpop(e, _RAX)
            if op == 0xB7:
                e.cvtsi2s(True, False, 0, _RAX)
            elif op == 0xB8:
                e.mov_rr32(_RAX, _RAX)
                e.cvtsi2s(True, True, 0, _RAX)
            elif op == 0xB9:
                e.cvtsi2s(True, True, 0, _RAX)
            else:  # i64_u
                e.test_rr64(_RAX, _RAX)
                var p_neg = e.jcc_rel32(_CC_L)
                e.cvtsi2s(True, True, 0, _RAX)
                var p_d = e.jmp_rel32()
                e.patch_rel32(p_neg, e.pc())
                e.mov_rr64(_RCX, _RAX)
                e.shift_imm(True, 5, _RAX, 1)
                e.mov_ri32(_RDX, 1)
                e.and_rr64(_RCX, _RDX)
                e.or_rr64(_RAX, _RCX)
                e.cvtsi2s(True, True, 0, _RAX)
                e.sse_bin(True, 0x58, 0, 0)
                e.patch_rel32(p_d, e.pc())
            e.movq_r64_xmm(_RAX, 0)
            _xpush(e, _RAX)
        elif op == 0xBB:  # f64.promote_f32
            _xpop(e, _RAX)
            e.movd_xmm_r32(0, _RAX)
            e.cvtss2sd(0, 0)
            e.movq_r64_xmm(_RAX, 0)
            _xpush(e, _RAX)
        elif op >= 0xBC and op <= 0xBF:  # reinterpret
            pass
        elif op == 0xC0:  # i32.extend8_s
            _xpop(e, _RAX)
            e.movsx_r32_r8(_RAX, _RAX)
            _xpush(e, _RAX)
        elif op == 0xC1:  # i32.extend16_s
            _xpop(e, _RAX)
            e.movsx_r32_r16(_RAX, _RAX)
            _xpush(e, _RAX)
        elif op == 0xC2:  # i64.extend8_s
            _xpop(e, _RAX)
            e.movsx_r64_r8(_RAX, _RAX)
            _xpush(e, _RAX)
        elif op == 0xC3:  # i64.extend16_s
            _xpop(e, _RAX)
            e.movsx_r64_r16(_RAX, _RAX)
            _xpush(e, _RAX)
        elif op == 0xC4:  # i64.extend32_s
            _xpop(e, _RAX)
            e.movsxd_r64_r32(_RAX, _RAX)
            _xpush(e, _RAX)
        # --- Wasm 2.0 0xFC Prefix ---
        elif op == 0xFC:
            var sub = Int(jit_read_u32_leb(code, pc))
            if sub >= 0 and sub <= 7:
                _xpop(e, _RAX)
                var dst_i64 = sub >= 4
                var src_f64 = (sub & 2) != 0
                var is_signed = (sub & 1) == 0
                if src_f64:
                    e.movq_xmm_r64(0, _RAX)
                else:
                    e.movd_xmm_r32(0, _RAX)
                _xemit_fp_trunc(e, dst_i64, is_signed, src_f64, True, trap_exit_pc)
                _xpush(e, _RAX)
            elif sub == 10 or sub == 11:
                lcache.invalidate()
                if sub == 10:
                    pc += 2
                else:
                    pc += 1
                if win64_abi:
                    # Microsoft x64 ABI: RCX=ctx, RDX=op, R8=dst, R9=src_or_val, [RSP+32]=n (32B shadow + 16B align)
                    _xpop(e, _R10)  # n (5th arg)
                    _xpop(e, _R9)   # src or val (4th arg)
                    _xpop(e, _R8)   # dst (3rd arg)
                    depth -= 3
                    e.mov_mr64(_R15, JCTX_FUEL, _R12)
                    e.mov_rr32(_R10, _R10)
                    e.mov_rr32(_R9, _R9)
                    e.mov_rr32(_R8, _R8)
                    e.mov_ri32(_RDX, UInt32(JIT_BULK_OP_COPY if sub == 10 else JIT_BULK_OP_FILL))
                    e.mov_rr64(_RCX, _R15)
                    e.sub_ri64(_RSP, 48)
                    e.mov_mr64(_RSP, 32, _R10)
                    e.mov_rm64(_R11, _R15, JCTX_MEM_BULK_FN)
                    e.call_reg(_R11)
                    e.add_ri64(_RSP, 48)
                else:
                    _xpop(e, _R8)   # n
                    _xpop(e, _RCX)  # src or val
                    _xpop(e, _RDX)  # dst
                    depth -= 3
                    e.mov_mr64(_R15, JCTX_FUEL, _R12)
                    e.mov_rr32(_R8, _R8)
                    e.mov_rr32(_RCX, _RCX)
                    e.mov_rr32(_RDX, _RDX)
                    e.mov_ri32(_RSI, UInt32(JIT_BULK_OP_COPY if sub == 10 else JIT_BULK_OP_FILL))
                    e.mov_rr64(_RDI, _R15)
                    e.mov_rm64(_R11, _R15, JCTX_MEM_BULK_FN)
                    e.call_reg(_R11)
                e.mov_rm64(_R12, _R15, JCTX_FUEL)
                e.test_rr64(_RAX, _RAX)
                var p_ok = e.jcc_rel32(_CC_E)
                e.jmp_to(trap_exit_pc)
                e.patch_rel32(p_ok, e.pc())
            else:
                ok = False
                break
        # --- Wasm 2.0 0xFD Prefix: Native x86_64 SSE2/SSE4.1 SIMD `v128` Core Subset ---
        elif op == 0xFD:
            var sub = Int(jit_read_u32_leb(code, pc))
            if sub == 0:  # v128.load
                _ = jit_read_u32_leb(code, pc)  # align
                var off = jit_read_u32_leb(code, pc)
                _xpop(e, _RAX)
                depth -= 1
                _xmem_addr_checked(e, off, 16, trap_exit_pc)
                e.movdqu_xm(0, _RAX, 0)
                _xpush_xmm(e, 0)
                depth += 2
                v128_depths.append(depth)
            elif sub == 11:  # v128.store
                _ = jit_read_u32_leb(code, pc)  # align
                var off = jit_read_u32_leb(code, pc)
                _xpop_xmm(e, 0)
                _xpop(e, _RAX)
                depth -= 3
                _x64_trim_v128_depths(v128_depths, depth)
                _xmem_addr_checked(e, off, 16, trap_exit_pc)
                e.movdqu_mx(_RAX, 0, 0)
            elif sub == 12:  # v128.const
                if pc + 16 > clen:
                    ok = False
                    break
                var lo = jit_read_u64_le(code, pc)
                var hi = jit_read_u64_le(code, pc)
                e.mov_ri64(_RAX, lo)
                e.mov_mr64(_RBX, 0, _RAX)
                e.mov_ri64(_RAX, hi)
                e.mov_mr64(_RBX, 8, _RAX)
                e.add_ri64(_RBX, 16)
                depth += 2
                v128_depths.append(depth)
            elif sub == 17 or sub == 19:  # i32x4.splat / f32x4.splat
                _xpop(e, _RAX)
                depth -= 1
                e.movd_xmm_r32(0, _RAX)
                e.pshufd(0, 0, 0x00)
                _xpush_xmm(e, 0)
                depth += 2
                v128_depths.append(depth)
            elif sub == 27 or sub == 31:  # i32x4.extract_lane / f32x4.extract_lane
                if pc >= clen:
                    ok = False
                    break
                var lane = code[pc]
                pc += 1
                if lane >= 4:
                    ok = False
                    break
                _xpop_xmm(e, 0)
                depth -= 2
                _x64_trim_v128_depths(v128_depths, depth)
                if lane != 0:
                    e.pshufd(0, 0, lane)
                e.movd_r32_xmm(_RAX, 0)
                _xpush(e, _RAX)
                depth += 1
            elif sub == 28 or sub == 32:  # i32x4.replace_lane / f32x4.replace_lane
                if pc >= clen:
                    ok = False
                    break
                var lane = code[pc]
                pc += 1
                if lane >= 4:
                    ok = False
                    break
                _xpop(e, _RAX)
                _xpop_xmm(e, 0)
                depth -= 3
                _x64_trim_v128_depths(v128_depths, depth)
                e.pinsrd(0, _RAX, lane)
                _xpush_xmm(e, 0)
                depth += 2
                v128_depths.append(depth)
            elif sub == 77:  # v128.not
                _xpop_xmm(e, 0)
                e.sse_int_xx(0x76, 1, 1)  # pcmpeqd xmm1, xmm1 (all 1s)
                e.sse_int_xx(0xEF, 0, 1)  # pxor xmm0, xmm1
                _xpush_xmm(e, 0)
            elif sub == 224:  # f32x4.abs
                _xpop_xmm(e, 0)
                e.mov_ri32(_RAX, UInt32(0x7FFFFFFF))
                e.movd_xmm_r32(1, _RAX)
                e.pshufd(1, 1, 0x00)
                e.sse_ps_xx(0x54, 0, 1)  # andps xmm0, xmm1
                _xpush_xmm(e, 0)
            elif sub == 225:  # f32x4.neg
                _xpop_xmm(e, 0)
                e.mov_ri32(_RAX, UInt32(0x80000000))
                e.movd_xmm_r32(1, _RAX)
                e.pshufd(1, 1, 0x00)
                e.sse_ps_xx(0x57, 0, 1)  # xorps xmm0, xmm1
                _xpush_xmm(e, 0)
            elif sub == 227:  # f32x4.sqrt
                _xpop_xmm(e, 0)
                e.sse_ps_xx(0x51, 0, 0)  # sqrtps xmm0, xmm0
                _xpush_xmm(e, 0)
            elif (
                sub == 78
                or sub == 80
                or sub == 81
                or sub == 174
                or sub == 177
                or sub == 181
                or (sub >= 228 and sub <= 233)
            ):
                _xpop_xmm(e, 1)  # b
                _xpop_xmm(e, 0)  # a
                depth -= 4
                _x64_trim_v128_depths(v128_depths, depth)
                if sub == 78:
                    e.sse_int_xx(0xDB, 0, 1)  # pand
                elif sub == 80:
                    e.sse_int_xx(0xEB, 0, 1)  # por
                elif sub == 81:
                    e.sse_int_xx(0xEF, 0, 1)  # pxor
                elif sub == 174:
                    e.sse_int_xx(0xFE, 0, 1)  # paddd
                elif sub == 177:
                    e.sse_int_xx(0xFA, 0, 1)  # psubd
                elif sub == 181:
                    e.pmulld(0, 1)
                elif sub == 228:
                    e.sse_ps_xx(0x58, 0, 1)  # addps
                elif sub == 229:
                    e.sse_ps_xx(0x5C, 0, 1)  # subps
                elif sub == 230:
                    e.sse_ps_xx(0x59, 0, 1)  # mulps
                elif sub == 231:
                    e.sse_ps_xx(0x5E, 0, 1)  # divps
                elif sub == 232:  # f32x4.min (exact Wasm NaN & -0.0 semantics)
                    e.movaps_xx(2, 0)
                    e.sse_ps_xx(0x5D, 2, 1)  # minps(a, b)
                    e.sse_ps_xx(0x5D, 1, 0)  # minps(b, a)
                    e.sse_ps_xx(0x56, 2, 1)  # orps
                    e.movaps_xx(0, 2)
                else:  # f32x4.max (exact Wasm NaN & +0.0 semantics)
                    e.movaps_xx(2, 0)
                    e.sse_ps_xx(0x5F, 2, 1)  # maxps(a, b)
                    e.sse_ps_xx(0x5F, 1, 0)  # maxps(b, a)
                    e.cmpps(0, 2, 3)         # cmpunordps(a, maxps(a,b))
                    e.sse_ps_xx(0x54, 2, 1)  # andps
                    e.sse_ps_xx(0x56, 2, 0)  # orps
                    e.movaps_xx(0, 2)
                _xpush_xmm(e, 0)
                depth += 2
                v128_depths.append(depth)
            elif sub == 82:  # v128.bitselect(v1, v2, c)
                _xpop_xmm(e, 2)  # c
                _xpop_xmm(e, 1)  # v2
                _xpop_xmm(e, 0)  # v1
                depth -= 6
                _x64_trim_v128_depths(v128_depths, depth)
                e.sse_int_xx(0xDB, 0, 2)  # v1 & c
                e.sse_int_xx(0xDF, 2, 1)  # ~c & v2
                e.sse_int_xx(0xEB, 0, 2)  # (v1 & c) | (v2 & ~c)
                _xpush_xmm(e, 0)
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
        var need_bytes = UInt32((max_depth + 4) * 8)
        e.bytes[vstk_need_imm_off] = UInt8(need_bytes & 0xFF)
        e.bytes[vstk_need_imm_off + 1] = UInt8((need_bytes >> 8) & 0xFF)
        e.bytes[vstk_need_imm_off + 2] = UInt8((need_bytes >> 16) & 0xFF)
        e.bytes[vstk_need_imm_off + 3] = UInt8((need_bytes >> 24) & 0xFF)

    if not ok or len(ctrl) != 0:
        while len(e.bytes) > saved_pc:
            _ = e.bytes.pop()
        return False
    return True


def jit_compile_x86_64(mod: WasmJitModuleInput, win64_abi: Bool = False) -> WasmJitCompiledModule:
    """Compiles a validated `WasmJitModuleInput` into a native System V AMD64 (or Microsoft x64 when
    `win64_abi=True`) `WasmJitCompiledModule`."""
    var out = WasmJitCompiledModule("x86_64", win64_abi=win64_abi)
    var n_imports = len(mod.import_type_indices)
    var n_defs = len(mod.functions)
    var n_total = n_imports + n_defs

    out.canonical_func_types = List[Int64](capacity=n_total)
    for fi in range(n_total):
        out.canonical_func_types.append(Int64(mod.canonical_type_id(mod.func_type_idx(fi))))

    var e = X86_64Emitter(capacity=max(512, n_defs * 256))

    # 1. Trampoline Entry:
    #    SysV AMD64: `def(ctx_addr: rdi, target_fn_addr: rsi) -> eax`
    #    Win64 x64:  `def(ctx_addr: rcx, target_fn_addr: rdx) -> eax`
    out.trampoline_offset = e.pc()
    if win64_abi:
        # Save Microsoft x64 callee-saved GPRs: RBP, RBX, RDI, RSI, R12..R15 (8*8 = 64B)
        # + 8B return address + 40B (32B shadow space + 8B alignment) = 112B -> 16-byte aligned!
        e.push(_RBP)
        e.push(_RBX)
        e.push(_RDI)
        e.push(_RSI)
        e.push(_R12)
        e.push(_R13)
        e.push(_R14)
        e.push(_R15)
        e.sub_ri64(_RSP, 40)
        e.mov_rr64(_R15, _RCX)
    else:
        e.push(_RBP)
        e.push(_RBX)
        e.push(_R12)
        e.push(_R13)
        e.push(_R14)
        e.push(_R15)
        e.sub_ri64(_RSP, 8)  # 6*8 + 8 + 8(ret) = 64 -> 16-byte aligned!
        e.mov_rr64(_R15, _RDI)

    e.mov_mr64(_R15, JCTX_ENTRY_SP, _RSP)
    e.mov_rm64(_R14, _R15, JCTX_MEM_BASE)
    e.mov_rm64(_R13, _R15, JCTX_MEM_SIZE)
    e.mov_rm64(_R12, _R15, JCTX_FUEL)
    e.mov_rm64(_RBX, _R15, JCTX_VSTACK_PTR)

    if win64_abi:
        e.call_reg(_RDX)
    else:
        e.call_reg(_RSI)

    # Normal return
    e.mov_mr64(_R15, JCTX_FUEL, _R12)
    e.mov_mr64(_R15, JCTX_VSTACK_PTR, _RBX)
    e.xor_rr32(_RAX, _RAX)
    e.mov_mr64(_R15, JCTX_TRAP_CODE, _RAX)
    var p_restore = e.jmp_rel32()

    # 2. Shared `trap_exit` stub (`eax` = trap_code)
    var trap_exit_pc = e.pc()
    e.mov_mr64(_R15, JCTX_TRAP_CODE, _RAX)
    e.mov_mr64(_R15, JCTX_FUEL, _R12)
    e.xor_rr32(_RCX, _RCX)
    e.mov_mr64(_R15, JCTX_CALL_DEPTH, _RCX)
    e.mov_rm64(_RSP, _R15, JCTX_ENTRY_SP)

    # Shared restore
    e.patch_rel32(p_restore, e.pc())
    if win64_abi:
        e.add_ri64(_RSP, 40)
        e.pop(_R15)
        e.pop(_R14)
        e.pop(_R13)
        e.pop(_R12)
        e.pop(_RSI)
        e.pop(_RDI)
        e.pop(_RBX)
        e.pop(_RBP)
    else:
        e.add_ri64(_RSP, 8)
        e.pop(_R15)
        e.pop(_R14)
        e.pop(_R13)
        e.pop(_R12)
        e.pop(_RBX)
        e.pop(_RBP)
    e.ret()

    # 3. Compile every defined Wasm function
    out.func_entry_offsets = List[Int](length=n_defs, fill=-1)
    var call_patches = List[Tuple[Int, Int]]()
    for fi in range(n_defs):
        var fn_pc = e.pc()
        var pre_patches = len(call_patches)
        if _compile_x64_func(e, mod, fi, trap_exit_pc, call_patches, win64_abi):
            out.func_entry_offsets[fi] = fn_pc
            out.compiled_func_count += 1
        else:
            out.func_entry_offsets[fi] = -1
            out.fallback_func_count += 1
            while len(call_patches) > pre_patches:
                _ = call_patches.pop()

    # 4. Patch intra-module direct `call rel32` / tail `jmp rel32` targets
    var all_patches_ok = True
    for pi in range(len(call_patches)):
        var disp_off = call_patches[pi][0]
        var callee_local = call_patches[pi][1]
        if callee_local < 0 or callee_local >= n_defs or out.func_entry_offsets[callee_local] < 0:
            all_patches_ok = False
            break
        e.patch_rel32(disp_off, out.func_entry_offsets[callee_local])

    if not all_patches_ok:
        for fi in range(n_defs):
            out.func_entry_offsets[fi] = -1
        out.compiled_func_count = 0
        out.fallback_func_count = n_defs
        out.valid = False
        return out^

    out.code_bytes = e.bytes.copy()
    out.valid = out.compiled_func_count > 0
    return out^


def jit_compile_x86_64_win64(mod: WasmJitModuleInput) -> WasmJitCompiledModule:
    """Compiles `mod` using the Microsoft x64 (Win64) calling convention."""
    return jit_compile_x86_64(mod, win64_abi=True)
