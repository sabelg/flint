"""Flint Pure-Mojo 1.2 Native ARM64 + x86_64 WebAssembly 2.0 W^X JIT Backend (`flint.wasm_jit`).

Inspired by `cleverlang/clever-wasm` (Apache License v2.0 with LLVM Exceptions).
Zero C/C++ wrapper libraries; compiles validated WebAssembly 2.0 modules directly into
strict W^X (`PROT_READ|PROT_EXEC`) native machine code for `ModSandboxVm`.
"""
from std.sys.info import CompilationTarget

from flint.wasm_jit.types import (
    JIT_BULK_OP_COPY,
    JIT_BULK_OP_FILL,
    JIT_MAX_CALL_DEPTH,
    JIT_MAX_LOCALS,
    JIT_MAX_PARAMS,
    JIT_MAX_RESULTS,
    JIT_VSTACK_SLOTS,
    WASM_BT_VOID,
    WASM_TRAP_BOUNDS,
    WASM_TRAP_CAPABILITY_DENIED,
    WASM_TRAP_DIV_BY_ZERO,
    WASM_TRAP_INT_OVERFLOW,
    WASM_TRAP_INVALID_MODULE,
    WASM_TRAP_INVALID_OP,
    WASM_TRAP_MEMORY_OOB,
    WASM_TRAP_NONE,
    WASM_TRAP_OUT_OF_FUEL,
    WASM_TRAP_SIGNATURE_INVALID,
    WASM_TRAP_STACK_OVERFLOW,
    WASM_TRAP_UNREACHABLE,
    WASM_VT_EXTERNREF,
    WASM_VT_F32,
    WASM_VT_F64,
    WASM_VT_FUNCREF,
    WASM_VT_I32,
    WASM_VT_I64,
    WASM_VT_V128,
    WasmJitCtx,
    WasmJitFuncInput,
    WasmJitModuleInput,
    WasmJitTypeSig,
    jit_compute_max_stack_depth,
    jit_count_entry_bb_ops,
    jit_is_scalar_valtype,
    jit_is_supported_valtype,
    jit_sig_param_slots,
    jit_sig_result_slots,
    jit_valtype_slots,
)
from flint.wasm_jit.exec_mem import (
    WasmJitCompiledModule,
    WasmJitExecMemory,
    current_jit_arch,
    is_win64_jit_target,
    wasm_jit_host_supported,
)
from flint.wasm_jit.arm64 import Arm64Emitter, jit_compile_arm64
from flint.wasm_jit.x86_64 import X86_64Emitter, jit_compile_x86_64, jit_compile_x86_64_win64


def jit_compile_native(mod: WasmJitModuleInput) -> WasmJitCompiledModule:
    """Compiles `mod` for the active native host ISA (`aarch64`, System V `x86_64`, or Win64 `x86_64`)."""
    comptime if CompilationTarget.is_x86():
        if is_win64_jit_target():
            return jit_compile_x86_64_win64(mod)
        return jit_compile_x86_64(mod)
    elif CompilationTarget.has_neon():
        return jit_compile_arm64(mod)
    else:
        return WasmJitCompiledModule("none")
