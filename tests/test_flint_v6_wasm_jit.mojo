"""Flint v6 — Pure-Mojo Native ARM64 + x86_64 Wasm 2.0 W^X JIT Differential Test & Benchmark Suite.

Verifies `flint.wasm_jit` (`types`, `exec_mem`, `arm64`, `x86_64`) and its integration into
`ModSandboxVm` (architecture inspired by `cleverlang/clever-wasm`, Apache-2.0 with LLVM Exceptions):
  (1) Control flow (`block`/`loop`/`if`/`else`/`br`/`br_if`/`br_table`/`return`/`select`/`select t`)
      & recursive `fib(20)` + persistent globals: 100% differential parity (Interpreter vs Native JIT).
  (2) Full `i32` & `i64` ALU, bit-counts (`clz`/`ctz`/`popcnt`), rotates, checked `div`/`rem`
      (`INT_MIN % -1 == 0`), and Wasm 2.0 sign-extension (`0xC0..0xC4`).
  (3) Full `f32` & `f64` IEEE-754 ops (including ties-to-even `nearest`, NaN-propagating `min`/`max`,
      `copysign`), trapping `trunc`, and Wasm 2.0 saturating `trunc_sat` (`0xFC 0..7`).
  (4) Linear memory loads/stores (8/16/32/64 signed/unsigned), `memory.size`, `memory.grow`
      (including per-call page cap), and Wasm 2.0 bulk-memory `memory.copy` (overlapping) & `memory.fill`.
  (5) `call_indirect` table dispatch + exact trap-code parity (OOB -> `TRAP_BOUNDS`,
      null slot -> `TRAP_UNREACHABLE`, signature mismatch -> `TRAP_INVALID_OP`).
  (6) Security & trap parity: `unreachable`, `/0`, `INT32_MIN/-1`, `INT64_MIN/-1`, linear memory OOB,
      32-bit wraparound attack (`0xFFFFFFF0 + 16`), `out_of_fuel`, and recursion `stack_overflow`.
  (7) Live ECS `World` + `PodComponentSchema` host-import calls & capability denial from native JIT.
  (8) Pure-Mojo x86_64 JIT compiler verification (multi-function compilation, offsets, canonical types).
  (9) Live native JIT vs Interpreter benchmark (`fib(26)` + 100k tight loop).
"""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true
from std.time import perf_counter_ns

from flint.app.mod_sandbox import (
    MOD_CAP_ALL,
    MOD_CAP_ECS_READ,
    MOD_CAP_LOG,
    MOD_CAP_NONE,
    ModManifest,
    ModSandboxVm,
    TRAP_BOUNDS,
    TRAP_CAPABILITY_DENIED,
    TRAP_DIV_BY_ZERO,
    TRAP_INT_OVERFLOW,
    TRAP_INVALID_MODULE,
    TRAP_INVALID_OP,
    TRAP_MEMORY_OOB,
    TRAP_NONE,
    TRAP_OUT_OF_FUEL,
    TRAP_STACK_OVERFLOW,
    TRAP_UNREACHABLE,
    WASM_BLOCK_VOID,
    WASM_VAL_EXTERNREF,
    WASM_VAL_F32,
    WASM_VAL_F64,
    WASM_VAL_FUNCREF,
    WASM_VAL_I32,
    WASM_VAL_I64,
    WASM_VAL_V128,
    WasmVal,
    sign_flmod_manifest,
    verify_flmod_manifest,
)
from flint.core.detmath import f32_bits, f64_bits
from flint.core.schema import POD_FIELD_F32, POD_FIELD_INT, PodComponentSchema, PodFieldDesc
from flint.ecs.world import Component, STORAGE_TABLE, World, comp_hash64
from flint.wasm_jit.arm64_ranges import fold_loop_addresses, required_zeroes
from flint.wasm.arena_alloc import WASM_ARENA_MAX_BLOCKS, WasmSharedArena
from flint.wasm.pcg_runtime import PCG_MAX_GRID, WasmPcgWorld, flint_pcg_finish_rows, flint_pcg_grid_res, flint_pcg_rows
from flint.wasm_jit import (
    Arm64Emitter,
    JIT_MAX_PARAMS,
    JIT_MAX_RESULTS,
    WasmJitFuncInput,
    WasmJitModuleInput,
    WasmJitTypeSig,
    X86_64Emitter,
    current_jit_arch,
    is_win64_jit_target,
    jit_compile_arm64,
    jit_compile_x86_64,
    jit_compile_x86_64_win64,
    jit_compute_max_stack_depth,
    jit_count_entry_bb_ops,
    wasm_jit_host_supported,
)
from std.memory import Pointer


# ---------------------------------------------------------------------------
# Minimal Pure-Mojo Wasm 2.0 Binary Builder Helpers
# ---------------------------------------------------------------------------

def _uleb(mut out: List[UInt8], val: Int):
    var v = UInt64(val)
    while True:
        var b = UInt8(v & 0x7F)
        v >>= 7
        if v != 0:
            out.append(b | 0x80)
        else:
            out.append(b)
            break


def _sleb32(mut out: List[UInt8], val: Int32):
    var v = Int64(val)
    while True:
        var b = UInt8(v & 0x7F)
        v >>= 7
        var done = (v == 0 and (b & 0x40) == 0) or (v == -1 and (b & 0x40) != 0)
        if done:
            out.append(b)
            break
        out.append(b | 0x80)


def _sleb64(mut out: List[UInt8], val: Int64):
    var v = val
    while True:
        var b = UInt8(v & 0x7F)
        v >>= 7
        var done = (v == 0 and (b & 0x40) == 0) or (v == -1 and (b & 0x40) != 0)
        if done:
            out.append(b)
            break
        out.append(b | 0x80)


def _f32_le(mut out: List[UInt8], v: Float32):
    var b = f32_bits(v)
    out.append(UInt8(b & 0xFF))
    out.append(UInt8((b >> 8) & 0xFF))
    out.append(UInt8((b >> 16) & 0xFF))
    out.append(UInt8((b >> 24) & 0xFF))


def _f64_le(mut out: List[UInt8], v: Float64):
    var b = f64_bits(v)
    for i in range(8):
        out.append(UInt8((b >> UInt64(i * 8)) & 0xFF))


def _push_str(mut out: List[UInt8], s: String):
    var nb = s.byte_length()
    _uleb(out, nb)
    var sb = s.as_bytes()
    for i in range(nb):
        out.append(sb[i])


def _push_sec(mut mod: List[UInt8], sec_id: UInt8, payload: List[UInt8]):
    mod.append(sec_id)
    _uleb(mod, len(payload))
    for i in range(len(payload)):
        mod.append(payload[i])


def _wasm_header() -> List[UInt8]:
    return [UInt8(0x00), 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]


def _make_single_fn_mod(
    export_name: String,
    params: List[UInt8],
    results: List[UInt8],
    locals_i32: Int,
    body_ops: List[UInt8],
    has_mem: Bool = False,
    init_pages: Int = 1,
    max_pages: Int = 4,
    locals_i64: Int = 0,
    locals_f64: Int = 0,
) -> List[UInt8]:
    var w = _wasm_header()
    # Type section
    var tsec = List[UInt8]()
    _uleb(tsec, 1)
    tsec.append(0x60)
    _uleb(tsec, len(params))
    for i in range(len(params)):
        tsec.append(params[i])
    _uleb(tsec, len(results))
    for i in range(len(results)):
        tsec.append(results[i])
    _push_sec(w, 1, tsec)
    # Function section
    var fsec: List[UInt8] = [UInt8(1), 0]
    _push_sec(w, 3, fsec)
    # Memory section (optional)
    if has_mem:
        var msec = List[UInt8]()
        _uleb(msec, 1)
        msec.append(1)
        _uleb(msec, init_pages)
        _uleb(msec, max_pages)
        _push_sec(w, 5, msec)
    # Export section
    var esec = List[UInt8]()
    _uleb(esec, 1)
    _push_str(esec, export_name)
    esec.append(0x00)
    _uleb(esec, 0)
    _push_sec(w, 7, esec)
    # Code section
    var body = List[UInt8]()
    var n_decls = (1 if locals_i32 > 0 else 0) + (1 if locals_i64 > 0 else 0)
    _uleb(body, n_decls + (1 if locals_f64 > 0 else 0))
    if locals_i32 > 0:
        _uleb(body, locals_i32)
        body.append(WASM_VAL_I32)
    if locals_i64 > 0:
        _uleb(body, locals_i64)
        body.append(WASM_VAL_I64)
    if locals_f64 > 0:
        _uleb(body, locals_f64)
        body.append(WASM_VAL_F64)
    for i in range(len(body_ops)):
        body.append(body_ops[i])
    body.append(0x0B)
    var csec = List[UInt8]()
    _uleb(csec, 1)
    _uleb(csec, len(body))
    for i in range(len(body)):
        csec.append(body[i])
    _push_sec(w, 10, csec)
    return w^


def _run_diff(
    wasm: List[UInt8],
    export_name: String,
    args: List[WasmVal],
    fuel: Int = 500_000,
    max_pages: Int = 4,
) raises -> Tuple[Int, List[WasmVal]]:
    """Runs `wasm` on BOTH Interpreter (`enable_jit=False`) and Native JIT (`enable_jit=True`),
    asserting 100% bit-identical trap codes, return values, and linear memory bytes."""
    var vm_i = ModSandboxVm(ModManifest("diff-interp", "1.0", MOD_CAP_ALL, fuel_limit=fuel, max_memory_pages=max_pages))
    vm_i.enable_jit = False
    vm_i.load_wasm(wasm, allow_unsigned=True)
    var trap_i = vm_i.call_export(export_name, args)

    var vm_j = ModSandboxVm(ModManifest("diff-jit", "1.0", MOD_CAP_ALL, fuel_limit=fuel, max_memory_pages=max_pages))
    vm_j.enable_jit = True
    vm_j.load_wasm(wasm, allow_unsigned=True)
    assert_true(vm_j.jit_module.valid)
    var trap_j = vm_j.call_export(export_name, args)

    assert_equal(trap_j, trap_i)
    assert_equal(vm_j.last_fuel_used, vm_i.last_fuel_used)
    if trap_j == TRAP_NONE:
        assert_equal(vm_j.jit_calls, 1)
        assert_equal(len(vm_j.last_results), len(vm_i.last_results))
        for k in range(len(vm_i.last_results)):
            assert_equal(vm_j.last_results[k].kind, vm_i.last_results[k].kind)
            assert_equal(vm_j.last_results[k].bits, vm_i.last_results[k].bits)
            assert_equal(vm_j.last_results[k].hi_bits, vm_i.last_results[k].hi_bits)
    assert_equal(len(vm_j.memory), len(vm_i.memory))
    for mi in range(len(vm_i.memory)):
        if vm_j.memory[mi] != vm_i.memory[mi]:
            raise Error("Memory byte mismatch at offset " + String(mi))
    return (trap_j, vm_j.last_results.copy())


# ---------------------------------------------------------------------------
# (1) Control Flow, Recursion (fib), br_table, Typed Select & Globals
# ---------------------------------------------------------------------------

def _build_fib_wasm() -> List[UInt8]:
    var ops: List[UInt8] = [
        0x20, 0x00, 0x41, 0x02, 0x48,
        0x04, WASM_VAL_I32,
          0x20, 0x00,
        0x05,
          0x20, 0x00, 0x41, 0x01, 0x6B, 0x10, 0x00,
          0x20, 0x00, 0x41, 0x02, 0x6B, 0x10, 0x00,
          0x6A,
        0x0B,
    ]
    return _make_single_fn_mod("fib", [WASM_VAL_I32], [WASM_VAL_I32], 0, ops)


def _build_sum_loop_wasm() -> List[UInt8]:
    # param 0 = n; local 1 = i, local 2 = acc
    var ops: List[UInt8] = [
        0x03, WASM_BLOCK_VOID,  # loop
          0x20, 0x01, 0x20, 0x00, 0x4E,  # i >= n?
          0x04, WASM_BLOCK_VOID,
            0x20, 0x02, 0x0F,  # return acc
          0x0B,
          0x20, 0x01, 0x41, 0x01, 0x6A, 0x22, 0x01,  # i = i + 1 (tee)
          0x20, 0x02, 0x6A, 0x21, 0x02,              # acc += i
          0x0C, 0x00,                                 # br 0 (continue loop)
        0x0B,
        0x20, 0x02,
    ]
    return _make_single_fn_mod("sum_n", [WASM_VAL_I32], [WASM_VAL_I32], 2, ops)


def test_1_control_flow_recursion_and_globals() raises:
    # Recursive fib(20) == 6765
    var fib_w = _build_fib_wasm()
    var r_fib = _run_diff(fib_w, "fib", [WasmVal.i32(20)], fuel=2_000_000)
    assert_equal(r_fib[0], TRAP_NONE)
    assert_equal(r_fib[1][0].as_i32(), Int32(6765))

    # Iterative loop sum(1..1000) == 500500
    var sum_w = _build_sum_loop_wasm()
    var r_sum = _run_diff(sum_w, "sum_n", [WasmVal.i32(1000)], fuel=500_000)
    assert_equal(r_sum[0], TRAP_NONE)
    assert_equal(r_sum[1][0].as_i32(), Int32(500500))

    # br_table 4-way switch (0->10, 1->20, 2->30, default->99) + typed select (0x1C)
    var sw_ops: List[UInt8] = [
        0x02, WASM_VAL_I32,          # outer block -> i32
          0x02, WASM_BLOCK_VOID,     # case_def
            0x02, WASM_BLOCK_VOID,   # case_2
              0x02, WASM_BLOCK_VOID, # case_1
                0x02, WASM_BLOCK_VOID, # case_0
                  0x20, 0x00,
                  0x0E, 0x03, 0x00, 0x01, 0x02, 0x03,  # br_table [0,1,2] default 3
                0x0B,
                0x41, 10, 0x0C, 0x03,
              0x0B,
              0x41, 20, 0x0C, 0x02,
            0x0B,
            0x41, 30, 0x0C, 0x01,
          0x0B,
          0x41, 0xE3, 0x00, 0x41, 0xCD, 0x00, 0x20, 0x01, 0x1C, 0x01, WASM_VAL_I32,  # select(99, 77, cond)
        0x0B,
    ]
    var sw_w = _make_single_fn_mod("sw", [WASM_VAL_I32, WASM_VAL_I32], [WASM_VAL_I32], 0, sw_ops)
    assert_equal(_run_diff(sw_w, "sw", [WasmVal.i32(0), WasmVal.i32(0)])[1][0].as_i32(), Int32(10))
    assert_equal(_run_diff(sw_w, "sw", [WasmVal.i32(1), WasmVal.i32(0)])[1][0].as_i32(), Int32(20))
    assert_equal(_run_diff(sw_w, "sw", [WasmVal.i32(2), WasmVal.i32(0)])[1][0].as_i32(), Int32(30))
    assert_equal(_run_diff(sw_w, "sw", [WasmVal.i32(5), WasmVal.i32(1)])[1][0].as_i32(), Int32(99))
    assert_equal(_run_diff(sw_w, "sw", [WasmVal.i32(5), WasmVal.i32(0)])[1][0].as_i32(), Int32(77))

    # Mutable global persistence across multiple JIT calls
    var gw = _wasm_header()
    _push_sec(gw, 1, [UInt8(1), 0x60, 1, WASM_VAL_I32, 1, WASM_VAL_I32])
    _push_sec(gw, 3, [UInt8(1), 0])
    # Global 0: mut i32 = 10
    _push_sec(gw, 6, [UInt8(1), WASM_VAL_I32, 1, 0x41, 10, 0x0B])
    var ges = List[UInt8]()
    _uleb(ges, 1); _push_str(ges, "inc"); ges.append(0); ges.append(0)
    _push_sec(gw, 7, ges)
    # global.get 0; local.get 0; i32.add; global.set 0; global.get 0; end
    _push_sec(gw, 10, [UInt8(1), 11, 0, 0x23, 0, 0x20, 0, 0x6A, 0x24, 0, 0x23, 0, 0x0B])
    var gvm = ModSandboxVm(ModManifest("g", "1.0", MOD_CAP_ALL, fuel_limit=10000))
    gvm.load_wasm(gw, allow_unsigned=True)
    assert_equal(gvm.call_export("inc", [WasmVal.i32(5)]), TRAP_NONE)
    assert_equal(gvm.last_results[0].as_i32(), Int32(15))
    assert_equal(gvm.call_export("inc", [WasmVal.i32(7)]), TRAP_NONE)
    assert_equal(gvm.last_results[0].as_i32(), Int32(22))
    assert_equal(gvm.jit_calls, 2)
    gvm.prepare_export("inc")
    assert_equal(gvm.call_prepared([WasmVal.i32(3)]), TRAP_NONE)
    assert_equal(gvm.last_results[0].as_i32(), Int32(25))
    assert_equal(gvm.call_export("inc", [WasmVal.i32(5)]), TRAP_NONE)
    assert_equal(gvm.call_prepared([WasmVal.i32(2)]), TRAP_NONE)
    assert_equal(gvm.last_results[0].as_i32(), Int32(32))
    print("  [PASS] (1) Control flow, recursion fib(20)=6765, br_table, typed select & globals")


# ---------------------------------------------------------------------------
# (2) Full i32 & i64 ALU, Bit-Counts, Rotates, div/rem & Wasm 2.0 Sign-Ext
# ---------------------------------------------------------------------------

def test_2_i32_i64_alu_and_sign_ext() raises:
    # i32 unary: clz, ctz, popcnt, extend8_s, extend16_s
    var u32_ops: List[UInt8] = [0x67, 0x68, 0x69, 0xC0, 0xC1]
    var u32_vals: List[Int32] = [Int32(0), Int32(1), Int32(-1), Int32(0x0080FF80), Int32(-2147483648)]
    for oi in range(len(u32_ops)):
        var w = _make_single_fn_mod("f", [WASM_VAL_I32], [WASM_VAL_I32], 0, [UInt8(0x20), 0, u32_ops[oi]])
        for vi in range(len(u32_vals)):
            _ = _run_diff(w, "f", [WasmVal.i32(u32_vals[vi])])

    # i32 binary: add..rotr + all comparisons
    var b32_ops: List[UInt8] = [
        0x46, 0x47, 0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F,
        0x6A, 0x6B, 0x6C, 0x6D, 0x6E, 0x6F, 0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    ]
    for oi in range(len(b32_ops)):
        var w = _make_single_fn_mod("f", [WASM_VAL_I32, WASM_VAL_I32], [WASM_VAL_I32], 0, [UInt8(0x20), 0, 0x20, 1, b32_ops[oi]])
        _ = _run_diff(w, "f", [WasmVal.i32(-7), WasmVal.i32(3)])
        _ = _run_diff(w, "f", [WasmVal.i32(Int32(UInt32(0xDEADBEEF))), WasmVal.i32(37)])

    # INT32_MIN % -1 == 0 (no trap!)
    var rem32_w = _make_single_fn_mod("r", [WASM_VAL_I32, WASM_VAL_I32], [WASM_VAL_I32], 0, [UInt8(0x20), 0, 0x20, 1, 0x6F])
    var r32 = _run_diff(rem32_w, "r", [WasmVal.i32(Int32(-2147483648)), WasmVal.i32(-1)])
    assert_equal(r32[0], TRAP_NONE)
    assert_equal(r32[1][0].as_i32(), Int32(0))

    # i64 unary: clz, ctz, popcnt, extend8_s, extend16_s, extend32_s
    var u64_ops: List[UInt8] = [0x79, 0x7A, 0x7B, 0xC2, 0xC3, 0xC4]
    var u64_vals: List[Int64] = [Int64(0), Int64(1), Int64(-1), Int64(UInt64(0x0123456789ABCDEF))]
    for oi in range(len(u64_ops)):
        var w = _make_single_fn_mod("f", [WASM_VAL_I64], [WASM_VAL_I64], 0, [UInt8(0x20), 0, u64_ops[oi]])
        for vi in range(len(u64_vals)):
            _ = _run_diff(w, "f", [WasmVal.i64(u64_vals[vi])])

    # i64 binary: add..rotr + INT64_MIN % -1 == 0
    var b64_ops: List[UInt8] = [
        0x7C, 0x7D, 0x7E, 0x7F, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A,
    ]
    for oi in range(len(b64_ops)):
        var w = _make_single_fn_mod("f", [WASM_VAL_I64, WASM_VAL_I64], [WASM_VAL_I64], 0, [UInt8(0x20), 0, 0x20, 1, b64_ops[oi]])
        _ = _run_diff(w, "f", [WasmVal.i64(-1234567890123), WasmVal.i64(71)])
    var rem64_w = _make_single_fn_mod("r", [WASM_VAL_I64, WASM_VAL_I64], [WASM_VAL_I64], 0, [UInt8(0x20), 0, 0x20, 1, 0x81])
    var r64 = _run_diff(rem64_w, "r", [WasmVal.i64(Int64(UInt64(0x8000000000000000))), WasmVal.i64(-1)])
    assert_equal(r64[0], TRAP_NONE)
    assert_equal(r64[1][0].as_i64(), Int64(0))
    print("  [PASS] (2) Full i32 & i64 ALU, bit-counts, rotates, rem_s edge cases & Wasm 2.0 sign-ext")


# ---------------------------------------------------------------------------
# (3) f32 & f64 IEEE-754 Math, Conversions & Wasm 2.0 trunc_sat (0xFC 0..7)
# ---------------------------------------------------------------------------

def test_3_fp_ieee754_and_trunc_sat() raises:
    # f32 unary (including ties-to-even nearest on 2.5 -> 2.0 and 3.5 -> 4.0)
    var f32_u: List[UInt8] = [0x8B, 0x8C, 0x8D, 0x8E, 0x8F, 0x90, 0x91]
    for oi in range(len(f32_u)):
        var w = _make_single_fn_mod("f", [WASM_VAL_F32], [WASM_VAL_F32], 0, [UInt8(0x20), 0, f32_u[oi]])
        _ = _run_diff(w, "f", [WasmVal.f32(Float32(2.5))])
        _ = _run_diff(w, "f", [WasmVal.f32(Float32(3.5))])
        _ = _run_diff(w, "f", [WasmVal.f32(Float32(9.0))])

    # f64 binary + copysign + comparisons
    var f64_b: List[UInt8] = [0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6]
    for oi in range(len(f64_b)):
        var w = _make_single_fn_mod("f", [WASM_VAL_F64, WASM_VAL_F64], [WASM_VAL_F64], 0, [UInt8(0x20), 0, 0x20, 1, f64_b[oi]])
        _ = _run_diff(w, "f", [WasmVal.f64(12.5), WasmVal.f64(-3.25)])

    # f64 comparisons with NaN (NaN == NaN -> 0, NaN != NaN -> 1, NaN < 1.0 -> 0)
    var nan_val = WasmVal(WASM_VAL_F64, UInt64(0x7FF8000000000000))
    for op in range(0x61, 0x67):
        var w = _make_single_fn_mod("c", [WASM_VAL_F64, WASM_VAL_F64], [WASM_VAL_I32], 0, [UInt8(0x20), 0, 0x20, 1, UInt8(op)])
        _ = _run_diff(w, "c", [nan_val, nan_val])
        _ = _run_diff(w, "c", [nan_val, WasmVal.f64(1.0)])
        _ = _run_diff(w, "c", [WasmVal.f64(1.5), WasmVal.f64(2.5)])

    # Trapping trunc: NaN & overflow -> TRAP_INT_OVERFLOW
    var tr_w = _make_single_fn_mod("t", [WASM_VAL_F64], [WASM_VAL_I32], 0, [UInt8(0x20), 0, 0xAA])
    assert_equal(_run_diff(tr_w, "t", [WasmVal.f64(-42.9)])[1][0].as_i32(), Int32(-42))
    assert_equal(_run_diff(tr_w, "t", [nan_val])[0], TRAP_INT_OVERFLOW)
    assert_equal(_run_diff(tr_w, "t", [WasmVal.f64(1e18)])[0], TRAP_INT_OVERFLOW)

    # Wasm 2.0 saturating trunc_sat (0xFC 0..7): NaN -> 0, +inf -> MAX, -inf -> MIN!
    var pos_inf64 = WasmVal(WASM_VAL_F64, UInt64(0x7FF0000000000000))
    var neg_inf64 = WasmVal(WASM_VAL_F64, UInt64(0xFFF0000000000000))
    var sat_i32s = _make_single_fn_mod("s", [WASM_VAL_F64], [WASM_VAL_I32], 0, [UInt8(0x20), 0, 0xFC, 0x02])
    assert_equal(_run_diff(sat_i32s, "s", [nan_val])[1][0].as_i32(), Int32(0))
    assert_equal(_run_diff(sat_i32s, "s", [pos_inf64])[1][0].as_i32(), Int32(2147483647))
    assert_equal(_run_diff(sat_i32s, "s", [neg_inf64])[1][0].as_i32(), Int32(-2147483648))

    var sat_i64u = _make_single_fn_mod("s", [WASM_VAL_F64], [WASM_VAL_I64], 0, [UInt8(0x20), 0, 0xFC, 0x07])
    assert_equal(_run_diff(sat_i64u, "s", [nan_val])[1][0].bits, UInt64(0))
    assert_equal(_run_diff(sat_i64u, "s", [neg_inf64])[1][0].bits, UInt64(0))
    assert_equal(_run_diff(sat_i64u, "s", [pos_inf64])[1][0].bits, UInt64(0xFFFFFFFFFFFFFFFF))
    print("  [PASS] (3) f32/f64 IEEE-754 math, NaN comparisons, trapping trunc & Wasm 2.0 trunc_sat")


# ---------------------------------------------------------------------------
# (4) Linear Memory, memory.grow & Wasm 2.0 Bulk Memory (copy / fill)
# ---------------------------------------------------------------------------

def test_4_memory_grow_and_bulk_ops() raises:
    # Fill [16..32) with 0xAB, copy overlapping [16..32) -> [24..40), read i64 & grow memory + store in page 1
    var ops = List[UInt8]()
    # memory.fill(dst=16, val=0xAB, n=16)
    ops.append(0x41); _sleb32(ops, 16)
    ops.append(0x41); _sleb32(ops, 0xAB)
    ops.append(0x41); _sleb32(ops, 16)
    ops.append(0xFC); ops.append(11); ops.append(0)
    # Write 0x11223344 at offset 16 so overlap copy is asymmetric & verifies direction!
    ops.append(0x41); _sleb32(ops, 16)
    ops.append(0x41); _sleb32(ops, Int32(0x11223344))
    ops.append(0x36); ops.append(2); ops.append(0)
    # Overlapping forward-shifted copy: memory.copy(dst=18, src=16, n=12)
    ops.append(0x41); _sleb32(ops, 18)
    ops.append(0x41); _sleb32(ops, 16)
    ops.append(0x41); _sleb32(ops, 12)
    ops.append(0xFC); ops.append(10); ops.append(0); ops.append(0)
    # memory.grow(1) -> old pages (1), then store 0xCAFEBABE at page 1 offset 65536
    ops.append(0x41); _sleb32(ops, 1)
    ops.append(0x40); ops.append(0)
    ops.append(0x1A)  # drop old pages
    ops.append(0x41); _sleb32(ops, 65536)
    ops.append(0x41); _sleb32(ops, Int32(UInt32(0xCAFEBABE)))
    ops.append(0x36); ops.append(2); ops.append(0)
    # Return memory.size (2) + i32.load(18) (0x11223344)
    ops.append(0x3F); ops.append(0)
    ops.append(0x41); _sleb32(ops, 18)
    ops.append(0x28); ops.append(2); ops.append(0)
    ops.append(0x6A)

    var w = _make_single_fn_mod("mem_test", List[UInt8](), [WASM_VAL_I32], 0, ops, has_mem=True, init_pages=1, max_pages=3)
    var r = _run_diff(w, "mem_test", List[WasmVal](), max_pages=3)
    assert_equal(r[0], TRAP_NONE)
    assert_equal(r[1][0].as_i32(), Int32(0x11223344 + 2))

    # OOB bulk memory.fill traps with TRAP_MEMORY_OOB
    var oob_fill: List[UInt8] = [0x41, 0x80, 0x80, 0x04, 0x41, 1, 0x41, 1, 0xFC, 11, 0]  # dst=65536, val=1, n=1
    var w_oob = _make_single_fn_mod("f", List[UInt8](), List[UInt8](), 0, oob_fill, has_mem=True, init_pages=1, max_pages=1)
    assert_equal(_run_diff(w_oob, "f", List[WasmVal](), max_pages=1)[0], TRAP_MEMORY_OOB)
    print("  [PASS] (4) Linear memory loads/stores, memory.grow & Wasm 2.0 bulk memory.copy/fill")


# ---------------------------------------------------------------------------
# (5) call_indirect Table Dispatch & Exact Trap Parity
# ---------------------------------------------------------------------------

def test_5_call_indirect_table_dispatch() raises:
    var w = _wasm_header()
    # Types: 0 = (i32)->i32, 1 = (i32,i32)->i32
    _push_sec(w, 1, [
        UInt8(2),
        0x60, 1, WASM_VAL_I32, 1, WASM_VAL_I32,
        0x60, 2, WASM_VAL_I32, WASM_VAL_I32, 1, WASM_VAL_I32,
    ])
    # Funcs: 0 (t0: x*2), 1 (t1: x+y), 2 (t1: dispatch(idx, x) -> call_indirect t0)
    _push_sec(w, 3, [UInt8(3), 0, 1, 1])
    # Table: funcref min=4 max=4
    _push_sec(w, 4, [UInt8(1), 0x70, 1, 4, 4])
    # Export "dispatch" -> func 2
    var es = List[UInt8]()
    _uleb(es, 1); _push_str(es, "dispatch"); es.append(0); es.append(2)
    _push_sec(w, 7, es)
    # Element: slot 0 = func 0, slot 1 = func 1 (slot 2,3 = null)
    _push_sec(w, 9, [UInt8(1), 0, 0x41, 0, 0x0B, 2, 0, 1])
    # Code section
    var b0: List[UInt8] = [UInt8(0), 0x20, 0, 0x41, 2, 0x6C, 0x0B]
    var b1: List[UInt8] = [UInt8(0), 0x20, 0, 0x20, 1, 0x6A, 0x0B]
    var b2: List[UInt8] = [UInt8(0), 0x20, 1, 0x20, 0, 0x11, 0, 0, 0x0B]  # arg=x, idx=local 0, call_indirect type 0
    var cs = List[UInt8]()
    _uleb(cs, 3)
    _uleb(cs, len(b0)); cs.extend(b0^)
    _uleb(cs, len(b1)); cs.extend(b1^)
    _uleb(cs, len(b2)); cs.extend(b2^)
    _push_sec(w, 10, cs)

    # Slot 0: valid call -> 21 * 2 = 42
    var r0 = _run_diff(w, "dispatch", [WasmVal.i32(0), WasmVal.i32(21)])
    assert_equal(r0[0], TRAP_NONE)
    assert_equal(r0[1][0].as_i32(), Int32(42))
    # Slot 1: wrong signature -> TRAP_INVALID_OP
    assert_equal(_run_diff(w, "dispatch", [WasmVal.i32(1), WasmVal.i32(21)])[0], TRAP_INVALID_OP)
    # Slot 2: uninitialized null slot -> TRAP_UNREACHABLE
    assert_equal(_run_diff(w, "dispatch", [WasmVal.i32(2), WasmVal.i32(21)])[0], TRAP_UNREACHABLE)
    # Slot 9: OOB table index -> TRAP_BOUNDS
    assert_equal(_run_diff(w, "dispatch", [WasmVal.i32(9), WasmVal.i32(21)])[0], TRAP_BOUNDS)
    # Preparing an export must not freeze indirect dispatch or its trap state.
    var vm = ModSandboxVm(ModManifest("table", "1", MOD_CAP_ALL))
    vm.load_wasm(w, allow_unsigned=True)
    vm.prepare_export("dispatch")
    var args: List[WasmVal] = [WasmVal.i32(0), WasmVal.i32(21)]
    assert_equal(vm.call_prepared(args), TRAP_NONE)
    vm.table[0] = -1
    assert_equal(vm.call_prepared(args), TRAP_UNREACHABLE)
    vm.table[0] = 0
    assert_equal(vm.call_prepared(args), TRAP_NONE)
    assert_equal(vm.last_results[0].as_i32(), Int32(42))
    assert_equal(vm.jit_fallback_calls, 0)
    print("  [PASS] (5) call_indirect table dispatch & exact trap-code parity")


# ---------------------------------------------------------------------------
# (6) Security & Trap Parity (including 32-bit Wraparound 0xFFFFFFF0 + 16!)
# ---------------------------------------------------------------------------

def test_6_security_and_trap_parity() raises:
    # unreachable
    var w_unr = _make_single_fn_mod("u", List[UInt8](), List[UInt8](), 0, [UInt8(0x00)])
    assert_equal(_run_diff(w_unr, "u", List[WasmVal]())[0], TRAP_UNREACHABLE)

    # div by zero & INT32_MIN / -1
    var w_div32 = _make_single_fn_mod("d", [WASM_VAL_I32, WASM_VAL_I32], [WASM_VAL_I32], 0, [UInt8(0x20), 0, 0x20, 1, 0x6D])
    assert_equal(_run_diff(w_div32, "d", [WasmVal.i32(10), WasmVal.i32(0)])[0], TRAP_DIV_BY_ZERO)
    assert_equal(_run_diff(w_div32, "d", [WasmVal.i32(Int32(-2147483648)), WasmVal.i32(-1)])[0], TRAP_INT_OVERFLOW)

    # INT64_MIN / -1
    var w_div64 = _make_single_fn_mod("d", [WASM_VAL_I64, WASM_VAL_I64], [WASM_VAL_I64], 0, [UInt8(0x20), 0, 0x20, 1, 0x7F])
    assert_equal(_run_diff(w_div64, "d", [WasmVal.i64(10), WasmVal.i64(0)])[0], TRAP_DIV_BY_ZERO)
    assert_equal(_run_diff(w_div64, "d", [WasmVal.i64(Int64(UInt64(0x8000000000000000))), WasmVal.i64(-1)])[0], TRAP_INT_OVERFLOW)

    # 32-bit linear memory wraparound attack: base = 0xFFFFFFF0, static offset = 16 -> u32 wraps to 0, MUST TRAP!
    var wrap_ops = List[UInt8]()
    wrap_ops.append(0x20); wrap_ops.append(0)
    wrap_ops.append(0x28); wrap_ops.append(2); _uleb(wrap_ops, 16)
    var w_wrap = _make_single_fn_mod("w", [WASM_VAL_I32], [WASM_VAL_I32], 0, wrap_ops, has_mem=True, init_pages=1, max_pages=1)
    assert_equal(_run_diff(w_wrap, "w", [WasmVal.i32(Int32(UInt32(0xFFFFFFF0)))])[0], TRAP_MEMORY_OOB)

    # Out-of-fuel trap on infinite loop
    var w_spin = _make_single_fn_mod("s", List[UInt8](), List[UInt8](), 0, [UInt8(0x03), 0x40, 0x0C, 0, 0x0B])
    assert_equal(_run_diff(w_spin, "s", List[WasmVal](), fuel=200)[0], TRAP_OUT_OF_FUEL)

    # Stack overflow trap on deep recursion (call_depth > 64)
    var w_rec = _make_single_fn_mod("r", [WASM_VAL_I32], [WASM_VAL_I32], 0, [UInt8(0x20), 0, 0x10, 0])
    assert_equal(_run_diff(w_rec, "r", [WasmVal.i32(1)], fuel=10000)[0], TRAP_STACK_OVERFLOW)
    print("  [PASS] (6) Security & trap parity (incl. 32-bit wraparound 0xFFFFFFF0+16, fuel, recursion)")


# ---------------------------------------------------------------------------
# (7) Live ECS Host-Import Bridge & Capability Denial from Native JIT
# ---------------------------------------------------------------------------

@fieldwise_init
struct JitTestHp(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v6.jit.test.Hp")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var hp: Float32
    var tag: Int32


def test_7_live_ecs_host_bridge_from_jit() raises:
    var w = _wasm_header()
    # Types: 0=(i32)->i32, 1=(i32,i32,i32)->f32, 2=(i32,i32,i32,f32)->i32, 3=(i32,f64)->i32, 4=()->()
    _push_sec(w, 1, [
        UInt8(5),
        0x60, 1, WASM_VAL_I32, 1, WASM_VAL_I32,
        0x60, 3, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_I32, 1, WASM_VAL_F32,
        0x60, 4, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_F32, 1, WASM_VAL_I32,
        0x60, 2, WASM_VAL_I32, WASM_VAL_F64, 1, WASM_VAL_I32,
        0x60, 0, 0,
    ])
    # Imports: 0=flint_ecs_entity_handle, 1=flint_ecs_read_f32, 2=flint_ecs_write_f32, 3=flint_emit_event
    var isec = List[UInt8]()
    _uleb(isec, 4)
    _push_str(isec, "env"); _push_str(isec, "flint_ecs_entity_handle"); isec.append(0); isec.append(0)
    _push_str(isec, "env"); _push_str(isec, "flint_ecs_read_f32"); isec.append(0); isec.append(1)
    _push_str(isec, "env"); _push_str(isec, "flint_ecs_write_f32"); isec.append(0); isec.append(2)
    _push_str(isec, "env"); _push_str(isec, "flint_emit_event"); isec.append(0); isec.append(3)
    _push_sec(w, 2, isec)
    _push_sec(w, 3, [UInt8(1), 4])
    var es = List[UInt8]()
    _uleb(es, 1); _push_str(es, "heal"); es.append(0); es.append(4)
    _push_sec(w, 7, es)
    # Body: eh = handle(0); cur = read_f32(eh, 0, 0); write_f32(eh, 0, 0, cur + 25.0); emit_event(7, 99.5)
    var body = List[UInt8]()
    _uleb(body, 1); _uleb(body, 1); body.append(WASM_VAL_I32)  # local 0 = eh
    body.append(0x41); body.append(0); body.append(0x10); body.append(0); body.append(0x21); body.append(0)
    body.append(0x20); body.append(0); body.append(0x41); body.append(0); body.append(0x41); body.append(0)
    body.append(0x20); body.append(0); body.append(0x41); body.append(0); body.append(0x41); body.append(0)
    body.append(0x10); body.append(1)  # read_f32
    body.append(0x43); _f32_le(body, Float32(25.0))
    body.append(0x92)  # f32.add
    body.append(0x10); body.append(2); body.append(0x1A)  # write_f32; drop
    body.append(0x41); body.append(7)
    body.append(0x44); _f64_le(body, 99.5)
    body.append(0x10); body.append(3); body.append(0x1A)  # emit_event; drop
    body.append(0x0B)
    var csec = List[UInt8]()
    _uleb(csec, 1); _uleb(csec, len(body)); csec.extend(body^)
    _push_sec(w, 10, csec)

    var world = World()
    var tid = world.register_component[JitTestHp]()
    var e0 = world.spawn_empty()
    _ = world.insert[JitTestHp](e0, JitTestHp(Float32(50.0), Int32(1)))
    var exposed: List[Int] = [tid]

    var schema = PodComponentSchema("JitTestHp", 8)
    schema.component_hash = JitTestHp.COMPONENT_ID
    assert_true(schema.add_field(PodFieldDesc("hp", POD_FIELD_F32, 0, 4)))
    assert_true(schema.add_field(PodFieldDesc("tag", POD_FIELD_INT, 4, 4)))

    # Full capabilities -> heals 50.0 -> 75.0 & emits event 99.5 natively from ARM64 JIT!
    var vm = ModSandboxVm(ModManifest("ecs-jit", "1.0", MOD_CAP_ALL, fuel_limit=50000))
    vm.bind_pod_schema(schema)
    vm.load_wasm(w, allow_unsigned=True)
    assert_true(vm.jit_module.valid)
    var trap = vm.call_export_with_world("heal", world, exposed)
    assert_equal(trap, TRAP_NONE)
    assert_equal(vm.jit_calls, 1)
    assert_equal(world.get_ptr[JitTestHp](e0).value()[unsafe_offset=0].hp, Float32(75.0))
    assert_equal(len(vm.emitted_event_records), 1)
    assert_equal(vm.emitted_event_records[0].event_id, 7)

    # Read-only capability -> MUST trap TRAP_CAPABILITY_DENIED from native JIT!
    var ro_vm = ModSandboxVm(ModManifest("ecs-ro", "1.0", MOD_CAP_ECS_READ, fuel_limit=50000))
    ro_vm.bind_pod_schema(schema)
    ro_vm.load_wasm(w, allow_unsigned=True)
    assert_equal(ro_vm.call_export_with_world("heal", world, exposed), TRAP_CAPABILITY_DENIED)
    # A prior World call cannot grant a prepared call access to that World.
    vm.prepare_export("heal")
    var unbound = vm.call_export("heal")
    assert_true(unbound != TRAP_NONE)
    assert_equal(vm.call_prepared(), unbound)
    assert_equal(world.get_ptr[JitTestHp](e0).value()[unsafe_offset=0].hp, Float32(75.0))
    print("  [PASS] (7) Live ECS World host-import bridge & capability denial from native JIT")


# ---------------------------------------------------------------------------
# (8) Pure-Mojo x86_64 JIT Compiler & Cross-ISA Encoding Verification
# ---------------------------------------------------------------------------

def test_8_x86_64_and_arm64_compiler_verification() raises:
    var mod = WasmJitModuleInput()
    var t0 = WasmJitTypeSig()
    t0.params.append(WASM_VAL_I32)
    t0.results.append(WASM_VAL_I32)
    mod.types.append(t0^)
    var f0 = WasmJitFuncInput(0)
    # Recursive fib(n) + sign-ext + clz + saturating trunc
    f0.code = [
        UInt8(0x20), 0x00, 0x41, 0x02, 0x48,
        0x04, WASM_VAL_I32,
          0x20, 0x00, 0xC0, 0x67,
        0x05,
          0x20, 0x00, 0x41, 0x01, 0x6B, 0x10, 0x00,
          0x20, 0x00, 0x41, 0x02, 0x6B, 0x10, 0x00,
          0x6A,
        0x0B,
        0x0B,
    ]
    mod.functions.append(f0^)

    var x64 = jit_compile_x86_64(mod)
    var arm = jit_compile_arm64(mod)
    assert_true(x64.valid)
    assert_equal(x64.arch, "x86_64")
    assert_equal(x64.compiled_func_count, 1)
    assert_equal(x64.fallback_func_count, 0)
    assert_true(len(x64.code_bytes) > 100)
    assert_true(x64.func_entry_offsets[0] > 0)

    assert_true(arm.valid)
    assert_equal(arm.arch, "aarch64")
    assert_equal(arm.compiled_func_count, 1)
    assert_true(len(arm.code_bytes) > 100)
    assert_equal(len(arm.code_bytes) % 4, 0)

    # Verify copy safety (copied module resets _exec_addr and keeps code_bytes)
    var x64_copy = x64.copy()
    assert_true(x64_copy.valid)
    assert_equal(len(x64_copy.code_bytes), len(x64.code_bytes))
    print(
        "  [PASS] (8) Cross-ISA JIT codegen verified (x86_64="
        + String(len(x64.code_bytes))
        + "B, aarch64="
        + String(len(arm.code_bytes))
        + "B, host="
        + current_jit_arch()
        + ")"
    )


# ---------------------------------------------------------------------------
# (9) Live Hardware Performance Benchmark (Interpreter vs Native W^X JIT)
# ---------------------------------------------------------------------------

def test_9_live_native_jit_benchmark() raises:
    if not wasm_jit_host_supported():
        print("  [SKIP] (9) Live JIT benchmark (host unsupported)")
        return

    var fib_w = _build_fib_wasm()
    var vm_i = ModSandboxVm(ModManifest("bench-i", "1.0", MOD_CAP_ALL, fuel_limit=10_000_000))
    vm_i.enable_jit = False
    vm_i.load_wasm(fib_w, allow_unsigned=True)

    var vm_j = ModSandboxVm(ModManifest("bench-j", "1.0", MOD_CAP_ALL, fuel_limit=10_000_000))
    vm_j.enable_jit = True
    vm_j.load_wasm(fib_w, allow_unsigned=True)
    # Warm up W^X mapping
    assert_equal(vm_j.call_export("fib", [WasmVal.i32(10)]), TRAP_NONE)

    var t0 = perf_counter_ns()
    assert_equal(vm_i.call_export("fib", [WasmVal.i32(25)]), TRAP_NONE)
    var t1 = perf_counter_ns()
    var interp_fib_ns = t1 - t0
    assert_equal(vm_i.last_results[0].as_i32(), Int32(75025))

    var jit_fib_ns = Int(1_000_000_000_000)
    for _ in range(5):
        var t2 = perf_counter_ns()
        assert_equal(vm_j.call_export("fib", [WasmVal.i32(25)]), TRAP_NONE)
        var t3 = perf_counter_ns()
        var dt = max(Int(1), Int(t3 - t2))
        if dt < jit_fib_ns:
            jit_fib_ns = dt
    assert_true(vm_j.jit_calls >= 5)
    assert_equal(vm_j.last_results[0].as_i32(), Int32(75025))

    var fib_speedup = Float64(interp_fib_ns) / Float64(jit_fib_ns)

    # Tight 200k-iteration sum loop benchmark
    var sum_w = _build_sum_loop_wasm()
    var sum_i = ModSandboxVm(ModManifest("sum-i", "1.0", MOD_CAP_ALL, fuel_limit=10_000_000))
    sum_i.enable_jit = False
    sum_i.load_wasm(sum_w, allow_unsigned=True)

    var sum_j = ModSandboxVm(ModManifest("sum-j", "1.0", MOD_CAP_ALL, fuel_limit=10_000_000))
    sum_j.enable_jit = True
    sum_j.load_wasm(sum_w, allow_unsigned=True)
    assert_equal(sum_j.call_export("sum_n", [WasmVal.i32(100)]), TRAP_NONE)

    var s0 = perf_counter_ns()
    assert_equal(sum_i.call_export("sum_n", [WasmVal.i32(100000)]), TRAP_NONE)
    var s1 = perf_counter_ns()
    var interp_sum_ns = s1 - s0

    var jit_sum_ns = Int(1_000_000_000_000)
    for _ in range(5):
        var s2 = perf_counter_ns()
        assert_equal(sum_j.call_export("sum_n", [WasmVal.i32(100000)]), TRAP_NONE)
        var s3 = perf_counter_ns()
        var dt = max(Int(1), Int(s3 - s2))
        if dt < jit_sum_ns:
            jit_sum_ns = dt
    assert_true(sum_j.jit_calls >= 5)
    assert_equal(sum_j.last_results[0].as_i32(), sum_i.last_results[0].as_i32())

    var sum_speedup = Float64(interp_sum_ns) / Float64(jit_sum_ns)
    print(
        "  [PASS] (9) Live "
        + current_jit_arch()
        + " W^X JIT Benchmark: fib(25) interp="
        + String(Float64(interp_fib_ns) / 1e6)
        + "ms vs jit="
        + String(Float64(jit_fib_ns) / 1e6)
        + "ms ("
        + String(fib_speedup)
        + "x) | sum(100k) interp="
        + String(Float64(interp_sum_ns) / 1e6)
        + "ms vs jit="
        + String(Float64(jit_sum_ns) / 1e6)
        + "ms ("
        + String(sum_speedup)
        + "x)"
    )
    assert_true(fib_speedup >= 5.0)
    assert_true(sum_speedup >= 2.0)


# ---------------------------------------------------------------------------
# (10) Pod 1 P0/P1 Regressions: VStack Guard, br-before-unreachable, -0.0 IEEE-754, Bulk Fuel
# ---------------------------------------------------------------------------

def test_10_p0_vstack_br_epilogue_neg_zero_and_bulk_fuel() raises:
    # (a) Deep vstack >32 pushes (48 pushes then 47 adds -> exact sum = 48, no heap overflow!)
    var deep_ops = List[UInt8]()
    for _ in range(48):
        deep_ops.append(0x41); _sleb32(deep_ops, 1)
    for _ in range(47):
        deep_ops.append(0x6A)  # i32.add
    var w_deep = _make_single_fn_mod("deep48", List[UInt8](), [WASM_VAL_I32], 0, deep_ops)
    var r_deep = _run_diff(w_deep, "deep48", List[WasmVal]())
    assert_equal(r_deep[0], TRAP_NONE)
    assert_equal(r_deep[1][0].as_i32(), Int32(48))
    assert_true(jit_compute_max_stack_depth(deep_ops, 0) >= 48)

    # Recursive vstack overflow (>4096 slots via 80 pushes per recursive frame before call_depth=64)
    var rec_deep = List[UInt8]()
    # if (n <= 0) return 0
    rec_deep.append(0x20); rec_deep.append(0)
    rec_deep.append(0x41); _sleb32(rec_deep, 0)
    rec_deep.append(0x4C)  # i32.le_s
    rec_deep.append(0x04); rec_deep.append(WASM_VAL_I32)
    rec_deep.append(0x41); _sleb32(rec_deep, 0)
    rec_deep.append(0x05)
    for _ in range(80):
        rec_deep.append(0x41); _sleb32(rec_deep, 1)
    rec_deep.append(0x20); rec_deep.append(0)
    rec_deep.append(0x41); _sleb32(rec_deep, 1)
    rec_deep.append(0x6B)
    rec_deep.append(0x10); rec_deep.append(0)  # call self(n-1)
    for _ in range(80):
        rec_deep.append(0x6A)
    rec_deep.append(0x0B)
    var w_rec_deep = _make_single_fn_mod("rdeep", [WASM_VAL_I32], [WASM_VAL_I32], 0, rec_deep)
    # 60 * 80 = 4800 slots > 4096 -> must trap TRAP_STACK_OVERFLOW safely on BOTH interp & JIT!
    assert_equal(_run_diff(w_rec_deep, "rdeep", [WasmVal.i32(60)], fuel=2_000_000)[0], TRAP_STACK_OVERFLOW)

    # n_params > JIT_MAX_PARAMS cleanly rejected by ARM64 & x86_64 compilers
    var big_mod = WasmJitModuleInput()
    var big_t = WasmJitTypeSig()
    for _ in range(JIT_MAX_PARAMS + 1):
        big_t.params.append(WASM_VAL_I32)
    big_t.results.append(WASM_VAL_I32)
    big_mod.types.append(big_t^)
    var big_f = WasmJitFuncInput(0)
    big_f.code = [UInt8(0x20), 0, 0x0B]
    big_mod.functions.append(big_f^)
    assert_false(jit_compile_arm64(big_mod).valid)
    assert_false(jit_compile_x86_64(big_mod).valid)

    # (b) Unreachable function-end `br 0` epilogue (`i32.const 42; br 0; unreachable`)
    var br_unr_ops: List[UInt8] = [0x41, 42, 0x0C, 0x00, 0x00]
    var w_br_unr = _make_single_fn_mod("br_ret", List[UInt8](), [WASM_VAL_I32], 0, br_unr_ops)
    var r_br = _run_diff(w_br_unr, "br_ret", List[WasmVal]())
    assert_equal(r_br[0], TRAP_NONE)
    assert_equal(r_br[1][0].as_i32(), Int32(42))

    # (c) IEEE-754 `-0.0` sign preservation in nearest / min / max (bit-exact parity!)
    var neg_zero_f32 = WasmVal(WASM_VAL_F32, UInt64(0x80000000))
    var pos_zero_f32 = WasmVal(WASM_VAL_F32, UInt64(0x00000000))
    var neg_zero_f64 = WasmVal(WASM_VAL_F64, UInt64(0x8000000000000000))
    var pos_zero_f64 = WasmVal(WASM_VAL_F64, UInt64(0x0000000000000000))

    var w_n32 = _make_single_fn_mod("n32", [WASM_VAL_F32], [WASM_VAL_F32], 0, [UInt8(0x20), 0, 0x90])
    assert_equal(_run_diff(w_n32, "n32", [WasmVal.f32(Float32(-0.25))])[1][0].bits, UInt64(0x80000000))
    assert_equal(_run_diff(w_n32, "n32", [WasmVal.f32(Float32(-0.5))])[1][0].bits, UInt64(0x80000000))
    assert_equal(_run_diff(w_n32, "n32", [neg_zero_f32])[1][0].bits, UInt64(0x80000000))

    var w_n64 = _make_single_fn_mod("n64", [WASM_VAL_F64], [WASM_VAL_F64], 0, [UInt8(0x20), 0, 0x9E])
    assert_equal(_run_diff(w_n64, "n64", [WasmVal.f64(-0.25)])[1][0].bits, UInt64(0x8000000000000000))
    assert_equal(_run_diff(w_n64, "n64", [WasmVal.f64(-0.5)])[1][0].bits, UInt64(0x8000000000000000))
    assert_equal(_run_diff(w_n64, "n64", [neg_zero_f64])[1][0].bits, UInt64(0x8000000000000000))

    var w_min32 = _make_single_fn_mod("m", [WASM_VAL_F32, WASM_VAL_F32], [WASM_VAL_F32], 0, [UInt8(0x20), 0, 0x20, 1, 0x96])
    var w_max32 = _make_single_fn_mod("m", [WASM_VAL_F32, WASM_VAL_F32], [WASM_VAL_F32], 0, [UInt8(0x20), 0, 0x20, 1, 0x97])
    assert_equal(_run_diff(w_min32, "m", [neg_zero_f32, pos_zero_f32])[1][0].bits, UInt64(0x80000000))
    assert_equal(_run_diff(w_min32, "m", [pos_zero_f32, neg_zero_f32])[1][0].bits, UInt64(0x80000000))
    assert_equal(_run_diff(w_max32, "m", [neg_zero_f32, pos_zero_f32])[1][0].bits, UInt64(0x00000000))
    assert_equal(_run_diff(w_max32, "m", [pos_zero_f32, neg_zero_f32])[1][0].bits, UInt64(0x00000000))

    var w_min64 = _make_single_fn_mod("m", [WASM_VAL_F64, WASM_VAL_F64], [WASM_VAL_F64], 0, [UInt8(0x20), 0, 0x20, 1, 0xA4])
    var w_max64 = _make_single_fn_mod("m", [WASM_VAL_F64, WASM_VAL_F64], [WASM_VAL_F64], 0, [UInt8(0x20), 0, 0x20, 1, 0xA5])
    assert_equal(_run_diff(w_min64, "m", [neg_zero_f64, pos_zero_f64])[1][0].bits, UInt64(0x8000000000000000))
    assert_equal(_run_diff(w_max64, "m", [neg_zero_f64, pos_zero_f64])[1][0].bits, UInt64(0x0000000000000000))

    # (d) Byte-proportional fuel metering (`1 + cnt // 64`) on `memory.copy` / `memory.fill`
    var copy_ops = List[UInt8]()
    copy_ops.append(0x41); _sleb32(copy_ops, 32768)  # dst
    copy_ops.append(0x41); _sleb32(copy_ops, 0)      # src
    copy_ops.append(0x41); _sleb32(copy_ops, 16384)  # cnt = 16384 -> ~256 fuel!
    copy_ops.append(0xFC); copy_ops.append(10); copy_ops.append(0); copy_ops.append(0)
    var w_copy_fuel = _make_single_fn_mod("cp", List[UInt8](), List[UInt8](), 0, copy_ops, has_mem=True, init_pages=1, max_pages=1)
    assert_equal(_run_diff(w_copy_fuel, "cp", List[WasmVal](), fuel=50)[0], TRAP_OUT_OF_FUEL)
    assert_equal(_run_diff(w_copy_fuel, "cp", List[WasmVal](), fuel=500)[0], TRAP_NONE)
    print("  [PASS] (10) P0 regressions: deep vstack guard, br-before-unreachable, -0.0 IEEE-754 & bulk fuel")


# ---------------------------------------------------------------------------
# (11) Wasm 2.0 Upgrades: `start`, Passive Data (`memory.init`/`data.drop`), Table/Ref & WASI Preview 1
# ---------------------------------------------------------------------------

def test_11_wasm20_start_passive_data_table_ref_and_wasi() raises:
    # (a) `start` section (8) runs automatically on `load_wasm` and mutates global 0 (0 -> 777)
    var ws = _wasm_header()
    _push_sec(ws, 1, [UInt8(2), 0x60, 0, 0, 0x60, 0, 1, WASM_VAL_I32])
    _push_sec(ws, 3, [UInt8(2), 0, 1])  # f0: ()->(), f1: ()->i32
    _push_sec(ws, 6, [UInt8(1), WASM_VAL_I32, 1, 0x41, 0, 0x0B])  # mut i32 global = 0
    var es = List[UInt8]()
    _uleb(es, 1); _push_str(es, "get_g"); es.append(0); es.append(1)
    _push_sec(ws, 7, es)
    _push_sec(ws, 8, [UInt8(0)])  # start func = 0
    var b0 = List[UInt8]()
    b0.append(0); b0.append(0x41); _sleb32(b0, 777); b0.append(0x24); b0.append(0); b0.append(0x0B)
    var b1: List[UInt8] = [UInt8(0), 0x23, 0, 0x0B]
    var cs = List[UInt8]()
    _uleb(cs, 2); _uleb(cs, len(b0)); cs.extend(b0^); _uleb(cs, len(b1)); cs.extend(b1^)
    _push_sec(ws, 10, cs)

    var vm_s = ModSandboxVm(ModManifest("start-mod", "1.0", MOD_CAP_ALL, fuel_limit=10000))
    vm_s.load_wasm(ws, allow_unsigned=True)
    assert_equal(vm_s.call_export("get_g"), TRAP_NONE)
    assert_equal(vm_s.last_results[0].as_i32(), Int32(777))

    # (b) Passive data segment (`DataCount` sec 12, `memory.init` 0xFC 8, `data.drop` 0xFC 9)
    var wp = _wasm_header()
    _push_sec(wp, 1, [UInt8(1), 0x60, 0, 1, WASM_VAL_I32])
    _push_sec(wp, 3, [UInt8(2), 0, 0])  # f0: init_and_read, f1: drop_and_try_init
    _push_sec(wp, 5, [UInt8(1), 1, 1, 1])  # 1 page memory
    var ep = List[UInt8]()
    _uleb(ep, 2)
    _push_str(ep, "init_read"); ep.append(0); ep.append(0)
    _push_str(ep, "drop_fail"); ep.append(0); ep.append(1)
    _push_sec(wp, 7, ep)
    _push_sec(wp, 12, [UInt8(1)])  # DataCount = 1 (ordered before Code!)
    # f0: memory.init(dst=64, src=0, n=4, seg=0); i32.load(64)
    var pb0: List[UInt8] = [UInt8(0), 0x41, 0xC0, 0x00, 0x41, 0, 0x41, 4, 0xFC, 8, 0, 0, 0x41, 0xC0, 0x00, 0x28, 2, 0, 0x0B]
    # f1: data.drop 0; memory.init(dst=64, src=0, n=1, seg=0) -> traps TRAP_MEMORY_OOB!
    var pb1: List[UInt8] = [UInt8(0), 0xFC, 9, 0, 0x41, 0xC0, 0x00, 0x41, 0, 0x41, 1, 0xFC, 8, 0, 0, 0x41, 0, 0x0B]
    var pcsec = List[UInt8]()
    _uleb(pcsec, 2); _uleb(pcsec, len(pb0)); pcsec.extend(pb0^); _uleb(pcsec, len(pb1)); pcsec.extend(pb1^)
    _push_sec(wp, 10, pcsec)
    # Data section: passive segment (flags=1) containing 0x11, 0x22, 0x33, 0x44
    _push_sec(wp, 11, [UInt8(1), 1, 4, 0x11, 0x22, 0x33, 0x44])

    var vm_p = ModSandboxVm(ModManifest("passive", "1.0", MOD_CAP_ALL, fuel_limit=50000))
    vm_p.load_wasm(wp, allow_unsigned=True)
    assert_equal(vm_p.call_export("init_read"), TRAP_NONE)
    assert_equal(vm_p.last_results[0].as_i32(), Int32(0x44332211))
    assert_equal(vm_p.call_export("drop_fail"), TRAP_MEMORY_OOB)

    # (c) Wasm 2.0 reference & table ops (`table.size`, `table.grow`, `ref.null`, `ref.is_null`, `ref.func`, `table.set`, `table.get`)
    var wt = _wasm_header()
    _push_sec(wt, 1, [UInt8(2), 0x60, 0, 1, WASM_VAL_I32, 0x60, 1, WASM_VAL_I32, 1, WASM_VAL_I32])
    _push_sec(wt, 3, [UInt8(2), 1, 0])  # f0: (i32)->i32 returns x+10; f1: ()->i32 tests table ops
    _push_sec(wt, 4, [UInt8(1), WASM_VAL_FUNCREF, 1, 2, 8])  # table min=2 max=8
    var et = List[UInt8]()
    _uleb(et, 1); _push_str(et, "test_tbl"); et.append(0); et.append(1)
    _push_sec(wt, 7, et)
    var tb0: List[UInt8] = [UInt8(0), 0x20, 0, 0x41, 10, 0x6A, 0x0B]
    # f1: grow by 3 with ref.null funcref (old=2); table.set(4, ref.func 0);
    # check ref.is_null(table.get(3))==1 + table.size()==5 + call_indirect(4, arg=32)==42 -> 48!
    var tb1: List[UInt8] = [
        UInt8(0),
        0xD0, WASM_VAL_FUNCREF, 0x41, 3, 0xFC, 15, 0, 0x1A,  # table.grow(null, 3); drop
        0x41, 4, 0xD2, 0, 0x26, 0,                           # table.set(4, ref.func 0)
        0x41, 3, 0x25, 0, 0xD1,                              # ref.is_null(table.get(3)) -> 1
        0xFC, 16, 0,                                         # table.size() -> 5
        0x6A,                                                # 1 + 5 = 6
        0x41, 32, 0x41, 4, 0x11, 1, 0,                       # call_indirect(slot=4, arg=32) -> 42
        0x6A,                                                # 6 + 42 = 48
        0x0B,
    ]
    var tcsec = List[UInt8]()
    _uleb(tcsec, 2); _uleb(tcsec, len(tb0)); tcsec.extend(tb0^); _uleb(tcsec, len(tb1)); tcsec.extend(tb1^)
    _push_sec(wt, 10, tcsec)

    var vm_t = ModSandboxVm(ModManifest("tbl20", "1.0", MOD_CAP_ALL, fuel_limit=50000))
    vm_t.load_wasm(wt, allow_unsigned=True)
    assert_equal(vm_t.call_export("test_tbl"), TRAP_NONE)
    assert_equal(vm_t.last_results[0].as_i32(), Int32(48))

    # (d) Capability-gated WASI Preview 1 (`fd_write`, `clock_time_get`, `random_get`, `proc_exit`)
    var ww = _wasm_header()
    _push_sec(ww, 1, [
        UInt8(5),
        0x60, 4, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_I32, 1, WASM_VAL_I32,  # 0: fd_write
        0x60, 3, WASM_VAL_I32, WASM_VAL_I64, WASM_VAL_I32, 1, WASM_VAL_I32,                # 1: clock_time_get
        0x60, 2, WASM_VAL_I32, WASM_VAL_I32, 1, WASM_VAL_I32,                              # 2: random_get
        0x60, 1, WASM_VAL_I32, 0,                                                          # 3: proc_exit
        0x60, 0, 1, WASM_VAL_I32,                                                          # 4: run_wasi
    ])
    var wi = List[UInt8]()
    _uleb(wi, 4)
    _push_str(wi, "wasi_snapshot_preview1"); _push_str(wi, "fd_write"); wi.append(0); wi.append(0)
    _push_str(wi, "wasi_snapshot_preview1"); _push_str(wi, "clock_time_get"); wi.append(0); wi.append(1)
    _push_str(wi, "wasi_snapshot_preview1"); _push_str(wi, "random_get"); wi.append(0); wi.append(2)
    _push_str(wi, "wasi_snapshot_preview1"); _push_str(wi, "proc_exit"); wi.append(0); wi.append(3)
    _push_sec(ww, 2, wi)
    _push_sec(ww, 3, [UInt8(1), 4])  # func 4 = run_wasi
    _push_sec(ww, 5, [UInt8(1), 1, 1, 1])
    var we = List[UInt8]()
    _uleb(we, 1); _push_str(we, "run_wasi"); we.append(0); we.append(4)
    _push_sec(ww, 7, we)
    # Body: iov at 0 = [ptr=32, len=5]; fd_write(1, 0, 1, 16); clock_time_get(0, 0, 64); random_get(80, 8); return i32.load(16)
    var wb: List[UInt8] = [
        UInt8(0),
        0x41, 0, 0x41, 32, 0x36, 2, 0,   # mem[0] = 32
        0x41, 4, 0x41, 5, 0x36, 2, 0,    # mem[4] = 5
        0x41, 1, 0x41, 0, 0x41, 1, 0x41, 16, 0x10, 0, 0x1A,  # fd_write
        0x41, 0, 0x42, 0, 0x41, 0xC0, 0x00, 0x10, 1, 0x1A,   # clock_time_get -> mem[64]
        0x41, 0xD0, 0x00, 0x41, 8, 0x10, 2, 0x1A,            # random_get(80, 8)
        0x41, 16, 0x28, 2, 0,                                # return nwritten (5)
        0x0B,
    ]
    var wc = List[UInt8]()
    _uleb(wc, 1); _uleb(wc, len(wb)); wc.extend(wb^)
    _push_sec(ww, 10, wc)
    # Active data segment at offset 32: "hello"
    _push_sec(ww, 11, [UInt8(1), 0, 0x41, 32, 0x0B, 5, 104, 101, 108, 108, 111])

    var vm_w = ModSandboxVm(ModManifest("wasi-mod", "1.0", MOD_CAP_ALL, fuel_limit=50000))
    vm_w.host_time_sec = 2.5
    vm_w.load_wasm(ww, allow_unsigned=True)
    assert_equal(vm_w.call_export("run_wasi"), TRAP_NONE)
    assert_equal(vm_w.last_results[0].as_i32(), Int32(5))
    assert_equal(len(vm_w.log_messages), 1)
    assert_equal(vm_w.log_messages[0], "hello")
    # Check clock_time_get wrote 2_500_000_000 ns at offset 64
    var ns_read: UInt64 = 0
    for k in range(8):
        ns_read |= UInt64(vm_w.memory[64 + k]) << UInt64(k * 8)
    assert_equal(ns_read, UInt64(2_500_000_000))
    # Capability-denied WASI `fd_write` without MOD_CAP_LOG
    var vm_w_denied = ModSandboxVm(ModManifest("wasi-no-log", "1.0", MOD_CAP_NONE, fuel_limit=50000))
    vm_w_denied.load_wasm(ww, allow_unsigned=True)
    assert_equal(vm_w_denied.call_export("run_wasi"), TRAP_CAPABILITY_DENIED)
    print("  [PASS] (11) Wasm 2.0 start section, passive data (memory.init/data.drop), table/ref ops & WASI Preview 1")


# ---------------------------------------------------------------------------
# (12) Validator Hardening, ARM64/x86_64 ISA Guards, Arena & PCG Null Safety
# ---------------------------------------------------------------------------

def test_12_validator_isa_guards_arena_and_pcg_safety() raises:
    # (a) `.flmod` delimiter injection rejected (`|` in mod_id / version)
    var bad_man = ModManifest("evil|1.0", "2.0", MOD_CAP_ALL)
    var dummy_w = _wasm_header()
    assert_equal(sign_flmod_manifest(bad_man, dummy_w, "secret"), "")
    assert_false(verify_flmod_manifest(bad_man, dummy_w, "secret"))

    # (b) Out-of-order section rejection (Export before Function)
    var w_ooo = _wasm_header()
    _push_sec(w_ooo, 1, [UInt8(1), 0x60, 0, 0])
    var oe = List[UInt8]()
    _uleb(oe, 1); _push_str(oe, "f"); oe.append(0); oe.append(0)
    _push_sec(w_ooo, 7, oe)
    _push_sec(w_ooo, 3, [UInt8(1), 0])
    _push_sec(w_ooo, 10, [UInt8(1), 2, 0, 0x0B])
    var vm_ooo = ModSandboxVm(ModManifest("ooo", "1.0", MOD_CAP_ALL))
    var ooo_rejected = False
    try:
        vm_ooo.load_wasm(w_ooo, allow_unsigned=True)
    except:
        ooo_rejected = True
    assert_true(ooo_rejected)
    assert_equal(vm_ooo.last_trap, TRAP_INVALID_MODULE)

    # (c) ARM64 emitter extended-register SP ops & branch range overflow flag
    var ae = Arm64Emitter()
    ae.add_sp_reg(13)
    ae.sub_sp_reg(13)
    assert_equal(ae.words[0], UInt32(0x8B2063FF) | (UInt32(13) << 16))
    assert_equal(ae.words[1], UInt32(0xCB2063FF) | (UInt32(13) << 16))
    assert_false(ae.overflow)
    var p_cond = ae.b_cond(0, 0)
    ae.patch_cond_or_cbz(p_cond, p_cond + 300000)  # exceeds 19-bit signed range!
    assert_true(ae.overflow)

    # (d) x86_64 emitter: REX force on setcc/movzx_r32_r8 for reg>=4 + f32.min/f64.max codegen + non-scalar blocktype rejection
    var xe = X86_64Emitter()
    xe.setcc(0x4, 6)  # RSI (sil) requires REX prefix 0x40
    assert_equal(xe.bytes[0], UInt8(0x40))
    var start_mz = xe.pc()
    xe.movzx_r32_r8(0, 7)  # RDI (dil) requires REX prefix 0x40
    assert_equal(xe.bytes[start_mz], UInt8(0x40))

    var xmod = WasmJitModuleInput()
    var xt = WasmJitTypeSig()
    xt.params.append(WASM_VAL_F64); xt.params.append(WASM_VAL_F64); xt.results.append(WASM_VAL_F64)
    xmod.types.append(xt^)
    var xf = WasmJitFuncInput(0)
    xf.code = [UInt8(0x20), 0, 0x20, 1, 0xA4, 0x0C, 0, 0x00, 0x0B]  # f64.min + br 0 + unreachable
    xmod.functions.append(xf^)
    var xres = jit_compile_x86_64(xmod)
    assert_true(xres.valid)
    assert_equal(xres.compiled_func_count, 1)

    # Reject non-scalar blocktype (e.g. 0x70 funcref) in both ARM64 & x86_64 JITs
    var bt_mod = WasmJitModuleInput()
    bt_mod.types.append(WasmJitTypeSig())
    var bt_f = WasmJitFuncInput(0)
    bt_f.code = [UInt8(0x02), WASM_VAL_FUNCREF, 0x0B, 0x0B]
    bt_mod.functions.append(bt_f^)
    assert_false(jit_compile_arm64(bt_mod).valid)
    assert_false(jit_compile_x86_64(bt_mod).valid)

    # (e) Arena allocator: rejects non-power-of-two alignment & returns 0 when block_count == WASM_ARENA_MAX_BLOCKS
    var arena = WasmSharedArena()
    arena.reset(65536, 1024 * 1024)
    assert_equal(arena.alloc(64, 3), 0)  # non-power-of-two align rejected
    for _ in range(WASM_ARENA_MAX_BLOCKS):
        assert_true(arena.alloc(64, 64) != 0)
    assert_equal(arena.alloc(64, 64), 0)  # block table full -> returns 0 cleanly!

    # (f) PCG runtime null-pointer guards
    assert_equal(flint_pcg_grid_res(0), 0)
    assert_equal(flint_pcg_finish_rows(0), Int32(-1))
    print("  [PASS] (12) Validator hardening, ARM64/x86_64 ISA guards, WasmSharedArena & PCG null safety")


# ---------------------------------------------------------------------------
# (13) Pod 1 Post-v24 Regressions: JIT Ref-Local Forgery, WASI DoS/UTF-8, PCG Clamp & Arena 64b
# ---------------------------------------------------------------------------

def test_13_pod1_p0_p1_p2_security_and_wasi_regressions() raises:
    # (a) JIT MUST reject funcref/externref locals, params & results (zero forged funcref(0)!)
    for rt_idx in range(2):
        var rt = WASM_VAL_FUNCREF if rt_idx == 0 else WASM_VAL_EXTERNREF
        # Ref local
        var rm = WasmJitModuleInput()
        var ts = WasmJitTypeSig()
        ts.results.append(WASM_VAL_I32)
        rm.types.append(ts^)
        var rf = WasmJitFuncInput(0)
        rf.local_types.append(rt)
        rf.code = [UInt8(0x41), 0, 0x0B]
        rm.functions.append(rf^)
        assert_false(jit_compile_arm64(rm).valid)
        assert_false(jit_compile_x86_64(rm).valid)

        # Ref param
        var pm = WasmJitModuleInput()
        var pts = WasmJitTypeSig()
        pts.params.append(rt)
        pm.types.append(pts^)
        var pf = WasmJitFuncInput(0)
        pf.code = [UInt8(0x0B)]
        pm.functions.append(pf^)
        assert_false(jit_compile_arm64(pm).valid)
        assert_false(jit_compile_x86_64(pm).valid)

        # Ref result
        var resm = WasmJitModuleInput()
        var rts = WasmJitTypeSig()
        rts.results.append(rt)
        resm.types.append(rts^)
        var resf = WasmJitFuncInput(0)
        resf.code = [UInt8(0xD0), rt, 0x0B]
        resm.functions.append(resf^)
        assert_false(jit_compile_arm64(resm).valid)
        assert_false(jit_compile_x86_64(resm).valid)

    # End-to-end ModSandboxVm check: funcref local initializes to null (ref.is_null == 1, NOT forged 0!)
    var w_ref = _wasm_header()
    _push_sec(w_ref, 1, [UInt8(1), 0x60, 0, 1, WASM_VAL_I32])
    _push_sec(w_ref, 3, [UInt8(1), 0])
    var re = List[UInt8]()
    _uleb(re, 1); _push_str(re, "chk_null"); re.append(0); re.append(0)
    _push_sec(w_ref, 7, re)
    # 1 funcref local: local.get 0; ref.is_null; end -> must return 1!
    var rb: List[UInt8] = [UInt8(1), 1, WASM_VAL_FUNCREF, 0x20, 0, 0xD1, 0x0B]
    var rc = List[UInt8]()
    _uleb(rc, 1); _uleb(rc, len(rb)); rc.extend(rb^)
    _push_sec(w_ref, 10, rc)
    var vm_ref = ModSandboxVm(ModManifest("ref-null", "1.0", MOD_CAP_ALL, fuel_limit=10000))
    vm_ref.enable_jit = True
    vm_ref.load_wasm(w_ref, allow_unsigned=True)
    assert_false(vm_ref.jit_module.is_func_compiled(0))
    assert_equal(vm_ref.call_export("chk_null"), TRAP_NONE)
    assert_equal(vm_ref.last_results[0].as_i32(), Int32(1))

    # Untyped `select` (0x1B) on funcref MUST be rejected by validator
    var w_sel = _wasm_header()
    _push_sec(w_sel, 1, [UInt8(1), 0x60, 0, 0])
    _push_sec(w_sel, 3, [UInt8(1), 0])
    var sb: List[UInt8] = [UInt8(0), 0xD0, WASM_VAL_FUNCREF, 0xD0, WASM_VAL_FUNCREF, 0x41, 1, 0x1B, 0x1A, 0x0B]
    var sc = List[UInt8]()
    _uleb(sc, 1); _uleb(sc, len(sb)); sc.extend(sb^)
    _push_sec(w_sel, 10, sc)
    var vm_sel = ModSandboxVm(ModManifest("bad-sel", "1.0", MOD_CAP_ALL))
    var sel_rejected = False
    try:
        vm_sel.load_wasm(w_sel, allow_unsigned=True)
    except:
        sel_rejected = True
    assert_true(sel_rejected)
    assert_equal(vm_sel.last_trap, TRAP_INVALID_MODULE)

    # Out-of-bounds global.get rejected by both ARM64 & x86_64 JITs when n_globals > 0
    var gm = WasmJitModuleInput()
    gm.n_globals = 1
    var gts = WasmJitTypeSig()
    gts.results.append(WASM_VAL_I32)
    gm.types.append(gts^)
    var gf = WasmJitFuncInput(0)
    gf.code = [UInt8(0x23), 5, 0x0B]
    gm.functions.append(gf^)
    assert_false(jit_compile_arm64(gm).valid)
    assert_false(jit_compile_x86_64(gm).valid)

    # Wasm 2.0 table/ref ops in jit_count_entry_bb_ops & jit_compute_max_stack_depth
    var tbl_code: List[UInt8] = [
        0xD0, WASM_VAL_FUNCREF, 0x41, 2, 0xFC, 15, 0, 0x1A,  # table.grow
        0x41, 0, 0xD2, 0, 0x26, 0,                            # table.set
        0x41, 0, 0x25, 0, 0xD1,                               # table.get + ref.is_null
        0xFC, 16, 0, 0x6A,                                    # table.size + add
        0x0B,
    ]
    assert_true(jit_count_entry_bb_ops(tbl_code) >= 12)
    assert_true(jit_compute_max_stack_depth(tbl_code, 0) >= 2)

    # (b) WASI `fd_write` huge-iovec fuel safety & UTF-8 512-byte truncation
    var ww = _wasm_header()
    _push_sec(ww, 1, [
        UInt8(5),
        0x60, 4, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_I32, 1, WASM_VAL_I32,  # 0: fd_write
        0x60, 3, WASM_VAL_I32, WASM_VAL_I64, WASM_VAL_I32, 1, WASM_VAL_I32,                # 1: clock_time_get
        0x60, 2, WASM_VAL_I32, WASM_VAL_I32, 1, WASM_VAL_I32,                              # 2: random_get
        0x60, 1, WASM_VAL_I32, 0,                                                          # 3: proc_exit
        0x60, 2, WASM_VAL_I32, WASM_VAL_I32, 1, WASM_VAL_I32,                              # 4: (a, b) -> i32
    ])
    var wi = List[UInt8]()
    _uleb(wi, 4)
    _push_str(wi, "wasi_snapshot_preview1"); _push_str(wi, "fd_write"); wi.append(0); wi.append(0)
    _push_str(wi, "wasi_snapshot_preview1"); _push_str(wi, "clock_time_get"); wi.append(0); wi.append(1)
    _push_str(wi, "wasi_snapshot_preview1"); _push_str(wi, "random_get"); wi.append(0); wi.append(2)
    _push_str(wi, "wasi_snapshot_preview1"); _push_str(wi, "proc_exit"); wi.append(0); wi.append(3)
    _push_sec(ww, 2, wi)
    # Functions 4..7 all type 4: (a, b) -> i32
    _push_sec(ww, 3, [UInt8(4), 4, 4, 4, 4])
    _push_sec(ww, 5, [UInt8(1), 1, 2, 2])  # 2 pages = 131072 bytes
    var we = List[UInt8]()
    _uleb(we, 4)
    _push_str(we, "do_write"); we.append(0); we.append(4)
    _push_str(we, "do_clock"); we.append(0); we.append(5)
    _push_str(we, "do_rng"); we.append(0); we.append(6)
    _push_str(we, "do_exit"); we.append(0); we.append(7)
    _push_sec(ww, 7, we)
    # f4(iovs_ptr, iovs_len) -> fd_write(1, iovs_ptr, iovs_len, 1024)
    var wb4: List[UInt8] = [UInt8(0), 0x41, 1, 0x20, 0, 0x20, 1, 0x41, 0x80, 0x08, 0x10, 0, 0x0B]
    # f5(clock_id, unused) -> clock_time_get(clock_id, 0, 1024)
    var wb5: List[UInt8] = [UInt8(0), 0x20, 0, 0x42, 0, 0x41, 0x80, 0x08, 0x10, 1, 0x0B]
    # f6(buf_ptr, buf_len) -> random_get(buf_ptr, buf_len)
    var wb6: List[UInt8] = [UInt8(0), 0x20, 0, 0x20, 1, 0x10, 2, 0x0B]
    # f7(code, unused) -> proc_exit(code); return 0
    var wb7: List[UInt8] = [UInt8(0), 0x20, 0, 0x10, 3, 0x41, 0, 0x0B]
    var wc = List[UInt8]()
    _uleb(wc, 4)
    _uleb(wc, len(wb4)); wc.extend(wb4^)
    _uleb(wc, len(wb5)); wc.extend(wb5^)
    _uleb(wc, len(wb6)); wc.extend(wb6^)
    _uleb(wc, len(wb7)); wc.extend(wb7^)
    _push_sec(ww, 10, wc)

    var vm_w = ModSandboxVm(ModManifest("wasi-sec", "1.0", MOD_CAP_ALL, fuel_limit=50000, max_memory_pages=2))
    vm_w.load_wasm(ww, allow_unsigned=True)
    # Populate 64 huge iovecs at offset 0: each pointing to [ptr=2048, len=65536] -> 4 MiB total!
    for ii in range(64):
        assert_true(vm_w.mem_write_i32(ii * 8, Int32(2048)))
        assert_true(vm_w.mem_write_i32(ii * 8 + 4, Int32(65536)))
    # Fill bytes [2048..2048+510) with 'A' and [2048+510..2048+514) with 4-byte UTF-8 emoji F0 9F 98 80
    for k in range(510):
        vm_w.memory[2048 + k] = UInt8(65)
    vm_w.memory[2048 + 510] = UInt8(0xF0)
    vm_w.memory[2048 + 511] = UInt8(0x9F)
    vm_w.memory[2048 + 512] = UInt8(0x98)
    vm_w.memory[2048 + 513] = UInt8(0x80)

    # Low fuel (30 < 64 iovecs) MUST trap TRAP_OUT_OF_FUEL cleanly
    assert_equal(
        vm_w.call_export("do_write", [WasmVal.i32(0), WasmVal.i32(64)], call_fuel_cap=30),
        TRAP_OUT_OF_FUEL,
    )
    # Sufficient fuel executes fast (O(512) copy), accounts full 64*65536 bytes, and backs off partial UTF-8!
    assert_equal(
        vm_w.call_export("do_write", [WasmVal.i32(0), WasmVal.i32(64)], call_fuel_cap=500),
        TRAP_NONE,
    )
    var nw = vm_w.mem_read_i32(1024)
    assert_true(nw[0])
    assert_equal(nw[1], Int32(64 * 65536))
    assert_equal(len(vm_w.log_messages), 1)
    assert_equal(vm_w.log_messages[0].byte_length(), 510)  # Backed off partial 2 bytes of 4-byte UTF-8!

    # Unknown clock_id -> WASI EINVAL (28)
    assert_equal(vm_w.call_export("do_clock", [WasmVal.i32(99), WasmVal.i32(0)]), TRAP_NONE)
    assert_equal(vm_w.last_results[0].as_i32(), Int32(28))

    # random_get byte-proportional fuel & deterministic reset on load_wasm
    assert_equal(
        vm_w.call_export("do_rng", [WasmVal.i32(4096), WasmVal.i32(4096)], call_fuel_cap=20),
        TRAP_OUT_OF_FUEL,
    )
    assert_equal(
        vm_w.call_export("do_rng", [WasmVal.i32(4096), WasmVal.i32(16)], call_fuel_cap=200),
        TRAP_NONE,
    )
    var rng_snap0 = vm_w.mem_read_i32(4096)[1]
    vm_w.load_wasm(ww, allow_unsigned=True)
    assert_equal(
        vm_w.call_export("do_rng", [WasmVal.i32(4096), WasmVal.i32(16)], call_fuel_cap=200),
        TRAP_NONE,
    )
    assert_equal(vm_w.mem_read_i32(4096)[1], rng_snap0)

    # proc_exit(0) clears last_trap_msg
    assert_equal(vm_w.call_export("do_exit", [WasmVal.i32(0), WasmVal.i32(0)]), TRAP_NONE)
    assert_true(vm_w.wasi_exited)
    assert_equal(vm_w.wasi_exit_code, 0)
    assert_equal(vm_w.last_trap_msg, "")

    # call_export rejects extra arguments cleanly
    assert_equal(
        vm_w.call_export("do_clock", [WasmVal.i32(0), WasmVal.i32(0), WasmVal.i32(1)]),
        TRAP_BOUNDS,
    )

    # `start` function trap releases jit_module cleanly
    var w_st = _wasm_header()
    _push_sec(w_st, 1, [UInt8(1), 0x60, 0, 0])
    _push_sec(w_st, 3, [UInt8(1), 0])
    _push_sec(w_st, 8, [UInt8(0)])
    _push_sec(w_st, 10, [UInt8(1), 3, 0, 0x00, 0x0B])  # unreachable in start
    var vm_st = ModSandboxVm(ModManifest("st-trap", "1.0", MOD_CAP_ALL))
    var st_failed = False
    try:
        vm_st.load_wasm(w_st, allow_unsigned=True)
    except:
        st_failed = True
    assert_true(st_failed)
    assert_false(vm_st.wasm_loaded)
    assert_false(vm_st.jit_module.valid)

    # Invalid UTF-8 export name rejected at parse time
    var w_bad_utf8 = _wasm_header()
    _push_sec(w_bad_utf8, 1, [UInt8(1), 0x60, 0, 0])
    _push_sec(w_bad_utf8, 3, [UInt8(1), 0])
    _push_sec(w_bad_utf8, 7, [UInt8(1), 2, 0xFF, 0xFE, 0, 0])  # invalid UTF-8 export name
    _push_sec(w_bad_utf8, 10, [UInt8(1), 2, 0, 0x0B])
    var vm_u8 = ModSandboxVm(ModManifest("bad-u8", "1.0", MOD_CAP_ALL))
    var u8_rejected = False
    try:
        vm_u8.load_wasm(w_bad_utf8, allow_unsigned=True)
    except:
        u8_rejected = True
    assert_true(u8_rejected)
    assert_equal(vm_u8.last_trap, TRAP_INVALID_MODULE)

    # (c) pcg_runtime `grid_res` clamping & arena_alloc 64-bit offset truncation guard
    var pcg = WasmPcgWorld(1337)
    pcg.params.grid_res = Int32(9999)
    var pcg_ptr = Int(Pointer(to=pcg))
    assert_equal(flint_pcg_grid_res(pcg_ptr), PCG_MAX_GRID)
    assert_equal(flint_pcg_rows(pcg_ptr, 0, PCG_MAX_GRID + 1), 0)
    assert_true(flint_pcg_rows(pcg_ptr, 0, PCG_MAX_GRID) != 0)
    assert_true(flint_pcg_finish_rows(pcg_ptr) > 0)
    assert_equal(Int(pcg.grid_res), PCG_MAX_GRID)

    pcg.params.grid_res = Int32(1)  # would div-by-zero without clamping to >= 8!
    assert_equal(flint_pcg_grid_res(pcg_ptr), 8)
    assert_true(pcg.cook() > 0)
    assert_equal(Int(pcg.grid_res), 8)

    var arena = WasmSharedArena()
    arena.reset(65536, 1024 * 1024)
    var p0 = arena.alloc(128, 64)
    assert_true(p0 >= 65536)
    var used_before = arena.used_bytes()
    # 64-bit aliased address (p0 + 2^32) MUST NOT truncate to 32-bit and free live block p0!
    assert_false(arena.free(p0 + (1 << 32)))
    assert_equal(arena.used_bytes(), used_before)
    assert_true(arena.free(p0))
    assert_equal(arena.used_bytes(), 0)
    # Overflowing base_addr reset yields empty arena safely
    arena.reset(Int.MAX - 16, 4096)
    assert_equal(Int(arena.capacity), 0)
    print("  [PASS] (13) Pod 1 P0/P1/P2 regressions: JIT ref-local guard, WASI fuel/UTF-8, PCG clamp & Arena 64b")


def _bytes_contains(haystack: List[UInt8], needle: List[UInt8]) -> Bool:
    var n = len(haystack)
    var m = len(needle)
    if m == 0 or m > n:
        return False
    for i in range(n - m + 1):
        var matched = True
        for j in range(m):
            if haystack[i + j] != needle[j]:
                matched = False
                break
        if matched:
            return True
    return False


# ---------------------------------------------------------------------------
# (14) Round 4 (v27): Multi-Value, s33 Blocktype, O(1) br_table, Tail Calls,
#      Passive/Declarative Elem + table.init/elem.drop, Extended Const & Win64 ABI
# ---------------------------------------------------------------------------

def test_14_v27_multivalue_tailcall_brtable_elem_const_and_win64() raises:
    # (a) Multi-value functions, calls, s33 blocktype block/if/loop & multi-value br unwind
    var mv = _wasm_header()
    # Type 0: (i32, i32) -> (i32, i32)
    # Type 1: (i32, i32, i32) -> (i32, i32, i32)
    _push_sec(mv, 1, [
        UInt8(2),
        0x60, 2, WASM_VAL_I32, WASM_VAL_I32, 2, WASM_VAL_I32, WASM_VAL_I32,
        0x60, 3, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_I32, 3, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_I32,
    ])
    # Func 0: swap (type 0), Func 1: mv_block_if (type 1), Func 2: mv_loop (type 0)
    _push_sec(mv, 3, [UInt8(3), 0, 1, 0])
    var mv_exp = List[UInt8]()
    _uleb(mv_exp, 3)
    _push_str(mv_exp, "swap"); mv_exp.append(0); mv_exp.append(0)
    _push_str(mv_exp, "mv_block_if"); mv_exp.append(0); mv_exp.append(1)
    _push_str(mv_exp, "mv_loop"); mv_exp.append(0); mv_exp.append(2)
    _push_sec(mv, 7, mv_exp)
    # f0 swap(a, b) -> (b, a)
    var mvb0: List[UInt8] = [UInt8(0), 0x20, 1, 0x20, 0, 0x0B]
    # f1 mv_block_if(a, b, flag) -> (r0, r1, a*b)
    var mvb1: List[UInt8] = [
        UInt8(0),
        0x20, 0, 0x20, 1,        # push a, b (inputs for if type 0)
        0x20, 2,                 # push flag
        0x04, 0x00,              # if (type 0: (i32, i32) -> (i32, i32))
          0x10, 0,               # call swap(a, b) -> (b, a)
        0x05,                    # else
          0x02, 0x00,            # block (type 0: (i32, i32) -> (i32, i32))
            0x41, 0x6F, 0x41, 0x5E,  # push 2 extra junk slots to test multi-value br unwind!
            0x20, 0, 0x20, 1, 0x6A,  # a + b
            0x20, 0, 0x20, 1, 0x6B,  # a - b
            0x0C, 0,                 # br 0 (preserves top 2 values, drops 4!)
          0x0B,
        0x0B,
        # Also test if (type 0) WITHOUT else: if flag==2, swap again; else leave untouched!
        0x20, 2, 0x41, 2, 0x46,  # flag == 2?
        0x04, 0x00,              # if (type 0) without else
          0x10, 0,
        0x0B,
        0x20, 0, 0x20, 1, 0x6C,  # 3rd return value: a * b
        0x0B,
    ]
    # f2 mv_loop(n, acc) -> (0, acc + sum(1..n)) using multi-value loop (type 0)
    var mvb2: List[UInt8] = [
        UInt8(0),
        0x20, 0, 0x20, 1,        # push (n, acc)
        0x03, 0x00,              # loop (type 0: (i32, i32) -> (i32, i32))
          0x21, 1, 0x22, 0,      # local 1 = acc; local 0 = n (stack: [n])
          0x45,                  # n == 0?
          0x04, WASM_BLOCK_VOID,
            0x20, 0, 0x20, 1, 0x0F,  # return (0, acc)
          0x0B,
          0x41, 0x77,            # junk slot to test multi-value loop br 0 unwind!
          0x20, 0, 0x41, 1, 0x6B,    # n - 1
          0x20, 1, 0x20, 0, 0x6A,    # acc + n
          0x0C, 0,                   # br 0 (preserves 2 loop params!)
        0x0B,
        0x0B,
    ]
    var mv_code = List[UInt8]()
    _uleb(mv_code, 3)
    _uleb(mv_code, len(mvb0)); mv_code.extend(mvb0^)
    _uleb(mv_code, len(mvb1)); mv_code.extend(mvb1^)
    _uleb(mv_code, len(mvb2)); mv_code.extend(mvb2^)
    _push_sec(mv, 10, mv_code)

    var r_swp = _run_diff(mv, "swap", [WasmVal.i32(11), WasmVal.i32(29)])
    assert_equal(r_swp[0], TRAP_NONE)
    assert_equal(len(r_swp[1]), 2)
    assert_equal(r_swp[1][0].as_i32(), Int32(29))
    assert_equal(r_swp[1][1].as_i32(), Int32(11))

    # flag=1 -> (b, a, a*b) = (7, 10, 70)
    var r_mv1 = _run_diff(mv, "mv_block_if", [WasmVal.i32(10), WasmVal.i32(7), WasmVal.i32(1)])
    assert_equal(r_mv1[0], TRAP_NONE)
    assert_equal(len(r_mv1[1]), 3)
    assert_equal(r_mv1[1][0].as_i32(), Int32(7))
    assert_equal(r_mv1[1][1].as_i32(), Int32(10))
    assert_equal(r_mv1[1][2].as_i32(), Int32(70))

    # flag=0 -> else branch br 0 unwind -> (a+b, a-b, a*b) = (17, 3, 70)
    var r_mv0 = _run_diff(mv, "mv_block_if", [WasmVal.i32(10), WasmVal.i32(7), WasmVal.i32(0)])
    assert_equal(r_mv0[0], TRAP_NONE)
    assert_equal(r_mv0[1][0].as_i32(), Int32(17))
    assert_equal(r_mv0[1][1].as_i32(), Int32(3))
    assert_equal(r_mv0[1][2].as_i32(), Int32(70))

    # flag=2 -> then branch swaps to (7, 10), then no-else if swaps back to (10, 7, 70)
    var r_mv2 = _run_diff(mv, "mv_block_if", [WasmVal.i32(10), WasmVal.i32(7), WasmVal.i32(2)])
    assert_equal(r_mv2[0], TRAP_NONE)
    assert_equal(r_mv2[1][0].as_i32(), Int32(10))
    assert_equal(r_mv2[1][1].as_i32(), Int32(7))
    assert_equal(r_mv2[1][2].as_i32(), Int32(70))

    # Multi-value loop sum(1..10) -> (0, 55)
    var r_mvl = _run_diff(mv, "mv_loop", [WasmVal.i32(10), WasmVal.i32(0)])
    assert_equal(r_mvl[0], TRAP_NONE)
    assert_equal(len(r_mvl[1]), 2)
    assert_equal(r_mvl[1][0].as_i32(), Int32(0))
    assert_equal(r_mvl[1][1].as_i32(), Int32(55))

    # (b) 12-way O(1) br_table jump table on ARM64 (differential + instruction encoding check)
    var sw12_ops = List[UInt8]()
    sw12_ops.append(0x02); sw12_ops.append(WASM_VAL_I32)  # outer result block
    for _ in range(13):  # 12 cases + 1 default block
        sw12_ops.append(0x02); sw12_ops.append(WASM_BLOCK_VOID)
    sw12_ops.append(0x41); sw12_ops.append(0x55)  # extra junk slot to verify unwind via jump-table stub
    sw12_ops.append(0x20); sw12_ops.append(0x00)  # selector
    sw12_ops.append(0x0E); _uleb(sw12_ops, 12)
    for ci in range(13):
        _uleb(sw12_ops, ci)
    for ci in range(12):
        sw12_ops.append(0x0B)  # end block for case ci
        sw12_ops.append(0x41); _sleb32(sw12_ops, Int32((ci + 1) * 100))
        sw12_ops.append(0x0C); _uleb(sw12_ops, 12 - ci)  # br to outer result block
    sw12_ops.append(0x0B)  # end default block
    sw12_ops.append(0x41); _sleb32(sw12_ops, Int32(-1))
    sw12_ops.append(0x0B)  # end outer result block
    var sw12_w = _make_single_fn_mod("sw12", [WASM_VAL_I32], [WASM_VAL_I32], 0, sw12_ops)
    for ci in range(12):
        var r_ci = _run_diff(sw12_w, "sw12", [WasmVal.i32(Int32(ci))])
        assert_equal(r_ci[0], TRAP_NONE)
        assert_equal(r_ci[1][0].as_i32(), Int32((ci + 1) * 100))
    assert_equal(_run_diff(sw12_w, "sw12", [WasmVal.i32(12)])[1][0].as_i32(), Int32(-1))
    assert_equal(_run_diff(sw12_w, "sw12", [WasmVal.i32(999)])[1][0].as_i32(), Int32(-1))
    assert_equal(_run_diff(sw12_w, "sw12", [WasmVal.i32(-1)])[1][0].as_i32(), Int32(-1))

    # Verify ARM64 emitted O(1) ADR + LDRSW + BR jump table instructions (explicitly cross-compiled so x86_64 hosts never OOB!)
    var sw12_mod = WasmJitModuleInput()
    var sw12_ts = WasmJitTypeSig()
    sw12_ts.params.append(WASM_VAL_I32)
    sw12_ts.results.append(WASM_VAL_I32)
    sw12_mod.types.append(sw12_ts^)
    var sw12_fn = WasmJitFuncInput(0)
    sw12_fn.code = sw12_ops.copy()
    sw12_fn.code.append(0x0B)
    sw12_mod.functions.append(sw12_fn^)
    var sw12_arm64 = jit_compile_arm64(sw12_mod)
    assert_true(sw12_arm64.valid)
    assert_equal(len(sw12_arm64.code_bytes) % 4, 0)
    var saw_adr = False
    var saw_ldrsw_reg = False
    var saw_br = False
    ref cb12_arm = sw12_arm64.code_bytes
    for wi in range(0, len(cb12_arm), 4):
        var word = (
            UInt32(cb12_arm[wi])
            | (UInt32(cb12_arm[wi + 1]) << 8)
            | (UInt32(cb12_arm[wi + 2]) << 16)
            | (UInt32(cb12_arm[wi + 3]) << 24)
        )
        if (word & UInt32(0x9F000000)) == UInt32(0x10000000):
            saw_adr = True
        if (word & UInt32(0xFFE0FC00)) == UInt32(0xB8A07800):
            saw_ldrsw_reg = True
        if (word & UInt32(0xFFFFFC1F)) == UInt32(0xD61F0000):
            saw_br = True
    assert_true(saw_adr and saw_ldrsw_reg and saw_br)

    var vm_sw12 = ModSandboxVm(ModManifest("sw12-chk", "1.0", MOD_CAP_ALL, fuel_limit=10000))
    vm_sw12.load_wasm(sw12_w, allow_unsigned=True)
    assert_true(vm_sw12.jit_module.valid)
    if current_jit_arch() == "aarch64":
        var host_adr = False
        var host_ldrsw = False
        var host_br = False
        ref cb12 = vm_sw12.jit_module.code_bytes
        assert_equal(len(cb12) % 4, 0)
        for wi in range(0, len(cb12), 4):
            var word = (
                UInt32(cb12[wi])
                | (UInt32(cb12[wi + 1]) << 8)
                | (UInt32(cb12[wi + 2]) << 16)
                | (UInt32(cb12[wi + 3]) << 24)
            )
            if (word & UInt32(0x9F000000)) == UInt32(0x10000000):
                host_adr = True
            if (word & UInt32(0xFFE0FC00)) == UInt32(0xB8A07800):
                host_ldrsw = True
            if (word & UInt32(0xFFFFFC1F)) == UInt32(0xD61F0000):
                host_br = True
        assert_true(host_adr and host_ldrsw and host_br)

    # (c) Wasm 3.0 Tail Calls: 500-deep & 10,000-deep `return_call` + `return_call_indirect` ping-pong
    var tc_ops: List[UInt8] = [
        0x20, 0, 0x45,              # n == 0?
        0x04, WASM_BLOCK_VOID,
          0x20, 1, 0x0F,            # return acc
        0x0B,
        0x41, 42,                   # junk value to verify return_call unwinds caller frame operands
        0x20, 0, 0x41, 1, 0x6B,     # n - 1
        0x20, 1, 0x20, 0, 0x6A,     # acc + n
        0x12, 0,                    # return_call 0
    ]
    var tc_w = _make_single_fn_mod("tail_sum", [WASM_VAL_I32, WASM_VAL_I32], [WASM_VAL_I32], 0, tc_ops)
    var r_tc500 = _run_diff(tc_w, "tail_sum", [WasmVal.i32(500), WasmVal.i32(0)], fuel=500_000)
    assert_equal(r_tc500[0], TRAP_NONE)
    assert_equal(r_tc500[1][0].as_i32(), Int32(125250))

    var r_tc10k = _run_diff(tc_w, "tail_sum", [WasmVal.i32(10000), WasmVal.i32(0)], fuel=2_000_000)
    assert_equal(r_tc10k[0], TRAP_NONE)
    assert_equal(r_tc10k[1][0].as_i32(), Int32(50005000))

    # Mutual indirect tail recursion via `return_call_indirect`: even(500)==1, even(501)==0
    var tci = _wasm_header()
    _push_sec(tci, 1, [UInt8(1), 0x60, 1, WASM_VAL_I32, 1, WASM_VAL_I32])
    _push_sec(tci, 3, [UInt8(2), 0, 0])
    _push_sec(tci, 4, [UInt8(1), WASM_VAL_FUNCREF, 1, 2, 2])
    var tci_exp = List[UInt8]()
    _uleb(tci_exp, 1); _push_str(tci_exp, "is_even"); tci_exp.append(0); tci_exp.append(0)
    _push_sec(tci, 7, tci_exp)
    _push_sec(tci, 9, [UInt8(1), 0, 0x41, 0, 0x0B, 2, 0, 1])  # table[0]=even, table[1]=odd
    # even(n): if n==0 return 1; return_call_indirect type=0 tbl=0 (n-1, slot=1)
    var eb0: List[UInt8] = [
        UInt8(0), 0x20, 0, 0x45, 0x04, WASM_BLOCK_VOID, 0x41, 1, 0x0F, 0x0B,
        0x20, 0, 0x41, 1, 0x6B, 0x41, 1, 0x13, 0, 0, 0x0B,
    ]
    # odd(n): if n==0 return 0; return_call_indirect type=0 tbl=0 (n-1, slot=0)
    var eb1: List[UInt8] = [
        UInt8(0), 0x20, 0, 0x45, 0x04, WASM_BLOCK_VOID, 0x41, 0, 0x0F, 0x0B,
        0x20, 0, 0x41, 1, 0x6B, 0x41, 0, 0x13, 0, 0, 0x0B,
    ]
    var tci_c = List[UInt8]()
    _uleb(tci_c, 2)
    _uleb(tci_c, len(eb0)); tci_c.extend(eb0^)
    _uleb(tci_c, len(eb1)); tci_c.extend(eb1^)
    _push_sec(tci, 10, tci_c)
    assert_equal(_run_diff(tci, "is_even", [WasmVal.i32(500)], fuel=500_000)[1][0].as_i32(), Int32(1))
    assert_equal(_run_diff(tci, "is_even", [WasmVal.i32(501)], fuel=500_000)[1][0].as_i32(), Int32(0))

    # Validator MUST reject `return_call` with mismatched result signature
    var bad_tc = _wasm_header()
    _push_sec(bad_tc, 1, [UInt8(2), 0x60, 0, 1, WASM_VAL_I32, 0x60, 0, 1, WASM_VAL_I64])
    _push_sec(bad_tc, 3, [UInt8(2), 0, 1])
    var bt_c = List[UInt8]()
    _uleb(bt_c, 2)
    bt_c.append(4); bt_c.append(0); bt_c.append(0x12); bt_c.append(1); bt_c.append(0x0B)  # i32 fn return_call i64 fn
    bt_c.append(4); bt_c.append(0); bt_c.append(0x42); bt_c.append(0); bt_c.append(0x0B)
    _push_sec(bad_tc, 10, bt_c)
    var vm_bad_tc = ModSandboxVm(ModManifest("bad-tc", "1.0", MOD_CAP_ALL))
    var tc_rejected = False
    try:
        vm_bad_tc.load_wasm(bad_tc, allow_unsigned=True)
    except:
        tc_rejected = True
    assert_true(tc_rejected)
    assert_equal(vm_bad_tc.last_trap, TRAP_INVALID_MODULE)

    # (d) Passive/Active/Declarative Element Segments (flags=1, 2, 3) & `table.init` / `elem.drop`
    var el = _wasm_header()
    # Type 0: () -> i32, Type 1: (i32) -> i32, Type 2: (i32, i32, i32) -> ()
    _push_sec(el, 1, [
        UInt8(3),
        0x60, 0, 1, WASM_VAL_I32,
        0x60, 1, WASM_VAL_I32, 1, WASM_VAL_I32,
        0x60, 3, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_I32, 0,
    ])
    # f0..f2: constants 10/20/30 (type 0); f3: call_slot (type 1); f4: do_init0 (type 2);
    # f5: do_drop0 (type 0); f6: do_init2 (type 2, declarative)
    _push_sec(el, 3, [UInt8(7), 0, 0, 0, 1, 2, 0, 2])
    _push_sec(el, 4, [UInt8(1), WASM_VAL_FUNCREF, 1, 4, 4])
    var el_exp = List[UInt8]()
    _uleb(el_exp, 4)
    _push_str(el_exp, "call_slot"); el_exp.append(0); el_exp.append(3)
    _push_str(el_exp, "init0"); el_exp.append(0); el_exp.append(4)
    _push_str(el_exp, "drop0"); el_exp.append(0); el_exp.append(5)
    _push_str(el_exp, "init2"); el_exp.append(0); el_exp.append(6)
    _push_sec(el, 7, el_exp)
    # 3 element segments:
    #   seg 0: flags=1 (passive), elemkind=0x00, [f0, f1, f2]
    #   seg 1: flags=2 (active, table 0), offset=3, elemkind=0x00, [f2]
    #   seg 2: flags=3 (declarative), elemkind=0x00, [f0]
    _push_sec(el, 9, [
        UInt8(3),
        1, 0x00, 3, 0, 1, 2,
        2, 0, 0x41, 3, 0x0B, 0x00, 1, 2,
        3, 0x00, 1, 0,
    ])
    var elb0: List[UInt8] = [UInt8(0), 0x41, 10, 0x0B]
    var elb1: List[UInt8] = [UInt8(0), 0x41, 20, 0x0B]
    var elb2: List[UInt8] = [UInt8(0), 0x41, 30, 0x0B]
    var elb3: List[UInt8] = [UInt8(0), 0x20, 0, 0x11, 0, 0, 0x0B]  # call_indirect type=0 tbl=0
    var elb4: List[UInt8] = [UInt8(0), 0x20, 0, 0x20, 1, 0x20, 2, 0xFC, 12, 0, 0, 0x0B]  # table.init elem=0 tbl=0
    var elb5: List[UInt8] = [UInt8(0), 0xFC, 13, 0, 0x41, 1, 0x0B]  # elem.drop 0; return 1
    var elb6: List[UInt8] = [UInt8(0), 0x20, 0, 0x20, 1, 0x20, 2, 0xFC, 12, 2, 0, 0x0B]  # table.init elem=2 tbl=0
    var el_c = List[UInt8]()
    _uleb(el_c, 7)
    _uleb(el_c, len(elb0)); el_c.extend(elb0^)
    _uleb(el_c, len(elb1)); el_c.extend(elb1^)
    _uleb(el_c, len(elb2)); el_c.extend(elb2^)
    _uleb(el_c, len(elb3)); el_c.extend(elb3^)
    _uleb(el_c, len(elb4)); el_c.extend(elb4^)
    _uleb(el_c, len(elb5)); el_c.extend(elb5^)
    _uleb(el_c, len(elb6)); el_c.extend(elb6^)
    _push_sec(el, 10, el_c)

    var vm_el = ModSandboxVm(ModManifest("elem-ops", "1.0", MOD_CAP_ALL, fuel_limit=50000))
    vm_el.load_wasm(el, allow_unsigned=True)
    # Active flags=2 segment populated table[3] = f2 -> 30
    assert_equal(vm_el.call_export("call_slot", [WasmVal.i32(3)]), TRAP_NONE)
    assert_equal(vm_el.last_results[0].as_i32(), Int32(30))
    # Slot 0 is initially uninitialized null
    assert_equal(vm_el.call_export("call_slot", [WasmVal.i32(0)]), TRAP_UNREACHABLE)
    # table.init passive seg 0 -> table[0..2] = [f0, f1, f2]
    assert_equal(vm_el.call_export("init0", [WasmVal.i32(0), WasmVal.i32(0), WasmVal.i32(3)]), TRAP_NONE)
    assert_equal(vm_el.call_export("call_slot", [WasmVal.i32(0)]), TRAP_NONE)
    assert_equal(vm_el.last_results[0].as_i32(), Int32(10))
    assert_equal(vm_el.call_export("call_slot", [WasmVal.i32(1)]), TRAP_NONE)
    assert_equal(vm_el.last_results[0].as_i32(), Int32(20))
    assert_equal(vm_el.call_export("call_slot", [WasmVal.i32(2)]), TRAP_NONE)
    assert_equal(vm_el.last_results[0].as_i32(), Int32(30))
    # elem.drop 0 -> subsequent non-empty table.init traps TRAP_BOUNDS, empty (0,0,0) succeeds!
    assert_equal(vm_el.call_export("drop0"), TRAP_NONE)
    assert_equal(vm_el.call_export("init0", [WasmVal.i32(0), WasmVal.i32(0), WasmVal.i32(0)]), TRAP_NONE)
    assert_equal(vm_el.call_export("init0", [WasmVal.i32(0), WasmVal.i32(0), WasmVal.i32(1)]), TRAP_BOUNDS)
    # Declarative seg 2 is dropped upon instantiation -> non-empty table.init traps TRAP_BOUNDS!
    assert_equal(vm_el.call_export("init2", [WasmVal.i32(0), WasmVal.i32(0), WasmVal.i32(1)]), TRAP_BOUNDS)

    # (e) Imported Global + `global.get` & Wasm 3.0 Extended Const Init Exprs (global/elem/data)
    var ec = _wasm_header()
    _push_sec(ec, 1, [
        UInt8(2),
        0x60, 0, 1, WASM_VAL_I32,  # type 0: () -> i32
        0x60, 0, 1, WASM_VAL_I64,  # type 1: () -> i64
    ])
    # Import section: 1 imported immutable i32 global (global 0)
    var ec_imp = List[UInt8]()
    _uleb(ec_imp, 1)
    _push_str(ec_imp, "env"); _push_str(ec_imp, "base_off"); ec_imp.append(0x03); ec_imp.append(WASM_VAL_I32); ec_imp.append(0)
    _push_sec(ec, 2, ec_imp)
    # f0 (type 0): returns 777; f1 (type 0): returns global2 + load(20) + call_indirect(2); f2 (type 1): returns global3
    _push_sec(ec, 3, [UInt8(3), 0, 0, 1])
    _push_sec(ec, 4, [UInt8(1), WASM_VAL_FUNCREF, 1, 4, 4])
    _push_sec(ec, 5, [UInt8(1), 1, 1, 2])
    # Global section:
    #   global 1 (immut i32): i32.const 16; global.get 0; i32.add -> 16
    #   global 2 (immut i32): global.get 1; i32.const 3; i32.mul; i32.const 4; i32.sub -> 44
    #   global 3 (immut i64): i64.const 1000; i64.const 500; i64.mul; i64.const 123; i64.add; i64.const 23; i64.sub -> 500100
    var ec_g = List[UInt8]()
    _uleb(ec_g, 3)
    ec_g.append(WASM_VAL_I32); ec_g.append(0); ec_g.append(0x41); _sleb32(ec_g, 16); ec_g.append(0x23); ec_g.append(0); ec_g.append(0x6A); ec_g.append(0x0B)
    ec_g.append(WASM_VAL_I32); ec_g.append(0); ec_g.append(0x23); ec_g.append(1); ec_g.append(0x41); _sleb32(ec_g, 3); ec_g.append(0x6C); ec_g.append(0x41); _sleb32(ec_g, 4); ec_g.append(0x6B); ec_g.append(0x0B)
    ec_g.append(WASM_VAL_I64); ec_g.append(0); ec_g.append(0x42); _sleb64(ec_g, 1000); ec_g.append(0x42); _sleb64(ec_g, 500); ec_g.append(0x7E); ec_g.append(0x42); _sleb64(ec_g, 123); ec_g.append(0x7C); ec_g.append(0x42); _sleb64(ec_g, 23); ec_g.append(0x7D); ec_g.append(0x0B)
    _push_sec(ec, 6, ec_g)
    var ec_exp = List[UInt8]()
    _uleb(ec_exp, 2)
    _push_str(ec_exp, "check_i32"); ec_exp.append(0); ec_exp.append(1)
    _push_str(ec_exp, "check_i64"); ec_exp.append(0); ec_exp.append(2)
    _push_sec(ec, 7, ec_exp)
    # Active element segment at extended-const offset (global.get 1 - 14 = 2): [f0]
    var ec_el = List[UInt8]()
    _uleb(ec_el, 1); ec_el.append(0)
    ec_el.append(0x23); ec_el.append(1); ec_el.append(0x41); _sleb32(ec_el, 14); ec_el.append(0x6B); ec_el.append(0x0B)
    ec_el.append(1); ec_el.append(0)
    _push_sec(ec, 9, ec_el)
    # Code section
    var ecb0 = List[UInt8]()
    ecb0.append(0); ecb0.append(0x41); _sleb32(ecb0, 777); ecb0.append(0x0B)
    # f1: global.get 2 (44) + i32.load(20) (1000) + call_indirect(2) (777) = 1821
    var ecb1: List[UInt8] = [
        UInt8(0), 0x23, 2, 0x41, 20, 0x28, 2, 0, 0x6A, 0x41, 2, 0x11, 0, 0, 0x6A, 0x0B,
    ]
    var ecb2: List[UInt8] = [UInt8(0), 0x23, 3, 0x0B]
    var ec_c = List[UInt8]()
    _uleb(ec_c, 3)
    _uleb(ec_c, len(ecb0)); ec_c.extend(ecb0^)
    _uleb(ec_c, len(ecb1)); ec_c.extend(ecb1^)
    _uleb(ec_c, len(ecb2)); ec_c.extend(ecb2^)
    _push_sec(ec, 10, ec_c)
    # Active data segment at extended-const offset (global.get 1 + 4 = 20): little-endian Int32(1000) = E8 03 00 00
    var ec_d = List[UInt8]()
    _uleb(ec_d, 1); ec_d.append(0)
    ec_d.append(0x23); ec_d.append(1); ec_d.append(0x41); _sleb32(ec_d, 4); ec_d.append(0x6A); ec_d.append(0x0B)
    ec_d.append(4); ec_d.append(0xE8); ec_d.append(0x03); ec_d.append(0x00); ec_d.append(0x00)
    _push_sec(ec, 11, ec_d)

    var r_ec32 = _run_diff(ec, "check_i32", List[WasmVal]())
    assert_equal(r_ec32[0], TRAP_NONE)
    assert_equal(r_ec32[1][0].as_i32(), Int32(1821))
    var r_ec64 = _run_diff(ec, "check_i64", List[WasmVal]())
    assert_equal(r_ec64[0], TRAP_NONE)
    assert_equal(r_ec64[1][0].as_i64(), Int64(500100))

    # Validator MUST reject `global.get` referencing a mutable global inside a const init expr!
    var bad_gc = _wasm_header()
    _push_sec(bad_gc, 6, [
        UInt8(2),
        WASM_VAL_I32, 1, 0x41, 5, 0x0B,       # global 0: MUTABLE i32 = 5
        WASM_VAL_I32, 0, 0x23, 0, 0x0B,       # global 1: immut i32 = global.get 0 (INVALID!)
    ])
    var vm_bad_gc = ModSandboxVm(ModManifest("bad-gc", "1.0", MOD_CAP_ALL))
    var gc_rejected = False
    try:
        vm_bad_gc.load_wasm(bad_gc, allow_unsigned=True)
    except:
        gc_rejected = True
    assert_true(gc_rejected)
    assert_equal(vm_bad_gc.last_trap, TRAP_INVALID_MODULE)

    # (f) Win64 x86_64 JIT ABI Codegen Verification (Trampoline, Shadow Space, 5th Arg, Multi-Value & Tail Call)
    var wmod = WasmJitModuleInput()
    wmod.has_memory = True
    wmod.n_globals = 1
    var wt0 = WasmJitTypeSig()
    wt0.params.append(WASM_VAL_I32); wt0.results.append(WASM_VAL_I32)
    var wt1 = WasmJitTypeSig()
    wt1.params.append(WASM_VAL_I32); wt1.params.append(WASM_VAL_I32)
    wt1.results.append(WASM_VAL_I32); wt1.results.append(WASM_VAL_I32)
    wmod.types.append(wt0^)
    wmod.types.append(wt1^)
    wmod.import_type_indices.append(0)  # import 0: (i32) -> i32
    # fn 0 (global 1, type 0): call import 0, memory.grow, memory.copy, memory.fill, return_call fn 0
    var wf0 = WasmJitFuncInput(0)
    wf0.code = [
        UInt8(0x20), 0, 0x10, 0,               # call import 0
        0x40, 0, 0x1A,                         # memory.grow; drop
        0x41, 0, 0x41, 16, 0x41, 8, 0xFC, 10, 0, 0,  # memory.copy
        0x41, 0, 0x41, 0x7A, 0x41, 8, 0xFC, 11, 0,   # memory.fill
        0x20, 0, 0x12, 1,                      # return_call global 1 (self tail call!)
        0x0B,
    ]
    # fn 1 (global 2, type 1): multi-value (i32, i32) -> (i32, i32) swap
    var wf1 = WasmJitFuncInput(1)
    wf1.code = [UInt8(0x20), 1, 0x20, 0, 0x0B]
    wmod.functions.append(wf0^)
    wmod.functions.append(wf1^)

    var sysv_bin = jit_compile_x86_64(wmod, win64_abi=False)
    var win64_bin = jit_compile_x86_64_win64(wmod)
    assert_true(sysv_bin.valid)
    assert_true(win64_bin.valid)
    assert_equal(win64_bin.arch, "x86_64")
    assert_equal(win64_bin.compiled_func_count, 2)
    assert_equal(win64_bin.fallback_func_count, 0)
    assert_true(len(win64_bin.code_bytes) > len(sysv_bin.code_bytes))

    # Verify exact Win64 trampoline prologue:
    # push rbp (55), push rbx (53), push rdi (57), push rsi (56),
    # push r12 (41 54), push r13 (41 55), push r14 (41 56), push r15 (41 57),
    # sub rsp, 40 (48 83 EC 28), mov r15, rcx (49 89 CF)
    var win64_prolog: List[UInt8] = [
        0x55, 0x53, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57,
        0x48, 0x83, 0xEC, 0x28,
        0x49, 0x89, 0xCF,
    ]
    for bi in range(len(win64_prolog)):
        assert_equal(win64_bin.code_bytes[bi], win64_prolog[bi])
    # Trampoline calls `rdx` (`FF D2`) on Win64 vs `rsi` (`FF D6`) on SysV
    assert_true(_bytes_contains(win64_bin.code_bytes, [UInt8(0xFF), 0xD2]))
    assert_true(_bytes_contains(sysv_bin.code_bytes, [UInt8(0xFF), 0xD6]))
    # Win64 32-byte shadow space (`sub rsp, 32` = 48 83 EC 20) & 5th arg (`sub rsp, 48` + `mov [rsp+32], r10`)
    assert_true(_bytes_contains(win64_bin.code_bytes, [UInt8(0x48), 0x83, 0xEC, 0x20]))
    assert_true(_bytes_contains(win64_bin.code_bytes, [UInt8(0x48), 0x83, 0xEC, 0x30, 0x4C, 0x89, 0x54, 0x24, 0x20]))
    assert_false(_bytes_contains(sysv_bin.code_bytes, [UInt8(0x4C), 0x89, 0x54, 0x24, 0x20]))
    print(
        "  [PASS] (14) v27 Wasm 2.0/3.0: multi-value, s33 blocks, O(1) br_table, 10k tail-call, table.init/elem.drop, ext-const & Win64 ABI (win64="
        + String(len(win64_bin.code_bytes))
        + "B vs sysv="
        + String(len(sysv_bin.code_bytes))
        + "B)"
    )


# ---------------------------------------------------------------------------
# (15) Round 10 (v33) Zero-P0 Wasm JIT & Sandbox Hardening Regressions
# ---------------------------------------------------------------------------

def test_15_r10_v33_zero_p0_hardening_regressions() raises:
    # (a) Raw `br_table` with n_t = 0xFFFFFFFF (live + dead + stack-depth helper) cleanly rejected without OOM/hang
    var bt_live_code: List[UInt8] = [
        0x41, 0,                              # selector i32.const 0
        0x0E, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F,   # br_table n_t = 0xFFFFFFFF
        0x00,                                 # single trailing byte
        0x0B,
    ]
    var bt_dead_code: List[UInt8] = [
        0x00,                                 # unreachable -> enters is_dead skip path
        0x0E, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F,   # br_table n_t = 0xFFFFFFFF in dead code
        0x00,
        0x0B,
    ]
    assert_true(jit_compute_max_stack_depth(bt_live_code, 0) >= 0)
    assert_true(jit_compute_max_stack_depth(bt_dead_code, 0) >= 0)

    var bt_mod = WasmJitModuleInput()
    bt_mod.types.append(WasmJitTypeSig())
    var bt_f_live = WasmJitFuncInput(0)
    bt_f_live.code = bt_live_code.copy()
    bt_mod.functions.append(bt_f_live^)
    assert_false(jit_compile_arm64(bt_mod).valid)
    assert_false(jit_compile_x86_64(bt_mod).valid)

    var bt_dead_mod = WasmJitModuleInput()
    bt_dead_mod.types.append(WasmJitTypeSig())
    var bt_f_dead = WasmJitFuncInput(0)
    bt_f_dead.code = bt_dead_code.copy()
    bt_dead_mod.functions.append(bt_f_dead^)
    assert_false(jit_compile_arm64(bt_dead_mod).valid)
    assert_false(jit_compile_x86_64(bt_dead_mod).valid)

    # Also verify ModSandboxVm validator cleanly rejects raw Wasm binary with br_table n_t = 0xFFFFFFFF without OOM!
    var raw_bt_ops: List[UInt8] = [0x41, 0, 0x0E, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x00]
    var raw_bt_wasm = _make_single_fn_mod("bad_bt", List[UInt8](), List[UInt8](), 0, raw_bt_ops)
    var vm_bt = ModSandboxVm(ModManifest("bad-bt", "1.0", MOD_CAP_ALL))
    var bt_rejected = False
    try:
        vm_bt.load_wasm(raw_bt_wasm, allow_unsigned=True)
    except:
        bt_rejected = True
    assert_true(bt_rejected)
    assert_equal(vm_bt.last_trap, TRAP_INVALID_MODULE)

    # (b) `return_call` / `return_call_indirect` / `call` / `call_indirect` with c_np > JIT_MAX_PARAMS,
    #     c_nr > JIT_MAX_RESULTS, non-scalar ref types, result type mismatch, or stack underflow cleanly rejected
    var rc_mod = WasmJitModuleInput()
    # type 0: () -> i32 (caller)
    var t_caller = WasmJitTypeSig()
    t_caller.results.append(WASM_VAL_I32)
    # type 1: (i32 * (JIT_MAX_PARAMS + 1)) -> i32 (oversized callee params!)
    var t_big_p = WasmJitTypeSig()
    for _ in range(JIT_MAX_PARAMS + 1):
        t_big_p.params.append(WASM_VAL_I32)
    t_big_p.results.append(WASM_VAL_I32)
    rc_mod.types.append(t_caller^)
    rc_mod.types.append(t_big_p^)
    rc_mod.import_type_indices.append(1)  # import 0 has JIT_MAX_PARAMS + 1 params
    var rc_fn = WasmJitFuncInput(0)
    # Push JIT_MAX_PARAMS + 2 constants (extra junk to also exercise _emit_branch_unwind if not rejected!)
    for _ in range(JIT_MAX_PARAMS + 2):
        rc_fn.code.append(0x41); rc_fn.code.append(1)
    rc_fn.code.append(0x12); rc_fn.code.append(0)  # return_call import 0
    rc_fn.code.append(0x0B)
    rc_mod.functions.append(rc_fn^)
    assert_false(jit_compile_arm64(rc_mod).valid)
    assert_false(jit_compile_x86_64(rc_mod).valid)

    # return_call_indirect with c_np > JIT_MAX_PARAMS also rejected
    var rci_mod = WasmJitModuleInput()
    var t_c2 = WasmJitTypeSig()
    t_c2.results.append(WASM_VAL_I32)
    var t_big_p2 = WasmJitTypeSig()
    for _ in range(JIT_MAX_PARAMS + 1):
        t_big_p2.params.append(WASM_VAL_I32)
    t_big_p2.results.append(WASM_VAL_I32)
    rci_mod.types.append(t_c2^)
    rci_mod.types.append(t_big_p2^)
    var rci_fn = WasmJitFuncInput(0)
    for _ in range(JIT_MAX_PARAMS + 2):
        rci_fn.code.append(0x41); rci_fn.code.append(0)
    rci_fn.code.append(0x13); rci_fn.code.append(1); rci_fn.code.append(0)  # return_call_indirect type=1
    rci_fn.code.append(0x0B)
    rci_mod.functions.append(rci_fn^)
    assert_false(jit_compile_arm64(rci_mod).valid)
    assert_false(jit_compile_x86_64(rci_mod).valid)

    # return_call with same result count (1) but mismatched element type (caller -> i32, callee -> i64) rejected!
    var mm_mod = WasmJitModuleInput()
    var t_i32 = WasmJitTypeSig()
    t_i32.results.append(WASM_VAL_I32)
    var t_i64 = WasmJitTypeSig()
    t_i64.results.append(WASM_VAL_I64)
    mm_mod.types.append(t_i32^)
    mm_mod.types.append(t_i64^)
    mm_mod.import_type_indices.append(1)  # import 0 returns i64
    var mm_fn = WasmJitFuncInput(0)
    mm_fn.code = [UInt8(0x12), 0, 0x0B]
    mm_mod.functions.append(mm_fn^)
    assert_false(jit_compile_arm64(mm_mod).valid)
    assert_false(jit_compile_x86_64(mm_mod).valid)

    # call with c_nr > JIT_MAX_RESULTS rejected on both backends
    var nr_mod = WasmJitModuleInput()
    nr_mod.types.append(WasmJitTypeSig())
    var t_big_r = WasmJitTypeSig()
    for _ in range(JIT_MAX_RESULTS + 1):
        t_big_r.results.append(WASM_VAL_I32)
    nr_mod.types.append(t_big_r^)
    nr_mod.import_type_indices.append(1)
    var nr_fn = WasmJitFuncInput(0)
    nr_fn.code = [UInt8(0x10), 0, 0x0B]
    nr_mod.functions.append(nr_fn^)
    assert_false(jit_compile_arm64(nr_mod).valid)
    assert_false(jit_compile_x86_64(nr_mod).valid)

    # call with non-scalar funcref param rejected on both backends
    var ref_call_mod = WasmJitModuleInput()
    ref_call_mod.types.append(WasmJitTypeSig())
    var t_ref_p = WasmJitTypeSig()
    t_ref_p.params.append(WASM_VAL_FUNCREF)
    ref_call_mod.types.append(t_ref_p^)
    ref_call_mod.import_type_indices.append(1)
    var ref_call_fn = WasmJitFuncInput(0)
    ref_call_fn.code = [UInt8(0x41), 0, 0x10, 0, 0x0B]
    ref_call_mod.functions.append(ref_call_fn^)
    assert_false(jit_compile_arm64(ref_call_mod).valid)
    assert_false(jit_compile_x86_64(ref_call_mod).valid)

    # return_call with depth < c_np (vstack underflow) rejected on both backends
    var uf_mod = WasmJitModuleInput()
    var t_uf0 = WasmJitTypeSig()
    t_uf0.results.append(WASM_VAL_I32)
    var t_uf1 = WasmJitTypeSig()
    t_uf1.params.append(WASM_VAL_I32); t_uf1.params.append(WASM_VAL_I32)
    t_uf1.results.append(WASM_VAL_I32)
    uf_mod.types.append(t_uf0^)
    uf_mod.types.append(t_uf1^)
    uf_mod.import_type_indices.append(1)
    var uf_fn = WasmJitFuncInput(0)
    uf_fn.code = [UInt8(0x41), 1, 0x12, 0, 0x0B]  # only 1 arg pushed, callee expects 2!
    uf_mod.functions.append(uf_fn^)
    assert_false(jit_compile_arm64(uf_mod).valid)
    assert_false(jit_compile_x86_64(uf_mod).valid)

    # return_call to multi-result import (0 params -> 4 results) compiles cleanly & updates max_depth
    var imp_tc_mod = WasmJitModuleInput()
    var t_mr4 = WasmJitTypeSig()
    for _ in range(4):
        t_mr4.results.append(WASM_VAL_I32)
    imp_tc_mod.types.append(t_mr4^)
    imp_tc_mod.import_type_indices.append(0)
    var imp_tc_fn = WasmJitFuncInput(0)
    imp_tc_fn.code = [UInt8(0x12), 0, 0x0B]
    imp_tc_mod.functions.append(imp_tc_fn^)
    assert_true(jit_compile_arm64(imp_tc_mod).valid)
    assert_true(jit_compile_x86_64(imp_tc_mod).valid)

    # (c) `win64_abi` discriminator in `WasmJitCompiledModule` (field, copy preservation, and `ensure_mapped` guard)
    var abi_mod = WasmJitModuleInput()
    var abi_t = WasmJitTypeSig()
    abi_t.results.append(WASM_VAL_I32)
    abi_mod.types.append(abi_t^)
    var abi_f = WasmJitFuncInput(0)
    abi_f.code = [UInt8(0x41), 7, 0x0B]
    abi_mod.functions.append(abi_f^)

    var m_arm = jit_compile_arm64(abi_mod)
    var m_sysv = jit_compile_x86_64(abi_mod, win64_abi=False)
    var m_win64 = jit_compile_x86_64_win64(abi_mod)
    assert_false(m_arm.win64_abi)
    assert_false(m_sysv.win64_abi)
    assert_true(m_win64.win64_abi)

    var m_win64_copy = m_win64.copy()
    var m_sysv_copy = m_sysv.copy()
    assert_true(m_win64_copy.win64_abi)
    assert_false(m_sysv_copy.win64_abi)
    if not is_win64_jit_target():
        assert_false(m_win64_copy.ensure_mapped())
        if current_jit_arch() == "x86_64":
            assert_true(m_sysv_copy.ensure_mapped())
    else:
        assert_false(m_sysv_copy.ensure_mapped())
        if current_jit_arch() == "x86_64":
            assert_true(m_win64_copy.ensure_mapped())

    # (d) `global.get` and `global.set` with `n_globals == 0` cleanly rejected on both ARM64 & x86_64
    var g0_get_mod = WasmJitModuleInput()
    g0_get_mod.n_globals = 0
    var g0_t = WasmJitTypeSig()
    g0_t.results.append(WASM_VAL_I32)
    g0_get_mod.types.append(g0_t^)
    var g0_f = WasmJitFuncInput(0)
    g0_f.code = [UInt8(0x23), 0, 0x0B]  # global.get 0 when n_globals == 0
    g0_get_mod.functions.append(g0_f^)
    assert_false(jit_compile_arm64(g0_get_mod).valid)
    assert_false(jit_compile_x86_64(g0_get_mod).valid)

    var g0_set_mod = WasmJitModuleInput()
    g0_set_mod.n_globals = 0
    g0_set_mod.types.append(WasmJitTypeSig())
    var g0_sf = WasmJitFuncInput(0)
    g0_sf.code = [UInt8(0x41), 1, 0x24, 0, 0x0B]  # global.set 0 when n_globals == 0
    g0_set_mod.functions.append(g0_sf^)
    assert_false(jit_compile_arm64(g0_set_mod).valid)
    assert_false(jit_compile_x86_64(g0_set_mod).valid)

    print("  [PASS] (15) Round 10 (v33) Zero-P0 Wasm JIT & Sandbox Hardening Regressions")


# ---------------------------------------------------------------------------
# (16) v34 Tier-2 Wasm JIT: x86_64 O(1) br_table, RegCache/Peepholes & SIMD v128
# ---------------------------------------------------------------------------

def _emit_fd(mut ops: List[UInt8], sub: Int):
    ops.append(0xFD)
    _uleb(ops, sub)


def _make_simd_fn_mod(
    export_name: String,
    params: List[UInt8],
    results: List[UInt8],
    local_v128s: Int,
    body_ops: List[UInt8],
    has_mem: Bool = False,
) -> List[UInt8]:
    var w = _wasm_header()
    var tsec = List[UInt8]()
    _uleb(tsec, 1)
    tsec.append(0x60)
    _uleb(tsec, len(params))
    for i in range(len(params)):
        tsec.append(params[i])
    _uleb(tsec, len(results))
    for i in range(len(results)):
        tsec.append(results[i])
    _push_sec(w, 1, tsec)
    _push_sec(w, 3, [UInt8(1), 0])
    if has_mem:
        var msec = List[UInt8]()
        _uleb(msec, 1); msec.append(1); _uleb(msec, 1); _uleb(msec, 4)
        _push_sec(w, 5, msec)
    var esec = List[UInt8]()
    _uleb(esec, 1); _push_str(esec, export_name); esec.append(0x00); _uleb(esec, 0)
    _push_sec(w, 7, esec)
    var body = List[UInt8]()
    if local_v128s > 0:
        _uleb(body, 1)
        _uleb(body, local_v128s)
        body.append(WASM_VAL_V128)
    else:
        _uleb(body, 0)
    for i in range(len(body_ops)):
        body.append(body_ops[i])
    body.append(0x0B)
    var csec = List[UInt8]()
    _uleb(csec, 1); _uleb(csec, len(body))
    for i in range(len(body)):
        csec.append(body[i])
    _push_sec(w, 10, csec)
    return w^


def test_16_v34_tier2_jit_x86_br_table_regcache_and_simd_v128() raises:
    # (a) x86_64 O(1) RIP-Relative Jump Table for `br_table` (0x0E) + ARM64 differential parity
    var jt_ops: List[UInt8] = [
        0x02, WASM_VAL_I32,            # outer -> i32
          0x02, WASM_BLOCK_VOID,       # def
            0x02, WASM_BLOCK_VOID,     # c4
              0x02, WASM_BLOCK_VOID,   # c3
                0x02, WASM_BLOCK_VOID, # c2
                  0x02, WASM_BLOCK_VOID, # c1
                    0x02, WASM_BLOCK_VOID, # c0
                      0x20, 0x00,
                      0x0E, 0x05, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,  # br_table [0..4] def=5
                    0x0B,
                    0x41, 11, 0x0C, 0x05,
                  0x0B,
                  0x41, 22, 0x0C, 0x04,
                0x0B,
                0x41, 33, 0x0C, 0x03,
              0x0B,
              0x41, 44, 0x0C, 0x02,
            0x0B,
            0x41, 55, 0x0C, 0x01,
          0x0B,
          0x41, 0xE3, 0x00,  # 99
        0x0B,
    ]
    var jt_w = _make_single_fn_mod("sw6", [WASM_VAL_I32], [WASM_VAL_I32], 0, jt_ops)
    assert_equal(_run_diff(jt_w, "sw6", [WasmVal.i32(0)])[1][0].as_i32(), Int32(11))
    assert_equal(_run_diff(jt_w, "sw6", [WasmVal.i32(1)])[1][0].as_i32(), Int32(22))
    assert_equal(_run_diff(jt_w, "sw6", [WasmVal.i32(2)])[1][0].as_i32(), Int32(33))
    assert_equal(_run_diff(jt_w, "sw6", [WasmVal.i32(3)])[1][0].as_i32(), Int32(44))
    assert_equal(_run_diff(jt_w, "sw6", [WasmVal.i32(4)])[1][0].as_i32(), Int32(55))
    assert_equal(_run_diff(jt_w, "sw6", [WasmVal.i32(5)])[1][0].as_i32(), Int32(99))
    assert_equal(_run_diff(jt_w, "sw6", [WasmVal.i32(999)])[1][0].as_i32(), Int32(99))
    assert_equal(_run_diff(jt_w, "sw6", [WasmVal.i32(-1)])[1][0].as_i32(), Int32(99))

    # Inspect exact x86_64 O(1) RIP-relative jump-table machine code!
    var jt_mod = WasmJitModuleInput()
    var jt_sig = WasmJitTypeSig()
    jt_sig.params.append(WASM_VAL_I32); jt_sig.results.append(WASM_VAL_I32)
    jt_mod.types.append(jt_sig^)
    var jt_fn = WasmJitFuncInput(0)
    jt_fn.code = jt_ops.copy()
    jt_fn.code.append(0x0B)
    jt_mod.functions.append(jt_fn^)
    var jt_x64 = jit_compile_x86_64(jt_mod)
    assert_true(jt_x64.valid)
    assert_equal(jt_x64.compiled_func_count, 1)
    # lea r10, [rip + disp32] (4C 8D 15), movsxd r11, [r10 + rax*4] (4D 63 1C 82),
    # add r10, r11 (4D 01 DA), jmp r10 (41 FF E2)
    assert_true(_bytes_contains(jt_x64.code_bytes, [UInt8(0x4C), 0x8D, 0x15]))
    assert_true(_bytes_contains(jt_x64.code_bytes, [UInt8(0x4D), 0x63, 0x1C, 0x82]))
    assert_true(_bytes_contains(jt_x64.code_bytes, [UInt8(0x4D), 0x01, 0xDA]))
    assert_true(_bytes_contains(jt_x64.code_bytes, [UInt8(0x41), 0xFF, 0xE2]))

    # (b) Tier-2 Hot-Local Register Caching & Peephole Fusion Differential Stress:
    #     fused br_if loops, nested branches, early return, local.tee chaining, >4 locals, and recursion!
    var loop_ops = List[UInt8]()
    # params: 0=n, 1=step; locals: 2=i, 3=acc, 4=extra1, 5=extra2 (tests both pinned 0..3 & stack 4..5!)
    # extra1 = 3; extra2 = step;
    loop_ops.append(0x41); _sleb32(loop_ops, 3); loop_ops.append(0x21); loop_ops.append(4)
    loop_ops.append(0x20); loop_ops.append(1); loop_ops.append(0x21); loop_ops.append(5)
    # loop:
    loop_ops.append(0x03); loop_ops.append(WASM_BLOCK_VOID)
    #   i = i + step (tee 2); acc = acc + i (set 3) -> exercises Pattern 2b!
    loop_ops.append(0x20); loop_ops.append(2)
    loop_ops.append(0x20); loop_ops.append(5)
    loop_ops.append(0x6A)
    loop_ops.append(0x22); loop_ops.append(2)
    loop_ops.append(0x20); loop_ops.append(3)
    loop_ops.append(0x6A)
    loop_ops.append(0x21); loop_ops.append(3)
    #   extra1 = extra1 + 2 (unpinned local Pattern 2!)
    loop_ops.append(0x20); loop_ops.append(4)
    loop_ops.append(0x41); _sleb32(loop_ops, 2)
    loop_ops.append(0x6A)
    loop_ops.append(0x21); loop_ops.append(4)
    #   if i == 17: return acc + extra1 (early exit inside nested if!)
    loop_ops.append(0x20); loop_ops.append(2)
    loop_ops.append(0x41); _sleb32(loop_ops, 17)
    loop_ops.append(0x46)  # i32.eq
    loop_ops.append(0x04); loop_ops.append(WASM_BLOCK_VOID)
    loop_ops.append(0x20); loop_ops.append(3)
    loop_ops.append(0x20); loop_ops.append(4)
    loop_ops.append(0x6A)
    loop_ops.append(0x0F)  # return
    loop_ops.append(0x0B)
    #   br_if 0 if i < n (fused cmp + br_if!)
    loop_ops.append(0x20); loop_ops.append(2)
    loop_ops.append(0x20); loop_ops.append(0)
    loop_ops.append(0x48)  # i32.lt_s
    loop_ops.append(0x0D); loop_ops.append(0)
    loop_ops.append(0x0B)
    # return acc * extra1 - extra2
    loop_ops.append(0x20); loop_ops.append(3)
    loop_ops.append(0x20); loop_ops.append(4)
    loop_ops.append(0x6C)  # mul
    loop_ops.append(0x20); loop_ops.append(5)
    loop_ops.append(0x6B)  # sub
    var loop_w = _make_single_fn_mod("t2loop", [WASM_VAL_I32, WASM_VAL_I32], [WASM_VAL_I32], 4, loop_ops)
    assert_equal(_run_diff(loop_w, "t2loop", [WasmVal.i32(10), WasmVal.i32(1)])[0], TRAP_NONE)
    assert_equal(_run_diff(loop_w, "t2loop", [WasmVal.i32(25), WasmVal.i32(1)])[0], TRAP_NONE)  # hits early exit i==17!
    assert_equal(_run_diff(loop_w, "t2loop", [WasmVal.i32(100), WasmVal.i32(3)])[0], TRAP_NONE)

    # Non-leaf recursive function with 6 locals (verifies BB cache invalidation across calls!)
    var rec_ops = List[UInt8]()
    # param 0=n, local 1=a, local 2=b, local 3=c
    rec_ops.append(0x20); rec_ops.append(0); rec_ops.append(0x41); _sleb32(rec_ops, 1); rec_ops.append(0x4C)  # n <= 1
    rec_ops.append(0x04); rec_ops.append(WASM_VAL_I32)
    rec_ops.append(0x41); _sleb32(rec_ops, 1)
    rec_ops.append(0x05)
    rec_ops.append(0x20); rec_ops.append(0); rec_ops.append(0x41); _sleb32(rec_ops, 1); rec_ops.append(0x6B)
    rec_ops.append(0x22); rec_ops.append(1)  # a = n - 1
    rec_ops.append(0x10); rec_ops.append(0)  # call self(a) -> must invalidate BB cache for a!
    rec_ops.append(0x21); rec_ops.append(2)  # b = self(n-1)
    rec_ops.append(0x20); rec_ops.append(1); rec_ops.append(0x20); rec_ops.append(2); rec_ops.append(0x6A)  # a + b
    rec_ops.append(0x21); rec_ops.append(3)  # c = a + b
    rec_ops.append(0x20); rec_ops.append(3); rec_ops.append(0x20); rec_ops.append(0); rec_ops.append(0x6A)  # c + n
    rec_ops.append(0x0B)
    var rec_w = _make_single_fn_mod("t2rec", [WASM_VAL_I32], [WASM_VAL_I32], 3, rec_ops)
    var r_rec = _run_diff(rec_w, "t2rec", [WasmVal.i32(12)])
    assert_equal(r_rec[0], TRAP_NONE)

    # (c) Wasm 2.0 `0xFD` SIMD `v128`: Validator + Interpreter + Native ARM64 NEON + x86_64 SSE2/4.1!
    # 1. i32x4 pipeline: v128.const, i32x4.splat, replace_lane, add, sub, mul, extract_lane, v128.load/store, drop, select
    var i4_ops = List[UInt8]()
    # Store v128.const [10, -20, 30, 0x12345678] at mem[4] (unaligned!) and load it back!
    i4_ops.append(0x41); _sleb32(i4_ops, 4)
    _emit_fd(i4_ops, 12)  # v128.const
    var c_vals: List[UInt32] = [UInt32(10), UInt32(Int32(-20)), UInt32(30), UInt32(0x12345678)]
    for vi in range(4):
        var u = c_vals[vi]
        i4_ops.append(UInt8(u & 0xFF)); i4_ops.append(UInt8((u >> 8) & 0xFF))
        i4_ops.append(UInt8((u >> 16) & 0xFF)); i4_ops.append(UInt8((u >> 24) & 0xFF))
    _emit_fd(i4_ops, 11); i4_ops.append(2); i4_ops.append(0)  # v128.store align=2 off=0
    i4_ops.append(0x41); _sleb32(i4_ops, 0)
    _emit_fd(i4_ops, 0); i4_ops.append(2); i4_ops.append(4)   # v128.load align=2 off=4 -> local 1
    i4_ops.append(0x22); i4_ops.append(1)  # local.tee 1
    i4_ops.append(0x1A)  # drop v128!
    # Build v = i32x4.splat(param 0), replace_lane 2 with 7, then ((v + local 1) * v) - local 1
    i4_ops.append(0x20); i4_ops.append(0)
    _emit_fd(i4_ops, 17)  # i32x4.splat
    i4_ops.append(0x41); _sleb32(i4_ops, 7)
    _emit_fd(i4_ops, 28); i4_ops.append(2)  # i32x4.replace_lane 2
    i4_ops.append(0x21); i4_ops.append(2)   # local.set 2
    i4_ops.append(0x20); i4_ops.append(2)
    i4_ops.append(0x20); i4_ops.append(1)
    _emit_fd(i4_ops, 174)  # i32x4.add
    i4_ops.append(0x20); i4_ops.append(2)
    _emit_fd(i4_ops, 181)  # i32x4.mul
    i4_ops.append(0x20); i4_ops.append(1)
    _emit_fd(i4_ops, 177)  # i32x4.sub
    # Also test v128 select (pick result when param 0 != 0 else local 1)
    i4_ops.append(0x20); i4_ops.append(1)
    i4_ops.append(0x20); i4_ops.append(0)
    i4_ops.append(0x1C); i4_ops.append(1); i4_ops.append(WASM_VAL_V128)  # select v128
    i4_ops.append(0x22); i4_ops.append(1)
    # Extract all 4 lanes and combine: lane0 ^ (lane1 + lane2 + lane3)
    _emit_fd(i4_ops, 27); i4_ops.append(0)
    i4_ops.append(0x20); i4_ops.append(1); _emit_fd(i4_ops, 27); i4_ops.append(1)
    i4_ops.append(0x20); i4_ops.append(1); _emit_fd(i4_ops, 27); i4_ops.append(2)
    i4_ops.append(0x6A)
    i4_ops.append(0x20); i4_ops.append(1); _emit_fd(i4_ops, 27); i4_ops.append(3)
    i4_ops.append(0x6A)
    i4_ops.append(0x73)  # i32.xor
    var i4_w = _make_simd_fn_mod("simd_i32x4", [WASM_VAL_I32], [WASM_VAL_I32], 2, i4_ops, has_mem=True)
    var r_i4 = _run_diff(i4_w, "simd_i32x4", [WasmVal.i32(5)])
    assert_equal(r_i4[0], TRAP_NONE)
    var r_i4_0 = _run_diff(i4_w, "simd_i32x4", [WasmVal.i32(0)])
    assert_equal(r_i4_0[0], TRAP_NONE)

    # 2. f32x4 pipeline: splat, replace_lane, add, sub, mul, div, min, max, abs, neg, sqrt, extract_lane + v128 return!
    var f4_ops = List[UInt8]()
    # param 0: v128 (a), param 1: v128 (b) -> returns v128
    # Compute: max(min(abs(neg(a)) + b, a * b - f32x4.splat(1.5)), sqrt(abs(a)) / f32x4.replace_lane(splat(2.0), 3, 4.0))
    f4_ops.append(0x20); f4_ops.append(0)
    _emit_fd(f4_ops, 225)  # f32x4.neg
    _emit_fd(f4_ops, 224)  # f32x4.abs
    f4_ops.append(0x20); f4_ops.append(1)
    _emit_fd(f4_ops, 228)  # f32x4.add
    f4_ops.append(0x20); f4_ops.append(0)
    f4_ops.append(0x20); f4_ops.append(1)
    _emit_fd(f4_ops, 230)  # f32x4.mul
    f4_ops.append(0x43); _f32_le(f4_ops, Float32(1.5))
    _emit_fd(f4_ops, 19)   # f32x4.splat
    _emit_fd(f4_ops, 229)  # f32x4.sub
    _emit_fd(f4_ops, 232)  # f32x4.min
    f4_ops.append(0x20); f4_ops.append(0)
    _emit_fd(f4_ops, 224)  # f32x4.abs
    _emit_fd(f4_ops, 227)  # f32x4.sqrt
    f4_ops.append(0x43); _f32_le(f4_ops, Float32(2.0))
    _emit_fd(f4_ops, 19)   # f32x4.splat
    f4_ops.append(0x43); _f32_le(f4_ops, Float32(4.0))
    _emit_fd(f4_ops, 32); f4_ops.append(3)  # f32x4.replace_lane 3
    _emit_fd(f4_ops, 231)  # f32x4.div
    _emit_fd(f4_ops, 233)  # f32x4.max
    # Also exercise f32x4.extract_lane 1 -> replace_lane 0 (round-trip)
    f4_ops.append(0x22); f4_ops.append(2)   # local.tee 2
    f4_ops.append(0x20); f4_ops.append(2)
    _emit_fd(f4_ops, 31); f4_ops.append(1)  # f32x4.extract_lane 1
    _emit_fd(f4_ops, 32); f4_ops.append(0)  # f32x4.replace_lane 0
    var f4_w = _make_simd_fn_mod("simd_f32x4", [WASM_VAL_V128, WASM_VAL_V128], [WASM_VAL_V128], 1, f4_ops)
    var va = WasmVal.v128_f32x4(Float32(-4.0), Float32(9.0), Float32(-0.0), Float32(16.0))
    var vb = WasmVal.v128_f32x4(Float32(2.0), Float32(-3.0), Float32(0.0), Float32(0.5))
    var r_f4 = _run_diff(f4_w, "simd_f32x4", [va, vb])
    assert_equal(r_f4[0], TRAP_NONE)
    assert_equal(r_f4[1][0].kind, WASM_VAL_V128)
    # Verify lane 3 value: abs(-16)=16; min(16+0.5=16.5, 16*0.5-1.5=6.5)=6.5; sqrt(16)/4=1.0; max(6.5, 1.0)=6.5!
    assert_equal(r_f4[1][0].lane_f32(3), Float32(6.5))

    # 3. Bitwise v128: and, or, xor, not, bitselect
    var bw_ops = List[UInt8]()
    # (a & b) ^ (~(a | b)) then bitselect(prev, a, b)
    bw_ops.append(0x20); bw_ops.append(0)
    bw_ops.append(0x20); bw_ops.append(1)
    _emit_fd(bw_ops, 78)  # v128.and
    bw_ops.append(0x20); bw_ops.append(0)
    bw_ops.append(0x20); bw_ops.append(1)
    _emit_fd(bw_ops, 80)  # v128.or
    _emit_fd(bw_ops, 77)  # v128.not
    _emit_fd(bw_ops, 81)  # v128.xor
    bw_ops.append(0x20); bw_ops.append(0)
    bw_ops.append(0x20); bw_ops.append(1)
    _emit_fd(bw_ops, 82)  # v128.bitselect
    var bw_w = _make_simd_fn_mod("simd_bw", [WASM_VAL_V128, WASM_VAL_V128], [WASM_VAL_V128], 0, bw_ops)
    var bva = WasmVal.v128(UInt64(0x0123456789ABCDEF), UInt64(0xFEDCBA9876543210))
    var bvb = WasmVal.v128(UInt64(0x0F0F0F0F55555555), UInt64(0xAAAAAAAAF0F0F0F0))
    var r_bw = _run_diff(bw_w, "simd_bw", [bva, bvb])
    assert_equal(r_bw[0], TRAP_NONE)
    assert_equal(r_bw[1][0].kind, WASM_VAL_V128)

    # 4. v128.load OOB bounds check trap parity (65536 - 12 + 16 > 65536 -> TRAP_MEMORY_OOB!)
    var oob_ops = List[UInt8]()
    oob_ops.append(0x20); oob_ops.append(0)
    _emit_fd(oob_ops, 0); oob_ops.append(0); oob_ops.append(0)
    var oob_w = _make_simd_fn_mod("simd_oob", [WASM_VAL_I32], [WASM_VAL_V128], 0, oob_ops, has_mem=True)
    assert_equal(_run_diff(oob_w, "simd_oob", [WasmVal.i32(65524)])[0], TRAP_MEMORY_OOB)

    # 5. Validator rejects out-of-range SIMD lane index (lane=4)
    var bad_lane_ops = List[UInt8]()
    bad_lane_ops.append(0x20); bad_lane_ops.append(0)
    _emit_fd(bad_lane_ops, 27); bad_lane_ops.append(4)  # invalid lane 4!
    var bad_lane_w = _make_simd_fn_mod("bad_lane", [WASM_VAL_V128], [WASM_VAL_I32], 0, bad_lane_ops)
    var vm_bad_simd = ModSandboxVm(ModManifest("bad-simd", "1.0", MOD_CAP_ALL))
    var bad_simd_rej = False
    try:
        vm_bad_simd.load_wasm(bad_lane_w, allow_unsigned=True)
    except:
        bad_simd_rej = True
    assert_true(bad_simd_rej)
    assert_equal(vm_bad_simd.last_trap, TRAP_INVALID_MODULE)

    # 6. Cross-ISA x86_64 SSE2/SSE4.1 SIMD JIT machine code verification
    var xmod = WasmJitModuleInput()
    xmod.has_memory = True
    var xs0 = WasmJitTypeSig()
    xs0.params.append(WASM_VAL_I32); xs0.results.append(WASM_VAL_I32)
    var xs1 = WasmJitTypeSig()
    xs1.params.append(WASM_VAL_V128); xs1.params.append(WASM_VAL_V128); xs1.results.append(WASM_VAL_V128)
    xmod.types.append(xs0^)
    xmod.types.append(xs1^)
    var xf0 = WasmJitFuncInput(0)
    xf0.local_types.append(WASM_VAL_V128); xf0.local_types.append(WASM_VAL_V128)
    xf0.code = i4_ops.copy(); xf0.code.append(0x0B)
    var xf1 = WasmJitFuncInput(1)
    xf1.local_types.append(WASM_VAL_V128)
    xf1.code = f4_ops.copy(); xf1.code.append(0x0B)
    var xf2 = WasmJitFuncInput(1)
    xf2.code = bw_ops.copy(); xf2.code.append(0x0B)
    xmod.functions.append(xf0^)
    xmod.functions.append(xf1^)
    xmod.functions.append(xf2^)

    var x64_simd = jit_compile_x86_64(xmod)
    assert_true(x64_simd.valid)
    assert_equal(x64_simd.compiled_func_count, 3)
    assert_equal(x64_simd.fallback_func_count, 0)
    assert_true(len(x64_simd.code_bytes) > 256)
    # Verify real x86_64 SSE2/4.1 SIMD encodings are emitted!
    assert_true(_bytes_contains(x64_simd.code_bytes, [UInt8(0xF3), 0x0F, 0x6F]))        # movdqu load
    assert_true(_bytes_contains(x64_simd.code_bytes, [UInt8(0x66), 0x0F, 0x70]))        # pshufd
    assert_true(_bytes_contains(x64_simd.code_bytes, [UInt8(0x66), 0x0F, 0x3A, 0x22]))  # pinsrd
    assert_true(_bytes_contains(x64_simd.code_bytes, [UInt8(0x66), 0x0F, 0xFE]))        # paddd
    assert_true(_bytes_contains(x64_simd.code_bytes, [UInt8(0x66), 0x0F, 0x38, 0x40]))  # pmulld
    assert_true(_bytes_contains(x64_simd.code_bytes, [UInt8(0x0F), 0x58]))              # addps
    assert_true(_bytes_contains(x64_simd.code_bytes, [UInt8(0x0F), 0x51]))              # sqrtps
    assert_true(_bytes_contains(x64_simd.code_bytes, [UInt8(0x66), 0x0F, 0xDF]))        # pandn (bitselect)

    print(
        "  [PASS] (16) v34 Tier-2 JIT: x86_64 O(1) br_table, regcache/peepholes & Wasm 2.0 0xFD SIMD v128 (x86_64_simd="
        + String(len(x64_simd.code_bytes))
        + "B, jt_x64="
        + String(len(jt_x64.code_bytes))
        + "B)"
    )


def test_register_spills_and_calls() raises:
    # More live operands than the GP and FP register pools, with alternating
    # types. Accumulate in reverse using a non-commutative recurrence.
    var ops = List[UInt8]()
    for i in range(20):
        if i % 2 == 0:
            ops.append(0x41)
            _sleb32(ops, Int32(i + 1))
        else:
            ops.append(0x44)
            _f64_le(ops, Float64(i + 1))
    for i in range(19, -1, -1):
        if i % 2 == 1:
            ops.append(0xAA)  # i32.trunc_f64_s
        ops.extend([UInt8(0x20), 0, 0x6B, 0x21, 0])
    ops.extend([UInt8(0x20), 0])
    var spill = _make_single_fn_mod("spill", [], [WASM_VAL_I32], 1, ops)
    assert_equal(_run_diff(spill, "spill", [])[1][0].as_i32(), Int32(-10))

    # Exercise all FP temporary slots with both frame and register parameters.
    var params = List[UInt8]()
    var values = List[WasmVal]()
    var fp = List[UInt8]()
    for i in range(18):
        params.append(WASM_VAL_F32)
        values.append(WasmVal.f32(Float32(i + 1)))
        fp.extend([UInt8(0x20), UInt8(i)])
    for _ in range(17):
        fp.append(0x93)  # f32.sub
    var deep = _make_single_fn_mod("deep", params, [WASM_VAL_F32], 0, fp)
    assert_equal(_run_diff(deep, "deep", values)[1][0].as_f32(), Float32(-9))

    # local.get is a snapshot even if a subsequent tee overwrites its source.
    # Exercise both pinned and frame-backed locals, including multi-byte indices.
    var many = List[UInt8]()
    for i in range(16):
        many.append(0x41)
        _sleb32(many, Int32(i + 1))
        many.append(0x21)
        _uleb(many, i * 10)
    for i in range(16):
        many.append(0x20)
        _uleb(many, i * 10)
        many.extend([UInt8(0x41), 1, 0x22])
        _uleb(many, i * 10)
        many.append(0x6B)
        if i > 0:
            many.append(0x6A)
    var wide = _make_single_fn_mod("wide", [], [WASM_VAL_I32], 151, many)
    assert_equal(_run_diff(wide, "wide", [])[1][0].as_i32(), Int32(120))

    # Values in both the frame and the operand stack must survive an OS callback.
    var grow = _make_single_fn_mod("keep", [WASM_VAL_F64], [WASM_VAL_F64], 0, [
        UInt8(0x20), 0, 0x41, 1, 0x40, 0, 0x1A, 0x20, 0, 0xA0,
    ], has_mem=True)
    assert_equal(_run_diff(grow, "keep", [WasmVal.f64(2.25)])[1][0].as_f64(), Float64(4.5))
    print("  [PASS] Mixed operand spills, local snapshots and callback state")


def test_loop_literals_and_branches() raises:
    # Reuse two different constants and update an FP parameter in a loop.
    var ops: List[UInt8] = [0x03, WASM_BLOCK_VOID, 0x20, 1, 0x44]
    _f64_le(ops, 1.25)
    ops.extend([UInt8(0xA2), 0x44])
    _f64_le(ops, -0.125)
    ops.extend([UInt8(0xA0), 0x21, 1, 0x20, 0, 0x41, 1, 0x6B, 0x22, 0, 0x0D, 0, 0x0B, 0x20, 1])
    var loop = _make_single_fn_mod("f", [WASM_VAL_I32, WASM_VAL_F64], [WASM_VAL_F64], 0, ops)
    _ = _run_diff(loop, "f", [WasmVal.i32(23), WasmVal.f64(0.75)])

    # Force a spill of a live prefix between FCMP and the conditional branch.
    # Test all unordered outcomes with and without boolean inversion.
    var nan = WasmVal(WASM_VAL_F64, UInt64(0x7FF8000000000000))
    for op in range(0x61, 0x67):
        for invert in range(2):
            var cond: List[UInt8] = [0x41, 9, 0x20, 0, 0x20, 1, UInt8(op)]
            if invert != 0:
                cond.append(0x45)
            cond.extend([UInt8(0x04), WASM_VAL_I32, 0x41, 3, 0x05, 0x41, 7, 0x0B, 0x6A])
            var w = _make_single_fn_mod("c", [WASM_VAL_F64, WASM_VAL_F64], [WASM_VAL_I32], 0, cond)
            _ = _run_diff(w, "c", [nan, WasmVal.f64(1.0)])
            _ = _run_diff(w, "c", [WasmVal.f64(-1.0), WasmVal.f64(1.0)])
    print("  [PASS] Loop constants and forwarded comparison flags")


def _has_neon_mul(code: List[UInt8]) -> Bool:
    for i in range(0, len(code), 4):
        # FMUL Vd.2D, Vn.2D, Vm.2D, ignoring the register fields.
        if (
            code[i + 3] == 0x6E and (code[i + 2] & 0xE0) == 0x60
            and (code[i + 1] & 0xFC) == 0xDC
        ):
            return True
    return False


def test_neon_dot_and_checked_loads() raises:
    var types: List[UInt8] = [WASM_VAL_F64, WASM_VAL_F64, WASM_VAL_F64, WASM_VAL_F64]
    var ops: List[UInt8] = [0x20, 0, 0x20, 2, 0xA2, 0x20, 1, 0x20, 3, 0xA2, 0xA0]
    var w = _make_single_fn_mod("dot", types, [WASM_VAL_F64], 0, ops)
    # Register-resident pairs should stay scalar on ARM64.
    var mod = WasmJitModuleInput()
    var sig = WasmJitTypeSig()
    sig.params = types.copy()
    sig.results.append(WASM_VAL_F64)
    mod.types.append(sig^)
    var func = WasmJitFuncInput(0)
    func.code = ops.copy()
    func.code.append(0x0B)
    mod.functions.append(func^)
    var arm = jit_compile_arm64(mod)
    assert_true(arm.valid)
    assert_false(_has_neon_mul(arm.code_bytes))
    # A callback forces frame slots. Two adjacent pairs now merit NEON.
    var packed_ops: List[UInt8] = [0x41, 0, 0x40, 0, 0x1A]
    packed_ops.extend(ops.copy())
    var packed = _make_single_fn_mod("dot", types, [WASM_VAL_F64], 0, packed_ops, has_mem=True)
    mod.has_memory = True
    mod.functions[0].code = packed_ops.copy()
    mod.functions[0].code.append(0x0B)
    var vec = jit_compile_arm64(mod)
    assert_true(vec.valid)
    assert_true(_has_neon_mul(vec.code_bytes))
    var packed_dot = _run_diff(packed, "dot", [
        WasmVal.f64(2.5), WasmVal.f64(-4.0), WasmVal.f64(3.0), WasmVal.f64(2.0),
    ])
    assert_equal(packed_dot[1][0].as_f64(), Float64(-0.5))
    var dot = _run_diff(w, "dot", [
        WasmVal.f64(2.5), WasmVal.f64(-4.0), WasmVal.f64(3.0), WasmVal.f64(2.0),
    ])
    assert_equal(dot[1][0].as_f64(), Float64(-0.5))
    _ = _run_diff(w, "dot", [
        WasmVal.f64(-0.0), WasmVal.f64(-0.0), WasmVal.f64(3.0), WasmVal.f64(2.0),
    ])
    # Both multiplies must round before addition. Contraction gives a nonzero result.
    _ = _run_diff(w, "dot", [
        WasmVal.f64(1.0 + 7.450580596923828125e-9), WasmVal.f64(-1.0), WasmVal.f64(1.0 - 7.450580596923828125e-9), WasmVal.f64(1.0),
    ])

    # Check both an unaligned scalar load and one ending at the memory boundary.
    var load = _make_single_fn_mod("load", [WASM_VAL_I32, WASM_VAL_F64], [WASM_VAL_F64], 0, [
        UInt8(0x20), 0, 0x20, 1, 0x39, 0, 3,
        0x20, 0, 0x2B, 0, 3,
    ], has_mem=True)
    for addr in [Int32(0), Int32(65525)]:
        var r = _run_diff(load, "load", [WasmVal.i32(addr), WasmVal.f64(-0.25)])
        assert_equal(r[1][0].as_f64(), Float64(-0.25))
    var read = _make_single_fn_mod("read", [WASM_VAL_I32], [WASM_VAL_F64], 0, [
        UInt8(0x20), 0, 0x2B, 0, 3,
    ], has_mem=True)
    assert_equal(_run_diff(read, "read", [WasmVal.i32(65526)])[0], TRAP_MEMORY_OOB)
    print("  [PASS] Independent FP products and checked full-width loads")


def test_forwarded_locals_and_read_groups() raises:
    # Two live reads of the old parameter survive a tee to the same slot.
    var aliases = _make_single_fn_mod("aliases", [WASM_VAL_F64, WASM_VAL_F64], [WASM_VAL_F64], 0, [
        UInt8(0x20), 0, 0x20, 0, 0x20, 1, 0x22, 0, 0xA1, 0xA0,
    ])
    var r = _run_diff(aliases, "aliases", [WasmVal.f64(7.0), WasmVal.f64(2.0)])
    assert_equal(r[1][0].as_f64(), Float64(12.0))

    # The highest endpoint comes first. The base can be unaligned at runtime.
    var reads = _make_single_fn_mod("reads", [WASM_VAL_I32], [WASM_VAL_F64], 0, [
        UInt8(0x20), 0, 0x2B, 3, 8, 0x20, 0, 0x2B, 3, 0, 0xA0,
    ], has_mem=True)
    for at in [Int32(3), Int32(65520)]:
        assert_equal(_run_diff(reads, "reads", [WasmVal.i32(at)])[0], TRAP_NONE)
    for at in [Int32(65521), Int32(-8)]:
        assert_equal(_run_diff(reads, "reads", [WasmVal.i32(at)])[0], TRAP_MEMORY_OOB)

    # A write to the base ends the group. A store before a later trap must survive.
    var changed = _make_single_fn_mod("changed", [WASM_VAL_I32], [WASM_VAL_F64], 0, [
        UInt8(0x20), 0, 0x2B, 3, 0, 0x41, 0x7F, 0x21, 0,
        0x20, 0, 0x2B, 3, 8, 0xA0,
    ], has_mem=True)
    assert_equal(_run_diff(changed, "changed", [WasmVal.i32(0)])[0], TRAP_MEMORY_OOB)
    var store = _make_single_fn_mod("store", [WASM_VAL_I32], [WASM_VAL_F64], 0, [
        UInt8(0x20), 0, 0x2B, 3, 0, 0x41, 0, 0x41, 7, 0x36, 2, 0,
        0x20, 0, 0x2B, 3, 8, 0xA0,
    ], has_mem=True)
    assert_equal(_run_diff(store, "store", [WasmVal.i32(65528)])[0], TRAP_MEMORY_OOB)
    print("  [PASS] FP alias snapshots, read ranges, address changes and ordered traps")


def test_loop_address_proofs() raises:
    # Start at 2, stride 4, exit at 14. Derive the higher address first.
    var body: List[UInt8] = [
        0x41, 2, 0x21, 0, 0x02, WASM_BLOCK_VOID, 0x03, WASM_BLOCK_VOID,
        0x20, 0, 0x41, 4, 0x6A, 0x22, 1, 0x41, 14, 0x46, 0x0D, 1,
        0x20, 0, 0x41, 24, 0x6A, 0x21, 2,
        0x20, 0, 0x41, 8, 0x6A, 0x21, 3, 0x20, 1, 0x21, 0,
        0x20, 2, 0x2B, 3, 0, 0x20, 3, 0x2B, 3, 0, 0xA0, 0x1A,
        0x0C, 0, 0x0B, 0x0B, 0x20, 0,
    ]
    var w = _make_single_fn_mod("loop", [], [WASM_VAL_I32], 4, body, has_mem=True)
    assert_equal(_run_diff(w, "loop", [])[1][0].as_i32(), Int32(10))
    var escaped = body.copy()
    escaped[len(escaped) - 1] = 1  # "next" remains visible on loop exit.
    var keep = _make_single_fn_mod("keep", [], [WASM_VAL_I32], 4, escaped, has_mem=True)
    assert_equal(_run_diff(keep, "keep", [])[1][0].as_i32(), Int32(14))
    # Distinct non-zero data catches swapped operands or lost memarg offsets.
    var loads = List[UInt8]()
    for i in range(38):  # same loop header through local.set iv
        loads.append(body[i])
    loads.extend([
        UInt8(0x20), 2, 0x28, 2, 1,  # i32.load offset=1
        0x20, 3, 0x28, 2, 2,        # i32.load offset=2
        0x6B, 0x21, 4,              # save the difference
        0x0C, 0, 0x0B, 0x0B, 0x20, 4,
    ])
    var values = _make_single_fn_mod("values", [], [WASM_VAL_I32], 5, loads, has_mem=True)
    var vm = ModSandboxVm(ModManifest("ranges", "1", MOD_CAP_ALL, max_memory_pages=4))
    vm.enable_jit = True
    vm.load_wasm(values, allow_unsigned=True)
    assert_true(vm.mem_write_i32(6 + 24 + 1, 59))
    assert_true(vm.mem_write_i32(6 + 8 + 2, 17))
    assert_equal(vm.call_export("values"), TRAP_NONE)
    assert_equal(vm.jit_calls, 1)
    assert_equal(vm.last_results[0].as_i32(), Int32(42))

    body.append(0x0B)
    var smaller = fold_loop_addresses(body, 4)
    assert_true(len(smaller) > 0 and len(smaller) < len(body))
    body[16] = 15  # A stride of four cannot reach this limit.
    assert_equal(len(fold_loop_addresses(body, 4)), 0)
    body[16] = 14
    body[23] = 0x7F  # -1 wraps when added to a positive i32.
    assert_equal(len(fold_loop_addresses(body, 4)), 0)
    body[23] = 24
    body[len(body) - 2] = 2  # A derived address escapes as the return value.
    assert_equal(len(fold_loop_addresses(body, 4)), 0)
    print("  [PASS] Counted loop range proof and conservative rejections")


def test_prepared_export() raises:
    var w = _make_single_fn_mod("load", [WASM_VAL_I32], [WASM_VAL_I32], 0, [
        UInt8(0x20), 0, 0x28, 2, 0,
    ], has_mem=True)
    var vm = ModSandboxVm(ModManifest("prepared", "1", MOD_CAP_ALL, max_memory_pages=4))
    vm.enable_jit = True
    vm.load_wasm(w, allow_unsigned=True)
    var args: List[WasmVal] = [WasmVal.i32(0)]
    assert_equal(vm.call_prepared(args), TRAP_BOUNDS)
    assert_equal(vm.call_export("load", args), TRAP_NONE)
    var fuel = vm.last_fuel_used
    vm.prepare_export("load")
    assert_equal(vm.call_prepared(), TRAP_BOUNDS)
    assert_equal(vm.call_prepared(args, call_fuel_cap=0), TRAP_OUT_OF_FUEL)
    assert_equal(vm.call_prepared(args, call_memory_pages_cap=0), TRAP_MEMORY_OOB)
    assert_true(vm.mem_write_i32(0, 19))
    assert_equal(vm.call_prepared(args), TRAP_NONE)
    assert_equal(vm.last_results[0].as_i32(), Int32(19))
    assert_equal(vm.last_fuel_used, fuel)
    var clone = vm.copy()
    assert_equal(clone.call_prepared(args), TRAP_BOUNDS)
    vm.enable_jit = False
    assert_true(vm.mem_write_i32(4, 42))
    assert_equal(vm.call_prepared([WasmVal.i32(4)]), TRAP_NONE)
    assert_equal(vm.last_results[0].as_i32(), Int32(42))
    vm.enable_jit = True
    var rejected = False
    try:
        vm.prepare_export("missing")
    except:
        rejected = True
    assert_true(rejected)
    assert_equal(vm.call_prepared(args), TRAP_BOUNDS)
    vm.prepare_export("load")
    vm.load_wasm(_build_fib_wasm(), allow_unsigned=True)
    assert_equal(vm.call_prepared(args), TRAP_BOUNDS)
    vm.prepare_export("fib")
    assert_equal(vm.call_prepared([WasmVal.i32(7)]), TRAP_NONE)
    assert_equal(vm.last_results[0].as_i32(), Int32(13))
    print("  [PASS] Prepared exports, live memory, fuel, fallback, copies and reloads")


def _arm_body(types: List[UInt8], ops: List[UInt8]) raises -> List[UInt8]:
    var mod = WasmJitModuleInput()
    var sig = WasmJitTypeSig()
    sig.params = types.copy()
    sig.results.append(WASM_VAL_F64)
    mod.types.append(sig^)
    var func = WasmJitFuncInput(0)
    func.code = ops.copy()
    func.code.append(0x0B)
    mod.functions.append(func^)
    var arm = jit_compile_arm64(mod)
    assert_true(arm.valid)
    return arm.code_bytes.copy()


def _count_fp_ops(code: List[UInt8], pattern: UInt32) -> Int:
    var count = 0
    for i in range(0, len(code), 4):
        var word = UInt32(code[i]) | (UInt32(code[i + 1]) << 8)
        word |= (UInt32(code[i + 2]) << 16) | (UInt32(code[i + 3]) << 24)
        if (word & 0xFFE0FC00) == pattern:
            count += 1
    return count


def test_neon_expression_trees() raises:
    # Two independent weighted sums share their right factors. Their inputs
    # are ordinary parameters, with no memory or fixed layout assumptions.
    var types = List[UInt8](length=8, fill=WASM_VAL_F64)
    var args: List[WasmVal] = [
        WasmVal.f64(1.0), WasmVal.f64(2.0), WasmVal.f64(3.0), WasmVal.f64(4.0),
        WasmVal.f64(5.0), WasmVal.f64(-1.0), WasmVal.f64(8.0), WasmVal.f64(9.0),
    ]
    var left: List[UInt8] = [0x20, 0, 0x20, 4, 0xA2, 0x20, 1, 0x20, 5, 0xA2, 0xA0, 0x99]
    var right: List[UInt8] = [0x20, 2, 0x20, 4, 0xA2, 0x20, 3, 0x20, 5, 0xA2, 0xA0, 0x99]
    var pair = left.copy()
    pair.extend(right.copy())
    pair.append(0xA0)
    var arm = _arm_body(types, pair)
    assert_equal(_count_fp_ops(arm, 0x4FC09000), 2)  # FMUL by lane
    assert_equal(_count_fp_ops(arm, 0x4E60D400), 1)  # FADD V.2D
    var w = _make_single_fn_mod("sum", types, [WASM_VAL_F64], 0, pair)
    assert_equal(_run_diff(w, "sum", args)[1][0].as_f64(), Float64(14.0))
    var edge = args.copy()
    edge[0] = WasmVal.f64(1.0 + 7.450580596923828125e-9)
    edge[4] = WasmVal.f64(1.0 - 7.450580596923828125e-9)
    edge[1] = WasmVal.f64(1.0)
    edge[2] = WasmVal.f64(-0.0)
    edge[3] = WasmVal.f64(0.0)
    assert_equal(_run_diff(w, "sum", edge)[1][0].as_f64(), Float64(0.0))

    # Two stores must preserve a live value below the pair and extract lane
    # one in the right order. Reject a read-after-write dependence.
    var stores: List[UInt8] = [0x20, 6, 0x22, 6]
    stores.extend(left.copy())
    stores.extend([UInt8(0x21), 6])
    var second = len(stores)
    stores.extend(right.copy())
    stores.extend([UInt8(0x21), 7, 0x20, 6, 0x20, 7, 0xA1, 0xA0])
    assert_equal(_count_fp_ops(_arm_body(types, stores), 0x4E60D400), 1)
    var two = _make_single_fn_mod("two", types, [WASM_VAL_F64], 0, stores)
    assert_equal(_run_diff(two, "two", args)[1][0].as_f64(), Float64(0.0))
    stores[second + 1] = 6
    assert_equal(_count_fp_ops(_arm_body(types, stores), 0x4E60D400), 0)
    var dep = _make_single_fn_mod("dep", types, [WASM_VAL_F64], 0, stores)
    _ = _run_diff(dep, "dep", args)

    # Two unary and noncommutative chains with a shared divisor. Keep the
    # order of subtraction and test lane-wise division and square roots.
    var chains: List[UInt8] = [
        0x20, 0, 0x20, 4, 0xA3, 0x99, 0x9F, 0x9A, 0x20, 1, 0xA1,
        0x20, 2, 0x20, 4, 0xA3, 0x99, 0x9F, 0x9A, 0x20, 3, 0xA1, 0xA0,
    ]
    assert_equal(_count_fp_ops(_arm_body(types, chains), 0x6E60FC00), 1)
    var roots = _make_single_fn_mod("roots", types, [WASM_VAL_F64], 0, chains)
    _ = _run_diff(roots, "roots", args)

    # A fourth simultaneous vector operand would spill. Leave this tree scalar.
    var deep: List[UInt8] = [
        0x20, 0, 0x20, 1, 0x20, 2, 0x20, 3, 0xA1, 0xA1, 0xA1, 0x99,
        0x20, 4, 0x20, 5, 0x20, 6, 0x20, 7, 0xA1, 0xA1, 0xA1, 0x99, 0xA0,
    ]
    assert_equal(_count_fp_ops(_arm_body(types, deep), 0x4EE0D400), 0)
    var nested = _make_single_fn_mod("deep", types, [WASM_VAL_F64], 0, deep)
    _ = _run_diff(nested, "deep", args)

    # A pair member changes after the expression. Hoisting that pack would
    # read a stale high lane on the second trip through the loop.
    types[7] = WASM_VAL_I32
    args[7] = WasmVal.i32(3)
    var loop: List[UInt8] = [0x03, WASM_BLOCK_VOID]
    loop.extend(pair.copy())
    loop.extend([UInt8(0x21), 6, 0x20, 2, 0x44])
    _f64_le(loop, 1.0)
    loop.extend([UInt8(0xA0), 0x21, 2, 0x20, 7, 0x41, 1, 0x6B, 0x22, 7, 0x0D, 0, 0x0B, 0x20, 6])
    assert_equal(_count_fp_ops(_arm_body(types, loop), 0x4E60D400), 1)
    var repeat = _make_single_fn_mod("repeat", types, [WASM_VAL_F64], 0, loop)
    assert_equal(_run_diff(repeat, "repeat", args)[1][0].as_f64(), Float64(24.0))
    assert_equal(_run_diff(repeat, "repeat", args, fuel=1)[0], TRAP_OUT_OF_FUEL)
    print("  [PASS] NEON expression pairs, ordered rounding, dependencies and loop updates")


def test_direct_destinations_and_offsets() raises:
    # The tee and its consumer share the destination. Both reads must see the
    # new value. The original parameter is still live below the conditional.
    var ints = _make_single_fn_mod("ints", [WASM_VAL_I32], [WASM_VAL_I32], 0, [
        UInt8(0x20), 0, 0x20, 0, 0x41, 1, 0x6A, 0x22, 0, 0x20, 0, 0x6A, 0x21, 0,
        0x20, 0, 0x41, 5, 0x4E, 0x04, WASM_VAL_I32, 0x20, 0, 0x05, 0x41, 0, 0x0B, 0x6A,
    ])
    for x in [Int32(-3), Int32(1), Int32(2), Int32(0x7FFF_FFFF)]:
        var expected = Int32(8) if x == 2 else x
        assert_equal(_run_diff(ints, "ints", [WasmVal.i32(x)])[1][0].as_i32(), expected)
    # local.get 0 survives an add that overwrites the same pinned local.
    var w = _make_single_fn_mod("alias", [WASM_VAL_F64, WASM_VAL_F64], [WASM_VAL_F64], 0, [
        UInt8(0x20), 0, 0x20, 0, 0x20, 1, 0xA0, 0x22, 0, 0xA1,
    ])
    assert_equal(_run_diff(w, "alias", [WasmVal.f64(7.0), WasmVal.f64(2.0)])[1][0].as_f64(), Float64(-2.0))
    # Include both the largest scaled displacement and the scalar fallback.
    for offset in [4096, 32760, 32768]:
        var reads: List[UInt8] = [0x20, 1, 0x20, 0, 0x2B, 3]
        _uleb(reads, offset)
        reads.extend([UInt8(0x22), 1, 0x20, 0, 0x2B, 3, 0, 0xA0, 0xA1])
        var mem = _make_single_fn_mod("reads", [WASM_VAL_I32, WASM_VAL_F64], [WASM_VAL_F64], 0, reads, has_mem=True)
        var last = Int32(65536 - offset - 8)
        var r = _run_diff(mem, "reads", [WasmVal.i32(last), WasmVal.f64(3.0)])
        assert_equal(r[1][0].as_f64(), Float64(3.0))
        for addr in [last + 1, Int32(-8)]:
            assert_equal(_run_diff(mem, "reads", [WasmVal.i32(addr), WasmVal.f64(3.0)])[0], TRAP_MEMORY_OOB)
    print("  [PASS] Direct local destinations and widened large-offset loads")


def test_scheduled_fp_regions() raises:
    # Two dependent sums share x and y through local.tee. Their corresponding
    # coefficients are adjacent, while terms inside a single sum are not.
    var types = List[UInt8](length=5, fill=WASM_VAL_F64)
    types[0] = WASM_VAL_I32
    var ops: List[UInt8] = [
        0x20, 0, 0x2B, 3, 0, 0x22, 1, 0x20, 0, 0x2B, 3, 16, 0xA2,
        0x20, 0, 0x2B, 3, 8, 0x22, 2, 0x20, 0, 0x2B, 3, 32, 0xA2, 0xA0, 0x21, 3,
        0x20, 1, 0x20, 0, 0x2B, 3, 24, 0xA2,
        0x20, 2, 0x20, 0, 0x2B, 3, 40, 0xA2, 0xA0, 0x21, 4,
        0x01, 0x20, 3, 0x20, 4, 0xA1,
    ]
    assert_equal(_count_fp_ops(_arm_body(types, ops), 0x6E60DC00), 2)
    var wasm = _make_single_fn_mod("rows", types, [WASM_VAL_F64], 0, ops, has_mem=True)
    var args = List[WasmVal](length=5, fill=WasmVal.f64(-1.0))
    var bytes = List[UInt8]()
    for i in range(1, 7):
        _f64_le(bytes, Float64(i))
    var vm = ModSandboxVm(ModManifest("rows", "1", MOD_CAP_ALL, max_memory_pages=4))
    vm.enable_jit = True
    vm.load_wasm(wasm, allow_unsigned=True)
    for base in [3, 65536 - 48]:
        args[0] = WasmVal.i32(Int32(base))
        for j in range(len(bytes)):
            vm.memory[base + j] = bytes[j]
        assert_equal(vm.call_export("rows", args), TRAP_NONE)
        assert_equal(vm.last_results[0].as_f64(), Float64(-3))
    assert_equal(vm.jit_calls, 2)
    args[0] = WasmVal.i32(65536 - 47)
    assert_equal(_run_diff(wasm, "rows", args)[0], TRAP_MEMORY_OOB)
    args[0] = WasmVal.i32(-8)
    assert_equal(_run_diff(wasm, "rows", args)[0], TRAP_MEMORY_OOB)
    print("  [PASS] Shared NEON inputs, unaligned loads, exact end and OOB")


def test_rotated_loop_and_zeroes() raises:
    var maybe: List[UInt8] = [
        0x20, 0, 0x04, WASM_BLOCK_VOID, 0x41, 9, 0x21, 1, 0x0B, 0x20, 1,
    ]
    assert_true(required_zeroes(maybe, 2)[1])
    var always: List[UInt8] = [0x41, 9, 0x21, 1, 0x20, 1]
    assert_false(required_zeroes(always, 2)[1])
    var cond = _make_single_fn_mod("cond", [WASM_VAL_I32], [WASM_VAL_I32], 1, maybe)
    assert_equal(_run_diff(cond, "cond", [WasmVal.i32(0)])[1][0].as_i32(), Int32(0))
    assert_equal(_run_diff(cond, "cond", [WasmVal.i32(1)])[1][0].as_i32(), Int32(9))

    # The top and bottom exits both overwrite the counter. An alternate
    # fallthrough below observes the counter, forbidding a biased address.
    var body: List[UInt8] = [
        0x41, 2, 0x21, 1, 0x02, WASM_BLOCK_VOID, 0x03, WASM_BLOCK_VOID,
        0x02, WASM_BLOCK_VOID, 0x20, 1, 0x41, 4, 0x6A, 0x22, 2,
        0x41, 14, 0x47, 0x0D, 0, 0x41, 33, 0x21, 1, 0x0C, 2, 0x0B,
        0x20, 1, 0x41, 24, 0x6A, 0x21, 3, 0x20, 1, 0x41, 8, 0x6A, 0x21, 4,
        0x20, 2, 0x21, 1, 0x20, 3, 0x28, 2, 0, 0x20, 4, 0x28, 2, 0,
        0x6A, 0x1A, 0x20, 0, 0x0D, 0, 0x0B, 0x41, 7, 0x21, 1, 0x0B, 0x20, 1,
    ]
    assert_equal(fold_loop_addresses(body, 5)[1], UInt8(10))
    var loop = _make_single_fn_mod("loop", [WASM_VAL_I32], [WASM_VAL_I32], 4, body, has_mem=True)
    assert_equal(_run_diff(loop, "loop", [WasmVal.i32(0)])[1][0].as_i32(), Int32(7))
    assert_equal(_run_diff(loop, "loop", [WasmVal.i32(1)])[1][0].as_i32(), Int32(33))
    assert_equal(_run_diff(loop, "loop", [WasmVal.i32(1)], fuel=1)[0], TRAP_OUT_OF_FUEL)
    body[len(body) - 7] = 0x20
    body[len(body) - 6] = 1
    assert_equal(fold_loop_addresses(body, 5)[1], UInt8(2))
    var keep = _make_single_fn_mod("keep", [WASM_VAL_I32], [WASM_VAL_I32], 4, body, has_mem=True)
    assert_equal(_run_diff(keep, "keep", [WasmVal.i32(0)])[1][0].as_i32(), Int32(6))
    print("  [PASS] Rotated loop exits, live counter, fuel and conditional initialization")


def test_prepared_scalar() raises:
    var vm = ModSandboxVm(ModManifest("scalar", "1", MOD_CAP_ALL, max_memory_pages=4))
    vm.enable_jit = True
    var grow = _make_single_fn_mod("grow", [], [WASM_VAL_I32], 0, [
        UInt8(0x41), 1, 0x40, 0,
    ], has_mem=True)
    vm.load_wasm(grow, allow_unsigned=True)
    vm.prepare_export("grow")
    assert_equal(vm.call_prepared(), TRAP_NONE)
    assert_equal(vm.last_results[0].as_i32(), Int32(1))
    assert_equal(vm.call_prepared(), TRAP_NONE)
    assert_equal(vm.last_results[0].as_i32(), Int32(2))
    assert_equal(vm.mem_pages, 3)
    assert_equal(vm.call_prepared(call_memory_pages_cap=2), TRAP_MEMORY_OOB)
    assert_equal(vm.call_prepared(call_fuel_cap=0), TRAP_OUT_OF_FUEL)
    assert_equal(len(vm.last_results), 0)
    var read = _make_single_fn_mod("read", [], [WASM_VAL_F64], 0, [
        UInt8(0x41), 0, 0x2B, 3, 0,
    ], has_mem=True)
    vm.load_wasm(read, allow_unsigned=True)
    assert_equal(vm.call_prepared(), TRAP_BOUNDS)
    vm.prepare_export("read")
    assert_equal(vm.call_prepared(), TRAP_NONE)
    var fuel = vm.last_fuel_used
    var bytes = List[UInt8]()
    _f64_le(bytes, -1.125)
    for i in range(len(bytes)):
        vm.memory[i] = bytes[i]
    assert_equal(vm.call_prepared(), TRAP_NONE)
    assert_equal(vm.last_results[0].as_f64(), Float64(-1.125))
    assert_equal(vm.last_fuel_used, fuel)
    vm.manifest.fuel_limit = 0
    assert_equal(vm.call_prepared(), TRAP_OUT_OF_FUEL)
    assert_equal(len(vm.last_results), 0)
    vm.manifest.fuel_limit = 1000000
    vm.manifest.max_memory_pages = 0
    assert_equal(vm.call_prepared(), TRAP_MEMORY_OOB)
    vm.manifest.max_memory_pages = 4
    assert_equal(vm.call_prepared(), TRAP_NONE)
    assert_equal(vm.last_trap_msg.byte_length(), 0)
    var clone = vm.copy()
    assert_equal(clone.call_prepared(), TRAP_BOUNDS)
    vm.enable_jit = False
    assert_equal(vm.call_prepared(), TRAP_NONE)
    assert_equal(vm.last_results[0].as_f64(), Float64(-1.125))
    print("  [PASS] Prepared scalar results, growth, live caps, trap recovery and reloads")


def test_loop_lane_forwarding() raises:
    # Two pointwise products in the preheader. The loop consumes columns
    # of the original pairs, so both ZIP1 and ZIP2 are useful.
    var types = List[UInt8](length=10, fill=WASM_VAL_F64)
    types[0] = WASM_VAL_I32
    types[9] = WASM_VAL_I32
    var body: List[UInt8] = [
        0x20, 0, 0x2B, 0, 0, 0x22, 1, 0x20, 0, 0x2B, 0, 16, 0x22, 3, 0xA2, 0x99, 0x21, 5,
        0x20, 0, 0x2B, 0, 8, 0x22, 2, 0x20, 0, 0x2B, 0, 24, 0x22, 4, 0xA2, 0x99, 0x21, 6,
        0x03, WASM_BLOCK_VOID,
        0x20, 0, 0x2B, 0, 32, 0x20, 1, 0xA2, 0x20, 0, 0x2B, 0, 48, 0x20, 2, 0xA2, 0xA0, 0x21, 7,
        0x20, 0, 0x2B, 0, 40, 0x20, 3, 0xA2, 0x20, 0, 0x2B, 0, 56, 0x20, 4, 0xA2, 0xA0, 0x21, 8,
        0x20, 9, 0x41, 1, 0x6B, 0x22, 9, 0x0D, 0, 0x0B,
    ]
    var args = List[WasmVal](length=10, fill=WasmVal.f64(-100.0))
    args[9] = WasmVal.i32(3)
    var data = List[UInt8]()
    for i in range(1, 9):
        _f64_le(data, Float64(i))
    for mode in range(3):
        var ops = List[UInt8]()
        if mode == 2:
            # A cached stack operand prevents the first region from
            # lowering. The consumer must keep its ordinary pack sequence.
            ops.extend([UInt8(0x41), 7])
        ops.extend(body.copy())
        if mode == 2:
            ops.append(0x1A)
        ops.extend([UInt8(0x20), 7, 0x20, 8, 0xA1, 0x20, 5, 0xA0, 0x20, 6, 0xA1])
        if mode == 1:
            ops.extend([UInt8(0x20), 4, 0xA0])  # high lane still live after loop
        var code = _arm_body(types, ops)
        assert_equal(_count_fp_ops(code, 0x4EC07800), 0 if mode == 2 else 1)
        var w = _make_single_fn_mod("cols", types, [WASM_VAL_F64], 0, ops, has_mem=True)
        var vm = ModSandboxVm(ModManifest("cols", "1", MOD_CAP_ALL, max_memory_pages=4))
        vm.enable_jit = True
        vm.load_wasm(w, allow_unsigned=True)
        for base in [5, 65536 - 64]:
            args[0] = WasmVal.i32(Int32(base))
            for j in range(len(data)):
                vm.memory[base + j] = data[j]
            assert_equal(vm.call_export("cols", args), TRAP_NONE)
            assert_equal(vm.last_results[0].as_f64(), Float64(-32 if mode == 1 else -36))
        assert_equal(vm.jit_calls, 2)
        args[0] = WasmVal.i32(65536 - 63)
        assert_equal(_run_diff(w, "cols", args)[0], TRAP_MEMORY_OOB)
        args[0] = WasmVal.i32(0)
        var empty = _make_single_fn_mod("cols", types, [WASM_VAL_F64], 0, ops, has_mem=True, init_pages=0)
        assert_equal(_run_diff(empty, "cols", args)[0], TRAP_MEMORY_OOB)
    print("  [PASS] Loop lane reuse, surviving scalars, skipped producers and load limits")


def test_checked_post_increment() raises:
    # Compare two pairs of adjacent magnitudes. The second group stops
    # the loop, but its increment must still be visible on the false edge.
    var types: List[UInt8] = [WASM_VAL_I32, WASM_VAL_F64]
    var ops: List[UInt8] = [
        0x03, WASM_BLOCK_VOID,
        0x20, 0, 0x2B, 0, 0, 0x99, 0x20, 0, 0x2B, 0, 8, 0x99, 0xA0,
        0x20, 0, 0x2B, 0, 16, 0x99, 0x20, 0, 0x2B, 0, 24, 0x99, 0xA0, 0x63,
        0x20, 0, 0x41, 32, 0x6A, 0x21, 0, 0x0D, 0, 0x0B, 0x20, 0,
    ]
    var w = _make_single_fn_mod("advance", types, [WASM_VAL_I32], 0, ops, has_mem=True)
    var vm = ModSandboxVm(ModManifest("advance", "1", MOD_CAP_ALL, max_memory_pages=4))
    vm.enable_jit = True
    vm.load_wasm(w, allow_unsigned=True)
    var data = List[UInt8]()
    for n in [1, -2, -3, 4, 5, -6, 7, 1]:
        _f64_le(data, Float64(n))
    for i in range(len(data)):
        vm.memory[65536 - 64 + i] = data[i]
    var args: List[WasmVal] = [WasmVal.i32(65536 - 64), WasmVal.f64(0.0)]
    assert_equal(vm.call_export("advance", args), TRAP_NONE)
    assert_equal(vm.last_results[0].as_i32(), Int32(65536))
    assert_equal(vm.jit_calls, 1)
    for base in [65536 - 31, -32]:
        args[0] = WasmVal.i32(Int32(base))
        assert_equal(_run_diff(w, "advance", args)[0], TRAP_MEMORY_OOB)
    var empty = _make_single_fn_mod("advance", types, [WASM_VAL_I32], 0, ops, has_mem=True, init_pages=0)
    args[0] = WasmVal.i32(0)
    assert_equal(_run_diff(empty, "advance", args)[0], TRAP_MEMORY_OOB)
    print("  [PASS] Checked post-increment, both edges, negative and wrapped addresses")


def test_named_scalar_exports() raises:
    # Two real exports with identical signatures and different results.
    var w = _wasm_header()
    _push_sec(w, 1, [UInt8(1), 0x60, 0, 1, WASM_VAL_I32])
    _push_sec(w, 3, [UInt8(2), 0, 0])
    _push_sec(w, 7, [UInt8(2), 1, 97, 0, 0, 1, 98, 0, 1])
    _push_sec(w, 10, [UInt8(2), 4, 0, 0x41, 7, 0x0B, 4, 0, 0x41, 9, 0x0B])
    var vm = ModSandboxVm(ModManifest("named", "1", MOD_CAP_ALL, max_memory_pages=4))
    vm.enable_jit = True
    vm.load_wasm(w, allow_unsigned=True)
    vm.prepare_export("a")
    assert_equal(vm.call_prepared(), TRAP_NONE)
    assert_equal(vm.call_export("b"), TRAP_NONE)
    assert_equal(vm.last_results[0].as_i32(), Int32(9))
    assert_equal(vm.call_export("missing"), TRAP_BOUNDS)
    assert_equal(len(vm.last_results), 0)
    assert_equal(vm.call_export("a", call_fuel_cap=0), TRAP_OUT_OF_FUEL)
    assert_equal(vm.call_prepared(), TRAP_NONE)
    assert_equal(vm.last_results[0].as_i32(), Int32(7))
    assert_equal(vm.jit_calls, 3)
    var single = _make_single_fn_mod("b", [], [WASM_VAL_I32], 0, [UInt8(0x41), 19])
    vm.load_wasm(single, allow_unsigned=True)
    assert_equal(vm.call_export("b"), TRAP_NONE)
    assert_equal(vm.call_export("a"), TRAP_BOUNDS)
    assert_equal(vm.call_export("b"), TRAP_NONE)
    assert_equal(vm.last_results[0].as_i32(), Int32(19))
    assert_equal(vm.call_prepared(), TRAP_BOUNDS)
    print("  [PASS] Named scalar lookup, separate bindings, missing exports and reload")


def test_constant_load_addresses() raises:
    var kinds: List[UInt8] = [WASM_VAL_I32, WASM_VAL_I64, WASM_VAL_F32, WASM_VAL_F64]
    for i in range(4):
        # A nonzero base plus a displacement that gives an aligned
        # effective address. The same sum in 32-bit arithmetic would
        # turn the second (invalid) program into a valid load at 8.
        var op = UInt8(0x28 + i)
        var body: List[UInt8] = [0x41, 3, op, 0, 5]
        var w = _make_single_fn_mod("load", [], [kinds[i]], 0, body, has_mem=True)
        var vm = ModSandboxVm(ModManifest("const", "1", MOD_CAP_ALL, max_memory_pages=4))
        vm.enable_jit = True
        vm.load_wasm(w, allow_unsigned=True)
        assert_true(vm.mem_write_i32(8, 0x3F800000))
        assert_true(vm.mem_write_i32(12, 0x3FF40000))
        assert_equal(vm.call_export("load"), TRAP_NONE)
        assert_equal(vm.last_results[0].kind, kinds[i])
        var expected = UInt64(0x3F800000) if i % 2 == 0 else UInt64(0x3FF400003F800000)
        assert_equal(vm.last_results[0].bits, expected)
        assert_equal(vm.jit_calls, 1)
        var empty = _make_single_fn_mod("load", [], [kinds[i]], 0, body, has_mem=True, init_pages=0)
        assert_equal(_run_diff(empty, "load", [])[0], TRAP_MEMORY_OOB)
        body[1] = 0x7F
        body[4] = 9
        var bad = _make_single_fn_mod("load", [], [kinds[i]], 0, body, has_mem=True)
        assert_equal(_run_diff(bad, "load", [])[0], TRAP_MEMORY_OOB)
    print("  [PASS] Checked constant addresses for all four scalar kinds")


def _scan_module(
    count: Int, base: Int = 0, live_address: Bool = False, weighted: Bool = False,
    wide: Bool = False, repetitions: Int = 1,
) -> List[UInt8]:
    # A non-artwork guest returns 7 for the first negative sample or 13 at
    # the sentinel. Local 0 is both the byte cursor and the exit code.
    var stride = 32 if wide else 8
    var body = List[UInt8]()
    if repetitions > 1:
        # Unweighted fixture only. Local 3 counts completed scans.
        body.extend([UInt8(0x03), WASM_BLOCK_VOID])
    if weighted:
        # Load two invariant factors from live memory on each invocation.
        for k in range(2):
            body.append(0x41)
            _sleb32(body, Int32(128 + k * 8))
            body.extend([UInt8(0x2B), 0, 0, 0x21, UInt8(3 + k)])
    body.extend([
        UInt8(0x41), 0, 0x21, 0, 0x02, WASM_BLOCK_VOID, 0x03, WASM_BLOCK_VOID,
        0x02, WASM_BLOCK_VOID, 0x20, 0, 0x41, UInt8(stride), 0x6A, 0x22, 1, 0x41,
    ])
    _sleb32(body, Int32((count + 1) * stride))
    body.extend([
        UInt8(0x47), 0x0D, 0, 0x41, 13, 0x21, 0, 0x0C, 2, 0x0B,
        0x20, 0, 0x41,
    ])
    _sleb32(body, Int32(base))
    body.extend([UInt8(0x6A), 0x21, 2, 0x20, 1, 0x21, 0])
    if weighted:
        # (slope*x + next) + weight*abs(x) < 0. Both the invariant
        # weight test and the varying sum test must cover their own misses.
        body.extend([
            UInt8(0x20), 4, 0x20, 2, 0x2B, 0, 0, 0xA2,
            0x20, 2, 0x2B, 0, 8, 0xA0,
        ])
        if wide:
            # Three more independent terms exercise the unrolled prefix
            # and its shared slow continuation on four-field records.
            for offset in [16, 24, 0]:
                body.extend([UInt8(0x20), 2, 0x2B, 0, UInt8(offset), 0xA0])
        body.extend([UInt8(0x20), 3, 0x20, 2, 0x2B, 0, 0, 0x99, 0xA2, 0xA0])
    else:
        body.extend([UInt8(0x20), 2, 0x2B, 0, 0])
    body.append(0x44)
    _f64_le(body, 0.0)
    body.extend([
        UInt8(0x63), 0x45, 0x0D, 0, 0x0B, 0x41, 7, 0x21, 0, 0x0B,
    ])
    if repetitions > 1:
        body.extend([UInt8(0x20), 3, 0x41, 1, 0x6A, 0x22, 3, 0x41])
        _sleb32(body, Int32(repetitions))
        body.extend([UInt8(0x47), 0x0D, 0, 0x0B])
    body.extend([UInt8(0x20), UInt8(2 if live_address else 0)])
    return _make_single_fn_mod(
        "sample_scan", [], [WASM_VAL_I32], 4 if repetitions > 1 else 3, body, has_mem=True,
        locals_f64=2 if weighted else 0,
    )


def _scan_vm(module: List[UInt8], jit: Bool) raises -> ModSandboxVm:
    var vm = ModSandboxVm(ModManifest("scan", "1", MOD_CAP_ALL, max_memory_pages=4))
    vm.enable_jit = jit
    vm.load_wasm(module, allow_unsigned=True)
    vm.prepare_export("sample_scan")
    return vm^


def _scan_write(mut vm: ModSandboxVm, mut oracle: ModSandboxVm, at: Int, x: Float64):
    var bits = f64_bits(x)
    for i in range(8):
        var byte = UInt8(bits >> UInt64(i * 8))
        vm.memory[at + i] = byte
        oracle.memory[at + i] = byte


def _scan_check(
    mut vm: ModSandboxVm, mut oracle: ModSandboxVm, result: Int,
    trap: Int = TRAP_NONE, prepared: Bool = False, fuel: Int = 10000,
) raises:
    # A per-call override deliberately bypasses the warm entry. Change the
    # live manifest instead so even the boundary cases exercise that entry.
    vm.manifest.fuel_limit = fuel
    oracle.manifest.fuel_limit = fuel
    assert_equal(oracle.call_export("sample_scan"), trap)
    var rc = vm.call_prepared() if prepared else vm.call_export("sample_scan")
    assert_equal(rc, trap)
    assert_equal(vm.last_trap, trap)
    assert_equal(vm.last_call_fuel_cap, fuel)
    assert_equal(vm.last_fuel_used, oracle.last_fuel_used)
    assert_equal(vm.jit_fallback_calls, 0)
    assert_equal(len(vm.last_results), len(oracle.last_results))
    if trap == TRAP_NONE:
        assert_equal(len(vm.last_results), 1)
        assert_equal(vm.last_results[0].kind, WASM_VAL_I32)
        assert_equal(vm.last_results[0].bits, oracle.last_results[0].bits)
        assert_equal(vm.last_results[0].as_i32(), Int32(result))
        assert_equal(vm.last_trap_msg.byte_length(), 0)
    else:
        assert_equal(len(vm.last_results), 0)


def test_leaf_scan_dispatch() raises:
    var arm = current_jit_arch() == "aarch64"
    for count in [4, 5]:
        var module = _scan_module(count)
        var vm = _scan_vm(module, True)
        var oracle = _scan_vm(module, False)
        _scan_check(vm, oracle, 13)
        _scan_check(vm, oracle, 13, prepared=True)
        if arm:
            assert_true(vm.jit_module.leaf_offsets[0] >= 0)
            assert_true(vm.jit_module.pair_offsets[0] >= 0)
            assert_equal(vm.jit_pair_calls, 1)
        # The final element alternates between the second lane and scalar tail.
        _scan_write(vm, oracle, (count - 1) * 8, -1.0)
        _scan_check(vm, oracle, 7)
        _scan_write(vm, oracle, (count - 1) * 8, 0.0)
        _scan_write(vm, oracle, 8, -2.0)
        _scan_check(vm, oracle, 7, prepared=True)
        _scan_write(vm, oracle, 8, 0.0)
        _scan_write(vm, oracle, 0, -3.0)
        _scan_check(vm, oracle, 7)
        if arm:
            var pairs = vm.jit_pair_calls
            var leaves = vm.jit_leaf_calls
            assert_equal(pairs, 4)
            var wait = Int(vm.jit_module.pair_cooldown[0])
            assert_true(wait > 0)
            for i in range(wait):
                if i == 1:
                    _scan_write(vm, oracle, 0, 1.0)
                _scan_check(vm, oracle, 7 if i == 0 else 13, prepared=i % 2 == 0)
            assert_equal(vm.jit_pair_calls, pairs)
            assert_equal(vm.jit_leaf_calls, leaves + wait)
            assert_equal(Int(vm.jit_module.pair_cooldown[0]), 0)
            _scan_write(vm, oracle, 0, 1.0)
            _scan_check(vm, oracle, 13, prepared=True)
            assert_equal(vm.jit_pair_calls, pairs + 1)
            assert_equal(Int(vm.jit_module.pair_cooldown[0]), 0)

        # A replacement dictionary keeps the same function index and key
        # length. The prepared binding and the old exact name must both fail.
        vm.module.exports = Dict[String, Int]()
        vm.module.exports["sample_scaN"] = 0
        assert_equal(vm.call_prepared(), TRAP_BOUNDS)
        assert_equal(len(vm.last_results), 0)
        assert_equal(vm.call_export("sample_scan"), TRAP_BOUNDS)
        assert_equal(len(vm.last_results), 0)
        assert_equal(vm.call_export("sample_scaN"), TRAP_NONE)
        assert_equal(vm.call_prepared(), TRAP_BOUNDS)
        vm.prepare_export("sample_scaN")
        assert_equal(vm.call_prepared(), TRAP_NONE)
    # Repeated rejections in a large invocation should use the ordinary
    # metered scheduler during cooldown. They must never replay guest effects.
    if arm:
        var bulk = _scan_module(4, repetitions=256)
        var scheduled = _scan_vm(bulk, True)
        var reference = _scan_vm(bulk, False)
        _scan_write(scheduled, reference, 8, -1.0)
        _scan_check(scheduled, reference, 7, fuel=100000)
        _scan_check(scheduled, reference, 7, prepared=True, fuel=100000)
        assert_equal(scheduled.jit_pair_calls, 1)
        assert_true(Int(scheduled.jit_module.pair_cooldown[0]) > 128)
        _scan_write(scheduled, reference, 8, 1.0)
        for _ in range(31):
            _scan_check(scheduled, reference, 13, fuel=100000)
        assert_equal(scheduled.jit_leaf_calls, 1)
        assert_equal(scheduled.jit_calls, 33)
        _scan_check(scheduled, reference, 13, fuel=100000)
        assert_equal(scheduled.jit_pair_calls, 2)
        assert_equal(Int(scheduled.jit_module.pair_cooldown[0]), 0)
    print("  [PASS] Odd/even leaf scans, live data, scalar cooldown, re-probe and export rename")


def test_leaf_scan_fuel_and_bounds() raises:
    var arm = current_jit_arch() == "aarch64"
    for stop in [-1, 1, 4, 0]:
        var module = _scan_module(5)
        var vm = _scan_vm(module, True)
        var oracle = _scan_vm(module, False)
        _scan_check(vm, oracle, 13)
        if stop >= 0:
            _scan_write(vm, oracle, 8 * stop, -1.0)
        var answer = 13 if stop < 0 else 7
        assert_equal(oracle.call_export("sample_scan"), TRAP_NONE)
        var exact = oracle.last_fuel_used
        for cap in [0, 1, exact - 1, exact, exact + 1]:
            var before = vm.jit_leaf_calls
            _scan_check(
                vm, oracle, answer, TRAP_OUT_OF_FUEL if cap < exact else TRAP_NONE,
                prepared=cap == exact, fuel=cap,
            )
            # Early exit can cost less than the leaf's up-front reservation.
            # In that case the ordinary JIT must honor the smaller budget.
            if arm and stop < 0 and cap >= exact:
                assert_equal(vm.jit_leaf_calls, before + 1)
        var prior = vm.jit_leaf_calls
        _scan_check(vm, oracle, answer)
        if arm:
            assert_equal(vm.jit_leaf_calls, prior + 1)

    # Lane zero is readable. A negative sample exits before the inaccessible
    # second lane. Otherwise the fault must win exactly when the load is paid.
    var partial = _scan_module(4, base=65528)
    var vm = _scan_vm(partial, True)
    var oracle = _scan_vm(partial, False)
    _scan_write(vm, oracle, 65528, -1.0)
    _scan_check(vm, oracle, 7)
    _scan_check(vm, oracle, 7, prepared=True)
    _scan_write(vm, oracle, 65528, 1.0)
    _scan_check(vm, oracle, 0, TRAP_MEMORY_OOB)
    var fault = oracle.last_fuel_used
    _scan_check(vm, oracle, 0, TRAP_OUT_OF_FUEL, prepared=True, fuel=fault - 1)
    _scan_check(vm, oracle, 0, TRAP_MEMORY_OOB, fuel=fault)
    _scan_write(vm, oracle, 65528, -1.0)
    _scan_check(vm, oracle, 7, prepared=True)
    print("  [PASS] Warm exact fuel, first observable exit and partial-record bounds")


def test_leaf_scan_guards_and_liveness() raises:
    var arm = current_jit_arch() == "aarch64"
    var module = _scan_module(4, weighted=True)
    var vm = _scan_vm(module, True)
    var oracle = _scan_vm(module, False)
    for i in range(5):
        _scan_write(vm, oracle, 8 * i, 1.0)
    _scan_write(vm, oracle, 128, 1.0)
    _scan_write(vm, oracle, 136, 1.0)
    _scan_check(vm, oracle, 13)
    _scan_check(vm, oracle, 13, prepared=True)
    # A failed sign test is inconclusive. The full expression still passes.
    _scan_write(vm, oracle, 136, -1.5)
    _scan_check(vm, oracle, 13)
    # Positive core, negative weight. Only the complete comparison rejects.
    _scan_write(vm, oracle, 136, 1.0)
    _scan_write(vm, oracle, 128, -3.0)
    _scan_check(vm, oracle, 7, prepared=True)
    if arm:
        assert_equal(vm.jit_pair_calls, 3)

    # Eight records, unaligned base, nontrivial expression. Reject from
    # each lane in each group, including the final group's second lane.
    for lane in range(8):
        var wide = _scan_module(8, base=257, weighted=True, wide=True)
        var jit = _scan_vm(wide, True)
        var ref_vm = _scan_vm(wide, False)
        _scan_write(jit, ref_vm, 128, 1.0)
        _scan_write(jit, ref_vm, 136, 2.0)
        _scan_check(jit, ref_vm, 13)
        _scan_check(jit, ref_vm, 13, prepared=True)
        _scan_write(jit, ref_vm, 257 + 32 * lane + 24, -10.0)
        _scan_check(jit, ref_vm, 7)
        if arm:
            assert_equal(jit.jit_pair_calls, 2)

    # Local 2 escapes the loop. Omitting the final computed address would
    # corrupt the result even though the comparison itself is independent.
    var live = _scan_module(4, base=16, live_address=True)
    var live_vm = _scan_vm(live, True)
    var live_oracle = _scan_vm(live, False)
    _scan_check(live_vm, live_oracle, 40)
    _scan_write(live_vm, live_oracle, 24, -1.0)
    _scan_check(live_vm, live_oracle, 24, prepared=True)
    if arm:
        assert_true(live_vm.jit_module.pair_offsets[0] < 0)
        assert_equal(live_vm.jit_pair_calls, 0)
    print("  [PASS] Weighted sign proof, guard misses and observable search temporaries")


def _v35_write_f32_mem(mut mem: List[UInt8], off: Int, v: Float32):
    var b = List[UInt8](capacity=4)
    _f32_le(b, v)
    mem[off] = b[0]
    mem[off + 1] = b[1]
    mem[off + 2] = b[2]
    mem[off + 3] = b[3]


def _v35_build_frustum_cull_wasm(pages: Int = 2) -> List[UInt8]:
    """6-plane AABB frustum cull: 6 i32 locals + 6 f32 locals + coalesced f32.load + cold-exit if."""
    var w = _wasm_header()
    _push_sec(w, 1, [UInt8(1), 0x60, 1, WASM_VAL_I32, 1, WASM_VAL_I32])
    _push_sec(w, 3, [UInt8(1), 0])
    var ms: List[UInt8] = [1, 0x00]
    _uleb(ms, pages)
    _push_sec(w, 5, ms)
    var es = List[UInt8]()
    _uleb(es, 1)
    _push_str(es, "frustum_cull")
    es.append(0)
    es.append(0)
    _push_sec(w, 7, es)

    var ops = List[UInt8]()
    ops.append(0x41); _sleb32(ops, 128); ops.append(0x21); ops.append(3)  # ptr = 128
    ops.append(0x02); ops.append(WASM_BLOCK_VOID)
    ops.append(0x03); ops.append(WASM_BLOCK_VOID)
    ops.append(0x20); ops.append(1); ops.append(0x20); ops.append(0); ops.append(0x4E)
    ops.append(0x0D); ops.append(1)
    for k in range(6):
        ops.append(0x20); ops.append(3)
        ops.append(0x2A); ops.append(2); _uleb(ops, k * 4)
        ops.append(0x21); ops.append(UInt8(6 + k))
    ops.append(0x41); _sleb32(ops, 1); ops.append(0x21); ops.append(5)
    ops.append(0x41); _sleb32(ops, 0); ops.append(0x21); ops.append(4)
    ops.append(0x02); ops.append(WASM_BLOCK_VOID)
    ops.append(0x03); ops.append(WASM_BLOCK_VOID)
    ops.append(0x20); ops.append(6)
    ops.append(0x20); ops.append(4); ops.append(0x2A); ops.append(2); ops.append(0); ops.append(0x94)
    ops.append(0x20); ops.append(7)
    ops.append(0x20); ops.append(4); ops.append(0x2A); ops.append(2); ops.append(4); ops.append(0x94); ops.append(0x92)
    ops.append(0x20); ops.append(8)
    ops.append(0x20); ops.append(4); ops.append(0x2A); ops.append(2); ops.append(8); ops.append(0x94); ops.append(0x92)
    ops.append(0x20); ops.append(4); ops.append(0x2A); ops.append(2); ops.append(12); ops.append(0x92)
    ops.append(0x20); ops.append(9)
    ops.append(0x20); ops.append(4); ops.append(0x2A); ops.append(2); ops.append(0); ops.append(0x8B); ops.append(0x94); ops.append(0x92)
    ops.append(0x20); ops.append(10)
    ops.append(0x20); ops.append(4); ops.append(0x2A); ops.append(2); ops.append(4); ops.append(0x8B); ops.append(0x94); ops.append(0x92)
    ops.append(0x20); ops.append(11)
    ops.append(0x20); ops.append(4); ops.append(0x2A); ops.append(2); ops.append(8); ops.append(0x8B); ops.append(0x94); ops.append(0x92)
    ops.append(0x43); _f32_le(ops, Float32(0.0)); ops.append(0x5D)
    ops.append(0x04); ops.append(WASM_BLOCK_VOID)
    ops.append(0x41); _sleb32(ops, 0); ops.append(0x21); ops.append(5)
    ops.append(0x0C); ops.append(2)
    ops.append(0x0B)
    ops.append(0x20); ops.append(4); ops.append(0x41); _sleb32(ops, 16); ops.append(0x6A); ops.append(0x22); ops.append(4)
    ops.append(0x41); _sleb32(ops, 96); ops.append(0x48); ops.append(0x0D); ops.append(0)
    ops.append(0x0B)
    ops.append(0x0B)
    ops.append(0x20); ops.append(2); ops.append(0x20); ops.append(5); ops.append(0x6A); ops.append(0x21); ops.append(2)
    ops.append(0x20); ops.append(3); ops.append(0x41); _sleb32(ops, 24); ops.append(0x6A); ops.append(0x21); ops.append(3)
    ops.append(0x20); ops.append(1); ops.append(0x41); _sleb32(ops, 1); ops.append(0x6A); ops.append(0x21); ops.append(1)
    ops.append(0x0C); ops.append(0)
    ops.append(0x0B)
    ops.append(0x0B)
    ops.append(0x20); ops.append(2)

    var body = List[UInt8]()
    _uleb(body, 2)
    _uleb(body, 5); body.append(WASM_VAL_I32)
    _uleb(body, 6); body.append(WASM_VAL_F32)
    for b in ops:
        body.append(b)
    body.append(0x0B)
    var cs = List[UInt8]()
    _uleb(cs, 1); _uleb(cs, len(body))
    for b in body:
        cs.append(b)
    _push_sec(w, 10, cs)
    return w^


def _v35_build_simd_mat4_wasm(use_v128_load: Bool, out_base: Int = 4096) -> List[UInt8]:
    """4x4 matrix * N vec4s: 4 i32 locals + 6 v128 locals pinned in NEON regs."""
    var w = _wasm_header()
    _push_sec(w, 1, [UInt8(1), 0x60, 1, WASM_VAL_I32, 1, WASM_VAL_I32])
    _push_sec(w, 3, [UInt8(1), 0])
    _push_sec(w, 5, [UInt8(1), 0x00, 1])
    var es = List[UInt8]()
    _uleb(es, 1)
    _push_str(es, "simd_mat4_vec4")
    es.append(0)
    es.append(0)
    _push_sec(w, 7, es)

    var ops = List[UInt8]()
    for k in range(4):
        ops.append(0x41); _sleb32(ops, 0)
        _emit_fd(ops, 0); ops.append(4); _uleb(ops, k * 16)
        ops.append(0x21); ops.append(UInt8(4 + k))
    ops.append(0x41); _sleb32(ops, 64); ops.append(0x21); ops.append(2)
    ops.append(0x41); _sleb32(ops, Int32(out_base)); ops.append(0x21); ops.append(3)
    ops.append(0x02); ops.append(WASM_BLOCK_VOID)
    ops.append(0x03); ops.append(WASM_BLOCK_VOID)
    ops.append(0x20); ops.append(1); ops.append(0x20); ops.append(0); ops.append(0x4E)
    ops.append(0x0D); ops.append(1)
    if use_v128_load:
        ops.append(0x20); ops.append(2); _emit_fd(ops, 0); ops.append(4); ops.append(0); ops.append(0x21); ops.append(8)
        for lane in range(4):
            ops.append(0x20); ops.append(8); _emit_fd(ops, 31); ops.append(UInt8(lane)); _emit_fd(ops, 19)
            ops.append(0x20); ops.append(UInt8(4 + lane)); _emit_fd(ops, 230)
            if lane > 0:
                _emit_fd(ops, 228)
    else:
        for lane in range(4):
            ops.append(0x20); ops.append(2); ops.append(0x2A); ops.append(2); ops.append(UInt8(lane * 4)); _emit_fd(ops, 19)
            ops.append(0x20); ops.append(UInt8(4 + lane)); _emit_fd(ops, 230)
            if lane > 0:
                _emit_fd(ops, 228)
    ops.append(0x21); ops.append(9)
    ops.append(0x20); ops.append(3); ops.append(0x20); ops.append(9); _emit_fd(ops, 11); ops.append(4); ops.append(0)
    ops.append(0x20); ops.append(2); ops.append(0x41); _sleb32(ops, 16); ops.append(0x6A); ops.append(0x21); ops.append(2)
    ops.append(0x20); ops.append(3); ops.append(0x41); _sleb32(ops, 16); ops.append(0x6A); ops.append(0x21); ops.append(3)
    ops.append(0x20); ops.append(1); ops.append(0x41); _sleb32(ops, 1); ops.append(0x6A); ops.append(0x21); ops.append(1)
    ops.append(0x0C); ops.append(0)
    ops.append(0x0B)
    ops.append(0x0B)
    ops.append(0x20); ops.append(1)

    var body = List[UInt8]()
    _uleb(body, 2)
    _uleb(body, 3); body.append(WASM_VAL_I32)
    _uleb(body, 6); body.append(WASM_VAL_V128)
    for b in ops:
        body.append(b)
    body.append(0x0B)
    var cs = List[UInt8]()
    _uleb(cs, 1); _uleb(cs, len(body))
    for b in body:
        cs.append(b)
    _push_sec(w, 10, cs)
    return w^


def _v35_diff_with_mem(
    wasm: List[UInt8],
    name: String,
    args: List[WasmVal],
    init_kind: Int,
    init_count: Int,
    fuel_cap: Int = 5_000_000,
) raises -> Int:
    var vm_i = ModSandboxVm(ModManifest("v35_i", "1", MOD_CAP_ALL, fuel_limit=5_000_000, max_memory_pages=4))
    vm_i.enable_jit = False
    vm_i.load_wasm(wasm, allow_unsigned=True)
    var vm_j = ModSandboxVm(ModManifest("v35_j", "1", MOD_CAP_ALL, fuel_limit=5_000_000, max_memory_pages=4))
    vm_j.enable_jit = True
    vm_j.load_wasm(wasm, allow_unsigned=True)
    if init_kind == 1:
        var planes: List[Float32] = [
             1.0,  0.0,  0.0, 50.0,
            -1.0,  0.0,  0.0, 50.0,
             0.0,  1.0,  0.0, 50.0,
             0.0, -1.0,  0.0, 50.0,
             0.0,  0.0,  1.0, 50.0,
             0.0,  0.0, -1.0, 50.0,
        ]
        for k in range(len(planes)):
            _v35_write_f32_mem(vm_i.memory, k * 4, planes[k])
            _v35_write_f32_mem(vm_j.memory, k * 4, planes[k])
        for k in range(init_count):
            var off = 128 + k * 24
            var x = Float32((k % 128) - 64)
            var y = Float32(((k // 128) % 64) - 32)
            var z = Float32(((k * 7) % 100) - 50)
            for vm_idx in range(2):
                if vm_idx == 0:
                    _v35_write_f32_mem(vm_i.memory, off + 0, x)
                    _v35_write_f32_mem(vm_i.memory, off + 4, y)
                    _v35_write_f32_mem(vm_i.memory, off + 8, z)
                    _v35_write_f32_mem(vm_i.memory, off + 12, 1.5)
                    _v35_write_f32_mem(vm_i.memory, off + 16, 1.5)
                    _v35_write_f32_mem(vm_i.memory, off + 20, 1.5)
                else:
                    _v35_write_f32_mem(vm_j.memory, off + 0, x)
                    _v35_write_f32_mem(vm_j.memory, off + 4, y)
                    _v35_write_f32_mem(vm_j.memory, off + 8, z)
                    _v35_write_f32_mem(vm_j.memory, off + 12, 1.5)
                    _v35_write_f32_mem(vm_j.memory, off + 16, 1.5)
                    _v35_write_f32_mem(vm_j.memory, off + 20, 1.5)
    elif init_kind == 2:
        for k in range(16):
            var v = Float32(k + 1) * Float32(0.125)
            _v35_write_f32_mem(vm_i.memory, k * 4, v)
            _v35_write_f32_mem(vm_j.memory, k * 4, v)
        for k in range(init_count):
            var off = 64 + k * 16
            var v0 = Float32(k) * Float32(0.01)
            var v1 = Float32(k % 17) * Float32(0.25)
            var v2 = Float32(-1.0) + Float32(k % 11) * Float32(0.1)
            var v3 = Float32(1.0)
            _v35_write_f32_mem(vm_i.memory, off + 0, v0)
            _v35_write_f32_mem(vm_i.memory, off + 4, v1)
            _v35_write_f32_mem(vm_i.memory, off + 8, v2)
            _v35_write_f32_mem(vm_i.memory, off + 12, v3)
            _v35_write_f32_mem(vm_j.memory, off + 0, v0)
            _v35_write_f32_mem(vm_j.memory, off + 4, v1)
            _v35_write_f32_mem(vm_j.memory, off + 8, v2)
            _v35_write_f32_mem(vm_j.memory, off + 12, v3)
    var ti = vm_i.call_export(name, args, call_fuel_cap=fuel_cap)
    var tj = vm_j.call_export(name, args, call_fuel_cap=fuel_cap)
    assert_equal(tj, ti)
    assert_equal(vm_j.last_fuel_used, vm_i.last_fuel_used)
    if wasm_jit_host_supported():
        assert_equal(vm_j.jit_fallback_calls, 0)
    if ti == TRAP_NONE:
        assert_equal(len(vm_j.last_results), len(vm_i.last_results))
        for k in range(len(vm_i.last_results)):
            assert_equal(vm_j.last_results[k].bits, vm_i.last_results[k].bits)
            assert_equal(vm_j.last_results[k].hi_bits, vm_i.last_results[k].hi_bits)
    assert_equal(len(vm_j.memory), len(vm_i.memory))
    for bi in range(len(vm_i.memory)):
        if vm_j.memory[bi] != vm_i.memory[bi]:
            raise Error("v35 diff memory mismatch at offset " + String(bi))
    return tj


def test_17_v35_arm64_tier3_neon_pinning_frustum_cull_and_simd_mat4() raises:
    # (a) frustum_cull(256): pinned 6 i32 + 6 f32 locals, coalesced f32.load + load reuse + FCMP #0.0 + cold-exit if
    var fc_w = _v35_build_frustum_cull_wasm(pages=1)
    assert_equal(_v35_diff_with_mem(fc_w, "frustum_cull", [WasmVal.i32(256)], 1, 256), TRAP_NONE)
    # Tight fuel sweep across first AABB + inner plane loop (0..120)
    for cap in range(121):
        _ = _v35_diff_with_mem(fc_w, "frustum_cull", [WasmVal.i32(4)], 1, 4, fuel_cap=cap)
    # Exact OOB reconstruction inside coalesced 6-load AABB group (1 page = 65536B -> 2726 AABBs OOB!)
    assert_equal(_v35_diff_with_mem(fc_w, "frustum_cull", [WasmVal.i32(2730)], 1, 256), TRAP_MEMORY_OOB)

    # (b) simd_mat4_vec4 (both f32.load+splat AND v128.load+extract_lane+splat):
    #     pinned 4 i32 + 6 v128 locals in NEON regs, zero-vstack NEON register stack, v128.store
    var sm_f32 = _v35_build_simd_mat4_wasm(False, out_base=4096)
    var sm_v128 = _v35_build_simd_mat4_wasm(True, out_base=4096)
    assert_equal(_v35_diff_with_mem(sm_f32, "simd_mat4_vec4", [WasmVal.i32(128)], 2, 128), TRAP_NONE)
    assert_equal(_v35_diff_with_mem(sm_v128, "simd_mat4_vec4", [WasmVal.i32(128)], 2, 128), TRAP_NONE)
    # Tight fuel sweep across matrix column loads + vec4 multiply + v128.store (0..120)
    for cap in range(121):
        _ = _v35_diff_with_mem(sm_f32, "simd_mat4_vec4", [WasmVal.i32(2)], 2, 2, fuel_cap=cap)
        _ = _v35_diff_with_mem(sm_v128, "simd_mat4_vec4", [WasmVal.i32(2)], 2, 2, fuel_cap=cap)
    # OOB v128.store trap parity (out_base=65504 -> 2nd vec4 at 65520 ok, 3rd at 65536 OOB!)
    var sm_oob = _v35_build_simd_mat4_wasm(True, out_base=65504)
    assert_equal(_v35_diff_with_mem(sm_oob, "simd_mat4_vec4", [WasmVal.i32(3)], 2, 4), TRAP_MEMORY_OOB)

    # (c) Counted i32 accumulator 4x unroller edge cases & exact fuel parity
    var sum_w = _build_sum_loop_wasm()
    for n in [-5, 0, 1, 2, 3, 4, 5, 7, 8, 9, 1000]:
        var rs = _run_diff(sum_w, "sum_n", [WasmVal.i32(Int32(n))], fuel=500_000)
        assert_equal(rs[0], TRAP_NONE)
    for cap in range(81):
        _ = _run_diff(sum_w, "sum_n", [WasmVal.i32(5)], fuel=cap)

    # (d) High-local-count v128 pinning + alias snapshot + v128 block br unwind + large-offset i32.store
    var stress_ops = List[UInt8]()
    # param 0: v128 (a), param 1: i32 (flag); locals 2..13: 12 v128 locals!
    # Store 0x12345678 at mem[5000] (large offset > 4088 exercising _R3 scratch!)
    stress_ops.append(0x41); _sleb32(stress_ops, 0)
    stress_ops.append(0x41); _sleb32(stress_ops, 0x12345678)
    stress_ops.append(0x36); stress_ops.append(2); _uleb(stress_ops, 5000)
    # Populate locals 2..13 with distinct derived v128 values & test alias preservation across tee/set
    stress_ops.append(0x20); stress_ops.append(0); stress_ops.append(0x21); stress_ops.append(2)
    for li in range(3, 14):
        stress_ops.append(0x20); stress_ops.append(UInt8(li - 1))
        stress_ops.append(0x20); stress_ops.append(0)
        _emit_fd(stress_ops, 228)  # f32x4.add
        stress_ops.append(0x21); stress_ops.append(UInt8(li))
    # Push local 2 (aliased!), overwrite local 2 via local.set, then add old value + new local 13!
    stress_ops.append(0x20); stress_ops.append(2)
    stress_ops.append(0x20); stress_ops.append(13); stress_ops.append(0x21); stress_ops.append(2)
    stress_ops.append(0x20); stress_ops.append(2)
    _emit_fd(stress_ops, 228)  # old_l2 + new_l2
    # Test v128 block result with extra stack value unwound on `br 0` (arity=2 unwind!)
    stress_ops.append(0x02); stress_ops.append(WASM_VAL_V128)
    stress_ops.append(0x41); _sleb32(stress_ops, 99)  # extra scalar to unwind!
    stress_ops.append(0x20); stress_ops.append(12)
    stress_ops.append(0x20); stress_ops.append(1)
    stress_ops.append(0x0D); stress_ops.append(0)  # br_if 0 with v128 result + drop scalar 99!
    stress_ops.append(0x1A)  # drop v128
    stress_ops.append(0x1A)  # drop 99
    stress_ops.append(0x20); stress_ops.append(3)
    stress_ops.append(0x0B)
    _emit_fd(stress_ops, 228)
    var stress_w = _make_simd_fn_mod(
        "v35_stress", [WASM_VAL_V128, WASM_VAL_I32], [WASM_VAL_V128], 12, stress_ops, has_mem=True
    )
    var va = WasmVal.v128(UInt64(0x400000003F800000), UInt64(0x4080000040400000))  # [1.0, 2.0, 3.0, 4.0]
    assert_equal(_run_diff(stress_w, "v35_stress", [va, WasmVal.i32(1)])[0], TRAP_NONE)
    assert_equal(_run_diff(stress_w, "v35_stress", [va, WasmVal.i32(0)])[0], TRAP_NONE)
    print("  [PASS] (17) v35 ARM64 Tier-3: NEON/FP pinning, frustum_cull, simd_mat4_vec4, 4x unroll & exact fuel/OOB parity")


def main() raises:
    print("[Flint v6] Pure-Mojo Native ARM64 + x86_64 Wasm 2.0/3.0 W^X JIT Suite")
    test_1_control_flow_recursion_and_globals()
    test_2_i32_i64_alu_and_sign_ext()
    test_3_fp_ieee754_and_trunc_sat()
    test_4_memory_grow_and_bulk_ops()
    test_5_call_indirect_table_dispatch()
    test_6_security_and_trap_parity()
    test_7_live_ecs_host_bridge_from_jit()
    test_8_x86_64_and_arm64_compiler_verification()
    test_register_spills_and_calls()
    test_loop_literals_and_branches()
    test_neon_dot_and_checked_loads()
    test_forwarded_locals_and_read_groups()
    test_loop_address_proofs()
    test_prepared_export()
    test_neon_expression_trees()
    test_direct_destinations_and_offsets()
    test_scheduled_fp_regions()
    test_rotated_loop_and_zeroes()
    test_prepared_scalar()
    test_loop_lane_forwarding()
    test_checked_post_increment()
    test_named_scalar_exports()
    test_constant_load_addresses()
    test_leaf_scan_dispatch()
    test_leaf_scan_fuel_and_bounds()
    test_leaf_scan_guards_and_liveness()
    test_9_live_native_jit_benchmark()
    test_10_p0_vstack_br_epilogue_neg_zero_and_bulk_fuel()
    test_11_wasm20_start_passive_data_table_ref_and_wasi()
    test_12_validator_isa_guards_arena_and_pcg_safety()
    test_13_pod1_p0_p1_p2_security_and_wasi_regressions()
    test_14_v27_multivalue_tailcall_brtable_elem_const_and_win64()
    test_15_r10_v33_zero_p0_hardening_regressions()
    test_16_v34_tier2_jit_x86_br_table_regcache_and_simd_v128()
    test_17_v35_arm64_tier3_neon_pinning_frustum_cull_and_simd_mat4()
    print("[Flint v6] All 35 Wasm 2.0/3.0 Native JIT Differential, Security & Benchmark Tests PASSED!")
