"""Run with the native Wasm JIT tier on AArch64 and x86-64.

The public VM is the oracle, including guest-visible effects on trap paths.
Each boundary uses fresh instances so earlier calls cannot mask lost writes.
"""
from std.testing import assert_equal, assert_true
from flint.app.mod_sandbox import (
    MOD_CAP_ALL,
    ModManifest,
    ModSandboxVm,
    WasmVal,
    WASM_VAL_F64,
    WASM_VAL_I32,
    WASM_VAL_V128,
    WASM_BLOCK_VOID,
    TRAP_NONE,
    TRAP_OUT_OF_FUEL,
    TRAP_STACK_OVERFLOW,
)
from flint.wasm_jit import current_jit_arch, wasm_jit_host_supported
from test_flint_v6_wasm_jit import (
    _build_fib_wasm,
    _build_sum_loop_wasm,
    _f64_le,
    _make_single_fn_mod,
    _push_sec,
    _push_str,
    _uleb,
    _wasm_header,
    test_leaf_scan_dispatch,
    test_leaf_scan_fuel_and_bounds,
    test_leaf_scan_guards_and_liveness,
)


def _compare(
    module: List[UInt8],
    name: String,
    args: List[WasmVal],
    cap: Int,
    capabilities: UInt32 = MOD_CAP_ALL,
) raises:
    var manifest = ModManifest("meter", "1", capabilities, fuel_limit=100000, max_memory_pages=4)
    var oracle = ModSandboxVm(manifest.copy())
    oracle.enable_jit = False
    oracle.load_wasm(module, allow_unsigned=True)
    var expected = oracle.call_export(name, args, call_fuel_cap=cap)
    for prepared in [False, True]:
        var vm = ModSandboxVm(manifest.copy())
        vm.enable_jit = True
        vm.load_wasm(module, allow_unsigned=True)
        assert_true(vm.jit_module.valid)
        var trap: Int
        if prepared:
            vm.prepare_export(name)
            trap = vm.call_prepared(args, call_fuel_cap=cap)
        else:
            trap = vm.call_export(name, args, call_fuel_cap=cap)
        assert_equal(vm.jit_fallback_calls, 0)
        assert_equal(trap, expected)
        assert_equal(vm.last_trap, expected)
        assert_equal(vm.last_call_fuel_cap, cap)
        assert_equal(vm.last_fuel_used, oracle.last_fuel_used)
        if trap == TRAP_NONE:
            assert_equal(vm.jit_calls, 1)
        assert_equal(len(vm.last_results), len(oracle.last_results))
        for i in range(len(vm.last_results)):
            assert_equal(vm.last_results[i].kind, oracle.last_results[i].kind)
            assert_equal(vm.last_results[i].bits, oracle.last_results[i].bits)
            assert_equal(vm.last_results[i].hi_bits, oracle.last_results[i].hi_bits)
        assert_equal(vm.mem_pages, oracle.mem_pages)
        assert_equal(vm.memory, oracle.memory)
        assert_equal(len(vm.globals), len(oracle.globals))
        for i in range(len(vm.globals)):
            assert_equal(vm.globals[i].bits, oracle.globals[i].bits)
        assert_equal(len(vm.emitted_event_records), len(oracle.emitted_event_records))
        for i in range(len(vm.emitted_event_records)):
            assert_equal(
                vm.emitted_event_records[i].event_id, oracle.emitted_event_records[i].event_id
            )
            assert_equal(
                vm.emitted_event_records[i].payload, oracle.emitted_event_records[i].payload
            )


def _sweep(
    code: List[UInt8],
    budget: Int,
    params: List[UInt8] = List[UInt8](),
    args: List[WasmVal] = List[WasmVal](),
    results: List[UInt8] = List[UInt8](),
    locals: Int = 0,
) raises:
    var module = _make_single_fn_mod("probe", params, results, locals, code, has_mem=True)
    for cap in range(budget + 1):
        _compare(module, "probe", args, cap)


def _test_effects() raises:
    # Store commits at cost 3 even when nop/end cannot run. Paying for a
    # faulting opcode selects its own trap, regardless of the remaining tail.
    _sweep([0x41, 0, 0x41, 42, 0x36, 2, 0, 0x01], 6)
    _sweep([0x41, 1, 0x41, 0, 0x6D, 0x1A], 6)
    _sweep([0x41, 0, 0x41, 7, 0x36, 2, 0, 0x41, 0x7F, 0x28, 2, 0, 0x1A], 8)
    _sweep([0x41, 1, 0x40, 0, 0x1A, 0x00], 5)
    _sweep([0x41, 0, 0x41, 9, 0x41, 4, 0xFC, 11, 0, 0x01], 7)
    _sweep([0x41, 0x7F, 0x41, 1, 0x41, 4, 0xFC, 10, 0, 0, 0x01], 7)
    _sweep([0x44, 0, 0, 0, 0, 0, 0, 0xF8, 0x7F, 0xAA, 0x1A], 5)

    # 128 bytes cost two more units after the opcode. Neither fill nor copy
    # can partially commit when the remaining budget only covers one unit.
    _sweep([0x41, 0, 0x41, 9, 0x41, 0x80, 1, 0xFC, 11, 0], 8)
    _sweep([0x41, 0, 0x41, 7, 0x3A, 0, 0,
            0x41, 1, 0x41, 0, 0x41, 0x80, 1, 0xFC, 10, 0, 0], 11)
    # SIMD immediates contain bytes that look like control flow. The plan
    # must treat all 16 bytes as data and keep both halves of the result.
    var vector: List[UInt8] = [
        0xFD, 12, 0, 1, 2, 3, 4, 5, 11, 12, 14, 16, 17, 18, 19, 64, 252, 253,
    ]
    _sweep(vector, 3, results=[WASM_VAL_V128])
    var simd = ModSandboxVm(ModManifest("simd", "1", 0))
    simd.enable_jit = True
    simd.load_wasm(_make_single_fn_mod("v", [], [WASM_VAL_V128], 0, vector), allow_unsigned=True)
    simd.prepare_export("v")
    for i in range(4):
        var trap = simd.call_export("v") if i % 2 == 0 else simd.call_prepared()
        assert_equal(trap, TRAP_NONE)
        assert_equal(simd.last_fuel_used, 2)
        assert_equal(simd.last_results[0].bits, UInt64(0x0C0B050403020100))
        assert_equal(simd.last_results[0].hi_bits, UInt64(0xFDFC40131211100E))
    assert_equal(simd.jit_calls, 4)
    assert_equal(simd.jit_fallback_calls, 0)

    # A global change and a host event must survive exhaustion later in
    # the same expression. Host capability denial must win once the call is paid.
    var w = _wasm_header()
    _push_sec(w, 1, [2, 0x60, 2, WASM_VAL_I32, WASM_VAL_F64, 1, WASM_VAL_I32, 0x60, 0, 0])
    var imports: List[UInt8] = [1]
    _push_str(imports, "env")
    _push_str(imports, "flint_emit_event")
    imports.extend([UInt8(0), 0])
    _push_sec(w, 2, imports)
    _push_sec(w, 3, [1, 1])
    _push_sec(w, 6, [1, WASM_VAL_I32, 1, 0x41, 0, 0x0B])
    _push_sec(w, 7, [1, 1, 0x65, 0, 1])
    var body: List[UInt8] = [0, 0x41, 9, 0x24, 0, 0x41, 7, 0x44]
    _f64_le(body, 3.5)
    body.extend([UInt8(0x10), 0, 0x1A, 0x00, 0x0B])
    var section: List[UInt8] = [1]
    _uleb(section, len(body))
    section.extend(body^)
    _push_sec(w, 10, section)
    for cap in range(9):
        _compare(w, "e", [], cap)
        _compare(w, "e", [], cap, 0)


def _test_control() raises:
    # The delimiter reached by fallthrough is paid. The branch target skips it.
    for cond in [Int32(0), Int32(1)]:
        _sweep(
            [
                0x20,
                0,
                0x04,
                WASM_VAL_I32,
                0x41,
                2,
                0x05,
                0x01,
                0x41,
                3,
                0x0B,
            ],
            8,
            [WASM_VAL_I32],
            [WasmVal.i32(cond)],
            [WASM_VAL_I32],
        )
        _sweep(
            [
                0x02,
                WASM_BLOCK_VOID,
                0x20,
                0,
                0x0E,
                1,
                0,
                1,
                0x0B,
                0x01,
            ],
            7,
            [WASM_VAL_I32],
            [WasmVal.i32(cond)],
        )
    _sweep([0x41, 7, 0x0C, 0, 0x01], 4, results=[WASM_VAL_I32])
    var fib = _build_fib_wasm()
    var sum_loop = _build_sum_loop_wasm()
    for cap in range(77):
        _compare(fib, "fib", [WasmVal.i32(3)], cap)
        _compare(sum_loop, "sum_n", [WasmVal.i32(4)], cap)
    # Recursive invocation at depth 64 traps in the call itself.
    var recurse = _make_single_fn_mod("r", [], [], 0, [0x10, 0])
    for cap in [63, 64, 65]:
        _compare(recurse, "r", [], cap)
    for n in [255, 256, 4095, 4096, 8192]:
        var nops = _make_single_fn_mod("n", [], [], 0, List[UInt8](length=n, fill=1))
        for cap in [n - 1, n, n + 1, n + 2]:
            _compare(nops, "n", [], cap)


def _test_indirect_and_warm_calls() raises:
    # Slot zero invokes a callee. The null and out-of-range slots trap at
    # the call instruction, including when it consumes the final unit.
    var indirect = _wasm_header()
    _push_sec(indirect, 1, [1, 0x60, 1, WASM_VAL_I32, 1, WASM_VAL_I32])
    _push_sec(indirect, 3, [2, 0, 0])
    _push_sec(indirect, 4, [1, 0x70, 1, 2, 2])
    _push_sec(indirect, 7, [1, 1, 0x65, 0, 1])
    _push_sec(indirect, 9, [1, 0, 0x41, 0, 0x0B, 1, 0])
    _push_sec(
        indirect,
        10,
        [
            2,
            7,
            0,
            0x20,
            0,
            0x41,
            7,
            0x6A,
            0x0B,
            9,
            0,
            0x41,
            3,
            0x20,
            0,
            0x11,
            0,
            0,
            0x0B,
        ],
    )
    for slot in [Int32(0), Int32(1), Int32(2)]:
        for cap in range(10):
            _compare(indirect, "e", [WasmVal.i32(slot)], cap)

    # Explicit caps take the general path. Also change the live manifest
    # between warmed scalar calls, including after a trap.
    var read = _make_single_fn_mod(
        "read",
        [],
        [WASM_VAL_I32],
        0,
        [
            0x41,
            0,
            0x28,
            2,
            0,
            0x41,
            2,
            0x6A,
        ],
        has_mem=True,
    )
    var vm = ModSandboxVm(ModManifest("warm", "1", 0))
    vm.enable_jit = True
    vm.load_wasm(read, allow_unsigned=True)
    vm.prepare_export("read")
    assert_equal(vm.call_prepared(), TRAP_NONE)
    for cap in [0, 1, 2, 3, 4, 5, 6, 0, 5]:
        vm.manifest.fuel_limit = cap
        var expected = TRAP_NONE if cap >= 5 else TRAP_OUT_OF_FUEL
        assert_equal(vm.call_export("read"), expected)
        assert_equal(vm.last_fuel_used, min(5, cap))
        assert_equal(vm.call_prepared(), expected)
        assert_equal(vm.last_fuel_used, min(5, cap))
        assert_equal(vm.jit_fallback_calls, 0)


def _test_grouped_reads() raises:
    var pair: List[UInt8] = [0x20, 0, 0x2B, 3, 0, 0x20, 0, 0x2B, 3, 8, 0xA0]
    for base in [65520, 65528, 65529]:
        _sweep(pair, 7, [WASM_VAL_I32], [WasmVal.i32(Int32(base))], [WASM_VAL_F64])
    # Nonmonotonic offsets in a scheduled group with live local.tee values.
    # Only successive high-water marks can be the earliest failed load.
    var rows: List[UInt8] = [
        0x20,
        0,
        0x2B,
        3,
        0,
        0x22,
        1,
        0x20,
        0,
        0x2B,
        3,
        16,
        0xA2,
        0x20,
        0,
        0x2B,
        3,
        8,
        0x22,
        2,
        0x20,
        0,
        0x2B,
        3,
        32,
        0xA2,
        0xA0,
        0x21,
        3,
        0x20,
        1,
        0x20,
        0,
        0x2B,
        3,
        24,
        0xA2,
        0x20,
        2,
        0x20,
        0,
        0x2B,
        3,
        40,
        0xA2,
        0xA0,
        0x21,
        4,
        0x01,
        0x20,
        3,
        0x20,
        4,
        0xA1,
    ]
    var types = List[UInt8](length=5, fill=WASM_VAL_F64)
    types[0] = WASM_VAL_I32
    var args = List[WasmVal](length=5, fill=WasmVal.f64(0.5))
    for remaining in [0, 8, 24, 40, 48]:
        args[0] = WasmVal.i32(Int32(65536 - remaining))
        _sweep(rows, 32, types, args, [WASM_VAL_F64])


def _test_rotated_exits() raises:
    # Both edges of the folded loop have different original delimiter counts.
    var body: List[UInt8] = [
        0x41,
        2,
        0x21,
        1,
        0x02,
        WASM_BLOCK_VOID,
        0x03,
        WASM_BLOCK_VOID,
        0x02,
        WASM_BLOCK_VOID,
        0x20,
        1,
        0x41,
        4,
        0x6A,
        0x22,
        2,
        0x41,
        14,
        0x47,
        0x0D,
        0,
        0x41,
        33,
        0x21,
        1,
        0x0C,
        2,
        0x0B,
        0x20,
        1,
        0x41,
        24,
        0x6A,
        0x21,
        3,
        0x20,
        1,
        0x41,
        8,
        0x6A,
        0x21,
        4,
        0x20,
        2,
        0x21,
        1,
        0x20,
        3,
        0x28,
        2,
        0,
        0x20,
        4,
        0x28,
        2,
        0,
        0x6A,
        0x1A,
        0x20,
        0,
        0x0D,
        0,
        0x0B,
        0x41,
        7,
        0x21,
        1,
        0x0B,
        0x20,
        1,
    ]
    for flag in [Int32(0), Int32(1)]:
        _sweep(body, 82, [WASM_VAL_I32], [WasmVal.i32(flag)], [WASM_VAL_I32], 4)


def _test_stack_fallback() raises:
    # Pay for the 4097th push. On the next iteration the interpreter gives
    # fuel exhaustion precedence over its value-stack limit.
    var ops = List[UInt8]()
    for _ in range(4097):
        ops.extend([UInt8(0x41), 1])
    for _ in range(4097):
        ops.append(0x1A)
    var module = _make_single_fn_mod("deep", [], [], 0, ops)
    for cap in [4097, 4098]:
        var vm = ModSandboxVm(ModManifest("deep", "1", 0))
        vm.enable_jit = True
        vm.load_wasm(module, allow_unsigned=True)
        var trap = vm.call_export("deep", call_fuel_cap=cap)
        assert_equal(trap, TRAP_OUT_OF_FUEL if cap == 4097 else TRAP_STACK_OVERFLOW)
        assert_equal(vm.last_fuel_used, 4097)
        assert_equal(vm.jit_fallback_calls, 1)


def main() raises:
    if not wasm_jit_host_supported():
        print("Native JIT unavailable on this host")
        return
    test_leaf_scan_dispatch()
    test_leaf_scan_fuel_and_bounds()
    test_leaf_scan_guards_and_liveness()
    _test_effects()
    _test_control()
    _test_indirect_and_warm_calls()
    _test_grouped_reads()
    _test_rotated_exits()
    _test_stack_fallback()
    print("PASS: exact fuel, trap order and state on", current_jit_arch())
