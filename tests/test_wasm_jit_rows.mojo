"""Non-graphics differential tests for row reductions and exclusive i32 calls."""
from std.testing import assert_equal, assert_true, assert_false
from flint.app.mod_sandbox import (
    ModManifest, ModSandboxVm, WasmI32Scope, WasmI32Batch, WASM_VAL_I32, TRAP_NONE, TRAP_INVALID_OP,
    TRAP_OUT_OF_FUEL, TRAP_MEMORY_OOB,
)
from flint.core.detmath import f64_bits
from flint.wasm_jit import current_jit_arch
from test_flint_v6_wasm_jit import (
    _make_single_fn_mod, _sleb32, _uleb, _f64_le, _scan_module, _scan_vm,
)


def _window(
    count: Int, checked: Bool, base: Int = 768, step: Int = 64,
    sample_step: Int = 32, success: Int = 13, failure: Int = 7,
) -> List[UInt8]:
    # Each row defines two linear combinations u and v, and a gain.
    # By default score 13 if all samples pass, 7 otherwise. Start at 3, return 9 on
    # an empty input, and optionally check the score against an unsigned tag.
    var b: List[UInt8] = [
        0x41, 9, 0x21, 0, 2, 0x40, 0x41, 0, 0x28, 2, 12, 0x22, 1, 0x41, 1, 0x48, 0x0D, 0,
        0x41, 3, 0x21, 0, 0x41,
    ]
    _sleb32(b, Int32(base))
    b.extend([UInt8(0x21), 2, 0x41, 0, 0x21, 3, 3, 0x40])
    for i in range(2):
        for k in range(2):
            b.extend([UInt8(0x20), 2, 0x2B, 3, UInt8(k*8),
                      0x20, 2, 0x2B, 3, UInt8(16 + i*8 + k*16), 0xA2])
        b.extend([UInt8(0xA0), 0x21, UInt8(6+i)])
    b.extend([UInt8(0x20), 2, 0x2B, 3, 48, 0x21, 8,
              0x41, 0, 0x21, 4, 2, 0x40, 3, 0x40, 2, 0x40, 0x20, 4, 0x41])
    _sleb32(b, Int32(sample_step))
    b.extend([UInt8(0x6A), 0x22, 5, 0x41])
    _sleb32(b, Int32((count+1)*sample_step))
    b.extend([UInt8(0x47), 0x0D, 0, 0x41])
    _sleb32(b, Int32(success))
    b.extend([UInt8(0x21), 4, 0x0C, 2, 0x0B])
    # Test (u*a + v*b + c + d) + gain*abs(u*a) < -0.25.
    # The repeated product must survive a miss until the full comparison.
    for k in range(4):
        if k < 2:
            b.extend([UInt8(0x20), UInt8(6+k)])
        b.extend([UInt8(0x20), 4, 0x2B, 0])
        _uleb(b, 129+k*8)
        if k < 2:
            b.append(0xA2)
        if k == 0:
            b.extend([UInt8(0x22), 9])
        else:
            b.append(0xA0)
    b.extend([UInt8(0x20), 8, 0x20, 9, 0x99, 0xA2, 0xA0, 0x44])
    _f64_le(b, -0.25)
    b.extend([UInt8(0x20), 5, 0x21, 4, 0x63, 0x45, 0x0D, 0, 0x0B, 0x41])
    _sleb32(b, Int32(failure))
    b.extend([UInt8(0x21), 4, 0x0B])
    if checked:
        b.extend([UInt8(2), 0x40, 0x20, 4, 0x20, 2, 0x2B, 3, 56, 0xFC, 3, 0x46, 0x0D, 0,
                  0x41, 37, 0x21, 0, 0x0C, 2, 0x0B])
    b.extend([UInt8(0x20), 2, 0x41])
    _sleb32(b, Int32(step))
    b.extend([UInt8(0x6A), 0x21, 2, 0x20, 4, 0x20, 0, 0x6A, 0x21, 0,
              0x20, 3, 0x41, 1, 0x6A, 0x22, 3, 0x20, 1, 0x47, 0x0D, 0, 0x0B, 0x0B, 0x20, 0])
    return _make_single_fn_mod("windows", [], [WASM_VAL_I32], 6, b, has_mem=True, locals_f64=4)


def _make(module: List[UInt8], jit: Bool) raises -> ModSandboxVm:
    var vm = ModSandboxVm(ModManifest("windows", "1", 0, fuel_limit=50000, max_memory_pages=4))
    vm.enable_jit = jit
    vm.load_wasm(module, allow_unsigned=True)
    return vm^


def _put(mut scope: WasmI32Scope, mut oracle: ModSandboxVm, at: Int, bits: UInt64):
    var data = scope.memory()
    for j in range(8):
        var v = UInt8(bits >> UInt64(8*j))
        data[at+j] = v
        oracle.memory[at+j] = v


def _check(mut scope: WasmI32Scope, mut oracle: ModSandboxVm, cap: Int = -1) raises:
    var trap = oracle.call_export("windows", call_fuel_cap=cap)
    var result = scope.call_i32()
    assert_equal(result[0], trap)
    assert_equal(scope.fuel_used(), oracle.last_fuel_used)
    if trap == TRAP_NONE:
        assert_equal(result[1], oracle.last_results[0].as_i32())
        assert_equal(scope.value(), result[1])


def _windows(count: Int, checked: Bool) raises:
    var module = _window(count, checked)
    var oracle = _make(module, False)
    var calls = WasmI32Scope(_make(module, True))
    calls.bind("windows")
    assert_true(calls.uses_row_limits())
    for n in [0, -1, 1, 3]:
        _put(calls, oracle, 12, UInt64(UInt32(n)))
        _check(calls, oracle)
    for k in range(3):
        var row = 768 + k*64
        for j in range(6):
            _put(calls, oracle, row+8*j, f64_bits(Float64(j+1)))
        _put(calls, oracle, row+48, f64_bits(0.5))
        _put(calls, oracle, row+56, f64_bits(13.0))
    _check(calls, oracle)
    assert_equal(calls.value(), 42)
    var full = calls.fuel_used()
    for k in range(count):
        var off = 129 + k*32
        # A negative guard with a passing full predicate, then a rejection.
        _put(calls, oracle, off, f64_bits(-1.0))
        _put(calls, oracle, off+8, f64_bits(0.5))
        _check(calls, oracle)
        assert_equal(calls.value(), 42)
        _put(calls, oracle, off+8, f64_bits(0.0))
        _check(calls, oracle)
        assert_equal(calls.value(), Int32(37 if checked else 24))
        _put(calls, oracle, off, f64_bits(0.0))
    # Both signs of zero, infinities, subnormals and signaling/quiet NaNs.
    var patterns: List[UInt64] = [0, 0x8000000000000000, 1, 0x7ff0000000000000,
                                 0xfff0000000000000, 0x7ff0000000000001, 0x7ff8000000000001]
    for word in patterns:
        _put(calls, oracle, 129, word)
        _check(calls, oracle)
    _put(calls, oracle, 129, f64_bits(1.0))
    _put(calls, oracle, 768+64+48, f64_bits(-2.0))
    _check(calls, oracle)
    assert_equal(calls.value(), Int32(37 if checked else 36))
    var short = calls.fuel_used()
    assert_true(short < full)
    for limit in [0, 1, short-1, short, short+1, full-1, full, 50000]:
        calls.bind("windows", limit)
        _check(calls, oracle, limit)
    var vm = calls^.release()
    assert_equal(vm.jit_fallback_calls, 0)
    assert_true(vm.jit_pair_calls > count)
    assert_equal(vm.last_trap, TRAP_NONE)
    assert_equal(vm.last_trap_msg.byte_length(), 0)
    assert_equal(vm.last_call_fuel_cap, 50000)
    assert_equal(vm.last_call_memory_pages_cap, 4)
    assert_equal(vm.last_fuel_used, short)
    assert_equal(vm.last_results[0].as_i32(), oracle.last_results[0].as_i32())
    assert_true(vm.memory == oracle.memory)
    assert_equal(vm.call_export("windows"), TRAP_NONE)
    assert_equal(vm.last_fuel_used, short)
    var clone = vm.copy()
    vm.jit_module.release_exec()
    vm.module.exports = Dict[String, Int]()
    vm.module.exports["new"] = 0
    var other = WasmI32Scope(vm^)
    var rejected = False
    try:
        other.bind("windows")
    except:
        rejected = True
    assert_true(rejected)
    assert_equal(other.call(), TRAP_INVALID_OP)
    other.bind("new")
    assert_equal(other.call(), TRAP_NONE)
    assert_equal(other.value(), oracle.last_results[0].as_i32())
    var copy = WasmI32Scope(clone^)
    copy.bind("windows")
    _check(copy, oracle)
    rejected = False
    try:
        copy.bind("windows", memory_pages_cap=0)
    except:
        rejected = True
    assert_true(rejected)
    assert_equal(copy.call(), TRAP_INVALID_OP)


def _retry_and_reject() raises:
    # Short strides and odd tails miss the row proof. A truncated final
    # record misses the runtime range check and must trap precisely.
    for i in range(3):
        var module = _window(3 if i == 0 else 4, False, 65504 if i == 2 else 768,
                             16 if i == 1 else 64)
        var vm = _make(module, True)
        var oracle = _make(module, False)
        var scope = WasmI32Scope(vm^)
        scope.bind("windows")
        assert_equal(scope.uses_row_limits(), i == 2)
        _put(scope, oracle, 12, 1)
        _check(scope, oracle)
        if i == 2:
            assert_equal(oracle.last_trap, TRAP_MEMORY_OOB)
            _put(scope, oracle, 12, 0)
            _check(scope, oracle)
            assert_equal(scope.value(), 9)
    var ordinary = _scan_vm(_scan_module(3), True)
    var calls = WasmI32Scope(ordinary^)
    calls.bind("sample_scan", 0)
    assert_false(calls.uses_row_limits())
    assert_equal(calls.call(), TRAP_OUT_OF_FUEL)
    calls.bind("sample_scan")
    assert_equal(calls.call(), TRAP_NONE)
    assert_equal(calls.value(), 13)
    var back = calls^.release()
    var store: List[UInt8] = [0x41, 0, 0x41, 1, 0x36, 2, 0, 0x41, 1]
    back.load_wasm(_make_single_fn_mod("sample_scan", [], [WASM_VAL_I32], 0, store,
                                      has_mem=True), allow_unsigned=True)
    var effects = WasmI32Scope(back^)
    var rejected = False
    try:
        effects.bind("sample_scan")
    except:
        rejected = True
    assert_true(rejected)


def _adaptive_exits() raises:
    # A first- or second-lane failure across three rows makes the normal
    # dispatcher cool down. Later exits keep it paired. Check both lanes
    # of every group, including cases where two samples reject at once.
    for first in range(8):
        var module = _window(8, False)
        var vm = _make(module, True)
        var oracle = _make(module, False)
        for i in range(2):
            ref target = vm if i == 0 else oracle
            assert_true(target.mem_write_i32(12, 3))
            for k in range(first, 8):
                var at = 129 + 32*k + 24
                var bits = f64_bits(-1.0)
                for b in range(8):
                    target.memory[at+b] = UInt8(bits >> UInt64(8*b))
        assert_equal(oracle.call_export("windows"), TRAP_NONE)
        assert_equal(vm.call_export("windows"), TRAP_NONE)
        assert_equal(vm.call_export("windows"), TRAP_NONE)
        assert_equal(vm.jit_pair_calls, 1)
        assert_equal(vm.last_results[0].as_i32(), 24)
        assert_equal(vm.last_fuel_used, oracle.last_fuel_used)
        assert_equal(vm.jit_module.pair_cooldown[0] != 0, first < 2)


def _stride_and_masks() raises:
    # The split LDP range ends at 504 bytes. Cross it within one scan,
    # then force the X11 fallback to materialize offsets larger than 4095.
    # Test negative, zero and positive differences between result constants.
    for step in [64, 80, 704]:
        for failure in [0, 1, 4095]:
            var success = 0 if failure == 4095 else 1
            var module = _window(8, True, 8192, 64, step, success, failure)
            var scope = WasmI32Scope(_make(module, True))
            var oracle = _make(module, False)
            scope.bind("windows")
            assert_true(scope.uses_row_limits())
            _put(scope, oracle, 12, 2)
            for first in range(9):
                for i in range(8):
                    var val = Float64(-1.0 if i >= first else 0.0)
                    _put(scope, oracle, 129 + step*i + 24, f64_bits(val))
                var score = failure if first < 8 else success
                for i in range(2):
                    _put(scope, oracle, 8192 + 64*i + 56, f64_bits(Float64(score)))
                _check(scope, oracle)
                assert_equal(scope.value(), Int32(3 + 2*score))
                _put(scope, oracle, 8192 + 64 + 56, f64_bits(42.0))
                _check(scope, oracle)
                assert_equal(scope.value(), 37)
            var vm = scope^.release()
            assert_equal(vm.jit_pair_calls, 18)
            assert_equal(vm.jit_fallback_calls, 0)


struct _Series(WasmI32Batch):
    var counts: List[Int]
    var values: List[Int32]
    var costs: List[Int]
    var prepared: Int
    var stop: Int
    var ordered: Bool

    def __init__(out self, var counts: List[Int], stop: Int = -1):
        self.counts = counts^
        self.values = List[Int32]()
        self.costs = List[Int]()
        self.prepared = 0
        self.stop = stop
        self.ordered = True

    def prepare[o: MutOrigin](mut self, index: Int, memory: Span[UInt8, o]):
        self.ordered &= self.prepared == index and len(self.values) == index
        self.prepared += 1
        for j in range(4):
            memory[12+j] = UInt8(UInt32(self.counts[index]) >> UInt32(8*j))

    def accept(mut self, index: Int, value: Int32, fuel_used: Int) -> Bool:
        self.ordered &= self.prepared == index+1 and len(self.values) == index
        self.values.append(value)
        self.costs.append(fuel_used)
        return index != self.stop


def _batch(counts: List[Int], stop: Int, cap: Int) raises:
    var module = _window(4, False)
    var oracle = _make(module, False)
    var scope = WasmI32Scope(_make(module, True))
    scope.bind("windows", cap)
    var series = _Series(counts.copy(), stop)
    var none = scope.run_batch(0, series)
    assert_equal(none[0], TRAP_NONE)
    assert_equal(none[1], 0)
    var result = scope.run_batch(len(counts), series)
    var trap = TRAP_NONE
    var done = 0
    var attempts = 0
    for i in range(len(counts)):
        attempts += 1
        assert_true(oracle.mem_write_i32(12, Int32(counts[i])))
        trap = oracle.call_export("windows", call_fuel_cap=cap)
        if trap:
            break
        assert_equal(series.values[i], oracle.last_results[0].as_i32())
        assert_equal(series.costs[i], oracle.last_fuel_used)
        done += 1
        if i == stop:
            break
    assert_equal(result[0], trap)
    assert_equal(result[1], done)
    assert_true(series.ordered)
    assert_equal(series.prepared, attempts)
    assert_equal(len(series.values), done)
    assert_equal(scope.fuel_used(), oracle.last_fuel_used)
    if not trap:
        assert_equal(scope.value(), oracle.last_results[0].as_i32())
    var vm = scope^.release()
    assert_equal(vm.jit_calls, done)
    assert_equal(vm.jit_fallback_calls, 0)
    assert_equal(vm.jit_leaf_calls, vm.jit_pair_calls)
    assert_equal(vm.last_trap, trap)
    assert_equal(vm.last_call_fuel_cap, cap)
    assert_equal(vm.last_call_memory_pages_cap, 4)
    assert_equal(vm.last_fuel_used, oracle.last_fuel_used)
    assert_true(vm.memory == oracle.memory)
    if trap:
        assert_equal(len(vm.last_results), 0)
        assert_true(vm.last_trap_msg.byte_length() > 0)
    else:
        assert_equal(vm.last_results[0].as_i32(), series.values[done-1])
    # Negative counts use the precise ordinary entry. Nonnegative inputs
    # that completed under the full budget all took the paired path.
    if cap == 50000:
        var paired = 0
        for i in range(done):
            paired += Int(counts[i] >= 0)
        assert_equal(vm.jit_pair_calls, paired)


def _scalar_batch() raises:
    # This has neither a row proof nor a paired entry. The callback writes
    # the same offset as the scalar export reads, including on the last call.
    var body: List[UInt8] = [0x41, 12, 0x28, 2, 0]
    var module = _make_single_fn_mod("load", [], [WASM_VAL_I32], 0, body, has_mem=True)
    var scope = WasmI32Scope(_make(module, True))
    scope.bind("load")
    var series = _Series([7, -8, 9])
    var result = scope.run_batch(3, series)
    assert_equal(result[0], TRAP_NONE)
    assert_equal(result[1], 3)
    assert_equal(scope.value(), 9)
    for i in range(3):
        assert_equal(series.values[i], Int32(series.counts[i]))
        assert_equal(series.costs[i], scope.fuel_used())
    # Rebinding without a call preserves the last published result and caps.
    scope.bind("load", 1)
    var empty = _Series([])
    assert_equal(scope.run_batch(0, empty)[1], 0)
    var vm = scope^.release()
    assert_equal(vm.jit_calls, 3)
    assert_equal(vm.jit_leaf_calls, 3)
    assert_equal(vm.jit_pair_calls, 0)
    assert_equal(vm.last_call_fuel_cap, 50000)
    assert_equal(vm.last_results[0].as_i32(), 9)


def _batches() raises:
    _batch([1, 3, 0, 2], -1, 50000)
    _batch([1, 3, 0, 2], 1, 50000)
    _batch([1, -1, 2, 0], -1, 50000)
    _batch([1, -1, 2, 0], 1, 50000)
    _batch([-1, 2, 0], 1, 50000)
    _batch([0, 1, 2], -1, 20)
    _batch([0, -1, 1], -1, 20)
    _batch([1], -1, 0)
    var scope = WasmI32Scope(_make(_window(4, False, 65504), True))
    var series = _Series([0, 1, 0])
    var unbound = scope.run_batch(1, series)
    assert_equal(unbound[0], TRAP_INVALID_OP)
    assert_equal(series.prepared, 0)
    scope.bind("windows")
    var trapped = scope.run_batch(3, series)
    assert_equal(trapped[0], TRAP_MEMORY_OOB)
    assert_equal(trapped[1], 1)
    assert_equal(series.prepared, 2)
    var recovery = _Series([0, 0])
    var ok = scope.run_batch(2, recovery)
    assert_equal(ok[0], TRAP_NONE)
    assert_equal(ok[1], 2)
    assert_equal(scope.call(), TRAP_NONE)
    assert_equal(scope.value(), 9)
    var vm = scope^.release()
    assert_equal(vm.jit_calls, 4)
    assert_equal(vm.jit_pair_calls, 4)
    assert_equal(vm.last_trap_msg.byte_length(), 0)


def _row_budget() raises:
    # The native compiler should retain a shared scoped prologue when a
    # module can fit the named loop but not the optional score-free copy.
    from flint.wasm_jit.arm64_search import LeafIR, Search
    from flint.wasm_jit.arm64_rows import add_reduction

    var module = _window(4, True)
    var vm = _make(module, True)
    var oracle = _make(module, False)
    assert_equal(vm.call_export("windows"), TRAP_NONE)
    ref f = vm.module.functions[0]
    var ir = LeafIR(f.code, f.local_types)
    var start = -1
    for i in range(len(ir.ins) - 16):
        if ir.ins[i].op == 0x41 and ir.ins[i+2].op == 2 and ir.ins[i+3].op == 3:
            try:
                _ = Search(ir, i)
                start = i
                break
            except:
                continue
    assert_true(start >= 0)
    ref jit = vm.jit_module
    assert_equal(len(jit.row_limits), 1)
    var dedicated = jit.row_limits[0].offset - jit.pair_offsets[0]
    assert_true(dedicated > 0 and dedicated % 64 == 0)
    jit.release_exec()
    var size = len(jit.code_bytes)
    var old = jit.pair_offsets[0]
    var rejected = False
    try:
        add_reduction(jit, 0, ir, start, size)
    except:
        rejected = True
    assert_true(rejected)
    assert_equal(jit.pair_offsets[0], old)
    assert_equal(len(jit.code_bytes), size)
    assert_equal(len(jit.row_limits), 1)
    jit.row_limits.clear()
    var cap = ((size + 63) & ~63) + dedicated
    add_reduction(jit, 0, ir, start, cap)
    assert_true(len(jit.code_bytes) <= cap)
    assert_equal(len(jit.row_limits), 1)
    var shared = jit.row_limits[0].offset - jit.pair_offsets[0]
    assert_true(shared > 0 and shared < dedicated)
    var calls = WasmI32Scope(vm^)
    calls.bind("windows")
    assert_true(calls.uses_row_limits())
    for n in [0, 1, 3, -1]:
        _put(calls, oracle, 12, UInt64(UInt32(n)))
        _check(calls, oracle)


def main() raises:
    if current_jit_arch() != "aarch64":
        print("No ARM64 leaf entries on this target")
        return
    for count in [2, 4, 8]:
        _windows(count, False)
        _windows(count, True)
    _retry_and_reject()
    _adaptive_exits()
    _row_budget()
    _stride_and_masks()
    _batches()
    _scalar_batch()
    print("PASS: row loads, masks, scoped batches, exact retries and rejection")
