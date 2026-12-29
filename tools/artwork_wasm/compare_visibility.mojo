"""Time one captured, read-only Stage3D visibility pass on native Mojo and Flint's JIT."""
from std.benchmark import black_box, keep
from std.ffi import external_call
from std.sys import argv
from std.time import perf_counter_ns
from artwork_math import checked_visible_count
from flint.app.mod_sandbox import ModManifest, ModSandboxVm, TRAP_NONE, WasmVal
from flint.platform.os import read_bytes
from flint.wasm_jit import current_jit_arch


def thread_ns() raises -> Int:
    """Linux CLOCK_THREAD_CPUTIME_ID excludes time descheduled on a busy machine."""
    var ts = Array[Int64, 2](fill=0)
    if external_call["clock_gettime", Int32](Int32(3), Pointer(to=ts)) != 0:
        raise Error("Thread CPU clock unavailable")
    return Int(ts[0]) * 1_000_000_000 + Int(ts[1])


def time_mojo(memory: List[UInt8], expected: Int32, repeats: Int) raises -> Tuple[Int, Int]:
    # The input lives in the same linear memory the JIT reads. Keep it borrowed
    # for the entire batch and prevent the optimizer from hoisting the pass.
    var data = Int(memory.unsafe_ptr()) + 4096
    var cpu = thread_ns()
    var start = perf_counter_ns()
    for _ in range(repeats):
        if checked_visible_count(black_box(data)) != expected:
            raise Error("Native Mojo visibility mismatch")
    var elapsed = Int(perf_counter_ns() - start)
    cpu = thread_ns() - cpu
    keep(memory)
    return cpu, elapsed


def time_jit(mut vm: ModSandboxVm, expected: Int32, repeats: Int) raises -> Tuple[Int, Int]:
    var entry = String("visible_count")
    var args = List[WasmVal]()
    var cpu = thread_ns()
    var start = perf_counter_ns()
    for _ in range(repeats):
        if vm.call_export(entry, args) != TRAP_NONE:
            raise Error("Flint JIT trap: " + vm.last_trap_msg)
        if vm.last_results[0].as_i32() != expected:
            raise Error("Flint JIT visibility mismatch")
    var elapsed = Int(perf_counter_ns() - start)
    return thread_ns() - cpu, elapsed


def main() raises:
    var cli = argv()
    if len(cli) != 6:
        raise Error("Usage: compare_visibility scene.wasm bounds visible repeats first_tier")
    var bounds = Int(String(cli[2]))
    var expected = Int32(Int(String(cli[3])))
    var repeats = Int(String(cli[4]))
    var mojo_first = String(cli[5]) == "mojo"
    var vm = ModSandboxVm(ModManifest("artwork", "1", 0, fuel_limit=500_000_000, max_memory_pages=1024))
    vm.enable_jit = True
    vm.load_wasm(read_bytes(String(cli[1])), allow_unsigned=True)
    if not vm.jit_module.valid or vm.jit_module.fallback_func_count != 0:
        raise Error("Flint could not compile the entire module")
    if bounds <= 0 or bounds > (len(vm.memory) - 4296) // 152 or repeats < 1:
        raise Error("Invalid visibility batch or packed data length")
    var header = vm.memory.unsafe_ptr().unsafe_offset(4096).unsafe_bitcast[Int32]()
    if Int(header[]) != bounds or expected < 0 or Int(expected) > bounds:
        raise Error("Capture metadata mismatch")

    # One warmup batch, then 11 paired batches with alternating order.
    for batch in range(12):
        var mojo_ns: Tuple[Int, Int]
        var jit_ns: Tuple[Int, Int]
        if mojo_first:
            mojo_ns = time_mojo(vm.memory, expected, repeats)
            jit_ns = time_jit(vm, expected, repeats)
        else:
            jit_ns = time_jit(vm, expected, repeats)
            mojo_ns = time_mojo(vm.memory, expected, repeats)
        if batch > 0:
            print("pair", mojo_ns[0], jit_ns[0], mojo_ns[1], jit_ns[1])
        mojo_first = not mojo_first
    if vm.jit_calls != 12 * repeats or vm.jit_fallback_calls != 0:
        raise Error("Unexpected JIT dispatch counts")
    print("calls", vm.jit_calls, vm.jit_fallback_calls, current_jit_arch())
