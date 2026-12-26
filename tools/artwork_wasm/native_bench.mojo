"""Measure a trusted local artwork export with Flint's JIT and interpreter."""
from std.sys import argv
from std.time import perf_counter_ns
from flint.app.mod_sandbox import ModManifest, ModSandboxVm, WasmVal, TRAP_NONE
from flint.platform.os import read_bytes
from flint.wasm_jit import current_jit_arch


def main() raises:
    var cli = argv()
    if len(cli) < 2 or len(cli) > 4:
        raise Error("Usage: native_bench module.wasm [expected_count [reverse] | startup]")
    var bytes = read_bytes(String(cli[1]))
    var probe = len(cli) == 2 or (len(cli) == 3 and String(cli[2]) == "startup")
    var first_native = len(cli) < 4 or String(cli[3]) != "reverse"
    for native in [first_native, not first_native]:
        var vm = ModSandboxVm(ModManifest("artwork", "1", 0, fuel_limit=500_000_000, max_memory_pages=1024))
        vm.enable_jit = native
        var start = perf_counter_ns()
        vm.load_wasm(bytes, allow_unsigned=True)
        var load_ns = perf_counter_ns() - start
        print("load", native, current_jit_arch(), load_ns, vm.jit_module.compiled_func_count, vm.jit_module.fallback_func_count)
        if probe:
            var frame_args: List[WasmVal] = [WasmVal.f32(0), WasmVal.f32(0)]
            var trap = vm.call_export("flint_frame", frame_args)
            print("frame", trap, vm.jit_calls, vm.jit_fallback_calls, vm.last_trap_msg)
            if len(cli) == 3:
                var init_args: List[WasmVal] = [WasmVal.i32(0), WasmVal.f32(1)]
                var init_trap = vm.call_export("flint_control", init_args)
                print("startup", init_trap, vm.last_trap_msg)
            return
        var args = List[WasmVal]()
        var entry = String("check_samples") if vm.module.exports.__contains__("check_samples") else String("visible_count")
        var expected = Int32(Int(String(cli[2])))
        var warmup = vm.call_export(entry, args)
        if warmup != TRAP_NONE:
            raise Error("Artwork export failed: " + vm.last_trap_msg)
        if vm.last_results[0].as_i32() != expected:
            raise Error("Artwork visibility parity failure: " + String(vm.last_results[0].as_i32()) + " vs " + String(expected))
        for _ in range(11):
            start = perf_counter_ns()
            var trap = vm.call_export(entry, args)
            var elapsed = perf_counter_ns() - start
            if trap != TRAP_NONE or vm.last_results[0].as_i32() != expected:
                raise Error("Artwork changed during timing")
            print("sample", native, elapsed)
        print("calls", native, vm.jit_calls, vm.jit_fallback_calls)
        if native and (vm.jit_calls != 12 or vm.jit_fallback_calls != 0):
            raise Error("Native backend did not execute every export")
