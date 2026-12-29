"""Runs functions of a `.wasm` file through Flint's JIT. Used by `flint web run` (`tools/flint_web.py`).

Each argument after the file is one step, with its parts separated by tabs. A name stands for the
address of a reserved block. Every step prints one line of JSON.

    alloc  <name> <bytes>
    file   <name> <path>
    call   <repeat> <function> <argument or name>...
    show   <name> <f32|i32|u32|u8> <count>
"""

from std.collections import Dict, List
from std.sys import argv, exit
from std.time import perf_counter_ns
from flint.app.mod_sandbox import (
    MOD_CAP_NONE,
    MOD_MAX_FUEL_LIMIT,
    MOD_MAX_MEMORY_PAGES,
    TRAP_MEMORY_OOB,
    TRAP_NONE,
    TRAP_STACK_OVERFLOW,
    TRAP_UNREACHABLE,
    WASM_VAL_F32,
    WASM_VAL_F64,
    WASM_VAL_I32,
    WASM_VAL_I64,
    ModManifest,
    ModSandboxVm,
    WasmVal,
)
from flint.platform.os import read_bytes


def _argument(kind: UInt8, text: String, blocks: Dict[String, Int32]) raises -> WasmVal:
    var block = blocks.get(text)
    if block:
        if kind != WASM_VAL_I32:
            raise Error(text + " is an address, but the function takes another type there")
        return WasmVal.i32(block.value())
    if kind == WASM_VAL_F32:
        return WasmVal.f32(Float32(Float64(text)))
    if kind == WASM_VAL_F64:
        return WasmVal.f64(Float64(text))
    if kind == WASM_VAL_I64:
        return WasmVal.i64(Int64(Int(text)))
    return WasmVal.i32(Int32(Int(text)))


def _number(value: WasmVal) -> String:
    if value.kind == WASM_VAL_F32:
        return String(value.as_f32())
    if value.kind == WASM_VAL_F64:
        return String(value.as_f64())
    if value.kind == WASM_VAL_I64:
        return String(value.as_i64())
    return String(value.as_i32())


def _call(mut vm: ModSandboxVm, name: String, args: List[WasmVal]) raises:
    var trap = vm.call_export(name, args)
    if trap == TRAP_NONE:
        return
    var why = String(vm.last_trap_msg)
    if trap == TRAP_MEMORY_OOB:
        why = "it read or wrote outside of memory"
    elif trap == TRAP_STACK_OVERFLOW:
        why = "too many nested calls"
    elif trap == TRAP_UNREACHABLE:
        why = "a check in the code failed"
    raise Error(name + " stopped: " + why)


def _reserve(mut vm: ModSandboxVm, size: Int) raises -> Int32:
    var args: List[WasmVal] = [WasmVal.i32(Int32(size))]
    _call(vm, "flint_heap_alloc", args)
    return vm.last_results[0].as_i32()


def _step(mut vm: ModSandboxVm, mut blocks: Dict[String, Int32], step: List[String]) raises:
    if step[0] == "alloc":
        blocks[step[1]] = _reserve(vm, Int(step[2]))
        return
    if step[0] == "file":
        var bytes = read_bytes(step[2])
        var to = _reserve(vm, len(bytes))
        blocks[step[1]] = to
        for i in range(len(bytes)):
            vm.memory[Int(to) + i] = bytes[i]
        return
    if step[0] == "show":
        var at = Int(blocks[step[1]])
        var out = String('{"show": "') + step[1] + '", "values": ['
        for i in range(Int(step[3])):
            var address = at + i * (1 if step[2] == "u8" else 4)
            if address + (1 if step[2] == "u8" else 4) > len(vm.memory):
                raise Error("show " + step[1] + ": outside of memory")
            out += ", " if i > 0 else ""
            if step[2] == "f32":
                out += String(vm.mem_read_f32(address)[1])
            elif step[2] == "u8":
                out += String(vm.memory[address])
            elif step[2] == "u32":
                out += String(UInt32(vm.mem_read_i32(address)[1]))
            else:
                out += String(vm.mem_read_i32(address)[1])
        print(out + "]}")
        return
    var export = vm.module.exports.get(step[2])
    if not export:
        raise Error("app.mojo exports no function " + step[2])
    ref kinds = vm.module.types[vm.module.functions[export.value() - len(vm.module.imports)].type_idx].params
    if len(kinds) != len(step) - 3:
        raise Error(step[2] + " takes " + String(len(kinds)) + " arguments, not " + String(len(step) - 3))
    var args = List[WasmVal]()
    for i in range(len(kinds)):
        args.append(_argument(kinds[i], step[3 + i], blocks))
    var repeat = Int(step[1])
    var native = vm.jit_calls
    var start = perf_counter_ns()
    for _ in range(repeat):
        _call(vm, step[2], args)
    var ns = Float64(perf_counter_ns() - start) / Float64(repeat)
    var result = _number(vm.last_results[0]) if len(vm.last_results) > 0 else String("null")
    print(
        '{"call": "' + step[2] + '", "repeat": ' + String(repeat) + ', "ms": ' + String(ns / 1e6) + ', "native": '
        + ("true" if vm.jit_calls - native == repeat else "false") + ', "result": ' + result + "}"
    )


def _run() raises:
    var arguments = argv()
    if len(arguments) < 2:
        raise Error("usage: flint-wasm-run <file.wasm> <step>...")
    var vm = ModSandboxVm(
        ModManifest("app", "1.0.0", MOD_CAP_NONE, MOD_MAX_FUEL_LIMIT, max_memory_pages=MOD_MAX_MEMORY_PAGES)
    )
    var start = perf_counter_ns()
    vm.load_wasm(read_bytes(String(arguments[1])), allow_unsigned=True)
    print(
        '{"load_ms": ' + String(Float64(perf_counter_ns() - start) / 1e6) + ', "arch": "' + vm.jit_module.arch
        + '", "compiled": ' + String(vm.jit_module.compiled_func_count) + ', "interpreted": '
        + String(vm.jit_module.fallback_func_count) + "}"
    )
    var blocks = Dict[String, Int32]()
    for i in range(2, len(arguments)):
        var step = List[String]()
        for part in String(arguments[i]).split("\t"):
            step.append(String(part))
        _step(vm, blocks, step)


def main():
    try:
        _run()
    except error:
        print("error: " + String(error))
        exit(1)
