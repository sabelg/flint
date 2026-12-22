# Flint native WebAssembly JIT

`ModSandboxVm` can compile a validated Wasm module to native code on supported ARM64 and x86-64 hosts. The normal VM API selects the entry. Applications do not pass executable pointers, choose a SIMD width or change their Wasm binaries.

## Mapping compiled code

On Linux ARM64 each new module requests a randomized, non-fixed mapping address. Reusing a recently released address for different code caused severe slowdowns on Cortex-X925 even after warmup. The hint is generated once at mapping time with nonblocking kernel randomness. When no entropy is available Flint passes a null hint. The kernel selects the final address in all cases. Code pages start writable, become read-only and executable, and are released on teardown. Neither dispatch nor a bound call needs a random number.

## Calling a guest

Call `vm.call_export(name)` for a named export. To bind a frequently used defined function, call `vm.prepare_export(name)` once, then use `vm.call_prepared()`. Check the returned trap code before reading `vm.last_results`. The named API can still call a different export. Reloading a module or copying a VM clears the prepared binding. Each prepared call verifies that the current export dictionary still maps the name to the bound index. An observed mismatch invalidates the binding.

Both APIs enforce the live memory and fuel limits. Explicit per-call overrides use the ordinary VM path. The VM still exposes the current memory, results, last trap, cap and fuel used after each call. A World-bound call uses the ordinary host bridge. Treat compiled code, internal offsets and parsed function bodies as VM-owned. Use the loader to replace a module.

## Repeated read-only calls on ARM64

Use `WasmI32Scope` when a host can give one hot, read-only `() -> i32` export exclusive use of a VM for many calls. It takes ownership of the VM. Bind once outside the frame loop and release it when the loop finishes.

```mojo
from flint.app.mod_sandbox import ModSandboxVm, WasmI32Scope, TRAP_NONE


def sample_series(var vm: ModSandboxVm, frames: Int) raises -> ModSandboxVm:
    var scope = WasmI32Scope(vm^)
    scope.bind("sample_count")
    for _ in range(frames):
        # Update input bytes through scope.memory() here if needed.
        var result = scope.call_i32()
        if result[0] != TRAP_NONE:
            break
        print(result[1], scope.fuel_used())
    return scope^.release()
```

`bind(name, fuel_cap=-1, memory_pages_cap=-1)` checks the current name, type, limits and executable mapping. It executes no guest instructions. A failed bind raises and leaves the scope unbound. Catch the error and recover the VM with `scope^.release()` to use `call_export` on unsupported hosts or exports. A call before a successful bind reports an invalid operation. Rebind to change per-call limits. A page cap below the existing memory extent is rejected at bind time.

`call_i32()` returns a trap code and an i32. Use the result only when the code is `TRAP_NONE`. Alternatively call `scope.call()` and then `scope.value()` on success. Both publish the ordinary result, fuel, caps, trap state and counters on each invocation. The binding fixes the entry tier for its lifetime. It does not update the adaptive cooldown. The mutable span from `memory()` allows in-place changes between calls. Keep the scope's internal fields private to the runtime. Release the scope to replace exports, reload, grow memory or change the manifest. No function address is stored in a copied VM.

### Batching calls

Use `scope.run_batch(count, batch)` when the host can process a sequence synchronously. A `WasmI32Batch` receives the live, fixed-length memory span in `prepare` before each invocation. Its `accept` method sees each successful result and that call's exact fuel use. Return `False` to finish after the current success. Both callbacks are non-raising. They must not retain the span or any pointers into it.

For example, this client passes one byte per call to a bound export that reads its input at address zero.

```mojo
from flint.app.mod_sandbox import WasmI32Batch, WasmI32Scope


@fieldwise_init
struct Samples(WasmI32Batch):
    var inputs: List[UInt8]
    var outputs: List[Int32]
    var total_fuel: Int

    def prepare[o: MutOrigin](mut self, index: Int, memory: Span[UInt8, o]):
        memory[0] = self.inputs[index]

    def accept(mut self, index: Int, value: Int32, fuel_used: Int) -> Bool:
        self.outputs.append(value)
        self.total_fuel += fuel_used
        return True


def sample_many(mut scope: WasmI32Scope, mut samples: Samples) raises -> Tuple[Int, Int]:
    if not len(scope.memory()):
        raise Error("expected a byte of linear memory")
    var count = len(samples.inputs)
    return scope.run_batch(count, samples)
```

The return value is `(trap, completed)`. A nonpositive count leaves the scope unchanged. A positive call on an unbound scope reports an invalid operation before invoking either callback. Each invocation gets the original per-call fuel cap. A trap stops the sequence before `accept` for that input. The number of successful calls includes an input where `accept` requested an early stop.

The fast path accumulates counters and publishes the most recent result, fuel, limits and trap state when the batch returns. A failed range or budget proof commits prior counters, retries the same input with precise metering and uses ordinary per-call publication for the remainder. This never repeats `prepare`. The owning scope remains bound, ready for another batch, `call_i32()`, rebind or release.

## Fuel compatibility

The interpreter charges a unit for each opcode it fetches, including control instructions on the path taken. Both native emitters use this rule. Bulk memory copies and fills cost one additional unit per complete 64 bytes. Bounds checks come before that additional charge and writes happen only after it succeeds. Applications that chose quotas from the old native block counts may hit a fuel trap sooner. Check representative guests at their production limits, especially guests that modify state before a possible trap.

The shared plan groups pure instructions through the next possible trap, effect or control transfer. A failed group of checked reads takes a cold path to resolve the first failing access and its cost. Folded address calculations preserve the cost of the source operations. Before mapping native code, the VM checks the largest activation and the slots retained by nested calls up to the call-depth limit. If the bound exceeds the value stack, the module runs in the interpreter from the first instruction. This preserves the exact trap, fuel and writes even for deep recursion.

## ARM64 read-only entries

An eligible compiled function can have additional entries for warm calls with type `() -> i32`. The module must have no imports, globals or table. The compiler accepts a restricted set of integer and binary64 operations, loads and structured control. It rejects stores, calls, memory growth, unproved dependencies and excessive register pressure. The entries use only caller-saved registers and are sealed in the same executable mapping as the ordinary code. The optional code budget is 1 MiB per module.

For counted predicate scans, the compiler derives the affine addresses, stride, trip count, control edges, live locals and original instruction costs. NEON evaluates two independent iterations in parallel. It respects the earliest rejecting lane and uses a scalar tail for odd counts. A sufficient sign test can prove a strict comparison false. When the test is inconclusive, the full expression uses the original arithmetic grouping. Small bounded scans may reserve the maximum fuel once and refund skipped instructions. A failed reservation or range check returns to the ordinary metered entry with the original budget. Only read-only code can take that retry.

The paired entry samples complete pairs and early exits. A sample dominated by early exits selects single-iteration code for 31 calls before resampling. The scalar leaf has low call overhead. For samples costing at least 4,096 instructions, the dispatcher instead chooses the ordinary scheduler, which can exploit parallel operations within an iteration. These heuristics affect execution time only. All entry points read current memory on every call.

### Checked row reductions

The ARM64 compiler can also sum the results of short read-only searches over a live count of records. It accepts a signed count, a constant forward stride, an optional saturating reference check, and even searches of two through eight samples. The analysis recovers the control edges, displacements, original instruction costs and row expressions from the guest. Unsupported control flow, excess register demand or unresolved dependencies leave the earlier entries available.

Parallel sums of products with shared factors and adjacent weights use two NEON lanes. A remaining sum can use scalar arithmetic. For four adjacent binary64 fields, the emitter loads the first two together and uses two double-width scalar lanes for the tail. This avoids wide reloads across a recently updated scalar. ZIP transposes the two records. If the offset or register budget rules out the split loads, the compiler uses the wider transpose. A separate reference tag is loaded independently. A comparison-only multiplication may use either local factor as a scalar lane. Each unrolled guard has a direct continuation that reuses the live products and sum. A combined rejection mask controls continuation. The first lane takes priority for refunds even when both lanes reject. The final pair uses the masks to select the guest result and compute the adaptive score and refund without a lane branch. The continuations share a PC-relative literal pool. No fused multiply-add or reassociation is used.

The named and prepared paths check the current extent and fuel before entering the row loop. When `scope.uses_row_limits()` is true, a bound call checks the live count against the tighter of the memory and fuel limits precomputed at bind time. Both entries read current inputs and refund unexecuted guest instructions at every early exit. A failed proof retries the original metered entry before any guest effects. For example, a budget below the worst case can still cover a successful early return.

When space permits, a scoped entry omits the adaptation score used for scheduling named calls. Both loops retain fuel accounting, ordered early exits and the same retry path semantics. The shared entry remains available when a second loop would exceed the 8 KiB per-reduction code budget or the remaining module budget. A failed lowering publishes no partial entry.

## Verification

`vm.jit_leaf_calls` counts successful alternate calls, including `vm.jit_pair_calls`. Both are subsets of `vm.jit_calls`. A return to the ordinary compiled entry does not increment `vm.jit_fallback_calls`, which counts interpreter fallbacks. Test both named and prepared entry points and compare results, trap order, side effects and fuel with an interpreter instance.

The native JIT, sign, metering and row suites run as part of `bash tools/flint.sh test unit`. The row suite builds an independent scoring guest with different strides, output values and checked or unchecked reductions. It also checks batch early stops, traps, retries, exact per-call fuel, live inputs, aggregate counters and recovery. To run the targeted suites directly from the repository root, use the following commands on a supported host with the project toolchain installed.

```bash
mkdir -p build
for suite in test_arm64_sign test_wasm_jit_metering test_wasm_jit_rows test_flint_v6_wasm_jit
do
    pixi run mojo build "tests/$suite.mojo" -I src -I tests -O3 --fp-mode contract=off --Werror -o "build/$suite"
    "build/$suite"
done
```

The last executable includes a wall-clock speed threshold for recursion and an integer sum. Record the CPU and rerun on a fixed core when comparing timings on heterogeneous systems.
