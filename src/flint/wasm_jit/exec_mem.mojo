"""Pure-Mojo 1.2 W^X Executable Memory & Native JIT Dispatch (`flint.wasm_jit.exec_mem`).

Strictly enforces W^X:
  1. Allocates anonymous pages `PROT_READ | PROT_WRITE` (`mmap` on POSIX / `VirtualAlloc` on Windows).
  2. Copies emitted machine code bytes while writable.
  3. Transitions pages to `PROT_READ | PROT_EXEC` (`mprotect` / `VirtualProtect`) and flushes I-cache
     (`__clear_cache` on ARM64 Linux, `sys_icache_invalidate` on macOS).
  4. Never holds writable+executable permissions simultaneously on Linux/Windows; RAII releases pages in `__deinit__`.
"""
from std.collections import List
from std.ffi import external_call
from std.memory import Pointer
from std.sys.defines import is_defined
from std.sys.info import CompilationTarget
from flint.wasm_jit.types import WasmJitCtx, JIT_MAX_CALL_DEPTH, JIT_VSTACK_SLOTS


comptime JitEntryFn = def(Int) thin abi("C") -> UInt32

# Linux / POSIX / Windows virtual memory constants
comptime _PROT_READ: Int32 = 1
comptime _PROT_WRITE: Int32 = 2
comptime _PROT_EXEC: Int32 = 4
comptime _MAP_PRIVATE_ANON_LINUX: Int32 = 0x22         # MAP_PRIVATE (0x02) | MAP_ANONYMOUS (0x20)
comptime _MAP_PRIVATE_ANON_MACOS_STRICT: Int32 = 0x1002  # MAP_PRIVATE (0x02) | MAP_ANON (0x1000)
comptime _MAP_PRIVATE_ANON_MACOS_JIT: Int32 = 0x1802     # MAP_PRIVATE (0x02) | MAP_ANON (0x1000) | MAP_JIT (0x0800)
comptime _SC_PAGESIZE_LINUX: Int32 = 30
comptime _SC_PAGESIZE_MACOS: Int32 = 29
comptime _WIN_MEM_COMMIT_RESERVE: UInt32 = 0x3000
comptime _WIN_MEM_RELEASE: UInt32 = 0x8000
comptime _WIN_PAGE_READWRITE: UInt32 = 0x04
comptime _WIN_PAGE_EXECUTE_READ: UInt32 = 0x20
comptime _JIT_IS_WINDOWS: Bool = (
    is_defined["FLINT_TARGET_WINDOWS"]()
    and (not CompilationTarget.is_linux())
    and (not CompilationTarget.is_macos())
)


def _os_page_size() -> Int:
    """Queries the active OS virtual memory page size (`sysconf(_SC_PAGESIZE)` on POSIX, 4096 fallback)."""
    comptime if CompilationTarget.is_linux():
        var ps = Int(external_call["sysconf", Int64](_SC_PAGESIZE_LINUX))
        return ps if ps >= 4096 else 4096
    elif CompilationTarget.is_macos():
        var ps = Int(external_call["sysconf", Int64](_SC_PAGESIZE_MACOS))
        return ps if ps >= 4096 else 4096
    else:
        return 4096


def current_jit_arch() -> String:
    """Returns the native host JIT backend name: `'aarch64'`, `'x86_64'`, or `'none'`."""
    comptime if CompilationTarget.is_x86():
        return "x86_64"
    elif CompilationTarget.has_neon():
        return "aarch64"
    else:
        return "none"


def wasm_jit_host_supported() -> Bool:
    """Returns True when the current compilation target supports live native W^X JIT execution
    (Linux/macOS AAPCS64 & System V AMD64, plus Windows x64 Microsoft x64 ABI)."""
    comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
        comptime if CompilationTarget.has_neon() or CompilationTarget.is_x86():
            return True
    elif _JIT_IS_WINDOWS:
        comptime if CompilationTarget.is_x86():
            return True
    return False


def is_win64_jit_target() -> Bool:
    """Returns True iff the active compilation target uses the Windows x64 (Win64) calling convention."""
    comptime if _JIT_IS_WINDOWS and CompilationTarget.is_x86():
        return True
    return False


def _cast_jit_entry(addr: Int) -> JitEntryFn:
    var slot = addr
    return Pointer(to=slot).unsafe_bitcast[JitEntryFn]()[unsafe_offset=0]


struct WasmJitExecMemory(Movable):
    """Non-Copyable RAII W^X executable code region (`mmap`/`VirtualAlloc` RW -> copy -> RX -> I-cache flush)."""
    var base_addr: Int
    var mapped_bytes: Int
    var code_bytes: Int
    var executable: Bool

    def __init__(out self):
        self.base_addr = 0
        self.mapped_bytes = 0
        self.code_bytes = 0
        self.executable = False

    def __deinit__(deinit self):
        if self.base_addr != 0 and self.mapped_bytes > 0:
            comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
                _ = external_call["munmap", Int32](self.base_addr, Int64(self.mapped_bytes))
            elif _JIT_IS_WINDOWS:
                _ = external_call["VirtualFree", Int32](self.base_addr, Int64(0), _WIN_MEM_RELEASE)

    def release(mut self):
        if self.base_addr != 0 and self.mapped_bytes > 0:
            comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
                _ = external_call["munmap", Int32](self.base_addr, Int64(self.mapped_bytes))
            elif _JIT_IS_WINDOWS:
                _ = external_call["VirtualFree", Int32](self.base_addr, Int64(0), _WIN_MEM_RELEASE)
        self.base_addr = 0
        self.mapped_bytes = 0
        self.code_bytes = 0
        self.executable = False

    def map_and_seal(mut self, code: List[UInt8]) -> Bool:
        """Maps anonymous RW memory, copies `code`, seals strictly to RX (`mprotect`/`VirtualProtect`), and flushes I-cache."""
        self.release()
        var n = len(code)
        if n <= 0:
            return False
        var page_size = _os_page_size()
        var map_len = ((n + page_size - 1) // page_size) * page_size
        comptime if CompilationTarget.is_linux():
            # On Cortex-X925, recycling a just-unmapped code address can
            # slow even a warmed loop for the lifetime of the new mapping.
            # Give each module a fresh, ASLR-randomized, non-fixed hint.
            # Linux retains placement control on collisions or smaller VA
            # layouts. Default to normal placement if entropy is unavailable.
            var hint = Int(0)
            comptime if CompilationTarget.has_neon():
                var bits = Int(0)
                if external_call["getrandom", Int](Int(Pointer(to=bits)), Int(8), UInt32(1)) == 8:
                    hint = (bits & 0x0000_3FFF_FFFF_0000) | 0x0000_4000_0000_0000
            var addr = external_call["mmap", Int](
                hint,
                Int64(map_len),
                _PROT_READ | _PROT_WRITE,
                _MAP_PRIVATE_ANON_LINUX,
                Int32(-1),
                Int64(0),
            )
            if addr == 0 or addr == -1:
                return False
            var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=addr)
            for i in range(n):
                dst[unsafe_offset=i] = code[i]
            var rc = external_call["mprotect", Int32](
                addr, Int64(map_len), _PROT_READ | _PROT_EXEC
            )
            if rc != 0:
                _ = external_call["munmap", Int32](addr, Int64(map_len))
                return False
            comptime if CompilationTarget.has_neon():
                external_call["__clear_cache", NoneType](addr, addr + n)
            self.base_addr = addr
            self.mapped_bytes = map_len
            self.code_bytes = n
            self.executable = True
            return True
        elif CompilationTarget.is_macos():
            comptime if CompilationTarget.has_neon():
                # Apple Silicon hardware-enforced MAP_JIT W^X thread toggle
                var addr = external_call["mmap", Int](
                    Int(0),
                    Int64(map_len),
                    _PROT_READ | _PROT_WRITE | _PROT_EXEC,
                    _MAP_PRIVATE_ANON_MACOS_JIT,
                    Int32(-1),
                    Int64(0),
                )
                if addr == 0 or addr == -1:
                    return False
                external_call["pthread_jit_write_protect_np", NoneType](Int32(0))
                var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=addr)
                for i in range(n):
                    dst[unsafe_offset=i] = code[i]
                external_call["pthread_jit_write_protect_np", NoneType](Int32(1))
                external_call["sys_icache_invalidate", NoneType](addr, Int64(n))
                self.base_addr = addr
                self.mapped_bytes = map_len
                self.code_bytes = n
                self.executable = True
                return True
            else:
                # macOS Intel: strict W^X (mmap RW -> copy -> mprotect RX; never permanent RWX!)
                var addr = external_call["mmap", Int](
                    Int(0),
                    Int64(map_len),
                    _PROT_READ | _PROT_WRITE,
                    _MAP_PRIVATE_ANON_MACOS_STRICT,
                    Int32(-1),
                    Int64(0),
                )
                if addr == 0 or addr == -1:
                    return False
                var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=addr)
                for i in range(n):
                    dst[unsafe_offset=i] = code[i]
                var rc = external_call["mprotect", Int32](
                    addr, Int64(map_len), _PROT_READ | _PROT_EXEC
                )
                if rc != 0:
                    _ = external_call["munmap", Int32](addr, Int64(map_len))
                    return False
                self.base_addr = addr
                self.mapped_bytes = map_len
                self.code_bytes = n
                self.executable = True
                return True
        elif _JIT_IS_WINDOWS:
            var addr = external_call["VirtualAlloc", Int](
                Int(0),
                Int64(map_len),
                _WIN_MEM_COMMIT_RESERVE,
                _WIN_PAGE_READWRITE,
            )
            if addr == 0:
                return False
            var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=addr)
            for i in range(n):
                dst[unsafe_offset=i] = code[i]
            var old_prot: UInt32 = 0
            var ok = external_call["VirtualProtect", Int32](
                addr,
                Int64(map_len),
                _WIN_PAGE_EXECUTE_READ,
                Pointer(to=old_prot),
            )
            if ok == 0:
                _ = external_call["VirtualFree", Int32](addr, Int64(0), _WIN_MEM_RELEASE)
                return False
            _ = external_call["FlushInstructionCache", Int32](Int(-1), addr, Int64(n))
            self.base_addr = addr
            self.mapped_bytes = map_len
            self.code_bytes = n
            self.executable = True
            return True
        else:
            return False

    def entry_address(self, byte_offset: Int) -> Int:
        if not self.executable or self.base_addr == 0 or byte_offset < 0 or byte_offset >= self.code_bytes:
            return 0
        return self.base_addr + byte_offset

    def invoke(self, entry_byte_offset: Int, ctx_addr: Int) -> UInt32:
        """Invokes the sealed JIT entry trampoline at `entry_byte_offset` with `ctx_addr`."""
        var addr = self.entry_address(entry_byte_offset)
        if addr == 0:
            return UInt32(4)  # WASM_TRAP_INVALID_OP
        var fn_ptr = _cast_jit_entry(addr)
        return fn_ptr(ctx_addr)


@fieldwise_init
struct RowLimits(Copyable, ImplicitlyCopyable, Movable):
    """Validated entry and maximum affine extent and fuel for a row reduction."""
    var function: Int
    var offset: Int
    var header_end: Int
    var row_base: Int
    var stride: Int
    var fixed: Int
    var per_row: Int

    def max_rows(self, size: Int, fuel: Int) -> Int:
        if size < self.header_end or size < self.row_base or fuel < self.fixed:
            return -1
        return min((min(size, 0xFFFF_FFFF) - self.row_base) // self.stride,
                   (fuel - self.fixed) // self.per_row)


struct JitStackBudget(Copyable, Movable):
    """Upper bound on the stack live across all nested guest calls.

    The prologue checks the whole activation before charging any fuel. If that
    could fail, use the interpreter from the start so it charges every push
    up to the true limit. Tail transfers do not retain the outgoing frame.
    """
    var retained: Int
    var activation: Int

    def __init__(out self):
        self.retained = 0
        self.activation = 0

    def account(mut self, retained: Int, params: Int, depth: Int):
        self.retained = max(self.retained, retained)
        self.activation = max(self.activation, params + depth + 4)

    def fits(self) -> Bool:
        return self.retained * (JIT_MAX_CALL_DEPTH - 1) + self.activation <= JIT_VSTACK_SLOTS


struct WasmJitCompiledModule(Copyable, Movable):
    """Compiled native Wasm module artifact holding emitted machine bytes, per-function entry offsets,
    and a copy-safe lazy W^X executable mapping (copies re-seal cleanly without ever double-unmapping)."""
    var arch: String
    var win64_abi: Bool
    var valid: Bool
    var code_bytes: List[UInt8]
    var trampoline_offset: Int          # Byte offset of `jit_invoke_export(ctx)` dispatcher
    var func_entry_offsets: List[Int]   # Byte offset per defined function (-1 = fallback to interpreter)
    # Optional read-only ARM64 entries. Normal function offsets are never
    # redirected, including for calls from compiled Wasm.
    var leaf_offsets: List[Int]
    var pair_offsets: List[Int]
    var pair_cooldown: List[UInt8]
    var row_limits: List[RowLimits]
    var stack_budget: JitStackBudget
    var compiled_func_count: Int
    var fallback_func_count: Int
    var canonical_func_types: List[Int64]
    var _exec_addr: Int
    var _exec_mapped_len: Int

    def __init__(out self, arch: String = "none", win64_abi: Bool = False):
        self.arch = arch
        self.win64_abi = win64_abi
        self.valid = False
        self.code_bytes = List[UInt8]()
        self.trampoline_offset = -1
        self.func_entry_offsets = List[Int]()
        self.leaf_offsets = List[Int]()
        self.pair_offsets = List[Int]()
        self.pair_cooldown = List[UInt8]()
        self.row_limits = List[RowLimits]()
        self.stack_budget = JitStackBudget()
        self.compiled_func_count = 0
        self.fallback_func_count = 0
        self.canonical_func_types = List[Int64]()
        self._exec_addr = 0
        self._exec_mapped_len = 0

    def __init__(out self, *, copy: Self):
        # Never alias raw mmap addresses across copies (prevents double-munmap!).
        # Copies lazily re-map executable memory on first `ensure_mapped()`.
        self.arch = copy.arch
        self.win64_abi = copy.win64_abi
        self.valid = copy.valid
        self.code_bytes = copy.code_bytes.copy()
        self.trampoline_offset = copy.trampoline_offset
        self.func_entry_offsets = copy.func_entry_offsets.copy()
        self.leaf_offsets = copy.leaf_offsets.copy()
        self.pair_offsets = copy.pair_offsets.copy()
        self.pair_cooldown = List[UInt8](length=len(self.pair_offsets), fill=0)
        self.row_limits = copy.row_limits.copy()
        self.stack_budget = copy.stack_budget.copy()
        self.compiled_func_count = copy.compiled_func_count
        self.fallback_func_count = copy.fallback_func_count
        self.canonical_func_types = copy.canonical_func_types.copy()
        self._exec_addr = 0
        self._exec_mapped_len = 0

    def __deinit__(deinit self):
        if self._exec_addr != 0 and self._exec_mapped_len > 0:
            comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
                _ = external_call["munmap", Int32](self._exec_addr, Int64(self._exec_mapped_len))
            elif _JIT_IS_WINDOWS:
                _ = external_call["VirtualFree", Int32](self._exec_addr, Int64(0), _WIN_MEM_RELEASE)

    def release_exec(mut self):
        if self._exec_addr != 0 and self._exec_mapped_len > 0:
            comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
                _ = external_call["munmap", Int32](self._exec_addr, Int64(self._exec_mapped_len))
            elif _JIT_IS_WINDOWS:
                _ = external_call["VirtualFree", Int32](self._exec_addr, Int64(0), _WIN_MEM_RELEASE)
        self._exec_addr = 0
        self._exec_mapped_len = 0

    def ensure_mapped(mut self) -> Bool:
        if self._exec_addr != 0:
            return True
        if (
            not self.valid
            or not self.stack_budget.fits()
            or len(self.code_bytes) == 0
            or self.arch != current_jit_arch()
            or self.win64_abi != is_win64_jit_target()
        ):
            return False
        var em = WasmJitExecMemory()
        if not em.map_and_seal(self.code_bytes):
            return False
        self._exec_addr = em.base_addr
        self._exec_mapped_len = em.mapped_bytes
        # Transfer ownership out of `em` so `em.__del__` does not unmap it
        em.base_addr = 0
        em.mapped_bytes = 0
        return True

    def is_func_compiled(self, local_func_idx: Int) -> Bool:
        return (
            self.valid
            and local_func_idx >= 0
            and local_func_idx < len(self.func_entry_offsets)
            and self.func_entry_offsets[local_func_idx] >= 0
        )

    def func_runtime_addr(self, local_func_idx: Int) -> Int:
        if self._exec_addr == 0 or not self.is_func_compiled(local_func_idx):
            return 0
        return self._exec_addr + self.func_entry_offsets[local_func_idx]

    def invoke_trampoline(mut self, target_local_func_idx: Int, mut ctx: WasmJitCtx) -> UInt32:
        """Invokes compiled function `target_local_func_idx` via the ABI trampoline, passing
        `ctx` as a typed mutable C-ABI pointer so LLVM tracks all writes to `ctx` at `-O3`."""
        if not self.ensure_mapped():
            return UInt32(4)
        if not self.is_func_compiled(target_local_func_idx) or self.trampoline_offset < 0:
            return UInt32(4)
        comptime TrampolineFn = def(Pointer[WasmJitCtx, MutAnyOrigin], Int) thin abi("C") -> UInt32
        var slot = self._exec_addr + self.trampoline_offset
        var fn_ptr = Pointer(to=slot).unsafe_bitcast[TrampolineFn]()[unsafe_offset=0]
        var ctx_ptr = Pointer(to=ctx).unsafe_origin_cast[MutAnyOrigin]()
        return fn_ptr(ctx_ptr, self._exec_addr + self.func_entry_offsets[target_local_func_idx])
