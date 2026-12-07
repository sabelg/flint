"""Capability-Gated, Fuel-Metered Deterministic Modding Sandbox VM (`flint.app.mod_sandbox`).

Enables safe user-generated content (UGC) gameplay scripts without native `.so` memory access:
  - Explicit capability bitmask (`MOD_CAP_READ_STATE`, `MOD_CAP_EMIT_EVENT`,
    `MOD_CAP_SPAWN_ENTITY`, `MOD_CAP_UI_OVERLAY`) checked on every `HOST_CALL`.
  - Strict instruction fuel budget (`fuel_limit`) preventing infinite loops from freezing frames.
  - Deterministic 16-register Float64 VM (`OP_LOAD_K`, `OP_ADD`, `OP_SUB`, `OP_MUL`, `OP_DIV`,
    `OP_LT`, `OP_JMP`, `OP_JMP_IF`, `OP_HOST_CALL`, `OP_HALT`) with zero raw pointers or FFI.
"""
from std.collections import List
from std.math import isfinite, max, min

comptime MOD_CAP_NONE: UInt32 = 0
comptime MOD_CAP_READ_STATE: UInt32 = 1 << 0
comptime MOD_CAP_EMIT_EVENT: UInt32 = 1 << 1
comptime MOD_CAP_SPAWN_ENTITY: UInt32 = 1 << 2
comptime MOD_CAP_UI_OVERLAY: UInt32 = 1 << 3
comptime MOD_CAP_ALL: UInt32 = (
    MOD_CAP_READ_STATE
    | MOD_CAP_EMIT_EVENT
    | MOD_CAP_SPAWN_ENTITY
    | MOD_CAP_UI_OVERLAY
)

comptime MOD_NUM_REGS: Int = 16
comptime MOD_MAX_FUEL_LIMIT: Int = 1_000_000
comptime MOD_MAX_CODE_LEN: Int = 16384
comptime MOD_MAX_CONSTS: Int = 4096
comptime MOD_MAX_EVENTS: Int = 1024
comptime MOD_MAX_SPAWNS: Int = 256

comptime OP_HALT: UInt8 = 0
comptime OP_LOAD_K: UInt8 = 1     # r[a] = consts[b]
comptime OP_ADD: UInt8 = 2        # r[a] = r[b] + r[c]
comptime OP_SUB: UInt8 = 3        # r[a] = r[b] - r[c]
comptime OP_MUL: UInt8 = 4        # r[a] = r[b] * r[c]
comptime OP_DIV: UInt8 = 5        # r[a] = r[b] / r[c] (trap on 0)
comptime OP_LT: UInt8 = 6         # r[a] = 1.0 if r[b] < r[c] else 0.0
comptime OP_JMP: UInt8 = 7        # pc = b
comptime OP_JMP_IF: UInt8 = 8     # if r[a] != 0.0: pc = b
comptime OP_HOST_CALL: UInt8 = 9  # r[a] = host_call(host_id=b, arg=r[c])

comptime TRAP_NONE: Int = 0
comptime TRAP_OUT_OF_FUEL: Int = 1
comptime TRAP_CAPABILITY_DENIED: Int = 2
comptime TRAP_DIV_BY_ZERO: Int = 3
comptime TRAP_INVALID_OP: Int = 4
comptime TRAP_BOUNDS: Int = 5

comptime HOST_FN_GET_TIME: Int = 0      # requires MOD_CAP_READ_STATE
comptime HOST_FN_EMIT_EVENT: Int = 1    # requires MOD_CAP_EMIT_EVENT
comptime HOST_FN_SPAWN_PREFAB: Int = 2  # requires MOD_CAP_SPAWN_ENTITY


@fieldwise_init
struct ModInstr(Copyable, ImplicitlyCopyable, Movable):
    var op: UInt8
    var a: UInt8
    var b: Int16
    var c: UInt8


struct ModManifest(Copyable, Movable):
    var mod_id: String
    var version: String
    var granted_caps: UInt32
    var fuel_limit: Int
    var max_events: Int
    var max_spawns: Int

    def __init__(
        out self,
        mod_id: String = "mod",
        version: String = "0.1.0",
        granted_caps: UInt32 = MOD_CAP_READ_STATE,
        fuel_limit: Int = 10000,
        max_events: Int = MOD_MAX_EVENTS,
        max_spawns: Int = MOD_MAX_SPAWNS,
    ):
        self.mod_id = mod_id
        self.version = version
        self.granted_caps = granted_caps & MOD_CAP_ALL
        self.fuel_limit = min(max(1, fuel_limit), MOD_MAX_FUEL_LIMIT)
        self.max_events = min(max(0, max_events), MOD_MAX_EVENTS)
        self.max_spawns = min(max(0, max_spawns), MOD_MAX_SPAWNS)

    def __init__(out self, *, copy: Self):
        self.mod_id = copy.mod_id
        self.version = copy.version
        self.granted_caps = copy.granted_caps
        self.fuel_limit = copy.fuel_limit
        self.max_events = copy.max_events
        self.max_spawns = copy.max_spawns


struct ModProgram(Copyable, Movable):
    var code: List[ModInstr]
    var consts: List[Float64]

    def __init__(out self):
        self.code = List[ModInstr]()
        self.consts = List[Float64]()

    def __init__(out self, *, copy: Self):
        self.code = copy.code.copy()
        self.consts = copy.consts.copy()

    def add_const(mut self, val: Float64) -> Int16:
        if len(self.consts) >= MOD_MAX_CONSTS:
            return Int16(-1)
        var idx = len(self.consts)
        self.consts.append(val)
        return Int16(idx)

    def emit(mut self, op: UInt8, a: Int = 0, b: Int = 0, c: Int = 0):
        if len(self.code) >= MOD_MAX_CODE_LEN:
            return
        var enc_a = UInt8(a) if (a >= 0 and a <= 255) else UInt8(255)
        var enc_b = Int16(b) if (b >= -32768 and b <= 32767) else Int16(-1)
        var enc_c = UInt8(c) if (c >= 0 and c <= 255) else UInt8(255)
        self.code.append(ModInstr(op, enc_a, enc_b, enc_c))


struct ModSandboxVm(Copyable, Movable):
    """Sandboxed 16-register bytecode VM enforcing capability masks and per-tick fuel limits."""
    var manifest: ModManifest
    var regs: List[Float64]
    var host_time_sec: Float64
    var emitted_events: List[Float64]
    var spawned_prefabs: List[Int]
    var last_trap: Int
    var last_fuel_used: Int

    def __init__(out self, var manifest: ModManifest = ModManifest()):
        self.manifest = manifest^
        self.regs = List[Float64](length=MOD_NUM_REGS, fill=0.0)
        self.host_time_sec = 0.0
        self.emitted_events = List[Float64]()
        self.spawned_prefabs = List[Int]()
        self.last_trap = TRAP_NONE
        self.last_fuel_used = 0

    def __init__(out self, *, copy: Self):
        self.manifest = copy.manifest.copy()
        self.regs = copy.regs.copy()
        self.host_time_sec = copy.host_time_sec
        self.emitted_events = copy.emitted_events.copy()
        self.spawned_prefabs = copy.spawned_prefabs.copy()
        self.last_trap = copy.last_trap
        self.last_fuel_used = copy.last_fuel_used

    def _required_cap(self, host_fn: Int) -> UInt32:
        if host_fn == HOST_FN_GET_TIME:
            return MOD_CAP_READ_STATE
        if host_fn == HOST_FN_EMIT_EVENT:
            return MOD_CAP_EMIT_EVENT
        if host_fn == HOST_FN_SPAWN_PREFAB:
            return MOD_CAP_SPAWN_ENTITY
        return UInt32(0xFFFFFFFF)

    def run(mut self, prog: ModProgram) -> Int:
        """Executes `prog` under capability + fuel isolation; returns `TRAP_NONE` on clean `OP_HALT`."""
        self.last_trap = TRAP_NONE
        self.last_fuel_used = 0
        var n_code = len(prog.code)
        var n_consts = len(prog.consts)
        if len(self.regs) != MOD_NUM_REGS or n_code > MOD_MAX_CODE_LEN or n_consts > MOD_MAX_CONSTS:
            self.last_trap = TRAP_BOUNDS
            return self.last_trap

        var pc = 0
        var fuel = min(max(0, self.manifest.fuel_limit), MOD_MAX_FUEL_LIMIT)
        var granted_caps = self.manifest.granted_caps & MOD_CAP_ALL
        var max_events = min(max(0, self.manifest.max_events), MOD_MAX_EVENTS)
        var max_spawns = min(max(0, self.manifest.max_spawns), MOD_MAX_SPAWNS)

        while pc >= 0 and pc < n_code:
            if fuel <= 0:
                self.last_trap = TRAP_OUT_OF_FUEL
                return self.last_trap
            fuel -= 1
            self.last_fuel_used += 1

            var ins = prog.code[pc]
            var a = Int(ins.a)
            var b = Int(ins.b)
            var c = Int(ins.c)
            pc += 1

            if ins.op == OP_HALT:
                return TRAP_NONE
            elif ins.op == OP_LOAD_K:
                if a >= MOD_NUM_REGS or b < 0 or b >= n_consts:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                self.regs[a] = prog.consts[b]
            elif ins.op == OP_ADD:
                if a >= MOD_NUM_REGS or b < 0 or b >= MOD_NUM_REGS or c >= MOD_NUM_REGS:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                self.regs[a] = self.regs[b] + self.regs[c]
            elif ins.op == OP_SUB:
                if a >= MOD_NUM_REGS or b < 0 or b >= MOD_NUM_REGS or c >= MOD_NUM_REGS:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                self.regs[a] = self.regs[b] - self.regs[c]
            elif ins.op == OP_MUL:
                if a >= MOD_NUM_REGS or b < 0 or b >= MOD_NUM_REGS or c >= MOD_NUM_REGS:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                self.regs[a] = self.regs[b] * self.regs[c]
            elif ins.op == OP_DIV:
                if a >= MOD_NUM_REGS or b < 0 or b >= MOD_NUM_REGS or c >= MOD_NUM_REGS:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                if self.regs[c] == 0.0:
                    self.last_trap = TRAP_DIV_BY_ZERO
                    return self.last_trap
                self.regs[a] = self.regs[b] / self.regs[c]
            elif ins.op == OP_LT:
                if a >= MOD_NUM_REGS or b < 0 or b >= MOD_NUM_REGS or c >= MOD_NUM_REGS:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                self.regs[a] = 1.0 if self.regs[b] < self.regs[c] else 0.0
            elif ins.op == OP_JMP:
                if b < 0 or b >= n_code:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                pc = b
            elif ins.op == OP_JMP_IF:
                if a >= MOD_NUM_REGS or b < 0 or b >= n_code:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                if self.regs[a] != 0.0 and isfinite(self.regs[a]):
                    pc = b
            elif ins.op == OP_HOST_CALL:
                if a >= MOD_NUM_REGS or c >= MOD_NUM_REGS:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                var req = self._required_cap(b)
                if req == UInt32(0xFFFFFFFF) or (granted_caps & req) != req:
                    self.last_trap = TRAP_CAPABILITY_DENIED
                    return self.last_trap
                if b == HOST_FN_GET_TIME:
                    self.regs[a] = self.host_time_sec
                elif b == HOST_FN_EMIT_EVENT:
                    if len(self.emitted_events) >= max_events:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var ev = self.regs[c]
                    if not isfinite(ev):
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    self.emitted_events.append(ev)
                    self.regs[a] = Float64(len(self.emitted_events))
                elif b == HOST_FN_SPAWN_PREFAB:
                    if len(self.spawned_prefabs) >= max_spawns:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var raw_id = self.regs[c]
                    if not isfinite(raw_id) or raw_id < 0.0 or raw_id > Float64(0x7FFFFFFF):
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    self.spawned_prefabs.append(Int(raw_id))
                    self.regs[a] = Float64(len(self.spawned_prefabs))
                else:
                    self.last_trap = TRAP_CAPABILITY_DENIED
                    return self.last_trap
            else:
                self.last_trap = TRAP_INVALID_OP
                return self.last_trap

        return TRAP_NONE
