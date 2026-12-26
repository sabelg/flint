# Flint Mod Authoring SDK (`flint mod`)

Flint Engine executes user-generated mods inside **`ModSandboxVm`** (`src/flint/app/mod_sandbox.mojo`), a capability-gated, fuel-metered **WebAssembly 2.0** sandbox accelerated by Flint's **100% Pure-Mojo ARM64 & x86_64 W^X Native JIT** (`src/flint/wasm_jit/`, architecture inspired by `cleverlang/clever-wasm`, Apache-2.0 with LLVM Exceptions).

Mods can be authored in **WebAssembly Text (WAT)**, **Rust (`wasm32-unknown-unknown`)**, **C/Clang**, **Zig**, or **AssemblyScript** — anything that emits standard Wasm 2.0 `.wasm` bytecode.

---

## 1. Scaffold a New Mod Project

```bash
flint mod new ../my-gravity-mod
cd ../my-gravity-mod
```

(Equivalent to `flint new ../my-gravity-mod --template mod-wasm`.)

This creates a ready-to-inspect, ready-to-sign workspace:

```text
my-gravity-mod/
├── flint.toml           # Flint project metadata
├── flint_mod.toml       # Mod manifest (ID, version, capabilities, fuel/memory quotas, signature)
├── src/mod.wat          # WebAssembly Text (WAT) starter importing Flint host ABI
├── rust/
│   ├── Cargo.toml       # Zero-dep `#![no_std]` cdylib crate for `wasm32-unknown-unknown`
│   └── src/lib.rs       # Rust starter implementing `on_init` & `on_tick`
├── tools/build_mod.sh   # Compiles `src/mod.wat` (wat2wasm) or `rust/` (cargo) -> `build/mod.wasm`
└── build/mod.wasm       # Pre-assembled valid starter Wasm 2.0 binary
```

---

## 2. Manifest Format (`flint_mod.toml`)

```toml
[mod]
mod_id = "com.flint.my-gravity-mod"
version = "0.1.0"
capabilities = ["ecs_read", "events", "log"]
fuel_limit = 50000
max_events = 64
max_spawns = 16
max_memory_pages = 4
wasm_path = "build/mod.wasm"
signature = ""
```

### Capability Bitmasks

Every host import checks its required capability bit on every call. Missing capabilities trap immediately with `TRAP_CAPABILITY_DENIED` (`2`):

| Capability Name | Bitmask | Permitted Host Imports |
| :--- | :--- | :--- |
| `ecs_read` | `0x01` (`MOD_CAP_ECS_READ`) | `flint_get_time`, `flint_ecs_entity_count`, `flint_ecs_entity_handle`, `flint_ecs_read_f32`, `flint_ecs_read_i32` |
| `events` | `0x02` (`MOD_CAP_EVENTS`) | `flint_emit_event` |
| `ecs_write` | `0x04` (`MOD_CAP_ECS_WRITE`) | `flint_ecs_write_f32`, `flint_ecs_write_i32`, `flint_ecs_spawn`, `flint_ecs_despawn` |
| `ui` | `0x08` (`MOD_CAP_UI`) | `flint_ui_draw_label` |
| `log` | `0x10` (`MOD_CAP_LOG`) | `flint_log` |

### Hard Sandbox Quotas

- **Fuel (`fuel_limit`):** Metered per loop/call edge in both the interpreter and native W^X JIT (hard cap `10,000,000`). Exhaustion traps with `TRAP_OUT_OF_FUEL` (`1`).
- **Linear memory (`max_memory_pages`):** 64 KiB per page, hard ceiling `64` pages (4 MiB). All JIT loads/stores use 64-bit widened bounds checks (`u64(base) + u64(offset) + width <= mem_size`) to prevent 32-bit wraparound attacks (`TRAP_MEMORY_OOB` = `6`).
- **Call stack depth:** Hard cap `64` nested frames (`TRAP_STACK_OVERFLOW` = `7`).

---

## 3. Flint Host ABI Reference (`"env"` Module)

All host functions are imported from module `"env"` with exact Wasm signatures validated at `WasmModule.parse` time:

| Import Name | Wasm Signature | Required Cap | Description |
| :--- | :--- | :--- | :--- |
| `flint_get_time` | `() -> f64` | `ecs_read` | Current simulation time in seconds |
| `flint_ecs_entity_count` | `() -> i32` | `ecs_read` | Count of active entities bound to the host `World` |
| `flint_ecs_entity_handle` | `(idx: i32) -> i32` | `ecs_read` | Returns opaque 1-based entity handle at dense index `idx` (`0` if OOB) |
| `flint_ecs_read_f32` | `(handle: i32, comp_slot: i32, field_off: i32) -> f32` | `ecs_read` | Bounds- & `PodComponentSchema`-checked `Float32` component read |
| `flint_ecs_write_f32` | `(handle: i32, comp_slot: i32, field_off: i32, val: f32) -> i32` | `ecs_write` | Bounds- & `PodComponentSchema`-checked `Float32` component write |
| `flint_ecs_read_i32` | `(handle: i32, comp_slot: i32, field_off: i32) -> i32` | `ecs_read` | Bounds- & `PodComponentSchema`-checked `Int32` component read |
| `flint_ecs_write_i32` | `(handle: i32, comp_slot: i32, field_off: i32, val: i32) -> i32` | `ecs_write` | Bounds- & `PodComponentSchema`-checked `Int32` component write |
| `flint_ecs_spawn` | `() -> i32` | `ecs_write` | Spawns an entity (bounded by `max_spawns`) and returns its handle |
| `flint_ecs_despawn` | `(handle: i32) -> i32` | `ecs_write` | Despawns the entity referenced by `handle` |
| `flint_emit_event` | `(event_id: i32, payload: f64) -> i32` | `events` | Appends a typed mod event (bounded by `max_events`) |
| `flint_ui_draw_label` | `(ptr: i32, len: i32, x: f32, y: f32) -> i32` | `ui` | Queues a UTF-8 HUD label from linear memory `[ptr, ptr+len)` |
| `flint_log` | `(ptr: i32, len: i32) -> i32` | `log` | Appends a UTF-8 log line from linear memory `[ptr, ptr+len)` |

> **Security invariant:** Mods never receive raw pointers to engine memory or ECS tables. Every entity reference is a generational handle validated on every call.

---

## 4. Build, Inspect, Sign & Verify

### Build from WAT or Rust

```bash
# Using wat2wasm (wabt) or Rust (`rustup target add wasm32-unknown-unknown`):
bash tools/build_mod.sh
```

### Inspect Exports, Imports & Required Capabilities

```bash
flint mod inspect flint_mod.toml
# Or inspect a raw .wasm or packed .flmod file directly:
flint mod inspect build/mod.wasm --json
```

### Sign & Pack into a `.flmod` Archive

Flint supports two signature schemes over the canonical `flmod.v2` payload (`flmod.v2|<mod_id>|<version>|<caps>|<fuel>|<max_events>|<max_spawns>|<max_mem_pages>|<wasm_len>|<wasm_sha256>`):

1. **RFC 8032 Ed25519 (recommended for publishing & player distribution):**

   ```bash
   # Generate a 32-byte (64 hex chars) private seed once and store it securely outside git:
   SEED="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"

   flint mod sign flint_mod.toml \
     --ed25519-seed-hex "$SEED" \
     --out build/my-gravity-mod.flmod \
     --update-manifest
   ```

   Record the printed `ed25519_public_key_hex` in your game's trusted publisher key list.

2. **FIPS 198-1 HMAC-SHA256 (convenient for local/CI workflows):**

   ```bash
   export FLINT_MOD_SECRET="replace-with-strong-secret"
   flint mod sign flint_mod.toml \
     --key-env FLINT_MOD_SECRET \
     --out build/my-gravity-mod.flmod \
     --update-manifest
   ```

### Verify Before Shipping

```bash
# Verify Ed25519-signed .flmod archive (checks signature, Wasm structure & capability policy):
flint mod verify build/my-gravity-mod.flmod --ed25519-pubkey-hex "<64-hex-pubkey>"

# Or verify HMAC-SHA256-signed .flmod archive:
flint mod verify build/my-gravity-mod.flmod --key-env FLINT_MOD_SECRET
```

`flint mod verify` fails closed (exit code `1`) if the archive is unsigned, tampered, malformed Wasm, or imports any `flint_*` host function whose capability is missing from `capabilities`.

---

## 5. Loading a Signed `.flmod` in Mojo (`ModSandboxVm`)

```mojo
from std.collections import List
from flint.app.mod_sandbox import (
    ModSandboxVm,
    TRAP_NONE,
    WasmVal,
    decode_flmod_package,
)
from flint.platform.os import read_bytes


def load_and_tick_mod(flmod_path: String, trusted_pub_hex: String) raises:
    var raw = read_bytes(flmod_path)
    var decoded = decode_flmod_package(raw)
    var vm = ModSandboxVm(decoded[0].copy())
    # Automatically compiles to W^X native ARM64/x86_64 machine code on Linux & macOS!
    vm.load_wasm(
        decoded[1],
        allow_unsigned=False,
        ed25519_public_key_hex=trusted_pub_hex,
    )
    var args = List[WasmVal]()
    args.append(WasmVal.i32(Int32(1)))
    var trap = vm.call_export("on_tick", args, call_fuel_cap=10_000)
    if trap != TRAP_NONE:
        raise Error("Mod trapped: " + vm.last_trap_msg)
```

---

## 6. Testing & Fuzzing Your Wasm Runtime

```bash
# Run the full Interpreter vs. Native ARM64/x86_64 W^X JIT differential suite:
pixi run mojo build tests/test_flint_v6_wasm_jit.mojo -I src -I tests -O3 --fp-mode contract=off --Werror -o build/flint-v6-wasm-jit-test
./build/flint-v6-wasm-jit-test

# Fuzz WasmModule.parse, ModSandboxVm & both ARM64/x86_64 JIT compilers:
flint fuzz --target wasm --iters 256
```

See [SECURITY.md](../SECURITY.md) for the complete `.flmod` trust policy and W^X JIT security model.
