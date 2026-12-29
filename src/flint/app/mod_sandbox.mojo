"""Capability-Gated, Fuel-Metered Sandboxed Pure-Mojo Wasm32 Mod Runtime (`flint.app.mod_sandbox`).

Provides production-hardened user-generated content (UGC) mod isolation in 100% Pure Mojo 1.2:
  - **Wasm32 MVP Binary Parser & Validator**: Parses standard `\\0asm\\x01\\0\\0\\0` modules
    (Type, Import, Function, Memory, Global, Export, Code, Data sections), validates LEB128
    encodings & control-flow nesting (`block`/`loop`/`if`/`else`/`end`/`br`/`br_if`/`br_table`/
    `call`/`return`), and enforces hard linear-memory page caps.
  - **Signed `.flmod` Manifest Verification**: FIPS 198-1 HMAC-SHA256 signature verification
    binding `mod_id`, `version`, capability bitmask, fuel quota, memory cap, and module hash.
  - **Capability Bitmasks**: `MOD_CAP_ECS_READ`, `MOD_CAP_ECS_WRITE`, `MOD_CAP_EVENTS`,
    `MOD_CAP_UI`, `MOD_CAP_LOG` checked on every host import invocation.
  - **Handle-Indexed ECS/Event/UI/Log Host Bridge**: Exposes opaque 1-based entity & component
    handles with strict byte-offset & POD bounds validation — never raw pointers!
  - **Fuel Metering & Memory Traps**: Per-instruction fuel quotas (`TRAP_OUT_OF_FUEL`) and
    overflow-safe bounds-checked linear memory (`TRAP_MEMORY_OOB`).
  - **Legacy Compatibility**: Retains `ModProgram` / `ModInstr` / `OP_*` / `ModSandboxVm.run(prog)`.
"""
from std.collections import Dict, List
from std.ffi import external_call
from std.math import abs, ceil, floor, isfinite, max, min, sqrt, trunc
from std.memory import Pointer
from flint.core.detmath import (
    f32_bits,
    f32_from_bits,
    f64_bits,
    f64_from_bits,
    is_nan,
    is_nan_f64,
    quiet_nan,
    quiet_nan_f64,
)
from flint.assets.cooker_v2 import sha256_bytes
from flint.core.schema import POD_FIELD_F32, POD_FIELD_INT, PodComponentSchema
from flint.assets.mcp_auth import ct_equal_hex, hmac_sha256_hex
from flint.ecs.world import Entity, NULL_ENTITY, STORAGE_SPARSE, World
from flint.net.kex import (
    ed25519_public_key as _kex_ed25519_public_key,
    ed25519_sign as _kex_ed25519_sign,
    ed25519_verify as _kex_ed25519_verify,
)
from flint.wasm_jit.types import JIT_MAX_CALL_DEPTH, OWN_WASM
from flint.wasm_jit import (
    JIT_BULK_OP_COPY,
    JIT_BULK_OP_FILL,
    JIT_MAX_RESULTS,
    JIT_VSTACK_SLOTS,
    WASM_TRAP_MEMORY_OOB,
    WASM_TRAP_NONE,
    WasmJitCompiledModule,
    WasmJitCtx,
    WasmJitFuncInput,
    WasmJitModuleInput,
    WasmJitTypeSig,
    jit_compile_native,
    wasm_jit_host_supported,
)

# ---------------------------------------------------------------------------
# Capabilities (with backward-compatible v5 aliases)
# ---------------------------------------------------------------------------

comptime MOD_CAP_NONE: UInt32 = 0
comptime MOD_CAP_ECS_READ: UInt32 = 1 << 0
comptime MOD_CAP_EVENTS: UInt32 = 1 << 1
comptime MOD_CAP_ECS_WRITE: UInt32 = 1 << 2
comptime MOD_CAP_UI: UInt32 = 1 << 3
comptime MOD_CAP_LOG: UInt32 = 1 << 4

# Legacy v5 aliases
comptime MOD_CAP_READ_STATE: UInt32 = MOD_CAP_ECS_READ
comptime MOD_CAP_EMIT_EVENT: UInt32 = MOD_CAP_EVENTS
comptime MOD_CAP_SPAWN_ENTITY: UInt32 = MOD_CAP_ECS_WRITE
comptime MOD_CAP_UI_OVERLAY: UInt32 = MOD_CAP_UI

comptime MOD_CAP_ALL: UInt32 = (
    MOD_CAP_ECS_READ
    | MOD_CAP_EVENTS
    | MOD_CAP_ECS_WRITE
    | MOD_CAP_UI
    | MOD_CAP_LOG
)

comptime MOD_NUM_REGS: Int = 16
# `-D FLINT_OWN_WASM=1` raises the fuel and memory caps for tools that run the developer's own code
# (`flint web run`). Never build a program that loads other people's mods with it.
comptime MOD_MAX_FUEL_LIMIT: Int = 1 << 50 if OWN_WASM else 10_000_000
comptime MOD_MAX_CODE_LEN: Int = 16384
comptime MOD_MAX_CONSTS: Int = 4096
comptime MOD_MAX_EVENTS: Int = 1024
comptime MOD_MAX_SPAWNS: Int = 256
comptime MOD_MAX_UI_COMMANDS: Int = 512
comptime MOD_MAX_LOG_LINES: Int = 512
comptime MOD_WASM_PAGE_BYTES: Int = 65536
comptime MOD_MAX_MEMORY_PAGES: Int = 16384 if OWN_WASM else 64  # Hard cap: 4 MiB per sandboxed mod
comptime MOD_MAX_TABLE_ENTRIES: Int = 16384
comptime MOD_MAX_CALL_DEPTH: Int = JIT_MAX_CALL_DEPTH
comptime MOD_MAX_VALUE_STACK: Int = 4096

comptime FLMOD_MAGIC: UInt32 = 0x444D4C46  # "FLMD" little-endian
comptime FLMOD_VERSION: UInt16 = 1

# Legacy 10-opcode register VM constants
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

# Trap codes
comptime TRAP_NONE: Int = 0
comptime TRAP_OUT_OF_FUEL: Int = 1
comptime TRAP_CAPABILITY_DENIED: Int = 2
comptime TRAP_DIV_BY_ZERO: Int = 3
comptime TRAP_INVALID_OP: Int = 4
comptime TRAP_BOUNDS: Int = 5
comptime TRAP_MEMORY_OOB: Int = 6
comptime TRAP_STACK_OVERFLOW: Int = 7
comptime TRAP_UNREACHABLE: Int = 8
comptime TRAP_INVALID_MODULE: Int = 9
comptime TRAP_SIGNATURE_INVALID: Int = 10
comptime TRAP_INT_OVERFLOW: Int = 11

# Legacy host function IDs
comptime HOST_FN_GET_TIME: Int = 0      # requires MOD_CAP_ECS_READ
comptime HOST_FN_EMIT_EVENT: Int = 1    # requires MOD_CAP_EVENTS
comptime HOST_FN_SPAWN_PREFAB: Int = 2  # requires MOD_CAP_ECS_WRITE

# Wasm32 handle-indexed host import IDs
comptime WASM_HOST_UNKNOWN: Int = -1
comptime WASM_HOST_GET_TIME: Int = 0
comptime WASM_HOST_ECS_ENTITY_COUNT: Int = 1
comptime WASM_HOST_ECS_ENTITY_HANDLE: Int = 2
comptime WASM_HOST_ECS_READ_F32: Int = 3
comptime WASM_HOST_ECS_WRITE_F32: Int = 4
comptime WASM_HOST_ECS_READ_I32: Int = 5
comptime WASM_HOST_ECS_WRITE_I32: Int = 6
comptime WASM_HOST_ECS_SPAWN: Int = 7
comptime WASM_HOST_EMIT_EVENT: Int = 8
comptime WASM_HOST_UI_DRAW_LABEL: Int = 9
comptime WASM_HOST_LOG: Int = 10
comptime WASM_HOST_ECS_DESPAWN: Int = 11
comptime WASM_HOST_WASI_FD_WRITE: Int = 12
comptime WASM_HOST_WASI_CLOCK_TIME_GET: Int = 13
comptime WASM_HOST_WASI_RANDOM_GET: Int = 14
comptime WASM_HOST_WASI_PROC_EXIT: Int = 15

# Wasm32 / Wasm 2.0 value type encodings
comptime WASM_VAL_I32: UInt8 = 0x7F
comptime WASM_VAL_I64: UInt8 = 0x7E
comptime WASM_VAL_F32: UInt8 = 0x7D
comptime WASM_VAL_F64: UInt8 = 0x7C
comptime WASM_VAL_V128: UInt8 = 0x7B
comptime WASM_TYPE_V128: UInt8 = 0x7B
comptime WASM_VAL_FUNCREF: UInt8 = 0x70
comptime WASM_VAL_EXTERNREF: UInt8 = 0x6F
comptime WASM_BLOCK_VOID: UInt8 = 0x40
comptime WASM_ELEM_FUNCREF: UInt8 = 0x70
comptime WASM_ELEM_MODE_ACTIVE: UInt8 = 0
comptime WASM_ELEM_MODE_PASSIVE: UInt8 = 1
comptime WASM_ELEM_MODE_DECLARATIVE: UInt8 = 2

# Wasm32 / Wasm 2.0 section IDs
comptime WASM_SEC_CUSTOM: UInt8 = 0
comptime WASM_SEC_TYPE: UInt8 = 1
comptime WASM_SEC_IMPORT: UInt8 = 2
comptime WASM_SEC_FUNCTION: UInt8 = 3
comptime WASM_SEC_TABLE: UInt8 = 4
comptime WASM_SEC_MEMORY: UInt8 = 5
comptime WASM_SEC_GLOBAL: UInt8 = 6
comptime WASM_SEC_EXPORT: UInt8 = 7
comptime WASM_SEC_START: UInt8 = 8
comptime WASM_SEC_ELEMENT: UInt8 = 9
comptime WASM_SEC_CODE: UInt8 = 10
comptime WASM_SEC_DATA: UInt8 = 11
comptime WASM_SEC_DATACOUNT: UInt8 = 12


# ---------------------------------------------------------------------------
# Manifest, Signed `.flmod` Package & Legacy Program Types
# ---------------------------------------------------------------------------

@fieldwise_init
struct ModInstr(Copyable, ImplicitlyCopyable, Movable):
    var op: UInt8
    var a: UInt8
    var b: Int16
    var c: UInt8


@fieldwise_init
struct ModUiLabelCmd(Copyable, Movable):
    var text: String
    var x: Float32
    var y: Float32


@fieldwise_init
struct ModEventRecord(Copyable, ImplicitlyCopyable, Movable):
    var event_id: Int
    var payload: Float64


struct ModManifest(Copyable, Movable):
    var mod_id: String
    var version: String
    var granted_caps: UInt32
    var fuel_limit: Int
    var max_events: Int
    var max_spawns: Int
    var max_memory_pages: Int
    var signature_hex: String

    def __init__(
        out self,
        mod_id: String = "mod",
        version: String = "0.1.0",
        granted_caps: UInt32 = MOD_CAP_ECS_READ,
        fuel_limit: Int = 10000,
        max_events: Int = MOD_MAX_EVENTS,
        max_spawns: Int = MOD_MAX_SPAWNS,
        max_memory_pages: Int = 16,
        signature_hex: String = "",
    ):
        self.mod_id = mod_id
        self.version = version
        self.granted_caps = granted_caps & MOD_CAP_ALL
        self.fuel_limit = min(max(1, fuel_limit), MOD_MAX_FUEL_LIMIT)
        self.max_events = min(max(0, max_events), MOD_MAX_EVENTS)
        self.max_spawns = min(max(0, max_spawns), MOD_MAX_SPAWNS)
        self.max_memory_pages = min(max(1, max_memory_pages), MOD_MAX_MEMORY_PAGES)
        self.signature_hex = signature_hex

    def __init__(out self, *, copy: Self):
        self.mod_id = copy.mod_id
        self.version = copy.version
        self.granted_caps = copy.granted_caps
        self.fuel_limit = copy.fuel_limit
        self.max_events = copy.max_events
        self.max_spawns = copy.max_spawns
        self.max_memory_pages = copy.max_memory_pages
        self.signature_hex = copy.signature_hex


def _mod_hex_nibble(v: UInt8) -> UInt8:
    return UInt8(48) + v if v < 10 else UInt8(87) + v


def _sha256_hex_bytes(data: List[UInt8]) -> String:
    var words = sha256_bytes(data)
    var out = List[UInt8](capacity=64)
    for i in range(8):
        var w = words[i]
        for s in range(7, -1, -1):
            out.append(_mod_hex_nibble(UInt8((w >> UInt32(s * 4)) & 0xF)))
    return String(unsafe_from_utf8=out)


def _flmod_field_safe(s: String) -> Bool:
    """Rejects delimiter (`|`) and control characters in signed manifest string fields to prevent
    delimiter-injection signature forgery while preserving exact backward-compatible `.flmod` format."""
    var raw = s.as_bytes()
    for i in range(len(raw)):
        var b = raw[i]
        if b == UInt8(0x7C) or b == UInt8(0x00) or b == UInt8(0x0A) or b == UInt8(0x0D):
            return False
    return True


def _flmod_signing_payload(manifest: ModManifest, wasm_bytes: List[UInt8]) -> String:
    var wasm_sha256 = _sha256_hex_bytes(wasm_bytes)
    return (
        "flmod.v2|"
        + manifest.mod_id
        + "|"
        + manifest.version
        + "|"
        + String(Int(manifest.granted_caps))
        + "|"
        + String(manifest.fuel_limit)
        + "|"
        + String(manifest.max_events)
        + "|"
        + String(manifest.max_spawns)
        + "|"
        + String(manifest.max_memory_pages)
        + "|"
        + String(len(wasm_bytes))
        + "|"
        + wasm_sha256
    )


def sign_flmod_manifest(
    manifest: ModManifest,
    wasm_bytes: List[UInt8],
    secret_key: String,
) -> String:
    """Computes a FIPS 198-1 HMAC-SHA256 hex signature binding `manifest` (all quota/capability
    fields) and SHA-256(`wasm_bytes`). Returns empty string if `secret_key` is empty or fields contain delimiters."""
    if secret_key.byte_length() == 0:
        return ""
    if not _flmod_field_safe(manifest.mod_id) or not _flmod_field_safe(manifest.version):
        return ""
    var key_raw = secret_key.as_bytes()
    var key_list = List[UInt8](capacity=len(key_raw))
    for i in range(len(key_raw)):
        key_list.append(key_raw[i])
    return hmac_sha256_hex(key_list, _flmod_signing_payload(manifest, wasm_bytes))


def verify_flmod_manifest(
    manifest: ModManifest,
    wasm_bytes: List[UInt8],
    secret_key: String,
) -> Bool:
    """Constant-time verification of a signed `.flmod` manifest against `wasm_bytes`."""
    if manifest.signature_hex.byte_length() != 64 or secret_key.byte_length() == 0:
        return False
    if not _flmod_field_safe(manifest.mod_id) or not _flmod_field_safe(manifest.version):
        return False
    var expected = sign_flmod_manifest(manifest, wasm_bytes, secret_key)
    if expected.byte_length() != 64:
        return False
    return ct_equal_hex(manifest.signature_hex, expected)


# ---------------------------------------------------------------------------
# RFC 8032 Ed25519 Asymmetric `.flmod` Signing (delegated to `flint.net.kex`)
# ---------------------------------------------------------------------------

def _ed_bytes_to_hex(data: List[UInt8]) -> String:
    var out = List[UInt8](capacity=len(data) * 2)
    for i in range(len(data)):
        var b = data[i]
        out.append(_mod_hex_nibble((b >> 4) & 0xF))
        out.append(_mod_hex_nibble(b & 0xF))
    return String(unsafe_from_utf8=out)


def _ed_hex_to_bytes(hex_str: String) -> Tuple[Bool, List[UInt8]]:
    var raw = hex_str.as_bytes()
    var n = len(raw)
    if (n & 1) != 0 or n == 0:
        return (False, List[UInt8]())
    var out = List[UInt8](capacity=n // 2)
    for i in range(0, n, 2):
        var hi_c = Int(raw[i])
        var lo_c = Int(raw[i + 1])
        var hi = -1
        var lo = -1
        if hi_c >= 48 and hi_c <= 57: hi = hi_c - 48
        elif hi_c >= 97 and hi_c <= 102: hi = hi_c - 87
        elif hi_c >= 65 and hi_c <= 70: hi = hi_c - 55
        if lo_c >= 48 and lo_c <= 57: lo = lo_c - 48
        elif lo_c >= 97 and lo_c <= 102: lo = lo_c - 87
        elif lo_c >= 65 and lo_c <= 70: lo = lo_c - 55
        if hi < 0 or lo < 0:
            return (False, List[UInt8]())
        out.append(UInt8((hi << 4) | lo))
    return (True, out^)


def ed25519_public_key_from_seed(seed32: List[UInt8]) -> List[UInt8]:
    """Derives a 32-byte RFC 8032 Ed25519 public key from a 32-byte private seed."""
    return _kex_ed25519_public_key(seed32)


def ed25519_sign(seed32: List[UInt8], message: List[UInt8]) -> List[UInt8]:
    """Computes a 64-byte RFC 8032 Ed25519 signature over `message` using a 32-byte seed."""
    return _kex_ed25519_sign(seed32, message)


def ed25519_verify(pub32: List[UInt8], message: List[UInt8], sig64: List[UInt8]) -> Bool:
    """Verifies a 64-byte RFC 8032 Ed25519 signature via `flint.net.kex.ed25519_verify`."""
    return _kex_ed25519_verify(pub32, message, sig64)


def sign_flmod_manifest_ed25519(
    manifest: ModManifest,
    wasm_bytes: List[UInt8],
    seed_hex: String,
) -> String:
    """Signs a `.flmod` manifest using Pure-Mojo RFC 8032 Ed25519 (`ed25519:<128-hex-sig>`)."""
    if not _flmod_field_safe(manifest.mod_id) or not _flmod_field_safe(manifest.version):
        return ""
    var dec = _ed_hex_to_bytes(seed_hex)
    if not dec[0] or len(dec[1]) != 32:
        return ""
    var payload = _flmod_signing_payload(manifest, wasm_bytes)
    var raw = payload.as_bytes()
    var msg = List[UInt8](capacity=len(raw))
    for i in range(len(raw)):
        msg.append(raw[i])
    var sig = ed25519_sign(dec[1], msg)
    if len(sig) != 64:
        return ""
    return "ed25519:" + _ed_bytes_to_hex(sig)


def verify_flmod_manifest_ed25519(
    manifest: ModManifest,
    wasm_bytes: List[UInt8],
    public_key_hex: String,
) -> Bool:
    """Verifies an Ed25519-signed `.flmod` manifest (`ed25519:<128-hex-sig>`) against a 32-byte public key."""
    if not _flmod_field_safe(manifest.mod_id) or not _flmod_field_safe(manifest.version):
        return False
    if not manifest.signature_hex.startswith("ed25519:"):
        return False
    var sig_hex = String(manifest.signature_hex[byte=8:])
    if sig_hex.byte_length() != 128 or public_key_hex.byte_length() != 64:
        return False
    var pub_dec = _ed_hex_to_bytes(public_key_hex)
    var sig_dec = _ed_hex_to_bytes(sig_hex)
    if not pub_dec[0] or not sig_dec[0] or len(pub_dec[1]) != 32 or len(sig_dec[1]) != 64:
        return False
    var payload = _flmod_signing_payload(manifest, wasm_bytes)
    var raw = payload.as_bytes()
    var msg = List[UInt8](capacity=len(raw))
    for i in range(len(raw)):
        msg.append(raw[i])
    return _kex_ed25519_verify(pub_dec[1], msg, sig_dec[1])


def _mod_put_u16(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


def _mod_put_u32(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


def _mod_put_str(mut out: List[UInt8], s: String):
    var b = s.as_bytes()
    _mod_put_u32(out, UInt32(len(b)))
    for i in range(len(b)):
        out.append(b[i])


def _mod_get_u16(buf: List[UInt8], off: Int) -> UInt16:
    return UInt16(buf[off]) | (UInt16(buf[off + 1]) << 8)


def _mod_get_u32(buf: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << 8)
        | (UInt32(buf[off + 2]) << 16)
        | (UInt32(buf[off + 3]) << 24)
    )


def _is_valid_utf8_bytes(data: List[UInt8]) -> Bool:
    """Validates RFC 3629 UTF-8 byte sequence (rejecting overlong encodings, surrogates, and >U+10FFFF)."""
    var n = len(data)
    var i = 0
    while i < n:
        var b0 = data[i]
        if b0 <= 0x7F:
            i += 1
        elif b0 >= 0xC2 and b0 <= 0xDF:
            if i + 1 >= n or (data[i + 1] & 0xC0) != 0x80:
                return False
            i += 2
        elif b0 == 0xE0:
            if i + 2 >= n or data[i + 1] < 0xA0 or data[i + 1] > 0xBF or (data[i + 2] & 0xC0) != 0x80:
                return False
            i += 3
        elif (b0 >= 0xE1 and b0 <= 0xEC) or (b0 >= 0xEE and b0 <= 0xEF):
            if i + 2 >= n or (data[i + 1] & 0xC0) != 0x80 or (data[i + 2] & 0xC0) != 0x80:
                return False
            i += 3
        elif b0 == 0xED:
            if i + 2 >= n or data[i + 1] < 0x80 or data[i + 1] > 0x9F or (data[i + 2] & 0xC0) != 0x80:
                return False
            i += 3
        elif b0 == 0xF0:
            if (
                i + 3 >= n
                or data[i + 1] < 0x90
                or data[i + 1] > 0xBF
                or (data[i + 2] & 0xC0) != 0x80
                or (data[i + 3] & 0xC0) != 0x80
            ):
                return False
            i += 4
        elif b0 >= 0xF1 and b0 <= 0xF3:
            if (
                i + 3 >= n
                or (data[i + 1] & 0xC0) != 0x80
                or (data[i + 2] & 0xC0) != 0x80
                or (data[i + 3] & 0xC0) != 0x80
            ):
                return False
            i += 4
        elif b0 == 0xF4:
            if (
                i + 3 >= n
                or data[i + 1] < 0x80
                or data[i + 1] > 0x8F
                or (data[i + 2] & 0xC0) != 0x80
                or (data[i + 3] & 0xC0) != 0x80
            ):
                return False
            i += 4
        else:
            return False
    return True


def _bytes_to_safe_utf8_string(mut data: List[UInt8], truncated: Bool) -> String:
    """Converts raw guest bytes to a valid UTF-8 `String`, backing off any partial trailing UTF-8
    codepoint when truncated at the log cap and replacing invalid sequences with U+FFFD."""
    if truncated and len(data) > 0:
        var n = len(data)
        var back = 0
        while back < 3 and back < n and (data[n - 1 - back] & 0xC0) == 0x80:
            back += 1
        var lead_idx = n - 1 - back
        if lead_idx >= 0:
            var lead = data[lead_idx]
            var expected = 1
            if lead >= 0xC2 and lead <= 0xDF:
                expected = 2
            elif lead >= 0xE0 and lead <= 0xEF:
                expected = 3
            elif lead >= 0xF0 and lead <= 0xF4:
                expected = 4
            var have = n - lead_idx
            if expected > 1 and have < expected:
                for _ in range(have):
                    _ = data.pop()
    if _is_valid_utf8_bytes(data):
        return String(unsafe_from_utf8=data)
    var clean = List[UInt8](capacity=len(data))
    var n = len(data)
    var i = 0
    while i < n:
        var b0 = data[i]
        if b0 <= 0x7F:
            clean.append(b0)
            i += 1
        elif b0 >= 0xC2 and b0 <= 0xDF and i + 1 < n and (data[i + 1] & 0xC0) == 0x80:
            clean.append(b0)
            clean.append(data[i + 1])
            i += 2
        elif (
            (b0 == 0xE0 and i + 2 < n and data[i + 1] >= 0xA0 and data[i + 1] <= 0xBF and (data[i + 2] & 0xC0) == 0x80)
            or (
                ((b0 >= 0xE1 and b0 <= 0xEC) or (b0 >= 0xEE and b0 <= 0xEF))
                and i + 2 < n
                and (data[i + 1] & 0xC0) == 0x80
                and (data[i + 2] & 0xC0) == 0x80
            )
            or (b0 == 0xED and i + 2 < n and data[i + 1] >= 0x80 and data[i + 1] <= 0x9F and (data[i + 2] & 0xC0) == 0x80)
        ):
            clean.append(b0)
            clean.append(data[i + 1])
            clean.append(data[i + 2])
            i += 3
        elif (
            (
                b0 == 0xF0
                and i + 3 < n
                and data[i + 1] >= 0x90
                and data[i + 1] <= 0xBF
                and (data[i + 2] & 0xC0) == 0x80
                and (data[i + 3] & 0xC0) == 0x80
            )
            or (
                b0 >= 0xF1
                and b0 <= 0xF3
                and i + 3 < n
                and (data[i + 1] & 0xC0) == 0x80
                and (data[i + 2] & 0xC0) == 0x80
                and (data[i + 3] & 0xC0) == 0x80
            )
            or (
                b0 == 0xF4
                and i + 3 < n
                and data[i + 1] >= 0x80
                and data[i + 1] <= 0x8F
                and (data[i + 2] & 0xC0) == 0x80
                and (data[i + 3] & 0xC0) == 0x80
            )
        ):
            clean.append(b0)
            clean.append(data[i + 1])
            clean.append(data[i + 2])
            clean.append(data[i + 3])
            i += 4
        else:
            # UTF-8 replacement character U+FFFD
            clean.append(0xEF)
            clean.append(0xBF)
            clean.append(0xBD)
            i += 1
    return String(unsafe_from_utf8=clean)


def _mod_get_str(buf: List[UInt8], mut off: Int) raises -> String:
    if off + 4 > len(buf):
        raise Error("flmod: truncated string length")
    var n = Int(_mod_get_u32(buf, off))
    off += 4
    if n < 0 or off + n > len(buf):
        raise Error("flmod: truncated string bytes")
    var out = List[UInt8](capacity=n)
    for i in range(n):
        out.append(buf[off + i])
    off += n
    if not _is_valid_utf8_bytes(out):
        raise Error("flmod: invalid UTF-8 string")
    return String(unsafe_from_utf8=out)


def encode_flmod_package(manifest: ModManifest, wasm_bytes: List[UInt8]) -> List[UInt8]:
    """Serializes a signed `.flmod` container bundling `manifest` + raw Wasm32 bytecode."""
    var out = List[UInt8](capacity=128 + len(wasm_bytes))
    _mod_put_u32(out, FLMOD_MAGIC)
    _mod_put_u16(out, FLMOD_VERSION)
    _mod_put_u16(out, 0)
    _mod_put_str(out, manifest.mod_id)
    _mod_put_str(out, manifest.version)
    _mod_put_u32(out, manifest.granted_caps)
    _mod_put_u32(out, UInt32(manifest.fuel_limit))
    _mod_put_u32(out, UInt32(manifest.max_events))
    _mod_put_u32(out, UInt32(manifest.max_spawns))
    _mod_put_u32(out, UInt32(manifest.max_memory_pages))
    _mod_put_str(out, manifest.signature_hex)
    _mod_put_u32(out, UInt32(len(wasm_bytes)))
    for i in range(len(wasm_bytes)):
        out.append(wasm_bytes[i])
    return out^


def decode_flmod_package(pkg: List[UInt8]) raises -> Tuple[ModManifest, List[UInt8]]:
    """Decodes a binary `.flmod` package into `(ModManifest, wasm_bytes)`."""
    if len(pkg) < 8:
        raise Error("flmod: truncated header")
    if _mod_get_u32(pkg, 0) != FLMOD_MAGIC or _mod_get_u16(pkg, 4) != FLMOD_VERSION:
        raise Error("flmod: bad magic or version")
    var off = 8
    var mod_id = _mod_get_str(pkg, off)
    var version = _mod_get_str(pkg, off)
    if off + 20 > len(pkg):
        raise Error("flmod: truncated manifest numeric fields")
    var caps = _mod_get_u32(pkg, off)
    var fuel = Int(_mod_get_u32(pkg, off + 4))
    var max_ev = Int(_mod_get_u32(pkg, off + 8))
    var max_sp = Int(_mod_get_u32(pkg, off + 12))
    var max_pg = Int(_mod_get_u32(pkg, off + 16))
    off += 20
    var sig = _mod_get_str(pkg, off)
    if off + 4 > len(pkg):
        raise Error("flmod: truncated wasm byte length")
    var wlen = Int(_mod_get_u32(pkg, off))
    off += 4
    if wlen < 0 or off + wlen > len(pkg):
        raise Error("flmod: truncated wasm bytecode")
    var wasm = List[UInt8](capacity=wlen)
    for i in range(wlen):
        wasm.append(pkg[off + i])
    var manifest = ModManifest(mod_id, version, caps, fuel, max_ev, max_sp, max_pg, sig)
    return (manifest^, wasm^)


struct ModProgram(Copyable, Movable):
    """Legacy 16-register Float64 program retained for v5 backward compatibility."""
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


# ---------------------------------------------------------------------------
# Pure-Mojo Wasm32 MVP Value, Module AST & Binary Parser
# ---------------------------------------------------------------------------

struct WasmVal(Copyable, ImplicitlyCopyable, Movable):
    var kind: UInt8
    var bits: UInt64
    var hi_bits: UInt64

    def __init__(out self, kind: UInt8, bits: UInt64, hi_bits: UInt64 = 0):
        self.kind = kind
        self.bits = bits
        self.hi_bits = hi_bits

    @staticmethod
    def i32(v: Int32) -> Self:
        return Self(WASM_VAL_I32, UInt64(UInt32(v)))

    @staticmethod
    def i64(v: Int64) -> Self:
        return Self(WASM_VAL_I64, UInt64(v))

    @staticmethod
    def f32(v: Float32) -> Self:
        return Self(WASM_VAL_F32, UInt64(f32_bits(v)))

    @staticmethod
    def f64(v: Float64) -> Self:
        return Self(WASM_VAL_F64, f64_bits(v))

    @staticmethod
    def v128(lo: UInt64, hi: UInt64) -> Self:
        return Self(WASM_VAL_V128, lo, hi)

    @staticmethod
    def v128_i32x4(a: Int32, b: Int32, c: Int32, d: Int32) -> Self:
        var lo = UInt64(UInt32(a)) | (UInt64(UInt32(b)) << 32)
        var hi = UInt64(UInt32(c)) | (UInt64(UInt32(d)) << 32)
        return Self(WASM_VAL_V128, lo, hi)

    @staticmethod
    def v128_f32x4(a: Float32, b: Float32, c: Float32, d: Float32) -> Self:
        var lo = UInt64(f32_bits(a)) | (UInt64(f32_bits(b)) << 32)
        var hi = UInt64(f32_bits(c)) | (UInt64(f32_bits(d)) << 32)
        return Self(WASM_VAL_V128, lo, hi)

    @staticmethod
    def funcref(fidx: Int) -> Self:
        return Self(WASM_VAL_FUNCREF, UInt64(Int64(fidx)))

    @staticmethod
    def null_ref(ref_ty: UInt8 = WASM_VAL_FUNCREF) -> Self:
        return Self(ref_ty, UInt64(0xFFFFFFFFFFFFFFFF))

    @always_inline
    def as_i32(self) -> Int32:
        return Int32(UInt32(self.bits & 0xFFFFFFFF))

    @always_inline
    def as_u32(self) -> UInt32:
        return UInt32(self.bits & 0xFFFFFFFF)

    @always_inline
    def as_i64(self) -> Int64:
        return Int64(self.bits)

    @always_inline
    def as_f32(self) -> Float32:
        return f32_from_bits(UInt32(self.bits & 0xFFFFFFFF))

    @always_inline
    def as_f64(self) -> Float64:
        return f64_from_bits(self.bits)

    @always_inline
    def lane_u32(self, lane: Int) -> UInt32:
        if lane == 0:
            return UInt32(self.bits & 0xFFFFFFFF)
        if lane == 1:
            return UInt32((self.bits >> 32) & 0xFFFFFFFF)
        if lane == 2:
            return UInt32(self.hi_bits & 0xFFFFFFFF)
        return UInt32((self.hi_bits >> 32) & 0xFFFFFFFF)

    @always_inline
    def lane_i32(self, lane: Int) -> Int32:
        return Int32(self.lane_u32(lane))

    @always_inline
    def lane_f32(self, lane: Int) -> Float32:
        return f32_from_bits(self.lane_u32(lane))

    @always_inline
    def with_lane_u32(self, lane: Int, val: UInt32) -> Self:
        var lo = self.bits
        var hi = self.hi_bits
        if lane == 0:
            lo = (lo & UInt64(0xFFFFFFFF00000000)) | UInt64(val)
        elif lane == 1:
            lo = (lo & UInt64(0x00000000FFFFFFFF)) | (UInt64(val) << 32)
        elif lane == 2:
            hi = (hi & UInt64(0xFFFFFFFF00000000)) | UInt64(val)
        else:
            hi = (hi & UInt64(0x00000000FFFFFFFF)) | (UInt64(val) << 32)
        return Self(WASM_VAL_V128, lo, hi)


struct WasmFuncType(Copyable, Movable):
    var params: List[UInt8]
    var results: List[UInt8]

    def __init__(out self):
        self.params = List[UInt8]()
        self.results = List[UInt8]()

    def __init__(out self, *, copy: Self):
        self.params = copy.params.copy()
        self.results = copy.results.copy()


struct WasmImport(Copyable, Movable):
    var module_name: String
    var field_name: String
    var kind: UInt8
    var type_idx: Int
    var host_id: Int

    def __init__(out self, module_name: String, field_name: String, kind: UInt8, type_idx: Int, host_id: Int):
        self.module_name = module_name
        self.field_name = field_name
        self.kind = kind
        self.type_idx = type_idx
        self.host_id = host_id

    def __init__(out self, *, copy: Self):
        self.module_name = copy.module_name
        self.field_name = copy.field_name
        self.kind = copy.kind
        self.type_idx = copy.type_idx
        self.host_id = copy.host_id


struct WasmGlobalDef(Copyable, ImplicitlyCopyable, Movable):
    var val_type: UInt8
    var mutable: Bool
    var init_val: WasmVal
    var is_imported: Bool

    def __init__(
        out self,
        val_type: UInt8,
        mutable: Bool,
        init_val: WasmVal,
        is_imported: Bool = False,
    ):
        self.val_type = val_type
        self.mutable = mutable
        self.init_val = init_val
        self.is_imported = is_imported


struct WasmDataSegment(Copyable, Movable):
    var offset: Int
    var bytes: List[UInt8]
    var passive: Bool

    def __init__(out self, offset: Int, var bytes: List[UInt8], passive: Bool = False):
        self.offset = offset
        self.bytes = bytes^
        self.passive = passive

    def __init__(out self, *, copy: Self):
        self.offset = copy.offset
        self.bytes = copy.bytes.copy()
        self.passive = copy.passive


struct WasmElementSegment(Copyable, Movable):
    var table_idx: Int
    var offset: Int
    var func_indices: List[Int]
    var mode: UInt8

    def __init__(
        out self,
        table_idx: Int,
        offset: Int,
        var func_indices: List[Int],
        mode: UInt8 = WASM_ELEM_MODE_ACTIVE,
    ):
        self.table_idx = table_idx
        self.offset = offset
        self.func_indices = func_indices^
        self.mode = mode

    def __init__(out self, *, copy: Self):
        self.table_idx = copy.table_idx
        self.offset = copy.offset
        self.func_indices = copy.func_indices.copy()
        self.mode = copy.mode


struct WasmFuncBody(Copyable, Movable):
    var type_idx: Int
    var local_types: List[UInt8]
    var code: List[UInt8]
    # Pre-indexed control targets: for block/loop/if at `pc`, jump_else[pc] and jump_end[pc]
    # hold the byte PC immediately after the matching `else` / `end` opcode.
    var jump_else: List[Int32]
    var jump_end: List[Int32]

    def __init__(out self, type_idx: Int):
        self.type_idx = type_idx
        self.local_types = List[UInt8]()
        self.code = List[UInt8]()
        self.jump_else = List[Int32]()
        self.jump_end = List[Int32]()

    def __init__(out self, *, copy: Self):
        self.type_idx = copy.type_idx
        self.local_types = copy.local_types.copy()
        self.code = copy.code.copy()
        self.jump_else = copy.jump_else.copy()
        self.jump_end = copy.jump_end.copy()


def _resolve_wasm_host_import(name: String) -> Int:
    if name == "flint_get_time":
        return WASM_HOST_GET_TIME
    if name == "flint_ecs_entity_count":
        return WASM_HOST_ECS_ENTITY_COUNT
    if name == "flint_ecs_entity_handle":
        return WASM_HOST_ECS_ENTITY_HANDLE
    if name == "flint_ecs_read_f32":
        return WASM_HOST_ECS_READ_F32
    if name == "flint_ecs_write_f32":
        return WASM_HOST_ECS_WRITE_F32
    if name == "flint_ecs_read_i32":
        return WASM_HOST_ECS_READ_I32
    if name == "flint_ecs_write_i32":
        return WASM_HOST_ECS_WRITE_I32
    if name == "flint_ecs_spawn":
        return WASM_HOST_ECS_SPAWN
    if name == "flint_ecs_despawn":
        return WASM_HOST_ECS_DESPAWN
    if name == "flint_emit_event":
        return WASM_HOST_EMIT_EVENT
    if name == "flint_ui_draw_label":
        return WASM_HOST_UI_DRAW_LABEL
    if name == "flint_log":
        return WASM_HOST_LOG
    if name == "fd_write":
        return WASM_HOST_WASI_FD_WRITE
    if name == "clock_time_get":
        return WASM_HOST_WASI_CLOCK_TIME_GET
    if name == "random_get":
        return WASM_HOST_WASI_RANDOM_GET
    if name == "proc_exit":
        return WASM_HOST_WASI_PROC_EXIT
    return WASM_HOST_UNKNOWN


def _wasm_host_required_cap(host_id: Int) -> UInt32:
    if (
        host_id == WASM_HOST_GET_TIME
        or host_id == WASM_HOST_ECS_ENTITY_COUNT
        or host_id == WASM_HOST_ECS_ENTITY_HANDLE
        or host_id == WASM_HOST_ECS_READ_F32
        or host_id == WASM_HOST_ECS_READ_I32
        or host_id == WASM_HOST_WASI_CLOCK_TIME_GET
        or host_id == WASM_HOST_WASI_RANDOM_GET
    ):
        return MOD_CAP_ECS_READ
    if (
        host_id == WASM_HOST_ECS_WRITE_F32
        or host_id == WASM_HOST_ECS_WRITE_I32
        or host_id == WASM_HOST_ECS_SPAWN
        or host_id == WASM_HOST_ECS_DESPAWN
    ):
        return MOD_CAP_ECS_WRITE
    if host_id == WASM_HOST_EMIT_EVENT:
        return MOD_CAP_EVENTS
    if host_id == WASM_HOST_UI_DRAW_LABEL:
        return MOD_CAP_UI
    if host_id == WASM_HOST_LOG or host_id == WASM_HOST_WASI_FD_WRITE:
        return MOD_CAP_LOG
    if host_id == WASM_HOST_WASI_PROC_EXIT:
        return MOD_CAP_NONE
    return UInt32(0xFFFFFFFF)


struct _WasmBinReader(Copyable, Movable):
    var data: List[UInt8]
    var pos: Int
    var end: Int

    def __init__(out self, data: List[UInt8]):
        self.data = data.copy()
        self.pos = 0
        self.end = len(data)

    def __init__(out self, *, copy: Self):
        self.data = copy.data.copy()
        self.pos = copy.pos
        self.end = copy.end

    @always_inline
    def remaining(self) -> Int:
        return self.end - self.pos

    def read_u8(mut self) raises -> UInt8:
        if self.pos >= self.end:
            raise Error("wasm: unexpected EOF")
        var v = self.data[self.pos]
        self.pos += 1
        return v

    def read_u32_leb(mut self) raises -> UInt32:
        var result: UInt32 = 0
        var shift: UInt32 = 0
        for _ in range(5):
            var b = self.read_u8()
            result |= UInt32(b & 0x7F) << shift
            if (b & 0x80) == 0:
                return result
            shift += 7
        raise Error("wasm: malformed u32 LEB128")

    def read_i32_leb(mut self) raises -> Int32:
        var result: UInt32 = 0
        var shift: UInt32 = 0
        for _ in range(5):
            var last_b = self.read_u8()
            result |= UInt32(last_b & 0x7F) << shift
            shift += 7
            if (last_b & 0x80) == 0:
                if shift < 32 and (last_b & 0x40) != 0:
                    result |= (~UInt32(0)) << shift
                return Int32(result)
        raise Error("wasm: malformed i32 LEB128")

    def read_i64_leb(mut self) raises -> Int64:
        var result: UInt64 = 0
        var shift: UInt64 = 0
        for _ in range(10):
            var last_b = self.read_u8()
            result |= UInt64(last_b & 0x7F) << shift
            shift += 7
            if (last_b & 0x80) == 0:
                if shift < 64 and (last_b & 0x40) != 0:
                    result |= (~UInt64(0)) << shift
                return Int64(result)
        raise Error("wasm: malformed i64 LEB128")

    def read_f32_le(mut self) raises -> Float32:
        if self.pos + 4 > self.end:
            raise Error("wasm: truncated f32")
        var bits = (
            UInt32(self.data[self.pos])
            | (UInt32(self.data[self.pos + 1]) << 8)
            | (UInt32(self.data[self.pos + 2]) << 16)
            | (UInt32(self.data[self.pos + 3]) << 24)
        )
        self.pos += 4
        return f32_from_bits(bits)

    def read_f64_le(mut self) raises -> Float64:
        if self.pos + 8 > self.end:
            raise Error("wasm: truncated f64")
        var bits: UInt64 = 0
        for i in range(8):
            bits |= UInt64(self.data[self.pos + i]) << UInt64(i * 8)
        self.pos += 8
        return f64_from_bits(bits)

    def read_name(mut self) raises -> String:
        var n = Int(self.read_u32_leb())
        if n < 0 or self.pos + n > self.end:
            raise Error("wasm: truncated UTF-8 name")
        var out = List[UInt8](capacity=n)
        for i in range(n):
            out.append(self.data[self.pos + i])
        self.pos += n
        if not _is_valid_utf8_bytes(out):
            raise Error("wasm: invalid UTF-8 name")
        return String(unsafe_from_utf8=out)

    def read_bytes(mut self, n: Int) raises -> List[UInt8]:
        if n < 0 or self.pos + n > self.end:
            raise Error("wasm: truncated byte slice")
        var out = List[UInt8](capacity=n)
        for i in range(n):
            out.append(self.data[self.pos + i])
        self.pos += n
        return out^


@always_inline
def _read_u32_leb_code(code: List[UInt8], mut pc: Int) -> UInt32:
    var res: UInt32 = 0
    var shift: UInt32 = 0
    var steps = 0
    while pc < len(code) and steps < 5:
        var b = code[pc]
        pc += 1
        steps += 1
        res |= UInt32(b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    return res


@always_inline
def _read_i32_leb_code(code: List[UInt8], mut pc: Int) -> Int32:
    var res: UInt32 = 0
    var shift: UInt32 = 0
    var steps = 0
    while pc < len(code) and steps < 5:
        var b = code[pc]
        pc += 1
        steps += 1
        res |= UInt32(b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            if shift < 32 and (b & 0x40) != 0:
                res |= (~UInt32(0)) << shift
            break
    return Int32(res)


@always_inline
def _read_i64_leb_code(code: List[UInt8], mut pc: Int) -> Int64:
    var res: UInt64 = 0
    var shift: UInt64 = 0
    var steps = 0
    while pc < len(code) and steps < 10:
        var b = code[pc]
        pc += 1
        steps += 1
        res |= UInt64(b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            if shift < 64 and (b & 0x40) != 0:
                res |= (~UInt64(0)) << shift
            break
    return Int64(res)


@always_inline
def _read_s33_leb_code(code: List[UInt8], mut pc: Int) -> Int64:
    var res: UInt64 = 0
    var shift: UInt64 = 0
    var steps = 0
    while pc < len(code) and steps < 5:
        var b = code[pc]
        pc += 1
        steps += 1
        res |= UInt64(b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            if shift < 64 and (b & 0x40) != 0:
                res |= (~UInt64(0)) << shift
            break
    return Int64(res)


def _val_read_u32_leb(code: List[UInt8], mut pc: Int) raises -> UInt32:
    var res: UInt32 = 0
    var shift: UInt32 = 0
    var n = len(code)
    for _ in range(5):
        if pc >= n:
            raise Error("wasm validate: truncated u32 LEB128")
        var b = code[pc]
        pc += 1
        res |= UInt32(b & 0x7F) << shift
        if (b & 0x80) == 0:
            return res
        shift += 7
    raise Error("wasm validate: overlong u32 LEB128 (>5 bytes)")


def _val_read_i32_leb(code: List[UInt8], mut pc: Int) raises -> Int32:
    var res: UInt32 = 0
    var shift: UInt32 = 0
    var n = len(code)
    for _ in range(5):
        if pc >= n:
            raise Error("wasm validate: truncated i32 LEB128")
        var b = code[pc]
        pc += 1
        res |= UInt32(b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            if shift < 32 and (b & 0x40) != 0:
                res |= (~UInt32(0)) << shift
            return Int32(res)
    raise Error("wasm validate: overlong i32 LEB128 (>5 bytes)")


def _val_read_i64_leb(code: List[UInt8], mut pc: Int) raises -> Int64:
    var res: UInt64 = 0
    var shift: UInt64 = 0
    var n = len(code)
    for _ in range(10):
        if pc >= n:
            raise Error("wasm validate: truncated i64 LEB128")
        var b = code[pc]
        pc += 1
        res |= UInt64(b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            if shift < 64 and (b & 0x40) != 0:
                res |= (~UInt64(0)) << shift
            return Int64(res)
    raise Error("wasm validate: overlong i64 LEB128 (>10 bytes)")


def _val_read_s33_leb(code: List[UInt8], mut pc: Int) raises -> Int64:
    var res: UInt64 = 0
    var shift: UInt64 = 0
    var n = len(code)
    for _ in range(5):
        if pc >= n:
            raise Error("wasm validate: truncated s33 blocktype LEB128")
        var b = code[pc]
        pc += 1
        res |= UInt64(b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            if shift < 64 and (b & 0x40) != 0:
                res |= (~UInt64(0)) << shift
            return Int64(res)
    raise Error("wasm validate: overlong s33 blocktype LEB128 (>5 bytes)")


def _wasm_default_val(vt: UInt8) -> WasmVal:
    if vt == WASM_VAL_I64:
        return WasmVal.i64(0)
    if vt == WASM_VAL_F32:
        return WasmVal.f32(Float32(0.0))
    if vt == WASM_VAL_F64:
        return WasmVal.f64(0.0)
    if vt == WASM_VAL_V128:
        return WasmVal.v128(0, 0)
    if vt == WASM_VAL_FUNCREF or vt == WASM_VAL_EXTERNREF:
        return WasmVal.null_ref(vt)
    return WasmVal.i32(0)


def _eval_wasm_const_expr(
    mut r: _WasmBinReader,
    globals: List[WasmGlobalDef],
    expected_type: UInt8,
) raises -> WasmVal:
    """Evaluates a Wasm 2.0/3.0 constant expression (const, ref.null, ref.func, immutable global.get,
    and Wasm 3.0 extended const i32/i64 add/sub/mul) up to closing `0x0B` (`end`)."""
    var stack = List[WasmVal](capacity=8)
    while True:
        var op = r.read_u8()
        if op == 0x0B:
            break
        elif op == 0x41:
            stack.append(WasmVal.i32(r.read_i32_leb()))
        elif op == 0x42:
            stack.append(WasmVal.i64(r.read_i64_leb()))
        elif op == 0x43:
            stack.append(WasmVal.f32(r.read_f32_le()))
        elif op == 0x44:
            stack.append(WasmVal.f64(r.read_f64_le()))
        elif op == 0xD0:
            var rt = r.read_u8()
            if not _is_valid_wasm_reftype(rt):
                raise Error("wasm: invalid ref.null type in const expr")
            stack.append(WasmVal.null_ref(rt))
        elif op == 0xD2:
            var fidx = Int(r.read_u32_leb())
            stack.append(WasmVal.funcref(fidx))
        elif op == 0x23:  # global.get (immutable global)
            var gidx = Int(r.read_u32_leb())
            if gidx < 0 or gidx >= len(globals):
                raise Error("wasm: global.get index out of bounds in const expr")
            if globals[gidx].mutable:
                raise Error("wasm: global.get in const expr must reference immutable global")
            stack.append(globals[gidx].init_val)
        elif op == 0x6A or op == 0x6B or op == 0x6C:  # Wasm 3.0 extended const i32.add/sub/mul
            if len(stack) < 2:
                raise Error("wasm: stack underflow in i32 extended const expr")
            var b = stack.pop()
            var a = stack.pop()
            if a.kind != WASM_VAL_I32 or b.kind != WASM_VAL_I32:
                raise Error("wasm: type mismatch in i32 extended const expr")
            var au = a.as_u32()
            var bu = b.as_u32()
            if op == 0x6A:
                stack.append(WasmVal.i32(Int32(au + bu)))
            elif op == 0x6B:
                stack.append(WasmVal.i32(Int32(au - bu)))
            else:
                stack.append(WasmVal.i32(Int32(au * bu)))
        elif op == 0x7C or op == 0x7D or op == 0x7E:  # Wasm 3.0 extended const i64.add/sub/mul
            if len(stack) < 2:
                raise Error("wasm: stack underflow in i64 extended const expr")
            var b = stack.pop()
            var a = stack.pop()
            if a.kind != WASM_VAL_I64 or b.kind != WASM_VAL_I64:
                raise Error("wasm: type mismatch in i64 extended const expr")
            var au = a.bits
            var bu = b.bits
            if op == 0x7C:
                stack.append(WasmVal.i64(Int64(au + bu)))
            elif op == 0x7D:
                stack.append(WasmVal.i64(Int64(au - bu)))
            else:
                stack.append(WasmVal.i64(Int64(au * bu)))
        elif op == 0xFD:  # Wasm 2.0 v128.const in const expr
            var sub = Int(r.read_u32_leb())
            if sub != 12:
                raise Error("wasm: unsupported 0xFD sub-opcode in const expr")
            var raw16 = r.read_bytes(16)
            var lo: UInt64 = 0
            var hi: UInt64 = 0
            for k in range(8):
                lo |= UInt64(raw16[k]) << UInt64(k * 8)
                hi |= UInt64(raw16[k + 8]) << UInt64(k * 8)
            stack.append(WasmVal.v128(lo, hi))
        else:
            raise Error("wasm: unsupported opcode 0x" + String(Int(op)) + " in const expr")
    if len(stack) != 1:
        raise Error("wasm: constant expression must leave exactly 1 value on stack")
    if stack[0].kind != expected_type:
        raise Error("wasm: constant expression value type mismatch")
    return stack[0]


def _is_valid_wasm_valtype(vt: UInt8) -> Bool:
    return (
        vt == WASM_VAL_I32
        or vt == WASM_VAL_I64
        or vt == WASM_VAL_F32
        or vt == WASM_VAL_F64
        or vt == WASM_VAL_V128
        or vt == WASM_VAL_FUNCREF
        or vt == WASM_VAL_EXTERNREF
    )


def _is_valid_wasm_reftype(rt: UInt8) -> Bool:
    return rt == WASM_VAL_FUNCREF or rt == WASM_VAL_EXTERNREF


def _is_valid_wasm_blocktype(bt: UInt8) -> Bool:
    return bt == WASM_BLOCK_VOID or _is_valid_wasm_valtype(bt)


def _validate_wasm_host_import_sig(host_id: Int, ft: WasmFuncType) raises:
    """Validates imported host function signatures against the Flint `WASM_HOST_*` ABI contract."""
    if host_id == WASM_HOST_UNKNOWN:
        return
    var exp_p = List[UInt8]()
    var exp_r = List[UInt8]()
    if host_id == WASM_HOST_GET_TIME:
        exp_r.append(WASM_VAL_F64)
    elif host_id == WASM_HOST_ECS_ENTITY_COUNT or host_id == WASM_HOST_ECS_SPAWN:
        exp_r.append(WASM_VAL_I32)
    elif host_id == WASM_HOST_ECS_ENTITY_HANDLE or host_id == WASM_HOST_ECS_DESPAWN:
        exp_p.append(WASM_VAL_I32)
        exp_r.append(WASM_VAL_I32)
    elif host_id == WASM_HOST_ECS_READ_F32:
        exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32)
        exp_r.append(WASM_VAL_F32)
    elif host_id == WASM_HOST_ECS_WRITE_F32:
        exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_F32)
        exp_r.append(WASM_VAL_I32)
    elif host_id == WASM_HOST_ECS_READ_I32:
        exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32)
        exp_r.append(WASM_VAL_I32)
    elif host_id == WASM_HOST_ECS_WRITE_I32:
        exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32)
        exp_r.append(WASM_VAL_I32)
    elif host_id == WASM_HOST_EMIT_EVENT:
        exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_F64)
        exp_r.append(WASM_VAL_I32)
    elif host_id == WASM_HOST_UI_DRAW_LABEL:
        exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_F32); exp_p.append(WASM_VAL_F32)
        exp_r.append(WASM_VAL_I32)
    elif host_id == WASM_HOST_LOG:
        exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32)
        exp_r.append(WASM_VAL_I32)
    elif host_id == WASM_HOST_WASI_FD_WRITE:
        exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32)
        exp_r.append(WASM_VAL_I32)
    elif host_id == WASM_HOST_WASI_CLOCK_TIME_GET:
        exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I64); exp_p.append(WASM_VAL_I32)
        exp_r.append(WASM_VAL_I32)
    elif host_id == WASM_HOST_WASI_RANDOM_GET:
        exp_p.append(WASM_VAL_I32); exp_p.append(WASM_VAL_I32)
        exp_r.append(WASM_VAL_I32)
    elif host_id == WASM_HOST_WASI_PROC_EXIT:
        exp_p.append(WASM_VAL_I32)
    else:
        return
    if len(ft.params) != len(exp_p) or len(ft.results) != len(exp_r):
        raise Error("wasm: host import arity mismatch for host_id=" + String(host_id))
    for i in range(len(exp_p)):
        if ft.params[i] != exp_p[i]:
            raise Error("wasm: host import param type mismatch for host_id=" + String(host_id))
    for i in range(len(exp_r)):
        if ft.results[i] != exp_r[i]:
            raise Error("wasm: host import result type mismatch for host_id=" + String(host_id))


comptime _WASM_VAL_UNKNOWN: UInt8 = 0x00


struct _WasmValCtrlFrame(Copyable, Movable):
    var kind: UInt8                # 0x00 func, 0x02 block, 0x03 loop, 0x04 if
    var param_types: List[UInt8]   # block input types (also loop label types)
    var result_types: List[UInt8]  # block result types (also block/if/func label types)
    var height: Int
    var unreachable: Bool
    var saw_else: Bool

    def __init__(
        out self,
        kind: UInt8,
        var param_types: List[UInt8],
        var result_types: List[UInt8],
        height: Int,
        unreachable: Bool,
        saw_else: Bool,
    ):
        self.kind = kind
        self.param_types = param_types^
        self.result_types = result_types^
        self.height = height
        self.unreachable = unreachable
        self.saw_else = saw_else

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.param_types = copy.param_types.copy()
        self.result_types = copy.result_types.copy()
        self.height = copy.height
        self.unreachable = copy.unreachable
        self.saw_else = copy.saw_else


def _val_types_equal(a: List[UInt8], b: List[UInt8]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _val_frame_label_types(frame: _WasmValCtrlFrame) -> List[UInt8]:
    if frame.kind == 0x03:
        return frame.param_types.copy()
    return frame.result_types.copy()


def _val_pop_any(mut stack: List[UInt8], frame: _WasmValCtrlFrame) raises -> UInt8:
    if len(stack) == frame.height:
        if frame.unreachable:
            return _WASM_VAL_UNKNOWN
        raise Error("wasm validate: operand stack underflow")
    return stack.pop()


def _val_pop_expect(mut stack: List[UInt8], frame: _WasmValCtrlFrame, expected: UInt8) raises -> UInt8:
    var got = _val_pop_any(stack, frame)
    if got != _WASM_VAL_UNKNOWN and expected != _WASM_VAL_UNKNOWN and got != expected:
        raise Error("wasm validate: operand type mismatch")
    return expected if got == _WASM_VAL_UNKNOWN else got


def _val_pop_types(mut stack: List[UInt8], frame: _WasmValCtrlFrame, types: List[UInt8]) raises:
    for i in range(len(types) - 1, -1, -1):
        _ = _val_pop_expect(stack, frame, types[i])


def _val_push_types(mut stack: List[UInt8], types: List[UInt8]):
    for i in range(len(types)):
        stack.append(types[i])


def _val_mark_unreachable(mut stack: List[UInt8], mut frame: _WasmValCtrlFrame):
    while len(stack) > frame.height:
        _ = stack.pop()
    frame.unreachable = True


def _val_decode_blocktype(
    mod: WasmModule, code: List[UInt8], mut pc: Int
) raises -> Tuple[List[UInt8], List[UInt8]]:
    """Decodes a Wasm 2.0 blocktype (`0x40`, single valtype, or `s33 >= 0` type index)."""
    if pc >= len(code):
        raise Error("wasm validate: truncated block type")
    var b0 = code[pc]
    if b0 == WASM_BLOCK_VOID:
        pc += 1
        return (List[UInt8](), List[UInt8]())
    if _is_valid_wasm_valtype(b0):
        pc += 1
        var r = List[UInt8](capacity=1)
        r.append(b0)
        return (List[UInt8](), r^)
    var tidx = Int(_val_read_s33_leb(code, pc))
    if tidx < 0 or tidx >= len(mod.types):
        raise Error("wasm validate: invalid block type index")
    if len(mod.types[tidx].results) > JIT_MAX_RESULTS:
        raise Error("wasm validate: block result arity exceeds limit")
    return (mod.types[tidx].params.copy(), mod.types[tidx].results.copy())


def _decode_blocktype_arities(
    mod: WasmModule, code: List[UInt8], mut pc: Int
) -> Tuple[Bool, Int, Int]:
    """Runtime blocktype decoder returning `(ok, param_arity, result_arity)`."""
    if pc >= len(code):
        return (False, 0, 0)
    var b0 = code[pc]
    if b0 == WASM_BLOCK_VOID:
        pc += 1
        return (True, 0, 0)
    if _is_valid_wasm_valtype(b0):
        pc += 1
        return (True, 0, 1)
    var tidx = Int(_read_s33_leb_code(code, pc))
    if tidx < 0 or tidx >= len(mod.types):
        return (False, 0, 0)
    return (True, len(mod.types[tidx].params), len(mod.types[tidx].results))


def _validate_wasm_func_body(mod: WasmModule, func_idx: Int, body: WasmFuncBody) raises:
    """Single-pass Wasm 2.0/3.0 bytecode, multi-value operand-stack type, local/global/call/tail-call,
    memory, table, and branch validator."""
    if body.type_idx < 0 or body.type_idx >= len(mod.types):
        raise Error("wasm validate: invalid function type index")
    ref ftype = mod.types[body.type_idx]
    if len(ftype.results) > JIT_MAX_RESULTS:
        raise Error("wasm validate: function result arity exceeds limit (" + String(JIT_MAX_RESULTS) + ")")
    var fn_results = ftype.results.copy()

    # Build combined local type table: params ++ locals
    var all_locals = List[UInt8](capacity=len(ftype.params) + len(body.local_types))
    for i in range(len(ftype.params)):
        if not _is_valid_wasm_valtype(ftype.params[i]):
            raise Error("wasm validate: invalid param valtype")
        all_locals.append(ftype.params[i])
    for i in range(len(body.local_types)):
        if not _is_valid_wasm_valtype(body.local_types[i]):
            raise Error("wasm validate: invalid local valtype")
        all_locals.append(body.local_types[i])

    var n_imports = len(mod.imports)
    var total_funcs = n_imports + len(mod.func_type_indices)
    var stack = List[UInt8]()
    var ctrl = List[_WasmValCtrlFrame]()
    ctrl.append(_WasmValCtrlFrame(0x00, List[UInt8](), fn_results.copy(), 0, False, False))

    var code = body.code.copy()
    var n = len(code)
    var pc = 0
    while pc < n:
        var op = code[pc]
        pc += 1
        var top = len(ctrl) - 1

        if op == 0x00:  # unreachable
            _val_mark_unreachable(stack, ctrl[top])
        elif op == 0x01:  # nop
            pass
        elif op == 0x02 or op == 0x03 or op == 0x04:  # block / loop / if (multi-value + s33!)
            var bt = _val_decode_blocktype(mod, code, pc)
            if op == 0x04:
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            _val_pop_types(stack, ctrl[top], bt[0])
            var h = len(stack)
            _val_push_types(stack, bt[0])
            ctrl.append(_WasmValCtrlFrame(op, bt[0].copy(), bt[1].copy(), h, False, False))
        elif op == 0x05:  # else
            if top <= 0 or ctrl[top].kind != 0x04 or ctrl[top].saw_else:
                raise Error("wasm validate: invalid else")
            _val_pop_types(stack, ctrl[top], ctrl[top].result_types)
            if len(stack) != ctrl[top].height:
                raise Error("wasm validate: stack height mismatch at else")
            ctrl[top].unreachable = False
            ctrl[top].saw_else = True
            _val_push_types(stack, ctrl[top].param_types)
        elif op == 0x0B:  # end
            var f = ctrl[top].copy()
            if f.kind == 0x04 and not f.saw_else and not _val_types_equal(f.param_types, f.result_types):
                raise Error("wasm validate: if without else requires matching param and result types")
            _val_pop_types(stack, f, f.result_types)
            if len(stack) != f.height:
                raise Error("wasm validate: stack height mismatch at end")
            _ = ctrl.pop()
            _val_push_types(stack, f.result_types)
            if len(ctrl) == 0:
                if pc != n:
                    raise Error("wasm validate: trailing bytes after function end")
                break
        elif op == 0x0C:  # br
            var depth = Int(_val_read_u32_leb(code, pc))
            if depth < 0 or depth >= len(ctrl):
                raise Error("wasm validate: br depth out of bounds")
            var ltypes = _val_frame_label_types(ctrl[len(ctrl) - 1 - depth])
            _val_pop_types(stack, ctrl[top], ltypes)
            _val_mark_unreachable(stack, ctrl[top])
        elif op == 0x0D:  # br_if
            var depth = Int(_val_read_u32_leb(code, pc))
            if depth < 0 or depth >= len(ctrl):
                raise Error("wasm validate: br_if depth out of bounds")
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            var ltypes = _val_frame_label_types(ctrl[len(ctrl) - 1 - depth])
            _val_pop_types(stack, ctrl[top], ltypes)
            _val_push_types(stack, ltypes)
        elif op == 0x0E:  # br_table
            var cnt = Int(_val_read_u32_leb(code, pc))
            if cnt < 0 or cnt >= len(code) - pc or cnt > 16384:
                raise Error("wasm validate: br_table count out of bounds")
            var depths = List[Int](capacity=cnt + 1)
            for _ in range(cnt + 1):
                var d = Int(_val_read_u32_leb(code, pc))
                if d < 0 or d >= len(ctrl):
                    raise Error("wasm validate: br_table target depth out of bounds")
                depths.append(d)
            var def_types = _val_frame_label_types(ctrl[len(ctrl) - 1 - depths[cnt]])
            for di in range(cnt):
                var di_types = _val_frame_label_types(ctrl[len(ctrl) - 1 - depths[di]])
                if not _val_types_equal(di_types, def_types):
                    raise Error("wasm validate: br_table target label type mismatch")
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            _val_pop_types(stack, ctrl[top], def_types)
            _val_mark_unreachable(stack, ctrl[top])
        elif op == 0x0F:  # return
            _val_pop_types(stack, ctrl[top], fn_results)
            _val_mark_unreachable(stack, ctrl[top])
        elif op == 0x10:  # call
            var callee = Int(_val_read_u32_leb(code, pc))
            if callee < 0 or callee >= total_funcs:
                raise Error("wasm validate: call target function out of bounds")
            var tidx = mod.imports[callee].type_idx if callee < n_imports else mod.func_type_indices[callee - n_imports]
            ref ct = mod.types[tidx]
            _val_pop_types(stack, ctrl[top], ct.params)
            _val_push_types(stack, ct.results)
        elif op == 0x11:  # call_indirect
            if not mod.has_table:
                raise Error("wasm validate: call_indirect without function table")
            var tidx = Int(_val_read_u32_leb(code, pc))
            var tbl_idx = Int(_val_read_u32_leb(code, pc))
            if tbl_idx != 0:
                raise Error("wasm validate: call_indirect only supports table 0")
            if tidx < 0 or tidx >= len(mod.types):
                raise Error("wasm validate: call_indirect type index out of bounds")
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            ref ct = mod.types[tidx]
            _val_pop_types(stack, ctrl[top], ct.params)
            _val_push_types(stack, ct.results)
        elif op == 0x12:  # return_call (Wasm 3.0 tail call)
            var callee = Int(_val_read_u32_leb(code, pc))
            if callee < 0 or callee >= total_funcs:
                raise Error("wasm validate: return_call target function out of bounds")
            var tidx = mod.imports[callee].type_idx if callee < n_imports else mod.func_type_indices[callee - n_imports]
            ref ct = mod.types[tidx]
            if not _val_types_equal(ct.results, fn_results):
                raise Error("wasm validate: return_call result type mismatch with caller")
            _val_pop_types(stack, ctrl[top], ct.params)
            _val_mark_unreachable(stack, ctrl[top])
        elif op == 0x13:  # return_call_indirect (Wasm 3.0 indirect tail call)
            if not mod.has_table:
                raise Error("wasm validate: return_call_indirect without function table")
            var tidx = Int(_val_read_u32_leb(code, pc))
            var tbl_idx = Int(_val_read_u32_leb(code, pc))
            if tbl_idx != 0:
                raise Error("wasm validate: return_call_indirect only supports table 0")
            if tidx < 0 or tidx >= len(mod.types):
                raise Error("wasm validate: return_call_indirect type index out of bounds")
            ref ct = mod.types[tidx]
            if not _val_types_equal(ct.results, fn_results):
                raise Error("wasm validate: return_call_indirect result type mismatch with caller")
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            _val_pop_types(stack, ctrl[top], ct.params)
            _val_mark_unreachable(stack, ctrl[top])
        elif op == 0x1A:  # drop
            _ = _val_pop_any(stack, ctrl[top])
        elif op == 0x1B:  # select
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            var t2 = _val_pop_any(stack, ctrl[top])
            var t1 = _val_pop_any(stack, ctrl[top])
            if (
                t1 == WASM_VAL_FUNCREF
                or t1 == WASM_VAL_EXTERNREF
                or t2 == WASM_VAL_FUNCREF
                or t2 == WASM_VAL_EXTERNREF
            ):
                raise Error("wasm validate: untyped select disallowed on reference types")
            if t1 != _WASM_VAL_UNKNOWN and t2 != _WASM_VAL_UNKNOWN and t1 != t2:
                raise Error("wasm validate: select operand type mismatch")
            stack.append(t2 if t1 == _WASM_VAL_UNKNOWN else t1)
        elif op == 0x1C:  # select t* (Wasm 2.0 typed select)
            var n_types = Int(_val_read_u32_leb(code, pc))
            if n_types != 1 or pc >= n:
                raise Error("wasm validate: typed select requires exactly 1 valtype")
            var st = code[pc]
            pc += 1
            if not _is_valid_wasm_valtype(st):
                raise Error("wasm validate: invalid typed select valtype")
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            _ = _val_pop_expect(stack, ctrl[top], st)
            _ = _val_pop_expect(stack, ctrl[top], st)
            stack.append(st)
        elif op == 0x20:  # local.get
            var lidx = Int(_val_read_u32_leb(code, pc))
            if lidx < 0 or lidx >= len(all_locals):
                raise Error("wasm validate: local.get index out of bounds")
            stack.append(all_locals[lidx])
        elif op == 0x21:  # local.set
            var lidx = Int(_val_read_u32_leb(code, pc))
            if lidx < 0 or lidx >= len(all_locals):
                raise Error("wasm validate: local.set index out of bounds")
            _ = _val_pop_expect(stack, ctrl[top], all_locals[lidx])
        elif op == 0x22:  # local.tee
            var lidx = Int(_val_read_u32_leb(code, pc))
            if lidx < 0 or lidx >= len(all_locals):
                raise Error("wasm validate: local.tee index out of bounds")
            _ = _val_pop_expect(stack, ctrl[top], all_locals[lidx])
            stack.append(all_locals[lidx])
        elif op == 0x23:  # global.get
            var gidx = Int(_val_read_u32_leb(code, pc))
            if gidx < 0 or gidx >= len(mod.globals):
                raise Error("wasm validate: global.get index out of bounds")
            stack.append(mod.globals[gidx].val_type)
        elif op == 0x24:  # global.set
            var gidx = Int(_val_read_u32_leb(code, pc))
            if gidx < 0 or gidx >= len(mod.globals):
                raise Error("wasm validate: global.set index out of bounds")
            if not mod.globals[gidx].mutable:
                raise Error("wasm validate: global.set on immutable global")
            _ = _val_pop_expect(stack, ctrl[top], mod.globals[gidx].val_type)
        elif op == 0x25:  # table.get (Wasm 2.0)
            if not mod.has_table:
                raise Error("wasm validate: table.get without declared table")
            var tidx = Int(_val_read_u32_leb(code, pc))
            if tidx != 0:
                raise Error("wasm validate: table.get only supports table 0")
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            stack.append(WASM_VAL_FUNCREF)
        elif op == 0x26:  # table.set (Wasm 2.0)
            if not mod.has_table:
                raise Error("wasm validate: table.set without declared table")
            var tidx = Int(_val_read_u32_leb(code, pc))
            if tidx != 0:
                raise Error("wasm validate: table.set only supports table 0")
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_FUNCREF)
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
        elif op >= 0x28 and op <= 0x35:  # memory loads
            if not mod.has_memory:
                raise Error("wasm validate: memory load without linear memory")
            var align = _val_read_u32_leb(code, pc)
            _ = _val_read_u32_leb(code, pc)  # offset
            var max_align: UInt32 = 2
            if op == 0x29 or op == 0x2B:
                max_align = 3
            elif op == 0x2C or op == 0x2D or op == 0x30 or op == 0x31:
                max_align = 0
            elif op == 0x2E or op == 0x2F or op == 0x32 or op == 0x33:
                max_align = 1
            if align > max_align:
                raise Error("wasm validate: memory load alignment exceeds natural width")
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            if op == 0x28 or (op >= 0x2C and op <= 0x2F):
                stack.append(WASM_VAL_I32)
            elif op == 0x29 or (op >= 0x30 and op <= 0x35):
                stack.append(WASM_VAL_I64)
            elif op == 0x2A:
                stack.append(WASM_VAL_F32)
            else:
                stack.append(WASM_VAL_F64)
        elif op >= 0x36 and op <= 0x3E:  # memory stores
            if not mod.has_memory:
                raise Error("wasm validate: memory store without linear memory")
            var align = _val_read_u32_leb(code, pc)
            _ = _val_read_u32_leb(code, pc)  # offset
            var max_align: UInt32 = 2
            if op == 0x37 or op == 0x39:
                max_align = 3
            elif op == 0x3A or op == 0x3C:
                max_align = 0
            elif op == 0x3B or op == 0x3D:
                max_align = 1
            if align > max_align:
                raise Error("wasm validate: memory store alignment exceeds natural width")
            var vty: UInt8
            if op == 0x36 or op == 0x3A or op == 0x3B:
                vty = WASM_VAL_I32
            elif op == 0x37 or (op >= 0x3C and op <= 0x3E):
                vty = WASM_VAL_I64
            elif op == 0x38:
                vty = WASM_VAL_F32
            else:
                vty = WASM_VAL_F64
            _ = _val_pop_expect(stack, ctrl[top], vty)
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
        elif op == 0x3F:  # memory.size
            if not mod.has_memory or pc >= n or code[pc] != 0:
                raise Error("wasm validate: invalid memory.size")
            pc += 1
            stack.append(WASM_VAL_I32)
        elif op == 0x40:  # memory.grow
            if not mod.has_memory or pc >= n or code[pc] != 0:
                raise Error("wasm validate: invalid memory.grow")
            pc += 1
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            stack.append(WASM_VAL_I32)
        elif op == 0x41:  # i32.const
            _ = _val_read_i32_leb(code, pc)
            stack.append(WASM_VAL_I32)
        elif op == 0x42:  # i64.const
            _ = _val_read_i64_leb(code, pc)
            stack.append(WASM_VAL_I64)
        elif op == 0x43:  # f32.const
            if pc + 4 > n:
                raise Error("wasm validate: truncated f32.const")
            pc += 4
            stack.append(WASM_VAL_F32)
        elif op == 0x44:  # f64.const
            if pc + 8 > n:
                raise Error("wasm validate: truncated f64.const")
            pc += 8
            stack.append(WASM_VAL_F64)
        elif op == 0x45:  # i32.eqz
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            stack.append(WASM_VAL_I32)
        elif op >= 0x46 and op <= 0x4F:  # i32 relops
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            stack.append(WASM_VAL_I32)
        elif op == 0x50:  # i64.eqz
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I64)
            stack.append(WASM_VAL_I32)
        elif op >= 0x51 and op <= 0x5A:  # i64 relops
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I64)
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I64)
            stack.append(WASM_VAL_I32)
        elif op >= 0x5B and op <= 0x60:  # f32 relops
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F32)
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F32)
            stack.append(WASM_VAL_I32)
        elif op >= 0x61 and op <= 0x66:  # f64 relops
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F64)
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F64)
            stack.append(WASM_VAL_I32)
        elif op >= 0x67 and op <= 0x69:  # i32 clz/ctz/popcnt
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            stack.append(WASM_VAL_I32)
        elif op >= 0x6A and op <= 0x78:  # i32 binops
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            stack.append(WASM_VAL_I32)
        elif op >= 0x79 and op <= 0x7B:  # i64 clz/ctz/popcnt
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I64)
            stack.append(WASM_VAL_I64)
        elif op >= 0x7C and op <= 0x8A:  # i64 binops (including rotl/rotr)
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I64)
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I64)
            stack.append(WASM_VAL_I64)
        elif op >= 0x8B and op <= 0x91:  # f32 unops
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F32)
            stack.append(WASM_VAL_F32)
        elif op >= 0x92 and op <= 0x98:  # f32 binops
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F32)
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F32)
            stack.append(WASM_VAL_F32)
        elif op >= 0x99 and op <= 0x9F:  # f64 unops
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F64)
            stack.append(WASM_VAL_F64)
        elif op >= 0xA0 and op <= 0xA6:  # f64 binops
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F64)
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F64)
            stack.append(WASM_VAL_F64)
        elif op == 0xA7:  # i32.wrap_i64
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I64); stack.append(WASM_VAL_I32)
        elif op == 0xA8 or op == 0xA9:  # i32.trunc_f32_{s,u}
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F32); stack.append(WASM_VAL_I32)
        elif op == 0xAA or op == 0xAB:  # i32.trunc_f64_{s,u}
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F64); stack.append(WASM_VAL_I32)
        elif op == 0xAC or op == 0xAD:  # i64.extend_i32_{s,u}
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32); stack.append(WASM_VAL_I64)
        elif op == 0xAE or op == 0xAF:  # i64.trunc_f32_{s,u}
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F32); stack.append(WASM_VAL_I64)
        elif op == 0xB0 or op == 0xB1:  # i64.trunc_f64_{s,u}
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F64); stack.append(WASM_VAL_I64)
        elif op == 0xB2 or op == 0xB3:  # f32.convert_i32_{s,u}
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32); stack.append(WASM_VAL_F32)
        elif op == 0xB4 or op == 0xB5:  # f32.convert_i64_{s,u}
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I64); stack.append(WASM_VAL_F32)
        elif op == 0xB6:  # f32.demote_f64
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F64); stack.append(WASM_VAL_F32)
        elif op == 0xB7 or op == 0xB8:  # f64.convert_i32_{s,u}
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32); stack.append(WASM_VAL_F64)
        elif op == 0xB9 or op == 0xBA:  # f64.convert_i64_{s,u}
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I64); stack.append(WASM_VAL_F64)
        elif op == 0xBB:  # f64.promote_f32
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F32); stack.append(WASM_VAL_F64)
        elif op == 0xBC:  # i32.reinterpret_f32
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F32); stack.append(WASM_VAL_I32)
        elif op == 0xBD:  # i64.reinterpret_f64
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F64); stack.append(WASM_VAL_I64)
        elif op == 0xBE:  # f32.reinterpret_i32
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32); stack.append(WASM_VAL_F32)
        elif op == 0xBF:  # f64.reinterpret_i64
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I64); stack.append(WASM_VAL_F64)
        elif op == 0xC0 or op == 0xC1:  # Wasm 2.0 i32.extend{8,16}_s
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32); stack.append(WASM_VAL_I32)
        elif op >= 0xC2 and op <= 0xC4:  # Wasm 2.0 i64.extend{8,16,32}_s
            _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I64); stack.append(WASM_VAL_I64)
        elif op == 0xD0:  # ref.null t (Wasm 2.0)
            if pc >= n:
                raise Error("wasm validate: truncated ref.null type")
            var rt = code[pc]
            pc += 1
            if not _is_valid_wasm_reftype(rt):
                raise Error("wasm validate: invalid ref.null reftype")
            stack.append(rt)
        elif op == 0xD1:  # ref.is_null (Wasm 2.0)
            var got = _val_pop_any(stack, ctrl[top])
            if got != _WASM_VAL_UNKNOWN and not _is_valid_wasm_reftype(got):
                raise Error("wasm validate: ref.is_null expects reference type")
            stack.append(WASM_VAL_I32)
        elif op == 0xD2:  # ref.func x (Wasm 2.0)
            var fidx = Int(_val_read_u32_leb(code, pc))
            if fidx < 0 or fidx >= total_funcs:
                raise Error("wasm validate: ref.func index out of bounds")
            stack.append(WASM_VAL_FUNCREF)
        elif op == 0xFC:  # Wasm 2.0 saturating trunc, bulk memory & table ops
            var sub = Int(_val_read_u32_leb(code, pc))
            if sub == 0 or sub == 1:  # i32.trunc_sat_f32_{s,u}
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F32); stack.append(WASM_VAL_I32)
            elif sub == 2 or sub == 3:  # i32.trunc_sat_f64_{s,u}
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F64); stack.append(WASM_VAL_I32)
            elif sub == 4 or sub == 5:  # i64.trunc_sat_f32_{s,u}
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F32); stack.append(WASM_VAL_I64)
            elif sub == 6 or sub == 7:  # i64.trunc_sat_f64_{s,u}
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F64); stack.append(WASM_VAL_I64)
            elif sub == 8:  # memory.init dataidx 0x00
                if not mod.has_memory or mod.data_count < 0:
                    raise Error("wasm validate: memory.init requires memory and datacount section")
                var didx = Int(_val_read_u32_leb(code, pc))
                if didx < 0 or didx >= mod.data_count or pc >= n or code[pc] != 0:
                    raise Error("wasm validate: invalid memory.init immediate")
                pc += 1
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            elif sub == 9:  # data.drop dataidx
                if mod.data_count < 0:
                    raise Error("wasm validate: data.drop requires datacount section")
                var didx = Int(_val_read_u32_leb(code, pc))
                if didx < 0 or didx >= mod.data_count:
                    raise Error("wasm validate: data.drop index out of bounds")
            elif sub == 10:  # memory.copy
                if not mod.has_memory or pc + 2 > n or code[pc] != 0 or code[pc + 1] != 0:
                    raise Error("wasm validate: invalid memory.copy")
                pc += 2
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            elif sub == 11:  # memory.fill
                if not mod.has_memory or pc + 1 > n or code[pc] != 0:
                    raise Error("wasm validate: invalid memory.fill")
                pc += 1
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            elif sub == 12:  # table.init elemidx tblidx (Wasm 2.0)
                if not mod.has_table:
                    raise Error("wasm validate: table.init without declared table")
                var elem_idx = Int(_val_read_u32_leb(code, pc))
                var tbl_idx = Int(_val_read_u32_leb(code, pc))
                if tbl_idx != 0:
                    raise Error("wasm validate: table.init only supports table 0")
                if elem_idx < 0 or elem_idx >= len(mod.element_segments):
                    raise Error("wasm validate: table.init element index out of bounds")
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            elif sub == 13:  # elem.drop elemidx (Wasm 2.0)
                var elem_idx = Int(_val_read_u32_leb(code, pc))
                if elem_idx < 0 or elem_idx >= len(mod.element_segments):
                    raise Error("wasm validate: elem.drop element index out of bounds")
            elif sub == 14:  # table.copy dst_tbl src_tbl
                if not mod.has_table:
                    raise Error("wasm validate: table.copy without declared table")
                var dst_t = Int(_val_read_u32_leb(code, pc))
                var src_t = Int(_val_read_u32_leb(code, pc))
                if dst_t != 0 or src_t != 0:
                    raise Error("wasm validate: table.copy only supports table 0")
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            elif sub == 15:  # table.grow tbl
                if not mod.has_table:
                    raise Error("wasm validate: table.grow without declared table")
                var tidx = Int(_val_read_u32_leb(code, pc))
                if tidx != 0:
                    raise Error("wasm validate: table.grow only supports table 0")
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_FUNCREF)
                stack.append(WASM_VAL_I32)
            elif sub == 16:  # table.size tbl
                if not mod.has_table:
                    raise Error("wasm validate: table.size without declared table")
                var tidx = Int(_val_read_u32_leb(code, pc))
                if tidx != 0:
                    raise Error("wasm validate: table.size only supports table 0")
                stack.append(WASM_VAL_I32)
            elif sub == 17:  # table.fill tbl
                if not mod.has_table:
                    raise Error("wasm validate: table.fill without declared table")
                var tidx = Int(_val_read_u32_leb(code, pc))
                if tidx != 0:
                    raise Error("wasm validate: table.fill only supports table 0")
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_FUNCREF)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            else:
                raise Error("wasm validate: unsupported 0xFC sub-opcode " + String(sub))
        elif op == 0xFD:  # Wasm 2.0 SIMD `v128` core subset
            var sub = Int(_val_read_u32_leb(code, pc))
            if sub == 0:  # v128.load
                if not mod.has_memory:
                    raise Error("wasm validate: v128.load without declared memory")
                var align = Int(_val_read_u32_leb(code, pc))
                _ = _val_read_u32_leb(code, pc)
                if align > 4:
                    raise Error("wasm validate: v128.load alignment > 4")
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                stack.append(WASM_VAL_V128)
            elif sub == 11:  # v128.store
                if not mod.has_memory:
                    raise Error("wasm validate: v128.store without declared memory")
                var align = Int(_val_read_u32_leb(code, pc))
                _ = _val_read_u32_leb(code, pc)
                if align > 4:
                    raise Error("wasm validate: v128.store alignment > 4")
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_V128)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
            elif sub == 12:  # v128.const
                if pc + 16 > n:
                    raise Error("wasm validate: truncated v128.const")
                pc += 16
                stack.append(WASM_VAL_V128)
            elif sub == 17:  # i32x4.splat
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32)
                stack.append(WASM_VAL_V128)
            elif sub == 19:  # f32x4.splat
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_F32)
                stack.append(WASM_VAL_V128)
            elif sub == 27 or sub == 31:  # i32x4.extract_lane / f32x4.extract_lane
                if pc >= n:
                    raise Error("wasm validate: truncated SIMD extract_lane immediate")
                var lane = Int(code[pc])
                pc += 1
                if lane >= 4:
                    raise Error("wasm validate: SIMD lane index >= 4")
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_V128)
                stack.append(WASM_VAL_I32 if sub == 27 else WASM_VAL_F32)
            elif sub == 28 or sub == 32:  # i32x4.replace_lane / f32x4.replace_lane
                if pc >= n:
                    raise Error("wasm validate: truncated SIMD replace_lane immediate")
                var lane = Int(code[pc])
                pc += 1
                if lane >= 4:
                    raise Error("wasm validate: SIMD lane index >= 4")
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_I32 if sub == 28 else WASM_VAL_F32)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_V128)
                stack.append(WASM_VAL_V128)
            elif sub == 77 or sub == 224 or sub == 225 or sub == 227:
                # v128.not / f32x4.abs / f32x4.neg / f32x4.sqrt
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_V128)
                stack.append(WASM_VAL_V128)
            elif (
                sub == 78
                or sub == 80
                or sub == 81
                or sub == 174
                or sub == 177
                or sub == 181
                or (sub >= 228 and sub <= 233)
            ):
                # v128.{and,or,xor}, i32x4.{add,sub,mul}, f32x4.{add,sub,mul,div,min,max}
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_V128)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_V128)
                stack.append(WASM_VAL_V128)
            elif sub == 82:  # v128.bitselect
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_V128)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_V128)
                _ = _val_pop_expect(stack, ctrl[top], WASM_VAL_V128)
                stack.append(WASM_VAL_V128)
            else:
                raise Error("wasm validate: unsupported 0xFD SIMD sub-opcode " + String(sub))
        else:
            raise Error("wasm validate: unsupported or unknown opcode 0x" + String(Int(op)))

    if len(ctrl) != 0:
        raise Error("wasm validate: unclosed function or block in func " + String(func_idx))


def _index_wasm_control_flow(mut body: WasmFuncBody) raises:
    """Pre-indexes `block`/`loop`/`if`/`else`/`end` jump targets for O(1) runtime branching."""
    var n = len(body.code)
    body.jump_else = List[Int32](length=n, fill=-1)
    body.jump_end = List[Int32](length=n, fill=-1)
    var stack_pc = List[Int]()
    var stack_kind = List[UInt8]()  # 0x02 block, 0x03 loop, 0x04 if
    var pc = 0
    while pc < n:
        var op_pc = pc
        var op = body.code[pc]
        pc += 1
        if op == 0x02 or op == 0x03 or op == 0x04:  # block / loop / if (s33 multi-value blocktype)
            if pc >= n:
                raise Error("wasm: truncated block type")
            var b0 = body.code[pc]
            if b0 == WASM_BLOCK_VOID or _is_valid_wasm_valtype(b0):
                pc += 1
            else:
                _ = _val_read_s33_leb(body.code, pc)
            stack_pc.append(op_pc)
            stack_kind.append(op)
        elif op == 0x05:  # else
            if len(stack_pc) == 0 or stack_kind[len(stack_kind) - 1] != 0x04:
                raise Error("wasm: unmatched else opcode")
            var if_pc = stack_pc[len(stack_pc) - 1]
            body.jump_else[if_pc] = Int32(pc)
        elif op == 0x0B:  # end
            if len(stack_pc) == 0:
                # Function-level closing end
                if pc != n:
                    raise Error("wasm: trailing bytes after function end")
                break
            var open_pc = stack_pc.pop()
            _ = stack_kind.pop()
            body.jump_end[open_pc] = Int32(pc)
        elif (
            op == 0x0C
            or op == 0x0D
            or op == 0x10
            or op == 0x12
            or (op >= 0x20 and op <= 0x26)
            or op == 0xD2
        ):
            _ = _val_read_u32_leb(body.code, pc)
        elif op == 0xD0:  # ref.null
            if pc >= n:
                raise Error("wasm: truncated ref.null immediate")
            pc += 1
        elif op == 0x11 or op == 0x13:  # call_indirect / return_call_indirect: type_idx, table_idx
            _ = _val_read_u32_leb(body.code, pc)
            _ = _val_read_u32_leb(body.code, pc)
        elif op == 0x1C:  # select t*
            var nv = Int(_val_read_u32_leb(body.code, pc))
            if pc + nv > n:
                raise Error("wasm: truncated typed select immediate")
            pc += nv
        elif op == 0x0E:  # br_table
            var cnt = Int(_val_read_u32_leb(body.code, pc))
            if cnt < 0 or cnt >= n - pc or cnt > 16384:
                raise Error("wasm validate: br_table count out of bounds")
            for _ in range(cnt + 1):
                _ = _val_read_u32_leb(body.code, pc)
        elif op >= 0x28 and op <= 0x3E:  # memarg: align, offset
            _ = _val_read_u32_leb(body.code, pc)
            _ = _val_read_u32_leb(body.code, pc)
        elif op == 0x3F or op == 0x40:  # memory.size / memory.grow
            if pc >= n:
                raise Error("wasm: truncated memory op")
            pc += 1
        elif op == 0x41:  # i32.const
            _ = _val_read_i32_leb(body.code, pc)
        elif op == 0x42:  # i64.const
            _ = _val_read_i64_leb(body.code, pc)
        elif op == 0x43:  # f32.const
            if pc + 4 > n:
                raise Error("wasm: truncated f32.const")
            pc += 4
        elif op == 0x44:  # f64.const
            if pc + 8 > n:
                raise Error("wasm: truncated f64.const")
            pc += 8
        elif op == 0xFC:  # Wasm 2.0 prefix
            var sub = Int(_val_read_u32_leb(body.code, pc))
            if sub == 8:  # memory.init dataidx 0x00
                _ = _val_read_u32_leb(body.code, pc)
                if pc >= n:
                    raise Error("wasm: truncated memory.init immediate")
                pc += 1
            elif sub == 9 or sub == 13 or (sub >= 15 and sub <= 17):  # data.drop / elem.drop / table.grow / table.size / table.fill
                _ = _val_read_u32_leb(body.code, pc)
            elif sub == 10:
                if pc + 2 > n:
                    raise Error("wasm: truncated memory.copy immediate")
                pc += 2
            elif sub == 11:
                if pc + 1 > n:
                    raise Error("wasm: truncated memory.fill immediate")
                pc += 1
            elif sub == 12 or sub == 14:  # table.init / table.copy
                _ = _val_read_u32_leb(body.code, pc)
                _ = _val_read_u32_leb(body.code, pc)
        elif op == 0xFD:  # Wasm 2.0 SIMD prefix
            var sub = Int(_val_read_u32_leb(body.code, pc))
            if sub == 0 or sub == 11:
                _ = _val_read_u32_leb(body.code, pc)
                _ = _val_read_u32_leb(body.code, pc)
            elif sub == 12 or sub == 13:
                if pc + 16 > n:
                    raise Error("wasm: truncated v128.const/shuffle immediate")
                pc += 16
            elif sub >= 21 and sub <= 34:
                if pc >= n:
                    raise Error("wasm: truncated SIMD lane immediate")
                pc += 1
    if len(stack_pc) != 0:
        raise Error("wasm: unclosed block/loop/if in function body")


struct WasmModule(Copyable, Movable):
    """Parsed & validated Wasm 2.0 binary module."""
    var valid: Bool
    var types: List[WasmFuncType]
    var imports: List[WasmImport]
    var func_type_indices: List[Int]
    var functions: List[WasmFuncBody]
    var globals: List[WasmGlobalDef]
    var n_imported_globals: Int
    var exports: Dict[String, Int]  # exported function name -> global func index
    var initial_mem_pages: Int
    var max_mem_pages: Int
    var has_memory: Bool
    var data_segments: List[WasmDataSegment]
    var data_count: Int
    var has_table: Bool
    var initial_table_size: Int
    var max_table_size: Int
    var element_segments: List[WasmElementSegment]
    var start_func_idx: Int

    def __init__(out self):
        self.valid = False
        self.types = List[WasmFuncType]()
        self.imports = List[WasmImport]()
        self.func_type_indices = List[Int]()
        self.functions = List[WasmFuncBody]()
        self.globals = List[WasmGlobalDef]()
        self.n_imported_globals = 0
        self.exports = Dict[String, Int]()
        self.initial_mem_pages = 0
        self.max_mem_pages = 0
        self.has_memory = False
        self.data_segments = List[WasmDataSegment]()
        self.data_count = -1
        self.has_table = False
        self.initial_table_size = 0
        self.max_table_size = 0
        self.element_segments = List[WasmElementSegment]()
        self.start_func_idx = -1

    def __init__(out self, *, copy: Self):
        self.valid = copy.valid
        self.types = copy.types.copy()
        self.imports = copy.imports.copy()
        self.func_type_indices = copy.func_type_indices.copy()
        self.functions = copy.functions.copy()
        self.globals = copy.globals.copy()
        self.n_imported_globals = copy.n_imported_globals
        self.exports = copy.exports.copy()
        self.initial_mem_pages = copy.initial_mem_pages
        self.max_mem_pages = copy.max_mem_pages
        self.has_memory = copy.has_memory
        self.data_segments = copy.data_segments.copy()
        self.data_count = copy.data_count
        self.has_table = copy.has_table
        self.initial_table_size = copy.initial_table_size
        self.max_table_size = copy.max_table_size
        self.element_segments = copy.element_segments.copy()
        self.start_func_idx = copy.start_func_idx

    @staticmethod
    def parse(wasm_bytes: List[UInt8], max_allowed_pages: Int = MOD_MAX_MEMORY_PAGES) raises -> Self:
        if len(wasm_bytes) < 8:
            raise Error("wasm: module smaller than 8-byte header")
        if (
            wasm_bytes[0] != 0x00
            or wasm_bytes[1] != 0x61
            or wasm_bytes[2] != 0x73
            or wasm_bytes[3] != 0x6D
            or wasm_bytes[4] != 0x01
            or wasm_bytes[5] != 0x00
            or wasm_bytes[6] != 0x00
            or wasm_bytes[7] != 0x00
        ):
            raise Error("wasm: invalid \\0asm v1 binary header")

        var mod = Self()
        var r = _WasmBinReader(wasm_bytes)
        r.pos = 8
        var page_cap = min(max(1, max_allowed_pages), MOD_MAX_MEMORY_PAGES)
        var last_sec_order = 0
        var seen_export_names = Dict[String, Bool]()

        while r.remaining() > 0:
            var sec_id = r.read_u8()
            var sec_size = Int(r.read_u32_leb())
            if sec_size < 0 or sec_size > r.remaining():
                raise Error("wasm: section length exceeds module bounds")
            var sec_end = r.pos + sec_size

            if sec_id != WASM_SEC_CUSTOM:
                if sec_id > WASM_SEC_DATACOUNT:
                    raise Error("wasm: unknown section id " + String(Int(sec_id)))
                # Wasm 2.0 order: 1..9, 12 (DataCount), 10 (Code), 11 (Data)
                var sec_order: Int
                if sec_id <= 9:
                    sec_order = Int(sec_id)
                elif sec_id == WASM_SEC_DATACOUNT:
                    sec_order = 10
                elif sec_id == WASM_SEC_CODE:
                    sec_order = 11
                else:
                    sec_order = 12
                if sec_order <= last_sec_order:
                    raise Error("wasm: out-of-order or duplicate section id " + String(Int(sec_id)))
                last_sec_order = sec_order

            if sec_id == WASM_SEC_CUSTOM:
                r.pos = sec_end
            elif sec_id == WASM_SEC_TYPE:
                var cnt = Int(r.read_u32_leb())
                for _ in range(cnt):
                    var form = r.read_u8()
                    if form != 0x60:
                        raise Error("wasm: unsupported type form")
                    var ft = WasmFuncType()
                    var n_p = Int(r.read_u32_leb())
                    for _ in range(n_p):
                        var pt = r.read_u8()
                        if not _is_valid_wasm_valtype(pt):
                            raise Error("wasm: invalid type param valtype")
                        ft.params.append(pt)
                    var n_r = Int(r.read_u32_leb())
                    for _ in range(n_r):
                        var rt = r.read_u8()
                        if not _is_valid_wasm_valtype(rt):
                            raise Error("wasm: invalid type result valtype")
                        ft.results.append(rt)
                    mod.types.append(ft^)
            elif sec_id == WASM_SEC_IMPORT:
                var cnt = Int(r.read_u32_leb())
                for _ in range(cnt):
                    var mname = r.read_name()
                    var fname = r.read_name()
                    var kind = r.read_u8()
                    if kind == 0x00:  # func import
                        var tidx = Int(r.read_u32_leb())
                        if tidx < 0 or tidx >= len(mod.types):
                            raise Error("wasm: import references invalid type index")
                        var hid = _resolve_wasm_host_import(fname)
                        _validate_wasm_host_import_sig(hid, mod.types[tidx])
                        mod.imports.append(WasmImport(mname, fname, kind, tidx, hid))
                    elif kind == 0x01:  # table import
                        if mod.has_table:
                            raise Error("wasm: duplicate table declaration")
                        var elem_ty = r.read_u8()
                        if elem_ty != WASM_ELEM_FUNCREF:
                            raise Error("wasm: unsupported imported table element type")
                        var flags = r.read_u8()
                        if flags > 1:
                            raise Error("wasm: invalid imported table limits flags")
                        var init_t = Int(r.read_u32_leb())
                        var max_t = Int(r.read_u32_leb()) if (flags & 1) != 0 else MOD_MAX_TABLE_ENTRIES
                        if (flags & 1) != 0 and max_t < init_t:
                            raise Error("wasm: imported table limits max < min")
                        if init_t < 0 or init_t > MOD_MAX_TABLE_ENTRIES:
                            raise Error("wasm: imported table size exceeds cap")
                        mod.has_table = True
                        mod.initial_table_size = init_t
                        mod.max_table_size = min(max(init_t, max_t), MOD_MAX_TABLE_ENTRIES)
                    elif kind == 0x02:  # memory import
                        if mod.has_memory:
                            raise Error("wasm: duplicate memory declaration")
                        var flags = r.read_u8()
                        if flags > 1:
                            raise Error("wasm: invalid imported memory limits flags")
                        var init_p = Int(r.read_u32_leb())
                        var max_p = Int(r.read_u32_leb()) if (flags & 1) != 0 else page_cap
                        if (flags & 1) != 0 and max_p < init_p:
                            raise Error("wasm: imported memory limits max < min")
                        if init_p < 0 or init_p > page_cap:
                            raise Error("wasm: imported memory exceeds manifest page cap")
                        mod.has_memory = True
                        mod.initial_mem_pages = init_p
                        mod.max_mem_pages = min(max_p, page_cap)
                    elif kind == 0x03:  # global import (Wasm 2.0)
                        var gvt = r.read_u8()
                        if not _is_valid_wasm_valtype(gvt):
                            raise Error("wasm: invalid imported global valtype")
                        var gmut_b = r.read_u8()
                        if gmut_b != 0 and gmut_b != 1:
                            raise Error("wasm: invalid imported global mutability flag")
                        mod.globals.append(
                            WasmGlobalDef(gvt, gmut_b == 1, _wasm_default_val(gvt), True)
                        )
                        mod.n_imported_globals += 1
                    else:
                        raise Error("wasm: unsupported import kind " + String(Int(kind)))
            elif sec_id == WASM_SEC_FUNCTION:
                var cnt = Int(r.read_u32_leb())
                for _ in range(cnt):
                    var tidx = Int(r.read_u32_leb())
                    if tidx < 0 or tidx >= len(mod.types):
                        raise Error("wasm: function references invalid type index")
                    mod.func_type_indices.append(tidx)
            elif sec_id == WASM_SEC_TABLE:
                var cnt = Int(r.read_u32_leb())
                if cnt > 1 or (cnt == 1 and mod.has_table):
                    raise Error("wasm: duplicate or multiple function tables")
                if cnt == 1:
                    var elem_ty = r.read_u8()
                    if elem_ty != WASM_ELEM_FUNCREF:
                        raise Error("wasm: unsupported table element type")
                    var flags = r.read_u8()
                    if flags > 1:
                        raise Error("wasm: invalid table limits flags")
                    var init_t = Int(r.read_u32_leb())
                    var max_t = Int(r.read_u32_leb()) if (flags & 1) != 0 else MOD_MAX_TABLE_ENTRIES
                    if (flags & 1) != 0 and max_t < init_t:
                        raise Error("wasm: table limits max < min")
                    if init_t < 0 or init_t > MOD_MAX_TABLE_ENTRIES:
                        raise Error("wasm: initial table size exceeds cap")
                    mod.has_table = True
                    mod.initial_table_size = init_t
                    mod.max_table_size = min(max(init_t, max_t), MOD_MAX_TABLE_ENTRIES)
            elif sec_id == WASM_SEC_MEMORY:
                var cnt = Int(r.read_u32_leb())
                if cnt > 1 or (cnt == 1 and mod.has_memory):
                    raise Error("wasm: duplicate or multiple linear memories")
                if cnt == 1:
                    var flags = r.read_u8()
                    if flags > 1:
                        raise Error("wasm: invalid memory limits flags")
                    var init_p = Int(r.read_u32_leb())
                    var max_p = Int(r.read_u32_leb()) if (flags & 1) != 0 else page_cap
                    if (flags & 1) != 0 and max_p < init_p:
                        raise Error("wasm: memory limits max < min")
                    if init_p < 0 or init_p > page_cap:
                        raise Error("wasm: initial linear memory exceeds manifest cap")
                    mod.has_memory = True
                    mod.initial_mem_pages = init_p
                    mod.max_mem_pages = min(max(init_p, max_p), page_cap)
            elif sec_id == WASM_SEC_GLOBAL:
                var cnt = Int(r.read_u32_leb())
                for _ in range(cnt):
                    var vt = r.read_u8()
                    if not _is_valid_wasm_valtype(vt):
                        raise Error("wasm: invalid global valtype")
                    var mut_b = r.read_u8()
                    if mut_b != 0 and mut_b != 1:
                        raise Error("wasm: invalid global mutability flag")
                    var mut_flag = mut_b == 1
                    var init_val = _eval_wasm_const_expr(r, mod.globals, vt)
                    mod.globals.append(WasmGlobalDef(vt, mut_flag, init_val, False))
            elif sec_id == WASM_SEC_EXPORT:
                var cnt = Int(r.read_u32_leb())
                for _ in range(cnt):
                    var ename = r.read_name()
                    if seen_export_names.get(ename):
                        raise Error("wasm: duplicate export name: " + ename)
                    seen_export_names[ename] = True
                    var kind = r.read_u8()
                    var idx = Int(r.read_u32_leb())
                    if kind == 0x00:  # exported function
                        mod.exports[ename] = idx
                    elif kind == 0x01:  # exported table
                        if not mod.has_table or idx != 0:
                            raise Error("wasm: exported table index out of bounds")
                    elif kind == 0x02:  # exported memory
                        if not mod.has_memory or idx != 0:
                            raise Error("wasm: exported memory index out of bounds")
                    elif kind == 0x03:  # exported global
                        if idx < 0 or idx >= len(mod.globals):
                            raise Error("wasm: exported global index out of bounds")
                    else:
                        raise Error("wasm: invalid export kind " + String(Int(kind)))
            elif sec_id == WASM_SEC_START:
                mod.start_func_idx = Int(r.read_u32_leb())
            elif sec_id == WASM_SEC_ELEMENT:
                var cnt = Int(r.read_u32_leb())
                for _ in range(cnt):
                    var eflags = Int(r.read_u32_leb())
                    if eflags < 0 or eflags > 7:
                        raise Error("wasm: unsupported element segment flags " + String(eflags))
                    var is_passive = (eflags & 1) != 0 and (eflags & 2) == 0
                    var is_declarative = (eflags & 1) != 0 and (eflags & 2) != 0
                    var is_active = (eflags & 1) == 0
                    var has_explicit_tbl = eflags == 2 or eflags == 6
                    var uses_exprs = (eflags & 4) != 0
                    var tbl_idx = 0
                    var off = 0
                    if is_active:
                        if has_explicit_tbl:
                            tbl_idx = Int(r.read_u32_leb())
                        if tbl_idx != 0 or not mod.has_table:
                            raise Error("wasm: active element segment requires declared table 0")
                        var off_val = _eval_wasm_const_expr(r, mod.globals, WASM_VAL_I32)
                        off = Int(off_val.as_i32())
                    if (eflags & 3) != 0:
                        var elemkind_or_rt = r.read_u8()
                        if uses_exprs:
                            if elemkind_or_rt != WASM_VAL_FUNCREF:
                                raise Error("wasm: unsupported element segment reftype")
                        else:
                            if elemkind_or_rt != 0x00:
                                raise Error("wasm: unsupported element kind")
                    var n_fn = Int(r.read_u32_leb())
                    if n_fn < 0 or n_fn > MOD_MAX_TABLE_ENTRIES:
                        raise Error("wasm: element segment function count out of bounds")
                    var fidxs = List[Int](capacity=n_fn)
                    if uses_exprs:
                        for _ in range(n_fn):
                            var rv = _eval_wasm_const_expr(r, mod.globals, WASM_VAL_FUNCREF)
                            fidxs.append(Int(Int64(rv.bits)))
                    else:
                        for _ in range(n_fn):
                            fidxs.append(Int(r.read_u32_leb()))
                    var emode: UInt8 = WASM_ELEM_MODE_ACTIVE
                    if is_passive:
                        emode = WASM_ELEM_MODE_PASSIVE
                    elif is_declarative:
                        emode = WASM_ELEM_MODE_DECLARATIVE
                    mod.element_segments.append(WasmElementSegment(tbl_idx, off, fidxs^, emode))
            elif sec_id == WASM_SEC_DATACOUNT:
                mod.data_count = Int(r.read_u32_leb())
            elif sec_id == WASM_SEC_CODE:
                var cnt = Int(r.read_u32_leb())
                if cnt != len(mod.func_type_indices):
                    raise Error("wasm: code section count mismatches function section")
                for fi in range(cnt):
                    var bsize = Int(r.read_u32_leb())
                    if bsize <= 0 or r.pos + bsize > sec_end:
                        raise Error("wasm: function body size out of bounds")
                    var body_end = r.pos + bsize
                    var fb = WasmFuncBody(mod.func_type_indices[fi])
                    var local_decls = Int(r.read_u32_leb())
                    for _ in range(local_decls):
                        var n_loc = Int(r.read_u32_leb())
                        var lt = r.read_u8()
                        if n_loc < 0 or len(fb.local_types) + n_loc > 4096:
                            raise Error("wasm: excessive local count")
                        for _ in range(n_loc):
                            fb.local_types.append(lt)
                    var code_len = body_end - r.pos
                    fb.code = r.read_bytes(code_len)
                    _index_wasm_control_flow(fb)
                    mod.functions.append(fb^)
            elif sec_id == WASM_SEC_DATA:
                var cnt = Int(r.read_u32_leb())
                for _ in range(cnt):
                    var dflags = Int(r.read_u32_leb())
                    if dflags == 0 or dflags == 2:  # active data segment
                        if dflags == 2:
                            var mem_idx = Int(r.read_u32_leb())
                            if mem_idx != 0:
                                raise Error("wasm: only memory 0 is supported in data segments")
                        if not mod.has_memory:
                            raise Error("wasm: active data segment without declared memory")
                        var off_val = _eval_wasm_const_expr(r, mod.globals, WASM_VAL_I32)
                        var off = Int(off_val.as_i32())
                        var dlen = Int(r.read_u32_leb())
                        var dbytes = r.read_bytes(dlen)
                        mod.data_segments.append(WasmDataSegment(off, dbytes^, False))
                    elif dflags == 1:  # Wasm 2.0 passive data segment
                        var dlen = Int(r.read_u32_leb())
                        var dbytes = r.read_bytes(dlen)
                        mod.data_segments.append(WasmDataSegment(0, dbytes^, True))
                    else:
                        raise Error("wasm: unsupported data segment flags " + String(dflags))

            if r.pos > sec_end:
                raise Error("wasm: section overrun")
            if r.pos != sec_end:
                r.pos = sec_end

        if len(mod.functions) != len(mod.func_type_indices):
            raise Error("wasm: missing code section for declared functions")
        if mod.data_count >= 0 and len(mod.data_segments) != mod.data_count:
            raise Error("wasm: data section count mismatches datacount section")
        var total_funcs = len(mod.imports) + len(mod.functions)
        if mod.start_func_idx >= 0:
            if mod.start_func_idx >= total_funcs:
                raise Error("wasm: start function index out of bounds")
            var st_tidx = (
                mod.imports[mod.start_func_idx].type_idx
                if mod.start_func_idx < len(mod.imports)
                else mod.func_type_indices[mod.start_func_idx - len(mod.imports)]
            )
            if len(mod.types[st_tidx].params) != 0 or len(mod.types[st_tidx].results) != 0:
                raise Error("wasm: start function must have signature () -> ()")
        for gi in range(len(mod.globals)):
            if mod.globals[gi].val_type == WASM_VAL_FUNCREF:
                var rf = Int(Int64(mod.globals[gi].init_val.bits))
                if rf != -1 and (rf < 0 or rf >= total_funcs):
                    raise Error("wasm: global funcref init out of bounds")
        for ex_item in mod.exports.items():
            if ex_item.value < 0 or ex_item.value >= total_funcs:
                raise Error("wasm: exported function index out of bounds: " + ex_item.key)
        for ei in range(len(mod.element_segments)):
            ref eseg = mod.element_segments[ei]
            if eseg.mode == WASM_ELEM_MODE_ACTIVE:
                if eseg.offset < 0 or eseg.offset + len(eseg.func_indices) > mod.initial_table_size:
                    raise Error("wasm: element segment exceeds initial table size")
            for fi_k in range(len(eseg.func_indices)):
                var fn_idx = eseg.func_indices[fi_k]
                if fn_idx != -1 and (fn_idx < 0 or fn_idx >= total_funcs):
                    raise Error("wasm: element segment function index out of bounds")
        for fi in range(len(mod.functions)):
            _validate_wasm_func_body(mod, fi, mod.functions[fi])

        mod.valid = True
        return mod^


# ---------------------------------------------------------------------------
# Internal Wasm32 Control-Flow Label & Call Frame State
# ---------------------------------------------------------------------------

@fieldwise_init
struct _WasmLabel(Copyable, ImplicitlyCopyable, Movable):
    var kind: UInt8        # 0x02 block, 0x03 loop, 0x04 if
    var start_pc: Int      # branch target for loop
    var end_pc: Int        # branch target for block/if
    var stack_height: Int  # operand stack base below block params
    var param_arity: Int   # label arity when branching to loop
    var result_arity: Int  # label arity when branching to block/if or exiting end


struct _WasmFrame(Copyable, Movable):
    var func_idx: Int        # local function index (after imports)
    var pc: Int
    var locals: List[WasmVal]
    var labels: List[_WasmLabel]
    var stack_base: Int
    var result_arity: Int

    def __init__(out self, func_idx: Int, var locals: List[WasmVal], stack_base: Int, result_arity: Int):
        self.func_idx = func_idx
        self.pc = 0
        self.locals = locals^
        self.labels = List[_WasmLabel]()
        self.stack_base = stack_base
        self.result_arity = result_arity

    def __init__(out self, *, copy: Self):
        self.func_idx = copy.func_idx
        self.pc = copy.pc
        self.locals = copy.locals.copy()
        self.labels = copy.labels.copy()
        self.stack_base = copy.stack_base
        self.result_arity = copy.result_arity


# ---------------------------------------------------------------------------
# ModSandboxVm — Unified Sandboxed Wasm32 + Legacy Register VM
# ---------------------------------------------------------------------------

comptime MOD_MAX_HOST_SLOTS: Int = 16


@fieldwise_init
struct _ModHostWorldSlot(Copyable, ImplicitlyCopyable, Movable):
    """Bounds-checked generational host handle slot binding an ECS `World` for one sandbox call."""
    var world_addr: Int
    var generation: UInt32
    var active: Bool


# ---------------------------------------------------------------------------
# Wasm 2.0 Bit-Count, IEEE-754 Nearest-Even & Native JIT C-ABI Callbacks
# ---------------------------------------------------------------------------

def _clz32(x: UInt32) -> Int32:
    if x == 0:
        return 32
    var n: Int32 = 0
    var v = x
    while (v & UInt32(0x80000000)) == 0:
        n += 1
        v <<= 1
    return n


def _ctz32(x: UInt32) -> Int32:
    if x == 0:
        return 32
    var n: Int32 = 0
    var v = x
    while (v & 1) == 0:
        n += 1
        v >>= 1
    return n


def _popcnt32(x: UInt32) -> Int32:
    var n: Int32 = 0
    var v = x
    while v != 0:
        v &= v - 1
        n += 1
    return n


def _clz64(x: UInt64) -> Int64:
    if x == 0:
        return 64
    var n: Int64 = 0
    var v = x
    while (v & UInt64(0x8000000000000000)) == 0:
        n += 1
        v <<= 1
    return n


def _ctz64(x: UInt64) -> Int64:
    if x == 0:
        return 64
    var n: Int64 = 0
    var v = x
    while (v & 1) == 0:
        n += 1
        v >>= 1
    return n


def _popcnt64(x: UInt64) -> Int64:
    var n: Int64 = 0
    var v = x
    while v != 0:
        v &= v - 1
        n += 1
    return n


def _nearest_f32(a: Float32) -> Float32:
    """IEEE-754 round-to-nearest-ties-to-even preserving -0.0 sign bit (matching ARM64 FRINTN / x86 ROUNDSS)."""
    if not isfinite(a) or a == Float32(0.0):
        return a
    var sign_bit = f32_bits(a) & UInt32(0x80000000)
    var f = floor(a)
    var diff = a - f
    var res: Float32
    if diff < Float32(0.5):
        res = f
    elif diff > Float32(0.5):
        res = f + Float32(1.0)
    else:
        var half = f * Float32(0.5)
        res = f if floor(half) == half else f + Float32(1.0)
    if res == Float32(0.0):
        return f32_from_bits(sign_bit)
    return res


def _nearest_f64(a: Float64) -> Float64:
    """IEEE-754 round-to-nearest-ties-to-even preserving -0.0 sign bit (matching ARM64 FRINTN / x86 ROUNDSD)."""
    if not isfinite(a) or a == 0.0:
        return a
    var sign_bit = f64_bits(a) & UInt64(0x8000000000000000)
    var f = floor(a)
    var diff = a - f
    var res: Float64
    if diff < 0.5:
        res = f
    elif diff > 0.5:
        res = f + 1.0
    else:
        var half = f * 0.5
        res = f if floor(half) == half else f + 1.0
    if res == 0.0:
        return f64_from_bits(sign_bit)
    return res


def _wasm_f32_min(a: Float32, b: Float32) -> Float32:
    if is_nan(a) or is_nan(b):
        return quiet_nan()
    if a == b:
        return f32_from_bits(f32_bits(a) | f32_bits(b))
    return a if a < b else b


def _wasm_f32_max(a: Float32, b: Float32) -> Float32:
    if is_nan(a) or is_nan(b):
        return quiet_nan()
    if a == b:
        return f32_from_bits(f32_bits(a) & f32_bits(b))
    return a if a > b else b


def _wasm_f64_min(a: Float64, b: Float64) -> Float64:
    if is_nan_f64(a) or is_nan_f64(b):
        return quiet_nan_f64()
    if a == b:
        return f64_from_bits(f64_bits(a) | f64_bits(b))
    return a if a < b else b


def _wasm_f64_max(a: Float64, b: Float64) -> Float64:
    if is_nan_f64(a) or is_nan_f64(b):
        return quiet_nan_f64()
    if a == b:
        return f64_from_bits(f64_bits(a) & f64_bits(b))
    return a if a > b else b


comptime _ModJitHostCallFn = def(Int, Int, Int) thin abi("C") -> Int
comptime _ModJitMemGrowFn = def(Int, UInt32) thin abi("C") -> Int32
comptime _ModJitMemBulkFn = def(Int, UInt64, UInt32, UInt32, UInt32) thin abi("C") -> UInt64


def _mod_jit_host_call_cb(ctx_addr: Int, import_idx: Int, vstack_sp: Int) abi("C") -> Int:
    """C-ABI bridge invoked directly from native ARM64/x86_64 JIT code on host imports."""
    ref ctx = Pointer[WasmJitCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref vm = Pointer[ModSandboxVm, MutAnyOrigin](unsafe_from_address=ctx.vm_addr)[unsafe_offset=0]
    if import_idx < 0 or import_idx >= len(vm.module.imports):
        ctx.trap_code = UInt64(TRAP_BOUNDS)
        return vstack_sp
    # Sync JIT shadow globals -> vm.globals before host call (supports reentrant exports / inspection)
    var n_globs = min(len(vm.globals), len(vm._jit_globals))
    for gi in range(n_globs):
        vm.globals[gi].bits = vm._jit_globals[gi]
    ref imp = vm.module.imports[import_idx]
    if imp.type_idx < 0 or imp.type_idx >= len(vm.module.types):
        ctx.trap_code = UInt64(TRAP_BOUNDS)
        return vstack_sp
    ref ft = vm.module.types[imp.type_idx]
    var n_params = len(ft.params)
    var n_results = len(ft.results)
    var out_sp = vstack_sp - n_params * 8
    var vstack_base = ctx.args_ptr
    var vstack_limit = vstack_base + JIT_VSTACK_SLOTS * 8
    if (
        vstack_sp < vstack_base
        or vstack_sp > vstack_limit
        or out_sp < vstack_base
        or out_sp + n_results * 8 > vstack_limit
    ):
        ctx.trap_code = UInt64(TRAP_STACK_OVERFLOW)
        return vstack_sp
    var tmp_stack = List[WasmVal](capacity=max(4, n_params + n_results))
    var sp_ptr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=out_sp)
    for i in range(n_params):
        tmp_stack.append(WasmVal(ft.params[i], sp_ptr[unsafe_offset=i]))

    var host_fuel = Int(ctx.fuel)
    var trap: Int
    if ctx.exposed_tids_addr != 0:
        ref tids = Pointer[List[Int], ImmAnyOrigin](unsafe_from_address=ctx.exposed_tids_addr)[unsafe_offset=0]
        trap = vm._invoke_wasm_host(imp.host_id, tmp_stack, Int(ctx.host_handle), tids, host_fuel)
    else:
        trap = vm._invoke_wasm_host(imp.host_id, tmp_stack, Int(ctx.host_handle), List[Int](), host_fuel)
    ctx.fuel = Int64(host_fuel)

    # Sync vm.globals -> JIT shadow globals after host call
    for gi in range(n_globs):
        vm._jit_globals[gi] = vm.globals[gi].bits
    ctx.mem_base = Int(vm.memory.unsafe_ptr()) if len(vm.memory) > 0 else 0
    ctx.mem_size = UInt64(len(vm.memory))
    if trap != TRAP_NONE:
        ctx.trap_code = UInt64(trap)
        return out_sp
    if out_sp + len(tmp_stack) * 8 > vstack_limit:
        ctx.trap_code = UInt64(TRAP_STACK_OVERFLOW)
        return vstack_sp
    var out_ptr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=out_sp)
    for r in range(len(tmp_stack)):
        out_ptr[unsafe_offset=r] = tmp_stack[r].bits
    return out_sp + len(tmp_stack) * 8


def _mod_jit_mem_grow_cb(ctx_addr: Int, delta_u32: UInt32) abi("C") -> Int32:
    """C-ABI bridge for Wasm `memory.grow` from native ARM64/x86_64 JIT code."""
    ref ctx = Pointer[WasmJitCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref vm = Pointer[ModSandboxVm, MutAnyOrigin](unsafe_from_address=ctx.vm_addr)[unsafe_offset=0]
    var delta = Int(delta_u32)
    var cap_pages = Int(ctx.mem_cap_pages)
    if delta < 0 or vm.mem_pages + delta > cap_pages:
        return Int32(-1)
    var old_pages = vm.mem_pages
    var add_bytes = delta * MOD_WASM_PAGE_BYTES
    vm.memory.resize(len(vm.memory) + add_bytes, UInt8(0))
    vm.mem_pages += delta
    ctx.mem_base = Int(vm.memory.unsafe_ptr()) if len(vm.memory) > 0 else 0
    ctx.mem_size = UInt64(len(vm.memory))
    return Int32(old_pages)


def _mod_jit_mem_bulk_cb(
    ctx_addr: Int, op: UInt64, dst_u32: UInt32, src_or_val_u32: UInt32, n_u32: UInt32
) abi("C") -> UInt64:
    """C-ABI bridge for Wasm 2.0 `memory.copy` / `memory.fill` from native JIT code with byte-proportional fuel."""
    ref ctx = Pointer[WasmJitCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref vm = Pointer[ModSandboxVm, MutAnyOrigin](unsafe_from_address=ctx.vm_addr)[unsafe_offset=0]
    var mem_len = UInt64(len(vm.memory))
    var d = UInt64(dst_u32)
    var cnt = UInt64(n_u32)
    if d + cnt < d or d + cnt > mem_len:
        ctx.trap_code = WASM_TRAP_MEMORY_OOB
        vm.last_trap_msg = "wasm bulk memory op out of bounds"
        return WASM_TRAP_MEMORY_OOB
    if op == JIT_BULK_OP_COPY:
        var s = UInt64(src_or_val_u32)
        if s + cnt < s or s + cnt > mem_len:
            ctx.trap_code = WASM_TRAP_MEMORY_OOB
            vm.last_trap_msg = "wasm memory.copy source out of bounds"
            return WASM_TRAP_MEMORY_OOB
        # The instruction itself was charged by WasmFuelPlan before dispatch.
        var fuel_cost = Int64(cnt // UInt64(64))
        ctx.fuel -= fuel_cost
        if ctx.fuel < 0:
            ctx.trap_code = UInt64(TRAP_OUT_OF_FUEL)
            vm.last_trap_msg = "wasm memory.copy out of fuel"
            return UInt64(TRAP_OUT_OF_FUEL)
        var di = Int(d)
        var si = Int(s)
        var ni = Int(cnt)
        if di <= si:
            for k in range(ni):
                vm.memory[di + k] = vm.memory[si + k]
        else:
            for k in range(ni - 1, -1, -1):
                vm.memory[di + k] = vm.memory[si + k]
        return WASM_TRAP_NONE
    elif op == JIT_BULK_OP_FILL:
        # The instruction itself was charged by WasmFuelPlan before dispatch.
        var fuel_cost = Int64(cnt // UInt64(64))
        ctx.fuel -= fuel_cost
        if ctx.fuel < 0:
            ctx.trap_code = UInt64(TRAP_OUT_OF_FUEL)
            vm.last_trap_msg = "wasm memory.fill out of fuel"
            return UInt64(TRAP_OUT_OF_FUEL)
        var di = Int(d)
        var ni = Int(cnt)
        var fill_b = UInt8(src_or_val_u32 & 0xFF)
        for k in range(ni):
            vm.memory[di + k] = fill_b
        return WASM_TRAP_NONE
    ctx.trap_code = UInt64(TRAP_INVALID_OP)
    return UInt64(TRAP_INVALID_OP)


struct ModSandboxVm(Copyable, Movable):
    """Sandboxed Pure-Mojo Wasm32 / linear-memory mod runtime with signed `.flmod` verification,
    capability bitmasks, per-call fuel & memory caps, and bounds-checked generational host handle slots."""
    var manifest: ModManifest
    # Legacy register VM state (preserved for backward compatibility)
    var regs: List[Float64]
    var host_time_sec: Float64
    var emitted_events: List[Float64]
    var emitted_event_records: List[ModEventRecord]
    var spawned_prefabs: List[Int]
    var ui_labels: List[ModUiLabelCmd]
    var log_messages: List[String]
    var last_trap: Int
    var last_trap_msg: String
    var last_fuel_used: Int
    var last_call_fuel_cap: Int
    var last_call_memory_pages_cap: Int
    # Wasm32 runtime state
    var wasm_loaded: Bool
    var module: WasmModule
    var memory: List[UInt8]
    var mem_pages: Int
    var globals: List[WasmVal]
    var table: List[Int]
    var last_results: List[WasmVal]
    # O(1) persistent handle-indexed ECS table & bounds-checked host slots (never exposes raw pointers to Wasm!) (#025)
    var _entity_handles: List[Entity]
    var _entity_to_handle: Dict[UInt64, Int32]
    var _free_handle_slots: List[Int]
    var _live_handle_count: Int
    var _synced_world_addr: Int
    var _synced_world_entity_len: Int
    var _synced_world_restore_epoch: UInt64
    var _synced_world_topology_epoch: UInt64
    var _handle_table_full_scans: Int
    var _host_slots: List[_ModHostWorldSlot]
    var _next_host_gen: UInt32
    var pod_schemas: List[PodComponentSchema]
    var require_pod_schema: Bool
    # Pure-Mojo Native ARM64 / x86_64 W^X JIT Tier (`flint.wasm_jit`, inspired by clever-wasm)
    var enable_jit: Bool
    var jit_module: WasmJitCompiledModule
    var jit_calls: Int
    var jit_fallback_calls: Int
    var jit_leaf_calls: Int
    var jit_pair_calls: Int
    var _jit_vstack: List[UInt64]
    var _jit_globals: List[UInt64]
    var _jit_table: List[Int64]
    var _jit_func_addrs: List[Int64]
    var _in_jit_call: Bool
    # Wasm 2.0 passive data/element segments & WASI Preview 1 state
    var _data_segments: List[List[UInt8]]
    var _data_dropped: List[Bool]
    var _elem_segments: List[List[Int]]
    var _elem_dropped: List[Bool]
    var wasi_exit_code: Int
    var wasi_exited: Bool
    var _wasi_rng_state: UInt64
    # One optional binding per VM. Store an export index and immutable ABI
    # metadata only. Never cache a pointer into a VM or an executable mapping.
    var _prepared_export: Int
    var _prepared_name: String
    var _jit_template: WasmJitCtx

    def __init__(out self, var manifest: ModManifest = ModManifest()):
        self.manifest = manifest^
        self.regs = List[Float64](length=MOD_NUM_REGS, fill=0.0)
        self.host_time_sec = 0.0
        self.emitted_events = List[Float64]()
        self.emitted_event_records = List[ModEventRecord]()
        self.spawned_prefabs = List[Int]()
        self.ui_labels = List[ModUiLabelCmd]()
        self.log_messages = List[String]()
        self.last_trap = TRAP_NONE
        self.last_trap_msg = ""
        self.last_fuel_used = 0
        self.last_call_fuel_cap = self.manifest.fuel_limit
        self.last_call_memory_pages_cap = self.manifest.max_memory_pages
        self.wasm_loaded = False
        self.module = WasmModule()
        self.memory = List[UInt8]()
        self.mem_pages = 0
        self.globals = List[WasmVal]()
        self.table = List[Int]()
        self.last_results = List[WasmVal]()
        self._entity_handles = List[Entity]()
        self._entity_to_handle = Dict[UInt64, Int32]()
        self._free_handle_slots = List[Int]()
        self._live_handle_count = 0
        self._synced_world_addr = 0
        self._synced_world_entity_len = 0
        self._synced_world_restore_epoch = UInt64(0)
        self._synced_world_topology_epoch = UInt64(0)
        self._handle_table_full_scans = 0
        self._host_slots = List[_ModHostWorldSlot](
            length=MOD_MAX_HOST_SLOTS, fill=_ModHostWorldSlot(0, UInt32(0), False)
        )
        self._next_host_gen = UInt32(1)
        self.pod_schemas = List[PodComponentSchema]()
        self.require_pod_schema = True
        self.enable_jit = True
        self.jit_module = WasmJitCompiledModule()
        self.jit_calls = 0
        self.jit_fallback_calls = 0
        self.jit_leaf_calls = 0
        self.jit_pair_calls = 0
        self._jit_vstack = List[UInt64]()
        self._jit_globals = List[UInt64]()
        self._jit_table = List[Int64]()
        self._jit_func_addrs = List[Int64]()
        self._in_jit_call = False
        self._data_segments = List[List[UInt8]]()
        self._data_dropped = List[Bool]()
        self._elem_segments = List[List[Int]]()
        self._elem_dropped = List[Bool]()
        self.wasi_exit_code = 0
        self.wasi_exited = False
        self._wasi_rng_state = UInt64(0x9E3779B97F4A7C15)
        self._prepared_export = -1
        self._prepared_name = ""
        self._jit_template = WasmJitCtx()

    def __init__(out self, *, copy: Self):
        self.manifest = copy.manifest.copy()
        self.regs = copy.regs.copy()
        self.host_time_sec = copy.host_time_sec
        self.emitted_events = copy.emitted_events.copy()
        self.emitted_event_records = copy.emitted_event_records.copy()
        self.spawned_prefabs = copy.spawned_prefabs.copy()
        self.ui_labels = copy.ui_labels.copy()
        self.log_messages = copy.log_messages.copy()
        self.last_trap = copy.last_trap
        self.last_trap_msg = copy.last_trap_msg
        self.last_fuel_used = copy.last_fuel_used
        self.last_call_fuel_cap = copy.last_call_fuel_cap
        self.last_call_memory_pages_cap = copy.last_call_memory_pages_cap
        self.wasm_loaded = copy.wasm_loaded
        self.module = copy.module.copy()
        self.memory = copy.memory.copy()
        self.mem_pages = copy.mem_pages
        self.globals = copy.globals.copy()
        self.table = copy.table.copy()
        self.last_results = copy.last_results.copy()
        self._entity_handles = copy._entity_handles.copy()
        self._entity_to_handle = copy._entity_to_handle.copy()
        self._free_handle_slots = copy._free_handle_slots.copy()
        self._live_handle_count = copy._live_handle_count
        self._synced_world_addr = 0
        self._synced_world_entity_len = 0
        self._synced_world_restore_epoch = UInt64(0)
        self._synced_world_topology_epoch = UInt64(0)
        self._handle_table_full_scans = copy._handle_table_full_scans
        # Copied VMs never inherit live host World references (always start cleanly unbound).
        self._host_slots = List[_ModHostWorldSlot](
            length=MOD_MAX_HOST_SLOTS, fill=_ModHostWorldSlot(0, UInt32(0), False)
        )
        self._next_host_gen = copy._next_host_gen
        self.pod_schemas = copy.pod_schemas.copy()
        self.require_pod_schema = copy.require_pod_schema
        self.enable_jit = copy.enable_jit
        self.jit_module = copy.jit_module.copy()
        self.jit_calls = copy.jit_calls
        self.jit_fallback_calls = copy.jit_fallback_calls
        self.jit_leaf_calls = copy.jit_leaf_calls
        self.jit_pair_calls = copy.jit_pair_calls
        self._jit_vstack = copy._jit_vstack.copy()
        self._jit_globals = copy._jit_globals.copy()
        self._jit_table = copy._jit_table.copy()
        self._in_jit_call = False
        self._data_segments = List[List[UInt8]](capacity=len(copy._data_segments))
        for si in range(len(copy._data_segments)):
            self._data_segments.append(copy._data_segments[si].copy())
        self._data_dropped = copy._data_dropped.copy()
        self._elem_segments = List[List[Int]](capacity=len(copy._elem_segments))
        for ei in range(len(copy._elem_segments)):
            self._elem_segments.append(copy._elem_segments[ei].copy())
        self._elem_dropped = copy._elem_dropped.copy()
        self.wasi_exit_code = copy.wasi_exit_code
        self.wasi_exited = copy.wasi_exited
        self._wasi_rng_state = copy._wasi_rng_state
        self._jit_func_addrs = List[Int64]()
        self._prepared_export = -1
        self._prepared_name = ""
        self._jit_template = copy._jit_template

    def _compile_wasm_jit(mut self):
        """Compiles `self.module` into native W^X ARM64/x86_64 machine code via `flint.wasm_jit`."""
        self.jit_module = WasmJitCompiledModule()
        if not self.enable_jit or not self.wasm_loaded or not self.module.valid:
            return
        if not wasm_jit_host_supported():
            return
        var inp = WasmJitModuleInput()
        inp.n_globals = len(self.module.globals)
        for gi in range(len(self.module.globals)):
            inp.global_types.append(self.module.globals[gi].val_type)
        inp.has_memory = self.module.has_memory
        inp.has_table = self.module.has_table
        for ti in range(len(self.module.types)):
            var ts = WasmJitTypeSig()
            ts.params = self.module.types[ti].params.copy()
            ts.results = self.module.types[ti].results.copy()
            inp.types.append(ts^)
        for ii in range(len(self.module.imports)):
            inp.import_type_indices.append(self.module.imports[ii].type_idx)
        for fi in range(len(self.module.functions)):
            var fn_in = WasmJitFuncInput(self.module.functions[fi].type_idx)
            fn_in.local_types = self.module.functions[fi].local_types.copy()
            fn_in.code = self.module.functions[fi].code.copy()
            inp.functions.append(fn_in^)
        var compiled = jit_compile_native(inp)
        if compiled.fallback_func_count > 0 and self.module.has_table:
            # Any indirect callee could be an uncompiled fallback function (addr 0) -> disable JIT cleanly
            compiled.valid = False
            compiled.compiled_func_count = 0
            for fi in range(len(compiled.func_entry_offsets)):
                compiled.func_entry_offsets[fi] = -1
        self.jit_module = compiled^

    def bind_host_world(mut self, mut world: World) -> Int:
        """Binds `world` into a bounds-checked generational host slot and returns an opaque handle (`0` if full)."""
        for i in range(len(self._host_slots)):
            if not self._host_slots[i].active:
                var gen = self._next_host_gen
                self._next_host_gen = gen + UInt32(1) if gen < UInt32(0x00FFFFFF) else UInt32(1)
                self._host_slots[i] = _ModHostWorldSlot(Int(Pointer(to=world)), gen, True)
                return (Int(gen) << 8) | (i + 1)
        return 0

    def unbind_host_world(mut self, host_handle: Int) -> Bool:
        """Invalidates a generational host slot handle so no dangling `World` reference can persist."""
        var slot = (host_handle & 0xFF) - 1
        var gen = UInt32((host_handle >> 8) & 0x00FFFFFF)
        if slot < 0 or slot >= len(self._host_slots):
            return False
        ref s = self._host_slots[slot]
        if not s.active or s.generation != gen:
            return False
        s.world_addr = 0
        s.active = False
        return True

    def active_host_slot_count(self) -> Int:
        var n = 0
        for i in range(len(self._host_slots)):
            if self._host_slots[i].active:
                n += 1
        return n

    def _resolve_host_world_addr(self, host_handle: Int) -> Int:
        if host_handle <= 0:
            return 0
        var slot = (host_handle & 0xFF) - 1
        var gen = UInt32((host_handle >> 8) & 0x00FFFFFF)
        if slot < 0 or slot >= len(self._host_slots):
            return 0
        ref s = self._host_slots[slot]
        if not s.active or s.generation != gen or s.world_addr == 0:
            return 0
        return s.world_addr

    def sync_pod_schemas(mut self, schemas: List[PodComponentSchema]):
        """Synchronizes active `PodComponentSchema` definitions from `PodSchemaRegistryResource`."""
        self.pod_schemas = schemas.copy()

    def bind_pod_schema(mut self, schema: PodComponentSchema):
        """Registers or updates a single `PodComponentSchema` for strict host field-type validation."""
        for i in range(len(self.pod_schemas)):
            if self.pod_schemas[i].component_hash == schema.component_hash:
                self.pod_schemas[i] = schema.copy()
                return
        self.pod_schemas.append(schema.copy())

    def load_wasm(
        mut self,
        wasm_bytes: List[UInt8],
        secret_key: String = "",
        allow_unsigned: Bool = False,
        ed25519_public_key_hex: String = "",
    ) raises:
        """Validates `.flmod` Ed25519 or HMAC-SHA256 signature (rejecting empty keys unless
        `allow_unsigned=True` is explicitly requested for local testing), parses and validates
        Wasm32 bytecode/types/branches, and initializes linear memory."""
        self.last_trap = TRAP_NONE
        self.last_trap_msg = ""
        var use_ed25519 = (
            ed25519_public_key_hex.byte_length() > 0 or self.manifest.signature_hex.startswith("ed25519:")
        )
        if not allow_unsigned:
            if use_ed25519:
                if ed25519_public_key_hex.byte_length() != 64:
                    self.last_trap = TRAP_SIGNATURE_INVALID
                    self.last_trap_msg = "missing or invalid .flmod Ed25519 public key"
                    raise Error(self.last_trap_msg)
                if not verify_flmod_manifest_ed25519(self.manifest, wasm_bytes, ed25519_public_key_hex):
                    self.last_trap = TRAP_SIGNATURE_INVALID
                    self.last_trap_msg = "invalid .flmod Ed25519 manifest signature"
                    raise Error(self.last_trap_msg)
            else:
                if secret_key.byte_length() == 0:
                    self.last_trap = TRAP_SIGNATURE_INVALID
                    self.last_trap_msg = "empty .flmod verification key rejected"
                    raise Error(self.last_trap_msg)
                if not verify_flmod_manifest(self.manifest, wasm_bytes, secret_key):
                    self.last_trap = TRAP_SIGNATURE_INVALID
                    self.last_trap_msg = "invalid .flmod HMAC-SHA256 manifest signature"
                    raise Error(self.last_trap_msg)
        elif ed25519_public_key_hex.byte_length() > 0:
            if not verify_flmod_manifest_ed25519(self.manifest, wasm_bytes, ed25519_public_key_hex):
                self.last_trap = TRAP_SIGNATURE_INVALID
                self.last_trap_msg = "invalid .flmod Ed25519 manifest signature"
                raise Error(self.last_trap_msg)
        elif secret_key.byte_length() > 0:
            if not verify_flmod_manifest(self.manifest, wasm_bytes, secret_key):
                self.last_trap = TRAP_SIGNATURE_INVALID
                self.last_trap_msg = "invalid .flmod HMAC-SHA256 manifest signature"
                raise Error(self.last_trap_msg)
        var parsed: WasmModule
        try:
            parsed = WasmModule.parse(wasm_bytes, self.manifest.max_memory_pages)
        except err:
            self.last_trap = TRAP_INVALID_MODULE
            self.last_trap_msg = String(err)
            raise err^
        var init_pages = parsed.initial_mem_pages if parsed.has_memory else 0
        var mem_bytes = init_pages * MOD_WASM_PAGE_BYTES
        var mem = List[UInt8](length=mem_bytes, fill=0)
        var data_segs = List[List[UInt8]](capacity=len(parsed.data_segments))
        var data_drop = List[Bool](capacity=len(parsed.data_segments))
        for si in range(len(parsed.data_segments)):
            ref seg = parsed.data_segments[si]
            if seg.passive:
                data_segs.append(seg.bytes.copy())
                data_drop.append(False)
            else:
                if seg.offset < 0 or seg.offset + len(seg.bytes) > mem_bytes:
                    self.last_trap = TRAP_MEMORY_OOB
                    self.last_trap_msg = "wasm data segment exceeds initial linear memory"
                    raise Error(self.last_trap_msg)
                for bi in range(len(seg.bytes)):
                    mem[seg.offset + bi] = seg.bytes[bi]
                # Active data segments are implicitly dropped upon instantiation per Wasm 2.0 spec
                data_segs.append(List[UInt8]())
                data_drop.append(True)
        var globs = List[WasmVal](capacity=len(parsed.globals))
        for gi in range(len(parsed.globals)):
            globs.append(parsed.globals[gi].init_val)
        var tbl_sz = parsed.initial_table_size if parsed.has_table else 0
        var tbl = List[Int](length=tbl_sz, fill=-1)
        var elem_segs = List[List[Int]](capacity=len(parsed.element_segments))
        var elem_drop = List[Bool](capacity=len(parsed.element_segments))
        for ei in range(len(parsed.element_segments)):
            ref eseg = parsed.element_segments[ei]
            if eseg.mode == WASM_ELEM_MODE_ACTIVE:
                if eseg.offset < 0 or eseg.offset + len(eseg.func_indices) > tbl_sz:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm element segment exceeds initial table size"
                    raise Error(self.last_trap_msg)
                for k in range(len(eseg.func_indices)):
                    tbl[eseg.offset + k] = eseg.func_indices[k]
                # Active element segments are implicitly dropped upon instantiation per Wasm 2.0 spec
                elem_segs.append(List[Int]())
                elem_drop.append(True)
            elif eseg.mode == WASM_ELEM_MODE_PASSIVE:
                elem_segs.append(eseg.func_indices.copy())
                elem_drop.append(False)
            else:
                # Declarative element segments are dropped upon instantiation per Wasm 2.0 spec
                elem_segs.append(List[Int]())
                elem_drop.append(True)
        var start_fidx = parsed.start_func_idx
        self._prepared_export = -1
        self._prepared_name = ""
        self.module = parsed^
        self.memory = mem^
        self.mem_pages = init_pages
        self.globals = globs^
        self.table = tbl^
        self._data_segments = data_segs^
        self._data_dropped = data_drop^
        self._elem_segments = elem_segs^
        self._elem_dropped = elem_drop^
        self.wasi_exit_code = 0
        self.wasi_exited = False
        self._wasi_rng_state = UInt64(0x9E3779B97F4A7C15)
        self.wasm_loaded = True
        self._jit_template = self._new_jit_template()
        self._compile_wasm_jit()
        if start_fidx >= 0:
            var st_trap = self._exec_wasm_func_idx(start_fidx, List[WasmVal](), 0, List[Int]())
            if st_trap != TRAP_NONE:
                self.wasm_loaded = False
                self.jit_module.release_exec()
                self.jit_module = WasmJitCompiledModule()
                raise Error("wasm: start function trapped: " + self.last_trap_msg)

    def mem_size_pages(self) -> Int:
        return self.mem_pages

    def mem_read_i32(self, addr: Int) -> Tuple[Bool, Int32]:
        if addr < 0 or addr + 4 > len(self.memory):
            return (False, Int32(0))
        var v = (
            UInt32(self.memory[addr])
            | (UInt32(self.memory[addr + 1]) << 8)
            | (UInt32(self.memory[addr + 2]) << 16)
            | (UInt32(self.memory[addr + 3]) << 24)
        )
        return (True, Int32(v))

    def mem_read_f32(self, addr: Int) -> Tuple[Bool, Float32]:
        var r = self.mem_read_i32(addr)
        return (r[0], f32_from_bits(UInt32(r[1])))

    def mem_write_i32(mut self, addr: Int, val: Int32) -> Bool:
        if addr < 0 or addr + 4 > len(self.memory):
            return False
        var u = UInt32(val)
        self.memory[addr] = UInt8(u & 0xFF)
        self.memory[addr + 1] = UInt8((u >> 8) & 0xFF)
        self.memory[addr + 2] = UInt8((u >> 16) & 0xFF)
        self.memory[addr + 3] = UInt8((u >> 24) & 0xFF)
        return True

    def mem_write_f32(mut self, addr: Int, val: Float32) -> Bool:
        return self.mem_write_i32(addr, Int32(f32_bits(val)))

    def _mem_bounds_ok(self, base_u32: UInt32, offset_u32: UInt32, width: Int) -> Tuple[Bool, Int]:
        var eff = UInt64(base_u32) + UInt64(offset_u32)
        var end = eff + UInt64(width)
        if end < eff or end > UInt64(len(self.memory)):
            return (False, 0)
        return (True, Int(eff))

    def _read_wasm_string(self, ptr_i32: Int32, length_i32: Int32, max_len: Int = 512) -> Tuple[Bool, String]:
        if ptr_i32 < 0 or length_i32 < 0 or Int(length_i32) > max_len:
            return (False, String(""))
        var p = Int(ptr_i32)
        var n = Int(length_i32)
        if p + n > len(self.memory):
            return (False, String(""))
        var bytes = List[UInt8](capacity=n)
        for i in range(n):
            bytes.append(self.memory[p + i])
        if not _is_valid_utf8_bytes(bytes):
            return (False, String(""))
        return (True, String(unsafe_from_utf8=bytes))

    def register_entity_handle(mut self, e: Entity) -> Int32:
        """O(1) persistent handle allocation/lookup for `e` in the sandbox handle table (#025)."""
        if not e.valid():
            return Int32(0)
        var bits = e.to_bits()
        var existing = self._entity_to_handle.get(bits)
        if existing:
            return existing.value()
        var slot: Int
        if len(self._free_handle_slots) > 0:
            slot = self._free_handle_slots.pop()
            self._entity_handles[slot] = e
        else:
            slot = len(self._entity_handles)
            self._entity_handles.append(e)
        var h = Int32(slot + 1)
        self._entity_to_handle[bits] = h
        self._live_handle_count += 1
        return h

    def unregister_entity_handle(mut self, e: Entity) -> Bool:
        """O(1) persistent handle invalidation & slot recycling when `e` is despawned (#025)."""
        if not e.valid():
            return False
        var bits = e.to_bits()
        var existing = self._entity_to_handle.get(bits)
        if not existing:
            return False
        var slot = Int(existing.value()) - 1
        try:
            _ = self._entity_to_handle.pop(bits)
        except:
            pass
        if slot >= 0 and slot < len(self._entity_handles) and self._entity_handles[slot].valid():
            self._entity_handles[slot] = NULL_ENTITY
            self._free_handle_slots.append(slot)
            self._live_handle_count = max(0, self._live_handle_count - 1)
        return True

    def lookup_entity_handle(self, e: Entity) -> Int32:
        """O(1) lookup of the persistent 1-based sandbox handle for `e` (`0` if absent)."""
        if not e.valid():
            return Int32(0)
        return self._entity_to_handle.get(e.to_bits(), Int32(0))

    def _sync_entity_handles(mut self, world: World):
        """O(1) steady-state persistent entity-handle sync keyed on `world.entity_topology_epoch`
        and deterministic `world.despawned_entities()` eviction (#025).

        Drains `world.despawned_entities()` to evict stale handles immediately, only performs a full
        seed when binding a new `World` or after a `restore_epoch` reset, registers append-only
        spawns in O(delta), and re-synchronizes recycled `World.free_indices` slots on topology
        changes while preserving persistent handles for surviving entities.
        """
        var w_addr = Int(Pointer(to=world))
        var cur_len = len(world.entities)
        var cur_topo = world.entity_topology_epoch
        if (
            w_addr == self._synced_world_addr
            and world.restore_epoch == self._synced_world_restore_epoch
        ):
            # Deterministically evict any handles reported in World's 2-frame despawn ring (#025).
            if len(world._desp_cur) > 0 or len(world._desp_prev) > 0:
                var despawned = world.despawned_entities()
                for di in range(len(despawned)):
                    var de = despawned[di]
                    if self.lookup_entity_handle(de) > Int32(0):
                        _ = self.unregister_entity_handle(de)
            # O(1) steady-state fast path: zero spawns, despawns, or slot recycles occurred.
            if cur_topo == self._synced_world_topology_epoch and cur_len == self._synced_world_entity_len:
                return
            # O(delta) append-only fast path: every topology tick was a tail append (zero despawns/recycles).
            if (
                cur_len > self._synced_world_entity_len
                and cur_topo > self._synced_world_topology_epoch
                and UInt64(cur_len - self._synced_world_entity_len)
                == (cur_topo - self._synced_world_topology_epoch)
            ):
                for i in range(self._synced_world_entity_len, cur_len):
                    if world.entities[i].alive:
                        _ = self.register_entity_handle(Entity(UInt32(i), world.entities[i].generation))
                self._synced_world_entity_len = cur_len
                self._synced_world_topology_epoch = cur_topo
                return
            # Despawn or free_indices slot recycle detected (even if len(world.entities) is unchanged):
            # prune any remaining dead handles in-place (preserving surviving handles) and register recycled/new entities.
            for slot in range(len(self._entity_handles)):
                var e = self._entity_handles[slot]
                if e.valid() and not world.is_alive(e):
                    _ = self.unregister_entity_handle(e)
            for i in range(cur_len):
                if world.entities[i].alive:
                    _ = self.register_entity_handle(Entity(UInt32(i), world.entities[i].generation))
            self._synced_world_entity_len = cur_len
            self._synced_world_topology_epoch = cur_topo
            self._handle_table_full_scans += 1
            return
        self._entity_handles.clear()
        self._entity_to_handle.clear()
        self._free_handle_slots.clear()
        self._live_handle_count = 0
        for i in range(cur_len):
            if world.entities[i].alive:
                _ = self.register_entity_handle(Entity(UInt32(i), world.entities[i].generation))
        self._synced_world_addr = w_addr
        self._synced_world_entity_len = cur_len
        self._synced_world_restore_epoch = world.restore_epoch
        self._synced_world_topology_epoch = cur_topo
        self._handle_table_full_scans += 1

    def _resolve_entity_handle(mut self, handle: Int32, world: World) -> Entity:
        var idx = Int(handle) - 1  # 1-based opaque handle
        if idx < 0 or idx >= len(self._entity_handles):
            return NULL_ENTITY
        var e = self._entity_handles[idx]
        if not e.valid():
            return NULL_ENTITY
        if not world.is_alive(e):
            # Lazy O(1) stale-entry pruning when an entity was despawned externally
            _ = self.unregister_entity_handle(e)
            return NULL_ENTITY
        return e

    def _get_pod_field_ptr(
        mut self,
        mut world: World,
        entity: Entity,
        comp_handle: Int32,
        field_offset: Int32,
        width: Int,
        exposed_tids: List[Int],
        mark_dirty: Bool,
        expected_kind: Int,
    ) -> Int:
        var ch = Int(comp_handle)
        if ch < 0 or ch >= len(exposed_tids):
            return 0
        var tid = exposed_tids[ch]
        if tid < 0 or tid >= len(world.components):
            return 0
        var info = world.components[tid]
        if not info.is_trivial_pod:
            return 0
        var off = Int(field_offset)
        if off < 0 or (off & 3) != 0 or off + width > info.byte_size:
            return 0
        # Validate field type against registered PodComponentSchema (from PodSchemaRegistryResource)
        var found_schema = False
        for si in range(len(self.pod_schemas)):
            if self.pod_schemas[si].component_hash == info.component_hash:
                found_schema = True
                if not self.pod_schemas[si].validate_field_access(off, expected_kind):
                    self.last_trap_msg = (
                        "POD schema field type mismatch on '"
                        + self.pod_schemas[si].name
                        + "' at offset "
                        + String(off)
                    )
                    return 0
                break
        if self.require_pod_schema and not found_schema:
            self.last_trap_msg = "POD schema required but unregistered for component handle " + String(ch)
            return 0
        var eidx = Int(entity.index)
        if eidx < 0 or eidx >= len(world.entities) or not world.entities[eidx].alive:
            return 0
        if info.storage_mode == STORAGE_SPARSE:
            var sidx = world.comp_to_sparse[tid]
            if sidx < 0:
                return 0
            var di = world.sparse_sets[sidx].dense_index_of(entity.index)
            if di < 0:
                return 0
            if mark_dirty:
                world.sparse_sets[sidx].changed_ticks[di] = world.current_tick
            return world.sparse_sets[sidx].value_ptr(di) + off
        var arch_id = Int(world.entities[eidx].archetype_id)
        var ch_idx = Int(world.entities[eidx].chunk_idx)
        var row = Int(world.entities[eidx].row_in_chunk)
        var col = world.archetypes[arch_id].col_index(tid)
        if col < 0:
            return 0
        var base = world.archetypes[arch_id].chunks[ch_idx].cell_ptr(col, row)
        if base == 0:
            return 0
        if mark_dirty:
            world.archetypes[arch_id].chunks[ch_idx].mark_changed(col, row, world.current_tick)
        return base + off

    def _invoke_wasm_host(
        mut self,
        host_id: Int,
        mut stack: List[WasmVal],
        host_handle: Int,
        exposed_tids: List[Int],
        mut fuel: Int,
    ) -> Int:
        var req = _wasm_host_required_cap(host_id)
        var granted = self.manifest.granted_caps & MOD_CAP_ALL
        if req == UInt32(0xFFFFFFFF) or (granted & req) != req:
            self.last_trap_msg = "capability denied for wasm host import " + String(host_id)
            return TRAP_CAPABILITY_DENIED

        if host_id == WASM_HOST_GET_TIME:
            stack.append(WasmVal.f64(self.host_time_sec))
            return TRAP_NONE

        if host_id == WASM_HOST_EMIT_EVENT:
            if len(stack) < 2:
                return TRAP_BOUNDS
            var payload = stack.pop().as_f64()
            var ev_id = Int(stack.pop().as_i32())
            if len(self.emitted_event_records) >= self.manifest.max_events or not isfinite(payload):
                return TRAP_BOUNDS
            self.emitted_event_records.append(ModEventRecord(ev_id, payload))
            self.emitted_events.append(payload)
            stack.append(WasmVal.i32(Int32(len(self.emitted_event_records))))
            return TRAP_NONE

        if host_id == WASM_HOST_UI_DRAW_LABEL:
            if len(stack) < 4:
                return TRAP_BOUNDS
            var y = stack.pop().as_f32()
            var x = stack.pop().as_f32()
            var slen = stack.pop().as_i32()
            var sptr = stack.pop().as_i32()
            if len(self.ui_labels) >= MOD_MAX_UI_COMMANDS:
                return TRAP_BOUNDS
            var sres = self._read_wasm_string(sptr, slen, 256)
            if not sres[0]:
                return TRAP_MEMORY_OOB
            self.ui_labels.append(ModUiLabelCmd(sres[1], x, y))
            stack.append(WasmVal.i32(Int32(len(self.ui_labels))))
            return TRAP_NONE

        if host_id == WASM_HOST_LOG:
            if len(stack) < 2:
                return TRAP_BOUNDS
            var slen = stack.pop().as_i32()
            var sptr = stack.pop().as_i32()
            if len(self.log_messages) >= MOD_MAX_LOG_LINES:
                return TRAP_BOUNDS
            var sres = self._read_wasm_string(sptr, slen, 512)
            if not sres[0]:
                return TRAP_MEMORY_OOB
            self.log_messages.append(sres[1])
            stack.append(WasmVal.i32(Int32(len(self.log_messages))))
            return TRAP_NONE

        # ---- Capability-Gated WASI Preview 1 Host Imports ----
        if host_id == WASM_HOST_WASI_FD_WRITE:
            if len(stack) < 4:
                return TRAP_BOUNDS
            var nwritten_ptr = stack.pop().as_u32()
            var iovs_len = stack.pop().as_u32()
            var iovs_ptr = stack.pop().as_u32()
            var fd = stack.pop().as_i32()
            if fd != Int32(1) and fd != Int32(2):
                stack.append(WasmVal.i32(8))  # WASI EBADF
                return TRAP_NONE
            var nw_chk = self._mem_bounds_ok(nwritten_ptr, UInt32(0), 4)
            if not nw_chk[0]:
                return TRAP_MEMORY_OOB
            var iov_cnt = Int(iovs_len)
            if iov_cnt < 0 or iov_cnt > 64:
                return TRAP_BOUNDS
            var iov_bytes = UInt64(iov_cnt) * UInt64(8)
            var iov_base = UInt64(iovs_ptr)
            if iov_base + iov_bytes < iov_base or iov_base + iov_bytes > UInt64(len(self.memory)):
                return TRAP_MEMORY_OOB
            var msg_bytes = List[UInt8]()
            var total_written: UInt32 = 0
            var truncated = False
            for ii in range(iov_cnt):
                if fuel <= 0:
                    self.last_trap_msg = "wasm instruction fuel exhausted"
                    return TRAP_OUT_OF_FUEL
                fuel -= 1
                self.last_fuel_used += 1
                var off = Int(iov_base) + ii * 8
                var bptr = (
                    UInt32(self.memory[off])
                    | (UInt32(self.memory[off + 1]) << 8)
                    | (UInt32(self.memory[off + 2]) << 16)
                    | (UInt32(self.memory[off + 3]) << 24)
                )
                var blen = (
                    UInt32(self.memory[off + 4])
                    | (UInt32(self.memory[off + 5]) << 8)
                    | (UInt32(self.memory[off + 6]) << 16)
                    | (UInt32(self.memory[off + 7]) << 24)
                )
                var bstart = UInt64(bptr)
                var bend = bstart + UInt64(blen)
                if bend < bstart or bend > UInt64(len(self.memory)):
                    return TRAP_MEMORY_OOB
                var remaining_cap = 512 - len(msg_bytes)
                if remaining_cap > 0:
                    var copy_len = min(Int(blen), remaining_cap)
                    for k in range(copy_len):
                        msg_bytes.append(self.memory[Int(bstart) + k])
                    if Int(blen) > copy_len:
                        truncated = True
                elif blen > UInt32(0):
                    truncated = True
                total_written += blen
            if len(self.log_messages) < MOD_MAX_LOG_LINES:
                self.log_messages.append(_bytes_to_safe_utf8_string(msg_bytes, truncated))
            var nw_off = nw_chk[1]
            self.memory[nw_off] = UInt8(total_written & 0xFF)
            self.memory[nw_off + 1] = UInt8((total_written >> 8) & 0xFF)
            self.memory[nw_off + 2] = UInt8((total_written >> 16) & 0xFF)
            self.memory[nw_off + 3] = UInt8((total_written >> 24) & 0xFF)
            stack.append(WasmVal.i32(0))  # WASI ESUCCESS
            return TRAP_NONE

        if host_id == WASM_HOST_WASI_CLOCK_TIME_GET:
            if len(stack) < 3:
                return TRAP_BOUNDS
            var time_ptr = stack.pop().as_u32()
            _ = stack.pop()  # precision (i64)
            var clock_id = stack.pop().as_i32()
            if clock_id != Int32(0) and clock_id != Int32(1):
                stack.append(WasmVal.i32(28))  # WASI EINVAL
                return TRAP_NONE
            var t_chk = self._mem_bounds_ok(time_ptr, UInt32(0), 8)
            if not t_chk[0]:
                return TRAP_MEMORY_OOB
            var ns_f = self.host_time_sec * 1_000_000_000.0
            var ns: UInt64 = UInt64(ns_f) if (isfinite(ns_f) and ns_f > 0.0) else UInt64(0)
            var t_off = t_chk[1]
            for k in range(8):
                self.memory[t_off + k] = UInt8((ns >> UInt64(k * 8)) & 0xFF)
            stack.append(WasmVal.i32(0))
            return TRAP_NONE

        if host_id == WASM_HOST_WASI_RANDOM_GET:
            if len(stack) < 2:
                return TRAP_BOUNDS
            var buf_len = stack.pop().as_u32()
            var buf_ptr = stack.pop().as_u32()
            if buf_len > UInt32(65536):
                return TRAP_BOUNDS
            var bstart = UInt64(buf_ptr)
            var bend = bstart + UInt64(buf_len)
            if bend < bstart or bend > UInt64(len(self.memory)):
                return TRAP_MEMORY_OOB
            var rng_fuel = 1 + Int(buf_len) // 64
            if fuel < rng_fuel:
                fuel = 0
                self.last_trap_msg = "wasm instruction fuel exhausted"
                return TRAP_OUT_OF_FUEL
            fuel -= rng_fuel
            self.last_fuel_used += rng_fuel
            var st = self._wasi_rng_state
            for k in range(Int(buf_len)):
                # Deterministic SplitMix64 step
                st += UInt64(0x9E3779B97F4A7C15)
                var z = st
                z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
                z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
                z = z ^ (z >> 31)
                self.memory[Int(bstart) + k] = UInt8(z & 0xFF)
            self._wasi_rng_state = st
            stack.append(WasmVal.i32(0))
            return TRAP_NONE

        if host_id == WASM_HOST_WASI_PROC_EXIT:
            if len(stack) < 1:
                return TRAP_BOUNDS
            var code = Int(stack.pop().as_i32())
            self.wasi_exit_code = code
            self.wasi_exited = True
            self.last_trap_msg = "" if code == 0 else ("wasi proc_exit(" + String(code) + ")")
            return TRAP_UNREACHABLE

        var world_addr = self._resolve_host_world_addr(host_handle)
        if world_addr == 0:
            self.last_trap_msg = "ECS host import called with invalid or unbound host slot"
            return TRAP_BOUNDS
        ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]

        if host_id == WASM_HOST_ECS_ENTITY_COUNT:
            stack.append(WasmVal.i32(Int32(world.entity_count())))
            return TRAP_NONE

        if host_id == WASM_HOST_ECS_ENTITY_HANDLE:
            if len(stack) < 1:
                return TRAP_BOUNDS
            var slot = Int(stack.pop().as_i32())
            if slot < 0 or slot >= len(self._entity_handles):
                stack.append(WasmVal.i32(0))
            else:
                var ent = self._resolve_entity_handle(Int32(slot + 1), world)
                stack.append(WasmVal.i32(Int32(slot + 1)) if ent.valid() else WasmVal.i32(0))
            return TRAP_NONE

        if host_id == WASM_HOST_ECS_SPAWN:
            if len(self.spawned_prefabs) >= self.manifest.max_spawns:
                return TRAP_BOUNDS
            var e = world.spawn_empty()
            var h = self.register_entity_handle(e)
            self._synced_world_entity_len = len(world.entities)
            self._synced_world_topology_epoch = world.entity_topology_epoch
            self.spawned_prefabs.append(Int(h))
            stack.append(WasmVal.i32(h))
            return TRAP_NONE

        if host_id == WASM_HOST_ECS_DESPAWN:
            if len(stack) < 1:
                return TRAP_BOUNDS
            var eh = stack.pop().as_i32()
            var ent = self._resolve_entity_handle(eh, world)
            if not ent.valid():
                stack.append(WasmVal.i32(0))
                return TRAP_NONE
            var ok = world.despawn(ent)
            _ = self.unregister_entity_handle(ent)
            self._synced_world_entity_len = len(world.entities)
            self._synced_world_topology_epoch = world.entity_topology_epoch
            stack.append(WasmVal.i32(Int32(1) if ok else Int32(0)))
            return TRAP_NONE

        if host_id == WASM_HOST_ECS_READ_F32:
            if len(stack) < 3:
                return TRAP_BOUNDS
            var foff = stack.pop().as_i32()
            var ch = stack.pop().as_i32()
            var eh = stack.pop().as_i32()
            var ent = self._resolve_entity_handle(eh, world)
            if not ent.valid():
                stack.append(WasmVal.f32(Float32(0.0)))
                return TRAP_NONE
            var ptr = self._get_pod_field_ptr(world, ent, ch, foff, 4, exposed_tids, False, POD_FIELD_F32)
            if ptr == 0:
                return TRAP_BOUNDS
            var val = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=ptr)[unsafe_offset=0]
            stack.append(WasmVal.f32(val))
            return TRAP_NONE

        if host_id == WASM_HOST_ECS_WRITE_F32:
            if len(stack) < 4:
                return TRAP_BOUNDS
            var val = stack.pop().as_f32()
            var foff = stack.pop().as_i32()
            var ch = stack.pop().as_i32()
            var eh = stack.pop().as_i32()
            var ent = self._resolve_entity_handle(eh, world)
            if not ent.valid():
                stack.append(WasmVal.i32(0))
                return TRAP_NONE
            var ptr = self._get_pod_field_ptr(world, ent, ch, foff, 4, exposed_tids, True, POD_FIELD_F32)
            if ptr == 0:
                return TRAP_BOUNDS
            Pointer[Float32, MutAnyOrigin](unsafe_from_address=ptr)[unsafe_offset=0] = val
            stack.append(WasmVal.i32(1))
            return TRAP_NONE

        if host_id == WASM_HOST_ECS_READ_I32:
            if len(stack) < 3:
                return TRAP_BOUNDS
            var foff = stack.pop().as_i32()
            var ch = stack.pop().as_i32()
            var eh = stack.pop().as_i32()
            var ent = self._resolve_entity_handle(eh, world)
            if not ent.valid():
                stack.append(WasmVal.i32(0))
                return TRAP_NONE
            var ptr = self._get_pod_field_ptr(world, ent, ch, foff, 4, exposed_tids, False, POD_FIELD_INT)
            if ptr == 0:
                return TRAP_BOUNDS
            var val = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=ptr)[unsafe_offset=0]
            stack.append(WasmVal.i32(val))
            return TRAP_NONE

        if host_id == WASM_HOST_ECS_WRITE_I32:
            if len(stack) < 4:
                return TRAP_BOUNDS
            var val = stack.pop().as_i32()
            var foff = stack.pop().as_i32()
            var ch = stack.pop().as_i32()
            var eh = stack.pop().as_i32()
            var ent = self._resolve_entity_handle(eh, world)
            if not ent.valid():
                stack.append(WasmVal.i32(0))
                return TRAP_NONE
            var ptr = self._get_pod_field_ptr(world, ent, ch, foff, 4, exposed_tids, True, POD_FIELD_INT)
            if ptr == 0:
                return TRAP_BOUNDS
            Pointer[Int32, MutAnyOrigin](unsafe_from_address=ptr)[unsafe_offset=0] = val
            stack.append(WasmVal.i32(1))
            return TRAP_NONE

        return TRAP_CAPABILITY_DENIED

    def _new_jit_template(self) -> WasmJitCtx:
        """Only process-stable callbacks and counts belonging to the loaded module."""
        var host_cb: _ModJitHostCallFn = _mod_jit_host_call_cb
        var grow_cb: _ModJitMemGrowFn = _mod_jit_mem_grow_cb
        var bulk_cb: _ModJitMemBulkFn = _mod_jit_mem_bulk_cb
        var host_cb_addr = Pointer(to=host_cb).unsafe_bitcast[Int]()[unsafe_offset=0]
        var grow_cb_addr = Pointer(to=grow_cb).unsafe_bitcast[Int]()[unsafe_offset=0]
        var bulk_cb_addr = Pointer(to=bulk_cb).unsafe_bitcast[Int]()[unsafe_offset=0]

        var ctx = WasmJitCtx()
        ctx.host_call_fn = host_cb_addr
        ctx.mem_grow_fn = grow_cb_addr
        ctx.mem_bulk_fn = bulk_cb_addr
        ctx.n_imports = UInt64(len(self.module.imports))
        ctx.n_total_funcs = UInt64(len(self.module.imports) + len(self.module.functions))
        return ctx

    def prepare_export(mut self, export_name: String) raises:
        """Bind a defined export for repeated calls. A reload or VM copy clears the binding."""
        self._prepared_export = -1
        self._prepared_name = ""
        if not self.wasm_loaded or not self.module.valid:
            raise Error("no Wasm32 module loaded")
        var hit = self.module.exports.get(export_name)
        if not hit:
            raise Error("wasm export not found: " + export_name)
        var idx = hit.value()
        var n_imports = len(self.module.imports)
        if idx < n_imports or idx - n_imports >= len(self.module.functions):
            raise Error("export does not refer to a defined wasm function")
        self._prepared_export = idx
        self._prepared_name = export_name.copy()

    def _record_jit_trap(mut self, trap: Int) -> Int:
        self.last_trap = trap
        if self.last_trap_msg.byte_length() == 0:
            self.last_trap_msg = "wasm jit trap code " + String(trap)
        return trap

    @always_inline
    def _lookup_export(self, name: String) -> Int:
        # Never retain borrowed bytes, an iterator or a dictionary address.
        # The export dictionary is public and the host may replace it.
        if len(self.module.exports) == 1:
            for item in self.module.exports.items():
                var n = name.byte_length()
                if n != item.key.byte_length():
                    return -1
                if 8 <= n and n <= 16:
                    var a = name.as_bytes().unsafe_ptr()
                    var b = item.key.as_bytes().unsafe_ptr()
                    var head = a.unsafe_bitcast[UInt64]().unsafe_load[alignment=1]()
                    var other = b.unsafe_bitcast[UInt64]().unsafe_load[alignment=1]()
                    var tail = a.unsafe_offset(n-8).unsafe_bitcast[UInt64]().unsafe_load[alignment=1]()
                    var end = b.unsafe_offset(n-8).unsafe_bitcast[UInt64]().unsafe_load[alignment=1]()
                    return item.value if ((head ^ other) | (tail ^ end)) == 0 else -1
                return item.value if item.key == name else -1
            return -1
        var hit = self.module.exports.get(name)
        return hit.value() if hit else -1

    @always_inline
    def _try_leaf(mut self, index: Int, fuel: Int, cap: Int) -> Bool:
        # Typed pointer keeps live linear memory visible through the call.
        # These entries can only read. A retry has no guest effects to replay.
        ref jit = self.jit_module
        if (index >= len(jit.leaf_offsets) or jit.leaf_offsets[index] < 0
                or index >= len(jit.pair_offsets) or index >= len(jit.pair_cooldown)
                or fuel > 0xFFFFFF or jit._exec_addr == 0):
            return False
        var offset = jit.leaf_offsets[index]
        var paired = jit.pair_offsets[index] >= 0
        if paired:
            var cooldown = jit.pair_cooldown[index]
            if cooldown != 0:
                # The high bit selects ordinary code with its within-iteration
                # scheduler. The low seven bits count down to the next sample.
                jit.pair_cooldown[index] = cooldown - 1 if (cooldown & 127) > 1 else 0
                if cooldown & 128:
                    return False
                paired = False
            else:
                offset = jit.pair_offsets[index]
        if offset < 0 or (offset & 3) != 0 or offset >= len(jit.code_bytes) or offset >= jit._exec_mapped_len:
            return False
        comptime Leaf = def(Pointer[UInt8, MutAnyOrigin], Int, Int) thin abi("C") -> UInt64
        var slot = jit._exec_addr + offset
        var entry = Pointer(to=slot).unsafe_bitcast[Leaf]()[unsafe_offset=0]
        var word = entry(self.memory.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), len(self.memory), fuel)
        if word & (UInt64(1) << 62):
            return False
        var used = fuel - Int((word >> 32) & 0xFFFFFF)
        if paired:
            self.jit_pair_calls += 1
            # For short early-exit calls retain the low-overhead scalar leaf.
            # On larger calls the standard scheduler can repay its setup cost.
            # The threshold is a tuning heuristic, never a validity condition.
            if word >> 63:
                jit.pair_cooldown[index] = 159 if used >= 4096 else 31
        self.jit_leaf_calls += 1
        self.jit_calls += 1
        self.last_call_fuel_cap = fuel
        self.last_call_memory_pages_cap = cap
        self.last_fuel_used = used
        self.last_trap = TRAP_NONE
        if self.last_trap_msg.byte_length():
            self.last_trap_msg = ""
        var result = WasmVal.i32(Int32(word))
        if len(self.last_results) == 1:
            self.last_results[0] = result
        else:
            self.last_results.clear()
            self.last_results.append(result)
        return True

    @always_inline
    def _try_scalar_export(mut self, index: Int) -> Int:
        """Warm () -> scalar without imports, globals or populated table slots.

        A miss returns -1 before guest execution. The general path handles
        validation errors, custom caps, initial stack allocation and fallback.
        No pointers into the VM or its memory survive a call.
        """
        if (self._in_jit_call or not self.wasm_loaded or not self.module.valid or not self.enable_jit
                or not wasm_jit_host_supported() or index < 0 or index >= len(self.module.functions)
                or len(self.module.imports) or len(self.globals) or len(self.table)
                or not self.jit_module.is_func_compiled(index)
                or len(self._jit_vstack) < JIT_VSTACK_SLOTS):
            return -1
        var type_idx = self.module.functions[index].type_idx
        if type_idx < 0 or type_idx >= len(self.module.types):
            return -1
        ref sig = self.module.types[type_idx]
        var cap = min(self.module.max_mem_pages, self.manifest.max_memory_pages)
        if (len(sig.params) or len(sig.results) != 1
                or self.mem_pages > cap or self.jit_module._exec_addr == 0):
            return -1
        var result_kind = sig.results[0]
        # Vector results need both slots from the general dispatch path.
        if result_kind == WASM_VAL_V128:
            return -1
        self.wasi_exited = False
        self.wasi_exit_code = 0
        var fuel = min(max(0, self.manifest.fuel_limit), MOD_MAX_FUEL_LIMIT)
        if result_kind == WASM_VAL_I32 and self._try_leaf(index, fuel, cap):
            return TRAP_NONE
        return self._invoke_scalar(index, result_kind, fuel, cap)

    @no_inline
    def _invoke_scalar(mut self, index: Int, result_kind: UInt8, fuel: Int, cap: Int) -> Int:
        self.last_trap = TRAP_NONE
        if self.last_trap_msg.byte_length() != 0:
            self.last_trap_msg = ""
        self.last_results.clear()
        self.last_fuel_used = 0
        self.last_call_fuel_cap = fuel
        self.last_call_memory_pages_cap = cap
        var ctx = self._jit_template
        ctx.mem_base = Int(self.memory.unsafe_ptr()) if len(self.memory) > 0 else 0
        ctx.mem_size = UInt64(len(self.memory))
        ctx.fuel = Int64(fuel)
        ctx.args_ptr = Int(self._jit_vstack.unsafe_ptr())
        ctx.results_ptr = ctx.args_ptr
        ctx.vstack_ptr = ctx.args_ptr
        ctx.vm_addr = Int(Pointer(to=self))
        ctx.mem_cap_pages = UInt64(cap)
        self._in_jit_call = True
        var trap = Int(self.jit_module.invoke_trampoline(index, ctx))
        self._in_jit_call = False
        self.last_fuel_used = max(0, fuel - max(0, Int(ctx.fuel)))
        if trap != TRAP_NONE:
            return self._record_jit_trap(trap)
        self.last_results.append(WasmVal(result_kind, self._jit_vstack[0]))
        self.jit_calls += 1
        return TRAP_NONE

    @always_inline
    def call_prepared(
        mut self,
        args: List[WasmVal] = List[WasmVal](),
        call_fuel_cap: Int = -1,
        call_memory_pages_cap: Int = -1,
    ) -> Int:
        """Call the bound export without World access using the normal VM checks and fallback."""
        if self._prepared_export >= 0 and self._lookup_export(self._prepared_name) != self._prepared_export:
            self._prepared_export = -1
            self._prepared_name = ""
        if len(args) == 0 and call_fuel_cap < 0 and call_memory_pages_cap < 0:
            var rc = self._try_scalar_export(self._prepared_export)
            if rc >= 0:
                return rc
        return self._exec_wasm_func_idx(
            self._prepared_export, args, 0, List[Int](), call_fuel_cap, call_memory_pages_cap
        )

    @always_inline
    def call_export(
        mut self,
        export_name: String,
        args: List[WasmVal] = List[WasmVal](),
        call_fuel_cap: Int = -1,
        call_memory_pages_cap: Int = -1,
    ) -> Int:
        """Executes exported Wasm32 function without ECS World access, enforcing per-call fuel/memory caps."""
        if (len(args) == 0 and call_fuel_cap < 0 and call_memory_pages_cap < 0
                and self.enable_jit and len(self.module.imports) == 0
                and len(self._jit_vstack) >= JIT_VSTACK_SLOTS):
            # Keep named calls independent of the prepared binding. A single
            # exported function needs only one exact name comparison. Always
            # consult the current module, including after a copy or reload.
            var idx = self._lookup_export(export_name)
            if idx >= 0:
                var rc = self._try_scalar_export(idx)
                if rc >= 0:
                    return rc
        return self._exec_wasm_export(
            export_name, args, 0, List[Int](), call_fuel_cap, call_memory_pages_cap
        )

    def call_export_with_world(
        mut self,
        export_name: String,
        mut world: World,
        exposed_tids: List[Int],
        args: List[WasmVal] = List[WasmVal](),
        call_fuel_cap: Int = -1,
        call_memory_pages_cap: Int = -1,
    ) -> Int:
        """Executes exported Wasm32 function via a bounds-checked generational host World handle slot
        with per-call fuel and linear-memory caps."""
        self._sync_entity_handles(world)
        var host_handle = self.bind_host_world(world)
        if host_handle == 0:
            self.last_trap = TRAP_BOUNDS
            self.last_trap_msg = "mod host world slot table exhausted"
            return self.last_trap
        var trap = self._exec_wasm_export(
            export_name, args, host_handle, exposed_tids, call_fuel_cap, call_memory_pages_cap
        )
        _ = self.unbind_host_world(host_handle)
        return trap

    def _make_frame(self, local_func_idx: Int, mut stack: List[WasmVal]) -> Tuple[Bool, _WasmFrame]:
        ref fb = self.module.functions[local_func_idx]
        ref ftype = self.module.types[fb.type_idx]
        var n_params = len(ftype.params)
        if len(stack) < n_params:
            return (False, _WasmFrame(0, List[WasmVal](), 0, 0))
        var n_locals = n_params + len(fb.local_types)
        var locs = List[WasmVal](length=n_locals, fill=WasmVal.i32(0))
        for i in range(n_params - 1, -1, -1):
            locs[i] = stack.pop()
        for j in range(len(fb.local_types)):
            var lt = fb.local_types[j]
            if lt == WASM_VAL_I64:
                locs[n_params + j] = WasmVal.i64(0)
            elif lt == WASM_VAL_F32:
                locs[n_params + j] = WasmVal.f32(Float32(0.0))
            elif lt == WASM_VAL_F64:
                locs[n_params + j] = WasmVal.f64(0.0)
            elif lt == WASM_VAL_V128:
                locs[n_params + j] = WasmVal.v128(0, 0)
            elif lt == WASM_VAL_FUNCREF or lt == WASM_VAL_EXTERNREF:
                locs[n_params + j] = WasmVal.null_ref(lt)
        return (True, _WasmFrame(local_func_idx, locs^, len(stack), len(ftype.results)))

    def _exec_wasm_export_jit(
        mut self,
        local_fidx: Int,
        args: List[WasmVal],
        host_handle: Int,
        exposed_tids: List[Int],
        fuel: Int,
        eff_mem_cap: Int,
    ) -> Int:
        """Executes a compiled Wasm 2.0 export natively via `self.jit_module` W^X machine code."""
        if self._in_jit_call:
            return -1  # Reentrant call falls back cleanly to interpreter
        # Resolve possible indirect misses before the first guest effect.
        # A call cannot restart in the interpreter after an earlier write.
        if self.jit_module.fallback_func_count and len(self.table):
            for target in self.table:
                if target >= len(self.module.imports) and not self.jit_module.is_func_compiled(
                    target - len(self.module.imports)
                ):
                    return -1
        if not self.jit_module.ensure_mapped():
            return -1  # Caller falls back to interpreter
        var type_idx = self.module.functions[local_fidx].type_idx
        var n_params = len(self.module.types[type_idx].params)
        var n_results = len(self.module.types[type_idx].results)
        if len(args) != n_params:
            self.last_trap = TRAP_BOUNDS
            self.last_trap_msg = "argument count mismatch for wasm export"
            return self.last_trap

        # Ensure scratch value stack & shadow arrays are sized
        if len(self._jit_vstack) < JIT_VSTACK_SLOTS:
            self._jit_vstack = List[UInt64](length=JIT_VSTACK_SLOTS, fill=0)
        var param_slots = 0
        for i in range(n_params):
            var pty = self.module.types[type_idx].params[i]
            if pty == WASM_VAL_V128:
                if param_slots + 2 > JIT_VSTACK_SLOTS:
                    self.last_trap = TRAP_STACK_OVERFLOW
                    return self.last_trap
                self._jit_vstack[param_slots] = args[i].bits
                self._jit_vstack[param_slots + 1] = args[i].hi_bits
                param_slots += 2
            else:
                if param_slots + 1 > JIT_VSTACK_SLOTS:
                    self.last_trap = TRAP_STACK_OVERFLOW
                    return self.last_trap
                self._jit_vstack[param_slots] = args[i].bits
                param_slots += 1

        var n_globals = len(self.globals)
        self._jit_globals.clear()
        for gi in range(n_globals):
            self._jit_globals.append(self.globals[gi].bits)

        var n_table = len(self.table)
        self._jit_table.clear()
        for ti in range(n_table):
            self._jit_table.append(Int64(self.table[ti]))

        var n_imports = len(self.module.imports)
        var n_defs = len(self.module.functions)
        var n_total = n_imports + n_defs
        self._jit_func_addrs.clear()
        if n_table > 0:
            for _ in range(n_imports):
                self._jit_func_addrs.append(0)
            for fi in range(n_defs):
                self._jit_func_addrs.append(Int64(self.jit_module.func_runtime_addr(fi)))

        var ctx = self._jit_template
        ctx.mem_base = Int(self.memory.unsafe_ptr()) if len(self.memory) > 0 else 0
        ctx.mem_size = UInt64(len(self.memory))
        ctx.globals_ptr = Int(self._jit_globals.unsafe_ptr()) if n_globals > 0 else 0
        ctx.fuel = Int64(fuel)
        var vbase = Int(self._jit_vstack.unsafe_ptr())
        ctx.args_ptr = vbase
        ctx.results_ptr = vbase
        ctx.vstack_ptr = vbase + param_slots * 8
        ctx.table_ptr = Int(self._jit_table.unsafe_ptr()) if n_table > 0 else 0
        ctx.table_len = UInt64(n_table)
        ctx.func_types_ptr = (
            Int(self.jit_module.canonical_func_types.unsafe_ptr())
            if len(self.jit_module.canonical_func_types) > 0
            else 0
        )
        ctx.call_depth = 0
        ctx.trap_code = 0
        ctx.entry_sp = 0
        ctx.vm_addr = Int(Pointer(to=self))
        ctx.host_handle = Int64(host_handle)
        ctx.exposed_tids_addr = Int(Pointer(to=exposed_tids))
        ctx.mem_cap_pages = UInt64(eff_mem_cap)
        ctx.func_addrs_ptr = Int(self._jit_func_addrs.unsafe_ptr()) if n_table > 0 and n_total > 0 else 0

        self._in_jit_call = True
        var trap = Int(self.jit_module.invoke_trampoline(local_fidx, ctx))
        self._in_jit_call = False

        # Sync mutated globals back to `ModSandboxVm.globals`
        for gi in range(n_globals):
            self.globals[gi].bits = self._jit_globals[gi]

        var rem_fuel = Int(ctx.fuel)
        if rem_fuel < 0:
            rem_fuel = 0
        self.last_fuel_used = max(0, fuel - rem_fuel)
        if trap != TRAP_NONE:
            if self.wasi_exited and self.wasi_exit_code == 0:
                self.last_trap = TRAP_NONE
                self.last_trap_msg = ""
                self.jit_calls += 1
                return TRAP_NONE
            return self._record_jit_trap(trap)

        var res_slot = 0
        for ri in range(n_results):
            var rty = self.module.types[type_idx].results[ri]
            if rty == WASM_VAL_V128:
                self.last_results.append(
                    WasmVal.v128(self._jit_vstack[res_slot], self._jit_vstack[res_slot + 1])
                )
                res_slot += 2
            else:
                self.last_results.append(WasmVal(rty, self._jit_vstack[res_slot]))
                res_slot += 1
        self.jit_calls += 1
        return TRAP_NONE

    def _exec_wasm_export(
        mut self,
        export_name: String,
        args: List[WasmVal],
        host_handle: Int,
        exposed_tids: List[Int],
        call_fuel_cap: Int = -1,
        call_memory_pages_cap: Int = -1,
    ) -> Int:
        self.last_trap = TRAP_NONE
        self.last_trap_msg = ""
        self.last_fuel_used = 0
        self.last_results.clear()
        self.wasi_exited = False
        self.wasi_exit_code = 0
        if not self.wasm_loaded or not self.module.valid:
            self.last_trap = TRAP_INVALID_MODULE
            self.last_trap_msg = "no Wasm32 module loaded"
            return self.last_trap
        var exp_hit = self.module.exports.get(export_name)
        if not exp_hit:
            self.last_trap = TRAP_BOUNDS
            self.last_trap_msg = "wasm export not found: " + export_name
            return self.last_trap
        return self._exec_wasm_func_idx(
            exp_hit.value(), args, host_handle, exposed_tids, call_fuel_cap, call_memory_pages_cap
        )

    def _exec_wasm_func_idx(
        mut self,
        global_fidx: Int,
        args: List[WasmVal],
        host_handle: Int,
        exposed_tids: List[Int],
        call_fuel_cap: Int = -1,
        call_memory_pages_cap: Int = -1,
    ) -> Int:
        self.last_trap = TRAP_NONE
        self.last_trap_msg = ""
        self.last_fuel_used = 0
        self.last_results.clear()
        self.wasi_exited = False
        self.wasi_exit_code = 0
        if not self.wasm_loaded or not self.module.valid:
            self.last_trap = TRAP_INVALID_MODULE
            self.last_trap_msg = "no Wasm32 module loaded"
            return self.last_trap

        var manifest_fuel = min(max(0, self.manifest.fuel_limit), MOD_MAX_FUEL_LIMIT)
        var fuel = manifest_fuel if call_fuel_cap < 0 else min(manifest_fuel, max(0, call_fuel_cap))
        var manifest_mem = min(self.module.max_mem_pages, self.manifest.max_memory_pages)
        var eff_mem_cap = (
            manifest_mem
            if call_memory_pages_cap < 0
            else min(manifest_mem, max(0, call_memory_pages_cap))
        )
        self.last_call_fuel_cap = fuel
        self.last_call_memory_pages_cap = eff_mem_cap
        if self.mem_pages > eff_mem_cap:
            self.last_trap = TRAP_MEMORY_OOB
            self.last_trap_msg = "wasm linear memory exceeds per-call page cap"
            return self.last_trap

        var n_imports = len(self.module.imports)
        if global_fidx < 0:
            self.last_trap = TRAP_BOUNDS
            self.last_trap_msg = "invalid wasm function index"
            return self.last_trap
        if global_fidx < n_imports:
            var imp_tidx = self.module.imports[global_fidx].type_idx
            var imp_n_params = len(self.module.types[imp_tidx].params)
            if len(args) != imp_n_params:
                self.last_trap = TRAP_BOUNDS
                self.last_trap_msg = "argument count mismatch for wasm export"
                return self.last_trap
            var imp_stack = List[WasmVal](capacity=len(args) + 2)
            for i in range(len(args)):
                imp_stack.append(args[i])
            var htrap = self._invoke_wasm_host(
                self.module.imports[global_fidx].host_id, imp_stack, host_handle, exposed_tids, fuel
            )
            if htrap != TRAP_NONE:
                if self.wasi_exited and self.wasi_exit_code == 0:
                    self.last_trap = TRAP_NONE
                    self.last_trap_msg = ""
                    return TRAP_NONE
                self.last_trap = htrap
                return self.last_trap
            for i in range(len(imp_stack)):
                self.last_results.append(imp_stack[i])
            return TRAP_NONE
        if global_fidx - n_imports >= len(self.module.functions):
            self.last_trap = TRAP_BOUNDS
            self.last_trap_msg = "export does not refer to a defined wasm function"
            return self.last_trap
        var entry_local_fidx = global_fidx - n_imports
        var entry_tidx = self.module.functions[entry_local_fidx].type_idx
        var entry_n_params = len(self.module.types[entry_tidx].params)
        if len(args) != entry_n_params:
            self.last_trap = TRAP_BOUNDS
            self.last_trap_msg = "argument count mismatch for wasm export"
            return self.last_trap

        # Fast native W^X ARM64 / x86_64 JIT tier (falls back cleanly to interpreter on any miss or reentrancy)
        if self.enable_jit and not self._in_jit_call and wasm_jit_host_supported():
            if (
                not self.jit_module.valid
                and self.jit_module.compiled_func_count == 0
                and self.jit_module.fallback_func_count == 0
            ):
                self._compile_wasm_jit()
            if self.jit_module.is_func_compiled(entry_local_fidx):
                var jit_rc = self._exec_wasm_export_jit(
                    entry_local_fidx, args, host_handle, exposed_tids, fuel, eff_mem_cap
                )
                if jit_rc >= 0:
                    return jit_rc
            self.jit_fallback_calls += 1

        var stack = List[WasmVal](capacity=256)
        for i in range(len(args)):
            stack.append(args[i])

        var f_res = self._make_frame(entry_local_fidx, stack)
        if not f_res[0]:
            self.last_trap = TRAP_BOUNDS
            self.last_trap_msg = "insufficient arguments for wasm function " + String(global_fidx)
            return self.last_trap

        var frames = List[_WasmFrame](capacity=16)
        frames.append(f_res[1].copy())

        while len(frames) > 0:
            if fuel <= 0:
                self.last_trap = TRAP_OUT_OF_FUEL
                self.last_trap_msg = "wasm instruction fuel exhausted"
                return self.last_trap
            if len(stack) > MOD_MAX_VALUE_STACK:
                self.last_trap = TRAP_STACK_OVERFLOW
                self.last_trap_msg = "wasm value stack overflow"
                return self.last_trap

            var top_fi = len(frames) - 1
            var local_fidx = frames[top_fi].func_idx
            var pc = frames[top_fi].pc
            ref fb = self.module.functions[local_fidx]
            ref code = fb.code
            if pc >= len(code):
                _ = frames.pop()
                continue

            fuel -= 1
            self.last_fuel_used += 1
            var op_pc = pc
            var op = code[pc]
            pc += 1
            frames[top_fi].pc = pc

            # ---- Control instructions ----
            if op == 0x00:  # unreachable
                self.last_trap = TRAP_UNREACHABLE
                self.last_trap_msg = "executed wasm unreachable"
                return self.last_trap
            elif op == 0x01:  # nop
                continue
            elif op == 0x02 or op == 0x03:  # block / loop (multi-value + s33)
                var bt_ar = _decode_blocktype_arities(self.module, code, pc)
                if not bt_ar[0]:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "invalid block/loop blocktype immediate"
                    return self.last_trap
                frames[top_fi].pc = pc
                var p_arity = bt_ar[1]
                var r_arity = bt_ar[2]
                if len(stack) < p_arity:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                var end_pc = Int(fb.jump_end[op_pc])
                frames[top_fi].labels.append(
                    _WasmLabel(op, pc, end_pc, len(stack) - p_arity, p_arity, r_arity)
                )
            elif op == 0x04:  # if (multi-value + s33)
                var bt_ar = _decode_blocktype_arities(self.module, code, pc)
                if not bt_ar[0]:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "invalid if blocktype immediate"
                    return self.last_trap
                var p_arity = bt_ar[1]
                var r_arity = bt_ar[2]
                if len(stack) < 1 + p_arity:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var cond = stack.pop().as_i32()
                var base_h = len(stack) - p_arity
                var else_pc = Int(fb.jump_else[op_pc])
                var end_pc = Int(fb.jump_end[op_pc])
                if cond != 0:
                    frames[top_fi].pc = pc
                    frames[top_fi].labels.append(_WasmLabel(0x04, pc, end_pc, base_h, p_arity, r_arity))
                elif else_pc >= 0:
                    frames[top_fi].pc = else_pc
                    frames[top_fi].labels.append(_WasmLabel(0x04, else_pc, end_pc, base_h, p_arity, r_arity))
                else:
                    frames[top_fi].pc = end_pc
            elif op == 0x05:  # else (reached at end of taken `if` branch -> jump to `end`)
                if len(frames[top_fi].labels) == 0:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                var lbl = frames[top_fi].labels.pop()
                frames[top_fi].pc = lbl.end_pc
            elif op == 0x0B:  # end
                if len(frames[top_fi].labels) > 0:
                    _ = frames[top_fi].labels.pop()
                else:
                    _ = frames.pop()
            elif op == 0x0C or op == 0x0D or op == 0x0E:  # br / br_if / br_table
                var depth: Int
                var do_branch = True
                if op == 0x0C:
                    depth = Int(_read_u32_leb_code(code, pc))
                    frames[top_fi].pc = pc
                elif op == 0x0D:
                    depth = Int(_read_u32_leb_code(code, pc))
                    frames[top_fi].pc = pc
                    if len(stack) < 1:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    do_branch = stack.pop().as_i32() != 0
                else:
                    var cnt = Int(_read_u32_leb_code(code, pc))
                    var targets = List[Int](capacity=cnt + 1)
                    for _ in range(cnt + 1):
                        targets.append(Int(_read_u32_leb_code(code, pc)))
                    frames[top_fi].pc = pc
                    if len(stack) < 1:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var idx = Int(stack.pop().as_u32())
                    depth = targets[idx] if idx < cnt else targets[cnt]
                if do_branch:
                    var n_lbl = len(frames[top_fi].labels)
                    if depth == n_lbl:
                        # Branch out of function body (equivalent to return)
                        var arity = frames[top_fi].result_arity
                        var sbase = frames[top_fi].stack_base
                        var keep = List[WasmVal](capacity=arity)
                        for _ in range(arity):
                            if len(stack) > 0:
                                keep.append(stack.pop())
                        while len(stack) > sbase:
                            _ = stack.pop()
                        for k in range(len(keep) - 1, -1, -1):
                            stack.append(keep[k])
                        _ = frames.pop()
                    elif depth > n_lbl:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    else:
                        var target_idx = n_lbl - 1 - depth
                        var lbl = frames[top_fi].labels[target_idx]
                        if lbl.kind == 0x03:  # loop: keep loop label, preserve param_arity, jump to start_pc
                            var keep = List[WasmVal](capacity=lbl.param_arity)
                            for _ in range(lbl.param_arity):
                                if len(stack) > 0:
                                    keep.append(stack.pop())
                            while len(frames[top_fi].labels) > target_idx + 1:
                                _ = frames[top_fi].labels.pop()
                            while len(stack) > lbl.stack_height:
                                _ = stack.pop()
                            for k in range(len(keep) - 1, -1, -1):
                                stack.append(keep[k])
                            frames[top_fi].pc = lbl.start_pc
                        else:  # block / if: pop label, preserve result_arity, jump to end_pc
                            var keep = List[WasmVal](capacity=lbl.result_arity)
                            for _ in range(lbl.result_arity):
                                if len(stack) > 0:
                                    keep.append(stack.pop())
                            while len(frames[top_fi].labels) > target_idx:
                                _ = frames[top_fi].labels.pop()
                            while len(stack) > lbl.stack_height:
                                _ = stack.pop()
                            for k in range(len(keep) - 1, -1, -1):
                                stack.append(keep[k])
                            frames[top_fi].pc = lbl.end_pc
            elif op == 0x0F:  # return
                var arity = frames[top_fi].result_arity
                var sbase = frames[top_fi].stack_base
                var keep = List[WasmVal](capacity=arity)
                for _ in range(arity):
                    if len(stack) > 0:
                        keep.append(stack.pop())
                while len(stack) > sbase:
                    _ = stack.pop()
                for k in range(len(keep) - 1, -1, -1):
                    stack.append(keep[k])
                _ = frames.pop()
            elif op == 0x10:  # call
                var target_fn = Int(_read_u32_leb_code(code, pc))
                frames[top_fi].pc = pc
                if target_fn < n_imports:
                    var hid = self.module.imports[target_fn].host_id
                    var htrap = self._invoke_wasm_host(hid, stack, host_handle, exposed_tids, fuel)
                    if htrap != TRAP_NONE:
                        if self.wasi_exited and self.wasi_exit_code == 0:
                            self.last_trap = TRAP_NONE
                            self.last_trap_msg = ""
                            return TRAP_NONE
                        self.last_trap = htrap
                        return self.last_trap
                else:
                    var lf = target_fn - n_imports
                    if lf < 0 or lf >= len(self.module.functions):
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    if len(frames) >= MOD_MAX_CALL_DEPTH:
                        self.last_trap = TRAP_STACK_OVERFLOW
                        self.last_trap_msg = "wasm call stack depth exceeded"
                        return self.last_trap
                    var nf = self._make_frame(lf, stack)
                    if not nf[0]:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    frames.append(nf[1].copy())
            elif op == 0x11:  # call_indirect
                var expected_tidx = Int(_read_u32_leb_code(code, pc))
                var tbl_idx = Int(_read_u32_leb_code(code, pc))
                frames[top_fi].pc = pc
                if tbl_idx != 0 or expected_tidx < 0 or expected_tidx >= len(self.module.types):
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm: call_indirect invalid table or type index"
                    return self.last_trap
                if len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                var elem_idx = Int(stack.pop().as_u32())
                if elem_idx < 0 or elem_idx >= len(self.table):
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm: call_indirect table index out of bounds"
                    return self.last_trap
                var target_fn = self.table[elem_idx]
                if target_fn < 0:
                    self.last_trap = TRAP_UNREACHABLE
                    self.last_trap_msg = "wasm: call_indirect uninitialized table slot"
                    return self.last_trap
                var actual_tidx = (
                    self.module.imports[target_fn].type_idx
                    if target_fn < n_imports
                    else self.module.func_type_indices[target_fn - n_imports]
                )
                ref exp_ft = self.module.types[expected_tidx]
                ref act_ft = self.module.types[actual_tidx]
                var sig_ok = len(exp_ft.params) == len(act_ft.params) and len(exp_ft.results) == len(act_ft.results)
                if sig_ok:
                    for pi in range(len(exp_ft.params)):
                        if exp_ft.params[pi] != act_ft.params[pi]:
                            sig_ok = False
                            break
                if sig_ok:
                    for ri in range(len(exp_ft.results)):
                        if exp_ft.results[ri] != act_ft.results[ri]:
                            sig_ok = False
                            break
                if not sig_ok:
                    self.last_trap = TRAP_INVALID_OP
                    self.last_trap_msg = "wasm: call_indirect indirect signature mismatch"
                    return self.last_trap
                if target_fn < n_imports:
                    var hid = self.module.imports[target_fn].host_id
                    var htrap = self._invoke_wasm_host(hid, stack, host_handle, exposed_tids, fuel)
                    if htrap != TRAP_NONE:
                        if self.wasi_exited and self.wasi_exit_code == 0:
                            self.last_trap = TRAP_NONE
                            self.last_trap_msg = ""
                            return TRAP_NONE
                        self.last_trap = htrap
                        return self.last_trap
                else:
                    var lf = target_fn - n_imports
                    if lf < 0 or lf >= len(self.module.functions):
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    if len(frames) >= MOD_MAX_CALL_DEPTH:
                        self.last_trap = TRAP_STACK_OVERFLOW
                        self.last_trap_msg = "wasm call stack depth exceeded"
                        return self.last_trap
                    var nf = self._make_frame(lf, stack)
                    if not nf[0]:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    frames.append(nf[1].copy())
            elif op == 0x12 or op == 0x13:  # return_call / return_call_indirect (Wasm 3.0 tail calls!)
                var target_fn: Int
                if op == 0x12:
                    target_fn = Int(_read_u32_leb_code(code, pc))
                    frames[top_fi].pc = pc
                else:
                    var expected_tidx = Int(_read_u32_leb_code(code, pc))
                    var tbl_idx = Int(_read_u32_leb_code(code, pc))
                    frames[top_fi].pc = pc
                    if tbl_idx != 0 or expected_tidx < 0 or expected_tidx >= len(self.module.types):
                        self.last_trap = TRAP_BOUNDS
                        self.last_trap_msg = "wasm: return_call_indirect invalid table or type index"
                        return self.last_trap
                    if len(stack) < 1:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var elem_idx = Int(stack.pop().as_u32())
                    if elem_idx < 0 or elem_idx >= len(self.table):
                        self.last_trap = TRAP_BOUNDS
                        self.last_trap_msg = "wasm: return_call_indirect table index out of bounds"
                        return self.last_trap
                    target_fn = self.table[elem_idx]
                    if target_fn < 0:
                        self.last_trap = TRAP_UNREACHABLE
                        self.last_trap_msg = "wasm: return_call_indirect uninitialized table slot"
                        return self.last_trap
                    var actual_tidx = (
                        self.module.imports[target_fn].type_idx
                        if target_fn < n_imports
                        else self.module.func_type_indices[target_fn - n_imports]
                    )
                    if not _val_types_equal(
                        self.module.types[expected_tidx].params, self.module.types[actual_tidx].params
                    ) or not _val_types_equal(
                        self.module.types[expected_tidx].results, self.module.types[actual_tidx].results
                    ):
                        self.last_trap = TRAP_INVALID_OP
                        self.last_trap_msg = "wasm: return_call_indirect signature mismatch"
                        return self.last_trap
                var c_tidx = (
                    self.module.imports[target_fn].type_idx
                    if target_fn < n_imports
                    else self.module.func_type_indices[target_fn - n_imports]
                )
                var c_np = len(self.module.types[c_tidx].params)
                if len(stack) < c_np:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                var sbase = frames[top_fi].stack_base
                var keep_args = List[WasmVal](capacity=c_np)
                for _ in range(c_np):
                    keep_args.append(stack.pop())
                while len(stack) > sbase:
                    _ = stack.pop()
                for k in range(c_np - 1, -1, -1):
                    stack.append(keep_args[k])
                if target_fn < n_imports:
                    var hid = self.module.imports[target_fn].host_id
                    var htrap = self._invoke_wasm_host(hid, stack, host_handle, exposed_tids, fuel)
                    if htrap != TRAP_NONE:
                        if self.wasi_exited and self.wasi_exit_code == 0:
                            self.last_trap = TRAP_NONE
                            self.last_trap_msg = ""
                            return TRAP_NONE
                        self.last_trap = htrap
                        return self.last_trap
                    _ = frames.pop()
                else:
                    var lf = target_fn - n_imports
                    if lf < 0 or lf >= len(self.module.functions):
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var nf = self._make_frame(lf, stack)
                    if not nf[0]:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    # Reuse current frame in place: O(1) call-frame depth for arbitrary tail recursion!
                    frames[top_fi] = nf[1].copy()

            # ---- Parametric instructions ----
            elif op == 0x1A:  # drop
                if len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                _ = stack.pop()
            elif op == 0x1B or op == 0x1C:  # select / select t* (Wasm 2.0)
                if op == 0x1C:
                    var nv = Int(_read_u32_leb_code(code, pc))
                    pc += nv
                    frames[top_fi].pc = pc
                if len(stack) < 3:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                var c = stack.pop().as_i32()
                var v2 = stack.pop()
                var v1 = stack.pop()
                stack.append(v1 if c != 0 else v2)

            # ---- Variable instructions ----
            elif op == 0x20:  # local.get
                var idx = Int(_read_u32_leb_code(code, pc))
                frames[top_fi].pc = pc
                if idx < 0 or idx >= len(frames[top_fi].locals):
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                stack.append(frames[top_fi].locals[idx])
            elif op == 0x21:  # local.set
                var idx = Int(_read_u32_leb_code(code, pc))
                frames[top_fi].pc = pc
                if idx < 0 or idx >= len(frames[top_fi].locals) or len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                frames[top_fi].locals[idx] = stack.pop()
            elif op == 0x22:  # local.tee
                var idx = Int(_read_u32_leb_code(code, pc))
                frames[top_fi].pc = pc
                if idx < 0 or idx >= len(frames[top_fi].locals) or len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                frames[top_fi].locals[idx] = stack[len(stack) - 1]
            elif op == 0x23:  # global.get
                var idx = Int(_read_u32_leb_code(code, pc))
                frames[top_fi].pc = pc
                if idx < 0 or idx >= len(self.globals):
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                stack.append(self.globals[idx])
            elif op == 0x24:  # global.set
                var idx = Int(_read_u32_leb_code(code, pc))
                frames[top_fi].pc = pc
                if idx < 0 or idx >= len(self.globals) or len(stack) < 1 or not self.module.globals[idx].mutable:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                self.globals[idx] = stack.pop()
            elif op == 0x25:  # table.get (Wasm 2.0)
                var tidx = Int(_read_u32_leb_code(code, pc))
                frames[top_fi].pc = pc
                if tidx != 0 or len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                var elem_i = Int(stack.pop().as_u32())
                if elem_i < 0 or elem_i >= len(self.table):
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm table.get out of bounds"
                    return self.last_trap
                stack.append(WasmVal.funcref(self.table[elem_i]))
            elif op == 0x26:  # table.set (Wasm 2.0)
                var tidx = Int(_read_u32_leb_code(code, pc))
                frames[top_fi].pc = pc
                if tidx != 0 or len(stack) < 2:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                var rval = stack.pop()
                var elem_i = Int(stack.pop().as_u32())
                if elem_i < 0 or elem_i >= len(self.table):
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm table.set out of bounds"
                    return self.last_trap
                self.table[elem_i] = Int(Int64(rval.bits))

            # ---- Bounds-checked linear memory instructions ----
            elif op >= 0x28 and op <= 0x3E:
                _ = _read_u32_leb_code(code, pc)  # align hint
                var mem_off = _read_u32_leb_code(code, pc)
                frames[top_fi].pc = pc
                if op <= 0x35:  # load
                    if len(stack) < 1:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var base = stack.pop().as_u32()
                    if op == 0x28:  # i32.load
                        var b = self._mem_bounds_ok(base, mem_off, 4)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            self.last_trap_msg = "wasm i32.load out of bounds"
                            return self.last_trap
                        var v = (
                            UInt32(self.memory[b[1]])
                            | (UInt32(self.memory[b[1] + 1]) << 8)
                            | (UInt32(self.memory[b[1] + 2]) << 16)
                            | (UInt32(self.memory[b[1] + 3]) << 24)
                        )
                        stack.append(WasmVal.i32(Int32(v)))
                    elif op == 0x29:  # i64.load
                        var b = self._mem_bounds_ok(base, mem_off, 8)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            return self.last_trap
                        var v: UInt64 = 0
                        for k in range(8):
                            v |= UInt64(self.memory[b[1] + k]) << UInt64(k * 8)
                        stack.append(WasmVal.i64(Int64(v)))
                    elif op == 0x2A:  # f32.load
                        var b = self._mem_bounds_ok(base, mem_off, 4)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            return self.last_trap
                        var v = (
                            UInt32(self.memory[b[1]])
                            | (UInt32(self.memory[b[1] + 1]) << 8)
                            | (UInt32(self.memory[b[1] + 2]) << 16)
                            | (UInt32(self.memory[b[1] + 3]) << 24)
                        )
                        stack.append(WasmVal.f32(f32_from_bits(v)))
                    elif op == 0x2B:  # f64.load
                        var b = self._mem_bounds_ok(base, mem_off, 8)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            return self.last_trap
                        var v: UInt64 = 0
                        for k in range(8):
                            v |= UInt64(self.memory[b[1] + k]) << UInt64(k * 8)
                        stack.append(WasmVal.f64(f64_from_bits(v)))
                    elif op == 0x2C or op == 0x2D:  # i32.load8_s / u
                        var b = self._mem_bounds_ok(base, mem_off, 1)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            return self.last_trap
                        var bv = self.memory[b[1]]
                        var iv = Int32(Int8(bv)) if op == 0x2C else Int32(UInt32(bv))
                        stack.append(WasmVal.i32(iv))
                    elif op == 0x2E or op == 0x2F:  # i32.load16_s / u
                        var b = self._mem_bounds_ok(base, mem_off, 2)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            return self.last_trap
                        var u16 = UInt16(self.memory[b[1]]) | (UInt16(self.memory[b[1] + 1]) << 8)
                        var iv = Int32(Int16(u16)) if op == 0x2E else Int32(UInt32(u16))
                        stack.append(WasmVal.i32(iv))
                    elif op == 0x30 or op == 0x31:  # i64.load8_s / u
                        var b = self._mem_bounds_ok(base, mem_off, 1)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            return self.last_trap
                        var bv = self.memory[b[1]]
                        var iv = Int64(Int8(bv)) if op == 0x30 else Int64(UInt64(bv))
                        stack.append(WasmVal.i64(iv))
                    elif op == 0x32 or op == 0x33:  # i64.load16_s / u
                        var b = self._mem_bounds_ok(base, mem_off, 2)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            return self.last_trap
                        var u16 = UInt16(self.memory[b[1]]) | (UInt16(self.memory[b[1] + 1]) << 8)
                        var iv = Int64(Int16(u16)) if op == 0x32 else Int64(UInt64(u16))
                        stack.append(WasmVal.i64(iv))
                    elif op == 0x34 or op == 0x35:  # i64.load32_s / u
                        var b = self._mem_bounds_ok(base, mem_off, 4)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            return self.last_trap
                        var u32 = (
                            UInt32(self.memory[b[1]])
                            | (UInt32(self.memory[b[1] + 1]) << 8)
                            | (UInt32(self.memory[b[1] + 2]) << 16)
                            | (UInt32(self.memory[b[1] + 3]) << 24)
                        )
                        var iv = Int64(Int32(u32)) if op == 0x34 else Int64(UInt64(u32))
                        stack.append(WasmVal.i64(iv))
                    else:
                        self.last_trap = TRAP_INVALID_OP
                        return self.last_trap
                else:  # store (0x36..0x3E)
                    if len(stack) < 2:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var val = stack.pop()
                    var base = stack.pop().as_u32()
                    if op == 0x36 or op == 0x38 or op == 0x3E:  # i32.store / f32.store / i64.store32
                        var b = self._mem_bounds_ok(base, mem_off, 4)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            self.last_trap_msg = "wasm store out of bounds"
                            return self.last_trap
                        var u = UInt32(val.bits & 0xFFFFFFFF)
                        self.memory[b[1]] = UInt8(u & 0xFF)
                        self.memory[b[1] + 1] = UInt8((u >> 8) & 0xFF)
                        self.memory[b[1] + 2] = UInt8((u >> 16) & 0xFF)
                        self.memory[b[1] + 3] = UInt8((u >> 24) & 0xFF)
                    elif op == 0x37 or op == 0x39:  # i64.store / f64.store
                        var b = self._mem_bounds_ok(base, mem_off, 8)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            return self.last_trap
                        for k in range(8):
                            self.memory[b[1] + k] = UInt8((val.bits >> UInt64(k * 8)) & 0xFF)
                    elif op == 0x3A or op == 0x3C:  # i32.store8 / i64.store8
                        var b = self._mem_bounds_ok(base, mem_off, 1)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            return self.last_trap
                        self.memory[b[1]] = UInt8(val.bits & 0xFF)
                    elif op == 0x3B or op == 0x3D:  # i32.store16 / i64.store16
                        var b = self._mem_bounds_ok(base, mem_off, 2)
                        if not b[0]:
                            self.last_trap = TRAP_MEMORY_OOB
                            return self.last_trap
                        self.memory[b[1]] = UInt8(val.bits & 0xFF)
                        self.memory[b[1] + 1] = UInt8((val.bits >> 8) & 0xFF)
                    else:
                        self.last_trap = TRAP_INVALID_OP
                        return self.last_trap
            elif op == 0x3F:  # memory.size
                if pc >= len(code):
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                frames[top_fi].pc = pc + 1
                stack.append(WasmVal.i32(Int32(self.mem_pages)))
            elif op == 0x40:  # memory.grow
                if pc >= len(code) or len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                frames[top_fi].pc = pc + 1
                var delta = Int(stack.pop().as_u32())
                var cap_pages = eff_mem_cap
                if delta < 0 or self.mem_pages + delta > cap_pages:
                    stack.append(WasmVal.i32(-1))
                else:
                    var old_pages = self.mem_pages
                    var add_bytes = delta * MOD_WASM_PAGE_BYTES
                    self.memory.resize(len(self.memory) + add_bytes, UInt8(0))
                    self.mem_pages += delta
                    stack.append(WasmVal.i32(Int32(old_pages)))

            # ---- Constants ----
            elif op == 0x41:  # i32.const
                var v = _read_i32_leb_code(code, pc)
                frames[top_fi].pc = pc
                stack.append(WasmVal.i32(v))
            elif op == 0x42:  # i64.const
                var v = _read_i64_leb_code(code, pc)
                frames[top_fi].pc = pc
                stack.append(WasmVal.i64(v))
            elif op == 0x43:  # f32.const
                if pc + 4 > len(code):
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "truncated f32.const immediate"
                    return self.last_trap
                var bits = (
                    UInt32(code[pc])
                    | (UInt32(code[pc + 1]) << 8)
                    | (UInt32(code[pc + 2]) << 16)
                    | (UInt32(code[pc + 3]) << 24)
                )
                frames[top_fi].pc = pc + 4
                stack.append(WasmVal.f32(f32_from_bits(bits)))
            elif op == 0x44:  # f64.const
                if pc + 8 > len(code):
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "truncated f64.const immediate"
                    return self.last_trap
                var bits: UInt64 = 0
                for k in range(8):
                    bits |= UInt64(code[pc + k]) << UInt64(k * 8)
                frames[top_fi].pc = pc + 8
                stack.append(WasmVal.f64(f64_from_bits(bits)))

            # ---- Comparisons (bounds-checked operand pops) ----
            elif op == 0x45:  # i32.eqz
                if len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var a = stack.pop().as_i32()
                stack.append(WasmVal.i32(Int32(1) if a == 0 else Int32(0)))
            elif op >= 0x46 and op <= 0x4F:  # i32 relops
                if len(stack) < 2:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var b = stack.pop()
                var a = stack.pop()
                var res = False
                if op == 0x46: res = a.as_i32() == b.as_i32()
                elif op == 0x47: res = a.as_i32() != b.as_i32()
                elif op == 0x48: res = a.as_i32() < b.as_i32()
                elif op == 0x49: res = a.as_u32() < b.as_u32()
                elif op == 0x4A: res = a.as_i32() > b.as_i32()
                elif op == 0x4B: res = a.as_u32() > b.as_u32()
                elif op == 0x4C: res = a.as_i32() <= b.as_i32()
                elif op == 0x4D: res = a.as_u32() <= b.as_u32()
                elif op == 0x4E: res = a.as_i32() >= b.as_i32()
                elif op == 0x4F: res = a.as_u32() >= b.as_u32()
                stack.append(WasmVal.i32(Int32(1) if res else Int32(0)))
            elif op == 0x50:  # i64.eqz
                if len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var a = stack.pop().as_i64()
                stack.append(WasmVal.i32(Int32(1) if a == 0 else Int32(0)))
            elif op >= 0x51 and op <= 0x5A:  # i64 relops
                if len(stack) < 2:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var b = stack.pop()
                var a = stack.pop()
                var res = False
                if op == 0x51: res = a.as_i64() == b.as_i64()
                elif op == 0x52: res = a.as_i64() != b.as_i64()
                elif op == 0x53: res = a.as_i64() < b.as_i64()
                elif op == 0x54: res = a.bits < b.bits
                elif op == 0x55: res = a.as_i64() > b.as_i64()
                elif op == 0x56: res = a.bits > b.bits
                elif op == 0x57: res = a.as_i64() <= b.as_i64()
                elif op == 0x58: res = a.bits <= b.bits
                elif op == 0x59: res = a.as_i64() >= b.as_i64()
                elif op == 0x5A: res = a.bits >= b.bits
                stack.append(WasmVal.i32(Int32(1) if res else Int32(0)))
            elif op >= 0x5B and op <= 0x60:  # f32 relops
                if len(stack) < 2:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var b = stack.pop().as_f32()
                var a = stack.pop().as_f32()
                var res = False
                if op == 0x5B: res = a == b
                elif op == 0x5C: res = a != b
                elif op == 0x5D: res = a < b
                elif op == 0x5E: res = a > b
                elif op == 0x5F: res = a <= b
                elif op == 0x60: res = a >= b
                stack.append(WasmVal.i32(Int32(1) if res else Int32(0)))
            elif op >= 0x61 and op <= 0x66:  # f64 relops
                if len(stack) < 2:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var b = stack.pop().as_f64()
                var a = stack.pop().as_f64()
                var res = False
                if op == 0x61: res = a == b
                elif op == 0x62: res = a != b
                elif op == 0x63: res = a < b
                elif op == 0x64: res = a > b
                elif op == 0x65: res = a <= b
                elif op == 0x66: res = a >= b
                stack.append(WasmVal.i32(Int32(1) if res else Int32(0)))

            # ---- i32 unary & binary numeric ops ----
            elif op >= 0x67 and op <= 0x69:
                if len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                var au = stack.pop().as_u32()
                if op == 0x67: stack.append(WasmVal.i32(_clz32(au)))
                elif op == 0x68: stack.append(WasmVal.i32(_ctz32(au)))
                else: stack.append(WasmVal.i32(_popcnt32(au)))
            elif op >= 0x6A and op <= 0x78:
                if len(stack) < 2:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var b = stack.pop()
                var a = stack.pop()
                var ai = a.as_i32()
                var bi = b.as_i32()
                var au = a.as_u32()
                var bu = b.as_u32()
                if op == 0x6A: stack.append(WasmVal.i32(Int32(au + bu)))
                elif op == 0x6B: stack.append(WasmVal.i32(Int32(au - bu)))
                elif op == 0x6C: stack.append(WasmVal.i32(Int32(au * bu)))
                elif op == 0x6D:  # div_s (truncating toward zero; traps on /0 and INT32_MIN / -1)
                    if bi == 0:
                        self.last_trap = TRAP_DIV_BY_ZERO
                        self.last_trap_msg = "wasm i32.div_s divide by zero"
                        return self.last_trap
                    if ai == Int32(-2147483648) and bi == Int32(-1):
                        self.last_trap = TRAP_INT_OVERFLOW
                        self.last_trap_msg = "wasm i32.div_s integer overflow (INT32_MIN / -1)"
                        return self.last_trap
                    var neg = (ai < 0) != (bi < 0)
                    var ua = UInt64(-Int64(ai)) if ai < 0 else UInt64(Int64(ai))
                    var ub = UInt64(-Int64(bi)) if bi < 0 else UInt64(Int64(bi))
                    var q = Int64(ua // ub)
                    stack.append(WasmVal.i32(Int32(-q if neg else q)))
                elif op == 0x6E:  # div_u
                    if bu == 0:
                        self.last_trap = TRAP_DIV_BY_ZERO
                        self.last_trap_msg = "wasm i32.div_u divide by zero"
                        return self.last_trap
                    stack.append(WasmVal.i32(Int32(au // bu)))
                elif op == 0x6F:  # rem_s (truncating toward zero; INT32_MIN % -1 == 0 per Wasm spec)
                    if bi == 0:
                        self.last_trap = TRAP_DIV_BY_ZERO
                        self.last_trap_msg = "wasm i32.rem_s divide by zero"
                        return self.last_trap
                    if ai == Int32(-2147483648) and bi == Int32(-1):
                        stack.append(WasmVal.i32(Int32(0)))
                    else:
                        var ua = UInt64(-Int64(ai)) if ai < 0 else UInt64(Int64(ai))
                        var ub = UInt64(-Int64(bi)) if bi < 0 else UInt64(Int64(bi))
                        var r = Int64(ua % ub)
                        stack.append(WasmVal.i32(Int32(-r if ai < 0 else r)))
                elif op == 0x70:  # rem_u
                    if bu == 0:
                        self.last_trap = TRAP_DIV_BY_ZERO
                        self.last_trap_msg = "wasm i32.rem_u divide by zero"
                        return self.last_trap
                    stack.append(WasmVal.i32(Int32(au % bu)))
                elif op == 0x71: stack.append(WasmVal.i32(Int32(au & bu)))
                elif op == 0x72: stack.append(WasmVal.i32(Int32(au | bu)))
                elif op == 0x73: stack.append(WasmVal.i32(Int32(au ^ bu)))
                elif op == 0x74: stack.append(WasmVal.i32(Int32(au << (bu & 31))))
                elif op == 0x75: stack.append(WasmVal.i32(ai >> Int32(bu & 31)))
                elif op == 0x76: stack.append(WasmVal.i32(Int32(au >> (bu & 31))))
                elif op == 0x77:
                    var s = bu & 31
                    stack.append(WasmVal.i32(Int32((au << s) | (au >> ((32 - s) & 31)))))
                elif op == 0x78:
                    var s = bu & 31
                    stack.append(WasmVal.i32(Int32((au >> s) | (au << ((32 - s) & 31)))))

            # ---- i64 unary & binary numeric ops ----
            elif op >= 0x79 and op <= 0x7B:
                if len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                var au = stack.pop().bits
                if op == 0x79: stack.append(WasmVal.i64(_clz64(au)))
                elif op == 0x7A: stack.append(WasmVal.i64(_ctz64(au)))
                else: stack.append(WasmVal.i64(_popcnt64(au)))
            elif op >= 0x7C and op <= 0x8A:
                if len(stack) < 2:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var b = stack.pop()
                var a = stack.pop()
                var ai = a.as_i64()
                var bi = b.as_i64()
                var au = a.bits
                var bu = b.bits
                if op == 0x7C: stack.append(WasmVal.i64(Int64(au + bu)))
                elif op == 0x7D: stack.append(WasmVal.i64(Int64(au - bu)))
                elif op == 0x7E: stack.append(WasmVal.i64(Int64(au * bu)))
                elif op == 0x7F:  # i64.div_s
                    if bi == 0:
                        self.last_trap = TRAP_DIV_BY_ZERO
                        self.last_trap_msg = "wasm i64.div_s divide by zero"
                        return self.last_trap
                    if au == UInt64(0x8000000000000000) and bi == Int64(-1):
                        self.last_trap = TRAP_INT_OVERFLOW
                        self.last_trap_msg = "wasm i64.div_s integer overflow (INT64_MIN / -1)"
                        return self.last_trap
                    var neg = (ai < 0) != (bi < 0)
                    var ua = (UInt64(0) - au) if ai < 0 else au
                    var ub = (UInt64(0) - bu) if bi < 0 else bu
                    var q = ua // ub
                    stack.append(WasmVal.i64(Int64(UInt64(0) - q) if neg else Int64(q)))
                elif op == 0x80:
                    if bu == 0:
                        self.last_trap = TRAP_DIV_BY_ZERO
                        self.last_trap_msg = "wasm i64.div_u divide by zero"
                        return self.last_trap
                    stack.append(WasmVal.i64(Int64(au // bu)))
                elif op == 0x81:  # i64.rem_s
                    if bi == 0:
                        self.last_trap = TRAP_DIV_BY_ZERO
                        self.last_trap_msg = "wasm i64.rem_s divide by zero"
                        return self.last_trap
                    if au == UInt64(0x8000000000000000) and bi == Int64(-1):
                        stack.append(WasmVal.i64(Int64(0)))
                    else:
                        var ua = (UInt64(0) - au) if ai < 0 else au
                        var ub = (UInt64(0) - bu) if bi < 0 else bu
                        var r = ua % ub
                        stack.append(WasmVal.i64(Int64(UInt64(0) - r) if ai < 0 else Int64(r)))
                elif op == 0x82:
                    if bu == 0:
                        self.last_trap = TRAP_DIV_BY_ZERO
                        self.last_trap_msg = "wasm i64.rem_u divide by zero"
                        return self.last_trap
                    stack.append(WasmVal.i64(Int64(au % bu)))
                elif op == 0x83: stack.append(WasmVal.i64(Int64(au & bu)))
                elif op == 0x84: stack.append(WasmVal.i64(Int64(au | bu)))
                elif op == 0x85: stack.append(WasmVal.i64(Int64(au ^ bu)))
                elif op == 0x86: stack.append(WasmVal.i64(Int64(au << (bu & 63))))
                elif op == 0x87: stack.append(WasmVal.i64(ai >> Int64(bu & 63)))
                elif op == 0x88: stack.append(WasmVal.i64(Int64(au >> (bu & 63))))
                elif op == 0x89:
                    var s = bu & 63
                    stack.append(WasmVal.i64(Int64((au << s) | (au >> ((64 - s) & 63)))))
                elif op == 0x8A:
                    var s = bu & 63
                    stack.append(WasmVal.i64(Int64((au >> s) | (au << ((64 - s) & 63)))))

            # ---- f32 numeric ops ----
            elif op >= 0x8B and op <= 0x91:
                if len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var a = stack.pop().as_f32()
                if op == 0x8B: stack.append(WasmVal.f32(abs(a)))
                elif op == 0x8C: stack.append(WasmVal.f32(-a))
                elif op == 0x8D: stack.append(WasmVal.f32(ceil(a)))
                elif op == 0x8E: stack.append(WasmVal.f32(floor(a)))
                elif op == 0x8F: stack.append(WasmVal.f32(trunc(a)))
                elif op == 0x90: stack.append(WasmVal.f32(_nearest_f32(a)))
                elif op == 0x91: stack.append(WasmVal.f32(quiet_nan() if a < Float32(0.0) else sqrt(a)))
            elif op >= 0x92 and op <= 0x98:
                if len(stack) < 2:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var b = stack.pop().as_f32()
                var a = stack.pop().as_f32()
                if op == 0x92: stack.append(WasmVal.f32(a + b))
                elif op == 0x93: stack.append(WasmVal.f32(a - b))
                elif op == 0x94: stack.append(WasmVal.f32(a * b))
                elif op == 0x95: stack.append(WasmVal.f32(a / b))
                elif op == 0x96: stack.append(WasmVal.f32(_wasm_f32_min(a, b)))
                elif op == 0x97: stack.append(WasmVal.f32(_wasm_f32_max(a, b)))
                elif op == 0x98:
                    var ab = f32_bits(a) & 0x7FFFFFFF
                    var sb = f32_bits(b) & 0x80000000
                    stack.append(WasmVal.f32(f32_from_bits(ab | sb)))

            # ---- f64 numeric ops ----
            elif op >= 0x99 and op <= 0x9F:
                if len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var a = stack.pop().as_f64()
                if op == 0x99: stack.append(WasmVal.f64(abs(a)))
                elif op == 0x9A: stack.append(WasmVal.f64(-a))
                elif op == 0x9B: stack.append(WasmVal.f64(ceil(a)))
                elif op == 0x9C: stack.append(WasmVal.f64(floor(a)))
                elif op == 0x9D: stack.append(WasmVal.f64(trunc(a)))
                elif op == 0x9E: stack.append(WasmVal.f64(_nearest_f64(a)))
                elif op == 0x9F: stack.append(WasmVal.f64(quiet_nan_f64() if a < 0.0 else sqrt(a)))
            elif op >= 0xA0 and op <= 0xA6:
                if len(stack) < 2:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                var b = stack.pop().as_f64()
                var a = stack.pop().as_f64()
                if op == 0xA0: stack.append(WasmVal.f64(a + b))
                elif op == 0xA1: stack.append(WasmVal.f64(a - b))
                elif op == 0xA2: stack.append(WasmVal.f64(a * b))
                elif op == 0xA3: stack.append(WasmVal.f64(a / b))
                elif op == 0xA4: stack.append(WasmVal.f64(_wasm_f64_min(a, b)))
                elif op == 0xA5: stack.append(WasmVal.f64(_wasm_f64_max(a, b)))
                elif op == 0xA6:
                    var ab = f64_bits(a) & 0x7FFFFFFFFFFFFFFF
                    var sb = f64_bits(b) & 0x8000000000000000
                    stack.append(WasmVal.f64(f64_from_bits(ab | sb)))

            # ---- Conversions & Wasm 2.0 Sign-Extension (0xA7..0xC4) ----
            elif op >= 0xA7 and op <= 0xC4:
                if len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    self.last_trap_msg = "wasm operand stack underflow"
                    return self.last_trap
                if op == 0xA7:  # i32.wrap_i64
                    stack.append(WasmVal.i32(Int32(UInt32(stack.pop().bits & 0xFFFFFFFF))))
                elif op == 0xA8:  # i32.trunc_f32_s
                    var fv = stack.pop().as_f32()
                    if not isfinite(fv) or Float64(fv) <= -2147483649.0 or Float64(fv) >= 2147483648.0:
                        self.last_trap = TRAP_INT_OVERFLOW
                        self.last_trap_msg = "wasm i32.trunc_f32_s NaN or overflow"
                        return self.last_trap
                    stack.append(WasmVal.i32(Int32(trunc(fv))))
                elif op == 0xA9:  # i32.trunc_f32_u
                    var fv = stack.pop().as_f32()
                    if not isfinite(fv) or Float64(fv) <= -1.0 or Float64(fv) >= 4294967296.0:
                        self.last_trap = TRAP_INT_OVERFLOW
                        self.last_trap_msg = "wasm i32.trunc_f32_u NaN or overflow"
                        return self.last_trap
                    stack.append(WasmVal.i32(Int32(UInt32(trunc(fv)))))
                elif op == 0xAA:  # i32.trunc_f64_s
                    var dv = stack.pop().as_f64()
                    if not isfinite(dv) or dv <= -2147483649.0 or dv >= 2147483648.0:
                        self.last_trap = TRAP_INT_OVERFLOW
                        self.last_trap_msg = "wasm i32.trunc_f64_s NaN or overflow"
                        return self.last_trap
                    stack.append(WasmVal.i32(Int32(trunc(dv))))
                elif op == 0xAB:  # i32.trunc_f64_u
                    var dv = stack.pop().as_f64()
                    if not isfinite(dv) or dv <= -1.0 or dv >= 4294967296.0:
                        self.last_trap = TRAP_INT_OVERFLOW
                        self.last_trap_msg = "wasm i32.trunc_f64_u NaN or overflow"
                        return self.last_trap
                    stack.append(WasmVal.i32(Int32(UInt32(trunc(dv)))))
                elif op == 0xAC:  # i64.extend_i32_s
                    stack.append(WasmVal.i64(Int64(stack.pop().as_i32())))
                elif op == 0xAD:  # i64.extend_i32_u
                    stack.append(WasmVal.i64(Int64(UInt64(stack.pop().as_u32()))))
                elif op == 0xAE or op == 0xB0:  # i64.trunc_f{32,64}_s
                    var dv = Float64(stack.pop().as_f32()) if op == 0xAE else stack.pop().as_f64()
                    if not isfinite(dv) or dv < -9223372036854775808.0 or dv >= 9223372036854775808.0:
                        self.last_trap = TRAP_INT_OVERFLOW
                        self.last_trap_msg = "wasm i64.trunc_s NaN or overflow"
                        return self.last_trap
                    stack.append(WasmVal.i64(Int64(trunc(dv))))
                elif op == 0xAF or op == 0xB1:  # i64.trunc_f{32,64}_u
                    var dv = Float64(stack.pop().as_f32()) if op == 0xAF else stack.pop().as_f64()
                    if not isfinite(dv) or dv <= -1.0 or dv >= 18446744073709551616.0:
                        self.last_trap = TRAP_INT_OVERFLOW
                        self.last_trap_msg = "wasm i64.trunc_u NaN or overflow"
                        return self.last_trap
                    stack.append(WasmVal.i64(Int64(UInt64(trunc(dv)))))
                elif op == 0xB2:  # f32.convert_i32_s
                    stack.append(WasmVal.f32(Float32(stack.pop().as_i32())))
                elif op == 0xB3:  # f32.convert_i32_u
                    stack.append(WasmVal.f32(Float32(stack.pop().as_u32())))
                elif op == 0xB4:  # f32.convert_i64_s
                    stack.append(WasmVal.f32(Float32(stack.pop().as_i64())))
                elif op == 0xB5:  # f32.convert_i64_u
                    stack.append(WasmVal.f32(Float32(stack.pop().bits)))
                elif op == 0xB6:  # f32.demote_f64
                    stack.append(WasmVal.f32(Float32(stack.pop().as_f64())))
                elif op == 0xB7:  # f64.convert_i32_s
                    stack.append(WasmVal.f64(Float64(stack.pop().as_i32())))
                elif op == 0xB8:  # f64.convert_i32_u
                    stack.append(WasmVal.f64(Float64(stack.pop().as_u32())))
                elif op == 0xB9:  # f64.convert_i64_s
                    stack.append(WasmVal.f64(Float64(stack.pop().as_i64())))
                elif op == 0xBA:  # f64.convert_i64_u
                    stack.append(WasmVal.f64(Float64(stack.pop().bits)))
                elif op == 0xBB:  # f64.promote_f32
                    stack.append(WasmVal.f64(Float64(stack.pop().as_f32())))
                elif op == 0xBC:  # i32.reinterpret_f32
                    stack.append(WasmVal.i32(stack.pop().as_i32()))
                elif op == 0xBE:  # f32.reinterpret_i32
                    stack.append(WasmVal.f32(stack.pop().as_f32()))
                elif op == 0xBD:  # i64.reinterpret_f64
                    stack.append(WasmVal.i64(stack.pop().as_i64()))
                elif op == 0xBF:  # f64.reinterpret_i64
                    stack.append(WasmVal.f64(stack.pop().as_f64()))
                elif op == 0xC0:  # i32.extend8_s
                    stack.append(WasmVal.i32(Int32(Int8(UInt8(stack.pop().bits & 0xFF)))))
                elif op == 0xC1:  # i32.extend16_s
                    stack.append(WasmVal.i32(Int32(Int16(UInt16(stack.pop().bits & 0xFFFF)))))
                elif op == 0xC2:  # i64.extend8_s
                    stack.append(WasmVal.i64(Int64(Int8(UInt8(stack.pop().bits & 0xFF)))))
                elif op == 0xC3:  # i64.extend16_s
                    stack.append(WasmVal.i64(Int64(Int16(UInt16(stack.pop().bits & 0xFFFF)))))
                elif op == 0xC4:  # i64.extend32_s
                    stack.append(WasmVal.i64(Int64(Int32(UInt32(stack.pop().bits & 0xFFFFFFFF)))))
                else:
                    self.last_trap = TRAP_INVALID_OP
                    self.last_trap_msg = "unsupported wasm opcode 0x" + String(Int(op))
                    return self.last_trap
            # ---- Wasm 2.0 Reference Instructions (`0xD0..0xD2`) ----
            elif op == 0xD0:  # ref.null t
                if pc >= len(code):
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                var rt = code[pc]
                frames[top_fi].pc = pc + 1
                stack.append(WasmVal.null_ref(rt))
            elif op == 0xD1:  # ref.is_null
                if len(stack) < 1:
                    self.last_trap = TRAP_BOUNDS
                    return self.last_trap
                var rv = stack.pop()
                stack.append(WasmVal.i32(Int32(1) if rv.bits == UInt64(0xFFFFFFFFFFFFFFFF) else Int32(0)))
            elif op == 0xD2:  # ref.func x
                var fidx = Int(_read_u32_leb_code(code, pc))
                frames[top_fi].pc = pc
                stack.append(WasmVal.funcref(fidx))
            # ---- Wasm 2.0 0xFC Prefix: Saturating Trunc, Bulk Memory & Table Ops ----
            elif op == 0xFC:
                var sub = Int(_read_u32_leb_code(code, pc))
                frames[top_fi].pc = pc
                if sub >= 0 and sub <= 7:
                    if len(stack) < 1:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var dv = Float64(stack.pop().as_f32()) if ((sub & 2) == 0) else stack.pop().as_f64()
                    if sub == 0 or sub == 2:  # i32.trunc_sat_s
                        if is_nan_f64(dv):
                            stack.append(WasmVal.i32(0))
                        elif dv <= -2147483648.0:
                            stack.append(WasmVal.i32(Int32(-2147483648)))
                        elif dv >= 2147483647.0:
                            stack.append(WasmVal.i32(Int32(2147483647)))
                        else:
                            stack.append(WasmVal.i32(Int32(trunc(dv))))
                    elif sub == 1 or sub == 3:  # i32.trunc_sat_u
                        if is_nan_f64(dv) or dv <= 0.0:
                            stack.append(WasmVal.i32(0))
                        elif dv >= 4294967295.0:
                            stack.append(WasmVal.i32(Int32(UInt32(0xFFFFFFFF))))
                        else:
                            stack.append(WasmVal.i32(Int32(UInt32(trunc(dv)))))
                    elif sub == 4 or sub == 6:  # i64.trunc_sat_s
                        if is_nan_f64(dv):
                            stack.append(WasmVal.i64(0))
                        elif dv <= -9223372036854775808.0:
                            stack.append(WasmVal.i64(Int64(UInt64(0x8000000000000000))))
                        elif dv >= 9223372036854775808.0:
                            stack.append(WasmVal.i64(Int64(UInt64(0x7FFFFFFFFFFFFFFF))))
                        else:
                            stack.append(WasmVal.i64(Int64(trunc(dv))))
                    else:  # i64.trunc_sat_u (5 or 7)
                        if is_nan_f64(dv) or dv <= 0.0:
                            stack.append(WasmVal.i64(0))
                        elif dv >= 18446744073709551616.0:
                            stack.append(WasmVal.i64(Int64(UInt64(0xFFFFFFFFFFFFFFFF))))
                        else:
                            stack.append(WasmVal.i64(Int64(UInt64(trunc(dv)))))
                elif sub == 8:  # memory.init dataidx 0x00
                    var data_idx = Int(_read_u32_leb_code(code, pc))
                    frames[top_fi].pc = pc + 1  # skip mem_idx byte
                    if len(stack) < 3 or data_idx < 0 or data_idx >= len(self._data_segments):
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var cnt = UInt64(stack.pop().as_u32())
                    var src = UInt64(stack.pop().as_u32())
                    var dst = UInt64(stack.pop().as_u32())
                    var seg_len = UInt64(0) if self._data_dropped[data_idx] else UInt64(len(self._data_segments[data_idx]))
                    var mlen = UInt64(len(self.memory))
                    if dst + cnt < dst or dst + cnt > mlen or src + cnt < src or src + cnt > seg_len:
                        self.last_trap = TRAP_MEMORY_OOB
                        self.last_trap_msg = "wasm memory.init out of bounds"
                        return self.last_trap
                    var extra_fuel = Int(cnt // UInt64(64))
                    if fuel < extra_fuel:
                        self.last_fuel_used += fuel
                        self.last_trap = TRAP_OUT_OF_FUEL
                        self.last_trap_msg = "wasm memory.init out of fuel"
                        return self.last_trap
                    fuel -= extra_fuel
                    self.last_fuel_used += extra_fuel
                    var di = Int(dst)
                    var si = Int(src)
                    var ni = Int(cnt)
                    for k in range(ni):
                        self.memory[di + k] = self._data_segments[data_idx][si + k]
                elif sub == 9:  # data.drop dataidx
                    var data_idx = Int(_read_u32_leb_code(code, pc))
                    frames[top_fi].pc = pc
                    if data_idx < 0 or data_idx >= len(self._data_dropped):
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    self._data_dropped[data_idx] = True
                    self._data_segments[data_idx].clear()
                elif sub == 10:  # memory.copy
                    frames[top_fi].pc = pc + 2
                    if len(stack) < 3:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var cnt = UInt64(stack.pop().as_u32())
                    var src = UInt64(stack.pop().as_u32())
                    var dst = UInt64(stack.pop().as_u32())
                    var mlen = UInt64(len(self.memory))
                    if dst + cnt < dst or dst + cnt > mlen or src + cnt < src or src + cnt > mlen:
                        self.last_trap = TRAP_MEMORY_OOB
                        self.last_trap_msg = "wasm memory.copy out of bounds"
                        return self.last_trap
                    var extra_fuel = Int(cnt // UInt64(64))
                    if fuel < extra_fuel:
                        self.last_fuel_used += fuel
                        self.last_trap = TRAP_OUT_OF_FUEL
                        self.last_trap_msg = "wasm memory.copy out of fuel"
                        return self.last_trap
                    fuel -= extra_fuel
                    self.last_fuel_used += extra_fuel
                    var di = Int(dst)
                    var si = Int(src)
                    var ni = Int(cnt)
                    if di <= si:
                        for k in range(ni):
                            self.memory[di + k] = self.memory[si + k]
                    else:
                        for k in range(ni - 1, -1, -1):
                            self.memory[di + k] = self.memory[si + k]
                elif sub == 11:  # memory.fill
                    frames[top_fi].pc = pc + 1
                    if len(stack) < 3:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var cnt = UInt64(stack.pop().as_u32())
                    var fval = UInt8(stack.pop().as_u32() & 0xFF)
                    var dst = UInt64(stack.pop().as_u32())
                    var mlen = UInt64(len(self.memory))
                    if dst + cnt < dst or dst + cnt > mlen:
                        self.last_trap = TRAP_MEMORY_OOB
                        self.last_trap_msg = "wasm memory.fill out of bounds"
                        return self.last_trap
                    var extra_fuel = Int(cnt // UInt64(64))
                    if fuel < extra_fuel:
                        self.last_fuel_used += fuel
                        self.last_trap = TRAP_OUT_OF_FUEL
                        self.last_trap_msg = "wasm memory.fill out of fuel"
                        return self.last_trap
                    fuel -= extra_fuel
                    self.last_fuel_used += extra_fuel
                    var di = Int(dst)
                    var ni = Int(cnt)
                    for k in range(ni):
                        self.memory[di + k] = fval
                elif sub == 12:  # table.init elemidx tblidx (Wasm 2.0)
                    var elem_idx = Int(_read_u32_leb_code(code, pc))
                    var tbl_idx = Int(_read_u32_leb_code(code, pc))
                    frames[top_fi].pc = pc
                    if tbl_idx != 0 or elem_idx < 0 or elem_idx >= len(self._elem_segments) or len(stack) < 3:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var cnt = UInt64(stack.pop().as_u32())
                    var src = UInt64(stack.pop().as_u32())
                    var dst = UInt64(stack.pop().as_u32())
                    var seg_len = UInt64(0) if self._elem_dropped[elem_idx] else UInt64(len(self._elem_segments[elem_idx]))
                    var tlen = UInt64(len(self.table))
                    if dst + cnt < dst or dst + cnt > tlen or src + cnt < src or src + cnt > seg_len:
                        self.last_trap = TRAP_BOUNDS
                        self.last_trap_msg = "wasm table.init out of bounds"
                        return self.last_trap
                    var extra_fuel = Int(cnt // UInt64(64))
                    if fuel < extra_fuel:
                        self.last_fuel_used += fuel
                        self.last_trap = TRAP_OUT_OF_FUEL
                        self.last_trap_msg = "wasm table.init out of fuel"
                        return self.last_trap
                    fuel -= extra_fuel
                    self.last_fuel_used += extra_fuel
                    var di = Int(dst)
                    var si = Int(src)
                    var ni = Int(cnt)
                    for k in range(ni):
                        self.table[di + k] = self._elem_segments[elem_idx][si + k]
                elif sub == 13:  # elem.drop elemidx (Wasm 2.0)
                    var elem_idx = Int(_read_u32_leb_code(code, pc))
                    frames[top_fi].pc = pc
                    if elem_idx < 0 or elem_idx >= len(self._elem_dropped):
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    self._elem_dropped[elem_idx] = True
                    self._elem_segments[elem_idx].clear()
                elif sub == 14:  # table.copy dst_tbl src_tbl
                    var dst_t = Int(_read_u32_leb_code(code, pc))
                    var src_t = Int(_read_u32_leb_code(code, pc))
                    frames[top_fi].pc = pc
                    if dst_t != 0 or src_t != 0 or len(stack) < 3:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var cnt = UInt64(stack.pop().as_u32())
                    var src = UInt64(stack.pop().as_u32())
                    var dst = UInt64(stack.pop().as_u32())
                    var tlen = UInt64(len(self.table))
                    if dst + cnt < dst or dst + cnt > tlen or src + cnt < src or src + cnt > tlen:
                        self.last_trap = TRAP_BOUNDS
                        self.last_trap_msg = "wasm table.copy out of bounds"
                        return self.last_trap
                    var extra_fuel = Int(cnt // UInt64(64))
                    if fuel < extra_fuel:
                        self.last_fuel_used += fuel
                        self.last_trap = TRAP_OUT_OF_FUEL
                        self.last_trap_msg = "wasm table.copy out of fuel"
                        return self.last_trap
                    fuel -= extra_fuel
                    self.last_fuel_used += extra_fuel
                    var di = Int(dst)
                    var si = Int(src)
                    var ni = Int(cnt)
                    if di <= si:
                        for k in range(ni):
                            self.table[di + k] = self.table[si + k]
                    else:
                        for k in range(ni - 1, -1, -1):
                            self.table[di + k] = self.table[si + k]
                elif sub == 15:  # table.grow tbl
                    var tidx = Int(_read_u32_leb_code(code, pc))
                    frames[top_fi].pc = pc
                    if tidx != 0 or len(stack) < 2:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var delta = Int(stack.pop().as_u32())
                    var init_ref = Int(Int64(stack.pop().bits))
                    var old_sz = len(self.table)
                    var cap_sz = min(self.module.max_table_size, MOD_MAX_TABLE_ENTRIES)
                    if delta < 0 or old_sz + delta > cap_sz:
                        stack.append(WasmVal.i32(-1))
                    else:
                        self.table.resize(old_sz + delta, init_ref)
                        stack.append(WasmVal.i32(Int32(old_sz)))
                elif sub == 16:  # table.size tbl
                    var tidx = Int(_read_u32_leb_code(code, pc))
                    frames[top_fi].pc = pc
                    if tidx != 0:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    stack.append(WasmVal.i32(Int32(len(self.table))))
                elif sub == 17:  # table.fill tbl
                    var tidx = Int(_read_u32_leb_code(code, pc))
                    frames[top_fi].pc = pc
                    if tidx != 0 or len(stack) < 3:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var cnt = UInt64(stack.pop().as_u32())
                    var fill_ref = Int(Int64(stack.pop().bits))
                    var dst = UInt64(stack.pop().as_u32())
                    var tlen = UInt64(len(self.table))
                    if dst + cnt < dst or dst + cnt > tlen:
                        self.last_trap = TRAP_BOUNDS
                        self.last_trap_msg = "wasm table.fill out of bounds"
                        return self.last_trap
                    var extra_fuel = Int(cnt // UInt64(64))
                    if fuel < extra_fuel:
                        self.last_fuel_used += fuel
                        self.last_trap = TRAP_OUT_OF_FUEL
                        self.last_trap_msg = "wasm table.fill out of fuel"
                        return self.last_trap
                    fuel -= extra_fuel
                    self.last_fuel_used += extra_fuel
                    var di = Int(dst)
                    var ni = Int(cnt)
                    for k in range(ni):
                        self.table[di + k] = fill_ref
                else:
                    self.last_trap = TRAP_INVALID_OP
                    self.last_trap_msg = "unsupported wasm 0xFC sub-opcode " + String(sub)
                    return self.last_trap
            # ---- Wasm 2.0 0xFD Prefix: SIMD `v128` Core Subset ----
            elif op == 0xFD:
                var sub = Int(_read_u32_leb_code(code, pc))
                frames[top_fi].pc = pc
                if sub == 0:  # v128.load
                    _ = _read_u32_leb_code(code, pc)  # align
                    var off = _read_u32_leb_code(code, pc)
                    frames[top_fi].pc = pc
                    if len(stack) < 1:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var base = stack.pop().as_u32()
                    var bchk = self._mem_bounds_ok(base, off, 16)
                    if not bchk[0]:
                        self.last_trap = TRAP_MEMORY_OOB
                        self.last_trap_msg = "wasm v128.load out of bounds"
                        return self.last_trap
                    var addr = bchk[1]
                    var lo: UInt64 = 0
                    var hi: UInt64 = 0
                    for k in range(8):
                        lo |= UInt64(self.memory[addr + k]) << UInt64(k * 8)
                        hi |= UInt64(self.memory[addr + 8 + k]) << UInt64(k * 8)
                    stack.append(WasmVal.v128(lo, hi))
                elif sub == 11:  # v128.store
                    _ = _read_u32_leb_code(code, pc)  # align
                    var off = _read_u32_leb_code(code, pc)
                    frames[top_fi].pc = pc
                    if len(stack) < 2:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var v = stack.pop()
                    var base = stack.pop().as_u32()
                    var bchk = self._mem_bounds_ok(base, off, 16)
                    if not bchk[0]:
                        self.last_trap = TRAP_MEMORY_OOB
                        self.last_trap_msg = "wasm v128.store out of bounds"
                        return self.last_trap
                    var addr = bchk[1]
                    for k in range(8):
                        self.memory[addr + k] = UInt8((v.bits >> UInt64(k * 8)) & 0xFF)
                        self.memory[addr + 8 + k] = UInt8((v.hi_bits >> UInt64(k * 8)) & 0xFF)
                elif sub == 12:  # v128.const
                    if pc + 16 > len(code):
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var lo: UInt64 = 0
                    var hi: UInt64 = 0
                    for k in range(8):
                        lo |= UInt64(code[pc + k]) << UInt64(k * 8)
                        hi |= UInt64(code[pc + 8 + k]) << UInt64(k * 8)
                    frames[top_fi].pc = pc + 16
                    stack.append(WasmVal.v128(lo, hi))
                elif sub == 17 or sub == 19:  # i32x4.splat / f32x4.splat
                    if len(stack) < 1:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var u = stack.pop().as_u32()
                    var pair = UInt64(u) | (UInt64(u) << 32)
                    stack.append(WasmVal.v128(pair, pair))
                elif sub == 27 or sub == 31:  # i32x4.extract_lane / f32x4.extract_lane
                    if pc >= len(code) or len(stack) < 1:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var lane = Int(code[pc])
                    frames[top_fi].pc = pc + 1
                    var v = stack.pop()
                    if sub == 27:
                        stack.append(WasmVal.i32(v.lane_i32(lane)))
                    else:
                        stack.append(WasmVal.f32(v.lane_f32(lane)))
                elif sub == 28 or sub == 32:  # i32x4.replace_lane / f32x4.replace_lane
                    if pc >= len(code) or len(stack) < 2:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var lane = Int(code[pc])
                    frames[top_fi].pc = pc + 1
                    var s = stack.pop().as_u32()
                    var v = stack.pop()
                    stack.append(v.with_lane_u32(lane, s))
                elif sub == 77:  # v128.not
                    if len(stack) < 1:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var a = stack.pop()
                    stack.append(WasmVal.v128(~a.bits, ~a.hi_bits))
                elif sub == 78 or sub == 80 or sub == 81:  # v128.and / or / xor
                    if len(stack) < 2:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var b = stack.pop()
                    var a = stack.pop()
                    if sub == 78:
                        stack.append(WasmVal.v128(a.bits & b.bits, a.hi_bits & b.hi_bits))
                    elif sub == 80:
                        stack.append(WasmVal.v128(a.bits | b.bits, a.hi_bits | b.hi_bits))
                    else:
                        stack.append(WasmVal.v128(a.bits ^ b.bits, a.hi_bits ^ b.hi_bits))
                elif sub == 82:  # v128.bitselect(v1, v2, c)
                    if len(stack) < 3:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var c = stack.pop()
                    var v2 = stack.pop()
                    var v1 = stack.pop()
                    var rlo = (v1.bits & c.bits) | (v2.bits & (~c.bits))
                    var rhi = (v1.hi_bits & c.hi_bits) | (v2.hi_bits & (~c.hi_bits))
                    stack.append(WasmVal.v128(rlo, rhi))
                elif sub == 174 or sub == 177 or sub == 181:  # i32x4.add / sub / mul
                    if len(stack) < 2:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var b = stack.pop()
                    var a = stack.pop()
                    var res = WasmVal.v128(0, 0)
                    for ln in range(4):
                        var au = a.lane_u32(ln)
                        var bu = b.lane_u32(ln)
                        var ru = (au + bu) if sub == 174 else ((au - bu) if sub == 177 else (au * bu))
                        res = res.with_lane_u32(ln, ru)
                    stack.append(res)
                elif sub == 224 or sub == 225 or sub == 227:  # f32x4.abs / neg / sqrt
                    if len(stack) < 1:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var a = stack.pop()
                    var res = WasmVal.v128(0, 0)
                    for ln in range(4):
                        var af = a.lane_f32(ln)
                        var rf: Float32
                        if sub == 224:
                            rf = f32_from_bits(f32_bits(af) & UInt32(0x7FFFFFFF))
                        elif sub == 225:
                            rf = f32_from_bits(f32_bits(af) ^ UInt32(0x80000000))
                        else:
                            rf = quiet_nan() if af < Float32(0.0) else sqrt(af)
                        res = res.with_lane_u32(ln, f32_bits(rf))
                    stack.append(res)
                elif sub >= 228 and sub <= 233:  # f32x4.add / sub / mul / div / min / max
                    if len(stack) < 2:
                        self.last_trap = TRAP_BOUNDS
                        return self.last_trap
                    var b = stack.pop()
                    var a = stack.pop()
                    var res = WasmVal.v128(0, 0)
                    for ln in range(4):
                        var af = a.lane_f32(ln)
                        var bf = b.lane_f32(ln)
                        var rf: Float32
                        if sub == 228:
                            rf = af + bf
                        elif sub == 229:
                            rf = af - bf
                        elif sub == 230:
                            rf = af * bf
                        elif sub == 231:
                            rf = af / bf
                        elif sub == 232:
                            rf = _wasm_f32_min(af, bf)
                        else:
                            rf = _wasm_f32_max(af, bf)
                        res = res.with_lane_u32(ln, f32_bits(rf))
                    stack.append(res)
                else:
                    self.last_trap = TRAP_INVALID_OP
                    self.last_trap_msg = "unsupported wasm 0xFD sub-opcode " + String(sub)
                    return self.last_trap
            else:
                self.last_trap = TRAP_INVALID_OP
                self.last_trap_msg = "unsupported wasm opcode 0x" + String(Int(op))
                return self.last_trap

        for i in range(len(stack)):
            self.last_results.append(stack[i])
        return TRAP_NONE

    # ---- Legacy 10-opcode Float64 VM (preserved for backward compatibility) ----

    def _required_cap(self, host_fn: Int) -> UInt32:
        if host_fn == HOST_FN_GET_TIME:
            return MOD_CAP_READ_STATE
        if host_fn == HOST_FN_EMIT_EVENT:
            return MOD_CAP_EMIT_EVENT
        if host_fn == HOST_FN_SPAWN_PREFAB:
            return MOD_CAP_SPAWN_ENTITY
        return UInt32(0xFFFFFFFF)

    def run(mut self, prog: ModProgram) -> Int:
        """Executes legacy `ModProgram` under capability + fuel isolation; returns `TRAP_NONE` on `OP_HALT`."""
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


comptime _I32LeafFn = def(Pointer[UInt8, MutAnyOrigin], Int, Int) thin abi("C") -> UInt64


trait WasmI32Batch(Movable):
    """In-place input updates and result consumption for an exclusive scope.

    Both callbacks are synchronous and non-raising. Return False from accept
    to stop after that successful call. The span is only for this update.
    """
    def prepare[o: MutOrigin](mut self, index: Int, memory: Span[UInt8, o]): ...
    def accept(mut self, index: Int, value: Int32, fuel_used: Int) -> Bool: ...


struct WasmI32Scope(Movable):
    """Own a VM for a series of calls to a proven read-only () -> i32 export.

    Move the VM in, bind a name, use call() and value(), then release() the VM.
    The scope exposes a fixed-length view for input updates. Only the owning
    scope can change the mapping, limits or result storage. As with the VM,
    underscore-prefixed fields are implementation details.
    """
    var _vm: ModSandboxVm
    var _index: Int
    var _address: Int
    var _limit: Int
    var _budget: Int
    var _fuel: Int
    var _cap: Int
    var _paired: Bool
    var _rows: Bool
    var _ready: Bool

    def __init__(out self, var vm: ModSandboxVm):
        self._vm = vm^
        self._index = -1
        self._address = 0
        self._limit = 0
        self._budget = 0
        self._fuel = 0
        self._cap = 0
        self._paired = False
        self._rows = False
        self._ready = False

    def release(deinit self) -> ModSandboxVm:
        return self._vm^

    def bind(mut self, name: String, fuel_cap: Int = -1, memory_pages_cap: Int = -1) raises:
        """Select a fixed tier and limits without executing guest instructions.

        A failed bind leaves the scope unbound. Release it to use the ordinary
        API on a platform or function without a read-only entry.
        """
        self._index = -1
        self._address = 0
        self._rows = False
        self._ready = False
        ref vm = self._vm
        ref jit = vm.jit_module
        var i = vm._lookup_export(name)
        if (vm._in_jit_call or not vm.enable_jit or not wasm_jit_host_supported() or not vm.wasm_loaded
                or not vm.module.valid or len(vm.module.imports) or len(vm.globals)
                or len(vm.table) or not jit.is_func_compiled(i)
                or i >= len(vm.module.functions) or i >= len(jit.leaf_offsets)
                or jit.leaf_offsets[i] < 0 or i >= len(jit.pair_offsets)):
            raise Error("export has no read-only JIT entry")
        var t = vm.module.functions[i].type_idx
        if t < 0 or t >= len(vm.module.types):
            raise Error("invalid export type")
        ref sig = vm.module.types[t]
        if len(sig.params) or len(sig.results) != 1 or sig.results[0] != WASM_VAL_I32:
            raise Error("expected () -> i32")
        self._cap = min(vm.module.max_mem_pages, vm.manifest.max_memory_pages)
        if memory_pages_cap >= 0:
            self._cap = min(self._cap, memory_pages_cap)
        self._fuel = min(max(0, vm.manifest.fuel_limit), MOD_MAX_FUEL_LIMIT)
        if fuel_cap >= 0:
            self._fuel = min(self._fuel, fuel_cap)
        if vm.mem_pages > self._cap or self._fuel > 0xFFFFFF or not jit.ensure_mapped():
            raise Error("ineligible memory, budget or mapping")
        self._limit = len(vm.memory)
        self._budget = self._fuel
        self._paired = jit.pair_offsets[i] >= 0
        var offset = jit.pair_offsets[i] if self._paired else jit.leaf_offsets[i]
        for plan in jit.row_limits:
            if plan.function == i and self._paired:
                var n = plan.max_rows(len(vm.memory), self._fuel)
                if n >= 0:
                    offset = plan.offset
                    self._limit = n
                    self._budget -= plan.fixed
                    self._rows = True
                break
        if offset < 0 or (offset & 3) != 0 or offset >= min(len(jit.code_bytes), jit._exec_mapped_len):
            raise Error("invalid read-only mapping")
        if len(vm._jit_vstack) < JIT_VSTACK_SLOTS:
            vm._jit_vstack = List[UInt64](length=JIT_VSTACK_SLOTS, fill=0)
        self._address = jit._exec_addr + offset
        self._index = i
        self._ready = len(vm.last_results) == 1 and not vm.last_trap_msg.byte_length()

    def memory(mut self) -> Span[UInt8, origin_of(self._vm.memory[0])]:
        return Span(self._vm.memory)

    def uses_row_limits(self) -> Bool:
        return self._rows

    def fuel_used(self) -> Int:
        return self._vm.last_fuel_used

    def value(self) -> Int32:
        """Read the result after a successful call."""
        return self._vm.last_results[0].as_i32()

    @no_inline
    def _retry(mut self) -> Tuple[Int, Int32]:
        self._ready = False
        if self._index < 0:
            self._vm.last_results.clear()
            self._vm.last_fuel_used = 0
            self._vm.last_trap_msg = "unbound i32 scope"
            return self._vm._record_jit_trap(TRAP_INVALID_OP), Int32(0)
        # No guest effects have occurred. The original compiled entry resolves
        # the precise first fault, actual cost and any shorter successful path.
        var rc = self._vm._invoke_scalar(self._index, WASM_VAL_I32, self._fuel, self._cap)
        if rc:
            return rc, Int32(0)
        self._ready = True
        return TRAP_NONE, self.value()

    @no_inline
    def _reset_slot(mut self, result: Int32):
        self._vm.last_trap_msg = ""
        self._vm.last_results.clear()
        self._vm.last_results.append(WasmVal.i32(result))
        self._ready = True

    @always_inline
    def call(mut self) -> Int:
        return self.call_i32()[0]

    @always_inline
    def _count_successes(mut self, count: Int):
        ref vm = self._vm
        vm.jit_calls += count
        vm.jit_leaf_calls += count
        if self._paired:
            vm.jit_pair_calls += count

    @always_inline
    def _publish(mut self, word: UInt64, count: Int):
        self._count_successes(count)
        ref vm = self._vm
        vm.last_call_fuel_cap = self._fuel
        vm.last_call_memory_pages_cap = self._cap
        vm.last_fuel_used = self._fuel - Int((word >> 32) & 0xFFFFFF)
        vm.last_trap = TRAP_NONE
        if self._ready:
            vm.last_results[0] = WasmVal.i32(Int32(word))
        else:
            self._reset_slot(Int32(word))

    @always_inline
    def call_i32(mut self) -> Tuple[Int, Int32]:
        """Publish full VM state and return (trap, result). A trap has no result."""
        var addr = self._address
        if not addr:
            return self._retry()
        var entry = Pointer(to=addr).unsafe_bitcast[_I32LeafFn]()[unsafe_offset=0]
        var word = entry(self._vm.memory.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                         self._limit, self._budget)
        if word & (UInt64(1) << 62):
            return self._retry()
        self._publish(word, 1)
        return TRAP_NONE, Int32(word)

    @no_inline
    def _resume_batch[B: WasmI32Batch](
        mut self, first: Int, count: Int, mut batch: B,
    ) -> Tuple[Int, Int]:
        # The speculative entry has no effects. Do not prepare this input
        # twice. The ordinary entry overwrites all last-call fields on
        # success and on trap, so only the prior counters must survive.
        self._count_successes(first)
        var retry = self._retry()
        if retry[0]:
            return retry[0], first
        if not batch.accept(first, retry[1], self.fuel_used()):
            return TRAP_NONE, first + 1
        for i in range(first + 1, count):
            batch.prepare(i, self.memory())
            var result = self.call_i32()
            if result[0]:
                return result[0], i
            if not batch.accept(i, result[1], self.fuel_used()):
                return TRAP_NONE, i + 1
        return TRAP_NONE, count

    @always_inline
    def run_batch[B: WasmI32Batch](mut self, count: Int, mut batch: B) -> Tuple[Int, Int]:
        """Run up to count calls, returning (first trap, successful call count).

        The binding and memory extent stay fixed throughout. Each successful
        result and its own fuel use go to accept immediately. Only publication
        into the owned VM is deferred, through the next retry or batch exit.
        """
        if count <= 0:
            return TRAP_NONE, 0
        var addr = self._address
        if not addr:
            return self._retry()[0], 0
        var entry = Pointer(to=addr).unsafe_bitcast[_I32LeafFn]()[unsafe_offset=0]
        var ptr = self._vm.memory.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var limit = self._limit
        var budget = self._budget
        var fuel = self._fuel
        var last = UInt64(0)
        for i in range(count):
            batch.prepare(i, self.memory())
            var word = entry(ptr, limit, budget)
            if word & (UInt64(1) << 62):
                return self._resume_batch(i, count, batch)
            last = word
            var used = fuel - Int((word >> 32) & 0xFFFFFF)
            if not batch.accept(i, Int32(word), used):
                self._publish(word, i + 1)
                return TRAP_NONE, i + 1
        self._publish(last, count)
        return TRAP_NONE, count
