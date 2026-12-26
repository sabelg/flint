# Security Policy

Flint Engine is designed as a 100% Pure-Mojo 1.2 engine with zero C/C++ wrapper
libraries, deterministic execution, capability-gated WebAssembly mod isolation,
and hardened local Studio/MCP interfaces. We take security reports seriously
and appreciate responsible disclosure.

## Supported Versions

| Version / Branch | Security Updates |
| :--- | :--- |
| `main` (v5 / v6 active line) | Supported (fixes merged and released promptly) |
| Latest tagged `v5.x` / `v6.x` release | Supported |
| Older release tags | Best-effort; upgrade to the latest release |

## Reporting a Vulnerability

**Please do not report security vulnerabilities via public GitHub issues or pull requests.**

1. Use GitHub's **Private Vulnerability Reporting** ("Security" tab -> "Report a vulnerability") on this repository.
2. Include as much detail as possible:
   - Affected subsystem or file path (e.g. `src/flint/wasm_jit/`, `src/flint/app/mod_sandbox.mojo`, `src/flint/devtools/mcp_auth.mojo`, `src/flint/net/`).
   - Minimal reproduction steps, `.wasm`/`.flmod`/binary input payload, or `flint fuzz` seed + iteration index.
   - Target OS, CPU architecture (`x86_64` / `aarch64`), and Mojo 1.2 toolchain version.
   - Potential security impact (sandbox escape, out-of-bounds memory access, denial-of-service, privilege escalation, or signature bypass).

### Response Timeline

- **Acknowledgement:** Within 48 hours of report receipt.
- **Initial triage & severity assessment:** Within 5 business days.
- **Fix & coordinated disclosure:** Target 14–30 days depending on severity and complexity; reporters are credited in release notes unless anonymity is requested.

## Security Architecture & Trust Boundaries

### 1. `.flmod` Mod Trust Policy (Ed25519 & HMAC-SHA256)

Flint's WebAssembly mod sandbox (`src/flint/app/mod_sandbox.mojo`) enforces a
**fail-closed signature policy** by default:

- **Asymmetric Ed25519 (recommended for distribution):** RFC 8032 Ed25519
  signatures (`ed25519:<128-hex>`) bind the canonical `flmod.v2` manifest
  payload (`mod_id`, `version`, `granted_caps`, `fuel_limit`, `max_events`,
  `max_spawns`, `max_memory_pages`, `len(wasm_bytes)`, and `SHA-256(wasm_bytes)`)
  to a trusted publisher's 32-byte public key.
- **Symmetric HMAC-SHA256 (local/team workflows):** FIPS 198-1 HMAC-SHA256
  signatures verified in constant time (`ct_equal_hex`).
- **Fail-closed loading:** `ModSandboxVm.load_wasm(...)` rejects unsigned
  modules and empty keys with `TRAP_SIGNATURE_INVALID` unless
  `allow_unsigned=True` is explicitly set for local development or fuzzing.
- **Capability bitmasks:** Every host import checks its required bit
  (`MOD_CAP_ECS_READ`, `MOD_CAP_ECS_WRITE`, `MOD_CAP_EVENTS`, `MOD_CAP_UI`,
  `MOD_CAP_LOG`) before dispatch, returning `TRAP_CAPABILITY_DENIED` on violation.
- **Handle-indexed ECS bridge:** Mods never receive raw pointers to engine
  memory or `World` tables; all ECS access passes through generational 1-based
  entity handles and `PodComponentSchema` byte-offset validation.
- **Hard quotas:** Per-call instruction fuel caps (`TRAP_OUT_OF_FUEL`), call
  depth caps (`MOD_MAX_CALL_DEPTH = 64`), and linear memory page caps
  (`MOD_MAX_MEMORY_PAGES = 64`, 4 MiB hard ceiling).

### 2. Pure-Mojo W^X JIT Sandboxing (`src/flint/wasm_jit/`)

Flint's native ARM64 and x86_64 Wasm 2.0 JIT compiler enforces defense-in-depth:

- **Strict W^X executable memory (`exec_mem.mojo`):**
  - On Linux: pages are allocated `PROT_READ | PROT_WRITE` via `mmap`, populated
    with emitted machine code, and transitioned strictly to `PROT_READ | PROT_EXEC`
    via `mprotect` (`__clear_cache` flushed on ARM64) before any instruction executes.
    Pages are never simultaneously writable and executable.
  - On macOS ARM64: uses `MAP_JIT` with per-thread `pthread_jit_write_protect_np(0)`
    during emission, immediately restored to `pthread_jit_write_protect_np(1)` plus
    `sys_icache_invalidate` prior to dispatch.
  - RAII `__deinit__` unmaps executable regions cleanly; copies never alias raw
    `mmap` addresses (preventing double-`munmap`).
- **64-bit widened bounds checks:** Linear memory loads/stores widen effective
  addresses to 64-bit unsigned (`ea = u64(base) + u64(offset); ea + width <= mem_size`),
  defeating 32-bit wraparound attacks (e.g., `0xFFFFFFF0 + 16`).
- **Deterministic fuel & trap unwind:** Fuel is metered in a dedicated register
  on every loop/call edge, and traps (`TRAP_OUT_OF_FUEL`, `TRAP_MEMORY_OOB`,
  `TRAP_DIV_BY_ZERO`, `TRAP_INT_OVERFLOW`, `TRAP_STACK_OVERFLOW`, `TRAP_BOUNDS`,
  `TRAP_UNREACHABLE`) unwind safely via `entry_sp`.
- **Differential & fuzz verification:** `tests/test_flint_v6_wasm_jit.mojo`
  validates 100% Interpreter vs. Native JIT trap/value parity on x86_64 Linux,
  ARM64 Linux, and Apple Silicon macOS. `tools/fuzz_tool.mojo` (`flint fuzz --target wasm`)
  continuously fuzzes `WasmModule.parse`, `ModSandboxVm.load_wasm`/`call_export`,
  and both ARM64/x86_64 JIT compilers against adversarial and mutated Wasm inputs.

### 3. Studio & MCP v2 Hardening (`src/flint/devtools/`)

- **Signed local envelopes (`mcp_auth.mojo`):** MCP v2 control envelopes use
  HMAC-SHA256 authentication with constant-time verification and a monotonic
  anti-replay sequence guard.
- **Socket & filesystem confinement (`safe_fs.mojo`):** Local Unix domain
  sockets are created with `0700` permissions; workspace file operations open
  paths with `O_NOFOLLOW` and canonical root containment checks to block path
  traversal and symlink escapes.

### 4. Cryptography & Networking Notice

`src/flint/net/` includes pure-Mojo implementations of X25519, Ed25519, and
ChaCha20-Poly1305. While tested against RFC test vectors and differential
suites, these implementations have **not** undergone an independent third-party
cryptographic audit. Evaluate your threat model before using `flint.net` for
high-assurance security applications outside game transport/mod signing.

### 5. Supply Chain & Release Verification

Official Flint SDK releases (`.github/workflows/release.yml`) ship with:

- Immutable SHA-pinned CI/CD GitHub Actions.
- Deterministic release archives (`--sort=name`, `SOURCE_DATE_EPOCH`, `gzip -n`).
- `SHA256SUMS.txt` checksums and SPDX/CycloneDX SBOM manifests.
- GitHub SLSA Build Provenance attestations (`actions/attest-build-provenance`),
  verifiable via `gh attestation verify <archive> --owner <org>`.
