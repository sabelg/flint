# Flint Engine Architecture

A map of `src/flint/` (~830k LOC of Pure Mojo 1.3 across 31 subpackages): what each package does,
its key types, and how a frame flows through `EngineApp`. Written from the code; where a module
docstring claims more than the code does, this document follows the code.

Legend: **[Linux]** works only on Linux (raw syscalls, `/dev` nodes, Linux sockets).
**[Exp]** experimental: unused by the shipping path, test-only, or with known gaps.

## 1. Design invariants

1. **Pure Mojo, no C/C++ wrapper libraries.** Windowing, audio, input, file watching and networking
   talk to the kernel (`socket`, `ioctl`, `futex`, `inotify`, `memfd_create`) and to system
   protocols (Wayland wire format, X11/XCB, DRM/KMS, PulseAudio native protocol, D-Bus for logind)
   directly. GPU work goes through the system Vulkan loader (`libvulkan.so.1`, opened with `dlopen`).
   The one non-system dependency is Modular's `max-core` package, used by `flint.ml.gpu` for GPU
   matrix products.
2. **Engine/game separation.** `src/flint/` never imports `gameplay.*` or `world.*` and contains no
   game names. `tools/sync_from_deepsong.sh --verify` checks this and runs at the start of the gate
   and of `tools/ci.sh`.
3. **Deterministic simulation.** ECS state, the parallel schedule and command playback are
   designed so 1 and N worker threads give the same `World.state_checksum()`; the ECS suites check
   this. Everything is compiled with `--fp-mode contract=off`, and `flint.core.detmath` gives
   deterministic transcendental functions.
4. **Scale down, then up.** Every render path has a CPU fallback (`SimdCanvas`, render tier 0), so
   games, Studio and tests run headless with no GPU; the Vulkan renderer is used when a device is
   available.

## 2. Package layers

```mermaid
flowchart TD
    Game["Game, Mods & Sketches (examples/*, scaffolded projects, .flmod)"]
    Studio["studio, sketch, devtools, lab"]
    App["app (EngineApp, Schedule, Resources, HotReloadHost, ModSandboxVm)"]
    Wasm["wasm, wasm_abi, wasm_jit (ARM64/x86_64 W^X Wasm 2.0 JIT)"]
    Gameplay["physics, nav, ai, anim, camera, gameplay, narrative, traversal, net, audio, ml, cycles, procedural"]
    Present["render, vfx, ui, text"]
    Data["scene, assets, input"]
    ECS["ecs (World v2)"]
    Core["core (math, jobs, serial, LZ4, detmath, profiler)"]
    Plat["platform (Linux/macOS/Windows/iOS/Android, Vulkan 1.3, audio, evdev, OS)"]

    Game --> Studio --> App
    Game --> App
    App --> Wasm --> Core
    App --> Gameplay --> Data --> ECS --> Core
    App --> Present --> Plat
    Gameplay --> Present
    Data --> Plat --> Core
```

The layering is a convention, not enforced: for example `flint.assets.server` imports the `Resource`
trait from `flint.app`, and many packages import `flint.platform.os` for file I/O.

## 3. Packages

### Foundation

| Package | Lines | What it does | Key types / functions |
| :--- | ---: | :--- | :--- |
| `core` | 18.5k | Math (`Vec3`, `Quat`, `Mat4`), deterministic trig (`detmath`), stable sort and heaps (`detsort`), the `JobPool` work-stealing job graph, `BlobWriter`/`BlobReader` binary serialization, LZ4, `PodComponentSchema`, memory accounting (`MemCharge`, `Arena`, `OffsetAllocator`), logging, crash handler, console variables, frame profiler, replays, build stamp. | `JobPool`, `run_parallel_ctx`, `BlobWriter`, `lz4_pack`, `PodComponentSchema`, `ProfileTimeline`, `DevConsole`, `check_flint_version_pin` |
| `ecs` | 5.8k | ECS v2: hybrid archetype tables (64-row, 64-byte aligned chunks) plus paged sparse sets, per-8-row change ticks, deferred per-worker command buffers with deterministic playback, double-buffered events, binary snapshot/restore and checksums. See [ECS_GUIDE.md](ECS_GUIDE.md). | `World`, `Entity`, `Component`, `ComponentBitSet`, `ParallelCommands`, `Events[T]` |
| `platform` | 46.1k | Cross-platform OS layer. Linux (Wayland xdg-shell, X11/XCB, DRM/KMS + logind, PulseAudio/PipeWire, ALSA, evdev, xkb), macOS (`CocoaWindow`, CoreAudio `MacOsAudioUnitSink`, MoltenVK surface), Windows (`Win32Window`, WASAPI/winmm, TLS, `os_mmap_file`), iOS (`IosWindow`), Android NDK/APK bootstrap, Vulkan 1.3 dynamic loader, `dlopen`, file/time/env helpers. | `WaylandWindow`, `X11Window`, `KmsWindow`, `CocoaWindow`, `Win32Window`, `IosWindow`, `VulkanGpu`, `NativeAudio`, `dl_open` |

Platform notes:

- Linux (`x86_64`/`aarch64`) and macOS (`arm64`, Apple Silicon via MoltenVK + CoreAudio) are built and live-tested in GitHub Actions CI (`ci.yml`), alongside Windows (`x86_64`) live smoke (`Win32Window` + WASAPI) and Android APK (`aapt2` + `zipalign` + `apksigner`) verification.
- `amdgpu.mojo` / `amd_isa.mojo` (direct RDNA command submission and an ISA assembler) and `render/kernel.mojo` are exercised only by tests. **[Exp]**

### Runtime & Sandboxed Scripting

| Package | Lines | What it does | Key types |
| :--- | ---: | :--- | :--- |
| `app` | 12.3k | `EngineApp` (`World`, `Resources`, 8-stage `Schedule`, `JobPool`), `AppConfig`, `EnginePlugin`, `WindowPlugin`, `add_game_plugins`, `GameSettings`, `FixedTime`, `GameFlow`, `Tween`, `SaveSlotStore`, `HotReloadHost` (`FlintPluginApiV2` C ABI), and `ModSandboxVm` (capability-gated, fuel-metered Wasm 2.0 mod runtime with Ed25519/HMAC `.flmod` verification). | `EngineApp`, `Schedule`, `Resources`, `HotReloadHost`, `ModSandboxVm`, `ModManifest`, `WasmModule` |
| `wasm` | 3.4k | Freestanding `wasm32` browser runtime (`arena_alloc`, `pcg_runtime`, `world_runtime`) compiled without libc for interactive WebGL2/WebGPU bundles. | `world_runtime`, `pcg_runtime`, `arena_alloc` |
| `wasm_abi` | 0.4k | Shared `wasm32` <-> host binary geometry & PCG storage ABI contracts (`pcg_storage`, `stream_geometry`). | `pcg_storage`, `stream_geometry` |
| `wasm_jit` | 4.4k | **Pure-Mojo Native ARM64 & x86_64 Wasm 2.0 W^X JIT Compiler** (inspired by `cleverlang/clever-wasm`, Apache-2.0 with LLVM Exceptions): strict W^X executable memory (`mmap` RW -> `mprotect` RX + I-cache flush / macOS `MAP_JIT`), 64-bit widened bounds checks, register-pinned fuel metering, and `entry_sp` trap unwind for `ModSandboxVm`. | `WasmJitCompiledModule`, `WasmJitCtx`, `jit_compile_arm64`, `jit_compile_x86_64`, `jit_compile_native` |
| `scene` | 6.8k | Transform hierarchy (`LocalTransform`, `GlobalTransform`, `Parent`/`Children`, dirty-chunk cached parallel propagation), `TransformPlugin`, `SerializableComponent` & `ComponentRegistry`, `.flscn` JSON / `.flscnb` LZ4 scenes with migrations, nested `.flprefab`, PIE snapshots. | `Scene`, `Prefab`, `ComponentRegistry`, `SceneMigrationRegistry`, `TransformPlugin` |
| `assets` | 56.7k | `AssetServer` (mounted `.flpk` v3 packs with mmap, loose dirs, generational handles, refcounts, LRU, mip streaming, async loads, hot reload), codecs (PNG, JPEG, WebP, EXR, HDR, KTX2, BC1-7, GLB 2.0, OpenUSD `.usda`/`.usdc`/`.usdz`, Draco, OGC 3D Tiles `.b3dm`, JSON), virtual meshlet DAGs (`.flvm`), asset cooker, `.flmat`, `.flrp` V4 ghosts. | `AssetServer`, `AssetRef`, `Handle[T]`, `AssetPlugin`, `write_flpk_v3`, `parse_native_glb`, `import_usdc` |
| `input` | 3.6k | `InputMap` actions and contexts (keys, mouse, pads, deadzone curves, buffering, coyote time, JSON rebinding, deterministic tick packing), evdev gamepads with rumble, `InputPlugin`. | `InputMap`, `InputContext`, `InputPlugin` |

### Simulation & Gameplay

| Package | Lines | What it does | Key types |
| :--- | ---: | :--- | :--- |
| `physics` | 47.5k | Rigid bodies (hash-grid and BVH broadphase, GJK/EPA narrowphase, TGS contact solver, XPBD constraints/cloth/ropes, Voronoi destruction, islands/sleeping, CCD), shapes (sphere, capsule, box, Quickhull, BVH8 mesh, heightfield, V-HACD-lite), joints, `CharacterController`, `VehicleChassis`, 6-DoF aero, water buoyancy, `PhysicsPlugin`. | `PhysicsWorld`, `PhysicsPlugin`, `RigidBodyComponent`, `ColliderComponent`, `DestructibleComponent` |
| `nav` | 10.3k | Tiled voxel navmesh (`StreamingNavTileCache`), dynamic obstacle carving, off-mesh links, A* with funnel smoothing, SIMD8 ORCA crowd avoidance, `NavPlugin`. | `NavMesh`, `StreamingNavTileCache`, `NavPlugin`, `NavAgentComponent` |
| `ai` | 8.1k | Flattened behavior trees with blackboards, utility scoring, dual Human/RL `AgentEnv` (`arena`/`game_verify`), `AiPlugin`. | `BehaviorTree`, `UtilityAiScorer`, `AgentEnv`, `AiPlugin` |
| `anim` | 46.7k | Skinning, poses, `.flanim` state-machine graphs and `.flrig` rigs, motion matching, SDLS/FABRIK/two-bone/mecha IK, foot planting, spring bones, correctives, ragdoll state machine, bone sockets, combat timing, SOMA retargeting, `AnimPlugin`. | `AnimPlugin`, `SkeletonInstance`, `RagdollStateMachine` |
| `camera` | 2.4k | `CameraRig`: first-person, orbit-follow (spring arm), rail-dolly, cinematic shots and free-fly modes. | `CameraRig` |
| `gameplay` | 3.5k | Reusable gameplay systems: melee/ranged combat, inventory, quests, save-slot persistence, and `GameplayPlugin`. | `GameplayPlugin` |
| `narrative` | 0.9k | Branching dialogue graphs, state flags, and localized narrative triggers. | `DialogueGraph` |
| `traversal` | 1.8k | Parkour ledge/vault/mantle solver (`ParkourSolver`) and kinematic traversal queries. | `ParkourSolver` |
| `net` | 38.0k | Dual-stack UDP (`recvmmsg`/`sendmmsg`), bit packing with smallest-three quaternions, reliable/unordered 1180-byte channels, X25519/Ed25519/ChaCha20-Poly1305 sessions, RFC 6455 WebSocket relay bridge, 4-peer GGPO `RollbackSession`, AOI `SnapshotReplicator`, lag compensation, `VirtualNetSim`, `NetPlugin`. | `UdpSocket`, `NetChannel`, `RollbackSession`, `SnapshotReplicator`, `ed25519_verify` |
| `audio` | 37.9k | `AudioServer` (lock-free command ring, real-time mixing thread, buses, Woodworth HRTF, FOA/portal spatialization, BS.1770 limiter, QOA 5:1 codec, BVH8 raycast acoustics/RT60, SIMD8 `ModalFoleyBank`, freestanding `wasm_worklet`, VOIP/synth), `AudioPlugin`. | `AudioServer`, `AudioPlugin`, `ModalFoleyBank`, `AudioEmitterComponent` |
| `procedural` | 55.5k | Parametric `shapes`, `textures`, `noise`, `sdf` (CSG + QEF Dual Contouring), `brep` (exact B-Rep solids, planar BSP CSG, STEP AP214), `dxf` (CAD parse/export/diff/extrude), `pbr_atlas` (50-material periodic atlas), `mesh_quality`, `mesh_benchmark`, `fluvial_erosion`, `forest_succession`, `biome_scatter`, `weathering`, `subd`, `arch_kit`, `crowd_rig`. | `shapes`, `sdf`, `brep`, `dxf`, `pbr_atlas`, `subd`, `arch_kit` |
| `cycles` | 6.2k | TidalCycles-style live-coding pattern language and synth (`flint cycles`, see [CYCLES.md](CYCLES.md)). | `CyclesEngine` |
| `ml` | 101.8k | Pure-Mojo ONNX loader/interpreter (mmapped weights, SIMD + `JobPool` kernels), MAX `max.gpu` kernels, Vulkan <-> MAX interop, `neural_nrc`, `diff_material`, `FlintGym`, MotionBricks, Kimodo, GEM-X, RGBMocap, Hi3D, UltraTex, TRELLIS.2, Direct3D-V3, VecShape, MIKU, BLIP-3D connector. External weights stay outside the repo (`licenses/README.md`). | `OnnxModel`, `flint.ml.motionbricks`, `flint.ml.gemx`, `flint.ml.direct3d_v3` |

### Presentation

| Package | Lines | What it does | Key types |
| :--- | ---: | :--- | :--- |
| `render` | 139.1k | `ScalableRenderer` (Tier 0 CPU `SimdCanvas` + Vulkan 1.3 `FlintAaaVulkanRenderer` VisBuffer/RT/VSM/TSR/SVGF/ReBLUR, 500K GPU foliage, virtual meshlet streaming, octahedral impostors, sky/froxel fog/water/glass, NPR cel/ink/Kuwahara/hatch), SPIR-V/WGSL/GLSL ES 3.00 transpiler, `SurfaceShader`, 32³ `.cube` LUTs, LDR/HDR-FLIP, GPU SDF UI overlay. | `ScalableRenderer`, `RenderPlugin`, `SimdCanvas`, `FlintAaaVulkanRenderer`, `SurfaceShader` |
| `vfx` | 2.9k | Executable `.flvfx` Effect Trees, semantic `asset_bank`, deterministic compiler/verifier, recombination, and ECS `VfxPlugin`. | `VfxPlugin`, `EffectTree` |
| `ui` | 16.2k | Immediate-mode `UiContext` with cached Flexbox layout, `UiDrawList` GPU SDF primitives (CPU fallback), `DockSpace`, `motion_kit` spring widgets, `liquid_glass` refracting controls, i18n/RTL, themes, HUD helpers. | `UiContext`, `UiDrawList`, `DockSpace` |
| `text` | 10.4k | TrueType/OpenType parser, SDF atlas baking, GSUB/GPOS shaping, UAX #9 bidi, line breaking, rich text, UTF-8. | `ttf`, `sdf_bake`, `shaper` |

Render tiers (`flint.render.render_world`):

| Tier | Constant | Meaning |
| :--- | :--- | :--- |
| 0 | `RENDER_TIER_0_HEADLESS_SIMD` | CPU only (`SimdCanvas`). Used automatically when Vulkan cannot start. |
| 1 | `RENDER_TIER_1_FORWARD_CLUSTERED` | The same Vulkan renderer with ray tracing, SVGF, ReBLUR, fog, DoF and motion blur switched off. |
| 2 | `RENDER_TIER_2_AAA_VISBUFFER_RT` | Everything on; ray-traced features enabled when the device supports `VK_KHR_ray_query`. |

### Authoring & Tools

| Package | Lines | What it does | Key types |
| :--- | ---: | :--- | :--- |
| `sketch` | 20.0k | Creative 3D `Stage3D` authoring API, persistent `.so` hot-reload host (`SketchHostContext` + thin guest C-ABI bridge), camera framing, scatter, strokes, mechanisms, prop physics, pure-Mojo LZW GIF89a capture, and WebGL2/WebGPU/Wasm browser capture. | `Stage3D`, `SketchHostContext` |
| `studio` | 108.3k | Flint Studio visual editor (`examples/studio/main.mojo`): viewport picking & gizmos, undo/redo, inspector & outliner, asset browser, GLB/USD/material import, Play-In-Editor, `InputMap` & NavMesh panels, command palette, timeline/motion/combat/traversal editors, render reels, exploded-view explainers, profile comparison, embedded TurboMojo IDE, AI agent panels. | `StudioApp` |
| `devtools` | 13.6k | MCP v2 server (JSON-RPC over stdio & `0700` Unix socket) with `mcp_auth` (HMAC-SHA256 + anti-replay), in-game `TweakPanel` (F6), overlays (`~` console, profiler, memory), ACP client, diff view, diagnostics parser, `O_NOFOLLOW` `safe_fs`. | `McpV2Server`, `TweakPanel`, `safe_fs` |
| `lab` | 0.5k | `EngineBenchSuite`: p50/p99 timing, dual-run determinism hashing, golden-frame FLIP checks for `labs/lab_*.mojo` (`flint lab`). | `EngineBenchSuite` |

## 4. A frame through `EngineApp`

`EngineApp.step_one_frame(dt)` (`src/flint/app/engine_app.mojo`):

```text
clamp dt to [0, max_frame_dt]; update FrameTime
STAGE_FIRST          window_poll -> input.update; net.poll                         -> flush commands
STAGE_PRE_UPDATE     physics.pre_sync, asset tick, ragdoll cleanup                  -> flush
FixedTime.advance_frame(dt) = N steps (0..max_fixed_steps_per_frame, spiral-of-death clamp)
  repeat N times:
    world.advance_tick()
    STAGE_FIXED_UPDATE physics.fixed_step, nav.crowd_step, net.fixed_step,
                       prev-transform snapshot                                      -> flush
STAGE_UPDATE         game logic, ai.behavior_tree_tick, anim.update -> foot_plant
                     -> ragdoll -> bone_sockets                                     -> flush
STAGE_POST_UPDATE    scene.propagate_transforms -> net.replicate, nav debug         -> flush
STAGE_LAST           render.extract_and_draw, audio.sync, game present             -> flush
event-swap hooks (physics, anim, headless input Events[T] buffers)
world.advance_tick()
```

`startup()` compiles the schedule, starts the worker threads and runs `STAGE_STARTUP`;
`shutdown()` runs `STAGE_SHUTDOWN` and stops the pool. Within a stage, systems are nodes in a
job graph: edges come from explicit `after_system_id` dependencies, from read/write conflicts on
`ComponentBitSet`s, and from read/write conflicts on `Resource.RESOURCE_ID` (`res_reads` and
`res_writes` in `src/flint/app/engine_app.mojo` — W/W, W/R, and R/W overlaps serialize in
registration order, and systems that declare no component or resource access default to
`exclusive=True`). A stage with no edges is dispatched in one `run_parallel_ctx` call.

## 5. Parallel lifetime safety (`run_parallel_ctx`)

Mojo 1.3 destroys a local after its last use. A job context passed to workers as a raw address
can therefore be destroyed while workers still read it. `flint.core.ecs.run_parallel_ctx` takes the
context by `mut` reference and touches it again after the barrier:

```mojo
def run_parallel_ctx[CtxType: Movable](
    mut pool: JobPool,
    job_count: Int,
    mut ctx: CtxType,
    worker_fn: JobBody,
):
    var ctx_addr = Int(Pointer(to=ctx))
    run_jobs(Int(Pointer(to=pool)), worker_fn, ctx_addr, job_count)
    var keep_alive_anchor = Int(Pointer(to=ctx))
    _ = keep_alive_anchor
```

Data reached through the context (columns, lists) must also outlive the call: `SimdColumn` and
`World` expose `keep_alive()` for this. See AGENTS.md section 2.

## 6. Platform support

| Area | Linux (`x86_64` / `aarch64`) | macOS (`arm64`) | Windows (`x86_64`) | Mobile & Web |
| :--- | :--- | :--- | :--- | :--- |
| Toolchain (`pixi.toml`) | `linux-64`, `linux-aarch64` | `osx-arm64` | Native Mojo SDK or WSL2 | `wasm32`, Android NDK, iOS SDK |
| Window | Wayland, X11, DRM/KMS (`VK_KHR_display`) | `CocoaWindow` (`CAMetalLayer`) | `Win32Window` (+ WSL2 bundle) | `IosWindow`, Android `ANativeActivity`, `<flint-stage>` |
| GPU | Vulkan 1.3 (`libvulkan.so.1`); CPU Tier 0 fallback | MoltenVK (`VK_EXT_metal_surface`); CPU Tier 0 | Vulkan 1.3 (`vulkan-1.dll`); CPU Tier 0 | WebGL 2 / WebGPU / Vulkan Mobile |
| Audio | PulseAudio/PipeWire native protocol, ALSA fallback | CoreAudio `MacOsAudioUnitSink` | WASAPI / `winmm` | Freestanding `wasm32` `AudioWorklet` |
| Wasm 2.0 Mod JIT | Native `x86_64` & `aarch64` W^X JIT (`mprotect`) | Native `aarch64` W^X JIT (`MAP_JIT`) | Interpreter fallback (W^X JIT planned) | Browser WebAssembly / Interpreter |
| Input & Hot Reload | Wayland/X11/evdev, `inotify`, `dlopen` `.so` | Cocoa events, `.dylib` | Win32 messages, `.dll` | Touch / Gamepad API |
| Networking | `recvmmsg`/`sendmmsg` dual-stack UDP | POSIX UDP | Winsock2 UDP | WebSocket relay (`flint relay --ws-bridge`) |

## 7. Upstream sync and decoupling shims

`bash tools/flint.sh sync /path/to/Deepsong` harvests game-agnostic modules from the Deepsong
game, rewrites imports to `flint.*`, skips files Flint has extended (`FLINT_ENHANCED` in
`tools/sync_from_deepsong.sh`) and runs the leak gate. Three shims stand in for game modules:

- `flint/physics/defaults.mojo`: solver constants (gravity, contact Baumgarte factor, sleep thresholds).
- `flint/physics/filter.mojo`: 32-bit `CollisionFilter` layer/mask bits.
- `flint/render/occupancy_layout.mojo`: occupancy-grid constants for the GPU ambient/GI passes.

## 8. Known documentation drift

`core/build_info.mojo` still refers to `tools/build.sh` in its header docstring; the stamp is now
written by `tools/flint.sh` (`write_build_stamp`). Prefer this document and the code.
