# Flint Engine v5 — Agent & Developer Guidelines (`AGENTS.md`)

## Project language

Use English for all new engineering work, including identifiers, comments, UI, logs,
errors, documentation, tests, API and SDK text, prompts, commits and pull requests.
Preserve localized resources, multilingual fixtures and original source data.

## 1. Engine Mission & Standalone Architecture
- **100% Pure Mojo 1.3**: Zero C/C++ wrapper libraries (no SDL, GLFW, OpenGL, shaderc, miniaudio, freetype, ENet, or Box2D/Jolt). Flint talks directly to OS protocols/syscalls (`AF_INET6` `recvmmsg`/`sendmmsg`, Wayland, X11, DRM/KMS, `evdev`, `inotify`, PulseAudio/ALSA) and Vulkan drivers.
- **100% Standalone Repository & Zero-Warning Gate**:
  - `flint` compiles strictly with `-I src -I tests -O3 --fp-mode contract=off --Werror` and **zero external game repository `-I` paths**.
  - `src/flint/` must never import `gameplay.*`, `world.*`, or downstream game modules. Run `bash tools/flint.sh gate` before committing.
- **Engine Subsystems (`src/flint/`)**:
  - `core`: Deterministic math (`detmath`), stable sorting/heaps (`detsort`), generational SIMD ECS (`ecs`), scene graph & prefabs, `JobPool`, LZ4, and versioned `BlobWriter`/`BlobReader` serialization.
  - `platform` & `input`: Native Wayland, X11, DRM/KMS, Vulkan 1.3 loader, Linux `evdev` gamepads with force-feedback rumble, and declarative `InputMap`.
  - `render` & `vfx`: Scalable 2-tier Vulkan renderer (`VisBuffer` + hardware RT + SVGF/ReBLUR + TSR + VSM cascades), SPIR-V `OpSpecConstant` material graph, Pure-Mojo→WGSL + Full-Body SPIR-V 1.5 shader compiler (`render.mojo_to_wgsl`, `render.mojo_vulkan_exec`), ThreeRT flat Scene-Packet Bridge & CIE D65 CIELAB `ΔE76` Hybrid RT benchmark (`render.threert_hybrid_bridge`), LuxCore-parity spectral dispersion / Airy thin-film / Kelemen PSSMLT / BIDIRVM SDS caustics / PhotonGI KD-Tree / Woodcock heterogeneous volumes & 4-Light-Group image pipeline (`render.luxcore_transport`), Mitsuba 3-parity differentiable PRB / Projective silhouettes / LargeSteps Laplacian preconditioner / Stokes-Mueller polarized transport & Jakob-Hanika spectral upsampling (`render.mitsuba_diff`), Appleseed-parity Conty-Kulla LightTree / Kulla-Conty multiscatter GGX & Chiang Hair / Burley & RandomWalk BSSRDF / Adaptive Tile & Cryptomatte 1.2 AOV / 6-element Double-Gauss MultiLens optics (`render.appleseed_vfx`), OSPRay-parity native SIMD-8 ray packets / SciVis 3D volumes, macrocells, Viridis TF & direct isosurfaces + CSG clipping / Ureña SphericalQuad sampling & 4-rank distributed sort-last compositing (`render.ospray_scivis`), VAT crowd baking, GPU SDF UI, and `vfx` (executable `.flvfx` Effect Trees, semantic `asset_bank`, deterministic compiler/verifier, recombination & ECS `VfxPlugin`).
  - `physics` & `nav`: XPBD/TGS rigid bodies, `VehicleChassis`, `CharacterController`, Quickhull/V-HACD convex decomposition, heightfields, Recast `NavMesh`, and SIMD8 ORCA crowds.
  - `anim`, `ai` & `camera`: `.flanim` state machines, bone sockets, `RagdollStateMachine`, foot-plant IK, Neko-Animator 6-ecosystem auto-rig / analytic 2-bone IK / timeline Pinning / 8 Ninja moves / 18-pt OpenPose / binary `.glb` baker (`anim.neko_animator`), `BehaviorTree`, `UtilityAiScorer`, dual Human/RL `AgentEnv` (`arena`/`game_verify`), and spring-arm `CameraRig`.
  - `audio` & `cycles`: Pure-Mojo QOA 5:1 codec, BVH8 raycast acoustics/Sabine RT60, multithreaded `AudioServer` with Woodworth HRTF & BS.1770 LUFS limiter, and `cycles` live pattern synth.
  - `procedural`: SubD/ArchKit/SDF kits, `procedural.brep` (exact B-Rep solids, planar BSP CSG & STEP AP214 export), v6 CAD stack (`cad_v6_cli`, 48 native CLI/MCP commands), CADIO-parity co-edit CAD agent session & E1–E4 verification (`procedural.cad_agent_session`), OpenVibeModel-parity tri-state quad-mesh QA, per-island parity shell checks, rear-profile silhouette, pose rigidity & NDC `fit_view` camera lock (`procedural.vibe_model_qa`), Open3D-parity 33-D FPFH / Huber-Tukey SymmetricICP / PoseGraph line-process loop closure / 8-view weighted TSDF + Surface-Nets mesh extraction / PCA OBB / SOR / RANSAC / DBSCAN & Taubin smoothing (`procedural.open3d_geom`), Sections-parity dual-distance multi-material SDF cutaways, zero-overlap/1D/polar metrology, 2D slice map & NRRD0005 exporter (`procedural.sections_sdf`), `procedural.dxf` (ASCII DXF parse/export/diff & B-Rep extrusion), `procedural.pbr_atlas` (50-material exact-periodic PBR atlas, weathering & blending), `procedural.mesh_quality` (topology QA, 3D-print checks & auto-repair), and `procedural.mesh_benchmark` (`CD`/`F@0.01`/`F@0.05`/`NC` shape scorer).
  - `ui`: Flexbox `DockSpace`, `ui.motion_kit` (spring-animated GPU SDF widgets), and `ui.liquid_glass` (Snell/Fresnel refracting liquid-glass controls).
  - `assets`, `studio` & `devtools`: Incremental `AssetServer`, `.flpk` mmap VFS, `Flint Studio` visual editor, MCP v2 server with `devtools.mcp_auth` (HMAC-SHA256 signed local envelopes & monotonic anti-replay guard), in-game `TweakPanel` (F6: sliders/toggles/choices/buttons saved to `tweaks.cfg` with A/B compare), and Studio's Agents panel (starts an ACP agent via `FLINT_AGENT`, `[agent] command` in `flint.toml`, or `claude-agent-acp`/`gemini --experimental-acp`/`codex-acp` on `PATH`; see `flint.studio.agent_launch`).
  - `ml`: Pure-Mojo ONNX loader/interpreter (mmapped zero-copy weights, SIMD + `JobPool` CPU kernels) with MAX `max.gpu` matrix products, MotionBricks SOMA (`flint.ml.motionbricks`), GEM-X (`flint.ml.gemx`), clean-room Uspace StreamLink (`flint.ml.uspace_stream`), clean-room Depth Pro 2-parity metric video `DepthStream` (`flint.ml.depth_stream_pro`: buffered overlap `blend_ramp`, causal ring `KVCache`, median FOV lock, 16-bit raw inverse-depth & sky-clipped PLY), and commercial-safe RGBMocap (`flint.ml.rgbmocap`; models/clips stay outside the repo, see `licenses/`).
  - `net` & `lab`: Dual-stack IPv6/IPv4-mapped `UdpSocket`, `BitWriter`/`BitReader` (32-bit Smallest-Three `Quat`), `VirtualNetSim`, `NetChannel` (`1180 B` MTU), 4-peer GGPO `RollbackSession`, AOI `SnapshotReplicator`, and `EngineBenchSuite` (`flint.lab`).
- **Agent Skills (`.agents/skills/`)**:
  - `flint-3d-modeling`: 3-phase verified 3D asset workflow (blockout, `part_mating`, retopo/UV/PBR bake).
  - `flint-vibe-model`: Dual-track aesthetic & technical quad-mesh modeling workflow (`vibe_model_qa`, `flint vibe`, Studio MCP v2 `mesh.vibe_qa`).
  - `flint-figure`: characters written as cross-section tables, checked from every side after each step (`flint figure`).
  - `flint-unrender`: S0–S5 photo/video-to-code inverse-rendering workflow (`Stage3D`, `unrender_fit`, `qa_score`).
  - `flint-visualize`: 3D mechanical CAD cutaways & Braun/Rams 2D tactile explainers (`flint visualize`).
  - `flint-game-anything`: Dual Human + RL `AgentEnv` verification & AI Practice Arena (`flint game`).

## 2. Mojo 1.3 Syntax & Lifetime Rules
- Use `def` for all functions/methods (`fn` was removed); place `raises` before `->`.
- Use `comptime` (`alias` and `@parameter` were removed) and `var` (`let` was removed).
- Argument conventions: immutable borrow default, `mut`, `var`, `out self` in `__init__`, `deinit self` in `__deinit__`.
- Structs: `@fieldwise_init` with explicit `Copyable`, `Movable`; transfer non-`ImplicitlyCopyable` values with `^`. Inside generic structs `Foo[T: Trait]`, qualify `Self.T`.
- Stdlib imports use `std.` prefix (`from std.testing import assert_equal, assert_true`); UTF-8 strings use `s.byte_length()` and `s[byte=i]`.
- **ASAP Destructor & Parallel Job Safety**: Dispatch `JobPool` work via `flint.core.ecs.run_parallel_ctx`, call `.keep_alive()` on `SimdColumn`s passed by raw `base_addr()`, and prefer `hash_list(bytes)` over `block_hash(address_of(bytes), ...)` on last-use `List[UInt8]` values.

## 3. Common Commands
Install the global `flint` CLI with `bash tools/install.sh` (or run `python3 tools/flint_cli.py <cmd>` directly without installing).

```bash
# Toolchain, Core Engine & Testing
pixi install                                         # Install Mojo 1.3 toolchain on a new machine
bash tools/flint.sh doctor                           # Check Mojo 1.3, Vulkan ICD, Wayland/X11/KMS, Audio, evdev & inotify
bash tools/flint.sh lab <physics|anim|render|audio_ui|net|all> [--fast]  # Compile & run <2s subsystem labs (-O1 with --fast)
bash tools/flint.sh studio [--headless-smoke|--mcp-stdio]                # Build & launch Flint Studio visual editor / MCP v2 host
bash tools/flint.sh gate                             # Standalone zero-leak + --Werror build + unit/e2e/v5 tests + headless PNG
bash tools/flint.sh test [unit|e2e|v5|studio]        # Run standalone unit, E2E, v5 subsystem, or Studio regression suites
bash tools/flint.sh test e2e-studio --extended       # Studio e2e tiers 2-4 (the gate runs tier 1; CI e2e-studio job runs these)
bash tools/flint.sh play                             # Run interactive minimal_spark 2D+3D showcase
bash tools/flint.sh preview <spark|world|studio|dir> # Live preview: rebuild on .mojo save and hot-swap window
bash tools/flint.sh kms [--probe]                    # Bare-display DRM/KMS demo from a text console (no X11/Wayland)
bash tools/flint.sh kms3d                            # GPU 3D on the bare display (Vulkan swapchain via VK_KHR_display)
bash tools/flint.sh sync /path/to/Deepsong           # Harvest latest game-agnostic pure-Mojo libraries
bash tools/flint.sh new ../my-game                   # Scaffold a standalone game repo with flint.toml, pixi.toml & tools/run.sh

# Global `flint` CLI Subcommands (fallback: `python3 tools/flint_cli.py <cmd>`)
flint vfx <presets|export|validate|recombine|eval|bench>            # Executable `.flvfx` Effect Trees & VFX-Bench QA
flint studies <list|bake|qa|wind-check|export-glsl>                 # Microstructure PBR, SDF sculpt QA & wind Jacobian
flint visualize <presets|route|qa|export-html>                      # 3D CAD cutaways, QA gate & offline HTML5 explainers
flint cad <presets|measure|validate|boolean|export-step|v6|mcp>     # Exact B-Rep solids, 53-op v6 CAD/GPU/Anim/QA/Transport/VFX/SciVis/Depth/Open3D/Sections/Char/CV
flint cad-agent <demo|fit-test|e1-e4|tools|all>                     # CADIO-parity co-edit CAD agent, allow_paths sandbox & E1-E4 suite
flint anim <demo|presets|agent|all>                                 # Neko-Animator auto-rig, 2-bone IK, timeline pins, GLB & MCP
flint uspace <demo|streamlink|qa|all> [--dir DIR]                   # Uspace-parity StreamLink memory, causal voxel fusion & spatial QA
flint vibe <quad|rear|pose|studio|all> [--dir DIR]                  # OpenVibeModel-parity tri-state quad-mesh, rear-profile, pose & NDC camera QA
flint luxcore <spectral|bidir|volumes|pipeline|all> [--dir DIR]     # LuxCore-parity spectral dispersion, PSSMLT, BIDIRVM/PhotonGI, volumes & Light Groups
flint mitsuba <prb|projective|largesteps|polarized|spectral|all>    # Mitsuba 3-parity PRB, Projective silhouettes, LargeSteps & Mueller polarization
flint appleseed <lighttree|ggx|bssrdf|adaptive|lens|all> [--dir D]  # Appleseed-parity LightTree, Kulla-Conty GGX/Hair, BSSRDF, Cryptomatte & Lens
flint ospray <simd8|isosurface|squad|sortlast|all> [--dir DIR]      # OSPRay-parity SIMD-8 ray packets, SciVis volumes/isosurfaces, SphericalQuad & MPI
flint depthpro <fov|streaming|quant16|all> [--dir DIR]              # Depth Pro 2-parity metric depth, median FOV lock, DepthStream & 16-bit/PLY export
flint open3d <icp|posegraph|tsdf|filters|all> [--dir DIR]           # Open3D-parity FPFH/ICP, PoseGraph, TSDF mesh, PCA OBB, SOR, RANSAC, DBSCAN & Taubin
flint sections <bearing|filter|baseball|all> [--dir DIR]            # Sections-parity dual-SDF cutaways, zero-overlap/1D/polar metrology & NRRD0005 export
flint joehigan <bust|export|qa|all> [--dir DIR]                     # Pure-Mojo 7-part Joe Higan 3D bust, 84 hair blades, hoodie collar, QA & GLB/OBJ/PPM export
flint charstudio <econ|haircut|deca|hamer|wham|keemap|export|all>   # 7-pillar Character Studio (ECON, Haircut, DECA, HaMeR, WHAM, Keemap & Vesper 28-bone GLB)
flint merita <garment|motion|head|all> [--dir DIR]                  # Clean-room MeRiTA crotch/hem/arm-clearance, level-pose/unseen-legs/toe-roll & living-head GLB
flint sotai <pc|mobile|qa|all> [--dir DIR]                          # Dual-LOD (16,704 PC / 3,500 Mobile) Universal Shared Base Body + 93 sparse glTF morphs & QA
flint cvqa <checkup|repair|all> [--dir DIR]                         # Pure-Mojo OpenCV-parity 4-view CV inspector, Chamfer DT, heatmap & non-regression rollback
flint threert [scene|all] [--merged] [--verify-vulkan]              # ThreeRT Scene-Packet Bridge, CIELAB dE76 & Hybrid RT Vulkan bench
flint wgsl [preset|--opt N|--check-spirv|--verify-vulkan]           # Pure-Mojo 1.3 -> WGSL + SPIR-V 1.5 compiler & GB10 verifier
flint web <build|dev|run|new|check|deploy> <project> [options]      # Scaffold, check, JIT-run, build (WASM+WGSL+SPIR-V) & deploy Mojo web apps
flint dxf <inspect|export|diff|extrude|viewer>                      # ASCII DXF inspect/diff, B-Rep extrude & CAD HTML viewer
flint rig <spec|eval|inertia|contact-sheet>                         # Rig-Pipe DSL, SDLS/FABRIK IK, inertia & 8-frame sheet
flint figure <check|build|view|strip|faces|film> RECIPE.flfig       # Rigged characters from tables, review sheets & GLB
flint game <list|verify|arena>                                      # Dual Human/RL `AgentEnv` verifier & AI Practice Arena
flint meshqa <analyze|repair|prompts|scale|auth-test>               # Mesh QA/repair, expert 3D prompts, scale & MCP auth
flint pbr <list|search|recommend|synth|blend|verify|export-llms>    # 50-material exact-periodic PBR atlas & verifier
flint bench3d <score|cond-demo|dedup-check>                         # 3D shape benchmark (`CD`/`F@0.01`/`F@0.05`/`NC`) & dedup
flint video <presets|render>                                        # Programmatic video renderer (`.gif`/`.y4m`/`.wav`/`.svg`/`.html`)
flint clean [--all] [--dry-run]                                     # Remove `build/.flint-link-*`, stale binaries & `.opt` sidecars
```
