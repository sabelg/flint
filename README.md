# Flint Engine v5 / v6

**Flint** (`flint`) is a standalone, **zero-C-dependency**, pure **Mojo 1.3** 2D & 3D game engine, Vulkan 1.3 & WebGPU renderer, exact CAD B-Rep/STEP kernel, character animation suite, and AI-native MCP Studio (**962 Mojo modules across 34 subpackages** under `src/flint/`).

Every subsystem — from native **Linux (Wayland/X11/DRM-KMS)**, **macOS (Cocoa/CoreAudio/MoltenVK)**, **Windows (Win32/WASAPI)**, **iOS**, **Android APK**, and **Web (WebGL2/WebGPU + freestanding `wasm32`)** platform backends, `futex` work-stealing job graphs, generational hybrid archetype/sparse-set ECS (`flint.ecs`), TrueType/OpenType SDF font baking, glTF 2.0 / OpenUSD PBR & skeletal animation, XPBD/TGS physics solvers, Recast-style NavMesh & ORCA crowds, **Pure-Mojo ARM64 & x86_64 W^X WebAssembly 2.0 JIT mod sandboxing (`flint.wasm_jit`)**, and LDR/HDR-FLIP perceptual image diffing, all the way down to **Vulkan 1.3 dynamic rendering with hand-emitted SPIR-V shaders (`flint.render`)**, **pure-Mojo WGSL / GLSL ES 3.00 transpilation**, and **MAX GPU neural-graphics & physical-AI kernels (`flint.ml`)** — is written in 100% pure Mojo.

> **New here?** Follow the [15-Minute First 3D Game Tutorial](docs/FIRST_3D_GAME_15MIN.md) or the [Wasm 2.0 Mod Authoring SDK Guide](docs/MOD_AUTHORING_SDK.md).

---

## Automotive capture and reconstruction

The [migration handoff](docs/AUTOMOTIVE_HANDOFF.md) covers the native capture tools, browser integration, reproducible 3DRealCar experiments and outstanding platform checks.

## 60-Second Onboarding (`flint` Global CLI)

Install the global `flint` command from this checkout (or a GitHub Release SDK tarball) and publish your first interactive 3D experience in 3 commands:

```bash
pixi install
bash tools/install.sh --from-checkout .   # installs ~/.local/bin/flint
flint doctor --fix                        # checks Mojo 1.3, Vulkan ICD, inotify, chrpath & ACP agents

flint new ../my-demo --template sketch    # templates: sketch | web-interactive | studio-game | multiplayer-sandbox | plugin-kit | mod-wasm
cd ../my-demo
flint sketch main.mojo                    # sub-second .so hot-reload Vulkan 3D window (F6 tweaks)
flint publish web --project .             # builds hosted HTML, OG card, <flint-stage> snippet & manifest
```

---

## Highlights & v5 Superpowers

- **Pure-Mojo `flint web` Toolchain & Mojo → WGSL / Full-Body SPIR-V 1.5 Compiler (`tools/flint_web.py`, `flint.render.mojo_to_wgsl`)**:
  - One-command Pure-Mojo web apps: `flint web new|check|build|dev|run|deploy` compiles `app.mojo` → `app.wasm` (benchmarkable headlessly via Flint's ARM64/x86-64 Wasm JIT with `flint web run`) and `shaders/*.mojo` → validated WebGPU WGSL + optional full-body SPIR-V 1.5 `.spv` binaries with compile-time reserved-keyword checks and typed uniform packing.
- **v6 CAD B-Rep Kernel, Co-Edit CAD Agent, ThreeRT Hybrid RT & Character Animation (`flint cad`, `flint cad-agent`, `flint threert`, `flint anim`, `flint figure`)**:
  - Exact Shewchuk predicates, Radial-Edge B-Rep, curved NURBS/SSI booleans, G2 rolling-ball fillets, STEP AP242/IGES/3MF/DXF/PDF, **39-op native CLI & MCP server**, CADIO-parity co-edit CAD agent with `allow_paths` sandbox & E1–E4 verification, ThreeRT flat Scene-Packet Bridge & CIE D65 CIELAB `ΔE76` Hybrid RT benchmark, **Neko-Animator** 6-ecosystem auto-rig / analytic 2-bone IK / zero-slide timeline pinning / binary `.glb` baker, and **`flint figure`** cross-section rigged characters.
- **Live Zero-Dependency WebGPU Studios (`examples/`)**:
  - [Flint Uspace](https://flint-uspace.netlify.app) (`examples/flint_uspace`) · [Flint Animator](https://flint-animator.netlify.app) (`examples/flint_animator`) · [Flint PathTracer](https://flint-pathtracer.netlify.app) (`examples/flint_pathtracer`) · [Flint PBR Viewer](https://flint-pbr-viewer.netlify.app) (`examples/flint_pbr_viewer`) · [Flint Mojo→WGSL Studio](https://flint-mojo-wgsl.netlify.app) (`examples/flint_mojo_wgsl`).
- **Closed-Loop AI-Native Studio & MCP v2 (`flint.studio`, `flint.devtools`)**:
  - Visual editor (`flint studio`), in-game `TweakPanel` (`F6`), `~` `DevConsole`, `F2` profiler, `F3` memory inspector, `inotify` hot reload, `LDR-FLIP` perceptual diffing, and an `AF_UNIX`/stdio **MCP v2** JSON-RPC server (`flint mcp`) with inline base64 PNG `render.capture_multiview` + Set-of-Mark badges, `scene.inspect_semantic`, deterministic `scene.solve_layout`, `tweaks.list`/`tweaks.set`, live `flint://` resources, and 100×-realtime `pie.run_playtest`.
- **ShaderDsl v2 Multi-Target Transpiler & Stylized Lookdev (`flint.render`)**:
  - Author inline pure-Mojo `SurfaceShader` materials compiling zero-dependency to native **Vulkan SPIR-V**, **WGSL**, and **GLSL ES 3.00** (`shader_transpile.mojo`), with 16-bit bindless textures (`0..4095`), live `ShaderParamBlock` UBOs, 32³ Adobe `.cube` 3D LUTs (`aaa_post_tsr.mojo`), and expressive crease-ink, anisotropic Kuwahara, cross-hatch & halftone passes (`sketch_effects.mojo`).
- **Zero-NPM Browser Publishing, `<flint-stage>` & Unified `.flrp` V4 Ghosts (`flint.sketch`, `flint.assets.flrp_ghost`)**:
  - Cross-origin `<flint-stage>` Web Component (`tools/flint-viewer.mjs`) over `MessageChannel` RPC v2 with `IntersectionObserver` offscreen pausing, client-side `#remix=` camera/tweak links, unified `.flrp` V4 binary + JSON-envelope `#ghost=` replay racing (shared across `RollbackSession`, `FlintReplayStream`, and browser HUD), pure-Mojo LZW GIF89a turntables (`stage_capture.mojo`), and multi-target `flint publish web|steamdeck|appimage|flatpak|itch`.
- **Zero-WAV Spatial Audio, SIMD8 Modal Foley & Real `wasm32` AudioWorklet (`flint.audio`, `flint.cycles`)**:
  - Multithreaded lock-free `AudioServer` with Woodworth HRTF, QOA 5:1 codec, BVH8 raycast acoustics / slewed Sabine RT60 room probes, BS.1770 LUFS limiter, SIMD8 `ModalFoleyBank` (`foley.mojo`), reactive `Cycles` live-coding synth (`flint cycles`), and freestanding `wasm32` `AudioWorklet` synthesis (`src/flint/audio/wasm_worklet.mojo` compiled via `tools/sketch_wasm.py --mode audio-worklet`, zero COOP/COEP headers).
- **Living Worlds Procedural PCG & GPU Foliage (`flint.procedural`, `flint.render`)**:
  - SDF CSG with QEF Dual Contouring (`sdf.mojo`), slope/altitude/moisture `biome_scatter.mojo`, procedural AO/cavity/wetness `weathering.mojo`, 500K indirect GPU foliage (`aaa_foliage_field.mojo`), SubD/ArchKit/loft-bevel/rigged crowds, glTF 2.0 `.glb` reader/writer, `.flmat`, and mmap `.flpk` v3 VFS.
- **Native Mojo + MAX GPU Superpowers (`flint.ml`, `flint.anim`)**:
  - Pure-Mojo ONNX runtime + MAX `max.gpu` kernels, Vulkan ↔ MAX GPU external memory/timeline interop (`vk_interop.mojo`), Online Neural Radiance Cache (`neural_nrc.mojo`), differentiable photo-to-PBR material fitting (`diff_material.mojo`), `FlintGym` batched RL environments (`flintgym.mojo`), MotionBricks SOMA neural inbetweening (`neural_motion.mojo`), GEM-X, RGBMocap, **Hi3D** ([examples/hi3d/README.md](examples/hi3d/README.md)), and **UltraTex** ([examples/ultratex/README.md](examples/ultratex/README.md)).
- **Pure Mojo 1.3, Zero Wrapper Libraries & Standalone Gate**:
  - Zero C/C++ wrapper libraries (no GLFW, SDL, OpenGL, shaderc, miniaudio, freetype, ENet, or Box2D/Jolt), strict `-O3 --fp-mode contract=off --Werror` gate (`flint gate`), and `0` downstream game imports in `src/flint/`.

---

## Quickstart

### Prerequisites
- **Linux (`x86_64` / `aarch64`)**: Wayland, X11, or DRM/KMS console for live windows (or headless containers with Mesa Lavapipe / CPU Tier-0 fallback).
- **macOS (`arm64`, Apple Silicon)**: Native `CocoaWindow`, CoreAudio `MacOsAudioUnitSink`, MoltenVK Vulkan 1.3, and native ARM64 W^X Wasm JIT.
- **Windows (`x86_64`)**: Native `Win32Window`, WASAPI audio, Vulkan 1.3, plus WSL2 Linux bundle fallback.
- **Mobile & Web**: Android APK packaging (`aapt2` binary AXML + `zipalign` + `apksigner`), iOS IPA / Metal surface bridge, and zero-npm WebGL2 / WebGPU + `wasm32` publishing.
- **[Pixi](https://pixi.sh)** (installs Mojo `>=1.3.0,<1.4` automatically) or `mojo` 1.3 on `PATH`.

### Model a part from text

Build a mounting flange, export a GLB and render a preview on the CPU. The command prints JSON with the mesh's vertex count, triangle count and measured bounds. Omit the output flags to inspect a recipe, or use `-` as the input to read from stdin.

```bash
bash tools/flint.sh model examples/model/flange.flmodel --out build/flange.glb --preview build/flange.png
```

Start with a shape, then apply `add`, `cut` or `intersect` in line order. This three-line recipe makes a rounded plate with a raised hub and a through-hole.

```text
round_box 4 0.36 2.6 0.12
add cylinder 0.76 0.52 at 0 0.35 0
cut cylinder 0.44 2
```

| Shape | Dimensions in metres |
| --- | --- |
| `box` | Width, height, depth |
| `round_box` | Width, height, depth, corner radius |
| `sphere` | Radius |
| `cylinder` | Radius, full height along Y |
| `torus` | Major radius, tube radius, around Y |

Shapes are centered at the origin unless followed by `at X Y Z`. Use `#` for comments. Recipes support up to 63 shapes. Flint samples the result on a grid, so increase `--resolution` for small holes or thin walls. The CLI defaults to 32 cells per axis and accepts 8–96.

For a multi-part prop, define named parts, local pivots and finishes, then instantiate them with linear or radial patterns. This command exports a brass orrery, renders a four-view clay sheet and lights the reimported GLB.

```bash
bash tools/flint.sh model examples/model/orrery.flmodel --out build/orrery.glb --sheet build/orrery-sheet.png --finish build/orrery-finish.png
```

Studio agents can read a named placement, pattern, part or material, preview a typed source edit and commit it by revision. They can also inspect an assembly without scene changes, apply it as one undoable edit, and reopen its editable source in a saved scene. See the [model recipe and Studio guide](examples/model/README.md). The headless workflow was inspired by [Forma](https://github.com/wrong-nebula/forma).

Use `flint acvd` to remesh a selected GLB primitive, align scans, measure surface error, or extract editable parts from labeled voxels. The optional offline companion adds 41 ACVD reference tools. [Surface and volume workflow guide](tools/acvd/README.md)

Use `flint charpipe auto-rig` to compare character bindings and `flint picture-world` to generate and review individual props, projected textures and Gaussian captures. [Offline asset authoring guide](tools/asset_authoring/README.md)

Use `flint figure` to write a rigged character as tables of cross-sections, hair strands and joints, with review pictures from every side. [Wren, a worked example](examples/figure/README.md)

### Make a first 3D sketch

From the engine checkout, create a spinning cube and open its live window.

```bash
pixi install
bash tools/flint.sh sketch --new ../my-sketch/cube.mojo
bash tools/flint.sh sketch ../my-sketch/cube.mojo
```

Press **F6** to change the spin speed. Edit the cube’s colour or bevel in your editor and save to see the result. To capture a picture in a headless session, append `--shots --out cube.png` to the launch command.

For grouping, mouse picking and a palette in a separate module, run `bash tools/flint.sh sketch examples/sketches/learn/miniature_car.mojo` and click the body. [Miniature car source](examples/sketches/learn/miniature_car.mojo) · [Creative 3D cookbook](docs/FLINT_ART_RECIPES.md)

For a complete animated artwork, run `bash tools/flint.sh sketch examples/sketches/pelagic_lantern/main.mojo`. The two medusae use painted glass, tapered strokes and a live pulse control. The example includes a four-second film and its frame capture command. [Pelagic Lantern](examples/sketches/pelagic_lantern/README.md)

To share an orbitable artwork as a single HTML file, bake Orrery of Tides and open the result in a WebGL 2 browser.

```bash
bash tools/flint.sh sketch examples/sketches/orrery_of_tides.mojo --web-preview --frames 96 --fps 24 --out build/web/orrery-of-tides.html
```

For an artwork that responds to input offline, export Tidal Loom. Its Mojo callback runs as WebAssembly inside the HTML. Press **B** to change the tide, or hold the pointer over the sculpture to fold the enamel vanes. [Tidal Loom](examples/sketches/tidal_loom/README.md)

```bash
bash tools/flint.sh sketch examples/sketches/tidal_loom/main.mojo --web-runtime examples/sketches/tidal_loom/behavior.mojo --out build/web/tidal-loom.html --release
```

For live terrain builds, streamed building picks, WebGPU culling and sample-timed Cycles edits, see the [Mojo WebAssembly browser guide](docs/WASM_BROWSER.md).

Ember Bloom animates 33 enamel petals in the browser. Hold the pointer to open the flower. Shift-drag to paint gold onto a petal and watch the mark follow its folds and shadow. [Ember Bloom source and export command](examples/sketches/ember_bloom/README.md) · [Browser art recipes](docs/FLINT_ART_RECIPES.md#paint-where-the-pointer-hits)

To paint directly on a native Vulkan sketch from your browser, run the command below and open the local URL it prints. Drag across the pot to paint. Edits to the Mojo source hot-reload into the same session.

```bash
bash tools/flint.sh sketch examples/sketches/painted_vessel.mojo --web-live
```

Build the [Flint Art Gallery](examples/art_gallery) with `bash examples/art_gallery/build.sh` and open `build/art-gallery/index.html`. The [Hilux workshop](examples/sketches/hilux_2005) includes part inspection, a rolling road and diagnostic cases. The [farm terrain example](examples/sketches/farm_terrain) includes a downloadable field simulator and its height and land-use data. The [Sunset Farm walkthrough](examples/sketches/sunset_farm) recreates a documented Amherst market farm with measured terrain, mapped buildings and individually editable beds and trees.

### Run the engine and its verification suite

```bash
# Run the full verification gate (Zero-Leak check + build + 5 subsystem test suites + headless PNG)
bash tools/flint.sh gate

# Launch the interactive 2D + 3D + 2,048-SIMD-Spark showcase
bash tools/flint.sh play

# Scaffold a brand-new standalone game powered by Flint
bash tools/flint.sh new ../my-flint-game
```

---

## Edit a scene in Flint Studio

Open **Assets → Creative Studio** to generate images, meshes, materials and audio, edit shots and review saved project runs. [Creative Studio guide](docs/CREATIVE_STUDIO.md)

Run `bash tools/flint.sh studio` to open the editor. Use the workspace tabs across the top, or click the current workspace name in a narrow window. **Ctrl+K** opens the command palette.

- Search the hierarchy by name, including objects inside collapsed branches. Use the arrow keys to navigate and **Home** or **End** to reach either end of the visible tree.
- Select an object to edit its transform, surface and collision properties in the Inspector. **Frame** brings the selection into view. **Q** switches to selection, and **W**, **E** and **R** switch to move, rotate and scale.
- In **Assets**, choose **Import** to copy a file into the project. Filter the resulting list by name. **Create** exposes scene objects when the drawer is compact.

## Open source in TurboMojo

To open the project in its own graphical IDE window, run `bash ~/flint/tools/flint.sh studio --ide-gui` from the game directory. You can append a file or `FILE:LINE:COLUMN`. Build the desktop frontend with `pixi run build-gui` in the TurboMojo checkout. Flint looks for `tmide-gui` on PATH or in `~/IDE/build`. Set `FLINT_TURBOMOJO_GUI` to select another build.

Click **TurboMojo [F8]** in the Studio toolbar or press **F8**. TurboMojo opens inside the Studio window. Press **F2** to save, or **Ctrl+F8** to return to the scene. Press **F8** from the scene to resume the same buffer, including unsaved edits. Inside TurboMojo, **F8** runs the current configuration. From a game directory, it opens the `[project] entry` in `flint.toml`. The motion, combat, and room rehearsal editors open their own Mojo entry points.

```bash
bash ~/flint/tools/flint.sh studio --ide
bash ~/flint/tools/flint.sh studio --ide src/main.mojo:40:5
```

The command runs in the current interactive terminal. Later requests for the same project reuse its Studio IDE session. Flint finds `tmide` on PATH or in `~/IDE/build/tmide`. Set `FLINT_TURBOMOJO` to another executable path if needed. The standalone launcher uses GNOME Terminal or `x-terminal-emulator` when invoked without an interactive terminal.

Flint supplies its Mojo toolchain and links `build/flint-ide/engine-src` to the engine source for games with a `flint.toml`. To enable compiler and language-server imports, add `include_paths = ["src", "build/flint-ide/engine-src"]` under `[tools]` in the game's `.turbomojo.toml`. [TurboMojo on GitHub](https://github.com/sabelg/turbomojo)

Launch Studio from a Flint game directory and choose **Tools → Move Library**, or run `bash ~/flint/tools/flint.sh studio --moves` directly. The scene menu bar groups file operations, edits, transforms, playback, and project tools. Press **F10** to open it, use the arrows and **Enter** to choose a command, or **Esc** to dismiss it. Select a project move, open its motion or combat editor, or launch a room that uses the preset.

## Choreograph a move in Studio

From a game directory, run `bash ~/flint/tools/flint.sh studio --motion path/to/move.motion.json`. The editor loads a skinned GLB, blends two named clips and draws the hands, feet and ledge at any point on the timeline. Drag the playhead or step at 30 Hz with Left and Right. Use Space for playback, M for the skeleton, G for the gameplay camera, and S to save. Move or rotate the ledge with Up, Down and R. Keys 1 and 2 select clips, minus and equals change the overlap, and T sets the audible cue. Tab selects the opening or closing camera key. A/D orbit that key and W/X change its height.

A preset uses the following JSON fields. Model and WAV paths resolve from the preset directory. Replace the clip and joint names with names from the model. An empty contact name allows gestures to play in place. The optional support joint uses its two parent joints for IK along the ledge.

```json
{
  "version": 1, "model": "../assets/actor.glb",
  "first": "kick", "second": "hang", "overlap": 0.5,
  "contact": "LeftHand", "support": "RightHand",
  "markers": ["LeftHand", "RightHand", "LeftFoot", "RightFoot"],
  "start": [-0.5, -1.4, -0.4], "scale": 1,
  "ledge": [0, 1.7, 0], "yaw": 0,
  "cameraStart": [2, 0.5, -3], "cameraEnd": [1, 0.3, -3],
  "cameraAim": [0, -0.5, 0], "cue": 0.55, "sound": ""
}
```

The overlap is a fraction of the shorter clip. The cue uses normalized sequence time and plays the selected WAV, or a timing click when empty. Camera keys, aim and starting position are relative to the ledge. Yaw is in degrees. Use `--check` after the preset path to validate a translated and rotated instance, entry direction, reach, seeking and cue crossing. Use `--shot frame.png 0.8` or `--game-shot frame.png 0.8` for a headless frame.

In gameplay, load a `MotionSequence` and bind one `MotionPlayer` per actor to its loaded model. Test `can_catch` with the airborne hand, velocity and reach. Pass each wall's `Placement`, elapsed seconds and the actor's position at takeoff to `sample`. Render `player.bones` at the returned placement. A game can supply its camera by setting `[studio] motion_entry` in `flint.toml` to a Mojo entry point that calls `run_motion_editor[YourCamera]()`. Implement `MotionCamera.view` to return the gameplay camera for the sampled actor. The default view is a third-person follow camera.

## Rehearse a combat encounter

From a game with a `[studio] combat_entry` in its `flint.toml`, run `bash ~/flint/tools/flint.sh studio --combat path/to/move.combat.json`. The entry point supplies the game simulation, camera, rendering and reset.

`flint.anim.combat_timing.CombatTiming` loads and saves version 1 presets with integer `fps`, `impact`, `close`, `chain` and `end` fields and a positive `reach` in world units. Damage opens at `impact` and ends just before `close`. Follow-ups open at `chain` and end just before `end`. Pass the elapsed animation frame to `active` and `can_chain` on each simulation step. The game applies damage once per target. `flint.studio.combat_editor.CombatTimeline` handles frame scrubbing, dragging and keyboard nudges against the same preset.

## Place a traversal room

A game can register a Mojo `room_entry` under `[studio]` and launch it with `studio --room path/to/gallery.room.json`. `flint.studio.traversal_room.TraversalRoom` stores a lip transform and local landing, takeoff and defender markers alongside references to motion and combat presets. The landing is relative to the lip in all three axes. Takeoff and defender use the lip's horizontal position and yaw and store height from the ground. A project's room editor uses these placements to draw a platform, play either exit, review recorded simulation ticks and save alternate layouts with the same animations.

## Compare performance captures

From a game directory, use `bash ~/flint/tools/flint.sh studio --compare before.json after.json` to open two completed Flint Trace Event files. Click the graph to inspect the same frame index in both runs. A and B jump to each run's slowest frame. Up and Down select CPU scopes or GPU passes. Use `--text` for per-zone means, 95th percentiles, deltas in milliseconds and sample counts, or `--shot comparison.png` for a saved view.

For a listening development game, run `studio --capture path/to/live.trace.json` from the same filesystem, or `studio --capture --ssh user@device /absolute/device/live.trace.json local.trace.json` over an existing SSH connection. The game writes the trace on its own clock. Studio retrieves it after completion.

A frame includes its pacing wait. “Frame less pace” subtracts the explicit wait and includes render submission and synchronization. Repeated scopes in a frame are summed. Statistics use frames that contain the scope. A missing GPU timestamp is excluded. A scene scope can contain skinning work and overlap the GPU, so these rows should be read individually. Use the same rehearsal, machine, resolution and settings when comparing builds.

## Build profiles

Add named sections such as the following to a game's `flint.toml`.

```toml
[build_profiles.linux-development]
platform = "linux"
optimization = "O1"
loose_assets = true

[build_profiles.windows-wsl2]
platform = "windows-wsl2"
optimization = "O3"
loose_assets = true
```

`studio --build-profiles` opens the native picker. Enter builds the selected profile and Escape closes it. The same profiles are available through `package --list-profiles` and `package --profile NAME`. By default each profile has its own binary cache and output under `build/packages/NAME`. The bundle manifest records the architecture, platform, optimization and profile.

For private Linux crash symbols, build with `bash tools/flint.sh package --out dist/game --symbols ../game-symbols`. Keep the private directory and the matching bundle for each release. The package records the installed executable and gameplay library SHA-256 digests in `MANIFEST.txt`. The private archive indexes separate line tables by those digests. To resolve a saved stack, run `python3 tools/symbolize_release.py crash.txt dist/game/bin/GAME ../game-symbols`. For a gameplay frame, supply `dist/game/lib/gameplay.so` and `--mapped-path PATH` using the staged gameplay path printed under `maps` in the report. The build ID identifies the staged generation after the player exits.

The Windows WSL2 bundle includes `Play-WSL.cmd`. Run it on a Windows machine with a configured WSL2 Linux distribution, GUI support and a working Vulkan driver inside that distribution for 3D games. A matching Linux CPU architecture uses the bundled player. On other architectures the launcher uses Pixi in WSL to compile the bundled sources and caches the executable. Use `FLINT_WSL_REBUILD=1 bash run-wsl.sh --headless-smoke` inside Linux to exercise the source-build path.

## Repository Layout

`src/flint/` contains **31** pure-Mojo subpackages (~830k LOC; see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete map):

| Path | Purpose |
| :--- | :--- |
| `src/flint/core/` | Math, `detmath`/`detsort`, `JobPool`, `MemCharge`/`Arena`, `OffsetAllocator`, `BlobWriter`, `LZ4`, `DevConsole`, `Profiler`, crash handler, replays |
| `src/flint/ecs/` | Hybrid archetype + paged sparse-set `World`, deferred `ParallelCommands`, double-buffered `Events[T]`, binary snapshots |
| `src/flint/app/` | `EngineApp`, 8-stage `Schedule` (component + resource conflict tracking), `Resources`, `GameFlow`, `HotReloadHost`, `FlintPluginApiV2`, `ModSandboxVm` (`.flmod`) |
| `src/flint/platform/` | Native Linux (Wayland, X11, DRM/KMS, PipeWire/PulseAudio, ALSA, `evdev`), macOS (Cocoa, CoreAudio, MoltenVK), Windows (Win32, WASAPI), iOS, Android, and Vulkan 1.3 loader |
| `src/flint/scene/` | Transform hierarchy, `ComponentRegistry` codecs, `.flscn`/`.flscnb` scenes with migrations, nested `.flprefab` |
| `src/flint/assets/` | `AssetServer`, `.flpk` v3 mmap VFS, JSON/PNG/JPEG/WebP/EXR/HDR/KTX2/BCn/glTF 2.0/OpenUSD/Draco/3D Tiles codecs, virtual meshlet DAGs (`.flvm`), `.flmat`, `.flrp` V4 replay/ghost codec |
| `src/flint/render/`, `vfx/` | `ScalableRenderer` (`SimdCanvas` Tier 0 + `FlintAaaVulkanRenderer` Vulkan 1.3 VisBuffer/RT/VSM/TSR/SVGF), SPIR-V/WGSL/GLSL ES 3.00 transpiler, `SurfaceShader`, 32³ `.cube` LUTs, stylized passes, 500K GPU foliage, executable `.flvfx` Effect Trees, `LDR/HDR-FLIP` |
| `src/flint/wasm/`, `wasm_abi/`, `wasm_jit/` | Freestanding `wasm32` browser runtime & ABI plus **Pure-Mojo native ARM64 & x86_64 W^X WebAssembly 2.0 JIT compiler** (`flint.wasm_jit`) for sandboxed `.flmod` mods |
| `src/flint/sketch/` | Creative 3D `Stage3D`, `SketchHostContext`, `.so` hot-reload guest bridge, pure-Mojo LZW GIF89a turntable & A/B split capture (`stage_capture`), WebGL 2 / WebGPU / Wasm export helpers |
| [`flint.camera.tour_path`](examples/prisma/README.md#guided-camera-tours) | Reusable guided cameras for native and WebAssembly scenes with named stops, holds, timeline scrubbing and reduced motion. |
| [`src/flint/prisma/`](examples/prisma/README.md) | Parametric Studio scenes, editable GLB, CPU and MAX path tracing, offline WebGPU galleries and touch controls in Mojo WebAssembly. |
| `src/flint/procedural/` | Parametric `shapes`, `textures`, `noise`, `sdf` (CSG + QEF Dual Contouring), `brep` (STEP AP214), `dxf`, `pbr_atlas`, `fluvial_erosion`, `forest_succession`, `biome_scatter`, `weathering`, `subd`, `arch_kit`, `crowd_rig` |
| `src/flint/physics/`, `nav/`, `ai/`, `anim/`, `camera/`, `gameplay/`, `narrative/`, `traversal/` | XPBD/TGS rigid bodies, convex/heightfield colliders, Recast-style `NavMesh` & ORCA crowds, `BehaviorTree`, `.flanim`/IK/ragdoll/`neural_motion`, `CameraRig`, combat/quests/dialogue/saves, parkour & traversal |
| `src/flint/audio/`, `cycles/`, `net/`, `ml/` | Spatial `AudioServer` (HRTF, QOA, RT60), SIMD8 `foley`, `wasm_worklet`, `CyclesEngine`, dual-stack UDP/GGPO `RollbackSession` + X25519/Ed25519/ChaCha20-Poly1305, ONNX/MAX GPU `vk_interop`/`neural_nrc`/`diff_material`/`flintgym`/MotionBricks/GEM-X/RGBMocap/Hi3D/UltraTex/Direct3D-V3/VecShape/MIKU |
| `src/flint/ui/`, `text/`, `input/` | Flexbox `UiContext` & `DockSpace`, `motion_kit`, `liquid_glass`, TrueType/OpenType SDF text shaping, `InputMap` actions & contexts |
| `src/flint/studio/`, `devtools/`, `lab/` | Flint Studio visual editor, `TweakPanel` (F6), closed-loop MCP v2 server (`flint.devtools.mcp_v2`, `mcp_auth`), `EngineBenchSuite` |
| `examples/minimal_spark/` | Flagship ~718-line 3D crystal + 2,048 parallel SIMD depth-sprite + audio + DevTools showcase |
| [Character course](examples/character_course/README.md) | Play or capture full-body locomotion, moving-deck foot placement and ragdoll recovery with `flint character-course` |
| `tests/` | Unit, E2E, v5/v6/v11g subsystem, Wasm W^X JIT differential, Studio, and Creative 3D verification suites (`flint test` / `tools/ci.sh`) |
| `tools/` | `flint_cli.py` global CLI (`new`, `mod`, `pkg`, `publish`, `fuzz`, `ci-plan`, `doctor`), `install.sh`, `flint.sh`, `fuzz_tool.mojo` (10-target fuzzer incl. `wasm`), WebGL2/WebGPU/Wasm packagers |

---

## Security, Attribution & License

Flint Engine is licensed under the **Apache License 2.0 with LLVM Exception**. See [LICENSE](LICENSE) for full terms, [NOTICE](NOTICE) and [licenses/README.md](licenses/README.md) for third-party attributions (including `cleverlang/clever-wasm` under Apache-2.0 with LLVM Exceptions), and [SECURITY.md](SECURITY.md) for vulnerability reporting, `.flmod` trust policy, and W^X JIT sandboxing.
