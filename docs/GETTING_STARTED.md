# Getting Started

From a fresh checkout (or Linux SDK tarball) to a running 3D sketch, a Flint Studio session, a web `<flint-stage>` bundle, and a native release package in under 60 seconds.

## 1. Requirements

- **Linux (`x86_64` or `aarch64`), macOS (`arm64` Apple Silicon), or Windows (`x86_64`).**
  `pixi.toml` pins `linux-64`, `linux-aarch64`, and `osx-arm64`; Windows supports native Mojo SDK builds
  (`Win32Window` + WASAPI + Vulkan 1.3) as well as WSL2 release bundles. Mobile targets ship via
  `flint publish` / `flint_pkg.py` (Android APK & iOS IPA), and browser `<flint-stage>` WebGL2/WebGPU/WASM
  bundles run everywhere with zero install.
- **[Pixi](https://pixi.sh)**, which installs Mojo `>=1.3,<1.4` and MAX `>=26.8,<26.9` (`max-core`, used by `flint.ml`
  for GPU kernels). A `mojo` 1.3 on `PATH`, or `MOJO=/path/to/mojo`, also works.
- **Optional:** a Wayland/X11/DRM-KMS display on Linux (or Cocoa/MoltenVK on macOS, Win32 on Windows),
  a Vulkan 1.3 driver for the GPU renderer, and PulseAudio/PipeWire/ALSA/CoreAudio/WASAPI for sound.
  Without a display or GPU, Flint runs headless and renders with the CPU `SimdCanvas` (render tier 0).
- **GPU compute (`max.gpu`):** any accelerator MAX supports: NVIDIA (driver), AMD (ROCm's HIP runtime) or Apple Silicon.
  A build holds kernels for one GPU architecture, by default the one in the machine that builds it. On another
  architecture `open_max_context` refuses the card and optional features use the CPU, so rebuild on the target
  machine or pass `--target-accelerator`. `python3 tools/accelerator_matrix.py` compiles every GPU test for cards
  you do not have. Display and hardware ray tracing go through Vulkan, not MAX.
- **Wasm 2.0 Mod JIT:** Linux (`x86_64`/`aarch64`) and macOS (`arm64`) automatically accelerate signed
  `.flmod` WebAssembly mods through Flint's Pure-Mojo W^X native JIT (`flint.wasm_jit`); see
  [MOD_AUTHORING_SDK.md](MOD_AUTHORING_SDK.md).

> Want a guided end-to-end build? Follow [FIRST_3D_GAME_15MIN.md](FIRST_3D_GAME_15MIN.md) to go from
> `flint new` to a playable, hot-reloading, packaged 3D game in 15 minutes.

## 2. Install the global `flint` CLI & check prerequisites

```bash
git clone <flint-repo> ~/flint && cd ~/flint
pixi install --locked                     # creates .pixi/envs/default with Mojo 1.3
bash tools/install.sh --from-checkout .   # installs ~/.local/bin/flint (or --from-release v5.0.0)
flint doctor --fix                        # checks Mojo 1.3, Vulkan ICD, inotify, chrpath, ACP agents + fix commands
flint play                                # build + run examples/minimal_spark (build/flint-spark)
flint shot                                # headless PNG -> build/shots/flint_spark.png
```

`flint` (`tools/flint_cli.py`) handles `new`, `pkg`, `publish`, `vsix`, `relay`, `doctor`, `sdk-root`, and `version` natively and delegates `sketch`, `studio`, `mcp`, `run`, `build`, `play`, `preview`, `package`, `pack`, `lab`, `test`, `gate`, `cycles`, and `kms` to `tools/flint.sh`.

## 2.5 Flagship 3D Vertical Slice: Cinderfall Keep (`examples/cinderfall/`)

Run the canonical pure-Mojo 3D action-adventure vertical slice uniting eroded `WorldRecipeGraph` fjord terrain, spline bridge, `WfcGrid3D` keep, SDF cliff arches, 500K road/river-excluded GPU grass, `.flook` lookdev, `GameplayPlugin` melee combat/dialogue/quests/save-slots, `ParkourSolver`, Voronoi `DestructibleComponent` wall breaches, `<2`-frame `StreamingNavTileCache` enemy assault pathfinding, tearable XPBD banners & grapple ropes, FOA/portal spatial audio, and F6 `TweakPanel`:

```bash
pixi run mojo build examples/cinderfall/main.mojo -o build/flint-cinderfall \
    -I src -I examples/cinderfall -O3 --fp-mode contract=off --Werror
FLINT_REQUIRE_GPU=1 ./build/flint-cinderfall --shots --out build/shots/cinderfall_keep.png
./build/flint-cinderfall --headless-smoke
```

## 2.6 Pure-Mojo Package Registry & Lockfile (`flint pkg`)

Install verified, zero-C-dependency pure-Mojo kits from the 6 seeded official `flint-kits`, local `path:<dir>` workspaces, or decentralized `git+https://...@tag` repositories with deterministic SHA-256 `flint-lock.toml` verification:

```bash
flint pkg search                                        # list 6 official pure-Mojo flint-kits
flint pkg add kit-stylized-shaders --project ../my-game # install + update flint-pkg.toml & flint-lock.toml
flint pkg add kit-character-locomotion --project ../my-game
flint pkg update --project ../my-game                   # refresh lockfile SHA-256 digests
flint pkg verify --project ../my-game                   # SHA-256 + zero-C-dep + mojo --Werror check
flint pkg remove kit-stylized-shaders --project ../my-game
```

Official seeded kits: `kit-stylized-shaders`, `kit-vehicle-arcade`, `kit-character-locomotion`, `kit-voxel-blocks`, `kit-cycles-packs`, and `kit-mcp-director`.

`flint.sh` finds Mojo in `.pixi/envs/default`, then `../.pixi/envs/default`, then
`~/.pixi/envs/turbomojo`, then `PATH`. Binaries go to `build/` and are rebuilt only when a `.mojo`
file under `src/` (or the program's own tree) is newer; `FLINT_FORCE_BUILD=1` forces a rebuild.

Every build uses `-O3 --fp-mode contract=off --Werror`. `FLINT_WERROR=0` and
`FLINT_DETERMINISTIC_FP=0` turn the last two off for a local experiment; the gate does not.

## 3. Create a project (`flint new --template`)

`flint new` scaffolds 6 compiling templates — every template auto-generates VS Code (`.vscode/settings.json`, `.vscode/tasks.json`), Zed (`.zed/settings.json`), TurboMojo (`.turbomojo.toml`), and AI agent MCP (`.mcp.json`) workspace configs:

```bash
flint new ../my-sketch --template sketch                 # Creative 3D Stage3D sketch + F6 tweaks
flint new ../my-web --template web-interactive           # Dual-target Vulkan + freestanding WASM32 behavior
flint new ../my-game --template studio-game              # Full EngineApp + v2 .flscn + hot-reloadable gameplay.so
flint new ../my-arena --template multiplayer-sandbox     # 2-peer GGPO RollbackSession + VirtualNetSim
flint new ../my-kit --template plugin-kit                # Reusable EnginePlugin package (flint-pkg.toml)
flint new ../my-mod --template mod-wasm                  # Sandboxed Wasm 2.0 .flmod project (WAT + Rust + flint_mod.toml)
```

For the classic standalone `tools/flint.sh new` game template:

```bash
bash ~/flint/tools/flint.sh new ../my-game
```

`cmd_new` writes this layout (the game lives outside the engine repository):

| Path | Contents |
| :--- | :--- |
| `flint.toml` | Project manifest (keys below). `[engine] flint_version` is pinned to `5.0.0+<engine commit>`. |
| `src/main.mojo` | A complete ~620-line game: reads `flint.toml`, enables the crash handler (`AppConfig(..., enable_crash_handler=True)`), mounts `.flpk` + loose `assets/`, installs the full engine plugin stack via `add_game_plugins` (`flint.app.game_runtime`) with `RENDER_TIER_2_AAA_VISBUFFER_RT` (matching Studio's Vulkan renderer, falling back to Tier 0 CPU when headless), loads `entry_scene` via `GameFlow.transition_to_scene`, loads `GameSettings`, wires `TweakPanel` (F6), and supports hot-reloading `gameplay.so` through `HotReloadHost`. |
| `src/gameplay.mojo` | Hot-reloadable C-ABI gameplay plugin template (`tools/flint.sh gameplay-so` -> `build/gameplay.so`). |
| `assets/main.flscn` | JSON scene: ground, cube, camera, point light, environment. |
| `tools/run.sh` | Standalone build-and-run script (finds Flint via `FLINT_ROOT`, `../flint` or `~/flint`). |
| `pixi.toml` | Mojo 1.3 dependency and a `play` task that runs `tools/run.sh`. |
| `README.md`, `.gitignore` | Quick-start notes; ignores `build/`, `dist/`, `.pixi/`, `*.flpk`, `*.png`. |

### `flint.toml` keys

Some keys are read by `tools/flint.sh`, others only by the generated `src/main.mojo` (which has
its own small TOML reader); the engine library itself only reads `[engine] flint_version`
(`flint.core.build_info.check_flint_version_pin`).

| Key | Read by | Meaning |
| :--- | :--- | :--- |
| `[project] name` | flint.sh, main.mojo | Binary name `build/<name>`; defaults to the directory name. |
| `[project] entry` | flint.sh | Entry source; default `src/main.mojo`. |
| `[project] entry_scene` | main.mojo | Scene loaded at start (`.flscn` JSON or `.flscnb` binary). |
| `[project] version` | `package` | Written to the bundle manifest. |
| `[project] gameplay_entry`, `gameplay_output` | `gameplay-so` | Hot-reload plugin source / output; defaults `src/gameplay.mojo`, `build/gameplay.so`. |
| `[engine] flint_version` | flint.sh, `build_info` | Engine pin, e.g. `"5.0.0+1f500fd"`, `">=5.0"`, `"^5"`. See [API_STABILITY.md](API_STABILITY.md). |
| `[engine] werror`, `deterministic_fp` | flint.sh | `false` drops `--Werror` / `--fp-mode contract=off` for this project. |
| `[window] title`, `width`, `height`, `vsync` | main.mojo | Passed to `GameSettings` and `GameRuntimeConfig` (`add_game_plugins`) / `WindowPlugin`. |
| `[physics] fixed_hz` | main.mojo | `AppConfig.fixed_hz` (the `STAGE_FIXED_UPDATE` rate). |
| `[net] tick_hz`, `max_rollback_ticks`, `mtu_bytes` | main.mojo | Parsed and printed only; the template does not add `NetPlugin`. |
| `[assets] pack_output` | flint.sh, main.mojo | `.flpk` written by `pack` and mounted at start; default `build/assets.flpk`. `[project] pak_path` / `[assets] pak_path` are legacy fallbacks. |
| `[studio] motion_entry`, `combat_entry`, `room_entry` | `studio --motion/--combat/--room` | Game-specific editor entry points (see README). |
| `[build_profiles.<name>] platform`, `optimization`, `loose_assets` | `package --profile` | `platform` is `linux` or `windows-wsl2`, `optimization` `O0`..`O3`. |

## 4. Run it

From the game directory:

```bash
bash ~/flint/tools/flint.sh run                    # build build/my-game with the engine's toolchain, then exec it
bash ~/flint/tools/flint.sh run --headless-smoke   # 4 headless frames, prints "Headless v5 frame loop OK"
bash ~/flint/tools/flint.sh run --shots --out build/shots/my-game.png
bash ~/flint/tools/flint.sh build                  # build only
bash ~/flint/tools/flint.sh preview .              # -O1 rebuild on every .mojo save, swaps the window
FLINT_ROOT=~/flint bash tools/run.sh               # the same without flint.sh (or: pixi run play)
```

The template goes headless when `FLINT_HEADLESS=1` is set, or when none of `FLINT_BACKEND`,
`WAYLAND_DISPLAY`, `DISPLAY` is set and it is not on a virtual console. A freshly scaffolded game
builds and passes `--headless-smoke` in about 15 s on a warm cache.

Next steps for the code: [ECS_GUIDE.md](ECS_GUIDE.md) (World, systems, stages) and
[GAMEPLAY_GUIDE.md](GAMEPLAY_GUIDE.md) (scenes, assets, input, plugins, hot reload).
`examples/test_harness_game/` is a fuller game that uses every plugin and a hot-reloaded
`gameplay.so`.

## 5. Flint Studio

```bash
cd ../my-game
bash ~/flint/tools/flint.sh studio                         # editor for the current project
bash ~/flint/tools/flint.sh studio --project ../my-game    # or name the project explicitly
bash ~/flint/tools/flint.sh studio --headless-smoke --out build/studio.png
bash ~/flint/tools/flint.sh mcp                            # Studio as a headless MCP v2 stdio server
```

`studio` builds `examples/studio/main.mojo` into `~/flint/build/flint-studio` and exports the
calling directory as `FLINT_STUDIO_PROJECT`. The pin in the project's `flint.toml` is checked first.
The motion, combat, room, profile-compare and TurboMojo IDE modes are documented in the README.

## 6. Hot-reloaded gameplay

Put gameplay logic in `src/gameplay.mojo` (C-ABI exports, see
[GAMEPLAY_GUIDE.md](GAMEPLAY_GUIDE.md#hot-reloading-gameplay-so)) and build it with

```bash
bash ~/flint/tools/flint.sh gameplay-so            # -O1; --fast/--debug = -O0, --release = -O3, --out PATH
```

The `.so` is written atomically to `[project] gameplay_output`; the game loads or swaps it with
`HotReloadHost.load_or_reload`.

## 7. Packaging & Multi-Target Publishing

Publish to the web (`<flint-stage>`, OpenGraph preview card, `#remix=`/`#ghost=` `.flrp` V4, optional `wasm32` AudioWorklet) or native Linux / Steam Deck / itch.io targets with `flint publish`:

```bash
flint publish web --project .                                        # hosted HTML, og-preview.png, flint-viewer.mjs, embed-snippet.html
flint publish web --project . --single-file --ghost run.flrp         # offline single-file HTML + #ghost= embed
flint publish pwa --project .                                        # offline PWA: manifest.webmanifest, sw.js, IndexedDB inventory_save bridge
flint publish steamdeck --project . --ssh deck@steamdeck.local       # Gamescope 1280x800 launcher + Steam Input VDF
flint publish appimage --project .                                   # AppDir + .desktop + AppRun
flint publish flatpak --project .                                    # org.freedesktop.Platform manifest
flint publish itch --project . --itch-user creator --itch-game demo  # dual HTML5 (PWA zip) + Linux zip + .itch.toml + butler push plan
flint vsix --out dist/flint-engine-companion-5.0.0.vsix              # zero-npm VS Code / Open VSX .vsix archive
```

For low-level native `.flpk` asset packs and release bundles:

```bash
bash ~/flint/tools/flint.sh pack            # assets/ -> [assets] pack_output (.flpk)
bash ~/flint/tools/flint.sh package         # release bundle in dist/<name>/
bash ~/flint/tools/flint.sh package --list-profiles
bash ~/flint/tools/flint.sh package --profile linux-development   # -> build/packages/<profile>/
```

`package` builds the entry, copies it to `bin/<name>`, rewrites its RUNPATH to `$ORIGIN/../lib`
(needs `chrpath` and `readelf`), copies the Mojo runtime libraries it links (`ldd`) into `lib/`,
cooks `assets/` into `assets.flpk` (or copies them with `--loose-assets`), and writes `flint.toml`,
`run.sh` and `MANIFEST.txt` (architecture, platform, optimization, binary SHA-256). A
`windows-wsl2` profile also bundles `Play-WSL.cmd`, `run-wsl.sh` and the sources for a first-run
build inside WSL. Engine examples can be bundled with `--target spark|world|studio|cycles|kms|kms3d`.

## 8. Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `Mojo 1.3 compiler not found` | Run `pixi install` in the Flint checkout, or export `MOJO=/path/to/mojo`. |
| `flint_version mismatch` / `commit mismatch` | The project pins a different engine. Update the pin or check out the pinned commit. |
| `No flint.toml found` | `run`, `gameplay-so` and project `build`/`package` must be started from the game directory. |
| Black window or CPU-only rendering | `bash tools/flint.sh doctor`; without a Vulkan ICD the renderer falls back to tier 0. |
| `Failed to initialize Crashpad` on stderr | Harmless message from the Mojo runtime. |
