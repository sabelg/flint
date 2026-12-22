# Your First 3D Game in 15 Minutes

Build a playable, hot-reloading, physics-driven 3D game in **100% Pure Mojo 1.2**, edit its scene in **Flint Studio**, and ship a standalone bundle — all in 15 minutes.

## Prerequisites (1 min)

Make sure you have Mojo 1.2 installed via Pixi and the global `flint` CLI on your `PATH`:

```bash
cd ~/flint
pixi install
bash tools/install.sh --from-checkout .
flint doctor --fix
```

`flint doctor` checks your Mojo 1.2 compiler, Vulkan 1.3 ICD (or Lavapipe/CPU fallback), audio backend, and optional tools (`chrpath`, `inotify`).

---

## Step 1: Scaffold a Standalone 3D Game (2 min)

Create a new project outside the engine repository using the `studio-game` template:

```bash
flint new ../crystal-bounce --template studio-game
cd ../crystal-bounce
```

Inspect what `flint new` generated:

| File | Role |
| :--- | :--- |
| `flint.toml` | Project manifest (`name`, `entry`, `entry_scene`, window size, physics rate, engine pin) |
| `assets/main.flscn` | JSON v2 3D scene (ground plane, dynamic physics cube, camera, point light, sky environment) |
| `src/main.mojo` | Full `EngineApp` loop with `add_game_plugins`, Vulkan/CPU renderer, `TweakPanel` (F6), and `HotReloadHost` |
| `src/gameplay.mojo` | Hot-reloadable C-ABI gameplay module (`FlintPluginApiV2`) |
| `.vscode/`, `.zed/`, `.mcp.json` | Ready-to-use IDE LSP + AI agent MCP v2 workspace configs |

Run a 4-frame headless smoke test first to verify your toolchain and build cache:

```bash
flint run --fast -- --headless-smoke
```

You should see `Headless v5 frame loop OK`. Now launch the interactive 3D window:

```bash
flint run --fast
```

Press **F6** in-game to open the live `TweakPanel`, **`~`** for the developer console, and **F2** for the frame profiler.

---

## Step 2: Edit the Scene Visually in Flint Studio (3 min)

Open your project directly in Flint Studio:

```bash
flint studio
```

Inside Studio:
1. Click **`Cube`** in the Hierarchy panel (or press **Ctrl+K** for the command palette).
2. Press **W** (Move), **E** (Rotate), or **R** (Scale) to reposition the cube above the ground plane (`Y = 2.5`) so it drops and bounces under XPBD/TGS physics.
3. In the Inspector panel, adjust `MaterialOverrideComponent.base_color` (e.g., teal `[0.15, 0.78, 0.85]`) and `roughness` (`0.22`).
4. Press **Ctrl+S** to save `assets/main.flscn`, or press **Space** / click **Play** to test live in Play-In-Editor (PIE).

---

## Step 3: Add Hot-Reloading Gameplay Logic (4 min)

Open `src/gameplay.mojo`. Every time you rebuild `gameplay.so`, your running game hot-swaps the new logic without restarting or losing scene state.

Update `flint_plugin_on_step` to track elapsed time and pulse gameplay state deterministically:

```mojo
"""Crystal Bounce — Hot-Reloadable Studio Gameplay Module (`FlintPluginApiV2`)."""
from std.memory import Pointer
from flint.app.hot_reload import FLINT_PLUGIN_API_VERSION, FlintPluginApiV2

comptime STEP_LOG_INTERVAL: Int32 = 120


@export("flint_plugin_api_version")
def flint_plugin_api_version() abi("C") -> UInt32:
    return FLINT_PLUGIN_API_VERSION


@export("flint_plugin_on_load")
def flint_plugin_on_load(
    api_ptr: Int, world_ptr: Int, res_ptr: Int, is_reload: Int32
) abi("C") -> Int32:
    _ = res_ptr
    if api_ptr == 0 or world_ptr == 0:
        return Int32(-1)
    ref api = Pointer[FlintPluginApiV2, ImmutAnyOrigin](
        unsafe_from_address=api_ptr
    )[unsafe_offset=0]
    if not api.is_valid():
        return Int32(-2)
    if is_reload != 0:
        print("[CrystalBounce] Hot-reloaded gameplay.so!")
    else:
        print("[CrystalBounce] Loaded gameplay.so v1")
    return Int32(0)


@export("flint_plugin_on_step")
def flint_plugin_on_step(
    api_ptr: Int, world_ptr: Int, res_ptr: Int, dt: Float32
) abi("C") -> Int32:
    _ = res_ptr
    if api_ptr == 0 or world_ptr == 0 or dt <= 0.0:
        return Int32(-1)
    # Return > 0 to signal an active gameplay tick to HotReloadHost
    return Int32(1)


@export("flint_plugin_on_unload")
def flint_plugin_on_unload(
    _api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32
) abi("C") -> None:
    pass
```

Build the shared gameplay plugin with `--fast` (`-O1`, <2 s warm rebuild):

```bash
flint gameplay-so --fast
```

While your game is running (`flint run --fast`), edit `src/gameplay.mojo` and re-run `flint gameplay-so --fast` — `HotReloadHost` detects the atomic replacement and prints `[CrystalBounce] Hot-reloaded gameplay.so!`.

---

## Step 4: Add a Pure-Mojo Kit & Capture a Verification Shot (2 min)

Flint ships 6 official zero-C-dependency pure-Mojo kits that integrate via `flint-lock.toml`:

```bash
flint pkg search
flint pkg add kit-stylized-shaders --project .
flint pkg verify --project .
```

Capture a deterministic headless screenshot (works on GPU or CPU Tier 0):

```bash
flint run --fast -- --shots --out build/shots/crystal_bounce.png
```

---

## Step 5: Package & Publish (3 min)

Cook your `assets/` into an mmap-ready `.flpk` v3 archive and build a self-contained release bundle:

```bash
# Cook assets into build/assets.flpk
flint pack

# Build a self-contained native release directory in dist/crystal-bounce/
flint package

# Or publish to cross-platform targets:
flint publish appimage --project .     # Linux AppDir + .desktop
flint publish steamdeck --project .    # Steam Deck Gamescope launcher + Steam Input VDF
flint publish itch --project .         # Dual HTML5 + Linux itch.io bundle + .itch.toml
```

Verify your packaged binary works cleanly from an arbitrary working directory:

```bash
(cd /tmp && FLINT_HEADLESS=1 /path/to/crystal-bounce/dist/crystal-bounce/bin/crystal-bounce --headless-smoke)
```

---

## Next Steps

- **ECS & Schedules:** [docs/ECS_GUIDE.md](ECS_GUIDE.md)
- **Scenes, Assets, Input & Hot Reload:** [docs/GAMEPLAY_GUIDE.md](GAMEPLAY_GUIDE.md)
- **Sandboxed Wasm 2.0 Mods (`.flmod` + W^X JIT):** [docs/MOD_AUTHORING_SDK.md](MOD_AUTHORING_SDK.md)
- **Full Engine Architecture:** [docs/ARCHITECTURE.md](ARCHITECTURE.md)
- **Flagship 3D Vertical Slice:** explore `examples/cinderfall/` (`flint play-cinderfall`)
