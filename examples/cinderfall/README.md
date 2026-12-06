# Cinderfall Keep — Flint Engine v5 Flagship 3D Vertical Slice

**Cinderfall Keep** is the canonical open-source 3D action-adventure vertical slice written in **100% Pure Mojo 1.2** (zero C/C++ wrapper libraries), uniting every live Flint Engine v5 subsystem into one playable, headless-verifiable showcase.

## Subsystems United Live

| Subsystem | Module(s) | Live Role in Cinderfall Keep |
| :--- | :--- | :--- |
| **Procedural World DAG** | `flint.procedural.{world_recipe, terrain_graph, grammar_wfc}` | Hydraulically/thermally eroded basalt fjord, carved river + causeway spline bridge, and terrain-conforming `WfcGrid3D` keep courtyard |
| **SDF Sculpting & Weathering** | `flint.procedural.{sdf, weathering}` | Dual-Contoured basalt cliff arch with baked curvature/cavity/moss vertex weathering |
| **500K GPU Indirect Grass** | `flint.render.aaa_foliage_field` | `FoliageFieldSystem` conforming to `TerrainField` with road/river `exclusion_mask` & player `TrampleStamp`s |
| **Stylized Lookdev 2.0** | `flint.render.sketch_effects` (`FlookLookdevProfile`) | Portable `<4 KB` `.flook` Nordic Ember / Arcane Painterly / Halftone presets applied live on Vulkan |
| **Action-RPG Gameplay Kit** | `flint.gameplay.{plugin, combat, dialogue_quest, inventory_save}` | Scout `DialogueRunner` -> `"Breach Cinderfall Keep"` quest -> 2D grid `InventoryComponent` -> melee hitbox/hurtbox combat -> binary `SaveSlotManager` |
| **Parkour Traversal** | `flint.traversal.parkour` (`ParkourSolver`) | Geometry-driven parapet vault & ledge mantle probing |
| **Voronoi Destruction** | `flint.physics.destruction` (`DestructibleComponent`) | Runestone Charge shatters the keep gate wall into physical watertight Voronoi shards |
| **Dynamic Streaming NavMesh** | `flint.nav.streaming_cache` (`StreamingNavTileCache`) | Jobified `<2`-frame breach tile re-voxelization + auto-generated `ParkourSolver` `OffMeshLink`s so enemy squads assault through the player-made wall breach |
| **Tearable XPBD Cloth & Rope** | `flint.physics.xpbd_tear` (`TearableCloth`, `TearableGrappleRope`) | Strain-threshold & blade-sliced battle banners with vertex duplication (zero NaNs) + reelable grapple rope |
| **Zero-WAV Spatial Audio** | `flint.audio.{server, biome_soundscape, acoustics, foley}` | FOA coastal fjord wind/rain soundscape, gatehouse `AcousticPortal` diffraction, and modal stone/steel foley |
| **Live Tuning** | `flint.devtools.tweaks` (`TweakPanel`, F6) | Real-time wind, rain, `.flook` lookdev preset, ink strength, wall breach, and banner slice triggers |

## Build & Run

```bash
# Build strictly under --Werror (zero C/C++ wrappers)
pixi run mojo build examples/cinderfall/main.mojo -o build/flint-cinderfall \
    -I src -I examples/cinderfall -O3 --fp-mode contract=off --Werror

# Capture deterministic hardware Vulkan GPU vertical-slice PNG (--shots)
FLINT_REQUIRE_GPU=1 ./build/flint-cinderfall --shots --out build/shots/cinderfall_keep.png

# Fast deterministic headless vertical-slice verification (--headless-smoke)
./build/flint-cinderfall --headless-smoke
```
