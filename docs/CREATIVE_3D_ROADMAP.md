# Flint Creative 3D Pipeline Roadmap (`Phases 1–5`)

> [!IMPORTANT]
> **Scope:** Complete 5-phase Creative 3D production stack inside `/home/user/flint` (`100%` Pure Mojo 1.2) — enabling humans and Studio AI copilots to compose lit, textured, atmospheric 3D scenes with custom inline SPIR-V shaders, live hot-reload, and deterministic PNG capture in ~40–100 lines of Mojo or 1–3 Studio MCP calls.

```mermaid
flowchart LR
    P1["Phase 1\nflint.sketch (Stage3D)\n& 6 Mood Presets"] --> P2["Phase 2\nflint.procedural.shapes\n& GPU stage.scatter"]
    P2 --> P3["Phase 3\nTexCanvas, bake_pbr_maps\n& 8 mat_* Constructors"]
    P3 --> P4["Phase 4\nflint.sh sketch Hot-Reload\n& 7 Art MCP v2 Tools"]
    P4 --> P5["Phase 5\nSurfaceShader -> SPIR-V,\nCookbook & Showpieces"]
```

---

## Motivation & Architectural Summary

| Creative Capability | Boilerplate Engine Pattern | Flint Creative 3D Target (`Phases 1–5`) |
| :--- | :--- | :--- |
| **Scene & Presentation** | Manual `EngineApp`, `World`, `Resources`, `WindowPlugin`, `RenderPlugin`, `CameraRig`, `TweakPanel`, PNG readback | **`Stage3D` (`flint.sketch`)**: single-struct facade with forgiving AgX/IBL/VSM defaults, 6 `stage.mood` presets, `frame_all()`, F6 `TweakPanel`, `--shots` |
| **Procedural Geometry** | External DCC `.glb` roundtrips for basic shapes, terrain, foliage, and curved tubes | **`flint.procedural.shapes` + `stage.scatter`**: 10 primitives, `lathe`/`extrude`/`tube`/`heightfield`, sculpting ops, Poisson-disk & noise-masked GPU instancing |
| **Textures & Materials** | External `.png` PBR texture sets and verbose multi-field descriptor structs | **`TexCanvas` + `mat_*` (`flint.procedural.textures`)**: pure-Mojo noise/2D drawing, `height_to_normal`, `bake_pbr_maps`, 1-call bindless upload, 8 `mat_*` presets |
| **Iteration & AI Copilot** | Full `-O3` binary recompiles (20–40s) and multi-step unrolled MCP mutations | **`flint.sh sketch` (`HotReloadHost`) + Art MCP v2**: ~1s `-O0` guest `.so` hot-reload preserving window/camera/tweaks; single-transaction `scene.batch_apply` + `render.capture_viewport` |
| **Custom Pixel Shading** | Hand-authored SSA SPIR-V opcode emitters and pipeline rebuild leaks | **`SurfaceShader` + `shader_dsl.mojo`**: typed Mojo expressions + 7 GPU math functions compiled to SPIR-V with leak-free VisBuffer live hot-swap & Tier-0 parity |

---

## 5-Phase Execution Architecture

### Phase 1: `flint.sketch` — The 40-Line Scene API (`src/flint/sketch/stage.mojo`, `src/flint/render/render_world.mojo`)
1. **`Stage3D` & `StageMaterial` Facade (`src/flint/sketch/`)**:
   - Encapsulates `EngineApp`, `World`, `Resources`, `WindowPlugin`, `InputPlugin`, `TransformPlugin`, `RenderPlugin`, `GamePresentPlugin`, orbit/dolly/pan `CameraRig`, F6 `TweakPanel` (`tweaks.cfg`), and `--shots` / `--headless-smoke` / `--out` deterministic TSR PNG capture (`1280x720` default).
   - Provides `stage.add(...)`, `stage.group(...)`, `stage.sun(...)`, `stage.point_light(...)`, `stage.spot_light(...)`, `stage.water_plane(...)` (wrapping `aaa_water.mojo`), `stage.particles(...)` (wrapping `aaa_gpu_particles.mojo`), `stage.frame_all(...)`, and `on_frame(def(mut Stage3D, Float32) thin -> None)`.
2. **One-Call `stage.mood(...)` Atmosphere Presets**:
   - Wires `"golden_hour"`, `"overcast_studio"`, `"neon_rain"`, `"moonlit_fog"`, `"stylized_meadow"`, and `"void_gallery"` to `aaa_sky_atmosphere.mojo`, `aaa_ibl.mojo`, `aaa_froxel_volumetrics.mojo`, `aaa_post_tsr.mojo`, and `grading.mojo`.
3. **Renderer Resource Facades (`ScalableRenderer`)**:
   - Tier-safe wrappers (`upload_bc7_texture`, `upload_bc5_normal_texture`, `upload_rgba8_texture`, `upload_toksvig_normal_orm`, `register_glass_material`, `register_cel_material`, `set_water_plane`, `set_bruneton_atmosphere`) with automatic Tier-0 CPU SIMD parity.
- **Verification**: `tests/test_flint_v5_sketch_stage.mojo` + `examples/sketches/01_hello_stage.mojo`.

---

### Phase 2: `flint.procedural.shapes`, `noise` & `stage.scatter` (`src/flint/procedural/`, `src/flint/sketch/scatter.mojo`)
1. **Deterministic Pure-Mojo Noise (`src/flint/procedural/noise.mojo`)**:
   - Seeded `simplex2d`, `simplex3d`, `fbm`, `ridged`, `voronoi`, and `worley`.
2. **Parametric Primitives, Profiles & Sculpting (`src/flint/procedural/shapes.mojo`)**:
   - Primitives with clean UVs & smooth/flat normals: `box` (beveled), `sphere`, `icosahedron`, `cylinder`, `cone`, `torus`, `torus_knot`, `capsule`, `disc`, `grid`.
   - Spline/profile generators wrapping `loft_bevel.mojo` and `subd.mojo`: `lathe`, `extrude`, `tube`, `tube_var`, `heightfield`.
   - Composition & sculpting ops: `displace`, `twist`, `bend`, `taper`, `merge`, `recompute_normals(mesh, angle_deg)`, `subdivide(mesh, levels)`.
3. **Surface Scattering (`src/flint/sketch/scatter.mojo`)**:
   - `stage.scatter(...)` performs Poisson-disk & noise-masked surface placement onto terrain or arbitrary meshes with yaw/scale/tilt jitter and GPU instancing.
- **Verification**: `tests/test_flint_v5_procedural_shapes.mojo` + `examples/sketches/02_landscape_arch.mojo`.

---

### Phase 3: `flint.procedural.textures` & Expressive Material Presets (`src/flint/procedural/textures.mojo`)
1. **`TexCanvas(w, h)` Authoring & Baking**:
   - Deterministic patterns (`simplex2d`, `simplex3d`, `fbm`, `ridged`, `voronoi`, `worley`, `checker`, `brick`, `wood_grain`, `marble`, `gradient`), 2D drawing (`fill_rect`, `fill_circle`, `stroke_line`, `blur`), `height_to_normal(strength)`, and `bake_pbr_maps(...)` returning normal + roughness + packed ORM canvases.
   - 1-call GPU bindless upload (`upload_albedo`, `upload_normal`, `upload_orm`) respecting `AaaMaterial`'s 8-bit `0..254` slot budget.
2. **8 Ergonomic `mat_*` Material Constructors**:
   - `mat_pbr`, `mat_emissive`, `mat_glass`, `mat_toon`, `mat_subsurface`, `mat_iridescent`, `mat_clearcoat`, and `mat_clay` returning `StageMaterial`.
- **Verification**: `tests/test_flint_v5_procedural_textures.mojo` + `examples/sketches/03_procedural_materials.mojo`.

---

### Phase 4: Sub-Second Creative Iteration Loop & Art MCP v2 (`src/flint/sketch/host.mojo`, `src/flint/devtools/mcp_v2.mojo`, `src/flint/studio/studio_app.mojo`)
1. **Persistent Hot-Reload Sketch Host (`bash tools/flint.sh sketch`)**:
   - `examples/sketch_host/main.mojo` + `src/flint/sketch/host.mojo` + `guest.mojo` + `_bridge.mojo` load the user sketch compiled as a `-O0`/`-O1` `--emit shared-lib` `.so` (`~0.9–2.0s` reload) via `HotReloadHost`, preserving the Vulkan window, camera pose, and `TweakPanel` overrides across saves.
2. **Zero-Compile Art MCP v2 Tools & Scene Persistence**:
   - `scene.set_mood`, `render.set_atmosphere`, `procedural.create_mesh`, `material.create_procedural`, `light.spawn`, `camera.set_view`, and single-transaction / single-approval-gate `scene.batch_apply` wired to `EditorTransaction` undo/redo and live/headless `render.capture_viewport` (with FLIP diffing).
   - `FlintStudioState.save_scene_file` / `load_scene_file` persist `art_env` (38 atmosphere fields) and `art_camera` (`eye`, `target`, `fov_deg`) inside `.flscn` with zero extra ECS entities.
- **Verification**: `tests/test_flint_v5_sketch_hot_reload.mojo`, `tests/test_studio_art_mcp.mojo`, `tests/e2e_creative_3d/tier3/t3_m4_sketch_and_mcp_combos.sh`.

---

### Phase 5: Inline `SurfaceShader`, Art Cookbook & Showpieces (`src/flint/render/surface_shader.mojo`, `shader_dsl.mojo`, `aaa_visbuffer_shade.mojo`, `docs/`, `examples/sketches/`)
1. **GPU Shader Math Library (`src/flint/render/shader_dsl.mojo`)**:
   - Implements `noise3d`, `fbm`, `voronoi` (2D & 3D), `fresnel`, `cosine_palette`, `triplanar` (bindless texture `-> GpuVec4` and procedural `-> GpuF32`), and `smoothstep` in both free-function and `(mut dsl: ShaderDsl, ...)` overloads, plus `SurfaceMaterialInputs.local_pos`.
2. **High-Level `SurfaceShader` & Live VisBuffer Hot-Swap (`surface_shader.mojo`, `aaa_renderer.mojo`)**:
   - `SurfaceShader(name, eval_fn)` exposes `SurfaceShaderInputs(world_pos, local_pos, normal, uv, view_dir, time)` and partial-kwargs `SurfaceShaderOutputs`, compiles to SPIR-V (`compile_spirv`), encodes `AAA_SHADE_CLASS_CUSTOM = 5` via `AaaMaterial.custom_shader_id` (word `[14]`), syncs `Stage3D.time_sec -> gpu.scene_time_sec`, and supports leak-free `hotswap_surface_shader` (live in `flint.sh sketch` and Studio) with Tier-0 CPU parity.
   - Note: VisBuffer deferred custom shading is opaque-only (`SurfaceShaderOutputs.opacity` is accepted for API parity; use `mat_glass` for refractive translucency).
3. **Art Cookbook, 7 Showpieces & Studio Copilot Integration**:
   - `docs/FLINT_ART_RECIPES.md`, 7 compact 50–100 line showpieces (`examples/sketches/01..07.mojo`) with GPU-rendered golden PNGs (`examples/sketches/golden/*.png`), and `src/flint/studio/agent_launch.mojo` prompt references.
- **Verification**: `tests/test_flint_v5_surface_shader.mojo`, `tests/e2e_creative_3d/` Tiers 1–4, `bash tools/flint.sh gate`.
