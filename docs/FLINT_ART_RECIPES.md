# Flint Art Recipes — Creative 3D & Studio Copilot Cookbook

> Verified Mojo 1.2 & Studio MCP v2 recipes for `flint.sketch` (`Stage3D`), `flint.procedural` (`shapes`, `scatter`, `TexCanvas`, `mat_*`), `SurfaceShader` (`flint.render.surface_shader` + `shader_dsl`), sub-second `flint.sh sketch` hot-reload, and zero-compile Studio Art MCP v2 tools.

---

## 1. Quick Start: `Stage3D` & Mood Presets (`flint.sketch`)

`Stage3D` defaults to `1280x720`, AgX filmic tone mapping, soft VSM/RT shadows, Bruneton sky + IBL, orbit/dolly/pan camera (`Alt`/`RMB`/scroll), F6 `TweakPanel`, and `--shots` / `--headless-smoke` / `--out <path.png>` PNG capture.

### Available `stage.mood(...)` Presets
- `"golden_hour"` — Warm low sun, clear aerial scattering, soft bloom
- `"overcast_studio"` — Soft neutral daylight sky dome, high-key studio reflections
- `"neon_rain"` — Wet surfaces, rain streaks, dusk sky, higher bloom & glare
- `"moonlit_fog"` — Cool moonlight, volumetric froxel fog, starry night sky
- `"stylized_meadow"` — Crisp bright daylight, saturated foliage-friendly contrast
- `"void_gallery"` — Minimal dark backdrop for sculpture & shader lookdev

### Minimal 40-Line Scene Template
```mojo
from flint.core.math import Vec3
from flint.procedural.shapes import box, sphere, torus
from flint.procedural.textures import mat_clay, mat_emissive, mat_glass, mat_pbr
from flint.sketch import Stage3D

def _on_frame(mut stage: Stage3D, dt: Float32):
    # Non-raising callback (`thin -> None`); use deterministic stage.time_sec!
    _ = stage.tweak_get("orbit.speed")

def main():
    var stage = Stage3D("Hello Stage", mood="golden_hour")
    _ = stage.tweak_number("orbit.speed", 1.0, 0.0, 4.0, 0.1)

    _ = stage.add(box(14.0, 0.4, 14.0), mat_clay(Vec3(0.24, 0.25, 0.28)), pos=Vec3(0.0, -0.2, 0.0))
    _ = stage.add(sphere(0.95, segs=32), mat_pbr(Vec3(0.86, 0.62, 0.24), roughness=0.22, metallic=0.9), pos=Vec3(-1.4, 0.95, 0.0))
    _ = stage.add(torus(0.75, 0.22), mat_glass(Vec3(0.55, 0.88, 0.98), roughness=0.05, ior=1.5), pos=Vec3(1.4, 1.05, 0.0))
    _ = stage.add(sphere(0.28), mat_emissive(Vec3(1.0, 0.55, 0.18), intensity=8.0), pos=Vec3(0.0, 2.2, 0.0))

    stage.water_plane(y=-0.05, absorption=Vec3(0.30, 0.10, 0.05), wave_scale=0.8, foam=0.25)
    _ = stage.point_light(Vec3(0.0, 2.2, 0.0), Vec3(1.0, 0.6, 0.25), intensity=14.0, radius=10.0)
    _ = stage.spot_light(Vec3(4.0, 5.5, 4.0), Vec3(0.0, 0.8, 0.0), Vec3(0.85, 0.92, 1.0), intensity=24.0)
    _ = stage.particles("sparks", pos=Vec3(0.0, 1.8, 0.0), rate=20.0, scale=0.8)
    stage.sun(azimuth_deg=38.0, elevation_deg=24.0)

    stage.on_frame(_on_frame)
    stage.frame_all(padding=1.2)
    stage.run()
```

---

## 2. Procedural Geometry & Scattering (`flint.procedural.shapes` + `stage.scatter`)

Zero external `.glb`/`.gltf` files required:
- **Primitives**: `box(w, h, d, bevel=0.0, smooth=False)`, `sphere(r=0.5, segs=24, smooth=True)`, `icosahedron(r=0.5, detail=2, smooth=True)`, `cylinder(r_top, r_bot, h, segs=24, smooth=True)`, `cone(r=0.5, h=1.0, segs=24, smooth=True)`, `torus(major_r, minor_r, segs=32, sides=16, smooth=True)`, `torus_knot(p=2, q=3, major_r=1.0, minor_r=0.25, segs=96, sides=12, smooth=True)`, `capsule(r, h, segs=20, smooth=True)`, `disc(r=0.5, segs=24, smooth=True)`, `grid(w, d, nx=16, nz=16, smooth=True)`.
- **Splines & Profiles**: `lathe(profile_2d, segs=24, smooth=True)`, `extrude(polygon_2d, depth, bevel=0.0, smooth=False)`, `tube(catmull_rom_pts, radius=0.1, ...)`, `tube_var(catmull_rom_pts, radius_fn, ...)`, `heightfield(w, d, nx, nz, height_fn, smooth=True)`.
- **Sculpting & Composition**: `displace(mesh, disp_fn)`, `twist(mesh, angle_rad_per_m)`, `bend(mesh, angle_rad)`, `taper(mesh, factor)`, `merge(meshes)`, `recompute_normals(mesh, angle_deg=60.0)`, `subdivide(mesh, levels=1)`.
- **GPU-Instanced Surface Scattering**:
```mojo
from flint.core.math import Vec3
from flint.procedural.noise import fbm
from flint.procedural.shapes import cone, heightfield
from flint.procedural.textures import mat_toon
from flint.sketch import Stage3D

def _terrain_h(x: Float32, z: Float32) -> Float32:
    return fbm(x * Float32(0.14), z * Float32(0.14), octaves=4) * Float32(2.2)

def build_forest(mut stage: Stage3D):
    var terrain = heightfield(24.0, 24.0, 32, 32, _terrain_h)
    _ = stage.add(terrain, mat_toon(Vec3(0.24, 0.48, 0.22), Vec3(0.10, 0.20, 0.14), Vec3(0.75, 0.92, 0.65)))
    var pine = cone(0.45, 1.8, segs=10, smooth=False)
    _ = stage.scatter(
        pine, mat_toon(Vec3(0.14, 0.38, 0.18), Vec3(0.06, 0.15, 0.10), Vec3(0.6, 0.85, 0.5)),
        terrain, count=48, min_dist=1.4, seed=42, yaw_jitter=180.0,
        scale_min=0.75, scale_max=1.35, tilt_max_deg=6.0, noise_mask_threshold=0.35, align_normal=True,
    )
```

---

## 3. Procedural Textures (`TexCanvas`) & Expressive Material Presets (`mat_*`)

`TexCanvas(w, h)` runs pure-Mojo deterministic patterns (`simplex2d`, `simplex3d`, `fbm`, `ridged`, `voronoi`, `worley`, `checker`, `brick`, `wood_grain`, `marble`, `gradient`) and 2D drawing (`fill_rect`, `fill_circle`, `stroke_line`, `blur`), then bakes tangent-space normals and ORM maps in one call via `bake_pbr_maps(...)` (automatically respecting `AaaMaterial`'s `0..254` bindless slot budget).

Note: When passing `TexCanvas` objects directly to `mat_pbr` or `mat_subsurface`, `albedo_tex=`, `normal_tex=`, and `rough_tex=` are keyword-only arguments.

```mojo
from flint.core.math import Vec3
from flint.procedural.textures import (
    TexCanvas, bake_pbr_maps,
    mat_clay, mat_clearcoat, mat_emissive, mat_glass,
    mat_iridescent, mat_pbr, mat_subsurface, mat_toon,
)
from flint.sketch import StageMaterial

def make_weathered_stone() -> StageMaterial:
    var albedo = TexCanvas(256, 256)
    albedo.brick(rows=6, cols=4, mortar=0.08, brick_color=0xFF7B7F86, mortar_color=0xFF3A3D42)
    albedo.fbm(scale=4.5, octaves=5, seed=11, blend=0.35)
    var height = TexCanvas(256, 256)
    height.ridged(scale=6.0, octaves=4, seed=11)
    var maps = bake_pbr_maps(height, strength=2.6, roughness_base=0.72, roughness_range=0.22, metallic=0.0)
    return mat_pbr(Vec3(0.85, 0.87, 0.90), roughness=0.8, metallic=0.0, albedo_tex=albedo, normal_tex=maps.normal, rough_tex=maps.orm)
```

### All 8 `mat_*` Material Constructors
1. `mat_pbr(color, roughness=0.5, metallic=0.0, albedo_tex=..., normal_tex=..., rough_tex=...)`
2. `mat_emissive(color, intensity=4.0)`
3. `mat_glass(tint, roughness=0.04, ior=1.5, thickness=0.35, opacity=0.08)`
4. `mat_toon(color, shadow_tint, rim_color, outline_px=2.0, outline_color=..., roughness=0.55)`
5. `mat_subsurface(color, sss_color, strength=0.65, roughness=0.48, ...)`
6. `mat_iridescent(color, roughness=0.18, strength=0.85, thickness_nm=380.0, ior=1.65, metallic=0.1)`
7. `mat_clearcoat(color, roughness=0.28, clearcoat=1.0, clearcoat_roughness=0.06, metallic=0.0)`
8. `mat_clay(color, roughness=0.88)`

---

## 4. Inline `SurfaceShader` & `shader_dsl` Math (`flint.render.*`)

**Imports**: `SurfaceShader`, `SurfaceShaderInputs`, `SurfaceShaderOutputs` are exported by `flint.render.surface_shader` (NOT re-exported from `flint.sketch`), and GPU math functions live in `flint.render.shader_dsl`.

- **Inputs (`SurfaceShaderInputs`)**: `world_pos: GpuVec3`, `local_pos: GpuVec3`, `normal: GpuVec3`, `uv: GpuVec2`, `view_dir: GpuVec3`, `time: GpuF32`.
- **Outputs (`SurfaceShaderOutputs`)**: `base_color`, `normal_ts`, `roughness`, `metallic`, `emissive`, `opacity`, `clearcoat`, `clearcoat_roughness`, `world_pos_offset`.
- **VisBuffer Opaque-Only Caveat**: `SurfaceShaderOutputs.opacity` is accepted for API parity, **however Flint's VisBuffer custom shade pipeline (`AAA_SHADE_CLASS_CUSTOM`) is opaque-only**. Use `mat_glass(...)` whenever you need refractive or translucent glass.
- **Shader Math (`flint.render.shader_dsl`)** — supports both `(mut dsl: ShaderDsl, ...)` and free-function forms:
  - `smoothstep(edge0, edge1, x)` (degenerate/inverted edges safe)
  - `fresnel(normal, view_dir, power=5.0)`
  - `cosine_palette(t, a, b, c, d)`
  - `noise3d(pos)` -> `GpuF32`
  - `fbm(pos, octaves=4, lacunarity=2.0, gain=0.5)` -> `GpuF32`
  - `voronoi(uv_or_pos)` (2D `GpuVec2` & 3D `GpuVec3`) -> `GpuF32`
  - `triplanar(dsl, pos, normal, scale=1.0)` -> `GpuF32` (procedural) or `triplanar(dsl, bindless, tex_idx, world_pos, normal, scale=1.0)` -> `GpuVec4` (bindless texture)

```mojo
from flint.render.shader_dsl import ShaderDsl, cosine_palette, fresnel, smoothstep, voronoi
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.sketch import StageMaterial

def _aurora_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var cell = voronoi(dsl, inp.local_pos * Float32(2.4) + dsl.vec3_const(0.0, 0.35, 0.0) * inp.time)
    var rim = fresnel(dsl, inp.normal, inp.view_dir, Float32(3.5))
    var band = smoothstep(dsl, Float32(0.15), Float32(0.85), cell * Float32(0.7) + rim * Float32(0.5))
    var col = cosine_palette(
        dsl, band + inp.time * Float32(0.15),
        dsl.vec3_const(0.45, 0.50, 0.58), dsl.vec3_const(0.45, 0.42, 0.45),
        dsl.vec3_const(1.0, 1.0, 1.0), dsl.vec3_const(0.00, 0.25, 0.55),
    )
    return SurfaceShaderOutputs(base_color=col, roughness=dsl.f32(0.18), emissive=col * (rim * Float32(1.4)))

# Attach: StageMaterial.surface_shader(SurfaceShader("aurora", _aurora_eval))
# Hot-swap live: stage.hotswap_surface_shader("aurora", SurfaceShader("aurora", _new_eval))
```

---

## 5. Sub-Second Live Hot-Reload (`bash tools/flint.sh sketch`)

```bash
bash tools/flint.sh sketch examples/sketches/07_surface_shader_gallery.mojo           # -O0 (~1s) live window
bash tools/flint.sh sketch examples/sketches/07_surface_shader_gallery.mojo --release # -O3 live window
bash tools/flint.sh sketch path/to/art.mojo --shots --out build/shot.png              # headless/offscreen PNG
```
Guest compatibility rules:
- Define `def main():` at column 0 and end with `stage.run()`.
- Register animation/tweaks via `stage.on_frame(_cb)` (`thin -> None`, non-raising); do not access `stage.app` or `stage.step()`.
- Import `SurfaceShader` / `ShaderDsl` from `flint.render.*`.

---

## 6. Studio Copilot Art MCP v2 Reference

All 7 Art MCP tools execute with zero Mojo recompiles. Prefer **`scene.batch_apply`** so multi-step edits share **one approval gate**, **one atomic `EditorTransaction`**, and rollback cleanly on error, then inspect with **`render.capture_viewport`** (`reference_path` computes FLIP mean error). Both `art_env` (38 atmosphere fields) and `art_camera` (`eye`, `target`, `fov_deg`) roundtrip cleanly across `scene.save` / `scene.load` (`.flscn`).

1. **`scene.set_mood`**: `{"mood": "golden_hour" | "overcast_studio" | "neon_rain" | "moonlit_fog" | "stylized_meadow" | "void_gallery"}` (aliases: `preset`, `name`).
2. **`render.set_atmosphere`**: `{"sun_azimuth": 35.0, "sun_elevation": 28.0, "sun_intensity": 3.4, "sun_color": [1.0, 0.9, 0.78], "fog_density": 0.015, "fog_height_falloff": 0.08, "fog_albedo": [0.85, 0.9, 0.96], "exposure": 1.1, "ibl_intensity": 1.0, "turbidity": 1.5, "cloud_coverage": 0.3, "star_intensity": 0.0, "aerial_perspective": true, "rain_intensity": 0.0, "wetness": 0.0}`.
3. **`material.create_procedural`**: `{"name": "GoldBrush", "preset": "brushed_metal", "color": [0.95, 0.76, 0.36], "secondary_color": [0.6, 0.45, 0.2], "roughness": 0.24, "metallic": 0.95, "tex_size": 128}` (`preset` supports `wood_grain`, `weathered_stone`, `brushed_metal`, `marble`, `brick`, `checker`, `fbm`, `ridged`, `voronoi`, `worley`, `simplex2d`, `gradient`, `foliage`, `pbr`, `emissive`, `glass`, `frosted_glass`, `toon`, `subsurface`, `iridescent`, `clearcoat`, `clay`).
4. **`procedural.create_mesh`**: `{"name": "HeroKnot", "shape": "torus_knot", "position": [0.0, 1.4, 0.0], "scale": [1.0, 1.0, 1.0], "radius": 0.8, "minor_radius": 0.22, "segments": 64, "smooth": true, "material": "GoldBrush"}` (`shape` in `box`, `sphere`, `icosahedron`, `cylinder`, `cone`, `torus`, `torus_knot`, `capsule`, `disc`, `grid`).
5. **`light.spawn`**: `{"name": "KeyLight", "kind": "point" | "spot" | "sun", "position": [3.0, 4.0, 3.0], "target": [0.0, 1.0, 0.0], "color": [1.0, 0.85, 0.7], "intensity": 14.0, "radius": 16.0, "inner_deg": 20.0, "outer_deg": 35.0}`.
6. **`camera.set_view`**: `{"eye": [4.5, 3.0, 6.5], "target": [0.0, 1.2, 0.0], "fov_deg": 50.0}`.
7. **`scene.batch_apply`**:
```json
{
  "label": "Compose Hero Courtyard",
  "ops": [
    {"tool": "scene.set_mood", "arguments": {"mood": "golden_hour"}},
    {"tool": "render.set_atmosphere", "arguments": {"fog_density": 0.012, "sun_elevation": 26.0}},
    {"tool": "material.create_procedural", "arguments": {"name": "Bronze", "preset": "brushed_metal", "color": [0.85, 0.62, 0.30]}},
    {"tool": "procedural.create_mesh", "arguments": {"name": "Plinth", "shape": "box", "size": [2.2, 0.5, 2.2], "position": [0, 0.25, 0], "material": "Bronze"}},
    {"tool": "light.spawn", "arguments": {"name": "Rim", "kind": "point", "position": [-3, 4, -3], "intensity": 12.0}},
    {"tool": "camera.set_view", "arguments": {"eye": [4.2, 2.6, 5.2], "target": [0, 0.9, 0], "fov_deg": 48.0}}
  ]
}
```
8. **`render.capture_viewport`**: `{"output_path": "build/lookdev_v1.png", "width": 640, "height": 360, "reference_path": "build/lookdev_v0.png"}`.
