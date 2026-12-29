# Flint Art Recipes — Creative 3D & Studio Copilot Cookbook

> Verified Mojo 1.2 & Studio MCP v2 recipes for `flint.sketch` (`Stage3D`), `flint.procedural` (`shapes`, `scatter`, `TexCanvas`, `mat_*`), `SurfaceShader` (`flint.render.surface_shader` + `shader_dsl`), live `flint.sh sketch` hot-reload, and zero-compile Studio Art MCP v2 tools.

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

### First sketch

`bash tools/flint.sh sketch --new cube.mojo` creates an editable spinning cube. Run `bash tools/flint.sh sketch cube.mojo` and press **F6** to change its speed. Continue with [the miniature car](../examples/sketches/learn/miniature_car.mojo) to pick geometry and edit a local palette module while the window is open.

### Lit scene with a rotating torus

```mojo
from flint.core.math import Vec3
from flint.procedural.shapes import box, sphere, torus
from flint.procedural.textures import mat_clay, mat_emissive, mat_glass, mat_pbr
from flint.sketch import Stage3D

def _on_frame(mut stage: Stage3D, dt: Float32):
    var ring = stage.find("ring")
    var angles = stage.rotation(ring)
    angles.x += dt * stage.tweak_get("orbit.speed") * 45
    stage.set_rot(ring, angles)

def main():
    var stage = Stage3D("Hello Stage", mood="golden_hour")
    _ = stage.tweak_number("orbit.speed", 1.0, 0.0, 4.0, 0.1)

    _ = stage.add(box(14.0, 0.4, 14.0), mat_clay(Vec3(0.24, 0.25, 0.28)), pos=Vec3(0.0, -0.2, 0.0))
    _ = stage.add(sphere(0.95, segs=32), mat_pbr(Vec3(0.86, 0.62, 0.24), roughness=0.22, metallic=0.9), pos=Vec3(-1.4, 0.95, 0.0))
    _ = stage.add(torus(0.75, 0.22), mat_glass(Vec3(0.55, 0.88, 0.98), roughness=0.05, ior=1.5), pos=Vec3(1.4, 1.05, 0.0), name="ring")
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

### Geometry that changes each frame

Use `stage.update_geometry(handle, mesh)` for a fixed-topology mesh whose positions or normals change. Identical instances can share their original geometry. The first edit detaches that object, and subsequent edits reuse its renderer slot. Pass positions with the same vertex count and optional matching normals. If you supply indices, keep their original order.

For connected paths, `stage.line(path, mat, width=0.025)` takes a `List[Vec3]`. Move the points with `stage.update_line(handle, path, width=0.025)`. Use `stage.points(points, mat, size=0.05)` and `stage.update_points(handle, points, size=0.05)` for point clouds. Width and diameter are in scene units. Each polyline or cloud is a single pickable, depth-tested mesh. Keep the number of control points fixed during updates.

For filaments that need to stay legible at a distance, use
`stage.stroke(path, mat, width_px=2.0, tip_width_px=1.0)`. The ribbon faces the
camera, tapers along the path, and participates in depth testing and picking.
Call `stage.update_stroke(handle, path, width_px=2.0, tip_width_px=1.0)` to
animate its control points. Both widths are measured in output pixels.

### A school of moving instances

`instances(mesh, material, transforms, materials)` creates one scene root with a
shared mesh. Supply a list of local `Mat4` transforms. An optional equally sized
list of registered material IDs picks the color or surface of each instance.
Use `-1` for the root's default material. Move the root to move the whole batch.

```mojo
var red = mat_emissive(Vec3(0.95, 0.04, 0.02))
var red_id = stage.register_material(red)
var school = stage.instances(fish_mesh, blue, matrices)
_ = stage.update_instances(school, 0, matrices)
_ = stage.set_instance_materials(school, 17, [red_id])
var hit = stage.pick(stage.pointer_x(), stage.pointer_y())
if hit.handle == school:
    print(hit.instance_index)
```

Both edit methods accept a starting index and a consecutive range. Each update
crosses the live guest bridge once. Vulkan extracts one packet for the school and draws its 1,024 fish
in one indexed visibility draw. Each fish keeps its own material and previous
transform. For opaque fixed-resolution geometry, each meshlet takes one draw per contiguous group.
The hardware clips and depth-tests every submitted member, so offscreen or occluded copies still cost vertex work.
Meshes with multiple levels of detail use the meshlet culler. Cutouts and blended materials keep their own passes. [Run the 1,024-fish sketch](../examples/sketches/learn/school.mojo).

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

To paint light on glass, pass a UV-mapped mesh and
`mat_glass(tint, emission=Vec3(0.9, 2.8, 3.0), surface_tex=canvas)`.
On Vulkan the sRGB map scales the surface color and emitted light at each texel.
The CPU preview uses the canvas's mean emission color. Transmission tint,
density, and opacity are uniform across the mesh. Wrap cylindrical UVs by
duplicating the first vertex at the end of each ring with `u=1`.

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

### Imported models, clips, and file textures

`load_model` reads a glTF 2.0 model from a binary `.glb` or a local `.gltf` file and returns a stage group. It preserves the active scene's node hierarchy and materials. Instances of the same file share static geometry and materials. Each instance has its own clip clock, and each skinned mesh has its own vertex stream and bone palette. Loose paths are relative to the working directory or absolute. For release bundles, use a project asset path such as `assets/chars/hero.glb`. The generated launcher mounts the cooked pack, including the authored GLB hierarchy and embedded materials. Standalone PNG and JPEG textures use the pack's compressed mipmaps.

For a JSON `.gltf`, keep referenced buffers and images inside the model directory or its subdirectories. Relative URIs, percent-encoded filenames and base64 data URIs are supported. The cooker puts the resolved model into the pack and includes the referenced content in its cache key. A required extension outside the importer’s supported set produces an error naming the extension.

Browser exports preserve `TEXCOORD_0` and `TEXCOORD_1` for base color, metallic/roughness, normals, occlusion and emissive maps. The importer bakes static `KHR_texture_transform` offset, scale, rotation and coordinate overrides on these maps. A primitive can use two distinct mappings. A required transform that exceeds this limit produces a diagnostic. Picking on a textured object returns its base-color UV set. Native Vulkan meshlet shading currently uses the primary UV set.

During `flint.sh sketch`, saving a model, one of its external resources, or a texture loaded by the sketch rebuilds the current scene in the same host once the changed files decode. Camera controls, tweaks and `state_get` values carry over. Model roots with the same name are matched in creation order. Their active clip, playback position, speed and pause state are restored when that clip still exists. A crossfade keeps its progress when both clips exist. An interrupted crossfade can also restore its captured pose when the node hierarchy and shape-key widths match. Otherwise playback continues on the destination clip.

```mojo
var dancer = stage.load_model("examples/test_harness_game/assets/chars/hero.glb")
var partner = stage.load_model("examples/test_harness_game/assets/chars/hero.glb")
if dancer >= 0 and partner >= 0:
    stage.set_pos(partner, Vec3(1.5, 0.0, 0.0))
    _ = stage.play_clip(dancer, "Idle")
    _ = stage.play_clip(partner, "Run")
    _ = stage.pause_clip(partner)
    var hand = stage.model_node(dancer, "Hand.R")
    if hand >= 0:
        _ = stage.add(box(0.1, 0.1, 0.1), mat_pbr(), parent=hand)
```

Use `seek_clip(root, seconds)` to sample an exact pose while paused or playing.
Time clamps to the clip endpoints. Seeking ends a crossfade.
`set_clip_rate(root, -1)` plays backwards. Speed and pause are independent for
each actor. `crossfade_clip(root, "Run", 0.35)` advances both clips while blending
translation, rotation, scale, and shape weights over 0.35 seconds. Interrupting
a transition blends from the current visible pose. Shape-key animation works
on meshes with or without a skeleton. Use `resume_clip(root)` to continue and
`clip_time(root)` to read the active clip time. `play_clip` restarts a clip and
`loop=False` holds the endpoint. Missing models or nodes return `-1`. A missing
clip returns `False`.

```mojo
var color_map = stage.load_texture("examples/fern/frond.png", "albedo")
if color_map >= 0:
    var paint = mat_pbr(albedo_tex=color_map, roughness=0.65)
    _ = stage.register_material(paint)
    _ = stage.add(box(1, 1, 1), paint)
    var second = stage.add(box(1, 1, 1), paint, pos=Vec3(2, 0, 0))
    paint.asset.roughness = 0.2
    _ = stage.update_material(paint)             # updates both boxes
    _ = stage.set_material(second, mat_clay(Vec3(0.8, 0.5, 0.3)))   # changes the second box
```

`load_texture` supports PNG and JPEG. Choose `"albedo"` for sRGB color, `"normal"` for tangent-space normals, or `"orm"` for packed occlusion/roughness/metalness data. It returns `-1` when decoding or upload fails, including on the Tier-0 renderer. `update_material` edits a registered PBR material. Shader code can be replaced through `hotswap_surface_shader`. After a live sketch rebuild, reacquire handles and register the descriptors in the new scene.


### Load a phone scan during play

After the viewer signals `flint-ready`, pass it the local file from a file chooser or a drop event. The same methods work on a mounted, same-origin viewer after `await viewer.ready`.

```js
const scan = await viewer.loadModel(file, {name: "Workshop scan", fitSize: 1});
scan.setPosition(0, scan.size[1] / 2, 2);
if (scan.clips.length) scan.play(scan.clips[0]);
// Later, release this instance and its textures and meshes.
scan.remove();
```

`fitSize` centers the mesh and scales its longest dimension to the specified world size. Omit it to retain the authored origin and units. Each model exposes its draw handles, size and clip names. Self-contained triangle GLBs can carry embedded PNG or JPEG textures, vertex colors, skeletal clips and morph targets. Required mesh compression extensions need decoding before import.

Maroon’s Glade pairs those bounds with a `PropBody` from `flint.sketch.prop_physics`. The center and half extents are in metres. Call `advance` each simulation substep, then resolve `plane` or `sphere` contacts. The `contact` and `impact` fields record the strongest inward collision since the caller last cleared them. Use `attach` to follow a carry anchor and `release` to apply an impulse in kg m/s. Native sketches persist the body with `stage.store_prop(slot, body)` and `stage.load_prop(slot, fallback)`. Browser Mojo callbacks use the corresponding functions in `flint.sketch.browser_props`. Each sketch has 32 prop slots.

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

## 5. Live Hot-Reload (`bash tools/flint.sh sketch`)

```bash
bash tools/flint.sh sketch examples/sketches/07_surface_shader_gallery.mojo           # -O0 live window
bash tools/flint.sh sketch examples/sketches/07_surface_shader_gallery.mojo --release # -O3 live window
bash tools/flint.sh sketch path/to/art.mojo --shots --out build/shot.png              # headless/offscreen PNG
bash tools/flint.sh sketch path/to/art.mojo --frames 96 --fps 24 --out build/frames
```
The watcher follows local Mojo imports, including nested packages. Editing a sibling module such as `paint.mojo` rebuilds the sketch and preserves its window, camera and tweak values. A compiler error leaves the previous scene running.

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

### Switch cameras and edit the look

Save the current view before switching to a top-down camera. A positive
`ortho_height` is the visible vertical span in world units. Orbit, pan and
zoom work in both projections. Disable them for a scripted camera.

```mojo
from flint.core.math import Vec3
from flint.sketch import StageCamera

var orbit = stage.camera_view()
stage.use_camera(StageCamera(Vec3(0, 8, 0), Vec3(), ortho_height=6))
stage.set_camera_controls(False)
# Draw or capture the top-down view here.
stage.use_camera(orbit)
stage.set_camera_controls(True)
```

`set_background(Vec3(...))` takes linear RGB. `use_sky_background()` restores
the sky. Both preserve the environment used for lighting. Use
`set_environment_intensity(value)` for image-based lighting and
`set_exposure(value)` for the camera. `set_light(handle, color, intensity)`
edits an existing point or spot light. `set_bloom(intensity, threshold)`
returns whether the active renderer supports bloom.

## Paint a mesh in the live sketch

Create the paint surface once during scene construction and bind its returned slot as a material's albedo map. On Vulkan, a brush stroke updates the pixels in that allocation. Give each editable surface a unique name. Names belong to the current scene. Rebuilds recreate the canvas from its initial contents.

```mojo
var paper = TexCanvas(512, 256, 0xFFEFE2BF)
var slot = stage.create_paint_texture("glaze", paper)
var clay = mat_pbr(Vec3(1, 1, 1), albedo_tex=slot)
```

In the frame callback use `hit = stage.pick(x, y)`. A hit supplies `face_index`, and a mesh with UV0 supplies `has_uv` and `uv`. Convert those coordinates to texels, clamp the stamp to the image bounds, and call `stage.paint_region("glaze", left, top, stamp)`. The stamp replaces its destination rectangle, including alpha. Texture creation returns `-1` if unavailable. The live example lets you drag across a rotating vessel and switch inks in F6. [Painted Vessel](../examples/sketches/painted_vessel.mojo)

## Load a scan while its detail arrives

The browser viewer supports embedded PNG, JPEG and WebP maps, `EXT_texture_webp`, and `EXT_meshopt_compression`. A static primitive with at least 4,096 vertices can show a reduced silhouette while full buffers and maps are prepared. Animated primitives retain their full mesh throughout. Size, fit and object handles stay stable across refinement.

```js
const model = await flintViewer.loadModel(file, {fitSize: 1, progressiveTextures: true});
model.setPosition(2, 0, 1);
await model.detailReady;
```

The first reachable node carrying a valid `extras.flintGrip` supplies `model.grip`. It is a frozen [x, y, z] offset from the fitted bounding-box center in fitted local metres at unit display scale. An ordinary GLB returns `null`. Multiply the offset by the current display scale and rotate it with the instance to position the grip at the hand.

Call `model.remove()` to cancel pending refinement and release the instance. The `detailReady` promise reports a detailed import failure while the preview remains playable. `flintViewer.resources()` reports imported meshes, triangle and vertex totals, editable textures, imported model instances, and playing imported animation clocks.

A presentation can opt static named groups into distance-based mesh detail. `detailLevels: [{prefix: "Glade tree ", distance: 24}]` keeps authored geometry nearby and selects a reduced mesh outside a 10% transition band; returning inside the near edge restores the original. The colour pass uses the reduced mesh while picking and physics use the authored one. Phone views adapt drawing resolution after sustained slow frames. Append `?flintQuality=fixed` for matched-resolution captures.

## Animate characters and schools

Use `seek_clip(root, seconds)` to scrub the selected clip, `set_clip_rate(root, rate)` for signed playback speed, and `crossfade_clip(root, name, seconds)` for a timed transition. Multiple loaded copies have independent poses. Morph-only models can animate their shape weights without a skeleton.

For many moving copies, build an array of local `Mat4` transforms and an optional array of registered material IDs. `instances(mesh, material, transforms, materials)` creates a batch with one scene root. `update_instances(root, first, transforms, materials)` updates a contiguous range. `set_instance_materials(root, first, materials)` edits just the palette. A pick identifies the batch via `handle` and the member via `instance_index`. [Interactive school](../examples/sketches/learn/school.mojo)

### Play a character clip in an exported sketch

Load a GLB containing the mesh, skeleton and clips with `stage.load_model` and name its root. In the native sketch, call `stage.crossfade_clip` with the root handle. In the browser Mojo callback, pass a skinned draw from the same instance. Call this on a state change so the clip can advance.

```mojo
from flint.sketch.browser import crossfade_clip, find_draw

# Start the walk cycle and blend for 120 milliseconds.
_ = crossfade_clip(find_draw("Maroon"), "Maroon_Walk", .12)
```

The web export embeds bind geometry and samples the native pose at 24 Hz. Each instance can transition, loop or hold its ending pose independently. Shape-key position and normal deltas apply before skeletal deformation. Rigid mesh nodes and props parented to animated joints follow their sampled transforms. [Maroon’s Glade and build commands](../examples/sketches/maroon_glade/README.md)

## Shade, monitor, and composite

Custom surface materials expose a color, three scalar values and a texture. Read them in the shader with `inp.color`, `inp.values`, and `inp.sample_texture(uv, lod)`. Use `inp.has_texture` to branch on whether a texture is bound. Sampling an unbound texture returns white. Register the material and call `stage.set_shader_parameters(material_id, color, values, texture)` to change its inputs while the sketch runs. Identical descriptors share one material ID. Give independently controlled materials distinct initial parameters. Pelagic Lantern uses one program for both animals' frills and exposes the nearer animal's color and shimmer in F6. [Pelagic Lantern](../examples/sketches/pelagic_lantern/README.md)

On Vulkan, `stage.camera_texture(view, width, height)` returns a sampleable secondary view. `update_camera_texture(slot, view, width, height)` moves or resizes it. Devices with ray queries trace secondary rays. Other Vulkan devices rasterize meshes with depth testing, the environment background, diffuse sunlight, albedo textures, alpha cutouts and emission. Refractive glass and custom surface shader code are outside this raster pass. Both paths write a linear RGBA8 texture. Set `FLINT_FORCE_RASTER_CAMERA=1` to preview the raster path. The CPU renderer has no sampleable texture slots. Check the returned slot before binding it. For an ordered sequence of Vulkan color effects, call `stage.add_image_effect(callback)` once per pass. Each callback sees its input color, the previous displayed frame's output at that pixel, UV, time, and frame duration. `clear_image_effects()` removes the chain. [Echo Observatory](../examples/sketches/08_echo_observatory.mojo)

## Share an interactive browser preview

```bash
bash tools/flint.sh sketch examples/sketches/orrery_of_tides.mojo --release \
  --web-preview --frames 96 --fps 24 --out build/web/orrery-of-tides.html
```

Open the generated HTML file directly, or put it on a static host. The recipient needs a browser with WebGL 2 and built-in `DecompressionStream` support. Drag to orbit, scroll to zoom, and use the playback and reset buttons. Focus the canvas to orbit with the arrow keys or pause with Space.

The export samples each visible mesh, instance transform, vertex color and material at the requested times. UVs carry albedo, tangent-space normal, occlusion/roughness/metallic and emissive maps into the HTML, including edits made to a paint texture during the bake. The viewer uses the sketch’s sun, point and spot lights, ambient intensity, exposure and background, then applies Flint’s AgX display transform to the shaded surfaces. Shared geometry and unchanged texture maps appear once in the compressed file. The browser approximates PBR lighting and transparency. Use the live preview below for native GPU shaders, ray-traced camera feeds, shadows and post effects.

## Put a button or slider on a group

Name the group when adding its meshes in the sketch.

```mojo
var cover = stage.group("Cover")
_ = stage.add(mesh, brass, parent=cover)
```

In the browser frame callback, register the controls once. Flint supplies the input handling and layout. Call `orbit_controls()` to add one-finger orbit and pinch zoom.

```mojo
_ = visibility_control("Cover", "Show cover")
_ = opacity_control("Cover", "Cover opacity")
```

Export the complete example with one command.

```bash
bash tools/flint.sh sketch examples/sketches/learn/group_controls/main.mojo --web --out build/web/controls.html
```

`--web` picks up `behavior.mojo` next to `main.mojo`, or `<name>.behavior.mojo` for a single named sketch. Without a callback it exports a baked preview. Named controls affect all captured meshes with that name and all descendants of groups sharing it. Hiding a parent hides its children. Opacity multiplies down the hierarchy and preserves each material’s authored opacity. `find_draw("Piston", i)` looks up the zero-based occurrence in creation order for animation in Mojo. [Working example](../examples/sketches/learn/group_controls/behavior.mojo)

For custom controls, place an HTML fragment named `<entry>.web.html` next to the sketch or supply `--web-ui FILE`. It is included in the offline file for both baked and runtime exports. These controls work without JavaScript.

```html
<button data-flint-visible="Cover" aria-pressed="true">Show cover</button>
<label>Cover opacity <input type="range" min="0" max="1" step=".01" value="1" data-flint-opacity="Cover"></label>
```

A range or checkbox with `data-flint-control="1"` sends its starting value and later input to the Mojo callback's exported `flint_control(key: Int32, value: Float32)`. In a custom presentation's `mount({scene})`, use `scene.group("Cover").visible = false` or set its `opacity` between zero and one. [V12 cutaway and throttle](../examples/sketches/v12_studio/main.web.html)

## Run Mojo animation and input offline

```bash
bash tools/flint.sh sketch examples/sketches/tidal_loom/main.mojo --release \
  --web-runtime examples/sketches/tidal_loom/behavior.mojo --out build/web/tidal-loom.html
```

Open the HTML directly. The exporter captures the initial scene and compiles a second Mojo source file into an embedded WebAssembly module. The browser calls its exported function once per animation frame with the elapsed frame time and the playback clock, both in seconds. Pausing freezes the clock. The primary pointer belongs to the sketch. Right-drag to orbit and scroll to zoom.

```mojo
from flint.sketch.browser import pointer_down, set_color, set_rotation

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    set_rotation(0, 0, time * 30, 0)
    if pointer_down():
        set_color(0, 1, 0.12, 0.04)
    else:
        set_color(0, 0.04, 0.3, 0.6)
```

Draw indices start at zero and follow the visible draw order in the captured scene. Rotation in degrees and scale compose with each draw's authored transform in local space. Position replaces its world translation. Color uses linear RGB. Read normalized canvas coordinates with `pointer_x()` and `pointer_y()`. The top left is (0, 0) and both return −1 outside the canvas. Read a key with `key_down(code)`, for example `key_down(66)` for **B**. Store values between frames in 256 zero-initialized Float32 slots with `state_set(slot, value)` and `state_get(slot)`. [Tidal Loom behavior](../examples/sketches/tidal_loom/behavior.mojo)

Builds use Mojo 1.2, LLVM with the WebAssembly target, and LLD. On Apple silicon, run `pixi install --locked` at the SDK root to install the pinned LLVM 23 and LLD binaries. The exporter picks these up from `.pixi/envs/default/bin`. Linux builds can also use a shared LLVM library (versions 20–24) selected by `FLINT_WEB_LLVM`. The original render-and-bundle test is `pixi run python -m unittest tools.test_web_dx_publish.TestWebPublishingRemixGhostCustomShader.test_wasm32_audio_worklet_compile_and_bundle` (requires Node on PATH).

Native sketches with Mojo GPU kernels additionally need the Apple Metal compiler. With full Xcode selected, install the Metal Toolchain with `xcodebuild -downloadComponent MetalToolchain` and check `xcrun metal --version` before running the native gate. The standalone Command Line Tools package supplies clang but does not supply this compiler. [Apple toolchain installation](https://developer.apple.com/documentation/Xcode/downloading-and-installing-additional-xcode-components).

Write the callback as freestanding Mojo using arithmetic, control flow, supported scalar math and the browser API. Use the native sketch for file access and imported assets. The HTML carries the scene, code and captured textures.

### Create and sculpt meshes during playback

The native sketch can supply just a camera and background. In the callback, reserve a mesh once with `create_mesh(vertex_count, triangle_count)`. Give each triangle three zero-based vertex indices, then change local-space positions as the sketch runs.

```mojo
from flint.sketch.browser import state_get_int, state_set_int
from flint.sketch.browser_geometry import create_mesh, set_triangle, set_vertex
from std.math import sin

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    if state_get_int(0) == 0:
        var mesh = create_mesh(3, 1)
        if mesh < 0:
            return
        _ = set_vertex(mesh, 0, -1, -1, 0)
        _ = set_vertex(mesh, 1, 1, -1, 0)
        _ = set_triangle(mesh, 0, 0, 1, 2)
        state_set_int(1, mesh)
        state_set_int(0, 1)
    _ = set_vertex(state_get_int(1), 2, 0, 1 + 0.25*sin(time), 0)
```

Use `mesh_vertex_count` and `vertex_x`, `vertex_y`, `vertex_z` to read existing geometry. Editing one captured draw gives it a private copy so its siblings retain their shape. Flint recalculates area-weighted normals after changes to positions or triangle indices. Duplicate vertices along an edge for a sharp crease.

New meshes start opaque white. Use `set_color`, `set_surface(draw, roughness, metallic)` and `set_emission(draw, r, g, b)` from `flint.sketch.browser` to change their materials. To use the textured material from another draw, call `copy_material(draw, source_draw)`. This copies its current surface values and texture bindings. Supply texture coordinates with `set_uv(draw, vertex, u, v)` from `flint.sketch.browser_geometry`. Tint individual vertices with `set_vertex_color(draw, vertex, r, g, b, a)`. RGB is normalized sRGB and alpha defaults to 1. UV and color edits preserve the existing normals.

Mesh and light handles each have their own numbering. Store handles with `state_set_int` and read them with `state_get_int`. These signed 32-bit accessors share the 256 state slots with the float accessors. Remove a generated mesh with `remove_mesh(draw)` to release its GPU buffers. Other handles stay valid. Each exported page supports 4,096 live mutable meshes with a combined budget of 1,048,576 vertices and 1,048,576 triangles, including private copies. Creation returns −1 when the request exceeds a limit.

### Animate a point light

Import `add_point_light`, `set_point_light` and `remove_point_light` from `flint.sketch.browser_lights`. For example, `add_point_light(0, 2, 1, 1, 0.3, 0.05, 10, 8)` places a warm light at (0, 2, 1) with intensity 10 and radius 8 world units. Save the handle, then pass it as the first argument to `set_point_light` with a new position, linear RGB, intensity and radius. The same setter works on captured point lights in capture order. Remove a generated light to free its slot. The viewer supports up to 256 additional active lights within the browser’s texture-height limit. [Ember Bloom](../examples/sketches/ember_bloom/README.md)

To place a light under the pointer after orbiting or zooming, call `pointer_ray()` from `flint.sketch.browser_camera`. The optional ray contains the world-space origin and unit direction for the current camera. Its `intersect_y(height)` method returns an optional world position on a horizontal plane. Check for a hit before moving the light, including when the camera looks along the plane. [Ember Bloom callback](../examples/sketches/ember_bloom/behavior.mojo)

### Update a whole mesh attribute

Use `set_positions(draw, first_vertex, Span(xyz))` for packed Float32 XYZ triples. `set_uvs` accepts Float32 pairs, `set_vertex_colors` accepts sRGB RGBA8 bytes, and `set_triangles` accepts UInt32 index triples starting at the given triangle. A call copies the span immediately and returns a Bool. An invalid range, index or nonfinite coordinate leaves the destination untouched. Changes to the same attribute are combined for upload at the end of the callback. Ember Bloom sends each petal's new shape in one call. [Petal deformation](../examples/sketches/ember_bloom/behavior.mojo)

### Paint where the pointer hits

`pick_pointer()` from `flint.sketch.browser_pick` finds the nearest triangle on the current meshes. The optional hit provides the draw handle, triangle index, world position, distance and interpolated UVs when `has_uv` is true. Use `pick_ray(ray)` for your own world-space ray. Picks include edits from earlier in the same callback. Both sides of triangles participate, including transparent surfaces. Hit UVs precede the material's UV scale and wrapping.

Create a texture with `create_texture(width, height, argb)` from `flint.sketch.browser_textures`, then bind it with `set_albedo_texture(draw, texture)`. To paint an existing textured draw privately, use `clone_albedo_texture(draw)` once and save the returned handle. `set_texture_pixel`, `fill_texture_rect` and `write_texture_region` use packed `0xAARRGGBB` pixels with sRGB color channels. Rectangles must fit inside the texture. Changes to a shared texture appear on every bound draw. `remove_texture` releases the allocation. The viewer supports 256 writable textures, up to 16,777,216 texels in total and up to 4,096 texels per side within the device limit.

For a draw with unit UV scale, a brush can convert the hit to a texel like this:

```mojo
var hit = pick_pointer()
if hit and hit.value().draw == draw and hit.value().has_uv:
    var uv = hit.value().uv
    var w = texture_width(texture)
    var h = texture_height(texture)
    var x = min(w-1, max(0, Int(uv.x*w)))
    var y = min(h-1, max(0, Int(uv.y*h)))
    _ = set_texture_pixel(texture, x, y, 0xFFFFD168)
```

### Cast shadows from the sun

Call `set_sun_shadow(x, y, z, half_extent, strength)` from `flint.sketch.browser_lights` to enable a 1024 × 1024 directional shadow map. Center the light-space volume on the artwork and include the casting and receiving surfaces. A smaller extent gives finer shadow detail. A strength of zero turns shadows off. Moving meshes and alpha-cutout textures update the shadow during playback. Blended surfaces receive shadows and are omitted from the caster pass. Shadows affect direct sunlight. Point lights and material emission retain their own contributions.

Use `set_controls("Shift-drag to paint")` from `flint.sketch.browser` to show the sketch's interaction hint next to the camera controls. [Interactive gilding example](../examples/sketches/ember_bloom/README.md)

## Interact with a running sketch from the browser

```bash
bash tools/flint.sh sketch examples/sketches/painted_vessel.mojo --web-live
```

Open the loopback URL printed by the command and keep the terminal running. Drag to paint, or press F6 to open the native tweak panel. The browser forwards pointer, button, wheel and key events to the sketch. Flint runs the Mojo frame callback, renders with the host's available backend, and sends the finished pixels to the tab. Source and asset saves use the same hot reload as the windowed host. Add `--port 8080` for a fixed local address.

## Iterate and ship with assets

The live sketch host watches loose model and texture paths that the sketch opens. Saving an asset triggers a scene rebuild in the same host. The native project packager can also cook those files into the project archive. Use the same project-relative path through `stage.load_model` or `stage.load_texture` when running the unpacked project and its release bundle.

## Embed and remix a gallery sketch

Build the gallery with `bash examples/art_gallery/build.sh --hosted` and serve the output with `python3 -m http.server 8080 --directory build/art-gallery`. Open `http://localhost:8080/embed.html` to walk Sunset Farm and measure its ground profile. Each gallery card includes a source archive with the Mojo entry point, assets, browser controls and rebuild command.

The regular `--web` export produces a single offline HTML file. `--web-hosted` places content-addressed detail files in a sibling `.assets` directory. Deploy both together. The hosted first view contains the complete object list, preview textures and coarser meshes for eligible dense square heightfields. Once the viewer draws, it fetches the original meshes and textures. A hosted skinned character can start playing its clip while higher-resolution textures download. Sketches that clone original pixels keep full-resolution textures at startup. Sketches with guest imports keep the original mesh topology at startup.

The gallery includes the zero-dependency browser module `flint-viewer.mjs`, which provides both the `<flint-stage>` Custom Element and the `mountFlint(...)` API. Same-origin embeds connect synchronously; **cross-origin embeds** (GitHub Pages, blogs, Notion, itch.io) connect automatically over `MessageChannel` RPC v2 without requiring `SharedArrayBuffer` or COOP/COEP headers. Give the container a height (or set `aspect="16/9"`). Each mount has its own camera, overlay, and rendering context, and automatically pauses offscreen via `IntersectionObserver` when `pause-offscreen` is set.

```html
<script type="module" src="./flint-viewer.mjs"></script>
<flint-stage src="./group-controls.html" poster="./og-preview.png" aspect="16/9" remix pause-offscreen loading="lazy"></flint-stage>
```

Programmatic embedding with `mountFlint(...)` works across both same-origin and cross-origin iframes:

```js
import {mountFlint} from "./flint-viewer.mjs";

const exhibit = mountFlint(document.getElementById("exhibit"), "./group-controls.html");
await exhibit.ready;
const unsubscribe = exhibit.onPick(hit => {
  document.getElementById("selection").textContent = hit.names.join(" / ");
});
exhibit.setOpacity("Core", 0.65);
// When the exhibit is removed:
unsubscribe();
exhibit.dispose();
```

### Share `#remix=` states, `.flrp` V4 `#ghost=` replays, custom GLSL ES 3.00 shaders & `wasm32` AudioWorklet

- **Zero-backend `#remix=` & `#ghost=` URLs**: Click **Copy Remix Link** to encode the live camera orbit and F6 tweak values in `#remix=...`, or pass a unified `.flrp` V4 replay (`flint.assets.flrp_ghost` / `FlintReplayStream` / `RollbackSession.export_ghost_hash()`) in `#ghost=z.<token>` (<= 16 KB) to race a hologram ghost with shortest-arc yaw interpolation and live `deltaSec = ghostElapsed - playerElapsed` splits. Freestanding WASM sketches can record and sample ghosts directly via `flint_ghost_record` / `flint_ghost_sample`.
- **Native WebGL 2 Custom `SurfaceShader` Export**: `SurfaceShader.compile_glsl_es300(include_version_header=False)` emits the exact 22-field `FlintSurfaceIn` / 9-field `FlintSurfaceOut` + `u_flint_params[4]` ABI consumed by `tools/sketch_web.html`, automatically clearing `DOWNGRADE_CUSTOM_SHADER` in `.meta.json` and `sketch_web.py`.
- **Freestanding `wasm32` AudioWorklet**: Compile `src/flint/audio/wasm_worklet.mojo` to a ~31 KB zero-dependency `.wasm` synthesizer/QOA module via `python3 tools/sketch_wasm.py --mode audio-worklet "$(which mojo)" src/flint/audio/wasm_worklet.mojo build/audio_worklet.wasm`, and embed it with `tools/sketch_web.py --audio-wasm build/audio_worklet.wasm` (or `flint publish web --audio-wasm ...`).
- **One-Command Publishing**: Run `flint publish web --project .` to build hosted HTML, OpenGraph preview PNG (`og-preview.png`), `flint-viewer.mjs`, `<flint-stage>` `embed-snippet.html`, and `publish-manifest.json`.

The v1 module also exposes `find(name, index)`, `setVisible(name, visible)`, `setView(position, target, limits)`, `pickAt(u, v)`, and `resize(width, height)`. Screen coordinates use the unit square from the canvas’s top left. Pick results include the rendered handle, authored names, triangle, world point and distance. A mount fills its container by default. `resize` takes CSS pixels. A host can build selection tools from these calls without editing the sketch template.

In React, mount and dispose in an effect. The same cleanup handles development remounts.

```jsx
function Exhibit({source}) {
  const host = useRef(null);
  useEffect(() => {
    const viewer = mountFlint(host.current, source);
    viewer.ready.catch(error => {
      if (error.name !== "AbortError") console.error(error);
    });
    return () => viewer.dispose();
  }, [source]);
  return <div ref={host} style={{height:"60vh"}} />;
}
```

For a cross-section or robot sensor, call `await exhibit.raycastMeshBatch(meshName, rays, {backend:"cpu"})`. Each ray is `[x,y,z,dx,dy,dz]` in world space. The returned `distances` holds one world-space distance per ray and −1 for a miss. On a streamed terrain, the call waits for full detail and reports a download error if exact measurements are unavailable. CPU uses a cached triangle index for dense static meshes. Passing `"webgpu"` requests a compute pass on a secure origin. The result names the backend used and includes a fallback reason if GPU initialization or execution failed. The graphics canvas uses WebGL 2 in both modes.

### Capture a phone scan

Open **3D Scanner** from the gallery in your phone browser. Choose Object or Person, enter the subject’s height in centimetres, and take eight level views around the subject. Keep the distance constant and the subject still. For a person, you can capture all eight camera views first and review the outlines after the actor relaxes. The scanner saves the photos awaiting review in this browser. In Person mode, **Find person** estimates a silhouette on-device using the Full pose model. The outline can be brushed, traced or undone. For a person, leave space between the arms and torso and between the feet.

For a continuous capture, tap **Record a person** to open the guided camera or **Use a saved video** to import a clip. Frame the whole body and follow the lighting and tracking prompts. While recording, tap **Mark first side**, **Mark back** and **Mark other side** as you reach those positions. After recording, the video check lists sampled issues with time buttons for reviewing them. Imported clips are checked automatically. Start and finish at the front and select your walking direction. **Adjust turn timing** lets you mark the start, sides, back and finish when your pace changes. Flint estimates 16 views from those times, finds the person if enabled, and saves the selected frames on the device. Review the cutouts together, tap any angle to edit it, and choose **Use outlines and build**. Use **Save original video** before extraction to keep a recording made in the scanner.

**Body animation** uses that same video. Choose **During the walkaround** for small gestures with feet planted. Flint estimates camera rotation from the turn markers and keeps the character in place. For walking or a larger gesture, choose **After the walkaround**. Hold a scan pose for the circle, tap **Start acting** on returning to the front, and hold the phone still for the performance. For an existing clip, scrub to the end of the circle and tap **Start acting here**. The review shows the tracked duration. **Download animated GLB** includes the textured body, skeleton and acting clip. If tracking fails, the static scan is still available.

For an object with an underside or holes, add four photographed views from 45° above or below. Keep its front direction and midpoint fixed. In **Inspect and calibrate**, orange marks parts poorly seen in the input views. Tap a surface to choose an angle to repair. To set scale, enter a known distance in centimetres and tap both ends on the mesh. An object pivot becomes the GLB mesh origin. The hand grip is stored in node extras as `flintGrip`, a three-component position in metres relative to that origin.

Choose **Build 3D asset** and download the GLB. The file contains the static mesh in metres and its photo texture. Import it through Blender’s glTF importer or pass its path to Flint’s `stage.load_model`. The scanner estimates shape from silhouettes, so recesses and fine facial geometry need additional modeling. Choose **Play in Maroon’s Glade** to try the finished model in the game on this device. The scanner hands the file to the game locally. Processing and draft storage run in the browser.

### Record body acting on a phone

Open **Record acting** from the gallery or scanner. Mount the phone, choose the rear or selfie camera, and keep one actor’s whole body in view. **Record acting** starts a three- or ten-second countdown. **Finish take** opens the skeleton playback. **Choose video** processes a saved performance on the device. Each take covers up to 60 seconds. The browser fetches the pinned [MediaPipe Pose Landmarker runtime and model](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js) when starting capture.

**Body tracker** defaults to Automatic. It selects Lite for live recording and Full for saved video. You can select either model explicitly. Automatic retries with Lite if Full cannot initialize. The take summary and exported animation metadata identify the model used.

**Repair a section** shows time ranges with missing tracking. Set the start and end, record or import a replacement, then review the blended joins. Undo the repair to return to the previous take during that session. **Use Maroon** retargets the same motion to his original armature. The lower-foot lock, arm clearance and optional export height are applied to the downloaded clip. Disable the foot lock for jumping.

Before publishing a Blender scene, run `blender asset.blend --background --python-exit-code 1 --python tools/blender_preflight.py` from the Flint checkout. It reports the object and material for missing textures, large images, unusual scene units, generic clip names, and door pivots away from a hinge edge. Set an object's `flint_hinge_axis` custom property to the local width axis when its name does not identify it as a door.

On the result of a Person scan, **Animate this scan** opens Acting Capture with that character selected. This browser retains the transferred scan until another scan replaces it, you switch to the mannequin or another file, or you clear the scanner session. The latest usable motion take saves separately, including after a camera interruption. **Discard take** clears the saved motion. You can also download the animated mannequin or choose a previously downloaded Flint Person GLB. The automatic skin fit assumes a front-facing A-pose with separated limbs. Open the animated GLB in Blender to edit the skin weights or motion. In a Flint sketch, load and play the named clip:

```mojo
var hero = stage.load_model("assets/flint-acting.glb")
_ = stage.play_clip(hero, "Acting")
```

One camera estimates body joint rotations and movement across the image plane. Finger articulation, facial expressions, audio and forward travel are outside this mode. For long tracking gaps the exporter keeps the longest continuous section.

## Reviewing and rendering a Director camera shot

Save the scene as a GLB with named nodes and the camera move as a Studio v2 `.flseq`. A render job names those two files and can override a node's local translation. Keep the original job and save revisions as separate JSON files. File paths in a job resolve relative to the job itself.

Use `director.render_sequence` from Studio MCP with `job`, a new workspace-relative `output` directory, and a zero-based `frame` for a review PNG. Omit `frame` to render the complete shot. The call returns the artifact path and render receipt when finished. Studio jobs read embedded GLBs and assets inside the project workspace. On the CLI, `bash tools/flint.sh render-sequence JOB.json OUTPUT --sample 0 48 96` returns numbered PNGs for the specified frames. Omit `--sample` for the complete PNG sequence and H.264 preview. Install FFmpeg on PATH or set `FFMPEG` to its executable. Use `--frames-only` for an image sequence without an encoder.

Both paths sample the same Flint Director camera track in the native Stage3D renderer. Jobs support one active camera track, keyed entity transforms, named placements, mood, sun, HDR environment and exposure. Bind each active entity track to a distinct GLB node using its integer target ID, for example `"bindings": [{"target": 1, "node": "Raven"}]`. Each transform key sets the local translation and scale in `v` and optional Euler angles in degrees in `rot`. A static placement and an animated transform must address different nodes. The render runs in a separate process. Other live Studio scene edits must be saved into the job's inputs to appear in the render. The agent can compare two jobs at the same frame, then check the model from a second camera. See the [Alder Pass pilot](../examples/sketches/alder_pass/README.md).

## Review a shot in Studio

Open **Timeline → Review this shot** or run `bash tools/flint.sh art-review ui` from the project directory. The desk opens in a local browser. Choose a render job with an embedded GLB and a saved Director sequence, then choose a reference movie or still image. Checkpoints default to the first, middle and last frame. Alder Pass also has a production review at frames **0, 106 and 215**.

Pin the settings and render the checkpoints. Drag the frame control to scrub both images in shot time, and the comparison wipe to inspect their edges. A shorter movie holds its last frame. The Alder depth finish uses the sequence frame rate and baked scene transforms. Choose the native finish for animated Director bindings.

**Approve proof** records the reviewed input and tool hashes. **Render full take** checks the approval, renders from frame zero in sequence order and encodes an MP4. The full-take scrubber shows the finished frame and its matched reference. Camera, reference, resolution and Alder village placement stay pinned across revisions. Starting another pin set requires the replace-pins control. Revising the finish clears approval and lets you compare against the previous approved checkpoints where frame numbers overlap.

The desk saves project state in `build/art-review/session.json`. Native frames, finished frames and decoded references have independent checksum manifests. A grade-only change can reuse identical native captures. The master has a separate native history from the checkpoint run. After an interruption, run the action again to reuse completed stages. The CLI requires FFmpeg with libx264 on PATH, via `FFMPEG` or via `build/art-tools/ffmpeg`. The native workers build on first use.

```bash
bash tools/flint.sh art-review pin examples/sketches/alder_pass/natural-light.json /path/to/reference.mp4 --look natural --frames 0 106 215
bash tools/flint.sh art-review proof
bash tools/flint.sh art-review approve <reviewed-proof-id>
bash tools/flint.sh art-review render <reviewed-proof-id>
```

**Terrain & materials** previews ridge, valley width, canopy, mist and moss changes under a saved Alder camera. The seed controls the moss colony pattern. Choose a layer to inspect the mask. **Use in pinned shot** creates a new editable GLB and job for the natural-light take. Rendering checkpoints updates its review. The Fern Exchange material control produces a fixed-light conservatory preview, oxidation mask, albedo and ORM maps. Reopen a saved variation from the selector or use its saved recipe with `python3 tools/art_landscape.py --help`.

**Timeline → Check animated contact** opens the desk's exported-scene picker. Enter the path to a Flint interactive HTML export and an optional preset. In the viewer, select two rigid attachment points, mark seated intervals and jump to the worst frame. The Fern Exchange export includes the `junction-probe` preset. For a Director job, supply a project-specific contact check in Shot settings or pass `--contact spec.json` to `art-review pin`. Local points are in metres, frame ranges are inclusive and tolerance is in millimetres. The native check evaluates the bound scene and sequencer and records the sampled gaps. Alder Pass runs its trail-rock clearance check.

**Inspector → Edit this part** opens named placement, pattern, part and material edits for a selected Flint model instance. Preview the affected placements and both proof images before applying. Studio undo, redo and scene saving use the existing model transaction.

**Welcome → Repaint a miniature car** starts the first art exercise. Click the car to change its paint and use F6 to control the turntable. The same exercise runs with `bash tools/flint.sh first-art-edit`.
