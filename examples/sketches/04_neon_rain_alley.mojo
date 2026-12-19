"""Showpiece 04: Rain-slicked neon cyberpunk alley with animated SurfaceShader holo-totem."""
from flint.core.math import Vec3
from flint.procedural.shapes import box, cylinder, grid, torus
from flint.procedural.textures import (
    TexCanvas, bake_pbr_maps, mat_emissive, mat_glass, mat_pbr,
)
from flint.render.shader_dsl import ShaderDsl, cosine_palette, fresnel, sin_f, smoothstep
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.sketch import Stage3D, StageMaterial


def _holo_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var wave = smoothstep(dsl, Float32(-0.4), Float32(0.4), sin_f(inp.uv.y() * Float32(28.0) - inp.time * Float32(3.5)))
    var rim = fresnel(dsl, inp.normal, inp.view_dir, Float32(2.6))
    var col = cosine_palette(
        dsl, inp.uv.y() + inp.time * Float32(0.18),
        dsl.vec3_const(0.45, 0.45, 0.55), dsl.vec3_const(0.45, 0.45, 0.45),
        dsl.vec3_const(1.0, 1.0, 1.0), dsl.vec3_const(0.05, 0.35, 0.72),
    )
    var em = col * (Float32(1.4) + wave * Float32(2.2) + rim * Float32(2.4))
    return SurfaceShaderOutputs(base_color=col, roughness=dsl.f32(0.16), metallic=dsl.f32(0.25), emissive=em)


def _on_frame(mut stage: Stage3D, _dt: Float32):
    var intensity = stage.tweak_get("neon.intensity") * Float32(2.2)
    _ = stage.set_light(stage.find("cyan light"), Vec3(0.12, 0.92, 1.0), intensity)
    _ = stage.set_light(stage.find("magenta light"), Vec3(1.0, 0.18, 0.68), intensity)


def main():
    var stage = Stage3D("Flint Sketch 04 - Neon Rain Alley", mood="neon_rain")
    var road_c = TexCanvas(256, 256)
    road_c.marble(scale=4.2, octaves=4, seed=19, color_base=0xFF1A1E28, color_vein=0xFF2E384A)
    road_c.fill_rect(120, 0, 16, 256, 0xFFE6A82E)
    var road_b = bake_pbr_maps(road_c, strength=1.5, roughness_base=0.14, roughness_range=0.16, metallic=0.05)
    var road_mat = mat_pbr(Vec3(0.85, 0.88, 0.94), roughness=0.15, metallic=0.05, albedo_tex=road_c.upload(stage), normal_tex=road_b.normal.upload(stage), rough_tex=road_b.roughness.upload(stage))

    var brick_c = TexCanvas(256, 256)
    brick_c.brick(rows=8, cols=4, mortar=0.08, brick_color=0xFF3E4456, mortar_color=0xFF1A1D26)
    brick_c.stroke_line(0, 64, 255, 64, color=0xFF202532, thickness=4)
    var brick_b = bake_pbr_maps(brick_c, strength=2.6, roughness_base=0.58, roughness_range=0.22, metallic=0.0)
    var wall_mat = mat_pbr(Vec3(0.85, 0.88, 0.94), roughness=0.60, metallic=0.0, albedo_tex=brick_c.upload(stage), normal_tex=brick_b.normal.upload(stage), rough_tex=brick_b.roughness.upload(stage))

    var chrome = mat_pbr(Vec3(0.82, 0.86, 0.92), roughness=0.18, metallic=0.94)
    var glass = mat_glass(Vec3(0.65, 0.90, 1.0), roughness=0.18, ior=1.52, thickness=0.25)
    var cyan = mat_emissive(Vec3(0.10, 0.92, 1.0), intensity=10.0)
    var magenta = mat_emissive(Vec3(1.0, 0.16, 0.68), intensity=10.0)
    var amber = mat_emissive(Vec3(1.0, 0.58, 0.12), intensity=9.0)
    var holo = StageMaterial.surface_shader(SurfaceShader("holo_totem", _holo_eval))

    _ = stage.add(grid(16.0, 22.0, nx=24, nz=24), road_mat)
    for side in [Float32(-4.4), Float32(4.4)]:
        _ = stage.add(box(2.6, 7.6, 18.0, bevel=0.05), wall_mat, pos=Vec3(side, 3.8, -1.0))
        _ = stage.add(box(0.18, 2.8, 5.4), glass, pos=Vec3(side * Float32(0.68), 1.6, 0.5))
    for z in [Float32(-5.5), Float32(-1.5), Float32(2.5)]:
        _ = stage.add(cylinder(0.18, 0.22, 6.4, segs=20), chrome, pos=Vec3(-2.95, 3.2, z))
        _ = stage.add(cylinder(0.18, 0.22, 6.4, segs=20), chrome, pos=Vec3(2.95, 3.2, z))

    _ = stage.add(box(1.5, 0.45, 1.5, bevel=0.04), chrome, pos=Vec3(0.0, 0.22, -0.6))
    _ = stage.add(cylinder(0.38, 0.46, 2.2, segs=32), holo, pos=Vec3(0.0, 1.55, -0.6))
    _ = stage.add(torus(0.92, 0.07, segs=40, sides=16), cyan, pos=Vec3(0.0, 2.8, -0.6), rot_deg=Vec3(72.0, 0.0, 0.0))
    _ = stage.add(box(0.22, 2.4, 0.36), cyan, pos=Vec3(-2.75, 3.6, -1.2))
    _ = stage.add(box(0.22, 2.4, 0.36), magenta, pos=Vec3(2.75, 3.6, -1.2))
    _ = stage.add(box(4.8, 0.24, 0.24), amber, pos=Vec3(0.0, 4.9, -4.5))
    _ = stage.add(torus(1.15, 0.08, segs=40, sides=14), magenta, pos=Vec3(0.0, 4.9, -4.5), rot_deg=Vec3(90.0, 0.0, 0.0))

    var cyan_light = stage.point_light(Vec3(-2.2, 3.2, -1.0), Vec3(0.12, 0.92, 1.0), intensity=22.0, radius=11.0)
    var pink_light = stage.point_light(Vec3(2.2, 3.2, -1.0), Vec3(1.0, 0.18, 0.68), intensity=22.0, radius=11.0)
    _ = stage.set_name(cyan_light, "cyan light")
    _ = stage.set_name(pink_light, "magenta light")
    _ = stage.point_light(Vec3(0.0, 4.5, -4.2), Vec3(1.0, 0.60, 0.16), intensity=20.0, radius=12.0)
    _ = stage.spot_light(Vec3(0.0, 6.8, 3.2), Vec3(0.0, 0.8, -0.8), Vec3(0.75, 0.86, 1.0), intensity=28.0, radius=16.0)
    _ = stage.particles("sparks", pos=Vec3(0.0, 2.4, -0.6), rate=18.0, scale=0.8)
    _ = stage.tweak_number("neon.intensity", 10.0, 1.0, 20.0, 0.5)
    stage.on_frame(_on_frame)
    stage.set_camera(Vec3(0.35, 2.15, 8.6), Vec3(0.0, 2.1, -1.6), fov_deg=54.0)
    stage.run()
