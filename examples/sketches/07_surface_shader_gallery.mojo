"""Showpiece 07: SurfaceShader gallery demonstrating all inputs, shader_dsl math & live hot-swap."""
from flint.core.math import Vec2, Vec3
from flint.procedural.shapes import cylinder, disc, lathe, sphere, torus_knot, tube, twist, box
from flint.procedural.textures import mat_clay, mat_clearcoat
from flint.render.shader_dsl import (
    ShaderDsl, cosine_palette, fbm, fresnel, noise3d, smoothstep, triplanar, voronoi,
)
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.sketch import Stage3D, StageMaterial


def _strata_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var tp = triplanar(dsl, inp.world_pos, inp.normal, Float32(1.8))
    var f = fbm(dsl, inp.world_pos * Float32(2.2), octaves=4)
    var n = noise3d(dsl, inp.local_pos * Float32(4.5))
    var band = smoothstep(dsl, Float32(-0.35), Float32(0.45), tp + f * Float32(0.6) + n * Float32(0.2))
    var col = cosine_palette(
        dsl, band, dsl.vec3_const(0.46, 0.42, 0.38), dsl.vec3_const(0.32, 0.26, 0.20),
        dsl.vec3_const(1.0, 1.0, 1.0), dsl.vec3_const(0.0, 0.12, 0.25),
    )
    return SurfaceShaderOutputs(base_color=col, roughness=dsl.f32(0.42) + band * Float32(0.35))


def _aurora_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var cell = voronoi(dsl, inp.local_pos * Float32(2.4) + dsl.vec3(dsl.f32(0.0), inp.time * Float32(0.3), dsl.f32(0.0)))
    var rim = fresnel(dsl, inp.normal, inp.view_dir, Float32(3.2))
    var t = smoothstep(dsl, Float32(0.15), Float32(0.85), cell * Float32(0.75) + rim * Float32(0.45))
    var col = cosine_palette(
        dsl, t + inp.uv.x() * Float32(0.3) + inp.time * Float32(0.15),
        dsl.vec3_const(0.45, 0.50, 0.58), dsl.vec3_const(0.45, 0.42, 0.45),
        dsl.vec3_const(1.0, 1.0, 1.0), dsl.vec3_const(0.00, 0.25, 0.55),
    )
    return SurfaceShaderOutputs(base_color=col, roughness=dsl.f32(0.16), emissive=col * (rim * Float32(1.6)))


def _aurora_alt_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var cell = voronoi(dsl, inp.local_pos * Float32(3.0) - dsl.vec3(dsl.f32(0.0), inp.time * Float32(0.4), dsl.f32(0.0)))
    var rim = fresnel(dsl, inp.normal, inp.view_dir, Float32(2.4))
    var col = cosine_palette(
        dsl, cell + inp.time * Float32(0.22),
        dsl.vec3_const(0.55, 0.35, 0.25), dsl.vec3_const(0.45, 0.35, 0.20),
        dsl.vec3_const(1.0, 1.0, 1.0), dsl.vec3_const(0.05, 0.15, 0.35),
    )
    return SurfaceShaderOutputs(base_color=col, roughness=dsl.f32(0.14), emissive=col * (rim * Float32(2.2)))


def _copper_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var cell = voronoi(dsl, inp.uv * Float32(8.0))
    var f = fbm(dsl, inp.world_pos * Float32(3.2), octaves=3)
    var glow = smoothstep(dsl, Float32(0.30), Float32(0.06), cell + f * Float32(0.12))
    var base = dsl.vec3_const(0.78, 0.42, 0.24) * (Float32(0.8) + f * Float32(0.2))
    return SurfaceShaderOutputs(
        base_color=base, roughness=dsl.f32(0.22), metallic=dsl.f32(0.86),
        emissive=dsl.vec3_const(1.0, 0.44, 0.10) * (glow * Float32(3.2)), clearcoat=dsl.f32(0.9),
    )


def _on_frame(mut stage: Stage3D, _dt: Float32):
    if stage.tweak_fired("shader.swap_aurora"):
        var alt = stage.tweak_on("shader.alt_aurora")
        _ = stage.tweak_set("shader.alt_aurora", Float32(0.0) if alt else Float32(1.0))
        if not alt:
            _ = stage.hotswap_surface_shader("aurora_field", SurfaceShader("aurora_field", _aurora_alt_eval))
        else:
            _ = stage.hotswap_surface_shader("aurora_field", SurfaceShader("aurora_field", _aurora_eval))


def main():
    var stage = Stage3D("Flint Sketch 07 - SurfaceShader Gallery", mood="void_gallery")
    var floor_mat = mat_clay(Vec3(0.10, 0.11, 0.14), roughness=0.78)
    var plinth_mat = mat_clay(Vec3(0.18, 0.19, 0.22), roughness=0.55)
    var accent_mat = mat_clearcoat(Vec3(0.14, 0.42, 0.90), roughness=0.22, clearcoat=1.0)
    var strata_mat = StageMaterial.surface_shader(SurfaceShader("triplanar_strata", _strata_eval))
    var aurora_mat = StageMaterial.surface_shader(SurfaceShader("aurora_field", _aurora_eval))
    var copper_mat = StageMaterial.surface_shader(SurfaceShader("molten_copper", _copper_eval))

    _ = stage.add(disc(7.5, segs=48), floor_mat)
    var plinth = cylinder(0.76, 0.84, 0.72, segs=32)
    for px in [Float32(-2.4), Float32(0.0), Float32(2.4)]:
        _ = stage.add(plinth, plinth_mat, pos=Vec3(px, 0.36, 0.0))

    _ = stage.add(twist(box(0.82, 1.90, 0.82, bevel=0.06, smooth=True), 1.35), strata_mat, pos=Vec3(-2.4, 1.68, 0.0))
    _ = stage.add(torus_knot(2, 3, major_r=0.70, minor_r=0.17, segs=96, sides=14), aurora_mat, pos=Vec3(0.0, 1.72, 0.0))
    var vase_prof: List[Vec2] = [Vec2(0.0, 0.0), Vec2(0.44, 0.0), Vec2(0.24, 0.52), Vec2(0.54, 1.15), Vec2(0.36, 1.65), Vec2(0.0, 1.70)]
    _ = stage.add(lathe(vase_prof, segs=32), copper_mat, pos=Vec3(2.4, 0.72, 0.0))
    var arc_pts: List[Vec3] = [Vec3(-0.75, 1.2, 0.3), Vec3(0.0, 1.75, -0.65), Vec3(0.75, 2.2, 0.3), Vec3(0.0, 2.45, 0.65)]
    _ = stage.add(tube(arc_pts, radius=0.045, segs=24, sides=10), accent_mat, pos=Vec3(2.4, 0.0, 0.0))
    _ = stage.add(sphere(0.22, segs=24), accent_mat, pos=Vec3(-1.2, 0.22, 1.4))
    _ = stage.add(sphere(0.22, segs=24), accent_mat, pos=Vec3(1.2, 0.22, 1.4))

    stage.sun(azimuth_deg=35.0, elevation_deg=42.0)
    _ = stage.spot_light(Vec3(-3.5, 5.2, 4.0), Vec3(0.0, 1.4, 0.0), Vec3(0.85, 0.92, 1.0), intensity=26.0, radius=16.0)
    _ = stage.point_light(Vec3(2.8, 3.2, 3.2), Vec3(1.0, 0.82, 0.65), intensity=16.0, radius=12.0)
    _ = stage.tweak_toggle("shader.alt_aurora", False)
    _ = stage.tweak_action("shader.swap_aurora")
    stage.on_frame(_on_frame)
    stage.set_camera(Vec3(0.0, 2.55, 7.6), Vec3(0.0, 1.35, 0.0), fov_deg=48.0)
    stage.run()
