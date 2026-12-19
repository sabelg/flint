"""R4 + R6 Web-Hosted Parity Sketch (`SurfaceShader` WPO + `ImageEffect` + `DroneSplinePath` + Water + Bloom + `3DGS`)."""
from flint.camera.spline_sequencer import DroneKeyframe, DroneSplinePath
from flint.core.math import Vec3
from flint.core.serial import BlobWriter
from flint.procedural.shapes import box, sphere
from flint.render.aaa_3dgs import parse_3dgs_splat
from flint.render.shader_dsl import GpuVec3, ShaderDsl, clamp_f, sin_f, smoothstep
from flint.render.sketch_effects import ImageEffectInputs
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.sketch import Stage3D, StageMaterial


def _wave_wpo_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var amp = dsl.param_float("wave_amp", Float32(0.14), Float32(0.0), Float32(0.5))
    var tint = dsl.param_color("wave_tint", Vec3(0.22, 0.72, 0.96))
    var phase = inp.world_pos.x() * Float32(2.2) + inp.time * Float32(2.4)
    var disp = sin_f(phase) * amp
    var wpo = dsl.vec3(dsl.f32(0.0), disp, dsl.f32(0.0))
    var band = smoothstep(dsl, Float32(-1.0), Float32(1.0), sin_f(phase))
    var col = tint * (Float32(0.65) + band * Float32(0.45))
    return SurfaceShaderOutputs(
        base_color=col,
        roughness=dsl.f32(0.24),
        emissive=tint * (band * Float32(0.45)),
        world_pos_offset=wpo,
    )


def _copper_pulse_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var speed = dsl.param_float("pulse_speed", Float32(2.0), Float32(0.2), Float32(8.0))
    var em_tint = dsl.param_color("emissive_tint", Vec3(1.0, 0.50, 0.14))
    var pulse = Float32(0.5) + Float32(0.5) * sin_f(inp.time * speed + inp.uv.x() * Float32(6.28))
    return SurfaceShaderOutputs(
        base_color=dsl.vec3_const(0.82, 0.45, 0.24),
        roughness=dsl.f32(0.20),
        metallic=dsl.f32(0.88),
        emissive=em_tint * (Float32(0.8) + pulse * Float32(1.8)),
    )


def _warm_grade_effect(mut dsl: ShaderDsl, inp: ImageEffectInputs) -> GpuVec3:
    var dx = inp.uv.x() - Float32(0.5)
    var dy = inp.uv.y() - Float32(0.5)
    var r2 = dx * dx + dy * dy
    var vig = clamp_f(dsl.f32(1.0) - r2 * Float32(0.45), Float32(0.45), Float32(1.0))
    var tint = dsl.vec3_const(1.04, 1.01, 0.96)
    return GpuVec3(
        inp.color.x() * tint.x() * vig,
        inp.color.y() * tint.y() * vig,
        inp.color.z() * tint.z() * vig,
    )


def _make_demo_splat_bytes() -> List[UInt8]:
    var w = BlobWriter()
    var positions = [
        Vec3(-0.8, 1.1, 0.6),
        Vec3(0.0, 1.4, 0.4),
        Vec3(0.8, 1.1, 0.6),
        Vec3(-0.4, 1.8, -0.2),
        Vec3(0.4, 1.8, -0.2),
        Vec3(0.0, 2.2, 0.0),
    ]
    for i in range(len(positions)):
        var p = positions[i]
        w.f32(p.x)
        w.f32(p.y)
        w.f32(p.z)
        w.f32(Float32(0.28))
        w.f32(Float32(0.28))
        w.f32(Float32(0.28))
        var r = UInt8(240 if (i % 2 == 0) else 60)
        var g = UInt8(120 if (i % 3 == 0) else 200)
        var b = UInt8(80 if (i % 2 == 0) else 245)
        w.u8(r)
        w.u8(g)
        w.u8(b)
        w.u8(UInt8(230))
        w.u8(UInt8(255))
        w.u8(UInt8(128))
        w.u8(UInt8(128))
        w.u8(UInt8(128))
    return w.data.copy()


def main():
    var stage = Stage3D("Flint R4+R6 Parity Showcase", mood="golden_hour")

    var wave_mat = StageMaterial.surface_shader(SurfaceShader("wave_wpo_surface", _wave_wpo_eval))
    var copper_mat = StageMaterial.surface_shader(SurfaceShader("copper_pulse_surface", _copper_pulse_eval))
    var plinth_mat = StageMaterial.pbr(Vec3(0.32, 0.34, 0.38), roughness=0.55, metallic=0.1)

    _ = stage.add(box(6.0, 0.4, 4.0, bevel=0.05), plinth_mat, pos=Vec3(0.0, 0.1, 0.0), name="plinth")
    _ = stage.add(box(2.2, 1.4, 1.2, bevel=0.06, smooth=True), wave_mat, pos=Vec3(-1.4, 1.1, 0.0), name="wpo_block")
    _ = stage.add(sphere(0.85, segs=28), copper_mat, pos=Vec3(1.5, 1.2, 0.0), name="copper_orb")

    stage.water_plane(y=-0.15, wave_scale=0.65, foam=0.28)
    _ = stage.set_bloom(Float32(0.85), threshold=Float32(0.72))
    _ = stage.add_image_effect(_warm_grade_effect)

    var spline = DroneSplinePath("r4_parity_flyover")
    spline.keyframes.append(DroneKeyframe(0.0, Vec3(0.0, 2.2, 6.8), Vec3(0.0, 1.1, 0.0), 0.0, 52.0))
    spline.keyframes.append(DroneKeyframe(2.5, Vec3(4.2, 2.8, 5.2), Vec3(0.0, 1.1, 0.0), -4.0, 50.0))
    spline.keyframes.append(DroneKeyframe(5.0, Vec3(-3.8, 3.1, 5.4), Vec3(0.0, 1.1, 0.0), 4.0, 54.0))
    spline.keyframes.append(DroneKeyframe(8.0, Vec3(0.0, 2.2, 6.8), Vec3(0.0, 1.1, 0.0), 0.0, 52.0))
    _ = stage.set_camera_spline(spline, duration_s=Float32(8.0), loop=True)

    var splat_bytes = _make_demo_splat_bytes()
    var splats = parse_3dgs_splat(splat_bytes)
    _ = stage.add_gaussian_splats(splats)

    stage.sun(azimuth_deg=36.0, elevation_deg=26.0)
    stage.set_camera(Vec3(0.0, 2.2, 6.8), Vec3(0.0, 1.1, 0.0), fov_deg=52.0)
    stage.run()
