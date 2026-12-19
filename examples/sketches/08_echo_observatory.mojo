"""Echo Observatory. An orbiting sculpture seen from the floor and through a second camera."""
from std.math import sin
from flint.core.math import Vec3
from flint.procedural.shapes import box, sphere, torus
from flint.procedural.textures import mat_emissive, mat_pbr
from flint.render.shader_dsl import GpuVec3, ShaderDsl, exp2_f, max_f, sin_f
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.sketch import ImageEffectInputs, Stage3D, StageCamera, StageMaterial


def enamel(mut d: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var band = sin_f(inp.local_pos.y() * 26 + inp.time * inp.values.x()) * 0.28 + 0.72
    return SurfaceShaderOutputs(base_color=inp.color * band, emissive=inp.color * (band * 0.75),
                                roughness=d.f32(0.25), metallic=d.f32(0.3))


def monitor(mut d: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    return SurfaceShaderOutputs(base_color=d.vec3_const(0, 0, 0), emissive=inp.sample_texture(inp.uv, d.f32(0)))


def phosphor(mut d: ShaderDsl, p: ImageEffectInputs) -> GpuVec3:
    var decay = exp2_f(p.dt * -9.0)
    var echo = p.previous * decay
    return d.vec3(max_f(p.color.x(), echo.x()), max_f(p.color.y(), echo.y()), max_f(p.color.z(), echo.z()))


def grade(mut d: ShaderDsl, p: ImageEffectInputs) -> GpuVec3:
    return d.vec3(p.color.x() * 0.97, p.color.y(), p.color.z() * 0.98)


def animate(mut stage: Stage3D, dt: Float32):
    var t = stage.state_get("orbit") + dt
    stage.state_set("orbit", t)
    stage.set_rot(stage.find("orrery"), Vec3(14 * sin(t * 0.7), t * 55, 12 * sin(t * 1.17)))
    var warm = stage.tweak_get("copper")
    _ = stage.set_shader_parameters(Int(stage.state_get("enamel")), Vec3(0.15 + warm * 0.85, 0.62, 1.0 - 0.83 * warm), Vec3(3, 0, 0))


def main():
    var stage = Stage3D("Echo Observatory", width=720, height=480, mood="void_gallery")
    stage.set_background(Vec3(0.009, 0.018, 0.028))
    stage.set_camera(Vec3(0.0, 1.75, -6.4), Vec3(0, 1.13, 0), 38)
    var graphite = mat_pbr(Vec3(0.025, 0.05, 0.07), roughness=0.36, metallic=0.6)
    var stone = mat_pbr(Vec3(0.09, 0.14, 0.17), roughness=0.55)
    _ = stage.add(box(12, 0.16, 7), stone, pos=Vec3(0, -0.14, 0))
    _ = stage.add(box(1.0, 0.28, 0.85, bevel=0.045), graphite, pos=Vec3(-1.25, 0.1, 0))
    var hub = stage.group("orrery", pos=Vec3(-1.25, 1.14, 0.0))
    var copper = mat_emissive(Vec3(1.0, 0.43, 0.19), intensity=1.2)
    _ = stage.add(torus(0.91, 0.028, segs=80, sides=10), copper, parent=hub, rot_deg=Vec3(22, 38, 58))
    _ = stage.add(torus(0.76, 0.022, segs=80, sides=10), copper, parent=hub, rot_deg=Vec3(58, 12, -24))
    _ = stage.add(sphere(0.12), copper, parent=hub, pos=Vec3(0.76, 0.15, -0.1))
    var blue = StageMaterial.surface_shader(SurfaceShader("enamel", enamel), color=Vec3(0.15, 0.62, 1.0), values=Vec3(3, 0, 0))
    stage.state_set("enamel", Float32(stage.register_material(blue)))
    _ = stage.add(sphere(0.52, segs=40), blue, parent=hub)
    _ = stage.add(box(2.54, 1.76, 0.15, bevel=0.065), graphite, pos=Vec3(1.25, 1.09, 0.24))
    _ = stage.add(box(1.2, 0.26, 0.45), graphite, pos=Vec3(1.25, 0.07, 0.26))
    var feed = stage.camera_texture(StageCamera(Vec3(-3.2, 3.1, -2.2), Vec3(-1.25, 1.14, 0), 34), 320, 224)
    if feed >= 0:
        var screen = StageMaterial.surface_shader(SurfaceShader("monitor", monitor), texture=feed)
        _ = stage.add(box(2.36, 1.58, 0.018), screen, pos=Vec3(1.25, 1.09, 0.146))
    _ = stage.add_image_effect(grade)
    _ = stage.add_image_effect(phosphor)
    stage.sun(azimuth_deg=145, elevation_deg=60, intensity=2.0)
    _ = stage.tweak_number("copper", 0.0, 0, 1, 0.01)
    stage.on_frame(animate)
    stage.run()
