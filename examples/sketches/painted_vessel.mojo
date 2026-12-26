"""Drag on the turning vessel to paint its glaze. F6 controls ink and turntable speed."""
from std.math import sin
from flint.core.math import Vec2, Vec3
from flint.procedural.shapes import cylinder, lathe
from flint.procedural.textures import TexCanvas, mat_pbr
from flint.sketch import Stage3D

comptime W = 512
comptime H = 256


def paint(mut stage: Stage3D, dt: Float32):
    var vessel = stage.find("vessel")
    var angle = stage.state_get("angle") + dt * stage.tweak_get("turntable")
    stage.state_set("angle", angle)
    stage.set_rot(vessel, Vec3(0, angle, 0))
    if not stage.pointer_down():
        return
    var hit = stage.pick(stage.pointer_x(), stage.pointer_y())
    if not hit.has_uv or hit.handle != vessel:
        return
    var ink = UInt32(0xFF154D59)
    if stage.tweak_get_int("ink") == 1:
        ink = 0xFFCB6035
    elif stage.tweak_get_int("ink") == 2:
        ink = 0xFFEFE2BF
    var brush = TexCanvas(5, 5, ink)
    var x = max(0, min(W-brush.width, Int(hit.uv.x * W) - 2))
    var y = max(0, min(H-brush.height, Int(hit.uv.y * H) - 2))
    _ = stage.paint_region("glaze", x, y, brush)


def main():
    var stage = Stage3D("Painted Vessel", width=800, height=640, mood="overcast_studio")
    var glaze = TexCanvas(W, H, 0xFFEFE2BF)
    for y in [5, 12, 193, 205, 212, 246]:
        glaze.fill_rect(0, y, W, 3, 0xFF154D59)
    for row in range(3):
        var center = 92 + row*16
        for x in range(0, W, 2):
            var y = center + Int(10*sin(Float32(x)*0.09817477 + Float32(row)*0.88))
            var next_y = center + Int(10*sin(Float32(x+2)*0.09817477 + Float32(row)*0.88))
            glaze.stroke_line(x, y, x+2, next_y, 0xFF226774, width=3)
    for x in range(0, W, 16):
        glaze.fill_circle(x, 149, 2, 0xFFBA5C3C)
    var slot = stage.create_paint_texture("glaze", glaze)
    if slot < 0:
        print("Interactive glaze painting requires Vulkan.")
    var clay = mat_pbr(Vec3(0.97, 0.94, 0.86), roughness=0.28, clearcoat=0.42, albedo_tex=slot)
    clay.asset.emissive = Vec3(0.21, 0.19, 0.15)
    var profile: List[Vec2] = [Vec2(0,-1), Vec2(0.52,-1), Vec2(0.56,-0.94), Vec2(0.49,-0.83),
        Vec2(0.77,-0.52), Vec2(0.95,-0.12), Vec2(0.96,0.21), Vec2(0.83,0.49),
        Vec2(0.56,0.73), Vec2(0.47,0.86), Vec2(0.52,0.98), Vec2(0.47,1), Vec2(0.43,0.89)]
    _ = stage.add(lathe(profile, segs=96), clay, name="vessel")
    _ = stage.add(cylinder(1.08, 1.12, 0.14, segs=96), mat_pbr(Vec3(0.22,0.15,0.11)), pos=Vec3(0,-1.07,0))
    stage.set_background(Vec3(0.060, 0.098, 0.111))
    stage.set_exposure(1.4)
    _ = stage.point_light(Vec3(-2.6,3.4,3.0), Vec3(1,0.90,0.75), intensity=42, radius=9)
    _ = stage.point_light(Vec3(2.4,1.0,-2.2), Vec3(0.61,0.9,1), intensity=19, radius=6)
    _ = stage.tweak_choice("ink", ["Lagoon", "Vermilion", "Porcelain"])
    _ = stage.tweak_number("turntable", 12, 0, 45, 1)
    stage.set_camera(Vec3(0, 0.55, 4.3), Vec3(), 38)
    stage.on_frame(paint)
    stage.run()
