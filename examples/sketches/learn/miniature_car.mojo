"""Click the car to change its paint. Use the F6 turntable control to rotate it."""
from flint.core.math import Vec3
from flint.procedural.shapes import box, cylinder
from flint.procedural.textures import mat_emissive, mat_pbr
from flint.sketch import Stage3D
from paint import paint


def animate(mut stage: Stage3D, dt: Float32):
    var car = stage.find("car")
    var body = stage.find("body")
    var angle = stage.state_get("angle") + dt * stage.tweak_get("turntable")
    stage.state_set("angle", angle)
    stage.set_rot(car, Vec3(0, angle, 0))
    if stage.pointer_clicked():
        var hit = stage.pick(stage.pointer_x(), stage.pointer_y())
        if hit.hit() and stage.parent_of(hit.handle) == car:
            var blue = stage.state_get("blue") == 0
            stage.state_set("blue", Float32(1.0) if blue else Float32(0.0))
            _ = stage.set_material(body, paint(blue))
            _ = stage.set_material(stage.find("roof"), paint(blue))


def main():
    var stage = Stage3D("Miniature car", mood="overcast_studio")
    stage.set_background(Vec3(0.16, 0.22, 0.30))
    stage.set_exposure(1.45)
    _ = stage.point_light(Vec3(2, 4, 2), Vec3(1, 0.90, 0.76), intensity=24)
    var plinth = mat_pbr(Vec3(0.53, 0.62, 0.69), roughness=0.8)
    _ = stage.add(cylinder(1.9, 2.0, 0.12, segs=48), plinth, pos=Vec3(0, -0.06, 0))
    var car = stage.group("car")
    var enamel = paint(stage.state_get("blue") != 0)
    _ = stage.add(box(2.8, 0.5, 1.25, bevel=0.12), enamel, pos=Vec3(0, 0.6, 0), parent=car, name="body")
    _ = stage.add(box(1.25, 0.5, 1.05, bevel=0.11), enamel, pos=Vec3(-0.14, 1.03, 0), parent=car, name="roof")
    var windows = mat_pbr(Vec3(0.16, 0.45, 0.60), roughness=0.18, metallic=0.5)
    _ = stage.add(box(1.27, 0.27, 1.07, bevel=0.06), windows, pos=Vec3(-0.14, 1.05, 0), parent=car)
    var lamp = mat_emissive(Vec3(1, 0.75, 0.35), intensity=2.5)
    for z in [Float32(-0.41), Float32(0.41)]:
        _ = stage.add(box(0.06, 0.14, 0.25, bevel=0.03), lamp, pos=Vec3(1.4, 0.64, z), parent=car)
    var hub = cylinder(0.17, 0.17, 0.23, segs=16)
    var metal = mat_pbr(Vec3(0.75, 0.78, 0.82), roughness=0.35, metallic=0.3)
    var tire = cylinder(0.34, 0.34, 0.20, segs=20)
    var rubber = mat_pbr(Vec3(0.035, 0.04, 0.045), roughness=0.86)
    for x in [Float32(-0.87), Float32(0.87)]:
        for z in [Float32(-0.62), Float32(0.62)]:
            var axle = Vec3(x, 0.34, z)
            _ = stage.add(tire, rubber, pos=axle, rot_deg=Vec3(90, 0, 0), parent=car)
            _ = stage.add(hub, metal, pos=axle, rot_deg=Vec3(90, 0, 0), parent=car)
    _ = stage.tweak_number("turntable", 15, -90, 90, 1)
    stage.set_camera(Vec3(2.65, 1.7, 3.35), Vec3(0, 0.60, 0))
    stage.on_frame(animate)
    stage.run()
