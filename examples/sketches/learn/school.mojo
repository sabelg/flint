"""A school of 1,024 fish. Click a fish to color it gold, or orbit the school."""
from std.math import cos, sin
from flint.assets.model import NativeMesh
from flint.core.math import Mat4, Vec3
from flint.procedural.shapes import recompute_normals
from flint.sketch import Stage3D, mat_pbr

comptime COUNT = 1024


def fish() -> NativeMesh:
    var mesh = NativeMesh()
    mesh.double_sided = True
    mesh.positions.extend([
        0.23, 0, 0,  0, 0.09, 0,  0, 0, 0.055,  0, -0.08, 0,  0, 0, -0.055,
        -0.18, 0, 0,  -0.28, 0.095, 0,  -0.28, -0.095, 0,
    ])
    mesh.indices.extend([0,2,1, 0,3,2, 0,4,3, 0,1,4, 5,1,2, 5,2,3, 5,3,4, 5,4,1, 5,6,7])
    return recompute_normals(mesh)


def placement(i: Int, time: Float32) -> Mat4:
    # Stagger 32 lanes so individuals move in a broad spiral without overlapping at rest.
    var lane = Float32(i // 32)
    var seed = Float32((i * 137 + 71) % 331) / 331
    var angle = Float32(i % 32) * 0.19635 + lane * 0.141 + 0.09 * sin(seed * 17) + time * (0.24 + 0.003 * lane)
    var radius = 2.6 + lane * 0.055 + 0.40 * sin(angle*2 + lane*0.12) + 0.22 * seed
    var swing = 0.1 * sin(angle*4 + time*3 + lane)
    var m = Mat4()
    m.set(0, 0, -sin(angle+swing))
    m.set(2, 0, cos(angle+swing))
    m.set(0, 2, -cos(angle+swing))
    m.set(2, 2, -sin(angle+swing))
    m.set(0, 3, radius * cos(angle))
    m.set(1, 3, (lane-15.5)*0.11 + 0.7*sin(angle*2+lane*0.09) + 0.20*seed)
    m.set(2, 3, radius * sin(angle))
    return m^


def swim(mut stage: Stage3D, dt: Float32):
    var root = stage.find("school")
    var selected = Int(stage.state_get("selected", -1))
    if stage.pointer_clicked():
        var hit = stage.pick(stage.pointer_x(), stage.pointer_y())
        selected = hit.instance_index if hit.handle == root else -1
        stage.state_set("selected", Float32(selected))
    var t = stage.state_get("school.time") + dt * stage.tweak_get("speed")
    stage.state_set("school.time", t)
    var matrices = List[Mat4](capacity=COUNT)
    var colors = List[Int](capacity=COUNT)
    var pearl = Int(stage.state_get("pearl"))
    var gold = Int(stage.state_get("gold"))
    for i in range(COUNT):
        matrices.append(placement(i, t))
        colors.append(gold if i == selected else (pearl if i % 7 == 0 else -1))
    _ = stage.update_instances(root, 0, matrices, colors)


def main():
    var stage = Stage3D("Shoal", width=880, height=560, mood="overcast_studio")
    stage.set_background(Vec3(0.009, 0.036, 0.059))
    var pearl = mat_pbr(Vec3(0.50, 0.85, 0.91), roughness=0.48)
    var gold = mat_pbr(Vec3(1, 0.55, 0.12), roughness=0.35)
    pearl.asset.emissive = Vec3(0.31, 0.52, 0.63)
    gold.asset.emissive = Vec3(0.85, 0.29, 0.03)
    stage.state_set("pearl", Float32(stage.register_material(pearl)))
    stage.state_set("gold", Float32(stage.register_material(gold)))
    var matrices = List[Mat4](capacity=COUNT)
    for i in range(COUNT):
        matrices.append(placement(i, 0))
    var teal = mat_pbr(Vec3(0.10, 0.58, 0.67), roughness=0.50)
    teal.asset.emissive = Vec3(0.013, 0.19, 0.22)
    var root = stage.instances(fish(), teal, matrices)
    _ = stage.set_name(root, "school")
    _ = stage.tweak_number("speed", 1, 0, 3, 0.1)
    _ = stage.set_bloom(0.06, 1.0)
    stage.sun(azimuth_deg=110, elevation_deg=38, color=Vec3(0.7,0.9,1), intensity=1.5)
    stage.set_camera(Vec3(1, 4, 9), Vec3(), 54)
    swim(stage, 0)
    stage.on_frame(swim)
    stage.run()
