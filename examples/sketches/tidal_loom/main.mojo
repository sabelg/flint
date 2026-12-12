"""Tidal Loom. Twenty-five enamel vanes threaded onto a single brass axle."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.shapes import box, cylinder, sphere, tube
from flint.procedural.textures import mat_emissive, mat_pbr
from flint.sketch import Stage3D
from score import SHUTTLES, TAU, VANES, shuttle_point, thread_point, vane_palette


def vane() -> NativeMesh:
    """A closed, hollow foil, broad at its shoulder and almost wire-thin at its tip."""
    var mesh = MeshBuilder()
    comptime STEPS = 56
    comptime SIDES = 8
    for i in range(STEPS):
        var a = TAU*Float32(i)/Float32(STEPS)
        var c = cos(a)
        var s = sin(a)
        var half_width = 0.052 + 0.095*(0.5 + 0.5*c)
        var cy = 0.97*c
        var cz = 0.53*s*(1 + 0.40*c) + 0.23*c*c
        for j in range(SIDES):
            var b = TAU*Float32(j)/Float32(SIDES)
            var rim = sin(b)
            var face = cos(b)
            var pos = Vec3(0.036*face+0.040*sin(2*a), cy + half_width*c*rim, cz + half_width*s*rim)
            var normal = Vec3(face/0.036, c*rim/half_width, s*rim/half_width)
            _ = mesh.add_vertex(pos, normal, Float32(i)/Float32(STEPS), Float32(j)/Float32(SIDES))
    for i in range(STEPS):
        for j in range(SIDES):
            var next_i = (i+1)%STEPS
            var next_j = (j+1)%SIDES
            mesh.add_quad(i*SIDES+j, i*SIDES+next_j, next_i*SIDES+next_j, next_i*SIDES+j)
    return mesh^.finish()


def main():
    var stage = Stage3D("Tidal Loom", width=1000, height=660, mood="void_gallery")
    stage.set_background(Vec3(0.023, 0.048, 0.069))
    stage.set_camera(Vec3(4.3, 3.0, -7.0), Vec3(0, 1.13, 0), fov_deg=33)
    var foil = vane()
    # Draw order forms the browser score: first the vanes, then the five shuttles.
    for i in range(VANES):
        var u = Float32(i)/Float32(VANES-1)
        var rgb = vane_palette(i, 0)
        var enamel = Vec3(rgb[0], rgb[1], rgb[2])
        var metal = mat_pbr(enamel, metallic=0.36, roughness=0.27, clearcoat=0.42)
        metal.asset.emissive = enamel * 0.09
        var height = 0.75 + 0.42*sin(0.5*TAU*u)
        _ = stage.add(foil, metal, pos=Vec3((u-0.5)*4.56, 1.42, 0),
                      rot_deg=Vec3(-64 + 137*u + 32*sin(TAU*u-0.48), 0, 0), scale=Vec3(1, height, 1),
                      name="vane " + String(i))
    var pearl = mat_emissive(Vec3(1.0, 0.70, 0.32), intensity=1.7)
    for i in range(SHUTTLES):
        var p = shuttle_point(i, 0)
        _ = stage.add(sphere(0.075, segs=18), pearl, pos=Vec3(p[0], p[1], p[2]), name="shuttle " + String(i))
    var wire = mat_pbr(Vec3(0.80, 0.38, 0.11), metallic=0.65, roughness=0.28)
    var thread = List[Vec3]()
    for i in range(23):
        var p = thread_point(Float32(i)/22)
        thread.append(Vec3(p[0], p[1], p[2]))
    _ = stage.add(tube(thread, radius=0.016, segs=68, sides=8), wire, name="shuttle wire")
    _ = stage.add(cylinder(0.055, 0.055, 4.96), wire, pos=Vec3(0, 1.42, 0), rot_deg=Vec3(0, 0, 90))
    var jade = mat_pbr(Vec3(0.030, 0.11, 0.13), roughness=0.37, metallic=0.28)
    var slate = mat_pbr(Vec3(0.045, 0.084, 0.112), roughness=0.55)
    for side in range(2):
        var x = -2.48 + Float32(side)*4.96
        _ = stage.add(box(0.11, 1.17, 0.15, bevel=0.025), jade, pos=Vec3(x, 0.87, 0))
        _ = stage.add(sphere(0.11, segs=18), wire, pos=Vec3(x, 1.42, 0))
        _ = stage.add(box(0.39, 0.12, 0.57, bevel=0.028), wire, pos=Vec3(x, 0.31, 0))
    _ = stage.add(box(5.63, 0.27, 1.82, bevel=0.065), slate, pos=Vec3(0, 0.14, 0))
    _ = stage.add(box(5.39, 0.055, 1.66, bevel=0.018), wire, pos=Vec3(0, -0.012, 0))
    _ = stage.add(box(54, 0.15, 48), mat_pbr(Vec3(0.057, 0.093, 0.12), roughness=0.8), pos=Vec3(0, -0.13, 0))
    stage.sun(azimuth_deg=32, elevation_deg=48, intensity=3.2)
    _ = stage.point_light(Vec3(-3, 3, -2), Vec3(0.52, 0.87, 1), intensity=18, radius=8)
    _ = stage.point_light(Vec3(2, 2.7, 2.3), Vec3(1, 0.47, 0.21), intensity=22, radius=8)
    stage.run()
