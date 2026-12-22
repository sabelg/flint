"""The brass mount, glazed calyx and filaments of a botanical automaton."""
from std.math import cos, sin, sqrt
from flint.core.math import Vec2, Vec3
from flint.procedural.shapes import box, lathe, sphere, torus, tube
from flint.procedural.textures import mat_emissive, mat_pbr
from flint.sketch import Stage3D

comptime TAU: Float32 = 6.28318530718


def main():
    var stage = Stage3D("Ember Bloom", width=960, height=740, mood="void_gallery")
    stage.set_background(Vec3(0.020, 0.036, 0.063))
    stage.set_camera(Vec3(3.1, 5.1, -5.9), Vec3(0, 1.23, 0), fov_deg=38)
    var brass = mat_pbr(Vec3(0.72, 0.39, 0.11), roughness=0.31, metallic=0.55)
    var teal = mat_pbr(Vec3(0.024, 0.22, 0.20), roughness=0.26, metallic=0.32)
    var porcelain = mat_pbr(Vec3(0.026, 0.078, 0.113), roughness=0.29, metallic=0.26)
    var amber = mat_emissive(Vec3(1, 0.51, 0.085), intensity=0.95)
    var enamel = mat_pbr(Vec3(0.14, 0.069, 0.048), roughness=0.36)
    var ground = mat_pbr(Vec3(0.032, 0.052, 0.076), roughness=0.86)
    _ = stage.add(box(56, 0.1, 56), ground, pos=Vec3(0, -0.09, 0))
    var profile = List[Vec2]()
    profile.append(Vec2(0.03, 0.01))
    profile.append(Vec2(0.80, 0.01))
    profile.append(Vec2(0.88, 0.055))
    profile.append(Vec2(0.85, 0.13))
    profile.append(Vec2(0.60, 0.18))
    profile.append(Vec2(0.37, 0.28))
    profile.append(Vec2(0.29, 0.49))
    profile.append(Vec2(0.34, 0.73))
    profile.append(Vec2(0.61, 1.01))
    profile.append(Vec2(0.59, 1.09))
    profile.append(Vec2(0.01, 1.10))
    _ = stage.add(lathe(profile, segs=80), porcelain, name="porcelain foot")
    _ = stage.add(torus(0.868, 0.014, segs=80, sides=8), brass, pos=Vec3(0, 0.075, 0))
    _ = stage.add(torus(0.604, 0.014, segs=80, sides=8), brass, pos=Vec3(0, 1.043, 0))
    _ = stage.add(torus(0.301, 0.014, segs=80, sides=8), brass, pos=Vec3(0, 0.49, 0))
    # Narrow curling sepals are visible beneath the opening corolla.
    for i in range(9):
        var a = Float32(i)*TAU/9
        var path = List[Vec3]()
        for k in range(6):
            var u = Float32(k)/5
            var r = 0.32 + 0.99*u
            path.append(Vec3(r*cos(a+0.38*u), 0.87+0.22*u+0.38*u*u, r*sin(a+0.38*u)))
        _ = stage.add(tube(path, radius=0.025, segs=15, sides=8), brass)
        _ = stage.add(sphere(1, segs=14), teal,
                      pos=Vec3(0.48*cos(a), 1.03, 0.48*sin(a)), scale=Vec3(0.14, 0.34, 0.14))
    _ = stage.add(sphere(1, segs=32), enamel, pos=Vec3(0, 1.62, 0), scale=Vec3(0.39, 0.33, 0.39))
    var pollen = sphere(1, segs=12)
    # The seeds spiral from the crown to the rim of the amber receptacle.
    for i in range(43):
        var u = (Float32(i)+0.5)/43
        var a = Float32(i)*2.39996323
        var r = 0.36*sqrt(u)
        var y = 1.66 + 0.29*sqrt(1-u)
        _ = stage.add(pollen, amber, pos=Vec3(r*cos(a), y, r*sin(a)), scale=Vec3(0.041, 0.052, 0.041))
    for i in range(15):
        var a = TAU*Float32(i)/15
        var tip = Vec3(0.51*cos(a+0.17), 1.90+0.095*sin(a*3), 0.51*sin(a+0.17))
        var path = List[Vec3]()
        path.append(Vec3(0.20*cos(a), 1.38, 0.20*sin(a)))
        path.append(Vec3(0.48*cos(a), 1.55, 0.48*sin(a)))
        path.append(Vec3(0.52*cos(a+0.06), 1.75, 0.52*sin(a+0.06)))
        path.append(tip)
        _ = stage.add(tube(path, radius=0.013, segs=12, sides=6), brass)
        _ = stage.add(pollen, amber, pos=tip, scale=Vec3(0.047, 0.073, 0.047))
    stage.sun(azimuth_deg=-50, elevation_deg=52, color=Vec3(0.84, 0.91, 1), intensity=2.4)
    _ = stage.point_light(Vec3(-2.1, 3.7, 0.3), Vec3(0.43, 0.64, 1), intensity=7, radius=6)
    stage.run()
