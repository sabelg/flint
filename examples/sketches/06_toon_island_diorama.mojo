"""Showpiece 06: Cel-shaded stylized island diorama with heightfield, ocean water, dock & scatter."""
from std.math import exp
from flint.core.math import Vec3
from flint.procedural.noise import fbm
from flint.procedural.shapes import (
    box, capsule, cone, cylinder, displace, heightfield, icosahedron, subdivide, torus,
)
from flint.procedural.textures import mat_emissive, mat_toon
from flint.sketch import Stage3D


def _island_h(x: Float32, z: Float32) -> Float32:
    var r2 = x * x + z * z
    var mound = Float32(2.65) * exp(-r2 / Float32(24.0))
    var hill = Float32(1.05) * exp(-((x + Float32(1.1)) * (x + Float32(1.1)) + (z + Float32(0.8)) * (z + Float32(0.8))) / Float32(7.5))
    var detail = Float32(0.42) * fbm(x * Float32(0.25), z * Float32(0.25), octaves=3)
    return mound + hill + detail - Float32(0.55)


def _pebble_disp(pos: Vec3, nrm: Vec3) -> Vec3:
    var n = fbm(pos.x * Float32(2.2), pos.z * Float32(2.2), pos.y * Float32(2.2), octaves=2)
    return pos + nrm * (n * Float32(0.08))


def _tree_disp(pos: Vec3, nrm: Vec3) -> Vec3:
    var n = fbm(pos.x * Float32(2.5), pos.z * Float32(2.5), pos.y * Float32(2.5), octaves=2)
    return pos + Vec3(0.0, 0.82, 0.0) + nrm * (n * Float32(0.10))


def main():
    var stage = Stage3D("Flint Sketch 06 - Toon Island Diorama", mood="stylized_meadow")
    var grass_toon = mat_toon(Vec3(0.32, 0.72, 0.28), Vec3(0.12, 0.34, 0.22), Vec3(0.88, 0.98, 0.65), outline_px=2.0)
    var pine_toon = mat_toon(Vec3(0.18, 0.54, 0.24), Vec3(0.08, 0.22, 0.16), Vec3(0.75, 0.94, 0.58), outline_px=1.8)
    var tower_toon = mat_toon(Vec3(0.95, 0.93, 0.88), Vec3(0.52, 0.55, 0.68), Vec3(1.0, 0.98, 0.90), outline_px=2.2)
    var roof_toon = mat_toon(Vec3(0.88, 0.26, 0.22), Vec3(0.46, 0.12, 0.18), Vec3(1.0, 0.68, 0.55), outline_px=2.0)
    var wood_toon = mat_toon(Vec3(0.62, 0.42, 0.24), Vec3(0.32, 0.20, 0.14), Vec3(0.90, 0.74, 0.52), outline_px=1.6)
    var rock_toon = mat_toon(Vec3(0.52, 0.56, 0.62), Vec3(0.26, 0.30, 0.40), Vec3(0.82, 0.88, 0.95), outline_px=1.6)
    var beacon_glow = mat_emissive(Vec3(1.0, 0.80, 0.28), intensity=12.0)

    var island = heightfield(18.0, 18.0, nx=32, nz=32, height_fn=_island_h, smooth=True)
    _ = stage.add(island, grass_toon)
    stage.water_plane(
        y=-0.12, absorption=Vec3(0.20, 0.08, 0.04), wave_scale=0.65, foam=0.35,
        bounds_min_xz=(Float32(-180.0), Float32(-180.0)), bounds_max_xz=(Float32(180.0), Float32(180.0)),
    )

    var lh_pos = Vec3(-1.1, 2.45, -0.8)
    _ = stage.add(cylinder(0.48, 0.74, 2.8, segs=20), tower_toon, pos=lh_pos + Vec3(0.0, 1.4, 0.0))
    _ = stage.add(cylinder(0.52, 0.52, 0.42, segs=20), beacon_glow, pos=lh_pos + Vec3(0.0, 3.0, 0.0))
    _ = stage.add(cone(0.68, 0.86, segs=20), roof_toon, pos=lh_pos + Vec3(0.0, 3.62, 0.0))
    _ = stage.add(torus(0.90, 0.14, segs=28, sides=12), roof_toon, pos=Vec3(2.5, 2.05, 0.4), rot_deg=Vec3(90.0, 25.0, 0.0))

    _ = stage.add(box(1.5, 0.16, 4.2, bevel=0.02), wood_toon, pos=Vec3(0.2, 0.18, 5.4))
    var piling = capsule(0.11, 0.75, segs=12)
    for px in [Float32(-0.45), Float32(0.85)]:
        for pz in [Float32(4.2), Float32(5.6), Float32(7.0)]:
            _ = stage.add(piling, wood_toon, pos=Vec3(px, -0.10, pz))

    var boulder = subdivide(icosahedron(0.48, detail=1, smooth=False), levels=1)
    _ = stage.add(boulder, rock_toon, pos=Vec3(2.8, 0.65, 2.4), scale=Vec3(1.3, 0.9, 1.1))
    _ = stage.add(boulder, rock_toon, pos=Vec3(-3.0, 0.55, 2.1), scale=Vec3(1.1, 0.8, 1.2))

    var tree_tuft = displace(cone(0.55, 1.70, segs=8, smooth=False), _tree_disp)
    var pebble = displace(icosahedron(0.26, detail=1, smooth=False), _pebble_disp)
    _ = stage.scatter(
        tree_tuft, pine_toon, island, count=22, min_dist=1.15, seed=17,
        yaw_jitter=180.0, scale_min=0.95, scale_max=1.55, tilt_max_deg=6.0, noise_mask_threshold=0.15, align_normal=True,
    )
    _ = stage.scatter(
        pebble, rock_toon, island, count=18, min_dist=0.95, seed=91,
        yaw_jitter=180.0, scale_min=0.70, scale_max=1.30, tilt_max_deg=12.0, noise_mask_threshold=0.0, align_normal=True,
    )

    _ = stage.particles("spray", pos=Vec3(1.2, 0.05, 4.6), rate=16.0, scale=0.8)
    _ = stage.point_light(lh_pos + Vec3(0.0, 3.0, 0.0), Vec3(1.0, 0.82, 0.35), intensity=18.0, radius=14.0)
    stage.sun(azimuth_deg=42.0, elevation_deg=34.0, color=Vec3(1.0, 0.95, 0.84), intensity=3.4)
    stage.set_camera(Vec3(1.8, 4.8, 12.6), Vec3(0.0, 1.7, 0.4), fov_deg=50.0)
    stage.run()
