"""Phase 2 Exit Example: Zero-external-asset procedural landscape, lake, trees, bridge & lanterns."""
from std.math import abs, exp
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.procedural import (
    bend, box, cylinder, displace, extrude, fbm, heightfield,
    icosahedron, lathe, merge, recompute_normals, ridged, simplex2d, tube, tube_var,
)
from flint.sketch import Stage3D, StageMaterial

def _terrain_h(x: Float32, z: Float32) -> Float32:
    var channel = Float32(-1.75) * exp(-(x * x) / Float32(22.0))
    var hills = Float32(2.2) * fbm(x * Float32(0.06), z * Float32(0.06), octaves=4)
    var ridge = Float32(0.85) * ridged(x * Float32(0.04) + Float32(3.1), z * Float32(0.04) - Float32(1.7), octaves=3)
    return channel + hills + ridge + Float32(0.10) * (x * x) / Float32(16.0) - Float32(0.20)

def _trunk_r(t: Float32) -> Float32:
    return Float32(0.20) * (Float32(1.0) - Float32(0.55) * t)

def _canopy_disp(pos: Vec3, nrm: Vec3) -> Vec3:
    var n = simplex2d(pos.x * Float32(1.8) + pos.y * Float32(1.2), pos.z * Float32(1.8) - pos.y * Float32(0.8))
    return pos + Vec3(0.0, 2.15, 0.0) + nrm * (n * Float32(0.24))

def _rock_disp(pos: Vec3, nrm: Vec3) -> Vec3:
    var n = ridged(pos.x * Float32(2.1) + pos.y, pos.z * Float32(2.1) - pos.y, octaves=2)
    return pos + nrm * ((n - Float32(0.4)) * Float32(0.18))

def _span_poly(hw: Float32, y0: Float32, y1: Float32) -> List[Vec2]:
    var pts = List[Vec2](capacity=26)
    for i in range(13):
        pts.append(Vec2(-hw + Float32(i) / Float32(12) * (hw * Float32(2.0)), y0))
    for i in range(13):
        pts.append(Vec2(hw - Float32(i) / Float32(12) * (hw * Float32(2.0)), y1))
    return pts^

def _dry_banks(m: NativeMesh, min_y: Float32) -> NativeMesh:
    var out = m.copy(); var keep = List[Int]()
    for i in range(0, len(m.indices), 3):
        var i0 = m.indices[i] * 3; var px = m.positions[i0]; var py = m.positions[i0 + 1]; var pz = m.positions[i0 + 2]
        if py > min_y and (abs(px) > Float32(6.2) or abs(pz) > Float32(3.5)) and not (px < Float32(0.0) and pz > Float32(4.0)):
            keep.append(m.indices[i]); keep.append(m.indices[i + 1]); keep.append(m.indices[i + 2])
    out.indices = keep^; return out^

def main():
    var stage = Stage3D("Flint Sketch 02 - Landscape & Arch", mood="golden_hour")
    var terrain_mat = StageMaterial.pbr(Vec3(0.24, 0.37, 0.17), roughness=0.88)
    var bark_mat = StageMaterial.pbr(Vec3(0.32, 0.21, 0.13), roughness=0.88)
    var tree_mat = StageMaterial.pbr(Vec3(0.15, 0.34, 0.14), roughness=0.74)
    var rock_mat = StageMaterial.pbr(Vec3(0.42, 0.40, 0.38), roughness=0.84, metallic=0.02)
    var wood_mat = StageMaterial.pbr(Vec3(0.46, 0.29, 0.17), roughness=0.68, metallic=0.04)
    var iron_mat = StageMaterial.pbr(Vec3(0.15, 0.16, 0.19), roughness=0.36, metallic=0.86)
    var glow_mat = StageMaterial.emissive(Vec3(1.0, 0.65, 0.24), intensity=14.0)
    var terrain = heightfield(36.0, 36.0, nx=64, nz=64, height_fn=_terrain_h, smooth=True)
    var banks = _dry_banks(terrain, Float32(0.45))
    _ = stage.add(terrain, terrain_mat)
    stage.water_plane(y=0.0, absorption=Vec3(0.22, 0.09, 0.06), wave_scale=0.55, foam=0.26, bounds_min_xz=(Float32(-18.0), Float32(-18.0)), bounds_max_xz=(Float32(18.0), Float32(18.0)))

    var trunk_pts: List[Vec3] = [Vec3(0.0, 0.0, 0.0), Vec3(0.08, 0.9, 0.05), Vec3(-0.04, 1.95, 0.08)]
    var trunk_mesh = tube_var(trunk_pts, _trunk_r, segs=12, sides=8)
    var canopy_mesh = recompute_normals(displace(icosahedron(1.02, detail=2, smooth=True), _canopy_disp), angle_deg=55.0)
    var rock_proto = recompute_normals(displace(icosahedron(0.54, detail=1, smooth=True), _rock_disp), angle_deg=35.0)
    var deck = bend(extrude(_span_poly(5.5, -0.14, 0.14), depth=2.1, bevel=0.02), angle_rad=0.42)
    var rail = bend(extrude(_span_poly(5.4, 0.46, 0.60), depth=0.12, bevel=0.01), angle_rad=0.42)
    var post_st = cylinder(0.06, 0.07, 0.56, segs=8)
    var bridge_grp = stage.group("arched_bridge", pos=Vec3(0.0, 1.05, 0.0))
    _ = stage.add(merge([deck^]), wood_mat, parent=bridge_grp)
    for sz in [Float32(-0.94), Float32(0.94)]:
        _ = stage.add(rail, wood_mat, pos=Vec3(0.0, 0.0, sz), parent=bridge_grp)
        for px in [Float32(-3.4), Float32(0.0), Float32(3.4)]:
            _ = stage.add(post_st, wood_mat, pos=Vec3(px, 0.28 - px * px * Float32(0.016), sz), parent=bridge_grp)
    var pier = box(0.42, 1.35, 0.42, bevel=0.03)
    for sx in [Float32(-4.6), Float32(4.6)]:
        for sz in [Float32(-0.86), Float32(0.86)]:
            _ = stage.add(pier, rock_mat, pos=Vec3(sx, -0.62, sz), parent=bridge_grp)

    var l_prof: List[Vec2] = [Vec2(0.02, 0.10), Vec2(0.24, 0.12), Vec2(0.20, 0.24), Vec2(0.02, 0.34)]
    var l_post_pts: List[Vec3] = [Vec3(0.0, 0.0, 0.0), Vec3(0.0, 1.05, 0.0), Vec3(0.12, 1.65, 0.0), Vec3(0.44, 1.82, 0.0)]
    var l_hood = lathe(l_prof, segs=18, smooth=True); var l_post = tube(l_post_pts, radius=0.045, segs=18, sides=8); var l_core = icosahedron(0.13, detail=1, smooth=True)
    for lx in [Float32(-4.2), Float32(4.2)]:
        var lp = Vec3(lx, 0.04, 1.05)
        _ = stage.add(l_post, iron_mat, pos=lp, parent=bridge_grp)
        _ = stage.add(l_hood, iron_mat, pos=lp + Vec3(0.44, 1.54, 0.0), parent=bridge_grp)
        _ = stage.add(l_core, glow_mat, pos=lp + Vec3(0.44, 1.50, 0.0), parent=bridge_grp)
        _ = stage.point_light(Vec3(lx + 0.44, 2.55, 1.05), Vec3(1.0, 0.65, 0.25), intensity=18.0, radius=12.0)

    _ = stage.scatter(trunk_mesh, bark_mat, banks, count=26, min_dist=2.2, seed=42, yaw_jitter=360.0, scale_min=0.75, scale_max=1.30, tilt_max_deg=5.0, noise_mask_threshold=0.14, align_normal=False)
    _ = stage.scatter(canopy_mesh, tree_mat, banks, count=26, min_dist=2.2, seed=42, yaw_jitter=360.0, scale_min=0.75, scale_max=1.30, tilt_max_deg=5.0, noise_mask_threshold=0.14, align_normal=False)
    _ = stage.scatter(rock_proto, rock_mat, terrain, count=22, min_dist=1.3, seed=1337, yaw_jitter=360.0, scale_min=0.6, scale_max=1.4, tilt_max_deg=14.0, noise_mask_threshold=0.0, align_normal=True)
    stage.sun(azimuth_deg=38.0, elevation_deg=15.0)
    stage.set_camera(Vec3(2.4, 4.4, 11.2), Vec3(0.0, 1.0, -0.5), fov_deg=50.0)
    stage.run()
