"""Phase 3 Exit Example: Zero-PNG procedural wood, stone, metal, glass & foliage showcase (<15 lines/material)."""
from flint.core.math import Vec2, Vec3
from flint.procedural import (
    TexCanvas, bake_pbr_maps, box, cylinder, displace, icosahedron, lathe,
    mat_clay, mat_clearcoat, mat_emissive, mat_glass, mat_iridescent, mat_pbr,
    mat_subsurface, mat_toon, recompute_normals, ridged, simplex2d, sphere, torus_knot,
)
from flint.sketch import Stage3D, StageMaterial

def _stone_disp(pos: Vec3, nrm: Vec3) -> Vec3:
    return pos + nrm * ((ridged(pos.x * Float32(2.4), pos.z * Float32(2.4) + pos.y, octaves=3) - Float32(0.45)) * Float32(0.12))

def _leaf_disp(pos: Vec3, nrm: Vec3) -> Vec3:
    return pos + nrm * (simplex2d(pos.x * Float32(3.1) + pos.y, pos.z * Float32(3.1) - pos.y) * Float32(0.11))

def _wood_mat(mut stage: Stage3D) -> StageMaterial:
    var h = TexCanvas(256, 256)
    h.wood_grain(scale=7.0, rings=14.0, seed=11)
    var b = bake_pbr_maps(h, strength=2.2, roughness_base=0.56, roughness_range=0.22, metallic=0.0)
    return mat_pbr(Vec3(0.66, 0.42, 0.22), roughness=0.58, metallic=0.0, albedo_tex=h.upload(stage), normal_tex=b.normal.upload(stage), rough_tex=b.roughness.upload(stage))

def _stone_mat(mut stage: Stage3D) -> StageMaterial:
    var h = TexCanvas(256, 256)
    h.brick(rows=6, cols=4, mortar=0.08, brick_color=0xFF8E8C86, mortar_color=0xFF3E3E40)
    h.fbm(scale=5.0, octaves=4, seed=23, blend=0.35)
    h.ridged(scale=8.0, octaves=3, seed=29, blend=0.22)
    var b = bake_pbr_maps(h, strength=3.0, roughness_base=0.84, roughness_range=0.14, metallic=0.0)
    return mat_pbr(Vec3(0.72, 0.74, 0.76), roughness=0.84, metallic=0.0, albedo_tex=h.upload(stage), normal_tex=b.normal.upload(stage), rough_tex=b.roughness.upload(stage))

def _metal_mat(mut stage: Stage3D) -> StageMaterial:
    var h = TexCanvas(256, 256)
    h.gradient(Vec3(0.45, 0.46, 0.48), Vec3(0.58, 0.60, 0.64), vertical=False)
    for y in range(0, 256, 3):
        h.stroke_line(0, y, 255, y, color=0xFFC2C6CE, thickness=1)
    h.simplex2d(scale=36.0, seed=41, blend=0.20)
    h.blur(radius=1)
    var b = bake_pbr_maps(h, strength=1.2, roughness_base=0.22, roughness_range=0.10, metallic=0.95)
    return mat_pbr(Vec3(0.82, 0.84, 0.88), roughness=0.22, metallic=0.95, albedo_tex=h.upload(stage), normal_tex=b.normal.upload(stage), rough_tex=b.roughness.upload(stage))

def _frosted_glass_mat() -> StageMaterial:
    return mat_glass(tint=Vec3(0.82, 0.94, 0.99), roughness=0.24, ior=1.52, thickness=0.38)

def _foliage_mat(mut stage: Stage3D) -> StageMaterial:
    var c = TexCanvas(256, 256)
    c.voronoi(scale=7.0, seed=77)
    for i in range(12):
        c.fill_circle(24 + (i * 19) % 210, 28 + (i * 37) % 200, radius=14, color=0xFF4CA844)
    return mat_subsurface(color=Vec3(0.24, 0.64, 0.26), sss_color=Vec3(0.58, 0.92, 0.22), strength=0.72, albedo_tex=c.upload(stage))

def main():
    var stage = Stage3D("Flint Sketch 03 - Procedural Materials", mood="overcast_studio")
    var floor_c = TexCanvas(256, 256); floor_c.marble(scale=4.0, octaves=4, seed=5)
    var wall_c = TexCanvas(256, 256); wall_c.checker(cell_px=16, c0=0xFFDCD8D0, c1=0xFF3A424E)
    var wood_mat = _wood_mat(stage); var plinth = mat_clay(Vec3(0.70, 0.69, 0.67))
    _ = stage.add(box(15.0, 0.20, 8.0, bevel=0.04), mat_pbr(Vec3(0.86, 0.86, 0.88), roughness=0.28, albedo_tex=floor_c.upload(stage)), pos=Vec3(0.0, -0.10, 0.0))
    _ = stage.add(box(13.0, 3.60, 0.25, bevel=0.04), mat_pbr(Vec3(0.88, 0.88, 0.90), roughness=0.65, albedo_tex=wall_c.upload(stage)), pos=Vec3(0.0, 1.70, -2.20))
    _ = stage.add(box(11.0, 0.08, 0.14), mat_emissive(Vec3(1.0, 0.92, 0.80), intensity=4.5), pos=Vec3(0.0, 3.25, -2.00))

    var ped = cylinder(0.56, 0.64, 0.80, segs=28, smooth=True)
    var xs: List[Float32] = [-4.2, -2.1, 0.0, 2.1, 4.2]
    for i in range(5):
        _ = stage.add(ped, plinth, pos=Vec3(xs[i], 0.40, 0.0))
    var vessel_prof: List[Vec2] = [Vec2(0.0, 0.0), Vec2(0.42, 0.0), Vec2(0.22, 0.38), Vec2(0.48, 0.88), Vec2(0.36, 1.25), Vec2(0.0, 1.28)]
    _ = stage.add(lathe(vessel_prof, segs=28, smooth=True), wood_mat, pos=Vec3(-4.2, 0.80, 0.0))
    _ = stage.add(recompute_normals(displace(icosahedron(0.60, detail=2, smooth=False), _stone_disp), angle_deg=38.0), _stone_mat(stage), pos=Vec3(-2.1, 1.38, 0.0))
    _ = stage.add(torus_knot(2, 3, major_r=0.48, minor_r=0.14, segs=88, sides=14, smooth=True), _metal_mat(stage), pos=Vec3(0.0, 1.32, 0.0), rot_deg=Vec3(25.0, 18.0, 0.0))
    _ = stage.add(sphere(0.64, segs=32, smooth=True), _frosted_glass_mat(), pos=Vec3(2.1, 1.44, 0.0))
    _ = stage.add(cylinder(0.08, 0.11, 0.34, segs=12), wood_mat, pos=Vec3(4.2, 0.97, 0.0))
    _ = stage.add(displace(icosahedron(0.58, detail=2, smooth=True), _leaf_disp), _foliage_mat(stage), pos=Vec3(4.2, 1.58, 0.0))

    var accent = sphere(0.22, segs=24, smooth=True)
    _ = stage.add(accent, mat_clearcoat(Vec3(0.75, 0.12, 0.14), roughness=0.25, clearcoat=1.0), pos=Vec3(-1.4, 0.22, 1.45))
    _ = stage.add(accent, mat_iridescent(Vec3(0.22, 0.26, 0.36), roughness=0.18, strength=0.90), pos=Vec3(0.0, 0.22, 1.45))
    _ = stage.add(accent, mat_toon(Vec3(0.25, 0.70, 0.90), Vec3(0.15, 0.25, 0.45), Vec3(1.0, 0.95, 0.80), outline_px=2.0), pos=Vec3(1.4, 0.22, 1.45))

    stage.sun(azimuth_deg=38.0, elevation_deg=34.0, color=Vec3(1.0, 0.94, 0.85), intensity=3.0)
    _ = stage.spot_light(Vec3(-5.5, 4.8, -3.5), Vec3(0.0, 1.2, 0.0), Vec3(0.45, 0.72, 1.0), intensity=24.0, radius=18.0)
    _ = stage.point_light(Vec3(1.8, 3.2, 3.8), Vec3(1.0, 0.95, 0.90), intensity=14.0, radius=14.0)
    stage.set_camera(Vec3(0.0, 2.55, 8.2), Vec3(0.0, 1.15, -0.2), fov_deg=44.0)
    stage.run()
