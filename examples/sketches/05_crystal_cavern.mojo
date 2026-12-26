"""Showpiece 05: Moonlit fog crystal sanctuary with custom arcane-rune SurfaceShader."""
from flint.core.math import Vec3
from flint.procedural.noise import ridged, simplex2d
from flint.procedural.shapes import (
    box, cylinder, displace, grid, icosahedron, recompute_normals, taper, torus_knot,
)
from flint.procedural.textures import mat_clay, mat_glass, mat_iridescent, mat_subsurface
from flint.render.shader_dsl import (
    ShaderDsl, cosine_palette, fbm, fresnel, noise3d, smoothstep, voronoi,
)
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.sketch import Stage3D, StageMaterial


def _floor_disp(pos: Vec3, nrm: Vec3) -> Vec3:
    var r2 = pos.x * pos.x + pos.z * pos.z
    var n = ridged(pos.x * Float32(0.32), pos.z * Float32(0.32), octaves=3) * Float32(0.55)
    var rim = Float32(0.025) * r2 if r2 > Float32(28.0) else Float32(0.0)
    return pos + nrm * (n + rim - Float32(0.25))


def _rock_disp(pos: Vec3, nrm: Vec3) -> Vec3:
    var n = simplex2d(pos.x * Float32(2.4) + pos.y, pos.z * Float32(2.4) - pos.y)
    return pos + nrm * (n * Float32(0.24))


def _rune_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var v = voronoi(dsl, inp.uv * Float32(7.0) + dsl.vec2(dsl.f32(0.0), inp.time * Float32(0.15)))
    var f = fbm(dsl, inp.world_pos * Float32(1.4), octaves=4)
    var n = noise3d(dsl, inp.local_pos * Float32(3.2) + dsl.vec3(dsl.f32(0.0), inp.time * Float32(0.4), dsl.f32(0.0)))
    var vein = Float32(1.0) - smoothstep(dsl, Float32(0.04), Float32(0.18), v + n * Float32(0.06))
    var rim = fresnel(dsl, inp.normal, inp.view_dir, Float32(3.2))
    var col = cosine_palette(
        dsl, f * Float32(0.5) + Float32(0.5),
        dsl.vec3_const(0.14, 0.18, 0.28), dsl.vec3_const(0.12, 0.16, 0.24),
        dsl.vec3_const(1.0, 1.0, 1.0), dsl.vec3_const(0.15, 0.45, 0.72),
    )
    var rune_col = dsl.vec3_const(0.22, 0.88, 1.0) * (vein * Float32(4.2) + rim * Float32(1.6))
    return SurfaceShaderOutputs(base_color=col, roughness=dsl.f32(0.38), metallic=dsl.f32(0.15), emissive=rune_col)


def main():
    var stage = Stage3D("Flint Sketch 05 - Crystal Cavern", mood="moonlit_fog")
    var stone = mat_clay(Vec3(0.20, 0.23, 0.29), roughness=0.90)
    var rune_mat = StageMaterial.surface_shader(SurfaceShader("arcane_runes", _rune_eval))
    var sss_cyan = mat_subsurface(Vec3(0.24, 0.72, 0.86), Vec3(0.22, 0.95, 1.0), strength=0.88, roughness=0.22)
    var sss_violet = mat_subsurface(Vec3(0.56, 0.32, 0.84), Vec3(0.82, 0.38, 1.0), strength=0.84, roughness=0.24)
    var glass_shard = mat_glass(Vec3(0.68, 0.92, 1.0), roughness=0.06, ior=1.56, thickness=0.45)
    var crown_mat = mat_iridescent(Vec3(0.32, 0.38, 0.52), roughness=0.14, strength=0.95)

    _ = stage.add(recompute_normals(displace(grid(22.0, 22.0, 32, 32), _floor_disp), angle_deg=45.0), stone)
    _ = stage.add(taper(cylinder(0.62, 0.92, 3.2, segs=8, smooth=False), 0.58), rune_mat, pos=Vec3(0.0, 1.6, 0.0))
    _ = stage.add(torus_knot(2, 3, major_r=0.72, minor_r=0.16, segs=88, sides=14), crown_mat, pos=Vec3(0.0, 3.85, 0.0))

    var shard = taper(icosahedron(0.75, detail=1, smooth=False), 0.52)
    var shard_xs: List[Float32] = [-2.4, -1.5, 1.5, 2.4, -3.2, 3.2]
    var shard_zs: List[Float32] = [0.9, -1.6, -1.6, 0.9, -0.8, -0.8]
    for i in range(6):
        var p = Vec3(shard_xs[i], 0.85, shard_zs[i])
        var r = Vec3(Float32(12 - i * 4), Float32(i * 42), Float32(8 - i * 3))
        if i % 2 == 0:
            _ = stage.add(shard, sss_cyan, pos=p, rot_deg=r, scale=Vec3(0.7, 1.85, 0.7))
        else:
            _ = stage.add(shard, sss_violet, pos=p, rot_deg=r, scale=Vec3(0.7, 1.85, 0.7))
    _ = stage.add(shard, glass_shard, pos=Vec3(-1.35, 1.05, 1.55), rot_deg=Vec3(14.0, 22.0, -10.0), scale=Vec3(0.55, 1.55, 0.55))
    _ = stage.add(shard, glass_shard, pos=Vec3(1.35, 1.05, 1.55), rot_deg=Vec3(-12.0, -28.0, 12.0), scale=Vec3(0.55, 1.55, 0.55))

    var boulder = recompute_normals(displace(icosahedron(1.2, detail=2, smooth=False), _rock_disp), angle_deg=40.0)
    for bx in [Float32(-5.2), Float32(-3.0), Float32(0.0), Float32(3.0), Float32(5.2)]:
        _ = stage.add(boulder, stone, pos=Vec3(bx, 0.65, -4.6), scale=Vec3(1.4, 1.6, 1.2))
    _ = stage.add(box(1.4, 4.6, 1.4, bevel=0.06), stone, pos=Vec3(-4.2, 2.1, -2.6), rot_deg=Vec3(0.0, 22.0, 8.0))
    _ = stage.add(box(1.4, 4.6, 1.4, bevel=0.06), stone, pos=Vec3(4.2, 2.1, -2.6), rot_deg=Vec3(0.0, -22.0, -8.0))

    _ = stage.point_light(Vec3(0.0, 2.8, 1.0), Vec3(0.24, 0.88, 1.0), intensity=24.0, radius=14.0)
    _ = stage.point_light(Vec3(-2.6, 1.8, 0.8), Vec3(0.68, 0.35, 1.0), intensity=16.0, radius=10.0)
    _ = stage.point_light(Vec3(2.6, 1.8, 0.8), Vec3(0.20, 0.90, 0.85), intensity=16.0, radius=10.0)
    _ = stage.spot_light(Vec3(0.0, 7.5, 4.5), Vec3(0.0, 1.8, 0.0), Vec3(0.62, 0.78, 1.0), intensity=28.0, radius=18.0)
    _ = stage.particles("fireflies", pos=Vec3(0.0, 1.6, 0.0), rate=22.0, scale=0.9)
    stage.set_camera(Vec3(0.45, 3.05, 8.8), Vec3(0.0, 1.9, 0.0), fov_deg=52.0)
    stage.run()
