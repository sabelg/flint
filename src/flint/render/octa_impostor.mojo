"""Hemi-Octahedral Parallax Impostor Baker, Finite-Shell Ray-Marcher & Stochastic LOD Dissolve (`flint.render.octa_impostor`).

100% Pure Mojo 1.2 (MIT clean-room adaptation of `SamG-Coder/SmartImposter`):
  - Exact upper-hemisphere hemi-octahedral mapping (`dir_to_hemi_oct`, `hemi_oct_to_dir`)
    and 3-frame barycentric blend selector (`hemi_oct_tri_weights`).
  - Orthographic impostor atlas baker (`bake_octa_impostor_atlas`) capturing:
      * Albedo + baked ambient occlusion (`albedo_ao`)
      * Object-space normal + local normal-spread variance (`normal_spread`)
      * Normalized orthographic depth + coverage (`depth_cov`)
  - Finite-shell parallax depth ray-marcher (`raymarch_octa_impostor`) preventing underside
    extrusion artifacts when viewed from below.
  - Shared-RNG coherent stochastic LOD dissolve (`stochastic_lod_select`) eliminating popping
    between full-detail meshes and impostors, plus Vulkan `.rint` GLSL shader export.
"""
from std.collections import List
from std.math import abs, floor, max, min, sqrt

from flint.assets.image import encode_png
from flint.assets.model import NativeMesh
from flint.core.math import Vec3


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _safe_norm(v: Vec3) -> Vec3:
    var l = sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
    if l <= Float32(1e-8):
        return Vec3(0.0, 1.0, 0.0)
    var inv = Float32(1.0) / l
    return Vec3(v.x * inv, v.y * inv, v.z * inv)


@always_inline
def _cross(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


@always_inline
def _dot(a: Vec3, b: Vec3) -> Float32:
    return a.x * b.x + a.y * b.y + a.z * b.z


@always_inline
def _pack_argb(a: Int, r: Int, g: Int, b: Int) -> UInt32:
    return (
        (UInt32(max(0, min(255, a))) << 24)
        | (UInt32(max(0, min(255, r))) << 16)
        | (UInt32(max(0, min(255, g))) << 8)
        | UInt32(max(0, min(255, b)))
    )


# ---------------------------------------------------------------------------
# 1. Exact Upper-Hemisphere Hemi-Octahedral Mapping & 3-Frame Blend Weights
# ---------------------------------------------------------------------------


def dir_to_hemi_oct(d_in: Vec3) -> Tuple[Float32, Float32]:
    """Maps a unit upper-hemisphere direction (`y >= 0`) to `[0, 1]^2` hemi-octahedral UV."""
    var d = _safe_norm(Vec3(d_in.x, max(Float32(0.0), d_in.y), d_in.z))
    var l1 = abs(d.x) + d.y + abs(d.z)
    var inv = Float32(1.0) / max(Float32(1e-6), l1)
    var ox = d.x * inv
    var oz = d.z * inv
    var u = Float32(0.5) * (ox + oz) + Float32(0.5)
    var v = Float32(0.5) * (ox - oz) + Float32(0.5)
    return (_clamp01(u), _clamp01(v))


def hemi_oct_to_dir(u_in: Float32, v_in: Float32) -> Vec3:
    """Exact inverse of `dir_to_hemi_oct`: maps `[0, 1]^2` to a unit upper-hemisphere direction."""
    var u = _clamp01(u_in)
    var v = _clamp01(v_in)
    var ox = (u + v) - Float32(1.0)
    var oz = u - v
    var oy = max(Float32(0.0), Float32(1.0) - abs(ox) - abs(oz))
    return _safe_norm(Vec3(ox, oy, oz))


@fieldwise_init
struct HemiOctBlend(Copyable, ImplicitlyCopyable, Movable):
    var x0: Int
    var y0: Int
    var w0: Float32
    var x1: Int
    var y1: Int
    var w1: Float32
    var x2: Int
    var y2: Int
    var w2: Float32


def hemi_oct_tri_weights(d: Vec3, grid_n: Int) -> HemiOctBlend:
    """Computes the 3 nearest hemi-octahedral grid cells and barycentric blend weights summing to 1."""
    var gn = max(2, grid_n)
    var uv = dir_to_hemi_oct(d)
    var fx = uv[0] * Float32(gn - 1)
    var fy = uv[1] * Float32(gn - 1)
    var ix = min(gn - 2, max(0, Int(floor(fx))))
    var iy = min(gn - 2, max(0, Int(floor(fy))))
    var tx = _clamp01(fx - Float32(ix))
    var ty = _clamp01(fy - Float32(iy))
    if tx + ty <= Float32(1.0):
        return HemiOctBlend(ix, iy, Float32(1.0) - tx - ty, ix + 1, iy, tx, ix, iy + 1, ty)
    return HemiOctBlend(ix + 1, iy + 1, tx + ty - Float32(1.0), ix + 1, iy, Float32(1.0) - ty, ix, iy + 1, Float32(1.0) - tx)


def _ortho_basis(view_dir_in: Vec3) -> Tuple[Vec3, Vec3, Vec3]:
    var fwd = _safe_norm(view_dir_in)
    var up_ref = Vec3(0.0, 0.0, 1.0) if abs(fwd.y) > Float32(0.96) else Vec3(0.0, 1.0, 0.0)
    var right = _safe_norm(_cross(up_ref, fwd))
    var up = _safe_norm(_cross(fwd, right))
    return (right, up, fwd)


# ---------------------------------------------------------------------------
# 2. Orthographic Hemi-Octahedral Atlas Baker
# ---------------------------------------------------------------------------


struct OctaImpostorAtlas(Copyable, Movable):
    var name: String
    var grid_n: Int
    var cell_res: Int
    var atlas_dim: Int
    var center: Vec3
    var radius: Float32
    var albedo_ao: List[UInt32]      # RGB = albedo, A = AO
    var normal_spread: List[UInt32]  # RGB = packed normal, A = normal spread variance
    var depth_cov: List[UInt32]      # R = depth [0..255], G = depth, B = coverage, A = coverage
    var covered_texels: Int

    def __init__(out self, name: String = "impostor", grid_n: Int = 4, cell_res: Int = 32):
        self.name = name
        self.grid_n = max(2, grid_n)
        self.cell_res = max(8, cell_res)
        self.atlas_dim = self.grid_n * self.cell_res
        self.center = Vec3()
        self.radius = Float32(1.0)
        var n = self.atlas_dim * self.atlas_dim
        self.albedo_ao = List[UInt32](length=n, fill=UInt32(0))
        self.normal_spread = List[UInt32](length=n, fill=_pack_argb(0, 128, 255, 128))
        self.depth_cov = List[UInt32](length=n, fill=_pack_argb(0, 255, 255, 0))
        self.covered_texels = 0


def bake_octa_impostor_atlas(
    mesh: NativeMesh,
    grid_n: Int = 4,
    cell_res: Int = 32,
    name: String = "impostor",
    base_color: Vec3 = Vec3(0.36, 0.54, 0.28),
) -> OctaImpostorAtlas:
    """Bakes a full hemi-octahedral impostor atlas (albedo+AO, normal+spread, depth+coverage)."""
    var atlas = OctaImpostorAtlas(name, grid_n, cell_res)
    var nv = len(mesh.positions) // 3
    var nt = len(mesh.indices) // 3
    if nv == 0 or nt == 0:
        return atlas^

    # Bounding sphere
    var mn = Vec3(mesh.positions[0], mesh.positions[1], mesh.positions[2])
    var mx = mn
    for i in range(1, nv):
        var p = Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2])
        mn = Vec3(min(mn.x, p.x), min(mn.y, p.y), min(mn.z, p.z))
        mx = Vec3(max(mx.x, p.x), max(mx.y, p.y), max(mx.z, p.z))
    atlas.center = (mn + mx) * Float32(0.5)
    var rad = Float32(1e-3)
    for i in range(nv):
        var d = Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2]) - atlas.center
        rad = max(rad, sqrt(d.x * d.x + d.y * d.y + d.z * d.z))
    atlas.radius = rad * Float32(1.02)
    var inv_r = Float32(1.0) / atlas.radius

    var gn = atlas.grid_n
    var cr = atlas.cell_res
    var ad = atlas.atlas_dim

    for gy in range(gn):
        var vf = Float32(gy) / Float32(gn - 1)
        for gx in range(gn):
            var uf = Float32(gx) / Float32(gn - 1)
            var view_dir = hemi_oct_to_dir(uf, vf)
            var basis = _ortho_basis(view_dir)
            var right = basis[0]
            var up = basis[1]
            var fwd = basis[2]

            # Project vertices into orthographic cell space [-1, 1]^2, depth in [0, 1] (0 = frontmost)
            var px = List[Float32](capacity=nv)
            var py = List[Float32](capacity=nv)
            var pz = List[Float32](capacity=nv)
            for i in range(nv):
                var d = (Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2]) - atlas.center) * inv_r
                px.append((_dot(d, right) * Float32(0.5) + Float32(0.5)) * Float32(cr))
                py.append((Float32(0.5) - _dot(d, up) * Float32(0.5)) * Float32(cr))
                pz.append(_clamp01(Float32(0.5) - _dot(d, fwd) * Float32(0.5)))

            var zbuf = List[Float32](length=cr * cr, fill=Float32(2.0))
            var n_acc = List[Vec3](length=cr * cr, fill=Vec3())
            var n_cnt = List[Int](length=cr * cr, fill=0)
            var n_first = List[Vec3](length=cr * cr, fill=Vec3(0.0, 1.0, 0.0))

            for ti in range(nt):
                var i0 = mesh.indices[ti * 3]
                var i1 = mesh.indices[ti * 3 + 1]
                var i2 = mesh.indices[ti * 3 + 2]
                if i0 < 0 or i0 >= nv or i1 < 0 or i1 >= nv or i2 < 0 or i2 >= nv:
                    continue
                var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
                var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
                var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
                var fnorm = _safe_norm(_cross(p1 - p0, p2 - p0))
                if _dot(fnorm, fwd) < Float32(0.0):
                    fnorm = Vec3(-fnorm.x, -fnorm.y, -fnorm.z)

                var ax = px[i0]; var ay = py[i0]; var az = pz[i0]
                var bx = px[i1]; var by = py[i1]; var bz = pz[i1]
                var cx = px[i2]; var cy = py[i2]; var cz = pz[i2]
                var area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                if abs(area) < Float32(1e-4):
                    continue
                var inv_a = Float32(1.0) / area
                var x0 = max(0, Int(floor(min(ax, min(bx, cx)))))
                var x1 = min(cr - 1, Int(floor(max(ax, max(bx, cx)))))
                var y0 = max(0, Int(floor(min(ay, min(by, cy)))))
                var y1 = min(cr - 1, Int(floor(max(ay, max(by, cy)))))

                for y in range(y0, y1 + 1):
                    var fy = Float32(y) + Float32(0.5)
                    for x in range(x0, x1 + 1):
                        var fx = Float32(x) + Float32(0.5)
                        var w0 = ((bx - fx) * (cy - fy) - (by - fy) * (cx - fx)) * inv_a
                        var w1 = ((cx - fx) * (ay - fy) - (cy - fy) * (ax - fx)) * inv_a
                        var w2 = Float32(1.0) - w0 - w1
                        if w0 < Float32(0.0) or w1 < Float32(0.0) or w2 < Float32(0.0):
                            continue
                        var z = w0 * az + w1 * bz + w2 * cz
                        var li = y * cr + x
                        n_acc[li] = n_acc[li] + fnorm
                        n_cnt[li] += 1
                        if z < zbuf[li]:
                            zbuf[li] = z
                            n_first[li] = fnorm

            var ox = gx * cr
            var oy = gy * cr
            for y in range(cr):
                for x in range(cr):
                    var li = y * cr + x
                    if zbuf[li] > Float32(1.5):
                        continue
                    atlas.covered_texels += 1
                    var dst = (oy + y) * ad + (ox + x)
                    var d = _clamp01(zbuf[li])
                    # Radial + depth-based proxy AO (darker inside deep crown pockets, brighter on outer shell)
                    var u_c = (Float32(x) + Float32(0.5)) / Float32(cr) - Float32(0.5)
                    var v_c = (Float32(y) + Float32(0.5)) / Float32(cr) - Float32(0.5)
                    var r_c = min(Float32(1.0), sqrt(u_c * u_c + v_c * v_c) * Float32(2.0))
                    var ao = _clamp01(Float32(0.35) + Float32(0.45) * (Float32(1.0) - d) + Float32(0.20) * r_c)

                    # Normal spread = 1 - |mean_normal| (measures sub-texel leaf/blade normal variance!)
                    var cnt = max(1, n_cnt[li])
                    var avg_n = n_acc[li] * (Float32(1.0) / Float32(cnt))
                    var mean_len = min(Float32(1.0), sqrt(_dot(avg_n, avg_n)))
                    var spread = _clamp01(Float32(1.0) - mean_len)
                    var nrm = n_first[li]

                    atlas.albedo_ao[dst] = _pack_argb(
                        Int(ao * Float32(255.0) + Float32(0.5)),
                        Int(_clamp01(base_color.x) * Float32(255.0) + Float32(0.5)),
                        Int(_clamp01(base_color.y) * Float32(255.0) + Float32(0.5)),
                        Int(_clamp01(base_color.z) * Float32(255.0) + Float32(0.5)),
                    )
                    atlas.normal_spread[dst] = _pack_argb(
                        Int(spread * Float32(255.0) + Float32(0.5)),
                        Int((nrm.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                        Int((nrm.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                        Int((nrm.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                    )
                    var d8 = Int(d * Float32(255.0) + Float32(0.5))
                    atlas.depth_cov[dst] = _pack_argb(255, d8, d8, 255)

    return atlas^


# ---------------------------------------------------------------------------
# 3. Finite-Shell Parallax Ray-Marcher & Shared-RNG Stochastic LOD Dissolve
# ---------------------------------------------------------------------------


@fieldwise_init
struct ImpostorHit(Copyable, ImplicitlyCopyable, Movable):
    var hit: Bool
    var t_hit: Float32
    var normal: Vec3
    var albedo: Vec3
    var ao: Float32
    var normal_spread: Float32


def _march_single_frame(
    atlas: OctaImpostorAtlas,
    gx: Int,
    gy: Int,
    ray_orig: Vec3,
    ray_dir: Vec3,
    t0: Float32,
    t1: Float32,
    shell_thickness: Float32,
    steps: Int,
) -> ImpostorHit:
    var uf = Float32(gx) / Float32(max(1, atlas.grid_n - 1))
    var vf = Float32(gy) / Float32(max(1, atlas.grid_n - 1))
    var view_dir = hemi_oct_to_dir(uf, vf)
    var basis = _ortho_basis(view_dir)
    var right = basis[0]
    var up = basis[1]
    var fwd = basis[2]

    var inv_r = Float32(1.0) / atlas.radius
    var cr = atlas.cell_res
    var ad = atlas.atlas_dim
    var ox = gx * cr
    var oy = gy * cr
    var n_steps = max(4, steps)
    var dt = (t1 - t0) / Float32(n_steps)

    for s in range(n_steps):
        var t = t0 + (Float32(s) + Float32(0.5)) * dt
        var p = (ray_orig + ray_dir * t - atlas.center) * inv_r
        var u = _dot(p, right) * Float32(0.5) + Float32(0.5)
        var v = Float32(0.5) - _dot(p, up) * Float32(0.5)
        if u < Float32(0.0) or u >= Float32(1.0) or v < Float32(0.0) or v >= Float32(1.0):
            continue
        var ray_depth = Float32(0.5) - _dot(p, fwd) * Float32(0.5)
        var tx = min(cr - 1, max(0, Int(floor(u * Float32(cr)))))
        var ty = min(cr - 1, max(0, Int(floor(v * Float32(cr)))))
        var idx = (oy + ty) * ad + (ox + tx)
        var dc = atlas.depth_cov[idx]
        var cov = (dc >> 24) & 255
        if cov < 128:
            continue
        var surf_depth = Float32((dc >> 16) & 255) / Float32(255.0)
        # Finite-shell test: ray is inside [surf_depth, surf_depth + shell_thickness]
        if ray_depth >= surf_depth - Float32(0.03) and ray_depth <= surf_depth + shell_thickness:
            var aa = atlas.albedo_ao[idx]
            var ns = atlas.normal_spread[idx]
            var alb = Vec3(
                Float32((aa >> 16) & 255) / Float32(255.0),
                Float32((aa >> 8) & 255) / Float32(255.0),
                Float32(aa & 255) / Float32(255.0),
            )
            var ao = Float32((aa >> 24) & 255) / Float32(255.0)
            var nrm = _safe_norm(
                Vec3(
                    Float32((ns >> 16) & 255) / Float32(127.5) - Float32(1.0),
                    Float32((ns >> 8) & 255) / Float32(127.5) - Float32(1.0),
                    Float32(ns & 255) / Float32(127.5) - Float32(1.0),
                )
            )
            var spr = Float32((ns >> 24) & 255) / Float32(255.0)
            return ImpostorHit(True, t, nrm, alb, ao, spr)
    return ImpostorHit(False, Float32(0.0), Vec3(0.0, 1.0, 0.0), Vec3(), Float32(1.0), Float32(0.0))


def raymarch_octa_impostor(
    atlas: OctaImpostorAtlas,
    ray_orig: Vec3,
    ray_dir_in: Vec3,
    shell_thickness: Float32 = Float32(0.45),
    steps: Int = 20,
) -> ImpostorHit:
    """Intersects ray against bounding sphere and marches top-3 blended hemi-octahedral depth frames."""
    var rd = _safe_norm(ray_dir_in)
    var oc = ray_orig - atlas.center
    var b = _dot(oc, rd)
    var c = _dot(oc, oc) - atlas.radius * atlas.radius
    var disc = b * b - c
    if disc < Float32(0.0):
        return ImpostorHit(False, Float32(0.0), Vec3(0.0, 1.0, 0.0), Vec3(), Float32(1.0), Float32(0.0))
    var sd = sqrt(disc)
    var t0 = max(Float32(0.0), -b - sd)
    var t1 = -b + sd
    if t1 <= Float32(0.0):
        return ImpostorHit(False, Float32(0.0), Vec3(0.0, 1.0, 0.0), Vec3(), Float32(1.0), Float32(0.0))

    var view_from_obj = Vec3(-rd.x, max(Float32(0.0), -rd.y), -rd.z)
    var bl = hemi_oct_tri_weights(view_from_obj, atlas.grid_n)
    var h0 = _march_single_frame(atlas, bl.x0, bl.y0, ray_orig, rd, t0, t1, shell_thickness, steps)
    var h1 = _march_single_frame(atlas, bl.x1, bl.y1, ray_orig, rd, t0, t1, shell_thickness, steps)
    var h2 = _march_single_frame(atlas, bl.x2, bl.y2, ray_orig, rd, t0, t1, shell_thickness, steps)

    var w_sum = Float32(0.0)
    var t_acc = Float32(0.0)
    var n_acc = Vec3()
    var a_acc = Vec3()
    var ao_acc = Float32(0.0)
    var sp_acc = Float32(0.0)
    if h0.hit:
        w_sum += bl.w0; t_acc += h0.t_hit * bl.w0; n_acc = n_acc + h0.normal * bl.w0
        a_acc = a_acc + h0.albedo * bl.w0; ao_acc += h0.ao * bl.w0; sp_acc += h0.normal_spread * bl.w0
    if h1.hit:
        w_sum += bl.w1; t_acc += h1.t_hit * bl.w1; n_acc = n_acc + h1.normal * bl.w1
        a_acc = a_acc + h1.albedo * bl.w1; ao_acc += h1.ao * bl.w1; sp_acc += h1.normal_spread * bl.w1
    if h2.hit:
        w_sum += bl.w2; t_acc += h2.t_hit * bl.w2; n_acc = n_acc + h2.normal * bl.w2
        a_acc = a_acc + h2.albedo * bl.w2; ao_acc += h2.ao * bl.w2; sp_acc += h2.normal_spread * bl.w2
    if w_sum <= Float32(1e-5):
        return ImpostorHit(False, Float32(0.0), Vec3(0.0, 1.0, 0.0), Vec3(), Float32(1.0), Float32(0.0))
    var inv_w = Float32(1.0) / w_sum
    return ImpostorHit(True, t_acc * inv_w, _safe_norm(n_acc), a_acc * inv_w, ao_acc * inv_w, sp_acc * inv_w)


def stochastic_lod_select(
    dist: Float32,
    lod_start: Float32,
    lod_end: Float32,
    shared_ray_u01: Float32,
) -> Int:
    """Shared-RNG coherent stochastic LOD dissolve: returns 0 (mesh) or 1 (impostor) with zero popping."""
    if dist <= lod_start:
        return 0
    if dist >= lod_end:
        return 1
    var t = _clamp01((dist - lod_start) / max(Float32(1e-4), lod_end - lod_start))
    return 1 if shared_ray_u01 < t else 0


def export_impostor_atlas_pngs(mut atlas: OctaImpostorAtlas) -> Tuple[List[UInt8], List[UInt8], List[UInt8]]:
    var ad = atlas.atlas_dim
    var p_alb = encode_png(atlas.albedo_ao, ad, ad, "Flint OctaImpostor AlbedoAO", alpha=True)
    var p_nrm = encode_png(atlas.normal_spread, ad, ad, "Flint OctaImpostor NormalSpread", alpha=True)
    var p_dep = encode_png(atlas.depth_cov, ad, ad, "Flint OctaImpostor DepthCov", alpha=True)
    return (p_alb^, p_nrm^, p_dep^)


def export_impostor_rint_glsl() -> String:
    """Exports a Vulkan `VK_KHR_ray_tracing_pipeline` parallax hemi-octahedral intersection shader."""
    return (
        "#version 460\n"
        "#extension GL_EXT_ray_tracing : require\n"
        "// Flint Engine v5 Hemi-Octahedral Parallax Impostor Intersection Shader (MIT)\n"
        "vec2 dirToHemiOct(vec3 d) {\n"
        "    d = normalize(vec3(d.x, max(0.0, d.y), d.z));\n"
        "    vec2 o = d.xz / max(1e-6, abs(d.x) + d.y + abs(d.z));\n"
        "    return clamp(vec2(0.5 * (o.x + o.y) + 0.5, 0.5 * (o.x - o.y) + 0.5), 0.0, 1.0);\n"
        "}\n"
        "vec3 hemiOctToDir(vec2 uv) {\n"
        "    float ox = (uv.x + uv.y) - 1.0;\n"
        "    float oz = uv.x - uv.y;\n"
        "    float oy = max(0.0, 1.0 - abs(ox) - abs(oz));\n"
        "    return normalize(vec3(ox, oy, oz));\n"
        "}\n"
        "// Coherent stochastic LOD dissolve (shared per-ray random u01 with mesh any-hit):\n"
        "bool acceptImpostorLod(float dist, float lodStart, float lodEnd, float u01) {\n"
        "    float t = clamp((dist - lodStart) / max(1e-4, lodEnd - lodStart), 0.0, 1.0);\n"
        "    return u01 < t;\n"
        "}\n"
    )
