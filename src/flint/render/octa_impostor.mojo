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
from std.math import abs, exp, floor, log, max, min, sqrt

from flint.assets.image import encode_png
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.render.spirv import (
    MODEL_FRAGMENT,
    MODEL_VERTEX,
    OP_LOAD,
    OP_STORE,
    STORAGE_INPUT,
    STORAGE_OUTPUT,
    emit,
)
from flint.render.shader_dsl import (
    GpuF32,
    GpuU32,
    GpuVec3,
    ShaderDsl,
    abs_f,
    clamp_f,
    max_f,
    select_f,
)
from flint.render.aaa_visbuffer import (
    AAA_INSTANCE_WORDS,
    AAA_MAX_BINDLESS,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_GLOBALS,
    BIND_AAA_INSTANCES,
    BIND_AAA_MATERIALS,
)
from flint.render.aaa_bsdf import AAA_MATERIAL_WORDS


@always_inline
def _srgb8_to_lin(v: UInt8) -> Float32:
    var x = Float32(Int(v)) * Float32(1.0 / 255.0)
    if x <= Float32(0.04045):
        return x * Float32(1.0 / 12.92)
    return exp(Float32(2.4) * log((x + Float32(0.055)) * Float32(1.0 / 1.055)))


@always_inline
def _lin_to_srgb8(x: Float32) -> Int:
    var c = max(Float32(0.0), min(Float32(1.0), x))
    var s = c * Float32(12.92) if c <= Float32(0.0031308) else Float32(1.055) * exp(Float32(1.0 / 2.4) * log(c)) - Float32(0.055)
    return max(0, min(255, Int(s * Float32(255.0) + Float32(0.5))))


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

    # Linear vertex-color table (ported from legacy `sota_geometry_impostor` into unified `octa_impostor`):
    # multiplies `base_color` by mesh linear vertex colours when present (RGBA8 sRGB->linear).
    var has_vcol = len(mesh.colors) >= nv * 4
    var vcol = List[Vec3](capacity=nv)
    for i in range(nv):
        if has_vcol:
            var vr = _srgb8_to_lin(mesh.colors[i * 4])
            var vg = _srgb8_to_lin(mesh.colors[i * 4 + 1])
            var vb = _srgb8_to_lin(mesh.colors[i * 4 + 2])
            vcol.append(Vec3(base_color.x * vr, base_color.y * vg, base_color.z * vb))
        else:
            vcol.append(base_color)
    var has_nrm = len(mesh.normals) >= nv * 3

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
            var colb = List[Vec3](length=cr * cr, fill=base_color)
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
                        var snorm = fnorm
                        if has_nrm:
                            snorm = _safe_norm(
                                Vec3(
                                    mesh.normals[i0 * 3] * w0 + mesh.normals[i1 * 3] * w1 + mesh.normals[i2 * 3] * w2,
                                    mesh.normals[i0 * 3 + 1] * w0 + mesh.normals[i1 * 3 + 1] * w1 + mesh.normals[i2 * 3 + 1] * w2,
                                    mesh.normals[i0 * 3 + 2] * w0 + mesh.normals[i1 * 3 + 2] * w1 + mesh.normals[i2 * 3 + 2] * w2,
                                )
                            )
                            if _dot(snorm, fwd) < Float32(0.0):
                                snorm = Vec3(-snorm.x, -snorm.y, -snorm.z)
                        n_acc[li] = n_acc[li] + snorm
                        n_cnt[li] += 1
                        if z < zbuf[li]:
                            zbuf[li] = z
                            n_first[li] = snorm
                            colb[li] = vcol[i0] * w0 + vcol[i1] * w1 + vcol[i2] * w2

            # 3-ring edge dilation of colour & normal into empty border texels so bilinear filtering never bleeds black!
            var cov = List[Bool](length=cr * cr, fill=False)
            var filled = List[Bool](length=cr * cr, fill=False)
            for i in range(cr * cr):
                var is_cov = zbuf[i] <= Float32(1.5)
                cov[i] = is_cov
                filled[i] = is_cov
            for _ in range(3):
                var nxt = filled.copy()
                for y in range(cr):
                    for x in range(cr):
                        var k = y * cr + x
                        if filled[k]:
                            continue
                        var acc_c = Vec3(0.0, 0.0, 0.0)
                        var acc_n = Vec3(0.0, 0.0, 0.0)
                        var cnt_d = 0
                        for dy in range(-1, 2):
                            for dx in range(-1, 2):
                                var qx = x + dx
                                var qy = y + dy
                                if qx < 0 or qy < 0 or qx >= cr or qy >= cr:
                                    continue
                                var q = qy * cr + qx
                                if filled[q]:
                                    acc_c = acc_c + colb[q]
                                    acc_n = acc_n + n_first[q]
                                    cnt_d += 1
                        if cnt_d > 0:
                            colb[k] = acc_c * (Float32(1.0) / Float32(cnt_d))
                            n_first[k] = _safe_norm(acc_n)
                            nxt[k] = True
                filled = nxt^

            var ox = gx * cr
            var oy = gy * cr
            for y in range(cr):
                for x in range(cr):
                    var li = y * cr + x
                    if not filled[li]:
                        continue
                    var dst = (oy + y) * ad + (ox + x)
                    var c_lin = colb[li]
                    var r8 = _lin_to_srgb8(c_lin.x) if has_vcol else Int(_clamp01(c_lin.x) * Float32(255.0) + Float32(0.5))
                    var g8 = _lin_to_srgb8(c_lin.y) if has_vcol else Int(_clamp01(c_lin.y) * Float32(255.0) + Float32(0.5))
                    var b8 = _lin_to_srgb8(c_lin.z) if has_vcol else Int(_clamp01(c_lin.z) * Float32(255.0) + Float32(0.5))
                    var nrm = n_first[li]
                    if cov[li]:
                        atlas.covered_texels += 1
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

                        atlas.albedo_ao[dst] = _pack_argb(
                            Int(ao * Float32(255.0) + Float32(0.5)), r8, g8, b8
                        )
                        atlas.normal_spread[dst] = _pack_argb(
                            Int(spread * Float32(255.0) + Float32(0.5)),
                            Int((nrm.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                            Int((nrm.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                            Int((nrm.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                        )
                        var d8 = Int(d * Float32(255.0) + Float32(0.5))
                        atlas.depth_cov[dst] = _pack_argb(255, d8, d8, 255)
                    else:
                        # Dilated margin texel: valid RGB & normal, zero coverage alpha
                        atlas.albedo_ao[dst] = _pack_argb(0, r8, g8, b8)
                        atlas.normal_spread[dst] = _pack_argb(
                            0,
                            Int((nrm.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                            Int((nrm.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                            Int((nrm.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                        )
                        atlas.depth_cov[dst] = _pack_argb(0, 255, 255, 0)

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


# ---------------------------------------------------------------------------
# 4. Pure-Mojo `ShaderDsl` VisBuffer64 Hemi-Octahedral Impostor Pipeline
# ---------------------------------------------------------------------------


def impostor_visbuffer_vertex_shader() -> List[UInt32]:
    """Pure-Mojo `ShaderDsl` VisBuffer64 vertex shader for hemi-octahedral billboard impostors.

    Reads instance world transform (`BIND_AAA_INSTANCES[inst_id * AAA_INSTANCE_WORDS]`) and camera
    basis (`BIND_AAA_GLOBALS`), generates a camera-facing quad (`6` vertices per instance), maps
    the object-space view direction to the nearest hemi-octahedral atlas cell `(gx, gy)`, and emits
    `(atlas_uv, inst_id, mat_id)` for `impostor_visbuffer_fragment_shader`.

    Push constants:
      - `push[0]`: first_instance_id (UInt32)
      - `push[1]`: grid_n (UInt32, e.g. 4 or 8)
      - `push[2]`: impostor_radius_f32 (Float32)
      - `push[3]`: bindless_depth_cov_slot (UInt32)
      - `push[4]`: meshlet_id_base (UInt32)
    """
    var dsl = ShaderDsl(exec_model=MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
    var b_inst = dsl.buffer[AAA_INSTANCE_WORDS](BIND_AAA_INSTANCES)
    var b_glob = dsl.buffer[1](BIND_AAA_GLOBALS)

    var raw = dsl.raw_module()
    var out_uv = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_vec2, location=0, flat=False)
    var out_vis = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_uvec2, location=1, flat=True)
    var out_slot = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_uint, location=2, flat=True)

    var vtx_id = GpuU32(dsl.mod_addr, raw[].vertex_index())
    var inst_slot = GpuU32(dsl.mod_addr, raw[].instance_index())
    var inst_id = dsl.push_u32(0) + inst_slot
    var grid_n_u = dsl.push_u32(1)
    var grid_n_f = max_f(grid_n_u.to_f32(), Float32(2.0))
    var radius = max_f(dsl.push_f32(2), Float32(0.05))
    var tex_slot = dsl.push_u32(3)
    var ml_id = dsl.push_u32(4)

    var ibase = b_inst.base_word(inst_id)
    # World center from column 3 of instance model matrix (`words 12..14`)
    var cx = b_inst.load_f32(ibase + UInt32(12))
    var cy = b_inst.load_f32(ibase + UInt32(13))
    var cz = b_inst.load_f32(ibase + UInt32(14))
    var mat_id = b_inst.load_u32(ibase + UInt32(32))

    # Camera position & basis from `BIND_AAA_GLOBALS` (`[32..34]` pos, `[40..42]` right, `[44..46]` up)
    var cam_x = b_glob.load_f32(dsl.u32(32))
    var cam_y = b_glob.load_f32(dsl.u32(33))
    var cam_z = b_glob.load_f32(dsl.u32(34))
    var rgt = GpuVec3(b_glob.load_f32(dsl.u32(40)), b_glob.load_f32(dsl.u32(41)), b_glob.load_f32(dsl.u32(42))).normalized()
    var up_v = GpuVec3(b_glob.load_f32(dsl.u32(44)), b_glob.load_f32(dsl.u32(45)), b_glob.load_f32(dsl.u32(46))).normalized()

    # Quad corner from `vtx_id % 6`: (0=(-1,-1), 1=(1,-1), 2=(1,1), 3=(-1,-1), 4=(1,1), 5=(-1,1))
    var c_idx = vtx_id % UInt32(6)
    var is_r = c_idx.eq(UInt32(1)) | c_idx.eq(UInt32(2)) | c_idx.eq(UInt32(4))
    var is_t = c_idx.eq(UInt32(2)) | c_idx.eq(UInt32(4)) | c_idx.eq(UInt32(5))
    var qx = select_f(is_r, dsl.f32(1.0), dsl.f32(-1.0))
    var qy = select_f(is_t, dsl.f32(1.0), dsl.f32(-1.0))
    var lu = select_f(is_r, dsl.f32(1.0), dsl.f32(0.0))
    var lv = select_f(is_t, dsl.f32(0.0), dsl.f32(1.0))

    var wp = GpuVec3(
        cx + (rgt.x() * qx + up_v.x() * qy) * radius,
        cy + (rgt.y() * qx + up_v.y() * qy) * radius,
        cz + (rgt.z() * qx + up_v.z() * qy) * radius,
    )
    var vp = b_glob.load_mat4(dsl.u32(0))
    var clip = vp.mul_point(wp)
    var jit_x = b_glob.load_f32(dsl.u32(101))
    var jit_y = b_glob.load_f32(dsl.u32(102))
    raw[].write_clip_position(
        (clip.x() + jit_x * clip.w()).id,
        (clip.y() + jit_y * clip.w()).id,
        clip.z().id,
        clip.w().id,
    )

    # Hemi-octahedral view cell selection from camera-to-object view direction
    var view_d = GpuVec3(cam_x - cx, max_f(cam_y - cy, Float32(0.0)), cam_z - cz).normalized()
    var l1 = max_f(abs_f(view_d.x()) + view_d.y() + abs_f(view_d.z()), Float32(1e-6))
    var ox = view_d.x() / l1
    var oz = view_d.z() / l1
    var ho_u = clamp_f(Float32(0.5) * (ox + oz) + Float32(0.5), Float32(0.0), Float32(0.9999))
    var ho_v = clamp_f(Float32(0.5) * (ox - oz) + Float32(0.5), Float32(0.0), Float32(0.9999))
    var cell_x = GpuF32(dsl.mod_addr, raw[].ffloor((ho_u * grid_n_f).id))
    var cell_y = GpuF32(dsl.mod_addr, raw[].ffloor((ho_v * grid_n_f).id))
    var inv_gn = Float32(1.0) / grid_n_f
    var atlas_u = (cell_x + lu) * inv_gn
    var atlas_v = (cell_y + lv) * inv_gn

    # Pack VisBuffer64 payload matching `aaa_visbuffer.mojo` (`vis0 = inst_lo<<22 | (ml+1)`, `vis1 = mat<<16 | inst_hi<<8 | tri`)
    var inst_lo = inst_id & UInt32(0x3FF)
    var inst_hi = (inst_id >> UInt32(10)) & UInt32(0xFF)
    var vis0 = (inst_lo << UInt32(22)) | ((ml_id + UInt32(1)) & UInt32(0x3FFFFF))
    var vis1 = ((mat_id & UInt32(0xFFFF)) << UInt32(16)) | (inst_hi << UInt32(8))

    emit(raw[].code, OP_STORE, out_uv[1], raw[].vec2(atlas_u.id, atlas_v.id))
    emit(raw[].code, OP_STORE, out_vis[1], raw[].uvec2(vis0.id, vis1.id))
    emit(raw[].code, OP_STORE, out_slot[1], tex_slot.id)
    return dsl.finish()


def impostor_visbuffer_fragment_shader() -> List[UInt32]:
    """Pure-Mojo `ShaderDsl` VisBuffer64 fragment shader for hemi-octahedral impostors.

    Samples the bindless impostor atlas alpha/coverage channel at `in_uv`, discards transparent
    silhouette fragments (`OpKill` when `alpha < 0.5`), and writes the `R32G32_UINT` VisBuffer64
    payload directly into the active unified VisBuffer render pass.
    """
    var dsl = ShaderDsl(
        exec_model=MODEL_FRAGMENT,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
    )
    var b_mats = dsl.buffer[AAA_MATERIAL_WORDS](BIND_AAA_MATERIALS)
    var raw = dsl.raw_module()
    var bindless_arr = raw[].bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)

    var in_uv = raw[].add_stage_io(STORAGE_INPUT, raw[].type_vec2, location=0, flat=False)
    var in_vis = raw[].add_stage_io(STORAGE_INPUT, raw[].type_uvec2, location=1, flat=True)
    var in_slot = raw[].add_stage_io(STORAGE_INPUT, raw[].type_uint, location=2, flat=True)
    var out_vis = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_uvec2, location=0, flat=False)

    var uv_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_vec2, uv_id, in_uv[1])
    var vis_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_uvec2, vis_id, in_vis[1])
    var slot_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_uint, slot_id, in_slot[1])

    var slot_u = GpuU32(dsl.mod_addr, slot_id)
    var vis1 = GpuU32(dsl.mod_addr, raw[].extract_u(vis_id, 1))
    var mat_id = vis1 >> UInt32(16)
    var m_w24 = b_mats.load_u32(b_mats.base_word(mat_id) + UInt32(24))
    var mat_alb_slot = m_w24 & UInt32(0xFFFF)
    var use_slot = dsl.var_u32(slot_u)
    dsl.if_then(slot_u.ge(UInt32(AAA_MAX_BINDLESS)))
    use_slot.set(mat_alb_slot)
    dsl.end_if()

    var eff_slot = use_slot.get()
    dsl.if_then(eff_slot.lt(UInt32(AAA_MAX_BINDLESS)))
    var tex_rgba = raw[].sample_bindless_lod(bindless_arr, eff_slot.id, uv_id, raw[].float(0.0))
    var alpha = GpuF32(dsl.mod_addr, raw[].extract_f(tex_rgba, 3))
    raw[].discard_if(alpha.lt(Float32(0.5)).id)
    dsl.end_if()

    emit(raw[].code, OP_STORE, out_vis[1], vis_id)
    return dsl.finish()
