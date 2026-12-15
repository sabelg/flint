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
    between full-detail meshes and impostors, plus 100% Pure-Mojo SPIR-V 3-frame parallax
    VisBuffer, Normal/AO resolve, and VSM shadow-caster pipelines.
"""
from std.collections import List
from std.math import abs, exp, floor, log, max, min, sqrt

from flint.assets.image import encode_png
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.render.spirv import (
    AaaSpirvModule,
    MODEL_FRAGMENT,
    MODEL_GL_COMPUTE,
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
    min_f,
    select_f,
)
from flint.render.aaa_visbuffer import (
    AAA_IMPOSTOR_MESHLET_SENTINEL,
    AAA_INSTANCE_WORDS,
    AAA_MAX_BINDLESS,
    AAA_ORTHO_HEIGHT_WORD,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_CLUSTERS,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_INSTANCES,
    BIND_AAA_MATERIALS,
    BIND_AAA_POST_SCRATCH,
    BIND_AAA_VIS_TEX,
    BIND_AAA_VSM_TABLE,
    BIND_AAA_VSM_TEX,
    emit_camera_ray,
    emit_decode_instance_tint_rgb_spv,
    emit_mat4_mul_point,
    emit_vec3_dot,
    emit_vec3_normalize,
)
from flint.render.aaa_clustered_lights import (
    AAA_CLUSTER_COUNTS_BASE,
    AAA_CLUSTER_INDICES_BASE,
    AAA_CLUSTER_LIGHTS_BASE,
    AAA_CLUSTER_LIGHT_WORDS,
    AAA_CLUSTER_X,
    AAA_CLUSTER_Y,
    AAA_CLUSTER_Z,
    AAA_LIGHT_SPOT,
    AAA_MAX_LIGHTS_PER_CLUSTER,
)
from flint.render.aaa_npr_cel import (
    AAA_CEL_ENTRY_WORDS,
    AAA_GLOBALS_CEL_COUNT_WORD,
    AAA_GLOBALS_CEL_TABLE_WORD,
    AAA_MAX_CEL_MATERIALS,
)
from flint.render.aaa_vsm import emit_vsm_pcss_shadow
from flint.render.aaa_bsdf import AAA_MATERIAL_WORDS
from flint.render.aaa_sky_atmosphere import emit_oct_encode_normal_spv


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


@always_inline
def _wrap_uv_texel(u: Float32, v: Float32, w: Int, h: Int) -> Tuple[Int, Int, Int, Int, Float32, Float32]:
    var wu = u - floor(u)
    var wv = v - floor(v)
    var fx = wu * Float32(w) - Float32(0.5)
    var fy = wv * Float32(h) - Float32(0.5)
    var x0 = Int(floor(fx))
    var y0 = Int(floor(fy))
    var tx = fx - Float32(x0)
    var ty = fy - Float32(y0)
    var ix0 = ((x0 % w) + w) % w
    var iy0 = ((y0 % h) + h) % h
    var ix1 = (ix0 + 1) % w
    var iy1 = (iy0 + 1) % h
    return (ix0, iy0, ix1, iy1, tx, ty)


def _sample_rgba8_bilinear_srgb(
    rgba: List[UInt8], w: Int, h: Int, u: Float32, v: Float32
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Bilinear RGBA8 lookup returning linear RGB (`_srgb8_to_lin`) and linear alpha in `[0, 1]` (#079)."""
    var c = _wrap_uv_texel(u, v, w, h)
    var i00 = (c[1] * w + c[0]) * 4
    var i10 = (c[1] * w + c[2]) * 4
    var i01 = (c[3] * w + c[0]) * 4
    var i11 = (c[3] * w + c[2]) * 4
    var tx = c[4]
    var ty = c[5]
    var w00 = (Float32(1.0) - tx) * (Float32(1.0) - ty)
    var w10 = tx * (Float32(1.0) - ty)
    var w01 = (Float32(1.0) - tx) * ty
    var w11 = tx * ty
    var r = (
        _srgb8_to_lin(rgba[i00]) * w00
        + _srgb8_to_lin(rgba[i10]) * w10
        + _srgb8_to_lin(rgba[i01]) * w01
        + _srgb8_to_lin(rgba[i11]) * w11
    )
    var g = (
        _srgb8_to_lin(rgba[i00 + 1]) * w00
        + _srgb8_to_lin(rgba[i10 + 1]) * w10
        + _srgb8_to_lin(rgba[i01 + 1]) * w01
        + _srgb8_to_lin(rgba[i11 + 1]) * w11
    )
    var b = (
        _srgb8_to_lin(rgba[i00 + 2]) * w00
        + _srgb8_to_lin(rgba[i10 + 2]) * w10
        + _srgb8_to_lin(rgba[i01 + 2]) * w01
        + _srgb8_to_lin(rgba[i11 + 2]) * w11
    )
    var a = (
        Float32(Int(rgba[i00 + 3])) * w00
        + Float32(Int(rgba[i10 + 3])) * w10
        + Float32(Int(rgba[i01 + 3])) * w01
        + Float32(Int(rgba[i11 + 3])) * w11
    ) * Float32(1.0 / 255.0)
    return (r, g, b, _clamp01(a))


def _sample_rgba8_bilinear_linear(
    rgba: List[UInt8], w: Int, h: Int, u: Float32, v: Float32
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Bilinear RGBA8 lookup returning linear `[0, 1]` channels (for tangent-space normal maps, #079)."""
    var c = _wrap_uv_texel(u, v, w, h)
    var i00 = (c[1] * w + c[0]) * 4
    var i10 = (c[1] * w + c[2]) * 4
    var i01 = (c[3] * w + c[0]) * 4
    var i11 = (c[3] * w + c[2]) * 4
    var tx = c[4]
    var ty = c[5]
    var w00 = (Float32(1.0) - tx) * (Float32(1.0) - ty)
    var w10 = tx * (Float32(1.0) - ty)
    var w01 = (Float32(1.0) - tx) * ty
    var w11 = tx * ty
    var inv255 = Float32(1.0 / 255.0)
    var r = (
        Float32(Int(rgba[i00])) * w00
        + Float32(Int(rgba[i10])) * w10
        + Float32(Int(rgba[i01])) * w01
        + Float32(Int(rgba[i11])) * w11
    ) * inv255
    var g = (
        Float32(Int(rgba[i00 + 1])) * w00
        + Float32(Int(rgba[i10 + 1])) * w10
        + Float32(Int(rgba[i01 + 1])) * w01
        + Float32(Int(rgba[i11 + 1])) * w11
    ) * inv255
    var b = (
        Float32(Int(rgba[i00 + 2])) * w00
        + Float32(Int(rgba[i10 + 2])) * w10
        + Float32(Int(rgba[i01 + 2])) * w01
        + Float32(Int(rgba[i11 + 2])) * w11
    ) * inv255
    var a = (
        Float32(Int(rgba[i00 + 3])) * w00
        + Float32(Int(rgba[i10 + 3])) * w10
        + Float32(Int(rgba[i01 + 3])) * w01
        + Float32(Int(rgba[i11 + 3])) * w11
    ) * inv255
    return (r, g, b, a)


def bake_octa_impostor_atlas(
    mesh: NativeMesh,
    grid_n: Int = 4,
    cell_res: Int = 32,
    name: String = "impostor",
    base_color: Vec3 = Vec3(0.36, 0.54, 0.28),
    albedo_atlas_rgba: List[UInt8] = List[UInt8](),
    atlas_w: Int = 0,
    atlas_h: Int = 0,
    alpha_cutoff: Float32 = Float32(0.35),
    normal_atlas_rgba: List[UInt8] = List[UInt8](),
) -> OctaImpostorAtlas:
    """Bakes a full hemi-octahedral impostor atlas (albedo+AO, normal+spread, depth+coverage),
    optionally sampling an alpha-cutout RGBA8 sprig albedo atlas (`albedo_atlas_rgba`) and
    tangent-space normal atlas (`normal_atlas_rgba`) via mesh UVs (`#079`)."""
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
    var has_uv = len(mesh.texcoords) >= nv * 2
    var has_tang = len(mesh.tangents) >= nv * 4
    var has_albedo_atlas = has_uv and atlas_w > 0 and atlas_h > 0 and len(albedo_atlas_rgba) >= atlas_w * atlas_h * 4
    var has_normal_atlas = has_uv and atlas_w > 0 and atlas_h > 0 and len(normal_atlas_rgba) >= atlas_w * atlas_h * 4
    var eff_cutoff = _clamp01(alpha_cutoff)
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

                # Precompute per-triangle UV-space tangent basis when sampling a tangent-space normal atlas
                var tri_t = Vec3(1.0, 0.0, 0.0)
                var tri_b = Vec3(0.0, 1.0, 0.0)
                if has_normal_atlas:
                    var u0 = mesh.texcoords[i0 * 2]
                    var v0 = mesh.texcoords[i0 * 2 + 1]
                    var du1 = mesh.texcoords[i1 * 2] - u0
                    var dv1 = mesh.texcoords[i1 * 2 + 1] - v0
                    var du2 = mesh.texcoords[i2 * 2] - u0
                    var dv2 = mesh.texcoords[i2 * 2 + 1] - v0
                    var det = du1 * dv2 - du2 * dv1
                    if abs(det) > Float32(1e-7):
                        var inv_det = Float32(1.0) / det
                        var e1 = p1 - p0
                        var e2 = p2 - p0
                        tri_t = _safe_norm((e1 * dv2 - e2 * dv1) * inv_det)
                        tri_b = _safe_norm((e2 * du1 - e1 * du2) * inv_det)
                    else:
                        var tb_fb = _ortho_basis(fnorm)
                        tri_t = tb_fb[0]
                        tri_b = tb_fb[1]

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
                        var tu = Float32(0.0)
                        var tv = Float32(0.0)
                        var tex_rgb = Vec3(1.0, 1.0, 1.0)
                        if has_albedo_atlas or has_normal_atlas:
                            tu = mesh.texcoords[i0 * 2] * w0 + mesh.texcoords[i1 * 2] * w1 + mesh.texcoords[i2 * 2] * w2
                            tv = mesh.texcoords[i0 * 2 + 1] * w0 + mesh.texcoords[i1 * 2 + 1] * w1 + mesh.texcoords[i2 * 2 + 1] * w2
                        if has_albedo_atlas:
                            var sa = _sample_rgba8_bilinear_srgb(albedo_atlas_rgba, atlas_w, atlas_h, tu, tv)
                            if sa[3] < eff_cutoff:
                                continue
                            tex_rgb = Vec3(sa[0], sa[1], sa[2])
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
                        if has_normal_atlas:
                            var sn = _sample_rgba8_bilinear_linear(normal_atlas_rgba, atlas_w, atlas_h, tu, tv)
                            var ts_x = sn[0] * Float32(2.0) - Float32(1.0)
                            var ts_y = sn[1] * Float32(2.0) - Float32(1.0)
                            var ts_z = max(Float32(0.05), sn[2] * Float32(2.0) - Float32(1.0))
                            var t_use: Vec3
                            var b_use: Vec3
                            if has_tang:
                                var t_raw = Vec3(
                                    mesh.tangents[i0 * 4] * w0 + mesh.tangents[i1 * 4] * w1 + mesh.tangents[i2 * 4] * w2,
                                    mesh.tangents[i0 * 4 + 1] * w0 + mesh.tangents[i1 * 4 + 1] * w1 + mesh.tangents[i2 * 4 + 1] * w2,
                                    mesh.tangents[i0 * 4 + 2] * w0 + mesh.tangents[i1 * 4 + 2] * w1 + mesh.tangents[i2 * 4 + 2] * w2,
                                )
                                var t_sign = Float32(-1.0) if (
                                    mesh.tangents[i0 * 4 + 3] * w0 + mesh.tangents[i1 * 4 + 3] * w1 + mesh.tangents[i2 * 4 + 3] * w2
                                ) < Float32(0.0) else Float32(1.0)
                                t_use = _safe_norm(t_raw - snorm * _dot(t_raw, snorm))
                                b_use = _safe_norm(_cross(snorm, t_use)) * t_sign
                            else:
                                t_use = _safe_norm(tri_t - snorm * _dot(tri_t, snorm))
                                var b_orth = tri_b - snorm * _dot(tri_b, snorm) - t_use * _dot(tri_b, t_use)
                                b_use = _safe_norm(b_orth) if _dot(b_orth, b_orth) > Float32(1e-6) else _safe_norm(_cross(snorm, t_use))
                            snorm = _safe_norm(t_use * ts_x + b_use * ts_y + snorm * ts_z)
                            if _dot(snorm, fwd) < Float32(0.0):
                                snorm = Vec3(-snorm.x, -snorm.y, -snorm.z)
                        n_acc[li] = n_acc[li] + snorm
                        n_cnt[li] += 1
                        if z < zbuf[li]:
                            zbuf[li] = z
                            n_first[li] = snorm
                            var vc = vcol[i0] * w0 + vcol[i1] * w1 + vcol[i2] * w2
                            if has_albedo_atlas:
                                colb[li] = Vec3(vc.x * tex_rgb.x, vc.y * tex_rgb.y, vc.z * tex_rgb.z)
                            else:
                                colb[li] = vc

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
            var encode_srgb = has_vcol or has_albedo_atlas
            for y in range(cr):
                for x in range(cr):
                    var li = y * cr + x
                    if not filled[li]:
                        continue
                    var dst = (oy + y) * ad + (ox + x)
                    var c_lin = colb[li]
                    var r8 = _lin_to_srgb8(c_lin.x) if encode_srgb else Int(_clamp01(c_lin.x) * Float32(255.0) + Float32(0.5))
                    var g8 = _lin_to_srgb8(c_lin.y) if encode_srgb else Int(_clamp01(c_lin.y) * Float32(255.0) + Float32(0.5))
                    var b8 = _lin_to_srgb8(c_lin.z) if encode_srgb else Int(_clamp01(c_lin.z) * Float32(255.0) + Float32(0.5))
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


# ---------------------------------------------------------------------------
# 4. Pure-Mojo `ShaderDsl` 3-Frame Parallax VisBuffer64, VSM Shadow & Normal/AO Resolve
# ---------------------------------------------------------------------------


def _emit_hemi_oct_tri_dsl(
    mut dsl: ShaderDsl,
    view_d: GpuVec3,
    grid_n_f: GpuF32,
) -> Tuple[GpuU32, GpuU32, GpuU32, GpuU32, GpuU32, GpuU32, GpuF32, GpuF32, GpuF32]:
    """Emits exact 3-frame hemi-octahedral triangle cell selection & barycentric weights (`hemi_oct_tri_weights`)."""
    var raw = dsl.raw_module()
    var l1 = max_f(abs_f(view_d.x()) + max_f(view_d.y(), Float32(0.0)) + abs_f(view_d.z()), Float32(1e-6))
    var ox = view_d.x() / l1
    var oz = view_d.z() / l1
    var ho_u = clamp_f(Float32(0.5) * (ox + oz) + Float32(0.5), Float32(0.0), Float32(1.0))
    var ho_v = clamp_f(Float32(0.5) * (ox - oz) + Float32(0.5), Float32(0.0), Float32(1.0))
    var gn_m1 = max_f(grid_n_f - Float32(1.0), Float32(1.0))
    var gx = ho_u * gn_m1
    var gy = ho_v * gn_m1
    var fx_f = min_f(GpuF32(dsl.mod_addr, raw[].ffloor(gx.id)), gn_m1 - Float32(1.0))
    var fy_f = min_f(GpuF32(dsl.mod_addr, raw[].ffloor(gy.id)), gn_m1 - Float32(1.0))
    var tx = clamp_f(gx - fx_f, Float32(0.0), Float32(1.0))
    var ty = clamp_f(gy - fy_f, Float32(0.0), Float32(1.0))
    var x0 = GpuU32(dsl.mod_addr, raw[].uint_from_float(fx_f.id))
    var y0 = GpuU32(dsl.mod_addr, raw[].uint_from_float(fy_f.id))
    var upper = tx.ge(ty)
    var x1 = x0 + UInt32(1)
    var y1 = y0 + UInt32(1)
    var x2 = GpuU32(dsl.mod_addr, raw[].select_u(upper.id, (x0 + UInt32(1)).id, x0.id))
    var y2 = GpuU32(dsl.mod_addr, raw[].select_u(upper.id, y0.id, (y0 + UInt32(1)).id))
    var w0 = select_f(upper, Float32(1.0) - tx, Float32(1.0) - ty)
    var w1 = select_f(upper, ty, tx)
    var w2 = select_f(upper, tx - ty, ty - tx)
    return (x0, y0, x1, y1, x2, y2, w0, w1, w2)


def impostor_visbuffer_vertex_shader() -> List[UInt32]:
    """Pure-Mojo `ShaderDsl` VisBuffer64 vertex shader for 3-frame parallax hemi-octahedral impostors.

    Computes the 3 nearest hemi-octahedral atlas cells and barycentric weights (`hemi_oct_tri_weights`),
    camera-distance LOD parameter, and tangent-plane view vector for finite-shell parallax in
    `impostor_visbuffer_fragment_shader`.

    Push constants:
      - `push[0]`: first_instance_id (UInt32)
      - `push[1]`: grid_n (UInt32, e.g. 4 or 8)
      - `push[2]`: impostor_radius_f32 (Float32)
      - `push[3]`: bindless_albedo_cov_slot (UInt32)
      - `push[4]`: meshlet_id_base (UInt32)
      - `push[5]`: lod_start_f32 (Float32, 0 = always accept)
      - `push[6]`: lod_end_f32 (Float32)
      - `push[7]`: bindless_normal_slot (UInt32)
      - `push[8]`: bindless_depth_slot (UInt32, >= AAA_MAX_BINDLESS uses slot 3)
      - `push[9]`: parallax_scale_f32 (Float32, default 0.18 when 0)
    """
    var dsl = ShaderDsl(exec_model=MODEL_VERTEX, push_words=AAA_PUSH_WORDS, ir_only=False)
    var b_inst = dsl.buffer[AAA_INSTANCE_WORDS](BIND_AAA_INSTANCES)
    var b_glob = dsl.buffer[1](BIND_AAA_GLOBALS)

    var raw = dsl.raw_module()
    var out_uv_dist = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_vec4, location=0, flat=False)
    var out_vis = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_uvec2, location=1, flat=True)
    var out_cells_a = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_uvec4, location=2, flat=True)
    var out_cells_b = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_uvec4, location=3, flat=True)
    var out_weights = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_vec4, location=4, flat=True)
    var out_view_tan = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_vec2, location=5, flat=False)

    var vtx_id = GpuU32(dsl.mod_addr, raw[].vertex_index())
    var inst_slot = GpuU32(dsl.mod_addr, raw[].instance_index())
    var inst_id = dsl.push_u32(0) + inst_slot
    var grid_n_u = dsl.push_u32(1)
    var grid_n_f = max_f(grid_n_u.to_f32(), Float32(2.0))
    var radius = max_f(dsl.push_f32(2), Float32(0.05))
    var tex_slot = dsl.push_u32(3)
    var ml_id = dsl.push_u32(4)
    var depth_slot = dsl.push_u32(8)
    var p_scale_raw = dsl.push_f32(9)
    var parallax_scale = select_f(p_scale_raw.gt(Float32(1e-4)), p_scale_raw, dsl.f32(0.18))

    var ibase = b_inst.base_word(inst_id)
    var cx = b_inst.load_f32(ibase + UInt32(12))
    var cy = b_inst.load_f32(ibase + UInt32(13))
    var cz = b_inst.load_f32(ibase + UInt32(14))
    var mat_id = b_inst.load_u32(ibase + UInt32(32))

    var cam_x = b_glob.load_f32(dsl.u32(32))
    var cam_y = b_glob.load_f32(dsl.u32(33))
    var cam_z = b_glob.load_f32(dsl.u32(34))
    var rgt = GpuVec3(b_glob.load_f32(dsl.u32(40)), b_glob.load_f32(dsl.u32(41)), b_glob.load_f32(dsl.u32(42))).normalized()
    var up_v = GpuVec3(b_glob.load_f32(dsl.u32(44)), b_glob.load_f32(dsl.u32(45)), b_glob.load_f32(dsl.u32(46))).normalized()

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

    var dx_c = cam_x - cx
    var dy_c = cam_y - cy
    var dz_c = cam_z - cz
    var dist = GpuF32(dsl.mod_addr, raw[].fsqrt((dx_c * dx_c + dy_c * dy_c + dz_c * dz_c + Float32(1e-6)).id))
    var view_d = GpuVec3(dx_c, max_f(dy_c, Float32(0.0)), dz_c).normalized()
    var tri = _emit_hemi_oct_tri_dsl(dsl, view_d, grid_n_f)

    # Tangent-plane view ray for finite-shell parallax UV offset per corner
    var frag_ray = GpuVec3(wp.x() - cam_x, wp.y() - cam_y, wp.z() - cam_z).normalized()
    var tan_u = frag_ray.x() * rgt.x() + frag_ray.y() * rgt.y() + frag_ray.z() * rgt.z()
    var tan_v = -(frag_ray.x() * up_v.x() + frag_ray.y() * up_v.y() + frag_ray.z() * up_v.z())

    var inst_lo = inst_id & UInt32(0x3FF)
    var inst_hi = (inst_id >> UInt32(10)) & UInt32(0xFF)
    var vis0 = (inst_lo << UInt32(22)) | ((ml_id + UInt32(1)) & UInt32(0x3FFFFF))
    var vis1 = ((mat_id & UInt32(0xFFFF)) << UInt32(16)) | (inst_hi << UInt32(8))

    emit(raw[].code, OP_STORE, out_uv_dist[1], raw[].vec4(lu.id, lv.id, dist.id, grid_n_f.id))
    emit(raw[].code, OP_STORE, out_vis[1], raw[].uvec2(vis0.id, vis1.id))
    emit(raw[].code, OP_STORE, out_cells_a[1], raw[].uvec4(tri[0].id, tri[1].id, tri[2].id, tri[3].id))
    emit(raw[].code, OP_STORE, out_cells_b[1], raw[].uvec4(tri[4].id, tri[5].id, tex_slot.id, depth_slot.id))
    emit(raw[].code, OP_STORE, out_weights[1], raw[].vec4(tri[6].id, tri[7].id, tri[8].id, parallax_scale.id))
    emit(raw[].code, OP_STORE, out_view_tan[1], raw[].vec2(tan_u.id, tan_v.id))
    return dsl.finish()


def _emit_impostor_frag_cell_mip_lod(
    mut s: AaaSpirvModule,
    lu_id: UInt32,
    lv_id: UInt32,
    cell_res_est: Float32 = 64.0,
    max_cell_mip: Float32 = 4.0,
) -> UInt32:
    """Computes fragment screen-space derivative cell-mip LOD via `OpDPdx`/`OpDPdy` in uniform
    control flow, clamped to `[0, max_cell_mip]` so distant impostors filter cleanly with zero
    cross-cell atlas bleeding (#015)."""
    var dlu_dx = s.dpdx(lu_id)
    var dlu_dy = s.dpdy(lu_id)
    var dlv_dx = s.dpdx(lv_id)
    var dlv_dy = s.dpdy(lv_id)
    var rho2_x = s.fma(dlu_dx, dlu_dx, s.fmul(dlv_dx, dlv_dx))
    var rho2_y = s.fma(dlu_dy, dlu_dy, s.fmul(dlv_dy, dlv_dy))
    var rho2 = s.nmax(rho2_x, rho2_y)
    var tex_rho2 = s.fmul(rho2, s.float(cell_res_est * cell_res_est))
    var raw_lod = s.fmul(s.float(0.5), s.log2(s.nmax(s.float(1.0), tex_rho2)))
    return s.nclamp(raw_lod, s.float(0.0), s.float(max_cell_mip))


def _emit_impostor_compute_cell_mip_lod(
    mut s: AaaSpirvModule,
    b_globals: UInt32,
    z_plane: UInt32,
    radius: UInt32,
    fw: UInt32,
    fh: UInt32,
    cell_res_est: Float32 = 64.0,
    max_cell_mip: Float32 = 4.0,
) -> UInt32:
    """Analytical screen-footprint cell-mip LOD for compute resolve (`impostor_resolve_normal_ao_shader`),
    handling both perspective (`b_globals[39,43] = tan_half_x/y`) and orthographic projection, clamped to
    `[0, max_cell_mip]` to prevent cross-cell atlas bleeding (#015)."""
    var ortho = s.fgt(s.load_float(b_globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0))
    var half_x = s.fabs(s.load_float(b_globals, s.uint(39)))
    var half_y = s.fabs(s.load_float(b_globals, s.uint(43)))
    var z_safe = s.nmax(s.float(0.05), z_plane)
    var span_x = s.fmul(s.float(2.0), s.select_f(ortho, half_x, s.fmul(z_safe, half_x)))
    var span_y = s.fmul(s.float(2.0), s.select_f(ortho, half_y, s.fmul(z_safe, half_y)))
    var px_w_x = s.fdiv(span_x, s.nmax(s.float(1.0), fw))
    var px_w_y = s.fdiv(span_y, s.nmax(s.float(1.0), fh))
    var px_world = s.nmax(px_w_x, px_w_y)
    var rho = s.fdiv(s.fmul(px_world, s.float(cell_res_est * Float32(0.5))), s.nmax(s.float(0.01), radius))
    var raw_lod = s.log2(s.nmax(s.float(1.0), rho))
    return s.nclamp(raw_lod, s.float(0.0), s.float(max_cell_mip))


def impostor_visbuffer_fragment_shader() -> List[UInt32]:
    """Pure-Mojo `ShaderDsl` VisBuffer64 fragment shader for 3-frame parallax hemi-octahedral impostors.

    Evaluates:
      1. Coherent screen-space `stochastic_lod_select` LOD dither discard when `push[6] > push[5]`.
      2. 3-frame finite-shell parallax UV shift (`depth_cov` channel) across the 3 barycentric
         hemi-octahedral frames `(c0, c1, c2)`.
      3. 3-frame weighted coverage cutout (`OpKill` when `cov < 0.5`) and `R32G32_UINT` VisBuffer64 output.
    """
    var dsl = ShaderDsl(
        exec_model=MODEL_FRAGMENT,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
         ir_only=False,
    )
    var b_mats = dsl.buffer[AAA_MATERIAL_WORDS](BIND_AAA_MATERIALS)
    var raw = dsl.raw_module()
    var bindless_arr = raw[].bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)

    var in_uv_dist = raw[].add_stage_io(STORAGE_INPUT, raw[].type_vec4, location=0, flat=False)
    var in_vis = raw[].add_stage_io(STORAGE_INPUT, raw[].type_uvec2, location=1, flat=True)
    var in_cells_a = raw[].add_stage_io(STORAGE_INPUT, raw[].type_uvec4, location=2, flat=True)
    var in_cells_b = raw[].add_stage_io(STORAGE_INPUT, raw[].type_uvec4, location=3, flat=True)
    var in_weights = raw[].add_stage_io(STORAGE_INPUT, raw[].type_vec4, location=4, flat=True)
    var in_view_tan = raw[].add_stage_io(STORAGE_INPUT, raw[].type_vec2, location=5, flat=False)
    var out_vis = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_uvec2, location=0, flat=False)

    var uvd_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_vec4, uvd_id, in_uv_dist[1])
    var vis_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_uvec2, vis_id, in_vis[1])
    var ca_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_uvec4, ca_id, in_cells_a[1])
    var cb_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_uvec4, cb_id, in_cells_b[1])
    var wt_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_vec4, wt_id, in_weights[1])
    var vt_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_vec2, vt_id, in_view_tan[1])

    var lu = GpuF32(dsl.mod_addr, raw[].extract_f(uvd_id, 0))
    var lv = GpuF32(dsl.mod_addr, raw[].extract_f(uvd_id, 1))
    var dist = GpuF32(dsl.mod_addr, raw[].extract_f(uvd_id, 2))
    var grid_n_f = max_f(GpuF32(dsl.mod_addr, raw[].extract_f(uvd_id, 3)), Float32(2.0))
    var inv_gn = Float32(1.0) / grid_n_f
    # Compute derivative-based cell-mip LOD in uniform control flow before any discard/branch (#015)
    var cell_mip_lod = _emit_impostor_frag_cell_mip_lod(raw[], lu.id, lv.id)

    # 1. Coherent stochastic LOD dissolve (`stochastic_lod_select`)
    var lod_start = dsl.push_f32(5)
    var lod_end = dsl.push_f32(6)
    dsl.if_then(lod_end.gt(lod_start + Float32(1e-3)))
    var fc = raw[].frag_coord()
    var fx_u = GpuU32(dsl.mod_addr, raw[].uint_from_float(raw[].extract_f(fc, 0)))
    var fy_u = GpuU32(dsl.mod_addr, raw[].uint_from_float(raw[].extract_f(fc, 1)))
    var h = (fx_u * UInt32(1973) + fy_u * UInt32(9277) + UInt32(26699))
    var h2 = (h ^ (h >> UInt32(13))) * UInt32(1274126177)
    var u01 = ((h2 ^ (h2 >> UInt32(16))) & UInt32(0xFFFF)).to_f32() * Float32(1.0 / 65535.0)
    var lod_t = clamp_f((dist - lod_start) / max_f(lod_end - lod_start, Float32(1e-4)), Float32(0.0), Float32(1.0))
    raw[].discard_if(u01.ge(lod_t).id)
    dsl.end_if()

    var x0 = GpuU32(dsl.mod_addr, raw[].extract_u(ca_id, 0)).to_f32()
    var y0 = GpuU32(dsl.mod_addr, raw[].extract_u(ca_id, 1)).to_f32()
    var x1 = GpuU32(dsl.mod_addr, raw[].extract_u(ca_id, 2)).to_f32()
    var y1 = GpuU32(dsl.mod_addr, raw[].extract_u(ca_id, 3)).to_f32()
    var x2 = GpuU32(dsl.mod_addr, raw[].extract_u(cb_id, 0)).to_f32()
    var y2 = GpuU32(dsl.mod_addr, raw[].extract_u(cb_id, 1)).to_f32()
    var slot_u = GpuU32(dsl.mod_addr, raw[].extract_u(cb_id, 2))
    var depth_slot_u = GpuU32(dsl.mod_addr, raw[].extract_u(cb_id, 3))

    var w0 = GpuF32(dsl.mod_addr, raw[].extract_f(wt_id, 0))
    var w1 = GpuF32(dsl.mod_addr, raw[].extract_f(wt_id, 1))
    var w2 = GpuF32(dsl.mod_addr, raw[].extract_f(wt_id, 2))
    var p_scale = GpuF32(dsl.mod_addr, raw[].extract_f(wt_id, 3))
    var tan_u = GpuF32(dsl.mod_addr, raw[].extract_f(vt_id, 0))
    var tan_v = GpuF32(dsl.mod_addr, raw[].extract_f(vt_id, 1))

    var vis1 = GpuU32(dsl.mod_addr, raw[].extract_u(vis_id, 1))
    var mat_id = vis1 >> UInt32(16)
    var m_w24 = b_mats.load_u32(b_mats.base_word(mat_id) + UInt32(24))
    var mat_alb_slot = m_w24 & UInt32(0xFFFF)
    var use_slot = dsl.var_u32(slot_u)
    dsl.if_then(slot_u.ge(UInt32(AAA_MAX_BINDLESS)))
    use_slot.set(mat_alb_slot)
    dsl.end_if()
    var eff_slot = use_slot.get()
    var eff_dslot_v = dsl.var_u32(depth_slot_u)
    dsl.if_then(depth_slot_u.ge(UInt32(AAA_MAX_BINDLESS)))
    eff_dslot_v.set(eff_slot)
    dsl.end_if()
    var eff_dslot = eff_dslot_v.get()

    # 2. 3-frame finite-shell parallax UV shift & weighted coverage blend
    dsl.if_then(eff_slot.lt(UInt32(AAA_MAX_BINDLESS)))
    var uv0_base = raw[].vec2(((x0 + lu) * inv_gn).id, ((y0 + lv) * inv_gn).id)
    var uv1_base = raw[].vec2(((x1 + lu) * inv_gn).id, ((y1 + lv) * inv_gn).id)
    var uv2_base = raw[].vec2(((x2 + lu) * inv_gn).id, ((y2 + lv) * inv_gn).id)
    var d0 = GpuF32(dsl.mod_addr, raw[].extract_f(raw[].sample_bindless_lod(bindless_arr, eff_dslot.id, uv0_base, cell_mip_lod), 0))
    var d1 = GpuF32(dsl.mod_addr, raw[].extract_f(raw[].sample_bindless_lod(bindless_arr, eff_dslot.id, uv1_base, cell_mip_lod), 0))
    var d2 = GpuF32(dsl.mod_addr, raw[].extract_f(raw[].sample_bindless_lod(bindless_arr, eff_dslot.id, uv2_base, cell_mip_lod), 0))
    var s0 = clamp_f(d0 - Float32(0.5), Float32(-0.5), Float32(0.5)) * p_scale
    var s1 = clamp_f(d1 - Float32(0.5), Float32(-0.5), Float32(0.5)) * p_scale
    var s2 = clamp_f(d2 - Float32(0.5), Float32(-0.5), Float32(0.5)) * p_scale
    var uv0_p = raw[].vec2(((x0 + clamp_f(lu + tan_u * s0, Float32(0.0), Float32(1.0))) * inv_gn).id, ((y0 + clamp_f(lv + tan_v * s0, Float32(0.0), Float32(1.0))) * inv_gn).id)
    var uv1_p = raw[].vec2(((x1 + clamp_f(lu + tan_u * s1, Float32(0.0), Float32(1.0))) * inv_gn).id, ((y1 + clamp_f(lv + tan_v * s1, Float32(0.0), Float32(1.0))) * inv_gn).id)
    var uv2_p = raw[].vec2(((x2 + clamp_f(lu + tan_u * s2, Float32(0.0), Float32(1.0))) * inv_gn).id, ((y2 + clamp_f(lv + tan_v * s2, Float32(0.0), Float32(1.0))) * inv_gn).id)
    var a0 = GpuF32(dsl.mod_addr, raw[].extract_f(raw[].sample_bindless_lod(bindless_arr, eff_slot.id, uv0_p, cell_mip_lod), 3))
    var a1 = GpuF32(dsl.mod_addr, raw[].extract_f(raw[].sample_bindless_lod(bindless_arr, eff_slot.id, uv1_p, cell_mip_lod), 3))
    var a2 = GpuF32(dsl.mod_addr, raw[].extract_f(raw[].sample_bindless_lod(bindless_arr, eff_slot.id, uv2_p, cell_mip_lod), 3))
    var cov = w0 * a0 + w1 * a1 + w2 * a2
    raw[].discard_if(cov.lt(Float32(0.5)).id)
    dsl.end_if()

    emit(raw[].code, OP_STORE, out_vis[1], vis_id)
    return dsl.finish()


def impostor_vsm_shadow_vertex_shader() -> List[UInt32]:
    """Matching VSM shadow-caster vertex shader for 3-frame hemi-octahedral impostors.

    Projects light-facing impostor quads into the active VSM cascade light-space view-projection matrix
    (`BIND_AAA_GLOBALS[144 + cascade * 16]`) and forwards 3-frame hemi-octahedral cells + weights to
    `impostor_vsm_shadow_fragment_shader` so impostors cast matching silhouette shadows.
    Push[0]=first_inst, Push[1]=grid_n, Push[2]=radius, Push[3]=cov_slot, Push[4]=cascade_idx,
    Push[5]=depth_slot, Push[6]=parallax_scale.
    """
    var dsl = ShaderDsl(exec_model=MODEL_VERTEX, push_words=AAA_PUSH_WORDS, ir_only=False)
    var b_inst = dsl.buffer[AAA_INSTANCE_WORDS](BIND_AAA_INSTANCES)
    var b_glob = dsl.buffer[1](BIND_AAA_GLOBALS)

    var raw = dsl.raw_module()
    var out_uv_gn = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_vec4, location=0, flat=False)
    var out_cells_a = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_uvec4, location=1, flat=True)
    var out_cells_b = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_uvec4, location=2, flat=True)
    var out_weights = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_vec4, location=3, flat=True)

    var vtx_id = GpuU32(dsl.mod_addr, raw[].vertex_index())
    var inst_slot = GpuU32(dsl.mod_addr, raw[].instance_index())
    var inst_id = dsl.push_u32(0) + inst_slot
    var grid_n_f = max_f(dsl.push_u32(1).to_f32(), Float32(2.0))
    var radius = max_f(dsl.push_f32(2), Float32(0.05))
    var cov_slot = dsl.push_u32(3)
    var cascade = dsl.push_u32(4) & UInt32(3)
    var depth_slot = dsl.push_u32(5)
    var p_raw = dsl.push_f32(6)
    var p_scale = select_f(p_raw.gt(Float32(1e-4)), p_raw, dsl.f32(0.12))

    var ibase = b_inst.base_word(inst_id)
    var cx = b_inst.load_f32(ibase + UInt32(12))
    var cy = b_inst.load_f32(ibase + UInt32(13))
    var cz = b_inst.load_f32(ibase + UInt32(14))

    # Build orthonormal billboard basis perpendicular to sun light direction (`globals[48..50]`)
    var l_dir = GpuVec3(
        b_glob.load_f32(dsl.u32(48)),
        max_f(b_glob.load_f32(dsl.u32(49)), Float32(0.05)),
        b_glob.load_f32(dsl.u32(50)),
    ).normalized()
    var rgt = GpuVec3(-l_dir.z(), dsl.f32(0.0), l_dir.x()).normalized()
    var up_v = GpuVec3(
        l_dir.y() * rgt.z() - l_dir.z() * rgt.y(),
        l_dir.z() * rgt.x() - l_dir.x() * rgt.z(),
        l_dir.x() * rgt.y() - l_dir.y() * rgt.x(),
    ).normalized()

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
    var lvp = b_glob.load_mat4(dsl.u32(144) + cascade * UInt32(16))
    var clip = lvp.mul_point(wp)
    raw[].write_clip_position(clip.x().id, clip.y().id, clip.z().id, clip.w().id)

    var tri = _emit_hemi_oct_tri_dsl(dsl, l_dir, grid_n_f)
    emit(raw[].code, OP_STORE, out_uv_gn[1], raw[].vec4(lu.id, lv.id, grid_n_f.id, p_scale.id))
    emit(raw[].code, OP_STORE, out_cells_a[1], raw[].uvec4(tri[0].id, tri[1].id, tri[2].id, tri[3].id))
    emit(raw[].code, OP_STORE, out_cells_b[1], raw[].uvec4(tri[4].id, tri[5].id, cov_slot.id, depth_slot.id))
    emit(raw[].code, OP_STORE, out_weights[1], raw[].vec4(tri[6].id, tri[7].id, tri[8].id, dsl.f32(0.0).id))
    return dsl.finish()


def impostor_vsm_shadow_fragment_shader() -> List[UInt32]:
    """Matching VSM shadow-caster depth-only fragment shader with 3-frame hemi-octahedral alpha cutout."""
    var dsl = ShaderDsl(
        exec_model=MODEL_FRAGMENT,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
         ir_only=False,
    )
    var raw = dsl.raw_module()
    var bindless_arr = raw[].bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)

    var in_uv_gn = raw[].add_stage_io(STORAGE_INPUT, raw[].type_vec4, location=0, flat=False)
    var in_cells_a = raw[].add_stage_io(STORAGE_INPUT, raw[].type_uvec4, location=1, flat=True)
    var in_cells_b = raw[].add_stage_io(STORAGE_INPUT, raw[].type_uvec4, location=2, flat=True)
    var in_weights = raw[].add_stage_io(STORAGE_INPUT, raw[].type_vec4, location=3, flat=True)

    var ug_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_vec4, ug_id, in_uv_gn[1])
    var ca_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_uvec4, ca_id, in_cells_a[1])
    var cb_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_uvec4, cb_id, in_cells_b[1])
    var wt_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_vec4, wt_id, in_weights[1])

    var lu = GpuF32(dsl.mod_addr, raw[].extract_f(ug_id, 0))
    var lv = GpuF32(dsl.mod_addr, raw[].extract_f(ug_id, 1))
    var inv_gn = Float32(1.0) / max_f(GpuF32(dsl.mod_addr, raw[].extract_f(ug_id, 2)), Float32(2.0))
    # Compute derivative-based cell-mip LOD in uniform control flow before branch (#015)
    var cell_mip_lod = _emit_impostor_frag_cell_mip_lod(raw[], lu.id, lv.id)
    var x0 = GpuU32(dsl.mod_addr, raw[].extract_u(ca_id, 0)).to_f32()
    var y0 = GpuU32(dsl.mod_addr, raw[].extract_u(ca_id, 1)).to_f32()
    var x1 = GpuU32(dsl.mod_addr, raw[].extract_u(ca_id, 2)).to_f32()
    var y1 = GpuU32(dsl.mod_addr, raw[].extract_u(ca_id, 3)).to_f32()
    var x2 = GpuU32(dsl.mod_addr, raw[].extract_u(cb_id, 0)).to_f32()
    var y2 = GpuU32(dsl.mod_addr, raw[].extract_u(cb_id, 1)).to_f32()
    var cov_slot = GpuU32(dsl.mod_addr, raw[].extract_u(cb_id, 2))
    var w0 = GpuF32(dsl.mod_addr, raw[].extract_f(wt_id, 0))
    var w1 = GpuF32(dsl.mod_addr, raw[].extract_f(wt_id, 1))
    var w2 = GpuF32(dsl.mod_addr, raw[].extract_f(wt_id, 2))

    dsl.if_then(cov_slot.lt(UInt32(AAA_MAX_BINDLESS)))
    var uv0 = raw[].vec2(((x0 + lu) * inv_gn).id, ((y0 + lv) * inv_gn).id)
    var uv1 = raw[].vec2(((x1 + lu) * inv_gn).id, ((y1 + lv) * inv_gn).id)
    var uv2 = raw[].vec2(((x2 + lu) * inv_gn).id, ((y2 + lv) * inv_gn).id)
    var a0 = GpuF32(dsl.mod_addr, raw[].extract_f(raw[].sample_bindless_lod(bindless_arr, cov_slot.id, uv0, cell_mip_lod), 3))
    var a1 = GpuF32(dsl.mod_addr, raw[].extract_f(raw[].sample_bindless_lod(bindless_arr, cov_slot.id, uv1, cell_mip_lod), 3))
    var a2 = GpuF32(dsl.mod_addr, raw[].extract_f(raw[].sample_bindless_lod(bindless_arr, cov_slot.id, uv2, cell_mip_lod), 3))
    var cov = w0 * a0 + w1 * a1 + w2 * a2
    raw[].discard_if(cov.lt(Float32(0.5)).id)
    dsl.end_if()
    return dsl.finish()


def impostor_resolve_normal_ao_shader() -> List[UInt32]:
    """Compute resolve pass for impostor pixels in `BIND_AAA_VIS_TEX` (Flint v13 #015):
    reconstructs exact per-pixel quad `(lu, lv)` by intersecting the camera ray with the world
    billboard plane `(C, rgt, up)`, applies 3-frame finite-shell parallax UV displacement
    (`depth_slot`, `parallax_scale`) and coherent stochastic LOD dissolve (`lod_start..lod_end`),
    blends 3-frame hemi-octahedral object-space normals (`normal_spread` slot) & albedo/AO
    (`albedo_ao` slot), evaluates VSM PCSS sun shadows (`emit_vsm_pcss_shadow`) at the parallaxed
    shell surface, and writes lit HDR + depth + velocity + oct normal (plus `b_post` when
    `demod_gi != 0`) into `BIND_AAA_HDR_OUT` / `BIND_AAA_POST_SCRATCH`.

    Push[0]=render_w, Push[1]=render_h, Push[2]=grid_n, Push[3]=albedo_ao_slot, Push[4]=normal_slot,
    Push[5]=impostor_ml_id (0 -> AAA_IMPOSTOR_MESHLET_SENTINEL), Push[6]=ao_strength_bits,
    Push[7]=impostor_radius_bits (0 -> instance radius), Push[8]=first_instance_id,
    Push[9]=instance_count (0 -> match any instance with `impostor_ml_id`),
    Push[10]=depth_slot (>= AAA_MAX_BINDLESS -> fallback to albedo_ao_slot),
    Push[11]=parallax_scale_bits (<= 0 -> 0.18), Push[12]=lod_start_bits, Push[13]=lod_end_bits,
    Push[14]=demod_gi_flag (1 if SVGF demodulation active),
    Push[15]=optional `cel_material_id + 1` override (`0` -> auto-match instance `material_override`
    against `AaaCelParams` table in `BIND_AAA_GLOBALS`, #015).
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
    )
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_inst = s.buffer(BIND_AAA_INSTANCES)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_vsm = s.buffer(BIND_AAA_VSM_TABLE)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)
    var b_clusters = s.buffer(BIND_AAA_CLUSTERS)
    var vis_samp = s.sampled_image_2d(BIND_AAA_VIS_TEX, is_uint=True)
    var vsm_samp = s.sampled_image_2d(BIND_AAA_VSM_TEX)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var grid_n_f = s.nmax(s.float(2.0), s.float_from_uint(s.push_word(2)))
    var alb_slot = s.push_word(3)
    var nrm_slot = s.push_word(4)
    var imp_ml_raw = s.push_word(5)
    var imp_ml_id = s.select_u(s.ieq(imp_ml_raw, s.uint(0)), s.uint(AAA_IMPOSTOR_MESHLET_SENTINEL), imp_ml_raw)
    var ao_str = s.nclamp(s.push_float(6), s.float(0.0), s.float(1.0))
    var push_radius = s.push_float(7)
    var first_inst = s.push_word(8)
    var inst_count = s.push_word(9)
    var depth_slot_in = s.push_word(10)
    var p_scale_raw = s.push_float(11)
    var p_scale = s.select_f(s.fgt(p_scale_raw, s.float(1e-4)), p_scale_raw, s.float(0.18))
    var lod_start = s.push_float(12)
    var lod_end = s.push_float(13)
    var demod_gi = s.ine(s.push_word(14), s.uint(0))
    var push_cel_w = s.push_word(15)
    s.return_if(s.logical_or(s.uge(px, w_u), s.uge(py, h_u)))

    # Clean VisBuffer64 decode: empty sky pixels (`vis0 == 0`) or non-matching sentinel/instance early-out
    var vis = s.texel_fetch_u2d(vis_samp, s.uvec2(px, py), s.uint(0))
    var vis0 = s.extract_u(vis, 0)
    var vis1 = s.extract_u(vis, 1)
    s.return_if(s.ieq(vis0, s.uint(0)))
    var ml_p1 = s.bit_and(vis0, s.uint(0x3FFFFF))
    s.return_if(s.ine(ml_p1, s.iadd(imp_ml_id, s.uint(1))))

    var inst_lo = s.shr(vis0, s.uint(22))
    var inst_hi = s.bit_and(s.shr(vis1, s.uint(8)), s.uint(0xFF))
    var inst_id = s.bit_or(inst_lo, s.shl(inst_hi, s.uint(10)))
    var has_range = s.ine(inst_count, s.uint(0))
    var out_range = s.logical_and(
        has_range,
        s.logical_or(s.ult(inst_id, first_inst), s.uge(inst_id, s.iadd(first_inst, inst_count))),
    )
    s.return_if(out_range)

    var ib = s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var cx = s.load_float(b_inst, s.iadd(ib, s.uint(12)))
    var cy = s.load_float(b_inst, s.iadd(ib, s.uint(13)))
    var cz = s.load_float(b_inst, s.iadd(ib, s.uint(14)))
    var inst_rad = s.load_float(b_inst, s.iadd(ib, s.uint(35)))
    var radius = s.select_f(
        s.fgt(push_radius, s.float(1e-3)),
        push_radius,
        s.select_f(s.fgt(inst_rad, s.float(1e-3)), inst_rad, s.float(1.0)),
    )

    var cam_x = s.load_float(b_globals, s.uint(32))
    var cam_y = s.load_float(b_globals, s.uint(33))
    var cam_z = s.load_float(b_globals, s.uint(34))
    var dx_c = s.fsub(cam_x, cx)
    var dy_c = s.fsub(cam_y, cy)
    var dz_c = s.fsub(cam_z, cz)
    var inst_dist = s.fsqrt(s.fadd(s.fma(dx_c, dx_c, s.fma(dy_c, dy_c, s.fmul(dz_c, dz_c))), s.float(1e-6)))

    # Coherent stochastic LOD dissolve guard matching `impostor_visbuffer_fragment_shader`
    s.begin_if(s.fgt(lod_end, s.fadd(lod_start, s.float(1e-3))))
    var h0 = s.iadd(s.iadd(s.imul(px, s.uint(1973)), s.imul(py, s.uint(9277))), s.uint(26699))
    var h1 = s.imul(s.bit_xor(h0, s.shr(h0, s.uint(13))), s.uint(1274126177))
    var u01 = s.fmul(s.float_from_uint(s.bit_and(s.bit_xor(h1, s.shr(h1, s.uint(16))), s.uint(0xFFFF))), s.float(1.0 / 65535.0))
    var lod_t = s.nclamp(s.fdiv(s.fsub(inst_dist, lod_start), s.nmax(s.fsub(lod_end, lod_start), s.float(1e-4))), s.float(0.0), s.float(1.0))
    s.return_if(s.fge(u01, lod_t))
    s.end_if()

    # Reconstruct camera ray & intersect world billboard plane `(C, fwd)` to recover exact per-pixel `(lu, lv)`!
    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var jit_x = s.load_float(b_globals, s.uint(101))
    var jit_y = s.load_float(b_globals, s.uint(102))
    var u_scr = s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw)
    var v_scr = s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh)
    var ndc_x = s.fsub(s.fma(u_scr, s.float(2.0), s.float(-1.0)), jit_x)
    var ndc_y = s.fsub(s.fsub(s.float(1.0), s.fmul(v_scr, s.float(2.0))), jit_y)
    var cam_ray = emit_camera_ray(s, b_globals, ndc_x, ndc_y)
    var ro = cam_ray.origin
    var rd = cam_ray.direction

    var fwd = emit_vec3_normalize(
        s,
        s.load_float(b_globals, s.uint(36)),
        s.load_float(b_globals, s.uint(37)),
        s.load_float(b_globals, s.uint(38)),
    )
    var rgt = emit_vec3_normalize(
        s,
        s.load_float(b_globals, s.uint(40)),
        s.load_float(b_globals, s.uint(41)),
        s.load_float(b_globals, s.uint(42)),
    )
    var up_v = emit_vec3_normalize(
        s,
        s.load_float(b_globals, s.uint(44)),
        s.load_float(b_globals, s.uint(45)),
        s.load_float(b_globals, s.uint(46)),
    )
    var denom = emit_vec3_dot(s, rd[0], rd[1], rd[2], fwd[0], fwd[1], fwd[2])
    var safe_den = s.select_f(s.fge(s.fabs(denom), s.float(1e-4)), denom, s.float(1e-4))
    var num_t = emit_vec3_dot(
        s,
        s.fsub(cx, ro[0]),
        s.fsub(cy, ro[1]),
        s.fsub(cz, ro[2]),
        fwd[0],
        fwd[1],
        fwd[2],
    )
    var t_plane = s.nmax(s.float(0.05), s.fdiv(num_t, safe_den))
    var hx = s.fma(rd[0], t_plane, ro[0])
    var hy = s.fma(rd[1], t_plane, ro[1])
    var hz = s.fma(rd[2], t_plane, ro[2])
    var rel_x = s.fsub(hx, cx)
    var rel_y = s.fsub(hy, cy)
    var rel_z = s.fsub(hz, cz)
    var inv_rad = s.fdiv(s.float(1.0), radius)
    var qx = s.fmul(emit_vec3_dot(s, rel_x, rel_y, rel_z, rgt[0], rgt[1], rgt[2]), inv_rad)
    var qy = s.fmul(emit_vec3_dot(s, rel_x, rel_y, rel_z, up_v[0], up_v[1], up_v[2]), inv_rad)
    var lu = s.nclamp(s.fma(qx, s.float(0.5), s.float(0.5)), s.float(0.002), s.float(0.998))
    var lv = s.nclamp(s.fsub(s.float(0.5), s.fmul(qy, s.float(0.5))), s.float(0.002), s.float(0.998))

    var vd = emit_vec3_normalize(s, dx_c, s.nmax(s.float(0.0), dy_c), dz_c)
    var l1 = s.nmax(s.float(1e-6), s.fadd(s.fadd(s.fabs(vd[0]), vd[1]), s.fabs(vd[2])))
    var ox = s.fdiv(vd[0], l1)
    var oz = s.fdiv(vd[2], l1)
    var ho_u = s.nclamp(s.fma(s.fadd(ox, oz), s.float(0.5), s.float(0.5)), s.float(0.0), s.float(1.0))
    var ho_v = s.nclamp(s.fma(s.fsub(ox, oz), s.float(0.5), s.float(0.5)), s.float(0.0), s.float(1.0))
    var gn_m1 = s.nmax(s.float(1.0), s.fsub(grid_n_f, s.float(1.0)))
    var gx = s.fmul(ho_u, gn_m1)
    var gy = s.fmul(ho_v, gn_m1)
    var fx = s.nmin(s.ffloor(gx), s.fsub(gn_m1, s.float(1.0)))
    var fy = s.nmin(s.ffloor(gy), s.fsub(gn_m1, s.float(1.0)))
    var tx = s.nclamp(s.fsub(gx, fx), s.float(0.0), s.float(1.0))
    var ty = s.nclamp(s.fsub(gy, fy), s.float(0.0), s.float(1.0))
    var upper = s.fge(tx, ty)
    var w0 = s.select_f(upper, s.fsub(s.float(1.0), tx), s.fsub(s.float(1.0), ty))
    var w1 = s.select_f(upper, ty, tx)
    var w2 = s.select_f(upper, s.fsub(tx, ty), s.fsub(ty, tx))
    var c2x = s.select_f(upper, s.fadd(fx, s.float(1.0)), fx)
    var c2y = s.select_f(upper, fy, s.fadd(fy, s.float(1.0)))
    var inv_gn = s.fdiv(s.float(1.0), grid_n_f)

    # 3-frame finite-shell parallax UV shift matching `impostor_visbuffer_fragment_shader`
    var tan_u = emit_vec3_dot(s, rd[0], rd[1], rd[2], rgt[0], rgt[1], rgt[2])
    var tan_v = s.fneg(emit_vec3_dot(s, rd[0], rd[1], rd[2], up_v[0], up_v[1], up_v[2]))
    var uv0_b = s.vec2(s.fmul(s.fadd(fx, lu), inv_gn), s.fmul(s.fadd(fy, lv), inv_gn))
    var uv1_b = s.vec2(s.fmul(s.fadd(s.fadd(fx, s.float(1.0)), lu), inv_gn), s.fmul(s.fadd(s.fadd(fy, s.float(1.0)), lv), inv_gn))
    var uv2_b = s.vec2(s.fmul(s.fadd(c2x, lu), inv_gn), s.fmul(s.fadd(c2y, lv), inv_gn))

    # Analytical screen-footprint cell-mip LOD clamped to cell mip count (zero shimmer & zero cross-cell bleed, #015)
    var z_plane = s.fmul(t_plane, s.nmax(s.float(0.02), denom))
    var cell_mip_lod = _emit_impostor_compute_cell_mip_lod(s, b_globals, z_plane, radius, fw, fh)

    var eff_dslot = s.select_u(s.ult(depth_slot_in, s.uint(UInt32(AAA_MAX_BINDLESS))), depth_slot_in, alb_slot)
    var s0_v = s.fvar(s.float(0.0))
    var s1_v = s.fvar(s.float(0.0))
    var s2_v = s.fvar(s.float(0.0))
    var shell_d_v = s.fvar(s.float(0.5))
    s.begin_if(s.ult(eff_dslot, s.uint(UInt32(AAA_MAX_BINDLESS))))
    var d0 = s.extract_f(s.sample_bindless_lod(bindless_arr, eff_dslot, uv0_b, cell_mip_lod), 0)
    var d1 = s.extract_f(s.sample_bindless_lod(bindless_arr, eff_dslot, uv1_b, cell_mip_lod), 0)
    var d2 = s.extract_f(s.sample_bindless_lod(bindless_arr, eff_dslot, uv2_b, cell_mip_lod), 0)
    s.store(s0_v, s.fmul(s.nclamp(s.fsub(d0, s.float(0.5)), s.float(-0.5), s.float(0.5)), p_scale))
    s.store(s1_v, s.fmul(s.nclamp(s.fsub(d1, s.float(0.5)), s.float(-0.5), s.float(0.5)), p_scale))
    s.store(s2_v, s.fmul(s.nclamp(s.fsub(d2, s.float(0.5)), s.float(-0.5), s.float(0.5)), p_scale))
    s.store(shell_d_v, s.fma(w0, d0, s.fma(w1, d1, s.fmul(w2, d2))))
    s.end_if()

    var lu0 = s.nclamp(s.fma(tan_u, s.load_f(s0_v), lu), s.float(0.002), s.float(0.998))
    var lv0 = s.nclamp(s.fma(tan_v, s.load_f(s0_v), lv), s.float(0.002), s.float(0.998))
    var lu1 = s.nclamp(s.fma(tan_u, s.load_f(s1_v), lu), s.float(0.002), s.float(0.998))
    var lv1 = s.nclamp(s.fma(tan_v, s.load_f(s1_v), lv), s.float(0.002), s.float(0.998))
    var lu2 = s.nclamp(s.fma(tan_u, s.load_f(s2_v), lu), s.float(0.002), s.float(0.998))
    var lv2 = s.nclamp(s.fma(tan_v, s.load_f(s2_v), lv), s.float(0.002), s.float(0.998))
    var uv0 = s.vec2(s.fmul(s.fadd(fx, lu0), inv_gn), s.fmul(s.fadd(fy, lv0), inv_gn))
    var uv1 = s.vec2(s.fmul(s.fadd(s.fadd(fx, s.float(1.0)), lu1), inv_gn), s.fmul(s.fadd(s.fadd(fy, s.float(1.0)), lv1), inv_gn))
    var uv2 = s.vec2(s.fmul(s.fadd(c2x, lu2), inv_gn), s.fmul(s.fadd(c2y, lv2), inv_gn))

    # Displace hit point along camera ray by parallax shell depth for VSM shadow & linear depth accuracy
    var t_shell = s.nmax(s.float(0.05), s.fma(s.fsub(s.load_f(shell_d_v), s.float(0.5)), s.fmul(radius, s.float(1.5)), t_plane))
    var hx_p = s.fma(rd[0], t_shell, ro[0])
    var hy_p = s.fma(rd[1], t_shell, ro[1])
    var hz_p = s.fma(rd[2], t_shell, ro[2])

    var pix = s.iadd(s.imul(py, w_u), px)
    var hb = s.imul(pix, s.uint(8))
    var post_hb = s.iadd(s.uint(1024), hb)

    var wn_x = s.fvar(s.float(0.0))
    var wn_y = s.fvar(s.float(1.0))
    var wn_z = s.fvar(s.float(0.0))
    s.begin_if(s.ult(nrm_slot, s.uint(UInt32(AAA_MAX_BINDLESS))))
    var n0 = s.sample_bindless_lod(bindless_arr, nrm_slot, uv0, cell_mip_lod)
    var n1 = s.sample_bindless_lod(bindless_arr, nrm_slot, uv1, cell_mip_lod)
    var n2 = s.sample_bindless_lod(bindless_arr, nrm_slot, uv2, cell_mip_lod)
    var bx = s.fma(w0, s.extract_f(n0, 0), s.fma(w1, s.extract_f(n1, 0), s.fmul(w2, s.extract_f(n2, 0))))
    var by = s.fma(w0, s.extract_f(n0, 1), s.fma(w1, s.extract_f(n1, 1), s.fmul(w2, s.extract_f(n2, 1))))
    var bz = s.fma(w0, s.extract_f(n0, 2), s.fma(w1, s.extract_f(n1, 2), s.fmul(w2, s.extract_f(n2, 2))))
    var wn = emit_vec3_normalize(
        s,
        s.fma(bx, s.float(2.0), s.float(-1.0)),
        s.fma(by, s.float(2.0), s.float(-1.0)),
        s.fma(bz, s.float(2.0), s.float(-1.0)),
    )
    s.store(wn_x, wn[0])
    s.store(wn_y, wn[1])
    s.store(wn_z, wn[2])
    s.end_if()
    var oct_n = emit_oct_encode_normal_spv(s, s.load_f(wn_x), s.load_f(wn_y), s.load_f(wn_z))
    s.store_float(b_hdr, s.iadd(hb, s.uint(6)), oct_n[0])
    s.store_float(b_hdr, s.iadd(hb, s.uint(7)), oct_n[1])

    # Evaluate VSM PCSS sun shadow at parallaxed shell position
    var sun_ang_r = s.load_float(b_globals, s.uint(51))
    var sun_vis = emit_vsm_pcss_shadow(
        s, b_globals, b_vsm, vsm_samp, hx_p, hy_p, hz_p, s.load_f(wn_x), s.load_f(wn_y), s.load_f(wn_z), sun_ang_r
    )

    var pclip = emit_mat4_mul_point(s, b_globals, s.uint(16), hx_p, hy_p, hz_p)
    var inv_pw = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), pclip[3]))
    var prev_u = s.fma(s.fmul(pclip[0], inv_pw), s.float(0.5), s.float(0.5))
    var prev_v = s.fma(s.fneg(s.fmul(pclip[1], inv_pw)), s.float(0.5), s.float(0.5))
    var vel_u = s.fsub(u_scr, prev_u)
    var vel_v = s.fsub(v_scr, prev_v)

    var z_lin = s.fmul(t_shell, s.nmax(s.float(0.02), denom))

    s.begin_if(s.ult(alb_slot, s.uint(UInt32(AAA_MAX_BINDLESS))))
    var a0_s = s.sample_bindless_lod(bindless_arr, alb_slot, uv0, cell_mip_lod)
    var a1_s = s.sample_bindless_lod(bindless_arr, alb_slot, uv1, cell_mip_lod)
    var a2_s = s.sample_bindless_lod(bindless_arr, alb_slot, uv2, cell_mip_lod)
    var ar_raw = s.nmax(s.float(0.0), s.fma(w0, s.extract_f(a0_s, 0), s.fma(w1, s.extract_f(a1_s, 0), s.fmul(w2, s.extract_f(a2_s, 0)))))
    var ag_raw = s.nmax(s.float(0.0), s.fma(w0, s.extract_f(a0_s, 1), s.fma(w1, s.extract_f(a1_s, 1), s.fmul(w2, s.extract_f(a2_s, 1)))))
    var ab_raw = s.nmax(s.float(0.0), s.fma(w0, s.extract_f(a0_s, 2), s.fma(w1, s.extract_f(a1_s, 2), s.fmul(w2, s.extract_f(a2_s, 2)))))
    # Per-instance RGB albedo tint (`AAA_INSTANCE_TINT_WORD`, neutral `(1,1,1)` when 0 or furnace, #079)
    var r_flags = s.load_word(b_globals, s.uint(99))
    var is_furnace = s.ine(s.bit_and(r_flags, s.uint(16)), s.uint(0))
    var inst_tint = emit_decode_instance_tint_rgb_spv(s, b_inst, ib, is_furnace)
    var ar = s.fmul(ar_raw, inst_tint[0])
    var ag = s.fmul(ag_raw, inst_tint[1])
    var ab = s.fmul(ab_raw, inst_tint[2])
    var ao_val = s.nclamp(
        s.fma(w0, s.extract_f(a0_s, 3), s.fma(w1, s.extract_f(a1_s, 3), s.fmul(w2, s.extract_f(a2_s, 3)))),
        s.float(0.15),
        s.float(1.0),
    )
    var ao_mul = s.fsub(s.float(1.0), s.fmul(ao_str, s.fsub(s.float(1.0), ao_val)))
    # Shade impostor pixel cleanly with parallaxed albedo + VSM-shadowed sun + hemisphere ambient + baked AO
    var sun_x = s.load_float(b_globals, s.uint(48))
    var sun_y = s.load_float(b_globals, s.uint(49))
    var sun_z = s.load_float(b_globals, s.uint(50))
    var sun_r = s.load_float(b_globals, s.uint(52))
    var sun_g = s.load_float(b_globals, s.uint(53))
    var sun_b = s.load_float(b_globals, s.uint(54))
    var ibl_i = s.nmax(s.float(0.15), s.load_float(b_globals, s.uint(55)))
    var wn_xv = s.load_f(wn_x)
    var wn_yv = s.load_f(wn_y)
    var wn_zv = s.load_f(wn_z)
    var ndotl_raw = s.nmax(s.float(0.0), emit_vec3_dot(s, wn_xv, wn_yv, wn_zv, sun_x, sun_y, sun_z))
    var ndotl_sh = s.fmul(ndotl_raw, s.fmul(sun_vis, s.float(0.3183099)))
    var hemi = s.fmul(s.fma(wn_yv, s.float(0.25), s.float(0.35)), ibl_i)
    var dir_r = s.fmul(ar, s.fmul(sun_r, ndotl_sh))
    var dir_g = s.fmul(ag, s.fmul(sun_g, ndotl_sh))
    var dir_b = s.fmul(ab, s.fmul(sun_b, ndotl_sh))
    var amb_r = s.fmul(ar, s.fmul(hemi, ao_mul))
    var amb_g = s.fmul(ag, s.fmul(hemi, ao_mul))
    var amb_b = s.fmul(ab, s.fmul(hemi, ao_mul))

    var lit_r_v = s.fvar(s.fadd(dir_r, amb_r))
    var lit_g_v = s.fvar(s.fadd(dir_g, amb_g))
    var lit_b_v = s.fvar(s.fadd(dir_b, amb_b))

    # Flint v20 #015: Look up matching `AaaCelParams` entry in `b_globals` so NPR cel impostors
    # receive stepped cel shading + shadow tint + rim highlights matching forward foliage & opaque meshes!
    var inst_mat_ov = s.bit_and(s.load_word(b_inst, s.iadd(ib, s.uint(34))), s.uint(0xFFFF))
    var target_cel_mat = s.select_u(s.ine(push_cel_w, s.uint(0)), s.isub(push_cel_w, s.uint(1)), inst_mat_ov)
    var cel_e_v = s.uvar(s.uint(0xFFFFFFFF))
    var cel_thresh_v = s.fvar(s.float(0.48))
    var cel_feather_v = s.fvar(s.float(0.015))
    s.begin_if(s.logical_and(s.logical_not(is_furnace), s.ine(target_cel_mat, s.uint(0xFFFF))))
    var n_cel = s.umin(
        s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_CEL_COUNT_WORD))),
        s.uint(UInt32(AAA_MAX_CEL_MATERIALS)),
    )
    var ci_v = s.uvar(s.uint(0))
    s.begin_loop()
    var ci = s.load_u(ci_v)
    s.break_if(s.uge(ci, n_cel))
    var e_off = s.iadd(
        s.uint(UInt32(AAA_GLOBALS_CEL_TABLE_WORD)),
        s.imul(ci, s.uint(UInt32(AAA_CEL_ENTRY_WORDS))),
    )
    var w0_e = s.load_word(b_globals, e_off)
    s.begin_if(s.ieq(s.bit_and(w0_e, s.uint(0xFFFF)), target_cel_mat))
    s.store(cel_e_v, e_off)
    s.break_if(s.ieq(s.uint(1), s.uint(1)))
    s.end_if()
    s.store(ci_v, s.iadd(ci, s.uint(1)))
    s.end_loop()
    s.end_if()

    var cel_e = s.load_u(cel_e_v)
    var is_cel = s.ine(cel_e, s.uint(0xFFFFFFFF))
    s.begin_if(is_cel)
    var cel_sh_r = s.load_float(b_globals, s.iadd(cel_e, s.uint(2)))
    var cel_sh_g = s.load_float(b_globals, s.iadd(cel_e, s.uint(3)))
    var cel_sh_b = s.load_float(b_globals, s.iadd(cel_e, s.uint(4)))
    var c_th = s.load_float(b_globals, s.iadd(cel_e, s.uint(5)))
    var c_fe = s.nmax(s.load_float(b_globals, s.iadd(cel_e, s.uint(6))), s.float(0.001))
    var cel_rim_r = s.load_float(b_globals, s.iadd(cel_e, s.uint(7)))
    var cel_rim_g = s.load_float(b_globals, s.iadd(cel_e, s.uint(8)))
    var cel_rim_b = s.load_float(b_globals, s.iadd(cel_e, s.uint(9)))
    var cel_rim_pow = s.nmax(s.load_float(b_globals, s.iadd(cel_e, s.uint(10))), s.float(0.5))
    var cel_rim_th = s.nclamp(s.load_float(b_globals, s.iadd(cel_e, s.uint(11))), s.float(0.05), s.float(0.98))
    var cel_amb = s.nmax(s.load_float(b_globals, s.iadd(cel_e, s.uint(23))), s.float(0.02))
    s.store(cel_thresh_v, c_th)
    s.store(cel_feather_v, c_fe)
    var cel_sig = s.fmul(ndotl_raw, sun_vis)
    var c_t = s.nclamp(
        s.fdiv(s.fsub(cel_sig, s.fsub(c_th, c_fe)), s.fmul(c_fe, s.float(2.0))),
        s.float(0.0),
        s.float(1.0),
    )
    var c_step = s.fmul(s.fmul(c_t, c_t), s.fma(c_t, s.float(-2.0), s.float(3.0)))
    var sh_r = s.fmul(cel_sh_r, cel_amb)
    var sh_g = s.fmul(cel_sh_g, cel_amb)
    var sh_b = s.fmul(cel_sh_b, cel_amb)
    var cb_r = s.fma(s.fsub(s.float(1.0), sh_r), c_step, sh_r)
    var cb_g = s.fma(s.fsub(s.float(1.0), sh_g), c_step, sh_g)
    var cb_b = s.fma(s.fsub(s.float(1.0), sh_b), c_step, sh_b)
    var ndv = s.nclamp(s.fneg(emit_vec3_dot(s, wn_xv, wn_yv, wn_zv, rd[0], rd[1], rd[2])), s.float(0.0), s.float(1.0))
    var rim_f = s.fpow(s.nmax(s.fsub(s.float(1.0), ndv), s.float(1e-5)), cel_rim_pow)
    var rim_m = s.fmul(s.select_f(s.fgt(rim_f, cel_rim_th), s.float(1.0), s.float(0.0)), c_step)
    var key_r = s.fma(sun_r, s.float(0.3183099), hemi)
    var key_g = s.fma(sun_g, s.float(0.3183099), hemi)
    var key_b = s.fma(sun_b, s.float(0.3183099), hemi)
    s.store(lit_r_v, s.fma(cel_rim_r, rim_m, s.fmul(s.fmul(ar, cb_r), s.fmul(key_r, ao_mul))))
    s.store(lit_g_v, s.fma(cel_rim_g, rim_m, s.fmul(s.fmul(ag, cb_g), s.fmul(key_g, ao_mul))))
    s.store(lit_b_v, s.fma(cel_rim_b, rim_m, s.fmul(s.fmul(ab, cb_b), s.fmul(key_b, ao_mul))))
    s.end_if()

    # Flint v20 #015: Clustered punctual lights (`BIND_AAA_CLUSTERS`) at parallaxed shell position
    # `(hx_p, hy_p, hz_p)` with point & spotlight attenuation + cel-stepped ramp when NPR cel is active!
    var cl_total = s.load_word(b_clusters, s.uint(0))
    var cl_add_r = s.fvar(s.float(0.0))
    var cl_add_g = s.fvar(s.float(0.0))
    var cl_add_b = s.fvar(s.float(0.0))
    s.begin_if(s.logical_and(s.logical_not(is_furnace), s.ine(cl_total, s.uint(0))))
    var cl_near = s.nmax(s.float(0.01), s.load_float(b_clusters, s.uint(1)))
    var cl_log_ratio = s.nmax(s.float(1e-4), s.load_float(b_clusters, s.uint(3)))
    var cl_x = s.umin(
        s.uint(UInt32(AAA_CLUSTER_X - 1)),
        s.udiv(s.imul(px, s.uint(UInt32(AAA_CLUSTER_X))), s.umax(w_u, s.uint(1))),
    )
    var cl_y = s.umin(
        s.uint(UInt32(AAA_CLUSTER_Y - 1)),
        s.udiv(s.imul(py, s.uint(UInt32(AAA_CLUSTER_Y))), s.umax(h_u, s.uint(1))),
    )
    var cl_znorm = s.nclamp(
        s.fdiv(s.log2(s.nmax(s.float(1.0), s.fdiv(z_lin, cl_near))), cl_log_ratio),
        s.float(0.0),
        s.float(0.9999),
    )
    var cl_z = s.umin(
        s.uint(UInt32(AAA_CLUSTER_Z - 1)),
        s.saturate_uint(s.fmul(cl_znorm, s.float(Float32(AAA_CLUSTER_Z)))),
    )
    var cl_id = s.iadd(
        s.imul(cl_z, s.uint(UInt32(AAA_CLUSTER_X * AAA_CLUSTER_Y))),
        s.iadd(s.imul(cl_y, s.uint(UInt32(AAA_CLUSTER_X))), cl_x),
    )
    var cl_cnt = s.umin(
        s.uint(UInt32(AAA_MAX_LIGHTS_PER_CLUSTER)),
        s.load_word(b_clusters, s.iadd(s.uint(UInt32(AAA_CLUSTER_COUNTS_BASE)), cl_id)),
    )
    var cl_list = s.iadd(
        s.uint(UInt32(AAA_CLUSTER_INDICES_BASE)),
        s.imul(cl_id, s.uint(UInt32(AAA_MAX_LIGHTS_PER_CLUSTER))),
    )
    var cl_cth = s.load_f(cel_thresh_v)
    var cl_cfe = s.load_f(cel_feather_v)
    var cl_inv_2fe = s.fdiv(s.float(1.0), s.nmax(s.float(0.002), s.fmul(cl_cfe, s.float(2.0))))
    var cl_th_lo = s.fsub(cl_cth, cl_cfe)
    var cl_k = s.uvar(s.uint(0))
    s.begin_loop()
    var ki = s.load_u(cl_k)
    s.break_if(s.uge(ki, cl_cnt))
    var li = s.load_word(b_clusters, s.iadd(cl_list, ki))
    var l_off = s.iadd(
        s.uint(UInt32(AAA_CLUSTER_LIGHTS_BASE)),
        s.imul(li, s.uint(UInt32(AAA_CLUSTER_LIGHT_WORDS))),
    )
    var lpx = s.load_float(b_clusters, l_off)
    var lpy = s.load_float(b_clusters, s.iadd(l_off, s.uint(1)))
    var lpz = s.load_float(b_clusters, s.iadd(l_off, s.uint(2)))
    var lrad = s.nmax(s.float(0.1), s.load_float(b_clusters, s.iadd(l_off, s.uint(3))))
    var lrr = s.load_float(b_clusters, s.iadd(l_off, s.uint(4)))
    var lrg = s.load_float(b_clusters, s.iadd(l_off, s.uint(5)))
    var lrb = s.load_float(b_clusters, s.iadd(l_off, s.uint(6)))
    var lkind = s.bit_and(s.load_word(b_clusters, s.iadd(l_off, s.uint(7))), s.uint(0xFF))
    var laux_x = s.load_float(b_clusters, s.iadd(l_off, s.uint(8)))
    var laux_y = s.load_float(b_clusters, s.iadd(l_off, s.uint(9)))
    var laux_z = s.load_float(b_clusters, s.iadd(l_off, s.uint(10)))
    var lp0 = s.load_float(b_clusters, s.iadd(l_off, s.uint(11)))
    var lp1 = s.load_float(b_clusters, s.iadd(l_off, s.uint(15)))

    var rlx = s.fsub(lpx, hx_p)
    var rly = s.fsub(lpy, hy_p)
    var rlz = s.fsub(lpz, hz_p)
    var ld2 = s.fma(rlx, rlx, s.fma(rly, rly, s.fmul(rlz, rlz)))
    var r2 = s.fmul(lrad, lrad)
    s.begin_if(s.flt(ld2, r2))
    var inv_d = s.inverse_sqrt(s.nmax(s.float(1e-6), ld2))
    var ldx = s.fmul(rlx, inv_d)
    var ldy = s.fmul(rly, inv_d)
    var ldz = s.fmul(rlz, inv_d)
    var q = s.fdiv(ld2, r2)
    var q2 = s.nclamp(s.fsub(s.float(1.0), s.fmul(q, q)), s.float(0.0), s.float(1.0))
    var atten_v = s.fvar(s.fdiv(s.fmul(q2, q2), s.fadd(ld2, s.float(0.25))))
    s.begin_if(s.ieq(lkind, s.uint(AAA_LIGHT_SPOT)))
    var cos_c = s.fneg(s.fma(ldx, laux_x, s.fma(ldy, laux_y, s.fmul(ldz, laux_z))))
    var sw = s.nclamp(s.fmul(s.fsub(cos_c, lp0), lp1), s.float(0.0), s.float(1.0))
    s.store(atten_v, s.fmul(s.load_f(atten_v), s.fmul(sw, sw)))
    s.end_if()
    var l_nd = s.nmax(s.float(0.0), emit_vec3_dot(s, wn_xv, wn_yv, wn_zv, ldx, ldy, ldz))
    var l_pbr_k = s.fmul(l_nd, s.float(0.3183099))
    var l_ct = s.nclamp(s.fmul(s.fsub(l_nd, cl_th_lo), cl_inv_2fe), s.float(0.0), s.float(1.0))
    var l_cstep = s.fmul(s.fmul(l_ct, l_ct), s.fma(l_ct, s.float(-2.0), s.float(3.0)))
    var l_cel_k = s.fmul(l_cstep, s.float(0.3183099))
    var l_eff = s.fmul(s.select_f(is_cel, l_cel_k, l_pbr_k), s.load_f(atten_v))
    s.store(cl_add_r, s.fma(lrr, l_eff, s.load_f(cl_add_r)))
    s.store(cl_add_g, s.fma(lrg, l_eff, s.load_f(cl_add_g)))
    s.store(cl_add_b, s.fma(lrb, l_eff, s.load_f(cl_add_b)))
    s.end_if()
    s.store(cl_k, s.iadd(ki, s.uint(1)))
    s.end_loop()
    s.end_if()

    var lit_r = s.fma(s.fmul(ar, ao_mul), s.load_f(cl_add_r), s.load_f(lit_r_v))
    var lit_g = s.fma(s.fmul(ag, ao_mul), s.load_f(cl_add_g), s.load_f(lit_g_v))
    var lit_b = s.fma(s.fmul(ab, ao_mul), s.load_f(cl_add_b), s.load_f(lit_b_v))
    s.begin_if(demod_gi)
    s.store_float(b_post, post_hb, lit_r)
    s.store_float(b_post, s.iadd(post_hb, s.uint(1)), lit_g)
    s.store_float(b_post, s.iadd(post_hb, s.uint(2)), lit_b)
    s.store_float(b_post, s.iadd(post_hb, s.uint(3)), s.float(0.0))
    s.store_float(b_post, s.iadd(post_hb, s.uint(4)), s.float(0.0))
    s.store_float(b_post, s.iadd(post_hb, s.uint(5)), s.float(0.0))
    s.store_float(b_post, s.iadd(post_hb, s.uint(6)), vel_u)
    s.store_float(b_post, s.iadd(post_hb, s.uint(7)), vel_v)
    s.end_if()
    s.store_float(b_hdr, hb, s.select_f(demod_gi, s.float(0.0), lit_r))
    s.store_float(b_hdr, s.iadd(hb, s.uint(1)), s.select_f(demod_gi, s.float(0.0), lit_g))
    s.store_float(b_hdr, s.iadd(hb, s.uint(2)), s.select_f(demod_gi, s.float(0.0), lit_b))
    s.end_if()

    # Write parallaxed linear depth & reprojected billboard motion vectors for TSR v4 stability
    s.store_float(b_hdr, s.iadd(hb, s.uint(3)), z_lin)
    s.store_float(b_hdr, s.iadd(hb, s.uint(4)), vel_u)
    s.store_float(b_hdr, s.iadd(hb, s.uint(5)), vel_v)
    return s.finish()


def impostor_visbuffer_resolve_shader() -> List[UInt32]:
    """Alias for `impostor_resolve_normal_ao_shader` with per-instance RGB tint (`#079`)."""
    return impostor_resolve_normal_ao_shader()
