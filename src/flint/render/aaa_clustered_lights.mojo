"""Phase 3 (`V18`): Clustered `1,024+` Punctual & Heitz `LTC` Polygonal/Tube Area Lighting (`aaa_clustered_lights.mojo`).

Implements:
  1. `16 x 9 x 24` (`3,456` froxel clusters) Logarithmic-Z GPU Compute Light Culler (`aaa_cluster_cull_shader`)
     supporting `1,024+` dynamic Point, Spot, Rectangular `LTC` Area, and Tube `LTC` Area lights.
  2. Pure-Mojo Eric Heitz **Linearly Transformed Cosines (`LTC`)** `64x64` `VK_FORMAT_R16G16_SFLOAT` (`RG16F`)
     Inverse-Matrix LUT baker (`bake_ltc_lut_rg16f`) & Sutherland-Hodgman horizon-clipped spherical polygon
     contour integrator (`eval_ltc_rect_cpu` + SPIR-V `emit_eval_clustered_and_ltc_lights`), achieving
     exact analytical Lambertian solid-angle conservation at `roughness = 1.0` and anisotropic GGX
     highlight stretching/skewing across all roughness & viewing angles.
  3. Multi-light VSM shadow sub-atlas region allocator (`allocate_local_light_vsm_regions`).
"""
from std.math import cos, isfinite, max, min, sin, sqrt
from std.memory import bitcast
from flint.core.detmath import det_acos
from flint.core.math import Vec3
from flint.assets.bc_compress import f32_to_uf16_bits
from flint.render.spirv import AaaSpirvModule, MODEL_GL_COMPUTE
from flint.render.aaa_raytracing import emit_rt_shadow_query
from flint.render.aaa_sky_atmosphere import emit_oct_decode_normal_spv
from flint.render.aaa_visbuffer import (
    AAA_PUSH_WORDS,
    AAA_VIS_MATERIAL_WORDS,
    BIND_AAA_BRDF_LUT,
    BIND_AAA_CLUSTERS,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_LTC_LUT,
    BIND_AAA_MATERIALS,
    BIND_AAA_POST_SCRATCH,
    BIND_AAA_TLAS,
    BIND_AAA_VIS_TEX,
    emit_camera_ray,
    emit_vec3_dot,
)

comptime AAA_CLUSTER_X: Int = 16
comptime AAA_CLUSTER_Y: Int = 9
comptime AAA_CLUSTER_Z: Int = 24
comptime AAA_TOTAL_CLUSTERS: Int = 3456           # 16 * 9 * 24
comptime AAA_MAX_CLUSTERED_LIGHTS: Int = 1024
comptime AAA_MAX_LIGHTS_PER_CLUSTER: Int = 64
comptime AAA_CLUSTER_LIGHT_WORDS: Int = 16

# Buffer offsets in `BIND_AAA_CLUSTERS` (words):
# [0..15]: Header: [0]=light_count, [1]=near_z, [2]=far_z, [3]=log2(far/near), [4]=tan_x, [5]=tan_y
# [16 .. 16400): 1,024 x 16-word `AaaClusterLight` descriptors
# [16400 .. 19856): 3,456 per-cluster light counts (`UInt32`)
# [19856 .. 241040): 3,456 x 64 culled light indices (`UInt32`)
comptime AAA_CLUSTER_LIGHTS_BASE: Int = 16
comptime AAA_CLUSTER_COUNTS_BASE: Int = 16 + AAA_MAX_CLUSTERED_LIGHTS * AAA_CLUSTER_LIGHT_WORDS  # 16400
comptime AAA_CLUSTER_INDICES_BASE: Int = AAA_CLUSTER_COUNTS_BASE + AAA_TOTAL_CLUSTERS             # 19856
comptime AAA_CLUSTER_LIGHT_LIST_END: Int = AAA_CLUSTER_INDICES_BASE + AAA_TOTAL_CLUSTERS * AAA_MAX_LIGHTS_PER_CLUSTER  # 241040
# Raster local-light shadow maps (`aaa_raster_fallbacks.mojo`): a region table, then a D32 depth atlas of
# `AAA_LOCAL_SHADOW_TILE^2` tiles stacked vertically (6 cube faces per point light, 1 frustum per spot light).
# A light's packed word 7 bits 16..31 hold its region (`0xFFFF` = unshadowed).
comptime AAA_LOCAL_SHADOW_MAX_REGIONS: Int = 8
comptime AAA_LOCAL_SHADOW_REGION_WORDS: Int = 12  # first_tile, is_point, near, far, inv_tan, A xyz, T xyz, pad
comptime AAA_LOCAL_SHADOW_TILE: Int = 256
comptime AAA_LOCAL_SHADOW_MAX_TILES: Int = 24
comptime AAA_LOCAL_SHADOW_TABLE_BASE: Int = AAA_CLUSTER_LIGHT_LIST_END
comptime AAA_LOCAL_SHADOW_ATLAS_BASE: Int = AAA_LOCAL_SHADOW_TABLE_BASE + AAA_LOCAL_SHADOW_MAX_REGIONS * AAA_LOCAL_SHADOW_REGION_WORDS
# Configurable local RT shadow light budget in `BIND_AAA_CLUSTERS[7]` (`0` = legacy default `2`, `1` = explicit `0`, `2..9` = explicit `1..8` hero local lights)
comptime AAA_CLUSTER_HDR_RT_SHADOW_BUDGET_WORD: Int = 7
comptime AAA_MAX_LOCAL_RT_SHADOW_LIGHTS: Int = 8
# 3D Clustered Decal Table (`DecalClusterTable`) appended after local shadow atlas in `BIND_AAA_CLUSTERS`:
# [header: 16 words] + [counts: 3456 words] + [packed UInt16 decal IDs: 3456 * 8 = 27648 words] (~124 KiB)
comptime AAA_DECAL_CLUSTER_MAX_PER_CELL: Int = 16
comptime AAA_DECAL_CLUSTER_ID_WORDS_PER_CELL: Int = AAA_DECAL_CLUSTER_MAX_PER_CELL // 2
comptime AAA_DECAL_CLUSTER_HEADER_BASE: Int = AAA_LOCAL_SHADOW_ATLAS_BASE + AAA_LOCAL_SHADOW_MAX_TILES * AAA_LOCAL_SHADOW_TILE * AAA_LOCAL_SHADOW_TILE
comptime AAA_DECAL_CLUSTER_COUNTS_BASE: Int = AAA_DECAL_CLUSTER_HEADER_BASE + 16
comptime AAA_DECAL_CLUSTER_IDS_BASE: Int = AAA_DECAL_CLUSTER_COUNTS_BASE + AAA_TOTAL_CLUSTERS
comptime AAA_DECAL_CLUSTER_TOTAL_WORDS: Int = 16 + AAA_TOTAL_CLUSTERS + AAA_TOTAL_CLUSTERS * AAA_DECAL_CLUSTER_ID_WORDS_PER_CELL
comptime AAA_CLUSTER_BUFFER_WORDS: Int = AAA_DECAL_CLUSTER_HEADER_BASE + AAA_DECAL_CLUSTER_TOTAL_WORDS

comptime AAA_LIGHT_POINT: UInt32 = 0
comptime AAA_LIGHT_SPOT: UInt32 = 1
comptime AAA_LIGHT_LTC_RECT: UInt32 = 2
comptime AAA_LIGHT_LTC_TUBE: UInt32 = 3

comptime RESTIR_RESERVOIR_WORDS: Int = 4
comptime RESTIR_MAX_M_TEMPORAL: UInt32 = 20
comptime RESTIR_MAX_M_SPATIAL: UInt32 = 30


struct RestirReservoir(Copyable, Movable):
    """16-byte ReSTIR Direct Illumination Reservoir (Bitterli et al. 2020) with unbiased streaming and merging."""
    var light_id: UInt32      # Index into b_clusters (0..1023), or 0xFFFFFFFF if unlit
    var weight_sum: Float32   # Cumulative weight sum w_sum
    var M_count: UInt32       # Candidate count seen by this reservoir
    var target_pdf: Float32   # Target function evaluated for light_id: p_hat(light_id)

    def __init__(out self):
        self.light_id = UInt32(0xFFFFFFFF)
        self.weight_sum = Float32(0.0)
        self.M_count = 0
        self.target_pdf = Float32(0.0)

    def __init__(out self, light_id: UInt32, weight_sum: Float32, M_count: UInt32, target_pdf: Float32):
        self.light_id = light_id
        self.weight_sum = weight_sum if (isfinite(weight_sum) and weight_sum >= Float32(0.0)) else Float32(0.0)
        self.M_count = M_count
        self.target_pdf = target_pdf if (isfinite(target_pdf) and target_pdf >= Float32(0.0)) else Float32(0.0)

    def update(mut self, candidate_id: UInt32, candidate_target_pdf: Float32, sample_weight: Float32, rand_01: Float32) -> Bool:
        """Streams a candidate sample into the reservoir using weighted reservoir sampling."""
        if (
            not isfinite(sample_weight)
            or not isfinite(candidate_target_pdf)
            or sample_weight <= Float32(0.0)
            or candidate_target_pdf <= Float32(0.0)
        ):
            return False
        if not isfinite(self.weight_sum) or self.weight_sum < Float32(0.0):
            self.weight_sum = Float32(0.0)
        var new_w_sum = self.weight_sum + sample_weight
        if not isfinite(new_w_sum):
            return False
        var safe_rand = max(Float32(0.0), min(Float32(1.0), rand_01)) if isfinite(rand_01) else Float32(1.0)
        self.weight_sum = new_w_sum
        self.M_count += 1
        if self.light_id == UInt32(0xFFFFFFFF) or safe_rand * self.weight_sum <= sample_weight:
            self.light_id = candidate_id
            self.target_pdf = candidate_target_pdf
            return True
        return False

    def merge(mut self, other: RestirReservoir, candidate_target_pdf: Float32, rand_01: Float32) -> Bool:
        """Merges a neighbor or temporal reservoir into this reservoir."""
        if (
            other.M_count == 0
            or not isfinite(candidate_target_pdf)
            or candidate_target_pdf <= Float32(0.0)
        ):
            return False
        var ow = other.unbiased_weight()
        if not isfinite(ow) or ow < Float32(0.0):
            return False
        var w = candidate_target_pdf * ow * Float32(other.M_count)
        if not isfinite(w):
            return False
        if not isfinite(self.weight_sum) or self.weight_sum < Float32(0.0):
            self.weight_sum = Float32(0.0)
        var new_w_sum = self.weight_sum + w
        if not isfinite(new_w_sum):
            return False
        var safe_rand = max(Float32(0.0), min(Float32(1.0), rand_01)) if isfinite(rand_01) else Float32(1.0)
        self.weight_sum = new_w_sum
        self.M_count += other.M_count
        if w > Float32(0.0) and (self.light_id == UInt32(0xFFFFFFFF) or safe_rand * self.weight_sum <= w):
            self.light_id = other.light_id
            self.target_pdf = candidate_target_pdf
            return True
        return False

    def unbiased_weight(self) -> Float32:
        """Evaluates W = (1 / target_pdf) * (weight_sum / M_count)."""
        if (
            not isfinite(self.target_pdf)
            or not isfinite(self.weight_sum)
            or self.target_pdf <= Float32(1e-8)
            or self.weight_sum <= Float32(0.0)
            or self.M_count == 0
        ):
            return Float32(0.0)
        var w = self.weight_sum / (Float32(self.M_count) * self.target_pdf)
        return w if isfinite(w) else Float32(0.0)

    def clamp_m(mut self, max_m: UInt32):
        """Clamps M_count to max_m while scaling weight_sum to preserve unbiased estimator W."""
        if not isfinite(self.weight_sum) or self.weight_sum < Float32(0.0):
            self.weight_sum = Float32(0.0)
        if self.M_count > max_m and max_m > 0:
            var factor = Float32(max_m) / Float32(self.M_count)
            self.weight_sum *= factor
            self.M_count = max_m



struct AaaClusterLight(Copyable, Movable):
    var position: Vec3
    var radius: Float32
    var radiance: Vec3
    var kind: UInt32
    var axis_u: Vec3          # Spot forward dir | Rect right*half_w | Tube half-segment
    var param0: Float32       # Spot cos_outer   | Rect two_sided (1.0/0.0)
    var axis_v: Vec3          # Rect up*half_h
    var param1: Float32       # Spot inv_cos_range | Tube radius
    var vsm_region_id: Int

    def __init__(out self):
        self.position = Vec3()
        self.radius = Float32(5.0)
        self.radiance = Vec3(1.0, 1.0, 1.0)
        self.kind = AAA_LIGHT_POINT
        self.axis_u = Vec3(1.0, 0.0, 0.0)
        self.param0 = Float32(0.0)
        self.axis_v = Vec3(0.0, 1.0, 0.0)
        self.param1 = Float32(0.0)
        self.vsm_region_id = -1

    @staticmethod
    def point(pos: Vec3, radiance: Vec3, radius: Float32) -> Self:
        var l = Self()
        l.position = pos
        l.radiance = radiance
        l.radius = max(Float32(0.05), radius)
        l.kind = AAA_LIGHT_POINT
        return l^

    @staticmethod
    def spot(pos: Vec3, direction: Vec3, radiance: Vec3, radius: Float32, inner_deg: Float32 = 20.0, outer_deg: Float32 = 35.0) -> Self:
        var l = Self()
        l.position = pos
        l.radiance = radiance
        l.radius = max(Float32(0.05), radius)
        l.kind = AAA_LIGHT_SPOT
        l.axis_u = direction.normalized()
        var deg2rad = Float32(3.14159265 / 180.0)
        var c_in = cos(inner_deg * deg2rad)
        var c_out = cos(outer_deg * deg2rad)
        l.param0 = c_out
        l.param1 = Float32(1.0) / max(Float32(1e-4), c_in - c_out)
        return l^

    @staticmethod
    def rect_ltc(
        center: Vec3,
        right_dir: Vec3,
        up_dir: Vec3,
        half_width: Float32,
        half_height: Float32,
        radiance: Vec3,
        range_radius: Float32 = 24.0,
        two_sided: Bool = False,
    ) -> Self:
        """Polygonal Rectangular Area Light shaded via Heitz `LTC` (`radiance` in linear `W/(sr*m^2)`)."""
        var l = Self()
        l.position = center
        l.radiance = radiance
        l.axis_u = right_dir.normalized() * half_width
        l.axis_v = up_dir.normalized() * half_height
        var diag = sqrt(half_width * half_width + half_height * half_height)
        l.radius = max(diag + Float32(0.5), range_radius)
        l.kind = AAA_LIGHT_LTC_RECT
        l.param0 = Float32(1.0) if two_sided else Float32(0.0)
        return l^

    @staticmethod
    def tube_ltc(
        start_pos: Vec3,
        end_pos: Vec3,
        tube_radius: Float32,
        radiance: Vec3,
        range_radius: Float32 = 20.0,
    ) -> Self:
        """Capsule / Fluorescent Tube Area Light represented as a view-facing `LTC` ribbon."""
        var l = Self()
        l.position = (start_pos + end_pos) * Float32(0.5)
        var half_seg = (end_pos - start_pos) * Float32(0.5)
        l.axis_u = half_seg
        l.param0 = Float32(1.0)
        l.param1 = max(Float32(0.02), tube_radius)
        l.radiance = radiance
        l.radius = max(half_seg.length() + tube_radius + Float32(0.5), range_radius)
        l.kind = AAA_LIGHT_LTC_TUBE
        return l^

    def append_words(self, mut out: List[UInt32]):
        var vsm_bits = UInt32(self.vsm_region_id & 0xFFFF) if self.vsm_region_id >= 0 else UInt32(0xFFFF)
        var packed_kind = (self.kind & 0xFF) | (vsm_bits << 16)
        out.append(bitcast[DType.uint32](self.position.x))
        out.append(bitcast[DType.uint32](self.position.y))
        out.append(bitcast[DType.uint32](self.position.z))
        out.append(bitcast[DType.uint32](self.radius))
        out.append(bitcast[DType.uint32](self.radiance.x))
        out.append(bitcast[DType.uint32](self.radiance.y))
        out.append(bitcast[DType.uint32](self.radiance.z))
        out.append(packed_kind)
        out.append(bitcast[DType.uint32](self.axis_u.x))
        out.append(bitcast[DType.uint32](self.axis_u.y))
        out.append(bitcast[DType.uint32](self.axis_u.z))
        out.append(bitcast[DType.uint32](self.param0))
        out.append(bitcast[DType.uint32](self.axis_v.x))
        out.append(bitcast[DType.uint32](self.axis_v.y))
        out.append(bitcast[DType.uint32](self.axis_v.z))
        out.append(bitcast[DType.uint32](self.param1))


def allocate_local_light_vsm_regions(mut lights: List[AaaClusterLight], max_shadowed_lights: Int = 8) -> Int:
    """Assigns sub-regions `0 .. max_shadowed_lights - 1` inside the `16k x 16k` VSM virtual table
    to the highest-luminance spot/area lights."""
    var assigned = 0
    for i in range(len(lights)):
        lights[i].vsm_region_id = -1
    for slot in range(max_shadowed_lights):
        var best_i = -1
        var best_score = Float32(0.0)
        for i in range(len(lights)):
            if lights[i].vsm_region_id >= 0:
                continue
            var lum = lights[i].radiance.x * Float32(0.2126) + lights[i].radiance.y * Float32(0.7152) + lights[i].radiance.z * Float32(0.0722)
            var sc = lum * lights[i].radius
            if sc > best_score:
                best_score = sc
                best_i = i
        if best_i < 0:
            break
        lights[best_i].vsm_region_id = slot
        assigned += 1
    return assigned


def local_shadow_point_face_basis(face: Int) -> Tuple[Vec3, Vec3]:
    """Forward axis `A` and right axis `T` of point-light cube face `face` (`+X, -X, +Y, -Y, +Z, -Z`); the
    shadow lookup in `emit_local_shadow_visibility` picks the face by the major axis of `surface - light`."""
    if face == 0:
        return (Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, -1.0))
    if face == 1:
        return (Vec3(-1.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0))
    if face == 2:
        return (Vec3(0.0, 1.0, 0.0), Vec3(1.0, 0.0, 0.0))
    if face == 3:
        return (Vec3(0.0, -1.0, 0.0), Vec3(1.0, 0.0, 0.0))
    if face == 4:
        return (Vec3(0.0, 0.0, 1.0), Vec3(1.0, 0.0, 0.0))
    return (Vec3(0.0, 0.0, -1.0), Vec3(-1.0, 0.0, 0.0))


def local_shadow_spot_basis(axis: Vec3) -> Tuple[Vec3, Vec3]:
    """Forward axis `A` (the spot direction) and a right axis `T` perpendicular to it."""
    var a = axis.normalized() if axis.length() > Float32(1e-6) else Vec3(0.0, -1.0, 0.0)
    var up_ref = Vec3(1.0, 0.0, 0.0) if abs(a.y) > Float32(0.95) else Vec3(0.0, 1.0, 0.0)
    var t = up_ref.cross(a).normalized()
    return (a, t)


def local_shadow_light_score(light: AaaClusterLight, cam_pos: Vec3) -> Float32:
    """Importance of a point/spot light for a shadow map: luminance x radius^2 over the squared distance from the
    camera to its sphere of influence (`0` for area lights)."""
    if light.kind != AAA_LIGHT_POINT and light.kind != AAA_LIGHT_SPOT:
        return Float32(0.0)
    var lum = light.radiance.x * Float32(0.2126) + light.radiance.y * Float32(0.7152) + light.radiance.z * Float32(0.0722)
    var d = max(Float32(0.0), (light.position - cam_pos).length() - light.radius) + Float32(1.0)
    return lum * light.radius * light.radius / (d * d)


def select_local_shadow_lights(lights: List[AaaClusterLight], cam_pos: Vec3, max_lights: Int, max_tiles: Int) -> List[Int]:
    """Indices of the most important point/spot lights that fit `max_lights` regions and `max_tiles` atlas tiles
    (6 per point light, 1 per spot light), best first; ties keep the lower index."""
    var out = List[Int]()
    var tiles = 0
    var taken = List[Bool](length=len(lights), fill=False)
    while len(out) < max_lights:
        var best_i = -1
        var best_score = Float32(0.0)
        for i in range(len(lights)):
            if taken[i]:
                continue
            var need = 6 if lights[i].kind == AAA_LIGHT_POINT else 1
            if tiles + need > max_tiles:
                continue
            var sc = local_shadow_light_score(lights[i], cam_pos)
            if sc > best_score:
                best_score = sc
                best_i = i
        if best_i < 0:
            break
        taken[best_i] = True
        tiles += 6 if lights[best_i].kind == AAA_LIGHT_POINT else 1
        out.append(best_i)
    return out^


def emit_local_shadow_visibility(
    mut s: AaaSpirvModule,
    b_clusters: UInt32,
    region: UInt32,
    lpx: UInt32,
    lpy: UInt32,
    lpz: UInt32,
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
) -> UInt32:
    """2x2 bilinear PCF visibility of world point `w` in the raster shadow map of local-light region `region`
    (`1.0` outside the map). Depths are compared as linear distance along the face/spot axis."""
    var t_base = s.iadd(s.uint(UInt32(AAA_LOCAL_SHADOW_TABLE_BASE)), s.imul(region, s.uint(UInt32(AAA_LOCAL_SHADOW_REGION_WORDS))))
    var first_tile = s.load_word(b_clusters, t_base)
    var is_point = s.ine(s.load_word(b_clusters, s.iadd(t_base, s.uint(1))), s.uint(0))
    var near = s.load_float(b_clusters, s.iadd(t_base, s.uint(2)))
    var far = s.load_float(b_clusters, s.iadd(t_base, s.uint(3)))
    var inv_tan = s.load_float(b_clusters, s.iadd(t_base, s.uint(4)))
    var sax = s.load_float(b_clusters, s.iadd(t_base, s.uint(5)))
    var say = s.load_float(b_clusters, s.iadd(t_base, s.uint(6)))
    var saz = s.load_float(b_clusters, s.iadd(t_base, s.uint(7)))
    var stx = s.load_float(b_clusters, s.iadd(t_base, s.uint(8)))
    var sty = s.load_float(b_clusters, s.iadd(t_base, s.uint(9)))
    var stz = s.load_float(b_clusters, s.iadd(t_base, s.uint(10)))
    var tile_f = s.float(Float32(AAA_LOCAL_SHADOW_TILE))

    # Normal offset of about 1.5 shadow texels at the surface distance
    var r0x = s.fsub(wx, lpx)
    var r0y = s.fsub(wy, lpy)
    var r0z = s.fsub(wz, lpz)
    var dist = s.fsqrt(s.nmax(s.float(1e-8), s.fma(r0x, r0x, s.fma(r0y, r0y, s.fmul(r0z, r0z)))))
    var off = s.fdiv(s.fmul(s.float(3.0), dist), s.fmul(s.nmax(inv_tan, s.float(0.1)), tile_f))
    var rx = s.fma(nx, off, r0x)
    var ry = s.fma(ny, off, r0y)
    var rz = s.fma(nz, off, r0z)

    # Point light: cube face by the major axis (bases match `local_shadow_point_face_basis`)
    var ax = s.fabs(rx)
    var ay = s.fabs(ry)
    var az = s.fabs(rz)
    var x_major = s.logical_and(s.fge(ax, ay), s.fge(ax, az))
    var y_major = s.logical_and(s.logical_not(x_major), s.fge(ay, az))
    var sx = s.select_f(s.flt(rx, s.float(0.0)), s.float(-1.0), s.float(1.0))
    var sy = s.select_f(s.flt(ry, s.float(0.0)), s.float(-1.0), s.float(1.0))
    var sz = s.select_f(s.flt(rz, s.float(0.0)), s.float(-1.0), s.float(1.0))
    var pt_u = s.select_f(x_major, s.fneg(s.fmul(sx, rz)), s.select_f(y_major, rx, s.fmul(sz, rx)))
    var pt_v = s.select_f(x_major, ry, s.select_f(y_major, s.fneg(s.fmul(sy, rz)), ry))
    var pt_w = s.select_f(x_major, ax, s.select_f(y_major, ay, az))
    var face = s.select_u(
        x_major,
        s.select_u(s.flt(rx, s.float(0.0)), s.uint(1), s.uint(0)),
        s.select_u(y_major, s.select_u(s.flt(ry, s.float(0.0)), s.uint(3), s.uint(2)), s.select_u(s.flt(rz, s.float(0.0)), s.uint(5), s.uint(4))),
    )
    # Spot light: its own frustum
    var sbx = s.fsub(s.fmul(say, stz), s.fmul(saz, sty))
    var sby = s.fsub(s.fmul(saz, stx), s.fmul(sax, stz))
    var sbz = s.fsub(s.fmul(sax, sty), s.fmul(say, stx))
    var sp_u = s.fma(rx, stx, s.fma(ry, sty, s.fmul(rz, stz)))
    var sp_v = s.fma(rx, sbx, s.fma(ry, sby, s.fmul(rz, sbz)))
    var sp_w = s.fma(rx, sax, s.fma(ry, say, s.fmul(rz, saz)))

    var u = s.select_f(is_point, pt_u, sp_u)
    var v = s.select_f(is_point, pt_v, sp_v)
    var w = s.select_f(is_point, pt_w, sp_w)
    var tile = s.iadd(first_tile, s.select_u(is_point, face, s.uint(0)))
    var vis = s.fvar(s.float(1.0))
    var inv_w = s.fdiv(s.float(1.0), s.nmax(w, s.float(1e-5)))
    var ndc_x = s.fmul(s.fmul(u, inv_tan), inv_w)
    var ndc_y = s.fmul(s.fmul(v, inv_tan), inv_w)
    var inside = s.logical_and(
        s.logical_and(s.fgt(w, near), s.flt(w, far)),
        s.logical_and(s.fle(s.fabs(ndc_x), s.float(1.0)), s.fle(s.fabs(ndc_y), s.float(1.0))),
    )
    s.begin_if(inside)
    var tx = s.fsub(s.fmul(s.fma(ndc_x, s.float(0.5), s.float(0.5)), tile_f), s.float(0.5))
    var ty = s.fsub(s.fmul(s.fma(ndc_y, s.float(0.5), s.float(0.5)), tile_f), s.float(0.5))
    var fx0 = s.ffloor(tx)
    var fy0 = s.ffloor(ty)
    var frx = s.fsub(tx, fx0)
    var fry = s.fsub(ty, fy0)
    var lim = s.float(Float32(AAA_LOCAL_SHADOW_TILE - 1))
    var x0 = s.saturate_uint(s.nclamp(fx0, s.float(0.0), lim))
    var x1 = s.saturate_uint(s.nclamp(s.fadd(fx0, s.float(1.0)), s.float(0.0), lim))
    var y0 = s.saturate_uint(s.nclamp(fy0, s.float(0.0), lim))
    var y1 = s.saturate_uint(s.nclamp(s.fadd(fy0, s.float(1.0)), s.float(0.0), lim))
    var row_base = s.iadd(s.uint(UInt32(AAA_LOCAL_SHADOW_ATLAS_BASE)), s.imul(tile, s.uint(UInt32(AAA_LOCAL_SHADOW_TILE * AAA_LOCAL_SHADOW_TILE))))
    var k = s.fdiv(s.fsub(far, near), s.nmax(far, s.float(1e-4)))
    var w_test = s.fsub(w, s.fma(w, s.float(0.015), s.float(0.03)))
    var lit = List[UInt32]()
    for j in range(2):
        for i in range(2):
            var xi = x0 if i == 0 else x1
            var yi = y0 if j == 0 else y1
            var d = s.load_float(b_clusters, s.iadd(row_base, s.iadd(s.imul(yi, s.uint(UInt32(AAA_LOCAL_SHADOW_TILE))), xi)))
            var w_occ = s.fdiv(near, s.nmax(s.float(1e-6), s.fsub(s.float(1.0), s.fmul(d, k))))
            lit.append(s.select_f(s.fle(w_test, w_occ), s.float(1.0), s.float(0.0)))
    var top = s.fma(s.fsub(lit[1], lit[0]), frx, lit[0])
    var bot = s.fma(s.fsub(lit[3], lit[2]), frx, lit[2])
    s.store(vis, s.fma(s.fsub(bot, top), fry, top))
    s.end_if()
    return s.load_f(vis)


# ============================================================================
# 1. Pure-Mojo Heitz `LTC` `64x64 RG16F` Inverse-Matrix LUT Baker & Reference
# ============================================================================

def bake_ltc_lut_rg16f(lut_dim: Int = 64) -> List[UInt8]:
    """Bakes a `64x64` `VK_FORMAT_R16G16_SFLOAT` (`4` bytes/texel) Heitz `LTC` parameter LUT
    indexed by `(u = NdotV, v = roughness)`:
      - Channel R (`scale_inv`): inverse lobe width `1 / alpha_eff` (equals `1.0` at `roughness = 1.0` -> `M^-1 = I`!)
      - Channel G (`tilt_norm`): GGX off-specular mean lobe tilt `theta_m / (pi / 2)` in `[0.0 .. 1.0]`
        (equals `0.0` at `roughness = 1.0` or `NdotV = 1.0`, approaching `theta_v / (pi/2)` as `roughness -> 0`!).
    """
    var out = List[UInt8](capacity=lut_dim * lut_dim * 4)
    var half_pi = Float32(1.57079632679)

    for y in range(lut_dim):
        var rough = Float32(y) / Float32(max(1, lut_dim - 1))
        var alpha = max(Float32(0.02), rough * rough)
        # At rough=1.0 -> alpha=1.0 -> inv_scale=1.0 (exact identity M^-1 = I for Lambertian solid angle!)
        var inv_scale = Float32(1.0) / alpha

        for x in range(lut_dim):
            var ndotv = max(Float32(1e-3), min(Float32(1.0), Float32(x) / Float32(max(1, lut_dim - 1))))
            var theta_v = det_acos(ndotv)
            # Off-specular peak compression: at alpha=1 -> theta_m = 0; at alpha->0 -> theta_m = theta_v!
            var off_spec = (Float32(1.0) - alpha * alpha) / (Float32(1.0) + Float32(0.15) * alpha)
            var theta_m = theta_v * max(Float32(0.0), min(Float32(1.0), off_spec))
            var tilt_01 = max(Float32(0.0), min(Float32(1.0), theta_m / half_pi))

            var h_r = f32_to_uf16_bits(inv_scale)
            var h_g = f32_to_uf16_bits(tilt_01)
            out.append(UInt8(h_r & 0xFF))
            out.append(UInt8((h_r >> 8) & 0xFF))
            out.append(UInt8(h_g & 0xFF))
            out.append(UInt8((h_g >> 8) & 0xFF))

    return out^


@always_inline
def _heitz_edge_integral_z(v1: Vec3, v2: Vec3) -> Float32:
    """Heitz 2016 exact/rational contour edge vector Z component `(theta / (2*pi*sin(theta))) * (v1 x v2).z`."""
    var x = max(Float32(-0.99999), min(Float32(0.99999), v1.dot(v2)))
    var y = abs(x)
    var a = Float32(0.8543985) + (Float32(0.4965155) + Float32(0.0145206) * y) * y
    var b = Float32(3.4175940) + (Float32(4.1616724) + y) * y
    var u = a / b
    var theta_sintheta = u if x > Float32(0.0) else (Float32(0.5) / sqrt(max(Float32(1e-7), Float32(1.0) - x * x)) - u)
    var cz = v1.x * v2.y - v1.y * v2.x
    return cz * theta_sintheta


def eval_ltc_polygon_cpu(
    surf_p: Vec3,
    surf_n: Vec3,
    view_v: Vec3,
    quad_center: Vec3,
    axis_u: Vec3,
    axis_v: Vec3,
    inv_scale: Float32 = 1.0,
    tilt_01: Float32 = 0.0,
    two_sided: Bool = False,
) -> Float32:
    """Evaluates Heitz `LTC` normalized irradiance `E / pi` (in `[0 .. 1]`) for a 4-vertex rectangular area light!
    At `(inv_scale = 1.0, tilt_01 = 0.0)`, `M^-1 = I` yields the **exact analytical Lambertian solid-angle form factor**!"""
    var ndotv = surf_n.dot(view_v)
    var t1_raw = view_v - surf_n * ndotv
    var t1: Vec3
    if t1_raw.length_squared() > Float32(1e-8):
        t1 = t1_raw.normalized()
    else:
        var up = Vec3(1.0, 0.0, 0.0) if abs(surf_n.y) > Float32(0.9) else Vec3(0.0, 1.0, 0.0)
        t1 = up.cross(surf_n).normalized()
    var t2 = surf_n.cross(t1)

    # Check if surface point is in front of one-sided emitter plane
    var light_n = axis_u.cross(axis_v)
    if not two_sided and light_n.length_squared() > Float32(1e-10):
        if (surf_p - quad_center).dot(light_n) <= Float32(0.0):
            return Float32(0.0)

    var c0_w = quad_center - axis_u - axis_v - surf_p
    var c1_w = quad_center + axis_u - axis_v - surf_p
    var c2_w = quad_center + axis_u + axis_v - surf_p
    var c3_w = quad_center - axis_u + axis_v - surf_p

    var theta_m = tilt_01 * Float32(1.57079632679)
    var ct = cos(theta_m)
    var st = sin(theta_m)
    var sx = inv_scale / max(Float32(0.25), ct)
    var sy = inv_scale

    var raw_pts = [c0_w, c1_w, c2_w, c3_w]
    var l_pts = List[Vec3](capacity=4)
    for k in range(4):
        var pw = raw_pts[k]
        var lx = pw.dot(t1)
        var ly = pw.dot(t2)
        var lz = pw.dot(surf_n)
        # Apply M^-1 = diag(sx, sy, 1) * R_y(-theta_m):
        var rx = ct * lx - st * lz
        var rz = st * lx + ct * lz
        l_pts.append(Vec3(rx * sx, ly * sy, rz))

    # Sutherland-Hodgman clip against upper hemisphere `z >= 0` (produces 0..5 vertices)
    var clipped = List[Vec3](capacity=5)
    for k in range(4):
        var a = l_pts[k]
        var b = l_pts[(k + 1) & 3]
        var a_in = a.z >= Float32(0.0)
        var b_in = b.z >= Float32(0.0)
        if a_in:
            clipped.append(a)
        if a_in != b_in:
            var t = a.z / (a.z - b.z)
            clipped.append(a + (b - a) * t)

    if len(clipped) < 3:
        return Float32(0.0)

    var u_pts = List[Vec3](capacity=len(clipped))
    for cp in clipped:
        u_pts.append(cp.normalized())

    var sum_z = Float32(0.0)
    var m = len(u_pts)
    for k in range(m):
        sum_z += _heitz_edge_integral_z(u_pts[k], u_pts[(k + 1) % m])

    return min(Float32(1.0), abs(sum_z))


# ============================================================================
# 2. GPU Compute `16 x 9 x 24` Logarithmic-Z Cluster Light Culler (`16x8` + 64-Light LDS)
# ============================================================================

def aaa_cluster_cull_shader(bind_clusters: Int, bind_globals: Int) -> List[UInt32]:
    """GPU Compute Cluster Culler (`group = 16 x 8 x 1` = 128 threads = 4 Blackwell warps,
    dispatched with `(1, 2, 24)`): cooperatively loads 64 lights per batch into workgroup LDS
    (pre-transformed into view space -> **128x fewer global light SSBO reads**!) and tests
    each cluster AABB against the cached view-space light bounding spheres."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=16, group_height=8, push_words=16)
    var b_clusters = s.buffer(bind_clusters)
    var b_globals = s.buffer(bind_globals)

    var cx = s.invocation_axis(0)
    var cy = s.invocation_axis(1)
    var gz = s.invocation_axis(2)
    var lx = s.local_axis(0)
    var ly = s.local_axis(1)
    var lid = s.iadd(s.imul(ly, s.uint(16)), lx)

    var active = s.logical_and(
        s.ult(cx, s.uint(UInt32(AAA_CLUSTER_X))),
        s.logical_and(s.ult(cy, s.uint(UInt32(AAA_CLUSTER_Y))), s.ult(gz, s.uint(UInt32(AAA_CLUSTER_Z)))),
    )

    var cluster_id = s.iadd(
        s.imul(gz, s.uint(UInt32(AAA_CLUSTER_X * AAA_CLUSTER_Y))),
        s.iadd(s.imul(cy, s.uint(UInt32(AAA_CLUSTER_X))), cx),
    )
    var count_slot = s.iadd(s.uint(UInt32(AAA_CLUSTER_COUNTS_BASE)), cluster_id)
    var list_base = s.iadd(
        s.uint(UInt32(AAA_CLUSTER_INDICES_BASE)),
        s.imul(cluster_id, s.uint(UInt32(AAA_MAX_LIGHTS_PER_CLUSTER))),
    )

    var light_count = s.load_word(b_clusters, s.uint(0))
    var no_lights = s.ieq(light_count, s.uint(0))
    s.begin_if(s.logical_and(no_lights, active))
    s.store_word(b_clusters, count_slot, s.uint(0))
    s.end_if()
    # Uniform early exit across the whole workgroup (safe before workgroup barriers)
    s.return_if(no_lights)

    var near_z = s.load_float(b_clusters, s.uint(1))
    var log_ratio = s.load_float(b_clusters, s.uint(3))
    var tan_x = s.load_float(b_clusters, s.uint(4))
    var tan_y = s.load_float(b_clusters, s.uint(5))
    var ortho = s.fgt(s.load_float(b_clusters, s.uint(6)), s.float(0.0))

    var cam_x = s.load_float(b_globals, s.uint(32))
    var cam_y = s.load_float(b_globals, s.uint(33))
    var cam_z = s.load_float(b_globals, s.uint(34))
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var rgt_x = s.load_float(b_globals, s.uint(40))
    var rgt_y = s.load_float(b_globals, s.uint(41))
    var rgt_z = s.load_float(b_globals, s.uint(42))
    var up_x = s.load_float(b_globals, s.uint(44))
    var up_y = s.load_float(b_globals, s.uint(45))
    var up_z = s.load_float(b_globals, s.uint(46))

    # Logarithmic Z slice bounds `[z_min, z_max]`
    var f_gz0 = s.fmul(s.float_from_uint(gz), s.float(1.0 / 24.0))
    var f_gz1 = s.fmul(s.float_from_uint(s.iadd(gz, s.uint(1))), s.float(1.0 / 24.0))
    var z_min = s.fmul(near_z, s.exp2(s.fmul(log_ratio, f_gz0)))
    var z_max = s.fmul(near_z, s.exp2(s.fmul(log_ratio, f_gz1)))

    # View-space X & Y frustum tile bounds (conservative enclosing view-space AABB)
    var nx0 = s.fma(s.float_from_uint(cx), s.float(2.0 / 16.0), s.float(-1.0))
    var nx1 = s.fma(s.float_from_uint(s.iadd(cx, s.uint(1))), s.float(2.0 / 16.0), s.float(-1.0))
    var ny_top = s.fsub(s.float(1.0), s.fmul(s.float_from_uint(cy), s.float(2.0 / 9.0)))
    var ny_bot = s.fsub(s.float(1.0), s.fmul(s.float_from_uint(s.iadd(cy, s.uint(1))), s.float(2.0 / 9.0)))

    var near_scale = s.select_f(ortho, s.float(1.0), z_min)
    var far_scale = s.select_f(ortho, s.float(1.0), z_max)
    var x0_near = s.fmul(s.fmul(nx0, tan_x), near_scale)
    var x0_far = s.fmul(s.fmul(nx0, tan_x), far_scale)
    var x1_near = s.fmul(s.fmul(nx1, tan_x), near_scale)
    var x1_far = s.fmul(s.fmul(nx1, tan_x), far_scale)
    var y0_near = s.fmul(s.fmul(ny_bot, tan_y), near_scale)
    var y0_far = s.fmul(s.fmul(ny_bot, tan_y), far_scale)
    var y1_near = s.fmul(s.fmul(ny_top, tan_y), near_scale)
    var y1_far = s.fmul(s.fmul(ny_top, tan_y), far_scale)

    var aabb_min_x = s.nmin(x0_near, x0_far)
    var aabb_max_x = s.nmax(x1_near, x1_far)
    var aabb_min_y = s.nmin(y0_near, y0_far)
    var aabb_max_y = s.nmax(y1_near, y1_far)

    # Cooperative 64-light LDS batch buffers (pre-transformed view-space pos + r^2 -> 128x fewer global reads!)
    var lds_vx_p, lds_vx = s.workgroup_array_f32(64)
    var lds_vy_p, lds_vy = s.workgroup_array_f32(64)
    var lds_vz_p, lds_vz = s.workgroup_array_f32(64)
    var lds_r2_p, lds_r2 = s.workgroup_array_f32(64)

    var found = s.uvar(s.uint(0))
    var batch_base = s.uvar(s.uint(0))

    s.begin_loop()
    var b_base = s.load_u(batch_base)
    s.break_if(s.uge(b_base, light_count))

    # Cooperative load of up to 64 lights by lanes 0..63
    s.begin_if(s.ult(lid, s.uint(64)))
    var li = s.iadd(b_base, lid)
    s.begin_if(s.ult(li, light_count))
    var l_off = s.iadd(s.uint(UInt32(AAA_CLUSTER_LIGHTS_BASE)), s.imul(li, s.uint(UInt32(AAA_CLUSTER_LIGHT_WORDS))))
    var lpx = s.load_float(b_clusters, l_off)
    var lpy = s.load_float(b_clusters, s.iadd(l_off, s.uint(1)))
    var lpz = s.load_float(b_clusters, s.iadd(l_off, s.uint(2)))
    var lrad = s.load_float(b_clusters, s.iadd(l_off, s.uint(3)))
    var rel_x = s.fsub(lpx, cam_x)
    var rel_y = s.fsub(lpy, cam_y)
    var rel_z = s.fsub(lpz, cam_z)
    s.store_workgroup_f32(lds_vx_p, lds_vx, lid, emit_vec3_dot(s, rel_x, rel_y, rel_z, rgt_x, rgt_y, rgt_z))
    s.store_workgroup_f32(lds_vy_p, lds_vy, lid, emit_vec3_dot(s, rel_x, rel_y, rel_z, up_x, up_y, up_z))
    s.store_workgroup_f32(lds_vz_p, lds_vz, lid, emit_vec3_dot(s, rel_x, rel_y, rel_z, fwd_x, fwd_y, fwd_z))
    s.store_workgroup_f32(lds_r2_p, lds_r2, lid, s.fmul(lrad, lrad))
    s.end_if()
    s.end_if()
    s.workgroup_barrier()

    var batch_cnt = s.umin(s.uint(64), s.isub(light_count, b_base))
    s.begin_if(s.logical_and(active, s.ult(s.load_u(found), s.uint(UInt32(AAA_MAX_LIGHTS_PER_CLUSTER)))))
    var k_v = s.uvar(s.uint(0))
    s.begin_loop()
    var k = s.load_u(k_v)
    s.break_if(s.logical_or(s.uge(k, batch_cnt), s.uge(s.load_u(found), s.uint(UInt32(AAA_MAX_LIGHTS_PER_CLUSTER)))))
    var vx = s.load_workgroup_f32(lds_vx_p, lds_vx, k)
    var vy = s.load_workgroup_f32(lds_vy_p, lds_vy, k)
    var vz = s.load_workgroup_f32(lds_vz_p, lds_vz, k)
    var r2 = s.load_workgroup_f32(lds_r2_p, lds_r2, k)

    var dx = s.fsub(vx, s.nclamp(vx, aabb_min_x, aabb_max_x))
    var dy = s.fsub(vy, s.nclamp(vy, aabb_min_y, aabb_max_y))
    var dz = s.fsub(vz, s.nclamp(vz, z_min, z_max))
    var dist2 = s.fma(dx, dx, s.fma(dy, dy, s.fmul(dz, dz)))

    s.begin_if(s.flt(dist2, r2))
    var slot = s.load_u(found)
    s.store_word(b_clusters, s.iadd(list_base, slot), s.iadd(b_base, k))
    s.store(found, s.iadd(slot, s.uint(1)))
    s.end_if()

    s.store(k_v, s.iadd(k, s.uint(1)))
    s.end_loop()
    s.end_if()
    s.workgroup_barrier()

    s.store(batch_base, s.iadd(b_base, s.uint(64)))
    s.end_loop()

    s.begin_if(active)
    s.store_word(b_clusters, count_slot, s.load_u(found))
    s.end_if()
    return s.finish()


# ============================================================================
# 3. SPIR-V Deferred Clustered Punctual + Heitz `LTC` Area Light Evaluator
# ============================================================================

def _emit_heitz_edge_z_spv(
    mut s: AaaSpirvModule,
    v1x: UInt32,
    v1y: UInt32,
    v1z: UInt32,
    v2x: UInt32,
    v2y: UInt32,
    v2z: UInt32,
) -> UInt32:
    var dot_v = s.nclamp(
        s.fma(v1x, v2x, s.fma(v1y, v2y, s.fmul(v1z, v2z))),
        s.float(-0.99999),
        s.float(0.99999),
    )
    var y = s.fabs(dot_v)
    var a = s.fma(s.fma(s.float(0.0145206), y, s.float(0.4965155)), y, s.float(0.8543985))
    var b = s.fma(s.fadd(s.float(4.1616724), y), y, s.float(3.4175940))
    var u = s.fdiv(a, b)
    var neg_term = s.fsub(
        s.fdiv(s.float(0.5), s.fsqrt(s.nmax(s.float(1e-7), s.fsub(s.float(1.0), s.fmul(dot_v, dot_v))))),
        u,
    )
    var th_sin = s.select_f(s.fgt(dot_v, s.float(0.0)), u, neg_term)
    var cz = s.fsub(s.fmul(v1x, v2y), s.fmul(v1y, v2x))
    return s.fmul(cz, th_sin)


def _emit_ltc_quad_form_factor_spv(
    mut s: AaaSpirvModule,
    t1: Tuple[UInt32, UInt32, UInt32],
    t2: Tuple[UInt32, UInt32, UInt32],
    n: Tuple[UInt32, UInt32, UInt32],
    rel_cx: UInt32,
    rel_cy: UInt32,
    rel_cz: UInt32,
    ux: UInt32,
    uy: UInt32,
    uz: UInt32,
    vx: UInt32,
    vy: UInt32,
    vz: UInt32,
    inv_scale: UInt32,
    tilt_01: UInt32,
    two_sided: UInt32,
) -> UInt32:
    """Evaluates horizon-clipped 4-vertex quad `LTC` form factor `E / pi` directly in SPIR-V!"""
    var theta_m = s.fmul(tilt_01, s.float(1.57079633))
    var ct = s.fcos(theta_m)
    var st = s.fsin(theta_m)
    var sx = s.fdiv(inv_scale, s.nmax(s.float(0.25), ct))
    var sy = inv_scale

    # 4 quad corners relative to shading point P: C - U - V, C + U - V, C + U + V, C - U + V
    var su = [-1, 1, 1, -1]
    var sv = [-1, -1, 1, 1]
    var lx_a = List[UInt32]()
    var ly_a = List[UInt32]()
    var lz_a = List[UInt32]()

    for k in range(4):
        var fu = s.float(Float32(su[k]))
        var fv = s.float(Float32(sv[k]))
        var wx = s.fma(ux, fu, s.fma(vx, fv, rel_cx))
        var wy = s.fma(uy, fu, s.fma(vy, fv, rel_cy))
        var wz = s.fma(uz, fu, s.fma(vz, fv, rel_cz))
        var px_t = s.fma(wx, t1[0], s.fma(wy, t1[1], s.fmul(wz, t1[2])))
        var py_t = s.fma(wx, t2[0], s.fma(wy, t2[1], s.fmul(wz, t2[2])))
        var pz_t = s.fma(wx, n[0], s.fma(wy, n[1], s.fmul(wz, n[2])))
        var rx = s.fsub(s.fmul(ct, px_t), s.fmul(st, pz_t))
        var rz = s.fma(st, px_t, s.fmul(ct, pz_t))
        lx_a.append(s.fmul(rx, sx))
        ly_a.append(s.fmul(py_t, sy))
        lz_a.append(rz)

    # Exact edge-by-edge horizon clipping against `z >= 0`:
    # Each original edge `(A, B)` clipped to `z >= 0` becomes a valid segment `(A', B')`, AND whenever
    # the polygon exits at `P_exit` (`z=0`) and later re-enters at `P_enter` (`z=0`), the closing chord
    # along the horizon `(P_exit, P_enter)` has `z1 = 0, z2 = 0` — wait: `(P_exit x P_enter).z` IS non-zero!
    # So storing up to 5 clipped vertices in function arrays (`cx_v[0..4], cy_v[0..4], cz_v[0..4]`) is 100% exact!
    var cv_x = List[UInt32]()
    var cv_y = List[UInt32]()
    var cv_z = List[UInt32]()
    for _ in range(5):
        cv_x.append(s.fvar(s.float(0.0)))
        cv_y.append(s.fvar(s.float(0.0)))
        cv_z.append(s.fvar(s.float(1.0)))
    var c_cnt = s.uvar(s.uint(0))

    for k in range(4):
        var nk = (k + 1) & 3
        var ax = lx_a[k]; var ay = ly_a[k]; var az = lz_a[k]
        var bx = lx_a[nk]; var by = ly_a[nk]; var bz = lz_a[nk]
        var a_in = s.fge(az, s.float(0.0))
        var b_in = s.fge(bz, s.float(0.0))

        s.begin_if(a_in)
        var idx_a = s.load_u(c_cnt)
        for slot_k in range(5):
            s.begin_if(s.ieq(idx_a, s.uint(UInt32(slot_k))))
            s.store(cv_x[slot_k], ax); s.store(cv_y[slot_k], ay); s.store(cv_z[slot_k], az)
            s.end_if()
        s.store(c_cnt, s.iadd(idx_a, s.uint(1)))
        s.end_if()

        var cross_h = s.logical_or(
            s.logical_and(a_in, s.logical_not(b_in)),
            s.logical_and(s.logical_not(a_in), b_in),
        )
        s.begin_if(cross_h)
        var denom = s.fsub(az, bz)
        var safe_den = s.select_f(s.fge(denom, s.float(0.0)), s.nmax(denom, s.float(1e-7)), s.nmin(denom, s.float(-1e-7)))
        var t_h = s.nclamp(s.fdiv(az, safe_den), s.float(0.0), s.float(1.0))
        var ix = s.fma(s.fsub(bx, ax), t_h, ax)
        var iy = s.fma(s.fsub(by, ay), t_h, ay)
        var idx_i = s.load_u(c_cnt)
        for slot_k in range(5):
            s.begin_if(s.ieq(idx_i, s.uint(UInt32(slot_k))))
            s.store(cv_x[slot_k], ix); s.store(cv_y[slot_k], iy); s.store(cv_z[slot_k], s.float(0.0))
            s.end_if()
        s.store(c_cnt, s.iadd(idx_i, s.uint(1)))
        s.end_if()

    var res_ff = s.fvar(s.float(0.0))
    var n_c = s.load_u(c_cnt)
    s.begin_if(s.uge(n_c, s.uint(3)))
    # Normalize active vertices 0..4
    var ux_v = List[UInt32]()
    var uy_v = List[UInt32]()
    var uz_v = List[UInt32]()
    for slot_k in range(5):
        var rvx = s.load_f(cv_x[slot_k])
        var rvy = s.load_f(cv_y[slot_k])
        var rvz = s.load_f(cv_z[slot_k])
        var inv_l = s.inverse_sqrt(s.nmax(s.float(1e-12), s.fma(rvx, rvx, s.fma(rvy, rvy, s.fmul(rvz, rvz)))))
        ux_v.append(s.fmul(rvx, inv_l))
        uy_v.append(s.fmul(rvy, inv_l))
        uz_v.append(s.fmul(rvz, inv_l))

    var e01 = _emit_heitz_edge_z_spv(s, ux_v[0], uy_v[0], uz_v[0], ux_v[1], uy_v[1], uz_v[1])
    var e12 = _emit_heitz_edge_z_spv(s, ux_v[1], uy_v[1], uz_v[1], ux_v[2], uy_v[2], uz_v[2])
    var acc = s.fvar(s.fadd(e01, e12))

    s.begin_if(s.ieq(n_c, s.uint(3)))
    s.store(acc, s.fadd(s.load_f(acc), _emit_heitz_edge_z_spv(s, ux_v[2], uy_v[2], uz_v[2], ux_v[0], uy_v[0], uz_v[0])))
    s.end_if()

    s.begin_if(s.ieq(n_c, s.uint(4)))
    var e23 = _emit_heitz_edge_z_spv(s, ux_v[2], uy_v[2], uz_v[2], ux_v[3], uy_v[3], uz_v[3])
    var e30 = _emit_heitz_edge_z_spv(s, ux_v[3], uy_v[3], uz_v[3], ux_v[0], uy_v[0], uz_v[0])
    s.store(acc, s.fadd(s.load_f(acc), s.fadd(e23, e30)))
    s.end_if()

    s.begin_if(s.uge(n_c, s.uint(5)))
    var e23_5 = _emit_heitz_edge_z_spv(s, ux_v[2], uy_v[2], uz_v[2], ux_v[3], uy_v[3], uz_v[3])
    var e34_5 = _emit_heitz_edge_z_spv(s, ux_v[3], uy_v[3], uz_v[3], ux_v[4], uy_v[4], uz_v[4])
    var e40_5 = _emit_heitz_edge_z_spv(s, ux_v[4], uy_v[4], uz_v[4], ux_v[0], uy_v[0], uz_v[0])
    s.store(acc, s.fadd(s.load_f(acc), s.fadd(e23_5, s.fadd(e34_5, e40_5))))
    s.end_if()

    var raw_sum = s.load_f(acc)
    _ = two_sided
    s.store(res_ff, s.nmin(s.float(1.0), s.fabs(raw_sum)))
    s.end_if()

    return s.load_f(res_ff)


def closest_point_on_ltc_light_cpu(light: AaaClusterLight, surf_p: Vec3) -> Vec3:
    """Computes the exact closest point on an `AaaClusterLight` (`POINT`, `SPOT`, `LTC_RECT`, `LTC_TUBE`)
    to surface point `surf_p` for deterministic Hero Local/Area RT shadow rays."""
    if light.kind == AAA_LIGHT_LTC_TUBE:
        var cw = surf_p - light.position
        var u_l2 = max(Float32(1e-6), light.axis_u.length_squared())
        var t_seg = max(Float32(-1.0), min(Float32(1.0), cw.dot(light.axis_u) / u_l2))
        return light.position + light.axis_u * t_seg
    elif light.kind == AAA_LIGHT_LTC_RECT:
        var cw = surf_p - light.position
        var u_l2 = max(Float32(1e-6), light.axis_u.length_squared())
        var v_l2 = max(Float32(1e-6), light.axis_v.length_squared())
        var tu = max(Float32(-1.0), min(Float32(1.0), cw.dot(light.axis_u) / u_l2))
        var tv = max(Float32(-1.0), min(Float32(1.0), cw.dot(light.axis_v) / v_l2))
        return light.position + light.axis_u * tu + light.axis_v * tv
    return light.position


def _emit_push_top2_hero_light(
    mut s: AaaSpirvModule,
    cand_lum: UInt32,
    cand_r: UInt32,
    cand_g: UInt32,
    cand_b: UInt32,
    cand_tx: UInt32,
    cand_ty: UInt32,
    cand_tz: UInt32,
    t0_lum: UInt32,
    t0_r: UInt32,
    t0_g: UInt32,
    t0_b: UInt32,
    t0_tx: UInt32,
    t0_ty: UInt32,
    t0_tz: UInt32,
    t1_lum: UInt32,
    t1_r: UInt32,
    t1_g: UInt32,
    t1_b: UInt32,
    t1_tx: UInt32,
    t1_ty: UInt32,
    t1_tz: UInt32,
):
    """Updates per-pixel Top-2 highest-luminance local/LTC light contribution registers."""
    s.begin_if(s.fgt(cand_lum, s.load_f(t0_lum)))
    s.store(t1_lum, s.load_f(t0_lum))
    s.store(t1_r, s.load_f(t0_r)); s.store(t1_g, s.load_f(t0_g)); s.store(t1_b, s.load_f(t0_b))
    s.store(t1_tx, s.load_f(t0_tx)); s.store(t1_ty, s.load_f(t0_ty)); s.store(t1_tz, s.load_f(t0_tz))
    s.store(t0_lum, cand_lum)
    s.store(t0_r, cand_r); s.store(t0_g, cand_g); s.store(t0_b, cand_b)
    s.store(t0_tx, cand_tx); s.store(t0_ty, cand_ty); s.store(t0_tz, cand_tz)
    s.begin_else()
    s.begin_if(s.fgt(cand_lum, s.load_f(t1_lum)))
    s.store(t1_lum, cand_lum)
    s.store(t1_r, cand_r); s.store(t1_g, cand_g); s.store(t1_b, cand_b)
    s.store(t1_tx, cand_tx); s.store(t1_ty, cand_ty); s.store(t1_tz, cand_tz)
    s.end_if()
    s.end_if()


def select_topk_hero_light_indices(weights: List[Float32], budget: Int) -> List[Int]:
    """CPU reference matching the SPIR-V Top-K (`K <= 8`) hero-light pre-scan algorithm."""
    var k = max(0, min(AAA_MAX_LOCAL_RT_SHADOW_LIGHTS, budget))
    var tk_idx = List[Int](length=AAA_MAX_LOCAL_RT_SHADOW_LIGHTS, fill=-1)
    var tk_w = List[Float32](length=AAA_MAX_LOCAL_RT_SHADOW_LIGHTS, fill=Float32(0.0))
    if k == 0:
        return List[Int]()
    for i in range(len(weights)):
        var w = weights[i]
        var min_w = tk_w[0]
        var min_j = 0
        for j in range(1, AAA_MAX_LOCAL_RT_SHADOW_LIGHTS):
            if j < k and tk_w[j] < min_w:
                min_w = tk_w[j]
                min_j = j
        if w > min_w and w > Float32(1e-4):
            tk_w[min_j] = w
            tk_idx[min_j] = i
    var out = List[Int]()
    for j in range(k):
        if tk_idx[j] >= 0:
            out.append(tk_idx[j])
    return out^


def _emit_topk_hero_prescan(
    mut s: AaaSpirvModule,
    b_clusters: UInt32,
    list_base: UInt32,
    c_cnt: UInt32,
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
    rt_budget_eff: UInt32,
    tk_idx: List[UInt32],
    tk_w: List[UInt32],
):
    """Pre-scans cluster lights and populates `tk_idx[0..rt_budget_eff-1]` with the exact
    Top-K (`K <= 8`) highest luminance*attenuation hero light indices."""
    var pk_iter = s.uvar(s.uint(0))
    s.begin_loop()
    var pki = s.load_u(pk_iter)
    s.break_if(s.uge(pki, c_cnt))

    var pli = s.load_word(b_clusters, s.iadd(list_base, pki))
    var pl_off = s.iadd(
        s.uint(UInt32(AAA_CLUSTER_LIGHTS_BASE)),
        s.imul(pli, s.uint(UInt32(AAA_CLUSTER_LIGHT_WORDS))),
    )
    var plpx = s.load_float(b_clusters, pl_off)
    var plpy = s.load_float(b_clusters, s.iadd(pl_off, s.uint(1)))
    var plpz = s.load_float(b_clusters, s.iadd(pl_off, s.uint(2)))
    var plrad = s.load_float(b_clusters, s.iadd(pl_off, s.uint(3)))
    var plrr = s.load_float(b_clusters, s.iadd(pl_off, s.uint(4)))
    var plrg = s.load_float(b_clusters, s.iadd(pl_off, s.uint(5)))
    var plrb = s.load_float(b_clusters, s.iadd(pl_off, s.uint(6)))
    var pkind = s.bit_and(s.load_word(b_clusters, s.iadd(pl_off, s.uint(7))), s.uint(0xFF))
    var paux_x = s.load_float(b_clusters, s.iadd(pl_off, s.uint(8)))
    var paux_y = s.load_float(b_clusters, s.iadd(pl_off, s.uint(9)))
    var paux_z = s.load_float(b_clusters, s.iadd(pl_off, s.uint(10)))
    var pp0_f = s.load_float(b_clusters, s.iadd(pl_off, s.uint(11)))
    var pavx_x = s.load_float(b_clusters, s.iadd(pl_off, s.uint(12)))
    var pavx_y = s.load_float(b_clusters, s.iadd(pl_off, s.uint(13)))
    var pavx_z = s.load_float(b_clusters, s.iadd(pl_off, s.uint(14)))
    var pp1_f = s.load_float(b_clusters, s.iadd(pl_off, s.uint(15)))

    var prx = s.fsub(plpx, wx)
    var pry = s.fsub(plpy, wy)
    var prz = s.fsub(plpz, wz)
    var p_d2 = s.nmax(s.float(0.01), s.fma(prx, prx, s.fma(pry, pry, s.fmul(prz, prz))))
    var p_r2 = s.nmax(s.float(0.01), s.fmul(plrad, plrad))
    var p_q = s.fdiv(p_d2, p_r2)
    var p_q2 = s.nclamp(s.fsub(s.float(1.0), s.fmul(p_q, p_q)), s.float(0.0), s.float(1.0))
    var p_win = s.fmul(p_q2, p_q2)
    var p_base_lum = s.fma(plrr, s.float(0.2126), s.fma(plrg, s.float(0.7152), s.fmul(plrb, s.float(0.0722))))
    var p_atten = s.fdiv(p_win, s.fadd(p_d2, s.float(0.25)))

    # LTC area light weight (facing-checked for one-sided rect emitters)
    var plnx = s.fsub(s.fmul(paux_y, pavx_z), s.fmul(paux_z, pavx_y))
    var plny = s.fsub(s.fmul(paux_z, pavx_x), s.fmul(paux_x, pavx_z))
    var plnz = s.fsub(s.fmul(paux_x, pavx_y), s.fmul(paux_y, pavx_x))
    var p_fdot = s.fneg(s.fma(prx, plnx, s.fma(pry, plny, s.fmul(prz, plnz))))
    var p_ltc_ok = s.logical_or(
        s.ieq(pkind, s.uint(AAA_LIGHT_LTC_TUBE)),
        s.logical_or(s.fgt(pp0_f, s.float(0.5)), s.fgt(p_fdot, s.float(0.0))),
    )
    var p_ltc_w = s.select_f(p_ltc_ok, s.fmul(p_base_lum, p_atten), s.float(0.0))

    # Punctual Point/Spot light weight (lum * atten * ndotl * spot_cone)
    var p_inv_d = s.inverse_sqrt(p_d2)
    var p_lx = s.fmul(prx, p_inv_d)
    var p_ly = s.fmul(pry, p_inv_d)
    var p_lz = s.fmul(prz, p_inv_d)
    var p_ndotl = s.nmax(s.float(0.0), s.fma(nx, p_lx, s.fma(ny, p_ly, s.fmul(nz, p_lz))))
    var p_cos = s.fneg(s.fma(p_lx, paux_x, s.fma(p_ly, paux_y, s.fmul(p_lz, paux_z))))
    var p_sw = s.nclamp(s.fmul(s.fsub(p_cos, pp0_f), pp1_f), s.float(0.0), s.float(1.0))
    var p_cone = s.select_f(s.ieq(pkind, s.uint(AAA_LIGHT_SPOT)), s.fmul(p_sw, p_sw), s.float(1.0))
    var p_pt_w = s.fmul(s.fmul(p_base_lum, p_atten), s.fmul(p_ndotl, p_cone))

    var cand_w = s.select_f(s.uge(pkind, s.uint(AAA_LIGHT_LTC_RECT)), p_ltc_w, p_pt_w)

    # Branchless min-slot lookup over active `0 .. rt_budget_eff - 1` slots
    var min_w = s.load_f(tk_w[0])
    var min_j = s.uint(0)
    for j in range(1, AAA_MAX_LOCAL_RT_SHADOW_LIGHTS):
        var wj = s.load_f(tk_w[j])
        var take_j = s.logical_and(s.ult(s.uint(UInt32(j)), rt_budget_eff), s.flt(wj, min_w))
        min_w = s.select_f(take_j, wj, min_w)
        min_j = s.select_u(take_j, s.uint(UInt32(j)), min_j)

    s.begin_if(s.logical_and(s.fgt(cand_w, min_w), s.fgt(cand_w, s.float(1e-4))))
    for j in range(AAA_MAX_LOCAL_RT_SHADOW_LIGHTS):
        var eq_j = s.ieq(min_j, s.uint(UInt32(j)))
        s.store(tk_w[j], s.select_f(eq_j, cand_w, s.load_f(tk_w[j])))
        s.store(tk_idx[j], s.select_u(eq_j, pli, s.load_u(tk_idx[j])))
    s.end_if()

    s.store(pk_iter, s.iadd(pki, s.uint(1)))
    s.end_loop()


@always_inline
def _emit_is_in_topk(mut s: AaaSpirvModule, li: UInt32, tk_idx: List[UInt32]) -> UInt32:
    """Returns SPIR-V Bool indicating whether light index `li` was selected in `tk_idx[0..7]`."""
    var hit = s.ieq(li, s.load_u(tk_idx[0]))
    for j in range(1, AAA_MAX_LOCAL_RT_SHADOW_LIGHTS):
        hit = s.logical_or(hit, s.ieq(li, s.load_u(tk_idx[j])))
    return hit


def emit_eval_clustered_and_ltc_lights(
    mut s: AaaSpirvModule,
    b_clusters: UInt32,
    ltc_lut: Tuple[UInt32, UInt32],
    px: UInt32,
    py: UInt32,
    w_u: UInt32,
    h_u: UInt32,
    z_lin: UInt32,
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
    vx: UInt32,
    vy: UInt32,
    vz: UInt32,
    ndotv: UInt32,
    alb_r: UInt32,
    alb_g: UInt32,
    alb_b: UInt32,
    spec_f0_r: UInt32,
    spec_f0_g: UInt32,
    spec_f0_b: UInt32,
    f90: UInt32,
    lut_a: UInt32,
    lut_b: UInt32,
    rough: UInt32,
    metal: UInt32,
    enable_top2_rt_shadows: Bool = False,
    tlas_var: UInt32 = 0,
    do_rt_shadows_cond: UInt32 = 0,
    b_verts: UInt32 = 0,
    b_indices: UInt32 = 0,
    b_instances: UInt32 = 0,
    b_materials: UInt32 = 0,
    bindless_arr: Tuple[UInt32, UInt32] = (0, 0),
) -> Tuple[UInt32, UInt32, UInt32]:
    """Accumulates shading from all culled Point, Spot, Rectangular `LTC`, and Tube `LTC` lights
    in the pixel's `16 x 9 x 24` logarithmic-Z cluster, optionally tracing `<= 2` deterministic
    `RAY_FLAG_SHADOW_OCCLUSION` inline shadow rays to the Top-2 highest-luminance hero emitters!"""
    var out_r = s.fvar(s.float(0.0))
    var out_g = s.fvar(s.float(0.0))
    var out_b = s.fvar(s.float(0.0))

    var t0_lum: UInt32 = 0; var t0_r: UInt32 = 0; var t0_g: UInt32 = 0; var t0_b: UInt32 = 0
    var t0_tx: UInt32 = 0; var t0_ty: UInt32 = 0; var t0_tz: UInt32 = 0
    var t1_lum: UInt32 = 0; var t1_r: UInt32 = 0; var t1_g: UInt32 = 0; var t1_b: UInt32 = 0
    var t1_tx: UInt32 = 0; var t1_ty: UInt32 = 0; var t1_tz: UInt32 = 0
    var rt_budget_eff: UInt32 = 0
    var use_multi_rt: UInt32 = 0
    var rt_traced_cnt: UInt32 = 0
    var tk_idx = List[UInt32]()
    var tk_w = List[UInt32]()
    if enable_top2_rt_shadows:
        t0_lum = s.fvar(s.float(0.0)); t0_r = s.fvar(s.float(0.0)); t0_g = s.fvar(s.float(0.0)); t0_b = s.fvar(s.float(0.0))
        t0_tx = s.fvar(wx); t0_ty = s.fvar(wy); t0_tz = s.fvar(wz)
        t1_lum = s.fvar(s.float(0.0)); t1_r = s.fvar(s.float(0.0)); t1_g = s.fvar(s.float(0.0)); t1_b = s.fvar(s.float(0.0))
        t1_tx = s.fvar(wx); t1_ty = s.fvar(wy); t1_tz = s.fvar(wz)
        var raw_rt_b = s.load_word(b_clusters, s.uint(UInt32(AAA_CLUSTER_HDR_RT_SHADOW_BUDGET_WORD)))
        var dec_rt_b = s.select_u(s.ieq(raw_rt_b, s.uint(0)), s.uint(2), s.isub(raw_rt_b, s.uint(1)))
        rt_budget_eff = s.umin(s.uint(UInt32(AAA_MAX_LOCAL_RT_SHADOW_LIGHTS)), dec_rt_b)
        use_multi_rt = s.logical_and(do_rt_shadows_cond, s.uge(rt_budget_eff, s.uint(3)))
        rt_traced_cnt = s.uvar(s.uint(0))
        for _ in range(AAA_MAX_LOCAL_RT_SHADOW_LIGHTS):
            tk_idx.append(s.uvar(s.uint(0xFFFFFFFF)))
            tk_w.append(s.fvar(s.float(0.0)))

    var total_lights = s.load_word(b_clusters, s.uint(0))
    s.begin_if(s.ine(total_lights, s.uint(0)))

    var near_z = s.load_float(b_clusters, s.uint(1))
    var log_ratio = s.load_float(b_clusters, s.uint(3))
    var cx = s.umin(s.uint(UInt32(AAA_CLUSTER_X - 1)), s.udiv(s.imul(px, s.uint(UInt32(AAA_CLUSTER_X))), w_u))
    var cy = s.umin(s.uint(UInt32(AAA_CLUSTER_Y - 1)), s.udiv(s.imul(py, s.uint(UInt32(AAA_CLUSTER_Y))), h_u))
    var z_norm = s.nclamp(
        s.fdiv(s.log2(s.nmax(s.float(1.0), s.fdiv(z_lin, near_z))), s.nmax(s.float(1e-4), log_ratio)),
        s.float(0.0),
        s.float(0.9999),
    )
    var cz = s.umin(s.uint(UInt32(AAA_CLUSTER_Z - 1)), s.saturate_uint(s.fmul(z_norm, s.float(Float32(AAA_CLUSTER_Z)))))
    var cluster_id = s.iadd(s.imul(cz, s.uint(UInt32(AAA_CLUSTER_X * AAA_CLUSTER_Y))), s.iadd(s.imul(cy, s.uint(UInt32(AAA_CLUSTER_X))), cx))

    var c_cnt = s.load_word(b_clusters, s.iadd(s.uint(UInt32(AAA_CLUSTER_COUNTS_BASE)), cluster_id))
    var list_base = s.iadd(s.uint(UInt32(AAA_CLUSTER_INDICES_BASE)), s.imul(cluster_id, s.uint(UInt32(AAA_MAX_LIGHTS_PER_CLUSTER))))

    # Build LTC shading tangent frame (T1, T2, N) + fetch 64x64 RG16F LTC parameters once per pixel!
    var t1_rx = s.fsub(vx, s.fmul(nx, ndotv))
    var t1_ry = s.fsub(vy, s.fmul(ny, ndotv))
    var t1_rz = s.fsub(vz, s.fmul(nz, ndotv))
    var t1_l2 = s.fma(t1_rx, t1_rx, s.fma(t1_ry, t1_ry, s.fmul(t1_rz, t1_rz)))
    var up_is_y = s.flt(s.fabs(ny), s.float(0.90))
    var fb_x = s.select_f(up_is_y, nz, s.float(0.0))
    var fb_y = s.select_f(up_is_y, s.float(0.0), s.fneg(nz))
    var fb_z = s.select_f(up_is_y, s.fneg(nx), ny)
    var use_t1 = s.fgt(t1_l2, s.float(1e-8))
    var ux_t = s.select_f(use_t1, t1_rx, fb_x)
    var uy_t = s.select_f(use_t1, t1_ry, fb_y)
    var uz_t = s.select_f(use_t1, t1_rz, fb_z)
    var inv_t1 = s.inverse_sqrt(s.nmax(s.float(1e-12), s.fma(ux_t, ux_t, s.fma(uy_t, uy_t, s.fmul(uz_t, uz_t)))))
    var t1 = (s.fmul(ux_t, inv_t1), s.fmul(uy_t, inv_t1), s.fmul(uz_t, inv_t1))
    var t2 = (
        s.fsub(s.fmul(ny, t1[2]), s.fmul(nz, t1[1])),
        s.fsub(s.fmul(nz, t1[0]), s.fmul(nx, t1[2])),
        s.fsub(s.fmul(nx, t1[1]), s.fmul(ny, t1[0])),
    )

    var ltc_uv = s.vec2(s.nclamp(ndotv, s.float(0.01), s.float(0.99)), s.nclamp(rough, s.float(0.02), s.float(0.99)))
    var ltc_s = s.sample_2d_lod(ltc_lut, ltc_uv, s.float(0.0))
    var ltc_inv_scale = s.extract_f(ltc_s, 0)
    var ltc_tilt_01 = s.extract_f(ltc_s, 1)

    var spec_w_r = s.fma(spec_f0_r, lut_a, s.fmul(f90, lut_b))
    var spec_w_g = s.fma(spec_f0_g, lut_a, s.fmul(f90, lut_b))
    var spec_w_b = s.fma(spec_f0_b, lut_a, s.fmul(f90, lut_b))
    var one_m_met = s.fsub(s.float(1.0), metal)
    var kd_r = s.fmul(alb_r, s.fmul(one_m_met, s.nmax(s.float(0.0), s.fsub(s.float(1.0), spec_w_r))))
    var kd_g = s.fmul(alb_g, s.fmul(one_m_met, s.nmax(s.float(0.0), s.fsub(s.float(1.0), spec_w_g))))
    var kd_b = s.fmul(alb_b, s.fmul(one_m_met, s.nmax(s.float(0.0), s.fsub(s.float(1.0), spec_w_b))))

    var alpha = s.nmax(s.float(0.002), s.fmul(rough, rough))
    var a2 = s.fmul(alpha, alpha)
    var inv_pi = s.float(0.318309886)

    # Top-K (`K = rt_budget_eff in 3..8`) luminance*attenuation hero-light pre-scan so RT rays
    # always trace the K brightest emitters in the cluster rather than arbitrary cluster order!
    if enable_top2_rt_shadows:
        s.begin_if(use_multi_rt)
        _emit_topk_hero_prescan(
            s, b_clusters, list_base, c_cnt, wx, wy, wz, nx, ny, nz, rt_budget_eff, tk_idx, tk_w
        )
        s.end_if()

    var k_iter = s.uvar(s.uint(0))
    s.begin_loop()
    var ki = s.load_u(k_iter)
    s.break_if(s.uge(ki, c_cnt))

    var li = s.load_word(b_clusters, s.iadd(list_base, ki))
    var l_off = s.iadd(s.uint(UInt32(AAA_CLUSTER_LIGHTS_BASE)), s.imul(li, s.uint(UInt32(AAA_CLUSTER_LIGHT_WORDS))))
    var lpx = s.load_float(b_clusters, l_off)
    var lpy = s.load_float(b_clusters, s.iadd(l_off, s.uint(1)))
    var lpz = s.load_float(b_clusters, s.iadd(l_off, s.uint(2)))
    var lrad = s.load_float(b_clusters, s.iadd(l_off, s.uint(3)))
    var lrr = s.load_float(b_clusters, s.iadd(l_off, s.uint(4)))
    var lrg = s.load_float(b_clusters, s.iadd(l_off, s.uint(5)))
    var lrb = s.load_float(b_clusters, s.iadd(l_off, s.uint(6)))
    var kind = s.bit_and(s.load_word(b_clusters, s.iadd(l_off, s.uint(7))), s.uint(0xFF))
    var aux_x = s.load_float(b_clusters, s.iadd(l_off, s.uint(8)))
    var aux_y = s.load_float(b_clusters, s.iadd(l_off, s.uint(9)))
    var aux_z = s.load_float(b_clusters, s.iadd(l_off, s.uint(10)))
    var p0_f = s.load_float(b_clusters, s.iadd(l_off, s.uint(11)))
    var avx_x = s.load_float(b_clusters, s.iadd(l_off, s.uint(12)))
    var avx_y = s.load_float(b_clusters, s.iadd(l_off, s.uint(13)))
    var avx_z = s.load_float(b_clusters, s.iadd(l_off, s.uint(14)))
    var p1_f = s.load_float(b_clusters, s.iadd(l_off, s.uint(15)))

    var rel_x = s.fsub(lpx, wx)
    var rel_y = s.fsub(lpy, wy)
    var rel_z = s.fsub(lpz, wz)

    s.begin_if(s.uge(kind, s.uint(AAA_LIGHT_LTC_RECT)))
    # Rectangular or Tube Area Light shaded via exact Heitz `LTC`!
    var use_vx = s.fvar(avx_x)
    var use_vy = s.fvar(avx_y)
    var use_vz = s.fvar(avx_z)
    var two_s = s.fvar(p0_f)

    s.begin_if(s.ieq(kind, s.uint(AAA_LIGHT_LTC_TUBE)))
    # Orient ribbon minor axis perpendicular to `(tube_axis x to_light)` with half-width = `tube_radius` (`p1_f`)!
    var crx = s.fsub(s.fmul(aux_y, rel_z), s.fmul(aux_z, rel_y))
    var cry = s.fsub(s.fmul(aux_z, rel_x), s.fmul(aux_x, rel_z))
    var crz = s.fsub(s.fmul(aux_x, rel_y), s.fmul(aux_y, rel_x))
    var inv_cr = s.fmul(p1_f, s.inverse_sqrt(s.nmax(s.float(1e-8), s.fma(crx, crx, s.fma(cry, cry, s.fmul(crz, crz))))))
    s.store(use_vx, s.fmul(crx, inv_cr))
    s.store(use_vy, s.fmul(cry, inv_cr))
    s.store(use_vz, s.fmul(crz, inv_cr))
    s.store(two_s, s.float(1.0))
    s.end_if()

    # Check one-sided emitter facing before integrating
    var f_vx = s.load_f(use_vx); var f_vy = s.load_f(use_vy); var f_vz = s.load_f(use_vz)
    var lnx = s.fsub(s.fmul(aux_y, f_vz), s.fmul(aux_z, f_vy))
    var lny = s.fsub(s.fmul(aux_z, f_vx), s.fmul(aux_x, f_vz))
    var lnz = s.fsub(s.fmul(aux_x, f_vy), s.fmul(aux_y, f_vx))
    var front_dot = s.fneg(s.fma(rel_x, lnx, s.fma(rel_y, lny, s.fmul(rel_z, lnz))))
    var emit_ok = s.logical_or(s.fgt(s.load_f(two_s), s.float(0.5)), s.fgt(front_dot, s.float(0.0)))

    s.begin_if(emit_ok)
    # Smooth windowing at outer cull `lrad` so cluster boundaries have zero hard cutoff
    var d2_c = s.fma(rel_x, rel_x, s.fma(rel_y, rel_y, s.fmul(rel_z, rel_z)))
    var r2_c = s.nmax(s.float(0.01), s.fmul(lrad, lrad))
    var win_t = s.nclamp(s.fsub(s.float(1.0), s.fmul(s.fdiv(d2_c, r2_c), s.fdiv(d2_c, r2_c))), s.float(0.0), s.float(1.0))
    var win = s.fmul(win_t, win_t)

    # 1. Exact Lambertian Diffuse `LTC` (`M^-1 = I` -> `inv_scale = 1.0, tilt_01 = 0.0`)
    var ff_diff = _emit_ltc_quad_form_factor_spv(
        s, t1, t2, (nx, ny, nz),
        rel_x, rel_y, rel_z,
        aux_x, aux_y, aux_z,
        f_vx, f_vy, f_vz,
        s.float(1.0), s.float(0.0), s.load_f(two_s),
    )
    # 2. Anisotropic GGX Specular `LTC` (`M^-1` from `64x64 RG16F` `ltc_lut`!)
    var ff_spec = _emit_ltc_quad_form_factor_spv(
        s, t1, t2, (nx, ny, nz),
        rel_x, rel_y, rel_z,
        aux_x, aux_y, aux_z,
        f_vx, f_vy, f_vz,
        ltc_inv_scale, ltc_tilt_01, s.load_f(two_s),
    )

    var lr_w = s.fmul(lrr, win)
    var lg_w = s.fmul(lrg, win)
    var lb_w = s.fmul(lrb, win)
    var c_ltc_r = s.fmul(lr_w, s.fma(kd_r, ff_diff, s.fmul(spec_w_r, ff_spec)))
    var c_ltc_g = s.fmul(lg_w, s.fma(kd_g, ff_diff, s.fmul(spec_w_g, ff_spec)))
    var c_ltc_b = s.fmul(lb_w, s.fma(kd_b, ff_diff, s.fmul(spec_w_b, ff_spec)))

    if enable_top2_rt_shadows:
        var ltc_lum = s.fma(c_ltc_r, s.float(0.2126), s.fma(c_ltc_g, s.float(0.7152), s.fmul(c_ltc_b, s.float(0.0722))))
        # Exact closest point on LTC_TUBE segment or LTC_RECT quad to shading point `W = (wx, wy, wz)`
        var cwx = s.fneg(rel_x)
        var cwy = s.fneg(rel_y)
        var cwz = s.fneg(rel_z)
        var u_l2 = s.nmax(s.float(1e-6), s.fma(aux_x, aux_x, s.fma(aux_y, aux_y, s.fmul(aux_z, aux_z))))
        var tu_c = s.nclamp(s.fdiv(s.fma(cwx, aux_x, s.fma(cwy, aux_y, s.fmul(cwz, aux_z))), u_l2), s.float(-1.0), s.float(1.0))
        var tv_c = s.fvar(s.float(0.0))
        s.begin_if(s.ieq(kind, s.uint(AAA_LIGHT_LTC_RECT)))
        var v_l2 = s.nmax(s.float(1e-6), s.fma(avx_x, avx_x, s.fma(avx_y, avx_y, s.fmul(avx_z, avx_z))))
        s.store(tv_c, s.nclamp(s.fdiv(s.fma(cwx, avx_x, s.fma(cwy, avx_y, s.fmul(cwz, avx_z))), v_l2), s.float(-1.0), s.float(1.0)))
        s.end_if()
        var f_tvc = s.load_f(tv_c)
        var sh_tx = s.fma(aux_x, tu_c, s.fma(avx_x, f_tvc, lpx))
        var sh_ty = s.fma(aux_y, tu_c, s.fma(avx_y, f_tvc, lpy))
        var sh_tz = s.fma(aux_z, tu_c, s.fma(avx_z, f_tvc, lpz))
        var ltc_vis = s.fvar(s.float(1.0))
        s.begin_if(use_multi_rt)
        var cur_rt_n = s.load_u(rt_traced_cnt)
        var is_topk_l = _emit_is_in_topk(s, li, tk_idx)
        s.begin_if(s.logical_and(is_topk_l, s.logical_and(s.ult(cur_rt_n, rt_budget_eff), s.fgt(ltc_lum, s.float(1e-4)))))
        var mdx = s.fsub(sh_tx, wx)
        var mdy = s.fsub(sh_ty, wy)
        var mdz = s.fsub(sh_tz, wz)
        var mdist = s.fsqrt(s.nmax(s.float(1e-6), s.fma(mdx, mdx, s.fma(mdy, mdy, s.fmul(mdz, mdz)))))
        s.begin_if(s.fgt(mdist, s.float(0.28)))
        var minv = s.fdiv(s.float(1.0), mdist)
        var mvis = emit_rt_shadow_query(
            s, tlas_var, wx, wy, wz, nx, ny, nz,
            s.fmul(mdx, minv), s.fmul(mdy, minv), s.fmul(mdz, minv),
            s.nmax(s.float(0.05), s.fsub(mdist, s.float(0.22))),
            b_verts=b_verts,
            b_indices=b_indices,
            b_instances=b_instances,
            b_materials=b_materials,
            bindless_arr=bindless_arr,
        )
        s.store(ltc_vis, mvis)
        s.store(rt_traced_cnt, s.iadd(cur_rt_n, s.uint(1)))
        s.end_if()
        s.end_if()
        s.begin_else()
        _emit_push_top2_hero_light(
            s, ltc_lum, c_ltc_r, c_ltc_g, c_ltc_b, sh_tx, sh_ty, sh_tz,
            t0_lum, t0_r, t0_g, t0_b, t0_tx, t0_ty, t0_tz,
            t1_lum, t1_r, t1_g, t1_b, t1_tx, t1_ty, t1_tz,
        )
        s.end_if()
        var lv_f = s.load_f(ltc_vis)
        s.store(out_r, s.fma(c_ltc_r, lv_f, s.load_f(out_r)))
        s.store(out_g, s.fma(c_ltc_g, lv_f, s.load_f(out_g)))
        s.store(out_b, s.fma(c_ltc_b, lv_f, s.load_f(out_b)))
    else:
        s.store(out_r, s.fadd(c_ltc_r, s.load_f(out_r)))
        s.store(out_g, s.fadd(c_ltc_g, s.load_f(out_g)))
        s.store(out_b, s.fadd(c_ltc_b, s.load_f(out_b)))
    s.end_if()

    s.begin_else()
    # Punctual Point (`0`) or Spot (`1`) Light with Karis smooth inverse-square window + GGX microfacet!
    var d2 = s.nmax(s.float(0.01), s.fma(rel_x, rel_x, s.fma(rel_y, rel_y, s.fmul(rel_z, rel_z))))
    var inv_d = s.inverse_sqrt(d2)
    var lx = s.fmul(rel_x, inv_d)
    var ly = s.fmul(rel_y, inv_d)
    var lz = s.fmul(rel_z, inv_d)
    var ndotl = s.nmax(s.float(0.0), s.fma(nx, lx, s.fma(ny, ly, s.fmul(nz, lz))))

    s.begin_if(s.fgt(ndotl, s.float(0.0001)))
    var r2 = s.nmax(s.float(0.01), s.fmul(lrad, lrad))
    var q = s.fdiv(d2, r2)
    var q2 = s.nclamp(s.fsub(s.float(1.0), s.fmul(q, q)), s.float(0.0), s.float(1.0))
    var atten = s.fvar(s.fdiv(s.fmul(q2, q2), s.fadd(d2, s.float(0.25))))

    s.begin_if(s.ieq(kind, s.uint(AAA_LIGHT_SPOT)))
    var cos_cone = s.fneg(s.fma(lx, aux_x, s.fma(ly, aux_y, s.fmul(lz, aux_z))))
    var spot_w = s.nclamp(s.fmul(s.fsub(cos_cone, p0_f), p1_f), s.float(0.0), s.float(1.0))
    s.store(atten, s.fmul(s.load_f(atten), s.fmul(spot_w, spot_w)))
    s.end_if()

    # Raster local-light shadow map (region in word 7 bits 16..31, `0xFFFF` = none)
    var sh_region = s.shr(s.load_word(b_clusters, s.iadd(l_off, s.uint(7))), s.uint(16))
    s.begin_if(s.logical_and(s.ult(sh_region, s.uint(UInt32(AAA_LOCAL_SHADOW_MAX_REGIONS))), s.fgt(s.load_f(atten), s.float(0.0))))
    var sh_vis = emit_local_shadow_visibility(s, b_clusters, sh_region, lpx, lpy, lpz, wx, wy, wz, nx, ny, nz)
    s.store(atten, s.fmul(s.load_f(atten), sh_vis))
    s.end_if()

    var hx = s.fadd(vx, lx); var hy = s.fadd(vy, ly); var hz = s.fadd(vz, lz)
    var inv_h = s.inverse_sqrt(s.nmax(s.float(1e-8), s.fma(hx, hx, s.fma(hy, hy, s.fmul(hz, hz)))))
    var ndoth = s.nmax(s.float(0.0), s.fmul(s.fma(nx, hx, s.fma(ny, hy, s.fmul(nz, hz))), inv_h))
    var vdoth = s.nmax(s.float(0.0), s.fmul(s.fma(vx, hx, s.fma(vy, hy, s.fmul(vz, hz))), inv_h))

    var d_den = s.fma(s.fmul(ndoth, ndoth), s.fsub(a2, s.float(1.0)), s.float(1.0))
    var d_ggx = s.fdiv(a2, s.nmax(s.float(1e-6), s.fmul(s.float(3.14159265), s.fmul(d_den, d_den))))
    var gv = s.fmul(ndotl, s.fsqrt(s.fma(s.fmul(ndotv, ndotv), s.fsub(s.float(1.0), a2), a2)))
    var gl = s.fmul(ndotv, s.fsqrt(s.fma(s.fmul(ndotl, ndotl), s.fsub(s.float(1.0), a2), a2)))
    var vis_g = s.fdiv(s.float(0.5), s.nmax(s.float(1e-5), s.fadd(gv, gl)))
    var om = s.fsub(s.float(1.0), vdoth)
    var om2 = s.fmul(om, om)
    var fc = s.fmul(s.fmul(om2, om2), om)
    var fr_r = s.fma(s.fsub(f90, spec_f0_r), fc, spec_f0_r)
    var fr_g = s.fma(s.fsub(f90, spec_f0_g), fc, spec_f0_g)
    var fr_b = s.fma(s.fsub(f90, spec_f0_b), fc, spec_f0_b)
    var dv_s = s.fmul(d_ggx, vis_g)

    var e_in = s.fmul(ndotl, s.load_f(atten))
    var c_pt_r = s.fmul(s.fmul(lrr, e_in), s.fma(kd_r, inv_pi, s.fmul(fr_r, dv_s)))
    var c_pt_g = s.fmul(s.fmul(lrg, e_in), s.fma(kd_g, inv_pi, s.fmul(fr_g, dv_s)))
    var c_pt_b = s.fmul(s.fmul(lrb, e_in), s.fma(kd_b, inv_pi, s.fmul(fr_b, dv_s)))

    if enable_top2_rt_shadows:
        var pt_lum = s.fma(c_pt_r, s.float(0.2126), s.fma(c_pt_g, s.float(0.7152), s.fmul(c_pt_b, s.float(0.0722))))
        var pt_vis = s.fvar(s.float(1.0))
        s.begin_if(use_multi_rt)
        var cur_rt_p = s.load_u(rt_traced_cnt)
        var is_topk_p = _emit_is_in_topk(s, li, tk_idx)
        s.begin_if(s.logical_and(is_topk_p, s.logical_and(s.ult(cur_rt_p, rt_budget_eff), s.fgt(pt_lum, s.float(1e-4)))))
        var pd_lin = s.fsqrt(d2)
        s.begin_if(s.fgt(pd_lin, s.float(0.28)))
        var pvis = emit_rt_shadow_query(
            s, tlas_var, wx, wy, wz, nx, ny, nz,
            lx, ly, lz,
            s.nmax(s.float(0.05), s.fsub(pd_lin, s.float(0.22))),
            b_verts=b_verts,
            b_indices=b_indices,
            b_instances=b_instances,
            b_materials=b_materials,
            bindless_arr=bindless_arr,
        )
        s.store(pt_vis, pvis)
        s.store(rt_traced_cnt, s.iadd(cur_rt_p, s.uint(1)))
        s.end_if()
        s.end_if()
        s.begin_else()
        _emit_push_top2_hero_light(
            s, pt_lum, c_pt_r, c_pt_g, c_pt_b, lpx, lpy, lpz,
            t0_lum, t0_r, t0_g, t0_b, t0_tx, t0_ty, t0_tz,
            t1_lum, t1_r, t1_g, t1_b, t1_tx, t1_ty, t1_tz,
        )
        s.end_if()
        var pv_f = s.load_f(pt_vis)
        s.store(out_r, s.fma(c_pt_r, pv_f, s.load_f(out_r)))
        s.store(out_g, s.fma(c_pt_g, pv_f, s.load_f(out_g)))
        s.store(out_b, s.fma(c_pt_b, pv_f, s.load_f(out_b)))
    else:
        s.store(out_r, s.fadd(c_pt_r, s.load_f(out_r)))
        s.store(out_g, s.fadd(c_pt_g, s.load_f(out_g)))
        s.store(out_b, s.fadd(c_pt_b, s.load_f(out_b)))
    s.end_if()
    s.end_if()

    s.store(k_iter, s.iadd(ki, s.uint(1)))
    s.end_loop()

    # Trace `<= 2` deterministic `RAY_FLAG_SHADOW_OCCLUSION` rays to Top-2 hero local/LTC emitters when budget <= 2!
    if enable_top2_rt_shadows:
        s.begin_if(s.logical_and(do_rt_shadows_cond, s.logical_not(use_multi_rt)))
        s.begin_if(s.logical_and(s.uge(rt_budget_eff, s.uint(1)), s.fgt(s.load_f(t0_lum), s.float(1e-4))))
        var dx0 = s.fsub(s.load_f(t0_tx), wx)
        var dy0 = s.fsub(s.load_f(t0_ty), wy)
        var dz0 = s.fsub(s.load_f(t0_tz), wz)
        var dist0 = s.fsqrt(s.nmax(s.float(1e-6), s.fma(dx0, dx0, s.fma(dy0, dy0, s.fmul(dz0, dz0)))))
        s.begin_if(s.fgt(dist0, s.float(0.28)))
        var inv_d0 = s.fdiv(s.float(1.0), dist0)
        var vis0 = emit_rt_shadow_query(
            s, tlas_var, wx, wy, wz, nx, ny, nz,
            s.fmul(dx0, inv_d0), s.fmul(dy0, inv_d0), s.fmul(dz0, inv_d0),
            s.nmax(s.float(0.05), s.fsub(dist0, s.float(0.22))),
            b_verts=b_verts,
            b_indices=b_indices,
            b_instances=b_instances,
            b_materials=b_materials,
            bindless_arr=bindless_arr,
        )
        var occ0 = s.fsub(s.float(1.0), vis0)
        s.store(out_r, s.nmax(s.float(0.0), s.fsub(s.load_f(out_r), s.fmul(occ0, s.load_f(t0_r)))))
        s.store(out_g, s.nmax(s.float(0.0), s.fsub(s.load_f(out_g), s.fmul(occ0, s.load_f(t0_g)))))
        s.store(out_b, s.nmax(s.float(0.0), s.fsub(s.load_f(out_b), s.fmul(occ0, s.load_f(t0_b)))))
        s.end_if()
        s.end_if()

        s.begin_if(s.logical_and(s.uge(rt_budget_eff, s.uint(2)), s.fgt(s.load_f(t1_lum), s.float(1e-4))))
        var dx1 = s.fsub(s.load_f(t1_tx), wx)
        var dy1 = s.fsub(s.load_f(t1_ty), wy)
        var dz1 = s.fsub(s.load_f(t1_tz), wz)
        var dist1 = s.fsqrt(s.nmax(s.float(1e-6), s.fma(dx1, dx1, s.fma(dy1, dy1, s.fmul(dz1, dz1)))))
        s.begin_if(s.fgt(dist1, s.float(0.28)))
        var inv_d1 = s.fdiv(s.float(1.0), dist1)
        var vis1 = emit_rt_shadow_query(
            s, tlas_var, wx, wy, wz, nx, ny, nz,
            s.fmul(dx1, inv_d1), s.fmul(dy1, inv_d1), s.fmul(dz1, inv_d1),
            s.nmax(s.float(0.05), s.fsub(dist1, s.float(0.22))),
            b_verts=b_verts,
            b_indices=b_indices,
            b_instances=b_instances,
            b_materials=b_materials,
            bindless_arr=bindless_arr,
        )
        var occ1 = s.fsub(s.float(1.0), vis1)
        s.store(out_r, s.nmax(s.float(0.0), s.fsub(s.load_f(out_r), s.fmul(occ1, s.load_f(t1_r)))))
        s.store(out_g, s.nmax(s.float(0.0), s.fsub(s.load_f(out_g), s.fmul(occ1, s.load_f(t1_g)))))
        s.store(out_b, s.nmax(s.float(0.0), s.fsub(s.load_f(out_b), s.fmul(occ1, s.load_f(t1_b)))))
        s.end_if()
        s.end_if()
        s.end_if()
    s.end_if()

    return (s.load_f(out_r), s.load_f(out_g), s.load_f(out_b))


@always_inline
def _emit_pcg_hash_f01(mut s: AaaSpirvModule, seed_in: UInt32) -> Tuple[UInt32, UInt32]:
    """Fast GPU PCG hash returning `(next_seed_u32, uniform_float_01)`."""
    var st = s.iadd(s.imul(seed_in, s.uint(747796405)), s.uint(2891336453))
    var wd = s.imul(s.bit_xor(s.shr(st, s.iadd(s.shr(st, s.uint(28)), s.uint(4))), st), s.uint(277803737))
    var res = s.bit_xor(s.shr(wd, s.uint(22)), wd)
    var f01 = s.fmul(s.float_from_uint(s.bit_and(res, s.uint(0x00FFFFFF))), s.float(1.0 / 16777216.0))
    return (res, f01)


def emit_restir_candidate_selection_spv(
    mut s: AaaSpirvModule,
    b_clusters: UInt32,
    px: UInt32,
    py: UInt32,
    scr_w: UInt32,
    scr_h: UInt32,
    z_lin: UInt32,
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
    frame_idx: UInt32,
    num_candidates: Int = 4,
) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    """Selects 1 initial candidate light from the pixel's froxel cluster using RIS."""
    var near_z = s.load_float(b_clusters, s.uint(1))
    var log_ratio = s.load_float(b_clusters, s.uint(3))
    var cx = s.umin(s.uint(UInt32(AAA_CLUSTER_X - 1)), s.udiv(s.imul(px, s.uint(UInt32(AAA_CLUSTER_X))), scr_w))
    var cy = s.umin(s.uint(UInt32(AAA_CLUSTER_Y - 1)), s.udiv(s.imul(py, s.uint(UInt32(AAA_CLUSTER_Y))), scr_h))
    var z_norm = s.nclamp(
        s.fdiv(s.log2(s.nmax(s.float(1.0), s.fdiv(z_lin, near_z))), s.nmax(s.float(1e-4), log_ratio)),
        s.float(0.0),
        s.float(0.9999),
    )
    var cz = s.umin(s.uint(UInt32(AAA_CLUSTER_Z - 1)), s.saturate_uint(s.fmul(z_norm, s.float(Float32(AAA_CLUSTER_Z)))))
    var cluster_id = s.iadd(s.imul(cz, s.uint(UInt32(AAA_CLUSTER_X * AAA_CLUSTER_Y))), s.iadd(s.imul(cy, s.uint(UInt32(AAA_CLUSTER_X))), cx))

    var c_cnt = s.load_word(b_clusters, s.iadd(s.uint(UInt32(AAA_CLUSTER_COUNTS_BASE)), cluster_id))
    var list_base = s.iadd(s.uint(UInt32(AAA_CLUSTER_INDICES_BASE)), s.imul(cluster_id, s.uint(UInt32(AAA_MAX_LIGHTS_PER_CLUSTER))))

    var out_light_id = s.uvar(s.uint(0xFFFFFFFF))
    var out_w_sum = s.fvar(s.float(0.0))
    var out_m = s.uvar(s.uint(0))
    var out_target_pdf = s.fvar(s.float(0.0))

    s.begin_if(s.ine(c_cnt, s.uint(0)))
    var seed = s.iadd(s.imul(s.iadd(s.imul(py, scr_w), px), s.uint(1973)), s.imul(frame_idx, s.uint(9277)))
    for cand in range(num_candidates):
        var h = _emit_pcg_hash_f01(s, s.iadd(seed, s.uint(UInt32(cand * 1337 + 17))))
        var rand_pick = s.umod(h[0], c_cnt)
        var cand_light_id = s.load_word(b_clusters, s.iadd(list_base, rand_pick))

        # Evaluate unshadowed target PDF: p_hat = luminance(radiance) * atten * max(0, N dot L)
        var l_off = s.iadd(s.uint(UInt32(AAA_CLUSTER_LIGHTS_BASE)), s.imul(cand_light_id, s.uint(UInt32(AAA_CLUSTER_LIGHT_WORDS))))
        var lx = s.load_float(b_clusters, l_off)
        var ly = s.load_float(b_clusters, s.iadd(l_off, s.uint(1)))
        var lz = s.load_float(b_clusters, s.iadd(l_off, s.uint(2)))
        var lrad = s.load_float(b_clusters, s.iadd(l_off, s.uint(3)))
        var lrr = s.load_float(b_clusters, s.iadd(l_off, s.uint(4)))
        var lrg = s.load_float(b_clusters, s.iadd(l_off, s.uint(5)))
        var lrb = s.load_float(b_clusters, s.iadd(l_off, s.uint(6)))

        var to_lx = s.fsub(lx, wx)
        var to_ly = s.fsub(ly, wy)
        var to_lz = s.fsub(lz, wz)
        var dist2 = s.fma(to_lx, to_lx, s.fma(to_ly, to_ly, s.fmul(to_lz, to_lz)))
        var inv_d = s.inverse_sqrt(s.nmax(s.float(1e-6), dist2))
        var ndotl = s.nmax(s.float(0.0), s.fmul(s.fma(nx, to_lx, s.fma(ny, to_ly, s.fmul(nz, to_lz))), inv_d))

        var rad2 = s.fmul(lrad, lrad)
        var att_win = s.nclamp(s.fsub(s.float(1.0), s.fdiv(dist2, rad2)), s.float(0.0), s.float(1.0))
        var atten = s.fdiv(s.fmul(att_win, att_win), s.fadd(dist2, s.float(0.25)))
        var luma = s.fma(lrr, s.float(0.2126), s.fma(lrg, s.float(0.7152), s.fmul(lrb, s.float(0.0722))))
        var p_hat = s.fmul(s.fmul(luma, atten), ndotl)

        # Uniform cluster sampling proposal q = 1.0 / c_cnt -> sample weight w = p_hat * c_cnt
        var sample_w = s.fmul(p_hat, s.float_from_uint(c_cnt))
        var new_w_sum = s.fadd(s.load_f(out_w_sum), sample_w)
        s.store(out_w_sum, new_w_sum)
        s.store(out_m, s.iadd(s.load_u(out_m), s.uint(1)))

        var h_rand = _emit_pcg_hash_f01(s, h[0])
        var rand_cond = s.flt(s.fmul(h_rand[1], new_w_sum), sample_w)
        s.begin_if(rand_cond)
        s.store(out_light_id, cand_light_id)
        s.store(out_target_pdf, p_hat)
        s.end_if()
    s.end_if()

    return (s.load_u(out_light_id), s.load_f(out_w_sum), s.load_u(out_m), s.load_f(out_target_pdf))


def emit_eval_single_cluster_light(
    mut s: AaaSpirvModule,
    b_clusters: UInt32,
    ltc_lut: Tuple[UInt32, UInt32],
    li: UInt32,
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
    vx: UInt32,
    vy: UInt32,
    vz: UInt32,
    ndotv: UInt32,
    alb_r: UInt32,
    alb_g: UInt32,
    alb_b: UInt32,
    spec_f0_r: UInt32,
    spec_f0_g: UInt32,
    spec_f0_b: UInt32,
    f90: UInt32,
    lut_a: UInt32,
    lut_b: UInt32,
    rough: UInt32,
    metal: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Evaluates unshadowed multi-lobe BSDF contribution from a single clustered light index `li`."""
    var out_r = s.fvar(s.float(0.0))
    var out_g = s.fvar(s.float(0.0))
    var out_b = s.fvar(s.float(0.0))

    # Build LTC shading tangent frame (T1, T2, N) + fetch 64x64 RG16F LTC parameters once
    var t1_rx = s.fsub(vx, s.fmul(nx, ndotv))
    var t1_ry = s.fsub(vy, s.fmul(ny, ndotv))
    var t1_rz = s.fsub(vz, s.fmul(nz, ndotv))
    var t1_l2 = s.fma(t1_rx, t1_rx, s.fma(t1_ry, t1_ry, s.fmul(t1_rz, t1_rz)))
    var up_is_y = s.flt(s.fabs(ny), s.float(0.99))
    var fb_x = s.select_f(up_is_y, s.float(0.0), s.fneg(nz))
    var fb_y = s.select_f(up_is_y, s.fneg(nz), s.float(0.0))
    var fb_z = s.select_f(up_is_y, s.fneg(nx), ny)
    var use_t1 = s.fgt(t1_l2, s.float(1e-8))
    var ux_t = s.select_f(use_t1, t1_rx, fb_x)
    var uy_t = s.select_f(use_t1, t1_ry, fb_y)
    var uz_t = s.select_f(use_t1, t1_rz, fb_z)
    var inv_t1 = s.inverse_sqrt(s.nmax(s.float(1e-12), s.fma(ux_t, ux_t, s.fma(uy_t, uy_t, s.fmul(uz_t, uz_t)))))
    var t1 = (s.fmul(ux_t, inv_t1), s.fmul(uy_t, inv_t1), s.fmul(uz_t, inv_t1))
    var t2 = (
        s.fsub(s.fmul(ny, t1[2]), s.fmul(nz, t1[1])),
        s.fsub(s.fmul(nz, t1[0]), s.fmul(nx, t1[2])),
        s.fsub(s.fmul(nx, t1[1]), s.fmul(ny, t1[0])),
    )

    var ltc_uv = s.vec2(s.nclamp(ndotv, s.float(0.01), s.float(0.99)), s.nclamp(rough, s.float(0.02), s.float(0.99)))
    var ltc_s = s.sample_2d_lod(ltc_lut, ltc_uv, s.float(0.0))
    var ltc_inv_scale = s.extract_f(ltc_s, 0)
    var ltc_tilt_01 = s.extract_f(ltc_s, 1)

    var spec_w_r = s.fma(spec_f0_r, lut_a, s.fmul(f90, lut_b))
    var spec_w_g = s.fma(spec_f0_g, lut_a, s.fmul(f90, lut_b))
    var spec_w_b = s.fma(spec_f0_b, lut_a, s.fmul(f90, lut_b))
    var one_m_met = s.fsub(s.float(1.0), metal)
    var kd_r = s.fmul(alb_r, s.fmul(one_m_met, s.nmax(s.float(0.0), s.fsub(s.float(1.0), spec_w_r))))
    var kd_g = s.fmul(alb_g, s.fmul(one_m_met, s.nmax(s.float(0.0), s.fsub(s.float(1.0), spec_w_g))))
    var kd_b = s.fmul(alb_b, s.fmul(one_m_met, s.nmax(s.float(0.0), s.fsub(s.float(1.0), spec_w_b))))

    var alpha = s.nmax(s.float(0.002), s.fmul(rough, rough))
    var a2 = s.fmul(alpha, alpha)
    var inv_pi = s.float(0.318309886)

    var l_off = s.iadd(s.uint(UInt32(AAA_CLUSTER_LIGHTS_BASE)), s.imul(li, s.uint(UInt32(AAA_CLUSTER_LIGHT_WORDS))))
    var lpx = s.load_float(b_clusters, l_off)
    var lpy = s.load_float(b_clusters, s.iadd(l_off, s.uint(1)))
    var lpz = s.load_float(b_clusters, s.iadd(l_off, s.uint(2)))
    var lrad = s.load_float(b_clusters, s.iadd(l_off, s.uint(3)))
    var lrr = s.load_float(b_clusters, s.iadd(l_off, s.uint(4)))
    var lrg = s.load_float(b_clusters, s.iadd(l_off, s.uint(5)))
    var lrb = s.load_float(b_clusters, s.iadd(l_off, s.uint(6)))
    var kind = s.bit_and(s.load_word(b_clusters, s.iadd(l_off, s.uint(7))), s.uint(0xFF))
    var aux_x = s.load_float(b_clusters, s.iadd(l_off, s.uint(8)))
    var aux_y = s.load_float(b_clusters, s.iadd(l_off, s.uint(9)))
    var aux_z = s.load_float(b_clusters, s.iadd(l_off, s.uint(10)))
    var p0_f = s.load_float(b_clusters, s.iadd(l_off, s.uint(11)))
    var avx_x = s.load_float(b_clusters, s.iadd(l_off, s.uint(12)))
    var avx_y = s.load_float(b_clusters, s.iadd(l_off, s.uint(13)))
    var avx_z = s.load_float(b_clusters, s.iadd(l_off, s.uint(14)))
    var p1_f = s.load_float(b_clusters, s.iadd(l_off, s.uint(15)))

    var rel_x = s.fsub(lpx, wx)
    var rel_y = s.fsub(lpy, wy)
    var rel_z = s.fsub(lpz, wz)

    s.begin_if(s.uge(kind, s.uint(AAA_LIGHT_LTC_RECT)))
    var use_vx = s.fvar(avx_x)
    var use_vy = s.fvar(avx_y)
    var use_vz = s.fvar(avx_z)
    var two_s = s.fvar(p0_f)

    s.begin_if(s.ieq(kind, s.uint(AAA_LIGHT_LTC_TUBE)))
    var crx = s.fsub(s.fmul(aux_y, rel_z), s.fmul(aux_z, rel_y))
    var cry = s.fsub(s.fmul(aux_z, rel_x), s.fmul(aux_x, rel_z))
    var crz = s.fsub(s.fmul(aux_x, rel_y), s.fmul(aux_y, rel_x))
    var inv_cr = s.fmul(p1_f, s.inverse_sqrt(s.nmax(s.float(1e-8), s.fma(crx, crx, s.fma(cry, cry, s.fmul(crz, crz))))))
    s.store(use_vx, s.fmul(crx, inv_cr))
    s.store(use_vy, s.fmul(cry, inv_cr))
    s.store(use_vz, s.fmul(crz, inv_cr))
    s.store(two_s, s.float(1.0))
    s.end_if()

    var f_vx = s.load_f(use_vx); var f_vy = s.load_f(use_vy); var f_vz = s.load_f(use_vz)
    var lnx = s.fsub(s.fmul(aux_y, f_vz), s.fmul(aux_z, f_vy))
    var lny = s.fsub(s.fmul(aux_z, f_vx), s.fmul(aux_x, f_vz))
    var lnz = s.fsub(s.fmul(aux_x, f_vy), s.fmul(aux_y, f_vx))
    var front_dot = s.fneg(s.fma(rel_x, lnx, s.fma(rel_y, lny, s.fmul(rel_z, lnz))))
    var emit_ok = s.logical_or(s.fgt(s.load_f(two_s), s.float(0.5)), s.fgt(front_dot, s.float(0.0)))

    s.begin_if(emit_ok)
    var d2_c = s.fma(rel_x, rel_x, s.fma(rel_y, rel_y, s.fmul(rel_z, rel_z)))
    var r2_c = s.nmax(s.float(0.01), s.fmul(lrad, lrad))
    var win_t = s.nclamp(s.fsub(s.float(1.0), s.fmul(s.fdiv(d2_c, r2_c), s.fdiv(d2_c, r2_c))), s.float(0.0), s.float(1.0))
    var win = s.fmul(win_t, win_t)

    var ff_diff = _emit_ltc_quad_form_factor_spv(
        s, t1, t2, (nx, ny, nz),
        rel_x, rel_y, rel_z,
        aux_x, aux_y, aux_z,
        f_vx, f_vy, f_vz,
        s.float(1.0), s.float(0.0), s.load_f(two_s),
    )
    var ff_spec = _emit_ltc_quad_form_factor_spv(
        s, t1, t2, (nx, ny, nz),
        rel_x, rel_y, rel_z,
        aux_x, aux_y, aux_z,
        f_vx, f_vy, f_vz,
        ltc_inv_scale, ltc_tilt_01, s.load_f(two_s),
    )
    var lr_w = s.fmul(lrr, win)
    var lg_w = s.fmul(lrg, win)
    var lb_w = s.fmul(lrb, win)
    s.store(out_r, s.fma(lr_w, s.fma(kd_r, ff_diff, s.fmul(spec_w_r, ff_spec)), s.load_f(out_r)))
    s.store(out_g, s.fma(lg_w, s.fma(kd_g, ff_diff, s.fmul(spec_w_g, ff_spec)), s.load_f(out_g)))
    s.store(out_b, s.fma(lb_w, s.fma(kd_b, ff_diff, s.fmul(spec_w_b, ff_spec)), s.load_f(out_b)))
    s.end_if()

    s.begin_else()
    var d2 = s.nmax(s.float(0.01), s.fma(rel_x, rel_x, s.fma(rel_y, rel_y, s.fmul(rel_z, rel_z))))
    var inv_d = s.inverse_sqrt(d2)
    var lx = s.fmul(rel_x, inv_d)
    var ly = s.fmul(rel_y, inv_d)
    var lz = s.fmul(rel_z, inv_d)
    var ndotl = s.nmax(s.float(0.0), s.fma(nx, lx, s.fma(ny, ly, s.fmul(nz, lz))))

    s.begin_if(s.fgt(ndotl, s.float(0.0001)))
    var r2 = s.nmax(s.float(0.01), s.fmul(lrad, lrad))
    var q = s.fdiv(d2, r2)
    var q2 = s.nclamp(s.fsub(s.float(1.0), s.fmul(q, q)), s.float(0.0), s.float(1.0))
    var atten = s.fvar(s.fdiv(s.fmul(q2, q2), s.fadd(d2, s.float(0.25))))

    s.begin_if(s.ieq(kind, s.uint(AAA_LIGHT_SPOT)))
    var cos_cone = s.fneg(s.fma(lx, aux_x, s.fma(ly, aux_y, s.fmul(lz, aux_z))))
    var spot_w = s.nclamp(s.fmul(s.fsub(cos_cone, p0_f), p1_f), s.float(0.0), s.float(1.0))
    s.store(atten, s.fmul(s.load_f(atten), s.fmul(spot_w, spot_w)))
    s.end_if()

    var hx = s.fadd(vx, lx); var hy = s.fadd(vy, ly); var hz = s.fadd(vz, lz)
    var inv_h = s.inverse_sqrt(s.nmax(s.float(1e-8), s.fma(hx, hx, s.fma(hy, hy, s.fmul(hz, hz)))))
    var ndoth = s.nmax(s.float(0.0), s.fmul(s.fma(nx, hx, s.fma(ny, hy, s.fmul(nz, hz))), inv_h))
    var vdoth = s.nmax(s.float(0.0), s.fmul(s.fma(vx, hx, s.fma(vy, hy, s.fmul(vz, hz))), inv_h))

    var d_den = s.fma(s.fmul(ndoth, ndoth), s.fsub(a2, s.float(1.0)), s.float(1.0))
    var d_ggx = s.fdiv(a2, s.nmax(s.float(1e-6), s.fmul(s.float(3.14159265), s.fmul(d_den, d_den))))
    var gv = s.fmul(ndotl, s.fsqrt(s.fma(s.fmul(ndotv, ndotv), s.fsub(s.float(1.0), a2), a2)))
    var gl = s.fmul(ndotv, s.fsqrt(s.fma(s.fmul(ndotl, ndotl), s.fsub(s.float(1.0), a2), a2)))
    var vis_g = s.fdiv(s.float(0.5), s.nmax(s.float(1e-5), s.fadd(gv, gl)))
    var om = s.fsub(s.float(1.0), vdoth)
    var om2 = s.fmul(om, om)
    var fc = s.fmul(s.fmul(om2, om2), om)
    var fr_r = s.fma(s.fsub(f90, spec_f0_r), fc, spec_f0_r)
    var fr_g = s.fma(s.fsub(f90, spec_f0_g), fc, spec_f0_g)
    var fr_b = s.fma(s.fsub(f90, spec_f0_b), fc, spec_f0_b)
    var dv_s = s.fmul(d_ggx, vis_g)

    var e_in = s.fmul(ndotl, s.load_f(atten))
    s.store(out_r, s.fma(s.fmul(lrr, e_in), s.fma(kd_r, inv_pi, s.fmul(fr_r, dv_s)), s.load_f(out_r)))
    s.store(out_g, s.fma(s.fmul(lrg, e_in), s.fma(kd_g, inv_pi, s.fmul(fr_g, dv_s)), s.load_f(out_g)))
    s.store(out_b, s.fma(s.fmul(lrb, e_in), s.fma(kd_b, inv_pi, s.fmul(fr_b, dv_s)), s.load_f(out_b)))
    s.end_if()
    s.end_if()

    return (s.load_f(out_r), s.load_f(out_g), s.load_f(out_b))


# ============================================================================
# Full Spatio-Temporal ReSTIR DI (M=32 Initial RIS + Temporal + Pairwise-MIS Spatial)
# ============================================================================

comptime RESTIR_DI_INITIAL_CANDIDATES: Int = 32
comptime RESTIR_DI_SPATIAL_TAPS: Int = 5
comptime RESTIR_DI_EMPTY_LIGHT: UInt32 = 0xFFFFFFFF
comptime _AAA_FLAG_RESTIR_DI_BIT: UInt32 = 128
comptime AAA_GLOBALS_RESTIR_WORD: Int = 624  # +0: restir_di_live_u32, +1: restir_gi_live_u32
comptime _RESTIR_POST_DEMOD_BASE: Int = 1024  # Matches AAA_POST_BLOOM_BASE for SVGF demodulated c_fin/d_fin


@always_inline
def restir_di_reservoir_ping_offset(max_pix: Int, base_offset: Int = 0) -> Int:
    """Word offset inside `BIND_AAA_HISTORY` for ReSTIR DI ping reservoir buffer (never in `POST_SCRATCH`)."""
    if base_offset > 0:
        return base_offset
    return ((max_pix * 64 + 63) // 64) * 64


@always_inline
def restir_di_reservoir_pong_offset(max_pix: Int, base_offset: Int = 0) -> Int:
    """Word offset inside `BIND_AAA_HISTORY` for ReSTIR DI pong reservoir buffer (never in `POST_SCRATCH`)."""
    return restir_di_reservoir_ping_offset(max_pix, base_offset) + max_pix * RESTIR_RESERVOIR_WORDS


@fieldwise_init
struct RestirDiReservoir(Copyable, ImplicitlyCopyable, Movable):
    """16-byte per-pixel ReSTIR DI reservoir `(light_id, w_sum, M, W_ucw)`."""
    var light_id: UInt32
    var w_sum: Float32
    var m: UInt32
    var w_ucw: Float32

    @staticmethod
    def empty() -> Self:
        return Self(RESTIR_DI_EMPTY_LIGHT, Float32(0.0), UInt32(0), Float32(0.0))

    def is_valid(self) -> Bool:
        return self.light_id != RESTIR_DI_EMPTY_LIGHT and self.m > UInt32(0)

    def update(mut self, cand_light: UInt32, sample_weight: Float32, rand01: Float32) -> Bool:
        var w = max(Float32(0.0), sample_weight) if isfinite(sample_weight) else Float32(0.0)
        self.w_sum += w
        self.m += UInt32(1)
        if w > Float32(0.0) and rand01 * self.w_sum < w:
            self.light_id = cand_light
            return True
        return False

    def finalize(mut self, target_pdf: Float32):
        var denom = Float32(max(UInt32(1), self.m)) * target_pdf
        if self.light_id == RESTIR_DI_EMPTY_LIGHT or denom <= Float32(1.0e-7) or not isfinite(self.w_sum):
            self.w_ucw = Float32(0.0)
        else:
            self.w_ucw = self.w_sum / denom

    def clamp_m(mut self, max_m: UInt32 = RESTIR_MAX_M_TEMPORAL):
        if self.m > max_m and self.m > UInt32(0):
            self.w_sum *= Float32(max_m) / Float32(self.m)
            self.m = max_m

    def combine(
        mut self,
        other: RestirDiReservoir,
        target_pdf_at_cur: Float32,
        mis_weight: Float32,
        rand01: Float32,
    ) -> Bool:
        """Merge `other` reservoir into `self` with MIS weight `mis_weight` (unbiased pairwise/canonical MIS)."""
        if other.m == UInt32(0):
            return False
        var w = max(Float32(0.0), mis_weight * target_pdf_at_cur * other.w_ucw * Float32(other.m))
        if not isfinite(w):
            w = Float32(0.0)
        self.w_sum += w
        self.m += other.m
        if w > Float32(0.0) and other.light_id != RESTIR_DI_EMPTY_LIGHT and rand01 * self.w_sum < w:
            self.light_id = other.light_id
            return True
        return False


@always_inline
def _pcg_cpu_f01(mut state: UInt32) -> Float32:
    state = state * UInt32(747796405) + UInt32(2891336453)
    var wd = ((state >> ((state >> UInt32(28)) + UInt32(4))) ^ state) * UInt32(277803737)
    var res = (wd >> UInt32(22)) ^ wd
    return Float32(res & UInt32(0x00FFFFFF)) / Float32(16777216.0)


@always_inline
def restir_di_eval_target_pdf_cpu(
    surface_pos: Vec3,
    surface_n: Vec3,
    light_pos: Vec3,
    light_radius: Float32,
    light_rgb: Vec3,
) -> Float32:
    """Evaluates ReSTIR DI unshadowed target PDF `p_hat = luma(L) * atten * max(0, N dot L)`."""
    var to_l = light_pos - surface_pos
    var d2 = to_l.x * to_l.x + to_l.y * to_l.y + to_l.z * to_l.z
    var inv_d = Float32(1.0) / sqrt(max(Float32(1.0e-6), d2))
    var ndotl = max(Float32(0.0), (surface_n.x * to_l.x + surface_n.y * to_l.y + surface_n.z * to_l.z) * inv_d)
    var r2 = max(Float32(1.0e-4), light_radius * light_radius)
    var att_win = max(Float32(0.0), min(Float32(1.0), Float32(1.0) - d2 / r2))
    var atten = (att_win * att_win) / (d2 + Float32(0.25))
    var luma = Float32(0.2126) * light_rgb.x + Float32(0.7152) * light_rgb.y + Float32(0.0722) * light_rgb.z
    return max(Float32(0.0), luma * atten * ndotl)


def restir_di_initial_ris_cpu(
    surface_pos: Vec3,
    surface_n: Vec3,
    light_positions: List[Vec3],
    light_radii: List[Float32],
    light_rgbs: List[Vec3],
    light_vis: List[Float32],
    mut seed: UInt32,
    num_candidates: Int = RESTIR_DI_INITIAL_CANDIDATES,
) -> RestirDiReservoir:
    """CPU reference for M-candidate Initial RIS + visibility verification for ReSTIR DI."""
    var r = RestirDiReservoir.empty()
    var n_lights = len(light_positions)
    if n_lights <= 0:
        return r
    var best_pdf: Float32 = 0.0
    for _ in range(max(1, num_candidates)):
        var u_pick = _pcg_cpu_f01(seed)
        var lid = min(n_lights - 1, Int(u_pick * Float32(n_lights)))
        var p_hat = restir_di_eval_target_pdf_cpu(
            surface_pos, surface_n, light_positions[lid], light_radii[lid], light_rgbs[lid]
        )
        var w = p_hat * Float32(n_lights)
        if r.update(UInt32(lid), w, _pcg_cpu_f01(seed)):
            best_pdf = p_hat
    r.finalize(best_pdf)
    if r.is_valid() and Int(r.light_id) < len(light_vis):
        if light_vis[Int(r.light_id)] <= Float32(0.5):
            r.w_ucw = Float32(0.0)
            r.w_sum = Float32(0.0)
    return r


def restir_di_temporal_reuse_cpu(
    cur: RestirDiReservoir,
    prev: RestirDiReservoir,
    cur_depth: Float32,
    prev_depth: Float32,
    normal_dot: Float32,
    cur_pdf_of_cur: Float32,
    cur_pdf_of_prev: Float32,
    mut seed: UInt32,
    max_m: UInt32 = RESTIR_MAX_M_TEMPORAL,
) -> RestirDiReservoir:
    """CPU reference for unbiased ReSTIR DI temporal reuse with depth/normal disocclusion & M clamping."""
    var out = RestirDiReservoir.empty()
    var rel_dz = abs(cur_depth - prev_depth) / max(Float32(0.05), cur_depth)
    var valid_prev = prev.is_valid() and rel_dz < Float32(0.10) and normal_dot > Float32(0.90)
    if not valid_prev:
        return cur
    var prev_c = prev
    prev_c.clamp_m(max_m)
    # Constant-M temporal combine: w_i = p_hat * W_i * M_i, then finalize divides by (M_cur + M_prev) * p_hat.
    var picked_pdf = cur_pdf_of_cur
    if out.combine(cur, cur_pdf_of_cur, Float32(1.0), _pcg_cpu_f01(seed)):
        picked_pdf = cur_pdf_of_cur
    if out.combine(prev_c, cur_pdf_of_prev, Float32(1.0), _pcg_cpu_f01(seed)):
        picked_pdf = cur_pdf_of_prev
    out.finalize(picked_pdf)
    return out


def restir_di_spatial_pairwise_mis_cpu(
    center: RestirDiReservoir,
    center_pdf_of_center: Float32,
    neighbors: List[RestirDiReservoir],
    center_pdf_of_neighbor: List[Float32],
    neighbor_pdf_of_center: List[Float32],
    neighbor_pdf_of_self: List[Float32],
    mut seed: UInt32,
) -> RestirDiReservoir:
    """CPU reference for unbiased Bitterli/Wyman Pairwise-MIS ReSTIR DI spatial reuse."""
    var out = RestirDiReservoir.empty()
    var k_n = len(neighbors)
    if k_n == 0:
        return center
    var m_c = Float32(max(UInt32(1), center.m))
    var canonical_w: Float32 = 0.0
    var picked_pdf: Float32 = center_pdf_of_center
    var inv_k = Float32(1.0) / Float32(k_n)

    for i in range(k_n):
        var nb = neighbors[i]
        if not nb.is_valid():
            canonical_w += inv_k
            continue
        var m_n = Float32(nb.m)
        var p_c_yn = max(Float32(0.0), center_pdf_of_neighbor[i])
        var p_n_yn = max(Float32(0.0), neighbor_pdf_of_self[i])
        var denom_n = p_c_yn * m_c + p_n_yn * m_n * Float32(k_n)
        var mis_n = (p_n_yn * m_n) / max(Float32(1.0e-7), denom_n)
        var w_n = mis_n * p_c_yn * nb.w_ucw
        if isfinite(w_n) and w_n > Float32(0.0):
            out.w_sum += w_n
            if _pcg_cpu_f01(seed) * out.w_sum < w_n:
                out.light_id = nb.light_id
                picked_pdf = p_c_yn
        out.m += nb.m

        var p_n_yc = max(Float32(0.0), neighbor_pdf_of_center[i])
        var denom_c = center_pdf_of_center * m_c + p_n_yc * m_n * Float32(k_n)
        var mis_c_i = (center_pdf_of_center * m_c) / max(Float32(1.0e-7), denom_c)
        canonical_w += inv_k * mis_c_i

    var w_c = canonical_w * center_pdf_of_center * center.w_ucw
    if isfinite(w_c) and w_c > Float32(0.0):
        out.w_sum += w_c
        if _pcg_cpu_f01(seed) * out.w_sum < w_c:
            out.light_id = center.light_id
            picked_pdf = center_pdf_of_center
    out.m += center.m
    # Pairwise-MIS weights sum to 1 (not M), so W_ucw = w_sum / picked_pdf!
    out.w_ucw = (out.w_sum / picked_pdf) if picked_pdf > Float32(1.0e-7) else Float32(0.0)
    return out


def _emit_restir_load_mat_rm(
    mut s: AaaSpirvModule,
    vis_samp: Tuple[UInt32, UInt32],
    b_materials: UInt32,
    px: UInt32,
    py: UInt32,
) -> Tuple[UInt32, UInt32]:
    """Fetch per-pixel `(roughness, metallic)` from `BIND_AAA_VIS_TEX` + `BIND_AAA_MATERIALS`."""
    var vis_uv4 = s.texel_fetch_u2d(vis_samp, s.uvec2(px, py), s.uint(0))
    var vis0 = s.extract_u(vis_uv4, 0)
    var vis1 = s.extract_u(vis_uv4, 1)
    var out_r = s.fvar(s.float(0.45))
    var out_m = s.fvar(s.float(0.0))
    s.begin_if(s.ine(vis0, s.uint(0)))
    var mat_id = s.shr(vis1, s.uint(16))
    var m_base = s.imul(mat_id, s.uint(UInt32(AAA_VIS_MATERIAL_WORDS)))
    var r_raw = s.load_float(b_materials, s.iadd(m_base, s.uint(4)))
    var m_raw = s.load_float(b_materials, s.iadd(m_base, s.uint(5)))
    s.store(out_r, s.nclamp(r_raw, s.float(0.04), s.float(0.99)))
    s.store(out_m, s.nclamp(m_raw, s.float(0.0), s.float(1.0)))
    s.end_if()
    return (s.load_f(out_r), s.load_f(out_m))


def _emit_restir_eval_p_hat_spv(
    mut s: AaaSpirvModule,
    b_clusters: UInt32,
    light_id: UInt32,
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
    vx: UInt32 = 0,
    vy: UInt32 = 0,
    vz: UInt32 = 0,
    rough: UInt32 = 0,
    metallic: UInt32 = 0,
) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    """Emit ReSTIR DI target PDF `p_hat` and light world position `(p_hat, lx, ly, lz)`.
    Handles Point, Spot (smooth cone falloff), Heitz LTC Rect & Tube Area lights (solid-angle +
    front-facing culling), and metallic-aware GGX specular microfacet importance weighting."""
    var l_off = s.iadd(s.uint(UInt32(AAA_CLUSTER_LIGHTS_BASE)), s.imul(light_id, s.uint(UInt32(AAA_CLUSTER_LIGHT_WORDS))))
    var lx = s.load_float(b_clusters, l_off)
    var ly = s.load_float(b_clusters, s.iadd(l_off, s.uint(1)))
    var lz = s.load_float(b_clusters, s.iadd(l_off, s.uint(2)))
    var lrad = s.load_float(b_clusters, s.iadd(l_off, s.uint(3)))
    var lrr = s.load_float(b_clusters, s.iadd(l_off, s.uint(4)))
    var lrg = s.load_float(b_clusters, s.iadd(l_off, s.uint(5)))
    var lrb = s.load_float(b_clusters, s.iadd(l_off, s.uint(6)))
    var kind = s.bit_and(s.load_word(b_clusters, s.iadd(l_off, s.uint(7))), s.uint(0xFF))
    var aux_x = s.load_float(b_clusters, s.iadd(l_off, s.uint(8)))
    var aux_y = s.load_float(b_clusters, s.iadd(l_off, s.uint(9)))
    var aux_z = s.load_float(b_clusters, s.iadd(l_off, s.uint(10)))
    var p0_f = s.load_float(b_clusters, s.iadd(l_off, s.uint(11)))
    var avx_x = s.load_float(b_clusters, s.iadd(l_off, s.uint(12)))
    var avx_y = s.load_float(b_clusters, s.iadd(l_off, s.uint(13)))
    var avx_z = s.load_float(b_clusters, s.iadd(l_off, s.uint(14)))
    var p1_f = s.load_float(b_clusters, s.iadd(l_off, s.uint(15)))

    var dx = s.fsub(lx, wx)
    var dy = s.fsub(ly, wy)
    var dz = s.fsub(lz, wz)
    var d2 = s.fma(dx, dx, s.fma(dy, dy, s.fmul(dz, dz)))
    var inv_d = s.inverse_sqrt(s.nmax(s.float(1e-6), d2))
    var ldx = s.fmul(dx, inv_d)
    var ldy = s.fmul(dy, inv_d)
    var ldz = s.fmul(dz, inv_d)
    var ndotl = s.nmax(s.float(0.0), s.fma(nx, ldx, s.fma(ny, ldy, s.fmul(nz, ldz))))
    var r2 = s.nmax(s.float(1e-4), s.fmul(lrad, lrad))
    var q = s.fdiv(d2, r2)
    var att_w = s.nclamp(s.fsub(s.float(1.0), s.fmul(q, q)), s.float(0.0), s.float(1.0))
    var win = s.fmul(att_w, att_w)
    var luma = s.fma(lrr, s.float(0.2126), s.fma(lrg, s.float(0.7152), s.fmul(lrb, s.float(0.0722))))

    var p_val = s.fvar(s.float(0.0))
    s.begin_if(s.uge(kind, s.uint(AAA_LIGHT_LTC_RECT)))
    # Heitz LTC Rect/Tube area light: projected solid angle & emitter front-face test
    var u_len = s.fsqrt(s.nmax(s.float(1e-6), s.fma(aux_x, aux_x, s.fma(aux_y, aux_y, s.fmul(aux_z, aux_z)))))
    var v_len = s.select_f(
        s.ieq(kind, s.uint(AAA_LIGHT_LTC_TUBE)),
        s.nmax(s.float(0.02), p1_f),
        s.fsqrt(s.nmax(s.float(1e-6), s.fma(avx_x, avx_x, s.fma(avx_y, avx_y, s.fmul(avx_z, avx_z))))),
    )
    var area_4 = s.fmul(s.float(4.0), s.fmul(u_len, v_len))
    var lnx = s.fsub(s.fmul(aux_y, avx_z), s.fmul(aux_z, avx_y))
    var lny = s.fsub(s.fmul(aux_z, avx_x), s.fmul(aux_x, avx_z))
    var lnz = s.fsub(s.fmul(aux_x, avx_y), s.fmul(aux_y, avx_x))
    var front_dot = s.fneg(s.fma(dx, lnx, s.fma(dy, lny, s.fmul(dz, lnz))))
    var is_tube = s.ieq(kind, s.uint(AAA_LIGHT_LTC_TUBE))
    var emit_ok = s.logical_or(is_tube, s.logical_or(s.fgt(p0_f, s.float(0.5)), s.fgt(front_dot, s.float(0.0))))
    var solid_ang = s.fdiv(area_4, s.fadd(d2, s.fmul(area_4, s.float(0.318309886))))
    var eff_cos = s.nmax(ndotl, s.fmul(s.nmin(s.float(1.0), solid_ang), s.float(0.35)))
    var area_p = s.fmul(s.fmul(luma, win), s.fmul(solid_ang, eff_cos))
    s.store(p_val, s.select_f(emit_ok, area_p, s.float(0.0)))
    s.begin_else()
    # Point & Spot lights with smooth cone attenuation
    var atten = s.fvar(s.fdiv(win, s.fadd(d2, s.float(0.25))))
    s.begin_if(s.ieq(kind, s.uint(AAA_LIGHT_SPOT)))
    var cos_cone = s.fneg(s.fma(ldx, aux_x, s.fma(ldy, aux_y, s.fmul(ldz, aux_z))))
    var spot_w = s.nclamp(s.fmul(s.fsub(cos_cone, p0_f), p1_f), s.float(0.0), s.float(1.0))
    s.store(atten, s.fmul(s.load_f(atten), s.fmul(spot_w, spot_w)))
    s.end_if()
    var met_eff = s.nclamp(metallic, s.float(0.0), s.float(1.0)) if metallic != 0 else s.float(0.0)
    var diff_w = s.fmul(s.fsub(s.float(1.0), met_eff), s.float(0.318309886))
    var brdf_w = s.fvar(diff_w)
    if vx != 0 and vy != 0 and vz != 0:
        var hx = s.fadd(vx, ldx)
        var hy = s.fadd(vy, ldy)
        var hz = s.fadd(vz, ldz)
        var inv_h = s.inverse_sqrt(s.nmax(s.float(1e-8), s.fma(hx, hx, s.fma(hy, hy, s.fmul(hz, hz)))))
        var ndoth = s.nmax(s.float(0.0), s.fmul(s.fma(nx, hx, s.fma(ny, hy, s.fmul(nz, hz))), inv_h))
        var r_eff = s.nclamp(rough, s.float(0.06), s.float(0.99)) if rough != 0 else s.float(0.45)
        var alpha = s.nmax(s.float(0.004), s.fmul(r_eff, r_eff))
        var a2 = s.fmul(alpha, alpha)
        var d_den = s.fma(s.fmul(ndoth, ndoth), s.fsub(a2, s.float(1.0)), s.float(1.0))
        var d_ggx = s.fdiv(a2, s.nmax(s.float(1e-5), s.fmul(s.float(3.14159265), s.fmul(d_den, d_den))))
        # Metallic-weighted bounded GGX specular lobe so metals & glossy surfaces sample specular-aligned lights
        var f0_luma = s.fma(met_eff, s.float(0.96), s.float(0.04))
        var spec_w = s.fmul(s.nmin(d_ggx, s.float(16.0)), s.fmul(f0_luma, s.float(0.25)))
        s.store(brdf_w, s.fadd(diff_w, spec_w))
    s.store(p_val, s.fmul(s.fmul(luma, s.load_f(atten)), s.fmul(ndotl, s.load_f(brdf_w))))
    s.end_if()
    return (s.load_f(p_val), lx, ly, lz)


def restir_di_initial_ris_shader(enable_ray_query: Bool = True) -> List[UInt32]:
    """Spatio-Temporal ReSTIR DI Pass 1: M=32 Initial RIS + Optional 1-Ray RT Visibility Verification.

    Early-outs untouched when `(BIND_AAA_GLOBALS[99] & AAA_FLAG_RESTIR_DI) == 0`.
    Push[0]=w, Push[1]=h, Push[2]=dst_reservoir_off, Push[3]=frame_idx, Push[4]=num_candidates (default 32).
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_ray_query=enable_ray_query,
    )
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_clusters = s.buffer(BIND_AAA_CLUSTERS)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var vis_samp = s.sampled_image_2d(BIND_AAA_VIS_TEX, is_uint=True)
    var tlas_var: UInt32 = 0
    if enable_ray_query:
        tlas_var = s.acceleration_structure(BIND_AAA_TLAS)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var dst_off = s.push_word(2)
    var frame_idx = s.push_word(3)
    var cand_cnt_raw = s.push_word(4)
    var r_flags = s.load_word(b_globals, s.uint(99))
    s.return_if(
        s.logical_or(
            s.ieq(s.bit_and(r_flags, s.uint(_AAA_FLAG_RESTIR_DI_BIT)), s.uint(0)),
            s.logical_or(s.uge(px, w_u), s.uge(py, h_u)),
        )
    )

    var pix = s.iadd(s.imul(py, w_u), px)
    var h_base = s.imul(pix, s.uint(8))
    var z_lin = s.load_float(b_hdr, s.iadd(h_base, s.uint(3)))
    var r_base = s.iadd(dst_off, s.imul(pix, s.uint(UInt32(RESTIR_RESERVOIR_WORDS))))

    var res_lid = s.uvar(s.uint(RESTIR_DI_EMPTY_LIGHT))
    var res_wsum = s.fvar(s.float(0.0))
    var res_m = s.uvar(s.uint(0))
    var res_wucw = s.fvar(s.float(0.0))

    s.begin_if(s.flt(z_lin, s.float(1e5)))
    var oct_x = s.load_float(b_hdr, s.iadd(h_base, s.uint(6)))
    var oct_y = s.load_float(b_hdr, s.iadd(h_base, s.uint(7)))
    var n_dec = emit_oct_decode_normal_spv(s, oct_x, oct_y)
    var nx = n_dec[0]
    var ny = n_dec[1]
    var nz = n_dec[2]
    var rm_c = _emit_restir_load_mat_rm(s, vis_samp, b_materials, px, py)
    var rough_c = rm_c[0]
    var metal_c = rm_c[1]

    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var ndc_x = s.fsub(s.fmul(s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw), s.float(2.0)), s.float(1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh), s.float(2.0)))
    var ray = emit_camera_ray(s, b_globals, ndc_x, ndc_y)
    var vx = s.fneg(ray.direction[0])
    var vy = s.fneg(ray.direction[1])
    var vz = s.fneg(ray.direction[2])
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var cos_fwd = s.nmax(s.float(0.05), emit_vec3_dot(s, ray.direction[0], ray.direction[1], ray.direction[2], fwd_x, fwd_y, fwd_z))
    var t_hit = s.fdiv(z_lin, cos_fwd)
    var wx = s.fma(ray.direction[0], t_hit, ray.origin[0])
    var wy = s.fma(ray.direction[1], t_hit, ray.origin[1])
    var wz = s.fma(ray.direction[2], t_hit, ray.origin[2])

    var near_z = s.load_float(b_clusters, s.uint(1))
    var log_ratio = s.load_float(b_clusters, s.uint(3))
    var cx = s.umin(s.uint(UInt32(AAA_CLUSTER_X - 1)), s.udiv(s.imul(px, s.uint(UInt32(AAA_CLUSTER_X))), w_u))
    var cy = s.umin(s.uint(UInt32(AAA_CLUSTER_Y - 1)), s.udiv(s.imul(py, s.uint(UInt32(AAA_CLUSTER_Y))), h_u))
    var z_norm = s.nclamp(
        s.fdiv(s.log2(s.nmax(s.float(1.0), s.fdiv(z_lin, near_z))), s.nmax(s.float(1e-4), log_ratio)),
        s.float(0.0), s.float(0.9999),
    )
    var cz = s.umin(s.uint(UInt32(AAA_CLUSTER_Z - 1)), s.saturate_uint(s.fmul(z_norm, s.float(Float32(AAA_CLUSTER_Z)))))
    var cluster_id = s.iadd(s.imul(cz, s.uint(UInt32(AAA_CLUSTER_X * AAA_CLUSTER_Y))), s.iadd(s.imul(cy, s.uint(UInt32(AAA_CLUSTER_X))), cx))
    var c_cnt = s.load_word(b_clusters, s.iadd(s.uint(UInt32(AAA_CLUSTER_COUNTS_BASE)), cluster_id))
    var list_base = s.iadd(s.uint(UInt32(AAA_CLUSTER_INDICES_BASE)), s.imul(cluster_id, s.uint(UInt32(AAA_MAX_LIGHTS_PER_CLUSTER))))

    s.begin_if(s.ine(c_cnt, s.uint(0)))
    var num_cands = s.select_u(s.ine(cand_cnt_raw, s.uint(0)), cand_cnt_raw, s.uint(UInt32(RESTIR_DI_INITIAL_CANDIDATES)))
    var rng_v = s.uvar(s.iadd(s.imul(pix, s.uint(1973)), s.iadd(s.imul(frame_idx, s.uint(9277)), s.uint(26699))))
    var best_pdf = s.fvar(s.float(0.0))
    var best_lx = s.fvar(s.float(0.0))
    var best_ly = s.fvar(s.float(0.0))
    var best_lz = s.fvar(s.float(0.0))
    var ci_v = s.uvar(s.uint(0))
    s.begin_loop()
    var ci = s.load_u(ci_v)
    s.break_if(s.uge(ci, num_cands))
    var h0 = _emit_pcg_hash_f01(s, s.load_u(rng_v))
    var h1 = _emit_pcg_hash_f01(s, h0[0])
    s.store(rng_v, h1[0])
    var pick = s.umod(h0[0], c_cnt)
    var cand_lid = s.load_word(b_clusters, s.iadd(list_base, pick))
    var pe = _emit_restir_eval_p_hat_spv(
        s, b_clusters, cand_lid, wx, wy, wz, nx, ny, nz, vx, vy, vz, rough_c, metal_c
    )
    var sw = s.fmul(pe[0], s.float_from_uint(c_cnt))
    var new_ws = s.fadd(s.load_f(res_wsum), sw)
    s.store(res_wsum, new_ws)
    s.store(res_m, s.iadd(s.load_u(res_m), s.uint(1)))
    s.begin_if(s.flt(s.fmul(h1[1], new_ws), sw))
    s.store(res_lid, cand_lid)
    s.store(best_pdf, pe[0])
    s.store(best_lx, pe[1])
    s.store(best_ly, pe[2])
    s.store(best_lz, pe[3])
    s.end_if()
    s.store(ci_v, s.iadd(ci, s.uint(1)))
    s.end_loop()

    var den = s.fmul(s.float_from_uint(s.load_u(res_m)), s.load_f(best_pdf))
    var ucw = s.select_f(s.fgt(den, s.float(1e-7)), s.fdiv(s.load_f(res_wsum), den), s.float(0.0))
    s.store(res_wucw, ucw)

    # Trace 1 hardware visibility ray for the winning RIS candidate
    if enable_ray_query:
        s.begin_if(s.logical_and(s.ine(s.load_u(res_lid), s.uint(RESTIR_DI_EMPTY_LIGHT)), s.fgt(s.load_f(res_wucw), s.float(0.0))))
        var vdx = s.fsub(s.load_f(best_lx), wx)
        var vdy = s.fsub(s.load_f(best_ly), wy)
        var vdz = s.fsub(s.load_f(best_lz), wz)
        var vdist = s.fsqrt(s.nmax(s.float(1e-6), s.fma(vdx, vdx, s.fma(vdy, vdy, s.fmul(vdz, vdz)))))
        var inv_vd = s.fdiv(s.float(1.0), vdist)
        var vis = emit_rt_shadow_query(
            s, tlas_var, wx, wy, wz, nx, ny, nz,
            s.fmul(vdx, inv_vd), s.fmul(vdy, inv_vd), s.fmul(vdz, inv_vd),
            s.nmax(s.float(0.05), s.fsub(vdist, s.float(0.15))),
        )
        s.store(res_wucw, s.fmul(s.load_f(res_wucw), vis))
        s.store(res_wsum, s.fmul(s.load_f(res_wsum), vis))
        s.end_if()
    s.end_if()
    s.end_if()

    s.store_word(b_hist, r_base, s.load_u(res_lid))
    s.store_float(b_hist, s.iadd(r_base, s.uint(1)), s.load_f(res_wsum))
    s.store_word(b_hist, s.iadd(r_base, s.uint(2)), s.load_u(res_m))
    s.store_float(b_hist, s.iadd(r_base, s.uint(3)), s.load_f(res_wucw))
    return s.finish()


def restir_di_temporal_reuse_shader() -> List[UInt32]:
    """Spatio-Temporal ReSTIR DI Pass 2: Motion-Vector Temporal Reuse + Disocclusion Rejection + M<=20 Clamp.

    Push[0]=w, Push[1]=h, Push[2]=cur_res_off, Push[3]=prev_res_off, Push[4]=dst_res_off, Push[5]=frame_idx.
    All reservoirs live in persistent `BIND_AAA_HISTORY` (zero `POST_SCRATCH` collision).
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_clusters = s.buffer(BIND_AAA_CLUSTERS)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var vis_samp = s.sampled_image_2d(BIND_AAA_VIS_TEX, is_uint=True)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var cur_off = s.push_word(2)
    var prev_off = s.push_word(3)
    var dst_off = s.push_word(4)
    var frame_idx = s.push_word(5)
    var r_flags = s.load_word(b_globals, s.uint(99))
    s.return_if(
        s.logical_or(
            s.ieq(s.bit_and(r_flags, s.uint(_AAA_FLAG_RESTIR_DI_BIT)), s.uint(0)),
            s.logical_or(s.uge(px, w_u), s.uge(py, h_u)),
        )
    )

    var pix = s.iadd(s.imul(py, w_u), px)
    var c_base = s.iadd(cur_off, s.imul(pix, s.uint(UInt32(RESTIR_RESERVOIR_WORDS))))
    var out_lid = s.uvar(s.load_word(b_hist, c_base))
    var out_ws = s.fvar(s.load_float(b_hist, s.iadd(c_base, s.uint(1))))
    var out_m = s.uvar(s.load_word(b_hist, s.iadd(c_base, s.uint(2))))
    var out_ucw = s.fvar(s.load_float(b_hist, s.iadd(c_base, s.uint(3))))

    var h_base = s.imul(pix, s.uint(8))
    var cz = s.load_float(b_hdr, s.iadd(h_base, s.uint(3)))
    var vel_u = s.load_float(b_hdr, s.iadd(h_base, s.uint(4)))
    var vel_v = s.load_float(b_hdr, s.iadd(h_base, s.uint(5)))
    var oct_x = s.load_float(b_hdr, s.iadd(h_base, s.uint(6)))
    var oct_y = s.load_float(b_hdr, s.iadd(h_base, s.uint(7)))
    var n_dec = emit_oct_decode_normal_spv(s, oct_x, oct_y)
    var nx = n_dec[0]
    var ny = n_dec[1]
    var nz = n_dec[2]

    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var pu = s.fsub(s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw), vel_u)
    var pv = s.fsub(s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh), vel_v)
    var in_bounds = s.logical_and(
        s.logical_and(s.fge(pu, s.float(0.0)), s.flt(pu, s.float(1.0))),
        s.logical_and(s.fge(pv, s.float(0.0)), s.flt(pv, s.float(1.0))),
    )

    s.begin_if(s.logical_and(s.logical_and(in_bounds, s.ine(frame_idx, s.uint(0))), s.flt(cz, s.float(1e5))))
    var ppx = s.umin(s.isub(w_u, s.uint(1)), s.saturate_uint(s.fmul(pu, fw)))
    var ppy = s.umin(s.isub(h_u, s.uint(1)), s.saturate_uint(s.fmul(pv, fh)))
    var ppix = s.iadd(s.imul(ppy, w_u), ppx)
    var ph_base = s.imul(ppix, s.uint(8))
    var pz = s.load_float(b_hdr, s.iadd(ph_base, s.uint(3)))
    var poct_x = s.load_float(b_hdr, s.iadd(ph_base, s.uint(6)))
    var poct_y = s.load_float(b_hdr, s.iadd(ph_base, s.uint(7)))
    var pn_dec = emit_oct_decode_normal_spv(s, poct_x, poct_y)
    var pnx = pn_dec[0]
    var pny = pn_dec[1]
    var pnz = pn_dec[2]
    var rel_dz = s.fdiv(s.fabs(s.fsub(cz, pz)), s.nmax(s.float(0.05), cz))
    var ndot = emit_vec3_dot(s, nx, ny, nz, pnx, pny, pnz)

    var p_base = s.iadd(prev_off, s.imul(ppix, s.uint(UInt32(RESTIR_RESERVOIR_WORDS))))
    var plid = s.load_word(b_hist, p_base)
    var pm_raw = s.load_word(b_hist, s.iadd(p_base, s.uint(2)))
    var pucw = s.load_float(b_hist, s.iadd(p_base, s.uint(3)))
    var disocc_ok = s.logical_and(
        s.logical_and(s.flt(rel_dz, s.float(0.10)), s.fgt(ndot, s.float(0.90))),
        s.logical_and(s.ine(plid, s.uint(RESTIR_DI_EMPTY_LIGHT)), s.ine(pm_raw, s.uint(0))),
    )
    s.begin_if(disocc_ok)
    var rm_c = _emit_restir_load_mat_rm(s, vis_samp, b_materials, px, py)
    var rough_c = rm_c[0]
    var metal_c = rm_c[1]
    var pm = s.umin(pm_raw, s.uint(RESTIR_MAX_M_TEMPORAL))
    var ndc_x = s.fsub(s.fmul(s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw), s.float(2.0)), s.float(1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh), s.float(2.0)))
    var ray = emit_camera_ray(s, b_globals, ndc_x, ndc_y)
    var vx = s.fneg(ray.direction[0])
    var vy = s.fneg(ray.direction[1])
    var vz = s.fneg(ray.direction[2])
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var cos_fwd = s.nmax(s.float(0.05), emit_vec3_dot(s, ray.direction[0], ray.direction[1], ray.direction[2], fwd_x, fwd_y, fwd_z))
    var t_hit = s.fdiv(cz, cos_fwd)
    var wx = s.fma(ray.direction[0], t_hit, ray.origin[0])
    var wy = s.fma(ray.direction[1], t_hit, ray.origin[1])
    var wz = s.fma(ray.direction[2], t_hit, ray.origin[2])

    var p_prev = _emit_restir_eval_p_hat_spv(
        s, b_clusters, plid, wx, wy, wz, nx, ny, nz, vx, vy, vz, rough_c, metal_c
    )[0]
    var w_prev = s.fmul(s.fmul(p_prev, pucw), s.float_from_uint(pm))
    var new_ws = s.fadd(s.load_f(out_ws), w_prev)
    var new_m = s.iadd(s.load_u(out_m), pm)
    var hr = _emit_pcg_hash_f01(s, s.iadd(s.imul(pix, s.uint(4919)), s.imul(frame_idx, s.uint(7919))))
    var pick_prev = s.flt(s.fmul(hr[1], new_ws), w_prev)
    s.store(out_ws, new_ws)
    s.store(out_m, new_m)
    var fin_pdf = s.fvar(p_prev)
    s.begin_if(pick_prev)
    s.store(out_lid, plid)
    s.begin_else()
    s.begin_if(s.ine(s.load_u(out_lid), s.uint(RESTIR_DI_EMPTY_LIGHT)))
    s.store(
        fin_pdf,
        _emit_restir_eval_p_hat_spv(
            s, b_clusters, s.load_u(out_lid), wx, wy, wz, nx, ny, nz, vx, vy, vz, rough_c, metal_c
        )[0],
    )
    s.end_if()
    s.end_if()
    var den = s.fmul(s.float_from_uint(new_m), s.load_f(fin_pdf))
    s.store(out_ucw, s.select_f(s.fgt(den, s.float(1e-7)), s.fdiv(new_ws, den), s.float(0.0)))
    s.end_if()
    s.end_if()

    var d_base = s.iadd(dst_off, s.imul(pix, s.uint(UInt32(RESTIR_RESERVOIR_WORDS))))
    s.store_word(b_hist, d_base, s.load_u(out_lid))
    s.store_float(b_hist, s.iadd(d_base, s.uint(1)), s.load_f(out_ws))
    s.store_word(b_hist, s.iadd(d_base, s.uint(2)), s.load_u(out_m))
    s.store_float(b_hist, s.iadd(d_base, s.uint(3)), s.load_f(out_ucw))
    return s.finish()


def restir_di_spatial_reuse_shader() -> List[UInt32]:
    """Spatio-Temporal ReSTIR DI Pass 3: 5-Tap Low-Discrepancy Disk Pairwise-MIS Spatial Reuse & Live Shading.

    Push[0]=w, Push[1]=h, Push[2]=src_res_off, Push[3]=dst_res_off (in `BIND_AAA_HISTORY`),
    Push[4]=frame_idx, Push[5]=radius_px, Push[6]=shade_mode (0=reservoir only, 1=add to b_hdr, 2=add to b_post c_fin).
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var b_clusters = s.buffer(BIND_AAA_CLUSTERS)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)
    var vis_samp = s.sampled_image_2d(BIND_AAA_VIS_TEX, is_uint=True)
    var brdf_lut = s.sampled_image_2d(BIND_AAA_BRDF_LUT)
    var ltc_lut = s.sampled_image_2d(BIND_AAA_LTC_LUT)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var src_off = s.push_word(2)
    var dst_off = s.push_word(3)
    var frame_idx = s.push_word(4)
    var rad_px = s.nmax(s.float(2.0), s.push_float(5))
    var shade_mode = s.push_word(6)
    var r_flags = s.load_word(b_globals, s.uint(99))
    s.return_if(
        s.logical_or(
            s.ieq(s.bit_and(r_flags, s.uint(_AAA_FLAG_RESTIR_DI_BIT)), s.uint(0)),
            s.logical_or(s.uge(px, w_u), s.uge(py, h_u)),
        )
    )

    var pix = s.iadd(s.imul(py, w_u), px)
    var s_base = s.iadd(src_off, s.imul(pix, s.uint(UInt32(RESTIR_RESERVOIR_WORDS))))
    var out_lid = s.uvar(s.load_word(b_hist, s_base))
    var out_ws = s.fvar(s.load_float(b_hist, s.iadd(s_base, s.uint(1))))
    var out_m = s.uvar(s.load_word(b_hist, s.iadd(s_base, s.uint(2))))
    var out_ucw = s.fvar(s.load_float(b_hist, s.iadd(s_base, s.uint(3))))

    var h_base = s.imul(pix, s.uint(8))
    var cz = s.load_float(b_hdr, s.iadd(h_base, s.uint(3)))
    s.begin_if(s.flt(cz, s.float(1e5)))
    var oct_x = s.load_float(b_hdr, s.iadd(h_base, s.uint(6)))
    var oct_y = s.load_float(b_hdr, s.iadd(h_base, s.uint(7)))
    var n_dec = emit_oct_decode_normal_spv(s, oct_x, oct_y)
    var nx = n_dec[0]
    var ny = n_dec[1]
    var nz = n_dec[2]
    var rm_c = _emit_restir_load_mat_rm(s, vis_samp, b_materials, px, py)
    var rough_c = rm_c[0]
    var metal_c = rm_c[1]
    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var ndc_x = s.fsub(s.fmul(s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw), s.float(2.0)), s.float(1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh), s.float(2.0)))
    var ray = emit_camera_ray(s, b_globals, ndc_x, ndc_y)
    var vx_c = s.fneg(ray.direction[0])
    var vy_c = s.fneg(ray.direction[1])
    var vz_c = s.fneg(ray.direction[2])
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var cos_fwd = s.nmax(s.float(0.05), emit_vec3_dot(s, ray.direction[0], ray.direction[1], ray.direction[2], fwd_x, fwd_y, fwd_z))
    var t_hit = s.fdiv(cz, cos_fwd)
    var wx = s.fma(ray.direction[0], t_hit, ray.origin[0])
    var wy = s.fma(ray.direction[1], t_hit, ray.origin[1])
    var wz = s.fma(ray.direction[2], t_hit, ray.origin[2])

    var center_lid = s.load_u(out_lid)
    var center_m = s.load_u(out_m)
    var center_ucw = s.load_f(out_ucw)
    var p_c_yc = s.fvar(s.float(0.0))
    s.begin_if(s.ine(center_lid, s.uint(RESTIR_DI_EMPTY_LIGHT)))
    s.store(
        p_c_yc,
        _emit_restir_eval_p_hat_spv(
            s, b_clusters, center_lid, wx, wy, wz, nx, ny, nz, vx_c, vy_c, vz_c, rough_c, metal_c
        )[0],
    )
    s.end_if()

    # Bitterli/Wyman Pairwise-MIS spatial reuse matching `restir_di_spatial_pairwise_mis_cpu`:
    var k_f = s.float(Float32(RESTIR_DI_SPATIAL_TAPS))
    var inv_k = s.float(Float32(1.0) / Float32(RESTIR_DI_SPATIAL_TAPS))
    var m_c_f = s.float_from_uint(s.umax(s.uint(1), center_m))
    var p_c_yc_v = s.load_f(p_c_yc)
    var canon_w = s.fvar(s.float(0.0))
    var best_pdf = s.fvar(p_c_yc_v)
    s.store(out_lid, s.uint(RESTIR_DI_EMPTY_LIGHT))
    s.store(out_ws, s.float(0.0))
    s.store(out_m, s.uint(0))

    var rng_v = s.uvar(s.iadd(s.imul(pix, s.uint(6151)), s.iadd(s.imul(frame_idx, s.uint(12289)), s.uint(97))))
    var ox_arr = [Float32(0.85), Float32(-0.72), Float32(0.31), Float32(-0.45), Float32(0.12)]
    var oy_arr = [Float32(0.35), Float32(0.58), Float32(-0.88), Float32(-0.52), Float32(0.95)]

    for tap in range(RESTIR_DI_SPATIAL_TAPS):
        var h0 = _emit_pcg_hash_f01(s, s.load_u(rng_v))
        s.store(rng_v, h0[0])
        var nxf = s.nclamp(s.fma(s.float(ox_arr[tap]), rad_px, s.float_from_uint(px)), s.float(0.0), s.fsub(fw, s.float(1.0)))
        var nyf = s.nclamp(s.fma(s.float(oy_arr[tap]), rad_px, s.float_from_uint(py)), s.float(0.0), s.fsub(fh, s.float(1.0)))
        var npx = s.saturate_uint(nxf)
        var npy = s.saturate_uint(nyf)
        var npix = s.iadd(s.imul(npy, w_u), npx)
        var nh_base = s.imul(npix, s.uint(8))
        var nz_l = s.load_float(b_hdr, s.iadd(nh_base, s.uint(3)))
        var noct_x = s.load_float(b_hdr, s.iadd(nh_base, s.uint(6)))
        var noct_y = s.load_float(b_hdr, s.iadd(nh_base, s.uint(7)))
        var nn_dec = emit_oct_decode_normal_spv(s, noct_x, noct_y)
        var nnx = nn_dec[0]
        var nny = nn_dec[1]
        var nnz = nn_dec[2]
        var rel_dz = s.fdiv(s.fabs(s.fsub(cz, nz_l)), s.nmax(s.float(0.05), cz))
        var ndot = emit_vec3_dot(s, nx, ny, nz, nnx, nny, nnz)
        var nb_base = s.iadd(src_off, s.imul(npix, s.uint(UInt32(RESTIR_RESERVOIR_WORDS))))
        var nlid = s.load_word(b_hist, nb_base)
        var nm = s.umin(s.load_word(b_hist, s.iadd(nb_base, s.uint(2))), s.uint(RESTIR_MAX_M_TEMPORAL))
        var nucw = s.load_float(b_hist, s.iadd(nb_base, s.uint(3)))
        var tap_ok = s.logical_and(
            s.logical_and(s.flt(rel_dz, s.float(0.10)), s.fgt(ndot, s.float(0.90))),
            s.logical_and(s.ine(nlid, s.uint(RESTIR_DI_EMPTY_LIGHT)), s.ine(nm, s.uint(0))),
        )
        s.begin_if(tap_ok)
        # Reconstruct neighbor world position `(nwx, nwy, nwz)` + material `(rough, metallic)` for exact Pairwise-MIS target PDFs
        var rm_n = _emit_restir_load_mat_rm(s, vis_samp, b_materials, npx, npy)
        var rough_n = rm_n[0]
        var metal_n = rm_n[1]
        var n_ndc_x = s.fsub(s.fmul(s.fdiv(s.fadd(s.float_from_uint(npx), s.float(0.5)), fw), s.float(2.0)), s.float(1.0))
        var n_ndc_y = s.fsub(s.float(1.0), s.fmul(s.fdiv(s.fadd(s.float_from_uint(npy), s.float(0.5)), fh), s.float(2.0)))
        var n_ray = emit_camera_ray(s, b_globals, n_ndc_x, n_ndc_y)
        var nvx = s.fneg(n_ray.direction[0])
        var nvy = s.fneg(n_ray.direction[1])
        var nvz = s.fneg(n_ray.direction[2])
        var n_cos_f = s.nmax(s.float(0.05), emit_vec3_dot(s, n_ray.direction[0], n_ray.direction[1], n_ray.direction[2], fwd_x, fwd_y, fwd_z))
        var n_t = s.fdiv(nz_l, n_cos_f)
        var nwx = s.fma(n_ray.direction[0], n_t, n_ray.origin[0])
        var nwy = s.fma(n_ray.direction[1], n_t, n_ray.origin[1])
        var nwz = s.fma(n_ray.direction[2], n_t, n_ray.origin[2])

        var m_n_f = s.float_from_uint(nm)
        var p_c_yn = _emit_restir_eval_p_hat_spv(
            s, b_clusters, nlid, wx, wy, wz, nx, ny, nz, vx_c, vy_c, vz_c, rough_c, metal_c
        )[0]
        var p_n_yn = _emit_restir_eval_p_hat_spv(
            s, b_clusters, nlid, nwx, nwy, nwz, nnx, nny, nnz, nvx, nvy, nvz, rough_n, metal_n
        )[0]
        var denom_n = s.nmax(s.float(1e-7), s.fma(p_c_yn, m_c_f, s.fmul(s.fmul(p_n_yn, m_n_f), k_f)))
        var mis_n = s.fdiv(s.fmul(p_n_yn, m_n_f), denom_n)
        var w_nb = s.fmul(s.fmul(mis_n, p_c_yn), nucw)
        var new_ws = s.fadd(s.load_f(out_ws), w_nb)
        s.store(out_ws, new_ws)
        s.store(out_m, s.iadd(s.load_u(out_m), nm))
        s.begin_if(s.flt(s.fmul(h0[1], new_ws), w_nb))
        s.store(out_lid, nlid)
        s.store(best_pdf, p_c_yn)
        s.end_if()

        var p_n_yc = s.fvar(s.float(0.0))
        s.begin_if(s.ine(center_lid, s.uint(RESTIR_DI_EMPTY_LIGHT)))
        s.store(
            p_n_yc,
            _emit_restir_eval_p_hat_spv(
                s, b_clusters, center_lid, nwx, nwy, nwz, nnx, nny, nnz, nvx, nvy, nvz, rough_n, metal_n
            )[0],
        )
        s.end_if()
        var denom_c = s.nmax(s.float(1e-7), s.fma(p_c_yc_v, m_c_f, s.fmul(s.fmul(s.load_f(p_n_yc), m_n_f), k_f)))
        var mis_c_i = s.fdiv(s.fmul(p_c_yc_v, m_c_f), denom_c)
        s.store(canon_w, s.fma(inv_k, mis_c_i, s.load_f(canon_w)))
        s.begin_else()
        s.store(canon_w, s.fadd(s.load_f(canon_w), inv_k))
        s.end_if()

    # Merge canonical center reservoir with accumulated Pairwise-MIS weight
    var hc = _emit_pcg_hash_f01(s, s.load_u(rng_v))
    s.store(rng_v, hc[0])
    var w_c = s.fmul(s.fmul(s.load_f(canon_w), p_c_yc_v), center_ucw)
    s.begin_if(s.logical_and(s.ine(center_lid, s.uint(RESTIR_DI_EMPTY_LIGHT)), s.fgt(w_c, s.float(0.0))))
    var ws_fin = s.fadd(s.load_f(out_ws), w_c)
    s.store(out_ws, ws_fin)
    s.begin_if(s.flt(s.fmul(hc[1], ws_fin), w_c))
    s.store(out_lid, center_lid)
    s.store(best_pdf, p_c_yc_v)
    s.end_if()
    s.end_if()
    s.store(out_m, s.iadd(s.load_u(out_m), center_m))

    # Pairwise-MIS weights sum to 1 (not M), so `W_ucw = w_sum / best_pdf`!
    var bpdf = s.load_f(best_pdf)
    var fin_ucw = s.select_f(s.fgt(bpdf, s.float(1e-7)), s.fdiv(s.load_f(out_ws), bpdf), s.float(0.0))
    s.store(out_ucw, fin_ucw)

    # Evaluate finalized spatial reservoir with full Point/Spot/Heitz-LTC-Area + GGX Specular BRDF!
    var fin_lid = s.load_u(out_lid)
    s.begin_if(
        s.logical_and(
            s.ine(shade_mode, s.uint(0)),
            s.logical_and(s.ine(fin_lid, s.uint(RESTIR_DI_EMPTY_LIGHT)), s.fgt(fin_ucw, s.float(1e-6))),
        )
    )
    var cam_x = s.load_float(b_globals, s.uint(32))
    var cam_y = s.load_float(b_globals, s.uint(33))
    var cam_z = s.load_float(b_globals, s.uint(34))
    var vdx = s.fsub(cam_x, wx)
    var vdy = s.fsub(cam_y, wy)
    var vdz = s.fsub(cam_z, wz)
    var inv_vd = s.inverse_sqrt(s.nmax(s.float(1e-8), s.fma(vdx, vdx, s.fma(vdy, vdy, s.fmul(vdz, vdz)))))
    var vx_r = s.fmul(vdx, inv_vd)
    var vy_r = s.fmul(vdy, inv_vd)
    var vz_r = s.fmul(vdz, inv_vd)
    var ndotv_r = s.nmax(s.float(0.01), s.fma(nx, vx_r, s.fma(ny, vy_r, s.fmul(nz, vz_r))))

    var p_base = s.iadd(s.uint(UInt32(_RESTIR_POST_DEMOD_BASE)), s.imul(pix, s.uint(8)))
    var is_demod = s.ieq(shade_mode, s.uint(2))
    var alb_r = s.select_f(is_demod, s.load_float(b_post, s.iadd(p_base, s.uint(3))), s.float(0.5))
    var alb_g = s.select_f(is_demod, s.load_float(b_post, s.iadd(p_base, s.uint(4))), s.float(0.5))
    var alb_b = s.select_f(is_demod, s.load_float(b_post, s.iadd(p_base, s.uint(5))), s.float(0.5))
    var rough_r = rough_c
    var metal_r = metal_c
    var f0_r = s.fma(s.fsub(alb_r, s.float(0.04)), metal_r, s.float(0.04))
    var f0_g = s.fma(s.fsub(alb_g, s.float(0.04)), metal_r, s.float(0.04))
    var f0_b = s.fma(s.fsub(alb_b, s.float(0.04)), metal_r, s.float(0.04))
    var brdf_s = s.sample_2d_lod(brdf_lut, s.vec2(ndotv_r, rough_r), s.float(0.0))
    var lut_a = s.extract_f(brdf_s, 0)
    var lut_b = s.extract_f(brdf_s, 1)

    var eval_c = emit_eval_single_cluster_light(
        s, b_clusters, ltc_lut, fin_lid, wx, wy, wz, nx, ny, nz, vx_r, vy_r, vz_r, ndotv_r,
        alb_r, alb_g, alb_b,
        f0_r, f0_g, f0_b, s.float(1.0),
        lut_a, lut_b, rough_r, metal_r,
    )
    var clamped_ucw = s.nmin(fin_ucw, s.float(32.0))
    var add_r = s.fmul(eval_c[0], clamped_ucw)
    var add_g = s.fmul(eval_c[1], clamped_ucw)
    var add_b = s.fmul(eval_c[2], clamped_ucw)

    s.begin_if(is_demod)
    s.store_float(b_post, p_base, s.fadd(add_r, s.load_float(b_post, p_base)))
    s.store_float(b_post, s.iadd(p_base, s.uint(1)), s.fadd(add_g, s.load_float(b_post, s.iadd(p_base, s.uint(1)))))
    s.store_float(b_post, s.iadd(p_base, s.uint(2)), s.fadd(add_b, s.load_float(b_post, s.iadd(p_base, s.uint(2)))))
    s.begin_else()
    s.store_float(b_hdr, h_base, s.fadd(add_r, s.load_float(b_hdr, h_base)))
    s.store_float(b_hdr, s.iadd(h_base, s.uint(1)), s.fadd(add_g, s.load_float(b_hdr, s.iadd(h_base, s.uint(1)))))
    s.store_float(b_hdr, s.iadd(h_base, s.uint(2)), s.fadd(add_b, s.load_float(b_hdr, s.iadd(h_base, s.uint(2)))))
    s.end_if()
    s.end_if()
    s.end_if()

    var d_base = s.iadd(dst_off, s.imul(pix, s.uint(UInt32(RESTIR_RESERVOIR_WORDS))))
    s.store_word(b_hist, d_base, s.load_u(out_lid))
    s.store_float(b_hist, s.iadd(d_base, s.uint(1)), s.load_f(out_ws))
    s.store_word(b_hist, s.iadd(d_base, s.uint(2)), s.load_u(out_m))
    s.store_float(b_hist, s.iadd(d_base, s.uint(3)), s.load_f(out_ucw))
    return s.finish()

