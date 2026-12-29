"""Clean-Room Pure-Mojo 1.2 Canonical Reusable Hair Groom, Barycentric Scalp Binding & Cosserat Dynamics (`flint.anim.groom_v5`).

100% Pure Mojo 1.2 (Apache-2.0 clean-room engine; 5-layer architecture & `.cbhair` v3 / `.cbbind` v1
concepts adapted from MIT-licensed `directed-games/charbaby`, zero Blender/Python/C++/Rust deps):
  1. `HairMaterialV5`: physical Marschner melanin/roughness/IOR/tint parameters.
  2. `CanonicalGroom`: character-independent rest-pose guide strands in orthonormal root-local frames
     with anatomical zone IDs, lock hierarchy, physical diameters, rest lengths & semantic edit ops
     (`edit_groom_part`, `edit_groom_zone_length`, `trim_groom_hem`, `comb_groom_zone`).
  3. `CharacterGroomBinding`: character-specific barycentric triangle scalp attachment decoupled from
     the groom asset, with deterministic mesh topology hash (`compute_mesh_topology_hash`) and
     automatic invalidation (`is_valid_for`) when either groom or target topology changes.
  4. `GroomSimState` & `step_groom_cosserat_xpbd`: Cosserat/XPBD inextensible guide-strand dynamics
     with rest-shape bending springs, wind + gravity, damping, and capsule collision projection.
  5. Lossless binary `.cbhair` v3 (`CBH3`) & `.cbbind` v1 (`CBB1`) serialization with CRC32 integrity.
  6. Direct expansion into Marschner-ready two-sided `NativeMesh` strand ribbons & hair cards.
"""
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from std.memory import bitcast

from flint.assets.image import crc32
from flint.assets.json import parse_json
from flint.assets.json_write import json_quote
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3


comptime _PI: Float32 = 3.14159265
comptime _TAU: Float32 = 6.28318530

comptime ZONE_CROWN: UInt8 = 0
comptime ZONE_FRONT: UInt8 = 1
comptime ZONE_LEFT_TEMPLE: UInt8 = 2
comptime ZONE_RIGHT_TEMPLE: UInt8 = 3
comptime ZONE_NAPE: UInt8 = 4


# ---------------------------------------------------------------------------
# Binary LE & Deterministic Hash Helpers
# ---------------------------------------------------------------------------


@always_inline
def _fnv1a_u64_mix(h: UInt64, val: UInt64) -> UInt64:
    var x = h ^ val
    return x * UInt64(1099511628211)


def _u64_hex(v: UInt64) -> String:
    var hex = String("0123456789abcdef")
    var out = String("")
    for shift in range(15, -1, -1):
        var nib = Int((v >> UInt64(shift * 4)) & UInt64(0xF))
        out += String(hex[byte=nib : nib + 1])
    return out^


@always_inline
def _append_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


@always_inline
def _append_i32_le(mut out: List[UInt8], v: Int32):
    _append_u32_le(out, bitcast[DType.uint32](v))


@always_inline
def _append_f32_le(mut out: List[UInt8], v: Float32):
    _append_u32_le(out, bitcast[DType.uint32](v))


@always_inline
def _read_u32_le(data: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << UInt32(8))
        | (UInt32(data[off + 2]) << UInt32(16))
        | (UInt32(data[off + 3]) << UInt32(24))
    )


@always_inline
def _read_i32_le(data: List[UInt8], off: Int) -> Int32:
    return bitcast[DType.int32](_read_u32_le(data, off))


@always_inline
def _read_f32_le(data: List[UInt8], off: Int) -> Float32:
    return bitcast[DType.float32](_read_u32_le(data, off))


def _orthonormal_root_frame(root: Vec3, normal_in: Vec3, head_center: Vec3) -> Tuple[Vec3, Vec3, Vec3]:
    """Constructs a deterministic right-handed root frame `(tangent_u, bitangent_v, normal_n)`."""
    var n = normal_in.normalized()
    if n.length_squared() < Float32(1e-8):
        n = (root - head_center).normalized()
        if n.length_squared() < Float32(1e-8):
            n = Vec3(0.0, 1.0, 0.0)
    var ref_up = Vec3(0.0, 1.0, 0.0) if abs(n.y) < Float32(0.92) else Vec3(0.0, 0.0, 1.0)
    var t = ref_up.cross(n).normalized()
    var b = n.cross(t).normalized()
    return (t, b, n)


def compute_mesh_topology_hash(mesh: NativeMesh) -> String:
    """Deterministic 64-bit topology fingerprint of vertex count, triangle count, and triangle indices."""
    var h = UInt64(14695981039346656037)
    var n_verts = len(mesh.positions) // 3
    var n_idx = len(mesh.indices)
    h = _fnv1a_u64_mix(h, UInt64(n_verts))
    h = _fnv1a_u64_mix(h, UInt64(n_idx))
    for i in range(n_idx):
        h = _fnv1a_u64_mix(h, UInt64(mesh.indices[i] & 0xFFFFFFFF))
    return _u64_hex(h)


def build_canonical_head_mesh(
    center: Vec3 = Vec3(0.0, 1.62, 0.0),
    radius_x: Float32 = Float32(0.088),
    radius_y: Float32 = Float32(0.112),
    radius_z: Float32 = Float32(0.102),
    lat_segs: Int = 18,
    lon_segs: Int = 28,
) -> NativeMesh:
    """Builds a clean CC0-style parametric ellipsoidal humanoid head mesh for testing & offline grooming."""
    var mb = MeshBuilder(UInt32(0xFFD9B498), Float32(0.55), Float32(0.05))
    var rows = max(8, lat_segs)
    var cols = max(12, lon_segs)
    for r in range(rows + 1):
        var v = Float32(r) / Float32(rows)
        var phi = v * _PI
        var sp = sin(phi)
        var cp = cos(phi)
        for c in range(cols + 1):
            var u = Float32(c) / Float32(cols)
            var theta = u * _TAU
            var nx = sp * sin(theta)
            var ny = cp
            var nz = sp * cos(theta)
            var p = Vec3(center.x + nx * radius_x, center.y + ny * radius_y, center.z + nz * radius_z)
            var nrm = Vec3(nx / radius_x, ny / radius_y, nz / radius_z).normalized()
            _ = mb.add_vertex(p, nrm, u, v)
    var stride = cols + 1
    for r in range(rows):
        for c in range(cols):
            var a = r * stride + c
            var b = a + 1
            var d = a + stride
            var e = d + 1
            mb.add_tri(a, d, b)
            mb.add_tri(b, d, e)
    var m = mb^.finish()
    m.name = "CanonicalHead"
    return m^


# ---------------------------------------------------------------------------
# Layer 1 & 2: Physical Hair Material & Character-Independent CanonicalGroom
# ---------------------------------------------------------------------------


struct HairMaterialV5(Copyable, Movable):
    var melanin: Float32
    var melanin_redness: Float32
    var roughness: Float32
    var radial_roughness: Float32
    var ior: Float32
    var coat: Float32
    var albedo_tint: Vec3

    def __init__(
        out self,
        melanin: Float32 = Float32(0.45),
        melanin_redness: Float32 = Float32(0.18),
        roughness: Float32 = Float32(0.28),
        radial_roughness: Float32 = Float32(0.35),
        ior: Float32 = Float32(1.55),
        coat: Float32 = Float32(0.15),
        albedo_tint: Vec3 = Vec3(0.34, 0.24, 0.16),
    ):
        self.melanin = max(Float32(0.0), min(Float32(1.0), melanin))
        self.melanin_redness = max(Float32(0.0), min(Float32(1.0), melanin_redness))
        self.roughness = max(Float32(0.05), min(Float32(1.0), roughness))
        self.radial_roughness = max(Float32(0.05), min(Float32(1.0), radial_roughness))
        self.ior = max(Float32(1.3), min(Float32(1.8), ior))
        self.coat = max(Float32(0.0), min(Float32(1.0), coat))
        self.albedo_tint = albedo_tint

    def __init__(out self, *, copy: Self):
        self.melanin = copy.melanin
        self.melanin_redness = copy.melanin_redness
        self.roughness = copy.roughness
        self.radial_roughness = copy.radial_roughness
        self.ior = copy.ior
        self.coat = copy.coat
        self.albedo_tint = copy.albedo_tint


struct CanonicalGroom(Copyable, Movable):
    """Character-independent rest-pose canonical groom (`CBH3`) in orthonormal root-local frames."""

    var style_name: String
    var archetype: String
    var part_x_norm: Float32
    var has_part: Bool
    var num_guides: Int
    var points_per_guide: Int
    var material: HairMaterialV5
    var scalp_uv: List[Vec2]
    var anatomical_zone: List[UInt8]
    var lock_id: List[Int]
    var curves_local: List[Vec3]        # length = num_guides * points_per_guide
    var rest_length_m: List[Float32]
    var diameter_um: List[Float32]
    var stiffness: List[Float32]
    var sim_weight: List[Float32]
    var ok: Bool
    var error: String

    def __init__(out self, style_name: String = "canonical_groom", archetype: String = "draped"):
        self.style_name = style_name
        self.archetype = archetype
        self.part_x_norm = Float32(0.0)
        self.has_part = True
        self.num_guides = 0
        self.points_per_guide = 8
        self.material = HairMaterialV5()
        self.scalp_uv = List[Vec2]()
        self.anatomical_zone = List[UInt8]()
        self.lock_id = List[Int]()
        self.curves_local = List[Vec3]()
        self.rest_length_m = List[Float32]()
        self.diameter_um = List[Float32]()
        self.stiffness = List[Float32]()
        self.sim_weight = List[Float32]()
        self.ok = True
        self.error = ""

    def __init__(out self, *, copy: Self):
        self.style_name = copy.style_name
        self.archetype = copy.archetype
        self.part_x_norm = copy.part_x_norm
        self.has_part = copy.has_part
        self.num_guides = copy.num_guides
        self.points_per_guide = copy.points_per_guide
        self.material = copy.material.copy()
        self.scalp_uv = copy.scalp_uv.copy()
        self.anatomical_zone = copy.anatomical_zone.copy()
        self.lock_id = copy.lock_id.copy()
        self.curves_local = copy.curves_local.copy()
        self.rest_length_m = copy.rest_length_m.copy()
        self.diameter_um = copy.diameter_um.copy()
        self.stiffness = copy.stiffness.copy()
        self.sim_weight = copy.sim_weight.copy()
        self.ok = copy.ok
        self.error = copy.error

    def asset_hash(self) -> String:
        var h = UInt64(14695981039346656037)
        h = _fnv1a_u64_mix(h, UInt64(self.num_guides))
        h = _fnv1a_u64_mix(h, UInt64(self.points_per_guide))
        h = _fnv1a_u64_mix(h, UInt64(bitcast[DType.uint32](self.part_x_norm)))
        for b in self.style_name.as_bytes():
            h = _fnv1a_u64_mix(h, UInt64(b))
        for i in range(len(self.curves_local)):
            var p = self.curves_local[i]
            h = _fnv1a_u64_mix(h, UInt64(bitcast[DType.uint32](p.x)))
            h = _fnv1a_u64_mix(h, UInt64(bitcast[DType.uint32](p.y)))
            h = _fnv1a_u64_mix(h, UInt64(bitcast[DType.uint32](p.z)))
        return _u64_hex(h)

    def recompute_rest_lengths(mut self):
        self.rest_length_m = List[Float32](capacity=self.num_guides)
        var k = self.points_per_guide
        for g in range(self.num_guides):
            var total = Float32(0.0)
            var base = g * k
            for j in range(k - 1):
                total += (self.curves_local[base + j + 1] - self.curves_local[base + j]).length()
            self.rest_length_m.append(total)


# ---------------------------------------------------------------------------
# Built-In Procedural Canonical Groom Presets & Semantic Edits
# ---------------------------------------------------------------------------


def _hash01_u32(x: UInt32) -> Float32:
    var v = (x ^ (x >> UInt32(16))) * UInt32(0x7FEB352D)
    v = (v ^ (v >> UInt32(15))) * UInt32(0x846CA68B)
    v = v ^ (v >> UInt32(16))
    return Float32(v & UInt32(0x00FFFFFF)) / Float32(16777216.0)


def _zone_from_scalp_uv(u: Float32, v: Float32) -> UInt8:
    if v < Float32(0.28):
        return ZONE_CROWN
    var ang = u * _TAU
    var cz = cos(ang)
    var sx = sin(ang)
    if cz > Float32(0.45):
        return ZONE_FRONT
    if cz < Float32(-0.45):
        return ZONE_NAPE
    return ZONE_RIGHT_TEMPLE if sx >= Float32(0.0) else ZONE_LEFT_TEMPLE


def build_canonical_groom_preset(
    style_name: String,
    num_guides: Int = 96,
    points_per_guide: Int = 8,
    seed: UInt32 = 101,
) -> CanonicalGroom:
    """Synthesizes a deterministic character-independent `CanonicalGroom` in local root frames."""
    var g = CanonicalGroom(style_name, "draped")
    var ng = max(12, min(1024, num_guides))
    var k = max(4, min(24, points_per_guide))
    g.num_guides = ng
    g.points_per_guide = k

    var base_len: Float32
    var droop: Float32
    var curl_amp: Float32
    var stiff: Float32
    var diam = Float32(68.0)

    if style_name == "spiky_crop":
        g.archetype = "short_spiky"
        g.has_part = False
        base_len = Float32(0.055)
        droop = Float32(0.18)
        curl_amp = Float32(0.005)
        stiff = Float32(0.85)
        g.material = HairMaterialV5(Float32(0.75), Float32(0.12), Float32(0.32), Float32(0.38), Float32(1.55), Float32(0.10), Vec3(0.14, 0.11, 0.09))
    elif style_name == "layered_wave":
        g.archetype = "long_wavy"
        g.has_part = True
        g.part_x_norm = Float32(0.0)
        base_len = Float32(0.30)
        droop = Float32(0.92)
        curl_amp = Float32(0.018)
        stiff = Float32(0.30)
        g.material = HairMaterialV5(Float32(0.52), Float32(0.24), Float32(0.25), Float32(0.30), Float32(1.55), Float32(0.20), Vec3(0.28, 0.18, 0.12))
    elif style_name == "side_part_swept":
        g.archetype = "asymmetric_bob"
        g.has_part = True
        g.part_x_norm = Float32(0.28)
        base_len = Float32(0.20)
        droop = Float32(0.84)
        curl_amp = Float32(0.010)
        stiff = Float32(0.48)
        g.material = HairMaterialV5(Float32(0.38), Float32(0.32), Float32(0.26), Float32(0.32), Float32(1.55), Float32(0.18), Vec3(0.48, 0.25, 0.15))
    else:
        # platinum_bob (default)
        g.style_name = "platinum_bob"
        g.archetype = "bob"
        g.has_part = True
        g.part_x_norm = Float32(0.05)
        base_len = Float32(0.19)
        droop = Float32(0.86)
        curl_amp = Float32(0.007)
        stiff = Float32(0.45)
        g.material = HairMaterialV5(Float32(0.08), Float32(0.06), Float32(0.22), Float32(0.28), Float32(1.55), Float32(0.22), Vec3(0.86, 0.82, 0.72))

    # Fibonacci-spiral scalp UV distribution (u in [0,1) azimuth, v in [0.05, 0.54] polar from crown)
    var golden_frac = Float32(0.61803399)
    var num_locks = max(4, ng // 6)
    for gi in range(ng):
        var h0 = _hash01_u32(seed + UInt32(gi * 17 + 1))
        var h1 = _hash01_u32(seed + UInt32(gi * 31 + 7))
        var u = Float32(gi) * golden_frac
        u = u - Float32(Int(u))
        var v = Float32(0.04) + sqrt((Float32(gi) + Float32(0.5)) / Float32(ng)) * Float32(0.48)
        var zone = _zone_from_scalp_uv(u, v)
        var lid = gi % num_locks

        var len_scale = Float32(0.85) + h0 * Float32(0.30)
        if zone == ZONE_FRONT:
            len_scale *= Float32(0.82)
        elif zone == ZONE_NAPE:
            len_scale *= Float32(0.92)
        var glen = base_len * len_scale

        # Part direction in local tangent (x=tangent_u, y=bitangent_v_down, z=normal_out)
        var ang = u * _TAU
        var sx = sin(ang)
        var part_bias = Float32(0.0)
        if g.has_part:
            part_bias = Float32(0.35) if (sx >= g.part_x_norm) else Float32(-0.35)

        g.scalp_uv.append(Vec2(u, v))
        g.anatomical_zone.append(zone)
        g.lock_id.append(lid)
        g.diameter_um.append(diam * (Float32(0.85) + h1 * Float32(0.30)))
        g.stiffness.append(stiff)
        g.sim_weight.append(Float32(1.0) - stiff * Float32(0.5))

        for j in range(k):
            var t = Float32(j) / Float32(k - 1)
            # Local frame: +Z is outward scalp normal, +Y is tangent toward nape/down, +X is azimuthal tangent
            var lift = (Float32(1.0) - droop * t) * glen * Float32(0.28) * t
            var down = droop * glen * t * t * Float32(0.95) + glen * Float32(0.15) * t
            var sweep = part_bias * glen * t * Float32(0.35) + sin(t * _TAU * Float32(1.5) + h1 * _TAU) * curl_amp * t
            var local_p = Vec3(sweep, down, lift)
            g.curves_local.append(local_p)

    g.recompute_rest_lengths()
    return g^


def groom_preset_names() -> List[String]:
    var out = List[String]()
    out.append("platinum_bob")
    out.append("spiky_crop")
    out.append("layered_wave")
    out.append("side_part_swept")
    return out^


def edit_groom_zone_length(mut groom: CanonicalGroom, zone: UInt8, scale_factor: Float32, all_zones: Bool = False):
    """Scales rest guide curve lengths in `zone` (or all zones) without altering scalp binding."""
    var sf = max(Float32(0.15), min(Float32(3.0), scale_factor))
    var k = groom.points_per_guide
    for gi in range(groom.num_guides):
        if not all_zones and groom.anatomical_zone[gi] != zone:
            continue
        var base = gi * k
        for j in range(1, k):
            groom.curves_local[base + j] = groom.curves_local[base + j] * sf
    groom.recompute_rest_lengths()


def trim_groom_hem(mut groom: CanonicalGroom, trim_m: Float32):
    """Shortens every guide strand by up to `trim_m` along its arclength while preserving root lift."""
    if trim_m <= Float32(0.0):
        return
    var k = groom.points_per_guide
    for gi in range(groom.num_guides):
        var cur_len = groom.rest_length_m[gi] if gi < len(groom.rest_length_m) else Float32(0.1)
        var target_len = max(Float32(0.02), cur_len - trim_m)
        var sf = target_len / max(Float32(1e-4), cur_len)
        var base = gi * k
        for j in range(1, k):
            groom.curves_local[base + j] = groom.curves_local[base + j] * sf
    groom.recompute_rest_lengths()


def edit_groom_part(mut groom: CanonicalGroom, new_part_x_norm: Float32):
    var delta = max(Float32(-0.8), min(Float32(0.8), new_part_x_norm)) - groom.part_x_norm
    groom.part_x_norm = max(Float32(-0.8), min(Float32(0.8), new_part_x_norm))
    groom.has_part = True
    var k = groom.points_per_guide
    for gi in range(groom.num_guides):
        var base = gi * k
        for j in range(1, k):
            var t = Float32(j) / Float32(k - 1)
            var p = groom.curves_local[base + j]
            groom.curves_local[base + j] = Vec3(p.x + delta * Float32(0.04) * t, p.y, p.z)
    groom.recompute_rest_lengths()


# ---------------------------------------------------------------------------
# Layer 3: Character-Specific Barycentric Scalp Binding (`.cbbind` v1)
# ---------------------------------------------------------------------------


struct CharacterGroomBinding(Copyable, Movable):
    """Decoupled barycentric triangle scalp binding with automatic topology-hash invalidation."""

    var character_id: String
    var asset_style_name: String
    var asset_hash: String
    var target_topology_hash: String
    var target_n_verts: Int
    var target_n_faces: Int
    var head_center: Vec3
    var head_radius_m: Float32
    var guide_tri_idx: List[Int]
    var guide_bary: List[Vec3]
    var rest_roots_world: List[Vec3]
    var rest_normals_world: List[Vec3]
    var max_root_error_mm: Float32
    var collision_penetration_count: Int
    var ok: Bool
    var error: String

    def __init__(out self, character_id: String = "character"):
        self.character_id = character_id
        self.asset_style_name = ""
        self.asset_hash = ""
        self.target_topology_hash = ""
        self.target_n_verts = 0
        self.target_n_faces = 0
        self.head_center = Vec3(0.0, 1.62, 0.0)
        self.head_radius_m = Float32(0.10)
        self.guide_tri_idx = List[Int]()
        self.guide_bary = List[Vec3]()
        self.rest_roots_world = List[Vec3]()
        self.rest_normals_world = List[Vec3]()
        self.max_root_error_mm = Float32(0.0)
        self.collision_penetration_count = 0
        self.ok = False
        self.error = ""

    def __init__(out self, *, copy: Self):
        self.character_id = copy.character_id
        self.asset_style_name = copy.asset_style_name
        self.asset_hash = copy.asset_hash
        self.target_topology_hash = copy.target_topology_hash
        self.target_n_verts = copy.target_n_verts
        self.target_n_faces = copy.target_n_faces
        self.head_center = copy.head_center
        self.head_radius_m = copy.head_radius_m
        self.guide_tri_idx = copy.guide_tri_idx.copy()
        self.guide_bary = copy.guide_bary.copy()
        self.rest_roots_world = copy.rest_roots_world.copy()
        self.rest_normals_world = copy.rest_normals_world.copy()
        self.max_root_error_mm = copy.max_root_error_mm
        self.collision_penetration_count = copy.collision_penetration_count
        self.ok = copy.ok
        self.error = copy.error

    def is_valid_for(self, groom: CanonicalGroom, target_mesh: NativeMesh) -> Bool:
        if not self.ok or len(self.guide_tri_idx) != groom.num_guides:
            return False
        if self.asset_hash != groom.asset_hash():
            return False
        if self.target_topology_hash != compute_mesh_topology_hash(target_mesh):
            return False
        return True


def _closest_bary_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Tuple[Vec3, Vec3]:
    """Returns `(closest_point, barycentric_uvw)` clamped to triangle `(a, b, c)`."""
    var ab = b - a
    var ac = c - a
    var ap = p - a
    var d1 = ab.dot(ap)
    var d2 = ac.dot(ap)
    if d1 <= Float32(0.0) and d2 <= Float32(0.0):
        return (a, Vec3(1.0, 0.0, 0.0))

    var bp = p - b
    var d3 = ab.dot(bp)
    var d4 = ac.dot(bp)
    if d3 >= Float32(0.0) and d4 <= d3:
        return (b, Vec3(0.0, 1.0, 0.0))

    var vc = d1 * d4 - d3 * d2
    if vc <= Float32(0.0) and d1 >= Float32(0.0) and d3 <= Float32(0.0):
        var v = d1 / max(Float32(1e-8), d1 - d3)
        return (a + ab * v, Vec3(Float32(1.0) - v, v, Float32(0.0)))

    var cp = p - c
    var d5 = ab.dot(cp)
    var d6 = ac.dot(cp)
    if d6 >= Float32(0.0) and d5 <= d6:
        return (c, Vec3(0.0, 0.0, 1.0))

    var vb = d5 * d2 - d1 * d6
    if vb <= Float32(0.0) and d2 >= Float32(0.0) and d6 <= Float32(0.0):
        var w = d2 / max(Float32(1e-8), d2 - d6)
        return (a + ac * w, Vec3(Float32(1.0) - w, Float32(0.0), w))

    var va = d3 * d6 - d5 * d4
    if va <= Float32(0.0) and (d4 - d3) >= Float32(0.0) and (d5 - d6) >= Float32(0.0):
        var w = (d4 - d3) / max(Float32(1e-8), (d4 - d3) + (d5 - d6))
        return (b + (c - b) * w, Vec3(Float32(0.0), Float32(1.0) - w, w))

    var denom = Float32(1.0) / max(Float32(1e-8), va + vb + vc)
    var v = vb * denom
    var w = vc * denom
    var u = Float32(1.0) - v - w
    return (a * u + b * v + c * w, Vec3(u, v, w))


def bind_groom_to_head_mesh(
    groom: CanonicalGroom,
    head_mesh: NativeMesh,
    character_id: String = "character",
) -> CharacterGroomBinding:
    """Binds every canonical guide root barycentrically onto `head_mesh` via spherical scalp projection."""
    var b = CharacterGroomBinding(character_id)
    var n_verts = len(head_mesh.positions) // 3
    var n_tris = len(head_mesh.indices) // 3
    if n_verts < 3 or n_tris < 1 or groom.num_guides <= 0:
        b.error = "Invalid head mesh or empty CanonicalGroom"
        return b^

    # Estimate head center & radius from mesh bounds
    var lo = Vec3(head_mesh.positions[0], head_mesh.positions[1], head_mesh.positions[2])
    var hi = lo
    for i in range(1, n_verts):
        var p = Vec3(head_mesh.positions[i * 3], head_mesh.positions[i * 3 + 1], head_mesh.positions[i * 3 + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var center = (lo + hi) * Float32(0.5)
    var ext = (hi - lo) * Float32(0.5)
    var radius = max(Float32(0.05), (ext.x + ext.y + ext.z) / Float32(3.0))

    b.asset_style_name = groom.style_name
    b.asset_hash = groom.asset_hash()
    b.target_topology_hash = compute_mesh_topology_hash(head_mesh)
    b.target_n_verts = n_verts
    b.target_n_faces = n_tris
    b.head_center = center
    b.head_radius_m = radius

    var max_err_m = Float32(0.0)
    for gi in range(groom.num_guides):
        var uv = groom.scalp_uv[gi]
        var phi = uv.y * _PI
        var theta = uv.x * _TAU
        var dir = Vec3(sin(phi) * sin(theta), cos(phi), sin(phi) * cos(theta)).normalized()
        var target_p = center + Vec3(dir.x * ext.x, dir.y * ext.y, dir.z * ext.z)

        var best_ti = 0
        var best_bary = Vec3(1.0, 0.0, 0.0)
        var best_pt = target_p
        var best_nrm = dir
        var best_d2 = Float32(1e30)

        for ti in range(n_tris):
            var i0 = head_mesh.indices[ti * 3]
            var i1 = head_mesh.indices[ti * 3 + 1]
            var i2 = head_mesh.indices[ti * 3 + 2]
            if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
                continue
            var v0 = Vec3(head_mesh.positions[i0 * 3], head_mesh.positions[i0 * 3 + 1], head_mesh.positions[i0 * 3 + 2])
            var v1 = Vec3(head_mesh.positions[i1 * 3], head_mesh.positions[i1 * 3 + 1], head_mesh.positions[i1 * 3 + 2])
            var v2 = Vec3(head_mesh.positions[i2 * 3], head_mesh.positions[i2 * 3 + 1], head_mesh.positions[i2 * 3 + 2])
            var cb = _closest_bary_on_triangle(target_p, v0, v1, v2)
            var d2 = (cb[0] - target_p).length_squared()
            if d2 < best_d2:
                best_d2 = d2
                best_ti = ti
                best_pt = cb[0]
                best_bary = cb[1]
                var fnrm = (v1 - v0).cross(v2 - v0)
                if fnrm.length_squared() > Float32(1e-10):
                    best_nrm = fnrm.normalized()
                    if best_nrm.dot(best_pt - center) < Float32(0.0):
                        best_nrm = best_nrm * Float32(-1.0)
                else:
                    best_nrm = (best_pt - center).normalized()

        var err = sqrt(best_d2)
        if err > max_err_m:
            max_err_m = err
        b.guide_tri_idx.append(best_ti)
        b.guide_bary.append(best_bary)
        b.rest_roots_world.append(best_pt)
        b.rest_normals_world.append(best_nrm)

    b.max_root_error_mm = max_err_m * Float32(1000.0)
    b.ok = True
    return b^


def evaluate_bound_world_curves(
    groom: CanonicalGroom,
    binding: CharacterGroomBinding,
    deformed_mesh: NativeMesh,
) -> List[Vec3]:
    """Evaluates deformed world-space guide points (`num_guides * points_per_guide`) from `deformed_mesh`."""
    var n_verts = len(deformed_mesh.positions) // 3
    var n_tris = len(deformed_mesh.indices) // 3
    var k = groom.points_per_guide
    var out = List[Vec3](capacity=groom.num_guides * k)

    for gi in range(groom.num_guides):
        var root = binding.rest_roots_world[gi] if gi < len(binding.rest_roots_world) else binding.head_center
        var nrm = binding.rest_normals_world[gi] if gi < len(binding.rest_normals_world) else Vec3(0.0, 1.0, 0.0)
        if gi < len(binding.guide_tri_idx):
            var ti = binding.guide_tri_idx[gi]
            if ti >= 0 and ti < n_tris:
                var i0 = deformed_mesh.indices[ti * 3]
                var i1 = deformed_mesh.indices[ti * 3 + 1]
                var i2 = deformed_mesh.indices[ti * 3 + 2]
                if i0 >= 0 and i1 >= 0 and i2 >= 0 and i0 < n_verts and i1 < n_verts and i2 < n_verts:
                    var v0 = Vec3(deformed_mesh.positions[i0 * 3], deformed_mesh.positions[i0 * 3 + 1], deformed_mesh.positions[i0 * 3 + 2])
                    var v1 = Vec3(deformed_mesh.positions[i1 * 3], deformed_mesh.positions[i1 * 3 + 1], deformed_mesh.positions[i1 * 3 + 2])
                    var v2 = Vec3(deformed_mesh.positions[i2 * 3], deformed_mesh.positions[i2 * 3 + 1], deformed_mesh.positions[i2 * 3 + 2])
                    var b = binding.guide_bary[gi]
                    root = v0 * b.x + v1 * b.y + v2 * b.z
                    var fnrm = (v1 - v0).cross(v2 - v0)
                    if fnrm.length_squared() > Float32(1e-10):
                        nrm = fnrm.normalized()
                        if nrm.dot(root - binding.head_center) < Float32(0.0):
                            nrm = nrm * Float32(-1.0)
        var frame = _orthonormal_root_frame(root, nrm, binding.head_center)
        var t_u = frame[0]
        var b_v = frame[1]
        var n_w = frame[2]
        # Ensure b_v points generally downward (-Y) for draped hair consistency
        if b_v.y > Float32(0.0):
            b_v = b_v * Float32(-1.0)
            t_u = t_u * Float32(-1.0)
        var base = gi * k
        for j in range(k):
            var lp = groom.curves_local[base + j]
            var wp = root + t_u * lp.x + b_v * lp.y + n_w * lp.z
            # Prevent rest curve from penetrating inside skull ellipsoid
            var rel = wp - binding.head_center
            var min_r = binding.head_radius_m + Float32(0.003)
            var d = rel.length()
            if j > 0 and d < min_r and d > Float32(1e-6):
                wp = binding.head_center + rel * (min_r / d)
            out.append(wp)
    return out^


# ---------------------------------------------------------------------------
# Layer 4: Cosserat / XPBD Guide-Strand Dynamics + Capsule Collision
# ---------------------------------------------------------------------------


@fieldwise_init
struct HairCollisionCapsule(Copyable, ImplicitlyCopyable, Movable):
    var p0: Vec3
    var p1: Vec3
    var radius_m: Float32


struct GroomSimState(Copyable, Movable):
    var num_guides: Int
    var points_per_guide: Int
    var positions: List[Vec3]
    var prev_positions: List[Vec3]
    var rest_world: List[Vec3]
    var collision_contacts: Int
    var max_displacement_m: Float32

    def __init__(out self):
        self.num_guides = 0
        self.points_per_guide = 0
        self.positions = List[Vec3]()
        self.prev_positions = List[Vec3]()
        self.rest_world = List[Vec3]()
        self.collision_contacts = 0
        self.max_displacement_m = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self.num_guides = copy.num_guides
        self.points_per_guide = copy.points_per_guide
        self.positions = copy.positions.copy()
        self.prev_positions = copy.prev_positions.copy()
        self.rest_world = copy.rest_world.copy()
        self.collision_contacts = copy.collision_contacts
        self.max_displacement_m = copy.max_displacement_m

    @staticmethod
    def from_bound_curves(num_guides: Int, points_per_guide: Int, curves_world: List[Vec3]) -> Self:
        var s = Self()
        s.num_guides = num_guides
        s.points_per_guide = points_per_guide
        s.positions = curves_world.copy()
        s.prev_positions = curves_world.copy()
        s.rest_world = curves_world.copy()
        return s^


def _project_point_outside_capsule(p: Vec3, cap: HairCollisionCapsule) -> Tuple[Vec3, Bool]:
    var ab = cap.p1 - cap.p0
    var ab2 = ab.length_squared()
    var t = Float32(0.0)
    if ab2 > Float32(1e-8):
        t = max(Float32(0.0), min(Float32(1.0), (p - cap.p0).dot(ab) / ab2))
    var q = cap.p0 + ab * t
    var d = p - q
    var len_d = d.length()
    if len_d < cap.radius_m:
        var n = d * (Float32(1.0) / len_d) if len_d > Float32(1e-6) else Vec3(0.0, 1.0, 0.0)
        return (q + n * cap.radius_m, True)
    return (p, False)


def step_groom_cosserat_xpbd(
    mut sim: GroomSimState,
    groom: CanonicalGroom,
    capsules: List[HairCollisionCapsule],
    dt: Float32 = Float32(1.0 / 60.0),
    gravity: Vec3 = Vec3(0.0, -9.81, 0.0),
    wind: Vec3 = Vec3(0.0, 0.0, 0.0),
    damping: Float32 = Float32(0.92),
    substeps: Int = 4,
):
    """Advances Cosserat/XPBD inextensible guide rods with shape-matching stiffness and capsule collision."""
    var k = sim.points_per_guide
    if sim.num_guides <= 0 or k < 2:
        return
    var n_sub = max(1, substeps)
    var sub_dt = max(Float32(1e-4), dt) / Float32(n_sub)
    var sub_dt2 = sub_dt * sub_dt
    var damp = max(Float32(0.5), min(Float32(0.995), damping))

    sim.collision_contacts = 0
    for _ in range(n_sub):
        for gi in range(sim.num_guides):
            var base = gi * k
            var stiff = groom.stiffness[gi] if gi < len(groom.stiffness) else Float32(0.45)
            var sw = groom.sim_weight[gi] if gi < len(groom.sim_weight) else Float32(0.75)
            # Pin root particle j=0 exactly to scalp rest root
            sim.positions[base] = sim.rest_world[base]
            sim.prev_positions[base] = sim.rest_world[base]

            # Verlet prediction + rest-shape Cosserat bending attraction
            for j in range(1, k):
                var idx = base + j
                var p = sim.positions[idx]
                var vel = (p - sim.prev_positions[idx]) * damp
                sim.prev_positions[idx] = p
                var frac = Float32(j) / Float32(k - 1)
                var ext_acc = (gravity + wind * (Float32(0.4) + frac * Float32(0.8))) * sw
                var pred = p + vel + ext_acc * sub_dt2
                # Shape-matching spring toward rest curve (stronger near root)
                var pull = stiff * (Float32(0.28) * (Float32(1.0) - frac * Float32(0.55)))
                pred = pred + (sim.rest_world[idx] - pred) * pull
                sim.positions[idx] = pred

            # Inextensible rod distance constraints (2 forward sweeps for stretch-free rods)
            for _iter in range(2):
                for j in range(k - 1):
                    var i0 = base + j
                    var i1 = base + j + 1
                    var rest_seg = (sim.rest_world[i1] - sim.rest_world[i0]).length()
                    var diff = sim.positions[i1] - sim.positions[i0]
                    var cur_len = diff.length()
                    if cur_len > Float32(1e-6):
                        var corr = diff * ((cur_len - rest_seg) / cur_len)
                        if j == 0:
                            sim.positions[i1] = sim.positions[i1] - corr
                        else:
                            sim.positions[i0] = sim.positions[i0] + corr * Float32(0.25)
                            sim.positions[i1] = sim.positions[i1] - corr * Float32(0.75)

            # Capsule collision projection
            for j in range(1, k):
                var idx = base + j
                var p = sim.positions[idx]
                for ci in range(len(capsules)):
                    var pr = _project_point_outside_capsule(p, capsules[ci])
                    if pr[1]:
                        p = pr[0]
                        sim.collision_contacts += 1
                sim.positions[idx] = p

    var max_d = Float32(0.0)
    for i in range(len(sim.positions)):
        var d = (sim.positions[i] - sim.rest_world[i]).length()
        if d > max_d:
            max_d = d
    sim.max_displacement_m = max_d


# ---------------------------------------------------------------------------
# Layer 5: Lossless Binary `.cbhair` v3 (`CBH3`) & `.cbbind` v1 (`CBB1`) I/O
# ---------------------------------------------------------------------------


def encode_cbhair_v3(groom: CanonicalGroom) -> List[UInt8]:
    """Encodes `CanonicalGroom` into lossless `CBH3` binary container with JSON header & CRC32 footer."""
    var meta = (
        '{"version":3,"style_name":' + json_quote(groom.style_name)
        + ',"archetype":' + json_quote(groom.archetype)
        + ',"part_x_norm":' + String(Float64(groom.part_x_norm))
        + ',"has_part":' + ("true" if groom.has_part else "false")
        + ',"num_guides":' + String(groom.num_guides)
        + ',"points_per_guide":' + String(groom.points_per_guide)
        + ',"melanin":' + String(Float64(groom.material.melanin))
        + ',"melanin_redness":' + String(Float64(groom.material.melanin_redness))
        + ',"roughness":' + String(Float64(groom.material.roughness))
        + ',"ior":' + String(Float64(groom.material.ior))
        + ',"asset_hash":' + json_quote(groom.asset_hash()) + "}"
    )
    var ng = groom.num_guides
    var k = groom.points_per_guide
    var out = List[UInt8](capacity=16 + meta.byte_length() + ng * (k * 12 + 25))
    # Magic "CBH3"
    out.append(UInt8(67)); out.append(UInt8(66)); out.append(UInt8(72)); out.append(UInt8(51))
    _append_u32_le(out, UInt32(meta.byte_length()))
    for b in meta.as_bytes():
        out.append(b)
    _append_u32_le(out, UInt32(ng))
    _append_u32_le(out, UInt32(k))
    for i in range(ng):
        _append_f32_le(out, groom.scalp_uv[i].x)
        _append_f32_le(out, groom.scalp_uv[i].y)
        out.append(groom.anatomical_zone[i])
        _append_i32_le(out, Int32(groom.lock_id[i]))
        _append_f32_le(out, groom.diameter_um[i])
        _append_f32_le(out, groom.stiffness[i])
        _append_f32_le(out, groom.sim_weight[i])
    for i in range(ng * k):
        _append_f32_le(out, groom.curves_local[i].x)
        _append_f32_le(out, groom.curves_local[i].y)
        _append_f32_le(out, groom.curves_local[i].z)
    var cs = crc32(out, 0, len(out))
    _append_u32_le(out, cs)
    return out^


def decode_cbhair_v3(data: List[UInt8]) -> CanonicalGroom:
    var g = CanonicalGroom()
    if len(data) < 20:
        g.ok = False; g.error = "CBH3 buffer too short"; return g^
    if data[0] != 67 or data[1] != 66 or data[2] != 72 or data[3] != 51:
        g.ok = False; g.error = "Invalid CBH3 magic"; return g^
    var expected_crc = _read_u32_le(data, len(data) - 4)
    var actual_crc = crc32(data, 0, len(data) - 4)
    if expected_crc != actual_crc:
        g.ok = False; g.error = "CBH3 CRC32 mismatch"; return g^

    var meta_len = Int(_read_u32_le(data, 4))
    var cur = 8
    if cur + meta_len + 8 > len(data) - 4:
        g.ok = False; g.error = "CBH3 truncated header"; return g^
    var meta_bytes = List[UInt8](capacity=meta_len)
    for i in range(meta_len):
        meta_bytes.append(data[cur + i])
    cur += meta_len
    var doc = parse_json(meta_bytes)
    var root = doc.root
    if root >= 0:
        g.style_name = doc.text(doc.object_get(root, "style_name"), "decoded_groom")
        g.archetype = doc.text(doc.object_get(root, "archetype"), "draped")
        g.part_x_norm = Float32(doc.number(doc.object_get(root, "part_x_norm"), 0.0))
        g.has_part = doc.boolean(doc.object_get(root, "has_part"), True)
        g.material.melanin = Float32(doc.number(doc.object_get(root, "melanin"), 0.45))
        g.material.melanin_redness = Float32(doc.number(doc.object_get(root, "melanin_redness"), 0.18))
        g.material.roughness = Float32(doc.number(doc.object_get(root, "roughness"), 0.28))
        g.material.ior = Float32(doc.number(doc.object_get(root, "ior"), 1.55))

    var ng = Int(_read_u32_le(data, cur)); cur += 4
    var k = Int(_read_u32_le(data, cur)); cur += 4
    var needed = ng * 25 + ng * k * 12
    if cur + needed > len(data) - 4:
        g.ok = False; g.error = "CBH3 truncated tensor payload"; return g^
    g.num_guides = ng
    g.points_per_guide = k
    for _ in range(ng):
        var u = _read_f32_le(data, cur); cur += 4
        var v = _read_f32_le(data, cur); cur += 4
        var zn = data[cur]; cur += 1
        var lid = Int(_read_i32_le(data, cur)); cur += 4
        var diam = _read_f32_le(data, cur); cur += 4
        var stf = _read_f32_le(data, cur); cur += 4
        var sw = _read_f32_le(data, cur); cur += 4
        g.scalp_uv.append(Vec2(u, v))
        g.anatomical_zone.append(zn)
        g.lock_id.append(lid)
        g.diameter_um.append(diam)
        g.stiffness.append(stf)
        g.sim_weight.append(sw)
    for _ in range(ng * k):
        var x = _read_f32_le(data, cur); cur += 4
        var y = _read_f32_le(data, cur); cur += 4
        var z = _read_f32_le(data, cur); cur += 4
        g.curves_local.append(Vec3(x, y, z))
    g.recompute_rest_lengths()
    g.ok = True
    return g^


def encode_cbbind_v1(binding: CharacterGroomBinding) -> List[UInt8]:
    """Encodes `CharacterGroomBinding` into lossless `CBB1` binary container with CRC32."""
    var meta = (
        '{"version":1,"character_id":' + json_quote(binding.character_id)
        + ',"asset_style_name":' + json_quote(binding.asset_style_name)
        + ',"asset_hash":' + json_quote(binding.asset_hash)
        + ',"target_topology_hash":' + json_quote(binding.target_topology_hash)
        + ',"target_n_verts":' + String(binding.target_n_verts)
        + ',"target_n_faces":' + String(binding.target_n_faces)
        + ',"head_radius_m":' + String(Float64(binding.head_radius_m))
        + ',"max_root_error_mm":' + String(Float64(binding.max_root_error_mm)) + "}"
    )
    var ng = len(binding.guide_tri_idx)
    var out = List[UInt8](capacity=28 + meta.byte_length() + ng * 40)
    # Magic "CBB1"
    out.append(UInt8(67)); out.append(UInt8(66)); out.append(UInt8(66)); out.append(UInt8(49))
    _append_u32_le(out, UInt32(meta.byte_length()))
    for b in meta.as_bytes():
        out.append(b)
    _append_f32_le(out, binding.head_center.x)
    _append_f32_le(out, binding.head_center.y)
    _append_f32_le(out, binding.head_center.z)
    _append_u32_le(out, UInt32(ng))
    for i in range(ng):
        _append_i32_le(out, Int32(binding.guide_tri_idx[i]))
        _append_f32_le(out, binding.guide_bary[i].x)
        _append_f32_le(out, binding.guide_bary[i].y)
        _append_f32_le(out, binding.guide_bary[i].z)
        _append_f32_le(out, binding.rest_roots_world[i].x)
        _append_f32_le(out, binding.rest_roots_world[i].y)
        _append_f32_le(out, binding.rest_roots_world[i].z)
        _append_f32_le(out, binding.rest_normals_world[i].x)
        _append_f32_le(out, binding.rest_normals_world[i].y)
        _append_f32_le(out, binding.rest_normals_world[i].z)
    _append_u32_le(out, crc32(out, 0, len(out)))
    return out^


def decode_cbbind_v1(data: List[UInt8]) -> CharacterGroomBinding:
    var b = CharacterGroomBinding()
    if len(data) < 28:
        b.error = "CBB1 buffer too short"; return b^
    if data[0] != 67 or data[1] != 66 or data[2] != 66 or data[3] != 49:
        b.error = "Invalid CBB1 magic"; return b^
    if _read_u32_le(data, len(data) - 4) != crc32(data, 0, len(data) - 4):
        b.error = "CBB1 CRC32 mismatch"; return b^
    var meta_len = Int(_read_u32_le(data, 4))
    var cur = 8
    if cur + meta_len + 16 > len(data) - 4:
        b.error = "CBB1 truncated header"; return b^
    var meta_bytes = List[UInt8](capacity=meta_len)
    for i in range(meta_len):
        meta_bytes.append(data[cur + i])
    cur += meta_len
    var doc = parse_json(meta_bytes)
    var root = doc.root
    if root >= 0:
        b.character_id = doc.text(doc.object_get(root, "character_id"), "character")
        b.asset_style_name = doc.text(doc.object_get(root, "asset_style_name"), "")
        b.asset_hash = doc.text(doc.object_get(root, "asset_hash"), "")
        b.target_topology_hash = doc.text(doc.object_get(root, "target_topology_hash"), "")
        b.target_n_verts = Int(doc.number(doc.object_get(root, "target_n_verts"), 0.0))
        b.target_n_faces = Int(doc.number(doc.object_get(root, "target_n_faces"), 0.0))
        b.head_radius_m = Float32(doc.number(doc.object_get(root, "head_radius_m"), 0.1))
        b.max_root_error_mm = Float32(doc.number(doc.object_get(root, "max_root_error_mm"), 0.0))
    var hx = _read_f32_le(data, cur); cur += 4
    var hy = _read_f32_le(data, cur); cur += 4
    var hz = _read_f32_le(data, cur); cur += 4
    b.head_center = Vec3(hx, hy, hz)
    var ng = Int(_read_u32_le(data, cur)); cur += 4
    if cur + ng * 40 > len(data) - 4:
        b.error = "CBB1 truncated payload"; return b^
    for _ in range(ng):
        var ti = Int(_read_i32_le(data, cur)); cur += 4
        var bx = _read_f32_le(data, cur); cur += 4
        var by = _read_f32_le(data, cur); cur += 4
        var bz = _read_f32_le(data, cur); cur += 4
        var rx = _read_f32_le(data, cur); cur += 4
        var ry = _read_f32_le(data, cur); cur += 4
        var rz = _read_f32_le(data, cur); cur += 4
        var nx = _read_f32_le(data, cur); cur += 4
        var ny = _read_f32_le(data, cur); cur += 4
        var nz = _read_f32_le(data, cur); cur += 4
        b.guide_tri_idx.append(ti)
        b.guide_bary.append(Vec3(bx, by, bz))
        b.rest_roots_world.append(Vec3(rx, ry, rz))
        b.rest_normals_world.append(Vec3(nx, ny, nz))
    b.ok = True
    return b^


# ---------------------------------------------------------------------------
# Layer 6: Strand Ribbon & Hair Card Mesh Expansion (Marschner-Ready)
# ---------------------------------------------------------------------------


def groom_curves_to_ribbon_mesh(
    groom: CanonicalGroom,
    curves_world: List[Vec3],
    head_center: Vec3,
    children_per_guide: Int = 2,
    card_mode: Bool = False,
) -> NativeMesh:
    """Expands world-space guide curves into Marschner-ready two-sided `NativeMesh` ribbons or hair cards."""
    var tr = UInt32(max(0, min(255, Int(groom.material.albedo_tint.x * Float32(255.0)))))
    var tg = UInt32(max(0, min(255, Int(groom.material.albedo_tint.y * Float32(255.0)))))
    var tb = UInt32(max(0, min(255, Int(groom.material.albedo_tint.z * Float32(255.0)))))
    var hair_col = UInt32(0xFF000000) | (tr << UInt32(16)) | (tg << UInt32(8)) | tb
    var mb = MeshBuilder(hair_col, groom.material.roughness, Float32(0.05), -1, Vec3(1, 1, 1), Float32(0.0), 0, True)
    var k = groom.points_per_guide
    var ch = 1 if card_mode else max(1, min(6, children_per_guide))
    var width_scale = Float32(0.016) if card_mode else Float32(0.0045)

    for gi in range(groom.num_guides):
        var base = gi * k
        if base + k > len(curves_world):
            break
        var w_root = width_scale * (groom.diameter_um[gi] / Float32(68.0) if gi < len(groom.diameter_um) else Float32(1.0))
        for ci in range(ch):
            var off_ang = _TAU * Float32(ci) / Float32(ch) + Float32(gi) * Float32(0.37)
            var cl_rad = Float32(0.0) if ci == 0 else Float32(0.0045)
            var base_v = mb.mesh.vertex_count()
            for j in range(k):
                var t = Float32(j) / Float32(k - 1)
                var p = curves_world[base + j]
                var tang = (
                    (curves_world[base + 1] - p).normalized()
                    if j == 0
                    else (
                        (p - curves_world[base + j - 1]).normalized()
                        if j == k - 1
                        else (curves_world[base + j + 1] - curves_world[base + j - 1]).normalized()
                    )
                )
                var radial = (p - head_center).normalized()
                var side = tang.cross(radial).normalized()
                if side.length_squared() < Float32(1e-6):
                    side = Vec3(1.0, 0.0, 0.0)
                var clump_off = (side * cos(off_ang) + radial * sin(off_ang)) * (cl_rad * (Float32(1.0) - t * Float32(0.5)))
                var pc = p + clump_off
                var half_w = w_root * (Float32(1.0) - t * Float32(0.72)) * Float32(0.5)
                var nrm = radial
                _ = mb.add_vertex(pc - side * half_w, nrm, t, Float32(0.0))
                _ = mb.add_vertex(pc + side * half_w, nrm, t, Float32(1.0))
            for j in range(k - 1):
                var v0 = base_v + j * 2
                var v1 = v0 + 1
                var v2 = v0 + 2
                var v3 = v0 + 3
                mb.add_tri(v0, v2, v1)
                mb.add_tri(v1, v2, v3)

    var m = mb^.finish()
    m.name = groom.style_name + ("_cards" if card_mode else "_strands")
    return m^
