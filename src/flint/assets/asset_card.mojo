"""Multi-Granularity 3D Asset Semantic Card & Benchmark Leak Guard (`flint.assets.asset_card`).

Adapts BLIP-3D's structured asset annotation & benchmark hygiene protocol:
  - Coarse & fine captions + per-part material tags linked to Flint's PBR atlas
  - Deterministic quantized geometry SHA-256 fingerprint (`sha256_bytes`)
  - 32-D deterministic spatial occupancy latent signature
  - `check_dataset_leak`: rejects exact SHA-256 duplicates AND sparse-latent
    cosine similarity `>= 0.95` against training manifests.
"""
from std.collections import List
from std.math import floor, max, min, sqrt
from flint.assets.cooker_v2 import sha256_bytes
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh
from flint.core.math import Vec3


@fieldwise_init
struct PartMaterialTag(Copyable, Movable):
    var part_name: String
    var pbr_atlas_id: String
    var coverage_hint: Float32


struct AssetSemanticCard(Copyable, Movable):
    var asset_id: String
    var sha256_hex: String
    var coarse_caption: String
    var fine_caption: String
    var category: String
    var real_world_size_m: Vec3
    var part_materials: List[PartMaterialTag]
    var latent_signature: List[Float32]

    def __init__(out self):
        self.asset_id = ""
        self.sha256_hex = ""
        self.coarse_caption = ""
        self.fine_caption = ""
        self.category = ""
        self.real_world_size_m = Vec3(0.0, 0.0, 0.0)
        self.part_materials = List[PartMaterialTag]()
        self.latent_signature = List[Float32]()


@fieldwise_init
struct DatasetLeakReport(Copyable, Movable):
    var clean: Bool
    var sha256_collision: Bool
    var latent_leak: Bool
    var max_cosine: Float32
    var matched_asset_id: String


def _hex_nibble(v: UInt8) -> UInt8:
    if v < 10:
        return UInt8(48) + v
    return UInt8(87) + v


def _words_to_hex(words: Array[UInt32, 8]) -> String:
    var out = List[UInt8](capacity=64)
    for i in range(8):
        var w = words[i]
        for s in range(7, -1, -1):
            var nib = UInt8((w >> UInt32(s * 4)) & UInt32(0x0F))
            out.append(_hex_nibble(nib))
    return String(unsafe_from_utf8=out)


def _append_i32_le(mut buf: List[UInt8], v: Int):
    var u = UInt32(v)
    buf.append(UInt8(u & 0xFF))
    buf.append(UInt8((u >> 8) & 0xFF))
    buf.append(UInt8((u >> 16) & 0xFF))
    buf.append(UInt8((u >> 24) & 0xFF))


def compute_mesh_sha256_hex(mesh: NativeMesh) -> String:
    """Computes a canonical FIPS 180-4 SHA-256 digest over quantized geometry positions & indices."""
    var n_verts = len(mesh.positions) // 3
    var n_idx = len(mesh.indices)
    var buf = List[UInt8](capacity=8 + n_verts * 12 + n_idx * 4)
    _append_i32_le(buf, n_verts)
    _append_i32_le(buf, n_idx)
    for i in range(n_verts * 3):
        var q = Int(floor(Float64(mesh.positions[i]) * 10000.0 + 0.5))
        _append_i32_le(buf, q)
    for i in range(n_idx):
        _append_i32_le(buf, mesh.indices[i])
    return _words_to_hex(sha256_bytes(buf))


def compute_mesh_latent_signature(mesh: NativeMesh) -> List[Float32]:
    """Computes a unit-normalized 32-D spatial occupancy & octant-density signature for dedup checks."""
    var sig = List[Float32](length=32, fill=Float32(0.0))
    var n_verts = len(mesh.positions) // 3
    if n_verts == 0:
        return sig^

    var mn = Vec3(mesh.positions[0], mesh.positions[1], mesh.positions[2])
    var mx = mn
    for i in range(1, n_verts):
        var b = i * 3
        var p = Vec3(mesh.positions[b], mesh.positions[b + 1], mesh.positions[b + 2])
        mn = Vec3(min(mn.x, p.x), min(mn.y, p.y), min(mn.z, p.z))
        mx = Vec3(max(mx.x, p.x), max(mx.y, p.y), max(mx.z, p.z))

    var ext = Vec3(
        max(Float32(1e-5), mx.x - mn.x),
        max(Float32(1e-5), mx.y - mn.y),
        max(Float32(1e-5), mx.z - mn.z),
    )
    var max_ext = max(ext.x, max(ext.y, ext.z))

    # 8 octants x 4 features (count, mean_x, mean_y, mean_z) = 32 dims
    for i in range(n_verts):
        var b = i * 3
        var nx = (mesh.positions[b] - mn.x) / ext.x
        var ny = (mesh.positions[b + 1] - mn.y) / ext.y
        var nz = (mesh.positions[b + 2] - mn.z) / ext.z
        var oct = (1 if nx >= Float32(0.5) else 0) | ((1 if ny >= Float32(0.5) else 0) << 1) | ((1 if nz >= Float32(0.5) else 0) << 2)
        var base = oct * 4
        sig[base] += Float32(1.0)
        sig[base + 1] += nx * (ext.x / max_ext)
        sig[base + 2] += ny * (ext.y / max_ext)
        sig[base + 3] += nz * (ext.z / max_ext)

    var norm_sq = Float32(0.0)
    for i in range(32):
        norm_sq += sig[i] * sig[i]
    var inv_n = Float32(1.0) / sqrt(max(Float32(1e-12), norm_sq))
    for i in range(32):
        sig[i] *= inv_n
    return sig^


def cosine_similarity(a: List[Float32], b: List[Float32]) -> Float32:
    var n = min(len(a), len(b))
    if n == 0:
        return Float32(0.0)
    var dot = Float32(0.0)
    var na = Float32(0.0)
    var nb = Float32(0.0)
    for i in range(n):
        dot += a[i] * b[i]
        na += a[i] * a[i]
        nb += b[i] * b[i]
    var denom = sqrt(na * nb)
    if denom <= Float32(1e-12):
        return Float32(0.0)
    return dot / denom


def build_asset_card(
    asset_id: String,
    mesh: NativeMesh,
    coarse_caption: String,
    fine_caption: String,
    category: String,
    var parts: List[PartMaterialTag],
) -> AssetSemanticCard:
    """Constructs a complete semantic asset card with SHA-256 fingerprint, bounds, and 32-D latent signature."""
    var card = AssetSemanticCard()
    card.asset_id = asset_id
    card.sha256_hex = compute_mesh_sha256_hex(mesh)
    card.coarse_caption = coarse_caption
    card.fine_caption = fine_caption
    card.category = category
    card.part_materials = parts^
    card.latent_signature = compute_mesh_latent_signature(mesh)

    var n_verts = len(mesh.positions) // 3
    if n_verts > 0:
        var mn = Vec3(mesh.positions[0], mesh.positions[1], mesh.positions[2])
        var mx = mn
        for i in range(1, n_verts):
            var b = i * 3
            var p = Vec3(mesh.positions[b], mesh.positions[b + 1], mesh.positions[b + 2])
            mn = Vec3(min(mn.x, p.x), min(mn.y, p.y), min(mn.z, p.z))
            mx = Vec3(max(mx.x, p.x), max(mx.y, p.y), max(mx.z, p.z))
        card.real_world_size_m = mx - mn
    return card^


def check_dataset_leak(
    candidate: AssetSemanticCard,
    train_bank: List[AssetSemanticCard],
    cosine_threshold: Float32 = Float32(0.95),
) -> DatasetLeakReport:
    """Enforces BLIP-3D benchmark hygiene: zero SHA-256 overlap and latent cosine < 0.95."""
    var sha_hit = False
    var lat_hit = False
    var max_cos = Float32(-1.0)
    var matched_id = String("")

    for i in range(len(train_bank)):
        ref ref_card = train_bank[i]
        if candidate.sha256_hex.byte_length() > 0 and candidate.sha256_hex == ref_card.sha256_hex:
            sha_hit = True
            matched_id = ref_card.asset_id
        var cos_v = cosine_similarity(candidate.latent_signature, ref_card.latent_signature)
        if cos_v > max_cos:
            max_cos = cos_v
            if not sha_hit:
                matched_id = ref_card.asset_id
        if cos_v >= cosine_threshold:
            lat_hit = True

    var clean = (not sha_hit) and (not lat_hit)
    return DatasetLeakReport(clean, sha_hit, lat_hit, max_cos, matched_id)


def asset_card_to_json(card: AssetSemanticCard) -> String:
    var parts = String("[")
    for i in range(len(card.part_materials)):
        if i > 0:
            parts += ","
        ref pm = card.part_materials[i]
        parts += (
            '{"part":' + json_quote(pm.part_name)
            + ',"pbr_atlas_id":' + json_quote(pm.pbr_atlas_id)
            + ',"coverage_hint":' + String(Float64(pm.coverage_hint)) + "}"
        )
    parts += "]"
    return (
        '{"asset_id":' + json_quote(card.asset_id)
        + ',"sha256":' + json_quote(card.sha256_hex)
        + ',"category":' + json_quote(card.category)
        + ',"coarse_caption":' + json_quote(card.coarse_caption)
        + ',"fine_caption":' + json_quote(card.fine_caption)
        + ',"size_m":[' + String(Float64(card.real_world_size_m.x))
        + "," + String(Float64(card.real_world_size_m.y))
        + "," + String(Float64(card.real_world_size_m.z)) + "]"
        + ',"part_materials":' + parts + "}"
    )
