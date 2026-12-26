"""Flint v5 Content-Addressed Incremental Parallel `JobPool` Asset Cooker (`cooker_v2.mojo`).

Compiles workspace source assets (`.glb` / procedural `NativeModel`, `.png`, `.hdr`/`.exr`, `.ttf`, `.wav`)
into content-addressed `.flcook` cache bundles (`SHA-256` + ECMA-182 `CRC64` over source bytes + `.flmeta`
import settings + cooker version) and packs them into zero-parse `.flpk` v3 archives:
  - Parallel `JobPool` worker fan-out across independent asset cook tasks
  - `< 5 ms` 100% cache hit on unchanged workspace re-runs
  - Pre-cooked `AaaGeometryPool` (`64v/124t` SAH+Forsyth meshlets + `QEM` `LOD0..3`) + `sub_id = 16` `Bvh8` collider
  - Streamable `BC7` / `BC5` / `BC6H` mip sub-chunks (`sub_id = 0` tail + `sub_id = 1..15` high-res mips)
  - SDF TrueType `.dsf` font atlases & seekable RIFF/WAVE PCM slabs with per-page CRCs.
"""
from std.collections import Dict, List
from std.ffi import external_call
from std.sys.info import CompilationTarget
from flint.assets.image import srgb_u8_to_linear as _srgb_u8_to_linear, linear_to_srgb_u8 as _linear_to_srgb_u8
from std.memory import bitcast
from flint.core.detsort import stable_order
from flint.core.ecs import run_parallel_ctx
from flint.core.jobs import JobPool, default_worker_count
from flint.core.lz4 import address_of, hash_list, lz4_compress
from flint.core.math import Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote
from flint.assets.ktx2 import (
    KTX2_TARGET_ASTC_4X4,
    KTX2_TARGET_ETC2,
    KTX2_TARGET_NATIVE,
    VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
    VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
    VK_FORMAT_BC5_UNORM,
    VK_FORMAT_BC6H_UFLOAT_BLOCK,
    VK_FORMAT_BC7_SRGB,
    VK_FORMAT_BC7_UNORM,
    VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK,
    VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
    VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK,
    VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
    decode_ktx2_gpu,
    decode_ktx2_gpu_with_pool,
    encode_astc_4x4_rgba,
    encode_etc2_rgba,
    is_ktx2_magic,
    select_ktx2_gpu_target,
)
from flint.assets.bc_compress import (
    downsample_argb_2x,
    downsample_normals_2x,
    encode_bc5_normals,
    encode_bc6h_hdr,
    encode_bc7_rgba,
    encode_bc7_rgba_simd,
)
from flint.anim.flrig import FrigJointDef, FrigRigDef, load_flrig_bytes, save_flrig_bytes
from flint.assets.asset_ref import AssetRef
from flint.assets.flmat import FlmatAsset
from flint.assets.flpk_v3 import (
    ASSET_KIND_AUDIO,
    ASSET_KIND_FONT,
    ASSET_KIND_HDR,
    ASSET_KIND_MESH,
    ASSET_KIND_RAW,
    ASSET_KIND_TEXTURE,
    CHUNK_COMP_LZ4,
    CHUNK_COMP_NONE,
    CHUNK_COMP_TOMBSTONE,
    FLPK_EMPTY_SLOT_SENTINEL,
    FLPK_FLAG_PAGE_ALIGNED,
    FLPK_FLAG_WIDE_STR_POOL,
    FLPK_HEADER_BYTES,
    FLPK_MAX_ENTRIES,
    FLPK_MAX_HASH_CAP,
    FLPK_MAX_PATH_BYTES,
    FLPK_PATH_SLOT_BYTES,
    FLPK_TOC_ENTRY_BYTES,
    FLPK_UUID_SLOT_BYTES,
    FLPK_V3_MAGIC,
    FLPK_V3_VERSION,
    SUB_ID_SOURCE_GLB,
    SUB_ID_MODEL_SOURCE,
    SUB_ID_FONT_OUTLINES,
    SUB_ID_AUDIO_PAGE_HASHES,
    SUB_ID_BVH8_COLLIDER,
    SUB_ID_PRIMARY_OR_TAIL,
    SUB_ID_RIG,
    TEX_FMT_ASTC_4x4_SRGB,
    TEX_FMT_ASTC_4x4_UNORM,
    TEX_FMT_BC5_UNORM,
    TEX_FMT_BC6H_UFLOAT,
    TEX_FMT_BC7_SRGB,
    TEX_FMT_BC7_UNORM,
    TEX_FMT_ETC2_RGBA8_SRGB,
    TEX_FMT_ETC2_RGBA8_UNORM,
    AssetMeta,
    AssetUuid,
    FlpkBuildChunk,
    FlpkV3MappedArchive,
    crc64_ecma,
    crc64_ecma_ptr,
    encode_audio_pcm_slab,
    encode_audio_page_hashes,
    encode_bvh8_collider_slab,
    encode_cooked_mesh_slab,
    encode_cooked_rig_slab,
    encode_flpk_v3,
    encode_texture_tail_slab,
    fnv64_str,
    load_or_init_flmeta,
    mip_to_sub_id,
)
from flint.assets.gltf_resources import (
    embed_gltf,
    read_gltf_resource,
    resolve_gltf_relative_confined,
)
from flint.assets.glb_native import little_u32, parse_native_glb
from flint.assets.hdr_image import decode_hdr_or_exr
from flint.assets.jpeg import decode_image_auto
from flint.assets.meshlet import AaaGeometryPool, PackedMeshletBuffer, pack_clusterized_meshlets
from flint.assets.glb_writer import encode_native_glb
from flint.procedural.model_assembly import model_from_recipe_bytes, model_mesh_inputs
from flint.assets.model import NativeModel
from flint.render.sota_geometry_cluster_dag import clusterize_triangles, weld_positions
from flint.physics.bvh import Bvh8MeshCollider
from flint.platform.audio import decode_wav
from flint.assets.usd_io import (
    import_fbx_binary,
    import_usda,
    import_usdc,
    import_usdz,
)
from flint.platform.os import (
    close_fd,
    file_stamp,
    get_time,
    is_symlink,
    list_directory,
    make_dirs,
    open_read,
    os_opendir,
    parent_directory,
    read_at,
    read_bytes,
    remove_file,
    write_file_durable,
)
from flint.text.sdf_bake import bake_font, default_charset, dsf_bytes
from flint.text.ttf import TrueTypeFont

comptime COOKER_V2_VERSION: UInt32 = 5010
comptime _COOK_INDEX_VERSION: Int = 5
comptime DEFAULT_COOK_CACHE_DIR = "build/cook_cache"
comptime DEFAULT_DEP_GRAPH_FILE = "dep_graph.bin"
comptime _COOK_BUNDLE_TAG: UInt32 = 0x324B4346  # "FCK2"
comptime _COOK_INDEX_TAG: UInt32 = 0x32584943   # "CIX2"
comptime _DEP_GRAPH_TAG: UInt32 = 0x50454446    # "FDEP"
comptime _DEP_GRAPH_VERSION: Int = 1


# ============================================================================
# 1. Pure-Mojo FIPS 180-4 SHA-256 Content-Addressing Digest
# ============================================================================

@always_inline
def _rotr32(x: UInt32, n: UInt32) -> UInt32:
    return (x >> n) | (x << (32 - n))


def sha256_bytes(data: List[UInt8]) -> Array[UInt32, 8]:
    """Pure-Mojo FIPS 180-4 SHA-256 over `data`."""
    var k_tbl = [
        UInt32(0x428A2F98), UInt32(0x71374491), UInt32(0xB5C0FBCF), UInt32(0xE9B5DBA5),
        UInt32(0x3956C25B), UInt32(0x59F111F1), UInt32(0x923F82A4), UInt32(0xAB1C5ED5),
        UInt32(0xD807AA98), UInt32(0x12835B01), UInt32(0x243185BE), UInt32(0x550C7DC3),
        UInt32(0x72BE5D74), UInt32(0x80DEB1FE), UInt32(0x9BDC06A7), UInt32(0xC19BF174),
        UInt32(0xE49B69C1), UInt32(0xEFBE4786), UInt32(0x0FC19DC6), UInt32(0x240CA1CC),
        UInt32(0x2DE92C6F), UInt32(0x4A7484AA), UInt32(0x5CB0A9DC), UInt32(0x76F988DA),
        UInt32(0x983E5152), UInt32(0xA831C66D), UInt32(0xB00327C8), UInt32(0xBF597FC7),
        UInt32(0xC6E00BF3), UInt32(0xD5A79147), UInt32(0x06CA6351), UInt32(0x14292967),
        UInt32(0x27B70A85), UInt32(0x2E1B2138), UInt32(0x4D2C6DFC), UInt32(0x53380D13),
        UInt32(0x650A7354), UInt32(0x766A0ABB), UInt32(0x81C2C92E), UInt32(0x92722C85),
        UInt32(0xA2BFE8A1), UInt32(0xA81A664B), UInt32(0xC24B8B70), UInt32(0xC76C51A3),
        UInt32(0xD192E819), UInt32(0xD6990624), UInt32(0xF40E3585), UInt32(0x106AA070),
        UInt32(0x19A4C116), UInt32(0x1E376C08), UInt32(0x2748774C), UInt32(0x34B0BCB5),
        UInt32(0x391C0CB3), UInt32(0x4ED8AA4A), UInt32(0x5B9CCA4F), UInt32(0x682E6FF3),
        UInt32(0x748F82EE), UInt32(0x78A5636F), UInt32(0x84C87814), UInt32(0x8CC70208),
        UInt32(0x90BEFFFA), UInt32(0xA4506CEB), UInt32(0xBEF9A3F7), UInt32(0xC67178F2),
    ]
    var h = Array[UInt32, 8](fill=0)
    h[0] = 0x6A09E667; h[1] = 0xBB67AE85; h[2] = 0x3C6EF372; h[3] = 0xA54FF53A
    h[4] = 0x510E527F; h[5] = 0x9B05688C; h[6] = 0x1F83D9AB; h[7] = 0x5BE0CD19

    var msg_len = len(data)
    var bit_len = UInt64(msg_len) * 8
    var padded_len = ((msg_len + 9 + 63) // 64) * 64
    var msg = List[UInt8](length=padded_len, fill=0)
    for i in range(msg_len):
        msg[i] = data[i]
    msg[msg_len] = 0x80
    for s in range(8):
        msg[padded_len - 1 - s] = UInt8((bit_len >> UInt64(s * 8)) & 0xFF)

    var w = Array[UInt32, 64](fill=0)
    var blk = 0
    while blk < padded_len:
        for t in range(16):
            var bi = blk + t * 4
            w[t] = (
                (UInt32(msg[bi]) << 24)
                | (UInt32(msg[bi + 1]) << 16)
                | (UInt32(msg[bi + 2]) << 8)
                | UInt32(msg[bi + 3])
            )
        for t in range(16, 64):
            var s0 = _rotr32(w[t - 15], 7) ^ _rotr32(w[t - 15], 18) ^ (w[t - 15] >> 3)
            var s1 = _rotr32(w[t - 2], 17) ^ _rotr32(w[t - 2], 19) ^ (w[t - 2] >> 10)
            w[t] = w[t - 16] + s0 + w[t - 7] + s1

        var a = h[0]; var b = h[1]; var c = h[2]; var d = h[3]
        var e = h[4]; var f = h[5]; var g = h[6]; var hh = h[7]
        for t in range(64):
            var s1 = _rotr32(e, 6) ^ _rotr32(e, 11) ^ _rotr32(e, 25)
            var ch = (e & f) ^ ((~e) & g)
            var temp1 = hh + s1 + ch + k_tbl[t] + w[t]
            var s0 = _rotr32(a, 2) ^ _rotr32(a, 13) ^ _rotr32(a, 22)
            var maj = (a & b) ^ (a & c) ^ (b & c)
            var temp2 = s0 + maj
            hh = g; g = f; f = e; e = d + temp1
            d = c; c = b; b = a; a = temp1 + temp2

        h[0] += a; h[1] += b; h[2] += c; h[3] += d
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh
        blk += 64
    return h^


def canonicalize_asset_rel_path(path: String) -> String:
    """Canonicalizes an asset path by converting `\\` -> `/`, removing `.` and duplicate `/`,
    and collapsing `..` segments cleanly without escaping root."""
    if path.byte_length() == 0:
        return String()
    var raw = path.as_bytes()
    var n = len(raw)
    var segs = List[String]()
    var start = 0
    for i in range(n + 1):
        var is_sep = (i == n) or (raw[i] == 47) or (raw[i] == 92)
        if not is_sep:
            continue
        if i > start:
            var seg_bytes = List[UInt8](capacity=i - start)
            for k in range(start, i):
                seg_bytes.append(raw[k])
            var seg = String(unsafe_from_utf8=seg_bytes)
            if seg == ".":
                pass
            elif seg == "..":
                if len(segs) > 0:
                    _ = segs.pop()
            else:
                segs.append(seg^)
        start = i + 1
    var out = String()
    for i in range(len(segs)):
        if i > 0:
            out += "/"
        out += segs[i]
    return out^


def _has_external_dep_source(full_path: String) -> Bool:
    if full_path.byte_length() == 0:
        return False
    return (
        full_path.endswith(".gltf")
        or full_path.endswith(".usda")
        or full_path.endswith(".flmat")
        or full_path.endswith(".flprefab")
        or full_path.endswith(".flscn")
        or full_path.endswith(".flanim")
        or full_path.endswith(".flmodel")
        or full_path.endswith(".json")
    )


def _resolve_external_dep_disk_path(base_dir: String, raw_ref: String) -> String:
    """Resolves a relative/absolute asset reference against `base_dir` (collapsing `./` and `..`
    while preserving leading `/` for absolute paths, and probing up to 4 parent directories for
    workspace-relative JSON asset paths)."""
    if raw_ref.byte_length() == 0 or raw_ref.startswith("data:") or raw_ref.startswith("http"):
        return String()
    if raw_ref.startswith("/"):
        var abs_clean = canonicalize_asset_rel_path(raw_ref)
        return ("/" + abs_clean) if abs_clean.byte_length() > 0 else String()
    var cand: String
    if base_dir.byte_length() > 0 and base_dir != ".":
        var joined = base_dir + "/" + raw_ref
        var norm_j = canonicalize_asset_rel_path(joined)
        cand = ("/" + norm_j) if base_dir.startswith("/") else norm_j
    else:
        cand = canonicalize_asset_rel_path(raw_ref)
    if cand.byte_length() > 0 and file_stamp(cand)[0] >= 0:
        return cand^
    if not raw_ref.startswith(".") and base_dir.byte_length() > 0 and base_dir != ".":
        var c_uri = canonicalize_asset_rel_path(raw_ref)
        var cur = base_dir
        for _ in range(4):
            var pdir = parent_directory(cur)
            if pdir.byte_length() == 0 or pdir == cur:
                break
            cur = pdir
            var alt = (cur + "/" + c_uri) if cur != "." else c_uri
            if file_stamp(alt)[0] >= 0:
                return alt^
    return cand^


def _append_external_deps_to_hash(
    source_bytes: List[UInt8],
    full_path: String,
    mut pre: List[UInt8],
):
    """Folds external asset dependency payloads referenced by loose `.gltf` (`.bin`/images),
    `.usda` (`@...@` / `@@@...@@@` SdfAssetPath), or JSON assets (`.flmat`/`.flprefab`/`.flscn`/
    `.flanim`/`.flmodel`/`.json`) into the DDC hash preimage (`#068`)."""
    if not _has_external_dep_source(full_path):
        return
    var uris = List[String]()
    if full_path.endswith(".gltf"):
        var doc = parse_json(source_bytes)
        if not doc.valid or doc.root < 0:
            return
        var buffers = doc.object_get(doc.root, "buffers")
        for i in range(doc.array_size(buffers)):
            var uri = doc.text(doc.object_get(doc.at(buffers, i), "uri"))
            if uri.byte_length() > 0 and not uri.startswith("data:") and not uri.startswith("http"):
                uris.append(uri^)
        var images = doc.object_get(doc.root, "images")
        for i in range(doc.array_size(images)):
            var uri = doc.text(doc.object_get(doc.at(images, i), "uri"))
            if uri.byte_length() > 0 and not uri.startswith("data:") and not uri.startswith("http"):
                uris.append(uri^)
    elif full_path.endswith(".usda"):
        uris = _collect_usda_asset_refs(source_bytes)
    else:
        var doc = parse_json(source_bytes)
        if not doc.valid or doc.root < 0:
            return
        _collect_json_asset_refs(doc, doc.root, uris)

    var base_dir = parent_directory(full_path)
    var seen = Dict[String, Bool]()
    for ui in range(len(uris)):
        var raw_ref = uris[ui]
        var c_uri = canonicalize_asset_rel_path(raw_ref)
        if c_uri.byte_length() == 0 or seen.get(c_uri, False):
            continue
        seen[c_uri] = True
        var dep_bytes = List[UInt8]()
        if full_path.endswith(".gltf"):
            var files = List[String]()
            try:
                dep_bytes = read_gltf_resource(raw_ref, base_dir, files)
            except:
                pass  # The importer reports missing or invalid resources when cooking.
        else:
            var dep_path = _resolve_external_dep_disk_path(base_dir, raw_ref)
            if dep_path.byte_length() > 0:
                dep_bytes = read_bytes(dep_path)
        for b in c_uri.as_bytes():
            pre.append(b)
        pre.append(UInt8(0))
        var dlen = UInt64(len(dep_bytes))
        for s in range(8):
            pre.append(UInt8((dlen >> UInt64(s * 8)) & 0xFF))
        for b in dep_bytes:
            pre.append(b)


def compute_cook_cache_key(
    source_bytes: List[UInt8],
    meta: AssetMeta,
    full_path: String = "",
) -> String:
    """Computes content-addressed `SHA-256` + `CRC64` cache key over `(COOKER_V2_VERSION, meta, source_bytes)`
    plus any external `.gltf`/`.usda`/JSON asset references folded into the preimage (#068)."""
    var pre = List[UInt8](capacity=32 + len(source_bytes))
    var v = COOKER_V2_VERSION
    for s in range(4):
        pre.append(UInt8((v >> UInt32(s * 8)) & 0xFF))
    var sh = meta.settings_hash()
    for s in range(8):
        pre.append(UInt8((sh >> UInt64(s * 8)) & 0xFF))
    for b in source_bytes:
        pre.append(b)
    _append_external_deps_to_hash(source_bytes, full_path, pre)
    var crc = crc64_ecma(pre)
    var digest = sha256_bytes(pre)
    var hex = "0123456789abcdef".as_bytes()
    var out = List[UInt8](capacity=49)
    for wi in range(4):
        var word = digest[wi]
        for nib in range(8):
            var shift = UInt32((7 - nib) * 4)
            out.append(hex[Int((word >> shift) & 0xF)])
    out.append(95)  # '_'
    for nib in range(16):
        var shift = UInt64((15 - nib) * 4)
        out.append(hex[Int((crc >> shift) & 0xF)])
    return String(unsafe_from_utf8=out)


# ============================================================================
# 2. Per-Asset Cooked Bundle Serialization & Compilers
# ============================================================================

struct CookedAssetBundle(Copyable, Movable):
    var valid: Bool
    var uuid: AssetUuid
    var rel_path: String
    var asset_kind: UInt8
    var chunks: List[FlpkBuildChunk]
    var error: String

    def __init__(out self):
        self.valid = False
        self.uuid = AssetUuid()
        self.rel_path = String()
        self.asset_kind = ASSET_KIND_RAW
        self.chunks = List[FlpkBuildChunk]()
        self.error = String()


def _save_bundle_to_cache(cache_path: String, bundle: CookedAssetBundle) -> Bool:
    var w = BlobWriter()
    w.begin(_COOK_BUNDLE_TAG, 1)
    w.u64(bundle.uuid.hi)
    w.u64(bundle.uuid.lo)
    w.text(bundle.rel_path)
    w.u8(bundle.asset_kind)
    w.u32(UInt32(len(bundle.chunks)))
    for i in range(len(bundle.chunks)):
        ref ch = bundle.chunks[i]
        w.u32(UInt32(ch.sub_id))
        w.u8(ch.asset_kind)
        w.u8(ch.compression)
        w.u32(UInt32(len(ch.raw_payload)))
        if len(ch.raw_payload) > 0:
            w.write_bytes_raw(Int(ch.raw_payload.unsafe_ptr()), len(ch.raw_payload))
            _ = len(ch.raw_payload)
    w.end()
    return write_file_durable(cache_path, w.data, sync=False)


def _is_normal_rel_path(rel_path: String) -> Bool:
    return (
        rel_path.endswith("_normal.png")
        or rel_path.endswith("_nrm.png")
        or rel_path.endswith("_normal.jpg")
        or rel_path.endswith("_nrm.jpg")
        or rel_path.endswith("_normal.jpeg")
        or rel_path.endswith("_nrm.jpeg")
    )


comptime _COOK_IS_WINDOWS: Bool = (not CompilationTarget.is_linux()) and (not CompilationTarget.is_macos())
comptime SUB_ID_PACKED_MESHLETS: UInt16 = 22
comptime SUB_ID_FLMAT_MATERIALS: UInt16 = 23
comptime SUB_ID_EMBEDDED_TEX_BASE: UInt16 = 32


def touch_file_mtime(path: String) -> Bool:
    """Updates `path`'s access & modification timestamps to now so `.flcook` DDC cache hits
    promote entries to MRU for true LRU eviction in `prune_cook_cache_lru`."""
    if path.byte_length() == 0:
        return False
    comptime if not _COOK_IS_WINDOWS:
        var owned = path
        # utimensat(AT_FDCWD=-100, path, NULL, 0) sets atime & mtime to current wall-clock time.
        var rc = external_call["utimensat", Int32](Int32(-100), owned.as_c_string_span(), Int(0), Int32(0))
        return rc == 0
    else:
        return False


def cook_packed_meshlets_for_model(model: NativeModel) -> List[PackedMeshletBuffer]:
    """Builds canonical `PackedMeshletBuffer` (`12 B/vert` + `3 B/tri`) for every mesh in `model`
    through the single `sota_geometry_cluster_dag.clusterize_triangles` path."""
    var out = List[PackedMeshletBuffer](capacity=len(model.meshes))
    for mi in range(len(model.meshes)):
        ref mesh = model.meshes[mi]
        var nv = mesh.vertex_count()
        if nv <= 0 or len(mesh.indices) < 3:
            out.append(PackedMeshletBuffer())
            continue
        var welded = weld_positions(mesh)
        var vstamp = List[Int](length=nv, fill=0)
        var stamp_base = 0
        var clusters = clusterize_triangles(mesh, welded[0], welded[1], mesh.indices, vstamp, stamp_base)
        out.append(pack_clusterized_meshlets(mesh, clusters))
    return out^


def encode_flmat_materials_chunk(
    model: NativeModel, scene_materials: List[FlmatAsset] = List[FlmatAsset]()
) -> List[UInt8]:
    """Serializes per-mesh PBR material definitions from `model` merged with `scene_materials`
    (`List[FlmatAsset]` from `.usda`/`.usdc`/`.usdz`/`.fbx`, preserving texture `AssetRef` paths
    and PBR scalars) into a cooked `.flmat` JSON chunk."""
    var used_scene_mat = List[Bool](length=len(scene_materials), fill=False)
    var s = String('{"format":"flmat","version":1,"materials":[')
    var emitted = 0
    for mi in range(len(model.meshes)):
        ref m = model.meshes[mi]
        if emitted > 0:
            s += ","
        emitted += 1
        var mat_name = m.material_name if m.material_name.byte_length() > 0 else ("material_" + String(mi))
        var sm_idx = -1
        for k in range(len(scene_materials)):
            if scene_materials[k].name == m.material_name and m.material_name.byte_length() > 0:
                sm_idx = k
                break
        if sm_idx < 0 and len(scene_materials) == 1:
            sm_idx = 0
        elif sm_idx < 0 and mi < len(scene_materials) and not used_scene_mat[mi]:
            sm_idx = mi

        var r = Float32((m.base_color >> 16) & 0xFF) / Float32(255.0)
        var g = Float32((m.base_color >> 8) & 0xFF) / Float32(255.0)
        var b = Float32(m.base_color & 0xFF) / Float32(255.0)
        var a = Float32((m.base_color >> 24) & 0xFF) / Float32(255.0)
        var roughness = m.roughness
        var metallic = m.metallic
        var emissive = m.emissive_color
        var clearcoat = m.clearcoat
        var alpha_cutoff = m.alpha_cutoff
        var albedo_path = String()
        var normal_path = String()
        var orm_path = String()
        var emissive_path = String()

        if sm_idx >= 0:
            used_scene_mat[sm_idx] = True
            ref sm = scene_materials[sm_idx]
            if sm.name.byte_length() > 0:
                mat_name = sm.name
            r = sm.base_color.x
            g = sm.base_color.y
            b = sm.base_color.z
            a = sm.opacity
            roughness = sm.roughness
            metallic = sm.metallic
            emissive = sm.emissive
            clearcoat = sm.clearcoat
            alpha_cutoff = sm.alpha_cutoff
            albedo_path = sm.albedo_tex.rel_path
            normal_path = sm.normal_tex.rel_path
            orm_path = sm.orm_tex.rel_path
            emissive_path = sm.emissive_tex.rel_path

        s += (
            '{"mesh_index":' + String(mi)
            + ',"name":' + json_quote(mat_name)
            + ',"base_color":[' + String(r) + "," + String(g) + "," + String(b) + "," + String(a) + "]"
            + ',"roughness":' + String(roughness)
            + ',"metallic":' + String(metallic)
            + ',"emissive":[' + String(emissive.x) + "," + String(emissive.y) + "," + String(emissive.z) + "]"
            + ',"emissive_strength":' + String(m.emissive_strength)
            + ',"clearcoat":' + String(clearcoat)
            + ',"alpha_mode":' + String(m.alpha_mode)
            + ',"alpha_cutoff":' + String(alpha_cutoff)
            + ',"double_sided":' + ("true" if m.double_sided else "false")
            + ',"texture":' + String(m.texture)
            + ',"normal_orm_texture":' + String(m.normal_orm_texture)
            + ',"orm_texture":' + String(m.orm_texture)
            + ',"emissive_texture":' + String(m.emissive_texture)
            + ',"albedo_tex":' + json_quote(albedo_path)
            + ',"normal_tex":' + json_quote(normal_path)
            + ',"orm_tex":' + json_quote(orm_path)
            + ',"emissive_tex":' + json_quote(emissive_path)
            + "}"
        )
    # Preserve any remaining scene materials not explicitly bound to a mesh
    for k in range(len(scene_materials)):
        if used_scene_mat[k]:
            continue
        ref sm = scene_materials[k]
        if emitted > 0:
            s += ","
        emitted += 1
        var nm = sm.name if sm.name.byte_length() > 0 else ("scene_material_" + String(k))
        s += (
            '{"mesh_index":-1'
            + ',"name":' + json_quote(nm)
            + ',"base_color":[' + String(sm.base_color.x) + "," + String(sm.base_color.y) + "," + String(sm.base_color.z) + "," + String(sm.opacity) + "]"
            + ',"roughness":' + String(sm.roughness)
            + ',"metallic":' + String(sm.metallic)
            + ',"emissive":[' + String(sm.emissive.x) + "," + String(sm.emissive.y) + "," + String(sm.emissive.z) + "]"
            + ',"emissive_strength":1.0'
            + ',"clearcoat":' + String(sm.clearcoat)
            + ',"alpha_mode":0'
            + ',"alpha_cutoff":' + String(sm.alpha_cutoff)
            + ',"double_sided":false'
            + ',"texture":-1,"normal_orm_texture":-1,"orm_texture":-1,"emissive_texture":-1'
            + ',"albedo_tex":' + json_quote(sm.albedo_tex.rel_path)
            + ',"normal_tex":' + json_quote(sm.normal_tex.rel_path)
            + ',"orm_tex":' + json_quote(sm.orm_tex.rel_path)
            + ',"emissive_tex":' + json_quote(sm.emissive_tex.rel_path)
            + "}"
        )
    s += "]}"
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def decode_flmat_materials_chunk(raw: List[UInt8]) -> List[FlmatAsset]:
    """Decodes a cooked `SUB_ID_FLMAT_MATERIALS` (`23`) JSON chunk into `List[FlmatAsset]`."""
    var out = List[FlmatAsset]()
    if len(raw) == 0:
        return out^
    var doc = parse_json(raw)
    if not doc.valid or doc.root < 0:
        return out^
    var mats = doc.object_get(doc.root, "materials")
    var n = doc.array_size(mats)
    for i in range(n):
        var mn = doc.at(mats, i)
        var fm = FlmatAsset()
        fm.name = doc.text(doc.object_get(mn, "name"), "material_" + String(i))
        var bc = doc.object_get(mn, "base_color")
        if doc.array_size(bc) >= 3:
            fm.base_color = Vec3(
                Float32(doc.number(doc.at(bc, 0), 1.0)),
                Float32(doc.number(doc.at(bc, 1), 1.0)),
                Float32(doc.number(doc.at(bc, 2), 1.0)),
            )
            if doc.array_size(bc) >= 4:
                fm.opacity = Float32(doc.number(doc.at(bc, 3), 1.0))
        fm.roughness = Float32(doc.number(doc.object_get(mn, "roughness"), 0.5))
        fm.metallic = Float32(doc.number(doc.object_get(mn, "metallic"), 0.0))
        var em = doc.object_get(mn, "emissive")
        if doc.array_size(em) >= 3:
            fm.emissive = Vec3(
                Float32(doc.number(doc.at(em, 0), 0.0)),
                Float32(doc.number(doc.at(em, 1), 0.0)),
                Float32(doc.number(doc.at(em, 2), 0.0)),
            )
        fm.clearcoat = Float32(doc.number(doc.object_get(mn, "clearcoat"), 0.0))
        fm.alpha_cutoff = Float32(doc.number(doc.object_get(mn, "alpha_cutoff"), 0.5))
        var alb = doc.text(doc.object_get(mn, "albedo_tex"))
        if alb.byte_length() > 0:
            fm.albedo_tex = AssetRef.from_path(alb)
        var nrm = doc.text(doc.object_get(mn, "normal_tex"))
        if nrm.byte_length() > 0:
            fm.normal_tex = AssetRef.from_path(nrm)
        var orm = doc.text(doc.object_get(mn, "orm_tex"))
        if orm.byte_length() > 0:
            fm.orm_tex = AssetRef.from_path(orm)
        var emt = doc.text(doc.object_get(mn, "emissive_tex"))
        if emt.byte_length() > 0:
            fm.emissive_tex = AssetRef.from_path(emt)
        out.append(fm^)
    return out^


def _load_bundle_from_cache(cache_path: String, expected_rel_path: String = "") -> CookedAssetBundle:
    var b = CookedAssetBundle()
    var raw = read_bytes(cache_path)
    if len(raw) < 12:
        return b^
    try:
        var r = BlobReader(raw^)
        _ = r.enter(_COOK_BUNDLE_TAG, 1)
        var u_hi = r.u64()
        var u_lo = r.u64()
        b.uuid = AssetUuid(u_hi, u_lo)
        var stored_rel_path = r.text()
        b.rel_path = expected_rel_path if expected_rel_path.byte_length() > 0 else stored_rel_path
        if expected_rel_path.byte_length() > 0 and _is_normal_rel_path(stored_rel_path) != _is_normal_rel_path(b.rel_path):
            return CookedAssetBundle()
        b.asset_kind = r.u8()
        var n_ch = Int(r.u32())
        if r.failed or n_ch < 0 or n_ch > 64:
            return CookedAssetBundle()
        for _ in range(n_ch):
            var sub_id = UInt16(r.u32() & 0xFFFF)
            var ak = r.u8()
            var comp = r.u8()
            var plen = Int(r.u32())
            if r.failed or plen < 0 or plen > r.limit() - r.offset:
                return CookedAssetBundle()
            var pay = List[UInt8](unsafe_uninit_length=plen)
            if plen > 0:
                if not r.read_bytes_raw(Int(pay.unsafe_ptr()), plen):
                    return CookedAssetBundle()
                _ = len(pay)
            b.chunks.append(FlpkBuildChunk(b.uuid, b.rel_path, sub_id, ak, pay^, comp))
        r.leave()
        if not r.failed:
            b.valid = True
            _ = touch_file_mtime(cache_path)
    except:
        return CookedAssetBundle()
    return b^


def _embed_tex_is_normal_path(path: String) -> Bool:
    var low = path.lower()
    return (
        low.find("normal").or_else(-1) >= 0
        or low.find("_nrm").or_else(-1) >= 0
        or low.find("bump").or_else(-1) >= 0
    )


def _embed_tex_is_linear_path(path: String) -> Bool:
    var low = path.lower()
    return (
        _embed_tex_is_normal_path(low)
        or low.find("rough").or_else(-1) >= 0
        or low.find("metal").or_else(-1) >= 0
        or low.find("orm").or_else(-1) >= 0
        or low.find("occl").or_else(-1) >= 0
        or low.find("_ao").or_else(-1) >= 0
        or low.find("ao.").or_else(-1) >= 0
    )


def _basename_lower(path: String) -> String:
    var slash = path.rfind("/").or_else(-1)
    var bslash = path.rfind("\\").or_else(-1)
    var cut = max(slash, bslash)
    if cut >= 0 and cut + 1 < path.byte_length():
        return String(path[byte=cut + 1 : path.byte_length()]).lower()
    return path.lower()


def cook_native_model_bundle(
    model: NativeModel,
    meta: AssetMeta,
    rel_path: String,
    scene_materials: List[FlmatAsset] = List[FlmatAsset](),
    embedded_texture_paths: List[String] = List[String](),
) -> CookedAssetBundle:
    """Cooks a `NativeModel` into `AaaGeometryPool` (`QEM LOD 0..3` + `64v/124t` meshlets) + `sub_id=16` `Bvh8` collider."""
    var bundle = CookedAssetBundle()
    bundle.uuid = meta.uuid
    bundle.rel_path = rel_path
    bundle.asset_kind = ASSET_KIND_MESH

    if len(model.meshes) == 0:
        bundle.error = "model has 0 meshes"
        return bundle^

    var geo = AaaGeometryPool()
    var all_verts = List[Vec3]()
    var all_indices = List[Int32]()

    for mi in range(len(model.meshes)):
        ref mesh = model.meshes[mi]
        var vc = mesh.vertex_count()
        if vc <= 0 or len(mesh.positions) < vc * 3:
            continue
        for idx_i in range(len(mesh.indices)):
            var vi = mesh.indices[idx_i]
            if vi < 0 or vi >= vc:
                bundle.error = "mesh vertex index out of range"
                return bundle^
        _ = geo.append_mesh(mesh, mi, build_lods=meta.build_lods)
        if meta.build_collider:
            var base_v = Int32(len(all_verts))
            for vi in range(vc):
                all_verts.append(Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2]))
            if len(mesh.indices) >= 3:
                var tc = len(mesh.indices) // 3
                for ti in range(tc):
                    all_indices.append(base_v + Int32(mesh.indices[ti * 3]))
                    all_indices.append(base_v + Int32(mesh.indices[ti * 3 + 1]))
                    all_indices.append(base_v + Int32(mesh.indices[ti * 3 + 2]))

    if len(geo.meshes) == 0:
        bundle.error = "no valid triangles in model"
        return bundle^

    var comp_mode = CHUNK_COMP_LZ4 if meta.compress_lz4 else CHUNK_COMP_NONE
    var mesh_slab = encode_cooked_mesh_slab(geo)
    bundle.chunks.append(
        FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_PRIMARY_OR_TAIL, ASSET_KIND_MESH, mesh_slab^, comp_mode)
    )

    if meta.build_collider and len(all_indices) >= 3:
        var bvh = Bvh8MeshCollider.build(all_verts, all_indices)
        var bvh_slab = encode_bvh8_collider_slab(bvh)
        bundle.chunks.append(
            FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_BVH8_COLLIDER, ASSET_KIND_MESH, bvh_slab^, comp_mode)
        )

    var has_morph = len(model.morph_names) > 0
    if not has_morph:
        for mi in range(len(model.meshes)):
            if model.meshes[mi].morph_count > 0 or len(model.meshes[mi].morph_positions) > 0:
                has_morph = True
                break
    if len(model.skins) > 0 or len(model.animations) > 0 or has_morph:
        var n_nodes = len(model.nodes)
        var parents = List[Int](length=n_nodes, fill=-1)
        for ni in range(n_nodes):
            for ci in range(len(model.nodes[ni].children)):
                var ch = model.nodes[ni].children[ci]
                if ch >= 0 and ch < n_nodes:
                    parents[ch] = ni
        var rig = FrigRigDef(rel_path)
        for ni in range(n_nodes):
            ref nd = model.nodes[ni]
            rig.joints.append(
                FrigJointDef(nd.name, parents[ni], nd.base_translation, nd.base_rotation, nd.base_scale)
            )
        var rig_slab = encode_cooked_rig_slab(save_flrig_bytes(rig))
        bundle.chunks.append(
            FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_RIG, ASSET_KIND_MESH, rig_slab^, comp_mode)
        )

    # Emit cooked `.flmat` material descriptors (including USD/FBX `FlmatAsset` refs & PBR scalars)
    var flmat_chunk = encode_flmat_materials_chunk(model, scene_materials)
    if len(flmat_chunk) > 0:
        bundle.chunks.append(
            FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_FLMAT_MATERIALS, ASSET_KIND_RAW, flmat_chunk^, comp_mode)
        )

    # Transcode embedded textures (e.g., extracted from `.usdz` archives) through `cook_png_texture_bundle`
    # so `SUB_ID_EMBEDDED_TEX_BASE + ti` carries cooked mip/BC7/BC5-ready texture slabs with
    # `tex_meta.srgb = False` for non-albedo (normal/roughness/metallic/occlusion) textures (#071).
    var max_embed_tex = min(len(model.textures), 32)
    for ti in range(max_embed_tex):
        ref tex = model.textures[ti]
        if len(tex.encoded) > 0:
            var is_normal_embed = False
            var is_linear_embed = False
            for mi in range(len(model.meshes)):
                ref m = model.meshes[mi]
                if m.normal_orm_texture == ti:
                    is_normal_embed = True
                    is_linear_embed = True
                if m.orm_texture == ti or m.occlusion_texture == ti:
                    is_linear_embed = True
            var emb_path = embedded_texture_paths[ti] if ti < len(embedded_texture_paths) else String()
            if emb_path.byte_length() > 0:
                if _embed_tex_is_normal_path(emb_path):
                    is_normal_embed = True
                    is_linear_embed = True
                elif _embed_tex_is_linear_path(emb_path):
                    is_linear_embed = True
                var emb_base = _basename_lower(emb_path)
                for smi in range(len(scene_materials)):
                    ref sm = scene_materials[smi]
                    if sm.normal_tex.rel_path.byte_length() > 0 and _basename_lower(sm.normal_tex.rel_path) == emb_base:
                        is_normal_embed = True
                        is_linear_embed = True
                    if sm.orm_tex.rel_path.byte_length() > 0 and _basename_lower(sm.orm_tex.rel_path) == emb_base:
                        is_linear_embed = True
            var tex_rel = (
                (rel_path + "#embedded_tex_" + String(ti) + "_nrm.png")
                if is_normal_embed
                else (rel_path + "#embedded_tex_" + String(ti) + ".png")
            )
            var tex_meta = AssetMeta()
            tex_meta.uuid = AssetUuid.from_path(tex_rel)
            tex_meta.asset_kind = ASSET_KIND_TEXTURE
            tex_meta.source_path = tex_rel
            tex_meta.srgb = not is_linear_embed
            tex_meta.generate_mips = True
            tex_meta.tail_first_mip = 0  # Pack entire BC7/BC5 mip chain into single self-contained slab
            tex_meta.max_tex_dim = max(256, meta.max_tex_dim)
            tex_meta.compress_lz4 = meta.compress_lz4
            var cooked_tex = cook_png_texture_bundle(
                tex.encoded, tex_meta, tex_rel, force_normal=is_normal_embed, allow_auto_pool=False
            )
            var payload = (
                cooked_tex.chunks[0].raw_payload.copy()
                if (cooked_tex.valid and len(cooked_tex.chunks) > 0)
                else tex.encoded.copy()
            )
            bundle.chunks.append(
                FlpkBuildChunk(
                    meta.uuid,
                    rel_path,
                    SUB_ID_EMBEDDED_TEX_BASE + UInt16(ti),
                    ASSET_KIND_TEXTURE,
                    payload^,
                    comp_mode,
                )
            )

    bundle.valid = True
    return bundle^


def _downsample_hdr_2x(hdr: List[Vec3], w: Int, h: Int) -> Tuple[List[Vec3], Int, Int]:
    var nw = max(1, w >> 1)
    var nh = max(1, h >> 1)
    var out = List[Vec3](length=nw * nh, fill=Vec3())
    for y in range(nh):
        var y0 = min(h - 1, y * 2)
        var y1 = min(h - 1, y * 2 + 1)
        for x in range(nw):
            var x0 = min(w - 1, x * 2)
            var x1 = min(w - 1, x * 2 + 1)
            out[y * nw + x] = (
                hdr[y0 * w + x0] + hdr[y0 * w + x1] + hdr[y1 * w + x0] + hdr[y1 * w + x1]
            ) * Float32(0.25)
    return (out^, nw, nh)


def _downsample_argb_2x_srgb(pixels: List[UInt32], w: Int, h: Int) -> Tuple[List[UInt32], Int, Int]:
    """2x box filter for sRGB `0xAARRGGBB` textures in physically-correct linear RGB space."""
    var nw = max(1, w >> 1)
    var nh = max(1, h >> 1)
    var out = List[UInt32](length=nw * nh, fill=UInt32(0))
    for y in range(nh):
        var y0 = min(h - 1, y * 2)
        var y1 = min(h - 1, y * 2 + 1)
        for x in range(nw):
            var x0 = min(w - 1, x * 2)
            var x1 = min(w - 1, x * 2 + 1)
            var p0 = pixels[y0 * w + x0]
            var p1 = pixels[y0 * w + x1]
            var p2 = pixels[y1 * w + x0]
            var p3 = pixels[y1 * w + x1]
            var a = (Int((p0 >> 24) & 0xFF) + Int((p1 >> 24) & 0xFF) + Int((p2 >> 24) & 0xFF) + Int((p3 >> 24) & 0xFF) + 2) >> 2
            var r_lin = (
                _srgb_u8_to_linear(Int((p0 >> 16) & 0xFF))
                + _srgb_u8_to_linear(Int((p1 >> 16) & 0xFF))
                + _srgb_u8_to_linear(Int((p2 >> 16) & 0xFF))
                + _srgb_u8_to_linear(Int((p3 >> 16) & 0xFF))
            ) * Float32(0.25)
            var g_lin = (
                _srgb_u8_to_linear(Int((p0 >> 8) & 0xFF))
                + _srgb_u8_to_linear(Int((p1 >> 8) & 0xFF))
                + _srgb_u8_to_linear(Int((p2 >> 8) & 0xFF))
                + _srgb_u8_to_linear(Int((p3 >> 8) & 0xFF))
            ) * Float32(0.25)
            var b_lin = (
                _srgb_u8_to_linear(Int(p0 & 0xFF))
                + _srgb_u8_to_linear(Int(p1 & 0xFF))
                + _srgb_u8_to_linear(Int(p2 & 0xFF))
                + _srgb_u8_to_linear(Int(p3 & 0xFF))
            ) * Float32(0.25)
            var r = _linear_to_srgb_u8(r_lin)
            var g = _linear_to_srgb_u8(g_lin)
            var b = _linear_to_srgb_u8(b_lin)
            out[y * nw + x] = (UInt32(a) << 24) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(b)
    return (out^, nw, nh)


@fieldwise_init
struct _Bc5StripEncodeCtx(Copyable, ImplicitlyCopyable, Movable):
    var norms_ptr: Int
    var out_ptr: Int
    var width: Int
    var height: Int
    var strip_block_rows: Int
    var bw: Int
    var bh: Int


def _bc5_strip_encode_worker(ctx_addr: Int, strip_idx: Int):
    ref c = Pointer[_Bc5StripEncodeCtx, ImmAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var by0 = strip_idx * c.strip_block_rows
    var by1 = min(c.bh, by0 + c.strip_block_rows)
    if by0 >= by1:
        return
    var y0 = by0 * 4
    var y1 = min(c.height, by1 * 4)
    var sh = y1 - y0
    var src = Pointer[Vec3, ImmAnyOrigin](unsafe_from_address=c.norms_ptr)
    var strip_n = List[Vec3](capacity=c.width * sh)
    var base_px = y0 * c.width
    for i in range(c.width * sh):
        strip_n.append(src[unsafe_offset=base_px + i])
    var enc = encode_bc5_normals(strip_n, c.width, sh)
    var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=c.out_ptr)
    var out_off = by0 * c.bw * 16
    for i in range(len(enc)):
        dst[unsafe_offset=out_off + i] = enc[i]


def _encode_bc7_parallel(pixels: List[UInt32], w: Int, h: Int, pool_addr: Int) -> List[UInt8]:
    """Routes live BC7 texture cooking directly through `encode_bc7_rgba_simd` + `JobPool` (#066)."""
    if pool_addr != 0:
        ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_addr)[unsafe_offset=0]
        if pool.allocated() and pool.workers > 0:
            return encode_bc7_rgba_simd(pixels, w, h, pool, multi_mode=True)
    return encode_bc7_rgba(pixels, w, h, multi_mode=True)


def _encode_bc5_parallel(norms: List[Vec3], w: Int, h: Int, pool_addr: Int) -> List[UInt8]:
    var bw = max(1, (w + 3) // 4)
    var bh = max(1, (h + 3) // 4)
    if pool_addr == 0 or bh < 4 or bw * bh < 16:
        return encode_bc5_normals(norms, w, h)
    ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_addr)[unsafe_offset=0]
    if not pool.allocated() or pool.workers <= 0:
        return encode_bc5_normals(norms, w, h)
    var n_strips = min(bh, max(2, pool.workers * 2))
    var strip_bh = (bh + n_strips - 1) // n_strips
    var actual_strips = (bh + strip_bh - 1) // strip_bh
    var out = List[UInt8](length=bw * bh * 16, fill=UInt8(0))
    var ctx = _Bc5StripEncodeCtx(
        Int(norms.unsafe_ptr()), Int(out.unsafe_ptr()), w, h, strip_bh, bw, bh
    )
    run_parallel_ctx(pool, actual_strips, ctx, _bc5_strip_encode_worker)
    var _ka = len(norms) + Int(out.unsafe_ptr())
    _ = _ka
    return out^


comptime COOK_TEX_BC: Int = 0
comptime COOK_TEX_ASTC_4x4: Int = 1
comptime COOK_TEX_ETC2: Int = 2


def cook_png_texture_bundle_with_pool(
    png_bytes: List[UInt8],
    meta: AssetMeta,
    rel_path: String,
    mut pool: JobPool,
    force_normal: Bool = False,
    ktx2_target: Int = KTX2_TARGET_NATIVE,
    cook_tex_target: Int = COOK_TEX_BC,
) -> CookedAssetBundle:
    """Parallel `JobPool`-backed PNG/JPEG/KTX2 -> BC7/BC5/ASTC 4x4/ETC2 mip-chain cooker (#066/#068)."""
    return _cook_png_texture_bundle_impl(
        png_bytes, meta, rel_path, force_normal, Int(Pointer(to=pool)), ktx2_target, cook_tex_target
    )


def cook_png_texture_bundle(
    png_bytes: List[UInt8],
    meta: AssetMeta,
    rel_path: String,
    force_normal: Bool = False,
    allow_auto_pool: Bool = True,
    ktx2_target: Int = KTX2_TARGET_NATIVE,
    cook_tex_target: Int = COOK_TEX_BC,
) -> CookedAssetBundle:
    """Cooks a `.png` / `.jpg` / `.jpeg` / `.ktx2` into streamable `BC7` / `BC5` / `BC6H` / `ASTC 4x4` / `ETC2` mip
    sub-chunks (`sub_id = 0` tail + `1..15` high-res mips), parallelizing KTX2 GPU transcoding
    (`decode_ktx2_gpu_with_pool`) and BC7 (`encode_bc7_rgba_simd`)/BC5 block encoding over `JobPool` (#066/#068)."""
    if allow_auto_pool and (is_ktx2_magic(png_bytes) or len(png_bytes) >= 512):
        var pool = JobPool()
        var n_w = min(8, max(2, default_worker_count()))
        if pool.allocate() and pool.start(n_w):
            var res = _cook_png_texture_bundle_impl(
                png_bytes, meta, rel_path, force_normal, Int(Pointer(to=pool)), ktx2_target, cook_tex_target
            )
            pool.stop()
            return res^
    return _cook_png_texture_bundle_impl(png_bytes, meta, rel_path, force_normal, 0, ktx2_target, cook_tex_target)


def _cook_png_texture_bundle_impl(
    png_bytes: List[UInt8],
    meta: AssetMeta,
    rel_path: String,
    force_normal: Bool,
    pool_addr: Int,
    ktx2_target: Int = KTX2_TARGET_NATIVE,
    cook_tex_target: Int = COOK_TEX_BC,
) -> CookedAssetBundle:
    var bundle = CookedAssetBundle()
    bundle.uuid = meta.uuid
    bundle.rel_path = rel_path
    bundle.asset_kind = ASSET_KIND_TEXTURE
    var comp_mode = CHUNK_COMP_LZ4 if meta.compress_lz4 else CHUNK_COMP_NONE

    # Fast zero-round-trip parallel KTX2 GPU mip-chain cook path (`decode_ktx2_gpu_with_pool`, #066).
    if is_ktx2_magic(png_bytes):
        var eff_target = ktx2_target
        if eff_target == KTX2_TARGET_NATIVE:
            if cook_tex_target == COOK_TEX_ASTC_4x4:
                eff_target = KTX2_TARGET_ASTC_4X4
            elif cook_tex_target == COOK_TEX_ETC2:
                eff_target = KTX2_TARGET_ETC2
            else:
                eff_target = select_ktx2_gpu_target(supports_bc=True)
        var gpu = (
            decode_ktx2_gpu_with_pool(
                png_bytes,
                eff_target,
                Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_addr)[unsafe_offset=0],
            )
            if pool_addr != 0
            else decode_ktx2_gpu(png_bytes, eff_target)
        )
        if gpu.valid and len(gpu.mips) > 0:
            var cooked_fmt = UInt8(0)
            var direct_gpu = False
            if gpu.vk_format == VK_FORMAT_BC7_SRGB:
                cooked_fmt = TEX_FMT_BC7_SRGB
                direct_gpu = True
            elif gpu.vk_format == VK_FORMAT_BC7_UNORM:
                cooked_fmt = TEX_FMT_BC7_SRGB if meta.srgb else TEX_FMT_BC7_UNORM
                direct_gpu = True
            elif gpu.vk_format == VK_FORMAT_BC5_UNORM:
                cooked_fmt = TEX_FMT_BC5_UNORM
                direct_gpu = True
            elif gpu.vk_format == VK_FORMAT_BC6H_UFLOAT_BLOCK:
                cooked_fmt = TEX_FMT_BC6H_UFLOAT
                direct_gpu = True
            elif gpu.vk_format == VK_FORMAT_ASTC_4x4_SRGB_BLOCK or gpu.vk_format == VK_FORMAT_ASTC_4x4_UNORM_BLOCK:
                cooked_fmt = TEX_FMT_ASTC_4x4_SRGB if meta.srgb else TEX_FMT_ASTC_4x4_UNORM
                direct_gpu = True
            elif (
                gpu.vk_format == VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK
                or gpu.vk_format == VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK
                or gpu.vk_format == VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK
                or gpu.vk_format == VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK
            ):
                cooked_fmt = TEX_FMT_ETC2_RGBA8_SRGB if meta.srgb else TEX_FMT_ETC2_RGBA8_UNORM
                direct_gpu = True
            if direct_gpu:
                var mips_k = List[List[UInt8]](capacity=min(15, len(gpu.mips)))
                var n_m = min(15, len(gpu.mips))
                for mi in range(n_m):
                    mips_k.append(gpu.mips[mi].data.copy())
                var tf = min(max(0, len(mips_k) - 1), meta.tail_first_mip)
                var tail_slab = encode_texture_tail_slab(gpu.width, gpu.height, cooked_fmt, tf, mips_k)
                bundle.chunks.append(
                    FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_PRIMARY_OR_TAIL, ASSET_KIND_TEXTURE, tail_slab^, comp_mode)
                )
                for m in range(tf):
                    var mcopy = mips_k[m].copy()
                    bundle.chunks.append(
                        FlpkBuildChunk(meta.uuid, rel_path, mip_to_sub_id(m), ASSET_KIND_TEXTURE, mcopy^, comp_mode)
                    )
                bundle.valid = True
                return bundle^

    var img = decode_image_auto(png_bytes, max(256, meta.max_tex_dim))
    if not img.valid or img.width <= 0 or img.height <= 0:
        bundle.error = "failed to decode image: " + rel_path
        return bundle^

    var is_normal = (
        force_normal
        or rel_path.endswith("_normal.png")
        or rel_path.endswith("_nrm.png")
        or rel_path.endswith("_normal.jpg")
        or rel_path.endswith("_nrm.jpg")
        or rel_path.endswith("_normal.jpeg")
        or rel_path.endswith("_nrm.jpeg")
    )
    var mips = List[List[UInt8]]()
    var cw = img.width
    var ch = img.height

    if is_normal:
        var cur_n = List[Vec3](capacity=cw * ch)
        for p in img.pixels:
            var nx = (Float32((p >> 16) & 0xFF) / Float32(255.0)) * Float32(2.0) - Float32(1.0)
            var ny = (Float32((p >> 8) & 0xFF) / Float32(255.0)) * Float32(2.0) - Float32(1.0)
            var nz = (Float32(p & 0xFF) / Float32(255.0)) * Float32(2.0) - Float32(1.0)
            cur_n.append(Vec3(nx, ny, max(Float32(0.01), nz)).normalized())
        var nrm_fmt = TEX_FMT_BC5_UNORM
        if cook_tex_target == COOK_TEX_ASTC_4x4:
            nrm_fmt = TEX_FMT_ASTC_4x4_UNORM
        elif cook_tex_target == COOK_TEX_ETC2:
            nrm_fmt = TEX_FMT_ETC2_RGBA8_UNORM
        while len(mips) < 15:
            if cook_tex_target == COOK_TEX_ASTC_4x4 or cook_tex_target == COOK_TEX_ETC2:
                var nrm_px = List[UInt32](capacity=cw * ch)
                for ni in range(len(cur_n)):
                    ref nv = cur_n[ni]
                    var rb = UInt32(max(0, min(255, Int((nv.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)))))
                    var gb = UInt32(max(0, min(255, Int((nv.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)))))
                    var bb = UInt32(max(0, min(255, Int((nv.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)))))
                    nrm_px.append(UInt32(0xFF000000) | (rb << 16) | (gb << 8) | bb)
                if cook_tex_target == COOK_TEX_ASTC_4x4:
                    mips.append(encode_astc_4x4_rgba(nrm_px, cw, ch))
                else:
                    mips.append(encode_etc2_rgba(nrm_px, cw, ch))
            else:
                mips.append(_encode_bc5_parallel(cur_n, cw, ch, pool_addr))
            if (not meta.generate_mips) or (cw <= 4 and ch <= 4):
                break
            var ds = downsample_normals_2x(cur_n, cw, ch)
            cur_n = ds[0].copy()
            cw = ds[1]
            ch = ds[2]
        var tf = min(max(0, len(mips) - 1), meta.tail_first_mip)
        var tail_slab = encode_texture_tail_slab(img.width, img.height, nrm_fmt, tf, mips)
        bundle.chunks.append(FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_PRIMARY_OR_TAIL, ASSET_KIND_TEXTURE, tail_slab^, comp_mode))
        for m in range(tf):
            var mcopy = mips[m].copy()
            bundle.chunks.append(FlpkBuildChunk(meta.uuid, rel_path, mip_to_sub_id(m), ASSET_KIND_TEXTURE, mcopy^, comp_mode))
    elif cook_tex_target == COOK_TEX_ASTC_4x4 or cook_tex_target == COOK_TEX_ETC2:
        var cur_px = img.pixels.copy()
        while len(mips) < 15:
            if cook_tex_target == COOK_TEX_ASTC_4x4:
                mips.append(encode_astc_4x4_rgba(cur_px, cw, ch))
            else:
                mips.append(encode_etc2_rgba(cur_px, cw, ch))
            if (not meta.generate_mips) or (cw <= 4 and ch <= 4):
                break
            var ds = _downsample_argb_2x_srgb(cur_px, cw, ch) if meta.srgb else downsample_argb_2x(cur_px, cw, ch)
            cur_px = ds[0].copy()
            cw = ds[1]
            ch = ds[2]
        var fmt = (
            (TEX_FMT_ASTC_4x4_SRGB if meta.srgb else TEX_FMT_ASTC_4x4_UNORM)
            if cook_tex_target == COOK_TEX_ASTC_4x4
            else (TEX_FMT_ETC2_RGBA8_SRGB if meta.srgb else TEX_FMT_ETC2_RGBA8_UNORM)
        )
        var tf = min(max(0, len(mips) - 1), meta.tail_first_mip)
        var tail_slab = encode_texture_tail_slab(img.width, img.height, fmt, tf, mips)
        bundle.chunks.append(FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_PRIMARY_OR_TAIL, ASSET_KIND_TEXTURE, tail_slab^, comp_mode))
        for m in range(tf):
            var mcopy = mips[m].copy()
            bundle.chunks.append(FlpkBuildChunk(meta.uuid, rel_path, mip_to_sub_id(m), ASSET_KIND_TEXTURE, mcopy^, comp_mode))
    else:
        var cur_px = img.pixels.copy()
        while len(mips) < 15:
            mips.append(_encode_bc7_parallel(cur_px, cw, ch, pool_addr))
            if (not meta.generate_mips) or (cw <= 4 and ch <= 4):
                break
            var ds = _downsample_argb_2x_srgb(cur_px, cw, ch) if meta.srgb else downsample_argb_2x(cur_px, cw, ch)
            cur_px = ds[0].copy()
            cw = ds[1]
            ch = ds[2]
        var fmt = TEX_FMT_BC7_SRGB if meta.srgb else TEX_FMT_BC7_UNORM
        var tf = min(max(0, len(mips) - 1), meta.tail_first_mip)
        var tail_slab = encode_texture_tail_slab(img.width, img.height, fmt, tf, mips)
        bundle.chunks.append(FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_PRIMARY_OR_TAIL, ASSET_KIND_TEXTURE, tail_slab^, comp_mode))
        for m in range(tf):
            var mcopy = mips[m].copy()
            bundle.chunks.append(FlpkBuildChunk(meta.uuid, rel_path, mip_to_sub_id(m), ASSET_KIND_TEXTURE, mcopy^, comp_mode))

    bundle.valid = True
    return bundle^


def cook_hdr_texture_bundle(
    hdr_bytes: List[UInt8],
    meta: AssetMeta,
    rel_path: String,
) -> CookedAssetBundle:
    """Cooks a `.hdr` / `.exr` into streamable `BC6H_UFLOAT` mip sub-chunks (`sub_id = 0` tail + `1..15` high-res mips)."""
    var bundle = CookedAssetBundle()
    bundle.uuid = meta.uuid
    bundle.rel_path = rel_path
    bundle.asset_kind = ASSET_KIND_HDR

    var hdr = decode_hdr_or_exr(hdr_bytes)
    if not hdr.valid or hdr.width <= 0 or hdr.height <= 0:
        bundle.error = "failed to decode HDR/EXR: " + rel_path
        return bundle^

    var mips = List[List[UInt8]]()
    var cur_px = hdr.pixels.copy()
    var cw = hdr.width
    var ch = hdr.height
    while len(mips) < 15:
        mips.append(encode_bc6h_hdr(cur_px, cw, ch, partitioned=False))
        if (not meta.generate_mips) or (cw <= 4 and ch <= 4):
            break
        var ds = _downsample_hdr_2x(cur_px, cw, ch)
        cur_px = ds[0].copy()
        cw = ds[1]
        ch = ds[2]

    var comp_mode = CHUNK_COMP_LZ4 if meta.compress_lz4 else CHUNK_COMP_NONE
    var tf = min(max(0, len(mips) - 1), meta.tail_first_mip)
    var tail_slab = encode_texture_tail_slab(hdr.width, hdr.height, TEX_FMT_BC6H_UFLOAT, tf, mips)
    bundle.chunks.append(FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_PRIMARY_OR_TAIL, ASSET_KIND_HDR, tail_slab^, comp_mode))
    for m in range(tf):
        var mcopy = mips[m].copy()
        bundle.chunks.append(FlpkBuildChunk(meta.uuid, rel_path, mip_to_sub_id(m), ASSET_KIND_HDR, mcopy^, comp_mode))
    bundle.valid = True
    return bundle^


def cook_ttf_font_bundle(
    ttf_bytes: List[UInt8],
    meta: AssetMeta,
    rel_path: String,
) -> CookedAssetBundle:
    var bundle = CookedAssetBundle()
    bundle.uuid = meta.uuid
    bundle.rel_path = rel_path
    bundle.asset_kind = ASSET_KIND_FONT

    var face = TrueTypeFont()
    var copy_b = ttf_bytes.copy()
    if not face.load_bytes(copy_b^):
        bundle.error = "invalid TrueType font: " + rel_path
        return bundle^
    try:
        var baked = bake_font(face, default_charset(), 32, 4, atlas_width=512)
        var dsf = dsf_bytes(baked)
        bundle.chunks.append(
            FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_PRIMARY_OR_TAIL, ASSET_KIND_FONT, dsf^, CHUNK_COMP_LZ4)
        )
        bundle.chunks.append(
            FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_FONT_OUTLINES, ASSET_KIND_FONT, ttf_bytes.copy(), CHUNK_COMP_LZ4)
        )
        bundle.valid = True
    except:
        bundle.error = "SDF bake failed: " + rel_path
    return bundle^


def cook_wav_audio_bundle(
    wav_bytes: List[UInt8],
    meta: AssetMeta,
    rel_path: String,
) -> CookedAssetBundle:
    var bundle = CookedAssetBundle()
    bundle.uuid = meta.uuid
    bundle.rel_path = rel_path
    bundle.asset_kind = ASSET_KIND_AUDIO

    var clip = decode_wav(wav_bytes)
    if not clip.valid or clip.channels <= 0 or clip.sample_rate <= 0:
        bundle.error = "invalid RIFF/WAVE file: " + rel_path
        return bundle^
    var slab = encode_audio_pcm_slab(clip.channels, clip.sample_rate, clip.samples)
    bundle.chunks.append(
        FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_PRIMARY_OR_TAIL, ASSET_KIND_AUDIO, slab^, CHUNK_COMP_NONE)
    )
    bundle.chunks.append(FlpkBuildChunk(
        meta.uuid, rel_path, SUB_ID_AUDIO_PAGE_HASHES, ASSET_KIND_AUDIO, encode_audio_page_hashes(bundle.chunks[0].raw_payload),
    ))
    bundle.valid = True
    return bundle^


def _cook_glb(source_bytes: List[UInt8], meta: AssetMeta, rel_path: String) -> CookedAssetBundle:
    var mdl = parse_native_glb(source_bytes, rel_path)
    if not mdl.loaded():
        var bad = CookedAssetBundle()
        bad.error = "invalid GLB: " + rel_path
        return bad^
    var bundle = cook_native_model_bundle(mdl, meta, rel_path)
    if bundle.valid:
        bundle.chunks.append(FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_SOURCE_GLB,
            ASSET_KIND_MESH, source_bytes.copy(), CHUNK_COMP_LZ4))
    return bundle^


def cook_single_source_bytes(
    source_bytes: List[UInt8],
    meta: AssetMeta,
    rel_path: String,
    source_path: String = "",
    model_cache_dir: String = "",
    allow_auto_pool: Bool = True,
) -> CookedAssetBundle:
    if rel_path.endswith(".flmodel"):
        try:
            var model = model_from_recipe_bytes(source_bytes)
            var bundle = CookedAssetBundle()
            var slab_path = String("")
            if model_cache_dir:
                var recipe = String(from_utf8=source_bytes.copy())
                var key = compute_cook_cache_key(model_mesh_inputs(recipe), meta, source_path)
                slab_path = model_cache_dir + "/" + key + ".flmodel-slabs"
                bundle = _load_bundle_from_cache(slab_path, rel_path)
            if not bundle.valid:
                bundle = cook_native_model_bundle(model, meta, rel_path)
                if bundle.valid and slab_path:
                    _ = _save_bundle_to_cache(slab_path, bundle)
            if bundle.valid:
                var glb = encode_native_glb(model)
                bundle.chunks.append(FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_SOURCE_GLB, ASSET_KIND_MESH, glb^, CHUNK_COMP_LZ4))
                bundle.chunks.append(FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_MODEL_SOURCE, ASSET_KIND_MESH, source_bytes.copy(), CHUNK_COMP_LZ4))
            return bundle^
        except e:
            var bad = CookedAssetBundle()
            bad.error = rel_path + ": " + String(e)
            return bad^
    if rel_path.endswith(".gltf") and (len(source_bytes) < 4 or little_u32(source_bytes, 0) != 0x46546C67):
        var dependencies = List[String]()
        try:
            var embedded = embed_gltf(source_bytes, source_path if source_path else rel_path, dependencies)
            return _cook_glb(embedded, meta, rel_path)
        except err:
            var bad = CookedAssetBundle()
            bad.error = String(err)
            return bad^
    if (
        rel_path.endswith(".usda")
        or rel_path.endswith(".usdc")
        or rel_path.endswith(".usdz")
        or rel_path.endswith(".fbx")
    ):
        var scene = import_fbx_binary(source_bytes) if rel_path.endswith(".fbx") else (
            import_usdz(source_bytes) if rel_path.endswith(".usdz") else (
                import_usdc(source_bytes) if rel_path.endswith(".usdc") else import_usda(String(unsafe_from_utf8=source_bytes))
            )
        )
        if not scene.valid or len(scene.model.meshes) == 0:
            var bad = CookedAssetBundle()
            bad.error = "failed to decode USD/FBX mesh asset: " + rel_path
            return bad^
        var bundle = cook_native_model_bundle(
            scene.model, meta, rel_path, scene.materials, scene.embedded_texture_paths
        )
        if bundle.valid:
            var glb = encode_native_glb(scene.model)
            bundle.chunks.append(
                FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_SOURCE_GLB, ASSET_KIND_MESH, glb^, CHUNK_COMP_LZ4)
            )
        return bundle^
    if meta.asset_kind == ASSET_KIND_MESH or rel_path.endswith(".glb") or rel_path.endswith(".gltf"):
        return _cook_glb(source_bytes, meta, rel_path)
    if (
        meta.asset_kind == ASSET_KIND_TEXTURE
        or rel_path.endswith(".png")
        or rel_path.endswith(".jpg")
        or rel_path.endswith(".jpeg")
        or rel_path.endswith(".ktx2")
    ):
        return cook_png_texture_bundle(source_bytes, meta, rel_path, allow_auto_pool=allow_auto_pool)
    if meta.asset_kind == ASSET_KIND_HDR or rel_path.endswith(".hdr") or rel_path.endswith(".exr"):
        return cook_hdr_texture_bundle(source_bytes, meta, rel_path)
    if meta.asset_kind == ASSET_KIND_FONT or rel_path.endswith(".ttf"):
        return cook_ttf_font_bundle(source_bytes, meta, rel_path)
    if meta.asset_kind == ASSET_KIND_AUDIO or rel_path.endswith(".wav"):
        return cook_wav_audio_bundle(source_bytes, meta, rel_path)
    if rel_path.endswith(".flrig"):
        try:
            _ = load_flrig_bytes(source_bytes)
            var rig_bundle = CookedAssetBundle()
            rig_bundle.uuid = meta.uuid
            rig_bundle.rel_path = rel_path
            rig_bundle.asset_kind = ASSET_KIND_RAW
            var rig_comp = CHUNK_COMP_LZ4 if meta.compress_lz4 else CHUNK_COMP_NONE
            var raw_copy = source_bytes.copy()
            rig_bundle.chunks.append(
                FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_PRIMARY_OR_TAIL, ASSET_KIND_RAW, raw_copy^, rig_comp)
            )
            var rig_slab = encode_cooked_rig_slab(source_bytes)
            rig_bundle.chunks.append(
                FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_RIG, ASSET_KIND_RAW, rig_slab^, rig_comp)
            )
            rig_bundle.valid = True
            return rig_bundle^
        except:
            pass
    var raw_bundle = CookedAssetBundle()
    raw_bundle.uuid = meta.uuid
    raw_bundle.rel_path = rel_path
    raw_bundle.asset_kind = ASSET_KIND_RAW
    var copy_raw = source_bytes.copy()
    var comp_mode = CHUNK_COMP_LZ4 if (
        meta.compress_lz4
        or rel_path.endswith(".flscn")
        or rel_path.endswith(".flprefab")
        or rel_path.endswith(".flmat")
        or rel_path.endswith(".json")
    ) else CHUNK_COMP_NONE
    # QOA is frame-compressed already and supports random access in the pack.
    if rel_path.endswith(".qoa"):
        comp_mode = CHUNK_COMP_NONE
    raw_bundle.chunks.append(
        FlpkBuildChunk(meta.uuid, rel_path, SUB_ID_PRIMARY_OR_TAIL, ASSET_KIND_RAW, copy_raw^, comp_mode)
    )
    if rel_path.endswith(".qoa"):
        raw_bundle.chunks.append(FlpkBuildChunk(
            meta.uuid, rel_path, SUB_ID_AUDIO_PAGE_HASHES, ASSET_KIND_AUDIO, encode_audio_page_hashes(source_bytes),
        ))
    raw_bundle.valid = True
    return raw_bundle^


# ============================================================================
# 3. Parallel `JobPool` Workspace Cooker (`cook_workspace`)
# ============================================================================

struct ProceduralCookItem(Copyable, Movable):
    """Optional in-memory procedural `NativeModel` input cooked alongside workspace files."""
    var rel_path: String
    var model: NativeModel
    var build_lods: Bool
    var build_collider: Bool

    def __init__(
        out self,
        rel_path: String,
        var model: NativeModel,
        build_lods: Bool = True,
        build_collider: Bool = True,
    ):
        self.rel_path = rel_path
        self.model = model^
        self.build_lods = build_lods
        self.build_collider = build_collider


struct _CookTaskSlot(Movable):
    var full_path: String
    var rel_path: String
    var default_kind: UInt8
    var cache_dir: String
    var force_recook: Bool
    var is_procedural: Bool
    var proc_model: NativeModel
    var proc_lods: Bool
    var proc_collider: Bool
    var source_hash: UInt64
    var settings_hash: UInt64
    var was_cache_hit: Bool
    var result: CookedAssetBundle

    def __init__(
        out self,
        full_path: String,
        rel_path: String,
        default_kind: UInt8,
        cache_dir: String,
        force_recook: Bool,
    ):
        self.full_path = full_path
        self.rel_path = rel_path
        self.default_kind = default_kind
        self.cache_dir = cache_dir
        self.force_recook = force_recook
        self.is_procedural = False
        self.proc_model = NativeModel()
        self.proc_lods = True
        self.proc_collider = True
        self.source_hash = 0
        self.settings_hash = 0
        self.was_cache_hit = False
        self.result = CookedAssetBundle()


struct _CookParallelCtx(Movable):
    var tasks: List[_CookTaskSlot]

    def __init__(out self, var tasks: List[_CookTaskSlot]):
        self.tasks = tasks^

    @always_inline
    def keep_alive(self):
        var anchor = Int(self.tasks.unsafe_ptr())
        _ = anchor


def _cook_worker_body(ctx_addr: Int, task_idx: Int):
    ref ctx = Pointer[_CookParallelCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref slot = ctx.tasks[task_idx]

    if slot.is_procedural:
        var meta = AssetMeta()
        meta.uuid = AssetUuid.from_path(slot.rel_path)
        meta.asset_kind = ASSET_KIND_MESH
        meta.build_lods = slot.proc_lods
        meta.build_collider = slot.proc_collider
        meta.source_path = slot.rel_path

        # Deterministic content key over FULL procedural mesh geometry (all positions, normals, UVs, indices)
        var geom_h = UInt64(0xCBF29CE484222325)
        var prime = UInt64(0x100000001B3)
        var total_pos = 0
        var total_idx = 0
        for mi in range(len(slot.proc_model.meshes)):
            ref m = slot.proc_model.meshes[mi]
            total_pos += len(m.positions)
            total_idx += len(m.indices)
            geom_h ^= UInt64(len(m.positions))
            geom_h *= prime
            for pi in range(len(m.positions)):
                var bits = UInt64(bitcast[DType.uint32, 1](m.positions[pi]))
                geom_h ^= bits
                geom_h *= prime
            geom_h ^= UInt64(len(m.normals))
            geom_h *= prime
            for ni in range(len(m.normals)):
                var bits = UInt64(bitcast[DType.uint32, 1](m.normals[ni]))
                geom_h ^= bits
                geom_h *= prime
            geom_h ^= UInt64(len(m.texcoords))
            geom_h *= prime
            for ui in range(len(m.texcoords)):
                var bits = UInt64(bitcast[DType.uint32, 1](m.texcoords[ui]))
                geom_h ^= bits
                geom_h *= prime
            geom_h ^= UInt64(len(m.indices))
            geom_h *= prime
            for ii in range(len(m.indices)):
                geom_h ^= UInt64(m.indices[ii])
                geom_h *= prime
        var sig_bytes = List[UInt8](capacity=20)
        for sh in range(8):
            sig_bytes.append(UInt8((geom_h >> UInt64(sh * 8)) & UInt64(0xFF)))
        for sh in range(4):
            sig_bytes.append(UInt8((total_pos >> (sh * 8)) & 0xFF))
        for sh in range(4):
            sig_bytes.append(UInt8((total_idx >> (sh * 8)) & 0xFF))
        for sh in range(4):
            sig_bytes.append(UInt8((len(slot.proc_model.meshes) >> (sh * 8)) & 0xFF))
        var key = compute_cook_cache_key(sig_bytes, meta)
        var cache_file = slot.cache_dir + "/" + key + ".flcook"
        if not slot.force_recook:
            var cached = _load_bundle_from_cache(cache_file, slot.rel_path)
            if cached.valid:
                slot.was_cache_hit = True
                slot.result = cached^
                return
        var cooked = cook_native_model_bundle(slot.proc_model, meta, slot.rel_path)
        if cooked.valid:
            _ = _save_bundle_to_cache(cache_file, cooked)
        slot.result = cooked^
        return

    var raw_src_bytes = List[UInt8]()
    if not _read_raw_cook_source(slot.full_path, slot.default_kind, raw_src_bytes):
        slot.result.error = "missing, empty or unreadable source: " + slot.full_path
        return
    var meta = load_or_init_flmeta(slot.full_path, slot.rel_path, slot.default_kind, persist_if_missing=False)
    slot.source_hash = _cook_source_preimage_hash(raw_src_bytes, slot.full_path)
    slot.settings_hash = meta.settings_hash()
    # Canonical DDC key over raw source + external glTF deps — 100% identical to `AssetServer` (#068).
    var key = compute_cook_cache_key(raw_src_bytes, meta, slot.full_path)
    var cache_file = slot.cache_dir + "/" + key + ".flcook"
    if not slot.force_recook:
        var cached = _load_bundle_from_cache(cache_file, slot.rel_path)
        if cached.valid:
            slot.was_cache_hit = True
            slot.result = cached^
            return

    var cooked = cook_single_source_bytes(
        raw_src_bytes,
        meta,
        slot.rel_path,
        source_path=slot.full_path,
        model_cache_dir=String("") if slot.force_recook else slot.cache_dir,
        allow_auto_pool=False,
    )
    if cooked.valid:
        _ = _save_bundle_to_cache(cache_file, cooked)
    slot.result = cooked^


def _classify_asset_ext(name: String) -> Tuple[Bool, UInt8]:
    if name.endswith(".flmeta"):
        return (False, ASSET_KIND_RAW)
    if (
        name.endswith(".glb")
        or name.endswith(".gltf")
        or name.endswith(".flmodel")
        or name.endswith(".usda")
        or name.endswith(".usdc")
        or name.endswith(".usdz")
        or name.endswith(".fbx")
    ):
        return (True, ASSET_KIND_MESH)
    if name.endswith(".png") or name.endswith(".jpg") or name.endswith(".jpeg") or name.endswith(".ktx2"):
        return (True, ASSET_KIND_TEXTURE)
    if name.endswith(".hdr") or name.endswith(".exr"):
        return (True, ASSET_KIND_HDR)
    if name.endswith(".ttf"):
        return (True, ASSET_KIND_FONT)
    if name.endswith(".wav") or name.endswith(".ogg"):
        return (True, ASSET_KIND_AUDIO)
    if (
        name.endswith(".flscn")
        or name.endswith(".flscnb")
        or name.endswith(".flprefab")
        or name.endswith(".flmat")
        or name.endswith(".flanim")
        or name.endswith(".flclip")
        or name.endswith(".flrig")
        or name.endswith(".flseq")
        or name.endswith(".flvfx")
        or name.endswith(".flook")
        or name.endswith(".fldlg")
        or name.endswith(".flquest")
        or name.endswith(".flitems")
        or name.endswith(".json")
        or name.endswith(".qoa")
    ):
        return (True, ASSET_KIND_RAW)
    return (False, ASSET_KIND_RAW)


comptime MAX_COOK_DEPTH: Int = 64


def _strip_trailing_slashes(path: String) -> String:
    var out = path
    while out.byte_length() > 1 and out.as_bytes()[out.byte_length() - 1] == 47:
        var trimmed = String(out[byte=0 : out.byte_length() - 1])
        out = trimmed^
    return out^


def _is_dir(path: String) -> Bool:
    var clean = _strip_trailing_slashes(path)
    if is_symlink(clean):
        return False
    var ds = os_opendir(clean)
    var ok = ds.is_open()
    ds.close()
    return ok


def _collect_workspace_sources(
    cur_dir: String,
    rel_prefix: String,
    mut out_full: List[String],
    mut out_rel: List[String],
    mut out_kinds: List[UInt8],
    depth: Int = 0,
):
    if depth >= MAX_COOK_DEPTH:
        return
    var names = list_directory(cur_dir)
    for name in names:
        var full = (cur_dir + "/" + name) if cur_dir != "/" else ("/" + name)
        if is_symlink(full):
            continue
        var rel = (rel_prefix + "/" + name) if rel_prefix.byte_length() > 0 else name
        if _is_dir(full):
            _collect_workspace_sources(full, rel, out_full, out_rel, out_kinds, depth + 1)
        else:
            var cls = _classify_asset_ext(name)
            if cls[0]:
                out_full.append(full)
                out_rel.append(rel)
                out_kinds.append(cls[1])


def _read_raw_cook_source(path: String, kind: UInt8, mut data: List[UInt8]) -> Bool:
    """Reads raw on-disk source bytes without mutating `.gltf` into embedded GLB so DDC preimage
    hashing matches `AssetServer` (`lookup_or_cook_ddc`) identically (#068)."""
    var size = file_stamp(path)[0]
    data = read_bytes(path)
    if size == 0 and len(data) == 0 and kind == ASSET_KIND_RAW:
        var fd = open_read(path)
        if fd >= 0:
            close_fd(fd)
            return True
    if size <= 0 or len(data) != size:
        return False
    return True


def _cook_source_preimage_hash(raw_bytes: List[UInt8], full_path: String) -> UInt64:
    """Hashes raw source bytes plus any external `.gltf`/`.usda`/JSON dependency payloads identically to DDC key preimage."""
    if not _has_external_dep_source(full_path):
        return hash_list(raw_bytes)
    var pre = raw_bytes.copy()
    _append_external_deps_to_hash(raw_bytes, full_path, pre)
    return hash_list(pre)


def _read_cook_source(path: String, kind: UInt8, mut data: List[UInt8]) -> Bool:
    if not _read_raw_cook_source(path, kind, data):
        return False
    if path.endswith(".gltf"):
        var files = List[String]()
        try:
            data = embed_gltf(data, path, files)
        except err:
            print("[Flint glTF]", path, err)
            return False
    return True


def _workspace_signature(
    rel_paths: List[String], hashes: List[Tuple[UInt64, UInt64]], page_align: Bool
) -> UInt64:
    var w = BlobWriter()
    w.u32(COOKER_V2_VERSION)
    w.boolean(page_align)
    for i in range(len(rel_paths)):
        w.text(rel_paths[i])
        w.u64(hashes[i][0])
        w.u64(hashes[i][1])
    return hash_list(w.data)


def _file_stat_tuple(path: String) -> Tuple[Int, Int, Int, Int]:
    """Returns `(size, mtime_ns, ctime_ns, inode)` from `stat(2)` on Linux, or cross-OS `file_stamp`."""
    if path.byte_length() == 0:
        return (-1, 0, 0, 0)
    comptime if CompilationTarget.is_linux():
        var owned = path
        var buf = List[UInt8](length=256, fill=0)
        if external_call["stat", Int32](owned.as_c_string_span(), buf.unsafe_ptr()) != 0:
            _ = len(buf)
            return (-1, 0, 0, 0)
        var words = Pointer[Int64, origin=MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr()))
        var ino = Int(words[unsafe_offset=1])    # st_ino at byte 8 (x86_64 & aarch64)
        var size = Int(words[unsafe_offset=6])   # st_size at byte 48 (x86_64 & aarch64)
        var mtime = Int(words[unsafe_offset=11]) * 1000000000 + Int(words[unsafe_offset=12])
        var ctime = Int(words[unsafe_offset=13]) * 1000000000 + Int(words[unsafe_offset=14])
        _ = len(buf)
        return (size, mtime, ctime, ino)
    else:
        var st = file_stamp(path)
        if st[0] < 0:
            return (-1, 0, 0, 0)
        return (st[0], st[1], st[1], 0)


def _read_u32_le_buf(buf: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << 8)
        | (UInt32(buf[off + 2]) << 16)
        | (UInt32(buf[off + 3]) << 24)
    )


def _read_u64_le_buf(buf: List[UInt8], off: Int) -> UInt64:
    return UInt64(_read_u32_le_buf(buf, off)) | (UInt64(_read_u32_le_buf(buf, off + 4)) << 32)


def _read_flpk_header_crc(path: String, expected_size: Int) -> Tuple[Bool, UInt64]:
    """Reads only the 64-byte `FlpkV3Header` to verify magic/version/size and extract `toc_crc64`."""
    if expected_size < FLPK_HEADER_BYTES:
        return (False, UInt64(0))
    var hdr = read_at(path, 0, FLPK_HEADER_BYTES)
    if len(hdr) != FLPK_HEADER_BYTES:
        return (False, UInt64(0))
    var magic = _read_u32_le_buf(hdr, 0)
    var ver = _read_u32_le_buf(hdr, 4)
    var total_bytes = _read_u64_le_buf(hdr, 48)
    var toc_crc = _read_u64_le_buf(hdr, 56)
    if magic != FLPK_V3_MAGIC or ver != FLPK_V3_VERSION or total_bytes != UInt64(expected_size):
        return (False, UInt64(0))
    return (True, toc_crc)


def _matches_workspace(
    full_paths: List[String], rel_paths: List[String], kinds: List[UInt8], page_align: Bool, expected: UInt64
) -> Bool:
    var hashes = List[Tuple[UInt64, UInt64]]()
    for i in range(len(full_paths)):
        var data = List[UInt8]()
        if not _read_raw_cook_source(full_paths[i], kinds[i], data):
            return False
        var meta = load_or_init_flmeta(full_paths[i], rel_paths[i], kinds[i], persist_if_missing=False)
        hashes.append((_cook_source_preimage_hash(data, full_paths[i]), meta.settings_hash()))
    return _workspace_signature(rel_paths, hashes, page_align) == expected


@always_inline
def _inc_mix64(x: UInt64) -> UInt64:
    var z = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


@always_inline
def _inc_robin_uuid_hash(uuid: AssetUuid, sub_id: UInt16) -> UInt64:
    return _inc_mix64(uuid.hash64() ^ (UInt64(sub_id) * 0x9E3779B97F4A7C15))


@always_inline
def _inc_robin_path_hash(path_fnv: UInt64, sub_id: UInt16) -> UInt64:
    return _inc_mix64(path_fnv ^ (UInt64(sub_id) * 0xBF58476D1CE4E5B9))


@always_inline
def _inc_align_up(val: Int, align: Int) -> Int:
    return (val + align - 1) & ~(align - 1)


@always_inline
def _inc_put_u16_le(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


@always_inline
def _inc_put_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


@always_inline
def _inc_put_u64_le(mut out: List[UInt8], v: UInt64):
    for s in range(8):
        out.append(UInt8((v >> UInt64(s * 8)) & 0xFF))


@always_inline
def _inc_write_u64_at(mut out: List[UInt8], at: Int, v: UInt64):
    for s in range(8):
        out[at + s] = UInt8((v >> UInt64(s * 8)) & 0xFF)


struct _IncSlabEntry(Copyable, Movable):
    var uuid: AssetUuid
    var rel_path: String
    var sub_id: UInt16
    var asset_kind: UInt8
    var compression: UInt8
    var uncompressed_bytes: UInt64
    var payload_crc64: UInt64
    var prior_offset: Int
    var prior_len: Int
    var fresh_stored: List[UInt8]

    def __init__(
        out self,
        uuid: AssetUuid,
        rel_path: String,
        sub_id: UInt16,
        asset_kind: UInt8,
        compression: UInt8,
        uncompressed_bytes: UInt64,
        payload_crc64: UInt64,
        prior_offset: Int,
        prior_len: Int,
        var fresh_stored: List[UInt8] = List[UInt8](),
    ):
        self.uuid = uuid
        self.rel_path = rel_path
        self.sub_id = sub_id
        self.asset_kind = asset_kind
        self.compression = compression
        self.uncompressed_bytes = uncompressed_bytes
        self.payload_crc64 = payload_crc64
        self.prior_offset = prior_offset
        self.prior_len = prior_len
        self.fresh_stored = fresh_stored^

    def __init__(out self, *, copy: Self):
        self.uuid = copy.uuid
        self.rel_path = copy.rel_path
        self.sub_id = copy.sub_id
        self.asset_kind = copy.asset_kind
        self.compression = copy.compression
        self.uncompressed_bytes = copy.uncompressed_bytes
        self.payload_crc64 = copy.payload_crc64
        self.prior_offset = copy.prior_offset
        self.prior_len = copy.prior_len
        self.fresh_stored = copy.fresh_stored.copy()

    @always_inline
    def stored_len(self) -> Int:
        return self.prior_len if self.prior_offset >= 0 else len(self.fresh_stored)


struct IncrementalPackResult(Copyable, Movable):
    """Output of `pack_workspace_incremental` raw compressed chunk-copy fast path (`#068`)."""
    var ok: Bool
    var flpk_bytes: List[UInt8]
    var total_chunks: Int
    var reused_chunks: Int
    var fresh_chunks: Int

    def __init__(out self):
        self.ok = False
        self.flpk_bytes = List[UInt8]()
        self.total_chunks = 0
        self.reused_chunks = 0
        self.fresh_chunks = 0

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.flpk_bytes = copy.flpk_bytes.copy()
        self.total_chunks = copy.total_chunks
        self.reused_chunks = copy.reused_chunks
        self.fresh_chunks = copy.fresh_chunks


def pack_workspace_incremental(
    prior_flpk_path: String,
    keep_asset_uuids: List[AssetUuid],
    fresh_chunks: List[FlpkBuildChunk],
    page_align: Bool = True,
) -> IncrementalPackResult:
    """Builds a valid `.flpk` v3 archive by raw-copying unchanged pre-compressed entry slabs
    directly from `prior_flpk_path` (zero decompression, zero LZ4 re-compression!) and appending
    only `fresh_chunks` for dirty/new assets (`#068`)."""
    return _pack_workspace_incremental(
        prior_flpk_path, keep_asset_uuids, fresh_chunks, page_align, List[String]()
    )


def _pack_workspace_incremental(
    prior_flpk_path: String,
    keep_asset_uuids: List[AssetUuid],
    fresh_chunks: List[FlpkBuildChunk],
    page_align: Bool,
    workspace_paths: List[String],
) -> IncrementalPackResult:
    var res = IncrementalPackResult()
    var prior = FlpkV3MappedArchive.open(prior_flpk_path)
    if not prior.valid:
        return res^

    var keep_set = Dict[String, Int]()
    for i in range(len(keep_asset_uuids)):
        keep_set[keep_asset_uuids[i].format()] = 0

    var fresh_override = Dict[String, Bool]()
    for i in range(len(fresh_chunks)):
        ref ch = fresh_chunks[i]
        fresh_override[ch.uuid.format() + "#" + String(Int(ch.sub_id))] = True

    var entries = List[_IncSlabEntry]()
    var n_prior = prior.toc_count()
    for ti in range(n_prior):
        var e = prior.toc_entry(ti)
        var ukey = e.uuid.format()
        var hit = keep_set.get(ukey)
        if not hit:
            continue
        var ov_key = ukey + "#" + String(Int(e.sub_id))
        if fresh_override.get(ov_key, False):
            continue
        var p_off = Int(e.payload_offset)
        var p_len = Int(e.compressed_bytes)
        if p_off < 0 or p_len < 0 or p_off + p_len > prior.size:
            prior.close()
            return res^
        var epath = prior.entry_path(ti)
        if epath.byte_length() > FLPK_MAX_PATH_BYTES:
            prior.close()
            return res^
        entries.append(
            _IncSlabEntry(
                e.uuid,
                epath,
                e.sub_id,
                e.asset_kind,
                e.compression,
                e.uncompressed_bytes,
                e.payload_crc64,
                p_off,
                p_len,
            )
        )
        keep_set[ukey] = hit.value() + 1
        res.reused_chunks += 1

    # Verify every unchanged asset we expected to reuse actually existed in the prior pack
    for i in range(len(keep_asset_uuids)):
        var ukey = keep_asset_uuids[i].format()
        if keep_set.get(ukey, 0) <= 0:
            prior.close()
            return res^

    # Append newly cooked/dirty chunks (LZ4-compressing only fresh chunks as requested)
    for i in range(len(fresh_chunks)):
        ref ch = fresh_chunks[i]
        if ch.rel_path.byte_length() > FLPK_MAX_PATH_BYTES:
            prior.close()
            return res^
        var stored: List[UInt8]
        var comp_mode: UInt8
        if ch.compression == CHUNK_COMP_TOMBSTONE:
            stored = List[UInt8]()
            comp_mode = CHUNK_COMP_TOMBSTONE
        elif ch.compression == CHUNK_COMP_LZ4 and len(ch.raw_payload) >= 64:
            var lz = lz4_compress(ch.raw_payload)
            if len(lz) > 0 and len(lz) < len(ch.raw_payload):
                stored = lz^
                comp_mode = CHUNK_COMP_LZ4
            else:
                stored = ch.raw_payload.copy()
                comp_mode = CHUNK_COMP_NONE
        else:
            stored = ch.raw_payload.copy()
            comp_mode = CHUNK_COMP_NONE
        var slab_crc = crc64_ecma(stored)
        entries.append(
            _IncSlabEntry(
                ch.uuid,
                ch.rel_path,
                ch.sub_id,
                ch.asset_kind,
                comp_mode,
                UInt64(len(ch.raw_payload)),
                slab_crc,
                -1,
                0,
                stored^,
            )
        )
        res.fresh_chunks += 1

    var n = len(entries)
    if UInt64(n) > FLPK_MAX_ENTRIES:
        prior.close()
        return res^
    # A full cook emits each asset in directory traversal order. Appending
    # dirty assets after reused ones otherwise changes the TOC and payload
    # offsets. Link indices backwards to preserve each bundle's subchunk order
    # without moving compressed data or sorting by numeric sub-ID.
    var order = List[Int](capacity=n)
    if len(workspace_paths) == 0:
        for i in range(n):
            order.append(i)
    else:
        var first = Dict[String, Int]()
        var following = List[Int](length=n, fill=-1)
        for i in range(n - 1, -1, -1):
            ref path = entries[i].rel_path
            following[i] = first.get(path, -1)
            first[path] = i
        for path in workspace_paths:
            var idx = first.get(path, -1)
            if idx < 0:
                prior.close()
                return res^
            while idx >= 0:
                order.append(idx)
                idx = following[idx]
        if len(order) != n:
            prior.close()
            return res^

    var hcap = 0 if n == 0 else 16
    while n > 0 and hcap < max(16, n * 2):
        if UInt64(hcap) > FLPK_MAX_HASH_CAP // 2:
            prior.close()
            return res^
        hcap <<= 1
    if UInt64(hcap) > FLPK_MAX_HASH_CAP:
        prior.close()
        return res^
    var hmask = (hcap - 1) if hcap > 0 else 0

    var seen_paths = Dict[String, UInt32]()
    var compact_bytes = 0
    var wide_bytes = 0
    var max_path_len = 0
    for i in range(n):
        ref p = entries[order[i]].rel_path
        var plen = p.byte_length()
        if plen > max_path_len:
            max_path_len = plen
        if not seen_paths.get(p):
            seen_paths[p] = UInt32(0)
            compact_bytes += plen
            wide_bytes += 4 + plen

    var wide_str = (compact_bytes > 0xFFFFF) or (max_path_len > 4095)
    if wide_str and UInt64(wide_bytes) > UInt64(0xFFFFFFFF):
        prior.close()
        return res^

    var str_pool = List[UInt8](capacity=wide_bytes if wide_str else compact_bytes)
    var str_packed = List[UInt32](capacity=n)
    var path_offsets = Dict[String, UInt32]()
    for i in range(n):
        ref e = entries[order[i]]
        var cached_off = path_offsets.get(e.rel_path)
        if cached_off:
            str_packed.append(cached_off.value())
        else:
            var p_off = len(str_pool)
            var pb = e.rel_path.as_bytes()
            var p_len = len(pb)
            var packed: UInt32
            if wide_str:
                _inc_put_u32_le(str_pool, UInt32(p_len))
                for k in range(p_len):
                    str_pool.append(pb[k])
                packed = UInt32(p_off)
            else:
                for k in range(p_len):
                    str_pool.append(pb[k])
                packed = UInt32(p_off & 0xFFFFF) | (UInt32(p_len & 0xFFF) << 20)
            path_offsets[e.rel_path] = packed
            str_packed.append(packed)

    var toc_off = FLPK_HEADER_BYTES
    var uuid_tbl_off = toc_off + n * FLPK_TOC_ENTRY_BYTES
    var path_tbl_off = uuid_tbl_off + hcap * FLPK_UUID_SLOT_BYTES
    var str_pool_off = path_tbl_off + hcap * FLPK_PATH_SLOT_BYTES
    var meta_end = _inc_align_up(str_pool_off + len(str_pool), 64)

    var slab_align = 4096 if page_align else 64
    var cur_off = _inc_align_up(meta_end, slab_align) if n > 0 else meta_end
    var offsets = List[Int](capacity=n)
    for i in range(n):
        var slen = entries[order[i]].stored_len()
        cur_off = _inc_align_up(cur_off, slab_align if slen >= 4096 and page_align else 64)
        offsets.append(cur_off)
        cur_off += slen
    var total_bytes = _inc_align_up(cur_off, 64)

    # Build Robin-Hood UUID & Path-FNV64 hash tables
    var u_hi = List[UInt64](length=hcap, fill=0)
    var u_lo = List[UInt64](length=hcap, fill=0)
    var u_toc = List[UInt32](length=hcap, fill=FLPK_EMPTY_SLOT_SENTINEL)
    var u_psl = List[UInt32](length=hcap, fill=0)
    var u_sub = List[UInt16](length=hcap, fill=0)

    var p_fnv = List[UInt64](length=hcap, fill=0)
    var p_toc = List[UInt32](length=hcap, fill=FLPK_EMPTY_SLOT_SENTINEL)
    var p_psl = List[UInt16](length=hcap, fill=0)
    var p_sub = List[UInt16](length=hcap, fill=0)

    for i in range(n):
        ref e = entries[order[i]]
        var ins_hi = e.uuid.hi
        var ins_lo = e.uuid.lo
        var ins_toc = UInt32(i)
        var ins_sub = e.sub_id
        var ins_psl = UInt32(1)
        var slot = Int(_inc_robin_uuid_hash(e.uuid, e.sub_id)) & hmask
        for _ in range(hcap):
            if u_psl[slot] == 0:
                u_hi[slot] = ins_hi
                u_lo[slot] = ins_lo
                u_toc[slot] = ins_toc
                u_psl[slot] = ins_psl
                u_sub[slot] = ins_sub
                break
            if u_psl[slot] < ins_psl:
                var th = u_hi[slot]; var tl = u_lo[slot]; var tt = u_toc[slot]; var tp = u_psl[slot]; var ts = u_sub[slot]
                u_hi[slot] = ins_hi; u_lo[slot] = ins_lo; u_toc[slot] = ins_toc; u_psl[slot] = ins_psl; u_sub[slot] = ins_sub
                ins_hi = th; ins_lo = tl; ins_toc = tt; ins_psl = tp; ins_sub = ts
            slot = (slot + 1) & hmask
            ins_psl += 1

        var fnv = fnv64_str(e.rel_path)
        var pk_fnv = fnv
        var pk_toc = UInt32(i)
        var pk_sub = e.sub_id
        var pk_psl = UInt16(1)
        var pslot = Int(_inc_robin_path_hash(fnv, e.sub_id)) & hmask
        for _ in range(hcap):
            if p_psl[pslot] == 0:
                p_fnv[pslot] = pk_fnv
                p_toc[pslot] = pk_toc
                p_psl[pslot] = pk_psl
                p_sub[pslot] = pk_sub
                break
            if p_psl[pslot] < pk_psl:
                var tf = p_fnv[pslot]; var tt2 = p_toc[pslot]; var tp2 = p_psl[pslot]; var ts2 = p_sub[pslot]
                p_fnv[pslot] = pk_fnv; p_toc[pslot] = pk_toc; p_psl[pslot] = pk_psl; p_sub[pslot] = pk_sub
                pk_fnv = tf; pk_toc = tt2; pk_psl = tp2; pk_sub = ts2
            pslot = (pslot + 1) & hmask
            pk_psl += 1

    # Emit header + TOC + Robin-Hood tables + string pool
    var hdr_flags = (FLPK_FLAG_PAGE_ALIGNED if page_align else UInt32(0)) | (
        FLPK_FLAG_WIDE_STR_POOL if wide_str else UInt32(0)
    )
    var out = List[UInt8](capacity=total_bytes)
    _inc_put_u32_le(out, FLPK_V3_MAGIC)
    _inc_put_u32_le(out, FLPK_V3_VERSION)
    _inc_put_u32_le(out, hdr_flags)
    _inc_put_u32_le(out, UInt32(n))
    _inc_put_u64_le(out, UInt64(toc_off))
    _inc_put_u64_le(out, UInt64(uuid_tbl_off))
    _inc_put_u64_le(out, UInt64(path_tbl_off))
    _inc_put_u32_le(out, UInt32(hcap))
    _inc_put_u32_le(out, UInt32(len(str_pool)))
    _inc_put_u64_le(out, UInt64(total_bytes))
    _inc_put_u64_le(out, UInt64(0))

    for i in range(n):
        ref e = entries[order[i]]
        _inc_put_u64_le(out, e.uuid.hi)
        _inc_put_u64_le(out, e.uuid.lo)
        _inc_put_u64_le(out, fnv64_str(e.rel_path))
        _inc_put_u64_le(out, UInt64(offsets[i]))
        _inc_put_u64_le(out, UInt64(e.stored_len()))
        _inc_put_u64_le(out, e.uncompressed_bytes)
        _inc_put_u64_le(out, e.payload_crc64)
        _inc_put_u16_le(out, e.sub_id)
        out.append(e.asset_kind)
        out.append(e.compression)
        _inc_put_u32_le(out, str_packed[i])

    for s in range(hcap):
        _inc_put_u64_le(out, u_hi[s])
        _inc_put_u64_le(out, u_lo[s])
        _inc_put_u32_le(out, u_toc[s])
        _inc_put_u32_le(out, u_psl[s])
        _inc_put_u16_le(out, u_sub[s])
        _inc_put_u16_le(out, 0)
        _inc_put_u32_le(out, 0)

    for s in range(hcap):
        _inc_put_u64_le(out, p_fnv[s])
        _inc_put_u32_le(out, p_toc[s])
        _inc_put_u16_le(out, p_psl[s])
        _inc_put_u16_le(out, p_sub[s])

    if len(str_pool) > 0:
        var sp_dst = len(out)
        out.resize(unsafe_uninit_length=sp_dst + len(str_pool))
        _ = external_call["memcpy", Int](
            Int(out.unsafe_ptr()) + sp_dst, Int(str_pool.unsafe_ptr()), len(str_pool)
        )
        _ = len(str_pool)
    while len(out) < meta_end:
        out.append(0)

    var hdr_crc = crc64_ecma_ptr(address_of(out), 56, 0)
    var meta_crc = crc64_ecma_ptr(address_of(out) + 64, meta_end - 64, hdr_crc)
    _inc_write_u64_at(out, 56, meta_crc)

    # Zero-extend to full archive size, then bulk-memcpy raw slabs directly from prior mmap or fresh buffers!
    out.resize(total_bytes, UInt8(0))
    var out_base = Int(out.unsafe_ptr())
    for i in range(n):
        ref e = entries[order[i]]
        var slen = e.stored_len()
        if slen <= 0:
            continue
        if e.prior_offset >= 0:
            _ = external_call["memcpy", Int](
                out_base + offsets[i],
                prior.addr + e.prior_offset,
                slen,
            )
        else:
            _ = external_call["memcpy", Int](
                out_base + offsets[i],
                Int(e.fresh_stored.unsafe_ptr()),
                slen,
            )
    _ = len(out)
    prior.close()

    res.ok = True
    res.flpk_bytes = out^
    res.total_chunks = n
    return res^


struct _SavedDepStamp(Copyable, Movable):
    var rel_path: String
    var size: Int
    var mtime: Int
    var ctime: Int
    var ino: Int

    def __init__(out self, rel_path: String, size: Int, mtime: Int, ctime: Int, ino: Int):
        self.rel_path = rel_path
        self.size = size
        self.mtime = mtime
        self.ctime = ctime
        self.ino = ino

    def __init__(out self, *, copy: Self):
        self.rel_path = copy.rel_path
        self.size = copy.size
        self.mtime = copy.mtime
        self.ctime = copy.ctime
        self.ino = copy.ino


struct _SavedAssetStamp(Copyable, Movable):
    var uuid: AssetUuid
    var rel_path: String
    var src_hash: UInt64
    var settings_hash: UInt64
    var s_sz: Int
    var s_mt: Int
    var s_ct: Int
    var s_in: Int
    var m_sz: Int
    var m_mt: Int
    var m_ct: Int
    var m_in: Int
    var deps: List[_SavedDepStamp]

    def __init__(
        out self,
        uuid: AssetUuid,
        rel_path: String,
        src_hash: UInt64,
        settings_hash: UInt64,
        s_sz: Int,
        s_mt: Int,
        s_ct: Int,
        s_in: Int,
        m_sz: Int,
        m_mt: Int,
        m_ct: Int,
        m_in: Int,
        var deps: List[_SavedDepStamp] = List[_SavedDepStamp](),
    ):
        self.uuid = uuid
        self.rel_path = rel_path
        self.src_hash = src_hash
        self.settings_hash = settings_hash
        self.s_sz = s_sz
        self.s_mt = s_mt
        self.s_ct = s_ct
        self.s_in = s_in
        self.m_sz = m_sz
        self.m_mt = m_mt
        self.m_ct = m_ct
        self.m_in = m_in
        self.deps = deps^

    def __init__(out self, *, copy: Self):
        self.uuid = copy.uuid
        self.rel_path = copy.rel_path
        self.src_hash = copy.src_hash
        self.settings_hash = copy.settings_hash
        self.s_sz = copy.s_sz
        self.s_mt = copy.s_mt
        self.s_ct = copy.s_ct
        self.s_in = copy.s_in
        self.m_sz = copy.m_sz
        self.m_mt = copy.m_mt
        self.m_ct = copy.m_ct
        self.m_in = copy.m_in
        self.deps = copy.deps.copy()


def _write_workspace_stamp(
    index_path: String,
    page_align: Bool,
    workspace_sig: UInt64,
    flpk_bytes: List[UInt8],
    output_flpk: String,
    total_chunks: Int,
    uuids: List[AssetUuid],
    rel_paths: List[String],
    full_paths: List[String],
    input_hashes: List[Tuple[UInt64, UInt64]],
    clean_src_root: String,
    dep_graph: AssetDepGraph,
):
    var new_out_st = _file_stat_tuple(output_flpk)
    var out_toc_crc = _read_u64_le_buf(flpk_bytes, 56)
    var iw = BlobWriter()
    iw.begin(_COOK_INDEX_TAG, _COOK_INDEX_VERSION)
    iw.boolean(page_align)
    iw.u64(workspace_sig)
    iw.integer(len(flpk_bytes))
    iw.integer(new_out_st[1])
    iw.integer(new_out_st[2])
    iw.integer(new_out_st[3])
    iw.u64(out_toc_crc)
    iw.u64(hash_list(flpk_bytes))
    iw.u32(UInt32(total_chunks))
    iw.u32(UInt32(len(uuids)))
    for i in range(len(uuids)):
        iw.u64(uuids[i].hi)
        iw.u64(uuids[i].lo)
        iw.text(rel_paths[i])
        iw.u64(input_hashes[i][0])
        iw.u64(input_hashes[i][1])
        var s_st = _file_stat_tuple(full_paths[i])
        iw.integer(s_st[0])
        iw.integer(s_st[1])
        iw.integer(s_st[2])
        iw.integer(s_st[3])
        var m_st = _file_stat_tuple(full_paths[i] + ".flmeta")
        iw.integer(m_st[0])
        iw.integer(m_st[1])
        iw.integer(m_st[2])
        iw.integer(m_st[3])
        var deps = dep_graph.dependencies_of(rel_paths[i])
        var ext_deps = List[String]()
        for di in range(len(deps)):
            if not deps[di].endswith(".flmeta"):
                ext_deps.append(deps[di])
        iw.u32(UInt32(len(ext_deps)))
        for di in range(len(ext_deps)):
            var drel = ext_deps[di]
            var dfull = (clean_src_root + "/" + drel) if clean_src_root.byte_length() > 0 else drel
            var dst = _file_stat_tuple(dfull)
            iw.text(drel)
            iw.integer(dst[0])
            iw.integer(dst[1])
            iw.integer(dst[2])
            iw.integer(dst[3])
    iw.end()
    _ = write_file_durable(index_path, iw.data, sync=False)


struct CookWorkspaceReport(Copyable, Movable):
    var ok: Bool
    var total_assets: Int
    var cooked_count: Int
    var cache_hits: Int
    var failed_count: Int
    var total_chunks: Int
    var archive_bytes: Int
    var elapsed_ms: Float64
    var chunks_reused_from_pack: Int
    var chunks_recompressed: Int
    var used_incremental_pack: Bool
    var uuids: List[AssetUuid]
    var rel_paths: List[String]

    def __init__(out self):
        self.ok = False
        self.total_assets = 0
        self.cooked_count = 0
        self.cache_hits = 0
        self.failed_count = 0
        self.total_chunks = 0
        self.archive_bytes = 0
        self.elapsed_ms = 0.0
        self.chunks_reused_from_pack = 0
        self.chunks_recompressed = 0
        self.used_incremental_pack = False
        self.uuids = List[AssetUuid]()
        self.rel_paths = List[String]()


def cook_workspace(
    source_dir: String,
    output_flpk: String,
    mut pool: JobPool,
    cache_dir: String = DEFAULT_COOK_CACHE_DIR,
    procedural_items: List[ProceduralCookItem] = List[ProceduralCookItem](),
    force_recook: Bool = False,
    page_align: Bool = True,
) -> CookWorkspaceReport:
    """Incrementally cooks all supported assets in `source_dir` (+ optional `procedural_items`) across
    `JobPool` worker threads, caching per-asset `.flcook` bundles in `cache_dir` and using the
    incremental `.flpk` chunk-copy fast path (`pack_workspace_incremental`) + persisted dependency
    stamps when a prior `output_flpk` exists (`#068`)."""
    var t0 = get_time()
    var rep = CookWorkspaceReport()

    _ = make_dirs(cache_dir)
    var out_parent = parent_directory(output_flpk)
    if out_parent.byte_length() > 0 and out_parent != ".":
        _ = make_dirs(out_parent)

    var full_paths = List[String]()
    var rel_paths = List[String]()
    var kinds = List[UInt8]()
    var clean_src_root = _strip_trailing_slashes(source_dir) if source_dir.byte_length() > 0 else String()
    if clean_src_root.byte_length() > 0:
        if not is_symlink(clean_src_root):
            _collect_workspace_sources(clean_src_root, "", full_paths, rel_paths, kinds)

    var total_n = len(full_paths) + len(procedural_items)
    rep.total_assets = total_n
    if total_n == 0:
        var empty_img = encode_flpk_v3(List[FlpkBuildChunk](), page_align)
        rep.ok = write_file_durable(output_flpk, empty_img)
        rep.archive_bytes = len(empty_img)
        rep.elapsed_ms = (get_time() - t0) * 1000.0
        return rep^

    # Load persisted workspace stamp index (with per-asset source/meta/dependency stamps).
    # Supports both:
    #   (1) 100% unchanged fast path (< 1 ms, zero decompression/re-packing)
    #   (2) Partial-change incremental `.flpk` chunk-copy fast path (`pack_workspace_incremental`),
    #       reusing unchanged pre-compressed slabs directly from `output_flpk`!
    var out_u = AssetUuid.from_path(output_flpk)
    var index_path = cache_dir + "/workspace_stamp_" + String(out_u.hi) + "_" + String(out_u.lo) + ".bin"
    var out_st = _file_stat_tuple(output_flpk)
    var prev_stamps = List[_SavedAssetStamp]()
    var prev_by_rel = Dict[String, Int]()
    var has_prior_index = False
    var saved_page_align = False
    var saved_sig = UInt64(0)
    var saved_pack_size = -1
    var saved_pack_mtime = -1
    var saved_pack_ctime = -1
    var saved_pack_ino = -1
    var saved_pack_toc_crc = UInt64(0)
    var saved_pack_hash = UInt64(0)
    var saved_chunks = 0
    var idx_time_ns = 0
    comptime RACY_WINDOW_NS: Int = 50_000_000

    if (not force_recook) and len(procedural_items) == 0 and out_st[0] >= FLPK_HEADER_BYTES:
        var idx_st = _file_stat_tuple(index_path)
        var idx_raw = read_bytes(index_path)
        if idx_st[0] >= 12 and len(idx_raw) >= 12:
            try:
                var ir = BlobReader(idx_raw^)
                var idx_ver = ir.enter(_COOK_INDEX_TAG, _COOK_INDEX_VERSION)
                if idx_ver == _COOK_INDEX_VERSION:
                    saved_page_align = ir.boolean()
                    saved_sig = ir.u64()
                    saved_pack_size = ir.integer()
                    saved_pack_mtime = ir.integer()
                    saved_pack_ctime = ir.integer()
                    saved_pack_ino = ir.integer()
                    saved_pack_toc_crc = ir.u64()
                    saved_pack_hash = ir.u64()
                    saved_chunks = Int(ir.u32())
                    var saved_cnt = Int(ir.u32())
                    idx_time_ns = max(idx_st[1], idx_st[2])
                    for _ in range(saved_cnt):
                        var u_hi = ir.u64()
                        var u_lo = ir.u64()
                        var s_rel = ir.text()
                        var sh_src = ir.u64()
                        var sh_set = ir.u64()
                        var s_sz = ir.integer()
                        var s_mt = ir.integer()
                        var s_ct = ir.integer()
                        var s_in = ir.integer()
                        var m_sz = ir.integer()
                        var m_mt = ir.integer()
                        var m_ct = ir.integer()
                        var m_in = ir.integer()
                        var n_deps = Int(ir.u32())
                        if ir.failed or n_deps < 0 or n_deps > 4096:
                            raise Error("corrupt dep stamp count")
                        var deps = List[_SavedDepStamp](capacity=n_deps)
                        for _ in range(n_deps):
                            var drel = ir.text()
                            var d_sz = ir.integer()
                            var d_mt = ir.integer()
                            var d_ct = ir.integer()
                            var d_in = ir.integer()
                            deps.append(_SavedDepStamp(drel, d_sz, d_mt, d_ct, d_in))
                        if ir.failed:
                            raise Error("truncated workspace stamp")
                        prev_by_rel[s_rel] = len(prev_stamps)
                        prev_stamps.append(
                            _SavedAssetStamp(
                                AssetUuid(u_hi, u_lo),
                                s_rel,
                                sh_src,
                                sh_set,
                                s_sz,
                                s_mt,
                                s_ct,
                                s_in,
                                m_sz,
                                m_mt,
                                m_ct,
                                m_in,
                                deps^,
                            )
                        )
                    ir.leave()
                    if not ir.failed:
                        has_prior_index = True
            except:
                prev_stamps.clear()
                prev_by_rel = Dict[String, Int]()
                has_prior_index = False

    var hdr_chk = _read_flpk_header_crc(output_flpk, out_st[0]) if has_prior_index else (False, UInt64(0))
    var prior_pack_valid = (
        has_prior_index
        and saved_page_align == page_align
        and saved_pack_size == out_st[0]
        and saved_pack_mtime == out_st[1]
        and saved_pack_ctime == out_st[2]
        and saved_pack_ino == out_st[3]
        and hdr_chk[0]
        and hdr_chk[1] == saved_pack_toc_crc
    )
    if prior_pack_valid:
        var needs_pack_hash = (
            out_st[1] >= idx_time_ns - RACY_WINDOW_NS
            or out_st[2] >= idx_time_ns - RACY_WINDOW_NS
        )
        if needs_pack_hash:
            prior_pack_valid = saved_pack_hash == hash_list(read_bytes(output_flpk))

    # Classify each asset against persisted stamps + dependency stamps!
    if prior_pack_valid:
        var all_unchanged = (len(prev_stamps) == total_n)
        var asset_unchanged = List[Bool](length=len(full_paths), fill=False)
        var asset_uuids = List[AssetUuid](length=len(full_paths), fill=AssetUuid())
        var asset_hashes = List[Tuple[UInt64, UInt64]](length=len(full_paths), fill=(UInt64(0), UInt64(0)))
        var keep_uuids = List[AssetUuid]()
        var dirty_indices = List[Int]()

        for i in range(len(full_paths)):
            var p_opt = prev_by_rel.get(rel_paths[i])
            if not p_opt:
                all_unchanged = False
                dirty_indices.append(i)
                continue
            var p_idx = p_opt.value()
            if p_idx != i:
                all_unchanged = False
            ref ps = prev_stamps[p_idx]
            var cur_s = _file_stat_tuple(full_paths[i])
            var cur_m = _file_stat_tuple(full_paths[i] + ".flmeta")
            var stamp_ok = (
                cur_s[0] == ps.s_sz
                and cur_s[1] == ps.s_mt
                and cur_s[2] == ps.s_ct
                and cur_s[3] == ps.s_in
                and cur_m[0] == ps.m_sz
                and cur_m[1] == ps.m_mt
                and cur_m[2] == ps.m_ct
                and cur_m[3] == ps.m_in
            )
            var racy = (
                cur_s[1] >= idx_time_ns - RACY_WINDOW_NS
                or cur_s[2] >= idx_time_ns - RACY_WINDOW_NS
                or (
                    cur_m[0] >= 0
                    and (
                        cur_m[1] >= idx_time_ns - RACY_WINDOW_NS
                        or cur_m[2] >= idx_time_ns - RACY_WINDOW_NS
                    )
                )
            )
            if stamp_ok:
                for di in range(len(ps.deps)):
                    ref dp = ps.deps[di]
                    var dfull = (clean_src_root + "/" + dp.rel_path) if clean_src_root.byte_length() > 0 else dp.rel_path
                    var cur_d = _file_stat_tuple(dfull)
                    if (
                        cur_d[0] != dp.size
                        or cur_d[1] != dp.mtime
                        or cur_d[2] != dp.ctime
                        or cur_d[3] != dp.ino
                    ):
                        stamp_ok = False
                        break
                    if (
                        cur_d[0] >= 0
                        and (
                            cur_d[1] >= idx_time_ns - RACY_WINDOW_NS
                            or cur_d[2] >= idx_time_ns - RACY_WINDOW_NS
                        )
                    ):
                        racy = True
            if stamp_ok and (racy or (full_paths[i].endswith(".gltf") and len(ps.deps) == 0)):
                # Verify exact content + external-dep preimage hash inside coarse-clock racy window
                var raw_chk = List[UInt8]()
                if _read_raw_cook_source(full_paths[i], kinds[i], raw_chk):
                    var meta_chk = load_or_init_flmeta(
                        full_paths[i], rel_paths[i], kinds[i], persist_if_missing=False
                    )
                    var cur_sh = _cook_source_preimage_hash(raw_chk, full_paths[i])
                    if cur_sh != ps.src_hash or meta_chk.settings_hash() != ps.settings_hash:
                        stamp_ok = False
                else:
                    stamp_ok = False

            if stamp_ok:
                asset_unchanged[i] = True
                asset_uuids[i] = ps.uuid
                asset_hashes[i] = (ps.src_hash, ps.settings_hash)
                keep_uuids.append(ps.uuid)
            else:
                all_unchanged = False
                dirty_indices.append(i)

        # Fast path 1: 100% of workspace assets & dependencies are unchanged!
        if all_unchanged and len(dirty_indices) == 0:
            if _workspace_signature(rel_paths, asset_hashes, page_align) == saved_sig:
                rep.uuids = asset_uuids^
                rep.rel_paths = rel_paths.copy()
                rep.ok = True
                rep.cache_hits = total_n
                rep.cooked_count = 0
                rep.total_chunks = saved_chunks
                rep.archive_bytes = out_st[0]
                rep.elapsed_ms = (get_time() - t0) * 1000.0
                return rep^

        # Fast path 2: Partial change -> cook ONLY dirty assets & raw-copy unchanged pre-compressed
        # slabs directly from the prior `.flpk` via `pack_workspace_incremental` (`#068`)!
        if len(keep_uuids) > 0:
            var dirty_tasks = List[_CookTaskSlot](capacity=len(dirty_indices))
            for di in range(len(dirty_indices)):
                var idx = dirty_indices[di]
                dirty_tasks.append(_CookTaskSlot(full_paths[idx], rel_paths[idx], kinds[idx], cache_dir, force_recook))

            var dirty_chunks = List[FlpkBuildChunk]()
            var dirty_cache_hits = 0
            var dirty_cooked = 0
            var dirty_failed = 0
            if len(dirty_tasks) > 0:
                var dctx = _CookParallelCtx(dirty_tasks^)
                var nd = len(dctx.tasks)
                if pool.allocated() and pool.workers > 0 and nd > 1:
                    run_parallel_ctx(pool, nd, dctx, _cook_worker_body)
                    dctx.keep_alive()
                else:
                    for ti in range(nd):
                        _cook_worker_body(Int(Pointer(to=dctx)), ti)
                    dctx.keep_alive()
                for ti in range(nd):
                    ref slot = dctx.tasks[ti]
                    var idx = dirty_indices[ti]
                    if slot.result.valid:
                        asset_uuids[idx] = slot.result.uuid
                        asset_hashes[idx] = (slot.source_hash, slot.settings_hash)
                        if slot.was_cache_hit:
                            dirty_cache_hits += 1
                        else:
                            dirty_cooked += 1
                        for ci in range(len(slot.result.chunks)):
                            dirty_chunks.append(slot.result.chunks[ci].copy())
                    else:
                        dirty_failed += 1

            if dirty_failed > 0:
                rep.failed_count = dirty_failed
                rep.elapsed_ms = (get_time() - t0) * 1000.0
                return rep^

            var inc_res = _pack_workspace_incremental(
                output_flpk, keep_uuids, dirty_chunks, page_align, rel_paths
            )
            if inc_res.ok and len(inc_res.flpk_bytes) >= FLPK_HEADER_BYTES:
                rep.ok = write_file_durable(output_flpk, inc_res.flpk_bytes)
                rep.uuids = asset_uuids^
                rep.rel_paths = rel_paths.copy()
                rep.cache_hits = len(keep_uuids) + dirty_cache_hits
                rep.cooked_count = dirty_cooked
                rep.total_chunks = inc_res.total_chunks
                rep.archive_bytes = len(inc_res.flpk_bytes)
                rep.chunks_reused_from_pack = inc_res.reused_chunks
                rep.chunks_recompressed = inc_res.fresh_chunks
                rep.used_incremental_pack = True
                if rep.ok:
                    var dep_path = cache_dir + "/" + DEFAULT_DEP_GRAPH_FILE
                    var dep_graph = AssetDepGraph.load_bin(dep_path)
                    _ = dep_graph.prune_missing(rel_paths)
                    for di in range(len(dirty_indices)):
                        var idx = dirty_indices[di]
                        dep_graph.scan_asset_dependencies(full_paths[idx], rel_paths[idx])
                    _ = dep_graph.save_bin(dep_path)
                    _write_workspace_stamp(
                        index_path,
                        page_align,
                        _workspace_signature(rel_paths, asset_hashes, page_align),
                        inc_res.flpk_bytes,
                        output_flpk,
                        rep.total_chunks,
                        rep.uuids,
                        rep.rel_paths,
                        full_paths,
                        asset_hashes,
                        clean_src_root,
                        dep_graph,
                    )
                if cache_dir.byte_length() > 0:
                    _ = prune_cook_cache_lru(cache_dir, DEFAULT_COOK_CACHE_MAX_BYTES)
                rep.elapsed_ms = (get_time() - t0) * 1000.0
                return rep^

    var tasks = List[_CookTaskSlot](capacity=total_n)
    for i in range(len(full_paths)):
        tasks.append(_CookTaskSlot(full_paths[i], rel_paths[i], kinds[i], cache_dir, force_recook))
    for i in range(len(procedural_items)):
        ref pi = procedural_items[i]
        var ps = _CookTaskSlot("", pi.rel_path, ASSET_KIND_MESH, cache_dir, force_recook)
        ps.is_procedural = True
        ps.proc_model = pi.model.copy()
        ps.proc_lods = pi.build_lods
        ps.proc_collider = pi.build_collider
        tasks.append(ps^)

    var ctx = _CookParallelCtx(tasks^)
    var n_tasks = len(ctx.tasks)
    if pool.allocated() and pool.workers > 0 and n_tasks > 1:
        run_parallel_ctx(pool, n_tasks, ctx, _cook_worker_body)
        ctx.keep_alive()
    else:
        for ti in range(n_tasks):
            _cook_worker_body(Int(Pointer(to=ctx)), ti)
        ctx.keep_alive()

    var all_chunks = List[FlpkBuildChunk]()
    var input_hashes = List[Tuple[UInt64, UInt64]]()
    for ti in range(len(ctx.tasks)):
        ref slot = ctx.tasks[ti]
        if slot.result.valid:
            input_hashes.append((slot.source_hash, slot.settings_hash))
            if slot.was_cache_hit:
                rep.cache_hits += 1
            else:
                rep.cooked_count += 1
            rep.uuids.append(slot.result.uuid)
            rep.rel_paths.append(slot.result.rel_path)
            for ci in range(len(slot.result.chunks)):
                all_chunks.append(slot.result.chunks[ci].copy())
        else:
            rep.failed_count += 1

    if rep.failed_count > 0:
        rep.elapsed_ms = (get_time() - t0) * 1000.0
        return rep^

    var flpk_bytes = encode_flpk_v3(all_chunks, page_align=page_align)
    if len(flpk_bytes) < FLPK_HEADER_BYTES:
        rep.ok = False
        rep.elapsed_ms = (get_time() - t0) * 1000.0
        return rep^
    rep.ok = write_file_durable(output_flpk, flpk_bytes)
    rep.total_chunks = len(all_chunks)
    rep.chunks_recompressed = len(all_chunks)
    rep.archive_bytes = len(flpk_bytes)

    # Persist transitive asset dependency graph (`dep_graph.bin`) BEFORE writing workspace stamps
    # so external dependency stamps are captured accurately on the very first cook (`#068`).
    var dep_graph = AssetDepGraph()
    if rep.ok and clean_src_root.byte_length() > 0:
        var dep_path = cache_dir + "/" + DEFAULT_DEP_GRAPH_FILE
        dep_graph = AssetDepGraph.load_bin(dep_path)
        _ = dep_graph.prune_missing(rel_paths)
        for i in range(len(full_paths)):
            dep_graph.scan_asset_dependencies(full_paths[i], rel_paths[i])
        _ = dep_graph.save_bin(dep_path)

    if rep.ok and len(procedural_items) == 0:
        _write_workspace_stamp(
            index_path,
            page_align,
            _workspace_signature(rel_paths, input_hashes, page_align),
            flpk_bytes,
            output_flpk,
            rep.total_chunks,
            rep.uuids,
            rep.rel_paths,
            full_paths,
            input_hashes,
            clean_src_root,
            dep_graph,
        )

    if cache_dir.byte_length() > 0:
        _ = prune_cook_cache_lru(cache_dir, DEFAULT_COOK_CACHE_MAX_BYTES)

    rep.elapsed_ms = (get_time() - t0) * 1000.0
    return rep^


# ============================================================================
# 4. Persistent Asset Dependency Graph (`dep_graph.bin`) & Shared `.flcook` DDC
# ============================================================================


def _dep_join_rel(base_rel: String, target_ref: String) -> String:
    """Resolves a relative reference inside `base_rel`'s directory into a canonical path
    (collapsing `./`, `..`, backslashes, and duplicate slashes)."""
    if target_ref.byte_length() == 0 or target_ref.startswith("data:") or target_ref.startswith("http"):
        return String()
    if target_ref.startswith("/"):
        return canonicalize_asset_rel_path(target_ref)
    var norm_base = canonicalize_asset_rel_path(base_rel)
    var slash = -1
    var b = norm_base.as_bytes()
    for i in range(len(b) - 1, -1, -1):
        if b[i] == 47:
            slash = i
            break
    if slash < 0:
        return canonicalize_asset_rel_path(target_ref)
    return canonicalize_asset_rel_path(String(norm_base[byte=0 : slash + 1]) + target_ref)


def _looks_like_asset_ref(s: String) -> Bool:
    if s.byte_length() < 4 or s.startswith("data:") or s.startswith("http"):
        return False
    return (
        s.endswith(".png")
        or s.endswith(".jpg")
        or s.endswith(".jpeg")
        or s.endswith(".webp")
        or s.endswith(".ktx2")
        or s.endswith(".hdr")
        or s.endswith(".exr")
        or s.endswith(".glb")
        or s.endswith(".gltf")
        or s.endswith(".bin")
        or s.endswith(".flmat")
        or s.endswith(".flprefab")
        or s.endswith(".flscn")
        or s.endswith(".flscnb")
        or s.endswith(".flanim")
        or s.endswith(".flclip")
        or s.endswith(".flrig")
        or s.endswith(".flmodel")
        or s.endswith(".wav")
        or s.endswith(".qoa")
        or s.endswith(".ttf")
        or s.endswith(".flmeta")
        or s.endswith(".usda")
        or s.endswith(".usdc")
        or s.endswith(".usdz")
        or s.endswith(".usd")
        or s.endswith(".fbx")
    )


def _collect_usda_asset_refs(raw: List[UInt8]) -> List[String]:
    """Scans ASCII `.usda` source bytes for `@...@` and `@@@...@@@` SdfAssetPath references (`#068`),
    ignoring `#` line comments and double-quoted string literals."""
    var out = List[String]()
    var n = len(raw)
    var i = 0
    while i < n:
        var b = raw[i]
        # Skip `#` line comments
        if b == 35:
            while i < n and raw[i] != 10:
                i += 1
            continue
        # Skip double-quoted string literals (avoiding emails/text containing `@`)
        if b == 34:
            i += 1
            while i < n:
                if raw[i] == 92 and i + 1 < n:
                    i += 2
                    continue
                if raw[i] == 34:
                    i += 1
                    break
                i += 1
            continue
        if b == 64:  # '@'
            var is_triple = (i + 2 < n and raw[i + 1] == 64 and raw[i + 2] == 64)
            var start = i + 3 if is_triple else i + 1
            var end = start
            var closed = False
            if is_triple:
                while end + 2 < n:
                    if raw[end] == 64 and raw[end + 1] == 64 and raw[end + 2] == 64:
                        closed = True
                        break
                    end += 1
                i = (end + 3) if closed else n
            else:
                while end < n and raw[end] != 10 and raw[end] != 13:
                    if raw[end] == 64:
                        closed = True
                        break
                    end += 1
                i = (end + 1) if closed else end
            if closed and end > start:
                var lo = start
                var hi = end
                while lo < hi and (raw[lo] == 32 or raw[lo] == 9):
                    lo += 1
                while hi > lo and (raw[hi - 1] == 32 or raw[hi - 1] == 9):
                    hi -= 1
                if hi > lo:
                    var has_bad = False
                    var ref_bytes = List[UInt8](capacity=hi - lo)
                    for k in range(lo, hi):
                        var ch = raw[k]
                        if ch < 32:
                            has_bad = True
                            break
                        ref_bytes.append(ch)
                    if not has_bad:
                        var ref_str = String(unsafe_from_utf8=ref_bytes)
                        if (
                            ref_str.byte_length() > 0
                            and not ref_str.startswith("http")
                            and not ref_str.startswith("data:")
                        ):
                            out.append(ref_str^)
            continue
        i += 1
    return out^


def _collect_json_asset_refs(doc: JsonDocument, node: Int, mut out: List[String], depth: Int = 0):
    if node < 0 or node >= len(doc.nodes) or depth > 16:
        return
    var kind = doc.nodes[node].kind
    if kind == 3:  # JSON_STRING
        var txt = doc.text(node)
        if _looks_like_asset_ref(txt):
            out.append(txt)
    elif kind == 4 or kind == 5:  # JSON_ARRAY / JSON_OBJECT
        for i in range(len(doc.nodes[node].children)):
            _collect_json_asset_refs(doc, doc.nodes[node].children[i], out, depth + 1)


struct AssetDepGraph(Copyable, Movable):
    """Persistent directed asset dependency graph (`dep_graph.bin`) tracking `.flmeta`, `.gltf`,
    `.flmat`, `.flprefab`, `.flscn`, and `.flanim` edges with transitive reverse invalidation."""
    var edges: Dict[String, List[String]]
    var reverse_edges: Dict[String, List[String]]

    def __init__(out self):
        self.edges = Dict[String, List[String]]()
        self.reverse_edges = Dict[String, List[String]]()

    def __init__(out self, *, copy: Self):
        self.edges = copy.edges.copy()
        self.reverse_edges = copy.reverse_edges.copy()

    @staticmethod
    def _append_unique(mut lst: List[String], item: String):
        for i in range(len(lst)):
            if lst[i] == item:
                return
        lst.append(item)

    @staticmethod
    def _norm_dep_key(path: String) -> String:
        """Canonicalizes path and strips leading `assets/` prefix aliases so `assets/x` and `x` unify (#068)."""
        var c = canonicalize_asset_rel_path(path)
        while c.startswith("assets/") and c.byte_length() > 7:
            var stripped = String(c[byte=7:])
            c = stripped^
        return c^

    def add_edge(mut self, asset_rel: String, dep_rel: String):
        """Records that canonical `asset_rel` depends on canonical `dep_rel`."""
        var c_asset = Self._norm_dep_key(asset_rel)
        var c_dep = Self._norm_dep_key(dep_rel)
        if c_asset.byte_length() == 0 or c_dep.byte_length() == 0 or c_asset == c_dep:
            return
        var fwd = self.edges.get(c_asset)
        var flist = fwd.value().copy() if fwd else List[String]()
        Self._append_unique(flist, c_dep)
        self.edges[c_asset] = flist^

        var rev = self.reverse_edges.get(c_dep)
        var rlist = rev.value().copy() if rev else List[String]()
        Self._append_unique(rlist, c_asset)
        self.reverse_edges[c_dep] = rlist^

    def clear_asset(mut self, asset_rel: String):
        """Removes all outgoing dependency edges for canonical `asset_rel` (keeping reverse edges consistent)."""
        var c_asset = Self._norm_dep_key(asset_rel)
        var old_opt = self.edges.get(c_asset)
        if not old_opt:
            return
        var old_deps = old_opt.value().copy()
        for di in range(len(old_deps)):
            var dep = old_deps[di]
            var rev_opt = self.reverse_edges.get(dep)
            if rev_opt:
                var rl = rev_opt.value().copy()
                var i = len(rl) - 1
                while i >= 0:
                    if rl[i] == c_asset:
                        _ = rl.pop(i)
                    i -= 1
                self.reverse_edges[dep] = rl^
        self.edges[c_asset] = List[String]()

    def prune_missing(mut self, active_rel_paths: List[String]) -> Int:
        """Removes dependency graph entries for deleted/missing assets not present in `active_rel_paths`,
        clearing reverse edges and popping stale keys from `edges` (`#068`). Returns pruned asset count."""
        var active = Dict[String, Bool]()
        for i in range(len(active_rel_paths)):
            var norm = Self._norm_dep_key(active_rel_paths[i])
            if norm.byte_length() > 0:
                active[norm] = True
        var stale = List[String]()
        for key in self.edges.keys():
            if not active.get(key, False):
                stale.append(key)
        for i in range(len(stale)):
            var k = stale[i]
            self.clear_asset(k)
            try:
                _ = self.edges.pop(k)
            except:
                pass
        var empty_rev = List[String]()
        for ritem in self.reverse_edges.items():
            if len(ritem.value) == 0:
                empty_rev.append(ritem.key)
        for i in range(len(empty_rev)):
            try:
                _ = self.reverse_edges.pop(empty_rev[i])
            except:
                pass
        return len(stale)

    def dependencies_of(self, asset_rel: String) -> List[String]:
        var c_asset = Self._norm_dep_key(asset_rel)
        var hit = self.edges.get(c_asset)
        return hit.value().copy() if hit else List[String]()

    def dependents_of(self, dep_rel: String) -> List[String]:
        """BFS transitive closure of all assets affected when canonical `dep_rel` changes."""
        var c_dep = Self._norm_dep_key(dep_rel)
        var visited = Dict[String, Bool]()
        var queue = List[String]()
        var out = List[String]()
        visited[c_dep] = True
        queue.append(c_dep)
        var head = 0
        while head < len(queue):
            var cur = queue[head]
            head += 1
            var rev = self.reverse_edges.get(cur)
            if not rev:
                continue
            ref rlist = rev.value()
            for i in range(len(rlist)):
                var nxt = rlist[i]
                if not visited.get(nxt, False):
                    visited[nxt] = True
                    out.append(nxt)
                    queue.append(nxt)
        return out^

    def scan_asset_dependencies(mut self, full_path: String, rel_path: String):
        """Extracts and updates direct dependency edges for `rel_path` (`.flmeta`, `.gltf`,
        `.flmat`, `.flprefab`, `.flscn`, `.flanim`)."""
        var clean_rel = Self._norm_dep_key(rel_path)
        self.clear_asset(clean_rel)
        if clean_rel.byte_length() == 0:
            return
        if not clean_rel.endswith(".flmeta"):
            self.add_edge(clean_rel, clean_rel + ".flmeta")
        if full_path.byte_length() == 0:
            return
        if (
            clean_rel.endswith(".gltf")
            or clean_rel.endswith(".flmat")
            or clean_rel.endswith(".flprefab")
            or clean_rel.endswith(".flscn")
            or clean_rel.endswith(".flanim")
            or clean_rel.endswith(".flmodel")
        ):
            var raw = read_bytes(full_path)
            if len(raw) == 0:
                return
            var doc = parse_json(raw)
            if not doc.valid:
                return
            if clean_rel.endswith(".gltf"):
                var base = parent_directory(full_path)
                for table in [String("buffers"), String("images")]:
                    var entries = doc.object_get(doc.root, table)
                    for i in range(doc.array_size(entries)):
                        var uri = doc.text(doc.object_get(doc.at(entries, i), "uri"))
                        if not uri or uri.startswith("data:"):
                            continue
                        try:
                            var path = resolve_gltf_relative_confined(uri, base)
                            self.add_edge(clean_rel, _dep_join_rel(clean_rel, path.rel()))
                        except:
                            continue
            else:
                var refs = List[String]()
                _collect_json_asset_refs(doc, doc.root, refs)
                for i in range(len(refs)):
                    var resolved = _dep_join_rel(clean_rel, refs[i])
                    if resolved.byte_length() > 0:
                        self.add_edge(clean_rel, resolved)
        elif clean_rel.endswith(".usda"):
            var raw = read_bytes(full_path)
            if len(raw) == 0:
                return
            var refs = _collect_usda_asset_refs(raw)
            for i in range(len(refs)):
                var resolved = _dep_join_rel(clean_rel, refs[i])
                if resolved.byte_length() > 0:
                    self.add_edge(clean_rel, resolved)

    def edge_count(self) -> Int:
        var total = 0
        for e in self.edges.items():
            total += len(e.value)
        return total

    def save_bin(self, path: String) -> Bool:
        """Atomically persists this dependency graph to `path` (`dep_graph.bin`)."""
        var parent = parent_directory(path)
        if parent.byte_length() > 0 and parent != ".":
            _ = make_dirs(parent)
        var w = BlobWriter()
        w.begin(_DEP_GRAPH_TAG, _DEP_GRAPH_VERSION)
        w.u32(UInt32(len(self.edges)))
        for item in self.edges.items():
            w.text(item.key)
            w.u32(UInt32(len(item.value)))
            for di in range(len(item.value)):
                w.text(item.value[di])
        w.end()
        return write_file_durable(path, w.data, sync=False)

    @staticmethod
    def load_bin(path: String) -> AssetDepGraph:
        """Loads a persisted `dep_graph.bin` (returns an empty graph if missing or corrupted)."""
        var g = AssetDepGraph()
        var raw = read_bytes(path)
        if len(raw) < 12:
            return g^
        try:
            var r = BlobReader(raw^)
            if r.enter(_DEP_GRAPH_TAG, _DEP_GRAPH_VERSION) != _DEP_GRAPH_VERSION:
                return AssetDepGraph()
            var n_assets = Int(r.u32())
            if r.failed or n_assets < 0 or n_assets > 1 << 20:
                return AssetDepGraph()
            for _ in range(n_assets):
                var asset_rel = r.text()
                var n_deps = Int(r.u32())
                if r.failed or n_deps < 0 or n_deps > 65536:
                    return AssetDepGraph()
                for _ in range(n_deps):
                    var dep_rel = r.text()
                    if r.failed:
                        return AssetDepGraph()
                    g.add_edge(asset_rel, dep_rel)
            r.leave()
            if r.failed:
                return AssetDepGraph()
        except:
            return AssetDepGraph()
        return g^


comptime DEFAULT_COOK_CACHE_MAX_BYTES: Int = 512 * 1024 * 1024  # 512 MiB default `.flcook` DDC budget


def prune_cook_cache_lru(cache_dir: String, max_bytes: Int = DEFAULT_COOK_CACHE_MAX_BYTES) -> Int:
    """Enforces a byte budget on `.flcook` DDC files in `cache_dir`, evicting oldest-mtime entries first.
    Returns the number of `.flcook` cache files removed."""
    if cache_dir.byte_length() == 0 or max_bytes < 0:
        return 0
    var clean = _strip_trailing_slashes(cache_dir)
    var names = list_directory(clean)
    var paths = List[String]()
    var sizes = List[Int]()
    var mtimes = List[Int]()
    var total_bytes = 0
    for i in range(len(names)):
        ref nm = names[i]
        if not nm.endswith(".flcook"):
            continue
        var full = clean + "/" + nm
        var st = _file_stat_tuple(full)
        if st[0] < 0:
            continue
        paths.append(full)
        sizes.append(st[0])
        mtimes.append(st[1])
        total_bytes += st[0]
    if total_bytes <= max_bytes:
        return 0

    # Deterministic O(N log N) stable sort by ascending mtime_ns so least-recently-used entries evict first.
    var order = stable_order(mtimes)
    var n = len(order)

    var evicted = 0
    for oi in range(n):
        if total_bytes <= max_bytes:
            break
        var idx = order[oi]
        if remove_file(paths[idx]):
            total_bytes -= sizes[idx]
            evicted += 1
    return evicted


def lookup_or_cook_ddc(
    source_bytes: List[UInt8],
    meta: AssetMeta,
    rel_path: String,
    full_path: String = "",
    cache_dir: String = DEFAULT_COOK_CACHE_DIR,
    force_normal: Bool = False,
    allow_auto_pool: Bool = True,
) -> Tuple[CookedAssetBundle, Bool]:
    """Shared `.flcook` Derived Data Cache (DDC) lookup/store for both `cook_workspace` and
    `AssetServer` loose-loading. Pass `allow_auto_pool=False` from worker threads to prevent
    nested transient `JobPool` oversubscription (`#068`). Returns `(bundle, was_cache_hit)`."""
    var key = compute_cook_cache_key(source_bytes, meta, full_path)
    var effective_key = (key + "_nrm") if force_normal else key
    var cache_file = (cache_dir + "/" + effective_key + ".flcook") if cache_dir.byte_length() > 0 else String()
    if cache_file.byte_length() > 0:
        var cached = _load_bundle_from_cache(cache_file, rel_path)
        if cached.valid:
            return (cached^, True)
    var cooked: CookedAssetBundle
    if force_normal:
        cooked = cook_png_texture_bundle(
            source_bytes, meta, rel_path, force_normal=True, allow_auto_pool=allow_auto_pool
        )
    else:
        cooked = cook_single_source_bytes(
            source_bytes, meta, rel_path, full_path, cache_dir, allow_auto_pool=allow_auto_pool
        )
    if cooked.valid and cache_file.byte_length() > 0:
        _ = make_dirs(cache_dir)
        _ = _save_bundle_to_cache(cache_file, cooked)
    return (cooked^, False)
