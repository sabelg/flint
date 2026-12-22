"""Sketch asset lookup in mounted project packs and tracking of loose editing sources."""

from std.collections import Dict, List
from flint.assets.bc_compress import decode_bc5_normals, decode_bc6h_hdr, decode_bc7_rgba
from flint.assets.asset_ref import normalize_asset_rel_path
from flint.assets.flpk_v3 import (
    ASSET_KIND_RAW, ASSET_KIND_TEXTURE, ASSET_KIND_HDR, SUB_ID_SOURCE_GLB, TEX_FMT_BC6H_UFLOAT, TEX_FMT_BC5_UNORM, TEX_FMT_BC7_SRGB,
    TEX_FMT_BC7_UNORM, decode_texture_tail_slab, mip_to_sub_id,
)
from flint.assets.glb_native import load_native_glb, parse_native_glb
from flint.assets.city_gis import parse_b3dm_glb_payload
from flint.assets.model import NativeModel
from flint.assets.hdr_image import HdrImage, decode_hdr_or_exr
from flint.assets.jpeg import decode_image_auto
from flint.assets.server import AssetServer
from flint.platform.os import file_stamp, read_bytes
from flint.platform.vulkan import FORMAT_BC5_UNORM, FORMAT_BC7_SRGB, FORMAT_BC7_UNORM
from flint.render.render_world import ScalableRenderer


def packed_entry(server: AssetServer, path: String, sub_id: UInt16) -> Tuple[Int, Int]:
    var rel = normalize_asset_rel_path(path)
    if not rel[0] or not rel[1]:
        return (-1, -1)
    return server._find_in_mounts_by_path(rel[1], sub_id)


def packed_model_entry(server: AssetServer, path: String) -> Tuple[Int, Int]:
    var loc = packed_entry(server, path, 0)
    if loc[0] < 0:
        return (-1, -1)
    ref archive = server.mounts[loc[0]]
    var primary = archive.toc_entry(loc[1])
    if primary.asset_kind == ASSET_KIND_RAW:
        return loc
    var source = archive.find_by_uuid(primary.uuid, SUB_ID_SOURCE_GLB)
    return (loc[0], source) if source >= 0 else (-1, -1)


def _decode_b3dm_model(bytes: List[UInt8], path: String) -> NativeModel:
    var parsed = parse_b3dm_glb_payload(bytes, path)
    if not parsed[0]:
        return NativeModel()
    return parsed[1].copy()


def read_sketch_bytes(
    path: String, server: Optional[Pointer[AssetServer, ImmutAnyOrigin]], mut asset_files: SketchAssetFiles,
) -> List[UInt8]:
    """Read raw asset bytes from mounted `.flpk` archives or track and read loose files."""
    if server:
        ref srv = server.value()[]
        var loc = packed_entry(srv, path, 0)
        if loc[0] >= 0:
            return srv.mounts[loc[0]].read_entry_bytes(loc[1])
    asset_files.track(path)
    return read_bytes(path)


def read_sketch_model(
    path: String, server: Optional[Pointer[AssetServer, ImmutAnyOrigin]], mut dependencies: List[String],
) -> NativeModel:
    var is_b3dm = path.lower().endswith(".b3dm")
    if server:
        ref srv = server.value()[]
        var loc = packed_model_entry(srv, path)
        if loc[0] >= 0:
            var payload = srv.mounts[loc[0]].read_entry_bytes(loc[1])
            if is_b3dm:
                return _decode_b3dm_model(payload, path)
            return parse_native_glb(payload, path)
    if is_b3dm:
        return _decode_b3dm_model(read_bytes(path), path)
    return load_native_glb(path, dependencies)


struct SketchAssetFiles(Movable):
    var watching: Bool
    var loose: Dict[String, Tuple[Int, Int]]
    var invalid: Dict[String, Bool]
    var dependencies: Dict[String, Dict[String, Tuple[Int, Int]]]
    var model_paths: Dict[String, Bool]
    var textures: Dict[String, Tuple[Int, UInt64]]

    def __init__(out self):
        self.watching = False
        self.loose = Dict[String, Tuple[Int, Int]]()
        self.invalid = Dict[String, Bool]()
        self.dependencies = Dict[String, Dict[String, Tuple[Int, Int]]]()
        self.model_paths = Dict[String, Bool]()
        self.textures = Dict[String, Tuple[Int, UInt64]]()

    def track(mut self, path: String, model: Bool = False):
        if self.watching and path not in self.loose:
            self.loose[path] = file_stamp(path)
            if model:
                self.model_paths[path] = True

    def track_dependencies(mut self, model: String, paths: List[String]):
        var stamps = Dict[String, Tuple[Int, Int]]()
        for path in paths:
            stamps[path] = file_stamp(path)
        self.dependencies[model] = stamps^

    def clear(mut self):
        self.dependencies.clear()
        self.loose.clear()
        self.invalid.clear()
        self.model_paths.clear()
        self.textures.clear()

    def changed(mut self) -> Bool:
        # Editors can unlink, truncate, then replace. Retain the last complete scene
        # while any changed input is missing or undecodable.
        var updates = List[String]()
        for item in self.loose.items():
            if file_stamp(item.key) != item.value:
                updates.append(item.key)
            else:
                var watched = self.dependencies.get(item.key)
                if not watched:
                    continue
                for dependency in watched.value().items():
                    if file_stamp(dependency.key) != dependency.value:
                        updates.append(item.key)
                        break
        for path in updates:
            var stamp = file_stamp(path)
            self.loose[path] = stamp
            var valid = False
            if stamp[0] > 0:
                var lower_path = path.lower()
                if path in self.model_paths:
                    var files = List[String]()
                    if lower_path.endswith(".b3dm"):
                        valid = _decode_b3dm_model(read_bytes(path), path).loaded()
                    else:
                        valid = load_native_glb(path, files).loaded()
                    self.track_dependencies(path, files)
                elif lower_path.endswith(".hdr") or lower_path.endswith(".exr"):
                    valid = decode_hdr_or_exr(read_bytes(path)).valid
                elif lower_path.endswith(".ply") or lower_path.endswith(".splat") or lower_path.endswith(".spz"):
                    valid = len(read_bytes(path)) > 0
                else:
                    valid = decode_image_auto(read_bytes(path), 4096).valid
            if valid:
                _ = self.invalid.pop(path, False)
            else:
                self.invalid[path] = True
        return len(updates) > 0 and len(self.invalid) == 0

    def read_environment(
        mut self, path: String, server: Optional[Pointer[AssetServer, ImmutAnyOrigin]],
    ) -> HdrImage:
        if server:
            ref srv = server.value()[]
            var loc = packed_entry(srv, path, 0)
            if loc[0] >= 0:
                ref archive = srv.mounts[loc[0]]
                var entry = archive.toc_entry(loc[1])
                var payload = archive.read_entry_bytes(loc[1])
                if entry.asset_kind == ASSET_KIND_RAW:
                    return decode_hdr_or_exr(payload)
                var image = HdrImage()
                if entry.asset_kind != ASSET_KIND_HDR:
                    return image^
                var tail = decode_texture_tail_slab(payload)
                if not tail[0] or tail[1].tex_format != TEX_FMT_BC6H_UFLOAT:
                    return image^
                var blocks = tail[2][0].copy()
                if tail[1].tail_first_mip > 0:
                    var index = archive.find_by_uuid(entry.uuid, mip_to_sub_id(0))
                    if index < 0:
                        return image^
                    blocks = archive.read_entry_bytes(index)
                image.width = Int(tail[1].width)
                image.height = Int(tail[1].height)
                image.pixels = decode_bc6h_hdr(blocks, image.width, image.height)
                image.valid = len(image.pixels) > 0
                return image^
        self.track(path)
        return decode_hdr_or_exr(read_bytes(path))

    def load_packed_texture(
        mut self, server: AssetServer, role: String, mut renderer: ScalableRenderer,
        loc: Tuple[Int, Int],
    ) -> Int:
        ref archive = server.mounts[loc[0]]
        var entry = archive.toc_entry(loc[1])
        if not renderer.uses_vulkan() and not renderer.texture_bake.enabled:
            return -1
        if entry.asset_kind == ASSET_KIND_RAW:
            var image = decode_image_auto(archive.read_entry_bytes(loc[1]), 4096)
            if not image.valid:
                return -1
            var kind = 0 if role == "albedo" else (1 if role == "normal" else 2)
            return renderer.upload_procedural_texture(image.pixels, image.width, image.height, kind, srgb=kind == 0)
        if entry.asset_kind != ASSET_KIND_TEXTURE:
            return -1
        var key = role + ":" + archive.path + ":" + String(archive.header.toc_crc64) + ":" + String(loc[1])
        var cached = self.textures.get(key)
        if cached and renderer.uses_vulkan():
            var old = cached.value()
            ref generations = renderer.gpu_slot[0].bindless_slot_generations
            if old[0] < len(generations) and generations[old[0]] == old[1]:
                return old[0]
        var tail = decode_texture_tail_slab(archive.read_entry_bytes(loc[1]))
        if not tail[0]:
            return -1
        ref hdr = tail[1]
        var w = Int(hdr.width)
        var h = Int(hdr.height)
        var levels = Int(hdr.mip_count)
        if w < 1 or h < 1 or w > 16384 or h > 16384 or w > 40_000_000 // h:
            return -1
        var fmt = FORMAT_BC7_SRGB if role == "albedo" else FORMAT_BC7_UNORM
        if hdr.tex_format == TEX_FMT_BC5_UNORM:
            fmt = FORMAT_BC5_UNORM
        elif hdr.tex_format != TEX_FMT_BC7_SRGB and hdr.tex_format != TEX_FMT_BC7_UNORM:
            return -1
        if renderer.texture_bake.enabled:
            var mip = archive.find_by_uuid(entry.uuid, mip_to_sub_id(0)) if hdr.tail_first_mip > 0 else -1
            var blocks = archive.read_entry_bytes(mip) if hdr.tail_first_mip > 0 else tail[2][0].copy()
            if len(blocks) != ((w+3)//4)*((h+3)//4)*16:
                return -1
            if fmt == FORMAT_BC5_UNORM:
                var normals = decode_bc5_normals(blocks, w, h)
                var pixels = List[UInt32](capacity=len(normals))
                for n in normals:
                    var r = UInt32((n.x*0.5+0.5)*255+0.5)
                    var g = UInt32((n.y*0.5+0.5)*255+0.5)
                    var b = UInt32((n.z*0.5+0.5)*255+0.5)
                    pixels.append(0xFF000000 | (r << 16) | (g << 8) | b)
                return renderer.texture_bake.add(pixels, w, h)
            return renderer.texture_bake.add(decode_bc7_rgba(blocks, w, h), w, h)
        ref gpu = renderer.gpu_slot[0]
        var slot = gpu.allocate_bindless_texture_slot(w, h, levels, fmt)
        if slot < 0:
            return -1
        if slot > 254:
            gpu.evict_bindless_texture_slot(slot)
            return -1
        for m in range(levels - 1, -1, -1):
            var mw = max(1, w >> m)
            var mh = max(1, h >> m)
            if m < Int(hdr.tail_first_mip):
                var mip = archive.find_by_uuid(entry.uuid, mip_to_sub_id(m))
                tail[2][m] = archive.read_entry_bytes(mip)
            ref payload = tail[2][m]
            if len(payload) != ((mw + 3) // 4) * ((mh + 3) // 4) * 16 or (
                gpu.upload_bindless_mip_staged(slot, m, mw, mh, Int(payload.unsafe_ptr()), len(payload)) <= 0
            ):
                gpu.evict_bindless_texture_slot(slot)
                return -1
        self.textures[key] = (slot, gpu.bindless_slot_generations[slot])
        return slot
