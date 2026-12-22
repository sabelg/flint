"""Pure-Mojo binary glTF 2.0 (.glb) serializer for NativeModel."""
from std.math import isfinite
from flint.platform.os import write_bytes
from flint.core.math import Mat4, Vec3
from flint.assets.draco import encode_draco_mesh_with_remap
from flint.assets.glb_native import (
    GltfCamera,
    GltfMaterialExtension,
    GltfPunctualLight,
    GltfSceneExtras,
    meshopt_encode_index_buffer,
    meshopt_encode_vertex_buffer_v1,
)
from flint.assets.image import encode_png, srgb_u8_to_linear
from flint.assets.jpeg import encode_jpeg_baseline
from flint.assets.json_write import json_quote
from flint.assets.model import INTERP_CUBICSPLINE, INTERP_LINEAR, INTERP_STEP, NativeAnimation, NativeModel, NativeMesh


def _finalize_vertex_bv(
    mut bin_data: List[UInt8],
    mut buffer_views: List[String],
    mut extensions_used: Dict[String, Bool],
    mut extensions_required: Dict[String, Bool],
    off: Int,
    vcount: Int,
    stride: Int,
    emit_stride: Bool,
    compress_meshopt: Bool,
) -> Int:
    """Emits a vertex `bufferView`, optionally compressing `[off..len(bin_data)]` with `EXT_meshopt_compression`."""
    var raw_len = len(bin_data) - off
    var bv = len(buffer_views)
    var stride_str = (', "byteStride": ' + String(stride)) if emit_stride else String("")
    if compress_meshopt and vcount > 0 and stride > 0 and (stride & 3) == 0 and raw_len == vcount * stride:
        var raw = List[UInt8](capacity=raw_len)
        for i in range(raw_len):
            raw.append(bin_data[off + i])
        var enc = meshopt_encode_vertex_buffer_v1(raw, vcount, stride)
        if len(enc) > 0:
            bin_data.resize(off, UInt8(0))
            var comp_off = len(bin_data)
            for i in range(len(enc)):
                bin_data.append(enc[i])
            pad4(bin_data, 0)
            extensions_used["EXT_meshopt_compression"] = True
            extensions_required["EXT_meshopt_compression"] = True
            buffer_views.append(
                '{"buffer": 0, "byteOffset": 0, "byteLength": '
                + String(raw_len)
                + stride_str
                + ', "target": 34962, "extensions": {"EXT_meshopt_compression": {"buffer": 0, "byteOffset": '
                + String(comp_off)
                + ', "byteLength": '
                + String(len(enc))
                + ', "byteStride": '
                + String(stride)
                + ', "count": '
                + String(vcount)
                + ', "mode": "ATTRIBUTES"}}}'
            )
            return bv
    pad4(bin_data, 0)
    buffer_views.append(
        '{"buffer": 0, "byteOffset": '
        + String(off)
        + ', "byteLength": '
        + String(raw_len)
        + stride_str
        + ', "target": 34962}'
    )
    return bv


def append_u32_le(mut out: List[UInt8], value: Int):
    out.append(UInt8(value & 255))
    out.append(UInt8((value >> 8) & 255))
    out.append(UInt8((value >> 16) & 255))
    out.append(UInt8((value >> 24) & 255))


def append_u16_le(mut out: List[UInt8], value: Int):
    var clamped = max(0, min(65535, value))
    out.append(UInt8(clamped & 255))
    out.append(UInt8((clamped >> 8) & 255))


def append_i16_le(mut out: List[UInt8], value: Int):
    var clamped = max(-32767, min(32767, value))
    var u = clamped & 0xFFFF
    out.append(UInt8(u & 255))
    out.append(UInt8((u >> 8) & 255))


def append_i8(mut out: List[UInt8], value: Int):
    var clamped = max(-127, min(127, value))
    out.append(UInt8(clamped & 0xFF))


def _quant_snorm16(v: Float32) -> Int:
    var c = max(Float32(-1.0), min(Float32(1.0), v if isfinite(v) else Float32(0.0)))
    var scaled = c * Float32(32767.0)
    return Int(scaled + Float32(0.5)) if scaled >= Float32(0.0) else Int(scaled - Float32(0.5))


def _quant_snorm8(v: Float32) -> Int:
    var c = max(Float32(-1.0), min(Float32(1.0), v if isfinite(v) else Float32(0.0)))
    var scaled = c * Float32(127.0)
    return Int(scaled + Float32(0.5)) if scaled >= Float32(0.0) else Int(scaled - Float32(0.5))


def _quant_unorm16(v: Float32) -> Int:
    var c = max(Float32(0.0), min(Float32(1.0), v if isfinite(v) else Float32(0.0)))
    return Int(c * Float32(65535.0) + Float32(0.5))


def append_f32_le(mut out: List[UInt8], value: Float32):
    var copy = value if isfinite(value) else Float32(0.0)
    var bits = Pointer(to=copy).unsafe_bitcast[UInt32]()[unsafe_offset=0]
    append_u32_le(out, Int(bits))


def pad4(mut out: List[UInt8], pad_byte: UInt8 = 0):
    while len(out) % 4 != 0:
        out.append(pad_byte)


def fmt_f32(value: Float32) -> String:
    if not isfinite(value):
        return "0.0"
    return String(Float64(value))


def _append_accessor(
    mut binary: List[UInt8], mut views: List[String], mut accessors: List[String],
    view_base: Int, accessor_base: Int, values: List[Float32], count: Int,
    kind: String, bounds: String = "", target: Int = 0,
) -> Int:
    pad4(binary)
    var offset = len(binary)
    for value in values:
        append_f32_le(binary, value)
    var view = view_base + len(views)
    views.append('{"buffer":0,"byteOffset":' + String(offset)
                 + ',"byteLength":' + String(len(binary) - offset)
                 + (',"target":' + String(target) if target else String()) + "}")
    var index = accessor_base + len(accessors)
    accessors.append('{"bufferView":' + String(view) + ',"componentType":5126,"count":'
                     + String(count) + ',"type":' + json_quote(kind) + bounds + "}")
    return index


def animation_json(
    mut binary: List[UInt8], mut views: List[String], mut accessors: List[String],
    view_base: Int, accessor_base: Int, anim: NativeAnimation, node_count: Int, name: String,
) raises -> String:
    var channels = List[String]()
    var samplers = List[String]()
    if not anim.channels:
        raise Error("Animation has no channels")
    if not isfinite(anim.duration) or anim.duration < Float32(0.0):
        raise Error("Animation duration must be finite and non-negative")
    var first_time_accessor = -1
    var clip_end = Float32(0)
    for i in range(len(anim.channels)):
        ref ch = anim.channels[i]
        if ch.node < 0 or ch.node >= node_count or ch.path < 0 or ch.path > 3:
            raise Error("Invalid animation target at channel " + String(i))
        if not ch.times:
            raise Error("Animation channel has no keys")
        var previous = Float32(-1)
        for t in ch.times:
            if not isfinite(t) or t < 0 or t <= previous:
                raise Error("Animation key times must be finite, non-negative and increasing")
            previous = t
        clip_end = max(clip_end, previous)
        var mode = INTERP_STEP if ch.step else ch.interp_mode
        if mode != INTERP_LINEAR and mode != INTERP_STEP and mode != INTERP_CUBICSPLINE:
            raise Error("Unknown animation interpolation")
        if mode == INTERP_CUBICSPLINE and len(ch.times) < 2:
            raise Error("Cubic animation channels need at least two keys")
        var output_count = len(ch.times) * (3 if mode == INTERP_CUBICSPLINE else 1)
        if ch.components() == 0 or len(ch.values) != output_count * ch.components():
            raise Error("Animation value count does not match key times and interpolation")
        for v in ch.values:
            if not isfinite(v):
                raise Error("Animation channel values must be finite")

        # Uniform retarget bakes share one input accessor. Edited tracks can use their own grid.
        var time_accessor = first_time_accessor
        if i == 0 or ch.times != anim.channels[0].times:
            var bounds = ',"min":[' + String(Float64(ch.times[0])) + '],"max":[' + String(Float64(previous)) + "]"
            time_accessor = _append_accessor(binary, views, accessors, view_base, accessor_base,
                ch.times, len(ch.times), "SCALAR", bounds)
            if i == 0:
                first_time_accessor = time_accessor
        var value_accessor = _append_accessor(binary, views, accessors, view_base, accessor_base,
            ch.values, len(ch.values) if ch.path == 3 else output_count,
            "SCALAR" if ch.path == 3 else ("VEC4" if ch.path == 1 else "VEC3"))
        var interpolation = "CUBICSPLINE" if mode == INTERP_CUBICSPLINE else ("STEP" if mode == INTERP_STEP else "LINEAR")
        samplers.append('{"input":' + String(time_accessor) + ',"output":' + String(value_accessor)
                        + ',"interpolation":' + json_quote(interpolation) + "}")
        var path = "translation" if ch.path == 0 else ("rotation" if ch.path == 1 else ("scale" if ch.path == 2 else "weights"))
        channels.append('{"sampler":' + String(i) + ',"target":{"node":' + String(ch.node)
                        + ',"path":' + json_quote(path) + "}}")
    if not isfinite(anim.ground_speed) or anim.ground_speed < 0:
        raise Error("Animation ground speed must be finite and non-negative")
    # An edited clip can hold its last pose beyond the final keyframe.
    var duration = max(anim.duration, clip_end)
    var events = List[String]()
    for event in anim.events:
        if not event.kind or not isfinite(event.time) or event.time < 0 or event.time > duration:
            raise Error("Animation marker needs a kind and a time inside the clip")
        events.append('{"kind":' + json_quote(event.kind) + ',"arg":' + json_quote(event.arg)
                      + ',"time":' + String(Float64(event.time)) + "}")
    return ('{"name":' + json_quote(name) + ',"samplers":[' + ",".join(samplers)
                    + '],"channels":[' + ",".join(channels) + '],"extras":{"duration":' + fmt_f32(duration) + ',"loop":'
                    + ("true" if anim.loop else "false") + ',"speed":' + String(Float64(anim.ground_speed))
                    + ',"events":[' + ",".join(events) + "]}}")


def _morph_mesh_properties(source: NativeMesh, model: NativeModel) -> String:
    var count = source.morph_count
    if not count:
        return ""
    var names = source.morph_names.copy()
    if not names and len(model.morph_names) == count:
        names = model.morph_names.copy()
    var properties = String()
    if len(names) == count:
        var quoted = List[String]()
        for name in names:
            quoted.append(json_quote(name))
        properties += ',"extras":{"targetNames":[' + ",".join(quoted) + "]}"
    # A per-node rest weight overrides this mesh-level default on import.
    if len(model.morph_weights) == count:
        var defaults = List[String]()
        for weight in model.morph_weights:
            defaults.append(fmt_f32(weight))
        properties += ',"weights":[' + ",".join(defaults) + "]"
    return properties^


comptime TEXTURE_ROLE_UNUSED: Int = 0
comptime TEXTURE_ROLE_BASE_COLOR: Int = 1
comptime TEXTURE_ROLE_DATA: Int = 2


def texture_roles(model: NativeModel) -> List[Int]:
    """How each texture is used: base colour only, data (normal/ORM), or unused."""
    var role = List[Int](length=len(model.textures), fill=TEXTURE_ROLE_UNUSED)
    for ref m in model.meshes:
        if m.texture >= 0 and m.texture < len(role) and role[m.texture] == TEXTURE_ROLE_UNUSED:
            role[m.texture] = TEXTURE_ROLE_BASE_COLOR
        if m.normal_orm_texture >= 0 and m.normal_orm_texture < len(role):
            role[m.normal_orm_texture] = TEXTURE_ROLE_DATA
        if m.orm_texture >= 0 and m.orm_texture < len(role):
            role[m.orm_texture] = TEXTURE_ROLE_DATA
    return role^


def _opaque(pixels: List[UInt32], n: Int) -> Bool:
    for i in range(n):
        if (pixels[i] >> 24) != 255:
            return False
    return True


def encode_native_glb(
    mut model: NativeModel,
    jpeg_texture_mask: UInt64 = 0,
    quantize: Bool = False,
    compress_meshopt: Bool = False,
    scene_extras: GltfSceneExtras = GltfSceneExtras(),
    compress_draco: Bool = False,
    draco_pos_bits: Int = 14,
    draco_norm_bits: Int = 10,
    draco_uv_bits: Int = 12,
    draco_edgebreaker: Bool = True,
) -> List[UInt8]:
    """Serialize a NativeModel (meshes, nodes, materials, textures, skins, morphs + morph tangents,
    animations, cameras, punctual lights, material variants, and KHR material extensions) into a
    standard GLB 2.0 binary.

    When `quantize=True`, enables `KHR_mesh_quantization` (INT16 SNORM positions with exact
    dequantizing node TRS on static meshes, INT8 SNORM normals/tangents, UINT16 UNORM `[0, 1]`
    UVs, and UINT16 indices when `vertex_count <= 65535`) for ~2x smaller geometry payloads.
    When `compress_meshopt=True`, compresses vertex attributes (`ATTRIBUTES` v1) and triangle
    indices (`TRIANGLES`) with `EXT_meshopt_compression`.
    When `compress_draco=True`, compresses static mesh primitives with `KHR_draco_mesh_compression`
    using Pure-Mojo Draco v2.2 encoding (`encode_draco_mesh`, #065).
    """
    var bin_data = List[UInt8]()
    var buffer_views = List[String]()
    var accessors = List[String]()
    var images_json = List[String]()
    var textures_json = List[String]()
    var samplers_json = List[String]()
    var materials_json = List[String]()
    var extensions_used = Dict[String, Bool]()
    var extensions_required = Dict[String, Bool]()

    # Pre-compute shared quantization bounds for static meshes (no skins / no morph targets / no Draco)
    var can_quantize_pos = quantize and (not compress_draco) and len(model.skins) == 0
    if can_quantize_pos:
        for m_idx in range(len(model.meshes)):
            if len(model.meshes[m_idx].joints) > 0 or model.meshes[m_idx].morph_count > 0:
                can_quantize_pos = False
                break
    var q_center = Vec3(0, 0, 0)
    var q_scale = Float32(1.0)
    if can_quantize_pos:
        var has_any = False
        var gmin = Vec3(0, 0, 0)
        var gmax = Vec3(0, 0, 0)
        for m_idx in range(len(model.meshes)):
            ref m = model.meshes[m_idx]
            var vc = m.vertex_count()
            for v in range(vc):
                var px = m.positions[v * 3] if isfinite(m.positions[v * 3]) else Float32(0.0)
                var py = m.positions[v * 3 + 1] if isfinite(m.positions[v * 3 + 1]) else Float32(0.0)
                var pz = m.positions[v * 3 + 2] if isfinite(m.positions[v * 3 + 2]) else Float32(0.0)
                if not has_any:
                    gmin = Vec3(px, py, pz)
                    gmax = Vec3(px, py, pz)
                    has_any = True
                else:
                    gmin = Vec3(min(gmin.x, px), min(gmin.y, py), min(gmin.z, pz))
                    gmax = Vec3(max(gmax.x, px), max(gmax.y, py), max(gmax.z, pz))
        if has_any:
            q_center = (gmin + gmax) * Float32(0.5)
            var ext = (gmax - gmin) * Float32(0.5)
            q_scale = max(Float32(1.0e-5), max(ext.x, max(ext.y, ext.z)))
        else:
            can_quantize_pos = False

    # 1. Embed textures (passthrough undecoded bytes, JPEG only for opaque base-color under mask, lossless PNG otherwise)
    var tex_roles = texture_roles(model)
    for tex_idx in range(len(model.textures)):
        ref tex = model.textures[tex_idx]
        var img_bytes: List[UInt8]
        var mime_str: String
        if len(tex.pixels) == 0 and len(tex.encoded) > 0:
            img_bytes = tex.encoded.copy()
            mime_str = tex.mime if tex.mime.byte_length() > 0 else String("application/octet-stream")
        else:
            var w = tex.width
            var h = tex.height
            var pixels = tex.pixels.copy()
            if w <= 0 or h <= 0 or len(pixels) < w * h:
                w = 4
                h = 4
                pixels = List[UInt32](length=16, fill=0xFFFFFFFF)
            var as_jpeg = (
                tex_idx < 64
                and ((jpeg_texture_mask >> UInt64(tex_idx)) & 1) != 0
                and tex_roles[tex_idx] == TEXTURE_ROLE_BASE_COLOR
                and _opaque(pixels, w * h)
            )
            img_bytes = encode_jpeg_baseline(pixels, w, h, 94) if as_jpeg else encode_png(pixels, w, h, "", True)
            mime_str = "image/jpeg" if as_jpeg else "image/png"
        pad4(bin_data, 0)
        var offset = len(bin_data)
        for b in img_bytes:
            bin_data.append(b)
        var length = len(img_bytes)
        pad4(bin_data, 0)
        var bv_idx = len(buffer_views)
        buffer_views.append(
            '{"buffer": 0, "byteOffset": ' + String(offset) + ', "byteLength": ' + String(length) + "}"
        )
        var img_idx = len(images_json)
        images_json.append('{"bufferView": ' + String(bv_idx) + ', "mimeType": "' + mime_str + '"}')
        var sampler_suffix = String("")
        if tex.has_sampler():
            var s_idx = len(samplers_json)
            var sp = List[String]()
            if tex.mag_filter >= 0:
                sp.append('"magFilter": ' + String(tex.mag_filter))
            if tex.min_filter >= 0:
                sp.append('"minFilter": ' + String(tex.min_filter))
            if tex.wrap_s >= 0:
                sp.append('"wrapS": ' + String(tex.wrap_s))
            if tex.wrap_t >= 0:
                sp.append('"wrapT": ' + String(tex.wrap_t))
            samplers_json.append("{" + ", ".join(sp) + "}")
            sampler_suffix = ', "sampler": ' + String(s_idx)
        if mime_str == "image/webp":
            extensions_used["EXT_texture_webp"] = True
            textures_json.append('{"extensions": {"EXT_texture_webp": {"source": ' + String(img_idx) + "}}" + sampler_suffix + "}")
        else:
            textures_json.append('{"source": ' + String(img_idx) + sampler_suffix + "}")

    # 2. Serialize each NativeMesh's vertex attributes, indices, and PBR material
    var prim_exports = List[String]()
    for m_idx in range(len(model.meshes)):
        ref mesh = model.meshes[m_idx]
        var vcount = mesh.vertex_count()
        if vcount <= 0:
            prim_exports.append("")
            continue

        var pos_acc = -1
        var norm_acc = -1
        var uv_acc = -1
        var tang_acc = -1
        var uv1_acc = -1
        var col_acc = -1
        var jnt0_acc = -1
        var wgt0_acc = -1
        var jnt1_acc = -1
        var wgt1_acc = -1
        var idx_acc = -1
        var draco_ext_json = String("")
        var draco_encoded_skin = False
        var draco_remap = List[Int]()

        var has_valid_skin_extra = (
            len(mesh.joints_extra) == vcount * 4
            and len(mesh.weights_extra) == vcount * 4
        )
        var has_valid_skin = (
            len(mesh.joints) == vcount * 4
            and len(mesh.weights) == vcount * 4
            and (
                (len(mesh.joints_extra) == 0 and len(mesh.weights_extra) == 0)
                or has_valid_skin_extra
            )
        )
        var use_draco = (
            compress_draco
            and (
                (
                    len(mesh.joints) == 0
                    and len(mesh.weights) == 0
                    and len(mesh.joints_extra) == 0
                    and len(mesh.weights_extra) == 0
                )
                or has_valid_skin
            )
        )
        if use_draco:
            # #065: Seam-aware Edgebreaker works with morph targets (via `draco_remap` over
            # single/split-decoder vertex order) and 4/8-bone skinning (`JOINTS_0`/`JOINTS_1`).
            var eff_eb = draco_edgebreaker
            var drc_res = encode_draco_mesh_with_remap(
                mesh,
                draco_pos_bits,
                draco_norm_bits,
                draco_uv_bits,
                use_edgebreaker=eff_eb,
                allow_seams=True,
            )
            var drc_bytes = drc_res[0].copy()
            draco_remap = drc_res[1].copy()
            if len(drc_bytes) > 0:
                var draco_vcount = len(draco_remap) if len(draco_remap) > 0 else vcount
                pad4(bin_data, 0)
                var drc_off = len(bin_data)
                for b in drc_bytes:
                    bin_data.append(b)
                var drc_len = len(drc_bytes)
                pad4(bin_data, 0)
                var drc_bv = len(buffer_views)
                buffer_views.append(
                    '{"buffer": 0, "byteOffset": ' + String(drc_off) + ', "byteLength": ' + String(drc_len) + "}"
                )
                extensions_used["KHR_draco_mesh_compression"] = True
                extensions_required["KHR_draco_mesh_compression"] = True

                var min_x = Float32(0.0)
                var min_y = Float32(0.0)
                var min_z = Float32(0.0)
                var max_x = Float32(0.0)
                var max_y = Float32(0.0)
                var max_z = Float32(0.0)
                for v in range(vcount):
                    var px = mesh.positions[v * 3] if isfinite(mesh.positions[v * 3]) else Float32(0.0)
                    var py = mesh.positions[v * 3 + 1] if isfinite(mesh.positions[v * 3 + 1]) else Float32(0.0)
                    var pz = mesh.positions[v * 3 + 2] if isfinite(mesh.positions[v * 3 + 2]) else Float32(0.0)
                    if v == 0:
                        min_x = px; min_y = py; min_z = pz
                        max_x = px; max_y = py; max_z = pz
                    else:
                        min_x = min(min_x, px); min_y = min(min_y, py); min_z = min(min_z, pz)
                        max_x = max(max_x, px); max_y = max(max_y, py); max_z = max(max_z, pz)

                pos_acc = len(accessors)
                accessors.append(
                    '{"componentType": 5126, "count": ' + String(draco_vcount)
                    + ', "type": "VEC3", "min": [' + fmt_f32(min_x) + ", " + fmt_f32(min_y) + ", " + fmt_f32(min_z)
                    + '], "max": [' + fmt_f32(max_x) + ", " + fmt_f32(max_y) + ", " + fmt_f32(max_z) + "]}"
                )
                var drc_attrs = String('"POSITION": 0')
                if len(mesh.normals) >= vcount * 3:
                    norm_acc = len(accessors)
                    accessors.append('{"componentType": 5126, "count": ' + String(draco_vcount) + ', "type": "VEC3"}')
                    drc_attrs += ', "NORMAL": 1'
                if len(mesh.texcoords) >= vcount * 2:
                    uv_acc = len(accessors)
                    accessors.append('{"componentType": 5126, "count": ' + String(draco_vcount) + ', "type": "VEC2"}')
                    drc_attrs += ', "TEXCOORD_0": 2'
                if len(mesh.colors) >= vcount * 4:
                    var d_nonwhite = False
                    for c_i in range(vcount * 4):
                        if mesh.colors[c_i] != 255:
                            d_nonwhite = True
                            break
                    if d_nonwhite:
                        col_acc = len(accessors)
                        accessors.append(
                            '{"componentType": 5121, "normalized": true, "count": ' + String(draco_vcount) + ', "type": "VEC4"}'
                        )
                        drc_attrs += ', "COLOR_0": 3'
                if has_valid_skin:
                    jnt0_acc = len(accessors)
                    accessors.append('{"componentType": 5123, "count": ' + String(draco_vcount) + ', "type": "VEC4"}')
                    wgt0_acc = len(accessors)
                    accessors.append('{"componentType": 5126, "count": ' + String(draco_vcount) + ', "type": "VEC4"}')
                    drc_attrs += ', "JOINTS_0": 4, "WEIGHTS_0": 5'
                    if has_valid_skin_extra:
                        jnt1_acc = len(accessors)
                        accessors.append('{"componentType": 5123, "count": ' + String(draco_vcount) + ', "type": "VEC4"}')
                        wgt1_acc = len(accessors)
                        accessors.append('{"componentType": 5126, "count": ' + String(draco_vcount) + ', "type": "VEC4"}')
                        drc_attrs += ', "JOINTS_1": 6, "WEIGHTS_1": 7'
                    draco_encoded_skin = True
                var d_icount = (len(mesh.indices) // 3) * 3 if len(mesh.indices) >= 3 else (vcount // 3) * 3
                idx_acc = len(accessors)
                accessors.append('{"componentType": 5125, "count": ' + String(d_icount) + ', "type": "SCALAR"}')
                draco_ext_json = (
                    ',"extensions":{"KHR_draco_mesh_compression":{"bufferView":'
                    + String(drc_bv)
                    + ',"attributes":{'
                    + drc_attrs
                    + "}}}"
                )
            else:
                use_draco = False

        if not use_draco:
            # POSITION (VEC3 float32 or KHR_mesh_quantization INT16 SNORM + byteStride 8)
            pad4(bin_data, 0)
            var pos_off = len(bin_data)
            if can_quantize_pos:
                extensions_used["KHR_mesh_quantization"] = True
                extensions_required["KHR_mesh_quantization"] = True
                var qmin_x = 32767
                var qmin_y = 32767
                var qmin_z = 32767
                var qmax_x = -32767
                var qmax_y = -32767
                var qmax_z = -32767
                var inv_s = Float32(1.0) / q_scale
                for v in range(vcount):
                    var px = mesh.positions[v * 3] if isfinite(mesh.positions[v * 3]) else Float32(0.0)
                    var py = mesh.positions[v * 3 + 1] if isfinite(mesh.positions[v * 3 + 1]) else Float32(0.0)
                    var pz = mesh.positions[v * 3 + 2] if isfinite(mesh.positions[v * 3 + 2]) else Float32(0.0)
                    var qx = _quant_snorm16((px - q_center.x) * inv_s)
                    var qy = _quant_snorm16((py - q_center.y) * inv_s)
                    var qz = _quant_snorm16((pz - q_center.z) * inv_s)
                    qmin_x = min(qmin_x, qx); qmin_y = min(qmin_y, qy); qmin_z = min(qmin_z, qz)
                    qmax_x = max(qmax_x, qx); qmax_y = max(qmax_y, qy); qmax_z = max(qmax_z, qz)
                    append_i16_le(bin_data, qx)
                    append_i16_le(bin_data, qy)
                    append_i16_le(bin_data, qz)
                    # 2-byte pad per vertex so VEC3 INT16 obeys 4-byte vertex attribute alignment
                    bin_data.append(0)
                    bin_data.append(0)
                var pos_bv = _finalize_vertex_bv(
                    bin_data, buffer_views, extensions_used, extensions_required,
                    pos_off, vcount, 8, True, compress_meshopt,
                )
                pos_acc = len(accessors)
                accessors.append(
                    '{"bufferView": ' + String(pos_bv)
                    + ', "componentType": 5122, "normalized": true, "count": ' + String(vcount)
                    + ', "type": "VEC3", "min": [' + String(qmin_x) + ", " + String(qmin_y) + ", " + String(qmin_z)
                    + '], "max": [' + String(qmax_x) + ", " + String(qmax_y) + ", " + String(qmax_z) + "]}"
                )
            else:
                var min_x = Float32(0.0)
                var min_y = Float32(0.0)
                var min_z = Float32(0.0)
                var max_x = Float32(0.0)
                var max_y = Float32(0.0)
                var max_z = Float32(0.0)
                var has_pos = False
                for v in range(vcount):
                    var px = mesh.positions[v * 3] if isfinite(mesh.positions[v * 3]) else Float32(0.0)
                    var py = mesh.positions[v * 3 + 1] if isfinite(mesh.positions[v * 3 + 1]) else Float32(0.0)
                    var pz = mesh.positions[v * 3 + 2] if isfinite(mesh.positions[v * 3 + 2]) else Float32(0.0)
                    if not has_pos:
                        min_x = px; min_y = py; min_z = pz
                        max_x = px; max_y = py; max_z = pz
                        has_pos = True
                    else:
                        min_x = min(min_x, px)
                        min_y = min(min_y, py)
                        min_z = min(min_z, pz)
                        max_x = max(max_x, px)
                        max_y = max(max_y, py)
                        max_z = max(max_z, pz)
                    append_f32_le(bin_data, px)
                    append_f32_le(bin_data, py)
                    append_f32_le(bin_data, pz)
                var pos_bv = _finalize_vertex_bv(
                    bin_data, buffer_views, extensions_used, extensions_required,
                    pos_off, vcount, 12, False, compress_meshopt,
                )
                pos_acc = len(accessors)
                accessors.append(
                    '{"bufferView": ' + String(pos_bv)
                    + ', "componentType": 5126, "count": ' + String(vcount)
                    + ', "type": "VEC3", "min": [' + fmt_f32(min_x) + ", " + fmt_f32(min_y) + ", " + fmt_f32(min_z)
                    + '], "max": [' + fmt_f32(max_x) + ", " + fmt_f32(max_y) + ", " + fmt_f32(max_z) + "]}"
                )

            # NORMAL (VEC3 float32 or KHR_mesh_quantization INT8 SNORM + byteStride 4)
            pad4(bin_data, 0)
            var norm_off = len(bin_data)
            if quantize:
                extensions_used["KHR_mesh_quantization"] = True
                extensions_required["KHR_mesh_quantization"] = True
                for v in range(vcount):
                    var nx = mesh.normals[v * 3] if v * 3 + 2 < len(mesh.normals) else Float32(0)
                    var ny = mesh.normals[v * 3 + 1] if v * 3 + 2 < len(mesh.normals) else Float32(1)
                    var nz = mesh.normals[v * 3 + 2] if v * 3 + 2 < len(mesh.normals) else Float32(0)
                    var nvec = Vec3(nx, ny, nz).normalized()
                    if nvec.length_squared() < Float32(0.5):
                        nvec = Vec3(0, 1, 0)
                    append_i8(bin_data, _quant_snorm8(nvec.x))
                    append_i8(bin_data, _quant_snorm8(nvec.y))
                    append_i8(bin_data, _quant_snorm8(nvec.z))
                    bin_data.append(0)  # 4-byte vertex stride alignment
                var norm_bv = _finalize_vertex_bv(
                    bin_data, buffer_views, extensions_used, extensions_required,
                    norm_off, vcount, 4, True, compress_meshopt,
                )
                norm_acc = len(accessors)
                accessors.append(
                    '{"bufferView": ' + String(norm_bv) + ', "componentType": 5120, "normalized": true, "count": ' + String(vcount) + ', "type": "VEC3"}'
                )
            else:
                for v in range(vcount):
                    var nx = mesh.normals[v * 3] if v * 3 + 2 < len(mesh.normals) else Float32(0)
                    var ny = mesh.normals[v * 3 + 1] if v * 3 + 2 < len(mesh.normals) else Float32(1)
                    var nz = mesh.normals[v * 3 + 2] if v * 3 + 2 < len(mesh.normals) else Float32(0)
                    append_f32_le(bin_data, nx)
                    append_f32_le(bin_data, ny)
                    append_f32_le(bin_data, nz)
                var norm_bv = _finalize_vertex_bv(
                    bin_data, buffer_views, extensions_used, extensions_required,
                    norm_off, vcount, 12, False, compress_meshopt,
                )
                norm_acc = len(accessors)
                accessors.append(
                    '{"bufferView": ' + String(norm_bv) + ', "componentType": 5126, "count": ' + String(vcount) + ', "type": "VEC3"}'
                )

            # TEXCOORD_0 (VEC2 float32 or UINT16 UNORM when all UVs lie in [0, 1])
            pad4(bin_data, 0)
            var uv_off = len(bin_data)
            var uv0_unit = quantize
            if uv0_unit:
                for v in range(vcount):
                    var tu = mesh.texcoords[v * 2] if v * 2 + 1 < len(mesh.texcoords) else Float32(0)
                    var tv = mesh.texcoords[v * 2 + 1] if v * 2 + 1 < len(mesh.texcoords) else Float32(0)
                    if not isfinite(tu) or not isfinite(tv) or tu < Float32(0.0) or tu > Float32(1.0) or tv < Float32(0.0) or tv > Float32(1.0):
                        uv0_unit = False
                        break
            if uv0_unit:
                for v in range(vcount):
                    var tu = mesh.texcoords[v * 2] if v * 2 + 1 < len(mesh.texcoords) else Float32(0)
                    var tv = mesh.texcoords[v * 2 + 1] if v * 2 + 1 < len(mesh.texcoords) else Float32(0)
                    append_u16_le(bin_data, _quant_unorm16(tu))
                    append_u16_le(bin_data, _quant_unorm16(tv))
                var uv_bv = _finalize_vertex_bv(
                    bin_data, buffer_views, extensions_used, extensions_required,
                    uv_off, vcount, 4, False, compress_meshopt,
                )
                uv_acc = len(accessors)
                accessors.append(
                    '{"bufferView": ' + String(uv_bv) + ', "componentType": 5123, "normalized": true, "count": ' + String(vcount) + ', "type": "VEC2"}'
                )
            else:
                for v in range(vcount):
                    var tu = mesh.texcoords[v * 2] if v * 2 + 1 < len(mesh.texcoords) else Float32(0)
                    var tv = mesh.texcoords[v * 2 + 1] if v * 2 + 1 < len(mesh.texcoords) else Float32(0)
                    append_f32_le(bin_data, tu)
                    append_f32_le(bin_data, tv)
                var uv_bv = _finalize_vertex_bv(
                    bin_data, buffer_views, extensions_used, extensions_required,
                    uv_off, vcount, 8, False, compress_meshopt,
                )
                uv_acc = len(accessors)
                accessors.append(
                    '{"bufferView": ' + String(uv_bv) + ', "componentType": 5126, "count": ' + String(vcount) + ', "type": "VEC2"}'
                )

            # TANGENT (optional VEC4 float32 or KHR_mesh_quantization INT8 SNORM)
            if len(mesh.tangents) >= vcount * 4:
                pad4(bin_data, 0)
                var tang_off = len(bin_data)
                if quantize:
                    extensions_used["KHR_mesh_quantization"] = True
                    extensions_required["KHR_mesh_quantization"] = True
                    for v in range(vcount):
                        append_i8(bin_data, _quant_snorm8(mesh.tangents[v * 4 + 0]))
                        append_i8(bin_data, _quant_snorm8(mesh.tangents[v * 4 + 1]))
                        append_i8(bin_data, _quant_snorm8(mesh.tangents[v * 4 + 2]))
                        var tw = Float32(1.0) if mesh.tangents[v * 4 + 3] >= Float32(0.0) else Float32(-1.0)
                        append_i8(bin_data, _quant_snorm8(tw))
                    var tang_bv = _finalize_vertex_bv(
                        bin_data, buffer_views, extensions_used, extensions_required,
                        tang_off, vcount, 4, False, compress_meshopt,
                    )
                    tang_acc = len(accessors)
                    accessors.append(
                        '{"bufferView": ' + String(tang_bv) + ', "componentType": 5120, "normalized": true, "count": ' + String(vcount) + ', "type": "VEC4"}'
                    )
                else:
                    for v in range(vcount):
                        append_f32_le(bin_data, mesh.tangents[v * 4 + 0])
                        append_f32_le(bin_data, mesh.tangents[v * 4 + 1])
                        append_f32_le(bin_data, mesh.tangents[v * 4 + 2])
                        append_f32_le(bin_data, mesh.tangents[v * 4 + 3])
                    var tang_bv = _finalize_vertex_bv(
                        bin_data, buffer_views, extensions_used, extensions_required,
                        tang_off, vcount, 16, False, compress_meshopt,
                    )
                    tang_acc = len(accessors)
                    accessors.append(
                        '{"bufferView": ' + String(tang_bv) + ', "componentType": 5126, "count": ' + String(vcount) + ', "type": "VEC4"}'
                    )

            # TEXCOORD_1 (optional VEC2 float32)
            if len(mesh.texcoords1) >= vcount * 2:
                pad4(bin_data, 0)
                var uv1_off = len(bin_data)
                for v in range(vcount):
                    append_f32_le(bin_data, mesh.texcoords1[v * 2 + 0])
                    append_f32_le(bin_data, mesh.texcoords1[v * 2 + 1])
                var uv1_len = len(bin_data) - uv1_off
                var uv1_bv = len(buffer_views)
                buffer_views.append(
                    '{"buffer": 0, "byteOffset": ' + String(uv1_off) + ', "byteLength": ' + String(uv1_len) + ', "target": 34962}'
                )
                uv1_acc = len(accessors)
                accessors.append(
                    '{"bufferView": ' + String(uv1_bv) + ', "componentType": 5126, "count": ' + String(vcount) + ', "type": "VEC2"}'
                )

            # COLOR_0 (optional VEC4 normalized uint8 -> 5121 normalized)
            if len(mesh.colors) >= vcount * 4:
                var has_nonwhite = False
                for c_i in range(vcount * 4):
                    if mesh.colors[c_i] != 255:
                        has_nonwhite = True
                        break
                if has_nonwhite:
                    pad4(bin_data, 0)
                    var col_off = len(bin_data)
                    for c_i in range(vcount * 4):
                        bin_data.append(mesh.colors[c_i])
                    var col_len = len(bin_data) - col_off
                    pad4(bin_data, 0)
                    var col_bv = len(buffer_views)
                    buffer_views.append(
                        '{"buffer": 0, "byteOffset": ' + String(col_off) + ', "byteLength": ' + String(col_len) + ', "target": 34962}'
                    )
                    col_acc = len(accessors)
                    accessors.append(
                        '{"bufferView": ' + String(col_bv) + ', "componentType": 5121, "normalized": true, "count": ' + String(vcount) + ', "type": "VEC4"}'
                    )

            # INDICES (SCALAR uint16 = 5123 when quantize and vcount <= 65535, else uint32 = 5125)
            pad4(bin_data, 0)
            var idx_off = len(bin_data)
            var icount = len(mesh.indices) if len(mesh.indices) > 0 else vcount
            var use_u16_idx = quantize and vcount <= 65535
            var idx_stride = 2 if use_u16_idx else 4
            var idx_bv = len(buffer_views)
            var did_meshopt_idx = False
            if compress_meshopt and icount > 0 and (icount % 3) == 0:
                var idx_u32 = List[UInt32](capacity=icount)
                if len(mesh.indices) > 0:
                    for idx_val in mesh.indices:
                        idx_u32.append(UInt32(max(0, idx_val)))
                else:
                    for idx_val in range(vcount):
                        idx_u32.append(UInt32(idx_val))
                var enc_idx = meshopt_encode_index_buffer(idx_u32)
                if len(enc_idx) > 0:
                    for b in enc_idx:
                        bin_data.append(b)
                    pad4(bin_data, 0)
                    extensions_used["EXT_meshopt_compression"] = True
                    extensions_required["EXT_meshopt_compression"] = True
                    buffer_views.append(
                        '{"buffer": 0, "byteOffset": 0, "byteLength": '
                        + String(icount * idx_stride)
                        + ', "target": 34963, "extensions": {"EXT_meshopt_compression": {"buffer": 0, "byteOffset": '
                        + String(idx_off)
                        + ', "byteLength": '
                        + String(len(enc_idx))
                        + ', "byteStride": '
                        + String(idx_stride)
                        + ', "count": '
                        + String(icount)
                        + ', "mode": "TRIANGLES"}}}'
                    )
                    did_meshopt_idx = True
            if not did_meshopt_idx:
                if use_u16_idx:
                    if len(mesh.indices) > 0:
                        for idx_val in mesh.indices:
                            append_u16_le(bin_data, idx_val)
                    else:
                        for idx_val in range(vcount):
                            append_u16_le(bin_data, idx_val)
                else:
                    if len(mesh.indices) > 0:
                        for idx_val in mesh.indices:
                            append_u32_le(bin_data, idx_val)
                    else:
                        for idx_val in range(vcount):
                            append_u32_le(bin_data, idx_val)
                var idx_len = len(bin_data) - idx_off
                pad4(bin_data, 0)
                buffer_views.append(
                    '{"buffer": 0, "byteOffset": ' + String(idx_off) + ', "byteLength": ' + String(idx_len) + ', "target": 34963}'
                )
            idx_acc = len(accessors)
            var idx_ctype = "5123" if use_u16_idx else "5125"
            accessors.append(
                '{"bufferView": ' + String(idx_bv) + ', "componentType": ' + idx_ctype + ', "count": ' + String(icount) + ', "type": "SCALAR"}'
            )

        # MATERIAL
        var bc = mesh.base_color
        var b_r = srgb_u8_to_linear(Int((bc >> 16) & 255))
        var b_g = srgb_u8_to_linear(Int((bc >> 8) & 255))
        var b_b = srgb_u8_to_linear(Int(bc & 255))
        var b_a = Float32((bc >> 24) & 255) / 255.0
        var pbr_str = (
            '{"baseColorFactor": [' + fmt_f32(b_r) + ", " + fmt_f32(b_g) + ", " + fmt_f32(b_b) + ", " + fmt_f32(b_a) + "]"
            + ', "metallicFactor": ' + fmt_f32(mesh.metallic)
            + ', "roughnessFactor": ' + fmt_f32(mesh.roughness)
        )
        if mesh.texture >= 0 and mesh.texture < len(textures_json):
            pbr_str += ', "baseColorTexture": {"index": ' + String(mesh.texture) + ', "texCoord": ' + String(mesh.base_texcoord) + "}"
        if mesh.orm_texture >= 0 and mesh.orm_texture < len(textures_json):
            pbr_str += ', "metallicRoughnessTexture": {"index": ' + String(mesh.orm_texture) + ', "texCoord": ' + String(mesh.metal_rough_texcoord) + "}"
        pbr_str += "}"

        var alpha_str = "BLEND" if mesh.alpha_mode == 2 else ("MASK" if mesh.alpha_mode == 1 else "OPAQUE")
        var mat_str = (
            '{"pbrMetallicRoughness": ' + pbr_str
            + ', "alphaMode": ' + json_quote(alpha_str)
            + ', "doubleSided": ' + ("true" if mesh.double_sided else "false")
        )
        if mesh.material_name:
            mat_str += ', "name": ' + json_quote(mesh.material_name)
        if mesh.alpha_mode == 1:
            mat_str += ', "alphaCutoff": ' + fmt_f32(mesh.alpha_cutoff)
        if mesh.normal_orm_texture >= 0 and mesh.normal_orm_texture < len(textures_json):
            mat_str += ', "normalTexture": {"index": ' + String(mesh.normal_orm_texture) + ', "texCoord": ' + String(mesh.normal_texcoord) + "}"
        if mesh.occlusion_texture >= 0 and mesh.occlusion_texture < len(textures_json):
            mat_str += (
                ', "occlusionTexture": {"index": ' + String(mesh.occlusion_texture)
                + ', "texCoord": ' + String(mesh.occlusion_texcoord)
                + ', "strength": ' + fmt_f32(mesh.occlusion_strength) + "}"
            )
        if mesh.emissive_texture >= 0 and mesh.emissive_texture < len(textures_json):
            mat_str += (
                ', "emissiveTexture": {"index": ' + String(mesh.emissive_texture)
                + ', "texCoord": ' + String(mesh.emissive_texcoord) + "}"
            )
        var ext_parts = List[String]()
        if mesh.emissive_strength > 0.0001:
            var ef = mesh.emissive_color
            var em_max = max(Float32(0.0001), max(ef.x, max(ef.y, ef.z)))
            var norm_ef = ef * (min(Float32(1.0), mesh.emissive_strength) / em_max)
            mat_str += ', "emissiveFactor": [' + fmt_f32(norm_ef.x) + ", " + fmt_f32(norm_ef.y) + ", " + fmt_f32(norm_ef.z) + "]"
            if mesh.emissive_strength > 1.0:
                extensions_used["KHR_materials_emissive_strength"] = True
                ext_parts.append('"KHR_materials_emissive_strength": {"emissiveStrength": ' + fmt_f32(mesh.emissive_strength) + "}")
        if mesh.clearcoat > 0.0001 or abs(mesh.clearcoat_roughness - Float32(0.08)) > 0.0001:
            extensions_used["KHR_materials_clearcoat"] = True
            ext_parts.append(
                '"KHR_materials_clearcoat": {"clearcoatFactor": ' + fmt_f32(mesh.clearcoat)
                + ', "clearcoatRoughnessFactor": ' + fmt_f32(mesh.clearcoat_roughness) + "}"
            )
        if abs(mesh.specular_factor - Float32(1.0)) > 0.0001:
            extensions_used["KHR_materials_specular"] = True
            ext_parts.append('"KHR_materials_specular": {"specularFactor": ' + fmt_f32(mesh.specular_factor) + "}")
        if mesh.iridescence > 0.0001:
            extensions_used["KHR_materials_iridescence"] = True
            ext_parts.append(
                '"KHR_materials_iridescence": {"iridescenceFactor": ' + fmt_f32(mesh.iridescence)
                + ', "iridescenceIor": ' + fmt_f32(mesh.iridescence_ior)
                + ', "iridescenceThicknessMaximum": ' + fmt_f32(mesh.iridescence_thickness_nm) + "}"
            )
        if mesh.sheen_color.x > 0.0001 or mesh.sheen_color.y > 0.0001 or mesh.sheen_color.z > 0.0001:
            extensions_used["KHR_materials_sheen"] = True
            ext_parts.append(
                '"KHR_materials_sheen": {"sheenColorFactor": ['
                + fmt_f32(mesh.sheen_color.x) + ", " + fmt_f32(mesh.sheen_color.y) + ", " + fmt_f32(mesh.sheen_color.z)
                + '], "sheenRoughnessFactor": ' + fmt_f32(mesh.sheen_roughness) + "}"
            )
        var mext_idx = scene_extras.find_material_ext(len(materials_json))
        var eff_transmission = mesh.transmission_factor
        var eff_has_ior = abs(mesh.ior - Float32(1.5)) > Float32(0.0001)
        var eff_ior = mesh.ior
        var eff_has_volume = mesh.volume_thickness > Float32(0.0001)
        var eff_vol_thick = mesh.volume_thickness
        var eff_vol_dist = mesh.volume_attenuation_distance
        var eff_vol_col = mesh.volume_attenuation_color
        var eff_unlit = mesh.unlit
        if mext_idx >= 0:
            ref mext = scene_extras.materials[mext_idx]
            if mext.transmission_factor > Float32(0.0001):
                eff_transmission = mext.transmission_factor
            if mext.has_ior or abs(mext.ior - Float32(1.5)) > Float32(0.0001):
                eff_has_ior = True
                eff_ior = mext.ior
            if mext.has_volume or mext.volume_thickness > Float32(0.0001):
                eff_has_volume = True
                eff_vol_thick = mext.volume_thickness
                eff_vol_dist = mext.volume_attenuation_distance
                eff_vol_col = mext.volume_attenuation_color
            if mext.unlit:
                eff_unlit = True
        if eff_transmission > Float32(0.0001):
            extensions_used["KHR_materials_transmission"] = True
            ext_parts.append(
                '"KHR_materials_transmission": {"transmissionFactor": ' + fmt_f32(eff_transmission) + "}"
            )
        if eff_has_ior:
            extensions_used["KHR_materials_ior"] = True
            ext_parts.append('"KHR_materials_ior": {"ior": ' + fmt_f32(eff_ior) + "}")
        if eff_has_volume:
            extensions_used["KHR_materials_volume"] = True
            var vol_s = '"KHR_materials_volume": {"thicknessFactor": ' + fmt_f32(eff_vol_thick)
            if eff_vol_dist > Float32(0.0001):
                vol_s += ', "attenuationDistance": ' + fmt_f32(eff_vol_dist)
            vol_s += (
                ', "attenuationColor": ['
                + fmt_f32(eff_vol_col.x)
                + ", "
                + fmt_f32(eff_vol_col.y)
                + ", "
                + fmt_f32(eff_vol_col.z)
                + "]}"
            )
            ext_parts.append(vol_s)
        if eff_unlit:
            extensions_used["KHR_materials_unlit"] = True
            ext_parts.append('"KHR_materials_unlit": {}')
        if len(ext_parts) > 0:
            mat_str += ', "extensions": {'
            for e_i in range(len(ext_parts)):
                if e_i > 0:
                    mat_str += ", "
                mat_str += ext_parts[e_i]
            mat_str += "}"
        mat_str += "}"
        var mat_idx = len(materials_json)
        materials_json.append(mat_str)

        var attrs = '"POSITION":' + String(pos_acc)
        if norm_acc >= 0:
            attrs += ',"NORMAL":' + String(norm_acc)
        if uv_acc >= 0:
            attrs += ',"TEXCOORD_0":' + String(uv_acc)
        if tang_acc >= 0:
            attrs += ',"TANGENT":' + String(tang_acc)
        if uv1_acc >= 0:
            attrs += ',"TEXCOORD_1":' + String(uv1_acc)
        if col_acc >= 0:
            attrs += ',"COLOR_0":' + String(col_acc)
        if draco_encoded_skin and jnt0_acc >= 0 and wgt0_acc >= 0:
            attrs += ',"JOINTS_0":' + String(jnt0_acc)
            attrs += ',"WEIGHTS_0":' + String(wgt0_acc)
            if jnt1_acc >= 0 and wgt1_acc >= 0:
                attrs += ',"JOINTS_1":' + String(jnt1_acc)
                attrs += ',"WEIGHTS_1":' + String(wgt1_acc)
        elif mesh.joints or mesh.weights:
            if len(mesh.joints) != vcount * 4 or len(mesh.weights) != vcount * 4:
                print("[Flint GLB] Incomplete joint indices or weights on primitive", m_idx)
                return List[UInt8]()
            pad4(bin_data)
            var offset = len(bin_data)
            for joint in mesh.joints:
                bin_data.append(UInt8(joint & 255))
                bin_data.append(UInt8(joint >> 8))
            var view = len(buffer_views)
            buffer_views.append('{"buffer":0,"byteOffset":' + String(offset) + ',"byteLength":'
                                + String(len(bin_data) - offset) + ',"target":34962}')
            attrs += ',"JOINTS_0":' + String(len(accessors))
            accessors.append('{"bufferView":' + String(view) + ',"componentType":5123,"count":'
                             + String(vcount) + ',"type":"VEC4"}')
            attrs += ',"WEIGHTS_0":' + String(_append_accessor(
                bin_data, buffer_views, accessors, 0, 0, mesh.weights, vcount, "VEC4", target=34962))
            # 8-influence skinning export (JOINTS_1 / WEIGHTS_1)
            if len(mesh.joints_extra) == vcount * 4 and len(mesh.weights_extra) == vcount * 4:
                pad4(bin_data)
                var offset1 = len(bin_data)
                for joint in mesh.joints_extra:
                    bin_data.append(UInt8(joint & 255))
                    bin_data.append(UInt8(joint >> 8))
                var view1 = len(buffer_views)
                buffer_views.append('{"buffer":0,"byteOffset":' + String(offset1) + ',"byteLength":'
                                    + String(len(bin_data) - offset1) + ',"target":34962}')
                attrs += ',"JOINTS_1":' + String(len(accessors))
                accessors.append('{"bufferView":' + String(view1) + ',"componentType":5123,"count":'
                                 + String(vcount) + ',"type":"VEC4"}')
                attrs += ',"WEIGHTS_1":' + String(_append_accessor(
                    bin_data, buffer_views, accessors, 0, 0, mesh.weights_extra, vcount, "VEC4", target=34962))
        var prim = '{"attributes":{' + attrs + '},"indices":' + String(idx_acc) + ',"material":' + String(mat_idx)
        if draco_ext_json.byte_length() > 0:
            prim += draco_ext_json
        if mesh.morph_count:
            var stride = vcount * 3
            var size = stride * mesh.morph_count
            if ((not mesh.morph_positions and not mesh.morph_normals and not mesh.morph_tangents)
                    or (mesh.morph_positions and len(mesh.morph_positions) != size)
                    or (mesh.morph_normals and len(mesh.morph_normals) != size)
                    or (mesh.morph_tangents and len(mesh.morph_tangents) != size)):
                print("[Flint GLB] Incomplete morph deltas on primitive", m_idx)
                return List[UInt8]()
            var remap_morphs = use_draco and len(draco_remap) > 0
            var target_vcount = len(draco_remap) if remap_morphs else vcount
            var target_stride = target_vcount * 3
            var targets = List[String]()
            for j in range(mesh.morph_count):
                var start = j * stride
                var attributes = List[String]()
                if mesh.morph_positions:
                    var positions = List[Float32](capacity=target_stride)
                    if remap_morphs:
                        for dv in range(target_vcount):
                            var ov = draco_remap[dv]
                            positions.append(mesh.morph_positions[start + ov * 3])
                            positions.append(mesh.morph_positions[start + ov * 3 + 1])
                            positions.append(mesh.morph_positions[start + ov * 3 + 2])
                    else:
                        positions = List[Float32](mesh.morph_positions[start:start + stride])
                    var low = List[String]()
                    var high = List[String]()
                    for axis in range(3):
                        var lo = positions[axis]
                        var hi = lo
                        for k in range(axis, target_stride, 3):
                            lo = min(lo, positions[k])
                            hi = max(hi, positions[k])
                        low.append(fmt_f32(lo))
                        high.append(fmt_f32(hi))
                    var bounds = ',"min":[' + ",".join(low) + '],"max":[' + ",".join(high) + "]"
                    var index = _append_accessor(
                        bin_data, buffer_views, accessors, 0, 0, positions, target_vcount, "VEC3", bounds, 34962
                    )
                    attributes.append('"POSITION":' + String(index))
                if mesh.morph_normals:
                    var normals = List[Float32](capacity=target_stride)
                    if remap_morphs:
                        for dv in range(target_vcount):
                            var ov = draco_remap[dv]
                            normals.append(mesh.morph_normals[start + ov * 3])
                            normals.append(mesh.morph_normals[start + ov * 3 + 1])
                            normals.append(mesh.morph_normals[start + ov * 3 + 2])
                    else:
                        normals = List[Float32](mesh.morph_normals[start:start + stride])
                    var normal_index = _append_accessor(
                        bin_data, buffer_views, accessors, 0, 0, normals, target_vcount, "VEC3", target=34962
                    )
                    attributes.append('"NORMAL":' + String(normal_index))
                if mesh.morph_tangents:
                    var tangents = List[Float32](capacity=target_stride)
                    if remap_morphs:
                        for dv in range(target_vcount):
                            var ov = draco_remap[dv]
                            tangents.append(mesh.morph_tangents[start + ov * 3])
                            tangents.append(mesh.morph_tangents[start + ov * 3 + 1])
                            tangents.append(mesh.morph_tangents[start + ov * 3 + 2])
                    else:
                        tangents = List[Float32](mesh.morph_tangents[start:start + stride])
                    var tangent_index = _append_accessor(
                        bin_data, buffer_views, accessors, 0, 0, tangents, target_vcount, "VEC3", target=34962
                    )
                    attributes.append('"TANGENT":' + String(tangent_index))
                targets.append("{" + ",".join(attributes) + "}")
            prim += ',"targets":[' + ",".join(targets) + "]"
        prim_exports.append(prim + "}")

    # Merge first-class `NativeModel.{cameras,lights,material_variants}` with `scene_extras` (#064)
    var eff_cameras = scene_extras.cameras.copy()
    for mci in range(len(model.cameras)):
        ref mc = model.cameras[mci]
        var dup = False
        for eci in range(len(eff_cameras)):
            if (
                eff_cameras[eci].name == mc.name
                and eff_cameras[eci].node_index == mc.node_index
            ):
                dup = True
                break
        if not dup:
            eff_cameras.append(
                GltfCamera(
                    name=mc.name,
                    node_index=mc.node_index,
                    is_perspective=mc.is_perspective,
                    yfov=mc.yfov,
                    aspect_ratio=mc.aspect_ratio,
                    znear=mc.znear,
                    zfar=mc.zfar,
                    xmag=mc.xmag,
                    ymag=mc.ymag,
                )
            )
    var eff_lights = scene_extras.lights.copy()
    for mli in range(len(model.lights)):
        ref ml = model.lights[mli]
        var dup = False
        for eli in range(len(eff_lights)):
            if (
                eff_lights[eli].name == ml.name
                and eff_lights[eli].node_index == ml.node_index
            ):
                dup = True
                break
        if not dup:
            eff_lights.append(
                GltfPunctualLight(
                    name=ml.name,
                    node_index=ml.node_index,
                    kind=ml.kind,
                    color=ml.color,
                    intensity=ml.intensity,
                    range=ml.range,
                    inner_cone_angle=ml.inner_cone_angle,
                    outer_cone_angle=ml.outer_cone_angle,
                )
            )
    var eff_variants = scene_extras.variants.copy()
    for mvi in range(len(model.material_variants)):
        var mv = model.material_variants[mvi]
        var dup = False
        for evi in range(len(eff_variants)):
            if eff_variants[evi] == mv:
                dup = True
                break
        if not dup:
            eff_variants.append(mv)

    var gltf_meshes_json = List[String]()
    var nodes_json = List[String]()
    var roots_json = List[Int]()
    var mesh_groups = Dict[String, Int]()

    if len(model.nodes) == 0:
        # Separate synthetic mesh nodes when procedural primitives have different morph sets.
        var groups = List[List[String]]()
        var group_index = Dict[String, Int]()
        var group_names = List[String]()
        for i in range(len(prim_exports)):
            if not prim_exports[i]:
                continue
            ref source = model.meshes[i]
            var names = _morph_mesh_properties(source, model)
            var key = String(source.morph_count) + names
            var index = group_index.get(key, -1)
            if index < 0:
                index = len(groups)
                group_index[key] = index
                groups.append(List[String]())
                group_names.append(names)
            groups[index].append(prim_exports[i])
        for i in range(len(groups)):
            gltf_meshes_json.append('{"primitives":[' + ",".join(groups[i]) + "]" + group_names[i] + "}")
            if can_quantize_pos:
                nodes_json.append(
                    '{"name":"root","translation":[' + fmt_f32(q_center.x) + "," + fmt_f32(q_center.y) + "," + fmt_f32(q_center.z)
                    + '],"scale":[' + fmt_f32(q_scale) + "," + fmt_f32(q_scale) + "," + fmt_f32(q_scale)
                    + '],"mesh":' + String(len(nodes_json)) + "}"
                )
            else:
                nodes_json.append('{"name":"root","mesh":' + String(len(nodes_json)) + "}")
            roots_json.append(len(nodes_json) - 1)
    else:
        var dequant_child_nodes = List[String]()
        var base_node_count = len(model.nodes)
        for n_idx in range(len(model.nodes)):
            ref node = model.nodes[n_idx]
            var gltf_mesh_id = -1
            var indices = node.mesh_indices.copy()
            if not indices and node.mesh >= 0:
                indices.append(node.mesh)
            var ids = List[String]()
            var primitives = List[String]()
            var first_primitive = -1
            for mi in indices:
                if mi >= 0 and mi < len(prim_exports) and prim_exports[mi]:
                    if first_primitive < 0:
                        first_primitive = mi
                    if model.meshes[mi].morph_count != model.meshes[first_primitive].morph_count:
                        print("[Flint GLB] Morph count differs between primitives of node", n_idx)
                        return List[UInt8]()
                    ids.append(String(mi))
                    primitives.append(prim_exports[mi])
            if primitives:
                var key = ",".join(ids)
                if key not in mesh_groups:
                    ref source = model.meshes[first_primitive]
                    var names = _morph_mesh_properties(source, model)
                    mesh_groups[key] = len(gltf_meshes_json)
                    var mesh_name = source.name if source.name else node.name
                    gltf_meshes_json.append('{"name":' + json_quote(mesh_name) + ',"primitives":['
                                            + ",".join(primitives) + "]" + names + "}")
                gltf_mesh_id = mesh_groups.get(key, -1)

            var n_str = '{"name": ' + json_quote(node.name)
            if node.display_name:
                n_str = ('{"name": ' + json_quote(node.display_name)
                         + ',"extras":{"flintPlacementId":' + json_quote(node.name) + '}')
            if node.has_matrix:
                n_str += ', "matrix": ['
                for m_i in range(16):
                    if m_i > 0:
                        n_str += ", "
                    n_str += fmt_f32(node.matrix.values[m_i])
                n_str += "]"
            else:
                # A preview may have posed the rig. Keep its authored rest TRS so
                # switching to a clip that omits a track restores that property.
                var posed = model.active_animation >= 0
                var translation = node.base_translation if posed else node.translation
                var rotation = node.base_rotation if posed else node.rotation
                var scale = node.base_scale if posed else node.scale
                n_str += ', "translation": [' + fmt_f32(translation.x) + ", " + fmt_f32(translation.y) + ", " + fmt_f32(translation.z) + "]"
                n_str += ', "rotation": [' + fmt_f32(rotation.x) + ", " + fmt_f32(rotation.y) + ", " + fmt_f32(rotation.z) + ", " + fmt_f32(rotation.w) + "]"
                n_str += ', "scale": [' + fmt_f32(scale.x) + ", " + fmt_f32(scale.y) + ", " + fmt_f32(scale.z) + "]"
            var child_list = node.children.copy()
            if gltf_mesh_id >= 0:
                if can_quantize_pos:
                    var dq_idx = base_node_count + len(dequant_child_nodes)
                    dequant_child_nodes.append(
                        '{"name":' + json_quote(node.name + "_dequant")
                        + ',"translation":[' + fmt_f32(q_center.x) + "," + fmt_f32(q_center.y) + "," + fmt_f32(q_center.z)
                        + '],"scale":[' + fmt_f32(q_scale) + "," + fmt_f32(q_scale) + "," + fmt_f32(q_scale)
                        + '],"mesh":' + String(gltf_mesh_id) + "}"
                    )
                    child_list.append(dq_idx)
                else:
                    n_str += ', "mesh": ' + String(gltf_mesh_id)
                    var node_skin = node.skin if node.skin >= 0 else model.meshes[first_primitive].skin
                    if node_skin >= 0:
                        if node_skin >= len(model.skins):
                            print("[Flint GLB] Missing skin on node", n_idx)
                            return List[UInt8]()
                        n_str += ',"skin":' + String(node_skin)
                    var weights = node.base_morph_weights.copy()
                    if node.morph_weights and (model.active_animation < 0 or not weights):
                        weights = node.morph_weights.copy()
                    if weights:
                        if len(weights) != model.meshes[first_primitive].morph_count:
                            print("[Flint GLB] Morph weight count differs from targets on node", n_idx)
                            return List[UInt8]()
                        var values = List[String]()
                        for value in weights:
                            values.append(fmt_f32(value))
                        n_str += ',"weights":[' + ",".join(values) + "]"
            if len(child_list) > 0:
                n_str += ', "children": ['
                for c_i in range(len(child_list)):
                    if c_i > 0:
                        n_str += ", "
                    n_str += String(child_list[c_i])
                n_str += "]"
            for ci in range(len(eff_cameras)):
                if eff_cameras[ci].node_index == n_idx:
                    n_str += ', "camera": ' + String(ci)
                    break
            for li in range(len(eff_lights)):
                if eff_lights[li].node_index == n_idx:
                    n_str += ', "extensions": {"KHR_lights_punctual": {"light": ' + String(li) + "}}"
                    break
            n_str += "}"
            nodes_json.append(n_str)
        for dq_n in dequant_child_nodes:
            nodes_json.append(dq_n)

        if len(model.roots) > 0:
            for r in model.roots:
                roots_json.append(r)
        else:
            roots_json.append(0)

    # Emit standalone nodes for cameras/lights not bound to an existing model node
    var cameras_json = List[String]()
    for ci in range(len(eff_cameras)):
        ref cam = eff_cameras[ci]
        if cam.is_perspective:
            var ps = (
                '"yfov": ' + fmt_f32(cam.yfov)
                + ', "znear": ' + fmt_f32(cam.znear)
            )
            if cam.aspect_ratio > 0.0:
                ps += ', "aspectRatio": ' + fmt_f32(cam.aspect_ratio)
            if cam.zfar > 0.0:
                ps += ', "zfar": ' + fmt_f32(cam.zfar)
            cameras_json.append(
                '{"name": ' + json_quote(cam.name) + ', "type": "perspective", "perspective": {' + ps + "}}"
            )
        else:
            cameras_json.append(
                '{"name": ' + json_quote(cam.name)
                + ', "type": "orthographic", "orthographic": {"xmag": ' + fmt_f32(cam.xmag)
                + ', "ymag": ' + fmt_f32(cam.ymag)
                + ', "znear": ' + fmt_f32(cam.znear)
                + ', "zfar": ' + fmt_f32(cam.zfar) + "}}"
            )
        if cam.node_index < 0 or cam.node_index >= len(model.nodes):
            var nidx = len(nodes_json)
            nodes_json.append('{"name": ' + json_quote(cam.name) + ', "camera": ' + String(ci) + "}")
            roots_json.append(nidx)

    var lights_json = List[String]()
    if len(eff_lights) > 0:
        extensions_used["KHR_lights_punctual"] = True
        for li in range(len(eff_lights)):
            ref lt = eff_lights[li]
            var lstr = (
                '{"name": ' + json_quote(lt.name)
                + ', "type": ' + json_quote(lt.kind)
                + ', "color": [' + fmt_f32(lt.color.x) + ", " + fmt_f32(lt.color.y) + ", " + fmt_f32(lt.color.z) + "]"
                + ', "intensity": ' + fmt_f32(lt.intensity)
            )
            if lt.range > 0.0 and lt.kind != "directional":
                lstr += ', "range": ' + fmt_f32(lt.range)
            if lt.kind == "spot":
                lstr += (
                    ', "spot": {"innerConeAngle": ' + fmt_f32(lt.inner_cone_angle)
                    + ', "outerConeAngle": ' + fmt_f32(lt.outer_cone_angle) + "}"
                )
            lstr += "}"
            lights_json.append(lstr)
            if lt.node_index < 0 or lt.node_index >= len(model.nodes):
                var nidx = len(nodes_json)
                nodes_json.append(
                    '{"name": ' + json_quote(lt.name)
                    + ', "extensions": {"KHR_lights_punctual": {"light": ' + String(li) + "}}}"
                )
                roots_json.append(nidx)

    var variants_json = List[String]()
    if len(eff_variants) > 0:
        extensions_used["KHR_materials_variants"] = True
        for vi in range(len(eff_variants)):
            variants_json.append('{"name":' + json_quote(eff_variants[vi]) + "}")

    var skins = List[String]()
    for skin in model.skins:
        if not skin.joints or (skin.inverse_bind and len(skin.inverse_bind) != len(skin.joints) * 16):
            print("[Flint GLB] A skin needs joints and one inverse bind matrix per joint when provided")
            return List[UInt8]()
        var joints = List[String]()
        for joint in skin.joints:
            if joint < 0 or joint >= len(model.nodes):
                print("[Flint GLB] Skin refers to missing joint node", joint)
                return List[UInt8]()
            joints.append(String(joint))
        var details = '{"joints":[' + ",".join(joints) + "]"
        if skin.name.byte_length() > 0:
            details += ',"name":' + json_quote(skin.name)
        if skin.inverse_bind:
            details += ',"inverseBindMatrices":' + String(_append_accessor(
                bin_data, buffer_views, accessors, 0, 0, skin.inverse_bind, len(skin.joints), "MAT4"))
        skins.append(details + "}")
    var animations = List[String]()
    for animation in model.animations:
        try:
            animations.append(animation_json(bin_data, buffer_views, accessors, 0, 0, animation,
                                              len(model.nodes), animation.name))
        except err:
            print("[Flint GLB] Cannot encode animation", animation.name, err)
            return List[UInt8]()
    pad4(bin_data, 0)

    var json = String('{"asset": {"version": "2.0", "generator": "Flint Pure-Mojo GLB Writer"}, "scene": 0, "scenes": [{"nodes": [')
    for i in range(len(roots_json)):
        if i > 0:
            json += ", "
        json += String(roots_json[i])
    json += ']}], "buffers": [{"byteLength": ' + String(len(bin_data)) + '}], "bufferViews": ['
    for i in range(len(buffer_views)):
        if i > 0:
            json += ", "
        json += buffer_views[i]
    json += '], "accessors": ['
    for i in range(len(accessors)):
        if i > 0:
            json += ", "
        json += accessors[i]
    json += "]"
    if len(images_json) > 0:
        json += ', "images": ['
        for i in range(len(images_json)):
            if i > 0:
                json += ", "
            json += images_json[i]
        json += '], "textures": ['
        for i in range(len(textures_json)):
            if i > 0:
                json += ", "
            json += textures_json[i]
        json += "]"
    if len(samplers_json) > 0:
        json += ', "samplers": [' + ", ".join(samplers_json) + "]"
    if materials_json:
        json += ', "materials": [' + ",".join(materials_json) + "]"
    if gltf_meshes_json:
        json += ', "meshes": [' + ",".join(gltf_meshes_json) + "]"
    if nodes_json:
        json += ', "nodes": [' + ",".join(nodes_json) + "]"
    if extensions_used:
        var keys = List[String]()
        for key in extensions_used:
            keys.append(json_quote(key))
        json += ',"extensionsUsed":[' + ",".join(keys) + "]"
    if extensions_required:
        var req_keys = List[String]()
        for key in extensions_required:
            req_keys.append(json_quote(key))
        json += ',"extensionsRequired":[' + ",".join(req_keys) + "]"
    if skins:
        json += ',"skins":[' + ",".join(skins) + "]"
    if animations:
        json += ',"animations":[' + ",".join(animations) + "]"
    if cameras_json:
        json += ',"cameras":[' + ",".join(cameras_json) + "]"
    var root_exts_json = List[String]()
    if lights_json:
        root_exts_json.append('"KHR_lights_punctual":{"lights":[' + ",".join(lights_json) + "]}")
    if variants_json:
        root_exts_json.append('"KHR_materials_variants":{"variants":[' + ",".join(variants_json) + "]}")
    if root_exts_json:
        json += ',"extensions":{' + ",".join(root_exts_json) + "}"
    json += "}"

    var json_bytes = List[UInt8]()
    for b in json.as_bytes():
        json_bytes.append(b)
    pad4(json_bytes, 0x20)

    var total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
    var glb = List[UInt8](capacity=total_len)
    append_u32_le(glb, 0x46546C67)  # "glTF"
    append_u32_le(glb, 2)           # version 2
    append_u32_le(glb, total_len)

    append_u32_le(glb, len(json_bytes))
    append_u32_le(glb, 0x4E4F534A)  # "JSON"
    for b in json_bytes:
        glb.append(b)

    append_u32_le(glb, len(bin_data))
    append_u32_le(glb, 0x004E4942)  # "BIN\0"
    for b in bin_data:
        glb.append(b)

    return glb^


def encode_native_glb_quantized(mut model: NativeModel, jpeg_texture_mask: UInt64 = 0) -> List[UInt8]:
    """Serialize a NativeModel using `KHR_mesh_quantization` (~2x smaller geometry payload)."""
    return encode_native_glb(model, jpeg_texture_mask, True)


def encode_native_glb_meshopt(
    mut model: NativeModel,
    jpeg_texture_mask: UInt64 = 0,
    quantize: Bool = False,
) -> List[UInt8]:
    """Serialize a NativeModel using `EXT_meshopt_compression` (`ATTRIBUTES` v1 + `TRIANGLES`)."""
    return encode_native_glb(model, jpeg_texture_mask, quantize, True)


def encode_native_glb_draco(
    mut model: NativeModel,
    jpeg_texture_mask: UInt64 = 0,
    pos_bits: Int = 14,
    norm_bits: Int = 10,
    uv_bits: Int = 12,
    edgebreaker: Bool = True,
) -> List[UInt8]:
    """Serialize a NativeModel using Pure-Mojo `KHR_draco_mesh_compression` with Edgebreaker default (#065)."""
    return encode_native_glb(
        model,
        jpeg_texture_mask=jpeg_texture_mask,
        compress_draco=True,
        draco_pos_bits=pos_bits,
        draco_norm_bits=norm_bits,
        draco_uv_bits=uv_bits,
        draco_edgebreaker=edgebreaker,
    )


def write_native_glb(path: String, mut model: NativeModel, quantize: Bool = False) -> Bool:
    var bytes = encode_native_glb(model, 0, quantize)
    return Bool(len(bytes)) and write_bytes(path, bytes)


def write_native_glb_quantized(path: String, mut model: NativeModel) -> Bool:
    var bytes = encode_native_glb(model, 0, True)
    return Bool(len(bytes)) and write_bytes(path, bytes)


def _node_local_mat4(model: NativeModel, node_idx: Int) -> Mat4:
    ref nd = model.nodes[node_idx]
    if nd.has_matrix:
        return nd.matrix.copy()
    var rot = nd.rotation.to_mat4()
    var out = Mat4()
    for r in range(3):
        out.set(r, 0, rot.at(r, 0) * nd.scale.x)
        out.set(r, 1, rot.at(r, 1) * nd.scale.y)
        out.set(r, 2, rot.at(r, 2) * nd.scale.z)
    out.set(0, 3, nd.translation.x)
    out.set(1, 3, nd.translation.y)
    out.set(2, 3, nd.translation.z)
    return out^


def _collect_node_mesh_instances(
    model: NativeModel,
    node_idx: Int,
    parent_mat: Mat4,
    mut visited: List[Bool],
    mut inst_meshes: List[Int],
    mut inst_mats: List[Mat4],
):
    if node_idx < 0 or node_idx >= len(model.nodes) or visited[node_idx]:
        return
    visited[node_idx] = True
    var world = parent_mat.multiply(_node_local_mat4(model, node_idx))
    ref nd = model.nodes[node_idx]
    if len(nd.mesh_indices) > 0:
        for k in range(len(nd.mesh_indices)):
            var mi = nd.mesh_indices[k]
            if mi >= 0 and mi < len(model.meshes):
                inst_meshes.append(mi)
                inst_mats.append(world.copy())
    elif nd.mesh >= 0 and nd.mesh < len(model.meshes):
        inst_meshes.append(nd.mesh)
        inst_mats.append(world.copy())
    for c in range(len(nd.children)):
        _collect_node_mesh_instances(model, nd.children[c], world, visited, inst_meshes, inst_mats)


def merge_native_model_meshes(model: NativeModel) -> NativeMesh:
    """Merge all `NativeMesh` primitives of a `NativeModel` into a single world-space `NativeMesh`.

    Respects `model.nodes` TRS/matrix hierarchy when present (falling back to identity transforms
    for unreferenced meshes), preserves vertex attributes (`normals`, `texcoords`, `texcoords1`,
    `tangents`, `colors`, `ao`), and properly offsets triangle indices.
    """
    var n_meshes = len(model.meshes)
    if n_meshes == 0:
        return NativeMesh()
    if n_meshes == 1 and len(model.nodes) == 0:
        return model.meshes[0].copy()

    var inst_meshes = List[Int]()
    var inst_mats = List[Mat4]()
    if len(model.nodes) > 0:
        var visited = List[Bool](length=len(model.nodes), fill=False)
        var ident = Mat4()
        if len(model.roots) > 0:
            for r in range(len(model.roots)):
                _collect_node_mesh_instances(model, model.roots[r], ident, visited, inst_meshes, inst_mats)
        else:
            var is_child = List[Bool](length=len(model.nodes), fill=False)
            for ni in range(len(model.nodes)):
                for ci in range(len(model.nodes[ni].children)):
                    var ch = model.nodes[ni].children[ci]
                    if ch >= 0 and ch < len(is_child):
                        is_child[ch] = True
            for ni in range(len(model.nodes)):
                if not is_child[ni]:
                    _collect_node_mesh_instances(model, ni, ident, visited, inst_meshes, inst_mats)
        for ni in range(len(model.nodes)):
            if not visited[ni]:
                _collect_node_mesh_instances(model, ni, ident, visited, inst_meshes, inst_mats)

    if len(inst_meshes) == 0:
        for mi in range(n_meshes):
            inst_meshes.append(mi)
            inst_mats.append(Mat4())

    var out = NativeMesh()
    out.name = model.meshes[inst_meshes[0]].name
    out.material_name = model.meshes[inst_meshes[0]].material_name
    out.base_color = model.meshes[inst_meshes[0]].base_color
    out.roughness = model.meshes[inst_meshes[0]].roughness
    out.metallic = model.meshes[inst_meshes[0]].metallic
    out.double_sided = model.meshes[inst_meshes[0]].double_sided

    var any_normals = False
    var any_uv0 = False
    var any_uv1 = False
    var any_tangents = False
    var any_colors = False
    var any_ao = False
    for ii in range(len(inst_meshes)):
        ref m = model.meshes[inst_meshes[ii]]
        var vc = m.vertex_count()
        if vc <= 0:
            continue
        if len(m.normals) >= vc * 3:
            any_normals = True
        if len(m.texcoords) >= vc * 2:
            any_uv0 = True
        if len(m.texcoords1) >= vc * 2:
            any_uv1 = True
        if len(m.tangents) >= vc * 4:
            any_tangents = True
        if len(m.colors) >= vc * 4:
            any_colors = True
        if len(m.ao) >= vc:
            any_ao = True

    for ii in range(len(inst_meshes)):
        ref m = model.meshes[inst_meshes[ii]]
        ref xf = inst_mats[ii]
        var vc = m.vertex_count()
        if vc <= 0:
            continue
        var base_v = out.vertex_count()
        var has_n = len(m.normals) >= vc * 3
        var has_uv = len(m.texcoords) >= vc * 2
        var has_uv1 = len(m.texcoords1) >= vc * 2
        var has_t = len(m.tangents) >= vc * 4
        var has_c = len(m.colors) >= vc * 4
        var has_a = len(m.ao) >= vc

        # Detect negative determinant (mirrored scale) so triangle winding stays outward
        var c0 = Vec3(xf.at(0, 0), xf.at(1, 0), xf.at(2, 0))
        var c1 = Vec3(xf.at(0, 1), xf.at(1, 1), xf.at(2, 1))
        var c2 = Vec3(xf.at(0, 2), xf.at(1, 2), xf.at(2, 2))
        var flip_winding = c0.cross(c1).dot(c2) < Float32(0.0)

        for v in range(vc):
            var p = xf.transform_point(Vec3(m.positions[v * 3], m.positions[v * 3 + 1], m.positions[v * 3 + 2]))
            out.positions.append(p.x); out.positions.append(p.y); out.positions.append(p.z)
            if any_normals:
                var n_loc = Vec3(m.normals[v * 3], m.normals[v * 3 + 1], m.normals[v * 3 + 2]) if has_n else Vec3(0.0, 1.0, 0.0)
                var n_w = xf.transform_vector(n_loc).normalized()
                if n_w.length_squared() < Float32(1.0e-6):
                    n_w = Vec3(0.0, 1.0, 0.0)
                out.normals.append(n_w.x); out.normals.append(n_w.y); out.normals.append(n_w.z)
            if any_uv0:
                if has_uv:
                    out.texcoords.append(m.texcoords[v * 2]); out.texcoords.append(m.texcoords[v * 2 + 1])
                else:
                    out.texcoords.append(Float32(0.0)); out.texcoords.append(Float32(0.0))
            if any_uv1:
                if has_uv1:
                    out.texcoords1.append(m.texcoords1[v * 2]); out.texcoords1.append(m.texcoords1[v * 2 + 1])
                else:
                    out.texcoords1.append(Float32(0.0)); out.texcoords1.append(Float32(0.0))
            if any_tangents:
                if has_t:
                    var tw = xf.transform_vector(Vec3(m.tangents[v * 4], m.tangents[v * 4 + 1], m.tangents[v * 4 + 2])).normalized()
                    if tw.length_squared() < Float32(1.0e-6):
                        tw = Vec3(1.0, 0.0, 0.0)
                    out.tangents.append(tw.x); out.tangents.append(tw.y); out.tangents.append(tw.z)
                    out.tangents.append(-m.tangents[v * 4 + 3] if flip_winding else m.tangents[v * 4 + 3])
                else:
                    out.tangents.append(Float32(1.0)); out.tangents.append(Float32(0.0))
                    out.tangents.append(Float32(0.0)); out.tangents.append(Float32(1.0))
            if any_colors:
                if has_c:
                    out.colors.append(m.colors[v * 4]); out.colors.append(m.colors[v * 4 + 1])
                    out.colors.append(m.colors[v * 4 + 2]); out.colors.append(m.colors[v * 4 + 3])
                else:
                    out.colors.append(UInt8(255)); out.colors.append(UInt8(255))
                    out.colors.append(UInt8(255)); out.colors.append(UInt8(255))
            if any_ao:
                out.ao.append(m.ao[v] if has_a else UInt8(255))

        if len(m.indices) >= 3:
            var nt = len(m.indices) // 3
            for t in range(nt):
                var i0 = base_v + m.indices[t * 3]
                var i1 = base_v + m.indices[t * 3 + 1]
                var i2 = base_v + m.indices[t * 3 + 2]
                if flip_winding:
                    out.indices.append(i0); out.indices.append(i2); out.indices.append(i1)
                else:
                    out.indices.append(i0); out.indices.append(i1); out.indices.append(i2)
        else:
            var nt = vc // 3
            for t in range(nt):
                var i0 = base_v + t * 3
                var i1 = base_v + t * 3 + 1
                var i2 = base_v + t * 3 + 2
                if flip_winding:
                    out.indices.append(i0); out.indices.append(i2); out.indices.append(i1)
                else:
                    out.indices.append(i0); out.indices.append(i1); out.indices.append(i2)
    return out^


def encode_binary_stl(mesh: NativeMesh, header_text: String = "Flint Pure-Mojo Binary STL") -> List[UInt8]:
    """Serialize a `NativeMesh` into standard 80B-header + 50B/triangle IEEE-754 Binary STL."""
    var vc = mesh.vertex_count()
    var has_idx = len(mesh.indices) >= 3
    var nt = (len(mesh.indices) // 3) if has_idx else (vc // 3)
    var out = List[UInt8](capacity=84 + nt * 50)
    var hb = header_text.as_bytes()
    for i in range(80):
        out.append(hb[i] if i < len(hb) else UInt8(0))
    append_u32_le(out, nt)
    for t in range(nt):
        var i0 = mesh.indices[t * 3] if has_idx else (t * 3)
        var i1 = mesh.indices[t * 3 + 1] if has_idx else (t * 3 + 1)
        var i2 = mesh.indices[t * 3 + 2] if has_idx else (t * 3 + 2)
        var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2]) if (i0 >= 0 and i0 < vc) else Vec3()
        var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2]) if (i1 >= 0 and i1 < vc) else Vec3()
        var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2]) if (i2 >= 0 and i2 < vc) else Vec3()
        var nrm = (p1 - p0).cross(p2 - p0).normalized()
        append_f32_le(out, nrm.x); append_f32_le(out, nrm.y); append_f32_le(out, nrm.z)
        append_f32_le(out, p0.x); append_f32_le(out, p0.y); append_f32_le(out, p0.z)
        append_f32_le(out, p1.x); append_f32_le(out, p1.y); append_f32_le(out, p1.z)
        append_f32_le(out, p2.x); append_f32_le(out, p2.y); append_f32_le(out, p2.z)
        append_u16_le(out, 0)
    return out^


def write_binary_stl(path: String, mesh: NativeMesh, header_text: String = "Flint Pure-Mojo Binary STL") -> Bool:
    """Write a `NativeMesh` as an IEEE-754 Binary `.stl` file."""
    var bytes = encode_binary_stl(mesh, header_text)
    return len(bytes) >= 84 and write_bytes(path, bytes)


def write_binary_stl(path: String, model: NativeModel, header_text: String = "Flint Pure-Mojo Binary STL") -> Bool:
    """Merge all meshes of a `NativeModel` and write as an IEEE-754 Binary `.stl` file."""
    var merged = merge_native_model_meshes(model)
    return write_binary_stl(path, merged, header_text)
