"""Resolve a local glTF 2 JSON asset into a self-contained GLB for the existing loader and cooker."""
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import JSON_OBJECT, json_quote, json_text
from flint.assets.webp import is_webp_magic
from flint.core.safe_fs import ConfinedPath, SAFE_FS_OK, read_confined_regular, resolve_confined_path
from flint.platform.os import parent_directory


def _append_u32_le(mut out: List[UInt8], val: Int):
    out.append(UInt8(val & 0xFF))
    out.append(UInt8((val >> 8) & 0xFF))
    out.append(UInt8((val >> 16) & 0xFF))
    out.append(UInt8((val >> 24) & 0xFF))


def _pad4(mut out: List[UInt8], fill: UInt8 = 0):
    while (len(out) & 3) != 0:
        out.append(fill)


def _digit(c: UInt8) -> Int:
    if c >= 48 and c <= 57:
        return Int(c) - 48
    if c >= 65 and c <= 70:
        return Int(c) - 55
    if c >= 97 and c <= 102:
        return Int(c) - 87
    return -1


def decode_gltf_data_uri(uri: String) raises -> List[UInt8]:
    """Decodes a `data:...;base64,...` glTF resource URI."""
    var start = uri.find(",").or_else(-1)
    if start < 0 or not String(uri[byte=0:start]).endswith(";base64"):
        raise Error("Expected a base64 glTF data URI")
    var data = uri.as_bytes()
    var out = List[UInt8](capacity=((len(data) - start) * 3) // 4 + 4)
    var accum = UInt32(0)
    var bits = 0
    var padding = 0
    for i in range(start + 1, len(data)):
        var c = Int(data[i])
        if c == 61:
            padding += 1
            continue
        var n = -1
        if c >= 65 and c <= 90:
            n = c - 65
        elif c >= 97 and c <= 122:
            n = c - 71
        elif c >= 48 and c <= 57:
            n = c + 4
        elif c == 43 or c == 47:
            n = 62 if c == 43 else 63
        if n < 0 or padding:
            raise Error("Invalid base64 glTF resource")
        accum = (accum << 6) | UInt32(n)
        bits += 6
        if bits >= 8:
            bits -= 8
            out.append(UInt8((accum >> UInt32(bits)) & 255))
    if bits == 6 or (accum & ((UInt32(1) << UInt32(bits)) - 1)) != 0 or padding != bits // 2:
        raise Error("Truncated base64 glTF resource")
    return out^


def _gltf_remove_dot_segments(uri: String) raises -> String:
    """Reduce literal URI dot segments without ever stepping above the model directory."""
    if uri.find("..").or_else(-1) < 0:
        return uri
    var parts = List[String]()
    var raw = uri.as_bytes()
    var start = 0
    for i in range(len(raw) + 1):
        if i < len(raw) and raw[i] != 47:
            if raw[i] < 32 or raw[i] == 92 or raw[i] == 127:
                raise Error("Invalid byte in glTF URI")
            continue
        var part = String(uri[byte=start:i])
        start = i + 1
        if part == "..":
            if len(parts) == 0:
                raise Error("glTF resource outside the model directory")
            _ = parts.pop()
        elif part and part != ".":
            parts.append(part^)
    var result = String()
    for part in parts:
        if result:
            result += "/"
        result += part
    return result^


def resolve_gltf_relative_confined(uri: String, base: String) raises -> ConfinedPath:
    """Validates and confines a model-relative glTF resource URI beneath `base` without reading it."""
    if not uri or uri.startswith("/") or uri.find(":").or_else(-1) >= 0 or uri.find("?").or_else(-1) >= 0 or uri.find("#").or_else(-1) >= 0:
        raise Error("Expected a model-relative glTF resource URI: " + uri)
    # Normalize before decoding. Encoded parent segments still face the
    # strict filesystem checks, as do absolute paths and symlinks.
    var normalized = _gltf_remove_dot_segments(uri)
    var s = normalized.as_bytes()
    var path = List[UInt8](capacity=len(s))
    var i = 0
    while i < len(s):
        if s[i] == 37:
            if i + 2 >= len(s) or _digit(s[i + 1]) < 0 or _digit(s[i + 2]) < 0:
                raise Error("Invalid percent escape in glTF URI: " + uri)
            path.append(UInt8(_digit(s[i + 1]) * 16 + _digit(s[i + 2])))
            i += 3
        else:
            path.append(s[i])
            i += 1
    var relative = String(from_utf8=path)
    if relative.startswith("/"):
        raise Error("Expected a relative glTF resource: " + uri)
    return resolve_confined_path(base, relative, allow_hidden=True)


def read_gltf_resource(uri: String, base: String, mut files: List[String]) raises -> List[UInt8]:
    """Resolves and reads a glTF external relative file or base64 data URI."""
    if uri.startswith("data:"):
        return decode_gltf_data_uri(uri)
    var confined = resolve_gltf_relative_confined(uri, base)
    files.append(confined.abs())
    var loaded = read_confined_regular(confined, 0x7FFFFFFF)
    if loaded[0] != SAFE_FS_OK or len(loaded[1]) == 0:
        raise Error("Missing or unreadable glTF resource: " + uri)
    var result = List[UInt8]()
    swap(result, loaded[1])
    return result^


def _resource(uri: String, base: String, mut files: List[String]) raises -> List[UInt8]:
    return read_gltf_resource(uri, base, files)


def _other_fields(doc: JsonDocument, node: Int, skip1: String, skip2: String, skip3: String = "") -> String:
    var rest = String()
    for i in range(len(doc.nodes[node].keys)):
        ref k = doc.nodes[node].keys[i]
        if k != skip1 and k != skip2 and k != skip3:
            rest += ", " + json_quote(k) + ": " + json_text(doc, doc.nodes[node].children[i])
    return rest^


def _rebase_buffer_view_extensions(
    doc: JsonDocument,
    view_node: Int,
    offsets: List[Int],
    lengths: List[Int],
) raises -> String:
    """Rebases `EXT_meshopt_compression` / `KHR_meshopt_compression` `buffer` -> 0 and
    `byteOffset` -> `offsets[src_buf] + src_off` when `embed_gltf` merges multi-buffer `.gltf` files."""
    var exts = doc.object_get(view_node, "extensions")
    if exts < 0 or doc.nodes[exts].kind != JSON_OBJECT:
        return String()
    var has_meshopt = (
        doc.object_get(exts, "EXT_meshopt_compression") >= 0
        or doc.object_get(exts, "KHR_meshopt_compression") >= 0
    )
    if not has_meshopt:
        return ', "extensions": ' + json_text(doc, exts)
    var inner = String()
    for i in range(len(doc.nodes[exts].keys)):
        ref k = doc.nodes[exts].keys[i]
        var child = doc.nodes[exts].children[i]
        if i > 0:
            inner += ", "
        if (k == "EXT_meshopt_compression" or k == "KHR_meshopt_compression") and doc.nodes[child].kind == JSON_OBJECT:
            var mbuf = doc.integer(doc.object_get(child, "buffer"), -1)
            var moff = doc.integer(doc.object_get(child, "byteOffset"), 0)
            var mlen = doc.integer(doc.object_get(child, "byteLength"), -1)
            if (
                mbuf < 0
                or mbuf >= len(offsets)
                or offsets[mbuf] < 0
                or moff < 0
                or mlen <= 0
                or mlen > lengths[mbuf]
                or moff > lengths[mbuf] - mlen
            ):
                raise Error("Invalid EXT_meshopt_compression buffer span in glTF bufferView")
            inner += (
                json_quote(k)
                + ': {"buffer": 0, "byteOffset": '
                + String(offsets[mbuf] + moff)
                + _other_fields(doc, child, "buffer", "byteOffset")
                + "}"
            )
        else:
            inner += json_quote(k) + ": " + json_text(doc, child)
    return ', "extensions": {' + inner + "}"


def unsupported_required_extension(doc: JsonDocument) -> String:
    var required = doc.object_get(doc.root, "extensionsRequired")
    if required >= 0 and doc.nodes[required].kind != 4:
        return String("(invalid extensionsRequired)")
    for i in range(doc.array_size(required)):
        var name = doc.text(doc.at(required, i))
        if not (
            name == "KHR_materials_clearcoat"
            or name == "KHR_materials_specular"
            or name == "KHR_materials_sheen"
            or name == "KHR_materials_iridescence"
            or name == "KHR_materials_emissive_strength"
            or name == "KHR_materials_transmission"
            or name == "KHR_materials_ior"
            or name == "KHR_materials_volume"
            or name == "KHR_materials_unlit"
            or name == "KHR_lights_punctual"
            or name == "KHR_mesh_quantization"
            or name == "KHR_texture_basisu"
            or name == "KHR_texture_transform"
            or name == "KHR_draco_mesh_compression"
            or name == "EXT_meshopt_compression"
            or name == "KHR_meshopt_compression"
            or name == "EXT_texture_webp"
            or name == "CESIUM_RTC"
        ):
            return name if name else String("(invalid extension name)")
    return String()


def embed_gltf(source: List[UInt8], path: String, mut files: List[String]) raises -> List[UInt8]:
    """Merge buffer views without decoding mesh attributes, keeping skins, clips and extensions intact."""
    var doc = parse_json(source)
    if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != JSON_OBJECT:
        raise Error("Malformed glTF JSON: " + path)
    var asset = doc.object_get(doc.root, "asset")
    if doc.text(doc.object_get(asset, "version")) != "2.0":
        raise Error("Expected glTF asset version 2.0: " + path)
    var unsupported = unsupported_required_extension(doc)
    if unsupported:
        raise Error("Unsupported required glTF extension: " + unsupported)
    var base = parent_directory(path)
    var binary = List[UInt8]()
    var offsets = List[Int]()
    var lengths = List[Int]()
    var buffers = doc.object_get(doc.root, "buffers")
    for i in range(doc.array_size(buffers)):
        var node = doc.at(buffers, i)
        var n = doc.integer(doc.object_get(node, "byteLength"), -1)
        var uri = doc.text(doc.object_get(node, "uri"))
        if uri.byte_length() == 0:
            # EXT_meshopt_compression / KHR_meshopt_compression allows URI-less fallback buffers.
            var bext = doc.object_get(node, "extensions")
            var mext = doc.object_get(bext, "EXT_meshopt_compression") if bext >= 0 else -1
            if mext < 0 and bext >= 0:
                mext = doc.object_get(bext, "KHR_meshopt_compression")
            if mext >= 0 and doc.boolean(doc.object_get(mext, "fallback"), False):
                offsets.append(-1)
                lengths.append(max(0, n))
                continue
        var bytes = _resource(uri, base, files)
        if n <= 0 or len(bytes) != n:
            raise Error("glTF buffer byteLength mismatch at index " + String(i))
        _pad4(binary)
        offsets.append(len(binary))
        lengths.append(n)
        binary.extend(bytes^)
    var views = String()
    var buffer_views = doc.object_get(doc.root, "bufferViews")
    var count = doc.array_size(buffer_views)
    for i in range(count):
        var node = doc.at(buffer_views, i)
        var index = doc.integer(doc.object_get(node, "buffer"), -1)
        var off = doc.integer(doc.object_get(node, "byteOffset"), 0)
        var n = doc.integer(doc.object_get(node, "byteLength"), -1)
        var is_fallback_buf = index >= 0 and index < len(offsets) and offsets[index] < 0
        if not is_fallback_buf:
            if (
                index < 0
                or index >= len(offsets)
                or off < 0
                or n <= 0
                or n > lengths[index]
                or off > lengths[index] - n
            ):
                raise Error("Invalid glTF buffer view at index " + String(i))
        if i:
            views += ","
        var resolved_off = 0 if is_fallback_buf else (offsets[index] + off)
        var rebased_exts = _rebase_buffer_view_extensions(doc, node, offsets, lengths)
        views += (
            '{"buffer":0,"byteOffset":'
            + String(resolved_off)
            + _other_fields(doc, node, "buffer", "byteOffset", "extensions")
            + rebased_exts
            + "}"
        )
    var images_text = String()
    var images = doc.object_get(doc.root, "images")
    for i in range(doc.array_size(images)):
        var node = doc.at(images, i)
        if i:
            images_text += ","
        if doc.object_get(node, "uri") < 0:
            images_text += json_text(doc, node)
            continue
        var uri = doc.text(doc.object_get(node, "uri"))
        var bytes = _resource(uri, base, files)
        var mime = doc.text(doc.object_get(node, "mimeType"))
        if not mime:
            if len(bytes) >= 8 and bytes[0] == 137 and bytes[1] == 80:
                mime = "image/png"
            elif len(bytes) >= 3 and bytes[0] == 255 and bytes[1] == 216:
                mime = "image/jpeg"
            elif len(bytes) >= 12 and bytes[0] == 171 and bytes[1] == 75:
                mime = "image/ktx2"
            elif is_webp_magic(bytes):
                mime = "image/webp"
            else:
                raise Error("Unrecognized image format in glTF image " + String(i))
        _pad4(binary)
        if count:
            views += ","
        views += (
            '{"buffer":0,"byteOffset":' + String(len(binary)) + ',"byteLength":' + String(len(bytes)) + "}"
        )
        images_text += (
            '{"bufferView":'
            + String(count)
            + ',"mimeType":'
            + json_quote(mime)
            + _other_fields(doc, node, "uri", "mimeType", "bufferView")
            + "}"
        )
        count += 1
        binary.extend(bytes^)
    var json = '{"buffers":[{"byteLength":' + String(len(binary)) + '}],"bufferViews":[' + views + "]"
    if images >= 0:
        json += ',"images":[' + images_text + "]"
    json += _other_fields(doc, doc.root, "buffers", "bufferViews", "images") + "}"
    var text = List[UInt8]()
    for c in json.as_bytes():
        text.append(c)
    _pad4(text, 32)
    _pad4(binary)
    var out = List[UInt8](capacity=28 + len(text) + len(binary))
    _append_u32_le(out, 0x46546C67)
    _append_u32_le(out, 2)
    _append_u32_le(out, 28 + len(text) + len(binary))
    _append_u32_le(out, len(text))
    _append_u32_le(out, 0x4E4F534A)
    out.extend(text^)
    _append_u32_le(out, len(binary))
    _append_u32_le(out, 0x004E4942)
    out.extend(binary^)
    return out^
