"""Scene inspection, native Flint model conversion, OBJ and editable binary glTF."""
from std.math import min, max
from flint.core.math import Vec3
from flint.core.json import JsonDocument, parse_json
from flint.core.json_write import json_quote, json_text
from flint.assets.image import linear_to_srgb_u8
from flint.assets.model import NativeModel, NativeMesh, NativeNode, NativeAnimation, NativeChannel
from flint.assets.glb_writer import encode_native_glb
from flint.assets.glb_native import little_u32, GltfSceneExtras, GltfMaterialExtension
from flint.devtools.agent_batch import sha256_bytes
from flint.prisma.scene import Scene, document, num, fields
from flint.prisma.geometry import require


def xyz(v: Vec3, sep: String = ",") -> String:
    return String(v.x) + sep + String(v.y) + sep + String(v.z)


def lower(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z))


def upper(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z))


def inspect_scene(s: Scene) -> String:
    var lo = Vec3(1e20, 1e20, 1e20)
    var hi = -lo
    var names = String()
    var bounds = String()
    var lows = List[Vec3]()
    var highs = List[Vec3]()
    var labels = List[String]()
    for part in s.parts:
        if part.mesh < 0:
            continue
        var a = Vec3(1e20, 1e20, 1e20)
        var b = -a
        for v in s.meshes[part.mesh].points:
            var p = part.world.p + part.world.q.rotate(v)
            a = lower(a, p)
            b = upper(b, p)
        lows.append(a)
        highs.append(b)
        labels.append(part.name)
        lo = lower(lo, a)
        hi = upper(hi, b)
        var k = ("" if names == "" else ",") + json_quote(part.name) + ":"
        names += k + json_quote(s.names[part.material])
        bounds += k + "[" + xyz(a) + "," + xyz(b) + "]"
    var isolated = List[String]()
    if len(labels) > 1:
        for i in range(len(labels)):
            var alone = True
            for j in range(len(labels)):
                if i == j:
                    continue
                var gap = upper(lows[i] - highs[j], lows[j] - highs[i])
                if max(gap.x, max(gap.y, gap.z)) <= 0.05:
                    alone = False
                    break
            if alone:
                isolated.append(json_quote(labels[i]))
    return (
        '{"ok":true,"parts":'
        + String(s.solids)
        + ',"materials":'
        + String(len(s.materials))
        + ',"plate_bores":'
        + String(s.holes)
        + ',"triangles":'
        + String(s.triangles)
        + ',"shapes":'
        + String(len(s.meshes))
        + ',"bounds_mm":['
        + xyz(lo)
        + ","
        + xyz(hi)
        + '],"time":'
        + String(s.time)
        + ',"parts_by_name":{'
        + names
        + '},"part_bounds_mm":{'
        + bounds
        + '},"isolated_aabbs":['
        + ",".join(isolated)
        + '],"gap_tolerance_mm":0.05}'
    )


def export_obj(s: Scene) -> List[UInt8]:
    var text = String("# Flint Prisma | metres, Y up\n")
    var base = 1
    for part in s.parts:
        if part.mesh < 0:
            continue
        text += "o " + part.name + "\n"
        ref mesh = s.meshes[part.mesh]
        for p in mesh.points:
            text += "v " + xyz((part.world.p + part.world.q.rotate(p)) * 0.001, " ") + "\n"
        for n in mesh.normals:
            text += "vn " + xyz(part.world.q.rotate(n), " ") + "\n"
        for j in range(0, len(mesh.indices), 3):
            text += "f"
            for k in range(3):
                var idx = String(base + mesh.indices[j + k])
                text += " " + idx + "//" + idx
            text += "\n"
        base += len(mesh.points)
    return List[UInt8](text.as_bytes())


def append3(mut values: List[Float32], p: Vec3):
    values.append(p.x)
    values.append(p.y)
    values.append(p.z)


def native_model(s: Scene, mut extras: GltfSceneExtras) raises -> NativeModel:
    var model = NativeModel()
    var meshes = Dict[Int, Int]()
    var anim = NativeAnimation()
    anim.name = "Motion"
    anim.loop = False
    for i in range(len(s.parts)):
        ref part = s.parts[i]
        var node = NativeNode()
        node.name = part.name
        node.translation = part.local.p * 0.001
        node.rotation = part.local.q
        node.base_translation = node.translation
        node.base_rotation = node.rotation
        if part.mesh >= 0:
            var key = part.mesh * 256 + part.material
            if key not in meshes:
                ref m = s.meshes[part.mesh]
                var ink = s.materials[part.material]
                var mesh = NativeMesh()
                mesh.name = part.name
                mesh.material_name = s.names[part.material]
                mesh.metallic = ink.metal
                mesh.roughness = ink.rough
                var c = ink.color
                mesh.base_color = UInt32(
                    0xFF000000
                    | (linear_to_srgb_u8(c.x) << 16)
                    | (linear_to_srgb_u8(c.y) << 8)
                    | linear_to_srgb_u8(c.z)
                )
                for p in m.points:
                    append3(mesh.positions, p * 0.001)
                for n in m.normals:
                    append3(mesh.normals, n)
                mesh.indices = m.indices.copy()
                if ink.ior > 1:
                    extras.materials.append(GltfMaterialExtension(len(model.meshes), 1, ink.ior, True))
                meshes[key] = len(model.meshes)
                model.meshes.append(mesh^)
            node.mesh = meshes[key]
            node.mesh_indices.append(node.mesh)
        if part.track:
            for path in range(2):
                var channel = NativeChannel()
                channel.node = i
                channel.path = path
                for k in part.track:
                    channel.times.append(k.time)
                    anim.duration = max(anim.duration, k.time)
                    if path == 0:
                        append3(channel.values, k.p * 0.001)
                    else:
                        append3(channel.values, Vec3(k.q.x, k.q.y, k.q.z))
                        channel.values.append(k.q.w)
                anim.channels.append(channel^)
        model.nodes.append(node^)
    for i in range(len(s.parts)):
        var parent = s.parts[i].parent
        if parent == "":
            model.roots.append(i)
        else:
            model.nodes[s.lookup[parent]].children.append(i)
    if anim.channels:
        model.animations.append(anim^)
    return model^


def compact(d: JsonDocument, i: Int, skip: Int = -1) -> String:
    ref n = d.nodes[i]
    if n.kind < 4:
        return json_text(d, i)
    var obj = n.kind == 5
    var text = String("{" if obj else "[")
    var first = True
    for j in range(len(n.children)):
        if i == skip and n.keys[j] == "checksum":
            continue
        if not first:
            text += ","
        first = False
        if obj:
            text += json_quote(n.keys[j]) + ":"
        text += compact(d, n.children[j], skip)
    return text + ("}" if obj else "]")


def digest(header: String, data: List[UInt8], start: Int) -> String:
    var bytes = List[UInt8](capacity=header.byte_length() + len(data) - start)
    for b in header.as_bytes():
        bytes.append(b)
    for i in range(start, len(data)):
        bytes.append(data[i])
    var hash = sha256_bytes(bytes)
    var digits = "0123456789abcdef".as_bytes()
    var out = List[UInt8]()
    for x in hash:
        out.append(digits[Int(x) >> 4])
        out.append(digits[Int(x) & 15])
    return String(unsafe_from_utf8=out)


def glb_json(data: List[UInt8]) raises -> JsonDocument:
    require(len(data) > 28 and len(data) <= 96 * 1048576, "Invalid GLB size")
    var n = little_u32(data, 12)
    require(
        little_u32(data, 0) == 0x46546C67
        and little_u32(data, 4) == 2
        and little_u32(data, 8) == len(data)
        and little_u32(data, 16) == 0x4E4F534A,
        "Invalid GLB header",
    )
    require(n > 0 and n <= 8 * 1048576 and n % 4 == 0 and n + 28 < len(data), "Invalid GLB JSON size")
    require(
        little_u32(data, n + 20) == len(data) - n - 28 and little_u32(data, n + 24) == 0x004E4942,
        "Invalid binary chunk",
    )
    var bytes = List[UInt8](capacity=n)
    for i in range(n):
        bytes.append(data[20 + i])
    var d = parse_json(bytes)
    require(d.valid and d.nodes[d.root].kind == 5, "Invalid GLB JSON")
    return d^


def recover(data: List[UInt8]) raises -> JsonDocument:
    var d = glb_json(data)
    var info = d.object_get(d.object_get(d.root, "extras"), "prismaStudio")
    fields(d, info, "source pose checksum")
    _ = num(d, d.object_get(info, "pose"), 0, 3600)
    var source = d.object_get(info, "source")
    require(
        source >= 0
        and d.text(d.object_get(info, "checksum"))
        == digest(compact(d, d.root, info), data, 28 + little_u32(data, 12)),
        "Edited or corrupt GLB",
    )
    return document(List[UInt8](compact(d, source).as_bytes()))


def word(mut out: List[UInt8], n: Int):
    for j in range(4):
        out.append(UInt8((n >> (8 * j)) & 255))


def share_slots(mut header: JsonDocument, s: Scene) raises:
    # Flint indexes materials per mesh. Restore Prisma's named palette and
    # share the same glTF accessors when only a mesh's finish is different.
    var meshes = header.object_get(header.root, "meshes")
    var palette = header.object_get(header.root, "materials")
    var indices = Dict[Int, Int]()
    var shapes = Dict[Int, Int]()
    var used = List[Int]()
    for i in range(header.array_size(meshes)):
        var mesh = header.at(meshes, i)
        var name = header.text(header.object_get(mesh, "name"))
        require(name in s.lookup, "Unrecognized GLB part")
        ref part = s.parts[s.lookup[name]]
        var primitive = header.at(header.object_get(mesh, "primitives"), 0)
        var slot = part.material
        var mat = header.object_get(primitive, "material")
        if slot not in indices:
            var m = header.at(palette, header.integer(mat))
            var base = header.object_get(header.object_get(m, "pbrMetallicRoughness"), "baseColorFactor")
            var c = s.materials[slot].color
            for j in range(3):
                var channel = header.at(base, j)
                var x = c.x if j == 0 else c.y if j == 1 else c.z
                header.nodes[channel].text = String(x)
            indices[slot] = len(used)
            used.append(m)
        header.nodes[mat].text = String(indices[slot])
        if part.mesh in shapes:
            for key in ["indices", "attributes"]:
                var src = header.object_get(shapes[part.mesh], key)
                var dest = header.object_get(primitive, key)
                header.nodes[dest] = header.nodes[src].copy()
        else:
            shapes[part.mesh] = primitive
    header.nodes[palette].children = used^


def export_glb(s: Scene, doc: JsonDocument) raises -> List[UInt8]:
    var extras = GltfSceneExtras()
    var model = native_model(s, extras)
    var raw = encode_native_glb(model, scene_extras=extras)
    var header = glb_json(raw)
    share_slots(header, s)
    var json = compact(header, header.root)
    var n = little_u32(raw, 12)
    var pose = String(s.time)
    if Float32(Int(s.time)) == s.time:
        pose = String(Int(s.time))
    var prefix = (
        String(json[byte = 0 : json.byte_length() - 1])
        + ',"extras":{"prismaStudio":{"source":'
        + compact(doc, doc.root)
        + ',"pose":'
        + pose
    )
    var total = digest(prefix + "}}}", raw, 28 + n)
    var h = prefix + ',"checksum":"' + total + '"}}}'
    while h.byte_length() % 4 != 0:
        h += " "
    require(
        h.byte_length() <= 8 * 1048576 and len(raw) - n + h.byte_length() <= 96 * 1048576, "GLB size limit"
    )
    var out = List[UInt8](capacity=len(raw) - n + h.byte_length())
    word(out, 0x46546C67)
    word(out, 2)
    word(out, len(raw) - n + h.byte_length())
    word(out, h.byte_length())
    word(out, 0x4E4F534A)
    for b in h.as_bytes():
        out.append(b)
    for i in range(n + 20, len(raw)):
        out.append(raw[i])
    return out^
