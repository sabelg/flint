"""Complete native GLB 2.0 runtime for Flint Engine (`flint.*`)."""
from std.ffi import external_call
from std.math import isfinite, isnan, sqrt
from std.memory import bitcast
from flint.platform.os import read_bytes
from flint.core.math import Vec3
from flint.core.transform import Quat, Mat4
from flint.assets.json import JsonDocument, parse_json
from flint.assets.jpeg import decode_image_auto
from flint.assets.image import linear_to_srgb_u8
from flint.assets.manifest import ClipEvent
from flint.anim.skinning import compute_cor
from flint.assets.gltf_uv import bake_texture_transforms
from flint.assets.gltf_resources import embed_gltf, unsupported_required_extension
from flint.assets.model import NativeModel, NativeNode, NativeMesh, NativeTexture, NativeSkin, NativeAnimation, NativeChannel


def little_u32(data: List[UInt8], offset: Int) -> Int:
    if offset < 0 or offset + 4 > len(data):
        return -1
    return Int(data[offset]) | (Int(data[offset + 1]) << 8) | (Int(data[offset + 2]) << 16) | (Int(data[offset + 3]) << 24)


@always_inline
def _float_to_u8(v: Float64) -> UInt8:
    if isnan(v) or v <= 0.0:
        return UInt8(0)
    if v >= 1.0:
        return UInt8(255)
    return UInt8(max(0, min(255, Int(v * 255.0))))


@always_inline
def _sanitize_emissive_comp(v: Float64) -> Float32:
    if isnan(v) or v <= 0.0:
        return Float32(0.0)
    if not isfinite(v) or v > 1.0e6:
        return Float32(1.0e6)
    return Float32(v)


@always_inline
def _clamp_f32_range(v: Float64, lo: Float32, hi: Float32, fallback: Float32) -> Float32:
    if isnan(v):
        return fallback
    if not isfinite(v):
        return hi if v > 0.0 else lo
    return max(lo, min(hi, Float32(v)))


struct NativeAccessor(Copyable, Movable):
    var valid: Bool
    var offset: Int
    var stride: Int
    var count: Int
    var component_type: Int
    var components: Int
    var normalized: Bool

    def __init__(out self):
        self.valid = False
        self.offset = 0
        self.stride = 0
        self.count = 0
        self.component_type = 0
        self.components = 0
        self.normalized = False

    def component_size(self) -> Int:
        if self.component_type == 5120 or self.component_type == 5121:
            return 1
        if self.component_type == 5122 or self.component_type == 5123:
            return 2
        return 4

    def unsigned_value(self, binary: List[UInt8], element: Int, component: Int = 0) -> Int:
        if not self.valid or element < 0 or element >= self.count or component < 0 or component >= self.components:
            return 0
        var csz = self.component_size()
        var offset = self.offset + element * self.stride + component * csz
        if offset < 0 or csz > len(binary) or offset > len(binary) - csz:
            return 0
        if self.component_type == 5121:
            return Int(binary[offset])
        if self.component_type == 5123:
            return Int(binary[offset]) | (Int(binary[offset + 1]) << 8)
        if self.component_type == 5125:
            return little_u32(binary, offset)
        return 0

    def float_value(self, binary: List[UInt8], element: Int, component: Int = 0) -> Float32:
        if not self.valid or element < 0 or element >= self.count or component < 0 or component >= self.components:
            return 0
        var csz = self.component_size()
        var offset = self.offset + element * self.stride + component * csz
        if offset < 0 or csz > len(binary) or offset > len(binary) - csz:
            return 0
        if self.component_type == 5126:
            var u = little_u32(binary, offset)
            var v = bitcast[DType.float32](UInt32(u))
            return v if isfinite(v) else Float32(0.0)
        if self.component_type == 5121:
            var value = Float32(binary[offset])
            return value / 255.0 if self.normalized else value
        if self.component_type == 5123:
            var value = Float32(Int(binary[offset]) | (Int(binary[offset + 1]) << 8))
            return value / 65535.0 if self.normalized else value
        if self.component_type == 5120:
            var value = Float32(bitcast[DType.int8](binary[offset]))
            return max(Float32(-1), value / 127.0) if self.normalized else value
        if self.component_type == 5122:
            var raw_u16 = UInt16(binary[offset]) | (UInt16(binary[offset + 1]) << 8)
            var value = Float32(bitcast[DType.int16](raw_u16))
            return max(Float32(-1), value / 32767.0) if self.normalized else value
        return 0


def component_count(kind: String) -> Int:
    if kind == "SCALAR":
        return 1
    if kind == "VEC2":
        return 2
    if kind == "VEC3":
        return 3
    if kind == "VEC4":
        return 4
    if kind == "MAT2":
        return 4
    if kind == "MAT3":
        return 9
    if kind == "MAT4":
        return 16
    return 0


def load_accessor(document: JsonDocument, index: Int, binary_size: Int) -> NativeAccessor:
    """Read an accessor. It is valid only if all its elements lie inside its buffer view."""
    var accessor = NativeAccessor()
    var accessors = document.object_get(document.root, "accessors")
    var views = document.object_get(document.root, "bufferViews")
    var node = document.at(accessors, index)
    if node < 0:
        return accessor^
    accessor.count = document.integer(document.object_get(node, "count"), 0)
    accessor.component_type = document.integer(document.object_get(node, "componentType"), 0)
    if (
        accessor.component_type != 5120
        and accessor.component_type != 5121
        and accessor.component_type != 5122
        and accessor.component_type != 5123
        and accessor.component_type != 5125
        and accessor.component_type != 5126
    ):
        return accessor^
    accessor.components = component_count(document.text(document.object_get(node, "type")))
    accessor.normalized = document.boolean(document.object_get(node, "normalized"), False)
    var view_index = document.integer(document.object_get(node, "bufferView"), -1)
    var view = document.at(views, view_index)
    if view < 0 or accessor.count <= 0 or accessor.components <= 0 or accessor.count > binary_size:
        return accessor^
    var view_offset = document.integer(document.object_get(view, "byteOffset"), 0)
    var view_length = document.integer(document.object_get(view, "byteLength"), 0)
    if view_offset < 0 or view_length < 0 or view_offset > binary_size or view_length > binary_size - view_offset:
        return accessor^
    var local_offset = document.integer(document.object_get(node, "byteOffset"), 0)
    if local_offset < 0 or local_offset > view_length:
        return accessor^
    var element = accessor.components * accessor.component_size()
    accessor.stride = document.integer(document.object_get(view, "byteStride"), element)
    if element <= 0 or accessor.stride < element or accessor.stride > binary_size:
        return accessor^
    var avail = view_length - local_offset
    if element > avail:
        return accessor^
    if accessor.count > 1 and (accessor.count - 1) > (avail - element) // accessor.stride:
        return accessor^
    accessor.offset = view_offset + local_offset
    accessor.valid = True
    return accessor^


def _read_skin_attributes(document: JsonDocument, attributes: Int, vertices: Int,
                          binary: List[UInt8], mut mesh: NativeMesh, mut max_influences: Int) -> Bool:
    # glTF numbers joint/weight sets consecutively from zero. Count both kinds so
    # a missing partner or skipped set cannot silently discard part of the rig.
    var field_count = 0
    for key in document.nodes[attributes].keys:
        if key.startswith("JOINTS_") or key.startswith("WEIGHTS_"):
            field_count += 1
    if field_count == 0:
        return True
    if field_count % 2:
        return False
    var joint_sets = List[NativeAccessor]()
    var weight_sets = List[NativeAccessor]()
    for i in range(field_count // 2):
        var suffix = String(i)
        var joints = load_accessor(document, document.integer(document.object_get(attributes, "JOINTS_" + suffix)), len(binary))
        var weights = load_accessor(document, document.integer(document.object_get(attributes, "WEIGHTS_" + suffix)), len(binary))
        if not joints.valid or not weights.valid or joints.components != 4 or weights.components != 4:
            return False
        if joints.count != vertices or weights.count != vertices:
            return False
        joint_sets.append(joints^)
        weight_sets.append(weights^)

    mesh.weights.reserve(4 * vertices)
    mesh.joints.reserve(4 * vertices)
    for vertex in range(vertices):
        var offset = 4 * vertex
        var active = 0
        for lane in range(4):
            var w0 = weight_sets[0].float_value(binary, vertex, lane)
            if not isfinite(w0) or w0 < Float32(0.0):
                w0 = Float32(0.0)
            mesh.joints.append(UInt16(joint_sets[0].unsigned_value(binary, vertex, lane)))
            mesh.weights.append(w0)
            if w0 > Float32(0.0):
                active += 1
        if len(weight_sets) > 1:
            for i in range(1, len(weight_sets)):
                for lane in range(4):
                    var weight = weight_sets[i].float_value(binary, vertex, lane)
                    if not isfinite(weight) or weight <= Float32(0.0):
                        continue
                    active += 1
                    # Keep the top-4 largest influences (preferring empty 0-weight lanes first).
                    var min_lane = 0
                    var min_w = mesh.weights[offset]
                    for k in range(1, 4):
                        if mesh.weights[offset + k] < min_w:
                            min_w = mesh.weights[offset + k]
                            min_lane = k
                    if weight > min_w:
                        mesh.weights[offset + min_lane] = weight
                        mesh.joints[offset + min_lane] = UInt16(joint_sets[i].unsigned_value(binary, vertex, lane))
        var w_sum = (
            mesh.weights[offset]
            + mesh.weights[offset + 1]
            + mesh.weights[offset + 2]
            + mesh.weights[offset + 3]
        )
        if w_sum > Float32(1.0e-6) and (active > 4 or abs(w_sum - Float32(1.0)) > Float32(1.0e-5)):
            var inv_sum = Float32(1.0) / w_sum
            for lane in range(4):
                mesh.weights[offset + lane] *= inv_sum
        max_influences = max(max_influences, active)
    return True


@always_inline
def _sanitize_json_f32(v: Float64, fallback: Float32 = Float32(0.0)) -> Float32:
    if not isfinite(v):
        return fallback
    var f = Float32(v)
    if not isfinite(f):
        return fallback
    return f


def read_vec3(document: JsonDocument, node: Int, fallback: Vec3) -> Vec3:
    if document.array_size(node) != 3:
        return fallback
    var v0 = document.number(document.at(node, 0), Float64(fallback.x))
    var v1 = document.number(document.at(node, 1), Float64(fallback.y))
    var v2 = document.number(document.at(node, 2), Float64(fallback.z))
    if not isfinite(v0) or not isfinite(v1) or not isfinite(v2):
        return fallback
    var f0 = Float32(v0)
    var f1 = Float32(v1)
    var f2 = Float32(v2)
    if not isfinite(f0) or not isfinite(f1) or not isfinite(f2):
        return fallback
    return Vec3(f0, f1, f2)


def read_quat(document: JsonDocument, node: Int) -> Quat:
    if document.array_size(node) != 4:
        return Quat()
    var v0 = document.number(document.at(node, 0), 0.0)
    var v1 = document.number(document.at(node, 1), 0.0)
    var v2 = document.number(document.at(node, 2), 0.0)
    var v3 = document.number(document.at(node, 3), 1.0)
    if not isfinite(v0) or not isfinite(v1) or not isfinite(v2) or not isfinite(v3):
        return Quat()
    var f0 = Float32(v0)
    var f1 = Float32(v1)
    var f2 = Float32(v2)
    var f3 = Float32(v3)
    if not isfinite(f0) or not isfinite(f1) or not isfinite(f2) or not isfinite(f3):
        return Quat()
    var q = Quat(f0, f1, f2, f3)
    var len2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
    if not isfinite(len2) or len2 <= Float32(1.0e-12):
        return Quat()
    return q.normalized()


def _decompose_node_matrix(m: Mat4) -> Tuple[Vec3, Quat, Vec3]:
    """Decomposes a 4x4 column-major glTF node matrix into `(translation, rotation, scale)`."""
    var t = Vec3(m.at(0, 3), m.at(1, 3), m.at(2, 3))
    var c0 = Vec3(m.at(0, 0), m.at(1, 0), m.at(2, 0))
    var c1 = Vec3(m.at(0, 1), m.at(1, 1), m.at(2, 1))
    var c2 = Vec3(m.at(0, 2), m.at(1, 2), m.at(2, 2))
    var sx = c0.length()
    var sy = c1.length()
    var sz = c2.length()
    if sx < Float32(1.0e-6) or sy < Float32(1.0e-6) or sz < Float32(1.0e-6):
        return (t, Quat(), Vec3(sx, sy, sz))
    if c0.dot(c1.cross(c2)) < Float32(0.0):
        sx = -sx
    var r0 = c0 * (Float32(1.0) / sx)
    var r1 = c1 * (Float32(1.0) / sy)
    var r2 = c2 * (Float32(1.0) / sz)
    var trace = r0.x + r1.y + r2.z
    var q: Quat
    if trace > Float32(0.0):
        var s = sqrt(trace + Float32(1.0)) * Float32(2.0)
        q = Quat((r1.z - r2.y) / s, (r2.x - r0.z) / s, (r0.y - r1.x) / s, Float32(0.25) * s).normalized()
    elif r0.x > r1.y and r0.x > r2.z:
        var s = sqrt(max(Float32(1.0e-6), Float32(1.0) + r0.x - r1.y - r2.z)) * Float32(2.0)
        q = Quat(Float32(0.25) * s, (r0.y + r1.x) / s, (r2.x + r0.z) / s, (r1.z - r2.y) / s).normalized()
    elif r1.y > r2.z:
        var s = sqrt(max(Float32(1.0e-6), Float32(1.0) + r1.y - r0.x - r2.z)) * Float32(2.0)
        q = Quat((r0.y + r1.x) / s, Float32(0.25) * s, (r1.z + r2.y) / s, (r2.x - r0.z) / s).normalized()
    else:
        var s = sqrt(max(Float32(1.0e-6), Float32(1.0) + r2.z - r0.x - r1.y)) * Float32(2.0)
        q = Quat((r2.x + r0.z) / s, (r1.z + r2.y) / s, Float32(0.25) * s, (r0.y - r1.x) / s).normalized()
    var l2 = q.length_squared()
    if not isfinite(l2) or l2 < Float32(1.0e-12):
        q = Quat()
    return (t, q, Vec3(sx, sy, sz))


def _compute_flat_normals(mut mesh: NativeMesh):
    """Computes flat geometric triangle normals when a glTF primitive omits `NORMAL`."""
    var vc = len(mesh.positions) // 3
    mesh.normals = List[Float32](length=vc * 3, fill=Float32(0.0))
    var tri_count = len(mesh.indices) // 3
    for tri in range(tri_count):
        var base = tri * 3
        var i0 = mesh.indices[base]
        var i1 = mesh.indices[base + 1]
        var i2 = mesh.indices[base + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var face_n = (p1 - p0).cross(p2 - p0)
        mesh.normals[i0 * 3] += face_n.x
        mesh.normals[i0 * 3 + 1] += face_n.y
        mesh.normals[i0 * 3 + 2] += face_n.z
        mesh.normals[i1 * 3] += face_n.x
        mesh.normals[i1 * 3 + 1] += face_n.y
        mesh.normals[i1 * 3 + 2] += face_n.z
        mesh.normals[i2 * 3] += face_n.x
        mesh.normals[i2 * 3 + 1] += face_n.y
        mesh.normals[i2 * 3 + 2] += face_n.z
    for v in range(vc):
        var n = Vec3(mesh.normals[v * 3], mesh.normals[v * 3 + 1], mesh.normals[v * 3 + 2])
        var len_sq = n.length_squared()
        if len_sq > Float32(1.0e-20) and isfinite(len_sq):
            var inv_len = Float32(1.0) / sqrt(len_sq)
            n = n * inv_len
        else:
            n = Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
        mesh.normals[v * 3] = n.x
        mesh.normals[v * 3 + 1] = n.y
        mesh.normals[v * 3 + 2] = n.z


def load_native_glb(path: String, mut dependencies: List[String]) -> NativeModel:
    var source = read_bytes(path)
    if path.endswith(".gltf"):
        try:
            source = embed_gltf(source, path, dependencies)
        except err:
            print("[Flint glTF]", path, err)
            return NativeModel()
    return parse_native_glb(source, path)


def load_native_glb(path: String) -> NativeModel:
    var dependencies = List[String]()
    return load_native_glb(path, dependencies)


def _decode_glb_image_node(
    document: JsonDocument,
    images: Int,
    views: Int,
    binary: List[UInt8],
    img_idx: Int,
) -> NativeTexture:
    var texture = NativeTexture()
    if img_idx < 0:
        return texture^
    var image_node = document.at(images, img_idx)
    if image_node < 0:
        return texture^
    var view = document.at(views, document.integer(document.object_get(image_node, "bufferView"), -1))
    if view >= 0:
        var offset = document.integer(document.object_get(view, "byteOffset"), 0)
        var length = document.integer(document.object_get(view, "byteLength"), 0)
        if offset >= 0 and length > 0 and offset <= len(binary) and length <= len(binary) - offset:
            var bytes = List[UInt8](length=length, fill=0)
            _ = external_call["memcpy", Int](Int(bytes.unsafe_ptr()), Int(binary.unsafe_ptr()) + offset, length)
            var decoded = decode_image_auto(bytes, 4096)
            if decoded.valid:
                texture.width = decoded.width
                texture.height = decoded.height
                swap(texture.pixels, decoded.pixels)
    return texture^


def parse_native_glb(file: List[UInt8], source_path: String = "") -> NativeModel:
    var model = NativeModel()
    if len(file) < 20 or little_u32(file, 0) != 0x46546C67 or little_u32(file, 4) != 2 or little_u32(file, 8) != len(file):
        return model^
    var json_length = little_u32(file, 12)
    if json_length <= 0 or little_u32(file, 16) != 0x4E4F534A or json_length > len(file) - 20:
        return model^
    var json_bytes = List[UInt8](length=json_length, fill=0)
    _ = external_call["memcpy", Int](Int(json_bytes.unsafe_ptr()), Int(file.unsafe_ptr()) + 20, json_length)
    var document = parse_json(json_bytes)
    if not document.valid:
        return model^
    var unsupported = unsupported_required_extension(document)
    if unsupported:
        print("[Flint glTF]", source_path, "Unsupported required extension:", unsupported)
        return model^
    var transform_required = False
    var required = document.object_get(document.root, "extensionsRequired")
    for ext_index in range(document.array_size(required)):
        if document.text(document.at(required, ext_index)) == "KHR_texture_transform":
            transform_required = True
    var binary_header = 20 + json_length
    var binary = List[UInt8]()
    var views = document.object_get(document.root, "bufferViews")
    if binary_header < len(file):
        if binary_header > len(file) - 8:
            return model^
        var binary_length = little_u32(file, binary_header)
        if binary_length < 0 or little_u32(file, binary_header + 4) != 0x004E4942 or binary_length > len(file) - binary_header - 8:
            return model^
        if binary_length > 0:
            binary = List[UInt8](length=binary_length, fill=0)
            _ = external_call["memcpy", Int](Int(binary.unsafe_ptr()), Int(file.unsafe_ptr()) + binary_header + 8, binary_length)
    elif document.array_size(views) > 0:
        return model^

    var images = document.object_get(document.root, "images")
    var textures = document.object_get(document.root, "textures")
    for texture_index in range(document.array_size(textures)):
        var texture_node = document.at(textures, texture_index)
        var std_source = document.integer(document.object_get(texture_node, "source"), -1)
        var tex_ext = document.object_get(texture_node, "extensions")
        var basisu_source = -1
        if tex_ext != -1:
            var basisu_ext = document.object_get(tex_ext, "KHR_texture_basisu")
            if basisu_ext != -1:
                basisu_source = document.integer(document.object_get(basisu_ext, "source"), -1)
        var texture = NativeTexture()
        if basisu_source >= 0:
            texture = _decode_glb_image_node(document, images, views, binary, basisu_source)
        if texture.width <= 0 and std_source >= 0 and std_source != basisu_source:
            texture = _decode_glb_image_node(document, images, views, binary, std_source)
        if texture.width <= 0 and source_path.endswith(".gltf"):
            print("[Flint glTF]", source_path, "Could not decode image for texture", texture_index)
            return NativeModel()
        model.textures.append(texture^)

    var materials = document.object_get(document.root, "materials")
    var meshes = document.object_get(document.root, "meshes")
    var primitive_counts = List[Int]()
    for mesh_index in range(document.array_size(meshes)):
        var primitives = document.object_get(document.at(meshes, mesh_index), "primitives")
        var accepted_primitives = 0
        var target_names = document.object_get(document.object_get(document.at(meshes, mesh_index), "extras"), "targetNames")
        for index in range(document.array_size(target_names)):
            model.morph_names.append(document.text(document.at(target_names, index)))
        for primitive_index in range(document.array_size(primitives)):
            var primitive = document.at(primitives, primitive_index)
            if document.integer(document.object_get(primitive, "mode"), 4) != 4:
                continue
            var attributes = document.object_get(primitive, "attributes")
            var mesh = NativeMesh()
            mesh.name = document.text(document.object_get(document.at(meshes, mesh_index), "name"))
            for i in range(document.array_size(target_names)):
                mesh.morph_names.append(document.text(document.at(target_names, i)))
            var positions = load_accessor(document, document.integer(document.object_get(attributes, "POSITION"), -1), len(binary))
            if not positions.valid or positions.components != 3:
                return NativeModel()
            var normals = load_accessor(document, document.integer(document.object_get(attributes, "NORMAL"), -1), len(binary))
            var tangents = load_accessor(document, document.integer(document.object_get(attributes, "TANGENT"), -1), len(binary))
            var uv = load_accessor(document, document.integer(document.object_get(attributes, "TEXCOORD_0"), -1), len(binary))
            var uv1 = load_accessor(document, document.integer(document.object_get(attributes, "TEXCOORD_1"), -1), len(binary))
            var colors = load_accessor(document, document.integer(document.object_get(attributes, "COLOR_0"), -1), len(binary))
            if not _read_skin_attributes(document, attributes, positions.count, binary, mesh, model.max_influences):
                return NativeModel()
            var has_normals = normals.valid and normals.components == 3 and normals.count >= positions.count
            var has_tangents = tangents.valid and tangents.components == 4 and tangents.count >= positions.count
            var has_uv1 = uv1.valid and uv1.components >= 2 and uv1.count >= positions.count
            mesh.positions.reserve(positions.count * 3)
            if has_normals:
                mesh.normals.reserve(positions.count * 3)
            if has_tangents:
                mesh.tangents.reserve(positions.count * 4)
            mesh.texcoords.reserve(positions.count * 2)
            if has_uv1:
                mesh.texcoords1.reserve(positions.count * 2)
            mesh.colors.reserve(positions.count * 4)
            for vertex in range(positions.count):
                for axis in range(3):
                    mesh.positions.append(positions.float_value(binary, vertex, axis))
                    if has_normals:
                        mesh.normals.append(normals.float_value(binary, vertex, axis))
                if has_tangents:
                    var tx = tangents.float_value(binary, vertex, 0)
                    var ty = tangents.float_value(binary, vertex, 1)
                    var tz = tangents.float_value(binary, vertex, 2)
                    var tw_raw = tangents.float_value(binary, vertex, 3)
                    var t_vec = Vec3(tx, ty, tz)
                    if t_vec.length_squared() > Float32(1e-12):
                        t_vec = t_vec.normalized()
                    else:
                        t_vec = Vec3(1.0, 0.0, 0.0)
                    mesh.tangents.append(t_vec.x)
                    mesh.tangents.append(t_vec.y)
                    mesh.tangents.append(t_vec.z)
                    mesh.tangents.append(Float32(-1.0) if tw_raw < Float32(0.0) else Float32(1.0))
                mesh.texcoords.append(uv.float_value(binary, vertex, 0) if uv.valid else 0.0)
                mesh.texcoords.append(uv.float_value(binary, vertex, 1) if uv.valid else 0.0)
                if has_uv1:
                    mesh.texcoords1.append(uv1.float_value(binary, vertex, 0))
                    mesh.texcoords1.append(uv1.float_value(binary, vertex, 1))
                if colors.valid:
                    mesh.colors.append(_float_to_u8(Float64(colors.float_value(binary, vertex, 0))))
                    mesh.colors.append(_float_to_u8(Float64(colors.float_value(binary, vertex, 1))))
                    mesh.colors.append(_float_to_u8(Float64(colors.float_value(binary, vertex, 2))))
                    mesh.colors.append(_float_to_u8(Float64(colors.float_value(binary, vertex, 3))) if colors.components > 3 else 255)
                else:
                    mesh.colors.append(255)
                    mesh.colors.append(255)
                    mesh.colors.append(255)
                    mesh.colors.append(255)
            var targets = document.object_get(primitive, "targets")
            for target_index in range(document.array_size(targets)):
                var target = document.at(targets, target_index)
                var position_key = document.object_get(target, "POSITION")
                var normal_key = document.object_get(target, "NORMAL")
                var delta = load_accessor(document, document.integer(position_key, -1), len(binary))
                var normal = load_accessor(document, document.integer(normal_key, -1), len(binary))
                if not delta.valid and not normal.valid:
                    return NativeModel()
                if position_key >= 0 and (not delta.valid or delta.count != positions.count or delta.components != 3):
                    return NativeModel()
                if normal_key >= 0 and (not normal.valid or normal.count != positions.count or normal.components != 3):
                    return NativeModel()
                for index in range(positions.count * 3):
                    mesh.morph_positions.append(delta.float_value(binary, index // 3, index % 3) if delta.valid else 0)
                    mesh.morph_normals.append(normal.float_value(binary, index // 3, index % 3) if normal.valid else 0)
                mesh.morph_count += 1
            var indices_node = document.object_get(primitive, "indices")
            var indices = load_accessor(document, document.integer(indices_node, -1), len(binary))
            if indices.valid:
                if indices.component_type != 5121 and indices.component_type != 5123 and indices.component_type != 5125:
                    return NativeModel()
                mesh.indices.reserve(indices.count)
                for index in range(indices.count):
                    var vi = indices.unsigned_value(binary, index)
                    if vi < 0 or vi >= positions.count:
                        return NativeModel()
                    mesh.indices.append(vi)
            elif indices_node >= 0:
                return NativeModel()
            else:
                mesh.indices.reserve(positions.count)
                for index in range(positions.count):
                    mesh.indices.append(index)
            if not has_normals:
                _compute_flat_normals(mesh)
            var material = document.at(materials, document.integer(document.object_get(primitive, "material"), -1))
            # glTF's implicit material and omitted PBR factors are fully metallic and rough.
            mesh.roughness = 1
            mesh.metallic = 1
            if material >= 0:
                mesh.material_name = document.text(document.object_get(material, "name"))
                var pbr = document.object_get(material, "pbrMetallicRoughness")
                var factor = document.object_get(pbr, "baseColorFactor")
                if document.array_size(factor) == 4:
                    var red = linear_to_srgb_u8(_clamp_f32_range(document.number(document.at(factor, 0), 1), 0, 1, 0))
                    var green = linear_to_srgb_u8(_clamp_f32_range(document.number(document.at(factor, 1), 1), 0, 1, 0))
                    var blue = linear_to_srgb_u8(_clamp_f32_range(document.number(document.at(factor, 2), 1), 0, 1, 0))
                    var alpha = _float_to_u8(document.number(document.at(factor, 3), 1))
                    mesh.base_color = UInt32(alpha) << 24 | UInt32(red) << 16 | UInt32(green) << 8 | UInt32(blue)
                var base_texture = document.object_get(pbr, "baseColorTexture")
                mesh.texture = document.integer(document.object_get(base_texture, "index"), -1)
                mesh.base_texcoord = document.integer(document.object_get(base_texture, "texCoord"), 0)
                var mr_texture = document.object_get(pbr, "metallicRoughnessTexture")
                mesh.orm_texture = document.integer(document.object_get(mr_texture, "index"), -1)
                mesh.metal_rough_texcoord = document.integer(document.object_get(mr_texture, "texCoord"), 0)
                var norm_texture = document.object_get(material, "normalTexture")
                mesh.normal_orm_texture = document.integer(document.object_get(norm_texture, "index"), -1)
                mesh.normal_texcoord = document.integer(document.object_get(norm_texture, "texCoord"), 0)
                var occ_texture = document.object_get(material, "occlusionTexture")
                if occ_texture != -1:
                    mesh.occlusion_texture = document.integer(document.object_get(occ_texture, "index"), -1)
                    mesh.occlusion_texcoord = document.integer(document.object_get(occ_texture, "texCoord"), 0)
                    mesh.occlusion_strength = _clamp_f32_range(document.number(document.object_get(occ_texture, "strength"), 1.0), Float32(0.0), Float32(1.0), Float32(1.0))
                var em_texture = document.object_get(material, "emissiveTexture")
                if em_texture != -1:
                    mesh.emissive_texture = document.integer(document.object_get(em_texture, "index"), -1)
                    mesh.emissive_texcoord = document.integer(document.object_get(em_texture, "texCoord"), 0)
                mesh.roughness = _clamp_f32_range(document.number(document.object_get(pbr, "roughnessFactor"), 1), 0, 1, 1)
                mesh.metallic = _clamp_f32_range(document.number(document.object_get(pbr, "metallicFactor"), 1), 0, 1, 1)
                var alpha_mode = document.text(document.object_get(material, "alphaMode"), "OPAQUE")
                mesh.alpha_mode = 2 if alpha_mode == "BLEND" else (1 if alpha_mode == "MASK" else 0)
                mesh.alpha_cutoff = _clamp_f32_range(document.number(document.object_get(material, "alphaCutoff"), 0.5), 0, 1, 0.5)
                mesh.double_sided = document.boolean(document.object_get(material, "doubleSided"), False)
                var extensions = document.object_get(material, "extensions")
                var ext_em_strength: Float32 = 1.0
                if extensions != -1:
                    var emissive_extension = document.object_get(extensions, "KHR_materials_emissive_strength")
                    if emissive_extension == -1:
                        emissive_extension = document.object_get(extensions, "KHR_emissive_strength")
                    if emissive_extension != -1:
                        ext_em_strength = _sanitize_emissive_comp(document.number(document.object_get(emissive_extension, "emissiveStrength"), 1.0))
                var emissive = document.object_get(material, "emissiveFactor")
                if document.array_size(emissive) == 3:
                    mesh.emissive_color = Vec3(
                        _sanitize_emissive_comp(document.number(document.at(emissive, 0), 0)),
                        _sanitize_emissive_comp(document.number(document.at(emissive, 1), 0)),
                        _sanitize_emissive_comp(document.number(document.at(emissive, 2), 0)),
                    )
                    var em_max = max(mesh.emissive_color.x, max(mesh.emissive_color.y, mesh.emissive_color.z))
                    if em_max > 0.0001:
                        mesh.emissive_strength = em_max * ext_em_strength
                        mesh.emissive_color = mesh.emissive_color * (Float32(1.0) / em_max)
                    elif mesh.emissive_texture >= 0:
                        mesh.emissive_color = Vec3(1.0, 1.0, 1.0)
                        mesh.emissive_strength = ext_em_strength
                    else:
                        mesh.emissive_strength = 0.0
                elif mesh.emissive_texture >= 0:
                    mesh.emissive_color = Vec3(1.0, 1.0, 1.0)
                    mesh.emissive_strength = ext_em_strength

                if extensions != -1:
                    var cc_ext = document.object_get(extensions, "KHR_materials_clearcoat")
                    if cc_ext != -1:
                        mesh.clearcoat = _clamp_f32_range(document.number(document.object_get(cc_ext, "clearcoatFactor"), 0.0), Float32(0.0), Float32(1.0), Float32(0.0))
                        mesh.clearcoat_roughness = _clamp_f32_range(document.number(document.object_get(cc_ext, "clearcoatRoughnessFactor"), 0.0), Float32(0.0), Float32(1.0), Float32(0.0))
                    var spec_ext = document.object_get(extensions, "KHR_materials_specular")
                    if spec_ext != -1:
                        mesh.specular_factor = _clamp_f32_range(document.number(document.object_get(spec_ext, "specularFactor"), 1.0), Float32(0.0), Float32(1.0), Float32(1.0))
                    var irid_ext = document.object_get(extensions, "KHR_materials_iridescence")
                    if irid_ext != -1:
                        mesh.iridescence = _clamp_f32_range(document.number(document.object_get(irid_ext, "iridescenceFactor"), 0.0), Float32(0.0), Float32(1.0), Float32(0.0))
                        mesh.iridescence_ior = _clamp_f32_range(document.number(document.object_get(irid_ext, "iridescenceIor"), 1.3), Float32(1.0), Float32(5.0), Float32(1.3))
                        mesh.iridescence_thickness_nm = _clamp_f32_range(document.number(document.object_get(irid_ext, "iridescenceThicknessMaximum"), 100.0), Float32(0.0), Float32(10000.0), Float32(100.0))
                    var sheen_ext = document.object_get(extensions, "KHR_materials_sheen")
                    if sheen_ext != -1:
                        var sc = document.object_get(sheen_ext, "sheenColorFactor")
                        if document.array_size(sc) == 3:
                            mesh.sheen_color = Vec3(
                                _clamp_f32_range(document.number(document.at(sc, 0), 0.0), Float32(0.0), Float32(1.0), Float32(0.0)),
                                _clamp_f32_range(document.number(document.at(sc, 1), 0.0), Float32(0.0), Float32(1.0), Float32(0.0)),
                                _clamp_f32_range(document.number(document.at(sc, 2), 0.0), Float32(0.0), Float32(1.0), Float32(0.0)),
                            )
                        mesh.sheen_roughness = _clamp_f32_range(document.number(document.object_get(sheen_ext, "sheenRoughnessFactor"), 0.0), Float32(0.0), Float32(1.0), Float32(0.0))
                var infos: Array[Int, 5] = [base_texture, norm_texture, mr_texture, em_texture, occ_texture]
                try:
                    bake_texture_transforms(document, infos, mesh, uv.valid, has_uv1)
                except err:
                    print("[Flint glTF]", source_path, "KHR_texture_transform on mesh", mesh_index,
                          "primitive", primitive_index, err)
                    if transform_required:
                        return NativeModel()
                    print("[Flint glTF] Using original UVs for the optional extension.")
            if source_path.endswith(".gltf"):
                var texture_indices: Array[Int, 5] = [mesh.texture, mesh.normal_orm_texture, mesh.orm_texture,
                                                      mesh.emissive_texture, mesh.occlusion_texture]
                var coordinates: Array[Int, 5] = [mesh.base_texcoord, mesh.normal_texcoord, mesh.metal_rough_texcoord,
                                                  mesh.emissive_texcoord, mesh.occlusion_texcoord]
                for slot in range(5):
                    if texture_indices[slot] < 0:
                        continue
                    if texture_indices[slot] >= len(model.textures):
                        print("[Flint glTF]", source_path, "Missing texture", texture_indices[slot], "on mesh", mesh_index, "primitive", primitive_index)
                        return NativeModel()
                    var coord = coordinates[slot]
                    if not ((coord == 0 and len(mesh.texcoords) == positions.count * 2) or
                            (coord == 1 and len(mesh.texcoords1) == positions.count * 2)):
                        print("[Flint glTF]", source_path, "Unsupported or missing TEXCOORD_" + String(coord),
                              "on mesh", mesh_index, "primitive", primitive_index)
                        return NativeModel()
            if len(mesh.weights) == mesh.vertex_count() * 4 and len(mesh.weights) > 0:
                # Package 3.4: the centers of rotation, once, where the model is read.
                mesh.centers = compute_cor(mesh.positions, mesh.indices, mesh.joints, mesh.weights)
            model.meshes.append(mesh^)
            accepted_primitives += 1
        primitive_counts.append(accepted_primitives)

    var nodes = document.object_get(document.root, "nodes")
    for node_index in range(document.array_size(nodes)):
        var source = document.at(nodes, node_index)
        var node = NativeNode()
        node.name = document.text(document.object_get(source, "name"))
        var extras = document.object_get(source, "extras")
        var placement_id = document.text(document.object_get(extras, "flintPlacementId"))
        if placement_id:
            node.display_name = node.name^
            node.name = placement_id^
        node.translation = read_vec3(document, document.object_get(source, "translation"), Vec3())
        node.rotation = read_quat(document, document.object_get(source, "rotation"))
        node.scale = read_vec3(document, document.object_get(source, "scale"), Vec3(1, 1, 1))
        node.base_translation = node.translation
        node.base_rotation = node.rotation
        node.base_scale = node.scale
        var matrix = document.object_get(source, "matrix")
        if document.array_size(matrix) == 16:
            for index in range(16):
                var def_m = Float32(1.0) if (index % 5 == 0) else Float32(0.0)
                node.matrix.values[index] = _sanitize_json_f32(
                    document.number(document.at(matrix, index), Float64(def_m)),
                    def_m,
                )
            node.has_matrix = True
            var trs_dec = _decompose_node_matrix(node.matrix)
            node.translation = trs_dec[0]
            node.rotation = trs_dec[1]
            node.scale = trs_dec[2]
            node.base_translation = node.translation
            node.base_rotation = node.rotation
            node.base_scale = node.scale
        var children = document.object_get(source, "children")
        for index in range(document.array_size(children)):
            node.children.append(document.integer(document.at(children, index), -1))
        var mesh_index = document.integer(document.object_get(source, "mesh"), -1)
        if mesh_index >= 0 and mesh_index < len(primitive_counts):
            var first = 0
            for index in range(mesh_index):
                first += primitive_counts[index]
            if primitive_counts[mesh_index] > 0:
                node.mesh = first
                for primitive in range(primitive_counts[mesh_index]):
                    node.mesh_indices.append(first + primitive)
            if node.mesh >= 0 and model.meshes[node.mesh].morph_count > 0:
                var width = model.meshes[node.mesh].morph_count
                var defaults = document.object_get(source, "weights")
                if defaults < 0:
                    defaults = document.object_get(document.at(meshes, mesh_index), "weights")
                if defaults >= 0 and document.array_size(defaults) != width:
                    return NativeModel()
                for j in range(width):
                    node.base_morph_weights.append(_sanitize_json_f32(document.number(document.at(defaults, j), 0)))
                node.morph_weights = node.base_morph_weights.copy()
            var skin = document.integer(document.object_get(source, "skin"), -1)
            node.skin = skin
            if skin >= 0 and node.mesh >= 0:
                for primitive in range(primitive_counts[mesh_index]):
                    model.meshes[node.mesh + primitive].skin = skin
        model.nodes.append(node^)

    var scenes = document.object_get(document.root, "scenes")
    var scene_index = document.integer(document.object_get(document.root, "scene"), 0)
    var scene = document.at(scenes, scene_index)
    var roots = document.object_get(scene, "nodes")
    for index in range(document.array_size(roots)):
        model.roots.append(document.integer(document.at(roots, index), -1))
    if len(model.roots) == 0 and len(model.nodes) > 0:
        model.roots.append(0)

    var skins = document.object_get(document.root, "skins")
    for skin_index in range(document.array_size(skins)):
        var source = document.at(skins, skin_index)
        var skin = NativeSkin()
        var joints = document.object_get(source, "joints")
        for index in range(document.array_size(joints)):
            skin.joints.append(document.integer(document.at(joints, index), -1))
        var inverse_bind = load_accessor(document, document.integer(document.object_get(source, "inverseBindMatrices"), -1), len(binary))
        if inverse_bind.valid and inverse_bind.components == 16 and inverse_bind.count == len(skin.joints):
            for index in range(inverse_bind.count * 16):
                skin.inverse_bind.append(inverse_bind.float_value(binary, index // 16, index % 16))
        model.skins.append(skin^)

    var animations = document.object_get(document.root, "animations")
    for animation_index in range(document.array_size(animations)):
        var source = document.at(animations, animation_index)
        var animation = NativeAnimation()
        animation.name = document.text(document.object_get(source, "name"))
        var samplers = document.object_get(source, "samplers")
        var channels = document.object_get(source, "channels")
        for channel_index in range(document.array_size(channels)):
            var source_channel = document.at(channels, channel_index)
            var sampler = document.at(samplers, document.integer(document.object_get(source_channel, "sampler"), -1))
            var target = document.object_get(source_channel, "target")
            var channel = NativeChannel()
            channel.node = document.integer(document.object_get(target, "node"), -1)
            var path_name = document.text(document.object_get(target, "path"))
            channel.path = 0 if path_name == "translation" else (1 if path_name == "rotation" else (2 if path_name == "scale" else 3))
            if path_name != "translation" and path_name != "rotation" and path_name != "scale" and path_name != "weights":
                continue
            var interp_name = document.text(document.object_get(sampler, "interpolation"), "LINEAR")
            channel.step = interp_name == "STEP"
            if interp_name == "STEP":
                channel.interp_mode = 1
            elif interp_name == "CUBICSPLINE":
                channel.interp_mode = 2
            else:
                channel.interp_mode = 0
            var input = load_accessor(document, document.integer(document.object_get(sampler, "input"), -1), len(binary))
            var output = load_accessor(document, document.integer(document.object_get(sampler, "output"), -1), len(binary))
            if not input.valid or not output.valid or input.components != 1:
                continue
            var blocks = 3 if channel.interp_mode == 2 else 1
            if channel.path == 3:
                if channel.node < 0 or channel.node >= len(model.nodes):
                    continue
                var width = len(model.nodes[channel.node].base_morph_weights)
                if width <= 0 or output.components != 1 or output.count != input.count * blocks * width:
                    continue
            else:
                var expected_comp = 4 if channel.path == 1 else 3
                if output.components != expected_comp or output.count != input.count * blocks:
                    continue
            for index in range(input.count):
                var t = input.float_value(binary, index)
                if not isfinite(t) or t < Float32(0.0):
                    t = Float32(0.0)
                channel.times.append(t)
                animation.duration = max(animation.duration, t)
            for index in range(output.count * output.components):
                channel.values.append(output.float_value(binary, index // output.components, index % output.components))
            animation.channels.append(channel^)
        var extras = document.object_get(source, "extras")
        var duration = Float32(document.number(document.object_get(extras, "duration"), 0))
        if isfinite(duration):
            animation.duration = max(animation.duration, duration)
        animation.loop = document.boolean(document.object_get(extras, "loop"), True)
        var speed = Float32(document.number(document.object_get(extras, "speed"), 1))
        if isfinite(speed) and speed >= 0:
            animation.ground_speed = speed
        var events = document.object_get(extras, "events")
        for ei in range(document.array_size(events)):
            var event = document.at(events, ei)
            var kind = document.text(document.object_get(event, "kind"))
            var time = Float32(document.number(document.object_get(event, "time"), -1))
            if kind.byte_length() > 0 and isfinite(time) and time >= 0 and time <= animation.duration:
                var arg = document.text(document.object_get(event, "arg"))
                animation.events.append(ClipEvent(kind, arg, time))
        model.animations.append(animation^)
    return model^
