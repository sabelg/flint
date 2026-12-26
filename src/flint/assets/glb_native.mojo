"""Complete native GLB 2.0 runtime for Flint Engine (`flint.*`)."""
from std.ffi import external_call
from std.math import isfinite, isnan, sqrt
from std.memory import bitcast
from flint.platform.os import file_size, parent_directory, read_bytes
from flint.core.jobs import JobPool, default_worker_count
from flint.core.math import Vec3
from flint.core.transform import Quat, Mat4
from flint.assets.json import JsonDocument, parse_json
from flint.assets.draco import (
    DRACO_DT_INT8,
    DRACO_DT_INT16,
    DRACO_DT_UINT8,
    DRACO_DT_UINT16,
    DracoAttributeData,
    DracoDecodedMesh,
    decode_draco_raw,
)
from flint.assets.jpeg import decode_image_auto
from flint.assets.ktx2 import (
    KTX2_TARGET_NATIVE,
    VK_FORMAT_R8G8B8A8_SRGB,
    VK_FORMAT_R8G8B8A8_UNORM,
    decode_ktx2_gpu,
    decode_ktx2_gpu_with_pool,
    default_ktx2_gpu_target,
    is_ktx2_magic,
)
from flint.assets.image import linear_to_srgb_u8
from flint.assets.manifest import ClipEvent
from flint.anim.skinning import compute_cor, compute_cor_n
from flint.assets.gltf_uv import bake_texture_transforms
from flint.assets.gltf_resources import (
    decode_gltf_data_uri,
    embed_gltf,
    read_gltf_resource,
    resolve_gltf_relative_confined,
    unsupported_required_extension,
)
from flint.assets.sota_perf_decode import (
    SOTA_IMG_SRC_BYTES,
    SOTA_IMG_SRC_FILE,
    SOTA_IMG_SRC_NONE,
    SOTA_IMG_SRC_SPAN,
    SotaImageSource,
    sota_decode_image_sources,
)
from flint.assets.model import (
    NativeAnimation,
    NativeCamera,
    NativeChannel,
    NativeLight,
    NativeMesh,
    NativeModel,
    NativeNode,
    NativeSkin,
    NativeTexture,
)


@always_inline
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
    var has_base: Bool
    var offset: Int
    var stride: Int
    var count: Int
    var component_type: Int
    var components: Int
    var normalized: Bool
    var sparse_count: Int
    var sparse_idx_offset: Int
    var sparse_idx_comp_type: Int
    var sparse_val_offset: Int
    var sparse_val_stride: Int

    def __init__(out self):
        self.valid = False
        self.has_base = False
        self.offset = 0
        self.stride = 0
        self.count = 0
        self.component_type = 0
        self.components = 0
        self.normalized = False
        self.sparse_count = 0
        self.sparse_idx_offset = 0
        self.sparse_idx_comp_type = 0
        self.sparse_val_offset = 0
        self.sparse_val_stride = 0

    @always_inline
    def component_size(self) -> Int:
        if self.component_type == 5120 or self.component_type == 5121:
            return 1
        if self.component_type == 5122 or self.component_type == 5123:
            return 2
        return 4

    def _sparse_index_at(self, binary: List[UInt8], slot: Int) -> Int:
        var isz = 1 if self.sparse_idx_comp_type == 5121 else (2 if self.sparse_idx_comp_type == 5123 else 4)
        var off = self.sparse_idx_offset + slot * isz
        if off < 0 or off + isz > len(binary):
            return -1
        if isz == 1:
            return Int(binary[off])
        if isz == 2:
            return Int(binary[off]) | (Int(binary[off + 1]) << 8)
        return little_u32(binary, off)

    def _find_sparse_slot(self, binary: List[UInt8], element: Int) -> Int:
        if self.sparse_count <= 0:
            return -1
        var lo = 0
        var hi = self.sparse_count - 1
        while lo <= hi:
            var mid = (lo + hi) // 2
            var idx = self._sparse_index_at(binary, mid)
            if idx == element:
                return mid
            if idx < element:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1

    @always_inline
    def _element_byte_offset(self, binary: List[UInt8], element: Int, component: Int) -> Int:
        var csz = self.component_size()
        if self.sparse_count > 0:
            var slot = self._find_sparse_slot(binary, element)
            if slot >= 0:
                return self.sparse_val_offset + slot * self.sparse_val_stride + component * csz
        if not self.has_base:
            return -1
        return self.offset + element * self.stride + component * csz

    @always_inline
    def unsigned_value(self, binary: List[UInt8], element: Int, component: Int = 0) -> Int:
        if not self.valid or element < 0 or element >= self.count or component < 0 or component >= self.components:
            return 0
        var csz = self.component_size()
        var offset = self._element_byte_offset(binary, element, component)
        if offset < 0 or csz > len(binary) or offset > len(binary) - csz:
            return 0
        if self.component_type == 5121:
            return Int(binary[offset])
        if self.component_type == 5123:
            return Int(binary[offset]) | (Int(binary[offset + 1]) << 8)
        if self.component_type == 5125:
            return little_u32(binary, offset)
        return 0

    @always_inline
    def float_value(self, binary: List[UInt8], element: Int, component: Int = 0) -> Float32:
        if not self.valid or element < 0 or element >= self.count or component < 0 or component >= self.components:
            return 0
        var csz = self.component_size()
        var offset = self._element_byte_offset(binary, element, component)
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


def _resolved_view_span(
    document: JsonDocument,
    views: Int,
    view_index: Int,
    view_offsets: List[Int],
    view_lengths: List[Int],
) -> Tuple[Bool, Int, Int, Int]:
    var view = document.at(views, view_index)
    if view < 0:
        return (False, 0, 0, -1)
    if view_index >= 0 and view_index < len(view_offsets) and view_offsets[view_index] >= 0:
        return (True, view_offsets[view_index], view_lengths[view_index], view)
    var off = document.integer(document.object_get(view, "byteOffset"), 0)
    var ln = document.integer(document.object_get(view, "byteLength"), 0)
    return (True, off, ln, view)


def load_accessor(
    document: JsonDocument,
    index: Int,
    binary_size: Int,
    view_offsets: List[Int] = List[Int](),
    view_lengths: List[Int] = List[Int](),
) -> NativeAccessor:
    """Read an accessor including core glTF 2.0 `accessor.sparse` overlays, bufferView-less
    accessors, and materialized `EXT_meshopt_compression` bufferViews."""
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
    if accessor.count <= 0 or accessor.components <= 0:
        return accessor^
    var element = accessor.components * accessor.component_size()
    if element <= 0:
        return accessor^

    var view_index = document.integer(document.object_get(node, "bufferView"), -1)
    if view_index >= 0:
        var vspan = _resolved_view_span(document, views, view_index, view_offsets, view_lengths)
        if not vspan[0] or accessor.count > binary_size:
            return accessor^
        var view_offset = vspan[1]
        var view_length = vspan[2]
        var view = vspan[3]
        if view_offset < 0 or view_length < 0 or view_offset > binary_size or view_length > binary_size - view_offset:
            return accessor^
        var local_offset = document.integer(document.object_get(node, "byteOffset"), 0)
        if local_offset < 0 or local_offset > view_length:
            return accessor^
        accessor.stride = document.integer(document.object_get(view, "byteStride"), element)
        if accessor.stride < element or accessor.stride > binary_size:
            return accessor^
        var avail = view_length - local_offset
        if element > avail:
            return accessor^
        if accessor.count > 1 and (accessor.count - 1) > (avail - element) // accessor.stride:
            return accessor^
        accessor.offset = view_offset + local_offset
        accessor.has_base = True
    else:
        # Core glTF 2.0: accessor without bufferView is zero-initialized (commonly paired with `sparse`).
        accessor.stride = element
        accessor.has_base = False

    var sparse = document.object_get(node, "sparse")
    if sparse >= 0:
        var sp_count = document.integer(document.object_get(sparse, "count"), 0)
        if sp_count <= 0 or sp_count > accessor.count:
            return accessor^
        var sp_idx = document.object_get(sparse, "indices")
        var sp_val = document.object_get(sparse, "values")
        if sp_idx < 0 or sp_val < 0:
            return accessor^
        var idx_bv_i = document.integer(document.object_get(sp_idx, "bufferView"), -1)
        var idx_vspan = _resolved_view_span(document, views, idx_bv_i, view_offsets, view_lengths)
        var idx_ct = document.integer(document.object_get(sp_idx, "componentType"), 0)
        if not idx_vspan[0] or (idx_ct != 5121 and idx_ct != 5123 and idx_ct != 5125):
            return accessor^
        var idx_isz = 1 if idx_ct == 5121 else (2 if idx_ct == 5123 else 4)
        var idx_bv_off = idx_vspan[1]
        var idx_bv_len = idx_vspan[2]
        var idx_loc = document.integer(document.object_get(sp_idx, "byteOffset"), 0)
        if idx_bv_off < 0 or idx_loc < 0 or idx_loc + sp_count * idx_isz > idx_bv_len or idx_bv_off + idx_bv_len > binary_size:
            return accessor^

        var val_bv_i = document.integer(document.object_get(sp_val, "bufferView"), -1)
        var val_vspan = _resolved_view_span(document, views, val_bv_i, view_offsets, view_lengths)
        if not val_vspan[0]:
            return accessor^
        var val_bv_off = val_vspan[1]
        var val_bv_len = val_vspan[2]
        var val_bv = val_vspan[3]
        var val_loc = document.integer(document.object_get(sp_val, "byteOffset"), 0)
        var val_stride = document.integer(document.object_get(val_bv, "byteStride"), element)
        if val_bv_off < 0 or val_loc < 0 or val_stride < element or val_bv_off + val_bv_len > binary_size:
            return accessor^
        if val_loc + (sp_count - 1) * val_stride + element > val_bv_len:
            return accessor^

        accessor.sparse_count = sp_count
        accessor.sparse_idx_offset = idx_bv_off + idx_loc
        accessor.sparse_idx_comp_type = idx_ct
        accessor.sparse_val_offset = val_bv_off + val_loc
        accessor.sparse_val_stride = val_stride
    elif not accessor.has_base:
        # Reject bufferView-less accessor when no `sparse` overlay is provided
        return accessor^

    accessor.valid = True
    return accessor^


def _load_accessor_meta(document: JsonDocument, index: Int) -> NativeAccessor:
    """Read accessor metadata for Draco-compressed attributes without requiring a bufferView."""
    var accessor = NativeAccessor()
    var accessors = document.object_get(document.root, "accessors")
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
    if accessor.count <= 0 or accessor.components <= 0:
        return accessor^
    accessor.valid = True
    return accessor^


def _draco_attr_float(
    ref attr: DracoAttributeData,
    entry: Int,
    comp: Int,
    ref meta: NativeAccessor,
) -> Float32:
    if entry < 0 or entry >= attr.num_entries or comp < 0 or comp >= attr.num_components:
        return Float32(0.0)
    var idx = entry * attr.num_components + comp
    if idx < len(attr.float_values):
        var v = attr.float_values[idx]
        return v if isfinite(v) else Float32(0.0)
    if idx < len(attr.int_values):
        var iv = attr.int_values[idx]
        if meta.valid and meta.normalized and not attr.normalized:
            var ct = meta.component_type
            if ct == 5120:
                return max(Float32(-1.0), Float32(iv) / Float32(127.0))
            if ct == 5121:
                return max(Float32(0.0), min(Float32(1.0), Float32(iv) / Float32(255.0)))
            if ct == 5122:
                return max(Float32(-1.0), Float32(iv) / Float32(32767.0))
            if ct == 5123:
                return max(Float32(0.0), min(Float32(1.0), Float32(iv) / Float32(65535.0)))
            if attr.data_type == DRACO_DT_INT8:
                return max(Float32(-1.0), Float32(iv) / Float32(127.0))
            if attr.data_type == DRACO_DT_UINT8:
                return max(Float32(0.0), min(Float32(1.0), Float32(iv) / Float32(255.0)))
            if attr.data_type == DRACO_DT_INT16:
                return max(Float32(-1.0), Float32(iv) / Float32(32767.0))
            if attr.data_type == DRACO_DT_UINT16:
                return max(Float32(0.0), min(Float32(1.0), Float32(iv) / Float32(65535.0)))
        return Float32(iv)
    return Float32(0.0)


def _draco_attr_u8(
    ref attr: DracoAttributeData,
    entry: Int,
    comp: Int,
    ref meta: NativeAccessor,
) -> UInt8:
    if entry < 0 or entry >= attr.num_entries or comp < 0 or comp >= attr.num_components:
        return UInt8(255)
    var idx = entry * attr.num_components + comp
    if idx < len(attr.float_values):
        return _float_to_u8(Float64(attr.float_values[idx]))
    if idx < len(attr.int_values):
        var iv = Int(attr.int_values[idx])
        var ct = meta.component_type if meta.valid else 0
        if ct == 5123:
            return UInt8(max(0, min(255, iv >> 8)))
        if ct == 5122:
            return UInt8(max(0, min(255, (iv * 255) // 32767)))
        if ct == 5120:
            return UInt8(max(0, min(255, (iv * 255) // 127)))
        if ct == 5121:
            return UInt8(max(0, min(255, iv)))
        if attr.data_type == DRACO_DT_UINT16:
            return UInt8(max(0, min(255, iv >> 8)))
        if attr.data_type == DRACO_DT_INT16:
            return UInt8(max(0, min(255, (iv * 255) // 32767)))
        if attr.data_type == DRACO_DT_INT8:
            return UInt8(max(0, min(255, (iv * 255) // 127)))
        return UInt8(max(0, min(255, iv)))
    return UInt8(255)


def _draco_attr_u16(ref attr: DracoAttributeData, entry: Int, comp: Int) -> UInt16:
    if entry < 0 or entry >= attr.num_entries or comp < 0 or comp >= attr.num_components:
        return UInt16(0)
    var idx = entry * attr.num_components + comp
    if idx < len(attr.int_values):
        return UInt16(max(0, min(65535, Int(attr.int_values[idx]))))
    if idx < len(attr.float_values):
        var fv = attr.float_values[idx]
        if not isfinite(fv):
            return UInt16(0)
        return UInt16(max(0, min(65535, Int(fv))))
    return UInt16(0)


def _find_draco_attr(
    document: JsonDocument,
    ref draco: DracoDecodedMesh,
    attributes: Int,
    draco_attrs: Int,
    name: String,
) -> Tuple[Int, NativeAccessor]:
    var uid = document.integer(document.object_get(draco_attrs, name), -1)
    if uid < 0:
        return (-1, NativeAccessor())
    var d_idx = draco.find_by_unique_id(uid)
    if d_idx < 0:
        return (-2, NativeAccessor())
    var acc_idx = document.integer(document.object_get(attributes, name), -1)
    var meta = _load_accessor_meta(document, acc_idx) if acc_idx >= 0 else NativeAccessor()
    return (d_idx, meta^)


def _draco_meta_valid(
    ref meta: NativeAccessor,
    expected_comp1: Int,
    expected_comp2: Int,
    ref pos_meta: NativeAccessor,
    attr_entries: Int,
    vertex_count: Int,
    has_seams: Bool,
) -> Bool:
    if not meta.valid:
        return True
    if meta.components != expected_comp1 and meta.components != expected_comp2:
        return False
    if pos_meta.valid and meta.count == pos_meta.count:
        return True
    if meta.count == attr_entries:
        return True
    if has_seams and meta.count == vertex_count:
        return True
    return False


def _extract_doc_cesium_rtc(document: JsonDocument) -> Tuple[Bool, Float64, Float64, Float64]:
    var root_ext = document.object_get(document.root, "extensions")
    if root_ext < 0:
        return (False, 0.0, 0.0, 0.0)
    var rtc = document.object_get(root_ext, "CESIUM_RTC")
    if rtc < 0:
        return (False, 0.0, 0.0, 0.0)
    var center = document.object_get(rtc, "center")
    if document.array_size(center) != 3:
        return (False, 0.0, 0.0, 0.0)
    var n0 = document.at(center, 0)
    var n1 = document.at(center, 1)
    var n2 = document.at(center, 2)
    if (
        n0 < 0 or document.nodes[n0].kind != 2
        or n1 < 0 or document.nodes[n1].kind != 2
        or n2 < 0 or document.nodes[n2].kind != 2
    ):
        return (False, 0.0, 0.0, 0.0)
    var x = document.number(n0, 0.0)
    var y = document.number(n1, 0.0)
    var z = document.number(n2, 0.0)
    if not isfinite(x) or not isfinite(y) or not isfinite(z):
        return (False, 0.0, 0.0, 0.0)
    return (True, x, y, z)


def extract_glb_cesium_rtc(file: List[UInt8]) -> Tuple[Bool, Float64, Float64, Float64]:
    """Extracts `extensions.CESIUM_RTC.center` in `Float64` from a GLB 2.0 byte buffer."""
    if len(file) < 20 or little_u32(file, 0) != 0x46546C67 or little_u32(file, 4) != 2 or little_u32(file, 8) != len(file):
        return (False, 0.0, 0.0, 0.0)
    var json_length = little_u32(file, 12)
    if json_length <= 0 or little_u32(file, 16) != 0x4E4F534A or json_length > len(file) - 20:
        return (False, 0.0, 0.0, 0.0)
    var json_bytes = List[UInt8](length=json_length, fill=0)
    _ = external_call["memcpy", Int](Int(json_bytes.unsafe_ptr()), Int(file.unsafe_ptr()) + 20, json_length)
    var document = parse_json(json_bytes)
    if not document.valid:
        return (False, 0.0, 0.0, 0.0)
    return _extract_doc_cesium_rtc(document)


def _read_skin_attributes(
    document: JsonDocument,
    attributes: Int,
    vertices: Int,
    binary: List[UInt8],
    mut mesh: NativeMesh,
    mut max_influences: Int,
    view_offsets: List[Int] = List[Int](),
    view_lengths: List[Int] = List[Int](),
) -> Bool:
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
        var joints = load_accessor(
            document, document.integer(document.object_get(attributes, "JOINTS_" + suffix)), len(binary), view_offsets, view_lengths
        )
        var weights = load_accessor(
            document, document.integer(document.object_get(attributes, "WEIGHTS_" + suffix)), len(binary), view_offsets, view_lengths
        )
        if not joints.valid or not weights.valid or joints.components != 4 or weights.components != 4:
            return False
        if joints.count != vertices or weights.count != vertices:
            return False
        joint_sets.append(joints^)
        weight_sets.append(weights^)

    mesh.weights.reserve(4 * vertices)
    mesh.joints.reserve(4 * vertices)
    var has_extra = len(weight_sets) > 1
    if has_extra:
        mesh.joints_extra.reserve(4 * vertices)
        mesh.weights_extra.reserve(4 * vertices)
    var total_lanes = len(weight_sets) * 4
    var kept_lanes = 8 if has_extra else 4
    var all_joints = List[UInt16](length=total_lanes, fill=UInt16(0))
    var all_weights = List[Float32](length=total_lanes, fill=Float32(0.0))
    for vertex in range(vertices):
        var active = 0
        var n_sets = len(weight_sets)
        for s_idx in range(n_sets):
            for lane in range(4):
                var idx = s_idx * 4 + lane
                var w = weight_sets[s_idx].float_value(binary, vertex, lane)
                if not isfinite(w) or w < Float32(0.0):
                    w = Float32(0.0)
                var j = UInt16(joint_sets[s_idx].unsigned_value(binary, vertex, lane))
                all_joints[idx] = j
                all_weights[idx] = w
                if w > Float32(0.0):
                    active += 1
        # Stable descending sort across ALL skin influences BEFORE normalizing and splitting top-4 / bottom-4.
        for i in range(1, total_lanes):
            var key_w = all_weights[i]
            var key_j = all_joints[i]
            var pos = i - 1
            while pos >= 0 and all_weights[pos] < key_w:
                all_weights[pos + 1] = all_weights[pos]
                all_joints[pos + 1] = all_joints[pos]
                pos -= 1
            all_weights[pos + 1] = key_w
            all_joints[pos + 1] = key_j
        # Normalize all kept influences (all 8 when has_extra, else 4) together before splitting.
        var w_sum = Float32(0.0)
        for k in range(kept_lanes):
            w_sum += all_weights[k]
        if w_sum > Float32(1.0e-6) and (active > kept_lanes or abs(w_sum - Float32(1.0)) > Float32(1.0e-5)):
            var inv_sum = Float32(1.0) / w_sum
            for k in range(kept_lanes):
                all_weights[k] *= inv_sum
        for lane in range(4):
            mesh.joints.append(all_joints[lane])
            mesh.weights.append(all_weights[lane])
        if has_extra:
            for lane in range(4):
                mesh.joints_extra.append(all_joints[4 + lane])
                mesh.weights_extra.append(all_weights[4 + lane])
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


def _load_native_gltf_direct(
    source: List[UInt8],
    path: String,
    mut dependencies: List[String],
    pool_addr: Int = 0,
    ktx2_target: Int = KTX2_TARGET_NATIVE,
) -> NativeModel:
    """Direct single-parse `.gltf` loader: reads external `.bin` directly and decodes external images in parallel."""
    var document = parse_json(source)
    if not document.valid or document.root < 0 or document.nodes[document.root].kind != 5:
        print("[Flint glTF]", path, "Malformed glTF JSON")
        return NativeModel()
    var asset = document.object_get(document.root, "asset")
    if document.text(document.object_get(asset, "version")) != "2.0":
        print("[Flint glTF]", path, "Expected glTF asset version 2.0")
        return NativeModel()
    var unsupported = unsupported_required_extension(document)
    if unsupported:
        print("[Flint glTF]", path, "Unsupported required glTF extension:", unsupported)
        return NativeModel()

    var base = parent_directory(path)
    var buffers = document.object_get(document.root, "buffers")
    var num_bufs = document.array_size(buffers)
    var binary = List[UInt8]()
    var buf_offsets = List[Int](capacity=num_bufs)
    var buf_lengths = List[Int](capacity=num_bufs)

    for i in range(num_bufs):
        var node = document.at(buffers, i)
        var n = document.integer(document.object_get(node, "byteLength"), -1)
        var uri = document.text(document.object_get(node, "uri"))
        if uri.byte_length() == 0:
            var bext = document.object_get(node, "extensions")
            var mext = document.object_get(bext, "EXT_meshopt_compression") if bext >= 0 else -1
            if mext < 0 and bext >= 0:
                mext = document.object_get(bext, "KHR_meshopt_compression")
            if mext >= 0 and document.boolean(document.object_get(mext, "fallback"), False):
                buf_offsets.append(-1)
                buf_lengths.append(max(0, n))
                continue
        var bytes: List[UInt8]
        try:
            bytes = read_gltf_resource(uri, base, dependencies)
        except err:
            print("[Flint glTF]", path, err)
            return NativeModel()
        if n <= 0 or len(bytes) != n:
            print("[Flint glTF]", path, "glTF buffer byteLength mismatch at index", i)
            return NativeModel()
        if num_bufs == 1 and len(binary) == 0:
            buf_offsets.append(0)
            buf_lengths.append(n)
            binary = bytes^
        else:
            while (len(binary) & 3) != 0:
                binary.append(UInt8(0))
            buf_offsets.append(len(binary))
            buf_lengths.append(n)
            binary.extend(bytes^)

    var views = document.object_get(document.root, "bufferViews")
    var num_views = document.array_size(views)
    var view_offsets = List[Int]()
    var view_lengths = List[Int]()
    var need_view_remap = num_bufs > 1 or (num_bufs == 1 and buf_offsets[0] != 0)
    if need_view_remap and num_views > 0:
        view_offsets = List[Int](length=num_views, fill=-1)
        view_lengths = List[Int](length=num_views, fill=-1)
    for vi in range(num_views):
        var vnode = document.at(views, vi)
        var bidx = document.integer(document.object_get(vnode, "buffer"), -1)
        var voff = document.integer(document.object_get(vnode, "byteOffset"), 0)
        var vlen = document.integer(document.object_get(vnode, "byteLength"), -1)
        var is_fallback_buf = bidx >= 0 and bidx < len(buf_offsets) and buf_offsets[bidx] < 0
        if not is_fallback_buf:
            if (
                bidx < 0
                or bidx >= len(buf_offsets)
                or voff < 0
                or vlen <= 0
                or vlen > buf_lengths[bidx]
                or voff > buf_lengths[bidx] - vlen
            ):
                print("[Flint glTF]", path, "Invalid glTF buffer view at index", vi)
                return NativeModel()
            if need_view_remap:
                view_offsets[vi] = buf_offsets[bidx] + voff
                view_lengths[vi] = vlen
        elif need_view_remap:
            view_offsets[vi] = 0
            view_lengths[vi] = max(0, vlen)

    var has_rtc = False
    var rtc_x = 0.0
    var rtc_y = 0.0
    var rtc_z = 0.0
    var extras = GltfSceneExtras()
    return _parse_native_document_impl(
        document,
        binary,
        path,
        has_rtc,
        rtc_x,
        rtc_y,
        rtc_z,
        extras,
        pool_addr,
        ktx2_target,
        base,
        buf_offsets,
        buf_lengths,
        view_offsets,
        view_lengths,
        dependencies,
        True,
    )


def load_native_glb(path: String, mut dependencies: List[String]) -> NativeModel:
    var source = read_bytes(path)
    if path.endswith(".gltf"):
        return _load_native_gltf_direct(source, path, dependencies)
    return parse_native_glb(source, path)


def load_native_glb(path: String) -> NativeModel:
    var dependencies = List[String]()
    return load_native_glb(path, dependencies)


def load_native_gltf(path: String) -> NativeModel:
    """Loads a `.gltf` (external `.bin` / images) or `.glb` file into a `NativeModel`."""
    return load_native_glb(path)


def load_native_model_file(path: String) -> NativeModel:
    """Loads either a `.glb` or `.gltf` asset from disk."""
    return load_native_glb(path)


def sniff_image_mime(data: List[UInt8]) -> String:
    """The image type of encoded bytes from their magic number."""
    if len(data) >= 3 and data[0] == 0xFF and data[1] == 0xD8:
        return "image/jpeg"
    if len(data) >= 4 and data[0] == 0x89 and data[1] == 0x50 and data[2] == 0x4E and data[3] == 0x47:
        return "image/png"
    if len(data) >= 12 and data[0] == 0x52 and data[1] == 0x49 and data[8] == 0x57 and data[9] == 0x45:
        return "image/webp"
    if len(data) >= 12 and data[0] == 0xAB and data[1] == 0x4B and data[2] == 0x54 and data[3] == 0x58:
        return "image/ktx2"
    if len(data) >= 4 and data[0] == 0x44 and data[1] == 0x44 and data[2] == 0x53:
        return "image/vnd-ms.dds"
    return ""


def _data_uri_mime(uri: String) -> String:
    var end = -1
    for i in range(5, uri.byte_length()):
        if uri[byte=i] == ";" or uri[byte=i] == ",":
            end = i
            break
    if end <= 5:
        return ""
    return String(uri[byte=5:end])


def _data_uri_bytes(uri: String) -> List[UInt8]:
    var out = List[UInt8]()
    var start = -1
    for i in range(uri.byte_length()):
        if uri[byte=i] == ",":
            start = i + 1
            break
    if start < 0:
        return out^
    var head = String(uri[byte=0:start])
    if not head.endswith(";base64,"):
        return out^
    var bits = 0
    var acc = 0
    var p = uri.unsafe_ptr()
    for i in range(start, uri.byte_length()):
        var c = Int(p[unsafe_offset=i])
        var v = -1
        if c >= 65 and c <= 90:
            v = c - 65
        elif c >= 97 and c <= 122:
            v = c - 71
        elif c >= 48 and c <= 57:
            v = c + 4
        elif c == 43 or c == 45:
            v = 62
        elif c == 47 or c == 95:
            v = 63
        elif c == 61:
            break
        if v >= 0:
            acc = (acc << 6) | v
            bits += 6
            if bits >= 8:
                bits -= 8
                out.append(UInt8((acc >> bits) & 0xFF))
    return out^


def _decode_glb_image_node(
    document: JsonDocument,
    images: Int,
    views: Int,
    binary: List[UInt8],
    img_idx: Int,
    pool_addr: Int = 0,
    ktx2_target: Int = KTX2_TARGET_NATIVE,
) -> NativeTexture:
    var texture = NativeTexture()
    if img_idx < 0:
        return texture^
    var image_node = document.at(images, img_idx)
    if image_node < 0:
        return texture^
    var bytes = List[UInt8]()
    var mime = document.text(document.object_get(image_node, "mimeType"))
    var view = document.at(views, document.integer(document.object_get(image_node, "bufferView"), -1))
    if view >= 0:
        var offset = document.integer(document.object_get(view, "byteOffset"), 0)
        var length = document.integer(document.object_get(view, "byteLength"), 0)
        if offset >= 0 and length > 0 and offset <= len(binary) and length <= len(binary) - offset:
            bytes = List[UInt8](length=length, fill=0)
            _ = external_call["memcpy", Int](Int(bytes.unsafe_ptr()), Int(binary.unsafe_ptr()) + offset, length)
    else:
        var uri = document.text(document.object_get(image_node, "uri"))
        if uri.startswith("data:"):
            bytes = _data_uri_bytes(uri)
            if mime.byte_length() == 0:
                mime = _data_uri_mime(uri)
    if len(bytes) > 0:
        if is_ktx2_magic(bytes):
            var eff_target = (
                default_ktx2_gpu_target() if ktx2_target == KTX2_TARGET_NATIVE else ktx2_target
            )
            var gpu = (
                decode_ktx2_gpu_with_pool(
                    bytes,
                    eff_target,
                    Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_addr)[unsafe_offset=0],
                )
                if pool_addr != 0
                else decode_ktx2_gpu(bytes, eff_target)
            )
            if gpu.valid and len(gpu.mips) > 0:
                texture.width = gpu.width
                texture.height = gpu.height
                texture.gpu_vk_format = gpu.vk_format
                texture.gpu_passthrough = gpu.passthrough
                texture.gpu_mips = List[List[UInt8]](capacity=len(gpu.mips))
                for m in range(len(gpu.mips)):
                    texture.gpu_mips.append(gpu.mips[m].data.copy())
                texture.encoded = bytes^
                texture.mime = mime if mime.byte_length() > 0 else String("image/ktx2")
                # Populate CPU ARGB pixels directly without re-decoding when mip 0 is RGBA8.
                if (
                    (gpu.vk_format == VK_FORMAT_R8G8B8A8_UNORM or gpu.vk_format == VK_FORMAT_R8G8B8A8_SRGB)
                    and len(gpu.mips[0].data) >= gpu.width * gpu.height * 4
                ):
                    var npix = gpu.width * gpu.height
                    texture.pixels = List[UInt32](capacity=npix)
                    ref raw0 = gpu.mips[0].data
                    for pi in range(npix):
                        var o = pi * 4
                        texture.pixels.append(
                            (UInt32(raw0[o + 3]) << UInt32(24))
                            | (UInt32(raw0[o]) << UInt32(16))
                            | (UInt32(raw0[o + 1]) << UInt32(8))
                            | UInt32(raw0[o + 2])
                        )
                return texture^
        var decoded = decode_image_auto(bytes, 4096)
        if decoded.valid:
            texture.width = decoded.width
            texture.height = decoded.height
            swap(texture.pixels, decoded.pixels)
        else:
            if mime.byte_length() == 0:
                mime = sniff_image_mime(bytes)
            texture.encoded = bytes^
            texture.mime = mime
    return texture^


def parse_native_glb(
    file: List[UInt8],
    source_path: String = "",
    ktx2_target: Int = KTX2_TARGET_NATIVE,
) -> NativeModel:
    var has_rtc = False
    var rtc_x = 0.0
    var rtc_y = 0.0
    var rtc_z = 0.0
    var extras = GltfSceneExtras()
    return _parse_native_glb_impl(
        file, source_path, has_rtc, rtc_x, rtc_y, rtc_z, extras, 0, ktx2_target
    )


def parse_native_glb_with_pool(
    file: List[UInt8],
    mut pool: JobPool,
    source_path: String = "",
    ktx2_target: Int = KTX2_TARGET_NATIVE,
) -> NativeModel:
    """Parses a GLB 2.0 buffer using caller-provided `JobPool` for parallel KTX2/BC7 transcoding (#066)."""
    var has_rtc = False
    var rtc_x = 0.0
    var rtc_y = 0.0
    var rtc_z = 0.0
    var extras = GltfSceneExtras()
    return _parse_native_glb_impl(
        file, source_path, has_rtc, rtc_x, rtc_y, rtc_z, extras, Int(Pointer(to=pool)), ktx2_target
    )


def parse_native_glb_with_rtc(
    file: List[UInt8], source_path: String = ""
) -> Tuple[NativeModel, Bool, Float64, Float64, Float64]:
    """Parses a GLB 2.0 byte buffer and also extracts `extensions.CESIUM_RTC.center` in `Float64`."""
    var has_rtc = False
    var rtc_x = 0.0
    var rtc_y = 0.0
    var rtc_z = 0.0
    var extras = GltfSceneExtras()
    var model = _parse_native_glb_impl(file, source_path, has_rtc, rtc_x, rtc_y, rtc_z, extras)
    return (model^, has_rtc, rtc_x, rtc_y, rtc_z)


def _parse_native_glb_impl(
    file: List[UInt8],
    source_path: String,
    mut out_has_rtc: Bool,
    mut out_rtc_x: Float64,
    mut out_rtc_y: Float64,
    mut out_rtc_z: Float64,
    mut out_extras: GltfSceneExtras,
    pool_addr: Int = 0,
    ktx2_target: Int = KTX2_TARGET_NATIVE,
) -> NativeModel:
    out_has_rtc = False
    out_rtc_x = 0.0
    out_rtc_y = 0.0
    out_rtc_z = 0.0
    out_extras = GltfSceneExtras()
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

    var buf_offsets = List[Int]()
    var buf_lengths = List[Int]()
    var view_offsets = List[Int]()
    var view_lengths = List[Int]()
    var deps = List[String]()
    return _parse_native_document_impl(
        document,
        binary,
        source_path,
        out_has_rtc,
        out_rtc_x,
        out_rtc_y,
        out_rtc_z,
        out_extras,
        pool_addr,
        ktx2_target,
        "",
        buf_offsets,
        buf_lengths,
        view_offsets,
        view_lengths,
        deps,
        source_path.endswith(".gltf"),
    )


def _parse_native_document_impl(
    document: JsonDocument,
    mut binary: List[UInt8],
    source_path: String,
    mut out_has_rtc: Bool,
    mut out_rtc_x: Float64,
    mut out_rtc_y: Float64,
    mut out_rtc_z: Float64,
    mut out_extras: GltfSceneExtras,
    pool_addr: Int,
    ktx2_target: Int,
    base_dir: String,
    buf_offsets: List[Int],
    buf_lengths: List[Int],
    mut view_offsets: List[Int],
    mut view_lengths: List[Int],
    mut dependencies: List[String],
    strict_gltf_images: Bool,
) -> NativeModel:
    var model = NativeModel()
    var doc_rtc = _extract_doc_cesium_rtc(document)
    out_has_rtc = doc_rtc[0]
    out_rtc_x = doc_rtc[1]
    out_rtc_y = doc_rtc[2]
    out_rtc_z = doc_rtc[3]
    var transform_required = False
    var required = document.object_get(document.root, "extensionsRequired")
    for ext_index in range(document.array_size(required)):
        if document.text(document.at(required, ext_index)) == "KHR_texture_transform":
            transform_required = True
    var views = document.object_get(document.root, "bufferViews")

    # Materialize any `EXT_meshopt_compression` / `KHR_meshopt_compression` bufferViews directly into `binary`.
    var num_views = document.array_size(views)
    if num_views > 0:
        var has_meshopt = False
        for vi in range(num_views):
            var vnode = document.at(views, vi)
            var vext = document.object_get(vnode, "extensions")
            if vext >= 0 and (
                document.object_get(vext, "EXT_meshopt_compression") >= 0
                or document.object_get(vext, "KHR_meshopt_compression") >= 0
            ):
                has_meshopt = True
                break
        if has_meshopt:
            if len(view_offsets) < num_views:
                view_offsets = List[Int](length=num_views, fill=-1)
                view_lengths = List[Int](length=num_views, fill=-1)
            for vi in range(num_views):
                var vnode = document.at(views, vi)
                var vext = document.object_get(vnode, "extensions")
                if vext >= 0 and (
                    document.object_get(vext, "EXT_meshopt_compression") >= 0
                    or document.object_get(vext, "KHR_meshopt_compression") >= 0
                ):
                    var mdec = decode_meshopt_buffer_view(document, vi, binary, buf_offsets, buf_lengths)
                    if not mdec[0]:
                        return NativeModel()
                    while len(binary) % 4 != 0:
                        binary.append(UInt8(0))
                    view_offsets[vi] = len(binary)
                    view_lengths[vi] = len(mdec[1])
                    binary.extend(mdec[1].copy())

    var images = document.object_get(document.root, "images")
    var textures = document.object_get(document.root, "textures")
    var samplers = document.object_get(document.root, "samplers")
    var num_images = document.array_size(images)
    var num_textures = document.array_size(textures)

    # Validate external image URIs (deterministic dependency order) and collect unique image sources.
    var img_sources = List[SotaImageSource](length=num_images, fill=SotaImageSource())
    if base_dir.byte_length() > 0:
        for ii in range(num_images):
            var image_node = document.at(images, ii)
            if image_node < 0:
                continue
            var uri_node = document.object_get(image_node, "uri")
            if uri_node >= 0:
                var uri = document.text(uri_node)
                var mime = document.text(document.object_get(image_node, "mimeType"))
                if uri.startswith("data:"):
                    try:
                        var b = decode_gltf_data_uri(uri)
                        img_sources[ii].kind = SOTA_IMG_SRC_BYTES
                        img_sources[ii].est_bytes = len(b)
                        img_sources[ii].mime = mime if mime.byte_length() > 0 else _data_uri_mime(uri)
                        img_sources[ii].bytes = b^
                    except err:
                        print("[Flint glTF]", source_path, err)
                        return NativeModel()
                else:
                    try:
                        var confined = resolve_gltf_relative_confined(uri, base_dir)
                        var abs_p = confined.abs()
                        dependencies.append(abs_p)
                        var sz = file_size(abs_p)
                        img_sources[ii].kind = SOTA_IMG_SRC_FILE
                        img_sources[ii].est_bytes = sz if sz > 0 else 65536
                        img_sources[ii].mime = mime
                        img_sources[ii].confined = confined^
                    except err:
                        print("[Flint glTF]", source_path, err)
                        return NativeModel()

    var tex_basisu = List[Int](length=num_textures, fill=-1)
    var tex_webp = List[Int](length=num_textures, fill=-1)
    var tex_std = List[Int](length=num_textures, fill=-1)
    var img_refs = List[Int](length=num_images, fill=0)
    for texture_index in range(num_textures):
        var texture_node = document.at(textures, texture_index)
        var std_source = document.integer(document.object_get(texture_node, "source"), -1)
        var tex_ext = document.object_get(texture_node, "extensions")
        var basisu_source = -1
        var webp_source = -1
        if tex_ext != -1:
            var basisu_ext = document.object_get(tex_ext, "KHR_texture_basisu")
            if basisu_ext != -1:
                basisu_source = document.integer(document.object_get(basisu_ext, "source"), -1)
            var webp_ext = document.object_get(tex_ext, "EXT_texture_webp")
            if webp_ext != -1:
                webp_source = document.integer(document.object_get(webp_ext, "source"), -1)
        tex_basisu[texture_index] = basisu_source
        tex_webp[texture_index] = webp_source
        tex_std[texture_index] = std_source
        if basisu_source >= 0 and basisu_source < num_images:
            img_refs[basisu_source] += 1
        if webp_source >= 0 and webp_source < num_images and webp_source != basisu_source:
            img_refs[webp_source] += 1
        if std_source >= 0 and std_source < num_images and std_source != basisu_source and std_source != webp_source:
            img_refs[std_source] += 1

    # Populate bufferView / data-URI sources for referenced images not already filled from external `.gltf` URIs.
    var active_sources = List[SotaImageSource](length=num_images, fill=SotaImageSource())
    var active_count = 0
    for ii in range(num_images):
        if img_refs[ii] <= 0:
            continue
        if img_sources[ii].kind != SOTA_IMG_SRC_NONE:
            active_sources[ii] = img_sources[ii].copy()
            active_count += 1
            continue
        var image_node = document.at(images, ii)
        if image_node < 0:
            continue
        var mime = document.text(document.object_get(image_node, "mimeType"))
        var bv_idx = document.integer(document.object_get(image_node, "bufferView"), -1)
        if bv_idx >= 0:
            var vspan = _resolved_view_span(document, views, bv_idx, view_offsets, view_lengths)
            if vspan[0] and vspan[1] >= 0 and vspan[2] > 0 and vspan[1] <= len(binary) and vspan[2] <= len(binary) - vspan[1]:
                active_sources[ii].kind = SOTA_IMG_SRC_SPAN
                active_sources[ii].span_offset = vspan[1]
                active_sources[ii].span_length = vspan[2]
                active_sources[ii].est_bytes = vspan[2]
                active_sources[ii].mime = mime
                active_count += 1
        else:
            var uri = document.text(document.object_get(image_node, "uri"))
            if uri.startswith("data:"):
                var bytes = _data_uri_bytes(uri)
                if len(bytes) > 0:
                    active_sources[ii].kind = SOTA_IMG_SRC_BYTES
                    active_sources[ii].est_bytes = len(bytes)
                    active_sources[ii].mime = mime if mime.byte_length() > 0 else _data_uri_mime(uri)
                    active_sources[ii].bytes = bytes^
                    active_count += 1

    # For single KTX2 image without caller pool, spin up a pool so KTX2 transcoding stays parallel.
    var auto_ktx2_pool = JobPool()
    var auto_ktx2_pool_started = False
    var eff_pool_addr = pool_addr
    if eff_pool_addr == 0 and active_count == 1:
        var has_ktx2_tex = False
        for ti in range(num_textures):
            if tex_basisu[ti] >= 0:
                has_ktx2_tex = True
                break
        if not has_ktx2_tex:
            for ii in range(num_images):
                if img_refs[ii] > 0 and active_sources[ii].mime == "image/ktx2":
                    has_ktx2_tex = True
                    break
        if has_ktx2_tex:
            var nw = min(8, max(2, default_worker_count()))
            if auto_ktx2_pool.allocate() and auto_ktx2_pool.start(nw):
                auto_ktx2_pool_started = True
                eff_pool_addr = Int(Pointer(to=auto_ktx2_pool))

    var decoded_res = sota_decode_image_sources(active_sources, binary, 4096, ktx2_target, eff_pool_addr)
    if auto_ktx2_pool_started:
        auto_ktx2_pool.stop()

    ref decoded_imgs = decoded_res[0]
    ref decoded_ok = decoded_res[1]
    if strict_gltf_images:
        for ii in range(num_images):
            if img_refs[ii] > 0 and not decoded_ok[ii]:
                print("[Flint glTF]", source_path, "Missing or unreadable glTF image at index", ii)
                return NativeModel()

    var remaining_refs = img_refs.copy()
    for texture_index in range(num_textures):
        var texture_node = document.at(textures, texture_index)
        var basisu_source = tex_basisu[texture_index]
        var webp_source = tex_webp[texture_index]
        var std_source = tex_std[texture_index]
        var chosen = -1
        if basisu_source >= 0 and basisu_source < num_images:
            if decoded_imgs[basisu_source].width > 0 or len(decoded_imgs[basisu_source].encoded) > 0:
                chosen = basisu_source
        if chosen < 0 and webp_source >= 0 and webp_source < num_images and webp_source != basisu_source:
            if decoded_imgs[webp_source].width > 0 or len(decoded_imgs[webp_source].encoded) > 0:
                chosen = webp_source
        if chosen < 0 and std_source >= 0 and std_source < num_images and std_source != basisu_source and std_source != webp_source:
            if decoded_imgs[std_source].width > 0 or len(decoded_imgs[std_source].encoded) > 0:
                chosen = std_source
        var texture = NativeTexture()
        if chosen >= 0:
            if remaining_refs[chosen] <= 1:
                swap(texture, decoded_res[0][chosen])
                remaining_refs[chosen] = 0
            else:
                texture = decoded_res[0][chosen].copy()
                remaining_refs[chosen] -= 1
        var samp_idx = document.integer(document.object_get(texture_node, "sampler"), -1)
        var samp_node = document.at(samplers, samp_idx) if samp_idx >= 0 else -1
        if samp_node >= 0:
            texture.mag_filter = document.integer(document.object_get(samp_node, "magFilter"), -1)
            texture.min_filter = document.integer(document.object_get(samp_node, "minFilter"), -1)
            texture.wrap_s = document.integer(document.object_get(samp_node, "wrapS"), -1)
            texture.wrap_t = document.integer(document.object_get(samp_node, "wrapT"), -1)
        if texture.width <= 0 and len(texture.encoded) == 0 and strict_gltf_images:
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
            var prim_mode = document.integer(document.object_get(primitive, "mode"), 4)
            if prim_mode != 4 and prim_mode != 5 and prim_mode != 6:
                continue
            var attributes = document.object_get(primitive, "attributes")
            var mesh = NativeMesh()
            mesh.name = document.text(document.object_get(document.at(meshes, mesh_index), "name"))
            for i in range(document.array_size(target_names)):
                mesh.morph_names.append(document.text(document.at(target_names, i)))
            var has_normals: Bool
            var has_tangents: Bool
            var uv_valid: Bool
            var has_uv1: Bool
            var prim_ext = document.object_get(primitive, "extensions")
            var draco_ext = document.object_get(prim_ext, "KHR_draco_mesh_compression") if prim_ext != -1 else -1
            if draco_ext != -1:
                var draco_bv_idx = document.integer(document.object_get(draco_ext, "bufferView"), -1)
                var draco_vspan = _resolved_view_span(document, views, draco_bv_idx, view_offsets, view_lengths)
                if not draco_vspan[0]:
                    return NativeModel()
                var draco_off = draco_vspan[1]
                var draco_len = draco_vspan[2]
                if draco_off < 0 or draco_len <= 0 or draco_off > len(binary) or draco_len > len(binary) - draco_off:
                    return NativeModel()
                var draco_bytes = List[UInt8](length=draco_len, fill=0)
                _ = external_call["memcpy", Int](
                    Int(draco_bytes.unsafe_ptr()), Int(binary.unsafe_ptr()) + draco_off, draco_len
                )
                var draco_res = decode_draco_raw(draco_bytes)
                if not draco_res[0]:
                    return NativeModel()
                ref draco = draco_res[1]
                var draco_attrs = document.object_get(draco_ext, "attributes")
                if draco_attrs < 0:
                    return NativeModel()

                var pos_found = _find_draco_attr(document, draco, attributes, draco_attrs, "POSITION")
                var nrm_found = _find_draco_attr(document, draco, attributes, draco_attrs, "NORMAL")
                var tan_found = _find_draco_attr(document, draco, attributes, draco_attrs, "TANGENT")
                var uv0_found = _find_draco_attr(document, draco, attributes, draco_attrs, "TEXCOORD_0")
                var uv1_found = _find_draco_attr(document, draco, attributes, draco_attrs, "TEXCOORD_1")
                var col_found = _find_draco_attr(document, draco, attributes, draco_attrs, "COLOR_0")
                var batch_found = _find_draco_attr(document, draco, attributes, draco_attrs, "_BATCHID")
                var jnt0_found = _find_draco_attr(document, draco, attributes, draco_attrs, "JOINTS_0")
                var wgt0_found = _find_draco_attr(document, draco, attributes, draco_attrs, "WEIGHTS_0")

                var pos_d = pos_found[0]
                ref pos_meta = pos_found[1]
                if pos_d < 0 or not pos_meta.valid or pos_meta.components != 3:
                    return NativeModel()
                ref pos_attr = draco.attributes[pos_d]
                if pos_attr.num_components != 3 or pos_attr.num_entries <= 0:
                    return NativeModel()

                var nrm_d = nrm_found[0]
                var tan_d = tan_found[0]
                var uv0_d = uv0_found[0]
                var uv1_d = uv1_found[0]
                var col_d = col_found[0]
                var batch_d = batch_found[0]
                var jnt0_d = jnt0_found[0]
                var wgt0_d = wgt0_found[0]
                if (
                    nrm_d == -2 or tan_d == -2 or uv0_d == -2 or uv1_d == -2
                    or col_d == -2 or batch_d == -2 or jnt0_d == -2 or wgt0_d == -2
                ):
                    return NativeModel()
                if (jnt0_d >= 0) != (wgt0_d >= 0):
                    return NativeModel()
                if batch_d >= 0 and draco.attributes[batch_d].num_entries <= 0:
                    return NativeModel()

                has_normals = nrm_d >= 0 and draco.attributes[nrm_d].num_components >= 3
                has_tangents = tan_d >= 0 and draco.attributes[tan_d].num_components >= 4
                uv_valid = uv0_d >= 0 and draco.attributes[uv0_d].num_components >= 2
                has_uv1 = uv1_d >= 0 and draco.attributes[uv1_d].num_components >= 2
                var has_colors = col_d >= 0 and draco.attributes[col_d].num_components >= 3
                var has_draco_skin = (
                    jnt0_d >= 0
                    and wgt0_d >= 0
                    and draco.attributes[jnt0_d].num_components == 4
                    and draco.attributes[wgt0_d].num_components == 4
                )

                var nc = len(draco.indices)
                var has_seams = False
                if nc > 0:
                    if len(pos_attr.corner_to_value) == nc:
                        has_seams = True
                    elif nrm_d >= 0 and len(draco.attributes[nrm_d].corner_to_value) == nc:
                        has_seams = True
                    elif tan_d >= 0 and len(draco.attributes[tan_d].corner_to_value) == nc:
                        has_seams = True
                    elif uv0_d >= 0 and len(draco.attributes[uv0_d].corner_to_value) == nc:
                        has_seams = True
                    elif uv1_d >= 0 and len(draco.attributes[uv1_d].corner_to_value) == nc:
                        has_seams = True
                    elif col_d >= 0 and len(draco.attributes[col_d].corner_to_value) == nc:
                        has_seams = True
                    elif batch_d >= 0 and len(draco.attributes[batch_d].corner_to_value) == nc:
                        has_seams = True
                    elif jnt0_d >= 0 and len(draco.attributes[jnt0_d].corner_to_value) == nc:
                        has_seams = True
                    elif wgt0_d >= 0 and len(draco.attributes[wgt0_d].corner_to_value) == nc:
                        has_seams = True

                var targets = document.object_get(primitive, "targets")
                if document.array_size(targets) > 0 and has_seams:
                    return NativeModel()

                var vertex_count = nc if has_seams else pos_attr.num_entries
                if vertex_count <= 0:
                    return NativeModel()
                if pos_meta.valid and pos_meta.count != pos_attr.num_entries and (not has_seams or pos_meta.count != vertex_count):
                    return NativeModel()
                var draco_idx_acc = document.integer(document.object_get(primitive, "indices"), -1)
                if draco_idx_acc >= 0:
                    var idx_meta = _load_accessor_meta(document, draco_idx_acc)
                    if idx_meta.valid and (idx_meta.components != 1 or idx_meta.count != nc):
                        return NativeModel()
                if nrm_d >= 0 and not _draco_meta_valid(nrm_found[1], 3, 3, pos_meta, draco.attributes[nrm_d].num_entries, vertex_count, has_seams):
                    return NativeModel()
                if tan_d >= 0 and not _draco_meta_valid(tan_found[1], 4, 4, pos_meta, draco.attributes[tan_d].num_entries, vertex_count, has_seams):
                    return NativeModel()
                if uv0_d >= 0 and not _draco_meta_valid(uv0_found[1], 2, 2, pos_meta, draco.attributes[uv0_d].num_entries, vertex_count, has_seams):
                    return NativeModel()
                if uv1_d >= 0 and not _draco_meta_valid(uv1_found[1], 2, 2, pos_meta, draco.attributes[uv1_d].num_entries, vertex_count, has_seams):
                    return NativeModel()
                if col_d >= 0 and not _draco_meta_valid(col_found[1], 3, 4, pos_meta, draco.attributes[col_d].num_entries, vertex_count, has_seams):
                    return NativeModel()
                if batch_d >= 0 and not _draco_meta_valid(batch_found[1], 1, 1, pos_meta, draco.attributes[batch_d].num_entries, vertex_count, has_seams):
                    return NativeModel()
                if jnt0_d >= 0 and not _draco_meta_valid(jnt0_found[1], 4, 4, pos_meta, draco.attributes[jnt0_d].num_entries, vertex_count, has_seams):
                    return NativeModel()
                if wgt0_d >= 0 and not _draco_meta_valid(wgt0_found[1], 4, 4, pos_meta, draco.attributes[wgt0_d].num_entries, vertex_count, has_seams):
                    return NativeModel()
                if not has_draco_skin:
                    if has_seams:
                        for key in document.nodes[attributes].keys:
                            if key.startswith("JOINTS_") or key.startswith("WEIGHTS_"):
                                return NativeModel()
                    elif not _read_skin_attributes(document, attributes, vertex_count, binary, mesh, model.max_influences):
                        return NativeModel()

                mesh.positions.reserve(vertex_count * 3)
                if has_normals:
                    mesh.normals.reserve(vertex_count * 3)
                if has_tangents:
                    mesh.tangents.reserve(vertex_count * 4)
                mesh.texcoords.reserve(vertex_count * 2)
                if has_uv1:
                    mesh.texcoords1.reserve(vertex_count * 2)
                mesh.colors.reserve(vertex_count * 4)
                if has_draco_skin:
                    mesh.joints.reserve(vertex_count * 4)
                    mesh.weights.reserve(vertex_count * 4)

                for idx_v in range(vertex_count):
                    var base_v = draco.indices[idx_v] if has_seams else idx_v
                    var pv = (
                        pos_attr.corner_to_value[idx_v]
                        if (has_seams and len(pos_attr.corner_to_value) == nc)
                        else base_v
                    )
                    if pv < 0 or pv >= pos_attr.num_entries:
                        return NativeModel()
                    mesh.positions.append(_draco_attr_float(pos_attr, pv, 0, pos_meta))
                    mesh.positions.append(_draco_attr_float(pos_attr, pv, 1, pos_meta))
                    mesh.positions.append(_draco_attr_float(pos_attr, pv, 2, pos_meta))

                    if has_normals:
                        ref n_attr = draco.attributes[nrm_d]
                        var nv_i = (
                            n_attr.corner_to_value[idx_v]
                            if (has_seams and len(n_attr.corner_to_value) == nc)
                            else base_v
                        )
                        var nx = _draco_attr_float(n_attr, nv_i, 0, nrm_found[1])
                        var ny = _draco_attr_float(n_attr, nv_i, 1, nrm_found[1])
                        var nz = _draco_attr_float(n_attr, nv_i, 2, nrm_found[1])
                        var n_vec = Vec3(nx, ny, nz)
                        var n_len2 = n_vec.length_squared()
                        if isfinite(n_len2) and n_len2 > Float32(1.0e-12):
                            n_vec = n_vec.normalized()
                        else:
                            n_vec = Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
                        mesh.normals.append(n_vec.x)
                        mesh.normals.append(n_vec.y)
                        mesh.normals.append(n_vec.z)

                    if has_tangents:
                        ref t_attr = draco.attributes[tan_d]
                        var tv_i = (
                            t_attr.corner_to_value[idx_v]
                            if (has_seams and len(t_attr.corner_to_value) == nc)
                            else base_v
                        )
                        var tx = _draco_attr_float(t_attr, tv_i, 0, tan_found[1])
                        var ty = _draco_attr_float(t_attr, tv_i, 1, tan_found[1])
                        var tz = _draco_attr_float(t_attr, tv_i, 2, tan_found[1])
                        var tw_raw = _draco_attr_float(t_attr, tv_i, 3, tan_found[1])
                        var t_vec = Vec3(tx, ty, tz)
                        var t_len2 = t_vec.length_squared()
                        if isfinite(t_len2) and t_len2 > Float32(1.0e-12):
                            t_vec = t_vec.normalized()
                        else:
                            t_vec = Vec3(Float32(1.0), Float32(0.0), Float32(0.0))
                        mesh.tangents.append(t_vec.x)
                        mesh.tangents.append(t_vec.y)
                        mesh.tangents.append(t_vec.z)
                        mesh.tangents.append(Float32(-1.0) if tw_raw < Float32(0.0) else Float32(1.0))

                    if uv_valid:
                        ref uv_attr = draco.attributes[uv0_d]
                        var uv_i = (
                            uv_attr.corner_to_value[idx_v]
                            if (has_seams and len(uv_attr.corner_to_value) == nc)
                            else base_v
                        )
                        mesh.texcoords.append(_draco_attr_float(uv_attr, uv_i, 0, uv0_found[1]))
                        mesh.texcoords.append(_draco_attr_float(uv_attr, uv_i, 1, uv0_found[1]))
                    else:
                        mesh.texcoords.append(Float32(0.0))
                        mesh.texcoords.append(Float32(0.0))

                    if has_uv1:
                        ref uv1_attr = draco.attributes[uv1_d]
                        var uv1_i = (
                            uv1_attr.corner_to_value[idx_v]
                            if (has_seams and len(uv1_attr.corner_to_value) == nc)
                            else base_v
                        )
                        mesh.texcoords1.append(_draco_attr_float(uv1_attr, uv1_i, 0, uv1_found[1]))
                        mesh.texcoords1.append(_draco_attr_float(uv1_attr, uv1_i, 1, uv1_found[1]))

                    if has_colors:
                        ref col_attr = draco.attributes[col_d]
                        var col_i = (
                            col_attr.corner_to_value[idx_v]
                            if (has_seams and len(col_attr.corner_to_value) == nc)
                            else base_v
                        )
                        mesh.colors.append(_draco_attr_u8(col_attr, col_i, 0, col_found[1]))
                        mesh.colors.append(_draco_attr_u8(col_attr, col_i, 1, col_found[1]))
                        mesh.colors.append(_draco_attr_u8(col_attr, col_i, 2, col_found[1]))
                        mesh.colors.append(
                            _draco_attr_u8(col_attr, col_i, 3, col_found[1])
                            if col_attr.num_components > 3
                            else UInt8(255)
                        )
                    else:
                        mesh.colors.append(UInt8(255))
                        mesh.colors.append(UInt8(255))
                        mesh.colors.append(UInt8(255))
                        mesh.colors.append(UInt8(255))

                    if has_draco_skin:
                        ref j_attr = draco.attributes[jnt0_d]
                        ref w_attr = draco.attributes[wgt0_d]
                        var j_i = (
                            j_attr.corner_to_value[idx_v]
                            if (has_seams and len(j_attr.corner_to_value) == nc)
                            else base_v
                        )
                        var w_i = (
                            w_attr.corner_to_value[idx_v]
                            if (has_seams and len(w_attr.corner_to_value) == nc)
                            else base_v
                        )
                        var w_off = len(mesh.weights)
                        var active = 0
                        for lane in range(4):
                            var wv = _draco_attr_float(w_attr, w_i, lane, wgt0_found[1])
                            if not isfinite(wv) or wv < Float32(0.0):
                                wv = Float32(0.0)
                            mesh.joints.append(_draco_attr_u16(j_attr, j_i, lane))
                            mesh.weights.append(wv)
                            if wv > Float32(0.0):
                                active += 1
                        var w_sum = (
                            mesh.weights[w_off]
                            + mesh.weights[w_off + 1]
                            + mesh.weights[w_off + 2]
                            + mesh.weights[w_off + 3]
                        )
                        if w_sum > Float32(1.0e-6) and abs(w_sum - Float32(1.0)) > Float32(1.0e-5):
                            var inv_sum = Float32(1.0) / w_sum
                            for lane in range(4):
                                mesh.weights[w_off + lane] *= inv_sum
                        model.max_influences = max(model.max_influences, active)

                var n_draco_targets = document.array_size(targets)
                var draco_any_morph_tan = False
                for ti_chk in range(n_draco_targets):
                    if document.object_get(document.at(targets, ti_chk), "TANGENT") >= 0:
                        draco_any_morph_tan = True
                        break
                for target_index in range(n_draco_targets):
                    var target = document.at(targets, target_index)
                    var position_key = document.object_get(target, "POSITION")
                    var normal_key = document.object_get(target, "NORMAL")
                    var tangent_key = document.object_get(target, "TANGENT")
                    var delta = load_accessor(document, document.integer(position_key, -1), len(binary), view_offsets, view_lengths)
                    var normal = load_accessor(document, document.integer(normal_key, -1), len(binary), view_offsets, view_lengths)
                    var mtan = load_accessor(document, document.integer(tangent_key, -1), len(binary), view_offsets, view_lengths)
                    if not delta.valid and not normal.valid and not mtan.valid:
                        return NativeModel()
                    if position_key >= 0 and (not delta.valid or delta.count != vertex_count or delta.components != 3):
                        return NativeModel()
                    if normal_key >= 0 and (not normal.valid or normal.count != vertex_count or normal.components != 3):
                        return NativeModel()
                    if tangent_key >= 0 and (not mtan.valid or mtan.count != vertex_count or mtan.components != 3):
                        return NativeModel()
                    for index in range(vertex_count * 3):
                        mesh.morph_positions.append(delta.float_value(binary, index // 3, index % 3) if delta.valid else 0)
                        mesh.morph_normals.append(normal.float_value(binary, index // 3, index % 3) if normal.valid else 0)
                        if draco_any_morph_tan:
                            mesh.morph_tangents.append(mtan.float_value(binary, index // 3, index % 3) if mtan.valid else 0)
                    mesh.morph_count += 1

                if has_seams:
                    mesh.indices.reserve(nc)
                    for c in range(nc):
                        mesh.indices.append(c)
                elif nc > 0:
                    mesh.indices.reserve(nc)
                    for c in range(nc):
                        var vi = draco.indices[c]
                        if vi < 0 or vi >= vertex_count:
                            return NativeModel()
                        mesh.indices.append(vi)
                else:
                    mesh.indices.reserve(vertex_count)
                    for c in range(vertex_count):
                        mesh.indices.append(c)
            else:
                var positions = load_accessor(document, document.integer(document.object_get(attributes, "POSITION"), -1), len(binary), view_offsets, view_lengths)
                if not positions.valid or positions.components != 3:
                    return NativeModel()
                var normals = load_accessor(document, document.integer(document.object_get(attributes, "NORMAL"), -1), len(binary), view_offsets, view_lengths)
                var tangents = load_accessor(document, document.integer(document.object_get(attributes, "TANGENT"), -1), len(binary), view_offsets, view_lengths)
                var uv = load_accessor(document, document.integer(document.object_get(attributes, "TEXCOORD_0"), -1), len(binary), view_offsets, view_lengths)
                var uv1 = load_accessor(document, document.integer(document.object_get(attributes, "TEXCOORD_1"), -1), len(binary), view_offsets, view_lengths)
                var colors = load_accessor(document, document.integer(document.object_get(attributes, "COLOR_0"), -1), len(binary), view_offsets, view_lengths)
                if not _read_skin_attributes(document, attributes, positions.count, binary, mesh, model.max_influences, view_offsets, view_lengths):
                    return NativeModel()
                has_normals = normals.valid and normals.components == 3 and normals.count >= positions.count
                has_tangents = tangents.valid and tangents.components == 4 and tangents.count >= positions.count
                uv_valid = uv.valid
                has_uv1 = uv1.valid and uv1.components >= 2 and uv1.count >= positions.count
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
                        var n_vec = Vec3(
                            normals.float_value(binary, vertex, 0),
                            normals.float_value(binary, vertex, 1),
                            normals.float_value(binary, vertex, 2),
                        )
                        var n_len2 = n_vec.length_squared()
                        if isfinite(n_len2) and n_len2 > Float32(1.0e-12):
                            n_vec = n_vec.normalized()
                        else:
                            n_vec = Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
                        mesh.normals.append(n_vec.x)
                        mesh.normals.append(n_vec.y)
                        mesh.normals.append(n_vec.z)
                    if has_tangents:
                        var tx = tangents.float_value(binary, vertex, 0)
                        var ty = tangents.float_value(binary, vertex, 1)
                        var tz = tangents.float_value(binary, vertex, 2)
                        var tw_raw = tangents.float_value(binary, vertex, 3)
                        var t_vec = Vec3(tx, ty, tz)
                        var t_len2 = t_vec.length_squared()
                        if isfinite(t_len2) and t_len2 > Float32(1.0e-12):
                            t_vec = t_vec.normalized()
                        else:
                            t_vec = Vec3(Float32(1.0), Float32(0.0), Float32(0.0))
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
                var n_targets = document.array_size(targets)
                var any_morph_tan = False
                for ti_chk in range(n_targets):
                    if document.object_get(document.at(targets, ti_chk), "TANGENT") >= 0:
                        any_morph_tan = True
                        break
                for target_index in range(n_targets):
                    var target = document.at(targets, target_index)
                    var position_key = document.object_get(target, "POSITION")
                    var normal_key = document.object_get(target, "NORMAL")
                    var tangent_key = document.object_get(target, "TANGENT")
                    var delta = load_accessor(document, document.integer(position_key, -1), len(binary), view_offsets, view_lengths)
                    var normal = load_accessor(document, document.integer(normal_key, -1), len(binary), view_offsets, view_lengths)
                    var mtan = load_accessor(document, document.integer(tangent_key, -1), len(binary), view_offsets, view_lengths)
                    if not delta.valid and not normal.valid and not mtan.valid:
                        return NativeModel()
                    if position_key >= 0 and (not delta.valid or delta.count != positions.count or delta.components != 3):
                        return NativeModel()
                    if normal_key >= 0 and (not normal.valid or normal.count != positions.count or normal.components != 3):
                        return NativeModel()
                    if tangent_key >= 0 and (not mtan.valid or mtan.count != positions.count or mtan.components != 3):
                        return NativeModel()
                    for index in range(positions.count * 3):
                        mesh.morph_positions.append(delta.float_value(binary, index // 3, index % 3) if delta.valid else 0)
                        mesh.morph_normals.append(normal.float_value(binary, index // 3, index % 3) if normal.valid else 0)
                        if any_morph_tan:
                            mesh.morph_tangents.append(mtan.float_value(binary, index // 3, index % 3) if mtan.valid else 0)
                    mesh.morph_count += 1
                var indices_node = document.object_get(primitive, "indices")
                var indices = load_accessor(document, document.integer(indices_node, -1), len(binary), view_offsets, view_lengths)
                var raw_indices = List[Int]()
                if indices.valid:
                    if indices.component_type != 5121 and indices.component_type != 5123 and indices.component_type != 5125:
                        return NativeModel()
                    raw_indices.reserve(indices.count)
                    for index in range(indices.count):
                        var vi = indices.unsigned_value(binary, index)
                        if vi < 0 or vi >= positions.count:
                            return NativeModel()
                        raw_indices.append(vi)
                elif indices_node >= 0:
                    return NativeModel()
                else:
                    raw_indices.reserve(positions.count)
                    for index in range(positions.count):
                        raw_indices.append(index)
                if prim_mode == 5:  # TRIANGLE_STRIP -> TRIANGLES
                    for si in range(2, len(raw_indices)):
                        var a = raw_indices[si - 2]
                        var b = raw_indices[si - 1]
                        var c = raw_indices[si]
                        if a == b or b == c or a == c:
                            continue
                        if (si & 1) == 0:
                            mesh.indices.append(a); mesh.indices.append(b); mesh.indices.append(c)
                        else:
                            mesh.indices.append(b); mesh.indices.append(a); mesh.indices.append(c)
                elif prim_mode == 6:  # TRIANGLE_FAN -> TRIANGLES
                    if len(raw_indices) >= 3:
                        var hub = raw_indices[0]
                        for fi in range(2, len(raw_indices)):
                            var b = raw_indices[fi - 1]
                            var c = raw_indices[fi]
                            if hub == b or b == c or hub == c:
                                continue
                            mesh.indices.append(hub); mesh.indices.append(b); mesh.indices.append(c)
                else:
                    mesh.indices = raw_indices^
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
                        var cc_tex = document.object_get(cc_ext, "clearcoatTexture")
                        if cc_tex != -1:
                            mesh.clearcoat_texture = document.integer(document.object_get(cc_tex, "index"), -1)
                        var cc_rtex = document.object_get(cc_ext, "clearcoatRoughnessTexture")
                        if cc_rtex != -1:
                            mesh.clearcoat_roughness_texture = document.integer(document.object_get(cc_rtex, "index"), -1)
                        var cc_ntex = document.object_get(cc_ext, "clearcoatNormalTexture")
                        if cc_ntex != -1:
                            mesh.clearcoat_normal_texture = document.integer(document.object_get(cc_ntex, "index"), -1)
                    var spec_ext = document.object_get(extensions, "KHR_materials_specular")
                    if spec_ext != -1:
                        mesh.specular_factor = _clamp_f32_range(document.number(document.object_get(spec_ext, "specularFactor"), 1.0), Float32(0.0), Float32(1.0), Float32(1.0))
                        var spc_col = document.object_get(spec_ext, "specularColorFactor")
                        if document.array_size(spc_col) == 3:
                            mesh.specular_color_factor = Vec3(
                                _clamp_f32_range(document.number(document.at(spc_col, 0), 1.0), Float32(0.0), Float32(1.0), Float32(1.0)),
                                _clamp_f32_range(document.number(document.at(spc_col, 1), 1.0), Float32(0.0), Float32(1.0), Float32(1.0)),
                                _clamp_f32_range(document.number(document.at(spc_col, 2), 1.0), Float32(0.0), Float32(1.0), Float32(1.0)),
                            )
                        var sp_tex = document.object_get(spec_ext, "specularTexture")
                        if sp_tex != -1:
                            mesh.specular_texture = document.integer(document.object_get(sp_tex, "index"), -1)
                        var spc_tex = document.object_get(spec_ext, "specularColorTexture")
                        if spc_tex != -1:
                            mesh.specular_color_texture = document.integer(document.object_get(spc_tex, "index"), -1)
                    var irid_ext = document.object_get(extensions, "KHR_materials_iridescence")
                    if irid_ext != -1:
                        mesh.iridescence = _clamp_f32_range(document.number(document.object_get(irid_ext, "iridescenceFactor"), 0.0), Float32(0.0), Float32(1.0), Float32(0.0))
                        mesh.iridescence_ior = _clamp_f32_range(document.number(document.object_get(irid_ext, "iridescenceIor"), 1.3), Float32(1.0), Float32(5.0), Float32(1.3))
                        mesh.iridescence_thickness_nm = _clamp_f32_range(document.number(document.object_get(irid_ext, "iridescenceThicknessMaximum"), 100.0), Float32(0.0), Float32(10000.0), Float32(100.0))
                        var ir_tex = document.object_get(irid_ext, "iridescenceTexture")
                        if ir_tex != -1:
                            mesh.iridescence_texture = document.integer(document.object_get(ir_tex, "index"), -1)
                        var ir_ttex = document.object_get(irid_ext, "iridescenceThicknessTexture")
                        if ir_ttex != -1:
                            mesh.iridescence_thickness_texture = document.integer(document.object_get(ir_ttex, "index"), -1)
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
                        var sh_ctex = document.object_get(sheen_ext, "sheenColorTexture")
                        if sh_ctex != -1:
                            mesh.sheen_color_texture = document.integer(document.object_get(sh_ctex, "index"), -1)
                        var sh_rtex = document.object_get(sheen_ext, "sheenRoughnessTexture")
                        if sh_rtex != -1:
                            mesh.sheen_roughness_texture = document.integer(document.object_get(sh_rtex, "index"), -1)
                    var tr_ext = document.object_get(extensions, "KHR_materials_transmission")
                    if tr_ext != -1:
                        mesh.transmission_factor = _clamp_f32_range(
                            document.number(document.object_get(tr_ext, "transmissionFactor"), 0.0),
                            Float32(0.0),
                            Float32(1.0),
                            Float32(0.0),
                        )
                        var tr_tex = document.object_get(tr_ext, "transmissionTexture")
                        if tr_tex != -1:
                            mesh.transmission_texture = document.integer(document.object_get(tr_tex, "index"), -1)
                        if mesh.transmission_factor > Float32(0.0) and mesh.alpha_mode == 0:
                            mesh.alpha_mode = 2
                    var ior_ext = document.object_get(extensions, "KHR_materials_ior")
                    if ior_ext != -1:
                        mesh.ior = _clamp_f32_range(
                            document.number(document.object_get(ior_ext, "ior"), 1.5),
                            Float32(1.0),
                            Float32(5.0),
                            Float32(1.5),
                        )
                        if irid_ext == -1:
                            mesh.iridescence_ior = mesh.ior
                    var vol_ext = document.object_get(extensions, "KHR_materials_volume")
                    if vol_ext != -1:
                        mesh.volume_thickness = max(
                            Float32(0.0), Float32(document.number(document.object_get(vol_ext, "thicknessFactor"), 0.0))
                        )
                        var th_tex = document.object_get(vol_ext, "thicknessTexture")
                        if th_tex != -1:
                            mesh.thickness_texture = document.integer(document.object_get(th_tex, "index"), -1)
                        mesh.volume_attenuation_distance = max(
                            Float32(0.0), Float32(document.number(document.object_get(vol_ext, "attenuationDistance"), 0.0))
                        )
                        var ac = document.object_get(vol_ext, "attenuationColor")
                        if document.array_size(ac) == 3:
                            mesh.volume_attenuation_color = Vec3(
                                _clamp_f32_range(document.number(document.at(ac, 0), 1.0), Float32(0.0), Float32(1.0), Float32(1.0)),
                                _clamp_f32_range(document.number(document.at(ac, 1), 1.0), Float32(0.0), Float32(1.0), Float32(1.0)),
                                _clamp_f32_range(document.number(document.at(ac, 2), 1.0), Float32(0.0), Float32(1.0), Float32(1.0)),
                            )
                    var aniso_ext = document.object_get(extensions, "KHR_materials_anisotropy")
                    if aniso_ext != -1:
                        mesh.anisotropy_strength = _clamp_f32_range(
                            document.number(document.object_get(aniso_ext, "anisotropyStrength"), 0.0),
                            Float32(0.0),
                            Float32(1.0),
                            Float32(0.0),
                        )
                        mesh.anisotropy_rotation = Float32(document.number(document.object_get(aniso_ext, "anisotropyRotation"), 0.0))
                        var an_tex = document.object_get(aniso_ext, "anisotropyTexture")
                        if an_tex != -1:
                            mesh.anisotropy_texture = document.integer(document.object_get(an_tex, "index"), -1)
                    var unlit_ext = document.object_get(extensions, "KHR_materials_unlit")
                    if unlit_ext != -1:
                        mesh.unlit = True
                        if mesh.emissive_strength <= Float32(0.0):
                            mesh.emissive_strength = Float32(1.0)
                var infos: Array[Int, 5] = [base_texture, norm_texture, mr_texture, em_texture, occ_texture]
                try:
                    bake_texture_transforms(document, infos, mesh, uv_valid, has_uv1)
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
                    var vc_uv = mesh.vertex_count()
                    if not ((coord == 0 and len(mesh.texcoords) == vc_uv * 2) or
                            (coord == 1 and len(mesh.texcoords1) == vc_uv * 2)):
                        print("[Flint glTF]", source_path, "Unsupported or missing TEXCOORD_" + String(coord),
                              "on mesh", mesh_index, "primitive", primitive_index)
                        return NativeModel()
            var vc_cor = mesh.vertex_count()
            if len(mesh.weights) == vc_cor * 4 and len(mesh.weights) > 0:
                # Package 3.4 / #046: compute centers of rotation using 8-influence `compute_cor_n`
                # whenever `JOINTS_1`/`WEIGHTS_1` extra influences are present, else 4-influence `compute_cor`.
                if mesh.has_extra_influences():
                    var j8 = List[UInt16](capacity=vc_cor * 8)
                    var w8 = List[Float32](capacity=vc_cor * 8)
                    for vi in range(vc_cor):
                        var b4 = vi * 4
                        for k in range(4):
                            j8.append(mesh.joints[b4 + k])
                            w8.append(mesh.weights[b4 + k])
                        for k in range(4):
                            j8.append(mesh.joints_extra[b4 + k])
                            w8.append(mesh.weights_extra[b4 + k])
                    mesh.centers = compute_cor_n(mesh.positions, mesh.indices, j8, w8, 8)
                else:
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
        skin.name = document.text(document.object_get(source, "name"))
        var joints = document.object_get(source, "joints")
        for index in range(document.array_size(joints)):
            skin.joints.append(document.integer(document.at(joints, index), -1))
        var inverse_bind = load_accessor(document, document.integer(document.object_get(source, "inverseBindMatrices"), -1), len(binary), view_offsets, view_lengths)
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
            var input = load_accessor(document, document.integer(document.object_get(sampler, "input"), -1), len(binary), view_offsets, view_lengths)
            var output = load_accessor(document, document.integer(document.object_get(sampler, "output"), -1), len(binary), view_offsets, view_lengths)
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
    # Single-pass extraction of GltfSceneExtras (cameras, punctual lights, variants, material extensions)
    # directly from the already-parsed JSON document & threaded onto `NativeModel` metadata (#064).
    out_extras = extract_gltf_scene_extras_from_doc(document)
    _apply_gltf_scene_extras_to_model(model, out_extras, document)
    return model^


# ---------------------------------------------------------------------------
# Pure-Mojo `EXT_meshopt_compression` Codec (`ATTRIBUTES` / `TRIANGLES` / `INDICES`)
# & glTF `samplers[]` Preservation
# ---------------------------------------------------------------------------


struct GltfSampler(Copyable, Movable):
    """`glTF` 2.0 texture sampler state (`samplers[]`) preserved on import/export."""

    var name: String
    var wrap_s: Int
    var wrap_t: Int
    var min_filter: Int
    var mag_filter: Int

    def __init__(
        out self,
        name: String = "",
        wrap_s: Int = 10497,
        wrap_t: Int = 10497,
        min_filter: Int = 9987,
        mag_filter: Int = 9729,
    ):
        self.name = name
        self.wrap_s = wrap_s
        self.wrap_t = wrap_t
        self.min_filter = min_filter
        self.mag_filter = mag_filter


def parse_gltf_samplers(document: JsonDocument) -> List[GltfSampler]:
    """Parse glTF `samplers[]` preserving `wrapS`/`wrapT`/`minFilter`/`magFilter`."""
    var out = List[GltfSampler]()
    var samplers = document.object_get(document.root, "samplers")
    for i in range(document.array_size(samplers)):
        var s = document.at(samplers, i)
        out.append(
            GltfSampler(
                document.text(document.object_get(s, "name")),
                document.integer(document.object_get(s, "wrapS"), 10497),
                document.integer(document.object_get(s, "wrapT"), 10497),
                document.integer(document.object_get(s, "minFilter"), 9987),
                document.integer(document.object_get(s, "magFilter"), 9729),
            )
        )
    return out^


def resolve_texture_samplers(document: JsonDocument) -> List[GltfSampler]:
    """Resolve one `GltfSampler` per entry in glTF `textures[]` (defaulting to REPEAT/LINEAR)."""
    var samplers = parse_gltf_samplers(document)
    var out = List[GltfSampler]()
    var textures = document.object_get(document.root, "textures")
    for i in range(document.array_size(textures)):
        var t = document.at(textures, i)
        var si = document.integer(document.object_get(t, "sampler"), -1)
        if si >= 0 and si < len(samplers):
            out.append(samplers[si].copy())
        else:
            out.append(GltfSampler())
    return out^


@always_inline
def _unzigzag8(v: UInt8) -> UInt8:
    var b = Int(v)
    return UInt8(((b >> 1) ^ (-(b & 1))) & 0xFF)


@always_inline
def _zigzag8(v: UInt8) -> UInt8:
    var s = Int(v) - 256 if Int(v) >= 128 else Int(v)
    return UInt8(((s << 1) ^ (s >> 7)) & 0xFF)


@always_inline
def _unzigzag32(v: UInt32) -> Int32:
    return Int32((v >> UInt32(1)) ^ (~(v & UInt32(1)) + UInt32(1)))


@always_inline
def _zigzag32(v: Int32) -> UInt32:
    var u = bitcast[DType.uint32](v)
    return (u << UInt32(1)) ^ bitcast[DType.uint32](v >> Int32(31))


def _meshopt_read_vbyte(buf: List[UInt8], mut pos: Int) -> Tuple[Bool, UInt32]:
    var acc = UInt32(0)
    var shift = UInt32(0)
    for _ in range(5):
        if pos >= len(buf):
            return (False, UInt32(0))
        var b = UInt32(buf[pos])
        pos += 1
        acc |= (b & UInt32(0x7F)) << shift
        if (b & UInt32(0x80)) == UInt32(0):
            return (True, acc)
        shift += UInt32(7)
    return (False, UInt32(0))


def _meshopt_write_vbyte(mut out: List[UInt8], v_in: UInt32):
    var v = v_in
    while True:
        var b = v & UInt32(0x7F)
        v >>= UInt32(7)
        if v != UInt32(0):
            out.append(UInt8(b | UInt32(0x80)))
        else:
            out.append(UInt8(b))
            break


def _meshopt_decode_bytes_group(
    src: List[UInt8], mut pos: Int, bitslog2: Int, mut dst: List[UInt8], dst_off: Int
) -> Bool:
    if bitslog2 == 0:
        for i in range(16):
            dst[dst_off + i] = UInt8(0)
        return True
    if bitslog2 == 1:
        if pos + 4 > len(src):
            return False
        for i in range(4):
            var b = src[pos + i]
            dst[dst_off + i * 4 + 0] = (b >> 6) & UInt8(3)
            dst[dst_off + i * 4 + 1] = (b >> 4) & UInt8(3)
            dst[dst_off + i * 4 + 2] = (b >> 2) & UInt8(3)
            dst[dst_off + i * 4 + 3] = b & UInt8(3)
        pos += 4
        return True
    if bitslog2 == 2:
        if pos + 8 > len(src):
            return False
        for i in range(8):
            var b = src[pos + i]
            dst[dst_off + i * 2 + 0] = (b >> 4) & UInt8(15)
            dst[dst_off + i * 2 + 1] = b & UInt8(15)
        pos += 8
        return True
    if bitslog2 == 3:
        if pos + 16 > len(src):
            return False
        for i in range(16):
            dst[dst_off + i] = src[pos + i]
        pos += 16
        return True
    return False


def meshopt_encode_vertex_buffer(data: List[UInt8], vertex_count: Int, vertex_size: Int) -> List[UInt8]:
    """Encode a vertex attribute stream in meshopt `ATTRIBUTES` v0 format (header `0xA0`)."""
    var out = List[UInt8]()
    if vertex_count <= 0 or vertex_size <= 0 or vertex_size > 256 or (vertex_size % 4) != 0:
        return out^
    if len(data) < vertex_count * vertex_size:
        return out^
    out.append(UInt8(0xA0))  # meshopt vertex header v0
    var max_block = (8192 // vertex_size) & ~15
    var block_cap = max(16, min(256, max_block))
    var last = List[UInt8](length=vertex_size, fill=UInt8(0))
    var vi = 0
    while vi < vertex_count:
        var cnt = min(block_cap, vertex_count - vi)
        var aligned = (cnt + 15) & ~15
        var groups = aligned // 16
        var hdr_bytes = (groups + 3) // 4
        for comp in range(vertex_size):
            var deltas = List[UInt8](length=aligned, fill=UInt8(0))
            var prev = last[comp]
            for j in range(cnt):
                var cur = data[(vi + j) * vertex_size + comp]
                var d = UInt8((Int(cur) - Int(prev)) & 0xFF)
                deltas[j] = _zigzag8(d)
                prev = cur
            last[comp] = prev
            var hdr_start = len(out)
            for _ in range(hdr_bytes):
                out.append(UInt8(0))
            for g in range(groups):
                var max_v = UInt8(0)
                for j in range(16):
                    var dv = deltas[g * 16 + j]
                    if dv > max_v:
                        max_v = dv
                var bl2: Int
                if max_v == UInt8(0):
                    bl2 = 0
                elif max_v <= UInt8(3):
                    bl2 = 1
                elif max_v <= UInt8(15):
                    bl2 = 2
                else:
                    bl2 = 3
                var hi = hdr_start + (g // 4)
                var sh = (g % 4) * 2
                out[hi] |= UInt8(bl2 << sh)
                if bl2 == 1:
                    for k in range(4):
                        var b = (
                            (deltas[g * 16 + k * 4 + 0] << 6)
                            | (deltas[g * 16 + k * 4 + 1] << 4)
                            | (deltas[g * 16 + k * 4 + 2] << 2)
                            | deltas[g * 16 + k * 4 + 3]
                        )
                        out.append(b)
                elif bl2 == 2:
                    for k in range(8):
                        out.append((deltas[g * 16 + k * 2 + 0] << 4) | deltas[g * 16 + k * 2 + 1])
                elif bl2 == 3:
                    for k in range(16):
                        out.append(deltas[g * 16 + k])
        vi += cnt
    # Tail: initial zero reference vertex (vertex_size bytes)
    for _ in range(vertex_size):
        out.append(UInt8(0))
    return out^


def _meshopt_decode_bytes_group_v1(
    src: List[UInt8], mut pos: Int, bits: Int, mut dst: List[UInt8], dst_off: Int
) -> Bool:
    """Decode one 16-byte group in meshopt vertex v1 (`0xA1`) with `bits` in `{0, 1, 2, 4, 8}`."""
    if bits == 0:
        for i in range(16):
            dst[dst_off + i] = UInt8(0)
        return True
    if bits == 1:
        if pos + 2 > len(src):
            return False
        for i in range(2):
            var b = src[pos + i]
            for k in range(8):
                dst[dst_off + i * 8 + k] = (b >> UInt8(7 - k)) & UInt8(1)
        pos += 2
        return True
    if bits == 2:
        return _meshopt_decode_bytes_group(src, pos, 1, dst, dst_off)
    if bits == 4:
        return _meshopt_decode_bytes_group(src, pos, 2, dst, dst_off)
    if bits == 8:
        return _meshopt_decode_bytes_group(src, pos, 3, dst, dst_off)
    return False


def meshopt_encode_vertex_buffer_v1(data: List[UInt8], vertex_count: Int, vertex_size: Int) -> List[UInt8]:
    """Encode a vertex attribute stream in meshopt `ATTRIBUTES` v1 format (header `0xA1`) with
    per-channel mode headers (0=const-zero, 1=delta-bitgroups with 0/1/2/4/8-bit packing, 2=xor-bitgroups, 3=raw)."""
    var out = List[UInt8]()
    if vertex_count <= 0 or vertex_size <= 0 or vertex_size > 256 or (vertex_size % 4) != 0:
        return out^
    if len(data) < vertex_count * vertex_size:
        return out^
    out.append(UInt8(0xA1))  # meshopt vertex header v1
    var max_block = (8192 // vertex_size) & ~15
    var block_cap = max(16, min(256, max_block))
    var last = List[UInt8](length=vertex_size, fill=UInt8(0))
    var vi = 0
    while vi < vertex_count:
        var cnt = min(block_cap, vertex_count - vi)
        var aligned = (cnt + 15) & ~15
        var groups = aligned // 16
        var hdr_bytes = (groups + 3) // 4
        for comp in range(vertex_size):
            var deltas = List[UInt8](length=aligned, fill=UInt8(0))
            var xors = List[UInt8](length=aligned, fill=UInt8(0))
            var prev = last[comp]
            var delta_sum = 0
            var xor_sum = 0
            var all_zero = True
            for j in range(cnt):
                var cur = data[(vi + j) * vertex_size + comp]
                var dz = _zigzag8(UInt8((Int(cur) - Int(prev)) & 0xFF))
                var xv = cur ^ prev
                deltas[j] = dz
                xors[j] = xv
                delta_sum += Int(dz)
                xor_sum += Int(xv)
                if dz != 0:
                    all_zero = False
                prev = cur
            last[comp] = prev
            if all_zero:
                out.append(UInt8(0x00))  # mode 0: constant channel (zero delta)
                continue
            var use_xor = xor_sum < delta_sum
            ref vals = xors if use_xor else deltas
            # Choose bit-length alphabet: 0->(0,1,2,4) if max<=15 else 1->(0,2,4,8)
            var chan_max = UInt8(0)
            for j in range(cnt):
                if vals[j] > chan_max:
                    chan_max = vals[j]
            var narrow = chan_max <= UInt8(15)
            # Channel mode byte: lo2 = predictor (1=delta, 2=xor), bit2 = narrow(0/1/2/4) vs wide(0/2/4/8)
            var mode_byte = UInt8((2 if use_xor else 1) | (4 if narrow else 0))
            out.append(mode_byte)
            var hdr_start = len(out)
            for _ in range(hdr_bytes):
                out.append(UInt8(0))
            for g in range(groups):
                var max_v = UInt8(0)
                for j in range(16):
                    var dv = vals[g * 16 + j]
                    if dv > max_v:
                        max_v = dv
                var code: Int
                if narrow:
                    if max_v == 0: code = 0
                    elif max_v <= 1: code = 1
                    elif max_v <= 3: code = 2
                    else: code = 3
                else:
                    if max_v == 0: code = 0
                    elif max_v <= 3: code = 1
                    elif max_v <= 15: code = 2
                    else: code = 3
                out[hdr_start + (g // 4)] |= UInt8(code << ((g % 4) * 2))
                var bits = (0 if code == 0 else (1 if code == 1 else (2 if code == 2 else 4))) if narrow else (0 if code == 0 else (2 if code == 1 else (4 if code == 2 else 8)))
                if bits == 1:
                    for k in range(2):
                        var b = UInt8(0)
                        for bi in range(8):
                            b = (b << 1) | (vals[g * 16 + k * 8 + bi] & UInt8(1))
                        out.append(b)
                elif bits == 2:
                    for k in range(4):
                        out.append(
                            (vals[g * 16 + k * 4 + 0] << 6)
                            | (vals[g * 16 + k * 4 + 1] << 4)
                            | (vals[g * 16 + k * 4 + 2] << 2)
                            | vals[g * 16 + k * 4 + 3]
                        )
                elif bits == 4:
                    for k in range(8):
                        out.append((vals[g * 16 + k * 2 + 0] << 4) | vals[g * 16 + k * 2 + 1])
                elif bits == 8:
                    for k in range(16):
                        out.append(vals[g * 16 + k])
        vi += cnt
    for _ in range(vertex_size):
        out.append(UInt8(0))
    return out^


def meshopt_decode_vertex_buffer(
    encoded: List[UInt8], vertex_count: Int, vertex_size: Int
) -> Tuple[Bool, List[UInt8]]:
    """Decode a meshopt `EXT_meshopt_compression` `ATTRIBUTES` vertex buffer (v0 `0xA0` and v1 `0xA1`)."""
    var out = List[UInt8]()
    if vertex_count <= 0 or vertex_size <= 0 or vertex_size > 256 or (vertex_size % 4) != 0:
        return (False, out^)
    if len(encoded) < 1 + vertex_size:
        return (False, out^)
    var header = encoded[0]
    if (header & UInt8(0xF0)) != UInt8(0xA0):
        return (False, out^)
    var version = Int(header & UInt8(0x0F))
    if version > 1:
        return (False, out^)

    out = List[UInt8](length=vertex_count * vertex_size, fill=UInt8(0))
    var last = List[UInt8](length=vertex_size, fill=UInt8(0))
    var tail_off = len(encoded) - vertex_size
    for c in range(vertex_size):
        last[c] = encoded[tail_off + c]

    var max_block = (8192 // vertex_size) & ~15
    var block_cap = max(16, min(256, max_block))
    var pos = 1
    var vi = 0
    while vi < vertex_count:
        var cnt = min(block_cap, vertex_count - vi)
        var aligned = (cnt + 15) & ~15
        var groups = aligned // 16
        var hdr_bytes = (groups + 3) // 4
        var comp_buf = List[UInt8](length=aligned, fill=UInt8(0))
        if version == 0:
            for comp in range(vertex_size):
                if pos + hdr_bytes > tail_off:
                    return (False, List[UInt8]())
                var hdr_pos = pos
                pos += hdr_bytes
                for g in range(groups):
                    var bl2 = Int((encoded[hdr_pos + (g // 4)] >> UInt8((g % 4) * 2)) & UInt8(3))
                    if not _meshopt_decode_bytes_group(encoded, pos, bl2, comp_buf, g * 16):
                        return (False, List[UInt8]())
                var prev = last[comp]
                for j in range(cnt):
                    var delta = _unzigzag8(comp_buf[j])
                    prev = UInt8((Int(prev) + Int(delta)) & 0xFF)
                    out[(vi + j) * vertex_size + comp] = prev
                last[comp] = prev
        else:
            # v1 (`0xA1`): per-channel mode byte (0=const, 1=delta, 2=xor, 3=raw) + narrow(0/1/2/4)/wide(0/2/4/8) bitgroups
            for comp in range(vertex_size):
                if pos >= tail_off:
                    return (False, List[UInt8]())
                var mode_byte = encoded[pos]
                pos += 1
                var pred = Int(mode_byte & UInt8(3))
                var narrow = (mode_byte & UInt8(4)) != 0
                if (mode_byte & UInt8(0xF8)) != 0:
                    return (False, List[UInt8]())
                if pred == 0:
                    var prev = last[comp]
                    for j in range(cnt):
                        out[(vi + j) * vertex_size + comp] = prev
                elif pred == 3:
                    if pos + cnt > tail_off:
                        return (False, List[UInt8]())
                    for j in range(cnt):
                        out[(vi + j) * vertex_size + comp] = encoded[pos + j]
                    last[comp] = encoded[pos + cnt - 1]
                    pos += cnt
                else:
                    if pos + hdr_bytes > tail_off:
                        return (False, List[UInt8]())
                    var hdr_pos = pos
                    pos += hdr_bytes
                    for g in range(groups):
                        var code = Int((encoded[hdr_pos + (g // 4)] >> UInt8((g % 4) * 2)) & UInt8(3))
                        var bits = (0 if code == 0 else (1 if code == 1 else (2 if code == 2 else 4))) if narrow else (0 if code == 0 else (2 if code == 1 else (4 if code == 2 else 8)))
                        if not _meshopt_decode_bytes_group_v1(encoded, pos, bits, comp_buf, g * 16):
                            return (False, List[UInt8]())
                    var prev = last[comp]
                    if pred == 2:
                        for j in range(cnt):
                            prev = prev ^ comp_buf[j]
                            out[(vi + j) * vertex_size + comp] = prev
                    else:
                        for j in range(cnt):
                            var delta = _unzigzag8(comp_buf[j])
                            prev = UInt8((Int(prev) + Int(delta)) & 0xFF)
                            out[(vi + j) * vertex_size + comp] = prev
                    last[comp] = prev
        vi += cnt
    return (True, out^)


def meshopt_encode_index_sequence(indices: List[UInt32]) -> List[UInt8]:
    """Encode an index sequence in meshopt `INDICES` format (header `0xD1`)."""
    var out = List[UInt8]()
    out.append(UInt8(0xD1))
    var last0 = UInt32(0)
    var last1 = UInt32(0)
    for i in range(len(indices)):
        var idx = indices[i]
        var use_second = (i & 1) != 0
        var base = last1 if use_second else last0
        var diff = Int32(Int(idx) - Int(base))
        var zz = _zigzag32(diff)
        var code = (zz << UInt32(1)) | UInt32(1 if use_second else 0)
        _meshopt_write_vbyte(out, code)
        if use_second:
            last1 = idx
        else:
            last0 = idx
    # 4-byte trailer
    for _ in range(4):
        out.append(UInt8(0))
    return out^


def meshopt_decode_index_sequence(encoded: List[UInt8], index_count: Int) -> Tuple[Bool, List[UInt32]]:
    """Decode a meshopt `EXT_meshopt_compression` `INDICES` sequence stream."""
    var out = List[UInt32]()
    if index_count < 0 or len(encoded) < 5:
        return (False, out^)
    if (encoded[0] & UInt8(0xF0)) != UInt8(0xD0):
        return (False, out^)
    var last = [UInt32(0), UInt32(0)]
    var pos = 1
    out = List[UInt32](capacity=index_count)
    for _ in range(index_count):
        var vr = _meshopt_read_vbyte(encoded, pos)
        if not vr[0]:
            return (False, List[UInt32]())
        var code = vr[1]
        var slot = Int(code & UInt32(1))
        var delta = _unzigzag32(code >> UInt32(1))
        var val = UInt32(Int(last[slot]) + Int(delta))
        last[slot] = val
        out.append(val)
    return (True, out^)


def meshopt_encode_index_buffer(indices: List[UInt32]) -> List[UInt8]:
    """Encode triangle indices in meshopt `TRIANGLES` v1 format (header `0xE1`)."""
    var out = List[UInt8]()
    var n = len(indices)
    if (n % 3) != 0:
        return out^
    out.append(UInt8(0xE1))
    # Emit each triangle with code byte `0xF0` (fresh triple) + vbyte deltas into data stream.
    var data = List[UInt8]()
    var last = UInt32(0)
    var n_tris = n // 3
    for t in range(n_tris):
        out.append(UInt8(0xFE))  # explicit 3-vertex delta triple
        for k in range(3):
            var v = indices[t * 3 + k]
            var delta = Int32(Int(v) - Int(last))
            _meshopt_write_vbyte(data, _zigzag32(delta))
            last = v
    for i in range(len(data)):
        out.append(data[i])
    # 16-byte codeaux table trailer
    for _ in range(16):
        out.append(UInt8(0))
    return out^


def meshopt_decode_index_buffer(encoded: List[UInt8], index_count: Int) -> Tuple[Bool, List[UInt32]]:
    """Decode a meshopt `EXT_meshopt_compression` `TRIANGLES` index stream."""
    var out = List[UInt32]()
    if index_count < 0 or (index_count % 3) != 0 or len(encoded) < 17:
        return (False, out^)
    if (encoded[0] & UInt8(0xF0)) != UInt8(0xE0):
        return (False, out^)
    var n_tris = index_count // 3
    var code_start = 1
    var data_pos = code_start + n_tris
    var table_start = len(encoded) - 16
    if data_pos > table_start:
        return (False, out^)

    out = List[UInt32](capacity=index_count)
    var edge_fifo_a = List[UInt32](length=16, fill=UInt32(0))
    var edge_fifo_b = List[UInt32](length=16, fill=UInt32(0))
    var edge_pos = 0
    var vert_fifo = List[UInt32](length=16, fill=UInt32(0))
    var vert_pos = 0
    var next_v = UInt32(0)
    var last_v = UInt32(0)

    for t in range(n_tris):
        var code = Int(encoded[code_start + t])
        if code < 0xF0:
            var fe = code >> 4
            var a = edge_fifo_a[(edge_pos - 1 - fe) & 15]
            var b = edge_fifo_b[(edge_pos - 1 - fe) & 15]
            var fec = code & 15
            var c: UInt32
            if fec == 0:
                c = next_v
                next_v += UInt32(1)
            elif fec < 15:
                c = vert_fifo[(vert_pos - 1 - fec) & 15]
            else:
                var vr = _meshopt_read_vbyte(encoded, data_pos)
                if not vr[0]:
                    return (False, List[UInt32]())
                c = UInt32(Int(last_v) + Int(_unzigzag32(vr[1])))
                last_v = c
                vert_fifo[vert_pos & 15] = c
                vert_pos += 1
            out.append(a); out.append(b); out.append(c)
            edge_fifo_a[edge_pos & 15] = c; edge_fifo_b[edge_pos & 15] = b; edge_pos += 1
            edge_fifo_a[edge_pos & 15] = a; edge_fifo_b[edge_pos & 15] = c; edge_pos += 1
        elif code == 0xFE:
            # Explicit 3-vertex delta triple
            var tri = [UInt32(0), UInt32(0), UInt32(0)]
            for k in range(3):
                var vr = _meshopt_read_vbyte(encoded, data_pos)
                if not vr[0]:
                    return (False, List[UInt32]())
                var v = UInt32(Int(last_v) + Int(_unzigzag32(vr[1])))
                last_v = v
                tri[k] = v
                vert_fifo[vert_pos & 15] = v
                vert_pos += 1
            out.append(tri[0]); out.append(tri[1]); out.append(tri[2])
            edge_fifo_a[edge_pos & 15] = tri[2]; edge_fifo_b[edge_pos & 15] = tri[1]; edge_pos += 1
            edge_fifo_a[edge_pos & 15] = tri[0]; edge_fifo_b[edge_pos & 15] = tri[2]; edge_pos += 1
        else:
            # Codeaux table entry (0xF0..0xFD, 0xFF)
            var aux = Int(encoded[table_start + (code & 15)]) if code < 0xFF else 0
            var tri = [UInt32(0), UInt32(0), UInt32(0)]
            for k in range(3):
                var sel = (aux >> 4) if k == 1 else ((aux & 15) if k == 2 else 0)
                if k == 0 or sel == 0:
                    var vr = _meshopt_read_vbyte(encoded, data_pos)
                    if not vr[0]:
                        return (False, List[UInt32]())
                    var v = UInt32(Int(last_v) + Int(_unzigzag32(vr[1])))
                    last_v = v
                    tri[k] = v
                else:
                    tri[k] = vert_fifo[(vert_pos - 1 - sel) & 15]
                vert_fifo[vert_pos & 15] = tri[k]
                vert_pos += 1
            out.append(tri[0]); out.append(tri[1]); out.append(tri[2])
            edge_fifo_a[edge_pos & 15] = tri[2]; edge_fifo_b[edge_pos & 15] = tri[1]; edge_pos += 1
            edge_fifo_a[edge_pos & 15] = tri[0]; edge_fifo_b[edge_pos & 15] = tri[2]; edge_pos += 1
    return (True, out^)


def meshopt_decode_filter_octahedral(mut data: List[UInt8], count: Int, stride: Int):
    """Apply meshopt `OCTAHEDRAL` post-filter in-place on 4-byte (`snorm8x4`) or 8-byte (`snorm16x4`) attributes."""
    if stride == 4 and len(data) >= count * 4:
        for i in range(count):
            var o = i * 4
            var x = Float32(bitcast[DType.int8](data[o]))
            var y = Float32(bitcast[DType.int8](data[o + 1]))
            var one = Float32(bitcast[DType.int8](data[o + 2]))
            if one == Float32(0.0):
                one = Float32(127.0)
            var z = one - abs(x) - abs(y)
            var t = max(Float32(0.0), -z)
            x += t if x < Float32(0.0) else -t
            y += t if y < Float32(0.0) else -t
            var ln = sqrt(x * x + y * y + z * z)
            var scale = Float32(127.0) / max(Float32(1.0e-6), ln)
            data[o] = UInt8(max(-127, min(127, Int(x * scale))) & 0xFF)
            data[o + 1] = UInt8(max(-127, min(127, Int(y * scale))) & 0xFF)
            data[o + 2] = UInt8(max(-127, min(127, Int(z * scale))) & 0xFF)
    elif stride == 8 and len(data) >= count * 8:
        for i in range(count):
            var o = i * 8
            var x = Float32(bitcast[DType.int16](UInt16(data[o]) | (UInt16(data[o + 1]) << 8)))
            var y = Float32(bitcast[DType.int16](UInt16(data[o + 2]) | (UInt16(data[o + 3]) << 8)))
            var one = Float32(bitcast[DType.int16](UInt16(data[o + 4]) | (UInt16(data[o + 5]) << 8)))
            if one == Float32(0.0):
                one = Float32(32767.0)
            var z = one - abs(x) - abs(y)
            var t = max(Float32(0.0), -z)
            x += t if x < Float32(0.0) else -t
            y += t if y < Float32(0.0) else -t
            var ln = sqrt(x * x + y * y + z * z)
            var scale = Float32(32767.0) / max(Float32(1.0e-6), ln)
            var ix = UInt16(max(-32767, min(32767, Int(x * scale))) & 0xFFFF)
            var iy = UInt16(max(-32767, min(32767, Int(y * scale))) & 0xFFFF)
            var iz = UInt16(max(-32767, min(32767, Int(z * scale))) & 0xFFFF)
            data[o] = UInt8(ix & 0xFF); data[o + 1] = UInt8((ix >> 8) & 0xFF)
            data[o + 2] = UInt8(iy & 0xFF); data[o + 3] = UInt8((iy >> 8) & 0xFF)
            data[o + 4] = UInt8(iz & 0xFF); data[o + 5] = UInt8((iz >> 8) & 0xFF)


def meshopt_decode_filter_quaternion(mut data: List[UInt8], count: Int, stride: Int):
    """Apply meshopt `QUATERNION` post-filter in-place on 8-byte (`snorm16x4`) attributes."""
    if stride != 8 or len(data) < count * 8:
        return
    comptime _INV_SQRT2: Float32 = Float32(0.7071067811865475)
    for i in range(count):
        var o = i * 8
        var i0 = Int(bitcast[DType.int16](UInt16(data[o]) | (UInt16(data[o + 1]) << 8)))
        var i1 = Int(bitcast[DType.int16](UInt16(data[o + 2]) | (UInt16(data[o + 3]) << 8)))
        var i2 = Int(bitcast[DType.int16](UInt16(data[o + 4]) | (UInt16(data[o + 5]) << 8)))
        var i3 = Int(bitcast[DType.int16](UInt16(data[o + 6]) | (UInt16(data[o + 7]) << 8)))
        var qc = i3 & 3
        var bits = (i3 >> 2) + 4
        var denom = Float32(max(1, (1 << (bits - 1)) - 1))
        var scale = _INV_SQRT2 / denom
        var a = Float32(i0) * scale
        var b = Float32(i1) * scale
        var c = Float32(i2) * scale
        var w = sqrt(max(Float32(0.0), Float32(1.0) - a * a - b * b - c * c))
        var qx: Float32; var qy: Float32; var qz: Float32; var qw: Float32
        if qc == 0:
            qx = w; qy = a; qz = b; qw = c
        elif qc == 1:
            qx = a; qy = w; qz = b; qw = c
        elif qc == 2:
            qx = a; qy = b; qz = w; qw = c
        else:
            qx = a; qy = b; qz = c; qw = w
        var sx = UInt16(max(-32767, min(32767, Int(qx * Float32(32767.0)))) & 0xFFFF)
        var sy = UInt16(max(-32767, min(32767, Int(qy * Float32(32767.0)))) & 0xFFFF)
        var sz = UInt16(max(-32767, min(32767, Int(qz * Float32(32767.0)))) & 0xFFFF)
        var sw = UInt16(max(-32767, min(32767, Int(qw * Float32(32767.0)))) & 0xFFFF)
        data[o] = UInt8(sx & 0xFF); data[o + 1] = UInt8((sx >> 8) & 0xFF)
        data[o + 2] = UInt8(sy & 0xFF); data[o + 3] = UInt8((sy >> 8) & 0xFF)
        data[o + 4] = UInt8(sz & 0xFF); data[o + 5] = UInt8((sz >> 8) & 0xFF)
        data[o + 6] = UInt8(sw & 0xFF); data[o + 7] = UInt8((sw >> 8) & 0xFF)


def meshopt_decode_filter_exponential(mut data: List[UInt8], count: Int, stride: Int):
    """Apply meshopt `EXPONENTIAL` post-filter in-place on 4-byte-aligned float32 attributes."""
    if stride <= 0 or (stride % 4) != 0 or len(data) < count * stride:
        return
    var words = count * (stride // 4)
    for wi in range(words):
        var o = wi * 4
        var v = (
            UInt32(data[o])
            | (UInt32(data[o + 1]) << 8)
            | (UInt32(data[o + 2]) << 16)
            | (UInt32(data[o + 3]) << 24)
        )
        var exp_s = Int(bitcast[DType.int8](UInt8((v >> 24) & 0xFF)))
        var mant = Int(v & 0xFFFFFF)
        if (mant & 0x800000) != 0:
            mant -= 0x1000000
        var fval = Float32(mant)
        if exp_s > 0:
            var k = 0
            while k < exp_s and k < 64:
                fval *= Float32(2.0)
                k += 1
        elif exp_s < 0:
            var k = 0
            while k < -exp_s and k < 64:
                fval *= Float32(0.5)
                k += 1
        var fbits = bitcast[DType.uint32](fval)
        data[o] = UInt8(fbits & 0xFF)
        data[o + 1] = UInt8((fbits >> 8) & 0xFF)
        data[o + 2] = UInt8((fbits >> 16) & 0xFF)
        data[o + 3] = UInt8((fbits >> 24) & 0xFF)


def decode_meshopt_buffer_view(
    document: JsonDocument,
    view_index: Int,
    binary: List[UInt8],
    buf_offsets: List[Int] = List[Int](),
    buf_lengths: List[Int] = List[Int](),
) -> Tuple[Bool, List[UInt8]]:
    """Decode a glTF bufferView carrying `EXT_meshopt_compression` (or `KHR_meshopt_compression`)."""
    var views = document.object_get(document.root, "bufferViews")
    var view = document.at(views, view_index)
    if view < 0:
        return (False, List[UInt8]())
    var exts = document.object_get(view, "extensions")
    if exts < 0:
        return (False, List[UInt8]())
    var mext = document.object_get(exts, "EXT_meshopt_compression")
    if mext < 0:
        mext = document.object_get(exts, "KHR_meshopt_compression")
    if mext < 0:
        return (False, List[UInt8]())

    var m_buf = document.integer(document.object_get(mext, "buffer"), 0)
    var off = document.integer(document.object_get(mext, "byteOffset"), 0)
    var blen = document.integer(document.object_get(mext, "byteLength"), 0)
    var stride = document.integer(document.object_get(mext, "byteStride"), 0)
    var count = document.integer(document.object_get(mext, "count"), 0)
    var mode = document.text(document.object_get(mext, "mode"))
    var filt = document.text(document.object_get(mext, "filter"))
    if len(buf_offsets) > 0:
        if m_buf < 0 or m_buf >= len(buf_offsets) or buf_offsets[m_buf] < 0 or off < 0 or blen <= 0 or blen > buf_lengths[m_buf] or off > buf_lengths[m_buf] - blen or count <= 0:
            return (False, List[UInt8]())
        off = buf_offsets[m_buf] + off
        if off + blen > len(binary):
            return (False, List[UInt8]())
    else:
        if m_buf != 0 or off < 0 or blen <= 0 or off + blen > len(binary) or count <= 0:
            return (False, List[UInt8]())

    var slice = List[UInt8](capacity=blen)
    for i in range(blen):
        slice.append(binary[off + i])

    if mode == "ATTRIBUTES":
        var dec = meshopt_decode_vertex_buffer(slice, count, stride)
        if not dec[0]:
            return (False, List[UInt8]())
        var out = dec[1].copy()
        if filt == "OCTAHEDRAL":
            meshopt_decode_filter_octahedral(out, count, stride)
        elif filt == "QUATERNION":
            meshopt_decode_filter_quaternion(out, count, stride)
        elif filt == "EXPONENTIAL":
            meshopt_decode_filter_exponential(out, count, stride)
        return (True, out^)
    if mode == "TRIANGLES":
        var dec = meshopt_decode_index_buffer(slice, count)
        if not dec[0]:
            return (False, List[UInt8]())
        var isz = 2 if stride == 2 else 4
        var out = List[UInt8](capacity=count * isz)
        for i in range(count):
            var v = dec[1][i]
            out.append(UInt8(v & UInt32(0xFF)))
            out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
            if isz == 4:
                out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
                out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))
        return (True, out^)
    if mode == "INDICES":
        var dec = meshopt_decode_index_sequence(slice, count)
        if not dec[0]:
            return (False, List[UInt8]())
        var isz = 2 if stride == 2 else 4
        var out = List[UInt8](capacity=count * isz)
        for i in range(count):
            var v = dec[1][i]
            out.append(UInt8(v & UInt32(0xFF)))
            out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
            if isz == 4:
                out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
                out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))
        return (True, out^)
    return (False, List[UInt8]())


# ---------------------------------------------------------------------------
# glTF 2.0 Extended Scene Metadata (`KHR_materials_{transmission,ior,volume,unlit}`,
# `cameras[]`, and `KHR_lights_punctual`)
# ---------------------------------------------------------------------------

struct GltfMaterialExtension(Copyable, ImplicitlyCopyable, Movable):
    """Per-material glTF 2.0 KHR extensions (`transmission`, `ior`, `volume`, `unlit`)."""
    var material_index: Int
    var transmission_factor: Float32
    var ior: Float32
    var has_ior: Bool
    var volume_thickness: Float32
    var volume_attenuation_distance: Float32
    var volume_attenuation_color: Vec3
    var has_volume: Bool
    var unlit: Bool

    def __init__(
        out self,
        material_index: Int = 0,
        transmission_factor: Float32 = 0.0,
        ior: Float32 = 1.5,
        has_ior: Bool = False,
        volume_thickness: Float32 = 0.0,
        volume_attenuation_distance: Float32 = 0.0,
        volume_attenuation_color: Vec3 = Vec3(1.0, 1.0, 1.0),
        has_volume: Bool = False,
        unlit: Bool = False,
    ):
        self.material_index = material_index
        self.transmission_factor = transmission_factor
        self.ior = ior
        self.has_ior = has_ior
        self.volume_thickness = volume_thickness
        self.volume_attenuation_distance = volume_attenuation_distance
        self.volume_attenuation_color = volume_attenuation_color
        self.has_volume = has_volume
        self.unlit = unlit


struct GltfCamera(Copyable, Movable):
    """`glTF` 2.0 `cameras[]` entry (perspective or orthographic) with bound node index."""
    var name: String
    var node_index: Int
    var is_perspective: Bool
    var yfov: Float32
    var aspect_ratio: Float32
    var znear: Float32
    var zfar: Float32
    var xmag: Float32
    var ymag: Float32

    def __init__(
        out self,
        name: String = "Camera",
        node_index: Int = -1,
        is_perspective: Bool = True,
        yfov: Float32 = 0.7853982,
        aspect_ratio: Float32 = 1.7777778,
        znear: Float32 = 0.1,
        zfar: Float32 = 1000.0,
        xmag: Float32 = 1.0,
        ymag: Float32 = 1.0,
    ):
        self.name = name
        self.node_index = node_index
        self.is_perspective = is_perspective
        self.yfov = yfov
        self.aspect_ratio = aspect_ratio
        self.znear = znear
        self.zfar = zfar
        self.xmag = xmag
        self.ymag = ymag

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.node_index = copy.node_index
        self.is_perspective = copy.is_perspective
        self.yfov = copy.yfov
        self.aspect_ratio = copy.aspect_ratio
        self.znear = copy.znear
        self.zfar = copy.zfar
        self.xmag = copy.xmag
        self.ymag = copy.ymag


struct GltfPunctualLight(Copyable, Movable):
    """`glTF` 2.0 `KHR_lights_punctual` light (`directional`, `point`, or `spot`) with bound node index."""
    var name: String
    var node_index: Int
    var kind: String
    var color: Vec3
    var intensity: Float32
    var range: Float32
    var inner_cone_angle: Float32
    var outer_cone_angle: Float32

    def __init__(
        out self,
        name: String = "Light",
        node_index: Int = -1,
        kind: String = "point",
        color: Vec3 = Vec3(1.0, 1.0, 1.0),
        intensity: Float32 = 1.0,
        range: Float32 = 0.0,
        inner_cone_angle: Float32 = 0.0,
        outer_cone_angle: Float32 = 0.7853982,
    ):
        self.name = name
        self.node_index = node_index
        self.kind = kind
        self.color = color
        self.intensity = intensity
        self.range = range
        self.inner_cone_angle = inner_cone_angle
        self.outer_cone_angle = outer_cone_angle

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.node_index = copy.node_index
        self.kind = copy.kind
        self.color = copy.color
        self.intensity = copy.intensity
        self.range = copy.range
        self.inner_cone_angle = copy.inner_cone_angle
        self.outer_cone_angle = copy.outer_cone_angle


struct GltfSceneExtras(Copyable, Movable):
    """Structured round-trip container for glTF 2.0 cameras, punctual lights, material variants,
    and extended PBR materials."""
    var materials: List[GltfMaterialExtension]
    var cameras: List[GltfCamera]
    var lights: List[GltfPunctualLight]
    var variants: List[String]

    def __init__(out self):
        self.materials = List[GltfMaterialExtension]()
        self.cameras = List[GltfCamera]()
        self.lights = List[GltfPunctualLight]()
        self.variants = List[String]()

    def __init__(out self, *, copy: Self):
        self.materials = copy.materials.copy()
        self.cameras = copy.cameras.copy()
        self.lights = copy.lights.copy()
        self.variants = copy.variants.copy()

    def find_material_ext(self, mat_idx: Int) -> Int:
        for i in range(len(self.materials)):
            if self.materials[i].material_index == mat_idx:
                return i
        return -1


def _apply_gltf_scene_extras_to_model(
    mut model: NativeModel,
    extras: GltfSceneExtras,
    doc: JsonDocument,
):
    """Promotes single-pass glTF cameras, punctual lights, and material variants directly onto
    first-class `NativeModel.cameras` / `NativeModel.lights` / `NativeModel.material_variants` (#064),
    while preserving legacy `display_name` annotations on unlabeled camera/light nodes for compatibility."""
    model.cameras.clear()
    for ci in range(len(extras.cameras)):
        ref c = extras.cameras[ci]
        model.cameras.append(
            NativeCamera(
                name=c.name,
                node_index=c.node_index,
                is_perspective=c.is_perspective,
                yfov=c.yfov,
                aspect_ratio=c.aspect_ratio,
                znear=c.znear,
                zfar=c.zfar,
                xmag=c.xmag,
                ymag=c.ymag,
            )
        )
        var ni = c.node_index
        if ni >= 0 and ni < len(model.nodes) and model.nodes[ni].display_name.byte_length() == 0:
            model.nodes[ni].display_name = "gltf:camera:" + c.name
    model.lights.clear()
    for li in range(len(extras.lights)):
        ref l = extras.lights[li]
        model.lights.append(
            NativeLight(
                name=l.name,
                node_index=l.node_index,
                kind=l.kind,
                color=l.color,
                intensity=l.intensity,
                range=l.range,
                inner_cone_angle=l.inner_cone_angle,
                outer_cone_angle=l.outer_cone_angle,
            )
        )
        var ni = l.node_index
        if ni >= 0 and ni < len(model.nodes) and model.nodes[ni].display_name.byte_length() == 0:
            model.nodes[ni].display_name = "gltf:light:" + l.kind + ":" + l.name
    model.material_variants = extras.variants.copy()
    _ = doc.valid


def extract_gltf_scene_extras_from_doc(doc: JsonDocument) -> GltfSceneExtras:
    """Single-pass extraction of `KHR_materials_{transmission,ior,volume,unlit}`, `KHR_materials_variants`,
    `cameras[]`, and `KHR_lights_punctual` from an already-parsed glTF `JsonDocument`."""
    var out = GltfSceneExtras()
    if not doc.valid or doc.root < 0:
        return out^

    # 1. Materials extensions
    var mats = doc.object_get(doc.root, "materials")
    for mi in range(doc.array_size(mats)):
        var mnode = doc.at(mats, mi)
        var exts = doc.object_get(mnode, "extensions")
        if exts < 0:
            continue
        var tr_ext = doc.object_get(exts, "KHR_materials_transmission")
        var ior_ext = doc.object_get(exts, "KHR_materials_ior")
        var vol_ext = doc.object_get(exts, "KHR_materials_volume")
        var unlit_ext = doc.object_get(exts, "KHR_materials_unlit")
        if tr_ext < 0 and ior_ext < 0 and vol_ext < 0 and unlit_ext < 0:
            continue
        var mext = GltfMaterialExtension(material_index=mi)
        if tr_ext >= 0:
            mext.transmission_factor = _clamp_f32_range(
                doc.number(doc.object_get(tr_ext, "transmissionFactor"), 0.0),
                Float32(0.0),
                Float32(1.0),
                Float32(0.0),
            )
        if ior_ext >= 0:
            mext.has_ior = True
            mext.ior = _clamp_f32_range(
                doc.number(doc.object_get(ior_ext, "ior"), 1.5),
                Float32(1.0),
                Float32(5.0),
                Float32(1.5),
            )
        if vol_ext >= 0:
            mext.has_volume = True
            mext.volume_thickness = max(
                Float32(0.0), Float32(doc.number(doc.object_get(vol_ext, "thicknessFactor"), 0.0))
            )
            mext.volume_attenuation_distance = max(
                Float32(0.0), Float32(doc.number(doc.object_get(vol_ext, "attenuationDistance"), 0.0))
            )
            var ac = doc.object_get(vol_ext, "attenuationColor")
            if doc.array_size(ac) == 3:
                mext.volume_attenuation_color = Vec3(
                    _clamp_f32_range(doc.number(doc.at(ac, 0), 1.0), Float32(0.0), Float32(1.0), Float32(1.0)),
                    _clamp_f32_range(doc.number(doc.at(ac, 1), 1.0), Float32(0.0), Float32(1.0), Float32(1.0)),
                    _clamp_f32_range(doc.number(doc.at(ac, 2), 1.0), Float32(0.0), Float32(1.0), Float32(1.0)),
                )
        if unlit_ext >= 0:
            mext.unlit = True
        out.materials.append(mext)

    # 2. Cameras[]
    var cams = doc.object_get(doc.root, "cameras")
    for ci in range(doc.array_size(cams)):
        var cnode = doc.at(cams, ci)
        var cname = doc.text(doc.object_get(cnode, "name"), "Camera_" + String(ci))
        var ctype = doc.text(doc.object_get(cnode, "type"), "perspective")
        var cam = GltfCamera(name=cname, is_perspective=(ctype != "orthographic"))
        if cam.is_perspective:
            var p = doc.object_get(cnode, "perspective")
            if p >= 0:
                cam.yfov = Float32(doc.number(doc.object_get(p, "yfov"), 0.7853982))
                cam.aspect_ratio = Float32(doc.number(doc.object_get(p, "aspectRatio"), 0.0))
                cam.znear = Float32(doc.number(doc.object_get(p, "znear"), 0.1))
                cam.zfar = Float32(doc.number(doc.object_get(p, "zfar"), 0.0))
        else:
            var o = doc.object_get(cnode, "orthographic")
            if o >= 0:
                cam.xmag = Float32(doc.number(doc.object_get(o, "xmag"), 1.0))
                cam.ymag = Float32(doc.number(doc.object_get(o, "ymag"), 1.0))
                cam.znear = Float32(doc.number(doc.object_get(o, "znear"), 0.1))
                cam.zfar = Float32(doc.number(doc.object_get(o, "zfar"), 100.0))
        out.cameras.append(cam^)

    # 3. KHR_lights_punctual & KHR_materials_variants
    var root_exts = doc.object_get(doc.root, "extensions")
    if root_exts >= 0:
        var lp_ext = doc.object_get(root_exts, "KHR_lights_punctual")
        if lp_ext >= 0:
            var lights = doc.object_get(lp_ext, "lights")
            for li in range(doc.array_size(lights)):
                var lnode = doc.at(lights, li)
                var lname = doc.text(doc.object_get(lnode, "name"), "Light_" + String(li))
                var lkind = doc.text(doc.object_get(lnode, "type"), "point")
                var l = GltfPunctualLight(name=lname, kind=lkind)
                var lcol = doc.object_get(lnode, "color")
                if doc.array_size(lcol) == 3:
                    l.color = Vec3(
                        Float32(doc.number(doc.at(lcol, 0), 1.0)),
                        Float32(doc.number(doc.at(lcol, 1), 1.0)),
                        Float32(doc.number(doc.at(lcol, 2), 1.0)),
                    )
                l.intensity = Float32(doc.number(doc.object_get(lnode, "intensity"), 1.0))
                l.range = Float32(doc.number(doc.object_get(lnode, "range"), 0.0))
                var spot = doc.object_get(lnode, "spot")
                if spot >= 0:
                    l.inner_cone_angle = Float32(doc.number(doc.object_get(spot, "innerConeAngle"), 0.0))
                    l.outer_cone_angle = Float32(doc.number(doc.object_get(spot, "outerConeAngle"), 0.7853982))
                out.lights.append(l^)
        var mv_ext = doc.object_get(root_exts, "KHR_materials_variants")
        if mv_ext >= 0:
            var vars = doc.object_get(mv_ext, "variants")
            for vi in range(doc.array_size(vars)):
                var vname = doc.text(doc.object_get(doc.at(vars, vi), "name"), "Variant_" + String(vi))
                out.variants.append(vname^)

    # 4. Bind node indices for cameras & punctual lights
    var nodes = doc.object_get(doc.root, "nodes")
    for ni in range(doc.array_size(nodes)):
        var nnode = doc.at(nodes, ni)
        var cam_idx = doc.integer(doc.object_get(nnode, "camera"), -1)
        if cam_idx >= 0 and cam_idx < len(out.cameras):
            out.cameras[cam_idx].node_index = ni
        var nexts = doc.object_get(nnode, "extensions")
        if nexts >= 0:
            var nlp = doc.object_get(nexts, "KHR_lights_punctual")
            if nlp >= 0:
                var lidx = doc.integer(doc.object_get(nlp, "light"), -1)
                if lidx >= 0 and lidx < len(out.lights):
                    out.lights[lidx].node_index = ni

    return out^


def parse_gltf_scene_extras(file: List[UInt8]) -> GltfSceneExtras:
    """Extracts `KHR_materials_{transmission,ior,volume,unlit}`, `KHR_materials_variants`,
    `cameras[]`, and `KHR_lights_punctual` from a GLB 2.0 binary."""
    if len(file) < 20:
        return GltfSceneExtras()
    var magic = (
        UInt32(file[0])
        | (UInt32(file[1]) << 8)
        | (UInt32(file[2]) << 16)
        | (UInt32(file[3]) << 24)
    )
    if magic != 0x46546C67:
        return GltfSceneExtras()
    var json_len = Int(
        UInt32(file[12])
        | (UInt32(file[13]) << 8)
        | (UInt32(file[14]) << 16)
        | (UInt32(file[15]) << 24)
    )
    var chunk_type = (
        UInt32(file[16])
        | (UInt32(file[17]) << 8)
        | (UInt32(file[18]) << 16)
        | (UInt32(file[19]) << 24)
    )
    if chunk_type != 0x4E4F534A or json_len <= 0 or 20 + json_len > len(file):
        return GltfSceneExtras()
    var json_bytes = List[UInt8](capacity=json_len)
    for i in range(json_len):
        json_bytes.append(file[20 + i])
    var doc = parse_json(json_bytes)
    return extract_gltf_scene_extras_from_doc(doc)


def parse_native_glb_with_extras(
    file: List[UInt8], source_path: String = ""
) -> Tuple[NativeModel, GltfSceneExtras]:
    """Single-pass GLB 2.0 parser returning `(NativeModel, GltfSceneExtras)` with zero JSON re-parsing (#064)."""
    var has_rtc = False
    var rtc_x = 0.0
    var rtc_y = 0.0
    var rtc_z = 0.0
    var extras = GltfSceneExtras()
    var model = _parse_native_glb_impl(file, source_path, has_rtc, rtc_x, rtc_y, rtc_z, extras)
    return (model^, extras^)
