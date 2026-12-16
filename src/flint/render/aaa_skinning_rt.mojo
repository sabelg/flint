"""Phase 3 (`V18`): GPU Compute 4-Bone Dual-Quaternion Skinning, Exact 3D Skeletal
Motion Vectors & In-Place Hardware `BLAS` Refit (`aaa_skinning_rt.mojo`).

Implements:
  1. Volume-preserving Kavan **Dual-Quaternion (`DualQuat`)** bone conversion (`from_quat_trans`,
     `from_mat4`) & CPU reference evaluator (`skin_vertex_dq_cpu`) eliminating 180° candy-wrapper
     joint collapse via hemisphere antipodality sign alignment.
  2. GPU Compute Skinning Kernel (`aaa_dq_skinning_shader` authored in `ShaderDsl`) deforming
     `48`-byte bind-pose `(pos, normal, tangent)` directly into `BIND_AAA_VERTICES` (`BDA` buffer
     shared by `VisBuffer` AND `VK_KHR_acceleration_structure` `BLAS`!) while simultaneously writing
     previous-frame deformed positions for exact 3D `FlintTSR v2` skeletal motion vectors.
"""
from std.math import abs, max, min, sqrt
from std.memory import bitcast
from flint.assets.meshlet import GeomFreeList
from flint.core.math import Vec3
from flint.core.transform import Mat4, Quat
from flint.render.spirv import MODEL_GL_COMPUTE
from flint.render.shader_dsl import (
    GpuF32,
    GpuU32,
    GpuVec3,
    ShaderDsl,
    cross,
    dot,
    fma_f,
    max_f,
    rsqrt_f,
    select_f,
    select_u,
    select_vec3,
)

comptime AAA_MAX_SKIN_BONES: Int = 2048
comptime AAA_SKIN_CUR_BONES_BASE: Int = 0                                      # 2048 * 8 = 16,384 floats
comptime AAA_SKIN_PREV_BONES_BASE: Int = AAA_MAX_SKIN_BONES * 8                # 16,384 (2048 * 8 = 16,384 floats)
comptime AAA_SKIN_BIND_VERTS_BASE: Int = AAA_MAX_SKIN_BONES * 16               # 32,768: 16 words/vtx ([0..11]=bind, [12]=j4_u8, [13..15]=w0..w2)
comptime AAA_SKIN_BIND_STRIDE_WORDS: Int = 16
comptime AAA_SKIN_MAX_VERTS: Int = 98304
comptime AAA_SKIN_PREV_POS_BASE: Int = AAA_SKIN_BIND_VERTS_BASE + AAA_SKIN_MAX_VERTS * AAA_SKIN_BIND_STRIDE_WORDS  # 1,605,632
comptime AAA_SKIN_CUR_SMEAR_BASE: Int = AAA_SKIN_PREV_POS_BASE + AAA_SKIN_MAX_VERTS * 3                            # 1,900,544 (2048 * 8 floats)
comptime AAA_SKIN_PREV_SMEAR_BASE: Int = AAA_SKIN_CUR_SMEAR_BASE + AAA_MAX_SKIN_BONES * 8                          # 1,916,928 (2048 * 8 floats)
comptime AAA_SKIN_MAX_MORPH_SLOTS: Int = 256
comptime AAA_SKIN_MAX_MORPH_DELTAS: Int = 262144                                                                   # 6 floats (dx,dy,dz,dnx,dny,dnz) per (morph, vtx)
comptime AAA_SKIN_CUR_MORPH_WEIGHTS_BASE: Int = AAA_SKIN_PREV_SMEAR_BASE + AAA_MAX_SKIN_BONES * 8                  # 1,933,312
comptime AAA_SKIN_PREV_MORPH_WEIGHTS_BASE: Int = AAA_SKIN_CUR_MORPH_WEIGHTS_BASE + AAA_SKIN_MAX_MORPH_SLOTS        # 1,933,568
comptime AAA_SKIN_MORPH_DELTAS_BASE: Int = AAA_SKIN_PREV_MORPH_WEIGHTS_BASE + AAA_SKIN_MAX_MORPH_SLOTS             # 1,933,824
comptime AAA_SKIN_COR_CENTERS_BASE: Int = AAA_SKIN_MORPH_DELTAS_BASE + AAA_SKIN_MAX_MORPH_DELTAS * 6               # 3,506,688 (3 floats/vtx CoR pivot)
comptime AAA_SKIN_EXTRA4_BASE: Int = AAA_SKIN_COR_CENTERS_BASE + AAA_SKIN_MAX_VERTS * 3                            # 3,801,600 (6 words/vtx: j45_u16, j67_u16, w4..w7)
comptime AAA_SKIN_WIDE_J03_BASE: Int = AAA_SKIN_EXTRA4_BASE + AAA_SKIN_MAX_VERTS * 6                               # 4,391,424 (2 words/vtx: j01_u16, j23_u16)
comptime AAA_SKIN_BUFFER_WORDS: Int = AAA_SKIN_WIDE_J03_BASE + AAA_SKIN_MAX_VERTS * 2                              # 4,588,032 (~17.50 MiB)

# v28 Scalable Skinning Arena defaults (`FlintAaaVulkanRenderer` configurable capacity)
comptime AAA_SKIN_DEFAULT_MAX_VERTS: Int = 262144
comptime AAA_SKIN_DEFAULT_MAX_BONES: Int = 4096
# `BIND_AAA_GLOBALS[3558]` carries the active dynamic `skin_layout.prev_pos_base` word offset (0 -> legacy `AAA_SKIN_PREV_POS_BASE`)
comptime AAA_GLOBALS_SKIN_PREV_POS_BASE_WORD: Int = 3558

# GPU compute skinning mode in Push[10] (0 = DQS default so zero-initialized push constants preserve existing DQS dispatches)
comptime AAA_GPU_SKIN_MODE_DQS: UInt32 = 0
comptime AAA_GPU_SKIN_MODE_LBS: UInt32 = 1
comptime AAA_GPU_SKIN_MODE_COR: UInt32 = 2
# Legacy 4xUInt8 packed joint word in bind_verts[12] holds joints 0..255; rigs with >256 joints use wide UInt16 joint paths (`AAA_SKIN_WIDE_J03_BASE`).
comptime AAA_SKIN_MAX_PACKED_U8_JOINTS: Int = 256
comptime AAA_SKIN_MAX_INFLUENCES: Int = 8
comptime AAA_SKIN_MORPH_DELTA_STRIDE_6: Int = 6
comptime AAA_SKIN_MORPH_DELTA_STRIDE_9: Int = 9


struct SkinningArenaLayout(Copyable, ImplicitlyCopyable, Movable):
    """Parameterized `BIND_AAA_SKINNING` word layout supporting configurable vertex & bone capacities."""
    var max_verts: Int
    var max_bones: Int
    var max_morph_slots: Int
    var max_morph_deltas: Int
    var cur_bones_base: Int
    var prev_bones_base: Int
    var bind_verts_base: Int
    var prev_pos_base: Int
    var cur_smear_base: Int
    var prev_smear_base: Int
    var cur_morph_weights_base: Int
    var prev_morph_weights_base: Int
    var morph_deltas_base: Int
    var cor_centers_base: Int
    var extra4_base: Int
    var wide_j03_base: Int
    var total_words: Int

    def __init__(
        out self,
        max_verts: Int = AAA_SKIN_DEFAULT_MAX_VERTS,
        max_bones: Int = AAA_SKIN_DEFAULT_MAX_BONES,
        max_morph_slots: Int = AAA_SKIN_MAX_MORPH_SLOTS,
        max_morph_deltas: Int = AAA_SKIN_MAX_MORPH_DELTAS,
    ):
        var mv = max(1024, min(33_554_432, max_verts))
        var mb = max(64, min(65536, max_bones))
        var mms = max(16, max_morph_slots)
        var mmd = max(1024, max_morph_deltas)
        self.max_verts = mv
        self.max_bones = mb
        self.max_morph_slots = mms
        self.max_morph_deltas = mmd
        self.cur_bones_base = 0
        self.prev_bones_base = mb * 8
        self.bind_verts_base = mb * 16
        self.prev_pos_base = self.bind_verts_base + mv * AAA_SKIN_BIND_STRIDE_WORDS
        self.cur_smear_base = self.prev_pos_base + mv * 3
        self.prev_smear_base = self.cur_smear_base + mb * 8
        self.cur_morph_weights_base = self.prev_smear_base + mb * 8
        self.prev_morph_weights_base = self.cur_morph_weights_base + mms
        self.morph_deltas_base = self.prev_morph_weights_base + mms
        self.cor_centers_base = self.morph_deltas_base + mmd * 6
        self.extra4_base = self.cor_centers_base + mv * 3
        self.wide_j03_base = self.extra4_base + mv * 6
        self.total_words = self.wide_j03_base + mv * 2

    @staticmethod
    def legacy() -> Self:
        return Self(AAA_SKIN_MAX_VERTS, AAA_MAX_SKIN_BONES, AAA_SKIN_MAX_MORPH_SLOTS, AAA_SKIN_MAX_MORPH_DELTAS)


struct FlintAaaSkinningArena(Copyable, Movable):
    """Tracks disjoint GPU bone-palette, bind-vertex & morph-target sub-allocations with configurable
    capacity (e.g. `262,144` verts / `4,096` bones via `.scaled()`) and explicit `skin_alloc_overflows` telemetry."""
    var max_verts: Int
    var max_bones: Int
    var max_morph_slots: Int
    var max_morph_deltas: Int
    var bone_cursor: Int
    var vertex_cursor: Int
    var morph_weight_cursor: Int
    var morph_delta_cursor: Int
    var free_bones: GeomFreeList  # in bone slots
    var free_vertices: GeomFreeList  # in bind-vertex slots
    var free_morph_weights: GeomFreeList  # in morph slots
    var free_morph_deltas: GeomFreeList  # in (morph, vertex) delta slots
    var failed_allocations: Int  # requests that did not fit (clamped or refused)
    var skin_alloc_overflows: Int  # telemetry counter incremented on every vertex/bone/morph overflow

    def __init__(
        out self,
        max_verts: Int = AAA_SKIN_MAX_VERTS,
        max_bones: Int = AAA_MAX_SKIN_BONES,
        max_morph_slots: Int = AAA_SKIN_MAX_MORPH_SLOTS,
        max_morph_deltas: Int = AAA_SKIN_MAX_MORPH_DELTAS,
    ):
        self.max_verts = max(1024, min(33_554_432, max_verts))
        self.max_bones = max(64, min(65536, max_bones))
        self.max_morph_slots = max(16, max_morph_slots)
        self.max_morph_deltas = max(1024, max_morph_deltas)
        self.bone_cursor = 0
        self.vertex_cursor = 0
        self.morph_weight_cursor = 0
        self.morph_delta_cursor = 0
        self.free_bones = GeomFreeList()
        self.free_vertices = GeomFreeList()
        self.free_morph_weights = GeomFreeList()
        self.free_morph_deltas = GeomFreeList()
        self.failed_allocations = 0
        self.skin_alloc_overflows = 0

    @staticmethod
    def scaled(
        max_verts: Int = AAA_SKIN_DEFAULT_MAX_VERTS,
        max_bones: Int = AAA_SKIN_DEFAULT_MAX_BONES,
    ) -> Self:
        return Self(max_verts, max_bones, AAA_SKIN_MAX_MORPH_SLOTS, AAA_SKIN_MAX_MORPH_DELTAS)

    def configure_capacity(mut self, max_verts: Int, max_bones: Int):
        self.max_verts = max(max(1024, self.vertex_cursor), min(33_554_432, max_verts))
        self.max_bones = max(max(64, self.bone_cursor), min(65536, max_bones))

    def layout(self) -> SkinningArenaLayout:
        return SkinningArenaLayout(self.max_verts, self.max_bones, self.max_morph_slots, self.max_morph_deltas)

    def reset(mut self):
        self.bone_cursor = 0
        self.vertex_cursor = 0
        self.morph_weight_cursor = 0
        self.morph_delta_cursor = 0
        self.free_bones = GeomFreeList()
        self.free_vertices = GeomFreeList()
        self.free_morph_weights = GeomFreeList()
        self.free_morph_deltas = GeomFreeList()

    def vertices_in_use(self) -> Int:
        return self.vertex_cursor - self.free_vertices.total()

    def bones_in_use(self) -> Int:
        return self.bone_cursor - self.free_bones.total()

    def free_vertices_range(mut self, first_slot: Int, count: Int):
        if count <= 0 or first_slot < 0:
            return
        self.free_vertices.free(first_slot, count)
        self.vertex_cursor = self.free_vertices.trim_tail(self.vertex_cursor)

    def free_bone_palette(mut self, bone_palette_offset: Int, bone_count: Int):
        """Frees the bone slots a palette (word offset `slot * 8`) used."""
        var eff = max(1, min(self.max_bones, bone_count))
        var slot = bone_palette_offset // 8
        if slot < 0:
            return
        eff = min(eff, max(0, self.max_bones - slot))
        self.free_bones.free(slot, eff)
        self.bone_cursor = self.free_bones.trim_tail(self.bone_cursor)

    def free_morph_targets(mut self, first_weight: Int, first_delta: Int, morph_count: Int, vertex_count: Int):
        if morph_count <= 0:
            return
        self.free_morph_weights.free(first_weight, morph_count)
        self.morph_weight_cursor = self.free_morph_weights.trim_tail(self.morph_weight_cursor)
        if vertex_count > 0:
            self.free_morph_deltas.free(first_delta, morph_count * vertex_count)
            self.morph_delta_cursor = self.free_morph_deltas.trim_tail(self.morph_delta_cursor)

    def alloc_bone_palette(mut self, bone_count: Int = 64, explicit_word_offset: Int = -1) -> Int:
        """Reserve a complete disjoint palette, or report exhaustion without overlapping a live one."""
        var count = max(1, bone_count)
        var slot = self.bone_cursor
        if explicit_word_offset >= 0:
            slot = explicit_word_offset // 8
            if explicit_word_offset % 8 != 0 or slot < self.bone_cursor:
                self.failed_allocations += 1
                self.skin_alloc_overflows += 1
                return -1
        else:
            var reused = self.free_bones.alloc(count)
            if reused >= 0:
                return reused * 8
        if count > self.max_bones - slot:
            self.failed_allocations += 1
            self.skin_alloc_overflows += 1
            return -1
        self.bone_cursor = slot + count
        return slot * 8

    def alloc_vertices(mut self, vertex_count: Int) -> Tuple[Int, Int]:
        """Reuse or reserve a complete mesh. Zero vertices signals failure and increments `skin_alloc_overflows`."""
        if vertex_count <= 0:
            return (self.vertex_cursor, 0)
        var reused = self.free_vertices.alloc(vertex_count)
        if reused >= 0:
            return (reused, vertex_count)
        var slot = self.vertex_cursor
        if vertex_count > self.max_verts - slot:
            self.failed_allocations += 1
            self.skin_alloc_overflows += 1
            return (slot, 0)
        self.vertex_cursor += vertex_count
        return (slot, vertex_count)

    def alloc_morph_targets(mut self, morph_count: Int, vertex_count: Int) -> Tuple[Int, Int, Int]:
        """Allocates `(first_weight_slot, first_delta_slot, effective_morph_count)` clamped within
        `max_morph_slots` and `max_morph_deltas`, recording overflow telemetry if clamped."""
        var first_w = self.morph_weight_cursor
        var first_d = self.morph_delta_cursor
        if morph_count <= 0 or vertex_count <= 0:
            return (first_w, first_d, 0)
        var rw = self.free_morph_weights.alloc(morph_count)
        if rw >= 0:
            var rd = self.free_morph_deltas.alloc(morph_count * vertex_count)
            if rd >= 0:
                return (rw, rd, morph_count)
            self.free_morph_weights.free(rw, morph_count)
        var avail_w = max(0, self.max_morph_slots - first_w)
        var avail_d_morphs = max(0, (self.max_morph_deltas - first_d) // vertex_count)
        var eff_m = max(0, min(morph_count, min(avail_w, avail_d_morphs)))
        if eff_m < morph_count:
            self.failed_allocations += 1
            self.skin_alloc_overflows += 1
        self.morph_weight_cursor += eff_m
        self.morph_delta_cursor += eff_m * vertex_count
        return (first_w, first_d, eff_m)


@fieldwise_init
struct DualQuat(Copyable, ImplicitlyCopyable, Movable):
    """Scale-aware Kavan Dual Quaternion `s * (q_real + eps * q_dual)` (`s = ||q_real||`, `1.0` for rigid unit rigs)."""
    var rx: Float32
    var ry: Float32
    var rz: Float32
    var rw: Float32
    var dx: Float32
    var dy: Float32
    var dz: Float32
    var dw: Float32

    def __init__(out self):
        self.rx = 0.0; self.ry = 0.0; self.rz = 0.0; self.rw = 1.0
        self.dx = 0.0; self.dy = 0.0; self.dz = 0.0; self.dw = 0.0

    @staticmethod
    def from_quat_trans(rot: Quat, trans: Vec3, scale: Float32 = 1.0) -> Self:
        var q = rot.normalized()
        var tx = trans.x; var ty = trans.y; var tz = trans.z
        var s_eff = Float32(1.0) if abs(scale - Float32(1.0)) < Float32(1e-6) else max(Float32(1e-6), scale)
        # q_dual = 0.5 * (tx, ty, tz, 0) * (qx, qy, qz, qw), scaled by s_eff so q_dual / ||q_real|| stays exact
        var dex = Float32(0.5) * (tx * q.w + ty * q.z - tz * q.y) * s_eff
        var dey = Float32(0.5) * (-tx * q.z + ty * q.w + tz * q.x) * s_eff
        var dez = Float32(0.5) * (tx * q.y - ty * q.x + tz * q.w) * s_eff
        var dew = Float32(0.5) * (-tx * q.x - ty * q.y - tz * q.z) * s_eff
        return Self(q.x * s_eff, q.y * s_eff, q.z * s_eff, q.w * s_eff, dex, dey, dez, dew)

    @staticmethod
    def from_quat_trans_scale(rot: Quat, trans: Vec3, scale: Float32) -> Self:
        return Self.from_quat_trans(rot, trans, scale)

    @staticmethod
    def from_mat4(m: Mat4) -> Self:
        """Extracts orthonormal rotation quaternion + uniform scale + translation from a column-major `Mat4`."""
        var raw_c0 = Vec3(m.values[0], m.values[1], m.values[2])
        var raw_c1 = Vec3(m.values[4], m.values[5], m.values[6])
        var raw_c2 = Vec3(m.values[8], m.values[9], m.values[10])
        var sx = raw_c0.length()
        var sy = raw_c1.length()
        var sz = raw_c2.length()
        var uni_s = max(Float32(1e-6), sx * sy * sz) ** Float32(1.0 / 3.0)
        if abs(uni_s - Float32(1.0)) < Float32(1e-5):
            uni_s = Float32(1.0)

        var c0 = raw_c0.normalized() if sx > Float32(1e-8) else Vec3(1.0, 0.0, 0.0)
        var c1 = raw_c1.normalized() if sy > Float32(1e-8) else Vec3(0.0, 1.0, 0.0)
        var c2 = c0.cross(c1).normalized()
        c1 = c2.cross(c0).normalized()

        var m00 = c0.x; var m10 = c0.y; var m20 = c0.z
        var m01 = c1.x; var m11 = c1.y; var m21 = c1.z
        var m02 = c2.x; var m12 = c2.y; var m22 = c2.z

        var tr = m00 + m11 + m22
        var q: Quat
        if tr > Float32(0.0):
            var s = sqrt(tr + Float32(1.0)) * Float32(2.0)
            q = Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, Float32(0.25) * s)
        elif m00 > m11 and m00 > m22:
            var s = sqrt(Float32(1.0) + m00 - m11 - m22) * Float32(2.0)
            q = Quat(Float32(0.25) * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
        elif m11 > m22:
            var s = sqrt(Float32(1.0) + m11 - m00 - m22) * Float32(2.0)
            q = Quat((m01 + m10) / s, Float32(0.25) * s, (m12 + m21) / s, (m02 - m20) / s)
        else:
            var s = sqrt(Float32(1.0) + m22 - m00 - m11) * Float32(2.0)
            q = Quat((m02 + m20) / s, (m12 + m21) / s, Float32(0.25) * s, (m10 - m01) / s)

        return Self.from_quat_trans(q, Vec3(m.values[12], m.values[13], m.values[14]), uni_s)

    def uniform_scale(self) -> Float32:
        var r_vec = Vec3(self.rx, self.ry, self.rz)
        return sqrt(max(Float32(1e-12), r_vec.length_squared() + self.rw * self.rw))

    def transform_point(self, p: Vec3) -> Vec3:
        var r_vec = Vec3(self.rx, self.ry, self.rz)
        var d_vec = Vec3(self.dx, self.dy, self.dz)
        var len2 = max(Float32(1e-12), r_vec.length_squared() + self.rw * self.rw)
        var inv_len = Float32(1.0) / sqrt(len2)
        var s_len = len2 * inv_len
        var rv = r_vec * inv_len
        var rw = self.rw * inv_len
        var dv = d_vec * inv_len
        var dw = self.dw * inv_len
        var sp = p * s_len
        var rot_p = sp + rv.cross(rv.cross(sp) + sp * rw) * Float32(2.0)
        var trans = (dv * rw - rv * dw + rv.cross(dv)) * Float32(2.0)
        return rot_p + trans

    def transform_dir(self, dir_v: Vec3) -> Vec3:
        var r_vec = Vec3(self.rx, self.ry, self.rz)
        var inv_len = Float32(1.0) / sqrt(max(Float32(1e-12), r_vec.length_squared() + self.rw * self.rw))
        var rv = r_vec * inv_len
        var rw = self.rw * inv_len
        return (dir_v + rv.cross(rv.cross(dir_v) + dir_v * rw) * Float32(2.0)).normalized()

    def write_words(self, mut out: List[UInt32], offset_words: Int):
        out[offset_words + 0] = bitcast[DType.uint32](self.rx)
        out[offset_words + 1] = bitcast[DType.uint32](self.ry)
        out[offset_words + 2] = bitcast[DType.uint32](self.rz)
        out[offset_words + 3] = bitcast[DType.uint32](self.rw)
        out[offset_words + 4] = bitcast[DType.uint32](self.dx)
        out[offset_words + 5] = bitcast[DType.uint32](self.dy)
        out[offset_words + 6] = bitcast[DType.uint32](self.dz)
        out[offset_words + 7] = bitcast[DType.uint32](self.dw)


def normalize_and_sort_skin_weights_4_wide(
    j0: Int,
    j1: Int,
    j2: Int,
    j3: Int,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
) -> Tuple[Int, Int, Int, Int, Float32, Float32, Float32, Float32]:
    """Coalesces duplicate joints across the full non-negative integer range (no 255-joint uint8 wrap),
    sorts `(joint, weight)` in descending weight order (`w0 >= w1 >= w2 >= w3` so `j0` is the dominant
    hemisphere pivot), normalizes weights to sum to `1.0`, and points zero-weight slots at `j0`."""
    var in_j = [max(0, j0), max(0, j1), max(0, j2), max(0, j3)]
    var in_w = [max(Float32(0.0), w0), max(Float32(0.0), w1), max(Float32(0.0), w2), max(Float32(0.0), w3)]

    var cj = [0, 0, 0, 0]
    var cw = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
    var n_act = 0
    for i in range(4):
        if in_w[i] <= Float32(0.0):
            continue
        var merged = False
        for m in range(n_act):
            if cj[m] == in_j[i]:
                cw[m] += in_w[i]
                merged = True
                break
        if not merged:
            cj[n_act] = in_j[i]
            cw[n_act] = in_w[i]
            n_act += 1

    # Insertion sort descending by weight
    for a in range(1, n_act):
        var kj = cj[a]
        var kw = cw[a]
        var b = a - 1
        while b >= 0 and cw[b] < kw:
            cj[b + 1] = cj[b]
            cw[b + 1] = cw[b]
            b -= 1
        cj[b + 1] = kj
        cw[b + 1] = kw

    var sum_w = cw[0] + cw[1] + cw[2] + cw[3]
    if sum_w <= Float32(1e-6):
        return (0, 0, 0, 0, Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0))

    var inv_s = Float32(1.0) / sum_w
    var nw0 = cw[0] * inv_s
    var nw1 = cw[1] * inv_s
    var nw2 = cw[2] * inv_s
    var nw3 = cw[3] * inv_s
    if n_act < 4:
        nw3 = Float32(0.0)
        if n_act == 1:
            nw0 = Float32(1.0); nw1 = Float32(0.0); nw2 = Float32(0.0)
        elif n_act == 2:
            nw2 = Float32(0.0)
            nw0 = max(Float32(0.0), Float32(1.0) - nw1)
        else:
            nw0 = max(Float32(0.0), Float32(1.0) - (nw1 + nw2))

    # Point zero-weight slots at dominant `cj[0]` so unused lanes never touch root bone `0`
    var dom_j = cj[0]
    for z in range(n_act, 4):
        cj[z] = dom_j

    return (cj[0], cj[1], cj[2], cj[3], nw0, nw1, nw2, nw3)


def pack_skin_joints_u16(j0: Int, j1: Int, j2: Int, j3: Int) -> Tuple[UInt32, UInt32]:
    """Packs 4 16-bit joint indices (`0..65535`) into two `UInt32` words for `Push[11]` wide-joint GPU skinning."""
    var p01 = UInt32(max(0, min(65535, j0))) | (UInt32(max(0, min(65535, j1))) << UInt32(16))
    var p23 = UInt32(max(0, min(65535, j2))) | (UInt32(max(0, min(65535, j3))) << UInt32(16))
    return (p01, p23)


def normalize_and_sort_skin_weights_4(
    j0: Int,
    j1: Int,
    j2: Int,
    j3: Int,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
) -> Tuple[UInt32, Float32, Float32, Float32, Float32]:
    """Coalesces duplicate joints (without mod-256 aliasing), sorts `(joint, weight)` in descending weight order
    (`w0 >= w1 >= w2 >= w3` so `j0` is guaranteed to be the dominant hemisphere pivot), normalizes weights to sum
    to `1.0`, and saturating-packs into legacy 4x`UInt8` (`0..255`). For >256-joint rigs, use
    `normalize_and_sort_skin_weights_4_wide` / `pack_skin_joints_u16`."""
    var wide = normalize_and_sort_skin_weights_4_wide(j0, j1, j2, j3, w0, w1, w2, w3)
    var packed_j = (
        UInt32(min(255, wide[0]))
        | (UInt32(min(255, wide[1])) << UInt32(8))
        | (UInt32(min(255, wide[2])) << UInt32(16))
        | (UInt32(min(255, wide[3])) << UInt32(24))
    )
    return (packed_j, wide[4], wide[5], wide[6], wide[7])


def blend_dual_quats_cpu(
    bones: List[DualQuat],
    j0: Int,
    j1: Int,
    j2: Int,
    j3: Int,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
) -> DualQuat:
    """CPU reference for scale-aware 4-bone antipodality-corrected Dual-Quaternion skinning (`DLB`)."""
    var n_bones = len(bones)
    if n_bones <= 0:
        return DualQuat()
    var js = [
        max(0, min(n_bones - 1, j0)),
        max(0, min(n_bones - 1, j1)),
        max(0, min(n_bones - 1, j2)),
        max(0, min(n_bones - 1, j3)),
    ]
    var ws = [max(Float32(0.0), w0), max(Float32(0.0), w1), max(Float32(0.0), w2), max(Float32(0.0), w3)]

    var piv_k = 0
    for k in range(1, 4):
        if ws[k] > ws[piv_k]:
            piv_k = k
    var bp = bones[js[piv_k]]
    var lp = sqrt(max(Float32(1e-12), bp.rx * bp.rx + bp.ry * bp.ry + bp.rz * bp.rz + bp.rw * bp.rw))
    var prx = bp.rx / lp; var pry = bp.ry / lp; var prz = bp.rz / lp; var prw = bp.rw / lp

    var arx = Float32(0.0); var ary = Float32(0.0); var arz = Float32(0.0); var arw = Float32(0.0)
    var adx = Float32(0.0); var ady = Float32(0.0); var adz = Float32(0.0); var adw = Float32(0.0)
    var s_acc = Float32(0.0)
    var w_sum = Float32(0.0)

    for k in range(4):
        var w = ws[k]
        if w <= Float32(0.0):
            continue
        var b = bones[js[k]]
        var lk = sqrt(max(Float32(1e-12), b.rx * b.rx + b.ry * b.ry + b.rz * b.rz + b.rw * b.rw))
        var inv_lk = Float32(1.0) / lk
        var urx = b.rx * inv_lk; var ury = b.ry * inv_lk; var urz = b.rz * inv_lk; var urw = b.rw * inv_lk
        var udx = b.dx * inv_lk; var udy = b.dy * inv_lk; var udz = b.dz * inv_lk; var udw = b.dw * inv_lk
        var dot_q = prx * urx + pry * ury + prz * urz + prw * urw
        var s_w = -w if dot_q < Float32(0.0) else w
        arx += s_w * urx; ary += s_w * ury; arz += s_w * urz; arw += s_w * urw
        adx += s_w * udx; ady += s_w * udy; adz += s_w * udz; adw += s_w * udw
        s_acc += w * lk
        w_sum += w

    if w_sum <= Float32(1e-6):
        return DualQuat()
    var s_blend = s_acc / w_sum
    var inv_al = Float32(1.0) / sqrt(max(Float32(1e-12), arx * arx + ary * ary + arz * arz + arw * arw))
    var k_out = inv_al * s_blend
    return DualQuat(
        arx * k_out, ary * k_out, arz * k_out, arw * k_out,
        adx * k_out, ady * k_out, adz * k_out, adw * k_out,
    )


def skin_vertex_dq_cpu(
    bones: List[DualQuat],
    j0: Int,
    j1: Int,
    j2: Int,
    j3: Int,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
    bind_pos: Vec3,
    bind_nrm: Vec3 = Vec3(0.0, 1.0, 0.0),
) -> Tuple[Vec3, Vec3]:
    """CPU reference matching `add_skinned_mesh` normalization/sort + `aaa_dq_skinning_shader` (full wide-joint range)."""
    var ns = normalize_and_sort_skin_weights_4_wide(j0, j1, j2, j3, w0, w1, w2, w3)
    var sw3 = max(Float32(0.0), Float32(1.0) - (ns[4] + ns[5] + ns[6]))
    var dq = blend_dual_quats_cpu(bones, ns[0], ns[1], ns[2], ns[3], ns[4], ns[5], ns[6], sw3)
    return (dq.transform_point(bind_pos), dq.transform_dir(bind_nrm))


struct BoneSmear(Copyable, ImplicitlyCopyable, Movable):
    """Non-uniform 3D affine smear-frame bone stretch, squash, and directional shear around `pivot_bind`.
    Stored in `BIND_AAA_SKINNING` as `(scale - 1.0, shear_xy, pivot_bind, shear_xz)` so zeroed memory is exact identity!
    """
    var scale: Vec3
    var shear_xy: Float32
    var pivot_bind: Vec3
    var shear_xz: Float32

    def __init__(
        out self,
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        shear_xy: Float32 = 0.0,
        pivot_bind: Vec3 = Vec3(0.0, 0.0, 0.0),
        shear_xz: Float32 = 0.0,
    ):
        self.scale = Vec3(
            max(Float32(0.05), scale.x),
            max(Float32(0.05), scale.y),
            max(Float32(0.05), scale.z),
        )
        self.shear_xy = shear_xy
        self.pivot_bind = pivot_bind
        self.shear_xz = shear_xz

    def write_words(self, mut out: List[UInt32], offset_words: Int):
        out[offset_words + 0] = bitcast[DType.uint32](self.scale.x - Float32(1.0))
        out[offset_words + 1] = bitcast[DType.uint32](self.scale.y - Float32(1.0))
        out[offset_words + 2] = bitcast[DType.uint32](self.scale.z - Float32(1.0))
        out[offset_words + 3] = bitcast[DType.uint32](self.shear_xy)
        out[offset_words + 4] = bitcast[DType.uint32](self.pivot_bind.x)
        out[offset_words + 5] = bitcast[DType.uint32](self.pivot_bind.y)
        out[offset_words + 6] = bitcast[DType.uint32](self.pivot_bind.z)
        out[offset_words + 7] = bitcast[DType.uint32](self.shear_xz)


def skin_vertex_dq_smear_cpu(
    bones: List[DualQuat],
    smears: List[BoneSmear],
    j0: Int,
    j1: Int,
    j2: Int,
    j3: Int,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
    bind_pos: Vec3,
    bind_nrm: Vec3 = Vec3(0.0, 1.0, 0.0),
) -> Tuple[Vec3, Vec3]:
    """CPU reference matching `aaa_dq_skinning_shader` DQS mode with non-uniform `BoneSmear` + `J^{-T}` normals (full wide-joint range)."""
    var ns = normalize_and_sort_skin_weights_4_wide(j0, j1, j2, j3, w0, w1, w2, w3)
    var sj = [ns[0], ns[1], ns[2], ns[3]]
    var sw3 = max(Float32(0.0), Float32(1.0) - (ns[4] + ns[5] + ns[6]))
    var sw = [ns[4], ns[5], ns[6], sw3]

    var ds = Vec3(0.0, 0.0, 0.0)
    var sh_xy = Float32(0.0)
    var sh_xz = Float32(0.0)
    var piv = Vec3(0.0, 0.0, 0.0)
    for k in range(4):
        var wk = sw[k]
        if wk > Float32(0.0) and sj[k] < len(smears):
            var sm = smears[sj[k]]
            ds = ds + (sm.scale - Vec3(1.0, 1.0, 1.0)) * wk
            sh_xy += sm.shear_xy * wk
            sh_xz += sm.shear_xz * wk
            piv = piv + sm.pivot_bind * wk

    var sx = max(Float32(0.05), Float32(1.0) + ds.x)
    var sy = max(Float32(0.05), Float32(1.0) + ds.y)
    var sz = max(Float32(0.05), Float32(1.0) + ds.z)
    var rel = bind_pos - piv
    var sm_pos = piv + Vec3(
        rel.x * sx + sh_xy * rel.y + sh_xz * rel.z,
        rel.y * sy,
        rel.z * sz,
    )

    var inv_sx = Float32(1.0) / sx
    var inv_sy = Float32(1.0) / sy
    var inv_sz = Float32(1.0) / sz
    var nx_s = bind_nrm.x * inv_sx
    var ny_s = (bind_nrm.y - sh_xy * nx_s) * inv_sy
    var nz_s = (bind_nrm.z - sh_xz * nx_s) * inv_sz
    var sm_nrm = Vec3(nx_s, ny_s, nz_s).normalized()

    var dq = blend_dual_quats_cpu(bones, sj[0], sj[1], sj[2], sj[3], sw[0], sw[1], sw[2], sw[3])
    return (dq.transform_point(sm_pos), dq.transform_dir(sm_nrm))


def skin_vertex_morph_dq_smear_cpu(
    bones: List[DualQuat],
    smears: List[BoneSmear],
    morph_weights: List[Float32],
    morph_pos_deltas: List[Vec3],
    morph_nrm_deltas: List[Vec3],
    j0: Int,
    j1: Int,
    j2: Int,
    j3: Int,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
    bind_pos: Vec3,
    bind_nrm: Vec3 = Vec3(0.0, 1.0, 0.0),
) -> Tuple[Vec3, Vec3]:
    """CPU reference matching `aaa_dq_skinning_shader` with pre-skinning `BlendShape` morph targets + `BoneSmear` + `DualQuat`."""
    var m_cnt = min(len(morph_weights), len(morph_pos_deltas))
    var mp = bind_pos
    var mn = bind_nrm
    if m_cnt > 0:
        for m in range(m_cnt):
            var mw = morph_weights[m]
            mp = mp + morph_pos_deltas[m] * mw
            if m < len(morph_nrm_deltas):
                mn = mn + morph_nrm_deltas[m] * mw
        var mn_l2 = max(Float32(1e-12), mn.length_squared())
        mn = mn * (Float32(1.0) / sqrt(mn_l2))
    return skin_vertex_dq_smear_cpu(bones, smears, j0, j1, j2, j3, w0, w1, w2, w3, mp, mn)


def skin_vertex_lbs_smear_cpu(
    bones: List[DualQuat],
    smears: List[BoneSmear],
    j0: Int,
    j1: Int,
    j2: Int,
    j3: Int,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
    bind_pos: Vec3,
    bind_nrm: Vec3 = Vec3(0.0, 1.0, 0.0),
) -> Tuple[Vec3, Vec3]:
    """CPU reference matching `aaa_dq_skinning_shader` in `AAA_GPU_SKIN_MODE_LBS` (Linear Blend Skinning with cofactor normals & full wide-joint range)."""
    var n_bones = len(bones)
    if n_bones <= 0:
        return (bind_pos, bind_nrm)
    var ns = normalize_and_sort_skin_weights_4_wide(j0, j1, j2, j3, w0, w1, w2, w3)
    var sj = [ns[0], ns[1], ns[2], ns[3]]
    var sw3 = max(Float32(0.0), Float32(1.0) - (ns[4] + ns[5] + ns[6]))
    var sw = [ns[4], ns[5], ns[6], sw3]

    var acc_p = Vec3(0.0, 0.0, 0.0)
    var acc_n = Vec3(0.0, 0.0, 0.0)
    for k in range(4):
        var wk = sw[k]
        if wk <= Float32(0.0):
            continue
        var jk = max(0, min(n_bones - 1, sj[k]))
        var sx = Float32(1.0); var sy = Float32(1.0); var sz = Float32(1.0)
        var sh_xy = Float32(0.0); var sh_xz = Float32(0.0)
        var piv = Vec3(0.0, 0.0, 0.0)
        if jk < len(smears):
            var sm = smears[jk]
            sx = sm.scale.x; sy = sm.scale.y; sz = sm.scale.z
            sh_xy = sm.shear_xy; sh_xz = sm.shear_xz
            piv = sm.pivot_bind
        var rel = bind_pos - piv
        var sm_pos = piv + Vec3(
            rel.x * sx + sh_xy * rel.y + sh_xz * rel.z,
            rel.y * sy,
            rel.z * sz,
        )
        var cof_n = Vec3(
            sy * sz * bind_nrm.x,
            sx * sz * bind_nrm.y - sh_xy * sz * bind_nrm.x,
            sx * sy * bind_nrm.z - sh_xz * sy * bind_nrm.x,
        )
        var b = bones[jk]
        var r_vec = Vec3(b.rx, b.ry, b.rz)
        var d_vec = Vec3(b.dx, b.dy, b.dz)
        var len2 = max(Float32(1e-12), r_vec.length_squared() + b.rw * b.rw)
        var inv_l = Float32(1.0) / sqrt(len2)
        var s_k = len2 * inv_l
        var rv = r_vec * inv_l
        var rw = b.rw * inv_l
        var dv = d_vec * inv_l
        var dw = b.dw * inv_l
        var trans = (dv * rw - rv * dw + rv.cross(dv)) * Float32(2.0)
        var sp = sm_pos * s_k
        var pk = sp + rv.cross(rv.cross(sp) + sp * rw) * Float32(2.0) + trans
        var ns_k = cof_n * (s_k * s_k)
        var nk = ns_k + rv.cross(rv.cross(ns_k) + ns_k * rw) * Float32(2.0)
        acc_p = acc_p + pk * wk
        acc_n = acc_n + nk * wk

    var n_l2 = max(Float32(1e-12), acc_n.length_squared())
    var out_n = acc_n * (Float32(1.0) / sqrt(n_l2))
    return (acc_p, out_n)


def skin_vertex_lbs_cpu(
    bones: List[DualQuat],
    j0: Int,
    j1: Int,
    j2: Int,
    j3: Int,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
    bind_pos: Vec3,
    bind_nrm: Vec3 = Vec3(0.0, 1.0, 0.0),
) -> Tuple[Vec3, Vec3]:
    """CPU reference matching `aaa_dq_skinning_shader` in `AAA_GPU_SKIN_MODE_LBS` with identity smears."""
    var empty_smears = List[BoneSmear]()
    return skin_vertex_lbs_smear_cpu(bones, empty_smears, j0, j1, j2, j3, w0, w1, w2, w3, bind_pos, bind_nrm)


def skin_vertex_morph_lbs_smear_cpu(
    bones: List[DualQuat],
    smears: List[BoneSmear],
    morph_weights: List[Float32],
    morph_pos_deltas: List[Vec3],
    morph_nrm_deltas: List[Vec3],
    j0: Int,
    j1: Int,
    j2: Int,
    j3: Int,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
    bind_pos: Vec3,
    bind_nrm: Vec3 = Vec3(0.0, 1.0, 0.0),
) -> Tuple[Vec3, Vec3]:
    """CPU reference matching `aaa_dq_skinning_shader` in `AAA_GPU_SKIN_MODE_LBS` with pre-skinning morph targets."""
    var m_cnt = min(len(morph_weights), len(morph_pos_deltas))
    var mp = bind_pos
    var mn = bind_nrm
    if m_cnt > 0:
        for m in range(m_cnt):
            var mw = morph_weights[m]
            mp = mp + morph_pos_deltas[m] * mw
            if m < len(morph_nrm_deltas):
                mn = mn + morph_nrm_deltas[m] * mw
        var mn_l2 = max(Float32(1e-12), mn.length_squared())
        mn = mn * (Float32(1.0) / sqrt(mn_l2))
    return skin_vertex_lbs_smear_cpu(bones, smears, j0, j1, j2, j3, w0, w1, w2, w3, mp, mn)


def skin_vertex_cor_8_cpu(
    bones: List[DualQuat],
    joints: Array[Int, 8],
    weights: Array[Float32, 8],
    bind_pos: Vec3,
    bind_nrm: Vec3,
    cor_pivot: Vec3,
) -> Tuple[Vec3, Vec3]:
    """CPU reference matching `aaa_dq_skinning_shader` in `AAA_GPU_SKIN_MODE_COR`
    (Le & Hodgins 2016 optimized Center-of-Rotation) with up to 8 bone influences."""
    var n_bones = len(bones)
    if n_bones <= 0:
        return (bind_pos, bind_nrm)
    var w_sum = Float32(0.0)
    var piv_k = 0
    for k in range(8):
        var wk = max(Float32(0.0), weights[k])
        w_sum += wk
        if wk > weights[piv_k]:
            piv_k = k
    if w_sum <= Float32(1e-6):
        return (bind_pos, bind_nrm)
    var inv_w = Float32(1.0) / w_sum

    var bp = bones[max(0, min(n_bones - 1, joints[piv_k]))]
    var lp = sqrt(max(Float32(1e-12), bp.rx * bp.rx + bp.ry * bp.ry + bp.rz * bp.rz + bp.rw * bp.rw))
    var prx = bp.rx / lp; var pry = bp.ry / lp; var prz = bp.rz / lp; var prw = bp.rw / lp

    var c_moved = Vec3()
    var arx = Float32(0.0); var ary = Float32(0.0); var arz = Float32(0.0); var arw = Float32(0.0)
    for k in range(8):
        var wk = max(Float32(0.0), weights[k]) * inv_w
        if wk <= Float32(0.0):
            continue
        var b = bones[max(0, min(n_bones - 1, joints[k]))]
        c_moved = c_moved + b.transform_point(cor_pivot) * wk
        var lk = sqrt(max(Float32(1e-12), b.rx * b.rx + b.ry * b.ry + b.rz * b.rz + b.rw * b.rw))
        var urx = b.rx / lk; var ury = b.ry / lk; var urz = b.rz / lk; var urw = b.rw / lk
        var dq_dot = prx * urx + pry * ury + prz * urz + prw * urw
        var sw = -wk if dq_dot < Float32(0.0) else wk
        arx += urx * sw; ary += ury * sw; arz += urz * sw; arw += urw * sw

    var inv_al = Float32(1.0) / sqrt(max(Float32(1e-12), arx * arx + ary * ary + arz * arz + arw * arw))
    var rv = Vec3(arx * inv_al, ary * inv_al, arz * inv_al)
    var rw = arw * inv_al
    var rel = bind_pos - cor_pivot
    var rot_rel = rel + rv.cross(rv.cross(rel) + rel * rw) * Float32(2.0)
    var out_nrm = (bind_nrm + rv.cross(rv.cross(bind_nrm) + bind_nrm * rw) * Float32(2.0)).normalized()
    return (c_moved + rot_rel, out_nrm)


def _gram_schmidt_tangent_dsl(out_nrm: GpuVec3, raw_tan: GpuVec3) -> GpuVec3:
    """Gram-Schmidt tangent orthonormalization `normalize(raw_tan - out_nrm * dot(raw_tan, out_nrm))` (#046).
    Preserves tangent handedness `w` stored in vertex `meta` word 11."""
    var t_proj = raw_tan - out_nrm * dot(raw_tan, out_nrm)
    var t_len2 = dot(t_proj, t_proj)
    return select_vec3(
        t_len2.gt(1e-10),
        t_proj * rsqrt_f(max_f(t_len2, 1e-12)),
        raw_tan.normalized(),
    )


def _emit_cor_blend_and_transform_dsl(
    mut dsl: ShaderDsl,
    b_skin_buf_id: UInt32,
    palette_base: GpuU32,
    j0: GpuU32,
    j1: GpuU32,
    j2: GpuU32,
    j3: GpuU32,
    w0: GpuF32,
    w1: GpuF32,
    w2: GpuF32,
    w3: GpuF32,
    j4: GpuU32,
    j5: GpuU32,
    j6: GpuU32,
    j7: GpuU32,
    w4: GpuF32,
    w5: GpuF32,
    w6: GpuF32,
    w7: GpuF32,
    cor_pivot: GpuVec3,
    bind_pos: GpuVec3,
    bind_nrm: GpuVec3,
    bind_tan: GpuVec3,
) -> Tuple[GpuVec3, GpuVec3, GpuVec3]:
    """Le & Hodgins (2016) Optimized Center-of-Rotation (`SKIN_COR`) up to 8 influences in `ShaderDsl`
    with exact 4-step Markley power iteration (`sum w (q . b)^2`) and agreement-based LBS fade
    matching CPU `skin_vertex_n`."""
    from flint.render.shader_dsl import BufferRef
    var b_skin = BufferRef[1](dsl.mod_addr, b_skin_buf_id)

    var w_sum = max_f(w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7, 1e-6)
    var inv_w = dsl.f32(1.0) / w_sum

    var j_arr = [j0, j1, j2, j3, j4, j5, j6, j7]
    var w_arr = [w0, w1, w2, w3, w4, w5, w6, w7]

    # Preload normalized per-influence unit quaternions, weights, and linear-blended CoR / LBS pos+nrm+tan
    var qv_list = List[GpuVec3](capacity=8)
    var qw_list = List[GpuF32](capacity=8)
    var nw_list = List[GpuF32](capacity=8)

    var acc_c = dsl.vec3_const(0.0, 0.0, 0.0)
    var acc_lin_pos = dsl.vec3_const(0.0, 0.0, 0.0)
    var acc_lin_nrm = dsl.vec3_const(0.0, 0.0, 0.0)
    var acc_lin_tan = dsl.vec3_const(0.0, 0.0, 0.0)

    var best_w = dsl.f32(-1.0)
    var best_qv = dsl.vec3_const(0.0, 0.0, 0.0)
    var best_qw = dsl.f32(1.0)

    for k in range(8):
        var wk = w_arr[k] * inv_w
        var ok = palette_base + j_arr[k] * UInt32(8)
        var rk_raw = b_skin.load_vec3(ok)
        var rwk_raw = b_skin.load_f32(ok + UInt32(3))
        var dk_raw = b_skin.load_vec3(ok + UInt32(4))
        var dwk_raw = b_skin.load_f32(ok + UInt32(7))
        var l2_k = max_f(fma_f(rwk_raw, rwk_raw, dot(rk_raw, rk_raw)), 1e-12)
        var inv_sk = rsqrt_f(l2_k)
        var sk = l2_k * inv_sk
        var rv = rk_raw * inv_sk
        var rw = rwk_raw * inv_sk
        var dv = dk_raw * inv_sk
        var dw = dwk_raw * inv_sk
        var trans = (dv * rw - rv * dw + cross(rv, dv)) * Float32(2.0)

        var sc = cor_pivot * sk
        var ck = sc + cross(rv, cross(rv, sc) + sc * rw) * Float32(2.0) + trans
        acc_c = acc_c + ck * wk

        var sp = bind_pos * sk
        var pk = sp + cross(rv, cross(rv, sp) + sp * rw) * Float32(2.0) + trans
        var nk = bind_nrm + cross(rv, cross(rv, bind_nrm) + bind_nrm * rw) * Float32(2.0)
        var tk = bind_tan + cross(rv, cross(rv, bind_tan) + bind_tan * rw) * Float32(2.0)
        acc_lin_pos = acc_lin_pos + pk * wk
        acc_lin_nrm = acc_lin_nrm + nk * wk
        acc_lin_tan = acc_lin_tan + tk * wk

        qv_list.append(rv)
        qw_list.append(rw)
        nw_list.append(wk)

        var is_heavier = wk.gt(best_w)
        best_w = select_f(is_heavier, wk, best_w)
        best_qv = GpuVec3(
            select_f(is_heavier, rv.x(), best_qv.x()),
            select_f(is_heavier, rv.y(), best_qv.y()),
            select_f(is_heavier, rv.z(), best_qv.z()),
        )
        best_qw = select_f(is_heavier, rw, best_qw)

    # 4-step Markley power iteration maximizing sum_k w_k (q_k . b)^2 (sign-invariant)
    var bv = best_qv
    var bw = best_qw
    for _ in range(4):
        var nx = dsl.f32(0.0)
        var ny = dsl.f32(0.0)
        var nz = dsl.f32(0.0)
        var nw = dsl.f32(0.0)
        for k in range(8):
            var qdot = fma_f(bw, qw_list[k], dot(bv, qv_list[k]))
            var sw = qdot * nw_list[k]
            nx = fma_f(qv_list[k].x(), sw, nx)
            ny = fma_f(qv_list[k].y(), sw, ny)
            nz = fma_f(qv_list[k].z(), sw, nz)
            nw = fma_f(qw_list[k], sw, nw)
        var n_vec = GpuVec3(nx, ny, nz)
        var inv_nl = rsqrt_f(max_f(fma_f(nw, nw, dot(n_vec, n_vec)), 1e-12))
        bv = n_vec * inv_nl
        bw = nw * inv_nl

    # Agreement = sum_k w_k (q_k . b)^2; smoothstep LBS fade across [0.66 -> 0.52]
    var agreement = dsl.f32(0.0)
    for k in range(8):
        var side = fma_f(bw, qw_list[k], dot(bv, qv_list[k]))
        agreement = fma_f(side * side, nw_list[k], agreement)
    var fade_raw = (dsl.f32(0.66) - agreement) * dsl.f32(1.0 / (0.66 - 0.52))
    var fade_c = select_f(fade_raw.gt(1.0), dsl.f32(1.0), max_f(fade_raw, 0.0))
    var fade = fade_c * fade_c * (dsl.f32(3.0) - dsl.f32(2.0) * fade_c)

    var rel = bind_pos - cor_pivot
    var cor_pos = acc_c + rel + cross(bv, cross(bv, rel) + rel * bw) * Float32(2.0)
    var cor_nrm = bind_nrm + cross(bv, cross(bv, bind_nrm) + bind_nrm * bw) * Float32(2.0)
    var cor_tan = bind_tan + cross(bv, cross(bv, bind_tan) + bind_tan * bw) * Float32(2.0)

    var lin_nrm = acc_lin_nrm.normalized()
    var lin_tan = acc_lin_tan.normalized()
    var out_pos = cor_pos + (acc_lin_pos - cor_pos) * fade
    var out_nrm = (cor_nrm + (lin_nrm - cor_nrm) * fade).normalized()
    var out_tan = _gram_schmidt_tangent_dsl(out_nrm, cor_tan + (lin_tan - cor_tan) * fade)
    return (out_pos, out_nrm, out_tan)


def _emit_dq_blend_and_transform_dsl(
    mut dsl: ShaderDsl,
    b_skin_buf_id: UInt32,
    palette_base: GpuU32,
    smear_base: GpuU32,
    j0: GpuU32,
    j1: GpuU32,
    j2: GpuU32,
    j3: GpuU32,
    w0: GpuF32,
    w1: GpuF32,
    w2: GpuF32,
    w3: GpuF32,
    j4: GpuU32,
    j5: GpuU32,
    j6: GpuU32,
    j7: GpuU32,
    w4: GpuF32,
    w5: GpuF32,
    w6: GpuF32,
    w7: GpuF32,
    bind_pos: GpuVec3,
    bind_nrm: GpuVec3,
    bind_tan: GpuVec3,
) -> Tuple[GpuVec3, GpuVec3, GpuVec3]:
    """Blends up to 8 scale-aware bone Dual Quaternions + non-uniform `BoneSmear` affine deformations in `ShaderDsl`."""
    from flint.render.shader_dsl import BufferRef
    var b_skin = BufferRef[1](dsl.mod_addr, b_skin_buf_id)
    var pal = palette_base

    var w_sum = max_f(w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7, 1e-6)
    var inv_w = dsl.f32(1.0) / w_sum
    var nw0 = w0 * inv_w

    # Blend non-uniform `BoneSmear` (`(scale - 1, shear_xy, pivot_bind, shear_xz)` -> 0 = exact identity)
    var sm0 = smear_base + j0 * UInt32(8)
    var acc_ds = b_skin.load_vec3(sm0) * nw0
    var acc_sh_xy = b_skin.load_f32(sm0 + UInt32(3)) * nw0
    var acc_piv = b_skin.load_vec3(sm0 + UInt32(4)) * nw0
    var acc_sh_xz = b_skin.load_f32(sm0 + UInt32(7)) * nw0

    var o0 = pal + j0 * UInt32(8)
    var r0_raw = b_skin.load_vec3(o0)
    var rw0_raw = b_skin.load_f32(o0 + UInt32(3))
    var d0_raw = b_skin.load_vec3(o0 + UInt32(4))
    var dw0_raw = b_skin.load_f32(o0 + UInt32(7))
    var l2_0 = max_f(fma_f(rw0_raw, rw0_raw, dot(r0_raw, r0_raw)), 1e-12)
    var inv_s0 = rsqrt_f(l2_0)
    var s0 = l2_0 * inv_s0
    var r0 = r0_raw * inv_s0
    var rw0 = rw0_raw * inv_s0
    var d0 = d0_raw * inv_s0
    var dw0 = dw0_raw * inv_s0

    var acc_r = r0 * nw0
    var acc_rw = rw0 * nw0
    var acc_d = d0 * nw0
    var acc_dw = dw0 * nw0
    var s_blend = s0 * nw0

    var j_arr = [j1, j2, j3, j4, j5, j6, j7]
    var w_arr = [w1 * inv_w, w2 * inv_w, w3 * inv_w, w4 * inv_w, w5 * inv_w, w6 * inv_w, w7 * inv_w]
    for k in range(7):
        var wk = w_arr[k]
        var smk = smear_base + j_arr[k] * UInt32(8)
        acc_ds = acc_ds + b_skin.load_vec3(smk) * wk
        acc_sh_xy = fma_f(b_skin.load_f32(smk + UInt32(3)), wk, acc_sh_xy)
        acc_piv = acc_piv + b_skin.load_vec3(smk + UInt32(4)) * wk
        acc_sh_xz = fma_f(b_skin.load_f32(smk + UInt32(7)), wk, acc_sh_xz)

        var ok = pal + j_arr[k] * UInt32(8)
        var rk_raw = b_skin.load_vec3(ok)
        var rwk_raw = b_skin.load_f32(ok + UInt32(3))
        var dk_raw = b_skin.load_vec3(ok + UInt32(4))
        var dwk_raw = b_skin.load_f32(ok + UInt32(7))
        var l2_k = max_f(fma_f(rwk_raw, rwk_raw, dot(rk_raw, rk_raw)), 1e-12)
        var inv_sk = rsqrt_f(l2_k)
        var sk = l2_k * inv_sk
        var rk = rk_raw * inv_sk
        var rwk = rwk_raw * inv_sk
        var dk = dk_raw * inv_sk
        var dwk = dwk_raw * inv_sk
        var qdot = fma_f(rw0, rwk, dot(r0, rk))
        var sw = select_f(qdot.lt(0.0), -wk, wk)
        acc_r = acc_r + rk * sw
        acc_rw = acc_rw + rwk * sw
        acc_d = acc_d + dk * sw
        acc_dw = acc_dw + dwk * sw
        s_blend = fma_f(sk, wk, s_blend)

    var sx = max_f(acc_ds.x() + Float32(1.0), 0.05)
    var sy = max_f(acc_ds.y() + Float32(1.0), 0.05)
    var sz = max_f(acc_ds.z() + Float32(1.0), 0.05)
    var rel_p = bind_pos - acc_piv
    var sm_pos = acc_piv + GpuVec3(
        fma_f(acc_sh_xz, rel_p.z(), fma_f(acc_sh_xy, rel_p.y(), rel_p.x() * sx)),
        rel_p.y() * sy,
        rel_p.z() * sz,
    )

    var inv_sx = Float32(1.0) / sx
    var inv_sy = Float32(1.0) / sy
    var inv_sz = Float32(1.0) / sz
    var nx_s = bind_nrm.x() * inv_sx
    var ny_s = (bind_nrm.y() - acc_sh_xy * nx_s) * inv_sy
    var nz_s = (bind_nrm.z() - acc_sh_xz * nx_s) * inv_sz
    var sm_nrm = GpuVec3(nx_s, ny_s, nz_s).normalized()
    var sm_tan = GpuVec3(
        fma_f(acc_sh_xz, bind_tan.z(), fma_f(acc_sh_xy, bind_tan.y(), bind_tan.x() * sx)),
        bind_tan.y() * sy,
        bind_tan.z() * sz,
    ).normalized()

    var inv_l = rsqrt_f(max_f(fma_f(acc_rw, acc_rw, dot(acc_r, acc_r)), 1e-12))
    var rv = acc_r * inv_l
    var rw = acc_rw * inv_l
    var dv = acc_d * inv_l
    var dw = acc_dw * inv_l

    var trans = (dv * rw - rv * dw + cross(rv, dv)) * Float32(2.0)
    var scaled_pos = sm_pos * s_blend
    var out_pos = scaled_pos + cross(rv, cross(rv, scaled_pos) + scaled_pos * rw) * Float32(2.0) + trans
    var out_nrm = (sm_nrm + cross(rv, cross(rv, sm_nrm) + sm_nrm * rw) * Float32(2.0)).normalized()
    var out_tan = _gram_schmidt_tangent_dsl(out_nrm, sm_tan + cross(rv, cross(rv, sm_tan) + sm_tan * rw) * Float32(2.0))
    return (out_pos, out_nrm, out_tan)


def _emit_lbs_blend_and_transform_dsl(
    mut dsl: ShaderDsl,
    b_skin_buf_id: UInt32,
    palette_base: GpuU32,
    smear_base: GpuU32,
    j0: GpuU32,
    j1: GpuU32,
    j2: GpuU32,
    j3: GpuU32,
    w0: GpuF32,
    w1: GpuF32,
    w2: GpuF32,
    w3: GpuF32,
    j4: GpuU32,
    j5: GpuU32,
    j6: GpuU32,
    j7: GpuU32,
    w4: GpuF32,
    w5: GpuF32,
    w6: GpuF32,
    w7: GpuF32,
    bind_pos: GpuVec3,
    bind_nrm: GpuVec3,
    bind_tan: GpuVec3,
) -> Tuple[GpuVec3, GpuVec3, GpuVec3]:
    """Per-bone up-to-8-influence Linear Blend Skinning (`SKIN_LBS`) with `BoneSmear` + cofactor normal transforms in `ShaderDsl`."""
    from flint.render.shader_dsl import BufferRef
    var b_skin = BufferRef[1](dsl.mod_addr, b_skin_buf_id)
    var w_sum = max_f(w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7, 1e-6)
    var inv_w = dsl.f32(1.0) / w_sum
    var j_arr = [j0, j1, j2, j3, j4, j5, j6, j7]
    var w_arr = [w0 * inv_w, w1 * inv_w, w2 * inv_w, w3 * inv_w, w4 * inv_w, w5 * inv_w, w6 * inv_w, w7 * inv_w]

    var acc_pos = dsl.vec3_const(0.0, 0.0, 0.0)
    var acc_nrm = dsl.vec3_const(0.0, 0.0, 0.0)
    var acc_tan = dsl.vec3_const(0.0, 0.0, 0.0)
    for k in range(8):
        var jk = j_arr[k]
        var wk = w_arr[k]
        var smk = smear_base + jk * UInt32(8)
        var dsk = b_skin.load_vec3(smk)
        var sh_xy = b_skin.load_f32(smk + UInt32(3))
        var piv = b_skin.load_vec3(smk + UInt32(4))
        var sh_xz = b_skin.load_f32(smk + UInt32(7))
        var sx = max_f(dsk.x() + Float32(1.0), 0.05)
        var sy = max_f(dsk.y() + Float32(1.0), 0.05)
        var sz = max_f(dsk.z() + Float32(1.0), 0.05)

        var rel_p = bind_pos - piv
        var sm_pos = piv + GpuVec3(
            fma_f(sh_xz, rel_p.z(), fma_f(sh_xy, rel_p.y(), rel_p.x() * sx)),
            rel_p.y() * sy,
            rel_p.z() * sz,
        )
        # Cofactor of J_k = [[sx, sh_xy, sh_xz], [0, sy, 0], [0, 0, sz]]
        var cof_nrm = GpuVec3(
            sy * sz * bind_nrm.x(),
            fma_f(-sh_xy * sz, bind_nrm.x(), sx * sz * bind_nrm.y()),
            fma_f(-sh_xz * sy, bind_nrm.x(), sx * sy * bind_nrm.z()),
        )
        var sm_tan = GpuVec3(
            fma_f(sh_xz, bind_tan.z(), fma_f(sh_xy, bind_tan.y(), bind_tan.x() * sx)),
            bind_tan.y() * sy,
            bind_tan.z() * sz,
        )

        var ok = palette_base + jk * UInt32(8)
        var rk_raw = b_skin.load_vec3(ok)
        var rwk_raw = b_skin.load_f32(ok + UInt32(3))
        var dk_raw = b_skin.load_vec3(ok + UInt32(4))
        var dwk_raw = b_skin.load_f32(ok + UInt32(7))
        var l2_k = max_f(fma_f(rwk_raw, rwk_raw, dot(rk_raw, rk_raw)), 1e-12)
        var inv_sk = rsqrt_f(l2_k)
        var sk = l2_k * inv_sk
        var rv = rk_raw * inv_sk
        var rw = rwk_raw * inv_sk
        var dv = dk_raw * inv_sk
        var dw = dwk_raw * inv_sk

        var trans = (dv * rw - rv * dw + cross(rv, dv)) * Float32(2.0)
        var sp = sm_pos * sk
        var pk = sp + cross(rv, cross(rv, sp) + sp * rw) * Float32(2.0) + trans
        var ns_k = cof_nrm * (sk * sk)
        var nk = ns_k + cross(rv, cross(rv, ns_k) + ns_k * rw) * Float32(2.0)
        var ts_k = sm_tan * sk
        var tk = ts_k + cross(rv, cross(rv, ts_k) + ts_k * rw) * Float32(2.0)

        acc_pos = acc_pos + pk * wk
        acc_nrm = acc_nrm + nk * wk
        acc_tan = acc_tan + tk * wk

    var out_nrm = acc_nrm.normalized()
    return (acc_pos, out_nrm, _gram_schmidt_tangent_dsl(out_nrm, acc_tan))


def aaa_dq_skinning_shader(
    bind_vertices: Int,
    bind_skinning: Int,
    layout: SkinningArenaLayout = SkinningArenaLayout.legacy(),
) -> List[UInt32]:
    """GPU Compute 4-Bone Dual-Quaternion / Linear-Blend + Morph-Target (`BlendShape`) + Smear-Frame Skinning Shader (`group = 64 x 1`):
    Push[0] = skinned_vertex_count, Push[1] = skin_bind_first_slot, Push[2] = dst_first_vertex_in_buf_vertices,
    Push[3] = cur_bones_base, Push[4] = prev_bones_base, Push[5] = cur_smear_base (0 -> default),
    Push[6] = prev_smear_base (0 -> default), Push[7] = morph_count, Push[8] = morph_weight_first_slot,
    Push[9] = morph_delta_first_slot, Push[10] = skin_mode (0 = DQS default, 1 = LBS),
    Push[11] = optional wide UInt16 joint-table word offset in `buf_skinning` (0 -> legacy 4xUInt8 in bind_verts[12]).
    Deforms `(pos, nrm, tan)` in-place inside `buf_vertices` (ready for `VisBuffer`, outlines, AND `BLAS` `UPDATE_KHR` refit!)
    and writes previous-frame deformed vertex positions into `BIND_AAA_SKINNING` for exact 3D `FlintTSR` motion vectors!
    """
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=16)
    var b_verts = dsl.buffer[12](bind_vertices)
    var b_skin = dsl.buffer[1](bind_skinning)

    var local_v = dsl.global_id_x()
    var v_cnt = dsl.push_u32(0)
    var bind_first = dsl.push_u32(1)
    var dst_first = dsl.push_u32(2)
    var cur_bones_base = dsl.push_u32(3)
    var prev_bones_base = dsl.push_u32(4)
    var cur_smear_in = dsl.push_u32(5)
    var prev_smear_in = dsl.push_u32(6)
    var morph_cnt = dsl.push_u32(7)
    var morph_w_slot = dsl.push_u32(8)
    var morph_d_slot = dsl.push_u32(9)
    var skin_mode = dsl.push_u32(10)
    var joint_u16_base = dsl.push_u32(11)
    var cor_centers_base = dsl.push_u32(12)
    var extra4_base = dsl.push_u32(13)
    var morph_stride_in = dsl.push_u32(14)
    dsl.return_if(local_v.ge(v_cnt))

    var eff_prev_bones = select_u(prev_bones_base.eq(dsl.u32(0)), dsl.u32(UInt32(layout.prev_bones_base)), prev_bones_base)
    var eff_cur_smear = select_u(cur_smear_in.eq(dsl.u32(0)), dsl.u32(UInt32(layout.cur_smear_base)), cur_smear_in)
    var eff_prev_smear = select_u(prev_smear_in.eq(dsl.u32(0)), dsl.u32(UInt32(layout.prev_smear_base)), prev_smear_in)

    var src_base = dsl.u32(UInt32(layout.bind_verts_base)) + (bind_first + local_v) * UInt32(AAA_SKIN_BIND_STRIDE_WORDS)
    var bind_pos = b_skin.load_vec3(src_base)
    var bind_nrm = b_skin.load_vec3(src_base + UInt32(3))
    var bind_tan = b_skin.load_vec3(src_base + UInt32(6))
    var uv_u = b_skin.load_f32(src_base + UInt32(9))
    var uv_v = b_skin.load_f32(src_base + UInt32(10))
    var meta = b_skin.load_u32(src_base + UInt32(11))

    var j_pack = b_skin.load_u32(src_base + UInt32(12))
    var j0_v = dsl.var_u32(j_pack & UInt32(0xFF))
    var j1_v = dsl.var_u32((j_pack >> UInt32(8)) & UInt32(0xFF))
    var j2_v = dsl.var_u32((j_pack >> UInt32(16)) & UInt32(0xFF))
    var j3_v = dsl.var_u32((j_pack >> UInt32(24)) & UInt32(0xFF))
    dsl.if_then(joint_u16_base.ne(dsl.u32(0)))
    var jw_off = joint_u16_base + local_v * UInt32(2)
    var jp01 = b_skin.load_u32(jw_off)
    var jp23 = b_skin.load_u32(jw_off + UInt32(1))
    j0_v.set(jp01 & UInt32(0xFFFF))
    j1_v.set((jp01 >> UInt32(16)) & UInt32(0xFFFF))
    j2_v.set(jp23 & UInt32(0xFFFF))
    j3_v.set((jp23 >> UInt32(16)) & UInt32(0xFFFF))
    dsl.end_if()
    var j0 = j0_v.get()
    var j1 = j1_v.get()
    var j2 = j2_v.get()
    var j3 = j3_v.get()

    var w0 = b_skin.load_f32(src_base + UInt32(13))
    var w1 = b_skin.load_f32(src_base + UInt32(14))
    var w2 = b_skin.load_f32(src_base + UInt32(15))
    var w3_v = dsl.var_f32(max_f(dsl.f32(1.0) - (w0 + w1 + w2), 0.0))

    # Optional influences 4..7 (8-influence GPU skinning when Push[13] extra4_base != 0)
    var j4_v = dsl.var_u32(j0)
    var j5_v = dsl.var_u32(j0)
    var j6_v = dsl.var_u32(j0)
    var j7_v = dsl.var_u32(j0)
    var w4_v = dsl.var_f32(dsl.f32(0.0))
    var w5_v = dsl.var_f32(dsl.f32(0.0))
    var w6_v = dsl.var_f32(dsl.f32(0.0))
    var w7_v = dsl.var_f32(dsl.f32(0.0))
    dsl.if_then(extra4_base.ne(dsl.u32(0)))
    var ex_off = extra4_base + local_v * UInt32(6)
    var jp45 = b_skin.load_u32(ex_off)
    var jp67 = b_skin.load_u32(ex_off + UInt32(1))
    j4_v.set(jp45 & UInt32(0xFFFF))
    j5_v.set((jp45 >> UInt32(16)) & UInt32(0xFFFF))
    j6_v.set(jp67 & UInt32(0xFFFF))
    j7_v.set((jp67 >> UInt32(16)) & UInt32(0xFFFF))
    var ew4 = b_skin.load_f32(ex_off + UInt32(2))
    var ew5 = b_skin.load_f32(ex_off + UInt32(3))
    var ew6 = b_skin.load_f32(ex_off + UInt32(4))
    var ew7 = b_skin.load_f32(ex_off + UInt32(5))
    w4_v.set(ew4)
    w5_v.set(ew5)
    w6_v.set(ew6)
    w7_v.set(ew7)
    w3_v.set(max_f(dsl.f32(1.0) - (w0 + w1 + w2 + ew4 + ew5 + ew6 + ew7), 0.0))
    dsl.end_if()
    var w3 = w3_v.get()
    var j4 = j4_v.get()
    var j5 = j5_v.get()
    var j6 = j6_v.get()
    var j7 = j7_v.get()
    var w4 = w4_v.get()
    var w5 = w5_v.get()
    var w6 = w6_v.get()
    var w7 = w7_v.get()

    var cur_bp = dsl.var_vec3(bind_pos)
    var cur_bn = dsl.var_vec3(bind_nrm)
    var cur_bt = dsl.var_vec3(bind_tan)
    var prev_bp = dsl.var_vec3(bind_pos)
    var prev_bn = dsl.var_vec3(bind_nrm)
    var prev_bt = dsl.var_vec3(bind_tan)
    var m_var = dsl.var_u32(dsl.u32(0))
    var has_morph_tan = morph_stride_in.eq(dsl.u32(UInt32(AAA_SKIN_MORPH_DELTA_STRIDE_9)))
    var morph_stride = select_u(has_morph_tan, dsl.u32(UInt32(AAA_SKIN_MORPH_DELTA_STRIDE_9)), dsl.u32(UInt32(AAA_SKIN_MORPH_DELTA_STRIDE_6)))

    dsl.if_then(dsl.u32(0).lt(morph_cnt))
    dsl.begin_loop()
    var m_idx = m_var.get()
    dsl.break_if(m_idx.ge(morph_cnt))
    var w_off = morph_w_slot + m_idx
    var cw = b_skin.load_f32(dsl.u32(UInt32(layout.cur_morph_weights_base)) + w_off)
    var pw = b_skin.load_f32(dsl.u32(UInt32(layout.prev_morph_weights_base)) + w_off)
    var d_off = dsl.u32(UInt32(layout.morph_deltas_base)) + morph_d_slot * UInt32(6) + (m_idx * v_cnt + local_v) * morph_stride
    var dp = b_skin.load_vec3(d_off)
    var dn = b_skin.load_vec3(d_off + UInt32(3))
    cur_bp.set(cur_bp.get() + dp * cw)
    cur_bn.set(cur_bn.get() + dn * cw)
    prev_bp.set(prev_bp.get() + dp * pw)
    prev_bn.set(prev_bn.get() + dn * pw)
    dsl.if_then(has_morph_tan)
    var dt = b_skin.load_vec3(d_off + UInt32(6))
    cur_bt.set(cur_bt.get() + dt * cw)
    prev_bt.set(prev_bt.get() + dt * pw)
    dsl.end_if()
    m_var.set(m_idx + UInt32(1))
    dsl.end_loop()
    cur_bn.set(cur_bn.get().normalized())
    prev_bn.set(prev_bn.get().normalized())
    dsl.if_then(has_morph_tan)
    cur_bt.set(cur_bt.get().normalized())
    prev_bt.set(prev_bt.get().normalized())
    dsl.end_if()
    dsl.end_if()

    var out_pos_v = dsl.var_vec3(dsl.vec3_const(0.0, 0.0, 0.0))
    var out_nrm_v = dsl.var_vec3(dsl.vec3_const(0.0, 1.0, 0.0))
    var out_tan_v = dsl.var_vec3(dsl.vec3_const(1.0, 0.0, 0.0))
    var prev_pos_v = dsl.var_vec3(dsl.vec3_const(0.0, 0.0, 0.0))

    dsl.if_then(skin_mode.eq(dsl.u32(AAA_GPU_SKIN_MODE_COR)))
    var eff_cor_base = select_u(
        cor_centers_base.eq(dsl.u32(0)),
        dsl.u32(UInt32(layout.cor_centers_base)) + bind_first * UInt32(3),
        cor_centers_base,
    )
    var cor_piv = b_skin.load_vec3(eff_cor_base + local_v * UInt32(3))
    var cur_cor = _emit_cor_blend_and_transform_dsl(
        dsl, b_skin.buf_id, cur_bones_base,
        j0, j1, j2, j3, w0, w1, w2, w3,
        j4, j5, j6, j7, w4, w5, w6, w7,
        cor_piv, cur_bp.get(), cur_bn.get(), cur_bt.get(),
    )
    var prev_cor = _emit_cor_blend_and_transform_dsl(
        dsl, b_skin.buf_id, eff_prev_bones,
        j0, j1, j2, j3, w0, w1, w2, w3,
        j4, j5, j6, j7, w4, w5, w6, w7,
        cor_piv, prev_bp.get(), prev_bn.get(), prev_bt.get(),
    )
    out_pos_v.set(cur_cor[0])
    out_nrm_v.set(cur_cor[1])
    out_tan_v.set(cur_cor[2])
    prev_pos_v.set(prev_cor[0])
    dsl.else_branch()
    dsl.if_then(skin_mode.eq(dsl.u32(AAA_GPU_SKIN_MODE_LBS)))
    var cur_lbs = _emit_lbs_blend_and_transform_dsl(
        dsl, b_skin.buf_id, cur_bones_base, eff_cur_smear,
        j0, j1, j2, j3, w0, w1, w2, w3,
        j4, j5, j6, j7, w4, w5, w6, w7,
        cur_bp.get(), cur_bn.get(), cur_bt.get(),
    )
    var prev_lbs = _emit_lbs_blend_and_transform_dsl(
        dsl, b_skin.buf_id, eff_prev_bones, eff_prev_smear,
        j0, j1, j2, j3, w0, w1, w2, w3,
        j4, j5, j6, j7, w4, w5, w6, w7,
        prev_bp.get(), prev_bn.get(), prev_bt.get(),
    )
    out_pos_v.set(cur_lbs[0])
    out_nrm_v.set(cur_lbs[1])
    out_tan_v.set(cur_lbs[2])
    prev_pos_v.set(prev_lbs[0])
    dsl.else_branch()
    var cur_def = _emit_dq_blend_and_transform_dsl(
        dsl, b_skin.buf_id, cur_bones_base, eff_cur_smear,
        j0, j1, j2, j3, w0, w1, w2, w3,
        j4, j5, j6, j7, w4, w5, w6, w7,
        cur_bp.get(), cur_bn.get(), cur_bt.get(),
    )
    var prev_def = _emit_dq_blend_and_transform_dsl(
        dsl, b_skin.buf_id, eff_prev_bones, eff_prev_smear,
        j0, j1, j2, j3, w0, w1, w2, w3,
        j4, j5, j6, j7, w4, w5, w6, w7,
        prev_bp.get(), prev_bn.get(), prev_bt.get(),
    )
    out_pos_v.set(cur_def[0])
    out_nrm_v.set(cur_def[1])
    out_tan_v.set(cur_def[2])
    prev_pos_v.set(prev_def[0])
    dsl.end_if()
    dsl.end_if()

    var dst_v = dst_first + local_v
    var dst_base = b_verts.base_word(dst_v)
    b_verts.store_vec3(dst_base, out_pos_v.get())
    b_verts.store_vec3(dst_base + UInt32(3), out_nrm_v.get())
    b_verts.store_vec3(dst_base + UInt32(6), out_tan_v.get())
    b_verts.store_f32(dst_base + UInt32(9), uv_u)
    b_verts.store_f32(dst_base + UInt32(10), uv_v)
    b_verts.store_u32(dst_base + UInt32(11), meta)

    # Index by per-mesh vertex offset (bind_first + local_v), not global scene vertex dst_v
    var prev_pos_off = dsl.u32(UInt32(layout.prev_pos_base)) + (bind_first + local_v) * UInt32(3)
    b_skin.store_vec3(prev_pos_off, prev_pos_v.get())

    return dsl.finish()
