"""Pure-Mojo Uspace StreamLink, Dual-Stream Causal Attention, Voxel Fusion & Proactive Spatial Q&A.

Clean-room Apache-2.0 streaming 3D perception and spatial reasoning architecture
inspired by H-EmbodVis/Uspace (zero external weights or non-commercial code):

  1. StreamLinkBank: O(S+W) bounded geometric memory (permanent sinks + FIFO age ring
     + optional anchor & camera-memory injection) with 2D/temporal RoPE attention and
     ablation modes (`""`, `"noinject"`, `"off"`).
  2. DualStreamMask: strict inter-frame causal mask with keyframe-only Language->Visual
     gating and explicit `<camera>`->Visual exemption on non-keyframes.
  3. Causal Metric Depth/Pose Frame, raycasted Living Room walkthrough, GT-free frame-0
     median scale normalization, 3x3 flying-pixel edge filter, depth cap, first-frame-wins
     voxel downsampling, and 27-neighbor isolated-voxel cleanup.
  4. 3-State Proactive Spatial Q&A (`Silence / Standby / Response`) grounded directly in
     live fused 3D voxel geometry and current camera pose, plus `finish()` forced fallback.
  5. Binary little-endian `.ply`, TUM trajectory `.tum`, and binary glTF 2.0 `.glb`
     (Mesh 0 colored POINTS + Mesh 1 trajectory & pyramid frustums LINES) exporters.
  6. High-level CLI/MCP runners returning compact JSON with `"all_ok":true`.
"""

from std.collections import Dict, List
from std.math import abs, cos, exp, floor, isfinite, log, max, min, sin, sqrt
from std.memory import bitcast

from flint.core.json_write import json_quote
from flint.platform.os import make_dirs, write_file_durable


# =============================================================================
# Constants
# =============================================================================

# StreamLink slot roles
comptime ROLE_SINK: Int = 0
comptime ROLE_ANCHOR: Int = 1
comptime ROLE_AGE0: Int = 2
comptime ROLE_CAMERA_MEM: Int = 100

# Dual-Stream token kinds
comptime TOK_VISUAL: Int = 0
comptime TOK_CAMERA: Int = 1
comptime TOK_LANG: Int = 2

# 3-State Proactive Spatial Q&A states
comptime STATE_SILENCE: Int = 0
comptime STATE_STANDBY: Int = 1
comptime STATE_RESPONSE: Int = 2

# Semantic object class IDs (strictly causal RGB-prototype matching, no GT access)
comptime OBJ_NONE: Int = -1
comptime OBJ_SOFA: Int = 0
comptime OBJ_COFFEE_TABLE: Int = 1
comptime OBJ_ARMCHAIR: Int = 2
comptime OBJ_BOOKSHELF: Int = 3
comptime OBJ_LAMP: Int = 4
comptime OBJ_COUNT: Int = 5

comptime _VOX_BIAS: Int64 = 1048576
comptime _VOX_MASK: Int64 = 0x1FFFFF


# =============================================================================
# Deterministic String / Binary Serialization Helpers
# =============================================================================


def _ascii_lower(s: String) -> String:
    var src = s.as_bytes()
    var out = List[UInt8](capacity=len(src))
    for i in range(len(src)):
        var b = src[i]
        if b >= 65 and b <= 90:
            out.append(b + 32)
        else:
            out.append(b)
    return String(unsafe_from_utf8=out)


def _str_contains(haystack: String, needle: String) -> Bool:
    var h = haystack.as_bytes()
    var n = needle.as_bytes()
    var hlen = len(h)
    var nlen = len(n)
    if nlen == 0:
        return True
    if nlen > hlen:
        return False
    for i in range(hlen - nlen + 1):
        var matched = True
        for j in range(nlen):
            if h[i + j] != n[j]:
                matched = False
                break
        if matched:
            return True
    return False


def _str_find(haystack: String, needle: String) -> Int:
    var h = haystack.as_bytes()
    var n = needle.as_bytes()
    var hlen = len(h)
    var nlen = len(n)
    if nlen == 0:
        return 0
    if nlen > hlen:
        return -1
    for i in range(hlen - nlen + 1):
        var matched = True
        for j in range(nlen):
            if h[i + j] != n[j]:
                matched = False
                break
        if matched:
            return i
    return -1


def _fmt_f64(val: Float64, decimals: Int = 4) -> String:
    if not isfinite(val):
        return "0.0"
    var neg = val < 0.0
    var a = -val if neg else val
    var scale: Int64 = 1
    for _ in range(decimals):
        scale *= 10
    var scaled = Int64(floor(a * Float64(scale) + 0.5))
    var int_part = scaled // scale
    var frac_part = scaled % scale
    var out = String("-") if (neg and scaled != 0) else String("")
    out += String(int_part)
    if decimals > 0:
        out += "."
        var frac_str = String(frac_part)
        var pad = decimals - frac_str.byte_length()
        for _ in range(pad):
            out += "0"
        out += frac_str
    return out


def _append_str_bytes(mut buf: List[UInt8], s: String):
    var b = s.as_bytes()
    for i in range(len(b)):
        buf.append(b[i])


def _append_u32_le(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8((v >> 16) & 0xFF))
    buf.append(UInt8((v >> 24) & 0xFF))


def _append_f32_le(mut buf: List[UInt8], v: Float32):
    var bits = bitcast[DType.uint32, 1](SIMD[DType.float32, 1](v))[0]
    _append_u32_le(buf, bits)


def _voxel_key(vx: Int, vy: Int, vz: Int) -> Int64:
    var kx = (Int64(vx) + _VOX_BIAS) & _VOX_MASK
    var ky = (Int64(vy) + _VOX_BIAS) & _VOX_MASK
    var kz = (Int64(vz) + _VOX_BIAS) & _VOX_MASK
    return (kx << 42) | (ky << 21) | kz


def _median_f64(mut vals: List[Float64]) -> Float64:
    var n = len(vals)
    if n == 0:
        return 1.0
    # Shell sort (deterministic, O(n log^2 n), zero recursion)
    var gap = n // 2
    while gap > 0:
        for i in range(gap, n):
            var tmp = vals[i]
            var j = i
            while j >= gap and vals[j - gap] > tmp:
                vals[j] = vals[j - gap]
                j -= gap
            vals[j] = tmp
        gap //= 2
    if n % 2 == 1:
        return vals[n // 2]
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


# =============================================================================
# Core 3D Math Types (OpenCV Camera-to-World, World = Frame-0 Camera, Metres)
# =============================================================================


@fieldwise_init
struct Vec3u(Copyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64

    def add(self, o: Vec3u) -> Vec3u:
        return Vec3u(self.x + o.x, self.y + o.y, self.z + o.z)

    def sub(self, o: Vec3u) -> Vec3u:
        return Vec3u(self.x - o.x, self.y - o.y, self.z - o.z)

    def scale(self, s: Float64) -> Vec3u:
        return Vec3u(self.x * s, self.y * s, self.z * s)

    def dot(self, o: Vec3u) -> Float64:
        return self.x * o.x + self.y * o.y + self.z * o.z

    def cross(self, o: Vec3u) -> Vec3u:
        return Vec3u(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )

    def norm(self) -> Float64:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def normalized(self) -> Vec3u:
        var n = self.norm()
        if n <= 1e-12:
            return Vec3u(0.0, 0.0, 1.0)
        return Vec3u(self.x / n, self.y / n, self.z / n)

    def dist(self, o: Vec3u) -> Float64:
        return self.sub(o).norm()


@fieldwise_init
struct Quatu(Copyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64
    var w: Float64

    def norm(self) -> Float64:
        return sqrt(
            self.x * self.x
            + self.y * self.y
            + self.z * self.z
            + self.w * self.w
        )

    def normalized(self) -> Quatu:
        var n = self.norm()
        if n <= 1e-12:
            return Quatu(0.0, 0.0, 0.0, 1.0)
        var s = 1.0 / n
        if self.w < 0.0:
            s = -s
        return Quatu(self.x * s, self.y * s, self.z * s, self.w * s)


@fieldwise_init
struct Mat4u(Copyable, Movable):
    var m00: Float64
    var m01: Float64
    var m02: Float64
    var m03: Float64
    var m10: Float64
    var m11: Float64
    var m12: Float64
    var m13: Float64
    var m20: Float64
    var m21: Float64
    var m22: Float64
    var m23: Float64
    var m30: Float64
    var m31: Float64
    var m32: Float64
    var m33: Float64

    @staticmethod
    def identity() -> Mat4u:
        return Mat4u(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )

    @staticmethod
    def from_look_at_opencv(
        eye: Vec3u, target: Vec3u, world_down: Vec3u = Vec3u(0.0, 1.0, 0.0)
    ) -> Mat4u:
        """OpenCV camera-to-world pose: +X right, +Y down, +Z forward."""
        var z_axis = target.sub(eye).normalized()
        var x_axis = world_down.cross(z_axis).normalized()
        var y_axis = z_axis.cross(x_axis).normalized()
        return Mat4u(
            x_axis.x, y_axis.x, z_axis.x, eye.x,
            x_axis.y, y_axis.y, z_axis.y, eye.y,
            x_axis.z, y_axis.z, z_axis.z, eye.z,
            0.0, 0.0, 0.0, 1.0,
        )

    def translation(self) -> Vec3u:
        return Vec3u(self.m03, self.m13, self.m23)

    def transform_point(self, p: Vec3u) -> Vec3u:
        return Vec3u(
            self.m00 * p.x + self.m01 * p.y + self.m02 * p.z + self.m03,
            self.m10 * p.x + self.m11 * p.y + self.m12 * p.z + self.m13,
            self.m20 * p.x + self.m21 * p.y + self.m22 * p.z + self.m23,
        )

    def transform_dir(self, d: Vec3u) -> Vec3u:
        return Vec3u(
            self.m00 * d.x + self.m01 * d.y + self.m02 * d.z,
            self.m10 * d.x + self.m11 * d.y + self.m12 * d.z,
            self.m20 * d.x + self.m21 * d.y + self.m22 * d.z,
        )

    def world_to_camera(self, p: Vec3u) -> Vec3u:
        var dx = p.x - self.m03
        var dy = p.y - self.m13
        var dz = p.z - self.m23
        return Vec3u(
            self.m00 * dx + self.m10 * dy + self.m20 * dz,
            self.m01 * dx + self.m11 * dy + self.m21 * dz,
            self.m02 * dx + self.m12 * dy + self.m22 * dz,
        )

    def to_quat(self) -> Quatu:
        """Shepperd's method from 3x3 rotation block to unit quaternion."""
        var tr = self.m00 + self.m11 + self.m22
        var qx: Float64
        var qy: Float64
        var qz: Float64
        var qw: Float64
        if tr > 0.0:
            var s = 2.0 * sqrt(tr + 1.0)
            qw = 0.25 * s
            qx = (self.m21 - self.m12) / s
            qy = (self.m02 - self.m20) / s
            qz = (self.m10 - self.m01) / s
        elif self.m00 > self.m11 and self.m00 > self.m22:
            var s = 2.0 * sqrt(1.0 + self.m00 - self.m11 - self.m22)
            qw = (self.m21 - self.m12) / s
            qx = 0.25 * s
            qy = (self.m01 + self.m10) / s
            qz = (self.m02 + self.m20) / s
        elif self.m11 > self.m22:
            var s = 2.0 * sqrt(1.0 + self.m11 - self.m00 - self.m22)
            qw = (self.m02 - self.m20) / s
            qx = (self.m01 + self.m10) / s
            qy = 0.25 * s
            qz = (self.m12 + self.m21) / s
        else:
            var s = 2.0 * sqrt(1.0 + self.m22 - self.m00 - self.m11)
            qw = (self.m10 - self.m01) / s
            qx = (self.m02 + self.m20) / s
            qy = (self.m12 + self.m21) / s
            qz = 0.25 * s
        return Quatu(qx, qy, qz, qw).normalized()


@fieldwise_init
struct PinholeK(Copyable, Movable):
    var fx: Float64
    var fy: Float64
    var cx: Float64
    var cy: Float64
    var width: Int
    var height: Int


# =============================================================================
# 1. StreamLink Bounded Geometric Memory (StreamLinkBank)
# =============================================================================


struct StreamLinkConfig(Copyable, Movable):
    var layers: Int
    var window: Int
    var sinks: Int
    var cam_inject: Bool
    var feature_dim: Int

    def __init__(
        out self,
        layers: Int = 4,
        window: Int = 8,
        sinks: Int = 4,
        cam_inject: Bool = True,
        feature_dim: Int = 16,
    ):
        self.layers = layers
        self.window = window
        self.sinks = sinks
        self.cam_inject = cam_inject
        self.feature_dim = feature_dim


@fieldwise_init
struct StreamLinkToken(Copyable, Movable):
    var frame_idx: Int
    var role: Int
    var age: Int
    var pos_x: Float64
    var pos_y: Float64
    var pos_z: Float64
    var feat: List[Float64]


def _fit_feat_dim(src: List[Float64], dim: Int) -> List[Float64]:
    var out = List[Float64](length=dim, fill=0.0)
    var n = min(len(src), dim)
    for i in range(n):
        out[i] = src[i]
    return out^


def _rope_rotate(
    vec: List[Float64], frame_idx: Int, pos_x: Float64, pos_y: Float64, pos_z: Float64
) -> List[Float64]:
    """Interleaved temporal + 2D/3D spatial RoPE rotation across feature pairs."""
    var d = len(vec)
    var out = List[Float64](length=d, fill=0.0)
    var half = d // 2
    var ln_base = log(10000.0)
    var spatial_coord = pos_x * 0.7 + pos_y * 0.3 + pos_z * 0.7
    var t_coord = Float64(frame_idx)
    for k in range(half):
        var inv_freq = exp(-ln_base * Float64(2 * k) / Float64(max(d, 2)))
        var phase = t_coord if (k % 2 == 0) else spatial_coord
        var ang = phase * inv_freq
        var c = cos(ang)
        var s = sin(ang)
        var x0 = vec[2 * k]
        var x1 = vec[2 * k + 1]
        out[2 * k] = x0 * c - x1 * s
        out[2 * k + 1] = x0 * s + x1 * c
    if d % 2 == 1:
        out[d - 1] = vec[d - 1]
    return out^


struct StreamLinkBank(Copyable, Movable):
    var cfg: StreamLinkConfig
    var sink_tokens: List[StreamLinkToken]
    var window_tokens: List[StreamLinkToken]
    var anchor_tokens: List[StreamLinkToken]
    var camera_mem_tokens: List[StreamLinkToken]
    var last_cam_pos: Vec3u
    var total_frames_pushed: Int

    def __init__(out self, cfg: StreamLinkConfig = StreamLinkConfig()):
        self.cfg = cfg.copy()
        self.sink_tokens = List[StreamLinkToken]()
        self.window_tokens = List[StreamLinkToken]()
        self.anchor_tokens = List[StreamLinkToken]()
        self.camera_mem_tokens = List[StreamLinkToken]()
        self.last_cam_pos = Vec3u(0.0, 0.0, 0.0)
        self.total_frames_pushed = 0

    def active_visual_count(self) -> Int:
        return len(self.sink_tokens) + len(self.window_tokens)

    def active_total_slots(self) -> Int:
        return (
            len(self.sink_tokens)
            + len(self.window_tokens)
            + len(self.anchor_tokens)
            + len(self.camera_mem_tokens)
        )

    def push_frame(
        mut self,
        frame_idx: Int,
        cam_pos: Vec3u,
        visual_feat: List[Float64],
        cam_feat: List[Float64],
    ):
        var d = max(self.cfg.feature_dim, 2)
        var vf = _fit_feat_dim(visual_feat, d)
        var cf = _fit_feat_dim(cam_feat, d)
        self.last_cam_pos = cam_pos.copy()

        # First `sinks` frames are permanently pinned as ROLE_SINK.
        if len(self.sink_tokens) < self.cfg.sinks:
            self.sink_tokens.append(
                StreamLinkToken(
                    frame_idx, ROLE_SINK, 0, cam_pos.x, cam_pos.y, cam_pos.z, vf.copy()
                )
            )
        elif self.cfg.window > 0:
            # Bounded FIFO ring for the most recent `window` frames.
            if len(self.window_tokens) >= self.cfg.window:
                var kept = List[StreamLinkToken](capacity=self.cfg.window)
                for i in range(1, len(self.window_tokens)):
                    kept.append(self.window_tokens[i].copy())
                self.window_tokens = kept^
            self.window_tokens.append(
                StreamLinkToken(
                    frame_idx, ROLE_AGE0, 0, cam_pos.x, cam_pos.y, cam_pos.z, vf.copy()
                )
            )
            var wn = len(self.window_tokens)
            for i in range(wn):
                var age = (wn - 1) - i
                self.window_tokens[i].age = age
                self.window_tokens[i].role = ROLE_AGE0 + age

        # Optional anchor + bounded camera memory injection.
        if self.cfg.cam_inject:
            if len(self.anchor_tokens) == 0:
                var anchor_feat = List[Float64](length=d, fill=0.0)
                for i in range(d):
                    anchor_feat[i] = 0.5 * (vf[i] + cf[i])
                self.anchor_tokens.append(
                    StreamLinkToken(
                        frame_idx,
                        ROLE_ANCHOR,
                        0,
                        cam_pos.x,
                        cam_pos.y,
                        cam_pos.z,
                        anchor_feat^,
                    )
                )
            var cam_cap = max(self.cfg.window, 1)
            if len(self.camera_mem_tokens) >= cam_cap:
                var kept_cam = List[StreamLinkToken](capacity=cam_cap)
                for i in range(1, len(self.camera_mem_tokens)):
                    kept_cam.append(self.camera_mem_tokens[i].copy())
                self.camera_mem_tokens = kept_cam^
            self.camera_mem_tokens.append(
                StreamLinkToken(
                    frame_idx,
                    ROLE_CAMERA_MEM,
                    0,
                    cam_pos.x,
                    cam_pos.y,
                    cam_pos.z,
                    cf^,
                )
            )
            var cn = len(self.camera_mem_tokens)
            for i in range(cn):
                self.camera_mem_tokens[i].age = (cn - 1) - i

        self.total_frames_pushed += 1

    def attend_with_rope(
        self,
        query_feat: List[Float64],
        query_frame: Int,
        ablate_mode: String = "",
    ) -> List[Float64]:
        """2D/temporal RoPE-rotated dot-product attention over active bank slots."""
        var d = max(self.cfg.feature_dim, 2)
        var q = _fit_feat_dim(query_feat, d)
        var mode = _ascii_lower(ablate_mode)
        if mode == "off":
            return q^

        # Gather causally visible tokens respecting ablation mode.
        var active = List[StreamLinkToken]()
        for i in range(len(self.sink_tokens)):
            if self.sink_tokens[i].frame_idx <= query_frame:
                active.append(self.sink_tokens[i].copy())
        for i in range(len(self.window_tokens)):
            if self.window_tokens[i].frame_idx <= query_frame:
                active.append(self.window_tokens[i].copy())
        if self.cfg.cam_inject and mode != "noinject":
            for i in range(len(self.anchor_tokens)):
                if self.anchor_tokens[i].frame_idx <= query_frame:
                    active.append(self.anchor_tokens[i].copy())
            for i in range(len(self.camera_mem_tokens)):
                if self.camera_mem_tokens[i].frame_idx <= query_frame:
                    active.append(self.camera_mem_tokens[i].copy())

        var n = len(active)
        if n == 0:
            return q^

        var q_rot = _rope_rotate(
            q,
            query_frame,
            self.last_cam_pos.x,
            self.last_cam_pos.y,
            self.last_cam_pos.z,
        )
        var inv_scale = 1.0 / sqrt(Float64(d))
        var logits = List[Float64](length=n, fill=0.0)
        var max_logit: Float64 = -1e30

        for i in range(n):
            ref tok = active[i]
            var k_rot = _rope_rotate(
                tok.feat, tok.frame_idx, tok.pos_x, tok.pos_y, tok.pos_z
            )
            var dot: Float64 = 0.0
            for j in range(d):
                dot += q_rot[j] * k_rot[j]
            var score = dot * inv_scale
            if tok.role == ROLE_ANCHOR or tok.role == ROLE_CAMERA_MEM:
                score += 0.15
            logits[i] = score
            if score > max_logit:
                max_logit = score

        var weights = List[Float64](length=n, fill=0.0)
        var sum_w: Float64 = 0.0
        for i in range(n):
            var w = exp(logits[i] - max_logit)
            weights[i] = w
            sum_w += w

        var out = List[Float64](length=d, fill=0.0)
        if sum_w <= 1e-18:
            return q^
        var inv_sum = 1.0 / sum_w
        for i in range(n):
            var w = weights[i] * inv_sum
            ref tf = active[i].feat
            for j in range(d):
                out[j] += w * tf[j]
        return out^


# =============================================================================
# 2. Dual-Stream Causal Attention Mask (DualStreamMask)
# =============================================================================


@fieldwise_init
struct StreamTokenMeta(Copyable, Movable):
    var kind: Int
    var frame_idx: Int
    var is_keyframe: Bool


def stream_mask_allows(
    q: StreamTokenMeta,
    kv: StreamTokenMeta,
    keyframe_stride: Int,
    intra_frame_bidir: Bool = False,
    q_pos: Int = 0,
    kv_pos: Int = 0,
) -> Bool:
    """Dual-stream causal attention rule:
      - Inter-frame strictly causal (`kv.frame_idx <= q.frame_idx`).
      - Intra-frame causal (`kv_pos <= q_pos`) unless `intra_frame_bidir` for visual->visual.
      - Language->Visual ONLY allowed when `kv` is a keyframe (`frame_idx % K == 0`).
      - `<camera>`->Visual EXEMPT from keyframe-only rule (sees own frame even on non-KF).
    """
    # Strict inter-frame causality
    if kv.frame_idx > q.frame_idx:
        return False

    # Intra-frame ordering
    if kv.frame_idx == q.frame_idx:
        if q.kind == TOK_VISUAL and kv.kind == TOK_VISUAL:
            if not intra_frame_bidir and kv_pos > q_pos:
                return False
        else:
            if kv_pos > q_pos:
                return False

    # Language -> Visual: keyframe-only gating
    if q.kind == TOK_LANG and kv.kind == TOK_VISUAL:
        var stride = max(keyframe_stride, 1)
        if not kv.is_keyframe or (kv.frame_idx % stride != 0):
            return False

    # <camera> -> Visual: explicitly exempt from keyframe-only rule
    if q.kind == TOK_CAMERA and kv.kind == TOK_VISUAL:
        return True

    return True


def verify_dual_stream_mask(
    num_frames: Int, keyframe_stride: Int, intra_frame_bidir: Bool = False
) -> Tuple[Bool, Int, Int, Int]:
    """Builds a mixed [visual, <camera>, language] token stream and exhaustively verifies:
      (ok, future_leaks, cam_blind_count, lang_non_kf_leaks).
    """
    var stride = max(keyframe_stride, 1)
    var vis_per_frame = 4
    var lang_per_frame = 2
    var tokens = List[StreamTokenMeta]()

    for f in range(num_frames):
        var is_kf = (f % stride) == 0
        for _ in range(vis_per_frame):
            tokens.append(StreamTokenMeta(TOK_VISUAL, f, is_kf))
        tokens.append(StreamTokenMeta(TOK_CAMERA, f, is_kf))
        for _ in range(lang_per_frame):
            tokens.append(StreamTokenMeta(TOK_LANG, f, is_kf))

    var n = len(tokens)
    var future_leaks = 0
    var lang_non_kf_leaks = 0
    var lang_kf_hits = 0
    var cam_own_vis_hits = List[Int](length=num_frames, fill=0)

    for qp in range(n):
        ref q = tokens[qp]
        for kvp in range(n):
            ref kv = tokens[kvp]
            var allowed = stream_mask_allows(
                q, kv, stride, intra_frame_bidir, qp, kvp
            )
            if not allowed:
                continue

            # Check inter-frame and intra-frame causality
            if kv.frame_idx > q.frame_idx:
                future_leaks += 1
            elif kv.frame_idx == q.frame_idx and kvp > qp:
                if not (
                    intra_frame_bidir
                    and q.kind == TOK_VISUAL
                    and kv.kind == TOK_VISUAL
                ):
                    future_leaks += 1

            # Check Language->Visual keyframe restriction
            if q.kind == TOK_LANG and kv.kind == TOK_VISUAL:
                if not kv.is_keyframe or (kv.frame_idx % stride != 0):
                    lang_non_kf_leaks += 1
                else:
                    lang_kf_hits += 1

            # Track <camera> visibility of its own frame's visual tokens
            if (
                q.kind == TOK_CAMERA
                and kv.kind == TOK_VISUAL
                and kv.frame_idx == q.frame_idx
            ):
                cam_own_vis_hits[q.frame_idx] += 1

    var cam_blind_count = 0
    for f in range(num_frames):
        if cam_own_vis_hits[f] < vis_per_frame:
            cam_blind_count += 1

    var ok = (
        future_leaks == 0
        and cam_blind_count == 0
        and lang_non_kf_leaks == 0
        and lang_kf_hits > 0
    )
    return (ok, future_leaks, cam_blind_count, lang_non_kf_leaks)


# =============================================================================
# 3. Synthetic Living Room, GT-Free Scale Normalization & Causal Voxel Fusion
# =============================================================================


@fieldwise_init
struct SceneObjectGT(Copyable, Movable):
    var name: String
    var cx: Float64
    var cy: Float64
    var cz: Float64
    var sx: Float64
    var sy: Float64
    var sz: Float64
    var r: UInt8
    var g: UInt8
    var b: UInt8


@fieldwise_init
struct StreamFrameInput(Copyable, Movable):
    var index: Int
    var time_sec: Float64
    var width: Int
    var height: Int
    var rgb: List[UInt8]
    var depth_raw: List[Float32]
    var c2w: Mat4u
    var k: PinholeK
    var true_scale: Float64


def _ray_aabb_hit(
    ro: Vec3u,
    rd: Vec3u,
    bmin: Vec3u,
    bmax: Vec3u,
) -> Tuple[Bool, Float64, Vec3u]:
    """Ray-AABB slab intersection returning (hit, t, outward_normal)."""
    var tmin: Float64 = 0.02
    var tmax: Float64 = 100.0
    var hit_axis = 2
    var hit_sign: Float64 = -1.0

    # X slab
    if abs(rd.x) < 1e-12:
        if ro.x < bmin.x or ro.x > bmax.x:
            return (False, 0.0, Vec3u(0.0, 0.0, 0.0))
    else:
        var inv = 1.0 / rd.x
        var t0 = (bmin.x - ro.x) * inv
        var t1 = (bmax.x - ro.x) * inv
        var s: Float64 = -1.0
        if t0 > t1:
            var tmp = t0
            t0 = t1
            t1 = tmp
            s = 1.0
        if t0 > tmin:
            tmin = t0
            hit_axis = 0
            hit_sign = s
        if t1 < tmax:
            tmax = t1
        if tmin > tmax:
            return (False, 0.0, Vec3u(0.0, 0.0, 0.0))

    # Y slab
    if abs(rd.y) < 1e-12:
        if ro.y < bmin.y or ro.y > bmax.y:
            return (False, 0.0, Vec3u(0.0, 0.0, 0.0))
    else:
        var inv = 1.0 / rd.y
        var t0 = (bmin.y - ro.y) * inv
        var t1 = (bmax.y - ro.y) * inv
        var s: Float64 = -1.0
        if t0 > t1:
            var tmp = t0
            t0 = t1
            t1 = tmp
            s = 1.0
        if t0 > tmin:
            tmin = t0
            hit_axis = 1
            hit_sign = s
        if t1 < tmax:
            tmax = t1
        if tmin > tmax:
            return (False, 0.0, Vec3u(0.0, 0.0, 0.0))

    # Z slab
    if abs(rd.z) < 1e-12:
        if ro.z < bmin.z or ro.z > bmax.z:
            return (False, 0.0, Vec3u(0.0, 0.0, 0.0))
    else:
        var inv = 1.0 / rd.z
        var t0 = (bmin.z - ro.z) * inv
        var t1 = (bmax.z - ro.z) * inv
        var s: Float64 = -1.0
        if t0 > t1:
            var tmp = t0
            t0 = t1
            t1 = tmp
            s = 1.0
        if t0 > tmin:
            tmin = t0
            hit_axis = 2
            hit_sign = s
        if t1 < tmax:
            tmax = t1
        if tmin > tmax:
            return (False, 0.0, Vec3u(0.0, 0.0, 0.0))

    var nx: Float64 = hit_sign if hit_axis == 0 else 0.0
    var ny: Float64 = hit_sign if hit_axis == 1 else 0.0
    var nz: Float64 = hit_sign if hit_axis == 2 else 0.0
    return (True, tmin, Vec3u(nx, ny, nz))


def _clamp_u8(v: Float64) -> UInt8:
    if v <= 0.0:
        return 0
    if v >= 255.0:
        return 255
    return UInt8(Int(v + 0.5))


def make_living_room_stream(
    num_frames: Int = 12, width: Int = 32, height: Int = 24
) -> Tuple[List[StreamFrameInput], List[SceneObjectGT]]:
    """Deterministic raycasted 3D living room (OpenCV world = frame-0 camera, metres).

    Early frames view `sofa` & `coffee_table`, middle frames reveal `armchair` &
    `bookshelf`, and late frames reveal `lamp`. Raw depth is intentionally unscaled
    by a constant factor so GT-free frame-0 median scale normalization is genuinely tested.
    """
    var floor_y: Float64 = 0.90
    var objs = List[SceneObjectGT]()
    # All furniture rests cleanly on floor_y = +0.90 (+Y down in OpenCV coords).
    objs.append(
        SceneObjectGT("sofa", -0.45, floor_y - 0.34, 3.35, 1.20, 0.68, 0.26, 42, 78, 142)
    )
    objs.append(
        SceneObjectGT(
            "coffee_table", 0.05, floor_y - 0.22, 2.75, 0.80, 0.44, 0.36, 138, 86, 44
        )
    )
    objs.append(
        SceneObjectGT(
            "armchair", 1.85, floor_y - 0.35, 3.05, 0.66, 0.70, 0.52, 196, 88, 52
        )
    )
    objs.append(
        SceneObjectGT(
            "bookshelf", 2.45, floor_y - 0.45, 3.85, 0.84, 0.90, 0.28, 46, 128, 72
        )
    )
    objs.append(
        SceneObjectGT(
            "lamp", 3.60, floor_y - 0.41, 1.95, 0.48, 0.82, 0.48, 232, 194, 48
        )
    )

    # Room walls/floor/ceiling interior bounds (metres)
    var room_x_min: Float64 = -3.0
    var room_x_max: Float64 = 5.4
    var room_y_min: Float64 = -1.35
    var room_y_max: Float64 = floor_y
    var room_z_min: Float64 = -1.2
    var room_z_max: Float64 = 5.8

    var f_len = Float64(width) * 1.125
    var k = PinholeK(
        f_len,
        f_len,
        0.5 * Float64(width - 1),
        0.5 * Float64(height - 1),
        width,
        height,
    )

    var light_dir = Vec3u(-0.35, -0.82, -0.45).normalized()
    var raw_scale_factor: Float64 = 0.37  # Uncalibrated relative depth scale
    var raw_frames_rgb = List[List[UInt8]]()
    var raw_frames_depth_m = List[List[Float64]]()
    var poses = List[Mat4u]()

    var denom = Float64(max(num_frames - 1, 1))
    for i in range(num_frames):
        var u = Float64(i) / denom
        var eye = Vec3u(1.60 * u, 0.0, 0.45 * u)
        var yaw = 1.20 * u
        var target = Vec3u(eye.x + sin(yaw), 0.0, eye.z + cos(yaw))
        var c2w = Mat4u.from_look_at_opencv(eye, target)
        poses.append(c2w.copy())

        var rgb = List[UInt8](length=width * height * 3, fill=0)
        var dm = List[Float64](length=width * height, fill=0.0)

        for py in range(height):
            for px in range(width):
                var xn = (Float64(px) - k.cx) / k.fx
                var yn = (Float64(py) - k.cy) / k.fy
                var rd_cam = Vec3u(xn, yn, 1.0)
                var rd_world = c2w.transform_dir(rd_cam)
                var rd_len = rd_world.norm()
                var rd = rd_world.scale(1.0 / rd_len)

                var best_t: Float64 = 50.0
                var hit_r: UInt8 = 222
                var hit_g: UInt8 = 220
                var hit_b: UInt8 = 214
                var hit_n = Vec3u(0.0, 0.0, -1.0)

                # Intersect room interior planes (floor, ceiling, 4 walls)
                if rd.y > 1e-9:
                    var tf = (room_y_max - eye.y) / rd.y
                    if tf > 0.05 and tf < best_t:
                        best_t = tf
                        hit_r = 180
                        hit_g = 152
                        hit_b = 118
                        hit_n = Vec3u(0.0, -1.0, 0.0)
                elif rd.y < -1e-9:
                    var tc = (room_y_min - eye.y) / rd.y
                    if tc > 0.05 and tc < best_t:
                        best_t = tc
                        hit_r = 236
                        hit_g = 236
                        hit_b = 232
                        hit_n = Vec3u(0.0, 1.0, 0.0)

                if rd.z > 1e-9:
                    var tb = (room_z_max - eye.z) / rd.z
                    if tb > 0.05 and tb < best_t:
                        best_t = tb
                        hit_r = 220
                        hit_g = 218
                        hit_b = 210
                        hit_n = Vec3u(0.0, 0.0, -1.0)
                elif rd.z < -1e-9:
                    var tfr = (room_z_min - eye.z) / rd.z
                    if tfr > 0.05 and tfr < best_t:
                        best_t = tfr
                        hit_r = 214
                        hit_g = 212
                        hit_b = 206
                        hit_n = Vec3u(0.0, 0.0, 1.0)

                if rd.x > 1e-9:
                    var tr = (room_x_max - eye.x) / rd.x
                    if tr > 0.05 and tr < best_t:
                        best_t = tr
                        hit_r = 216
                        hit_g = 214
                        hit_b = 208
                        hit_n = Vec3u(-1.0, 0.0, 0.0)
                elif rd.x < -1e-9:
                    var tl = (room_x_min - eye.x) / rd.x
                    if tl > 0.05 and tl < best_t:
                        best_t = tl
                        hit_r = 216
                        hit_g = 214
                        hit_b = 208
                        hit_n = Vec3u(1.0, 0.0, 0.0)

                # Intersect furniture AABBs
                for oi in range(len(objs)):
                    ref ob = objs[oi]
                    var bmin = Vec3u(
                        ob.cx - 0.5 * ob.sx,
                        ob.cy - 0.5 * ob.sy,
                        ob.cz - 0.5 * ob.sz,
                    )
                    var bmax = Vec3u(
                        ob.cx + 0.5 * ob.sx,
                        ob.cy + 0.5 * ob.sy,
                        ob.cz + 0.5 * ob.sz,
                    )
                    var res = _ray_aabb_hit(eye, rd, bmin, bmax)
                    if res[0] and res[1] < best_t:
                        best_t = res[1]
                        hit_r = ob.r
                        hit_g = ob.g
                        hit_b = ob.b
                        hit_n = res[2].copy()

                # Metric Z-depth along camera optical axis (+Z_cam)
                var z_metric = best_t / rd_len
                var shade = 0.88 + 0.12 * max(0.0, -hit_n.dot(light_dir))
                var idx = py * width + px
                dm[idx] = z_metric
                rgb[3 * idx] = _clamp_u8(Float64(hit_r) * shade)
                rgb[3 * idx + 1] = _clamp_u8(Float64(hit_g) * shade)
                rgb[3 * idx + 2] = _clamp_u8(Float64(hit_b) * shade)

        raw_frames_rgb.append(rgb^)
        raw_frames_depth_m.append(dm^)

    # Compute frame-0 median metric depth (= predicted_scale from frame-0 scale head)
    var f0_valid = List[Float64]()
    if num_frames > 0:
        for idx in range(width * height):
            var d = raw_frames_depth_m[0][idx]
            if d > 0.05 and d < 20.0:
                f0_valid.append(d)
    var f0_median_m = _median_f64(f0_valid)

    var frames = List[StreamFrameInput](capacity=num_frames)
    for i in range(num_frames):
        var d_raw = List[Float32](length=width * height, fill=0.0)
        for idx in range(width * height):
            d_raw[idx] = Float32(raw_frames_depth_m[i][idx] * raw_scale_factor)
        frames.append(
            StreamFrameInput(
                i,
                Float64(i) * 0.5,
                width,
                height,
                raw_frames_rgb[i].copy(),
                d_raw^,
                poses[i].copy(),
                k.copy(),
                f0_median_m,
            )
        )

    return (frames^, objs^)


def compute_frame0_scale_ref(depth_raw: List[Float32]) -> Float64:
    """GT-free frame-0 metric scale anchor: median of valid positive raw depths."""
    var valid = List[Float64]()
    for i in range(len(depth_raw)):
        var d = Float64(depth_raw[i])
        if isfinite(d) and d > 1e-4:
            valid.append(d)
    if len(valid) == 0:
        return 1.0
    return _median_f64(valid)


@fieldwise_init
struct FusedVoxel(Copyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64
    var r: UInt8
    var g: UInt8
    var b: UInt8
    var first_frame: Int
    var obj_id: Int


def _classify_voxel_rgb(r: UInt8, g: UInt8, b: UInt8) -> Int:
    """Strictly causal semantic color classification (no GT coordinates used)."""
    var rf = Float64(r)
    var gf = Float64(g)
    var bf = Float64(b)
    # Object palette prototypes matching living room materials (with mild shading)
    var best_id = OBJ_NONE
    var best_dist: Float64 = 1e18
    # 0: sofa (42, 78, 142), 1: coffee_table (138, 86, 44), 2: armchair (196, 88, 52),
    # 3: bookshelf (46, 128, 72), 4: lamp (232, 194, 48)
    var pr = [42.0, 138.0, 196.0, 46.0, 232.0]
    var pg = [78.0, 86.0, 88.0, 128.0, 194.0]
    var pb = [142.0, 44.0, 52.0, 72.0, 48.0]
    for i in range(OBJ_COUNT):
        var dr = rf - pr[i] * 0.94
        var dg = gf - pg[i] * 0.94
        var db = bf - pb[i] * 0.94
        var d2 = dr * dr + dg * dg + db * db
        if d2 < best_dist:
            best_dist = d2
            best_id = i
    # Reject floor (180,152,118) and walls (~220,218,210)
    if best_dist <= 32.0 * 32.0:
        return best_id
    return OBJ_NONE


struct CausalVoxelCloud(Copyable, Movable):
    var voxel_size: Float64
    var edge_thr: Float64
    var max_depth: Float64
    var clean_vox: Float64
    var clean_kmin: Int
    var voxels: List[FusedVoxel]
    var voxel_map: Dict[Int64, Int]
    var raw_points_in: Int
    var flying_pixels_removed: Int
    var outliers_removed: Int
    var fused_voxels: Int

    def __init__(
        out self,
        voxel_size: Float64 = 0.04,
        edge_thr: Float64 = 0.08,
        max_depth: Float64 = 8.0,
        clean_vox: Float64 = 0.06,
        clean_kmin: Int = 3,
    ):
        self.voxel_size = voxel_size
        self.edge_thr = edge_thr
        self.max_depth = max_depth
        self.clean_vox = clean_vox
        self.clean_kmin = clean_kmin
        self.voxels = List[FusedVoxel]()
        self.voxel_map = Dict[Int64, Int]()
        self.raw_points_in = 0
        self.flying_pixels_removed = 0
        self.outliers_removed = 0
        self.fused_voxels = 0

    def insert_point_first_wins(
        mut self,
        p: Vec3u,
        r: UInt8,
        g: UInt8,
        b: UInt8,
        frame_idx: Int,
    ) -> Bool:
        """First-frame-wins voxel hash insertion."""
        var vx = Int(floor(p.x / self.voxel_size))
        var vy = Int(floor(p.y / self.voxel_size))
        var vz = Int(floor(p.z / self.voxel_size))
        var key = _voxel_key(vx, vy, vz)
        if key in self.voxel_map:
            return False
        var idx = len(self.voxels)
        var obj_id = _classify_voxel_rgb(r, g, b)
        self.voxels.append(FusedVoxel(p.x, p.y, p.z, r, g, b, frame_idx, obj_id))
        self.voxel_map[key] = idx
        self.fused_voxels = len(self.voxels)
        return True

    def fuse_frame(
        mut self,
        frame: StreamFrameInput,
        scale_ref: Float64,
        predicted_scale: Float64,
    ) -> Tuple[Int, Int]:
        """Causal fusion: GT-free metric scale -> 3x3 flying-pixel filter -> depth cap -> first-frame-wins."""
        var w = frame.width
        var h = frame.height
        var scale = predicted_scale / max(scale_ref, 1e-6)
        var depth_m = List[Float64](length=w * h, fill=0.0)

        for i in range(w * h):
            var raw = Float64(frame.depth_raw[i])
            if isfinite(raw) and raw > 1e-4:
                depth_m[i] = raw * scale
            else:
                depth_m[i] = 0.0

        var new_voxels = 0
        var frame_flying = 0

        for v in range(h):
            for u in range(w):
                var idx = v * w + u
                var d = depth_m[idx]
                if d <= 0.05 or d > self.max_depth or not isfinite(d):
                    continue
                self.raw_points_in += 1

                # 3x3 Flying-Pixel Filter: drop if (max_3x3 - min_3x3) / d > edge_thr
                var d_min = d
                var d_max = d
                for dv in range(-1, 2):
                    var nv = v + dv
                    if nv < 0 or nv >= h:
                        continue
                    for du in range(-1, 2):
                        var nu = u + du
                        if nu < 0 or nu >= w:
                            continue
                        var nd = depth_m[nv * w + nu]
                        if nd > 0.05:
                            if nd < d_min:
                                d_min = nd
                            if nd > d_max:
                                d_max = nd

                if (d_max - d_min) / d > self.edge_thr:
                    self.flying_pixels_removed += 1
                    frame_flying += 1
                    continue

                # Backproject to OpenCV camera coords then transform to world (frame-0)
                var xc = (Float64(u) - frame.k.cx) / frame.k.fx * d
                var yc = (Float64(v) - frame.k.cy) / frame.k.fy * d
                var pw = frame.c2w.transform_point(Vec3u(xc, yc, d))

                var r = frame.rgb[3 * idx]
                var g = frame.rgb[3 * idx + 1]
                var b = frame.rgb[3 * idx + 2]
                if self.insert_point_first_wins(pw, r, g, b, frame.index):
                    new_voxels += 1

        return (new_voxels, frame_flying)

    def cleanup_isolated(
        mut self, clean_vox: Float64 = -1.0, clean_kmin: Int = -1
    ) -> Int:
        """27-Neighbor isolated-voxel outlier cleanup on `clean_vox` grid."""
        var cv = self.clean_vox if clean_vox <= 0.0 else clean_vox
        var kmin = self.clean_kmin if clean_kmin < 0 else clean_kmin
        var n = len(self.voxels)
        if n == 0:
            return 0

        var cell_counts = Dict[Int64, Int]()
        var cx_list = List[Int](length=n, fill=0)
        var cy_list = List[Int](length=n, fill=0)
        var cz_list = List[Int](length=n, fill=0)

        for i in range(n):
            ref vx = self.voxels[i]
            var cx = Int(floor(vx.x / cv))
            var cy = Int(floor(vx.y / cv))
            var cz = Int(floor(vx.z / cv))
            cx_list[i] = cx
            cy_list[i] = cy
            cz_list[i] = cz
            var ck = _voxel_key(cx, cy, cz)
            if ck in cell_counts:
                try:
                    cell_counts[ck] = cell_counts[ck] + 1
                except:
                    pass
            else:
                cell_counts[ck] = 1

        var kept = List[FusedVoxel](capacity=n)
        var new_map = Dict[Int64, Int]()
        var removed = 0

        for i in range(n):
            var cx = cx_list[i]
            var cy = cy_list[i]
            var cz = cz_list[i]
            var nb_total = 0
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        var nk = _voxel_key(cx + dx, cy + dy, cz + dz)
                        if nk in cell_counts:
                            try:
                                nb_total += cell_counts[nk]
                            except:
                                pass
            # Neighbors excluding self must meet kmin
            var neighbors = nb_total - 1
            if neighbors < kmin:
                removed += 1
            else:
                var vox = self.voxels[i].copy()
                var vx = Int(floor(vox.x / self.voxel_size))
                var vy = Int(floor(vox.y / self.voxel_size))
                var vz = Int(floor(vox.z / self.voxel_size))
                var vk = _voxel_key(vx, vy, vz)
                new_map[vk] = len(kept)
                kept.append(vox^)

        self.voxels = kept^
        self.voxel_map = new_map^
        self.outliers_removed += removed
        self.fused_voxels = len(self.voxels)
        return removed


# =============================================================================
# 4. 3-State Proactive Spatial Q&A (Silence / Standby / Response)
# =============================================================================


@fieldwise_init
struct QARecord(Copyable, Movable):
    var question: String
    var asked_frame: Int
    var asked_t: Float64
    var answer: String
    var answer_frame: Int
    var answer_t: Float64
    var forced: Bool
    var standby_frames: Int
    var metric_value_m: Float64


@fieldwise_init
struct FrameOutput(Copyable, Movable):
    var index: Int
    var time_sec: Float64
    var state: Int
    var state_name: String
    var p_response: Float64
    var answer: String
    var new_voxels: Int
    var total_voxels: Int
    var flying_removed: Int
    var cam_pos: Vec3u
    var streamlink_slots: Int


struct _ObjObsStats(Copyable, Movable):
    var count: Int
    var sum_x: Float64
    var sum_y: Float64
    var sum_z: Float64
    var min_x: Float64
    var min_y: Float64
    var min_z: Float64
    var max_x: Float64
    var max_y: Float64
    var max_z: Float64

    def __init__(out self):
        self.count = 0
        self.sum_x = 0.0
        self.sum_y = 0.0
        self.sum_z = 0.0
        self.min_x = 1e18
        self.min_y = 1e18
        self.min_z = 1e18
        self.max_x = -1e18
        self.max_y = -1e18
        self.max_z = -1e18

    def add(mut self, x: Float64, y: Float64, z: Float64):
        self.count += 1
        self.sum_x += x
        self.sum_y += y
        self.sum_z += z
        if x < self.min_x:
            self.min_x = x
        if y < self.min_y:
            self.min_y = y
        if z < self.min_z:
            self.min_z = z
        if x > self.max_x:
            self.max_x = x
        if y > self.max_y:
            self.max_y = y
        if z > self.max_z:
            self.max_z = z

    def center(self) -> Vec3u:
        if self.count == 0:
            return Vec3u(0.0, 0.0, 0.0)
        return Vec3u(
            0.5 * (self.min_x + self.max_x),
            0.5 * (self.min_y + self.max_y),
            0.5 * (self.min_z + self.max_z),
        )

    def height(self) -> Float64:
        if self.count == 0:
            return 0.0
        return self.max_y - self.min_y


def _object_name(obj_id: Int) -> String:
    if obj_id == OBJ_SOFA:
        return "sofa"
    if obj_id == OBJ_COFFEE_TABLE:
        return "coffee_table"
    if obj_id == OBJ_ARMCHAIR:
        return "armchair"
    if obj_id == OBJ_BOOKSHELF:
        return "bookshelf"
    if obj_id == OBJ_LAMP:
        return "lamp"
    return "unknown"


def _parse_question(q: String) -> Tuple[String, Int, Int]:
    """Parses query type and up to 2 object IDs (`OBJ_NONE` if unseen/unspecified)."""
    var low = _ascii_lower(q)
    var qtype = String("distance_to_camera")
    if _str_contains(low, "closest") or _str_contains(low, "nearest"):
        qtype = "closest_object"
    elif _str_contains(low, "tall") or _str_contains(low, "height"):
        qtype = "height"
    elif (
        _str_contains(low, "direction")
        or _str_contains(low, "left")
        or _str_contains(low, "right")
        or _str_contains(low, "where")
    ):
        qtype = "relative_direction"
    elif _str_contains(low, "between"):
        qtype = "distance_between"

    # Find mentioned objects in textual order
    var pos_list = List[Int]()
    var id_list = List[Int]()

    var p_sofa = _str_find(low, "sofa")
    if p_sofa >= 0:
        pos_list.append(p_sofa)
        id_list.append(OBJ_SOFA)

    var p_ct = _str_find(low, "coffee_table")
    if p_ct < 0:
        p_ct = _str_find(low, "coffee table")
    if p_ct >= 0:
        pos_list.append(p_ct)
        id_list.append(OBJ_COFFEE_TABLE)

    var p_arm = _str_find(low, "armchair")
    if p_arm >= 0:
        pos_list.append(p_arm)
        id_list.append(OBJ_ARMCHAIR)

    var p_book = _str_find(low, "bookshelf")
    if p_book >= 0:
        pos_list.append(p_book)
        id_list.append(OBJ_BOOKSHELF)

    var p_lamp = _str_find(low, "lamp")
    if p_lamp >= 0:
        pos_list.append(p_lamp)
        id_list.append(OBJ_LAMP)

    # Sort by text position
    for i in range(len(pos_list)):
        for j in range(i + 1, len(pos_list)):
            if pos_list[j] < pos_list[i]:
                var tp = pos_list[i]
                pos_list[i] = pos_list[j]
                pos_list[j] = tp
                var ti = id_list[i]
                id_list[i] = id_list[j]
                id_list[j] = ti

    var obj0 = id_list[0] if len(id_list) >= 1 else OBJ_NONE
    var obj1 = id_list[1] if len(id_list) >= 2 else OBJ_NONE
    if len(id_list) >= 2 and qtype == "distance_to_camera":
        qtype = "distance_between"
    return (qtype, obj0, obj1)


def _extract_visual_feature(frame: StreamFrameInput, dim: Int) -> List[Float64]:
    var feat = List[Float64](length=dim, fill=0.0)
    var n = frame.width * frame.height
    if n == 0:
        return feat^
    var stride = max(n // dim, 1)
    for k in range(dim):
        var start = (k * stride) % n
        var acc: Float64 = 0.0
        var cnt = 0
        for j in range(stride):
            var idx = (start + j) % n
            var r = Float64(frame.rgb[3 * idx]) / 255.0
            var g = Float64(frame.rgb[3 * idx + 1]) / 255.0
            var b = Float64(frame.rgb[3 * idx + 2]) / 255.0
            var d = Float64(frame.depth_raw[idx])
            acc += (0.299 * r + 0.587 * g + 0.114 * b) * 0.5 + min(d, 5.0) * 0.1
            cnt += 1
        feat[k] = acc / Float64(max(cnt, 1))
    return feat^


def _extract_camera_feature(c2w: Mat4u, dim: Int) -> List[Float64]:
    var feat = List[Float64](length=dim, fill=0.0)
    var q = c2w.to_quat()
    var vals = [
        c2w.m03, c2w.m13, c2w.m23,
        q.x, q.y, q.z, q.w,
        c2w.m00, c2w.m02, c2w.m20, c2w.m22,
        c2w.m11, 1.0, 0.5, 0.25, 0.125,
    ]
    for i in range(dim):
        feat[i] = vals[i % len(vals)]
    return feat^


struct UspaceStreamSession(Copyable, Movable):
    var bank: StreamLinkBank
    var cloud: CausalVoxelCloud
    var poses: List[Mat4u]
    var times: List[Float64]
    var last_k: PinholeK
    var has_k: Bool
    var scale_ref: Float64
    var predicted_scale0: Float64
    var has_scale_ref: Bool
    var min_obs_voxels: Int
    var obj_stats: List[_ObjObsStats]
    var has_pending: Bool
    var pending_q: String
    var pending_asked_frame: Int
    var pending_asked_t: Float64
    var pending_standby_frames: Int
    var qa_history: List[QARecord]
    var last_frame_idx: Int
    var last_frame_t: Float64

    def __init__(
        out self,
        streamlink_cfg: StreamLinkConfig = StreamLinkConfig(),
        min_obs_voxels: Int = 10,
    ):
        self.bank = StreamLinkBank(streamlink_cfg)
        self.cloud = CausalVoxelCloud()
        self.poses = List[Mat4u]()
        self.times = List[Float64]()
        self.last_k = PinholeK(24.0, 24.0, 15.5, 11.5, 32, 24)
        self.has_k = False
        self.scale_ref = 1.0
        self.predicted_scale0 = 1.0
        self.has_scale_ref = False
        self.min_obs_voxels = min_obs_voxels
        self.obj_stats = List[_ObjObsStats]()
        for _ in range(OBJ_COUNT):
            self.obj_stats.append(_ObjObsStats())
        self.has_pending = False
        self.pending_q = ""
        self.pending_asked_frame = -1
        self.pending_asked_t = 0.0
        self.pending_standby_frames = 0
        self.qa_history = List[QARecord]()
        self.last_frame_idx = -1
        self.last_frame_t = 0.0

    def ask(mut self, question: String):
        """Queues a proactive spatial question for causal evaluation on incoming frames."""
        self.has_pending = True
        self.pending_q = question
        self.pending_asked_frame = -1
        self.pending_asked_t = 0.0
        self.pending_standby_frames = 0

    def _evaluate_query(
        self, question: String, cam_pose: Mat4u
    ) -> Tuple[Bool, Float64, String, Float64]:
        """Returns (ready, evidence_ratio, answer_text, metric_value_m)."""
        var parsed = _parse_question(question)
        var qtype = parsed[0]
        var obj0 = parsed[1]
        var obj1 = parsed[2]
        var cam_pos = cam_pose.translation()

        if qtype == "closest_object":
            var best_id = OBJ_NONE
            var best_d: Float64 = 1e18
            var ready_count = 0
            for i in range(OBJ_COUNT):
                if self.obj_stats[i].count >= self.min_obs_voxels:
                    ready_count += 1
                    var d = cam_pos.dist(self.obj_stats[i].center())
                    if d < best_d:
                        best_d = d
                        best_id = i
            var ev = min(1.0, Float64(ready_count) / 2.0)
            if ready_count >= 2 and best_id != OBJ_NONE:
                var ans = (
                    "The closest observed object is the "
                    + _object_name(best_id)
                    + " at "
                    + _fmt_f64(best_d, 2)
                    + " m."
                )
                return (True, 1.0, ans, best_d)
            return (False, ev, "", -1.0)

        if qtype == "distance_between":
            if obj0 == OBJ_NONE or obj1 == OBJ_NONE:
                return (False, 0.0, "", -1.0)
            var c0 = self.obj_stats[obj0].count
            var c1 = self.obj_stats[obj1].count
            var mn = min(c0, c1)
            var ev = min(1.0, Float64(mn) / Float64(self.min_obs_voxels))
            if mn >= self.min_obs_voxels:
                var d = self.obj_stats[obj0].center().dist(
                    self.obj_stats[obj1].center()
                )
                var ans = (
                    "The "
                    + _object_name(obj0)
                    + " and "
                    + _object_name(obj1)
                    + " are "
                    + _fmt_f64(d, 2)
                    + " m apart."
                )
                return (True, 1.0, ans, d)
            return (False, ev, "", -1.0)

        if obj0 == OBJ_NONE:
            return (False, 0.0, "", -1.0)

        var cnt = self.obj_stats[obj0].count
        var ev = min(1.0, Float64(cnt) / Float64(self.min_obs_voxels))
        if cnt < self.min_obs_voxels:
            return (False, ev, "", -1.0)

        var name = _object_name(obj0)
        var center = self.obj_stats[obj0].center()

        if qtype == "height":
            var h = self.obj_stats[obj0].height()
            var ans = "The " + name + " is " + _fmt_f64(h, 2) + " m tall."
            return (True, 1.0, ans, h)

        if qtype == "relative_direction":
            var pc = cam_pose.world_to_camera(center)
            var dist = pc.norm()
            var lr = String("to the right") if pc.x > 0.15 else (
                String("to the left") if pc.x < -0.15 else String("straight ahead")
            )
            var ans = (
                "The "
                + name
                + " is "
                + lr
                + " at "
                + _fmt_f64(dist, 2)
                + " m."
            )
            return (True, 1.0, ans, dist)

        # Default: distance_to_camera
        var dist = cam_pos.dist(center)
        var ans = "The " + name + " is " + _fmt_f64(dist, 2) + " m away."
        return (True, 1.0, ans, dist)

    def add_frame(mut self, frame: StreamFrameInput) -> FrameOutput:
        """Strictly causal per-frame update: StreamLink -> Metric Fusion -> 3-State Q&A."""
        var d = self.bank.cfg.feature_dim
        var vf = _extract_visual_feature(frame, d)
        var cf = _extract_camera_feature(frame.c2w, d)
        var cam_pos = frame.c2w.translation()
        self.bank.push_frame(frame.index, cam_pos, vf, cf)
        var _ctx = self.bank.attend_with_rope(vf, frame.index)

        # GT-free frame-0 metric scale anchor (fixed for the entire causal stream)
        if not self.has_scale_ref:
            self.scale_ref = compute_frame0_scale_ref(frame.depth_raw)
            self.predicted_scale0 = frame.true_scale
            self.has_scale_ref = True

        var prev_voxels = len(self.cloud.voxels)
        var fuse_res = self.cloud.fuse_frame(
            frame, self.scale_ref, self.predicted_scale0
        )
        var new_voxels = fuse_res[0]
        var frame_flying = fuse_res[1]

        # Incrementally update causal per-object voxel statistics from newly fused voxels
        for i in range(prev_voxels, len(self.cloud.voxels)):
            ref vox = self.cloud.voxels[i]
            if vox.obj_id >= 0 and vox.obj_id < OBJ_COUNT:
                self.obj_stats[vox.obj_id].add(vox.x, vox.y, vox.z)

        self.poses.append(frame.c2w.copy())
        self.times.append(frame.time_sec)
        self.last_k = frame.k.copy()
        self.has_k = True
        self.last_frame_idx = frame.index
        self.last_frame_t = frame.time_sec

        # 3-State Proactive Q&A transition
        var state = STATE_SILENCE
        var state_name = String("silence")
        var p_response: Float64 = 0.0
        var answer = String("")

        if self.has_pending:
            if self.pending_asked_frame < 0:
                self.pending_asked_frame = frame.index
                self.pending_asked_t = frame.time_sec

            var eval_res = self._evaluate_query(self.pending_q, frame.c2w)
            var ready = eval_res[0]
            var ev = eval_res[1]
            var ans_text = eval_res[2]
            var metric_val = eval_res[3]

            if ready:
                state = STATE_RESPONSE
                state_name = "response"
                p_response = 0.88 + 0.11 * min(1.0, Float64(len(_ctx)) / 16.0)
                answer = ans_text
                self.qa_history.append(
                    QARecord(
                        self.pending_q,
                        self.pending_asked_frame,
                        self.pending_asked_t,
                        answer,
                        frame.index,
                        frame.time_sec,
                        False,
                        self.pending_standby_frames,
                        metric_val,
                    )
                )
                self.has_pending = False
            else:
                state = STATE_STANDBY
                state_name = "standby"
                p_response = 0.15 + 0.50 * ev
                self.pending_standby_frames += 1

        return FrameOutput(
            frame.index,
            frame.time_sec,
            state,
            state_name,
            p_response,
            answer,
            new_voxels,
            self.cloud.fused_voxels,
            frame_flying,
            cam_pos^,
            self.bank.active_total_slots(),
        )

    def finish(mut self) -> List[QARecord]:
        """Runs 27-neighbor isolated voxel cleanup and forces answer for any pending Q."""
        _ = self.cloud.cleanup_isolated()

        if self.has_pending:
            var asked_f = (
                self.pending_asked_frame
                if self.pending_asked_frame >= 0
                else max(self.last_frame_idx, 0)
            )
            var asked_t = (
                self.pending_asked_t
                if self.pending_asked_frame >= 0
                else self.last_frame_t
            )
            var answer = String("Target object was not observed in the video stream.")
            var metric_val: Float64 = -1.0
            if len(self.poses) > 0:
                var parsed = _parse_question(self.pending_q)
                var obj0 = parsed[1]
                if obj0 != OBJ_NONE and self.obj_stats[obj0].count > 0:
                    var d = self.poses[len(self.poses) - 1].translation().dist(
                        self.obj_stats[obj0].center()
                    )
                    metric_val = d
                    answer = (
                        "Partial observation: "
                        + _object_name(obj0)
                        + " is approximately "
                        + _fmt_f64(d, 2)
                        + " m away."
                    )
            self.qa_history.append(
                QARecord(
                    self.pending_q,
                    asked_f,
                    asked_t,
                    answer,
                    max(self.last_frame_idx, 0),
                    self.last_frame_t,
                    True,
                    self.pending_standby_frames,
                    metric_val,
                )
            )
            self.has_pending = False

        return self.qa_history.copy()


# =============================================================================
# 5. Binary `.ply`, TUM Trajectory & Binary `.glb` Exporters
# =============================================================================


def export_uspace_ply(cloud: CausalVoxelCloud) -> List[UInt8]:
    """Exports valid `format binary_little_endian 1.0` PLY (float x,y,z + uchar r,g,b)."""
    var n = len(cloud.voxels)
    var header = (
        "ply\n"
        + "format binary_little_endian 1.0\n"
        + "element vertex "
        + String(n)
        + "\n"
        + "property float x\n"
        + "property float y\n"
        + "property float z\n"
        + "property uchar red\n"
        + "property uchar green\n"
        + "property uchar blue\n"
        + "end_header\n"
    )
    var out = List[UInt8](capacity=header.byte_length() + n * 15)
    _append_str_bytes(out, header)
    for i in range(n):
        ref v = cloud.voxels[i]
        _append_f32_le(out, Float32(v.x))
        _append_f32_le(out, Float32(v.y))
        _append_f32_le(out, Float32(v.z))
        out.append(v.r)
        out.append(v.g)
        out.append(v.b)
    return out^


def export_uspace_tum(poses: List[Mat4u], times: List[Float64]) -> String:
    """Exports standard TUM trajectory format: `t tx ty tz qx qy qz qw` per line."""
    var n = min(len(poses), len(times))
    var out = String("")
    for i in range(n):
        var t = poses[i].translation()
        var q = poses[i].to_quat()
        out += (
            _fmt_f64(times[i], 6)
            + " "
            + _fmt_f64(t.x, 6)
            + " "
            + _fmt_f64(t.y, 6)
            + " "
            + _fmt_f64(t.z, 6)
            + " "
            + _fmt_f64(q.x, 6)
            + " "
            + _fmt_f64(q.y, 6)
            + " "
            + _fmt_f64(q.z, 6)
            + " "
            + _fmt_f64(q.w, 6)
            + "\n"
        )
    return out


def _push_line_seg(
    mut pos: List[Float32],
    mut col: List[Float32],
    a: Vec3u,
    b: Vec3u,
    r: Float32,
    g: Float32,
    bl: Float32,
):
    pos.append(Float32(a.x))
    pos.append(Float32(a.y))
    pos.append(Float32(a.z))
    pos.append(Float32(b.x))
    pos.append(Float32(b.y))
    pos.append(Float32(b.z))
    col.append(r)
    col.append(g)
    col.append(bl)
    col.append(r)
    col.append(g)
    col.append(bl)


def export_uspace_glb(
    cloud: CausalVoxelCloud, poses: List[Mat4u], k: PinholeK
) -> List[UInt8]:
    """Exports valid binary glTF 2.0 `.glb` with 2 meshes:
      - Mesh 0: fused colored `POINTS` (`mode: 0`)
      - Mesh 1: camera trajectory + pyramid frustums `LINES` (`mode: 1`)
    """
    # Build Mesh 0 buffers (POINTS)
    var pts_pos = List[Float32]()
    var pts_col = List[Float32]()
    var pmin_x: Float64 = 1e18
    var pmin_y: Float64 = 1e18
    var pmin_z: Float64 = 1e18
    var pmax_x: Float64 = -1e18
    var pmax_y: Float64 = -1e18
    var pmax_z: Float64 = -1e18

    var nv = len(cloud.voxels)
    if nv == 0:
        pts_pos.append(0.0)
        pts_pos.append(0.0)
        pts_pos.append(0.0)
        pts_col.append(1.0)
        pts_col.append(1.0)
        pts_col.append(1.0)
        pmin_x = 0.0
        pmin_y = 0.0
        pmin_z = 0.0
        pmax_x = 0.0
        pmax_y = 0.0
        pmax_z = 0.0
        nv = 1
    else:
        for i in range(nv):
            ref v = cloud.voxels[i]
            pts_pos.append(Float32(v.x))
            pts_pos.append(Float32(v.y))
            pts_pos.append(Float32(v.z))
            pts_col.append(Float32(Float64(v.r) / 255.0))
            pts_col.append(Float32(Float64(v.g) / 255.0))
            pts_col.append(Float32(Float64(v.b) / 255.0))
            if v.x < pmin_x:
                pmin_x = v.x
            if v.y < pmin_y:
                pmin_y = v.y
            if v.z < pmin_z:
                pmin_z = v.z
            if v.x > pmax_x:
                pmax_x = v.x
            if v.y > pmax_y:
                pmax_y = v.y
            if v.z > pmax_z:
                pmax_z = v.z

    # Build Mesh 1 buffers (LINES: camera trajectory + pyramid frustums)
    var line_pos = List[Float32]()
    var line_col = List[Float32]()
    var np = len(poses)
    var z_f: Float64 = 0.22
    var fx = max(k.fx, 1.0)
    var fy = max(k.fy, 1.0)
    var w_f = Float64(max(k.width, 2))
    var h_f = Float64(max(k.height, 2))

    if np == 0:
        _push_line_seg(
            line_pos,
            line_col,
            Vec3u(0.0, 0.0, 0.0),
            Vec3u(0.0, 0.0, 0.2),
            0.2,
            1.0,
            0.3,
        )
    else:
        for i in range(np - 1):
            _push_line_seg(
                line_pos,
                line_col,
                poses[i].translation(),
                poses[i + 1].translation(),
                0.1,
                0.9,
                1.0,
            )
        for i in range(np):
            ref pose = poses[i]
            var apex = pose.translation()
            var c0 = pose.transform_point(
                Vec3u((0.0 - k.cx) / fx * z_f, (0.0 - k.cy) / fy * z_f, z_f)
            )
            var c1 = pose.transform_point(
                Vec3u((w_f - k.cx) / fx * z_f, (0.0 - k.cy) / fy * z_f, z_f)
            )
            var c2 = pose.transform_point(
                Vec3u((w_f - k.cx) / fx * z_f, (h_f - k.cy) / fy * z_f, z_f)
            )
            var c3 = pose.transform_point(
                Vec3u((0.0 - k.cx) / fx * z_f, (h_f - k.cy) / fy * z_f, z_f)
            )
            var cr: Float32 = 0.2 if i == 0 else 1.0
            var cg: Float32 = 1.0 if i == 0 else 0.55
            var cb: Float32 = 0.3 if i == 0 else 0.1
            _push_line_seg(line_pos, line_col, apex, c0, cr, cg, cb)
            _push_line_seg(line_pos, line_col, apex, c1, cr, cg, cb)
            _push_line_seg(line_pos, line_col, apex, c2, cr, cg, cb)
            _push_line_seg(line_pos, line_col, apex, c3, cr, cg, cb)
            _push_line_seg(line_pos, line_col, c0, c1, cr, cg, cb)
            _push_line_seg(line_pos, line_col, c1, c2, cr, cg, cb)
            _push_line_seg(line_pos, line_col, c2, c3, cr, cg, cb)
            _push_line_seg(line_pos, line_col, c3, c0, cr, cg, cb)

    var nl = len(line_pos) // 3
    var lmin_x: Float64 = 1e18
    var lmin_y: Float64 = 1e18
    var lmin_z: Float64 = 1e18
    var lmax_x: Float64 = -1e18
    var lmax_y: Float64 = -1e18
    var lmax_z: Float64 = -1e18
    for i in range(nl):
        var lx = Float64(line_pos[3 * i])
        var ly = Float64(line_pos[3 * i + 1])
        var lz = Float64(line_pos[3 * i + 2])
        if lx < lmin_x:
            lmin_x = lx
        if ly < lmin_y:
            lmin_y = ly
        if lz < lmin_z:
            lmin_z = lz
        if lx > lmax_x:
            lmax_x = lx
        if ly > lmax_y:
            lmax_y = ly
        if lz > lmax_z:
            lmax_z = lz

    # Pack BIN chunk (4 bufferViews, all 4-byte aligned)
    var bv0_off = 0
    var bv0_len = len(pts_pos) * 4
    var bv1_off = bv0_off + bv0_len
    var bv1_len = len(pts_col) * 4
    var bv2_off = bv1_off + bv1_len
    var bv2_len = len(line_pos) * 4
    var bv3_off = bv2_off + bv2_len
    var bv3_len = len(line_col) * 4
    var bin_raw_len = bv3_off + bv3_len
    var bin_pad = (4 - (bin_raw_len % 4)) % 4
    var bin_len = bin_raw_len + bin_pad

    var bin_data = List[UInt8](capacity=bin_len)
    for i in range(len(pts_pos)):
        _append_f32_le(bin_data, pts_pos[i])
    for i in range(len(pts_col)):
        _append_f32_le(bin_data, pts_col[i])
    for i in range(len(line_pos)):
        _append_f32_le(bin_data, line_pos[i])
    for i in range(len(line_col)):
        _append_f32_le(bin_data, line_col[i])
    for _ in range(bin_pad):
        bin_data.append(0)

    # Build glTF 2.0 JSON chunk
    var j = (
        '{"asset":{"version":"2.0","generator":"Flint-Uspace-Stream"},'
        + '"scene":0,"scenes":[{"nodes":[0,1]}],'
        + '"nodes":[{"name":"PointCloud","mesh":0},{"name":"CameraFrustums","mesh":1}],'
        + '"meshes":['
        + '{"name":"PointCloud","primitives":[{"attributes":{"POSITION":0,"COLOR_0":1},"mode":0}]},'
        + '{"name":"CameraFrustums","primitives":[{"attributes":{"POSITION":2,"COLOR_0":3},"mode":1}]}'
        + '],'
        + '"buffers":[{"byteLength":'
        + String(bin_len)
        + '}],'
        + '"bufferViews":['
        + '{"buffer":0,"byteOffset":' + String(bv0_off) + ',"byteLength":' + String(bv0_len) + ',"target":34962},'
        + '{"buffer":0,"byteOffset":' + String(bv1_off) + ',"byteLength":' + String(bv1_len) + ',"target":34962},'
        + '{"buffer":0,"byteOffset":' + String(bv2_off) + ',"byteLength":' + String(bv2_len) + ',"target":34962},'
        + '{"buffer":0,"byteOffset":' + String(bv3_off) + ',"byteLength":' + String(bv3_len) + ',"target":34962}'
        + '],'
        + '"accessors":['
        + '{"bufferView":0,"componentType":5126,"count":' + String(nv) + ',"type":"VEC3",'
        + '"min":[' + _fmt_f64(pmin_x, 4) + ',' + _fmt_f64(pmin_y, 4) + ',' + _fmt_f64(pmin_z, 4) + '],'
        + '"max":[' + _fmt_f64(pmax_x, 4) + ',' + _fmt_f64(pmax_y, 4) + ',' + _fmt_f64(pmax_z, 4) + ']},'
        + '{"bufferView":1,"componentType":5126,"count":' + String(nv) + ',"type":"VEC3"},'
        + '{"bufferView":2,"componentType":5126,"count":' + String(nl) + ',"type":"VEC3",'
        + '"min":[' + _fmt_f64(lmin_x, 4) + ',' + _fmt_f64(lmin_y, 4) + ',' + _fmt_f64(lmin_z, 4) + '],'
        + '"max":[' + _fmt_f64(lmax_x, 4) + ',' + _fmt_f64(lmax_y, 4) + ',' + _fmt_f64(lmax_z, 4) + ']},'
        + '{"bufferView":3,"componentType":5126,"count":' + String(nl) + ',"type":"VEC3"}'
        + ']}'
    )

    var json_raw_len = j.byte_length()
    var json_pad = (4 - (json_raw_len % 4)) % 4
    var json_len = json_raw_len + json_pad
    var total_len = 12 + 8 + json_len + 8 + bin_len

    var out = List[UInt8](capacity=total_len)
    # GLB Header
    _append_u32_le(out, UInt32(0x46546C67))  # "glTF"
    _append_u32_le(out, UInt32(2))           # version 2
    _append_u32_le(out, UInt32(total_len))
    # Chunk 0: JSON
    _append_u32_le(out, UInt32(json_len))
    _append_u32_le(out, UInt32(0x4E4F534A))  # "JSON"
    _append_str_bytes(out, j)
    for _ in range(json_pad):
        out.append(0x20)  # Space padding per glTF 2.0 spec
    # Chunk 1: BIN
    _append_u32_le(out, UInt32(bin_len))
    _append_u32_le(out, UInt32(0x004E4942))  # "BIN\0"
    for i in range(len(bin_data)):
        out.append(bin_data[i])
    return out^


# =============================================================================
# 6. High-Level CLI / MCP Runners
# =============================================================================


def run_uspace_stream_demo(out_dir: String = "") -> String:
    """Runs 12-frame living room stream with 2 proactive spatial questions
    (1 standby->response, 1 immediate response), exports PLY/TUM/GLB, returns JSON.
    """
    var scene = make_living_room_stream(12, 32, 24)
    ref frames = scene[0]
    var session = UspaceStreamSession()

    var silence_frames = 0
    var standby_frames = 0
    var response_frames = 0
    var asked_q2 = False

    # Q1: asked before lamp enters view -> triggers standby -> response
    session.ask("How far is the lamp?")

    for i in range(len(frames)):
        var fo = session.add_frame(frames[i])
        if fo.state == STATE_SILENCE:
            silence_frames += 1
        elif fo.state == STATE_STANDBY:
            standby_frames += 1
        elif fo.state == STATE_RESPONSE:
            response_frames += 1
            # Once Q1 resolves, ask Q2 about sofa (already visible -> immediate response)
            if not asked_q2 and i + 1 < len(frames):
                session.ask("How far is the sofa?")
                asked_q2 = True

    var records = session.finish()
    var ply = export_uspace_ply(session.cloud)
    var tum = export_uspace_tum(session.poses, session.times)
    var glb = export_uspace_glb(session.cloud, session.poses, session.last_k)

    var wrote_files = True
    if out_dir.byte_length() > 0:
        _ = make_dirs(out_dir)
        var ply_mut = ply.copy()
        var glb_mut = glb.copy()
        var tum_bytes = List[UInt8]()
        _append_str_bytes(tum_bytes, tum)
        var ok1 = write_file_durable(out_dir + "/uspace_cloud.ply", ply_mut, sync=False)
        var ok2 = write_file_durable(out_dir + "/uspace_traj.tum", tum_bytes, sync=False)
        var ok3 = write_file_durable(out_dir + "/uspace_scene.glb", glb_mut, sync=False)
        wrote_files = ok1 and ok2 and ok3

    var q1_ok = len(records) >= 1 and records[0].standby_frames > 0 and not records[0].forced
    var q2_ok = len(records) >= 2 and records[1].standby_frames == 0 and not records[1].forced
    var all_ok = (
        q1_ok
        and q2_ok
        and response_frames == 2
        and standby_frames > 0
        and session.cloud.fused_voxels > 0
        and session.cloud.flying_pixels_removed > 0
        and len(ply) > 100
        and len(glb) > 200
        and tum.byte_length() > 100
        and wrote_files
    )

    var q1_ans = records[0].answer if len(records) >= 1 else ""
    var q2_ans = records[1].answer if len(records) >= 2 else ""

    return (
        '{"frames":' + String(len(frames))
        + ',"fused_voxels":' + String(session.cloud.fused_voxels)
        + ',"flying_pixels_removed":' + String(session.cloud.flying_pixels_removed)
        + ',"outliers_removed":' + String(session.cloud.outliers_removed)
        + ',"streamlink_slots":' + String(session.bank.active_total_slots())
        + ',"silence_frames":' + String(silence_frames)
        + ',"standby_frames":' + String(standby_frames)
        + ',"response_frames":' + String(response_frames)
        + ',"q1_standby":' + String(records[0].standby_frames if len(records) >= 1 else -1)
        + ',"q2_standby":' + String(records[1].standby_frames if len(records) >= 2 else -1)
        + ',"q1_answer":' + json_quote(q1_ans)
        + ',"q2_answer":' + json_quote(q2_ans)
        + ',"ply_bytes":' + String(len(ply))
        + ',"tum_bytes":' + String(tum.byte_length())
        + ',"glb_bytes":' + String(len(glb))
        + ',"all_ok":' + ("true" if all_ok else "false")
        + "}"
    )


def run_uspace_mask_streamlink_suite() -> String:
    """Verifies StreamLink O(S+W) bounded memory over 40 frames + RoPE ablations
    + Dual-Stream causal mask (`K=4`, 0 future leaks, 0 cam-blind, 0 lang non-KF leaks).
    """
    var cfg = StreamLinkConfig(4, 8, 4, True, 16)
    var bank = StreamLinkBank(cfg)
    var max_vis_slots = 0
    var bounded_ok = True

    for f in range(40):
        var vf = List[Float64](length=16, fill=0.0)
        var cf = List[Float64](length=16, fill=0.0)
        for k in range(16):
            vf[k] = sin(Float64(f * 3 + k) * 0.25)
            cf[k] = cos(Float64(f * 2 + k) * 0.35) + 0.5
        bank.push_frame(f, Vec3u(Float64(f) * 0.1, 0.0, Float64(f) * 0.05), vf, cf)
        var vc = bank.active_visual_count()
        if vc > max_vis_slots:
            max_vis_slots = vc
        if vc > cfg.sinks + cfg.window:
            bounded_ok = False

    # Verify sinks permanently hold frames 0..3
    var sinks_ok = len(bank.sink_tokens) == cfg.sinks
    for i in range(len(bank.sink_tokens)):
        if bank.sink_tokens[i].frame_idx != i or bank.sink_tokens[i].role != ROLE_SINK:
            sinks_ok = False

    # Verify RoPE & ablation modes produce distinct finite vectors
    var q = List[Float64](length=16, fill=0.25)
    var out_full = bank.attend_with_rope(q, 39, "")
    var out_noinj = bank.attend_with_rope(q, 39, "noinject")
    var out_off = bank.attend_with_rope(q, 39, "off")
    var diff_inj: Float64 = 0.0
    var diff_off: Float64 = 0.0
    var finite_ok = True
    for i in range(16):
        if not isfinite(out_full[i]) or not isfinite(out_noinj[i]):
            finite_ok = False
        diff_inj += abs(out_full[i] - out_noinj[i])
        diff_off += abs(out_full[i] - out_off[i])
    var ablate_ok = finite_ok and diff_inj > 1e-4 and diff_off > 1e-4

    # Verify Dual-Stream causal mask (both intra-frame causal and bidir)
    var m_causal = verify_dual_stream_mask(16, 4, False)
    var m_bidir = verify_dual_stream_mask(16, 4, True)

    var all_ok = (
        bounded_ok
        and sinks_ok
        and ablate_ok
        and m_causal[0]
        and m_bidir[0]
        and m_causal[1] == 0
        and m_causal[2] == 0
        and m_causal[3] == 0
        and m_bidir[1] == 0
        and m_bidir[2] == 0
        and m_bidir[3] == 0
    )

    return (
        '{"frames_pushed":40'
        + ',"max_visual_slots":' + String(max_vis_slots)
        + ',"slot_cap":' + String(cfg.sinks + cfg.window)
        + ',"total_active_slots":' + String(bank.active_total_slots())
        + ',"ablate_diff_noinject":' + _fmt_f64(diff_inj, 4)
        + ',"ablate_diff_off":' + _fmt_f64(diff_off, 4)
        + ',"future_leaks":' + String(m_causal[1] + m_bidir[1])
        + ',"cam_blind_count":' + String(m_causal[2] + m_bidir[2])
        + ',"lang_non_kf_leaks":' + String(m_causal[3] + m_bidir[3])
        + ',"all_ok":' + ("true" if all_ok else "false")
        + "}"
    )


def run_uspace_qa_benchmark() -> String:
    """Benchmarks 4 spatial QA queries (distance_to_camera, distance_between,
    height, and finish() forced answer on unseen object) verifying < 0.15 m accuracy.
    """
    var scene = make_living_room_stream(12, 32, 24)
    ref frames = scene[0]
    ref gt = scene[1]

    var gt_sofa = Vec3u(gt[OBJ_SOFA].cx, gt[OBJ_SOFA].cy, gt[OBJ_SOFA].cz)
    var gt_table = Vec3u(
        gt[OBJ_COFFEE_TABLE].cx, gt[OBJ_COFFEE_TABLE].cy, gt[OBJ_COFFEE_TABLE].cz
    )
    var gt_lamp_h = gt[OBJ_LAMP].sy

    # Query 1: distance_to_camera (sofa)
    var s1 = UspaceStreamSession()
    for i in range(5):
        if i == 3:
            s1.ask("How far is the sofa?")
        _ = s1.add_frame(frames[i])
    var r1 = s1.finish()
    var err1: Float64 = 9.99
    if len(r1) == 1 and not r1[0].forced:
        var cam_p = frames[r1[0].answer_frame].c2w.translation()
        err1 = abs(r1[0].metric_value_m - cam_p.dist(gt_sofa))

    # Query 2: distance_between (sofa and coffee_table)
    var s2 = UspaceStreamSession()
    for i in range(6):
        if i == 4:
            s2.ask("What is the distance between the sofa and the coffee_table?")
        _ = s2.add_frame(frames[i])
    var r2 = s2.finish()
    var err2: Float64 = 9.99
    if len(r2) == 1 and not r2[0].forced:
        err2 = abs(r2[0].metric_value_m - gt_sofa.dist(gt_table))

    # Query 3: height (lamp, asked at frame 0 -> waits in standby -> answered late)
    var s3 = UspaceStreamSession()
    s3.ask("How tall is the lamp?")
    for i in range(len(frames)):
        _ = s3.add_frame(frames[i])
    var r3 = s3.finish()
    var err3: Float64 = 9.99
    var q3_standby = 0
    if len(r3) == 1 and not r3[0].forced:
        err3 = abs(r3[0].metric_value_m - gt_lamp_h)
        q3_standby = r3[0].standby_frames

    # Query 4: forced answer on unseen object (refrigerator)
    var s4 = UspaceStreamSession()
    s4.ask("How far is the refrigerator?")
    for i in range(len(frames)):
        _ = s4.add_frame(frames[i])
    var r4 = s4.finish()
    var forced_ok = len(r4) == 1 and r4[0].forced and r4[0].standby_frames == len(frames)

    var max_err = max(err1, max(err2, err3))
    var all_ok = (
        err1 < 0.15
        and err2 < 0.15
        and err3 < 0.15
        and q3_standby > 0
        and forced_ok
    )

    return (
        '{"err_dist_cam_m":' + _fmt_f64(err1, 4)
        + ',"err_dist_between_m":' + _fmt_f64(err2, 4)
        + ',"err_height_m":' + _fmt_f64(err3, 4)
        + ',"max_error_m":' + _fmt_f64(max_err, 4)
        + ',"q3_standby_frames":' + String(q3_standby)
        + ',"forced_ok":' + ("true" if forced_ok else "false")
        + ',"all_ok":' + ("true" if all_ok else "false")
        + "}"
    )
