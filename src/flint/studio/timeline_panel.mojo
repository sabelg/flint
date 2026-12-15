"""Docked Deterministic Multi-Track Director Timeline (`flint.studio.timeline_panel`).

Provides `PANEL_TIMELINE` supporting:
  - Camera Cut / Flythrough tracks (`TRACK_CAMERA_CUT`: eye, target, FOV)
  - Entity TRS Keyframe tracks (`TRACK_ENTITY_TRS`)
  - Cubic Bezier / Hermite Float Curve tracks (`TRACK_FLOAT_CURVE`)
  - MotionBricks Neural Transition Clip tracks (`TRACK_MOTIONBRICKS_CLIP`: deterministic
    foot-locked pose synthesis metadata + blend evaluation)
  - Bit-exact deterministic evaluation at quantized 30/60 Hz ticks (`evaluate_at`), live PIE
    scrub synchronization, `.flseq` JSON serialization, and `director.scrub_and_capture` MCP wiring.
"""
from std.collections import List
from std.math import abs, isfinite, max, min, sin, sqrt
from std.sys import argv
from flint.anim.choreography import TRACK_FPS, MotionPlayer, MotionSequence, cue_kind
from flint.anim.combat_timing import CombatTiming
from flint.anim.mocap_types import MbQuat, MbVec3, MbXform
from flint.anim.neural_motion import (
    NEURAL_CONTEXT_FRAMES,
    NeuralInbetweenComponent,
    NeuralMotionClip,
)
from flint.anim.pose import SkeletonInstance, write_pose
from flint.anim.procedural import Placement
from flint.anim.skinning import SKIN_DQS, skin_mesh
from flint.app.engine_app import Resource
from flint.assets.glb_native import load_native_glb
from flint.assets.image import write_png
from flint.assets.json import parse_json
from flint.assets.json_write import json_quote
from flint.assets.model import NativeModel
from flint.core.math import Quat, Vec3
from flint.ml.neural_motion_bridge import MotionBricksWorker, make_default_soma_skeleton
from flint.platform.audio import WavClip, load_wav
from flint.platform.os import parent_directory
from flint.render.font import SdfFont
from flint.render.simd_canvas import Camera3D, SimdCanvas
from flint.studio.motion_tools import (
    CONTACT,
    TIMING,
    TRANSITION,
    MotionTools,
    draw_dust,
    frame_joint,
    last_frame,
    nearest_frame,
    shake_offset,
)
from flint.ui.context import UiContext
from flint.ui.draw_list import UI_FLAG_BORDER, UI_FLAG_TOP_BEVEL, UiDrawList
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme, rgba8, rgba8_with_alpha

comptime TRACK_CAMERA_CUT: Int = 0
comptime TRACK_ENTITY_TRS: Int = 1
comptime TRACK_FLOAT_CURVE: Int = 2
comptime TRACK_MOTIONBRICKS_CLIP: Int = 3

comptime INTERP_STEP: Int = 0
comptime INTERP_LINEAR: Int = 1
comptime INTERP_BEZIER: Int = 2

comptime TANGENT_MODE_ALIGNED: Int = 0
comptime TANGENT_MODE_BROKEN: Int = 1
comptime TANGENT_MODE_AUTO: Int = 2
comptime TANGENT_MODE_LINEAR: Int = 3

comptime CURVE_HANDLE_NONE: Int = 0
comptime CURVE_HANDLE_KEY: Int = 1
comptime CURVE_HANDLE_IN_TANGENT: Int = 2
comptime CURVE_HANDLE_OUT_TANGENT: Int = 3

comptime DOPE_DRAG_NONE: Int = 0
comptime DOPE_DRAG_KEYFRAME: Int = 1
comptime DOPE_DRAG_CLIP_MOVE: Int = 2
comptime DOPE_DRAG_CLIP_TRIM_START: Int = 3
comptime DOPE_DRAG_CLIP_TRIM_END: Int = 4
comptime DOPE_DRAG_COMBAT_MARKER: Int = 5
comptime DOPE_DRAG_MOTION_CUE: Int = 6
comptime DOPE_DRAG_MOTION_OVERLAP: Int = 7


def _tl_hash_u64(h: UInt64, v: UInt64) -> UInt64:
    var x = h ^ v
    x *= UInt64(0x100000001B3)
    return x


def _tl_hash_f32(h: UInt64, v: Float32) -> UInt64:
    var q = Int64(v * Float32(10000.0))
    return _tl_hash_u64(h, UInt64(q))


def _tl_fmt_2dp(v: Float32) -> String:
    var neg = v < Float32(0.0)
    var av = -v if neg else v
    var scaled = Int(av * Float32(100.0) + Float32(0.5))
    var frac = scaled % 100
    var fs = ("0" + String(frac)) if frac < 10 else String(frac)
    return ("-" if neg else "") + String(scaled // 100) + "." + fs


def _tl_draw_text(
    mut dl: UiDrawList,
    font_slot: Int,
    font: SdfFont,
    text: String,
    x: Float32,
    y: Float32,
    size_px: Float32,
    color: UInt32,
):
    if text.byte_length() == 0:
        return
    if font.valid:
        dl.add_text(font_slot, font, text, x, y + size_px * Float32(0.82), size_px, color)
    else:
        dl.add_rect(
            x,
            y + size_px * Float32(0.22),
            Float32(text.byte_length()) * size_px * Float32(0.50),
            size_px * Float32(0.56),
            rgba8_with_alpha(color, 110),
            Float32(1.5),
        )


def _eval_hermite(p0: Float32, p1: Float32, m0: Float32, m1: Float32, t: Float32) -> Float32:
    var t2 = t * t
    var t3 = t2 * t
    var h00 = Float32(2.0) * t3 - Float32(3.0) * t2 + Float32(1.0)
    var h10 = t3 - Float32(2.0) * t2 + t
    var h01 = Float32(-2.0) * t3 + Float32(3.0) * t2
    var h11 = t3 - t2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def _smoothstep(t: Float32) -> Float32:
    var u = max(Float32(0.0), min(Float32(1.0), t))
    return u * u * (Float32(3.0) - Float32(2.0) * u)


struct TimelineKeyframe(Copyable, Movable):
    """Keyframe storing camera eye/target/FOV/cut-blend metadata, entity pos/scale/Euler rot, or scalar."""
    var time_sec: Float32
    var v0: Float32
    var v1: Float32
    var v2: Float32
    var v3: Float32
    var v4: Float32
    var v5: Float32
    var fov_deg: Float32
    var interp: Int
    var label: String
    var rot_x: Float32
    var rot_y: Float32
    var rot_z: Float32
    var blend_sec: Float32
    var blend_curve: Int
    var priority: Int
    var target_vcam_id: Int

    def __init__(
        out self,
        time_sec: Float32 = 0.0,
        v0: Float32 = 0.0,
        v1: Float32 = 0.0,
        v2: Float32 = 0.0,
        v3: Float32 = 0.0,
        v4: Float32 = 0.0,
        v5: Float32 = 0.0,
        fov_deg: Float32 = 52.0,
        interp: Int = INTERP_BEZIER,
        label: String = "",
        rot_x: Float32 = 0.0,
        rot_y: Float32 = 0.0,
        rot_z: Float32 = 0.0,
        blend_sec: Float32 = 0.0,
        blend_curve: Int = 1,
        priority: Int = 1000,
        target_vcam_id: Int = -1,
    ):
        self.time_sec = max(Float32(0.0), time_sec)
        self.v0 = v0
        self.v1 = v1
        self.v2 = v2
        self.v3 = v3
        self.v4 = v4
        self.v5 = v5
        self.fov_deg = fov_deg
        self.interp = interp
        self.label = label
        self.rot_x = rot_x
        self.rot_y = rot_y
        self.rot_z = rot_z
        self.blend_sec = max(Float32(0.0), blend_sec) if isfinite(blend_sec) else Float32(0.0)
        self.blend_curve = max(0, min(5, blend_curve))
        self.priority = priority
        self.target_vcam_id = target_vcam_id


struct MotionContactGizmoSnapshot(Copyable, Movable):
    """Viewport contact-pin / slip / ledge gizmo telemetry evaluated from cached `MotionPlayer` & `MotionTools` (`#102`)."""
    var active: Bool
    var frame: Int
    var actor_pos: Vec3
    var ledge_world: Vec3
    var has_contact: Bool
    var contact_world: Vec3
    var has_support: Bool
    var support_world: Vec3
    var pin_active: Bool
    var pin_anchor: Vec3
    var pin_frame: Int
    var drift_mm: Float32
    var first_slip_frame: Int
    var marker_names: List[String]
    var marker_world_positions: List[Vec3]

    def __init__(out self):
        self.active = False
        self.frame = 0
        self.actor_pos = Vec3()
        self.ledge_world = Vec3()
        self.has_contact = False
        self.contact_world = Vec3()
        self.has_support = False
        self.support_world = Vec3()
        self.pin_active = False
        self.pin_anchor = Vec3()
        self.pin_frame = 0
        self.drift_mm = Float32(0.0)
        self.first_slip_frame = -1
        self.marker_names = List[String]()
        self.marker_world_positions = List[Vec3]()

    def __init__(out self, *, copy: Self):
        self.active = copy.active
        self.frame = copy.frame
        self.actor_pos = copy.actor_pos
        self.ledge_world = copy.ledge_world
        self.has_contact = copy.has_contact
        self.contact_world = copy.contact_world
        self.has_support = copy.has_support
        self.support_world = copy.support_world
        self.pin_active = copy.pin_active
        self.pin_anchor = copy.pin_anchor
        self.pin_frame = copy.pin_frame
        self.drift_mm = copy.drift_mm
        self.first_slip_frame = copy.first_slip_frame
        self.marker_names = copy.marker_names.copy()
        self.marker_world_positions = copy.marker_world_positions.copy()


def _copy_motion_tools_state(src: MotionTools) -> MotionTools:
    var out = MotionTools()
    out.tab = src.tab
    out.quarter = src.quarter
    out.loop_join = src.loop_join
    out.original = src.original
    out.marker = src.marker
    out.pinned = src.pinned
    out.anchor = src.anchor
    out.pin_frame = src.pin_frame
    out.first_slip = src.first_slip
    out.kind = src.kind
    out.shown_joint = src.shown_joint
    out.drag_blend = src.drag_blend
    return out^


def _parse_tl_blend_curve(doc_kind: Int, int_val: Int, str_val: String) -> Int:
    if doc_kind == 3:
        var low = String(str_val.strip()).lower()
        if low == "cut" or low == "step":
            return 0
        if low == "linear":
            return 1
        if low == "smoothstep" or low == "smooth":
            return 2
        if low == "ease_in" or low == "easein":
            return 3
        if low == "ease_out" or low == "easeout":
            return 4
        if low == "cubic_in_out" or low == "cubicinout" or low == "ease_in_out" or low == "easeinout":
            return 5
        return 2
    return max(0, min(5, int_val))


struct BezierKeyframe(Copyable, ImplicitlyCopyable, Movable):
    """Direct-manipulation cubic Bezier keyframe with explicit incoming/outgoing tangent handles."""
    var time_sec: Float32
    var value: Float32
    var in_dt: Float32
    var in_dv: Float32
    var out_dt: Float32
    var out_dv: Float32
    var tangent_mode: Int
    var selected: Bool

    def __init__(
        out self,
        time_sec: Float32 = 0.0,
        value: Float32 = 0.0,
        in_dt: Float32 = -0.25,
        in_dv: Float32 = 0.0,
        out_dt: Float32 = 0.25,
        out_dv: Float32 = 0.0,
        tangent_mode: Int = TANGENT_MODE_ALIGNED,
        selected: Bool = False,
    ):
        self.time_sec = max(Float32(0.0), time_sec) if isfinite(time_sec) else Float32(0.0)
        self.value = value if isfinite(value) else Float32(0.0)
        self.in_dt = min(Float32(-1.0e-3), in_dt) if isfinite(in_dt) else Float32(-0.25)
        self.in_dv = in_dv if isfinite(in_dv) else Float32(0.0)
        self.out_dt = max(Float32(1.0e-3), out_dt) if isfinite(out_dt) else Float32(0.25)
        self.out_dv = out_dv if isfinite(out_dv) else Float32(0.0)
        self.tangent_mode = tangent_mode
        self.selected = selected


def _eval_cubic_bezier_1d(p0: Float32, p1: Float32, p2: Float32, p3: Float32, u: Float32) -> Float32:
    var inv = Float32(1.0) - u
    return (
        inv * inv * inv * p0
        + Float32(3.0) * inv * inv * u * p1
        + Float32(3.0) * inv * u * u * p2
        + u * u * u * p3
    )


struct TimelineCurveTrack(Copyable, Movable):
    """Direct-manipulation cubic Bezier animation curve track with interactive tangent handle editing."""
    var track_id: Int
    var name: String
    var channel: String
    var color_rgba: UInt32
    var keyframes: List[BezierKeyframe]
    var min_value: Float32
    var max_value: Float32
    var muted: Bool

    def __init__(
        out self,
        track_id: Int = 1,
        name: String = "Curve",
        channel: String = "value",
        color_rgba: UInt32 = 0xFFFBBF24,
        min_value: Float32 = 0.0,
        max_value: Float32 = 2.0,
    ):
        self.track_id = track_id
        self.name = name
        self.channel = channel
        self.color_rgba = color_rgba
        self.keyframes = List[BezierKeyframe]()
        self.min_value = min_value
        self.max_value = max(min_value + Float32(0.01), max_value)
        self.muted = False

    def __init__(out self, *, copy: Self):
        self.track_id = copy.track_id
        self.name = copy.name
        self.channel = copy.channel
        self.color_rgba = copy.color_rgba
        self.keyframes = copy.keyframes.copy()
        self.min_value = copy.min_value
        self.max_value = copy.max_value
        self.muted = copy.muted

    def add_keyframe(mut self, kf: BezierKeyframe) -> Int:
        var insert_at = len(self.keyframes)
        for i in range(len(self.keyframes)):
            if kf.time_sec < self.keyframes[i].time_sec:
                insert_at = i
                break
        if insert_at == len(self.keyframes):
            self.keyframes.append(kf)
        else:
            self.keyframes.insert(insert_at, kf)
        return insert_at

    def remove_keyframe(mut self, idx: Int) -> Bool:
        if idx < 0 or idx >= len(self.keyframes):
            return False
        _ = self.keyframes.pop(idx)
        return True

    def evaluate(self, time_sec: Float32) -> Float32:
        """Evaluates the 2D cubic Bezier curve at `time_sec` via bisection-solved `x(u) = time_sec`."""
        var n = len(self.keyframes)
        if n == 0:
            return Float32(0.0)
        if n == 1 or time_sec <= self.keyframes[0].time_sec:
            return self.keyframes[0].value
        if time_sec >= self.keyframes[n - 1].time_sec:
            return self.keyframes[n - 1].value
        var seg = 0
        for i in range(n - 1):
            if time_sec >= self.keyframes[i].time_sec and time_sec <= self.keyframes[i + 1].time_sec:
                seg = i
                break
        var k0 = self.keyframes[seg]
        var k1 = self.keyframes[seg + 1]
        var dt = max(Float32(1.0e-5), k1.time_sec - k0.time_sec)
        if k0.tangent_mode == TANGENT_MODE_LINEAR and k1.tangent_mode == TANGENT_MODE_LINEAR:
            var a = (time_sec - k0.time_sec) / dt
            return k0.value + (k1.value - k0.value) * a
        # Clamp handle x within [k0.time_sec, k1.time_sec] to keep x(u) strictly monotonic
        var x0 = k0.time_sec
        var x3 = k1.time_sec
        var x1 = min(x3, max(x0, k0.time_sec + k0.out_dt))
        var x2 = max(x0, min(x3, k1.time_sec + k1.in_dt))
        var y0 = k0.value
        var y1 = k0.value + k0.out_dv
        var y2 = k1.value + k1.in_dv
        var y3 = k1.value
        var lo = Float32(0.0)
        var hi = Float32(1.0)
        var u = (time_sec - x0) / dt
        for _ in range(14):
            var xm = _eval_cubic_bezier_1d(x0, x1, x2, x3, u)
            if xm < time_sec:
                lo = u
            else:
                hi = u
            u = Float32(0.5) * (lo + hi)
        return _eval_cubic_bezier_1d(y0, y1, y2, y3, u)

    def drag_keyframe(
        mut self,
        idx: Int,
        new_time_sec: Float32,
        new_value: Float32,
        snap_fps: Int = 0,
    ) -> Int:
        """Directly drags keyframe `idx` to `(new_time_sec, new_value)` with optional frame-snapping."""
        if idx < 0 or idx >= len(self.keyframes):
            return -1
        var kf = self.keyframes.pop(idx)
        var t = max(Float32(0.0), new_time_sec) if isfinite(new_time_sec) else kf.time_sec
        if snap_fps > 0:
            var f = Float32(Int(t * Float32(snap_fps) + Float32(0.5)))
            t = f / Float32(snap_fps)
        kf.time_sec = t
        kf.value = new_value if isfinite(new_value) else kf.value
        return self.add_keyframe(kf)

    def drag_tangent_handle(
        mut self,
        idx: Int,
        is_out_handle: Bool,
        dt: Float32,
        dv: Float32,
    ) -> Bool:
        """Edits a keyframe's incoming or outgoing Bezier tangent handle (mirroring aligned tangents)."""
        if idx < 0 or idx >= len(self.keyframes):
            return False
        if not (isfinite(dt) and isfinite(dv)):
            return False
        ref kf = self.keyframes[idx]
        if is_out_handle:
            kf.out_dt = max(Float32(1.0e-3), dt)
            kf.out_dv = dv
            if kf.tangent_mode == TANGENT_MODE_ALIGNED:
                var in_len = sqrt(kf.in_dt * kf.in_dt + kf.in_dv * kf.in_dv)
                var out_len = max(Float32(1.0e-4), sqrt(kf.out_dt * kf.out_dt + kf.out_dv * kf.out_dv))
                var scale = in_len / out_len
                kf.in_dt = min(Float32(-1.0e-3), -kf.out_dt * scale)
                kf.in_dv = -kf.out_dv * scale
        else:
            kf.in_dt = min(Float32(-1.0e-3), dt)
            kf.in_dv = dv
            if kf.tangent_mode == TANGENT_MODE_ALIGNED:
                var out_len = sqrt(kf.out_dt * kf.out_dt + kf.out_dv * kf.out_dv)
                var in_len = max(Float32(1.0e-4), sqrt(kf.in_dt * kf.in_dt + kf.in_dv * kf.in_dv))
                var scale = out_len / in_len
                kf.out_dt = max(Float32(1.0e-3), -kf.in_dt * scale)
                kf.out_dv = -kf.in_dv * scale
        return True

    def _to_screen(
        self,
        t: Float32,
        v: Float32,
        rect: RectF,
        duration_sec: Float32,
        t_start: Float32 = 0.0,
    ) -> Tuple[Float32, Float32]:
        var dur = max(Float32(0.25), duration_sec)
        var span = max(Float32(0.01), self.max_value - self.min_value)
        var sx = rect.x + ((t - t_start) / dur) * rect.w
        var norm = (v - self.min_value) / span
        var sy = rect.bottom() - Float32(6.0) - norm * max(Float32(4.0), rect.h - Float32(12.0))
        return (sx, sy)

    def hit_test_handle(
        self,
        px: Float32,
        py: Float32,
        rect: RectF,
        duration_sec: Float32,
        hit_radius_px: Float32 = 8.0,
        t_start: Float32 = 0.0,
    ) -> Tuple[Int, Int]:
        """Hit-tests keyframe nodes and incoming/outgoing tangent handles; returns `(kf_idx, CURVE_HANDLE_*)`."""
        var r2 = hit_radius_px * hit_radius_px
        for i in range(len(self.keyframes)):
            var kf = self.keyframes[i]
            var kp = self._to_screen(kf.time_sec, kf.value, rect, duration_sec, t_start)
            var dx = px - kp[0]
            var dy = py - kp[1]
            if dx * dx + dy * dy <= r2:
                return (i, CURVE_HANDLE_KEY)
            var outp = self._to_screen(kf.time_sec + kf.out_dt, kf.value + kf.out_dv, rect, duration_sec, t_start)
            var odx = px - outp[0]
            var ody = py - outp[1]
            if odx * odx + ody * ody <= r2:
                return (i, CURVE_HANDLE_OUT_TANGENT)
            var inp = self._to_screen(kf.time_sec + kf.in_dt, kf.value + kf.in_dv, rect, duration_sec, t_start)
            var idx_d = px - inp[0]
            var idy_d = py - inp[1]
            if idx_d * idx_d + idy_d * idy_d <= r2:
                return (i, CURVE_HANDLE_IN_TANGENT)
        return (-1, CURVE_HANDLE_NONE)

    def draw_curve_editor(
        self,
        mut dl: UiDrawList,
        rect: RectF,
        duration_sec: Float32,
        selected_idx: Int = -1,
        t_start: Float32 = 0.0,
    ):
        """Draws cubic Bezier curve segments, tangent stalks/handles, and keyframe markers into `dl`."""
        var n = len(self.keyframes)
        if n == 0:
            return
        # Sample smooth cubic Bezier polyline
        var steps_per_seg = 12
        for s in range(n - 1):
            var t0 = self.keyframes[s].time_sec
            var t1 = self.keyframes[s + 1].time_sec
            var prev = self._to_screen(t0, self.keyframes[s].value, rect, duration_sec, t_start)
            for k in range(1, steps_per_seg + 1):
                var frac = Float32(k) / Float32(steps_per_seg)
                var ts = t0 + (t1 - t0) * frac
                var vs = self.evaluate(ts)
                var cur = self._to_screen(ts, vs, rect, duration_sec, t_start)
                dl.add_line(prev[0], prev[1], cur[0], cur[1], Float32(1.8), self.color_rgba)
                prev = cur
        # Draw keyframe points & tangent handles
        var stalk_col = rgba8_with_alpha(self.color_rgba, 165)
        for i in range(n):
            var kf = self.keyframes[i]
            var kp = self._to_screen(kf.time_sec, kf.value, rect, duration_sec, t_start)
            var is_sel = (i == selected_idx) or kf.selected
            if is_sel:
                var inp = self._to_screen(kf.time_sec + kf.in_dt, kf.value + kf.in_dv, rect, duration_sec, t_start)
                var outp = self._to_screen(kf.time_sec + kf.out_dt, kf.value + kf.out_dv, rect, duration_sec, t_start)
                dl.add_line(inp[0], inp[1], kp[0], kp[1], Float32(1.1), stalk_col)
                dl.add_line(kp[0], kp[1], outp[0], outp[1], Float32(1.1), stalk_col)
                dl.add_circle(inp[0], inp[1], Float32(3.2), rgba8(248, 250, 252, 230))
                dl.add_circle(outp[0], outp[1], Float32(3.2), rgba8(248, 250, 252, 230))
            dl.add_circle(kp[0], kp[1], Float32(4.5) if is_sel else Float32(3.6), self.color_rgba)


struct MotionBricksClip(Copyable, Movable):
    """Neural motion transition clip bridging two character poses via real `MotionBricksWorker`."""
    var clip_id: Int
    var entity_id: Int
    var start_sec: Float32
    var end_sec: Float32
    var from_pose: String
    var to_pose: String
    var foot_lock: Bool
    var seed: UInt64
    var synthesized: Bool
    var synthesized_frames: Int
    var from_neural_model: Bool
    var pose_hash: UInt64
    var neural_clip: NeuralMotionClip

    def __init__(
        out self,
        clip_id: Int = 1,
        entity_id: Int = 0,
        start_sec: Float32 = 1.0,
        end_sec: Float32 = 2.5,
        from_pose: String = "idle",
        to_pose: String = "sprint",
        foot_lock: Bool = True,
        seed: UInt64 = 1337,
    ):
        self.clip_id = clip_id
        self.entity_id = entity_id
        self.start_sec = max(Float32(0.0), start_sec)
        self.end_sec = max(self.start_sec + Float32(0.1), end_sec)
        self.from_pose = from_pose
        self.to_pose = to_pose
        self.foot_lock = foot_lock
        self.seed = seed
        self.synthesized = False
        self.synthesized_frames = 0
        self.from_neural_model = False
        self.pose_hash = UInt64(0)
        self.neural_clip = NeuralMotionClip()

    def __init__(out self, *, copy: Self):
        self.clip_id = copy.clip_id
        self.entity_id = copy.entity_id
        self.start_sec = copy.start_sec
        self.end_sec = copy.end_sec
        self.from_pose = copy.from_pose
        self.to_pose = copy.to_pose
        self.foot_lock = copy.foot_lock
        self.seed = copy.seed
        self.synthesized = copy.synthesized
        self.synthesized_frames = copy.synthesized_frames
        self.from_neural_model = copy.from_neural_model
        self.pose_hash = copy.pose_hash
        self.neural_clip = copy.neural_clip.copy()


struct TimelineTrack(Copyable, Movable):
    """Single track in `TimelinePanelState`."""
    var track_id: Int
    var kind: Int
    var name: String
    var target_entity_id: Int
    var target_editor_id: UInt64
    var muted: Bool
    var curve_track_idx: Int
    var keyframes: List[TimelineKeyframe]
    var clips: List[MotionBricksClip]

    def __init__(
        out self,
        track_id: Int = 0,
        kind: Int = TRACK_CAMERA_CUT,
        name: String = "Track",
        target_entity_id: Int = -1,
        target_editor_id: UInt64 = 0,
        curve_track_idx: Int = -1,
    ):
        self.track_id = track_id
        self.kind = kind
        self.name = name
        self.target_entity_id = target_entity_id
        self.target_editor_id = target_editor_id
        self.muted = False
        self.curve_track_idx = curve_track_idx
        self.keyframes = List[TimelineKeyframe]()
        self.clips = List[MotionBricksClip]()

    def __init__(out self, *, copy: Self):
        self.track_id = copy.track_id
        self.kind = copy.kind
        self.name = copy.name
        self.target_entity_id = copy.target_entity_id
        self.target_editor_id = copy.target_editor_id
        self.muted = copy.muted
        self.curve_track_idx = copy.curve_track_idx
        self.keyframes = copy.keyframes.copy()
        self.clips = copy.clips.copy()

    def add_keyframe_sorted(mut self, var kf: TimelineKeyframe):
        var insert_at = len(self.keyframes)
        for i in range(len(self.keyframes)):
            if kf.time_sec < self.keyframes[i].time_sec:
                insert_at = i
                break
        if insert_at == len(self.keyframes):
            self.keyframes.append(kf^)
        else:
            self.keyframes.insert(insert_at, kf^)

    def find_keyframe_near(self, time_sec: Float32, tol_sec: Float32 = 0.05) -> Int:
        var best = -1
        var best_dist = tol_sec
        for i in range(len(self.keyframes)):
            var d = abs(self.keyframes[i].time_sec - time_sec)
            if d <= best_dist:
                best_dist = d
                best = i
        return best

    def remove_keyframe(mut self, kf_idx: Int) -> Bool:
        if kf_idx < 0 or kf_idx >= len(self.keyframes):
            return False
        _ = self.keyframes.pop(kf_idx)
        return True

    def move_keyframe(mut self, kf_idx: Int, new_time_sec: Float32) -> Int:
        if kf_idx < 0 or kf_idx >= len(self.keyframes):
            return -1
        var kf = self.keyframes.pop(kf_idx)
        kf.time_sec = max(Float32(0.0), new_time_sec)
        var target_t = kf.time_sec
        self.add_keyframe_sorted(kf^)
        for i in range(len(self.keyframes)):
            if abs(self.keyframes[i].time_sec - target_t) < Float32(1.0e-5):
                return i
        return -1


struct TimelineEvalResult(Copyable, Movable):
    """Deterministic evaluated timeline state at a specific time/frame."""
    var time_sec: Float32
    var frame_index: Int
    var has_camera: Bool
    var cam_eye: Vec3
    var cam_target: Vec3
    var cam_fov_deg: Float32
    var entity_ids: List[Int]
    var entity_positions: List[Vec3]
    var entity_rotations: List[Quat]
    var entity_scales: List[Vec3]
    var curve_names: List[String]
    var curve_values: List[Float32]
    var active_neural_clips: List[String]
    var active_neural_blend: Float32
    var active_neural_entity_id: Int
    var active_neural_root_pos: Vec3
    var active_neural_root_rot: Quat
    var active_neural_from_model: Bool
    var active_neural_contacts: SIMD[DType.float32, 4]
    var eval_hash: UInt64

    def __init__(out self, time_sec: Float32 = 0.0, frame_index: Int = 0):
        self.time_sec = time_sec
        self.frame_index = frame_index
        self.has_camera = False
        self.cam_eye = Vec3()
        self.cam_target = Vec3()
        self.cam_fov_deg = Float32(52.0)
        self.entity_ids = List[Int]()
        self.entity_positions = List[Vec3]()
        self.entity_rotations = List[Quat]()
        self.entity_scales = List[Vec3]()
        self.curve_names = List[String]()
        self.curve_values = List[Float32]()
        self.active_neural_clips = List[String]()
        self.active_neural_blend = Float32(0.0)
        self.active_neural_entity_id = -1
        self.active_neural_root_pos = Vec3()
        self.active_neural_root_rot = Quat()
        self.active_neural_from_model = False
        self.active_neural_contacts = SIMD[DType.float32, 4](0.0)
        self.eval_hash = UInt64(0xCBF29CE484222325)

    def __init__(out self, *, copy: Self):
        self.time_sec = copy.time_sec
        self.frame_index = copy.frame_index
        self.has_camera = copy.has_camera
        self.cam_eye = copy.cam_eye
        self.cam_target = copy.cam_target
        self.cam_fov_deg = copy.cam_fov_deg
        self.entity_ids = copy.entity_ids.copy()
        self.entity_positions = copy.entity_positions.copy()
        self.entity_rotations = copy.entity_rotations.copy()
        self.entity_scales = copy.entity_scales.copy()
        self.curve_names = copy.curve_names.copy()
        self.curve_values = copy.curve_values.copy()
        self.active_neural_clips = copy.active_neural_clips.copy()
        self.active_neural_blend = copy.active_neural_blend
        self.active_neural_entity_id = copy.active_neural_entity_id
        self.active_neural_root_pos = copy.active_neural_root_pos
        self.active_neural_root_rot = copy.active_neural_root_rot
        self.active_neural_from_model = copy.active_neural_from_model
        self.active_neural_contacts = copy.active_neural_contacts
        self.eval_hash = copy.eval_hash

    def to_json(self) -> String:
        var cs = String("[")
        for i in range(len(self.curve_names)):
            if i > 0:
                cs += ","
            cs += (
                '{"name":'
                + json_quote(self.curve_names[i])
                + ',"value":'
                + _tl_fmt_2dp(self.curve_values[i])
                + "}"
            )
        cs += "]"

        var ns = String("[")
        for i in range(len(self.active_neural_clips)):
            if i > 0:
                ns += ","
            ns += json_quote(self.active_neural_clips[i])
        ns += "]"

        return (
            '{"time_sec":'
            + _tl_fmt_2dp(self.time_sec)
            + ',"frame_index":'
            + String(self.frame_index)
            + ',"has_camera":'
            + ("true" if self.has_camera else "false")
            + ',"camera":{"eye":['
            + _tl_fmt_2dp(self.cam_eye.x)
            + ","
            + _tl_fmt_2dp(self.cam_eye.y)
            + ","
            + _tl_fmt_2dp(self.cam_eye.z)
            + '],"target":['
            + _tl_fmt_2dp(self.cam_target.x)
            + ","
            + _tl_fmt_2dp(self.cam_target.y)
            + ","
            + _tl_fmt_2dp(self.cam_target.z)
            + '],"fov_deg":'
            + _tl_fmt_2dp(self.cam_fov_deg)
            + '},"entity_updates":'
            + String(len(self.entity_ids))
            + ',"curves":'
            + cs
            + ',"active_neural_clips":'
            + ns
            + ',"active_neural_blend":'
            + _tl_fmt_2dp(self.active_neural_blend)
            + ',"eval_hash":'
            + json_quote(String(self.eval_hash))
            + "}"
        )


struct TimelinePanelAction(Copyable, Movable):
    """User interaction returned by `draw_timeline_panel`."""
    var scrubbed: Bool
    var scrub_time_sec: Float32
    var play_toggled: Bool
    var synthesize_requested: Bool
    var capture_requested: Bool
    var mutated: Bool
    var mutation_label: String

    def __init__(out self):
        self.scrubbed = False
        self.scrub_time_sec = Float32(0.0)
        self.play_toggled = False
        self.synthesize_requested = False
        self.capture_requested = False
        self.mutated = False
        self.mutation_label = String("")


struct TimelinePanelState(Copyable, Movable, Resource):
    """Live state backing docked `PANEL_TIMELINE` & `director.scrub_and_capture`."""
    comptime RESOURCE_ID: UInt64 = UInt64(0x464C545F54494D45)

    var name: String
    var fps: Int
    var duration_sec: Float32
    var playhead_sec: Float32
    var prev_playhead_sec: Float32
    var playing: Bool
    var looping: Bool
    var curve_view: Bool
    var pie_sync: Bool
    var tracks: List[TimelineTrack]
    var curve_tracks: List[TimelineCurveTrack]
    var active_curve_track: Int
    var selected_curve_key: Int
    var drag_curve_handle: Int
    var selected_track: Int
    var selected_kf_idx: Int
    var selected_clip_idx: Int
    var dope_drag_mode: Int
    var dope_drag_anchor_sec: Float32
    var view_zoom: Float32
    var view_scroll_sec: Float32
    var show_sublanes: Bool
    var combat_fps: Int
    var combat_end_frame: Int
    var combat_impact_frame: Int
    var combat_close_frame: Int
    var combat_chain_frame: Int
    var combat_reach: Float32
    var combat_selected_marker: Int
    var motion_cue_frames: List[Int]
    var motion_cue_kinds: List[Int]
    var motion_cue_labels: List[String]
    var motion_overlap: Float32
    var motion_cue_phase: Float32
    var motion_fps: Int
    var motion_selected_cue: Int
    var next_track_id: Int
    var next_clip_id: Int
    var pie_snap_frames: List[Int]
    var pie_snap_blobs: List[List[UInt8]]
    var pending_tx_before_json: String
    var pending_tx_label: String
    var has_pending_tx: Bool
    var dirty_json_save: Bool
    var combat_source_path: String
    var motion_source_path: String
    var bound_combat_preset: Bool
    var bound_motion_preset: Bool
    var last_motion_cue_eval_sec: Float32
    var last_triggered_cue_indices: List[Int]
    var last_triggered_cue_kinds: List[Int]
    var motion_cue_trigger_count: Int
    var motion_player_eval_count: Int
    var motion_player_last_pos: Vec3
    var cached_motion_sequence: Optional[MotionSequence]
    var cached_motion_player: Optional[MotionPlayer]
    var cached_motion_player_model_id: UInt64
    var cached_motion_player_key: String
    var cached_motion_player_builds: Int
    var cached_motion_tools: MotionTools
    var motion_contact_gizmo: MotionContactGizmoSnapshot

    def __init__(out self, name: String = "DirectorCut", fps: Int = 60, duration_sec: Float32 = 8.0):
        self.name = name
        self.fps = max(1, fps)
        self.duration_sec = max(Float32(0.5), duration_sec)
        self.playhead_sec = Float32(0.0)
        self.prev_playhead_sec = Float32(0.0)
        self.playing = False
        self.looping = True
        self.curve_view = False
        self.pie_sync = True
        self.tracks = List[TimelineTrack]()
        self.curve_tracks = List[TimelineCurveTrack]()
        self.active_curve_track = 0
        self.selected_curve_key = -1
        self.drag_curve_handle = CURVE_HANDLE_NONE
        self.selected_track = 0
        self.selected_kf_idx = -1
        self.selected_clip_idx = -1
        self.dope_drag_mode = DOPE_DRAG_NONE
        self.dope_drag_anchor_sec = Float32(0.0)
        self.view_zoom = Float32(1.0)
        self.view_scroll_sec = Float32(0.0)
        self.show_sublanes = True
        self.combat_fps = 60
        self.combat_end_frame = 48
        self.combat_impact_frame = 12
        self.combat_close_frame = 20
        self.combat_chain_frame = 32
        self.combat_reach = Float32(1.8)
        self.combat_selected_marker = 0
        self.motion_cue_frames = List[Int]()
        self.motion_cue_kinds = List[Int]()
        self.motion_cue_labels = List[String]()
        self.motion_overlap = Float32(0.25)
        self.motion_cue_phase = Float32(0.5)
        self.motion_fps = Int(TRACK_FPS)
        self.motion_selected_cue = -1
        self.next_track_id = 1
        self.next_clip_id = 1
        self.pie_snap_frames = List[Int]()
        self.pie_snap_blobs = List[List[UInt8]]()
        self.pending_tx_before_json = String("")
        self.pending_tx_label = String("")
        self.has_pending_tx = False
        self.dirty_json_save = False
        self.combat_source_path = String("")
        self.motion_source_path = String("")
        self.bound_combat_preset = False
        self.bound_motion_preset = False
        self.last_motion_cue_eval_sec = Float32(0.0)
        self.last_triggered_cue_indices = List[Int]()
        self.last_triggered_cue_kinds = List[Int]()
        self.motion_cue_trigger_count = 0
        self.motion_player_eval_count = 0
        self.motion_player_last_pos = Vec3()
        self.cached_motion_sequence = None
        self.cached_motion_player = None
        self.cached_motion_player_model_id = UInt64(0)
        self.cached_motion_player_key = String("")
        self.cached_motion_player_builds = 0
        self.cached_motion_tools = MotionTools()
        self.motion_contact_gizmo = MotionContactGizmoSnapshot()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.fps = copy.fps
        self.duration_sec = copy.duration_sec
        self.playhead_sec = copy.playhead_sec
        self.prev_playhead_sec = copy.prev_playhead_sec
        self.playing = copy.playing
        self.looping = copy.looping
        self.curve_view = copy.curve_view
        self.pie_sync = copy.pie_sync
        self.tracks = copy.tracks.copy()
        self.curve_tracks = copy.curve_tracks.copy()
        self.active_curve_track = copy.active_curve_track
        self.selected_curve_key = copy.selected_curve_key
        self.drag_curve_handle = copy.drag_curve_handle
        self.selected_track = copy.selected_track
        self.selected_kf_idx = copy.selected_kf_idx
        self.selected_clip_idx = copy.selected_clip_idx
        self.dope_drag_mode = copy.dope_drag_mode
        self.dope_drag_anchor_sec = copy.dope_drag_anchor_sec
        self.view_zoom = copy.view_zoom
        self.view_scroll_sec = copy.view_scroll_sec
        self.show_sublanes = copy.show_sublanes
        self.combat_fps = copy.combat_fps
        self.combat_end_frame = copy.combat_end_frame
        self.combat_impact_frame = copy.combat_impact_frame
        self.combat_close_frame = copy.combat_close_frame
        self.combat_chain_frame = copy.combat_chain_frame
        self.combat_reach = copy.combat_reach
        self.combat_selected_marker = copy.combat_selected_marker
        self.motion_cue_frames = copy.motion_cue_frames.copy()
        self.motion_cue_kinds = copy.motion_cue_kinds.copy()
        self.motion_cue_labels = copy.motion_cue_labels.copy()
        self.motion_overlap = copy.motion_overlap
        self.motion_cue_phase = copy.motion_cue_phase
        self.motion_fps = copy.motion_fps
        self.motion_selected_cue = copy.motion_selected_cue
        self.next_track_id = copy.next_track_id
        self.next_clip_id = copy.next_clip_id
        self.pie_snap_frames = copy.pie_snap_frames.copy()
        self.pie_snap_blobs = copy.pie_snap_blobs.copy()
        self.pending_tx_before_json = copy.pending_tx_before_json
        self.pending_tx_label = copy.pending_tx_label
        self.has_pending_tx = copy.has_pending_tx
        self.dirty_json_save = copy.dirty_json_save
        self.combat_source_path = copy.combat_source_path
        self.motion_source_path = copy.motion_source_path
        self.bound_combat_preset = copy.bound_combat_preset
        self.bound_motion_preset = copy.bound_motion_preset
        self.last_motion_cue_eval_sec = copy.last_motion_cue_eval_sec
        self.last_triggered_cue_indices = copy.last_triggered_cue_indices.copy()
        self.last_triggered_cue_kinds = copy.last_triggered_cue_kinds.copy()
        self.motion_cue_trigger_count = copy.motion_cue_trigger_count
        self.motion_player_eval_count = copy.motion_player_eval_count
        self.motion_player_last_pos = copy.motion_player_last_pos
        self.cached_motion_sequence = (
            copy.cached_motion_sequence.value().copy()
            if copy.cached_motion_sequence
            else None
        )
        self.cached_motion_player = None
        self.cached_motion_player_model_id = UInt64(0)
        self.cached_motion_player_key = String("")
        self.cached_motion_player_builds = copy.cached_motion_player_builds
        self.cached_motion_tools = _copy_motion_tools_state(copy.cached_motion_tools)
        self.motion_contact_gizmo = copy.motion_contact_gizmo.copy()

    def is_dragging(self) -> Bool:
        """True while any dope-sheet keyframe/clip/combat-marker or curve-handle drag is active."""
        return self.dope_drag_mode != DOPE_DRAG_NONE or self.drag_curve_handle != CURVE_HANDLE_NONE

    def begin_timeline_tx(mut self, label: String = "Timeline Edit"):
        """Captures pre-edit `.flseq` v3 state for unified `TX_TIMELINE_EDIT` recording on `StudioApp.undo_stack`."""
        if not self.has_pending_tx:
            self.pending_tx_before_json = self.to_flseq_json()
            self.pending_tx_label = label
            self.has_pending_tx = True

    def take_pending_timeline_tx(mut self) -> Tuple[Bool, String, String, String]:
        """Drains pending `(ok, before_json, after_json, label)` for unified `TX_TIMELINE_EDIT` undo recording."""
        if not self.has_pending_tx:
            return (False, String(""), String(""), String(""))
        var before = self.pending_tx_before_json
        var lbl = self.pending_tx_label if self.pending_tx_label.byte_length() > 0 else String("Timeline Edit")
        var after = self.to_flseq_json()
        self.pending_tx_before_json = String("")
        self.pending_tx_label = String("")
        self.has_pending_tx = False
        if before == after:
            return (False, String(""), String(""), String(""))
        return (True, before^, after^, lbl^)

    def take_pending_timeline_tx_if_idle(
        mut self, mouse_down: Bool
    ) -> Tuple[Bool, String, String, String]:
        """Flushes `TX_TIMELINE_EDIT` only on mouse-up / idle (never mid-drag)."""
        if mouse_down or self.is_dragging():
            return (False, String(""), String(""), String(""))
        return self.take_pending_timeline_tx()

    def flush_pending_json_saves_if_idle(mut self, mouse_down: Bool) -> Bool:
        """Persists modified CombatTiming/MotionSequence JSON presets once on mouse-up instead of every drag frame."""
        if not self.dirty_json_save or mouse_down or self.is_dragging():
            return False
        var wrote = False
        if self.combat_source_path.byte_length() > 0:
            wrote = self.save_combat_timing_json() or wrote
        if self.motion_source_path.byte_length() > 0:
            wrote = self.save_motion_sequence_json() or wrote
        self.dirty_json_save = False
        return wrote

    def record_pie_snapshot(mut self, frame_idx: Int, blob: List[UInt8]):
        """Stores a bounded PIE world snapshot ring (max 64 keyframes) for clean backward scrubbing."""
        if len(blob) == 0:
            return
        for i in range(len(self.pie_snap_frames)):
            if self.pie_snap_frames[i] == frame_idx:
                self.pie_snap_blobs[i] = blob.copy()
                return
        if len(self.pie_snap_frames) >= 64:
            _ = self.pie_snap_frames.pop(0)
            _ = self.pie_snap_blobs.pop(0)
        self.pie_snap_frames.append(frame_idx)
        self.pie_snap_blobs.append(blob.copy())

    def find_pie_snapshot_at_or_before(self, frame_idx: Int) -> Tuple[Bool, Int, List[UInt8]]:
        """Returns `(found, snap_frame_idx, blob)` for the latest snapshot `<= frame_idx`."""
        var best_i = -1
        var best_f = -1
        for i in range(len(self.pie_snap_frames)):
            var f = self.pie_snap_frames[i]
            if f <= frame_idx and f >= best_f:
                best_f = f
                best_i = i
        if best_i >= 0:
            return (True, best_f, self.pie_snap_blobs[best_i].copy())
        return (False, -1, List[UInt8]())

    def clear_pie_snapshots(mut self):
        self.pie_snap_frames.clear()
        self.pie_snap_blobs.clear()

    def add_track(
        mut self,
        kind: Int,
        name: String,
        target_entity_id: Int = -1,
        target_editor_id: UInt64 = 0,
    ) -> Int:
        var tid = self.next_track_id
        self.next_track_id += 1
        var cidx = -1
        if kind == TRACK_FLOAT_CURVE:
            cidx = len(self.curve_tracks)
            self.curve_tracks.append(
                TimelineCurveTrack(tid, name, "value", rgba8(251, 191, 36, 240), Float32(0.0), Float32(2.0))
            )
        self.tracks.append(TimelineTrack(tid, kind, name, target_entity_id, target_editor_id, cidx))
        return len(self.tracks) - 1

    def sync_curve_track_from_dope(mut self, track_idx: Int):
        """Synchronizes a `TRACK_FLOAT_CURVE` track's keyframes into its bridged `TimelineCurveTrack`."""
        if track_idx < 0 or track_idx >= len(self.tracks):
            return
        if self.tracks[track_idx].kind != TRACK_FLOAT_CURVE:
            return
        var cidx = self.tracks[track_idx].curve_track_idx
        if cidx < 0 or cidx >= len(self.curve_tracks):
            cidx = len(self.curve_tracks)
            self.curve_tracks.append(
                TimelineCurveTrack(
                    self.tracks[track_idx].track_id,
                    self.tracks[track_idx].name,
                    "value",
                    rgba8(251, 191, 36, 240),
                    Float32(0.0),
                    Float32(2.0),
                )
            )
            self.tracks[track_idx].curve_track_idx = cidx
        self.curve_tracks[cidx].name = self.tracks[track_idx].name
        self.curve_tracks[cidx].muted = self.tracks[track_idx].muted
        self.curve_tracks[cidx].keyframes.clear()
        for ki in range(len(self.tracks[track_idx].keyframes)):
            ref kf = self.tracks[track_idx].keyframes[ki]
            var tmode = TANGENT_MODE_LINEAR if kf.interp != INTERP_BEZIER else TANGENT_MODE_ALIGNED
            _ = self.curve_tracks[cidx].add_keyframe(
                BezierKeyframe(kf.time_sec, kf.v0, Float32(-0.35), kf.v1 * Float32(0.25), Float32(0.35), kf.v2 * Float32(0.25), tmode)
            )

    def sync_dope_from_curve_track(mut self, cidx: Int):
        """Pushes interactive Bezier curve edits back into the owning `TRACK_FLOAT_CURVE` dope-sheet track."""
        if cidx < 0 or cidx >= len(self.curve_tracks):
            return
        for ti in range(len(self.tracks)):
            if self.tracks[ti].curve_track_idx == cidx:
                self.tracks[ti].keyframes.clear()
                for ki in range(len(self.curve_tracks[cidx].keyframes)):
                    ref bkf = self.curve_tracks[cidx].keyframes[ki]
                    var interp = INTERP_LINEAR if bkf.tangent_mode == TANGENT_MODE_LINEAR else INTERP_BEZIER
                    self.tracks[ti].add_keyframe_sorted(
                        TimelineKeyframe(bkf.time_sec, bkf.value, bkf.in_dv, bkf.out_dv, Float32(0.0), Float32(0.0), Float32(0.0), Float32(52.0), interp)
                    )
                break

    def upsert_keyframe(
        mut self, track_idx: Int, var kf: TimelineKeyframe, replace_tol_sec: Float32 = 0.02
    ) -> Bool:
        """Inserts or replaces a keyframe within `replace_tol_sec` on `track_idx`."""
        if track_idx < 0 or track_idx >= len(self.tracks):
            return False
        var existing = self.tracks[track_idx].find_keyframe_near(kf.time_sec, replace_tol_sec)
        if existing >= 0:
            self.tracks[track_idx].keyframes[existing] = kf^
        else:
            self.tracks[track_idx].add_keyframe_sorted(kf^)
        if self.tracks[track_idx].kind == TRACK_FLOAT_CURVE:
            self.sync_curve_track_from_dope(track_idx)
        return True

    def insert_keyframe_at_playhead(mut self, track_idx: Int) -> Int:
        """Inserts a new keyframe at the current playhead on `track_idx` (snapped to `fps`)."""
        if track_idx < 0 or track_idx >= len(self.tracks):
            return -1
        var f = Float32(Int(self.playhead_sec * Float32(self.fps) + Float32(0.5)))
        var t = max(Float32(0.0), min(self.duration_sec, f / Float32(self.fps)))
        var ev = self.evaluate_at(t)
        var kind = self.tracks[track_idx].kind
        var kf: TimelineKeyframe
        if kind == TRACK_CAMERA_CUT:
            kf = TimelineKeyframe(
                t,
                ev.cam_eye.x, ev.cam_eye.y, ev.cam_eye.z,
                ev.cam_target.x, ev.cam_target.y, ev.cam_target.z,
                ev.cam_fov_deg, INTERP_BEZIER, "Key",
            )
        elif kind == TRACK_ENTITY_TRS:
            kf = TimelineKeyframe(t, Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0), Float32(1.0), Float32(1.0), Float32(52.0), INTERP_BEZIER, "Key")
        else:
            var cv = Float32(1.0)
            var cidx = self.tracks[track_idx].curve_track_idx
            if cidx >= 0 and cidx < len(self.curve_tracks):
                cv = self.curve_tracks[cidx].evaluate(t)
            kf = TimelineKeyframe(t, cv, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(52.0), INTERP_BEZIER, "Key")
        _ = self.upsert_keyframe(track_idx, kf^)
        var k_idx = self.tracks[track_idx].find_keyframe_near(t, Float32(0.05))
        self.selected_track = track_idx
        self.selected_kf_idx = k_idx
        return k_idx

    def move_keyframe(mut self, track_idx: Int, kf_idx: Int, new_time_sec: Float32) -> Int:
        if track_idx < 0 or track_idx >= len(self.tracks):
            return -1
        var f = Float32(Int(new_time_sec * Float32(self.fps) + Float32(0.5)))
        var snapped = max(Float32(0.0), min(self.duration_sec, f / Float32(self.fps)))
        var idx = self.tracks[track_idx].move_keyframe(kf_idx, snapped)
        if self.tracks[track_idx].kind == TRACK_FLOAT_CURVE:
            self.sync_curve_track_from_dope(track_idx)
        return idx

    def delete_keyframe(mut self, track_idx: Int, kf_idx: Int) -> Bool:
        if track_idx < 0 or track_idx >= len(self.tracks):
            return False
        var ok = self.tracks[track_idx].remove_keyframe(kf_idx)
        if ok and self.tracks[track_idx].kind == TRACK_FLOAT_CURVE:
            self.sync_curve_track_from_dope(track_idx)
        if ok and self.selected_track == track_idx and self.selected_kf_idx == kf_idx:
            self.selected_kf_idx = -1
        return ok

    def trim_clip(mut self, track_idx: Int, clip_idx: Int, new_start_sec: Float32, new_end_sec: Float32) -> Bool:
        """Trims or slides a `MotionBricksClip` while enforcing `[0, duration_sec]` and `>= 0.1s` span."""
        if track_idx < 0 or track_idx >= len(self.tracks):
            return False
        if clip_idx < 0 or clip_idx >= len(self.tracks[track_idx].clips):
            return False
        var s = max(Float32(0.0), min(self.duration_sec - Float32(0.1), new_start_sec))
        var e = max(s + Float32(0.1), min(self.duration_sec, new_end_sec))
        self.tracks[track_idx].clips[clip_idx].start_sec = s
        self.tracks[track_idx].clips[clip_idx].end_sec = e
        return True

    def toggle_track_mute(mut self, track_idx: Int) -> Bool:
        if track_idx < 0 or track_idx >= len(self.tracks):
            return False
        self.tracks[track_idx].muted = not self.tracks[track_idx].muted
        var cidx = self.tracks[track_idx].curve_track_idx
        if cidx >= 0 and cidx < len(self.curve_tracks):
            self.curve_tracks[cidx].muted = self.tracks[track_idx].muted
        return True

    def bind_combat_timing(mut self, timing: CombatTiming, source_path: String = ""):
        """Docks a `CombatTiming` preset into the Timeline's interactive combat sub-lane with optional `.json` write-back path."""
        self.combat_fps = max(1, timing.fps)
        self.combat_end_frame = max(4, timing.end)
        self.combat_impact_frame = timing.impact
        self.combat_close_frame = timing.close
        self.combat_chain_frame = timing.chain
        self.combat_reach = timing.reach
        if source_path.byte_length() > 0:
            self.combat_source_path = source_path
        self.bound_combat_preset = True

    def sync_to_combat_timing(self, mut timing: CombatTiming):
        """Writes edited combat sub-lane markers back into a live `CombatTiming` struct."""
        timing.fps = max(1, self.combat_fps)
        timing.end = max(4, self.combat_end_frame)
        timing.impact = self.combat_impact_frame
        timing.close = self.combat_close_frame
        timing.chain = self.combat_chain_frame
        timing.reach = self.combat_reach

    def save_combat_timing_json(self, path_override: String = "") -> Bool:
        """Two-way write-back: persists edited `CombatTiming` markers to `combat_source_path` (or `path_override`)."""
        var dst = path_override if path_override.byte_length() > 0 else self.combat_source_path
        if dst.byte_length() == 0:
            return False
        try:
            var t = CombatTiming(dst)
            self.sync_to_combat_timing(t)
            t.save(dst)
            return True
        except:
            return False

    def move_combat_marker(mut self, marker_idx: Int, target_frame: Int) -> Bool:
        """Moves combat marker `0=impact`, `1=close`, `2=chain` preserving strict monotonic frame order."""
        var f = max(0, min(self.combat_end_frame - 1, target_frame))
        if marker_idx == 0:
            var clamped = min(f, self.combat_close_frame - 1)
            var changed = clamped != self.combat_impact_frame
            self.combat_impact_frame = max(0, clamped)
            return changed
        if marker_idx == 1:
            var clamped = max(self.combat_impact_frame + 1, min(f, self.combat_chain_frame))
            var changed = clamped != self.combat_close_frame
            self.combat_close_frame = clamped
            return changed
        if marker_idx == 2:
            var clamped = max(self.combat_close_frame, min(f, self.combat_end_frame - 1))
            var changed = clamped != self.combat_chain_frame
            self.combat_chain_frame = clamped
            return changed
        return False

    @staticmethod
    def _motion_cue_default_label(kind: Int) -> String:
        var ck = cue_kind(kind)
        return ck if ck.byte_length() > 0 else ("Cue#" + String(kind))

    def bind_motion_sequence(mut self, seq: MotionSequence, source_path: String = ""):
        """Docks and caches a `MotionSequence` preset's cue events, cue phase & clip overlap into
        `TimelinePanelState` with cached `MotionPlayer`/`MotionTools` reuse (`#102`)."""
        self.motion_overlap = max(Float32(0.0), min(Float32(1.0), seq.overlap))
        self.motion_cue_phase = max(Float32(0.0), min(Float32(1.0), seq.cue))
        self.motion_fps = Int(TRACK_FPS)
        self.motion_cue_frames.clear()
        self.motion_cue_kinds.clear()
        self.motion_cue_labels.clear()
        for i in range(len(seq.events)):
            self.motion_cue_frames.append(seq.events[i].frame)
            self.motion_cue_kinds.append(seq.events[i].kind)
            self.motion_cue_labels.append(Self._motion_cue_default_label(seq.events[i].kind))
        self.motion_selected_cue = 0 if len(self.motion_cue_frames) > 0 else -1
        if source_path.byte_length() > 0:
            self.motion_source_path = source_path
        self.cached_motion_sequence = seq.copy()
        self.cached_motion_player = None
        self.cached_motion_player_model_id = UInt64(0)
        self.cached_motion_player_key = String("")
        self.cached_motion_tools = MotionTools()
        self.motion_contact_gizmo = MotionContactGizmoSnapshot()
        self.bound_motion_preset = True

    def add_motion_cue(mut self, frame: Int, kind: Int = 0, label: String = "") -> Int:
        """Inserts or updates a sorted motion cue at `(frame, kind)` directly in `TimelinePanelState` (`#102`)."""
        var f = max(0, frame)
        var k = max(0, min(3, kind))
        var lbl = label if label.byte_length() > 0 else Self._motion_cue_default_label(k)
        # Keep `motion_cue_kinds` & `motion_cue_labels` aligned with `motion_cue_frames`
        while len(self.motion_cue_kinds) < len(self.motion_cue_frames):
            self.motion_cue_kinds.append(0)
        while len(self.motion_cue_labels) < len(self.motion_cue_frames):
            self.motion_cue_labels.append(Self._motion_cue_default_label(0))
        for i in range(len(self.motion_cue_frames)):
            if self.motion_cue_frames[i] == f and self.motion_cue_kinds[i] == k:
                self.motion_cue_labels[i] = lbl
                self.motion_selected_cue = i
                self.dirty_json_save = True
                return i
        var pos = len(self.motion_cue_frames)
        for i in range(len(self.motion_cue_frames)):
            if self.motion_cue_frames[i] > f or (self.motion_cue_frames[i] == f and self.motion_cue_kinds[i] > k):
                pos = i
                break
        self.motion_cue_frames.append(f)
        self.motion_cue_kinds.append(k)
        self.motion_cue_labels.append(lbl)
        var idx = len(self.motion_cue_frames) - 1
        while idx > pos:
            self.motion_cue_frames[idx] = self.motion_cue_frames[idx - 1]
            self.motion_cue_kinds[idx] = self.motion_cue_kinds[idx - 1]
            self.motion_cue_labels[idx] = self.motion_cue_labels[idx - 1]
            idx -= 1
        self.motion_cue_frames[pos] = f
        self.motion_cue_kinds[pos] = k
        self.motion_cue_labels[pos] = lbl
        self.motion_selected_cue = pos
        self.dirty_json_save = True
        return pos

    def edit_motion_cue(mut self, cue_idx: Int, frame: Int, kind: Int = -1, label: String = "") -> Int:
        """Edits an existing motion cue's frame, kind, and/or label, preserving sorted order (`#102`)."""
        if cue_idx < 0 or cue_idx >= len(self.motion_cue_frames):
            return -1
        while len(self.motion_cue_kinds) < len(self.motion_cue_frames):
            self.motion_cue_kinds.append(0)
        while len(self.motion_cue_labels) < len(self.motion_cue_frames):
            self.motion_cue_labels.append(Self._motion_cue_default_label(0))
        var k = self.motion_cue_kinds[cue_idx] if kind < 0 else max(0, min(3, kind))
        var lbl = label if label.byte_length() > 0 else (
            Self._motion_cue_default_label(k) if kind >= 0 else self.motion_cue_labels[cue_idx]
        )
        _ = self.motion_cue_frames.pop(cue_idx)
        _ = self.motion_cue_kinds.pop(cue_idx)
        _ = self.motion_cue_labels.pop(cue_idx)
        return self.add_motion_cue(frame, k, lbl)

    def move_motion_cue(mut self, cue_idx: Int, target_frame: Int) -> Int:
        """Drags/moves a motion cue to `target_frame`, keeping cues sorted (`#102`)."""
        return self.edit_motion_cue(cue_idx, max(0, target_frame))

    def delete_motion_cue(mut self, cue_idx: Int) -> Bool:
        """Deletes a motion cue by index directly from `TimelinePanelState` (`#102`)."""
        if cue_idx < 0 or cue_idx >= len(self.motion_cue_frames):
            return False
        _ = self.motion_cue_frames.pop(cue_idx)
        if cue_idx < len(self.motion_cue_kinds):
            _ = self.motion_cue_kinds.pop(cue_idx)
        if cue_idx < len(self.motion_cue_labels):
            _ = self.motion_cue_labels.pop(cue_idx)
        if self.motion_selected_cue >= len(self.motion_cue_frames):
            self.motion_selected_cue = len(self.motion_cue_frames) - 1
        self.dirty_json_save = True
        return True

    def set_motion_overlap(mut self, overlap: Float32) -> Bool:
        var clamped = max(Float32(0.05), min(Float32(1.0), overlap))
        var changed = abs(clamped - self.motion_overlap) > Float32(1.0e-5)
        self.motion_overlap = clamped
        if changed:
            self.dirty_json_save = True
        return changed

    def scrub_to_motion_cue(mut self, cue_idx: Int) -> Bool:
        """Scrubs the timeline playhead directly to motion cue `cue_idx` (`#102`)."""
        if cue_idx < 0 or cue_idx >= len(self.motion_cue_frames):
            return False
        var mfps = Float32(max(1, self.motion_fps))
        var t_sec = max(Float32(0.0), min(self.duration_sec, Float32(self.motion_cue_frames[cue_idx]) / mfps))
        self.prev_playhead_sec = self.playhead_sec
        self.playhead_sec = t_sec
        self.motion_selected_cue = cue_idx
        return True

    def step_motion_cue(mut self, forward: Bool) -> Int:
        """Jumps playhead to the next (`forward=True`) or previous (`forward=False`) motion cue."""
        var n = len(self.motion_cue_frames)
        if n == 0:
            return -1
        var mfps = Float32(max(1, self.motion_fps))
        var cur_f = Int(self.playhead_sec * mfps + Float32(0.5))
        if forward:
            for i in range(n):
                if self.motion_cue_frames[i] > cur_f:
                    _ = self.scrub_to_motion_cue(i)
                    return i
        else:
            for j in range(n):
                var i = n - 1 - j
                if self.motion_cue_frames[i] < cur_f:
                    _ = self.scrub_to_motion_cue(i)
                    return i
        return -1

    def crossed_motion_cues(self, from_sec: Float32, to_sec: Float32) -> List[Int]:
        """Returns indices of motion cues crossed forward in `(from_sec, to_sec]`."""
        var out = List[Int]()
        if to_sec < from_sec:
            return out^
        var mfps = Float32(max(1, self.motion_fps))
        for i in range(len(self.motion_cue_frames)):
            var ct = Float32(self.motion_cue_frames[i]) / mfps
            if from_sec < ct and ct <= to_sec:
                out.append(i)
        return out^

    def cycle_motion_cue_kind(mut self, idx: Int) -> Int:
        """Cycles cue `idx`'s kind through `0..3` (`Footstep`, `Cloth`, `Dust`, `Shake`, `#102`).
        Returns the new kind or `-1` if out of range."""
        if idx < 0 or idx >= len(self.motion_cue_frames):
            return -1
        while len(self.motion_cue_kinds) < len(self.motion_cue_frames):
            self.motion_cue_kinds.append(0)
        while len(self.motion_cue_labels) < len(self.motion_cue_frames):
            self.motion_cue_labels.append(cue_kind(0))
        var next_k = (self.motion_cue_kinds[idx] + 1) % 4
        if next_k < 0:
            next_k = 0
        self.motion_cue_kinds[idx] = next_k
        self.motion_cue_labels[idx] = cue_kind(next_k)
        self.dirty_json_save = True
        return next_k

    def trigger_crossed_motion_cues(mut self, from_sec: Float32, to_sec: Float32) -> List[Int]:
        """Fires and records any `MotionCue` markers crossed in `(from_sec, to_sec]` (`#102`)."""
        var crossed = self.crossed_motion_cues(from_sec, to_sec)
        self.last_motion_cue_eval_sec = to_sec
        self.last_triggered_cue_indices.clear()
        self.last_triggered_cue_kinds.clear()
        for i in range(len(crossed)):
            var ci = crossed[i]
            self.last_triggered_cue_indices.append(ci)
            var k = self.motion_cue_kinds[ci] if ci < len(self.motion_cue_kinds) else 0
            self.last_triggered_cue_kinds.append(k)
            self.motion_cue_trigger_count += 1
        return crossed^

    @staticmethod
    def _motion_player_cache_key(seq: MotionSequence, node_count: Int) -> String:
        var mk = String("")
        for i in range(len(seq.markers)):
            if i > 0:
                mk += ","
            mk += seq.markers[i]
        return (
            seq.first + "|" + seq.second + "|" + seq.contact + "|" + seq.support
            + "|" + mk + "|" + String(node_count)
        )

    def _ensure_cached_motion_player(
        mut self, model: NativeModel, model_id: UInt64, seq: MotionSequence
    ) raises -> Bool:
        var key = Self._motion_player_cache_key(seq, len(model.nodes))
        if (
            self.cached_motion_player
            and self.cached_motion_player_model_id == model_id
            and self.cached_motion_player_key == key
        ):
            return True
        self.cached_motion_player = MotionPlayer(model, seq)
        self.cached_motion_player_model_id = model_id
        self.cached_motion_player_key = key
        self.cached_motion_player_builds += 1
        return True

    def _update_motion_contact_gizmo(
        mut self,
        model: NativeModel,
        seq: MotionSequence,
        wall: Placement,
        placed: Placement,
        cur_sec: Float32,
    ):
        var gz = MotionContactGizmoSnapshot()
        gz.active = True
        var mfps = Float32(max(1, self.motion_fps))
        gz.frame = max(0, Int(max(Float32(0.0), cur_sec) * mfps + Float32(0.5)))
        gz.actor_pos = placed.position
        gz.ledge_world = wall.position
        if self.cached_motion_player:
            ref pl = self.cached_motion_player.value()
            if pl.contact >= 0:
                gz.has_contact = True
                gz.contact_world = placed.to_world(pl.bones.global_position(pl.contact))
            if pl.wrist >= 0:
                gz.has_support = True
                gz.support_world = placed.to_world(pl.bones.global_position(pl.wrist))
            for mi in range(len(pl.markers)):
                var mname = seq.markers[mi] if mi < len(seq.markers) else ("marker_" + String(mi))
                var mpos = placed.to_world(pl.bones.global_position(pl.markers[mi]))
                gz.marker_names.append(mname)
                gz.marker_world_positions.append(mpos)
            var active_m = self.cached_motion_tools.marker
            if active_m >= 0 and active_m < len(gz.marker_world_positions):
                self.cached_motion_tools.shown_joint = gz.marker_world_positions[active_m]
            elif gz.has_contact:
                self.cached_motion_tools.shown_joint = gz.contact_world
            else:
                self.cached_motion_tools.shown_joint = placed.position
            gz.pin_active = self.cached_motion_tools.pinned
            gz.pin_anchor = self.cached_motion_tools.anchor
            gz.pin_frame = self.cached_motion_tools.pin_frame
            gz.first_slip_frame = self.cached_motion_tools.first_slip
            if gz.pin_active:
                gz.drift_mm = gz.pin_anchor.distance_to(self.cached_motion_tools.shown_joint) * Float32(1000.0)
        self.motion_contact_gizmo = gz^

    def pin_motion_contact_at_current_frame(
        mut self,
        model: NativeModel,
        model_id: UInt64,
        wall: Placement,
        marker_idx: Int = 0,
    ) -> Bool:
        """Pins a `MotionTools` contact marker at the current playhead frame and computes `first_slip` (`#102`)."""
        if not self.cached_motion_sequence:
            if self.motion_source_path.byte_length() == 0:
                return False
            try:
                var sp = self.motion_source_path
                var loaded = MotionSequence(sp)
                self.bind_motion_sequence(loaded, source_path=sp)
            except:
                return False
        if not self.cached_motion_sequence:
            return False
        var seq = self.cached_motion_sequence.value().copy()
        self.sync_to_motion_sequence(seq)
        try:
            _ = self._ensure_cached_motion_player(model, model_id, seq)
            if not self.cached_motion_player:
                return False
            var cur_sec = max(Float32(0.0), self.playhead_sec)
            _ = self.cached_motion_player.value().sample(model, seq, wall, cur_sec)
            var m_count = len(self.cached_motion_player.value().markers)
            if m_count == 0:
                return False
            var eff_m = max(0, min(m_count - 1, marker_idx))
            self.cached_motion_tools.marker = eff_m
            var cur_f = max(0, Int(cur_sec * Float32(max(1, self.motion_fps)) + Float32(0.5)))
            var anchor = frame_joint(self.cached_motion_player.value(), model, seq, cur_f, eff_m)
            self.cached_motion_tools.pin(model, seq, self.cached_motion_player.value(), cur_f, anchor)
            # Re-sample at cur_sec so cached player.bones.pose stays at playhead after slip scan
            var placed = self.cached_motion_player.value().sample(model, seq, wall, cur_sec)
            self._update_motion_contact_gizmo(model, seq, wall, placed, cur_sec)
            return True
        except:
            return False

    def evaluate_cached_motion_player(
        mut self,
        model: NativeModel,
        model_id: UInt64,
        wall: Placement,
        prev_sec: Float32,
        cur_sec: Float32,
        mut out_skeleton: SkeletonInstance,
        write_skeleton: Bool = True,
        trigger_cues: Bool = True,
    ) -> Tuple[Bool, Placement, List[Int]]:
        """Evaluates the cached `MotionSequence` + `MotionPlayer` + `MotionTools` at `cur_sec`,
        writing `player.bones.pose` directly into `out_skeleton` and refreshing viewport contact-pin/slip/ledge gizmos (`#102`)."""
        var crossed = self.trigger_crossed_motion_cues(prev_sec, cur_sec) if trigger_cues else List[Int]()
        if not self.cached_motion_sequence:
            if self.motion_source_path.byte_length() == 0:
                return (False, wall, crossed^)
            try:
                var sp = self.motion_source_path
                var loaded = MotionSequence(sp)
                self.bind_motion_sequence(loaded, source_path=sp)
            except:
                return (False, wall, crossed^)
        if not self.cached_motion_sequence:
            return (False, wall, crossed^)
        var seq = self.cached_motion_sequence.value().copy()
        self.sync_to_motion_sequence(seq)
        self.cached_motion_sequence = seq.copy()
        try:
            _ = self._ensure_cached_motion_player(model, model_id, seq)
            if not self.cached_motion_player:
                return (False, wall, crossed^)
            var eff_t = max(Float32(0.0), cur_sec)
            var placed = self.cached_motion_player.value().sample(model, seq, wall, eff_t)
            if write_skeleton:
                out_skeleton.apply_pose(self.cached_motion_player.value().bones.pose, model)
            self._update_motion_contact_gizmo(model, seq, wall, placed, eff_t)
            self.motion_player_eval_count += 1
            self.motion_player_last_pos = placed.position
            return (True, placed, crossed^)
        except:
            return (False, wall, crossed^)

    def evaluate_motion_player_at(
        mut self,
        model: NativeModel,
        sequence: MotionSequence,
        wall: Placement,
        prev_sec: Float32,
        cur_sec: Float32,
        trigger_cues: Bool = True,
        model_id: UInt64 = UInt64(1),
    ) -> Tuple[Bool, Placement, List[Int]]:
        """Steps cached `MotionPlayer` for `sequence` at `cur_sec` and optionally triggers crossed cues (`#102`)."""
        var crossed = self.trigger_crossed_motion_cues(prev_sec, cur_sec) if trigger_cues else List[Int]()
        try:
            self.cached_motion_sequence = sequence.copy()
            _ = self._ensure_cached_motion_player(model, model_id, sequence)
            if not self.cached_motion_player:
                return (False, wall, crossed^)
            var eff_t = max(Float32(0.0), cur_sec)
            var placed = self.cached_motion_player.value().sample(model, sequence, wall, eff_t)
            self._update_motion_contact_gizmo(model, sequence, wall, placed, eff_t)
            self.motion_player_eval_count += 1
            self.motion_player_last_pos = placed.position
            return (True, placed, crossed^)
        except:
            return (False, wall, crossed^)

    def sync_to_motion_sequence(self, mut seq: MotionSequence):
        """Writes edited motion overlap, cue phase, and full add/edit/delete cue events back into `seq` (`#102`)."""
        seq.overlap = max(Float32(0.05), min(Float32(1.0), self.motion_overlap))
        seq.cue = max(Float32(0.0), min(Float32(1.0), self.motion_cue_phase))
        seq.events.clear()
        for i in range(len(self.motion_cue_frames)):
            var k = self.motion_cue_kinds[i] if i < len(self.motion_cue_kinds) else 0
            seq.set_event(self.motion_cue_frames[i], k)

    def save_motion_sequence_json(self, path_override: String = "") -> Bool:
        """Two-way write-back: persists edited `MotionSequence` cues & overlap to `motion_source_path` (or `path_override`)."""
        var dst = path_override if path_override.byte_length() > 0 else self.motion_source_path
        if dst.byte_length() == 0:
            return False
        try:
            var seq = MotionSequence(dst)
            self.sync_to_motion_sequence(seq)
            seq.save(dst)
            return True
        except:
            return False

    def add_motionbricks_clip(
        mut self,
        track_idx: Int,
        entity_id: Int,
        start_sec: Float32,
        end_sec: Float32,
        from_pose: String,
        to_pose: String,
        foot_lock: Bool = True,
        seed: UInt64 = 1337,
    ) -> Int:
        if track_idx < 0 or track_idx >= len(self.tracks):
            return -1
        var cid = self.next_clip_id
        self.next_clip_id += 1
        self.tracks[track_idx].clips.append(
            MotionBricksClip(cid, entity_id, start_sec, end_sec, from_pose, to_pose, foot_lock, seed)
        )
        return len(self.tracks[track_idx].clips) - 1

    def synthesize_motionbricks_clip_with_worker(
        mut self,
        track_idx: Int,
        clip_idx: Int,
        mut worker: MotionBricksWorker,
    ) -> Bool:
        """Synthesizes real foot-locked `NeuralMotionClip` frames via `MotionBricksWorker`."""
        if track_idx < 0 or track_idx >= len(self.tracks):
            return False
        if clip_idx < 0 or clip_idx >= len(self.tracks[track_idx].clips):
            return False
        ref clip = self.tracks[track_idx].clips[clip_idx]
        var dur = max(Float32(0.1), clip.end_sec - clip.start_sec)
        var target_frames = max(4, min(120, Int(dur * Float32(self.fps) + Float32(0.5))))

        # Build deterministic start/goal pose hints from `(from_pose, to_pose, seed)`
        var seed_h = UInt64(0xCBF29CE484222325)
        seed_h = _tl_hash_u64(seed_h, clip.seed)
        for b in clip.from_pose.as_bytes():
            seed_h = _tl_hash_u64(seed_h, UInt64(b))
        var dst_h = UInt64(0xCBF29CE484222325)
        dst_h = _tl_hash_u64(dst_h, clip.seed ^ UInt64(0x9E3779B97F4A7C15))
        for b in clip.to_pose.as_bytes():
            dst_h = _tl_hash_u64(dst_h, UInt64(b))

        var head_x = Float32(1.0) if (dst_h & UInt64(1)) == 0 else Float32(0.7071)
        var head_z = Float32(0.0) if (dst_h & UInt64(1)) == 0 else Float32(0.7071)
        var stride_m = Float32(0.6) + Float32(Int(dst_h % UInt64(100))) * Float32(0.014)
        var start_y = Float32(0.88) + Float32(Int(seed_h % UInt64(15))) * Float32(0.005)
        var n_joints = 8

        var comp = NeuralInbetweenComponent()
        for f in range(NEURAL_CONTEXT_FRAMES):
            var pose = List[MbXform](capacity=n_joints)
            for j in range(n_joints):
                var px = Float32(f) * Float32(0.04) * head_x if j == 0 else Float32(0.0)
                var py = start_y if j == 0 else Float32(0.15) * Float32(j)
                var pz = Float32(f) * Float32(0.04) * head_z if j == 0 else Float32(0.0)
                pose.append(MbXform(MbVec3(px, py, pz), MbQuat.identity()))
            comp.push_context_pose(pose)

        var tgt_poses = List[List[MbXform]]()
        var goal = List[MbXform](capacity=n_joints)
        for j in range(n_joints):
            var px = stride_m * head_x if j == 0 else Float32(0.0)
            var py = start_y + Float32(0.04) if j == 0 else Float32(0.15) * Float32(j)
            var pz = stride_m * head_z if j == 0 else Float32(0.0)
            goal.append(MbXform(MbVec3(px, py, pz), MbQuat.identity()))
        tgt_poses.append(goal^)
        _ = comp.enqueue_target(
            tgt_poses^,
            desired_heading_x=head_x,
            desired_heading_z=head_z,
            priority=2,
        )
        var pumped = worker.pump_sync(comp)
        if not pumped:
            return False
        _ = comp.swap_buffers_if_ready(force=True)
        var synth_clip = comp.front_clip.copy()
        if synth_clip.is_empty():
            return False
        var actual_frames = synth_clip.num_frames()
        # Hash the REAL synthesized joint transforms & foot contact curves (never string-only!)
        var h = UInt64(0xCBF29CE484222325)
        h = _tl_hash_u64(h, UInt64(actual_frames))
        h = _tl_hash_u64(h, UInt64(1 if synth_clip.from_neural_model else 0))
        h = _tl_hash_u64(h, UInt64(1 if clip.foot_lock else 0))
        for fi in range(actual_frames):
            if len(synth_clip.poses[fi]) > 0:
                var root_p = synth_clip.poses[fi][0].p
                h = _tl_hash_f32(h, root_p.x)
                h = _tl_hash_f32(h, root_p.y)
                h = _tl_hash_f32(h, root_p.z)
            if fi < len(synth_clip.contacts):
                h = _tl_hash_f32(h, synth_clip.contacts[fi][0])
                h = _tl_hash_f32(h, synth_clip.contacts[fi][2])

        self.tracks[track_idx].clips[clip_idx].synthesized = True
        self.tracks[track_idx].clips[clip_idx].synthesized_frames = max(actual_frames, target_frames)
        self.tracks[track_idx].clips[clip_idx].from_neural_model = synth_clip.from_neural_model
        self.tracks[track_idx].clips[clip_idx].pose_hash = h
        self.tracks[track_idx].clips[clip_idx].neural_clip = synth_clip^
        return True

    def bind_neural_clip(
        mut self,
        track_idx: Int,
        clip_idx: Int,
        var neural_clip: NeuralMotionClip,
    ) -> Bool:
        """Binds a generated `NeuralMotionClip` (e.g. from `KimodoWorker`) directly onto a Timeline clip,
        hashing its real joint poses & foot contacts for live playback and scrubbing."""
        if track_idx < 0 or track_idx >= len(self.tracks):
            return False
        if clip_idx < 0 or clip_idx >= len(self.tracks[track_idx].clips):
            return False
        var actual_frames = neural_clip.num_frames()
        if actual_frames <= 0:
            return False
        var h = UInt64(0xCBF29CE484222325)
        h = _tl_hash_u64(h, UInt64(actual_frames))
        h = _tl_hash_u64(h, UInt64(1 if neural_clip.from_neural_model else 0))
        for fi in range(actual_frames):
            if len(neural_clip.poses[fi]) > 0:
                var rp = neural_clip.poses[fi][0].p
                h = _tl_hash_f32(h, rp.x)
                h = _tl_hash_f32(h, rp.y)
                h = _tl_hash_f32(h, rp.z)
            if fi < len(neural_clip.contacts):
                h = _tl_hash_f32(h, neural_clip.contacts[fi][0])
                h = _tl_hash_f32(h, neural_clip.contacts[fi][2])
        self.tracks[track_idx].clips[clip_idx].synthesized = True
        self.tracks[track_idx].clips[clip_idx].synthesized_frames = actual_frames
        self.tracks[track_idx].clips[clip_idx].from_neural_model = neural_clip.from_neural_model
        self.tracks[track_idx].clips[clip_idx].pose_hash = h
        self.tracks[track_idx].clips[clip_idx].neural_clip = neural_clip^
        return True

    def synthesize_motionbricks_clip(mut self, track_idx: Int, clip_idx: Int) -> Bool:
        """Deterministically synthesizes foot-locked MotionBricks frames via `MotionBricksWorker`."""
        var worker = MotionBricksWorker.auto_load(make_default_soma_skeleton())
        return self.synthesize_motionbricks_clip_with_worker(track_idx, clip_idx, worker)

    def seed_default_sequence_if_empty(mut self):
        """Populates a canonical 4-track sequence so Studio's docked Timeline is immediately live."""
        if len(self.tracks) > 0:
            return
        var cam_t = self.add_track(TRACK_CAMERA_CUT, "Director Camera")
        self.tracks[cam_t].add_keyframe_sorted(
            TimelineKeyframe(0.0, 0.0, 3.2, 8.5, 0.0, 1.0, 0.0, 50.0, INTERP_BEZIER, "Establishing")
        )
        self.tracks[cam_t].add_keyframe_sorted(
            TimelineKeyframe(4.0, 4.5, 2.4, 5.0, 0.0, 1.2, 0.0, 42.0, INTERP_BEZIER, "Hero Orbit")
        )
        self.tracks[cam_t].add_keyframe_sorted(
            TimelineKeyframe(8.0, -3.8, 3.6, 7.2, 0.0, 1.0, 0.0, 54.0, INTERP_BEZIER, "Wide Pull")
        )

        var trs_t = self.add_track(TRACK_ENTITY_TRS, "Hero TRS", target_entity_id=0)
        self.tracks[trs_t].add_keyframe_sorted(
            TimelineKeyframe(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 52.0, INTERP_LINEAR, "Start")
        )
        self.tracks[trs_t].add_keyframe_sorted(
            TimelineKeyframe(4.0, 2.0, 0.5, -1.0, 1.15, 1.15, 1.15, 52.0, INTERP_BEZIER, "Apex")
        )

        var crv_t = self.add_track(TRACK_FLOAT_CURVE, "Exposure Pulse")
        self.tracks[crv_t].add_keyframe_sorted(
            TimelineKeyframe(0.0, 1.0, 0.0, 0.3, 0.0, 0.0, 0.0, 52.0, INTERP_BEZIER, "Base")
        )
        self.tracks[crv_t].add_keyframe_sorted(
            TimelineKeyframe(4.0, 1.35, 0.0, -0.2, 0.0, 0.0, 0.0, 52.0, INTERP_BEZIER, "Peak")
        )
        self.tracks[crv_t].add_keyframe_sorted(
            TimelineKeyframe(8.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 52.0, INTERP_BEZIER, "Settle")
        )
        self.sync_curve_track_from_dope(crv_t)

        var mb_t = self.add_track(TRACK_MOTIONBRICKS_CLIP, "MotionBricks Inbetween", target_entity_id=0)
        var ci = self.add_motionbricks_clip(mb_t, 0, 1.5, 3.2, "idle_stance", "hero_dash", True, 42)
        _ = self.synthesize_motionbricks_clip(mb_t, ci)

        if len(self.motion_cue_frames) == 0:
            self.motion_cue_frames.append(12)
            self.motion_cue_labels.append("FootPlant")
            self.motion_cue_frames.append(28)
            self.motion_cue_labels.append("DustBurst")

    def evaluate_at(self, time_sec: Float32) -> TimelineEvalResult:
        """Deterministically evaluates all active tracks at quantized `time_sec`."""
        var clamped = max(Float32(0.0), min(self.duration_sec, time_sec))
        var frame_idx = Int(clamped * Float32(self.fps) + Float32(0.5))
        var q_time = Float32(frame_idx) / Float32(self.fps)
        var res = TimelineEvalResult(q_time, frame_idx)
        var h = UInt64(0xCBF29CE484222325)
        h = _tl_hash_u64(h, UInt64(frame_idx))

        for ti in range(len(self.tracks)):
            ref tr = self.tracks[ti]
            if tr.muted:
                continue

            if tr.kind == TRACK_MOTIONBRICKS_CLIP:
                for ci in range(len(tr.clips)):
                    ref cl = tr.clips[ci]
                    if q_time >= cl.start_sec and q_time <= cl.end_sec:
                        var span = max(Float32(1.0e-4), cl.end_sec - cl.start_sec)
                        var u = (q_time - cl.start_sec) / span
                        var w = _smoothstep(u)
                        res.active_neural_clips.append(cl.from_pose + "->" + cl.to_pose)
                        res.active_neural_blend = w
                        res.active_neural_entity_id = cl.entity_id
                        res.active_neural_from_model = cl.from_neural_model
                        if not cl.neural_clip.is_empty():
                            var clip_dur = max(Float32(1.0e-4), cl.neural_clip.duration_seconds())
                            var samp = cl.neural_clip.sample(u * clip_dur)
                            res.active_neural_contacts = samp.contacts
                            if len(samp.pose) > 0:
                                var rp = samp.pose[0].p
                                var rq = samp.pose[0].q
                                res.active_neural_root_pos = Vec3(rp.x, rp.y, rp.z)
                                res.active_neural_root_rot = Quat(rq.x, rq.y, rq.z, rq.w)
                                h = _tl_hash_f32(h, rp.x)
                                h = _tl_hash_f32(h, rp.y)
                                h = _tl_hash_f32(h, rp.z)
                        h = _tl_hash_u64(h, cl.pose_hash)
                        h = _tl_hash_f32(h, w)
                continue

            var nk = len(tr.keyframes)
            if nk == 0:
                continue
            var k0 = 0
            var k1 = 0
            var alpha = Float32(0.0)
            if q_time <= tr.keyframes[0].time_sec:
                k0 = 0
                k1 = 0
            elif q_time >= tr.keyframes[nk - 1].time_sec:
                k0 = nk - 1
                k1 = nk - 1
            else:
                for ki in range(nk - 1):
                    if q_time >= tr.keyframes[ki].time_sec and q_time <= tr.keyframes[ki + 1].time_sec:
                        k0 = ki
                        k1 = ki + 1
                        var span = max(Float32(1.0e-5), tr.keyframes[k1].time_sec - tr.keyframes[k0].time_sec)
                        alpha = (q_time - tr.keyframes[k0].time_sec) / span
                        break

            ref a = tr.keyframes[k0]
            ref b = tr.keyframes[k1]
            var s = Float32(0.0) if a.interp == INTERP_STEP else (_smoothstep(alpha) if a.interp == INTERP_BEZIER else alpha)

            if tr.kind == TRACK_CAMERA_CUT:
                res.has_camera = True
                res.cam_eye = Vec3(
                    a.v0 + (b.v0 - a.v0) * s,
                    a.v1 + (b.v1 - a.v1) * s,
                    a.v2 + (b.v2 - a.v2) * s,
                )
                res.cam_target = Vec3(
                    a.v3 + (b.v3 - a.v3) * s,
                    a.v4 + (b.v4 - a.v4) * s,
                    a.v5 + (b.v5 - a.v5) * s,
                )
                res.cam_fov_deg = a.fov_deg + (b.fov_deg - a.fov_deg) * s
                h = _tl_hash_f32(h, res.cam_eye.x)
                h = _tl_hash_f32(h, res.cam_eye.y)
                h = _tl_hash_f32(h, res.cam_eye.z)
                h = _tl_hash_f32(h, res.cam_fov_deg)
            elif tr.kind == TRACK_ENTITY_TRS:
                var pos = Vec3(
                    a.v0 + (b.v0 - a.v0) * s,
                    a.v1 + (b.v1 - a.v1) * s,
                    a.v2 + (b.v2 - a.v2) * s,
                )
                var scl = Vec3(
                    a.v3 + (b.v3 - a.v3) * s,
                    a.v4 + (b.v4 - a.v4) * s,
                    a.v5 + (b.v5 - a.v5) * s,
                )
                var deg2rad = Float32(3.14159265 / 180.0)
                var rx = (a.rot_x + (b.rot_x - a.rot_x) * s) * deg2rad
                var ry = (a.rot_y + (b.rot_y - a.rot_y) * s) * deg2rad
                var rz = (a.rot_z + (b.rot_z - a.rot_z) * s) * deg2rad
                var rot_q = Quat.from_euler(rx, ry, rz)
                res.entity_ids.append(tr.target_entity_id)
                res.entity_positions.append(pos)
                res.entity_rotations.append(rot_q)
                res.entity_scales.append(scl)
                h = _tl_hash_f32(h, pos.x)
                h = _tl_hash_f32(h, pos.y)
                h = _tl_hash_f32(h, pos.z)
                h = _tl_hash_f32(h, rx)
                h = _tl_hash_f32(h, ry)
                h = _tl_hash_f32(h, rz)
            elif tr.kind == TRACK_FLOAT_CURVE:
                var val: Float32
                if (
                    tr.curve_track_idx >= 0
                    and tr.curve_track_idx < len(self.curve_tracks)
                    and len(self.curve_tracks[tr.curve_track_idx].keyframes) > 0
                ):
                    if self.curve_tracks[tr.curve_track_idx].muted:
                        continue
                    val = self.curve_tracks[tr.curve_track_idx].evaluate(q_time)
                elif a.interp == INTERP_BEZIER and k0 != k1:
                    val = _eval_hermite(a.v0, b.v0, a.v2, b.v1, alpha)
                else:
                    val = a.v0 + (b.v0 - a.v0) * s
                res.curve_names.append(tr.name)
                res.curve_values.append(val)
                h = _tl_hash_f32(h, val)

        # Also evaluate any standalone `TimelineCurveTrack`s not owned by a `TRACK_FLOAT_CURVE` track
        for ci in range(len(self.curve_tracks)):
            if self.curve_tracks[ci].muted or len(self.curve_tracks[ci].keyframes) == 0:
                continue
            var owned = False
            for ti in range(len(self.tracks)):
                if self.tracks[ti].curve_track_idx == ci:
                    owned = True
                    break
            if not owned:
                var cval = self.curve_tracks[ci].evaluate(q_time)
                res.curve_names.append(self.curve_tracks[ci].name)
                res.curve_values.append(cval)
                h = _tl_hash_f32(h, cval)

        res.eval_hash = h
        return res^

    def scrub_to(mut self, time_sec: Float32) -> TimelineEvalResult:
        self.prev_playhead_sec = self.playhead_sec
        self.playhead_sec = max(Float32(0.0), min(self.duration_sec, time_sec))
        return self.evaluate_at(self.playhead_sec)

    def scrubbed_backward(self) -> Bool:
        return self.playhead_sec + Float32(1.0e-4) < self.prev_playhead_sec

    def step_playback(mut self, dt: Float32) -> TimelineEvalResult:
        self.prev_playhead_sec = self.playhead_sec
        if self.playing and dt > Float32(0.0):
            self.playhead_sec += dt
            if self.playhead_sec > self.duration_sec:
                self.playhead_sec = Float32(0.0) if self.looping else self.duration_sec
                if not self.looping:
                    self.playing = False
        return self.evaluate_at(self.playhead_sec)

    def to_flseq_json(self) -> String:
        """Serializes the timeline sequence (tracks, keyframes with rotations, and MotionBricks clips) to `.flseq` JSON."""
        var ts = String("[")
        for ti in range(len(self.tracks)):
            if ti > 0:
                ts += ","
            ref tr = self.tracks[ti]
            var ks = String("[")
            for ki in range(len(tr.keyframes)):
                if ki > 0:
                    ks += ","
                ref kf = tr.keyframes[ki]
                var cam_cut_extra = String("")
                if tr.kind == TRACK_CAMERA_CUT:
                    cam_cut_extra = (
                        ',"blend_sec":'
                        + _tl_fmt_2dp(kf.blend_sec)
                        + ',"blend_curve":'
                        + String(kf.blend_curve)
                        + ',"priority":'
                        + String(kf.priority)
                        + ',"target_vcam_id":'
                        + String(kf.target_vcam_id)
                    )
                ks += (
                    '{"t":'
                    + _tl_fmt_2dp(kf.time_sec)
                    + ',"v":['
                    + _tl_fmt_2dp(kf.v0)
                    + ","
                    + _tl_fmt_2dp(kf.v1)
                    + ","
                    + _tl_fmt_2dp(kf.v2)
                    + ","
                    + _tl_fmt_2dp(kf.v3)
                    + ","
                    + _tl_fmt_2dp(kf.v4)
                    + ","
                    + _tl_fmt_2dp(kf.v5)
                    + '],"rot":['
                    + _tl_fmt_2dp(kf.rot_x)
                    + ","
                    + _tl_fmt_2dp(kf.rot_y)
                    + ","
                    + _tl_fmt_2dp(kf.rot_z)
                    + '],"fov":'
                    + _tl_fmt_2dp(kf.fov_deg)
                    + ',"interp":'
                    + String(kf.interp)
                    + ',"label":'
                    + json_quote(kf.label)
                    + cam_cut_extra
                    + "}"
                )
            ks += "]"
            var cs = String("[")
            for ci in range(len(tr.clips)):
                if ci > 0:
                    cs += ","
                ref cl = tr.clips[ci]
                cs += (
                    '{"id":'
                    + String(cl.clip_id)
                    + ',"entity_id":'
                    + String(cl.entity_id)
                    + ',"start_sec":'
                    + _tl_fmt_2dp(cl.start_sec)
                    + ',"end_sec":'
                    + _tl_fmt_2dp(cl.end_sec)
                    + ',"from_pose":'
                    + json_quote(cl.from_pose)
                    + ',"to_pose":'
                    + json_quote(cl.to_pose)
                    + ',"foot_lock":'
                    + ("true" if cl.foot_lock else "false")
                    + ',"seed":'
                    + String(cl.seed)
                    + ',"synthesized":'
                    + ("true" if cl.synthesized else "false")
                    + ',"from_neural_model":'
                    + ("true" if cl.from_neural_model else "false")
                    + "}"
                )
            cs += "]"
            ts += (
                '{"id":'
                + String(tr.track_id)
                + ',"kind":'
                + String(tr.kind)
                + ',"name":'
                + json_quote(tr.name)
                + ',"target_entity_id":'
                + String(tr.target_entity_id)
                + ',"muted":'
                + ("true" if tr.muted else "false")
                + ',"curve_track_idx":'
                + String(tr.curve_track_idx)
                + ',"keyframes":'
                + ks
                + ',"clips":'
                + cs
                + ',"clip_count":'
                + String(len(tr.clips))
                + "}"
            )
        ts += "]"
        var cts = String("[")
        for ci in range(len(self.curve_tracks)):
            if ci > 0:
                cts += ","
            ref ct = self.curve_tracks[ci]
            var bks = String("[")
            for ki in range(len(ct.keyframes)):
                if ki > 0:
                    bks += ","
                ref bkf = ct.keyframes[ki]
                bks += (
                    '{"t":' + _tl_fmt_2dp(bkf.time_sec)
                    + ',"v":' + _tl_fmt_2dp(bkf.value)
                    + ',"in_dt":' + _tl_fmt_2dp(bkf.in_dt)
                    + ',"in_dv":' + _tl_fmt_2dp(bkf.in_dv)
                    + ',"out_dt":' + _tl_fmt_2dp(bkf.out_dt)
                    + ',"out_dv":' + _tl_fmt_2dp(bkf.out_dv)
                    + ',"mode":' + String(bkf.tangent_mode)
                    + "}"
                )
            bks += "]"
            cts += (
                '{"id":' + String(ct.track_id)
                + ',"name":' + json_quote(ct.name)
                + ',"channel":' + json_quote(ct.channel)
                + ',"min_value":' + _tl_fmt_2dp(ct.min_value)
                + ',"max_value":' + _tl_fmt_2dp(ct.max_value)
                + ',"muted":' + ("true" if ct.muted else "false")
                + ',"keyframes":' + bks
                + "}"
            )
        cts += "]"
        var combat_json = (
            '{"fps":' + String(self.combat_fps)
            + ',"end":' + String(self.combat_end_frame)
            + ',"impact":' + String(self.combat_impact_frame)
            + ',"close":' + String(self.combat_close_frame)
            + ',"chain":' + String(self.combat_chain_frame)
            + ',"reach":' + _tl_fmt_2dp(self.combat_reach)
            + "}"
        )
        var mc_evs = String("[")
        for mi in range(len(self.motion_cue_frames)):
            if mi > 0:
                mc_evs += ","
            var mk = self.motion_cue_kinds[mi] if mi < len(self.motion_cue_kinds) else 0
            var ml = self.motion_cue_labels[mi] if mi < len(self.motion_cue_labels) else Self._motion_cue_default_label(mk)
            mc_evs += (
                '{"frame":' + String(self.motion_cue_frames[mi])
                + ',"kind":' + String(mk)
                + ',"label":' + json_quote(ml)
                + "}"
            )
        mc_evs += "]"
        var motion_cues_json = (
            '{"fps":' + String(self.motion_fps)
            + ',"overlap":' + _tl_fmt_2dp(self.motion_overlap)
            + ',"cue_phase":' + _tl_fmt_2dp(self.motion_cue_phase)
            + ',"source_path":' + json_quote(self.motion_source_path)
            + ',"events":' + mc_evs
            + "}"
        )
        return (
            '{"format":"flseq","version":3,"name":'
            + json_quote(self.name)
            + ',"fps":'
            + String(self.fps)
            + ',"duration_sec":'
            + _tl_fmt_2dp(self.duration_sec)
            + ',"tracks":'
            + ts
            + ',"curve_tracks":'
            + cts
            + ',"combat_timing":'
            + combat_json
            + ',"motion_cues":'
            + motion_cues_json
            + "}"
        )

    def load_flseq_json(mut self, json_str: String) -> Bool:
        """Restores a `.flseq` JSON sequence (including keyframe rotations, curves, and MotionBricks clips)."""
        var sb = json_str.as_bytes()
        var buf = List[UInt8](capacity=len(sb))
        for i in range(len(sb)):
            buf.append(sb[i])
        var doc = parse_json(buf)
        if not doc.valid or doc.nodes[doc.root].kind != 5:
            return False
        self.name = doc.text(doc.object_get(doc.root, "name"), self.name)
        self.fps = max(1, doc.integer(doc.object_get(doc.root, "fps"), self.fps))
        self.duration_sec = max(Float32(0.5), Float32(doc.number(doc.object_get(doc.root, "duration_sec"), Float64(self.duration_sec))))
        var t_arr = doc.object_get(doc.root, "tracks")
        if t_arr >= 0 and doc.nodes[t_arr].kind == 4:
            self.tracks.clear()
            var nt = doc.array_size(t_arr)
            for ti in range(nt):
                var tn = doc.at(t_arr, ti)
                if tn < 0 or doc.nodes[tn].kind != 5:
                    continue
                var tr = TimelineTrack(
                    doc.integer(doc.object_get(tn, "id"), ti + 1),
                    doc.integer(doc.object_get(tn, "kind"), TRACK_CAMERA_CUT),
                    doc.text(doc.object_get(tn, "name"), "Track"),
                    doc.integer(doc.object_get(tn, "target_entity_id"), -1),
                    0,
                    doc.integer(doc.object_get(tn, "curve_track_idx"), -1),
                )
                tr.muted = doc.boolean(doc.object_get(tn, "muted"), False)
                var k_arr = doc.object_get(tn, "keyframes")
                if k_arr >= 0 and doc.nodes[k_arr].kind == 4:
                    for ki in range(doc.array_size(k_arr)):
                        var kn = doc.at(k_arr, ki)
                        if kn < 0 or doc.nodes[kn].kind != 5:
                            continue
                        var v_arr = doc.object_get(kn, "v")
                        var v0 = Float32(doc.number(doc.at(v_arr, 0), 0.0)) if v_arr >= 0 else Float32(0.0)
                        var v1 = Float32(doc.number(doc.at(v_arr, 1), 0.0)) if v_arr >= 0 else Float32(0.0)
                        var v2 = Float32(doc.number(doc.at(v_arr, 2), 0.0)) if v_arr >= 0 else Float32(0.0)
                        var v3 = Float32(doc.number(doc.at(v_arr, 3), 0.0)) if v_arr >= 0 else Float32(0.0)
                        var v4 = Float32(doc.number(doc.at(v_arr, 4), 0.0)) if v_arr >= 0 else Float32(0.0)
                        var v5 = Float32(doc.number(doc.at(v_arr, 5), 0.0)) if v_arr >= 0 else Float32(0.0)
                        var r_arr = doc.object_get(kn, "rot")
                        var rx = Float32(doc.number(doc.at(r_arr, 0), 0.0)) if r_arr >= 0 else Float32(0.0)
                        var ry = Float32(doc.number(doc.at(r_arr, 1), 0.0)) if r_arr >= 0 else Float32(0.0)
                        var rz = Float32(doc.number(doc.at(r_arr, 2), 0.0)) if r_arr >= 0 else Float32(0.0)
                        var b_sec = Float32(doc.number(doc.object_get(kn, "blend_sec"), 0.0))
                        var bc_node = doc.object_get(kn, "blend_curve")
                        var b_curve = 1
                        if bc_node >= 0:
                            b_curve = _parse_tl_blend_curve(
                                doc.nodes[bc_node].kind,
                                doc.integer(bc_node, 1),
                                doc.text(bc_node, ""),
                            )
                        var prio = doc.integer(doc.object_get(kn, "priority"), 1000)
                        var tvcam = doc.integer(doc.object_get(kn, "target_vcam_id"), -1)
                        tr.add_keyframe_sorted(
                            TimelineKeyframe(
                                Float32(doc.number(doc.object_get(kn, "t"), 0.0)),
                                v0, v1, v2, v3, v4, v5,
                                Float32(doc.number(doc.object_get(kn, "fov"), 52.0)),
                                doc.integer(doc.object_get(kn, "interp"), INTERP_BEZIER),
                                doc.text(doc.object_get(kn, "label"), ""),
                                rx, ry, rz,
                                b_sec, b_curve, prio, tvcam,
                            )
                        )
                var c_arr = doc.object_get(tn, "clips")
                var clips_to_resynth = List[Int]()
                if c_arr >= 0 and doc.nodes[c_arr].kind == 4:
                    for ci in range(doc.array_size(c_arr)):
                        var cn = doc.at(c_arr, ci)
                        if cn < 0 or doc.nodes[cn].kind != 5:
                            continue
                        var cid = doc.integer(doc.object_get(cn, "id"), ci + 1)
                        var ceid = doc.integer(doc.object_get(cn, "entity_id"), tr.target_entity_id)
                        var s_sec = Float32(doc.number(doc.object_get(cn, "start_sec"), 1.0))
                        var e_sec = Float32(doc.number(doc.object_get(cn, "end_sec"), 2.5))
                        var f_pose = doc.text(doc.object_get(cn, "from_pose"), "idle")
                        var t_pose = doc.text(doc.object_get(cn, "to_pose"), "sprint")
                        var flock = doc.boolean(doc.object_get(cn, "foot_lock"), True)
                        var cseed = UInt64(max(0, doc.integer(doc.object_get(cn, "seed"), 1337)))
                        var was_synth = doc.boolean(doc.object_get(cn, "synthesized"), False)
                        tr.clips.append(MotionBricksClip(cid, ceid, s_sec, e_sec, f_pose, t_pose, flock, cseed))
                        if was_synth:
                            clips_to_resynth.append(len(tr.clips) - 1)
                var track_pos = len(self.tracks)
                self.tracks.append(tr^)
                for ri in range(len(clips_to_resynth)):
                    _ = self.synthesize_motionbricks_clip(track_pos, clips_to_resynth[ri])

        var ct_arr = doc.object_get(doc.root, "curve_tracks")
        if ct_arr >= 0 and doc.nodes[ct_arr].kind == 4:
            self.curve_tracks.clear()
            for ci in range(doc.array_size(ct_arr)):
                var cn = doc.at(ct_arr, ci)
                if cn < 0 or doc.nodes[cn].kind != 5:
                    continue
                var ct = TimelineCurveTrack(
                    doc.integer(doc.object_get(cn, "id"), ci + 1),
                    doc.text(doc.object_get(cn, "name"), "Curve"),
                    doc.text(doc.object_get(cn, "channel"), "value"),
                    rgba8(251, 191, 36, 240),
                    Float32(doc.number(doc.object_get(cn, "min_value"), 0.0)),
                    Float32(doc.number(doc.object_get(cn, "max_value"), 2.0)),
                )
                ct.muted = doc.boolean(doc.object_get(cn, "muted"), False)
                var bk_arr = doc.object_get(cn, "keyframes")
                if bk_arr >= 0 and doc.nodes[bk_arr].kind == 4:
                    for ki in range(doc.array_size(bk_arr)):
                        var bkn = doc.at(bk_arr, ki)
                        if bkn < 0 or doc.nodes[bkn].kind != 5:
                            continue
                        _ = ct.add_keyframe(
                            BezierKeyframe(
                                Float32(doc.number(doc.object_get(bkn, "t"), 0.0)),
                                Float32(doc.number(doc.object_get(bkn, "v"), 0.0)),
                                Float32(doc.number(doc.object_get(bkn, "in_dt"), -0.25)),
                                Float32(doc.number(doc.object_get(bkn, "in_dv"), 0.0)),
                                Float32(doc.number(doc.object_get(bkn, "out_dt"), 0.25)),
                                Float32(doc.number(doc.object_get(bkn, "out_dv"), 0.0)),
                                doc.integer(doc.object_get(bkn, "mode"), TANGENT_MODE_ALIGNED),
                            )
                        )
                self.curve_tracks.append(ct^)
        else:
            # Backwards-compatible v2 `.flseq` upgrade: bridge `TRACK_FLOAT_CURVE` tracks into `curve_tracks`
            self.curve_tracks.clear()
            for ti in range(len(self.tracks)):
                if self.tracks[ti].kind == TRACK_FLOAT_CURVE:
                    self.tracks[ti].curve_track_idx = -1
                    self.sync_curve_track_from_dope(ti)

        var cb_n = doc.object_get(doc.root, "combat_timing")
        if cb_n >= 0 and doc.nodes[cb_n].kind == 5:
            self.combat_fps = max(1, doc.integer(doc.object_get(cb_n, "fps"), self.combat_fps))
            self.combat_end_frame = max(4, doc.integer(doc.object_get(cb_n, "end"), self.combat_end_frame))
            self.combat_impact_frame = max(0, doc.integer(doc.object_get(cb_n, "impact"), self.combat_impact_frame))
            self.combat_close_frame = max(self.combat_impact_frame + 1, doc.integer(doc.object_get(cb_n, "close"), self.combat_close_frame))
            self.combat_chain_frame = max(self.combat_close_frame, doc.integer(doc.object_get(cb_n, "chain"), self.combat_chain_frame))
            self.combat_reach = Float32(doc.number(doc.object_get(cb_n, "reach"), Float64(self.combat_reach)))

        var mc_n = doc.object_get(doc.root, "motion_cues")
        if mc_n >= 0 and doc.nodes[mc_n].kind == 5:
            self.motion_fps = max(1, doc.integer(doc.object_get(mc_n, "fps"), self.motion_fps))
            self.motion_overlap = max(Float32(0.05), min(Float32(1.0), Float32(doc.number(doc.object_get(mc_n, "overlap"), Float64(self.motion_overlap)))))
            self.motion_cue_phase = max(Float32(0.0), min(Float32(1.0), Float32(doc.number(doc.object_get(mc_n, "cue_phase"), Float64(self.motion_cue_phase)))))
            var msrc = doc.text(doc.object_get(mc_n, "source_path"), "")
            if msrc.byte_length() > 0:
                self.motion_source_path = msrc
            self.motion_cue_frames.clear()
            self.motion_cue_kinds.clear()
            self.motion_cue_labels.clear()
            var me_arr = doc.object_get(mc_n, "events")
            if me_arr >= 0 and doc.nodes[me_arr].kind == 4:
                for mi in range(doc.array_size(me_arr)):
                    var men = doc.at(me_arr, mi)
                    if men < 0 or doc.nodes[men].kind != 5:
                        continue
                    var mf = max(0, doc.integer(doc.object_get(men, "frame"), 0))
                    var mk = max(0, min(3, doc.integer(doc.object_get(men, "kind"), 0)))
                    var ml = doc.text(doc.object_get(men, "label"), "")
                    _ = self.add_motion_cue(mf, mk, ml)
            self.motion_selected_cue = 0 if len(self.motion_cue_frames) > 0 else -1
        return True


def _track_color(kind: Int) -> UInt32:
    if kind == TRACK_CAMERA_CUT:
        return rgba8(56, 189, 248, 230)
    if kind == TRACK_ENTITY_TRS:
        return rgba8(52, 211, 153, 230)
    if kind == TRACK_FLOAT_CURVE:
        return rgba8(251, 191, 36, 230)
    return rgba8(168, 85, 247, 230)


def draw_timeline_panel(
    mut ui: UiContext,
    mut state: TimelinePanelState,
    rect: RectF,
    theme: StudioTheme,
) -> TimelinePanelAction:
    """Renders the docked multi-track Director Timeline & Curve Editor inside `PANEL_TIMELINE`."""
    var act = TimelinePanelAction()
    if rect.w < Float32(140.0) or rect.h < Float32(80.0):
        return act^

    var mx = ui.mouse_x
    var my = ui.mouse_y
    var pressed = ui.mouse_pressed_l
    var down = ui.mouse_down_l
    var font_slot = ui.font_slot

    ui.draw_list.push_clip(Int(rect.x), Int(rect.y), Int(rect.right()), Int(rect.bottom()))
    ui.draw_list.add_rect(rect.x, rect.y, rect.w, rect.h, theme.l0_canvas, Float32(0.0))

    # 1. Transport Bar (26 px)
    var bar_h = Float32(26.0)
    ui.draw_list.add_rect(rect.x, rect.y, rect.w, bar_h, theme.l1_shell, Float32(0.0))
    ui.draw_list.add_line(rect.x, rect.y + bar_h, rect.right(), rect.y + bar_h, Float32(1.0), theme.border_subtle)

    var cx = rect.x + Float32(6.0)
    var by = rect.y + Float32(3.0)
    var bh = Float32(20.0)

    var play_r = RectF(cx, by, Float32(52.0), bh)
    var play_hov = play_r.contains(mx, my)
    ui.draw_list.add_rect_styled(play_r.x, play_r.y, play_r.w, play_r.h, theme.accent_soft if state.playing else (theme.l3_hover if play_hov else theme.l2_card), theme.accent_primary if state.playing else theme.border_control, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL)
    _tl_draw_text(ui.draw_list, font_slot, ui.font, "Pause" if state.playing else "Play", play_r.x + Float32(9.0), play_r.y + Float32(4.0), Float32(10.5), theme.text_primary)
    if play_hov and pressed:
        state.playing = not state.playing
        act.play_toggled = True
    cx = play_r.right() + Float32(6.0)

    var frame_idx = Int(state.playhead_sec * Float32(state.fps) + Float32(0.5))
    var tc = _tl_fmt_2dp(state.playhead_sec) + "s / f" + String(frame_idx) + " (" + String(state.fps) + "Hz)"
    _tl_draw_text(ui.draw_list, font_slot, ui.font, tc, cx, by + Float32(4.0), Float32(10.5), theme.text_primary)
    cx += Float32(126.0)

    # Dope / Curves toggle
    var cv_r = RectF(cx, by, Float32(58.0), bh)
    var cv_hov = cv_r.contains(mx, my)
    ui.draw_list.add_rect_styled(cv_r.x, cv_r.y, cv_r.w, cv_r.h, theme.accent_soft if state.curve_view else (theme.l3_hover if cv_hov else theme.l2_card), theme.border_control, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
    _tl_draw_text(ui.draw_list, font_slot, ui.font, "Curves" if state.curve_view else "Dope", cv_r.x + Float32(8.0), cv_r.y + Float32(4.0), Float32(10.5), theme.text_primary)
    if cv_hov and pressed:
        state.curve_view = not state.curve_view
    cx = cv_r.right() + Float32(4.0)

    # PIE Sync toggle
    var pie_r = RectF(cx, by, Float32(66.0), bh)
    var pie_hov = pie_r.contains(mx, my)
    ui.draw_list.add_rect_styled(pie_r.x, pie_r.y, pie_r.w, pie_r.h, theme.accent_soft if state.pie_sync else (theme.l3_hover if pie_hov else theme.l2_card), theme.border_subtle, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
    _tl_draw_text(ui.draw_list, font_slot, ui.font, "PIE Sync", pie_r.x + Float32(7.0), pie_r.y + Float32(4.0), Float32(10.5), theme.text_primary if state.pie_sync else theme.text_muted)
    if pie_hov and pressed:
        state.pie_sync = not state.pie_sync
    cx = pie_r.right() + Float32(4.0)

    # +Key / -Key direct authoring pills
    var addk_r = RectF(cx, by, Float32(46.0), bh)
    var addk_hov = addk_r.contains(mx, my)
    if addk_r.right() + Float32(150.0) <= rect.right():
        ui.draw_list.add_rect_styled(addk_r.x, addk_r.y, addk_r.w, addk_r.h, theme.l3_hover if addk_hov else theme.l2_card, theme.border_control, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
        _tl_draw_text(ui.draw_list, font_slot, ui.font, "+Key", addk_r.x + Float32(7.0), addk_r.y + Float32(4.0), Float32(10.0), theme.text_primary)
        if addk_hov and pressed and state.selected_track >= 0 and state.selected_track < len(state.tracks):
            state.begin_timeline_tx("Timeline +Key")
            _ = state.insert_keyframe_at_playhead(state.selected_track)
            act.mutated = True
            act.mutation_label = String("Timeline +Key")
        cx = addk_r.right() + Float32(4.0)

        var delk_r = RectF(cx, by, Float32(44.0), bh)
        var delk_hov = delk_r.contains(mx, my)
        ui.draw_list.add_rect_styled(delk_r.x, delk_r.y, delk_r.w, delk_r.h, theme.l3_hover if delk_hov else theme.l2_card, theme.border_subtle, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
        _tl_draw_text(ui.draw_list, font_slot, ui.font, "-Key", delk_r.x + Float32(7.0), delk_r.y + Float32(4.0), Float32(10.0), theme.text_secondary)
        if delk_hov and pressed and state.selected_kf_idx >= 0:
            state.begin_timeline_tx("Timeline -Key")
            _ = state.delete_keyframe(state.selected_track, state.selected_kf_idx)
            act.mutated = True
            act.mutation_label = String("Timeline -Key")
        cx = delk_r.right() + Float32(4.0)

    # MotionBricks Inbetween button (right-aligned)
    if rect.right() - cx >= Float32(106.0):
        var mb_r = RectF(rect.right() - Float32(104.0), by, Float32(98.0), bh)
        var mb_hov = mb_r.contains(mx, my)
        ui.draw_list.add_rect_styled(mb_r.x, mb_r.y, mb_r.w, mb_r.h, theme.l3_hover if mb_hov else theme.l2_card, rgba8(168, 85, 247, 190), Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
        _tl_draw_text(ui.draw_list, font_slot, ui.font, "+Inbetween", mb_r.x + Float32(12.0), mb_r.y + Float32(4.0), Float32(10.5), rgba8(216, 180, 254, 255))
        if mb_hov and pressed:
            act.synthesize_requested = True

    # Delete/Backspace shortcut for selected dope-sheet keyframe or motion cue
    if (ui.key_del_pressed or ui.key_bs_pressed) and not state.curve_view:
        if state.selected_kf_idx >= 0:
            state.begin_timeline_tx("Timeline Delete Key")
            _ = state.delete_keyframe(state.selected_track, state.selected_kf_idx)
            act.mutated = True
            act.mutation_label = String("Timeline Delete Key")
        elif state.motion_selected_cue >= 0:
            state.begin_timeline_tx("Timeline Delete Motion Cue")
            if state.delete_motion_cue(state.motion_selected_cue):
                act.mutated = True
                act.mutation_label = String("Timeline Delete Motion Cue")

    # 2. Track Header Column + Scrubber Ruler + Zoomable Lanes
    var header_w = min(Float32(146.0), rect.w * Float32(0.32))
    var ruler_h = Float32(18.0)
    var ruler_r = RectF(rect.x + header_w, rect.y + bar_h, max(Float32(40.0), rect.w - header_w), ruler_h)
    var lanes_r = RectF(ruler_r.x, ruler_r.bottom(), ruler_r.w, max(Float32(1.0), rect.bottom() - ruler_r.bottom()))

    # Mouse wheel horizontal zoom over ruler/lanes
    if ui.mouse_wheel != Float32(0.0) and (ruler_r.contains(mx, my) or lanes_r.contains(mx, my)):
        var zf = Float32(1.12) if ui.mouse_wheel > Float32(0.0) else Float32(0.89)
        state.view_zoom = max(Float32(0.5), min(Float32(8.0), state.view_zoom * zf))
        var max_scroll = max(Float32(0.0), state.duration_sec - state.duration_sec / state.view_zoom)
        state.view_scroll_sec = max(Float32(0.0), min(max_scroll, state.view_scroll_sec))

    var visible_dur = max(Float32(0.25), state.duration_sec / max(Float32(0.5), state.view_zoom))
    var t_start = max(Float32(0.0), min(max(Float32(0.0), state.duration_sec - visible_dur), state.view_scroll_sec))

    ui.draw_list.add_rect(ruler_r.x, ruler_r.y, ruler_r.w, ruler_r.h, theme.l1_shell, Float32(0.0))
    ui.draw_list.add_line(ruler_r.x, ruler_r.bottom(), ruler_r.right(), ruler_r.bottom(), Float32(1.0), theme.border_subtle)
    ui.draw_list.add_line(rect.x + header_w, rect.y + bar_h, rect.x + header_w, rect.bottom(), Float32(1.0), theme.border_subtle)

    # Ruler tick marks every 1.0s
    var n_sec = max(1, Int(state.duration_sec + Float32(0.5)))
    for si in range(n_sec + 1):
        var tx = ruler_r.x + ((Float32(si) - t_start) / visible_dur) * ruler_r.w
        if tx >= ruler_r.x - Float32(1.0) and tx <= ruler_r.right():
            ui.draw_list.add_line(tx, ruler_r.y + Float32(8.0), tx, ruler_r.bottom(), Float32(1.0), theme.border_control)
            _tl_draw_text(ui.draw_list, font_slot, ui.font, String(si) + "s", tx + Float32(2.0), ruler_r.y + Float32(2.0), Float32(9.0), theme.text_muted)

    # Click/drag scrubber anywhere in ruler
    if (pressed or down) and ruler_r.contains(mx, my) and state.dope_drag_mode == DOPE_DRAG_NONE:
        var frac = max(Float32(0.0), min(Float32(1.0), (mx - ruler_r.x) / max(Float32(1.0), ruler_r.w)))
        state.playhead_sec = max(Float32(0.0), min(state.duration_sec, t_start + frac * visible_dur))
        act.scrubbed = True
        act.scrub_time_sec = state.playhead_sec

    if not down:
        state.dope_drag_mode = DOPE_DRAG_NONE

    # Active dope-sheet drag updates (keyframe move, clip move/trim, combat marker drag)
    if down and state.dope_drag_mode != DOPE_DRAG_NONE:
        var frac_m = max(Float32(0.0), min(Float32(1.0), (mx - ruler_r.x) / max(Float32(1.0), ruler_r.w)))
        var cur_t = max(Float32(0.0), min(state.duration_sec, t_start + frac_m * visible_dur))
        if state.dope_drag_mode == DOPE_DRAG_KEYFRAME and state.selected_kf_idx >= 0:
            state.selected_kf_idx = state.move_keyframe(state.selected_track, state.selected_kf_idx, cur_t)
        elif (
            state.dope_drag_mode == DOPE_DRAG_CLIP_MOVE
            and state.selected_track >= 0
            and state.selected_track < len(state.tracks)
            and state.selected_clip_idx >= 0
            and state.selected_clip_idx < len(state.tracks[state.selected_track].clips)
        ):
            var span = state.tracks[state.selected_track].clips[state.selected_clip_idx].end_sec - state.tracks[state.selected_track].clips[state.selected_clip_idx].start_sec
            var ns = max(Float32(0.0), min(state.duration_sec - span, cur_t - state.dope_drag_anchor_sec))
            _ = state.trim_clip(state.selected_track, state.selected_clip_idx, ns, ns + span)
        elif (
            state.dope_drag_mode == DOPE_DRAG_CLIP_TRIM_START
            and state.selected_track >= 0
            and state.selected_track < len(state.tracks)
            and state.selected_clip_idx >= 0
            and state.selected_clip_idx < len(state.tracks[state.selected_track].clips)
        ):
            var ce = state.tracks[state.selected_track].clips[state.selected_clip_idx].end_sec
            _ = state.trim_clip(state.selected_track, state.selected_clip_idx, cur_t, ce)
        elif (
            state.dope_drag_mode == DOPE_DRAG_CLIP_TRIM_END
            and state.selected_track >= 0
            and state.selected_track < len(state.tracks)
            and state.selected_clip_idx >= 0
            and state.selected_clip_idx < len(state.tracks[state.selected_track].clips)
        ):
            var cs = state.tracks[state.selected_track].clips[state.selected_clip_idx].start_sec
            _ = state.trim_clip(state.selected_track, state.selected_clip_idx, cs, cur_t)
        elif state.dope_drag_mode == DOPE_DRAG_COMBAT_MARKER:
            var target_f = Int(cur_t * Float32(max(1, state.combat_fps)) + Float32(0.5))
            if state.move_combat_marker(state.combat_selected_marker, target_f):
                act.mutated = True
                act.mutation_label = String("Timeline Combat Marker")
        elif state.dope_drag_mode == DOPE_DRAG_MOTION_CUE and state.motion_selected_cue >= 0:
            var target_mf = max(0, Int(cur_t * Float32(max(1, state.motion_fps)) + Float32(0.5)))
            var new_ci = state.move_motion_cue(state.motion_selected_cue, target_mf)
            if new_ci >= 0:
                state.motion_selected_cue = new_ci
                act.mutated = True
                act.mutation_label = String("Timeline Motion Cue")
        elif state.dope_drag_mode == DOPE_DRAG_MOTION_OVERLAP:
            var new_ov = cur_t / max(Float32(0.1), state.duration_sec)
            if state.set_motion_overlap(new_ov):
                act.mutated = True
                act.mutation_label = String("Timeline Motion Overlap")

    # Track rows (Dope-sheet + interactive hit-testing)
    var row_h = Float32(24.0)
    var y0 = ruler_r.bottom()
    var next_row_y = y0
    for ti in range(len(state.tracks)):
        var ry = y0 + Float32(ti) * row_h
        if ry + row_h > rect.bottom():
            break
        next_row_y = ry + row_h
        var col = _track_color(state.tracks[ti].kind)
        var is_sel_tr = state.selected_track == ti
        var row_bg = theme.l2_card if is_sel_tr else (theme.l1_shell if (ti % 2 == 0) else theme.l0_canvas)
        ui.draw_list.add_rect(rect.x, ry, rect.w, row_h, row_bg, Float32(0.0))
        ui.draw_list.add_line(rect.x, ry + row_h, rect.right(), ry + row_h, Float32(0.8), theme.border_subtle)

        # Track header click + Mute pill [M]
        var mute_r = RectF(rect.x + header_w - Float32(22.0), ry + Float32(4.0), Float32(18.0), Float32(16.0))
        var mute_hov = mute_r.contains(mx, my)
        var is_muted = state.tracks[ti].muted
        ui.draw_list.add_rect_styled(
            mute_r.x, mute_r.y, mute_r.w, mute_r.h,
            theme.status_danger if is_muted else (theme.l3_hover if mute_hov else theme.l2_card),
            theme.border_subtle, Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        _tl_draw_text(ui.draw_list, font_slot, ui.font, "M", mute_r.x + Float32(5.0), mute_r.y + Float32(2.0), Float32(9.0), theme.text_on_accent if is_muted else theme.text_muted)
        if pressed and mute_hov:
            state.begin_timeline_tx("Timeline Track Mute")
            _ = state.toggle_track_mute(ti)
            act.mutated = True
            act.mutation_label = String("Timeline Track Mute")
        elif pressed and RectF(rect.x, ry, header_w - Float32(24.0), row_h).contains(mx, my):
            state.selected_track = ti
            if state.tracks[ti].curve_track_idx >= 0:
                state.active_curve_track = state.tracks[ti].curve_track_idx

        # Track color dot + label
        ui.draw_list.add_circle(rect.x + Float32(10.0), ry + row_h * Float32(0.5), Float32(3.5), col)
        _tl_draw_text(ui.draw_list, font_slot, ui.font, state.tracks[ti].name, rect.x + Float32(19.0), ry + Float32(6.0), Float32(10.5), theme.text_muted if is_muted else theme.text_primary)

        # Keyframes / Curve polyline / MotionBricks bars with hit-testing, drag & trim
        if state.tracks[ti].kind == TRACK_MOTIONBRICKS_CLIP:
            for ci in range(len(state.tracks[ti].clips)):
                var cl_start = state.tracks[ti].clips[ci].start_sec
                var cl_end = state.tracks[ti].clips[ci].end_sec
                var x0 = ruler_r.x + ((cl_start - t_start) / visible_dur) * ruler_r.w
                var x1 = ruler_r.x + ((cl_end - t_start) / visible_dur) * ruler_r.w
                var cw = max(Float32(12.0), x1 - x0)
                var is_sel_cl = (state.selected_track == ti and state.selected_clip_idx == ci)
                var cl_r = RectF(x0, ry + Float32(3.0), cw, row_h - Float32(6.0))
                if pressed and not state.curve_view and cl_r.contains(mx, my):
                    state.begin_timeline_tx("Timeline Clip Edit")
                    state.selected_track = ti
                    state.selected_clip_idx = ci
                    state.selected_kf_idx = -1
                    if mx <= x0 + Float32(6.0):
                        state.dope_drag_mode = DOPE_DRAG_CLIP_TRIM_START
                    elif mx >= x0 + cw - Float32(6.0):
                        state.dope_drag_mode = DOPE_DRAG_CLIP_TRIM_END
                    else:
                        state.dope_drag_mode = DOPE_DRAG_CLIP_MOVE
                        var frac_c = max(Float32(0.0), min(Float32(1.0), (mx - ruler_r.x) / max(Float32(1.0), ruler_r.w)))
                        state.dope_drag_anchor_sec = (t_start + frac_c * visible_dur) - cl_start
                    act.mutated = True
                    act.mutation_label = String("Timeline Clip Edit")
                ui.draw_list.add_rect_styled(
                    cl_r.x, cl_r.y, cl_r.w, cl_r.h,
                    rgba8(168, 85, 247, 200 if is_sel_cl else 155),
                    theme.accent_primary if is_sel_cl else rgba8(216, 180, 254, 220),
                    Float32(4.0), Float32(1.2) if is_sel_cl else Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
                )
                if cw >= Float32(44.0):
                    _tl_draw_text(
                        ui.draw_list, font_slot, ui.font,
                        state.tracks[ti].clips[ci].from_pose + "->" + state.tracks[ti].clips[ci].to_pose,
                        cl_r.x + Float32(4.0), ry + Float32(6.0), Float32(9.0), theme.text_primary,
                    )
        else:
            var prev_kx = Float32(0.0)
            var prev_ky = Float32(0.0)
            for ki in range(len(state.tracks[ti].keyframes)):
                var kx = ruler_r.x + ((state.tracks[ti].keyframes[ki].time_sec - t_start) / visible_dur) * ruler_r.w
                var ky = ry + row_h * Float32(0.5)
                if state.curve_view and state.tracks[ti].kind == TRACK_FLOAT_CURVE:
                    var norm = max(Float32(0.0), min(Float32(1.0), (state.tracks[ti].keyframes[ki].v0 - Float32(0.5)) / Float32(1.5)))
                    ky = ry + row_h - Float32(4.0) - norm * (row_h - Float32(8.0))
                    if ki > 0:
                        ui.draw_list.add_line(prev_kx, prev_ky, kx, ky, Float32(1.5), col)
                    prev_kx = kx
                    prev_ky = ky
                if pressed and not state.curve_view and abs(mx - kx) <= Float32(7.0) and abs(my - ky) <= Float32(8.0):
                    state.begin_timeline_tx("Timeline Key Drag")
                    state.selected_track = ti
                    state.selected_kf_idx = ki
                    state.selected_clip_idx = -1
                    state.dope_drag_mode = DOPE_DRAG_KEYFRAME
                    act.mutated = True
                    act.mutation_label = String("Timeline Key Drag")
                var is_sel_kf = (state.selected_track == ti and state.selected_kf_idx == ki)
                ui.draw_list.add_circle(kx, ky, Float32(5.0) if is_sel_kf else Float32(4.0), theme.accent_primary if is_sel_kf else col)

    # 3. Docked CombatTiming & MotionSequence Sub-Lanes (when in Dope view and vertical space allows)
    if (not state.curve_view) and state.show_sublanes:
        # CombatTiming Sub-Lane (Impact / Close / Chain markers)
        if next_row_y + row_h <= rect.bottom():
            var cy = next_row_y
            ui.draw_list.add_rect(rect.x, cy, rect.w, row_h, theme.l1_shell, Float32(0.0))
            ui.draw_list.add_line(rect.x, cy + row_h, rect.right(), cy + row_h, Float32(0.8), theme.border_subtle)
            ui.draw_list.add_circle(rect.x + Float32(10.0), cy + row_h * Float32(0.5), Float32(3.5), rgba8(244, 63, 94, 230))
            _tl_draw_text(ui.draw_list, font_slot, ui.font, "CombatTiming", rect.x + Float32(19.0), cy + Float32(6.0), Float32(10.0), theme.text_secondary)
            var c_fps = Float32(max(1, state.combat_fps))
            var x_imp = ruler_r.x + ((Float32(state.combat_impact_frame) / c_fps - t_start) / visible_dur) * ruler_r.w
            var x_cls = ruler_r.x + ((Float32(state.combat_close_frame) / c_fps - t_start) / visible_dur) * ruler_r.w
            var x_chn = ruler_r.x + ((Float32(state.combat_chain_frame) / c_fps - t_start) / visible_dur) * ruler_r.w
            # Active hit window bar (impact..close) and chain cancel window (close..chain)
            ui.draw_list.add_rect(x_imp, cy + Float32(5.0), max(Float32(4.0), x_cls - x_imp), row_h - Float32(10.0), rgba8(244, 63, 94, 140), Float32(3.0))
            ui.draw_list.add_rect(x_cls, cy + Float32(7.0), max(Float32(4.0), x_chn - x_cls), row_h - Float32(14.0), rgba8(251, 191, 36, 120), Float32(2.0))
            var mk_xs = [x_imp, x_cls, x_chn]
            var mk_cols = [rgba8(244, 63, 94, 255), rgba8(251, 146, 60, 255), rgba8(56, 189, 248, 255)]
            for mi in range(3):
                if pressed and abs(mx - mk_xs[mi]) <= Float32(7.0) and my >= cy and my <= cy + row_h:
                    state.begin_timeline_tx("Timeline Combat Marker")
                    state.combat_selected_marker = mi
                    state.dope_drag_mode = DOPE_DRAG_COMBAT_MARKER
                var sel_m = state.combat_selected_marker == mi
                ui.draw_list.add_circle(mk_xs[mi], cy + row_h * Float32(0.5), Float32(5.0) if sel_m else Float32(3.8), mk_cols[mi])
            next_row_y += row_h

        # MotionSequence Cues Sub-Lane (interactive add / drag / overlap / scrub, `#102`)
        if next_row_y + row_h <= rect.bottom():
            var my_row = next_row_y
            ui.draw_list.add_rect(rect.x, my_row, rect.w, row_h, theme.l0_canvas, Float32(0.0))
            ui.draw_list.add_line(rect.x, my_row + row_h, rect.right(), my_row + row_h, Float32(0.8), theme.border_subtle)
            ui.draw_list.add_circle(rect.x + Float32(10.0), my_row + row_h * Float32(0.5), Float32(3.5), rgba8(34, 211, 238, 230))
            _tl_draw_text(ui.draw_list, font_slot, ui.font, "MotionCues", rect.x + Float32(19.0), my_row + Float32(6.0), Float32(10.0), theme.text_secondary)
            if state.motion_contact_gizmo.active:
                ref gz = state.motion_contact_gizmo
                var gz_txt = String("Ledge")
                var gz_col = rgba8(34, 211, 238, 220)
                if gz.pin_active:
                    gz_txt = (
                        "Pin " + String(Int(gz.drift_mm)) + "mm"
                        + (" Slip F" + String(gz.first_slip_frame) if gz.first_slip_frame >= 0 else " OK")
                    )
                    gz_col = rgba8(245, 158, 11, 240) if gz.first_slip_frame >= 0 else rgba8(52, 211, 153, 240)
                if ruler_r.w > Float32(140.0):
                    _tl_draw_text(
                        ui.draw_list,
                        font_slot,
                        ui.font,
                        gz_txt,
                        ruler_r.right() - Float32(118.0),
                        my_row + Float32(6.0),
                        Float32(8.5),
                        gz_col,
                    )
            var ov_x0 = ruler_r.x + ((Float32(0.0) - t_start) / visible_dur) * ruler_r.w
            var ov_x1 = ruler_r.x + ((state.motion_overlap * state.duration_sec - t_start) / visible_dur) * ruler_r.w
            var ov_w = max(Float32(12.0), ov_x1 - ov_x0)
            ui.draw_list.add_rect(max(ruler_r.x, ov_x0), my_row + Float32(7.0), min(ruler_r.w, ov_w), row_h - Float32(14.0), rgba8(34, 211, 238, 70), Float32(3.0))
            var m_fps = Float32(max(1, state.motion_fps))
            var hit_existing_cue = False
            for ci in range(len(state.motion_cue_frames)):
                var c_sec = Float32(state.motion_cue_frames[ci]) / m_fps
                var cx_m = ruler_r.x + ((c_sec - t_start) / visible_dur) * ruler_r.w
                if pressed and abs(mx - cx_m) <= Float32(7.0) and my >= my_row and my <= my_row + row_h:
                    state.begin_timeline_tx("Timeline Motion Cue")
                    state.motion_selected_cue = ci
                    state.selected_kf_idx = -1
                    state.dope_drag_mode = DOPE_DRAG_MOTION_CUE
                    _ = state.scrub_to_motion_cue(ci)
                    act.scrubbed = True
                    act.scrub_time_sec = state.playhead_sec
                    hit_existing_cue = True
                if cx_m >= ruler_r.x and cx_m <= ruler_r.right():
                    var is_sel_mc = state.motion_selected_cue == ci
                    ui.draw_list.add_circle(
                        cx_m,
                        my_row + row_h * Float32(0.5),
                        Float32(5.0) if is_sel_mc else Float32(3.8),
                        theme.accent_primary if is_sel_mc else rgba8(34, 211, 238, 240),
                    )
                    if ci < len(state.motion_cue_labels) and cx_m + Float32(48.0) <= ruler_r.right():
                        _tl_draw_text(ui.draw_list, font_slot, ui.font, state.motion_cue_labels[ci], cx_m + Float32(6.0), my_row + Float32(6.0), Float32(8.5), theme.text_primary if is_sel_mc else theme.text_muted)
            # Cue-kind cycler pill (`0..3`: Footstep / Cloth / Dust / Shake, `#102`)
            if state.motion_selected_cue >= 0 and state.motion_selected_cue < len(state.motion_cue_frames):
                var sel_ci = state.motion_selected_cue
                var sel_k = state.motion_cue_kinds[sel_ci] if sel_ci < len(state.motion_cue_kinds) else 0
                var cyc_r = RectF(max(rect.x + Float32(4.0), ruler_r.x - Float32(62.0)), my_row + Float32(2.0), Float32(58.0), max(Float32(14.0), row_h - Float32(4.0)))
                var cyc_hov = cyc_r.contains(mx, my)
                ui.draw_list.add_rect(cyc_r.x, cyc_r.y, cyc_r.w, cyc_r.h, rgba8(34, 211, 238, 120 if cyc_hov else 70), Float32(3.0))
                _tl_draw_text(ui.draw_list, font_slot, ui.font, cue_kind(sel_k), cyc_r.x + Float32(4.0), cyc_r.y + Float32(3.0), Float32(8.5), theme.text_primary)
                if pressed and cyc_hov:
                    state.begin_timeline_tx("Cycle Motion Cue Kind")
                    _ = state.cycle_motion_cue_kind(sel_ci)
                    act.mutated = True
                    act.mutation_label = String("Cycle Motion Cue Kind")
            if pressed and (not hit_existing_cue) and mx >= ruler_r.x and mx <= ruler_r.right() and my >= my_row and my <= my_row + row_h:
                if abs(mx - ov_x1) <= Float32(6.0):
                    state.begin_timeline_tx("Timeline Motion Overlap")
                    state.dope_drag_mode = DOPE_DRAG_MOTION_OVERLAP
                else:
                    var frac_mc = max(Float32(0.0), min(Float32(1.0), (mx - ruler_r.x) / max(Float32(1.0), ruler_r.w)))
                    var click_t = max(Float32(0.0), min(state.duration_sec, t_start + frac_mc * visible_dur))
                    var click_f = max(0, Int(click_t * m_fps + Float32(0.5)))
                    state.begin_timeline_tx("Timeline Add Motion Cue")
                    var added_ci = state.add_motion_cue(click_f, 0)
                    _ = state.scrub_to_motion_cue(added_ci)
                    state.selected_kf_idx = -1
                    act.mutated = True
                    act.mutation_label = String("Timeline Add Motion Cue")
                    act.scrubbed = True
                    act.scrub_time_sec = state.playhead_sec

    # 4. Interactive Bezier Curve Editor overlay (when curve_view is active, sharing `(t_start, visible_dur)` zoom)
    if state.curve_view and len(state.curve_tracks) > 0:
        var c_rect = RectF(
            ruler_r.x,
            ruler_r.bottom() + Float32(4.0),
            ruler_r.w,
            max(Float32(36.0), rect.bottom() - ruler_r.bottom() - Float32(8.0)),
        )
        ui.draw_list.add_rect(c_rect.x, c_rect.y, c_rect.w, c_rect.h, rgba8(10, 14, 20, 210), Float32(3.0))
        var ci = max(0, min(len(state.curve_tracks) - 1, state.active_curve_track))
        if pressed and c_rect.contains(mx, my):
            var hit = state.curve_tracks[ci].hit_test_handle(mx, my, c_rect, visible_dur, t_start=t_start)
            if hit[0] >= 0:
                state.begin_timeline_tx("Timeline Curve Edit")
                state.selected_curve_key = hit[0]
                state.drag_curve_handle = hit[1]
        elif not down:
            state.drag_curve_handle = CURVE_HANDLE_NONE
        if down and state.drag_curve_handle != CURVE_HANDLE_NONE and state.selected_curve_key >= 0:
            var frac_t = max(Float32(0.0), min(Float32(1.0), (mx - c_rect.x) / max(Float32(1.0), c_rect.w)))
            var t_val = max(Float32(0.0), min(state.duration_sec, t_start + frac_t * visible_dur))
            var norm_v = max(Float32(0.0), min(Float32(1.0), (c_rect.bottom() - Float32(6.0) - my) / max(Float32(4.0), c_rect.h - Float32(12.0))))
            var v_val = state.curve_tracks[ci].min_value + norm_v * (state.curve_tracks[ci].max_value - state.curve_tracks[ci].min_value)
            if state.drag_curve_handle == CURVE_HANDLE_KEY:
                state.selected_curve_key = state.curve_tracks[ci].drag_keyframe(
                    state.selected_curve_key, t_val, v_val, state.fps
                )
                state.sync_dope_from_curve_track(ci)
                act.mutated = True
                act.mutation_label = String("Timeline Curve Key")
            elif state.selected_curve_key < len(state.curve_tracks[ci].keyframes):
                var kf_t = state.curve_tracks[ci].keyframes[state.selected_curve_key].time_sec
                var kf_v = state.curve_tracks[ci].keyframes[state.selected_curve_key].value
                _ = state.curve_tracks[ci].drag_tangent_handle(
                    state.selected_curve_key,
                    state.drag_curve_handle == CURVE_HANDLE_OUT_TANGENT,
                    t_val - kf_t,
                    v_val - kf_v,
                )
                state.sync_dope_from_curve_track(ci)
                act.mutated = True
                act.mutation_label = String("Timeline Curve Tangent")
        for ti in range(len(state.curve_tracks)):
            if not state.curve_tracks[ti].muted:
                state.curve_tracks[ti].draw_curve_editor(
                    ui.draw_list,
                    c_rect,
                    visible_dur,
                    state.selected_curve_key if ti == ci else -1,
                    t_start=t_start,
                )

    var ph_x = ruler_r.x + ((state.playhead_sec - t_start) / visible_dur) * ruler_r.w
    if ph_x >= ruler_r.x and ph_x <= ruler_r.right():
        ui.draw_list.add_line(ph_x, ruler_r.y, ph_x, rect.bottom(), Float32(1.8), theme.accent_primary)
        ui.draw_list.add_circle(ph_x, ruler_r.y + Float32(6.0), Float32(4.2), theme.accent_primary)

    ui.draw_list.pop_clip()
    return act^


# ============================================================================
# Unified MotionSequence Headless Preview, Self-Check & CLI Runner (#102, #103)
# ============================================================================

comptime MOTION_VIEW_W: Int = 960
comptime MOTION_VIEW_H: Int = 640
comptime MOTION_TIMELINE_BAR: Int = 482


def relative_to(preset: String, asset: String) -> String:
    return asset if asset.startswith("/") else parent_directory(preset) + "/" + asset


def point(canvas: SimdCanvas, cam: Camera3D, position: Vec3) -> Tuple[Int, Int, Bool]:
    var p = cam.project(position)
    return (
        Int(p[0]),
        Int(p[1]),
        p[3] and p[0] >= 0 and p[0] < Float32(canvas.width) and p[1] >= 0 and p[1] < Float32(MOTION_TIMELINE_BAR),
    )


def draw_mesh(mut canvas: SimdCanvas, cam: Camera3D, mut model: NativeModel, player: MotionPlayer, actor: Placement):
    write_pose(model, player.bones.pose)
    for i in range(len(model.meshes)):
        if model.meshes[i].skin < 0:
            continue
        var vertices = skin_mesh(model, i, SKIN_DQS)
        ref mesh = model.meshes[i]
        var positions = List[Vec3](capacity=len(vertices) // 8)
        for v in range(0, len(vertices), 8):
            positions.append(actor.to_world(Vec3(vertices[v], vertices[v + 1], vertices[v + 2])))
        for t in range(0, len(mesh.indices) - 2, 3):
            canvas.draw_tri_3d_lit(
                cam,
                positions[mesh.indices[t]],
                positions[mesh.indices[t + 1]],
                positions[mesh.indices[t + 2]],
                0x9AB5CA,
            )


trait MotionCamera:
    @staticmethod
    def view(actor: Placement, seconds: Float32) -> Camera3D:
        ...


struct FollowCamera(MotionCamera):
    @staticmethod
    def view(actor: Placement, seconds: Float32) -> Camera3D:
        var facing = Placement(actor.position, Vec3(1, 1, 1), actor.yaw)
        return Camera3D(
            MOTION_VIEW_W,
            MOTION_VIEW_H,
            facing.to_world(Vec3(0.55, 1.9, -4.3)),
            facing.to_world(Vec3(0.4, 1.1, 0.6)),
            55,
        )


def frame[C: MotionCamera](
    mut canvas: SimdCanvas,
    mut model: NativeModel,
    seq: MotionSequence,
    mut player: MotionPlayer,
    phase: Float32,
    mesh: Bool,
    status: String,
    follow: Bool,
):
    var tools = MotionTools()
    render_motion[C](canvas, model, seq, player, phase, mesh, status, follow, tools, False)


def render_motion[C: MotionCamera](
    mut canvas: SimdCanvas,
    mut model: NativeModel,
    seq: MotionSequence,
    mut player: MotionPlayer,
    phase: Float32,
    mesh: Bool,
    status: String,
    follow: Bool,
    mut tools: MotionTools,
    interactive: Bool,
    dirty: Bool = False,
):
    var wall = Placement(seq.ledge, Vec3(1, 1, 1), seq.yaw)
    var seconds = phase * player.duration(model, seq)
    var dust: List[Tuple[Vec3, Float32]] = []
    for event in seq.events:
        var age = seconds - Float32(event.frame) / TRACK_FPS
        if event.kind == 2 and age >= 0 and age < 0.32:
            var origin = player.sample(model, seq, wall, Float32(event.frame) / TRACK_FPS).position
            dust.append((origin, age))
    var actor = player.sample(model, seq, wall, seconds)
    var shot = seq.camera(phase, wall)
    var cam = Camera3D(MOTION_VIEW_W, MOTION_VIEW_H, shot[0], shot[1], 50)
    if follow:
        cam = C.view(actor, phase * player.duration(model, seq))
    var shake = shake_offset(seq, seconds)
    cam.eye = cam.eye + shake
    cam.target = cam.target + shake
    tools.view = cam
    canvas.clear()
    for i in range(-5, 6):
        var a = Float32(i)
        canvas.draw_line_3d(cam, Vec3(a, 0, -5), Vec3(a, 0, 5), 0x394854)
        canvas.draw_line_3d(cam, Vec3(-5, 0, a), Vec3(5, 0, a), 0x394854)
    var lip_a = wall.to_world(Vec3(-0.8, 0, 0))
    var lip_b = wall.to_world(Vec3(0.8, 0, 0))
    canvas.draw_line_3d(cam, lip_a, lip_b, 0xE0A457, 3)
    canvas.draw_line_3d(cam, lip_a, lip_a - Vec3(0, 1, 0), 0x82694D)
    canvas.draw_line_3d(cam, lip_b, lip_b - Vec3(0, 1, 0), 0x82694D)
    if mesh:
        draw_mesh(canvas, cam, model, player, actor)
    else:
        for i in range(len(model.nodes)):
            var parent = player.bones.parents[i]
            if parent >= 0:
                canvas.draw_line_3d(
                    cam,
                    actor.to_world(player.bones.global_position(parent)),
                    actor.to_world(player.bones.global_position(i)),
                    0xABC5D6,
                    2,
                )
    for joint in player.markers:
        var p = point(canvas, cam, actor.to_world(player.bones.global_position(joint)))
        if p[2]:
            canvas.draw_rect(p[0] - 3, p[1] - 3, 7, 7, 0xFF69E5CE)
    if tools.tab == CONTACT and player.markers:
        tools.shown_joint = actor.to_world(player.bones.global_position(player.markers[tools.marker]))
        var marker = point(canvas, cam, tools.shown_joint)
        if marker[2]:
            canvas.draw_rect(marker[0] - 4, marker[1] - 4, 9, 9, 0xFFFFAE51)
        if tools.pinned:
            canvas.draw_line_3d(cam, tools.anchor, tools.shown_joint, 0xFFED8269, 2)
            var pin = point(canvas, cam, tools.anchor)
            if pin[2]:
                canvas.draw_rect(pin[0] - 7, pin[1] - 1, 15, 3, 0xFFFFE18A)
                canvas.draw_rect(pin[0] - 1, pin[1] - 7, 3, 15, 0xFFFFE18A)
    for particle in dust:
        draw_dust(canvas, cam, particle[0], particle[1])
    var target = point(canvas, cam, wall.position)
    if target[2]:
        canvas.draw_rect(target[0] - 7, target[1], 15, 2, 0xFFFFC455)
        canvas.draw_rect(target[0], target[1] - 7, 2, 15, 0xFFFFC455)
    canvas.draw_rect(0, MOTION_TIMELINE_BAR - 8, MOTION_VIEW_W, MOTION_VIEW_H - MOTION_TIMELINE_BAR + 8, 0xFF15202E)
    canvas.draw_rect(16, MOTION_TIMELINE_BAR + 8, MOTION_VIEW_W - 32, 6, 0xFF546472)
    var span = Float32(MOTION_VIEW_W - 32)
    var duration = player.duration(model, seq)
    var a = model.animations[player.first].duration
    var b = model.animations[player.second].duration
    var begin = Int(span * (duration - b) / duration)
    canvas.draw_rect(16 + begin, MOTION_TIMELINE_BAR + 8, max(1, Int(span * a / duration) - begin), 6, 0xFF699A9C)
    canvas.draw_rect(16 + Int(span * seq.cue), MOTION_TIMELINE_BAR, 3, 20, 0xFFFFBC64)
    canvas.draw_rect(16 + Int(span * phase), MOTION_TIMELINE_BAR + 3, 3, 16, 0xFFFFFFFF)
    canvas.draw_text(
        16,
        MOTION_TIMELINE_BAR + 26,
        ("* " if dirty else "")
        + seq.first
        + " > "
        + seq.second
        + "    "
        + String(Int(1000 * phase * duration))
        + " MS   BLEND "
        + String(Int(seq.overlap * 100))
        + "%",
        0xFFFFFFFF,
        2,
    )
    canvas.draw_text(16, MOTION_TIMELINE_BAR + 120, status, 0xFFFFC455, 2)
    if interactive:
        tools.hud(canvas, model, seq, player, nearest_frame(seconds), MOTION_TIMELINE_BAR, status)


def next_clip(model: NativeModel, index: Int) -> Int:
    for step in range(1, len(model.animations) + 1):
        var i = (index + step) % len(model.animations)
        if model.animations[i].duration > 0:
            return i
    return index


def timing_click() -> WavClip:
    var clip = WavClip()
    clip.channels = 1
    clip.sample_rate = 24000
    clip.valid = True
    for i in range(1200):
        clip.samples.append(Int16(6000 * (1 - Float32(i) / 1200) * sin(Float32(i) * 0.22)))
    return clip^


def clip_index(model: NativeModel, name: String, fallback: Int) -> Int:
    for i in range(len(model.animations)):
        if model.animations[i].name == name and model.animations[i].duration > 0:
            return i
    return fallback


def contact_self_check(model: NativeModel, seq: MotionSequence, mut player: MotionPlayer) raises -> Int:
    """Pins the first marked joint at frame 0 and verifies the Contact Inspector's first slip frame."""
    if not player.markers:
        return -1
    var inspector = MotionTools()
    var anchor = frame_joint(player, model, seq, 0, 0)
    inspector.pin(model, seq, player, 0, anchor)
    if not inspector.pinned:
        raise Error("Contact Inspector did not pin the marked joint")
    var expected = -1
    for i in range(last_frame(player.duration(model, seq)) + 1):
        if frame_joint(player, model, seq, i, 0).distance_to(anchor) > 0.02:
            expected = i
            break
    if inspector.first_slip != expected:
        raise Error(
            "Contact Inspector reported first slip F" + String(inspector.first_slip)
            + " but the joint first drifts past 20 mm at F" + String(expected)
        )
    return expected


def verify(model: NativeModel, seq: MotionSequence, mut player: MotionPlayer) raises:
    var total = player.duration(model, seq)
    for wall in [Placement(seq.ledge), Placement(seq.ledge + Vec3(3, 2, -1), Vec3(1, 1, 1), 80)]:
        var end = player.sample(model, seq, wall, total)
        if player.contact >= 0 and end.to_world(player.bones.global_position(player.contact)).distance_to(wall.position) > 0.0001:
            raise Error("Contact missed the placed ledge")
        if player.wrist >= 0:
            var local = wall.to_model(end.to_world(player.bones.global_position(player.wrist)))
            var miss = Vec3(0, local.y, local.z).length()
            if miss > 0.02:
                raise Error("Supporting wrist misses ledge by " + String(miss) + " metres")
        if player.contact >= 0:
            var near = wall.to_world(Vec3(0, 0, -0.1))
            var toward = wall.vector_to_world(Vec3(0, -1, 1))
            if not player.can_catch(wall, near, toward, 0.2) or player.can_catch(wall, near, -toward, 0.2) or player.can_catch(wall, near, toward, 0.01):
                raise Error("Catch entry failed approach or reach test")
        var entry = wall.position + Vec3(1, -2, 0)
        if player.sample(model, seq, wall, 0, entry).position.distance_to(entry) > 0.0001:
            raise Error("Move did not start at the actor's position")
        var first = player.sample(model, seq, wall, total * 0.6)
        var p = player.bones.global_position(max(0, player.contact))
        _ = player.sample(model, seq, wall, 0)
        var again = player.sample(model, seq, wall, total * 0.6)
        if again.position.distance_to(first.position) > 0.0001 or p.distance_to(player.bones.global_position(max(0, player.contact))) > 0.0001:
            raise Error("Seeking changed the sampled pose")
    if not seq.cue_crossed(-1, seq.cue) or seq.cue_crossed(seq.cue, 1):
        raise Error("Cue must fire once at the crossing")
    var edited = seq.copy()
    edited.events.clear()
    edited.set_event(2, 0)
    edited.set_event(0, 2)
    edited.set_event(2, 0)
    if len(edited.events) != 2 or not edited.events[0].crossed(-1, 0):
        raise Error("Event order, duplicate insertion, or frame zero failed")
    var seconds = Float32(2) / TRACK_FPS
    var ev = edited.events[1]
    if not ev.crossed(0, seconds) or ev.crossed(seconds, seconds + 1) or ev.crossed(seconds, 0):
        raise Error("A timing event must fire once on its forward crossing")
    # Also verify TimelinePanelState unified MotionCues round-trip (#102)
    var tl = TimelinePanelState("MotionVerify", Int(TRACK_FPS), max(Float32(0.5), total))
    tl.bind_motion_sequence(seq)
    var rt = TimelinePanelState("MotionVerifyRT", Int(TRACK_FPS), max(Float32(0.5), total))
    if not rt.load_flseq_json(tl.to_flseq_json()):
        raise Error("TimelinePanelState .flseq v3 MotionCues round-trip failed")
    _ = contact_self_check(model, seq, player)
    print("Verified wall placements, reverse seek, contact drift, timing crossings and TimelinePanelState MotionCues.")


def bind_motion_to_timeline(mut tl: TimelinePanelState, seq: MotionSequence, path: String = ""):
    """Docks a `MotionSequence` preset into `TimelinePanelState`."""
    tl.bind_motion_sequence(seq, path)


def commit_motion_from_timeline(tl: TimelinePanelState, mut seq: MotionSequence, save_json: Bool = False) -> Bool:
    """Writes `TimelinePanelState` motion sub-lane edits back into `seq` and optionally persists `.json`."""
    tl.sync_to_motion_sequence(seq)
    if save_json:
        return tl.save_motion_sequence_json()
    return True


def run_motion_timeline_cli[C: MotionCamera]() raises:
    """Unified motion preset CLI (`--check`, `--shot`, `--game-shot`) backed by `TimelinePanelState`.
    Interactive motion editing lives inside Flint Studio's docked `PANEL_TIMELINE` (`#102`, `#103`)."""
    var args = argv()
    if len(args) < 2:
        raise Error("motion PRESET.json [--check | --shot FRAME.png PHASE | --game-shot FRAME.png PHASE]")
    var path = String(args[1])
    var seq = MotionSequence(path)
    var tl = TimelinePanelState("MotionTimeline", Int(TRACK_FPS), Float32(4.0))
    tl.bind_motion_sequence(seq, path)
    var model = load_native_glb(relative_to(path, seq.model_path))
    var player = MotionPlayer(model, seq)
    var canvas = SimdCanvas(MOTION_VIEW_W, MOTION_VIEW_H)
    if len(args) == 3 and args[2] == "--check":
        if seq.sound and not load_wav(relative_to(path, seq.sound)).valid:
            raise Error("Could not load WAV: " + seq.sound)
        verify(model, seq, player)
        return
    if len(args) == 5 and (args[2] == "--shot" or args[2] == "--game-shot"):
        var t = Float32(Float64(String(args[4])))
        if not (t >= 0 and t <= 1):
            raise Error("Shot phase must be in [0, 1]")
        frame[C](canvas, model, seq, player, t, True, "CONTACT PREVIEW", args[2] == "--game-shot")
        if not write_png(String(args[3]), canvas.pixels, MOTION_VIEW_W, MOTION_VIEW_H):
            raise Error("Could not write shot")
        return
    if len(args) == 2 or (len(args) == 3 and (args[2] == "--transition" or args[2] == "--contact" or args[2] == "--timing")):
        verify(model, seq, player)
        print("Bound " + path + " into TimelinePanelState (.flseq v3); open Flint Studio Timeline panel for interactive editing.")
        return
    raise Error("Expected --check or --shot FRAME.png PHASE")
