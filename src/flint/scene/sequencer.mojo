"""Runtime `.flseq` Cutscene & Director Sequencer (`flint.scene.sequencer`).

Plays `.flseq` v2 JSON sequences authored by Studio's Timeline Panel directly inside any
headless or windowed `EngineApp` with zero Studio UI dependency:
  - `SequenceAsset`: parses `.flseq` JSON tracks (`TRACK_CAMERA_CUT`, `TRACK_ENTITY_TRS`,
    `TRACK_FLOAT_CURVE`) with Step / Linear / Cubic Hermite interpolation.
  - `SequencePlayerComponent`: attaches a `.flseq` sequence to an entity (driving its own
    `LocalTransform` and/or bound target entities, camera state, scalar curves, and firing
    label event markers when the playhead crosses keyframes).
  - `SequenceEventsResource`: per-frame `Events[SequenceEventRecord]` for scripted cutscene cues.
  - `SequencePlugin`: registers `SequencePlayerComponent` and parallel-safe `flint.scene.sequencer`
    in `STAGE_UPDATE` (`exclusive=False`, before `TransformPlugin` in `STAGE_POST_UPDATE`).
"""
from std.collections import List
from std.math import cos, isfinite, max, min, sin

from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FrameTime,
    Resource,
    Resources,
    STAGE_UPDATE,
)
from flint.assets.json import parse_json
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import (
    Component,
    Entity,
    Events,
    ParallelCommands,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.scene.transform_hierarchy import LocalTransform

comptime SEQ_TRACK_CAMERA_CUT: Int = 0
comptime SEQ_TRACK_ENTITY_TRS: Int = 1
comptime SEQ_TRACK_FLOAT_CURVE: Int = 2

comptime SEQ_INTERP_STEP: Int = 0
comptime SEQ_INTERP_LINEAR: Int = 1
comptime SEQ_INTERP_BEZIER: Int = 2

comptime FLSEQ_FORMAT_VERSION: Int = 3
comptime FLSEQ_BIN_TAG: UInt32 = fourcc("FSEQ")

comptime SEQ_CAM_BLEND_CUT: UInt8 = 0
comptime SEQ_CAM_BLEND_LINEAR: UInt8 = 1
comptime SEQ_CAM_BLEND_SMOOTHSTEP: UInt8 = 2
comptime SEQ_CAM_BLEND_EASE_IN: UInt8 = 3
comptime SEQ_CAM_BLEND_EASE_OUT: UInt8 = 4
comptime SEQ_CAM_BLEND_CUBIC_IN_OUT: UInt8 = 5


def _seq_json_escape(s: String) -> String:
    var out = String('"')
    var b = s.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(ord('"')):
            out += '\\"'
        elif c == UInt8(ord("\\")):
            out += "\\\\"
        elif c == UInt8(10):
            out += "\\n"
        elif c == UInt8(13):
            out += "\\r"
        elif c == UInt8(9):
            out += "\\t"
        else:
            var tmp = List[UInt8](capacity=1)
            tmp.append(c)
            out += String(unsafe_from_utf8=tmp)
    out += '"'
    return out


def _seq_fmt_f32(v: Float32) -> String:
    var safe = v if isfinite(v) else Float32(0.0)
    return String(Float64(safe))


def _parse_seq_blend_curve(doc_kind: Int, int_val: Int, str_val: String) -> UInt8:
    if doc_kind == 3:
        if str_val == "cut" or str_val == "step":
            return SEQ_CAM_BLEND_CUT
        if str_val == "linear":
            return SEQ_CAM_BLEND_LINEAR
        if str_val == "ease_in":
            return SEQ_CAM_BLEND_EASE_IN
        if str_val == "ease_out":
            return SEQ_CAM_BLEND_EASE_OUT
        if str_val == "cubic_in_out" or str_val == "ease_in_out":
            return SEQ_CAM_BLEND_CUBIC_IN_OUT
        return SEQ_CAM_BLEND_SMOOTHSTEP
    var clamped = max(0, min(5, int_val))
    return UInt8(clamped)


@always_inline
def _seq_hermite(p0: Float32, p1: Float32, m0: Float32, m1: Float32, t: Float32) -> Float32:
    var t2 = t * t
    var t3 = t2 * t
    var h00 = Float32(2.0) * t3 - Float32(3.0) * t2 + Float32(1.0)
    var h10 = t3 - Float32(2.0) * t2 + t
    var h01 = Float32(-2.0) * t3 + Float32(3.0) * t2
    var h11 = t3 - t2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


@always_inline
def _seq_smoothstep(t: Float32) -> Float32:
    var u = max(Float32(0.0), min(Float32(1.0), t))
    return u * u * (Float32(3.0) - Float32(2.0) * u)


def _seq_quat_from_euler_deg(rx_deg: Float32, ry_deg: Float32, rz_deg: Float32) -> Quat:
    var d2r = Float32(0.017453292519943295) * Float32(0.5)
    var hx = rx_deg * d2r
    var hy = ry_deg * d2r
    var hz = rz_deg * d2r
    var sx = sin(hx)
    var cx = cos(hx)
    var sy = sin(hy)
    var cy = cos(hy)
    var sz = sin(hz)
    var cz = cos(hz)
    # YXZ intrinsic order matching Flint Studio inspector/timeline Euler convention
    var qx = Quat(sx, 0.0, 0.0, cx)
    var qy = Quat(0.0, sy, 0.0, cy)
    var qz = Quat(0.0, 0.0, sz, cz)
    return (qy * qx * qz).normalized()


struct SequenceKeyframe(Copyable, Movable):
    var time_sec: Float32
    var v0: Float32
    var v1: Float32
    var v2: Float32
    var v3: Float32
    var v4: Float32
    var v5: Float32
    var rot_x: Float32
    var rot_y: Float32
    var rot_z: Float32
    var fov_deg: Float32
    var interp: Int
    var label: String
    var blend_sec: Float32
    var blend_curve: UInt8
    var priority: Int
    var target_vcam_id: Int

    def __init__(
        out self,
        time_sec: Float32 = 0.0,
        v0: Float32 = 0.0,
        v1: Float32 = 0.0,
        v2: Float32 = 0.0,
        v3: Float32 = 1.0,
        v4: Float32 = 1.0,
        v5: Float32 = 1.0,
        fov_deg: Float32 = 52.0,
        interp: Int = SEQ_INTERP_LINEAR,
        label: String = "",
        rot_x: Float32 = 0.0,
        rot_y: Float32 = 0.0,
        rot_z: Float32 = 0.0,
        blend_sec: Float32 = 0.0,
        blend_curve: UInt8 = SEQ_CAM_BLEND_SMOOTHSTEP,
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
        self.rot_x = rot_x
        self.rot_y = rot_y
        self.rot_z = rot_z
        self.fov_deg = fov_deg
        self.interp = interp
        self.label = label
        self.blend_sec = max(Float32(0.0), blend_sec) if isfinite(blend_sec) else Float32(0.0)
        self.blend_curve = blend_curve
        self.priority = priority
        self.target_vcam_id = target_vcam_id

    def __init__(out self, *, copy: Self):
        self.time_sec = copy.time_sec
        self.v0 = copy.v0
        self.v1 = copy.v1
        self.v2 = copy.v2
        self.v3 = copy.v3
        self.v4 = copy.v4
        self.v5 = copy.v5
        self.rot_x = copy.rot_x
        self.rot_y = copy.rot_y
        self.rot_z = copy.rot_z
        self.fov_deg = copy.fov_deg
        self.interp = copy.interp
        self.label = copy.label
        self.blend_sec = copy.blend_sec
        self.blend_curve = copy.blend_curve
        self.priority = copy.priority
        self.target_vcam_id = copy.target_vcam_id


struct SequenceTrack(Copyable, Movable):
    var track_id: Int
    var kind: Int
    var name: String
    var target_entity_id: Int
    var muted: Bool
    var curve_track_idx: Int
    var keyframes: List[SequenceKeyframe]

    def __init__(
        out self,
        track_id: Int = 0,
        kind: Int = SEQ_TRACK_ENTITY_TRS,
        name: String = "Track",
        target_entity_id: Int = -1,
        curve_track_idx: Int = -1,
    ):
        self.track_id = track_id
        self.kind = kind
        self.name = name
        self.target_entity_id = target_entity_id
        self.muted = False
        self.curve_track_idx = curve_track_idx
        self.keyframes = List[SequenceKeyframe]()

    def __init__(out self, *, copy: Self):
        self.track_id = copy.track_id
        self.kind = copy.kind
        self.name = copy.name
        self.target_entity_id = copy.target_entity_id
        self.muted = copy.muted
        self.curve_track_idx = copy.curve_track_idx
        self.keyframes = copy.keyframes.copy()

    def add_keyframe_sorted(mut self, var kf: SequenceKeyframe):
        var insert_at = len(self.keyframes)
        for i in range(len(self.keyframes)):
            if kf.time_sec < self.keyframes[i].time_sec:
                insert_at = i
                break
        if insert_at == len(self.keyframes):
            self.keyframes.append(kf^)
        else:
            self.keyframes.insert(insert_at, kf^)


struct SequenceCurveKeyframe(Copyable, Movable):
    """`.flseq` v3 Bezier curve keyframe with incoming/outgoing tangent handles."""
    var time_sec: Float32
    var value: Float32
    var in_dt: Float32
    var in_dv: Float32
    var out_dt: Float32
    var out_dv: Float32
    var tangent_mode: Int

    def __init__(
        out self,
        time_sec: Float32 = 0.0,
        value: Float32 = 0.0,
        in_dt: Float32 = -0.1,
        in_dv: Float32 = 0.0,
        out_dt: Float32 = 0.1,
        out_dv: Float32 = 0.0,
        tangent_mode: Int = 0,
    ):
        self.time_sec = max(Float32(0.0), time_sec) if isfinite(time_sec) else Float32(0.0)
        self.value = value if isfinite(value) else Float32(0.0)
        self.in_dt = in_dt if isfinite(in_dt) else Float32(-0.1)
        self.in_dv = in_dv if isfinite(in_dv) else Float32(0.0)
        self.out_dt = out_dt if isfinite(out_dt) else Float32(0.1)
        self.out_dv = out_dv if isfinite(out_dv) else Float32(0.0)
        self.tangent_mode = tangent_mode

    def __init__(out self, *, copy: Self):
        self.time_sec = copy.time_sec
        self.value = copy.value
        self.in_dt = copy.in_dt
        self.in_dv = copy.in_dv
        self.out_dt = copy.out_dt
        self.out_dv = copy.out_dv
        self.tangent_mode = copy.tangent_mode


struct SequenceCurveTrack(Copyable, Movable):
    """`.flseq` v3 scalar animation curve track preserved across JSON & binary round-trips (`#096`)."""
    var track_id: Int
    var name: String
    var channel: String
    var min_value: Float32
    var max_value: Float32
    var muted: Bool
    var keyframes: List[SequenceCurveKeyframe]

    def __init__(
        out self,
        track_id: Int = 0,
        name: String = "Curve",
        channel: String = "value",
        min_value: Float32 = 0.0,
        max_value: Float32 = 1.0,
        muted: Bool = False,
    ):
        self.track_id = track_id
        self.name = name
        self.channel = channel
        self.min_value = min_value if isfinite(min_value) else Float32(0.0)
        self.max_value = max_value if isfinite(max_value) else Float32(1.0)
        self.muted = muted
        self.keyframes = List[SequenceCurveKeyframe]()

    def __init__(out self, *, copy: Self):
        self.track_id = copy.track_id
        self.name = copy.name
        self.channel = copy.channel
        self.min_value = copy.min_value
        self.max_value = copy.max_value
        self.muted = copy.muted
        self.keyframes = copy.keyframes.copy()

    def add_keyframe_sorted(mut self, var kf: SequenceCurveKeyframe):
        var insert_at = len(self.keyframes)
        for i in range(len(self.keyframes)):
            if kf.time_sec < self.keyframes[i].time_sec:
                insert_at = i
                break
        if insert_at == len(self.keyframes):
            self.keyframes.append(kf^)
        else:
            self.keyframes.insert(insert_at, kf^)

    def evaluate_at(self, t: Float32) -> Float32:
        var n = len(self.keyframes)
        if n == 0:
            return Float32(0.0)
        if n == 1 or t <= self.keyframes[0].time_sec:
            return self.keyframes[0].value
        if t >= self.keyframes[n - 1].time_sec:
            return self.keyframes[n - 1].value
        for i in range(n - 1):
            ref a = self.keyframes[i]
            ref b = self.keyframes[i + 1]
            if t >= a.time_sec and t <= b.time_sec:
                var span = max(Float32(1.0e-6), b.time_sec - a.time_sec)
                var u = (t - a.time_sec) / span
                var m0 = a.out_dv * Float32(3.0)
                var m1 = -b.in_dv * Float32(3.0)
                return _seq_hermite(a.value, b.value, m0, m1, u)
        return self.keyframes[n - 1].value


struct SequenceAsset(Copyable, Movable):
    """Runtime `.flseq` v3 sequence asset preserving `blend_sec` and `curve_tracks` across JSON & binary (`#096`)."""
    var name: String
    var fps: Int
    var duration_sec: Float32
    var tracks: List[SequenceTrack]
    var curve_tracks: List[SequenceCurveTrack]

    def __init__(out self, name: String = "Sequence", fps: Int = 60, duration_sec: Float32 = 5.0):
        self.name = name
        self.fps = max(1, fps)
        self.duration_sec = max(Float32(0.05), duration_sec)
        self.tracks = List[SequenceTrack]()
        self.curve_tracks = List[SequenceCurveTrack]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.fps = copy.fps
        self.duration_sec = copy.duration_sec
        self.tracks = copy.tracks.copy()
        self.curve_tracks = copy.curve_tracks.copy()

    def to_flseq_json(self) -> String:
        """Serializes this `SequenceAsset` to `.flseq` v3 JSON, preserving `blend_sec` and `curve_tracks`."""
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
                ks += (
                    '{"t":' + _seq_fmt_f32(kf.time_sec)
                    + ',"v":[' + _seq_fmt_f32(kf.v0)
                    + "," + _seq_fmt_f32(kf.v1)
                    + "," + _seq_fmt_f32(kf.v2)
                    + "," + _seq_fmt_f32(kf.v3)
                    + "," + _seq_fmt_f32(kf.v4)
                    + "," + _seq_fmt_f32(kf.v5)
                    + '],"rot":[' + _seq_fmt_f32(kf.rot_x)
                    + "," + _seq_fmt_f32(kf.rot_y)
                    + "," + _seq_fmt_f32(kf.rot_z)
                    + '],"fov":' + _seq_fmt_f32(kf.fov_deg)
                    + ',"interp":' + String(kf.interp)
                    + ',"label":' + _seq_json_escape(kf.label)
                    + ',"blend_sec":' + _seq_fmt_f32(kf.blend_sec)
                    + ',"blend_curve":' + String(Int(kf.blend_curve))
                    + ',"priority":' + String(kf.priority)
                    + ',"target_vcam_id":' + String(kf.target_vcam_id)
                    + "}"
                )
            ks += "]"
            ts += (
                '{"id":' + String(tr.track_id)
                + ',"kind":' + String(tr.kind)
                + ',"name":' + _seq_json_escape(tr.name)
                + ',"target_entity_id":' + String(tr.target_entity_id)
                + ',"muted":' + ("true" if tr.muted else "false")
                + ',"curve_track_idx":' + String(tr.curve_track_idx)
                + ',"keyframes":' + ks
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
                    '{"t":' + _seq_fmt_f32(bkf.time_sec)
                    + ',"v":' + _seq_fmt_f32(bkf.value)
                    + ',"in_dt":' + _seq_fmt_f32(bkf.in_dt)
                    + ',"in_dv":' + _seq_fmt_f32(bkf.in_dv)
                    + ',"out_dt":' + _seq_fmt_f32(bkf.out_dt)
                    + ',"out_dv":' + _seq_fmt_f32(bkf.out_dv)
                    + ',"mode":' + String(bkf.tangent_mode)
                    + "}"
                )
            bks += "]"
            cts += (
                '{"id":' + String(ct.track_id)
                + ',"name":' + _seq_json_escape(ct.name)
                + ',"channel":' + _seq_json_escape(ct.channel)
                + ',"min_value":' + _seq_fmt_f32(ct.min_value)
                + ',"max_value":' + _seq_fmt_f32(ct.max_value)
                + ',"muted":' + ("true" if ct.muted else "false")
                + ',"keyframes":' + bks
                + "}"
            )
        cts += "]"
        return (
            '{"format":"flseq","version":' + String(FLSEQ_FORMAT_VERSION)
            + ',"name":' + _seq_json_escape(self.name)
            + ',"fps":' + String(self.fps)
            + ',"duration_sec":' + _seq_fmt_f32(self.duration_sec)
            + ',"tracks":' + ts
            + ',"curve_tracks":' + cts
            + "}"
        )

    def write_bin(self, mut w: BlobWriter):
        """Writes `.flseq` v3 binary blob preserving `blend_sec`, `blend_curve`, `priority`,
        `target_vcam_id`, and `curve_tracks` (`#096`)."""
        w.begin(FLSEQ_BIN_TAG, FLSEQ_FORMAT_VERSION)
        w.text(self.name)
        w.integer(self.fps)
        w.f32(self.duration_sec)
        w.integer(len(self.tracks))
        for ti in range(len(self.tracks)):
            ref tr = self.tracks[ti]
            w.integer(tr.track_id)
            w.integer(tr.kind)
            w.text(tr.name)
            w.integer(tr.target_entity_id)
            w.boolean(tr.muted)
            w.integer(tr.curve_track_idx)
            w.integer(len(tr.keyframes))
            for ki in range(len(tr.keyframes)):
                ref kf = tr.keyframes[ki]
                w.f32(kf.time_sec)
                w.f32(kf.v0)
                w.f32(kf.v1)
                w.f32(kf.v2)
                w.f32(kf.v3)
                w.f32(kf.v4)
                w.f32(kf.v5)
                w.f32(kf.rot_x)
                w.f32(kf.rot_y)
                w.f32(kf.rot_z)
                w.f32(kf.fov_deg)
                w.integer(kf.interp)
                w.text(kf.label)
                w.f32(kf.blend_sec)
                w.u8(kf.blend_curve)
                w.integer(kf.priority)
                w.integer(kf.target_vcam_id)
        w.integer(len(self.curve_tracks))
        for ci in range(len(self.curve_tracks)):
            ref ct = self.curve_tracks[ci]
            w.integer(ct.track_id)
            w.text(ct.name)
            w.text(ct.channel)
            w.f32(ct.min_value)
            w.f32(ct.max_value)
            w.boolean(ct.muted)
            w.integer(len(ct.keyframes))
            for ki in range(len(ct.keyframes)):
                ref bkf = ct.keyframes[ki]
                w.f32(bkf.time_sec)
                w.f32(bkf.value)
                w.f32(bkf.in_dt)
                w.f32(bkf.in_dv)
                w.f32(bkf.out_dt)
                w.f32(bkf.out_dv)
                w.integer(bkf.tangent_mode)
        w.end()

    def to_flseq_bin(self) -> List[UInt8]:
        var w = BlobWriter()
        self.write_bin(w)
        return w.data.copy()

    @staticmethod
    def read_bin(mut r: BlobReader) raises -> Self:
        """Reads `.flseq` v1..v3 binary blob, preserving `blend_sec` and `curve_tracks`."""
        var ver = r.enter(FLSEQ_BIN_TAG, FLSEQ_FORMAT_VERSION)
        var name = r.text()
        var fps = max(1, r.integer())
        var dur = max(Float32(0.05), r.f32())
        var out = Self(name, fps, dur)
        var nt = max(0, r.integer())
        for _ in range(nt):
            var tid = r.integer()
            var kind = r.integer()
            var tname = r.text()
            var teid = r.integer()
            var muted = r.boolean()
            var ct_idx = r.integer() if ver >= 3 else -1
            var tr = SequenceTrack(tid, kind, tname, teid, ct_idx)
            tr.muted = muted
            var nk = max(0, r.integer())
            for _ in range(nk):
                var t_val = r.f32()
                var v0 = r.f32()
                var v1 = r.f32()
                var v2 = r.f32()
                var v3 = r.f32()
                var v4 = r.f32()
                var v5 = r.f32()
                var rx = r.f32()
                var ry = r.f32()
                var rz = r.f32()
                var fov = r.f32()
                var interp = r.integer()
                var lbl = r.text()
                var b_sec = r.f32() if ver >= 2 else Float32(0.0)
                var b_curve = r.u8() if ver >= 2 else SEQ_CAM_BLEND_SMOOTHSTEP
                var prio = r.integer() if ver >= 2 else 1000
                var tvcam = r.integer() if ver >= 2 else -1
                tr.add_keyframe_sorted(
                    SequenceKeyframe(
                        t_val, v0, v1, v2, v3, v4, v5, fov, interp, lbl, rx, ry, rz,
                        b_sec, b_curve, prio, tvcam,
                    )
                )
            out.tracks.append(tr^)
        if ver >= 3 and r.remaining() > 0:
            var nct = max(0, r.integer())
            for _ in range(nct):
                var ctid = r.integer()
                var ctname = r.text()
                var ctch = r.text()
                var cmin = r.f32()
                var cmax = r.f32()
                var cmuted = r.boolean()
                var ct = SequenceCurveTrack(ctid, ctname, ctch, cmin, cmax, cmuted)
                var nbk = max(0, r.integer())
                for _ in range(nbk):
                    var bt = r.f32()
                    var bv = r.f32()
                    var idt = r.f32()
                    var idv = r.f32()
                    var odt = r.f32()
                    var odv = r.f32()
                    var tmode = r.integer()
                    ct.add_keyframe_sorted(
                        SequenceCurveKeyframe(bt, bv, idt, idv, odt, odv, tmode)
                    )
                out.curve_tracks.append(ct^)
        r.leave()
        return out^

    @staticmethod
    def from_flseq_bin(data: List[UInt8]) raises -> Self:
        var r = BlobReader(data.copy())
        return Self.read_bin(r)

    @staticmethod
    def from_flseq_json(json_str: String) raises -> Self:
        var sb = json_str.as_bytes()
        var buf = List[UInt8](capacity=len(sb))
        for i in range(len(sb)):
            buf.append(sb[i])
        var doc = parse_json(buf)
        if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
            raise Error("SequenceAsset: malformed .flseq JSON")
        var name = doc.text(doc.object_get(doc.root, "name"), "Sequence")
        var fps = max(1, doc.integer(doc.object_get(doc.root, "fps"), 60))
        var dur = max(
            Float32(0.05),
            Float32(doc.number(doc.object_get(doc.root, "duration_sec"), 5.0)),
        )
        var out = Self(name, fps, dur)
        var t_arr = doc.object_get(doc.root, "tracks")
        if t_arr >= 0 and doc.nodes[t_arr].kind == 4:
            var nt = doc.array_size(t_arr)
            for ti in range(nt):
                var tn = doc.at(t_arr, ti)
                if tn < 0 or doc.nodes[tn].kind != 5:
                    continue
                var tid = doc.integer(doc.object_get(tn, "id"), ti)
                var kind = doc.integer(doc.object_get(tn, "kind"), SEQ_TRACK_ENTITY_TRS)
                var tname = doc.text(doc.object_get(tn, "name"), "Track")
                var teid = doc.integer(doc.object_get(tn, "target_entity_id"), -1)
                var ct_idx = doc.integer(doc.object_get(tn, "curve_track_idx"), -1)
                var tr = SequenceTrack(tid, kind, tname, teid, ct_idx)
                tr.muted = doc.boolean(doc.object_get(tn, "muted"), False)
                var k_arr = doc.object_get(tn, "keyframes")
                if k_arr >= 0 and doc.nodes[k_arr].kind == 4:
                    var nk = doc.array_size(k_arr)
                    for ki in range(nk):
                        var kn = doc.at(k_arr, ki)
                        if kn < 0 or doc.nodes[kn].kind != 5:
                            continue
                        var t_val = Float32(doc.number(doc.object_get(kn, "t"), 0.0))
                        var v_arr = doc.object_get(kn, "v")
                        var v0 = Float32(doc.number(doc.at(v_arr, 0), 0.0)) if v_arr >= 0 else Float32(0.0)
                        var v1 = Float32(doc.number(doc.at(v_arr, 1), 0.0)) if v_arr >= 0 else Float32(0.0)
                        var v2 = Float32(doc.number(doc.at(v_arr, 2), 0.0)) if v_arr >= 0 else Float32(0.0)
                        var v3 = Float32(doc.number(doc.at(v_arr, 3), 1.0)) if v_arr >= 0 else Float32(1.0)
                        var v4 = Float32(doc.number(doc.at(v_arr, 4), 1.0)) if v_arr >= 0 else Float32(1.0)
                        var v5 = Float32(doc.number(doc.at(v_arr, 5), 1.0)) if v_arr >= 0 else Float32(1.0)
                        var r_arr = doc.object_get(kn, "rot")
                        var rx = Float32(doc.number(doc.at(r_arr, 0), 0.0)) if r_arr >= 0 else Float32(0.0)
                        var ry = Float32(doc.number(doc.at(r_arr, 1), 0.0)) if r_arr >= 0 else Float32(0.0)
                        var rz = Float32(doc.number(doc.at(r_arr, 2), 0.0)) if r_arr >= 0 else Float32(0.0)
                        var fov = Float32(doc.number(doc.object_get(kn, "fov"), 52.0))
                        var interp = doc.integer(doc.object_get(kn, "interp"), SEQ_INTERP_LINEAR)
                        var lbl = doc.text(doc.object_get(kn, "label"), "")
                        var b_sec = Float32(doc.number(doc.object_get(kn, "blend_sec"), 0.0))
                        var bc_node = doc.object_get(kn, "blend_curve")
                        var b_curve = SEQ_CAM_BLEND_SMOOTHSTEP
                        if bc_node >= 0:
                            var bck = doc.nodes[bc_node].kind
                            b_curve = _parse_seq_blend_curve(
                                bck,
                                doc.integer(bc_node, Int(SEQ_CAM_BLEND_SMOOTHSTEP)),
                                doc.text(bc_node, "smoothstep"),
                            )
                        var prio = doc.integer(doc.object_get(kn, "priority"), 1000)
                        var tvcam = doc.integer(doc.object_get(kn, "target_vcam_id"), -1)
                        tr.add_keyframe_sorted(
                            SequenceKeyframe(
                                t_val, v0, v1, v2, v3, v4, v5, fov, interp, lbl, rx, ry, rz,
                                b_sec, b_curve, prio, tvcam,
                            )
                        )
                out.tracks.append(tr^)
        var ct_arr = doc.object_get(doc.root, "curve_tracks")
        if ct_arr >= 0 and doc.nodes[ct_arr].kind == 4:
            var nct = doc.array_size(ct_arr)
            for ci in range(nct):
                var cn = doc.at(ct_arr, ci)
                if cn < 0 or doc.nodes[cn].kind != 5:
                    continue
                var ctid = doc.integer(doc.object_get(cn, "id"), ci + 1)
                var ctname = doc.text(doc.object_get(cn, "name"), "Curve")
                var ctch = doc.text(doc.object_get(cn, "channel"), "value")
                var cmin = Float32(doc.number(doc.object_get(cn, "min_value"), 0.0))
                var cmax = Float32(doc.number(doc.object_get(cn, "max_value"), 1.0))
                var cmuted = doc.boolean(doc.object_get(cn, "muted"), False)
                var ct = SequenceCurveTrack(ctid, ctname, ctch, cmin, cmax, cmuted)
                var bk_arr = doc.object_get(cn, "keyframes")
                if bk_arr >= 0 and doc.nodes[bk_arr].kind == 4:
                    for ki in range(doc.array_size(bk_arr)):
                        var bkn = doc.at(bk_arr, ki)
                        if bkn < 0 or doc.nodes[bkn].kind != 5:
                            continue
                        ct.add_keyframe_sorted(
                            SequenceCurveKeyframe(
                                Float32(doc.number(doc.object_get(bkn, "t"), 0.0)),
                                Float32(doc.number(doc.object_get(bkn, "v"), 0.0)),
                                Float32(doc.number(doc.object_get(bkn, "in_dt"), -0.1)),
                                Float32(doc.number(doc.object_get(bkn, "in_dv"), 0.0)),
                                Float32(doc.number(doc.object_get(bkn, "out_dt"), 0.1)),
                                Float32(doc.number(doc.object_get(bkn, "out_dv"), 0.0)),
                                doc.integer(doc.object_get(bkn, "mode"), 0),
                            )
                        )
                out.curve_tracks.append(ct^)
        return out^


@fieldwise_init
struct SequenceEventRecord(Copyable, Movable):
    """Keyframe cue marker emitted when a `SequencePlayerComponent` crosses a labeled keyframe."""
    var entity: Entity
    var track_name: String
    var label: String
    var time_sec: Float32


struct SequenceEventsResource(Resource, Movable):
    """Per-frame `Events[SequenceEventRecord]` swapped by `EngineApp`."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.scene.SequenceEventsResource")
    var events: Events[SequenceEventRecord]

    def __init__(out self):
        self.events = Events[SequenceEventRecord]()


struct SequencePlayerComponent(Component, Copyable, Movable):
    """Plays a `SequenceAsset` (`.flseq`) at runtime on an ECS entity."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.scene.SequencePlayerComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var sequence: SequenceAsset
    var playhead_sec: Float32
    var speed: Float32
    var playing: Bool
    var looping: Bool
    var finished: Bool
    # Evaluated camera output (from `SEQ_TRACK_CAMERA_CUT`)
    var has_camera: Bool
    var cam_eye: Vec3
    var cam_target: Vec3
    var cam_fov_deg: Float32
    var cam_blend_sec: Float32
    var cam_blend_curve: UInt8
    var cam_priority: Int
    var cam_target_vcam_id: Int
    # Evaluated scalar curve outputs (from `SEQ_TRACK_FLOAT_CURVE` and `.flseq` v3 `curve_tracks`)
    var curve_names: List[String]
    var curve_channels: List[String]
    var curve_values: List[Float32]
    # Optional explicit entity bindings matching `track.target_entity_id`
    var bound_track_ids: List[Int]
    var bound_entities: List[Entity]

    def __init__(
        out self,
        var sequence: SequenceAsset = SequenceAsset(),
        playing: Bool = True,
        looping: Bool = False,
        speed: Float32 = 1.0,
    ):
        self.sequence = sequence^
        self.playhead_sec = Float32(0.0)
        self.speed = speed if isfinite(speed) else Float32(1.0)
        self.playing = playing
        self.looping = looping
        self.finished = False
        self.has_camera = False
        self.cam_eye = Vec3()
        self.cam_target = Vec3()
        self.cam_fov_deg = Float32(52.0)
        self.cam_blend_sec = Float32(0.0)
        self.cam_blend_curve = SEQ_CAM_BLEND_SMOOTHSTEP
        self.cam_priority = 1000
        self.cam_target_vcam_id = -1
        self.curve_names = List[String]()
        self.curve_channels = List[String]()
        self.curve_values = List[Float32]()
        self.bound_track_ids = List[Int]()
        self.bound_entities = List[Entity]()

    def __init__(out self, *, copy: Self):
        self.sequence = copy.sequence.copy()
        self.playhead_sec = copy.playhead_sec
        self.speed = copy.speed
        self.playing = copy.playing
        self.looping = copy.looping
        self.finished = copy.finished
        self.has_camera = copy.has_camera
        self.cam_eye = copy.cam_eye
        self.cam_target = copy.cam_target
        self.cam_fov_deg = copy.cam_fov_deg
        self.cam_blend_sec = copy.cam_blend_sec
        self.cam_blend_curve = copy.cam_blend_curve
        self.cam_priority = copy.cam_priority
        self.cam_target_vcam_id = copy.cam_target_vcam_id
        self.curve_names = copy.curve_names.copy()
        self.curve_channels = copy.curve_channels.copy()
        self.curve_values = copy.curve_values.copy()
        self.bound_track_ids = copy.bound_track_ids.copy()
        self.bound_entities = copy.bound_entities.copy()

    def bind_target(mut self, target_entity_id: Int, entity: Entity):
        for i in range(len(self.bound_track_ids)):
            if self.bound_track_ids[i] == target_entity_id:
                self.bound_entities[i] = entity
                return
        self.bound_track_ids.append(target_entity_id)
        self.bound_entities.append(entity)

    def get_curve(self, name: String, fallback: Float32 = 0.0) -> Float32:
        for i in range(len(self.curve_names)):
            if self.curve_names[i] == name:
                return self.curve_values[i]
        return fallback

    def get_curve_channel(self, channel: String, fallback: Float32 = 0.0) -> Float32:
        for i in range(len(self.curve_channels)):
            if self.curve_channels[i] == channel:
                return self.curve_values[i]
        return fallback

    def _resolve_target_entity(self, owner: Entity, target_id: Int) -> Entity:
        for i in range(len(self.bound_track_ids)):
            if self.bound_track_ids[i] == target_id:
                return self.bound_entities[i]
        return owner


def _find_bracket(kfs: List[SequenceKeyframe], t: Float32) -> Tuple[Int, Int, Float32]:
    var n = len(kfs)
    if n <= 1 or t <= kfs[0].time_sec:
        return (0, 0, Float32(0.0))
    if t >= kfs[n - 1].time_sec:
        return (n - 1, n - 1, Float32(0.0))
    for i in range(n - 1):
        if t >= kfs[i].time_sec and t <= kfs[i + 1].time_sec:
            var span = max(Float32(1.0e-6), kfs[i + 1].time_sec - kfs[i].time_sec)
            return (i, i + 1, (t - kfs[i].time_sec) / span)
    return (n - 1, n - 1, Float32(0.0))


def _swap_sequence_events(res_ptr: Pointer[Resources, MutAnyOrigin]):
    ref resources = res_ptr[unsafe_offset=0]
    var ev_opt = resources.get_ptr_mut[SequenceEventsResource]()
    if ev_opt:
        ev_opt.value()[unsafe_offset=0].events.swap_buffers()


def _sys_sequence_player_update(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = max(Float32(0.0), ft_opt.value()[unsafe_offset=0].delta_seconds)
    var ev_opt = resources.get_ptr_mut[SequenceEventsResource]()

    var mask = world.bit_for[SequencePlayerComponent]()
    var ents = world.query_entities(mask)
    for ei in range(len(ents)):
        var owner = ents[ei]
        var sp_opt = world.get_ptr_mut[SequencePlayerComponent](owner)
        if not sp_opt:
            continue
        ref sp = sp_opt.value()[unsafe_offset=0]
        if not sp.playing:
            continue
        var prev_t = sp.playhead_sec
        var dur = max(Float32(0.05), sp.sequence.duration_sec)
        var next_t = prev_t + dt * sp.speed
        var wrapped = False
        if next_t >= dur:
            if sp.looping:
                next_t = next_t - dur
                wrapped = True
            else:
                next_t = dur
                sp.playing = False
                sp.finished = True
        elif next_t < Float32(0.0):
            next_t = Float32(0.0)
        sp.playhead_sec = next_t
        sp.curve_names.clear()
        sp.curve_channels.clear()
        sp.curve_values.clear()
        sp.has_camera = False

        var n_tracks = len(sp.sequence.tracks)
        for ti in range(n_tracks):
            ref tr = sp.sequence.tracks[ti]
            if tr.muted or len(tr.keyframes) == 0:
                continue
            # Emit labeled keyframe cue markers crossed on this step
            if ev_opt:
                for ki in range(len(tr.keyframes)):
                    ref kf = tr.keyframes[ki]
                    if kf.label.byte_length() == 0:
                        continue
                    var crossed = (kf.time_sec > prev_t and kf.time_sec <= next_t) or (
                        wrapped and (kf.time_sec > prev_t or kf.time_sec <= next_t)
                    ) or (prev_t == Float32(0.0) and kf.time_sec == Float32(0.0) and next_t > Float32(0.0))
                    if crossed:
                        _ = ev_opt.value()[unsafe_offset=0].events.send(
                            SequenceEventRecord(owner, tr.name, kf.label, kf.time_sec)
                        )

            var br = _find_bracket(tr.keyframes, next_t)
            var k0 = br[0]
            var k1 = br[1]
            var alpha = br[2]
            ref a = tr.keyframes[k0]
            ref b = tr.keyframes[k1]
            var s = Float32(0.0) if a.interp == SEQ_INTERP_STEP else (
                _seq_smoothstep(alpha) if a.interp == SEQ_INTERP_BEZIER else alpha
            )

            if tr.kind == SEQ_TRACK_CAMERA_CUT:
                sp.has_camera = True
                sp.cam_eye = Vec3(
                    a.v0 + (b.v0 - a.v0) * s,
                    a.v1 + (b.v1 - a.v1) * s,
                    a.v2 + (b.v2 - a.v2) * s,
                )
                sp.cam_target = Vec3(
                    a.v3 + (b.v3 - a.v3) * s,
                    a.v4 + (b.v4 - a.v4) * s,
                    a.v5 + (b.v5 - a.v5) * s,
                )
                sp.cam_fov_deg = a.fov_deg + (b.fov_deg - a.fov_deg) * s
                sp.cam_blend_sec = a.blend_sec
                sp.cam_blend_curve = a.blend_curve
                sp.cam_priority = a.priority
                sp.cam_target_vcam_id = a.target_vcam_id
            elif tr.kind == SEQ_TRACK_ENTITY_TRS:
                var target = sp._resolve_target_entity(owner, tr.target_entity_id)
                var lt_opt = world.get_ptr_mut[LocalTransform](target)
                if lt_opt:
                    lt_opt.value()[unsafe_offset=0].translation = Vec3(
                        a.v0 + (b.v0 - a.v0) * s,
                        a.v1 + (b.v1 - a.v1) * s,
                        a.v2 + (b.v2 - a.v2) * s,
                    )
                    var qa = _seq_quat_from_euler_deg(a.rot_x, a.rot_y, a.rot_z)
                    var qb = _seq_quat_from_euler_deg(b.rot_x, b.rot_y, b.rot_z)
                    lt_opt.value()[unsafe_offset=0].rotation = qa.slerp(qb, s)
                    lt_opt.value()[unsafe_offset=0].scale = Vec3(
                        a.v3 + (b.v3 - a.v3) * s,
                        a.v4 + (b.v4 - a.v4) * s,
                        a.v5 + (b.v5 - a.v5) * s,
                    )
            elif tr.kind == SEQ_TRACK_FLOAT_CURVE:
                var val: Float32
                if a.interp == SEQ_INTERP_BEZIER and k0 != k1:
                    val = _seq_hermite(a.v0, b.v0, a.v2, b.v1, alpha)
                else:
                    val = a.v0 + (b.v0 - a.v0) * s
                sp.curve_names.append(tr.name)
                sp.curve_channels.append(tr.name)
                sp.curve_values.append(val)

        # Evaluate `.flseq` v3 `curve_tracks`
        for ci in range(len(sp.sequence.curve_tracks)):
            ref ct = sp.sequence.curve_tracks[ci]
            if ct.muted or len(ct.keyframes) == 0:
                continue
            sp.curve_names.append(ct.name)
            sp.curve_channels.append(ct.channel)
            sp.curve_values.append(ct.evaluate_at(next_t))


struct SequencePlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers `SequencePlayerComponent`, `SequenceEventsResource`, and `STAGE_UPDATE` playback."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        _ = app.world.register_component[SequencePlayerComponent]()
        if not app.resources.has[SequenceEventsResource]():
            app.insert_resource[SequenceEventsResource](SequenceEventsResource())
        if app.has_system(STAGE_UPDATE, "flint.scene.sequencer"):
            return
        app.add_event_swap_hook(_swap_sequence_events)
        var b_seq = app.world.bit_for[SequencePlayerComponent]()
        var b_lt = app.world.bit_for[LocalTransform]()
        var r_reads = List[UInt64]()
        r_reads.append(FrameTime.RESOURCE_ID)
        var r_writes = List[UInt64]()
        r_writes.append(SequenceEventsResource.RESOURCE_ID)
        _ = app.add_system(
            STAGE_UPDATE,
            "flint.scene.sequencer",
            _sys_sequence_player_update,
            reads=b_seq,
            writes=b_seq.union(b_lt),
            exclusive=False,
            res_reads=r_reads,
            res_writes=r_writes,
        )
