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

comptime SEQ_CAM_BLEND_CUT: UInt8 = 0
comptime SEQ_CAM_BLEND_LINEAR: UInt8 = 1
comptime SEQ_CAM_BLEND_SMOOTHSTEP: UInt8 = 2
comptime SEQ_CAM_BLEND_EASE_IN: UInt8 = 3
comptime SEQ_CAM_BLEND_EASE_OUT: UInt8 = 4
comptime SEQ_CAM_BLEND_CUBIC_IN_OUT: UInt8 = 5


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
    var keyframes: List[SequenceKeyframe]

    def __init__(
        out self,
        track_id: Int = 0,
        kind: Int = SEQ_TRACK_ENTITY_TRS,
        name: String = "Track",
        target_entity_id: Int = -1,
    ):
        self.track_id = track_id
        self.kind = kind
        self.name = name
        self.target_entity_id = target_entity_id
        self.muted = False
        self.keyframes = List[SequenceKeyframe]()

    def __init__(out self, *, copy: Self):
        self.track_id = copy.track_id
        self.kind = copy.kind
        self.name = copy.name
        self.target_entity_id = copy.target_entity_id
        self.muted = copy.muted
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


struct SequenceAsset(Copyable, Movable):
    """Runtime `.flseq` v2 sequence asset parsed directly from Studio Timeline JSON."""
    var name: String
    var fps: Int
    var duration_sec: Float32
    var tracks: List[SequenceTrack]

    def __init__(out self, name: String = "Sequence", fps: Int = 60, duration_sec: Float32 = 5.0):
        self.name = name
        self.fps = max(1, fps)
        self.duration_sec = max(Float32(0.05), duration_sec)
        self.tracks = List[SequenceTrack]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.fps = copy.fps
        self.duration_sec = copy.duration_sec
        self.tracks = copy.tracks.copy()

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
                var tr = SequenceTrack(tid, kind, tname, teid)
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
    # Evaluated scalar curve outputs (from `SEQ_TRACK_FLOAT_CURVE`)
    var curve_names: List[String]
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
                sp.curve_values.append(val)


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
