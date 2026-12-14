"""ARKit-52 Facial Blendshape & Viseme Lip-Sync Runtime (`flint.anim.facial`).

Provides a 100% Pure-Mojo facial animation stack ready to drive `AaaRenderer` morph targets:
  - Canonical 52 ARKit blendshape indices + bidirectional name table.
  - 15 Oculus/MPEG-4 speech visemes mapped to ARKit-52 jaw/mouth/cheek targets.
  - Real-time audio-spectrum (`rms`, `low`, `mid`, `high`) & viseme-cue lip-sync solvers.
  - Autonomous natural eye-blink & subtle eye-saccade micro-animation.
  - ECS `FacialRigComponent` + `FacialPlugin` (`STAGE_UPDATE`, `exclusive=False`).
"""
from std.atomic import Atomic, Ordering
from std.collections import Dict, List
from std.math import abs, isfinite, max, min, sqrt
from flint.anim.pose import SkeletonInstance
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FrameTime,
    Resource,
    Resources,
    STAGE_UPDATE,
)
from flint.assets.json import JsonDocument
from flint.assets.model import NativeModel
from flint.audio.server import AudioServer
from flint.core.detmath import PI, det_cos, det_exp, det_sin
from flint.core.ik import angle_axis
from flint.core.jobs import JOB_PRIO_LOW, NO_JOB, JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import (
    Component,
    Entity,
    ParallelCommands,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.ml.audio2face import A2fClip, Audio2Face, morph_name_matches
from flint.scene.transform_hierarchy import SerializableComponent

comptime ARKIT_BLENDSHAPE_COUNT: Int = 52

# Canonical ARKit-52 blendshape channel indices
comptime ARKIT_BROW_DOWN_LEFT: Int = 0
comptime ARKIT_BROW_DOWN_RIGHT: Int = 1
comptime ARKIT_BROW_INNER_UP: Int = 2
comptime ARKIT_BROW_OUTER_UP_LEFT: Int = 3
comptime ARKIT_BROW_OUTER_UP_RIGHT: Int = 4
comptime ARKIT_CHEEK_PUFF: Int = 5
comptime ARKIT_CHEEK_SQUINT_LEFT: Int = 6
comptime ARKIT_CHEEK_SQUINT_RIGHT: Int = 7
comptime ARKIT_EYE_BLINK_LEFT: Int = 8
comptime ARKIT_EYE_BLINK_RIGHT: Int = 9
comptime ARKIT_EYE_LOOK_DOWN_LEFT: Int = 10
comptime ARKIT_EYE_LOOK_DOWN_RIGHT: Int = 11
comptime ARKIT_EYE_LOOK_IN_LEFT: Int = 12
comptime ARKIT_EYE_LOOK_IN_RIGHT: Int = 13
comptime ARKIT_EYE_LOOK_OUT_LEFT: Int = 14
comptime ARKIT_EYE_LOOK_OUT_RIGHT: Int = 15
comptime ARKIT_EYE_LOOK_UP_LEFT: Int = 16
comptime ARKIT_EYE_LOOK_UP_RIGHT: Int = 17
comptime ARKIT_EYE_SQUINT_LEFT: Int = 18
comptime ARKIT_EYE_SQUINT_RIGHT: Int = 19
comptime ARKIT_EYE_WIDE_LEFT: Int = 20
comptime ARKIT_EYE_WIDE_RIGHT: Int = 21
comptime ARKIT_JAW_FORWARD: Int = 22
comptime ARKIT_JAW_LEFT: Int = 23
comptime ARKIT_JAW_OPEN: Int = 24
comptime ARKIT_JAW_RIGHT: Int = 25
comptime ARKIT_MOUTH_CLOSE: Int = 26
comptime ARKIT_MOUTH_DIMPLE_LEFT: Int = 27
comptime ARKIT_MOUTH_DIMPLE_RIGHT: Int = 28
comptime ARKIT_MOUTH_FROWN_LEFT: Int = 29
comptime ARKIT_MOUTH_FROWN_RIGHT: Int = 30
comptime ARKIT_MOUTH_FUNNEL: Int = 31
comptime ARKIT_MOUTH_LEFT: Int = 32
comptime ARKIT_MOUTH_LOWER_DOWN_LEFT: Int = 33
comptime ARKIT_MOUTH_LOWER_DOWN_RIGHT: Int = 34
comptime ARKIT_MOUTH_PRESS_LEFT: Int = 35
comptime ARKIT_MOUTH_PRESS_RIGHT: Int = 36
comptime ARKIT_MOUTH_PUCKER: Int = 37
comptime ARKIT_MOUTH_RIGHT: Int = 38
comptime ARKIT_MOUTH_ROLL_LOWER: Int = 39
comptime ARKIT_MOUTH_ROLL_UPPER: Int = 40
comptime ARKIT_MOUTH_SHRUG_LOWER: Int = 41
comptime ARKIT_MOUTH_SHRUG_UPPER: Int = 42
comptime ARKIT_MOUTH_SMILE_LEFT: Int = 43
comptime ARKIT_MOUTH_SMILE_RIGHT: Int = 44
comptime ARKIT_MOUTH_STRETCH_LEFT: Int = 45
comptime ARKIT_MOUTH_STRETCH_RIGHT: Int = 46
comptime ARKIT_MOUTH_UPPER_UP_LEFT: Int = 47
comptime ARKIT_MOUTH_UPPER_UP_RIGHT: Int = 48
comptime ARKIT_NOSE_SNEER_LEFT: Int = 49
comptime ARKIT_NOSE_SNEER_RIGHT: Int = 50
comptime ARKIT_TONGUE_OUT: Int = 51

# 15 Oculus / MPEG-4 Speech Visemes
comptime VISEME_SIL: Int = 0
comptime VISEME_PP: Int = 1   # p, b, m
comptime VISEME_FF: Int = 2   # f, v
comptime VISEME_TH: Int = 3   # th
comptime VISEME_DD: Int = 4   # t, d
comptime VISEME_KK: Int = 5   # k, g
comptime VISEME_CH: Int = 6   # ch, j, sh
comptime VISEME_SS: Int = 7   # s, z
comptime VISEME_NN: Int = 8   # n, l
comptime VISEME_RR: Int = 9   # r
comptime VISEME_AA: Int = 10  # a (father)
comptime VISEME_EE: Int = 11  # e (bed)
comptime VISEME_IH: Int = 12  # i (sit)
comptime VISEME_OH: Int = 13  # o (go)
comptime VISEME_OU: Int = 14  # u (boot)
comptime VISEME_COUNT: Int = 15


def arkit_blendshape_names() -> List[String]:
    """Returns all 52 canonical ARKit blendshape names in index order."""
    return [
        String("browDownLeft"), String("browDownRight"), String("browInnerUp"),
        String("browOuterUpLeft"), String("browOuterUpRight"), String("cheekPuff"),
        String("cheekSquintLeft"), String("cheekSquintRight"), String("eyeBlinkLeft"),
        String("eyeBlinkRight"), String("eyeLookDownLeft"), String("eyeLookDownRight"),
        String("eyeLookInLeft"), String("eyeLookInRight"), String("eyeLookOutLeft"),
        String("eyeLookOutRight"), String("eyeLookUpLeft"), String("eyeLookUpRight"),
        String("eyeSquintLeft"), String("eyeSquintRight"), String("eyeWideLeft"),
        String("eyeWideRight"), String("jawForward"), String("jawLeft"),
        String("jawOpen"), String("jawRight"), String("mouthClose"),
        String("mouthDimpleLeft"), String("mouthDimpleRight"), String("mouthFrownLeft"),
        String("mouthFrownRight"), String("mouthFunnel"), String("mouthLeft"),
        String("mouthLowerDownLeft"), String("mouthLowerDownRight"), String("mouthPressLeft"),
        String("mouthPressRight"), String("mouthPucker"), String("mouthRight"),
        String("mouthRollLower"), String("mouthRollUpper"), String("mouthShrugLower"),
        String("mouthShrugUpper"), String("mouthSmileLeft"), String("mouthSmileRight"),
        String("mouthStretchLeft"), String("mouthStretchRight"), String("mouthUpperUpLeft"),
        String("mouthUpperUpRight"), String("noseSneerLeft"), String("noseSneerRight"),
        String("tongueOut"),
    ]


def arkit_blendshape_index(name: String) -> Int:
    """Finds canonical ARKit-52 channel index for `name`, or `-1` if unknown."""
    var names = arkit_blendshape_names()
    for i in range(len(names)):
        if names[i] == name:
            return i
    return -1


@always_inline
def _f_clamp01(v: Float32) -> Float32:
    if not isfinite(v):
        return Float32(0.0)
    return max(Float32(0.0), min(Float32(1.0), v))


@fieldwise_init
struct VisemeCue(Copyable, ImplicitlyCopyable, Movable):
    """Timed phoneme/viseme cue with anticipatory/carryover coarticulation window."""
    var viseme_id: Int
    var start_sec: Float32
    var duration_sec: Float32
    var strength: Float32
    var lead_in_sec: Float32
    var trail_out_sec: Float32

    @staticmethod
    def make(
        viseme_id: Int,
        start_sec: Float32,
        duration_sec: Float32 = 0.12,
        strength: Float32 = 1.0,
        coarticulation_sec: Float32 = 0.045,
    ) -> Self:
        return Self(
            viseme_id=max(0, min(VISEME_COUNT - 1, viseme_id)),
            start_sec=max(Float32(0.0), start_sec),
            duration_sec=max(Float32(0.02), duration_sec),
            strength=_f_clamp01(strength),
            lead_in_sec=max(Float32(0.005), coarticulation_sec),
            trail_out_sec=max(Float32(0.005), coarticulation_sec),
        )

    def weight_at(self, t: Float32) -> Float32:
        """Smooth C^1 raised-cosine coarticulation envelope over `[start - lead_in, start + dur + trail_out]`."""
        var t0 = self.start_sec - self.lead_in_sec
        var t1 = self.start_sec
        var t2 = self.start_sec + self.duration_sec
        var t3 = t2 + self.trail_out_sec
        if t <= t0 or t >= t3:
            return Float32(0.0)
        if t < t1:
            var u = (t - t0) / max(Float32(1.0e-4), self.lead_in_sec)
            return self.strength * Float32(0.5) * (Float32(1.0) - det_cos(PI * u))
        if t <= t2:
            return self.strength
        var u = (t - t2) / max(Float32(1.0e-4), self.trail_out_sec)
        return self.strength * Float32(0.5) * (Float32(1.0) + det_cos(PI * u))


def _accumulate_viseme_to_arkit(
    viseme_id: Int, strength: Float32, mut out_weights: Array[Float32, ARKIT_BLENDSHAPE_COUNT]
):
    """Accumulates one MPEG-4/Oculus viseme (all 15 distinct shapes) into ARKit-52 channels."""
    var s = _f_clamp01(strength)
    if s <= Float32(1.0e-4) or viseme_id == VISEME_SIL:
        return
    var v = viseme_id
    if v == VISEME_PP:
        out_weights[ARKIT_MOUTH_CLOSE] = max(out_weights[ARKIT_MOUTH_CLOSE], s * Float32(0.88))
        out_weights[ARKIT_MOUTH_PRESS_LEFT] = max(out_weights[ARKIT_MOUTH_PRESS_LEFT], s * Float32(0.74))
        out_weights[ARKIT_MOUTH_PRESS_RIGHT] = max(out_weights[ARKIT_MOUTH_PRESS_RIGHT], s * Float32(0.74))
    elif v == VISEME_FF:
        out_weights[ARKIT_MOUTH_ROLL_LOWER] = max(out_weights[ARKIT_MOUTH_ROLL_LOWER], s * Float32(0.68))
        out_weights[ARKIT_MOUTH_UPPER_UP_LEFT] = max(out_weights[ARKIT_MOUTH_UPPER_UP_LEFT], s * Float32(0.38))
        out_weights[ARKIT_MOUTH_UPPER_UP_RIGHT] = max(out_weights[ARKIT_MOUTH_UPPER_UP_RIGHT], s * Float32(0.38))
    elif v == VISEME_TH:
        out_weights[ARKIT_JAW_OPEN] = max(out_weights[ARKIT_JAW_OPEN], s * Float32(0.25))
        out_weights[ARKIT_TONGUE_OUT] = max(out_weights[ARKIT_TONGUE_OUT], s * Float32(0.50))
    elif v == VISEME_DD:
        out_weights[ARKIT_JAW_OPEN] = max(out_weights[ARKIT_JAW_OPEN], s * Float32(0.32))
        out_weights[ARKIT_MOUTH_LOWER_DOWN_LEFT] = max(out_weights[ARKIT_MOUTH_LOWER_DOWN_LEFT], s * Float32(0.28))
        out_weights[ARKIT_MOUTH_LOWER_DOWN_RIGHT] = max(out_weights[ARKIT_MOUTH_LOWER_DOWN_RIGHT], s * Float32(0.28))
    elif v == VISEME_KK:
        out_weights[ARKIT_JAW_OPEN] = max(out_weights[ARKIT_JAW_OPEN], s * Float32(0.42))
        out_weights[ARKIT_MOUTH_STRETCH_LEFT] = max(out_weights[ARKIT_MOUTH_STRETCH_LEFT], s * Float32(0.22))
        out_weights[ARKIT_MOUTH_STRETCH_RIGHT] = max(out_weights[ARKIT_MOUTH_STRETCH_RIGHT], s * Float32(0.22))
    elif v == VISEME_CH:
        out_weights[ARKIT_JAW_OPEN] = max(out_weights[ARKIT_JAW_OPEN], s * Float32(0.24))
        out_weights[ARKIT_MOUTH_FUNNEL] = max(out_weights[ARKIT_MOUTH_FUNNEL], s * Float32(0.68))
        out_weights[ARKIT_MOUTH_PUCKER] = max(out_weights[ARKIT_MOUTH_PUCKER], s * Float32(0.32))
    elif v == VISEME_SS:
        out_weights[ARKIT_JAW_OPEN] = max(out_weights[ARKIT_JAW_OPEN], s * Float32(0.15))
        out_weights[ARKIT_MOUTH_STRETCH_LEFT] = max(out_weights[ARKIT_MOUTH_STRETCH_LEFT], s * Float32(0.58))
        out_weights[ARKIT_MOUTH_STRETCH_RIGHT] = max(out_weights[ARKIT_MOUTH_STRETCH_RIGHT], s * Float32(0.58))
    elif v == VISEME_NN:
        out_weights[ARKIT_JAW_OPEN] = max(out_weights[ARKIT_JAW_OPEN], s * Float32(0.20))
        out_weights[ARKIT_MOUTH_CLOSE] = max(out_weights[ARKIT_MOUTH_CLOSE], s * Float32(0.28))
        out_weights[ARKIT_MOUTH_DIMPLE_LEFT] = max(out_weights[ARKIT_MOUTH_DIMPLE_LEFT], s * Float32(0.30))
        out_weights[ARKIT_MOUTH_DIMPLE_RIGHT] = max(out_weights[ARKIT_MOUTH_DIMPLE_RIGHT], s * Float32(0.30))
    elif v == VISEME_RR:
        out_weights[ARKIT_JAW_OPEN] = max(out_weights[ARKIT_JAW_OPEN], s * Float32(0.26))
        out_weights[ARKIT_MOUTH_FUNNEL] = max(out_weights[ARKIT_MOUTH_FUNNEL], s * Float32(0.52))
        out_weights[ARKIT_MOUTH_SHRUG_LOWER] = max(out_weights[ARKIT_MOUTH_SHRUG_LOWER], s * Float32(0.30))
    elif v == VISEME_AA:
        out_weights[ARKIT_JAW_OPEN] = max(out_weights[ARKIT_JAW_OPEN], s * Float32(0.84))
        out_weights[ARKIT_MOUTH_LOWER_DOWN_LEFT] = max(out_weights[ARKIT_MOUTH_LOWER_DOWN_LEFT], s * Float32(0.45))
        out_weights[ARKIT_MOUTH_LOWER_DOWN_RIGHT] = max(out_weights[ARKIT_MOUTH_LOWER_DOWN_RIGHT], s * Float32(0.45))
    elif v == VISEME_EE:
        out_weights[ARKIT_JAW_OPEN] = max(out_weights[ARKIT_JAW_OPEN], s * Float32(0.30))
        out_weights[ARKIT_MOUTH_SMILE_LEFT] = max(out_weights[ARKIT_MOUTH_SMILE_LEFT], s * Float32(0.60))
        out_weights[ARKIT_MOUTH_SMILE_RIGHT] = max(out_weights[ARKIT_MOUTH_SMILE_RIGHT], s * Float32(0.60))
    elif v == VISEME_IH:
        out_weights[ARKIT_JAW_OPEN] = max(out_weights[ARKIT_JAW_OPEN], s * Float32(0.22))
        out_weights[ARKIT_MOUTH_SMILE_LEFT] = max(out_weights[ARKIT_MOUTH_SMILE_LEFT], s * Float32(0.35))
        out_weights[ARKIT_MOUTH_SMILE_RIGHT] = max(out_weights[ARKIT_MOUTH_SMILE_RIGHT], s * Float32(0.35))
        out_weights[ARKIT_MOUTH_STRETCH_LEFT] = max(out_weights[ARKIT_MOUTH_STRETCH_LEFT], s * Float32(0.28))
        out_weights[ARKIT_MOUTH_STRETCH_RIGHT] = max(out_weights[ARKIT_MOUTH_STRETCH_RIGHT], s * Float32(0.28))
    elif v == VISEME_OH:
        out_weights[ARKIT_JAW_OPEN] = max(out_weights[ARKIT_JAW_OPEN], s * Float32(0.55))
        out_weights[ARKIT_MOUTH_FUNNEL] = max(out_weights[ARKIT_MOUTH_FUNNEL], s * Float32(0.80))
    elif v == VISEME_OU:
        out_weights[ARKIT_JAW_OPEN] = max(out_weights[ARKIT_JAW_OPEN], s * Float32(0.20))
        out_weights[ARKIT_MOUTH_PUCKER] = max(out_weights[ARKIT_MOUTH_PUCKER], s * Float32(0.92))


struct A2fQueuedFrame(Copyable, Movable):
    """Single queued Audio2Face output frame for smooth sub-frame playback."""
    var arkit52: List[Float32]
    var tongue: List[Float32]
    var jaw_mat: List[Float32]
    var eyes_deg: List[Float32]
    var blend: Float32

    def __init__(out self):
        self.arkit52 = List[Float32](length=ARKIT_BLENDSHAPE_COUNT, fill=Float32(0.0))
        self.tongue = List[Float32]()
        self.jaw_mat = List[Float32]()
        self.eyes_deg = List[Float32]()
        self.blend = Float32(1.0)

    def __init__(
        out self,
        var arkit52: List[Float32],
        var tongue: List[Float32],
        var jaw_mat: List[Float32],
        var eyes_deg: List[Float32],
        blend: Float32 = Float32(1.0),
    ):
        self.arkit52 = arkit52^
        self.tongue = tongue^
        self.jaw_mat = jaw_mat^
        self.eyes_deg = eyes_deg^
        self.blend = _f_clamp01(blend)

    def __init__(out self, *, copy: Self):
        self.arkit52 = copy.arkit52.copy()
        self.tongue = copy.tongue.copy()
        self.jaw_mat = copy.jaw_mat.copy()
        self.eyes_deg = copy.eyes_deg.copy()
        self.blend = copy.blend


struct FacialRigComponent(SerializableComponent):
    """ARKit-52 coarticulated facial blendshape + hybrid jaw/eye bone controller with
    15-viseme spectral/PCM audio lip-sync, lookahead coarticulation, expression-conflict
    clamping, and `NativeNode.morph_weights` / `SkeletonInstance` runtime sync."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.FacialRigComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "FacialRigComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("AFAC")
    comptime SCHEMA_VERSION: Int = 1

    var weights: Array[Float32, ARKIT_BLENDSHAPE_COUNT]
    var expression_targets: Array[Float32, ARKIT_BLENDSHAPE_COUNT]
    var lip_sync_weights: Array[Float32, ARKIT_BLENDSHAPE_COUNT]
    var viseme_cues: List[VisemeCue]
    var cue_clock: Float32
    var active_viseme: Int
    var viseme_strength: Float32
    var smoothing_hz: Float32
    var auto_blink: Bool
    var blink_interval_sec: Float32
    var blink_timer: Float32
    var blink_phase: Float32  # > 0 while currently blinking (0..0.18s)
    var auto_saccades: Bool
    var saccade_time: Float32
    var audio_bus_drive: Bool
    var audio_prev_rms: Float32
    # Hybrid skeleton bone & morph-node bindings
    var target_morph_node: Int
    var jaw_bone_node: Int
    var left_eye_bone_node: Int
    var right_eye_bone_node: Int
    var jaw_max_open_rad: Float32
    var eye_max_yaw_rad: Float32
    var eye_max_pitch_rad: Float32
    var mesh_to_arkit_map: List[Int]
    # Neural Audio2Face-3D tongue / jaw-transform / eye-angle outputs
    var a2f_tongue_weights: List[Float32]
    var a2f_has_jaw_mat: Bool
    var a2f_jaw_rotation: Quat
    var a2f_jaw_translation: Vec3
    var a2f_has_eye_angles: Bool
    var a2f_right_eye_deg: Vec3
    var a2f_left_eye_deg: Vec3
    # Audio2Face intermediate-frame FIFO queue & sub-frame cursor
    var a2f_queue: List[A2fQueuedFrame]
    var a2f_queue_head: Int
    var clip_time_sec: Float32
    var a2f_clip_fps: Float32
    var a2f_frames_stepped: Int

    def __init__(out self):
        self.weights = Array[Float32, ARKIT_BLENDSHAPE_COUNT](fill=Float32(0.0))
        self.expression_targets = Array[Float32, ARKIT_BLENDSHAPE_COUNT](fill=Float32(0.0))
        self.lip_sync_weights = Array[Float32, ARKIT_BLENDSHAPE_COUNT](fill=Float32(0.0))
        self.viseme_cues = List[VisemeCue]()
        self.cue_clock = Float32(0.0)
        self.active_viseme = VISEME_SIL
        self.viseme_strength = Float32(0.0)
        self.smoothing_hz = Float32(18.0)
        self.auto_blink = True
        self.blink_interval_sec = Float32(3.4)
        self.blink_timer = Float32(0.0)
        self.blink_phase = Float32(-1.0)
        self.auto_saccades = True
        self.saccade_time = Float32(0.0)
        self.audio_bus_drive = False
        self.audio_prev_rms = Float32(0.0)
        self.target_morph_node = 0
        self.jaw_bone_node = -1
        self.left_eye_bone_node = -1
        self.right_eye_bone_node = -1
        self.jaw_max_open_rad = Float32(0.38)
        self.eye_max_yaw_rad = Float32(0.35)
        self.eye_max_pitch_rad = Float32(0.25)
        self.mesh_to_arkit_map = List[Int]()
        self.a2f_tongue_weights = List[Float32]()
        self.a2f_has_jaw_mat = False
        self.a2f_jaw_rotation = Quat.identity()
        self.a2f_jaw_translation = Vec3()
        self.a2f_has_eye_angles = False
        self.a2f_right_eye_deg = Vec3()
        self.a2f_left_eye_deg = Vec3()
        self.a2f_queue = List[A2fQueuedFrame]()
        self.a2f_queue_head = 0
        self.clip_time_sec = Float32(0.0)
        self.a2f_clip_fps = Float32(30.0)
        self.a2f_frames_stepped = 0

    def __init__(out self, *, copy: Self):
        self.weights = copy.weights.copy()
        self.expression_targets = copy.expression_targets.copy()
        self.lip_sync_weights = copy.lip_sync_weights.copy()
        self.viseme_cues = copy.viseme_cues.copy()
        self.cue_clock = copy.cue_clock
        self.active_viseme = copy.active_viseme
        self.viseme_strength = copy.viseme_strength
        self.smoothing_hz = copy.smoothing_hz
        self.auto_blink = copy.auto_blink
        self.blink_interval_sec = copy.blink_interval_sec
        self.blink_timer = copy.blink_timer
        self.blink_phase = copy.blink_phase
        self.auto_saccades = copy.auto_saccades
        self.saccade_time = copy.saccade_time
        self.audio_bus_drive = copy.audio_bus_drive
        self.audio_prev_rms = copy.audio_prev_rms
        self.target_morph_node = copy.target_morph_node
        self.jaw_bone_node = copy.jaw_bone_node
        self.left_eye_bone_node = copy.left_eye_bone_node
        self.right_eye_bone_node = copy.right_eye_bone_node
        self.jaw_max_open_rad = copy.jaw_max_open_rad
        self.eye_max_yaw_rad = copy.eye_max_yaw_rad
        self.eye_max_pitch_rad = copy.eye_max_pitch_rad
        self.mesh_to_arkit_map = copy.mesh_to_arkit_map.copy()
        self.a2f_tongue_weights = copy.a2f_tongue_weights.copy()
        self.a2f_has_jaw_mat = copy.a2f_has_jaw_mat
        self.a2f_jaw_rotation = copy.a2f_jaw_rotation
        self.a2f_jaw_translation = copy.a2f_jaw_translation
        self.a2f_has_eye_angles = copy.a2f_has_eye_angles
        self.a2f_right_eye_deg = copy.a2f_right_eye_deg
        self.a2f_left_eye_deg = copy.a2f_left_eye_deg
        self.a2f_queue = copy.a2f_queue.copy()
        self.a2f_queue_head = copy.a2f_queue_head
        self.clip_time_sec = copy.clip_time_sec
        self.a2f_clip_fps = copy.a2f_clip_fps
        self.a2f_frames_stepped = copy.a2f_frames_stepped

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.active_viseme)
        out.f32(self.viseme_strength)
        out.f32(self.smoothing_hz)
        out.boolean(self.auto_blink)
        out.f32(self.blink_interval_sec)
        out.boolean(self.auto_saccades)
        out.boolean(self.audio_bus_drive)
        out.integer(self.target_morph_node)
        out.integer(self.jaw_bone_node)
        out.integer(self.left_eye_bone_node)
        out.integer(self.right_eye_bone_node)
        out.f32(self.jaw_max_open_rad)
        out.f32(self.eye_max_yaw_rad)
        out.f32(self.eye_max_pitch_rad)
        for i in range(ARKIT_BLENDSHAPE_COUNT):
            out.f32(self.expression_targets[i])
        out.u32(UInt32(len(self.mesh_to_arkit_map)))
        for i in range(len(self.mesh_to_arkit_map)):
            out.integer(self.mesh_to_arkit_map[i])

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var out = Self()
        out.active_viseme = reader.integer()
        out.viseme_strength = reader.f32()
        out.smoothing_hz = reader.f32()
        out.auto_blink = reader.boolean()
        out.blink_interval_sec = reader.f32()
        out.auto_saccades = reader.boolean()
        out.audio_bus_drive = reader.boolean()
        out.target_morph_node = reader.integer()
        out.jaw_bone_node = reader.integer()
        out.left_eye_bone_node = reader.integer()
        out.right_eye_bone_node = reader.integer()
        out.jaw_max_open_rad = reader.f32()
        out.eye_max_yaw_rad = reader.f32()
        out.eye_max_pitch_rad = reader.f32()
        for i in range(ARKIT_BLENDSHAPE_COUNT):
            out.expression_targets[i] = reader.f32()
        var n_map = Int(reader.u32())
        if reader.failed or n_map < 0 or n_map > 1024:
            raise Error("FacialRigComponent: invalid mesh_to_arkit_map length")
        for _ in range(n_map):
            out.mesh_to_arkit_map.append(reader.integer())
        if reader.failed:
            raise Error("FacialRigComponent: truncated binary blob")
        out._rebuild_viseme_targets()
        return out^

    def write_json(self) -> String:
        return (
            "{\"active_viseme\": " + String(self.active_viseme)
            + ", \"viseme_strength\": " + String(Float64(self.viseme_strength))
            + ", \"smoothing_hz\": " + String(Float64(self.smoothing_hz))
            + ", \"auto_blink\": " + ("true" if self.auto_blink else "false")
            + ", \"auto_saccades\": " + ("true" if self.auto_saccades else "false")
            + ", \"audio_bus_drive\": " + ("true" if self.audio_bus_drive else "false")
            + ", \"target_morph_node\": " + String(self.target_morph_node)
            + ", \"jaw_bone_node\": " + String(self.jaw_bone_node)
            + ", \"left_eye_bone_node\": " + String(self.left_eye_bone_node)
            + ", \"right_eye_bone_node\": " + String(self.right_eye_bone_node)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var out = Self()
        out.active_viseme = doc.integer(doc.object_get(node, "active_viseme"), VISEME_SIL)
        out.viseme_strength = Float32(doc.number(doc.object_get(node, "viseme_strength"), 0.0))
        out.smoothing_hz = Float32(doc.number(doc.object_get(node, "smoothing_hz"), 18.0))
        out.auto_blink = doc.boolean(doc.object_get(node, "auto_blink"), True)
        out.auto_saccades = doc.boolean(doc.object_get(node, "auto_saccades"), True)
        out.audio_bus_drive = doc.boolean(doc.object_get(node, "audio_bus_drive"), False)
        out.target_morph_node = doc.integer(doc.object_get(node, "target_morph_node"), 0)
        out.jaw_bone_node = doc.integer(doc.object_get(node, "jaw_bone_node"), -1)
        out.left_eye_bone_node = doc.integer(doc.object_get(node, "left_eye_bone_node"), -1)
        out.right_eye_bone_node = doc.integer(doc.object_get(node, "right_eye_bone_node"), -1)
        out._rebuild_viseme_targets()
        return out^

    def bind_model_morph_map(mut self, model: NativeModel):
        """Auto-maps `model.morph_names` onto canonical ARKit-52 indices."""
        self.mesh_to_arkit_map.clear()
        for i in range(len(model.morph_names)):
            self.mesh_to_arkit_map.append(arkit_blendshape_index(model.morph_names[i]))

    def set_expression(mut self, channel: Int, weight: Float32):
        if channel >= 0 and channel < ARKIT_BLENDSHAPE_COUNT:
            self.expression_targets[channel] = _f_clamp01(weight)

    def set_viseme(mut self, viseme_id: Int, strength: Float32 = 1.0):
        self.active_viseme = max(0, min(VISEME_COUNT - 1, viseme_id))
        self.viseme_strength = _f_clamp01(strength)
        self._rebuild_viseme_targets()

    def enqueue_viseme_cue(mut self, cue: VisemeCue):
        self.viseme_cues.append(cue)

    def clear_viseme_cues(mut self):
        self.viseme_cues.clear()
        self.cue_clock = Float32(0.0)

    def drive_lip_sync_from_spectrum(
        mut self,
        rms: Float32,
        low_band: Float32,
        mid_low_band: Float32,
        mid_high_band: Float32,
        high_band: Float32,
        zero_crossing_rate: Float32 = 0.15,
        onset_flux: Float32 = 0.0,
    ):
        """Full 15-viseme spectral/formant/ZCR/flux lip-sync classifier covering all 15 MPEG-4 visemes."""
        var energy = _f_clamp01(rms * Float32(2.8))
        var flux = max(Float32(0.0), onset_flux if onset_flux > Float32(0.0) else (rms - self.audio_prev_rms))
        self.audio_prev_rms = rms
        if energy < Float32(0.035):
            self.set_viseme(VISEME_SIL, Float32(0.0))
            return

        var total_b = max(Float32(1.0e-5), low_band + mid_low_band + mid_high_band + high_band)
        var r_lo = low_band / total_b
        var r_ml = mid_low_band / total_b
        var r_mh = mid_high_band / total_b
        var r_hi = high_band / total_b

        # Plosives & stops (sharp transient onset flux)
        if flux > Float32(0.18):
            if r_lo >= r_mh and r_lo >= r_hi:
                self.set_viseme(VISEME_PP, energy)
            elif r_hi > r_ml:
                self.set_viseme(VISEME_DD, energy)
            else:
                self.set_viseme(VISEME_KK, energy)
            return

        # Fricatives & sibilants (high ZCR / high spectral centroid)
        if zero_crossing_rate > Float32(0.45) or r_hi > Float32(0.42):
            if r_hi > Float32(0.58) and zero_crossing_rate > Float32(0.55):
                self.set_viseme(VISEME_SS, energy)
            elif r_mh > r_ml:
                self.set_viseme(VISEME_CH, energy)
            elif zero_crossing_rate > Float32(0.48):
                self.set_viseme(VISEME_FF, energy)
            else:
                self.set_viseme(VISEME_TH, energy)
            return

        # Nasals & liquids (low-energy smooth mid-low / low resonance)
        if energy < Float32(0.28) and zero_crossing_rate < Float32(0.12):
            if r_lo > Float32(0.48):
                self.set_viseme(VISEME_NN, energy)
            else:
                self.set_viseme(VISEME_RR, energy)
            return

        # Vowels (F1/F2 formant ratios across low / mid_low / mid_high)
        if r_lo > Float32(0.50):
            if r_ml < Float32(0.22):
                self.set_viseme(VISEME_OU, energy)
            else:
                self.set_viseme(VISEME_OH, energy)
        elif r_mh > Float32(0.38):
            if r_lo < Float32(0.20):
                self.set_viseme(VISEME_IH, energy)
            else:
                self.set_viseme(VISEME_EE, energy)
        else:
            self.set_viseme(VISEME_AA, energy)

    def drive_lip_sync_from_audio(
        mut self, rms: Float32, low_band: Float32, mid_band: Float32, high_band: Float32
    ):
        """Maps real-time 3-band voice energy (`rms`, `low`, `mid`, `high` in `0..1`) onto speech visemes."""
        var energy = _f_clamp01(rms * Float32(2.8))
        if energy < Float32(0.04):
            self.set_viseme(VISEME_SIL, Float32(0.0))
            return
        var zcr = min(Float32(0.8), high_band / max(Float32(0.05), low_band + mid_band + high_band))
        self.drive_lip_sync_from_spectrum(
            rms,
            low_band,
            mid_band * Float32(0.55),
            mid_band * Float32(0.45),
            high_band,
            zcr,
            Float32(0.0),
        )

    def drive_lip_sync_from_pcm(mut self, samples: List[Float32], sample_rate_hz: Float32 = 48000.0):
        """Computes RMS, 4-band spectral energy (Goertzel formants), zero-crossing rate,
        and onset flux directly from raw PCM audio samples."""
        var n = len(samples)
        if n == 0:
            self.set_viseme(VISEME_SIL, Float32(0.0))
            return
        var sum_sq = Float32(0.0)
        var zc = 0
        # 4 Goertzel bins: 300 Hz (low/F1), 900 Hz (mid-low), 2200 Hz (mid-high/F2), 5200 Hz (high/fricative)
        var freqs: Array[Float32, 4] = [Float32(300.0), Float32(900.0), Float32(2200.0), Float32(5200.0)]
        var coeffs = Array[Float32, 4](fill=Float32(0.0))
        var s1 = Array[Float32, 4](fill=Float32(0.0))
        var s2 = Array[Float32, 4](fill=Float32(0.0))
        var inv_sr = Float32(1.0) / max(Float32(8000.0), sample_rate_hz)
        for b in range(4):
            coeffs[b] = Float32(2.0) * det_cos(Float32(2.0) * PI * freqs[b] * inv_sr)
        for i in range(n):
            var x = samples[i]
            sum_sq += x * x
            if i > 0 and ((x >= Float32(0.0)) != (samples[i - 1] >= Float32(0.0))):
                zc += 1
            for b in range(4):
                var s0 = x + coeffs[b] * s1[b] - s2[b]
                s2[b] = s1[b]
                s1[b] = s0
        var rms = sqrt(sum_sq / Float32(n))
        var zcr = Float32(zc) / Float32(max(1, n - 1))
        var bands = Array[Float32, 4](fill=Float32(0.0))
        var inv_n = Float32(1.0) / Float32(n)
        for b in range(4):
            var p = s1[b] * s1[b] + s2[b] * s2[b] - coeffs[b] * s1[b] * s2[b]
            bands[b] = sqrt(max(Float32(0.0), p)) * inv_n
        self.drive_lip_sync_from_spectrum(rms, bands[0], bands[1], bands[2], bands[3], zcr)

    def _rebuild_viseme_targets(mut self):
        for i in range(ARKIT_BLENDSHAPE_COUNT):
            self.lip_sync_weights[i] = Float32(0.0)
        _accumulate_viseme_to_arkit(self.active_viseme, self.viseme_strength, self.lip_sync_weights)

    def _apply_coarticulated_cues(mut self, safe_dt: Float32):
        if len(self.viseme_cues) == 0:
            return
        self.cue_clock += safe_dt
        for i in range(ARKIT_BLENDSHAPE_COUNT):
            self.lip_sync_weights[i] = Float32(0.0)
        var dom_v = VISEME_SIL
        var dom_w = Float32(0.0)
        var any_future = False
        for ci in range(len(self.viseme_cues)):
            ref cue = self.viseme_cues[ci]
            var w = cue.weight_at(self.cue_clock)
            if w > Float32(1.0e-4):
                _accumulate_viseme_to_arkit(cue.viseme_id, w, self.lip_sync_weights)
                if w > dom_w:
                    dom_w = w
                    dom_v = cue.viseme_id
            if self.cue_clock < cue.start_sec + cue.duration_sec + cue.trail_out_sec:
                any_future = True
        self.active_viseme = dom_v
        self.viseme_strength = dom_w
        if not any_future:
            self.viseme_cues.clear()
            self.cue_clock = Float32(0.0)

    def step(mut self, dt: Float32):
        """Advances coarticulated visemes, autonomous blinking, eye micro-saccades,
        expression-conflict clamping, and exponential weight smoothing."""
        if not isfinite(dt) or dt <= Float32(0.0):
            return
        var safe_dt = min(Float32(0.1), dt)
        var alpha = Float32(1.0) - det_exp(-max(Float32(1.0), self.smoothing_hz) * safe_dt)

        self._apply_coarticulated_cues(safe_dt)

        var blink_w = Float32(0.0)
        if self.auto_blink:
            if self.blink_phase >= Float32(0.0):
                self.blink_phase += safe_dt
                if self.blink_phase < Float32(0.06):
                    blink_w = self.blink_phase / Float32(0.06)
                elif self.blink_phase < Float32(0.18):
                    blink_w = Float32(1.0) - (self.blink_phase - Float32(0.06)) / Float32(0.12)
                else:
                    self.blink_phase = Float32(-1.0)
                    self.blink_timer = Float32(0.0)
            else:
                self.blink_timer += safe_dt
                if self.blink_timer >= max(Float32(0.5), self.blink_interval_sec):
                    self.blink_phase = Float32(0.0)

        var sac_x = Float32(0.0)
        var sac_y = Float32(0.0)
        if self.auto_saccades:
            self.saccade_time += safe_dt
            sac_x = det_sin(self.saccade_time * Float32(1.37)) * Float32(0.08)
            sac_y = det_sin(self.saccade_time * Float32(0.83) + Float32(1.1)) * Float32(0.05)

        # Expression-conflict clamping (bilabial closure suppresses jaw open; blink suppresses eye wide)
        var close_supp = _f_clamp01(self.lip_sync_weights[ARKIT_MOUTH_CLOSE])
        for i in range(ARKIT_BLENDSHAPE_COUNT):
            var expr = self.expression_targets[i]
            var lip = self.lip_sync_weights[i]
            if i == ARKIT_JAW_OPEN:
                expr *= Float32(1.0) - close_supp * Float32(0.85)
                lip *= Float32(1.0) - close_supp * Float32(0.85)
            elif i == ARKIT_EYE_WIDE_LEFT or i == ARKIT_EYE_WIDE_RIGHT:
                expr *= Float32(1.0) - blink_w
            var tgt = _f_clamp01(expr + lip)
            if i == ARKIT_EYE_BLINK_LEFT or i == ARKIT_EYE_BLINK_RIGHT:
                tgt = max(tgt, blink_w)
            elif i == ARKIT_EYE_LOOK_OUT_LEFT or i == ARKIT_EYE_LOOK_IN_RIGHT:
                tgt = max(tgt, max(Float32(0.0), sac_x))
            elif i == ARKIT_EYE_LOOK_IN_LEFT or i == ARKIT_EYE_LOOK_OUT_RIGHT:
                tgt = max(tgt, max(Float32(0.0), -sac_x))
            elif i == ARKIT_EYE_LOOK_UP_LEFT or i == ARKIT_EYE_LOOK_UP_RIGHT:
                tgt = max(tgt, max(Float32(0.0), sac_y))
            elif i == ARKIT_EYE_LOOK_DOWN_LEFT or i == ARKIT_EYE_LOOK_DOWN_RIGHT:
                tgt = max(tgt, max(Float32(0.0), -sac_y))
            self.weights[i] = self.weights[i] + (tgt - self.weights[i]) * alpha

    def write_morph_weights(self, mut out_weights: List[Float32], mesh_to_arkit_map: List[Int]):
        """Maps ARKit-52 weights into a mesh's morph target array (pass empty map for direct 0..N mapping)."""
        if len(mesh_to_arkit_map) == 0:
            var n = min(len(out_weights), ARKIT_BLENDSHAPE_COUNT)
            for i in range(n):
                out_weights[i] = self.weights[i]
            return
        var n = min(len(out_weights), len(mesh_to_arkit_map))
        for i in range(n):
            var ch = mesh_to_arkit_map[i]
            out_weights[i] = self.weights[ch] if (ch >= 0 and ch < ARKIT_BLENDSHAPE_COUNT) else Float32(0.0)

    def apply_a2f_frame(
        mut self,
        arkit52: List[Float32],
        blend: Float32 = Float32(1.0),
        tongue: List[Float32] = List[Float32](),
        jaw_mat: List[Float32] = List[Float32](),
        eyes_deg: List[Float32] = List[Float32](),
    ):
        """Applies one Audio2Face-3D frame (ARKit-52 skin, tongue, 4x4 jaw transform, and
        eye-gaze angles in degrees) into `self.lip_sync_weights` and bone overrides."""
        var b = _f_clamp01(blend)
        var n = min(ARKIT_BLENDSHAPE_COUNT, len(arkit52))
        for i in range(ARKIT_BLENDSHAPE_COUNT):
            self.lip_sync_weights[i] = _f_clamp01(arkit52[i] * b) if i < n else Float32(0.0)
        if len(tongue) > 0:
            self.a2f_tongue_weights.clear()
            var max_tongue = Float32(0.0)
            for ti in range(len(tongue)):
                var tw = _f_clamp01(tongue[ti] * b)
                self.a2f_tongue_weights.append(tw)
                if tw > max_tongue:
                    max_tongue = tw
            self.lip_sync_weights[ARKIT_TONGUE_OUT] = max(
                self.lip_sync_weights[ARKIT_TONGUE_OUT], max_tongue
            )
        if len(jaw_mat) >= 16:
            var q = _quat_from_col_major_mat4(jaw_mat, 0)
            # Blend rotation toward identity by `b`
            var qb = Quat(
                q.x * b,
                q.y * b,
                q.z * b,
                Float32(1.0) + (q.w - Float32(1.0)) * b,
            ).normalized()
            self.a2f_jaw_rotation = qb
            self.a2f_jaw_translation = Vec3(
                jaw_mat[12] * b, jaw_mat[13] * b, jaw_mat[14] * b
            )
            self.a2f_has_jaw_mat = True
        else:
            self.a2f_has_jaw_mat = False
        if len(eyes_deg) >= 6:
            var rx = eyes_deg[0] * b
            var ry = eyes_deg[1] * b
            var lx = eyes_deg[3] * b
            var ly = eyes_deg[4] * b
            self.a2f_right_eye_deg = Vec3(rx, ry, Float32(0.0))
            self.a2f_left_eye_deg = Vec3(lx, ly, Float32(0.0))
            self.a2f_has_eye_angles = True
            # Also reflect eye gaze into ARKit-52 eyeLook* lip_sync channels (normalized by 25 deg)
            var inv_max = Float32(1.0 / 25.0)
            self.lip_sync_weights[ARKIT_EYE_LOOK_IN_LEFT] = max(
                self.lip_sync_weights[ARKIT_EYE_LOOK_IN_LEFT], _f_clamp01(ly * inv_max)
            )
            self.lip_sync_weights[ARKIT_EYE_LOOK_OUT_LEFT] = max(
                self.lip_sync_weights[ARKIT_EYE_LOOK_OUT_LEFT], _f_clamp01(-ly * inv_max)
            )
            self.lip_sync_weights[ARKIT_EYE_LOOK_DOWN_LEFT] = max(
                self.lip_sync_weights[ARKIT_EYE_LOOK_DOWN_LEFT], _f_clamp01(lx * inv_max)
            )
            self.lip_sync_weights[ARKIT_EYE_LOOK_UP_LEFT] = max(
                self.lip_sync_weights[ARKIT_EYE_LOOK_UP_LEFT], _f_clamp01(-lx * inv_max)
            )
            self.lip_sync_weights[ARKIT_EYE_LOOK_OUT_RIGHT] = max(
                self.lip_sync_weights[ARKIT_EYE_LOOK_OUT_RIGHT], _f_clamp01(ry * inv_max)
            )
            self.lip_sync_weights[ARKIT_EYE_LOOK_IN_RIGHT] = max(
                self.lip_sync_weights[ARKIT_EYE_LOOK_IN_RIGHT], _f_clamp01(-ry * inv_max)
            )
            self.lip_sync_weights[ARKIT_EYE_LOOK_DOWN_RIGHT] = max(
                self.lip_sync_weights[ARKIT_EYE_LOOK_DOWN_RIGHT], _f_clamp01(rx * inv_max)
            )
            self.lip_sync_weights[ARKIT_EYE_LOOK_UP_RIGHT] = max(
                self.lip_sync_weights[ARKIT_EYE_LOOK_UP_RIGHT], _f_clamp01(-rx * inv_max)
            )
        else:
            self.a2f_has_eye_angles = False

    def apply_a2f_clip_frame(
        mut self,
        clip: A2fClip,
        frame_idx: Int,
        skin_to_arkit: List[Int],
        blend: Float32 = Float32(1.0),
    ):
        """Extracts frame `frame_idx` from an `A2fClip` and writes skin/tongue/jaw/eye outputs
        into `self.lip_sync_weights` and hybrid jaw/eye bone targets."""
        if frame_idx < 0 or frame_idx >= clip.frames:
            return
        var arkit52 = List[Float32](length=ARKIT_BLENDSHAPE_COUNT, fill=Float32(0.0))
        var ns = len(clip.skin_names)
        if ns == 0 and clip.frames > 0:
            ns = len(clip.skin) // clip.frames
        var skin_base = frame_idx * ns
        if len(skin_to_arkit) >= ns and ns > 0:
            for j in range(ns):
                var ch = skin_to_arkit[j]
                if ch >= 0 and ch < ARKIT_BLENDSHAPE_COUNT and skin_base + j < len(clip.skin):
                    arkit52[ch] = clip.skin[skin_base + j]
        elif len(clip.skin_names) == ns and ns > 0:
            var local_map = _build_a2f_skin_map(clip.skin_names)
            for j in range(ns):
                var ch = local_map[j]
                if ch >= 0 and ch < ARKIT_BLENDSHAPE_COUNT and skin_base + j < len(clip.skin):
                    arkit52[ch] = clip.skin[skin_base + j]
        else:
            var n_copy = min(ARKIT_BLENDSHAPE_COUNT, ns)
            for j in range(n_copy):
                if skin_base + j < len(clip.skin):
                    arkit52[j] = clip.skin[skin_base + j]

        var tongue = List[Float32]()
        var nt = len(clip.tongue_names)
        if nt == 0 and clip.frames > 0 and len(clip.tongue) >= clip.frames:
            nt = len(clip.tongue) // clip.frames
        if nt > 0 and (frame_idx + 1) * nt <= len(clip.tongue):
            for ti in range(nt):
                tongue.append(clip.tongue[frame_idx * nt + ti])

        var jaw_mat = List[Float32]()
        if (frame_idx + 1) * 16 <= len(clip.jaw):
            for k in range(16):
                jaw_mat.append(clip.jaw[frame_idx * 16 + k])

        var eyes_deg = List[Float32]()
        if (frame_idx + 1) * 6 <= len(clip.eyes):
            for k in range(6):
                eyes_deg.append(clip.eyes[frame_idx * 6 + k])

        self.apply_a2f_frame(arkit52, blend, tongue, jaw_mat, eyes_deg)

    def queued_a2f_frames(self) -> Int:
        return max(0, len(self.a2f_queue) - self.a2f_queue_head)

    def clear_a2f_queue(mut self):
        self.a2f_queue.clear()
        self.a2f_queue_head = 0
        self.clip_time_sec = Float32(0.0)

    def enqueue_a2f_clip(
        mut self,
        clip: A2fClip,
        skin_to_arkit: List[Int] = List[Int](),
        blend: Float32 = Float32(1.0),
    ) -> Int:
        """Queues ALL frames `0 .. clip.frames - 1` from an `A2fClip` for smooth sub-frame
        stepping by `step_a2f_queue(dt)` instead of discarding intermediate frames."""
        if clip.frames <= 0:
            return 0
        if clip.fps > 0:
            self.a2f_clip_fps = Float32(clip.fps)
        var ns = len(clip.skin_names)
        if ns == 0:
            ns = len(clip.skin) // clip.frames
        var local_map = List[Int]()
        if len(skin_to_arkit) >= ns and ns > 0:
            local_map = skin_to_arkit.copy()
        elif len(clip.skin_names) == ns and ns > 0:
            local_map = _build_a2f_skin_map(clip.skin_names)
        var nt = len(clip.tongue_names)
        if nt == 0 and len(clip.tongue) >= clip.frames:
            nt = len(clip.tongue) // clip.frames

        for fi in range(clip.frames):
            var arkit52 = List[Float32](length=ARKIT_BLENDSHAPE_COUNT, fill=Float32(0.0))
            var skin_base = fi * ns
            if len(local_map) >= ns and ns > 0:
                for j in range(ns):
                    var ch = local_map[j]
                    if ch >= 0 and ch < ARKIT_BLENDSHAPE_COUNT and skin_base + j < len(clip.skin):
                        arkit52[ch] = clip.skin[skin_base + j]
            else:
                var n_copy = min(ARKIT_BLENDSHAPE_COUNT, ns)
                for j in range(n_copy):
                    if skin_base + j < len(clip.skin):
                        arkit52[j] = clip.skin[skin_base + j]
            var tongue = List[Float32]()
            if nt > 0 and (fi + 1) * nt <= len(clip.tongue):
                for ti in range(nt):
                    tongue.append(clip.tongue[fi * nt + ti])
            var jaw_mat = List[Float32]()
            if (fi + 1) * 16 <= len(clip.jaw):
                for k in range(16):
                    jaw_mat.append(clip.jaw[fi * 16 + k])
            var eyes_deg = List[Float32]()
            if (fi + 1) * 6 <= len(clip.eyes):
                for k in range(6):
                    eyes_deg.append(clip.eyes[fi * 6 + k])
            self.a2f_queue.append(A2fQueuedFrame(arkit52^, tongue^, jaw_mat^, eyes_deg^, blend))

        # Bound queue length to 4 seconds to avoid unbounded lag under extreme bursts
        var max_q = max(60, Int(self.a2f_clip_fps * Float32(4.0)))
        if len(self.a2f_queue) - self.a2f_queue_head > max_q:
            self.a2f_queue_head = len(self.a2f_queue) - max_q
        return clip.frames

    def step_a2f_queue(mut self, dt: Float32) -> Bool:
        """Advances the sub-frame `clip_time_sec` cursor across queued `A2fClip` frames with
        smooth linear interpolation between adjacent frames. Returns `True` if a frame was driven."""
        var avail = len(self.a2f_queue) - self.a2f_queue_head
        if avail <= 0:
            return False
        var safe_dt = max(Float32(0.0), dt) if isfinite(dt) else Float32(0.0)
        var frame_dt = Float32(1.0) / max(Float32(1.0), self.a2f_clip_fps)
        self.clip_time_sec += safe_dt

        while self.clip_time_sec >= frame_dt and self.a2f_queue_head + 1 < len(self.a2f_queue):
            self.clip_time_sec -= frame_dt
            self.a2f_queue_head += 1
            self.a2f_frames_stepped += 1

        var cur_i = self.a2f_queue_head
        var has_next = cur_i + 1 < len(self.a2f_queue)
        if has_next:
            var t = _f_clamp01(self.clip_time_sec / frame_dt)
            var inv_t = Float32(1.0) - t
            ref fa = self.a2f_queue[cur_i]
            ref fb = self.a2f_queue[cur_i + 1]
            var interp_arkit = List[Float32](length=ARKIT_BLENDSHAPE_COUNT, fill=Float32(0.0))
            for k in range(ARKIT_BLENDSHAPE_COUNT):
                var va = fa.arkit52[k] if k < len(fa.arkit52) else Float32(0.0)
                var vb = fb.arkit52[k] if k < len(fb.arkit52) else Float32(0.0)
                interp_arkit[k] = va * inv_t + vb * t
            var interp_tongue = List[Float32]()
            var nt = min(len(fa.tongue), len(fb.tongue))
            for k in range(nt):
                interp_tongue.append(fa.tongue[k] * inv_t + fb.tongue[k] * t)
            var interp_jaw = List[Float32]()
            if len(fa.jaw_mat) >= 16 and len(fb.jaw_mat) >= 16:
                for k in range(16):
                    interp_jaw.append(fa.jaw_mat[k] * inv_t + fb.jaw_mat[k] * t)
            elif len(fa.jaw_mat) >= 16:
                interp_jaw = fa.jaw_mat.copy()
            var interp_eyes = List[Float32]()
            if len(fa.eyes_deg) >= 6 and len(fb.eyes_deg) >= 6:
                for k in range(6):
                    interp_eyes.append(fa.eyes_deg[k] * inv_t + fb.eyes_deg[k] * t)
            elif len(fa.eyes_deg) >= 6:
                interp_eyes = fa.eyes_deg.copy()
            var b_mix = fa.blend * inv_t + fb.blend * t
            self.apply_a2f_frame(interp_arkit, b_mix, interp_tongue, interp_jaw, interp_eyes)
        else:
            var fa = self.a2f_queue[cur_i].copy()
            self.apply_a2f_frame(fa.arkit52, fa.blend, fa.tongue, fa.jaw_mat, fa.eyes_deg)
            if self.clip_time_sec >= frame_dt:
                self.a2f_frames_stepped += 1
                self.a2f_queue.clear()
                self.a2f_queue_head = 0
                self.clip_time_sec = Float32(0.0)

        if self.a2f_queue_head >= 32 and self.a2f_queue_head < len(self.a2f_queue):
            var kept = List[A2fQueuedFrame](capacity=len(self.a2f_queue) - self.a2f_queue_head)
            for k in range(self.a2f_queue_head, len(self.a2f_queue)):
                kept.append(self.a2f_queue[k].copy())
            self.a2f_queue = kept^
            self.a2f_queue_head = 0
        return True

    def apply_to_skeleton(
        self, mut skel: SkeletonInstance, model: NativeModel, additive: Bool = True
    ):
        """Syncs ARKit-52 morphs into `skel.pose.morphs[target_morph_node]` (blending additively
        by default so post-IK corrective morphs are preserved) AND drives hybrid jaw / left-eye /
        right-eye bone rotations from ARKit weights or neural Audio2Face transforms."""
        skel.ensure_topology(model)
        var wrote_bones = False
        comptime DEG_TO_RAD = Float32(0.017453292519943295)
        if self.jaw_bone_node >= 0 and self.jaw_bone_node < skel.pose.count():
            var base_r = model.nodes[self.jaw_bone_node].base_rotation if self.jaw_bone_node < len(model.nodes) else skel.pose.r[self.jaw_bone_node]
            if self.a2f_has_jaw_mat:
                skel.pose.r[self.jaw_bone_node] = (base_r * self.a2f_jaw_rotation).normalized()
                if self.jaw_bone_node < len(model.nodes):
                    skel.pose.t[self.jaw_bone_node] = (
                        model.nodes[self.jaw_bone_node].base_translation + self.a2f_jaw_translation
                    )
            else:
                var jaw_ang = self.weights[ARKIT_JAW_OPEN] * self.jaw_max_open_rad
                var q_jaw = angle_axis(jaw_ang, Vec3(1.0, 0.0, 0.0))
                skel.pose.r[self.jaw_bone_node] = (base_r * q_jaw).normalized()
            wrote_bones = True

        var eye_l_yaw = (
            max(-self.eye_max_yaw_rad, min(self.eye_max_yaw_rad, self.a2f_left_eye_deg.y * DEG_TO_RAD))
            if self.a2f_has_eye_angles
            else (self.weights[ARKIT_EYE_LOOK_IN_LEFT] - self.weights[ARKIT_EYE_LOOK_OUT_LEFT]) * self.eye_max_yaw_rad
        )
        var eye_l_pitch = (
            max(-self.eye_max_pitch_rad, min(self.eye_max_pitch_rad, self.a2f_left_eye_deg.x * DEG_TO_RAD))
            if self.a2f_has_eye_angles
            else (self.weights[ARKIT_EYE_LOOK_DOWN_LEFT] - self.weights[ARKIT_EYE_LOOK_UP_LEFT]) * self.eye_max_pitch_rad
        )
        if self.left_eye_bone_node >= 0 and self.left_eye_bone_node < skel.pose.count():
            var q_el = (angle_axis(eye_l_yaw, Vec3(0.0, 1.0, 0.0)) * angle_axis(eye_l_pitch, Vec3(1.0, 0.0, 0.0))).normalized()
            var base_el = model.nodes[self.left_eye_bone_node].base_rotation if self.left_eye_bone_node < len(model.nodes) else skel.pose.r[self.left_eye_bone_node]
            skel.pose.r[self.left_eye_bone_node] = (base_el * q_el).normalized()
            wrote_bones = True

        var eye_r_yaw = (
            max(-self.eye_max_yaw_rad, min(self.eye_max_yaw_rad, self.a2f_right_eye_deg.y * DEG_TO_RAD))
            if self.a2f_has_eye_angles
            else (self.weights[ARKIT_EYE_LOOK_OUT_RIGHT] - self.weights[ARKIT_EYE_LOOK_IN_RIGHT]) * self.eye_max_yaw_rad
        )
        var eye_r_pitch = (
            max(-self.eye_max_pitch_rad, min(self.eye_max_pitch_rad, self.a2f_right_eye_deg.x * DEG_TO_RAD))
            if self.a2f_has_eye_angles
            else (self.weights[ARKIT_EYE_LOOK_DOWN_RIGHT] - self.weights[ARKIT_EYE_LOOK_UP_RIGHT]) * self.eye_max_pitch_rad
        )
        if self.right_eye_bone_node >= 0 and self.right_eye_bone_node < skel.pose.count():
            var q_er = (angle_axis(eye_r_yaw, Vec3(0.0, 1.0, 0.0)) * angle_axis(eye_r_pitch, Vec3(1.0, 0.0, 0.0))).normalized()
            var base_er = model.nodes[self.right_eye_bone_node].base_rotation if self.right_eye_bone_node < len(model.nodes) else skel.pose.r[self.right_eye_bone_node]
            skel.pose.r[self.right_eye_bone_node] = (base_er * q_er).normalized()
            wrote_bones = True

        if wrote_bones:
            skel.update_matrices(model)

        var m_node = self.target_morph_node
        if m_node >= 0 and m_node < skel.node_count:
            var existing_opt = skel.pose.morphs.get(m_node)
            var existing_len = len(existing_opt.value()) if existing_opt else 0
            var n_morphs = len(model.morph_names)
            if m_node < len(model.nodes):
                n_morphs = max(n_morphs, len(model.nodes[m_node].base_morph_weights))
            n_morphs = max(n_morphs, existing_len)
            if n_morphs == 0:
                n_morphs = ARKIT_BLENDSHAPE_COUNT
            var fac_w = List[Float32](length=n_morphs, fill=Float32(0.0))
            self.write_morph_weights(fac_w, self.mesh_to_arkit_map)
            if additive and existing_opt:
                var merged = existing_opt.value().copy()
                if len(merged) < n_morphs:
                    merged.resize(n_morphs, Float32(0.0))
                for k in range(n_morphs):
                    merged[k] = _f_clamp01(merged[k] + fac_w[k])
                skel.pose.morphs[m_node] = merged^
            else:
                skel.pose.morphs[m_node] = fac_w^

    def apply_to_model(self, mut model: NativeModel):
        """Writes ARKit-52 weights directly into `model.nodes[target_morph_node].morph_weights`."""
        var m_node = self.target_morph_node
        if m_node < 0 or m_node >= len(model.nodes):
            return
        var n_morphs = max(len(model.morph_names), len(model.nodes[m_node].base_morph_weights))
        if n_morphs == 0:
            n_morphs = ARKIT_BLENDSHAPE_COUNT
        if len(model.nodes[m_node].morph_weights) < n_morphs:
            model.nodes[m_node].morph_weights.resize(n_morphs, Float32(0.0))
        self.write_morph_weights(model.nodes[m_node].morph_weights, self.mesh_to_arkit_map)


def _quat_from_col_major_mat4(m: List[Float32], ofs: Int) -> Quat:
    """Extracts unit quaternion from column-major 4x4 matrix upper-left 3x3 rotation block."""
    if ofs < 0 or ofs + 16 > len(m):
        return Quat.identity()
    var m00 = m[ofs + 0]
    var m10 = m[ofs + 1]
    var m20 = m[ofs + 2]
    var m01 = m[ofs + 4]
    var m11 = m[ofs + 5]
    var m21 = m[ofs + 6]
    var m02 = m[ofs + 8]
    var m12 = m[ofs + 9]
    var m22 = m[ofs + 10]
    var tr = m00 + m11 + m22
    if tr > Float32(0.0):
        var s = sqrt(tr + Float32(1.0)) * Float32(2.0)
        return Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, Float32(0.25) * s).normalized()
    if m00 > m11 and m00 > m22:
        var s = sqrt(max(Float32(1.0e-8), Float32(1.0) + m00 - m11 - m22)) * Float32(2.0)
        return Quat(Float32(0.25) * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s).normalized()
    if m11 > m22:
        var s = sqrt(max(Float32(1.0e-8), Float32(1.0) + m11 - m00 - m22)) * Float32(2.0)
        return Quat((m01 + m10) / s, Float32(0.25) * s, (m12 + m21) / s, (m02 - m20) / s).normalized()
    var s = sqrt(max(Float32(1.0e-8), Float32(1.0) + m22 - m00 - m11)) * Float32(2.0)
    return Quat((m02 + m20) / s, (m12 + m21) / s, Float32(0.25) * s, (m10 - m01) / s).normalized()


def _build_a2f_skin_map(skin_names: List[String]) -> List[Int]:
    """Maps Audio2Face `skin_names` onto canonical ARKit-52 indices."""
    var arkit = arkit_blendshape_names()
    var out = List[Int](length=len(skin_names), fill=-1)
    for i in range(len(skin_names)):
        var nm = skin_names[i]
        var idx = arkit_blendshape_index(nm)
        if idx >= 0:
            out[i] = idx
            continue
        for j in range(len(arkit)):
            if morph_name_matches(nm, arkit[j]):
                out[i] = j
                break
    return out^


def _resample_pcm_to_16k(samples: List[Float32], sample_rate: Int) -> List[Float32]:
    """Linearly resamples mono PCM from `sample_rate` Hz to 16000 Hz for `Audio2Face.stream_push`."""
    var n = len(samples)
    if n == 0 or sample_rate == 16000 or sample_rate <= 0:
        return samples.copy()
    var out_n = max(1, Int((Int64(n) * Int64(16000)) // Int64(sample_rate)))
    var out = List[Float32](capacity=out_n)
    var step = Float64(sample_rate) / Float64(16000)
    for i in range(out_n):
        var src_f = Float64(i) * step
        var i0 = Int(src_f)
        if i0 >= n - 1:
            out.append(samples[n - 1])
        else:
            var frac = Float32(src_f - Float64(i0))
            out.append(samples[i0] * (Float32(1.0) - frac) + samples[i0 + 1] * frac)
    return out^


struct A2fEntityStreamState(Copyable, Movable):
    """Per-entity isolated `Audio2Face` streaming state (audio ring, dual-EMA filters,
    BVLS temporal priors, and live saccade clock) so concurrent speakers never cross-contaminate."""
    var su1: List[Float32]
    var su2: List[Float32]
    var sl1: List[Float32]
    var sl2: List[Float32]
    var started: Bool
    var live: Float32
    var sbuf: List[Float32]
    var sbase: Int
    var snext: Int
    var skin_prev: List[Float32]
    var tongue_prev: List[Float32]
    var frames_inferred: Int
    var total_samples_pushed: Int

    def __init__(out self, skin_k: Int = 0, tongue_k: Int = 0):
        self.su1 = List[Float32]()
        self.su2 = List[Float32]()
        self.sl1 = List[Float32]()
        self.sl2 = List[Float32]()
        self.started = False
        self.live = Float32(0.0)
        self.sbuf = List[Float32]()
        self.sbase = 0
        self.snext = 0
        self.skin_prev = List[Float32](length=max(0, skin_k), fill=Float32(0.0))
        self.tongue_prev = List[Float32](length=max(0, tongue_k), fill=Float32(0.0))
        self.frames_inferred = 0
        self.total_samples_pushed = 0

    def __init__(out self, *, copy: Self):
        self.su1 = copy.su1.copy()
        self.su2 = copy.su2.copy()
        self.sl1 = copy.sl1.copy()
        self.sl2 = copy.sl2.copy()
        self.started = copy.started
        self.live = copy.live
        self.sbuf = copy.sbuf.copy()
        self.sbase = copy.sbase
        self.snext = copy.snext
        self.skin_prev = copy.skin_prev.copy()
        self.tongue_prev = copy.tongue_prev.copy()
        self.frames_inferred = copy.frames_inferred
        self.total_samples_pushed = copy.total_samples_pushed

    def reset(mut self, skin_k: Int = 0, tongue_k: Int = 0):
        self.su1.clear()
        self.su2.clear()
        self.sl1.clear()
        self.sl2.clear()
        self.started = False
        self.live = Float32(0.0)
        self.sbuf.clear()
        self.sbase = 0
        self.snext = 0
        self.skin_prev = List[Float32](length=max(0, skin_k), fill=Float32(0.0))
        self.tongue_prev = List[Float32](length=max(0, tongue_k), fill=Float32(0.0))
        self.frames_inferred = 0
        self.total_samples_pushed = 0

    def load_into(self, mut model: Audio2Face):
        model.su1 = self.su1.copy()
        model.su2 = self.su2.copy()
        model.sl1 = self.sl1.copy()
        model.sl2 = self.sl2.copy()
        model.started = self.started
        model.live = self.live
        model.sbuf = self.sbuf.copy()
        model.sbase = self.sbase
        model.snext = self.snext
        if len(self.skin_prev) == model.skin.k:
            model.skin.prev = self.skin_prev.copy()
        else:
            model.skin.reset()
        if len(self.tongue_prev) == model.tongue.k:
            model.tongue.prev = self.tongue_prev.copy()
        else:
            model.tongue.reset()

    def save_from(mut self, model: Audio2Face):
        self.su1 = model.su1.copy()
        self.su2 = model.su2.copy()
        self.sl1 = model.sl1.copy()
        self.sl2 = model.sl2.copy()
        self.started = model.started
        self.live = model.live
        self.sbuf = model.sbuf.copy()
        self.sbase = model.sbase
        self.snext = model.snext
        self.skin_prev = model.skin.prev.copy()
        self.tongue_prev = model.tongue.prev.copy()


comptime A2F_JOB_IDLE: Int64 = 0
comptime A2F_JOB_RUNNING: Int64 = 1
comptime A2F_JOB_READY: Int64 = 2
comptime A2F_ASYNC_SLOTS: Int = 8


struct _A2fSpinLock(Movable):
    var locked: Atomic[Int64]
    var acquisitions: Atomic[Int64]

    def __init__(out self):
        self.locked = Atomic[Int64](0)
        self.acquisitions = Atomic[Int64](0)

    def lock(mut self):
        while True:
            var expected = Int64(0)
            if self.locked.compare_exchange[
                success_ordering=Ordering.ACQUIRE,
                failure_ordering=Ordering.RELAXED,
            ](expected, Int64(1)):
                break
        _ = self.acquisitions.fetch_add(Int64(1))

    def unlock(mut self):
        self.locked.store[ordering=Ordering.RELEASE](Int64(0))


struct _A2fAsyncJobBox(Movable):
    """Heap-pinned single-slot async Audio2Face job box (address invariant across resource moves)."""

    var state: Atomic[Int64]
    var entity_bits: UInt64
    var model_addr: Int
    var lock_addr: Int
    var loaded: Bool
    var pcm16: List[Float32]
    var stream_state: A2fEntityStreamState
    var result_clip: A2fClip
    var blend: Float32
    var had_error: Bool
    var error_msg: String

    def __init__(out self):
        self.state = Atomic[Int64](A2F_JOB_IDLE)
        self.entity_bits = 0
        self.model_addr = 0
        self.lock_addr = 0
        self.loaded = False
        self.pcm16 = List[Float32]()
        self.stream_state = A2fEntityStreamState()
        self.result_clip = A2fClip()
        self.blend = Float32(1.0)
        self.had_error = False
        self.error_msg = String()


def _a2f_worker_entry(box_addr: Int, _chunk: Int):
    """Background `JobPool` worker running Audio2Face ONNX inference off the main ECS thread."""
    ref box = Pointer[_A2fAsyncJobBox, MutAnyOrigin](unsafe_from_address=box_addr)[unsafe_offset=0]
    box.had_error = False
    box.error_msg = String()
    box.result_clip = A2fClip()
    try:
        if box.loaded and box.model_addr != 0:
            if box.lock_addr != 0:
                Pointer[_A2fSpinLock, MutAnyOrigin](unsafe_from_address=box.lock_addr)[unsafe_offset=0].lock()
            try:
                ref mdl = Pointer[Audio2Face, MutAnyOrigin](unsafe_from_address=box.model_addr)[unsafe_offset=0]
                box.stream_state.load_into(mdl)
                var clip = mdl.stream_push(box.pcm16)
                box.stream_state.save_from(mdl)
                box.stream_state.frames_inferred += clip.frames
                box.result_clip = clip^
            finally:
                if box.lock_addr != 0:
                    Pointer[_A2fSpinLock, MutAnyOrigin](unsafe_from_address=box.lock_addr)[unsafe_offset=0].unlock()
        else:
            for i in range(len(box.pcm16)):
                box.stream_state.sbuf.append(box.pcm16[i])
            if len(box.stream_state.sbuf) > 16000:
                var drop = len(box.stream_state.sbuf) - 16000
                var kept = List[Float32](capacity=16000)
                for i in range(drop, len(box.stream_state.sbuf)):
                    kept.append(box.stream_state.sbuf[i])
                box.stream_state.sbuf = kept^
                box.stream_state.sbase += drop
    except e:
        box.had_error = True
        box.error_msg = String(e)
    box.state.store[ordering=Ordering.RELEASE](A2F_JOB_READY)


struct Audio2FaceResource(Resource, Movable):
    """ECS Resource hosting a live `Audio2Face` neural speech-to-ARKit-52 streaming runner
    with per-entity isolated streaming buffers, move-safe heap-pinned storage, and
    non-blocking async `JobPool` inference dispatch."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.anim.Audio2FaceResource")

    var model_box: List[Audio2Face]
    var model_lock_box: List[_A2fSpinLock]
    var job_boxes: List[_A2fAsyncJobBox]
    var job_handles: List[Int]
    var loaded: Bool
    var async_enabled: Bool
    var model_dir: String
    var skin_to_arkit: List[Int]
    var frames_inferred: Int
    var async_jobs_submitted: Int
    var async_jobs_completed: Int
    var entity_streams: Dict[UInt64, A2fEntityStreamState]

    def __init__(out self):
        self.model_box = List[Audio2Face](capacity=1)
        self.model_box.append(Audio2Face())
        self.model_lock_box = List[_A2fSpinLock](capacity=1)
        self.model_lock_box.append(_A2fSpinLock())
        self.job_boxes = List[_A2fAsyncJobBox](capacity=A2F_ASYNC_SLOTS)
        self.job_handles = List[Int](length=A2F_ASYNC_SLOTS, fill=NO_JOB)
        for _ in range(A2F_ASYNC_SLOTS):
            self.job_boxes.append(_A2fAsyncJobBox())
        self.loaded = False
        self.async_enabled = True
        self.model_dir = String()
        self.skin_to_arkit = List[Int]()
        self.frames_inferred = 0
        self.async_jobs_submitted = 0
        self.async_jobs_completed = 0
        self.entity_streams = Dict[UInt64, A2fEntityStreamState]()

    @staticmethod
    def load(
        dir: String, gpu: Bool = True, fps: Int = 30, batch: Int = 32
    ) raises -> Self:
        var res = Self()
        res.attach(Audio2Face.load(dir, gpu=gpu, fps=fps, batch=batch))
        return res^

    def attach(mut self, var a2f: Audio2Face):
        self.model_dir = a2f.dir
        self.skin_to_arkit = _build_a2f_skin_map(a2f.skin.names)
        if len(self.model_box) == 0:
            self.model_box.append(a2f^)
        else:
            self.model_box[0] = a2f^
        self.loaded = True
        self.frames_inferred = 0
        self.entity_streams.clear()

    def reset(mut self):
        if self.loaded and len(self.model_box) > 0:
            self.model_lock_box[0].lock()
            self.model_box[0].stream_reset()
            self.model_lock_box[0].unlock()
        self.entity_streams.clear()

    def reset_entity(mut self, entity_bits: UInt64):
        """Resets isolated streaming state for a single entity without disturbing other speakers."""
        if entity_bits in self.entity_streams:
            try:
                var sk_k = self.model_box[0].skin.k if len(self.model_box) > 0 else 0
                var tg_k = self.model_box[0].tongue.k if len(self.model_box) > 0 else 0
                self.entity_streams[entity_bits].reset(sk_k, tg_k)
            except:
                pass

    def remove_entity(mut self, entity_bits: UInt64):
        """Drops the per-entity stream slot when a speaker entity despawns or stops talking."""
        if entity_bits in self.entity_streams:
            try:
                _ = self.entity_streams.pop(entity_bits)
            except:
                pass

    def entity_stream_count(self) -> Int:
        return len(self.entity_streams)

    def has_entity_stream(self, entity_bits: UInt64) -> Bool:
        return entity_bits in self.entity_streams

    def entity_buffered_samples(self, entity_bits: UInt64) -> Int:
        var opt = self.entity_streams.get(entity_bits)
        if opt:
            return len(opt.value().sbuf)
        return 0

    def _find_entity_job_slot(self, entity_bits: UInt64) -> Int:
        for s in range(len(self.job_boxes)):
            var st = self.job_boxes[s].state.load[ordering=Ordering.ACQUIRE]()
            if st != A2F_JOB_IDLE and self.job_boxes[s].entity_bits == entity_bits:
                return s
        return -1

    def _find_free_job_slot(self) -> Int:
        for s in range(len(self.job_boxes)):
            if self.job_boxes[s].state.load[ordering=Ordering.ACQUIRE]() == A2F_JOB_IDLE:
                return s
        return -1

    def is_entity_busy(self, entity_bits: UInt64) -> Bool:
        var slot = self._find_entity_job_slot(entity_bits)
        if slot < 0:
            return False
        return self.job_boxes[slot].state.load[ordering=Ordering.ACQUIRE]() == A2F_JOB_RUNNING

    def submit_pcm_async(
        mut self,
        mut pool: JobPool,
        entity_bits: UInt64,
        samples: List[Float32],
        sample_rate: Int = 16000,
        blend: Float32 = Float32(1.0),
    ) -> Bool:
        """Dispatches non-blocking background `Audio2Face` inference for `entity_bits` on `pool`."""
        if len(samples) == 0:
            return False
        if self._find_entity_job_slot(entity_bits) >= 0:
            return False
        var slot = self._find_free_job_slot()
        if slot < 0:
            return False
        var pcm16 = _resample_pcm_to_16k(samples, sample_rate)
        var sk_k = self.model_box[0].skin.k if len(self.model_box) > 0 else 0
        var tg_k = self.model_box[0].tongue.k if len(self.model_box) > 0 else 0
        if not (entity_bits in self.entity_streams):
            self.entity_streams[entity_bits] = A2fEntityStreamState(sk_k, tg_k)
        var st = A2fEntityStreamState(sk_k, tg_k)
        try:
            st = self.entity_streams[entity_bits].copy()
        except:
            pass
        st.total_samples_pushed += len(pcm16)

        ref box = self.job_boxes[slot]
        box.entity_bits = entity_bits
        box.model_addr = Int(self.model_box.unsafe_ptr()) if len(self.model_box) > 0 else 0
        box.lock_addr = Int(self.model_lock_box.unsafe_ptr()) if len(self.model_lock_box) > 0 else 0
        box.loaded = self.loaded
        box.pcm16 = pcm16^
        box.stream_state = st^
        box.result_clip = A2fClip()
        box.blend = _f_clamp01(blend)
        box.had_error = False
        box.error_msg = String()
        box.state.store[ordering=Ordering.RELEASE](A2F_JOB_RUNNING)
        self.async_jobs_submitted += 1

        var box_addr = Int(Pointer(to=self.job_boxes[slot]))
        if pool.workers > 0 and pool.address != 0:
            var handle = pool.create(_a2f_worker_entry, box_addr, chunks=1)
            if handle == NO_JOB:
                box.state.store[ordering=Ordering.RELEASE](A2F_JOB_IDLE)
                return False
            self.job_handles[slot] = handle
            pool.submit(handle, priority=JOB_PRIO_LOW)
        else:
            _a2f_worker_entry(box_addr, 0)
            self.job_handles[slot] = NO_JOB
        return True

    def poll_entity_async(
        mut self, mut pool: JobPool, entity_bits: UInt64
    ) -> Tuple[Bool, A2fClip, Float32, Bool]:
        """Non-blocking poll for `entity_bits`: returns `(completed, clip, blend, had_error)`."""
        var slot = self._find_entity_job_slot(entity_bits)
        if slot < 0:
            return (False, A2fClip(), Float32(1.0), False)
        if self.job_boxes[slot].state.load[ordering=Ordering.ACQUIRE]() != A2F_JOB_READY:
            return (False, A2fClip(), Float32(1.0), False)
        var h = self.job_handles[slot]
        if h != NO_JOB and pool.address != 0:
            pool.wait(h)
        self.job_handles[slot] = NO_JOB
        ref box = self.job_boxes[slot]
        self.entity_streams[entity_bits] = box.stream_state.copy()
        var clip = A2fClip()
        swap(clip, box.result_clip)
        var blend = box.blend
        var had_err = box.had_error
        self.frames_inferred += clip.frames
        self.async_jobs_completed += 1
        box.entity_bits = 0
        box.state.store[ordering=Ordering.RELEASE](A2F_JOB_IDLE)
        return (True, clip^, blend, had_err)

    def wait_entity_async(
        mut self, mut pool: JobPool, entity_bits: UInt64
    ) -> Tuple[Bool, A2fClip, Float32, Bool]:
        """Blocks until `entity_bits`'s in-flight Audio2Face job completes and returns its result."""
        var slot = self._find_entity_job_slot(entity_bits)
        if slot < 0:
            return (False, A2fClip(), Float32(1.0), False)
        var h = self.job_handles[slot]
        if h != NO_JOB and pool.address != 0:
            pool.wait(h)
        return self.poll_entity_async(pool, entity_bits)

    def wait_all(mut self, mut pool: JobPool):
        for s in range(len(self.job_handles)):
            if self.job_handles[s] != NO_JOB and pool.address != 0:
                pool.wait(self.job_handles[s])
                self.job_handles[s] = NO_JOB

    def stream_push_pcm_for_entity(
        mut self, entity_bits: UInt64, samples: List[Float32], sample_rate: Int = 16000
    ) raises -> A2fClip:
        """Resamples `samples` to 16 kHz and runs `Audio2Face.stream_push` against the
        isolated `A2fEntityStreamState` keyed by `entity_bits`."""
        if len(samples) == 0:
            return A2fClip()
        var pcm16 = _resample_pcm_to_16k(samples, sample_rate)
        var sk_k = self.model_box[0].skin.k if len(self.model_box) > 0 else 0
        var tg_k = self.model_box[0].tongue.k if len(self.model_box) > 0 else 0
        if not (entity_bits in self.entity_streams):
            self.entity_streams[entity_bits] = A2fEntityStreamState(sk_k, tg_k)
        var st = A2fEntityStreamState(sk_k, tg_k)
        try:
            st = self.entity_streams[entity_bits].copy()
        except:
            pass
        st.total_samples_pushed += len(pcm16)
        if not self.loaded or len(self.model_box) == 0:
            for i in range(len(pcm16)):
                st.sbuf.append(pcm16[i])
            if len(st.sbuf) > 16000:
                var drop = len(st.sbuf) - 16000
                var kept = List[Float32](capacity=16000)
                for i in range(drop, len(st.sbuf)):
                    kept.append(st.sbuf[i])
                st.sbuf = kept^
                st.sbase += drop
            self.entity_streams[entity_bits] = st^
            return A2fClip()
        self.model_lock_box[0].lock()
        var clip: A2fClip
        try:
            st.load_into(self.model_box[0])
            clip = self.model_box[0].stream_push(pcm16)
            st.save_from(self.model_box[0])
        except e:
            self.model_lock_box[0].unlock()
            raise e^
        self.model_lock_box[0].unlock()
        st.frames_inferred += clip.frames
        self.frames_inferred += clip.frames
        self.entity_streams[entity_bits] = st^
        return clip^

    def stream_finish_for_entity(mut self, entity_bits: UInt64) raises -> A2fClip:
        """Flushes remaining buffered frames for a single entity's isolated Audio2Face stream."""
        if not self.loaded or len(self.model_box) == 0 or not (entity_bits in self.entity_streams):
            return A2fClip()
        var st = self.entity_streams[entity_bits].copy()
        self.model_lock_box[0].lock()
        var clip: A2fClip
        try:
            st.load_into(self.model_box[0])
            clip = self.model_box[0].stream_finish()
            st.save_from(self.model_box[0])
        except e:
            self.model_lock_box[0].unlock()
            raise e^
        self.model_lock_box[0].unlock()
        st.frames_inferred += clip.frames
        self.frames_inferred += clip.frames
        self.entity_streams[entity_bits] = st^
        return clip^

    def stream_push_pcm(
        mut self, samples: List[Float32], sample_rate: Int = 16000
    ) raises -> A2fClip:
        """Resamples `samples` to 16 kHz and pushes them into the default stream (entity key `0`)."""
        return self.stream_push_pcm_for_entity(UInt64(0), samples, sample_rate)


struct VoiceMorphStream(Component, Copyable, Movable):
    """Per-entity voice PCM ring buffer bridging `AudioServer` voice channels directly
    into `Audio2FaceResource` (`Audio2Face.stream_push`), DSP `drive_lip_sync_from_pcm`,
    or pre-computed neural `Audio2Face` skin/tongue/jaw/eye outputs (`push_a2f_frame`)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.VoiceMorphStream")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var voice_id: Int
    var sample_rate: Int
    var pcm_ring: List[Float32]
    var a2f_arkit_frame: List[Float32]
    var a2f_tongue_frame: List[Float32]
    var a2f_jaw_mat: List[Float32]
    var a2f_eyes_deg: List[Float32]
    var has_a2f_frame: Bool
    var a2f_blend: Float32
    var frames_consumed: Int

    def __init__(out self, voice_id: Int = -1, sample_rate: Int = 16000):
        self.voice_id = voice_id
        self.sample_rate = max(8000, sample_rate)
        self.pcm_ring = List[Float32]()
        self.a2f_arkit_frame = List[Float32](length=ARKIT_BLENDSHAPE_COUNT, fill=Float32(0.0))
        self.a2f_tongue_frame = List[Float32]()
        self.a2f_jaw_mat = List[Float32]()
        self.a2f_eyes_deg = List[Float32]()
        self.has_a2f_frame = False
        self.a2f_blend = Float32(1.0)
        self.frames_consumed = 0

    def push_pcm(mut self, samples: List[Float32]):
        for i in range(len(samples)):
            self.pcm_ring.append(samples[i])
        var max_len = self.sample_rate
        if len(self.pcm_ring) > max_len:
            var drop = len(self.pcm_ring) - max_len
            var kept = List[Float32](capacity=max_len)
            for i in range(drop, len(self.pcm_ring)):
                kept.append(self.pcm_ring[i])
            self.pcm_ring = kept^

    def push_a2f_arkit_frame(
        mut self,
        arkit52: List[Float32],
        blend: Float32 = Float32(1.0),
        tongue: List[Float32] = List[Float32](),
        jaw_mat: List[Float32] = List[Float32](),
        eyes_deg: List[Float32] = List[Float32](),
    ):
        """Feeds a neural `Audio2Face` ARKit-52 frame (skin/tongue/jaw/eyes) into this entity's stream."""
        var n = min(ARKIT_BLENDSHAPE_COUNT, len(arkit52))
        for i in range(n):
            self.a2f_arkit_frame[i] = _f_clamp01(arkit52[i])
        for i in range(n, ARKIT_BLENDSHAPE_COUNT):
            self.a2f_arkit_frame[i] = Float32(0.0)
        self.a2f_tongue_frame = tongue.copy()
        self.a2f_jaw_mat = jaw_mat.copy()
        self.a2f_eyes_deg = eyes_deg.copy()
        self.a2f_blend = _f_clamp01(blend)
        self.has_a2f_frame = True

    def push_a2f_clip_frame(
        mut self,
        clip: A2fClip,
        frame_idx: Int = -1,
        blend: Float32 = Float32(1.0),
    ):
        """Queues the specified (or latest) frame of an `A2fClip` into this stream."""
        if clip.frames <= 0:
            return
        var fi = frame_idx if (frame_idx >= 0 and frame_idx < clip.frames) else (clip.frames - 1)
        var arkit52 = List[Float32](length=ARKIT_BLENDSHAPE_COUNT, fill=Float32(0.0))
        var ns = len(clip.skin_names)
        if ns == 0:
            ns = len(clip.skin) // clip.frames
        var skin_map = _build_a2f_skin_map(clip.skin_names) if len(clip.skin_names) == ns else List[Int]()
        var s_base = fi * ns
        for j in range(ns):
            var ch = skin_map[j] if j < len(skin_map) else j
            if ch >= 0 and ch < ARKIT_BLENDSHAPE_COUNT and s_base + j < len(clip.skin):
                arkit52[ch] = clip.skin[s_base + j]
        var tongue = List[Float32]()
        var nt = len(clip.tongue_names) if len(clip.tongue_names) > 0 else (len(clip.tongue) // clip.frames)
        if nt > 0 and (fi + 1) * nt <= len(clip.tongue):
            for ti in range(nt):
                tongue.append(clip.tongue[fi * nt + ti])
        var jaw_mat = List[Float32]()
        if (fi + 1) * 16 <= len(clip.jaw):
            for k in range(16):
                jaw_mat.append(clip.jaw[fi * 16 + k])
        var eyes_deg = List[Float32]()
        if (fi + 1) * 6 <= len(clip.eyes):
            for k in range(6):
                eyes_deg.append(clip.eyes[fi * 6 + k])
        self.push_a2f_arkit_frame(arkit52, blend, tongue, jaw_mat, eyes_deg)


def _sys_facial_rig_update(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Zero-allocation `for_each1` facial rig, async non-blocking Audio2Face dispatch,
    and voice morph update."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    ref pool = pool_ptr[unsafe_offset=0]
    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = ft_opt.value()[unsafe_offset=0].delta_seconds
    var audio_opt = resources.get_ptr[AudioServer]()
    var a2f_opt = resources.get_ptr_mut[Audio2FaceResource]()

    def _visit_fac(e: Entity, fp: Pointer[FacialRigComponent, MutAnyOrigin]) capturing:
        ref w_ro = world_ptr[unsafe_offset=0]
        ref fac = fp[unsafe_offset=0]
        var e_bits = e.to_bits()
        var driven_by_voice = False
        var vm_opt = w_ro.get_ptr_mut[VoiceMorphStream](e)

        # 1. Non-blocking poll of any finished async Audio2Face job for this entity
        if a2f_opt:
            ref a2f_poll = a2f_opt.value()[unsafe_offset=0]
            var done_res = a2f_poll.poll_entity_async(pool, e_bits)
            if done_res[0] and done_res[1].frames > 0:
                var enq = fac.enqueue_a2f_clip(done_res[1], a2f_poll.skin_to_arkit, done_res[2])
                if vm_opt:
                    vm_opt.value()[unsafe_offset=0].frames_consumed += enq

        if vm_opt:
            ref vm = vm_opt.value()[unsafe_offset=0]
            if vm.has_a2f_frame:
                fac.apply_a2f_frame(
                    vm.a2f_arkit_frame,
                    vm.a2f_blend,
                    vm.a2f_tongue_frame,
                    vm.a2f_jaw_mat,
                    vm.a2f_eyes_deg,
                )
                vm.has_a2f_frame = False
                vm.frames_consumed += 1
                driven_by_voice = True
            elif a2f_opt and a2f_opt.value()[unsafe_offset=0].loaded and len(vm.pcm_ring) > 0:
                ref a2f_res = a2f_opt.value()[unsafe_offset=0]
                if a2f_res.async_enabled and pool.workers > 0 and pool.address != 0:
                    if not a2f_res.is_entity_busy(e_bits):
                        var pcm_chunk = vm.pcm_ring.copy()
                        if a2f_res.submit_pcm_async(pool, e_bits, pcm_chunk, vm.sample_rate, vm.a2f_blend):
                            vm.pcm_ring.clear()
                    if fac.step_a2f_queue(dt):
                        driven_by_voice = True
                else:
                    var pcm_chunk = vm.pcm_ring.copy()
                    vm.pcm_ring.clear()
                    try:
                        var clip = a2f_res.stream_push_pcm_for_entity(e_bits, pcm_chunk, vm.sample_rate)
                        if clip.frames > 0:
                            var enq = fac.enqueue_a2f_clip(clip, a2f_res.skin_to_arkit, vm.a2f_blend)
                            vm.frames_consumed += enq
                        if fac.step_a2f_queue(dt):
                            driven_by_voice = True
                    except:
                        if len(pcm_chunk) >= 64:
                            fac.drive_lip_sync_from_pcm(pcm_chunk, Float32(vm.sample_rate))
                            vm.frames_consumed += 1
                            driven_by_voice = True
            elif fac.queued_a2f_frames() > 0:
                if fac.step_a2f_queue(dt):
                    driven_by_voice = True
            elif len(vm.pcm_ring) >= 64:
                fac.drive_lip_sync_from_pcm(vm.pcm_ring, Float32(vm.sample_rate))
                vm.pcm_ring.clear()
                vm.frames_consumed += 1
                driven_by_voice = True
        elif fac.queued_a2f_frames() > 0:
            if fac.step_a2f_queue(dt):
                driven_by_voice = True
        if (not driven_by_voice) and fac.audio_bus_drive and audio_opt:
            ref srv = audio_opt.value()[unsafe_offset=0]
            var telem = srv.reactive_telemetry()
            var flux = max(Float32(0.0), telem.peak_level - telem.rms_level)
            var zcr = min(
                Float32(0.8),
                telem.high_band / max(Float32(0.05), telem.sub_band + telem.mid_band + telem.high_band),
            )
            fac.drive_lip_sync_from_spectrum(
                telem.rms_level,
                telem.sub_band,
                telem.mid_band * Float32(0.55),
                telem.mid_band * Float32(0.45),
                telem.high_band,
                zcr,
                flux,
            )
        fac.step(dt)

    _ = world.for_each1[FacialRigComponent, _visit_fac]()


struct FacialPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers `FacialRigComponent`, `VoiceMorphStream`, `Audio2FaceResource`, and
    `flint.anim.facial` in `STAGE_UPDATE`."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        _ = app.world.register_component[FacialRigComponent]()
        _ = app.world.register_component[VoiceMorphStream]()
        if not app.resources.has[Audio2FaceResource]():
            app.insert_resource[Audio2FaceResource](Audio2FaceResource())
        if app.has_system(STAGE_UPDATE, "flint.anim.facial"):
            return
        var b_fac = app.world.bit_for[FacialRigComponent]()
        var b_vm = app.world.bit_for[VoiceMorphStream]()
        var r_reads = List[UInt64]()
        r_reads.append(FrameTime.RESOURCE_ID)
        r_reads.append(AudioServer.RESOURCE_ID)
        var r_writes = List[UInt64]()
        r_writes.append(Audio2FaceResource.RESOURCE_ID)
        _ = app.add_system(
            STAGE_UPDATE,
            "flint.anim.facial",
            _sys_facial_rig_update,
            reads=b_fac.union(b_vm),
            writes=b_fac.union(b_vm),
            exclusive=False,
            res_reads=r_reads,
            res_writes=r_writes,
        )
