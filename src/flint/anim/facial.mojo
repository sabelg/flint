"""ARKit-52 Facial Blendshape & Viseme Lip-Sync Runtime (`flint.anim.facial`).

Provides a 100% Pure-Mojo facial animation stack ready to drive `AaaRenderer` morph targets:
  - Canonical 52 ARKit blendshape indices + bidirectional name table.
  - 15 Oculus/MPEG-4 speech visemes mapped to ARKit-52 jaw/mouth/cheek targets.
  - Real-time audio-spectrum (`rms`, `low`, `mid`, `high`) & viseme-cue lip-sync solvers.
  - Autonomous natural eye-blink & subtle eye-saccade micro-animation.
  - ECS `FacialRigComponent` + `FacialPlugin` (`STAGE_UPDATE`, `exclusive=False`).
"""
from std.collections import List
from std.math import exp, isfinite, max, min, sin
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FrameTime,
    Resources,
    STAGE_UPDATE,
)
from flint.core.jobs import JobPool
from flint.ecs.world import (
    Component,
    ParallelCommands,
    STORAGE_TABLE,
    World,
    comp_hash64,
)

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


struct FacialRigComponent(Component, Copyable, Movable):
    """ARKit-52 facial blendshape controller with autonomous eye-blink, saccades, and viseme lip-sync."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.FacialRigComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var weights: Array[Float32, ARKIT_BLENDSHAPE_COUNT]
    var expression_targets: Array[Float32, ARKIT_BLENDSHAPE_COUNT]
    var lip_sync_weights: Array[Float32, ARKIT_BLENDSHAPE_COUNT]
    var active_viseme: Int
    var viseme_strength: Float32
    var smoothing_hz: Float32
    var auto_blink: Bool
    var blink_interval_sec: Float32
    var blink_timer: Float32
    var blink_phase: Float32  # > 0 while currently blinking (0..0.18s)
    var auto_saccades: Bool
    var saccade_time: Float32

    def __init__(out self):
        self.weights = Array[Float32, ARKIT_BLENDSHAPE_COUNT](fill=Float32(0.0))
        self.expression_targets = Array[Float32, ARKIT_BLENDSHAPE_COUNT](fill=Float32(0.0))
        self.lip_sync_weights = Array[Float32, ARKIT_BLENDSHAPE_COUNT](fill=Float32(0.0))
        self.active_viseme = VISEME_SIL
        self.viseme_strength = Float32(0.0)
        self.smoothing_hz = Float32(18.0)
        self.auto_blink = True
        self.blink_interval_sec = Float32(3.4)
        self.blink_timer = Float32(0.0)
        self.blink_phase = Float32(-1.0)
        self.auto_saccades = True
        self.saccade_time = Float32(0.0)

    def set_expression(mut self, channel: Int, weight: Float32):
        if channel >= 0 and channel < ARKIT_BLENDSHAPE_COUNT:
            self.expression_targets[channel] = _f_clamp01(weight)

    def set_viseme(mut self, viseme_id: Int, strength: Float32 = 1.0):
        self.active_viseme = max(0, min(VISEME_COUNT - 1, viseme_id))
        self.viseme_strength = _f_clamp01(strength)
        self._rebuild_viseme_targets()

    def drive_lip_sync_from_audio(
        mut self, rms: Float32, low_band: Float32, mid_band: Float32, high_band: Float32
    ):
        """Maps real-time 3-band voice energy (`rms`, `low`, `mid`, `high` in `0..1`) onto speech visemes."""
        var energy = _f_clamp01(rms * Float32(2.8))
        if energy < Float32(0.04):
            self.set_viseme(VISEME_SIL, Float32(0.0))
            return
        if high_band > mid_band and high_band > low_band:
            self.set_viseme(VISEME_SS, energy)
        elif low_band > mid_band * Float32(1.15):
            self.set_viseme(VISEME_OH, energy)
        elif mid_band > low_band * Float32(1.15):
            self.set_viseme(VISEME_EE, energy)
        else:
            self.set_viseme(VISEME_AA, energy)

    def _rebuild_viseme_targets(mut self):
        for i in range(ARKIT_BLENDSHAPE_COUNT):
            self.lip_sync_weights[i] = Float32(0.0)
        var s = self.viseme_strength
        if s <= Float32(1.0e-4) or self.active_viseme == VISEME_SIL:
            return
        var v = self.active_viseme
        if v == VISEME_PP:
            self.lip_sync_weights[ARKIT_MOUTH_CLOSE] = s * Float32(0.85)
            self.lip_sync_weights[ARKIT_MOUTH_PRESS_LEFT] = s * Float32(0.70)
            self.lip_sync_weights[ARKIT_MOUTH_PRESS_RIGHT] = s * Float32(0.70)
        elif v == VISEME_FF:
            self.lip_sync_weights[ARKIT_MOUTH_ROLL_LOWER] = s * Float32(0.65)
            self.lip_sync_weights[ARKIT_MOUTH_UPPER_UP_LEFT] = s * Float32(0.35)
            self.lip_sync_weights[ARKIT_MOUTH_UPPER_UP_RIGHT] = s * Float32(0.35)
        elif v == VISEME_TH:
            self.lip_sync_weights[ARKIT_JAW_OPEN] = s * Float32(0.25)
            self.lip_sync_weights[ARKIT_TONGUE_OUT] = s * Float32(0.45)
        elif v == VISEME_DD or v == VISEME_NN or v == VISEME_KK:
            self.lip_sync_weights[ARKIT_JAW_OPEN] = s * Float32(0.35)
            self.lip_sync_weights[ARKIT_MOUTH_LOWER_DOWN_LEFT] = s * Float32(0.25)
            self.lip_sync_weights[ARKIT_MOUTH_LOWER_DOWN_RIGHT] = s * Float32(0.25)
        elif v == VISEME_CH or v == VISEME_RR:
            self.lip_sync_weights[ARKIT_JAW_OPEN] = s * Float32(0.22)
            self.lip_sync_weights[ARKIT_MOUTH_FUNNEL] = s * Float32(0.65)
        elif v == VISEME_SS:
            self.lip_sync_weights[ARKIT_JAW_OPEN] = s * Float32(0.15)
            self.lip_sync_weights[ARKIT_MOUTH_STRETCH_LEFT] = s * Float32(0.55)
            self.lip_sync_weights[ARKIT_MOUTH_STRETCH_RIGHT] = s * Float32(0.55)
        elif v == VISEME_AA:
            self.lip_sync_weights[ARKIT_JAW_OPEN] = s * Float32(0.82)
            self.lip_sync_weights[ARKIT_MOUTH_LOWER_DOWN_LEFT] = s * Float32(0.45)
            self.lip_sync_weights[ARKIT_MOUTH_LOWER_DOWN_RIGHT] = s * Float32(0.45)
        elif v == VISEME_EE or v == VISEME_IH:
            self.lip_sync_weights[ARKIT_JAW_OPEN] = s * Float32(0.30)
            self.lip_sync_weights[ARKIT_MOUTH_SMILE_LEFT] = s * Float32(0.55)
            self.lip_sync_weights[ARKIT_MOUTH_SMILE_RIGHT] = s * Float32(0.55)
        elif v == VISEME_OH:
            self.lip_sync_weights[ARKIT_JAW_OPEN] = s * Float32(0.55)
            self.lip_sync_weights[ARKIT_MOUTH_FUNNEL] = s * Float32(0.80)
        elif v == VISEME_OU:
            self.lip_sync_weights[ARKIT_JAW_OPEN] = s * Float32(0.20)
            self.lip_sync_weights[ARKIT_MOUTH_PUCKER] = s * Float32(0.90)

    def step(mut self, dt: Float32):
        """Advances autonomous blinking, eye micro-saccades, and exponential weight smoothing."""
        if not isfinite(dt) or dt <= Float32(0.0):
            return
        var safe_dt = min(Float32(0.1), dt)
        var alpha = Float32(1.0) - exp(-max(Float32(1.0), self.smoothing_hz) * safe_dt)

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
            sac_x = sin(self.saccade_time * Float32(1.37)) * Float32(0.08)
            sac_y = sin(self.saccade_time * Float32(0.83) + Float32(1.1)) * Float32(0.05)

        for i in range(ARKIT_BLENDSHAPE_COUNT):
            var tgt = _f_clamp01(self.expression_targets[i] + self.lip_sync_weights[i])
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


def _sys_facial_rig_update(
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
        dt = ft_opt.value()[unsafe_offset=0].delta_seconds
    var mask = world.bit_for[FacialRigComponent]()
    var ents = world.query_entities(mask)
    for i in range(len(ents)):
        var fp = world.get_ptr_mut[FacialRigComponent](ents[i])
        if fp:
            fp.value()[unsafe_offset=0].step(dt)


struct FacialPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers `FacialRigComponent` and parallel-safe `flint.anim.facial` in `STAGE_UPDATE`."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        _ = app.world.register_component[FacialRigComponent]()
        if app.has_system(STAGE_UPDATE, "flint.anim.facial"):
            return
        var b_fac = app.world.bit_for[FacialRigComponent]()
        var r_reads = List[UInt64]()
        r_reads.append(FrameTime.RESOURCE_ID)
        _ = app.add_system(
            STAGE_UPDATE,
            "flint.anim.facial",
            _sys_facial_rig_update,
            reads=b_fac,
            writes=b_fac,
            exclusive=False,
            res_reads=r_reads,
        )
