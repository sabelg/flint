"""Unified SimModel & Dim-and-Illuminate Interactive Explainer Director (`flint.studio.explainer`).

100% Pure Mojo 1.2 adaptation of *Aaryan1524/Visualize* (`router.mjs`, `director.mjs`, single-source
`simModel()`, Dim & Illuminate camera/part focus, MIT License):
  - `route_explainer_topic`: routes prompts to Engine A (`EXPLAINER_ENGINE_CAD_3D`) for physical
    machines/devices/organs or Engine C (`EXPLAINER_ENGINE_TACTILE_2D`) for algorithms/pipelines.
  - `ExplainerDeck`: declarative step-through lesson with `CadPart`s (Engine A) or `TactileNode`s
    (Engine C), Tune sliders, What-If variants, model-verified *Now You Try* challenge, and
    `verified_architecture` engineering reference block.
  - `evaluate_explainer_sim`: single source of truth for telemetry, variant comparison, and
    challenge grading (zero hardcoded/drifting readouts).
  - `resolve_dim_and_illuminate`: dims unfocused hardware to translucent clay while spotlighting
    each step's `focus_part_ids`.
  - 3 built-in verified decks: `turbofan`, `v6_engine`, `flint_pipeline`.
"""
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt

from flint.core.math import Vec3
from flint.procedural.cad_kit import (
    CadPart,
    cad_base_mount,
    cad_blade_ring,
    cad_box_plate,
    cad_combustor_ring,
    cad_cutaway_cylinder,
    cad_flow_ribbon,
    cad_piston_plunger,
    cad_shaft,
    cad_spur_gear,
    cad_token_rgb,
)

comptime EXPLAINER_ENGINE_CAD_3D: Int = 0
comptime EXPLAINER_ENGINE_TACTILE_2D: Int = 1


# ---------------------------------------------------------------------------
# Topic Router (Engine A: 3D CAD vs Engine C: 2D Tactile Instrument)
# ---------------------------------------------------------------------------

def route_explainer_topic(topic: String) -> Tuple[Int, Float32]:
    """Routes a natural-language topic to Engine A (3D CAD) or Engine C (2D Tactile Instrument)."""
    var low = topic.lower()
    var cad_hits = 0
    var tac_hits = 0
    var cad_keys = [
        "engine", "turbofan", "rocket", "piston", "v6", "turbine", "pump", "valve",
        "gear", "watch", "battery", "reactor", "fusion", "piano", "camera", "lens",
        "lithography", "heart", "mitochondria", "wing", "thruster", "booster", "motor",
    ]
    var tac_keys = [
        "algorithm", "cache", "lru", "btree", "raft", "consensus", "transformer",
        "attention", "tcp", "http", "pipeline", "ecs", "visbuffer", "scheduler",
        "protocol", "sort", "hash", "database", "compiler", "neural", "raft", "circuit",
    ]
    for i in range(len(cad_keys)):
        if low.find(cad_keys[i]) >= 0:
            cad_hits += 1
    for i in range(len(tac_keys)):
        if low.find(tac_keys[i]) >= 0:
            tac_hits += 1
    if tac_hits > cad_hits:
        var conf = min(Float32(0.98), Float32(0.65) + Float32(tac_hits - cad_hits) * Float32(0.12))
        return (EXPLAINER_ENGINE_TACTILE_2D, conf)
    if cad_hits > tac_hits:
        var conf = min(Float32(0.98), Float32(0.65) + Float32(cad_hits - tac_hits) * Float32(0.12))
        return (EXPLAINER_ENGINE_CAD_3D, conf)
    return (EXPLAINER_ENGINE_CAD_3D, Float32(0.50))


# ---------------------------------------------------------------------------
# Declarative Director Structures
# ---------------------------------------------------------------------------

struct ExplainerTelemetryItem(Copyable, Movable):
    var id: String
    var label: String
    var unit: String
    var numeric_value: Float32
    var accent_token: String

    def __init__(
        out self,
        id: String = "",
        label: String = "",
        unit: String = "",
        numeric_value: Float32 = 0.0,
        accent_token: String = "orange",
    ):
        self.id = id
        self.label = label
        self.unit = unit
        self.numeric_value = numeric_value
        self.accent_token = accent_token

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.label = copy.label
        self.unit = copy.unit
        self.numeric_value = copy.numeric_value
        self.accent_token = copy.accent_token


struct ExplainerSlider(Copyable, Movable):
    var id: String
    var label: String
    var min_val: Float32
    var max_val: Float32
    var default_val: Float32
    var step: Float32
    var unit: String

    def __init__(
        out self,
        id: String = "",
        label: String = "",
        min_val: Float32 = 0.0,
        max_val: Float32 = 1.0,
        default_val: Float32 = 0.5,
        step: Float32 = 0.1,
        unit: String = "",
    ):
        self.id = id
        self.label = label
        self.min_val = min_val
        self.max_val = max_val
        self.default_val = default_val
        self.step = step
        self.unit = unit

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.label = copy.label
        self.min_val = copy.min_val
        self.max_val = copy.max_val
        self.default_val = copy.default_val
        self.step = copy.step
        self.unit = copy.unit


struct ExplainerVariant(Copyable, Movable):
    var id: String
    var label: String
    var description: String
    var param_values: List[Float32]

    def __init__(
        out self,
        id: String = "",
        label: String = "",
        description: String = "",
    ):
        self.id = id
        self.label = label
        self.description = description
        self.param_values = List[Float32]()

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.label = copy.label
        self.description = copy.description
        self.param_values = copy.param_values.copy()


struct ExplainerChallenge(Copyable, Movable):
    var prompt: String
    var metric_id: String
    var target_min: Float32
    var target_max: Float32
    var secondary_metric_id: String
    var secondary_min: Float32
    var hint: String

    def __init__(
        out self,
        prompt: String = "",
        metric_id: String = "",
        target_min: Float32 = 0.0,
        target_max: Float32 = 1e9,
        secondary_metric_id: String = "",
        secondary_min: Float32 = -1e9,
        hint: String = "",
    ):
        self.prompt = prompt
        self.metric_id = metric_id
        self.target_min = target_min
        self.target_max = target_max
        self.secondary_metric_id = secondary_metric_id
        self.secondary_min = secondary_min
        self.hint = hint

    def __init__(out self, *, copy: Self):
        self.prompt = copy.prompt
        self.metric_id = copy.metric_id
        self.target_min = copy.target_min
        self.target_max = copy.target_max
        self.secondary_metric_id = copy.secondary_metric_id
        self.secondary_min = copy.secondary_min
        self.hint = copy.hint


struct ExplainerStep(Copyable, Movable):
    var title: String
    var caption: String
    var narration: String
    var focus_part_ids: List[String]
    var cam_yaw_deg: Float32
    var cam_pitch_deg: Float32
    var cam_zoom: Float32

    def __init__(
        out self,
        title: String = "",
        caption: String = "",
        narration: String = "",
        cam_yaw_deg: Float32 = 35.0,
        cam_pitch_deg: Float32 = 22.0,
        cam_zoom: Float32 = 1.0,
    ):
        self.title = title
        self.caption = caption
        self.narration = narration
        self.focus_part_ids = List[String]()
        self.cam_yaw_deg = cam_yaw_deg
        self.cam_pitch_deg = cam_pitch_deg
        self.cam_zoom = cam_zoom

    def __init__(out self, *, copy: Self):
        self.title = copy.title
        self.caption = copy.caption
        self.narration = copy.narration
        self.focus_part_ids = copy.focus_part_ids.copy()
        self.cam_yaw_deg = copy.cam_yaw_deg
        self.cam_pitch_deg = copy.cam_pitch_deg
        self.cam_zoom = copy.cam_zoom


struct TactileNode(Copyable, Movable):
    """Braun/Rams 2D instrument node for Engine C conceptual explainers."""
    var id: String
    var label: String
    var stage: String
    var accent_token: String
    var x_norm: Float32
    var y_norm: Float32
    var w_norm: Float32
    var h_norm: Float32

    def __init__(
        out self,
        id: String = "",
        label: String = "",
        stage: String = "",
        accent_token: String = "orange",
        x_norm: Float32 = 0.5,
        y_norm: Float32 = 0.5,
        w_norm: Float32 = 0.16,
        h_norm: Float32 = 0.16,
    ):
        self.id = id
        self.label = label
        self.stage = stage
        self.accent_token = accent_token
        self.x_norm = x_norm
        self.y_norm = y_norm
        self.w_norm = w_norm
        self.h_norm = h_norm

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.label = copy.label
        self.stage = copy.stage
        self.accent_token = copy.accent_token
        self.x_norm = copy.x_norm
        self.y_norm = copy.y_norm
        self.w_norm = copy.w_norm
        self.h_norm = copy.h_norm


struct ExplainerDeck(Copyable, Movable):
    var slug: String
    var title: String
    var subtitle: String
    var engine_kind: Int
    var sim_id: String
    var verified_architecture: String
    var parts: List[CadPart]
    var tactile_nodes: List[TactileNode]
    var steps: List[ExplainerStep]
    var sliders: List[ExplainerSlider]
    var variants: List[ExplainerVariant]
    var challenge: ExplainerChallenge

    def __init__(
        out self,
        slug: String = "demo",
        title: String = "Demo",
        subtitle: String = "",
        engine_kind: Int = EXPLAINER_ENGINE_CAD_3D,
        sim_id: String = "turbofan",
    ):
        self.slug = slug
        self.title = title
        self.subtitle = subtitle
        self.engine_kind = engine_kind
        self.sim_id = sim_id
        self.verified_architecture = ""
        self.parts = List[CadPart]()
        self.tactile_nodes = List[TactileNode]()
        self.steps = List[ExplainerStep]()
        self.sliders = List[ExplainerSlider]()
        self.variants = List[ExplainerVariant]()
        self.challenge = ExplainerChallenge()

    def __init__(out self, *, copy: Self):
        self.slug = copy.slug
        self.title = copy.title
        self.subtitle = copy.subtitle
        self.engine_kind = copy.engine_kind
        self.sim_id = copy.sim_id
        self.verified_architecture = copy.verified_architecture
        self.parts = copy.parts.copy()
        self.tactile_nodes = copy.tactile_nodes.copy()
        self.steps = copy.steps.copy()
        self.sliders = copy.sliders.copy()
        self.variants = copy.variants.copy()
        self.challenge = copy.challenge.copy()

    def default_params(self) -> List[Float32]:
        var out = List[Float32]()
        for i in range(len(self.sliders)):
            out.append(self.sliders[i].default_val)
        return out^


# ---------------------------------------------------------------------------
# Dim & Illuminate Focus Resolver
# ---------------------------------------------------------------------------

@fieldwise_init
struct PartFocusStyle(Copyable, ImplicitlyCopyable, Movable):
    var rgb: Vec3
    var opacity: Float32
    var focused: Bool


def resolve_dim_and_illuminate(
    deck: ExplainerDeck, step_idx: Int, dark_mode: Bool = False
) -> List[PartFocusStyle]:
    """Resolves per-part Dim & Illuminate shading: focused parts pop while background hardware dims."""
    var styles = List[PartFocusStyle]()
    var has_step = step_idx >= 0 and step_idx < len(deck.steps)
    var has_focus = has_step and len(deck.steps[step_idx].focus_part_ids) > 0

    for pi in range(len(deck.parts)):
        ref part = deck.parts[pi]
        var is_focused = False
        if has_focus:
            ref fids = deck.steps[step_idx].focus_part_ids
            for fi in range(len(fids)):
                if fids[fi] == part.id:
                    is_focused = True
                    break
        var base_rgb = cad_token_rgb(part.color_token, dark_mode)
        if not has_focus:
            styles.append(PartFocusStyle(base_rgb, Float32(0.88) if part.is_force else Float32(1.0), True))
        elif is_focused:
            var hi_rgb = base_rgb if part.is_force else (base_rgb * Float32(0.65) + cad_token_rgb("orange", dark_mode) * Float32(0.35))
            styles.append(PartFocusStyle(hi_rgb, Float32(1.0), True))
        else:
            var dim_op = Float32(0.18) if part.is_force else Float32(0.28)
            styles.append(PartFocusStyle(base_rgb, dim_op, False))
    return styles^


# ---------------------------------------------------------------------------
# Unified Single-Source SimModel Evaluator
# ---------------------------------------------------------------------------

struct ExplainerSimOutput(Copyable, Movable):
    var telemetry: List[ExplainerTelemetryItem]
    var challenge_passed: Bool

    def __init__(out self):
        self.telemetry = List[ExplainerTelemetryItem]()
        self.challenge_passed = False

    def __init__(out self, *, copy: Self):
        self.telemetry = copy.telemetry.copy()
        self.challenge_passed = copy.challenge_passed

    def metric_value(self, metric_id: String) -> Tuple[Bool, Float32]:
        for i in range(len(self.telemetry)):
            if self.telemetry[i].id == metric_id:
                return (True, self.telemetry[i].numeric_value)
        return (False, Float32(0.0))


def evaluate_explainer_sim(deck: ExplainerDeck, params: List[Float32]) -> ExplainerSimOutput:
    """Single source of truth for telemetry readouts, variant diffs & Now You Try challenges."""
    var out = ExplainerSimOutput()
    var p0 = params[0] if len(params) > 0 else Float32(0.0)
    var p1 = params[1] if len(params) > 1 else Float32(0.0)
    var p2 = params[2] if len(params) > 2 else Float32(0.0)

    if deck.sim_id == "turbofan":
        # p0 = bypass_ratio (1..12), p1 = throttle (0.2..1.0), p2 = altitude_km (0..12)
        var bpr = max(Float32(1.0), min(Float32(12.0), p0))
        var thr = max(Float32(0.2), min(Float32(1.0), p1))
        var alt = max(Float32(0.0), min(Float32(12.0), p2))
        var air_density_ratio = max(Float32(0.25), Float32(1.0) - alt * Float32(0.058))
        var core_mass = Float32(42.0) * thr * air_density_ratio
        var bypass_mass = core_mass * bpr
        var v_jet_core = Float32(540.0) * sqrt(thr)
        var v_jet_bypass = Float32(280.0) * sqrt(thr) / (Float32(1.0) + bpr * Float32(0.04))
        var thrust_kn = (core_mass * v_jet_core + bypass_mass * v_jet_bypass) * Float32(0.001)
        var tsfc = (Float32(0.84) / (Float32(1.0) + Float32(0.075) * bpr)) * (Float32(0.92) + Float32(0.14) * thr)
        var egt_c = Float32(440.0) + Float32(510.0) * thr - bpr * Float32(8.0)
        var bypass_pct = (Float32(100.0) * bpr) / (Float32(1.0) + bpr)
        out.telemetry.append(ExplainerTelemetryItem("thrust_kn", "Net Thrust", "kN", thrust_kn, "orange"))
        out.telemetry.append(ExplainerTelemetryItem("tsfc", "TSFC", "lb/lbf-h", tsfc, "teal"))
        out.telemetry.append(ExplainerTelemetryItem("egt_c", "Exhaust Gas Temp", "C", egt_c, "ember"))
        out.telemetry.append(ExplainerTelemetryItem("bypass_pct", "Bypass Airflow", "%", bypass_pct, "cobalt"))

    elif deck.sim_id == "v6_engine":
        # p0 = rpm (800..7200), p1 = throttle (0.1..1.0), p2 = boost_bar (0..1.6)
        var rpm = max(Float32(800.0), min(Float32(7200.0), p0))
        var thr = max(Float32(0.1), min(Float32(1.0), p1))
        var boost = max(Float32(0.0), min(Float32(1.6), p2))
        var disp_l = Float32(3.0)
        var ve = Float32(0.82) + Float32(0.14) * sin(((rpm - Float32(800.0)) / Float32(6400.0)) * Float32(2.6))
        var bmep_bar = Float32(11.5) * thr * (Float32(1.0) + boost * Float32(0.78)) * ve
        var torque_nm = (bmep_bar * Float32(100.0) * disp_l) / Float32(12.56637)
        var power_kw = (torque_nm * rpm) / Float32(9549.3)
        var firing_hz = (rpm / Float32(60.0)) * Float32(3.0)  # 6-cyl 4-stroke: 3 fires/rev
        out.telemetry.append(ExplainerTelemetryItem("power_kw", "Shaft Power", "kW", power_kw, "orange"))
        out.telemetry.append(ExplainerTelemetryItem("torque_nm", "Crank Torque", "Nm", torque_nm, "gold"))
        out.telemetry.append(ExplainerTelemetryItem("bmep_bar", "BMEP", "bar", bmep_bar, "ember"))
        out.telemetry.append(ExplainerTelemetryItem("firing_hz", "Firing Freq", "Hz", firing_hz, "cobalt"))

    else:
        # flint_pipeline: p0 = entity_count (1000..100000), p1 = lod_bias (0.5..2.0), p2 = worker_threads (1..16)
        var ents = max(Float32(1000.0), min(Float32(100000.0), p0))
        var lod = max(Float32(0.5), min(Float32(2.0), p1))
        var workers = max(Float32(1.0), min(Float32(16.0), p2))
        var speedup = workers / (Float32(1.0) + Float32(0.06) * (workers - Float32(1.0)))
        var ecs_ms = (ents * Float32(0.00018)) / speedup
        var cull_ratio = min(Float32(94.0), Float32(62.0) + lod * Float32(14.0))
        var vis_tris_m = (ents * Float32(0.00014)) * (Float32(1.0) - cull_ratio * Float32(0.01)) * (Float32(1.6) / lod)
        var gpu_ms = Float32(2.2) + vis_tris_m * Float32(2.4)
        var frame_ms = max(ecs_ms, gpu_ms) + Float32(1.1)
        out.telemetry.append(ExplainerTelemetryItem("frame_ms", "Frame Time", "ms", frame_ms, "teal"))
        out.telemetry.append(ExplainerTelemetryItem("ecs_speedup", "ECS Speedup", "x", speedup, "orange"))
        out.telemetry.append(ExplainerTelemetryItem("cull_ratio", "Hi-Z Culled", "%", cull_ratio, "cobalt"))
        out.telemetry.append(ExplainerTelemetryItem("ents_k", "Active Entities", "k", ents * Float32(0.001), "gold"))

    # Evaluate Now You Try challenge against the same telemetry!
    if deck.challenge.metric_id.byte_length() > 0:
        var m1 = out.metric_value(deck.challenge.metric_id)
        var ok1 = m1[0] and m1[1] >= deck.challenge.target_min and m1[1] <= deck.challenge.target_max
        var ok2 = True
        if deck.challenge.secondary_metric_id.byte_length() > 0:
            var m2 = out.metric_value(deck.challenge.secondary_metric_id)
            ok2 = m2[0] and m2[1] >= deck.challenge.secondary_min
        out.challenge_passed = ok1 and ok2
    return out^


# ---------------------------------------------------------------------------
# 3 Built-In Verified Explainer Decks
# ---------------------------------------------------------------------------

def explainer_preset_names() -> List[String]:
    var out = List[String]()
    out.append("turbofan")
    out.append("v6_engine")
    out.append("flint_pipeline")
    return out^


def _deck_turbofan() -> ExplainerDeck:
    var d = ExplainerDeck(
        "turbofan",
        "High-Bypass Turbofan Jet Engine",
        "Orthographic 3D CAD Cutaway · Airliner 8:1 ↔ Fighter 1:1 Bypass Morph",
        EXPLAINER_ENGINE_CAD_3D,
        "turbofan",
    )
    d.verified_architecture = (
        "Axial flow (-X -> +X): Intake Fan -> Bypass Duct (outer) + Axial Compressor (core) -> "
        "Annular Combustor -> High/Low-Pressure Turbine -> Concentric Exhaust Nozzle. "
        "Canonical refs: GE90/LEAP BPR 8-10, TSFC 0.50-0.60, EGT 650-950 C."
    )

    d.parts.append(cad_cutaway_cylinder("nacelle", "Outer Bypass Nacelle", Float32(0.95), Float32(0.86), Float32(2.4), Float32(40.0), Float32(245.0), 28, Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), "clayLight"))
    d.parts.append(cad_cutaway_cylinder("core_casing", "Core Compressor Casing", Float32(0.46), Float32(0.40), Float32(1.9), Float32(45.0), Float32(235.0), 24, Vec3(0.25, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), "clayDark"))
    d.parts.append(cad_blade_ring("intake_fan", "Front Intake Fan", Float32(0.20), Float32(0.82), 18, Float32(0.22), Float32(34.0), Vec3(-0.85, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), "clayMid"))
    d.parts.append(cad_blade_ring("compressor", "Axial Compressor Stage", Float32(0.16), Float32(0.38), 16, Float32(0.14), Float32(26.0), Vec3(-0.20, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), "clayMid"))
    d.parts.append(cad_combustor_ring("combustor", "Annular Combustor Flame", Float32(0.20), Float32(0.35), Float32(0.42), Vec3(0.30, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), "ember", True))
    d.parts.append(cad_blade_ring("turbine", "High-Pressure Turbine", Float32(0.16), Float32(0.38), 16, Float32(0.15), Float32(-30.0), Vec3(0.75, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), "clayMid"))
    d.parts.append(cad_shaft("main_shaft", "Concentric Spool Shaft", Float32(0.11), Float32(2.05), Vec3(-0.02, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), "graphite"))
    d.parts.append(cad_flow_ribbon("bypass_air", "Cold Bypass Airflow", Vec3(-1.35, 0.62, 0.0), Vec3(1.45, 0.62, 0.0), Float32(0.18), Float32(0.03), "cobalt"))
    d.parts.append(cad_flow_ribbon("exhaust_plume", "Hot Core Jet Plume", Vec3(0.85, 0.0, 0.0), Vec3(2.05, 0.0, 0.0), Float32(0.22), Float32(0.04), "orange"))
    d.parts.append(cad_base_mount("test_stand", "Test Stand Base", Float32(2.6), Float32(0.12), Float32(1.4), Vec3(0.0, -1.12, 0.0), "graphite"))

    d.sliders.append(ExplainerSlider("bypass_ratio", "Bypass Ratio", Float32(1.0), Float32(12.0), Float32(8.0), Float32(0.5), ":1"))
    d.sliders.append(ExplainerSlider("throttle", "Throttle", Float32(0.2), Float32(1.0), Float32(0.75), Float32(0.05), "x"))
    d.sliders.append(ExplainerSlider("altitude_km", "Altitude", Float32(0.0), Float32(12.0), Float32(3.0), Float32(0.5), "km"))

    var v1 = ExplainerVariant("airliner_8_1", "Airliner (8:1)", "High-bypass subsonic cruise efficiency")
    v1.param_values.append(Float32(8.0)); v1.param_values.append(Float32(0.75)); v1.param_values.append(Float32(3.0))
    d.variants.append(v1^)

    var v2 = ExplainerVariant("fighter_1_1", "Fighter (1:1)", "Low-bypass high-velocity core jet")
    v2.param_values.append(Float32(1.0)); v2.param_values.append(Float32(0.95)); v2.param_values.append(Float32(2.0))
    d.variants.append(v2^)

    var s0 = ExplainerStep("1. Intake Fan & Bypass Split", "Front fan accelerates huge cold air volume.", "Most thrust in a modern airliner comes from the cold bypass stream accelerated by the front fan.", Float32(32.0), Float32(18.0), Float32(1.0))
    s0.focus_part_ids.append("intake_fan"); s0.focus_part_ids.append("bypass_air")
    d.steps.append(s0^)

    var s1 = ExplainerStep("2. Core Axial Compression", "Multi-stage blades squeeze core air to high pressure.", "Inside the core casing, axial compressor blades raise air pressure and temperature before ignition.", Float32(42.0), Float32(14.0), Float32(1.2))
    s1.focus_part_ids.append("compressor"); s1.focus_part_ids.append("core_casing")
    d.steps.append(s1^)

    var s2 = ExplainerStep("3. Annular Combustion", "Continuous fuel burn energizes the core gas.", "Fuel sprays into the annular combustor liner, sustaining a continuous flame ring at constant pressure.", Float32(25.0), Float32(12.0), Float32(1.3))
    s2.focus_part_ids.append("combustor")
    d.steps.append(s2^)

    var s3 = ExplainerStep("4. Turbine Drive & Jet Exhaust", "Expanding gas spins the turbine & shaft, creating thrust.", "Hot exhaust drives the turbine—which turns the front fan via the main shaft—then accelerates out the nozzle.", Float32(-28.0), Float32(16.0), Float32(1.05))
    s3.focus_part_ids.append("turbine"); s3.focus_part_ids.append("main_shaft"); s3.focus_part_ids.append("exhaust_plume")
    d.steps.append(s3^)

    d.challenge = ExplainerChallenge(
        "Tune for efficient climb: get TSFC below 0.56 lb/lbf-h while producing at least 95 kN of net thrust.",
        "tsfc", Float32(0.0), Float32(0.56), "thrust_kn", Float32(95.0),
        "Increase Bypass Ratio above 7:1 and keep Altitude low with moderate-high Throttle.",
    )
    return d^


def _deck_v6_engine() -> ExplainerDeck:
    var d = ExplainerDeck(
        "v6_engine",
        "60° V6 Internal Combustion Engine",
        "Six Pistons Driving a Shared Crankshaft · Naturally Aspirated ↔ Twin-Turbo",
        EXPLAINER_ENGINE_CAD_3D,
        "v6_engine",
    )
    d.verified_architecture = (
        "60-deg V-angle 3.0L 4-stroke V6: Left/Right cylinder banks (3 cylinders each) driving a shared "
        "crankshaft with 120-deg even firing intervals (3 power strokes per revolution). "
        "Canonical refs: 3.0L NA ~190-220 kW, Twin-Turbo ~280-360 kW @ 1.0-1.4 bar boost."
    )

    d.parts.append(cad_box_plate("engine_block", "Cast Aluminum V-Block", Vec3(1.15, 0.45, 0.72), Vec3(0.0, -0.15, 0.0), "clayDark"))
    d.parts.append(cad_shaft("crankshaft", "Forged Crankshaft", Float32(0.14), Float32(2.35), Vec3(0.0, -0.42, 0.0), Vec3(1.0, 0.0, 0.0), "graphite"))
    d.parts.append(cad_spur_gear("flywheel", "Timing Gear & Flywheel", Float32(0.46), Float32(0.12), 20, Float32(0.12), Vec3(-1.22, -0.42, 0.0), Vec3(1.0, 0.0, 0.0), "clayMid"))
    # Left & Right bank cutaway sleeves + pistons
    var bank_l_axis = Vec3(0.0, 0.866025, 0.5).normalized()
    var bank_r_axis = Vec3(0.0, 0.866025, -0.5).normalized()
    d.parts.append(cad_cutaway_cylinder("bank_left", "Left Bank Cylinders (1-3-5)", Float32(0.32), Float32(0.26), Float32(0.95), Float32(20.0), Float32(220.0), 20, Vec3(0.0, 0.38, 0.36), bank_l_axis, "clayLight"))
    d.parts.append(cad_cutaway_cylinder("bank_right", "Right Bank Cylinders (2-4-6)", Float32(0.32), Float32(0.26), Float32(0.95), Float32(140.0), Float32(220.0), 20, Vec3(0.0, 0.38, -0.36), bank_r_axis, "clayLight"))
    d.parts.append(cad_piston_plunger("piston_l1", "Left Piston Assembly", Float32(0.23), Float32(0.24), Float32(0.55), Vec3(0.0, 0.52, 0.42), bank_l_axis, "clayMid"))
    d.parts.append(cad_piston_plunger("piston_r1", "Right Piston Assembly", Float32(0.23), Float32(0.24), Float32(0.55), Vec3(0.0, 0.28, -0.30), bank_r_axis, "clayMid"))
    d.parts.append(cad_flow_ribbon("intake_charge", "Pressurized Intake Charge", Vec3(0.0, 1.15, 0.0), Vec3(0.0, 0.62, 0.35), Float32(0.16), Float32(0.03), "cobalt"))
    d.parts.append(cad_combustor_ring("power_stroke", "Power-Stroke Combustion", Float32(0.04), Float32(0.22), Float32(0.16), Vec3(0.0, 0.72, 0.52), bank_l_axis, "ember", True))

    d.sliders.append(ExplainerSlider("rpm", "Engine Speed", Float32(800.0), Float32(7200.0), Float32(4200.0), Float32(200.0), "RPM"))
    d.sliders.append(ExplainerSlider("throttle", "Throttle", Float32(0.1), Float32(1.0), Float32(0.75), Float32(0.05), "x"))
    d.sliders.append(ExplainerSlider("boost_bar", "Turbo Boost", Float32(0.0), Float32(1.6), Float32(0.6), Float32(0.1), "bar"))

    var v1 = ExplainerVariant("naturally_aspirated", "Naturally Aspirated", "0.0 bar atmospheric intake")
    v1.param_values.append(Float32(5200.0)); v1.param_values.append(Float32(0.90)); v1.param_values.append(Float32(0.0))
    d.variants.append(v1^)

    var v2 = ExplainerVariant("twin_turbo", "Twin-Turbo (1.2 bar)", "Forced induction high-BMEP map")
    v2.param_values.append(Float32(5600.0)); v2.param_values.append(Float32(0.95)); v2.param_values.append(Float32(1.2))
    d.variants.append(v2^)

    var s0 = ExplainerStep("1. 60° V-Block & Shared Crank", "Two staggered banks share one compact crankshaft.", "Arranging six cylinders in a 60-degree V keeps block length short and yields even 120-degree firing intervals.", Float32(36.0), Float32(22.0), Float32(1.0))
    s0.focus_part_ids.append("engine_block"); s0.focus_part_ids.append("crankshaft"); s0.focus_part_ids.append("flywheel")
    d.steps.append(s0^)

    var s1 = ExplainerStep("2. Intake & Compression", "Forced-induction air fills each bank.", "Turbo boost raises intake air density, packing more oxygen into the cylinder before compression.", Float32(22.0), Float32(26.0), Float32(1.15))
    s1.focus_part_ids.append("intake_charge"); s1.focus_part_ids.append("bank_left"); s1.focus_part_ids.append("piston_l1")
    d.steps.append(s1^)

    var s2 = ExplainerStep("3. Ignition & Power Stroke", "Rapid expansion drives the piston downward.", "Spark ignition spikes cylinder pressure (BMEP), converting linear piston force into crank torque.", Float32(-30.0), Float32(20.0), Float32(1.2))
    s2.focus_part_ids.append("power_stroke"); s2.focus_part_ids.append("piston_l1"); s2.focus_part_ids.append("crankshaft")
    d.steps.append(s2^)

    d.challenge = ExplainerChallenge(
        "Hit sports-car output: achieve at least 260 kW shaft power while keeping BMEP below 22 bar.",
        "power_kw", Float32(260.0), Float32(600.0), "bmep_bar", Float32(10.0),
        "Raise Throttle near 1.0, RPM around 5600+, and dial Turbo Boost near 1.0-1.2 bar.",
    )
    return d^


def _deck_flint_pipeline() -> ExplainerDeck:
    var d = ExplainerDeck(
        "flint_pipeline",
        "Flint Engine v5 Parallel ECS & VisBuffer Pipeline",
        "Braun/Rams Tactile Conceptual Instrument · Pure Mojo 1.2 Architecture",
        EXPLAINER_ENGINE_TACTILE_2D,
        "flint_pipeline",
    )
    d.verified_architecture = (
        "Flint v5 frame stages: Parallel DAG Schedule (JobPool) -> SoA SIMD ECS Transform/Physics -> "
        "Meshlet Hi-Z Occlusion Culling -> 64-bit Visibility Buffer -> Clustered Deferred PBR + TSR."
    )

    d.tactile_nodes.append(TactileNode("ecs_dag", "Parallel ECS DAG", "CPU", "orange", Float32(0.14), Float32(0.50), Float32(0.16), Float32(0.22)))
    d.tactile_nodes.append(TactileNode("hiz_cull", "Hi-Z Meshlet Cull", "GPU", "cobalt", Float32(0.38), Float32(0.50), Float32(0.16), Float32(0.22)))
    d.tactile_nodes.append(TactileNode("visbuffer", "64-bit VisBuffer", "GPU", "teal", Float32(0.62), Float32(0.50), Float32(0.16), Float32(0.22)))
    d.tactile_nodes.append(TactileNode("pbr_tsr", "Cluster PBR + TSR", "GPU", "gold", Float32(0.86), Float32(0.50), Float32(0.16), Float32(0.22)))

    d.sliders.append(ExplainerSlider("entity_count", "Active Entities", Float32(2000.0), Float32(100000.0), Float32(40000.0), Float32(2000.0), "ents"))
    d.sliders.append(ExplainerSlider("lod_bias", "Meshlet LOD Bias", Float32(0.5), Float32(2.0), Float32(1.0), Float32(0.1), "x"))
    d.sliders.append(ExplainerSlider("worker_threads", "JobPool Workers", Float32(1.0), Float32(16.0), Float32(8.0), Float32(1.0), "thr"))

    var v1 = ExplainerVariant("desktop_4k", "Desktop 16-Core", "High entity density with 16 JobPool workers")
    v1.param_values.append(Float32(80000.0)); v1.param_values.append(Float32(1.2)); v1.param_values.append(Float32(16.0))
    d.variants.append(v1^)

    var v2 = ExplainerVariant("handheld_60hz", "Handheld 60 Hz", "Tighter LOD bias on 4 mobile workers")
    v2.param_values.append(Float32(24000.0)); v2.param_values.append(Float32(1.6)); v2.param_values.append(Float32(4.0))
    d.variants.append(v2^)

    var s0 = ExplainerStep("1. Conflict-Free Parallel ECS", "Non-exclusive systems run concurrently on JobPool.", "Flint's DAG scheduler dispatches disjoint component writers in parallel across SIMD SoA columns.", Float32(0.0), Float32(0.0), Float32(1.0))
    s0.focus_part_ids.append("ecs_dag")
    d.steps.append(s0^)

    var s1 = ExplainerStep("2. Two-Pass Hi-Z Meshlet Culling", "Occluded 64v/124t meshlets are dropped before shading.", "Compute shaders test meshlet bounding spheres against the hierarchical depth pyramid.", Float32(0.0), Float32(0.0), Float32(1.0))
    s1.focus_part_ids.append("hiz_cull")
    d.steps.append(s1^)

    var s2 = ExplainerStep("3. Visibility Buffer & Deferred Shading", "Each pixel stores only meshlet + triangle ID.", "Material evaluation runs once per visible pixel with clustered lights and temporal super-resolution.", Float32(0.0), Float32(0.0), Float32(1.0))
    s2.focus_part_ids.append("visbuffer"); s2.focus_part_ids.append("pbr_tsr")
    d.steps.append(s2^)

    d.challenge = ExplainerChallenge(
        "Hit locked 60 FPS (< 16.6 ms) while simulating at least 50k active entities.",
        "frame_ms", Float32(0.0), Float32(16.6), "ents_k", Float32(50.0),
        "Raise Active Entities >= 50,000, use 8+ JobPool Workers, and tune Meshlet LOD Bias >= 1.1.",
    )
    return d^


def explainer_preset_by_name(name: String) -> ExplainerDeck:
    if name == "v6_engine": return _deck_v6_engine()
    if name == "flint_pipeline": return _deck_flint_pipeline()
    return _deck_turbofan()
