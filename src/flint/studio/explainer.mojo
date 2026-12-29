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

from flint.assets.json_write import json_quote
from flint.core.math import Vec3
from flint.studio.html_escape import script_safe_json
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
# Pure-Mojo `SimExpr` AST (Single Source -> Mojo Evaluator + JS Compiler)
# ---------------------------------------------------------------------------

comptime SIM_OP_CONST: Int = 0
comptime SIM_OP_PARAM: Int = 1
comptime SIM_OP_VAR: Int = 2
comptime SIM_OP_TIME: Int = 3
comptime SIM_OP_ADD: Int = 4
comptime SIM_OP_SUB: Int = 5
comptime SIM_OP_MUL: Int = 6
comptime SIM_OP_DIV: Int = 7
comptime SIM_OP_NEG: Int = 8
comptime SIM_OP_MIN: Int = 9
comptime SIM_OP_MAX: Int = 10
comptime SIM_OP_CLAMP: Int = 11
comptime SIM_OP_SIN: Int = 12
comptime SIM_OP_COS: Int = 13
comptime SIM_OP_SQRT: Int = 14
comptime SIM_OP_ABS: Int = 15

comptime KIN_NONE: Int = 0
comptime KIN_SPIN_X: Int = 1
comptime KIN_SPIN_Y: Int = 2
comptime KIN_SPIN_Z: Int = 3
comptime KIN_RECIPROCATE: Int = 4
comptime KIN_SCALE_PULSE: Int = 5


def _sim_fmt_f32(v: Float32) -> String:
    if v == Float32(0.0):
        return String("0")
    return String(Float64(v))


@fieldwise_init
struct SimExprNode(Copyable, ImplicitlyCopyable, Movable):
    var op: Int
    var a: Int
    var b: Int
    var c: Int
    var imm_val: Float32


struct SimExpr(Copyable, Movable):
    """Flat SSA-indexed Pure-Mojo math expression AST compiling to both Mojo evaluation and JS."""
    var nodes: List[SimExprNode]
    var root: Int

    def __init__(out self):
        self.nodes = List[SimExprNode]()
        self.root = -1

    def __init__(out self, *, copy: Self):
        self.nodes = copy.nodes.copy()
        self.root = copy.root

    def _push(mut self, op: Int, a: Int = -1, b: Int = -1, c: Int = -1, imm_val: Float32 = 0.0) -> Int:
        var idx = len(self.nodes)
        self.nodes.append(SimExprNode(op, a, b, c, imm_val))
        self.root = idx
        return idx

    def const_f(mut self, v: Float32) -> Int:
        return self._push(SIM_OP_CONST, imm_val=v)

    def param(mut self, idx: Int) -> Int:
        return self._push(SIM_OP_PARAM, a=idx)

    def ref_var(mut self, var_idx: Int) -> Int:
        return self._push(SIM_OP_VAR, a=var_idx)

    def time_s(mut self) -> Int:
        return self._push(SIM_OP_TIME)

    def add(mut self, a: Int, b: Int) -> Int:
        return self._push(SIM_OP_ADD, a, b)

    def sub(mut self, a: Int, b: Int) -> Int:
        return self._push(SIM_OP_SUB, a, b)

    def mul(mut self, a: Int, b: Int) -> Int:
        return self._push(SIM_OP_MUL, a, b)

    def div(mut self, a: Int, b: Int) -> Int:
        return self._push(SIM_OP_DIV, a, b)

    def neg(mut self, a: Int) -> Int:
        return self._push(SIM_OP_NEG, a)

    def min_v(mut self, a: Int, b: Int) -> Int:
        return self._push(SIM_OP_MIN, a, b)

    def max_v(mut self, a: Int, b: Int) -> Int:
        return self._push(SIM_OP_MAX, a, b)

    def clamp_v(mut self, x: Int, lo: Int, hi: Int) -> Int:
        return self._push(SIM_OP_CLAMP, x, lo, hi)

    def sin_v(mut self, a: Int) -> Int:
        return self._push(SIM_OP_SIN, a)

    def cos_v(mut self, a: Int) -> Int:
        return self._push(SIM_OP_COS, a)

    def sqrt_v(mut self, a: Int) -> Int:
        return self._push(SIM_OP_SQRT, a)

    def abs_v(mut self, a: Int) -> Int:
        return self._push(SIM_OP_ABS, a)

    def is_empty(self) -> Bool:
        return self.root < 0 or self.root >= len(self.nodes)

    def eval(self, params: List[Float32], vars: List[Float32], time_sec: Float32 = 0.0) -> Float32:
        if self.is_empty():
            return Float32(0.0)
        var n = len(self.nodes)
        var vals = List[Float32](length=n, fill=Float32(0.0))
        for i in range(n):
            ref nd = self.nodes[i]
            var op = nd.op
            if op == SIM_OP_CONST:
                vals[i] = nd.imm_val
            elif op == SIM_OP_PARAM:
                vals[i] = params[nd.a] if (nd.a >= 0 and nd.a < len(params)) else Float32(0.0)
            elif op == SIM_OP_VAR:
                vals[i] = vars[nd.a] if (nd.a >= 0 and nd.a < len(vars)) else Float32(0.0)
            elif op == SIM_OP_TIME:
                vals[i] = time_sec
            elif op == SIM_OP_ADD:
                vals[i] = vals[nd.a] + vals[nd.b]
            elif op == SIM_OP_SUB:
                vals[i] = vals[nd.a] - vals[nd.b]
            elif op == SIM_OP_MUL:
                vals[i] = vals[nd.a] * vals[nd.b]
            elif op == SIM_OP_DIV:
                var d = vals[nd.b]
                vals[i] = vals[nd.a] / d if abs(d) > Float32(1e-9) else Float32(0.0)
            elif op == SIM_OP_NEG:
                vals[i] = -vals[nd.a]
            elif op == SIM_OP_MIN:
                vals[i] = min(vals[nd.a], vals[nd.b])
            elif op == SIM_OP_MAX:
                vals[i] = max(vals[nd.a], vals[nd.b])
            elif op == SIM_OP_CLAMP:
                vals[i] = max(vals[nd.b], min(vals[nd.c], vals[nd.a]))
            elif op == SIM_OP_SIN:
                vals[i] = sin(vals[nd.a])
            elif op == SIM_OP_COS:
                vals[i] = cos(vals[nd.a])
            elif op == SIM_OP_SQRT:
                vals[i] = sqrt(max(Float32(0.0), vals[nd.a]))
            elif op == SIM_OP_ABS:
                vals[i] = abs(vals[nd.a])
        return vals[self.root]

    def compile_js(self, var_names: List[String]) -> String:
        """Compiles this `SimExpr` AST to a deterministic, side-effect-free JavaScript expression."""
        if self.is_empty():
            return String("0")
        var n = len(self.nodes)
        var strs = List[String](capacity=n)
        for i in range(n):
            ref nd = self.nodes[i]
            var op = nd.op
            if op == SIM_OP_CONST:
                strs.append(_sim_fmt_f32(nd.imm_val))
            elif op == SIM_OP_PARAM:
                strs.append("(p[" + String(nd.a) + "]||0)")
            elif op == SIM_OP_VAR:
                var vn = var_names[nd.a] if (nd.a >= 0 and nd.a < len(var_names)) else ("v" + String(nd.a))
                strs.append(vn)
            elif op == SIM_OP_TIME:
                strs.append("t")
            elif op == SIM_OP_ADD:
                strs.append("(" + strs[nd.a] + "+" + strs[nd.b] + ")")
            elif op == SIM_OP_SUB:
                strs.append("(" + strs[nd.a] + "-" + strs[nd.b] + ")")
            elif op == SIM_OP_MUL:
                strs.append("(" + strs[nd.a] + "*" + strs[nd.b] + ")")
            elif op == SIM_OP_DIV:
                strs.append("(" + strs[nd.a] + "/(Math.abs(" + strs[nd.b] + ")>1e-9?" + strs[nd.b] + ":1))")
            elif op == SIM_OP_NEG:
                strs.append("(-" + strs[nd.a] + ")")
            elif op == SIM_OP_MIN:
                strs.append("Math.min(" + strs[nd.a] + "," + strs[nd.b] + ")")
            elif op == SIM_OP_MAX:
                strs.append("Math.max(" + strs[nd.a] + "," + strs[nd.b] + ")")
            elif op == SIM_OP_CLAMP:
                strs.append("Math.max(" + strs[nd.b] + ",Math.min(" + strs[nd.c] + "," + strs[nd.a] + "))")
            elif op == SIM_OP_SIN:
                strs.append("Math.sin(" + strs[nd.a] + ")")
            elif op == SIM_OP_COS:
                strs.append("Math.cos(" + strs[nd.a] + ")")
            elif op == SIM_OP_SQRT:
                strs.append("Math.sqrt(Math.max(0," + strs[nd.a] + "))")
            elif op == SIM_OP_ABS:
                strs.append("Math.abs(" + strs[nd.a] + ")")
            else:
                strs.append("0")
        return strs[self.root]

    @staticmethod
    def constant(v: Float32) -> SimExpr:
        var e = SimExpr()
        _ = e.const_f(v)
        return e^

    @staticmethod
    def param_scaled(param_idx: Int, scale: Float32, bias: Float32 = 0.0) -> SimExpr:
        var e = SimExpr()
        var p = e.param(param_idx)
        var s = e.const_f(scale)
        var m = e.mul(p, s)
        if bias != Float32(0.0):
            var b = e.const_f(bias)
            _ = e.add(m, b)
        return e^


struct SimLetBinding(Copyable, Movable):
    var name: String
    var expr: SimExpr

    def __init__(out self, name: String, var expr: SimExpr):
        self.name = name
        self.expr = expr^

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.expr = copy.expr.copy()


struct SimTelemetryRule(Copyable, Movable):
    var id: String
    var label: String
    var unit: String
    var accent_token: String
    var expr: SimExpr

    def __init__(
        out self,
        id: String,
        label: String,
        unit: String,
        accent_token: String,
        var expr: SimExpr,
    ):
        self.id = id
        self.label = label
        self.unit = unit
        self.accent_token = accent_token
        self.expr = expr^

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.label = copy.label
        self.unit = copy.unit
        self.accent_token = copy.accent_token
        self.expr = copy.expr.copy()


struct SimModelGraph(Copyable, Movable):
    """Single-source declarative simulation graph compiled to both Mojo (`eval_mojo`) and JS (`compile_js_function`)."""
    var lets: List[SimLetBinding]
    var metrics: List[SimTelemetryRule]

    def __init__(out self):
        self.lets = List[SimLetBinding]()
        self.metrics = List[SimTelemetryRule]()

    def __init__(out self, *, copy: Self):
        self.lets = copy.lets.copy()
        self.metrics = copy.metrics.copy()

    def is_empty(self) -> Bool:
        return len(self.metrics) == 0

    def add_let(mut self, name: String, var expr: SimExpr) -> Int:
        var idx = len(self.lets)
        self.lets.append(SimLetBinding(name, expr^))
        return idx

    def add_metric(
        mut self,
        id: String,
        label: String,
        unit: String,
        accent_token: String,
        var expr: SimExpr,
    ):
        self.metrics.append(SimTelemetryRule(id, label, unit, accent_token, expr^))

    def eval_mojo(self, params: List[Float32]) -> List[ExplainerTelemetryItem]:
        var vars = List[Float32](capacity=len(self.lets))
        for i in range(len(self.lets)):
            vars.append(self.lets[i].expr.eval(params, vars))
        var out = List[ExplainerTelemetryItem](capacity=len(self.metrics))
        for i in range(len(self.metrics)):
            ref m = self.metrics[i]
            var v = m.expr.eval(params, vars)
            out.append(ExplainerTelemetryItem(m.id, m.label, m.unit, v, m.accent_token))
        return out^

    def compile_js_function(self) -> String:
        """Compiles this `SimModelGraph` into a standalone JS `function simModel(p){...}`."""
        var vnames = List[String](capacity=len(self.lets))
        var js = String("function simModel(p){")
        for i in range(len(self.lets)):
            var vname = "v_" + String(i)
            var expr_js = self.lets[i].expr.compile_js(vnames)
            js += "const " + vname + "=" + expr_js + ";"
            vnames.append(vname)
        js += "return ["
        for i in range(len(self.metrics)):
            if i > 0:
                js += ","
            ref m = self.metrics[i]
            js += (
                "{id:" + script_safe_json(json_quote(m.id))
                + ",label:" + script_safe_json(json_quote(m.label))
                + ",unit:" + script_safe_json(json_quote(m.unit))
                + ",v:" + m.expr.compile_js(vnames) + "}"
            )
        js += "];}"
        return js^


struct PartKinematicBinding(Copyable, Movable):
    """Per-part staged explode, shell X-ray, and live slider-driven 3D kinematic animation binding."""
    var part_id: String
    var stage: Int
    var explode_offset: Vec3
    var is_shell: Bool
    var kinematic_kind: Int
    var pivot: Vec3
    var axis: Vec3
    var rate_expr: SimExpr
    var amp_expr: SimExpr

    def __init__(
        out self,
        part_id: String = "",
        stage: Int = 0,
        explode_offset: Vec3 = Vec3(0.0, 0.0, 0.0),
        is_shell: Bool = False,
        kinematic_kind: Int = KIN_NONE,
        pivot: Vec3 = Vec3(0.0, 0.0, 0.0),
        axis: Vec3 = Vec3(1.0, 0.0, 0.0),
        var rate_expr: SimExpr = SimExpr(),
        var amp_expr: SimExpr = SimExpr(),
    ):
        self.part_id = part_id
        self.stage = max(0, stage)
        self.explode_offset = explode_offset
        self.is_shell = is_shell
        self.kinematic_kind = kinematic_kind
        self.pivot = pivot
        self.axis = axis
        self.rate_expr = rate_expr^
        self.amp_expr = amp_expr^

    def __init__(out self, *, copy: Self):
        self.part_id = copy.part_id
        self.stage = copy.stage
        self.explode_offset = copy.explode_offset
        self.is_shell = copy.is_shell
        self.kinematic_kind = copy.kinematic_kind
        self.pivot = copy.pivot
        self.axis = copy.axis
        self.rate_expr = copy.rate_expr.copy()
        self.amp_expr = copy.amp_expr.copy()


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
        if low.find(cad_keys[i]).or_else(-1) >= 0:
            cad_hits += 1
    for i in range(len(tac_keys)):
        if low.find(tac_keys[i]).or_else(-1) >= 0:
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
    var sim_graph: SimModelGraph
    var kinematics: List[PartKinematicBinding]
    var explode_default: Float32
    var section_plane_default: Float32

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
        self.sim_graph = SimModelGraph()
        self.kinematics = List[PartKinematicBinding]()
        self.explode_default = Float32(0.0)
        self.section_plane_default = Float32(0.0)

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
        self.sim_graph = copy.sim_graph.copy()
        self.kinematics = copy.kinematics.copy()
        self.explode_default = copy.explode_default
        self.section_plane_default = copy.section_plane_default

    def default_params(self) -> List[Float32]:
        var out = List[Float32]()
        for i in range(len(self.sliders)):
            out.append(self.sliders[i].default_val)
        return out^

    def find_kinematic(self, part_id: String) -> Int:
        for i in range(len(self.kinematics)):
            if self.kinematics[i].part_id == part_id:
                return i
        return -1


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


def _build_turbofan_sim_graph() -> SimModelGraph:
    """Declarative `SimExpr` AST for the high-bypass turbofan (compiled to both Mojo & JS)."""
    var g = SimModelGraph()
    var e_bpr = SimExpr()
    _ = e_bpr.clamp_v(e_bpr.param(0), e_bpr.const_f(1.0), e_bpr.const_f(12.0))
    var v_bpr = g.add_let("bpr", e_bpr^)

    var e_thr = SimExpr()
    _ = e_thr.clamp_v(e_thr.param(1), e_thr.const_f(0.2), e_thr.const_f(1.0))
    var v_thr = g.add_let("thr", e_thr^)

    var e_alt = SimExpr()
    _ = e_alt.clamp_v(e_alt.param(2), e_alt.const_f(0.0), e_alt.const_f(12.0))
    var v_alt = g.add_let("alt", e_alt^)

    var e_rho = SimExpr()
    var r0 = e_rho.sub(e_rho.const_f(1.0), e_rho.mul(e_rho.ref_var(v_alt), e_rho.const_f(0.058)))
    _ = e_rho.max_v(e_rho.const_f(0.25), r0)
    var v_rho = g.add_let("rho", e_rho^)

    var e_cm = SimExpr()
    _ = e_cm.mul(e_cm.mul(e_cm.const_f(42.0), e_cm.ref_var(v_thr)), e_cm.ref_var(v_rho))
    var v_cm = g.add_let("core_mass", e_cm^)

    var e_bm = SimExpr()
    _ = e_bm.mul(e_bm.ref_var(v_cm), e_bm.ref_var(v_bpr))
    var v_bm = g.add_let("bypass_mass", e_bm^)

    var e_vc = SimExpr()
    _ = e_vc.mul(e_vc.const_f(540.0), e_vc.sqrt_v(e_vc.ref_var(v_thr)))
    var v_vc = g.add_let("v_core", e_vc^)

    var e_vb = SimExpr()
    var vb_num = e_vb.mul(e_vb.const_f(280.0), e_vb.sqrt_v(e_vb.ref_var(v_thr)))
    var vb_den = e_vb.add(e_vb.const_f(1.0), e_vb.mul(e_vb.ref_var(v_bpr), e_vb.const_f(0.04)))
    _ = e_vb.div(vb_num, vb_den)
    var v_vb = g.add_let("v_bypass", e_vb^)

    var m_thrust = SimExpr()
    var t_sum = m_thrust.add(
        m_thrust.mul(m_thrust.ref_var(v_cm), m_thrust.ref_var(v_vc)),
        m_thrust.mul(m_thrust.ref_var(v_bm), m_thrust.ref_var(v_vb)),
    )
    _ = m_thrust.mul(t_sum, m_thrust.const_f(0.001))
    g.add_metric("thrust_kn", "Net Thrust", "kN", "orange", m_thrust^)

    var m_tsfc = SimExpr()
    var ts_a = m_tsfc.div(
        m_tsfc.const_f(0.84),
        m_tsfc.add(m_tsfc.const_f(1.0), m_tsfc.mul(m_tsfc.const_f(0.075), m_tsfc.ref_var(v_bpr))),
    )
    var ts_b = m_tsfc.add(m_tsfc.const_f(0.92), m_tsfc.mul(m_tsfc.const_f(0.14), m_tsfc.ref_var(v_thr)))
    _ = m_tsfc.mul(ts_a, ts_b)
    g.add_metric("tsfc", "TSFC", "lb/lbf-h", "teal", m_tsfc^)

    var m_egt = SimExpr()
    var egt0 = m_egt.add(m_egt.const_f(440.0), m_egt.mul(m_egt.const_f(510.0), m_egt.ref_var(v_thr)))
    _ = m_egt.sub(egt0, m_egt.mul(m_egt.ref_var(v_bpr), m_egt.const_f(8.0)))
    g.add_metric("egt_c", "Exhaust Gas Temp", "C", "ember", m_egt^)

    var m_bpct = SimExpr()
    var bp_n = m_bpct.mul(m_bpct.const_f(100.0), m_bpct.ref_var(v_bpr))
    var bp_d = m_bpct.add(m_bpct.const_f(1.0), m_bpct.ref_var(v_bpr))
    _ = m_bpct.div(bp_n, bp_d)
    g.add_metric("bypass_pct", "Bypass Airflow", "%", "cobalt", m_bpct^)
    return g^


def _build_v6_sim_graph() -> SimModelGraph:
    """Declarative `SimExpr` AST for the 60-deg V6 engine (compiled to both Mojo & JS)."""
    var g = SimModelGraph()
    var e_rpm = SimExpr()
    _ = e_rpm.clamp_v(e_rpm.param(0), e_rpm.const_f(800.0), e_rpm.const_f(7200.0))
    var v_rpm = g.add_let("rpm", e_rpm^)

    var e_thr = SimExpr()
    _ = e_thr.clamp_v(e_thr.param(1), e_thr.const_f(0.1), e_thr.const_f(1.0))
    var v_thr = g.add_let("thr", e_thr^)

    var e_bst = SimExpr()
    _ = e_bst.clamp_v(e_bst.param(2), e_bst.const_f(0.0), e_bst.const_f(1.6))
    var v_bst = g.add_let("bst", e_bst^)

    var e_ve = SimExpr()
    var ph = e_ve.mul(
        e_ve.div(e_ve.sub(e_ve.ref_var(v_rpm), e_ve.const_f(800.0)), e_ve.const_f(6400.0)),
        e_ve.const_f(2.6),
    )
    _ = e_ve.add(e_ve.const_f(0.82), e_ve.mul(e_ve.const_f(0.14), e_ve.sin_v(ph)))
    var v_ve = g.add_let("ve", e_ve^)

    var e_bmep = SimExpr()
    var b0 = e_bmep.mul(e_bmep.const_f(11.5), e_bmep.ref_var(v_thr))
    var b1 = e_bmep.add(e_bmep.const_f(1.0), e_bmep.mul(e_bmep.ref_var(v_bst), e_bmep.const_f(0.78)))
    _ = e_bmep.mul(e_bmep.mul(b0, b1), e_bmep.ref_var(v_ve))
    var v_bmep = g.add_let("bmep", e_bmep^)

    var e_tq = SimExpr()
    _ = e_tq.div(e_tq.mul(e_tq.ref_var(v_bmep), e_tq.const_f(300.0)), e_tq.const_f(12.56637))
    var v_tq = g.add_let("torque", e_tq^)

    var m_kw = SimExpr()
    _ = m_kw.div(m_kw.mul(m_kw.ref_var(v_tq), m_kw.ref_var(v_rpm)), m_kw.const_f(9549.3))
    g.add_metric("power_kw", "Shaft Power", "kW", "orange", m_kw^)

    var m_tq = SimExpr()
    _ = m_tq.ref_var(v_tq)
    g.add_metric("torque_nm", "Crank Torque", "Nm", "gold", m_tq^)

    var m_bmep = SimExpr()
    _ = m_bmep.ref_var(v_bmep)
    g.add_metric("bmep_bar", "BMEP", "bar", "ember", m_bmep^)

    var m_hz = SimExpr()
    _ = m_hz.mul(m_hz.div(m_hz.ref_var(v_rpm), m_hz.const_f(60.0)), m_hz.const_f(3.0))
    g.add_metric("firing_hz", "Firing Freq", "Hz", "cobalt", m_hz^)
    return g^


def _build_pipeline_sim_graph() -> SimModelGraph:
    """Declarative `SimExpr` AST for the Flint Parallel ECS & VisBuffer pipeline."""
    var g = SimModelGraph()
    var e_ents = SimExpr()
    _ = e_ents.clamp_v(e_ents.param(0), e_ents.const_f(1000.0), e_ents.const_f(100000.0))
    var v_ents = g.add_let("ents", e_ents^)

    var e_lod = SimExpr()
    _ = e_lod.clamp_v(e_lod.param(1), e_lod.const_f(0.5), e_lod.const_f(2.0))
    var v_lod = g.add_let("lod", e_lod^)

    var e_w = SimExpr()
    _ = e_w.clamp_v(e_w.param(2), e_w.const_f(1.0), e_w.const_f(16.0))
    var v_w = g.add_let("workers", e_w^)

    var e_sp = SimExpr()
    var sp_d = e_sp.add(
        e_sp.const_f(1.0),
        e_sp.mul(e_sp.const_f(0.06), e_sp.sub(e_sp.ref_var(v_w), e_sp.const_f(1.0))),
    )
    _ = e_sp.div(e_sp.ref_var(v_w), sp_d)
    var v_sp = g.add_let("speedup", e_sp^)

    var e_ecs = SimExpr()
    _ = e_ecs.div(e_ecs.mul(e_ecs.ref_var(v_ents), e_ecs.const_f(0.00018)), e_ecs.ref_var(v_sp))
    var v_ecs = g.add_let("ecs_ms", e_ecs^)

    var e_cull = SimExpr()
    _ = e_cull.min_v(
        e_cull.const_f(94.0),
        e_cull.add(e_cull.const_f(62.0), e_cull.mul(e_cull.ref_var(v_lod), e_cull.const_f(14.0))),
    )
    var v_cull = g.add_let("cull", e_cull^)

    var e_gpu = SimExpr()
    var tr0 = e_gpu.mul(e_gpu.ref_var(v_ents), e_gpu.const_f(0.00014))
    var tr1 = e_gpu.sub(e_gpu.const_f(1.0), e_gpu.mul(e_gpu.ref_var(v_cull), e_gpu.const_f(0.01)))
    var tr2 = e_gpu.div(e_gpu.const_f(1.6), e_gpu.ref_var(v_lod))
    var tris = e_gpu.mul(e_gpu.mul(tr0, tr1), tr2)
    _ = e_gpu.add(e_gpu.const_f(2.2), e_gpu.mul(tris, e_gpu.const_f(2.4)))
    var v_gpu = g.add_let("gpu_ms", e_gpu^)

    var m_ms = SimExpr()
    _ = m_ms.add(m_ms.max_v(m_ms.ref_var(v_ecs), m_ms.ref_var(v_gpu)), m_ms.const_f(1.1))
    g.add_metric("frame_ms", "Frame Time", "ms", "teal", m_ms^)

    var m_sp = SimExpr()
    _ = m_sp.ref_var(v_sp)
    g.add_metric("ecs_speedup", "ECS Speedup", "x", "orange", m_sp^)

    var m_cull = SimExpr()
    _ = m_cull.ref_var(v_cull)
    g.add_metric("cull_ratio", "Hi-Z Culled", "%", "cobalt", m_cull^)

    var m_ek = SimExpr()
    _ = m_ek.mul(m_ek.ref_var(v_ents), m_ek.const_f(0.001))
    g.add_metric("ents_k", "Active Entities", "k", "gold", m_ek^)
    return g^


def resolve_deck_sim_graph(deck: ExplainerDeck) -> SimModelGraph:
    """Returns `deck.sim_graph` if authored, else resolves the built-in `SimExpr` AST for `deck.sim_id`."""
    if not deck.sim_graph.is_empty():
        return deck.sim_graph.copy()
    if deck.sim_id == "turbofan":
        return _build_turbofan_sim_graph()
    if deck.sim_id == "v6_engine":
        return _build_v6_sim_graph()
    return _build_pipeline_sim_graph()


def evaluate_explainer_sim(deck: ExplainerDeck, params: List[Float32]) -> ExplainerSimOutput:
    """Single source of truth evaluating the deck's `SimExpr` AST for telemetry, variants & challenges."""
    var out = ExplainerSimOutput()
    var graph = resolve_deck_sim_graph(deck)
    out.telemetry = graph.eval_mojo(params)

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
    d.sim_graph = _build_turbofan_sim_graph()
    # Live slider-coupled 3D kinematics & staged disassembly
    d.kinematics.append(PartKinematicBinding("nacelle", 0, Vec3(0.0, 0.55, 0.0), True, KIN_NONE))
    d.kinematics.append(PartKinematicBinding("core_casing", 1, Vec3(0.0, -0.35, 0.35), True, KIN_NONE))
    d.kinematics.append(PartKinematicBinding("intake_fan", 1, Vec3(-0.75, 0.0, 0.0), False, KIN_SPIN_X, Vec3(-0.85, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), SimExpr.param_scaled(1, Float32(9.0), Float32(1.5)), SimExpr.constant(Float32(1.0))))
    d.kinematics.append(PartKinematicBinding("compressor", 2, Vec3(-0.25, 0.0, 0.0), False, KIN_SPIN_X, Vec3(-0.20, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), SimExpr.param_scaled(1, Float32(14.0), Float32(2.0)), SimExpr.constant(Float32(1.0))))
    d.kinematics.append(PartKinematicBinding("combustor", 2, Vec3(0.25, 0.0, 0.0), False, KIN_SCALE_PULSE, Vec3(0.30, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), SimExpr.param_scaled(1, Float32(8.0), Float32(2.0)), SimExpr.param_scaled(1, Float32(0.14))))
    d.kinematics.append(PartKinematicBinding("turbine", 2, Vec3(0.70, 0.0, 0.0), False, KIN_SPIN_X, Vec3(0.75, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), SimExpr.param_scaled(1, Float32(-14.0), Float32(-2.0)), SimExpr.constant(Float32(1.0))))
    d.kinematics.append(PartKinematicBinding("main_shaft", 3, Vec3(0.0, 0.0, 0.0), False, KIN_SPIN_X, Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), SimExpr.param_scaled(1, Float32(9.0), Float32(1.5)), SimExpr.constant(Float32(1.0))))
    d.kinematics.append(PartKinematicBinding("bypass_air", 1, Vec3(0.0, 0.35, 0.0), False, KIN_SCALE_PULSE, Vec3(0.0, 0.62, 0.0), Vec3(1.0, 0.0, 0.0), SimExpr.param_scaled(0, Float32(0.5), Float32(1.5)), SimExpr.param_scaled(0, Float32(0.025))))
    d.kinematics.append(PartKinematicBinding("exhaust_plume", 2, Vec3(0.55, 0.0, 0.0), False, KIN_SCALE_PULSE, Vec3(1.45, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), SimExpr.param_scaled(1, Float32(10.0), Float32(2.0)), SimExpr.param_scaled(1, Float32(0.22))))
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
    d.sim_graph = _build_v6_sim_graph()
    # Live RPM-coupled crankshaft spin, piston reciprocation, and cutaway block explode
    d.kinematics.append(PartKinematicBinding("engine_block", 0, Vec3(0.0, -0.45, 0.0), True, KIN_NONE))
    d.kinematics.append(PartKinematicBinding("bank_left", 0, Vec3(0.0, 0.42, 0.48), True, KIN_NONE))
    d.kinematics.append(PartKinematicBinding("bank_right", 0, Vec3(0.0, 0.42, -0.48), True, KIN_NONE))
    d.kinematics.append(PartKinematicBinding("crankshaft", 2, Vec3(0.0, -0.15, 0.0), False, KIN_SPIN_X, Vec3(0.0, -0.42, 0.0), Vec3(1.0, 0.0, 0.0), SimExpr.param_scaled(0, Float32(0.004)), SimExpr.constant(Float32(1.0))))
    d.kinematics.append(PartKinematicBinding("flywheel", 1, Vec3(-0.55, 0.0, 0.0), False, KIN_SPIN_X, Vec3(-1.22, -0.42, 0.0), Vec3(1.0, 0.0, 0.0), SimExpr.param_scaled(0, Float32(0.004)), SimExpr.constant(Float32(1.0))))
    d.kinematics.append(PartKinematicBinding("piston_l1", 1, Vec3(0.0, 0.30, 0.25), False, KIN_RECIPROCATE, Vec3(0.0, 0.52, 0.42), bank_l_axis, SimExpr.param_scaled(0, Float32(0.004)), SimExpr.constant(Float32(0.14))))
    d.kinematics.append(PartKinematicBinding("piston_r1", 1, Vec3(0.0, 0.30, -0.25), False, KIN_RECIPROCATE, Vec3(0.0, 0.28, -0.30), bank_r_axis, SimExpr.param_scaled(0, Float32(0.004), Float32(1.0)), SimExpr.constant(Float32(-0.14))))
    d.kinematics.append(PartKinematicBinding("power_stroke", 1, Vec3(0.0, 0.45, 0.32), False, KIN_SCALE_PULSE, Vec3(0.0, 0.72, 0.52), bank_l_axis, SimExpr.param_scaled(0, Float32(0.004)), SimExpr.param_scaled(1, Float32(0.28))))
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
    d.sim_graph = _build_pipeline_sim_graph()
    return d^


def explainer_preset_by_name(name: String) -> ExplainerDeck:
    if name == "v6_engine": return _deck_v6_engine()
    if name == "flint_pipeline": return _deck_flint_pipeline()
    return _deck_turbofan()
