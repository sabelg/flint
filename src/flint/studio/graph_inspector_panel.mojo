"""Read/Debug-First Visual Graph Inspector with Safe Param Tweak & 1-Click Eject to Mojo
(`flint.studio.graph_inspector_panel`).

STRICT ROUND 3 GUARDRAIL: This module is **STRICTLY Read/Debug-First + Safe Parameter Tweak +
1-Click Eject to Mojo**. It NEVER implements a visual node-scripting VM or arbitrary graph
execution runtime; `.mojo` source code remains the single human- and AI-readable source of truth.

Inspects 3 live pure-Mojo engine graph IRs inside `PANEL_GRAPH_INSPECTOR`:
  1. `GRAPH_MODE_SHADER_IR`: `SurfaceShader.compile_ir()` (`ShaderIrGraph`) SSA nodes, def-use
     wires, portability & op counts, editable `ShaderParamBlock` sliders -> 1-click Mojo shader code.
  2. `GRAPH_MODE_BEHAVIOR_TREE`: live `BehaviorTree` + `BtExecutionState` (`BT_SUCCESS` emerald /
     `BT_RUNNING` amber / `BT_FAILURE` rose), safe `param_f32` tweaks & pinned Blackboard values
     -> 1-click Mojo `BehaviorTree` builder code.
  3. `GRAPH_MODE_WORLD_RECIPE`: live `WorldRecipeGraph` DAG with `RecipeCache` HIT/MISS badges,
     content hashes, safe `RecipeParam` sliders synced with F6 `TweakPanel`, stage solo toggle
     -> 1-click Mojo `WorldRecipeGraph` source code.
"""
from std.collections import List
from std.math import isfinite, max, min
from std.memory import bitcast
from flint.ai.behavior_tree import (
    BT_FAILURE,
    BT_NODE_ACTION,
    BT_NODE_BLACKBOARD_CMP,
    BT_NODE_COOLDOWN,
    BT_NODE_FORCE_FAILURE,
    BT_NODE_INVERTER,
    BT_NODE_PARALLEL,
    BT_NODE_REPEAT,
    BT_NODE_SELECTOR,
    BT_NODE_SEQUENCE,
    BT_NODE_SERVICE,
    BT_NODE_SUBTREE,
    BT_NODE_SUCCEEDER,
    BT_NODE_TIMEOUT,
    BT_NODE_UTILITY_SELECT,
    BT_NODE_WAIT,
    BT_RUNNING,
    BT_SUCCESS,
    BehaviorTree,
    Blackboard,
    BtExecutionState,
)
from flint.app.engine_app import Resource
from flint.assets.json_write import json_quote
from flint.procedural.world_recipe import (
    RECIPE_OP_BIOME_SCATTER,
    RECIPE_OP_SDF_PROP,
    RECIPE_OP_SPLINE_CARVE,
    RECIPE_OP_TERRAIN,
    RECIPE_OP_WEATHERING,
    RECIPE_OP_WFC_SETTLEMENT,
    WorldRecipeGraph,
    recipe_op_name,
)
from flint.render.font import SdfFont
from flint.render.shader_dsl import (
    IR_OP_CONST_BOOL,
    IR_OP_CONST_F32,
    IR_OP_CONST_I32,
    IR_OP_CONST_U32,
    IR_OP_CONSTRUCT_VEC2,
    IR_OP_CONSTRUCT_VEC3,
    IR_OP_CONSTRUCT_VEC4,
    IR_OP_COS,
    IR_OP_EXP2,
    IR_OP_EXTRACT,
    IR_OP_FABS,
    IR_OP_FADD,
    IR_OP_FCLAMP,
    IR_OP_FDIV,
    IR_OP_FLOOR,
    IR_OP_FMA,
    IR_OP_FMAX,
    IR_OP_FMIN,
    IR_OP_FMUL,
    IR_OP_FNEG,
    IR_OP_FRACT,
    IR_OP_FSUB,
    IR_OP_INPUT,
    IR_OP_LOG2,
    IR_OP_PARAM_F32,
    IR_OP_POW,
    IR_OP_RSQRT,
    IR_OP_SAMPLE_2D,
    IR_OP_SAMPLE_GRAD,
    IR_OP_SAMPLE_LOD,
    IR_OP_SELECT_F32,
    IR_OP_SELECT_U32,
    IR_OP_SIN,
    IR_OP_SQRT,
    IR_OP_VEC_CROSS,
    IR_OP_VEC_DOT,
    IR_TYPE_BOOL,
    IR_TYPE_F32,
    IR_TYPE_I32,
    IR_TYPE_U32,
    IR_TYPE_UVEC2,
    IR_TYPE_VEC2,
    IR_TYPE_VEC3,
    IR_TYPE_VEC4,
    SHADER_PARAM_KIND_FLOAT,
    ShaderIrGraph,
    ShaderIrInput,
    ShaderIrInst,
    ShaderIrOutput,
    ShaderParamBlock,
    ir_op_name,
    ir_type_name,
    validate_ir,
)
from flint.ui.context import UiContext
from flint.ui.draw_list import UI_FLAG_BORDER, UI_FLAG_TOP_BEVEL, UiDrawList
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme, rgba8, rgba8_with_alpha
from flint.vfx.effect_tree import (
    EffectTree,
    VFX_CARRIER_BILLBOARD,
    VFX_CARRIER_LIGHT,
    VFX_CARRIER_MESH,
    VFX_CARRIER_SCREEN,
    VFX_CARRIER_STRIP,
    VFX_KIND_MESH,
    VFX_KIND_PARTICLE,
    VFX_KIND_PARTICLE_STRIP,
    VFX_KIND_SCREEN,
    VFX_KIND_SPAWN_MACHINE,
    VFX_REL_EMITS,
    VFX_REL_ILLUMINATES,
    VFX_REL_TRIGGERS,
    VFX_ROLE_EVENT_BURST,
    VFX_ROLE_LIGHT_SOURCE,
    VFX_ROLE_MAIN_FORM,
    VFX_ROLE_SUPPORT_FORM,
    VFX_ROLE_TRAIL,
    VfxElement,
    VfxRelation,
)

comptime GRAPH_MODE_SHADER_IR: Int = 0
comptime GRAPH_MODE_BEHAVIOR_TREE: Int = 1
comptime GRAPH_MODE_WORLD_RECIPE: Int = 2
comptime GRAPH_MODE_VFX_GRAPH: Int = 3

comptime GRAPH_ACT_NONE: Int = 0
comptime GRAPH_ACT_EJECT_MOJO: Int = 1
comptime GRAPH_ACT_PARAM_TWEAKED: Int = 2
comptime GRAPH_ACT_REEVAL_RECIPE: Int = 3
comptime GRAPH_ACT_COMPILE_APPLY: Int = 4
comptime GRAPH_ACT_NODE_ADDED: Int = 5
comptime GRAPH_ACT_NODE_DELETED: Int = 6

comptime NODE_BADGE_IDLE: Int = 0
comptime NODE_BADGE_OK: Int = 1       # BT_SUCCESS / Cache HIT / Valid SSA
comptime NODE_BADGE_RUNNING: Int = 2  # BT_RUNNING / Cache MISS / Active
comptime NODE_BADGE_FAIL: Int = 3     # BT_FAILURE / Non-portable / Disabled


def _gi_fmt_2dp(v: Float32) -> String:
    var c = v if isfinite(v) else Float32(0.0)
    var neg = c < Float32(0.0)
    var av = -c if neg else c
    var scaled = Int(av * Float32(100.0) + Float32(0.5))
    var frac = scaled % 100
    var fs = ("0" + String(frac)) if frac < 10 else String(frac)
    return ("-" if neg else "") + String(scaled // 100) + "." + fs


def _gi_draw_text(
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


def _gi_hit(mx: Float32, my: Float32, x: Float32, y: Float32, w: Float32, h: Float32) -> Bool:
    return mx >= x and mx <= x + w and my >= y and my <= y + h


def _gi_parse_uint_after(s: String, start_byte: Int) -> Int:
    var b = s.as_bytes()
    var n = len(b)
    var i = start_byte
    while i < n and (b[i] == UInt8(32) or b[i] == UInt8(9)):
        i += 1
    var found = False
    var acc = 0
    while i < n and b[i] >= UInt8(48) and b[i] <= UInt8(57):
        found = True
        acc = acc * 10 + Int(b[i] - UInt8(48))
        i += 1
    return acc if found else -1


def _gi_parse_f32_opt(s: String, fallback: Float32) -> Float32:
    var b = s.as_bytes()
    var n = len(b)
    var i = 0
    while i < n and not (
        (b[i] >= UInt8(48) and b[i] <= UInt8(57))
        or b[i] == UInt8(45)
        or b[i] == UInt8(46)
    ):
        i += 1
    if i >= n:
        return fallback
    var neg = False
    if b[i] == UInt8(45):
        neg = True
        i += 1
    var found = False
    var val = Float64(0.0)
    while i < n and b[i] >= UInt8(48) and b[i] <= UInt8(57):
        found = True
        val = val * 10.0 + Float64(Int(b[i] - UInt8(48)))
        i += 1
    if i < n and b[i] == UInt8(46):
        i += 1
        var scale = 0.1
        while i < n and b[i] >= UInt8(48) and b[i] <= UInt8(57):
            found = True
            val += Float64(Int(b[i] - UInt8(48))) * scale
            scale *= 0.1
            i += 1
    if not found:
        return fallback
    return Float32(-val if neg else val)


def _shader_type_from_label(s: String) -> Int:
    var low = s.lower()
    if low.find("vec4").or_else(-1) >= 0: return IR_TYPE_VEC4
    if low.find("vec3").or_else(-1) >= 0: return IR_TYPE_VEC3
    if low.find("vec2").or_else(-1) >= 0: return IR_TYPE_VEC2
    if low.find("bool").or_else(-1) >= 0: return IR_TYPE_BOOL
    if low.find("u32").or_else(-1) >= 0: return IR_TYPE_U32
    if low.find("i32").or_else(-1) >= 0: return IR_TYPE_I32
    return IR_TYPE_F32


def _shader_op_from_label(title: String, subtitle: String, in_count: Int) -> Tuple[Int, Bool]:
    """Maps a visual node's title/subtitle to a `ShaderIrGraph` SSA opcode."""
    var t = title.lower()
    var sub = subtitle.lower()
    if t == "const_f32" or t == "const" or t == "float" or sub.find("const_f32").or_else(-1) >= 0:
        return (IR_OP_CONST_F32, True)
    if t == "const_u32": return (IR_OP_CONST_U32, True)
    if t == "const_i32": return (IR_OP_CONST_I32, True)
    if t == "const_bool": return (IR_OP_CONST_BOOL, True)
    if t == "param_f32" or t == "param": return (IR_OP_PARAM_F32, True)
    if t == "input": return (IR_OP_INPUT, True)
    if t == "fneg" or t == "neg": return (IR_OP_FNEG, True)
    if t == "fadd" or t == "add" or sub.find("fadd").or_else(-1) >= 0: return (IR_OP_FADD, True)
    if t == "fsub" or t == "sub" or sub.find("fsub").or_else(-1) >= 0: return (IR_OP_FSUB, True)
    if t == "fmul" or t == "mul" or t == "multiply" or sub.find("fmul").or_else(-1) >= 0: return (IR_OP_FMUL, True)
    if t == "fdiv" or t == "div": return (IR_OP_FDIV, True)
    if t == "fma" or t == "mad": return (IR_OP_FMA, True)
    if t == "fabs" or t == "abs": return (IR_OP_FABS, True)
    if t == "floor": return (IR_OP_FLOOR, True)
    if t == "fract": return (IR_OP_FRACT, True)
    if t == "sin": return (IR_OP_SIN, True)
    if t == "cos": return (IR_OP_COS, True)
    if t == "pow": return (IR_OP_POW, True)
    if t == "exp2": return (IR_OP_EXP2, True)
    if t == "log2": return (IR_OP_LOG2, True)
    if t == "sqrt": return (IR_OP_SQRT, True)
    if t == "rsqrt": return (IR_OP_RSQRT, True)
    if t == "fmin" or t == "min": return (IR_OP_FMIN, True)
    if t == "fmax" or t == "max": return (IR_OP_FMAX, True)
    if t == "fclamp" or t == "clamp": return (IR_OP_FCLAMP, True)
    if t == "select_f32" or t == "select": return (IR_OP_SELECT_F32, True)
    if t == "vec2" or t == "construct_vec2": return (IR_OP_CONSTRUCT_VEC2, True)
    if t == "vec3" or t == "construct_vec3": return (IR_OP_CONSTRUCT_VEC3, True)
    if t == "vec4" or t == "construct_vec4": return (IR_OP_CONSTRUCT_VEC4, True)
    if t == "extract": return (IR_OP_EXTRACT, True)
    if t == "dot" or t == "vec_dot": return (IR_OP_VEC_DOT, True)
    if t == "cross" or t == "vec_cross": return (IR_OP_VEC_CROSS, True)
    if in_count >= 3:
        return (IR_OP_FMA, False)
    if in_count == 2:
        return (IR_OP_FMUL, False)
    if in_count == 1:
        return (IR_OP_FABS, False)
    return (IR_OP_CONST_F32, False)


def _vfx_sanitize_id(title: String, idx: Int) -> String:
    var out = String("")
    var bs = title.as_bytes()
    for i in range(len(bs)):
        var c = bs[i]
        var is_alnum = (
            (c >= UInt8(65) and c <= UInt8(90))
            or (c >= UInt8(97) and c <= UInt8(122))
            or (c >= UInt8(48) and c <= UInt8(57))
            or c == UInt8(95)
            or c == UInt8(45)
        )
        if is_alnum:
            out += chr(Int(c))
        elif c == UInt8(32) or c == UInt8(46):
            out += "_"
    if out.byte_length() == 0:
        return "elem_" + String(idx)
    return out


def bt_node_kind_label(kind: UInt8) -> String:
    if kind == BT_NODE_SEQUENCE: return "Sequence"
    if kind == BT_NODE_SELECTOR: return "Selector"
    if kind == BT_NODE_PARALLEL: return "Parallel"
    if kind == BT_NODE_INVERTER: return "Inverter"
    if kind == BT_NODE_COOLDOWN: return "Cooldown"
    if kind == BT_NODE_BLACKBOARD_CMP: return "BlackboardCmp"
    if kind == BT_NODE_UTILITY_SELECT: return "UtilitySelect"
    if kind == BT_NODE_ACTION: return "Action"
    if kind == BT_NODE_REPEAT: return "Repeat"
    if kind == BT_NODE_TIMEOUT: return "Timeout"
    if kind == BT_NODE_SUCCEEDER: return "Succeeder"
    if kind == BT_NODE_FORCE_FAILURE: return "ForceFailure"
    if kind == BT_NODE_WAIT: return "Wait"
    if kind == BT_NODE_SUBTREE: return "Subtree"
    if kind == BT_NODE_SERVICE: return "Service"
    return "Node"


@fieldwise_init
struct VisualGraphNode(Copyable, Movable):
    """Read-only visual debug node produced by one of the 3 graph adapters."""
    var id: Int
    var title: String
    var subtitle: String
    var badge_text: String
    var badge_kind: Int
    var layer: Int
    var order_in_layer: Int
    var x: Float32
    var y: Float32


@fieldwise_init
struct VisualGraphEdge(Copyable, ImplicitlyCopyable, Movable):
    var src_idx: Int
    var dst_idx: Int
    var src_pin: Int
    var dst_pin: Int

    def __init__(out self, src_idx: Int, dst_idx: Int):
        self.src_idx = src_idx
        self.dst_idx = dst_idx
        self.src_pin = 0
        self.dst_pin = 0


@fieldwise_init
struct SafeGraphParam(Copyable, Movable):
    """Safe numeric parameter tweak bound to F6 `TweakPanel` (never arbitrary scripting!)."""
    var owner_node_id: Int
    var name: String
    var value: Float32
    var min_val: Float32
    var max_val: Float32


struct GraphInspectorAction(Copyable, Movable):
    """Typed action returned by `draw_graph_inspector_panel`."""
    var kind: Int
    var ejected_path: String
    var ejected_source: String
    var param_index: Int
    var param_value: Float32

    def __init__(out self, kind: Int = GRAPH_ACT_NONE):
        self.kind = kind
        self.ejected_path = String("")
        self.ejected_source = String("")
        self.param_index = -1
        self.param_value = Float32(0.0)


def compute_sugiyama_layers(mut nodes: List[VisualGraphNode], edges: List[VisualGraphEdge]):
    """Deterministic Sugiyama-style layered DAG auto-layout (longest-path layering + barycenter pass)."""
    var n = len(nodes)
    if n == 0:
        return
    var layer = List[Int](length=n, fill=0)
    # Longest-path topological relaxation (bounded by n iterations so cycles terminate cleanly)
    for _ in range(n):
        var changed = False
        for ei in range(len(edges)):
            var s = edges[ei].src_idx
            var d = edges[ei].dst_idx
            if s >= 0 and s < n and d >= 0 and d < n and s != d:
                if layer[d] < layer[s] + 1:
                    layer[d] = min(n - 1, layer[s] + 1)
                    changed = True
        if not changed:
            break

    var max_l = 0
    for i in range(n):
        nodes[i].layer = layer[i]
        if layer[i] > max_l:
            max_l = layer[i]

    var counts = List[Int](length=max_l + 1, fill=0)
    for i in range(n):
        var l = nodes[i].layer
        nodes[i].order_in_layer = counts[l]
        counts[l] += 1

    # Single barycenter ordering pass per layer > 0 to reduce edge crossings
    for l in range(1, max_l + 1):
        var in_layer = List[Int]()
        for i in range(n):
            if nodes[i].layer == l:
                in_layer.append(i)
        var scores = List[Float32](capacity=len(in_layer))
        for k in range(len(in_layer)):
            var nid = in_layer[k]
            var acc = Float32(0.0)
            var cnt = 0
            for ei in range(len(edges)):
                if edges[ei].dst_idx == nid and edges[ei].src_idx >= 0 and edges[ei].src_idx < n:
                    acc += Float32(nodes[edges[ei].src_idx].order_in_layer)
                    cnt += 1
            scores.append(acc / Float32(cnt) if cnt > 0 else Float32(nodes[nid].order_in_layer))
        # Insertion sort by barycenter score
        for i in range(1, len(in_layer)):
            var k_id = in_layer[i]
            var k_sc = scores[i]
            var j = i - 1
            while j >= 0 and scores[j] > k_sc:
                in_layer[j + 1] = in_layer[j]
                scores[j + 1] = scores[j]
                j -= 1
            in_layer[j + 1] = k_id
            scores[j + 1] = k_sc
        for k in range(len(in_layer)):
            nodes[in_layer[k]].order_in_layer = k

    # Assign normalized canvas coordinates
    var col_w = Float32(154.0)
    var row_h = Float32(54.0)
    for i in range(n):
        nodes[i].x = Float32(12.0) + Float32(nodes[i].layer) * col_w
        nodes[i].y = Float32(12.0) + Float32(nodes[i].order_in_layer) * row_h


struct GraphInspectorState(Copyable, Movable, Resource):
    """Live ECS resource backing Read/Debug-First `PANEL_GRAPH_INSPECTOR`."""
    comptime RESOURCE_ID: UInt64 = UInt64(0x464C545F47525048)

    var mode: Int
    var graph_title: String
    var nodes: List[VisualGraphNode]
    var edges: List[VisualGraphEdge]
    var params: List[SafeGraphParam]
    var selected_node: Int
    var solo_stage_id: Int
    var pan_x: Float32
    var pan_y: Float32
    var zoom: Float32
    var is_panning: Bool
    var shader_ir_inst_count: Int
    var shader_ir_portable: Bool
    var shader_ir_truncated: Bool
    var shader_params: ShaderParamBlock
    var cached_shader_ir: ShaderIrGraph
    var has_cached_shader_ir: Bool
    var cached_world_recipe: WorldRecipeGraph
    var has_cached_world_recipe: Bool
    var bt_bb_summary: String
    var recipe_cache_hits: Int
    var recipe_cache_misses: Int
    var last_ejected_mojo: String
    var last_ejected_path: String
    var last_compiled_flvfx: String
    var eject_count: Int
    var live_compile_count: Int
    var bound_entity_id: Int
    var params_dirty: Bool

    def __init__(out self):
        self.mode = GRAPH_MODE_SHADER_IR
        self.graph_title = String("(no graph bound)")
        self.nodes = List[VisualGraphNode]()
        self.edges = List[VisualGraphEdge]()
        self.params = List[SafeGraphParam]()
        self.selected_node = -1
        self.solo_stage_id = -1
        self.pan_x = Float32(0.0)
        self.pan_y = Float32(0.0)
        self.zoom = Float32(1.0)
        self.is_panning = False
        self.shader_ir_inst_count = 0
        self.shader_ir_portable = True
        self.shader_ir_truncated = False
        self.shader_params = ShaderParamBlock()
        self.cached_shader_ir = ShaderIrGraph()
        self.has_cached_shader_ir = False
        self.cached_world_recipe = WorldRecipeGraph()
        self.has_cached_world_recipe = False
        self.bt_bb_summary = String("")
        self.recipe_cache_hits = 0
        self.recipe_cache_misses = 0
        self.last_ejected_mojo = String("")
        self.last_ejected_path = String("")
        self.last_compiled_flvfx = String("")
        self.eject_count = 0
        self.live_compile_count = 0
        self.bound_entity_id = -1
        self.params_dirty = False

    def load_shader_ir(mut self, ir: ShaderIrGraph):
        """Read-only adapter: projects a compiled `SurfaceShader` SSA IR into layered DAG nodes."""
        self.mode = GRAPH_MODE_SHADER_IR
        self.graph_title = "SurfaceShader: " + ir.name
        self.nodes.clear()
        self.edges.clear()
        self.params.clear()
        self.selected_node = -1
        self.params_dirty = False
        self.shader_ir_inst_count = ir.inst_count()
        self.shader_ir_portable = ir.is_portable
        self.shader_params = ir.params.copy()
        self.cached_shader_ir = ir.copy()
        self.has_cached_shader_ir = True

        var id_to_node = List[Tuple[UInt32, Int]]()
        var header_input_ids = List[UInt32]()
        comptime MAX_VIS_INPUTS: Int = 128
        comptime MAX_VIS_INSTS: Int = 256
        var max_in = min(MAX_VIS_INPUTS, len(ir.inputs))
        self.shader_ir_truncated = len(ir.inputs) > MAX_VIS_INPUTS

        # Inputs (no duplication with header `IR_OP_INPUT` / `IR_OP_PARAM_F32` insts below)
        for i in range(max_in):
            ref inp = ir.inputs[i]
            var idx = len(self.nodes)
            var b_txt = ("p" + String(inp.param_slot)) if inp.param_slot >= 0 else ir_type_name(inp.type_kind)
            self.nodes.append(VisualGraphNode(idx, inp.name, "%" + String(inp.id), b_txt, NODE_BADGE_OK, 0, 0, Float32(0.0), Float32(0.0)))
            id_to_node.append((inp.id, idx))
            header_input_ids.append(inp.id)

        # SSA Instructions (skip header `IR_OP_INPUT`/`IR_OP_PARAM_F32` already projected from `ir.inputs`)
        var vis_insts_emitted = 0
        for i in range(len(ir.insts)):
            ref ins = ir.insts[i]
            if (ins.op == IR_OP_INPUT or ins.op == IR_OP_PARAM_F32) and ins.result_id != 0:
                var already_header = False
                for hi in range(len(header_input_ids)):
                    if header_input_ids[hi] == ins.result_id:
                        already_header = True
                        break
                if already_header:
                    continue
            if vis_insts_emitted >= MAX_VIS_INSTS:
                self.shader_ir_truncated = True
                break
            vis_insts_emitted += 1
            var idx = len(self.nodes)
            var op_s = ir_op_name(ins.op)
            var sub = ("%" + String(ins.result_id) + " : " + ir_type_name(ins.result_type)) if ins.result_id != 0 else ins.label
            self.nodes.append(
                VisualGraphNode(
                    idx,
                    op_s,
                    sub,
                    "SSA",
                    NODE_BADGE_OK if ir.is_portable else NODE_BADGE_FAIL,
                    0, 0, Float32(0.0), Float32(0.0),
                )
            )
            if ins.result_id != 0:
                id_to_node.append((ins.result_id, idx))
            # Connect def-use edges from inputs / prior SSA results preserving pin order
            var ops = [ins.a, ins.b, ins.c, ins.d]
            for oi in range(4):
                var ref_id = ops[oi]
                if ref_id == 0:
                    continue
                for m in range(len(id_to_node)):
                    if id_to_node[m][0] == ref_id and id_to_node[m][1] != idx:
                        self.edges.append(VisualGraphEdge(id_to_node[m][1], idx, 0, oi))
                        break

        # Outputs
        for i in range(len(ir.outputs)):
            ref outp = ir.outputs[i]
            var idx = len(self.nodes)
            self.nodes.append(VisualGraphNode(idx, "out." + outp.name, "%" + String(outp.id), ir_type_name(outp.type_kind), NODE_BADGE_RUNNING, 0, 0, Float32(0.0), Float32(0.0)))
            for m in range(len(id_to_node)):
                if id_to_node[m][0] == outp.id:
                    self.edges.append(VisualGraphEdge(id_to_node[m][1], idx))
                    break

        # Safe editable parameters from `ShaderParamBlock`
        for pi in range(len(ir.params.specs)):
            ref sp = ir.params.specs[pi]
            if sp.kind == SHADER_PARAM_KIND_FLOAT and sp.slot >= 0 and sp.slot < 16:
                self.params.append(SafeGraphParam(sp.slot, sp.name, ir.params.values[sp.slot], sp.min_val, sp.max_val))

        compute_sugiyama_layers(self.nodes, self.edges)

    def load_behavior_tree(
        mut self,
        tree: BehaviorTree,
        exec_state: BtExecutionState,
        bb: Blackboard,
        entity_label: String = "NPC",
    ):
        """Read/Debug adapter: projects live `BehaviorTree` + `BtExecutionState` execution badges
        while preserving user-tweaked `self.params` when re-syncing the same tree."""
        var next_title = "BehaviorTree: " + entity_label
        var same_tree = (
            self.mode == GRAPH_MODE_BEHAVIOR_TREE
            and self.graph_title == next_title
            and len(self.nodes) == len(tree.nodes)
        )
        var prev_params = self.params.copy() if same_tree else List[SafeGraphParam]()
        self.mode = GRAPH_MODE_BEHAVIOR_TREE
        self.graph_title = next_title
        self.nodes.clear()
        self.edges.clear()
        self.params.clear()

        for i in range(len(tree.nodes)):
            ref nd = tree.nodes[i]
            var badge = NODE_BADGE_IDLE
            var b_txt = String("IDLE")
            if exec_state.is_node_running(i):
                badge = NODE_BADGE_RUNNING
                b_txt = String("RUNNING")
            elif nd.kind == BT_NODE_ACTION and Int(nd.action_id) >= 0 and Int(nd.action_id) < len(exec_state.action_statuses):
                var st = exec_state.action_statuses[Int(nd.action_id)]
                if st == BT_SUCCESS:
                    badge = NODE_BADGE_OK
                    b_txt = String("SUCCESS")
                elif st == BT_RUNNING:
                    badge = NODE_BADGE_RUNNING
                    b_txt = String("RUNNING")
                elif st == BT_FAILURE:
                    badge = NODE_BADGE_FAIL
                    b_txt = String("FAILURE")
            elif nd.kind == BT_NODE_BLACKBOARD_CMP:
                var cond_ok = nd.eval_condition(bb)
                badge = NODE_BADGE_OK if cond_ok else NODE_BADGE_FAIL
                b_txt = String("TRUE") if cond_ok else String("FALSE")

            var p_val = nd.param_f32
            if same_tree and self.params_dirty:
                for pi in range(len(prev_params)):
                    if prev_params[pi].owner_node_id == i:
                        p_val = prev_params[pi].value
                        break

            var sub = (
                "act=" + String(Int(nd.action_id))
                if nd.action_id >= 0
                else ("p=" + _gi_fmt_2dp(p_val))
            )
            self.nodes.append(VisualGraphNode(i, bt_node_kind_label(nd.kind), sub, b_txt, badge, 0, 0, Float32(0.0), Float32(0.0)))
            if nd.parent_idx >= 0 and Int(nd.parent_idx) < len(tree.nodes):
                self.edges.append(VisualGraphEdge(Int(nd.parent_idx), i))
            if nd.kind == BT_NODE_WAIT or nd.kind == BT_NODE_COOLDOWN or nd.kind == BT_NODE_TIMEOUT or nd.kind == BT_NODE_BLACKBOARD_CMP:
                self.params.append(SafeGraphParam(i, bt_node_kind_label(nd.kind) + "#" + String(i) + ".param", p_val, Float32(0.0), Float32(20.0)))

        if not same_tree:
            self.params_dirty = False
        self.bt_bb_summary = (
            "t=" + _gi_fmt_2dp(exec_state.time_s)
            + "s · running=" + String(exec_state.running_node)
            + " · aborts=" + String(exec_state.aborts_triggered)
        )
        compute_sugiyama_layers(self.nodes, self.edges)

    def sync_behavior_tree_live(
        mut self,
        tree: BehaviorTree,
        exec_state: BtExecutionState,
        bb: Blackboard,
        entity_label: String,
        entity_id: Int,
    ):
        """Per-frame live refresh: updates execution badges without rebuilding/clobbering `self.params`
        when the same entity's tree topology is already bound."""
        var next_title = "BehaviorTree: " + entity_label
        if (
            self.mode == GRAPH_MODE_BEHAVIOR_TREE
            and self.bound_entity_id == entity_id
            and self.graph_title == next_title
            and len(self.nodes) == len(tree.nodes)
        ):
            for i in range(len(tree.nodes)):
                ref nd = tree.nodes[i]
                var badge = NODE_BADGE_IDLE
                var b_txt = String("IDLE")
                if exec_state.is_node_running(i):
                    badge = NODE_BADGE_RUNNING
                    b_txt = String("RUNNING")
                elif nd.kind == BT_NODE_ACTION and Int(nd.action_id) >= 0 and Int(nd.action_id) < len(exec_state.action_statuses):
                    var st = exec_state.action_statuses[Int(nd.action_id)]
                    if st == BT_SUCCESS:
                        badge = NODE_BADGE_OK
                        b_txt = String("SUCCESS")
                    elif st == BT_RUNNING:
                        badge = NODE_BADGE_RUNNING
                        b_txt = String("RUNNING")
                    elif st == BT_FAILURE:
                        badge = NODE_BADGE_FAIL
                        b_txt = String("FAILURE")
                elif nd.kind == BT_NODE_BLACKBOARD_CMP:
                    var cond_ok = nd.eval_condition(bb)
                    badge = NODE_BADGE_OK if cond_ok else NODE_BADGE_FAIL
                    b_txt = String("TRUE") if cond_ok else String("FALSE")
                self.nodes[i].badge_kind = badge
                self.nodes[i].badge_text = b_txt
            self.bt_bb_summary = (
                "t=" + _gi_fmt_2dp(exec_state.time_s)
                + "s · running=" + String(exec_state.running_node)
                + " · aborts=" + String(exec_state.aborts_triggered)
            )
            return
        if self.bound_entity_id >= 0 and self.bound_entity_id != entity_id:
            self.params_dirty = False
        self.bound_entity_id = entity_id
        self.load_behavior_tree(tree, exec_state, bb, entity_label)

    def load_world_recipe(mut self, recipe: WorldRecipeGraph):
        """Read/Debug adapter: projects `WorldRecipeGraph` DAG nodes with live `RecipeCache` HIT/MISS."""
        self.mode = GRAPH_MODE_WORLD_RECIPE
        self.graph_title = "WorldRecipeGraph (" + String(len(recipe.nodes)) + " nodes)"
        self.nodes.clear()
        self.edges.clear()
        self.params.clear()
        self.cached_world_recipe = recipe.copy()
        self.has_cached_world_recipe = True
        self.recipe_cache_hits = recipe.cache.cache_hits
        self.recipe_cache_misses = recipe.cache.cache_misses

        for i in range(len(recipe.nodes)):
            ref nd = recipe.nodes[i]
            var is_cached = i < len(recipe.cache.entries) and recipe.cache.entries[i].valid
            var badge = NODE_BADGE_FAIL if not nd.enabled else (NODE_BADGE_OK if is_cached else NODE_BADGE_RUNNING)
            var b_txt = String("OFF") if not nd.enabled else (String("HIT") if is_cached else String("MISS"))
            var sub = recipe_op_name(nd.op_kind) + " · s=" + String(nd.seed)
            self.nodes.append(VisualGraphNode(nd.id, nd.name, sub, b_txt, badge, 0, 0, Float32(0.0), Float32(0.0)))
            for k in range(len(nd.inputs)):
                var src = nd.inputs[k]
                if src >= 0 and src < len(recipe.nodes):
                    self.edges.append(VisualGraphEdge(src, i))
            for pi in range(len(nd.params)):
                ref p = nd.params[pi]
                self.params.append(SafeGraphParam(nd.id, nd.name + "." + p.name, p.value, p.min_val, p.max_val))

        compute_sugiyama_layers(self.nodes, self.edges)

    def _bt_param_str(self, node_idx: Int, default_s: String) -> String:
        for pi in range(len(self.params)):
            if self.params[pi].owner_node_id == node_idx:
                return _gi_fmt_2dp(self.params[pi].value)
        ref sub = self.nodes[node_idx].subtitle
        if sub.startswith("p="):
            var tail = String(sub[byte=2:])
            if tail.byte_length() > 0:
                return tail
        return default_s

    def _bt_action_id_str(self, node_idx: Int) -> String:
        ref sub = self.nodes[node_idx].subtitle
        if sub.startswith("act="):
            var tail = String(sub[byte=4:])
            if tail.byte_length() > 0:
                return tail
        return String(max(0, self.nodes[node_idx].id))

    def _eject_bt_node(self, node_idx: Int, mut visited: List[Bool], mut src: String, depth: Int):
        if node_idx < 0 or node_idx >= len(self.nodes) or visited[node_idx] or depth > 32:
            return
        visited[node_idx] = True
        ref nd = self.nodes[node_idx]
        var kind_low = nd.title.lower()
        var sub_low = nd.subtitle.lower()
        var children = List[Int]()
        for ei in range(len(self.edges)):
            if self.edges[ei].src_idx == node_idx:
                var dst = self.edges[ei].dst_idx
                if dst >= 0 and dst < len(self.nodes) and not visited[dst]:
                    children.append(dst)
        if kind_low.find("selector").or_else(-1) >= 0 or sub_low.find("selector").or_else(-1) >= 0:
            src += "    _ = b.begin_selector()  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("sequence").or_else(-1) >= 0 or sub_low.find("sequence").or_else(-1) >= 0:
            src += "    _ = b.begin_sequence()  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("parallel").or_else(-1) >= 0 or sub_low.find("parallel").or_else(-1) >= 0:
            src += "    _ = b.begin_parallel()  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("invert").or_else(-1) >= 0:
            src += "    _ = b.begin_inverter()  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("cooldown").or_else(-1) >= 0:
            src += "    _ = b.begin_cooldown(Float32(" + self._bt_param_str(node_idx, "1.0") + "))  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("timeout").or_else(-1) >= 0:
            src += "    _ = b.begin_timeout(Float32(" + self._bt_param_str(node_idx, "2.0") + "))  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("repeat").or_else(-1) >= 0:
            src += "    _ = b.begin_repeat()  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("wait").or_else(-1) >= 0 or sub_low.find("wait").or_else(-1) >= 0:
            src += "    _ = b.add_wait(Float32(" + self._bt_param_str(node_idx, "0.5") + "))  # " + nd.title + "\n"
        else:
            src += "    _ = b.add_action(" + self._bt_action_id_str(node_idx) + ")  # " + nd.title + " (" + nd.subtitle + ")\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)

    def apply_world_recipe_param(mut self, param_idx: Int, new_val: Float32) -> Bool:
        """Live write-back: applies a tweaked `SafeGraphParam` onto `cached_world_recipe`."""
        if not self.has_cached_world_recipe or param_idx < 0 or param_idx >= len(self.params):
            return False
        var own = self.params[param_idx].owner_node_id
        var full_name = self.params[param_idx].name
        var dot_pos = full_name.find(".").or_else(-1)
        var short_name = (
            String(full_name[byte = dot_pos + 1 : full_name.byte_length()])
            if dot_pos >= 0
            else full_name
        )
        return self.cached_world_recipe.set_param(
            own,
            short_name,
            new_val,
            self.params[param_idx].min_val,
            self.params[param_idx].max_val,
        )

    @staticmethod
    def _shader_ssa_ref(id_u: UInt32, ir: ShaderIrGraph) -> String:
        for i in range(len(ir.inputs)):
            if ir.inputs[i].id == id_u:
                var nm = ir.inputs[i].name
                if nm == "color" or nm == "base_color" or nm == "albedo":
                    return "inp.color"
                if nm == "color.x": return "inp.color.x()"
                if nm == "color.y": return "inp.color.y()"
                if nm == "color.z": return "inp.color.z()"
                if nm == "world_pos" or nm == "pos": return "inp.world_pos"
                if nm == "world_pos.x": return "inp.world_pos.x()"
                if nm == "world_pos.y": return "inp.world_pos.y()"
                if nm == "world_pos.z": return "inp.world_pos.z()"
                if nm == "local_pos": return "inp.local_pos"
                if nm == "local_pos.x": return "inp.local_pos.x()"
                if nm == "local_pos.y": return "inp.local_pos.y()"
                if nm == "local_pos.z": return "inp.local_pos.z()"
                if nm == "world_normal" or nm == "normal": return "inp.normal"
                if nm == "normal.x": return "inp.normal.x()"
                if nm == "normal.y": return "inp.normal.y()"
                if nm == "normal.z": return "inp.normal.z()"
                if nm == "uv": return "inp.uv"
                if nm == "uv.x": return "inp.uv.x()"
                if nm == "uv.y": return "inp.uv.y()"
                if nm == "ddx_uv.x": return "inp.ddx_uv.x()"
                if nm == "ddx_uv.y": return "inp.ddx_uv.y()"
                if nm == "ddy_uv.x": return "inp.ddy_uv.x()"
                if nm == "ddy_uv.y": return "inp.ddy_uv.y()"
                if nm == "view_dir.x": return "inp.view_dir.x()"
                if nm == "view_dir.y": return "inp.view_dir.y()"
                if nm == "view_dir.z": return "inp.view_dir.z()"
                if nm == "values.x": return "inp.values.x()"
                if nm == "values.y": return "inp.values.y()"
                if nm == "values.z": return "inp.values.z()"
                if nm == "camera_pos.x": return "inp.camera_pos.x()"
                if nm == "camera_pos.y": return "inp.camera_pos.y()"
                if nm == "camera_pos.z": return "inp.camera_pos.z()"
                if nm == "time": return "inp.time"
                if nm == "vertex_ao": return "inp.vertex_ao"
                if nm == "has_texture": return "inp.has_texture"
                if nm == "has_normal_tex": return "inp.has_normal_tex"
                if nm == "has_orm_tex": return "inp.has_orm_tex"
                if nm == "has_detail_tex": return "inp.has_detail_tex"
                if nm == "albedo_tex": return "inp.albedo_tex"
                if nm == "normal_tex": return "inp.normal_tex"
                if nm == "orm_tex": return "inp.orm_tex"
                if nm == "detail_tex": return "inp.detail_tex"
                if nm == "instance_id": return "inp.instance_id"
                if nm == "material_id": return "inp.material_id"
                if nm == "instance_param": return "inp.instance_param_f32()"
                return "s_" + String(id_u)
        return "s_" + String(id_u)

    def _eject_shader_ir_body(self) -> String:
        """Traverses `cached_shader_ir` SSA instructions and emits real `ShaderDsl` / `GpuF32` /
        `SurfaceShaderInputs` / `SurfaceShaderOutputs` Mojo code."""
        ref ir = self.cached_shader_ir
        if not self.has_cached_shader_ir or (len(ir.insts) == 0 and len(ir.outputs) == 0):
            return (
                "    var out = SurfaceShaderOutputs(\n"
                "        base_color=inp.color,\n"
                "        roughness=dsl.f32(Float32(0.45)),\n"
                "        metallic=dsl.f32(Float32(0.0)),\n"
                "    )\n"
                "    return out\n"
            )
        var body = String("")
        var emitted_ids = List[Int]()
        var emitted_types = List[Int]()
        # Bind named SSA inputs & exposed params using real `SurfaceShaderInputs` methods
        for i in range(len(ir.inputs)):
            ref inp_node = ir.inputs[i]
            emitted_ids.append(Int(inp_node.id))
            emitted_types.append(inp_node.type_kind)
            if inp_node.param_slot >= 0:
                body += (
                    "    var s_" + String(inp_node.id)
                    + " = inp.param_f32(" + String(inp_node.param_slot)
                    + ")  # " + inp_node.name + "\n"
                )
            else:
                var ref_expr = Self._shader_ssa_ref(inp_node.id, ir)
                if ref_expr != "s_" + String(inp_node.id):
                    body += "    var s_" + String(inp_node.id) + " = " + ref_expr + "  # " + inp_node.name + "\n"
                elif inp_node.type_kind == IR_TYPE_VEC3:
                    body += "    var s_" + String(inp_node.id) + " = inp.color  # input " + inp_node.name + "\n"
                elif inp_node.type_kind == IR_TYPE_VEC2:
                    body += "    var s_" + String(inp_node.id) + " = inp.uv  # input " + inp_node.name + "\n"
                elif inp_node.type_kind == IR_TYPE_U32:
                    body += "    var s_" + String(inp_node.id) + " = dsl.u32(UInt32(0))  # input " + inp_node.name + "\n"
                elif inp_node.type_kind == IR_TYPE_BOOL:
                    body += "    var s_" + String(inp_node.id) + " = inp.has_texture  # input " + inp_node.name + "\n"
                else:
                    body += "    var s_" + String(inp_node.id) + " = inp.color.x()  # input " + inp_node.name + "\n"

        # Traverse every SSA instruction in topological IR order
        for i in range(len(ir.insts)):
            ref ins = ir.insts[i]
            if ins.result_id == 0:
                continue
            var already = False
            for ei in range(len(emitted_ids)):
                if emitted_ids[ei] == Int(ins.result_id):
                    already = True
                    break
            if already:
                continue
            emitted_ids.append(Int(ins.result_id))
            emitted_types.append(ins.result_type)
            var dst = "s_" + String(ins.result_id)
            var sa = "s_" + String(ins.a)
            var sb = "s_" + String(ins.b)
            var sc = "s_" + String(ins.c)
            var sd = "s_" + String(ins.d)
            var expr: String
            if ins.op == IR_OP_CONST_F32:
                expr = "dsl.f32(Float32(" + _gi_fmt_2dp(ins.const_f32) + "))"
            elif ins.op == IR_OP_CONST_U32 or ins.op == IR_OP_CONST_I32:
                expr = "dsl.u32(UInt32(" + String(ins.const_u32) + "))"
            elif ins.op == IR_OP_CONST_BOOL:
                expr = "dsl.spec_constant_bool(0, " + ("True" if ins.const_u32 != 0 else "False") + ")"
            elif ins.op == IR_OP_PARAM_F32:
                expr = "inp.param_f32(" + String(Int(ins.const_u32)) + ")"
            elif ins.op == IR_OP_INPUT:
                expr = "inp.color" if ins.result_type == IR_TYPE_VEC3 else "inp.color.x()"
            elif ins.op == IR_OP_FNEG:
                expr = "-" + sa
            elif ins.op == IR_OP_FADD:
                expr = sa + " + " + sb
            elif ins.op == IR_OP_FSUB:
                expr = sa + " - " + sb
            elif ins.op == IR_OP_FMUL:
                expr = sa + " * " + sb
            elif ins.op == IR_OP_FDIV:
                expr = sa + " / " + sb
            elif ins.op == IR_OP_FMA:
                expr = "fma_f(" + sa + ", " + sb + ", " + sc + ")"
            elif ins.op == IR_OP_FABS:
                expr = "abs_f(" + sa + ")"
            elif ins.op == IR_OP_FLOOR:
                expr = "floor_f(" + sa + ")"
            elif ins.op == IR_OP_FRACT:
                expr = "fract_f(" + sa + ")"
            elif ins.op == IR_OP_SIN:
                expr = "sin_f(" + sa + ")"
            elif ins.op == IR_OP_COS:
                expr = "cos_f(" + sa + ")"
            elif ins.op == IR_OP_POW:
                expr = "pow_f(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_EXP2:
                expr = "exp2_f(" + sa + ")"
            elif ins.op == IR_OP_LOG2:
                expr = "log2_f(" + sa + ")"
            elif ins.op == IR_OP_SQRT:
                expr = "sqrt_f(" + sa + ")"
            elif ins.op == IR_OP_RSQRT:
                expr = "rsqrt_f(" + sa + ")"
            elif ins.op == IR_OP_FMIN:
                expr = "min_f(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_FMAX:
                expr = "max_f(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_FCLAMP:
                expr = "clamp_f(" + sa + ", " + sb + ", " + sc + ")"
            elif ins.op == IR_OP_SELECT_F32:
                expr = "select_f(" + sa + ", " + sb + ", " + sc + ")"
            elif ins.op == IR_OP_SELECT_U32:
                expr = "select_u(" + sa + ", " + sb + ", " + sc + ")"
            elif ins.op == IR_OP_CONSTRUCT_VEC2:
                expr = "dsl.vec2(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_CONSTRUCT_VEC3:
                expr = "dsl.vec3(" + sa + ", " + sb + ", " + sc + ")"
            elif ins.op == IR_OP_CONSTRUCT_VEC4:
                expr = "dsl.vec4(" + sa + ", " + sb + ", " + sc + ", " + sd + ")"
            elif ins.op == IR_OP_EXTRACT:
                var lane = Int(ins.const_u32)
                var comp_fn = ".x()" if lane == 0 else (".y()" if lane == 1 else (".z()" if lane == 2 else ".w()"))
                expr = sa + comp_fn
            elif ins.op == IR_OP_VEC_DOT:
                expr = sa + ".dot(" + sb + ")"
            elif ins.op == IR_OP_VEC_CROSS:
                expr = "cross(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_SAMPLE_GRAD:
                expr = "inp.sample_slot_grad(" + sa + ", " + sb + ", " + sc + ", " + sd + ")"
            elif ins.op == IR_OP_SAMPLE_LOD:
                expr = "inp.sample_slot_lod(" + sa + ", " + sb + ", " + sc + ")"
            elif ins.op == IR_OP_SAMPLE_2D:
                expr = "inp.sample_grad(" + sa + ")"
            else:
                expr = "dsl.f32(Float32(0.0))"
            var lbl_note = (" (" + ins.label + ")") if (ins.label.byte_length() > 0 and ins.label != ir_op_name(ins.op)) else String("")
            body += "    var " + dst + " = " + expr + "  # " + ir_op_name(ins.op) + lbl_note + "\n"

        # Bind outputs from traversed SSA IDs matching `SurfaceShaderOutputs` types (`GpuVec3` / `GpuF32`)
        var albedo_vec_ref = String("")
        var bc_x = String("")
        var bc_y = String("")
        var bc_z = String("")
        var rough_ref = String("dsl.f32(Float32(0.45))")
        var metal_ref = String("dsl.f32(Float32(0.0))")
        var emiss_vec_ref = String("")
        var em_x = String("")
        var em_y = String("")
        var em_z = String("")
        var opac_ref = String("")
        for oi in range(len(ir.outputs)):
            ref outp = ir.outputs[oi]
            var onm = outp.name.lower()
            var oref = "s_" + String(outp.id)
            if onm == "base_color.x" or onm == "albedo.x" or onm == "color.x":
                bc_x = oref
            elif onm == "base_color.y" or onm == "albedo.y" or onm == "color.y":
                bc_y = oref
            elif onm == "base_color.z" or onm == "albedo.z" or onm == "color.z":
                bc_z = oref
            elif onm.find("albedo").or_else(-1) >= 0 or onm.find("color").or_else(-1) >= 0:
                if outp.type_kind == IR_TYPE_VEC3:
                    albedo_vec_ref = oref
                else:
                    bc_x = oref
                    bc_y = oref
                    bc_z = oref
            elif onm.find("rough").or_else(-1) >= 0:
                rough_ref = oref
            elif onm.find("metal").or_else(-1) >= 0:
                metal_ref = oref
            elif onm == "emissive.x":
                em_x = oref
            elif onm == "emissive.y":
                em_y = oref
            elif onm == "emissive.z":
                em_z = oref
            elif onm.find("emiss").or_else(-1) >= 0:
                if outp.type_kind == IR_TYPE_VEC3:
                    emiss_vec_ref = oref
                else:
                    em_x = oref
                    em_y = oref
                    em_z = oref
            elif onm.find("opac").or_else(-1) >= 0 or onm.find("alpha").or_else(-1) >= 0:
                opac_ref = oref
        var albedo_expr = (
            albedo_vec_ref
            if albedo_vec_ref.byte_length() > 0
            else (
                "dsl.vec3("
                + (bc_x if bc_x.byte_length() > 0 else "inp.color.x()")
                + ", "
                + (bc_y if bc_y.byte_length() > 0 else "inp.color.y()")
                + ", "
                + (bc_z if bc_z.byte_length() > 0 else "inp.color.z()")
                + ")"
                if (bc_x.byte_length() > 0 or bc_y.byte_length() > 0 or bc_z.byte_length() > 0)
                else String("inp.color")
            )
        )
        body += "    var out = SurfaceShaderOutputs()\n"
        body += "    out.base_color = " + albedo_expr + "\n"
        body += "    out.roughness = " + rough_ref + "\n"
        body += "    out.metallic = " + metal_ref + "\n"
        if emiss_vec_ref.byte_length() > 0:
            body += "    out.emissive = " + emiss_vec_ref + "\n"
        elif em_x.byte_length() > 0 or em_y.byte_length() > 0 or em_z.byte_length() > 0:
            body += (
                "    out.emissive = dsl.vec3("
                + (em_x if em_x.byte_length() > 0 else "dsl.f32(Float32(0.0))")
                + ", "
                + (em_y if em_y.byte_length() > 0 else "dsl.f32(Float32(0.0))")
                + ", "
                + (em_z if em_z.byte_length() > 0 else "dsl.f32(Float32(0.0))")
                + ")\n"
            )
        if opac_ref.byte_length() > 0:
            body += "    out.opacity = " + opac_ref + "\n"
        body += "    return out\n"
        return body^

    def _eject_shader_ir_builder_body(self) -> String:
        """Emits a real `ShaderIrBuilder` function reproducing the traversed `ShaderIrGraph`."""
        ref ir = self.cached_shader_ir
        if not self.has_cached_shader_ir or (len(ir.insts) == 0 and len(ir.outputs) == 0):
            return "    var c0 = dsl.const_f32(Float32(0.45))\n    dsl.surface_output(\"roughness\", c0)\n"
        var body = String("")
        var emitted_ids = List[Int]()
        for i in range(len(ir.inputs)):
            ref inp_node = ir.inputs[i]
            emitted_ids.append(Int(inp_node.id))
            if inp_node.param_slot >= 0:
                var pv = ir.params.values[inp_node.param_slot] if inp_node.param_slot < 16 else Float32(0.0)
                body += (
                    "    var s_" + String(inp_node.id)
                    + " = dsl.surface_param(" + String(inp_node.param_slot)
                    + ", Float32(" + _gi_fmt_2dp(pv) + '), "' + inp_node.name + '")\n'
                )
            else:
                body += (
                    "    var s_" + String(inp_node.id)
                    + ' = dsl.surface_input("' + inp_node.name + '", '
                    + String(inp_node.type_kind) + ")\n"
                )
        for i in range(len(ir.insts)):
            ref ins = ir.insts[i]
            if ins.result_id == 0:
                continue
            var already = False
            for ei in range(len(emitted_ids)):
                if emitted_ids[ei] == Int(ins.result_id):
                    already = True
                    break
            if already:
                continue
            emitted_ids.append(Int(ins.result_id))
            var dst = "s_" + String(ins.result_id)
            var sa = "s_" + String(ins.a)
            var sb = "s_" + String(ins.b)
            var sc = "s_" + String(ins.c)
            var sd = "s_" + String(ins.d)
            var expr: String
            if ins.op == IR_OP_CONST_F32:
                expr = "dsl.const_f32(Float32(" + _gi_fmt_2dp(ins.const_f32) + "))"
            elif ins.op == IR_OP_CONST_U32:
                expr = "dsl.const_u32(UInt32(" + String(ins.const_u32) + "))"
            elif ins.op == IR_OP_CONST_I32:
                expr = "dsl.const_i32(Int32(" + String(Int(ins.const_u32)) + "))"
            elif ins.op == IR_OP_CONST_BOOL:
                expr = "dsl.const_bool(" + ("True" if ins.const_u32 != 0 else "False") + ")"
            elif ins.op == IR_OP_FADD:
                expr = "dsl.fadd(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_FSUB:
                expr = "dsl.fsub(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_FMUL:
                expr = "dsl.fmul(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_FDIV:
                expr = "dsl.fdiv(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_FMA:
                expr = "dsl.fma(" + sa + ", " + sb + ", " + sc + ")"
            elif ins.op == IR_OP_POW:
                expr = "dsl.pow(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_EXP2:
                expr = "dsl.exp2(" + sa + ")"
            elif ins.op == IR_OP_LOG2:
                expr = "dsl.log2(" + sa + ")"
            elif ins.op == IR_OP_CONSTRUCT_VEC2:
                expr = "dsl.vec2(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_CONSTRUCT_VEC3:
                expr = "dsl.vec3(" + sa + ", " + sb + ", " + sc + ")"
            elif ins.op == IR_OP_CONSTRUCT_VEC4:
                expr = "dsl.vec4(" + sa + ", " + sb + ", " + sc + ", " + sd + ")"
            elif ins.op == IR_OP_EXTRACT:
                expr = "dsl.extract(" + sa + ", UInt32(" + String(Int(ins.const_u32)) + "), " + String(ins.result_type) + ")"
            elif ins.op == IR_OP_VEC_DOT:
                expr = "dsl.vec_dot(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_VEC_CROSS:
                expr = "dsl.vec_cross(" + sa + ", " + sb + ")"
            else:
                expr = "dsl.const_f32(Float32(0.0))"
            body += "    var " + dst + " = " + expr + "  # " + ir_op_name(ins.op) + "\n"
        for oi in range(len(ir.outputs)):
            ref outp = ir.outputs[oi]
            body += '    dsl.surface_output("' + outp.name + '", s_' + String(outp.id) + ", " + String(outp.type_kind) + ")\n"
        return body^

    def apply_edits_to_shader_ir(mut self) -> Bool:
        """Live compiler bridge: syncs added/removed/connected visual nodes and tweaked
        `ShaderParamBlock` parameters directly into `cached_shader_ir` in topological SSA order
        so `eject_to_mojo()` and live shader recompile reflect the edited graph."""
        if self.mode != GRAPH_MODE_SHADER_IR:
            return False
        var n = len(self.nodes)
        if n == 0:
            return False

        # Never silently truncate a cached Shader IR whose visual projection was truncated on load:
        # sync tweaked parameters in-place while preserving all original SSA instructions.
        if self.shader_ir_truncated and self.has_cached_shader_ir:
            for pi in range(len(self.params)):
                ref sp = self.params[pi]
                if sp.owner_node_id >= 0 and sp.owner_node_id < 16:
                    self.cached_shader_ir.params.values[sp.owner_node_id] = sp.value
                    self.shader_params.values[sp.owner_node_id] = sp.value
            self.cached_shader_ir.rebuild_blocks()
            self.params_dirty = False
            self.live_compile_count += 1
            return validate_ir(self.cached_shader_ir).valid

        var ir_name = self.cached_shader_ir.name if self.has_cached_shader_ir else self.graph_title
        if ir_name.startswith("SurfaceShader: "):
            var trimmed_ir = String(ir_name[byte=15:])
            ir_name = trimmed_ir^
        if ir_name.byte_length() == 0:
            ir_name = String("studio_edited_shader")

        var prev_ir = self.cached_shader_ir.copy()
        var rebuilt = ShaderIrGraph(ir_name)
        if self.has_cached_shader_ir:
            rebuilt.uses_texture = prev_ir.uses_texture
            rebuilt.uses_sample_grad = prev_ir.uses_sample_grad
            rebuilt.uses_wpo = prev_ir.uses_wpo
            rebuilt.is_portable = prev_ir.is_portable
            rebuilt.non_portable_reason = prev_ir.non_portable_reason
            rebuilt.stage_meta = prev_ir.stage_meta.copy()
            rebuilt.buffers = prev_ir.buffers.copy()
            rebuilt.lds_arrays = prev_ir.lds_arrays.copy()
            rebuilt.images = prev_ir.images.copy()
            rebuilt.params = self.shader_params.copy()
        else:
            rebuilt.params = self.shader_params.copy()

        # Sync tweaked SafeGraphParam values back into rebuilt.params & self.shader_params
        for pi in range(len(self.params)):
            ref sp = self.params[pi]
            if sp.owner_node_id >= 0 and sp.owner_node_id < 16:
                rebuilt.params.values[sp.owner_node_id] = sp.value
                self.shader_params.values[sp.owner_node_id] = sp.value

        # Compute deterministic Kahn topological order over visual nodes
        var indeg = List[Int](length=n, fill=0)
        for ei in range(len(self.edges)):
            var s = self.edges[ei].src_idx
            var d = self.edges[ei].dst_idx
            if s >= 0 and s < n and d >= 0 and d < n and s != d:
                indeg[d] += 1
        var topo = List[Int](capacity=n)
        var queued = List[Bool](length=n, fill=False)
        for _ in range(n):
            var picked = -1
            for i in range(n):
                if not queued[i] and indeg[i] == 0:
                    picked = i
                    break
            if picked < 0:
                for i in range(n):
                    if not queued[i]:
                        picked = i
                        break
            if picked < 0:
                break
            queued[picked] = True
            topo.append(picked)
            for ei in range(len(self.edges)):
                if self.edges[ei].src_idx == picked:
                    var d = self.edges[ei].dst_idx
                    if d >= 0 and d < n and indeg[d] > 0:
                        indeg[d] -= 1

        # Assign unique non-zero SSA IDs in topological order
        var node_ssa = List[UInt32](length=n, fill=UInt32(0))
        var next_ssa = UInt32(1)
        for ti in range(len(topo)):
            var ni = topo[ti]
            if not self.nodes[ni].title.startswith("out."):
                node_ssa[ni] = next_ssa
                next_ssa += 1

        var emitted_flag = List[Bool](length=n, fill=False)
        var ssa_types = List[Int](length=Int(next_ssa) + 1, fill=0)
        var first_valid_ssa = UInt32(0)
        var first_f32_ssa = UInt32(0)
        var first_u32_ssa = UInt32(0)
        var first_bool_ssa = UInt32(0)

        for ti in range(len(topo)):
            var ni = topo[ti]
            ref nd = self.nodes[ni]
            if nd.title.startswith("out."):
                continue

            # Collect incoming edges from ALREADY-EMITTED predecessors, sorted by dst_pin
            var in_srcs = List[Int]()
            var in_pins = List[Int]()
            for ei in range(len(self.edges)):
                if self.edges[ei].dst_idx == ni:
                    var s = self.edges[ei].src_idx
                    if s >= 0 and s < n and s != ni and emitted_flag[s] and node_ssa[s] != 0:
                        in_srcs.append(s)
                        in_pins.append(self.edges[ei].dst_pin)
            for a in range(1, len(in_srcs)):
                var ks = in_srcs[a]
                var kp = in_pins[a]
                var j = a - 1
                while j >= 0 and in_pins[j] > kp:
                    in_srcs[j + 1] = in_srcs[j]
                    in_pins[j + 1] = in_pins[j]
                    j -= 1
                in_srcs[j + 1] = ks
                in_pins[j + 1] = kp

            var ssa_id = node_ssa[ni]

            var low_t = nd.title.lower()
            var is_param_badge = nd.badge_text.startswith("p") and _gi_parse_uint_after(nd.badge_text, 1) >= 0
            var is_std_input_name = (
                low_t == "color"
                or low_t == "base_color"
                or low_t == "albedo"
                or low_t == "world_pos"
                or low_t == "pos"
                or low_t == "world_normal"
                or low_t == "normal"
                or low_t == "uv"
                or low_t == "time"
            )
            var matched_prev_input = -1
            if self.has_cached_shader_ir and len(in_srcs) == 0:
                for pi in range(len(prev_ir.inputs)):
                    if prev_ir.inputs[pi].name == nd.title:
                        matched_prev_input = pi
                        break

            if len(in_srcs) == 0 and (is_param_badge or is_std_input_name or matched_prev_input >= 0):
                var pslot = _gi_parse_uint_after(nd.badge_text, 1) if is_param_badge else -1
                var tkind = _shader_type_from_label(nd.badge_text)
                if matched_prev_input >= 0:
                    pslot = prev_ir.inputs[matched_prev_input].param_slot
                    tkind = prev_ir.inputs[matched_prev_input].type_kind
                elif low_t == "uv":
                    tkind = IR_TYPE_VEC2
                elif low_t == "color" or low_t == "base_color" or low_t == "albedo" or low_t == "world_pos" or low_t == "pos" or low_t == "world_normal" or low_t == "normal":
                    tkind = IR_TYPE_VEC3
                if pslot >= 0:
                    tkind = IR_TYPE_F32
                    var clamped_slot = max(0, min(15, pslot))
                    rebuilt.inputs.append(ShaderIrInput(ssa_id, nd.title, IR_TYPE_F32, clamped_slot))
                    rebuilt.insts.append(
                        ShaderIrInst.make(
                            IR_OP_PARAM_F32,
                            result_id=ssa_id,
                            result_type=IR_TYPE_F32,
                            const_u32=UInt32(clamped_slot),
                            const_f32=rebuilt.params.values[clamped_slot],
                            label=nd.title,
                        )
                    )
                else:
                    rebuilt.inputs.append(ShaderIrInput(ssa_id, nd.title, tkind, -1))
                    rebuilt.insts.append(
                        ShaderIrInst.make(
                            IR_OP_INPUT,
                            result_id=ssa_id,
                            result_type=tkind,
                            label=nd.title,
                        )
                    )
                emitted_flag[ni] = True
                ssa_types[Int(ssa_id)] = tkind
                if first_valid_ssa == 0:
                    first_valid_ssa = ssa_id
                if tkind == IR_TYPE_F32 and first_f32_ssa == 0:
                    first_f32_ssa = ssa_id
                elif tkind == IR_TYPE_U32 and first_u32_ssa == 0:
                    first_u32_ssa = ssa_id
                elif tkind == IR_TYPE_BOOL and first_bool_ssa == 0:
                    first_bool_ssa = ssa_id
                continue

            var op_info = _shader_op_from_label(nd.title, nd.subtitle, len(in_srcs))
            var op_code = op_info[0]
            var is_exact = op_info[1]
            var rtype = _shader_type_from_label(nd.subtitle)
            var const_u = UInt32(0)
            var const_f = Float32(0.0)

            # Recover original opcode / constant / type metadata if this node came from prev_ir `%id`
            if self.has_cached_shader_ir and nd.subtitle.startswith("%"):
                var orig_id = _gi_parse_uint_after(nd.subtitle, 1)
                if orig_id > 0:
                    for oi in range(len(prev_ir.insts)):
                        if Int(prev_ir.insts[oi].result_id) == orig_id:
                            if ir_op_name(prev_ir.insts[oi].op) == nd.title:
                                op_code = prev_ir.insts[oi].op
                                is_exact = True
                            rtype = prev_ir.insts[oi].result_type
                            const_u = prev_ir.insts[oi].const_u32
                            const_f = prev_ir.insts[oi].const_f32
                            break

            if op_code == IR_OP_CONST_F32 and const_f == Float32(0.0):
                const_f = _gi_parse_f32_opt(nd.subtitle, Float32(1.0))
            elif op_code == IR_OP_PARAM_F32:
                if const_u == UInt32(0):
                    var parsed_slot = _gi_parse_uint_after(nd.subtitle, 0)
                    if parsed_slot >= 0 and parsed_slot < 16:
                        const_u = UInt32(parsed_slot)
                var p_slot_i = max(0, min(15, Int(const_u)))
                const_u = UInt32(p_slot_i)
                const_f = rebuilt.params.values[p_slot_i]
                rtype = IR_TYPE_F32

            var is_nullary = (
                op_code == IR_OP_CONST_F32
                or op_code == IR_OP_CONST_U32
                or op_code == IR_OP_CONST_I32
                or op_code == IR_OP_CONST_BOOL
                or op_code == IR_OP_PARAM_F32
                or op_code == IR_OP_INPUT
            )

            var a_id = UInt32(0)
            var b_id = UInt32(0)
            var c_id = UInt32(0)
            var d_id = UInt32(0)
            if not is_nullary:
                var fallback_f32 = first_f32_ssa
                if len(in_srcs) >= 1:
                    a_id = node_ssa[in_srcs[0]]
                elif fallback_f32 != 0:
                    a_id = fallback_f32
                elif first_valid_ssa != 0:
                    a_id = first_valid_ssa
                if len(in_srcs) >= 2:
                    b_id = node_ssa[in_srcs[1]]
                else:
                    b_id = a_id
                if len(in_srcs) >= 3:
                    c_id = node_ssa[in_srcs[2]]
                else:
                    c_id = b_id
                if len(in_srcs) >= 4:
                    d_id = node_ssa[in_srcs[3]]
                else:
                    d_id = c_id

                # Never allow self-use (`a_id == ssa_id` etc.) or undefined operand (`0`)
                var invalid_operands = (a_id == 0 or a_id == ssa_id or b_id == ssa_id or c_id == ssa_id or d_id == ssa_id)
                if not invalid_operands:
                    var ta = ssa_types[Int(a_id)]
                    var tb = ssa_types[Int(b_id)] if b_id != 0 else 0
                    var tc = ssa_types[Int(c_id)] if c_id != 0 else 0
                    var td = ssa_types[Int(d_id)] if d_id != 0 else 0
                    if (
                        op_code == IR_OP_FNEG or op_code == IR_OP_FABS or op_code == IR_OP_FLOOR or op_code == IR_OP_FRACT
                        or op_code == IR_OP_SIN or op_code == IR_OP_COS or op_code == IR_OP_EXP2 or op_code == IR_OP_LOG2
                        or op_code == IR_OP_SQRT or op_code == IR_OP_RSQRT
                    ):
                        if ta != IR_TYPE_F32:
                            if fallback_f32 != 0:
                                a_id = fallback_f32
                            else:
                                invalid_operands = True
                        b_id = UInt32(0); c_id = UInt32(0); d_id = UInt32(0)
                        rtype = IR_TYPE_F32
                    elif (
                        op_code == IR_OP_FADD or op_code == IR_OP_FSUB or op_code == IR_OP_FMUL or op_code == IR_OP_FDIV
                        or op_code == IR_OP_FMIN or op_code == IR_OP_FMAX or op_code == IR_OP_POW
                    ):
                        if ta != IR_TYPE_F32:
                            if fallback_f32 != 0: a_id = fallback_f32
                            else: invalid_operands = True
                        if tb != IR_TYPE_F32:
                            if fallback_f32 != 0: b_id = fallback_f32
                            elif a_id != 0 and ssa_types[Int(a_id)] == IR_TYPE_F32: b_id = a_id
                            else: invalid_operands = True
                        c_id = UInt32(0); d_id = UInt32(0)
                        rtype = IR_TYPE_F32
                    elif op_code == IR_OP_FMA or op_code == IR_OP_FCLAMP:
                        if ta != IR_TYPE_F32:
                            if fallback_f32 != 0: a_id = fallback_f32
                            else: invalid_operands = True
                        if tb != IR_TYPE_F32:
                            if fallback_f32 != 0: b_id = fallback_f32
                            elif a_id != 0 and ssa_types[Int(a_id)] == IR_TYPE_F32: b_id = a_id
                            else: invalid_operands = True
                        if tc != IR_TYPE_F32:
                            if fallback_f32 != 0: c_id = fallback_f32
                            elif a_id != 0 and ssa_types[Int(a_id)] == IR_TYPE_F32: c_id = a_id
                            else: invalid_operands = True
                        d_id = UInt32(0)
                        rtype = IR_TYPE_F32
                    elif op_code == IR_OP_CONSTRUCT_VEC2:
                        if ta != IR_TYPE_F32 or tb != IR_TYPE_F32:
                            invalid_operands = True
                        c_id = UInt32(0); d_id = UInt32(0)
                        rtype = IR_TYPE_VEC2
                    elif op_code == IR_OP_CONSTRUCT_VEC3:
                        if ta != IR_TYPE_F32 or tb != IR_TYPE_F32 or tc != IR_TYPE_F32:
                            invalid_operands = True
                        d_id = UInt32(0)
                        rtype = IR_TYPE_VEC3
                    elif op_code == IR_OP_CONSTRUCT_VEC4:
                        if ta != IR_TYPE_F32 or tb != IR_TYPE_F32 or tc != IR_TYPE_F32 or td != IR_TYPE_F32:
                            invalid_operands = True
                        rtype = IR_TYPE_VEC4
                    elif op_code == IR_OP_SELECT_F32:
                        if ta != IR_TYPE_BOOL or tb != IR_TYPE_F32 or tc != IR_TYPE_F32:
                            invalid_operands = True
                        d_id = UInt32(0)
                        rtype = IR_TYPE_F32
                    elif op_code == IR_OP_SELECT_U32:
                        if ta != IR_TYPE_BOOL or b_id == 0 or c_id == 0:
                            invalid_operands = True
                        d_id = UInt32(0)
                    elif op_code == IR_OP_EXTRACT:
                        var max_lane = (
                            2 if (ta == IR_TYPE_VEC2 or ta == IR_TYPE_UVEC2)
                            else (3 if ta == IR_TYPE_VEC3 else (4 if ta == IR_TYPE_VEC4 else 0))
                        )
                        if max_lane == 0 or Int(const_u) >= max_lane:
                            invalid_operands = True
                        b_id = UInt32(0); c_id = UInt32(0); d_id = UInt32(0)
                    elif op_code == IR_OP_VEC_DOT:
                        if ta < IR_TYPE_VEC2 or ta > IR_TYPE_VEC4 or ta != tb:
                            invalid_operands = True
                        c_id = UInt32(0); d_id = UInt32(0)
                        rtype = IR_TYPE_F32
                    elif op_code == IR_OP_VEC_CROSS:
                        if ta != IR_TYPE_VEC3 or tb != IR_TYPE_VEC3:
                            invalid_operands = True
                        c_id = UInt32(0); d_id = UInt32(0)
                        rtype = IR_TYPE_VEC3
                    elif op_code == IR_OP_SAMPLE_GRAD:
                        if ta != IR_TYPE_U32 or tb != IR_TYPE_VEC2 or tc != IR_TYPE_VEC2 or td != IR_TYPE_VEC2:
                            invalid_operands = True
                    elif op_code == IR_OP_SAMPLE_LOD:
                        if ta != IR_TYPE_U32 or tb != IR_TYPE_VEC2 or tc != IR_TYPE_F32:
                            invalid_operands = True
                        d_id = UInt32(0)
                    elif op_code == IR_OP_SAMPLE_2D:
                        if ta != IR_TYPE_VEC2:
                            invalid_operands = True
                        b_id = UInt32(0); c_id = UInt32(0); d_id = UInt32(0)

                if invalid_operands:
                    op_code = IR_OP_CONST_F32
                    rtype = IR_TYPE_F32
                    a_id = UInt32(0); b_id = UInt32(0); c_id = UInt32(0); d_id = UInt32(0)
                    const_f = Float32(0.0)
                    const_u = bitcast[DType.uint32](const_f)

            if op_code == IR_OP_CONST_F32:
                rtype = IR_TYPE_F32
                const_u = bitcast[DType.uint32](const_f)

            var inst_lbl = nd.title if (not is_exact or nd.title != ir_op_name(op_code)) else String("")
            rebuilt.insts.append(
                ShaderIrInst.make(
                    op_code,
                    result_id=ssa_id,
                    result_type=rtype,
                    a=a_id,
                    b=b_id,
                    c=c_id,
                    d=d_id,
                    const_u32=const_u,
                    const_f32=const_f,
                    label=inst_lbl,
                )
            )
            emitted_flag[ni] = True
            ssa_types[Int(ssa_id)] = rtype
            if first_valid_ssa == 0:
                first_valid_ssa = ssa_id
            if rtype == IR_TYPE_F32 and first_f32_ssa == 0:
                first_f32_ssa = ssa_id
            elif rtype == IR_TYPE_U32 and first_u32_ssa == 0:
                first_u32_ssa = ssa_id
            elif rtype == IR_TYPE_BOOL and first_bool_ssa == 0:
                first_bool_ssa = ssa_id

        # Emit output declarations wired from the LAST incoming edge so user re-wires override old wires
        for ti in range(len(topo)):
            var ni = topo[ti]
            ref nd = self.nodes[ni]
            if not nd.title.startswith("out."):
                continue
            var out_name = String(nd.title[byte=4:])
            var src_ssa = first_valid_ssa
            for ei in range(len(self.edges)):
                if self.edges[ei].dst_idx == ni:
                    var s = self.edges[ei].src_idx
                    if s >= 0 and s < n and emitted_flag[s] and node_ssa[s] != 0:
                        src_ssa = node_ssa[s]
            if src_ssa != 0:
                var out_t = ssa_types[Int(src_ssa)] if ssa_types[Int(src_ssa)] != 0 else _shader_type_from_label(nd.badge_text)
                rebuilt.outputs.append(ShaderIrOutput(out_name, src_ssa, out_t))

        # If no explicit output node was present, bind last computed SSA result to base_color
        if len(rebuilt.outputs) == 0 and len(rebuilt.insts) > 0:
            ref last_ins = rebuilt.insts[len(rebuilt.insts) - 1]
            rebuilt.outputs.append(ShaderIrOutput("base_color", last_ins.result_id, last_ins.result_type))

        rebuilt.rebuild_blocks()
        var vres = validate_ir(rebuilt)
        if not vres.valid:
            return False

        self.shader_ir_inst_count = rebuilt.inst_count()
        self.shader_ir_portable = rebuilt.is_portable
        self.cached_shader_ir = rebuilt^
        self.has_cached_shader_ir = True
        self.params_dirty = False
        self.live_compile_count += 1
        return True

    def compile_vfx_graph_to_flvfx(mut self) -> String:
        """Compiles the live edited VFX visual graph into executable `.flvfx` `EffectTree` JSON IR."""
        var title = self.graph_title
        if title.startswith("VFX (.flvfx): "):
            var trimmed_t = String(title[byte=14:])
            title = trimmed_t^
        if title.byte_length() == 0 or title == "(no graph bound)":
            title = String("StudioVfx")

        var tree = EffectTree(title, "particles", Float32(3.0), False, Float32(1.0))
        var elem_ids = List[String](capacity=len(self.nodes))

        for i in range(len(self.nodes)):
            ref nd = self.nodes[i]
            var base_id = _vfx_sanitize_id(nd.title, i)
            var eid = base_id
            var dup_n = 1
            while tree.find_element(eid) >= 0:
                eid = base_id + "_" + String(dup_n)
                dup_n += 1
            elem_ids.append(eid)

            var t_low = nd.title.lower()
            var s_low = nd.subtitle.lower()
            var kind = VFX_KIND_PARTICLE
            var role = VFX_ROLE_MAIN_FORM
            var carrier = VFX_CARRIER_BILLBOARD
            var is_force = False

            if t_low.find("ribbon").or_else(-1) >= 0 or s_low.find("ribbon").or_else(-1) >= 0 or t_low.find("trail").or_else(-1) >= 0 or s_low.find("strip").or_else(-1) >= 0:
                kind = VFX_KIND_PARTICLE_STRIP
                role = VFX_ROLE_TRAIL
                carrier = VFX_CARRIER_STRIP
            elif t_low.find("mesh").or_else(-1) >= 0 or s_low.find("mesh").or_else(-1) >= 0 or t_low.find("debris").or_else(-1) >= 0:
                kind = VFX_KIND_MESH
                role = VFX_ROLE_SUPPORT_FORM
                carrier = VFX_CARRIER_MESH
            elif t_low.find("spawn").or_else(-1) >= 0 or s_low.find("spawn").or_else(-1) >= 0 or t_low.find("emit").or_else(-1) >= 0:
                kind = VFX_KIND_SPAWN_MACHINE
                role = VFX_ROLE_EVENT_BURST
                carrier = VFX_CARRIER_BILLBOARD
            elif t_low.find("light").or_else(-1) >= 0 or s_low.find("light").or_else(-1) >= 0 or t_low.find("flash").or_else(-1) >= 0:
                kind = VFX_KIND_PARTICLE
                role = VFX_ROLE_LIGHT_SOURCE
                carrier = VFX_CARRIER_LIGHT
            elif t_low.find("screen").or_else(-1) >= 0 or s_low.find("screen").or_else(-1) >= 0 or t_low.find("shock").or_else(-1) >= 0:
                kind = VFX_KIND_SCREEN
                role = VFX_ROLE_EVENT_BURST
                carrier = VFX_CARRIER_SCREEN
            elif t_low.find("force").or_else(-1) >= 0 or s_low.find("force").or_else(-1) >= 0 or t_low.find("wind").or_else(-1) >= 0 or t_low.find("vortex").or_else(-1) >= 0:
                kind = VFX_KIND_PARTICLE
                role = VFX_ROLE_SUPPORT_FORM
                carrier = VFX_CARRIER_BILLBOARD
                is_force = True

            var el = VfxElement(eid, kind, role, 0)
            el.carrier = carrier
            if is_force:
                el.turbulence_strength = Float32(1.5)
                el.motion_techniques.append("turbulence")
            if s_low.byte_length() > 0:
                el.appearance_techniques.append(nd.subtitle)

            for pi in range(len(self.params)):
                ref p = self.params[pi]
                if p.owner_node_id != nd.id or not isfinite(p.value):
                    continue
                var pv = p.value
                var pn = p.name.lower()
                if pn.find("count").or_else(-1) >= 0 or pn.find("rate").or_else(-1) >= 0:
                    el.spawn_count = max(1, min(100000, Int(pv + Float32(0.5))))
                elif pn.find("radius").or_else(-1) >= 0:
                    el.spawn_radius = max(Float32(0.01), min(Float32(1000.0), pv))
                elif pn.find("life").or_else(-1) >= 0:
                    el.lifetime = max(Float32(0.05), min(Float32(600.0), pv))
                elif pn.find("size").or_else(-1) >= 0 or pn.find("scale").or_else(-1) >= 0:
                    el.size_start = max(Float32(0.01), min(Float32(1000.0), pv))
                elif pn.find("emiss").or_else(-1) >= 0 or pn.find("glow").or_else(-1) >= 0:
                    el.emissive_boost = max(Float32(0.0), min(Float32(1000.0), pv))
                elif pn.find("turb").or_else(-1) >= 0 or pn.find("force").or_else(-1) >= 0 or pn.find("speed").or_else(-1) >= 0:
                    el.turbulence_strength = max(Float32(0.0), min(Float32(1000.0), pv))

            tree.elements.append(el^)

        if len(tree.elements) == 0:
            tree.elements.append(VfxElement("root_emitter", VFX_KIND_PARTICLE, VFX_ROLE_MAIN_FORM, 0))

        for ei in range(len(self.edges)):
            var s = self.edges[ei].src_idx
            var d = self.edges[ei].dst_idx
            if s >= 0 and s < len(elem_ids) and d >= 0 and d < len(elem_ids) and s != d:
                var rel_t = VFX_REL_EMITS
                if d < len(tree.elements) and tree.elements[d].role == VFX_ROLE_LIGHT_SOURCE:
                    rel_t = VFX_REL_ILLUMINATES
                elif s < len(tree.elements) and tree.elements[s].role == VFX_ROLE_EVENT_BURST:
                    rel_t = VFX_REL_TRIGGERS
                tree.relations.append(VfxRelation(elem_ids[s], elem_ids[d], rel_t))

        var flvfx_json = tree.to_json()
        self.last_compiled_flvfx = flvfx_json
        self.params_dirty = False
        self.live_compile_count += 1
        return flvfx_json

    @no_inline
    def eject_to_mojo(mut self) -> Tuple[String, String]:
        """Generates clean, idiomatic Pure-Mojo 1.2 source code for the currently inspected graph."""
        var path: String
        var src: String
        if self.mode == GRAPH_MODE_SHADER_IR:
            if self.params_dirty or not self.has_cached_shader_ir:
                _ = self.apply_edits_to_shader_ir()
            path = String("build/ejected_surface_shader.mojo")
            src = (
                '"""Ejected from Flint Studio Graph Inspector (Read/Debug-First -> Pure Mojo 1.2)."""\n'
                "from flint.render.shader_dsl import (\n"
                "    ShaderDsl,\n"
                "    ShaderIrBuilder,\n"
                "    ShaderParamBlock,\n"
                "    abs_f,\n"
                "    clamp_f,\n"
                "    cos_f,\n"
                "    cross,\n"
                "    exp2_f,\n"
                "    floor_f,\n"
                "    fma_f,\n"
                "    fract_f,\n"
                "    log2_f,\n"
                "    max_f,\n"
                "    min_f,\n"
                "    pow_f,\n"
                "    rsqrt_f,\n"
                "    select_f,\n"
                "    select_u,\n"
                "    sin_f,\n"
                "    sqrt_f,\n"
                ")\n"
                "from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs\n\n"
                "def build_ejected_params() -> ShaderParamBlock:\n"
                "    var p = ShaderParamBlock()\n"
            )
            for i in range(len(self.params)):
                ref sp = self.params[i]
                src += (
                    '    _ = p.param_float("' + sp.name + '", Float32(' + _gi_fmt_2dp(sp.value)
                    + "), Float32(" + _gi_fmt_2dp(sp.min_val) + "), Float32(" + _gi_fmt_2dp(sp.max_val) + "))\n"
                )
            src += (
                "    return p^\n\n"
                "def eval_ejected_surface(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:\n"
                + self._eject_shader_ir_body()
                + "\n"
                "def build_ejected_shader_ir(mut dsl: ShaderIrBuilder):\n"
                + self._eject_shader_ir_builder_body()
                + "\n"
                "def make_ejected_shader() -> SurfaceShader:\n"
                '    return SurfaceShader("' + self.graph_title + '", eval_ejected_surface).with_params(build_ejected_params())\n'
            )
        elif self.mode == GRAPH_MODE_BEHAVIOR_TREE:
            path = String("build/ejected_behavior_tree.mojo")
            src = (
                '"""Ejected from Flint Studio Graph Inspector (BehaviorTree -> Pure Mojo 1.2)."""\n'
                "from flint.ai.behavior_tree import BehaviorTree\n\n"
                "def build_ejected_behavior_tree() -> BehaviorTree:\n"
                "    var b = BehaviorTree()\n"
            )
            var n_bt = len(self.nodes)
            var has_parent = List[Bool](length=n_bt, fill=False)
            for ei in range(len(self.edges)):
                var dst = self.edges[ei].dst_idx
                if dst >= 0 and dst < n_bt:
                    has_parent[dst] = True
            var roots = List[Int]()
            for i in range(n_bt):
                if not has_parent[i]:
                    roots.append(i)
            if len(roots) == 0 and n_bt > 0:
                roots.append(0)
            var visited = List[Bool](length=n_bt, fill=False)
            var wrap_root = len(roots) != 1
            if wrap_root:
                src += "    _ = b.begin_sequence()\n"
            for ri in range(len(roots)):
                self._eject_bt_node(roots[ri], visited, src, 0)
            for i in range(n_bt):
                if not visited[i]:
                    self._eject_bt_node(i, visited, src, 0)
            if wrap_root:
                src += "    b.end_composite()\n"
            src += "    return b^\n"
        elif self.mode == GRAPH_MODE_VFX_GRAPH:
            var flvfx_ir = self.compile_vfx_graph_to_flvfx()
            path = String("build/ejected_vfx_graph.mojo")
            src = (
                '"""Ejected from Flint Studio Graph Inspector (.flvfx VFX Graph -> Pure Mojo 1.2)."""\n'
                "from flint.vfx.effect_tree import EffectTree\n\n"
                "# Graph: " + self.graph_title + "\n"
                "def build_ejected_vfx_tree() raises -> EffectTree:\n"
                "    var raw_flvfx = " + json_quote(flvfx_ir) + "\n"
                "    return EffectTree.from_json(raw_flvfx)\n"
            )
        else:
            path = String("build/ejected_world_recipe.mojo")
            src = (
                '"""Ejected from Flint Studio Graph Inspector (WorldRecipeGraph -> Pure Mojo 1.2)."""\n'
                "from std.collections import List\n"
                "from flint.procedural.world_recipe import (\n"
                "    RECIPE_OP_TERRAIN, RECIPE_OP_SPLINE_CARVE, RECIPE_OP_SDF_PROP,\n"
                "    RECIPE_OP_WFC_SETTLEMENT, RECIPE_OP_BIOME_SCATTER, RECIPE_OP_WEATHERING,\n"
                "    RECIPE_OP_ECOLOGY, RECIPE_OP_BRUSH_LEVEL, RECIPE_OP_LAYOUT_SOLVE,\n"
                "    WorldRecipeGraph,\n"
                ")\n\n"
                "def build_ejected_world_recipe() -> WorldRecipeGraph:\n"
                "    var g = WorldRecipeGraph()\n"
            )
            for i in range(len(self.nodes)):
                ref nd = self.nodes[i]
                var sub_low = nd.subtitle.lower()
                var op_c = String("RECIPE_OP_TERRAIN")
                if sub_low.find("spline").or_else(-1) >= 0: op_c = String("RECIPE_OP_SPLINE_CARVE")
                elif sub_low.find("sdf").or_else(-1) >= 0: op_c = String("RECIPE_OP_SDF_PROP")
                elif sub_low.find("wfc").or_else(-1) >= 0: op_c = String("RECIPE_OP_WFC_SETTLEMENT")
                elif sub_low.find("ecology").or_else(-1) >= 0: op_c = String("RECIPE_OP_ECOLOGY")
                elif sub_low.find("brush").or_else(-1) >= 0: op_c = String("RECIPE_OP_BRUSH_LEVEL")
                elif sub_low.find("layout").or_else(-1) >= 0: op_c = String("RECIPE_OP_LAYOUT_SOLVE")
                elif sub_low.find("biome").or_else(-1) >= 0 or sub_low.find("scatter").or_else(-1) >= 0: op_c = String("RECIPE_OP_BIOME_SCATTER")
                elif sub_low.find("weather").or_else(-1) >= 0: op_c = String("RECIPE_OP_WEATHERING")
                var in_list = String("")
                var in_cnt = 0
                for ei in range(len(self.edges)):
                    if self.edges[ei].dst_idx == i and self.edges[ei].src_idx >= 0 and self.edges[ei].src_idx < i:
                        if in_cnt > 0:
                            in_list += ", "
                        in_list += "n" + String(self.edges[ei].src_idx)
                        in_cnt += 1
                if in_cnt > 0:
                    src += '    var n' + String(i) + ' = g.add_node("' + nd.title + '", ' + op_c + ', inputs=[' + in_list + '])\n'
                else:
                    src += '    var n' + String(i) + ' = g.add_node("' + nd.title + '", ' + op_c + ')\n'
                src += "    _ = n" + String(i) + "\n"
            # Wire any forward/non-topological edges explicitly on `g.nodes[dst].inputs`
            for ei in range(len(self.edges)):
                var s_idx = self.edges[ei].src_idx
                var d_idx = self.edges[ei].dst_idx
                if s_idx >= 0 and s_idx < len(self.nodes) and d_idx >= 0 and d_idx < len(self.nodes) and s_idx >= d_idx:
                    src += "    g.nodes[n" + String(d_idx) + "].inputs.append(n" + String(s_idx) + ")\n"
            for pi in range(len(self.params)):
                ref p = self.params[pi]
                src += (
                    '    _ = g.set_param(' + String(p.owner_node_id) + ', "' + p.name
                    + '", Float32(' + _gi_fmt_2dp(p.value) + '), Float32(' + _gi_fmt_2dp(p.min_val)
                    + '), Float32(' + _gi_fmt_2dp(p.max_val) + '))\n'
                )
            src += "    return g^\n"

        self.last_ejected_path = path
        self.last_ejected_mojo = src
        self.eject_count += 1
        return (path, src)

    def _would_create_cycle(self, src_idx: Int, dst_idx: Int) -> Bool:
        if src_idx == dst_idx:
            return True
        var n = len(self.nodes)
        var visited = List[Bool](length=n, fill=False)
        var stack = List[Int]()
        stack.append(dst_idx)
        while len(stack) > 0:
            var cur = stack.pop()
            if cur == src_idx:
                return True
            if cur < 0 or cur >= n or visited[cur]:
                continue
            visited[cur] = True
            for ei in range(len(self.edges)):
                if self.edges[ei].src_idx == cur:
                    stack.append(self.edges[ei].dst_idx)
        return False

    def add_node(
        mut self,
        title: String,
        subtitle: String = "",
        badge_text: String = "NODE",
        badge_kind: Int = NODE_BADGE_OK,
    ) -> Int:
        """Interactively adds a node to the active visual graph and refreshes Sugiyama layout."""
        var next_id = 0
        for i in range(len(self.nodes)):
            if self.nodes[i].id >= next_id:
                next_id = self.nodes[i].id + 1
        var idx = len(self.nodes)
        self.nodes.append(
            VisualGraphNode(idx if next_id == idx else next_id, title, subtitle, badge_text, badge_kind, 0, 0, Float32(0.0), Float32(0.0))
        )
        compute_sugiyama_layers(self.nodes, self.edges)
        self.params_dirty = True
        return idx

    def remove_node(mut self, node_idx: Int) -> Bool:
        """Removes `node_idx` and all incident edges, remapping remaining edge endpoints."""
        if node_idx < 0 or node_idx >= len(self.nodes):
            return False
        var removed_id = self.nodes[node_idx].id
        _ = self.nodes.pop(node_idx)
        var kept_edges = List[VisualGraphEdge]()
        for ei in range(len(self.edges)):
            var e = self.edges[ei]
            if e.src_idx == node_idx or e.dst_idx == node_idx:
                continue
            var ns = e.src_idx - 1 if e.src_idx > node_idx else e.src_idx
            var nd = e.dst_idx - 1 if e.dst_idx > node_idx else e.dst_idx
            kept_edges.append(VisualGraphEdge(ns, nd, e.src_pin, e.dst_pin))
        self.edges = kept_edges^
        var kept_params = List[SafeGraphParam]()
        if self.mode == GRAPH_MODE_SHADER_IR:
            # In Shader IR mode, `owner_node_id` is the `ShaderParamBlock` slot (0..15), NOT `nd.id`.
            for pi in range(len(self.params)):
                kept_params.append(self.params[pi].copy())
        elif self.mode == GRAPH_MODE_BEHAVIOR_TREE:
            # In BehaviorTree mode, `owner_node_id` is the visual node index; drop removed & shift > node_idx.
            for pi in range(len(self.params)):
                var p = self.params[pi].copy()
                if p.owner_node_id == node_idx:
                    continue
                if p.owner_node_id > node_idx:
                    p.owner_node_id -= 1
                kept_params.append(p^)
        else:
            for pi in range(len(self.params)):
                if self.params[pi].owner_node_id != removed_id:
                    kept_params.append(self.params[pi].copy())
        self.params = kept_params^
        if self.selected_node == node_idx:
            self.selected_node = -1
        elif self.selected_node > node_idx:
            self.selected_node -= 1
        compute_sugiyama_layers(self.nodes, self.edges)
        self.params_dirty = True
        return True

    def connect_pin(
        mut self,
        src_idx: Int,
        src_pin: Int,
        dst_idx: Int,
        dst_pin: Int,
    ) -> Bool:
        """Connects `(src_idx, src_pin) -> (dst_idx, dst_pin)` rejecting cycles and duplicate wires."""
        var n = len(self.nodes)
        if src_idx < 0 or src_idx >= n or dst_idx < 0 or dst_idx >= n or src_pin < 0 or dst_pin < 0:
            return False
        if self._would_create_cycle(src_idx, dst_idx):
            return False
        for ei in range(len(self.edges)):
            ref e = self.edges[ei]
            if e.src_idx == src_idx and e.dst_idx == dst_idx and e.src_pin == src_pin and e.dst_pin == dst_pin:
                return False
        self.edges.append(VisualGraphEdge(src_idx, dst_idx, src_pin, dst_pin))
        compute_sugiyama_layers(self.nodes, self.edges)
        self.params_dirty = True
        return True

    def disconnect_pin(
        mut self,
        src_idx: Int,
        dst_idx: Int,
        src_pin: Int = -1,
        dst_pin: Int = -1,
    ) -> Bool:
        """Disconnects matching pin edge(s) between `src_idx` and `dst_idx`."""
        var removed = False
        var kept = List[VisualGraphEdge]()
        for ei in range(len(self.edges)):
            var e = self.edges[ei]
            var match_nodes = e.src_idx == src_idx and e.dst_idx == dst_idx
            var match_sp = src_pin < 0 or e.src_pin == src_pin
            var match_dp = dst_pin < 0 or e.dst_pin == dst_pin
            if match_nodes and match_sp and match_dp:
                removed = True
                continue
            kept.append(e)
        if removed:
            self.edges = kept^
            compute_sugiyama_layers(self.nodes, self.edges)
            self.params_dirty = True
        return removed

    def load_vfx_graph(
        mut self,
        title: String,
        node_titles: List[String],
        node_ops: List[String],
        links: List[Tuple[Int, Int]],
    ):
        """Loads an executable `.flvfx` Effect Tree graph into `GRAPH_MODE_VFX_GRAPH`."""
        self.mode = GRAPH_MODE_VFX_GRAPH
        self.graph_title = "VFX (.flvfx): " + title
        self.nodes.clear()
        self.edges.clear()
        self.params.clear()
        self.selected_node = -1
        self.params_dirty = False
        for i in range(len(node_titles)):
            var op_sub = node_ops[i] if i < len(node_ops) else String("vfx.node")
            self.nodes.append(
                VisualGraphNode(i, node_titles[i], op_sub, "FLVFX", NODE_BADGE_OK, 0, 0, Float32(0.0), Float32(0.0))
            )
        for li in range(len(links)):
            var s = links[li][0]
            var d = links[li][1]
            if s >= 0 and s < len(self.nodes) and d >= 0 and d < len(self.nodes) and s != d:
                if not self._would_create_cycle(s, d):
                    self.edges.append(VisualGraphEdge(s, d, 0, 0))
        compute_sugiyama_layers(self.nodes, self.edges)

    def to_json(self) -> String:
        var mode_s = (
            "shader_ir" if self.mode == GRAPH_MODE_SHADER_IR
            else ("behavior_tree" if self.mode == GRAPH_MODE_BEHAVIOR_TREE
            else ("vfx_graph" if self.mode == GRAPH_MODE_VFX_GRAPH else "world_recipe"))
        )
        var n_s = String("[")
        for i in range(len(self.nodes)):
            if i > 0:
                n_s += ","
            ref nd = self.nodes[i]
            n_s += (
                '{"id":' + String(nd.id)
                + ',"title":' + json_quote(nd.title)
                + ',"subtitle":' + json_quote(nd.subtitle)
                + ',"badge":' + json_quote(nd.badge_text)
                + ',"layer":' + String(nd.layer)
                + "}"
            )
        n_s += "]"
        var p_s = String("[")
        for i in range(len(self.params)):
            if i > 0:
                p_s += ","
            ref p = self.params[i]
            p_s += (
                '{"node_id":' + String(p.owner_node_id)
                + ',"name":' + json_quote(p.name)
                + ',"value":' + _gi_fmt_2dp(p.value)
                + "}"
            )
        p_s += "]"
        return (
            '{"mode":' + json_quote(mode_s)
            + ',"read_only_debug":true'
            + ',"title":' + json_quote(self.graph_title)
            + ',"node_count":' + String(len(self.nodes))
            + ',"edge_count":' + String(len(self.edges))
            + ',"cache_hits":' + String(self.recipe_cache_hits)
            + ',"cache_misses":' + String(self.recipe_cache_misses)
            + ',"shader_ir_insts":' + String(self.shader_ir_inst_count)
            + ',"eject_count":' + String(self.eject_count)
            + ',"nodes":' + n_s
            + ',"params":' + p_s
            + "}"
        )


def _badge_color(badge_kind: Int, theme: StudioTheme) -> UInt32:
    if badge_kind == NODE_BADGE_OK: return theme.status_ok
    if badge_kind == NODE_BADGE_RUNNING: return theme.status_warn
    if badge_kind == NODE_BADGE_FAIL: return theme.status_danger
    return theme.text_muted


@no_inline
def draw_graph_inspector_panel(
    mut ui: UiContext,
    mut state: GraphInspectorState,
    rect: RectF,
    theme: StudioTheme,
) -> GraphInspectorAction:
    """Renders Read/Debug-First `PANEL_GRAPH_INSPECTOR` with layered DAG canvas, safe F6 param
    sliders, and 1-click `[Eject to Mojo]` button."""
    var act = GraphInspectorAction(GRAPH_ACT_NONE)
    if rect.w < Float32(40.0) or rect.h < Float32(40.0):
        return act^

    ref dl = ui.draw_list
    var font_slot = ui.font_slot
    var mx = ui.mouse_x
    var my = ui.mouse_y
    var click = ui.mouse_pressed_l and (not ui._blocked_by_modal())
    var down = ui.mouse_down_l and (not ui._blocked_by_modal())

    var pad = Float32(8.0)
    var x0 = rect.x + pad
    var y = rect.y + pad
    var w = max(Float32(120.0), rect.w - pad * Float32(2.0))

    # Top strip: Mode tabs (Shader IR / BehaviorTree / WorldRecipe / VFX) + [Eject to Mojo]
    var tabs = [String("Shader IR"), String("BehaviorTree"), String("WorldRecipe"), String("VFX")]
    var tx = x0
    var th = Float32(22.0)
    for ti in range(4):
        var tw = Float32(72.0) if ti == 0 else (Float32(44.0) if ti == 3 else Float32(82.0))
        var sel = state.mode == ti
        var hov = _gi_hit(mx, my, tx, y, tw, th)
        dl.add_rect_styled(
            tx, y, tw, th,
            theme.accent_soft if sel else (theme.l3_hover if hov else theme.l2_card),
            theme.accent_primary if sel else theme.border_subtle,
            Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        _gi_draw_text(dl, font_slot, ui.font, tabs[ti], tx + Float32(6.0), y + Float32(5.0), Float32(10.0), theme.accent_primary if sel else theme.text_primary)
        if click and hov:
            if state.mode != ti:
                state.mode = ti
                state.nodes.clear()
                state.edges.clear()
                state.params.clear()
                state.selected_node = -1
                state.params_dirty = False
                if ti == GRAPH_MODE_SHADER_IR and state.has_cached_shader_ir:
                    var ir_copy = state.cached_shader_ir.copy()
                    state.load_shader_ir(ir_copy)
                elif ti == GRAPH_MODE_WORLD_RECIPE and state.has_cached_world_recipe:
                    var wr_copy = state.cached_world_recipe.copy()
                    state.load_world_recipe(wr_copy)
                elif ti == GRAPH_MODE_VFX_GRAPH:
                    state.load_vfx_graph(
                        "StudioVfx",
                        [String("Spawn"), String("Force"), String("Render")],
                        [String("vfx.spawn"), String("vfx.force"), String("vfx.ribbon")],
                        [(0, 1), (1, 2)],
                    )
                else:
                    state.graph_title = String("(no graph bound)")
        tx += tw + Float32(4.0)

    var ej_w = Float32(92.0)
    var ej_x = x0 + w - ej_w
    var ej_hov = _gi_hit(mx, my, ej_x, y, ej_w, th)
    dl.add_rect_styled(
        ej_x, y, ej_w, th,
        theme.accent_primary if ej_hov else theme.accent_soft,
        theme.accent_primary,
        Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
    )
    _gi_draw_text(
        dl, font_slot, ui.font, "Eject to Mojo",
        ej_x + Float32(8.0), y + Float32(5.0), Float32(10.0),
        theme.text_on_accent if ej_hov else theme.accent_primary,
    )
    if click and ej_hov:
        var ejected = state.eject_to_mojo()
        act.kind = GRAPH_ACT_EJECT_MOJO
        act.ejected_path = ejected[0]
        act.ejected_source = ejected[1]
    y += th + Float32(5.0)

    # Interactive Graph Action Strip: [+ Node] [Delete] [Compile/Apply] + Live Status
    var ab_h = Float32(20.0)
    var ax = x0
    var add_w = Float32(58.0)
    var add_hov = _gi_hit(mx, my, ax, y, add_w, ab_h)
    dl.add_rect_styled(
        ax, y, add_w, ab_h,
        theme.l3_hover if add_hov else theme.l2_card,
        theme.border_control,
        Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
    )
    _gi_draw_text(dl, font_slot, ui.font, "+ Node", ax + Float32(8.0), y + Float32(4.0), Float32(9.5), theme.text_primary)
    if click and add_hov:
        var prev_sel = state.selected_node
        var new_idx: Int
        if state.mode == GRAPH_MODE_SHADER_IR:
            new_idx = state.add_node("fmul", "f32", "SSA", NODE_BADGE_OK)
        elif state.mode == GRAPH_MODE_VFX_GRAPH:
            new_idx = state.add_node("Ribbon", "vfx.ribbon", "FLVFX", NODE_BADGE_OK)
        elif state.mode == GRAPH_MODE_WORLD_RECIPE:
            new_idx = state.add_node("SDF Prop", "sdf_prop", "MISS", NODE_BADGE_RUNNING)
        else:
            new_idx = state.add_node("Action", "act=" + String(len(state.nodes)), "IDLE", NODE_BADGE_IDLE)
        if prev_sel >= 0 and prev_sel < new_idx:
            _ = state.connect_pin(prev_sel, 0, new_idx, 0)
        state.selected_node = new_idx
        act.kind = GRAPH_ACT_NODE_ADDED
    ax += add_w + Float32(4.0)

    var del_w = Float32(52.0)
    var can_del = state.selected_node >= 0 and state.selected_node < len(state.nodes)
    var del_hov = can_del and _gi_hit(mx, my, ax, y, del_w, ab_h)
    dl.add_rect_styled(
        ax, y, del_w, ab_h,
        theme.l3_hover if del_hov else theme.l2_card,
        theme.status_danger if del_hov else theme.border_subtle,
        Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
    )
    _gi_draw_text(
        dl, font_slot, ui.font, "Delete",
        ax + Float32(9.0), y + Float32(4.0), Float32(9.5),
        theme.status_danger if del_hov else (theme.text_primary if can_del else theme.text_muted),
    )
    if click and del_hov:
        if state.remove_node(state.selected_node):
            act.kind = GRAPH_ACT_NODE_DELETED
    ax += del_w + Float32(4.0)

    var cmp_w = Float32(90.0)
    var cmp_hov = _gi_hit(mx, my, ax, y, cmp_w, ab_h)
    var cmp_lbl = String("Re-eval") if state.mode == GRAPH_MODE_WORLD_RECIPE else String("Compile/Apply")
    dl.add_rect_styled(
        ax, y, cmp_w, ab_h,
        theme.accent_soft if (state.params_dirty or cmp_hov) else theme.l2_card,
        theme.accent_primary if state.params_dirty else theme.border_control,
        Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
    )
    _gi_draw_text(
        dl, font_slot, ui.font, cmp_lbl,
        ax + Float32(8.0), y + Float32(4.0), Float32(9.5),
        theme.accent_primary if (state.params_dirty or cmp_hov) else theme.text_primary,
    )
    if click and cmp_hov:
        if state.mode == GRAPH_MODE_SHADER_IR:
            if state.apply_edits_to_shader_ir():
                act.kind = GRAPH_ACT_COMPILE_APPLY
        elif state.mode == GRAPH_MODE_VFX_GRAPH:
            var flvfx_out = state.compile_vfx_graph_to_flvfx()
            act.kind = GRAPH_ACT_COMPILE_APPLY
            act.ejected_path = String("build/compiled_graph.flvfx")
            act.ejected_source = flvfx_out
        elif state.mode == GRAPH_MODE_WORLD_RECIPE:
            act.kind = GRAPH_ACT_REEVAL_RECIPE
        else:
            state.params_dirty = False
            state.live_compile_count += 1
            act.kind = GRAPH_ACT_COMPILE_APPLY
    ax += cmp_w + Float32(8.0)

    # Live status text
    var info_s = state.graph_title + (" · DIRTY" if state.params_dirty else " · LIVE")
    if state.mode == GRAPH_MODE_SHADER_IR:
        info_s += " · " + String(state.shader_ir_inst_count) + " SSA"
    elif state.mode == GRAPH_MODE_VFX_GRAPH:
        info_s += " · " + String(len(state.nodes)) + " VFX nodes"
    elif state.mode == GRAPH_MODE_WORLD_RECIPE:
        info_s += " · H:" + String(state.recipe_cache_hits) + "/M:" + String(state.recipe_cache_misses)
    elif state.bt_bb_summary.byte_length() > 0:
        info_s += " · " + state.bt_bb_summary
    if x0 + w - ax >= Float32(60.0):
        _gi_draw_text(dl, font_slot, ui.font, info_s, ax, y + Float32(4.0), Float32(9.5), theme.text_secondary)
    y += ab_h + Float32(6.0)

    # Layered DAG Canvas
    var param_area_h = Float32(min(4, len(state.params)) * 22 + 10) if len(state.params) > 0 else Float32(0.0)
    var canvas_h = max(Float32(64.0), rect.bottom() - y - param_area_h - Float32(6.0))
    var canvas_hov = _gi_hit(mx, my, x0, y, w, canvas_h)

    # Interactive wheel-zoom centered on pointer & pointer drag panning
    if canvas_hov and ui.mouse_wheel != Float32(0.0):
        var old_z = max(Float32(0.35), state.zoom)
        var z_factor = Float32(1.12) if ui.mouse_wheel > Float32(0.0) else Float32(0.89)
        var new_z = max(Float32(0.35), min(Float32(3.0), old_z * z_factor))
        var local_x = mx - x0
        var local_y = my - y
        var world_x = (local_x - state.pan_x) / old_z
        var world_y = (local_y - state.pan_y) / old_z
        state.zoom = new_z
        state.pan_x = local_x - world_x * new_z
        state.pan_y = local_y - world_y * new_z

    if not down:
        state.is_panning = False

    dl.add_rect(x0, y, w, canvas_h, theme.l0_canvas, Float32(4.0), Float32(1.0), theme.border_subtle)
    dl.push_clip(
        Int(x0 + Float32(1.0)),
        Int(y + Float32(1.0)),
        Int(x0 + w - Float32(1.0)),
        Int(y + canvas_h - Float32(1.0)),
    )

    var z = max(Float32(0.35), min(Float32(3.0), state.zoom))
    var node_w = Float32(124.0) * z
    var node_h = Float32(38.0) * z
    var hit_any_node = False
    if len(state.nodes) == 0:
        _gi_draw_text(
            dl, font_slot, ui.font,
            "No live graph bound in current mode (select a shaded mesh, NPC, or WorldRecipe).",
            x0 + Float32(12.0), y + Float32(16.0), Float32(10.0), theme.text_muted,
        )
    else:
        # Draw quadratic Bezier edges first
        for ei in range(len(state.edges)):
            var s = state.edges[ei].src_idx
            var d = state.edges[ei].dst_idx
            if s < 0 or s >= len(state.nodes) or d < 0 or d >= len(state.nodes):
                continue
            var sx = x0 + state.nodes[s].x * z + state.pan_x + node_w
            var sy = y + state.nodes[s].y * z + state.pan_y + node_h * Float32(0.5)
            var dx = x0 + state.nodes[d].x * z + state.pan_x
            var dy = y + state.nodes[d].y * z + state.pan_y + node_h * Float32(0.5)
            var cx = Float32(0.5) * (sx + dx)
            var cy = Float32(0.5) * (sy + dy)
            dl.add_quad_bezier(sx, sy, cx, cy, dx, dy, max(Float32(1.0), Float32(1.6) * z), rgba8_with_alpha(theme.accent_primary, 175))

        # Draw nodes
        for ni in range(len(state.nodes)):
            ref nd = state.nodes[ni]
            var nx = x0 + nd.x * z + state.pan_x
            var ny = y + nd.y * z + state.pan_y
            var bcol = _badge_color(nd.badge_kind, theme)
            var sel = state.selected_node == ni
            var hov = _gi_hit(mx, my, nx, ny, node_w, node_h)
            dl.add_rect_styled(
                nx, ny, node_w, node_h,
                theme.l3_hover if (sel or hov) else theme.l2_card,
                theme.accent_primary if sel else bcol,
                Float32(4.0) * z, Float32(1.2), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
            )
            dl.add_rect(nx + Float32(2.0), ny + Float32(4.0) * z, Float32(3.0), max(Float32(4.0), node_h - Float32(8.0) * z), bcol, Float32(1.5))
            _gi_draw_text(dl, font_slot, ui.font, nd.title, nx + Float32(9.0) * z, ny + Float32(5.0) * z, max(Float32(7.0), Float32(10.0) * z), theme.text_primary)
            _gi_draw_text(dl, font_slot, ui.font, nd.subtitle, nx + Float32(9.0) * z, ny + Float32(20.0) * z, max(Float32(6.5), Float32(8.8) * z), theme.text_muted)
            _gi_draw_text(dl, font_slot, ui.font, nd.badge_text, nx + node_w - Float32(34.0) * z, ny + Float32(5.0) * z, max(Float32(6.5), Float32(8.5) * z), bcol)
            if click and hov:
                hit_any_node = True
                state.selected_node = ni
                if state.mode == GRAPH_MODE_WORLD_RECIPE:
                    state.solo_stage_id = nd.id

    if click and canvas_hov and not hit_any_node:
        state.is_panning = True
    if down and state.is_panning:
        state.pan_x += ui.mouse_delta_x
        state.pan_y += ui.mouse_delta_y

    dl.pop_clip()
    y += canvas_h + Float32(6.0)

    # Safe Parameter Tweaks (synced with F6 TweakPanel)
    var max_p = min(4, len(state.params))
    for pi in range(max_p):
        if y + Float32(20.0) > rect.bottom():
            break
        var lbl_w = Float32(118.0)
        var val_w = Float32(40.0)
        var tr_x = x0 + lbl_w
        var tr_w = max(Float32(40.0), w - lbl_w - val_w - Float32(6.0))
        _gi_draw_text(dl, font_slot, ui.font, state.params[pi].name, x0, y + Float32(3.0), Float32(9.5), theme.text_secondary)
        dl.add_rect(tr_x, y + Float32(5.0), tr_w, Float32(10.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        var span = max(Float32(1.0e-5), state.params[pi].max_val - state.params[pi].min_val)
        var u = max(Float32(0.0), min(Float32(1.0), (state.params[pi].value - state.params[pi].min_val) / span))
        dl.add_rect(tr_x + Float32(1.0), y + Float32(6.0), max(Float32(2.0), (tr_w - Float32(2.0)) * u), Float32(8.0), theme.accent_primary, Float32(2.0))
        _gi_draw_text(dl, font_slot, ui.font, _gi_fmt_2dp(state.params[pi].value), tr_x + tr_w + Float32(6.0), y + Float32(3.0), Float32(9.5), theme.text_primary)
        if down and _gi_hit(mx, my, tr_x, y, tr_w, Float32(20.0)):
            var nu = max(Float32(0.0), min(Float32(1.0), (mx - tr_x) / max(Float32(1.0), tr_w)))
            var new_v = state.params[pi].min_val + nu * span
            state.params[pi].value = new_v
            state.params_dirty = True
            var own = state.params[pi].owner_node_id
            if state.mode == GRAPH_MODE_SHADER_IR and own >= 0 and own < 16:
                state.shader_params.values[own] = new_v
            elif state.mode == GRAPH_MODE_WORLD_RECIPE:
                _ = state.apply_world_recipe_param(pi, new_v)
            elif state.mode == GRAPH_MODE_BEHAVIOR_TREE and own >= 0 and own < len(state.nodes):
                if state.nodes[own].subtitle.startswith("p="):
                    state.nodes[own].subtitle = "p=" + _gi_fmt_2dp(new_v)
            act.kind = GRAPH_ACT_PARAM_TWEAKED
            act.param_index = pi
            act.param_value = new_v
        y += Float32(22.0)

    return act^
