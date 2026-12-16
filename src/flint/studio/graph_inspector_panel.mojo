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
    IR_OP_SELECT_F32,
    IR_OP_SIN,
    IR_OP_SQRT,
    IR_OP_VEC_CROSS,
    IR_OP_VEC_DOT,
    SHADER_PARAM_KIND_FLOAT,
    ShaderIrGraph,
    ShaderParamBlock,
    ir_op_name,
    ir_type_name,
)
from flint.ui.context import UiContext
from flint.ui.draw_list import UI_FLAG_BORDER, UI_FLAG_TOP_BEVEL, UiDrawList
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme, rgba8, rgba8_with_alpha

comptime GRAPH_MODE_SHADER_IR: Int = 0
comptime GRAPH_MODE_BEHAVIOR_TREE: Int = 1
comptime GRAPH_MODE_WORLD_RECIPE: Int = 2
comptime GRAPH_MODE_VFX_GRAPH: Int = 3

comptime GRAPH_ACT_NONE: Int = 0
comptime GRAPH_ACT_EJECT_MOJO: Int = 1
comptime GRAPH_ACT_PARAM_TWEAKED: Int = 2
comptime GRAPH_ACT_REEVAL_RECIPE: Int = 3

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
    var eject_count: Int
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
        self.eject_count = 0
        self.bound_entity_id = -1
        self.params_dirty = False

    def load_shader_ir(mut self, ir: ShaderIrGraph):
        """Read-only adapter: projects a compiled `SurfaceShader` SSA IR into layered DAG nodes."""
        self.mode = GRAPH_MODE_SHADER_IR
        self.graph_title = "SurfaceShader: " + ir.name
        self.nodes.clear()
        self.edges.clear()
        self.params.clear()
        self.shader_ir_inst_count = ir.inst_count()
        self.shader_ir_portable = ir.is_portable
        self.shader_params = ir.params.copy()
        self.cached_shader_ir = ir.copy()
        self.has_cached_shader_ir = True

        var id_to_node = List[Tuple[UInt32, Int]]()
        var max_vis_insts = min(24, len(ir.insts))

        # Inputs (capped to keep canvas legible)
        var max_in = min(8, len(ir.inputs))
        for i in range(max_in):
            ref inp = ir.inputs[i]
            var idx = len(self.nodes)
            var b_txt = ("p" + String(inp.param_slot)) if inp.param_slot >= 0 else ir_type_name(inp.type_kind)
            self.nodes.append(VisualGraphNode(idx, inp.name, "%" + String(inp.id), b_txt, NODE_BADGE_OK, 0, 0, Float32(0.0), Float32(0.0)))
            id_to_node.append((inp.id, idx))

        # SSA Instructions
        for i in range(max_vis_insts):
            ref ins = ir.insts[i]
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
            # Connect def-use edges from inputs / prior SSA results
            var ops = [ins.a, ins.b, ins.c]
            for oi in range(3):
                var ref_id = ops[oi]
                if ref_id == 0:
                    continue
                for m in range(len(id_to_node)):
                    if id_to_node[m][0] == ref_id and id_to_node[m][1] != idx:
                        self.edges.append(VisualGraphEdge(id_to_node[m][1], idx))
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
        if kind_low.find("selector") >= 0 or sub_low.find("selector") >= 0:
            src += "    _ = b.begin_selector()  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("sequence") >= 0 or sub_low.find("sequence") >= 0:
            src += "    _ = b.begin_sequence()  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("parallel") >= 0 or sub_low.find("parallel") >= 0:
            src += "    _ = b.begin_parallel()  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("invert") >= 0:
            src += "    _ = b.begin_inverter()  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("cooldown") >= 0:
            src += "    _ = b.begin_cooldown(Float32(" + self._bt_param_str(node_idx, "1.0") + "))  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("timeout") >= 0:
            src += "    _ = b.begin_timeout(Float32(" + self._bt_param_str(node_idx, "2.0") + "))  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("repeat") >= 0:
            src += "    _ = b.begin_repeat()  # " + nd.title + "\n"
            for ci in range(len(children)):
                self._eject_bt_node(children[ci], visited, src, depth + 1)
            src += "    b.end_composite()\n"
        elif kind_low.find("wait") >= 0 or sub_low.find("wait") >= 0:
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
        var dot_pos = full_name.find(".")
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
                if nm == "world_pos" or nm == "pos":
                    return "inp.world_pos"
                if nm == "world_normal" or nm == "normal":
                    return "inp.world_normal"
                if nm == "uv":
                    return "inp.uv"
                if nm == "time":
                    return "inp.time"
                return "s_" + String(id_u)
        return "s_" + String(id_u)

    def _eject_shader_ir_body(self) -> String:
        """Traverses `cached_shader_ir` SSA instructions and emits real `ShaderDsl` expressions."""
        ref ir = self.cached_shader_ir
        if not self.has_cached_shader_ir or (len(ir.insts) == 0 and len(ir.outputs) == 0):
            return (
                "    var out = SurfaceShaderOutputs.pbr(dsl, inp.color, roughness=Float32(0.45), metallic=Float32(0.0))\n"
                "    return out\n"
            )
        var body = String("")
        var emitted_ids = List[Int]()
        # Bind named SSA inputs & exposed params
        for i in range(len(ir.inputs)):
            ref inp_node = ir.inputs[i]
            emitted_ids.append(Int(inp_node.id))
            if inp_node.param_slot >= 0:
                body += (
                    "    var s_" + String(inp_node.id)
                    + " = dsl.param_f32(" + String(inp_node.param_slot)
                    + ")  # " + inp_node.name + "\n"
                )
            else:
                var ref_expr = Self._shader_ssa_ref(inp_node.id, ir)
                if ref_expr != "s_" + String(inp_node.id):
                    body += "    var s_" + String(inp_node.id) + " = " + ref_expr + "  # " + inp_node.name + "\n"
                else:
                    body += "    var s_" + String(inp_node.id) + " = inp.color  # input " + inp_node.name + "\n"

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
            elif ins.op == IR_OP_PARAM_F32:
                expr = "dsl.param_f32(" + String(Int(ins.const_u32)) + ")"
            elif ins.op == IR_OP_INPUT:
                expr = "inp.color"
            elif ins.op == IR_OP_FNEG:
                expr = "dsl.fneg(" + sa + ")"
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
            elif ins.op == IR_OP_FABS:
                expr = "dsl.fabs(" + sa + ")"
            elif ins.op == IR_OP_FLOOR:
                expr = "dsl.floor(" + sa + ")"
            elif ins.op == IR_OP_FRACT:
                expr = "dsl.fract(" + sa + ")"
            elif ins.op == IR_OP_SIN:
                expr = "dsl.sin(" + sa + ")"
            elif ins.op == IR_OP_COS:
                expr = "dsl.cos(" + sa + ")"
            elif ins.op == IR_OP_POW:
                expr = "dsl.pow(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_EXP2:
                expr = "dsl.exp2(" + sa + ")"
            elif ins.op == IR_OP_LOG2:
                expr = "dsl.log2(" + sa + ")"
            elif ins.op == IR_OP_SQRT:
                expr = "dsl.sqrt(" + sa + ")"
            elif ins.op == IR_OP_RSQRT:
                expr = "dsl.rsqrt(" + sa + ")"
            elif ins.op == IR_OP_FMIN:
                expr = "dsl.fmin(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_FMAX:
                expr = "dsl.fmax(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_FCLAMP:
                expr = "dsl.fclamp(" + sa + ", " + sb + ", " + sc + ")"
            elif ins.op == IR_OP_SELECT_F32:
                expr = "dsl.select_f32(" + sa + ", " + sb + ", " + sc + ")"
            elif ins.op == IR_OP_CONSTRUCT_VEC2:
                expr = "dsl.vec2(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_CONSTRUCT_VEC3:
                expr = "dsl.vec3(" + sa + ", " + sb + ", " + sc + ")"
            elif ins.op == IR_OP_CONSTRUCT_VEC4:
                expr = "dsl.vec4(" + sa + ", " + sb + ", " + sc + ", " + sd + ")"
            elif ins.op == IR_OP_EXTRACT:
                expr = "dsl.extract(" + sa + ", " + String(Int(ins.const_u32)) + ")"
            elif ins.op == IR_OP_VEC_DOT:
                expr = "dsl.dot(" + sa + ", " + sb + ")"
            elif ins.op == IR_OP_VEC_CROSS:
                expr = "dsl.cross(" + sa + ", " + sb + ")"
            else:
                expr = "dsl." + ir_op_name(ins.op) + "(" + sa + (", " + sb if ins.b != 0 else "") + (", " + sc if ins.c != 0 else "") + ")"
            body += "    var " + dst + " = " + expr + "  # " + ir_op_name(ins.op) + "\n"

        # Bind outputs from traversed SSA IDs
        var albedo_ref = String("inp.color")
        var rough_ref = String("dsl.const_f32(Float32(0.45))")
        var metal_ref = String("dsl.const_f32(Float32(0.0))")
        var emiss_ref = String("")
        var opac_ref = String("")
        for oi in range(len(ir.outputs)):
            ref outp = ir.outputs[oi]
            var onm = outp.name.lower()
            var oref = "s_" + String(outp.id)
            if onm.find("albedo") >= 0 or onm.find("color") >= 0:
                albedo_ref = oref
            elif onm.find("rough") >= 0:
                rough_ref = oref
            elif onm.find("metal") >= 0:
                metal_ref = oref
            elif onm.find("emiss") >= 0:
                emiss_ref = oref
            elif onm.find("opac") >= 0 or onm.find("alpha") >= 0:
                opac_ref = oref
        body += "    var out = SurfaceShaderOutputs()\n"
        body += "    out.base_color = " + albedo_ref + "\n"
        body += "    out.roughness = " + rough_ref + "\n"
        body += "    out.metallic = " + metal_ref + "\n"
        if emiss_ref.byte_length() > 0:
            body += "    out.emissive = " + emiss_ref + "\n"
        if opac_ref.byte_length() > 0:
            body += "    out.opacity = " + opac_ref + "\n"
        body += "    return out\n"
        return body^

    @no_inline
    def eject_to_mojo(mut self) -> Tuple[String, String]:
        """Generates clean, idiomatic Pure-Mojo 1.2 source code for the currently inspected graph."""
        var path: String
        var src: String
        if self.mode == GRAPH_MODE_SHADER_IR:
            path = String("build/ejected_surface_shader.mojo")
            src = (
                '"""Ejected from Flint Studio Graph Inspector (Read/Debug-First -> Pure Mojo 1.2)."""\n'
                "from flint.render.shader_dsl import ShaderDsl, ShaderParamBlock\n"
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
            path = String("build/ejected_vfx_graph.mojo")
            src = (
                '"""Ejected from Flint Studio Graph Inspector (.flvfx VFX Graph -> Pure Mojo 1.2)."""\n'
                "# Graph: " + self.graph_title + "\n"
                "def describe_ejected_vfx_graph() -> String:\n"
                '    return "' + self.graph_title + " (" + String(len(self.nodes)) + " nodes, " + String(len(self.edges)) + ' links)"\n'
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
                if sub_low.find("spline") >= 0: op_c = String("RECIPE_OP_SPLINE_CARVE")
                elif sub_low.find("sdf") >= 0: op_c = String("RECIPE_OP_SDF_PROP")
                elif sub_low.find("wfc") >= 0: op_c = String("RECIPE_OP_WFC_SETTLEMENT")
                elif sub_low.find("ecology") >= 0: op_c = String("RECIPE_OP_ECOLOGY")
                elif sub_low.find("brush") >= 0: op_c = String("RECIPE_OP_BRUSH_LEVEL")
                elif sub_low.find("layout") >= 0: op_c = String("RECIPE_OP_LAYOUT_SOLVE")
                elif sub_low.find("biome") >= 0 or sub_low.find("scatter") >= 0: op_c = String("RECIPE_OP_BIOME_SCATTER")
                elif sub_low.find("weather") >= 0: op_c = String("RECIPE_OP_WEATHERING")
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
        for i in range(len(node_titles)):
            var op_sub = node_ops[i] if i < len(node_ops) else String("vfx.node")
            self.nodes.append(
                VisualGraphNode(i, node_titles[i], op_sub, "FLVFX", NODE_BADGE_OK, 0, 0, Float32(0.0), Float32(0.0))
            )
        for li in range(len(links)):
            var s = links[li][0]
            var d = links[li][1]
            if s >= 0 and s < len(self.nodes) and d >= 0 and d < len(self.nodes) and s != d:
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

    # Top strip: Mode tabs + [Eject to Mojo]
    var tabs = [String("Shader IR"), String("BehaviorTree"), String("WorldRecipe")]
    var tx = x0
    var th = Float32(22.0)
    for ti in range(3):
        var tw = Float32(76.0) if ti == 0 else Float32(88.0)
        var sel = state.mode == ti
        var hov = _gi_hit(mx, my, tx, y, tw, th)
        dl.add_rect_styled(
            tx, y, tw, th,
            theme.accent_soft if sel else (theme.l3_hover if hov else theme.l2_card),
            theme.accent_primary if sel else theme.border_subtle,
            Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        _gi_draw_text(dl, font_slot, ui.font, tabs[ti], tx + Float32(7.0), y + Float32(5.0), Float32(10.0), theme.accent_primary if sel else theme.text_primary)
        if click and hov:
            if state.mode != ti:
                state.mode = ti
                if ti == GRAPH_MODE_SHADER_IR and state.has_cached_shader_ir:
                    var ir_copy = state.cached_shader_ir.copy()
                    state.load_shader_ir(ir_copy)
                elif ti == GRAPH_MODE_WORLD_RECIPE and state.has_cached_world_recipe:
                    var wr_copy = state.cached_world_recipe.copy()
                    state.load_world_recipe(wr_copy)
        tx += tw + Float32(4.0)

    var ej_w = Float32(96.0)
    var ej_x = x0 + w - ej_w
    if state.mode == GRAPH_MODE_WORLD_RECIPE and ej_x - tx >= Float32(84.0):
        var re_w = Float32(78.0)
        var re_x = ej_x - re_w - Float32(6.0)
        var re_hov = _gi_hit(mx, my, re_x, y, re_w, th)
        dl.add_rect_styled(
            re_x, y, re_w, th,
            theme.l3_hover if re_hov else theme.l2_card,
            theme.accent_primary if state.params_dirty else theme.border_control,
            Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        _gi_draw_text(
            dl, font_slot, ui.font, "Re-eval",
            re_x + Float32(14.0), y + Float32(5.0), Float32(10.0),
            theme.accent_primary if state.params_dirty else theme.text_primary,
        )
        if click and re_hov:
            act.kind = GRAPH_ACT_REEVAL_RECIPE
    var ej_hov = _gi_hit(mx, my, ej_x, y, ej_w, th)
    dl.add_rect_styled(
        ej_x, y, ej_w, th,
        theme.accent_primary if ej_hov else theme.accent_soft,
        theme.accent_primary,
        Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
    )
    _gi_draw_text(
        dl, font_slot, ui.font, "Eject to Mojo",
        ej_x + Float32(9.0), y + Float32(5.0), Float32(10.0),
        theme.text_on_accent if ej_hov else theme.accent_primary,
    )
    if click and ej_hov:
        var ejected = state.eject_to_mojo()
        act.kind = GRAPH_ACT_EJECT_MOJO
        act.ejected_path = ejected[0]
        act.ejected_source = ejected[1]
    y += th + Float32(6.0)

    # Read-only status bar
    var info_s = state.graph_title + " · READ/DEBUG"
    if state.mode == GRAPH_MODE_SHADER_IR:
        info_s += " · " + String(state.shader_ir_inst_count) + " SSA insts"
    elif state.mode == GRAPH_MODE_WORLD_RECIPE:
        info_s += " · Cache H:" + String(state.recipe_cache_hits) + "/M:" + String(state.recipe_cache_misses)
    elif state.bt_bb_summary.byte_length() > 0:
        info_s += " · " + state.bt_bb_summary
    _gi_draw_text(dl, font_slot, ui.font, info_s, x0, y, Float32(9.5), theme.text_secondary)
    y += Float32(16.0)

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
