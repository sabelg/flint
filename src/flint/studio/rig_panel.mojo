"""Flint Studio Rig panel (`flint.studio.rig_panel`): skeleton overlay, joint picking + translate
gizmo, weight heatmap and brush, clip transport, sockets / props.

The panel edits one GLB (`RigPanelState.path`). Every edit runs the same `flint.studio.rig_ops`
function the `anim.*` MCP tools run and is committed with `rig_commit`, a `TX_FILE_EDIT` on the
Studio undo stack: Ctrl+Z / `studio.undo_redo` undo agent and panel edits in one history, and
`FlintStudioState.rig_revision` tells the panel to reload after an agent edit, an undo or a redo.

  - Viewport: mesh points (grey, or the selected joint's weights as a heatmap), bones and joint
    dots; click a joint to select it; drag the translate gizmo (W) to move it in the rest pose
    (committed on release, children kept); with a brush mode on, drag over the mesh to add,
    subtract or smooth the selected joint's weights (one undo step per stroke).
  - Panel: GLB path + Load, joint list, numeric joint position, heatmap / mesh / keep-children
    toggles, brush mode / radius / strength, smooth / mirror / normalize buttons, clip transport
    (play / pause / scrub, frames at `motion_tools.nearest_frame`), sockets list and
    "Attach prop GLB to <joint>".
"""
from std.math import abs, max, min, sqrt
from flint.assets.model import NativeModel
from flint.core.math import Quat, Vec3
from flint.studio.gizmo import (
    GIZMO_AXIS_NONE,
    GIZMO_AXIS_X,
    GIZMO_AXIS_Y,
    GIZMO_AXIS_Z,
    GIZMO_MODE_TRANSLATE,
    GIZMO_PLANE_XY,
    GIZMO_PLANE_XZ,
    GIZMO_PLANE_YZ,
    ViewportRay,
    pick_gizmo_handle,
    project_world_to_viewport,
    ray_axis_closest_param,
    ray_plane_hit,
)
from flint.studio.motion_tools import last_frame, nearest_frame
from flint.studio.rig_ops import (
    SEL_DOMINANT,
    SEL_SPHERE,
    WEIGHT_OP_ADD,
    WEIGHT_OP_MIRROR,
    WEIGHT_OP_NORMALIZE,
    WEIGHT_OP_SMOOTH,
    RigSkeleton,
    WeightEdit,
    attach_prop,
    edit_weights,
    is_skinned_mesh,
    list_sockets_json,
    move_joint,
    posed_vertices,
    reset_to_rest,
    retarget_into,
    rig_commit,
    rig_load,
    rig_skeleton,
    rig_skin_index,
)
from flint.studio.studio_app import FlintStudioState
from flint.ui.context import pack_rgba8
from flint.ui.flexbox_dock import FlexStyle, RectF

comptime BRUSH_OFF: Int = 0
comptime BRUSH_ADD: Int = 1
comptime BRUSH_SUB: Int = 2
comptime BRUSH_SMOOTH: Int = 3
comptime RIG_OVERLAY_POINTS: Int = 6000


struct RigPanelState(Copyable, Movable):
    var path: String
    var path_input: String
    var prop_input: String
    var socket_input: String
    var model: NativeModel
    var loaded: Bool
    var revision: Int
    var skel: RigSkeleton
    var selected_joint: Int
    var show_mesh: Bool
    var show_heatmap: Bool
    var keep_children: Bool
    var brush_mode: Int
    var brush_radius: Float32
    var brush_strength: Float32
    var stroke_active: Bool
    var stroke_dabs: Int
    var anim: Int
    var playing: Bool
    var time: Float32
    var dragging: Bool
    var drag_axis: Int
    var drag_start: Vec3
    var drag_t0: Float32
    var drag_pos: Vec3
    var edit_pos: Vec3
    var status: String
    var posed: List[Float32]        # sampled overlay points (x, y, z)
    var posed_ids: List[Int]        # (mesh << 32) | vertex of each overlay point
    var joint_pos: List[Vec3]       # current-pose joint positions
    var sockets_json: String
    var commits: Int

    def __init__(out self):
        self.path = String()
        self.path_input = String("rig.glb")
        self.prop_input = String("prop.glb")
        self.socket_input = String("hand_r")
        self.model = NativeModel()
        self.loaded = False
        self.revision = -1
        self.skel = RigSkeleton()
        self.selected_joint = -1
        self.show_mesh = True
        self.show_heatmap = True
        self.keep_children = True
        self.brush_mode = BRUSH_OFF
        self.brush_radius = Float32(0.08)
        self.brush_strength = Float32(0.25)
        self.stroke_active = False
        self.stroke_dabs = 0
        self.anim = -1
        self.playing = False
        self.time = 0
        self.dragging = False
        self.drag_axis = GIZMO_AXIS_NONE
        self.drag_start = Vec3()
        self.drag_t0 = 0
        self.drag_pos = Vec3()
        self.edit_pos = Vec3()
        self.status = String("No rig loaded")
        self.posed = List[Float32]()
        self.posed_ids = List[Int]()
        self.joint_pos = List[Vec3]()
        self.sockets_json = String()
        self.commits = 0

    def refresh_pose(mut self):
        """Samples the clip at `time` (or the rest pose) and caches overlay points / joint positions."""
        if not self.loaded:
            return
        if self.anim >= 0 and self.anim < len(self.model.animations) and (self.playing or self.time > 0):
            self.model.sample_clip(self.anim, self.time)
        else:
            reset_to_rest(self.model)
        self.posed = List[Float32]()
        self.posed_ids = List[Int]()
        var total = 0
        for m in range(len(self.model.meshes)):
            total += self.model.meshes[m].vertex_count()
        var step = max(1, total // RIG_OVERLAY_POINTS)
        var k = 0
        for m in range(len(self.model.meshes)):
            var p = posed_vertices(self.model, m)
            for v in range(len(p) // 3):
                if k % step == 0:
                    self.posed.append(p[3 * v])
                    self.posed.append(p[3 * v + 1])
                    self.posed.append(p[3 * v + 2])
                    self.posed_ids.append((m << 32) | v)
                k += 1
        var g = self.model.global_transforms()
        self.joint_pos = List[Vec3]()
        for j in range(self.skel.count()):
            var n = self.skel.nodes[j]
            self.joint_pos.append(Vec3(g[n].values[12], g[n].values[13], g[n].values[14]) if n >= 0 and n < len(g) else Vec3())
        if self.selected_joint >= 0 and self.selected_joint < len(self.joint_pos) and not self.dragging:
            self.edit_pos = self.skel.world[self.selected_joint]

    def reload(mut self, revision: Int) raises:
        self.model = rig_load(self.path)
        self.skel = rig_skeleton(self.model)
        self.loaded = True
        self.revision = revision
        if self.selected_joint >= self.skel.count():
            self.selected_joint = -1
        if self.anim >= len(self.model.animations):
            self.anim = -1
        if self.anim < 0 and len(self.model.animations) > 0:
            self.anim = 0
        self.sockets_json = list_sockets_json(self.model)
        self.refresh_pose()
        self.status = String(self.skel.count()) + " joints, " + String(len(self.model.meshes)) + " meshes, " + String(len(self.model.animations)) + " clips (rev " + String(revision) + ")"

    def heat_weight(self, id: Int) -> Float32:
        if self.selected_joint < 0:
            return 0
        var m = id >> 32
        var v = id & 0xFFFFFFFF
        if m >= len(self.model.meshes) or len(self.model.meshes[m].weights) < (v + 1) * 4:
            return 0
        var t = Float32(0)
        for s in range(4):
            if Int(self.model.meshes[m].joints[v * 4 + s]) == self.selected_joint:
                t += self.model.meshes[m].weights[v * 4 + s]
        return t


# ============================================================================
# Operations (each is the MCP tool's function + rig_commit)
# ============================================================================

def rig_panel_open(mut studio: FlintStudioState, path: String) -> Bool:
    studio.rig.path = path
    studio.rig.path_input = path
    try:
        studio.rig.reload(studio.rig_revision)
        return True
    except e:
        studio.rig.loaded = False
        studio.rig.status = "Load failed: " + String(e)
        return False


def rig_panel_sync(mut studio: FlintStudioState):
    """Reloads the GLB when another edit (MCP tool, undo, redo) bumped `rig_revision`."""
    if not studio.rig.loaded or studio.rig.revision == studio.rig_revision or studio.rig.stroke_active:
        return
    try:
        studio.rig.reload(studio.rig_revision)
    except e:
        studio.rig.status = "Reload failed: " + String(e)
        studio.rig.revision = studio.rig_revision


def _commit(mut studio: FlintStudioState, var model: NativeModel, label: String) -> Bool:
    try:
        var path = studio.rig.path
        var rev = rig_commit(studio, path, model, label)
        studio.rig.commits += 1
        studio.rig.reload(rev)
        return True
    except e:
        studio.rig.status = label + " failed: " + String(e)
        return False


def rig_panel_move_selected(mut studio: FlintStudioState, target: Vec3) -> Bool:
    """`anim.move_joint` for the selected joint (children kept per the toggle)."""
    var j = studio.rig.selected_joint
    if not studio.rig.loaded or j < 0 or j >= studio.rig.skel.count():
        return False
    var model = studio.rig.model.copy()
    try:
        _ = move_joint(model, studio.rig.skel.names[j], target, studio.rig.keep_children)
    except e:
        studio.rig.status = "Move failed: " + String(e)
        return False
    return _commit(studio, model^, "Rig: move " + studio.rig.skel.names[j])


def rig_panel_weight_op(mut studio: FlintStudioState, op: Int, label: String) -> Bool:
    """`anim.edit_weights` on the selected joint's dominant vertices (smooth / normalize) or the
    whole mesh (mirror left to right)."""
    if not studio.rig.loaded:
        return False
    var e = WeightEdit()
    e.op = op
    e.strength = Float32(0.5)
    e.iterations = 2
    if op == WEIGHT_OP_SMOOTH and studio.rig.selected_joint >= 0:
        e.selection = SEL_DOMINANT
        e.dominant_joint = studio.rig.skel.names[studio.rig.selected_joint]
    var model = studio.rig.model.copy()
    try:
        var rep = edit_weights(model, e, measure=False)
        studio.rig.status = label + ": " + String(rep.changed) + " vertices changed"
    except err:
        studio.rig.status = label + " failed: " + String(err)
        return False
    return _commit(studio, model^, "Rig: " + label)


def rig_panel_brush_dab(mut studio: FlintStudioState, center: Vec3) raises -> Int:
    """One brush dab on the in-memory model (committed by `rig_panel_end_stroke`)."""
    if not studio.rig.loaded or studio.rig.selected_joint < 0 or studio.rig.brush_mode == BRUSH_OFF:
        return 0
    var e = WeightEdit()
    e.selection = SEL_SPHERE
    e.center = center
    e.radius = studio.rig.brush_radius
    e.falloff = True
    e.joint = studio.rig.skel.names[studio.rig.selected_joint]
    if studio.rig.brush_mode == BRUSH_SMOOTH:
        e.op = WEIGHT_OP_SMOOTH
        e.strength = studio.rig.brush_strength
        e.joint = String()
    else:
        e.op = WEIGHT_OP_ADD
        e.strength = studio.rig.brush_strength if studio.rig.brush_mode == BRUSH_ADD else -studio.rig.brush_strength
    reset_to_rest(studio.rig.model)
    var rep = edit_weights(studio.rig.model, e, measure=False)
    studio.rig.stroke_active = True
    studio.rig.stroke_dabs += 1
    studio.rig.refresh_pose()
    return rep.changed


def rig_panel_end_stroke(mut studio: FlintStudioState) -> Bool:
    """Commits a brush stroke as one undo step."""
    if not studio.rig.stroke_active:
        return False
    studio.rig.stroke_active = False
    var dabs = studio.rig.stroke_dabs
    studio.rig.stroke_dabs = 0
    var model = studio.rig.model.copy()
    return _commit(studio, model^, "Rig: weight brush (" + String(dabs) + " dabs)")


def rig_panel_attach_prop(mut studio: FlintStudioState, prop_path: String, socket: String) -> Bool:
    """`anim.attach_prop` to the selected joint."""
    var j = studio.rig.selected_joint
    if not studio.rig.loaded or j < 0:
        studio.rig.status = "Select a joint first"
        return False
    var model = studio.rig.model.copy()
    try:
        var prop = rig_load(prop_path)
        _ = attach_prop(model, prop, studio.rig.skel.names[j], socket, Vec3(), Quat(), Vec3(1, 1, 1))
    except e:
        studio.rig.status = "Attach failed: " + String(e)
        return False
    return _commit(studio, model^, "Rig: attach " + socket)


def rig_panel_retarget(mut studio: FlintStudioState, bvh_path: String, name: String) -> Bool:
    """`anim.retarget_clip` of a BVH (e.g. the MoCap panel's export) onto the loaded rig."""
    if not studio.rig.loaded:
        studio.rig.status = "Load a mixamorig rig first"
        return False
    var model = studio.rig.model.copy()
    try:
        var rep = retarget_into(model, bvh_path, name, False)
        studio.rig.anim = rep.animation
        studio.rig.status = "Retargeted " + String(rep.frames) + " frames"
    except e:
        studio.rig.status = "Retarget failed: " + String(e)
        return False
    return _commit(studio, model^, "Rig: retarget " + name)


# ============================================================================
# Viewport overlay & input
# ============================================================================

def _proj(studio: FlintStudioState, p: Vec3, vp: RectF) -> Tuple[Float32, Float32, Float32, Bool]:
    return project_world_to_viewport(p, vp.x, vp.y, vp.w, vp.h, studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg)


def rig_gizmo_pivot(studio: FlintStudioState) -> Tuple[Bool, Vec3]:
    """Where the translate gizmo goes (the selected joint, or where it is being dragged)."""
    var j = studio.rig.selected_joint
    if not studio.rig.loaded or j < 0 or j >= len(studio.rig.joint_pos):
        return (False, Vec3())
    if studio.rig.dragging:
        return (True, studio.rig.drag_pos)
    return (True, studio.rig.joint_pos[j])


def _heat_rgba(w: Float32) -> UInt32:
    var t = max(Float32(0), min(Float32(1), w))
    if t < Float32(0.002):
        return pack_rgba8(46, 58, 120, 200)
    var r = max(Float32(0), min(Float32(1), Float32(4.0) * t - Float32(2.0)))
    var g = max(Float32(0), min(Float32(1), Float32(2.0) - abs(Float32(4.0) * t - Float32(2.0))))
    var b = max(Float32(0), min(Float32(1), Float32(2.0) - Float32(4.0) * t))
    return pack_rgba8(Int(r * 255), Int(g * 255), Int(b * 255), 235)


def emit_rig_viewport_overlay(mut studio: FlintStudioState, vp: RectF):
    """Mesh points (heatmap of the selected joint), bones, joint dots and the brush ring into
    `studio.ui_ctx.draw_list` (clipped to `vp`)."""
    if not studio.rig.loaded:
        return
    studio.ui_ctx.draw_list.push_clip(Int(vp.x), Int(vp.y), Int(vp.right()), Int(vp.bottom()))
    if studio.rig.show_mesh:
        var heat = studio.rig.show_heatmap and studio.rig.selected_joint >= 0
        for i in range(len(studio.rig.posed_ids)):
            var p = Vec3(studio.rig.posed[3 * i], studio.rig.posed[3 * i + 1], studio.rig.posed[3 * i + 2])
            var s = _proj(studio, p, vp)
            if not s[3]:
                continue
            var col = _heat_rgba(studio.rig.heat_weight(studio.rig.posed_ids[i])) if heat else pack_rgba8(170, 178, 190, 120)
            studio.ui_ctx.draw_list.add_circle(s[0], s[1], Float32(1.4), col)
    for j in range(len(studio.rig.joint_pos)):
        var p = studio.rig.skel.parents[j]
        if p < 0:
            continue
        var a = _proj(studio, studio.rig.joint_pos[p], vp)
        var b = _proj(studio, studio.rig.joint_pos[j], vp)
        if a[3] and b[3]:
            studio.ui_ctx.draw_list.add_line(a[0], a[1], b[0], b[1], Float32(2.0), pack_rgba8(255, 194, 74, 230))
    for j in range(len(studio.rig.joint_pos)):
        var s = _proj(studio, studio.rig.joint_pos[j], vp)
        if not s[3]:
            continue
        var sel = j == studio.rig.selected_joint
        studio.ui_ctx.draw_list.add_circle(s[0], s[1], Float32(5.0) if sel else Float32(3.2), pack_rgba8(255, 90, 54) if sel else pack_rgba8(242, 245, 250), Float32(1.0), pack_rgba8(10, 12, 16, 200))
    if studio.rig.dragging:
        var s = _proj(studio, studio.rig.drag_pos, vp)
        if s[3]:
            studio.ui_ctx.draw_list.add_circle(s[0], s[1], Float32(6.0), pack_rgba8(255, 213, 79, 160))
    if studio.rig.brush_mode != BRUSH_OFF and vp.contains(studio.ui_ctx.mouse_x, studio.ui_ctx.mouse_y):
        var hit = _brush_hit(studio, vp, studio.ui_ctx.mouse_x, studio.ui_ctx.mouse_y)
        if hit[0]:
            var c = _proj(studio, hit[1], vp)
            var e = _proj(studio, hit[1] + studio.cam_right * studio.rig.brush_radius, vp)
            if c[3] and e[3]:
                var r = sqrt((e[0] - c[0]) * (e[0] - c[0]) + (e[1] - c[1]) * (e[1] - c[1]))
                studio.ui_ctx.draw_list.add_circle(c[0], c[1], max(Float32(3.0), r), pack_rgba8(0, 0, 0, 0), Float32(1.5), pack_rgba8(255, 213, 79, 220))
    studio.ui_ctx.draw_list.pop_clip()


def _brush_hit(studio: FlintStudioState, vp: RectF, mx: Float32, my: Float32) -> Tuple[Bool, Vec3]:
    """The nearest overlay point under the cursor (within 14 px, front-most), in the rest pose."""
    var best = -1
    var best_z = Float32(1e30)
    for i in range(len(studio.rig.posed_ids)):
        var p = Vec3(studio.rig.posed[3 * i], studio.rig.posed[3 * i + 1], studio.rig.posed[3 * i + 2])
        var s = _proj(studio, p, vp)
        if not s[3]:
            continue
        var dx = s[0] - mx
        var dy = s[1] - my
        if dx * dx + dy * dy > 196:
            continue
        if s[2] < best_z:
            best_z = s[2]
            best = i
    if best < 0:
        return (False, Vec3())
    return (True, Vec3(studio.rig.posed[3 * best], studio.rig.posed[3 * best + 1], studio.rig.posed[3 * best + 2]))


def _pick_joint(studio: FlintStudioState, vp: RectF, mx: Float32, my: Float32) -> Int:
    var best = -1
    var bd = Float32(100.0)
    for j in range(len(studio.rig.joint_pos)):
        var s = _proj(studio, studio.rig.joint_pos[j], vp)
        if not s[3]:
            continue
        var d = (s[0] - mx) * (s[0] - mx) + (s[1] - my) * (s[1] - my)
        if d < bd:
            bd = d
            best = j
    return best


def handle_rig_viewport_input(mut studio: FlintStudioState, vp: RectF):
    """Joint picking, translate-gizmo drags (committed on release) and brush strokes."""
    if not studio.rig.loaded:
        return
    var mx = studio.ui_ctx.mouse_x
    var my = studio.ui_ctx.mouse_y
    var inside = vp.contains(mx, my)
    var ray = ViewportRay.from_screen(mx, my, vp.x, vp.y, vp.w, vp.h, studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg)
    # gizmo drag in progress
    if studio.rig.dragging:
        if studio.ui_ctx.mouse_down_l:
            var axis = Vec3(1, 0, 0) if studio.rig.drag_axis == GIZMO_AXIS_X else (Vec3(0, 1, 0) if studio.rig.drag_axis == GIZMO_AXIS_Y else Vec3(0, 0, 1))
            if studio.rig.drag_axis == GIZMO_AXIS_X or studio.rig.drag_axis == GIZMO_AXIS_Y or studio.rig.drag_axis == GIZMO_AXIS_Z:
                var r = ray_axis_closest_param(ray, studio.rig.drag_start, axis)
                if r[0]:
                    studio.rig.drag_pos = studio.rig.drag_start + axis * (r[1] - studio.rig.drag_t0)
            else:
                var n = Vec3(0, 0, 1) if studio.rig.drag_axis == GIZMO_PLANE_XY else (Vec3(0, 1, 0) if studio.rig.drag_axis == GIZMO_PLANE_XZ else Vec3(1, 0, 0))
                var h = ray_plane_hit(ray, studio.rig.drag_start, n)
                if h[0]:
                    studio.rig.drag_pos = h[1]
        else:
            studio.rig.dragging = False
            if (studio.rig.drag_pos - studio.rig.drag_start).length() > Float32(1e-5):
                # the gizmo moved the posed joint; apply the same offset to its rest position
                var j = studio.rig.selected_joint
                var target = studio.rig.skel.world[j] + (studio.rig.drag_pos - studio.rig.drag_start)
                _ = rig_panel_move_selected(studio, target)
        return
    # brush stroke
    if studio.rig.stroke_active:
        if studio.ui_ctx.mouse_down_l and inside:
            var hit = _brush_hit(studio, vp, mx, my)
            if hit[0] and (studio.ui_ctx.mouse_delta_x != 0 or studio.ui_ctx.mouse_delta_y != 0):
                try:
                    _ = rig_panel_brush_dab(studio, hit[1])
                except e:
                    studio.rig.status = "Brush failed: " + String(e)
        else:
            _ = rig_panel_end_stroke(studio)
        return
    if not (studio.ui_ctx.mouse_pressed_l and inside):
        return
    var piv = rig_gizmo_pivot(studio)
    if piv[0]:
        var h = pick_gizmo_handle(mx, my, piv[1], GIZMO_MODE_TRANSLATE, vp.x, vp.y, vp.w, vp.h, studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg)
        if h != GIZMO_AXIS_NONE:
            studio.rig.dragging = True
            studio.rig.drag_axis = h
            studio.rig.drag_start = piv[1]
            studio.rig.drag_pos = piv[1]
            var axis = Vec3(1, 0, 0) if h == GIZMO_AXIS_X else (Vec3(0, 1, 0) if h == GIZMO_AXIS_Y else Vec3(0, 0, 1))
            var r = ray_axis_closest_param(ray, piv[1], axis)
            studio.rig.drag_t0 = r[1] if r[0] else Float32(0)
            return
    if studio.rig.brush_mode != BRUSH_OFF and studio.rig.selected_joint >= 0:
        var hit = _brush_hit(studio, vp, mx, my)
        if hit[0]:
            try:
                _ = rig_panel_brush_dab(studio, hit[1])
            except e:
                studio.rig.status = "Brush failed: " + String(e)
            return
    var j = _pick_joint(studio, vp, mx, my)
    if j >= 0:
        studio.rig.selected_joint = j
        studio.rig.edit_pos = studio.rig.skel.world[j]


# ============================================================================
# Dock panel
# ============================================================================

def draw_rig_panel(mut studio: FlintStudioState, rect: RectF, dt: Float32):
    """The "Rig" dock panel body (call between `begin_dock_panel` / `end_dock_panel`)."""
    var w = max(Float32(160.0), rect.w - Float32(16.0))
    studio.ui_ctx.label("RIG  " + studio.rig.status, studio.ui_ctx.theme.accent)
    _ = studio.ui_ctx.text_input("rig_path", studio.rig.path_input, w - 60, "rig.glb")
    if studio.ui_ctx.button("rig_load", "Load GLB", 90.0, 22.0):
        var p = studio.rig.path_input
        _ = rig_panel_open(studio, p)
    if not studio.rig.loaded:
        studio.ui_ctx.label("Load a skinned GLB (anim.auto_rig makes one)", studio.ui_ctx.theme.text_muted)
        return
    studio.ui_ctx.label("Undo stack " + String(len(studio.undo_stack)) + " | revision " + String(studio.rig_revision), studio.ui_ctx.theme.text_muted)

    if studio.ui_ctx.tree_node("rig_joints", "Joints (" + String(studio.rig.skel.count()) + ")", default_open=True):
        studio.ui_ctx.begin_scroll_view("rig_joint_scroll", 0.0, Float32(150.0))
        for j in range(studio.rig.skel.count()):
            var mark = "* " if j == studio.rig.selected_joint else "  "
            if studio.ui_ctx.button("rig_j_" + String(j), mark + studio.rig.skel.names[j], w - 24, 18.0):
                studio.rig.selected_joint = j
                studio.rig.edit_pos = studio.rig.skel.world[j]
        studio.ui_ctx.end_scroll_view()
        studio.ui_ctx.tree_pop()

    var j = studio.rig.selected_joint
    if j >= 0 and j < studio.rig.skel.count():
        studio.ui_ctx.label("Joint " + studio.rig.skel.names[j], studio.ui_ctx.theme.accent)
        _ = studio.ui_ctx.drag_float3("rig_jpos", "Rest", studio.rig.edit_pos, speed=0.002, w=w)
        if studio.ui_ctx.button("rig_apply_pos", "Apply position", 120.0, 22.0):
            var target = studio.rig.edit_pos
            _ = rig_panel_move_selected(studio, target)
    _ = studio.ui_ctx.checkbox("rig_keep", "Keep children in place", studio.rig.keep_children)
    _ = studio.ui_ctx.checkbox("rig_mesh", "Show mesh", studio.rig.show_mesh)
    _ = studio.ui_ctx.checkbox("rig_heat", "Weight heatmap", studio.rig.show_heatmap)

    if studio.ui_ctx.tree_node("rig_weights", "Weight brush", default_open=True):
        studio.ui_ctx.begin_box("rig_brush_row", FlexStyle.row(gap=4.0, pad=0.0))
        var names = [String("Off"), String("Add"), String("Sub"), String("Smooth")]
        for m in range(4):
            if studio.ui_ctx.button("rig_brush_" + String(m), ("* " if studio.rig.brush_mode == m else "") + names[m], 58.0, 20.0):
                studio.rig.brush_mode = m
        studio.ui_ctx.end_box()
        _ = studio.ui_ctx.slider_float("rig_brush_r", "Radius", studio.rig.brush_radius, Float32(0.005), Float32(0.5), w=w - 10)
        _ = studio.ui_ctx.slider_float("rig_brush_s", "Strength", studio.rig.brush_strength, Float32(0.01), Float32(1.0), w=w - 10)
        studio.ui_ctx.begin_box("rig_wops_row", FlexStyle.row(gap=4.0, pad=0.0))
        if studio.ui_ctx.button("rig_smooth", "Smooth joint", 96.0, 20.0):
            _ = rig_panel_weight_op(studio, WEIGHT_OP_SMOOTH, "smooth")
        if studio.ui_ctx.button("rig_mirror", "Mirror L>R", 86.0, 20.0):
            _ = rig_panel_weight_op(studio, WEIGHT_OP_MIRROR, "mirror")
        if studio.ui_ctx.button("rig_norm", "Normalize", 80.0, 20.0):
            _ = rig_panel_weight_op(studio, WEIGHT_OP_NORMALIZE, "normalize")
        studio.ui_ctx.end_box()
        studio.ui_ctx.tree_pop()

    if studio.ui_ctx.tree_node("rig_clip", "Clip transport", default_open=True):
        var n_anim = len(studio.rig.model.animations)
        if n_anim == 0:
            studio.ui_ctx.label("No clips (anim.retarget_clip adds one)", studio.ui_ctx.theme.text_muted)
        else:
            var a = max(0, min(n_anim - 1, studio.rig.anim))
            studio.rig.anim = a
            var dur = studio.rig.model.animations[a].duration
            studio.ui_ctx.begin_box("rig_clip_row", FlexStyle.row(gap=4.0, pad=0.0))
            if studio.ui_ctx.button("rig_clip_prev", "<", 24.0, 20.0):
                studio.rig.anim = (a + n_anim - 1) % n_anim
                studio.rig.time = 0
            if studio.ui_ctx.button("rig_play", "Pause" if studio.rig.playing else "Play", 56.0, 20.0):
                studio.rig.playing = not studio.rig.playing
            if studio.ui_ctx.button("rig_clip_next", ">", 24.0, 20.0):
                studio.rig.anim = (a + 1) % n_anim
                studio.rig.time = 0
            studio.ui_ctx.end_box()
            studio.ui_ctx.label(studio.rig.model.animations[a].name + "  frame " + String(nearest_frame(studio.rig.time)) + " / " + String(last_frame(dur)), studio.ui_ctx.theme.text_muted)
            var t = studio.rig.time
            if studio.ui_ctx.slider_float("rig_scrub", "Time", t, Float32(0.0), max(Float32(0.01), dur), w=w - 10):
                studio.rig.time = t
                studio.rig.playing = False
                studio.rig.refresh_pose()
            if studio.rig.playing and dur > 0:
                studio.rig.time += dt
                if studio.rig.time > dur:
                    studio.rig.time -= dur
                studio.rig.refresh_pose()
        studio.ui_ctx.tree_pop()

    if studio.ui_ctx.tree_node("rig_sockets", "Sockets & props", default_open=False):
        studio.ui_ctx.label(studio.rig.sockets_json if studio.rig.sockets_json.byte_length() < 160 else String(studio.rig.sockets_json[byte = 0:157]) + "...", studio.ui_ctx.theme.text_muted)
        _ = studio.ui_ctx.text_input("rig_prop", studio.rig.prop_input, w, "prop.glb")
        _ = studio.ui_ctx.text_input("rig_socket", studio.rig.socket_input, w, "socket name")
        var bone = studio.rig.skel.names[j] if j >= 0 and j < studio.rig.skel.count() else String("(select a joint)")
        if studio.ui_ctx.button("rig_attach", "Attach prop GLB to " + bone, w, 22.0):
            var prop_path = studio.rig.prop_input
            var socket = studio.rig.socket_input
            _ = rig_panel_attach_prop(studio, prop_path, socket)
        studio.ui_ctx.tree_pop()
