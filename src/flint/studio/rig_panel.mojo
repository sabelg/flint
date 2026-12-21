"""Flint Studio Rig panel (`flint.studio.rig_panel`): skinned mesh + skeleton overlay, joint picking,
move / rotate gizmos, weight heatmap and brush, clip transport, sockets / props.

The panel edits one GLB (`RigPanelState.path`). Every edit runs the same `flint.studio.rig_ops`
function the `anim.*` MCP tools run and is committed with `rig_commit`, a `TX_FILE_EDIT` on the
Studio undo stack: Ctrl+Z / `studio.undo_redo` undo agent and panel edits in one history, and
`FlintStudioState.rig_revision` tells the panel to reload after an agent edit, an undo or a redo.

  - Viewport: the textured mesh skinned on the GPU in the current pose (`flint.studio.rig_viewport`,
    drawn by the Studio renderer; mesh points when it is not available), with the selected joint's
    weights as heatmap points, bones, joint dots and the selected joint's axes on top. Click a
    joint to select it; drag the move gizmo (W) or the rotate rings (E) to move / turn it in the
    rest pose (`anim.move_joint` / `anim.rotate_joint`, committed on release, children kept or
    carried per the toggle, inverse binds rebuilt); with a brush mode on, drag over the mesh to
    add, subtract or smooth the selected joint's weights (one undo step per stroke).
  - Panel: GLB path + Load, joint list, Move / Rotate gizmo mode, numeric joint position and
    rotation (degrees about world X / Y / Z), heatmap / mesh / keep-children / isolate toggles,
    brush mode / radius / strength, smooth / mirror / normalize buttons, clip transport (play /
    pause / scrub, frames at `motion_tools.nearest_frame`), sockets list and "Attach prop GLB to
    <joint>".
"""
from std.math import abs, cos, max, min, sin, sqrt
from flint.assets.model import NativeModel
from flint.core.math import Quat, Vec3
from flint.studio.gizmo import (
    GIZMO_AXIS_NONE,
    GIZMO_AXIS_X,
    GIZMO_AXIS_Y,
    GIZMO_AXIS_Z,
    GIZMO_MODE_ROTATE,
    GIZMO_MODE_TRANSLATE,
    GIZMO_PLANE_XY,
    GIZMO_PLANE_XZ,
    GIZMO_PLANE_YZ,
    ViewportRay,
    gizmo_rotation_delta_rad,
    gizmo_world_scale,
    pick_gizmo_handle,
    project_world_to_viewport,
    project_world_to_viewport_ortho,
    ray_axis_closest_param,
    ray_plane_hit,
    snap_angle_deg,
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
    joint_world_rotation,
    list_sockets_json,
    mat4_rotation,
    move_joint,
    posed_vertices,
    reset_to_rest,
    retarget_into,
    rig_commit,
    rig_load,
    rig_skeleton,
    rig_skin_index,
    rotate_joint,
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
    var drag_ray0: ViewportRay      # rotate drags: the ray at the press
    var drag_angle: Float32         # rotate drags: radians about the picked world axis
    var gizmo_mode: Int             # GIZMO_MODE_TRANSLATE or GIZMO_MODE_ROTATE
    var seen_studio_gizmo: Int      # Studio's W / E / R mode last frame (hotkeys switch the rig gizmo)
    var edit_pos: Vec3
    var edit_rot_deg: Vec3          # numeric rotation: degrees about world X, then Y, then Z
    var weights_serial: Int         # bumped whenever skin weights may have changed (GPU re-upload)
    var gpu_mesh: Bool              # the renderer drew the skinned mesh this frame
    var isolate: Bool               # hide the scene entities while rigging
    var light_gain: Float32         # viewport key / fill lights on the rig (0: scene lighting only)
    var status: String
    var posed: List[Float32]        # sampled overlay points (x, y, z)
    var posed_ids: List[Int]        # (mesh << 32) | vertex of each overlay point
    var joint_pos: List[Vec3]       # current-pose joint positions
    var joint_rot: List[Quat]       # current-pose joint world rotations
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
        self.drag_ray0 = ViewportRay()
        self.drag_angle = 0
        self.gizmo_mode = GIZMO_MODE_TRANSLATE
        self.seen_studio_gizmo = GIZMO_MODE_TRANSLATE
        self.edit_pos = Vec3()
        self.edit_rot_deg = Vec3()
        self.weights_serial = 0
        self.gpu_mesh = False
        self.isolate = True
        self.light_gain = Float32(2.0)
        self.status = String("No rig loaded")
        self.posed = List[Float32]()
        self.posed_ids = List[Int]()
        self.joint_pos = List[Vec3]()
        self.joint_rot = List[Quat]()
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
        self.joint_rot = List[Quat]()
        for j in range(self.skel.count()):
            var n = self.skel.nodes[j]
            self.joint_pos.append(Vec3(g[n].values[12], g[n].values[13], g[n].values[14]) if n >= 0 and n < len(g) else Vec3())
            self.joint_rot.append(mat4_rotation(g[n]) if n >= 0 and n < len(g) else Quat())
        if self.selected_joint >= 0 and self.selected_joint < len(self.joint_pos) and not self.dragging:
            self.edit_pos = self.skel.world[self.selected_joint]

    def reload(mut self, revision: Int) raises:
        self.model = rig_load(self.path)
        self.skel = rig_skeleton(self.model)
        self.loaded = True
        self.revision = revision
        self.weights_serial += 1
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

def rig_frame_camera(mut studio: FlintStudioState):
    """Points the Studio camera at the rig from the front (+Z, glTF forward), framing its bounds."""
    if len(studio.rig.posed) < 3:
        return
    var lo = Vec3(Float32(1e30), Float32(1e30), Float32(1e30))
    var hi = Vec3(Float32(-1e30), Float32(-1e30), Float32(-1e30))
    for i in range(len(studio.rig.posed) // 3):
        var p = Vec3(studio.rig.posed[3 * i], studio.rig.posed[3 * i + 1], studio.rig.posed[3 * i + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var c = (lo + hi) * Float32(0.5)
    var r = max(Float32(0.2), (hi - lo).length() * Float32(0.5))
    var half_fov = studio.fov_y_deg * Float32(0.5) * Float32(0.017453292519943295)
    var dist = r / max(Float32(0.05), sin(half_fov)) * Float32(1.05)
    var dir = Vec3(Float32(0.42), Float32(0.18), Float32(1.0)).normalized()
    studio.look_at(c + dir * dist, c)


def rig_panel_open(mut studio: FlintStudioState, path: String) -> Bool:
    """Loads a skinned GLB into the panel and frames the camera on it."""
    studio.rig.path = path
    studio.rig.path_input = path
    try:
        studio.rig.reload(studio.rig_revision)
        rig_frame_camera(studio)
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


def rig_panel_rotate_selected(mut studio: FlintStudioState, delta_world: Quat) -> Bool:
    """`anim.rotate_joint` for the selected joint. `delta_world` is a world-space rotation in the
    pose shown (rest pose, or the clip frame being scrubbed); it is carried into the rest pose
    through the joint's own frame (`L = Rp^-1 * delta * Rp`, rest delta `Rr * L * Rr^-1`)."""
    var j = studio.rig.selected_joint
    if not studio.rig.loaded or j < 0 or j >= studio.rig.skel.count():
        return False
    var model = studio.rig.model.copy()
    try:
        var name = studio.rig.skel.names[j]
        var rest_rot = joint_world_rotation(model, name)
        var d = delta_world.normalized()
        if j < len(studio.rig.joint_rot):
            var rp = studio.rig.joint_rot[j]
            var l = rp.inverse().multiply(d).multiply(rp)
            d = rest_rot.multiply(l).multiply(rest_rot.inverse()).normalized()
        _ = rotate_joint(model, name, d, studio.rig.keep_children)
    except e:
        studio.rig.status = "Rotate failed: " + String(e)
        return False
    return _commit(studio, model^, "Rig: rotate " + studio.rig.skel.names[j])


def world_euler_deg_quat(deg: Vec3) -> Quat:
    """Degrees about world X, then Y, then Z (`Rz * Ry * Rx`)."""
    var k = Float32(0.017453292519943295)
    var qx = Quat.from_axis_angle(Vec3(1, 0, 0), deg.x * k)
    var qy = Quat.from_axis_angle(Vec3(0, 1, 0), deg.y * k)
    var qz = Quat.from_axis_angle(Vec3(0, 0, 1), deg.z * k)
    return qz.multiply(qy).multiply(qx).normalized()


def rig_drag_rotation(studio: FlintStudioState) -> Quat:
    """The rotate gizmo's rotation while it is being dragged (identity otherwise)."""
    if not studio.rig.dragging or studio.rig.gizmo_mode != GIZMO_MODE_ROTATE:
        return Quat()
    return Quat.from_axis_angle(_axis_of(studio.rig.drag_axis), studio.rig.drag_angle)


def _axis_of(handle: Int) -> Vec3:
    return Vec3(1, 0, 0) if handle == GIZMO_AXIS_X else (Vec3(0, 1, 0) if handle == GIZMO_AXIS_Y else Vec3(0, 0, 1))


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
    studio.rig.weights_serial += 1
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
    if studio.cam_ortho:
        return project_world_to_viewport_ortho(
            p,
            vp.x,
            vp.y,
            vp.w,
            vp.h,
            studio.cam_pos,
            studio.cam_fwd,
            studio.cam_right,
            studio.cam_up,
            studio.cam_ortho_half_height,
        )
    return project_world_to_viewport(p, vp.x, vp.y, vp.w, vp.h, studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg)


def rig_gizmo_pivot(studio: FlintStudioState) -> Tuple[Bool, Vec3]:
    """Where the gizmo goes (the selected joint, or where the move gizmo is being dragged)."""
    var j = studio.rig.selected_joint
    if not studio.rig.loaded or j < 0 or j >= len(studio.rig.joint_pos):
        return (False, Vec3())
    if studio.rig.dragging and studio.rig.gizmo_mode == GIZMO_MODE_TRANSLATE:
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


def _in_subtree(studio: FlintStudioState, j: Int, root: Int) -> Bool:
    var cur = j
    var iteration_guard = 0
    while cur >= 0 and iteration_guard < 512:
        if cur == root:
            return True
        cur = studio.rig.skel.parents[cur]
        iteration_guard += 1
    return False


def _display_pos(studio: FlintStudioState, j: Int, drot: Quat, rotating: Bool) -> Vec3:
    """Joint `j` as drawn: during a rotate drag with children carried, the selected joint's
    subtree swings about it (the preview of what the release commits)."""
    var sel = studio.rig.selected_joint
    if rotating and not studio.rig.keep_children and sel >= 0 and j != sel and _in_subtree(studio, j, sel):
        var piv = studio.rig.joint_pos[sel]
        return piv + drot.rotate(studio.rig.joint_pos[j] - piv)
    return studio.rig.joint_pos[j]


def emit_rig_viewport_overlay(mut studio: FlintStudioState, vp: RectF):
    """On top of the shaded mesh, into `studio.ui_ctx.draw_list` (clipped to `vp`): the selected
    joint's weights as heatmap points (only weighted vertices while the GPU mesh is drawn; every
    sampled vertex, grey without a selection, when it is not), bones, joint dots, the selected
    joint's local axes (turning live during a rotate drag, its subtree swinging when children are
    carried) and the brush ring."""
    if not studio.rig.loaded:
        return
    studio.ui_ctx.draw_list.push_clip(Int(vp.x), Int(vp.y), Int(vp.right()), Int(vp.bottom()))
    var heat = studio.rig.show_heatmap and studio.rig.selected_joint >= 0
    if studio.rig.show_mesh and (heat or not studio.rig.gpu_mesh):
        for i in range(len(studio.rig.posed_ids)):
            var col = pack_rgba8(170, 178, 190, 120)
            if heat:
                var w = studio.rig.heat_weight(studio.rig.posed_ids[i])
                if studio.rig.gpu_mesh and w < Float32(0.002):
                    continue
                col = _heat_rgba(w)
            var p = Vec3(studio.rig.posed[3 * i], studio.rig.posed[3 * i + 1], studio.rig.posed[3 * i + 2])
            var s = _proj(studio, p, vp)
            if not s[3]:
                continue
            studio.ui_ctx.draw_list.add_circle(s[0], s[1], Float32(1.9) if studio.rig.gpu_mesh else Float32(1.4), col)
    var rotating = studio.rig.dragging and studio.rig.gizmo_mode == GIZMO_MODE_ROTATE
    var drot = rig_drag_rotation(studio)
    for j in range(len(studio.rig.joint_pos)):
        var p = studio.rig.skel.parents[j]
        if p < 0:
            continue
        var a = _proj(studio, _display_pos(studio, p, drot, rotating), vp)
        var b = _proj(studio, _display_pos(studio, j, drot, rotating), vp)
        if a[3] and b[3]:
            studio.ui_ctx.draw_list.add_line(a[0], a[1], b[0], b[1], Float32(2.0), pack_rgba8(255, 194, 74, 230))
    for j in range(len(studio.rig.joint_pos)):
        var s = _proj(studio, _display_pos(studio, j, drot, rotating), vp)
        if not s[3]:
            continue
        var sel = j == studio.rig.selected_joint
        studio.ui_ctx.draw_list.add_circle(s[0], s[1], Float32(5.0) if sel else Float32(3.2), pack_rgba8(255, 90, 54) if sel else pack_rgba8(242, 245, 250), Float32(1.0), pack_rgba8(10, 12, 16, 200))
    var sj = studio.rig.selected_joint
    if sj >= 0 and sj < len(studio.rig.joint_rot):
        var piv = studio.rig.joint_pos[sj]
        var rot = drot.multiply(studio.rig.joint_rot[sj]) if rotating else studio.rig.joint_rot[sj]
        var len_w = gizmo_world_scale(piv, studio.cam_pos, studio.cam_fwd, studio.fov_y_deg, Int(vp.h)) * Float32(0.45)
        var c = _proj(studio, piv, vp)
        var axes = [Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1)]
        var cols = [pack_rgba8(255, 96, 96, 235), pack_rgba8(96, 235, 120, 235), pack_rgba8(110, 160, 255, 235)]
        for k in range(3):
            var e = _proj(studio, piv + rot.rotate(axes[k]) * len_w, vp)
            if c[3] and e[3]:
                studio.ui_ctx.draw_list.add_line(c[0], c[1], e[0], e[1], Float32(2.5), cols[k])
    if studio.rig.dragging and not rotating:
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
    """Joint picking, move / rotate gizmo drags (committed on release, one undo step each) and
    brush strokes. Studio's W / E hotkeys switch the rig gizmo between move and rotate."""
    if not studio.rig.loaded:
        return
    if studio.gizmo_mode != studio.rig.seen_studio_gizmo:
        studio.rig.seen_studio_gizmo = studio.gizmo_mode
        if not studio.rig.dragging:
            studio.rig.gizmo_mode = GIZMO_MODE_ROTATE if studio.gizmo_mode == GIZMO_MODE_ROTATE else GIZMO_MODE_TRANSLATE
    var mx = studio.ui_ctx.mouse_x
    var my = studio.ui_ctx.mouse_y
    var inside = vp.contains(mx, my)
    var ray = ViewportRay.from_screen(mx, my, vp.x, vp.y, vp.w, vp.h, studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg)
    # gizmo drag in progress
    if studio.rig.dragging:
        var rotating = studio.rig.gizmo_mode == GIZMO_MODE_ROTATE
        if studio.ui_ctx.mouse_down_l:
            if rotating:
                var wscale = gizmo_world_scale(studio.rig.drag_start, studio.cam_pos, studio.cam_fwd, studio.fov_y_deg, Int(vp.h))
                var ang = gizmo_rotation_delta_rad(studio.rig.drag_ray0, ray, studio.rig.drag_start, _axis_of(studio.rig.drag_axis), studio.cam_fwd, wscale)
                if studio.snap_enabled:
                    ang = snap_angle_deg(ang, studio.angle_snap_deg)
                studio.rig.drag_angle = ang
                var axis_name = "X" if studio.rig.drag_axis == GIZMO_AXIS_X else ("Y" if studio.rig.drag_axis == GIZMO_AXIS_Y else "Z")
                studio.rig.status = "Rotate " + studio.rig.skel.names[studio.rig.selected_joint] + " about " + axis_name + ": " + String(Float64(Int(ang * Float32(57.29578) * 10)) / 10.0) + " deg"
                return
            var axis = _axis_of(studio.rig.drag_axis)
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
            if rotating:
                var dq = rig_drag_rotation(studio)
                var ang = studio.rig.drag_angle
                studio.rig.dragging = False
                studio.rig.drag_angle = 0
                if abs(ang) > Float32(1e-4):
                    _ = rig_panel_rotate_selected(studio, dq)
                return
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
        var h = pick_gizmo_handle(mx, my, piv[1], studio.rig.gizmo_mode, vp.x, vp.y, vp.w, vp.h, studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg)
        if h != GIZMO_AXIS_NONE:
            studio.rig.dragging = True
            studio.rig.drag_axis = h
            studio.rig.drag_start = piv[1]
            studio.rig.drag_pos = piv[1]
            studio.rig.drag_ray0 = ray
            studio.rig.drag_angle = 0
            var r = ray_axis_closest_param(ray, piv[1], _axis_of(h))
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

    studio.ui_ctx.begin_box("rig_gizmo_row", FlexStyle.row(gap=4.0, pad=0.0))
    if studio.ui_ctx.button("rig_mode_move", ("* " if studio.rig.gizmo_mode == GIZMO_MODE_TRANSLATE else "") + "Move (W)", 86.0, 20.0):
        studio.rig.gizmo_mode = GIZMO_MODE_TRANSLATE
    if studio.ui_ctx.button("rig_mode_rot", ("* " if studio.rig.gizmo_mode == GIZMO_MODE_ROTATE else "") + "Rotate (E)", 92.0, 20.0):
        studio.rig.gizmo_mode = GIZMO_MODE_ROTATE
    studio.ui_ctx.end_box()
    var j = studio.rig.selected_joint
    if j >= 0 and j < studio.rig.skel.count():
        studio.ui_ctx.label("Joint " + studio.rig.skel.names[j], studio.ui_ctx.theme.accent)
        _ = studio.ui_ctx.drag_float3("rig_jpos", "Rest", studio.rig.edit_pos, speed=0.002, w=w)
        if studio.ui_ctx.button("rig_apply_pos", "Apply position", 120.0, 22.0):
            var target = studio.rig.edit_pos
            _ = rig_panel_move_selected(studio, target)
        _ = studio.ui_ctx.drag_float3("rig_jrot", "Turn deg", studio.rig.edit_rot_deg, speed=0.5, w=w)
        if studio.ui_ctx.button("rig_apply_rot", "Apply rotation", 120.0, 22.0):
            var dq = world_euler_deg_quat(studio.rig.edit_rot_deg)
            if rig_panel_rotate_selected(studio, dq):
                studio.rig.edit_rot_deg = Vec3()
    _ = studio.ui_ctx.checkbox("rig_keep", "Keep children in place", studio.rig.keep_children)
    _ = studio.ui_ctx.checkbox("rig_mesh", "Show mesh", studio.rig.show_mesh)
    _ = studio.ui_ctx.checkbox("rig_heat", "Weight heatmap", studio.rig.show_heatmap)
    _ = studio.ui_ctx.checkbox("rig_isolate", "Hide scene while rigging", studio.rig.isolate)
    _ = studio.ui_ctx.slider_float("rig_light", "Rig light", studio.rig.light_gain, Float32(0.0), Float32(4.0), w=w - 10)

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
