"""MCP v2 `anim.*` rigging tools + Studio Rig / MoCap panels (`tests/test_flint_v5_mcp_anim.mojo`).

Builds a small skinned GLB in-test (the 52 `mixamorig:` joints, a body / arm / leg tube mesh with
blended weights), a prop GLB and a Mixamo-named BVH, then drives every `anim.*` tool through
`McpServerV2.handle_jsonrpc`: inspect_rig, move_joint (inverse binds rebuilt, mesh unchanged at
rest), rotate_joint (axis / quaternion / local rotation, children kept or carried, mesh unchanged at
rest, clips unchanged when children are kept), edit_weights (all six ops and the selections), retarget_clip (keep / in place),
preview_clip (PNG frames + sheet, a dark mesh auto-exposed to a readable grey), attach_prop + list_sockets, the shared undo stack
(`studio.undo_redo` restores the GLB bytes) and sandbox rejection. `anim.auto_rig` (sync and
async) runs when $MIA_DIR or ~/flint-models/mia-v1 holds the Make-It-Animatable graphs.
Then a headless Studio frame with the Rig and MoCap tabs active: overlay, joint pick, move and
rotate gizmo drags (one undo step each, Ctrl+Z restores), brush stroke (one undo step), and a MoCap
demo take retargeted onto the rig. Last, the GPU viewport (`flint.studio.rig_viewport`): the rig's
skinned mesh drawn by the AAA renderer, following the clip pose and weight edits (skipped without
a Vulkan device).
"""
from std.collections import Dict
from std.ffi import external_call
from std.math import abs, acos, cos, sin, sqrt
from flint.studio.gizmo import project_world_to_viewport
from flint.assets.glb_writer import encode_native_glb
from flint.assets.json import parse_json
from flint.assets.model import NativeMesh, NativeModel, NativeNode, NativeSkin
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.transform import Mat4
from flint.devtools.mcp_v2 import McpServerV2
from flint.ml.make_it_animatable import mia_joint_names, mia_parents
from flint.platform.input import InputState
from flint.assets.image import write_png
from flint.platform.os import env_value, file_size, make_dirs, read_bytes, remove_file, write_bytes
from flint.render.font import SdfFont
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.studio.gizmo import GIZMO_AXIS_X, GIZMO_MODE_ROTATE, gizmo_world_scale
from flint.studio.rig_ops import (
    PreviewCamera,
    joint_world_rotation,
    mat4_inverse,
    posed_vertices,
    preview_background,
    render_rig_frame,
    reset_to_rest,
    rig_load,
    rig_skeleton,
)
from flint.studio.rig_panel import (
    BRUSH_ADD,
    rig_panel_brush_dab,
    rig_panel_end_stroke,
    rig_panel_move_selected,
    rig_panel_open,
    rig_panel_retarget,
    rig_panel_rotate_selected,
)
from flint.studio.rig_viewport import RigGpuView, rig_viewport_submit
from flint.studio.motion_tools import last_frame, nearest_frame
from flint.studio.studio_app import FlintStudioState, emit_studio_ui_draw_list
from flint.ui.draw_list import UiDrawList

comptime SCRATCH = "build/test_mcp_anim"


# ============================================================================
# Synthetic assets
# ============================================================================

def _offset(name: String) -> Vec3:
    var side = Float32(1.0) if name.startswith("Left") else Float32(-1.0)
    if name == "Hips":
        return Vec3(0.0, 0.95, 0.0)
    if name.startswith("Spine") or name == "Neck":
        return Vec3(0.0, 0.12, 0.0)
    if name == "Head":
        return Vec3(0.0, 0.1, 0.0)
    if name.endswith("Shoulder"):
        return Vec3(side * 0.06, 0.08, 0.0)
    if name.endswith("ForeArm") or (name.endswith("Arm") and not name.endswith("ForeArm")):
        return Vec3(side * (Float32(0.12) if name.endswith("Arm") and not name.endswith("ForeArm") else Float32(0.25)), 0.0, 0.0)
    if name.endswith("Hand"):
        return Vec3(side * 0.25, 0.0, 0.0)
    if name.find("Hand").or_else(-1) >= 0:
        return Vec3(side * 0.03, 0.0, 0.0)
    if name.endswith("UpLeg"):
        return Vec3(side * 0.1, -0.05, 0.0)
    if name.endswith("Leg"):
        return Vec3(0.0, -0.42, 0.0)
    if name.endswith("Foot"):
        return Vec3(0.0, -0.4, 0.0)
    if name.endswith("ToeBase"):
        return Vec3(0.0, -0.06, 0.12)
    return Vec3()


def _tube(mut mesh: NativeMesh, a: Vec3, b: Vec3, radius: Float32, ja: Int, jb: Int, rings: Int = 8, sides: Int = 10):
    """A capped-less tube from a to b; weights blend ja -> jb along it."""
    var axis = (b - a).normalized()
    var up = Vec3(0, 1, 0) if abs(axis.y) < 0.9 else Vec3(1, 0, 0)
    var u = axis.cross(up).normalized()
    var v = axis.cross(u).normalized()
    var base = mesh.vertex_count()
    for r in range(rings + 1):
        var t = Float32(r) / Float32(rings)
        var c = a + (b - a) * t
        for s in range(sides):
            var ang = Float32(6.2831853) * Float32(s) / Float32(sides)
            var n = u * cos(ang) + v * sin(ang)
            var p = c + n * radius
            mesh.positions.append(p.x)
            mesh.positions.append(p.y)
            mesh.positions.append(p.z)
            mesh.normals.append(n.x)
            mesh.normals.append(n.y)
            mesh.normals.append(n.z)
            var wb = max(Float32(0), min(Float32(1), (t - Float32(0.6)) / Float32(0.4)))
            mesh.joints.append(UInt16(ja))
            mesh.joints.append(UInt16(jb))
            mesh.joints.append(0)
            mesh.joints.append(0)
            mesh.weights.append(1 - wb)
            mesh.weights.append(wb)
            mesh.weights.append(0)
            mesh.weights.append(0)
    for r in range(rings):
        for s in range(sides):
            var i0 = base + r * sides + s
            var i1 = base + r * sides + (s + 1) % sides
            var i2 = i0 + sides
            var i3 = i1 + sides
            mesh.indices.append(i0)
            mesh.indices.append(i2)
            mesh.indices.append(i1)
            mesh.indices.append(i1)
            mesh.indices.append(i2)
            mesh.indices.append(i3)


def build_rig() raises -> NativeModel:
    var names = mia_joint_names()
    var par = mia_parents()
    var model = NativeModel()
    var world = List[Vec3]()
    for j in range(len(names)):
        var o = _offset(names[j])
        world.append(o if par[j] < 0 else world[par[j]] + o)
    var mesh = NativeMesh()
    mesh.base_color = 0xFFB08F6A
    var idx = Dict[String, Int]()
    for j in range(len(names)):
        idx[names[j]] = j
    var chains = [
        ("Hips", "Spine"), ("Spine", "Spine1"), ("Spine1", "Spine2"), ("Spine2", "Neck"), ("Neck", "Head"),
        ("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"), ("RightArm", "RightForeArm"), ("RightForeArm", "RightHand"),
        ("LeftUpLeg", "LeftLeg"), ("LeftLeg", "LeftFoot"), ("RightUpLeg", "RightLeg"), ("RightLeg", "RightFoot"),
        ("LeftFoot", "LeftToeBase"), ("RightFoot", "RightToeBase"),
    ]
    for c in chains:
        var ja = idx[c[0]]
        var jb = idx[c[1]]
        var r = Float32(0.13) if c[0].startswith("Spine") or c[0] == "Hips" else Float32(0.05)
        _tube(mesh, world[ja], world[jb], r, ja, jb)
    mesh.skin = 0
    model.meshes.append(mesh^)
    var mn = NativeNode()
    mn.name = "Body"
    mn.mesh = 0
    mn.mesh_indices.append(0)
    model.nodes.append(mn^)
    model.roots.append(0)
    var skin = NativeSkin()
    for j in range(len(names)):
        var node = NativeNode()
        node.name = "mixamorig:" + names[j]
        node.translation = world[j] if par[j] < 0 else world[j] - world[par[j]]
        node.base_translation = node.translation
        model.nodes.append(node^)
        skin.joints.append(1 + j)
        var ib = Mat4()
        ib.values[12] = -world[j].x
        ib.values[13] = -world[j].y
        ib.values[14] = -world[j].z
        for k in range(16):
            skin.inverse_bind.append(ib.values[k])
    for j in range(len(names)):
        if par[j] >= 0:
            model.nodes[1 + par[j]].children.append(1 + j)
        else:
            model.roots.append(1 + j)
    model.skins.append(skin^)
    model.max_influences = 4
    return model^


def build_prop() -> NativeModel:
    var model = NativeModel()
    var mesh = NativeMesh()
    mesh.base_color = 0xFFC0C8D0
    var c = [Vec3(-0.01, -0.01, 0), Vec3(0.01, -0.01, 0), Vec3(0.01, 0.01, 0), Vec3(-0.01, 0.01, 0),
             Vec3(-0.01, -0.01, 0.6), Vec3(0.01, -0.01, 0.6), Vec3(0.01, 0.01, 0.6), Vec3(-0.01, 0.01, 0.6)]
    for p in c:
        mesh.positions.append(p.x)
        mesh.positions.append(p.y)
        mesh.positions.append(p.z)
        mesh.normals.append(0)
        mesh.normals.append(1)
        mesh.normals.append(0)
    for i in [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]:
        mesh.indices.append(i)
    model.meshes.append(mesh^)
    var n = NativeNode()
    n.name = "Blade"
    n.mesh = 0
    n.mesh_indices.append(0)
    model.nodes.append(n^)
    model.roots.append(0)
    return model^


def write_bvh(path: String) -> Bool:
    """A 24-frame Mixamo-named BVH (T-pose reference): the hips walk forward 0.6 m, legs swing."""
    var s = String("HIERARCHY\nROOT Hips\n{\n OFFSET 0 95 0\n CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n")
    s += " JOINT LeftUpLeg\n {\n  OFFSET 10 -5 0\n  CHANNELS 3 Zrotation Xrotation Yrotation\n  JOINT LeftLeg\n  {\n   OFFSET 0 -42 0\n   CHANNELS 3 Zrotation Xrotation Yrotation\n   End Site\n   {\n    OFFSET 0 -40 0\n   }\n  }\n }\n"
    s += " JOINT RightUpLeg\n {\n  OFFSET -10 -5 0\n  CHANNELS 3 Zrotation Xrotation Yrotation\n  JOINT RightLeg\n  {\n   OFFSET 0 -42 0\n   CHANNELS 3 Zrotation Xrotation Yrotation\n   End Site\n   {\n    OFFSET 0 -40 0\n   }\n  }\n }\n"
    s += " JOINT Spine\n {\n  OFFSET 0 12 0\n  CHANNELS 3 Zrotation Xrotation Yrotation\n  End Site\n  {\n   OFFSET 0 12 0\n  }\n }\n}\n"
    s += "MOTION\nFrames: 24\nFrame Time: 0.0333333\n"
    for f in range(24):
        var ph = Float32(f) / 24.0 * Float32(6.2831853)
        var swing = sin(ph) * 25.0
        s += "0 95 " + String(Float64(Float32(f) * 2.5)) + " 0 0 0 "
        s += "0 " + String(Float64(swing)) + " 0 0 " + String(Float64(max(Float32(0), -swing))) + " 0 "
        s += "0 " + String(Float64(-swing)) + " 0 0 " + String(Float64(max(Float32(0), swing))) + " 0 "
        s += "0 3 0\n"
    var b = List[UInt8](s.as_bytes())
    return write_bytes(path, b)


# ============================================================================
# MCP helpers
# ============================================================================

def call(mut mcp: McpServerV2, mut studio: FlintStudioState, mut assets: AssetServer, mut pool: JobPool, tool: String, args: String) raises -> String:
    var req = '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"' + tool + '","arguments":' + args + "}}"
    var resp = mcp.handle_jsonrpc(req, studio, assets, pool)
    var doc = parse_json(List[UInt8](resp.as_bytes()))
    var result = doc.object_get(doc.root, "result")
    var content = doc.object_get(result, "content")
    var text = doc.text(doc.object_get(doc.at(content, 0), "text"), "")
    if text.byte_length() == 0:
        raise Error(tool + ": no tool result in " + resp)
    return text


def field(js: String, path: String) raises -> Float64:
    var doc = parse_json(List[UInt8](js.as_bytes()))
    var node = doc.root
    for part in path.split("."):
        node = doc.object_get(node, String(part))
    if node < 0:
        raise Error("missing " + path + " in " + js)
    if doc.nodes[node].kind == 1:
        return 1.0 if doc.boolean(node) else 0.0
    return doc.number(node)


def ok(js: String) raises -> Bool:
    return field(js, "ok") > 0.5


def check(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)
    print("    ok:", what)


def max_rest_diff(mut a: NativeModel, mut b: NativeModel) -> Float32:
    reset_to_rest(a)
    reset_to_rest(b)
    var pa = posed_vertices(a, 0)
    var pb = posed_vertices(b, 0)
    var d = Float32(0)
    for i in range(min(len(pa), len(pb))):
        d = max(d, abs(pa[i] - pb[i]))
    return d


def rot_angle_deg(a: Quat, b: Quat) -> Float32:
    """The angle between two rotations, in degrees."""
    var d = abs(a.normalized().dot(b.normalized()))
    return Float32(2.0) * Float32(acos(Float64(min(Float32(1), d)))) * Float32(57.29577951308232)


def max_pose_diff(mut a: NativeModel, mut b: NativeModel, anim: Int, t: Float32) -> Float32:
    a.sample_clip(anim, t)
    b.sample_clip(anim, t)
    var pa = posed_vertices(a, 0)
    var pb = posed_vertices(b, 0)
    var d = Float32(0)
    for i in range(min(len(pa), len(pb))):
        d = max(d, abs(pa[i] - pb[i]))
    reset_to_rest(a)
    reset_to_rest(b)
    return d


def same_file(a: String, b: String) -> Bool:
    var x = read_bytes(a)
    var y = read_bytes(b)
    if len(x) != len(y):
        return False
    for i in range(len(x)):
        if x[i] != y[i]:
            return False
    return True


# ============================================================================
# Tests
# ============================================================================

def test_tools(ws: String) raises:
    print("  [1] anim.* tools on a synthetic 52-joint rig")
    var rig = build_rig()
    var bytes = encode_native_glb(rig)
    check(write_bytes(ws + "/rig.glb", bytes), "wrote rig.glb (" + String(len(bytes)) + " B)")
    var prop = build_prop()
    var pbytes = encode_native_glb(prop)
    check(write_bytes(ws + "/sword.glb", pbytes), "wrote sword.glb")
    check(write_bvh(ws + "/walk.bvh"), "wrote walk.bvh")

    var mcp = McpServerV2(workspace_root=ws)
    var studio = FlintStudioState()
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()
    _ = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}', studio, assets, pool)
    var tl = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":2,"method":"tools/list"}', studio, assets, pool)
    var n_anim = 0
    for t in ["anim.auto_rig", "anim.job_status", "anim.inspect_rig", "anim.move_joint", "anim.edit_weights", "anim.retarget_clip", "anim.preview_clip", "anim.attach_prop", "anim.list_sockets"]:
        if tl.find('"name":"' + t + '"').or_else(-1) >= 0:
            n_anim += 1
    check(n_anim == 9 and tl.find('"name":"anim.rotate_joint"').or_else(-1) >= 0, "tools/list advertises the 10 anim.* tools (incl. anim.rotate_joint)")

    # inspect
    var ins = call(mcp, studio, assets, pool, "anim.inspect_rig", '{"glb":"rig.glb"}')
    check(ok(ins), "inspect_rig ok")
    check(field(ins, "joint_count") == 52.0, "52 joints")
    check(field(ins, "unweighted_verts") == 0.0, "no unweighted vertices")
    check(field(ins, "asymmetry.max") < 1e-4, "symmetric rig (asymmetry " + String(field(ins, "asymmetry.max")) + ")")
    check(ins.find('"name":"mixamorig:LeftForeArm"').or_else(-1) >= 0 and ins.find('"world_pos"').or_else(-1) < 0, "joint list with names")

    # move joint (children kept) -> mesh unchanged at rest, joint moved, asymmetry appears
    var mv = call(mcp, studio, assets, pool, "anim.move_joint", '{"glb":"rig.glb","joint":"LeftForeArm","delta":[0.03,0.02,0],"keep_children":true,"output_glb":"rig_moved.glb"}')
    check(ok(mv), "move_joint ok: " + String(mv[byte = 0 : min(140, mv.byte_length())]))
    var a = rig_load(ws + "/rig.glb")
    var b = rig_load(ws + "/rig_moved.glb")
    var diff = max_rest_diff(a, b)
    check(diff < 1e-4, "rest mesh unchanged after move (max diff " + String(diff) + ")")
    var skb = rig_skeleton(b)
    var ska = rig_skeleton(a)
    var jf = skb.find("LeftForeArm")
    var jh = skb.find("LeftHand")
    check((skb.world[jf] - ska.world[jf] - Vec3(0.03, 0.02, 0)).length() < 1e-4, "LeftForeArm moved by delta")
    check((skb.world[jh] - ska.world[jh]).length() < 1e-4, "LeftHand kept in place")
    var ins2 = call(mcp, studio, assets, pool, "anim.inspect_rig", '{"glb":"rig_moved.glb"}')
    check(field(ins2, "asymmetry.max") > 0.03, "asymmetry reported after the move")
    var mv2 = call(mcp, studio, assets, pool, "anim.move_joint", '{"glb":"rig.glb","joint":"mixamorig:Spine2","world_pos":[0,1.35,0.02],"keep_children":false,"output_glb":"rig_moved2.glb"}')
    check(ok(mv2), "move_joint world_pos, children carried")
    var c2 = rig_load(ws + "/rig_moved2.glb")
    var sk2 = rig_skeleton(c2)
    check((sk2.world[sk2.find("Neck")] - ska.world[ska.find("Neck")]).length() > 0.01, "children moved with the joint")
    check(max_rest_diff(a, c2) < 1e-4, "rest mesh unchanged (children carried)")

    # rotate joint: about a world axis, children kept -> only the joint frame turns
    var r1 = call(mcp, studio, assets, pool, "anim.rotate_joint", '{"glb":"rig.glb","joint":"LeftForeArm","axis":[0,0,1],"angle_deg":30,"keep_children":true,"output_glb":"rig_rot_keep.glb"}')
    check(ok(r1) and field(r1, "inverse_binds_rebuilt") == 52.0, "rotate_joint ok: " + String(r1[byte = 0 : min(160, r1.byte_length())]))
    var rk = rig_load(ws + "/rig_rot_keep.glb")
    check(max_rest_diff(a, rk) < 1e-4, "rest mesh unchanged after rotate (children kept)")
    var skr = rig_skeleton(rk)
    check((skr.world[jf] - ska.world[jf]).length() < 1e-5 and (skr.world[jh] - ska.world[jh]).length() < 1e-5, "joint and child stay in place")
    var ang = rot_angle_deg(joint_world_rotation(a, "LeftForeArm"), joint_world_rotation(rk, "LeftForeArm"))
    check(abs(ang - 30) < 0.05, "joint frame turned 30 deg (" + String(ang) + ")")
    # children carried: the hand swings about the forearm
    var r2 = call(mcp, studio, assets, pool, "anim.rotate_joint", '{"glb":"rig.glb","joint":"LeftForeArm","axis":[0,0,1],"angle_deg":-40,"keep_children":false,"output_glb":"rig_rot_carry.glb"}')
    check(ok(r2), "rotate_joint children carried")
    var rc = rig_load(ws + "/rig_rot_carry.glb")
    var skc = rig_skeleton(rc)
    var q40 = Quat.from_axis_angle(Vec3(0, 0, 1), Float32(-40.0 * 0.017453292519943295))
    var want = ska.world[jf] + q40.rotate(ska.world[jh] - ska.world[jf])
    check((skc.world[jh] - want).length() < 1e-4, "hand swung -40 deg about the forearm (off " + String((skc.world[jh] - want).length()) + ")")
    check(max_rest_diff(a, rc) < 1e-4, "rest mesh unchanged (children carried)")
    # quaternion delta and absolute local rotation
    var r3 = call(mcp, studio, assets, pool, "anim.rotate_joint", '{"glb":"rig.glb","joint":"Head","delta":[0,0.3826834,0,0.9238795],"output_glb":"rig_rot_q.glb"}')
    var rq = rig_load(ws + "/rig_rot_q.glb")
    check(ok(r3) and abs(rot_angle_deg(joint_world_rotation(a, "Head"), joint_world_rotation(rq, "Head")) - 45) < 0.05, "quaternion delta turns the head 45 deg")
    var r4 = call(mcp, studio, assets, pool, "anim.rotate_joint", '{"glb":"rig.glb","joint":"Spine","local_rotation":[0.258819,0,0,0.9659258],"output_glb":"rig_rot_local.glb"}')
    var rl = rig_load(ws + "/rig_rot_local.glb")
    var spn = rl.find_node("mixamorig:Spine")
    check(ok(r4) and spn >= 0 and rot_angle_deg(rl.nodes[spn].base_rotation, Quat(0.258819, 0, 0, 0.9659258)) < 0.05, "local_rotation sets the rest rotation")
    check(max_rest_diff(a, rl) < 1e-4, "rest mesh unchanged (local rotation)")
    var r5 = call(mcp, studio, assets, pool, "anim.rotate_joint", '{"glb":"rig.glb","joint":"Head"}')
    check(not ok(r5) and r5.find("axis").or_else(-1) >= 0, "rotate_joint without a rotation rejected")

    # edit weights: every op
    var w1 = call(mcp, studio, assets, pool, "anim.edit_weights", '{"glb":"rig.glb","op":"smooth","strength":0.6,"iterations":2,"output_glb":"rig_w.glb"}')
    check(ok(w1) and field(w1, "changed") > 0, "smooth changed " + String(field(w1, "changed")) + " vertices, stretch " + String(field(w1, "stretch_before.worst")) + " -> " + String(field(w1, "stretch_after.worst")))
    var w2 = call(mcp, studio, assets, pool, "anim.edit_weights", '{"glb":"rig_w.glb","op":"set","joint":"LeftForeArm","strength":1.0,"selection":{"kind":"sphere","center":[0.43,1.34,0],"radius":0.08,"falloff":false}}')
    check(ok(w2) and field(w2, "changed") > 0 and field(w2, "selected") > 0, "set in sphere: " + String(field(w2, "changed")))
    var w3 = call(mcp, studio, assets, pool, "anim.edit_weights", '{"glb":"rig_w.glb","op":"mirror","from_side":"left"}')
    check(ok(w3) and field(w3, "changed") > 0, "mirror left->right changed " + String(field(w3, "changed")))
    var mirrored = rig_load(ws + "/rig_w.glb")
    var w4 = call(mcp, studio, assets, pool, "anim.edit_weights", '{"glb":"rig_w.glb","op":"add","joint":"RightHand","strength":-0.3,"selection":{"kind":"dominant_joint","joint":"RightForeArm"}}')
    check(ok(w4) and field(w4, "selected") > 0, "add (negative) on dominant_joint selection")
    var w5 = call(mcp, studio, assets, pool, "anim.edit_weights", '{"glb":"rig_w.glb","op":"set","joint":"Head","strength":0.5,"selection":{"kind":"ids","ids":[0,1,2,3]}}')
    check(ok(w5) and field(w5, "selected") == 4.0, "set on 4 vertex ids")
    var w6 = call(mcp, studio, assets, pool, "anim.edit_weights", '{"glb":"rig_w.glb","op":"prune","strength":0.2,"selection":{"kind":"box","min":[-1,0,-1],"max":[1,2,1]}}')
    check(ok(w6), "prune in box")
    var w7 = call(mcp, studio, assets, pool, "anim.edit_weights", '{"glb":"rig_w.glb","op":"normalize"}')
    check(ok(w7), "normalize")
    var wm = rig_load(ws + "/rig_w.glb")
    var worst_sum = Float32(0)
    for v in range(wm.meshes[0].vertex_count()):
        var t = Float32(0)
        for s in range(4):
            t += wm.meshes[0].weights[v * 4 + s]
        worst_sum = max(worst_sum, abs(t - 1))
    check(worst_sum < 1e-4, "weight rows sum to 1 (worst " + String(worst_sum) + ")")
    _ = mirrored^
    var bad = call(mcp, studio, assets, pool, "anim.edit_weights", '{"glb":"rig.glb","op":"set","joint":"NoSuchJoint","strength":1}')
    check(not ok(bad) and bad.find("NoSuchJoint").or_else(-1) >= 0, "unknown joint rejected")

    # retarget
    var rt = call(mcp, studio, assets, pool, "anim.retarget_clip", '{"rig_glb":"rig.glb","clip":"walk.bvh","name":"walk","root_motion":"keep","output_glb":"rig_walk.glb"}')
    var feet_at = rt.find('"feet"').or_else(0)
    check(ok(rt) and field(rt, "frames") == 24.0, "retarget 24 frames, duration " + String(field(rt, "duration")) + ", feet " + String(rt[byte = feet_at : min(rt.byte_length(), feet_at + 90)]))
    var rt2 = call(mcp, studio, assets, pool, "anim.retarget_clip", '{"rig_glb":"rig_walk.glb","clip":"walk.bvh","name":"walk_in_place","root_motion":"in_place"}')
    check(ok(rt2) and field(rt2, "animations") == 2.0, "in-place clip added next to the first")
    var wk = rig_load(ws + "/rig_walk.glb")
    var moved = Float32(0)
    var still = Float32(0)
    for an in range(len(wk.animations)):
        for ch in wk.animations[an].channels:
            if ch.path == 0:
                var z_last = ch.values[len(ch.values) - 1]
                if wk.animations[an].name == "walk":
                    moved = abs(z_last - ch.values[2])
                else:
                    still = abs(z_last - ch.values[2])
    check(moved > 0.3 and still < 1e-6, "root motion kept (" + String(moved) + " m) / pinned in place")
    check(rt.find('"role_map":{"style":"mixamorig","mapped":21').or_else(-1) >= 0 and field(rt, "quality.lock_phases") >= 0, "role map + quality reported")
    # the same rig without the prefix (Mixamo export) and with UniRig's bone_N names
    for variant in range(2):
        var plain = build_rig()
        for n in range(len(plain.nodes)):
            var nm = plain.nodes[n].name
            if nm.startswith("mixamorig:"):
                plain.nodes[n].name = String(nm[byte=10:]) if variant == 0 else "bone_" + String(n)
        var fname = "rig_plain.glb" if variant == 0 else "rig_bone_n.glb"
        var pb = encode_native_glb(plain)
        check(write_bytes(ws + "/" + fname, pb), "wrote " + fname)
        var rp = call(mcp, studio, assets, pool, "anim.retarget_clip", '{"rig_glb":"' + fname + '","clip":"walk.bvh","name":"walk"}')
        var style = String("mixamo") if variant == 0 else String("unirig")
        check(ok(rp) and field(rp, "frames") == 24.0 and rp.find('"style":"' + style + '","mapped":21').or_else(-1) >= 0,
              fname + " retargets with a " + style + " role map: " + rp[byte = 0 : min(rp.byte_length(), 400)])
        var pm = rig_load(ws + "/" + fname)
        check(len(pm.animations) == 1 and len(pm.animations[0].channels) > 20, fname + " animation channels "
              + String(len(pm.animations[0].channels)))

    # rotate on an animated rig, children kept: the clip's output is unchanged (keys follow the frame)
    var r6 = call(mcp, studio, assets, pool, "anim.rotate_joint", '{"glb":"rig_walk.glb","joint":"LeftUpLeg","axis":[1,0,0],"angle_deg":25,"keep_children":true,"output_glb":"rig_walk_rot.glb"}')
    check(ok(r6), "rotate_joint on the animated rig")
    var wk0 = rig_load(ws + "/rig_walk.glb")
    var wk1 = rig_load(ws + "/rig_walk_rot.glb")
    var pd = max_pose_diff(wk0, wk1, 0, Float32(0.37))
    check(pd < 1e-3, "walk pose at t=0.37 unchanged after re-orienting a joint (max diff " + String(pd) + ")")
    var r7 = call(mcp, studio, assets, pool, "anim.rotate_joint", '{"glb":"rig_walk.glb","joint":"Hips","axis":[0,0,1],"angle_deg":25,"keep_children":false,"output_glb":"rig_walk_rot2.glb"}')
    var wk2 = rig_load(ws + "/rig_walk_rot2.glb")
    var pd2 = max_pose_diff(wk0, wk2, 0, Float32(0.37))
    check(ok(r7) and pd2 > 1e-3, "children carried: the animated legs under the turned hips pose differently (" + String(pd2) + ")")

    # preview
    var pv = call(mcp, studio, assets, pool, "anim.preview_clip", '{"glb":"rig_walk.glb","animation":"walk","times":[0,0.2,0.4,0.6],"size":128,"yaw":30,"out_dir":"preview"}')
    check(ok(pv) and pv.find("frame_003.png").or_else(-1) >= 0 and pv.find("frame_sheet.png").or_else(-1) >= 0, "preview wrote 4 frames + sheet")
    check(file_size(ws + "/preview/frame_002.png") > 200, "frame PNG has content")
    var pv2 = call(mcp, studio, assets, pool, "anim.preview_clip", '{"glb":"rig.glb","size":96,"out_dir":"preview_rest","heatmap_joint":"LeftForeArm"}')
    check(ok(pv2) and file_size(ws + "/preview_rest/frame_000.png") > 200, "rest-pose heatmap preview")
    # exposure: a dark mesh (albedo sRGB 56, like the ranger's leathers) reads as a mid grey (auto
    # exposure + key / fill / rim; the old flat shade left it near 39), background not dark
    var dark = rig_load(ws + "/rig.glb")
    dark.meshes[0].colors.clear()
    dark.meshes[0].base_color = UInt32(0xFF383838)
    reset_to_rest(dark)
    var dcam = PreviewCamera(Vec3(0, 1.0, 0), Float32(1.1), 20, 8)
    var img = render_rig_frame(dark, dcam, 128, False, -1)
    var bg = preview_background(128)
    var sum = 0
    var cnt = 0
    for i in range(len(img)):
        if img[i] != bg[i]:
            var px = img[i]
            sum += (Int((px >> 16) & 255) + Int((px >> 8) & 255) + Int(px & 255)) // 3
            cnt += 1
    var corner = Int(bg[0] & 255)
    check(cnt > 500 and sum // max(1, cnt) > 80, "dark mesh exposed to a readable grey (mean " + String(sum // max(1, cnt)) + " over " + String(cnt) + " px)")
    check(corner > 90, "preview background is a light grey (" + String(corner) + ")")

    # props & sockets
    var ap = call(mcp, studio, assets, pool, "anim.attach_prop", '{"rig_glb":"rig_walk.glb","prop_glb":"sword.glb","bone":"mixamorig:RightHand","socket":"hand_r","offset":{"pos":[0.05,0,0],"rot":[0,0,0,1],"scale":[1,1,1]},"output_glb":"rig_sword.glb"}')
    check(ok(ap) and ap.find('"bone":"mixamorig:RightHand"').or_else(-1) >= 0, "attach_prop ok")
    var ls = call(mcp, studio, assets, pool, "anim.list_sockets", '{"glb":"rig_sword.glb"}')
    check(ok(ls) and field(ls, "count") == 1.0 and ls.find("PROP_hand_r_0").or_else(-1) >= 0, "list_sockets finds the socket and its prop")
    var sw = rig_load(ws + "/rig_sword.glb")
    var sks = rig_skeleton(sw)
    var hand = sks.world[sks.find("RightHand")]
    check(len(sw.meshes) == 2 and len(sw.animations) == 2, "prop mesh added, clips kept")
    var g = sw.global_transforms()
    var sn = sw.find_node("SOCKET_hand_r")
    check(sn >= 0 and (Vec3(g[sn].values[12], g[sn].values[13], g[sn].values[14]) - (hand + Vec3(0.05, 0, 0))).length() < 1e-4, "socket sits at bone + offset")
    var pvp = call(mcp, studio, assets, pool, "anim.preview_clip", '{"glb":"rig_sword.glb","animation":0,"fps":10,"size":96,"out_dir":"preview_sword"}')
    check(ok(pvp), "preview with prop, fps sampling")

    # shared undo: an in-place edit, undo restores bytes, redo re-applies
    _ = write_bytes(ws + "/rig_undo.glb", bytes)
    _ = write_bytes(ws + "/rig_orig_copy.glb", bytes)
    var rev0 = studio.rig_revision
    var u1 = call(mcp, studio, assets, pool, "anim.edit_weights", '{"glb":"rig_undo.glb","op":"smooth","strength":0.5}')
    check(ok(u1) and Int(field(u1, "revision")) == rev0 + 1, "edit bumps revision to " + String(Int(field(u1, "revision"))))
    check(not same_file(ws + "/rig_undo.glb", ws + "/rig_orig_copy.glb"), "file changed")
    var ur = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"studio.undo_redo","arguments":{"action":"undo"}}}', studio, assets, pool)
    check(ur.find("error").or_else(-1) < 0 or ur.find('"ok":true').or_else(-1) >= 0, "studio.undo_redo undo")
    check(same_file(ws + "/rig_undo.glb", ws + "/rig_orig_copy.glb"), "undo restored the original bytes")
    _ = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"studio.undo_redo","arguments":{"action":"redo"}}}', studio, assets, pool)
    check(not same_file(ws + "/rig_undo.glb", ws + "/rig_orig_copy.glb"), "redo re-applied the edit")
    check(studio.rig_revision == rev0 + 3, "undo / redo bump the revision")

    # sandbox
    var esc = call(mcp, studio, assets, pool, "anim.inspect_rig", '{"glb":"../outside.glb"}')
    check(not ok(esc), "'..' path rejected")
    var esc2 = call(mcp, studio, assets, pool, "anim.preview_clip", '{"glb":"rig.glb","out_dir":"/etc/flint"}')
    check(not ok(esc2), "absolute path outside workspace rejected")

    # auto-rig (Make-It-Animatable), gated on the converted graphs
    var mia = env_value("MIA_DIR")
    if mia.byte_length() == 0:
        mia = env_value("HOME") + "/flint-models/mia-v1"
    if file_size(mia + "/mia_coarse.onnx") > 0:
        var key = String("FLINT_MIA_DIR")
        var val = mia
        _ = external_call["setenv", Int32](key.as_c_string_span(), val.as_c_string_span(), Int32(1))
        # unrigged copy of the synthetic body
        var bare = build_rig()
        bare.meshes[0].skin = -1
        bare.meshes[0].joints = List[UInt16]()
        bare.meshes[0].weights = List[Float32]()
        bare.skins = List[NativeSkin]()
        var keep = NativeModel()
        keep.meshes = bare.meshes.copy()
        var node = NativeNode()
        node.name = "Body"
        node.mesh = 0
        node.mesh_indices.append(0)
        keep.nodes.append(node^)
        keep.roots.append(0)
        var kb = encode_native_glb(keep)
        _ = write_bytes(ws + "/bare.glb", kb)
        var ar = call(mcp, studio, assets, pool, "anim.auto_rig", '{"input_glb":"bare.glb","output_glb":"auto.glb","method":"mia","pose":"input","seed":1,"use_gpu":true}')
        check(ok(ar) and field(ar, "joints") == 52.0, "auto_rig (sync) 52 joints, max_stretch " + String(field(ar, "max_stretch")) + ", " + String(field(ar, "seconds")) + " s")
        var aj = call(mcp, studio, assets, pool, "anim.auto_rig", '{"input_glb":"bare.glb","output_glb":"auto_async.glb","method":"mia","pose":"t","async":true}')
        check(ok(aj) and field(aj, "pending") > 0.5, "auto_rig async returns a job id")
        var jid = Int(field(aj, "job_id"))
        var st = String()
        for _ in range(6000):
            st = call(mcp, studio, assets, pool, "anim.job_status", '{"job_id":' + String(jid) + "}")
            if st.find('"state":"done"').or_else(-1) >= 0:
                break
            _ = external_call_sleep()
        check(st.find('"state":"done"').or_else(-1) >= 0 and ok(st) and field(st, "joints") == 52.0, "async job finished: " + String(st[byte = 0 : min(200, st.byte_length())]))
        check(file_size(ws + "/auto_async.glb") > 0, "async output written on poll")
    else:
        print("    skip: anim.auto_rig (no Make-It-Animatable graphs at " + mia + ")")
    mcp.anim.shutdown()


def external_call_sleep() -> Int:
    return Int(external_call["usleep", Int32](UInt32(20000)))


def test_panels(ws: String) raises:
    print("  [2] headless Studio Rig / MoCap panels")
    var studio = FlintStudioState()
    var prig = build_rig()
    var bytes = encode_native_glb(prig)
    _ = write_bytes(ws + "/panel_rig.glb", bytes)
    check(rig_panel_open(studio, ws + "/panel_rig.glb"), "Rig panel loads the GLB")
    check(studio.rig.skel.count() == 52 and len(studio.rig.posed_ids) > 0, "skeleton + overlay points cached")
    _ = studio.dock.activate_tab("Rig")
    var font = SdfFont()
    var dl = UiDrawList()
    emit_studio_ui_draw_list(dl, studio, 0, font, 1280, 720)
    var prims_rig = dl.count()
    check(prims_rig > 300, "Rig tab frame emitted " + String(prims_rig) + " prims (overlay + panel)")
    # pick a joint: click on its projection
    var vp_info = studio.dock.find_panel("SceneViewport")
    var vp = vp_info[3]
    var target = studio.rig.joint_pos[studio.rig.skel.find("LeftForeArm")]
    var s = project_world_to_viewport(target, vp.x, vp.y, vp.w, vp.h, studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg)
    check(s[3], "joint projects into the viewport")
    var inp = InputState()
    inp.move_mouse(s[0], s[1])
    inp.set_mouse(0, True)
    var dl2 = UiDrawList()
    emit_studio_ui_draw_list(dl2, studio, 0, font, 1280, 720, input=inp)
    check(studio.rig.selected_joint == studio.rig.skel.find("LeftForeArm") or studio.rig.dragging, "clicking a joint selects it (selected " + String(studio.rig.selected_joint) + ")")
    studio.rig.dragging = False
    studio.rig.selected_joint = studio.rig.skel.find("LeftForeArm")
    var undo0 = len(studio.undo_stack)
    var before = studio.rig.skel.world[studio.rig.selected_joint]
    check(rig_panel_move_selected(studio, before + Vec3(0, 0.04, 0)), "panel move (same function as anim.move_joint)")
    check(len(studio.undo_stack) == undo0 + 1 and (studio.rig.skel.world[studio.rig.selected_joint] - before).length() > 0.03, "one undo step, joint moved")
    _ = studio.undo()
    var dl3 = UiDrawList()
    emit_studio_ui_draw_list(dl3, studio, 0, font, 1280, 720)
    check((studio.rig.skel.world[studio.rig.selected_joint] - before).length() < 1e-5, "Ctrl+Z restored the joint (panel reloaded on revision)")
    # rotate: numeric (panel) then a rotate-gizmo drag on the X ring, each one undo step
    var fj = studio.rig.skel.find("LeftForeArm")
    var rot0 = joint_world_rotation(studio.rig.model, "LeftForeArm")
    var u0 = len(studio.undo_stack)
    check(rig_panel_rotate_selected(studio, Quat.from_axis_angle(Vec3(0, 1, 0), Float32(0.5))), "panel rotate (same function as anim.rotate_joint)")
    var rot1 = joint_world_rotation(studio.rig.model, "LeftForeArm")
    check(len(studio.undo_stack) == u0 + 1 and abs(rot_angle_deg(rot0, rot1) - 28.6479) < 0.05, "one undo step, joint turned " + String(rot_angle_deg(rot0, rot1)) + " deg")
    _ = studio.undo()
    var dl5 = UiDrawList()
    emit_studio_ui_draw_list(dl5, studio, 0, font, 1280, 720)
    check(rot_angle_deg(rot0, joint_world_rotation(studio.rig.model, "LeftForeArm")) < 0.01, "Ctrl+Z restored the rotation")
    studio.rig.selected_joint = fj
    studio.rig.gizmo_mode = GIZMO_MODE_ROTATE
    var piv = studio.rig.joint_pos[fj]
    var ws_r = gizmo_world_scale(piv, studio.cam_pos, studio.cam_fwd, studio.fov_y_deg, Int(vp.h))
    # X ring: points pivot + (Y cos a + Z sin a) * scale
    var a0 = Float32(0.6)
    var a1 = a0 + Float32(0.8)
    var p0 = project_world_to_viewport(piv + (Vec3(0, 1, 0) * cos(a0) + Vec3(0, 0, 1) * sin(a0)) * ws_r, vp.x, vp.y, vp.w, vp.h, studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg)
    var p1 = project_world_to_viewport(piv + (Vec3(0, 1, 0) * cos(a1) + Vec3(0, 0, 1) * sin(a1)) * ws_r, vp.x, vp.y, vp.w, vp.h, studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg)
    var inp2 = InputState()
    inp2.move_mouse(p0[0], p0[1])
    inp2.set_mouse(0, True)
    var dl6 = UiDrawList()
    emit_studio_ui_draw_list(dl6, studio, 0, font, 1280, 720, input=inp2)
    check(studio.rig.dragging and studio.rig.drag_axis == GIZMO_AXIS_X, "press on the X ring starts a rotate drag (axis " + String(studio.rig.drag_axis) + ")")
    inp2.begin_frame()
    inp2.move_mouse(p1[0], p1[1])
    var dl7 = UiDrawList()
    emit_studio_ui_draw_list(dl7, studio, 0, font, 1280, 720, input=inp2)
    var drag_deg = studio.rig.drag_angle * Float32(57.29578)
    check(abs(abs(drag_deg) - 45) < 0.5, "drag along the ring: " + String(drag_deg) + " deg (snapped to 15)")
    check(dl7.count() > 300, "rotate preview overlay drawn")
    var u2 = len(studio.undo_stack)
    inp2.begin_frame()
    inp2.set_mouse(0, False)
    var dl8 = UiDrawList()
    emit_studio_ui_draw_list(dl8, studio, 0, font, 1280, 720, input=inp2)
    var rot2 = joint_world_rotation(studio.rig.model, "LeftForeArm")
    check(not studio.rig.dragging and len(studio.undo_stack) == u2 + 1, "release commits one undo step")
    check(abs(rot_angle_deg(rot0, rot2) - abs(drag_deg)) < 0.1, "joint turned by the dragged angle (" + String(rot_angle_deg(rot0, rot2)) + " deg)")
    var rel = rot2.multiply(rot0.inverse())
    check(abs(rel.x) > 0.3 and abs(rel.y) < 1e-3 and abs(rel.z) < 1e-3, "about the world X axis")
    _ = studio.undo()
    studio.rig.gizmo_mode = 0
    var dl9 = UiDrawList()
    emit_studio_ui_draw_list(dl9, studio, 0, font, 1280, 720)
    # brush stroke = one undo step
    studio.rig.brush_mode = BRUSH_ADD
    studio.rig.brush_radius = 0.1
    var hand = studio.rig.skel.world[studio.rig.skel.find("LeftForeArm")]
    var c1 = rig_panel_brush_dab(studio, hand)
    var c2 = rig_panel_brush_dab(studio, hand + Vec3(0.05, 0, 0))
    check(c1 + c2 > 0, "brush dabs changed " + String(c1 + c2) + " vertices")
    var u1 = len(studio.undo_stack)
    check(rig_panel_end_stroke(studio) and len(studio.undo_stack) == u1 + 1, "stroke committed as one undo step")
    # MoCap: demo take -> BVH -> retarget onto the panel rig
    _ = studio.dock.activate_tab("MoCap")
    var dl4 = UiDrawList()
    emit_studio_ui_draw_list(dl4, studio, 0, font, 1280, 720)
    check(studio.mocap.has_take and studio.mocap.clean_take.num_frames() == 90, "MoCap tab loads the 90-frame demo take")
    var bvh = studio.mocap.export_bvh(ws + "/mocap_take.bvh")
    check(file_size(bvh) > 1000, "take exported as BVH")
    check(rig_panel_retarget(studio, bvh, "mocap_take"), "captured take retargeted onto the rig: " + studio.rig.status)
    check(len(studio.rig.model.animations) == 1 and studio.rig.model.animations[0].name == "mocap_take", "rig has the mocap clip")
    # ported motion_tools
    check(nearest_frame(0.5) == 15 and last_frame(1.0) == 30, "motion_tools ported (nearest_frame / last_frame drive the Rig transport)")


def test_viewport(ws: String) raises:
    print("  [3] GPU-skinned rig mesh in the Studio viewport")
    var studio = FlintStudioState()
    check(rig_panel_open(studio, ws + "/rig_walk.glb"), "Rig panel loads the animated rig")
    var ren = FlintAaaVulkanRenderer(width=320, height=240, tsr_scale=1.0, env_cube_dim=32)
    if not ren.active:
        print("    skip: no Vulkan device")
        return
    var view = RigGpuView()

    def frame(mut ren: FlintAaaVulkanRenderer, mut studio: FlintStudioState, mut view: RigGpuView, draw_rig: Bool) -> List[UInt32]:
        studio.update_camera(Float32(0.0))
        ren.tsr_history_weight = Float32(0.0)
        ren.begin_frame(studio.cam_pos, studio.cam_pos + studio.cam_fwd * Float32(10.0), fov_y_deg=studio.fov_y_deg, near_z=studio.near_z)
        if draw_rig:
            _ = rig_viewport_submit(ren, studio, view)
        ren.ui_draw_list.clear()
        _ = ren.render_frame(capture_readback=True)
        return ren.readback_pixels()

    def differ(a: List[UInt32], b: List[UInt32]) -> Int:
        var n = 0
        for i in range(min(len(a), len(b))):
            var d = abs(Int((a[i] >> 8) & 255) - Int((b[i] >> 8) & 255)) + abs(Int(a[i] & 255) - Int(b[i] & 255))
            if d > 24:
                n += 1
        return n

    var empty = frame(ren, studio, view, False)
    var rest = frame(ren, studio, view, True)
    check(view.uploads == 1 and view.drawn == 1 and studio.rig.gpu_mesh, "skinned mesh uploaded once and drawn")
    var cover = differ(empty, rest)
    check(cover > 400, "mesh covers " + String(cover) + " px of the frame")
    _ = write_png(ws + "/viewport_rest.png", rest, 320, 240)
    studio.rig.time = Float32(0.5)
    studio.rig.refresh_pose()
    var posed = frame(ren, studio, view, True)
    _ = write_png(ws + "/viewport_t05.png", posed, 320, 240)
    check(view.uploads == 1 and differ(rest, posed) > 50, "clip pose moves the GPU mesh (" + String(differ(rest, posed)) + " px), no re-upload")
    studio.rig.selected_joint = studio.rig.skel.find("LeftForeArm")
    studio.rig.time = 0
    studio.rig.refresh_pose()
    check(rig_panel_rotate_selected(studio, Quat.from_axis_angle(Vec3(0, 0, 1), Float32(-0.6))), "rotate a joint")
    var rot = frame(ren, studio, view, True)
    check(view.uploads == 1, "joint edit needs no re-upload (inverse binds via the palette)")
    var w0 = view.weight_writes
    studio.rig.brush_mode = BRUSH_ADD
    studio.rig.brush_radius = 0.12
    var dab_at = studio.rig.skel.world[studio.rig.selected_joint]
    _ = rig_panel_brush_dab(studio, dab_at)
    _ = frame(ren, studio, view, True)
    check(view.weight_writes > w0 and view.uploads == 1, "weight edit rewrites the GPU weights in place (" + String(view.weight_writes - w0) + " vertices)")
    _ = rig_panel_end_stroke(studio)
    _ = rot^
    ren.shutdown()


def main() raises:
    var ws = String(SCRATCH)
    _ = make_dirs(ws)
    print("test_flint_v5_mcp_anim")
    test_tools(ws)
    test_panels(ws)
    test_viewport(ws)
    print("ALL MCP ANIM TESTS PASSED")
