"""Declarative Rig-Pipe DSL & Zero-GPU 8-Frame Contact-Sheet PNG Renderer (`flint.anim.rig_pipe`).

100% Pure Mojo 1.2 adaptation of `BoneDry-Pipe` & zero-GPU contact-sheet verification from
*wrong-nebula/bonedry* (MIT License):
  - `rig_pipe_spec()`: concise operator grammar reference for AI agents & developers.
  - `eval_rig_pipe(script)`: executes compact `|`-separated rigging, IK, quadruped gait,
    inertialization, mechanical XPBD coupler, and Blow & Binstock inertia pipelines.
  - `render_rig_contact_sheet_png(script, width, height)`: zero-GPU 4x2 (8-frame) orthographic
    skeleton + joint + target crosshair software renderer encoded directly via `encode_png`.
"""
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt

from flint.anim.inertialize import InertializeScalar
from flint.anim.jacobian_ik import IkChain, IkJoint, solve_ik_fabrik, solve_ik_sdls, solve_two_bone_positions
from flint.assets.image import encode_png
from flint.core.math import Vec3
from flint.physics.poly_inertia import compute_brep_inertia
from flint.physics.rca_ccd import (
    xpbd_gear_couple,
    xpbd_piston_actuator,
    xpbd_spatial_tendon,
)
from flint.procedural.brep import brep_box, brep_cylinder

comptime _TAU: Float32 = 6.28318530


struct RigPipeResult(Copyable, Movable):
    var ok: Bool
    var ops_executed: Int
    var joints: List[Vec3]
    var edges_a: List[Int]
    var edges_b: List[Int]
    var has_target: Bool
    var target: Vec3
    var residual: Float32
    var mass_kg: Float64
    var principal_inertia: Vec3
    var scalar_out: Float32
    var summary: String
    var errors: List[String]

    def __init__(out self):
        self.ok = True
        self.ops_executed = 0
        self.joints = List[Vec3]()
        self.edges_a = List[Int]()
        self.edges_b = List[Int]()
        self.has_target = False
        self.target = Vec3()
        self.residual = Float32(0.0)
        self.mass_kg = 0.0
        self.principal_inertia = Vec3()
        self.scalar_out = Float32(0.0)
        self.summary = ""
        self.errors = List[String]()

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.ops_executed = copy.ops_executed
        self.joints = copy.joints.copy()
        self.edges_a = copy.edges_a.copy()
        self.edges_b = copy.edges_b.copy()
        self.has_target = copy.has_target
        self.target = copy.target
        self.residual = copy.residual
        self.mass_kg = copy.mass_kg
        self.principal_inertia = copy.principal_inertia
        self.scalar_out = copy.scalar_out
        self.summary = copy.summary
        self.errors = copy.errors.copy()


def rig_pipe_spec() -> String:
    """Compact operator specification for AI agents and CLI users."""
    return (
        "Flint Rig-Pipe DSL (operators separated by '|'):\n"
        "  chain <n> <len>                  Build N-DOF serial arm (alternating Z/Y revolute joints)\n"
        "  ik_sdls <x> <y> <z>              Solve Buss & Kim SDLS Jacobian IK + SVD null-space posture\n"
        "  ik_fabrik <x> <y> <z> [cone_deg] Solve swing-cone FABRIK preserving exact bone lengths\n"
        "  quadruped_gait <trot|gallop> <p> Build 15-link 3D quadruped rig posed at gait phase p in [0,1]\n"
        "  gear <ratio> <theta_a_deg>       Solve XPBD gear coupler (theta_b = ratio * theta_a)\n"
        "  piston <target> <min> <max>      Solve XPBD hydraulic telescoping piston actuator\n"
        "  tendon <max_len>                 Solve XPBD 2-pulley spatial tension-only tendon\n"
        "  inertialize <x0> <v0> <dur> <t>  Evaluate Bollo quintic zero-overshoot inertializer\n"
        "  inertia <box|cyl> <w> <h> <d> [rho] Compute Blow & Binstock exact mass + principal inertia\n"
    )


def _split_char(s: String, sep: UInt8) -> List[String]:
    var out = List[String]()
    var b = s.as_bytes()
    var start = 0
    for i in range(len(b)):
        if b[i] == sep:
            out.append(String(s[byte=start:i]))
            start = i + 1
    out.append(String(s[byte=start:len(b)]))
    return out^


def _tokenize_ws(s: String) -> List[String]:
    var out = List[String]()
    var b = s.as_bytes()
    var start = -1
    for i in range(len(b)):
        var c = b[i]
        var is_ws = c == 32 or c == 9 or c == 10 or c == 13
        if not is_ws:
            if start < 0:
                start = i
        elif start >= 0:
            out.append(String(s[byte=start:i]))
            start = -1
    if start >= 0:
        out.append(String(s[byte=start:len(b)]))
    return out^


def _to_f32(s: String, fallback: Float32) -> Float32:
    try:
        return Float32(Float64(s))
    except:
        return fallback


def _to_int(s: String, fallback: Int) -> Int:
    try:
        return Int(s)
    except:
        return fallback


def _build_quadruped_pose(gait: String, phase: Float32, mut res: RigPipeResult):
    """Builds a 15-link 3D quadruped skeleton posed with 4-leg analytic 2-bone IK."""
    res.joints.clear()
    res.edges_a.clear()
    res.edges_b.clear()
    var is_gallop = gait == "gallop"
    var bob = Float32(0.06) * sin(phase * _TAU * (Float32(1.0) if is_gallop else Float32(2.0)))
    var pitch = Float32(0.08) * cos(phase * _TAU) if is_gallop else Float32(0.0)

    # Spine nodes: 0=pelvis, 1=spine, 2=chest, 3=neck, 4=head, 5=tail_mid, 6=tail_tip
    var pelvis = Vec3(-0.45, 0.72 + bob - pitch, 0.0)
    var spine = Vec3(0.0, 0.75 + bob, 0.0)
    var chest = Vec3(0.45, 0.74 + bob + pitch, 0.0)
    var neck = Vec3(0.68, 0.94 + bob + pitch, 0.0)
    var head = Vec3(0.88, 1.00 + bob + pitch, 0.0)
    var tail1 = Vec3(-0.70, 0.78 + bob + Float32(0.05) * sin(phase * _TAU), 0.0)
    var tail2 = Vec3(-0.92, 0.84 + bob + Float32(0.09) * cos(phase * _TAU), 0.0)

    res.joints.append(pelvis); res.joints.append(spine); res.joints.append(chest)
    res.joints.append(neck); res.joints.append(head); res.joints.append(tail1); res.joints.append(tail2)
    res.edges_a.append(0); res.edges_b.append(1)
    res.edges_a.append(1); res.edges_b.append(2)
    res.edges_a.append(2); res.edges_b.append(3)
    res.edges_a.append(3); res.edges_b.append(4)
    res.edges_a.append(0); res.edges_b.append(5)
    res.edges_a.append(5); res.edges_b.append(6)

    # 4 legs: FL, FR, RL, RR (phase offsets: trot = [0, 0.5, 0.5, 0], rotary gallop = [0, 0.18, 0.52, 0.70])
    var offsets = [
        Float32(0.0),
        Float32(0.18) if is_gallop else Float32(0.50),
        Float32(0.52) if is_gallop else Float32(0.50),
        Float32(0.70) if is_gallop else Float32(0.0),
    ]
    var roots = [
        chest + Vec3(0.0, -0.06, 0.16),
        chest + Vec3(0.0, -0.06, -0.16),
        pelvis + Vec3(0.0, -0.06, 0.16),
        pelvis + Vec3(0.0, -0.06, -0.16),
    ]
    var root_parent = [2, 2, 0, 0]
    var upper_l = Float32(0.42)
    var lower_l = Float32(0.42)
    var stride = Float32(0.48) if is_gallop else Float32(0.32)
    var lift_h = Float32(0.20) if is_gallop else Float32(0.12)

    var max_res = Float32(0.0)
    for li in range(4):
        var lp = (phase + offsets[li])
        lp = lp - Float32(Int(lp))
        var swing_x = cos(lp * _TAU) * (stride * Float32(0.5))
        var lift_y = max(Float32(0.0), sin(lp * _TAU)) * lift_h
        var foot_tgt = Vec3(roots[li].x + swing_x, lift_y, roots[li].z)
        var pole = Vec3(-0.4, 0.0, 0.0) if li < 2 else Vec3(0.4, 0.0, 0.0)
        var sol = solve_two_bone_positions(roots[li], upper_l, lower_l, foot_tgt, pole)
        var err = (sol[1] - foot_tgt).length()
        if err > max_res:
            max_res = err
        var idx_hip = len(res.joints)
        res.joints.append(roots[li])
        res.joints.append(sol[0])
        res.joints.append(sol[1])
        res.edges_a.append(root_parent[li]); res.edges_b.append(idx_hip)
        res.edges_a.append(idx_hip); res.edges_b.append(idx_hip + 1)
        res.edges_a.append(idx_hip + 1); res.edges_b.append(idx_hip + 2)
    res.residual = max_res


def eval_rig_pipe(script: String) -> RigPipeResult:
    """Parses and executes a `|`-separated Rig-Pipe DSL expression."""
    var res = RigPipeResult()
    var chain = IkChain()
    var stages = _split_char(script, UInt8(124))  # '|'

    for si in range(len(stages)):
        var toks = _tokenize_ws(stages[si])
        if len(toks) == 0:
            continue
        var op = toks[0]
        res.ops_executed += 1

        if op == "chain":
            var n = max(1, min(12, _to_int(toks[1], 4) if len(toks) > 1 else 4))
            var seg_l = max(Float32(0.05), _to_f32(toks[2], Float32(0.4)) if len(toks) > 2 else Float32(0.4))
            chain = IkChain(Vec3(0.0, 0.0, 0.0))
            for i in range(n):
                var ax = Vec3(0.0, 0.0, 1.0) if (i & 1) == 0 else Vec3(0.0, 1.0, 0.0)
                chain.joints.append(IkJoint.make(ax, Vec3(seg_l, 0.0, 0.0), Float32(-140.0), Float32(140.0), Float32(10.0)))
            var fk = chain.forward_kinematics()
            res.joints = fk[0].copy()
            res.edges_a.clear(); res.edges_b.clear()
            for i in range(len(res.joints) - 1):
                res.edges_a.append(i); res.edges_b.append(i + 1)
            res.summary = "chain(" + String(n) + ")"

        elif op == "ik_sdls":
            var tx = _to_f32(toks[1], Float32(0.8)) if len(toks) > 1 else Float32(0.8)
            var ty = _to_f32(toks[2], Float32(0.6)) if len(toks) > 2 else Float32(0.6)
            var tz = _to_f32(toks[3], Float32(0.2)) if len(toks) > 3 else Float32(0.2)
            if len(chain.joints) == 0:
                for i in range(4):
                    var ax = Vec3(0.0, 0.0, 1.0) if (i & 1) == 0 else Vec3(0.0, 1.0, 0.0)
                    chain.joints.append(IkJoint.make(ax, Vec3(0.4, 0.0, 0.0)))
            var tgt = Vec3(tx, ty, tz)
            var sol = solve_ik_sdls(chain, tgt)
            var fk = chain.forward_kinematics()
            res.joints = fk[0].copy()
            res.edges_a.clear(); res.edges_b.clear()
            for i in range(len(res.joints) - 1):
                res.edges_a.append(i); res.edges_b.append(i + 1)
            res.has_target = True
            res.target = tgt
            res.residual = sol.residual_m
            res.summary = "ik_sdls(res=" + String(Float64(sol.residual_m)) + ")"

        elif op == "ik_fabrik":
            var tx = _to_f32(toks[1], Float32(0.8)) if len(toks) > 1 else Float32(0.8)
            var ty = _to_f32(toks[2], Float32(0.6)) if len(toks) > 2 else Float32(0.6)
            var tz = _to_f32(toks[3], Float32(0.2)) if len(toks) > 3 else Float32(0.2)
            var cone = _to_f32(toks[4], Float32(75.0)) if len(toks) > 4 else Float32(75.0)
            if len(res.joints) < 2:
                res.joints.clear()
                for i in range(5):
                    res.joints.append(Vec3(Float32(i) * Float32(0.4), 0.0, 0.0))
            var tgt = Vec3(tx, ty, tz)
            var sol = solve_ik_fabrik(res.joints, tgt, max_cone_deg=cone)
            res.edges_a.clear(); res.edges_b.clear()
            for i in range(len(res.joints) - 1):
                res.edges_a.append(i); res.edges_b.append(i + 1)
            res.has_target = True
            res.target = tgt
            res.residual = sol.residual_m
            res.summary = "ik_fabrik(res=" + String(Float64(sol.residual_m)) + ")"

        elif op == "quadruped_gait":
            var gait = toks[1] if len(toks) > 1 else String("trot")
            var phase = _to_f32(toks[2], Float32(0.0)) if len(toks) > 2 else Float32(0.0)
            _build_quadruped_pose(gait, phase, res)
            res.summary = "quadruped_" + gait

        elif op == "gear":
            var ratio = _to_f32(toks[1], Float32(2.0)) if len(toks) > 1 else Float32(2.0)
            var deg = _to_f32(toks[2], Float32(45.0)) if len(toks) > 2 else Float32(45.0)
            var ta = deg * Float32(3.14159265 / 180.0)
            var tb = Float32(0.0)
            res.residual = xpbd_gear_couple(ta, tb, Float32(0.0), Float32(1.0), ratio)
            res.scalar_out = tb * Float32(180.0 / 3.14159265)
            res.summary = "gear(ratio=" + String(Float64(ratio)) + ")"

        elif op == "piston":
            var tgt = _to_f32(toks[1], Float32(0.8)) if len(toks) > 1 else Float32(0.8)
            var mn = _to_f32(toks[2], Float32(0.4)) if len(toks) > 2 else Float32(0.4)
            var mx = _to_f32(toks[3], Float32(1.2)) if len(toks) > 3 else Float32(1.2)
            var pa = Vec3(0.0, 0.0, 0.0)
            var pb = Vec3(0.3, 0.1, 0.0)
            res.residual = xpbd_piston_actuator(pa, pb, Float32(0.0), Float32(1.0), Vec3(1.0, 0.0, 0.0), tgt, mn, mx)
            res.scalar_out = (pb - pa).x
            res.joints.clear(); res.edges_a.clear(); res.edges_b.clear()
            res.joints.append(pa); res.joints.append(pb)
            res.edges_a.append(0); res.edges_b.append(1)
            res.summary = "piston(ext=" + String(Float64(res.scalar_out)) + ")"

        elif op == "tendon":
            var max_l = _to_f32(toks[1], Float32(1.4)) if len(toks) > 1 else Float32(1.4)
            var aa = Vec3(0.0, 0.0, 0.0)
            var ab = Vec3(1.5, 0.0, 0.0)
            var pulleys = List[Vec3]()
            pulleys.append(Vec3(0.5, 0.5, 0.0))
            pulleys.append(Vec3(1.0, 0.5, 0.0))
            res.residual = xpbd_spatial_tendon(aa, ab, Float32(0.0), Float32(1.0), pulleys, max_l)
            res.summary = "tendon(res=" + String(Float64(res.residual)) + ")"

        elif op == "inertialize":
            var x0 = _to_f32(toks[1], Float32(1.0)) if len(toks) > 1 else Float32(1.0)
            var v0 = _to_f32(toks[2], Float32(0.0)) if len(toks) > 2 else Float32(0.0)
            var dur = _to_f32(toks[3], Float32(0.4)) if len(toks) > 3 else Float32(0.4)
            var t_ev = _to_f32(toks[4], Float32(0.2)) if len(toks) > 4 else Float32(0.2)
            var iz = InertializeScalar()
            iz.start(x0, v0, dur)
            res.scalar_out = iz.evaluate_at(t_ev)
            res.summary = "inertialize(val=" + String(Float64(res.scalar_out)) + ")"

        elif op == "inertia":
            var shape = toks[1] if len(toks) > 1 else String("box")
            var w = _to_f32(toks[2], Float32(1.0)) if len(toks) > 2 else Float32(1.0)
            var h = _to_f32(toks[3], Float32(1.0)) if len(toks) > 3 else Float32(1.0)
            var d = _to_f32(toks[4], Float32(1.0)) if len(toks) > 4 else Float32(1.0)
            var rho = Float64(_to_f32(toks[5], Float32(1000.0))) if len(toks) > 5 else 1000.0
            var solid = brep_cylinder(w * Float32(0.5), h, 24) if shape == "cyl" else brep_box(w, h, d)
            var iner = compute_brep_inertia(solid, rho)
            res.mass_kg = iner.mass
            res.principal_inertia = iner.principal_moments
            res.summary = "inertia(mass=" + String(iner.mass) + ")"

        else:
            res.ok = False
            res.errors.append("unknown_op:" + op)

    return res^


# ---------------------------------------------------------------------------
# Zero-GPU 8-Frame Software Contact-Sheet PNG Renderer
# ---------------------------------------------------------------------------

def _put_px(mut pixels: List[UInt32], w: Int, h: Int, x: Int, y: Int, col: UInt32):
    if x >= 0 and x < w and y >= 0 and y < h:
        pixels[y * w + x] = col


def _draw_line(mut pixels: List[UInt32], w: Int, h: Int, x0_in: Int, y0_in: Int, x1: Int, y1: Int, col: UInt32):
    var x0 = x0_in
    var y0 = y0_in
    var dx = abs(x1 - x0)
    var sx = 1 if x0 < x1 else -1
    var dy = -abs(y1 - y0)
    var sy = 1 if y0 < y1 else -1
    var err = dx + dy
    for _ in range(dx - dy + 4):
        _put_px(pixels, w, h, x0, y0, col)
        _put_px(pixels, w, h, x0 + 1, y0, col)
        _put_px(pixels, w, h, x0, y0 + 1, col)
        if x0 == x1 and y0 == y1:
            break
        var e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _draw_disc(mut pixels: List[UInt32], w: Int, h: Int, cx: Int, cy: Int, r: Int, col: UInt32):
    var r2 = r * r
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r2:
                _put_px(pixels, w, h, cx + dx, cy + dy, col)


def render_rig_contact_sheet_png(
    mode: String = "quadruped_gallop",
    width: Int = 640,
    height: Int = 320,
) -> List[UInt8]:
    """Zero-GPU 4x2 (8-frame) orthographic skeleton + IK contact-sheet PNG renderer."""
    var w = max(128, width)
    var h = max(64, height)
    var bg = UInt32(0xFF161A20)
    var grid_c = UInt32(0xFF272E39)
    var bone_c = UInt32(0xFFE86A1F)
    var joint_c = UInt32(0xFFF2F0E8)
    var tgt_c = UInt32(0xFF28B5A8)
    var pixels = List[UInt32](length=w * h, fill=bg)

    var cw = w // 4
    var ch = h // 2

    # Cell borders
    for x in range(w):
        _put_px(pixels, w, h, x, ch, grid_c)
    for y in range(h):
        for col in range(1, 4):
            _put_px(pixels, w, h, col * cw, y, grid_c)

    for fi in range(8):
        var phase = Float32(fi) / Float32(8.0)
        var script: String
        if mode == "ik_sweep":
            var ang = phase * _TAU
            var tx = Float32(0.75) + Float32(0.35) * cos(ang)
            var ty = Float32(0.45) + Float32(0.35) * sin(ang)
            script = "chain 4 0.42 | ik_sdls " + String(Float64(tx)) + " " + String(Float64(ty)) + " 0.1"
        elif mode == "quadruped_trot":
            script = "quadruped_gait trot " + String(Float64(phase))
        else:
            script = "quadruped_gait gallop " + String(Float64(phase))

        var rr = eval_rig_pipe(script)
        var cx = (fi % 4) * cw + cw // 2
        var cy = (fi // 4) * ch + Int(Float32(ch) * Float32(0.72))
        var scale = Float32(min(cw, ch)) * Float32(0.34)

        # Ground line
        _draw_line(pixels, w, h, (fi % 4) * cw + 8, cy, (fi % 4 + 1) * cw - 8, cy, grid_c)

        # Draw bones
        for ei in range(len(rr.edges_a)):
            var a = rr.joints[rr.edges_a[ei]]
            var b = rr.joints[rr.edges_b[ei]]
            var ax = cx + Int((a.x + a.z * Float32(0.35)) * scale)
            var ay = cy - Int((a.y - a.z * Float32(0.18)) * scale)
            var bx = cx + Int((b.x + b.z * Float32(0.35)) * scale)
            var by = cy - Int((b.y - b.z * Float32(0.18)) * scale)
            _draw_line(pixels, w, h, ax, ay, bx, by, bone_c)

        # Draw joints
        for ji in range(len(rr.joints)):
            var p = rr.joints[ji]
            var px = cx + Int((p.x + p.z * Float32(0.35)) * scale)
            var py = cy - Int((p.y - p.z * Float32(0.18)) * scale)
            _draw_disc(pixels, w, h, px, py, 3, joint_c)

        # Draw IK target crosshair if present
        if rr.has_target:
            var tx = cx + Int((rr.target.x + rr.target.z * Float32(0.35)) * scale)
            var ty = cy - Int((rr.target.y - rr.target.z * Float32(0.18)) * scale)
            _draw_line(pixels, w, h, tx - 6, ty, tx + 6, ty, tgt_c)
            _draw_line(pixels, w, h, tx, ty - 6, tx, ty + 6, tgt_c)

    return encode_png(pixels, w, h, software="flint-rig-contact-sheet")
