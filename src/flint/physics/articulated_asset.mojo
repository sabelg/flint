"""PhysAg3D-Style Articulated Interactive Asset & Physics Verification (`flint.physics.articulated_asset`).

100% Pure Mojo 1.2 (zero Blender/MuJoCo/C++ wrappers):
  - `ArticulatedJoint`: Defines `JOINT_REVOLUTE` (hinges, lids, doors, knobs),
    `JOINT_PRISMATIC` (sliding drawers, pistons, bolts), and `JOINT_COMPLIANT`
    (spring/deformable bindings) with anchor, axis, and motion limits.
  - `transform_mesh_joint`: Evaluates exact rigid kinematic pose of a child mesh at joint value `q`.
  - `verify_joint_sweep`: Sweeps a joint through `[min_limit, max_limit]`, checking exact
    triangle-triangle collisions against parent/obstacles, reporting `usable_range_pct` and
    a safe clamped `suggested_max_limit`.
  - `verify_resting_stability`: Computes mass-weighted 3D Center of Mass, extracts the 2D XZ
    convex support hull (Andrew's monotone chain), and computes exact stability margin (m)
    against tipping under gravity.
  - `verify_interactive_asset` & `AssetDeliveryReport.to_delivery_json()`: Emits an explicit
    `delivery.json` contract (`interaction_status`, `physics_status`, `motion_kind`, `limitations`).
"""
from std.collections import List
from std.math import abs, max, min, sqrt
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.core.detmath import PI as _DET_PI
from flint.core.math import Quat, Vec2, Vec3
from flint.physics.joints import (
    JOINT_DISTANCE,
    JOINT_MOTOR,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    JOINT_SWING_TWIST,
    JOINT_WELD,
    JointDef,
)
from flint.physics.poly_inertia import compute_mesh_inertia
from flint.physics.articulation import (
    ARTIC_JOINT_FIXED,
    ARTIC_JOINT_PRISMATIC,
    ARTIC_JOINT_REVOLUTE,
    ArticulationLink,
    FeatherstoneArticulation,
    Mat3d,
    SpatialInertia,
    SpatialTransform,
    Vec3d,
)
from flint.procedural.part_mating import MatingContract, check_part_mating

# Non-overlapping with `flint.physics.joints` (`0..5`: WELD..SWING_TWIST)
comptime JOINT_COMPLIANT: Int = 6
comptime _ARTIC_DEG_TO_RAD: Float32 = _DET_PI / Float32(180.0)
comptime _ARTIC_RAD_TO_DEG: Float32 = Float32(180.0) / _DET_PI


struct ArticulatedJoint(Copyable, Movable):
    """Articulated rigid or compliant mechanism binding between two named mesh parts."""

    var name: String
    var parent_part: String
    var child_part: String
    var kind: Int
    var anchor: Vec3
    var axis: Vec3
    var min_limit: Float32  # degrees for REVOLUTE, meters for PRISMATIC/COMPLIANT
    var max_limit: Float32
    var rest_value: Float32
    var stiffness: Float32
    var damping: Float32

    def __init__(
        out self,
        name: String,
        parent_part: String,
        child_part: String,
        kind: Int = JOINT_REVOLUTE,
        anchor: Vec3 = Vec3(0.0, 0.0, 0.0),
        axis: Vec3 = Vec3(0.0, 1.0, 0.0),
        min_limit: Float32 = 0.0,
        max_limit: Float32 = 90.0,
        rest_value: Float32 = 0.0,
        stiffness: Float32 = 0.0,
        damping: Float32 = 0.2,
    ):
        self.name = name
        self.parent_part = parent_part
        self.child_part = child_part
        self.kind = kind
        self.anchor = anchor
        self.axis = axis.normalized()
        self.min_limit = min_limit
        self.max_limit = max_limit
        self.rest_value = rest_value
        self.stiffness = stiffness
        self.damping = damping

    @staticmethod
    def revolute(
        name: String,
        parent_part: String,
        child_part: String,
        anchor: Vec3,
        axis: Vec3,
        min_deg: Float32 = 0.0,
        max_deg: Float32 = 90.0,
    ) -> Self:
        return Self(name, parent_part, child_part, JOINT_REVOLUTE, anchor, axis, min_deg, max_deg, Float32(0.0))

    @staticmethod
    def revolute_rad(
        name: String,
        parent_part: String,
        child_part: String,
        anchor: Vec3,
        axis: Vec3,
        min_rad: Float32 = 0.0,
        max_rad: Float32 = _DET_PI * Float32(0.5),
    ) -> Self:
        """Constructs a revolute joint from radian limits matching `flint.physics.joints.JointDef`."""
        return Self(
            name,
            parent_part,
            child_part,
            JOINT_REVOLUTE,
            anchor,
            axis,
            min_rad * _ARTIC_RAD_TO_DEG,
            max_rad * _ARTIC_RAD_TO_DEG,
            Float32(0.0),
        )

    def min_limit_rad(self) -> Float32:
        """Lower limit in `joints.mojo` units (radians for `JOINT_REVOLUTE`, meters otherwise)."""
        if self.kind == JOINT_REVOLUTE:
            return self.min_limit * _ARTIC_DEG_TO_RAD
        return self.min_limit

    def max_limit_rad(self) -> Float32:
        """Upper limit in `joints.mojo` units (radians for `JOINT_REVOLUTE`, meters otherwise)."""
        if self.kind == JOINT_REVOLUTE:
            return self.max_limit * _ARTIC_DEG_TO_RAD
        return self.max_limit

    def rest_value_rad(self) -> Float32:
        """Rest value in `joints.mojo` units (radians for `JOINT_REVOLUTE`, meters otherwise)."""
        if self.kind == JOINT_REVOLUTE:
            return self.rest_value * _ARTIC_DEG_TO_RAD
        return self.rest_value

    def to_joint_def(self, slot_a: Int, slot_b: Int) -> JointDef:
        """Converts this articulated joint into a `flint.physics.joints.JointDef` with reconciled
        enum kind and radian/meter limits ready for `PhysicsWorld.add_joint`."""
        var phys_kind = JOINT_PRISMATIC if self.kind == JOINT_COMPLIANT else self.kind
        var jd = JointDef(phys_kind, slot_a, slot_b, self.anchor, self.axis.normalized())
        jd.limits(self.min_limit_rad(), self.max_limit_rad())
        if self.kind == JOINT_COMPLIANT or self.stiffness > Float32(0.0):
            var hz = max(Float32(1.0), sqrt(max(Float32(0.0), self.stiffness)) / (Float32(2.0) * _DET_PI))
            var zeta = max(Float32(0.05), min(Float32(2.0), self.damping * Float32(0.1)))
            jd.spring(hz, zeta, self.rest_value_rad())
        return jd

    @staticmethod
    def prismatic(
        name: String,
        parent_part: String,
        child_part: String,
        axis: Vec3,
        min_m: Float32 = 0.0,
        max_m: Float32 = 0.3,
    ) -> Self:
        return Self(name, parent_part, child_part, JOINT_PRISMATIC, Vec3(), axis, min_m, max_m, Float32(0.0))

    @staticmethod
    def compliant(
        name: String,
        parent_part: String,
        child_part: String,
        anchor: Vec3,
        axis: Vec3,
        max_deflect_m: Float32 = 0.05,
        stiffness: Float32 = 120.0,
        damping: Float32 = 8.0,
    ) -> Self:
        return Self(
            name,
            parent_part,
            child_part,
            JOINT_COMPLIANT,
            anchor,
            axis,
            -max_deflect_m,
            max_deflect_m,
            Float32(0.0),
            stiffness,
            damping,
        )


def transform_mesh_joint(mesh: NativeMesh, joint: ArticulatedJoint, q_val: Float32) -> NativeMesh:
    """Returns a copy of `mesh` posed at articulated joint coordinate `q_val`."""
    var out = mesh.copy()
    var vc = len(out.positions) // 3
    if vc == 0:
        return out^

    if joint.kind == JOINT_PRISMATIC or joint.kind == JOINT_COMPLIANT:
        var d = joint.axis.normalized() * q_val
        for i in range(vc):
            out.positions[i * 3] += d.x
            out.positions[i * 3 + 1] += d.y
            out.positions[i * 3 + 2] += d.z
        return out^

    # JOINT_REVOLUTE: rotate around (joint.anchor, joint.axis) by q_val degrees
    comptime DEG = Float32(0.0174532925)
    var q = Quat.from_axis_angle(joint.axis.normalized(), q_val * DEG)
    var rm = q.to_mat4()
    var has_n = len(out.normals) >= vc * 3

    for i in range(vc):
        var b = i * 3
        var px = out.positions[b] - joint.anchor.x
        var py = out.positions[b + 1] - joint.anchor.y
        var pz = out.positions[b + 2] - joint.anchor.z
        out.positions[b] = rm.at(0, 0) * px + rm.at(0, 1) * py + rm.at(0, 2) * pz + joint.anchor.x
        out.positions[b + 1] = rm.at(1, 0) * px + rm.at(1, 1) * py + rm.at(1, 2) * pz + joint.anchor.y
        out.positions[b + 2] = rm.at(2, 0) * px + rm.at(2, 1) * py + rm.at(2, 2) * pz + joint.anchor.z
        if has_n:
            var nx = out.normals[b]; var ny = out.normals[b + 1]; var nz = out.normals[b + 2]
            var rx = rm.at(0, 0) * nx + rm.at(0, 1) * ny + rm.at(0, 2) * nz
            var ry = rm.at(1, 0) * nx + rm.at(1, 1) * ny + rm.at(1, 2) * nz
            var rz = rm.at(2, 0) * nx + rm.at(2, 1) * ny + rm.at(2, 2) * nz
            var l = sqrt(rx * rx + ry * ry + rz * rz)
            if l > Float32(1.0e-6):
                out.normals[b] = rx / l; out.normals[b + 1] = ry / l; out.normals[b + 2] = rz / l
    return out^


# ---------------------------------------------------------------------------
# 1. Swept-Motion Collision Verification
# ---------------------------------------------------------------------------


struct JointSweepReport(Copyable, Movable):
    var joint_name: String
    var passed: Bool
    var samples_tested: Int
    var collision_samples: Int
    var usable_range_pct: Float32
    var first_collision_q: Float32
    var suggested_max_limit: Float32
    var max_penetration_m: Float32

    def __init__(out self, joint_name: String = ""):
        self.joint_name = joint_name
        self.passed = True
        self.samples_tested = 0
        self.collision_samples = 0
        self.usable_range_pct = 100.0
        self.first_collision_q = 0.0
        self.suggested_max_limit = 0.0
        self.max_penetration_m = 0.0

    def to_json(self) -> String:
        return (
            "{\"joint\":"
            + json_quote(self.joint_name)
            + ",\"pass\":"
            + ("true" if self.passed else "false")
            + ",\"usable_pct\":"
            + String(self.usable_range_pct)
            + ",\"collisions\":"
            + String(self.collision_samples)
            + ",\"suggested_max\":"
            + String(self.suggested_max_limit)
            + "}"
        )


def verify_joint_sweep(
    child_mesh: NativeMesh,
    joint: ArticulatedJoint,
    obstacles: List[NativeMesh],
    samples: Int = 9,
    allowed_penetration_m: Float32 = 0.005,
) -> JointSweepReport:
    """Sweeps `joint` from `min_limit` to `max_limit`, testing posed `child_mesh` for strict
    triangle-triangle collisions against all `obstacles`."""
    var rep = JointSweepReport(joint.name)
    var n_samp = max(2, samples)
    rep.samples_tested = n_samp
    rep.suggested_max_limit = joint.max_limit
    var span = joint.max_limit - joint.min_limit
    var last_clean_q = joint.min_limit
    var hit_seen = False

    var clr_contract = MatingContract.flush("obstacle", joint.child_part, tol=allowed_penetration_m)
    for si in range(n_samp):
        var frac = Float32(si) / Float32(n_samp - 1)
        var q = joint.min_limit + span * frac
        var posed = transform_mesh_joint(child_mesh, joint, q)
        var collided = False
        for oi in range(len(obstacles)):
            var mr = check_part_mating(obstacles[oi], posed, clr_contract)
            if mr.intersecting_tri_pairs > 0 and mr.penetration_depth > allowed_penetration_m:
                collided = True
                if mr.penetration_depth > rep.max_penetration_m:
                    rep.max_penetration_m = mr.penetration_depth
        if collided:
            rep.collision_samples += 1
            if not hit_seen:
                hit_seen = True
                rep.first_collision_q = q
                rep.suggested_max_limit = last_clean_q
        elif not hit_seen:
            last_clean_q = q

    if rep.collision_samples > 0:
        rep.passed = False
        if abs(span) > Float32(1.0e-5):
            rep.usable_range_pct = max(
                Float32(0.0),
                min(Float32(100.0), Float32(100.0) * (rep.suggested_max_limit - joint.min_limit) / span),
            )
        else:
            rep.usable_range_pct = Float32(0.0)
    return rep^


# ---------------------------------------------------------------------------
# 2. Resting Center-of-Mass & 2D Support-Polygon Stability Verification
# ---------------------------------------------------------------------------


struct StabilityReport(Copyable, Movable):
    var stable: Bool
    var grounded: Bool
    var com: Vec3
    var min_y: Float32
    var support_vertices: Int
    var stability_margin_m: Float32  # >0 inside base polygon, <0 will tip over!

    def __init__(out self):
        self.stable = False
        self.grounded = False
        self.com = Vec3()
        self.min_y = 0.0
        self.support_vertices = 0
        self.stability_margin_m = -1.0


def _cross2d(o: Vec2, a: Vec2, b: Vec2) -> Float32:
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)


def _convex_hull_2d(pts_in: List[Vec2]) -> List[Vec2]:
    """Andrew's monotone chain 2D convex hull returning CCW polygon vertices."""
    var n = len(pts_in)
    if n <= 2:
        return pts_in.copy()
    var pts = pts_in.copy()
    # Lexicographical insertion sort on (x, y)
    for i in range(1, n):
        var key = pts[i]
        var j = i - 1
        while j >= 0 and (pts[j].x > key.x or (pts[j].x == key.x and pts[j].y > key.y)):
            pts[j + 1] = pts[j]
            j -= 1
        pts[j + 1] = key

    var lower = List[Vec2](capacity=n)
    for i in range(n):
        while len(lower) >= 2 and _cross2d(lower[len(lower) - 2], lower[len(lower) - 1], pts[i]) <= Float32(1.0e-7):
            _ = lower.pop()
        lower.append(pts[i])

    var upper = List[Vec2](capacity=n)
    for ri in range(n):
        var p = pts[n - 1 - ri]
        while len(upper) >= 2 and _cross2d(upper[len(upper) - 2], upper[len(upper) - 1], p) <= Float32(1.0e-7):
            _ = upper.pop()
        upper.append(p)

    var hull = List[Vec2](capacity=len(lower) + len(upper))
    for i in range(len(lower) - 1):
        hull.append(lower[i])
    for i in range(len(upper) - 1):
        hull.append(upper[i])
    return hull^


def _signed_margin_to_ccw_poly(pt: Vec2, hull: List[Vec2]) -> Float32:
    """Signed distance to a CCW convex polygon (>0 strictly inside, <0 outside/tipping)."""
    var m = len(hull)
    if m < 3:
        return Float32(-1.0)
    var min_signed = Float32(1.0e9)
    for i in range(m):
        var a = hull[i]
        var b = hull[(i + 1) % m]
        var ex = b.x - a.x
        var ez = b.y - a.y
        var el = sqrt(ex * ex + ez * ez)
        if el < Float32(1.0e-7):
            continue
        # Leftward inward normal for CCW polygon: (-ez, ex) / el
        var sd = ((pt.x - a.x) * (-ez) + (pt.y - a.y) * ex) / el
        if sd < min_signed:
            min_signed = sd
    return min_signed


def verify_resting_stability(
    parts: List[NativeMesh],
    masses: List[Float32],
    floor_y: Float32 = 0.0,
    ground_tol_m: Float32 = 0.02,
    contact_band_m: Float32 = 0.03,
) -> StabilityReport:
    """Computes mass-weighted CoM and checks whether the asset rests stably on `floor_y`
    without tipping over under gravity."""
    var rep = StabilityReport()
    var n = len(parts)
    if n == 0:
        return rep^

    var total_mass = Float32(0.0)
    var com_acc = Vec3(0.0, 0.0, 0.0)
    var min_y = Float32(1.0e9)

    for i in range(n):
        var vc = len(parts[i].positions) // 3
        if vc == 0:
            continue
        var m = masses[i] if i < len(masses) and masses[i] > Float32(0.0) else Float32(1.0)
        var c = Vec3(0.0, 0.0, 0.0)
        for v in range(vc):
            var px = parts[i].positions[v * 3]
            var py = parts[i].positions[v * 3 + 1]
            var pz = parts[i].positions[v * 3 + 2]
            c = c + Vec3(px, py, pz)
            if py < min_y:
                min_y = py
        c = c * (Float32(1.0) / Float32(vc))
        # Prefer exact Blow & Binstock tetrahedral volume CoM for closed meshes
        var pi = compute_mesh_inertia(parts[i], 1000.0)
        if pi.valid and pi.volume > 1.0e-9:
            c = pi.center_of_mass
        com_acc = com_acc + c * m
        total_mass += m

    if total_mass <= Float32(0.0):
        return rep^

    rep.com = com_acc * (Float32(1.0) / total_mass)
    rep.min_y = min_y
    rep.grounded = abs(min_y - floor_y) <= ground_tol_m

    # Collect all bottom-contact support points in XZ plane
    var support = List[Vec2]()
    for i in range(n):
        var vc = len(parts[i].positions) // 3
        for v in range(vc):
            var py = parts[i].positions[v * 3 + 1]
            if py <= min_y + contact_band_m:
                support.append(Vec2(parts[i].positions[v * 3], parts[i].positions[v * 3 + 2]))

    var hull = _convex_hull_2d(support)
    rep.support_vertices = len(hull)
    rep.stability_margin_m = _signed_margin_to_ccw_poly(Vec2(rep.com.x, rep.com.z), hull)
    rep.stable = rep.grounded and rep.stability_margin_m > Float32(0.005)
    return rep^


# ---------------------------------------------------------------------------
# 3. PhysAg3D-Style `delivery.json` Interactive Asset Contract
# ---------------------------------------------------------------------------


struct AssetDeliveryReport(Copyable, Movable):
    var asset_name: String
    var interaction_status: String  # "verified_interactive" | "clamped_interactive" | "static_fallback"
    var physics_status: String      # "stable_and_clear" | "unstable_tipping" | "collision_blocked"
    var motion_kind: String         # "simulated_articulated" | "compliant_deformable" | "static"
    var stability: StabilityReport
    var joint_sweeps: List[JointSweepReport]
    var limitations: List[String]

    def __init__(out self, asset_name: String = "asset"):
        self.asset_name = asset_name
        self.interaction_status = "static_fallback"
        self.physics_status = "stable_and_clear"
        self.motion_kind = "static"
        self.stability = StabilityReport()
        self.joint_sweeps = List[JointSweepReport]()
        self.limitations = List[String]()

    def passed(self) -> Bool:
        return (
            self.physics_status == "stable_and_clear"
            and (self.interaction_status == "verified_interactive" or len(self.joint_sweeps) == 0)
        )

    def to_delivery_json(self, compact: Bool = False) -> String:
        """Emits PhysAg3D-style `delivery.json` explicitly reporting status, motion kind & limitations."""
        if compact and self.passed():
            return (
                "{\"asset\":"
                + json_quote(self.asset_name)
                + ",\"interaction_status\":"
                + json_quote(self.interaction_status)
                + ",\"physics_status\":"
                + json_quote(self.physics_status)
                + ",\"motion_kind\":"
                + json_quote(self.motion_kind)
                + ",\"stability_margin_m\":"
                + String(self.stability.stability_margin_m)
                + ",\"limitations\":0}"
            )
        var s = (
            "{\"asset\":"
            + json_quote(self.asset_name)
            + ",\"interaction_status\":"
            + json_quote(self.interaction_status)
            + ",\"physics_status\":"
            + json_quote(self.physics_status)
            + ",\"motion_kind\":"
            + json_quote(self.motion_kind)
            + ",\"grounded\":"
            + ("true" if self.stability.grounded else "false")
            + ",\"stability_margin_m\":"
            + String(self.stability.stability_margin_m)
            + ",\"joints\":["
        )
        for i in range(len(self.joint_sweeps)):
            if i > 0:
                s += ","
            s += self.joint_sweeps[i].to_json()
        s += "],\"limitations\":["
        for i in range(len(self.limitations)):
            if i > 0:
                s += ","
            s += json_quote(self.limitations[i])
        s += "]}"
        return s^


def verify_interactive_asset(
    asset_name: String,
    parts: List[NativeMesh],
    names: List[String],
    masses: List[Float32],
    joints: List[ArticulatedJoint],
    floor_y: Float32 = 0.0,
    sweep_samples: Int = 9,
) -> AssetDeliveryReport:
    """Runs full PhysAg3D-style interactive verification: watertightness, resting CoM stability,
    swept-motion collision checks for every articulated joint, and `delivery.json` grading."""
    var rep = AssetDeliveryReport(asset_name)
    var n = min(len(parts), len(names))

    # 1. Topology check
    for i in range(n):
        var st = inspect_mesh_topology(parts[i])
        if not st.watertight:
            rep.limitations.append("non_watertight_part:" + names[i])

    # 2. Resting stability check
    rep.stability = verify_resting_stability(parts, masses, floor_y=floor_y)
    if not rep.stability.grounded:
        rep.limitations.append("not_grounded_on_floor_y")
    if not rep.stability.stable:
        rep.physics_status = "unstable_tipping"
        rep.limitations.append("com_outside_support_hull")

    # 3. Swept-motion collision verification for every articulated joint
    var has_compliant = False
    var all_joints_clear = True
    var any_joint_usable = False

    for ji in range(len(joints)):
        ref j = joints[ji]
        if j.kind == JOINT_COMPLIANT:
            has_compliant = True
        var child_idx = -1
        for i in range(n):
            if names[i] == j.child_part:
                child_idx = i
                break
        if child_idx < 0:
            rep.limitations.append("missing_joint_child:" + j.child_part)
            all_joints_clear = False
            continue
        # Test child against every other part in the assembly (obstacles + parent frame)
        var obs = List[NativeMesh]()
        for i in range(n):
            if i != child_idx:
                obs.append(parts[i].copy())
        var sw = verify_joint_sweep(parts[child_idx], j, obs, samples=sweep_samples)
        if not sw.passed:
            all_joints_clear = False
            rep.limitations.append("joint_collision:" + j.name)
            if sw.usable_range_pct >= Float32(25.0):
                any_joint_usable = True
        else:
            any_joint_usable = True
        rep.joint_sweeps.append(sw^)

    # 4. Final contract classification
    if len(joints) == 0:
        rep.interaction_status = "static_fallback"
        rep.motion_kind = "static"
    elif all_joints_clear:
        rep.interaction_status = "verified_interactive"
        rep.motion_kind = "compliant_deformable" if has_compliant else "simulated_articulated"
    elif any_joint_usable:
        rep.interaction_status = "clamped_interactive"
        rep.motion_kind = "compliant_deformable" if has_compliant else "simulated_articulated"
        if rep.physics_status == "stable_and_clear":
            rep.physics_status = "collision_blocked"
    else:
        rep.interaction_status = "static_fallback"
        rep.motion_kind = "static"
        rep.physics_status = "collision_blocked"

    return rep^


def compile_to_featherstone(
    asset_name: String,
    joints: List[ArticulatedJoint],
    part_names: List[String],
    part_meshes: List[NativeMesh],
    densities: List[Float64] = List[Float64](),
) -> FeatherstoneArticulation:
    """Compiles `ArticulatedJoint` mechanism definitions + `NativeMesh` parts into a
    reduced-coordinate `FeatherstoneArticulation` using exact `poly_inertia.compute_mesh_inertia`
    link spatial inertias and converting revolute degree limits cleanly to radians."""
    var art = FeatherstoneArticulation(asset_name)
    var added_parts = List[String]()
    var added_links = List[Int]()
    var added_anchors = List[Vec3]()

    for pi in range(len(part_names)):
        var is_child = False
        for ji in range(len(joints)):
            if joints[ji].child_part == part_names[pi]:
                is_child = True
                break
        if not is_child:
            added_parts.append(part_names[pi])
            added_links.append(-1)
            added_anchors.append(Vec3())

    var used = List[Bool](length=len(joints), fill=False)
    for _ in range(len(joints) + 1):
        var progressed = False
        for ji in range(len(joints)):
            if used[ji]:
                continue
            ref j = joints[ji]
            var p_idx = -2
            var p_anchor = Vec3()
            for ai in range(len(added_parts)):
                if added_parts[ai] == j.parent_part:
                    p_idx = added_links[ai]
                    p_anchor = added_anchors[ai]
                    break
            if p_idx == -2:
                continue
            used[ji] = True
            progressed = True

            var inertia = SpatialInertia()
            for mi in range(len(part_names)):
                if part_names[mi] == j.child_part and mi < len(part_meshes):
                    var dens = densities[mi] if mi < len(densities) and densities[mi] > 0.0 else 1000.0
                    var poly = compute_mesh_inertia(part_meshes[mi], dens)
                    if poly.volume > 1.0e-9:
                        inertia = SpatialInertia.from_poly_inertia(poly)
                        inertia.com = inertia.com - Vec3d.from_vec3(j.anchor)
                    break

            var jtype = ARTIC_JOINT_FIXED
            var qmin = Float64(j.min_limit)
            var qmax = Float64(j.max_limit)
            if j.kind == JOINT_REVOLUTE:
                jtype = ARTIC_JOINT_REVOLUTE
                qmin = Float64(j.min_limit * _ARTIC_DEG_TO_RAD)
                qmax = Float64(j.max_limit * _ARTIC_DEG_TO_RAD)
            elif j.kind == JOINT_PRISMATIC or j.kind == JOINT_COMPLIANT:
                jtype = ARTIC_JOINT_PRISMATIC

            var rel_offset = Vec3d.from_vec3(j.anchor - p_anchor)
            var lk = ArticulationLink(
                j.child_part,
                p_idx,
                jtype,
                Vec3d.from_vec3(j.axis),
                SpatialTransform(Mat3d.identity(), rel_offset),
                inertia,
            )
            lk.has_limits = qmax > qmin
            lk.q_min = qmin
            lk.q_max = qmax
            lk.damping = Float64(j.damping)
            lk.kp = Float64(j.stiffness)
            lk.q_target = Float64(j.rest_value * (_ARTIC_DEG_TO_RAD if j.kind == JOINT_REVOLUTE else Float32(1.0)))
            var new_idx = art.add_link(lk^)
            added_parts.append(j.child_part)
            added_links.append(new_idx)
            added_anchors.append(j.anchor)
        if not progressed:
            break

    return art^
