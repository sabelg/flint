"""Geometry-Driven Parkour Traversal Solver (`flint.traversal.parkour`).

Pure-Mojo 1.2 raycast/probe locomotion solver compatible with `CharacterController`
(`flint.physics.character`) and `NeuralInbetweenComponent` (`flint.anim.neural_motion`):
  - `ParkourProbeResult`: detects waist-high obstacle vaults, climbable ledge mantles,
    and airborne left/right wall-runs directly from `PhysicsWorld.raycast` geometry.
  - `ParkourSolver` (`SerializableComponent`): generates smooth C1 quadratic Bezier
    trajectories, world-space left/right hand & foot IK contact targets, and active-PD
    ragdoll blend weights (`apply_to_neural_inbetween`).
"""
from std.collections import List
from std.math import abs, isfinite, max, min, sqrt
from flint.core.math import Quat, Vec3
from flint.ecs.world import Component, STORAGE_TABLE, comp_hash64
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.scene.transform_hierarchy import SerializableComponent
from flint.assets.json import JsonDocument
from flint.physics.world import (
    BODY_SHAPE_BOX,
    BODY_SHAPE_CAPSULE,
    BODY_SHAPE_COMPOUND,
    BODY_SHAPE_CONVEX_HULL,
    BODY_SHAPE_SPHERE,
    PhysicsWorld,
    SceneCastHit,
)
from flint.physics.character import CharacterController
from flint.anim.neural_motion import NeuralInbetweenComponent

comptime PARKOUR_NONE: Int = 0
comptime PARKOUR_LEDGE_MANTLE: Int = 1
comptime PARKOUR_VAULT: Int = 2
comptime PARKOUR_WALL_RUN_LEFT: Int = 3
comptime PARKOUR_WALL_RUN_RIGHT: Int = 4


@always_inline
def _clamp01(x: Float32) -> Float32:
    if not isfinite(x):
        return Float32(0.0)
    return max(Float32(0.0), min(Float32(1.0), x))


@always_inline
def _smoothstep01(t: Float32) -> Float32:
    var u = _clamp01(t)
    return u * u * (Float32(3.0) - Float32(2.0) * u)


@always_inline
def _safe_up_vec(v: Vec3) -> Vec3:
    var l2 = v.length_squared()
    if not isfinite(l2) or l2 <= Float32(1.0e-8):
        return Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
    return v * (Float32(1.0) / sqrt(l2))


@always_inline
def _safe_horiz(v: Vec3, up_in: Vec3 = Vec3(0.0, 1.0, 0.0)) -> Vec3:
    var up = _safe_up_vec(up_in)
    var h = v - up * v.dot(up)
    var l2 = h.length_squared()
    if not isfinite(l2) or l2 <= Float32(1.0e-6):
        var fallback = Vec3(Float32(0.0), Float32(0.0), Float32(1.0)) - up * up.z
        if fallback.length_squared() <= Float32(1.0e-6):
            fallback = Vec3(Float32(1.0), Float32(0.0), Float32(0.0)) - up * up.x
        return fallback.normalized()
    return h * (Float32(1.0) / sqrt(l2))


@always_inline
def _capsule_rot_from_up(up_in: Vec3) -> Quat:
    var l2 = up_in.length_squared()
    if not isfinite(l2) or l2 <= Float32(1.0e-8):
        return Quat()
    var u = up_in * (Float32(1.0) / sqrt(l2))
    var d = u.y
    if d >= Float32(0.999999):
        return Quat()
    if d <= Float32(-0.999999):
        return Quat(Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0))
    return Quat(u.z, Float32(0.0), -u.x, Float32(1.0) + d).normalized()


def _obstacle_span_along_dir(
    physics: PhysicsWorld,
    hit: SceneCastHit,
    fwd: Vec3,
    fallback_depth: Float32,
) -> SIMD[DType.float32, 2]:
    """Computes conservative `(front_s, back_s)` obstacle extent along `fwd` across all shape types."""
    var s_hit = hit.point.dot(fwd)
    var s_front = s_hit
    var s_back = s_hit + max(Float32(0.05), fallback_depth)
    if hit.body_slot >= 0 and hit.body_slot < len(physics.bodies):
        ref b = physics.bodies[hit.body_slot]
        if b.shape == BODY_SHAPE_BOX:
            var ax = b.rot.rotate(Vec3(Float32(1.0), Float32(0.0), Float32(0.0)))
            var ay = b.rot.rotate(Vec3(Float32(0.0), Float32(1.0), Float32(0.0)))
            var az = b.rot.rotate(Vec3(Float32(0.0), Float32(0.0), Float32(1.0)))
            var r_fwd = (
                abs(ax.dot(fwd)) * b.half_extents.x
                + abs(ay.dot(fwd)) * b.half_extents.y
                + abs(az.dot(fwd)) * b.half_extents.z
            )
            var c_s = b.pos.dot(fwd)
            s_front = min(s_hit, c_s - r_fwd)
            s_back = max(s_hit, c_s + r_fwd)
        elif b.shape == BODY_SHAPE_SPHERE:
            var c_s = b.pos.dot(fwd)
            var r = max(Float32(0.05), b.radius)
            s_front = min(s_hit, c_s - r)
            s_back = max(s_hit, c_s + r)
        elif b.shape == BODY_SHAPE_CAPSULE:
            var cap_axis = b.rot.rotate(Vec3(Float32(0.0), Float32(1.0), Float32(0.0)))
            var r_fwd = max(Float32(0.05), b.radius) + abs(cap_axis.dot(fwd)) * max(Float32(0.0), b.half_height)
            var c_s = b.pos.dot(fwd)
            s_front = min(s_hit, c_s - r_fwd)
            s_back = max(s_hit, c_s + r_fwd)
        elif b.shape == BODY_SHAPE_CONVEX_HULL and b.shape_index >= 0 and b.shape_index < len(physics.hulls):
            var max_pt = physics.hulls[b.shape_index].support(fwd, b.pos, b.rot)
            var min_pt = physics.hulls[b.shape_index].support(fwd * Float32(-1.0), b.pos, b.rot)
            s_front = min(s_hit, min_pt.dot(fwd))
            s_back = max(s_hit, max_pt.dot(fwd))
        elif b.shape == BODY_SHAPE_COMPOUND:
            var tb = b.tight_aabb_full(physics.hulls, physics.meshes, physics.heightfields, physics.compounds)
            var c_s = b.pos.dot(fwd)
            var ext = (tb[1] - tb[0]) * Float32(0.5)
            var r_fwd = abs(fwd.x) * ext.x + abs(fwd.y) * ext.y + abs(fwd.z) * ext.z
            if r_fwd > Float32(0.05):
                s_front = min(s_hit, c_s - r_fwd)
                s_back = max(s_hit, c_s + r_fwd)
    return SIMD[DType.float32, 2](s_front, s_back)


def _resolve_hit_normal(physics: PhysicsWorld, hit: SceneCastHit, ray_dir: Vec3) -> Vec3:
    """Returns a reliable outward surface normal for `hit`, deriving exact OBB face normals
    for `BODY_SHAPE_BOX` hits where zero-radius `swept_sphere_obb` falls back to `+Y`."""
    if hit.body_slot >= 0 and hit.body_slot < len(physics.bodies):
        ref b = physics.bodies[hit.body_slot]
        if b.shape == BODY_SHAPE_BOX:
            var lp = b.rot.conjugate().rotate(hit.point - b.pos)
            var dx = abs(b.half_extents.x - abs(lp.x))
            var dy = abs(b.half_extents.y - abs(lp.y))
            var dz = abs(b.half_extents.z - abs(lp.z))
            var ln: Vec3
            if dx <= dy and dx <= dz:
                ln = Vec3(Float32(1.0) if lp.x >= Float32(0.0) else Float32(-1.0), 0.0, 0.0)
            elif dy <= dx and dy <= dz:
                ln = Vec3(0.0, Float32(1.0) if lp.y >= Float32(0.0) else Float32(-1.0), 0.0)
            else:
                ln = Vec3(0.0, 0.0, Float32(1.0) if lp.z >= Float32(0.0) else Float32(-1.0))
            return b.rot.rotate(ln).normalized()
    if hit.normal.dot(ray_dir) > Float32(-0.01):
        return (ray_dir * Float32(-1.0)).normalized()
    return hit.normal.normalized()


@fieldwise_init
struct ParkourConfig(Copyable, ImplicitlyCopyable, Movable):
    """Reachability and timing parameters for ledge mantle, vault, and wall-run probes."""
    var forward_probe_dist: Float32
    var min_vault_height: Float32
    var max_vault_height: Float32
    var max_vault_depth: Float32
    var min_ledge_height: Float32
    var max_ledge_height: Float32
    var wall_run_probe_dist: Float32
    var wall_run_min_speed: Float32
    var wall_run_max_duration: Float32
    var wall_run_speed: Float32
    var mantle_duration: Float32
    var vault_duration: Float32
    var min_walkable_normal_y: Float32
    var max_wall_normal_y: Float32

    def __init__(out self):
        self.forward_probe_dist = 1.15
        self.min_vault_height = 0.50
        self.max_vault_height = 1.35
        self.max_vault_depth = 1.15
        self.min_ledge_height = 1.15
        self.max_ledge_height = 2.65
        self.wall_run_probe_dist = 0.90
        self.wall_run_min_speed = 3.0
        self.wall_run_max_duration = 1.40
        self.wall_run_speed = 6.5
        self.mantle_duration = 0.52
        self.vault_duration = 0.40
        self.min_walkable_normal_y = 0.70
        self.max_wall_normal_y = 0.28


@fieldwise_init
struct ParkourProbeResult(Copyable, ImplicitlyCopyable, Movable):
    """Detected traversal affordance and world-space trajectory/contact control points."""
    var action: Int
    var detected: Bool
    var start_pos: Vec3
    var apex_pos: Vec3
    var end_pos: Vec3
    var hand_target_l: Vec3
    var hand_target_r: Vec3
    var foot_target: Vec3
    var surface_normal: Vec3
    var wall_tangent: Vec3
    var obstacle_height: Float32
    var obstacle_depth: Float32
    var duration_sec: Float32
    var has_obstacle_bounds: Bool
    var obstacle_top_y: Float32
    var obstacle_front_s: Float32
    var obstacle_back_s: Float32
    var anchor_body_id: Int
    var up_vec: Vec3

    def __init__(out self):
        self.action = PARKOUR_NONE
        self.detected = False
        self.start_pos = Vec3()
        self.apex_pos = Vec3()
        self.end_pos = Vec3()
        self.hand_target_l = Vec3()
        self.hand_target_r = Vec3()
        self.foot_target = Vec3()
        self.surface_normal = Vec3(0.0, 1.0, 0.0)
        self.wall_tangent = Vec3(0.0, 0.0, 1.0)
        self.obstacle_height = 0.0
        self.obstacle_depth = 0.0
        self.duration_sec = 0.5
        self.has_obstacle_bounds = False
        self.obstacle_top_y = 0.0
        self.obstacle_front_s = 0.0
        self.obstacle_back_s = 0.0
        self.anchor_body_id = -1
        self.up_vec = Vec3(0.0, 1.0, 0.0)


@fieldwise_init
struct ParkourTrajectorySample(Copyable, ImplicitlyCopyable, Movable):
    """Per-tick trajectory pose and active-PD/IK blend weights."""
    var active: Bool
    var action: Int
    var progress: Float32
    var position: Vec3
    var velocity: Vec3
    var facing_dir: Vec3
    var active_pd_blend_weight: Float32
    var active_pd_motor_scale: Float32
    var hand_ik_weight: Float32
    var foot_ik_weight: Float32
    var wall_tilt_rad: Float32

    def __init__(out self):
        self.active = False
        self.action = PARKOUR_NONE
        self.progress = 0.0
        self.position = Vec3()
        self.velocity = Vec3()
        self.facing_dir = Vec3(0.0, 0.0, 1.0)
        self.active_pd_blend_weight = 1.0
        self.active_pd_motor_scale = 1.0
        self.hand_ik_weight = 0.0
        self.foot_ik_weight = 0.0
        self.wall_tilt_rad = 0.0


struct ParkourSolver(SerializableComponent):
    """Geometry-driven parkour traversal state & solver (`ComponentRegistry`-serializable)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.traversal.ParkourSolver")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "ParkourSolver"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("PKUR")
    comptime SCHEMA_VERSION: Int = 2

    var cfg: ParkourConfig
    var active: Bool
    var action: Int
    var elapsed_sec: Float32
    var duration_sec: Float32
    var start_pos: Vec3
    var apex_pos: Vec3
    var end_pos: Vec3
    var facing_dir: Vec3
    var hand_target_l: Vec3
    var hand_target_r: Vec3
    var foot_target: Vec3
    var wall_normal: Vec3
    var wall_tangent: Vec3
    var has_obstacle_bounds: Bool
    var obstacle_top_y: Float32
    var obstacle_front_s: Float32
    var obstacle_back_s: Float32
    # Flint v6 arbitrary-up & moving-platform body-local traversal frame
    var up_vec: Vec3
    var anchor_body_id: Int
    var has_local_anchor: Bool
    var local_start: Vec3
    var local_apex: Vec3
    var local_end: Vec3
    var local_hand_l: Vec3
    var local_hand_r: Vec3
    var local_foot: Vec3
    # Transient exit-frame handoff flag so TraversalPlugin defers clearing `kc.parkour_override`
    # past `flint.physics.fixed_step` (preventing KCC double-`dt` step on maneuver exit).
    var defer_override_clear: Bool

    def __init__(out self, cfg: ParkourConfig = ParkourConfig()):
        self.cfg = cfg
        self.active = False
        self.action = PARKOUR_NONE
        self.elapsed_sec = 0.0
        self.duration_sec = 0.5
        self.start_pos = Vec3()
        self.apex_pos = Vec3()
        self.end_pos = Vec3()
        self.facing_dir = Vec3(0.0, 0.0, 1.0)
        self.hand_target_l = Vec3()
        self.hand_target_r = Vec3()
        self.foot_target = Vec3()
        self.wall_normal = Vec3(0.0, 1.0, 0.0)
        self.wall_tangent = Vec3(0.0, 0.0, 1.0)
        self.has_obstacle_bounds = False
        self.obstacle_top_y = 0.0
        self.obstacle_front_s = 0.0
        self.obstacle_back_s = 0.0
        self.up_vec = Vec3(0.0, 1.0, 0.0)
        self.anchor_body_id = -1
        self.has_local_anchor = False
        self.local_start = Vec3()
        self.local_apex = Vec3()
        self.local_end = Vec3()
        self.local_hand_l = Vec3()
        self.local_hand_r = Vec3()
        self.local_foot = Vec3()
        self.defer_override_clear = False

    def _has_headroom(self, physics: PhysicsWorld, stand_foot: Vec3, kcc: CharacterController) -> Bool:
        """Swept-sphere headroom verification along arbitrary `kcc.cfg.up`."""
        var up = _safe_up_vec(kcc.cfg.up)
        var cap_r = max(Float32(0.05), kcc.cfg.radius * Float32(0.85))
        var cap_h = (kcc.cfg.half_height + kcc.cfg.radius) * Float32(2.0)
        var orig = stand_foot + up * (cap_r + Float32(0.05))
        var travel = max(Float32(0.05), cap_h - Float32(2.0) * cap_r - Float32(0.08))
        var hit = physics.shapecast_sphere(orig, cap_r, up * travel, kcc.cfg.filter, kcc.cfg.ignore_body_id)
        return not hit.hit

    def probe_environment(
        self,
        physics: PhysicsWorld,
        kcc: CharacterController,
        forward_in: Vec3,
    ) -> ParkourProbeResult:
        """Probes `physics` around `kcc` along arbitrary `kcc.cfg.up` using swept-sphere
        casts to detect vaultable obstacles, climbable ledges, and airborne wall-run surfaces,
        recording `anchor_body_id` and `up_vec`."""
        var res = ParkourProbeResult()
        var up = _safe_up_vec(kcc.cfg.up)
        var down = up * Float32(-1.0)
        res.up_vec = up
        var fwd = _safe_horiz(forward_in, up)
        var right = fwd.cross(up).normalized()
        var foot = kcc.foot_position()
        var foot_u = foot.dot(up)
        var cap_center_offset = kcc.cfg.half_height + kcc.cfg.radius
        var probe_r = min(Float32(0.10), max(Float32(0.03), kcc.cfg.radius * Float32(0.28)))
        var fwd_dist = self.cfg.forward_probe_dist + kcc.cfg.radius

        # 1. Forward obstacle wall probe (swept sphere at waist level)
        var waist_orig = foot + up * (self.cfg.min_vault_height + Float32(0.15))
        var waist_hit = physics.shapecast_sphere(
            waist_orig, probe_r, fwd * fwd_dist, kcc.cfg.filter, kcc.cfg.ignore_body_id
        )

        if waist_hit.hit and abs(_resolve_hit_normal(physics, waist_hit, fwd).dot(up)) <= self.cfg.max_wall_normal_y:
            res.anchor_body_id = waist_hit.body_id
            # Cast downward along `-up` just past the front face to find the obstacle top surface
            var lip_base = waist_hit.point + fwd * Float32(0.22)
            var lip_rel_u = (lip_base - foot).dot(up)
            var top_cast_h = self.cfg.max_ledge_height + Float32(0.35)
            var top_orig = lip_base + up * (top_cast_h - lip_rel_u)
            var top_hit = physics.shapecast_sphere(
                top_orig,
                probe_r,
                down * (self.cfg.max_ledge_height + Float32(0.45)),
                kcc.cfg.filter,
                kcc.cfg.ignore_body_id,
            )
            var top_n = _resolve_hit_normal(physics, top_hit, down) if top_hit.hit else Vec3()
            if top_hit.hit and top_n.dot(up) >= self.cfg.min_walkable_normal_y:
                var top_u = top_hit.point.dot(up)
                var obs_h = top_u - foot_u

                # 1a. Check VAULT: waist-high thin obstacle with clear landing on the far side
                if obs_h >= self.cfg.min_vault_height and obs_h <= self.cfg.max_vault_height:
                    var far_dist = self.cfg.max_vault_depth + kcc.cfg.radius + Float32(0.35)
                    var far_base = waist_hit.point + fwd * far_dist
                    var far_orig = far_base + up * ((top_u + Float32(0.6)) - far_base.dot(up))
                    var far_hit = physics.shapecast_sphere(
                        far_orig,
                        probe_r,
                        down * (obs_h + Float32(1.4)),
                        kcc.cfg.filter,
                        kcc.cfg.ignore_body_id,
                    )
                    var far_u = far_hit.point.dot(up) if far_hit.hit else foot_u
                    var far_clear = (not far_hit.hit) or (far_u < top_u - Float32(0.25))
                    var land_foot = far_base + up * (far_u - far_base.dot(up))
                    if (
                        far_clear
                        and self._has_headroom(physics, top_hit.point, kcc)
                        and self._has_headroom(physics, land_foot, kcc)
                    ):
                        var span = _obstacle_span_along_dir(physics, waist_hit, fwd, self.cfg.max_vault_depth)
                        var s_front = span[0]
                        var s_back = max(
                            s_front + Float32(0.05),
                            min(span[1], far_base.dot(fwd) - kcc.cfg.radius),
                        )
                        var end_pos = land_foot + up * cap_center_offset
                        var mid_s = Float32(0.5) * (s_front + s_back)
                        var mid_lat = top_hit.point + fwd * (mid_s - top_hit.point.dot(fwd))
                        var mid_u = top_u + Float32(0.25) + cap_center_offset
                        var mid_target = mid_lat + up * (mid_u - mid_lat.dot(up))
                        var chord_mid = (kcc.pos + end_pos) * Float32(0.5)
                        res.action = PARKOUR_VAULT
                        res.detected = True
                        res.anchor_body_id = far_hit.body_id if far_hit.hit else -1
                        res.start_pos = kcc.pos
                        res.apex_pos = mid_target * Float32(2.0) - chord_mid
                        res.end_pos = end_pos
                        res.hand_target_l = top_hit.point - right * Float32(0.26)
                        res.hand_target_r = top_hit.point + right * Float32(0.26)
                        res.foot_target = land_foot
                        res.surface_normal = top_n
                        res.wall_tangent = fwd
                        res.obstacle_height = obs_h
                        res.obstacle_depth = s_back - s_front
                        res.duration_sec = self.cfg.vault_duration
                        res.has_obstacle_bounds = True
                        res.obstacle_top_y = top_u
                        res.obstacle_front_s = s_front
                        res.obstacle_back_s = s_back
                        return res

                # 1b. Check LEDGE MANTLE: chest/overhead ledge with walkable top & headroom
                if obs_h >= self.cfg.min_ledge_height and obs_h <= self.cfg.max_ledge_height:
                    var stand_foot = top_hit.point + fwd * (kcc.cfg.radius + Float32(0.18))
                    if self._has_headroom(physics, stand_foot, kcc):
                        var span = _obstacle_span_along_dir(
                            physics, waist_hit, fwd, kcc.cfg.radius * Float32(2.0) + Float32(0.5)
                        )
                        var end_pos = stand_foot + up * cap_center_offset
                        var apex_base = waist_hit.point - fwd * (kcc.cfg.radius + Float32(0.10))
                        var mid_u = top_u + cap_center_offset + Float32(0.05)
                        var apex_u = max(
                            top_u + cap_center_offset + Float32(0.15),
                            Float32(2.0) * mid_u - Float32(0.5) * (kcc.pos.dot(up) + end_pos.dot(up)),
                        )
                        res.action = PARKOUR_LEDGE_MANTLE
                        res.detected = True
                        res.start_pos = kcc.pos
                        res.apex_pos = apex_base + up * (apex_u - apex_base.dot(up))
                        res.end_pos = end_pos
                        res.hand_target_l = top_hit.point - right * Float32(0.28)
                        res.hand_target_r = top_hit.point + right * Float32(0.28)
                        res.foot_target = stand_foot
                        res.surface_normal = top_n
                        res.wall_tangent = fwd
                        res.obstacle_height = obs_h
                        res.obstacle_depth = Float32(0.0)
                        res.duration_sec = self.cfg.mantle_duration
                        res.has_obstacle_bounds = True
                        res.obstacle_top_y = top_u
                        res.obstacle_front_s = span[0]
                        res.obstacle_back_s = max(span[1], stand_foot.dot(fwd) + kcc.cfg.radius + Float32(0.2))
                        return res

        # 2. High ledge probe (when waist cast passed under an overhang or chest cast catches tall ledge)
        var chest_orig = foot + up * (self.cfg.min_ledge_height + Float32(0.25))
        var chest_hit = physics.shapecast_sphere(
            chest_orig, probe_r, fwd * fwd_dist, kcc.cfg.filter, kcc.cfg.ignore_body_id
        )
        if chest_hit.hit and abs(_resolve_hit_normal(physics, chest_hit, fwd).dot(up)) <= self.cfg.max_wall_normal_y:
            res.anchor_body_id = chest_hit.body_id
            var lip_base = chest_hit.point + fwd * Float32(0.22)
            var top_cast_h = self.cfg.max_ledge_height + Float32(0.35)
            var top_orig = lip_base + up * (top_cast_h - (lip_base - foot).dot(up))
            var top_hit = physics.shapecast_sphere(
                top_orig,
                probe_r,
                down * (self.cfg.max_ledge_height + Float32(0.45)),
                kcc.cfg.filter,
                kcc.cfg.ignore_body_id,
            )
            var top_n2 = _resolve_hit_normal(physics, top_hit, down) if top_hit.hit else Vec3()
            if top_hit.hit and top_n2.dot(up) >= self.cfg.min_walkable_normal_y:
                var top_u = top_hit.point.dot(up)
                var obs_h = top_u - foot_u
                if obs_h >= self.cfg.min_ledge_height and obs_h <= self.cfg.max_ledge_height:
                    var stand_foot = top_hit.point + fwd * (kcc.cfg.radius + Float32(0.18))
                    if self._has_headroom(physics, stand_foot, kcc):
                        var span = _obstacle_span_along_dir(
                            physics, chest_hit, fwd, kcc.cfg.radius * Float32(2.0) + Float32(0.5)
                        )
                        var end_pos = stand_foot + up * cap_center_offset
                        var apex_base = chest_hit.point - fwd * (kcc.cfg.radius + Float32(0.10))
                        var mid_u = top_u + cap_center_offset + Float32(0.05)
                        var apex_u = max(
                            top_u + cap_center_offset + Float32(0.15),
                            Float32(2.0) * mid_u - Float32(0.5) * (kcc.pos.dot(up) + end_pos.dot(up)),
                        )
                        res.action = PARKOUR_LEDGE_MANTLE
                        res.detected = True
                        res.start_pos = kcc.pos
                        res.apex_pos = apex_base + up * (apex_u - apex_base.dot(up))
                        res.end_pos = end_pos
                        res.hand_target_l = top_hit.point - right * Float32(0.28)
                        res.hand_target_r = top_hit.point + right * Float32(0.28)
                        res.foot_target = stand_foot
                        res.surface_normal = top_n2
                        res.wall_tangent = fwd
                        res.obstacle_height = obs_h
                        res.duration_sec = self.cfg.mantle_duration
                        res.has_obstacle_bounds = True
                        res.obstacle_top_y = top_u
                        res.obstacle_front_s = span[0]
                        res.obstacle_back_s = max(span[1], stand_foot.dot(fwd) + kcc.cfg.radius + Float32(0.2))
                        return res

        # 3. Wall-run lateral swept-sphere probe (when airborne with sufficient tangential speed)
        var horiz_vel = kcc.velocity - up * kcc.velocity.dot(up)
        var horiz_speed = horiz_vel.length()
        if (not kcc.grounded) and horiz_speed >= self.cfg.wall_run_min_speed:
            var wall_dist = self.cfg.wall_run_probe_dist + kcc.cfg.radius
            for side in range(2):
                var probe_dir = right if side == 0 else (right * Float32(-1.0))
                var w_hit = physics.shapecast_sphere(
                    kcc.pos, probe_r, probe_dir * wall_dist, kcc.cfg.filter, kcc.cfg.ignore_body_id
                )
                var w_nrm = _resolve_hit_normal(physics, w_hit, probe_dir) if w_hit.hit else up
                if w_hit.hit and abs(w_nrm.dot(up)) <= self.cfg.max_wall_normal_y:
                    res.anchor_body_id = w_hit.body_id
                    var wn = _safe_horiz(w_nrm, up)
                    # Tangent along wall aligned with character forward direction
                    var tang = up.cross(wn).normalized()
                    if tang.dot(fwd) < Float32(0.0):
                        tang = tang * Float32(-1.0)
                    var run_dist = max(horiz_speed, self.cfg.wall_run_speed) * self.cfg.wall_run_max_duration
                    var anchor = w_hit.point + wn * (kcc.cfg.radius + Float32(0.08))
                    res.action = PARKOUR_WALL_RUN_RIGHT if side == 0 else PARKOUR_WALL_RUN_LEFT
                    res.detected = True
                    res.start_pos = anchor
                    res.apex_pos = anchor + tang * (run_dist * Float32(0.5)) + up * Float32(0.45)
                    res.end_pos = anchor + tang * run_dist + up * Float32(0.05)
                    res.hand_target_l = w_hit.point
                    res.hand_target_r = w_hit.point
                    res.foot_target = w_hit.point - up * Float32(0.45)
                    res.surface_normal = wn
                    res.wall_tangent = tang
                    res.duration_sec = self.cfg.wall_run_max_duration
                    return res

        return res

    def begin_action(mut self, probe: ParkourProbeResult) -> Bool:
        if not probe.detected or probe.action == PARKOUR_NONE:
            return False
        self.active = True
        self.defer_override_clear = False
        self.action = probe.action
        self.elapsed_sec = 0.0
        self.duration_sec = max(Float32(0.1), probe.duration_sec)
        self.up_vec = _safe_up_vec(probe.up_vec)
        self.anchor_body_id = probe.anchor_body_id
        self.has_local_anchor = False
        self.start_pos = probe.start_pos
        self.apex_pos = probe.apex_pos
        self.end_pos = probe.end_pos
        self.facing_dir = _safe_horiz(probe.wall_tangent, self.up_vec)
        self.hand_target_l = probe.hand_target_l
        self.hand_target_r = probe.hand_target_r
        self.foot_target = probe.foot_target
        self.wall_normal = probe.surface_normal
        self.wall_tangent = probe.wall_tangent
        if probe.has_obstacle_bounds:
            self.has_obstacle_bounds = True
            self.obstacle_top_y = probe.obstacle_top_y
            self.obstacle_front_s = probe.obstacle_front_s
            self.obstacle_back_s = max(probe.obstacle_front_s, probe.obstacle_back_s)
        elif (
            (probe.action == PARKOUR_VAULT or probe.action == PARKOUR_LEDGE_MANTLE)
            and probe.obstacle_height > Float32(0.0)
        ):
            var lip = (probe.hand_target_l + probe.hand_target_r) * Float32(0.5)
            var lip_s = lip.dot(self.facing_dir)
            self.has_obstacle_bounds = True
            self.obstacle_top_y = lip.dot(self.up_vec)
            self.obstacle_front_s = lip_s - Float32(0.22)
            var depth = (
                max(Float32(0.25), probe.obstacle_depth)
                if probe.action == PARKOUR_VAULT
                else max(Float32(0.5), probe.end_pos.dot(self.facing_dir) - self.obstacle_front_s + Float32(0.5))
            )
            self.obstacle_back_s = self.obstacle_front_s + depth
        else:
            self.has_obstacle_bounds = False
            self.obstacle_top_y = Float32(0.0)
            self.obstacle_front_s = Float32(0.0)
            self.obstacle_back_s = Float32(0.0)
        return True

    def _capture_local_anchor_from_world(mut self, physics: PhysicsWorld):
        """Captures current world-space Bezier & IK targets into `self.anchor_body_id`'s
        body-local frame so `sync_anchor_frame` preserves dynamic steering updates."""
        if self.anchor_body_id >= 0:
            var slot = physics.find_slot_by_id(self.anchor_body_id)
            if slot >= 0 and slot < len(physics.bodies) and physics.bodies[slot].active:
                var bp = physics.bodies[slot].pos
                var inv_q = physics.bodies[slot].rot.conjugate()
                self.local_start = inv_q.rotate(self.start_pos - bp)
                self.local_apex = inv_q.rotate(self.apex_pos - bp)
                self.local_end = inv_q.rotate(self.end_pos - bp)
                self.local_hand_l = inv_q.rotate(self.hand_target_l - bp)
                self.local_hand_r = inv_q.rotate(self.hand_target_r - bp)
                self.local_foot = inv_q.rotate(self.foot_target - bp)
                self.has_local_anchor = True
                return
        self.has_local_anchor = False

    def begin_action_on_body(mut self, probe: ParkourProbeResult, physics: PhysicsWorld) -> Bool:
        """Starts parkour action and captures body-local Bezier/IK control points in
        `probe.anchor_body_id`'s frame so the maneuver rides moving/rotating platforms."""
        if not self.begin_action(probe):
            return False
        self._capture_local_anchor_from_world(physics)
        return True

    def sync_anchor_frame(mut self, physics: PhysicsWorld):
        """Re-projects body-local Bezier & IK targets into world space when anchored to a
        moving or rotating platform body."""
        if not self.has_local_anchor or self.anchor_body_id < 0:
            return
        var slot = physics.find_slot_by_id(self.anchor_body_id)
        if slot < 0 or not physics.bodies[slot].active:
            return
        var bp = physics.bodies[slot].pos
        var bq = physics.bodies[slot].rot
        self.start_pos = bp + bq.rotate(self.local_start)
        self.apex_pos = bp + bq.rotate(self.local_apex)
        self.end_pos = bp + bq.rotate(self.local_end)
        self.hand_target_l = bp + bq.rotate(self.local_hand_l)
        self.hand_target_r = bp + bq.rotate(self.local_hand_r)
        self.foot_target = bp + bq.rotate(self.local_foot)

    def sample_at_progress(self, progress_in: Float32) -> ParkourTrajectorySample:
        """Evaluates quadratic Bezier trajectory and active-PD/IK blend weights at `progress in [0, 1]`."""
        var s = ParkourTrajectorySample()
        if not self.active or self.action == PARKOUR_NONE:
            return s
        var u = _clamp01(progress_in)
        var t = _smoothstep01(u) if self.action != PARKOUR_WALL_RUN_LEFT and self.action != PARKOUR_WALL_RUN_RIGHT else u
        var omt = Float32(1.0) - t
        # Quadratic Bezier: B(t) = (1-t)^2 P0 + 2(1-t)t P1 + t^2 P2
        var pos = (
            self.start_pos * (omt * omt)
            + self.apex_pos * (Float32(2.0) * omt * t)
            + self.end_pos * (t * t)
        )
        # Derivative B'(t) / duration_sec
        var dB = (self.apex_pos - self.start_pos) * (Float32(2.0) * omt) + (self.end_pos - self.apex_pos) * (Float32(2.0) * t)
        var dt_du = Float32(6.0) * u * (Float32(1.0) - u) if (self.action == PARKOUR_LEDGE_MANTLE or self.action == PARKOUR_VAULT) else Float32(1.0)
        var vel = dB * (dt_du / max(Float32(0.05), self.duration_sec))

        # Active-PD blend curve: softer compliance mid-maneuver (0.35), crisp stiffness at launch & landing (1.0)
        var mid_bell = Float32(4.0) * u * (Float32(1.0) - u)
        s.active = True
        s.action = self.action
        s.progress = u
        s.position = pos
        s.velocity = vel
        s.facing_dir = self.facing_dir
        s.active_pd_blend_weight = max(Float32(0.25), Float32(1.0) - mid_bell * Float32(0.65))
        s.active_pd_motor_scale = Float32(0.65) + Float32(0.35) * (Float32(1.0) - mid_bell)
        if self.action == PARKOUR_LEDGE_MANTLE or self.action == PARKOUR_VAULT:
            s.hand_ik_weight = mid_bell
            s.foot_ik_weight = _smoothstep01(max(Float32(0.0), (u - Float32(0.6)) / Float32(0.4)))
            s.wall_tilt_rad = Float32(0.0)
        else:
            s.hand_ik_weight = Float32(0.3) * mid_bell
            s.foot_ik_weight = Float32(0.85) * mid_bell
            var sign = Float32(1.0) if self.action == PARKOUR_WALL_RUN_RIGHT else Float32(-1.0)
            s.wall_tilt_rad = sign * Float32(0.32) * mid_bell
        return s

    def _clamp_obstacle_clearance(
        self,
        pos: Vec3,
        kcc: CharacterController,
        prog: Float32,
    ) -> Vec3:
        """Prevents Bezier vault/mantle samples from placing `kcc.pos` inside the probed
        obstacle bounds using exact capsule-vs-obstacle minimum translation clearance."""
        if not (isfinite(pos.x) and isfinite(pos.y) and isfinite(pos.z)):
            return kcc.pos
        if not self.has_obstacle_bounds:
            return pos
        if self.action != PARKOUR_VAULT and self.action != PARKOUR_LEDGE_MANTLE:
            return pos

        var up = _safe_up_vec(self.up_vec)
        var fwd = _safe_horiz(self.facing_dir, up)
        var s = pos.dot(fwd)
        var r = max(Float32(0.05), kcc.cfg.radius)
        var skin = max(Float32(0.0), kcc.cfg.skin_width) if prog < Float32(0.98) else Float32(0.0)
        var r_clear = r + skin

        var s_front = self.obstacle_front_s
        var s_back = max(s_front, self.obstacle_back_s)
        var s_clamped = max(s_front, min(s_back, s))
        var ds = abs(s - s_clamped)
        if ds >= r_clear:
            return pos

        var min_u = (
            self.obstacle_top_y
            + kcc.cfg.half_height
            + sqrt(max(Float32(0.0), r_clear * r_clear - ds * ds))
        )
        var pos_u = pos.dot(up)
        if pos_u >= min_u:
            return pos

        var pen_v = min_u - pos_u
        if s < s_front:
            var pen_h = (s + r_clear) - s_front
            if pen_h > Float32(0.0) and pen_h < pen_v:
                return pos - fwd * pen_h
        elif self.action == PARKOUR_VAULT and s > s_back:
            var pen_h = s_back - (s - r_clear)
            if pen_h > Float32(0.0) and pen_h < pen_v:
                return pos + fwd * pen_h

        return pos + up * pen_v

    def step(mut self, dt_sec: Float32, mut kcc: CharacterController) -> ParkourTrajectorySample:
        """Advances active parkour maneuver and updates `CharacterController` pose/velocity
        while enforcing safe clearance against the probed obstacle bounds."""
        if not self.active:
            return ParkourTrajectorySample()
        var up = _safe_up_vec(self.up_vec)
        var dt = max(Float32(0.0), min(Float32(0.25), dt_sec if isfinite(dt_sec) else Float32(0.0)))
        self.elapsed_sec += dt
        var prog = _clamp01(self.elapsed_sec / max(Float32(0.05), self.duration_sec))
        var sample = self.sample_at_progress(prog)
        var safe_pos = self._clamp_obstacle_clearance(sample.position, kcc, prog)
        var safe_vel = sample.velocity if (
            isfinite(sample.velocity.x) and isfinite(sample.velocity.y) and isfinite(sample.velocity.z)
        ) else Vec3()
        sample.position = safe_pos
        sample.velocity = safe_vel
        kcc.pos = safe_pos
        kcc.velocity = safe_vel
        kcc.vertical_vel = safe_vel.dot(up)
        if prog >= Float32(1.0):
            var is_vm = (self.action == PARKOUR_LEDGE_MANTLE or self.action == PARKOUR_VAULT)
            self.active = False
            self.action = PARKOUR_NONE
            kcc.grounded = is_vm
            kcc.on_steep_slope = False
            kcc.stepped_up = False
            kcc.hit_wall = False
            kcc.hit_ceiling = False
            kcc.platform_velocity = Vec3()
            if is_vm:
                kcc.ground_normal = up
                kcc.vertical_vel = Float32(0.0)
                kcc.velocity = safe_vel - up * safe_vel.dot(up)
                sample.velocity = kcc.velocity
            else:
                kcc.ground_body_id = -1
                kcc.has_ground_frame = False
            sample.active = False
            sample.action = PARKOUR_NONE
            sample.wall_tilt_rad = Float32(0.0)
        return sample

    def step(
        mut self,
        dt_sec: Float32,
        mut kcc: CharacterController,
        physics: PhysicsWorld,
    ) -> ParkourTrajectorySample:
        """Physics-swept overload of `step`, preventing teleportation through solid obstacles."""
        return self.step_with_physics(dt_sec, kcc, physics)

    def step_with_physics(
        mut self,
        dt_sec: Float32,
        mut kcc: CharacterController,
        physics: PhysicsWorld,
    ) -> ParkourTrajectorySample:
        """Advances active parkour maneuver with swept capsule collision checks along the
        Bezier trajectory (preventing teleportation through solid obstacles) and per-tick
        lateral wall-continuation raycasts during wall-runs."""
        if not self.active:
            return ParkourTrajectorySample()

        self.sync_anchor_frame(physics)
        var up = _safe_up_vec(kcc.cfg.up)
        self.up_vec = up
        var dt = max(Float32(0.0), min(Float32(0.25), dt_sec if isfinite(dt_sec) else Float32(0.0)))
        var dur = max(Float32(0.05), self.duration_sec)
        var prev_prog = _clamp01(self.elapsed_sec / dur)
        var next_elapsed = self.elapsed_sec + dt
        var next_prog = _clamp01(next_elapsed / dur)
        var is_wall_run = (
            self.action == PARKOUR_WALL_RUN_LEFT or self.action == PARKOUR_WALL_RUN_RIGHT
        )
        var is_vault_or_mantle = (
            self.action == PARKOUR_VAULT or self.action == PARKOUR_LEDGE_MANTLE
        )

        var sample = self.sample_at_progress(next_prog)
        var final_target = self._clamp_obstacle_clearance(sample.position, kcc, next_prog)
        var total_dist = (final_target - kcc.pos).length()
        var sub_step_max = max(Float32(0.15), kcc.cfg.radius * Float32(0.75))
        var substeps = 1
        if total_dist > sub_step_max and next_prog > prev_prog:
            substeps = min(8, Int(total_dist / sub_step_max) + 1)

        var cap_rot = _capsule_rot_from_up(kcc.cfg.up)
        var skin = max(Float32(0.005), kcc.cfg.skin_width)
        var cur_pos = kcc.pos
        var cur_prog = prev_prog
        var blocked = False
        var landed_early = False
        var hit_normal = Vec3(0.0, 1.0, 0.0)
        var hit_body_id = -1

        for si in range(substeps):
            var frac = Float32(si + 1) / Float32(substeps)
            var sub_prog = prev_prog + (next_prog - prev_prog) * frac
            var sub_sample = self.sample_at_progress(sub_prog)
            var sub_target = self._clamp_obstacle_clearance(sub_sample.position, kcc, sub_prog)
            var delta = sub_target - cur_pos
            var d_len = delta.length()
            if d_len <= Float32(1.0e-5):
                cur_prog = sub_prog
                continue

            var d_dir = delta * (Float32(1.0) / d_len)
            var hit = physics.shapecast_capsule(
                cur_pos,
                kcc.cfg.radius,
                kcc.cfg.half_height,
                cap_rot,
                delta,
                kcc.cfg.filter,
                kcc.cfg.ignore_body_id,
            )
            if not hit.hit:
                cur_pos = sub_target
                cur_prog = sub_prog
                continue

            var n_hit = hit.normal.normalized() if hit.normal.length_squared() > Float32(1.0e-8) else (d_dir * Float32(-1.0))
            var cos_inc = max(Float32(0.20), -d_dir.dot(n_hit))
            var pullback = skin / cos_inc
            var safe_d = max(Float32(0.0), hit.distance - pullback)
            if safe_d >= d_len - Float32(1.0e-4):
                cur_pos = cur_pos + d_dir * min(d_len, safe_d)
                cur_prog = sub_prog
                continue

            cur_pos = cur_pos + d_dir * safe_d
            cur_prog = cur_prog + (sub_prog - cur_prog) * _clamp01(safe_d / d_len)
            hit_normal = n_hit
            hit_body_id = hit.body_id

            if (
                is_vault_or_mantle
                and sub_prog >= Float32(0.75)
                and hit_normal.dot(up) >= self.cfg.min_walkable_normal_y
                and delta.dot(up) <= Float32(0.0)
            ):
                landed_early = True
            else:
                blocked = True
            break

        var safe_vel = sample.velocity if (
            isfinite(sample.velocity.x) and isfinite(sample.velocity.y) and isfinite(sample.velocity.z)
        ) else Vec3()

        if blocked:
            var vn = safe_vel.dot(hit_normal)
            if vn < Float32(0.0):
                safe_vel = safe_vel - hit_normal * vn
            self.elapsed_sec = cur_prog * dur
            self.active = False
            self.action = PARKOUR_NONE
            kcc.pos = cur_pos
            kcc.velocity = safe_vel
            kcc.vertical_vel = safe_vel.dot(up)
            kcc.grounded = hit_normal.dot(up) >= self.cfg.min_walkable_normal_y
            kcc.on_steep_slope = False
            kcc.stepped_up = False
            kcc.hit_wall = not kcc.grounded
            kcc.hit_ceiling = False
            kcc.platform_velocity = Vec3()
            kcc.has_ground_frame = False
            if kcc.grounded:
                kcc.ground_normal = hit_normal
                var blk_bid = hit_body_id if hit_body_id >= 0 else self.anchor_body_id
                kcc.ground_body_id = blk_bid
                if blk_bid >= 0:
                    var bslot = physics.find_slot_by_id(blk_bid)
                    if bslot >= 0 and bslot < len(physics.bodies) and physics.bodies[bslot].active:
                        kcc.ground_prev_pos = physics.bodies[bslot].pos
                        kcc.ground_prev_rot = physics.bodies[bslot].rot
                        kcc.has_ground_frame = True
            else:
                kcc.ground_body_id = -1
            sample.active = False
            sample.action = PARKOUR_NONE
            sample.wall_tilt_rad = Float32(0.0)
            sample.progress = cur_prog
            sample.position = cur_pos
            sample.velocity = safe_vel
            return sample

        if landed_early:
            self.elapsed_sec = dur
            self.active = False
            self.action = PARKOUR_NONE
            kcc.pos = cur_pos
            kcc.velocity = safe_vel - up * safe_vel.dot(up)
            kcc.vertical_vel = Float32(0.0)
            kcc.grounded = True
            kcc.on_steep_slope = False
            kcc.stepped_up = False
            kcc.hit_wall = False
            kcc.hit_ceiling = False
            kcc.platform_velocity = Vec3()
            kcc.ground_normal = hit_normal
            var land_bid = hit_body_id if hit_body_id >= 0 else self.anchor_body_id
            kcc.ground_body_id = land_bid
            kcc.has_ground_frame = False
            if land_bid >= 0:
                var aslot = physics.find_slot_by_id(land_bid)
                if aslot >= 0 and aslot < len(physics.bodies) and physics.bodies[aslot].active:
                    kcc.ground_prev_pos = physics.bodies[aslot].pos
                    kcc.ground_prev_rot = physics.bodies[aslot].rot
                    kcc.has_ground_frame = True
            sample.active = False
            sample.action = PARKOUR_NONE
            sample.wall_tilt_rad = Float32(0.0)
            sample.progress = Float32(1.0)
            sample.position = cur_pos
            sample.velocity = kcc.velocity
            return sample

        self.elapsed_sec = next_elapsed
        kcc.pos = cur_pos
        kcc.velocity = safe_vel
        kcc.vertical_vel = safe_vel.dot(up)
        sample.position = cur_pos
        sample.velocity = safe_vel
        if next_prog >= Float32(1.0):
            self.active = False
            self.action = PARKOUR_NONE
            kcc.grounded = is_vault_or_mantle
            kcc.on_steep_slope = False
            kcc.stepped_up = False
            kcc.hit_wall = False
            kcc.hit_ceiling = False
            kcc.platform_velocity = Vec3()
            kcc.has_ground_frame = False
            if is_vault_or_mantle:
                kcc.ground_normal = up
                kcc.vertical_vel = Float32(0.0)
                kcc.velocity = safe_vel - up * safe_vel.dot(up)
                sample.velocity = kcc.velocity
                kcc.ground_body_id = self.anchor_body_id
                if self.anchor_body_id >= 0:
                    var aslot = physics.find_slot_by_id(self.anchor_body_id)
                    if aslot >= 0 and aslot < len(physics.bodies) and physics.bodies[aslot].active:
                        kcc.ground_prev_pos = physics.bodies[aslot].pos
                        kcc.ground_prev_rot = physics.bodies[aslot].rot
                        kcc.has_ground_frame = True
            else:
                kcc.ground_body_id = -1
            sample.active = False
            sample.action = PARKOUR_NONE
            sample.wall_tilt_rad = Float32(0.0)

        if is_wall_run and self.active:
            # Verify wall still exists laterally beside character (swept sphere along -wall_normal)
            var to_wall = _safe_horiz(self.wall_normal * Float32(-1.0), up)
            var max_d = self.cfg.wall_run_probe_dist + kcc.cfg.radius + Float32(0.25)
            var probe_r = min(Float32(0.10), max(Float32(0.03), kcc.cfg.radius * Float32(0.28)))
            var cont_hit = physics.shapecast_sphere(
                kcc.pos, probe_r, to_wall * max_d, kcc.cfg.filter, kcc.cfg.ignore_body_id
            )
            var cont_nrm = (
                _resolve_hit_normal(physics, cont_hit, to_wall)
                if cont_hit.hit
                else up
            )
            if (not cont_hit.hit) or abs(cont_nrm.dot(up)) > self.cfg.max_wall_normal_y:
                # Wall ended or destroyed -> detach cleanly into airborne state
                self.active = False
                self.action = PARKOUR_NONE
                kcc.grounded = False
                kcc.on_steep_slope = False
                kcc.stepped_up = False
                kcc.hit_wall = False
                kcc.hit_ceiling = False
                kcc.platform_velocity = Vec3()
                kcc.ground_body_id = -1
                kcc.has_ground_frame = False
                sample.active = False
                sample.action = PARKOUR_NONE
                sample.wall_tilt_rad = Float32(0.0)
            else:
                # Dynamically update curved wall_normal & wall_tangent and steer remaining arc
                if cont_hit.body_id >= 0 and cont_hit.body_id != self.anchor_body_id:
                    self.anchor_body_id = cont_hit.body_id
                var new_nrm = _safe_horiz(cont_nrm, up)
                if new_nrm.length_squared() > Float32(0.25):
                    var new_tan = up.cross(new_nrm)
                    var nt_l = new_tan.length()
                    if nt_l > Float32(1.0e-5):
                        new_tan = new_tan * (Float32(1.0) / nt_l)
                        if new_tan.dot(self.wall_tangent) < Float32(0.0):
                            new_tan = new_tan * Float32(-1.0)
                        var old_tan = self.wall_tangent
                        self.wall_normal = new_nrm
                        self.wall_tangent = new_tan
                        sample.facing_dir = new_tan
                        # Re-aim remaining Bezier endpoint along the curved wall surface
                        if (new_tan - old_tan).length_squared() > Float32(1.0e-5):
                            var rem_t = max(Float32(0.0), Float32(1.0) - next_prog)
                            var rem_dist = (self.end_pos - cur_pos).length()
                            if rem_t > Float32(0.05) and rem_dist > Float32(0.05):
                                var target_surf = cont_hit.point + new_nrm * (kcc.cfg.radius + Float32(0.05))
                                var end_up = self.end_pos.dot(up)
                                var cur_up = target_surf.dot(up)
                                var next_end = target_surf + new_tan * rem_dist + up * (end_up - cur_up)
                                self.end_pos = next_end
                                self.apex_pos = (cur_pos + next_end) * Float32(0.5) + up * (Float32(0.15) * rem_t)
                self.hand_target_l = cont_hit.point
                self.hand_target_r = cont_hit.point
                self.foot_target = cont_hit.point - up * Float32(0.45)
                # Re-project updated world-space targets into anchor body's local frame so
                # `sync_anchor_frame` on the next tick preserves curved/multi-segment steering!
                if self.has_local_anchor or self.anchor_body_id >= 0:
                    self._capture_local_anchor_from_world(physics)
        return sample

    def apply_to_neural_inbetween(
        self,
        sample: ParkourTrajectorySample,
        mut neural: NeuralInbetweenComponent,
    ):
        """Drives `NeuralInbetweenComponent`'s active-PD blend, motor scale, and world-space hand/foot IK targets."""
        neural.ragdoll_blend_weight = sample.active_pd_blend_weight
        neural.active_pd_motor_scale = sample.active_pd_motor_scale
        neural.hand_ik_target_l = self.hand_target_l
        neural.hand_ik_target_r = self.hand_target_r
        neural.foot_ik_target = self.foot_target
        neural.hand_ik_weight = sample.hand_ik_weight
        neural.foot_ik_weight = sample.foot_ik_weight

    # SerializableComponent codecs (complete lossless cfg + trajectory + IK/wall vectors)
    def write_bin(self, mut out: BlobWriter):
        out.boolean(self.active)
        out.integer(self.action)
        out.f32(self.elapsed_sec)
        out.f32(self.duration_sec)
        out.vec3(self.start_pos)
        out.vec3(self.apex_pos)
        out.vec3(self.end_pos)
        out.vec3(self.facing_dir)
        out.vec3(self.hand_target_l)
        out.vec3(self.hand_target_r)
        out.vec3(self.foot_target)
        out.vec3(self.wall_normal)
        out.vec3(self.wall_tangent)
        out.f32(self.cfg.forward_probe_dist)
        out.f32(self.cfg.min_vault_height)
        out.f32(self.cfg.max_vault_height)
        out.f32(self.cfg.max_vault_depth)
        out.f32(self.cfg.min_ledge_height)
        out.f32(self.cfg.max_ledge_height)
        out.f32(self.cfg.wall_run_probe_dist)
        out.f32(self.cfg.wall_run_min_speed)
        out.f32(self.cfg.wall_run_max_duration)
        out.f32(self.cfg.wall_run_speed)
        out.f32(self.cfg.mantle_duration)
        out.f32(self.cfg.vault_duration)
        out.f32(self.cfg.min_walkable_normal_y)
        out.f32(self.cfg.max_wall_normal_y)
        out.boolean(self.has_obstacle_bounds)
        out.f32(self.obstacle_top_y)
        out.f32(self.obstacle_front_s)
        out.f32(self.obstacle_back_s)
        # v2: arbitrary up_vec & body-local moving-platform anchor frame
        out.vec3(self.up_vec)
        out.integer(self.anchor_body_id)
        out.boolean(self.has_local_anchor)
        out.vec3(self.local_start)
        out.vec3(self.local_apex)
        out.vec3(self.local_end)
        out.vec3(self.local_hand_l)
        out.vec3(self.local_hand_r)
        out.vec3(self.local_foot)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var p = Self()
        p.active = reader.boolean()
        p.action = reader.integer()
        p.elapsed_sec = max(Float32(0.0), reader.f32())
        p.duration_sec = max(Float32(0.05), reader.f32())
        p.start_pos = reader.vec3()
        p.apex_pos = reader.vec3()
        p.end_pos = reader.vec3()
        var raw_facing = reader.vec3()
        if reader.remaining() >= 60:
            p.hand_target_l = reader.vec3()
            p.hand_target_r = reader.vec3()
            p.foot_target = reader.vec3()
            p.wall_normal = reader.vec3()
            p.wall_tangent = reader.vec3()
        if reader.remaining() >= 56:
            p.cfg.forward_probe_dist = reader.f32()
            p.cfg.min_vault_height = reader.f32()
            p.cfg.max_vault_height = reader.f32()
            p.cfg.max_vault_depth = reader.f32()
            p.cfg.min_ledge_height = reader.f32()
            p.cfg.max_ledge_height = reader.f32()
            p.cfg.wall_run_probe_dist = reader.f32()
            p.cfg.wall_run_min_speed = reader.f32()
            p.cfg.wall_run_max_duration = reader.f32()
            p.cfg.wall_run_speed = reader.f32()
            p.cfg.mantle_duration = reader.f32()
            p.cfg.vault_duration = reader.f32()
            p.cfg.min_walkable_normal_y = reader.f32()
            p.cfg.max_wall_normal_y = reader.f32()
        if reader.remaining() >= 13:
            p.has_obstacle_bounds = reader.boolean()
            p.obstacle_top_y = reader.f32()
            p.obstacle_front_s = reader.f32()
            p.obstacle_back_s = reader.f32()
        if version >= 2 or reader.remaining() >= 93:
            p.up_vec = _safe_up_vec(reader.vec3())
            p.anchor_body_id = reader.integer()
            p.has_local_anchor = reader.boolean()
            p.local_start = reader.vec3()
            p.local_apex = reader.vec3()
            p.local_end = reader.vec3()
            p.local_hand_l = reader.vec3()
            p.local_hand_r = reader.vec3()
            p.local_foot = reader.vec3()
        p.facing_dir = _safe_horiz(raw_facing, p.up_vec)
        return p^

    def write_json(self) -> String:
        def _v3(v: Vec3) -> String:
            return "[" + String(Float64(v.x)) + "," + String(Float64(v.y)) + "," + String(Float64(v.z)) + "]"

        var s = String("{")
        s += '"active":' + ("true" if self.active else "false")
        s += ',"action":' + String(self.action)
        s += ',"elapsed_sec":' + String(Float64(self.elapsed_sec))
        s += ',"duration_sec":' + String(Float64(self.duration_sec))
        s += ',"start_pos":' + _v3(self.start_pos)
        s += ',"apex_pos":' + _v3(self.apex_pos)
        s += ',"end_pos":' + _v3(self.end_pos)
        s += ',"facing_dir":' + _v3(self.facing_dir)
        s += ',"hand_target_l":' + _v3(self.hand_target_l)
        s += ',"hand_target_r":' + _v3(self.hand_target_r)
        s += ',"foot_target":' + _v3(self.foot_target)
        s += ',"wall_normal":' + _v3(self.wall_normal)
        s += ',"wall_tangent":' + _v3(self.wall_tangent)
        s += ',"has_obstacle_bounds":' + ("true" if self.has_obstacle_bounds else "false")
        s += ',"obstacle_top_y":' + String(Float64(self.obstacle_top_y))
        s += ',"obstacle_front_s":' + String(Float64(self.obstacle_front_s))
        s += ',"obstacle_back_s":' + String(Float64(self.obstacle_back_s))
        s += ',"up_vec":' + _v3(self.up_vec)
        s += ',"anchor_body_id":' + String(self.anchor_body_id)
        s += ',"has_local_anchor":' + ("true" if self.has_local_anchor else "false")
        s += ',"local_start":' + _v3(self.local_start)
        s += ',"local_apex":' + _v3(self.local_apex)
        s += ',"local_end":' + _v3(self.local_end)
        s += ',"local_hand_l":' + _v3(self.local_hand_l)
        s += ',"local_hand_r":' + _v3(self.local_hand_r)
        s += ',"local_foot":' + _v3(self.local_foot)
        s += ',"cfg":{'
        s += '"forward_probe_dist":' + String(Float64(self.cfg.forward_probe_dist))
        s += ',"min_vault_height":' + String(Float64(self.cfg.min_vault_height))
        s += ',"max_vault_height":' + String(Float64(self.cfg.max_vault_height))
        s += ',"max_vault_depth":' + String(Float64(self.cfg.max_vault_depth))
        s += ',"min_ledge_height":' + String(Float64(self.cfg.min_ledge_height))
        s += ',"max_ledge_height":' + String(Float64(self.cfg.max_ledge_height))
        s += ',"wall_run_probe_dist":' + String(Float64(self.cfg.wall_run_probe_dist))
        s += ',"wall_run_min_speed":' + String(Float64(self.cfg.wall_run_min_speed))
        s += ',"wall_run_max_duration":' + String(Float64(self.cfg.wall_run_max_duration))
        s += ',"wall_run_speed":' + String(Float64(self.cfg.wall_run_speed))
        s += ',"mantle_duration":' + String(Float64(self.cfg.mantle_duration))
        s += ',"vault_duration":' + String(Float64(self.cfg.vault_duration))
        s += ',"min_walkable_normal_y":' + String(Float64(self.cfg.min_walkable_normal_y))
        s += ',"max_wall_normal_y":' + String(Float64(self.cfg.max_wall_normal_y))
        s += "}}"
        return s

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        def _rv3(d: JsonDocument, n: Int, fb: Vec3) -> Vec3:
            if n < 0 or d.array_size(n) < 3:
                return fb
            return Vec3(
                Float32(d.number(d.at(n, 0), Float64(fb.x))),
                Float32(d.number(d.at(n, 1), Float64(fb.y))),
                Float32(d.number(d.at(n, 2), Float64(fb.z))),
            )

        var p = Self()
        p.active = doc.boolean(doc.object_get(node, "active"), False)
        p.action = doc.integer(doc.object_get(node, "action"), PARKOUR_NONE)
        p.elapsed_sec = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "elapsed_sec"), 0.0)))
        p.duration_sec = max(Float32(0.05), Float32(doc.number(doc.object_get(node, "duration_sec"), 0.5)))
        p.up_vec = _safe_up_vec(_rv3(doc, doc.object_get(node, "up_vec"), Vec3(0.0, 1.0, 0.0)))
        p.anchor_body_id = doc.integer(doc.object_get(node, "anchor_body_id"), -1)
        p.has_local_anchor = doc.boolean(doc.object_get(node, "has_local_anchor"), False)
        p.local_start = _rv3(doc, doc.object_get(node, "local_start"), Vec3())
        p.local_apex = _rv3(doc, doc.object_get(node, "local_apex"), Vec3())
        p.local_end = _rv3(doc, doc.object_get(node, "local_end"), Vec3())
        p.local_hand_l = _rv3(doc, doc.object_get(node, "local_hand_l"), Vec3())
        p.local_hand_r = _rv3(doc, doc.object_get(node, "local_hand_r"), Vec3())
        p.local_foot = _rv3(doc, doc.object_get(node, "local_foot"), Vec3())
        p.start_pos = _rv3(doc, doc.object_get(node, "start_pos"), Vec3())
        p.apex_pos = _rv3(doc, doc.object_get(node, "apex_pos"), Vec3())
        p.end_pos = _rv3(doc, doc.object_get(node, "end_pos"), Vec3())
        p.facing_dir = _safe_horiz(_rv3(doc, doc.object_get(node, "facing_dir"), Vec3(0.0, 0.0, 1.0)), p.up_vec)
        p.hand_target_l = _rv3(doc, doc.object_get(node, "hand_target_l"), Vec3())
        p.hand_target_r = _rv3(doc, doc.object_get(node, "hand_target_r"), Vec3())
        p.foot_target = _rv3(doc, doc.object_get(node, "foot_target"), Vec3())
        p.wall_normal = _rv3(doc, doc.object_get(node, "wall_normal"), p.up_vec)
        p.wall_tangent = _rv3(doc, doc.object_get(node, "wall_tangent"), Vec3(0.0, 0.0, 1.0))
        p.has_obstacle_bounds = doc.boolean(doc.object_get(node, "has_obstacle_bounds"), False)
        p.obstacle_top_y = Float32(doc.number(doc.object_get(node, "obstacle_top_y"), 0.0))
        p.obstacle_front_s = Float32(doc.number(doc.object_get(node, "obstacle_front_s"), 0.0))
        p.obstacle_back_s = Float32(doc.number(doc.object_get(node, "obstacle_back_s"), 0.0))
        var cn = doc.object_get(node, "cfg")
        if cn >= 0:
            p.cfg.forward_probe_dist = Float32(doc.number(doc.object_get(cn, "forward_probe_dist"), 1.15))
            p.cfg.min_vault_height = Float32(doc.number(doc.object_get(cn, "min_vault_height"), 0.50))
            p.cfg.max_vault_height = Float32(doc.number(doc.object_get(cn, "max_vault_height"), 1.35))
            p.cfg.max_vault_depth = Float32(doc.number(doc.object_get(cn, "max_vault_depth"), 1.15))
            p.cfg.min_ledge_height = Float32(doc.number(doc.object_get(cn, "min_ledge_height"), 1.15))
            p.cfg.max_ledge_height = Float32(doc.number(doc.object_get(cn, "max_ledge_height"), 2.65))
            p.cfg.wall_run_probe_dist = Float32(doc.number(doc.object_get(cn, "wall_run_probe_dist"), 0.90))
            p.cfg.wall_run_min_speed = Float32(doc.number(doc.object_get(cn, "wall_run_min_speed"), 3.0))
            p.cfg.wall_run_max_duration = Float32(doc.number(doc.object_get(cn, "wall_run_max_duration"), 1.40))
            p.cfg.wall_run_speed = Float32(doc.number(doc.object_get(cn, "wall_run_speed"), 6.5))
            p.cfg.mantle_duration = Float32(doc.number(doc.object_get(cn, "mantle_duration"), 0.52))
            p.cfg.vault_duration = Float32(doc.number(doc.object_get(cn, "vault_duration"), 0.40))
            p.cfg.min_walkable_normal_y = Float32(doc.number(doc.object_get(cn, "min_walkable_normal_y"), 0.70))
            p.cfg.max_wall_normal_y = Float32(doc.number(doc.object_get(cn, "max_wall_normal_y"), 0.28))
        return p^
