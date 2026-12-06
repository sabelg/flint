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
from flint.core.math import Vec3
from flint.ecs.world import Component, STORAGE_TABLE, comp_hash64
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.scene.transform_hierarchy import SerializableComponent
from flint.assets.json import JsonDocument
from flint.physics.world import BODY_SHAPE_BOX, PhysicsWorld, SceneCastHit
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
def _safe_horiz(v: Vec3) -> Vec3:
    var h = Vec3(v.x, Float32(0.0), v.z)
    var l2 = h.length_squared()
    if not isfinite(l2) or l2 <= Float32(1.0e-6):
        return Vec3(Float32(0.0), Float32(0.0), Float32(1.0))
    return h * (Float32(1.0) / sqrt(l2))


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
    comptime SCHEMA_VERSION: Int = 1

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

    def _has_headroom(self, physics: PhysicsWorld, stand_foot: Vec3, kcc: CharacterController) -> Bool:
        var cap_h = (kcc.cfg.half_height + kcc.cfg.radius) * Float32(2.0)
        var orig = stand_foot + Vec3(Float32(0.0), Float32(0.12), Float32(0.0))
        var hit = physics.raycast(orig, Vec3(0.0, 1.0, 0.0), cap_h - Float32(0.15), kcc.cfg.filter, kcc.cfg.ignore_body_id)
        return not hit.hit

    def probe_environment(
        self,
        physics: PhysicsWorld,
        kcc: CharacterController,
        forward_in: Vec3,
    ) -> ParkourProbeResult:
        """Probes `physics` around `kcc` to detect vaultable obstacles, climbable ledges,
        and airborne wall-run surfaces."""
        var res = ParkourProbeResult()
        var fwd = _safe_horiz(forward_in)
        var up = Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
        var right = fwd.cross(up).normalized()
        var foot = kcc.foot_position()
        var cap_center_offset = kcc.cfg.half_height + kcc.cfg.radius

        # 1. Forward obstacle wall probe (waist & chest levels)
        var waist_orig = foot + up * (self.cfg.min_vault_height + Float32(0.15))
        var waist_hit = physics.raycast(
            waist_orig, fwd, self.cfg.forward_probe_dist + kcc.cfg.radius, kcc.cfg.filter, kcc.cfg.ignore_body_id
        )

        if waist_hit.hit and abs(_resolve_hit_normal(physics, waist_hit, fwd).y) <= self.cfg.max_wall_normal_y:
            # Cast downward just past the front face to find the obstacle top surface
            var lip_xz = waist_hit.point + fwd * Float32(0.22)
            var top_cast_y = foot.y + self.cfg.max_ledge_height + Float32(0.35)
            var top_hit = physics.raycast(
                Vec3(lip_xz.x, top_cast_y, lip_xz.z),
                Vec3(0.0, -1.0, 0.0),
                self.cfg.max_ledge_height + Float32(0.45),
                kcc.cfg.filter,
                kcc.cfg.ignore_body_id,
            )
            var top_n = _resolve_hit_normal(physics, top_hit, Vec3(0.0, -1.0, 0.0)) if top_hit.hit else Vec3()
            if top_hit.hit and top_n.y >= self.cfg.min_walkable_normal_y:
                var obs_h = top_hit.point.y - foot.y

                # 1a. Check VAULT: waist-high thin obstacle with clear landing on the far side
                if obs_h >= self.cfg.min_vault_height and obs_h <= self.cfg.max_vault_height:
                    var far_dist = self.cfg.max_vault_depth + kcc.cfg.radius + Float32(0.35)
                    var far_probe_xz = waist_hit.point + fwd * far_dist
                    var far_hit = physics.raycast(
                        Vec3(far_probe_xz.x, top_hit.point.y + Float32(0.6), far_probe_xz.z),
                        Vec3(0.0, -1.0, 0.0),
                        obs_h + Float32(1.4),
                        kcc.cfg.filter,
                        kcc.cfg.ignore_body_id,
                    )
                    var far_clear = (not far_hit.hit) or (far_hit.point.y < top_hit.point.y - Float32(0.25))
                    if far_clear and self._has_headroom(physics, top_hit.point, kcc):
                        var land_y = far_hit.point.y if far_hit.hit else foot.y
                        var land_foot = Vec3(far_probe_xz.x, land_y, far_probe_xz.z)
                        var apex_foot = Vec3(top_hit.point.x, top_hit.point.y + Float32(0.25), top_hit.point.z)
                        res.action = PARKOUR_VAULT
                        res.detected = True
                        res.start_pos = kcc.pos
                        res.apex_pos = apex_foot + up * cap_center_offset
                        res.end_pos = land_foot + up * cap_center_offset
                        res.hand_target_l = top_hit.point - right * Float32(0.26)
                        res.hand_target_r = top_hit.point + right * Float32(0.26)
                        res.foot_target = land_foot
                        res.surface_normal = top_n
                        res.wall_tangent = fwd
                        res.obstacle_height = obs_h
                        res.obstacle_depth = self.cfg.max_vault_depth
                        res.duration_sec = self.cfg.vault_duration
                        return res

                # 1b. Check LEDGE MANTLE: chest/overhead ledge with walkable top & headroom
                if obs_h >= self.cfg.min_ledge_height and obs_h <= self.cfg.max_ledge_height:
                    var stand_foot = top_hit.point + fwd * (kcc.cfg.radius + Float32(0.18))
                    if self._has_headroom(physics, stand_foot, kcc):
                        res.action = PARKOUR_LEDGE_MANTLE
                        res.detected = True
                        res.start_pos = kcc.pos
                        var apex_xz = waist_hit.point - fwd * (kcc.cfg.radius + Float32(0.08))
                        res.apex_pos = Vec3(
                            apex_xz.x,
                            top_hit.point.y + cap_center_offset * Float32(0.65),
                            apex_xz.z,
                        )
                        res.end_pos = stand_foot + up * cap_center_offset
                        res.hand_target_l = top_hit.point - right * Float32(0.28)
                        res.hand_target_r = top_hit.point + right * Float32(0.28)
                        res.foot_target = stand_foot
                        res.surface_normal = top_n
                        res.wall_tangent = fwd
                        res.obstacle_height = obs_h
                        res.obstacle_depth = Float32(0.0)
                        res.duration_sec = self.cfg.mantle_duration
                        return res

        # 2. High ledge probe (when waist ray passed under an overhang or chest ray catches tall ledge)
        var chest_orig = foot + up * (self.cfg.min_ledge_height + Float32(0.25))
        var chest_hit = physics.raycast(
            chest_orig, fwd, self.cfg.forward_probe_dist + kcc.cfg.radius, kcc.cfg.filter, kcc.cfg.ignore_body_id
        )
        if chest_hit.hit and abs(_resolve_hit_normal(physics, chest_hit, fwd).y) <= self.cfg.max_wall_normal_y:
            var lip_xz = chest_hit.point + fwd * Float32(0.22)
            var top_cast_y = foot.y + self.cfg.max_ledge_height + Float32(0.35)
            var top_hit = physics.raycast(
                Vec3(lip_xz.x, top_cast_y, lip_xz.z),
                Vec3(0.0, -1.0, 0.0),
                self.cfg.max_ledge_height + Float32(0.45),
                kcc.cfg.filter,
                kcc.cfg.ignore_body_id,
            )
            var top_n2 = _resolve_hit_normal(physics, top_hit, Vec3(0.0, -1.0, 0.0)) if top_hit.hit else Vec3()
            if top_hit.hit and top_n2.y >= self.cfg.min_walkable_normal_y:
                var obs_h = top_hit.point.y - foot.y
                if obs_h >= self.cfg.min_ledge_height and obs_h <= self.cfg.max_ledge_height:
                    var stand_foot = top_hit.point + fwd * (kcc.cfg.radius + Float32(0.18))
                    if self._has_headroom(physics, stand_foot, kcc):
                        res.action = PARKOUR_LEDGE_MANTLE
                        res.detected = True
                        res.start_pos = kcc.pos
                        var apex_xz = chest_hit.point - fwd * (kcc.cfg.radius + Float32(0.08))
                        res.apex_pos = Vec3(
                            apex_xz.x,
                            top_hit.point.y + cap_center_offset * Float32(0.65),
                            apex_xz.z,
                        )
                        res.end_pos = stand_foot + up * cap_center_offset
                        res.hand_target_l = top_hit.point - right * Float32(0.28)
                        res.hand_target_r = top_hit.point + right * Float32(0.28)
                        res.foot_target = stand_foot
                        res.surface_normal = top_n2
                        res.wall_tangent = fwd
                        res.obstacle_height = obs_h
                        res.duration_sec = self.cfg.mantle_duration
                        return res

        # 3. Wall-run lateral probe (when airborne with sufficient forward speed)
        var horiz_speed = sqrt(kcc.velocity.x * kcc.velocity.x + kcc.velocity.z * kcc.velocity.z)
        if (not kcc.grounded) and horiz_speed >= self.cfg.wall_run_min_speed:
            for side in range(2):
                var probe_dir = right if side == 0 else (right * Float32(-1.0))
                var w_hit = physics.raycast(
                    kcc.pos, probe_dir, self.cfg.wall_run_probe_dist + kcc.cfg.radius, kcc.cfg.filter, kcc.cfg.ignore_body_id
                )
                var w_nrm = _resolve_hit_normal(physics, w_hit, probe_dir) if w_hit.hit else Vec3(0.0, 1.0, 0.0)
                if w_hit.hit and abs(w_nrm.y) <= self.cfg.max_wall_normal_y:
                    var wn = _safe_horiz(w_nrm)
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
        self.action = probe.action
        self.elapsed_sec = 0.0
        self.duration_sec = max(Float32(0.1), probe.duration_sec)
        self.start_pos = probe.start_pos
        self.apex_pos = probe.apex_pos
        self.end_pos = probe.end_pos
        self.facing_dir = _safe_horiz(probe.wall_tangent)
        self.hand_target_l = probe.hand_target_l
        self.hand_target_r = probe.hand_target_r
        self.foot_target = probe.foot_target
        self.wall_normal = probe.surface_normal
        self.wall_tangent = probe.wall_tangent
        return True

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

    def step(mut self, dt_sec: Float32, mut kcc: CharacterController) -> ParkourTrajectorySample:
        """Advances active parkour maneuver and updates `CharacterController` pose/velocity."""
        if not self.active:
            return ParkourTrajectorySample()
        var dt = max(Float32(0.0), min(Float32(0.25), dt_sec if isfinite(dt_sec) else Float32(0.0)))
        self.elapsed_sec += dt
        var prog = _clamp01(self.elapsed_sec / max(Float32(0.05), self.duration_sec))
        var sample = self.sample_at_progress(prog)
        kcc.pos = sample.position
        kcc.velocity = sample.velocity
        kcc.vertical_vel = sample.velocity.y
        if prog >= Float32(1.0):
            self.active = False
            self.action = PARKOUR_NONE
            kcc.grounded = (sample.action == PARKOUR_LEDGE_MANTLE or sample.action == PARKOUR_VAULT)
        return sample

    def step_with_physics(
        mut self,
        dt_sec: Float32,
        mut kcc: CharacterController,
        physics: PhysicsWorld,
    ) -> ParkourTrajectorySample:
        """Advances active parkour maneuver with per-tick lateral wall-continuation raycasts
        during wall-runs so characters cleanly detach when a wall ends or is destroyed."""
        if not self.active:
            return ParkourTrajectorySample()
        var is_wall_run = (
            self.action == PARKOUR_WALL_RUN_LEFT or self.action == PARKOUR_WALL_RUN_RIGHT
        )
        var sample = self.step(dt_sec, kcc)
        if is_wall_run and self.active:
            # Verify wall still exists laterally beside character
            var to_wall = _safe_horiz(self.wall_normal * Float32(-1.0))
            var max_d = self.cfg.wall_run_probe_dist + kcc.cfg.radius + Float32(0.25)
            var cont_hit = physics.raycast(
                kcc.pos, to_wall, max_d, kcc.cfg.filter, kcc.cfg.ignore_body_id
            )
            var cont_nrm = (
                _resolve_hit_normal(physics, cont_hit, to_wall)
                if cont_hit.hit
                else Vec3(0.0, 1.0, 0.0)
            )
            if (not cont_hit.hit) or abs(cont_nrm.y) > self.cfg.max_wall_normal_y:
                # Wall ended or destroyed -> detach cleanly into airborne state
                self.active = False
                self.action = PARKOUR_NONE
                kcc.grounded = False
                sample.active = False
            else:
                self.hand_target_l = cont_hit.point
                self.hand_target_r = cont_hit.point
                self.foot_target = cont_hit.point - Vec3(0.0, 0.45, 0.0)
        return sample

    def apply_to_neural_inbetween(
        self,
        sample: ParkourTrajectorySample,
        mut neural: NeuralInbetweenComponent,
    ):
        """Drives `NeuralInbetweenComponent`'s active-PD blend and motor scale directly from traversal phase."""
        neural.ragdoll_blend_weight = sample.active_pd_blend_weight
        neural.active_pd_motor_scale = sample.active_pd_motor_scale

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

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var p = Self()
        p.active = reader.boolean()
        p.action = reader.integer()
        p.elapsed_sec = max(Float32(0.0), reader.f32())
        p.duration_sec = max(Float32(0.05), reader.f32())
        p.start_pos = reader.vec3()
        p.apex_pos = reader.vec3()
        p.end_pos = reader.vec3()
        p.facing_dir = _safe_horiz(reader.vec3())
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
        p.start_pos = _rv3(doc, doc.object_get(node, "start_pos"), Vec3())
        p.apex_pos = _rv3(doc, doc.object_get(node, "apex_pos"), Vec3())
        p.end_pos = _rv3(doc, doc.object_get(node, "end_pos"), Vec3())
        p.facing_dir = _safe_horiz(_rv3(doc, doc.object_get(node, "facing_dir"), Vec3(0.0, 0.0, 1.0)))
        p.hand_target_l = _rv3(doc, doc.object_get(node, "hand_target_l"), Vec3())
        p.hand_target_r = _rv3(doc, doc.object_get(node, "hand_target_r"), Vec3())
        p.foot_target = _rv3(doc, doc.object_get(node, "foot_target"), Vec3())
        p.wall_normal = _rv3(doc, doc.object_get(node, "wall_normal"), Vec3(0.0, 1.0, 0.0))
        p.wall_tangent = _rv3(doc, doc.object_get(node, "wall_tangent"), Vec3(0.0, 0.0, 1.0))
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
