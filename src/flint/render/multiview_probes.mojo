"""Multi-View / XR Cameras & Parallax-Corrected Local Reflection Probes (`flint.render.multiview_probes`).

Provides two next-gen rendering building blocks in 100% Pure Mojo:
  - `RenderView` & `MultiViewRigResource`: mono, stereo OpenXR (`VK_KHR_multiview` asymmetric
    off-axis frustum projection + IPD stereo eye offset), and 2P/4P split-screen viewports.
  - `ReflectionProbeComponent` & `ReflectionProbeGrid`: box-projected parallax-corrected local
    reflection probes with priority sorting, smooth box-edge blend fade, and top-2 probe
    blending for indoor/outdoor specular IBL transitions.
"""
from std.collections import List
from std.math import abs, isfinite, max, min, sqrt

from flint.app.engine_app import Resource
from flint.core.math import Mat4, Quat, Vec3
from flint.ecs.world import Component, STORAGE_TABLE, comp_hash64

comptime VIEW_MODE_MONO: Int = 0
comptime VIEW_MODE_STEREO_XR: Int = 1
comptime VIEW_MODE_SPLIT_2P: Int = 2
comptime VIEW_MODE_SPLIT_4P: Int = 3


def compute_xr_off_axis_proj(
    tan_left: Float32,
    tan_right: Float32,
    tan_up: Float32,
    tan_down: Float32,
    near_z: Float32 = 0.05,
    far_z: Float32 = 1000.0,
    reverse_z: Bool = True,
) -> Mat4:
    """Computes an asymmetric off-axis projection matrix matching OpenXR `XrFovf` & Vulkan clip space."""
    var n = max(Float32(1.0e-4), near_z)
    var f = max(n + Float32(0.1), far_z)
    var w = max(Float32(1.0e-5), tan_right - tan_left)
    var h = max(Float32(1.0e-5), tan_up - tan_down)
    var m = Mat4()
    for i in range(16):
        m.values[i] = Float32(0.0)
    m.values[0] = Float32(2.0) / w
    m.values[5] = -Float32(2.0) / h  # Vulkan Y-down clip space
    m.values[8] = (tan_right + tan_left) / w
    m.values[9] = (tan_up + tan_down) / h
    m.values[11] = Float32(-1.0)
    if reverse_z:
        m.values[10] = n / (f - n)
        m.values[14] = (f * n) / (f - n)
    else:
        m.values[10] = -f / (f - n)
        m.values[14] = -(f * n) / (f - n)
    return m^


struct RenderView(Copyable, Movable):
    """Single camera view (eye or split-screen viewport) for `VK_KHR_multiview` or multi-pass rendering."""
    var view_index: Int
    var vp_x: Int
    var vp_y: Int
    var vp_w: Int
    var vp_h: Int
    var eye_pos: Vec3
    var eye_rot: Quat
    var proj: Mat4
    var near_z: Float32
    var far_z: Float32
    var layer_mask: UInt32

    def __init__(
        out self,
        view_index: Int = 0,
        vp_x: Int = 0,
        vp_y: Int = 0,
        vp_w: Int = 1280,
        vp_h: Int = 720,
        eye_pos: Vec3 = Vec3(),
        eye_rot: Quat = Quat.identity(),
        var proj: Mat4 = Mat4(),
        near_z: Float32 = 0.05,
        far_z: Float32 = 1000.0,
        layer_mask: UInt32 = UInt32(0xFFFFFFFF),
    ):
        self.view_index = view_index
        self.vp_x = vp_x
        self.vp_y = vp_y
        self.vp_w = max(1, vp_w)
        self.vp_h = max(1, vp_h)
        self.eye_pos = eye_pos
        self.eye_rot = eye_rot
        self.proj = proj^
        self.near_z = near_z
        self.far_z = far_z
        self.layer_mask = layer_mask

    def __init__(out self, *, copy: Self):
        self.view_index = copy.view_index
        self.vp_x = copy.vp_x
        self.vp_y = copy.vp_y
        self.vp_w = copy.vp_w
        self.vp_h = copy.vp_h
        self.eye_pos = copy.eye_pos
        self.eye_rot = copy.eye_rot
        self.proj = copy.proj.copy()
        self.near_z = copy.near_z
        self.far_z = copy.far_z
        self.layer_mask = copy.layer_mask


struct MultiViewRigResource(Resource, Copyable, Movable):
    """ECS `Resource` managing active mono, stereo XR, or 2P/4P split-screen `RenderView`s."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.render.MultiViewRigResource")
    var mode: Int
    var views: List[RenderView]
    var multiview_mask: UInt32

    def __init__(out self):
        self.mode = VIEW_MODE_MONO
        self.views = List[RenderView]()
        self.multiview_mask = UInt32(1)

    def __init__(out self, *, copy: Self):
        self.mode = copy.mode
        self.views = copy.views.copy()
        self.multiview_mask = copy.multiview_mask

    def configure_stereo_xr(
        mut self,
        head_pos: Vec3,
        head_rot: Quat,
        eye_w: Int,
        eye_h: Int,
        ipd_m: Float32 = 0.063,
        near_z: Float32 = 0.05,
        far_z: Float32 = 500.0,
    ):
        """Configures side-by-side stereo XR views with asymmetric nasal/temporal frusta."""
        self.mode = VIEW_MODE_STEREO_XR
        self.views.clear()
        var half_ipd = max(Float32(0.04), min(Float32(0.085), ipd_m)) * Float32(0.5)
        var right = head_rot.normalized().rotate(Vec3(1.0, 0.0, 0.0))
        var proj_l = compute_xr_off_axis_proj(Float32(-1.05), Float32(0.88), Float32(0.95), Float32(-0.95), near_z, far_z)
        var proj_r = compute_xr_off_axis_proj(Float32(-0.88), Float32(1.05), Float32(0.95), Float32(-0.95), near_z, far_z)
        self.views.append(
            RenderView(0, 0, 0, eye_w, eye_h, head_pos - right * half_ipd, head_rot, proj_l^, near_z, far_z)
        )
        self.views.append(
            RenderView(1, eye_w, 0, eye_w, eye_h, head_pos + right * half_ipd, head_rot, proj_r^, near_z, far_z)
        )
        self.multiview_mask = UInt32(0b11)

    def configure_split_screen(
        mut self,
        total_w: Int,
        total_h: Int,
        player_count: Int,
    ):
        """Configures 2P (horizontal split) or 4P (2x2 quadrant) split-screen viewports."""
        self.views.clear()
        var w = max(2, total_w)
        var h = max(2, total_h)
        if player_count <= 2:
            self.mode = VIEW_MODE_SPLIT_2P
            var hw = w // 2
            self.views.append(RenderView(0, 0, 0, hw, h))
            self.views.append(RenderView(1, hw, 0, w - hw, h))
            self.multiview_mask = UInt32(0b11)
        else:
            self.mode = VIEW_MODE_SPLIT_4P
            var hw = w // 2
            var hh = h // 2
            self.views.append(RenderView(0, 0, 0, hw, hh))
            self.views.append(RenderView(1, hw, 0, w - hw, hh))
            self.views.append(RenderView(2, 0, hh, hw, h - hh))
            self.views.append(RenderView(3, hw, hh, w - hw, h - hh))
            self.multiview_mask = UInt32(0b1111)


# ---------------------------------------------------------------------------
# Parallax-Corrected Local Reflection Probes
# ---------------------------------------------------------------------------

struct ReflectionProbeComponent(Component, Copyable, ImplicitlyCopyable, Movable):
    """Box-projected local reflection probe for indoor/outdoor parallax-corrected specular IBL."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.render.ReflectionProbeComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var probe_id: Int
    var center: Vec3
    var half_extents: Vec3
    var blend_distance: Float32
    var priority: Int
    var intensity: Float32
    var box_projection: Bool
    var texture_slot: Int

    def __init__(
        out self,
        probe_id: Int = 0,
        center: Vec3 = Vec3(),
        half_extents: Vec3 = Vec3(8.0, 4.0, 8.0),
        blend_distance: Float32 = 1.5,
        priority: Int = 0,
        intensity: Float32 = 1.0,
        box_projection: Bool = True,
        texture_slot: Int = -1,
    ):
        self.probe_id = probe_id
        self.center = center
        self.half_extents = Vec3(
            max(Float32(0.1), abs(half_extents.x)),
            max(Float32(0.1), abs(half_extents.y)),
            max(Float32(0.1), abs(half_extents.z)),
        )
        self.blend_distance = max(Float32(0.01), blend_distance)
        self.priority = priority
        self.intensity = max(Float32(0.0), intensity)
        self.box_projection = box_projection
        self.texture_slot = texture_slot

    def influence_weight(self, world_pos: Vec3) -> Float32:
        """Returns smooth `[0, 1]` fade weight inside the probe's influence box."""
        var rel = world_pos - self.center
        var dx = self.half_extents.x - abs(rel.x)
        var dy = self.half_extents.y - abs(rel.y)
        var dz = self.half_extents.z - abs(rel.z)
        var min_d = min(dx, min(dy, dz))
        if min_d <= Float32(0.0):
            return Float32(0.0)
        var t = min(Float32(1.0), min_d / self.blend_distance)
        return t * t * (Float32(3.0) - Float32(2.0) * t)

    def parallax_correct_ray(self, world_pos: Vec3, refl_dir: Vec3) -> Vec3:
        """Computes box-projected parallax-corrected cubemap lookup vector from probe center."""
        var d = refl_dir.normalized()
        if not self.box_projection:
            return d
        var box_min = self.center - self.half_extents
        var box_max = self.center + self.half_extents
        var t_max = Float32(1.0e30)
        if abs(d.x) > Float32(1.0e-5):
            var tx = ((box_max.x if d.x > Float32(0.0) else box_min.x) - world_pos.x) / d.x
            if tx > Float32(0.0):
                t_max = min(t_max, tx)
        if abs(d.y) > Float32(1.0e-5):
            var ty = ((box_max.y if d.y > Float32(0.0) else box_min.y) - world_pos.y) / d.y
            if ty > Float32(0.0):
                t_max = min(t_max, ty)
        if abs(d.z) > Float32(1.0e-5):
            var tz = ((box_max.z if d.z > Float32(0.0) else box_min.z) - world_pos.z) / d.z
            if tz > Float32(0.0):
                t_max = min(t_max, tz)
        if t_max >= Float32(1.0e29):
            return d
        var hit_pt = world_pos + d * t_max
        return (hit_pt - self.center).normalized()


struct ProbeBlendSample(Copyable, ImplicitlyCopyable, Movable):
    var probe_a: Int
    var weight_a: Float32
    var probe_b: Int
    var weight_b: Float32
    var sky_fallback_weight: Float32

    def __init__(out self):
        self.probe_a = -1
        self.weight_a = Float32(0.0)
        self.probe_b = -1
        self.weight_b = Float32(0.0)
        self.sky_fallback_weight = Float32(1.0)


struct ReflectionProbeGrid(Resource, Copyable, Movable):
    """Scene-wide registry of local `ReflectionProbeComponent`s with priority-weighted top-2 blending."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.render.ReflectionProbeGrid")
    var probes: List[ReflectionProbeComponent]

    def __init__(out self):
        self.probes = List[ReflectionProbeComponent]()

    def __init__(out self, *, copy: Self):
        self.probes = copy.probes.copy()

    def add_probe(mut self, probe: ReflectionProbeComponent) -> Int:
        var idx = len(self.probes)
        self.probes.append(probe)
        return idx

    def sample_probes(self, world_pos: Vec3) -> ProbeBlendSample:
        """Selects the top 2 highest-priority overlapping probes and normalizes blend + sky fallback weights."""
        var out = ProbeBlendSample()
        var best_a = -1
        var prio_a = -2147483648
        var w_a = Float32(0.0)
        var best_b = -1
        var prio_b = -2147483648
        var w_b = Float32(0.0)

        for i in range(len(self.probes)):
            var w = self.probes[i].influence_weight(world_pos)
            if w <= Float32(1.0e-5):
                continue
            var p = self.probes[i].priority
            var better_a = (best_a < 0) or (p > prio_a) or (p == prio_a and w > w_a)
            if better_a:
                best_b = best_a
                prio_b = prio_a
                w_b = w_a
                best_a = i
                prio_a = p
                w_a = w
            else:
                var better_b = (best_b < 0) or (p > prio_b) or (p == prio_b and w > w_b)
                if better_b:
                    best_b = i
                    prio_b = p
                    w_b = w

        if best_a < 0:
            return out
        out.probe_a = best_a
        out.weight_a = w_a
        if best_b >= 0:
            var rem = max(Float32(0.0), Float32(1.0) - w_a)
            var wb_eff = min(rem, w_b)
            out.probe_b = best_b
            out.weight_b = wb_eff
            out.sky_fallback_weight = max(Float32(0.0), Float32(1.0) - (w_a + wb_eff))
        else:
            out.sky_fallback_weight = max(Float32(0.0), Float32(1.0) - w_a)
        return out
