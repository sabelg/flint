"""Flint Studio Multi-Pane Offscreen Viewport, Camera, Gizmo Drag & Per-Pane GPU Picking Controller
(`flint.studio.viewport_controller`).

Extracted out of `studio_app.mojo` to cleanly own:
  - `StudioCameraState` & canonical `ViewportTransform` (`viewport_xf`)
  - `StudioGizmoDragState` (`SelectedTransformSnap`, handle picking, axis/plane/rotate/scale drag math)
  - Panel-scoped `OffscreenViewportTarget` & 4-pane `QuadViewLayout` + PiP synchronization & RGBA8 GPU upload
  - Compositing bound offscreen viewport color targets directly into `UiDrawList` via `add_image`
  - Per-pane `VisBufferGpuPicker` routing (`0..3` Quad-View + `4` PiP) with orthographic forwarding & box-pick
"""
from std.collections import List
from std.math import cos, max, min, sin
from flint.core.math import Quat, Vec3
from flint.platform.vulkan import (
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    FORMAT_D32_SFLOAT,
    FORMAT_R32G32_UINT,
    FORMAT_R8G8B8A8_UNORM,
    IMAGE_USAGE_COLOR_ATTACHMENT,
    IMAGE_USAGE_DEPTH_ATTACHMENT,
    IMAGE_USAGE_SAMPLED,
    IMAGE_USAGE_TRANSFER_SRC,
    IMAGE_USAGE_TRANSFER_TARGET,
    LAYOUT_SHADER_READ_ONLY,
    LAYOUT_TRANSFER_TARGET,
    PIPELINE_ALL_COMMANDS,
    PIPELINE_COMPUTE,
    PIPELINE_FRAGMENT_SHADER,
    PIPELINE_TRANSFER,
    VulkanImage,
    call3,
)
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.aaa_visbuffer import (
    BIND_AAA_DEPTH_TEX,
    BIND_AAA_POST_SCRATCH,
    BIND_AAA_VIS_TEX,
)
from flint.render.render_world import ScalableRenderer
from flint.studio.gizmo import (
    GIZMO_AXIS_NONE,
    GIZMO_AXIS_VIEW,
    GIZMO_AXIS_X,
    GIZMO_AXIS_Y,
    GIZMO_AXIS_Z,
    GIZMO_MODE_ROTATE,
    GIZMO_MODE_SCALE,
    GIZMO_MODE_SELECT,
    GIZMO_MODE_TRANSLATE,
    GIZMO_PLANE_XY,
    GIZMO_PLANE_XZ,
    GIZMO_PLANE_YZ,
    GIZMO_SCALE_UNIFORM,
    GIZMO_TARGET_PX,
    ViewportRay,
    clamp_gizmo_param,
    gizmo_drag_param_limit,
    gizmo_rotation_delta_rad,
    gizmo_scale_drag,
    gizmo_uniform_scale_screen,
    gizmo_world_scale,
    gizmo_world_scale_ortho,
    pick_gizmo_handle,
    project_world_to_viewport,
    project_world_to_viewport_ortho,
    ray_axis_closest_param,
    ray_plane_hit,
    snap_angle_deg,
    snap_constrained_delta,
)
from flint.studio.picking import (
    MarqueeSelectionRect,
    VisBufferGpuPicker,
    box_pick_ids,
)
from flint.studio.viewport_transform import (
    OffscreenViewportTarget,
    QuadViewLayout,
    ViewportTransform,
)
from flint.ui.draw_list import UiDrawList
from flint.ui.flexbox_dock import RectF

comptime GIZMO_DRAG_SEQ_TAG_VC: UInt64 = 0x4000000000000000
comptime MAX_VIEWPORT_PANES: Int = 5


@fieldwise_init
struct SelectedTransformSnap(Copyable, ImplicitlyCopyable, Movable):
    """Per-entity local + world transform snapshot captured at the start of a gizmo drag."""
    var entity_id: Int
    var local_pos: Vec3
    var local_rot: Quat
    var local_scl: Vec3
    var world_pos: Vec3
    var world_rot: Quat
    var world_scl: Vec3
    var parent_id: Int


@fieldwise_init
struct StudioCameraState(Copyable, ImplicitlyCopyable, Movable):
    """Canonical editor viewport camera pose and projection parameters owned by `StudioViewportController`."""
    var pos: Vec3
    var fwd: Vec3
    var right: Vec3
    var up: Vec3
    var target: Vec3
    var fov_y_deg: Float32
    var near_z: Float32
    var far_z: Float32
    var ortho: Bool
    var ortho_half_height: Float32

    def __init__(out self):
        self.pos = Vec3(0.0, 4.5, 9.0)
        self.fwd = Vec3(0.0, -0.38, -0.92).normalized()
        self.right = Vec3(1.0, 0.0, 0.0)
        self.up = Vec3(0.0, 0.92, -0.38).normalized()
        self.target = Vec3(0.0, 1.0, 0.0)
        self.fov_y_deg = Float32(55.0)
        self.near_z = Float32(0.15)
        self.far_z = Float32(1000.0)
        self.ortho = False
        self.ortho_half_height = Float32(6.0)


@fieldwise_init
struct GizmoDragStepResult(Copyable, ImplicitlyCopyable, Movable):
    """Output of a single `StudioGizmoDragState.step_drag` frame ready for `apply_gizmo_drag_selected`."""
    var apply: Bool
    var mode: Int
    var pivot: Vec3
    var world_delta_pos: Vec3
    var world_dq_rot: Quat
    var scale_factor: Vec3
    var coalesce_key: UInt64
    var gizmo_rot: Quat
    var scale_snap: Float32

    def __init__(out self):
        self.apply = False
        self.mode = GIZMO_MODE_TRANSLATE
        self.pivot = Vec3()
        self.world_delta_pos = Vec3()
        self.world_dq_rot = Quat.identity()
        self.scale_factor = Vec3(1.0, 1.0, 1.0)
        self.coalesce_key = UInt64(0)
        self.gizmo_rot = Quat.identity()
        self.scale_snap = Float32(0.0)


struct StudioGizmoDragState(Copyable, Movable):
    """Owns all interactive gizmo hover, drag, ray-projection, and delta-readout state."""
    var mode: Int
    var local_space: Bool
    var active_handle: Int
    var hovered_handle: Int
    var drag_delta_text: String
    var dragging: Bool
    var handle: Int
    var drag_mode: Int
    var seq: UInt64
    var seq_counter: UInt64
    var start_ray: ViewportRay
    var prev_ray: ViewportRay
    var start_pivot: Vec3
    var rot: Quat
    var snaps: List[SelectedTransformSnap]
    var angle: Float32
    var start_mx: Float32
    var start_my: Float32
    var last_delta: Vec3
    var last_sf: Vec3
    var applied: Bool

    def __init__(out self):
        self.mode = GIZMO_MODE_TRANSLATE
        self.local_space = False
        self.active_handle = GIZMO_AXIS_NONE
        self.hovered_handle = GIZMO_AXIS_NONE
        self.drag_delta_text = String("")
        self.dragging = False
        self.handle = GIZMO_AXIS_NONE
        self.drag_mode = GIZMO_MODE_TRANSLATE
        self.seq = UInt64(0)
        self.seq_counter = UInt64(0)
        self.start_ray = ViewportRay()
        self.prev_ray = ViewportRay()
        self.start_pivot = Vec3()
        self.rot = Quat.identity()
        self.snaps = List[SelectedTransformSnap]()
        self.angle = Float32(0.0)
        self.start_mx = Float32(0.0)
        self.start_my = Float32(0.0)
        self.last_delta = Vec3()
        self.last_sf = Vec3(1.0, 1.0, 1.0)
        self.applied = False

    def __init__(out self, *, copy: Self):
        self.mode = copy.mode
        self.local_space = copy.local_space
        self.active_handle = copy.active_handle
        self.hovered_handle = copy.hovered_handle
        self.drag_delta_text = copy.drag_delta_text
        self.dragging = copy.dragging
        self.handle = copy.handle
        self.drag_mode = copy.drag_mode
        self.seq = copy.seq
        self.seq_counter = copy.seq_counter
        self.start_ray = copy.start_ray
        self.prev_ray = copy.prev_ray
        self.start_pivot = copy.start_pivot
        self.rot = copy.rot
        self.snaps = copy.snaps.copy()
        self.angle = copy.angle
        self.start_mx = copy.start_mx
        self.start_my = copy.start_my
        self.last_delta = copy.last_delta
        self.last_sf = copy.last_sf
        self.applied = copy.applied

    def pick_handle(
        self,
        mx: Float32,
        my: Float32,
        pivot: Vec3,
        gizmo_mode: Int,
        gizmo_rot: Quat,
        vx: ViewportTransform,
        cam: StudioCameraState,
    ) -> Int:
        if gizmo_mode == GIZMO_MODE_SELECT:
            return GIZMO_AXIS_NONE
        var s = vx.ui_scale
        return pick_gizmo_handle(
            mx, my, pivot, gizmo_mode, Float32(0.0), Float32(0.0), vx.proj_phys_w(), vx.proj_phys_h(),
            cam.pos, cam.fwd, cam.right, cam.up, cam.fov_y_deg,
            target_px=GIZMO_TARGET_PX * s, gizmo_rot=gizmo_rot, px_scale=s,
            is_ortho=cam.ortho, ortho_half_height=cam.ortho_half_height,
        )

    def begin_drag(
        mut self,
        handle: Int,
        gizmo_mode: Int,
        mx: Float32,
        my: Float32,
        pivot: Vec3,
        gizmo_rot: Quat,
        var snaps: List[SelectedTransformSnap],
        vx: ViewportTransform,
        cam: StudioCameraState,
    ):
        self.dragging = True
        self.handle = handle
        self.drag_mode = gizmo_mode
        self.mode = gizmo_mode
        self.seq_counter += 1
        self.seq = GIZMO_DRAG_SEQ_TAG_VC | self.seq_counter
        self.start_ray = (
            ViewportRay.from_screen_ortho(
                mx, my, Float32(0.0), Float32(0.0), vx.proj_phys_w(), vx.proj_phys_h(),
                cam.pos, cam.fwd, cam.right, cam.up, cam.ortho_half_height,
            )
            if cam.ortho
            else vx.ray_phys(mx, my, cam.pos, cam.fwd, cam.right, cam.up, cam.fov_y_deg)
        )
        self.prev_ray = self.start_ray
        self.start_pivot = pivot
        self.rot = gizmo_rot
        self.snaps = snaps^
        self.angle = Float32(0.0)
        self.start_mx = mx
        self.start_my = my
        self.last_delta = Vec3()
        self.last_sf = Vec3(1.0, 1.0, 1.0)
        self.applied = False
        self.active_handle = handle

    def step_drag(
        mut self,
        mx: Float32,
        my: Float32,
        vx: ViewportTransform,
        cam: StudioCameraState,
        snap_enabled: Bool,
        grid_snap_m: Float32,
        angle_snap_deg: Float32,
        scale_snap: Float32,
    ) -> GizmoDragStepResult:
        var out = GizmoDragStepResult()
        if not self.dragging or len(self.snaps) == 0:
            return out
        if not self.applied and mx == self.start_mx and my == self.start_my:
            return out
        var cur = (
            ViewportRay.from_screen_ortho(
                mx, my, Float32(0.0), Float32(0.0), vx.proj_phys_w(), vx.proj_phys_h(),
                cam.pos, cam.fwd, cam.right, cam.up, cam.ortho_half_height,
            )
            if cam.ortho
            else vx.ray_phys(mx, my, cam.pos, cam.fwd, cam.right, cam.up, cam.fov_y_deg)
        )
        var piv = self.start_pivot
        var rot = self.rot
        var h = self.handle
        var wscale = (
            gizmo_world_scale_ortho(cam.ortho_half_height, Int(vx.proj_phys_h()), GIZMO_TARGET_PX * vx.ui_scale)
            if cam.ortho
            else gizmo_world_scale(piv, cam.pos, cam.fwd, cam.fov_y_deg, Int(vx.proj_phys_h()), GIZMO_TARGET_PX * vx.ui_scale)
        )
        var lim = gizmo_drag_param_limit(wscale)
        out.pivot = piv
        out.coalesce_key = self.seq
        out.gizmo_rot = rot

        if self.drag_mode == GIZMO_MODE_TRANSLATE:
            var delta_p = self.last_delta
            if h == GIZMO_AXIS_X or h == GIZMO_AXIS_Y or h == GIZMO_AXIS_Z:
                var ax = rot.rotate(Vec3(1, 0, 0) if h == GIZMO_AXIS_X else (Vec3(0, 1, 0) if h == GIZMO_AXIS_Y else Vec3(0, 0, 1)))
                var t0 = ray_axis_closest_param(self.start_ray, piv, ax)
                var t1 = ray_axis_closest_param(cur, piv, ax)
                if t0[0] and t1[0]:
                    delta_p = ax * (clamp_gizmo_param(t1[1], lim) - clamp_gizmo_param(t0[1], lim))
            elif h == GIZMO_PLANE_XY or h == GIZMO_PLANE_XZ or h == GIZMO_PLANE_YZ:
                var pn = rot.rotate(Vec3(0, 0, 1) if h == GIZMO_PLANE_XY else (Vec3(0, 1, 0) if h == GIZMO_PLANE_XZ else Vec3(1, 0, 0)))
                var p0 = ray_plane_hit(self.start_ray, piv, pn)
                var p1 = ray_plane_hit(cur, piv, pn)
                if p0[0] and p1[0]:
                    var o0 = p0[1] - piv
                    var o1 = p1[1] - piv
                    var l0 = o0.length()
                    var l1 = o1.length()
                    if l0 > lim:
                        o0 = o0 * (lim / l0)
                    if l1 > lim:
                        o1 = o1 * (lim / l1)
                    delta_p = o1 - o0
            self.last_delta = delta_p
            if snap_enabled:
                delta_p = snap_constrained_delta(piv, delta_p, h, grid_snap_m, rot)
            if not self.applied and delta_p.length_squared() == Float32(0.0):
                return out
            self.applied = True
            out.apply = True
            out.mode = GIZMO_MODE_TRANSLATE
            out.world_delta_pos = delta_p
            return out

        if self.drag_mode == GIZMO_MODE_ROTATE:
            var rax: Vec3
            if h == GIZMO_AXIS_VIEW:
                rax = cam.fwd * Float32(-1.0)
            else:
                rax = rot.rotate(Vec3(1, 0, 0) if h == GIZMO_AXIS_X else (Vec3(0, 1, 0) if h == GIZMO_AXIS_Y else Vec3(0, 0, 1)))
            self.angle += gizmo_rotation_delta_rad(self.prev_ray, cur, piv, rax, cam.fwd, wscale)
            self.prev_ray = cur
            var drad = self.angle
            if snap_enabled:
                drad = snap_angle_deg(drad, angle_snap_deg)
            if not self.applied and drad == Float32(0.0):
                return out
            self.applied = True
            var hs = sin(drad * Float32(0.5))
            out.apply = True
            out.mode = GIZMO_MODE_ROTATE
            out.world_dq_rot = Quat(rax.x * hs, rax.y * hs, rax.z * hs, cos(drad * Float32(0.5)))
            return out

        var sf = self.last_sf
        if h == GIZMO_SCALE_UNIFORM:
            var c = (
                project_world_to_viewport_ortho(
                    piv, Float32(0.0), Float32(0.0), vx.proj_phys_w(), vx.proj_phys_h(),
                    cam.pos, cam.fwd, cam.right, cam.up, cam.ortho_half_height,
                )
                if cam.ortho
                else project_world_to_viewport(
                    piv, Float32(0.0), Float32(0.0), vx.proj_phys_w(), vx.proj_phys_h(),
                    cam.pos, cam.fwd, cam.right, cam.up, cam.fov_y_deg,
                )
            )
            if c[3]:
                var f = gizmo_uniform_scale_screen(self.start_mx, self.start_my, mx, my, c[0], c[1])
                sf = Vec3(f, f, f)
        else:
            var sax = rot.rotate(Vec3(1, 0, 0) if h == GIZMO_AXIS_X else (Vec3(0, 1, 0) if h == GIZMO_AXIS_Y else Vec3(0, 0, 1)))
            var v0 = ray_axis_closest_param(self.start_ray, piv, sax)
            var v1 = ray_axis_closest_param(cur, piv, sax)
            if v0[0] and v1[0]:
                sf = gizmo_scale_drag(
                    self.start_ray, cur, piv, h, wscale, cam.fwd, cam.right, Vec3(1.0, 1.0, 1.0),
                    gizmo_rot=rot, max_param=lim,
                )
        self.last_sf = sf
        if not self.applied and sf.x == Float32(1.0) and sf.y == Float32(1.0) and sf.z == Float32(1.0):
            return out
        self.applied = True
        out.apply = True
        out.mode = GIZMO_MODE_SCALE
        out.scale_factor = sf
        out.scale_snap = scale_snap if snap_enabled else Float32(0.0)
        return out

    def end_drag(mut self):
        self.dragging = False
        self.handle = GIZMO_AXIS_NONE
        self.snaps.clear()
        self.applied = False
        self.active_handle = GIZMO_AXIS_NONE


def _argb_to_rgba8_bytes(pixels: List[UInt32]) -> List[UInt8]:
    var n = len(pixels)
    var out = List[UInt8](capacity=n * 4)
    for i in range(n):
        var p = pixels[i]
        out.append(UInt8((p >> 16) & 255))
        out.append(UInt8((p >> 8) & 255))
        out.append(UInt8(p & 255))
        out.append(UInt8((p >> 24) & 255))
    return out^


struct PaneTemporalIsolationState(Movable):
    """Saved main-viewport resolution, Hi-Z, TSR/temporal & VisBuffer/Depth handles restored after
    rendering a secondary Quad-View or PiP pane (`#100`), guaranteeing secondary panes render at
    pane resolution `(p_w, p_h)` and never clobber main-viewport TSR history or `gpu.vis_img`/`gpu.depth_img`."""
    var active: Bool
    var pane_idx: Int
    var swapped_images: Bool
    var prev_output_w: Int
    var prev_output_h: Int
    var prev_render_w: Int
    var prev_render_h: Int
    var pane_output_w: Int
    var pane_output_h: Int
    var pane_render_w: Int
    var pane_render_h: Int
    var prev_enable_hiz_cull: Bool
    var prev_hiz_valid: Bool
    var prev_commit_image_history: Bool
    var prev_image_history_valid: Bool
    var prev_tsr4_history_valid: Bool
    var prev_tsr4_parity: Int
    var prev_tsr4_frames_executed: Int
    var prev_has_prev_vp: Bool
    var prev_view_proj: List[Float32]
    var prev_cam_pos: Vec3
    var prev_frame_index: Int
    var prev_tsr_history_weight: Float32

    def __init__(out self):
        self.active = False
        self.pane_idx = -1
        self.swapped_images = False
        self.prev_output_w = 0
        self.prev_output_h = 0
        self.prev_render_w = 0
        self.prev_render_h = 0
        self.pane_output_w = 0
        self.pane_output_h = 0
        self.pane_render_w = 0
        self.pane_render_h = 0
        self.prev_enable_hiz_cull = True
        self.prev_hiz_valid = False
        self.prev_commit_image_history = True
        self.prev_image_history_valid = False
        self.prev_tsr4_history_valid = False
        self.prev_tsr4_parity = 0
        self.prev_tsr4_frames_executed = 0
        self.prev_has_prev_vp = False
        self.prev_view_proj = List[Float32]()
        self.prev_cam_pos = Vec3()
        self.prev_frame_index = 0
        self.prev_tsr_history_weight = Float32(0.0)


struct PaneRenderTarget(Movable):
    """Persistent per-pane offscreen render target (`color_img`, `vis_img`, `depth_img`,
    `desc_set`, viewport scissor `(scissor_w, scissor_h)`, and cached `(width, height)`)
    owned by `StudioViewportController`.

    Reallocates ONLY when a pane's cached dimensions actually change, eliminating
    mid-UI-emit `ren.resize()` thrashing across Quad-View + PiP panes."""
    var pane_idx: Int
    var color_img: VulkanImage
    var color_slot: Int
    var vis_img: VulkanImage
    var depth_img: VulkanImage
    var desc_pool: Int
    var desc_set: Int
    var width: Int
    var height: Int
    var render_w: Int
    var render_h: Int
    var scissor_w: Int
    var scissor_h: Int
    var is_gpu_slot: Bool
    var resize_count: Int
    var active: Bool

    def __init__(out self, pane_idx: Int = 0):
        self.pane_idx = pane_idx
        self.color_img = VulkanImage()
        self.color_slot = -1
        self.vis_img = VulkanImage()
        self.depth_img = VulkanImage()
        self.desc_pool = 0
        self.desc_set = 0
        self.width = 0
        self.height = 0
        self.render_w = 0
        self.render_h = 0
        self.scissor_w = 0
        self.scissor_h = 0
        self.is_gpu_slot = False
        self.resize_count = 0
        self.active = False

    def set_scissor_extent(mut self, sw: Int, sh: Int):
        """Records this pane's clamped viewport scissor `(scissor_w, scissor_h)`."""
        self.scissor_w = max(1, sw)
        self.scissor_h = max(1, sh)

    def ensure_logical_size(mut self, w: Int, h: Int) -> Bool:
        """Updates cached pane dimensions and increments `resize_count` ONLY when `(w, h)` changes."""
        var cw = max(1, w)
        var ch = max(1, h)
        self.scissor_w = cw
        self.scissor_h = ch
        if self.active and self.width == cw and self.height == ch:
            return False
        self.width = cw
        self.height = ch
        self.render_w = cw
        self.render_h = ch
        self.resize_count += 1
        self.active = True
        return True

    def ensure_vulkan_allocated(
        mut self,
        mut gpu: FlintAaaVulkanRenderer,
        w: Int,
        h: Int,
        ren_w: Int,
        ren_h: Int,
    ) -> Bool:
        """Allocates/resizes persistent Vulkan per-pane `color_img` (bindless slot), `vis_img`,
        `depth_img`, and `desc_set` ONLY when cached dimensions actually change."""
        if not gpu.active or gpu.vk.device == 0 or w <= 0 or h <= 0 or ren_w <= 0 or ren_h <= 0:
            return False
        var slot_valid = (
            self.color_slot >= 0
            and self.is_gpu_slot
            and self.color_slot < len(gpu.bindless_images)
            and gpu.bindless_images[self.color_slot].image != 0
        )
        if (
            self.active
            and slot_valid
            and self.width == w
            and self.height == h
            and self.render_w == ren_w
            and self.render_h == ren_h
            and self.vis_img.image != 0
            and self.depth_img.image != 0
        ):
            return True

        self.destroy_auxiliary(gpu)

        var usage = IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED
        var c_img = gpu.vk.create_image_2d(w, h, FORMAT_R8G8B8A8_UNORM, usage, mip_levels=1)
        if c_img.image == 0:
            return False
        var c_handle = c_img.image
        var c_view = c_img.view
        var dst_slot = gpu._acquire_bindless_slot(c_img^, gpu.samp_linear_clamp)
        if dst_slot < 0:
            return False
        self.color_img = VulkanImage()
        self.color_img.image = c_handle
        self.color_img.view = c_view
        self.color_img.width = w
        self.color_img.height = h
        self.color_img.format = FORMAT_R8G8B8A8_UNORM
        self.color_slot = dst_slot
        self.is_gpu_slot = True

        self.vis_img = gpu.vk.create_image_2d(
            ren_w,
            ren_h,
            FORMAT_R32G32_UINT,
            IMAGE_USAGE_COLOR_ATTACHMENT | IMAGE_USAGE_SAMPLED | IMAGE_USAGE_TRANSFER_SRC | IMAGE_USAGE_TRANSFER_TARGET,
            mip_levels=1,
        )
        self.depth_img = gpu.vk.create_image_2d(
            ren_w,
            ren_h,
            FORMAT_D32_SFLOAT,
            IMAGE_USAGE_DEPTH_ATTACHMENT | IMAGE_USAGE_SAMPLED | IMAGE_USAGE_TRANSFER_TARGET,
            mip_levels=1,
        )
        if gpu.dsl != 0 and self.vis_img.view != 0 and self.depth_img.view != 0:
            var ps = gpu.vk.allocate_aaa_descriptor_set(
                gpu.dsl,
                64,
                32,
                512,
                gpu.vk.has_ray_query,
                storage_image_count=max(16, gpu.hiz_mip_levels + 4),
            )
            if ps[0] != 0 and ps[1] != 0:
                self.desc_pool = ps[0]
                self.desc_set = ps[1]
                gpu.vk.write_aaa_texture(self.desc_set, BIND_AAA_VIS_TEX, 0, gpu.samp_nearest, self.vis_img.view)
                gpu.vk.write_aaa_texture(self.desc_set, BIND_AAA_DEPTH_TEX, 0, gpu.samp_linear_clamp, self.depth_img.view)
                if gpu.buf_post_scratch.vk_buffer != 0:
                    gpu.vk.write_descriptor(self.desc_set, BIND_AAA_POST_SCRATCH, gpu.buf_post_scratch)

        self.width = w
        self.height = h
        self.render_w = ren_w
        self.render_h = ren_h
        self.resize_count += 1
        self.active = True
        return True

    def destroy_auxiliary(mut self, mut gpu: FlintAaaVulkanRenderer):
        if gpu.vk.device != 0:
            if self.vis_img.image != 0:
                gpu.vk.destroy_image(self.vis_img)
            if self.depth_img.image != 0:
                gpu.vk.destroy_image(self.depth_img)
            if self.desc_pool != 0:
                _ = call3(gpu.vk.device_call("vkDestroyDescriptorPool"), gpu.vk.device, self.desc_pool, 0)
        self.vis_img = VulkanImage()
        self.depth_img = VulkanImage()
        self.desc_pool = 0
        self.desc_set = 0

    def shutdown(mut self, mut gpu: FlintAaaVulkanRenderer):
        self.destroy_auxiliary(gpu)
        self.color_img = VulkanImage()
        self.color_slot = -1
        self.is_gpu_slot = False
        self.width = 0
        self.height = 0
        self.render_w = 0
        self.render_h = 0
        self.active = False

    def reset_handles_only(mut self):
        """Resets handles after Vulkan device loss without issuing calls on the dead device."""
        self.color_img = VulkanImage()
        self.color_slot = -1
        self.vis_img = VulkanImage()
        self.depth_img = VulkanImage()
        self.desc_pool = 0
        self.desc_set = 0
        self.is_gpu_slot = False
        self.width = 0
        self.height = 0
        self.render_w = 0
        self.render_h = 0
        self.active = False


struct StudioViewportController(Movable):
    """Owns multi-pane offscreen viewport layout, persistent `PaneRenderTarget` allocations,
    texture compositing slots, camera state, gizmo drag state, and per-pane `VisBufferGpuPicker` routing."""
    var offscreen_viewport: OffscreenViewportTarget
    var quad_view: QuadViewLayout
    var viewport_xf: ViewportTransform
    var camera: StudioCameraState
    var gizmo: StudioGizmoDragState
    var pane_targets: List[PaneRenderTarget]  # Persistent per-pane render targets [0..4]
    var pane_tex_slots: List[Int]        # [0..3] quad panes, [4] PiP pane; -1 = unbound
    var pane_is_gpu_slot: List[Bool]     # True when slot is a live Vulkan bindless texture
    var pane_tex_dims: List[Tuple[Int, Int]]
    var pane_pixels: List[List[UInt32]]  # CPU/headless offscreen pixel store per pane
    var pane_pickers: List[VisBufferGpuPicker]  # Per-pane async VisBuffer pickers [0..4]
    var last_routed_pane_idx: Int
    var last_box_pick_request_id: UInt64
    var last_box_pick_additive: Bool
    var last_box_pick_toggle: Bool
    var gpu_pane_blits: Int
    var isolated_pane_renders: Int

    def __init__(out self):
        self.offscreen_viewport = OffscreenViewportTarget(0)
        self.quad_view = QuadViewLayout()
        self.viewport_xf = ViewportTransform(
            RectF(0.0, 0.0, 1280.0, 720.0), Float32(1280.0), Float32(720.0), Float32(1.0)
        )
        self.camera = StudioCameraState()
        self.gizmo = StudioGizmoDragState()
        self.pane_targets = List[PaneRenderTarget](capacity=MAX_VIEWPORT_PANES)
        self.pane_tex_slots = List[Int](length=MAX_VIEWPORT_PANES, fill=-1)
        self.pane_is_gpu_slot = List[Bool](length=MAX_VIEWPORT_PANES, fill=False)
        self.pane_tex_dims = List[Tuple[Int, Int]](capacity=MAX_VIEWPORT_PANES)
        self.pane_pixels = List[List[UInt32]](capacity=MAX_VIEWPORT_PANES)
        self.pane_pickers = List[VisBufferGpuPicker](capacity=MAX_VIEWPORT_PANES)
        for pi in range(MAX_VIEWPORT_PANES):
            self.pane_targets.append(PaneRenderTarget(pi))
            self.pane_tex_dims.append((0, 0))
            self.pane_pixels.append(List[UInt32]())
            var pk = VisBufferGpuPicker()
            pk.queued_pane_id = pi
            self.pane_pickers.append(pk^)
        self.last_routed_pane_idx = 0
        self.last_box_pick_request_id = UInt64(0)
        self.last_box_pick_additive = False
        self.last_box_pick_toggle = False
        self.gpu_pane_blits = 0
        self.isolated_pane_renders = 0

    def shutdown_gpu_resources(mut self, mut renderer: ScalableRenderer):
        """Releases all persistent per-pane `PaneRenderTarget` and `VisBufferGpuPicker` Vulkan resources."""
        if renderer.uses_vulkan():
            ref gpu = renderer.gpu_slot[0]
            for pi in range(len(self.pane_targets)):
                self.pane_targets[pi].shutdown(gpu)
            for pi in range(len(self.pane_pickers)):
                self.pane_pickers[pi].shutdown(gpu)
        else:
            for pi in range(len(self.pane_targets)):
                self.pane_targets[pi].reset_handles_only()

    def reset_after_device_loss(mut self):
        """Reinitializes per-pane targets and pickers after Vulkan device recovery."""
        for pi in range(len(self.pane_targets)):
            self.pane_targets[pi].reset_handles_only()
            self.pane_tex_slots[pi] = -1
            self.pane_is_gpu_slot[pi] = False
            self.pane_tex_dims[pi] = (0, 0)
        self.pane_pickers.clear()
        for pi in range(MAX_VIEWPORT_PANES):
            var pk = VisBufferGpuPicker()
            pk.queued_pane_id = pi
            self.pane_pickers.append(pk^)
        self.ensure_logical_pane_targets_bound()

    def total_pane_resizes(self) -> Int:
        """Sum of `resize_count` across all persistent `pane_targets[0..4]`."""
        var n = 0
        for pi in range(len(self.pane_targets)):
            n += self.pane_targets[pi].resize_count
        return n

    def bind_pane_texture_slot(mut self, pane_idx: Int, tex_slot: Int, is_gpu_slot: Bool = True):
        """Binds a Vulkan/UI texture slot to Quad-View pane `0..3` or PiP pane `4` for `add_image` compositing."""
        if pane_idx >= 0 and pane_idx < len(self.pane_tex_slots):
            self.pane_tex_slots[pane_idx] = tex_slot
            self.pane_is_gpu_slot[pane_idx] = is_gpu_slot
            if pane_idx < len(self.pane_targets):
                self.pane_targets[pane_idx].color_slot = tex_slot
                self.pane_targets[pane_idx].is_gpu_slot = is_gpu_slot
            if pane_idx == 0:
                self.offscreen_viewport.color_slot = tex_slot
            if pane_idx < 4:
                self.quad_view.panes[pane_idx].target.color_slot = tex_slot
            else:
                self.quad_view.pip_pane.target.color_slot = tex_slot

    def begin_secondary_pane_isolation(
        mut self,
        pane_idx: Int,
        mut gpu: FlintAaaVulkanRenderer,
        scissor_w: Int,
        scissor_h: Int,
    ) -> PaneTemporalIsolationState:
        """Isolates secondary Quad-View / PiP pane rendering at true per-pane resolution (`#100`):
        1. Computes clamped per-pane output/render extents `(eff_sw, eff_sh)` / `(pane_ren_w, pane_ren_h)`,
           updates `pane_targets[pane_idx]`, and switches `gpu.output_w/h` & `gpu.render_w/h` so every
           Vulkan `set_viewport_and_scissor`, compute dispatch, and LDR blit executes strictly at pane
           resolution (never full window dimensions and zero `ren.resize()` thrashing).
        2. Saves main-viewport Hi-Z & TSR/temporal state and disables history/Hi-Z writes so secondary
           panes never clobber main-viewport TSR history or Hi-Z occlusion buffers.
        3. Swaps `gpu.vis_img`/`gpu.depth_img` with `pane_targets[pane_idx]`'s pane-resolution
           `vis_img`/`depth_img` (rebinding `gpu.desc_set`) so main-viewport VisBuffer/Depth survive
           secondary pane renders untouched."""
        var st = PaneTemporalIsolationState()
        if pane_idx < 0 or pane_idx >= MAX_VIEWPORT_PANES:
            return st^
        st.active = True
        st.pane_idx = pane_idx
        var main_out_w = gpu.output_w
        var main_out_h = gpu.output_h
        var main_ren_w = gpu.render_w
        var main_ren_h = gpu.render_h
        var eff_sw = max(1, min(scissor_w, max(1, main_out_w))) if main_out_w > 0 else max(1, scissor_w)
        var eff_sh = max(1, min(scissor_h, max(1, main_out_h))) if main_out_h > 0 else max(1, scissor_h)
        var tsr_s = gpu.tsr_scale if (gpu.tsr_scale > Float32(0.05) and gpu.tsr_scale <= Float32(1.0)) else Float32(1.0)
        var pane_ren_w = max(1, Int(Float32(eff_sw) * tsr_s + Float32(0.5)))
        var pane_ren_h = max(1, Int(Float32(eff_sh) * tsr_s + Float32(0.5)))
        if main_ren_w > 0:
            pane_ren_w = min(pane_ren_w, main_ren_w)
        if main_ren_h > 0:
            pane_ren_h = min(pane_ren_h, main_ren_h)

        self.pane_targets[pane_idx].set_scissor_extent(eff_sw, eff_sh)

        st.prev_output_w = main_out_w
        st.prev_output_h = main_out_h
        st.prev_render_w = main_ren_w
        st.prev_render_h = main_ren_h
        st.pane_output_w = eff_sw
        st.pane_output_h = eff_sh
        st.pane_render_w = pane_ren_w
        st.pane_render_h = pane_ren_h
        st.prev_enable_hiz_cull = gpu.enable_hiz_cull
        st.prev_hiz_valid = gpu.hiz_valid
        st.prev_commit_image_history = gpu.commit_image_history
        st.prev_image_history_valid = gpu.image_history_valid
        st.prev_tsr4_history_valid = gpu.tsr4_history_valid
        st.prev_tsr4_parity = gpu.tsr4_parity
        st.prev_tsr4_frames_executed = gpu.tsr4_frames_executed
        st.prev_has_prev_vp = gpu.has_prev_vp
        st.prev_view_proj = gpu.prev_view_proj.copy()
        st.prev_cam_pos = gpu.prev_cam_pos
        st.prev_frame_index = gpu.frame_index
        st.prev_tsr_history_weight = gpu.tsr_history_weight

        # Prevent secondary panes from reading or overwriting main-viewport TSR history or Hi-Z pyramid
        gpu.commit_image_history = False
        gpu.image_history_valid = False
        gpu.tsr4_history_valid = False
        gpu.has_prev_vp = False
        gpu.tsr_history_weight = Float32(0.0)
        gpu.enable_hiz_cull = False
        gpu.hiz_valid = False

        # Cut over GPU render/output extents to per-pane resolution (main buffers remain >= pane needs)
        gpu.output_w = eff_sw
        gpu.output_h = eff_sh
        gpu.render_w = pane_ren_w
        gpu.render_h = pane_ren_h

        if gpu.active and gpu.vk.device != 0 and eff_sw > 0 and eff_sh > 0:
            if self.pane_targets[pane_idx].ensure_vulkan_allocated(
                gpu, eff_sw, eff_sh, pane_ren_w, pane_ren_h
            ):
                if (
                    self.pane_targets[pane_idx].vis_img.image != 0
                    and self.pane_targets[pane_idx].depth_img.image != 0
                    and gpu.vis_img.image != 0
                    and gpu.depth_img.image != 0
                ):
                    gpu._wait_cmd_slot0()
                    swap(gpu.vis_img, self.pane_targets[pane_idx].vis_img)
                    swap(gpu.depth_img, self.pane_targets[pane_idx].depth_img)
                    if gpu.desc_set != 0 and gpu.vis_img.view != 0 and gpu.depth_img.view != 0:
                        gpu.vk.write_aaa_texture(gpu.desc_set, BIND_AAA_VIS_TEX, 0, gpu.samp_nearest, gpu.vis_img.view)
                        gpu.vk.write_aaa_texture(gpu.desc_set, BIND_AAA_DEPTH_TEX, 0, gpu.samp_linear_clamp, gpu.depth_img.view)
                    st.swapped_images = True
        else:
            _ = self.pane_targets[pane_idx].ensure_logical_size(eff_sw, eff_sh)
            self.pane_targets[pane_idx].render_w = pane_ren_w
            self.pane_targets[pane_idx].render_h = pane_ren_h
        gpu.set_pane_viewport_extent(eff_sw, eff_sh)
        self.isolated_pane_renders += 1
        return st^

    def end_secondary_pane_isolation(
        mut self,
        mut st: PaneTemporalIsolationState,
        mut gpu: FlintAaaVulkanRenderer,
    ):
        """Restores main-viewport resolution, `gpu.vis_img`/`gpu.depth_img`, descriptor bindings,
        Hi-Z flags, and saved TSR/temporal state after rendering a secondary pane (`#100`)."""
        if not st.active:
            return
        gpu.clear_pane_viewport_extent()
        if st.swapped_images and st.pane_idx >= 0 and st.pane_idx < MAX_VIEWPORT_PANES:
            if gpu.active and gpu.vk.device != 0:
                gpu._wait_cmd_slot0()
            swap(gpu.vis_img, self.pane_targets[st.pane_idx].vis_img)
            swap(gpu.depth_img, self.pane_targets[st.pane_idx].depth_img)
            if gpu.active and gpu.vk.device != 0 and gpu.desc_set != 0:
                if gpu.vis_img.view != 0 and gpu.depth_img.view != 0:
                    gpu.vk.write_aaa_texture(gpu.desc_set, BIND_AAA_VIS_TEX, 0, gpu.samp_nearest, gpu.vis_img.view)
                    gpu.vk.write_aaa_texture(gpu.desc_set, BIND_AAA_DEPTH_TEX, 0, gpu.samp_linear_clamp, gpu.depth_img.view)
                # Refresh pane's own picking descriptor set to point at its freshly rendered vis/depth
                if self.pane_targets[st.pane_idx].desc_set != 0:
                    if self.pane_targets[st.pane_idx].vis_img.view != 0:
                        gpu.vk.write_aaa_texture(
                            self.pane_targets[st.pane_idx].desc_set,
                            BIND_AAA_VIS_TEX,
                            0,
                            gpu.samp_nearest,
                            self.pane_targets[st.pane_idx].vis_img.view,
                        )
                    if self.pane_targets[st.pane_idx].depth_img.view != 0:
                        gpu.vk.write_aaa_texture(
                            self.pane_targets[st.pane_idx].desc_set,
                            BIND_AAA_DEPTH_TEX,
                            0,
                            gpu.samp_linear_clamp,
                            self.pane_targets[st.pane_idx].depth_img.view,
                        )
            st.swapped_images = False

        gpu.output_w = st.prev_output_w
        gpu.output_h = st.prev_output_h
        gpu.render_w = st.prev_render_w
        gpu.render_h = st.prev_render_h
        gpu.enable_hiz_cull = st.prev_enable_hiz_cull
        gpu.hiz_valid = st.prev_hiz_valid
        gpu.commit_image_history = st.prev_commit_image_history
        gpu.image_history_valid = st.prev_image_history_valid
        gpu.tsr4_history_valid = st.prev_tsr4_history_valid
        gpu.tsr4_parity = st.prev_tsr4_parity
        gpu.tsr4_frames_executed = st.prev_tsr4_frames_executed
        gpu.has_prev_vp = st.prev_has_prev_vp
        gpu.prev_view_proj = st.prev_view_proj.copy()
        gpu.prev_cam_pos = st.prev_cam_pos
        gpu.frame_index = st.prev_frame_index
        gpu.tsr_history_weight = st.prev_tsr_history_weight
        st.active = False

    def pane_logical_rect(self, pi: Int) -> RectF:
        """Returns the owning pane's logical `RectF` (`4`=PiP, `0..3`=Quad-View, else main viewport panel)."""
        if pi == 4 and self.quad_view.pip_enabled and self.quad_view.pip_pane.active:
            return self.quad_view.pip_pane.rect
        if self.quad_view.enabled and pi >= 0 and pi < 4:
            return self.quad_view.panes[pi].rect
        return self.offscreen_viewport.panel_rect

    def capture_gpu_pane_texture(
        mut self,
        pane_idx: Int,
        mut renderer: ScalableRenderer,
    ) -> Int:
        """Copies the freshly rendered Vulkan GPU LDR output directly into the pane's persistent
        `PaneRenderTarget` bindless GPU texture slot via device-to-device `vkCmdCopyBufferToImage`
        (zero CPU readback, zero per-frame `ren.resize()`)."""
        if pane_idx < 0 or pane_idx >= MAX_VIEWPORT_PANES or not renderer.uses_vulkan():
            return -1
        ref gpu = renderer.gpu_slot[0]
        var sw = self.pane_targets[pane_idx].scissor_w
        var sh = self.pane_targets[pane_idx].scissor_h
        var w = min(gpu.output_w, sw) if sw > 0 else gpu.output_w
        var h = min(gpu.output_h, sh) if sh > 0 else gpu.output_h
        if not gpu.active or gpu.vk.device == 0 or w <= 0 or h <= 0 or gpu.buf_history.vk_buffer == 0:
            return -1
        var max_pix = max(gpu.output_w * gpu.output_h, gpu.render_w * gpu.render_h)
        var ldr_byte_off = max_pix * 24 * 4
        if ldr_byte_off + w * h * 4 > gpu.buf_history.size:
            return -1

        var rw = min(gpu.render_w, w) if gpu.render_w > 0 else w
        var rh = min(gpu.render_h, h) if gpu.render_h > 0 else h
        if not self.pane_targets[pane_idx].ensure_vulkan_allocated(gpu, w, h, rw, rh):
            return -1
        var dst_slot = self.pane_targets[pane_idx].color_slot
        self.pane_tex_dims[pane_idx] = (w, h)
        self.bind_pane_texture_slot(pane_idx, dst_slot, is_gpu_slot=True)

        gpu._wait_cmd_slot0()
        if not gpu.vk.begin_commands(0):
            return dst_slot
        gpu.vk.memory_barrier2(0, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ))
        ref dst_img = gpu.bindless_images[dst_slot]
        gpu.vk.transition_image(
            0, dst_img, LAYOUT_TRANSFER_TARGET,
            PIPELINE_ALL_COMMANDS, ACCESS_SHADER_READ,
            PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE,
        )
        gpu.vk.upload_image_mip(0, dst_img, gpu.buf_history, ldr_byte_off, 0, w, h)
        gpu.vk.transition_image(
            0, dst_img, LAYOUT_SHADER_READ_ONLY,
            PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE,
            PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER, ACCESS_SHADER_READ,
        )
        var fence: UInt64
        if gpu.prev_submitted_fence != 0:
            fence = gpu.vk.submit_with_wait(0, gpu.vk.timeline, gpu.prev_submitted_fence, PIPELINE_TRANSFER)
        else:
            fence = gpu.vk.submit(0)
        if fence != 0:
            gpu.prev_submitted_fence = fence
            self.gpu_pane_blits += 1
        return dst_slot

    def upload_and_bind_pane_pixels(
        mut self,
        pane_idx: Int,
        pixels: List[UInt32],
        width: Int,
        height: Int,
        mut renderer: ScalableRenderer,
    ) -> Int:
        """Stores offscreen pixels for `pane_idx` and uploads/updates a live Vulkan `RGBA8` bindless texture
        slot when Vulkan is active (or binds logical offscreen slot `pane_idx` in Tier-0 headless mode)."""
        if pane_idx < 0 or pane_idx >= MAX_VIEWPORT_PANES or width <= 0 or height <= 0:
            return -1
        if len(pixels) >= width * height:
            self.pane_pixels[pane_idx] = pixels.copy()
        if renderer.uses_vulkan() and len(pixels) >= width * height:
            var rgba = _argb_to_rgba8_bytes(pixels)
            var cur_slot = self.pane_tex_slots[pane_idx]
            var cur_dims = self.pane_tex_dims[pane_idx]
            if cur_slot >= 0 and self.pane_is_gpu_slot[pane_idx] and cur_dims[0] == width and cur_dims[1] == height:
                if renderer.gpu_slot[0].update_rgba8_region(cur_slot, 0, 0, width, height, rgba):
                    return cur_slot
            var fresh = renderer.upload_rgba8_texture(rgba, width, height)
            if fresh >= 0:
                self.pane_tex_dims[pane_idx] = (width, height)
                self.bind_pane_texture_slot(pane_idx, fresh, is_gpu_slot=True)
                return fresh
        # Tier-0 / headless: retain panel-scoped pixel buffer and update persistent PaneRenderTarget size ONLY on change
        _ = self.pane_targets[pane_idx].ensure_logical_size(width, height)
        self.pane_tex_dims[pane_idx] = (width, height)
        self.bind_pane_texture_slot(pane_idx, pane_idx, is_gpu_slot=False)
        return pane_idx

    def ensure_logical_pane_targets_bound(mut self):
        """Guarantees active offscreen panes (`0`, `1..3` in Quad-View, `4` in PiP) have valid bound
        `OffscreenViewportTarget` slots even before the first GPU upload."""
        if self.pane_tex_slots[0] < 0:
            self.bind_pane_texture_slot(0, 0, is_gpu_slot=False)
        if self.quad_view.enabled:
            for pi in range(4):
                if self.pane_tex_slots[pi] < 0:
                    self.bind_pane_texture_slot(pi, pi, is_gpu_slot=False)
        if self.quad_view.pip_enabled and self.quad_view.pip_pane.active:
            if self.pane_tex_slots[4] < 0:
                self.bind_pane_texture_slot(4, 4, is_gpu_slot=False)

    def has_bound_pane_target(self, pane_idx: Int = 0) -> Bool:
        """True when pane `pane_idx` has a bound panel-scoped `OffscreenViewportTarget` texture slot."""
        if pane_idx >= 0 and pane_idx < len(self.pane_tex_slots):
            return self.pane_tex_slots[pane_idx] >= 0
        return False

    def any_bound_pane_target(self) -> Bool:
        """True when any viewport pane (single offscreen target, Quad-View pane, or PiP) is bound."""
        if self.offscreen_viewport.color_slot >= 0:
            return True
        for i in range(len(self.pane_tex_slots)):
            if self.pane_tex_slots[i] >= 0:
                return True
        return False

    def pane_at_point(self, logical_x: Float32, logical_y: Float32) -> Int:
        """Returns the active viewport pane index (`4`=PiP, `0..3`=Quad-View, `0`=Single) containing `(logical_x, logical_y)`."""
        if self.quad_view.pip_enabled and self.quad_view.pip_pane.active:
            if self.quad_view.pip_pane.rect.contains(logical_x, logical_y):
                return 4
        if self.quad_view.enabled:
            for pi in range(4):
                if self.quad_view.panes[pi].active and self.quad_view.panes[pi].rect.contains(logical_x, logical_y):
                    return pi
        return 0

    def route_pane_pick(
        self,
        logical_x: Float32,
        logical_y: Float32,
        ui_scale: Float32,
    ) -> Tuple[Int, Int, Int, Bool, Float32]:
        """Routes a logical pointer coordinate into panel-local pixel coordinates
        `(pane_idx, px, py, is_ortho, ortho_half_height)` using the target pane's `OffscreenViewportTarget` rect."""
        var pi = self.pane_at_point(logical_x, logical_y)
        var s = ui_scale if ui_scale > Float32(0.0) else Float32(1.0)
        var rect: RectF
        var is_ortho: Bool
        var ortho_hh = self.quad_view.ortho_half_height
        if pi == 4 and self.quad_view.pip_enabled and self.quad_view.pip_pane.active:
            rect = self.quad_view.pip_pane.rect
            is_ortho = self.quad_view.pip_pane.cam_ortho
        elif self.quad_view.enabled and pi >= 0 and pi < 4:
            rect = self.quad_view.panes[pi].rect
            is_ortho = self.quad_view.panes[pi].cam_ortho
        else:
            rect = self.offscreen_viewport.panel_rect
            is_ortho = self.quad_view.panes[0].cam_ortho if len(self.quad_view.panes) > 0 else self.camera.ortho
        var lx = logical_x - rect.x
        var ly = logical_y - rect.y
        var px = Int(lx * s)
        var py = Int(ly * s)
        return (pi, px, py, is_ortho, ortho_hh)

    def _sync_picker_pane_metadata(mut self, pi: Int, ui_scale: Float32):
        """Configures `self.pane_pickers[pi]` with pane dimensions and camera pose."""
        var s = ui_scale if ui_scale > Float32(0.0) else Float32(1.0)
        if pi == 4 and self.quad_view.pip_enabled and self.quad_view.pip_pane.active:
            ref pip = self.quad_view.pip_pane
            self.pane_pickers[pi].configure_pane_target(pi, max(1, Int(pip.rect.w * s)), max(1, Int(pip.rect.h * s)))
            self.pane_pickers[pi].configure_pane_camera(
                pip.cam_pos, pip.cam_fwd, pip.cam_right, pip.cam_up, pip.fov_y_deg, self.camera.near_z
            )
        elif self.quad_view.enabled and pi >= 0 and pi < 4:
            ref qp = self.quad_view.panes[pi]
            self.pane_pickers[pi].configure_pane_target(pi, max(1, Int(qp.rect.w * s)), max(1, Int(qp.rect.h * s)))
            self.pane_pickers[pi].configure_pane_camera(
                qp.cam_pos, qp.cam_fwd, qp.cam_right, qp.cam_up, qp.fov_y_deg, self.camera.near_z
            )
        else:
            var pw = max(1, Int(self.offscreen_viewport.panel_rect.w * s))
            var ph = max(1, Int(self.offscreen_viewport.panel_rect.h * s))
            self.pane_pickers[pi].configure_pane_target(pi, pw, ph)
            self.pane_pickers[pi].configure_pane_camera(
                self.camera.pos, self.camera.fwd, self.camera.right, self.camera.up,
                self.camera.fov_y_deg, self.camera.near_z,
            )

    def queue_routed_point_pick(
        mut self,
        logical_x: Float32,
        logical_y: Float32,
        ui_scale: Float32,
        far_z: Float32 = 1000.0,
    ) -> Tuple[Int, UInt64]:
        """Routes `(logical_x, logical_y)` to its owning offscreen pane and queues a 1-pixel pick on
        that pane's `VisBufferGpuPicker`, returning `(pane_idx, request_id)`."""
        var routed = self.route_pane_pick(logical_x, logical_y, ui_scale)
        var pi = max(0, min(MAX_VIEWPORT_PANES - 1, routed[0]))
        self.last_routed_pane_idx = pi
        self._sync_picker_pane_metadata(pi, ui_scale)
        var rid = self.pane_pickers[pi].request_pick(
            routed[1],
            routed[2],
            is_ortho=routed[3],
            ortho_half_height=routed[4],
            far_z=far_z,
            pane_id=pi,
        )
        return (pi, rid)

    def queue_routed_box_pick(
        mut self,
        lx0: Float32,
        ly0: Float32,
        lx1: Float32,
        ly1: Float32,
        ui_scale: Float32,
        additive: Bool = False,
        toggle: Bool = False,
    ) -> Tuple[Int, UInt64]:
        """Routes a marquee selection drag to its owning pane's `VisBufferGpuPicker`."""
        var r0 = self.route_pane_pick(lx0, ly0, ui_scale)
        var r1 = self.route_pane_pick(lx1, ly1, ui_scale)
        var pi = max(0, min(MAX_VIEWPORT_PANES - 1, r0[0]))
        self.last_routed_pane_idx = pi
        self._sync_picker_pane_metadata(pi, ui_scale)
        var rect = MarqueeSelectionRect(r0[1], r0[2], r1[1], r1[2], additive, toggle, pane_id=pi)
        var req_id = self.pane_pickers[pi].request_box_pick(rect)
        self.last_box_pick_request_id = req_id
        self.last_box_pick_additive = additive
        self.last_box_pick_toggle = toggle
        return (pi, req_id)

    def sync_offscreen_viewports(
        mut self,
        panel_in: RectF,
        screen_w: Float32,
        screen_h: Float32,
        ui_scale: Float32,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        cam_right: Vec3,
        cam_up: Vec3,
        cam_target: Vec3,
        fov_y_deg: Float32,
        near_z: Float32,
        far_z: Float32,
        is_ortho: Bool,
        ortho_half_height: Float32,
    ):
        """Synchronizes canonical camera state, panel-scoped offscreen viewport targets & Quad-View/PiP panes."""
        self.camera.pos = cam_pos
        self.camera.fwd = cam_fwd
        self.camera.right = cam_right
        self.camera.up = cam_up
        self.camera.target = cam_target
        self.camera.fov_y_deg = fov_y_deg
        self.camera.near_z = near_z
        self.camera.far_z = far_z
        self.camera.ortho = is_ortho
        self.camera.ortho_half_height = ortho_half_height

        var panel = panel_in
        if panel.w <= Float32(1.0) or panel.h <= Float32(1.0):
            panel = RectF(0.0, 0.0, max(Float32(1.0), screen_w), max(Float32(1.0), screen_h))
        _ = self.offscreen_viewport.resize_if_needed(panel, ui_scale)
        var off_xf = ViewportTransform.from_offscreen_panel(panel, ui_scale)
        self.viewport_xf = off_xf
        self.offscreen_viewport.panel_rect = off_xf.panel
        self.quad_view.focus_target = cam_target
        self.quad_view.ortho_half_height = ortho_half_height
        self.quad_view.sync_layout(
            panel,
            ui_scale,
            cam_pos,
            cam_fwd,
            cam_right,
            cam_up,
            fov_y_deg,
            near_z,
            far_z,
            is_ortho,
        )

    def composite_bound_panes(self, mut dl: UiDrawList) -> Int:
        """Composites all bound single-pane, Quad-View, and PiP offscreen color attachments into
        `UiDrawList` via `add_image`."""
        var drawn = 0
        if self.quad_view.enabled:
            for pi in range(4):
                ref pane = self.quad_view.panes[pi]
                var slot = self.pane_tex_slots[pi] if pi < len(self.pane_tex_slots) else -1
                if pane.active and slot >= 0 and pane.rect.w > Float32(1.0) and pane.rect.h > Float32(1.0):
                    var tint = UInt32(0xFFFFFFFF) if self.pane_is_gpu_slot[pi] else UInt32(0x00FFFFFF)
                    dl.add_image(slot, pane.rect.x, pane.rect.y, pane.rect.w, pane.rect.h, tint_color=tint)
                    drawn += 1
        else:
            var single_slot = self.offscreen_viewport.color_slot
            if single_slot < 0 and len(self.pane_tex_slots) > 0:
                single_slot = self.pane_tex_slots[0]
            var sr = self.offscreen_viewport.panel_rect
            if single_slot >= 0 and sr.w > Float32(1.0) and sr.h > Float32(1.0):
                var tint = UInt32(0xFFFFFFFF) if self.pane_is_gpu_slot[0] else UInt32(0x00FFFFFF)
                dl.add_image(single_slot, sr.x, sr.y, sr.w, sr.h, tint_color=tint)
                drawn += 1
        if self.quad_view.pip_enabled and self.quad_view.pip_pane.active:
            var pip_slot = self.pane_tex_slots[4] if len(self.pane_tex_slots) > 4 else -1
            ref pip = self.quad_view.pip_pane
            if pip_slot >= 0 and pip.rect.w > Float32(1.0) and pip.rect.h > Float32(1.0):
                var tint = UInt32(0xFFFFFFFF) if self.pane_is_gpu_slot[4] else UInt32(0x00FFFFFF)
                dl.add_image(
                    pip_slot,
                    pip.rect.x,
                    pip.rect.y,
                    pip.rect.w,
                    pip.rect.h,
                    tint_color=tint,
                    corner_radius=Float32(6.0),
                )
                drawn += 1
        return drawn

    @staticmethod
    def queue_point_pick(
        mut picker: VisBufferGpuPicker,
        out_px: Int,
        out_py: Int,
        is_ortho: Bool,
        ortho_half_height: Float32,
        far_z: Float32 = 1000.0,
        pane_id: Int = 0,
    ) -> UInt64:
        """Queues a GPU 1-pixel VisBuffer pick forwarding orthographic projection parameters."""
        return picker.request_pick(
            out_px,
            out_py,
            is_ortho=is_ortho,
            ortho_half_height=ortho_half_height,
            far_z=far_z,
            pane_id=pane_id,
        )

    def queue_box_pick(
        mut self,
        mut picker: VisBufferGpuPicker,
        x0: Int,
        y0: Int,
        x1: Int,
        y1: Int,
        additive: Bool = False,
        toggle: Bool = False,
        pane_id: Int = 0,
    ) -> UInt64:
        """Queues a GPU `visbuffer_box_pick_shader` marquee selection scan."""
        var rect = MarqueeSelectionRect(x0, y0, x1, y1, additive, toggle, pane_id=pane_id)
        var req_id = picker.request_box_pick(rect)
        self.last_box_pick_request_id = req_id
        self.last_box_pick_additive = additive
        self.last_box_pick_toggle = toggle
        return req_id

    @staticmethod
    def resolve_visbuffer_box_hits(
        rect: MarqueeSelectionRect,
        vis_w0: List[UInt32],
        vis_w1: List[UInt32],
        buf_w: Int,
        buf_h: Int,
        instance_to_entity: List[Int],
        excluded: List[Int],
    ) -> List[Int]:
        """Resolves unique entity IDs inside `rect` against a VisBuffer grid, excluding hidden/locked."""
        return box_pick_ids(rect, vis_w0, vis_w1, buf_w, buf_h, instance_to_entity, excluded)
