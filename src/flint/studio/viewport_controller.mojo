"""Flint Studio Multi-Pane Offscreen Viewport, Ortho Forwarding & GPU Box-Pick Controller
(`flint.studio.viewport_controller`).

Extracted out of `studio_app.mojo` to cleanly isolate:
  - Panel-scoped `OffscreenViewportTarget` & 4-pane `QuadViewLayout` + PiP synchronization
  - Compositing bound offscreen viewport color targets directly into `UiDrawList` via `add_image`
  - Orthographic-aware 1-pixel and GPU `visbuffer_box_pick_shader` marquee picking dispatch
"""
from std.collections import List
from flint.core.math import Vec3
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


struct StudioViewportController(Copyable, Movable):
    """Owns multi-pane offscreen viewport layout, texture compositing slots, and GPU pick forwarding."""
    var offscreen_viewport: OffscreenViewportTarget
    var quad_view: QuadViewLayout
    var pane_tex_slots: List[Int]  # [0..3] quad panes, [4] PiP pane; -1 = unbound
    var last_box_pick_request_id: UInt64
    var last_box_pick_additive: Bool
    var last_box_pick_toggle: Bool

    def __init__(out self):
        self.offscreen_viewport = OffscreenViewportTarget(0)
        self.quad_view = QuadViewLayout()
        self.pane_tex_slots = List[Int](length=5, fill=-1)
        self.last_box_pick_request_id = UInt64(0)
        self.last_box_pick_additive = False
        self.last_box_pick_toggle = False

    def bind_pane_texture_slot(mut self, pane_idx: Int, tex_slot: Int):
        """Binds a Vulkan/UI texture slot to Quad-View pane `0..3` or PiP pane `4` for `add_image` compositing."""
        if pane_idx >= 0 and pane_idx < len(self.pane_tex_slots):
            self.pane_tex_slots[pane_idx] = tex_slot
            if pane_idx == 0:
                self.offscreen_viewport.color_slot = tex_slot
            if pane_idx < 4:
                self.quad_view.panes[pane_idx].target.color_slot = tex_slot
            else:
                self.quad_view.pip_pane.target.color_slot = tex_slot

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
        """Routes a logical pointer coordinate into panel-local pixel coordinates `(pane_idx, px, py, is_ortho, ortho_half_height)`
        using the target pane's `OffscreenViewportTarget` rect (no full-window `panel_centre_shoulder_offset` workaround)."""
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
            is_ortho = self.quad_view.panes[0].cam_ortho if len(self.quad_view.panes) > 0 else False
        var lx = logical_x - rect.x
        var ly = logical_y - rect.y
        var px = Int(lx * s)
        var py = Int(ly * s)
        return (pi, px, py, is_ortho, ortho_hh)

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
        """Synchronizes panel-scoped offscreen viewport targets & Quad-View/PiP panes."""
        var panel = panel_in
        if panel.w <= Float32(1.0) or panel.h <= Float32(1.0):
            panel = RectF(0.0, 0.0, screen_w, screen_h)
        _ = self.offscreen_viewport.resize_if_needed(panel, ui_scale)
        var off_xf = ViewportTransform.from_offscreen_panel(panel, ui_scale)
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
        """Composites any bound single-pane, Quad-View, or PiP offscreen color attachments into `UiDrawList` via `add_image`."""
        var drawn = 0
        if self.quad_view.enabled:
            for pi in range(4):
                ref pane = self.quad_view.panes[pi]
                var slot = self.pane_tex_slots[pi] if pi < len(self.pane_tex_slots) else -1
                if pane.active and slot >= 0 and pane.rect.w > Float32(1.0) and pane.rect.h > Float32(1.0):
                    dl.add_image(slot, pane.rect.x, pane.rect.y, pane.rect.w, pane.rect.h)
                    drawn += 1
        else:
            var single_slot = self.offscreen_viewport.color_slot
            if single_slot < 0 and len(self.pane_tex_slots) > 0:
                single_slot = self.pane_tex_slots[0]
            var sr = self.offscreen_viewport.panel_rect
            if single_slot >= 0 and sr.w > Float32(1.0) and sr.h > Float32(1.0):
                dl.add_image(single_slot, sr.x, sr.y, sr.w, sr.h)
                drawn += 1
        if self.quad_view.pip_enabled and self.quad_view.pip_pane.active:
            var pip_slot = self.pane_tex_slots[4] if len(self.pane_tex_slots) > 4 else -1
            ref pip = self.quad_view.pip_pane
            if pip_slot >= 0 and pip.rect.w > Float32(1.0) and pip.rect.h > Float32(1.0):
                dl.add_image(
                    pip_slot,
                    pip.rect.x,
                    pip.rect.y,
                    pip.rect.w,
                    pip.rect.h,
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
    ) -> UInt64:
        """Queues a GPU 1-pixel VisBuffer pick forwarding orthographic projection parameters."""
        return picker.request_pick(
            out_px,
            out_py,
            is_ortho=is_ortho,
            ortho_half_height=ortho_half_height,
            far_z=far_z,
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
    ) -> UInt64:
        """Queues a GPU `visbuffer_box_pick_shader` marquee selection scan."""
        var rect = MarqueeSelectionRect(x0, y0, x1, y1, additive, toggle)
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
