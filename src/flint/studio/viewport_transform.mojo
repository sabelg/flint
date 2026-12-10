"""One coordinate model for the Studio 3D viewport (`flint.studio.viewport_transform`).

The scene renderer draws into the whole render target (the window), with the window's aspect ratio
and centre, and the dock panels are painted on top; the "SceneViewport" panel is the hole the user
looks through. Every tool that turns a mouse position into a ray, or a world point into a screen
point, therefore has to project with the *render target*, not with the panel rect: the panel is only
a clip and input region. Before this module each call site picked its own rect (panel or target)
and its own pixel space (logical UI points or physical pixels), so the gizmo, agent overlays, drop
placement and GPU picks disagreed whenever panels were docked or the UI scale was not 100%.

`ViewportTransform` carries both rects in logical UI points plus the UI scale, and hands out the
numbers each consumer needs:
  - `proj_*` / `proj_phys_*`: the projection rect (render target) in logical / physical pixels.
  - `panel` / `panel_phys()`: the clip / hit-test rect in logical / physical pixels.
  - `ray_logical`, `ray_phys`: camera rays from a mouse position.
  - `hud_view_proj`: a view-projection whose NDC spans the panel, for overlays that lay themselves
    out inside the panel rect but must land on the rendered pixels.
"""
from std.collections import List
from std.math import abs, isfinite, max, min
from flint.core.math import Mat4, Vec3
from flint.render.render_world import make_rh_reverse_z_perspective
from flint.studio.gizmo import (
    ViewportRay,
    gizmo_world_scale,
    gizmo_world_scale_ortho,
    project_world_to_viewport,
    project_world_to_viewport_ortho,
)
from flint.ui.flexbox_dock import RectF

comptime VP_PANE_PERSP: Int = 0
comptime VP_PANE_ORTHO_TOP: Int = 1
comptime VP_PANE_ORTHO_FRONT: Int = 2
comptime VP_PANE_ORTHO_RIGHT: Int = 3
comptime VP_PANE_PIP: Int = 4


def make_rh_reverse_z_ortho(
    left: Float32,
    right: Float32,
    bottom: Float32,
    top: Float32,
    near_z: Float32,
    far_z: Float32,
) -> Mat4:
    """Right-handed Reverse-Z orthographic projection matrix (`z_view=near_z -> 1.0`, `far_z -> 0.0`)."""
    var w = right - left
    var h = top - bottom
    var d = far_z - near_z
    if abs(w) < Float32(1.0e-5):
        w = Float32(1.0)
    if abs(h) < Float32(1.0e-5):
        h = Float32(1.0)
    if abs(d) < Float32(1.0e-5):
        d = Float32(1.0)
    var m = Mat4()
    m.set(0, 0, Float32(2.0) / w)
    m.set(0, 3, -(right + left) / w)
    m.set(1, 1, Float32(2.0) / h)
    m.set(1, 3, -(top + bottom) / h)
    # View space looks along -Z, so z_eye = -z_view:
    # m[2,2] * (-near_z) + m[2,3] = 1.0, m[2,2] * (-far_z) + m[2,3] = 0.0
    m.set(2, 2, Float32(1.0) / d)
    m.set(2, 3, far_z / d)
    m.set(3, 3, Float32(1.0))
    return m^


def make_rh_reverse_z_ortho_symmetric(
    half_w: Float32,
    half_h: Float32,
    near_z: Float32,
    far_z: Float32,
) -> Mat4:
    """Symmetric RH Reverse-Z orthographic projection for `[-half_w, half_w] x [-half_h, half_h]`."""
    var hw = max(Float32(1.0e-3), half_w) if isfinite(half_w) else Float32(5.0)
    var hh = max(Float32(1.0e-3), half_h) if isfinite(half_h) else Float32(5.0)
    return make_rh_reverse_z_ortho(-hw, hw, -hh, hh, near_z, far_z)


def hud_view_matrix(cam_pos: Vec3, cam_fwd: Vec3, cam_right: Vec3, cam_up: Vec3) -> Mat4:
    """RH `-Z`-forward view matrix (for `make_rh_reverse_z_perspective`) whose `+X` is the renderer's
    `cam_right` and `+Y` its `cam_up`, so projected points land where the renderer draws them."""
    var r = cam_right.normalized()
    var u = cam_up.normalized()
    var b = -cam_fwd.normalized()
    var m = Mat4()
    m.set(0, 0, r.x); m.set(0, 1, r.y); m.set(0, 2, r.z); m.set(0, 3, -r.dot(cam_pos))
    m.set(1, 0, u.x); m.set(1, 1, u.y); m.set(1, 2, u.z); m.set(1, 3, -u.dot(cam_pos))
    m.set(2, 0, b.x); m.set(2, 1, b.y); m.set(2, 2, b.z); m.set(2, 3, -b.dot(cam_pos))
    m.set(3, 0, Float32(0.0)); m.set(3, 1, Float32(0.0)); m.set(3, 2, Float32(0.0)); m.set(3, 3, Float32(1.0))
    return m^


@fieldwise_init
struct ViewportTransform(Copyable, ImplicitlyCopyable, Movable):
    var panel: RectF
    """The SceneViewport panel in logical UI points (clip + input region)."""
    var target_w: Float32
    """Render-target width in logical UI points (the renderer draws the whole window)."""
    var target_h: Float32
    var ui_scale: Float32
    """Physical pixels per logical UI point."""

    @staticmethod
    def from_logical(panel: RectF, screen_w_logical: Float32, screen_h_logical: Float32, ui_scale: Float32) -> Self:
        var s = ui_scale if (isfinite(ui_scale) and ui_scale > Float32(0.0)) else Float32(1.0)
        return Self(panel, max(Float32(1.0), screen_w_logical), max(Float32(1.0), screen_h_logical), s)

    @staticmethod
    def from_physical(panel_phys: RectF, screen_w_phys: Int, screen_h_phys: Int, ui_scale: Float32) -> Self:
        var s = ui_scale if (isfinite(ui_scale) and ui_scale > Float32(0.0)) else Float32(1.0)
        var p = RectF(panel_phys.x / s, panel_phys.y / s, panel_phys.w / s, panel_phys.h / s)
        return Self(p, Float32(max(1, screen_w_phys)) / s, Float32(max(1, screen_h_phys)) / s, s)

    # ---- Projection rect (what the renderer's camera covers) ----
    @always_inline
    def proj_x(self) -> Float32:
        return Float32(0.0)

    @always_inline
    def proj_y(self) -> Float32:
        return Float32(0.0)

    @always_inline
    def proj_w(self) -> Float32:
        return self.target_w

    @always_inline
    def proj_h(self) -> Float32:
        return self.target_h

    @always_inline
    def proj_phys_w(self) -> Float32:
        return self.target_w * self.ui_scale

    @always_inline
    def proj_phys_h(self) -> Float32:
        return self.target_h * self.ui_scale

    def panel_phys(self) -> RectF:
        var s = self.ui_scale
        return RectF(self.panel.x * s, self.panel.y * s, self.panel.w * s, self.panel.h * s)

    # ---- Rays ----
    def ray_logical(
        self, x: Float32, y: Float32, cam_pos: Vec3, cam_fwd: Vec3, cam_right: Vec3, cam_up: Vec3, fov_y_deg: Float32
    ) -> ViewportRay:
        return ViewportRay.from_screen(
            x, y, Float32(0.0), Float32(0.0), self.target_w, self.target_h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg
        )

    def ray_phys(
        self, x: Float32, y: Float32, cam_pos: Vec3, cam_fwd: Vec3, cam_right: Vec3, cam_up: Vec3, fov_y_deg: Float32
    ) -> ViewportRay:
        return ViewportRay.from_screen(
            x, y, Float32(0.0), Float32(0.0), self.proj_phys_w(), self.proj_phys_h(),
            cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg,
        )

    # ---- Overlays laid out in the panel ----
    def hud_view_proj(
        self,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        cam_right: Vec3,
        cam_up: Vec3,
        fov_y_deg: Float32,
        near_z: Float32,
        far_z: Float32,
    ) -> Mat4:
        """View-projection with the renderer's (render-target) aspect, re-mapped so NDC -1..1 spans the
        panel rect. Overlays that map NDC into `panel` then land exactly on the rendered pixels.

        The view is built from the renderer's own basis (`cam_right = up x fwd`, as in the AAA renderer
        and `CameraRig`), not from `make_rh_look_at` (whose right is `fwd x up`, which mirrors overlays)."""
        var fov_rad = fov_y_deg * Float32(3.14159265358979 / 180.0)
        var view_m = hud_view_matrix(cam_pos, cam_fwd, cam_right, cam_up)
        var proj_m = make_rh_reverse_z_perspective(fov_rad, self.target_w / self.target_h, near_z, far_z)
        var pw = max(Float32(1.0), self.panel.w)
        var ph = max(Float32(1.0), self.panel.h)
        # Screen x_px = (ndc+1)/2 * W; panel ndc' = 2(x_px - px)/pw - 1  =>  ndc' = ndc*W/pw + (W - 2px)/pw - 1.
        # Screen y_px = (1-ndc)/2 * H (y down); panel ndc'_y = 1 - 2(y_px - py)/ph => ndc'_y = ndc*H/ph + 1 - (H - 2py)/ph.
        var remap = Mat4()
        remap.set(0, 0, self.target_w / pw)
        remap.set(0, 3, (self.target_w - Float32(2.0) * self.panel.x) / pw - Float32(1.0))
        remap.set(1, 1, self.target_h / ph)
        remap.set(1, 3, Float32(1.0) - (self.target_h - Float32(2.0) * self.panel.y) / ph)
        return remap.multiply(proj_m.multiply(view_m))

    @staticmethod
    def from_offscreen_panel(panel: RectF, ui_scale: Float32 = 1.0) -> Self:
        """Panel-scoped offscreen `ViewportTransform`: target dimensions match the panel rect directly
        (zero wasted shading behind docked panels, zero `shoulder_offset` compensation)."""
        var s = ui_scale if (isfinite(ui_scale) and ui_scale > Float32(0.0)) else Float32(1.0)
        return Self(panel, max(Float32(1.0), panel.w), max(Float32(1.0), panel.h), s)

    def ray_logical_ortho(
        self,
        x: Float32,
        y: Float32,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        cam_right: Vec3,
        cam_up: Vec3,
        ortho_half_height: Float32,
    ) -> ViewportRay:
        return ViewportRay.from_screen_ortho(
            x,
            y,
            self.panel.x,
            self.panel.y,
            max(Float32(1.0), self.panel.w),
            max(Float32(1.0), self.panel.h),
            cam_pos,
            cam_fwd,
            cam_right,
            cam_up,
            ortho_half_height,
        )

    def hud_view_proj_ortho(
        self,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        cam_right: Vec3,
        cam_up: Vec3,
        ortho_half_height: Float32,
        near_z: Float32,
        far_z: Float32,
    ) -> Mat4:
        """Panel-scoped Reverse-Z orthographic view-projection matrix."""
        var pw = max(Float32(1.0), self.panel.w)
        var ph = max(Float32(1.0), self.panel.h)
        var hh = max(Float32(1.0e-3), ortho_half_height) if isfinite(ortho_half_height) else Float32(5.0)
        var hw = hh * (pw / ph)
        var view_m = hud_view_matrix(cam_pos, cam_fwd, cam_right, cam_up)
        var proj_m = make_rh_reverse_z_ortho_symmetric(hw, hh, near_z, far_z)
        return proj_m.multiply(view_m)


@fieldwise_init
struct OffscreenViewportTarget(Copyable, ImplicitlyCopyable, Movable):
    """Panel-scoped offscreen render target (Color + VisBuffer + Reverse-Z Depth) sampled by `UiDrawList`."""
    var target_id: Int
    var panel_rect: RectF
    var phys_w: Int
    var phys_h: Int
    var color_slot: Int
    var visbuffer_slot: Int
    var depth_slot: Int
    var dirty: Bool
    var is_pip: Bool
    var render_scale: Float32

    def __init__(out self, target_id: Int = 0):
        self.target_id = target_id
        self.panel_rect = RectF(0.0, 0.0, 1280.0, 720.0)
        self.phys_w = 1280
        self.phys_h = 720
        self.color_slot = target_id * 3 + 0
        self.visbuffer_slot = target_id * 3 + 1
        self.depth_slot = target_id * 3 + 2
        self.dirty = True
        self.is_pip = False
        self.render_scale = Float32(1.0)

    @staticmethod
    def from_panel(
        target_id: Int,
        panel: RectF,
        ui_scale: Float32 = 1.0,
        is_pip: Bool = False,
        render_scale: Float32 = 1.0,
    ) -> Self:
        var s = ui_scale if (isfinite(ui_scale) and ui_scale > Float32(0.0)) else Float32(1.0)
        var rs = max(Float32(0.25), min(Float32(2.0), render_scale)) if isfinite(render_scale) else Float32(1.0)
        var pw = max(1, Int(max(Float32(1.0), panel.w) * s * rs + Float32(0.5)))
        var ph = max(1, Int(max(Float32(1.0), panel.h) * s * rs + Float32(0.5)))
        return Self(
            target_id,
            panel,
            pw,
            ph,
            target_id * 3 + 0,
            target_id * 3 + 1,
            target_id * 3 + 2,
            True,
            is_pip,
            rs,
        )

    def resize_if_needed(mut self, panel: RectF, ui_scale: Float32 = 1.0) -> Bool:
        var s = ui_scale if (isfinite(ui_scale) and ui_scale > Float32(0.0)) else Float32(1.0)
        var pw = max(1, Int(max(Float32(1.0), panel.w) * s * self.render_scale + Float32(0.5)))
        var ph = max(1, Int(max(Float32(1.0), panel.h) * s * self.render_scale + Float32(0.5)))
        var changed = (pw != self.phys_w) or (ph != self.phys_h)
        self.panel_rect = panel
        if changed:
            self.phys_w = pw
            self.phys_h = ph
            self.dirty = True
        return changed

    @always_inline
    def pixel_count(self) -> Int:
        return self.phys_w * self.phys_h

    def overdraw_savings_ratio(self, window_phys_w: Int, window_phys_h: Int) -> Float32:
        """Fraction of full-window pixels avoided by rendering panel-scoped instead of full swapchain."""
        var full = max(1, window_phys_w * window_phys_h)
        var saved = max(0, full - self.pixel_count())
        return Float32(saved) / Float32(full)


@fieldwise_init
struct ViewportPaneDesc(Copyable, Movable):
    """Describes a single offscreen-backed Studio viewport pane (Perspective, Top/Front/Right Ortho, or PiP)."""
    var pane_id: Int
    var kind: Int
    var label: String
    var rect: RectF
    var target: OffscreenViewportTarget
    var cam_pos: Vec3
    var cam_fwd: Vec3
    var cam_right: Vec3
    var cam_up: Vec3
    var fov_y_deg: Float32
    var cam_ortho: Bool
    var ortho_half_height: Float32
    var near_z: Float32
    var far_z: Float32
    var active: Bool

    def __init__(out self, pane_id: Int = 0, kind: Int = VP_PANE_PERSP, label: String = "Perspective"):
        self.pane_id = pane_id
        self.kind = kind
        self.label = label
        self.rect = RectF(0.0, 0.0, 1280.0, 720.0)
        self.target = OffscreenViewportTarget(pane_id)
        self.cam_pos = Vec3(0.0, 2.0, 6.0)
        self.cam_fwd = Vec3(0.0, 0.0, -1.0)
        self.cam_right = Vec3(1.0, 0.0, 0.0)
        self.cam_up = Vec3(0.0, 1.0, 0.0)
        self.fov_y_deg = Float32(55.0)
        self.cam_ortho = (kind != VP_PANE_PERSP and kind != VP_PANE_PIP)
        self.ortho_half_height = Float32(6.0)
        self.near_z = Float32(0.15)
        self.far_z = Float32(1000.0)
        self.active = True

    def aspect(self) -> Float32:
        return max(Float32(1.0), self.rect.w) / max(Float32(1.0), self.rect.h)

    def view_matrix(self) -> Mat4:
        return hud_view_matrix(self.cam_pos, self.cam_fwd, self.cam_right, self.cam_up)

    def proj_matrix(self) -> Mat4:
        if self.cam_ortho:
            var hh = max(Float32(1.0e-3), self.ortho_half_height)
            return make_rh_reverse_z_ortho_symmetric(hh * self.aspect(), hh, self.near_z, self.far_z)
        var fov_rad = self.fov_y_deg * Float32(3.14159265358979 / 180.0)
        return make_rh_reverse_z_perspective(fov_rad, self.aspect(), self.near_z, self.far_z)

    def view_proj_matrix(self) -> Mat4:
        return self.proj_matrix().multiply(self.view_matrix())

    def ray_at_logical(self, px: Float32, py: Float32) -> ViewportRay:
        if self.cam_ortho:
            return ViewportRay.from_screen_ortho(
                px, py, self.rect.x, self.rect.y, self.rect.w, self.rect.h,
                self.cam_pos, self.cam_fwd, self.cam_right, self.cam_up, self.ortho_half_height,
            )
        return ViewportRay.from_screen(
            px, py, self.rect.x, self.rect.y, self.rect.w, self.rect.h,
            self.cam_pos, self.cam_fwd, self.cam_right, self.cam_up, self.fov_y_deg,
        )

    def project_world(self, world_pt: Vec3) -> Tuple[Float32, Float32, Float32, Bool]:
        if self.cam_ortho:
            return project_world_to_viewport_ortho(
                world_pt, self.rect.x, self.rect.y, self.rect.w, self.rect.h,
                self.cam_pos, self.cam_fwd, self.cam_right, self.cam_up, self.ortho_half_height,
            )
        return project_world_to_viewport(
            world_pt, self.rect.x, self.rect.y, self.rect.w, self.rect.h,
            self.cam_pos, self.cam_fwd, self.cam_right, self.cam_up, self.fov_y_deg, self.near_z,
        )

    def gizmo_scale(self, gizmo_origin: Vec3, target_px: Float32 = 96.0) -> Float32:
        var vh = max(1, Int(self.rect.h))
        if self.cam_ortho:
            return gizmo_world_scale_ortho(self.ortho_half_height, vh, target_px)
        return gizmo_world_scale(gizmo_origin, self.cam_pos, self.cam_fwd, self.fov_y_deg, vh, target_px)

    def contains(self, x: Float32, y: Float32) -> Bool:
        return (
            x >= self.rect.x
            and x < self.rect.x + self.rect.w
            and y >= self.rect.y
            and y < self.rect.y + self.rect.h
        )


struct QuadViewLayout(Copyable, Movable):
    """Panel-scoped Single / Quad-View (Perspective + Top/Front/Right Ortho) + PiP viewport manager."""
    var enabled: Bool
    var active_pane: Int
    var split_x: Float32
    var split_y: Float32
    var focus_target: Vec3
    var ortho_half_height: Float32
    var ortho_distance: Float32
    var panes: List[ViewportPaneDesc]
    var pip_enabled: Bool
    var pip_pane: ViewportPaneDesc

    def __init__(out self):
        self.enabled = False
        self.active_pane = 0
        self.split_x = Float32(0.5)
        self.split_y = Float32(0.5)
        self.focus_target = Vec3(0.0, 0.0, 0.0)
        self.ortho_half_height = Float32(6.0)
        self.ortho_distance = Float32(25.0)
        self.panes = List[ViewportPaneDesc](capacity=4)
        self.panes.append(ViewportPaneDesc(0, VP_PANE_PERSP, "Perspective"))
        self.panes.append(ViewportPaneDesc(1, VP_PANE_ORTHO_TOP, "Top (Ortho)"))
        self.panes.append(ViewportPaneDesc(2, VP_PANE_ORTHO_FRONT, "Front (Ortho)"))
        self.panes.append(ViewportPaneDesc(3, VP_PANE_ORTHO_RIGHT, "Right (Ortho)"))
        self.pip_enabled = False
        self.pip_pane = ViewportPaneDesc(4, VP_PANE_PIP, "Camera PiP")
        self.pip_pane.active = False

    def __init__(out self, *, copy: Self):
        self.enabled = copy.enabled
        self.active_pane = copy.active_pane
        self.split_x = copy.split_x
        self.split_y = copy.split_y
        self.focus_target = copy.focus_target
        self.ortho_half_height = copy.ortho_half_height
        self.ortho_distance = copy.ortho_distance
        self.panes = copy.panes.copy()
        self.pip_enabled = copy.pip_enabled
        self.pip_pane = copy.pip_pane.copy()

    def configure_pip(
        mut self,
        enabled: Bool,
        cam_pos: Vec3,
        cam_target: Vec3,
        fov_y_deg: Float32 = 50.0,
        label: String = "Camera PiP",
    ):
        self.pip_enabled = enabled
        self.pip_pane.active = enabled
        self.pip_pane.label = label
        self.pip_pane.cam_pos = cam_pos
        var fwd = (cam_target - cam_pos).normalized()
        if fwd.length() < Float32(1.0e-4):
            fwd = Vec3(0.0, 0.0, -1.0)
        var world_up = Vec3(0.0, 1.0, 0.0)
        if abs(fwd.dot(world_up)) > Float32(0.98):
            world_up = Vec3(0.0, 0.0, -1.0)
        var right = fwd.cross(world_up).normalized()
        var up = right.cross(fwd).normalized()
        self.pip_pane.cam_fwd = fwd
        self.pip_pane.cam_right = right
        self.pip_pane.cam_up = up
        self.pip_pane.fov_y_deg = max(Float32(15.0), min(Float32(120.0), fov_y_deg))
        self.pip_pane.cam_ortho = False

    def sync_layout(
        mut self,
        panel: RectF,
        ui_scale: Float32,
        persp_pos: Vec3,
        persp_fwd: Vec3,
        persp_right: Vec3,
        persp_up: Vec3,
        fov_y_deg: Float32,
        near_z: Float32,
        far_z: Float32,
        persp_ortho: Bool = False,
    ):
        """Computes non-overlapping offscreen viewport pane rects & camera bases for Single/Quad/PiP."""
        var sx = max(Float32(0.2), min(Float32(0.8), self.split_x))
        var sy = max(Float32(0.2), min(Float32(0.8), self.split_y))
        var hh = max(Float32(0.25), self.ortho_half_height) if isfinite(self.ortho_half_height) else Float32(6.0)
        var dist = max(Float32(2.0), self.ortho_distance)

        if not self.enabled:
            self.panes[0].rect = panel
            self.panes[0].active = True
            self.panes[0].label = "Ortho" if persp_ortho else "Perspective"
            self.panes[0].cam_pos = persp_pos
            self.panes[0].cam_fwd = persp_fwd.normalized()
            self.panes[0].cam_right = persp_right.normalized()
            self.panes[0].cam_up = persp_up.normalized()
            self.panes[0].fov_y_deg = fov_y_deg
            self.panes[0].cam_ortho = persp_ortho
            self.panes[0].ortho_half_height = hh
            self.panes[0].near_z = near_z
            self.panes[0].far_z = far_z
            _ = self.panes[0].target.resize_if_needed(panel, ui_scale)
            for i in range(1, 4):
                self.panes[i].active = False
        else:
            var w0 = max(Float32(1.0), panel.w * sx)
            var w1 = max(Float32(1.0), panel.w - w0)
            var h0 = max(Float32(1.0), panel.h * sy)
            var h1 = max(Float32(1.0), panel.h - h0)
            var r_tl = RectF(panel.x, panel.y, w0, h0)
            var r_tr = RectF(panel.x + w0, panel.y, w1, h0)
            var r_bl = RectF(panel.x, panel.y + h0, w0, h1)
            var r_br = RectF(panel.x + w0, panel.y + h0, w1, h1)

            # 0: Perspective (or primary ortho if toggled)
            self.panes[0].rect = r_tl
            self.panes[0].active = True
            self.panes[0].label = "Ortho" if persp_ortho else "Perspective"
            self.panes[0].cam_pos = persp_pos
            self.panes[0].cam_fwd = persp_fwd.normalized()
            self.panes[0].cam_right = persp_right.normalized()
            self.panes[0].cam_up = persp_up.normalized()
            self.panes[0].fov_y_deg = fov_y_deg
            self.panes[0].cam_ortho = persp_ortho
            self.panes[0].ortho_half_height = hh
            self.panes[0].near_z = near_z
            self.panes[0].far_z = far_z
            _ = self.panes[0].target.resize_if_needed(r_tl, ui_scale)

            # 1: Top Ortho (looking -Y, up -Z, right +X)
            self.panes[1].rect = r_tr
            self.panes[1].active = True
            self.panes[1].cam_pos = self.focus_target + Vec3(0.0, dist, 0.0)
            self.panes[1].cam_fwd = Vec3(0.0, -1.0, 0.0)
            self.panes[1].cam_right = Vec3(1.0, 0.0, 0.0)
            self.panes[1].cam_up = Vec3(0.0, 0.0, -1.0)
            self.panes[1].cam_ortho = True
            self.panes[1].ortho_half_height = hh
            self.panes[1].near_z = Float32(0.05)
            self.panes[1].far_z = far_z
            _ = self.panes[1].target.resize_if_needed(r_tr, ui_scale)

            # 2: Front Ortho (looking -Z, up +Y, right +X)
            self.panes[2].rect = r_bl
            self.panes[2].active = True
            self.panes[2].cam_pos = self.focus_target + Vec3(0.0, 0.0, dist)
            self.panes[2].cam_fwd = Vec3(0.0, 0.0, -1.0)
            self.panes[2].cam_right = Vec3(1.0, 0.0, 0.0)
            self.panes[2].cam_up = Vec3(0.0, 1.0, 0.0)
            self.panes[2].cam_ortho = True
            self.panes[2].ortho_half_height = hh
            self.panes[2].near_z = Float32(0.05)
            self.panes[2].far_z = far_z
            _ = self.panes[2].target.resize_if_needed(r_bl, ui_scale)

            # 3: Right Ortho (looking -X, up +Y, right -Z)
            self.panes[3].rect = r_br
            self.panes[3].active = True
            self.panes[3].cam_pos = self.focus_target + Vec3(dist, 0.0, 0.0)
            self.panes[3].cam_fwd = Vec3(-1.0, 0.0, 0.0)
            self.panes[3].cam_right = Vec3(0.0, 0.0, -1.0)
            self.panes[3].cam_up = Vec3(0.0, 1.0, 0.0)
            self.panes[3].cam_ortho = True
            self.panes[3].ortho_half_height = hh
            self.panes[3].near_z = Float32(0.05)
            self.panes[3].far_z = far_z
            _ = self.panes[3].target.resize_if_needed(r_br, ui_scale)

        if self.pip_enabled:
            var inset = Float32(12.0)
            var pw = max(Float32(96.0), min(Float32(360.0), panel.w * Float32(0.28)))
            var ph = max(Float32(64.0), min(Float32(240.0), panel.h * Float32(0.28)))
            var pip_r = RectF(
                panel.x + max(inset, panel.w - pw - inset),
                panel.y + max(inset, panel.h - ph - inset),
                pw,
                ph,
            )
            self.pip_pane.rect = pip_r
            self.pip_pane.active = True
            self.pip_pane.target.is_pip = True
            self.pip_pane.near_z = near_z
            self.pip_pane.far_z = far_z
            _ = self.pip_pane.target.resize_if_needed(pip_r, ui_scale)
        else:
            self.pip_pane.active = False

    def active_pane_count(self) -> Int:
        var c = 4 if self.enabled else 1
        if self.pip_enabled:
            c += 1
        return c

    def pane_at(self, x: Float32, y: Float32) -> Int:
        if self.pip_enabled and self.pip_pane.contains(x, y):
            return VP_PANE_PIP
        var limit = 4 if self.enabled else 1
        for i in range(limit):
            if self.panes[i].active and self.panes[i].contains(x, y):
                return i
        return 0

    def total_shaded_pixels(self) -> Int:
        var total = 0
        var limit = 4 if self.enabled else 1
        for i in range(limit):
            if self.panes[i].active:
                total += self.panes[i].target.pixel_count()
        if self.pip_enabled and self.pip_pane.active:
            total += self.pip_pane.target.pixel_count()
        return total
