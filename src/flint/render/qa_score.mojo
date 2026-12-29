"""JSON-First Quantitative Visual & Motion QA with `suggested_patches` (`flint.render.qa_score`).

100% Pure Mojo 1.2:
  - `score_silhouette_masks(...)`: Computes global and per-part ROI silhouette IoU %,
    coverage %, under/over-coverage %, centroid shift `(dx, dy)` px, and 2D Chamfer
    boundary error (px) with machine-readable `suggested_patches`.
  - `render_silhouette_diff_heatmap(...)`: Renders a Green (match) / Red (missing) /
    Blue (protrusion) RGBA diff heatmap for instant visual verification.
  - `score_motion_trajectories(...)`: Evaluates foot-skate velocity, floor penetration,
    loop closure error, and timing delta (ms), emitting concrete `suggested_patches`.
  - `QaScoreReport.to_json(compact=True)`: 1-line summary on pass; full patch & part
    diagnostics on failure to minimize AI-agent token burn.
"""
from std.collections import List
from std.math import abs, max, min, sqrt
from flint.assets.json_write import json_quote
from flint.core.math import Vec3
from flint.render.flip import hdr_flip_error


struct QaRoi(Copyable, Movable):
    """Named normalized `[0..1]` region of interest for per-part silhouette QA."""

    var name: String
    var x0: Float32
    var y0: Float32
    var x1: Float32
    var y1: Float32

    def __init__(
        out self,
        name: String,
        x0: Float32,
        y0: Float32,
        x1: Float32,
        y1: Float32,
    ):
        self.name = name
        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1


struct SilhouetteMetrics(Copyable, ImplicitlyCopyable, Movable):
    var iou_pct: Float32
    var coverage_pct: Float32
    var over_pct: Float32
    var under_pct: Float32
    var shift_x_px: Float32
    var shift_y_px: Float32
    var mean_boundary_err_px: Float32
    var max_boundary_err_px: Float32
    var ref_pixels: Int
    var actual_pixels: Int

    def __init__(out self):
        self.iou_pct = 0.0
        self.coverage_pct = 0.0
        self.over_pct = 0.0
        self.under_pct = 0.0
        self.shift_x_px = 0.0
        self.shift_y_px = 0.0
        self.mean_boundary_err_px = 0.0
        self.max_boundary_err_px = 0.0
        self.ref_pixels = 0
        self.actual_pixels = 0


struct PartQaScore(Copyable, Movable):
    var name: String
    var metrics: SilhouetteMetrics

    def __init__(out self, name: String, metrics: SilhouetteMetrics):
        self.name = name
        self.metrics = metrics


struct SuggestedPatch(Copyable, Movable):
    var target: String
    var reason: String
    var param_a: Float32
    var param_b: Float32
    var frame_start: Int
    var frame_end: Int

    def __init__(
        out self,
        target: String,
        reason: String,
        param_a: Float32 = 0.0,
        param_b: Float32 = 0.0,
        frame_start: Int = -1,
        frame_end: Int = -1,
    ):
        self.target = target
        self.reason = reason
        self.param_a = param_a
        self.param_b = param_b
        self.frame_start = frame_start
        self.frame_end = frame_end

    def to_json(self) -> String:
        var s = (
            "{\"target\":"
            + json_quote(self.target)
            + ",\"reason\":"
            + json_quote(self.reason)
            + ",\"a\":"
            + String(self.param_a)
            + ",\"b\":"
            + String(self.param_b)
        )
        if self.frame_start >= 0:
            s += ",\"frames\":[" + String(self.frame_start) + "," + String(self.frame_end) + "]"
        s += "}"
        return s^


struct QaThresholds(Copyable, ImplicitlyCopyable, Movable):
    var min_iou_pct: Float32
    var max_boundary_err_px: Float32
    var max_shift_px: Float32
    var max_foot_skate_mps: Float32
    var max_floor_penetration_m: Float32
    var max_timing_delta_ms: Float32

    def __init__(
        out self,
        min_iou_pct: Float32 = 85.0,
        max_boundary_err_px: Float32 = 4.0,
        max_shift_px: Float32 = 4.0,
        max_foot_skate_mps: Float32 = 0.15,
        max_floor_penetration_m: Float32 = 0.02,
        max_timing_delta_ms: Float32 = 40.0,
    ):
        self.min_iou_pct = min_iou_pct
        self.max_boundary_err_px = max_boundary_err_px
        self.max_shift_px = max_shift_px
        self.max_foot_skate_mps = max_foot_skate_mps
        self.max_floor_penetration_m = max_floor_penetration_m
        self.max_timing_delta_ms = max_timing_delta_ms


struct MotionQaMetrics(Copyable, Movable):
    var max_foot_skate_mps: Float32
    var max_floor_penetration_m: Float32
    var loop_closure_err_m: Float32
    var timing_delta_ms: Float32
    var worst_frames: List[Int]

    def __init__(out self):
        self.max_foot_skate_mps = 0.0
        self.max_floor_penetration_m = 0.0
        self.loop_closure_err_m = 0.0
        self.timing_delta_ms = 0.0
        self.worst_frames = List[Int]()


struct QaScoreReport(Copyable, Movable):
    var passed: Bool
    var global_silhouette: SilhouetteMetrics
    var parts: List[PartQaScore]
    var motion: MotionQaMetrics
    var suggested_patches: List[SuggestedPatch]

    def __init__(out self):
        self.passed = True
        self.global_silhouette = SilhouetteMetrics()
        self.parts = List[PartQaScore]()
        self.motion = MotionQaMetrics()
        self.suggested_patches = List[SuggestedPatch]()

    def to_json(self, compact: Bool = True) -> String:
        var ok_str = "true" if self.passed else "false"
        if compact and self.passed:
            return (
                "{\"pass\":true,\"iou_pct\":"
                + String(self.global_silhouette.iou_pct)
                + ",\"boundary_err_px\":"
                + String(self.global_silhouette.mean_boundary_err_px)
                + ",\"skate_mps\":"
                + String(self.motion.max_foot_skate_mps)
                + ",\"patches\":0}"
            )
        var out = (
            "{\"pass\":"
            + ok_str
            + ",\"iou_pct\":"
            + String(self.global_silhouette.iou_pct)
            + ",\"coverage_pct\":"
            + String(self.global_silhouette.coverage_pct)
            + ",\"shift_xy_px\":["
            + String(self.global_silhouette.shift_x_px)
            + ","
            + String(self.global_silhouette.shift_y_px)
            + "],\"boundary_err_px\":"
            + String(self.global_silhouette.mean_boundary_err_px)
            + ",\"skate_mps\":"
            + String(self.motion.max_foot_skate_mps)
            + ",\"floor_pen_m\":"
            + String(self.motion.max_floor_penetration_m)
            + ",\"timing_delta_ms\":"
            + String(self.motion.timing_delta_ms)
            + ",\"parts\":["
        )
        for i in range(len(self.parts)):
            if i > 0:
                out += ","
            ref p = self.parts[i]
            out += (
                "{\"name\":"
                + json_quote(p.name)
                + ",\"iou_pct\":"
                + String(p.metrics.iou_pct)
                + ",\"coverage_pct\":"
                + String(p.metrics.coverage_pct)
                + ",\"boundary_err_px\":"
                + String(p.metrics.mean_boundary_err_px)
                + "}"
            )
        out += "],\"suggested_patches\":["
        for i in range(len(self.suggested_patches)):
            if i > 0:
                out += ","
            out += self.suggested_patches[i].to_json()
        out += "]}"
        return out^


def _chamfer_distance_to_boundary(mask: List[UInt8], w: Int, h: Int) -> List[Float32]:
    """2-pass Chamfer 3-4 distance transform to foreground boundary pixels (exact O(W*H))."""
    var big = Float32(w + h + 10)
    var dist = List[Float32](length=w * h, fill=big)
    for y in range(h):
        for x in range(w):
            var idx = y * w + x
            if mask[idx] == UInt8(0):
                continue
            var is_edge = (
                x == 0
                or y == 0
                or x == w - 1
                or y == h - 1
                or mask[idx - 1] == UInt8(0)
                or mask[idx + 1] == UInt8(0)
                or mask[idx - w] == UInt8(0)
                or mask[idx + w] == UInt8(0)
            )
            if is_edge:
                dist[idx] = Float32(0.0)
    # Forward pass
    for y in range(h):
        for x in range(w):
            var idx = y * w + x
            var d = dist[idx]
            if x > 0:
                d = min(d, dist[idx - 1] + Float32(1.0))
            if y > 0:
                d = min(d, dist[idx - w] + Float32(1.0))
                if x > 0:
                    d = min(d, dist[idx - w - 1] + Float32(1.4142135))
                if x + 1 < w:
                    d = min(d, dist[idx - w + 1] + Float32(1.4142135))
            dist[idx] = d
    # Backward pass
    for ry in range(h):
        var y = h - 1 - ry
        for rx in range(w):
            var x = w - 1 - rx
            var idx = y * w + x
            var d = dist[idx]
            if x + 1 < w:
                d = min(d, dist[idx + 1] + Float32(1.0))
            if y + 1 < h:
                d = min(d, dist[idx + w] + Float32(1.0))
                if x > 0:
                    d = min(d, dist[idx + w - 1] + Float32(1.4142135))
                if x + 1 < w:
                    d = min(d, dist[idx + w + 1] + Float32(1.4142135))
            dist[idx] = d
    return dist^


def _eval_silhouette_region(
    actual: List[UInt8],
    reference: List[UInt8],
    dt_ref: List[Float32],
    dt_act: List[Float32],
    w: Int,
    h: Int,
    x0: Int,
    y0: Int,
    x1: Int,
    y1: Int,
) -> SilhouetteMetrics:
    var m = SilhouetteMetrics()
    var inter = 0
    var union_count = 0
    var over = 0
    var under = 0
    var sum_ax = Float64(0.0)
    var sum_ay = Float64(0.0)
    var sum_rx = Float64(0.0)
    var sum_ry = Float64(0.0)
    var b_err_sum = Float64(0.0)
    var b_cnt = 0
    var b_max = Float32(0.0)

    for y in range(max(0, y0), min(h, y1)):
        for x in range(max(0, x0), min(w, x1)):
            var idx = y * w + x
            var a = actual[idx] != UInt8(0)
            var r = reference[idx] != UInt8(0)
            if a:
                m.actual_pixels += 1
                sum_ax += Float64(x)
                sum_ay += Float64(y)
            if r:
                m.ref_pixels += 1
                sum_rx += Float64(x)
                sum_ry += Float64(y)
            if a and r:
                inter += 1
                union_count += 1
            elif a and not r:
                over += 1
                union_count += 1
            elif r and not a:
                under += 1
                union_count += 1

            # Symmetric boundary error at boundary pixels of both masks
            if dt_act[idx] == Float32(0.0):
                var d = dt_ref[idx]
                b_err_sum += Float64(d)
                b_cnt += 1
                if d > b_max:
                    b_max = d
            if dt_ref[idx] == Float32(0.0):
                var d = dt_act[idx]
                b_err_sum += Float64(d)
                b_cnt += 1
                if d > b_max:
                    b_max = d

    if union_count > 0:
        m.iou_pct = Float32(100.0) * Float32(inter) / Float32(union_count)
    if m.ref_pixels > 0:
        m.coverage_pct = Float32(100.0) * Float32(inter) / Float32(m.ref_pixels)
        m.under_pct = Float32(100.0) * Float32(under) / Float32(m.ref_pixels)
        m.over_pct = Float32(100.0) * Float32(over) / Float32(m.ref_pixels)
    if m.actual_pixels > 0 and m.ref_pixels > 0:
        m.shift_x_px = Float32(sum_ax / Float64(m.actual_pixels) - sum_rx / Float64(m.ref_pixels))
        m.shift_y_px = Float32(sum_ay / Float64(m.actual_pixels) - sum_ry / Float64(m.ref_pixels))
    if b_cnt > 0:
        m.mean_boundary_err_px = Float32(b_err_sum / Float64(b_cnt))
        m.max_boundary_err_px = b_max
    return m


def score_silhouette_masks(
    actual: List[UInt8],
    reference: List[UInt8],
    w: Int,
    h: Int,
    rois: List[QaRoi],
    thresholds: QaThresholds = QaThresholds(),
) -> QaScoreReport:
    """Computes global & per-part silhouette QA metrics and emits concrete `suggested_patches`."""
    var rep = QaScoreReport()
    if w <= 0 or h <= 0 or len(actual) < w * h or len(reference) < w * h:
        rep.passed = False
        return rep^

    var dt_ref = _chamfer_distance_to_boundary(reference, w, h)
    var dt_act = _chamfer_distance_to_boundary(actual, w, h)

    rep.global_silhouette = _eval_silhouette_region(actual, reference, dt_ref, dt_act, w, h, 0, 0, w, h)
    for i in range(len(rois)):
        ref r = rois[i]
        var pm = _eval_silhouette_region(
            actual,
            reference,
            dt_ref,
            dt_act,
            w,
            h,
            Int(r.x0 * Float32(w)),
            Int(r.y0 * Float32(h)),
            Int(r.x1 * Float32(w)),
            Int(r.y1 * Float32(h)),
        )
        rep.parts.append(PartQaScore(r.name, pm))

    # Threshold evaluation + concrete suggested_patches synthesis
    ref g = rep.global_silhouette
    var shift_mag = sqrt(g.shift_x_px * g.shift_x_px + g.shift_y_px * g.shift_y_px)
    if shift_mag > thresholds.max_shift_px:
        rep.passed = False
        rep.suggested_patches.append(
            SuggestedPatch("camera_or_root_offset_px", "centroid_shift", -g.shift_x_px, -g.shift_y_px)
        )
    if g.iou_pct < thresholds.min_iou_pct:
        rep.passed = False
        if g.actual_pixels > 0 and g.ref_pixels > 0:
            var area_ratio = sqrt(Float32(g.ref_pixels) / Float32(g.actual_pixels))
            if abs(area_ratio - Float32(1.0)) > Float32(0.04):
                var why = String("under_coverage") if area_ratio > Float32(1.0) else String("over_extrusion")
                rep.suggested_patches.append(SuggestedPatch("subject_scale", why, area_ratio, g.iou_pct))
    if g.mean_boundary_err_px > thresholds.max_boundary_err_px:
        rep.passed = False
        rep.suggested_patches.append(
            SuggestedPatch("silhouette_refine", "boundary_error_exceeded", g.mean_boundary_err_px, g.max_boundary_err_px)
        )
    for i in range(len(rep.parts)):
        ref p = rep.parts[i]
        if p.metrics.ref_pixels > 0 and p.metrics.iou_pct < thresholds.min_iou_pct - Float32(5.0):
            rep.suggested_patches.append(
                SuggestedPatch("part:" + p.name, "low_local_iou", p.metrics.iou_pct, p.metrics.shift_x_px)
            )
    return rep^


def render_silhouette_diff_heatmap(
    actual: List[UInt8], reference: List[UInt8], w: Int, h: Int
) -> List[UInt8]:
    """Renders RGBA diff heatmap: Green=match, Red=missing(under), Blue=protrusion(over)."""
    var out = List[UInt8](length=w * h * 4, fill=UInt8(0))
    for i in range(w * h):
        var a = actual[i] != UInt8(0)
        var r = reference[i] != UInt8(0)
        var b = i * 4
        if a and r:
            out[b] = UInt8(46); out[b + 1] = UInt8(204); out[b + 2] = UInt8(113); out[b + 3] = UInt8(255)
        elif r and not a:
            out[b] = UInt8(231); out[b + 1] = UInt8(76); out[b + 2] = UInt8(60); out[b + 3] = UInt8(255)
        elif a and not r:
            out[b] = UInt8(52); out[b + 1] = UInt8(152); out[b + 2] = UInt8(219); out[b + 3] = UInt8(255)
        else:
            out[b] = UInt8(22); out[b + 1] = UInt8(26); out[b + 2] = UInt8(34); out[b + 3] = UInt8(255)
    return out^


def score_motion_trajectories(
    foot_positions: List[Vec3],
    fps: Float32,
    floor_y: Float32 = 0.0,
    stance_height_m: Float32 = 0.06,
    target_peak_frame: Int = -1,
    actual_peak_frame: Int = -1,
    expect_loop: Bool = False,
    thresholds: QaThresholds = QaThresholds(),
) -> QaScoreReport:
    """Evaluates foot trajectory skate, floor penetration, loop closure & timing delta (ms)."""
    var rep = QaScoreReport()
    var n = len(foot_positions)
    if n < 2 or fps <= Float32(0.0):
        return rep^

    var dt = Float32(1.0) / fps
    var skate_start = -1
    var skate_end = -1
    for i in range(n):
        var p = foot_positions[i]
        var pen = floor_y - p.y
        if pen > rep.motion.max_floor_penetration_m:
            rep.motion.max_floor_penetration_m = pen
        if pen > thresholds.max_floor_penetration_m:
            rep.motion.worst_frames.append(i)

        if i > 0:
            var prev = foot_positions[i - 1]
            if (p.y - floor_y) <= stance_height_m and (prev.y - floor_y) <= stance_height_m:
                var dx = p.x - prev.x
                var dz = p.z - prev.z
                var h_speed = sqrt(dx * dx + dz * dz) / dt
                if h_speed > rep.motion.max_foot_skate_mps:
                    rep.motion.max_foot_skate_mps = h_speed
                if h_speed > thresholds.max_foot_skate_mps:
                    if skate_start < 0:
                        skate_start = i - 1
                    skate_end = i
                    rep.motion.worst_frames.append(i)

    if rep.motion.max_foot_skate_mps > thresholds.max_foot_skate_mps:
        rep.passed = False
        rep.suggested_patches.append(
            SuggestedPatch("auto_foot_lock", "foot_skate", rep.motion.max_foot_skate_mps, stance_height_m, skate_start, skate_end)
        )
    if rep.motion.max_floor_penetration_m > thresholds.max_floor_penetration_m:
        rep.passed = False
        rep.suggested_patches.append(
            SuggestedPatch("root_y_offset", "floor_penetration", rep.motion.max_floor_penetration_m, floor_y)
        )
    if expect_loop:
        rep.motion.loop_closure_err_m = (foot_positions[n - 1] - foot_positions[0]).length()
        if rep.motion.loop_closure_err_m > Float32(0.08):
            rep.passed = False
            rep.suggested_patches.append(
                SuggestedPatch("loop_blend_frames", "loop_discontinuity", rep.motion.loop_closure_err_m, Float32(6.0))
            )
    if target_peak_frame >= 0 and actual_peak_frame >= 0:
        rep.motion.timing_delta_ms = Float32(actual_peak_frame - target_peak_frame) * dt * Float32(1000.0)
        if abs(rep.motion.timing_delta_ms) > thresholds.max_timing_delta_ms:
            rep.passed = False
            rep.suggested_patches.append(
                SuggestedPatch("retime_shift_ms", "timing_mismatch", -rep.motion.timing_delta_ms, Float32(target_peak_frame))
            )
    return rep^


struct ClosedLoopLossScore(Copyable, ImplicitlyCopyable, Movable):
    """Joint HDR-FLIP + 2D Chamfer silhouette objective for closed-loop inverse rendering."""

    var hdr_flip: Float32
    var chamfer_px: Float32
    var silhouette_iou_pct: Float32
    var total_loss: Float32

    def __init__(out self):
        self.hdr_flip = Float32(1.0)
        self.chamfer_px = Float32(0.0)
        self.silhouette_iou_pct = Float32(0.0)
        self.total_loss = Float32(1.0)


def score_hdr_flip_and_chamfer(
    actual_hdr_rgb: List[Float32],
    ref_hdr_rgb: List[Float32],
    actual_mask: List[UInt8],
    ref_mask: List[UInt8],
    width: Int,
    height: Int,
    w_flip: Float32 = Float32(1.0),
    w_chamfer: Float32 = Float32(0.05),
    num_exposures: Int = 3,
) -> ClosedLoopLossScore:
    """Computes joint perceptual linear HDR-FLIP + 2D Chamfer boundary loss."""
    var out = ClosedLoopLossScore()
    if width <= 0 or height <= 0:
        return out^
    var flip_val = hdr_flip_error(ref_hdr_rgb, actual_hdr_rgb, width, height, Float32(67.02064), num_exposures)
    var dt_ref = _chamfer_distance_to_boundary(ref_mask, width, height)
    var dt_act = _chamfer_distance_to_boundary(actual_mask, width, height)
    var sil = _eval_silhouette_region(actual_mask, ref_mask, dt_ref, dt_act, width, height, 0, 0, width, height)
    out.hdr_flip = flip_val
    out.chamfer_px = sil.mean_boundary_err_px
    out.silhouette_iou_pct = sil.iou_pct
    out.total_loss = w_flip * flip_val + w_chamfer * sil.mean_boundary_err_px
    return out^
