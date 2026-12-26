"""Deterministic Self-Healing Critic & FLIP/Invariant Ratchet (`flint.studio.agent_critic`).

Evaluates every visual, spatial, and gameplay edit deterministically:
  - Spatial health: floating props, solid penetrations, NavMesh walkability.
  - Visual quality: exposure clipping, crushed blacks, rule-of-thirds framing, and
    real perceptual FLIP diff (`flint.render.flip`) against baseline/reference pixels.
  - Gameplay invariants: 100x PIE playtest violations & deterministic state-hash checks.
  - Monotonic ratchet: advances baseline + emits A/B split proof (`stage_capture.mojo`)
    on pass; signals automatic `EditorTransaction` rollback + prioritized remediation
    (with offending `editor_id`s) on any regression.
"""
from std.collections import List
from std.math import abs, max, min, sqrt
from flint.app.engine_app import Resource
from flint.assets.image import decode_png, write_png
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_bytes
from flint.render.flip import flip_error_map, flip_heat_image, flip_mean
from flint.sketch.stage_capture import compose_ab_split_pixels, write_ab_comparison_png

comptime GATE_STATUS_UNRENDERED: Int = -1
comptime GATE_STATUS_GREEN: Int = 0
comptime GATE_STATUS_AMBER: Int = 1
comptime GATE_STATUS_RED: Int = 2


def gate_status_label(status: Int) -> String:
    if status == GATE_STATUS_UNRENDERED:
        return "unrendered"
    if status == GATE_STATUS_GREEN:
        return "green"
    if status == GATE_STATUS_AMBER:
        return "amber"
    return "red"


def cache_web_preview_png(png_path: String, pixels: List[UInt32], w: Int, h: Int) -> Bool:
    """Writes a rendered web/software preview PNG (`ARGB8888`) to `png_path` (`#090`) so
    `AgentCritic` web-parity evaluation exercises `web_status` in normal Studio sessions."""
    if png_path.byte_length() == 0 or w <= 0 or h <= 0 or len(pixels) < w * h:
        return False
    var pdir = parent_directory(png_path)
    if pdir.byte_length() > 0 and pdir != ".":
        _ = make_dirs(pdir)
    var px_mut = pixels.copy()
    return write_png(png_path, px_mut, w, h)


def _critic_fmt_f64(v: Float64) -> String:
    var neg = v < 0.0
    var av = -v if neg else v
    var scaled = Int(av * 10000.0 + 0.5)
    var whole = scaled // 10000
    var frac = scaled % 10000
    var fs = String(frac)
    if frac < 10:
        var updated_fs = "000" + fs
        fs = updated_fs^
    elif frac < 100:
        var updated_fs = "00" + fs
        fs = updated_fs^
    elif frac < 1000:
        var updated_fs = "0" + fs
        fs = updated_fs^
    return ("-" if neg else "") + String(whole) + "." + fs


struct QualityGateContract(Copyable, Movable):
    """Hard & soft deterministic quality thresholds enforced by `AgentCritic`."""
    var max_floating: Int
    var max_penetrations: Int
    var min_nav_walkable_ratio: Float32
    var max_clipped_white_ratio: Float32
    var max_crushed_black_ratio: Float32
    var max_hero_thirds_offset: Float32
    var max_flip_mean: Float64
    var require_flip_non_regression: Bool
    var flip_regression_tolerance: Float64
    var max_playtest_violations: Int
    var require_deterministic_hash: Bool
    var max_web_parity_flip: Float64

    def __init__(out self):
        self.max_floating = 0
        self.max_penetrations = 0
        self.min_nav_walkable_ratio = Float32(0.85)
        self.max_clipped_white_ratio = Float32(0.08)
        self.max_crushed_black_ratio = Float32(0.30)
        self.max_hero_thirds_offset = Float32(0.32)
        self.max_flip_mean = Float64(0.15)
        self.require_flip_non_regression = True
        self.flip_regression_tolerance = Float64(0.005)
        self.max_playtest_violations = 0
        self.require_deterministic_hash = True
        self.max_web_parity_flip = Float64(0.08)

    def apply_json_overrides(mut self, doc: JsonDocument, node: Int):
        if node < 0 or doc.nodes[node].kind != 5:
            return
        var n_fl = doc.object_get(node, "max_floating")
        if n_fl >= 0:
            self.max_floating = max(0, doc.integer(n_fl, self.max_floating))
        var n_pen = doc.object_get(node, "max_penetrations")
        if n_pen >= 0:
            self.max_penetrations = max(0, doc.integer(n_pen, self.max_penetrations))
        var n_nav = doc.object_get(node, "min_nav_walkable_ratio")
        if n_nav >= 0:
            self.min_nav_walkable_ratio = Float32(
                max(0.0, min(1.0, doc.number(n_nav, Float64(self.min_nav_walkable_ratio))))
            )
        var n_cw = doc.object_get(node, "max_clipped_white_ratio")
        if n_cw >= 0:
            self.max_clipped_white_ratio = Float32(
                max(0.0, min(1.0, doc.number(n_cw, Float64(self.max_clipped_white_ratio))))
            )
        var n_cb = doc.object_get(node, "max_crushed_black_ratio")
        if n_cb >= 0:
            self.max_crushed_black_ratio = Float32(
                max(0.0, min(1.0, doc.number(n_cb, Float64(self.max_crushed_black_ratio))))
            )
        var n_hero = doc.object_get(node, "max_hero_thirds_offset")
        if n_hero >= 0:
            self.max_hero_thirds_offset = Float32(
                max(0.0, min(1.0, doc.number(n_hero, Float64(self.max_hero_thirds_offset))))
            )
        var n_flip = doc.object_get(node, "max_flip_mean")
        if n_flip >= 0:
            self.max_flip_mean = max(0.0, min(1.0, doc.number(n_flip, self.max_flip_mean)))
        var n_nr = doc.object_get(node, "require_flip_non_regression")
        if n_nr >= 0:
            self.require_flip_non_regression = doc.boolean(n_nr, self.require_flip_non_regression)
        var n_pv = doc.object_get(node, "max_playtest_violations")
        if n_pv >= 0:
            self.max_playtest_violations = max(0, doc.integer(n_pv, self.max_playtest_violations))
        var n_wp = doc.object_get(node, "max_web_parity_flip")
        if n_wp >= 0:
            self.max_web_parity_flip = max(0.0, min(1.0, doc.number(n_wp, self.max_web_parity_flip)))

    def to_json(self) -> String:
        return (
            '{"max_floating":'
            + String(self.max_floating)
            + ',"max_penetrations":'
            + String(self.max_penetrations)
            + ',"min_nav_walkable_ratio":'
            + _critic_fmt_f64(Float64(self.min_nav_walkable_ratio))
            + ',"max_clipped_white_ratio":'
            + _critic_fmt_f64(Float64(self.max_clipped_white_ratio))
            + ',"max_crushed_black_ratio":'
            + _critic_fmt_f64(Float64(self.max_crushed_black_ratio))
            + ',"max_hero_thirds_offset":'
            + _critic_fmt_f64(Float64(self.max_hero_thirds_offset))
            + ',"max_flip_mean":'
            + _critic_fmt_f64(self.max_flip_mean)
            + ',"require_flip_non_regression":'
            + ("true" if self.require_flip_non_regression else "false")
            + ',"max_playtest_violations":'
            + String(self.max_playtest_violations)
            + ',"max_web_parity_flip":'
            + _critic_fmt_f64(self.max_web_parity_flip)
            + "}"
        )


struct CriticMetrics(Copyable, Movable):
    """Measured spatial, visual, and gameplay invariants for a single critic pass."""
    var floating_count: Int
    var penetration_count: Int
    var nav_walkable_ratio: Float32
    var clipped_white_ratio: Float32
    var crushed_black_ratio: Float32
    var hero_thirds_offset: Float32
    var has_flip: Bool
    var flip_mean: Float64
    var playtest_violations: Int
    var state_hash: UInt64
    var expected_hash: UInt64
    var has_web_parity: Bool
    var web_parity_flip: Float64
    var web_preview_source: String
    var offending_editor_ids: List[UInt64]
    var offending_reasons: List[String]

    def __init__(out self):
        self.floating_count = 0
        self.penetration_count = 0
        self.nav_walkable_ratio = Float32(1.0)
        self.clipped_white_ratio = Float32(0.0)
        self.crushed_black_ratio = Float32(0.0)
        self.hero_thirds_offset = Float32(0.1)
        self.has_flip = False
        self.flip_mean = Float64(0.0)
        self.playtest_violations = 0
        self.state_hash = UInt64(0)
        self.expected_hash = UInt64(0)
        self.has_web_parity = False
        self.web_parity_flip = Float64(0.0)
        self.web_preview_source = ""
        self.offending_editor_ids = List[UInt64]()
        self.offending_reasons = List[String]()

    def __init__(out self, *, copy: Self):
        self.floating_count = copy.floating_count
        self.penetration_count = copy.penetration_count
        self.nav_walkable_ratio = copy.nav_walkable_ratio
        self.clipped_white_ratio = copy.clipped_white_ratio
        self.crushed_black_ratio = copy.crushed_black_ratio
        self.hero_thirds_offset = copy.hero_thirds_offset
        self.has_flip = copy.has_flip
        self.flip_mean = copy.flip_mean
        self.playtest_violations = copy.playtest_violations
        self.state_hash = copy.state_hash
        self.expected_hash = copy.expected_hash
        self.has_web_parity = copy.has_web_parity
        self.web_parity_flip = copy.web_parity_flip
        self.web_preview_source = copy.web_preview_source
        self.offending_editor_ids = copy.offending_editor_ids.copy()
        self.offending_reasons = copy.offending_reasons.copy()

    def add_offender(mut self, editor_id: UInt64, reason: String):
        self.offending_editor_ids.append(editor_id)
        self.offending_reasons.append(reason)


struct CriticVerdict(Copyable, Movable):
    """Deterministic ratchet result + prioritized remediation payload."""
    var passed: Bool
    var ratchet_advanced: Bool
    var should_rollback: Bool
    var rolled_back: Bool
    var spatial_status: Int
    var visual_status: Int
    var gameplay_status: Int
    var web_status: Int
    var flip_mean: Float64
    var flip_delta: Float64
    var health_score: Float64
    var remediation: List[String]
    var offending_editor_ids: List[UInt64]
    var ab_split_png_path: String
    var web_preview_source: String

    def __init__(out self):
        self.passed = True
        self.ratchet_advanced = False
        self.should_rollback = False
        self.rolled_back = False
        self.spatial_status = GATE_STATUS_GREEN
        self.visual_status = GATE_STATUS_GREEN
        self.gameplay_status = GATE_STATUS_GREEN
        self.web_status = GATE_STATUS_UNRENDERED
        self.flip_mean = Float64(0.0)
        self.flip_delta = Float64(0.0)
        self.health_score = Float64(1.0)
        self.remediation = List[String]()
        self.offending_editor_ids = List[UInt64]()
        self.ab_split_png_path = ""
        self.web_preview_source = ""

    def __init__(out self, *, copy: Self):
        self.passed = copy.passed
        self.ratchet_advanced = copy.ratchet_advanced
        self.should_rollback = copy.should_rollback
        self.rolled_back = copy.rolled_back
        self.spatial_status = copy.spatial_status
        self.visual_status = copy.visual_status
        self.gameplay_status = copy.gameplay_status
        self.web_status = copy.web_status
        self.flip_mean = copy.flip_mean
        self.flip_delta = copy.flip_delta
        self.health_score = copy.health_score
        self.remediation = copy.remediation.copy()
        self.offending_editor_ids = copy.offending_editor_ids.copy()
        self.ab_split_png_path = copy.ab_split_png_path
        self.web_preview_source = copy.web_preview_source

    def worst_status(self) -> Int:
        return max(
            max(self.spatial_status, self.visual_status),
            max(self.gameplay_status, self.web_status),
        )

    def to_json(self) -> String:
        var rem_s = String("[")
        for i in range(len(self.remediation)):
            if i > 0:
                rem_s += ","
            rem_s += json_quote(self.remediation[i])
        rem_s += "]"

        var off_s = String("[")
        for i in range(len(self.offending_editor_ids)):
            if i > 0:
                off_s += ","
            off_s += String(self.offending_editor_ids[i])
        off_s += "]"

        return (
            '{"passed":'
            + ("true" if self.passed else "false")
            + ',"ratchet_advanced":'
            + ("true" if self.ratchet_advanced else "false")
            + ',"should_rollback":'
            + ("true" if self.should_rollback else "false")
            + ',"rolled_back":'
            + ("true" if self.rolled_back else "false")
            + ',"gates":{"spatial":'
            + json_quote(gate_status_label(self.spatial_status))
            + ',"visual":'
            + json_quote(gate_status_label(self.visual_status))
            + ',"gameplay":'
            + json_quote(gate_status_label(self.gameplay_status))
            + ',"web_parity":'
            + json_quote(gate_status_label(self.web_status))
            + '},"flip_mean":'
            + _critic_fmt_f64(self.flip_mean)
            + ',"flip_delta":'
            + _critic_fmt_f64(self.flip_delta)
            + ',"health_score":'
            + _critic_fmt_f64(self.health_score)
            + ',"offending_editor_ids":'
            + off_s
            + ',"remediation":'
            + rem_s
            + ',"ab_split_png_path":'
            + json_quote(self.ab_split_png_path)
            + ',"web_preview_source":'
            + json_quote(self.web_preview_source)
            + "}"
        )


def compute_hero_thirds_offset(pixels: List[UInt32], w: Int, h: Int) -> Float32:
    """Computes minimum normalized Euclidean distance from salience centroid to the 4 rule-of-thirds power points."""
    if w <= 0 or h <= 0 or len(pixels) < w * h:
        return Float32(0.0)
    var n = w * h
    var mean_luma = Float64(0.0)
    for i in range(n):
        var px = pixels[i]
        var r = Float64((px >> 16) & UInt32(0xFF))
        var g = Float64((px >> 8) & UInt32(0xFF))
        var b = Float64(px & UInt32(0xFF))
        mean_luma += 0.2126 * r + 0.7152 * g + 0.0722 * b
    mean_luma /= Float64(n)

    var sum_w = Float64(0.0)
    var sum_x = Float64(0.0)
    var sum_y = Float64(0.0)
    for y in range(h):
        var ny = (Float64(y) + 0.5) / Float64(h)
        var row = y * w
        for x in range(w):
            var px = pixels[row + x]
            var r = Float64((px >> 16) & UInt32(0xFF))
            var g = Float64((px >> 8) & UInt32(0xFF))
            var b = Float64(px & UInt32(0xFF))
            var luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            var wgt = abs(luma - mean_luma)
            if wgt > 4.0:
                var nx = (Float64(x) + 0.5) / Float64(w)
                sum_w += wgt
                sum_x += wgt * nx
                sum_y += wgt * ny

    if sum_w <= 1e-6:
        return Float32(0.0)
    var cx = sum_x / sum_w
    var cy = sum_y / sum_w

    var t1 = 1.0 / 3.0
    var t2 = 2.0 / 3.0
    var d0 = sqrt((cx - t1) * (cx - t1) + (cy - t1) * (cy - t1))
    var d1 = sqrt((cx - t2) * (cx - t2) + (cy - t1) * (cy - t1))
    var d2 = sqrt((cx - t1) * (cx - t1) + (cy - t2) * (cy - t2))
    var d3 = sqrt((cx - t2) * (cx - t2) + (cy - t2) * (cy - t2))
    return Float32(min(min(d0, d1), min(d2, d3)))


def _parse_u64_decimal(s: String) -> UInt64:
    var b = s.as_bytes()
    var v: UInt64 = 0
    for i in range(len(b)):
        var c = b[i]
        if c >= 48 and c <= 57:
            v = v * UInt64(10) + UInt64(c - 48)
    return v


def _str_to_bytes_critic(s: String) -> List[UInt8]:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


def compute_image_exposure_ratios(pixels: List[UInt32]) -> Tuple[Float32, Float32]:
    """Computes `(clipped_white_ratio, crushed_black_ratio)` for an ARGB8888 image."""
    var n = len(pixels)
    if n == 0:
        return (Float32(0.0), Float32(0.0))
    var clipped = 0
    var crushed = 0
    for i in range(n):
        var px = pixels[i]
        var r = Int((px >> 16) & UInt32(0xFF))
        var g = Int((px >> 8) & UInt32(0xFF))
        var b = Int(px & UInt32(0xFF))
        if r >= 250 and g >= 250 and b >= 250:
            clipped += 1
        elif r <= 6 and g <= 6 and b <= 6:
            crushed += 1
    var inv = Float32(1.0) / Float32(n)
    return (Float32(clipped) * inv, Float32(crushed) * inv)


def resample_argb_bilinear(
    pixels: List[UInt32],
    src_w: Int,
    src_h: Int,
    dst_w: Int,
    dst_h: Int,
) -> List[UInt32]:
    """Bilinearly resamples an ARGB8888 image `(src_w, src_h)` to `(dst_w, dst_h)`."""
    if dst_w <= 0 or dst_h <= 0:
        return List[UInt32]()
    if src_w == dst_w and src_h == dst_h and len(pixels) == src_w * src_h:
        return pixels.copy()
    if src_w <= 0 or src_h <= 0 or len(pixels) < src_w * src_h:
        return List[UInt32]()
    var out = List[UInt32](capacity=dst_w * dst_h)
    var sx_scale = Float32(src_w) / Float32(dst_w)
    var sy_scale = Float32(src_h) / Float32(dst_h)
    for dy in range(dst_h):
        var fy = (Float32(dy) + Float32(0.5)) * sy_scale - Float32(0.5)
        var y0 = max(0, min(src_h - 1, Int(fy)))
        var y1 = min(src_h - 1, y0 + 1)
        var wy = max(Float32(0.0), min(Float32(1.0), fy - Float32(y0)))
        var wy0 = Float32(1.0) - wy
        for dx in range(dst_w):
            var fx = (Float32(dx) + Float32(0.5)) * sx_scale - Float32(0.5)
            var x0 = max(0, min(src_w - 1, Int(fx)))
            var x1 = min(src_w - 1, x0 + 1)
            var wx = max(Float32(0.0), min(Float32(1.0), fx - Float32(x0)))
            var wx0 = Float32(1.0) - wx
            var p00 = pixels[y0 * src_w + x0]
            var p10 = pixels[y0 * src_w + x1]
            var p01 = pixels[y1 * src_w + x0]
            var p11 = pixels[y1 * src_w + x1]
            var w00 = wx0 * wy0
            var w10 = wx * wy0
            var w01 = wx0 * wy
            var w11 = wx * wy
            var a = Int(
                Float32((p00 >> 24) & UInt32(0xFF)) * w00
                + Float32((p10 >> 24) & UInt32(0xFF)) * w10
                + Float32((p01 >> 24) & UInt32(0xFF)) * w01
                + Float32((p11 >> 24) & UInt32(0xFF)) * w11
                + Float32(0.5)
            )
            var r = Int(
                Float32((p00 >> 16) & UInt32(0xFF)) * w00
                + Float32((p10 >> 16) & UInt32(0xFF)) * w10
                + Float32((p01 >> 16) & UInt32(0xFF)) * w01
                + Float32((p11 >> 16) & UInt32(0xFF)) * w11
                + Float32(0.5)
            )
            var g = Int(
                Float32((p00 >> 8) & UInt32(0xFF)) * w00
                + Float32((p10 >> 8) & UInt32(0xFF)) * w10
                + Float32((p01 >> 8) & UInt32(0xFF)) * w01
                + Float32((p11 >> 8) & UInt32(0xFF)) * w11
                + Float32(0.5)
            )
            var b = Int(
                Float32(p00 & UInt32(0xFF)) * w00
                + Float32(p10 & UInt32(0xFF)) * w10
                + Float32(p01 & UInt32(0xFF)) * w01
                + Float32(p11 & UInt32(0xFF)) * w11
                + Float32(0.5)
            )
            out.append(
                (UInt32(max(0, min(255, a))) << 24)
                | (UInt32(max(0, min(255, r))) << 16)
                | (UInt32(max(0, min(255, g))) << 8)
                | UInt32(max(0, min(255, b)))
            )
    return out^


struct AgentCritic(Copyable, Movable, Resource):
    """Stateful monotonic quality ratchet and deterministic self-healing critic."""
    comptime RESOURCE_ID: UInt64 = UInt64(0x464C545F43524954)

    var contract: QualityGateContract
    var has_baseline: Bool
    var baseline_flip_mean: Float64
    var baseline_health_score: Float64
    var baseline_state_hash: UInt64
    var baseline_tx_id: UInt64
    var baseline_step_id: Int
    var baseline_pixels: List[UInt32]
    var baseline_w: Int
    var baseline_h: Int
    var ratchet_step: Int
    var total_evaluations: Int
    var total_rollbacks: Int
    var last_verdict: CriticVerdict
    var last_flip_heatmap: List[UInt32]

    def __init__(out self):
        self.contract = QualityGateContract()
        self.has_baseline = False
        self.baseline_flip_mean = Float64(0.0)
        self.baseline_health_score = Float64(0.0)
        self.baseline_state_hash = UInt64(0)
        self.baseline_tx_id = UInt64(0)
        self.baseline_step_id = -1
        self.baseline_pixels = List[UInt32]()
        self.baseline_w = 0
        self.baseline_h = 0
        self.ratchet_step = 0
        self.total_evaluations = 0
        self.total_rollbacks = 0
        self.last_verdict = CriticVerdict()
        self.last_flip_heatmap = List[UInt32]()

    def __init__(out self, *, copy: Self):
        self.contract = copy.contract.copy()
        self.has_baseline = copy.has_baseline
        self.baseline_flip_mean = copy.baseline_flip_mean
        self.baseline_health_score = copy.baseline_health_score
        self.baseline_state_hash = copy.baseline_state_hash
        self.baseline_tx_id = copy.baseline_tx_id
        self.baseline_step_id = copy.baseline_step_id
        self.baseline_pixels = copy.baseline_pixels.copy()
        self.baseline_w = copy.baseline_w
        self.baseline_h = copy.baseline_h
        self.ratchet_step = copy.ratchet_step
        self.total_evaluations = copy.total_evaluations
        self.total_rollbacks = copy.total_rollbacks
        self.last_verdict = copy.last_verdict.copy()
        self.last_flip_heatmap = copy.last_flip_heatmap.copy()

    def set_baseline_pixels(
        mut self,
        pixels: List[UInt32],
        w: Int,
        h: Int,
        state_hash: UInt64 = 0,
        tx_id: UInt64 = 0,
        step_id: Int = -1,
    ):
        self.baseline_pixels = pixels.copy()
        self.baseline_w = w
        self.baseline_h = h
        self.baseline_state_hash = state_hash
        if tx_id != UInt64(0):
            self.baseline_tx_id = tx_id
        if step_id >= 0:
            self.baseline_step_id = step_id
        self.has_baseline = True

    def evaluate(
        mut self,
        metrics: CriticMetrics,
        current_pixels: List[UInt32] = List[UInt32](),
        w: Int = 0,
        h: Int = 0,
        reference_pixels: List[UInt32] = List[UInt32](),
        ref_w: Int = 0,
        ref_h: Int = 0,
    ) -> CriticVerdict:
        """Evaluates metrics + optional FLIP diff (auto-resampling mismatched reference/baseline dims)."""
        self.total_evaluations += 1
        var v = CriticVerdict()
        v.offending_editor_ids = metrics.offending_editor_ids.copy()

        # 1. Compute real FLIP error map when pixels + reference/baseline are available
        var flip_val = metrics.flip_mean
        var has_flip = metrics.has_flip
        self.last_flip_heatmap.clear()
        if len(current_pixels) >= w * h and w > 0 and h > 0:
            if len(reference_pixels) >= ref_w * ref_h and ref_w > 0 and ref_h > 0:
                var ref_matched = (
                    reference_pixels.copy()
                    if (ref_w == w and ref_h == h and len(reference_pixels) == w * h)
                    else resample_argb_bilinear(reference_pixels, ref_w, ref_h, w, h)
                )
                if len(ref_matched) == w * h:
                    var err_map = flip_error_map(ref_matched, current_pixels, w, h)
                    flip_val = flip_mean(err_map)
                    self.last_flip_heatmap = flip_heat_image(err_map)
                    has_flip = True
            elif self.has_baseline and len(self.baseline_pixels) >= self.baseline_w * self.baseline_h and self.baseline_w > 0 and self.baseline_h > 0:
                var base_matched = (
                    self.baseline_pixels.copy()
                    if (self.baseline_w == w and self.baseline_h == h and len(self.baseline_pixels) == w * h)
                    else resample_argb_bilinear(self.baseline_pixels, self.baseline_w, self.baseline_h, w, h)
                )
                if len(base_matched) == w * h:
                    var err_map = flip_error_map(base_matched, current_pixels, w, h)
                    if not has_flip:
                        flip_val = flip_mean(err_map)
                        has_flip = True
                    self.last_flip_heatmap = flip_heat_image(err_map)

        v.flip_mean = flip_val if has_flip else Float64(0.0)
        if self.has_baseline and has_flip:
            v.flip_delta = v.flip_mean - self.baseline_flip_mean

        # 2. Spatial hard gates
        if metrics.floating_count > self.contract.max_floating:
            v.spatial_status = GATE_STATUS_RED
            v.passed = False
            v.remediation.append(
                "Spatial: "
                + String(metrics.floating_count)
                + " floating entities exceed limit "
                + String(self.contract.max_floating)
                + " -> run scene.solve_layout(drop_to_surface)"
            )
        if metrics.penetration_count > self.contract.max_penetrations:
            v.spatial_status = GATE_STATUS_RED
            v.passed = False
            v.remediation.append(
                "Spatial: "
                + String(metrics.penetration_count)
                + " solid penetrations exceed limit "
                + String(self.contract.max_penetrations)
                + " -> resolve with scene.solve_layout(no_overlap)"
            )
        if metrics.nav_walkable_ratio < self.contract.min_nav_walkable_ratio:
            if v.spatial_status < GATE_STATUS_AMBER:
                v.spatial_status = GATE_STATUS_AMBER
            if metrics.nav_walkable_ratio < self.contract.min_nav_walkable_ratio * Float32(0.75):
                v.spatial_status = GATE_STATUS_RED
                v.passed = False
            v.remediation.append(
                "Navigation: walkable ratio "
                + _critic_fmt_f64(Float64(metrics.nav_walkable_ratio))
                + " below target "
                + _critic_fmt_f64(Float64(self.contract.min_nav_walkable_ratio))
            )

        # 3. Visual hard & soft gates
        if metrics.clipped_white_ratio > self.contract.max_clipped_white_ratio:
            v.visual_status = GATE_STATUS_RED
            v.passed = False
            v.remediation.append(
                "Visual: clipped white ratio "
                + _critic_fmt_f64(Float64(metrics.clipped_white_ratio))
                + " > "
                + _critic_fmt_f64(Float64(self.contract.max_clipped_white_ratio))
                + " -> reduce exposure or key light intensity"
            )
        if metrics.crushed_black_ratio > self.contract.max_crushed_black_ratio:
            v.visual_status = GATE_STATUS_RED
            v.passed = False
            v.remediation.append(
                "Visual: crushed black ratio "
                + _critic_fmt_f64(Float64(metrics.crushed_black_ratio))
                + " > "
                + _critic_fmt_f64(Float64(self.contract.max_crushed_black_ratio))
                + " -> raise ambient fill or shadow lift"
            )
        if metrics.hero_thirds_offset > self.contract.max_hero_thirds_offset:
            if v.visual_status < GATE_STATUS_AMBER:
                v.visual_status = GATE_STATUS_AMBER
            v.remediation.append(
                "Framing: hero thirds offset "
                + _critic_fmt_f64(Float64(metrics.hero_thirds_offset))
                + " > "
                + _critic_fmt_f64(Float64(self.contract.max_hero_thirds_offset))
            )
        if has_flip:
            if flip_val > self.contract.max_flip_mean:
                v.visual_status = GATE_STATUS_RED
                v.passed = False
                v.remediation.append(
                    "Visual FLIP: mean error "
                    + _critic_fmt_f64(flip_val)
                    + " exceeds max_flip_mean "
                    + _critic_fmt_f64(self.contract.max_flip_mean)
                )
            elif (
                self.has_baseline
                and self.contract.require_flip_non_regression
                and self.baseline_flip_mean > 0.0
                and flip_val > self.baseline_flip_mean + self.contract.flip_regression_tolerance
            ):
                v.visual_status = GATE_STATUS_RED
                v.passed = False
                v.remediation.append(
                    "Visual FLIP regression: "
                    + _critic_fmt_f64(flip_val)
                    + " regressed past baseline "
                    + _critic_fmt_f64(self.baseline_flip_mean)
                )

        # 4. Gameplay PIE invariants
        if metrics.playtest_violations > self.contract.max_playtest_violations:
            v.gameplay_status = GATE_STATUS_RED
            v.passed = False
            v.remediation.append(
                "Gameplay PIE: "
                + String(metrics.playtest_violations)
                + " playtest invariant violations -> inspect .flrp repro"
            )
        if (
            self.contract.require_deterministic_hash
            and metrics.expected_hash != UInt64(0)
            and metrics.state_hash != UInt64(0)
            and metrics.state_hash != metrics.expected_hash
        ):
            v.gameplay_status = GATE_STATUS_RED
            v.passed = False
            v.remediation.append(
                "Determinism: state hash mismatch ("
                + String(metrics.state_hash)
                + " != expected "
                + String(metrics.expected_hash)
                + ")"
            )

        # 5. Web parity gate (fail-closed in-band provenance: never silently green without verified webgpu pixels, #089/#090)
        var wsrc = String(metrics.web_preview_source.strip()).lower()
        v.web_preview_source = wsrc if wsrc.byte_length() > 0 else metrics.web_preview_source
        if not metrics.has_web_parity:
            if wsrc == "software_fallback" or wsrc == "stale_webgpu" or wsrc == "unverified":
                v.web_status = GATE_STATUS_AMBER
                v.remediation.append(
                    "Web parity: "
                    + wsrc
                    + " preview failed provenance check (verified .flint/web_preview.meta source=webgpu + matching state_hash required)"
                )
            else:
                v.web_status = GATE_STATUS_UNRENDERED
        elif wsrc.byte_length() > 0 and wsrc != "webgpu":
            v.web_status = GATE_STATUS_AMBER
            v.remediation.append(
                "Web parity: "
                + wsrc
                + " preview failed provenance check (verified .flint/web_preview.meta source=webgpu + matching state_hash required)"
            )
        elif metrics.web_parity_flip > self.contract.max_web_parity_flip:
            v.web_status = GATE_STATUS_RED
            v.passed = False
            v.remediation.append(
                "Web parity: native-vs-web FLIP "
                + _critic_fmt_f64(metrics.web_parity_flip)
                + " > "
                + _critic_fmt_f64(self.contract.max_web_parity_flip)
            )
        else:
            v.web_status = GATE_STATUS_GREEN

        # Attach specific entity remediation hints
        for oi in range(min(len(metrics.offending_editor_ids), len(metrics.offending_reasons))):
            v.remediation.append(
                "Entity ["
                + String(metrics.offending_editor_ids[oi])
                + "]: "
                + metrics.offending_reasons[oi]
            )

        # Composite health score in [0, 1]
        var pen = (
            Float64(metrics.floating_count) * 0.15
            + Float64(metrics.penetration_count) * 0.20
            + Float64(metrics.playtest_violations) * 0.25
            + Float64(metrics.clipped_white_ratio) * 0.5
            + (flip_val if has_flip else 0.0)
        )
        v.health_score = max(0.0, min(1.0, 1.0 - pen))

        # 6. Ratchet decision: advance baseline on pass, request rollback on regression
        if v.passed:
            v.ratchet_advanced = True
            v.should_rollback = False
            self.ratchet_step += 1
            self.has_baseline = True
            if has_flip:
                self.baseline_flip_mean = flip_val
            self.baseline_health_score = v.health_score
            if metrics.state_hash != UInt64(0):
                self.baseline_state_hash = metrics.state_hash
            if len(current_pixels) > 0 and w > 0 and h > 0:
                self.baseline_pixels = current_pixels.copy()
                self.baseline_w = w
                self.baseline_h = h
        else:
            v.ratchet_advanced = False
            v.should_rollback = True
            self.total_rollbacks += 1

        self.last_verdict = v.copy()
        return v^

    def write_ab_proof(
        mut self,
        before_pixels: List[UInt32],
        after_pixels: List[UInt32],
        w: Int,
        h: Int,
        out_path: String,
        split_ratio: Float32 = 0.5,
    ) -> Bool:
        """Writes a crisp before/after A/B split comparison PNG using `stage_capture.mojo`."""
        if w <= 0 or h <= 0 or len(before_pixels) < w * h or len(after_pixels) < w * h:
            return False
        var ok = write_ab_comparison_png(
            out_path, before_pixels, after_pixels, w, h, split_ratio=split_ratio
        )
        if ok:
            self.last_verdict.ab_split_png_path = out_path
        return ok

    def compose_ab_preview(
        self,
        before_pixels: List[UInt32],
        after_pixels: List[UInt32],
        w: Int,
        h: Int,
        split_ratio: Float32 = 0.5,
    ) -> List[UInt32]:
        """Returns composed A/B split ARGB8888 pixels for inline MCP responses."""
        return compose_ab_split_pixels(before_pixels, after_pixels, w, h, split_ratio=split_ratio)

    def gate_pill_summary(self) -> Tuple[Int, Int, Int, Int]:
        """Returns `(spatial, visual, gameplay, web)` status codes for `ViewportHud`."""
        return (
            self.last_verdict.spatial_status,
            self.last_verdict.visual_status,
            self.last_verdict.gameplay_status,
            self.last_verdict.web_status,
        )

    def populate_derived_metrics(
        self,
        mut metrics: CriticMetrics,
        current_pixels: List[UInt32],
        w: Int,
        h: Int,
        web_pixels: List[UInt32] = List[UInt32](),
        web_w: Int = 0,
        web_h: Int = 0,
        expected_hash: UInt64 = 0,
    ):
        """Populates `hero_thirds_offset`, `expected_hash`, and `web_parity_flip` on `metrics`."""
        if len(current_pixels) >= w * h and w > 0 and h > 0:
            metrics.hero_thirds_offset = compute_hero_thirds_offset(current_pixels, w, h)
        if expected_hash != UInt64(0):
            metrics.expected_hash = expected_hash
        if (
            len(web_pixels) >= web_w * web_h
            and web_w > 0
            and web_h > 0
            and len(current_pixels) >= w * h
            and w > 0
            and h > 0
        ):
            var web_matched = (
                web_pixels.copy()
                if (web_w == w and web_h == h and len(web_pixels) == w * h)
                else resample_argb_bilinear(web_pixels, web_w, web_h, w, h)
            )
            if len(web_matched) == w * h:
                var err = flip_error_map(current_pixels, web_matched, w, h)
                metrics.has_web_parity = True
                metrics.web_parity_flip = flip_mean(err)

    def save_baselines(self, memory_dir: String) -> Bool:
        """Persists `AgentCritic` ratchet baseline metadata + PNG pixels into `memory_dir`."""
        if memory_dir.byte_length() == 0:
            return False
        _ = make_dirs(memory_dir)
        var png_path = memory_dir + "/ratchet_baseline.png"
        var has_png = False
        if (
            self.baseline_w > 0
            and self.baseline_h > 0
            and len(self.baseline_pixels) == self.baseline_w * self.baseline_h
        ):
            var px_copy = self.baseline_pixels.copy()
            has_png = write_png(png_path, px_copy, self.baseline_w, self.baseline_h)
        var payload = (
            '{"version":1,"has_baseline":'
            + ("true" if self.has_baseline else "false")
            + ',"baseline_flip_mean":'
            + _critic_fmt_f64(self.baseline_flip_mean)
            + ',"baseline_health_score":'
            + _critic_fmt_f64(self.baseline_health_score)
            + ',"baseline_state_hash":'
            + json_quote(String(self.baseline_state_hash))
            + ',"baseline_tx_id":'
            + json_quote(String(self.baseline_tx_id))
            + ',"baseline_step_id":'
            + String(self.baseline_step_id)
            + ',"baseline_w":'
            + String(self.baseline_w)
            + ',"baseline_h":'
            + String(self.baseline_h)
            + ',"ratchet_step":'
            + String(self.ratchet_step)
            + ',"total_evaluations":'
            + String(self.total_evaluations)
            + ',"total_rollbacks":'
            + String(self.total_rollbacks)
            + ',"has_baseline_png":'
            + ("true" if has_png else "false")
            + ',"contract":'
            + self.contract.to_json()
            + "}\n"
        )
        var out_bytes = _str_to_bytes_critic(payload)
        return write_bytes(memory_dir + "/ratchet.json", out_bytes)

    def load_baselines(mut self, memory_dir: String) -> Bool:
        """Restores persisted `AgentCritic` ratchet baseline metadata + PNG pixels from `memory_dir`."""
        if memory_dir.byte_length() == 0:
            return False
        var raw = read_bytes(memory_dir + "/ratchet.json")
        if len(raw) == 0:
            return False
        var doc = parse_json(raw)
        if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
            return False
        var r = doc.root
        var n_hb = doc.object_get(r, "has_baseline")
        if n_hb >= 0:
            self.has_baseline = doc.boolean(n_hb, False)
        var n_fm = doc.object_get(r, "baseline_flip_mean")
        if n_fm >= 0:
            self.baseline_flip_mean = doc.number(n_fm, 0.0)
        var n_hs = doc.object_get(r, "baseline_health_score")
        if n_hs >= 0:
            self.baseline_health_score = doc.number(n_hs, 0.0)
        var n_sh = doc.object_get(r, "baseline_state_hash")
        if n_sh >= 0:
            self.baseline_state_hash = _parse_u64_decimal(doc.text(n_sh, "0"))
        var n_tx = doc.object_get(r, "baseline_tx_id")
        if n_tx >= 0:
            self.baseline_tx_id = _parse_u64_decimal(doc.text(n_tx, "0"))
        var n_st = doc.object_get(r, "baseline_step_id")
        if n_st >= 0:
            self.baseline_step_id = doc.integer(n_st, -1)
        var n_bw = doc.object_get(r, "baseline_w")
        if n_bw >= 0:
            self.baseline_w = max(0, doc.integer(n_bw, 0))
        var n_bh = doc.object_get(r, "baseline_h")
        if n_bh >= 0:
            self.baseline_h = max(0, doc.integer(n_bh, 0))
        var n_rs = doc.object_get(r, "ratchet_step")
        if n_rs >= 0:
            self.ratchet_step = max(0, doc.integer(n_rs, 0))
        var n_te = doc.object_get(r, "total_evaluations")
        if n_te >= 0:
            self.total_evaluations = max(0, doc.integer(n_te, 0))
        var n_tr = doc.object_get(r, "total_rollbacks")
        if n_tr >= 0:
            self.total_rollbacks = max(0, doc.integer(n_tr, 0))
        var n_ct = doc.object_get(r, "contract")
        if n_ct >= 0:
            self.contract.apply_json_overrides(doc, n_ct)
        var png_bytes = read_bytes(memory_dir + "/ratchet_baseline.png")
        if len(png_bytes) > 0:
            var img = decode_png(png_bytes)
            if img.valid and img.width > 0 and img.height > 0:
                self.baseline_pixels = img.pixels.copy()
                self.baseline_w = img.width
                self.baseline_h = img.height
        return True
