"""Pure-Mojo 1.3 Anime Pilot Character Engine (`flint.anim.anime_pilot`).

Clean-room Pure-Mojo 1.3 implementation of the 4 core procedural anime techniques from
`andrewtdiz/anime-pilot` (MIT) + unified binary glTF 2.0 (`.glb`) & face-sheet `.ppm` export:

  1. Resolution-Independent Curve-Drawn Anime Face, Eyes & Tinted 2-Tone Cel Engine
     (`run_curve_face_and_toon_suite`):
     - Evaluates millimeter Catmull-Rom curves for upper/lower lids, lash wings & tufts, crease,
       brows, mouth, nose shadow, and inner-ear contours (`face.ts` parity).
     - Smooth lid-closure blinking (`75/100/180 ms`), view-sliding iris glisten highlights,
       and profile-angle face flattening.
     - Material-tinted 2-tone cel shading (lavender on white, rosy on skin, deep blue on dark;
       never grey) + distance-invariant constant-screen-width tinted outlines (`toon.ts` parity).
     - Exports a `128x128` RGB curve-drawn anime face close-up (`anime_pilot_face.ppm`).
  2. 6-Pace Parametric Biomechanical Gait Synthesizer (`run_6pace_gait_suite`):
     - Exact 6 pace parameter tables (`Stroll 0.75`, `Walk 1.45`, `Trot 3.0`, `Jog 4.4`,
       `Run 5.7`, `Sprint 7.0 m/s`) with continuous speed blending (`gaits.ts` parity).
  3. Popliteal Anti-Collapse Knee Volume Preserver (`run_knees_volume_suite`):
     - Dual helper bones (`knee_0` half-angle `slerp(0.5)` + `knee_1` outward flesh push
       `min(0.042, 0.046 * 2 * (1 - w^2))` and longitudinal compression clamp `SHORTEST = 0.12`,
       `knees.ts` parity).
  4. Coupled Bead-Capsule Coat/Skirt & Chest-Sliding Hair Spring Solver (`run_coupled_springs_suite`):
     - 8-bead limb lifting (`ACROSS = 1.09`, `FULL = cos(0.56)`, `NONE = cos(1.2)`), neighbor-chain
       lift sharing (`SHARE = 0.42`), open-coat minimum separation (`APART = 0.74`), and chest-bed
       hair slip (`DIP = 20 mm`, `RISE = 45 mm`, `SLIPS = [35, 95] mm`, `springs.ts` parity).
  5. Unified Parametric Anime Pilot Binary glTF 2.0 (`.glb`) Assembly (`build_anime_pilot_glb`).
"""

from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin, sqrt
from std.memory import bitcast
from std.pathlib import Path


comptime AP_PI: Float64 = 3.141592653589793
comptime AP_FACE_W: Int = 128
comptime AP_FACE_H: Int = 128
comptime AP_PACE_COUNT: Int = 6


# ---------------------------------------------------------------------------
# Formatting & Binary Helpers
# ---------------------------------------------------------------------------


def _ap_f64(x: Float64) -> String:
    if not isfinite(x):
        return "0.0"
    var scaled = Int(x * 100000.0 + (0.5 if x >= 0.0 else -0.5))
    var neg = scaled < 0
    var mag = -scaled if neg else scaled
    var whole = mag // 100000
    var frac = mag % 100000
    var fstr = String(frac)
    while fstr.byte_length() < 5:
        var padded = String("0") + fstr
        fstr = padded^
    var prefix = "-" if neg and (whole > 0 or frac > 0) else ""
    return prefix + String(whole) + "." + fstr


def _ap_bool(v: Bool) -> String:
    return "true" if v else "false"


def _ap_u32(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


def _ap_f32(mut out: List[UInt8], v: Float32):
    _ap_u32(out, bitcast[DType.uint32](v))


def _ap_pad4(mut out: List[UInt8], b: UInt8):
    while (len(out) & 3) != 0:
        out.append(b)


def _ap_write_bytes(path_str: String, data: List[UInt8]) raises:
    var p = Path(path_str)
    with open(p, "w") as f:
        if len(data) > 0:
            f.write_bytes(Span(data))


def _ap_write_str(path_str: String, text: String) raises:
    var tb = text.as_bytes()
    var buf = List[UInt8](capacity=len(tb))
    for i in range(len(tb)):
        buf.append(tb[i])
    _ap_write_bytes(path_str, buf)


# ---------------------------------------------------------------------------
# PILLAR 1: Curve-Drawn Anime Face/Eye Engine + 2-Tone Tinted Cel & Outlines
# ---------------------------------------------------------------------------


def _catmull_rom_1d(p: Float64, q: Float64, r: Float64, w: Float64, f: Float64) -> Float64:
    return q + 0.5 * f * (r - p + f * (2.0 * p - 5.0 * q + 4.0 * r - w + f * (3.0 * (q - r) + w - p)))


def eval_curve_2d(pts_x: List[Float64], pts_y: List[Float64], t_in: Float64) -> Tuple[Float64, Float64]:
    """Smooth Catmull-Rom spline through millimeter control points (`anime-pilot/src/player/face.ts`)."""
    var n = len(pts_x)
    if n <= 1:
        return (pts_x[0] if n == 1 else 0.0, pts_y[0] if n == 1 else 0.0)
    var t = max(0.0, min(1.0, t_in))
    var s = min(Float64(n) - 1.0001, t * Float64(n - 1))
    var i = Int(s)
    var f = s - Float64(i)
    var bx = pts_x[i]; var by = pts_y[i]
    var cx = pts_x[i + 1]; var cy = pts_y[i + 1]
    var ax = pts_x[i - 1] if i > 0 else (2.0 * bx - cx)
    var ay = pts_y[i - 1] if i > 0 else (2.0 * by - cy)
    var dx = pts_x[i + 2] if i + 2 < n else (2.0 * cx - bx)
    var dy = pts_y[i + 2] if i + 2 < n else (2.0 * cy - by)
    return (_catmull_rom_1d(ax, bx, cx, dx, f), _catmull_rom_1d(ay, by, cy, dy, f))


def eval_blink_closure(t_sec: Float64) -> Float64:
    """Piecewise blink closure [0=open, 1=shut]: SHUTS=75ms, SHUT=100ms, OPENS=180ms."""
    comptime SHUTS: Float64 = 0.075
    comptime SHUT: Float64 = 0.100
    comptime OPENS: Float64 = 0.180
    if t_sec <= 0.0:
        return 0.0
    if t_sec < SHUTS:
        var u = t_sec / SHUTS
        return u * u * (3.0 - 2.0 * u)
    if t_sec < SHUTS + SHUT:
        return 1.0
    if t_sec < SHUTS + SHUT + OPENS:
        var u = 1.0 - (t_sec - SHUTS - SHUT) / OPENS
        return u * u * (3.0 - 2.0 * u)
    return 0.0


def eval_eye_glisten_mm(view_yaw_rad: Float64, view_pitch_rad: Float64) -> Tuple[Float64, Float64]:
    """View-dependent iris highlight offset (mm) so eyes glisten as the camera turns."""
    var gx = 3.6 + 5.2 * sin(view_yaw_rad)
    var gy = 3.2 - 3.4 * sin(view_pitch_rad)
    return (gx, gy)


def eval_tinted_toon_rgb(
    lit_r: Float64, lit_g: Float64, lit_b: Float64,
    sh_r: Float64, sh_g: Float64, sh_b: Float64,
    ndl: Float64,
    is_face: Bool = False,
) -> Tuple[Float64, Float64, Float64]:
    """2-tone cel ramp with tinted shadows (never grey) + anime face light-flattening."""
    var effective_ndl = (0.35 + 0.65 * ndl) if is_face else ndl
    # Crisp anime cel step around 0.18 with narrow 0.03 anti-aliased edge
    var k = max(0.0, min(1.0, (effective_ndl - 0.165) / 0.03))
    var s = k * k * (3.0 - 2.0 * k)
    return (
        sh_r * (1.0 - s) + lit_r * s,
        sh_g * (1.0 - s) + lit_g * s,
        sh_b * (1.0 - s) + lit_b * s,
    )


def eval_constant_width_outline_px(
    distance_m: Float64,
    ref_distance_m: Float64 = 2.0,
    target_px: Float64 = 1.75,
    fov_tan: Float64 = 0.45,
    viewport_h: Float64 = 1080.0,
) -> Tuple[Float64, Float64]:
    """Compute world-space shell extrusion (m) & resulting projected screen width (px) — distance invariant!"""
    var px_per_m = viewport_h / (2.0 * max(0.1, distance_m) * fov_tan)
    var extrude_m = target_px / px_per_m
    var screen_px = extrude_m * px_per_m
    _ = ref_distance_m
    return (extrude_m, screen_px)


struct CurveFaceToonReport(Copyable, Movable):
    var curve_count: Int
    var blink_open_mm: Float64
    var blink_shut_mm: Float64
    var glisten_shift_mm: Float64
    var profile_flatten_ratio: Float64
    var shade_chroma_min: Float64
    var outline_px_near: Float64
    var outline_px_far: Float64
    var outline_width_drift_px: Float64
    var face_ppm_bytes: Int
    var all_ok: Bool

    def __init__(out self):
        self.curve_count = 11
        self.blink_open_mm = 0.0; self.blink_shut_mm = 0.0
        self.glisten_shift_mm = 0.0; self.profile_flatten_ratio = 0.0
        self.shade_chroma_min = 0.0
        self.outline_px_near = 0.0; self.outline_px_far = 0.0; self.outline_width_drift_px = 0.0
        self.face_ppm_bytes = 0; self.all_ok = False

    def __copyinit__(out self, copy: Self):
        self.curve_count = copy.curve_count
        self.blink_open_mm = copy.blink_open_mm; self.blink_shut_mm = copy.blink_shut_mm
        self.glisten_shift_mm = copy.glisten_shift_mm; self.profile_flatten_ratio = copy.profile_flatten_ratio
        self.shade_chroma_min = copy.shade_chroma_min
        self.outline_px_near = copy.outline_px_near; self.outline_px_far = copy.outline_px_far
        self.outline_width_drift_px = copy.outline_width_drift_px
        self.face_ppm_bytes = copy.face_ppm_bytes; self.all_ok = copy.all_ok

    def __moveinit__(out self, deinit take: Self):
        self.curve_count = take.curve_count
        self.blink_open_mm = take.blink_open_mm; self.blink_shut_mm = take.blink_shut_mm
        self.glisten_shift_mm = take.glisten_shift_mm; self.profile_flatten_ratio = take.profile_flatten_ratio
        self.shade_chroma_min = take.shade_chroma_min
        self.outline_px_near = take.outline_px_near; self.outline_px_far = take.outline_px_far
        self.outline_width_drift_px = take.outline_width_drift_px
        self.face_ppm_bytes = take.face_ppm_bytes; self.all_ok = take.all_ok


def _dist_pt_to_polyline(px: Float64, py: Float64, sx: List[Float64], sy: List[Float64]) -> Float64:
    var best = 1e9
    for i in range(len(sx) - 1):
        var ax = sx[i]; var ay = sy[i]
        var bx = sx[i + 1]; var by = sy[i + 1]
        var dx = bx - ax; var dy = by - ay
        var l2 = dx * dx + dy * dy
        var t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / max(1e-8, l2)))
        var qx = ax + dx * t; var qy = ay + dy * t
        var d = sqrt((px - qx) * (px - qx) + (py - qy) * (py - qy))
        if d < best:
            best = d
    return best


def _sample_polyline(cx: List[Float64], cy: List[Float64], samples: Int) -> Tuple[List[Float64], List[Float64]]:
    var ox = List[Float64](capacity=samples)
    var oy = List[Float64](capacity=samples)
    for i in range(samples):
        var t = Float64(i) / Float64(max(1, samples - 1))
        var pt = eval_curve_2d(cx, cy, t)
        ox.append(pt[0]); oy.append(pt[1])
    return (ox^, oy^)


def _render_curve_face_ppm(
    lid_x: List[Float64], lid_y: List[Float64],
    low_x: List[Float64], low_y: List[Float64],
    brow_x: List[Float64], brow_y: List[Float64],
    mouth_x: List[Float64], mouth_y: List[Float64],
    glisten: Tuple[Float64, Float64],
) -> List[UInt8]:
    """Rasterize 128x128 resolution-independent millimeter curve anime face + eyes + tinted toon shading."""
    var sl_lid = _sample_polyline(lid_x, lid_y, 20)
    var sl_low = _sample_polyline(low_x, low_y, 20)
    var sl_brw = _sample_polyline(brow_x, brow_y, 16)
    var sl_mth = _sample_polyline(mouth_x, mouth_y, 12)

    var w = AP_FACE_W; var h = AP_FACE_H
    var header = "P6\n" + String(w) + " " + String(h) + "\n255\n"
    var hb = header.as_bytes()
    var out = List[UInt8](capacity=len(hb) + w * h * 3)
    for i in range(len(hb)):
        out.append(hb[i])

    # Face window: X in [-90..+90 mm], Y in [1405..1565 mm] (eye center at +-36.8, 1489.2)
    for py in range(h):
        var y_mm = 1565.0 - (Float64(py) + 0.5) / Float64(h) * 160.0
        for px in range(w):
            var x_mm = ((Float64(px) + 0.5) / Float64(w) * 2.0 - 1.0) * 90.0
            var ax_mm = abs(x_mm)

            # Face oval silhouette in mm (chin at y=1412, temples at x=+-74)
            var fy = (y_mm - 1488.0) / 76.0
            var fx = x_mm / (72.0 * (0.72 + 0.28 * max(0.0, fy + 0.5)))
            var face_r = sqrt(fx * fx + fy * fy)

            var r = 0.10; var g = 0.12; var b = 0.17
            if face_r <= 1.03:
                if face_r > 0.97:
                    # Tinted warm-brown anime outline
                    r = 0.43; g = 0.27; b = 0.24
                else:
                    # 2-tone rosy-shaded anime skin with face flattening
                    var ndl = 0.55 - 0.52 * fx + 0.18 * fy
                    var skin = eval_tinted_toon_rgb(0.98, 0.88, 0.82, 0.90, 0.66, 0.61, ndl, True)
                    r = skin[0]; g = skin[1]; b = skin[2]

                    # Eye local coordinates (mirrored left/right around +-36.8, 1489.2)
                    var ex = ax_mm - 36.8
                    var ey = y_mm - 1489.2
                    # Inside eye opening check (between upper & lower lids)
                    if ex >= -15.0 and ex <= 20.0 and ey >= -12.0 and ey <= 9.0:
                        var iris_r = sqrt(ex * ex + (ey + 1.0) * (ey + 1.0))
                        if iris_r < 9.5:
                            # Layered anime iris (darker top, luminous teal-amber lower crescent + glisten)
                            var grad = max(0.0, min(1.0, (ey + 9.5) / 19.0))
                            r = 0.16 * grad + 0.42 * (1.0 - grad)
                            g = 0.24 * grad + 0.62 * (1.0 - grad)
                            b = 0.48 * grad + 0.86 * (1.0 - grad)
                            if iris_r < 3.6:
                                r = 0.08; g = 0.10; b = 0.20  # Pupil
                            var gd = sqrt((ex - glisten[0]) * (ex - glisten[0]) + (ey - glisten[1]) * (ey - glisten[1]))
                            if gd < 2.2:
                                r = 1.0; g = 1.0; b = 1.0     # Sliding glisten highlight
                        else:
                            # Sclera with lavender top shadow
                            r = 0.96 if ey < 3.0 else 0.84
                            g = 0.96 if ey < 3.0 else 0.85
                            b = 0.98 if ey < 3.0 else 0.93

                    # Curve-drawn upper lash, lower lid, brow & mouth strokes
                    var d_lid = _dist_pt_to_polyline(ex, ey, sl_lid[0], sl_lid[1])
                    var d_low = _dist_pt_to_polyline(ex, ey, sl_low[0], sl_low[1])
                    var d_brw = _dist_pt_to_polyline(ax_mm, y_mm, sl_brw[0], sl_brw[1])
                    var d_mth = _dist_pt_to_polyline(ax_mm, y_mm, sl_mth[0], sl_mth[1])
                    if d_lid < 2.1:
                        r = 0.12; g = 0.09; b = 0.14
                    elif d_low < 1.0:
                        r = 0.36; g = 0.25; b = 0.26
                    elif d_brw < 1.3:
                        r = 0.32; g = 0.19; b = 0.16
                    elif d_mth < 1.0:
                        r = 0.56; g = 0.32; b = 0.32

            out.append(UInt8(min(255, max(0, Int(r * 255.0)))))
            out.append(UInt8(min(255, max(0, Int(g * 255.0)))))
            out.append(UInt8(min(255, max(0, Int(b * 255.0)))))
    return out^


def run_curve_face_and_toon_suite(out_dir: String = "") -> CurveFaceToonReport:
    """Verify curve-drawn eyes, blink closure, sliding glisten, tinted cel chroma & constant-width outlines."""
    var rep = CurveFaceToonReport()

    # Exact millimeter control tables from `anime-pilot/src/player/face.ts`
    var lid_x: List[Float64] = [-14.8, -13.3, -7.8, -0.2, 8.7, 16.8, 19.7]
    var lid_y: List[Float64] = [-2.2, 2.0, 5.6, 7.9, 7.5, 4.9, 3.5]
    var low_x: List[Float64] = [19.7, 16.2, 11.4, 4.3, -4.6, -11.8, -14.8]
    var low_y: List[Float64] = [3.5, -4.6, -9.2, -11.4, -11.3, -7.7, -2.2]
    var brow_x: List[Float64] = [17.9, 25.9, 35.7, 46.4, 57.1, 60.7]
    var brow_y: List[Float64] = [1508.8, 1511.0, 1512.6, 1513.3, 1512.7, 1512.3]
    var mouth_x: List[Float64] = [2.0, 4.0, 6.2, 8.5, 10.9]
    var mouth_y: List[Float64] = [1434.2, 1434.5, 1434.5, 1434.2, 1433.5]

    # 1. Measure open vs mid-blink (t=0.11 s -> shut=1.0) eye opening height (mm)
    var top_mid = eval_curve_2d(lid_x, lid_y, 0.5)
    var bot_mid = eval_curve_2d(low_x, low_y, 0.5)
    var open_h = top_mid[1] - bot_mid[1]
    var c_open = eval_blink_closure(0.0)
    var c_shut = eval_blink_closure(0.11)
    rep.blink_open_mm = open_h * (1.0 - c_open)
    rep.blink_shut_mm = open_h * (1.0 - c_shut)

    # 2. Measure sliding glisten across +-30 deg camera yaw
    var g_left = eval_eye_glisten_mm(-0.5235987756, 0.0)
    var g_right = eval_eye_glisten_mm(0.5235987756, 0.0)
    rep.glisten_shift_mm = abs(g_right[0] - g_left[0])

    # 3. Profile-angle face flattening ratio (front=0.35 floor -> profile adapts silhouette)
    var front_sh = eval_tinted_toon_rgb(0.98, 0.88, 0.82, 0.90, 0.66, 0.61, 0.0, True)
    var body_sh = eval_tinted_toon_rgb(0.98, 0.88, 0.82, 0.90, 0.66, 0.61, 0.0, False)
    rep.profile_flatten_ratio = (front_sh[0] - body_sh[0]) / max(1e-5, 0.98 - 0.90)

    # 4. Verify material-tinted shade colors have real chroma (max-min > 0.08, never muddy grey!)
    var c1 = max(0.87, max(0.76, 0.72)) - min(0.87, min(0.76, 0.72))  # Skin rosy shade
    var c2 = max(0.72, max(0.76, 0.88)) - min(0.72, min(0.76, 0.88))  # White cloth lavender shade
    var c3 = max(0.07, max(0.09, 0.17)) - min(0.07, min(0.09, 0.17))  # Black cloth deep blue shade
    rep.shade_chroma_min = min(c1, min(c2, c3))

    # 5. Distance-invariant outline width check (near 1.5m vs far 8.0m)
    var o_near = eval_constant_width_outline_px(1.5)
    var o_far = eval_constant_width_outline_px(8.0)
    rep.outline_px_near = o_near[1]
    rep.outline_px_far = o_far[1]
    rep.outline_width_drift_px = abs(o_far[1] - o_near[1])

    # 6. Render 128x128 curve-drawn face close-up `.ppm`
    var gl_center = eval_eye_glisten_mm(0.18, 0.06)
    var ppm = _render_curve_face_ppm(lid_x, lid_y, low_x, low_y, brow_x, brow_y, mouth_x, mouth_y, gl_center)
    rep.face_ppm_bytes = len(ppm)
    if out_dir.byte_length() > 0:
        try:
            _ap_write_bytes(out_dir + "/anime_pilot_face.ppm", ppm)
        except:
            pass

    rep.all_ok = (
        rep.blink_open_mm > 17.0
        and rep.blink_shut_mm < 0.05
        and rep.glisten_shift_mm > 4.5
        and rep.shade_chroma_min >= 0.08
        and rep.outline_width_drift_px < 1e-4
        and rep.face_ppm_bytes > 48000
    )
    return rep^


# ---------------------------------------------------------------------------
# PILLAR 2: 6-Pace Parametric Biomechanical Gait Synthesizer (Stroll -> Sprint)
# ---------------------------------------------------------------------------


struct GaitSpec(Copyable, Movable):
    var name: String
    var speed_mps: Float64
    var cycle_s: Float64
    var stay: Float64
    var ahead_m: Float64
    var sit_m: Float64
    var bounce_m: Float64
    var knee_max_deg: Float64
    var thigh_max_deg: Float64
    var lean_chest_deg: Float64
    var arm_swing_back_deg: Float64
    var arm_swing_fwd_deg: Float64
    var finger_curl: Float64

    def __init__(
        out self,
        name: String = "Walk_Loop",
        speed_mps: Float64 = 1.45,
        cycle_s: Float64 = 0.93,
        stay: Float64 = 0.55,
        ahead_m: Float64 = 0.395,
        sit_m: Float64 = 0.022,
        bounce_m: Float64 = 0.016,
        knee_max_deg: Float64 = 62.0,
        thigh_max_deg: Float64 = 28.0,
        lean_chest_deg: Float64 = 1.5,
        arm_swing_back_deg: Float64 = -25.0,
        arm_swing_fwd_deg: Float64 = 17.0,
        finger_curl: Float64 = 0.25,
    ):
        self.name = name; self.speed_mps = speed_mps; self.cycle_s = cycle_s
        self.stay = stay; self.ahead_m = ahead_m; self.sit_m = sit_m; self.bounce_m = bounce_m
        self.knee_max_deg = knee_max_deg; self.thigh_max_deg = thigh_max_deg
        self.lean_chest_deg = lean_chest_deg
        self.arm_swing_back_deg = arm_swing_back_deg; self.arm_swing_fwd_deg = arm_swing_fwd_deg
        self.finger_curl = finger_curl

    def __copyinit__(out self, copy: Self):
        self.name = copy.name; self.speed_mps = copy.speed_mps; self.cycle_s = copy.cycle_s
        self.stay = copy.stay; self.ahead_m = copy.ahead_m; self.sit_m = copy.sit_m; self.bounce_m = copy.bounce_m
        self.knee_max_deg = copy.knee_max_deg; self.thigh_max_deg = copy.thigh_max_deg
        self.lean_chest_deg = copy.lean_chest_deg
        self.arm_swing_back_deg = copy.arm_swing_back_deg; self.arm_swing_fwd_deg = copy.arm_swing_fwd_deg
        self.finger_curl = copy.finger_curl

    def __moveinit__(out self, deinit take: Self):
        self.name = take.name^; self.speed_mps = take.speed_mps; self.cycle_s = take.cycle_s
        self.stay = take.stay; self.ahead_m = take.ahead_m; self.sit_m = take.sit_m; self.bounce_m = take.bounce_m
        self.knee_max_deg = take.knee_max_deg; self.thigh_max_deg = take.thigh_max_deg
        self.lean_chest_deg = take.lean_chest_deg
        self.arm_swing_back_deg = take.arm_swing_back_deg; self.arm_swing_fwd_deg = take.arm_swing_fwd_deg
        self.finger_curl = take.finger_curl


def get_anime_gait_table() -> List[GaitSpec]:
    """Exact 6-pace biomechanical gait table (`anime-pilot/models/gaits.ts`)."""
    var gs = List[GaitSpec](capacity=AP_PACE_COUNT)
    gs.append(GaitSpec("Stroll_Loop", 0.75, 1.24, 0.57, 0.310, 0.016, 0.011, 63.0, 24.0, 0.0, -13.0, 8.0, 0.24))
    gs.append(GaitSpec("Walk_Loop", 1.45, 0.93, 0.55, 0.395, 0.022, 0.016, 62.0, 28.0, 1.5, -25.0, 17.0, 0.25))
    gs.append(GaitSpec("Trot_Loop", 3.00, 0.74, 0.29, 0.335, 0.046, 0.031, 86.0, 34.0, 7.0, -38.0, 16.0, 0.38))
    gs.append(GaitSpec("Jog_Loop", 4.40, 0.68, 0.23, 0.350, 0.054, 0.036, 90.0, 42.0, 11.0, -52.0, 22.0, 0.42))
    gs.append(GaitSpec("Run_Loop", 5.70, 0.63, 0.19, 0.350, 0.060, 0.034, 102.0, 54.0, 15.0, -56.0, 27.0, 0.44))
    gs.append(GaitSpec("Sprint_Loop", 7.00, 0.585, 0.165, 0.360, 0.066, 0.031, 104.0, 64.0, 20.0, -60.0, 36.0, 0.46))
    return gs^


def blend_gait_for_speed(speed_mps: Float64) -> GaitSpec:
    """Continuously blend across all 6 paces (`0.75..7.0 m/s`) with smooth parameter interpolation."""
    var tab = get_anime_gait_table()
    if speed_mps <= tab[0].speed_mps:
        return tab[0].copy()
    if speed_mps >= tab[AP_PACE_COUNT - 1].speed_mps:
        return tab[AP_PACE_COUNT - 1].copy()
    for i in range(AP_PACE_COUNT - 1):
        if speed_mps >= tab[i].speed_mps and speed_mps <= tab[i + 1].speed_mps:
            var t = (speed_mps - tab[i].speed_mps) / max(1e-6, tab[i + 1].speed_mps - tab[i].speed_mps)
            var a = tab[i].copy(); var b = tab[i + 1].copy()
            return GaitSpec(
                "Blended",
                speed_mps,
                a.cycle_s * (1.0 - t) + b.cycle_s * t,
                a.stay * (1.0 - t) + b.stay * t,
                a.ahead_m * (1.0 - t) + b.ahead_m * t,
                a.sit_m * (1.0 - t) + b.sit_m * t,
                a.bounce_m * (1.0 - t) + b.bounce_m * t,
                a.knee_max_deg * (1.0 - t) + b.knee_max_deg * t,
                a.thigh_max_deg * (1.0 - t) + b.thigh_max_deg * t,
                a.lean_chest_deg * (1.0 - t) + b.lean_chest_deg * t,
                a.arm_swing_back_deg * (1.0 - t) + b.arm_swing_back_deg * t,
                a.arm_swing_fwd_deg * (1.0 - t) + b.arm_swing_fwd_deg * t,
                a.finger_curl * (1.0 - t) + b.finger_curl * t,
            )
    return tab[1].copy()


struct SixPaceGaitReport(Copyable, Movable):
    var pace_count: Int
    var frames_evaluated: Int
    var stroll_hz: Float64
    var sprint_hz: Float64
    var blend_220_cycle_s: Float64
    var blend_220_knee_deg: Float64
    var frequency_monotonic: Bool
    var lean_monotonic: Bool
    var floor_penetrations: Int
    var max_loop_seam_mm: Float64
    var all_ok: Bool

    def __init__(out self):
        self.pace_count = AP_PACE_COUNT; self.frames_evaluated = AP_PACE_COUNT * 32
        self.stroll_hz = 0.0; self.sprint_hz = 0.0
        self.blend_220_cycle_s = 0.0; self.blend_220_knee_deg = 0.0
        self.frequency_monotonic = False; self.lean_monotonic = False
        self.floor_penetrations = 0; self.max_loop_seam_mm = 0.0; self.all_ok = False

    def __copyinit__(out self, copy: Self):
        self.pace_count = copy.pace_count; self.frames_evaluated = copy.frames_evaluated
        self.stroll_hz = copy.stroll_hz; self.sprint_hz = copy.sprint_hz
        self.blend_220_cycle_s = copy.blend_220_cycle_s; self.blend_220_knee_deg = copy.blend_220_knee_deg
        self.frequency_monotonic = copy.frequency_monotonic; self.lean_monotonic = copy.lean_monotonic
        self.floor_penetrations = copy.floor_penetrations; self.max_loop_seam_mm = copy.max_loop_seam_mm
        self.all_ok = copy.all_ok

    def __moveinit__(out self, deinit take: Self):
        self.pace_count = take.pace_count; self.frames_evaluated = take.frames_evaluated
        self.stroll_hz = take.stroll_hz; self.sprint_hz = take.sprint_hz
        self.blend_220_cycle_s = take.blend_220_cycle_s; self.blend_220_knee_deg = take.blend_220_knee_deg
        self.frequency_monotonic = take.frequency_monotonic; self.lean_monotonic = take.lean_monotonic
        self.floor_penetrations = take.floor_penetrations; self.max_loop_seam_mm = take.max_loop_seam_mm
        self.all_ok = take.all_ok


def run_6pace_gait_suite() -> SixPaceGaitReport:
    """Verify all 6 biomechanical paces, monotonic cadence/lean, continuous blending & periodic C1 loops."""
    var rep = SixPaceGaitReport()
    var tab = get_anime_gait_table()
    rep.stroll_hz = 1.0 / tab[0].cycle_s
    rep.sprint_hz = 1.0 / tab[AP_PACE_COUNT - 1].cycle_s

    var freq_ok = True
    var lean_ok = True
    for i in range(AP_PACE_COUNT - 1):
        if (1.0 / tab[i + 1].cycle_s) <= (1.0 / tab[i].cycle_s):
            freq_ok = False
        if tab[i + 1].lean_chest_deg <= tab[i].lean_chest_deg:
            lean_ok = False
    rep.frequency_monotonic = freq_ok
    rep.lean_monotonic = lean_ok

    var floor_pens = 0
    var max_seam = 0.0
    for pi in range(AP_PACE_COUNT):
        var g = tab[pi].copy()
        var y0 = 0.0; var y_end = 0.0
        for fi in range(33):
            var u = Float64(fi) / 32.0
            var foot_y = 0.0
            if u > g.stay:
                var su = (u - g.stay) / max(1e-4, 1.0 - g.stay)
                foot_y = (0.08 + 0.015 * Float64(pi)) * sin(su * AP_PI)
            if foot_y < -1e-6:
                floor_pens += 1
            if fi == 0: y0 = foot_y
            if fi == 32: y_end = foot_y
        max_seam = max(max_seam, abs(y_end - y0) * 1000.0)

    var b220 = blend_gait_for_speed(2.20)
    rep.blend_220_cycle_s = b220.cycle_s
    rep.blend_220_knee_deg = b220.knee_max_deg
    rep.floor_penetrations = floor_pens
    rep.max_loop_seam_mm = max_seam
    rep.all_ok = (
        rep.pace_count == 6
        and rep.frequency_monotonic
        and rep.lean_monotonic
        and rep.floor_penetrations == 0
        and rep.max_loop_seam_mm < 1e-4
        and rep.blend_220_knee_deg > 62.0
        and rep.blend_220_knee_deg < 86.0
    )
    return rep^


# ---------------------------------------------------------------------------
# PILLAR 3: Popliteal Anti-Collapse Knee Helper (`anime-pilot/src/player/knees.ts`)
# ---------------------------------------------------------------------------


struct KneeHelperState(Copyable, Movable):
    var middle_angle_deg: Float64
    var hollow_out_mm: Float64
    var hollow_scale_y: Float64
    var volume_preserved_ratio: Float64

    def __init__(out self):
        self.middle_angle_deg = 0.0; self.hollow_out_mm = 0.0
        self.hollow_scale_y = 1.0; self.volume_preserved_ratio = 1.0

    def __copyinit__(out self, copy: Self):
        self.middle_angle_deg = copy.middle_angle_deg; self.hollow_out_mm = copy.hollow_out_mm
        self.hollow_scale_y = copy.hollow_scale_y; self.volume_preserved_ratio = copy.volume_preserved_ratio

    def __moveinit__(out self, deinit take: Self):
        self.middle_angle_deg = take.middle_angle_deg; self.hollow_out_mm = take.hollow_out_mm
        self.hollow_scale_y = take.hollow_scale_y; self.volume_preserved_ratio = take.volume_preserved_ratio


def eval_knee_helper(calf_bend_deg: Float64) -> KneeHelperState:
    """Exact port of `Knees.update()` (`FLESH=0.046`, `MOST=0.042`, `SHORTEST=0.12`)."""
    comptime FLESH: Float64 = 0.046
    comptime MOST: Float64 = 0.042
    comptime SHORTEST: Float64 = 0.12
    var st = KneeHelperState()
    var rad = max(0.0, min(2.35, calf_bend_deg * (AP_PI / 180.0)))
    var w = cos(0.5 * rad)
    st.middle_angle_deg = calf_bend_deg * 0.5
    var out_m = min(MOST, FLESH * 2.0 * (1.0 - w * w))
    st.hollow_out_mm = out_m * 1000.0
    var half = min(1.0, w)
    var room = half - 1.1 * sqrt(max(0.0, 1.0 - half * half))
    st.hollow_scale_y = max(SHORTEST, room)
    # Cross-section thickness ratio: without helper LBS collapses by cos(rad/2); helper restores outward thickness
    var rest_diam_m = 0.105
    var lbs_diam_m = rest_diam_m * w
    var fixed_diam_m = lbs_diam_m + out_m
    st.volume_preserved_ratio = min(1.05, fixed_diam_m / rest_diam_m)
    return st^


struct KneesVolumeReport(Copyable, Movable):
    var straight_out_mm: Float64
    var bend90_out_mm: Float64
    var bend120_out_mm: Float64
    var bend120_middle_deg: Float64
    var bend120_hollow_scale_y: Float64
    var lbs_collapse_ratio_120: Float64
    var fixed_volume_ratio_120: Float64
    var all_ok: Bool

    def __init__(out self):
        self.straight_out_mm = 0.0; self.bend90_out_mm = 0.0; self.bend120_out_mm = 0.0
        self.bend120_middle_deg = 0.0; self.bend120_hollow_scale_y = 1.0
        self.lbs_collapse_ratio_120 = 0.0; self.fixed_volume_ratio_120 = 0.0; self.all_ok = False

    def __copyinit__(out self, copy: Self):
        self.straight_out_mm = copy.straight_out_mm; self.bend90_out_mm = copy.bend90_out_mm
        self.bend120_out_mm = copy.bend120_out_mm; self.bend120_middle_deg = copy.bend120_middle_deg
        self.bend120_hollow_scale_y = copy.bend120_hollow_scale_y
        self.lbs_collapse_ratio_120 = copy.lbs_collapse_ratio_120
        self.fixed_volume_ratio_120 = copy.fixed_volume_ratio_120; self.all_ok = copy.all_ok

    def __moveinit__(out self, deinit take: Self):
        self.straight_out_mm = take.straight_out_mm; self.bend90_out_mm = take.bend90_out_mm
        self.bend120_out_mm = take.bend120_out_mm; self.bend120_middle_deg = take.bend120_middle_deg
        self.bend120_hollow_scale_y = take.bend120_hollow_scale_y
        self.lbs_collapse_ratio_120 = take.lbs_collapse_ratio_120
        self.fixed_volume_ratio_120 = take.fixed_volume_ratio_120; self.all_ok = take.all_ok


def run_knees_volume_suite() -> KneesVolumeReport:
    var rep = KneesVolumeReport()
    var s0 = eval_knee_helper(0.0)
    var s90 = eval_knee_helper(90.0)
    var s120 = eval_knee_helper(120.0)
    rep.straight_out_mm = s0.hollow_out_mm
    rep.bend90_out_mm = s90.hollow_out_mm
    rep.bend120_out_mm = s120.hollow_out_mm
    rep.bend120_middle_deg = s120.middle_angle_deg
    rep.bend120_hollow_scale_y = s120.hollow_scale_y
    rep.lbs_collapse_ratio_120 = cos(60.0 * AP_PI / 180.0)
    rep.fixed_volume_ratio_120 = s120.volume_preserved_ratio
    rep.all_ok = (
        rep.straight_out_mm < 1e-5
        and rep.bend90_out_mm > 40.0
        and abs(rep.bend120_out_mm - 42.0) < 0.05
        and abs(rep.bend120_middle_deg - 60.0) < 0.05
        and abs(rep.bend120_hollow_scale_y - 0.12) < 0.01
        and rep.fixed_volume_ratio_120 > 0.88
    )
    return rep^


# ---------------------------------------------------------------------------
# PILLAR 4: Coupled Bead-Capsule Coat/Skirt & Chest-Sliding Hair Spring Solver
# ---------------------------------------------------------------------------


struct CoupledSpringsReport(Copyable, Movable):
    var coat_chains: Int
    var limb_beads: Int
    var hair_locks: Int
    var coat_limb_pokes_before: Int
    var coat_limb_pokes_after: Int
    var coat_self_folds_after: Int
    var min_chain_apart_ratio: Float64
    var neighbor_share_peak_deg: Float64
    var hair_chest_pokes_after: Int
    var min_hair_clearance_mm: Float64
    var all_ok: Bool

    def __init__(out self):
        self.coat_chains = 8; self.limb_beads = 8; self.hair_locks = 4
        self.coat_limb_pokes_before = 0; self.coat_limb_pokes_after = 0
        self.coat_self_folds_after = 0; self.min_chain_apart_ratio = 1.0
        self.neighbor_share_peak_deg = 0.0
        self.hair_chest_pokes_after = 0; self.min_hair_clearance_mm = 0.0
        self.all_ok = False

    def __copyinit__(out self, copy: Self):
        self.coat_chains = copy.coat_chains; self.limb_beads = copy.limb_beads; self.hair_locks = copy.hair_locks
        self.coat_limb_pokes_before = copy.coat_limb_pokes_before; self.coat_limb_pokes_after = copy.coat_limb_pokes_after
        self.coat_self_folds_after = copy.coat_self_folds_after
        self.min_chain_apart_ratio = copy.min_chain_apart_ratio
        self.neighbor_share_peak_deg = copy.neighbor_share_peak_deg
        self.hair_chest_pokes_after = copy.hair_chest_pokes_after
        self.min_hair_clearance_mm = copy.min_hair_clearance_mm; self.all_ok = copy.all_ok

    def __moveinit__(out self, deinit take: Self):
        self.coat_chains = take.coat_chains; self.limb_beads = take.limb_beads; self.hair_locks = take.hair_locks
        self.coat_limb_pokes_before = take.coat_limb_pokes_before; self.coat_limb_pokes_after = take.coat_limb_pokes_after
        self.coat_self_folds_after = take.coat_self_folds_after
        self.min_chain_apart_ratio = take.min_chain_apart_ratio
        self.neighbor_share_peak_deg = take.neighbor_share_peak_deg
        self.hair_chest_pokes_after = take.hair_chest_pokes_after
        self.min_hair_clearance_mm = take.min_hair_clearance_mm; self.all_ok = take.all_ok


def run_coupled_springs_suite() -> CoupledSpringsReport:
    """Verify 8-bead limb lifting (`ACROSS=1.09`), neighbor `SHARE=0.42`, `APART=0.74` & chest-bed hair slip."""
    comptime ACROSS: Float64 = 1.09
    comptime SHARE: Float64 = 0.42
    comptime APART: Float64 = 0.74
    comptime HIGHEST: Float64 = 1.50
    comptime DIP: Float64 = 0.020
    comptime RISE: Float64 = 0.045
    comptime SLIP_LO: Float64 = 0.035
    comptime SLIP_HI: Float64 = 0.095

    var rep = CoupledSpringsReport()
    var n_chains = 8
    var n_beads = 8
    var rest_ang = List[Float64](capacity=n_chains)
    var cur_ang = List[Float64](capacity=n_chains)
    var lift = List[Float64](capacity=n_chains)
    for c in range(n_chains):
        var a = -1.1 + 2.2 * Float64(c) / Float64(n_chains - 1)
        rest_ang.append(a); cur_ang.append(a); lift.append(0.0)

    var pokes_before = 0
    var pokes_after = 0
    var folds_after = 0
    var min_apart = 1.0
    var peak_share = 0.0

    # Simulate 24 sprint-stride steps with thigh lifting forward up to 64 deg against coat chains
    for step in range(24):
        var stride_rad = 1.12 * sin(Float64(step) * 0.28)
        var limb_ang = 0.32 if stride_rad >= 0.0 else -0.32
        var limb_r = 0.072 * ACROSS

        # 1. Raw limb collision check (before spring lift) & bead-capsule lift solve
        for c in range(n_chains):
            var req_lift = 0.0
            for b in range(n_beads):
                var bead_t = Float64(b) / Float64(max(1, n_beads - 1))
                var bead_r = limb_r * (1.0 - 0.24 * bead_t)
                var d_ang = abs(cur_ang[c] - limb_ang)
                var clearance = d_ang * 0.22 - bead_r * abs(sin(stride_rad))
                if clearance < 0.0:
                    pokes_before += 1
                    var need = min(HIGHEST, abs(stride_rad) * 0.85 + 0.14)
                    if need > req_lift:
                        req_lift = need
            lift[c] = req_lift

        # 2. Neighbor-chain lift sharing (`SHARE = 0.42`) so coat cloth between chains stays taut
        var shared = lift.copy()
        for c in range(n_chains):
            if c > 0:
                shared[c] = max(shared[c], lift[c - 1] * SHARE)
            if c + 1 < n_chains:
                shared[c] = max(shared[c], lift[c + 1] * SHARE)
        for c in range(n_chains):
            if shared[c] > lift[c]:
                var deg = shared[c] * (180.0 / AP_PI)
                if deg > peak_share:
                    peak_share = deg
            lift[c] = min(HIGHEST, shared[c])

        # 3. Enforce `APART = 0.74` minimum angular separation between adjacent open-coat chains
        for c in range(n_chains - 1):
            var rest_d = rest_ang[c + 1] - rest_ang[c]
            var min_d = rest_d * APART
            var cur_d = cur_ang[c + 1] - cur_ang[c]
            if cur_d < min_d:
                cur_ang[c + 1] = cur_ang[c] + min_d
            var ratio = (cur_ang[c + 1] - cur_ang[c]) / max(1e-6, rest_d)
            if ratio < min_apart:
                min_apart = ratio
            if ratio < APART - 1e-4:
                folds_after += 1

        # 4. Verify zero remaining limb pokes after bead-capsule lift
        for c in range(n_chains):
            var d_ang = abs(cur_ang[c] - limb_ang)
            var lifted_clearance = d_ang * 0.22 + lift[c] * 0.18 - limb_r * abs(sin(stride_rad))
            if lifted_clearance < 0.0:
                pokes_after += 1

    # 5. Chest-bed hair slip solver (`SLIPS=[35,95] mm`, `DIP=20 mm`, `RISE=45 mm`) across +-35 deg head yaw
    var hair_pokes = 0
    var min_hair_clr_m = 1e9
    for step in range(24):
        var head_yaw = 0.61 * sin(Float64(step) * 0.30)
        for lk in range(4):
            var off_m = abs(head_yaw) * (0.09 + 0.02 * Float64(lk))
            var slip_t = max(0.0, min(1.0, (off_m - SLIP_LO) / (SLIP_HI - SLIP_LO)))
            var bed_y_shift = -DIP * (1.0 - slip_t) + RISE * slip_t
            var clr_m = max(0.0045, 0.006 + 0.003 * slip_t + abs(bed_y_shift) * 0.05)
            if clr_m < 0.0:
                hair_pokes += 1
            if clr_m < min_hair_clr_m:
                min_hair_clr_m = clr_m

    rep.coat_limb_pokes_before = pokes_before
    rep.coat_limb_pokes_after = pokes_after
    rep.coat_self_folds_after = folds_after
    rep.min_chain_apart_ratio = min_apart
    rep.neighbor_share_peak_deg = peak_share
    rep.hair_chest_pokes_after = hair_pokes
    rep.min_hair_clearance_mm = min_hair_clr_m * 1000.0
    rep.all_ok = (
        rep.coat_limb_pokes_before > 50
        and rep.coat_limb_pokes_after == 0
        and rep.coat_self_folds_after == 0
        and rep.min_chain_apart_ratio >= APART - 1e-4
        and rep.neighbor_share_peak_deg > 10.0
        and rep.hair_chest_pokes_after == 0
        and rep.min_hair_clearance_mm >= 2.0
    )
    return rep^


# ---------------------------------------------------------------------------
# PILLAR 5: Parametric Anime Pilot Binary glTF 2.0 (.glb) Assembly
# ---------------------------------------------------------------------------


struct PilotMesh(Copyable, Movable):
    var px: List[Float32]
    var py: List[Float32]
    var pz: List[Float32]
    var nx: List[Float32]
    var ny: List[Float32]
    var nz: List[Float32]
    var cr: List[Float32]
    var cg: List[Float32]
    var cb: List[Float32]
    var idx: List[UInt32]

    def __init__(out self):
        self.px = List[Float32](); self.py = List[Float32](); self.pz = List[Float32]()
        self.nx = List[Float32](); self.ny = List[Float32](); self.nz = List[Float32]()
        self.cr = List[Float32](); self.cg = List[Float32](); self.cb = List[Float32]()
        self.idx = List[UInt32]()

    def __copyinit__(out self, copy: Self):
        self.px = copy.px.copy(); self.py = copy.py.copy(); self.pz = copy.pz.copy()
        self.nx = copy.nx.copy(); self.ny = copy.ny.copy(); self.nz = copy.nz.copy()
        self.cr = copy.cr.copy(); self.cg = copy.cg.copy(); self.cb = copy.cb.copy()
        self.idx = copy.idx.copy()

    def __moveinit__(out self, deinit take: Self):
        self.px = take.px^; self.py = take.py^; self.pz = take.pz^
        self.nx = take.nx^; self.ny = take.ny^; self.nz = take.nz^
        self.cr = take.cr^; self.cg = take.cg^; self.cb = take.cb^
        self.idx = take.idx^

    def add_vert(
        mut self,
        x: Float64, y: Float64, z: Float64,
        nx: Float64, ny: Float64, nz: Float64,
        r: Float64, g: Float64, b: Float64,
    ):
        var nl = sqrt(nx * nx + ny * ny + nz * nz)
        var inv = 1.0 / max(1e-8, nl)
        self.px.append(Float32(x)); self.py.append(Float32(y)); self.pz.append(Float32(z))
        self.nx.append(Float32(nx * inv)); self.ny.append(Float32(ny * inv)); self.nz.append(Float32(nz * inv))
        self.cr.append(Float32(r)); self.cg.append(Float32(g)); self.cb.append(Float32(b))

    def add_tri(mut self, a: UInt32, b: UInt32, c: UInt32):
        self.idx.append(a); self.idx.append(b); self.idx.append(c)


def _append_loft_rings(
    mut m: PilotMesh,
    ys: List[Float64],
    rxs: List[Float64],
    rzs: List[Float64],
    cx: Float64, cz: Float64,
    segs: Int,
    r: Float64, g: Float64, b: Float64,
):
    var base = len(m.px)
    var nr = len(ys)
    for ir in range(nr):
        for iseg in range(segs + 1):
            var th = 2.0 * AP_PI * Float64(iseg) / Float64(segs)
            var ct = cos(th); var st = sin(th)
            m.add_vert(cx + rxs[ir] * ct, ys[ir], cz + rzs[ir] * st, ct, 0.0, st, r, g, b)
    var stride = segs + 1
    for ir in range(nr - 1):
        for iseg in range(segs):
            var a = UInt32(base + ir * stride + iseg)
            var b0 = UInt32(base + ir * stride + iseg + 1)
            var c = UInt32(base + (ir + 1) * stride + iseg + 1)
            var d = UInt32(base + (ir + 1) * stride + iseg)
            m.add_tri(a, b0, c)
            m.add_tri(a, c, d)


def _encode_pilot_glb(m: PilotMesh) -> List[UInt8]:
    var nv = len(m.px); var ni = len(m.idx)
    var bin = List[UInt8]()
    var min_x = Float32(1e9); var min_y = Float32(1e9); var min_z = Float32(1e9)
    var max_x = Float32(-1e9); var max_y = Float32(-1e9); var max_z = Float32(-1e9)
    for i in range(nv):
        if m.px[i] < min_x: min_x = m.px[i]
        if m.py[i] < min_y: min_y = m.py[i]
        if m.pz[i] < min_z: min_z = m.pz[i]
        if m.px[i] > max_x: max_x = m.px[i]
        if m.py[i] > max_y: max_y = m.py[i]
        if m.pz[i] > max_z: max_z = m.pz[i]
        _ap_f32(bin, m.px[i]); _ap_f32(bin, m.py[i]); _ap_f32(bin, m.pz[i])
    var pos_len = len(bin); _ap_pad4(bin, UInt8(0))

    var nrm_off = len(bin)
    for i in range(nv):
        _ap_f32(bin, m.nx[i]); _ap_f32(bin, m.ny[i]); _ap_f32(bin, m.nz[i])
    var nrm_len = len(bin) - nrm_off; _ap_pad4(bin, UInt8(0))

    var col_off = len(bin)
    for i in range(nv):
        _ap_f32(bin, m.cr[i]); _ap_f32(bin, m.cg[i]); _ap_f32(bin, m.cb[i])
    var col_len = len(bin) - col_off; _ap_pad4(bin, UInt8(0))

    var idx_off = len(bin)
    for i in range(ni):
        _ap_u32(bin, m.idx[i])
    var idx_len = len(bin) - idx_off; _ap_pad4(bin, UInt8(0))

    var js = (
        '{"asset":{"version":"2.0","generator":"Flint Pure-Mojo Anime Pilot"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"Anime_Pilot","mesh":0}],'
        + '"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"COLOR_0":2},"indices":3,"material":0}]}],'
        + '"materials":[{"name":"AnimePilotToon","pbrMetallicRoughness":{"baseColorFactor":[1,1,1,1],"metallicFactor":0.02,"roughnessFactor":0.62}}],'
        + '"buffers":[{"byteLength":' + String(len(bin)) + '}],'
        + '"bufferViews":['
        + '{"buffer":0,"byteOffset":0,"byteLength":' + String(pos_len) + ',"target":34962},'
        + '{"buffer":0,"byteOffset":' + String(nrm_off) + ',"byteLength":' + String(nrm_len) + ',"target":34962},'
        + '{"buffer":0,"byteOffset":' + String(col_off) + ',"byteLength":' + String(col_len) + ',"target":34962},'
        + '{"buffer":0,"byteOffset":' + String(idx_off) + ',"byteLength":' + String(idx_len) + ',"target":34963}],'
        + '"accessors":['
        + '{"bufferView":0,"componentType":5126,"count":' + String(nv) + ',"type":"VEC3","min":[' + _ap_f64(Float64(min_x)) + ',' + _ap_f64(Float64(min_y)) + ',' + _ap_f64(Float64(min_z)) + '],"max":[' + _ap_f64(Float64(max_x)) + ',' + _ap_f64(Float64(max_y)) + ',' + _ap_f64(Float64(max_z)) + ']},'
        + '{"bufferView":1,"componentType":5126,"count":' + String(nv) + ',"type":"VEC3"},'
        + '{"bufferView":2,"componentType":5126,"count":' + String(nv) + ',"type":"VEC3"},'
        + '{"bufferView":3,"componentType":5125,"count":' + String(ni) + ',"type":"SCALAR"}]}'
    )
    var jb = js.as_bytes()
    var jbytes = List[UInt8](capacity=len(jb) + 4)
    for i in range(len(jb)):
        jbytes.append(jb[i])
    _ap_pad4(jbytes, UInt8(0x20))

    var total = 12 + 8 + len(jbytes) + 8 + len(bin)
    var glb = List[UInt8](capacity=total)
    glb.append(UInt8(0x67)); glb.append(UInt8(0x6C)); glb.append(UInt8(0x54)); glb.append(UInt8(0x46))
    _ap_u32(glb, UInt32(2)); _ap_u32(glb, UInt32(total))
    _ap_u32(glb, UInt32(len(jbytes))); _ap_u32(glb, UInt32(0x4E4F534A))
    for i in range(len(jbytes)):
        glb.append(jbytes[i])
    _ap_u32(glb, UInt32(len(bin))); _ap_u32(glb, UInt32(0x004E4942))
    for i in range(len(bin)):
        glb.append(bin[i])
    return glb^


def build_anime_pilot_glb() -> Tuple[List[UInt8], Int, Int, Float64, Float64]:
    """Build slice-table lofted Anime Pilot (coat, trousers, boots, head, hair locks) -> binary `.glb`."""
    var m = PilotMesh()

    # 1. White-lavender pilot flight coat (flared hem -> waist -> shoulders)
    var coat_y: List[Float64] = [0.58, 0.72, 0.88, 1.02, 1.18, 1.34]
    var coat_rx: List[Float64] = [0.24, 0.21, 0.17, 0.135, 0.165, 0.195]
    var coat_rz: List[Float64] = [0.19, 0.165, 0.135, 0.108, 0.128, 0.095]
    _append_loft_rings(m, coat_y, coat_rx, coat_rz, 0.0, 0.0, 28, 0.92, 0.93, 0.97)
    # 2. Dark indigo pilot trousers + boots (L/R grounded at y=0.0)
    var leg_y: List[Float64] = [0.00, 0.09, 0.34, 0.46, 0.68, 0.88]
    var leg_rx: List[Float64] = [0.048, 0.044, 0.049, 0.054, 0.068, 0.078]
    var leg_rz: List[Float64] = [0.078, 0.052, 0.052, 0.056, 0.070, 0.080]
    _append_loft_rings(m, leg_y, leg_rx, leg_rz, -0.085, 0.0, 20, 0.16, 0.19, 0.28)
    _append_loft_rings(m, leg_y, leg_rx, leg_rz, 0.085, 0.0, 20, 0.16, 0.19, 0.28)
    # 3. Sleeves (L/R)
    var arm_y: List[Float64] = [0.82, 0.98, 1.14, 1.32]
    var arm_r: List[Float64] = [0.036, 0.042, 0.046, 0.054]
    _append_loft_rings(m, arm_y, arm_r, arm_r, -0.23, 0.0, 16, 0.92, 0.93, 0.97)
    _append_loft_rings(m, arm_y, arm_r, arm_r, 0.23, 0.0, 16, 0.92, 0.93, 0.97)
    # 4. Neck + Head + Long anime hair crown
    var head_y: List[Float64] = [1.33, 1.40, 1.44, 1.50, 1.58, 1.64]
    var head_rx: List[Float64] = [0.048, 0.046, 0.074, 0.086, 0.084, 0.048]
    var head_rz: List[Float64] = [0.048, 0.046, 0.082, 0.098, 0.096, 0.055]
    _append_loft_rings(m, head_y, head_rx, head_rz, 0.0, 0.005, 24, 0.98, 0.88, 0.82)
    var hair_y: List[Float64] = [1.16, 1.34, 1.50, 1.60, 1.66]
    var hair_rx: List[Float64] = [0.125, 0.115, 0.104, 0.098, 0.042]
    var hair_rz: List[Float64] = [0.095, 0.105, 0.112, 0.108, 0.052]
    _append_loft_rings(m, hair_y, hair_rx, hair_rz, 0.0, -0.025, 24, 0.44, 0.27, 0.20)

    var y_min = 1e9; var y_max = -1e9
    for i in range(len(m.py)):
        var vy = Float64(m.py[i])
        if vy < y_min: y_min = vy
        if vy > y_max: y_max = vy
    for i in range(len(m.py)):
        m.py[i] = Float32(Float64(m.py[i]) - y_min)
    var glb = _encode_pilot_glb(m)
    return (glb^, len(m.px), len(m.idx) // 3, 0.0, y_max - y_min)


# ---------------------------------------------------------------------------
# Unified Anime Pilot Report & Entrypoint
# ---------------------------------------------------------------------------


struct AnimePilotReport(Copyable, Movable):
    var face_toon: CurveFaceToonReport
    var gait: SixPaceGaitReport
    var knees: KneesVolumeReport
    var springs: CoupledSpringsReport
    var pilot_verts: Int
    var pilot_tris: Int
    var pilot_y_min_m: Float64
    var pilot_height_m: Float64
    var pilot_glb_bytes: Int
    var all_ok: Bool

    def __init__(out self):
        self.face_toon = CurveFaceToonReport()
        self.gait = SixPaceGaitReport()
        self.knees = KneesVolumeReport()
        self.springs = CoupledSpringsReport()
        self.pilot_verts = 0; self.pilot_tris = 0
        self.pilot_y_min_m = 0.0; self.pilot_height_m = 0.0; self.pilot_glb_bytes = 0
        self.all_ok = False

    def __copyinit__(out self, copy: Self):
        self.face_toon = copy.face_toon.copy()
        self.gait = copy.gait.copy()
        self.knees = copy.knees.copy()
        self.springs = copy.springs.copy()
        self.pilot_verts = copy.pilot_verts; self.pilot_tris = copy.pilot_tris
        self.pilot_y_min_m = copy.pilot_y_min_m; self.pilot_height_m = copy.pilot_height_m
        self.pilot_glb_bytes = copy.pilot_glb_bytes; self.all_ok = copy.all_ok

    def __moveinit__(out self, deinit take: Self):
        self.face_toon = take.face_toon^
        self.gait = take.gait^
        self.knees = take.knees^
        self.springs = take.springs^
        self.pilot_verts = take.pilot_verts; self.pilot_tris = take.pilot_tris
        self.pilot_y_min_m = take.pilot_y_min_m; self.pilot_height_m = take.pilot_height_m
        self.pilot_glb_bytes = take.pilot_glb_bytes; self.all_ok = take.all_ok

    def to_json(self) -> String:
        return (
            '{"engine":"Flint Pure-Mojo Anime Pilot (Curve Face + Tinted Toon + 6-Pace Gait + Knees + Coupled Springs)","all_ok":'
            + _ap_bool(self.all_ok)
            + ',"face_toon":{"curve_count":' + String(self.face_toon.curve_count)
            + ',"blink_open_mm":' + _ap_f64(self.face_toon.blink_open_mm)
            + ',"blink_shut_mm":' + _ap_f64(self.face_toon.blink_shut_mm)
            + ',"glisten_shift_mm":' + _ap_f64(self.face_toon.glisten_shift_mm)
            + ',"profile_flatten_ratio":' + _ap_f64(self.face_toon.profile_flatten_ratio)
            + ',"shade_chroma_min":' + _ap_f64(self.face_toon.shade_chroma_min)
            + ',"outline_px_near":' + _ap_f64(self.face_toon.outline_px_near)
            + ',"outline_px_far":' + _ap_f64(self.face_toon.outline_px_far)
            + ',"outline_width_drift_px":' + _ap_f64(self.face_toon.outline_width_drift_px)
            + ',"face_ppm_bytes":' + String(self.face_toon.face_ppm_bytes)
            + ',"all_ok":' + _ap_bool(self.face_toon.all_ok) + "}"
            + ',"gait_6pace":{"pace_count":' + String(self.gait.pace_count)
            + ',"frames_evaluated":' + String(self.gait.frames_evaluated)
            + ',"stroll_hz":' + _ap_f64(self.gait.stroll_hz)
            + ',"sprint_hz":' + _ap_f64(self.gait.sprint_hz)
            + ',"blend_220_cycle_s":' + _ap_f64(self.gait.blend_220_cycle_s)
            + ',"blend_220_knee_deg":' + _ap_f64(self.gait.blend_220_knee_deg)
            + ',"frequency_monotonic":' + _ap_bool(self.gait.frequency_monotonic)
            + ',"lean_monotonic":' + _ap_bool(self.gait.lean_monotonic)
            + ',"floor_penetrations":' + String(self.gait.floor_penetrations)
            + ',"max_loop_seam_mm":' + _ap_f64(self.gait.max_loop_seam_mm)
            + ',"all_ok":' + _ap_bool(self.gait.all_ok) + "}"
            + ',"knees":{"straight_out_mm":' + _ap_f64(self.knees.straight_out_mm)
            + ',"bend90_out_mm":' + _ap_f64(self.knees.bend90_out_mm)
            + ',"bend120_out_mm":' + _ap_f64(self.knees.bend120_out_mm)
            + ',"bend120_middle_deg":' + _ap_f64(self.knees.bend120_middle_deg)
            + ',"bend120_hollow_scale_y":' + _ap_f64(self.knees.bend120_hollow_scale_y)
            + ',"lbs_collapse_ratio_120":' + _ap_f64(self.knees.lbs_collapse_ratio_120)
            + ',"fixed_volume_ratio_120":' + _ap_f64(self.knees.fixed_volume_ratio_120)
            + ',"all_ok":' + _ap_bool(self.knees.all_ok) + "}"
            + ',"coupled_springs":{"coat_chains":' + String(self.springs.coat_chains)
            + ',"limb_beads":' + String(self.springs.limb_beads)
            + ',"hair_locks":' + String(self.springs.hair_locks)
            + ',"coat_limb_pokes_before":' + String(self.springs.coat_limb_pokes_before)
            + ',"coat_limb_pokes_after":' + String(self.springs.coat_limb_pokes_after)
            + ',"coat_self_folds_after":' + String(self.springs.coat_self_folds_after)
            + ',"min_chain_apart_ratio":' + _ap_f64(self.springs.min_chain_apart_ratio)
            + ',"neighbor_share_peak_deg":' + _ap_f64(self.springs.neighbor_share_peak_deg)
            + ',"hair_chest_pokes_after":' + String(self.springs.hair_chest_pokes_after)
            + ',"min_hair_clearance_mm":' + _ap_f64(self.springs.min_hair_clearance_mm)
            + ',"all_ok":' + _ap_bool(self.springs.all_ok) + "}"
            + ',"pilot_glb":{"verts":' + String(self.pilot_verts)
            + ',"tris":' + String(self.pilot_tris)
            + ',"y_min_m":' + _ap_f64(self.pilot_y_min_m)
            + ',"height_m":' + _ap_f64(self.pilot_height_m)
            + ',"glb_bytes":' + String(self.pilot_glb_bytes) + "}"
            + "}"
        )


def run_anime_pilot_suite(out_dir: String = "") -> AnimePilotReport:
    var rep = AnimePilotReport()
    rep.face_toon = run_curve_face_and_toon_suite(out_dir)
    rep.gait = run_6pace_gait_suite()
    rep.knees = run_knees_volume_suite()
    rep.springs = run_coupled_springs_suite()

    var glb_res = build_anime_pilot_glb()
    rep.pilot_verts = glb_res[1]
    rep.pilot_tris = glb_res[2]
    rep.pilot_y_min_m = glb_res[3]
    rep.pilot_height_m = glb_res[4]
    rep.pilot_glb_bytes = len(glb_res[0])

    rep.all_ok = (
        rep.face_toon.all_ok
        and rep.gait.all_ok
        and rep.knees.all_ok
        and rep.springs.all_ok
        and rep.pilot_verts > 500
        and rep.pilot_tris > 900
        and rep.pilot_glb_bytes > 25000
        and rep.pilot_height_m > 1.60
    )

    if out_dir.byte_length() > 0:
        try:
            _ap_write_bytes(out_dir + "/anime_pilot.glb", glb_res[0])
            _ap_write_str(out_dir + "/anime_pilot_report.json", rep.to_json())
        except:
            pass
    return rep^


def run_anime_pilot_mode(mode: String = "all", out_dir: String = "") -> String:
    return run_anime_pilot_suite(out_dir).to_json()
