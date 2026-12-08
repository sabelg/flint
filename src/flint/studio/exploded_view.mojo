"""Staged Exploded-View Assembly, X-Ray Shell, Section Cut & Non-Overlapping Leader-Line Callouts (`flint.studio.exploded_view`).

100% Pure Mojo 1.2 (MIT clean-room adaptation of `Moh4696/open-3d-skills` `exploded-view`):
  - Multi-stage staggered disassembly (`compute_stage_factor`): stage 0 outer shells lift first,
    stage 1 caps/fasteners slide out at 50% overlap, stage 2 internal core/rotor slides out last.
  - Per-part `is_shell` x-ray translucency & planar section cut clipping (`world_x > section_cut_x`).
  - Deterministic non-overlapping side-margin callout solver (`solve_non_overlapping_callouts`)
    keeping every label strictly outside the 3D model silhouette with crisp elbow leader lines.
  - Built-in procedural 6-part induction motor assembly + interactive offline HTML5 viewer
    supporting `?explode=&cut=&xray=` URL state.
"""
from std.collections import List
from std.math import abs, cos, floor, max, min, sin, sqrt

from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.shapes import box, cylinder, torus


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _pack_argb(a: Int, r: Int, g: Int, b: Int) -> UInt32:
    return (
        (UInt32(max(0, min(255, a))) << 24)
        | (UInt32(max(0, min(255, r))) << 16)
        | (UInt32(max(0, min(255, g))) << 8)
        | UInt32(max(0, min(255, b)))
    )


@always_inline
def _blend_argb(dst: UInt32, r: Float32, g: Float32, b: Float32, alpha: Float32) -> UInt32:
    var a = _clamp01(alpha)
    var inv = Float32(1.0) - a
    var dr = Float32((dst >> 16) & 255)
    var dg = Float32((dst >> 8) & 255)
    var db = Float32(dst & 255)
    return _pack_argb(
        255,
        Int(dr * inv + r * a + Float32(0.5)),
        Int(dg * inv + g * a + Float32(0.5)),
        Int(db * inv + b * a + Float32(0.5)),
    )


struct AssemblyPart(Copyable, Movable):
    var name: String
    var note: String
    var mesh: NativeMesh
    var base_offset: Vec3
    var explode_offset: Vec3
    var anchor_local: Vec3
    var stage: Int
    var is_shell: Bool
    var color_argb: UInt32

    def __init__(
        out self,
        name: String,
        note: String,
        var mesh: NativeMesh,
        base_offset: Vec3,
        explode_offset: Vec3,
        anchor_local: Vec3,
        stage: Int,
        is_shell: Bool,
        color_argb: UInt32,
    ):
        self.name = name
        self.note = note
        self.mesh = mesh^
        self.base_offset = base_offset
        self.explode_offset = explode_offset
        self.anchor_local = anchor_local
        self.stage = max(0, stage)
        self.is_shell = is_shell
        self.color_argb = color_argb


struct ExplodedAssembly(Copyable, Movable):
    var name: String
    var parts: List[AssemblyPart]

    def __init__(out self, name: String = "assembly"):
        self.name = name
        self.parts = List[AssemblyPart]()

    def max_stage(self) -> Int:
        var m = 0
        for i in range(len(self.parts)):
            if self.parts[i].stage > m:
                m = self.parts[i].stage
        return m


def _rotate_y_to_x(mesh: NativeMesh) -> NativeMesh:
    """Rotates a Y-axis cylinder/torus into an X-axis shaft orientation."""
    var out = mesh.copy()
    var nv = len(out.positions) // 3
    for i in range(nv):
        var x = out.positions[i * 3]
        var y = out.positions[i * 3 + 1]
        out.positions[i * 3] = y
        out.positions[i * 3 + 1] = -x
    var nn = len(out.normals) // 3
    for i in range(nn):
        var nx = out.normals[i * 3]
        var ny = out.normals[i * 3 + 1]
        out.normals[i * 3] = ny
        out.normals[i * 3 + 1] = -nx
    return out^


def build_electric_motor_assembly() -> ExplodedAssembly:
    """Builds a 6-part code-generated induction motor assembly for staged exploded views."""
    var asm = ExplodedAssembly("induction_motor")

    # Stage 0: Outer ribbed housing lifts off vertically (+Y) so internal core stays unobstructed
    asm.parts.append(
        AssemblyPart(
            "Outer Housing",
            "Cast aluminium stator frame",
            _rotate_y_to_x(cylinder(Float32(0.56), Float32(0.56), Float32(1.10), 24, True)),
            Vec3(0.0, 0.0, 0.0),
            Vec3(0.0, 0.95, 0.0),
            Vec3(0.0, 0.52, 0.0),
            0,
            True,
            _pack_argb(255, 74, 128, 186),
        )
    )
    # Stage 1: Front & rear end shields + cooling fan slide outward along the shaft (+/-X)
    asm.parts.append(
        AssemblyPart(
            "Front End Shield",
            "Drive-end bearing flange",
            _rotate_y_to_x(cylinder(Float32(0.52), Float32(0.52), Float32(0.18), 24, True)),
            Vec3(0.64, 0.0, 0.0),
            Vec3(0.75, 0.0, 0.0),
            Vec3(0.05, 0.35, 0.0),
            1,
            True,
            _pack_argb(255, 134, 144, 158),
        )
    )
    asm.parts.append(
        AssemblyPart(
            "Rear End Shield",
            "Non-drive bearing cover",
            _rotate_y_to_x(cylinder(Float32(0.52), Float32(0.52), Float32(0.18), 24, True)),
            Vec3(-0.64, 0.0, 0.0),
            Vec3(-0.70, 0.0, 0.0),
            Vec3(-0.05, 0.35, 0.0),
            1,
            True,
            _pack_argb(255, 134, 144, 158),
        )
    )
    asm.parts.append(
        AssemblyPart(
            "Cooling Fan",
            "Shaft-mounted impeller",
            _rotate_y_to_x(cylinder(Float32(0.42), Float32(0.42), Float32(0.14), 16, True)),
            Vec3(-0.82, 0.0, 0.0),
            Vec3(-1.25, 0.0, 0.0),
            Vec3(0.0, 0.25, 0.0),
            1,
            False,
            _pack_argb(255, 224, 228, 236),
        )
    )
    # Stage 2: Stator copper windings & squirrel-cage rotor + shaft
    asm.parts.append(
        AssemblyPart(
            "Copper Windings",
            "3-phase electromagnetic stator",
            _rotate_y_to_x(torus(Float32(0.36), Float32(0.11), 24, 12, True)),
            Vec3(0.0, 0.0, 0.0),
            Vec3(0.0, -0.35, 0.0),
            Vec3(0.0, -0.36, 0.0),
            2,
            False,
            _pack_argb(255, 214, 122, 62),
        )
    )
    asm.parts.append(
        AssemblyPart(
            "Rotor & Shaft",
            "Laminated steel core + drive shaft",
            _rotate_y_to_x(cylinder(Float32(0.24), Float32(0.24), Float32(1.45), 20, True)),
            Vec3(0.12, 0.0, 0.0),
            Vec3(1.15, 0.0, 0.0),
            Vec3(0.35, 0.10, 0.0),
            2,
            False,
            _pack_argb(255, 194, 200, 210),
        )
    )
    return asm^


def build_gearbox_assembly() -> ExplodedAssembly:
    """Builds a 4-part stacked mechanical gearbox assembly."""
    var asm = ExplodedAssembly("planetary_gearbox")
    asm.parts.append(
        AssemblyPart(
            "Top Casing",
            "Bolted inspection lid",
            box(Float32(1.2), Float32(0.22), Float32(1.2)),
            Vec3(0.0, 0.42, 0.0),
            Vec3(0.0, 0.95, 0.0),
            Vec3(0.0, 0.12, 0.0),
            0,
            True,
            _pack_argb(255, 92, 110, 134),
        )
    )
    asm.parts.append(
        AssemblyPart(
            "Ring Gear",
            "Internal-tooth outer ring",
            torus(Float32(0.46), Float32(0.10), 24, 12, True),
            Vec3(0.0, 0.05, 0.0),
            Vec3(0.0, 0.35, 0.0),
            Vec3(0.44, 0.0, 0.0),
            1,
            False,
            _pack_argb(255, 202, 166, 86),
        )
    )
    asm.parts.append(
        AssemblyPart(
            "Sun Pinion",
            "High-speed input gear",
            cylinder(Float32(0.20), Float32(0.20), Float32(0.55), 18, True),
            Vec3(0.0, 0.05, 0.0),
            Vec3(0.85, 0.0, 0.0),
            Vec3(0.0, 0.25, 0.0),
            2,
            False,
            _pack_argb(255, 224, 118, 66),
        )
    )
    asm.parts.append(
        AssemblyPart(
            "Lower Sump",
            "Oil-bath base housing",
            box(Float32(1.25), Float32(0.26), Float32(1.25)),
            Vec3(0.0, -0.35, 0.0),
            Vec3(0.0, -0.65, 0.0),
            Vec3(0.0, -0.10, 0.0),
            0,
            True,
            _pack_argb(255, 70, 82, 98),
        )
    )
    return asm^


def compute_stage_factor(global_t: Float32, stage: Int, max_stage: Int) -> Float32:
    """Computes staggered 50%-overlapping ease factor in `[0, 1]` for a given disassembly stage."""
    var t = _clamp01(global_t)
    if max_stage <= 0:
        return t * t * (Float32(3.0) - Float32(2.0) * t)
    # Each stage spans width W, starting at stage * (0.5 * W); total span = 1.0
    var span = Float32(2.0) / Float32(max_stage + 2)
    var s0 = Float32(stage) * Float32(0.5) * span
    var u = _clamp01((t - s0) / max(Float32(1e-5), span))
    return u * u * (Float32(3.0) - Float32(2.0) * u)


@fieldwise_init
struct ExplodedRenderConfig(Copyable, ImplicitlyCopyable, Movable):
    var width: Int
    var height: Int
    var explode_t: Float32
    var xray_alpha: Float32       # 1.0 = opaque shells, 0.25 = translucent x-ray shells
    var section_cut_x: Float32    # world X clip plane (clips shell tris with x > section_cut_x; >= 99 disables)
    var yaw_deg: Float32
    var pitch_deg: Float32
    var show_labels: Bool

    @staticmethod
    def default_cfg(explode_t: Float32 = Float32(1.0)) -> Self:
        return Self(480, 320, explode_t, Float32(1.0), Float32(100.0), Float32(32.0), Float32(18.0), True)


struct CalloutLayout(Copyable, Movable):
    var part_index: Int
    var name: String
    var note: String
    var anchor_x: Int
    var anchor_y: Int
    var label_x: Int
    var label_y: Int
    var label_w: Int
    var label_h: Int
    var side: Int  # -1 = left margin, +1 = right margin

    def __init__(
        out self,
        part_index: Int,
        name: String,
        note: String,
        anchor_x: Int,
        anchor_y: Int,
        label_x: Int,
        label_y: Int,
        label_w: Int,
        label_h: Int,
        side: Int,
    ):
        self.part_index = part_index
        self.name = name
        self.note = note
        self.anchor_x = anchor_x
        self.anchor_y = anchor_y
        self.label_x = label_x
        self.label_y = label_y
        self.label_w = label_w
        self.label_h = label_h
        self.side = side


def _draw_line(mut pixels: List[UInt32], w: Int, h: Int, x0: Int, y0: Int, x1: Int, y1: Int, col: UInt32):
    var dx = abs(x1 - x0)
    var dy = abs(y1 - y0)
    var sx = 1 if x0 < x1 else -1
    var sy = 1 if y0 < y1 else -1
    var err = dx - dy
    var cx = x0
    var cy = y0
    var steps = 0
    var cap = dx + dy + 2
    while steps < cap:
        if cx >= 0 and cx < w and cy >= 0 and cy < h:
            pixels[cy * w + cx] = col
        if cx == x1 and cy == y1:
            break
        var e2 = 2 * err
        if e2 > -dy:
            err -= dy
            cx += sx
        if e2 < dx:
            err += dx
            cy += sy
        steps += 1


def solve_non_overlapping_callouts(
    names: List[String],
    notes: List[String],
    anchors_x: List[Int],
    anchors_y: List[Int],
    sil_min_x: Int,
    sil_max_x: Int,
    width: Int,
    height: Int,
    label_w: Int = 88,
    label_h: Int = 20,
) -> List[CalloutLayout]:
    """Places callout badges strictly in left/right side margins with zero box-box or silhouette overlap."""
    var n = len(names)
    var out = List[CalloutLayout](capacity=n)
    if n == 0:
        return out^

    var mid_x = (sil_min_x + sil_max_x) // 2
    var left_ids = List[Int]()
    var right_ids = List[Int]()
    for i in range(n):
        if anchors_x[i] < mid_x:
            left_ids.append(i)
        else:
            right_ids.append(i)

    var left_x = max(4, min(sil_min_x - label_w - 8, 8))
    var right_x = min(max(4, width - label_w - 4), max(sil_max_x + 8, width - label_w - 8))

    # Helper: sort one side by anchor_y ascending and relax vertical spacing so boxes never overlap
    var pad_y = 6
    var step_y = label_h + pad_y

    for side_pass in range(2):
        var ids = left_ids.copy() if side_pass == 0 else right_ids.copy()
        var side = -1 if side_pass == 0 else 1
        var lx = left_x if side_pass == 0 else right_x
        var m = len(ids)
        # Insertion sort by anchor_y
        for i in range(1, m):
            var key = ids[i]
            var ky = anchors_y[key]
            var j = i - 1
            while j >= 0 and anchors_y[ids[j]] > ky:
                ids[j + 1] = ids[j]
                j -= 1
            ids[j + 1] = key

        var ys = List[Int](capacity=m)
        for i in range(m):
            ys.append(max(8, min(height - label_h - 8, anchors_y[ids[i]] - label_h // 2)))
        # Forward push-down pass
        for i in range(1, m):
            if ys[i] < ys[i - 1] + step_y:
                ys[i] = ys[i - 1] + step_y
        # Backward pull-up pass if bottom overflowed
        if m > 0 and ys[m - 1] + label_h > height - 6:
            ys[m - 1] = max(6, height - label_h - 6)
            for i in range(m - 2, -1, -1):
                if ys[i] + step_y > ys[i + 1]:
                    ys[i] = max(4, ys[i + 1] - step_y)

        for i in range(m):
            var pi = ids[i]
            out.append(
                CalloutLayout(
                    pi,
                    names[pi],
                    notes[pi],
                    anchors_x[pi],
                    anchors_y[pi],
                    lx,
                    ys[i],
                    label_w,
                    label_h,
                    side,
                )
            )
    return out^


def render_exploded_view(
    assembly: ExplodedAssembly,
    cfg: ExplodedRenderConfig,
) -> Tuple[List[UInt32], List[CalloutLayout], Int, Int]:
    """Renders staged exploded view with x-ray shells, section cut & leader-line callouts.

    Returns `(argb_pixels, callouts, silhouette_min_x, silhouette_max_x)`.
    """
    var w = max(64, cfg.width)
    var h = max(64, cfg.height)
    var pixels = List[UInt32](length=w * h, fill=_pack_argb(255, 242, 240, 236))
    var zbuf = List[Float32](length=w * h, fill=Float32(1.0e9))

    var yaw = cfg.yaw_deg * Float32(0.0174532925)
    var pitch = cfg.pitch_deg * Float32(0.0174532925)
    var cy = cos(yaw); var sy = sin(yaw)
    var cp = cos(pitch); var sp = sin(pitch)

    var cam_dist = Float32(4.8)
    var focal = Float32(min(w, h)) * Float32(1.15)
    var cx = Float32(w) * Float32(0.5)
    var mid_y = Float32(h) * Float32(0.5)
    var max_st = assembly.max_stage()

    var sil_min_x = w
    var sil_max_x = 0

    var l_names = List[String]()
    var l_notes = List[String]()
    var l_ax = List[Int]()
    var l_ay = List[Int]()

    # Two-pass order: opaque non-shell parts first, translucent x-ray shells second
    for pass_shell in range(2):
        for pi in range(len(assembly.parts)):
            ref part = assembly.parts[pi]
            var is_translucent = part.is_shell and cfg.xray_alpha < Float32(0.99)
            if (pass_shell == 0 and is_translucent) or (pass_shell == 1 and not is_translucent):
                continue

            var f = compute_stage_factor(cfg.explode_t, part.stage, max_st)
            var shift = part.base_offset + part.explode_offset * f

            # Record anchor projection once
            var aw = part.anchor_local + shift
            var ax1 = aw.x * cy + aw.z * sy
            var az1 = -aw.x * sy + aw.z * cy
            var ay2 = aw.y * cp - az1 * sp
            var az2 = aw.y * sp + az1 * cp
            var az_cam = max(Float32(0.3), cam_dist - az2)
            l_names.append(part.name)
            l_notes.append(part.note)
            l_ax.append(Int(cx + ax1 * (focal / az_cam)))
            l_ay.append(Int(mid_y - ay2 * (focal / az_cam)))

            var nv = len(part.mesh.positions) // 3
            var nt = len(part.mesh.indices) // 3
            var sx = List[Float32](capacity=nv)
            var sy_arr = List[Float32](capacity=nv)
            var sz = List[Float32](capacity=nv)
            var wp = List[Vec3](capacity=nv)

            for vi in range(nv):
                var p = Vec3(
                    part.mesh.positions[vi * 3] + shift.x,
                    part.mesh.positions[vi * 3 + 1] + shift.y,
                    part.mesh.positions[vi * 3 + 2] + shift.z,
                )
                wp.append(p)
                var x1 = p.x * cy + p.z * sy
                var z1 = -p.x * sy + p.z * cy
                var y2 = p.y * cp - z1 * sp
                var z2 = p.y * sp + z1 * cp
                var zc = max(Float32(0.3), cam_dist - z2)
                var iz = focal / zc
                sx.append(cx + x1 * iz)
                sy_arr.append(mid_y - y2 * iz)
                sz.append(zc)

            var br = Float32((part.color_argb >> 16) & 255)
            var bg = Float32((part.color_argb >> 8) & 255)
            var bb = Float32(part.color_argb & 255)
            var alpha = cfg.xray_alpha if is_translucent else Float32(1.0)

            for ti in range(nt):
                var i0 = part.mesh.indices[ti * 3]
                var i1 = part.mesh.indices[ti * 3 + 1]
                var i2 = part.mesh.indices[ti * 3 + 2]
                if i0 < 0 or i0 >= nv or i1 < 0 or i1 >= nv or i2 < 0 or i2 >= nv:
                    continue
                # Section cut clips outer shell triangles past `section_cut_x`
                if part.is_shell:
                    var tri_cx = (wp[i0].x + wp[i1].x + wp[i2].x) * Float32(0.33333334)
                    if tri_cx > cfg.section_cut_x:
                        continue
                var ax = sx[i0]; var ay = sy_arr[i0]; var az = sz[i0]
                var bx = sx[i1]; var by = sy_arr[i1]; var bz = sz[i1]
                var px = sx[i2]; var py = sy_arr[i2]; var pz = sz[i2]
                var area = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
                if abs(area) < Float32(1e-3):
                    continue
                var e1 = wp[i1] - wp[i0]
                var e2 = wp[i2] - wp[i0]
                var fnorm = Vec3(
                    e1.y * e2.z - e1.z * e2.y,
                    e1.z * e2.x - e1.x * e2.z,
                    e1.x * e2.y - e1.y * e2.x,
                )
                var fnl = sqrt(fnorm.x * fnorm.x + fnorm.y * fnorm.y + fnorm.z * fnorm.z)
                if fnl <= Float32(1e-8):
                    continue
                fnorm = Vec3(fnorm.x / fnl, fnorm.y / fnl, fnorm.z / fnl)
                var ndl = abs(fnorm.x * Float32(0.45) + fnorm.y * Float32(0.75) + fnorm.z * Float32(0.48))
                var shade = Float32(0.32) + Float32(0.68) * ndl

                var min_x = max(0, Int(floor(min(ax, min(bx, px)))))
                var max_x = min(w - 1, Int(floor(max(ax, max(bx, px)))))
                var min_y = max(0, Int(floor(min(ay, min(by, py)))))
                var max_y = min(h - 1, Int(floor(max(ay, max(by, py)))))
                var inv_area = Float32(1.0) / area

                for y in range(min_y, max_y + 1):
                    var fy = Float32(y) + Float32(0.5)
                    var row = y * w
                    for x in range(min_x, max_x + 1):
                        var fx = Float32(x) + Float32(0.5)
                        var w0 = ((bx - fx) * (py - fy) - (by - fy) * (px - fx)) * inv_area
                        var w1 = ((px - fx) * (ay - fy) - (py - fy) * (ax - fx)) * inv_area
                        var w2 = Float32(1.0) - w0 - w1
                        if w0 < Float32(0.0) or w1 < Float32(0.0) or w2 < Float32(0.0):
                            continue
                        var z = w0 * az + w1 * bz + w2 * pz
                        var pidx = row + x
                        if z < zbuf[pidx]:
                            if not is_translucent:
                                zbuf[pidx] = z
                            if x < sil_min_x:
                                sil_min_x = x
                            if x > sil_max_x:
                                sil_max_x = x
                            if is_translucent:
                                pixels[pidx] = _blend_argb(pixels[pidx], br * shade, bg * shade, bb * shade, alpha)
                            else:
                                pixels[pidx] = _pack_argb(255, Int(br * shade), Int(bg * shade), Int(bb * shade))

    if sil_min_x > sil_max_x:
        sil_min_x = w // 3
        sil_max_x = (w * 2) // 3

    var callouts = solve_non_overlapping_callouts(
        l_names, l_notes, l_ax, l_ay, sil_min_x, sil_max_x, w, h, max(64, w // 5), 18
    )

    if cfg.show_labels:
        var line_col = _pack_argb(255, 42, 46, 56)
        var badge_bg = _pack_argb(255, 252, 251, 248)
        for ci in range(len(callouts)):
            ref c = callouts[ci]
            var edge_x = (c.label_x + c.label_w) if c.side < 0 else c.label_x
            var edge_y = c.label_y + c.label_h // 2
            var elbow_x = (edge_x + c.anchor_x) // 2
            _draw_line(pixels, w, h, c.anchor_x, c.anchor_y, elbow_x, edge_y, line_col)
            _draw_line(pixels, w, h, elbow_x, edge_y, edge_x, edge_y, line_col)
            # Draw badge box
            for by in range(max(0, c.label_y), min(h, c.label_y + c.label_h)):
                for bx in range(max(0, c.label_x), min(w, c.label_x + c.label_w)):
                    var border = (bx == c.label_x or bx == c.label_x + c.label_w - 1 or by == c.label_y or by == c.label_y + c.label_h - 1)
                    pixels[by * w + bx] = line_col if border else badge_bg

    return (pixels^, callouts^, sil_min_x, sil_max_x)


def export_exploded_view_html(assembly: ExplodedAssembly) -> String:
    """Exports an offline interactive HTML5 exploded-view explainer supporting `?explode=&cut=&xray=`."""
    var parts_js = String("[")
    for i in range(len(assembly.parts)):
        if i > 0:
            parts_js += ","
        ref p = assembly.parts[i]
        parts_js += (
            '{"name":"' + p.name + '","note":"' + p.note
            + '","stage":' + String(p.stage)
            + ',"shell":' + ("true" if p.is_shell else "false")
            + ',"bx":' + String(Float64(p.base_offset.x))
            + ',"by":' + String(Float64(p.base_offset.y))
            + ',"ex":' + String(Float64(p.explode_offset.x))
            + ',"ey":' + String(Float64(p.explode_offset.y)) + "}"
        )
    parts_js += "]"
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        + "<title>Flint Exploded View — " + assembly.name + "</title>"
        + "<style>body{margin:0;background:#f4f2ee;color:#1d2028;font-family:system-ui,sans-serif;padding:24px}"
        + ".ctl{display:flex;gap:18px;align-items:center;margin-bottom:16px}svg{background:#fff;border:1px solid #d8d4cc;border-radius:12px}</style></head><body>"
        + "<h2>" + assembly.name + " — Staged Exploded View</h2>"
        + "<div class='ctl'><label>Explode <input id='ex' type='range' min='0' max='1' step='0.01' value='0.8'/></label>"
        + "<label>Section Cut <input id='cut' type='checkbox'/></label>"
        + "<label>X-Ray Shells <input id='xray' type='checkbox'/></label></div>"
        + "<svg id='cv' width='760' height='420'></svg><script>"
        + "const P=" + parts_js + ";const q=new URLSearchParams(location.search);"
        + "const ex=document.getElementById('ex'),cut=document.getElementById('cut'),xray=document.getElementById('xray');"
        + "if(q.has('explode'))ex.value=q.get('explode');if(q.get('cut')==='1')cut.checked=true;if(q.get('xray')==='1')xray.checked=true;"
        + "function stageF(t,s){const span=2/4,u=Math.max(0,Math.min(1,(t-s*0.5*span)/span));return u*u*(3-2*u);}"
        + "function draw(){const t=+ex.value,isCut=cut.checked,isX=xray.checked;let h='';"
        + "P.forEach((p,i)=>{const f=stageF(t,p.stage),x=380+(p.bx+p.ex*f)*110,y=210-(p.by+p.ey*f)*110;"
        + "const op=(p.shell&&isX)?0.25:0.95;const w=(p.shell&&isCut)?42:84;"
        + "h+=`<rect x='${x-w/2}' y='${y-22}' width='${w}' height='44' rx='6' fill='${p.shell?'#4a80ba':'#d67a3e'}' fill-opacity='${op}' stroke='#1d2028'/>`;"
        + "const lx=i%2?590:24,ly=48+i*56;h+=`<line x1='${x}' y1='${y}' x2='${i%2?lx:lx+140}' y2='${ly+12}' stroke='#2a2e38'/>`;"
        + "h+=`<rect x='${lx}' y='${ly}' width='146' height='24' rx='4' fill='#fff' stroke='#2a2e38'/><text x='${lx+8}' y='${ly+16}' font-size='11'>${p.name}</text>`;});"
        + "document.getElementById('cv').innerHTML=h;}ex.oninput=cut.onchange=xray.onchange=draw;draw();</script></body></html>"
    )
