"""Flint Parametric Sheet Metal Engine — K-Factor Bend Math, Continuous Fold 3D Watertight Builder & Flat Pattern DXF (`flint.procedural.sheet_metal`).

100% Pure Mojo 1.3 (zero external dependencies):
  1. Exact ANSI/DIN bend allowance (`BA`), outside setback (`OSSB`), and bend deduction (`BD`).
  2. Parametric `SheetMetalPart` with base flange, up/down edge flanges (`30°..135°`), automatic
     corner bend relief cutouts, and base/flange circular through-holes.
  3. Continuous fold-state 3D watertight builder (`build_sheet_metal_3d_v6`, `fold_t ∈ [0.0, 1.0]`)
     conserving neutral-axis arc length `L_neutral = BA` at every fold angle with verified
     `open_edges == 0`, `non_manifold == 0`, exact neutral-axis area, and closed 3D volume.
  4. Exact 2D flat pattern unfold (`unfold_sheet_metal_flat_v6`) mapping flange holes via `BA`
     and CNC ASCII DXF export (`export_flat_pattern_dxf`) with `CUT_OUTER`, `CUT_HOLES`, and
     `BEND_LINES` layers (`LINE`, `CIRCLE`, `TEXT` bend callouts).
"""

from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt, tan
from flint.procedural.brep import Vec3d
from flint.procedural.dxf import DxfDocument, export_dxf
from flint.procedural.earcut_gpu import earcut_2d
from flint.procedural.geom_kernel import Vec2d

comptime SM_PI: Float64 = 3.14159265358979323846
comptime SM_TAU: Float64 = 6.28318530717958647692
comptime SM_DEG2RAD: Float64 = 0.01745329251994329577
comptime SM_HOLE_SEGS: Int = 24

comptime EDGE_POS_Y: Int = 0
comptime EDGE_NEG_Y: Int = 1
comptime EDGE_POS_X: Int = 2
comptime EDGE_NEG_X: Int = 3


# ============================================================================
# 1. Sheet Metal Specification & Exact ANSI/DIN Bend Math
# ============================================================================

struct SheetMetalSpec(Copyable, ImplicitlyCopyable, Movable):
    """Material & tooling specification for parametric sheet metal parts."""
    var thickness_mm: Float64
    var bend_radius_mm: Float64
    var k_factor: Float64
    var relief_width_mm: Float64
    var relief_depth_mm: Float64

    def __init__(
        out self,
        thickness_mm: Float64,
        bend_radius_mm: Float64,
        k_factor: Float64 = 0.42,
        relief_width_mm: Float64 = 3.0,
        relief_depth_mm: Float64 = 2.0,
    ):
        self.thickness_mm = thickness_mm
        self.bend_radius_mm = bend_radius_mm
        self.k_factor = k_factor
        self.relief_width_mm = relief_width_mm
        self.relief_depth_mm = relief_depth_mm


def bend_allowance_mm(
    angle_deg: Float64,
    bend_radius_mm: Float64,
    thickness_mm: Float64,
    k_factor: Float64,
) -> Float64:
    """Exact ANSI/DIN Bend Allowance: `BA = theta_rad * (R_in + K * t)`."""
    var theta = abs(angle_deg) * SM_DEG2RAD
    return theta * (bend_radius_mm + k_factor * thickness_mm)


def outside_setback_mm(
    angle_deg: Float64,
    bend_radius_mm: Float64,
    thickness_mm: Float64,
) -> Float64:
    """Exact Outside Setback: `OSSB = (R_in + t) * tan(theta_rad / 2)`."""
    var theta = abs(angle_deg) * SM_DEG2RAD
    return (bend_radius_mm + thickness_mm) * tan(0.5 * theta)


def bend_deduction_mm(
    angle_deg: Float64,
    bend_radius_mm: Float64,
    thickness_mm: Float64,
    k_factor: Float64,
) -> Float64:
    """Exact ANSI/DIN Bend Deduction: `BD = 2 * (R_in + t) * tan(theta_rad / 2) - BA`."""
    var ossb = outside_setback_mm(angle_deg, bend_radius_mm, thickness_mm)
    var ba = bend_allowance_mm(angle_deg, bend_radius_mm, thickness_mm, k_factor)
    return 2.0 * ossb - ba


# ============================================================================
# 2. Parametric Sheet Metal Part Model
# ============================================================================

struct SheetFlange(Copyable, ImplicitlyCopyable, Movable):
    """Base flange (`edge_idx == -1`) or bent edge flange (`edge_idx in 0..3`)."""
    var edge_idx: Int
    var length_mm: Float64
    var bend_angle_deg: Float64
    var inset_mm: Float64

    def __init__(
        out self,
        edge_idx: Int,
        length_mm: Float64,
        bend_angle_deg: Float64 = 90.0,
        inset_mm: Float64 = 0.0,
    ):
        self.edge_idx = edge_idx
        self.length_mm = length_mm
        self.bend_angle_deg = bend_angle_deg
        self.inset_mm = inset_mm


@fieldwise_init
struct SheetHole(Copyable, ImplicitlyCopyable, Movable):
    """Circular through-hole placed on base (`flange_idx == 0`) or an edge flange (`flange_idx >= 1`)."""
    var flange_idx: Int
    var local_u_mm: Float64
    var local_v_mm: Float64
    var radius_mm: Float64


struct SheetMetalPart(Copyable, Movable):
    """Parametric sheet metal part holding base plate, edge flanges, and through-holes."""
    var spec: SheetMetalSpec
    var base_width_mm: Float64
    var base_depth_mm: Float64
    var has_base: Bool
    var flanges: List[SheetFlange]
    var holes: List[SheetHole]

    def __init__(out self, spec: SheetMetalSpec):
        self.spec = spec
        self.base_width_mm = 0.0
        self.base_depth_mm = 0.0
        self.has_base = False
        self.flanges = List[SheetFlange]()
        self.holes = List[SheetHole]()

    def __init__(out self, *, copy: Self):
        self.spec = copy.spec
        self.base_width_mm = copy.base_width_mm
        self.base_depth_mm = copy.base_depth_mm
        self.has_base = copy.has_base
        self.flanges = copy.flanges.copy()
        self.holes = copy.holes.copy()

    def add_base_flange(mut self, width_mm: Float64, depth_mm: Float64) -> Int:
        """Define the rectangular base plate centered in XY (`flange_idx = 0`)."""
        self.base_width_mm = width_mm
        self.base_depth_mm = depth_mm
        self.has_base = True
        if len(self.flanges) == 0:
            self.flanges.append(SheetFlange(-1, depth_mm, 0.0, 0.0))
        else:
            self.flanges[0] = SheetFlange(-1, depth_mm, 0.0, 0.0)
        return 0

    def add_edge_flange(
        mut self,
        edge_idx: Int,
        length_mm: Float64,
        bend_angle_deg: Float64,
        inset_mm: Float64 = 0.0,
    ) -> Int:
        """Add an edge flange on `edge_idx in 0..3` (`0=+Y, 1=-Y, 2=+X, 3=-X`, `+angle` UP / `-angle` DOWN)."""
        if len(self.flanges) == 0:
            self.flanges.append(SheetFlange(-1, self.base_depth_mm, 0.0, 0.0))
        var idx = len(self.flanges)
        self.flanges.append(SheetFlange(edge_idx, length_mm, bend_angle_deg, inset_mm))
        return idx

    def add_hole(
        mut self,
        flange_idx: Int,
        local_u_mm: Float64,
        local_v_mm: Float64,
        radius_mm: Float64,
    ):
        """Add a circular through-hole on base (`flange_idx == 0`) or edge flange (`flange_idx >= 1`)."""
        self.holes.append(SheetHole(flange_idx, local_u_mm, local_v_mm, radius_mm))


# ============================================================================
# 3. Output Results (3D Folded Watertight Mesh & 2D Flat Pattern)
# ============================================================================

struct SheetMetal3DResult(Copyable, Movable):
    """Verified watertight 3D mesh and physical metrics at a continuous fold state `fold_t`."""
    var verts: List[Vec3d]
    var tris: List[Tuple[Int, Int, Int]]
    var fold_t: Float64
    var unique_edges: Int
    var open_edges: Int
    var non_manifold: Int
    var is_watertight: Bool
    var neutral_area_mm2: Float64
    var surface_area_mm2: Float64
    var volume_mm3: Float64
    var aabb_min: Vec3d
    var aabb_max: Vec3d

    def __init__(out self):
        self.verts = List[Vec3d]()
        self.tris = List[Tuple[Int, Int, Int]]()
        self.fold_t = 1.0
        self.unique_edges = 0
        self.open_edges = 0
        self.non_manifold = 0
        self.is_watertight = False
        self.neutral_area_mm2 = 0.0
        self.surface_area_mm2 = 0.0
        self.volume_mm3 = 0.0
        self.aabb_min = Vec3d(0.0, 0.0, 0.0)
        self.aabb_max = Vec3d(0.0, 0.0, 0.0)

    def __init__(out self, *, copy: Self):
        self.verts = copy.verts.copy()
        self.tris = copy.tris.copy()
        self.fold_t = copy.fold_t
        self.unique_edges = copy.unique_edges
        self.open_edges = copy.open_edges
        self.non_manifold = copy.non_manifold
        self.is_watertight = copy.is_watertight
        self.neutral_area_mm2 = copy.neutral_area_mm2
        self.surface_area_mm2 = copy.surface_area_mm2
        self.volume_mm3 = copy.volume_mm3
        self.aabb_min = copy.aabb_min
        self.aabb_max = copy.aabb_max


struct BendLine2D(Copyable, Movable):
    """2D flat-pattern bend centerline with CNC callout parameters."""
    var p0: Vec2d
    var p1: Vec2d
    var angle_deg: Float64
    var direction: String
    var inner_radius_mm: Float64
    var k_factor: Float64
    var bend_allowance_mm: Float64
    var bend_deduction_mm: Float64

    def __init__(
        out self,
        p0: Vec2d,
        p1: Vec2d,
        angle_deg: Float64,
        direction: String,
        inner_radius_mm: Float64,
        k_factor: Float64,
        bend_allowance_mm: Float64,
        bend_deduction_mm: Float64,
    ):
        self.p0 = p0
        self.p1 = p1
        self.angle_deg = angle_deg
        self.direction = direction
        self.inner_radius_mm = inner_radius_mm
        self.k_factor = k_factor
        self.bend_allowance_mm = bend_allowance_mm
        self.bend_deduction_mm = bend_deduction_mm

    def __init__(out self, *, copy: Self):
        self.p0 = copy.p0
        self.p1 = copy.p1
        self.angle_deg = copy.angle_deg
        self.direction = copy.direction
        self.inner_radius_mm = copy.inner_radius_mm
        self.k_factor = copy.k_factor
        self.bend_allowance_mm = copy.bend_allowance_mm
        self.bend_deduction_mm = copy.bend_deduction_mm


@fieldwise_init
struct HoleCircle2D(Copyable, ImplicitlyCopyable, Movable):
    """Unfolded 2D circular cutout in flat-pattern coordinates."""
    var center: Vec2d
    var radius_mm: Float64
    var source_flange_idx: Int


struct FlatPattern2D(Copyable, Movable):
    """Exact unfolded 2D CNC flat pattern (outer contour, holes, bend lines, bounding box)."""
    var outer_contour: List[Vec2d]
    var holes: List[HoleCircle2D]
    var bend_lines: List[BendLine2D]
    var min_x: Float64
    var max_x: Float64
    var min_y: Float64
    var max_y: Float64
    var flat_width_mm: Float64
    var flat_height_mm: Float64
    var total_area_mm2: Float64

    def __init__(out self):
        self.outer_contour = List[Vec2d]()
        self.holes = List[HoleCircle2D]()
        self.bend_lines = List[BendLine2D]()
        self.min_x = 0.0
        self.max_x = 0.0
        self.min_y = 0.0
        self.max_y = 0.0
        self.flat_width_mm = 0.0
        self.flat_height_mm = 0.0
        self.total_area_mm2 = 0.0

    def __init__(out self, *, copy: Self):
        self.outer_contour = copy.outer_contour.copy()
        self.holes = copy.holes.copy()
        self.bend_lines = copy.bend_lines.copy()
        self.min_x = copy.min_x
        self.max_x = copy.max_x
        self.min_y = copy.min_y
        self.max_y = copy.max_y
        self.flat_width_mm = copy.flat_width_mm
        self.flat_height_mm = copy.flat_height_mm
        self.total_area_mm2 = copy.total_area_mm2


# ============================================================================
# 4. Internal Base Contour & Continuous Bend Kinematics Helpers
# ============================================================================

struct _BaseLayout(Copyable, Movable):
    """Shared base polygon + flange seam mapping used identically by 3D fold & 2D unfold."""
    var poly: List[Vec2d]
    var edge_flange_idx: List[Int]  # length == len(poly); -1 if free edge, else flange_idx (>= 1)
    var x_min: Float64
    var x_max: Float64
    var y_min: Float64
    var y_max: Float64

    def __init__(out self):
        self.poly = List[Vec2d]()
        self.edge_flange_idx = List[Int]()
        self.x_min = 0.0
        self.x_max = 0.0
        self.y_min = 0.0
        self.y_max = 0.0

    def __init__(out self, *, copy: Self):
        self.poly = copy.poly.copy()
        self.edge_flange_idx = copy.edge_flange_idx.copy()
        self.x_min = copy.x_min
        self.x_max = copy.x_max
        self.y_min = copy.y_min
        self.y_max = copy.y_max


def _build_base_layout(part: SheetMetalPart) raises -> _BaseLayout:
    """Build exact CCW base polygon with OSSB setbacks and corner bend relief cutouts."""
    if not part.has_base or part.base_width_mm <= 0.0 or part.base_depth_mm <= 0.0:
        raise Error("SheetMetalPart must define a positive base flange via add_base_flange()")

    var spec = part.spec
    var half_w = 0.5 * part.base_width_mm
    var half_d = 0.5 * part.base_depth_mm

    # Map edge_idx 0..3 -> flange_idx (1-based) or -1
    var e2f = Array[Int, 4](fill=-1)
    var ossb = Array[Float64, 4](fill=0.0)
    var inset = Array[Float64, 4](fill=0.0)
    for fi in range(1, len(part.flanges)):
        var fl = part.flanges[fi]
        if fl.edge_idx >= 0 and fl.edge_idx < 4:
            e2f[fl.edge_idx] = fi
            ossb[fl.edge_idx] = outside_setback_mm(
                fl.bend_angle_deg, spec.bend_radius_mm, spec.thickness_mm
            )
            inset[fl.edge_idx] = max(0.0, fl.inset_mm)

    var x_min = -half_w + ossb[EDGE_NEG_X]
    var x_max = half_w - ossb[EDGE_POS_X]
    var y_min = -half_d + ossb[EDGE_NEG_Y]
    var y_max = half_d - ossb[EDGE_POS_Y]

    if x_max - x_min <= 1.0e-4 or y_max - y_min <= 1.0e-4:
        raise Error("Base plate is too small for the specified bend radii and setbacks")

    var rw = max(0.5, spec.relief_width_mm)
    var rd = max(0.5, spec.relief_depth_mm)
    var max_cx = 0.35 * (x_max - x_min)
    var max_cy = 0.35 * (y_max - y_min)

    var has_py = e2f[EDGE_POS_Y] >= 0
    var has_ny = e2f[EDGE_NEG_Y] >= 0
    var has_px = e2f[EDGE_POS_X] >= 0
    var has_nx = e2f[EDGE_NEG_X] >= 0

    # Corner clearances: when two adjacent edges both bend, create corner relief cutout
    var cx_bl = min(max_cx, max(inset[EDGE_NEG_Y], rw)) if (has_ny and has_nx) else min(max_cx, inset[EDGE_NEG_Y])
    var cy_bl = min(max_cy, max(inset[EDGE_NEG_X], rd)) if (has_ny and has_nx) else min(max_cy, inset[EDGE_NEG_X])

    var cx_br = min(max_cx, max(inset[EDGE_NEG_Y], rw)) if (has_ny and has_px) else min(max_cx, inset[EDGE_NEG_Y])
    var cy_br = min(max_cy, max(inset[EDGE_POS_X], rd)) if (has_ny and has_px) else min(max_cy, inset[EDGE_POS_X])

    var cx_tr = min(max_cx, max(inset[EDGE_POS_Y], rw)) if (has_py and has_px) else min(max_cx, inset[EDGE_POS_Y])
    var cy_tr = min(max_cy, max(inset[EDGE_POS_X], rd)) if (has_py and has_px) else min(max_cy, inset[EDGE_POS_X])

    var cx_tl = min(max_cx, max(inset[EDGE_POS_Y], rw)) if (has_py and has_nx) else min(max_cx, inset[EDGE_POS_Y])
    var cy_tl = min(max_cy, max(inset[EDGE_NEG_X], rd)) if (has_py and has_nx) else min(max_cy, inset[EDGE_NEG_X])

    var layout = _BaseLayout()
    layout.x_min = x_min
    layout.x_max = x_max
    layout.y_min = y_min
    layout.y_max = y_max

    # Helper to append a vertex + tag the PREVIOUS edge; we build edges explicitly as (p_i -> p_{i+1})
    var pts = List[Vec2d]()
    var tags = List[Int]()

    # 1. BL corner (between -X and -Y)
    if has_nx and has_ny:
        pts.append(Vec2d(x_min, y_min + cy_bl)); tags.append(-1)
        pts.append(Vec2d(x_min + cx_bl, y_min + cy_bl)); tags.append(-1)
        pts.append(Vec2d(x_min + cx_bl, y_min)); tags.append(e2f[EDGE_NEG_Y])
    else:
        if has_nx and cy_bl > 1.0e-6:
            pts.append(Vec2d(x_min, y_min + cy_bl)); tags.append(-1)
        pts.append(Vec2d(x_min, y_min))
        if has_ny and cx_bl > 1.0e-6:
            tags.append(-1)
            pts.append(Vec2d(x_min + cx_bl, y_min)); tags.append(e2f[EDGE_NEG_Y])
        else:
            tags.append(e2f[EDGE_NEG_Y] if has_ny else -1)

    # 2. BR corner (between -Y and +X)
    if has_ny and has_px:
        pts.append(Vec2d(x_max - cx_br, y_min)); tags.append(-1)
        pts.append(Vec2d(x_max - cx_br, y_min + cy_br)); tags.append(-1)
        pts.append(Vec2d(x_max, y_min + cy_br)); tags.append(e2f[EDGE_POS_X])
    else:
        if has_ny and cx_br > 1.0e-6:
            pts.append(Vec2d(x_max - cx_br, y_min)); tags.append(-1)
        pts.append(Vec2d(x_max, y_min))
        if has_px and cy_br > 1.0e-6:
            tags.append(-1)
            pts.append(Vec2d(x_max, y_min + cy_br)); tags.append(e2f[EDGE_POS_X])
        else:
            tags.append(e2f[EDGE_POS_X] if has_px else -1)

    # 3. TR corner (between +X and +Y)
    if has_px and has_py:
        pts.append(Vec2d(x_max, y_max - cy_tr)); tags.append(-1)
        pts.append(Vec2d(x_max - cx_tr, y_max - cy_tr)); tags.append(-1)
        pts.append(Vec2d(x_max - cx_tr, y_max)); tags.append(e2f[EDGE_POS_Y])
    else:
        if has_px and cy_tr > 1.0e-6:
            pts.append(Vec2d(x_max, y_max - cy_tr)); tags.append(-1)
        pts.append(Vec2d(x_max, y_max))
        if has_py and cx_tr > 1.0e-6:
            tags.append(-1)
            pts.append(Vec2d(x_max - cx_tr, y_max)); tags.append(e2f[EDGE_POS_Y])
        else:
            tags.append(e2f[EDGE_POS_Y] if has_py else -1)

    # 4. TL corner (between +Y and -X)
    if has_py and has_nx:
        pts.append(Vec2d(x_min + cx_tl, y_max)); tags.append(-1)
        pts.append(Vec2d(x_min + cx_tl, y_max - cy_tl)); tags.append(-1)
        pts.append(Vec2d(x_min, y_max - cy_tl)); tags.append(e2f[EDGE_NEG_X])
    else:
        if has_py and cx_tl > 1.0e-6:
            pts.append(Vec2d(x_min + cx_tl, y_max)); tags.append(-1)
        pts.append(Vec2d(x_min, y_max))
        if has_nx and cy_tl > 1.0e-6:
            tags.append(-1)
            pts.append(Vec2d(x_min, y_max - cy_tl)); tags.append(e2f[EDGE_NEG_X])
        else:
            tags.append(e2f[EDGE_NEG_X] if has_nx else -1)

    layout.poly = pts^
    layout.edge_flange_idx = tags^
    return layout^


@always_inline
def _sinc_safe(x: Float64) -> Float64:
    """Exact cancellation-free `sin(x) / x` continuous to `x = 0`."""
    if abs(x) < 1.0e-7:
        var x2 = x * x
        return 1.0 - x2 / 6.0 + (x2 * x2) / 120.0
    return sin(x) / x


@always_inline
def _one_minus_cos_over_x(x: Float64) -> Float64:
    """Exact cancellation-free `(1 - cos(x)) / x` continuous to `x = 0`."""
    if abs(x) < 1.0e-7:
        return 0.5 * x - (x * x * x) / 24.0
    var s = sin(0.5 * x)
    return (2.0 * s * s) / x


def _eval_bend_offset(
    alpha: Float64,
    z_local: Float64,
    theta_cur: Float64,
    s_dir: Float64,
    ba: Float64,
    t: Float64,
    k_factor: Float64,
) -> Tuple[Float64, Float64]:
    """Evaluate exact `(du_out, z_world)` at arc fraction `alpha ∈ [0,1]` and thickness `z_local ∈ [0,t]`.

    Maintains constant neutral-axis arc length `L_neutral = BA` continuously for all `fold_t ∈ [0,1]`.
    """
    var phi = alpha * theta_cur
    if s_dir >= 0.0:
        # UP bend (+Z): inner surface is top (z = t), neutral surface at z_n = (1 - K) * t
        var z_n = (1.0 - k_factor) * t
        var dz = z_n - z_local
        var du = ba * alpha * _sinc_safe(phi) + dz * sin(phi)
        var s_half = sin(0.5 * phi)
        var omc = 2.0 * s_half * s_half
        var zw = z_local + ba * alpha * _one_minus_cos_over_x(phi) + dz * omc
        return (du, zw)
    else:
        # DOWN bend (-Z): inner surface is bottom (z = 0), neutral surface at z_n = K * t
        var z_n = k_factor * t
        var dz = z_local - z_n
        var du = ba * alpha * _sinc_safe(phi) + dz * sin(phi)
        var s_half = sin(0.5 * phi)
        var omc = 2.0 * s_half * s_half
        var zw = z_local - (ba * alpha * _one_minus_cos_over_x(phi) + dz * omc)
        return (du, zw)


@always_inline
def _emit_quad(
    mut tris: List[Tuple[Int, Int, Int]],
    i0: Int,
    i1: Int,
    i2: Int,
    i3: Int,
):
    tris.append((i0, i1, i2))
    tris.append((i0, i2, i3))


def _audit_sheet_mesh(
    verts: List[Vec3d],
    tris: List[Tuple[Int, Int, Int]],
) -> Tuple[Int, Int, Int, Float64, Float64]:
    """Exact O(E log E) manifoldness, open-edge, volume, and surface-area audit."""
    var n_tri = len(tris)
    var vol6: Float64 = 0.0
    var area2: Float64 = 0.0

    var e_lo = List[Int](capacity=n_tri * 3)
    var e_hi = List[Int](capacity=n_tri * 3)
    var e_dir = List[Int](capacity=n_tri * 3)

    for ti in range(n_tri):
        var i0 = tris[ti][0]
        var i1 = tris[ti][1]
        var i2 = tris[ti][2]
        var p0 = verts[i0]
        var p1 = verts[i1]
        var p2 = verts[i2]
        vol6 += p0.dot(p1.cross(p2))
        area2 += (p1 - p0).cross(p2 - p0).length()

        var a0 = Array[Int, 3](fill=0)
        var b0 = Array[Int, 3](fill=0)
        a0[0] = i0; b0[0] = i1
        a0[1] = i1; b0[1] = i2
        a0[2] = i2; b0[2] = i0
        for k in range(3):
            var u = a0[k]
            var v = b0[k]
            if u < v:
                e_lo.append(u); e_hi.append(v); e_dir.append(1)
            else:
                e_lo.append(v); e_hi.append(u); e_dir.append(-1)

    var m = len(e_lo)
    if m == 0:
        return (0, 0, 0, 0.0, 0.0)

    var ord = List[Int](capacity=m)
    for i in range(m):
        ord.append(i)
    var tmp = List[Int](length=m, fill=0)
    var width = 1
    while width < m:
        var start = 0
        while start < m:
            var mid = min(start + width, m)
            var end = min(start + 2 * width, m)
            var i = start
            var j = mid
            var k = start
            while i < mid and j < end:
                var ia = ord[i]
                var ib = ord[j]
                if e_lo[ia] < e_lo[ib] or (e_lo[ia] == e_lo[ib] and e_hi[ia] <= e_hi[ib]):
                    tmp[k] = ia; i += 1
                else:
                    tmp[k] = ib; j += 1
                k += 1
            while i < mid:
                tmp[k] = ord[i]; i += 1; k += 1
            while j < end:
                tmp[k] = ord[j]; j += 1; k += 1
            for s in range(start, end):
                ord[s] = tmp[s]
            start += 2 * width
        width *= 2

    var unique_edges = 0
    var open_edges = 0
    var non_manifold = 0
    var idx = 0
    while idx < m:
        var lo = e_lo[ord[idx]]
        var hi = e_hi[ord[idx]]
        var fwd = 0
        var bwd = 0
        while idx < m and e_lo[ord[idx]] == lo and e_hi[ord[idx]] == hi:
            if e_dir[ord[idx]] > 0:
                fwd += 1
            else:
                bwd += 1
            idx += 1
        unique_edges += 1
        var tot = fwd + bwd
        if tot == 1:
            open_edges += 1
        elif tot != 2 or fwd != 1 or bwd != 1:
            non_manifold += 1

    return (unique_edges, open_edges, non_manifold, vol6 / 6.0, 0.5 * area2)


def _polygon_area_2d(pts: List[Vec2d]) -> Float64:
    var n = len(pts)
    var acc: Float64 = 0.0
    for i in range(n):
        var j = (i + 1) % n
        acc += pts[i].u * pts[j].v - pts[j].u * pts[i].v
    return 0.5 * acc


# ============================================================================
# 5. Continuous Fold-State 3D Watertight Builder (`fold_t ∈ [0.0, 1.0]`)
# ============================================================================

def build_sheet_metal_3d_v6(
    part: SheetMetalPart,
    fold_t: Float64 = 1.0,
    bend_segs: Int = 8,
) raises -> SheetMetal3DResult:
    """Build a verified watertight 3D closed mesh at continuous fold fraction `fold_t ∈ [0.0, 1.0]`.

    Conserves neutral-axis arc length `L_neutral = BA` at every fold angle, builds curved
    cylindrical inner/outer bend arcs, automatic corner reliefs, and cleanly triangulated
    circular through-holes on both base and edge flanges.
    """
    var ft = max(0.0, min(1.0, fold_t))
    var n_segs = max(2, bend_segs)
    var spec = part.spec
    var t = spec.thickness_mm
    var layout = _build_base_layout(part)

    var verts = List[Vec3d]()
    var tris = List[Tuple[Int, Int, Int]]()
    var neutral_area: Float64 = 0.0

    # ------------------------------------------------------------------
    # A. Base Plate (Outer Contour + Base Holes via Earcut + Side Walls)
    # ------------------------------------------------------------------
    var n_base = len(layout.poly)
    var base_bot = List[Int](capacity=n_base)
    var base_top = List[Int](capacity=n_base)

    var base_coords = List[Float64](capacity=n_base * 2 + 128)
    var base_top_map = List[Int](capacity=n_base + 64)
    var base_bot_map = List[Int](capacity=n_base + 64)
    var base_hole_indices = List[Int32]()

    for k in range(n_base):
        var p = layout.poly[k]
        var vb = len(verts)
        verts.append(Vec3d(p.u, p.v, 0.0))
        var vt = len(verts)
        verts.append(Vec3d(p.u, p.v, t))
        base_bot.append(vb)
        base_top.append(vt)
        base_coords.append(p.u)
        base_coords.append(p.v)
        base_bot_map.append(vb)
        base_top_map.append(vt)

    # Collect base holes (flange_idx == 0)
    for hi in range(len(part.holes)):
        var h = part.holes[hi]
        if h.flange_idx != 0 or h.radius_mm <= 1.0e-5:
            continue
        base_hole_indices.append(Int32(len(base_coords) // 2))
        var hb = List[Int](capacity=SM_HOLE_SEGS)
        var ht = List[Int](capacity=SM_HOLE_SEGS)
        for j in range(SM_HOLE_SEGS):
            # CW hole ring so metal lies on left of j -> j+1
            var ang = -SM_TAU * Float64(j) / Float64(SM_HOLE_SEGS)
            var hx = h.local_u_mm + cos(ang) * h.radius_mm
            var hy = h.local_v_mm + sin(ang) * h.radius_mm
            var vb = len(verts)
            verts.append(Vec3d(hx, hy, 0.0))
            var vt = len(verts)
            verts.append(Vec3d(hx, hy, t))
            hb.append(vb)
            ht.append(vt)
            base_coords.append(hx)
            base_coords.append(hy)
            base_bot_map.append(vb)
            base_top_map.append(vt)
        for j in range(SM_HOLE_SEGS):
            var jn = (j + 1) % SM_HOLE_SEGS
            _emit_quad(tris, hb[j], hb[jn], ht[jn], ht[j])

    var base_ec = earcut_2d(base_coords, base_hole_indices)
    var ti = 0
    while ti + 2 < len(base_ec.triangles):
        var ia = Int(base_ec.triangles[ti])
        var ib = Int(base_ec.triangles[ti + 1])
        var ic = Int(base_ec.triangles[ti + 2])
        var ax = base_coords[ia * 2]; var ay = base_coords[ia * 2 + 1]
        var bx = base_coords[ib * 2]; var by = base_coords[ib * 2 + 1]
        var cx = base_coords[ic * 2]; var cy = base_coords[ic * 2 + 1]
        var area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if area2 < 0.0:
            var sw = ib; ib = ic; ic = sw
            area2 = -area2
        if area2 > 1.0e-12:
            tris.append((base_top_map[ia], base_top_map[ib], base_top_map[ic]))
            tris.append((base_bot_map[ia], base_bot_map[ic], base_bot_map[ib]))
            neutral_area += 0.5 * area2
        ti += 3

    # ------------------------------------------------------------------
    # B. Base Perimeter Walls & Attached Curved Bends + Straight Flanges
    # ------------------------------------------------------------------
    for k in range(n_base):
        var kn = (k + 1) % n_base
        var fi = layout.edge_flange_idx[k]
        if fi < 0:
            # Free edge of base (or corner relief wall): emit outward side wall
            _emit_quad(tris, base_bot[k], base_bot[kn], base_top[kn], base_top[k])
            continue

        # Flange seam from A = layout.poly[k] to B = layout.poly[kn] (CCW along base)
        var fl = part.flanges[fi]
        var pa = layout.poly[k]
        var pb = layout.poly[kn]
        var seam_dx = pb.u - pa.u
        var seam_dy = pb.v - pa.v
        var seam_len = sqrt(seam_dx * seam_dx + seam_dy * seam_dy)
        if seam_len <= 1.0e-6:
            _emit_quad(tris, base_bot[k], base_bot[kn], base_top[kn], base_top[k])
            continue

        var t_seam = Vec3d(seam_dx / seam_len, seam_dy / seam_len, 0.0)
        # Outward unit normal in XY (to right of CCW edge A->B)
        var u_out = Vec3d(t_seam.y, -t_seam.x, 0.0)
        var z_axis = Vec3d(0.0, 0.0, 1.0)

        var s_dir = 1.0 if fl.bend_angle_deg >= 0.0 else -1.0
        var theta_target = abs(fl.bend_angle_deg) * SM_DEG2RAD
        var theta_cur = ft * theta_target
        var ba = bend_allowance_mm(
            fl.bend_angle_deg, spec.bend_radius_mm, t, spec.k_factor
        )
        var ossb = outside_setback_mm(fl.bend_angle_deg, spec.bend_radius_mm, t)
        var leg_len = max(0.05, fl.length_mm - ossb)

        # Curved bend rings: s = 0..n_segs
        var r_bot_a = List[Int](capacity=n_segs + 1)
        var r_bot_b = List[Int](capacity=n_segs + 1)
        var r_top_a = List[Int](capacity=n_segs + 1)
        var r_top_b = List[Int](capacity=n_segs + 1)
        r_bot_a.append(base_bot[k])
        r_bot_b.append(base_bot[kn])
        r_top_a.append(base_top[k])
        r_top_b.append(base_top[kn])

        var z_n = (1.0 - spec.k_factor) * t if s_dir >= 0.0 else spec.k_factor * t
        var prev_nu: Float64 = 0.0
        var prev_nz: Float64 = z_n

        var va_base = Vec3d(pa.u, pa.v, 0.0)
        var vb_base = Vec3d(pb.u, pb.v, 0.0)

        for s in range(1, n_segs + 1):
            var alpha = Float64(s) / Float64(n_segs)
            var off_bot = _eval_bend_offset(alpha, 0.0, theta_cur, s_dir, ba, t, spec.k_factor)
            var off_top = _eval_bend_offset(alpha, t, theta_cur, s_dir, ba, t, spec.k_factor)
            var off_neu = _eval_bend_offset(alpha, z_n, theta_cur, s_dir, ba, t, spec.k_factor)

            var du_n = off_neu[0] - prev_nu
            var dz_n = off_neu[1] - prev_nz
            neutral_area += seam_len * sqrt(du_n * du_n + dz_n * dz_n)
            prev_nu = off_neu[0]
            prev_nz = off_neu[1]

            var p_ba = va_base + u_out * off_bot[0] + z_axis * off_bot[1]
            var p_bb = vb_base + u_out * off_bot[0] + z_axis * off_bot[1]
            var p_ta = va_base + u_out * off_top[0] + z_axis * off_top[1]
            var p_tb = vb_base + u_out * off_top[0] + z_axis * off_top[1]

            var iba = len(verts); verts.append(p_ba)
            var ibb = len(verts); verts.append(p_bb)
            var ita = len(verts); verts.append(p_ta)
            var itb = len(verts); verts.append(p_tb)
            r_bot_a.append(iba)
            r_bot_b.append(ibb)
            r_top_a.append(ita)
            r_top_b.append(itb)

        # Emit curved bend strip quads (top arc, bottom arc, side cap A, side cap B)
        for s in range(n_segs):
            # Top arc (cancels base top edge top_a -> top_b at s=0)
            _emit_quad(tris, r_top_b[s], r_top_a[s], r_top_a[s + 1], r_top_b[s + 1])
            # Bottom arc (cancels base bottom edge bot_b -> bot_a at s=0)
            _emit_quad(tris, r_bot_a[s], r_bot_b[s], r_bot_b[s + 1], r_bot_a[s + 1])
            # Side cap A
            _emit_quad(tris, r_top_a[s], r_bot_a[s], r_bot_a[s + 1], r_top_a[s + 1])
            # Side cap B
            _emit_quad(tris, r_bot_b[s], r_top_b[s], r_top_b[s + 1], r_bot_b[s + 1])

        # Straight flange leg attached to seam (r_bot_b[n_segs], r_bot_a[n_segs])
        var seam_bot_a = r_bot_a[n_segs]
        var seam_bot_b = r_bot_b[n_segs]
        var seam_top_a = r_top_a[n_segs]
        var seam_top_b = r_top_b[n_segs]

        # Right-handed local frame (e_u, e_v, e_n):
        # e_u = -t_seam (from B to A), e_v = flange outward tangent, e_n = bottom->top normal
        var e_u = Vec3d(-t_seam.x, -t_seam.y, 0.0)
        var e_v = u_out * cos(theta_cur) + z_axis * (s_dir * sin(theta_cur))
        var e_n = u_out * (-s_dir * sin(theta_cur)) + z_axis * cos(theta_cur)

        var p_mid_bot = (verts[seam_bot_a] + verts[seam_bot_b]) * 0.5
        var half_fl_w = 0.5 * seam_len

        # Tip vertices (corners 2 & 3)
        var tip_bot_a = len(verts); verts.append(verts[seam_bot_a] + e_v * leg_len)
        var tip_top_a = len(verts); verts.append(verts[seam_top_a] + e_v * leg_len)
        var tip_bot_b = len(verts); verts.append(verts[seam_bot_b] + e_v * leg_len)
        var tip_top_b = len(verts); verts.append(verts[seam_top_b] + e_v * leg_len)

        # Build 2D flange polygon in (u, v): CCW order B_seam -> A_seam -> A_tip -> B_tip
        var fl_coords = List[Float64](capacity=64)
        var fl_bot_map = List[Int](capacity=32)
        var fl_top_map = List[Int](capacity=32)
        var fl_hole_indices = List[Int32]()

        # 0: (-half_fl_w, 0) = B_seam
        fl_coords.append(-half_fl_w); fl_coords.append(0.0)
        fl_bot_map.append(seam_bot_b); fl_top_map.append(seam_top_b)
        # 1: (+half_fl_w, 0) = A_seam
        fl_coords.append(half_fl_w); fl_coords.append(0.0)
        fl_bot_map.append(seam_bot_a); fl_top_map.append(seam_top_a)
        # 2: (+half_fl_w, leg_len) = A_tip
        fl_coords.append(half_fl_w); fl_coords.append(leg_len)
        fl_bot_map.append(tip_bot_a); fl_top_map.append(tip_top_a)
        # 3: (-half_fl_w, leg_len) = B_tip
        fl_coords.append(-half_fl_w); fl_coords.append(leg_len)
        fl_bot_map.append(tip_bot_b); fl_top_map.append(tip_top_b)

        # Flange through-holes (flange_idx == fi)
        for hi in range(len(part.holes)):
            var h = part.holes[hi]
            if h.flange_idx != fi or h.radius_mm <= 1.0e-5:
                continue
            fl_hole_indices.append(Int32(len(fl_coords) // 2))
            var hb = List[Int](capacity=SM_HOLE_SEGS)
            var ht = List[Int](capacity=SM_HOLE_SEGS)
            for j in range(SM_HOLE_SEGS):
                var ang = -SM_TAU * Float64(j) / Float64(SM_HOLE_SEGS)
                var hu = h.local_u_mm + cos(ang) * h.radius_mm
                var hv = h.local_v_mm + sin(ang) * h.radius_mm
                var p_b = p_mid_bot + e_u * hu + e_v * hv
                var p_t = p_b + e_n * t
                var vb = len(verts); verts.append(p_b)
                var vt = len(verts); verts.append(p_t)
                hb.append(vb)
                ht.append(vt)
                fl_coords.append(hu)
                fl_coords.append(hv)
                fl_bot_map.append(vb)
                fl_top_map.append(vt)
            for j in range(SM_HOLE_SEGS):
                var jn = (j + 1) % SM_HOLE_SEGS
                _emit_quad(tris, hb[j], hb[jn], ht[jn], ht[j])

        var fl_ec = earcut_2d(fl_coords, fl_hole_indices)
        var fti = 0
        while fti + 2 < len(fl_ec.triangles):
            var ia = Int(fl_ec.triangles[fti])
            var ib = Int(fl_ec.triangles[fti + 1])
            var ic = Int(fl_ec.triangles[fti + 2])
            var ax = fl_coords[ia * 2]; var ay = fl_coords[ia * 2 + 1]
            var bx = fl_coords[ib * 2]; var by = fl_coords[ib * 2 + 1]
            var cx = fl_coords[ic * 2]; var cy = fl_coords[ic * 2 + 1]
            var area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if area2 < 0.0:
                var sw = ib; ib = ic; ic = sw
                area2 = -area2
            if area2 > 1.0e-12:
                tris.append((fl_top_map[ia], fl_top_map[ib], fl_top_map[ic]))
                tris.append((fl_bot_map[ia], fl_bot_map[ic], fl_bot_map[ib]))
                neutral_area += 0.5 * area2
            fti += 3

        # 3 outer perimeter walls of the flange (seam edge 0->1 connects to bend)
        _emit_quad(tris, seam_bot_a, tip_bot_a, tip_top_a, seam_top_a)  # Side A
        _emit_quad(tris, tip_bot_a, tip_bot_b, tip_top_b, tip_top_a)    # Tip cap
        _emit_quad(tris, tip_bot_b, seam_bot_b, seam_top_b, tip_top_b)  # Side B

    # ------------------------------------------------------------------
    # C. Watertight Audit & AABB
    # ------------------------------------------------------------------
    var audit = _audit_sheet_mesh(verts, tris)
    var bmin = Vec3d(1.0e300, 1.0e300, 1.0e300)
    var bmax = Vec3d(-1.0e300, -1.0e300, -1.0e300)
    for i in range(len(verts)):
        var p = verts[i]
        bmin = Vec3d(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
        bmax = Vec3d(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))
    if len(verts) == 0:
        bmin = Vec3d(0.0, 0.0, 0.0)
        bmax = Vec3d(0.0, 0.0, 0.0)

    var res = SheetMetal3DResult()
    res.verts = verts^
    res.tris = tris^
    res.fold_t = ft
    res.unique_edges = audit[0]
    res.open_edges = audit[1]
    res.non_manifold = audit[2]
    res.is_watertight = (audit[1] == 0 and audit[2] == 0 and len(res.tris) > 0)
    res.volume_mm3 = audit[3]
    res.surface_area_mm2 = audit[4]
    res.neutral_area_mm2 = neutral_area
    res.aabb_min = bmin
    res.aabb_max = bmax
    return res^


# ============================================================================
# 6. Exact 2D Flat Pattern Unfold & CNC ASCII DXF Export
# ============================================================================

def unfold_sheet_metal_flat_v6(part: SheetMetalPart) raises -> FlatPattern2D:
    """Compute exact unfolded 2D flat pattern, bend centerlines, and BA-mapped flange holes."""
    var spec = part.spec
    var t = spec.thickness_mm
    var layout = _build_base_layout(part)
    var n_base = len(layout.poly)

    var flat = FlatPattern2D()
    var contour = List[Vec2d]()

    # Base holes map 1:1 into flat pattern coordinates
    for hi in range(len(part.holes)):
        var h = part.holes[hi]
        if h.flange_idx == 0 and h.radius_mm > 1.0e-5:
            flat.holes.append(HoleCircle2D(Vec2d(h.local_u_mm, h.local_v_mm), h.radius_mm, 0))

    # Walk base contour CCW; detour each flange seam outward by (BA + L_leg)
    for k in range(n_base):
        var kn = (k + 1) % n_base
        var pa = layout.poly[k]
        var pb = layout.poly[kn]
        var fi = layout.edge_flange_idx[k]
        contour.append(pa)

        if fi < 0:
            continue

        var fl = part.flanges[fi]
        var dx = pb.u - pa.u
        var dy = pb.v - pa.v
        var seam_len = sqrt(dx * dx + dy * dy)
        if seam_len <= 1.0e-6:
            continue

        var tx = dx / seam_len
        var ty = dy / seam_len
        # Outward unit vector in XY (right of CCW edge A -> B)
        var ux = ty
        var uy = -tx
        # Local e_u along flange width (-T_seam, from B to A, right-handed with U_out)
        var eu_x = -tx
        var eu_y = -ty

        var ba = bend_allowance_mm(fl.bend_angle_deg, spec.bend_radius_mm, t, spec.k_factor)
        var ossb = outside_setback_mm(fl.bend_angle_deg, spec.bend_radius_mm, t)
        var bd = bend_deduction_mm(fl.bend_angle_deg, spec.bend_radius_mm, t, spec.k_factor)
        var leg_len = max(0.05, fl.length_mm - ossb)
        var ext = ba + leg_len  # equals L_flange - BD + OSSB

        # Detour outward around unfolded flange tab
        contour.append(Vec2d(pa.u + ux * ext, pa.v + uy * ext))
        contour.append(Vec2d(pb.u + ux * ext, pb.v + uy * ext))

        # Bend centerline at mid-bend (0.5 * BA outward from base bend tangent line)
        var mid_off = 0.5 * ba
        var bl_p0 = Vec2d(pa.u + ux * mid_off, pa.v + uy * mid_off)
        var bl_p1 = Vec2d(pb.u + ux * mid_off, pb.v + uy * mid_off)
        var dir_str = String("UP") if fl.bend_angle_deg >= 0.0 else String("DOWN")
        flat.bend_lines.append(
            BendLine2D(
                bl_p0,
                bl_p1,
                abs(fl.bend_angle_deg),
                dir_str,
                spec.bend_radius_mm,
                spec.k_factor,
                ba,
                bd,
            )
        )

        # Unfold all holes belonging to this flange into exact 2D flat coordinates via BA
        var mid_x = 0.5 * (pa.u + pb.u)
        var mid_y = 0.5 * (pa.v + pb.v)
        for hi in range(len(part.holes)):
            var h = part.holes[hi]
            if h.flange_idx == fi and h.radius_mm > 1.0e-5:
                var cx = mid_x + eu_x * h.local_u_mm + ux * (ba + h.local_v_mm)
                var cy = mid_y + eu_y * h.local_u_mm + uy * (ba + h.local_v_mm)
                flat.holes.append(HoleCircle2D(Vec2d(cx, cy), h.radius_mm, fi))

    # Bounding box & exact flat pattern area
    var mn_x = 1.0e300; var mx_x = -1.0e300
    var mn_y = 1.0e300; var mx_y = -1.0e300
    for i in range(len(contour)):
        var p = contour[i]
        mn_x = min(mn_x, p.u); mx_x = max(mx_x, p.u)
        mn_y = min(mn_y, p.v); mx_y = max(mx_y, p.v)
    if len(contour) == 0:
        mn_x = 0.0; mx_x = 0.0; mn_y = 0.0; mx_y = 0.0

    var area = abs(_polygon_area_2d(contour))
    for i in range(len(flat.holes)):
        var r = flat.holes[i].radius_mm
        area -= SM_PI * r * r

    flat.outer_contour = contour^
    flat.min_x = mn_x
    flat.max_x = mx_x
    flat.min_y = mn_y
    flat.max_y = mx_y
    flat.flat_width_mm = mx_x - mn_x
    flat.flat_height_mm = mx_y - mn_y
    flat.total_area_mm2 = area
    return flat^


def _fmt_1dp(v: Float64) -> String:
    var neg = v < 0.0
    var av = abs(v)
    var scaled = Int(av * 10.0 + 0.5)
    var whole = scaled // 10
    var frac = scaled % 10
    var s = String("-") if neg and scaled > 0 else String("")
    return s + String(whole) + "." + String(frac)


def _fmt_2dp(v: Float64) -> String:
    var neg = v < 0.0
    var av = abs(v)
    var scaled = Int(av * 100.0 + 0.5)
    var whole = scaled // 100
    var frac = scaled % 100
    var s = String("-") if neg and scaled > 0 else String("")
    var fstr = ("0" + String(frac)) if frac < 10 else String(frac)
    return s + String(whole) + "." + fstr


def export_flat_pattern_dxf(
    flat: FlatPattern2D,
    name: String = "sheet_metal_flat",
) -> String:
    """Export unfolded 2D flat pattern to AutoCAD R2000 ASCII DXF (`CUT_OUTER`, `CUT_HOLES`, `BEND_LINES`)."""
    var doc = DxfDocument(name)
    doc.ensure_layer("CUT_OUTER", 7)
    doc.ensure_layer("CUT_HOLES", 3)
    doc.ensure_layer("BEND_LINES", 1)

    # 1. Outer blank profile as closed ring of LINE segments on CUT_OUTER
    var n_c = len(flat.outer_contour)
    for i in range(n_c):
        var j = (i + 1) % n_c
        var p0 = flat.outer_contour[i]
        var p1 = flat.outer_contour[j]
        doc.add_line(
            Float32(p0.u),
            Float32(p0.v),
            Float32(p1.u),
            Float32(p1.v),
            "CUT_OUTER",
            7,
        )

    # 2. Unfolded holes as CIRCLE entities on CUT_HOLES
    for i in range(len(flat.holes)):
        var h = flat.holes[i]
        doc.add_circle(
            Float32(h.center.u),
            Float32(h.center.v),
            Float32(h.radius_mm),
            "CUT_HOLES",
            3,
        )

    # 3. Bend centerlines (LINE) + CNC bend callouts (TEXT) on BEND_LINES
    for i in range(len(flat.bend_lines)):
        var bl = flat.bend_lines[i].copy()
        doc.add_line(
            Float32(bl.p0.u),
            Float32(bl.p0.v),
            Float32(bl.p1.u),
            Float32(bl.p1.v),
            "BEND_LINES",
            1,
        )
        var mx = 0.5 * (bl.p0.u + bl.p1.u)
        var my = 0.5 * (bl.p0.v + bl.p1.v)
        var label = (
            bl.direction
            + " "
            + _fmt_1dp(bl.angle_deg)
            + "deg R"
            + _fmt_1dp(bl.inner_radius_mm)
            + " K"
            + _fmt_2dp(bl.k_factor)
        )
        doc.add_text(Float32(mx), Float32(my), label, Float32(2.5), "BEND_LINES", 1)

    return export_dxf(doc)
