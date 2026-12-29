"""Flint BIM Studio v6.0 — Pure-Mojo 1.2 Parametric Revit-Style BIM Authoring Kernel.

Freestanding, zero-heap `wasm32-unknown-unknown` parametric authoring algorithms designed
to compile cleanly with `-O3 --fp-mode contract=off --Werror` and be imported directly by
`flint_bim_wasm.mojo`:
  - `author_recompute_quantities`: Exact 5D Cost (USD) & 6D Embodied Carbon (kgCO2e A1-A3)
    quantity take-off recomputation from current AABB, IFC class, and geometry shape
    (with optional carbon-scenario multiplier preservation).
  - `author_set_bounds`: Normalized AABB editor (`>= 0.05 m` minimum thickness) with live
    5D/6D quantity recomputation.
  - `author_delete_elem`: Non-destructive element tombstone (`phase = 999, clashFlag = 0`)
    enabling instant O(1) Undo without invalidating element indices.
  - `author_shift_level_y`: Parametric Revit Datum Level elevation propagation — shifts
    slabs, framing beams, and upper storeys as a rigid datum while stretching vertical
    columns, walls, curtain walls, stairs, and through-risers cleanly to the new elevation.
  - `author_shift_grid_axis`: Parametric Revit Datum Grid Line propagation — shifts
    grid-centered columns, footings, parallel walls/beams/MEP runs while stretching
    intersecting beams, slabs, and walls anchored to the grid line.
  - `author_snap_wall_segment`: Revit Smart Wall Snap & Corner L/T-Join — snaps wall
    endpoints to existing same-storey wall endpoints & centerlines, applies orthogonal
    constraint (`|dx| < 0.25` or `|dz| < 0.25`), and extends joined corners by
    `+0.5 * thickness` for flush mitered L/T-joins.
"""

from std.math import abs, max, min, sqrt

comptime MAX_ELEMS: Int = 4096
comptime PHASE_DELETED: Int32 = 999
comptime PHASE_ACTIVE_LIMIT: Int32 = 900

# Disciplines (matching flint_bim_wasm.mojo)
comptime DISC_ARCH: Int32 = 0
comptime DISC_STRUCT: Int32 = 1
comptime DISC_HVAC: Int32 = 2
comptime DISC_PLUMB: Int32 = 3
comptime DISC_ELEC: Int32 = 4

# IFC Classes (matching flint_bim_wasm.mojo)
comptime CLS_WALL: Int32 = 0
comptime CLS_SLAB: Int32 = 1
comptime CLS_COLUMN: Int32 = 2
comptime CLS_BEAM: Int32 = 3
comptime CLS_CURTAIN: Int32 = 4
comptime CLS_DOOR: Int32 = 5
comptime CLS_WINDOW: Int32 = 6
comptime CLS_STAIR: Int32 = 7
comptime CLS_DUCT: Int32 = 8
comptime CLS_PIPE: Int32 = 9
comptime CLS_CABLE: Int32 = 10
comptime CLS_FOOTING: Int32 = 11
comptime CLS_ROOF: Int32 = 12
comptime CLS_EQUIP: Int32 = 13

# Element Geometry Shapes (matching flint_bim_wasm.mojo)
comptime SHAPE_BOX: Int32 = 0
comptime SHAPE_CYL_Y: Int32 = 1
comptime SHAPE_CYL_X: Int32 = 2
comptime SHAPE_CYL_Z: Int32 = 3
comptime SHAPE_IBEAM_X: Int32 = 4
comptime SHAPE_IBEAM_Z: Int32 = 5
comptime SHAPE_STAIR_Z: Int32 = 6


@always_inline
def _clamp_count(elem_count: Int32) -> Int:
    var n = Int(elem_count)
    if n < 0:
        return 0
    if n > MAX_ELEMS:
        return MAX_ELEMS
    return n


@always_inline
def _snap_point_to_walls[
    o_m: Origin,
    o_d: Origin,
](
    elem_meta: Pointer[Int32, o_m],
    elem_data: Pointer[Float32, o_d],
    n: Int,
    storey: Int32,
    px: Float32,
    pz: Float32,
    snap_rad: Float32,
    mut out_x: Float32,
    mut out_z: Float32,
) -> Int32:
    """Snap a 2D plan point `(px, pz)` to existing active walls on `storey` within `snap_rad`.

    Prefers crisp corner endpoint snaps (for L-joins) over mid-segment centerline projections
    (for T-joins) when both fall within `snap_rad`.
    """
    out_x = px
    out_z = pz
    if snap_rad <= Float32(0.0) or n <= 0:
        return Int32(0)

    var best_end_d = snap_rad + Float32(1.0)
    var best_end_x = px
    var best_end_z = pz
    var found_end: Int32 = 0

    var best_line_d = snap_rad + Float32(1.0)
    var best_line_x = px
    var best_line_z = pz
    var found_line: Int32 = 0

    for i in range(n):
        var mo = i * 12
        var phase = elem_meta[unsafe_offset=mo + 5]
        if phase >= PHASE_ACTIVE_LIMIT:
            continue
        if elem_meta[unsafe_offset=mo + 1] != storey:
            continue
        var cls = elem_meta[unsafe_offset=mo + 3]
        if cls != CLS_WALL and cls != CLS_CURTAIN:
            continue

        var fo = i * 16
        var wx0 = elem_data[unsafe_offset=fo + 0]
        var wz0 = elem_data[unsafe_offset=fo + 2]
        var wx1 = elem_data[unsafe_offset=fo + 3]
        var wz1 = elem_data[unsafe_offset=fo + 5]
        var wdx = wx1 - wx0
        var wdz = wz1 - wz0

        var p0x: Float32
        var p0z: Float32
        var p1x: Float32
        var p1z: Float32
        if wdx >= wdz:
            var cz = Float32(0.5) * (wz0 + wz1)
            p0x = wx0
            p0z = cz
            p1x = wx1
            p1z = cz
        else:
            var cx = Float32(0.5) * (wx0 + wx1)
            p0x = cx
            p0z = wz0
            p1x = cx
            p1z = wz1

        # 1. Test both centerline endpoints (L-join corner snap)
        var d0 = sqrt((px - p0x) * (px - p0x) + (pz - p0z) * (pz - p0z))
        if d0 <= snap_rad and d0 < best_end_d:
            best_end_d = d0
            best_end_x = p0x
            best_end_z = p0z
            found_end = 1

        var d1 = sqrt((px - p1x) * (px - p1x) + (pz - p1z) * (pz - p1z))
        if d1 <= snap_rad and d1 < best_end_d:
            best_end_d = d1
            best_end_x = p1x
            best_end_z = p1z
            found_end = 1

        # 2. Test closest point on wall centerline segment (T-join snap)
        var sx = p1x - p0x
        var sz = p1z - p0z
        var seg_len2 = sx * sx + sz * sz
        var qx = p0x
        var qz = p0z
        if seg_len2 > Float32(1e-6):
            var t = ((px - p0x) * sx + (pz - p0z) * sz) / seg_len2
            if t < Float32(0.0):
                t = Float32(0.0)
            elif t > Float32(1.0):
                t = Float32(1.0)
            qx = p0x + t * sx
            qz = p0z + t * sz
        var dl = sqrt((px - qx) * (px - qx) + (pz - qz) * (pz - qz))
        if dl <= snap_rad and dl < best_line_d:
            best_line_d = dl
            best_line_x = qx
            best_line_z = qz
            found_line = 1

    # Prefer endpoint snap when within a crisp corner-attraction bias of the closest centerline
    if found_end == 1 and (found_line == 0 or best_end_d <= best_line_d + Float32(0.18)):
        out_x = best_end_x
        out_z = best_end_z
        return Int32(1)
    if found_line == 1:
        out_x = best_line_x
        out_z = best_line_z
        return Int32(1)
    return Int32(0)


# ----------------------------------------------------------------------
# 1. Exact 5D Cost & 6D Embodied Carbon Quantity Recomputation
# ----------------------------------------------------------------------
def author_recompute_quantities[
    o_m: Origin,
    o_d: MutOrigin,
    o_c: MutOrigin,
    o_bc: MutOrigin,
    o_bcarb: MutOrigin,
](
    elem_meta: Pointer[Int32, o_m],
    elem_data: Pointer[Float32, o_d],
    elem_carbon: Pointer[Float32, o_c],
    elem_base_cost: Pointer[Float32, o_bc],
    elem_base_carbon: Pointer[Float32, o_bcarb],
    elem_count: Int32,
    idx: Int32,
    carbon_scenario: Int32 = 0,
):
    """Recompute exact `vol`, `area`, `len`, `cost`, and `carbon` for element `idx`
    from its current AABB `(minX..maxZ)`, IFC class, and shape, keeping 5D Cost and
    6D Embodied Carbon 100% consistent after any resize, grid shift, or level shift.
    """
    var n = _clamp_count(elem_count)
    var i = Int(idx)
    if i < 0 or i >= n:
        return

    var mo = i * 12
    var fo = i * 16
    var cls = elem_meta[unsafe_offset=mo + 3]
    var shape = elem_meta[unsafe_offset=mo + 4]

    var ax0 = elem_data[unsafe_offset=fo + 0]
    var ay0 = elem_data[unsafe_offset=fo + 1]
    var az0 = elem_data[unsafe_offset=fo + 2]
    var ax1 = elem_data[unsafe_offset=fo + 3]
    var ay1 = elem_data[unsafe_offset=fo + 4]
    var az1 = elem_data[unsafe_offset=fo + 5]

    var dx = max(Float32(0.01), ax1 - ax0)
    var dy = max(Float32(0.01), ay1 - ay0)
    var dz = max(Float32(0.01), az1 - az0)

    # Exact engineering quantities (Volume m3, Area m2, Length m)
    var vol = dx * dy * dz
    if shape == SHAPE_CYL_Y or shape == SHAPE_CYL_X or shape == SHAPE_CYL_Z:
        vol = vol * Float32(0.785398)
    elif shape == SHAPE_IBEAM_X or shape == SHAPE_IBEAM_Z:
        vol = vol * Float32(0.32)
    elif shape == SHAPE_STAIR_Z:
        vol = vol * Float32(0.45)

    var area = dx * dz
    if cls == CLS_WALL or cls == CLS_CURTAIN or cls == CLS_DOOR or cls == CLS_WINDOW:
        area = max(dx, dz) * dy
    var length = max(dx, max(dy, dz))

    # 5D Industry-grounded unit rates ($/m3 + $/m2 finish) matching push_elem
    var rate = Float32(340.0)
    if cls == CLS_BEAM or cls == CLS_COLUMN:
        rate = Float32(2850.0)
    elif cls == CLS_SLAB or cls == CLS_FOOTING or cls == CLS_ROOF:
        rate = Float32(420.0)
    elif cls == CLS_CURTAIN or cls == CLS_WINDOW:
        rate = Float32(1450.0)
    elif cls == CLS_DUCT:
        rate = Float32(680.0)
    elif cls == CLS_PIPE:
        rate = Float32(1920.0)
    elif cls == CLS_CABLE:
        rate = Float32(1150.0)
    elif cls == CLS_EQUIP:
        rate = Float32(4200.0)
    elif cls == CLS_STAIR:
        rate = Float32(1650.0)
    var base_cost = max(Float32(180.0), vol * rate + area * Float32(32.0))

    # 6D Embodied Carbon A1-A3 (kgCO2e) using ICE v3 / EPD material emission factors
    var co2_m3 = Float32(320.0)
    var co2_m2 = Float32(0.0)
    if cls == CLS_BEAM or cls == CLS_COLUMN:
        co2_m3 = Float32(11800.0)
    elif cls == CLS_SLAB or cls == CLS_FOOTING or cls == CLS_ROOF:
        co2_m3 = Float32(345.0)
    elif cls == CLS_CURTAIN or cls == CLS_WINDOW:
        co2_m3 = Float32(0.0)
        co2_m2 = Float32(185.0)
    elif cls == CLS_DUCT:
        co2_m3 = Float32(1420.0)
    elif cls == CLS_PIPE:
        co2_m3 = Float32(2250.0)
    elif cls == CLS_CABLE:
        co2_m3 = Float32(1680.0)
    elif cls == CLS_EQUIP:
        co2_m3 = Float32(1950.0)
    elif cls == CLS_STAIR:
        co2_m3 = Float32(410.0)
    var base_carbon = max(Float32(25.0), vol * co2_m3 + area * co2_m2)

    # Apply active decarbonization scenario multipliers when carbon_scenario != 0
    var c_mult = Float32(1.0)
    var cost_mult = Float32(1.0)
    if carbon_scenario == 1:
        if cls == CLS_BEAM or cls == CLS_COLUMN:
            c_mult = Float32(0.32)
            cost_mult = Float32(1.04)
        elif cls == CLS_SLAB or cls == CLS_FOOTING or cls == CLS_WALL or cls == CLS_ROOF:
            c_mult = Float32(0.66)
            cost_mult = Float32(1.03)
        elif cls == CLS_CURTAIN or cls == CLS_WINDOW:
            c_mult = Float32(0.60)
            cost_mult = Float32(1.06)
        elif cls == CLS_DUCT or cls == CLS_PIPE:
            c_mult = Float32(0.75)
            cost_mult = Float32(1.02)
    elif carbon_scenario == 2:
        if cls == CLS_BEAM or cls == CLS_COLUMN:
            c_mult = Float32(0.18)
            cost_mult = Float32(1.09)
        elif cls == CLS_SLAB or cls == CLS_ROOF:
            c_mult = Float32(0.28)
            cost_mult = Float32(1.08)
        elif cls == CLS_WALL or cls == CLS_FOOTING:
            c_mult = Float32(0.62)
            cost_mult = Float32(1.03)
        elif cls == CLS_CURTAIN or cls == CLS_WINDOW:
            c_mult = Float32(0.55)
            cost_mult = Float32(1.06)

    elem_data[unsafe_offset=fo + 6] = vol
    elem_data[unsafe_offset=fo + 7] = area
    elem_data[unsafe_offset=fo + 8] = length
    elem_data[unsafe_offset=fo + 9] = base_cost * cost_mult
    elem_carbon[unsafe_offset=i] = base_carbon * c_mult
    elem_base_cost[unsafe_offset=i] = base_cost
    elem_base_carbon[unsafe_offset=i] = base_carbon


# ----------------------------------------------------------------------
# 2. Normalized Element AABB Editor
# ----------------------------------------------------------------------
def author_set_bounds[
    o_m: Origin,
    o_d: MutOrigin,
    o_c: MutOrigin,
    o_bc: MutOrigin,
    o_bcarb: MutOrigin,
](
    elem_meta: Pointer[Int32, o_m],
    elem_data: Pointer[Float32, o_d],
    elem_carbon: Pointer[Float32, o_c],
    elem_base_cost: Pointer[Float32, o_bc],
    elem_base_carbon: Pointer[Float32, o_bcarb],
    elem_count: Int32,
    idx: Int32,
    x0: Float32,
    y0: Float32,
    z0: Float32,
    x1: Float32,
    y1: Float32,
    z1: Float32,
    carbon_scenario: Int32 = 0,
) -> Int32:
    """Set element `idx`'s AABB to `(x0, y0, z0, x1, y1, z1)`, normalizing min/max with
    `>= 0.05 m` thickness per axis, and recompute 5D/6D quantities. Returns `1` on success.
    """
    var n = _clamp_count(elem_count)
    var i = Int(idx)
    if i < 0 or i >= n:
        return Int32(0)

    var min_t = Float32(0.05)
    var ax0 = min(x0, x1)
    var ax1 = max(x0, x1)
    var ay0 = min(y0, y1)
    var ay1 = max(y0, y1)
    var az0 = min(z0, z1)
    var az1 = max(z0, z1)

    if ax1 - ax0 < min_t:
        ax1 = ax0 + min_t
    if ay1 - ay0 < min_t:
        ay1 = ay0 + min_t
    if az1 - az0 < min_t:
        az1 = az0 + min_t

    var fo = i * 16
    elem_data[unsafe_offset=fo + 0] = ax0
    elem_data[unsafe_offset=fo + 1] = ay0
    elem_data[unsafe_offset=fo + 2] = az0
    elem_data[unsafe_offset=fo + 3] = ax1
    elem_data[unsafe_offset=fo + 4] = ay1
    elem_data[unsafe_offset=fo + 5] = az1

    author_recompute_quantities(
        elem_meta,
        elem_data,
        elem_carbon,
        elem_base_cost,
        elem_base_carbon,
        elem_count,
        idx,
        carbon_scenario,
    )
    return Int32(1)


# ----------------------------------------------------------------------
# 3. Non-Destructive Element Tombstone (Instant Undo Safe)
# ----------------------------------------------------------------------
def author_delete_elem[
    o_m: MutOrigin,
](
    elem_meta: Pointer[Int32, o_m],
    elem_count: Int32,
    idx: Int32,
) -> Int32:
    """Mark element `idx` as deleted (`phase = 999`, `clashFlag = 0`) without invalidating
    any other element indices, enabling instant O(1) Undo. Returns `1` on success.
    """
    var n = _clamp_count(elem_count)
    var i = Int(idx)
    if i < 0 or i >= n:
        return Int32(0)

    var mo = i * 12
    elem_meta[unsafe_offset=mo + 5] = PHASE_DELETED
    elem_meta[unsafe_offset=mo + 8] = Int32(0)
    return Int32(1)


# ----------------------------------------------------------------------
# 4. Parametric Revit Datum Level Elevation Propagation
# ----------------------------------------------------------------------
def author_shift_level_y[
    o_m: Origin,
    o_d: MutOrigin,
    o_c: MutOrigin,
    o_bc: MutOrigin,
    o_bcarb: MutOrigin,
](
    elem_meta: Pointer[Int32, o_m],
    elem_data: Pointer[Float32, o_d],
    elem_carbon: Pointer[Float32, o_c],
    elem_base_cost: Pointer[Float32, o_bc],
    elem_base_carbon: Pointer[Float32, o_bcarb],
    elem_count: Int32,
    old_y: Float32,
    new_y: Float32,
    tol: Float32 = 0.25,
    carbon_scenario: Int32 = 0,
) -> Int32:
    """Propagate a Revit Datum Level elevation change (`old_y -> new_y`) across all active
    elements (`phase < 900`), preserving slab/beam thicknesses while stretching columns,
    walls, curtain walls, stairs, and through-risers cleanly to the new elevation.
    Returns `modified_count`.
    """
    var dy = new_y - old_y
    if abs(dy) < Float32(1e-6):
        return Int32(0)

    var n = _clamp_count(elem_count)
    var t = max(Float32(0.01), tol)
    # Slab-soffit capture window (0.35 m at default tol=0.25) so beams/columns/curtain walls
    # terminating at the underside of a 0.28..0.30 m floor slab follow the level cleanly.
    var soffit_t = t * Float32(1.4)
    var min_h = Float32(0.05)
    var modified: Int32 = 0

    for i in range(n):
        var mo = i * 12
        var phase = elem_meta[unsafe_offset=mo + 5]
        if phase >= PHASE_ACTIVE_LIMIT:
            continue

        var cls = elem_meta[unsafe_offset=mo + 3]
        var fo = i * 16
        var min_y = elem_data[unsafe_offset=fo + 1]
        var max_y = elem_data[unsafe_offset=fo + 4]
        var h = max_y - min_y

        var changed = False
        var new_min_y = min_y
        var new_max_y = max_y

        if abs(min_y - old_y) <= t and abs(max_y - old_y) <= t:
            # Thin horizontal element lying directly on the datum level
            new_min_y = min_y + dy
            new_max_y = max_y + dy
            changed = True
        elif min_y >= old_y - t:
            # Upper storeys, slabs, beams, MEP ducts riding on or above the datum level
            new_min_y = min_y + dy
            new_max_y = max_y + dy
            changed = True
        elif (cls == CLS_SLAB or cls == CLS_ROOF) and abs(max_y - old_y) <= t and h <= Float32(0.65):
            # Floor deck slab whose top finish sits at old_y: shift rigidly to preserve thickness
            new_min_y = min_y + dy
            new_max_y = max_y + dy
            changed = True
        elif cls == CLS_BEAM and max_y <= old_y + t and max_y >= old_y - soffit_t and h <= Float32(1.2):
            # Structural framing beams directly under the moved floor slab: ride rigidly with deck
            new_min_y = min_y + dy
            new_max_y = max_y + dy
            changed = True
        elif abs(max_y - old_y) <= t:
            # Columns, walls, curtain walls, stairs spanning from below up to old_y: stretch maxY
            new_max_y = max(min_y + min_h, new_y)
            changed = True
        elif (
            (cls == CLS_COLUMN or cls == CLS_WALL or cls == CLS_CURTAIN or cls == CLS_STAIR)
            and max_y <= old_y + t
            and max_y >= old_y - soffit_t
            and min_y < old_y - soffit_t
        ):
            # Vertical members terminating at the slab soffit below old_y: stretch keeping soffit offset
            new_max_y = max(min_y + min_h, max_y + dy)
            changed = True
        elif (
            (cls == CLS_PIPE or cls == CLS_DUCT)
            and min_y < old_y - soffit_t
            and max_y > old_y + t
            and h > Float32(2.0)
        ):
            # Vertical multi-storey MEP risers passing through the datum level: stretch top with roof
            new_max_y = max(min_y + min_h, max_y + dy)
            changed = True

        if changed:
            elem_data[unsafe_offset=fo + 1] = new_min_y
            elem_data[unsafe_offset=fo + 4] = new_max_y
            author_recompute_quantities(
                elem_meta,
                elem_data,
                elem_carbon,
                elem_base_cost,
                elem_base_carbon,
                elem_count,
                Int32(i),
                carbon_scenario,
            )
            modified += 1

    return modified


# ----------------------------------------------------------------------
# 5. Parametric Revit Datum Grid Line Propagation
# ----------------------------------------------------------------------
def author_shift_grid_axis[
    o_m: Origin,
    o_d: MutOrigin,
    o_c: MutOrigin,
    o_bc: MutOrigin,
    o_bcarb: MutOrigin,
](
    elem_meta: Pointer[Int32, o_m],
    elem_data: Pointer[Float32, o_d],
    elem_carbon: Pointer[Float32, o_c],
    elem_base_cost: Pointer[Float32, o_bc],
    elem_base_carbon: Pointer[Float32, o_bcarb],
    elem_count: Int32,
    axis: Int32,
    old_pos: Float32,
    new_pos: Float32,
    tol: Float32 = 0.35,
    carbon_scenario: Int32 = 0,
) -> Int32:
    """Propagate a Revit Datum Grid Line shift (`axis: 0=X, 1=Z`, `old_pos -> new_pos`)
    across all active elements (`phase < 900`). Shifts grid-centered columns, footings,
    walls, parallel beams, and pipes rigidly while stretching beams, slabs, and walls
    whose start or end edge attaches to the grid line. Returns `modified_count`.
    """
    var d = new_pos - old_pos
    if abs(d) < Float32(1e-6):
        return Int32(0)

    var n = _clamp_count(elem_count)
    var t = max(Float32(0.01), tol)
    var min_t = Float32(0.05)
    var o0 = 0 if axis == 0 else 2
    var o1 = 3 if axis == 0 else 5
    var modified: Int32 = 0

    for i in range(n):
        var mo = i * 12
        var phase = elem_meta[unsafe_offset=mo + 5]
        if phase >= PHASE_ACTIVE_LIMIT:
            continue

        var cls = elem_meta[unsafe_offset=mo + 3]
        var fo = i * 16
        var c0 = elem_data[unsafe_offset=fo + o0]
        var c1 = elem_data[unsafe_offset=fo + o1]
        var mid = Float32(0.5) * (c0 + c1)
        var span = c1 - c0

        var changed = False
        var nc0 = c0
        var nc1 = c1

        var max_centered_span = Float32(2.5) if cls == CLS_FOOTING else Float32(1.2)
        if abs(mid - old_pos) <= t and span <= max_centered_span:
            # Columns, footings, parallel walls/beams, pipes centered on the grid line
            nc0 = c0 + d
            nc1 = c1 + d
            changed = True
        elif abs(c0 - old_pos) <= t and span > Float32(1.2):
            # Beams, slabs, walls whose start edge attaches to the grid line
            nc0 = min(c1 - min_t, c0 + d)
            changed = True
        elif abs(c1 - old_pos) <= t and span > Float32(1.2):
            # Beams, slabs, walls whose end edge attaches to the grid line
            nc1 = max(c0 + min_t, c1 + d)
            changed = True

        if changed:
            elem_data[unsafe_offset=fo + o0] = nc0
            elem_data[unsafe_offset=fo + o1] = nc1
            author_recompute_quantities(
                elem_meta,
                elem_data,
                elem_carbon,
                elem_base_cost,
                elem_base_carbon,
                elem_count,
                Int32(i),
                carbon_scenario,
            )
            modified += 1

    return modified


# ----------------------------------------------------------------------
# 6. Revit Smart Wall Snap & Corner L/T-Join
# ----------------------------------------------------------------------
def author_snap_wall_segment[
    o_m: Origin,
    o_d: Origin,
    o_out: MutOrigin,
](
    elem_meta: Pointer[Int32, o_m],
    elem_data: Pointer[Float32, o_d],
    elem_count: Int32,
    ax: Float32,
    az: Float32,
    bx: Float32,
    bz: Float32,
    storey: Int32,
    thickness: Float32,
    snap_rad: Float32,
    out6: Pointer[Float32, o_out],
) -> Int32:
    """Snap proposed wall segment `(ax, az) -> (bx, bz)` to existing active wall endpoints
    and centerlines on `storey` within `snap_rad`, enforce orthogonal alignment when
    `|dx| < 0.25` or `|dz| < 0.25`, and extend joined corners by `+0.5 * thickness` for
    flush mitered L/T-joins.

    Writes `[minX, minZ, maxX, maxZ, snappedStart, snappedEnd]` into `out6` and returns `1`.
    """
    var n = _clamp_count(elem_count)
    var thick = max(Float32(0.05), thickness)
    var half_t = Float32(0.5) * thick
    var rad = max(Float32(0.0), snap_rad)

    var sx = ax
    var sz = az
    var ex = bx
    var ez = bz
    var snapped_start = _snap_point_to_walls(elem_meta, elem_data, n, storey, ax, az, rad, sx, sz)
    var snapped_end = _snap_point_to_walls(elem_meta, elem_data, n, storey, bx, bz, rad, ex, ez)

    # Orthogonal snap when nearly horizontal or vertical (preserving anchored snapped end)
    var dx = ex - sx
    var dz = ez - sz
    var adx = abs(dx)
    var adz = abs(dz)
    var is_x_wall: Bool

    if adx < Float32(0.25) and adz >= adx:
        # Nearly vertical (Z-running) wall
        is_x_wall = False
        if snapped_start == 0 and snapped_end == 1:
            sx = ex
        else:
            ex = sx
    elif adz < Float32(0.25) and adx > adz:
        # Nearly horizontal (X-running) wall
        is_x_wall = True
        if snapped_start == 0 and snapped_end == 1:
            sz = ez
        else:
            ez = sz
    elif adx >= adz:
        # Primarily X-running wall
        is_x_wall = True
        if snapped_start == 0 and snapped_end == 1:
            sz = ez
        else:
            ez = sz
    else:
        # Primarily Z-running wall
        is_x_wall = False
        if snapped_start == 0 and snapped_end == 1:
            sx = ex
        else:
            ex = sx

    var min_x: Float32
    var min_z: Float32
    var max_x: Float32
    var max_z: Float32

    if is_x_wall:
        var z_ref = sz
        min_z = z_ref - half_t
        max_z = z_ref + half_t
        if sx <= ex:
            min_x = sx - (half_t if snapped_start == 1 else Float32(0.0))
            max_x = ex + (half_t if snapped_end == 1 else Float32(0.0))
        else:
            min_x = ex - (half_t if snapped_end == 1 else Float32(0.0))
            max_x = sx + (half_t if snapped_start == 1 else Float32(0.0))
        if max_x - min_x < thick:
            max_x = min_x + thick
    else:
        var x_ref = sx
        min_x = x_ref - half_t
        max_x = x_ref + half_t
        if sz <= ez:
            min_z = sz - (half_t if snapped_start == 1 else Float32(0.0))
            max_z = ez + (half_t if snapped_end == 1 else Float32(0.0))
        else:
            min_z = ez - (half_t if snapped_end == 1 else Float32(0.0))
            max_z = sz + (half_t if snapped_start == 1 else Float32(0.0))
        if max_z - min_z < thick:
            max_z = min_z + thick

    out6[unsafe_offset=0] = min_x
    out6[unsafe_offset=1] = min_z
    out6[unsafe_offset=2] = max_x
    out6[unsafe_offset=3] = max_z
    out6[unsafe_offset=4] = Float32(snapped_start)
    out6[unsafe_offset=5] = Float32(snapped_end)
    return Int32(1)
