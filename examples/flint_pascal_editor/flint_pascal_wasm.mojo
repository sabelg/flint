"""Flint Pascal Scan-to-BIM Editor — 100% Pure Mojo 1.3 Freestanding WASM32 Engine.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 kernel powering the live browser editor:
  1. True Parametric Architectural Mesh Generator (boolean door/window wall cutouts, pitched
     gable roofs, IBC riser/tread stairs, swept octagonal MEP pipes/ducts, skylights, solar
     panels, columns, beams, slabs) emitting WebGPU vertex/normal/color/index buffers + CAD edges.
  2. Multi-Room Arbitrary-Angle 2D RANSAC Scan-to-BIM Extractor (elevation histogram floor &
     ceiling detection, iterative RANSAC walls with mm RMSE, scan-hole doorway/window void
     detection, and interior column clustering) directly over up to 16,384 measured 3D scan points.
  3. Real-Time AECO/IBC/ADA & Hard MEP-vs-Structural 3D AABB Clash Validator.
"""

from std.math import abs, atan2, cos, max, min, sin, sqrt
from std.sys import size_of

comptime MAX_NODES: Int = 256
comptime NODE_STRIDE: Int = 16       # 16 float32 fields per node
comptime MAX_VERTS: Int = 65536
comptime MAX_INDICES: Int = 131072
comptime MAX_EDGE_VERTS: Int = 65536
comptime MAX_SCAN_PTS: Int = 16384
comptime MAX_DIAGS: Int = 128        # 4 int32s per diag: (severity, code, node_a, node_b)

# Node kinds (subset matching src/flint/bim/graph.mojo)
comptime K_SITE: Int = 0
comptime K_BUILDING: Int = 1
comptime K_LEVEL: Int = 2
comptime K_WALL: Int = 4
comptime K_SLAB: Int = 5
comptime K_CEILING: Int = 6
comptime K_ROOF: Int = 7
comptime K_SKYLIGHT: Int = 10
comptime K_COLUMN: Int = 11
comptime K_BEAM: Int = 12
comptime K_STAIR: Int = 14
comptime K_DOOR: Int = 17
comptime K_WINDOW: Int = 18
comptime K_HVAC: Int = 22
comptime K_DUCT: Int = 23
comptime K_PIPE: Int = 26
comptime K_SOLAR: Int = 30
comptime K_ROBOT: Int = 38
comptime K_SCAN: Int = 39
comptime K_FLOOR_WOOD: Int = 40
comptime K_FLOOR_TILE: Int = 41
comptime K_BED: Int = 42
comptime K_SOFA: Int = 43
comptime K_TABLE: Int = 44
comptime K_COUNTER: Int = 45
comptime K_BATH: Int = 46
comptime K_TREE: Int = 47
comptime K_CANOPY: Int = 48
comptime K_STOVE: Int = 49
comptime K_DECK: Int = 50
comptime K_BOULDER: Int = 51
comptime K_BIRCH: Int = 52
comptime K_LAMP: Int = 53

# Provenance tiers
comptime P_MEASURED: Int = 0
comptime P_INFERRED: Int = 1
comptime P_UNKNOWN: Int = 2
comptime P_PROPOSED: Int = 3

# Render color modes
comptime MODE_PBR: Int = 0
comptime MODE_PROVENANCE: Int = 1
comptime MODE_CLASH: Int = 2

# Diagnostic codes
comptime DC_INVALID_HOST: Int32 = 1
comptime DC_IBC_HEIGHT: Int32 = 2
comptime DC_IBC_DOOR_WIDTH: Int32 = 3
comptime DC_MEP_CLASH: Int32 = 4
comptime DC_SCAN_DRIFT: Int32 = 5

# Node buffer field offsets (NODE_STRIDE = 16 float32s):
# [0]=id, [1]=kind, [2]=host_id, [3]=provenance, [4]=x, [5]=y, [6]=z, [7]=yaw,
# [8]=sx, [9]=sy, [10]=sz, [11]=rmse_m, [12]=selected, [13]=clash, [14]=alive, [15]=level_id


struct PascalWasmState:
    var node_count: Int32
    var vert_count: Int32
    var idx_count: Int32
    var edge_vert_count: Int32
    var scan_pt_count: Int32
    var diag_count: Int32
    var ransac_walls_found: Int32
    var ransac_openings_found: Int32
    var ransac_mean_rmse_mm: Float32
    var render_mode: Int32
    var section_cut_y: Float32
    var cur_mat_id: Float32

    var nodes: Array[Float32, MAX_NODES * NODE_STRIDE]
    var pos: Array[Float32, MAX_VERTS * 3]
    var norm: Array[Float32, MAX_VERTS * 3]
    var rgba: Array[Float32, MAX_VERTS * 4]
    var mat_id: Array[Float32, MAX_VERTS]
    var indices: Array[UInt32, MAX_INDICES]
    var edge_pos: Array[Float32, MAX_EDGE_VERTS * 3]

    var scan_xyz: Array[Float32, MAX_SCAN_PTS * 3]
    var scan_rgba: Array[Float32, MAX_SCAN_PTS * 4]
    var diags: Array[Int32, MAX_DIAGS * 4]

    # Scratch arrays for RANSAC (zero heap)
    var cand_x: Array[Float32, MAX_SCAN_PTS]
    var cand_y: Array[Float32, MAX_SCAN_PTS]
    var cand_z: Array[Float32, MAX_SCAN_PTS]
    var cand_used: Array[UInt8, MAX_SCAN_PTS]
    var rem_idx: Array[Int32, MAX_SCAN_PTS]
    var inlier_u: Array[Float32, MAX_SCAN_PTS]
    var inlier_y: Array[Float32, MAX_SCAN_PTS]
    var hist: Array[Int32, 64]
    var low_hits: Array[Int32, 64]
    var mid_hits: Array[Int32, 64]
    var out_nodes: Array[Float32, 64 * NODE_STRIDE]
    var out_node_count: Int32


@always_inline
def _st(ptr: Int) -> Pointer[PascalWasmState, MutAnyOrigin]:
    return Pointer[PascalWasmState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _is_mep(k: Int) -> Bool:
    return (k >= 22 and k <= 29)


@always_inline
def _is_struct(k: Int) -> Bool:
    return k == K_WALL or k == K_COLUMN or k == K_BEAM or k == K_ROOF


def _add_edge(
    mut s: PascalWasmState,
    x0: Float32, y0: Float32, z0: Float32,
    x1: Float32, y1: Float32, z1: Float32,
):
    var ev = Int(s.edge_vert_count)
    if ev + 2 > MAX_EDGE_VERTS:
        return
    s.edge_pos[ev * 3 + 0] = x0; s.edge_pos[ev * 3 + 1] = y0; s.edge_pos[ev * 3 + 2] = z0
    s.edge_pos[(ev + 1) * 3 + 0] = x1; s.edge_pos[(ev + 1) * 3 + 1] = y1; s.edge_pos[(ev + 1) * 3 + 2] = z1
    s.edge_vert_count = Int32(ev + 2)


def _add_tri(
    mut s: PascalWasmState,
    x0: Float32, y0: Float32, z0: Float32,
    x1: Float32, y1: Float32, z1: Float32,
    x2: Float32, y2: Float32, z2: Float32,
    cr: Float32, cg: Float32, cb: Float32, ca: Float32,
):
    var vc = Int(s.vert_count)
    var ic = Int(s.idx_count)
    if vc + 3 > MAX_VERTS or ic + 3 > MAX_INDICES:
        return
    var e1x = x1 - x0; var e1y = y1 - y0; var e1z = z1 - z0
    var e2x = x2 - x0; var e2y = y2 - y0; var e2z = z2 - z0
    var nx = e1y * e2z - e1z * e2y
    var ny = e1z * e2x - e1x * e2z
    var nz = e1x * e2y - e1y * e2x
    var nl = sqrt(nx * nx + ny * ny + nz * nz)
    if nl > 1e-10:
        nx /= nl; ny /= nl; nz /= nl
    else:
        nx = 0.0; ny = 1.0; nz = 0.0

    s.pos[(vc + 0) * 3 + 0] = x0; s.pos[(vc + 0) * 3 + 1] = y0; s.pos[(vc + 0) * 3 + 2] = z0
    s.pos[(vc + 1) * 3 + 0] = x1; s.pos[(vc + 1) * 3 + 1] = y1; s.pos[(vc + 1) * 3 + 2] = z1
    s.pos[(vc + 2) * 3 + 0] = x2; s.pos[(vc + 2) * 3 + 1] = y2; s.pos[(vc + 2) * 3 + 2] = z2
    for k in range(3):
        s.norm[(vc + k) * 3 + 0] = nx
        s.norm[(vc + k) * 3 + 1] = ny
        s.norm[(vc + k) * 3 + 2] = nz
        s.rgba[(vc + k) * 4 + 0] = cr
        s.rgba[(vc + k) * 4 + 1] = cg
        s.rgba[(vc + k) * 4 + 2] = cb
        s.rgba[(vc + k) * 4 + 3] = ca
        s.mat_id[vc + k] = s.cur_mat_id
    s.indices[ic + 0] = UInt32(vc + 0)
    s.indices[ic + 1] = UInt32(vc + 1)
    s.indices[ic + 2] = UInt32(vc + 2)
    s.vert_count = Int32(vc + 3)
    s.idx_count = Int32(ic + 3)


def _add_quad(
    mut s: PascalWasmState,
    x0: Float32, y0: Float32, z0: Float32,
    x1: Float32, y1: Float32, z1: Float32,
    x2: Float32, y2: Float32, z2: Float32,
    x3: Float32, y3: Float32, z3: Float32,
    cr: Float32, cg: Float32, cb: Float32, ca: Float32,
):
    _add_tri(s, x0, y0, z0, x1, y1, z1, x2, y2, z2, cr, cg, cb, ca)
    _add_tri(s, x0, y0, z0, x2, y2, z2, x3, y3, z3, cr, cg, cb, ca)


def _add_oriented_box(
    mut s: PascalWasmState,
    cx: Float32, y0: Float32, cz: Float32, yaw: Float32,
    sx: Float32, sy: Float32, sz: Float32,
    cr: Float32, cg: Float32, cb: Float32, ca: Float32,
    emit_edges: Bool = True,
):
    var cy = s.section_cut_y
    if y0 >= cy:
        return
    var y1 = min(y0 + sy, cy)
    if y1 <= y0 + 1e-4:
        return
    var c = cos(yaw); var sn = sin(yaw)
    var hx = Float32(0.5) * sx; var hz = Float32(0.5) * sz
    var x0 = cx + (-hx) * c - (-hz) * sn; var z0 = cz + (-hx) * sn + (-hz) * c
    var x1 = cx + (hx) * c - (-hz) * sn;  var z1 = cz + (hx) * sn + (-hz) * c
    var x2 = cx + (hx) * c - (hz) * sn;   var z2 = cz + (hx) * sn + (hz) * c
    var x3 = cx + (-hx) * c - (hz) * sn;  var z3 = cz + (-hx) * sn + (hz) * c

    _add_quad(s, x0, y0, z0, x3, y0, z3, x2, y0, z2, x1, y0, z1, cr * 0.85, cg * 0.85, cb * 0.85, ca)
    _add_quad(s, x0, y1, z0, x1, y1, z1, x2, y1, z2, x3, y1, z3, cr, cg, cb, ca)
    _add_quad(s, x0, y0, z0, x1, y0, z1, x1, y1, z1, x0, y1, z0, cr * 0.96, cg * 0.96, cb * 0.96, ca)
    _add_quad(s, x1, y0, z1, x2, y0, z2, x2, y1, z2, x1, y1, z1, cr * 0.90, cg * 0.90, cb * 0.90, ca)
    _add_quad(s, x2, y0, z2, x3, y0, z3, x3, y1, z3, x2, y1, z2, cr * 0.94, cg * 0.94, cb * 0.94, ca)
    _add_quad(s, x3, y0, z3, x0, y0, z0, x0, y1, z0, x3, y1, z3, cr * 0.88, cg * 0.88, cb * 0.88, ca)

    if emit_edges:
        _add_edge(s, x0, y0, z0, x1, y0, z1); _add_edge(s, x1, y0, z1, x2, y0, z2)
        _add_edge(s, x2, y0, z2, x3, y0, z3); _add_edge(s, x3, y0, z3, x0, y0, z0)
        _add_edge(s, x0, y1, z0, x1, y1, z1); _add_edge(s, x1, y1, z1, x2, y1, z2)
        _add_edge(s, x2, y1, z2, x3, y1, z3); _add_edge(s, x3, y1, z3, x0, y1, z0)
        _add_edge(s, x0, y0, z0, x0, y1, z0); _add_edge(s, x1, y0, z1, x1, y1, z1)
        _add_edge(s, x2, y0, z2, x2, y1, z2); _add_edge(s, x3, y0, z3, x3, y1, z3)


def _node_rgba(
    kind: Int, prov: Int, selected: Bool, clash: Bool, mode: Int
) -> Tuple[Float32, Float32, Float32, Float32]:
    if selected:
        return (1.0, 0.85, 0.20, 1.0)
    if clash and (mode == MODE_CLASH or mode == MODE_PBR):
        return (0.95, 0.18, 0.22, 1.0)
    if mode == MODE_PROVENANCE:
        if prov == P_MEASURED: return (0.12, 0.82, 0.94, 1.0)
        if prov == P_INFERRED: return (0.96, 0.68, 0.20, 1.0)
        if prov == P_PROPOSED: return (0.22, 0.86, 0.54, 1.0)
        return (0.72, 0.44, 0.95, 1.0)
    if mode == MODE_CLASH:
        return (0.45, 0.48, 0.54, 0.72)

    if kind == K_WALL: return (0.94, 0.92, 0.87, 1.0)
    if kind == K_SLAB: return (0.82, 0.82, 0.80, 1.0)
    if kind == K_CEILING: return (0.95, 0.95, 0.93, 0.90)
    if kind == K_ROOF: return (0.58, 0.30, 0.24, 1.0)
    if kind == K_COLUMN or kind == K_BEAM: return (0.56, 0.60, 0.65, 1.0)
    if kind == K_DOOR: return (0.64, 0.45, 0.28, 1.0)
    if kind == K_WINDOW or kind == K_SKYLIGHT: return (0.54, 0.80, 0.95, 0.68)
    if kind == K_STAIR: return (0.80, 0.66, 0.48, 1.0)
    if kind == K_DUCT or kind == K_HVAC: return (0.28, 0.68, 0.90, 1.0)
    if kind == K_PIPE: return (0.88, 0.44, 0.26, 1.0)
    if kind == K_SOLAR: return (0.12, 0.25, 0.48, 1.0)
    if kind == K_ROBOT: return (0.96, 0.78, 0.16, 1.0)
    if kind == K_FLOOR_WOOD: return (0.84, 0.72, 0.54, 1.0)
    if kind == K_FLOOR_TILE: return (0.83, 0.86, 0.89, 1.0)
    if kind == K_BED: return (0.93, 0.91, 0.86, 1.0)
    if kind == K_SOFA: return (0.76, 0.69, 0.58, 1.0)
    if kind == K_TABLE: return (0.72, 0.54, 0.36, 1.0)
    if kind == K_COUNTER: return (0.90, 0.90, 0.88, 1.0)
    if kind == K_BATH: return (0.96, 0.97, 0.98, 1.0)
    if kind == K_TREE: return (0.26, 0.46, 0.24, 1.0)
    if kind == K_CANOPY: return (0.18, 0.35, 0.26, 1.0)
    if kind == K_STOVE: return (0.20, 0.26, 0.24, 1.0)
    if kind == K_DECK: return (0.56, 0.45, 0.35, 1.0)
    if kind == K_BOULDER: return (0.36, 0.37, 0.35, 1.0)
    if kind == K_BIRCH: return (0.64, 0.50, 0.22, 1.0)
    if kind == K_LAMP: return (1.0, 0.82, 0.48, 1.0)
    return (0.78, 0.78, 0.80, 1.0)


def _default_mat_id(kind: Int, sel: Bool, clash: Bool, mode: Int) -> Float32:
    if sel or clash or mode != MODE_PBR:
        return 12.0  # Clean studio highlight / Provenance / Clash override
    if kind == K_WALL or kind == K_CEILING: return 0.0        # Warm architectural stucco/plaster
    if kind == K_FLOOR_WOOD: return 1.0                       # Oak hardwood parquet planks
    if kind == K_FLOOR_TILE: return 2.0                       # Ceramic 0.40m grid tile + grout
    if kind == K_SLAB or kind == K_COLUMN or kind == K_BEAM: return 3.0  # Architectural concrete
    if kind == K_ROOF: return 4.0                             # Terracotta overlapping roof tiles
    if kind == K_DOOR or kind == K_STAIR or kind == K_TABLE: return 5.0  # Solid warm oak timber
    if kind == K_BED or kind == K_SOFA: return 6.0            # Woven linen / boucle fabric
    if kind == K_WINDOW or kind == K_SKYLIGHT: return 7.0     # Schlick Fresnel glazing
    if kind == K_COUNTER or kind == K_BATH: return 8.0        # Porcelain / quartz marble
    if kind == K_TREE: return 9.0                             # Dappled subsurface foliage
    if kind == K_SOLAR or kind == K_DUCT or kind == K_PIPE or kind == K_HVAC or kind == K_STOVE or kind == K_ROBOT: return 10.0  # Brushed metal / PV grid
    if kind == K_CANOPY: return 11.0                          # Standing-seam green canopy / shutters
    if kind == K_DECK: return 13.0                            # Weathered cedar lakeside boardwalk deck
    if kind == K_BOULDER: return 14.0                         # Mossy wet shoreline granite boulder
    if kind == K_LAMP: return 15.0                            # Warm emissive interior pendant glow
    return 0.0


@export("fp_state_size")
def fp_state_size() abi("C") -> Int32:
    return Int32(size_of[PascalWasmState]())


@export("fp_init")
def fp_init(ptr: Int) abi("C"):
    var s = _st(ptr)
    s[].node_count = 0
    s[].vert_count = 0
    s[].idx_count = 0
    s[].edge_vert_count = 0
    s[].scan_pt_count = 0
    s[].diag_count = 0
    s[].ransac_walls_found = 0
    s[].ransac_openings_found = 0
    s[].ransac_mean_rmse_mm = 0.0
    s[].render_mode = Int32(MODE_PBR)
    s[].section_cut_y = Float32(100.0)
    s[].cur_mat_id = Float32(0.0)
    s[].out_node_count = 0


@export("fp_nodes_ptr")
def fp_nodes_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].nodes[0]))


@export("fp_pos_ptr")
def fp_pos_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].pos[0]))


@export("fp_norm_ptr")
def fp_norm_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].norm[0]))


@export("fp_rgba_ptr")
def fp_rgba_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].rgba[0]))


@export("fp_mat_ptr")
def fp_mat_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].mat_id[0]))


@export("fp_idx_ptr")
def fp_idx_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].indices[0]))


@export("fp_edge_ptr")
def fp_edge_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].edge_pos[0]))


@export("fp_scan_xyz_ptr")
def fp_scan_xyz_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].scan_xyz[0]))


@export("fp_scan_rgba_ptr")
def fp_scan_rgba_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].scan_rgba[0]))


@export("fp_diags_ptr")
def fp_diags_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].diags[0]))


@export("fp_out_nodes_ptr")
def fp_out_nodes_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].out_nodes[0]))


@export("fp_set_counts")
def fp_set_counts(ptr: Int, node_count: Int32, render_mode: Int32, section_cut_y: Float32) abi("C"):
    var s = _st(ptr)
    s[].node_count = min(max(node_count, Int32(0)), Int32(MAX_NODES))
    s[].render_mode = render_mode
    s[].section_cut_y = section_cut_y


@export("fp_vert_count")
def fp_vert_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].vert_count


@export("fp_idx_count")
def fp_idx_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].idx_count


@export("fp_edge_vert_count")
def fp_edge_vert_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].edge_vert_count


@export("fp_scan_pt_count")
def fp_scan_pt_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].scan_pt_count


@export("fp_diag_count")
def fp_diag_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].diag_count


@export("fp_out_node_count")
def fp_out_node_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].out_node_count


@export("fp_ransac_rmse_mm")
def fp_ransac_rmse_mm(ptr: Int) abi("C") -> Float32:
    return _st(ptr)[].ransac_mean_rmse_mm


@export("fp_validate")
def fp_validate(ptr: Int) abi("C") -> Int32:
    """Validate IBC headroom, ADA door width, opening hosts, scan drift, and MEP-structural clashes."""
    var s = _st(ptr)
    var n = Int(s[].node_count)
    s[].diag_count = 0
    for i in range(n):
        s[].nodes[i * NODE_STRIDE + 13] = 0.0  # clear clash flag

    for i in range(n):
        var bi = i * NODE_STRIDE
        if s[].nodes[bi + 14] < 0.5:
            continue
        var nid = Int32(s[].nodes[bi + 0])
        var kind = Int(s[].nodes[bi + 1])
        var host_id = Int32(s[].nodes[bi + 2])
        var prov = Int(s[].nodes[bi + 3])
        var sx = s[].nodes[bi + 8]
        var sy = s[].nodes[bi + 9]
        var rmse = s[].nodes[bi + 11]

        if kind == K_DOOR or kind == K_WINDOW:
            var found_wall = False
            for j in range(n):
                var bj = j * NODE_STRIDE
                if s[].nodes[bj + 14] > 0.5 and Int32(s[].nodes[bj + 0]) == host_id and Int(s[].nodes[bj + 1]) == K_WALL:
                    found_wall = True
                    break
            if not found_wall and Int(s[].diag_count) < MAX_DIAGS:
                var d = Int(s[].diag_count)
                s[].diags[d * 4 + 0] = 2; s[].diags[d * 4 + 1] = DC_INVALID_HOST
                s[].diags[d * 4 + 2] = nid; s[].diags[d * 4 + 3] = host_id
                s[].diag_count = Int32(d + 1)

        if kind == K_DOOR and sx < Float32(0.81) and Int(s[].diag_count) < MAX_DIAGS:
            var d = Int(s[].diag_count)
            s[].diags[d * 4 + 0] = 2; s[].diags[d * 4 + 1] = DC_IBC_DOOR_WIDTH
            s[].diags[d * 4 + 2] = nid; s[].diags[d * 4 + 3] = -1
            s[].diag_count = Int32(d + 1)

        if (kind == K_WALL or kind == K_LEVEL) and sy < Float32(2.286) and Int(s[].diag_count) < MAX_DIAGS:
            var d = Int(s[].diag_count)
            s[].diags[d * 4 + 0] = 1; s[].diags[d * 4 + 1] = DC_IBC_HEIGHT
            s[].diags[d * 4 + 2] = nid; s[].diags[d * 4 + 3] = -1
            s[].diag_count = Int32(d + 1)

        if prov == P_INFERRED and rmse > Float32(0.05) and Int(s[].diag_count) < MAX_DIAGS:
            var d = Int(s[].diag_count)
            s[].diags[d * 4 + 0] = 1; s[].diags[d * 4 + 1] = DC_SCAN_DRIFT
            s[].diags[d * 4 + 2] = nid; s[].diags[d * 4 + 3] = -1
            s[].diag_count = Int32(d + 1)

    # Hard MEP vs Structural 3D AABB clashes
    for i in range(n):
        var bi = i * NODE_STRIDE
        if s[].nodes[bi + 14] < 0.5 or not _is_mep(Int(s[].nodes[bi + 1])):
            continue
        var ci = abs(cos(s[].nodes[bi + 7])); var si = abs(sin(s[].nodes[bi + 7]))
        var hxi = Float32(0.5) * (s[].nodes[bi + 8] * ci + s[].nodes[bi + 10] * si)
        var hzi = Float32(0.5) * (s[].nodes[bi + 8] * si + s[].nodes[bi + 10] * ci)
        var ax0 = s[].nodes[bi + 4] - hxi; var ax1 = s[].nodes[bi + 4] + hxi
        var ay0 = s[].nodes[bi + 5]; var ay1 = s[].nodes[bi + 5] + s[].nodes[bi + 9]
        var az0 = s[].nodes[bi + 6] - hzi; var az1 = s[].nodes[bi + 6] + hzi

        for j in range(n):
            var bj = j * NODE_STRIDE
            if s[].nodes[bj + 14] < 0.5 or not _is_struct(Int(s[].nodes[bj + 1])):
                continue
            var cj = abs(cos(s[].nodes[bj + 7])); var sj = abs(sin(s[].nodes[bj + 7]))
            var hxj = Float32(0.5) * (s[].nodes[bj + 8] * cj + s[].nodes[bj + 10] * sj)
            var hzj = Float32(0.5) * (s[].nodes[bj + 8] * sj + s[].nodes[bj + 10] * cj)
            var bx0 = s[].nodes[bj + 4] - hxj; var bx1 = s[].nodes[bj + 4] + hxj
            var by0 = s[].nodes[bj + 5]; var by1 = s[].nodes[bj + 5] + s[].nodes[bj + 9]
            var bz0 = s[].nodes[bj + 6] - hzj; var bz1 = s[].nodes[bj + 6] + hzj
            var tol = Float32(0.015)
            if ax0 + tol < bx1 and ax1 - tol > bx0 and ay0 + tol < by1 and ay1 - tol > by0 and az0 + tol < bz1 and az1 - tol > bz0:
                s[].nodes[bi + 13] = 1.0
                s[].nodes[bj + 13] = 1.0
                if Int(s[].diag_count) < MAX_DIAGS:
                    var d = Int(s[].diag_count)
                    s[].diags[d * 4 + 0] = 2; s[].diags[d * 4 + 1] = DC_MEP_CLASH
                    s[].diags[d * 4 + 2] = Int32(s[].nodes[bi + 0])
                    s[].diags[d * 4 + 3] = Int32(s[].nodes[bj + 0])
                    s[].diag_count = Int32(d + 1)
    return s[].diag_count


@export("fp_rebuild_mesh")
def fp_rebuild_mesh(ptr: Int) abi("C") -> Int32:
    """Build true architectural 3D geometry (boolean wall cutouts, pitched roofs, stairs, MEP)."""
    var s = _st(ptr)
    s[].vert_count = 0
    s[].idx_count = 0
    s[].edge_vert_count = 0
    var n = Int(s[].node_count)
    var mode = Int(s[].render_mode)

    for i in range(n):
        var bi = i * NODE_STRIDE
        if s[].nodes[bi + 14] < 0.5:
            continue
        var nid = Int32(s[].nodes[bi + 0])
        var kind = Int(s[].nodes[bi + 1])
        if kind == K_SITE or kind == K_BUILDING or kind == K_LEVEL or kind == K_SCAN:
            continue
        var prov = Int(s[].nodes[bi + 3])
        var x = s[].nodes[bi + 4]; var y = s[].nodes[bi + 5]; var z = s[].nodes[bi + 6]
        var yaw = s[].nodes[bi + 7]
        var sx = s[].nodes[bi + 8]; var sy = s[].nodes[bi + 9]; var sz = s[].nodes[bi + 10]
        var sel = s[].nodes[bi + 12] > 0.5
        var clash = s[].nodes[bi + 13] > 0.5
        var col = _node_rgba(kind, prov, sel, clash, mode)
        s[].cur_mat_id = _default_mat_id(kind, sel, clash, mode)

        if kind == K_WALL:
            # Collect up to 8 hosted openings on this wall for true boolean wall cutouts!
            var ou0 = Array[Float32, 8](fill=0.0)
            var ou1 = Array[Float32, 8](fill=0.0)
            var oy0 = Array[Float32, 8](fill=0.0)
            var oy1 = Array[Float32, 8](fill=0.0)
            var ocnt = 0
            var c = cos(yaw); var sn = sin(yaw)
            var hl = Float32(0.5) * sx
            for j in range(n):
                var bj = j * NODE_STRIDE
                if s[].nodes[bj + 14] < 0.5 or Int32(s[].nodes[bj + 2]) != nid:
                    continue
                var ok = Int(s[].nodes[bj + 1])
                if (ok != K_DOOR and ok != K_WINDOW) or ocnt >= 8:
                    continue
                var u_mid = (s[].nodes[bj + 4] - x) * c + (s[].nodes[bj + 6] - z) * sn
                var u0 = max(-hl + Float32(0.05), u_mid - Float32(0.5) * s[].nodes[bj + 8])
                var u1 = min(hl - Float32(0.05), u_mid + Float32(0.5) * s[].nodes[bj + 8])
                var v0 = max(Float32(0.0), s[].nodes[bj + 5] - y)
                var v1 = min(sy - Float32(0.05), s[].nodes[bj + 5] + s[].nodes[bj + 9] - y)
                if u1 > u0 + 0.05 and v1 > v0 + 0.05:
                    ou0[ocnt] = u0; ou1[ocnt] = u1; oy0[ocnt] = v0; oy1[ocnt] = v1
                    ocnt += 1
            # Sort openings along wall local u
            for a in range(1, ocnt):
                var ku0 = ou0[a]; var ku1 = ou1[a]; var ky0 = oy0[a]; var ky1 = oy1[a]
                var b = a - 1
                while b >= 0 and ou0[b] > ku0:
                    ou0[b + 1] = ou0[b]; ou1[b + 1] = ou1[b]; oy0[b + 1] = oy0[b]; oy1[b + 1] = oy1[b]
                    b -= 1
                ou0[b + 1] = ku0; ou1[b + 1] = ku1; oy0[b + 1] = ky0; oy1[b + 1] = ky1

            var cur = -hl
            for oi in range(ocnt):
                var u0 = max(cur, ou0[oi]); var u1 = max(u0, ou1[oi])
                if u0 > cur + 0.01:
                    var um = Float32(0.5) * (cur + u0)
                    _add_oriented_box(s[], x + um * c, y, z + um * sn, yaw, u0 - cur, sy, sz, col[0], col[1], col[2], col[3])
                if oy0[oi] > 0.02:
                    var um = Float32(0.5) * (u0 + u1)
                    _add_oriented_box(s[], x + um * c, y, z + um * sn, yaw, u1 - u0, oy0[oi], sz, col[0], col[1], col[2], col[3])
                if oy1[oi] < sy - 0.02:
                    var um = Float32(0.5) * (u0 + u1)
                    _add_oriented_box(s[], x + um * c, y + oy1[oi], z + um * sn, yaw, u1 - u0, sy - oy1[oi], sz, col[0], col[1], col[2], col[3])
                cur = u1
            if cur < hl - 0.01:
                var um = Float32(0.5) * (cur + hl)
                _add_oriented_box(s[], x + um * c, y, z + um * sn, yaw, hl - cur, sy, sz, col[0], col[1], col[2], col[3])

        elif kind == K_ROOF:
            if y < s[].section_cut_y:
                var c = cos(yaw); var sn = sin(yaw)
                var hx = Float32(0.5) * sx; var hz = Float32(0.5) * sz
                var ry = min(y + max(sy, Float32(1.1)), s[].section_cut_y)
                var x0 = x + (-hx) * c - (-hz) * sn; var z0 = z + (-hx) * sn + (-hz) * c
                var x1 = x + (hx) * c - (-hz) * sn;  var z1 = z + (hx) * sn + (-hz) * c
                var x2 = x + (hx) * c - (hz) * sn;   var z2 = z + (hx) * sn + (hz) * c
                var x3 = x + (-hx) * c - (hz) * sn;  var z3 = z + (-hx) * sn + (hz) * c
                var rx0 = x + (-hx) * c; var rz0 = z + (-hx) * sn
                var rx1 = x + (hx) * c;  var rz1 = z + (hx) * sn
                _add_quad(s[], x0, y, z0, x3, y, z3, x2, y, z2, x1, y, z1, col[0] * 0.78, col[1] * 0.78, col[2] * 0.78, col[3])
                _add_quad(s[], x0, y, z0, x1, y, z1, rx1, ry, rz1, rx0, ry, rz0, col[0], col[1], col[2], col[3])
                _add_quad(s[], x2, y, z2, x3, y, z3, rx0, ry, rz0, rx1, ry, rz1, col[0] * 0.92, col[1] * 0.92, col[2] * 0.92, col[3])
                _add_tri(s[], x3, y, z3, x0, y, z0, rx0, ry, rz0, col[0] * 0.86, col[1] * 0.86, col[2] * 0.86, col[3])
                _add_tri(s[], x1, y, z1, x2, y, z2, rx1, ry, rz1, col[0] * 0.86, col[1] * 0.86, col[2] * 0.86, col[3])
                _add_edge(s[], rx0, ry, rz0, rx1, ry, rz1)
                _add_edge(s[], x0, y, z0, x1, y, z1); _add_edge(s[], x2, y, z2, x3, y, z3)
                _add_edge(s[], x0, y, z0, rx0, ry, rz0); _add_edge(s[], x3, y, z3, rx0, ry, rz0)
                _add_edge(s[], x1, y, z1, rx1, ry, rz1); _add_edge(s[], x2, y, z2, rx1, ry, rz1)

        elif kind == K_STAIR:
            var steps = max(Int(sy / Float32(0.18)), 5)
            var sh = sy / Float32(steps); var sd = sx / Float32(steps)
            var c = cos(yaw); var sn = sin(yaw)
            var u0 = Float32(-0.5) * sx
            for k in range(steps):
                var um = u0 + (Float32(k) + Float32(0.5)) * sd
                _add_oriented_box(s[], x + um * c, y, z + um * sn, yaw, sd, Float32(k + 1) * sh, sz, col[0], col[1], col[2], col[3])

        elif kind == K_PIPE:
            var c = cos(yaw); var sn = sin(yaw)
            var hx = Float32(0.5) * sx; var r = Float32(0.5) * min(sy, sz)
            var cy_mid = y + Float32(0.5) * sy
            if y < s[].section_cut_y:
                for k in range(8):
                    var a0 = Float32(k) * Float32(6.2831853) / Float32(8.0)
                    var a1 = Float32(k + 1) * Float32(6.2831853) / Float32(8.0)
                    var ly0 = r * sin(a0); var lz0 = r * cos(a0)
                    var ly1 = r * sin(a1); var lz1 = r * cos(a1)
                    var p0x = x + (-hx) * c - lz0 * sn; var p0z = z + (-hx) * sn + lz0 * c
                    var p1x = x + (hx) * c - lz0 * sn;  var p1z = z + (hx) * sn + lz0 * c
                    var p2x = x + (hx) * c - lz1 * sn;  var p2z = z + (hx) * sn + lz1 * c
                    var p3x = x + (-hx) * c - lz1 * sn; var p3z = z + (-hx) * sn + lz1 * c
                    _add_quad(s[], p0x, cy_mid + ly0, p0z, p1x, cy_mid + ly0, p1z, p2x, cy_mid + ly1, p2z, p3x, cy_mid + ly1, p3z, col[0], col[1], col[2], col[3])

        elif kind == K_DOOR:
            _add_oriented_box(s[], x, y, z, yaw, sx * Float32(0.94), sy * Float32(0.98), Float32(0.055), col[0], col[1], col[2], col[3])
        elif kind == K_WINDOW:
            # Glazed pane + subtle window frame + dark-green exterior shutter accents
            s[].cur_mat_id = 7.0 if (mode == MODE_PBR and not sel and not clash) else 12.0
            _add_oriented_box(s[], x, y, z, yaw, sx * Float32(0.94), sy * Float32(0.94), Float32(0.04), col[0], col[1], col[2], col[3])
            var wc = cos(yaw); var wsn = sin(yaw)
            s[].cur_mat_id = 0.0 if (mode == MODE_PBR and not sel and not clash) else 12.0
            _add_oriented_box(s[], x, y, z, yaw, sx * Float32(1.02), Float32(0.06), Float32(0.24), Float32(0.92), Float32(0.91), Float32(0.88), Float32(1.0), False)
            if mode == MODE_PBR and sx >= Float32(1.0):
                s[].cur_mat_id = 11.0
                var sh_u = Float32(0.5) * sx + Float32(0.20)
                var sh_v = Float32(0.14)
                _add_oriented_box(s[], x - sh_u * wc - sh_v * wsn, y + Float32(0.04), z - sh_u * wsn + sh_v * wc, yaw, Float32(0.32), sy * Float32(0.94), Float32(0.045), Float32(0.17), Float32(0.35), Float32(0.25), Float32(1.0), False)
                _add_oriented_box(s[], x + sh_u * wc - sh_v * wsn, y + Float32(0.04), z + sh_u * wsn + sh_v * wc, yaw, Float32(0.32), sy * Float32(0.94), Float32(0.045), Float32(0.17), Float32(0.35), Float32(0.25), Float32(1.0), False)
        elif kind == K_FLOOR_WOOD or kind == K_FLOOR_TILE:
            _add_oriented_box(s[], x, y, z, yaw, sx, max(sy, Float32(0.03)), sz, col[0], col[1], col[2], col[3], False)
        elif kind == K_BED:
            var c = cos(yaw); var sn = sin(yaw)
            # Oak bed frame + crisp mattress + headboard + twin pillows + duvet
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 5.0
            _add_oriented_box(s[], x, y, z, yaw, sx, Float32(0.24), sz, Float32(0.66), Float32(0.49), Float32(0.32), Float32(1.0), False)
            var hb_u = Float32(-0.46) * sx
            _add_oriented_box(s[], x + hb_u * c, y, z + hb_u * sn, yaw, Float32(0.10), Float32(0.95), sz, Float32(0.58), Float32(0.42), Float32(0.26), Float32(1.0), False)
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 6.0
            _add_oriented_box(s[], x, y + Float32(0.24), z, yaw, sx * Float32(0.94), Float32(0.22), sz * Float32(0.94), col[0], col[1], col[2], col[3], False)
            var duv_u = Float32(0.14) * sx
            _add_oriented_box(s[], x + duv_u * c, y + Float32(0.44), z + duv_u * sn, yaw, sx * Float32(0.62), Float32(0.10), sz * Float32(0.92), Float32(0.84), Float32(0.77), Float32(0.66), Float32(1.0), False)
            var pil_u = Float32(-0.30) * sx; var pil_v = Float32(0.22) * sz
            _add_oriented_box(s[], x + pil_u * c - pil_v * sn, y + Float32(0.46), z + pil_u * sn + pil_v * c, yaw, Float32(0.38), Float32(0.12), sz * Float32(0.36), Float32(0.97), Float32(0.96), Float32(0.94), Float32(1.0), False)
            _add_oriented_box(s[], x + pil_u * c + pil_v * sn, y + Float32(0.46), z + pil_u * sn - pil_v * c, yaw, Float32(0.38), Float32(0.12), sz * Float32(0.36), Float32(0.97), Float32(0.96), Float32(0.94), Float32(1.0), False)
        elif kind == K_SOFA:
            var c = cos(yaw); var sn = sin(yaw)
            _add_oriented_box(s[], x, y, z, yaw, sx, Float32(0.40), sz, col[0], col[1], col[2], col[3], False)
            var bk_v = Float32(-0.38) * sz
            _add_oriented_box(s[], x - bk_v * sn, y + Float32(0.38), z + bk_v * c, yaw, sx, Float32(0.44), sz * Float32(0.24), col[0] * 0.90, col[1] * 0.90, col[2] * 0.90, col[3], False)
            var arm_u = Float32(0.45) * sx
            _add_oriented_box(s[], x - arm_u * c, y + Float32(0.34), z - arm_u * sn, yaw, sx * Float32(0.11), Float32(0.28), sz, col[0] * 0.88, col[1] * 0.88, col[2] * 0.88, col[3], False)
            _add_oriented_box(s[], x + arm_u * c, y + Float32(0.34), z + arm_u * sn, yaw, sx * Float32(0.11), Float32(0.28), sz, col[0] * 0.88, col[1] * 0.88, col[2] * 0.88, col[3], False)
        elif kind == K_TABLE:
            var c = cos(yaw); var sn = sin(yaw)
            var th = max(sy, Float32(0.74))
            _add_oriented_box(s[], x, y + th - Float32(0.07), z, yaw, sx, Float32(0.07), sz, col[0], col[1], col[2], col[3], False)
            var lx = Float32(0.42) * sx; var lz = Float32(0.40) * sz
            for sxi in range(-1, 2, 2):
                for szi in range(-1, 2, 2):
                    var lu = Float32(sxi) * lx; var lv = Float32(szi) * lz
                    _add_oriented_box(s[], x + lu * c - lv * sn, y, z + lu * sn + lv * c, yaw, Float32(0.07), th - Float32(0.07), Float32(0.07), col[0] * 0.78, col[1] * 0.78, col[2] * 0.78, col[3], False)
        elif kind == K_COUNTER:
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 5.0
            _add_oriented_box(s[], x, y, z, yaw, sx, max(sy - Float32(0.06), Float32(0.75)), sz, Float32(0.86), Float32(0.84), Float32(0.80), Float32(1.0), False)
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 8.0
            _add_oriented_box(s[], x, y + max(sy - Float32(0.06), Float32(0.75)), z, yaw, sx * Float32(1.02), Float32(0.06), sz * Float32(1.03), Float32(0.95), Float32(0.95), Float32(0.93), Float32(1.0), False)
        elif kind == K_BATH:
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 8.0
            _add_oriented_box(s[], x, y, z, yaw, sx, Float32(0.56), sz, col[0], col[1], col[2], col[3], False)
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 7.0
            _add_oriented_box(s[], x, y + Float32(0.50), z, yaw, sx * Float32(0.82), Float32(0.08), sz * Float32(0.76), Float32(0.68), Float32(0.86), Float32(0.94), Float32(0.85), False)
        elif kind == K_TREE:
            # Architectural timber trunk + 3 stacked organic foliage crowns
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 5.0
            _add_oriented_box(s[], x, y, z, yaw, Float32(0.24), sy * Float32(0.45), Float32(0.24), Float32(0.44), Float32(0.31), Float32(0.20), Float32(1.0), False)
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 9.0
            var r0 = max(sx, sz)
            _add_oriented_box(s[], x, y + sy * Float32(0.38), z, yaw, r0, sy * Float32(0.28), r0, col[0], col[1], col[2], Float32(1.0), False)
            _add_oriented_box(s[], x, y + sy * Float32(0.60), z, yaw + Float32(0.45), r0 * Float32(0.78), sy * Float32(0.26), r0 * Float32(0.78), col[0] * 1.12, col[1] * 1.12, col[2] * 1.05, Float32(1.0), False)
            _add_oriented_box(s[], x, y + sy * Float32(0.80), z, yaw + Float32(0.90), r0 * Float32(0.46), sy * Float32(0.22), r0 * Float32(0.46), col[0] * 1.22, col[1] * 1.22, col[2] * 1.10, Float32(1.0), False)
        elif kind == K_CANOPY:
            var c = cos(yaw); var sn = sin(yaw)
            var hx = Float32(0.5) * sx; var hz = Float32(0.5) * sz
            var ry = y + max(sy, Float32(0.55))
            var x0 = x + (-hx) * c - (-hz) * sn; var z0 = z + (-hx) * sn + (-hz) * c
            var x1 = x + (hx) * c - (-hz) * sn;  var z1 = z + (hx) * sn + (-hz) * c
            var x2 = x + (hx) * c - (hz) * sn;   var z2 = z + (hx) * sn + (hz) * c
            var x3 = x + (-hx) * c - (hz) * sn;  var z3 = z + (-hx) * sn + (hz) * c
            var rx0 = x + (-hx) * c; var rz0 = z + (-hx) * sn
            var rx1 = x + (hx) * c;  var rz1 = z + (hx) * sn
            _add_quad(s[], x0, y, z0, x1, y, z1, rx1, ry, rz1, rx0, ry, rz0, col[0], col[1], col[2], col[3])
            _add_quad(s[], x2, y, z2, x3, y, z3, rx0, ry, rz0, rx1, ry, rz1, col[0] * 0.90, col[1] * 0.90, col[2] * 0.90, col[3])
            _add_tri(s[], x3, y, z3, x0, y, z0, rx0, ry, rz0, col[0] * 0.85, col[1] * 0.85, col[2] * 0.85, col[3])
            _add_tri(s[], x1, y, z1, x2, y, z2, rx1, ry, rz1, col[0] * 0.85, col[1] * 0.85, col[2] * 0.85, col[3])
        elif kind == K_STOVE:
            _add_oriented_box(s[], x, y, z, yaw, sx, Float32(1.15), sz, col[0], col[1], col[2], col[3], False)
            _add_oriented_box(s[], x, y + Float32(1.15), z, yaw, Float32(0.18), Float32(1.55), Float32(0.18), Float32(0.16), Float32(0.18), Float32(0.20), Float32(1.0), False)
        elif kind == K_DECK:
            # Weathered cedar lakeside deck + supporting timber pilings extending into water
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 13.0
            _add_oriented_box(s[], x, y, z, yaw, sx, max(sy, Float32(0.16)), sz, col[0], col[1], col[2], col[3], False)
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 5.0
            var c = cos(yaw); var sn = sin(yaw)
            var px = Float32(0.42) * sx; var pz = Float32(0.42) * sz
            for sxi in range(-1, 2, 2):
                for szi in range(-1, 2, 2):
                    var lu = Float32(sxi) * px; var lv = Float32(szi) * pz
                    _add_oriented_box(s[], x + lu * c - lv * sn, y - Float32(0.75), z + lu * sn + lv * c, yaw, Float32(0.16), Float32(0.76), Float32(0.16), Float32(0.32), Float32(0.25), Float32(0.19), Float32(1.0), False)
        elif kind == K_BOULDER:
            # Stacked faceted mossy shoreline boulder cluster
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 14.0
            _add_oriented_box(s[], x, y, z, yaw, sx, sy * Float32(0.68), sz, col[0], col[1], col[2], Float32(1.0), False)
            _add_oriented_box(s[], x + sx * Float32(0.14), y + sy * Float32(0.36), z - sz * Float32(0.08), yaw + Float32(0.55), sx * Float32(0.72), sy * Float32(0.56), sz * Float32(0.70), col[0] * 1.06, col[1] * 1.08, col[2] * 1.02, Float32(1.0), False)
            _add_oriented_box(s[], x - sx * Float32(0.22), y + sy * Float32(0.06), z + sz * Float32(0.18), yaw + Float32(1.15), sx * Float32(0.55), sy * Float32(0.48), sz * Float32(0.58), col[0] * 0.92, col[1] * 0.96, col[2] * 0.90, Float32(1.0), False)
        elif kind == K_BIRCH:
            # Tall slender silver-bark birch trunk (mat 16 = true lenticel birch bark!) + layered autumn-gold foliage
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 16.0
            _add_oriented_box(s[], x, y, z, yaw, Float32(0.18), sy * Float32(0.72), Float32(0.18), Float32(0.86), Float32(0.85), Float32(0.81), Float32(1.0), False)
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 9.0
            var r0 = max(sx, sz)
            _add_oriented_box(s[], x + Float32(0.25), y + sy * Float32(0.50), z - Float32(0.18), yaw + Float32(0.25), r0 * Float32(0.95), sy * Float32(0.25), r0 * Float32(0.92), col[0], col[1], col[2], Float32(1.0), False)
            _add_oriented_box(s[], x - Float32(0.22), y + sy * Float32(0.68), z + Float32(0.16), yaw + Float32(0.75), r0 * Float32(0.82), sy * Float32(0.24), r0 * Float32(0.80), col[0] * 1.12, col[1] * 1.08, col[2] * 0.95, Float32(1.0), False)
            _add_oriented_box(s[], x, y + sy * Float32(0.84), z, yaw + Float32(1.25), r0 * Float32(0.55), sy * Float32(0.20), r0 * Float32(0.55), col[0] * 1.22, col[1] * 1.14, col[2] * 1.02, Float32(1.0), False)
        elif kind == K_LAMP:
            if mode == MODE_PBR and not sel and not clash: s[].cur_mat_id = 15.0
            _add_oriented_box(s[], x, y, z, yaw, sx, sy, sz, col[0], col[1], col[2], Float32(1.0), False)
        else:
            _add_oriented_box(s[], x, y, z, yaw, sx, sy, sz, col[0], col[1], col[2], col[3])

    return s[].idx_count


@export("fp_generate_demo_scan")
def fp_generate_demo_scan(ptr: Int) abi("C") -> Int32:
    """Synthesize a measured 10m x 3.2m x 7m multi-room MapAnything scan with real doorway/window voids."""
    var s = _st(ptr)
    var p = 0
    var rng: UInt64 = 0xA2F1C3D5E7B91234

    # Helper macro-like inline jitter in +/- 8 mm (realistic MapAnything metric noise)
    # 1. Floor (y=0.0) & Ceiling (y=3.2)
    for ix in range(32):
        var x = Float32(-5.0) + Float32(ix) * (Float32(10.0) / Float32(31.0))
        for iz in range(22):
            var z = Float32(-3.5) + Float32(iz) * (Float32(7.0) / Float32(21.0))
            if p + 2 >= MAX_SCAN_PTS:
                break
            rng = rng * UInt64(6364136223846793005) + UInt64(1)
            var jy = (Float32(Int((rng >> 32) & 0xFF)) / Float32(255.0) - Float32(0.5)) * Float32(0.014)
            s[].scan_xyz[p * 3 + 0] = x; s[].scan_xyz[p * 3 + 1] = jy; s[].scan_xyz[p * 3 + 2] = z
            s[].scan_rgba[p * 4 + 0] = 0.25; s[].scan_rgba[p * 4 + 1] = 0.85; s[].scan_rgba[p * 4 + 2] = 0.96; s[].scan_rgba[p * 4 + 3] = 0.9
            p += 1
            s[].scan_xyz[p * 3 + 0] = x; s[].scan_xyz[p * 3 + 1] = Float32(3.2) + jy; s[].scan_xyz[p * 3 + 2] = z
            s[].scan_rgba[p * 4 + 0] = 0.65; s[].scan_rgba[p * 4 + 1] = 0.88; s[].scan_rgba[p * 4 + 2] = 0.98; s[].scan_rgba[p * 4 + 3] = 0.65
            p += 1

    # 2. North (z=-3.5 with 1.1m entry door at x=0) & South (z=+3.5 with 1.8m window at x=-1.5)
    for iy in range(1, 16):
        var y = Float32(iy) * (Float32(3.2) / Float32(16.0))
        for ix in range(42):
            var x = Float32(-5.0) + Float32(ix) * (Float32(10.0) / Float32(41.0))
            # North wall doorway hole: x in [-0.55, 0.55], y < 2.15
            if not (abs(x) < 0.55 and y < 2.15) and p < MAX_SCAN_PTS:
                rng = rng * UInt64(6364136223846793005) + UInt64(1)
                var jz = (Float32(Int((rng >> 32) & 0xFF)) / Float32(255.0) - Float32(0.5)) * Float32(0.016)
                s[].scan_xyz[p * 3 + 0] = x; s[].scan_xyz[p * 3 + 1] = y; s[].scan_xyz[p * 3 + 2] = Float32(-3.5) + jz
                s[].scan_rgba[p * 4 + 0] = 0.16; s[].scan_rgba[p * 4 + 1] = 0.92; s[].scan_rgba[p * 4 + 2] = 0.98; s[].scan_rgba[p * 4 + 3] = 0.95
                p += 1
            # South wall window hole: x in [-2.4, -0.6], y in [0.95, 2.25]
            if not (x > -2.4 and x < -0.6 and y > 0.95 and y < 2.25) and p < MAX_SCAN_PTS:
                rng = rng * UInt64(6364136223846793005) + UInt64(1)
                var jz = (Float32(Int((rng >> 32) & 0xFF)) / Float32(255.0) - Float32(0.5)) * Float32(0.016)
                s[].scan_xyz[p * 3 + 0] = x; s[].scan_xyz[p * 3 + 1] = y; s[].scan_xyz[p * 3 + 2] = Float32(3.5) + jz
                s[].scan_rgba[p * 4 + 0] = 0.16; s[].scan_rgba[p * 4 + 1] = 0.92; s[].scan_rgba[p * 4 + 2] = 0.98; s[].scan_rgba[p * 4 + 3] = 0.95
                p += 1

    # 3. West (x=-5.0), East (x=+5.0 with 1.6m window at z=0), and Interior Partition (x=+0.8 with 1.0m doorway at z=+1.2)
    for iy in range(1, 16):
        var y = Float32(iy) * (Float32(3.2) / Float32(16.0))
        for iz in range(30):
            var z = Float32(-3.5) + Float32(iz) * (Float32(7.0) / Float32(29.0))
            if p < MAX_SCAN_PTS:
                s[].scan_xyz[p * 3 + 0] = Float32(-5.0); s[].scan_xyz[p * 3 + 1] = y; s[].scan_xyz[p * 3 + 2] = z
                s[].scan_rgba[p * 4 + 0] = 0.18; s[].scan_rgba[p * 4 + 1] = 0.88; s[].scan_rgba[p * 4 + 2] = 0.96; s[].scan_rgba[p * 4 + 3] = 0.95
                p += 1
            if not (abs(z) < 0.85 and y > 0.95 and y < 2.25) and p < MAX_SCAN_PTS:
                s[].scan_xyz[p * 3 + 0] = Float32(5.0); s[].scan_xyz[p * 3 + 1] = y; s[].scan_xyz[p * 3 + 2] = z
                s[].scan_rgba[p * 4 + 0] = 0.18; s[].scan_rgba[p * 4 + 1] = 0.88; s[].scan_rgba[p * 4 + 2] = 0.96; s[].scan_rgba[p * 4 + 3] = 0.95
                p += 1
            if not (abs(z - Float32(1.2)) < 0.55 and y < 2.15) and p < MAX_SCAN_PTS:
                s[].scan_xyz[p * 3 + 0] = Float32(0.8); s[].scan_xyz[p * 3 + 1] = y; s[].scan_xyz[p * 3 + 2] = z
                s[].scan_rgba[p * 4 + 0] = 0.28; s[].scan_rgba[p * 4 + 1] = 0.96; s[].scan_rgba[p * 4 + 2] = 0.88; s[].scan_rgba[p * 4 + 3] = 0.95
                p += 1

    # 4. Structural Column at (-2.0, y, -0.5)
    for iy in range(1, 16):
        var y = Float32(iy) * (Float32(3.2) / Float32(16.0))
        for k in range(6):
            if p >= MAX_SCAN_PTS:
                break
            var a = Float32(k) * Float32(1.0472)
            s[].scan_xyz[p * 3 + 0] = Float32(-2.0) + Float32(0.16) * cos(a)
            s[].scan_xyz[p * 3 + 1] = y
            s[].scan_xyz[p * 3 + 2] = Float32(-0.5) + Float32(0.16) * sin(a)
            s[].scan_rgba[p * 4 + 0] = 0.98; s[].scan_rgba[p * 4 + 1] = 0.78; s[].scan_rgba[p * 4 + 2] = 0.25; s[].scan_rgba[p * 4 + 3] = 1.0
            p += 1

    s[].scan_pt_count = Int32(p)
    return Int32(p)


def _emit_out_node(
    mut s: PascalWasmState,
    nid: Int32, kind: Int, host_id: Int32, prov: Int,
    x: Float32, y: Float32, z: Float32, yaw: Float32,
    sx: Float32, sy: Float32, sz: Float32, rmse_m: Float32,
):
    var idx = Int(s.out_node_count)
    if idx >= 64:
        return
    var b = idx * NODE_STRIDE
    s.out_nodes[b + 0] = Float32(nid)
    s.out_nodes[b + 1] = Float32(kind)
    s.out_nodes[b + 2] = Float32(host_id)
    s.out_nodes[b + 3] = Float32(prov)
    s.out_nodes[b + 4] = x; s.out_nodes[b + 5] = y; s.out_nodes[b + 6] = z
    s.out_nodes[b + 7] = yaw
    s.out_nodes[b + 8] = sx; s.out_nodes[b + 9] = sy; s.out_nodes[b + 10] = sz
    s.out_nodes[b + 11] = rmse_m
    s.out_nodes[b + 12] = 0.0; s.out_nodes[b + 13] = 0.0; s.out_nodes[b + 14] = 1.0; s.out_nodes[b + 15] = 1.0
    s.out_node_count = Int32(idx + 1)


@export("fp_run_ransac_scan_to_bim")
def fp_run_ransac_scan_to_bim(ptr: Int, start_id: Int32) abi("C") -> Int32:
    """Run multi-room iterative 2D RANSAC Scan-to-BIM + scan-hole opening detection in WASM."""
    var s = _st(ptr)
    var n = Int(s[].scan_pt_count)
    s[].out_node_count = 0
    s[].ransac_walls_found = 0
    s[].ransac_openings_found = 0
    s[].ransac_mean_rmse_mm = 0.0
    if n < 32:
        return 0

    var min_x: Float32 = 1e9; var max_x: Float32 = -1e9
    var min_y: Float32 = 1e9; var max_y: Float32 = -1e9
    var min_z: Float32 = 1e9; var max_z: Float32 = -1e9
    for i in range(n):
        var px = s[].scan_xyz[i * 3 + 0]; var py = s[].scan_xyz[i * 3 + 1]; var pz = s[].scan_xyz[i * 3 + 2]
        min_x = min(min_x, px); max_x = max(max_x, px)
        min_y = min(min_y, py); max_y = max(max_y, py)
        min_z = min(min_z, pz); max_z = max(max_z, pz)

    for b in range(64):
        s[].hist[b] = 0
    var span_y = max(max_y - min_y, Float32(0.2))
    for i in range(n):
        var b = min(max(Int(((s[].scan_xyz[i * 3 + 1] - min_y) / span_y) * Float32(63.0)), 0), 63)
        s[].hist[b] += 1

    var f_bin = 0; var f_cnt = Int32(-1)
    for b in range(20):
        if s[].hist[b] > f_cnt:
            f_cnt = s[].hist[b]; f_bin = b
    var c_bin = 63; var c_cnt = Int32(-1)
    for b in range(42, 64):
        if s[].hist[b] > c_cnt:
            c_cnt = s[].hist[b]; c_bin = b

    var floor_y = min_y + (Float32(f_bin) + Float32(0.5)) / Float32(64.0) * span_y
    var ceil_y = min_y + (Float32(c_bin) + Float32(0.5)) / Float32(64.0) * span_y
    var clear_h = max(ceil_y - floor_y, Float32(2.6))
    var cx = Float32(0.5) * (min_x + max_x); var cz = Float32(0.5) * (min_z + max_z)
    var wx_span = max(max_x - min_x, Float32(1.0)); var wz_span = max(max_z - min_z, Float32(1.0))

    var next_id = start_id
    # Floor Slab
    _emit_out_node(s[], next_id, K_SLAB, -1, P_INFERRED, cx, floor_y - Float32(0.20), cz, 0.0, wx_span + Float32(0.2), Float32(0.20), wz_span + Float32(0.2), Float32(0.008))
    next_id += 1

    # Gather mid-height candidate points
    var y_lo = floor_y + Float32(0.12) * clear_h
    var y_hi = floor_y + Float32(0.88) * clear_h
    var m = 0
    for i in range(n):
        var py = s[].scan_xyz[i * 3 + 1]
        if py >= y_lo and py <= y_hi:
            s[].cand_x[m] = s[].scan_xyz[i * 3 + 0]
            s[].cand_y[m] = py
            s[].cand_z[m] = s[].scan_xyz[i * 3 + 2]
            s[].cand_used[m] = UInt8(0)
            m += 1

    var rng: UInt64 = 0x517CC1B727220A95
    var tol = Float32(0.09)
    var sum_rmse: Float32 = 0.0
    var walls_n = 0
    var opens_n = 0

    for _ in range(8):
        var rn = 0
        for i in range(m):
            if s[].cand_used[i] == 0:
                s[].rem_idx[rn] = Int32(i)
                rn += 1
        if rn < 60:
            break

        var best_cnt = 0
        var bnx: Float32 = 0.0; var bnz: Float32 = 1.0; var bd: Float32 = 0.0
        for _ in range(140):
            rng = rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
            var ia = Int(s[].rem_idx[Int((rng >> 16) % UInt64(rn))])
            rng = rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
            var ib = Int(s[].rem_idx[Int((rng >> 16) % UInt64(rn))])
            var dx = s[].cand_x[ib] - s[].cand_x[ia]
            var dz = s[].cand_z[ib] - s[].cand_z[ia]
            var ln = sqrt(dx * dx + dz * dz)
            if ln < 0.4:
                continue
            var nx = -dz / ln; var nz = dx / ln
            var d_off = nx * s[].cand_x[ia] + nz * s[].cand_z[ia]
            var cnt = 0
            for k in range(rn):
                var idx = Int(s[].rem_idx[k])
                if abs(nx * s[].cand_x[idx] + nz * s[].cand_z[idx] - d_off) <= tol:
                    cnt += 1
            if cnt > best_cnt:
                best_cnt = cnt; bnx = nx; bnz = nz; bd = d_off

        if best_cnt < 60:
            break

        var tx = bnz; var tz = -bnx
        var min_u: Float32 = 1e9; var max_u: Float32 = -1e9
        var r2: Float32 = 0.0
        var in_n = 0
        for k in range(rn):
            var idx = Int(s[].rem_idx[k])
            var err = bnx * s[].cand_x[idx] + bnz * s[].cand_z[idx] - bd
            if abs(err) <= tol:
                s[].cand_used[idx] = UInt8(1)
                r2 += err * err
                var u = tx * s[].cand_x[idx] + tz * s[].cand_z[idx]
                s[].inlier_u[in_n] = u
                s[].inlier_y[in_n] = s[].cand_y[idx]
                in_n += 1
                min_u = min(min_u, u); max_u = max(max_u, u)

        var w_len = max_u - min_u
        if w_len < 1.0:
            continue
        var u_mid = Float32(0.5) * (min_u + max_u)
        var wx = bnx * bd + tx * u_mid
        var wz = bnz * bd + tz * u_mid
        var yaw = atan2(tz, tx)
        var rmse = sqrt(r2 / Float32(max(in_n, 1)))
        sum_rmse += rmse
        walls_n += 1
        var wid = next_id
        next_id += 1
        _emit_out_node(s[], wid, K_WALL, -1, P_INFERRED, wx, floor_y, wz, yaw, w_len, clear_h, Float32(0.20), rmse)

        # Scan-hole doorway & window void detection along wall length
        var nb = min(max(Int(w_len / Float32(0.30)), 6), 60)
        for b in range(nb):
            s[].low_hits[b] = 0
            s[].mid_hits[b] = 0
        for ii in range(in_n):
            var b = min(max(Int(((s[].inlier_u[ii] - min_u) / w_len) * Float32(nb)), 0), nb - 1)
            if s[].inlier_y[ii] < floor_y + Float32(0.92):
                s[].low_hits[b] += 1
            elif s[].inlier_y[ii] < floor_y + Float32(2.15):
                s[].mid_hits[b] += 1

        var b = 1
        while b < nb - 1:
            if s[].mid_hits[b] == 0:
                var b0 = b
                while b < nb - 1 and s[].mid_hits[b] == 0:
                    b += 1
                var gap_w = Float32(b - b0) / Float32(nb) * w_len
                if gap_w >= 0.75 and gap_w <= 2.40:
                    var gu = min_u + (Float32(b0 + b) * Float32(0.5) / Float32(nb)) * w_len
                    var ox = bnx * bd + tx * gu
                    var oz = bnz * bd + tz * gu
                    var low_s = Int32(0)
                    for g in range(b0, b):
                        low_s += s[].low_hits[g]
                    if low_s <= 1:
                        _emit_out_node(s[], next_id, K_DOOR, wid, P_INFERRED, ox, floor_y, oz, yaw, max(gap_w, Float32(0.95)), Float32(2.12), Float32(0.20), rmse)
                    else:
                        _emit_out_node(s[], next_id, K_WINDOW, wid, P_INFERRED, ox, floor_y + Float32(0.95), oz, yaw, gap_w, Float32(1.25), Float32(0.20), rmse)
                    next_id += 1
                    opens_n += 1
            else:
                b += 1

    # Remaining dense cluster -> interior column
    var csx: Float32 = 0.0; var csz: Float32 = 0.0; var ccnt = 0
    for i in range(m):
        if s[].cand_used[i] == 0:
            csx += s[].cand_x[i]; csz += s[].cand_z[i]; ccnt += 1
    if ccnt >= 16:
        _emit_out_node(s[], next_id, K_COLUMN, -1, P_INFERRED, csx / Float32(ccnt), floor_y, csz / Float32(ccnt), 0.0, Float32(0.36), clear_h, Float32(0.36), Float32(0.015))
        next_id += 1

    s[].ransac_walls_found = Int32(walls_n)
    s[].ransac_openings_found = Int32(opens_n)
    s[].ransac_mean_rmse_mm = (sum_rmse / Float32(max(walls_n, 1))) * Float32(1000.0)
    return s[].out_node_count
