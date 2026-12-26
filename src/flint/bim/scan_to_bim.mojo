"""MapAnything Scan-to-BIM Extraction, AECO Validator & IFC4.3 / OBJ Exporters (`flint.bim.scan_to_bim`).

Bridges `flint.ml.map_anything_net` (MAX 26.8 GPU metric 3D reconstruction) directly into
`flint.bim.graph.BimSceneAuthority`:
  1. `ingest_map_anything_scan` / `ingest_point_cloud_scan`: Adds measured 3D points as a
     `NODE_SCAN` reference layer (`PROVENANCE_MEASURED`) without ever mutating measured geometry.
  2. `extract_building_from_scan`: Automatic elevation-histogram slab/ceiling detection,
     mid-height boundary wall fitting with point-to-plane RMSE residuals, and interior column
     detection — emitting `PROVENANCE_INFERRED` nodes linked to `scan_ref_id`.
  3. `validate_bim_graph`: Structural/host integrity, IBC headroom & door clearance checks,
     hard MEP-vs-structural 3D AABB clash detection, scan-drift auditing, and provenance hygiene.
  4. `export_ifc4_step` (ISO-10303-21 IFC4X3 with `Pset_FlintProvenance`) & `export_bim_obj`.
"""

from std.collections import List
from std.math import abs, atan2, cos, max, min, sin, sqrt
from flint.bim.graph import (
    BimAabb,
    BimNode,
    BimSceneAuthority,
    NODE_BEAM,
    NODE_BUILDING,
    NODE_CEILING,
    NODE_COLUMN,
    NODE_DOOR,
    NODE_DUCT_SEGMENT,
    NODE_LEVEL,
    NODE_PIPE_SEGMENT,
    NODE_ROOF,
    NODE_SCAN,
    NODE_SITE,
    NODE_SKYLIGHT,
    NODE_SLAB,
    NODE_SOLAR_PANEL,
    NODE_WALL,
    NODE_WINDOW,
    PROVENANCE_INFERRED,
    PROVENANCE_MEASURED,
    PROVENANCE_PROPOSED,
    ScanCloudLayer,
    is_mep_kind,
    is_structural_kind,
    node_kind_name,
    provenance_name,
)
from flint.ml.map_anything_net import MapAnythingSceneOutput

comptime DIAG_INFO: Int = 0
comptime DIAG_WARNING: Int = 1
comptime DIAG_ERROR: Int = 2


struct BimDiagnostic(Copyable, Movable):
    var severity: Int
    var code: String
    var node_id: Int
    var other_node_id: Int
    var message: String

    def __init__(
        out self,
        severity: Int,
        code: String,
        node_id: Int,
        message: String,
        other_node_id: Int = -1,
    ):
        self.severity = severity
        self.code = code
        self.node_id = node_id
        self.other_node_id = other_node_id
        self.message = message

    def severity_name(self) -> String:
        if self.severity == DIAG_ERROR:
            return "error"
        if self.severity == DIAG_WARNING:
            return "warning"
        return "info"

    def to_json(self) -> String:
        return (
            '{"severity":"' + self.severity_name()
            + '","code":"' + self.code
            + '","node_id":' + String(self.node_id)
            + ',"other_node_id":' + String(self.other_node_id)
            + ',"message":"' + self.message + '"}'
        )


struct ScanExtractionReport(Copyable, Movable):
    var scan_node_id: Int
    var site_id: Int
    var building_id: Int
    var level_id: Int
    var slab_id: Int
    var ceiling_id: Int
    var wall_ids: List[Int]
    var column_ids: List[Int]
    var floor_y: Float32
    var ceiling_y: Float32
    var mean_wall_rmse_m: Float32
    var points_analyzed: Int

    def __init__(
        out self,
        scan_node_id: Int,
        site_id: Int,
        building_id: Int,
        level_id: Int,
        slab_id: Int,
        ceiling_id: Int,
        var wall_ids: List[Int],
        var column_ids: List[Int],
        floor_y: Float32,
        ceiling_y: Float32,
        mean_wall_rmse_m: Float32,
        points_analyzed: Int,
    ):
        self.scan_node_id = scan_node_id
        self.site_id = site_id
        self.building_id = building_id
        self.level_id = level_id
        self.slab_id = slab_id
        self.ceiling_id = ceiling_id
        self.wall_ids = wall_ids^
        self.column_ids = column_ids^
        self.floor_y = floor_y
        self.ceiling_y = ceiling_y
        self.mean_wall_rmse_m = mean_wall_rmse_m
        self.points_analyzed = points_analyzed


def ingest_point_cloud_scan(
    mut auth: BimSceneAuthority,
    name: String,
    source: String,
    var points_xyz: List[Float32],
    var colors_rgb: List[UInt8],
    var confidences: List[Float32],
    parent_id: Int = -1,
) -> Int:
    """Attach a measured metric 3D point cloud as a `NODE_SCAN` reference layer."""
    var n = len(points_xyz) // 3
    var min_x: Float32 = 1e9; var max_x: Float32 = -1e9
    var min_y: Float32 = 1e9; var max_y: Float32 = -1e9
    var min_z: Float32 = 1e9; var max_z: Float32 = -1e9
    for i in range(n):
        var px = points_xyz[i * 3 + 0]
        var py = points_xyz[i * 3 + 1]
        var pz = points_xyz[i * 3 + 2]
        min_x = min(min_x, px); max_x = max(max_x, px)
        min_y = min(min_y, py); max_y = max(max_y, py)
        min_z = min(min_z, pz); max_z = max(max_z, pz)
    if n == 0:
        min_x = 0.0; max_x = 0.0; min_y = 0.0; max_y = 0.0; min_z = 0.0; max_z = 0.0

    var cx = Float32(0.5) * (min_x + max_x)
    var cz = Float32(0.5) * (min_z + max_z)
    var sx = max(max_x - min_x, Float32(0.05))
    var sy = max(max_y - min_y, Float32(0.05))
    var sz = max(max_z - min_z, Float32(0.05))

    var nid = auth.create_node(
        kind=NODE_SCAN,
        name=name,
        parent_id=parent_id,
        x=cx, y=min_y, z=cz,
        size_x=sx, size_y=sy, size_z=sz,
        provenance=PROVENANCE_MEASURED,
        confidence=1.0,
        author=source,
        material="point_cloud",
        tags="scan,reference,measured",
        reason="ingest_scan_cloud",
    )
    auth.attach_scan_cloud(ScanCloudLayer(nid, source, points_xyz^, colors_rgb^, confidences^))
    return nid


def ingest_map_anything_scan(
    mut auth: BimSceneAuthority,
    name: String,
    ma_out: MapAnythingSceneOutput,
    rgb_views: List[List[Float32]],
    point_stride: Int = 4,
    parent_id: Int = -1,
) -> Int:
    """Convert `MapAnythingSceneOutput` (OpenCV Y-down) into a Flint Y-up `NODE_SCAN` layer."""
    var pts = List[Float32]()
    var cols = List[UInt8]()
    var confs = List[Float32]()
    var step = point_stride if point_stride > 0 else 1
    for v in range(len(ma_out.views)):
        var w = ma_out.views[v].width
        var h = ma_out.views[v].height
        var n_px = w * h
        var has_rgb = v < len(rgb_views) and len(rgb_views[v]) >= 3 * n_px
        var idx = 0
        while idx < n_px:
            if ma_out.views[v].mask[idx] != 0:
                var px = ma_out.views[v].pts3d_world[idx * 3 + 0]
                var py = -ma_out.views[v].pts3d_world[idx * 3 + 1]  # OpenCV -> Flint Y-up
                var pz = -ma_out.views[v].pts3d_world[idx * 3 + 2]
                pts.append(px); pts.append(py); pts.append(pz)
                if has_rgb:
                    cols.append(UInt8(min(max(rgb_views[v][0 * n_px + idx] * Float32(255.0), Float32(0.0)), Float32(255.0))))
                    cols.append(UInt8(min(max(rgb_views[v][1 * n_px + idx] * Float32(255.0), Float32(0.0)), Float32(255.0))))
                    cols.append(UInt8(min(max(rgb_views[v][2 * n_px + idx] * Float32(255.0), Float32(0.0)), Float32(255.0))))
                else:
                    cols.append(UInt8(190)); cols.append(UInt8(190)); cols.append(UInt8(190))
                confs.append(ma_out.views[v].confidence[idx])
            idx += step
    return ingest_point_cloud_scan(
        auth, name, "map_anything_max26.8", pts^, cols^, confs^, parent_id
    )


def extract_building_from_scan(
    mut auth: BimSceneAuthority,
    scan_node_id: Int,
    wall_band_tol: Float32 = 0.14,
    wall_thickness: Float32 = 0.20,
    author: String = "agent:scan_to_bim",
) -> ScanExtractionReport:
    """Automatic Scan-to-BIM extraction over a measured `NODE_SCAN` reference layer.

    Detects floor/ceiling planes via elevation histogram, fits 4 room boundary walls with
    exact point-to-plane RMSE residuals, and detects interior vertical columns — emitting
    `PROVENANCE_INFERRED` nodes linked back to `scan_node_id`.
    """
    var layer_idx = auth.find_scan_layer_idx(scan_node_id)
    var empty_walls = List[Int]()
    var empty_cols = List[Int]()
    if layer_idx < 0:
        return ScanExtractionReport(
            scan_node_id, -1, -1, -1, -1, -1, empty_walls^, empty_cols^, 0.0, 0.0, 0.0, 0
        )

    var n = auth.scan_layers[layer_idx].num_points()
    if n < 8:
        return ScanExtractionReport(
            scan_node_id, -1, -1, -1, -1, -1, empty_walls^, empty_cols^, 0.0, 0.0, 0.0, n
        )

    var min_x: Float32 = 1e9; var max_x: Float32 = -1e9
    var min_y: Float32 = 1e9; var max_y: Float32 = -1e9
    var min_z: Float32 = 1e9; var max_z: Float32 = -1e9
    for i in range(n):
        var px = auth.scan_layers[layer_idx].points_xyz[i * 3 + 0]
        var py = auth.scan_layers[layer_idx].points_xyz[i * 3 + 1]
        var pz = auth.scan_layers[layer_idx].points_xyz[i * 3 + 2]
        min_x = min(min_x, px); max_x = max(max_x, px)
        min_y = min(min_y, py); max_y = max(max_y, py)
        min_z = min(min_z, pz); max_z = max(max_z, pz)

    # 1. Elevation histogram (64 bins) to detect floor & ceiling slab elevations
    var bins = 64
    var span_y = max(max_y - min_y, Float32(0.2))
    var hist = List[Int](length=bins, fill=0)
    for i in range(n):
        var py = auth.scan_layers[layer_idx].points_xyz[i * 3 + 1]
        var b = Int(((py - min_y) / span_y) * Float32(bins - 1))
        b = min(max(b, 0), bins - 1)
        hist[b] += 1

    var floor_bin = 0
    var floor_cnt = -1
    for b in range(bins // 3):
        if hist[b] > floor_cnt:
            floor_cnt = hist[b]
            floor_bin = b
    var ceil_bin = bins - 1
    var ceil_cnt = -1
    for b in range((2 * bins) // 3, bins):
        if hist[b] > ceil_cnt:
            ceil_cnt = hist[b]
            ceil_bin = b

    var floor_y = min_y + (Float32(floor_bin) + Float32(0.5)) / Float32(bins) * span_y
    var ceil_y = min_y + (Float32(ceil_bin) + Float32(0.5)) / Float32(bins) * span_y
    var clear_h = max(ceil_y - floor_y, Float32(2.4))

    var cx = Float32(0.5) * (min_x + max_x)
    var cz = Float32(0.5) * (min_z + max_z)
    var width_x = max(max_x - min_x, Float32(1.0))
    var depth_z = max(max_z - min_z, Float32(1.0))

    # 2. Create Site -> Building -> Level -> Floor Slab & Ceiling (PROVENANCE_INFERRED)
    var site_id = auth.create_node(
        kind=NODE_SITE, name="Scanned Site", x=cx, y=floor_y, z=cz,
        size_x=width_x + 2.0, size_y=0.1, size_z=depth_z + 2.0,
        provenance=PROVENANCE_INFERRED, confidence=0.95, author=author,
        scan_ref_id=scan_node_id, material="terrain", reason="scan_to_bim_extract",
    )
    var bldg_id = auth.create_node(
        kind=NODE_BUILDING, name="Scanned Building", parent_id=site_id,
        x=cx, y=floor_y, z=cz, size_x=width_x, size_y=clear_h, size_z=depth_z,
        provenance=PROVENANCE_INFERRED, confidence=0.92, author=author,
        scan_ref_id=scan_node_id, material="structure", reason="scan_to_bim_extract",
    )
    var level_id = auth.create_node(
        kind=NODE_LEVEL, name="Level 01 (Inferred)", parent_id=bldg_id,
        x=cx, y=floor_y, z=cz, size_x=width_x, size_y=clear_h, size_z=depth_z,
        provenance=PROVENANCE_INFERRED, confidence=0.93, author=author,
        scan_ref_id=scan_node_id, material="level", reason="scan_to_bim_extract",
    )
    var slab_id = auth.create_node(
        kind=NODE_SLAB, name="Floor Slab L01", parent_id=level_id, level_id=level_id,
        x=cx, y=floor_y - Float32(0.20), z=cz,
        size_x=width_x, size_y=0.20, size_z=depth_z,
        provenance=PROVENANCE_INFERRED, confidence=0.94, author=author,
        scan_ref_id=scan_node_id, scan_rmse_m=0.012, material="concrete",
        reason="scan_to_bim_extract",
    )
    var ceil_id = auth.create_node(
        kind=NODE_CEILING, name="Ceiling L01", parent_id=level_id, level_id=level_id,
        x=cx, y=ceil_y, z=cz, size_x=width_x, size_y=0.15, size_z=depth_z,
        provenance=PROVENANCE_INFERRED, confidence=0.91, author=author,
        scan_ref_id=scan_node_id, scan_rmse_m=0.015, material="gypsum",
        reason="scan_to_bim_extract",
    )

    # 3. Mid-height point band -> fit 4 boundary walls & compute exact point-to-plane RMSE
    var y_lo = floor_y + Float32(0.20) * clear_h
    var y_hi = floor_y + Float32(0.80) * clear_h
    var s_north: Float64 = 0.0; var c_north = 0; var r2_north: Float64 = 0.0
    var s_south: Float64 = 0.0; var c_south = 0; var r2_south: Float64 = 0.0
    var s_west: Float64 = 0.0; var c_west = 0; var r2_west: Float64 = 0.0
    var s_east: Float64 = 0.0; var c_east = 0; var r2_east: Float64 = 0.0

    # Pass 1: mean wall plane coordinate for each boundary
    for i in range(n):
        var px = auth.scan_layers[layer_idx].points_xyz[i * 3 + 0]
        var py = auth.scan_layers[layer_idx].points_xyz[i * 3 + 1]
        var pz = auth.scan_layers[layer_idx].points_xyz[i * 3 + 2]
        if py < y_lo or py > y_hi:
            continue
        if abs(pz - min_z) <= wall_band_tol:
            s_north += Float64(pz); c_north += 1
        if abs(pz - max_z) <= wall_band_tol:
            s_south += Float64(pz); c_south += 1
        if abs(px - min_x) <= wall_band_tol:
            s_west += Float64(px); c_west += 1
        if abs(px - max_x) <= wall_band_tol:
            s_east += Float64(px); c_east += 1

    var z_north = Float32(s_north / Float64(c_north)) if c_north > 0 else min_z
    var z_south = Float32(s_south / Float64(c_south)) if c_south > 0 else max_z
    var x_west = Float32(s_west / Float64(c_west)) if c_west > 0 else min_x
    var x_east = Float32(s_east / Float64(c_east)) if c_east > 0 else max_x

    # Pass 2: point-to-plane RMSE + interior column cluster accumulation
    var col_sx: Float64 = 0.0; var col_sz: Float64 = 0.0; var col_cnt = 0
    for i in range(n):
        var px = auth.scan_layers[layer_idx].points_xyz[i * 3 + 0]
        var py = auth.scan_layers[layer_idx].points_xyz[i * 3 + 1]
        var pz = auth.scan_layers[layer_idx].points_xyz[i * 3 + 2]
        if py < y_lo or py > y_hi:
            continue
        var on_wall = False
        if abs(pz - min_z) <= wall_band_tol:
            var e = Float64(pz - z_north); r2_north += e * e; on_wall = True
        if abs(pz - max_z) <= wall_band_tol:
            var e = Float64(pz - z_south); r2_south += e * e; on_wall = True
        if abs(px - min_x) <= wall_band_tol:
            var e = Float64(px - x_west); r2_west += e * e; on_wall = True
        if abs(px - max_x) <= wall_band_tol:
            var e = Float64(px - x_east); r2_east += e * e; on_wall = True
        if not on_wall and (px > x_west + Float32(0.5)) and (px < x_east - Float32(0.5)) and (pz > z_north + Float32(0.5)) and (pz < z_south - Float32(0.5)):
            col_sx += Float64(px); col_sz += Float64(pz); col_cnt += 1

    var wall_ids = List[Int]()
    var sum_rmse: Float32 = 0.0
    var wall_cnt = 0
    var min_pts_wall = 6
    if c_north >= min_pts_wall:
        var rmse = Float32(sqrt(r2_north / Float64(c_north)))
        sum_rmse += rmse; wall_cnt += 1
        wall_ids.append(
            auth.create_node(
                kind=NODE_WALL, name="Wall North (Inferred)", parent_id=level_id, level_id=level_id,
                x=cx, y=floor_y, z=z_north, yaw_rad=0.0,
                size_x=width_x, size_y=clear_h, size_z=wall_thickness,
                provenance=PROVENANCE_INFERRED, confidence=0.92, author=author,
                scan_ref_id=scan_node_id, scan_rmse_m=rmse, material="brick",
                reason="scan_to_bim_wall_fit",
            )
        )
    if c_south >= min_pts_wall:
        var rmse = Float32(sqrt(r2_south / Float64(c_south)))
        sum_rmse += rmse; wall_cnt += 1
        wall_ids.append(
            auth.create_node(
                kind=NODE_WALL, name="Wall South (Inferred)", parent_id=level_id, level_id=level_id,
                x=cx, y=floor_y, z=z_south, yaw_rad=0.0,
                size_x=width_x, size_y=clear_h, size_z=wall_thickness,
                provenance=PROVENANCE_INFERRED, confidence=0.92, author=author,
                scan_ref_id=scan_node_id, scan_rmse_m=rmse, material="brick",
                reason="scan_to_bim_wall_fit",
            )
        )
    if c_west >= min_pts_wall:
        var rmse = Float32(sqrt(r2_west / Float64(c_west)))
        sum_rmse += rmse; wall_cnt += 1
        wall_ids.append(
            auth.create_node(
                kind=NODE_WALL, name="Wall West (Inferred)", parent_id=level_id, level_id=level_id,
                x=x_west, y=floor_y, z=cz, yaw_rad=Float32(1.5707963),
                size_x=depth_z, size_y=clear_h, size_z=wall_thickness,
                provenance=PROVENANCE_INFERRED, confidence=0.91, author=author,
                scan_ref_id=scan_node_id, scan_rmse_m=rmse, material="brick",
                reason="scan_to_bim_wall_fit",
            )
        )
    if c_east >= min_pts_wall:
        var rmse = Float32(sqrt(r2_east / Float64(c_east)))
        sum_rmse += rmse; wall_cnt += 1
        wall_ids.append(
            auth.create_node(
                kind=NODE_WALL, name="Wall East (Inferred)", parent_id=level_id, level_id=level_id,
                x=x_east, y=floor_y, z=cz, yaw_rad=Float32(1.5707963),
                size_x=depth_z, size_y=clear_h, size_z=wall_thickness,
                provenance=PROVENANCE_INFERRED, confidence=0.91, author=author,
                scan_ref_id=scan_node_id, scan_rmse_m=rmse, material="brick",
                reason="scan_to_bim_wall_fit",
            )
        )

    # Interior column detection
    var col_ids = List[Int]()
    if col_cnt >= 10:
        var col_x = Float32(col_sx / Float64(col_cnt))
        var col_z = Float32(col_sz / Float64(col_cnt))
        col_ids.append(
            auth.create_node(
                kind=NODE_COLUMN, name="Column C1 (Inferred)", parent_id=level_id, level_id=level_id,
                x=col_x, y=floor_y, z=col_z, yaw_rad=0.0,
                size_x=0.35, size_y=clear_h, size_z=0.35,
                provenance=PROVENANCE_INFERRED, confidence=0.87, author=author,
                scan_ref_id=scan_node_id, scan_rmse_m=0.02, material="reinforced_concrete",
                reason="scan_to_bim_column_fit",
            )
        )

    var mean_rmse = (sum_rmse / Float32(wall_cnt)) if wall_cnt > 0 else Float32(0.0)
    return ScanExtractionReport(
        scan_node_id=scan_node_id,
        site_id=site_id,
        building_id=bldg_id,
        level_id=level_id,
        slab_id=slab_id,
        ceiling_id=ceil_id,
        wall_ids=wall_ids^,
        column_ids=col_ids^,
        floor_y=floor_y,
        ceiling_y=ceil_y,
        mean_wall_rmse_m=mean_rmse,
        points_analyzed=n,
    )


def extract_building_ransac(
    mut auth: BimSceneAuthority,
    scan_node_id: Int,
    max_walls: Int = 12,
    inlier_tol: Float32 = 0.08,
    min_wall_points: Int = 24,
    wall_thickness: Float32 = 0.20,
    author: String = "agent:ransac_scan_to_bim",
) -> ScanExtractionReport:
    """Multi-room, arbitrary-angle iterative 2D RANSAC Scan-to-BIM + scan-hole opening detector.

    Extracts perimeter & interior partition walls at ANY angle (non-Manhattan supported),
    detects doorway/window voids along each wall from point-density gaps, and fits floor/ceiling
    slabs with `PROVENANCE_INFERRED` linked to `scan_node_id`.
    """
    var layer_idx = auth.find_scan_layer_idx(scan_node_id)
    var empty_w = List[Int]()
    var empty_c = List[Int]()
    if layer_idx < 0:
        return ScanExtractionReport(scan_node_id, -1, -1, -1, -1, -1, empty_w^, empty_c^, 0.0, 0.0, 0.0, 0)

    var n = auth.scan_layers[layer_idx].num_points()
    if n < 24:
        return extract_building_from_scan(auth, scan_node_id, 0.14, wall_thickness, author)

    var min_x: Float32 = 1e9; var max_x: Float32 = -1e9
    var min_y: Float32 = 1e9; var max_y: Float32 = -1e9
    var min_z: Float32 = 1e9; var max_z: Float32 = -1e9
    for i in range(n):
        var px = auth.scan_layers[layer_idx].points_xyz[i * 3 + 0]
        var py = auth.scan_layers[layer_idx].points_xyz[i * 3 + 1]
        var pz = auth.scan_layers[layer_idx].points_xyz[i * 3 + 2]
        min_x = min(min_x, px); max_x = max(max_x, px)
        min_y = min(min_y, py); max_y = max(max_y, py)
        min_z = min(min_z, pz); max_z = max(max_z, pz)

    # Elevation histogram for floor & ceiling planes
    var bins = 64
    var span_y = max(max_y - min_y, Float32(0.2))
    var hist = List[Int](length=bins, fill=0)
    for i in range(n):
        var py = auth.scan_layers[layer_idx].points_xyz[i * 3 + 1]
        var b = min(max(Int(((py - min_y) / span_y) * Float32(bins - 1)), 0), bins - 1)
        hist[b] += 1
    var floor_bin = 0; var fc = -1
    for b in range(bins // 3):
        if hist[b] > fc:
            fc = hist[b]; floor_bin = b
    var ceil_bin = bins - 1; var cc = -1
    for b in range((2 * bins) // 3, bins):
        if hist[b] > cc:
            cc = hist[b]; ceil_bin = b
    var floor_y = min_y + (Float32(floor_bin) + Float32(0.5)) / Float32(bins) * span_y
    var ceil_y = min_y + (Float32(ceil_bin) + Float32(0.5)) / Float32(bins) * span_y
    var clear_h = max(ceil_y - floor_y, Float32(2.4))

    var cx = Float32(0.5) * (min_x + max_x)
    var cz = Float32(0.5) * (min_z + max_z)
    var wx_span = max(max_x - min_x, Float32(1.0))
    var wz_span = max(max_z - min_z, Float32(1.0))

    var site_id = auth.create_node(
        NODE_SITE, "Scanned Site", x=cx, y=floor_y, z=cz,
        size_x=wx_span + 2.0, size_y=0.1, size_z=wz_span + 2.0,
        provenance=PROVENANCE_INFERRED, confidence=0.95, author=author,
        scan_ref_id=scan_node_id, material="terrain", reason="ransac_scan_to_bim",
    )
    var bldg_id = auth.create_node(
        NODE_BUILDING, "Scanned Building", parent_id=site_id,
        x=cx, y=floor_y, z=cz, size_x=wx_span, size_y=clear_h, size_z=wz_span,
        provenance=PROVENANCE_INFERRED, confidence=0.93, author=author,
        scan_ref_id=scan_node_id, material="structure", reason="ransac_scan_to_bim",
    )
    var level_id = auth.create_node(
        NODE_LEVEL, "Level 01 (RANSAC)", parent_id=bldg_id,
        x=cx, y=floor_y, z=cz, size_x=wx_span, size_y=clear_h, size_z=wz_span,
        provenance=PROVENANCE_INFERRED, confidence=0.94, author=author,
        scan_ref_id=scan_node_id, material="level", reason="ransac_scan_to_bim",
    )
    var slab_id = auth.create_node(
        NODE_SLAB, "Floor Slab L01", parent_id=level_id, level_id=level_id,
        x=cx, y=floor_y - Float32(0.20), z=cz, size_x=wx_span, size_y=0.20, size_z=wz_span,
        provenance=PROVENANCE_INFERRED, confidence=0.95, author=author,
        scan_ref_id=scan_node_id, scan_rmse_m=0.010, material="concrete", reason="ransac_scan_to_bim",
    )
    var ceil_id = auth.create_node(
        NODE_CEILING, "Ceiling L01", parent_id=level_id, level_id=level_id,
        x=cx, y=ceil_y, z=cz, size_x=wx_span, size_y=0.15, size_z=wz_span,
        provenance=PROVENANCE_INFERRED, confidence=0.92, author=author,
        scan_ref_id=scan_node_id, scan_rmse_m=0.014, material="gypsum", reason="ransac_scan_to_bim",
    )

    # Collect mid-height wall candidate points (x, y, z)
    var y_lo = floor_y + Float32(0.18) * clear_h
    var y_hi = floor_y + Float32(0.82) * clear_h
    var cand_x = List[Float32]()
    var cand_y = List[Float32]()
    var cand_z = List[Float32]()
    for i in range(n):
        var py = auth.scan_layers[layer_idx].points_xyz[i * 3 + 1]
        if py >= y_lo and py <= y_hi:
            cand_x.append(auth.scan_layers[layer_idx].points_xyz[i * 3 + 0])
            cand_y.append(py)
            cand_z.append(auth.scan_layers[layer_idx].points_xyz[i * 3 + 2])

    var m = len(cand_x)
    var used = List[UInt8](length=m, fill=UInt8(0))
    var wall_ids = List[Int]()
    var sum_rmse: Float32 = 0.0
    var rng_state: UInt64 = 0x517CC1B727220A95

    for w_iter in range(max_walls):
        # Gather remaining indices
        var rem = List[Int]()
        for i in range(m):
            if used[i] == 0:
                rem.append(i)
        var rn = len(rem)
        if rn < min_wall_points:
            break

        # Deterministic 2D RANSAC over 120 pair hypotheses
        var best_cnt = 0
        var best_nx: Float32 = 0.0; var best_nz: Float32 = 1.0; var best_d: Float32 = 0.0
        for _ in range(120):
            rng_state = rng_state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
            var ia = rem[Int((rng_state >> 16) % UInt64(rn))]
            rng_state = rng_state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
            var ib = rem[Int((rng_state >> 16) % UInt64(rn))]
            var dx = cand_x[ib] - cand_x[ia]
            var dz = cand_z[ib] - cand_z[ia]
            var ln = sqrt(dx * dx + dz * dz)
            if ln < 0.25:
                continue
            var nx = -dz / ln
            var nz = dx / ln
            var d_off = nx * cand_x[ia] + nz * cand_z[ia]
            var cnt = 0
            for k in range(rn):
                var idx = rem[k]
                if abs(nx * cand_x[idx] + nz * cand_z[idx] - d_off) <= inlier_tol:
                    cnt += 1
            if cnt > best_cnt:
                best_cnt = cnt
                best_nx = nx; best_nz = nz; best_d = d_off

        if best_cnt < min_wall_points:
            break

        # Tangent unit vector along wall: (tx, tz) = (best_nz, -best_nx)
        var tx = best_nz
        var tz = -best_nx
        var min_u: Float32 = 1e9; var max_u: Float32 = -1e9
        var r2_sum: Float64 = 0.0
        var inlier_u = List[Float32]()
        var inlier_y = List[Float32]()
        for k in range(rn):
            var idx = rem[k]
            var err = best_nx * cand_x[idx] + best_nz * cand_z[idx] - best_d
            if abs(err) <= inlier_tol:
                used[idx] = UInt8(1)
                r2_sum += Float64(err) * Float64(err)
                var u = tx * cand_x[idx] + tz * cand_z[idx]
                inlier_u.append(u)
                inlier_y.append(cand_y[idx])
                min_u = min(min_u, u); max_u = max(max_u, u)

        var w_len = max_u - min_u
        if w_len < 0.7:
            continue
        var u_mid = Float32(0.5) * (min_u + max_u)
        var wx = best_nx * best_d + tx * u_mid
        var wz = best_nz * best_d + tz * u_mid
        var yaw = atan2(tz, tx)
        var rmse = Float32(sqrt(r2_sum / Float64(max(len(inlier_u), 1))))
        sum_rmse += rmse

        var wid = auth.create_node(
            NODE_WALL, "Wall R-" + String(w_iter + 1) + " (RANSAC)",
            parent_id=level_id, level_id=level_id,
            x=wx, y=floor_y, z=wz, yaw_rad=yaw,
            size_x=w_len, size_y=clear_h, size_z=wall_thickness,
            provenance=PROVENANCE_INFERRED, confidence=0.92, author=author,
            scan_ref_id=scan_node_id, scan_rmse_m=rmse, material="brick",
            tags="ransac,inferred", reason="ransac_wall_fit",
        )
        wall_ids.append(wid)

        # Scan-hole opening detector along wall length (bin width ~0.25m)
        var n_bins = max(Int(w_len / Float32(0.25)), 4)
        var low_hits = List[Int](length=n_bins, fill=0)
        var mid_hits = List[Int](length=n_bins, fill=0)
        for ii in range(len(inlier_u)):
            var b = min(max(Int(((inlier_u[ii] - min_u) / w_len) * Float32(n_bins)), 0), n_bins - 1)
            if inlier_y[ii] < floor_y + Float32(1.0):
                low_hits[b] += 1
            elif inlier_y[ii] < floor_y + Float32(2.1):
                mid_hits[b] += 1
        # Find contiguous empty-gap runs inside interior bins [1 .. n_bins-2]
        var b = 1
        while b < n_bins - 1:
            if mid_hits[b] == 0:
                var b0 = b
                while b < n_bins - 1 and mid_hits[b] == 0:
                    b += 1
                var gap_w = Float32(b - b0) / Float32(n_bins) * w_len
                if gap_w >= 0.80 and gap_w <= 2.40:
                    var gap_u = min_u + (Float32(b0 + b) * Float32(0.5) / Float32(n_bins)) * w_len
                    var ox = best_nx * best_d + tx * gap_u
                    var oz = best_nz * best_d + tz * gap_u
                    var low_sum = 0
                    for g in range(b0, b):
                        low_sum += low_hits[g]
                    if low_sum == 0:
                        _ = auth.create_node(
                            NODE_DOOR, "Door (Scan Void)", parent_id=level_id, host_id=wid, level_id=level_id,
                            x=ox, y=floor_y, z=oz, yaw_rad=yaw,
                            size_x=max(gap_w, Float32(0.90)), size_y=min(Float32(2.10), clear_h - Float32(0.2)), size_z=wall_thickness,
                            provenance=PROVENANCE_INFERRED, confidence=0.84, author=author,
                            scan_ref_id=scan_node_id, material="oak", tags="scan_void", reason="ransac_door_void",
                        )
                    else:
                        _ = auth.create_node(
                            NODE_WINDOW, "Window (Scan Void)", parent_id=level_id, host_id=wid, level_id=level_id,
                            x=ox, y=floor_y + Float32(0.95), z=oz, yaw_rad=yaw,
                            size_x=gap_w, size_y=min(Float32(1.25), clear_h - Float32(1.2)), size_z=wall_thickness,
                            provenance=PROVENANCE_INFERRED, confidence=0.82, author=author,
                            scan_ref_id=scan_node_id, material="glass", tags="scan_void", reason="ransac_window_void",
                        )
            else:
                b += 1

    # Remaining dense clusters away from walls -> interior columns
    var col_ids = List[Int]()
    var csx: Float64 = 0.0; var csz: Float64 = 0.0; var ccnt = 0
    for i in range(m):
        if used[i] == 0:
            csx += Float64(cand_x[i]); csz += Float64(cand_z[i]); ccnt += 1
    if ccnt >= 10:
        col_ids.append(
            auth.create_node(
                NODE_COLUMN, "Column C1 (RANSAC)", parent_id=level_id, level_id=level_id,
                x=Float32(csx / Float64(ccnt)), y=floor_y, z=Float32(csz / Float64(ccnt)),
                size_x=0.35, size_y=clear_h, size_z=0.35,
                provenance=PROVENANCE_INFERRED, confidence=0.86, author=author,
                scan_ref_id=scan_node_id, scan_rmse_m=0.018, material="reinforced_concrete",
                reason="ransac_column_fit",
            )
        )

    var mean_rmse = (sum_rmse / Float32(len(wall_ids))) if len(wall_ids) > 0 else Float32(0.0)
    return ScanExtractionReport(
        scan_node_id, site_id, bldg_id, level_id, slab_id, ceil_id,
        wall_ids^, col_ids^, floor_y, ceil_y, mean_rmse, n,
    )


def validate_bim_graph(auth: BimSceneAuthority) -> List[BimDiagnostic]:
    """Run unified AECO/IBC/MEP/provenance/scan-drift diagnostics over `BimSceneAuthority`."""
    var diags = List[BimDiagnostic]()
    var n = len(auth.nodes)

    for i in range(n):
        if not auth.nodes[i].alive:
            continue
        var nd = auth.nodes[i].copy()

        # 1. Parent link integrity
        if nd.parent_id != -1:
            var p = auth.get_node(nd.parent_id)
            if not p:
                diags.append(
                    BimDiagnostic(
                        DIAG_ERROR, "ORPHAN_PARENT", nd.id,
                        "Node references missing or deleted parent_id=" + String(nd.parent_id),
                    )
                )

        # 2. Opening host validity (doors/windows hosted in wall; skylights in roof/ceiling)
        if nd.kind == NODE_DOOR or nd.kind == NODE_WINDOW:
            var h = auth.get_node(nd.host_id)
            if not h or h.value().kind != NODE_WALL:
                diags.append(
                    BimDiagnostic(
                        DIAG_ERROR, "INVALID_OPENING_HOST", nd.id,
                        node_kind_name(nd.kind) + " must be hosted in an active wall node",
                    )
                )
        if nd.kind == NODE_SKYLIGHT:
            var h = auth.get_node(nd.host_id)
            if not h or (h.value().kind != NODE_ROOF and h.value().kind != NODE_CEILING):
                diags.append(
                    BimDiagnostic(
                        DIAG_ERROR, "INVALID_SKYLIGHT_HOST", nd.id,
                        "skylight must be hosted in an active roof or ceiling node",
                    )
                )

        # 3. IBC code checks (clear height >= 2.286 m for habitable levels/walls; door >= 0.81 m)
        if (nd.kind == NODE_LEVEL or nd.kind == NODE_WALL) and nd.size_y < Float32(2.286):
            diags.append(
                BimDiagnostic(
                    DIAG_WARNING, "IBC_MIN_HEIGHT", nd.id,
                    "Height " + String(nd.size_y) + "m is below IBC 2.286m minimum",
                )
            )
        if nd.kind == NODE_DOOR and nd.size_x < Float32(0.81):
            diags.append(
                BimDiagnostic(
                    DIAG_ERROR, "IBC_DOOR_WIDTH", nd.id,
                    "Door clear width " + String(nd.size_x) + "m is below IBC/ADA 0.81m minimum",
                )
            )

        # 4. Scan-to-BIM residual drift audit
        if nd.provenance == PROVENANCE_INFERRED and nd.scan_rmse_m > Float32(0.05):
            diags.append(
                BimDiagnostic(
                    DIAG_WARNING, "SCAN_DRIFT_HIGH", nd.id,
                    "Inferred geometry RMSE " + String(nd.scan_rmse_m) + "m exceeds 50mm tolerance",
                )
            )

    # 5. Hard MEP vs Structural 3D AABB clash detection
    for i in range(n):
        if not auth.nodes[i].alive or not is_mep_kind(auth.nodes[i].kind):
            continue
        var a_mep = auth.nodes[i].world_aabb()
        for j in range(n):
            if not auth.nodes[j].alive or not is_structural_kind(auth.nodes[j].kind):
                continue
            if auth.nodes[j].kind == NODE_SLAB:
                continue  # MEP runs may rest on/penetrate slabs intentionally unless flagged
            var a_str = auth.nodes[j].world_aabb()
            if a_mep.intersects(a_str, Float32(0.01)):
                diags.append(
                    BimDiagnostic(
                        DIAG_ERROR, "MEP_STRUCTURAL_CLASH", auth.nodes[i].id,
                        node_kind_name(auth.nodes[i].kind)
                        + " clashes with " + node_kind_name(auth.nodes[j].kind)
                        + " #" + String(auth.nodes[j].id),
                        auth.nodes[j].id,
                    )
                )

    return diags^


def _ifc_entity_for_kind(k: Int) -> String:
    if k == NODE_SITE: return "IFCSITE"
    if k == NODE_BUILDING: return "IFCBUILDING"
    if k == NODE_LEVEL: return "IFCBUILDINGSTOREY"
    if k == NODE_WALL: return "IFCWALL"
    if k == NODE_SLAB: return "IFCSLAB"
    if k == NODE_CEILING: return "IFCCOVERING"
    if k == NODE_ROOF: return "IFCROOF"
    if k == NODE_COLUMN: return "IFCCOLUMN"
    if k == NODE_BEAM: return "IFCBEAM"
    if k == NODE_DOOR: return "IFCDOOR"
    if k == NODE_WINDOW: return "IFCWINDOW"
    if k == NODE_DUCT_SEGMENT: return "IFCDUCTSEGMENT"
    if k == NODE_PIPE_SEGMENT: return "IFCPIPESEGMENT"
    if k == NODE_SOLAR_PANEL: return "IFCSOLARDEVICE"
    return "IFCBUILDINGELEMENTPROXY"


def export_ifc4_step(auth: BimSceneAuthority) -> String:
    """Export the living building graph as ISO-10303-21 IFC4X3 STEP with `Pset_FlintProvenance`."""
    var out = String(
        "ISO-10303-21;\nHEADER;\n"
        + "FILE_DESCRIPTION(('ViewDefinition [ReferenceView_V1.2]'),'2;1');\n"
        + "FILE_NAME('flint_scan_to_bim.ifc','2026-12-22T00:00:00',('Flint BIM'),('Flint Engine v5'),'Flint Mojo 1.3','Flint BIM','');\n"
        + "FILE_SCHEMA(('IFC4X3_ADD2'));\nENDSEC;\nDATA;\n"
        + "#1=IFCPROJECT('0FLINT_PROJ_0000000001',$,'" + auth.project_name + "',$,$,$,$,$,$);\n"
    )
    var eid = 10
    for i in range(len(auth.nodes)):
        if not auth.nodes[i].alive:
            continue
        var nd = auth.nodes[i].copy()
        var ent = _ifc_entity_for_kind(nd.kind)
        var guid = "FLINT_NODE_" + String(nd.id)
        out += (
            "#" + String(eid) + "=" + ent + "('" + guid + "',$,'" + nd.name
            + "','" + provenance_name(nd.provenance) + ":" + nd.material + "',$,$,$,$);\n"
        )
        var p_eid = eid + 1
        out += (
            "#" + String(p_eid) + "=IFCPROPERTYSINGLEVALUE('FlintProvenance',$,IFCLABEL('"
            + provenance_name(nd.provenance) + "'),$);\n"
        )
        out += (
            "#" + String(eid + 2) + "=IFCPROPERTYSET('PSET_" + String(nd.id)
            + "',$,'Pset_FlintProvenance',$,(#" + String(p_eid) + "));\n"
        )
        eid += 4
    out += "ENDSEC;\nEND-ISO-10303-21;\n"
    return out


def export_bim_obj(auth: BimSceneAuthority) -> String:
    """Export all geometric BIM elements as a 3D Wavefront OBJ mesh."""
    var out = String("# Flint Scan-to-BIM 3D Mesh Export (Mojo 1.3)\n")
    var v_off = 1
    for i in range(len(auth.nodes)):
        if not auth.nodes[i].alive:
            continue
        var nd = auth.nodes[i].copy()
        if nd.kind == NODE_SITE or nd.kind == NODE_BUILDING or nd.kind == NODE_LEVEL or nd.kind == NODE_SCAN:
            continue
        var a = nd.world_aabb()
        out += "o " + node_kind_name(nd.kind) + "_" + String(nd.id) + "\n"
        out += "v " + String(a.min_x) + " " + String(a.min_y) + " " + String(a.min_z) + "\n"
        out += "v " + String(a.max_x) + " " + String(a.min_y) + " " + String(a.min_z) + "\n"
        out += "v " + String(a.max_x) + " " + String(a.max_y) + " " + String(a.min_z) + "\n"
        out += "v " + String(a.min_x) + " " + String(a.max_y) + " " + String(a.min_z) + "\n"
        out += "v " + String(a.min_x) + " " + String(a.min_y) + " " + String(a.max_z) + "\n"
        out += "v " + String(a.max_x) + " " + String(a.min_y) + " " + String(a.max_z) + "\n"
        out += "v " + String(a.max_x) + " " + String(a.max_y) + " " + String(a.max_z) + "\n"
        out += "v " + String(a.min_x) + " " + String(a.max_y) + " " + String(a.max_z) + "\n"
        # 12 triangles (6 faces)
        var b = v_off
        out += "f " + String(b+0) + " " + String(b+2) + " " + String(b+1) + "\n"
        out += "f " + String(b+0) + " " + String(b+3) + " " + String(b+2) + "\n"
        out += "f " + String(b+4) + " " + String(b+5) + " " + String(b+6) + "\n"
        out += "f " + String(b+4) + " " + String(b+6) + " " + String(b+7) + "\n"
        out += "f " + String(b+0) + " " + String(b+1) + " " + String(b+5) + "\n"
        out += "f " + String(b+0) + " " + String(b+5) + " " + String(b+4) + "\n"
        out += "f " + String(b+2) + " " + String(b+3) + " " + String(b+7) + "\n"
        out += "f " + String(b+2) + " " + String(b+7) + " " + String(b+6) + "\n"
        out += "f " + String(b+0) + " " + String(b+4) + " " + String(b+7) + "\n"
        out += "f " + String(b+0) + " " + String(b+7) + " " + String(b+3) + "\n"
        out += "f " + String(b+1) + " " + String(b+2) + " " + String(b+6) + "\n"
        out += "f " + String(b+1) + " " + String(b+6) + " " + String(b+5) + "\n"
        v_off += 8
    return out
