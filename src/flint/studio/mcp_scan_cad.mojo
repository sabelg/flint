"""Flint Studio MCP v2 Native Pure-Mojo Scan-to-CAD Drone Harness Handlers (`flint.studio.mcp_scan_cad`).

100% Pure Mojo 1.2 (Apache-2.0 clean-room, zero external Node/Python/C++ dependencies):
  Exposes 12 composable `scan.*` MCP tools backed by a persistent `ScanCadSession` ECS `Resource`
  inside `FlintStudioState`:
    Read-only inspection (`mutating=False, shared_readonly=True`):
      1. `scan.get_state`      — scan summary, drones, regions, measurements, CAD solids, fit QA
      2. `scan.pick_point`     — ray-pick nearest visible scan point from drone UV or explicit ray
      3. `scan.capture_view`   — perspective/orthographic PNG capture (`cloud|cad|overlay|empty|registration_qa`)
      4. `scan.evaluate_fit`   — BVH point-to-CAD residual quantiles & CAD surface coverage
    Mutating authoring & reconstruction (`mutating=True`):
      5. `scan.load`           — load workspace `.ply`, `.pcd`, `.glb` (surface-sampled), or demo scan
      6. `scan.drone_move`     — move/orbit/preset the virtual inspection drone (with optional Studio viewport sync)
      7. `scan.measure`        — record 3D distance or 3-point angle measurement anchored to scan coordinates
      8. `scan.mark_region`    — create/update `inspect` or `exclude` region (`aabb`, `sphere`, or `point_indices`)
      9. `scan.fit_primitive`  — fit PCA minimum OBB, RANSAC plane slab, or analytic cylinder -> `BRepSolid`
     10. `scan.add_cad_solid`  — author exact parametric B-Rep (`box`, `cylinder`, `slab_with_openings`)
     11. `scan.export_cad`     — export `.step` (AP214), `.glb`, `.dxf` (ortho plan/elevation), or `.json`
     12. `scan.sync_to_scene`  — materialize reconstructed B-Rep solids into live Studio entities + meshes
"""
from std.collections import List
from std.math import max, min

from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import merge_native_model_meshes
from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh
from flint.assets.point_cloud import (
    demo_scan_by_name,
    parse_pcd_bytes,
    parse_ply_bytes,
    point_cloud_from_mesh,
    voxel_downsample,
)
from flint.core.math import Vec2, Vec3
from flint.devtools.mcp_transport import (
    MCP_MAX_CAPTURE_DIM,
    _fmt_vec3_json,
    _parse_vec3_arg,
    _sanitize_workspace_path,
    sanitize_output_path,
)
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_file_durable
from flint.procedural.brep import (
    BRepSolid,
    Vec3d,
    brep_box,
    brep_cylinder_analytic,
    brep_to_mesh,
)
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.scan_cad import ScanCadSession
from flint.render.material_graph import MaterialAsset
from flint.render.render_world import ScalableRenderer
from flint.studio.studio_app import FlintStudioState


def _ensure_scan_session(mut studio: FlintStudioState):
    if not studio.app.resources.has[ScanCadSession]():
        studio.app.insert_resource(ScanCadSession())


def _mesh_half_extents_scan(m: NativeMesh) -> Vec3:
    var n = len(m.positions) // 3
    if n <= 0:
        return Vec3(0.5, 0.5, 0.5)
    var lo = Vec3(m.positions[0], m.positions[1], m.positions[2])
    var hi = lo
    for i in range(1, n):
        var p = Vec3(m.positions[i * 3], m.positions[i * 3 + 1], m.positions[i * 3 + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var he = (hi - lo) * Float32(0.5)
    return Vec3(
        max(Float32(0.01), he.x),
        max(Float32(0.01), he.y),
        max(Float32(0.01), he.z),
    )


def _spawn_brep_solid_in_studio(
    mut studio: FlintStudioState,
    solid: BRepSolid,
    base_color: Vec3 = Vec3(0.42, 0.72, 0.88),
) -> Tuple[Int, Int, Int]:
    """Tessellates `solid`, registers mesh/material with `ScalableRenderer`, and spawns a Studio entity."""
    var mesh = brep_to_mesh(solid)
    var sname = solid.name if solid.name.byte_length() > 0 else String("ScanCadPart")
    mesh.name = sname
    var half_ext = _mesh_half_extents_scan(mesh)
    var mid = 0
    var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    if rend_opt and mesh.triangle_count() > 0:
        ref ren = rend_opt.value()[unsafe_offset=0]
        var mat_id = ren.register_material(
            MaterialAsset(base_color=base_color, roughness=Float32(0.42), metallic=Float32(0.25))
        )
        mid = ren.register_mesh(mesh, mat_id, build_lods=False)
    var eid = studio.spawn_entity(
        name=sname,
        position=Vec3(),
        collider_half_extents=half_ext,
        base_color=base_color,
        roughness=Float32(0.42),
        metallic=Float32(0.25),
        mesh_id=mid,
        record_undo=True,
    )
    return (eid, mid, mesh.triangle_count())


def _vec3_arg(doc: JsonDocument, node: Int, fallback: Vec3) -> Vec3:
    var r = _parse_vec3_arg(doc, node, fallback)
    return r[1] if r[0] else fallback


def _parse_vec2_loop(doc: JsonDocument, arr_node: Int) -> List[Vec2]:
    var pts = List[Vec2]()
    if arr_node < 0:
        return pts^
    var n = doc.array_size(arr_node)
    for i in range(n):
        var elem = doc.at(arr_node, i)
        if elem < 0 or doc.array_size(elem) < 2:
            continue
        var x = Float32(doc.number(doc.at(elem, 0), 0.0))
        var z = Float32(doc.number(doc.at(elem, 1), 0.0))
        pts.append(Vec2(x, z))
    return pts^


@no_inline
def scan_cad_tools_list_json() -> String:
    var s = String("")
    s += ',{"name":"scan.load","description":"Loads a workspace .ply, .pcd, or .glb (surface-sampled) 3D scan or built-in demo scan (gabled_building, room_scan, mechanical_bracket) into the Pure-Mojo Scan-to-CAD Drone Harness.","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"demo":{"type":"string"},"sample_points":{"type":"integer"},"voxel_size_m":{"type":"number"}}}}'
    s += ',{"name":"scan.get_state","description":"Read-only inspection of the active Scan-to-CAD session: point count, bounds, active drone pose, marked regions, measurements, reconstructed B-Rep solids, and latest fit QA.","inputSchema":{"type":"object","properties":{}}}'
    s += ',{"name":"scan.drone_move","description":"Moves, orbits, or presets (top, front, side, left, back, iso) the virtual inspection drone and optionally syncs Studio viewport camera for live Drone POV.","inputSchema":{"type":"object","properties":{"drone_id":{"type":"string"},"position":{"type":"array"},"target":{"type":"array"},"preset":{"type":"string"},"azimuth_deg":{"type":"number"},"elevation_deg":{"type":"number"},"distance_m":{"type":"number"},"fov_deg":{"type":"number"},"ortho_half_height":{"type":"number"},"sync_viewport":{"type":"boolean"}}}}'
    s += ',{"name":"scan.pick_point","description":"Read-only ray-pick of the nearest visible non-excluded scan point from active drone normalized UV (u, v) or explicit world (origin, direction).","inputSchema":{"type":"object","properties":{"u":{"type":"number"},"v":{"type":"number"},"orthographic":{"type":"boolean"},"origin":{"type":"array"},"direction":{"type":"array"},"cone_tan":{"type":"number"}}}}'
    s += ',{"name":"scan.measure","description":"Records a labeled 3D point-to-point distance (p0, p1) or 3-point angle (p0, vertex, p2) measurement in metres anchored to scan coordinates.","inputSchema":{"type":"object","properties":{"kind":{"type":"string"},"label":{"type":"string"},"p0":{"type":"array"},"p1":{"type":"array"},"vertex":{"type":"array"},"p2":{"type":"array"}}}}'
    s += ',{"name":"scan.mark_region","description":"Creates or updates a 3D scan region (aabb, sphere, or explicit point_indices) in inspect or exclude mode; excluded points are omitted from fitting and evaluate_fit.","inputSchema":{"type":"object","properties":{"id":{"type":"string"},"name":{"type":"string"},"mode":{"type":"string"},"reason":{"type":"string"},"volume_kind":{"type":"string"},"min":{"type":"array"},"max":{"type":"array"},"center":{"type":"array"},"radius":{"type":"number"},"point_indices":{"type":"array"}}}}'
    s += ',{"name":"scan.fit_primitive","description":"Fits an oriented minimum bounding box (obb), RANSAC planar slab (plane), or analytic cylinder (cylinder) to active or region scan points, optionally committing a watertight BRepSolid and spawning in Studio.","inputSchema":{"type":"object","properties":{"kind":{"type":"string"},"region_id":{"type":"string"},"name":{"type":"string"},"inlier_thresh_m":{"type":"number"},"ransac_iters":{"type":"integer"},"thickness_m":{"type":"number"},"axis_hint":{"type":"array"},"commit_solid":{"type":"boolean"},"spawn":{"type":"boolean"}}}}'
    s += ',{"name":"scan.add_cad_solid","description":"Authors an exact parametric B-Rep solid (box, cylinder, or slab_with_openings with outer_loop + hole_loops) anchored to measured scan coordinates.","inputSchema":{"type":"object","properties":{"kind":{"type":"string"},"name":{"type":"string"},"center":{"type":"array"},"size":{"type":"array"},"radius":{"type":"number"},"height":{"type":"number"},"y_base":{"type":"number"},"outer_loop":{"type":"array"},"hole_loops":{"type":"array"},"spawn":{"type":"boolean"}}}}'
    s += ',{"name":"scan.capture_view","description":"Read-only Pure-Mojo Z-buffered drone inspection capture (perspective or orthographic) in cloud, cad, overlay, empty, or registration_qa mode, optionally writing a PNG inside workspace_root.","inputSchema":{"type":"object","properties":{"mode":{"type":"string"},"orthographic":{"type":"boolean"},"preset":{"type":"string"},"width":{"type":"integer"},"height":{"type":"integer"},"out_png":{"type":"string"},"run_registration_qa":{"type":"boolean"}}}}'
    s += ',{"name":"scan.evaluate_fit","description":"Read-only BVH-accelerated scan-vs-CAD fit evaluation computing mean/RMS/median/p95/max error, inlier fraction within tolerance_m, and CAD surface coverage.","inputSchema":{"type":"object","properties":{"tolerance_m":{"type":"number"},"region_id":{"type":"string"}}}}'
    s += ',{"name":"scan.export_cad","description":"Exports reconstructed scan-to-CAD B-Rep solids to ISO 10303-21 STEP AP214 (.step), binary GLB (.glb), layered orthographic ASCII DXF (.dxf), and/or JSON session report inside workspace_root.","inputSchema":{"type":"object","properties":{"out_step":{"type":"string"},"out_glb":{"type":"string"},"out_dxf":{"type":"string"},"out_json":{"type":"string"},"units":{"type":"string"},"up_axis":{"type":"string"},"dxf_view":{"type":"string"},"assembly_name":{"type":"string"}}}}'
    s += ',{"name":"scan.sync_to_scene","description":"Materializes all reconstructed B-Rep solids from the active Scan-to-CAD session into live Studio ECS entities and ScalableRenderer meshes with Undo/Redo support.","inputSchema":{"type":"object","properties":{"base_color":{"type":"array"}}}}'
    return s^


@no_inline
def dispatch_mcp_scan_cad_tool(
    tool_name: String,
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    mut studio: FlintStudioState,
) -> Tuple[Bool, Bool, String]:
    """Dispatches `scan.*` MCP tools; returns `(handled, is_error, result_json)`."""
    if not tool_name.startswith("scan."):
        return (False, False, "")

    _ensure_scan_session(studio)
    var sopt = studio.app.resources.get_ptr_mut[ScanCadSession]()
    if not sopt:
        return (True, True, '{"ok":false,"error":"ScanCadSession resource unavailable"}')
    ref sess = sopt.value()[unsafe_offset=0]

    if tool_name == "scan.get_state":
        return (True, False, sess.state_summary_json())

    if tool_name == "scan.load":
        var raw_path = doc.text(doc.object_get(args_node, "path"), "") if args_node >= 0 else String("")
        var demo = doc.text(doc.object_get(args_node, "demo"), "") if args_node >= 0 else String("")
        var sample_pts = max(64, min(200000, Int(doc.number(doc.object_get(args_node, "sample_points"), 4096.0) if args_node >= 0 else 4096.0)))
        var voxel_m = Float32(doc.number(doc.object_get(args_node, "voxel_size_m"), 0.0) if args_node >= 0 else 0.0)

        if raw_path.byte_length() > 0:
            var safe_in: String
            try:
                safe_in = _sanitize_workspace_path(workspace_root, raw_path, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
            var low = raw_path.lower()
            if low.endswith(".glb") or low.endswith(".gltf"):
                var model = load_native_glb(safe_in)
                if len(model.meshes) == 0:
                    return (True, True, '{"ok":false,"error":"Failed to load GLB scan mesh"}')
                var merged = merge_native_model_meshes(model)
                var cloud = point_cloud_from_mesh(merged, sample_pts)
                if not cloud.ok:
                    return (True, True, '{"ok":false,"error":' + json_quote(cloud.error) + "}")
                if voxel_m > Float32(1e-5):
                    cloud = voxel_downsample(cloud, voxel_m)
                sess.load_cloud(cloud^, raw_path)
            else:
                var raw_bytes = read_bytes(safe_in)
                if len(raw_bytes) == 0:
                    return (True, True, '{"ok":false,"error":"Empty or unreadable scan file"}')
                var cloud = (
                    parse_pcd_bytes(raw_bytes, raw_path)
                    if low.endswith(".pcd")
                    else parse_ply_bytes(raw_bytes, raw_path)
                )
                if not cloud.ok:
                    return (True, True, '{"ok":false,"error":' + json_quote(cloud.error) + "}")
                if voxel_m > Float32(1e-5):
                    cloud = voxel_downsample(cloud, voxel_m)
                sess.load_cloud(cloud^, raw_path)
        else:
            var dname = demo if demo.byte_length() > 0 else String("gabled_building")
            var cloud = demo_scan_by_name(dname)
            if voxel_m > Float32(1e-5):
                cloud = voxel_downsample(cloud, voxel_m)
            sess.load_cloud(cloud^, "demo:" + dname)

        return (True, False, sess.state_summary_json())

    if tool_name == "scan.drone_move":
        var drone_id = doc.text(doc.object_get(args_node, "drone_id"), "drone_0") if args_node >= 0 else String("drone_0")
        var preset = doc.text(doc.object_get(args_node, "preset"), "") if args_node >= 0 else String("")
        var sync_vp = doc.boolean(doc.object_get(args_node, "sync_viewport"), False) if args_node >= 0 else False
        var idx = sess.ensure_drone(drone_id)
        if preset.byte_length() > 0:
            sess.set_ortho_preset(preset, drone_id)
        var pos_node = doc.object_get(args_node, "position") if args_node >= 0 else -1
        var tgt_node = doc.object_get(args_node, "target") if args_node >= 0 else -1
        if pos_node >= 0:
            sess.drones[idx].position = _vec3_arg(doc, pos_node, sess.drones[idx].position)
        if tgt_node >= 0:
            sess.drones[idx].target = _vec3_arg(doc, tgt_node, sess.drones[idx].target)
        var az_node = doc.object_get(args_node, "azimuth_deg") if args_node >= 0 else -1
        var el_node = doc.object_get(args_node, "elevation_deg") if args_node >= 0 else -1
        var dist_node = doc.object_get(args_node, "distance_m") if args_node >= 0 else -1
        if az_node >= 0 or el_node >= 0 or dist_node >= 0:
            var az = Float32(doc.number(az_node, 35.0)) if az_node >= 0 else Float32(35.0)
            var el = Float32(doc.number(el_node, 25.0)) if el_node >= 0 else Float32(25.0)
            var def_dist = max(Float32(1.0), (sess.drones[idx].position - sess.drones[idx].target).length())
            var dist = Float32(doc.number(dist_node, Float64(def_dist))) if dist_node >= 0 else def_dist
            sess.drones[idx].orbit(az, el, dist)
        var fov_node = doc.object_get(args_node, "fov_deg") if args_node >= 0 else -1
        if fov_node >= 0:
            sess.drones[idx].fov_deg = max(Float32(10.0), min(Float32(120.0), Float32(doc.number(fov_node, 55.0))))
        var oh_node = doc.object_get(args_node, "ortho_half_height") if args_node >= 0 else -1
        if oh_node >= 0:
            sess.drones[idx].ortho_half_height = max(Float32(0.05), Float32(doc.number(oh_node, 3.0)))

        var d = sess.drones[idx].copy()
        if sync_vp:
            var b = d.basis()
            studio.cam_pos = d.position
            studio.cam_target = d.target
            studio.cam_right = b[0]
            studio.cam_up = b[1]
            studio.cam_fwd = b[2]

        var out = (
            '{"ok":true,"drone_id":' + json_quote(d.id)
            + ',"position":' + _fmt_vec3_json(d.position)
            + ',"target":' + _fmt_vec3_json(d.target)
            + ',"fov_deg":' + String(Float64(d.fov_deg))
            + ',"ortho_half_height":' + String(Float64(d.ortho_half_height))
            + ',"synced_viewport":' + ("true" if sync_vp else "false") + "}"
        )
        return (True, False, out^)

    if tool_name == "scan.pick_point":
        var u = Float32(doc.number(doc.object_get(args_node, "u"), 0.5) if args_node >= 0 else 0.5)
        var v = Float32(doc.number(doc.object_get(args_node, "v"), 0.5) if args_node >= 0 else 0.5)
        var ortho = doc.boolean(doc.object_get(args_node, "orthographic"), False) if args_node >= 0 else False
        var cone_tan = Float32(doc.number(doc.object_get(args_node, "cone_tan"), 0.04) if args_node >= 0 else 0.04)
        var orig_node = doc.object_get(args_node, "origin") if args_node >= 0 else -1
        var dir_node = doc.object_get(args_node, "direction") if args_node >= 0 else -1
        var hit = (
            sess.pick_ray(
                _vec3_arg(doc, orig_node, Vec3()),
                _vec3_arg(doc, dir_node, Vec3(0.0, 0.0, -1.0)),
                cone_tan,
            )
            if (orig_node >= 0 and dir_node >= 0)
            else sess.pick_from_drone(u, v, ortho, Float32(1.5), cone_tan)
        )
        var out = (
            '{"ok":true,"hit":' + ("true" if hit.hit else "false")
            + ',"point_index":' + String(hit.point_index)
            + ',"position":' + _fmt_vec3_json(hit.position)
            + ',"normal":' + _fmt_vec3_json(hit.normal)
            + ',"ray_t":' + String(Float64(hit.ray_t))
            + ',"perp_distance_m":' + String(Float64(hit.perp_distance)) + "}"
        )
        return (True, False, out^)

    if tool_name == "scan.measure":
        var kind = doc.text(doc.object_get(args_node, "kind"), "distance") if args_node >= 0 else String("distance")
        var label = doc.text(doc.object_get(args_node, "label"), "") if args_node >= 0 else String("")
        var p0 = _vec3_arg(doc, doc.object_get(args_node, "p0") if args_node >= 0 else -1, Vec3())
        if kind == "angle":
            var vtx = _vec3_arg(doc, doc.object_get(args_node, "vertex") if args_node >= 0 else -1, Vec3())
            var p2 = _vec3_arg(doc, doc.object_get(args_node, "p2") if args_node >= 0 else -1, Vec3(1.0, 0.0, 0.0))
            var m = sess.measure_angle(p0, vtx, p2, label)
            var out = (
                '{"ok":true,"id":' + json_quote(m.id)
                + ',"kind":"angle","label":' + json_quote(m.label)
                + ',"angle_deg":' + String(Float64(m.angle_deg)) + "}"
            )
            return (True, False, out^)
        var p1 = _vec3_arg(doc, doc.object_get(args_node, "p1") if args_node >= 0 else -1, Vec3(1.0, 0.0, 0.0))
        var m = sess.measure_distance(p0, p1, label)
        var out = (
            '{"ok":true,"id":' + json_quote(m.id)
            + ',"kind":"distance","label":' + json_quote(m.label)
            + ',"distance_m":' + String(Float64(m.distance_m))
            + ',"distance_mm":' + String(Float64(m.distance_m) * 1000.0) + "}"
        )
        return (True, False, out^)

    if tool_name == "scan.mark_region":
        var rid = doc.text(doc.object_get(args_node, "id"), "region_" + String(len(sess.regions))) if args_node >= 0 else String("region_0")
        var rname = doc.text(doc.object_get(args_node, "name"), rid) if args_node >= 0 else rid
        var mode = doc.text(doc.object_get(args_node, "mode"), "inspect") if args_node >= 0 else String("inspect")
        var reason = doc.text(doc.object_get(args_node, "reason"), "") if args_node >= 0 else String("")
        var vkind = doc.text(doc.object_get(args_node, "volume_kind"), "aabb") if args_node >= 0 else String("aabb")
        var cnt = 0
        var idx_node = doc.object_get(args_node, "point_indices") if args_node >= 0 else -1
        if idx_node >= 0 or vkind == "indices":
            var pts = List[Int]()
            if idx_node >= 0:
                var alen = doc.array_size(idx_node)
                for i in range(alen):
                    pts.append(Int(doc.number(doc.at(idx_node, i), -1.0)))
            cnt = sess.mark_region_indices(rid, rname, pts^, mode, reason)
        elif vkind == "sphere":
            var center = _vec3_arg(doc, doc.object_get(args_node, "center") if args_node >= 0 else -1, sess.cloud.centroid)
            var rad = Float32(doc.number(doc.object_get(args_node, "radius"), 0.5) if args_node >= 0 else 0.5)
            cnt = sess.mark_region_sphere(rid, rname, center, rad, mode, reason)
        else:
            var lo = _vec3_arg(doc, doc.object_get(args_node, "min") if args_node >= 0 else -1, sess.cloud.bounds_min)
            var hi = _vec3_arg(doc, doc.object_get(args_node, "max") if args_node >= 0 else -1, sess.cloud.bounds_max)
            cnt = sess.mark_region_aabb(rid, rname, lo, hi, mode, reason)
        var excl = 0
        for i in range(len(sess.excluded_mask)):
            if sess.excluded_mask[i]:
                excl += 1
        var out = (
            '{"ok":true,"id":' + json_quote(rid)
            + ',"name":' + json_quote(rname)
            + ',"mode":' + json_quote(mode)
            + ',"matched_points":' + String(cnt)
            + ',"total_excluded_points":' + String(excl) + "}"
        )
        return (True, False, out^)

    if tool_name == "scan.fit_primitive":
        var kind = doc.text(doc.object_get(args_node, "kind"), "obb") if args_node >= 0 else String("obb")
        var rid = doc.text(doc.object_get(args_node, "region_id"), "") if args_node >= 0 else String("")
        var name = doc.text(doc.object_get(args_node, "name"), "Fitted_" + kind) if args_node >= 0 else String("Fitted_" + kind)
        var thresh = Float32(doc.number(doc.object_get(args_node, "inlier_thresh_m"), 0.025) if args_node >= 0 else 0.025)
        var iters = max(12, min(512, Int(doc.number(doc.object_get(args_node, "ransac_iters"), 96.0) if args_node >= 0 else 96.0)))
        var thick = Float32(doc.number(doc.object_get(args_node, "thickness_m"), 0.04) if args_node >= 0 else 0.04)
        var commit = doc.boolean(doc.object_get(args_node, "commit_solid"), True) if args_node >= 0 else True
        var spawn = doc.boolean(doc.object_get(args_node, "spawn"), False) if args_node >= 0 else False

        if kind == "plane":
            var fres = sess.fit_plane_region(rid, thresh, iters, thick, commit, name)
            ref fit = fres[0]
            var sid = fres[1]
            var spawned_eid = -1
            var spawned_mid = 0
            if fit.ok and commit and spawn and sid >= 0 and sid < len(sess.solids):
                var sp = _spawn_brep_solid_in_studio(studio, sess.solids[sid])
                spawned_eid = sp[0]
                spawned_mid = sp[1]
            var out = (
                '{"ok":' + ("true" if fit.ok else "false")
                + ',"kind":"plane","solid_index":' + String(sid)
                + ',"origin":' + _fmt_vec3_json(fit.origin)
                + ',"normal":' + _fmt_vec3_json(fit.normal)
                + ',"width_m":' + String(Float64(fit.max_u - fit.min_u))
                + ',"depth_m":' + String(Float64(fit.max_v - fit.min_v))
                + ',"inlier_count":' + String(fit.inlier_count)
                + ',"inlier_fraction":' + String(Float64(fit.inlier_fraction))
                + ',"rms_m":' + String(Float64(fit.rms_m))
                + ',"spawned_entity_id":' + String(spawned_eid)
                + ',"spawned_mesh_id":' + String(spawned_mid) + "}"
            )
            return (True, not fit.ok, out^)

        if kind == "cylinder":
            var ah_node = doc.object_get(args_node, "axis_hint") if args_node >= 0 else -1
            var ah = _vec3_arg(doc, ah_node, Vec3()) if ah_node >= 0 else Vec3()
            var fres = sess.fit_cylinder_region(rid, thresh, ah, commit, name)
            ref fit = fres[0]
            var sid = fres[1]
            var spawned_eid = -1
            var spawned_mid = 0
            if fit.ok and commit and spawn and sid >= 0 and sid < len(sess.solids):
                var sp = _spawn_brep_solid_in_studio(studio, sess.solids[sid], Vec3(0.84, 0.62, 0.34))
                spawned_eid = sp[0]
                spawned_mid = sp[1]
            var out = (
                '{"ok":' + ("true" if fit.ok else "false")
                + ',"kind":"cylinder","solid_index":' + String(sid)
                + ',"center":' + _fmt_vec3_json(fit.center)
                + ',"axis":' + _fmt_vec3_json(fit.axis)
                + ',"radius_m":' + String(Float64(fit.radius_m))
                + ',"height_m":' + String(Float64(fit.height_m))
                + ',"inlier_count":' + String(fit.inlier_count)
                + ',"inlier_fraction":' + String(Float64(fit.inlier_fraction))
                + ',"rms_m":' + String(Float64(fit.rms_m))
                + ',"spawned_entity_id":' + String(spawned_eid)
                + ',"spawned_mesh_id":' + String(spawned_mid) + "}"
            )
            return (True, not fit.ok, out^)

        var fres = sess.fit_obb_region(rid, commit, name)
        ref fit = fres[0]
        var sid = fres[1]
        var spawned_eid = -1
        var spawned_mid = 0
        if fit.ok and commit and spawn and sid >= 0 and sid < len(sess.solids):
            var sp = _spawn_brep_solid_in_studio(studio, sess.solids[sid])
            spawned_eid = sp[0]
            spawned_mid = sp[1]
        var out = (
            '{"ok":' + ("true" if fit.ok else "false")
            + ',"kind":"obb","solid_index":' + String(sid)
            + ',"center":' + _fmt_vec3_json(fit.center)
            + ',"half_extents":' + _fmt_vec3_json(fit.half_extents)
            + ',"volume_m3":' + String(Float64(fit.volume_m3))
            + ',"rms_m":' + String(Float64(fit.rms_m))
            + ',"point_count":' + String(fit.point_count)
            + ',"spawned_entity_id":' + String(spawned_eid)
            + ',"spawned_mesh_id":' + String(spawned_mid) + "}"
        )
        return (True, not fit.ok, out^)

    if tool_name == "scan.add_cad_solid":
        var kind = doc.text(doc.object_get(args_node, "kind"), "box") if args_node >= 0 else String("box")
        var name = doc.text(doc.object_get(args_node, "name"), "Cad_" + kind) if args_node >= 0 else String("Cad_" + kind)
        var spawn = doc.boolean(doc.object_get(args_node, "spawn"), False) if args_node >= 0 else False
        var sid = -1
        if kind == "cylinder":
            var center = _vec3_arg(doc, doc.object_get(args_node, "center") if args_node >= 0 else -1, Vec3())
            var rad = Float64(doc.number(doc.object_get(args_node, "radius"), 0.1) if args_node >= 0 else 0.1)
            var h = Float64(doc.number(doc.object_get(args_node, "height"), 0.2) if args_node >= 0 else 0.2)
            var sol = brep_cylinder_analytic(rad, h, 24, Vec3d.from_vec3(center), name)
            sid = sess.add_solid(sol^, name, "cylinder")
        elif kind == "slab_with_openings":
            var outer = _parse_vec2_loop(doc, doc.object_get(args_node, "outer_loop") if args_node >= 0 else -1)
            if len(outer) < 3:
                return (True, True, '{"ok":false,"error":"slab_with_openings requires outer_loop with >= 3 [x, z] points"}')
            var holes = List[List[Vec2]]()
            var holes_node = doc.object_get(args_node, "hole_loops") if args_node >= 0 else -1
            if holes_node >= 0:
                var nh = doc.array_size(holes_node)
                for hi in range(nh):
                    var hpts = _parse_vec2_loop(doc, doc.at(holes_node, hi))
                    if len(hpts) >= 3:
                        holes.append(hpts^)
            var h = Float32(doc.number(doc.object_get(args_node, "height"), 0.2) if args_node >= 0 else 0.2)
            var yb = Float32(doc.number(doc.object_get(args_node, "y_base"), 0.0) if args_node >= 0 else 0.0)
            sid = sess.add_slab_with_openings(outer, holes, h, yb, name)
        else:
            var center = _vec3_arg(doc, doc.object_get(args_node, "center") if args_node >= 0 else -1, Vec3())
            var sz = _vec3_arg(doc, doc.object_get(args_node, "size") if args_node >= 0 else -1, Vec3(1.0, 1.0, 1.0))
            var sol = brep_box(sz.x, sz.y, sz.z, center, name)
            sid = sess.add_solid(sol^, name, "box")

        var meas = brep_measure(sess.solids[sid])
        var val = brep_validate(sess.solids[sid])
        var spawned_eid = -1
        var spawned_mid = 0
        if spawn:
            var sp = _spawn_brep_solid_in_studio(studio, sess.solids[sid])
            spawned_eid = sp[0]
            spawned_mid = sp[1]
        var out = (
            '{"ok":true,"solid_index":' + String(sid)
            + ',"name":' + json_quote(sess.solids[sid].name)
            + ',"volume_m3":' + String(Float64(meas.volume))
            + ',"faces":' + String(meas.face_count)
            + ',"watertight":' + ("true" if val.valid else "false")
            + ',"spawned_entity_id":' + String(spawned_eid)
            + ',"spawned_mesh_id":' + String(spawned_mid) + "}"
        )
        return (True, False, out^)

    if tool_name == "scan.capture_view":
        var mode = doc.text(doc.object_get(args_node, "mode"), "overlay") if args_node >= 0 else String("overlay")
        var ortho = doc.boolean(doc.object_get(args_node, "orthographic"), False) if args_node >= 0 else False
        var preset = doc.text(doc.object_get(args_node, "preset"), "") if args_node >= 0 else String("")
        var w = max(64, min(MCP_MAX_CAPTURE_DIM, Int(doc.number(doc.object_get(args_node, "width"), 320.0) if args_node >= 0 else 320.0)))
        var h = max(64, min(MCP_MAX_CAPTURE_DIM, Int(doc.number(doc.object_get(args_node, "height"), 200.0) if args_node >= 0 else 200.0)))
        var raw_png = doc.text(doc.object_get(args_node, "out_png"), "") if args_node >= 0 else String("")
        var run_qa = doc.boolean(doc.object_get(args_node, "run_registration_qa"), mode == "registration_qa") if args_node >= 0 else (mode == "registration_qa")

        var saved_drone = sess.active_drone()
        if preset.byte_length() > 0:
            sess.set_ortho_preset(preset, saved_drone.id)

        var wrote_png = False
        var safe_png = String("")
        if raw_png.byte_length() > 0:
            try:
                safe_png = sanitize_output_path(workspace_root, raw_png)
            except e:
                sess.drones[sess.active_drone_idx] = saved_drone^
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
            var render_mode = String("overlay") if mode == "registration_qa" else mode
            wrote_png = sess.capture_view_png(safe_png, w, h, render_mode, ortho)

        var qa_json = String("null")
        if run_qa:
            var qa = sess.evaluate_registration_qa(min(w, 320), min(h, 240), ortho)
            qa_json = (
                '{"cloud_pixels":' + String(qa.cloud_pixels)
                + ',"cad_pixels":' + String(qa.cad_pixels)
                + ',"silhouette_iou":' + String(Float64(qa.silhouette_iou))
                + ',"cad_support":' + String(Float64(qa.cad_support))
                + ',"cloud_coverage":' + String(Float64(qa.cloud_coverage))
                + ',"centroid_offset_px":' + String(Float64(qa.centroid_offset_px))
                + ',"area_ratio":' + String(Float64(qa.area_ratio))
                + ',"passed":' + ("true" if qa.passed else "false") + "}"
            )

        if preset.byte_length() > 0 and sess.active_drone_idx >= 0 and sess.active_drone_idx < len(sess.drones):
            sess.drones[sess.active_drone_idx] = saved_drone^

        var out = (
            '{"ok":true,"mode":' + json_quote(mode)
            + ',"orthographic":' + ("true" if ortho else "false")
            + ',"width":' + String(w)
            + ',"height":' + String(h)
            + ',"wrote_png":' + ("true" if wrote_png else "false")
            + ',"out_png":' + json_quote(safe_png)
            + ',"registration_qa":' + qa_json + "}"
        )
        return (True, False, out^)

    if tool_name == "scan.evaluate_fit":
        var tol = Float32(doc.number(doc.object_get(args_node, "tolerance_m"), 0.05) if args_node >= 0 else 0.05)
        var rid = doc.text(doc.object_get(args_node, "region_id"), "") if args_node >= 0 else String("")
        var rep = sess.evaluate_fit(tol, rid)
        var out = (
            '{"ok":' + ("true" if rep.ok else "false")
            + ',"evaluated_points":' + String(rep.evaluated_points)
            + ',"excluded_points":' + String(rep.excluded_points)
            + ',"cad_triangles":' + String(rep.cad_triangles)
            + ',"tolerance_m":' + String(Float64(rep.tolerance_m))
            + ',"mean_error_m":' + String(Float64(rep.mean_error_m))
            + ',"rms_error_m":' + String(Float64(rep.rms_error_m))
            + ',"median_error_m":' + String(Float64(rep.median_error_m))
            + ',"p95_error_m":' + String(Float64(rep.p95_error_m))
            + ',"max_error_m":' + String(Float64(rep.max_error_m))
            + ',"inlier_fraction":' + String(Float64(rep.inlier_fraction))
            + ',"cad_coverage_fraction":' + String(Float64(rep.cad_coverage_fraction))
            + ',"passed":' + ("true" if rep.passed else "false") + "}"
        )
        return (True, not rep.ok, out^)

    if tool_name == "scan.export_cad":
        var raw_step = doc.text(doc.object_get(args_node, "out_step"), "") if args_node >= 0 else String("")
        var raw_glb = doc.text(doc.object_get(args_node, "out_glb"), "") if args_node >= 0 else String("")
        var raw_dxf = doc.text(doc.object_get(args_node, "out_dxf"), "") if args_node >= 0 else String("")
        var raw_json = doc.text(doc.object_get(args_node, "out_json"), "") if args_node >= 0 else String("")
        var units_s = doc.text(doc.object_get(args_node, "units"), "mm") if args_node >= 0 else String("mm")
        var up_s = doc.text(doc.object_get(args_node, "up_axis"), "Z") if args_node >= 0 else String("Z")
        var dxf_view = doc.text(doc.object_get(args_node, "dxf_view"), "top") if args_node >= 0 else String("top")
        var asm_name = doc.text(doc.object_get(args_node, "assembly_name"), "FlintScanCadAssembly") if args_node >= 0 else String("FlintScanCadAssembly")

        var wrote_step = False
        var step_bytes = 0
        if raw_step.byte_length() > 0:
            try:
                var safe_step = sanitize_output_path(workspace_root, raw_step)
                var sr = sess.export_step_file(safe_step, units_s != "m", up_s != "Y" and up_s != "y", asm_name)
                wrote_step = sr[0]
                step_bytes = sr[1]
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var wrote_glb = False
        var glb_tris = 0
        if raw_glb.byte_length() > 0:
            try:
                var safe_glb = sanitize_output_path(workspace_root, raw_glb)
                var gr = sess.export_glb_file(safe_glb)
                wrote_glb = gr[0]
                glb_tris = gr[1]
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var wrote_dxf = False
        var dxf_bytes = 0
        if raw_dxf.byte_length() > 0:
            try:
                var safe_dxf = sanitize_output_path(workspace_root, raw_dxf)
                var dr = sess.export_ortho_dxf_file(safe_dxf, dxf_view)
                wrote_dxf = dr[0]
                dxf_bytes = dr[1]
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var wrote_json = False
        if raw_json.byte_length() > 0:
            try:
                var safe_json = sanitize_output_path(workspace_root, raw_json)
                var parent = parent_directory(safe_json)
                if parent.byte_length() > 0 and parent != ".":
                    _ = make_dirs(parent)
                var summary = sess.state_summary_json()
                var buf = List[UInt8](capacity=summary.byte_length())
                for b in summary.as_bytes():
                    buf.append(b)
                wrote_json = write_file_durable(safe_json, buf)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var out = (
            '{"ok":true,"solid_count":' + String(len(sess.solids))
            + ',"wrote_step":' + ("true" if wrote_step else "false")
            + ',"step_bytes":' + String(step_bytes)
            + ',"wrote_glb":' + ("true" if wrote_glb else "false")
            + ',"glb_triangles":' + String(glb_tris)
            + ',"wrote_dxf":' + ("true" if wrote_dxf else "false")
            + ',"dxf_bytes":' + String(dxf_bytes)
            + ',"wrote_json":' + ("true" if wrote_json else "false") + "}"
        )
        return (True, False, out^)

    if tool_name == "scan.sync_to_scene":
        var col = _vec3_arg(doc, doc.object_get(args_node, "base_color") if args_node >= 0 else -1, Vec3(0.45, 0.72, 0.88))
        var spawned = 0
        var total_tris = 0
        var mesh_ids = String("[")
        for i in range(len(sess.solids)):
            var sp = _spawn_brep_solid_in_studio(studio, sess.solids[i], col)
            if sp[0] >= 0:
                if spawned > 0:
                    mesh_ids += ","
                mesh_ids += String(sp[1])
                spawned += 1
                total_tris += sp[2]
        mesh_ids += "]"
        var out = (
            '{"ok":true,"spawned_entities":' + String(spawned)
            + ',"total_triangles":' + String(total_tris)
            + ',"mesh_ids":' + mesh_ids + "}"
        )
        return (True, False, out^)

    return (False, False, "")
