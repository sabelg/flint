"""Flint Studio MCP v2 ECS & Scene Domain Handlers (`flint.studio.mcp_ecs`).

Extracted out of `studio_mcp_handlers.mojo` to isolate ECS queries, entity spawn/patch/despawn,
transform/parent edits, scene save/load, semantic inspection, and constraint layout solving.
"""
from std.collections import List
from std.math import abs, isfinite, max, min, sqrt, tan
from flint.anim.plugin import AnimatorComponent, SkeletonComponent
from flint.assets.asset_ref import AssetRef
from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote
from flint.core.math import Quat, Vec3
from flint.devtools.mcp_transport import (
    _first_str_arg,
    _fmt_json_f64,
    _fmt_quat_json,
    _fmt_vec3_json,
    _has_valid_scene_ext_and_stem,
    _parse_finite_f32_arg,
    _parse_quat4_arg,
    _parse_quat_arg,
    _parse_strict_json_int,
    _parse_vec3_arg,
    _sanitize_workspace_path,
    _sanitize_workspace_rel_and_abs,
    sanitize_output_path,
)
from flint.nav.plugin import NavPluginStateResource
from flint.physics.plugin import CharacterControllerComponent, ColliderComponent, PhysicsSyncStateResource
from flint.physics.world import PhysicsWorld
from flint.platform.os import is_directory, make_dirs, parent_directory, read_bytes
from flint.studio.agent_bus import (
    APPROVAL_SRC_MCP_TOOL,
    GHOST_TRANSFORM,
    ROLE_SCENE_BUILDER,
    AgentGhostPreview,
    PendingApproval,
    agent_role_accent_rgba8,
)
from flint.studio.studio_undo import EditorTransaction, TX_BATCH_EDIT
from flint.procedural.layout_solver import (
    ARRANGE_ALONG_PATH,
    ARRANGE_GRID_ON,
    ARRANGE_NONE,
    ARRANGE_RING_AROUND,
    ARRANGE_SCATTER_ON,
    CONSTRAINT_DISTANCE_RANGE,
    CONSTRAINT_DROP_TO_SURFACE,
    CONSTRAINT_FACE_TARGET,
    CONSTRAINT_FLUSH_AGAINST,
    CONSTRAINT_KEEP_WALKABLE_CORRIDOR,
    CONSTRAINT_LINE_OF_SIGHT,
    CONSTRAINT_NO_OVERLAP,
    CONSTRAINT_ON_TOP_OF,
    LayoutArrangement,
    LayoutConstraint,
    LayoutEntityProxy,
    face_from_string,
    solve_layout,
)
from flint.render.plugin import (
    EnvironmentComponent,
    MaterialOverrideComponent,
    MeshRendererComponent,
    PointLightComponent,
    SpotLightComponent,
)
from flint.render.render_world import ScalableRenderer
from flint.scene.scene import PrefabInstanceComponent
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform
from flint.studio.mcp_art import _entity_world_aabb
from flint.studio.studio_app import (
    COLLIDER_BOX,
    COLLIDER_CAPSULE,
    COLLIDER_NONE,
    COLLIDER_SPHERE,
    COLLIDER_STATIC_MESH,
    PIE_STOPPED,
    FlintStudioState,
    StudioEntityMetaComponent,
    StudioStyleComponent,
)


def _ecs_first_arg_node(
    doc: JsonDocument,
    args_node: Int,
    k0: String,
    k1: String = "",
    k2: String = "",
    k3: String = "",
    k4: String = "",
) -> Int:
    if args_node < 0 or args_node >= len(doc.nodes) or doc.nodes[args_node].kind != 5:
        return -1
    var n0 = doc.object_get(args_node, k0)
    if n0 >= 0:
        return n0
    if k1.byte_length() > 0:
        var n1 = doc.object_get(args_node, k1)
        if n1 >= 0:
            return n1
    if k2.byte_length() > 0:
        var n2 = doc.object_get(args_node, k2)
        if n2 >= 0:
            return n2
    if k3.byte_length() > 0:
        var n3 = doc.object_get(args_node, k3)
        if n3 >= 0:
            return n3
    if k4.byte_length() > 0:
        var n4 = doc.object_get(args_node, k4)
        if n4 >= 0:
            return n4
    return -1


def _ecs_first_str_arg5(
    doc: JsonDocument,
    args_node: Int,
    k0: String,
    k1: String = "",
    k2: String = "",
    k3: String = "",
    k4: String = "",
) -> String:
    if args_node < 0 or args_node >= len(doc.nodes) or doc.nodes[args_node].kind != 5:
        return String()
    var ks = [k0, k1, k2, k3, k4]
    for i in range(5):
        if ks[i].byte_length() == 0:
            continue
        var nd = doc.object_get(args_node, ks[i])
        if nd >= 0 and doc.nodes[nd].kind == 3:
            var s = doc.text(nd, "")
            if s.byte_length() > 0:
                return s
    return String()


def _collider_from_string(s: String) -> Int:
    if s == "none":
        return COLLIDER_NONE
    if s == "sphere":
        return COLLIDER_SPHERE
    if s == "capsule":
        return COLLIDER_CAPSULE
    if s == "mesh" or s == "bvh8":
        return COLLIDER_STATIC_MESH
    return COLLIDER_BOX


def _collider_to_string(k: Int) -> String:
    if k == COLLIDER_NONE:
        return "none"
    if k == COLLIDER_SPHERE:
        return "sphere"
    if k == COLLIDER_CAPSULE:
        return "capsule"
    if k == COLLIDER_STATIC_MESH:
        return "bvh8"
    return "box"



def _resolve_entity_ref(
    studio: FlintStudioState,
    doc: JsonDocument,
    node: Int,
    id_key: String = "entity_id",
    ed_key: String = "editor_id",
) -> Int:
    """Resolves an entity slot preferring stable `editor_id` over legacy `entity_id`."""
    if node < 0 or node >= len(doc.nodes) or doc.nodes[node].kind != 5:
        return -1
    var ed_n = doc.object_get(node, ed_key)
    if ed_n >= 0:
        var ep = _parse_strict_json_int(doc, ed_n)
        if ep[0] and ep[1] > 0:
            return studio.slot_for_editor_id(UInt64(ep[1]))
    var id_n = doc.object_get(node, id_key)
    if id_n >= 0:
        var ip = _parse_strict_json_int(doc, id_n)
        if ip[0] and studio.is_alive_id(ip[1]):
            return ip[1]
    return -1



def mcp_tool_ecs_inspect_components(doc: JsonDocument, args_node: Int, studio: FlintStudioState) -> Tuple[Bool, String]:
    var eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
    if eid < 0 or not studio.is_alive_id(eid):
        return (True, '{"ok":false,"error":"invalid or non-existent entity_id / editor_id"}')
    var ent = studio.resolve_entity(eid)
    if not ent.valid() or not studio.app.world.is_alive(ent):
        return (True, '{"ok":false,"error":"entity is not alive in ECS world"}')
    var sorted_idx = studio.registry.sorted_entry_indices()
    var comps_json = String("{")
    var pod_names_json = String("[")
    var comp_cnt = 0
    var pod_cnt = 0
    for si in range(len(sorted_idx)):
        var ridx = sorted_idx[si]
        if not studio.registry.has_on_entity(ridx, studio.app.world, ent):
            continue
        var cjson = String("")
        if not studio.registry.write_entity_json(ridx, studio.app.world, ent, cjson):
            continue
        ref entry = studio.registry.entries[ridx]
        if comp_cnt > 0:
            comps_json += ","
        comps_json += json_quote(entry.schema_name) + ":" + (cjson if cjson.byte_length() > 0 else String("{}"))
        comp_cnt += 1
        if entry.is_pod:
            if pod_cnt > 0:
                pod_names_json += ","
            pod_names_json += json_quote(entry.schema_name)
            pod_cnt += 1
    comps_json += "}"
    pod_names_json += "]"
    return (
        False,
        '{"ok":true,"entity_id":' + String(eid)
        + ',"editor_id":' + String(studio.editor_id_of(eid))
        + ',"name":' + json_quote(studio.entities[eid].name)
        + ',"visible":' + ("true" if studio.entities[eid].visible else "false")
        + ',"enabled":' + ("true" if studio.entities[eid].enabled else "false")
        + ',"component_count":' + String(comp_cnt)
        + ',"pod_components":' + pod_names_json
        + ',"components":' + comps_json + "}",
    )



@no_inline
def mcp_tool_scene_inspect_semantic(
    doc: JsonDocument,
    args_node: Int,
    studio: FlintStudioState,
    active_client_key: Int = 0,
    client_name: String = "",
) -> Tuple[Bool, String]:
    var focus_eid = _resolve_entity_ref(studio, doc, args_node, "focus_entity_id", "focus_editor_id")
    if focus_eid < 0:
        focus_eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
    var rad_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "radius_m") if args_node >= 0 else -1, Float32(50.0))
    if not rad_r[0] or rad_r[1] <= Float32(0.0):
        return (True, '{"ok":false,"error":"radius_m must be a positive finite number"}')
    var radius_m = rad_r[1]
    var max_ents = max(1, min(256, doc.integer(doc.object_get(args_node, "max_entities") if args_node >= 0 else -1, 64)))
    var max_rels = max(0, min(512, doc.integer(doc.object_get(args_node, "max_relations") if args_node >= 0 else -1, 128)))

    var phys_opt = studio.app.resources.get_ptr[PhysicsWorld]()
    var sync_opt = studio.app.resources.get_ptr[PhysicsSyncStateResource]()
    var nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
    var has_nav = Bool(nav_opt) and nav_opt.value()[unsafe_offset=0].navmesh.poly_count() > 0

    # Collect live light emitters for irradiance estimation
    var light_pos = List[Vec3]()
    var light_rad = List[Float32]()
    var light_pow = List[Float32]()
    for li in range(len(studio.entities)):
        if not studio.entities[li].alive or not studio.entities[li].enabled:
            continue
        var le = studio.resolve_entity(li)
        if not le.valid():
            continue
        var pl_opt = studio.app.world.get_ptr[PointLightComponent](le)
        if pl_opt and pl_opt.value()[unsafe_offset=0].enabled:
            ref pl = pl_opt.value()[unsafe_offset=0]
            var lum = Float32(0.2126) * pl.radiance.x + Float32(0.7152) * pl.radiance.y + Float32(0.0722) * pl.radiance.z
            light_pos.append(studio.entities[li].translation)
            light_rad.append(max(Float32(0.5), pl.radius))
            light_pow.append(max(Float32(0.0), lum))
        var sl_opt = studio.app.world.get_ptr[SpotLightComponent](le)
        if sl_opt and sl_opt.value()[unsafe_offset=0].enabled:
            ref sl = sl_opt.value()[unsafe_offset=0]
            var lum = Float32(0.2126) * sl.radiance.x + Float32(0.7152) * sl.radiance.y + Float32(0.0722) * sl.radiance.z
            light_pos.append(studio.entities[li].translation)
            light_rad.append(max(Float32(0.5), sl.range))
            light_pow.append(max(Float32(0.0), lum))

    var sun_lum = (
        Float32(0.2126) * studio.art_env.sun_radiance.x
        + Float32(0.7152) * studio.art_env.sun_radiance.y
        + Float32(0.0722) * studio.art_env.sun_radiance.z
    )
    var amb_irrad = max(Float32(0.0), sun_lum * Float32(0.35) + studio.art_env.ibl_intensity * Float32(0.5))

    var focus_center = studio.entities[focus_eid].translation if (focus_eid >= 0 and studio.is_alive_id(focus_eid)) else Vec3()
    var has_focus = focus_eid >= 0 and studio.is_alive_id(focus_eid)

    # Gather scoped live entities & world AABBs
    var eids = List[Int]()
    var aabb_mins = List[Vec3]()
    var aabb_maxs = List[Vec3]()
    var body_ids = List[Int]()
    var body_to_eid = Dict[Int, Int]()

    for i in range(len(studio.entities)):
        ref e = studio.entities[i]
        if not e.alive or not e.enabled:
            continue
        if has_focus and (e.translation - focus_center).length() > radius_m:
            continue
        if len(eids) >= max_ents:
            break
        var ab = _entity_world_aabb(studio, i)
        var bid = -1
        if sync_opt:
            var ent_h = studio.resolve_entity(i)
            if ent_h.valid():
                var s_opt = sync_opt.value()[unsafe_offset=0].entity_to_slot.get(ent_h.to_bits())
                if s_opt and s_opt.value() >= 0 and s_opt.value() < len(sync_opt.value()[unsafe_offset=0].tracked):
                    bid = sync_opt.value()[unsafe_offset=0].tracked[s_opt.value()].body_id
        if bid >= 0:
            body_to_eid[bid] = i
        eids.append(i)
        aabb_mins.append(ab[0])
        aabb_maxs.append(ab[1])
        body_ids.append(bid)

    var floating_count = 0
    var buried_count = 0
    var off_frustum_count = 0
    var unlit_count = 0
    var nav_walkable_count = 0

    var ents_json = String("[")
    for k in range(len(eids)):
        var eid = eids[k]
        ref e = studio.entities[eid]
        var ed_id = studio.editor_id_of(eid)
        var lo = aabb_mins[k]
        var hi = aabb_maxs[k]
        var sz = hi - lo
        var ctr = (lo + hi) * Float32(0.5)
        var self_bid = body_ids[k]

        # Downward grounding audit via PhysicsWorld.raycast + proxy/ground check
        var ray_origin = Vec3(ctr.x, lo.y + Float32(0.02), ctr.z)
        var best_gap = Float32(1.0e9)
        var rest_eid = -1
        var rest_name = String("")
        if phys_opt:
            var phit = phys_opt.value()[unsafe_offset=0].raycast(
                ray_origin, Vec3(0.0, -1.0, 0.0), Float32(500.0), ignore_body_id=self_bid
            )
            if phit.hit:
                var g = max(Float32(0.0), phit.distance - Float32(0.02))
                if g < best_gap:
                    best_gap = g
                    if phit.body_id == studio._ground_body_id:
                        rest_eid = -2
                        rest_name = "__ground_plane__"
                    else:
                        var mapped = body_to_eid.get(phit.body_id, -1)
                        rest_eid = mapped
                        rest_name = studio.entities[mapped].name if (mapped >= 0 and studio.is_alive_id(mapped)) else String("physics_body")
        # Check other entities' top faces in case colliders are disabled or proxy-only
        for j in range(len(eids)):
            if j == k:
                continue
            var olo = aabb_mins[j]
            var ohi = aabb_maxs[j]
            if ctr.x >= olo.x and ctr.x <= ohi.x and ctr.z >= olo.z and ctr.z <= ohi.z:
                if ohi.y <= lo.y + Float32(0.025):
                    var g = max(Float32(0.0), lo.y - ohi.y)
                    if g < best_gap:
                        best_gap = g
                        rest_eid = eids[j]
                        rest_name = studio.entities[eids[j]].name
        if studio.has_ground_plane and studio.ground_plane_y <= lo.y + Float32(0.025):
            var gg = max(Float32(0.0), lo.y - studio.ground_plane_y)
            if gg < best_gap:
                best_gap = gg
                rest_eid = -2
                rest_name = "__ground_plane__"

        var ent_h = studio.resolve_entity(eid)
        var is_light = ent_h.valid() and (
            studio.app.world.has[PointLightComponent](ent_h) or studio.app.world.has[SpotLightComponent](ent_h)
        )
        var has_support = best_gap < Float32(1.0e8)
        var gap_out = best_gap if has_support else Float32(-1.0)
        var is_floating = (not is_light) and ((not has_support) or best_gap > Float32(0.02))
        var is_buried = (not is_light) and studio.has_ground_plane and (lo.y < studio.ground_plane_y - Float32(0.02))
        if is_floating:
            floating_count += 1
        if is_buried:
            buried_count += 1

        # Frustum coverage
        var pr = _project_aabb_screen(
            lo, hi, studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg, 1280, 720
        )
        if not pr[0] and e.visible:
            off_frustum_count += 1

        # Dominant light irradiance estimate
        var irrad = amb_irrad
        for li in range(len(light_pos)):
            var d = (ctr - light_pos[li]).length()
            if d <= light_rad[li] * Float32(1.5):
                var atten = Float32(1.0) / (Float32(1.0) + d * d)
                irrad += light_pow[li] * atten
        var is_unlit = (not is_light) and e.visible and irrad < Float32(0.05)
        if is_unlit:
            unlit_count += 1

        # NavMesh walkability
        var nav_walkable = False
        var nav_poly = -1
        var nav_pt = Vec3(ctr.x, lo.y, ctr.z)
        if has_nav:
            var np = nav_opt.value()[unsafe_offset=0].navmesh.find_nearest_poly(Vec3(ctr.x, lo.y, ctr.z), Float32(2.5))
            nav_poly = np[0]
            nav_pt = np[1]
            nav_walkable = nav_poly >= 0
            if nav_walkable:
                nav_walkable_count += 1

        var rest_ed = studio.editor_id_of(rest_eid) if (rest_eid >= 0 and studio.is_alive_id(rest_eid)) else UInt64(0)
        if k > 0:
            ents_json += ","
        ents_json += (
            '{"entity_id":' + String(eid)
            + ',"editor_id":' + String(ed_id)
            + ',"name":' + json_quote(e.name)
            + ',"aabb_min":' + _fmt_vec3_json(lo)
            + ',"aabb_max":' + _fmt_vec3_json(hi)
            + ',"aabb_size":' + _fmt_vec3_json(sz)
            + ',"resting_on_entity_id":' + String(rest_eid)
            + ',"resting_on_editor_id":' + String(rest_ed)
            + ',"resting_on_name":' + json_quote(rest_name)
            + ',"ground_gap_m":' + _fmt_json_f64(Float64(gap_out))
            + ',"floating":' + ("true" if is_floating else "false")
            + ',"buried":' + ("true" if is_buried else "false")
            + ',"in_frustum":' + ("true" if pr[0] else "false")
            + ',"near_clipped":' + ("true" if pr[1] else "false")
            + ',"screen_bbox":[' + _fmt_json_f64(Float64(pr[2])) + "," + _fmt_json_f64(Float64(pr[3])) + ","
            + _fmt_json_f64(Float64(pr[4])) + "," + _fmt_json_f64(Float64(pr[5])) + "]"
            + ',"screen_area_pct":' + _fmt_json_f64(Float64(pr[8]))
            + ',"irradiance":' + _fmt_json_f64(Float64(irrad))
            + ',"unlit":' + ("true" if is_unlit else "false")
            + ',"nav_walkable":' + ("true" if nav_walkable else "false")
            + ',"nav_poly_id":' + String(nav_poly)
            + ',"nav_nearest_pos":' + _fmt_vec3_json(nav_pt) + "}"
        )
    ents_json += "]"

    # Interpenetration diagnostics (skip trigger volumes; use PhysicsWorld.overlap_aabb broadphase hits + exact AABB overlap depth)
    var is_trig = List[Bool](capacity=len(eids))
    for k in range(len(eids)):
        var trig = studio.entities[eids[k]].is_trigger
        if not trig:
            var ent_h = studio.resolve_entity(eids[k])
            if ent_h.valid():
                var col_p = studio.app.world.get_ptr[ColliderComponent](ent_h)
                if col_p and col_p.value()[unsafe_offset=0].is_trigger:
                    trig = True
        is_trig.append(trig)
    var pens_json = String("[")
    var pen_cnt = 0
    for i in range(len(eids)):
        if is_trig[i]:
            continue
        # Query broadphase overlap_aabb when physics world is present (converts body slots -> body_ids)
        var phys_overlaps = List[Int]()
        var has_phys_i = False
        if phys_opt and body_ids[i] >= 0:
            ref pw = phys_opt.value()[unsafe_offset=0]
            var hit_slots = pw.overlap_aabb(
                aabb_mins[i], aabb_maxs[i], ignore_body_id=body_ids[i]
            )
            for si in range(len(hit_slots)):
                var sl = hit_slots[si]
                if sl >= 0 and sl < len(pw.bodies):
                    phys_overlaps.append(pw.bodies[sl].id)
            has_phys_i = True
        for j in range(i + 1, len(eids)):
            if is_trig[j]:
                continue
            if has_phys_i and body_ids[j] >= 0:
                var hit_bp = False
                for pi in range(len(phys_overlaps)):
                    if phys_overlaps[pi] == body_ids[j]:
                        hit_bp = True
                        break
                if not hit_bp:
                    continue
            var ox = min(aabb_maxs[i].x, aabb_maxs[j].x) - max(aabb_mins[i].x, aabb_mins[j].x)
            var oy = min(aabb_maxs[i].y, aabb_maxs[j].y) - max(aabb_mins[i].y, aabb_mins[j].y)
            var oz = min(aabb_maxs[i].z, aabb_maxs[j].z) - max(aabb_mins[i].z, aabb_mins[j].z)
            if ox > Float32(0.005) and oy > Float32(0.005) and oz > Float32(0.005):
                var depth = min(ox, min(oy, oz))
                var vol = ox * oy * oz
                if pen_cnt > 0:
                    pens_json += ","
                pens_json += (
                    '{"a_entity_id":' + String(eids[i])
                    + ',"a_editor_id":' + String(studio.editor_id_of(eids[i]))
                    + ',"a_name":' + json_quote(studio.entities[eids[i]].name)
                    + ',"b_entity_id":' + String(eids[j])
                    + ',"b_editor_id":' + String(studio.editor_id_of(eids[j]))
                    + ',"b_name":' + json_quote(studio.entities[eids[j]].name)
                    + ',"depth_m":' + _fmt_json_f64(Float64(depth))
                    + ',"overlap_volume_m3":' + _fmt_json_f64(Float64(vol)) + "}"
                )
                pen_cnt += 1
    pens_json += "]"

    # Pairwise symbolic spatial relations
    var rels_json = String("[")
    var rel_cnt = 0
    for i in range(len(eids)):
        if rel_cnt >= max_rels:
            break
        var ca = (aabb_mins[i] + aabb_maxs[i]) * Float32(0.5)
        for j in range(i + 1, len(eids)):
            if rel_cnt >= max_rels:
                break
            var cb = (aabb_mins[j] + aabb_maxs[j]) * Float32(0.5)
            var dist = (ca - cb).length()
            if dist > radius_m:
                continue
            var tags = List[String]()
            var xz_ov = (
                aabb_maxs[i].x >= aabb_mins[j].x and aabb_mins[i].x <= aabb_maxs[j].x
                and aabb_maxs[i].z >= aabb_mins[j].z and aabb_mins[i].z <= aabb_maxs[j].z
            )
            if xz_ov and abs(aabb_mins[i].y - aabb_maxs[j].y) <= Float32(0.05):
                tags.append(String("on_top_of"))
            elif xz_ov and abs(aabb_mins[j].y - aabb_maxs[i].y) <= Float32(0.05):
                tags.append(String("supports"))
            if (
                aabb_mins[i].x >= aabb_mins[j].x and aabb_maxs[i].x <= aabb_maxs[j].x
                and aabb_mins[i].y >= aabb_mins[j].y and aabb_maxs[i].y <= aabb_maxs[j].y
                and aabb_mins[i].z >= aabb_mins[j].z and aabb_maxs[i].z <= aabb_maxs[j].z
            ):
                tags.append(String("inside_bounds"))
            var cam_dx = (ca - cb).dot(studio.cam_right)
            var cam_dz = (ca - cb).dot(studio.cam_fwd)
            if cam_dx < Float32(-0.1):
                tags.append(String("camera_left_of"))
            elif cam_dx > Float32(0.1):
                tags.append(String("camera_right_of"))
            if cam_dz < Float32(-0.1):
                tags.append(String("camera_in_front_of"))
            elif cam_dz > Float32(0.1):
                tags.append(String("camera_behind"))
            var tjson = String("[")
            for ti in range(len(tags)):
                if ti > 0:
                    tjson += ","
                tjson += json_quote(tags[ti])
            tjson += "]"
            if rel_cnt > 0:
                rels_json += ","
            rels_json += (
                '{"a_entity_id":' + String(eids[i])
                + ',"a_editor_id":' + String(studio.editor_id_of(eids[i]))
                + ',"a_name":' + json_quote(studio.entities[eids[i]].name)
                + ',"b_entity_id":' + String(eids[j])
                + ',"b_editor_id":' + String(studio.editor_id_of(eids[j]))
                + ',"b_name":' + json_quote(studio.entities[eids[j]].name)
                + ',"distance_m":' + _fmt_json_f64(Float64(dist))
                + ',"relations":' + tjson + "}"
            )
            rel_cnt += 1
    rels_json += "]"

    return (
        False,
        '{"ok":true,"entity_count":' + String(len(eids))
        + ',"floating_count":' + String(floating_count)
        + ',"buried_count":' + String(buried_count)
        + ',"penetration_count":' + String(pen_cnt)
        + ',"off_frustum_count":' + String(off_frustum_count)
        + ',"unlit_count":' + String(unlit_count)
        + ',"navmesh_baked":' + ("true" if has_nav else "false")
        + ',"nav_walkable_count":' + String(nav_walkable_count)
        + ',"entities":' + ents_json
        + ',"penetrations":' + pens_json
        + ',"relations":' + rels_json
        + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
    )



@no_inline
def _project_point_cam(
    pt: Vec3,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    fov_y_deg: Float32,
    aspect: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Projects `pt` into normalized viewport `(u, v, z_view)` with `u, v in [0, 1]` on screen."""
    var rel = pt - cam_pos
    var zv = rel.dot(cam_fwd)
    var xv = rel.dot(cam_right)
    var yv = rel.dot(cam_up)
    var denom = zv if zv > Float32(0.01) else Float32(0.01)
    var tan_y = max(Float32(0.05), tan(fov_y_deg * Float32(0.01745329252 * 0.5)))
    var tan_x = tan_y * max(Float32(0.1), aspect)
    var ndc_x = xv / (denom * tan_x)
    var ndc_y = yv / (denom * tan_y)
    var u = ndc_x * Float32(0.5) + Float32(0.5)
    var v = Float32(0.5) - ndc_y * Float32(0.5)
    return (u, v, zv)


def _project_aabb_screen(
    aabb_min: Vec3,
    aabb_max: Vec3,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    fov_y_deg: Float32,
    width: Int,
    height: Int,
) -> Tuple[Bool, Bool, Float32, Float32, Float32, Float32, Float32, Float32, Float32]:
    """Returns `(in_frustum, near_clipped, u0, v0, u1, v1, center_u, center_v, area_pct)`."""
    var aspect = Float32(max(1, width)) / Float32(max(1, height))
    var near_z = Float32(0.15)
    var any_in_front = False
    var any_behind = False
    var u0 = Float32(10.0)
    var v0 = Float32(10.0)
    var u1 = Float32(-10.0)
    var v1 = Float32(-10.0)
    var xs = [aabb_min.x, aabb_max.x]
    var ys = [aabb_min.y, aabb_max.y]
    var zs = [aabb_min.z, aabb_max.z]
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                var pr = _project_point_cam(
                    Vec3(xs[ix], ys[iy], zs[iz]), cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg, aspect
                )
                if pr[2] >= near_z:
                    any_in_front = True
                else:
                    any_behind = True
                if pr[0] < u0: u0 = pr[0]
                if pr[0] > u1: u1 = pr[0]
                if pr[1] < v0: v0 = pr[1]
                if pr[1] > v1: v1 = pr[1]
    var c = (aabb_min + aabb_max) * Float32(0.5)
    var pc = _project_point_cam(c, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg, aspect)
    var cu0 = max(Float32(0.0), min(Float32(1.0), u0))
    var cv0 = max(Float32(0.0), min(Float32(1.0), v0))
    var cu1 = max(Float32(0.0), min(Float32(1.0), u1))
    var cv1 = max(Float32(0.0), min(Float32(1.0), v1))
    var area_pct = Float32(0.0)
    var in_frustum = any_in_front and cu1 > cu0 and cv1 > cv0
    if in_frustum:
        area_pct = (cu1 - cu0) * (cv1 - cv0) * Float32(100.0)
    var near_clipped = any_in_front and any_behind and in_frustum
    return (in_frustum, near_clipped, cu0, cv0, cu1, cv1, pc[0], pc[1], area_pct)


def _shading_mode_to_string(mode: Int) -> String:
    if mode == 1:
        return "npr_cel"
    if mode == 2:
        return "stylized_vfx"
    return "pbr"


def _tool_scene_solve_layout(
    doc: JsonDocument,
    args_node: Int,
    active_client_key: Int,
    client_name: String,
    mut studio: FlintStudioState,
    record_undo: Bool,
) -> Tuple[Bool, String]:
    var dry_run = doc.boolean(doc.object_get(args_node, "dry_run") if args_node >= 0 else -1, False)
    if not dry_run and studio.pie.mode != PIE_STOPPED:
        return (True, '{"ok":false,"error":"scene.solve_layout requires PIE to be stopped unless dry_run=true"}')
    var seed = max(1, doc.integer(doc.object_get(args_node, "seed") if args_node >= 0 else -1, 1))
    var settle_ticks = max(0, min(120, doc.integer(doc.object_get(args_node, "settle_ticks") if args_node >= 0 else -1, 0)))

    # Resolve movable target entity slots
    var movable_eids = List[Int]()
    var ed_arr = doc.object_get(args_node, "editor_ids") if args_node >= 0 else -1
    if ed_arr >= 0 and doc.nodes[ed_arr].kind == 4:
        for i in range(doc.array_size(ed_arr)):
            var ep = _parse_strict_json_int(doc, doc.at(ed_arr, i))
            if ep[0] and ep[1] > 0:
                var sl = studio.slot_for_editor_id(UInt64(ep[1]))
                if sl >= 0 and sl not in movable_eids:
                    movable_eids.append(sl)
    var id_arr = _ecs_first_arg_node(doc, args_node, "entity_ids", "targets")
    if id_arr >= 0 and doc.nodes[id_arr].kind == 4:
        for i in range(doc.array_size(id_arr)):
            var it = doc.at(id_arr, i)
            if doc.nodes[it].kind == 2:
                var ip = _parse_strict_json_int(doc, it)
                if ip[0]:
                    if studio.is_alive_id(ip[1]) and ip[1] not in movable_eids:
                        movable_eids.append(ip[1])
                    else:
                        var sl = studio.slot_for_editor_id(UInt64(max(0, ip[1])))
                        if sl >= 0 and sl not in movable_eids:
                            movable_eids.append(sl)
            elif doc.nodes[it].kind == 5:
                var sl = _resolve_entity_ref(studio, doc, it, "entity_id", "editor_id")
                if sl >= 0 and sl not in movable_eids:
                    movable_eids.append(sl)
    if len(movable_eids) == 0:
        var single = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
        if single >= 0:
            movable_eids.append(single)
    if len(movable_eids) == 0:
        return (True, '{"ok":false,"error":"at least one movable target in targets, entity_ids, or editor_ids is required"}')

    # Parse arrangement
    var arr = LayoutArrangement()
    var arr_node = doc.object_get(args_node, "arrangement") if args_node >= 0 else -1
    var surf_mesh_ptr = 0
    if arr_node >= 0 and doc.nodes[arr_node].kind == 5:
        var ak = String(_ecs_first_str_arg5(doc, arr_node, "kind", "type", "mode").strip()).lower()
        if ak == "ring_around":
            arr.kind = ARRANGE_RING_AROUND
        elif ak == "grid_on":
            arr.kind = ARRANGE_GRID_ON
        elif ak == "along_path":
            arr.kind = ARRANGE_ALONG_PATH
        elif ak == "scatter_on":
            arr.kind = ARRANGE_SCATTER_ON
        arr.target_entity_id = _resolve_entity_ref(studio, doc, arr_node, "target_entity_id", "target_editor_id")
        if arr.target_entity_id < 0:
            arr.target_entity_id = _resolve_entity_ref(studio, doc, arr_node, "surface_entity_id", "surface_editor_id")
        var cn = _ecs_first_arg_node(doc, arr_node, "center", "origin")
        if cn >= 0:
            var cr = _parse_vec3_arg(doc, cn, Vec3())
            if cr[0]:
                arr.center = cr[1]
                arr.has_center = True
        arr.radius_m = _parse_finite_f32_arg(doc, doc.object_get(arr_node, "radius_m"), Float32(3.0))[1]
        if doc.object_get(arr_node, "radius") >= 0:
            arr.radius_m = _parse_finite_f32_arg(doc, doc.object_get(arr_node, "radius"), arr.radius_m)[1]
        arr.start_angle_deg = _parse_finite_f32_arg(doc, doc.object_get(arr_node, "start_angle_deg"), Float32(0.0))[1]
        arr.face_inward = doc.boolean(doc.object_get(arr_node, "face_inward"), True)
        arr.cols = doc.integer(doc.object_get(arr_node, "cols"), 0)
        arr.rows = doc.integer(doc.object_get(arr_node, "rows"), 0)
        arr.spacing_x = _parse_finite_f32_arg(doc, doc.object_get(arr_node, "spacing_x"), Float32(1.5))[1]
        arr.spacing_z = _parse_finite_f32_arg(doc, doc.object_get(arr_node, "spacing_z"), Float32(1.5))[1]
        arr.margin_m = _parse_finite_f32_arg(doc, doc.object_get(arr_node, "margin_m"), Float32(0.0))[1]
        arr.align_tangent = doc.boolean(doc.object_get(arr_node, "align_tangent"), True)
        arr.min_dist = _parse_finite_f32_arg(doc, doc.object_get(arr_node, "min_dist"), Float32(0.75))[1]
        arr.align_normal = doc.boolean(doc.object_get(arr_node, "align_normal"), False)
        arr.yaw_jitter = _parse_finite_f32_arg(doc, doc.object_get(arr_node, "yaw_jitter"), Float32(180.0))[1]
        var wp_n = doc.object_get(arr_node, "waypoints")
        if wp_n >= 0 and doc.nodes[wp_n].kind == 4:
            for wi in range(doc.array_size(wp_n)):
                var wr = _parse_vec3_arg(doc, doc.at(wp_n, wi), Vec3())
                if wr[0]:
                    arr.waypoints.append(wr[1])
        if arr.kind == ARRANGE_SCATTER_ON and arr.target_entity_id >= 0 and studio.is_alive_id(arr.target_entity_id):
            var rend_opt = studio.app.resources.get_ptr[ScalableRenderer]()
            var smid = studio.entities[arr.target_entity_id].mesh_id
            if rend_opt and smid >= 0 and smid < len(rend_opt.value()[unsafe_offset=0].cpu_meshes):
                surf_mesh_ptr = Int(Pointer(to=rend_opt.value()[unsafe_offset=0].cpu_meshes[smid]))

    # Parse constraints array
    var constraints = List[LayoutConstraint]()
    var cs_node = doc.object_get(args_node, "constraints") if args_node >= 0 else -1
    if cs_node >= 0 and doc.nodes[cs_node].kind == 4:
        for ci in range(doc.array_size(cs_node)):
            var cn = doc.at(cs_node, ci)
            if cn < 0 or doc.nodes[cn].kind != 5:
                continue
            var ck = String(_ecs_first_str_arg5(doc, cn, "kind", "type").strip()).lower()
            var sub_eid = _resolve_entity_ref(studio, doc, cn, "subject_entity_id", "subject_editor_id")
            if sub_eid < 0:
                sub_eid = _resolve_entity_ref(studio, doc, cn, "entity_id", "editor_id")
            var tgt_eid = _resolve_entity_ref(studio, doc, cn, "target_entity_id", "target_editor_id")
            var tpos_n = _ecs_first_arg_node(doc, cn, "target_pos", "from", "target")
            var tpos_r = _parse_vec3_arg(doc, tpos_n, Vec3())
            var has_tpos = tpos_n >= 0 and doc.nodes[tpos_n].kind == 4 and tpos_r[0]
            if ck == "on_top_of":
                var mg = _parse_finite_f32_arg(doc, doc.object_get(cn, "margin_m"), Float32(0.0))[1]
                var an = doc.boolean(doc.object_get(cn, "align_normal"), False)
                constraints.append(LayoutConstraint.on_top_of(tgt_eid, sub_eid, mg, an))
            elif ck == "flush_against":
                var face = face_from_string(doc.text(doc.object_get(cn, "face"), "+x"))
                var off = _parse_finite_f32_arg(doc, doc.object_get(cn, "offset_m"), Float32(0.0))[1]
                constraints.append(LayoutConstraint.flush_against(tgt_eid, face, off, sub_eid))
            elif ck == "drop_to_surface":
                var md = _parse_finite_f32_arg(doc, doc.object_get(cn, "max_drop_m"), Float32(25.0))[1]
                var mg = _parse_finite_f32_arg(doc, doc.object_get(cn, "margin_m"), Float32(0.0))[1]
                constraints.append(LayoutConstraint.drop_to_surface(md, mg, sub_eid))
            elif ck == "face_target":
                var yo = doc.boolean(doc.object_get(cn, "yaw_only"), True)
                constraints.append(LayoutConstraint.face_target(tgt_eid, tpos_r[1], has_tpos, sub_eid, yo))
            elif ck == "distance_range":
                var mn = _parse_finite_f32_arg(doc, doc.object_get(cn, "min_m"), Float32(0.0))[1]
                var mx = _parse_finite_f32_arg(doc, doc.object_get(cn, "max_m"), Float32(10.0))[1]
                constraints.append(LayoutConstraint.distance_range(mn, mx, tgt_eid, tpos_r[1], has_tpos, sub_eid))
            elif ck == "line_of_sight":
                var wv = doc.boolean(doc.object_get(cn, "want_visible"), True)
                var from_eid = _resolve_entity_ref(studio, doc, cn, "from_entity_id", "from_editor_id")
                if from_eid < 0:
                    from_eid = tgt_eid
                constraints.append(LayoutConstraint.line_of_sight(from_eid, tpos_r[1], has_tpos, wv, sub_eid))
            elif ck == "no_overlap":
                var clr = _parse_finite_f32_arg(doc, doc.object_get(cn, "clearance_m"), Float32(0.02))[1]
                constraints.append(LayoutConstraint.no_overlap(clr, sub_eid))
            elif ck == "keep_walkable_corridor":
                var sp_r = _parse_vec3_arg(doc, doc.object_get(cn, "start"), Vec3(0.0, 0.0, -5.0))
                var gp_r = _parse_vec3_arg(doc, doc.object_get(cn, "goal"), Vec3(0.0, 0.0, 5.0))
                var wd = _parse_finite_f32_arg(doc, doc.object_get(cn, "width_m"), Float32(1.5))[1]
                constraints.append(LayoutConstraint.keep_walkable_corridor(sp_r[1], gp_r[1], wd))

    # Build proxy list from all live enabled entities
    var proxies = List[LayoutEntityProxy]()
    var sync_opt = studio.app.resources.get_ptr[PhysicsSyncStateResource]()
    for i in range(len(studio.entities)):
        ref e = studio.entities[i]
        if not e.alive or not e.enabled:
            continue
        var ab = _entity_world_aabb(studio, i)
        var bid = -1
        if sync_opt:
            var eh = studio.resolve_entity(i)
            if eh.valid():
                var s_opt = sync_opt.value()[unsafe_offset=0].entity_to_slot.get(eh.to_bits())
                if s_opt and s_opt.value() >= 0 and s_opt.value() < len(sync_opt.value()[unsafe_offset=0].tracked):
                    bid = sync_opt.value()[unsafe_offset=0].tracked[s_opt.value()].body_id
        proxies.append(
            LayoutEntityProxy(
                entity_id=i,
                editor_id=studio.editor_id_of(i),
                name=e.name,
                position=e.translation,
                rotation=e.rotation,
                scale=e.scale,
                local_half_extents=ab[2],
                mass=e.mass,
                movable=(i in movable_eids),
                physics_body_id=bid,
            )
        )

    var phys_ptr = 0
    var p_opt = studio.app.resources.get_ptr[PhysicsWorld]()
    if p_opt:
        phys_ptr = Int(p_opt.value())
    var nav_ptr = 0
    var n_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
    if n_opt and n_opt.value()[unsafe_offset=0].navmesh.poly_count() > 0:
        nav_ptr = Int(Pointer(to=n_opt.value()[unsafe_offset=0].navmesh))

    var solved = solve_layout(
        proxies,
        constraints,
        arrangement=arr,
        seed=seed,
        settle_ticks=settle_ticks,
        ground_plane_y=studio.ground_plane_y,
        has_ground_plane=studio.has_ground_plane,
        gravity_y=studio.gravity.y,
        physics_ptr=phys_ptr,
        navmesh_ptr=nav_ptr,
        surface_mesh_ptr=surf_mesh_ptr,
    )

    var ghost_count = 0
    if dry_run:
        # Clear prior layout preview ghosts, then push preview-only AgentGhostPreview wireframes
        # (empty tool_name & raw_payload_json so Approve applies target_pos + target_rot cleanly, never empty replay!)
        var aid = (
            studio.agent_for_mcp_client(active_client_key, client_name)
            if active_client_key != 0
            else studio.agent_bus.ensure_external_mcp_session()
        )
        var accent = agent_role_accent_rgba8(ROLE_SCENE_BUILDER)
        studio.agent_bus.clear_preview_ghosts()
        for pi in range(len(studio.agent_bus.pending_approvals)):
            if studio.agent_bus.pending_approvals[pi].title.startswith("Layout Preview:"):
                studio.agent_bus.pending_approvals[pi].resolved = True
        for ti in range(len(solved.transforms)):
            ref st = solved.transforms[ti]
            var ghost = AgentGhostPreview(
                kind=GHOST_TRANSFORM,
                agent_id=aid,
                step_id=0,
                entity_id=st.entity_id,
                label=st.name,
                target_pos=st.position,
                target_rot=st.rotation,
                half_extents=st.half_extents,
                accent_rgba8=accent,
                from_pos=st.prev_position,
                has_from_pos=True,
            )
            ghost.editor_id = st.editor_id
            studio.agent_bus.add_preview_ghost(ghost.copy())
            var pa = PendingApproval(
                approval_id=0,
                agent_id=aid,
                step_id=0,
                source=APPROVAL_SRC_MCP_TOOL,
                title="Layout Preview: " + st.name,
                summary="scene.solve_layout dry_run preview",
            )
            pa.tool_name = String("")
            pa.raw_payload_json = String("")
            pa.mcp_client_key = active_client_key
            pa.target_editor_id = st.editor_id
            pa.ghost = ghost^
            if studio.agent_bus.queue_approval(pa^) > 0:
                ghost_count += 1
    else:
        # Clear any layout preview ghosts and commit all solved transforms in ONE EditorTransaction
        studio.agent_bus.clear_preview_ghosts()
        for pi in range(len(studio.agent_bus.pending_approvals)):
            if studio.agent_bus.pending_approvals[pi].title.startswith("Layout Preview:"):
                studio.agent_bus.pending_approvals[pi].resolved = True
        var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
        var prev_ids = studio.selected_entity_ids.copy()
        var prev_primary = studio.selected_entity_id
        var prev_anchor = studio.selection_anchor_id
        var aff = List[Int]()
        var prev_suppress = studio._suppress_undo_record
        studio._suppress_undo_record = True
        for ti in range(len(solved.transforms)):
            ref st = solved.transforms[ti]
            _ = studio.set_entity_transform(st.entity_id, st.position, st.rotation, st.scale)
            aff.append(st.entity_id)
        studio._suppress_undo_record = prev_suppress
        studio._sync_ecs_and_physics()
        studio.invalidate_capture_cache()
        if record_undo and len(aff) > 0:
            studio._record_world_tx(
                TX_BATCH_EDIT,
                aff[0],
                aff^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                "Solve Layout (" + String(len(solved.transforms)) + " entities)",
            )

    var xforms_json = String("[")
    var eids_json = String("[")
    for ti in range(len(solved.transforms)):
        ref st = solved.transforms[ti]
        if ti > 0:
            xforms_json += ","
            eids_json += ","
        eids_json += String(st.entity_id)
        xforms_json += (
            '{"entity_id":' + String(st.entity_id)
            + ',"editor_id":' + String(st.editor_id)
            + ',"name":' + json_quote(st.name)
            + ',"prev_position":' + _fmt_vec3_json(st.prev_position)
            + ',"position":' + _fmt_vec3_json(st.position)
            + ',"rotation":' + _fmt_quat_json(st.rotation)
            + ',"scale":' + _fmt_vec3_json(st.scale) + "}"
        )
    xforms_json += "]"
    eids_json += "]"

    var scores_json = String("[")
    for si in range(len(solved.scores)):
        ref sc = solved.scores[si]
        if si > 0:
            scores_json += ","
        scores_json += (
            '{"constraint_index":' + String(sc.constraint_index)
            + ',"kind":' + json_quote(sc.kind)
            + ',"entity_id":' + String(sc.subject_entity_id)
            + ',"score":' + _fmt_json_f64(Float64(sc.score))
            + ',"satisfied":' + ("true" if sc.satisfied else "false")
            + ',"explanation":' + json_quote(sc.explanation) + "}"
        )
    scores_json += "]"

    var conf_json = String("[")
    for ci in range(len(solved.conflicts)):
        if ci > 0:
            conf_json += ","
        conf_json += json_quote(solved.conflicts[ci])
    conf_json += "]"

    return (
        False,
        '{"ok":true,"dry_run":' + ("true" if dry_run else "false")
        + ',"seed":' + String(seed)
        + ',"overall_score":' + _fmt_json_f64(Float64(solved.overall_score))
        + ',"iterations":' + String(solved.iterations)
        + ',"settled_ticks":' + String(solved.settled_ticks)
        + ',"corridor_clear":' + ("true" if solved.corridor_clear else "false")
        + ',"ghost_preview_count":' + String(ghost_count)
        + ',"entity_ids":' + eids_json
        + ',"transforms":' + xforms_json
        + ',"scores":' + scores_json
        + ',"conflicts":' + conf_json
        + ',"undo_depth":' + String(len(studio.undo_stack))
        + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
    )



@no_inline

@no_inline
def dispatch_mcp_ecs_tool(
    tool_name: String,
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    active_client_key: Int,
    client_name: String,
    mut studio: FlintStudioState,
    record_undo: Bool = True,
) -> Tuple[Bool, Bool, String]:
    """Dispatches core ECS & Scene MCP v2 tools. Returns `(handled, is_error, json_payload)`."""
    # 1. ecs.query_entities
    if tool_name == "ecs.query_entities":
        var sub_filter = doc.text(doc.object_get(args_node, "name_contains"), "")
        var col_filter = doc.text(doc.object_get(args_node, "collider"), "")
        var vis_only = doc.boolean(doc.object_get(args_node, "visible_only"), False)

        var items = String("[")
        var matched = 0
        for i in range(len(studio.entities)):
            ref e = studio.entities[i]
            if not e.alive:
                continue
            if vis_only and not (e.visible and e.enabled):
                continue  # only entities that actually draw: Visible and Enabled
            if sub_filter.byte_length() > 0 and e.name.find(sub_filter).or_else(-1) < 0:
                continue
            if col_filter.byte_length() > 0 and _collider_to_string(e.collider_kind) != col_filter:
                continue
            if matched > 0:
                items += ","
            var ent = studio.resolve_entity(e.entity_id)
            var mesh_ref = AssetRef()
            var mat_ref = AssetRef()
            if ent.valid():
                var mr_opt = studio.app.world.get_ptr[MeshRendererComponent](ent)
                if mr_opt:
                    mesh_ref = mr_opt.value()[].mesh_ref.copy()
                    mat_ref = mr_opt.value()[].material_ref.copy()
                var mo_opt = studio.app.world.get_ptr[MaterialOverrideComponent](ent)
                if mo_opt and not mo_opt.value()[].material_ref.is_empty():
                    mat_ref = mo_opt.value()[].material_ref.copy()
            items += (
                '{"entity_id":' + String(e.entity_id)
                + ',"editor_id":' + String(studio.editor_id_of(e.entity_id))
                + ',"name":' + json_quote(e.name)
                + ',"parent_id":' + String(e.parent_id)
                + ',"position":' + _fmt_vec3_json(e.translation)
                + ',"rotation":' + _fmt_quat_json(e.rotation)
                + ',"scale":' + _fmt_vec3_json(e.scale)
                + ',"collider":' + json_quote(_collider_to_string(e.collider_kind))
                + ',"shading_mode":' + json_quote(_shading_mode_to_string(e.shading_mode))
                + ',"mass":' + _fmt_json_f64(Float64(e.mass))
                + ',"visible":' + ("true" if e.visible else "false")
                + ',"enabled":' + ("true" if e.enabled else "false")
                + ',"mesh_id":' + String(e.mesh_id)
                + ',"material_id":' + String(e.material_id)
                + ',"mesh_ref":' + mesh_ref.write_json()
                + ',"material_ref":' + mat_ref.write_json()
                + ',"material_path":' + json_quote(mat_ref.rel_path)
                + "}"
            )
            matched += 1
        items += "]"
        return (
            True,
            False,
            '{"ok":true,"count":' + String(matched)
            + ',"selected_entity_id":' + String(studio.selected_entity_id)
            + ',"state_hash":' + json_quote(String(studio.state_hash()))
            + ',"entities":' + items + "}",
        )


    # 2. ecs.spawn_entity
    if tool_name == "ecs.spawn_entity":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"ecs.spawn_entity requires PIE to be stopped (PIE is active)"}')
        var name = doc.text(doc.object_get(args_node, "name"), "SpawnedEntity")
        var p_res = _parse_vec3_arg(doc, doc.object_get(args_node, "position"), Vec3(0.0, 0.0, 0.0))
        var r_res = _parse_quat_arg(doc, doc.object_get(args_node, "rotation"), Quat(0.0, 0.0, 0.0, 1.0))
        var s_res = _parse_vec3_arg(doc, doc.object_get(args_node, "scale"), Vec3(1.0, 1.0, 1.0))
        var bc_res = _parse_vec3_arg(doc, doc.object_get(args_node, "base_color"), Vec3(0.82, 0.84, 0.88))
        if not (p_res[0] and r_res[0] and s_res[0] and bc_res[0]):
            return (True, True, '{"ok":false,"error":"invalid Vec3/Quat argument"}')
        var col_k = _collider_from_string(doc.text(doc.object_get(args_node, "collider"), "box"))
        var m_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "mass"), Float32(0.0))
        var rg_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "roughness"), Float32(0.38))
        var mt_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "metallic"), Float32(0.10))
        if not (m_res[0] and rg_res[0] and mt_res[0]):
            return (True, True, '{"ok":false,"error":"invalid non-finite numeric argument"}')
        var mass = max(Float32(0.0), m_res[1])
        var rough = rg_res[1]
        var metal = mt_res[1]

        var eid = studio.spawn_entity(
            name=name,
            position=p_res[1],
            rotation=r_res[1],
            scale=s_res[1],
            collider_kind=col_k,
            mass=mass,
            base_color=bc_res[1],
            roughness=rough,
            metallic=metal,
            record_undo=record_undo,
        )
        return (
            True,
            False,
            '{"ok":true,"entity_id":' + String(eid)
            + ',"editor_id":' + String(studio.editor_id_of(eid))
            + ',"name":' + json_quote(name)
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 3. ecs.patch_components
    if tool_name == "ecs.patch_components":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"ecs.patch_components requires PIE to be stopped (PIE is active)"}')
        var eid = doc.integer(doc.object_get(args_node, "entity_id"), -1)
        if eid < 0 or eid >= len(studio.entities) or not studio.entities[eid].alive:
            return (True, True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
        var nd = studio.entities[eid].copy()
        var n_node = doc.object_get(args_node, "name")
        if n_node >= 0 and doc.nodes[n_node].kind == 3:
            nd.name = doc.text(n_node)
        var p_node = doc.object_get(args_node, "position")
        if p_node >= 0:
            var pr = _parse_vec3_arg(doc, p_node, nd.translation)
            if not pr[0]:
                return (True, True, '{"ok":false,"error":"invalid position"}')
            nd.translation = pr[1]
        var r_node = doc.object_get(args_node, "rotation")
        if r_node >= 0:
            var rr = _parse_quat_arg(doc, r_node, nd.rotation)
            if not rr[0]:
                return (True, True, '{"ok":false,"error":"invalid rotation"}')
            nd.rotation = rr[1]
        var s_node = doc.object_get(args_node, "scale")
        if s_node >= 0:
            var sr = _parse_vec3_arg(doc, s_node, nd.scale)
            if not sr[0]:
                return (True, True, '{"ok":false,"error":"invalid scale"}')
            nd.scale = sr[1]
        var bc_node = doc.object_get(args_node, "base_color")
        if bc_node >= 0:
            var br = _parse_vec3_arg(doc, bc_node, nd.base_color)
            if not br[0]:
                return (True, True, '{"ok":false,"error":"invalid base_color"}')
            nd.base_color = br[1]
        var rg_node = doc.object_get(args_node, "roughness")
        if rg_node >= 0:
            var rg_r = _parse_finite_f32_arg(doc, rg_node, nd.roughness)
            if not rg_r[0]:
                return (True, True, '{"ok":false,"error":"invalid roughness"}')
            nd.roughness = max(Float32(0.04), min(Float32(1.0), rg_r[1]))
        var mt_node = doc.object_get(args_node, "metallic")
        if mt_node >= 0:
            var mt_r = _parse_finite_f32_arg(doc, mt_node, nd.metallic)
            if not mt_r[0]:
                return (True, True, '{"ok":false,"error":"invalid metallic"}')
            nd.metallic = max(Float32(0.0), min(Float32(1.0), mt_r[1]))
        var ms_node = doc.object_get(args_node, "mass")
        if ms_node >= 0:
            var ms_r = _parse_finite_f32_arg(doc, ms_node, nd.mass)
            if not ms_r[0]:
                return (True, True, '{"ok":false,"error":"invalid mass"}')
            nd.mass = max(Float32(0.0), ms_r[1])
        var vis_node = doc.object_get(args_node, "visible")
        if vis_node >= 0 and doc.nodes[vis_node].kind == 1:
            nd.visible = doc.boolean(vis_node)
        var ckey = UInt64(max(0, doc.integer(doc.object_get(args_node, "coalesce_key"), 0)))

        _ = studio.commit_node_edit(eid, nd^, "MCP Patch", ckey)
        return (
            True,
            False,
            '{"ok":true,"entity_id":' + String(eid)
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 4. ecs.despawn_entity
    if tool_name == "ecs.despawn_entity":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"ecs.despawn_entity requires PIE to be stopped (PIE is active)"}')
        var eid = doc.integer(doc.object_get(args_node, "entity_id"), -1)
        if not studio.despawn_entity(eid, record_undo=record_undo):
            return (True, True, '{"ok":false,"error":"entity not found or already despawned"}')
        return (
            True,
            False,
            '{"ok":true,"despawned":true,"entity_id":' + String(eid)
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 15. scene.save
    if tool_name == "scene.save":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"scene.save requires PIE to be stopped (PIE is active)"}')
        var raw_path = _first_str_arg(doc, args_node, "path", "scene_path", "file_path")
        if raw_path.byte_length() == 0:
            return (True, True, '{"ok":false,"error":"path string is required"}')
        var safe_path: String
        var rel_path: String
        try:
            var san = _sanitize_workspace_rel_and_abs(workspace_root, raw_path, allow_root_dir=False)
            safe_path = san[0]
            rel_path = san[1]
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected path: " + String(e)) + "}")
        if not _has_valid_scene_ext_and_stem(safe_path):
            return (True, True, '{"ok":false,"error":"scene path must have a non-empty filename ending with .flscn or .flscnb"}')
        if is_directory(safe_path, follow_symlinks=True):
            return (True, True, '{"ok":false,"error":"scene path is a directory"}')
        if not studio.save_scene_file(safe_path):
            return (True, True, '{"ok":false,"error":"failed to save scene file"}')
        return (
            True,
            False,
            '{"ok":true,"path":' + json_quote(rel_path)
            + ',"entity_count":' + String(studio.live_entity_count())
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 16. scene.load
    if tool_name == "scene.load":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"scene.load requires PIE to be stopped (PIE is active)"}')
        var raw_path = _first_str_arg(doc, args_node, "path", "scene_path", "file_path")
        if raw_path.byte_length() == 0:
            return (True, True, '{"ok":false,"error":"path string is required"}')
        var safe_path: String
        var rel_path: String
        try:
            var san = _sanitize_workspace_rel_and_abs(workspace_root, raw_path, allow_root_dir=False)
            safe_path = san[0]
            rel_path = san[1]
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected path: " + String(e)) + "}")
        if not _has_valid_scene_ext_and_stem(safe_path):
            return (True, True, '{"ok":false,"error":"scene path must have a non-empty filename ending with .flscn or .flscnb"}')
        if is_directory(safe_path, follow_symlinks=True):
            return (True, True, '{"ok":false,"error":"scene path is a directory"}')
        var raw_bytes = read_bytes(safe_path)
        if len(raw_bytes) == 0:
            return (True, True, '{"ok":false,"error":"scene file missing or empty"}')
        if not studio.load_scene_file(safe_path):
            return (True, True, '{"ok":false,"error":"failed to parse or load scene file"}')
        return (
            True,
            False,
            '{"ok":true,"path":' + json_quote(rel_path)
            + ',"entity_count":' + String(studio.live_entity_count())
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 17. scene.set_entity_enabled
    if tool_name == "scene.set_entity_enabled":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"scene.set_entity_enabled requires PIE to be stopped (PIE is active)"}')
        var eid_node = doc.object_get(args_node, "entity_id")
        var en_node = doc.object_get(args_node, "enabled")
        var eid_parsed = _parse_strict_json_int(doc, eid_node)
        if not eid_parsed[0]:
            return (True, True, '{"ok":false,"error":"integer entity_id is required"}')
        if en_node < 0 or doc.nodes[en_node].kind != 1:
            return (True, True, '{"ok":false,"error":"boolean enabled is required"}')
        var eid = eid_parsed[1]
        if eid < 0 or eid >= len(studio.entities) or not studio.entities[eid].alive:
            return (True, True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
        var enabled = doc.boolean(en_node, True)
        var nd = studio.entities[eid].copy()
        # The Inspector's Enabled switch (SMET meta `enabled`): gameplay/colliders off and the mesh
        # hidden, while the separate Visible switch keeps its own value.
        nd.enabled = enabled
        var ckey = UInt64(max(0, doc.integer(doc.object_get(args_node, "coalesce_key"), 0)))
        if not studio.commit_node_edit(eid, nd^, "MCP Set Entity Enabled", ckey):
            return (True, True, '{"ok":false,"error":"failed to update entity enabled state"}')
        return (
            True,
            False,
            '{"ok":true,"entity_id":' + String(eid)
            + ',"enabled":' + ("true" if studio.entities[eid].enabled else "false")
            + ',"visible":' + ("true" if studio.entities[eid].visible else "false")
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 18. entity.set_transform
    if tool_name == "entity.set_transform":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"entity.set_transform requires PIE to be stopped (PIE is active)"}')
        var eid_node = doc.object_get(args_node, "entity_id")
        var eid_parsed = _parse_strict_json_int(doc, eid_node)
        if not eid_parsed[0]:
            return (True, True, '{"ok":false,"error":"integer entity_id is required"}')
        var eid = eid_parsed[1]
        if eid < 0 or eid >= len(studio.entities) or not studio.entities[eid].alive:
            return (True, True, '{"ok":false,"error":"invalid or non-existent entity_id"}')

        var p_node = doc.object_get(args_node, "position")
        var r_node = doc.object_get(args_node, "rotation")
        var s_node = doc.object_get(args_node, "scale")
        if p_node < 0 and r_node < 0 and s_node < 0:
            return (True, True, '{"ok":false,"error":"at least one of position, rotation, or scale is required"}')

        var pos = studio.entities[eid].translation
        var rot = studio.entities[eid].rotation
        var scl = studio.entities[eid].scale

        if p_node >= 0:
            var pr = _parse_vec3_arg(doc, p_node, pos)
            if not pr[0]:
                return (True, True, '{"ok":false,"error":"invalid position (expected 3 finite numbers)"}')
            pos = pr[1]
        if r_node >= 0:
            var rr = _parse_quat4_arg(doc, r_node, rot)
            if not rr[0]:
                return (True, True, '{"ok":false,"error":"invalid rotation (expected 4 finite numbers [x,y,z,w])"}')
            rot = rr[1]
        if s_node >= 0:
            var sr = _parse_vec3_arg(doc, s_node, scl)
            if not sr[0]:
                return (True, True, '{"ok":false,"error":"invalid scale (expected 3 finite numbers)"}')
            scl = sr[1]

        var ckey = UInt64(max(0, doc.integer(doc.object_get(args_node, "coalesce_key"), 0)))
        if not studio.set_entity_transform(eid, pos, rot, scl, coalesce_key=ckey):
            return (True, True, '{"ok":false,"error":"failed to apply entity transform"}')
        return (
            True,
            False,
            '{"ok":true,"entity_id":' + String(eid)
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )

    if tool_name == "ecs.inspect_components":
        var r = mcp_tool_ecs_inspect_components(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "scene.inspect_semantic":
        var r = mcp_tool_scene_inspect_semantic(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "scene.solve_layout":
        var r = _tool_scene_solve_layout(doc, args_node, active_client_key, client_name, studio, record_undo)
        return (True, r[0], r[1])

    return (False, False, "")
