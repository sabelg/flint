"""Flint Studio MCP v2 Pure-Mojo Character Groom, Wardrobe & Conformance Handlers (`flint.studio.mcp_char`).

100% Pure Mojo 1.2 (Apache-2.0 clean-room engine; `.cbhair` v3 / `.cbbind` v1 & wardrobe/conformance
architecture adapted from MIT-licensed `directed-games/charbaby` — zero Blender/PyTorch/Rust deps):
  Exposes 5 composable `char.*` MCP tools backed by `CharStudioSession`:
    Read-only inspection (`mutating=False, shared_readonly=True`):
      1. `char.audit_glb`        — independent binary GLB 2.0 conformance & role-budget (`hero`/`npc`/`crowd`) guard
      2. `char.fit_capsules`     — auto-fit bone-aligned collision capsules from skinned/unskinned character GLB
    Mutating authoring (`mutating=True`, allowed for `ROLE_SCENE_BUILDER`):
      3. `char.groom_bind`       — load `.cbhair` v3 or preset, apply semantic edits, barycentric-bind to head mesh, export `.cbhair`/`.cbbind`/`.glb`, optional Studio spawn
      4. `char.groom_sim`        — step Cosserat/XPBD guide-strand dynamics with head/neck capsule collision, optional `.glb` export
      5. `char.wardrobe_conform` — conform layered garment(s) over body with zero pokethrough + protected occluded-body culling, optional `.glb` export & Studio spawn
"""
from std.collections import List
from std.math import max, min

from flint.anim.groom_v5 import (
    HairCollisionCapsule,
    ZONE_CROWN,
    build_canonical_groom_preset,
    build_canonical_head_mesh,
    decode_cbhair_v3,
    edit_groom_part,
    edit_groom_zone_length,
    encode_cbbind_v1,
    encode_cbhair_v3,
    evaluate_bound_world_curves,
    groom_curves_to_ribbon_mesh,
    step_groom_cosserat_xpbd,
    trim_groom_hem,
    bind_groom_to_head_mesh,
    GroomSimState,
)
from flint.anim.wardrobe_fit import (
    CharStudioSession,
    build_demo_dressed_character,
    conform_garment_to_body,
    cull_occluded_body_faces,
    fit_bone_collision_capsules,
    glb_conformance_json,
    validate_glb_character_conformance,
)
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import merge_native_model_meshes, write_native_glb
from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh, NativeModel, NativeNode
from flint.core.math import Vec3
from flint.devtools.mcp_transport import (
    _fmt_vec3_json,
    _parse_vec3_arg,
    _sanitize_workspace_path,
    sanitize_output_path,
)
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_file_durable
from flint.render.material_graph import MaterialAsset
from flint.render.render_world import ScalableRenderer
from flint.studio.studio_app import FlintStudioState


def _ensure_char_session(mut studio: FlintStudioState):
    if not studio.app.resources.has[CharStudioSession]():
        studio.app.insert_resource(CharStudioSession())


def _vec3_arg_char(doc: JsonDocument, node: Int, fallback: Vec3) -> Vec3:
    var r = _parse_vec3_arg(doc, node, fallback)
    return r[1] if r[0] else fallback


def _write_mesh_glb(path: String, mesh: NativeMesh) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    var model = NativeModel()
    model.meshes.append(mesh.copy())
    var node = NativeNode()
    node.name = mesh.name if mesh.name.byte_length() > 0 else String("CharMesh")
    node.mesh = 0
    model.nodes.append(node^)
    model.roots.append(0)
    return write_native_glb(path, model)


def _write_bytes_safe(path: String, var data: List[UInt8]) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    return write_file_durable(path, data)


def _mesh_half_extents_char(m: NativeMesh) -> Vec3:
    var n = len(m.positions) // 3
    if n <= 0:
        return Vec3(0.2, 0.2, 0.2)
    var lo = Vec3(m.positions[0], m.positions[1], m.positions[2])
    var hi = lo
    for i in range(1, n):
        var p = Vec3(m.positions[i * 3], m.positions[i * 3 + 1], m.positions[i * 3 + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var he = (hi - lo) * Float32(0.5)
    return Vec3(max(Float32(0.02), he.x), max(Float32(0.02), he.y), max(Float32(0.02), he.z))


def _spawn_char_mesh(
    mut studio: FlintStudioState,
    mesh: NativeMesh,
    name: String,
    base_color: Vec3,
) -> Tuple[Int, Int, Int]:
    var he = _mesh_half_extents_char(mesh)
    var mid = 0
    var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    if rend_opt and mesh.triangle_count() > 0:
        ref ren = rend_opt.value()[unsafe_offset=0]
        var mat_id = ren.register_material(
            MaterialAsset(base_color=base_color, roughness=Float32(0.38), metallic=Float32(0.05))
        )
        mid = ren.register_mesh(mesh, mat_id, build_lods=False)
    var eid = studio.spawn_entity(
        name=name,
        position=Vec3(),
        collider_half_extents=he,
        base_color=base_color,
        roughness=Float32(0.38),
        metallic=Float32(0.05),
        mesh_id=mid,
        record_undo=True,
    )
    return (eid, mid, mesh.triangle_count())


@no_inline
def char_tools_list_json() -> String:
    var s = String("")
    s += ',{"name":"char.groom_bind","description":"Loads a canonical .cbhair v3 groom or preset (platinum_bob, spiky_crop, layered_wave, side_part_swept), applies optional semantic edits (trim_m, length_scale, part_x_norm), binds barycentrically to a head GLB (or canonical head) with topology hash validation, and optionally exports .cbhair/.cbbind/ribbon .glb and spawns in Studio.","inputSchema":{"type":"object","properties":{"preset":{"type":"string"},"cbhair_path":{"type":"string"},"head_glb":{"type":"string"},"character_id":{"type":"string"},"num_guides":{"type":"integer"},"trim_m":{"type":"number"},"length_scale":{"type":"number"},"part_x_norm":{"type":"number"},"card_mode":{"type":"boolean"},"out_cbhair":{"type":"string"},"out_cbbind":{"type":"string"},"out_glb":{"type":"string"},"spawn":{"type":"boolean"}}}}'
    s += ',{"name":"char.groom_sim","description":"Advances Cosserat/XPBD inextensible guide-strand hair dynamics against fitted head/neck collision capsules and optionally exports the simulated Marschner ribbon/card GLB.","inputSchema":{"type":"object","properties":{"steps":{"type":"integer"},"dt":{"type":"number"},"wind":{"type":"array"},"gravity":{"type":"array"},"card_mode":{"type":"boolean"},"out_glb":{"type":"string"}}}}'
    s += ',{"name":"char.wardrobe_conform","description":"Conforms layered garment mesh(es) outside a body mesh with zero pokethrough (BVH push-out + Laplacian smoothing) and culls occluded under-garment body triangles while protecting head/hands/feet.","inputSchema":{"type":"object","properties":{"body_glb":{"type":"string"},"garment_glb":{"type":"string"},"offset_m":{"type":"number"},"smooth_iters":{"type":"integer"},"cull_occluded":{"type":"boolean"},"out_garment_glb":{"type":"string"},"out_body_glb":{"type":"string"},"spawn":{"type":"boolean"}}}}'
    s += ',{"name":"char.fit_capsules","description":"Read-only bone-aligned collision capsule auto-fitter from a workspace rigged character GLB (or demo character torso), returning capsule endpoints and radii for hair/cloth/ragdoll physics.","inputSchema":{"type":"object","properties":{"glb_path":{"type":"string"}}}}'
    s += ',{"name":"char.audit_glb","description":"Read-only independent binary GLB 2.0 character conformance & role-budget guard (hero <= 120k, npc <= 45k, crowd <= 12k tris) checking single-BIN layout, accessor/bufferView bounds, skin joints, and morph targets.","inputSchema":{"type":"object","required":["glb_path"],"properties":{"glb_path":{"type":"string"},"role":{"type":"string"}}}}'
    return s^


@no_inline
def dispatch_mcp_char_tool(
    tool_name: String,
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    mut studio: FlintStudioState,
) -> Tuple[Bool, Bool, String]:
    """Dispatches `char.*` MCP tools; returns `(handled, is_error, result_json)`."""
    if not tool_name.startswith("char."):
        return (False, False, "")

    _ensure_char_session(studio)
    var copt = studio.app.resources.get_ptr_mut[CharStudioSession]()
    if not copt:
        return (True, True, '{"ok":false,"error":"CharStudioSession resource unavailable"}')

    if tool_name == "char.audit_glb":
        var raw_glb = doc.text(doc.object_get(args_node, "glb_path"), "") if args_node >= 0 else String("")
        var role = doc.text(doc.object_get(args_node, "role"), "hero") if args_node >= 0 else String("hero")
        if raw_glb.byte_length() == 0:
            return (True, True, '{"ok":false,"error":"char.audit_glb requires glb_path"}')
        var safe_in: String
        try:
            safe_in = _sanitize_workspace_path(workspace_root, raw_glb, allow_root_dir=False)
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        var raw = read_bytes(safe_in)
        if len(raw) == 0:
            return (True, True, '{"ok":false,"error":"Unreadable or empty GLB file"}')
        var rep = validate_glb_character_conformance(raw, role)
        return (True, not rep.ok, glb_conformance_json(rep))

    if tool_name == "char.fit_capsules":
        var raw_glb = doc.text(doc.object_get(args_node, "glb_path"), "") if args_node >= 0 else String("")
        var model = NativeModel()
        if raw_glb.byte_length() > 0:
            var safe_in: String
            try:
                safe_in = _sanitize_workspace_path(workspace_root, raw_glb, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
            model = load_native_glb(safe_in)
            if len(model.meshes) == 0:
                return (True, True, '{"ok":false,"error":"Failed to load GLB meshes for capsule fitting"}')
        else:
            var demo = build_demo_dressed_character()
            model.meshes.append(demo[0].copy())
        var caps = fit_bone_collision_capsules(model)
        var arr = String("[")
        for i in range(len(caps)):
            if i > 0:
                arr += ","
            ref cp = caps[i]
            arr += (
                '{"bone_index":' + String(cp.bone_index)
                + ',"bone_name":' + json_quote(cp.bone_name)
                + ',"p0":' + _fmt_vec3_json(cp.p0)
                + ',"p1":' + _fmt_vec3_json(cp.p1)
                + ',"radius_m":' + String(Float64(cp.radius_m))
                + ',"vertex_count":' + String(cp.vertex_count) + "}"
            )
        arr += "]"
        return (True, False, '{"ok":true,"capsule_count":' + String(len(caps)) + ',"capsules":' + arr + "}")

    if tool_name == "char.groom_bind":
        var preset = doc.text(doc.object_get(args_node, "preset"), "platinum_bob") if args_node >= 0 else String("platinum_bob")
        var raw_cbh = doc.text(doc.object_get(args_node, "cbhair_path"), "") if args_node >= 0 else String("")
        var raw_head = doc.text(doc.object_get(args_node, "head_glb"), "") if args_node >= 0 else String("")
        var char_id = doc.text(doc.object_get(args_node, "character_id"), "hero") if args_node >= 0 else String("hero")
        var num_guides = max(12, min(512, Int(doc.number(doc.object_get(args_node, "num_guides"), 72.0) if args_node >= 0 else 72.0)))
        var trim_m = Float32(doc.number(doc.object_get(args_node, "trim_m"), 0.0) if args_node >= 0 else 0.0)
        var len_scale = Float32(doc.number(doc.object_get(args_node, "length_scale"), 1.0) if args_node >= 0 else 1.0)
        var part_node = doc.object_get(args_node, "part_x_norm") if args_node >= 0 else -1
        var card_mode = doc.boolean(doc.object_get(args_node, "card_mode"), False) if args_node >= 0 else False
        var spawn = doc.boolean(doc.object_get(args_node, "spawn"), False) if args_node >= 0 else False

        var groom = build_canonical_groom_preset(preset, num_guides, 8)
        if raw_cbh.byte_length() > 0:
            try:
                var safe_cbh = _sanitize_workspace_path(workspace_root, raw_cbh, allow_root_dir=False)
                groom = decode_cbhair_v3(read_bytes(safe_cbh))
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
            if not groom.ok:
                return (True, True, '{"ok":false,"error":' + json_quote(groom.error) + "}")

        if len_scale != Float32(1.0):
            edit_groom_zone_length(groom, ZONE_CROWN, len_scale, all_zones=True)
        if trim_m > Float32(0.0):
            trim_groom_hem(groom, trim_m)
        if part_node >= 0:
            edit_groom_part(groom, Float32(doc.number(part_node, 0.0)))

        var head_mesh = build_canonical_head_mesh()
        if raw_head.byte_length() > 0:
            try:
                var safe_head = _sanitize_workspace_path(workspace_root, raw_head, allow_root_dir=False)
                var hmod = load_native_glb(safe_head)
                if len(hmod.meshes) == 0:
                    return (True, True, '{"ok":false,"error":"Failed to load head_glb meshes"}')
                head_mesh = merge_native_model_meshes(hmod)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var binding = bind_groom_to_head_mesh(groom, head_mesh, char_id)
        if not binding.ok:
            return (True, True, '{"ok":false,"error":' + json_quote(binding.error) + "}")

        var world_curves = evaluate_bound_world_curves(groom, binding, head_mesh)
        var sim = GroomSimState.from_bound_curves(groom.num_guides, groom.points_per_guide, world_curves)
        var hair_mesh = groom_curves_to_ribbon_mesh(groom, world_curves, binding.head_center, 2, card_mode)

        ref sess = copt.value()[unsafe_offset=0]
        sess.has_groom = True
        sess.groom = groom.copy()
        sess.binding = binding.copy()
        sess.sim = sim^
        sess.head_mesh = head_mesh.copy()
        sess.revision += 1

        var raw_out_cbh = doc.text(doc.object_get(args_node, "out_cbhair"), "") if args_node >= 0 else String("")
        var raw_out_cbb = doc.text(doc.object_get(args_node, "out_cbbind"), "") if args_node >= 0 else String("")
        var raw_out_glb = doc.text(doc.object_get(args_node, "out_glb"), "") if args_node >= 0 else String("")
        var wrote_cbh = False
        var wrote_cbb = False
        var wrote_glb = False
        if raw_out_cbh.byte_length() > 0:
            try:
                wrote_cbh = _write_bytes_safe(sanitize_output_path(workspace_root, raw_out_cbh), encode_cbhair_v3(groom))
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if raw_out_cbb.byte_length() > 0:
            try:
                wrote_cbb = _write_bytes_safe(sanitize_output_path(workspace_root, raw_out_cbb), encode_cbbind_v1(binding))
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if raw_out_glb.byte_length() > 0:
            try:
                wrote_glb = _write_mesh_glb(sanitize_output_path(workspace_root, raw_out_glb), hair_mesh)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var spawned_eid = -1
        var spawned_mid = 0
        if spawn:
            var sp = _spawn_char_mesh(studio, hair_mesh, groom.style_name + "_Hair", groom.material.albedo_tint)
            spawned_eid = sp[0]
            spawned_mid = sp[1]

        var out = (
            '{"ok":true,"style_name":' + json_quote(groom.style_name)
            + ',"asset_hash":' + json_quote(binding.asset_hash)
            + ',"target_topology_hash":' + json_quote(binding.target_topology_hash)
            + ',"num_guides":' + String(groom.num_guides)
            + ',"max_root_error_mm":' + String(Float64(binding.max_root_error_mm))
            + ',"hair_triangles":' + String(hair_mesh.triangle_count())
            + ',"wrote_cbhair":' + ("true" if wrote_cbh else "false")
            + ',"wrote_cbbind":' + ("true" if wrote_cbb else "false")
            + ',"wrote_glb":' + ("true" if wrote_glb else "false")
            + ',"spawned_entity_id":' + String(spawned_eid)
            + ',"spawned_mesh_id":' + String(spawned_mid) + "}"
        )
        return (True, False, out^)

    if tool_name == "char.groom_sim":
        ref sess = copt.value()[unsafe_offset=0]
        if not sess.has_groom:
            return (True, True, '{"ok":false,"error":"No bound groom in session; call char.groom_bind first"}')
        var steps = max(1, min(120, Int(doc.number(doc.object_get(args_node, "steps"), 12.0) if args_node >= 0 else 12.0)))
        var dt = Float32(doc.number(doc.object_get(args_node, "dt"), 1.0 / 60.0) if args_node >= 0 else 1.0 / 60.0)
        var wind = _vec3_arg_char(doc, doc.object_get(args_node, "wind") if args_node >= 0 else -1, Vec3(1.5, 0.0, 0.4))
        var grav = _vec3_arg_char(doc, doc.object_get(args_node, "gravity") if args_node >= 0 else -1, Vec3(0.0, -9.81, 0.0))
        var card_mode = doc.boolean(doc.object_get(args_node, "card_mode"), False) if args_node >= 0 else False
        var raw_out_glb = doc.text(doc.object_get(args_node, "out_glb"), "") if args_node >= 0 else String("")

        var caps = List[HairCollisionCapsule]()
        caps.append(
            HairCollisionCapsule(
                sess.binding.head_center - Vec3(0.0, sess.binding.head_radius_m * Float32(0.45), 0.0),
                sess.binding.head_center + Vec3(0.0, sess.binding.head_radius_m * Float32(0.45), 0.0),
                sess.binding.head_radius_m * Float32(0.95),
            )
        )
        for _ in range(steps):
            step_groom_cosserat_xpbd(sess.sim, sess.groom, caps, dt, grav, wind)

        var hair_mesh = groom_curves_to_ribbon_mesh(sess.groom, sess.sim.positions, sess.binding.head_center, 2, card_mode)
        var wrote_glb = False
        if raw_out_glb.byte_length() > 0:
            try:
                wrote_glb = _write_mesh_glb(sanitize_output_path(workspace_root, raw_out_glb), hair_mesh)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var out = (
            '{"ok":true,"steps":' + String(steps)
            + ',"collision_contacts":' + String(sess.sim.collision_contacts)
            + ',"max_displacement_m":' + String(Float64(sess.sim.max_displacement_m))
            + ',"hair_triangles":' + String(hair_mesh.triangle_count())
            + ',"wrote_glb":' + ("true" if wrote_glb else "false") + "}"
        )
        return (True, False, out^)

    if tool_name == "char.wardrobe_conform":
        var raw_body = doc.text(doc.object_get(args_node, "body_glb"), "") if args_node >= 0 else String("")
        var raw_garm = doc.text(doc.object_get(args_node, "garment_glb"), "") if args_node >= 0 else String("")
        var offset_m = Float32(doc.number(doc.object_get(args_node, "offset_m"), 0.005) if args_node >= 0 else 0.005)
        var smooth_iters = Int(doc.number(doc.object_get(args_node, "smooth_iters"), 2.0) if args_node >= 0 else 2.0)
        var cull_occ = doc.boolean(doc.object_get(args_node, "cull_occluded"), True) if args_node >= 0 else True
        var spawn = doc.boolean(doc.object_get(args_node, "spawn"), False) if args_node >= 0 else False

        var demo = build_demo_dressed_character()
        var body_mesh = demo[0].copy()
        var garm_mesh = demo[1].copy()
        if raw_body.byte_length() > 0:
            try:
                var bm = load_native_glb(_sanitize_workspace_path(workspace_root, raw_body, allow_root_dir=False))
                if len(bm.meshes) == 0:
                    return (True, True, '{"ok":false,"error":"Failed to load body_glb"}')
                body_mesh = merge_native_model_meshes(bm)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if raw_garm.byte_length() > 0:
            try:
                var gm = load_native_glb(_sanitize_workspace_path(workspace_root, raw_garm, allow_root_dir=False))
                if len(gm.meshes) == 0:
                    return (True, True, '{"ok":false,"error":"Failed to load garment_glb"}')
                garm_mesh = merge_native_model_meshes(gm)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var cres = conform_garment_to_body(body_mesh, garm_mesh, offset_m, smooth_iters)
        ref conf_garment = cres[0]
        ref conf_rep = cres[1]

        var culled_body = body_mesh.copy()
        var culled_tris = 0
        var reduction_pct = Float32(0.0)
        if cull_occ:
            var cr = cull_occluded_body_faces(body_mesh, conf_garment)
            culled_body = cr[0].copy()
            culled_tris = cr[1].culled_triangles
            reduction_pct = cr[1].reduction_pct

        var raw_out_g = doc.text(doc.object_get(args_node, "out_garment_glb"), "") if args_node >= 0 else String("")
        var raw_out_b = doc.text(doc.object_get(args_node, "out_body_glb"), "") if args_node >= 0 else String("")
        var wrote_g = False
        var wrote_b = False
        if raw_out_g.byte_length() > 0:
            try:
                wrote_g = _write_mesh_glb(sanitize_output_path(workspace_root, raw_out_g), conf_garment)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if raw_out_b.byte_length() > 0:
            try:
                wrote_b = _write_mesh_glb(sanitize_output_path(workspace_root, raw_out_b), culled_body)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var spawned_n = 0
        if spawn:
            if _spawn_char_mesh(studio, culled_body, "CharacterBody_Culled", Vec3(0.84, 0.69, 0.58))[0] >= 0:
                spawned_n += 1
            if _spawn_char_mesh(studio, conf_garment, "CharacterGarment_Conformed", Vec3(0.24, 0.44, 0.66))[0] >= 0:
                spawned_n += 1

        var out = (
            '{"ok":' + ("true" if conf_rep.ok else "false")
            + ',"initial_penetrations":' + String(conf_rep.initial_penetrations)
            + ',"pushed_vertices":' + String(conf_rep.pushed_vertices)
            + ',"remaining_penetrations":' + String(conf_rep.remaining_penetrations)
            + ',"max_push_m":' + String(Float64(conf_rep.max_push_m))
            + ',"culled_body_triangles":' + String(culled_tris)
            + ',"body_reduction_pct":' + String(Float64(reduction_pct))
            + ',"wrote_garment_glb":' + ("true" if wrote_g else "false")
            + ',"wrote_body_glb":' + ("true" if wrote_b else "false")
            + ',"spawned_entities":' + String(spawned_n) + "}"
        )
        return (True, not conf_rep.ok, out^)

    return (False, False, "")
