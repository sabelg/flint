"""Flint Studio MCP v2 Assets, CAD, MeshQA, PBR Atlas, Video, VFX & Pipeline Domain Handlers
(`flint.studio.mcp_assets`).

Extracted out of `studio_mcp_handlers.mojo` to isolate asset revision, character refinement,
VFX compilation, procedural studies, CAD B-Rep/STEP/DXF, MeshQA & 3D benchmarking (via shared
`merge_native_model_meshes` + GLB/STL export), PBR atlas synthesis, explainers, virtual-mesh
packing, video/reel rendering, SfM poses, floorplans, octa impostors, and city-world export.
"""
from std.collections import List
from std.math import abs, max, min
from std.memory import bitcast
from flint.ai.arena import ArenaReport, run_arena_benchmark
from flint.assets.asset_ref import AssetRef
from flint.assets.cooker_v2 import DEFAULT_COOK_CACHE_DIR, cook_workspace
from flint.assets.flpk_v3 import ASSET_KIND_RAW, Handle
from flint.assets.server import AssetServer, CookedMeshAsset
from flint.ai.game_verify import GameVerifyReport, verify_agent_env
from flint.ai.learning_envs import BigOWarehouseEnv, HarmonyChordBandEnv, PidRocketLanderEnv
from flint.anim.char_refine import (
    align_feet_flat,
    align_skeleton_bind_pose,
    clean_dressed_character_weights,
    solve_fist_grip_socket,
    validate_character_model,
)
from flint.anim.rig_pipe import eval_rig_pipe, render_rig_contact_sheet_png
from flint.anim.neko_animator import (
    run_neko_anim_agent_demo,
    run_neko_anim_demo,
    run_neko_anim_presets_suite,
)
from flint.procedural.cad_agent_session import (
    CadAgentSession,
    run_cadio_agent_demo,
    run_e1_e4_evidence_suite,
    run_motor_plate_fit_suite,
)
from flint.render.mojo_to_wgsl import (
    compile_mojo_shader_to_wgsl,
    sample_mojo_compute_particle_shader,
    sample_mojo_pbr_raymarch_shader,
    sample_mojo_texture_pbr_shader,
    sample_mojo_workgroup_reduce_shader,
)
from flint.render.threert_hybrid_bridge import (
    format_threert_bench_json,
    run_threert_hybrid_benchmark,
)
from flint.ml.uspace_stream import (
    run_uspace_mask_streamlink_suite,
    run_uspace_qa_benchmark,
    run_uspace_stream_demo,
)
from flint.procedural.vibe_model_qa import (
    run_vibe_model_full_suite,
    run_vibe_pose_audit_demo,
    run_vibe_quad_audit_demo,
    run_vibe_rear_profile_demo,
    run_vibe_studio_lock_demo,
)
from flint.render.luxcore_transport import (
    run_luxcore_bidir_photongi_suite,
    run_luxcore_full_suite,
    run_luxcore_pipeline_suite,
    run_luxcore_spectral_suite,
    run_luxcore_volumes_suite,
)
from flint.render.mitsuba_diff import (
    run_mitsuba_full_suite,
    run_mitsuba_largesteps_suite,
    run_mitsuba_prb_suite,
    run_mitsuba_projective_suite,
    run_mitsuba_spectral_volprim_suite,
    run_polarized_mueller_suite,
)
from flint.render.appleseed_vfx import (
    run_adaptive_tile_and_cryptomatte_demo,
    run_appleseed_bssrdf_suite,
    run_appleseed_full_suite,
    run_appleseed_ggx_hair_suite,
    run_appleseed_lighttree_suite,
    run_multilens_optics_suite,
)
from flint.render.ospray_scivis import (
    run_distributed_sort_last_suite,
    run_ospray_full_suite,
    run_scivis_isosurface_clipping_suite,
    run_simd8_packet_parity_suite,
    run_spherical_quad_sampling_suite,
)
from flint.ml.depth_stream_pro import (
    run_depthpro2_fov_suite,
    run_depthpro2_full_suite,
    run_depthpro2_quant16_suite,
    run_depthpro2_streaming_suite,
)
from flint.procedural.open3d_geom import (
    run_open3d_filters_suite,
    run_open3d_fpfh_icp_suite,
    run_open3d_full_suite,
    run_open3d_posegraph_suite,
    run_open3d_tsdf_suite,
)
from flint.procedural.sections_sdf import (
    SEC_OBJ_BASEBALL,
    SEC_OBJ_BEARING,
    SEC_OBJ_FILTER,
    run_sections_full_suite,
    run_sections_object_suite,
)
from flint.procedural.joe_higan_bust import run_joe_higan_suite
from flint.anim.character_studio import run_character_studio_mode
from flint.anim.merita_rig_cleanup import run_merita_mode
from flint.anim.shared_base_body import run_sotai_mode
from flint.render.cv_visual_qa import run_cv_qa_mode
from flint.anim.character_foundry import run_character_foundry_mode
from flint.anim.anime_pilot import run_anime_pilot_mode
from flint.assets.gis_terrain import run_gis_terrain_mode
from flint.procedural.step_three_view import run_step_three_view_mode
from flint.assets.city_gis import (
    CityDataset,
    build_yokohama_bay_demo_city,
    parse_citygml_buildings,
    parse_geojson_buildings,
)
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import (
    encode_native_glb,
    merge_native_model_meshes,
    write_binary_stl,
    write_native_glb,
)
from flint.assets.image import write_png
from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh, NativeModel
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.devtools.job_runner import JOB_KIND_COOK, JOB_KIND_TASK
from flint.devtools.mcp_transport import (
    MCP_COOK_WORKER_FLAG,
    MCP_MAX_IMPORT_BYTES,
    MCP_PENDING_COOK,
    MCP_PENDING_PACKAGE,
    _S_IFDIR,
    _S_IFMT,
    _abs_path_has_hidden_segment,
    _cook_report_json,
    _first_str_arg,
    _fmt_vec3_json,
    _has_forbidden_path_bytes,
    _is_forbidden_abs_src,
    _is_supported_asset_ext,
    _lstat_mode_uid,
    _normalize_abs_lexical,
    _parse_quat_arg,
    _parse_vec3_arg,
    _resolve_packaged_flpk_name,
    _resolve_workspace_root,
    _sanitize_workspace_path,
    _sanitize_workspace_rel_and_abs,
    _split_and_reject_dotdot,
    _strip_trailing_slashes,
    sanitize_output_path,
)
from flint.ecs.world import Entity
from flint.scene.scene import Prefab, PrefabInstanceComponent, load_flprefab_bytes
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, PrevGlobalTransform
from flint.procedural.shapes import (
    box as proc_box,
    cone as proc_cone,
    icosahedron as proc_icosahedron,
    merge as proc_merge,
    sphere as proc_sphere,
    torus as proc_torus,
    torus_knot as proc_torus_knot,
)
from flint.assets.sfm_io import (
    SfmScene,
    export_colmap_cameras_txt,
    export_colmap_images_txt,
    export_colmap_points3d_txt,
    export_tum_trajectory,
    interpolate_keyframe_trajectory,
    opencv_to_flint_pose,
    parse_colmap_cameras_bin,
    parse_colmap_cameras_txt,
    parse_colmap_images_bin,
    parse_colmap_images_txt,
    parse_colmap_points3d_bin,
    parse_colmap_points3d_txt,
    parse_tum_trajectory,
)
from flint.assets.virtual_mesh_dag import (
    build_virtual_mesh_dag,
    validate_virtual_mesh_dag,
    virtual_mesh_dag_from_cluster_dag,
)
from flint.assets.virtual_mesh_pack import pack_flvm
from flint.render.sota_geometry_cluster_dag import build_cluster_dag, dag_check_monotonic
from flint.camera.spline_sequencer import build_waterfront_flyover_path
from flint.platform.os import (
    env_value,
    file_size,
    is_directory,
    is_symlink,
    list_directory,
    make_dirs,
    parent_directory,
    read_bytes,
    write_bytes,
    write_file_durable,
)
from flint.devtools.safe_fs import (
    SAFE_FS_MISSING,
    SAFE_FS_NOT_REGULAR,
    SAFE_FS_OK,
    SAFE_FS_TOO_LARGE,
    ConfinedPath,
    read_agent_file,
    resolve_confined_path,
    write_confined_durable_bytes,
)
from flint.procedural.brep import BRepSolid, brep_to_mesh, cad_preset_by_name
from flint.procedural.brep_assembly import BRepAssembly
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.cad_kit import CadPart, cad_kit_to_dxf_ortho, extract_hard_edges
from flint.procedural.dxf import DxfDocument, dxf_preset_by_name, dxf_to_brep_solids, export_dxf, parse_dxf
from flint.procedural.dxf_diff import diff_dxf_documents
from flint.procedural.floorplan import (
    export_floorplan_report_html,
    export_floorplan_svg,
    floorplan_preset_by_name,
    floorplan_to_3d_mesh,
    validate_floorplan,
    verify_floorplan_dxf_readback,
)
from flint.procedural.loop_bundle import (
    LoopRefineConfig,
    colmap_observations,
    build_synthetic_orbit_sfm_bench,
    coarse_pose_graph_average,
    compute_reprojection_rmse,
    refine_sfm_adaptive,
)
from flint.procedural.mesh_benchmark import FRAME_YUP, FRAME_ZUP, score_mesh_pair
from flint.procedural.mesh_quality import (
    analyze_mesh_quality,
    check_3d_printability_bvh,
    repair_mesh_topology,
    repair_mesh_watertight,
)
from flint.procedural.micro_materials import synthesize_micro_material
from flint.procedural.pbr_atlas import (
    export_pbr_bundle,
    recommend_pbr_for_object,
    search_pbr_atlas,
    synthesize_atlas_material,
    verify_pbr_set,
)
from flint.procedural.pbr_blend import blend_pbr_materials, parse_blend_mode
from flint.procedural.pbr_weather import apply_pbr_weathering, pbr_weather_preset
from flint.procedural.sdf_qa import (
    build_sculpt_study_graph,
    run_geometry_check_suite,
    run_sdf_stability_qa,
)
from flint.procedural.step_export import (
    STEP_UNIT_M,
    STEP_UNIT_MM,
    STEP_UP_Y,
    STEP_UP_Z,
    StepExportConfig,
    export_brep_assembly_tree_step,
    export_brep_step,
)
from flint.procedural.step_import import import_brep_assembly_step
from flint.procedural.textures import TexCanvas
from flint.procedural.urban_twilight import build_ferris_wheel_mesh, extrude_city_buildings_mesh
from flint.render.material_graph import MaterialAsset
from flint.render.octa_impostor import (
    bake_octa_impostor_atlas,
    export_impostor_atlas_pngs,
    raymarch_octa_impostor,
)
from flint.render.render_world import ScalableRenderer
from flint.render.sunset_clouds import render_twilight_city_flyover
from flint.studio.dxf_html import export_dxf_diff_html, export_dxf_viewer_html
from flint.studio.expert_prompts import (
    get_expert_prompt,
    list_expert_prompts,
    lookup_scale_reference,
)
from flint.studio.explainer import ExplainerDeck, explainer_preset_by_name, route_explainer_topic
from flint.studio.explainer_html import export_explainer_html
from flint.studio.explainer_qa import run_explainer_qa
from flint.studio.exploded_view import (
    brep_to_exploded_assembly,
    exploded_assembly_to_deck,
    flscn_scene_to_explainer_deck,
    scene_or_glb_to_explainer_deck,
)
from flint.studio.motion_revision import revise_motion_asset
from flint.studio.render_reel import ReelConfig, render_product_reel
from flint.studio.revision_artifacts import publish_revision_artifact, revision_digest
from flint.studio.studio_app import (
    PIE_STOPPED,
    TX_SPAWN_ENTITY,
    FlintStudioState,
    StudioEntityMetaComponent,
    StudioStyleComponent,
    _resolve_flint_launcher_path,
)
from flint.studio.video_render import VideoRenderConfig, render_programmatic_video
from flint.vfx.asset_bank import VfxAssetBank
from flint.vfx.effect_tree import EffectTree
from flint.vfx.executor import evaluate_vfx_checklist, execute_effect_tree
from flint.vfx.recombine import recombine_effect_trees, vfx_preset_by_name


def _collect_live_scene_meshes(
    studio: FlintStudioState,
) -> Tuple[List[NativeMesh], List[String], Int, Int]:
    """Collects world-space transformed `NativeMesh` instances for all visible live Studio entities.
    Returns `(meshes, names, resolved_real_mesh_count, total_triangles)`."""
    var smeshes = List[NativeMesh]()
    var snames = List[String]()
    var resolved_live_meshes = 0
    var live_triangles = 0
    for ei in range(len(studio.entities)):
        if not studio.entities[ei].alive or not studio.entities[ei].visible:
            continue
        var ent = studio.entities[ei].copy()
        var sx = ent.scale.x if abs(ent.scale.x) >= Float32(0.05) else (Float32(-0.05) if ent.scale.x < Float32(0.0) else Float32(0.05))
        var sy = ent.scale.y if abs(ent.scale.y) >= Float32(0.05) else (Float32(-0.05) if ent.scale.y < Float32(0.0) else Float32(0.05))
        var sz = ent.scale.z if abs(ent.scale.z) >= Float32(0.05) else (Float32(-0.05) if ent.scale.z < Float32(0.0) else Float32(0.05))
        var res_m = _resolve_studio_entity_mesh(studio, ent.mesh_id, ent.mesh_handle.packed)
        var used_real = res_m[0]
        var m: NativeMesh
        if used_real:
            m = res_m[1].copy()
            resolved_live_meshes += 1
        else:
            m = proc_box(abs(sx), abs(sy), abs(sz), bevel=Float32(0.0), smooth=False)
        var q = ent.rotation.normalized()
        var nv = len(m.positions) // 3
        var has_nrm = len(m.normals) == nv * 3
        var inv_sx = Float32(1.0) / sx
        var inv_sy = Float32(1.0) / sy
        var inv_sz = Float32(1.0) / sz
        for vi in range(nv):
            var lx = m.positions[vi * 3 + 0] * (sx if used_real else Float32(1.0))
            var ly = m.positions[vi * 3 + 1] * (sy if used_real else Float32(1.0))
            var lz = m.positions[vi * 3 + 2] * (sz if used_real else Float32(1.0))
            var wp = q.rotate(Vec3(lx, ly, lz)) + ent.translation
            m.positions[vi * 3 + 0] = wp.x
            m.positions[vi * 3 + 1] = wp.y
            m.positions[vi * 3 + 2] = wp.z
            if has_nrm:
                var nx = m.normals[vi * 3 + 0] * (inv_sx if used_real else Float32(1.0))
                var ny = m.normals[vi * 3 + 1] * (inv_sy if used_real else Float32(1.0))
                var nz = m.normals[vi * 3 + 2] * (inv_sz if used_real else Float32(1.0))
                var wn = q.rotate(Vec3(nx, ny, nz)).normalized()
                m.normals[vi * 3 + 0] = wn.x
                m.normals[vi * 3 + 1] = wn.y
                m.normals[vi * 3 + 2] = wn.z
        live_triangles += m.triangle_count()
        m.name = ent.name
        smeshes.append(m^)
        snames.append(ent.name)
    return (smeshes^, snames^, resolved_live_meshes, live_triangles)


def _mesh_half_extents(m: NativeMesh) -> Vec3:
    """Computes real AABB half-extents of `m` (with minimum 0.02 m floor per axis)."""
    var nv = len(m.positions) // 3
    if nv <= 0:
        return Vec3(Float32(0.5), Float32(0.5), Float32(0.5))
    var mn_x = m.positions[0]
    var mn_y = m.positions[1]
    var mn_z = m.positions[2]
    var mx_x = mn_x
    var mx_y = mn_y
    var mx_z = mn_z
    for vi in range(1, nv):
        var x = m.positions[vi * 3 + 0]
        var y = m.positions[vi * 3 + 1]
        var z = m.positions[vi * 3 + 2]
        if x < mn_x: mn_x = x
        if y < mn_y: mn_y = y
        if z < mn_z: mn_z = z
        if x > mx_x: mx_x = x
        if y > mx_y: mx_y = y
        if z > mx_z: mx_z = z
    return Vec3(
        max(Float32(0.02), (mx_x - mn_x) * Float32(0.5)),
        max(Float32(0.02), (mx_y - mn_y) * Float32(0.5)),
        max(Float32(0.02), (mx_z - mn_z) * Float32(0.5)),
    )


def _resolve_studio_entity_mesh(
    studio: FlintStudioState,
    mesh_id: Int,
    mesh_handle_packed: UInt64,
) -> Tuple[Bool, NativeMesh]:
    """Resolves a live `StudioEntityView`'s actual `NativeMesh` via `ScalableRenderer.cpu_meshes[mesh_id]`
    or `AssetServer.meshes` (`mesh_handle_packed`) before falling back to a primitive (`#105`)."""
    var rend_opt = studio.app.resources.get_ptr[ScalableRenderer]()
    if rend_opt and mesh_id >= 0 and mesh_id < len(rend_opt.value()[unsafe_offset=0].cpu_meshes):
        ref rm = rend_opt.value()[unsafe_offset=0].cpu_meshes[mesh_id]
        if len(rm.positions) >= 9 and len(rm.indices) >= 3:
            return (True, rm.copy())
    if mesh_handle_packed != UInt64(0):
        var srv_opt = studio.app.resources.get_ptr[AssetServer]()
        if srv_opt:
            var h = Handle[CookedMeshAsset](
                UInt32(mesh_handle_packed & UInt64(0xFFFFFFFF)),
                UInt32(mesh_handle_packed >> UInt64(32)),
            )
            var cm_opt = srv_opt.value()[unsafe_offset=0].meshes.get_ptr(h)
            if cm_opt:
                ref g = cm_opt.value()[unsafe_offset=0].geom
                var nv = len(g.vertex_words) // 12
                if nv >= 3 and len(g.index_words) >= 3:
                    var out = NativeMesh()
                    for vi in range(nv):
                        var b = vi * 12
                        out.positions.append(bitcast[DType.float32](g.vertex_words[b + 0]))
                        out.positions.append(bitcast[DType.float32](g.vertex_words[b + 1]))
                        out.positions.append(bitcast[DType.float32](g.vertex_words[b + 2]))
                        out.normals.append(bitcast[DType.float32](g.vertex_words[b + 3]))
                        out.normals.append(bitcast[DType.float32](g.vertex_words[b + 4]))
                        out.normals.append(bitcast[DType.float32](g.vertex_words[b + 5]))
                        out.texcoords.append(bitcast[DType.float32](g.vertex_words[b + 9]))
                        out.texcoords.append(bitcast[DType.float32](g.vertex_words[b + 10]))
                    for ii in range(len(g.index_words)):
                        var idx_v = Int(g.index_words[ii])
                        if idx_v >= 0 and idx_v < nv:
                            out.indices.append(idx_v)
                    if len(out.indices) >= 3:
                        return (True, out^)
    return (False, NativeMesh())


@no_inline
def dispatch_mcp_assets_tool(
    tool_name: String,
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    mut studio: FlintStudioState,
) -> Tuple[Bool, Bool, String]:
    """Dispatches Assets, CAD, MeshQA, PBR Atlas, Video, VFX & Pipeline MCP v2 tools."""
    if tool_name == "asset.revise_motion":
        try:
            return (True, False, revise_motion_asset(workspace_root, doc, args_node))
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
    if tool_name == "character.refine_and_qa":
        var raw_path = doc.text(doc.object_get(args_node, "path"), "")
        if raw_path.byte_length() == 0:
            return (True, True, '{"ok":false,"error":"character.refine_and_qa requires path"}')
        var safe_path: String
        try:
            safe_path = _sanitize_workspace_path(workspace_root, raw_path, allow_root_dir=False)
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        var mdl = load_native_glb(safe_path)
        var do_align_feet = doc.boolean(doc.object_get(args_node, "align_feet"), True)
        var do_clean_weights = doc.boolean(doc.object_get(args_node, "clean_weights"), True)
        var do_socket = doc.boolean(doc.object_get(args_node, "solve_fist_socket"), True)
        var side = doc.text(doc.object_get(args_node, "hand_side"), "R")
        var raw_base = doc.text(doc.object_get(args_node, "base_path"), "")
        var max_tris = doc.integer(doc.object_get(args_node, "max_tris"), 22000)

        var bones_aligned = 0
        if raw_base.byte_length() > 0:
            try:
                var safe_base = _sanitize_workspace_path(workspace_root, raw_base, allow_root_dir=False)
                var base_mdl = load_native_glb(safe_base)
                bones_aligned = align_skeleton_bind_pose(mdl, base_mdl).bones_aligned
            except:
                pass
        var feet_aligned = align_feet_flat(mdl).bones_aligned if do_align_feet else 0
        var wrep_seams = 0
        var wrep_pauldrons = 0
        if do_clean_weights:
            var wr = clean_dressed_character_weights(mdl)
            wrep_seams = wr.seam_groups_welded
            wrep_pauldrons = wr.pauldron_islands_locked
        var sock_found = solve_fist_grip_socket(mdl, side=side).found if do_socket else False
        var qa = validate_character_model(mdl, max_tris=max_tris)
        var out_json = (
            '{"ok":' + ("true" if qa.passed else "false")
            + ',"triangles":' + String(qa.triangle_count)
            + ',"core_bones_found":' + String(qa.core_bones_found)
            + ',"bones_aligned":' + String(bones_aligned)
            + ',"feet_aligned":' + String(feet_aligned)
            + ',"pauldron_islands_locked":' + String(wrep_pauldrons)
            + ',"seam_groups_welded":' + String(wrep_seams)
            + ',"fist_socket_found":' + ("true" if sock_found else "false")
            + "}"
        )
        return (True, False, out_json)
    if tool_name == "vfx.compile_and_eval":
        var raw_json = doc.text(doc.object_get(args_node, "tree_json"), "")
        var raw_path = doc.text(doc.object_get(args_node, "path"), "")
        var preset_name = doc.text(doc.object_get(args_node, "preset"), "")
        var donor_name = doc.text(doc.object_get(args_node, "donor_preset"), "")
        var seed_val = UInt64(doc.integer(doc.object_get(args_node, "seed"), 1))
        var req_light = doc.boolean(doc.object_get(args_node, "require_light"), False)
        var req_decal = doc.boolean(doc.object_get(args_node, "require_decal"), False)
        var req_screen = doc.boolean(doc.object_get(args_node, "require_screen"), False)
        var t_node = doc.object_get(args_node, "time_sec")
        var has_t = t_node >= 0
        var req_t = Float32(doc.number(t_node, 0.0)) if has_t else Float32(0.0)

        var tree: EffectTree
        if raw_json.byte_length() > 0:
            try:
                tree = EffectTree.from_json(raw_json)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        elif raw_path.byte_length() > 0:
            try:
                var safe_vfx = _sanitize_workspace_path(workspace_root, raw_path, allow_root_dir=False)
                var raw_bytes = read_bytes(safe_vfx)
                if len(raw_bytes) == 0:
                    return (True, True, '{"ok":false,"error":"empty or unreadable .flvfx file"}')
                tree = EffectTree.from_json(String(unsafe_from_utf8=raw_bytes))
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        elif preset_name.byte_length() > 0:
            tree = vfx_preset_by_name(preset_name)
        else:
            return (True, True, '{"ok":false,"error":"vfx.compile_and_eval requires tree_json, path, or preset"}')

        var bank = VfxAssetBank()
        if donor_name.byte_length() > 0:
            var donor = vfx_preset_by_name(donor_name)
            var rec = recombine_effect_trees(tree, donor, seed_val, bank)
            tree = rec[0].copy()

        var eval_t = req_t if has_t else tree.duration_sec * Float32(0.35)
        var compiled = execute_effect_tree(tree, eval_t, Vec3(), Quat.identity(), bank)
        var bench = evaluate_vfx_checklist(
            tree,
            bank=bank,
            require_light=req_light,
            require_decal=req_decal,
            require_screen_impulse=req_screen,
        )
        var deg_arr = String("[")
        for di in range(len(compiled.report.degradations)):
            if di > 0:
                deg_arr += ","
            ref d = compiled.report.degradations[di]
            deg_arr += json_quote(d.element_id + "." + d.field + ": " + d.reason)
        deg_arr += "]"
        var fail_arr = String("[")
        for fi in range(len(bench.failed_items)):
            if fi > 0:
                fail_arr += ","
            fail_arr += json_quote(bench.failed_items[fi])
        fail_arr += "]"
        var ok_vfx = bench.executable and len(bench.failed_items) == 0
        var out_vfx = (
            '{"ok":' + ("true" if ok_vfx else "false")
            + ',"name":' + json_quote(tree.name)
            + ',"executable":' + ("true" if bench.executable else "false")
            + ',"score":' + String(Float64(bench.score))
            + ',"checklist_passed":' + String(bench.checklist_passed)
            + ',"checklist_total":' + String(bench.checklist_total)
            + ',"emitters":' + String(compiled.report.emitters_emitted)
            + ',"lights":' + String(compiled.report.lights_emitted)
            + ',"decals":' + String(compiled.report.decals_emitted)
            + ',"screen_effects":' + String(compiled.report.screen_effects_applied)
            + ',"degradations":' + deg_arr
            + ',"failed_items":' + fail_arr + "}"
        )
        return (True, False, out_vfx)
    if tool_name == "procedural.study_bake_and_qa":
        var mat_id = doc.text(doc.object_get(args_node, "material_id"), "")
        var sculpt_name = doc.text(doc.object_get(args_node, "sculpt_study"), "")
        var res = doc.integer(doc.object_get(args_node, "resolution"), 64)
        var do_geom = doc.boolean(doc.object_get(args_node, "run_geometry_checks"), True)

        var ok_all = True
        var seam_ok = True
        var seam_ratio = Float32(0.0)
        var mean_ao = Float32(1.0)
        if mat_id.byte_length() > 0:
            var pbr = synthesize_micro_material(mat_id, resolution=res)
            seam_ok = pbr.seam.passed
            seam_ratio = pbr.seam.albedo_seam_ratio
            mean_ao = pbr.mean_ao
            if not seam_ok:
                ok_all = False

        var sdf_ok = True
        var lip_max = Float32(0.0)
        var sdf_hits = 0
        if sculpt_name.byte_length() > 0:
            var sg = build_sculpt_study_graph(sculpt_name)
            var srep = run_sdf_stability_qa(sg)
            sdf_ok = srep.passed
            lip_max = srep.lipschitz_max_grad
            sdf_hits = srep.hits
            if not sdf_ok:
                ok_all = False

        var geom_ok = True
        var inv_err = Float32(0.0)
        if do_geom:
            var grep = run_geometry_check_suite()
            geom_ok = grep.passed
            inv_err = grep.wind_max_inv_error
            if not geom_ok:
                ok_all = False

        var out_st = (
            '{"ok":' + ("true" if ok_all else "false")
            + ',"material_id":' + json_quote(mat_id)
            + ',"seam_passed":' + ("true" if seam_ok else "false")
            + ',"albedo_seam_ratio":' + String(Float64(seam_ratio))
            + ',"mean_ao":' + String(Float64(mean_ao))
            + ',"sculpt_study":' + json_quote(sculpt_name)
            + ',"sdf_passed":' + ("true" if sdf_ok else "false")
            + ',"lipschitz_max_grad":' + String(Float64(lip_max))
            + ',"sdf_hits":' + String(sdf_hits)
            + ',"geometry_checks_passed":' + ("true" if geom_ok else "false")
            + ',"wind_max_inv_error":' + String(Float64(inv_err)) + "}"
        )
        return (True, False, out_st)
    if tool_name == "studio.build_explainer_and_qa":
        var preset_name = doc.text(doc.object_get(args_node, "preset"), "turbofan")
        var glb_raw = doc.text(doc.object_get(args_node, "glb_path"), "")
        var cad_preset = doc.text(doc.object_get(args_node, "cad_preset"), "")
        var scene_raw = doc.text(doc.object_get(args_node, "scene_path"), "")
        var title_override = doc.text(doc.object_get(args_node, "title"), "")
        var topic_str = doc.text(doc.object_get(args_node, "topic"), "")
        var raw_out = doc.text(doc.object_get(args_node, "out_html"), "")

        var routed_engine = String("A_CAD_3D")
        var route_conf = Float32(1.0)
        if topic_str.byte_length() > 0:
            var rt = route_explainer_topic(topic_str)
            routed_engine = "A_CAD_3D" if rt[0] == 0 else "C_TACTILE_2D"
            route_conf = rt[1]

        var deck: ExplainerDeck
        var source_tag: String
        var resolved_live_meshes = 0
        var live_triangles = 0
        if glb_raw.byte_length() > 0:
            try:
                var safe_glb = _sanitize_workspace_path(workspace_root, glb_raw, allow_root_dir=False)
                deck = scene_or_glb_to_explainer_deck(safe_glb, title=title_override)
                source_tag = "glb:" + glb_raw
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        elif cad_preset.byte_length() > 0:
            var solid = cad_preset_by_name(cad_preset)
            var solids = List[BRepSolid]()
            solids.append(solid^)
            var nm = title_override if title_override.byte_length() > 0 else cad_preset
            var asm = brep_to_exploded_assembly(nm, solids)
            deck = exploded_assembly_to_deck(asm)
            source_tag = "cad:" + cad_preset
        elif scene_raw.byte_length() > 0:
            if scene_raw == "current" or scene_raw == "live":
                var live_col = _collect_live_scene_meshes(studio)
                resolved_live_meshes = live_col[2]
                live_triangles = live_col[3]
                var nm = title_override if title_override.byte_length() > 0 else studio.scene.name
                deck = scene_or_glb_to_explainer_deck(nm, live_col[0], live_col[1])
                source_tag = "scene:live"
            else:
                try:
                    var safe_sc = _sanitize_workspace_path(workspace_root, scene_raw, allow_root_dir=False)
                    deck = flscn_scene_to_explainer_deck(safe_sc, title=title_override)
                    source_tag = "scene:" + scene_raw
                except e:
                    return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        else:
            deck = explainer_preset_by_name(preset_name)
            if title_override.byte_length() > 0:
                deck.title = title_override
            source_tag = "preset:" + deck.slug

        var rep = run_explainer_qa(deck)
        var html = export_explainer_html(deck)
        var wrote_html = False
        if raw_out.byte_length() > 0:
            try:
                var safe_out = _sanitize_workspace_path(workspace_root, raw_out, allow_root_dir=False)
                var pdir = parent_directory(safe_out)
                if pdir.byte_length() > 0 and pdir != ".":
                    _ = make_dirs(pdir)
                var hbuf = List[UInt8]()
                var hb = html.as_bytes()
                for hi in range(len(hb)):
                    hbuf.append(hb[hi])
                wrote_html = write_bytes(safe_out, hbuf)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var iss_j = String("[")
        for ii in range(len(rep.issues)):
            if ii > 0:
                iss_j += ","
            iss_j += json_quote(rep.issues[ii])
        iss_j += "]"
        var out_vis = (
            '{"ok":' + ("true" if rep.passed else "false")
            + ',"preset":' + json_quote(deck.slug)
            + ',"title":' + json_quote(deck.title)
            + ',"source":' + json_quote(source_tag)
            + ',"resolved_live_meshes":' + String(resolved_live_meshes)
            + ',"live_triangles":' + String(live_triangles)
            + ',"routed_engine":' + json_quote(routed_engine)
            + ',"route_confidence":' + String(Float64(route_conf))
            + ',"parts_checked":' + String(rep.parts_checked)
            + ',"steps_checked":' + String(rep.steps_checked)
            + ',"color_lock_ok":' + ("true" if rep.color_lock_ok else "false")
            + ',"focus_ids_ok":' + ("true" if rep.focus_ids_ok else "false")
            + ',"variant_separation_ok":' + ("true" if rep.variant_separation_ok else "false")
            + ',"challenge_solvable":' + ("true" if rep.challenge_solvable else "false")
            + ',"html_bytes":' + String(html.byte_length())
            + ',"wrote_html":' + ("true" if wrote_html else "false")
            + ',"issues":' + iss_j + "}"
        )
        return (True, False, out_vis)
    if tool_name == "cad.build_and_export_step":
        var preset_name = doc.text(doc.object_get(args_node, "preset"), "mounting_plate")
        var units_s = doc.text(doc.object_get(args_node, "units"), "mm")
        var up_s = doc.text(doc.object_get(args_node, "up_axis"), "Z")
        var raw_out = doc.text(doc.object_get(args_node, "out_step"), "")

        var solid = cad_preset_by_name(preset_name)
        var meas = brep_measure(solid)
        var val = brep_validate(solid)
        var cfg = StepExportConfig(
            STEP_UNIT_M if units_s == "m" else STEP_UNIT_MM,
            STEP_UP_Y if up_s.lower() == "y" else STEP_UP_Z,
            solid.name,
        )
        var exp = export_brep_step(solid, cfg)
        var wrote_step = False
        if raw_out.byte_length() > 0:
            try:
                var safe_out = _sanitize_workspace_path(workspace_root, raw_out, allow_root_dir=False)
                var pdir = parent_directory(safe_out)
                if pdir.byte_length() > 0 and pdir != ".":
                    _ = make_dirs(pdir)
                var sbuf = List[UInt8]()
                var sb = exp[0].as_bytes()
                for si in range(len(sb)):
                    sbuf.append(sb[si])
                wrote_step = write_bytes(safe_out, sbuf)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var out_cad = (
            '{"ok":' + ("true" if (val.valid and exp[1].ok) else "false")
            + ',"preset":' + json_quote(solid.name)
            + ',"volume_m3":' + String(meas.volume)
            + ',"surface_area_m2":' + String(meas.surface_area)
            + ',"euler":' + String(meas.euler_characteristic)
            + ',"watertight":' + ("true" if exp[1].watertight else "false")
            + ',"entities":' + String(exp[1].entity_count)
            + ',"hole_bounds":' + String(exp[1].hole_bound_count)
            + ',"step_bytes":' + String(exp[0].byte_length())
            + ',"wrote_step":' + ("true" if wrote_step else "false") + "}"
        )
        return (True, False, out_cad)
    if tool_name == "cad.import_step":
        var raw_path = doc.text(doc.object_get(args_node, "step_path"), "") if args_node >= 0 else String("")
        var step_text = doc.text(doc.object_get(args_node, "step_text"), "") if args_node >= 0 else String("")
        var z_up_in = doc.boolean(doc.object_get(args_node, "z_up_input"), True) if args_node >= 0 else True
        var spawn_ents = doc.boolean(doc.object_get(args_node, "spawn"), False) if args_node >= 0 else False
        if raw_path.byte_length() > 0:
            try:
                var safe_in = _sanitize_workspace_path(workspace_root, raw_path, allow_root_dir=False)
                var raw_b = read_bytes(safe_in)
                step_text = String(unsafe_from_utf8=raw_b)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if step_text.byte_length() == 0:
            return (True, True, '{"ok":false,"error":"cad.import_step requires step_path or step_text"}')
        var imp = import_brep_assembly_step(step_text, z_up_input=z_up_in)
        ref asm = imp[1]
        ref res = imp[2]
        var total_vol = Float64(0.0)
        var spawned_n = 0
        var spawned_tris = 0
        var spawned_mesh_ids = String("[")
        for si in range(len(res.solids)):
            total_vol += Float64(brep_measure(res.solids[si]).volume)
            if spawn_ents and res.ok:
                var s_mesh = brep_to_mesh(res.solids[si])
                var s_name = res.solids[si].name if res.solids[si].name.byte_length() > 0 else ("StepSolid_" + String(si))
                s_mesh.name = s_name
                var half_ext = _mesh_half_extents(s_mesh)
                var s_mid = 0
                var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
                if rend_opt and s_mesh.triangle_count() > 0:
                    ref ren = rend_opt.value()[unsafe_offset=0]
                    var mat_id = ren.register_material(
                        MaterialAsset(base_color=Vec3(0.68, 0.72, 0.78), roughness=Float32(0.45), metallic=Float32(0.65))
                    )
                    s_mid = ren.register_mesh(s_mesh, mat_id, build_lods=False)
                var eid = studio.spawn_entity(
                    name=s_name,
                    position=Vec3(Float32(0.0), Float32(0.0), Float32(0.0)),
                    collider_half_extents=half_ext,
                    base_color=Vec3(0.68, 0.72, 0.78),
                    roughness=Float32(0.45),
                    metallic=Float32(0.65),
                    mesh_id=s_mid,
                    record_undo=True,
                )
                if eid >= 0:
                    if spawned_n > 0:
                        spawned_mesh_ids += ","
                    spawned_mesh_ids += String(s_mid)
                    spawned_n += 1
                    spawned_tris += s_mesh.triangle_count()
        spawned_mesh_ids += "]"
        var out_imp = (
            '{"ok":' + ("true" if res.ok else "false")
            + ',"solid_count":' + String(len(res.solids))
            + ',"prototype_count":' + String(len(asm.solids))
            + ',"instance_count":' + String(len(asm.instances))
            + ',"assembly_occurrences":' + String(res.assembly_occurrences)
            + ',"analytic_surface_count":' + String(res.analytic_surface_count)
            + ',"analytic_circle_count":' + String(res.analytic_circle_count)
            + ',"units_mm":' + ("true" if res.units_mm else "false")
            + ',"total_volume_m3":' + String(total_vol)
            + ',"spawned_entities":' + String(spawned_n)
            + ',"spawned_triangles":' + String(spawned_tris)
            + ',"spawned_mesh_ids":' + spawned_mesh_ids
            + ',"error":' + json_quote(res.error) + "}"
        )
        return (True, not res.ok, out_imp^)
    if tool_name == "cad.assembly_step":
        var asm_name = doc.text(doc.object_get(args_node, "assembly_name"), "FlintAssembly") if args_node >= 0 else String("FlintAssembly")
        var units_s = doc.text(doc.object_get(args_node, "units"), "mm") if args_node >= 0 else String("mm")
        var up_s = doc.text(doc.object_get(args_node, "up_axis"), "Z") if args_node >= 0 else String("Z")
        var raw_out = doc.text(doc.object_get(args_node, "out_step"), "") if args_node >= 0 else String("")
        var spacing_m = Float32(doc.number(doc.object_get(args_node, "spacing_m"), 0.25) if args_node >= 0 else 0.25)
        var presets_node = doc.object_get(args_node, "presets") if args_node >= 0 else -1
        var preset_names = List[String]()
        if presets_node >= 0 and doc.array_size(presets_node) > 0:
            var np = min(32, doc.array_size(presets_node))
            for pi in range(np):
                var pn = doc.text(doc.at(presets_node, pi), "")
                if pn.byte_length() > 0:
                    preset_names.append(pn)
        if len(preset_names) == 0:
            var single_p = doc.text(doc.object_get(args_node, "preset"), "mounting_plate") if args_node >= 0 else String("mounting_plate")
            var cnt = max(1, min(16, doc.integer(doc.object_get(args_node, "count"), 2) if args_node >= 0 else 2))
            for _ in range(cnt):
                preset_names.append(single_p)
        var asm = BRepAssembly(asm_name)
        var proto_names = List[String]()
        var proto_indices = List[Int]()
        for ii in range(len(preset_names)):
            var pn = preset_names[ii]
            var sidx = -1
            for pi in range(len(proto_names)):
                if proto_names[pi] == pn:
                    sidx = proto_indices[pi]
                    break
            if sidx < 0:
                sidx = asm.add_solid(cad_preset_by_name(pn))
                proto_names.append(pn)
                proto_indices.append(sidx)
            var tx = Float32(ii) * spacing_m
            _ = asm.place_instance(pn + "_" + String(ii), sidx, Vec3(tx, Float32(0.0), Float32(0.0)))
        var cfg = StepExportConfig(
            STEP_UNIT_M if units_s == "m" else STEP_UNIT_MM,
            STEP_UP_Y if up_s.lower() == "y" else STEP_UP_Z,
            asm_name,
        )
        var step_out = export_brep_assembly_tree_step(asm, asm_name, cfg)
        var wrote_step = False
        if raw_out.byte_length() > 0:
            try:
                var safe_out = _sanitize_workspace_path(workspace_root, raw_out, allow_root_dir=False)
                var pdir = parent_directory(safe_out)
                if pdir.byte_length() > 0 and pdir != ".":
                    _ = make_dirs(pdir)
                var sbuf = List[UInt8](step_out.as_bytes())
                wrote_step = write_file_durable(safe_out, sbuf)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        var has_nauo = step_out.find("NEXT_ASSEMBLY_USAGE_OCCURRENCE").or_else(-1) >= 0
        var preview_len = min(256, step_out.byte_length())
        var out_asm = (
            '{"ok":' + ("true" if step_out.byte_length() > 64 else "false")
            + ',"assembly_name":' + json_quote(asm_name)
            + ',"prototype_count":' + String(len(asm.solids))
            + ',"instance_count":' + String(len(asm.instances))
            + ',"has_nauo":' + ("true" if has_nauo else "false")
            + ',"step_bytes":' + String(step_out.byte_length())
            + ',"wrote_step":' + ("true" if wrote_step else "false")
            + ',"out_step":' + json_quote(raw_out)
            + ',"step_preview":' + json_quote(String(step_out[byte=0:preview_len])) + "}"
        )
        return (True, False, out_asm^)
    if tool_name == "cad.cad_to_dxf_ortho":
        var preset_name = doc.text(doc.object_get(args_node, "preset"), "mounting_plate") if args_node >= 0 else String("mounting_plate")
        var view_s = doc.text(doc.object_get(args_node, "view"), "front").lower() if args_node >= 0 else String("front")
        var sec_axis = doc.text(doc.object_get(args_node, "section_axis"), "").lower() if args_node >= 0 else String("")
        var sec_off = Float32(doc.number(doc.object_get(args_node, "section_offset"), 0.0) if args_node >= 0 else 0.0)
        var raw_dxf = doc.text(doc.object_get(args_node, "out_dxf"), "") if args_node >= 0 else String("")
        var raw_html = doc.text(doc.object_get(args_node, "out_html"), "") if args_node >= 0 else String("")
        var view_dir = Vec3(0.0, 0.0, 1.0)
        if view_s == "top":
            view_dir = Vec3(0.0, 1.0, 0.0)
        elif view_s == "right":
            view_dir = Vec3(1.0, 0.0, 0.0)
        elif view_s == "iso":
            view_dir = Vec3(0.57735, 0.57735, 0.57735)
        var sec_plane = Vec3(0.0, 0.0, 0.0)
        if sec_axis == "x":
            sec_plane = Vec3(1.0, 0.0, 0.0)
        elif sec_axis == "y":
            sec_plane = Vec3(0.0, 1.0, 0.0)
        elif sec_axis == "z":
            sec_plane = Vec3(0.0, 0.0, 1.0)

        var solid = cad_preset_by_name(preset_name)
        var smesh = brep_to_mesh(solid)
        var cp = CadPart(solid.name, solid.name, "steel", False)
        cp.edges = extract_hard_edges(smesh, Float32(25.0))
        cp.mesh = smesh^
        var parts = List[CadPart](capacity=1)
        parts.append(cp^)
        var dxf_doc = cad_kit_to_dxf_ortho(parts, view_dir, sec_plane, sec_off, solid.name + "_" + view_s)
        var dxf_txt = export_dxf(dxf_doc)
        var outline_n = 0
        var hidden_n = 0
        var section_n = 0
        for ei in range(len(dxf_doc.entities)):
            ref lay = dxf_doc.entities[ei].layer
            if lay == "OUTLINE":
                outline_n += 1
            elif lay == "HIDDEN":
                hidden_n += 1
            elif lay == "SECTION":
                section_n += 1
        var wrote_dxf = False
        var wrote_html = False
        if raw_dxf.byte_length() > 0:
            try:
                var safe_d = _sanitize_workspace_path(workspace_root, raw_dxf, allow_root_dir=False)
                var pdir = parent_directory(safe_d)
                if pdir.byte_length() > 0 and pdir != ".":
                    _ = make_dirs(pdir)
                var dbuf = List[UInt8](dxf_txt.as_bytes())
                wrote_dxf = write_file_durable(safe_d, dbuf)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if raw_html.byte_length() > 0:
            try:
                var safe_h = _sanitize_workspace_path(workspace_root, raw_html, allow_root_dir=False)
                var pdir = parent_directory(safe_h)
                if pdir.byte_length() > 0 and pdir != ".":
                    _ = make_dirs(pdir)
                var htxt = export_dxf_viewer_html(dxf_doc)
                var hbuf = List[UInt8](htxt.as_bytes())
                wrote_html = write_file_durable(safe_h, hbuf)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        var out_o = (
            '{"ok":true,"preset":' + json_quote(solid.name)
            + ',"view":' + json_quote(view_s)
            + ',"entity_count":' + String(len(dxf_doc.entities))
            + ',"outline_count":' + String(outline_n)
            + ',"hidden_count":' + String(hidden_n)
            + ',"section_count":' + String(section_n)
            + ',"dxf_bytes":' + String(dxf_txt.byte_length())
            + ',"wrote_dxf":' + ("true" if wrote_dxf else "false")
            + ',"wrote_html":' + ("true" if wrote_html else "false") + "}"
        )
        return (True, False, out_o^)
    if tool_name == "anim.rig_pipe_eval":
        var script = doc.text(doc.object_get(args_node, "script"), "chain 4 0.4 | ik_sdls 0.8 0.5 0.1")
        var sheet_mode = doc.text(doc.object_get(args_node, "contact_sheet_mode"), "")
        var raw_png = doc.text(doc.object_get(args_node, "out_png"), "")

        var res = eval_rig_pipe(script)
        var png_bytes = 0
        var wrote_png = False
        if sheet_mode.byte_length() > 0 or raw_png.byte_length() > 0:
            var mode = sheet_mode if sheet_mode.byte_length() > 0 else "quadruped_gallop"
            var png = render_rig_contact_sheet_png(mode, 640, 320)
            png_bytes = len(png)
            if raw_png.byte_length() > 0:
                try:
                    var safe_png = _sanitize_workspace_path(workspace_root, raw_png, allow_root_dir=False)
                    var pdir = parent_directory(safe_png)
                    if pdir.byte_length() > 0 and pdir != ".":
                        _ = make_dirs(pdir)
                    wrote_png = write_bytes(safe_png, png)
                except e:
                    return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var out_rig = (
            '{"ok":' + ("true" if res.ok else "false")
            + ',"ops_executed":' + String(res.ops_executed)
            + ',"joints":' + String(len(res.joints))
            + ',"bones":' + String(len(res.edges_a))
            + ',"residual":' + String(Float64(res.residual))
            + ',"mass_kg":' + String(res.mass_kg)
            + ',"summary":' + json_quote(res.summary)
            + ',"png_bytes":' + String(png_bytes)
            + ',"wrote_png":' + ("true" if wrote_png else "false") + "}"
        )
        return (True, False, out_rig)
    if tool_name == "ai.verify_and_arena_env":
        var env_id = doc.text(doc.object_get(args_node, "env_id"), "big_o_warehouse")
        var seeds = doc.integer(doc.object_get(args_node, "seeds"), 16)
        var episodes = doc.integer(doc.object_get(args_node, "episodes"), 16)
        var train_ep = doc.integer(doc.object_get(args_node, "train_episodes"), 150)

        var vrep: GameVerifyReport
        var arep: ArenaReport
        if env_id == "harmony_chord_band":
            var e = HarmonyChordBandEnv()
            vrep = verify_agent_env(e, seeds)
            arep = run_arena_benchmark(e, episodes, train_ep)
        elif env_id == "pid_rocket_lander":
            var e = PidRocketLanderEnv()
            vrep = verify_agent_env(e, seeds)
            arep = run_arena_benchmark(e, episodes, train_ep)
        else:
            var e = BigOWarehouseEnv()
            vrep = verify_agent_env(e, seeds)
            arep = run_arena_benchmark(e, episodes, train_ep)

        var pols = String("[")
        for pi in range(len(arep.policies)):
            if pi > 0:
                pols += ","
            ref p = arep.policies[pi]
            pols += (
                '{"policy":' + json_quote(p.policy_name)
                + ',"win_rate":' + String(Float64(p.win_rate))
                + ',"mean_reward":' + String(Float64(p.mean_reward)) + "}"
            )
        pols += "]"
        var out_ga = (
            '{"ok":' + ("true" if vrep.passed else "false")
            + ',"env_id":' + json_quote(vrep.env_id)
            + ',"controls_ok":' + ("true" if vrep.controls_ok else "false")
            + ',"determinism_ok":' + ("true" if vrep.determinism_ok else "false")
            + ',"solvability_ok":' + ("true" if vrep.solvability_ok else "false")
            + ',"policy_separation_ok":' + ("true" if vrep.policy_separation_ok else "false")
            + ',"arena":' + pols + "}"
        )
        return (True, False, out_ga)
    if tool_name == "mesh.analyze_and_repair":
        var raw_glb = doc.text(doc.object_get(args_node, "glb_path"), "")
        var preset = doc.text(doc.object_get(args_node, "preset"), "mounting_plate")
        var do_repair = doc.boolean(doc.object_get(args_node, "repair"), True)
        var do_watertight = doc.boolean(doc.object_get(args_node, "watertight"), True)
        var weld_tol = Float32(doc.number(doc.object_get(args_node, "weld_tol"), 1e-5))
        var min_wall_m = Float32(doc.number(doc.object_get(args_node, "min_wall_thickness_m"), 0.001))
        var target_mesh: NativeMesh
        var source_label: String
        var mesh_count = 1
        if raw_glb.byte_length() > 0:
            var glb_path: String
            try:
                glb_path = _sanitize_workspace_path(workspace_root, raw_glb, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected glb_path: " + String(e)) + "}")
            var mdl = load_native_glb(glb_path)
            if len(mdl.meshes) == 0:
                return (True, True, '{"ok":false,"error":"no meshes found in glb_path"}')
            mesh_count = len(mdl.meshes)
            target_mesh = merge_native_model_meshes(mdl)
            source_label = glb_path
        else:
            var solid = cad_preset_by_name(preset)
            target_mesh = brep_to_mesh(solid)
            source_label = "preset:" + solid.name
        var before = analyze_mesh_quality(target_mesh, weld_tol)
        var final_mesh = target_mesh.copy()
        var after_score = before.health_score
        var welded = 0
        var dropped = 0
        var loose_removed = 0
        var holes_filled = 0
        var hole_tris_added = 0
        var faces_flipped = 0
        var non_manifold_splits = 0
        var watertight = before.is_watertight
        var manifold = before.is_manifold
        if do_repair:
            var rep_res = repair_mesh_topology(target_mesh, weld_tol)
            welded = rep_res[1].welded_vertices
            dropped = rep_res[1].dropped_degenerate_triangles
            loose_removed = rep_res[1].removed_loose_vertices
            final_mesh = rep_res[0].copy()
            if do_watertight:
                var wt_res = repair_mesh_watertight(final_mesh, weld_tol)
                final_mesh = wt_res[0].copy()
                holes_filled = wt_res[1].holes_filled
                hole_tris_added = wt_res[1].hole_tris_added
                faces_flipped = wt_res[1].faces_flipped
                non_manifold_splits = wt_res[1].non_manifold_splits
            var after = analyze_mesh_quality(final_mesh, weld_tol)
            after_score = after.health_score
            watertight = after.is_watertight
            manifold = after.is_manifold
        var print_rep = check_3d_printability_bvh(final_mesh, min_wall_m)
        var raw_out_mesh = doc.text(doc.object_get(args_node, "out_path"), "")
        var wrote_out_path = False
        var safe_out_mesh = String("")
        if raw_out_mesh.byte_length() > 0:
            try:
                safe_out_mesh = _sanitize_workspace_path(workspace_root, raw_out_mesh, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_path: " + String(e)) + "}")
            var out_par = parent_directory(safe_out_mesh)
            if out_par.byte_length() > 0 and out_par != ".":
                _ = make_dirs(out_par)
            var low_out = FlintStudioState._ascii_lower(safe_out_mesh)
            if low_out.endswith(".stl"):
                wrote_out_path = write_binary_stl(safe_out_mesh, final_mesh)
            else:
                var out_mdl = NativeModel()
                out_mdl.meshes.append(final_mesh.copy())
                wrote_out_path = write_native_glb(safe_out_mesh, out_mdl)
        var out_mq = (
            '{"ok":true,"source":' + json_quote(source_label)
            + ',"mesh_count":' + String(mesh_count)
            + ',"health_before":' + String(before.health_score)
            + ',"health_after":' + String(after_score)
            + ',"is_watertight":' + ("true" if watertight else "false")
            + ',"is_manifold":' + ("true" if manifold else "false")
            + ',"overhang_faces_deg45":' + String(before.overhang_faces_deg45)
            + ',"welded_vertices":' + String(welded)
            + ',"dropped_degenerate_triangles":' + String(dropped)
            + ',"removed_loose_vertices":' + String(loose_removed)
            + ',"holes_filled":' + String(holes_filled)
            + ',"hole_tris_added":' + String(hole_tris_added)
            + ',"faces_flipped":' + String(faces_flipped)
            + ',"non_manifold_splits":' + String(non_manifold_splits)
            + ',"printable":' + ("true" if print_rep.printable else "false")
            + ',"signed_volume":' + String(print_rep.signed_volume)
            + ',"min_wall_thickness":' + String(Float64(print_rep.min_wall_thickness))
            + ',"thin_wall_faces":' + String(print_rep.thin_wall_faces)
            + ',"self_intersecting_pairs":' + String(print_rep.self_intersecting_pairs)
            + ',"wrote_out_path":' + ("true" if wrote_out_path else "false")
            + ',"out_path":' + json_quote(safe_out_mesh) + "}"
        )
        return (True, False, out_mq)
    if tool_name == "studio.expert_prompt":
        var prompt_name = doc.text(doc.object_get(args_node, "name"), "")
        var scale_query = doc.text(doc.object_get(args_node, "scale_query"), "")
        var prompt_json: String
        if prompt_name.byte_length() > 0:
            var pr_res = get_expert_prompt(prompt_name)
            if not pr_res[0]:
                return (True, True, '{"ok":false,"error":"unknown expert prompt name"}')
            ref pr = pr_res[1]
            var cl_json = String("[")
            for ci in range(len(pr.checklist)):
                if ci > 0:
                    cl_json += ","
                cl_json += json_quote(pr.checklist[ci])
            cl_json += "]"
            prompt_json = (
                '{"id":' + json_quote(pr.id)
                + ',"title":' + json_quote(pr.title)
                + ',"category":' + json_quote(pr.category)
                + ',"guidance":' + json_quote(pr.guidance)
                + ',"checklist":' + cl_json + "}"
            )
        else:
            var all_ids = list_expert_prompts()
            var id_arr = String("[")
            for pi in range(len(all_ids)):
                if pi > 0:
                    id_arr += ","
                id_arr += json_quote(all_ids[pi])
            id_arr += "]"
            prompt_json = id_arr
        var scale_json = String("null")
        if scale_query.byte_length() > 0:
            var sr_res = lookup_scale_reference(scale_query)
            if sr_res[0]:
                ref sr = sr_res[1]
                scale_json = (
                    '{"name":' + json_quote(sr.name)
                    + ',"category":' + json_quote(sr.category)
                    + ',"width_m":' + String(Float64(sr.width_m))
                    + ',"height_m":' + String(Float64(sr.height_m))
                    + ',"depth_m":' + String(Float64(sr.depth_m))
                    + ',"notes":' + json_quote(sr.notes) + "}"
                )
        return (True, False, '{"ok":true,"prompt":' + prompt_json + ',"scale":' + scale_json + "}")
    if tool_name == "pbr.atlas_search":
        var query = doc.text(doc.object_get(args_node, "query"), "")
        var obj_name = doc.text(doc.object_get(args_node, "object"), "")
        var env_name = doc.text(doc.object_get(args_node, "environment"), "")
        var lim = doc.integer(doc.object_get(args_node, "limit"), 5)
        var hits = recommend_pbr_for_object(obj_name, env_name, lim) if obj_name.byte_length() > 0 else search_pbr_atlas(query, lim)
        var arr = String("[")
        for hi in range(len(hits)):
            if hi > 0:
                arr += ","
            ref sp = hits[hi]
            arr += (
                '{"id":' + json_quote(sp.id)
                + ',"category":' + json_quote(sp.category)
                + ',"real_world_size_m":' + String(Float64(sp.real_world_size_m))
                + ',"projection":' + json_quote(sp.projection)
                + ',"base_roughness":' + String(Float64(sp.base_roughness))
                + ',"base_metallic":' + String(Float64(sp.base_metallic)) + "}"
            )
        arr += "]"
        return (True, False, '{"ok":true,"count":' + String(len(hits)) + ',"materials":' + arr + "}")
    if tool_name == "pbr.synth_weather_blend":
        var mat_a = doc.text(doc.object_get(args_node, "material_id"), "patinated_verdigris_bronze")
        var mat_b = doc.text(doc.object_get(args_node, "blend_with"), "")
        var blend_mode = doc.text(doc.object_get(args_node, "blend_mode"), "height")
        var blend_factor = Float32(doc.number(doc.object_get(args_node, "blend_factor"), 0.45))
        var weather_p = doc.text(doc.object_get(args_node, "weather_preset"), "")
        var res_px = max(32, min(512, doc.integer(doc.object_get(args_node, "size"), 128)))
        var raw_out = doc.text(doc.object_get(args_node, "out_dir"), "")

        var pbr = synthesize_atlas_material(mat_a, res_px)
        if mat_b.byte_length() > 0:
            var pb = synthesize_atlas_material(mat_b, res_px, 211)
            var bres = blend_pbr_materials(pbr, pb, parse_blend_mode(blend_mode), blend_factor)
            pbr = bres.pbr.copy()
        var has_wm = False
        var wm = TexCanvas(1, 1, 0)
        if weather_p.byte_length() > 0:
            var wres = apply_pbr_weathering(pbr, pbr_weather_preset(weather_p))
            pbr = wres.pbr.copy()
            wm = wres.weather_mask.copy()
            has_wm = True

        var vrep = verify_pbr_set(pbr)
        var files_written = 0
        if raw_out.byte_length() > 0:
            var safe_dir: String
            try:
                safe_dir = _sanitize_workspace_path(workspace_root, raw_out, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
            var ex = export_pbr_bundle(pbr, safe_dir, has_wm, wm)
            files_written = ex[1]
        return (
            True,
            False,
            '{"ok":' + ("true" if vrep.passed else "false")
            + ',"material_id":' + json_quote(pbr.material_id)
            + ',"size":' + String(res_px)
            + ',"seam_ok":' + ("true" if vrep.seam_ok else "false")
            + ',"normals_unit_ok":' + ("true" if vrep.normals_unit_ok else "false")
            + ',"albedo_physical_ok":' + ("true" if vrep.albedo_physical_ok else "false")
            + ',"files_written":' + String(files_written) + "}",
        )
    if tool_name == "mesh.benchmark_compare":
        var raw_pred = doc.text(doc.object_get(args_node, "pred_glb"), "")
        var raw_gt = doc.text(doc.object_get(args_node, "gt_glb"), "")
        var pred_preset = doc.text(doc.object_get(args_node, "pred_preset"), "mounting_plate")
        var gt_preset = doc.text(doc.object_get(args_node, "gt_preset"), pred_preset)
        var n_pts = max(128, min(2048, doc.integer(doc.object_get(args_node, "points"), 512)))
        var pred_frame_s = doc.text(doc.object_get(args_node, "pred_frame"), "yup")
        var align_yaw = doc.boolean(doc.object_get(args_node, "align_yaw"), False)

        var pred_mesh: NativeMesh
        var pred_mesh_count = 1
        if raw_pred.byte_length() > 0:
            var sp: String
            try:
                sp = _sanitize_workspace_path(workspace_root, raw_pred, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected pred_glb: " + String(e)) + "}")
            var pm = load_native_glb(sp)
            if len(pm.meshes) == 0:
                return (True, True, '{"ok":false,"error":"no meshes in pred_glb"}')
            pred_mesh_count = len(pm.meshes)
            pred_mesh = merge_native_model_meshes(pm)
        else:
            pred_mesh = brep_to_mesh(cad_preset_by_name(pred_preset))

        var gt_mesh: NativeMesh
        var gt_mesh_count = 1
        if raw_gt.byte_length() > 0:
            var sg: String
            try:
                sg = _sanitize_workspace_path(workspace_root, raw_gt, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected gt_glb: " + String(e)) + "}")
            var gm = load_native_glb(sg)
            if len(gm.meshes) == 0:
                return (True, True, '{"ok":false,"error":"no meshes in gt_glb"}')
            gt_mesh_count = len(gm.meshes)
            gt_mesh = merge_native_model_meshes(gm)
        else:
            gt_mesh = brep_to_mesh(cad_preset_by_name(gt_preset))

        var pf = FRAME_ZUP if pred_frame_s == "zup" else FRAME_YUP
        var brep = score_mesh_pair(pred_mesh, gt_mesh, n_pts, pf, FRAME_YUP, align_yaw)
        return (
            True,
            False,
            '{"ok":true,"passed":' + ("true" if brep.passed else "false")
            + ',"pred_mesh_count":' + String(pred_mesh_count)
            + ',"gt_mesh_count":' + String(gt_mesh_count)
            + ',"n_points":' + String(brep.n_points)
            + ',"chamfer_l1":' + String(Float64(brep.chamfer_l1))
            + ',"chamfer_l2":' + String(Float64(brep.chamfer_l2))
            + ',"f_score_01":' + String(Float64(brep.f_score_01))
            + ',"f_score_05":' + String(Float64(brep.f_score_05))
            + ',"normal_consistency":' + String(Float64(brep.normal_consistency))
            + ',"aabb_iou":' + String(Float64(brep.aabb_iou))
            + ',"best_yaw_deg":' + String(brep.best_yaw_deg) + "}",
        )
    if tool_name == "cad.dxf_diff_and_html":
        var old_preset = doc.text(doc.object_get(args_node, "old_preset"), "bracket_v1")
        var new_preset = doc.text(doc.object_get(args_node, "new_preset"), "bracket_v2")
        var raw_old = doc.text(doc.object_get(args_node, "old_dxf"), "")
        var raw_new = doc.text(doc.object_get(args_node, "new_dxf"), "")
        var raw_html = doc.text(doc.object_get(args_node, "html_out"), "")

        var d_old: DxfDocument
        if raw_old.byte_length() > 0:
            var so: String
            try:
                so = _sanitize_workspace_path(workspace_root, raw_old, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected old_dxf: " + String(e)) + "}")
            var bo = read_bytes(so)
            d_old = parse_dxf(String(unsafe_from_utf8=bo), so)
        else:
            d_old = dxf_preset_by_name(old_preset)

        var d_new: DxfDocument
        if raw_new.byte_length() > 0:
            var sn: String
            try:
                sn = _sanitize_workspace_path(workspace_root, raw_new, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected new_dxf: " + String(e)) + "}")
            var bn = read_bytes(sn)
            d_new = parse_dxf(String(unsafe_from_utf8=bn), sn)
        else:
            d_new = dxf_preset_by_name(new_preset)

        var diff = diff_dxf_documents(d_old, d_new)
        var html = export_dxf_diff_html(diff, d_new.layers)
        var wrote_html = False
        if raw_html.byte_length() > 0:
            var sh: String
            try:
                sh = sanitize_output_path(workspace_root, raw_html)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected html_out: " + String(e)) + "}")
            var hb = html.as_bytes()
            var hbuf = List[UInt8](capacity=len(hb))
            for hi in range(len(hb)):
                hbuf.append(hb[hi])
            wrote_html = write_file_durable(sh, hbuf)
        return (
            True,
            False,
            '{"ok":true,"unchanged":' + String(diff.unchanged_count)
            + ',"deleted":' + String(diff.deleted_count)
            + ',"added":' + String(diff.added_count)
            + ',"modified":' + String(diff.modified_count)
            + ',"revision_clouds":' + String(len(diff.clouds))
            + ',"html_bytes":' + String(html.byte_length())
            + ',"wrote_html":' + ("true" if wrote_html else "false") + "}",
        )
    if tool_name == "cad.dxf_to_brep":
        var preset = doc.text(doc.object_get(args_node, "preset"), "bracket_v1")
        var raw_dxf = doc.text(doc.object_get(args_node, "dxf_path"), "")
        var height = Float32(doc.number(doc.object_get(args_node, "height"), 10.0))
        var layer = doc.text(doc.object_get(args_node, "layer"), "")
        var raw_html = doc.text(doc.object_get(args_node, "viewer_html_out"), "")

        var d_doc: DxfDocument
        if raw_dxf.byte_length() > 0:
            var sd: String
            try:
                sd = _sanitize_workspace_path(workspace_root, raw_dxf, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected dxf_path: " + String(e)) + "}")
            var bd = read_bytes(sd)
            d_doc = parse_dxf(String(unsafe_from_utf8=bd), sd)
        else:
            d_doc = dxf_preset_by_name(preset)

        var solids = dxf_to_brep_solids(d_doc, height, layer)
        var total_vol = Float64(0.0)
        var all_manifold = len(solids) > 0
        for si in range(len(solids)):
            var vr = brep_validate(solids[si])
            if not vr.is_manifold:
                all_manifold = False
            total_vol += Float64(brep_measure(solids[si]).volume)
        var wrote_v = False
        if raw_html.byte_length() > 0:
            var sv: String
            try:
                sv = sanitize_output_path(workspace_root, raw_html)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected viewer_html_out: " + String(e)) + "}")
            var vh = export_dxf_viewer_html(d_doc)
            var vb = vh.as_bytes()
            var vbuf = List[UInt8](capacity=len(vb))
            for vi in range(len(vb)):
                vbuf.append(vb[vi])
            wrote_v = write_file_durable(sv, vbuf)
        return (
            True,
            False,
            '{"ok":' + ("true" if all_manifold else "false")
            + ',"solids":' + String(len(solids))
            + ',"total_volume_m3":' + String(total_vol)
            + ',"all_manifold":' + ("true" if all_manifold else "false")
            + ',"wrote_viewer_html":' + ("true" if wrote_v else "false") + "}",
        )
    if tool_name == "studio.render_programmatic_video":
        var preset = doc.text(doc.object_get(args_node, "preset"), "flint_launch_reel")
        var raw_scene = doc.text(doc.object_get(args_node, "scene_path"), "")
        var w = max(64, min(1280, doc.integer(doc.object_get(args_node, "width"), 320)))
        var h = max(64, min(720, doc.integer(doc.object_get(args_node, "height"), 180)))
        var fps = max(5, min(60, doc.integer(doc.object_get(args_node, "fps"), 24)))
        var frames = max(4, min(300, doc.integer(doc.object_get(args_node, "frames"), 36)))
        var bpm = Float32(doc.number(doc.object_get(args_node, "bpm"), 120.0))
        var raw_gif = doc.text(doc.object_get(args_node, "gif_out"), "")
        var raw_y4m = doc.text(doc.object_get(args_node, "y4m_out"), "")
        var raw_wav = doc.text(doc.object_get(args_node, "wav_out"), "")
        var raw_svg = doc.text(doc.object_get(args_node, "svg_out"), "")
        var raw_html = doc.text(doc.object_get(args_node, "preview_html_out"), "")
        var raw_mp4 = doc.text(doc.object_get(args_node, "mp4_out"), "")
        var codec_str = doc.text(doc.object_get(args_node, "codec"), "avc1")
        var use_avc1 = doc.boolean(doc.object_get(args_node, "use_avc1"), codec_str != "mp4v")
        var mp4_with_audio = doc.boolean(doc.object_get(args_node, "mp4_with_audio"), True)
        var svg_idx = doc.integer(doc.object_get(args_node, "svg_frame"), 0)

        var gif_p = String("")
        var y4m_p = String("")
        var wav_p = String("")
        var svg_p = String("")
        var html_p = String("")
        var mp4_p = String("")
        try:
            if raw_gif.byte_length() > 0:
                gif_p = sanitize_output_path(workspace_root, raw_gif)
            if raw_y4m.byte_length() > 0:
                y4m_p = sanitize_output_path(workspace_root, raw_y4m)
            if raw_wav.byte_length() > 0:
                wav_p = sanitize_output_path(workspace_root, raw_wav)
            if raw_svg.byte_length() > 0:
                svg_p = sanitize_output_path(workspace_root, raw_svg)
            if raw_html.byte_length() > 0:
                html_p = sanitize_output_path(workspace_root, raw_html)
            if raw_mp4.byte_length() > 0:
                mp4_p = sanitize_output_path(workspace_root, raw_mp4)
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected video output path: " + String(e)) + "}")

        if raw_scene.byte_length() > 0:
            var src_mesh: NativeMesh
            var src_label = String("scene:") + raw_scene
            var live_meshes: Int
            var live_tris: Int
            if raw_scene == "live" or raw_scene == "current":
                var live_col = _collect_live_scene_meshes(studio)
                live_meshes = live_col[2]
                live_tris = live_col[3]
                if len(live_col[0]) == 0:
                    src_mesh = proc_box(Float32(1.0), Float32(1.0), Float32(1.0), bevel=Float32(0.05), smooth=True)
                elif len(live_col[0]) == 1:
                    src_mesh = live_col[0][0].copy()
                else:
                    src_mesh = proc_merge(live_col[0])
                src_label = String("scene:live")
            else:
                var safe_sc: String
                try:
                    safe_sc = _sanitize_workspace_path(workspace_root, raw_scene, allow_root_dir=False)
                except e:
                    return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected scene_path: " + String(e)) + "}")
                if safe_sc.endswith(".glb") or safe_sc.endswith(".gltf"):
                    var mdl = load_native_glb(safe_sc)
                    if len(mdl.meshes) == 0:
                        return (True, True, '{"ok":false,"error":' + json_quote("failed to load scene glb: " + raw_scene) + "}")
                    live_meshes = len(mdl.meshes)
                    src_mesh = mdl.meshes[0].copy() if len(mdl.meshes) == 1 else proc_merge(mdl.meshes)
                    live_tris = len(src_mesh.indices) // 3
                else:
                    var sdeck = flscn_scene_to_explainer_deck(safe_sc)
                    var smeshes = List[NativeMesh]()
                    for pi in range(len(sdeck.parts)):
                        if len(sdeck.parts[pi].mesh.positions) > 0:
                            smeshes.append(sdeck.parts[pi].mesh.copy())
                    live_meshes = len(smeshes)
                    if len(smeshes) == 0:
                        src_mesh = proc_box(Float32(1.0), Float32(1.0), Float32(1.0), bevel=Float32(0.05), smooth=True)
                    elif len(smeshes) == 1:
                        src_mesh = smeshes[0].copy()
                    else:
                        src_mesh = proc_merge(smeshes)
                    live_tris = len(src_mesh.indices) // 3
            var rres = render_product_reel(
                src_mesh,
                ReelConfig(src_label, w, h, fps, frames),
                gif_p,
                y4m_p,
                html_p,
                String(""),
                String(""),
                mp4_p,
                mp4_with_audio=mp4_with_audio,
                use_avc1=use_avc1,
            )
            return (
                True,
                False,
                '{"ok":' + ("true" if rres.ok else "false")
                + ',"preset":' + json_quote(src_label)
                + ',"scene_source":' + json_quote(src_label)
                + ',"live_meshes":' + String(live_meshes)
                + ',"live_triangles":' + String(live_tris)
                + ',"codec":' + json_quote("avc1" if use_avc1 else "mp4v")
                + ',"frames_rendered":' + String(rres.frames_rendered)
                + ',"wrote_gif":' + ("true" if rres.wrote_gif else "false")
                + ',"wrote_y4m":' + ("true" if rres.wrote_y4m else "false")
                + ',"wrote_wav":false'
                + ',"wrote_svg":false'
                + ',"wrote_mp4":' + ("true" if rres.wrote_mp4 else "false")
                + ',"mp4_bytes":' + String(rres.mp4_bytes)
                + ',"wrote_preview_html":' + ("true" if rres.wrote_html else "false") + "}",
            )

        var vcfg = VideoRenderConfig(preset, w, h, fps, frames, bpm)
        var vres = render_programmatic_video(
            vcfg, gif_p, y4m_p, wav_p, svg_p, svg_idx, html_p, mp4_p,
            use_avc1=use_avc1, mp4_with_audio=mp4_with_audio,
        )
        return (
            True,
            False,
            '{"ok":' + ("true" if vres.ok else "false")
            + ',"preset":' + json_quote(vres.preset)
            + ',"scene_source":' + json_quote("preset:" + vres.preset)
            + ',"codec":' + json_quote("avc1" if use_avc1 else "mp4v")
            + ',"frames_rendered":' + String(vres.frames_rendered)
            + ',"wrote_gif":' + ("true" if vres.wrote_gif else "false")
            + ',"wrote_y4m":' + ("true" if vres.wrote_y4m else "false")
            + ',"wrote_wav":' + ("true" if vres.wrote_wav else "false")
            + ',"wrote_svg":' + ("true" if vres.wrote_svg else "false")
            + ',"wrote_mp4":' + ("true" if vres.wrote_mp4 else "false")
            + ',"mp4_bytes":' + String(vres.mp4_bytes)
            + ',"wrote_preview_html":' + ("true" if vres.wrote_preview_html else "false") + "}",
        )
    if tool_name == "assets.build_virtual_mesh":
        var raw_glb = doc.text(doc.object_get(args_node, "glb_path"), "")
        var preset = doc.text(doc.object_get(args_node, "preset"), "sphere")
        var max_tris = max(8, min(128, doc.integer(doc.object_get(args_node, "max_tris"), 64)))
        var group_size = max(2, min(16, doc.integer(doc.object_get(args_node, "group_size"), 8)))
        var max_lods = max(1, min(10, doc.integer(doc.object_get(args_node, "max_lods"), 6)))
        var raw_out = doc.text(doc.object_get(args_node, "flvm_out"), "")

        var src_mesh: NativeMesh
        var src_label = String("preset:") + preset
        if raw_glb.byte_length() > 0:
            var safe_glb: String
            try:
                safe_glb = _sanitize_workspace_path(workspace_root, raw_glb, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected glb_path: " + String(e)) + "}")
            var mdl = load_native_glb(safe_glb)
            if len(mdl.meshes) == 0:
                return (True, True, '{"ok":false,"error":' + json_quote("failed to load glb: " + raw_glb) + "}")
            src_mesh = mdl.meshes[0].copy() if len(mdl.meshes) == 1 else proc_merge(mdl.meshes)
            src_label = "glb:" + raw_glb
        elif preset == "sphere":
            src_mesh = proc_sphere(Float32(1.0), 28, True)
        elif preset == "icosahedron":
            src_mesh = proc_icosahedron(Float32(1.0), 3, True)
        elif preset == "torus":
            src_mesh = proc_torus(Float32(1.0), Float32(0.35), 32, 16, True)
        elif preset == "torus_knot":
            src_mesh = proc_torus_knot(2, 3, Float32(1.0), Float32(0.25), 64, 12, True)
        else:
            var solid = cad_preset_by_name(preset)
            src_mesh = brep_to_mesh(solid)
            src_label = "cad:" + solid.name

        var cdag = build_cluster_dag(src_mesh, group_size, max_lods)
        var cdag_monotonic = dag_check_monotonic(cdag)
        var dag = (
            virtual_mesh_dag_from_cluster_dag(src_mesh, cdag)
            if len(cdag.clusters) > 0
            else build_virtual_mesh_dag(src_mesh, max_tris, group_size, max_lods)
        )
        var val = validate_virtual_mesh_dag(dag)
        var flvm = pack_flvm(dag)
        var wrote_flvm = False
        if raw_out.byte_length() > 0:
            var safe_out: String
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected flvm_out: " + String(e)) + "}")
            var pdir = parent_directory(safe_out)
            if pdir.byte_length() > 0:
                _ = make_dirs(pdir)
            wrote_flvm = write_file_durable(safe_out, flvm)
            if not wrote_flvm:
                return (True, True, '{"ok":false,"error":"failed to write flvm_out"}')

        return (
            True,
            False,
            '{"ok":' + ("true" if (val[0] and cdag_monotonic) else "false")
            + ',"source":' + json_quote(src_label)
            + ',"dag_backend":"cluster_dag"'
            + ',"cluster_dag_monotonic":' + ("true" if cdag_monotonic else "false")
            + ',"clusters":' + String(len(dag.clusters))
            + ',"groups":' + String(len(dag.groups))
            + ',"max_lod":' + String(dag.max_lod)
            + ',"root_clusters":' + String(len(dag.root_cluster_ids))
            + ',"lod0_tris":' + String(dag.total_lod0_tris)
            + ',"flvm_bytes":' + String(len(flvm))
            + ',"valid":' + ("true" if val[0] else "false")
            + ',"validation_msg":' + json_quote(val[1])
            + ',"wrote_flvm":' + ("true" if wrote_flvm else "false") + "}",
        )
    if tool_name == "studio.render_product_reel":
        var raw_glb = doc.text(doc.object_get(args_node, "glb_path"), "")
        var raw_scene = doc.text(doc.object_get(args_node, "scene_path"), "")
        var preset = doc.text(doc.object_get(args_node, "preset"), "torus")
        var w = max(64, min(720, doc.integer(doc.object_get(args_node, "width"), 224)))
        var h = max(64, min(720, doc.integer(doc.object_get(args_node, "height"), 168)))
        var fps = max(5, min(60, doc.integer(doc.object_get(args_node, "fps"), 24)))
        var frames = max(4, min(180, doc.integer(doc.object_get(args_node, "frames"), 32)))
        var raw_gif = doc.text(doc.object_get(args_node, "gif_out"), "")
        var raw_y4m = doc.text(doc.object_get(args_node, "y4m_out"), "")
        var raw_mp4 = doc.text(doc.object_get(args_node, "mp4_out"), "")
        var codec_str = doc.text(doc.object_get(args_node, "codec"), "avc1")
        var use_avc1 = doc.boolean(doc.object_get(args_node, "use_avc1"), codec_str != "mp4v")
        var mp4_with_audio = doc.boolean(doc.object_get(args_node, "mp4_with_audio"), True)
        var raw_html = doc.text(doc.object_get(args_node, "html_out"), "")
        var raw_beats = doc.text(doc.object_get(args_node, "beats_out"), "")
        var raw_tl = doc.text(doc.object_get(args_node, "timeline_png_out"), "")

        var src_mesh: NativeMesh
        var src_label = String("preset:") + preset
        var live_meshes = 0
        var live_tris = 0
        if raw_glb.byte_length() > 0:
            var safe_glb: String
            try:
                safe_glb = _sanitize_workspace_path(workspace_root, raw_glb, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected glb_path: " + String(e)) + "}")
            var mdl = load_native_glb(safe_glb)
            if len(mdl.meshes) == 0:
                return (True, True, '{"ok":false,"error":' + json_quote("failed to load glb: " + raw_glb) + "}")
            src_mesh = mdl.meshes[0].copy() if len(mdl.meshes) == 1 else proc_merge(mdl.meshes)
            src_label = "glb:" + raw_glb
        elif raw_scene.byte_length() > 0:
            if raw_scene == "live" or raw_scene == "current":
                var live_col = _collect_live_scene_meshes(studio)
                live_meshes = live_col[2]
                live_tris = live_col[3]
                if len(live_col[0]) == 0:
                    src_mesh = proc_box(Float32(1.0), Float32(1.0), Float32(1.0), bevel=Float32(0.05), smooth=True)
                elif len(live_col[0]) == 1:
                    src_mesh = live_col[0][0].copy()
                else:
                    src_mesh = proc_merge(live_col[0])
                src_label = "scene:live"
            else:
                var safe_sc: String
                try:
                    safe_sc = _sanitize_workspace_path(workspace_root, raw_scene, allow_root_dir=False)
                except e:
                    return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected scene_path: " + String(e)) + "}")
                if safe_sc.endswith(".glb") or safe_sc.endswith(".gltf"):
                    var mdl = load_native_glb(safe_sc)
                    if len(mdl.meshes) == 0:
                        return (True, True, '{"ok":false,"error":' + json_quote("failed to load scene glb: " + raw_scene) + "}")
                    src_mesh = mdl.meshes[0].copy() if len(mdl.meshes) == 1 else proc_merge(mdl.meshes)
                else:
                    var sdeck = flscn_scene_to_explainer_deck(safe_sc)
                    var smeshes = List[NativeMesh]()
                    for pi in range(len(sdeck.parts)):
                        if len(sdeck.parts[pi].mesh.positions) > 0:
                            smeshes.append(sdeck.parts[pi].mesh.copy())
                    if len(smeshes) == 0:
                        src_mesh = proc_box(Float32(1.0), Float32(1.0), Float32(1.0), bevel=Float32(0.05), smooth=True)
                    elif len(smeshes) == 1:
                        src_mesh = smeshes[0].copy()
                    else:
                        src_mesh = proc_merge(smeshes)
                src_label = "scene:" + raw_scene
        elif preset == "torus":
            src_mesh = proc_torus(Float32(1.0), Float32(0.35), 28, 14, True)
        elif preset == "torus_knot":
            src_mesh = proc_torus_knot(2, 3, Float32(1.0), Float32(0.24), 56, 10, True)
        elif preset == "sphere":
            src_mesh = proc_sphere(Float32(1.0), 24, True)
        elif preset == "icosahedron":
            src_mesh = proc_icosahedron(Float32(1.0), 2, True)
        else:
            var solid = cad_preset_by_name(preset)
            src_mesh = brep_to_mesh(solid)
            src_label = "cad:" + solid.name

        var gif_p = String("")
        var y4m_p = String("")
        var mp4_p = String("")
        var html_p = String("")
        var beats_p = String("")
        var tl_p = String("")
        try:
            if raw_gif.byte_length() > 0:
                gif_p = sanitize_output_path(workspace_root, raw_gif)
            if raw_y4m.byte_length() > 0:
                y4m_p = sanitize_output_path(workspace_root, raw_y4m)
            if raw_mp4.byte_length() > 0:
                mp4_p = sanitize_output_path(workspace_root, raw_mp4)
            if raw_html.byte_length() > 0:
                html_p = sanitize_output_path(workspace_root, raw_html)
            if raw_beats.byte_length() > 0:
                beats_p = sanitize_output_path(workspace_root, raw_beats)
            if raw_tl.byte_length() > 0:
                tl_p = sanitize_output_path(workspace_root, raw_tl)
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected reel output path: " + String(e)) + "}")

        var rres = render_product_reel(
            src_mesh,
            ReelConfig(src_label, w, h, fps, frames),
            gif_p,
            y4m_p,
            html_p,
            beats_p,
            tl_p,
            mp4_p,
            mp4_with_audio=mp4_with_audio,
            use_avc1=use_avc1,
        )
        return (
            True,
            False,
            '{"ok":' + ("true" if rres.ok else "false")
            + ',"source":' + json_quote(src_label)
            + ',"codec":' + json_quote("avc1" if use_avc1 else "mp4v")
            + ',"use_avc1":' + ("true" if use_avc1 else "false")
            + ',"mp4_with_audio":' + ("true" if mp4_with_audio else "false")
            + ',"live_meshes":' + String(live_meshes)
            + ',"live_triangles":' + String(live_tris)
            + ',"frames_rendered":' + String(rres.frames_rendered)
            + ',"detected_cuts":' + String(rres.detected_cuts)
            + ',"shot_count":' + String(rres.shot_count)
            + ',"wrote_gif":' + ("true" if rres.wrote_gif else "false")
            + ',"wrote_y4m":' + ("true" if rres.wrote_y4m else "false")
            + ',"wrote_mp4":' + ("true" if rres.wrote_mp4 else "false")
            + ',"mp4_bytes":' + String(rres.mp4_bytes)
            + ',"wrote_html":' + ("true" if rres.wrote_html else "false")
            + ',"wrote_beats":' + ("true" if rres.wrote_beats else "false")
            + ',"wrote_timeline_png":' + ("true" if rres.wrote_timeline_png else "false")
            + ',"beats":' + rres.beats_json + "}",
        )
    if tool_name == "scene.import_sfm_poses":
        var raw_tum = doc.text(doc.object_get(args_node, "tum_path"), "")
        var raw_colmap = doc.text(doc.object_get(args_node, "colmap_dir"), "")
        var do_refine = doc.boolean(doc.object_get(args_node, "refine"), True)
        var interp_fps = doc.integer(doc.object_get(args_node, "interp_fps"), 0)
        var raw_tum_out = doc.text(doc.object_get(args_node, "tum_out"), "")
        var raw_col_out = doc.text(doc.object_get(args_node, "colmap_out_dir"), "")

        var sfm_scene = SfmScene()
        var rmse_before = Float32(0.0)
        var rmse_after = Float32(0.0)
        var stop_it = 0
        var converged = True
        var src_kind = String("demo_orbit")
        var track_observations = 0

        if raw_tum.byte_length() > 0:
            var st: String
            try:
                st = _sanitize_workspace_path(workspace_root, raw_tum, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected tum_path: " + String(e)) + "}")
            var tb = read_bytes(st)
            if len(tb) == 0:
                return (True, True, '{"ok":false,"error":"failed to read tum_path"}')
            sfm_scene.poses = parse_tum_trajectory(String(unsafe_from_utf8=tb))
            src_kind = "tum:" + raw_tum
        elif raw_colmap.byte_length() > 0:
            var sc: String
            try:
                sc = _sanitize_workspace_path(workspace_root, raw_colmap, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected colmap_dir: " + String(e)) + "}")
            var cb = read_bytes(sc + "/cameras.txt")
            var ib = read_bytes(sc + "/images.txt")
            if len(cb) > 0 and len(ib) > 0:
                sfm_scene.cameras = parse_colmap_cameras_txt(String(unsafe_from_utf8=cb))
                sfm_scene.poses = parse_colmap_images_txt(String(unsafe_from_utf8=ib))
                var pb = read_bytes(sc + "/points3D.txt")
                if len(pb) > 0:
                    sfm_scene.points = parse_colmap_points3d_txt(String(unsafe_from_utf8=pb))
                src_kind = "colmap:" + raw_colmap
            else:
                var cbin = read_bytes(sc + "/cameras.bin")
                var ibin = read_bytes(sc + "/images.bin")
                if len(cbin) == 0 or len(ibin) == 0:
                    return (
                        True,
                        True,
                        '{"ok":false,"error":"missing cameras.txt/images.txt or cameras.bin/images.bin in colmap_dir"}',
                    )
                sfm_scene.cameras = parse_colmap_cameras_bin(cbin)
                var bin_imgs = parse_colmap_images_bin(ibin)
                if len(sfm_scene.cameras)==0 or len(bin_imgs)==0:
                    return (True, True, '{"ok":false,"error":"unsupported camera or incomplete binary COLMAP model"}')
                sfm_scene.poses.clear()
                for bi in range(len(bin_imgs)):
                    if sfm_scene.find_camera_idx(bin_imgs[bi].pose.camera_id)<0:
                        return (True, True, '{"ok":false,"error":"missing camera in COLMAP model"}')
                    sfm_scene.poses.append(bin_imgs[bi].pose.copy())
                var pbin = read_bytes(sc + "/points3D.bin")
                if len(pbin) > 0:
                    var bin_pts = parse_colmap_points3d_bin(pbin)
                    sfm_scene.points.clear()
                    for pi in range(len(bin_pts)):
                        sfm_scene.points.append(bin_pts[pi].point)
                    if len(bin_pts)==0 and (len(pbin)!=8 or pbin[0]!=0):
                        return (True, True, '{"ok":false,"error":"incomplete points3D.bin"}')
                    try:
                        var observed=colmap_observations(bin_imgs, bin_pts)
                        track_observations=len(observed)
                        if track_observations>0:
                            var rectified=True
                            for lens in sfm_scene.cameras:
                                rectified=rectified and lens.k1==0 and lens.k2==0 and lens.p1==0 and lens.p2==0
                            if not rectified and do_refine:
                                return (True, True, '{"ok":false,"error":"undistort COLMAP inputs before pinhole refinement"}')
                            if rectified:
                                rmse_before=compute_reprojection_rmse(sfm_scene,observed)
                                rmse_after=rmse_before
                                if do_refine:
                                    var candidate=sfm_scene.copy()
                                    var fit=refine_sfm_adaptive(candidate,observed,LoopRefineConfig.default_cfg())
                                    var error_after=compute_reprojection_rmse(candidate,observed)
                                    if error_after<=rmse_before:
                                        sfm_scene=candidate^
                                        rmse_after=error_after
                                        converged=fit.converged
                                    else:
                                        converged=False
                                    stop_it=fit.stop_iter
                    except e:
                        return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
                src_kind = "colmap_bin:" + raw_colmap
        else:
            var bench = build_synthetic_orbit_sfm_bench(8, 36, Float32(0.08), Float32(0.06))
            sfm_scene = bench[0].copy()
            rmse_before = compute_reprojection_rmse(sfm_scene, bench[1])
            rmse_after = rmse_before
            if do_refine:
                coarse_pose_graph_average(sfm_scene.poses, bench[2], 10)
                var rep = refine_sfm_adaptive(sfm_scene, bench[1], LoopRefineConfig.default_cfg())
                rmse_after = rep.final_rmse_px
                stop_it = rep.stop_iter
                converged = rep.converged

        var interp_count = len(sfm_scene.poses)
        if interp_fps > 0 and len(sfm_scene.poses) >= 2:
            var t0 = sfm_scene.poses[0].timestamp
            var t1 = sfm_scene.poses[len(sfm_scene.poses) - 1].timestamp
            var steps = max(2, min(2000, Int((t1 - t0) * Float64(interp_fps)) + 1))
            var ts = List[Float64](capacity=steps)
            for si in range(steps):
                ts.append(t0 + (t1 - t0) * Float64(si) / Float64(max(1, steps - 1)))
            sfm_scene.poses = interpolate_keyframe_trajectory(sfm_scene.poses, ts)
            interp_count = len(sfm_scene.poses)

        var wrote_tum = False
        if raw_tum_out.byte_length() > 0:
            var sto: String
            try:
                sto = sanitize_output_path(workspace_root, raw_tum_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected tum_out: " + String(e)) + "}")
            var tt = export_tum_trajectory(sfm_scene.poses)
            var tb_out = tt.as_bytes()
            var tbuf = List[UInt8](capacity=len(tb_out))
            for bi in range(len(tb_out)):
                tbuf.append(tb_out[bi])
            wrote_tum = write_file_durable(sto, tbuf)

        var wrote_colmap = False
        if raw_col_out.byte_length() > 0:
            var sco: String
            try:
                sco = _sanitize_workspace_path(workspace_root, raw_col_out, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected colmap_out_dir: " + String(e)) + "}")
            _ = make_dirs(sco)
            var c_str = export_colmap_cameras_txt(sfm_scene.cameras)
            var i_str = export_colmap_images_txt(sfm_scene.poses)
            var p_str = export_colmap_points3d_txt(sfm_scene.points)
            var cb_s = c_str.as_bytes(); var cbuf = List[UInt8](capacity=len(cb_s))
            for bi in range(len(cb_s)):
                cbuf.append(cb_s[bi])
            var ib_s = i_str.as_bytes(); var ibuf = List[UInt8](capacity=len(ib_s))
            for bi in range(len(ib_s)):
                ibuf.append(ib_s[bi])
            var pb_s = p_str.as_bytes(); var pbuf = List[UInt8](capacity=len(pb_s))
            for bi in range(len(pb_s)):
                pbuf.append(pb_s[bi])
            wrote_colmap = (
                write_file_durable(sco + "/cameras.txt", cbuf)
                and write_file_durable(sco + "/images.txt", ibuf)
                and write_file_durable(sco + "/points3D.txt", pbuf)
            )

        var first_pos_json = String("null")
        if len(sfm_scene.poses) > 0:
            var fl0 = opencv_to_flint_pose(sfm_scene.poses[0].pos_c2w, sfm_scene.poses[0].rot_c2w)
            first_pos_json = _fmt_vec3_json(fl0[0])

        return (
            True,
            False,
            '{"ok":true,"source":' + json_quote(src_kind)
            + ',"cameras":' + String(len(sfm_scene.cameras))
            + ',"poses":' + String(interp_count)
            + ',"points":' + String(len(sfm_scene.points))
            + ',"track_observations":' + String(track_observations)
            + ',"rmse_before_px":' + String(Float64(rmse_before))
            + ',"rmse_after_px":' + String(Float64(rmse_after))
            + ',"stop_iter":' + String(stop_it)
            + ',"converged":' + ("true" if converged else "false")
            + ',"first_flint_pos":' + first_pos_json
            + ',"wrote_tum":' + ("true" if wrote_tum else "false")
            + ',"wrote_colmap":' + ("true" if wrote_colmap else "false") + "}",
        )
    if tool_name == "cad.plan_and_validate":
        var preset = doc.text(doc.object_get(args_node, "preset"), "workshop_floor")
        var raw_dxf = doc.text(doc.object_get(args_node, "dxf_out"), "")
        var raw_svg = doc.text(doc.object_get(args_node, "svg_out"), "")
        var raw_html = doc.text(doc.object_get(args_node, "html_out"), "")
        var raw_glb = doc.text(doc.object_get(args_node, "glb_out"), "")

        var spec = floorplan_preset_by_name(preset)
        var rep = validate_floorplan(spec)
        var rb = verify_floorplan_dxf_readback(spec)

        var wrote_dxf = False
        var wrote_svg = False
        var wrote_html = False
        var wrote_glb = False
        try:
            if raw_dxf.byte_length() > 0:
                var sd = sanitize_output_path(workspace_root, raw_dxf)
                var db = rb[0].as_bytes()
                var dbuf = List[UInt8](capacity=len(db))
                for bi in range(len(db)):
                    dbuf.append(db[bi])
                wrote_dxf = write_file_durable(sd, dbuf)
            if raw_svg.byte_length() > 0:
                var ss = sanitize_output_path(workspace_root, raw_svg)
                var svg_s = export_floorplan_svg(spec, rep)
                var sb = svg_s.as_bytes()
                var sbuf = List[UInt8](capacity=len(sb))
                for bi in range(len(sb)):
                    sbuf.append(sb[bi])
                wrote_svg = write_file_durable(ss, sbuf)
            if raw_html.byte_length() > 0:
                var sh = sanitize_output_path(workspace_root, raw_html)
                var h_s = export_floorplan_report_html(spec, rep, rb[1])
                var hb = h_s.as_bytes()
                var hbuf = List[UInt8](capacity=len(hb))
                for bi in range(len(hb)):
                    hbuf.append(hb[bi])
                wrote_html = write_file_durable(sh, hbuf)
            if raw_glb.byte_length() > 0:
                var sg = sanitize_output_path(workspace_root, raw_glb)
                var m3d = floorplan_to_3d_mesh(spec)
                var mdl = NativeModel()
                mdl.meshes.append(m3d^)
                var glb_b = encode_native_glb(mdl)
                wrote_glb = write_file_durable(sg, glb_b)
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected floorplan output path: " + String(e)) + "}")

        return (
            True,
            False,
            '{"ok":' + ("true" if (rep.ok and rb[1].ok) else "false")
            + ',"preset":' + json_quote(spec.name)
            + ',"gross_area_m2":' + String(Float64(rep.gross_area_m2))
            + ',"net_area_m2":' + String(Float64(rep.net_programmed_area_m2))
            + ',"circulation_ratio":' + String(Float64(rep.circulation_ratio))
            + ',"reachable_rooms":' + String(rep.reachable_rooms)
            + ',"total_rooms":' + String(rep.total_rooms)
            + ',"tier1_errors":' + String(rep.tier1_errors)
            + ',"tier2_revisions":' + String(rep.tier2_revisions)
            + ',"tier3_advisories":' + String(rep.tier3_advisories)
            + ',"dxf_readback_ok":' + ("true" if rb[1].ok else "false")
            + ',"dxf_entities":' + String(rb[1].readback_entities)
            + ',"wrote_dxf":' + ("true" if wrote_dxf else "false")
            + ',"wrote_svg":' + ("true" if wrote_svg else "false")
            + ',"wrote_html":' + ("true" if wrote_html else "false")
            + ',"wrote_glb":' + ("true" if wrote_glb else "false") + "}",
        )
    if tool_name == "render.bake_octa_impostor":
        var raw_glb = doc.text(doc.object_get(args_node, "glb_path"), "")
        var preset = doc.text(doc.object_get(args_node, "preset"), "tree")
        var grid_n = max(2, min(12, doc.integer(doc.object_get(args_node, "grid_n"), 4)))
        var cell_res = max(8, min(128, doc.integer(doc.object_get(args_node, "cell_res"), 32)))
        var raw_alb = doc.text(doc.object_get(args_node, "albedo_png_out"), "")
        var raw_nrm = doc.text(doc.object_get(args_node, "normal_png_out"), "")
        var raw_dep = doc.text(doc.object_get(args_node, "depth_png_out"), "")

        var src_mesh: NativeMesh
        var src_label = String("preset:") + preset
        if raw_glb.byte_length() > 0:
            var sg: String
            try:
                sg = _sanitize_workspace_path(workspace_root, raw_glb, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected glb_path: " + String(e)) + "}")
            var mdl = load_native_glb(sg)
            if len(mdl.meshes) == 0:
                return (True, True, '{"ok":false,"error":' + json_quote("failed to load glb: " + raw_glb) + "}")
            src_mesh = mdl.meshes[0].copy() if len(mdl.meshes) == 1 else proc_merge(mdl.meshes)
            src_label = "glb:" + raw_glb
        elif preset == "tree" or preset == "pine":
            src_mesh = proc_cone(Float32(0.85), Float32(1.8), 16, True)
        elif preset == "sphere":
            src_mesh = proc_sphere(Float32(1.0), 20, True)
        elif preset == "torus":
            src_mesh = proc_torus(Float32(1.0), Float32(0.35), 24, 12, True)
        else:
            var solid = cad_preset_by_name(preset)
            src_mesh = brep_to_mesh(solid)
            src_label = "cad:" + solid.name

        var atlas = bake_octa_impostor_atlas(src_mesh, grid_n, cell_res, src_label)
        var probe = raymarch_octa_impostor(atlas, atlas.center + Vec3(0.0, 2.5, 2.5), Vec3(0.0, -2.5, -2.5))
        var pngs = export_impostor_atlas_pngs(atlas)
        var p_alb = pngs[0].copy()
        var p_nrm = pngs[1].copy()
        var p_dep = pngs[2].copy()

        var w_alb = False
        var w_nrm = False
        var w_dep = False
        try:
            if raw_alb.byte_length() > 0:
                w_alb = write_file_durable(sanitize_output_path(workspace_root, raw_alb), p_alb)
            if raw_nrm.byte_length() > 0:
                w_nrm = write_file_durable(sanitize_output_path(workspace_root, raw_nrm), p_nrm)
            if raw_dep.byte_length() > 0:
                w_dep = write_file_durable(sanitize_output_path(workspace_root, raw_dep), p_dep)
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected impostor output path: " + String(e)) + "}")

        return (
            True,
            False,
            '{"ok":true,"source":' + json_quote(src_label)
            + ',"grid_n":' + String(atlas.grid_n)
            + ',"cell_res":' + String(atlas.cell_res)
            + ',"atlas_dim":' + String(atlas.atlas_dim)
            + ',"covered_texels":' + String(atlas.covered_texels)
            + ',"parallax_probe_hit":' + ("true" if probe.hit else "false")
            + ',"probe_ao":' + String(Float64(probe.ao))
            + ',"wrote_albedo":' + ("true" if w_alb else "false")
            + ',"wrote_normal":' + ("true" if w_nrm else "false")
            + ',"wrote_depth":' + ("true" if w_dep else "false") + "}",
        )
    if tool_name == "scene.build_city_world":
        var raw_gis = doc.text(doc.object_get(args_node, "gis_path"), "")
        var b_count = max(8, min(3000, doc.integer(doc.object_get(args_node, "buildings"), 256)))
        var raw_glb = doc.text(doc.object_get(args_node, "glb_out"), "")
        var raw_gif = doc.text(doc.object_get(args_node, "flyover_gif_out"), "")
        var raw_y4m = doc.text(doc.object_get(args_node, "flyover_y4m_out"), "")
        var raw_png = doc.text(doc.object_get(args_node, "hero_png_out"), "")
        var fw = max(64, min(640, doc.integer(doc.object_get(args_node, "width"), 224)))
        var fh = max(48, min(360, doc.integer(doc.object_get(args_node, "height"), 126)))
        var fcnt = max(2, min(96, doc.integer(doc.object_get(args_node, "frames"), 12)))

        var ds: CityDataset
        if raw_gis.byte_length() > 0:
            var sg: String
            try:
                sg = _sanitize_workspace_path(workspace_root, raw_gis, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected gis_path: " + String(e)) + "}")
            var gb = read_bytes(sg)
            if len(gb) == 0:
                return (True, True, '{"ok":false,"error":"failed to read gis_path"}')
            var gtxt = String(unsafe_from_utf8=gb)
            if raw_gis.endswith(".gml") or raw_gis.endswith(".xml") or raw_gis.endswith(".GML"):
                ds = parse_citygml_buildings(gtxt, 0.0, 0.0, raw_gis)
            else:
                ds = parse_geojson_buildings(gtxt, 0.0, 0.0, raw_gis)
        else:
            ds = build_yokohama_bay_demo_city(b_count)

        var built = extrude_city_buildings_mesh(ds, len(ds.buildings))
        var wrote_glb = False
        var gif_p = String("")
        var y4m_p = String("")
        var png_p = String("")
        try:
            if raw_glb.byte_length() > 0:
                var s_glb = sanitize_output_path(workspace_root, raw_glb)
                var mdl = NativeModel()
                mdl.meshes.append(built[0].copy())
                mdl.meshes.append(build_ferris_wheel_mesh())
                var glb_bytes = encode_native_glb(mdl)
                wrote_glb = write_file_durable(s_glb, glb_bytes)
            if raw_gif.byte_length() > 0:
                gif_p = sanitize_output_path(workspace_root, raw_gif)
            if raw_y4m.byte_length() > 0:
                y4m_p = sanitize_output_path(workspace_root, raw_y4m)
            if raw_png.byte_length() > 0:
                png_p = sanitize_output_path(workspace_root, raw_png)
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected city output path: " + String(e)) + "}")

        var w_gif = False
        var w_y4m = False
        var w_png = False
        var rendered = 0
        if gif_p.byte_length() > 0 or y4m_p.byte_length() > 0 or png_p.byte_length() > 0:
            var fp = render_twilight_city_flyover(ds, build_waterfront_flyover_path(), fw, fh, fcnt, 24, gif_p, y4m_p, png_p)
            rendered = fp[1]; w_gif = fp[2]; w_y4m = fp[3]; w_png = fp[4]

        return (
            True,
            False,
            '{"ok":true,"city":' + json_quote(ds.name)
            + ',"buildings":' + String(len(ds.buildings))
            + ',"aviation_beacons":' + String(len(built[1]))
            + ',"vertices":' + String(len(built[0].positions) // 3)
            + ',"triangles":' + String(len(built[0].indices) // 3)
            + ',"frames_rendered":' + String(rendered)
            + ',"wrote_glb":' + ("true" if wrote_glb else "false")
            + ',"wrote_gif":' + ("true" if w_gif else "false")
            + ',"wrote_y4m":' + ("true" if w_y4m else "false")
            + ',"wrote_png":' + ("true" if w_png else "false") + "}",
        )
    if tool_name == "anim.neko_animator":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        if mode == "demo":
            var rep = run_neko_anim_demo(safe_out)
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"demo","report":' + rep + "}")
        if mode == "presets":
            var rep = run_neko_anim_presets_suite()
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"presets","report":' + rep + "}")
        if mode == "agent":
            var rep = run_neko_anim_agent_demo()
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"agent","report":' + rep + "}")
        var d_rep = run_neko_anim_demo(safe_out)
        var p_rep = run_neko_anim_presets_suite()
        var a_rep = run_neko_anim_agent_demo()
        var ok = ('"all_ok":true' in d_rep) and ('"all_ok":true' in p_rep) and ('"all_ok":true' in a_rep)
        return (
            True,
            not ok,
            '{"ok":' + ("true" if ok else "false")
            + ',"mode":"all","demo":' + d_rep
            + ',"presets":' + p_rep
            + ',"agent":' + a_rep + "}",
        )
    if tool_name == "cad.agent_verify":
        var mode = _first_str_arg(doc, args_node, "mode", "fit-test")
        if mode == "demo":
            var raw_dir = _first_str_arg(doc, args_node, "work_dir", "build/mcp_cad_agent_demo")
            var safe_dir: String
            try:
                safe_dir = sanitize_output_path(workspace_root, raw_dir)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected work_dir: " + String(e)) + "}")
            var rep = run_cadio_agent_demo(safe_dir)
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"demo","report":' + rep + "}")
        if mode == "e1-e4":
            var rep = run_e1_e4_evidence_suite()
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"e1-e4","report":' + rep + "}")
        if mode == "tools":
            var sess = CadAgentSession()
            var resp = sess.call("tools.list", "{}")
            var ok = resp.ok and ('"verbs"' in resp.result_json)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"tools","result":' + resp.result_json + "}")
        var rep = run_motor_plate_fit_suite()
        var ok = '"all_ok":true' in rep
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"fit-test","report":' + rep + "}")
    if tool_name == "render.threert_benchmark":
        var scene = _first_str_arg(doc, args_node, "scene", "porcelain_gallery")
        var merged = doc.boolean(doc.object_get(args_node, "merged"), False)
        var ray_scale = _first_str_arg(doc, args_node, "ray_scale", "full")
        var sampling = _first_str_arg(doc, args_node, "sampling", "sobol")
        var verify_vk = doc.boolean(doc.object_get(args_node, "verify_vulkan"), False)
        var rep = run_threert_hybrid_benchmark(scene, 32, 24, merged, ray_scale, sampling, verify_vk)
        return (True, not rep.ok, format_threert_bench_json(rep))
    if tool_name == "shader.compile_mojo_wgsl":
        var preset = _first_str_arg(doc, args_node, "preset", "raymarch")
        var opt_level = doc.integer(doc.object_get(args_node, "opt_level"), 3)
        var src = sample_mojo_pbr_raymarch_shader()
        if preset == "compute":
            src = sample_mojo_compute_particle_shader()
        elif preset == "texture_pbr":
            src = sample_mojo_texture_pbr_shader()
        elif preset == "workgroup_reduce":
            src = sample_mojo_workgroup_reduce_shader()
        var r = compile_mojo_shader_to_wgsl(src, opt_level)
        return (
            True,
            not r.ok,
            '{"ok":' + ("true" if r.ok else "false")
            + ',"preset":' + json_quote(preset)
            + ',"opt_level":' + String(r.opt_level)
            + ',"wgsl_bytes":' + String(r.wgsl.byte_length())
            + ',"entry_points":' + String(len(r.entry_points))
            + ',"fma_fused":' + String(r.fma_fused)
            + ',"licm_hoisted":' + String(r.licm_hoisted)
            + ',"alu_savings_pct":' + String(r.est_alu_savings_pct)
            + ',"est_vgprs":' + String(r.est_vgprs)
            + ',"est_occupancy_pct":' + String(r.est_occupancy_pct) + "}",
        )
    if tool_name == "ml.uspace_stream":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        if mode == "demo":
            var rep = run_uspace_stream_demo(safe_out)
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"demo","report":' + rep + "}")
        if mode == "streamlink":
            var rep = run_uspace_mask_streamlink_suite()
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"streamlink","report":' + rep + "}")
        if mode == "qa":
            var rep = run_uspace_qa_benchmark()
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"qa","report":' + rep + "}")
        var d_rep = run_uspace_stream_demo(safe_out)
        var s_rep = run_uspace_mask_streamlink_suite()
        var q_rep = run_uspace_qa_benchmark()
        var ok = ('"all_ok":true' in d_rep) and ('"all_ok":true' in s_rep) and ('"all_ok":true' in q_rep)
        return (
            True,
            not ok,
            '{"ok":' + ("true" if ok else "false")
            + ',"mode":"all","demo":' + d_rep
            + ',"streamlink":' + s_rep
            + ',"qa":' + q_rep + "}",
        )
    if tool_name == "mesh.vibe_qa":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        if mode == "quad":
            var rep = run_vibe_quad_audit_demo()
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"quad","report":' + rep + "}")
        if mode == "rear":
            var rep = run_vibe_rear_profile_demo()
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"rear","report":' + rep + "}")
        if mode == "pose":
            var rep = run_vibe_pose_audit_demo()
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"pose","report":' + rep + "}")
        if mode == "studio":
            var rep = run_vibe_studio_lock_demo(safe_out)
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"studio","report":' + rep + "}")
        var rep = run_vibe_model_full_suite(safe_out)
        var ok = '"all_ok":true' in rep
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"all","report":' + rep + "}")
    if tool_name == "render.luxcore_transport":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        if mode == "spectral":
            var rep = run_luxcore_spectral_suite()
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"spectral","report":' + rep + "}")
        if mode == "bidir" or mode == "photongi":
            var rep = run_luxcore_bidir_photongi_suite()
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"bidir","report":' + rep + "}")
        if mode == "volumes":
            var rep = run_luxcore_volumes_suite()
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"volumes","report":' + rep + "}")
        if mode == "pipeline":
            var rep = run_luxcore_pipeline_suite(safe_out)
            var ok = '"all_ok":true' in rep
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"pipeline","report":' + rep + "}")
        var rep = run_luxcore_full_suite(safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"all","report":' + rep + "}")
    if tool_name == "render.mitsuba_diff":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        if mode == "prb":
            var rep = run_mitsuba_prb_suite(safe_out)
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"prb","report":' + rep + "}")
        if mode == "projective":
            var rep = run_mitsuba_projective_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"projective","report":' + rep + "}")
        if mode == "largesteps":
            var rep = run_mitsuba_largesteps_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"largesteps","report":' + rep + "}")
        if mode == "polarized":
            var rep = run_polarized_mueller_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"polarized","report":' + rep + "}")
        if mode == "spectral":
            var rep = run_mitsuba_spectral_volprim_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"spectral","report":' + rep + "}")
        var rep = run_mitsuba_full_suite(safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"all","report":' + rep + "}")
    if tool_name == "render.appleseed_vfx":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        if mode == "lighttree":
            var rep = run_appleseed_lighttree_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"lighttree","report":' + rep + "}")
        if mode == "ggx" or mode == "hair":
            var rep = run_appleseed_ggx_hair_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"ggx","report":' + rep + "}")
        if mode == "bssrdf":
            var rep = run_appleseed_bssrdf_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"bssrdf","report":' + rep + "}")
        if mode == "adaptive" or mode == "cryptomatte":
            var rep = run_adaptive_tile_and_cryptomatte_demo(safe_out)
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"adaptive","report":' + rep + "}")
        if mode == "lens":
            var rep = run_multilens_optics_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"lens","report":' + rep + "}")
        var rep = run_appleseed_full_suite(safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"all","report":' + rep + "}")
    if tool_name == "render.ospray_scivis":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        if mode == "simd8":
            var rep = run_simd8_packet_parity_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"simd8","report":' + rep + "}")
        if mode == "isosurface" or mode == "clip":
            var rep = run_scivis_isosurface_clipping_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"isosurface","report":' + rep + "}")
        if mode == "squad" or mode == "quad":
            var rep = run_spherical_quad_sampling_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"squad","report":' + rep + "}")
        if mode == "sortlast" or mode == "mpi":
            var rep = run_distributed_sort_last_suite(safe_out)
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"sortlast","report":' + rep + "}")
        var rep = run_ospray_full_suite(safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"all","report":' + rep + "}")
    if tool_name == "ml.depth_pro2":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        if mode == "fov":
            var rep = run_depthpro2_fov_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"fov","report":' + rep + "}")
        if mode == "streaming" or mode == "buffered" or mode == "unbuffered":
            var rep = run_depthpro2_streaming_suite(mode)
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"streaming","report":' + rep + "}")
        if mode == "quant16":
            var rep = run_depthpro2_quant16_suite(safe_out)
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"quant16","report":' + rep + "}")
        var rep = run_depthpro2_full_suite(safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"all","report":' + rep + "}")
    if tool_name == "mesh.open3d_geom":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        if mode == "icp" or mode == "fpfh":
            var rep = run_open3d_fpfh_icp_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"icp","report":' + rep + "}")
        if mode == "posegraph":
            var rep = run_open3d_posegraph_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"posegraph","report":' + rep + "}")
        if mode == "tsdf":
            var rep = run_open3d_tsdf_suite(safe_out)
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"tsdf","report":' + rep + "}")
        if mode == "filters":
            var rep = run_open3d_filters_suite()
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"filters","report":' + rep + "}")
        var rep = run_open3d_full_suite(safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"all","report":' + rep + "}")
    if tool_name == "cad.sections_sdf":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        if mode == "bearing":
            var rep = run_sections_object_suite(SEC_OBJ_BEARING, safe_out)
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"bearing","report":' + rep + "}")
        if mode == "filter":
            var rep = run_sections_object_suite(SEC_OBJ_FILTER, safe_out)
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"filter","report":' + rep + "}")
        if mode == "baseball":
            var rep = run_sections_object_suite(SEC_OBJ_BASEBALL, safe_out)
            var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
            return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"baseball","report":' + rep + "}")
        var rep = run_sections_full_suite(safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":"all","report":' + rep + "}")
    if tool_name == "character.joe_higan_bust":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        var rep = run_joe_higan_suite(safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":' + json_quote(mode) + ',"report":' + rep + "}")
    if tool_name == "character.studio_pipeline":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        var rep = run_character_studio_mode("all" if mode == "export" else mode, safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":' + json_quote(mode) + ',"report":' + rep + "}")
    if tool_name == "character.merita_cleanup":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        var rep = run_merita_mode(mode, safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":' + json_quote(mode) + ',"report":' + rep + "}")
    if tool_name == "character.shared_base_body":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        var rep = run_sotai_mode("all" if mode == "qa" else mode, safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":' + json_quote(mode) + ',"report":' + rep + "}")
    if tool_name == "render.cv_visual_qa":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        var rep = run_cv_qa_mode(mode, safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":' + json_quote(mode) + ',"report":' + rep + "}")
    if tool_name == "character.foundry_pipeline":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        var rep = run_character_foundry_mode(mode, safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":' + json_quote(mode) + ',"report":' + rep + "}")
    if tool_name == "character.anime_pilot":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        var rep = run_anime_pilot_mode(mode, safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":' + json_quote(mode) + ',"report":' + rep + "}")
    if tool_name == "assets.gis_terrain":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        var rep = run_gis_terrain_mode(mode, safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":' + json_quote(mode) + ',"report":' + rep + "}")
    if tool_name == "cad.step_three_view":
        var mode = _first_str_arg(doc, args_node, "mode", "all")
        var raw_out = _first_str_arg(doc, args_node, "out_dir", "")
        var safe_out = String("")
        if raw_out.byte_length() > 0:
            try:
                safe_out = sanitize_output_path(workspace_root, raw_out)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected out_dir: " + String(e)) + "}")
        var rep = run_step_three_view_mode(mode, safe_out)
        var ok = ('"all_ok":true' in rep) and not ('"all_ok":false' in rep)
        return (True, not ok, '{"ok":' + ("true" if ok else "false") + ',"mode":' + json_quote(mode) + ',"report":' + rep + "}")
    return (False, False, "")


struct McpAssetsAsyncJobSpec(Copyable, Movable):
    """Deferred async child-process job request returned by `dispatch_mcp_assets_io_tool`
    so `McpServerV2` can start socket-safe background cook/package jobs without coupling (`#089`)."""
    var needed: Bool
    var pending_kind: Int
    var job_kind: Int
    var title: String
    var argv: List[String]
    var cwd: String
    var rel_out: String
    var abs_out: String
    var extra_json: String

    def __init__(out self):
        self.needed = False
        self.pending_kind = 0
        self.job_kind = 0
        self.title = String("")
        self.argv = List[String]()
        self.cwd = String("")
        self.rel_out = String("")
        self.abs_out = String("")
        self.extra_json = String("")

    def __init__(out self, *, copy: Self):
        self.needed = copy.needed
        self.pending_kind = copy.pending_kind
        self.job_kind = copy.job_kind
        self.title = copy.title
        self.argv = copy.argv.copy()
        self.cwd = copy.cwd
        self.rel_out = copy.rel_out
        self.abs_out = copy.abs_out
        self.extra_json = copy.extra_json


def mcp_package_result_json(studio: FlintStudioState, abs_out: String, rel_out: String, extra: String) -> String:
    var manifest_path = abs_out + "/MANIFEST.txt"
    var run_sh_path = abs_out + "/run.sh"
    var pack_name = _resolve_packaged_flpk_name(manifest_path)
    var flpk_path = (abs_out + "/" + pack_name) if pack_name.byte_length() > 0 else String("")
    var has_flpk = flpk_path.byte_length() > 0 and file_size(flpk_path) > 0
    return (
        '{"ok":true,"output_dir":' + json_quote(rel_out)
        + ',"abs_output_dir":' + json_quote(abs_out)
        + ',"run_sh":' + json_quote(run_sh_path)
        + ',"has_assets_flpk":' + ("true" if has_flpk else "false")
        + ',"assets_flpk":' + json_quote(flpk_path if has_flpk else String(""))
        + ',"manifest":' + json_quote(manifest_path if file_size(manifest_path) > 0 else String(""))
        + extra
        + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}"
    )


@no_inline
def dispatch_mcp_assets_io_tool(
    tool_name: String,
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    active_client_key: Int,
    cook_helper_exe: String,
    import_allow_dirs: List[String],
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
) -> Tuple[Bool, Bool, String, McpAssetsAsyncJobSpec]:
    """Extracted asset-IO domain handlers (`assets.list_and_cook`, `asset.import`, `asset.list`,
    `prefab.spawn`, `project.package`) moved out of `studio_mcp_handlers.mojo` (`#089`)."""
    var no_async = McpAssetsAsyncJobSpec()

    # 1. assets.list_and_cook (strictly sandboxed inside `workspace_root`)
    if tool_name == "assets.list_and_cook":
        var raw_src_dir = doc.text(doc.object_get(args_node, "source_dir"), "")
        var raw_out_flpk = doc.text(doc.object_get(args_node, "output_flpk"), "")
        var raw_c_dir = doc.text(doc.object_get(args_node, "cache_dir"), DEFAULT_COOK_CACHE_DIR)
        var force_c = doc.boolean(doc.object_get(args_node, "force_recook"), False)

        var cook_json = String("null")
        if raw_out_flpk.byte_length() > 0 or raw_src_dir.byte_length() > 0:
            if raw_src_dir.byte_length() == 0 or raw_out_flpk.byte_length() == 0:
                return (True, True, '{"ok":false,"error":"both source_dir and output_flpk are required when cooking"}', no_async^)
            var src_dir: String
            var out_flpk: String
            var c_dir: String
            try:
                src_dir = _sanitize_workspace_path(workspace_root, raw_src_dir, allow_root_dir=True)
                out_flpk = sanitize_output_path(workspace_root, raw_out_flpk)
                c_dir = _sanitize_workspace_path(workspace_root, raw_c_dir, allow_root_dir=False)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected cook path: " + String(e)) + "}", no_async^)

            if active_client_key != 0:
                var cargv = List[String]()
                if cook_helper_exe.byte_length() > 0 and file_size(cook_helper_exe) > 0:
                    cargv.append(cook_helper_exe)
                    cargv.append(String(MCP_COOK_WORKER_FLAG))
                    cargv.append(src_dir)
                    cargv.append(out_flpk)
                    cargv.append(c_dir)
                    cargv.append("1" if force_c else "0")
                elif not force_c:
                    var launcher_c = _resolve_flint_launcher_path()
                    var pack_bin = String("")
                    if launcher_c.byte_length() > 0:
                        pack_bin = parent_directory(parent_directory(launcher_c)) + "/build/flint-pack"
                    if pack_bin.byte_length() > 0 and file_size(pack_bin) > 0:
                        cargv.append(pack_bin)
                        cargv.append("--cook")
                        cargv.append(src_dir)
                        cargv.append(out_flpk)
                        cargv.append("--cache-dir")
                        cargv.append(c_dir)
                if len(cargv) > 0:
                    var req = McpAssetsAsyncJobSpec()
                    req.needed = True
                    req.pending_kind = MCP_PENDING_COOK
                    req.job_kind = JOB_KIND_COOK
                    req.title = String("assets.cook")
                    req.argv = cargv^
                    req.cwd = workspace_root
                    req.rel_out = raw_out_flpk
                    req.abs_out = out_flpk
                    req.extra_json = String("")
                    return (True, False, String(""), req^)
            var rep = cook_workspace(src_dir, out_flpk, pool, cache_dir=c_dir, force_recook=force_c)
            if rep.ok:
                _ = assets.mount_flpk(out_flpk)
            cook_json = _cook_report_json(rep)

        return (
            True,
            False,
            '{"ok":true,"mounted_archives":' + String(len(assets.mounts))
            + ',"live_meshes":' + String(assets.meshes.live_count)
            + ',"live_textures":' + String(assets.textures.live_count)
            + ',"resident_bytes":' + String(assets.total_resident_bytes())
            + ',"hot_reloads":' + String(assets.hot_reloads_applied)
            + ',"cook_report":' + cook_json + "}",
            no_async^,
        )

    # 2. asset.import
    if tool_name == "asset.import":
        var raw_src = _first_str_arg(doc, args_node, "source_path", "src_path", "path")
        var raw_dst = _first_str_arg(doc, args_node, "dest_path", "rel_path", "target_path")
        if raw_src.byte_length() == 0:
            return (True, True, '{"ok":false,"error":"source_path or path is required"}', no_async^)
        if _has_forbidden_path_bytes(raw_src):
            return (True, True, '{"ok":false,"error":"forbidden byte in source path"}', no_async^)
        try:
            _ = _split_and_reject_dotdot(raw_src)
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected source_path: " + String(e)) + "}", no_async^)

        if raw_dst.byte_length() == 0:
            if raw_src.startswith("/"):
                return (True, True, '{"ok":false,"error":"dest_path is required when importing from absolute source_path"}', no_async^)
            raw_dst = raw_src

        var abs_dst: String
        var rel_dst: String
        try:
            var san_dst = _sanitize_workspace_rel_and_abs(workspace_root, raw_dst, allow_root_dir=False)
            abs_dst = san_dst[0]
            rel_dst = san_dst[1]
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected dest_path: " + String(e)) + "}", no_async^)

        var lower_dst = FlintStudioState._ascii_lower(rel_dst)
        if not _is_supported_asset_ext(lower_dst):
            return (True, True, '{"ok":false,"error":' + json_quote("invalid destination asset extension: " + rel_dst) + "}", no_async^)

        var abs_src: String
        var src_root = workspace_root
        if raw_src.startswith("/"):
            if _is_forbidden_abs_src(raw_src):
                return (True, True, '{"ok":false,"error":"forbidden system source path rejected"}', no_async^)
            abs_src = _normalize_abs_lexical(raw_src)
            if _is_forbidden_abs_src(abs_src) or _abs_path_has_hidden_segment(abs_src):
                return (True, True, '{"ok":false,"error":"forbidden system source path rejected"}', no_async^)
            var lower_src = FlintStudioState._ascii_lower(abs_src)
            if not _is_supported_asset_ext(lower_src):
                return (True, True, '{"ok":false,"error":"invalid source asset extension"}', no_async^)
            var ws_abs = workspace_root
            try:
                ws_abs = _resolve_workspace_root(workspace_root)[0]
            except:
                pass
            var found_root = abs_src.startswith(_strip_trailing_slashes(ws_abs) + "/")
            if found_root:
                src_root = ws_abs
            else:
                for di in range(len(import_allow_dirs)):
                    ref ad = import_allow_dirs[di]
                    if abs_src.startswith(ad + "/") or ad == "/":
                        src_root = ad
                        found_root = True
                        break
            if not found_root:
                return (
                    True,
                    True,
                    '{"ok":false,"error":"source_path is outside the workspace and the import allow-list (FLINT_MCP_IMPORT_DIRS)"}',
                    no_async^,
                )
        else:
            try:
                var san_src = _sanitize_workspace_rel_and_abs(workspace_root, raw_src, allow_root_dir=False)
                abs_src = san_src[0]
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected source_path: " + String(e)) + "}", no_async^)

        var src_read = read_agent_file(src_root, abs_src if raw_src.startswith("/") else raw_src, MCP_MAX_IMPORT_BYTES)
        if src_read[0] == SAFE_FS_MISSING:
            return (True, True, '{"ok":false,"error":"source asset file not found"}', no_async^)
        if src_read[0] == SAFE_FS_NOT_REGULAR:
            return (True, True, '{"ok":false,"error":"source path must be a regular non-symlink file"}', no_async^)
        if src_read[0] == SAFE_FS_TOO_LARGE:
            return (True, True, '{"ok":false,"error":"source asset is too large to import"}', no_async^)
        if src_read[0] != SAFE_FS_OK:
            return (True, True, '{"ok":false,"error":' + json_quote("source_path rejected: " + src_read[2]) + "}", no_async^)
        var raw_data = src_read[1].copy()
        var vres = FlintStudioState._validate_asset_payload(lower_dst, raw_data)
        if not vres[0]:
            return (True, True, '{"ok":false,"error":' + json_quote("asset validation failed: " + vres[1]) + "}", no_async^)

        if abs_src != abs_dst:
            var dst_cp: ConfinedPath
            try:
                dst_cp = resolve_confined_path(workspace_root, rel_dst)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected dest_path: " + String(e)) + "}", no_async^)
            var wr = write_confined_durable_bytes(dst_cp, raw_data)
            if not wr[0]:
                return (True, True, '{"ok":false,"error":' + json_quote("failed to write imported asset: " + wr[1]) + "}", no_async^)

        if assets.loose_root.byte_length() == 0:
            assets.loose_root = workspace_root
        assets.index_loose_directory()
        _ = assets._hot_reload_path(rel_dst)
        var app_srv = studio.app.resources.get_ptr_mut[AssetServer]()
        if app_srv:
            if app_srv.value()[].loose_root.byte_length() == 0:
                app_srv.value()[].loose_root = workspace_root
            app_srv.value()[].index_loose_directory()
            _ = app_srv.value()[]._hot_reload_path(rel_dst)
        studio.asset_browser_scanned = False

        var kind = FlintStudioState._asset_kind_for_ext(lower_dst)
        var aref = AssetRef.from_path(rel_dst, kind)
        return (
            True,
            False,
            '{"ok":true,"rel_path":' + json_quote(rel_dst)
            + ',"path":' + json_quote(rel_dst)
            + ',"bytes":' + String(len(raw_data))
            + ',"asset_ref":' + aref.write_json() + "}",
            no_async^,
        )

    # 3. asset.list
    if tool_name == "asset.list":
        var raw_dir = doc.text(doc.object_get(args_node, "dir"), "assets")
        if raw_dir.byte_length() == 0:
            raw_dir = "assets"
        var abs_dir: String
        var rel_dir: String
        try:
            var san_dir = _sanitize_workspace_rel_and_abs(workspace_root, raw_dir, allow_root_dir=True)
            abs_dir = san_dir[0]
            rel_dir = san_dir[1]
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected dir: " + String(e)) + "}", no_async^)

        if not is_directory(abs_dir, follow_symlinks=False):
            return (True, False, '{"ok":true,"count":0,"assets":[]}', no_async^)

        var found_rels = List[String]()
        var dir_stack = List[String]()
        var rel_stack = List[String]()
        var depth_stack = List[Int]()
        dir_stack.append(abs_dir)
        rel_stack.append(rel_dir)
        depth_stack.append(0)
        while len(dir_stack) > 0:
            var cur_d = dir_stack.pop()
            var cur_r = rel_stack.pop()
            var cur_depth = depth_stack.pop()
            var names = list_directory(cur_d)
            for nm in names:
                if (
                    nm == "."
                    or nm == ".."
                    or nm == ".git"
                    or nm == "build"
                    or nm == ".pixi"
                    or nm == "__pycache__"
                    or nm == ".agents"
                    or nm == "scenes"
                    or nm == "flint.toml"
                    or nm.endswith(".flmeta")
                ):
                    continue
                var full = cur_d + "/" + nm
                if is_symlink(full):
                    continue
                var rpath = (cur_r + "/" + nm) if cur_r.byte_length() > 0 else nm
                if is_directory(full, follow_symlinks=False):
                    if cur_depth < 16:
                        dir_stack.append(full)
                        rel_stack.append(rpath)
                        depth_stack.append(cur_depth + 1)
                else:
                    var low_nm = FlintStudioState._ascii_lower(nm)
                    if (
                        _is_supported_asset_ext(low_nm)
                        and not low_nm.endswith(".flscn")
                        and not low_nm.endswith(".flscnb")
                        and not low_nm.endswith(".flscene")
                    ):
                        found_rels.append(rpath)

        for i in range(1, len(found_rels)):
            var k = found_rels[i]
            var j = i - 1
            while j >= 0 and found_rels[j] > k:
                found_rels[j + 1] = found_rels[j]
                j -= 1
            found_rels[j + 1] = k

        var arr_json = String("[")
        for i in range(len(found_rels)):
            if i > 0:
                arr_json += ","
            var rp = found_rels[i]
            var sz = file_size(workspace_root + "/" + rp)
            arr_json += (
                '{"rel_path":' + json_quote(rp)
                + ',"path":' + json_quote(rp)
                + ',"bytes":' + String(max(0, sz)) + "}"
            )
        arr_json += "]"
        return (
            True,
            False,
            '{"ok":true,"count":' + String(len(found_rels))
            + ',"assets":' + arr_json + "}",
            no_async^,
        )

    # 4. prefab.spawn
    if tool_name == "prefab.spawn":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"prefab.spawn requires PIE to be stopped (PIE is active)"}', no_async^)
        var raw_pf = _first_str_arg(doc, args_node, "prefab_path", "path", "asset_path")
        if raw_pf.byte_length() == 0:
            return (True, True, '{"ok":false,"error":"prefab_path string is required"}', no_async^)
        var p_node = doc.object_get(args_node, "position")
        var r_node = doc.object_get(args_node, "rotation")
        var s_node = doc.object_get(args_node, "scale")
        var p_res = _parse_vec3_arg(doc, p_node, Vec3(0.0, 0.0, 0.0))
        var r_res = _parse_quat_arg(doc, r_node, Quat(0.0, 0.0, 0.0, 1.0))
        var s_res = _parse_vec3_arg(doc, s_node, Vec3(1.0, 1.0, 1.0))
        if not (p_res[0] and r_res[0] and s_res[0]):
            return (True, True, '{"ok":false,"error":"invalid transform argument in prefab.spawn"}', no_async^)

        var abs_pf: String
        var rel_pf: String
        try:
            var san_pf = _sanitize_workspace_rel_and_abs(workspace_root, raw_pf, allow_root_dir=False)
            abs_pf = san_pf[0]
            rel_pf = san_pf[1]
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected prefab_path: " + String(e)) + "}", no_async^)

        var ls = _lstat_mode_uid(abs_pf)
        if not ls[0] or (ls[1] & _S_IFMT) != UInt32(0o100000):
            return (True, True, '{"ok":false,"error":"prefab file not found"}', no_async^)
        var raw_bytes = read_bytes(abs_pf)
        if len(raw_bytes) == 0:
            return (True, True, '{"ok":false,"error":"empty prefab file"}', no_async^)
        var pf: Prefab
        try:
            pf = load_flprefab_bytes(raw_bytes)
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("invalid .flprefab payload: " + String(e)) + "}", no_async^)
        if len(pf.nodes) == 0:
            return (True, True, '{"ok":false,"error":"prefab contains zero nodes"}', no_async^)

        var before_blob = studio._capture_world_blob()
        var prev_ids = studio.selected_entity_ids.copy()
        var prev_primary = studio.selected_entity_id
        var prev_anchor = studio.selection_anchor_id
        var spawned: List[Entity]
        try:
            spawned = pf.instantiate(studio.app.world, studio.registry)
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("prefab instantiate failed: " + String(e)) + "}", no_async^)
        if len(spawned) == 0:
            return (True, True, '{"ok":false,"error":"prefab instantiated zero entities"}', no_async^)

        var pf_ref = AssetRef.from_path(rel_pf, ASSET_KIND_RAW)
        var aff = List[Int]()
        var eids_json = String("[")
        for si in range(len(spawned)):
            var se = spawned[si]
            var seid = Int(se.index)
            aff.append(seid)
            if si > 0:
                eids_json += ","
            eids_json += String(seid)
            var nname = pf.nodes[si].name if si < len(pf.nodes) else (pf.name + "_" + String(si))
            if not studio.app.world.has[StudioEntityMetaComponent](se):
                _ = studio.app.world.insert[StudioEntityMetaComponent](se, StudioEntityMetaComponent(name=nname))
            if not studio.app.world.has[StudioStyleComponent](se):
                _ = studio.app.world.insert[StudioStyleComponent](se, StudioStyleComponent())
            if si < len(pf.nodes) and pf.nodes[si].parent_slot < 0:
                var lt_opt = studio.app.world.get_ptr_mut[LocalTransform](se)
                if lt_opt:
                    if p_node >= 0:
                        lt_opt.value()[unsafe_offset=0].translation = p_res[1]
                    if r_node >= 0:
                        lt_opt.value()[unsafe_offset=0].rotation = r_res[1]
                    if s_node >= 0:
                        lt_opt.value()[unsafe_offset=0].scale = s_res[1]
                else:
                    _ = studio.app.world.insert[LocalTransform](se, LocalTransform(p_res[1], r_res[1], s_res[1]))
            var lt_cur = studio.app.world.get[LocalTransform](se) if studio.app.world.has[LocalTransform](se) else LocalTransform()
            var gt_cur = GlobalTransform.from_local(lt_cur)
            if not studio.app.world.has[GlobalTransform](se):
                _ = studio.app.world.insert[GlobalTransform](se, gt_cur.copy())
            if not studio.app.world.has[PrevGlobalTransform](se):
                _ = studio.app.world.insert[PrevGlobalTransform](se, PrevGlobalTransform(gt_cur^))
            if si == 0:
                var pf_cur = studio.app.world.get_ptr_mut[PrefabInstanceComponent](se)
                if pf_cur:
                    pf_cur.value()[unsafe_offset=0].prefab_ref = pf_ref.copy()
                else:
                    _ = studio.app.world.insert[PrefabInstanceComponent](se, PrefabInstanceComponent(pf.name, pf_ref.copy(), 0))
        eids_json += "]"

        var root_eid = Int(spawned[0].index)
        studio._sync_ecs_and_physics()
        studio._record_world_tx(
            TX_SPAWN_ENTITY, root_eid, aff^, before_blob^, prev_ids, prev_primary, prev_anchor, "MCP Spawn Prefab " + pf.name
        )
        return (
            True,
            False,
            '{"ok":true,"entity_id":' + String(root_eid)
            + ',"entity_ids":' + eids_json
            + ',"name":' + json_quote(pf.name)
            + ',"prefab_path":' + json_quote(rel_pf)
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            no_async^,
        )

    # 5. project.package
    if tool_name == "project.package":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"project.package requires PIE to be stopped (PIE is active)"}', no_async^)
        if args_node >= 0 and doc.nodes[args_node].kind != 5:
            return (True, True, '{"ok":false,"error":"arguments must be a JSON object"}', no_async^)

        var raw_out = String("dist/package")
        var out_node = doc.object_get(args_node, "output_dir") if args_node >= 0 else -1
        if out_node < 0 and args_node >= 0:
            out_node = doc.object_get(args_node, "out_dir")
        if out_node >= 0:
            if doc.nodes[out_node].kind != 3:
                return (True, True, '{"ok":false,"error":"output_dir must be a string"}', no_async^)
            raw_out = doc.text(out_node, "")
            if raw_out.byte_length() == 0:
                return (True, True, '{"ok":false,"error":"output_dir must be non-empty"}', no_async^)

        var abs_out: String
        var rel_out: String
        try:
            var san = _sanitize_workspace_rel_and_abs(workspace_root, raw_out, allow_root_dir=False)
            abs_out = san[0]
            rel_out = san[1]
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected output_dir: " + String(e)) + "}", no_async^)

        var ls = _lstat_mode_uid(abs_out)
        if ls[0] and (ls[1] & _S_IFMT) != _S_IFDIR:
            return (True, True, '{"ok":false,"error":"output_dir exists and is not a directory"}', no_async^)

        var profile = String("")
        var prof_node = doc.object_get(args_node, "profile") if args_node >= 0 else -1
        if prof_node >= 0:
            if doc.nodes[prof_node].kind != 3:
                return (True, True, '{"ok":false,"error":"profile must be a string"}', no_async^)
            profile = doc.text(prof_node, "")
            if profile.byte_length() > 0 and not FlintStudioState._is_valid_profile_name(profile):
                return (True, True, '{"ok":false,"error":"invalid profile name"}', no_async^)

        var loose_assets = False
        var loose_node = doc.object_get(args_node, "loose_assets") if args_node >= 0 else -1
        if loose_node >= 0:
            if doc.nodes[loose_node].kind != 1:
                return (True, True, '{"ok":false,"error":"loose_assets must be a boolean"}', no_async^)
            loose_assets = doc.boolean(loose_node, False)

        var target = String("")
        var tgt_node = doc.object_get(args_node, "target") if args_node >= 0 else -1
        if tgt_node >= 0:
            if doc.nodes[tgt_node].kind != 3:
                return (True, True, '{"ok":false,"error":"target must be a string"}', no_async^)
            target = doc.text(tgt_node, "")
            if target.byte_length() > 0:
                if profile.byte_length() > 0:
                    return (True, True, '{"ok":false,"error":"cannot specify both profile and target"}', no_async^)
                if _has_forbidden_path_bytes(target) or target.startswith("-") or target.startswith("/") or target.find("..").or_else(-1) >= 0:
                    return (True, True, '{"ok":false,"error":"invalid target"}', no_async^)
                var is_shorthand = (
                    target == "spark"
                    or target == "world"
                    or target == "studio"
                    or target == "cycles"
                    or target == "kms"
                    or target == "kms3d"
                )
                if not is_shorthand:
                    try:
                        _ = _sanitize_workspace_rel_and_abs(workspace_root, target, allow_root_dir=False)
                    except e:
                        return (True, True, '{"ok":false,"error":' + json_quote("invalid target: " + String(e)) + "}", no_async^)

        var extra = (
            ',"profile":' + json_quote(profile)
            + ',"loose_assets":' + ("true" if loose_assets else "false")
        )
        if active_client_key != 0:
            var proj = studio.project_root if studio.project_root.byte_length() > 0 else env_value("FLINT_STUDIO_PROJECT")
            while proj.byte_length() > 1 and proj.endswith("/"):
                var proj_trim = String(proj[byte = 0 : proj.byte_length() - 1])
                proj = proj_trim^
            if proj.byte_length() == 0 or not is_directory(proj):
                return (True, True, '{"ok":false,"error":"no valid project_root is open"}', no_async^)
            if target.byte_length() == 0 and file_size(proj + "/flint.toml") < 0:
                return (True, True, '{"ok":false,"error":' + json_quote("project flint.toml not found in " + proj) + "}", no_async^)
            var launcher = _resolve_flint_launcher_path()
            if launcher.byte_length() == 0:
                return (True, True, '{"ok":false,"error":"could not locate tools/flint.sh launcher"}', no_async^)
            var pargv = List[String]()
            pargv.append("/bin/bash")
            pargv.append(launcher)
            pargv.append("package")
            pargv.append("--out")
            pargv.append(abs_out)
            if profile.byte_length() > 0:
                pargv.append("--profile")
                pargv.append(profile)
            if loose_assets:
                pargv.append("--loose-assets")
            if target.byte_length() > 0:
                pargv.append("--target")
                pargv.append(target)
            var req = McpAssetsAsyncJobSpec()
            req.needed = True
            req.pending_kind = MCP_PENDING_PACKAGE
            req.job_kind = JOB_KIND_TASK
            req.title = String("project.package")
            req.argv = pargv^
            req.cwd = proj
            req.rel_out = rel_out
            req.abs_out = abs_out
            req.extra_json = extra
            return (True, False, String(""), req^)

        var res = studio.package_project(
            output_dir=abs_out,
            profile=profile,
            loose_assets=loose_assets,
            target=target,
        )
        if not res[0]:
            return (True, True, '{"ok":false,"error":' + json_quote(res[1]) + "}", no_async^)
        return (True, False, mcp_package_result_json(studio, abs_out, rel_out, extra), no_async^)

    return (False, False, "", no_async^)
