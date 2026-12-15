"""Flint Studio MCP v2 Art, Rendering, Lighting, Material, Shader & Procedural Domain Handlers
(`flint.studio.mcp_art`).

Extracted out of `studio_mcp_handlers.mojo` to isolate viewport capture, multiview SoM diagnostics,
NPR/post-FX/atmosphere/mood controls, material/light/camera authoring, turntable GIF capture,
live shader hot-swap, and procedural primitive/forge mesh generation.
"""
from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin, sqrt, tan
from std.utils import StaticTuple
from flint.anim.mocap_types import MbQuat, MbVec3, MbXform
from flint.anim.neural_motion import (
    NEURAL_CONTEXT_FRAMES,
    NEURAL_SAMPLE_RATE,
    NeuralInbetweenComponent,
)
from flint.assets.asset_ref import AssetRef
from flint.assets.flmat import load_flmat_bytes
from flint.assets.flpk_v3 import ASSET_KIND_MESH
from flint.assets.glb_native import load_native_glb, parse_native_glb
from flint.assets.glb_writer import encode_native_glb
from flint.assets.image import decode_png, encode_png, srgb_u8_to_linear, write_png
from flint.assets.jpeg import decode_image_auto
from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote, json_text
from flint.devtools.safe_fs import SAFE_FS_OK, read_agent_file
from flint.ml.diff_material import MaterialFitConfig, fit_material_from_rgb, rasterize_uv_atlas_mask
from flint.ml.neural_motion_bridge import (
    MotionBricksBridgeResource,
    MotionBricksWorker,
    make_default_soma_skeleton,
)
from flint.procedural.biome_scatter import (
    BiomeExclusionZone,
    BiomeLayerRule,
    BiomeScatterGraph,
)
from flint.procedural.model_assembly import (
    ModelAssembly,
    ModelPartCache,
    evaluate_assembly_cached,
    evaluate_model_source,
    is_model_assembly,
)
from flint.procedural.model_edit import read_model_declaration
from flint.procedural.model_recipe import parse_model_recipe
from flint.procedural.sdf import SdfDcConfig, SdfGraph, contour_sdf
from flint.render.model_review import (
    render_model_contact_sheet,
    render_model_material_preview,
)
from flint.studio.agent_memory import AgentMemoryStore
from flint.studio.mcp_studio2 import _ensure_memory_store
from flint.studio.model_source import StudioModelSource
from flint.studio.revision_artifacts import (
    publish_revision_artifact,
    revision_digest,
)
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.assets.server import AssetServer
from flint.core.build_info import build_stamp
from flint.core.detmath import det_asin, det_atan2, det_cos, det_sin
from flint.core.math import Quat, Vec3
from flint.core.memory import W_CPU_LIVE, W_VRAM_LIVE, mem_total
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, PrevGlobalTransform
from flint.studio.studio_app import (
    COLLIDER_BOX,
    COLLIDER_NONE,
    StudioEntityMetaComponent,
)
from flint.studio.studio_undo import TX_PATCH_ENTITY, TX_SPAWN_ENTITY
from flint.devtools.mcp_transport import (
    MAX_MCP_INLINE_IMAGE_BYTES,
    MCP_MAX_CAPTURE_DIM,
    _S_IFMT,
    _first_str_arg,
    _fmt_json_f64,
    _fmt_vec3_json,
    _lstat_mode_uid,
    _parse_finite_f32_arg,
    _parse_quat_arg,
    _parse_strict_json_int,
    _parse_vec3_arg,
    _sanitize_workspace_path,
    _sanitize_workspace_rel_and_abs,
    sanitize_output_path,
)
from flint.platform.amdgpu import GpuBuffer
from flint.platform.os import file_size, get_time, make_dirs, parent_directory, read_bytes, write_bytes
from flint.render.nbv_planner import certify_asset
from flint.render.sketch_effects import FlookLookdevProfile
from flint.render.unrender_fit import (
    ClosedLoopSceneParams,
    merge_native_model_meshes,
    optimize_unrender_closed_loop,
    prepare_unrender_reference_hdr_mask_from_argb,
    render_closed_loop_hdr,
    seed_closed_loop_params_from_image,
)
from flint.studio.flook_drawer import FlookDrawerState
from flint.studio.picking import VISBUF_MESHLET_MASK, decode_visbuffer_pick, encode_visbuffer_words
from flint.studio.mcp_ecs import _project_aabb_screen, _project_point_cam, _resolve_entity_ref
from flint.platform.vulkan import (
    ACCESS_HOST_READ,
    ACCESS_SHADER_READ,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    LAYOUT_SHADER_READ_ONLY,
    LAYOUT_TRANSFER_SRC,
    PIPELINE_COMPUTE,
    PIPELINE_HOST,
    PIPELINE_TRANSFER,
    get32,
)
from flint.procedural.shapes import (
    box as proc_box,
    capsule as proc_capsule,
    cone as proc_cone,
    cylinder as proc_cylinder,
    disc as proc_disc,
    grid as proc_grid,
    icosahedron as proc_icosahedron,
    merge as proc_merge,
    sphere as proc_sphere,
    torus as proc_torus,
    torus_knot as proc_torus_knot,
)
from flint.procedural.textures import (
    TexCanvas,
    bake_pbr_maps,
    mat_clay,
    mat_clearcoat,
    mat_emissive,
    mat_glass,
    mat_iridescent,
    mat_pbr,
    mat_subsurface,
    mat_toon,
)
from flint.procedural.weathering import WeatheringConfig, bake_weathering_masks
from flint.render.aaa_npr_vfx import AaaImpactFrameParams, AaaShockwaveRing
from flint.render.aaa_post_tsr import CubeLut3D, make_lut3d_preset, parse_cube_lut_3d
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.flip import flip_error_map, flip_heat_image, flip_mean
from flint.render.material_graph import MaterialAsset
from flint.render.plugin import (
    EnvironmentComponent,
    MaterialOverrideComponent,
    MeshRendererComponent,
    PointLightComponent,
    SpotLightComponent,
)
from flint.render.render_world import ScalableRenderer
from flint.render.shader_dsl import SHADER_PARAM_KIND_FLOAT, ShaderDsl, select_f
from flint.render.simd_canvas import Camera3D, SimdCanvas, pack_argb
from flint.render.sketch_effects import (
    STYLIZED_FX_CREASE_INK,
    STYLIZED_FX_CROSS_HATCH,
    STYLIZED_FX_HALFTONE,
    STYLIZED_FX_KUWAHARA,
    STYLIZED_FX_LUT3D,
    StylizedLookdevConfig,
)
from flint.render.stage_material import STAGE_MAT_CEL, STAGE_MAT_GLASS, STAGE_MAT_PBR, StageMaterial
from flint.render.surface_shader import (
    SURFACE_SHADING_PBR_MULTILOBE,
    SURFACE_SHADING_PBR_STANDARD,
    SURFACE_SHADING_UNLIT,
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)
from flint.sketch.stage_capture import TurntableConfig, compute_turntable_eye, write_animated_gif
from flint.studio.graph_inspector_panel import GraphInspectorState
from flint.studio.picking import (
    VISBUF_INST_HIGH_MASK,
    VisBufferGpuPicker,
)
from flint.studio.studio_app import (
    PIE_STOPPED,
    SHADING_NPR_CEL,
    SHADING_PBR,
    SHADING_STYLIZED_VFX,
    TX_BATCH_EDIT,
    EditorTransaction,
    FlintStudioState,
    StudioArtEnvState,
    StudioCachedProcMaterial,
    StudioStyleComponent,
    bake_procedural_to_glb,
    generate_procedural_forge_model,
)


def _attach_png_into(mut inline_png_out: List[UInt8], png_bytes: List[UInt8]) -> Bool:
    if len(png_bytes) == 0 or len(png_bytes) > MAX_MCP_INLINE_IMAGE_BYTES:
        return False
    inline_png_out = png_bytes.copy()
    return True


def _art_first_arg_node(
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


def _art_first_str_arg5(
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


def _art_parse_size_or_vec3(doc: JsonDocument, node: Int, fallback: Vec3) -> Tuple[Bool, Vec3]:
    if node < 0 or node >= len(doc.nodes):
        return (True, fallback)
    if doc.nodes[node].kind == 2:
        var s = Float32(doc.nodes[node].number)
        if not isfinite(s) or s <= Float32(0.0):
            return (False, fallback)
        return (True, Vec3(s, s, s))
    var vr = _parse_vec3_arg(doc, node, fallback)
    if not vr[0]:
        return (False, fallback)
    if vr[1].x <= Float32(0.0) or vr[1].y <= Float32(0.0) or vr[1].z <= Float32(0.0):
        return (False, fallback)
    return vr


def _art_color_vec3_to_argb(c: Vec3) -> UInt32:
    return pack_argb(_clamp_color_u8(c.x), _clamp_color_u8(c.y), _clamp_color_u8(c.z), 255)


def _art_record_art_tx(
    mut studio: FlintStudioState,
    primary_id: Int,
    var affected: List[Int],
    var before_blob: List[UInt8],
    prev_ids: List[Int],
    prev_primary: Int,
    prev_anchor: Int,
    prev_cam_pos: Vec3,
    prev_cam_target: Vec3,
    prev_fov: Float32,
    var prev_env: StudioArtEnvState,
    label: String,
):
    studio._ensure_editor_ids()
    if studio._suppress_undo_record or studio.pie.mode != PIE_STOPPED:
        return
    var after_blob = studio._capture_world_blob()
    if len(before_blob) == 0 or len(after_blob) == 0:
        return
    var tx = EditorTransaction(TX_BATCH_EDIT, primary_id, label)
    tx.affected_ids = affected^
    tx.before_world_blob = before_blob^
    tx.after_world_blob = after_blob^
    tx.prev_selected_id = prev_primary
    tx.next_selected_id = studio.selected_entity_id
    tx.prev_selected_ids = prev_ids.copy()
    tx.next_selected_ids = studio.selected_entity_ids.copy()
    tx.prev_anchor_id = prev_anchor
    tx.next_anchor_id = studio.selection_anchor_id
    tx.changes_art_view = True
    tx.prev_cam_pos = prev_cam_pos
    tx.prev_cam_target = prev_cam_target
    tx.prev_fov_y_deg = prev_fov
    tx.next_cam_pos = studio.cam_pos
    tx.next_cam_target = studio.cam_target
    tx.next_fov_y_deg = studio.fov_y_deg
    tx.prev_art_env = prev_env^
    tx.next_art_env = studio.art_env.copy()
    studio._push_undo(tx^)
    studio.redo_stack.clear()
    studio.mark_dirty(True)


def _shading_mode_to_string(mode: Int) -> String:
    if mode == SHADING_NPR_CEL:
        return "npr_cel"
    if mode == SHADING_STYLIZED_VFX:
        return "stylized_vfx"
    return "pbr"


def _shading_mode_from_string(s: String) -> Tuple[Bool, Int]:
    if s == "pbr":
        return (True, SHADING_PBR)
    if s == "npr_cel" or s == "cel":
        return (True, SHADING_NPR_CEL)
    if s == "stylized_vfx" or s == "vfx":
        return (True, SHADING_STYLIZED_VFX)
    return (False, SHADING_PBR)



# ============================================================================
# 3. Deterministic Software Viewport Preview Fallback (for Headless CPU Capture)
# ============================================================================

@always_inline
def _clamp_color_u8(v: Float32) -> Int:
    if not isfinite(v) or v <= Float32(0.0):
        return 0
    if v >= Float32(1.0):
        return 255
    return max(0, min(255, Int(v * Float32(255.0))))


def _render_studio_software_preview(studio: FlintStudioState, width: Int, height: Int) -> SimdCanvas:
    var w = max(64, min(2048, width))
    var h = max(64, min(2048, height))
    var canvas = SimdCanvas(w, h)
    canvas.clear_gradient_simd(0x111B2B, 0x24364F)

    var cam = Camera3D(
        screen_w=w,
        screen_h=h,
        eye=studio.cam_pos,
        target=studio.cam_pos + studio.cam_fwd * Float32(10.0),
        fov_deg=studio.fov_y_deg,
    )

    # Ground reference grid
    for g in range(-8, 9):
        var gf = Float32(g) * Float32(1.5)
        var col = UInt32(0xFF394E6A) if g == 0 else UInt32(0xFF28384E)
        canvas.draw_line_3d(cam, Vec3(gf, studio.ground_plane_y, -12.0), Vec3(gf, studio.ground_plane_y, 12.0), col, 1)
        canvas.draw_line_3d(cam, Vec3(-12.0, studio.ground_plane_y, gf), Vec3(12.0, studio.ground_plane_y, gf), col, 1)

    # Render oriented 3D bounding boxes for all live visible entities
    var corners = [
        Vec3(-1, -1, -1), Vec3(1, -1, -1), Vec3(1, 1, -1), Vec3(-1, 1, -1),
        Vec3(-1, -1, 1), Vec3(1, -1, 1), Vec3(1, 1, 1), Vec3(-1, 1, 1),
    ]
    var tris = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5), (0, 4, 7), (0, 7, 3),
    ]
    for i in range(len(studio.entities)):
        ref ent = studio.entities[i]
        if not ent.alive or not ent.visible:
            continue
        var he = Vec3(
            max(Float32(0.15), ent.collider_half_extents.x * ent.scale.x),
            max(Float32(0.15), ent.collider_half_extents.y * ent.scale.y),
            max(Float32(0.15), ent.collider_half_extents.z * ent.scale.z),
        )
        var wc = List[Vec3](capacity=8)
        for ci in range(8):
            var lc = Vec3(corners[ci].x * he.x, corners[ci].y * he.y, corners[ci].z * he.z)
            wc.append(ent.translation + ent.rotation.rotate(lc))
        var col = pack_argb(
            _clamp_color_u8(ent.base_color.x),
            _clamp_color_u8(ent.base_color.y),
            _clamp_color_u8(ent.base_color.z),
        )
        for ti in range(12):
            var t = tris[ti]
            canvas.draw_tri_3d_lit(cam, wc[t[0]], wc[t[1]], wc[t[2]], col)

    # Draw 3D gizmo axes on selected entity
    if studio.selected_entity_id >= 0 and studio.selected_entity_id < len(studio.entities) and studio.entities[studio.selected_entity_id].alive:
        var p = studio.entities[studio.selected_entity_id].translation
        canvas.draw_line_3d(cam, p, p + Vec3(1.5, 0.0, 0.0), 0xFFE84848, 2)
        canvas.draw_line_3d(cam, p, p + Vec3(0.0, 1.5, 0.0), 0xFF3DDC68, 2)
        canvas.draw_line_3d(cam, p, p + Vec3(0.0, 0.0, 1.5), 0xFF428BF5, 2)

    return canvas^


# ============================================================================
# 3b. Closed-Loop AI Helpers: World AABBs, Frustum, Set-of-Mark & Telemetry
# ============================================================================

def _entity_local_bounds(studio: FlintStudioState, eid: Int) -> Tuple[Vec3, Vec3]:
    """Returns exact `(local_min, local_max)` from mesh vertex bounds when present, else collider extents."""
    ref ent = studio.entities[eid]
    var he = Vec3(
        max(Float32(0.05), abs(ent.collider_half_extents.x)),
        max(Float32(0.05), abs(ent.collider_half_extents.y)),
        max(Float32(0.05), abs(ent.collider_half_extents.z)),
    )
    var rend_opt = studio.app.resources.get_ptr[ScalableRenderer]()
    if rend_opt and ent.mesh_id >= 0 and ent.mesh_id < len(rend_opt.value()[unsafe_offset=0].cpu_meshes):
        ref cm = rend_opt.value()[unsafe_offset=0].cpu_meshes[ent.mesh_id]
        var vc = cm.vertex_count()
        if vc > 0 and len(cm.positions) >= vc * 3:
            var lo = Vec3(cm.positions[0], cm.positions[1], cm.positions[2])
            var hi = lo
            var all_fin = isfinite(lo.x) and isfinite(lo.y) and isfinite(lo.z)
            if all_fin:
                for vi in range(1, vc):
                    var px = cm.positions[vi * 3 + 0]
                    var py = cm.positions[vi * 3 + 1]
                    var pz = cm.positions[vi * 3 + 2]
                    if not (isfinite(px) and isfinite(py) and isfinite(pz)):
                        all_fin = False
                        break
                    if px < lo.x: lo.x = px
                    if px > hi.x: hi.x = px
                    if py < lo.y: lo.y = py
                    if py > hi.y: hi.y = py
                    if pz < lo.z: lo.z = pz
                    if pz > hi.z: hi.z = pz
                if all_fin and (hi.x - lo.x > Float32(1.0e-4) or hi.y - lo.y > Float32(1.0e-4) or hi.z - lo.z > Float32(1.0e-4)):
                    return (lo, hi)
    return (-he, he)


def _entity_world_aabb(studio: FlintStudioState, eid: Int) -> Tuple[Vec3, Vec3, Vec3]:
    """Returns `(world_min, world_max, local_half_extents)` for entity `eid`."""
    ref ent = studio.entities[eid]
    var lb = _entity_local_bounds(studio, eid)
    var lmin = lb[0]
    var lmax = lb[1]
    var lhe = Vec3(
        max(Float32(0.05), (lmax.x - lmin.x) * Float32(0.5)),
        max(Float32(0.05), (lmax.y - lmin.y) * Float32(0.5)),
        max(Float32(0.05), (lmax.z - lmin.z) * Float32(0.5)),
    )
    var sx = ent.scale.x
    var sy = ent.scale.y
    var sz = ent.scale.z
    var xs = [lmin.x * sx, lmax.x * sx]
    var ys = [lmin.y * sy, lmax.y * sy]
    var zs = [lmin.z * sz, lmax.z * sz]
    var first = True
    var wmin = ent.translation
    var wmax = ent.translation
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                var wp = ent.translation + ent.rotation.rotate(Vec3(xs[ix], ys[iy], zs[iz]))
                if first:
                    wmin = wp
                    wmax = wp
                    first = False
                else:
                    if wp.x < wmin.x: wmin.x = wp.x
                    if wp.y < wmin.y: wmin.y = wp.y
                    if wp.z < wmin.z: wmin.z = wp.z
                    if wp.x > wmax.x: wmax.x = wp.x
                    if wp.y > wmax.y: wmax.y = wp.y
                    if wp.z > wmax.z: wmax.z = wp.z
    return (wmin, wmax, lhe)


def _scene_world_bounds(studio: FlintStudioState, focus_eid: Int = -1) -> Tuple[Vec3, Vec3]:
    """Computes tight `(min, max)` bounds of `focus_eid` (if valid) or all live visible entities."""
    if focus_eid >= 0 and focus_eid < len(studio.entities) and studio.entities[focus_eid].alive:
        var ab = _entity_world_aabb(studio, focus_eid)
        return (ab[0], ab[1])
    var first = True
    var smin = Vec3(-1.0, 0.0, -1.0)
    var smax = Vec3(1.0, 2.0, 1.0)
    for i in range(len(studio.entities)):
        ref e = studio.entities[i]
        if not e.alive or not e.visible or not e.enabled:
            continue
        var ab = _entity_world_aabb(studio, i)
        if first:
            smin = ab[0]
            smax = ab[1]
            first = False
        else:
            smin = Vec3(min(smin.x, ab[0].x), min(smin.y, ab[0].y), min(smin.z, ab[0].z))
            smax = Vec3(max(smax.x, ab[1].x), max(smax.y, ab[1].y), max(smax.z, ab[1].z))
    return (smin, smax)


def _analyze_frame_telemetry(
    pixels: List[UInt32],
    width: Int,
    height: Int,
    hero_u: Float32,
    hero_v: Float32,
    has_hero: Bool,
) -> Tuple[Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64]:
    """Single-pass <2 ms visual telemetry:
    `(luma_p05, luma_p50, luma_p95, luma_mean, clipped_white_ratio, crushed_black_ratio,
      sat_mean, sat_spread, edge_contrast_ratio, hero_thirds_offset)`."""
    var n = min(len(pixels), max(0, width) * max(0, height))
    if n <= 0 or width <= 0 or height <= 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    var hist = Array[Int, 256](fill=0)
    var luma_sum = Float64(0.0)
    var sat_sum = Float64(0.0)
    var sat_sq_sum = Float64(0.0)
    var clipped_white = 0
    var crushed_black = 0
    var edge_sum = Float64(0.0)
    var edge_cnt = 0

    for y in range(height):
        var row = y * width
        for x in range(width):
            var p = pixels[row + x]
            var r = Int((p >> 16) & 0xFF)
            var g = Int((p >> 8) & 0xFF)
            var b = Int(p & 0xFF)
            var mx = max(r, max(g, b))
            var mn = min(r, min(g, b))
            if mx >= 252:
                clipped_white += 1
            if mx <= 5:
                crushed_black += 1
            # Rec. 709 integer-scaled luma in [0..255]
            var lum_i = (54 * r + 183 * g + 19 * b) >> 8
            hist[max(0, min(255, lum_i))] += 1
            luma_sum += Float64(lum_i) / 255.0
            var sat = Float64(mx - mn) / Float64(mx) if mx > 0 else 0.0
            sat_sum += sat
            sat_sq_sum += sat * sat
            if x + 1 < width and y + 1 < height and ((x & 1) == 0) and ((y & 1) == 0):
                var pr = pixels[row + x + 1]
                var pd = pixels[(y + 1) * width + x]
                var lr = (54 * Int((pr >> 16) & 0xFF) + 183 * Int((pr >> 8) & 0xFF) + 19 * Int(pr & 0xFF)) >> 8
                var ld = (54 * Int((pd >> 16) & 0xFF) + 183 * Int((pd >> 8) & 0xFF) + 19 * Int(pd & 0xFF)) >> 8
                edge_sum += Float64(abs(lum_i - lr) + abs(lum_i - ld)) / 510.0
                edge_cnt += 1

    var inv_n = 1.0 / Float64(n)
    var t05 = max(1, (n * 5) // 100)
    var t50 = max(1, (n * 50) // 100)
    var t95 = max(1, (n * 95) // 100)
    var acc = 0
    var p05 = 0.0
    var p50 = 0.0
    var p95 = 0.0
    var got05 = False
    var got50 = False
    for bi in range(256):
        acc += hist[bi]
        if not got05 and acc >= t05:
            p05 = Float64(bi) / 255.0
            got05 = True
        if not got50 and acc >= t50:
            p50 = Float64(bi) / 255.0
            got50 = True
        if acc >= t95:
            p95 = Float64(bi) / 255.0
            break

    var luma_mean = luma_sum * inv_n
    var sat_mean = sat_sum * inv_n
    var sat_var = max(0.0, sat_sq_sum * inv_n - sat_mean * sat_mean)
    var sat_spread = sqrt(sat_var)
    var edge_contrast = edge_sum / Float64(max(1, edge_cnt))
    var thirds_off = 0.0
    if has_hero and isfinite(hero_u) and isfinite(hero_v):
        var best_d = 10.0
        var tu = [1.0 / 3.0, 2.0 / 3.0]
        var tv = [1.0 / 3.0, 2.0 / 3.0]
        for iu in range(2):
            for iv in range(2):
                var du = Float64(hero_u) - tu[iu]
                var dv = Float64(hero_v) - tv[iv]
                best_d = min(best_d, sqrt(du * du + dv * dv))
        thirds_off = best_d

    return (
        p05,
        p50,
        p95,
        luma_mean,
        Float64(clipped_white) * inv_n,
        Float64(crushed_black) * inv_n,
        sat_mean,
        sat_spread,
        edge_contrast,
        thirds_off,
    )


def _blit_pixels_into_canvas(
    mut canvas: SimdCanvas,
    pixels: List[UInt32],
    src_w: Int,
    src_h: Int,
    dst_x: Int,
    dst_y: Int,
    dst_w: Int,
    dst_h: Int,
):
    """Blits `pixels` (`src_w x src_h`) into `canvas` at `(dst_x, dst_y, dst_w, dst_h)` with clean scaling."""
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0 or len(pixels) < src_w * src_h:
        return
    for dy in range(dst_h):
        var cy = dst_y + dy
        if cy < 0 or cy >= canvas.height:
            continue
        var sy = min(src_h - 1, (dy * src_h) // dst_h)
        var srow = sy * src_w
        var drow = cy * canvas.width
        for dx in range(dst_w):
            var cx = dst_x + dx
            if cx < 0 or cx >= canvas.width:
                continue
            var sx = min(src_w - 1, (dx * src_w) // dst_w)
            canvas.pixels[drow + cx] = pixels[srow + sx] | UInt32(0xFF000000)



struct _VisBufferTileReadback(Movable):
    """Per-view full-tile VisBuffer CPU readback buffer + hoisted fallback picker (zero per-entity GPU stalls)."""
    var rb_buf: GpuBuffer
    var cmd_idx: Int
    var width: Int
    var height: Int
    var valid: Bool
    var fallback_picker: VisBufferGpuPicker

    def __init__(out self):
        self.rb_buf = GpuBuffer()
        self.cmd_idx = -1
        self.width = 0
        self.height = 0
        self.valid = False
        self.fallback_picker = VisBufferGpuPicker()

    def capture_view(mut self, mut ren: FlintAaaVulkanRenderer) -> Bool:
        """Copies `ren.vis_img` (R32G32_UINT, 8B/px) once into host-visible `rb_buf` for O(1) SoM queries."""
        self.valid = False
        if (
            not ren.active
            or ren.vk.device == 0
            or ren.vis_img.image == 0
            or ren.render_w <= 0
            or ren.render_h <= 0
            or ren.vis_img.layout != LAYOUT_SHADER_READ_ONLY
        ):
            return False
        var need_bytes = ren.render_w * ren.render_h * 8
        if self.rb_buf.cpu_address == 0 or self.rb_buf.size < need_bytes:
            if self.rb_buf.vk_buffer != 0 or self.rb_buf.size > 0:
                ren.vk.destroy_buffer(self.rb_buf)
                self.rb_buf = GpuBuffer()
            self.rb_buf = ren.vk.create_buffer(need_bytes, local=False, cpu_reads=True)
            if self.rb_buf.cpu_address == 0:
                return False
        if self.cmd_idx < 0:
            var base = len(ren.vk.command_buffers)
            if not ren.vk.allocate_command_buffers(1):
                return False
            self.cmd_idx = base
        if not ren.vk.begin_commands(self.cmd_idx):
            return False
        ren.vk.transition_image(
            self.cmd_idx,
            ren.vis_img,
            LAYOUT_TRANSFER_SRC,
            PIPELINE_COMPUTE,
            ACCESS_SHADER_READ,
            PIPELINE_TRANSFER,
            ACCESS_TRANSFER_READ,
        )
        ren.vk.copy_image_to_buffer(self.cmd_idx, ren.vis_img, self.rb_buf, ren.render_w, ren.render_h, 0)
        ren.vk.transition_image(
            self.cmd_idx,
            ren.vis_img,
            LAYOUT_SHADER_READ_ONLY,
            PIPELINE_TRANSFER,
            ACCESS_TRANSFER_READ,
            PIPELINE_COMPUTE,
            ACCESS_SHADER_READ,
        )
        ren.vk.memory_barrier2(
            self.cmd_idx,
            PIPELINE_TRANSFER,
            Int(ACCESS_TRANSFER_WRITE),
            PIPELINE_HOST,
            Int(ACCESS_HOST_READ),
        )
        var fence: UInt64
        if ren.prev_submitted_fence != 0:
            fence = ren.vk.submit_with_wait(self.cmd_idx, ren.vk.timeline, ren.prev_submitted_fence, PIPELINE_TRANSFER)
        else:
            fence = ren.vk.submit(self.cmd_idx)
        if fence == 0:
            return False
        ren.prev_submitted_fence = fence
        _ = ren.vk.wait(fence)
        self.width = ren.render_w
        self.height = ren.render_h
        self.valid = True
        return True

    def sample_entity_id(self, su: Float32, sv: Float32, inst_to_ent: List[Int]) -> Tuple[Bool, Int]:
        """O(1) CPU VisBuffer hit lookup from the already-read-back tile."""
        if not self.valid or self.rb_buf.cpu_address == 0 or self.width <= 0 or self.height <= 0:
            return (False, -1)
        var rx = max(0, min(self.width - 1, Int(su * Float32(self.width))))
        var ry = max(0, min(self.height - 1, Int(sv * Float32(self.height))))
        var off = (ry * self.width + rx) * 8
        var w0 = get32(self.rb_buf.cpu_address + off)
        var w1 = get32(self.rb_buf.cpu_address + off + 4)
        var raw_ml = Int(w0 & VISBUF_MESHLET_MASK)
        if raw_ml == 0:
            return (False, -1)
        var inst_id = Int(w0 >> 22) | (Int((w1 >> 8) & VISBUF_INST_HIGH_MASK) << 10)
        var ent_id = inst_to_ent[inst_id] if (inst_id >= 0 and inst_id < len(inst_to_ent)) else inst_id
        return (True, ent_id)

    def shutdown(mut self, mut ren: FlintAaaVulkanRenderer):
        self.fallback_picker.shutdown(ren)
        if ren.vk.device != 0 and (self.rb_buf.vk_buffer != 0 or self.rb_buf.size > 0):
            ren.vk.destroy_buffer(self.rb_buf)
            self.rb_buf = GpuBuffer()
        self.valid = False
        self.cmd_idx = -1


def _entity_unoccluded_in_view(
    studio: FlintStudioState,
    eid: Int,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    fov_y_deg: Float32,
    tile_w: Int,
    tile_h: Int,
    su: Float32,
    sv: Float32,
    has_renderer: Bool,
    ren_ptr: Int,
    inst_to_ent: List[Int],
    mut vis_cache: _VisBufferTileReadback,
) -> Bool:
    """Checks entity visibility at `(su, sv)` using O(1) hoisted VisBuffer tile readback, or raycast fallback."""
    if su < Float32(0.0) or su > Float32(1.0) or sv < Float32(0.0) or sv > Float32(1.0):
        return False
    # Fast path: O(1) CPU lookup in the per-view VisBuffer tile readback (zero GPU stalls!)
    if vis_cache.valid:
        var samp = vis_cache.sample_entity_id(su, sv, inst_to_ent)
        if samp[0]:
            return samp[1] == eid
    # Fallback hoisted picker (never constructs/destroys per entity!)
    elif has_renderer and ren_ptr != 0:
        ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
        if ren.active and ren.vis_img.image != 0 and ren.depth_img.image != 0:
            var px = max(0, min(ren.output_w - 1, Int(su * Float32(ren.output_w))))
            var py = max(0, min(ren.output_h - 1, Int(sv * Float32(ren.output_h))))
            var pick = vis_cache.fallback_picker.pick_viewport(ren, px, py, inst_to_ent)
            if pick.hit:
                return pick.entity_id == eid
    # Software / headless VisBuffer-consistent visibility check via exact raycast from tile camera
    var aspect = Float32(max(1, tile_w)) / Float32(max(1, tile_h))
    var tan_y = max(Float32(0.05), tan(fov_y_deg * Float32(0.01745329252 * 0.5)))
    var tan_x = tan_y * aspect
    var ndc_x = su * Float32(2.0) - Float32(1.0)
    var ndc_y = Float32(1.0) - sv * Float32(2.0)
    var rdir = (cam_fwd + cam_right * (ndc_x * tan_x) + cam_up * (ndc_y * tan_y)).normalized()
    var hit = studio.raycast_scene(cam_pos, rdir, Float32(500.0))
    if hit.hit and hit.entity_id >= 0:
        if hit.entity_id == eid:
            # Verify 40-bit VisBuffer roundtrip encoding/decoding consistency (`picking.mojo`)
            var enc = encode_visbuffer_words(eid, 0, max(0, studio.entities[eid].material_id), 0)
            var d32 = Float32(0.15) / max(Float32(0.15), hit.distance)
            var dec = decode_visbuffer_pick(
                Int(su * Float32(tile_w)),
                Int(sv * Float32(tile_h)),
                enc[0],
                enc[1],
                d32,
                tile_w,
                tile_h,
                cam_pos,
                cam_fwd,
                cam_right,
                cam_up,
                fov_y_deg,
                Float32(0.15),
            )
            return dec.hit and dec.entity_id == eid
        return False
    return True


def _annotate_tile_som(
    mut canvas: SimdCanvas,
    ox: Int,
    oy: Int,
    tw: Int,
    th: Int,
    studio: FlintStudioState,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    fov_y_deg: Float32,
    draw_badges: Bool,
    has_renderer: Bool,
    ren_ptr: Int,
    mut vis_cache: _VisBufferTileReadback,
    mut som_json: String,
    mut som_count: Int,
    mut cov_json: String,
    mut cov_count: Int,
    mut warnings: List[String],
) -> Tuple[Bool, Float32, Float32]:
    """Draws Set-of-Mark `[editor_id]` badges for unoccluded entities and collects screen-coverage telemetry.
    Returns `(has_hero, hero_u, hero_v)` for rule-of-thirds framing telemetry."""
    var inst_to_ent = List[Int]()
    var inst_to_bits = List[UInt64]()
    if has_renderer and ren_ptr != 0:
        studio.fill_render_instance_entity_maps(inst_to_ent, inst_to_bits)
        ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
        _ = vis_cache.capture_view(ren)

    var placed_x = List[Int]()
    var placed_y = List[Int]()
    var has_hero = False
    var hero_u = Float32(0.5)
    var hero_v = Float32(0.5)
    var best_area = Float32(-1.0)

    for i in range(len(studio.entities)):
        ref e = studio.entities[i]
        if not e.alive or not e.visible or not e.enabled:
            continue
        var ab = _entity_world_aabb(studio, i)
        var pr = _project_aabb_screen(ab[0], ab[1], cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg, tw, th)
        var in_frustum = pr[0]
        var near_clipped = pr[1]
        var cu = pr[6]
        var cv = pr[7]
        var area_pct = pr[8]
        var ed_id = studio.editor_id_of(i)

        if not in_frustum:
            warnings.append("entity_out_of_frustum:" + e.name)
        if near_clipped:
            warnings.append("entity_near_clipped:" + e.name)

        var unoccluded = False
        if in_frustum:
            unoccluded = _entity_unoccluded_in_view(
                studio, i, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg, tw, th, cu, cv, has_renderer, ren_ptr, inst_to_ent, vis_cache
            )

        if cov_count > 0:
            cov_json += ","
        cov_json += (
            '{"entity_id":' + String(i)
            + ',"editor_id":' + String(ed_id)
            + ',"name":' + json_quote(e.name)
            + ',"in_frustum":' + ("true" if in_frustum else "false")
            + ',"near_clipped":' + ("true" if near_clipped else "false")
            + ',"unoccluded":' + ("true" if unoccluded else "false")
            + ',"screen_area_pct":' + _fmt_json_f64(Float64(area_pct))
            + ',"screen_bbox":[' + _fmt_json_f64(Float64(pr[2])) + "," + _fmt_json_f64(Float64(pr[3])) + ","
            + _fmt_json_f64(Float64(pr[4])) + "," + _fmt_json_f64(Float64(pr[5])) + "]}"
        )
        cov_count += 1

        if in_frustum and area_pct > best_area:
            best_area = area_pct
            has_hero = True
            hero_u = cu
            hero_v = cv

        if in_frustum and unoccluded:
            if som_count > 0:
                som_json += ","
            som_json += (
                '{"editor_id":' + String(ed_id)
                + ',"entity_id":' + String(i)
                + ',"name":' + json_quote(e.name)
                + ',"screen_u":' + _fmt_json_f64(Float64(cu))
                + ',"screen_v":' + _fmt_json_f64(Float64(cv))
                + ',"screen_area_pct":' + _fmt_json_f64(Float64(area_pct)) + "}"
            )
            som_count += 1
            if draw_badges:
                var badge = "[" + String(ed_id) + "]"
                var bw = badge.byte_length() * 6 + 6
                var bh = 11
                var bx = ox + max(2, min(tw - bw - 2, Int(cu * Float32(tw)) - bw // 2))
                var by = oy + max(16, min(th - bh - 2, Int(cv * Float32(th)) - bh // 2))
                # Simple overlap avoidance against previous badges
                for pi in range(len(placed_x)):
                    if abs(bx - placed_x[pi]) < bw and abs(by - placed_y[pi]) < bh + 2:
                        by = min(oy + th - bh - 2, placed_y[pi] + bh + 2)
                placed_x.append(bx)
                placed_y.append(by)
                canvas.draw_rect(bx, by, bw, bh, UInt32(0xFF0E1420))
                canvas.draw_text(bx + 3, by + 2, badge, UInt32(0xFFFACC15), scale=1, shadow=False)

    return (has_hero, hero_u, hero_v)


def _mcp_eval_shader_pbr(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var tint = dsl.param_color("base_color", Vec3(0.75, 0.72, 0.68))
    var rgh = dsl.param_float("roughness", Float32(0.45), Float32(0.04), Float32(1.0))
    var met = dsl.param_float("metallic", Float32(0.05), Float32(0.0), Float32(1.0))
    var tex = inp.sample_grad(inp.uv)
    return SurfaceShaderOutputs(base_color=tex * tint, roughness=rgh, metallic=met)


def _mcp_eval_shader_toon(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var tint = dsl.param_color("base_color", Vec3(0.88, 0.42, 0.34))
    var rim = dsl.param_float("rim_power", Float32(2.4), Float32(0.5), Float32(8.0))
    var band = select_f(inp.uv.y().gt(Float32(0.5)), dsl.f32(1.0), dsl.f32(0.72))
    var em = tint * (rim * Float32(0.08))
    return SurfaceShaderOutputs(base_color=tint * band, roughness=dsl.f32(0.78), metallic=dsl.f32(0.0), emissive=em)


def _mcp_eval_shader_holo_rim(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var tint = dsl.param_color("base_color", Vec3(0.18, 0.72, 0.96))
    var glow = dsl.param_float("emissive_strength", Float32(1.4), Float32(0.0), Float32(6.0))
    var rgh = dsl.param_float("roughness", Float32(0.18), Float32(0.04), Float32(1.0))
    var pulse = select_f(inp.uv.x().gt(Float32(0.5)), glow, glow * Float32(0.6))
    return SurfaceShaderOutputs(base_color=tint, roughness=rgh, metallic=dsl.f32(0.25), emissive=tint * pulse)


def mcp_tool_render_capture_multiview(
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    suppress_stdio_on_gpu_init: Bool,
    mut inline_png_out: List[UInt8],
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    has_renderer: Bool,
    ren_ptr: Int,
) -> Tuple[Bool, String]:
    var preset = String(doc.text(doc.object_get(args_node, "preset") if args_node >= 0 else -1, "turntable_4").strip()).lower()
    var raw_out_path = doc.text(doc.object_get(args_node, "output_path") if args_node >= 0 else -1, "")
    var raw_ref_path = doc.text(doc.object_get(args_node, "reference_path") if args_node >= 0 else -1, "")
    var req_w = max(128, min(1536, doc.integer(doc.object_get(args_node, "width") if args_node >= 0 else -1, 768)))
    var req_h = max(96, min(1024, doc.integer(doc.object_get(args_node, "height") if args_node >= 0 else -1, 432)))
    var annotate_som = doc.boolean(doc.object_get(args_node, "annotate_som") if args_node >= 0 else -1, True)
    var inline_img = doc.boolean(doc.object_get(args_node, "inline_image") if args_node >= 0 else -1, True)
    var focus_eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")

    var out_path = String("")
    if raw_out_path.byte_length() > 0:
        if not FlintStudioState._ascii_lower(raw_out_path).endswith(".png"):
            return (True, '{"ok":false,"error":"output_path must be a .png file"}')
        try:
            out_path = sanitize_output_path(workspace_root, raw_out_path)
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected output_path: " + String(e)) + "}")

    var ref_path = String("")
    if raw_ref_path.byte_length() > 0:
        try:
            ref_path = sanitize_output_path(workspace_root, raw_ref_path)
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected reference_path: " + String(e)) + "}")

    # Build camera view list
    var v_labels = List[String]()
    var v_eyes = List[Vec3]()
    var v_targets = List[Vec3]()
    var v_fovs = List[Float32]()

    var views_node = doc.object_get(args_node, "views") if args_node >= 0 else -1
    if views_node >= 0 and doc.nodes[views_node].kind == 4 and doc.array_size(views_node) > 0:
        var nv = min(8, doc.array_size(views_node))
        for vi in range(nv):
            var vn = doc.at(views_node, vi)
            if vn < 0 or doc.nodes[vn].kind != 5:
                continue
            var lbl = doc.text(doc.object_get(vn, "label"), "VIEW_" + String(vi + 1))
            var er = _parse_vec3_arg(doc, _art_first_arg_node(doc, vn, "eye", "position", "pos"), studio.cam_pos)
            var tr = _parse_vec3_arg(doc, _art_first_arg_node(doc, vn, "target", "look_at"), studio.cam_target)
            var fr = _parse_finite_f32_arg(doc, _art_first_arg_node(doc, vn, "fov_deg", "fov"), studio.fov_y_deg)
            if not (er[0] and tr[0] and fr[0]):
                return (True, '{"ok":false,"error":"invalid view eye/target/fov_deg"}')
            v_labels.append(lbl)
            v_eyes.append(er[1])
            v_targets.append(tr[1])
            v_fovs.append(max(Float32(15.0), min(Float32(120.0), fr[1])))
    else:
        var bnd = _scene_world_bounds(studio, focus_eid)
        var bctr = (bnd[0] + bnd[1]) * Float32(0.5)
        var bext = (bnd[1] - bnd[0]) * Float32(0.5)
        var brad = max(Float32(0.75), bext.length())
        var fov = max(Float32(25.0), min(Float32(90.0), studio.fov_y_deg))
        var half_fov_rad = fov * Float32(0.01745329252 * 0.5)
        var frame_dist = max(Float32(1.8), (brad / max(Float32(0.15), tan(half_fov_rad))) * Float32(1.35))

        if preset == "hero":
            if focus_eid >= 0:
                var eye_h = bctr + Vec3(frame_dist * Float32(0.72), frame_dist * Float32(0.38), frame_dist * Float32(0.72))
                v_labels.append(String("HERO"))
                v_eyes.append(eye_h)
                v_targets.append(bctr)
                v_fovs.append(fov)
            else:
                v_labels.append(String("HERO"))
                v_eyes.append(studio.cam_pos)
                v_targets.append(studio.cam_target)
                v_fovs.append(studio.fov_y_deg)
        elif preset == "closeup":
            var cd = max(Float32(1.2), frame_dist * Float32(0.72))
            v_labels.append(String("CLOSEUP"))
            v_eyes.append(bctr + Vec3(cd * Float32(0.55), cd * Float32(0.28), cd * Float32(0.80)))
            v_targets.append(bctr)
            v_fovs.append(Float32(42.0))
        elif preset == "ortho_top":
            var td = max(Float32(3.0), frame_dist * Float32(1.4))
            v_labels.append(String("ORTHO_TOP"))
            v_eyes.append(bctr + Vec3(Float32(0.0), td, Float32(0.08)))
            v_targets.append(bctr)
            v_fovs.append(Float32(35.0))
        elif preset == "turntable_4":
            var d = frame_dist
            v_labels.append(String("FRONT"))
            v_eyes.append(bctr + Vec3(Float32(0.0), d * Float32(0.32), d))
            v_targets.append(bctr)
            v_fovs.append(fov)

            v_labels.append(String("RIGHT"))
            v_eyes.append(bctr + Vec3(d, d * Float32(0.32), Float32(0.0)))
            v_targets.append(bctr)
            v_fovs.append(fov)

            v_labels.append(String("BACK"))
            v_eyes.append(bctr + Vec3(Float32(0.0), d * Float32(0.32), -d))
            v_targets.append(bctr)
            v_fovs.append(fov)

            v_labels.append(String("LEFT+TOP"))
            v_eyes.append(bctr + Vec3(-d * Float32(0.82), d * Float32(0.75), d * Float32(0.25)))
            v_targets.append(bctr)
            v_fovs.append(fov)
        else:
            return (True, '{"ok":false,"error":' + json_quote("unknown capture_multiview preset: " + preset) + "}")

    var n_views = len(v_labels)
    if n_views == 0:
        return (True, '{"ok":false,"error":"no valid views to capture"}')

    # Save camera & editor state atomically (zero undo / zero dirty mutation)
    var saved_cam_pos = studio.cam_pos
    var saved_cam_target = studio.cam_target
    var saved_cam_fwd = studio.cam_fwd
    var saved_cam_right = studio.cam_right
    var saved_cam_up = studio.cam_up
    var saved_fov = studio.fov_y_deg
    var saved_dirty = studio.dirty
    var saved_undo_len = len(studio.undo_stack)

    # Determine contact sheet grid layout
    var cols = 1 if n_views == 1 else 2
    var rows = (n_views + cols - 1) // cols
    var tile_w = max(64, req_w // cols)
    var tile_h = max(64, req_h // rows)

    # Optional FLIP reference image (decoded before compositing so we know whether to append a diff panel)
    var has_flip = False
    var flip_val = Float64(0.0)
    var flip_heat_px = List[UInt32]()
    var ref_w = 0
    var ref_h = 0
    var ref_pixels = List[UInt32]()
    if ref_path.byte_length() > 0:
        var ref_img = decode_png(read_bytes(ref_path), 4096)
        if ref_img.valid and ref_img.width > 0 and ref_img.height > 0:
            ref_w = ref_img.width
            ref_h = ref_img.height
            ref_pixels = ref_img.pixels.copy()

    var sheet_cols = cols + (1 if len(ref_pixels) > 0 and n_views == 1 else 0)
    var sheet_rows = rows + (1 if len(ref_pixels) > 0 and n_views > 1 else 0)
    var sheet_w = min(1536, tile_w * sheet_cols)
    var sheet_h = min(1024, tile_h * sheet_rows)
    var sheet = SimdCanvas(sheet_w, sheet_h)
    sheet.clear(UInt32(0xFF0E1420))

    var views_json = String("[")
    var primary_pixels = List[UInt32]()
    var primary_w = tile_w
    var primary_h = tile_h
    var primary_has_hero = False
    var primary_hero_u = Float32(0.5)
    var primary_hero_v = Float32(0.5)
    var cov_json = String("[")
    var cov_count = 0
    var all_warnings = List[String]()
    var total_som_marks = 0
    var vis_cache = _VisBufferTileReadback()

    for vi in range(n_views):
        studio.fov_y_deg = v_fovs[vi]
        studio.look_at(v_eyes[vi], v_targets[vi])
        studio._sync_art_camera_to_render_plugin()
        studio.invalidate_capture_cache()

        var cap_w = tile_w
        var cap_h = tile_h
        var px: List[UInt32]
        if has_renderer and ren_ptr != 0:
            ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
            if ren.active:
                var prev_force_rb = ren.force_readback
                var prev_tsr_w = ren.tsr_history_weight
                ren.force_readback = True
                ren.tsr_history_weight = Float32(0.0)
                cap_w = ren.output_w
                cap_h = ren.output_h
                # Render clean scene-only viewport (emit_ui=False bypasses DockSpace chrome so SoM badges align!)
                studio.render_editor_frame(cap_w, cap_h, mounted_packs=len(assets.mounts), mcp_clients=1, emit_ui=False)
                ren.flush_deferred_frame()
                ren.force_readback = prev_force_rb
                ren.tsr_history_weight = prev_tsr_w
                px = ren.readback_pixels()
            else:
                var cres = studio.render_viewport_capture(tile_w, tile_h, suppress_stdio=suppress_stdio_on_gpu_init)
                cap_w = cres[0]; cap_h = cres[1]; px = cres[2].copy()
        else:
            var cres = studio.render_viewport_capture(tile_w, tile_h, suppress_stdio=suppress_stdio_on_gpu_init)
            cap_w = cres[0]; cap_h = cres[1]; px = cres[2].copy()

        var col_i = vi % cols
        var row_i = vi // cols
        var ox = col_i * tile_w
        var oy = row_i * tile_h
        _blit_pixels_into_canvas(sheet, px, cap_w, cap_h, ox, oy, tile_w, tile_h)

        # Tile border & crisp header label pill
        var lbl = v_labels[vi]
        var pill_w = min(tile_w - 4, lbl.byte_length() * 6 + 10)
        sheet.draw_rect(ox + 2, oy + 2, pill_w, 12, UInt32(0xFF0A101A))
        sheet.draw_text(ox + 6, oy + 4, lbl, UInt32(0xFF38BDF8), scale=1, shadow=False)

        var som_json = String("[")
        var som_cnt = 0
        var tile_cov = String("")
        var tile_cov_cnt = 0
        var hero_info = _annotate_tile_som(
            sheet,
            ox,
            oy,
            tile_w,
            tile_h,
            studio,
            studio.cam_pos,
            studio.cam_fwd,
            studio.cam_right,
            studio.cam_up,
            studio.fov_y_deg,
            annotate_som,
            has_renderer,
            ren_ptr,
            vis_cache,
            som_json,
            som_cnt,
            tile_cov,
            tile_cov_cnt,
            all_warnings,
        )
        som_json += "]"
        total_som_marks += som_cnt

        if vi == 0:
            primary_pixels = px.copy()
            primary_w = cap_w
            primary_h = cap_h
            primary_has_hero = hero_info[0]
            primary_hero_u = hero_info[1]
            primary_hero_v = hero_info[2]
            cov_json = "[" + tile_cov + "]"
            cov_count = tile_cov_cnt

        if vi > 0:
            views_json += ","
        views_json += (
            '{"label":' + json_quote(lbl)
            + ',"eye":' + _fmt_vec3_json(studio.cam_pos)
            + ',"target":' + _fmt_vec3_json(studio.cam_target)
            + ',"fov_deg":' + _fmt_json_f64(Float64(studio.fov_y_deg))
            + ',"som_count":' + String(som_cnt)
            + ',"som_marks":' + som_json + "}"
        )
    views_json += "]"
    if has_renderer and ren_ptr != 0:
        ref ren_sd = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
        vis_cache.shutdown(ren_sd)

    # Atomic camera & dirty restore (no undo entry created!)
    studio.fov_y_deg = saved_fov
    studio.look_at(saved_cam_pos, saved_cam_target)
    studio.cam_fwd = saved_cam_fwd
    studio.cam_right = saved_cam_right
    studio.cam_up = saved_cam_up
    studio._sync_art_camera_to_render_plugin()
    studio.dirty = saved_dirty
    studio.invalidate_capture_cache()
    _ = saved_undo_len

    # Single-pass <2 ms visual telemetry over primary capture
    var t_tel0 = get_time()
    var tel = _analyze_frame_telemetry(
        primary_pixels, primary_w, primary_h, primary_hero_u, primary_hero_v, primary_has_hero
    )
    var tel_ms = max(0.0, (get_time() - t_tel0) * 1000.0)
    if tel[4] > 0.08:
        all_warnings.append(String("overexposed_highlights"))
    if tel[5] > 0.35:
        all_warnings.append(String("crushed_shadows"))

    # Optional FLIP perceptual diff heatmap panel against `reference_path`
    if len(ref_pixels) > 0:
        # Compare primary view (resized to reference dims if needed) against reference_path
        var cmp_w = ref_w
        var cmp_h = ref_h
        var cmp_px = List[UInt32](length=cmp_w * cmp_h, fill=UInt32(0xFF000000))
        if primary_w == cmp_w and primary_h == cmp_h and len(primary_pixels) >= cmp_w * cmp_h:
            for pi in range(cmp_w * cmp_h):
                cmp_px[pi] = primary_pixels[pi]
        elif primary_w > 0 and primary_h > 0 and len(primary_pixels) >= primary_w * primary_h:
            for cy in range(cmp_h):
                var sy = min(primary_h - 1, (cy * primary_h) // cmp_h)
                for cx in range(cmp_w):
                    var sx = min(primary_w - 1, (cx * primary_w) // cmp_w)
                    cmp_px[cy * cmp_w + cx] = primary_pixels[sy * primary_w + sx]
        var err_map = flip_error_map(ref_pixels, cmp_px, cmp_w, cmp_h)
        if len(err_map) == cmp_w * cmp_h:
            flip_val = flip_mean(err_map)
            flip_heat_px = flip_heat_image(err_map)
            has_flip = True
            var fx = tile_w if n_views == 1 else 0
            var fy = 0 if n_views == 1 else rows * tile_h
            _blit_pixels_into_canvas(sheet, flip_heat_px, cmp_w, cmp_h, fx, fy, tile_w, tile_h)
            sheet.draw_rect(fx + 2, fy + 2, 104, 12, UInt32(0xFF0A101A))
            sheet.draw_text(fx + 6, fy + 4, "FLIP DIFF", UInt32(0xFFF59E0B), scale=1, shadow=False)

    var png_bytes = encode_png(sheet.pixels, sheet.width, sheet.height)
    if out_path.byte_length() > 0:
        var out_parent = parent_directory(out_path)
        if out_parent.byte_length() > 0 and out_parent != ".":
            _ = make_dirs(out_parent)
        if not write_bytes(out_path, png_bytes):
            return (True, '{"ok":false,"error":"failed to write multiview PNG"}')

    var attached_inline = False
    if inline_img:
        attached_inline = _attach_png_into(inline_png_out, png_bytes)

    var warn_json = String("[")
    var seen_w = List[String]()
    var w_cnt = 0
    for wi in range(len(all_warnings)):
        if all_warnings[wi] in seen_w:
            continue
        seen_w.append(all_warnings[wi])
        if w_cnt > 0:
            warn_json += ","
        warn_json += json_quote(all_warnings[wi])
        w_cnt += 1
    warn_json += "]"

    return (
        False,
        '{"ok":true,"preset":' + json_quote(preset)
        + ',"view_count":' + String(n_views)
        + ',"width":' + String(sheet.width)
        + ',"height":' + String(sheet.height)
        + ',"png_bytes":' + String(len(png_bytes))
        + ',"output_path":' + json_quote(out_path)
        + ',"inline_image_attached":' + ("true" if attached_inline else "false")
        + ',"annotate_som":' + ("true" if annotate_som else "false")
        + ',"som_mark_count":' + String(total_som_marks)
        + ',"has_flip_diff":' + ("true" if has_flip else "false")
        + ',"flip_mean":' + _fmt_json_f64(max(Float64(0.0), flip_val))
        + ',"camera_restored":true'
        + ',"telemetry":{'
        + '"telemetry_ms":' + _fmt_json_f64(tel_ms)
        + ',"luminance_p05":' + _fmt_json_f64(tel[0])
        + ',"luminance_p50":' + _fmt_json_f64(tel[1])
        + ',"luminance_p95":' + _fmt_json_f64(tel[2])
        + ',"luminance_mean":' + _fmt_json_f64(tel[3])
        + ',"clipped_white_ratio":' + _fmt_json_f64(tel[4])
        + ',"crushed_black_ratio":' + _fmt_json_f64(tel[5])
        + ',"saturation_mean":' + _fmt_json_f64(tel[6])
        + ',"saturation_spread":' + _fmt_json_f64(tel[7])
        + ',"edge_contrast_ratio":' + _fmt_json_f64(tel[8])
        + ',"hero_thirds_offset":' + _fmt_json_f64(tel[9])
        + ',"entity_coverage_count":' + String(cov_count)
        + ',"per_entity_coverage":' + cov_json
        + ',"warnings":' + warn_json
        + '}'
        + ',"views":' + views_json + "}",
    )



@no_inline

def _tool_shader_compile_and_hotswap(
    doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
    record_undo: Bool = True,
) -> Tuple[Bool, String]:
    var preset = String(doc.text(doc.object_get(args_node, "preset") if args_node >= 0 else -1, "standard_pbr").strip()).lower()
    var sname = doc.text(doc.object_get(args_node, "name") if args_node >= 0 else -1, "")
    if sname.byte_length() == 0:
        sname = "mcp_" + preset
    var reg_tweaks = doc.boolean(doc.object_get(args_node, "register_tweaks") if args_node >= 0 else -1, True)
    var col_r = _parse_vec3_arg(doc, doc.object_get(args_node, "base_color") if args_node >= 0 else -1, Vec3(0.75, 0.72, 0.68))
    var rgh_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "roughness") if args_node >= 0 else -1, Float32(0.45))
    var met_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "metallic") if args_node >= 0 else -1, Float32(0.05))
    if not (col_r[0] and rgh_r[0] and met_r[0]):
        return (True, '{"ok":false,"error":"invalid base_color/roughness/metallic argument"}')

    var sh: SurfaceShader
    if preset == "stylized_toon" or preset == "toon":
        sh = SurfaceShader(sname, _mcp_eval_shader_toon, shading_model=SURFACE_SHADING_PBR_STANDARD)
    elif preset == "holo_rim" or preset == "emissive":
        sh = SurfaceShader(sname, _mcp_eval_shader_holo_rim, shading_model=SURFACE_SHADING_UNLIT)
    elif preset == "multilobe" or preset == "iridescent_velvet":
        sh = SurfaceShader(sname, _mcp_eval_shader_pbr, shading_model=SURFACE_SHADING_PBR_MULTILOBE)
    else:
        sh = SurfaceShader(sname, _mcp_eval_shader_pbr, shading_model=SURFACE_SHADING_PBR_STANDARD)

    var spv = sh.compile_spirv(enable_ray_query=False, use_tile_list=True)
    var wgsl = sh.compile_wgsl()
    var glsl = sh.compile_glsl_es300(include_version_header=True)
    var params = sh.extract_params()

    var tweaks_added = 0
    if reg_tweaks:
        for pi in range(len(params.specs)):
            ref sp = params.specs[pi]
            if sp.kind == SHADER_PARAM_KIND_FLOAT:
                _ = studio.pie_tweaks.number(sname + "." + sp.name, sp.default_x, sp.min_val, sp.max_val, sp.step)
                tweaks_added += 1
            else:
                _ = studio.pie_tweaks.number(sname + "." + sp.name + ".r", sp.default_x, sp.min_val, sp.max_val, sp.step)
                _ = studio.pie_tweaks.number(sname + "." + sp.name + ".g", sp.default_y, sp.min_val, sp.max_val, sp.step)
                _ = studio.pie_tweaks.number(sname + "." + sp.name + ".b", sp.default_z, sp.min_val, sp.max_val, sp.step)
                tweaks_added += 3

    studio.active_shader_name = sname
    studio.active_shader_wgsl_bytes = wgsl.byte_length()
    studio.active_shader_glsl_bytes = glsl.byte_length()

    # Sync live compiled SurfaceShader SSA IR into PANEL_GRAPH_INSPECTOR
    var sh_ir = sh.compile_ir()
    if not studio.app.resources.has[GraphInspectorState]():
        studio.app.insert_resource(GraphInspectorState())
    var gi_sh_opt = studio.app.resources.get_ptr_mut[GraphInspectorState]()
    if gi_sh_opt:
        gi_sh_opt.value()[unsafe_offset=0].load_shader_ir(sh_ir)

    # Cross-lane W2<->W3 live Vulkan/Tier-0 surface shader hot-swap & param binding
    var renderer_hotswapped = False
    var renderer_shader_id = -1
    var rend_sh_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    if rend_sh_opt:
        ref rsh = rend_sh_opt.value()[unsafe_offset=0]
        var spv_rt = sh.compile_spirv(enable_ray_query=True, use_tile_list=True) if rsh.uses_vulkan() else List[UInt32]()
        if rsh.hotswap_surface_shader_spirv(sname, spv, spv_rt):
            renderer_hotswapped = True
            for si in range(len(rsh.cpu_surface_shaders)):
                if rsh.cpu_surface_shaders[si][0] == sname:
                    renderer_shader_id = si
                    break
        else:
            var reg_mat = MaterialAsset(
                base_color=col_r[1],
                roughness=max(Float32(0.04), min(Float32(1.0), rgh_r[1])),
                metallic=max(Float32(0.0), min(Float32(1.0), met_r[1])),
            )
            var reg_pair = rsh.register_surface_shader_material_spirv(sname, spv, spv_rt, reg_mat, params)
            renderer_shader_id = reg_pair[1]
            renderer_hotswapped = renderer_shader_id >= 0
        if renderer_shader_id >= 0:
            _ = rsh.set_surface_shader_params(renderer_shader_id, params)

    var eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
    var assigned = False
    if eid >= 0 and studio.is_alive_id(eid):
        var cur = studio.entities[eid].copy()
        cur.base_color = col_r[1]
        cur.roughness = max(Float32(0.04), min(Float32(1.0), rgh_r[1]))
        cur.metallic = max(Float32(0.0), min(Float32(1.0), met_r[1]))
        if preset == "stylized_toon" or preset == "toon":
            cur.shading_mode = SHADING_NPR_CEL
        elif preset == "holo_rim" or preset == "emissive":
            cur.shading_mode = SHADING_STYLIZED_VFX
            cur.emissive = col_r[1] * Float32(1.4)
        var prev_sup = studio._suppress_undo_record
        studio._suppress_undo_record = not record_undo
        assigned = studio.commit_node_edit(eid, cur^, "Hot-Swap Shader " + sname)
        studio._suppress_undo_record = prev_sup
        studio.invalidate_capture_cache()

    return (
        False,
        '{"ok":true,"name":' + json_quote(sname)
        + ',"preset":' + json_quote(preset)
        + ',"spirv_words":' + String(len(spv))
        + ',"wgsl_bytes":' + String(wgsl.byte_length())
        + ',"glsl_es300_bytes":' + String(glsl.byte_length())
        + ',"param_count":' + String(len(params.specs))
        + ',"tweaks_registered":' + String(tweaks_added)
        + ',"shader_id":' + String(renderer_shader_id)
        + ',"renderer_hotswapped":' + ("true" if renderer_hotswapped else "false")
        + ',"entity_id":' + String(eid)
        + ',"assigned":' + ("true" if assigned else "false")
        + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
    )

@no_inline
def _tool_render_set_stylized_post(
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    var preset = String(doc.text(doc.object_get(args_node, "preset") if args_node >= 0 else -1, "").strip()).lower()
    var flook_preset = String(doc.text(doc.object_get(args_node, "flook_preset") if args_node >= 0 else -1, "").strip()).lower()
    var load_flook_raw = doc.text(doc.object_get(args_node, "load_flook_path") if args_node >= 0 else -1, "")
    var save_flook_raw = doc.text(doc.object_get(args_node, "save_flook_path") if args_node >= 0 else -1, "")
    var lut_preset = String(doc.text(doc.object_get(args_node, "lut_preset") if args_node >= 0 else -1, "").strip()).lower()
    var lut_path_raw = doc.text(doc.object_get(args_node, "lut_cube_path") if args_node >= 0 else -1, "")

    var profile = studio.flook_profile.copy()
    var cfg = studio.stylized_lookdev.copy()
    var flook_loaded = False
    if load_flook_raw.byte_length() > 0:
        var fl_abs: String
        try:
            fl_abs = _sanitize_workspace_path(workspace_root, load_flook_raw)
            profile = FlookLookdevProfile.load_flook(fl_abs)
            cfg = profile.config.copy()
            flook_loaded = True
        except e:
            return (True, '{"ok":false,"error":' + json_quote("failed to load .flook profile: " + String(e)) + "}")
    elif flook_preset == "spiderverse" or flook_preset == "spiderverse_halftone":
        profile = FlookLookdevProfile.preset_spiderverse_halftone()
        cfg = profile.config.copy()
    elif flook_preset == "arcane" or flook_preset == "arcane_painterly":
        profile = FlookLookdevProfile.preset_arcane_painterly()
        cfg = profile.config.copy()
    elif preset == "none" or preset == "off" or preset == "clear":
        cfg = StylizedLookdevConfig()
    elif preset == "ghibli" or preset == "painterly":
        cfg = StylizedLookdevConfig()
        cfg.flags = STYLIZED_FX_LUT3D | STYLIZED_FX_KUWAHARA
        cfg.lut_preset = String("anime_pastel")
        cfg.lut_intensity = Float32(0.85)
        cfg.kuwahara_radius_px = 3
        cfg.kuwahara_strength = Float32(0.75)
    elif preset == "moebius" or preset == "ink":
        cfg = StylizedLookdevConfig()
        cfg.flags = STYLIZED_FX_CREASE_INK | STYLIZED_FX_CROSS_HATCH | STYLIZED_FX_LUT3D
        cfg.lut_preset = String("warm_filmic")
        cfg.lut_intensity = Float32(0.70)
        cfg.ink_thickness_px = Float32(1.4)
        cfg.ink_strength = Float32(0.90)
        cfg.hatch_density = Float32(0.60)
        cfg.hatch_strength = Float32(0.45)
    elif preset == "comic" or preset == "halftone":
        cfg = StylizedLookdevConfig()
        cfg.flags = STYLIZED_FX_CREASE_INK | STYLIZED_FX_HALFTONE | STYLIZED_FX_LUT3D
        cfg.lut_preset = String("teal_orange")
        cfg.lut_intensity = Float32(0.80)
        cfg.ink_thickness_px = Float32(1.8)
        cfg.ink_strength = Float32(0.95)
        cfg.halftone_dot_scale = Float32(6.0)
        cfg.halftone_strength = Float32(0.55)

    if args_node >= 0:
        var ci_n = doc.object_get(args_node, "crease_ink")
        if ci_n >= 0:
            if doc.boolean(ci_n, False):
                cfg.flags |= STYLIZED_FX_CREASE_INK
            else:
                cfg.flags &= ~STYLIZED_FX_CREASE_INK
        var ku_n = doc.object_get(args_node, "kuwahara")
        if ku_n >= 0:
            if doc.boolean(ku_n, False):
                cfg.flags |= STYLIZED_FX_KUWAHARA
            else:
                cfg.flags &= ~STYLIZED_FX_KUWAHARA
        var ha_n = doc.object_get(args_node, "hatch")
        if ha_n >= 0:
            if doc.boolean(ha_n, False):
                cfg.flags |= STYLIZED_FX_CROSS_HATCH
            else:
                cfg.flags &= ~STYLIZED_FX_CROSS_HATCH
        var ht_n = doc.object_get(args_node, "halftone")
        if ht_n >= 0:
            if doc.boolean(ht_n, False):
                cfg.flags |= STYLIZED_FX_HALFTONE
            else:
                cfg.flags &= ~STYLIZED_FX_HALFTONE
        var it_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "ink_thickness_px"), cfg.ink_thickness_px)
        if it_r[0]:
            cfg.ink_thickness_px = max(Float32(0.5), min(Float32(6.0), it_r[1]))
        var is_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "ink_strength"), cfg.ink_strength)
        if is_r[0]:
            cfg.ink_strength = max(Float32(0.0), min(Float32(1.0), is_r[1]))
        var ic_r = _parse_vec3_arg(doc, doc.object_get(args_node, "ink_color"), cfg.ink_color)
        if ic_r[0]:
            cfg.ink_color = ic_r[1]
        var kr_n = doc.object_get(args_node, "kuwahara_radius_px")
        if kr_n >= 0:
            cfg.kuwahara_radius_px = max(1, min(8, doc.integer(kr_n, cfg.kuwahara_radius_px)))
        var ka_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "kuwahara_anisotropy"), cfg.kuwahara_anisotropy)
        if ka_r[0]:
            cfg.kuwahara_anisotropy = max(Float32(0.0), min(Float32(1.0), ka_r[1]))
        var ks_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "kuwahara_strength"), cfg.kuwahara_strength)
        if ks_r[0]:
            cfg.kuwahara_strength = max(Float32(0.0), min(Float32(1.0), ks_r[1]))
        var hd_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "hatch_density"), cfg.hatch_density)
        if hd_r[0]:
            cfg.hatch_density = max(Float32(0.05), min(Float32(4.0), hd_r[1]))
        var hs_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "hatch_strength"), cfg.hatch_strength)
        if hs_r[0]:
            cfg.hatch_strength = max(Float32(0.0), min(Float32(1.0), hs_r[1]))
        var hds_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "halftone_dot_scale"), cfg.halftone_dot_scale)
        if hds_r[0]:
            cfg.halftone_dot_scale = max(Float32(1.0), min(Float32(24.0), hds_r[1]))
        var hts_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "halftone_strength"), cfg.halftone_strength)
        if hts_r[0]:
            cfg.halftone_strength = max(Float32(0.0), min(Float32(1.0), hts_r[1]))
        var li_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "lut_intensity"), cfg.lut_intensity)
        if li_r[0]:
            cfg.lut_intensity = max(Float32(0.0), min(Float32(1.0), li_r[1]))

    var lut: CubeLut3D
    if lut_path_raw.byte_length() > 0:
        var lut_abs: String
        try:
            lut_abs = sanitize_output_path(workspace_root, lut_path_raw)
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected lut_cube_path: " + String(e)) + "}")
        var raw_b = read_bytes(lut_abs)
        if len(raw_b) == 0:
            return (True, '{"ok":false,"error":"failed to read .cube LUT file"}')
        lut = parse_cube_lut_3d(String(unsafe_from_utf8=raw_b))
        if not lut.valid:
            return (True, '{"ok":false,"error":' + json_quote("invalid .cube LUT: " + lut.error) + "}")
        cfg.lut_preset = lut.title
        cfg.flags |= STYLIZED_FX_LUT3D
        if cfg.lut_intensity <= Float32(0.0):
            cfg.lut_intensity = Float32(1.0)
    else:
        if lut_preset.byte_length() > 0:
            cfg.lut_preset = lut_preset
            if lut_preset != "identity" and lut_preset != "none":
                cfg.flags |= STYLIZED_FX_LUT3D
                if cfg.lut_intensity <= Float32(0.0):
                    cfg.lut_intensity = Float32(0.85)
            else:
                cfg.flags &= ~STYLIZED_FX_LUT3D
        lut = make_lut3d_preset(cfg.lut_preset)

    # Cross-lane W2<->W3: push stylized lookdev + 3D LUT directly to live ScalableRenderer
    var rend_post_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    if rend_post_opt:
        ref rpost = rend_post_opt.value()[unsafe_offset=0]
        if not cfg.has_flag(STYLIZED_FX_LUT3D):
            rpost.clear_lut3d()
            cfg.lut_slot = -1
        elif lut_path_raw.byte_length() > 0:
            var custom_slot = rpost.set_lut3d(lut, cfg.lut_intensity)
            if custom_slot >= 0:
                cfg.lut_slot = custom_slot
        rpost.set_stylized_lookdev(cfg)

    studio.stylized_lookdev = cfg.copy()
    profile.config = cfg.copy()
    if preset.byte_length() > 0 and flook_preset.byte_length() == 0 and not flook_loaded:
        profile.name = preset
    studio.flook_profile = profile.copy()
    if not studio.app.resources.has[FlookDrawerState]():
        studio.app.insert_resource(FlookDrawerState())
    var fk_sync_opt = studio.app.resources.get_ptr_mut[FlookDrawerState]()
    if fk_sync_opt:
        fk_sync_opt.value()[unsafe_offset=0].profile = profile.copy()
        fk_sync_opt.value()[unsafe_offset=0].apply_count += 1
    var flook_saved_path = String("")
    if save_flook_raw.byte_length() > 0:
        try:
            var fl_out = sanitize_output_path(workspace_root, save_flook_raw)
            var fl_dir = parent_directory(fl_out)
            if fl_dir.byte_length() > 0:
                _ = make_dirs(fl_dir)
            profile.save_flook(fl_out)
            flook_saved_path = fl_out
        except e:
            return (True, '{"ok":false,"error":' + json_quote("failed to save .flook profile: " + String(e)) + "}")
    studio.invalidate_capture_cache()

    return (
        False,
        '{"ok":true,"flags":' + String(Int(cfg.flags))
        + ',"active":' + ("true" if cfg.is_active() else "false")
        + ',"lut_preset":' + json_quote(cfg.lut_preset)
        + ',"flook_name":' + json_quote(profile.name)
        + ',"flook_loaded":' + ("true" if flook_loaded else "false")
        + ',"flook_saved_path":' + json_quote(flook_saved_path)
        + ',"flook":' + profile.to_flook_json()
        + ',"web_uniforms":' + profile.to_web_uniform_json()
        + ',"lut_title":' + json_quote(lut.title)
        + ',"lut_size":' + String(lut.size)
        + ',"lut_valid":' + ("true" if lut.valid else "false")
        + ',"lut_intensity":' + _fmt_json_f64(Float64(cfg.lut_intensity))
        + ',"crease_ink":' + ("true" if cfg.has_flag(STYLIZED_FX_CREASE_INK) else "false")
        + ',"kuwahara":' + ("true" if cfg.has_flag(STYLIZED_FX_KUWAHARA) else "false")
        + ',"hatch":' + ("true" if cfg.has_flag(STYLIZED_FX_CROSS_HATCH) else "false")
        + ',"halftone":' + ("true" if cfg.has_flag(STYLIZED_FX_HALFTONE) else "false") + "}",
    )

@no_inline
def mcp_tool_render_capture_turntable_gif(
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    suppress_stdio_on_gpu_init: Bool,
    mut inline_png_out: List[UInt8],
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    has_renderer: Bool,
    ren_ptr: Int,
) -> Tuple[Bool, String]:
    var raw_out = doc.text(doc.object_get(args_node, "output_path") if args_node >= 0 else -1, "build/turntable.gif")
    if not FlintStudioState._ascii_lower(raw_out).endswith(".gif"):
        return (True, '{"ok":false,"error":"output_path must be a .gif file"}')
    var out_path: String
    try:
        out_path = sanitize_output_path(workspace_root, raw_out)
    except e:
        return (True, '{"ok":false,"error":' + json_quote("sandbox rejected output_path: " + String(e)) + "}")

    var frame_count = max(2, min(48, doc.integer(doc.object_get(args_node, "frames") if args_node >= 0 else -1, 8)))
    var fps = max(1, min(30, doc.integer(doc.object_get(args_node, "fps") if args_node >= 0 else -1, 10)))
    var req_w = max(64, min(640, doc.integer(doc.object_get(args_node, "width") if args_node >= 0 else -1, 240)))
    var req_h = max(64, min(480, doc.integer(doc.object_get(args_node, "height") if args_node >= 0 else -1, 135)))
    var elev_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "elevation_deg") if args_node >= 0 else -1, Float32(20.0))
    var rad_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "radius") if args_node >= 0 else -1, Float32(0.0))
    var inline_img = doc.boolean(doc.object_get(args_node, "inline_image") if args_node >= 0 else -1, False)
    var focus_eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")

    var bnd = _scene_world_bounds(studio, focus_eid)
    var bctr = (bnd[0] + bnd[1]) * Float32(0.5)
    var bext = (bnd[1] - bnd[0]) * Float32(0.5)
    var radius = rad_r[1] if (rad_r[0] and rad_r[1] > Float32(0.2)) else max(Float32(2.2), bext.length() * Float32(2.4))
    var elev_rad = (elev_r[1] if elev_r[0] else Float32(20.0)) * Float32(0.01745329252)
    var cfg = TurntableConfig.default(frame_count=frame_count, fps=fps, target=bctr, radius=radius, elevation_rad=elev_rad)

    var saved_pos = studio.cam_pos
    var saved_tgt = studio.cam_target
    var saved_fwd = studio.cam_fwd
    var saved_rgt = studio.cam_right
    var saved_up = studio.cam_up
    var saved_fov = studio.fov_y_deg
    var saved_dirty = studio.dirty
    var prev_ren_w = 0
    var prev_ren_h = 0
    var rend_sv = studio.app.resources.get_ptr[ScalableRenderer]()
    if rend_sv:
        prev_ren_w = rend_sv.value()[unsafe_offset=0].width
        prev_ren_h = rend_sv.value()[unsafe_offset=0].height

    var frames = List[List[UInt32]](capacity=frame_count)
    for fi in range(frame_count):
        var eye = compute_turntable_eye(cfg, fi)
        studio.fov_y_deg = cfg.fov_deg
        studio.look_at(eye, cfg.target)
        studio._sync_art_camera_to_render_plugin()
        studio.invalidate_capture_cache()
        var cap_w = req_w
        var cap_h = req_h
        var raw_px: List[UInt32]
        if has_renderer and ren_ptr != 0:
            ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
            if ren.active:
                var prev_rb = ren.force_readback
                ren.force_readback = True
                cap_w = ren.output_w
                cap_h = ren.output_h
                studio.render_editor_frame(cap_w, cap_h, mounted_packs=len(assets.mounts), mcp_clients=1, emit_ui=False)
                ren.flush_deferred_frame()
                ren.force_readback = prev_rb
                raw_px = ren.readback_pixels()
            else:
                var c = studio.render_viewport_capture(req_w, req_h, suppress_stdio=suppress_stdio_on_gpu_init)
                cap_w = c[0]; cap_h = c[1]; raw_px = c[2].copy()
        else:
            var c = studio.render_viewport_capture(req_w, req_h, suppress_stdio=suppress_stdio_on_gpu_init)
            cap_w = c[0]; cap_h = c[1]; raw_px = c[2].copy()
        if cap_w == req_w and cap_h == req_h and len(raw_px) >= req_w * req_h:
            frames.append(raw_px^)
        else:
            var tile = SimdCanvas(req_w, req_h)
            _blit_pixels_into_canvas(tile, raw_px, cap_w, cap_h, 0, 0, req_w, req_h)
            frames.append(tile.pixels.copy())

    if prev_ren_w > 0 and prev_ren_h > 0:
        var rend_rs = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_rs:
            ref rr = rend_rs.value()[unsafe_offset=0]
            if rr.width != prev_ren_w or rr.height != prev_ren_h:
                _ = rr.resize(prev_ren_w, prev_ren_h)

    studio.fov_y_deg = saved_fov
    studio.look_at(saved_pos, saved_tgt)
    studio.cam_fwd = saved_fwd
    studio.cam_right = saved_rgt
    studio.cam_up = saved_up
    studio._sync_art_camera_to_render_plugin()
    studio.dirty = saved_dirty
    studio.invalidate_capture_cache()

    var out_dir = parent_directory(out_path)
    if out_dir.byte_length() > 0 and out_dir != ".":
        _ = make_dirs(out_dir)
    var ok = write_animated_gif(out_path, frames, req_w, req_h, fps)
    if not ok:
        return (True, '{"ok":false,"error":"write_animated_gif failed"}')
    var gif_sz = Int(file_size(out_path))
    var attached = False
    if inline_img and len(frames) > 0:
        attached = _attach_png_into(inline_png_out, encode_png(frames[0], req_w, req_h))

    return (
        False,
        '{"ok":true,"output_path":' + json_quote(out_path)
        + ',"frame_count":' + String(frame_count)
        + ',"fps":' + String(fps)
        + ',"width":' + String(req_w)
        + ',"height":' + String(req_h)
        + ',"gif_bytes":' + String(gif_sz)
        + ',"camera_restored":true'
        + ',"inline_image_attached":' + ("true" if attached else "false") + "}",
    )

@no_inline

@no_inline
def dispatch_mcp_art_tool(
    tool_name: String,
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    suppress_stdio_on_gpu_init: Bool,
    mut inline_png_out: List[UInt8],
    mut proc_mesh_cache_keys: List[String],
    mut proc_mesh_cache_mat_ids: List[Int],
    mut proc_mesh_cache_mesh_ids: List[Int],
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    has_renderer: Bool,
    ren_ptr: Int,
    record_undo: Bool = True,
) -> Tuple[Bool, Bool, String]:
    """Dispatches Art, Rendering, Lighting, Material, Shader & Procedural MCP v2 tools."""
    if tool_name == "shader.compile_and_hotswap":
        var r = _tool_shader_compile_and_hotswap(doc, args_node, studio, record_undo)
        return (True, r[0], r[1])
    if tool_name == "render.set_stylized_post":
        var r = _tool_render_set_stylized_post(doc, args_node, workspace_root, studio)
        return (True, r[0], r[1])
    if tool_name == "render.capture_turntable_gif":
        var r = mcp_tool_render_capture_turntable_gif(
            doc, args_node, workspace_root, suppress_stdio_on_gpu_init, inline_png_out, studio, assets, has_renderer, ren_ptr
        )
        return (True, r[0], r[1])
    if tool_name == "render.unrender_fit":
        var raw_img = doc.text(doc.object_get(args_node, "image_path"), "") if args_node >= 0 else String("")
        var raw_glb = doc.text(doc.object_get(args_node, "glb_path"), "") if args_node >= 0 else String("")
        var mesh_preset = doc.text(doc.object_get(args_node, "mesh_preset"), "sphere") if args_node >= 0 else String("sphere")
        var w = max(16, min(128, doc.integer(doc.object_get(args_node, "width"), 32) if args_node >= 0 else 32))
        var h = max(16, min(128, doc.integer(doc.object_get(args_node, "height"), 32) if args_node >= 0 else 32))
        var iters = max(2, min(64, doc.integer(doc.object_get(args_node, "iters"), 12) if args_node >= 0 else 12))
        var use_6dof = doc.boolean(doc.object_get(args_node, "perspective_6dof"), True) if args_node >= 0 else True
        var auto_seed = doc.boolean(doc.object_get(args_node, "auto_seed_camera"), True) if args_node >= 0 else True
        var fit_mesh = NativeMesh()
        if raw_glb.byte_length() > 0:
            try:
                var safe_g = _sanitize_workspace_path(workspace_root, raw_glb, allow_root_dir=False)
                var mdl = load_native_glb(safe_g)
                if len(mdl.meshes) > 0:
                    fit_mesh = merge_native_model_meshes(mdl)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        elif mesh_preset == "box":
            fit_mesh = proc_box(Float32(1.0), Float32(1.0), Float32(1.0))
        elif mesh_preset == "cylinder":
            fit_mesh = proc_cylinder(Float32(0.5), Float32(0.5), Float32(1.0), 16, True)
        else:
            fit_mesh = proc_sphere(Float32(0.6), 16, True)

        var init_p = ClosedLoopSceneParams()
        init_p.use_perspective_6dof = use_6dof
        init_p.center_x = Float32(w) * Float32(0.5)
        init_p.center_y = Float32(h) * Float32(0.5)
        init_p.radius_px = Float32(min(w, h)) * Float32(0.32)

        var ref_hdr = List[Float32]()
        var ref_mask = List[UInt8]()
        var used_image = False
        var camera_seeded = False
        var detected_lines = 0
        if raw_img.byte_length() > 0:
            try:
                var safe_i = _sanitize_workspace_path(workspace_root, raw_img, allow_root_dir=False)
                var raw_b = read_bytes(safe_i)
                var img = decode_image_auto(raw_b, maximum_size=256)
                if not img.valid or img.width <= 0 or img.height <= 0 or len(img.pixels) < img.width * img.height:
                    return (True, True, '{"ok":false,"error":"invalid image_path (expected PNG/JPEG)"}')
                if auto_seed:
                    var full_rgba = List[UInt8](capacity=img.width * img.height * 4)
                    for pi in range(img.width * img.height):
                        var px = img.pixels[pi]
                        full_rgba.append(UInt8((px >> 16) & 255))
                        full_rgba.append(UInt8((px >> 8) & 255))
                        full_rgba.append(UInt8(px & 255))
                        full_rgba.append(UInt8((px >> 24) & 255))
                    var seeded = seed_closed_loop_params_from_image(full_rgba, img.width, img.height, init_p)
                    camera_seeded = seeded[0]
                    detected_lines = seeded[3]
                    if seeded[0]:
                        init_p = seeded[1]
                        init_p.use_perspective_6dof = use_6dof
                w = max(16, min(128, img.width))
                h = max(16, min(128, img.height))
                init_p.center_x = Float32(w) * Float32(0.5)
                init_p.center_y = Float32(h) * Float32(0.5)
                init_p.radius_px = Float32(min(w, h)) * Float32(0.32)
                var hm = prepare_unrender_reference_hdr_mask_from_argb(
                    img.pixels,
                    img.width,
                    img.height,
                    w,
                    h,
                    bg_l1_threshold=18,
                    alpha_threshold=16,
                )
                ref_hdr = hm[0].copy()
                ref_mask = hm[1].copy()
                used_image = True
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        if not used_image:
            # Synthesize deterministic shifted ground-truth target so closed-loop fit measurably reduces loss
            var gt_p = init_p
            gt_p.albedo_r = Float32(0.76)
            gt_p.albedo_g = Float32(0.34)
            gt_p.albedo_b = Float32(0.22)
            gt_p.roughness = Float32(0.35)
            gt_p.metallic = Float32(0.15)
            gt_p.cam_yaw_deg = Float32(6.0)
            var synth = render_closed_loop_hdr(fit_mesh, gt_p, w, h)
            ref_hdr = synth[0].copy()
            ref_mask = synth[1].copy()

        var fit = optimize_unrender_closed_loop(
            ref_hdr,
            ref_mask,
            w,
            h,
            init_p,
            iters=iters,
            mesh=fit_mesh,
            auto_seed_camera=auto_seed and not camera_seeded,
        )
        var applied_eid = -1
        if args_node >= 0:
            var target_eid = _resolve_entity_ref(studio, doc, args_node)
            if target_eid >= 0 and studio.is_alive_id(target_eid):
                var cur_e = studio.entities[target_eid].copy()
                cur_e.base_color = Vec3(fit.params.albedo_r, fit.params.albedo_g, fit.params.albedo_b)
                cur_e.roughness = fit.params.roughness
                cur_e.metallic = fit.params.metallic
                _ = studio.commit_node_edit(target_eid, cur_e^, "Unrender Fit Material")
                applied_eid = target_eid
        var res_j = (
            '{"ok":true,"width":' + String(w)
            + ',"height":' + String(h)
            + ',"iterations":' + String(fit.iterations)
            + ',"perspective_6dof":' + ("true" if use_6dof else "false")
            + ',"auto_seed_camera":' + ("true" if auto_seed else "false")
            + ',"camera_seeded":' + ("true" if camera_seeded else "false")
            + ',"detected_lines":' + String(detected_lines)
            + ',"used_image":' + ("true" if used_image else "false")
            + ',"initial_loss":' + _fmt_json_f64(Float64(fit.initial_loss))
            + ',"final_loss":' + _fmt_json_f64(Float64(fit.final_loss))
            + ',"initial_hdr_flip":' + _fmt_json_f64(Float64(fit.initial_hdr_flip))
            + ',"final_hdr_flip":' + _fmt_json_f64(Float64(fit.final_hdr_flip))
            + ',"final_chamfer_px":' + _fmt_json_f64(Float64(fit.final_chamfer_px))
            + ',"light_basis_rmse":' + _fmt_json_f64(Float64(fit.light_basis_rmse))
            + ',"albedo":[' + _fmt_json_f64(Float64(fit.params.albedo_r))
            + "," + _fmt_json_f64(Float64(fit.params.albedo_g))
            + "," + _fmt_json_f64(Float64(fit.params.albedo_b)) + "]"
            + ',"roughness":' + _fmt_json_f64(Float64(fit.params.roughness))
            + ',"metallic":' + _fmt_json_f64(Float64(fit.params.metallic))
            + ',"camera_eye":' + _fmt_vec3_json(fit.fitted_camera.eye)
            + ',"applied_entity_id":' + String(applied_eid) + "}"
        )
        return (True, False, res_j^)
    if tool_name == "render.certify_asset":
        var raw_glb = doc.text(doc.object_get(args_node, "glb_path"), "") if args_node >= 0 else String("")
        var preset = doc.text(doc.object_get(args_node, "preset"), "box") if args_node >= 0 else String("box")
        var asset_name = doc.text(doc.object_get(args_node, "name"), "") if args_node >= 0 else String("")
        var nbv_budget = max(2, min(16, doc.integer(doc.object_get(args_node, "nbv_budget"), 6) if args_node >= 0 else 6))
        var min_cov = Float32(doc.number(doc.object_get(args_node, "min_coverage"), 0.70) if args_node >= 0 else 0.70)
        var mesh: NativeMesh
        if raw_glb.byte_length() > 0:
            try:
                var safe_g = _sanitize_workspace_path(workspace_root, raw_glb, allow_root_dir=False)
                var mdl = load_native_glb(safe_g)
                if len(mdl.meshes) == 0:
                    return (True, True, '{"ok":false,"error":"GLB contains no meshes"}')
                mesh = merge_native_model_meshes(mdl)
                if asset_name.byte_length() == 0:
                    asset_name = raw_glb
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        else:
            if preset == "sphere":
                mesh = proc_sphere(Float32(0.5), 14, True)
            elif preset == "cylinder":
                mesh = proc_cylinder(Float32(0.45), Float32(0.45), Float32(1.0), 18, True)
            elif preset == "torus":
                mesh = proc_torus(Float32(0.5), Float32(0.16), 18, 10, True)
            else:
                mesh = proc_box(Float32(1.0), Float32(1.0), Float32(1.0))
            if asset_name.byte_length() == 0:
                asset_name = preset
        var cert = certify_asset(mesh, asset_name, nbv_budget=nbv_budget, min_coverage=min_cov)
        var cj = (
            '{"ok":true,"qa_passed":' + ("true" if cert.qa_passed else "false")
            + ',"asset_name":' + json_quote(cert.asset_name)
            + ',"vertex_count":' + String(cert.vertex_count)
            + ',"triangle_count":' + String(cert.triangle_count)
            + ',"boundary_edges":' + String(cert.boundary_edges)
            + ',"non_manifold_edges":' + String(cert.non_manifold_edges)
            + ',"is_watertight":' + ("true" if cert.is_watertight else "false")
            + ',"volume_m3":' + _fmt_json_f64(Float64(cert.volume_m3))
            + ',"resting_margin_m":' + _fmt_json_f64(Float64(cert.resting_margin_m))
            + ',"is_resting_stable":' + ("true" if cert.is_resting_stable else "false")
            + ',"nbv_view_count":' + String(cert.nbv_view_count)
            + ',"nbv_surface_coverage":' + _fmt_json_f64(Float64(cert.nbv_surface_coverage)) + "}"
        )
        return (True, False, cj^)
    # 5. render.capture_viewport (with `flip.mojo` perceptual error diff & workspace sandbox!)
    if tool_name == "render.capture_viewport":
        var raw_out_path = doc.text(doc.object_get(args_node, "output_path"), "build/mcp_capture.png")
        var raw_ref_path = doc.text(doc.object_get(args_node, "reference_path"), "")
        var req_w = max(64, min(MCP_MAX_CAPTURE_DIM, doc.integer(doc.object_get(args_node, "width"), 320)))
        var req_h = max(64, min(MCP_MAX_CAPTURE_DIM, doc.integer(doc.object_get(args_node, "height"), 180)))

        if not FlintStudioState._ascii_lower(raw_out_path).endswith(".png"):
            return (True, True, '{"ok":false,"error":"output_path must be a .png file"}')
        var out_path: String
        try:
            out_path = sanitize_output_path(workspace_root, raw_out_path)
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected output_path: " + String(e)) + "}")

        var ref_path = String("")
        if raw_ref_path.byte_length() > 0:
            try:
                ref_path = sanitize_output_path(workspace_root, raw_ref_path)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected reference_path: " + String(e)) + "}")

        var out_parent = parent_directory(out_path)
        if out_parent.byte_length() > 0 and out_parent != ".":
            _ = make_dirs(out_parent)

        var cap_w = req_w
        var cap_h = req_h
        var pixels: List[UInt32]

        if has_renderer and ren_ptr != 0:
            ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
            if ren.active:
                var prev_force_rb = ren.force_readback
                var prev_tsr_w = ren.tsr_history_weight
                ren.force_readback = True
                ren.tsr_history_weight = Float32(0.0)
                cap_w = ren.output_w
                cap_h = ren.output_h
                studio.render_editor_frame(cap_w, cap_h, mounted_packs=len(assets.mounts), mcp_clients=1)
                ren.flush_deferred_frame()
                ren.force_readback = prev_force_rb
                ren.tsr_history_weight = prev_tsr_w
                pixels = ren.readback_pixels()
            else:
                var cap_res = studio.render_viewport_capture(
                    req_w, req_h, suppress_stdio=suppress_stdio_on_gpu_init
                )
                cap_w = cap_res[0]
                cap_h = cap_res[1]
                pixels = cap_res[2].copy()
        else:
            var cap_res = studio.render_viewport_capture(
                req_w, req_h, suppress_stdio=suppress_stdio_on_gpu_init
            )
            cap_w = cap_res[0]
            cap_h = cap_res[1]
            pixels = cap_res[2].copy()

        var wrote = write_png(out_path, pixels, cap_w, cap_h)
        if not wrote:
            return (True, True, '{"ok":false,"error":"failed to write viewport PNG"}')

        var inline_img = doc.boolean(doc.object_get(args_node, "inline_image") if args_node >= 0 else -1, False)
        var attached_inline = False
        if inline_img:
            var png_bytes = encode_png(pixels, cap_w, cap_h)
            attached_inline = _attach_png_into(inline_png_out, png_bytes)

        var flip_val = Float64(-1.0)
        var has_flip = False
        if ref_path.byte_length() > 0:
            var ref_img = decode_png(read_bytes(ref_path), 4096)
            if ref_img.valid and ref_img.width == cap_w and ref_img.height == cap_h:
                flip_val = flip_mean(flip_error_map(pixels, ref_img.pixels, cap_w, cap_h))
                has_flip = True

        return (
            True,
            False,
            '{"ok":true,"output_path":' + json_quote(out_path)
            + ',"width":' + String(cap_w)
            + ',"height":' + String(cap_h)
            + ',"inline_image_attached":' + ("true" if attached_inline else "false")
            + ',"has_flip_diff":' + ("true" if has_flip else "false")
            + ',"flip_mean":' + _fmt_json_f64(max(Float64(0.0), flip_val)) + "}",
        )


    if tool_name == "render.capture_multiview":
        var mv_r = mcp_tool_render_capture_multiview(doc, args_node, workspace_root, suppress_stdio_on_gpu_init, inline_png_out, studio, assets, has_renderer, ren_ptr)
        return (True, mv_r[0], mv_r[1])

    # 6. render.inspect_gpu_frame
    if tool_name == "render.inspect_gpu_frame":
        var cpu_bytes = mem_total(W_CPU_LIVE)
        var vram_bytes = mem_total(W_VRAM_LIVE)
        if has_renderer and ren_ptr != 0:
            ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
            var passes = String("[")
            for pi in range(len(ren.render_graph.pass_timings)):
                if pi > 0:
                    passes += ","
                ref pt = ren.render_graph.pass_timings[pi]
                passes += '{"name":' + json_quote(pt.pass_name) + ',"gpu_ms":' + _fmt_json_f64(Float64(pt.gpu_ms)) + "}"
            passes += "]"
            return (
                True,
                False,
                '{"ok":true,"backend":"VULKAN-AAA","frame_index":' + String(ren.frame_index)
                + ',"total_gpu_ms":' + _fmt_json_f64(Float64(ren.render_graph.total_gpu_ms))
                + ',"aliasing_savings_ratio":' + _fmt_json_f64(Float64(ren.render_graph.aliasing_savings_ratio()))
                + ',"culled_meshlet_draws":' + String(ren.last_culled_meshlet_draws)
                + ',"cpu_live_bytes":' + String(cpu_bytes)
                + ',"vram_live_bytes":' + String(vram_bytes)
                + ',"passes":' + passes + "}",
            )
        return (
            True,
            False,
            '{"ok":true,"backend":"HEADLESS-STUDIO","build":' + json_quote(build_stamp())
            + ',"sim_tick":' + String(studio.sim_tick)
            + ',"streamed_bytes_total":' + String(assets.streamer.streamed_bytes_total)
            + ',"cpu_live_bytes":' + String(cpu_bytes)
            + ',"vram_live_bytes":' + String(vram_bytes) + "}",
        )


    # 13. render.configure_npr_cel
    if tool_name == "render.configure_npr_cel":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"render.configure_npr_cel requires PIE to be stopped (PIE is active)"}')
        var eid = doc.integer(doc.object_get(args_node, "entity_id"), -1)
        if eid < 0 or eid >= len(studio.entities) or not studio.entities[eid].alive:
            return (True, True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
        var nd = studio.entities[eid].copy()

        var mode_node = doc.object_get(args_node, "shading_mode")
        if mode_node >= 0:
            if doc.nodes[mode_node].kind == 3:
                var m_parsed = _shading_mode_from_string(doc.text(mode_node))
                if not m_parsed[0]:
                    return (True, True, '{"ok":false,"error":"shading_mode must be pbr, npr_cel, or stylized_vfx"}')
                nd.shading_mode = m_parsed[1]
            elif doc.nodes[mode_node].kind == 2:
                var mi = doc.integer(mode_node, -1)
                if mi < SHADING_PBR or mi > SHADING_STYLIZED_VFX:
                    return (True, True, '{"ok":false,"error":"shading_mode integer must be 0, 1, or 2"}')
                nd.shading_mode = mi
            else:
                return (True, True, '{"ok":false,"error":"invalid shading_mode type"}')
        elif nd.shading_mode == SHADING_PBR:
            var has_vfx_arg = (
                doc.object_get(args_node, "vfx_erosion") >= 0
                or doc.object_get(args_node, "vfx_scroll_speed") >= 0
                or doc.object_get(args_node, "vfx_core_color") >= 0
                or doc.object_get(args_node, "vfx_edge_color") >= 0
            )
            var has_cel_arg = (
                doc.object_get(args_node, "cel_shadow_tint") >= 0
                or doc.object_get(args_node, "cel_outline_width_px") >= 0
                or doc.object_get(args_node, "cel_outline_color") >= 0
                or doc.object_get(args_node, "cel_rim_color") >= 0
                or doc.object_get(args_node, "cel_hair_halo") >= 0
            )
            nd.shading_mode = SHADING_STYLIZED_VFX if (has_vfx_arg and not has_cel_arg) else SHADING_NPR_CEL

        var cst_node = doc.object_get(args_node, "cel_shadow_tint")
        if cst_node >= 0:
            var r_cst = _parse_vec3_arg(doc, cst_node, nd.cel_shadow_tint)
            if not r_cst[0]:
                return (True, True, '{"ok":false,"error":"invalid cel_shadow_tint"}')
            nd.cel_shadow_tint = r_cst[1]

        var cow_node = doc.object_get(args_node, "cel_outline_width_px")
        if cow_node >= 0:
            var cow_r = _parse_finite_f32_arg(doc, cow_node, nd.cel_outline_width_px)
            if not cow_r[0]:
                return (True, True, '{"ok":false,"error":"invalid cel_outline_width_px"}')
            nd.cel_outline_width_px = max(Float32(0.0), min(Float32(24.0), cow_r[1]))

        var coc_node = doc.object_get(args_node, "cel_outline_color")
        if coc_node >= 0:
            var r_coc = _parse_vec3_arg(doc, coc_node, nd.cel_outline_color)
            if not r_coc[0]:
                return (True, True, '{"ok":false,"error":"invalid cel_outline_color"}')
            nd.cel_outline_color = r_coc[1]

        var crc_node = doc.object_get(args_node, "cel_rim_color")
        if crc_node >= 0:
            var r_crc = _parse_vec3_arg(doc, crc_node, nd.cel_rim_color)
            if not r_crc[0]:
                return (True, True, '{"ok":false,"error":"invalid cel_rim_color"}')
            nd.cel_rim_color = r_crc[1]

        var chh_node = doc.object_get(args_node, "cel_hair_halo")
        if chh_node >= 0:
            var chh_r = _parse_finite_f32_arg(doc, chh_node, nd.cel_hair_halo)
            if not chh_r[0]:
                return (True, True, '{"ok":false,"error":"invalid cel_hair_halo"}')
            nd.cel_hair_halo = max(Float32(0.0), chh_r[1])

        var ver_node = doc.object_get(args_node, "vfx_erosion")
        if ver_node >= 0:
            var ver_r = _parse_finite_f32_arg(doc, ver_node, nd.vfx_erosion)
            if not ver_r[0]:
                return (True, True, '{"ok":false,"error":"invalid vfx_erosion"}')
            nd.vfx_erosion = max(Float32(0.0), min(Float32(1.0), ver_r[1]))

        var vss_node = doc.object_get(args_node, "vfx_scroll_speed")
        if vss_node >= 0:
            var vss_r = _parse_finite_f32_arg(doc, vss_node, nd.vfx_scroll_speed)
            if not vss_r[0]:
                return (True, True, '{"ok":false,"error":"invalid vfx_scroll_speed"}')
            nd.vfx_scroll_speed = vss_r[1]

        var vcc_node = doc.object_get(args_node, "vfx_core_color")
        if vcc_node >= 0:
            var r_vcc = _parse_vec3_arg(doc, vcc_node, nd.vfx_core_color)
            if not r_vcc[0]:
                return (True, True, '{"ok":false,"error":"invalid vfx_core_color"}')
            nd.vfx_core_color = r_vcc[1]

        var vec_node = doc.object_get(args_node, "vfx_edge_color")
        if vec_node >= 0:
            var r_vec = _parse_vec3_arg(doc, vec_node, nd.vfx_edge_color)
            if not r_vec[0]:
                return (True, True, '{"ok":false,"error":"invalid vfx_edge_color"}')
            nd.vfx_edge_color = r_vec[1]

        var ash_node = doc.object_get(args_node, "anim_step_hz")
        if ash_node >= 0:
            var ash_r = _parse_finite_f32_arg(doc, ash_node, nd.anim_step_hz)
            if not ash_r[0]:
                return (True, True, '{"ok":false,"error":"invalid anim_step_hz"}')
            nd.anim_step_hz = max(Float32(0.0), ash_r[1])

        var sms_node = doc.object_get(args_node, "smear_stretch")
        if sms_node >= 0:
            var sms_r = _parse_finite_f32_arg(doc, sms_node, nd.smear_stretch)
            if not sms_r[0]:
                return (True, True, '{"ok":false,"error":"invalid smear_stretch"}')
            nd.smear_stretch = max(Float32(0.55), min(Float32(3.2), sms_r[1]))

        var ckey = UInt64(max(0, doc.integer(doc.object_get(args_node, "coalesce_key"), 0)))
        _ = studio.commit_node_edit(eid, nd^, "MCP Configure NPR/VFX", ckey)
        ref ent_after = studio.entities[eid]
        return (
            True,
            False,
            '{"ok":true,"entity_id":' + String(eid)
            + ',"shading_mode":' + json_quote(_shading_mode_to_string(ent_after.shading_mode))
            + ',"shading_mode_id":' + String(ent_after.shading_mode)
            + ',"cel_outline_width_px":' + _fmt_json_f64(Float64(ent_after.cel_outline_width_px))
            + ',"vfx_erosion":' + _fmt_json_f64(Float64(ent_after.vfx_erosion))
            + ',"anim_step_hz":' + _fmt_json_f64(Float64(ent_after.anim_step_hz))
            + ',"smear_stretch":' + _fmt_json_f64(Float64(ent_after.smear_stretch))
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 14. render.trigger_post_fx
    if tool_name == "render.trigger_post_fx":
        if doc.boolean(doc.object_get(args_node, "clear"), False):
            studio.preview_impact_blend = Float32(0.0)
            studio.preview_impact_invert = False
            studio.preview_shockwave_active = False
            studio.preview_shockwave_radius = Float32(0.22)
            studio.stepped_clock.hitstop_remaining_sec = Float32(0.0)

        var ib_node = doc.object_get(args_node, "impact_blend")
        if ib_node >= 0:
            var ib_r = _parse_finite_f32_arg(doc, ib_node, studio.preview_impact_blend)
            if not ib_r[0]:
                return (True, True, '{"ok":false,"error":"invalid impact_blend"}')
            studio.preview_impact_blend = max(Float32(0.0), min(Float32(1.0), ib_r[1]))

        var ii_node = doc.object_get(args_node, "impact_invert")
        if ii_node >= 0 and doc.nodes[ii_node].kind == 1:
            studio.preview_impact_invert = doc.boolean(ii_node)

        var sa_node = doc.object_get(args_node, "shockwave_active")
        if sa_node >= 0 and doc.nodes[sa_node].kind == 1:
            studio.preview_shockwave_active = doc.boolean(sa_node)

        var sr_node = doc.object_get(args_node, "shockwave_radius")
        if sr_node >= 0:
            var sr_r = _parse_finite_f32_arg(doc, sr_node, studio.preview_shockwave_radius)
            if not sr_r[0]:
                return (True, True, '{"ok":false,"error":"invalid shockwave_radius"}')
            studio.preview_shockwave_radius = max(Float32(0.002), min(Float32(2.0), sr_r[1]))

        var hs_node = doc.object_get(args_node, "hitstop_sec")
        if hs_node >= 0:
            var hs_r = _parse_finite_f32_arg(doc, hs_node, Float32(0.0))
            if not hs_r[0]:
                return (True, True, '{"ok":false,"error":"invalid hitstop_sec"}')
            var hs_val = hs_r[1]
            if hs_val <= Float32(0.0):
                studio.stepped_clock.hitstop_remaining_sec = Float32(0.0)
            else:
                studio.stepped_clock.trigger_hitstop(hs_val)

        if has_renderer and ren_ptr != 0:
            ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
            if studio.preview_impact_blend > Float32(0.0):
                ren.set_impact_frame(
                    AaaImpactFrameParams(
                        blend=studio.preview_impact_blend,
                        invert_polarity=studio.preview_impact_invert,
                    )
                )
            else:
                ren.clear_impact_frame()
            if studio.preview_shockwave_active:
                ren.submit_shockwave(
                    AaaShockwaveRing(
                        center_u=Float32(0.5),
                        center_v=Float32(0.5),
                        radius_uv=studio.preview_shockwave_radius,
                    )
                )

        studio.invalidate_capture_cache()
        return (
            True,
            False,
            '{"ok":true,"impact_blend":' + _fmt_json_f64(Float64(studio.preview_impact_blend))
            + ',"impact_invert":' + ("true" if studio.preview_impact_invert else "false")
            + ',"shockwave_active":' + ("true" if studio.preview_shockwave_active else "false")
            + ',"shockwave_radius":' + _fmt_json_f64(Float64(studio.preview_shockwave_radius))
            + ',"hitstop_remaining_sec":' + _fmt_json_f64(Float64(studio.stepped_clock.hitstop_remaining_sec))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 32. render.set_atmosphere
    if tool_name == "render.set_atmosphere":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"render.set_atmosphere requires PIE to be stopped (PIE is active)"}')
        var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
        var prev_ids = studio.selected_entity_ids.copy()
        var prev_primary = studio.selected_entity_id
        var prev_anchor = studio.selection_anchor_id
        var prev_cam_pos = studio.cam_pos
        var prev_cam_target = studio.cam_target
        var prev_fov = studio.fov_y_deg
        var prev_env = studio.art_env.copy()

        var next_env = studio.art_env.copy()
        next_env.has_override = True

        var az_node = _art_first_arg_node(doc, args_node, "sun_azimuth", "sun_azimuth_deg", "azimuth")
        var el_node = _art_first_arg_node(doc, args_node, "sun_elevation", "sun_elevation_deg", "elevation")
        if az_node >= 0 or el_node >= 0:
            var cur_d = next_env.sun_dir.normalized()
            var rad_to_deg = Float32(57.29577951308232)
            var cur_el = Float32(25.0)
            var cur_az = Float32(45.0)
            if cur_d.length_squared() > Float32(1.0e-8):
                if isfinite(cur_d.y):
                    cur_el = max(
                        Float32(-85.0),
                        min(
                            Float32(89.5),
                            det_asin(max(Float32(-1.0), min(Float32(1.0), cur_d.y))) * rad_to_deg,
                        ),
                    )
                var horiz2 = cur_d.x * cur_d.x + cur_d.z * cur_d.z
                if horiz2 > Float32(1.0e-10) and isfinite(cur_d.x) and isfinite(cur_d.z):
                    cur_az = det_atan2(cur_d.z, cur_d.x) * rad_to_deg
                    if cur_az < Float32(0.0):
                        cur_az += Float32(360.0)
            var az_r = _parse_finite_f32_arg(doc, az_node, cur_az)
            var el_r = _parse_finite_f32_arg(doc, el_node, cur_el)
            if not (az_r[0] and el_r[0]):
                return (True, True, '{"ok":false,"error":"invalid sun_azimuth or sun_elevation"}')
            var deg_to_rad = Float32(0.017453292519943295)
            var az_rad = az_r[1] * deg_to_rad
            var el_rad = max(Float32(-85.0), min(Float32(89.5), el_r[1])) * deg_to_rad
            next_env.sun_dir = Vec3(
                det_cos(el_rad) * det_cos(az_rad),
                det_sin(el_rad),
                det_cos(el_rad) * det_sin(az_rad),
            ).normalized()
            next_env.use_custom_sky_dome = False

        var si_node = _art_first_arg_node(doc, args_node, "sun_intensity", "intensity")
        var sc_node = _art_first_arg_node(doc, args_node, "sun_color")
        if si_node >= 0 or sc_node >= 0:
            var base_sc = Vec3(1.0, 0.96, 0.88)
            if sc_node >= 0:
                var scr = _parse_vec3_arg(doc, sc_node, base_sc)
                if not scr[0] or scr[1].x < Float32(0.0) or scr[1].y < Float32(0.0) or scr[1].z < Float32(0.0):
                    return (True, True, '{"ok":false,"error":"invalid sun_color"}')
                base_sc = scr[1]
            elif next_env.sun_radiance.length_squared() > Float32(1.0e-6):
                var m_comp = max(Float32(1.0e-4), max(next_env.sun_radiance.x, max(next_env.sun_radiance.y, next_env.sun_radiance.z)))
                base_sc = next_env.sun_radiance * (Float32(1.0) / m_comp)
            var def_si = Float32(3.2)
            if si_node < 0:
                var cur_mag = max(next_env.sun_radiance.x, max(next_env.sun_radiance.y, next_env.sun_radiance.z))
                if isfinite(cur_mag) and cur_mag > Float32(1.0e-6):
                    def_si = cur_mag
            var sir = _parse_finite_f32_arg(doc, si_node, def_si)
            if not sir[0] or sir[1] < Float32(0.0):
                return (True, True, '{"ok":false,"error":"sun_intensity must be non-negative"}')
            next_env.sun_radiance = base_sc * sir[1]
            next_env.solar_intensity = max(Float32(0.05), sir[1] * Float32(1.8))

        var fog_node = _art_first_arg_node(doc, args_node, "fog_density", "density", "fog")
        if fog_node >= 0:
            var fr = _parse_finite_f32_arg(doc, fog_node, next_env.fog_density)
            if not fr[0] or fr[1] < Float32(0.0):
                return (True, True, '{"ok":false,"error":"fog_density must be non-negative"}')
            next_env.fog_density = min(Float32(2.0), fr[1])
            next_env.enable_froxel_fog = next_env.fog_density > Float32(0.0)

        var fhf_node = _art_first_arg_node(doc, args_node, "fog_height_falloff")
        if fhf_node >= 0:
            var fhfr = _parse_finite_f32_arg(doc, fhf_node, next_env.fog_height_falloff)
            if not fhfr[0] or fhfr[1] < Float32(0.0):
                return (True, True, '{"ok":false,"error":"fog_height_falloff must be non-negative"}')
            next_env.fog_height_falloff = fhfr[1]

        var fal_node = _art_first_arg_node(doc, args_node, "fog_albedo")
        if fal_node >= 0:
            var falr = _parse_vec3_arg(doc, fal_node, next_env.fog_albedo)
            if not falr[0]:
                return (True, True, '{"ok":false,"error":"invalid fog_albedo"}')
            next_env.fog_albedo = Vec3(
                max(Float32(0.0), min(Float32(1.0), falr[1].x)),
                max(Float32(0.0), min(Float32(1.0), falr[1].y)),
                max(Float32(0.0), min(Float32(1.0), falr[1].z)),
            )

        var exp_node = _art_first_arg_node(doc, args_node, "exposure")
        if exp_node >= 0:
            var er = _parse_finite_f32_arg(doc, exp_node, next_env.exposure)
            if not er[0] or er[1] <= Float32(0.0):
                return (True, True, '{"ok":false,"error":"exposure must be positive"}')
            next_env.exposure = max(Float32(0.05), min(Float32(16.0), er[1]))

        var ibl_node = _art_first_arg_node(doc, args_node, "ibl_intensity", "ambient_intensity")
        if ibl_node >= 0:
            var ir = _parse_finite_f32_arg(doc, ibl_node, next_env.ibl_intensity)
            if not ir[0] or ir[1] < Float32(0.0):
                return (True, True, '{"ok":false,"error":"ibl_intensity must be non-negative"}')
            next_env.ibl_intensity = min(Float32(10.0), ir[1])

        var blm_node = _art_first_arg_node(doc, args_node, "bloom_intensity", "bloom")
        if blm_node >= 0:
            var br = _parse_finite_f32_arg(doc, blm_node, next_env.bloom_intensity)
            if not br[0] or br[1] < Float32(0.0):
                return (True, True, '{"ok":false,"error":"bloom_intensity must be non-negative"}')
            next_env.bloom_intensity = min(Float32(4.0), br[1])

        var trb_node = _art_first_arg_node(doc, args_node, "turbidity")
        if trb_node >= 0:
            var tr = _parse_finite_f32_arg(doc, trb_node, next_env.turbidity)
            if not tr[0] or tr[1] < Float32(0.5):
                return (True, True, '{"ok":false,"error":"turbidity must be >= 0.5"}')
            next_env.turbidity = min(Float32(20.0), tr[1])
            next_env.use_custom_sky_dome = False

        var cld_node = _art_first_arg_node(doc, args_node, "cloud_coverage")
        if cld_node >= 0:
            var cr = _parse_finite_f32_arg(doc, cld_node, next_env.cloud_coverage)
            if not cr[0] or cr[1] < Float32(0.0) or cr[1] > Float32(1.0):
                return (True, True, '{"ok":false,"error":"cloud_coverage must be in [0, 1]"}')
            next_env.cloud_coverage = cr[1]

        var st_node = _art_first_arg_node(doc, args_node, "star_intensity")
        if st_node >= 0:
            var str_r = _parse_finite_f32_arg(doc, st_node, next_env.star_intensity)
            if not str_r[0] or str_r[1] < Float32(0.0):
                return (True, True, '{"ok":false,"error":"star_intensity must be non-negative"}')
            next_env.star_intensity = str_r[1]

        var aer_node = _art_first_arg_node(doc, args_node, "aerial_perspective")
        if aer_node >= 0:
            if doc.nodes[aer_node].kind != 1:
                return (True, True, '{"ok":false,"error":"aerial_perspective must be boolean"}')
            next_env.enable_aerial = doc.boolean(aer_node, True)

        var rn_node = _art_first_arg_node(doc, args_node, "rain_intensity")
        if rn_node >= 0:
            var rnr = _parse_finite_f32_arg(doc, rn_node, next_env.rain_intensity)
            if not rnr[0] or rnr[1] < Float32(0.0):
                return (True, True, '{"ok":false,"error":"rain_intensity must be non-negative"}')
            next_env.rain_intensity = min(Float32(4.0), rnr[1])
            next_env.enable_gpu_rain = next_env.rain_intensity > Float32(0.0)

        var wet_node = _art_first_arg_node(doc, args_node, "wetness")
        if wet_node >= 0:
            var wr = _parse_finite_f32_arg(doc, wet_node, next_env.weather_wetness)
            if not wr[0] or wr[1] < Float32(0.0):
                return (True, True, '{"ok":false,"error":"wetness must be non-negative"}')
            next_env.weather_wetness = min(Float32(1.0), wr[1])

        var s_dir = next_env.sun_dir
        var s_rad = next_env.sun_radiance
        var s_ibl = next_env.ibl_intensity
        var s_exp = next_env.exposure
        var s_turb = next_env.turbidity
        studio.art_env = next_env^
        studio._upsert_environment_component(s_dir, s_rad, s_ibl, s_exp, s_turb)
        studio.apply_art_env_to_renderer()
        studio.invalidate_capture_cache()

        if record_undo:
            var aff = List[Int]()
            _art_record_art_tx(
                studio,
                -1,
                aff^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                prev_cam_pos,
                prev_cam_target,
                prev_fov,
                prev_env^,
                "Set Atmosphere",
            )
        return (
            True,
            False,
            '{"ok":true,"exposure":' + _fmt_json_f64(Float64(studio.art_env.exposure))
            + ',"fog_density":' + _fmt_json_f64(Float64(studio.art_env.fog_density))
            + ',"cloud_coverage":' + _fmt_json_f64(Float64(studio.art_env.cloud_coverage))
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 31. scene.set_mood
    if tool_name == "scene.set_mood":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"scene.set_mood requires PIE to be stopped (PIE is active)"}')
        var raw_mood = _art_first_str_arg5(doc, args_node, "mood", "preset", "name")
        if raw_mood.byte_length() == 0:
            return (True, True, '{"ok":false,"error":"mood preset name must be non-empty"}')
        var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
        var prev_ids = studio.selected_entity_ids.copy()
        var prev_primary = studio.selected_entity_id
        var prev_anchor = studio.selection_anchor_id
        var prev_cam_pos = studio.cam_pos
        var prev_cam_target = studio.cam_target
        var prev_fov = studio.fov_y_deg
        var prev_env = studio.art_env.copy()

        if not studio.apply_mood_preset(raw_mood, update_ecs=True):
            return (True, True, '{"ok":false,"error":' + json_quote("unknown mood preset: " + raw_mood) + "}")

        if record_undo:
            var aff = List[Int]()
            _art_record_art_tx(
                studio,
                -1,
                aff^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                prev_cam_pos,
                prev_cam_target,
                prev_fov,
                prev_env^,
                "Set Mood " + studio.art_env.mood_name,
            )
        return (
            True,
            False,
            '{"ok":true,"mood":' + json_quote(studio.art_env.mood_name)
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 21. material.assign
    if tool_name == "material.assign":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"material.assign requires PIE to be stopped (PIE is active)"}')
        var eid_parsed = _parse_strict_json_int(doc, doc.object_get(args_node, "entity_id"))
        if not eid_parsed[0]:
            return (True, True, '{"ok":false,"error":"integer entity_id is required"}')
        var eid = eid_parsed[1]
        if not studio.is_alive_id(eid):
            return (True, True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
        var raw_mat = _first_str_arg(doc, args_node, "material_path", "path", "asset_path")
        if raw_mat.byte_length() == 0:
            return (True, True, '{"ok":false,"error":"material_path string is required"}')
        var abs_mat: String
        var rel_mat: String
        try:
            var san_mat = _sanitize_workspace_rel_and_abs(workspace_root, raw_mat, allow_root_dir=False)
            abs_mat = san_mat[0]
            rel_mat = san_mat[1]
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected material_path: " + String(e)) + "}")
        if not FlintStudioState._ascii_lower(rel_mat).endswith(".flmat"):
            return (True, True, '{"ok":false,"error":"material_path must end with .flmat"}')

        var ls = _lstat_mode_uid(abs_mat)
        if not ls[0] or (ls[1] & _S_IFMT) != UInt32(0o100000):
            return (True, True, '{"ok":false,"error":"material file not found"}')
        var raw_bytes = read_bytes(abs_mat)
        if len(raw_bytes) == 0:
            return (True, True, '{"ok":false,"error":"empty material file"}')
        try:
            _ = load_flmat_bytes(raw_bytes)
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote("invalid .flmat payload: " + String(e)) + "}")

        if not studio._assign_flmat_to_entity(eid, rel_mat):
            return (True, True, '{"ok":false,"error":"failed to assign material"}')
        return (
            True,
            False,
            '{"ok":true,"entity_id":' + String(eid)
            + ',"material_path":' + json_quote(rel_mat)
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 34. material.create_procedural
    if tool_name == "material.create_procedural":
        var raw_preset = _art_first_str_arg5(doc, args_node, "preset", "pattern", "kind", "type")
        var preset = String(raw_preset.strip()).lower()
        var is_tex_pat = (
            preset == "wood_grain"
            or preset == "wood"
            or preset == "weathered_stone"
            or preset == "stone"
            or preset == "brushed_metal"
            or preset == "metal"
            or preset == "marble"
            or preset == "brick"
            or preset == "checker"
            or preset == "fbm"
            or preset == "ridged"
            or preset == "voronoi"
            or preset == "worley"
            or preset == "simplex"
            or preset == "simplex2d"
            or preset == "simplex3d"
            or preset == "gradient"
            or preset == "foliage"
        )
        var is_domain_mat = (
            preset == "pbr"
            or preset == "emissive"
            or preset == "glass"
            or preset == "frosted_glass"
            or preset == "toon"
            or preset == "cel"
            or preset == "subsurface"
            or preset == "sss"
            or preset == "iridescent"
            or preset == "clearcoat"
            or preset == "clay"
        )
        if not (is_tex_pat or is_domain_mat):
            return (True, True, '{"ok":false,"error":' + json_quote("unknown procedural material preset: " + raw_preset) + "}")

        var mat_name = _art_first_str_arg5(doc, args_node, "name", "id", "material_name")
        var col_node = _art_first_arg_node(doc, args_node, "color", "base_color")
        var col2_node = _art_first_arg_node(doc, args_node, "secondary_color")
        var rgh_node = _art_first_arg_node(doc, args_node, "roughness")
        var met_node = _art_first_arg_node(doc, args_node, "metallic")
        var op_node = _art_first_arg_node(doc, args_node, "opacity")
        var emi_vec_node = _art_first_arg_node(doc, args_node, "emissive")
        var emi_node = _art_first_arg_node(doc, args_node, "emissive_intensity", "intensity")
        var ior_node = _art_first_arg_node(doc, args_node, "ior")
        var thk_node = _art_first_arg_node(doc, args_node, "thickness")
        var cc_node = _art_first_arg_node(doc, args_node, "clearcoat")
        var sss_node = _art_first_arg_node(doc, args_node, "subsurface")
        var ts_node = _art_first_arg_node(doc, args_node, "tex_size")
        var sd_node = _art_first_arg_node(doc, args_node, "seed")
        var eid_node = _art_first_arg_node(doc, args_node, "entity_id")

        var target_eid = -1
        if eid_node >= 0:
            if studio.pie.mode != PIE_STOPPED:
                return (True, True, '{"ok":false,"error":"material.create_procedural with entity_id requires PIE to be stopped"}')
            var eid_p = _parse_strict_json_int(doc, eid_node)
            if not eid_p[0] or not studio.is_alive_id(eid_p[1]):
                return (True, True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
            target_eid = eid_p[1]

        var def_col = Vec3(0.75, 0.72, 0.68)
        var def_rgh = Float32(0.45)
        var def_met = Float32(0.0)
        if preset == "wood_grain" or preset == "wood":
            def_col = Vec3(0.68, 0.44, 0.24)
            def_rgh = Float32(0.55)
        elif preset == "weathered_stone" or preset == "stone":
            def_col = Vec3(0.48, 0.49, 0.46)
            def_rgh = Float32(0.82)
        elif preset == "brushed_metal" or preset == "metal":
            def_col = Vec3(0.82, 0.72, 0.46)
            def_rgh = Float32(0.24)
            def_met = Float32(0.92)
        elif preset == "marble":
            def_col = Vec3(0.88, 0.87, 0.85)
            def_rgh = Float32(0.22)
        elif preset == "brick":
            def_col = Vec3(0.66, 0.29, 0.22)
            def_rgh = Float32(0.78)
        elif preset == "foliage":
            def_col = Vec3(0.24, 0.56, 0.22)
            def_rgh = Float32(0.64)
        elif preset == "emissive":
            def_col = Vec3(1.0, 0.72, 0.28)
        elif preset == "glass":
            def_col = Vec3(0.90, 0.97, 1.0)
            def_rgh = Float32(0.04)
        elif preset == "frosted_glass":
            def_col = Vec3(0.84, 0.93, 0.98)
            def_rgh = Float32(0.28)

        var col_r = _parse_vec3_arg(doc, col_node, def_col)
        var col2_r = _parse_vec3_arg(doc, col2_node, Vec3(0.22, 0.26, 0.32))
        var rgh_r = _parse_finite_f32_arg(doc, rgh_node, def_rgh)
        var met_r = _parse_finite_f32_arg(doc, met_node, def_met)
        var op_r = _parse_finite_f32_arg(doc, op_node, Float32(0.10))
        var emi_r = _parse_finite_f32_arg(doc, emi_node, Float32(4.5))
        var has_emi_vec = False
        var emi_vec = Vec3(0.0, 0.0, 0.0)
        if emi_vec_node >= 0:
            if doc.nodes[emi_vec_node].kind == 4:
                var evr = _parse_vec3_arg(doc, emi_vec_node, Vec3(0.0, 0.0, 0.0))
                if not evr[0] or evr[1].x < Float32(0.0) or evr[1].y < Float32(0.0) or evr[1].z < Float32(0.0):
                    return (True, True, '{"ok":false,"error":"invalid emissive Vec3 in material.create_procedural"}')
                has_emi_vec = True
                emi_vec = evr[1]
            elif doc.nodes[emi_vec_node].kind == 2 and emi_node < 0:
                emi_r = _parse_finite_f32_arg(doc, emi_vec_node, Float32(4.5))
            else:
                return (True, True, '{"ok":false,"error":"invalid emissive parameter in material.create_procedural"}')
        var ior_r = _parse_finite_f32_arg(doc, ior_node, Float32(1.5))
        var thk_r = _parse_finite_f32_arg(doc, thk_node, Float32(0.45))
        var cc_r = _parse_finite_f32_arg(doc, cc_node, Float32(1.0))
        var sss_r = _parse_finite_f32_arg(doc, sss_node, Float32(0.65))
        if not (col_r[0] and col2_r[0] and rgh_r[0] and met_r[0] and op_r[0] and emi_r[0] and ior_r[0] and thk_r[0] and cc_r[0] and sss_r[0]):
            return (True, True, '{"ok":false,"error":"invalid numeric/color parameter in material.create_procedural"}')

        var eff_col = Vec3(
            max(Float32(0.0), min(Float32(1.0), col_r[1].x)),
            max(Float32(0.0), min(Float32(1.0), col_r[1].y)),
            max(Float32(0.0), min(Float32(1.0), col_r[1].z)),
        )
        var eff_col2 = Vec3(
            max(Float32(0.0), min(Float32(1.0), col2_r[1].x)),
            max(Float32(0.0), min(Float32(1.0), col2_r[1].y)),
            max(Float32(0.0), min(Float32(1.0), col2_r[1].z)),
        )
        var eff_rgh = max(Float32(0.02), min(Float32(1.0), rgh_r[1]))
        var eff_met = max(Float32(0.0), min(Float32(1.0), met_r[1]))
        var tex_sz = max(32, min(512, doc.integer(ts_node, 128)))
        var seed = doc.integer(sd_node, 0)

        var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return (True, True, '{"ok":false,"error":"ScalableRenderer unavailable"}')
        ref renderer = rend_opt.value()[unsafe_offset=0]

        var sm: StageMaterial
        var tex_uploaded_gpu = False
        if is_tex_pat:
            var canvas = TexCanvas(tex_sz, tex_sz)
            var c_u32 = _art_color_vec3_to_argb(eff_col)
            var c_dark = _art_color_vec3_to_argb(eff_col * Float32(0.45))
            var c_alt = _art_color_vec3_to_argb(eff_col2)
            if preset == "wood_grain" or preset == "wood":
                canvas.wood_grain(scale=Float32(6.0), rings=Float32(12.0), seed=seed, color_light=c_u32, color_dark=c_dark)
            elif preset == "marble":
                canvas.marble(scale=Float32(5.0), octaves=4, seed=seed, color_base=c_u32, color_vein=c_alt)
            elif preset == "brick":
                canvas.brick(rows=6, cols=4, mortar=Float32(0.08), brick_color=c_u32, mortar_color=c_alt, seed=seed)
            elif preset == "checker":
                canvas.checker(cell_px=max(4, tex_sz // 8), c0=c_u32, c1=c_alt)
            elif preset == "ridged" or preset == "weathered_stone" or preset == "stone":
                canvas.ridged(scale=Float32(5.0), octaves=4, seed=seed)
                var n_px = len(canvas.pixels)
                for pi in range(n_px):
                    var lum = Float32(canvas.pixels[pi] & UInt32(0xFF)) / Float32(255.0)
                    var tint = eff_col * (Float32(0.55) + lum * Float32(0.65))
                    canvas.pixels[pi] = _art_color_vec3_to_argb(tint)
            elif preset == "brushed_metal" or preset == "metal":
                canvas.simplex2d(scale=Float32(24.0), seed=seed)
                var n_px = len(canvas.pixels)
                for pi in range(n_px):
                    var row_v = Float32((pi // tex_sz) & 3) * Float32(0.04)
                    var lum = Float32(canvas.pixels[pi] & UInt32(0xFF)) / Float32(255.0)
                    var tint = eff_col * (Float32(0.75) + lum * Float32(0.30) + row_v)
                    canvas.pixels[pi] = _art_color_vec3_to_argb(tint)
            elif preset == "voronoi":
                canvas.voronoi(scale=Float32(6.0), seed=seed)
            elif preset == "worley":
                canvas.worley(scale=Float32(6.0), seed=seed)
            elif preset == "simplex" or preset == "simplex2d":
                canvas.simplex2d(scale=Float32(4.0), seed=seed)
            elif preset == "simplex3d":
                canvas.simplex3d(scale=Float32(4.0), seed=seed)
            elif preset == "gradient":
                canvas.gradient(color_a=eff_col, color_b=eff_col2)
            elif preset == "foliage":
                canvas.fbm(scale=Float32(8.0), octaves=4, seed=seed)
                var n_px = len(canvas.pixels)
                for pi in range(n_px):
                    var lum = Float32(canvas.pixels[pi] & UInt32(0xFF)) / Float32(255.0)
                    var tint = eff_col * (Float32(0.55) + lum * Float32(0.65))
                    canvas.pixels[pi] = _art_color_vec3_to_argb(tint)
            else:
                canvas.fbm(scale=Float32(4.5), octaves=4, seed=seed)
            var pbr = bake_pbr_maps(
                canvas,
                strength=Float32(2.0),
                roughness_base=eff_rgh,
                roughness_range=Float32(0.22),
                metallic=eff_met,
            )
            sm = mat_pbr(
                color=eff_col,
                roughness=eff_rgh,
                metallic=eff_met,
                albedo_tex=canvas,
                normal_tex=pbr.normal,
                rough_tex=pbr.orm,
            )
            if renderer.uses_vulkan() and renderer.gpu_slot[0]._has_bindless_capacity(3, 255):
                var s_alb = canvas.upload_albedo(renderer)
                var s_nrm = pbr.normal.upload_normal(renderer)
                var s_orm = pbr.orm.upload_orm(renderer)
                if s_alb >= 0:
                    sm.asset.set_albedo_slot(s_alb)
                if s_nrm >= 0:
                    sm.asset.set_normal_slot(s_nrm)
                if s_orm >= 0:
                    sm.asset.set_orm_slot(s_orm)
                tex_uploaded_gpu = True
        elif preset == "pbr":
            var pbr_cc = max(Float32(0.0), min(Float32(1.0), cc_r[1])) if cc_node >= 0 else Float32(0.0)
            var pbr_op = max(Float32(0.0), min(Float32(1.0), op_r[1])) if op_node >= 0 else Float32(1.0)
            sm = mat_pbr(
                color=eff_col,
                roughness=eff_rgh,
                metallic=eff_met,
                clearcoat=pbr_cc,
                opacity=pbr_op,
            )
            tex_uploaded_gpu = True
        elif preset == "emissive":
            if has_emi_vec:
                sm = mat_emissive(color=eff_col, intensity=Float32(1.0))
                sm.asset.emissive = Vec3(
                    max(Float32(0.0), min(Float32(1.0e6), emi_vec.x)),
                    max(Float32(0.0), min(Float32(1.0e6), emi_vec.y)),
                    max(Float32(0.0), min(Float32(1.0e6), emi_vec.z)),
                )
            else:
                sm = mat_emissive(color=eff_col, intensity=max(Float32(0.0), emi_r[1]))
            tex_uploaded_gpu = True
        elif preset == "glass" or preset == "frosted_glass":
            var op_v = (
                max(Float32(0.0), min(Float32(1.0), op_r[1]))
                if op_node >= 0
                else (Float32(0.22) if preset == "frosted_glass" else Float32(0.10))
            )
            sm = mat_glass(tint=eff_col, roughness=eff_rgh, ior=ior_r[1], thickness=thk_r[1], opacity=op_v)
            tex_uploaded_gpu = True
        elif preset == "toon" or preset == "cel":
            sm = mat_toon(color=eff_col, roughness=eff_rgh)
            tex_uploaded_gpu = True
        elif preset == "subsurface" or preset == "sss":
            sm = mat_subsurface(color=eff_col, strength=sss_r[1], roughness=eff_rgh)
            tex_uploaded_gpu = True
        elif preset == "iridescent":
            sm = mat_iridescent(color=eff_col, roughness=eff_rgh, metallic=eff_met)
            tex_uploaded_gpu = True
        elif preset == "clearcoat":
            sm = mat_clearcoat(color=eff_col, roughness=eff_rgh, clearcoat=cc_r[1], metallic=eff_met)
            tex_uploaded_gpu = True
        else:
            sm = mat_clay(color=eff_col, roughness=eff_rgh)
            tex_uploaded_gpu = True

        var mat_id: Int
        if sm.kind == STAGE_MAT_GLASS:
            mat_id = renderer.register_glass_material(sm.asset, sm.glass_params)
        elif sm.kind == STAGE_MAT_CEL:
            mat_id = renderer.register_cel_material(sm.asset, sm.cel_params)
        else:
            mat_id = renderer.register_material(sm.asset)
        sm.mat_id = mat_id

        if mat_name.byte_length() == 0:
            mat_name = "proc_mat_" + String(mat_id)
        studio.proc_materials[mat_name] = StudioCachedProcMaterial(
            mat_name, preset, mat_id, sm, tex_uploaded_gpu
        )

        if target_eid >= 0:
            var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var se = studio.resolve_entity(target_eid)
            if se.valid():
                var mr_opt = studio.app.world.get_ptr_mut[MeshRendererComponent](se)
                if mr_opt:
                    mr_opt.value()[].material_id = mat_id
                var mo_opt = studio.app.world.get_ptr_mut[MaterialOverrideComponent](se)
                if mo_opt:
                    mo_opt.value()[].base_color = sm.asset.base_color
                    mo_opt.value()[].roughness = sm.asset.roughness
                    mo_opt.value()[].metallic = sm.asset.metallic
                    mo_opt.value()[].emissive = sm.asset.emissive
                    mo_opt.value()[].opacity = sm.asset.opacity
                    mo_opt.value()[].clearcoat = sm.asset.clearcoat
                    mo_opt.value()[].enabled = False
                var st_opt = studio.app.world.get_ptr_mut[StudioStyleComponent](se)
                if st_opt:
                    st_opt.value()[].shading_mode = SHADING_NPR_CEL if sm.kind == STAGE_MAT_CEL else SHADING_PBR
            studio._sync_compat_view()
            if record_undo:
                var aff = List[Int]()
                aff.append(target_eid)
                studio._record_world_tx(
                    TX_PATCH_ENTITY,
                    target_eid,
                    aff^,
                    before_blob^,
                    prev_ids,
                    prev_primary,
                    prev_anchor,
                    "Assign Procedural Material " + mat_name,
                )

        studio.invalidate_capture_cache()
        return (
            True,
            False,
            '{"ok":true,"name":' + json_quote(mat_name)
            + ',"preset":' + json_quote(preset)
            + ',"material_id":' + String(mat_id)
            + ',"entity_id":' + String(target_eid)
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 35. light.spawn
    if tool_name == "light.spawn":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"light.spawn requires PIE to be stopped (PIE is active)"}')
        var kind_node = _art_first_arg_node(doc, args_node, "kind", "type", "light_type")
        var kind = String("point")
        if kind_node >= 0:
            if doc.nodes[kind_node].kind != 3:
                return (True, True, '{"ok":false,"error":"light kind must be a string (point, spot, sun)"}')
            kind = String(doc.text(kind_node, "").strip()).lower()
        if kind != "point" and kind != "spot" and kind != "sun" and kind != "directional":
            return (True, True, '{"ok":false,"error":' + json_quote("unknown light kind: " + kind) + "}")

        var pos_node = _art_first_arg_node(doc, args_node, "position", "pos")
        var tgt_node = _art_first_arg_node(doc, args_node, "target")
        var dir_node = _art_first_arg_node(doc, args_node, "direction")
        var col_node = _art_first_arg_node(doc, args_node, "color")
        var int_node = _art_first_arg_node(doc, args_node, "intensity")
        var rad_node = _art_first_arg_node(doc, args_node, "radius", "range")
        var in_node = _art_first_arg_node(doc, args_node, "inner_deg")
        var out_node = _art_first_arg_node(doc, args_node, "outer_deg", "cone_angle")
        var lname = _art_first_str_arg5(doc, args_node, "name")

        var p_res = _parse_vec3_arg(doc, pos_node, Vec3(0.0, 3.0, 0.0))
        var t_res = _parse_vec3_arg(doc, tgt_node, Vec3(0.0, 0.0, 0.0))
        var d_res = _parse_vec3_arg(doc, dir_node, Vec3(0.0, -1.0, 0.0))
        var c_res = _parse_vec3_arg(doc, col_node, Vec3(1.0, 0.95, 0.88))
        var i_res = _parse_finite_f32_arg(doc, int_node, Float32(12.0))
        var r_res = _parse_finite_f32_arg(doc, rad_node, Float32(12.0))
        var in_res = _parse_finite_f32_arg(doc, in_node, Float32(20.0))
        var out_res = _parse_finite_f32_arg(doc, out_node, Float32(35.0))
        if not (p_res[0] and t_res[0] and d_res[0] and c_res[0] and i_res[0] and r_res[0] and in_res[0] and out_res[0]):
            return (True, True, '{"ok":false,"error":"invalid numeric/vector argument in light.spawn"}')
        if i_res[1] < Float32(0.0):
            return (True, True, '{"ok":false,"error":"light intensity must be non-negative"}')
        if (kind == "point" or kind == "spot") and r_res[1] <= Float32(0.0):
            return (True, True, '{"ok":false,"error":"light radius must be positive"}')
        if c_res[1].x < Float32(0.0) or c_res[1].y < Float32(0.0) or c_res[1].z < Float32(0.0):
            return (True, True, '{"ok":false,"error":"light color components must be non-negative"}')

        var radiance = c_res[1] * i_res[1]
        if kind == "sun" or kind == "directional":
            var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var prev_cam_pos = studio.cam_pos
            var prev_cam_target = studio.cam_target
            var prev_fov = studio.fov_y_deg
            var prev_env = studio.art_env.copy()

            var sdir = d_res[1]
            if dir_node < 0 and (tgt_node >= 0 or pos_node >= 0):
                var dv = p_res[1] - t_res[1]
                if dv.length_squared() > Float32(1.0e-8):
                    sdir = dv
            if sdir.length_squared() <= Float32(1.0e-8):
                sdir = Vec3(0.45, 0.55, 0.65)
            sdir = sdir.normalized()
            studio.art_env.has_override = True
            studio.art_env.sun_dir = sdir
            studio.art_env.sun_radiance = radiance
            studio.art_env.use_custom_sky_dome = False
            studio._upsert_environment_component(
                sdir, radiance, studio.art_env.ibl_intensity, studio.art_env.exposure, studio.art_env.turbidity
            )
            studio.apply_art_env_to_renderer()
            studio.invalidate_capture_cache()
            if record_undo:
                var aff = List[Int]()
                _art_record_art_tx(
                    studio,
                    -1,
                    aff^,
                    before_blob^,
                    prev_ids,
                    prev_primary,
                    prev_anchor,
                    prev_cam_pos,
                    prev_cam_target,
                    prev_fov,
                    prev_env^,
                    "Spawn Sun Light",
                )
            return (
                True,
                False,
                '{"ok":true,"kind":"sun","entity_id":-1,"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
        var prev_ids = studio.selected_entity_ids.copy()
        var prev_primary = studio.selected_entity_id
        var prev_anchor = studio.selection_anchor_id

        var e = studio.app.world.spawn_empty()
        studio.bump_scene_version()
        var eid = Int(e.index)
        if lname.byte_length() == 0:
            lname = ("SpotLight_" if kind == "spot" else "PointLight_") + String(eid)
        var lt = LocalTransform(p_res[1], Quat.identity(), Vec3(1.0, 1.0, 1.0))
        var gt = GlobalTransform.from_local(lt)
        _ = studio.app.world.insert[LocalTransform](e, lt)
        _ = studio.app.world.insert[GlobalTransform](e, gt.copy())
        _ = studio.app.world.insert[PrevGlobalTransform](e, PrevGlobalTransform(gt^))
        _ = studio.app.world.insert[StudioEntityMetaComponent](
            e,
            StudioEntityMetaComponent(
                name=lname,
                collider_kind=COLLIDER_NONE,
                collider_half_extents=Vec3(0.25, 0.25, 0.25),
            ),
        )
        _ = studio.app.world.insert[StudioStyleComponent](e, StudioStyleComponent())
        if kind == "spot":
            var sdir = d_res[1]
            if tgt_node >= 0:
                var tv = t_res[1] - p_res[1]
                if tv.length_squared() > Float32(1.0e-8):
                    sdir = tv
            if sdir.length_squared() <= Float32(1.0e-8):
                sdir = Vec3(0.0, -1.0, 0.0)
            sdir = sdir.normalized()
            var out_d = max(Float32(1.0), min(Float32(89.0), out_res[1]))
            var in_d = max(Float32(1.0), min(out_d, in_res[1]))
            _ = studio.app.world.insert[SpotLightComponent](
                e,
                SpotLightComponent(
                    radiance=radiance,
                    range=r_res[1],
                    inner_deg=in_d,
                    outer_deg=out_d,
                    direction=sdir,
                    enabled=True,
                ),
            )
        else:
            _ = studio.app.world.insert[PointLightComponent](
                e, PointLightComponent(radiance=radiance, radius=r_res[1], enabled=True)
            )
        studio._sync_ecs_and_physics()
        studio._sync_compat_view()
        studio.invalidate_capture_cache()
        if record_undo:
            var aff = List[Int]()
            aff.append(eid)
            studio._record_world_tx(
                TX_SPAWN_ENTITY,
                eid,
                aff^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                "Spawn " + lname,
            )
        return (
            True,
            False,
            '{"ok":true,"kind":' + json_quote(kind)
            + ',"entity_id":' + String(eid)
            + ',"editor_id":' + String(studio.editor_id_of(eid))
            + ',"name":' + json_quote(lname)
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 36. camera.set_view
    if tool_name == "camera.set_view":
        var eye_node = _art_first_arg_node(doc, args_node, "eye", "position", "pos")
        var tgt_node = _art_first_arg_node(doc, args_node, "target", "look_at", "center")
        var fov_node = _art_first_arg_node(doc, args_node, "fov_deg", "fov")

        var eye_r = _parse_vec3_arg(doc, eye_node, studio.cam_pos)
        var tgt_r = _parse_vec3_arg(doc, tgt_node, studio.cam_target)
        var fov_r = _parse_finite_f32_arg(doc, fov_node, studio.fov_y_deg)
        if not (eye_r[0] and tgt_r[0] and fov_r[0]):
            return (True, True, '{"ok":false,"error":"invalid eye/target/fov_deg argument"}')
        if (tgt_r[1] - eye_r[1]).length_squared() <= Float32(1.0e-8):
            return (True, True, '{"ok":false,"error":"camera eye and target must not be coincident"}')
        if fov_r[1] < Float32(10.0) or fov_r[1] > Float32(150.0):
            return (True, True, '{"ok":false,"error":"fov_deg must be in [10, 150]"}')

        var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
        var prev_ids = studio.selected_entity_ids.copy()
        var prev_primary = studio.selected_entity_id
        var prev_anchor = studio.selection_anchor_id
        var prev_cam_pos = studio.cam_pos
        var prev_cam_target = studio.cam_target
        var prev_fov = studio.fov_y_deg
        var prev_env = studio.art_env.copy()

        studio.fov_y_deg = fov_r[1]
        studio.look_at(eye_r[1], tgt_r[1])
        studio._sync_art_camera_to_render_plugin()
        studio.invalidate_capture_cache()

        if record_undo:
            var aff = List[Int]()
            _art_record_art_tx(
                studio,
                -1,
                aff^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                prev_cam_pos,
                prev_cam_target,
                prev_fov,
                prev_env^,
                "Set Camera View",
            )
        return (
            True,
            False,
            '{"ok":true,"eye":' + _fmt_vec3_json(studio.cam_pos)
            + ',"target":' + _fmt_vec3_json(studio.cam_target)
            + ',"fov_deg":' + _fmt_json_f64(Float64(studio.fov_y_deg))
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 8. procedural.generate_asset (strictly sandboxed inside `workspace_root`)
    if tool_name == "procedural.generate_asset":
        var preset = doc.text(doc.object_get(args_node, "preset"), "material_orb")
        var raw_out_glb = doc.text(doc.object_get(args_node, "output_glb_path"), "")
        var seed = max(1, doc.integer(doc.object_get(args_node, "seed"), 1))
        var do_spawn = doc.boolean(doc.object_get(args_node, "spawn_in_scene"), False)
        if do_spawn and studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"procedural.generate_asset with spawn_in_scene=true requires PIE to be stopped (PIE is active)"}')
        var pos_r = _parse_vec3_arg(doc, doc.object_get(args_node, "position"), Vec3(0.0, 0.0, 0.0))
        if not pos_r[0]:
            return (True, True, '{"ok":false,"error":"invalid position"}')

        var abs_glb = String("")
        var rel_glb = String("")
        if raw_out_glb.byte_length() > 0:
            try:
                var san = _sanitize_workspace_rel_and_abs(workspace_root, raw_out_glb, allow_root_dir=False)
                abs_glb = san[0]
                rel_glb = san[1]
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected output_glb_path: " + String(e)) + "}")
            var pdir = parent_directory(abs_glb)
            if pdir.byte_length() > 0 and pdir != ".":
                _ = make_dirs(pdir)

        var mdl = generate_procedural_forge_model(preset, seed)
        var v_sum = 0
        var t_sum = 0
        for mi in range(len(mdl.meshes)):
            v_sum += mdl.meshes[mi].vertex_count()
            t_sum += len(mdl.meshes[mi].indices) // 3
        var glb_bytes = encode_native_glb(mdl)
        if abs_glb.byte_length() > 0:
            if not write_bytes(abs_glb, glb_bytes):
                return (True, True, '{"ok":false,"error":"failed to write procedural GLB"}')

        var uploaded_mesh_id = 0
        var uploaded_mat_id = -1
        var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            var cache_key = preset + "#" + String(seed)
            var cached_idx = -1
            for ci in range(len(proc_mesh_cache_keys)):
                if proc_mesh_cache_keys[ci] == cache_key:
                    cached_idx = ci
                    break
            if cached_idx >= 0:
                uploaded_mesh_id = proc_mesh_cache_mesh_ids[cached_idx]
                uploaded_mat_id = proc_mesh_cache_mat_ids[cached_idx]
            else:
                var up = rend_opt.value()[unsafe_offset=0].upload_native_model(
                    mdl, build_lods=False, upload_skinned=False
                )
                if len(up.mesh_entries) > 0:
                    uploaded_mesh_id = up.mesh_entries[0].mesh_id
                if len(up.material_ids) > 0:
                    uploaded_mat_id = up.material_ids[0]
                if len(proc_mesh_cache_keys) < 64:
                    proc_mesh_cache_keys.append(cache_key)
                    proc_mesh_cache_mesh_ids.append(uploaded_mesh_id)
                    proc_mesh_cache_mat_ids.append(uploaded_mat_id)

        var mesh_ref = (
            AssetRef.from_path(rel_glb, ASSET_KIND_MESH)
            if rel_glb.byte_length() > 0
            else AssetRef()
        )
        var spawned_id = -1
        if do_spawn:
            spawned_id = studio.spawn_entity(
                "Proc_" + preset,
                position=pos_r[1],
                mesh_id=uploaded_mesh_id,
                record_undo=record_undo,
            )
            var se = studio.resolve_entity(spawned_id)
            if se.valid():
                var mr_opt = studio.app.world.get_ptr_mut[MeshRendererComponent](se)
                if mr_opt:
                    mr_opt.value()[].mesh_id = uploaded_mesh_id
                    if uploaded_mat_id >= 0:
                        mr_opt.value()[].material_id = uploaded_mat_id
                    if not mesh_ref.is_empty():
                        mr_opt.value()[].mesh_ref = mesh_ref.copy()
                studio._sync_ecs_and_physics()
                if len(studio.undo_stack) > 0:
                    studio.undo_stack[len(studio.undo_stack) - 1].after_world_blob = studio._capture_world_blob()

        if rel_glb.byte_length() > 0:
            studio.asset_browser_scanned = False
            if assets.loose_root.byte_length() == 0:
                assets.loose_root = workspace_root
            assets.index_loose_directory()

        return (
            True,
            False,
            '{"ok":true,"preset":' + json_quote(preset)
            + ',"vertex_count":' + String(v_sum)
            + ',"triangle_count":' + String(t_sum)
            + ',"glb_bytes":' + String(len(glb_bytes))
            + ',"mesh_id":' + String(uploaded_mesh_id)
            + ',"output_glb_path":' + json_quote(rel_glb)
            + ',"asset_ref":' + (mesh_ref.write_json() if not mesh_ref.is_empty() else String('""'))
            + ',"spawned_entity_id":' + String(spawned_id) + "}",
        )


    # 33. procedural.create_mesh
    if tool_name == "procedural.create_mesh":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"procedural.create_mesh requires PIE to be stopped (PIE is active)"}')
        var raw_shape = _art_first_str_arg5(doc, args_node, "shape", "primitive", "preset", "kind", "type")
        var shape = String(raw_shape.strip()).lower()
        if (
            shape != "box"
            and shape != "sphere"
            and shape != "icosahedron"
            and shape != "cylinder"
            and shape != "cone"
            and shape != "torus"
            and shape != "torus_knot"
            and shape != "capsule"
            and shape != "disc"
            and shape != "grid"
        ):
            return (True, True, '{"ok":false,"error":' + json_quote("unknown procedural shape: " + raw_shape) + "}")

        var ent_name = _art_first_str_arg5(doc, args_node, "name", "entity_name")
        if ent_name.byte_length() == 0:
            ent_name = "Proc_" + shape

        var pos_node = _art_first_arg_node(doc, args_node, "position", "pos")
        var rot_node = _art_first_arg_node(doc, args_node, "rotation")
        var scl_node = _art_first_arg_node(doc, args_node, "scale")
        var sz_node = _art_first_arg_node(doc, args_node, "size", "extents")
        var rad_node = _art_first_arg_node(doc, args_node, "radius")
        var min_rad_node = _art_first_arg_node(doc, args_node, "minor_radius")
        var hgt_node = _art_first_arg_node(doc, args_node, "height")
        var seg_node = _art_first_arg_node(doc, args_node, "segments")
        var bev_node = _art_first_arg_node(doc, args_node, "bevel")
        var sm_node = _art_first_arg_node(doc, args_node, "smooth")

        var p_res = _parse_vec3_arg(doc, pos_node, Vec3(0.0, 0.0, 0.0))
        var r_res = _parse_quat_arg(doc, rot_node, Quat(0.0, 0.0, 0.0, 1.0))
        var s_res = _parse_vec3_arg(doc, scl_node, Vec3(1.0, 1.0, 1.0))
        var sz_res = _art_parse_size_or_vec3(doc, sz_node, Vec3(1.0, 1.0, 1.0))
        if not (p_res[0] and r_res[0] and s_res[0] and sz_res[0]):
            return (True, True, '{"ok":false,"error":"invalid position/rotation/scale/size argument"}')
        if s_res[1].x <= Float32(0.0) or s_res[1].y <= Float32(0.0) or s_res[1].z <= Float32(0.0):
            return (True, True, '{"ok":false,"error":"scale components must be positive"}')

        var rad_r = _parse_finite_f32_arg(doc, rad_node, Float32(0.6) if shape == "torus" or shape == "torus_knot" else Float32(0.5))
        var min_rad_r = _parse_finite_f32_arg(doc, min_rad_node, Float32(0.22))
        var hgt_r = _parse_finite_f32_arg(doc, hgt_node, Float32(1.2))
        var bev_r = _parse_finite_f32_arg(doc, bev_node, Float32(0.0))
        if not (rad_r[0] and min_rad_r[0] and hgt_r[0] and bev_r[0]):
            return (True, True, '{"ok":false,"error":"invalid non-finite dimension argument"}')
        if rad_r[1] <= Float32(0.0) or min_rad_r[1] <= Float32(0.0) or hgt_r[1] <= Float32(0.0) or bev_r[1] < Float32(0.0):
            return (True, True, '{"ok":false,"error":"mesh dimensions must be positive"}')

        var segs = 24
        if seg_node >= 0:
            var si = _parse_strict_json_int(doc, seg_node)
            if not si[0] or si[1] < 3:
                return (True, True, '{"ok":false,"error":"segments must be an integer >= 3"}')
            segs = min(128, si[1])
        var smooth = True
        if sm_node >= 0:
            if doc.nodes[sm_node].kind != 1:
                return (True, True, '{"ok":false,"error":"smooth must be boolean"}')
            smooth = doc.boolean(sm_node, True)

        var mat_name = _art_first_str_arg5(doc, args_node, "material", "material_name")
        var bc_node = _art_first_arg_node(doc, args_node, "base_color", "color")
        var bc_res = _parse_vec3_arg(doc, bc_node, Vec3(0.78, 0.80, 0.84))
        var rg_res = _parse_finite_f32_arg(doc, _art_first_arg_node(doc, args_node, "roughness"), Float32(0.42))
        var mt_res = _parse_finite_f32_arg(doc, _art_first_arg_node(doc, args_node, "metallic"), Float32(0.08))
        if not (bc_res[0] and rg_res[0] and mt_res[0]):
            return (True, True, '{"ok":false,"error":"invalid material scalar/color argument"}')
        var spawn_in_scene = doc.boolean(doc.object_get(args_node, "spawn_in_scene"), True)

        var has_named_mat = mat_name.byte_length() > 0
        var resolved_mat_id = -1
        var resolved_col = Vec3(
            max(Float32(0.0), min(Float32(1.0), bc_res[1].x)),
            max(Float32(0.0), min(Float32(1.0), bc_res[1].y)),
            max(Float32(0.0), min(Float32(1.0), bc_res[1].z)),
        )
        var resolved_rgh = max(Float32(0.04), min(Float32(1.0), rg_res[1]))
        var resolved_met = max(Float32(0.0), min(Float32(1.0), mt_res[1]))
        var resolved_emissive = Vec3()
        var resolved_opacity = Float32(1.0)
        var resolved_cc = Float32(0.0)
        var resolved_is_cel = False

        if has_named_mat:
            var cm_opt = studio.proc_materials.get(mat_name)
            if not cm_opt:
                return (True, True, '{"ok":false,"error":' + json_quote("unknown procedural material: " + mat_name) + "}")
            ref cm = cm_opt.value()
            resolved_mat_id = cm.mat_id
            resolved_col = cm.stage_mat.asset.base_color
            resolved_rgh = cm.stage_mat.asset.roughness
            resolved_met = cm.stage_mat.asset.metallic
            resolved_emissive = cm.stage_mat.asset.emissive
            resolved_opacity = cm.stage_mat.asset.opacity
            resolved_cc = cm.stage_mat.asset.clearcoat
            resolved_is_cel = cm.stage_mat.kind == STAGE_MAT_CEL

        var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return (True, True, '{"ok":false,"error":"ScalableRenderer unavailable"}')
        ref renderer = rend_opt.value()[unsafe_offset=0]

        if resolved_mat_id < 0:
            var ma = MaterialAsset(base_color=resolved_col, roughness=resolved_rgh, metallic=resolved_met)
            resolved_mat_id = renderer.register_material(ma)

        var eff_sz = sz_res[1]
        if sz_node < 0 and rad_node >= 0:
            eff_sz = Vec3(rad_r[1] * Float32(2.0), rad_r[1] * Float32(2.0), rad_r[1] * Float32(2.0))

        var mesh_key = (
            "pm#" + shape
            + "#" + String(eff_sz.x) + "," + String(eff_sz.y) + "," + String(eff_sz.z)
            + "#" + String(rad_r[1]) + "," + String(min_rad_r[1]) + "," + String(hgt_r[1])
            + "#" + String(segs) + "," + String(bev_r[1]) + "," + ("1" if smooth else "0")
        )
        var mesh_id = -1
        for ci in range(len(proc_mesh_cache_keys)):
            if proc_mesh_cache_keys[ci] == mesh_key:
                mesh_id = proc_mesh_cache_mesh_ids[ci]
                break

        var v_cnt = 0
        var t_cnt = 0
        var he = Vec3(Float32(0.5), Float32(0.5), Float32(0.5))
        if mesh_id >= 0 and mesh_id < len(renderer.cpu_meshes):
            ref cm = renderer.cpu_meshes[mesh_id]
            v_cnt = cm.vertex_count()
            t_cnt = cm.triangle_count()
            var hr = max(Float32(0.15), cm.bounds_radius * Float32(0.7))
            he = Vec3(hr, hr, hr)
        else:
            var mesh: NativeMesh
            if shape == "box":
                mesh = proc_box(eff_sz.x, eff_sz.y, eff_sz.z, bevel=bev_r[1], smooth=smooth)
            elif shape == "sphere":
                mesh = proc_sphere(rad_r[1], segs=segs, smooth=smooth)
            elif shape == "icosahedron":
                mesh = proc_icosahedron(rad_r[1], detail=max(0, min(4, segs // 8)), smooth=smooth)
            elif shape == "cylinder":
                mesh = proc_cylinder(rad_r[1], rad_r[1], hgt_r[1], segs=segs, smooth=smooth)
            elif shape == "cone":
                mesh = proc_cone(rad_r[1], hgt_r[1], segs=segs, smooth=smooth)
            elif shape == "torus":
                mesh = proc_torus(rad_r[1], min_rad_r[1], segs=segs, sides=max(8, min(48, segs // 2)), smooth=smooth)
            elif shape == "torus_knot":
                mesh = proc_torus_knot(
                    p=2, q=3, major_r=rad_r[1], minor_r=min_rad_r[1], segs=max(48, segs * 2), sides=12, smooth=smooth
                )
            elif shape == "capsule":
                mesh = proc_capsule(rad_r[1], hgt_r[1], segs=segs, smooth=smooth)
            elif shape == "disc":
                mesh = proc_disc(rad_r[1], segs=segs, smooth=smooth)
            else:
                mesh = proc_grid(eff_sz.x, eff_sz.z, nx=max(2, min(64, segs)), nz=max(2, min(64, segs)), smooth=smooth)
            mesh.ensure_bounds()
            v_cnt = mesh.vertex_count()
            t_cnt = mesh.triangle_count()
            if v_cnt > 0:
                var min_x = mesh.positions[0]; var max_x = mesh.positions[0]
                var min_y = mesh.positions[1]; var max_y = mesh.positions[1]
                var min_z = mesh.positions[2]; var max_z = mesh.positions[2]
                for vi in range(1, v_cnt):
                    var px = mesh.positions[vi * 3 + 0]
                    var py = mesh.positions[vi * 3 + 1]
                    var pz = mesh.positions[vi * 3 + 2]
                    if px < min_x: min_x = px
                    if px > max_x: max_x = px
                    if py < min_y: min_y = py
                    if py > max_y: max_y = py
                    if pz < min_z: min_z = pz
                    if pz > max_z: max_z = pz
                he = Vec3(
                    max(Float32(0.05), (max_x - min_x) * Float32(0.5)),
                    max(Float32(0.05), (max_y - min_y) * Float32(0.5)),
                    max(Float32(0.05), (max_z - min_z) * Float32(0.5)),
                )
            mesh_id = renderer.register_mesh(mesh, resolved_mat_id, build_lods=False)
            if len(proc_mesh_cache_keys) < 64:
                proc_mesh_cache_keys.append(mesh_key)
                proc_mesh_cache_mesh_ids.append(mesh_id)
                proc_mesh_cache_mat_ids.append(resolved_mat_id)

        var spawned_eid = -1
        var spawned_ed_id = UInt64(0)
        if spawn_in_scene:
            var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id

            spawned_eid = studio.spawn_entity(
                name=ent_name,
                position=p_res[1],
                rotation=r_res[1],
                scale=s_res[1],
                collider_kind=COLLIDER_BOX,
                collider_half_extents=he,
                mass=Float32(0.0),
                base_color=resolved_col,
                roughness=resolved_rgh,
                metallic=resolved_met,
                mesh_id=mesh_id,
                record_undo=False,
            )
            var se = studio.resolve_entity(spawned_eid)
            if se.valid():
                var mr_opt = studio.app.world.get_ptr_mut[MeshRendererComponent](se)
                if mr_opt:
                    mr_opt.value()[].mesh_id = mesh_id
                    mr_opt.value()[].material_id = resolved_mat_id
                var mo_opt = studio.app.world.get_ptr_mut[MaterialOverrideComponent](se)
                if mo_opt:
                    mo_opt.value()[].base_color = resolved_col
                    mo_opt.value()[].roughness = resolved_rgh
                    mo_opt.value()[].metallic = resolved_met
                    mo_opt.value()[].emissive = resolved_emissive
                    mo_opt.value()[].opacity = resolved_opacity
                    mo_opt.value()[].clearcoat = resolved_cc
                    mo_opt.value()[].enabled = False
                var st_opt = studio.app.world.get_ptr_mut[StudioStyleComponent](se)
                if st_opt:
                    st_opt.value()[].shading_mode = SHADING_NPR_CEL if resolved_is_cel else SHADING_PBR
            studio._sync_compat_view()
            studio.invalidate_capture_cache()
            spawned_ed_id = studio.editor_id_of(spawned_eid)
            if record_undo:
                var aff = List[Int]()
                aff.append(spawned_eid)
                studio._record_world_tx(
                    TX_SPAWN_ENTITY,
                    spawned_eid,
                    aff^,
                    before_blob^,
                    prev_ids,
                    prev_primary,
                    prev_anchor,
                    "Create Mesh " + shape,
                )

        return (
            True,
            False,
            '{"ok":true,"entity_id":' + String(spawned_eid)
            + ',"editor_id":' + String(spawned_ed_id)
            + ',"name":' + json_quote(ent_name)
            + ',"shape":' + json_quote(shape)
            + ',"mesh_id":' + String(mesh_id)
            + ',"material_id":' + String(resolved_mat_id)
            + ',"vertex_count":' + String(v_cnt)
            + ',"triangle_count":' + String(t_cnt)
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )

    return (False, False, "")


# ============================================================================
# Extracted Procedural, Model-Source, Diff-Material & Neural Transition Tools (`#090`)
# ============================================================================

def _art_evaluate_agent_recipe(
    mut model_part_cache: ModelPartCache, source: String, resolution: Int
) raises -> ModelAssembly:
    if is_model_assembly(source):
        return evaluate_assembly_cached(source, resolution, 40, model_part_cache)
    return evaluate_model_source(source, resolution, 40)


def _art_model_proof(workspace_root: String, mut built: ModelAssembly, view: String) raises -> String:
    var encoded = encode_native_glb(built.model)
    var model = parse_native_glb(encoded)
    if len(model.meshes) != len(built.model.meshes) or len(model.nodes) != len(built.model.nodes):
        raise Error("candidate GLB could not be reopened for review")
    var png = render_model_contact_sheet(model) if view == "sheet" else render_model_material_preview(model)
    var path = "captures/model/" + revision_digest(png) + ".png"
    publish_revision_artifact(workspace_root, path, png)
    return path


@no_inline
def _art_model_declaration_call(
    workspace_root: String,
    mut model_part_cache: ModelPartCache,
    mode: String,
    doc: JsonDocument,
    args: Int,
    mut studio: FlintStudioState,
    target: Int,
    source: String,
    path: String,
    resolution: Int,
    revision: String,
    record_undo: Bool,
) raises -> Tuple[Bool, String]:
    if target < 0:
        raise Error("a named model operation requires target_editor_id")
    for name in doc.nodes[args].keys:
        if (
            name != "mode" and name != "target_editor_id" and name != "kind" and name != "key"
            and name != "offset" and name != "field" and name != "value" and name != "proof"
            and name != "expected_revision" and name != "preview_token" and name != "preview_revision"
            and name != "rebase_subject_revision"
        ):
            raise Error("unexpected named model argument: " + name)
    var kind = doc.text(doc.object_get(args, "kind"), "placement")
    var key = doc.text(doc.object_get(args, "key"))
    var offset = 0
    if doc.object_get(args, "offset") >= 0:
        var parsed = _parse_strict_json_int(doc, doc.object_get(args, "offset"))
        if not parsed[0] or parsed[1] < 0 or parsed[1] > 2048:
            raise Error("offset must be an integer in 0..2048")
        offset = parsed[1]
    if mode == "read" and not key and kind == "placement":
        var id = _parse_strict_json_int(doc, doc.object_get(args, "target_editor_id"))
        var picked = studio.resolve_entity(studio.slot_for_editor_id(UInt64(id[1])))
        key = studio.app.world.get_ptr[StudioModelSource](picked).value()[].key.copy()
    var decl = read_model_declaration(source, kind, key, offset, read_member=mode == "read")
    var identity = ',"kind":' + json_quote(kind) + ',"key":' + json_quote(key)
    var end = decl.body_end if kind == "part" else decl.start + decl.line.byte_length()
    if end < decl.start:
        raise Error("incomplete model declaration")
    var subject_revision = String(FlintStudioState._hash_str_u64(String(source[byte=decl.start:end])))
    var current = ',"revision":' + json_quote(revision) + ',"subject_revision":' + json_quote(subject_revision) + identity
    if mode == "read":
        return (False, '{"ok":true' + current + decl.evidence + "}")
    var field = doc.text(doc.object_get(args, "field"))
    var value = doc.object_get(args, "value")
    var expected = doc.text(doc.object_get(args, "expected_revision"))
    var proposed = doc.text(doc.object_get(args, "preview_revision"))
    var token = doc.text(doc.object_get(args, "preview_token"))
    if value < 0 or not expected:
        raise Error("patch requires field, value and expected_revision")
    var changed: String
    var next: String
    if field == "geometry":
        next = decl.geometry_edit(source, doc.text(value))
        changed = doc.text(value)
    else:
        changed = decl.edit(field, doc, value)
        next = String(source[byte=0:decl.start]) + changed + String(source[byte=decl.start + decl.line.byte_length():])
    var next_rev = String(FlintStudioState._hash_str_u64(String(resolution) + "\n" + path + "\n" + next))
    if mode == "preview_patch" and revision != expected and doc.text(doc.object_get(args, "rebase_subject_revision")) == subject_revision:
        expected = revision.copy()
    var signature = String(studio.editor_id_of(target)) + "|" + kind + "|" + key + "|" + field + "|" + json_text(doc, value) + "|" + expected + "|" + next_rev
    var receipt = String(FlintStudioState._hash_str_u64(signature))
    var commit = mode == "apply_patch"
    if commit and (not proposed or not token):
        raise Error("apply_patch requires preview_revision and preview_token from preview_patch")
    if revision != expected:
        if commit and revision == proposed and next == source and receipt == token:
            return (False, '{"ok":true,"already_applied":true' + current + "}")
        return (True, '{"ok":false,"error":"stale source revision"' + current + decl.evidence + "}")
    if commit and (proposed != next_rev or token != receipt):
        raise Error("preview does not match this patch")
    if commit and (studio.pie.mode != PIE_STOPPED or studio.agent_bus.time_travel_active):
        raise Error("exit play or time travel to apply a model patch")
    var built = evaluate_assembly_cached(next, resolution, 40, model_part_cache)
    studio.validate_agent_model_update(target, built.model)
    var evidence = ',"field":' + json_quote(field) + ',"after":' + json_quote(changed) + decl.evidence
    if doc.object_get(args, "proof") >= 0:
        if not record_undo:
            raise Error("request image evidence outside a scene batch")
        var proof = doc.text(doc.object_get(args, "proof"))
        if mode != "preview_patch" or (proof != "finish" and proof != "sheet"):
            raise Error("proof accepts finish or sheet on preview_patch")
        var before = _art_evaluate_agent_recipe(model_part_cache, source, resolution)
        var before_path = _art_model_proof(workspace_root, before, proof)
        var after_path = _art_model_proof(workspace_root, built, proof)
        evidence += ',"proof":{"before":' + json_quote(before_path) + ',"after":' + json_quote(after_path) + "}"
    var result = '{"ok":true' + identity + ',"base_revision":' + json_quote(revision) + ',"revision":' + json_quote(next_rev) + ',"preview_token":' + json_quote(receipt) + evidence + ',"reused_parts":' + String(built.cache_hits) + ',"total_parts":' + String(len(built.part_names)) + "}"
    if commit and source != next:
        _ = studio.apply_model_source(built.model, next, resolution, path, target, Vec3(), "", record_undo)
    return (False, result^)


@no_inline
def mcp_tool_model_source(
    workspace_root: String,
    mut model_part_cache: ModelPartCache,
    mode: String,
    doc: JsonDocument,
    args: Int,
    mut studio: FlintStudioState,
    record_undo: Bool,
) -> Tuple[Bool, String]:
    var scoped = mode == "read" or mode == "preview_patch" or mode == "apply_patch"
    if not scoped and mode != "inspect" and mode != "apply" and mode != "source":
        return (True, '{"ok":false,"error":"unknown model mode"}')
    var excluded: List[String] = ["ops", "preset", "spawn", "bounds_min", "bounds_max", "bake_weathering", "base_color"]
    for key in excluded:
        if doc.object_get(args, key) >= 0:
            return (True, '{"ok":false,"error":' + json_quote(String(key) + " conflicts with recipe mode") + "}")
    var target = -1
    var old_source = String("")
    var source_path = String("")
    var resolution = 32
    var old_revision = String("")
    if doc.object_get(args, "target_editor_id") >= 0:
        var id = _parse_strict_json_int(doc, doc.object_get(args, "target_editor_id"))
        if id[0] and id[1] > 0:
            var picked = studio.slot_for_editor_id(UInt64(id[1]))
            if studio.is_alive_id(picked) and studio.app.world.has[StudioModelSource](studio.resolve_entity(picked)):
                target = studio.model_root(picked)
        if target < 0:
            return (True, '{"ok":false,"error":"target_editor_id is not an editable model"}')
        ref saved = studio.app.world.get_ptr[StudioModelSource](studio.resolve_entity(target)).value()[]
        old_source = saved.source.copy()
        source_path = saved.source_path.copy()
        resolution = saved.resolution
        old_revision = String(FlintStudioState._hash_str_u64(String(resolution) + "\n" + source_path + "\n" + old_source))
    if scoped:
        try:
            return _art_model_declaration_call(
                workspace_root, model_part_cache, mode, doc, args, studio, target, old_source, source_path, resolution, old_revision, record_undo
            )
        except e:
            return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
    if mode == "source":
        if target < 0:
            return (True, '{"ok":false,"error":"source requires target_editor_id"}')
        return (
            False,
            '{"ok":true,"recipe":' + json_quote(old_source) + ',"recipe_path":' + json_quote(source_path)
            + ',"revision":' + json_quote(old_revision)
            + ',"editor_id":' + String(studio.editor_id_of(target)) + ',"resolution":' + String(resolution) + "}",
        )
    if mode == "apply":
        if studio.pie.mode != PIE_STOPPED or studio.agent_bus.time_travel_active:
            return (True, '{"ok":false,"error":"exit play or time travel to apply a model"}')
        var expected = doc.object_get(args, "expected_revision")
        if target >= 0 and (expected < 0 or doc.text(expected) != old_revision):
            return (True, '{"ok":false,"error":"stale or missing expected_revision","revision":' + json_quote(old_revision) + "}")
        if target < 0 and expected >= 0:
            return (True, '{"ok":false,"error":"expected_revision requires target_editor_id"}')
    var src_n = doc.object_get(args, "recipe")
    var path_n = doc.object_get(args, "recipe_path")
    if src_n >= 0 and path_n >= 0:
        return (True, '{"ok":false,"error":"choose recipe or recipe_path"}')
    if src_n < 0 and path_n < 0 and (mode == "apply" or target < 0):
        return (True, '{"ok":false,"error":"provide recipe or recipe_path"}')
    var source = doc.text(src_n) if src_n >= 0 else old_source.copy()
    if path_n >= 0:
        source_path = doc.text(path_n)
        if source_path.startswith("/") or not source_path.endswith(".flmodel"):
            return (True, '{"ok":false,"error":"expected a project-relative .flmodel path"}')
        var project = studio.project_root if studio.project_root else workspace_root
        var file = read_agent_file(project, source_path, 1024 * 1024)
        if file[0] != SAFE_FS_OK:
            return (True, '{"ok":false,"error":' + json_quote(file[2]) + "}")
        try:
            source = String(from_utf8=file[1].copy())
        except:
            return (True, '{"ok":false,"error":"recipe file must contain UTF-8 text"}')
    var res_n = doc.object_get(args, "resolution")
    if res_n >= 0:
        var value = _parse_strict_json_int(doc, res_n)
        if not value[0] or value[1] < 8 or value[1] > 96:
            return (True, '{"ok":false,"error":"resolution must be an integer in 8..96"}')
        resolution = value[1]
    var position = _parse_vec3_arg(doc, doc.object_get(args, "position"), Vec3())
    if not position[0] or (target >= 0 and doc.object_get(args, "position") >= 0):
        return (True, '{"ok":false,"error":"position is a three-vector for a new model"}')
    try:
        var built = _art_evaluate_agent_recipe(model_part_cache, source, resolution)
        var revision = String(FlintStudioState._hash_str_u64(String(resolution) + "\n" + source_path + "\n" + source))
        if mode == "inspect":
            var base = ',"expected_revision":' + json_quote(old_revision) if target >= 0 else String("")
            return (False, '{"ok":true,"report":' + built.report + ',"revision":' + json_quote(revision) + base + "}")
        var root = studio.apply_model_source(
            built.model, source, resolution, source_path, target, position[1],
            doc.text(doc.object_get(args, "name"), "Model"), record_undo,
        )
        return (
            False,
            '{"ok":true,"entity_id":' + String(root) + ',"editor_id":' + String(studio.editor_id_of(root))
            + ',"revision":' + json_quote(revision) + ',"report":' + built.report + "}",
        )
    except e:
        return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")


@no_inline
def mcp_tool_procedural_eval_sdf(
    workspace_root: String,
    mut model_part_cache: ModelPartCache,
    doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
    record_undo: Bool = True,
) -> Tuple[Bool, String]:
    var mode = doc.object_get(args_node, "mode")
    if mode >= 0:
        return mcp_tool_model_source(workspace_root, model_part_cache, doc.text(mode), doc, args_node, studio, record_undo)
    var recipe_n = doc.object_get(args_node, "recipe")
    var default_preset = String("recipe") if recipe_n >= 0 else String("arch")
    var preset = String(doc.text(doc.object_get(args_node, "preset") if args_node >= 0 else -1, default_preset).strip()).lower()
    var name = doc.text(doc.object_get(args_node, "name") if args_node >= 0 else -1, "")
    if name.byte_length() == 0:
        name = "Sdf_" + preset
    var res = max(8, min(40, doc.integer(doc.object_get(args_node, "resolution") if args_node >= 0 else -1, 32 if recipe_n >= 0 else 14)))
    var do_weather = doc.boolean(doc.object_get(args_node, "bake_weathering") if args_node >= 0 else -1, True)
    var do_spawn = doc.boolean(doc.object_get(args_node, "spawn") if args_node >= 0 else -1, True)
    var pos_r = _parse_vec3_arg(doc, doc.object_get(args_node, "position") if args_node >= 0 else -1, Vec3(0.0, 0.0, 0.0))
    var col_r = _parse_vec3_arg(doc, doc.object_get(args_node, "base_color") if args_node >= 0 else -1, Vec3(0.72, 0.68, 0.62))
    var bmin_r = _parse_vec3_arg(doc, doc.object_get(args_node, "bounds_min") if args_node >= 0 else -1, Vec3(-1.2, -1.2, -1.2))
    var bmax_r = _parse_vec3_arg(doc, doc.object_get(args_node, "bounds_max") if args_node >= 0 else -1, Vec3(1.2, 1.2, 1.2))
    if not (pos_r[0] and col_r[0] and bmin_r[0] and bmax_r[0]):
        return (True, '{"ok":false,"error":"invalid vector arguments for procedural.eval_sdf"}')

    var g = SdfGraph()
    var ops_n = doc.object_get(args_node, "ops") if args_node >= 0 else -1
    var cur_root = -1
    var bounds_min = bmin_r[1]
    var bounds_max = bmax_r[1]
    if recipe_n >= 0:
        if ops_n >= 0 or doc.object_get(args_node, "preset") >= 0:
            return (True, '{"ok":false,"error":"supply one of recipe, ops or preset"}')
        try:
            var recipe = parse_model_recipe(doc.text(recipe_n))
            var config = recipe.config(res)
            if doc.object_get(args_node, "bounds_min") < 0:
                bounds_min = config.bounds_min
            if doc.object_get(args_node, "bounds_max") < 0:
                bounds_max = config.bounds_max
            g = recipe.graph.copy()
        except e:
            return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
    elif ops_n >= 0 and doc.nodes[ops_n].kind == 4 and doc.array_size(ops_n) > 0:
        for oi in range(min(32, doc.array_size(ops_n))):
            var on = doc.at(ops_n, oi)
            if on < 0 or doc.nodes[on].kind != 5:
                continue
            var kind = String(doc.text(doc.object_get(on, "shape"), "sphere").strip()).lower()
            var op_k = String(doc.text(doc.object_get(on, "op"), "union").strip()).lower()
            var op_pos = _parse_vec3_arg(doc, doc.object_get(on, "pos"), Vec3(0.0, 0.0, 0.0))[1]
            var op_sz = _parse_vec3_arg(doc, doc.object_get(on, "size"), Vec3(0.5, 0.5, 0.5))[1]
            var rad = Float32(doc.number(doc.object_get(on, "radius"), 0.5))
            var sm = Float32(doc.number(doc.object_get(on, "smoothness"), 0.12))
            var nid: Int
            if kind == "box":
                nid = g.box(op_sz, op_pos)
            elif kind == "round_box":
                nid = g.round_box(op_sz, Float32(0.06), op_pos)
            elif kind == "cylinder":
                nid = g.cylinder(rad, max(Float32(0.1), op_sz.y), op_pos)
            elif kind == "torus":
                nid = g.torus(rad, max(Float32(0.05), rad * Float32(0.3)), op_pos)
            elif kind == "capsule":
                nid = g.capsule(op_pos - Vec3(0.0, op_sz.y, 0.0), op_pos + Vec3(0.0, op_sz.y, 0.0), rad)
            else:
                nid = g.sphere(rad, op_pos)
            if cur_root < 0:
                cur_root = nid
            elif op_k == "subtract":
                cur_root = g.subtract(cur_root, nid)
            elif op_k == "smooth_subtract":
                cur_root = g.smooth_subtract(cur_root, nid, sm)
            elif op_k == "intersect":
                cur_root = g.intersect(cur_root, nid)
            elif op_k == "smooth_union":
                cur_root = g.smooth_union(cur_root, nid, sm)
            else:
                cur_root = g.union(cur_root, nid)
        if cur_root >= 0:
            g.set_root(cur_root)
    else:
        if preset == "boulder":
            var s0 = g.sphere(Float32(0.65), Vec3(0.0, 0.0, 0.0))
            var s1 = g.sphere(Float32(0.45), Vec3(0.35, -0.1, 0.2))
            g.set_root(g.smooth_union(s0, s1, Float32(0.22)))
        elif preset == "lantern":
            var body = g.round_box(Vec3(0.42, 0.55, 0.42), Float32(0.06), Vec3(0.0, 0.0, 0.0))
            var core = g.sphere(Float32(0.38), Vec3(0.0, 0.0, 0.0))
            g.set_root(g.smooth_subtract(body, core, Float32(0.06)))
        elif preset == "crystal":
            var c0 = g.cone(Float32(0.42), Float32(1.1), Vec3(0.0, -0.5, 0.0))
            var c1 = g.sphere(Float32(0.45), Vec3(0.0, -0.35, 0.0))
            g.set_root(g.smooth_union(c0, c1, Float32(0.10)))
        else:
            var base = g.round_box(Vec3(0.68, 0.72, 0.36), Float32(0.08), Vec3(0.0, 0.0, 0.0))
            var hole = g.cylinder(Float32(0.34), Float32(0.9), Vec3(0.0, -0.15, 0.0))
            var hole_r = g.rotate(hole, Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(1.5707963)))
            g.set_root(g.smooth_subtract(base, hole_r, Float32(0.10)))

    var mesh = contour_sdf(g, SdfDcConfig.default(resolution=res, bounds_min=bounds_min, bounds_max=bounds_max))
    var v_cnt = mesh.vertex_count()
    var t_cnt = mesh.triangle_count()
    if v_cnt == 0 or t_cnt == 0:
        return (True, '{"ok":false,"error":"contour_sdf produced an empty mesh; check bounds/ops"}')

    var weathered = False
    if do_weather:
        var w_an = bake_weathering_masks(mesh, WeatheringConfig.default())
        weathered = len(w_an.edge_wear) == v_cnt

    var mesh_id = 0
    var mat_id = 0
    var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    if rend_opt:
        ref ren = rend_opt.value()[unsafe_offset=0]
        mat_id = ren.register_material(MaterialAsset(base_color=col_r[1], roughness=0.72, metallic=0.04))
        mesh_id = ren.register_mesh(mesh, mat_id, build_lods=False)

    var spawned_eid = -1
    var spawned_ed_id = UInt64(0)
    if do_spawn:
        var prev_sup = studio._suppress_undo_record
        studio._suppress_undo_record = not record_undo
        spawned_eid = studio.spawn_entity(
            name=name,
            position=pos_r[1],
            collider_half_extents=(bounds_max - bounds_min) * Float32(0.35),
            base_color=col_r[1],
            roughness=Float32(0.72),
            metallic=Float32(0.04),
            mesh_id=mesh_id,
            record_undo=record_undo,
        )
        studio._suppress_undo_record = prev_sup
        if spawned_eid >= 0:
            spawned_ed_id = studio.editor_id_of(spawned_eid)
        studio.invalidate_capture_cache()

    return (
        False,
        '{"ok":true,"name":' + json_quote(name)
        + ',"preset":' + json_quote(preset)
        + ',"node_count":' + String(g.node_count())
        + ',"vertex_count":' + String(v_cnt)
        + ',"triangle_count":' + String(t_cnt)
        + ',"weathered":' + ("true" if weathered else "false")
        + ',"mesh_id":' + String(mesh_id)
        + ',"entity_id":' + String(spawned_eid)
        + ',"editor_id":' + String(spawned_ed_id)
        + ',"undo_depth":' + String(len(studio.undo_stack))
        + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
    )


@no_inline
def mcp_tool_procedural_biome_scatter(
    doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
    record_undo: Bool = True,
) -> Tuple[Bool, String]:
    var seed = max(1, doc.integer(doc.object_get(args_node, "seed") if args_node >= 0 else -1, 42))
    var patch_sz = Float32(doc.number(doc.object_get(args_node, "patch_size") if args_node >= 0 else -1, 12.0))
    if not isfinite(patch_sz) or patch_sz < Float32(1.0):
        patch_sz = Float32(12.0)
    var do_spawn = doc.boolean(doc.object_get(args_node, "spawn_entities") if args_node >= 0 else -1, True)
    var spawn_cap = max(1, min(64, doc.integer(doc.object_get(args_node, "spawn_cap") if args_node >= 0 else -1, 24)))

    var surf_eid = _resolve_entity_ref(studio, doc, args_node, "surface_entity_id", "surface_editor_id")
    var surf_mesh = NativeMesh()
    var got_mesh = False
    if surf_eid >= 0 and studio.is_alive_id(surf_eid):
        var mid = studio.entities[surf_eid].mesh_id
        var rend_opt = studio.app.resources.get_ptr[ScalableRenderer]()
        if rend_opt and mid >= 0 and mid < len(rend_opt.value()[unsafe_offset=0].cpu_meshes):
            surf_mesh = rend_opt.value()[unsafe_offset=0].cpu_meshes[mid].copy()
            got_mesh = surf_mesh.triangle_count() > 0
    if not got_mesh:
        var mb = MeshBuilder()
        var half = patch_sz * Float32(0.5)
        mb.add_beveled_box(Vec3(0.0, -0.1, 0.0), Vec3(half, 0.1, half), bevel=Float32(0.0))
        surf_mesh = mb^.finish()

    var bg = BiomeScatterGraph(seed=seed)
    var layers_n = doc.object_get(args_node, "layers") if args_node >= 0 else -1
    if layers_n >= 0 and doc.nodes[layers_n].kind == 4 and doc.array_size(layers_n) > 0:
        for li in range(min(8, doc.array_size(layers_n))):
            var ln = doc.at(layers_n, li)
            if ln < 0 or doc.nodes[ln].kind != 5:
                continue
            var lname = doc.text(doc.object_get(ln, "name"), "layer_" + String(li))
            var sp_id = doc.integer(doc.object_get(ln, "species_id"), li + 1)
            var spc = Float32(doc.number(doc.object_get(ln, "min_spacing"), 1.5))
            var smin = Float32(doc.number(doc.object_get(ln, "scale_min"), 0.5))
            var smax = Float32(doc.number(doc.object_get(ln, "scale_max"), 1.1))
            var max_i = max(1, min(512, doc.integer(doc.object_get(ln, "max_instances"), 32)))
            var sl_max = Float32(doc.number(doc.object_get(ln, "max_slope_deg"), 45.0))
            var rule = BiomeLayerRule.make(lname, sp_id, target_count=max_i, exclusion_radius=max(Float32(0.25), spc))
            rule.min_slope_deg = Float32(0.0)
            rule.max_slope_deg = sl_max
            rule.scale_min = max(Float32(0.1), smin)
            rule.scale_max = max(Float32(0.1), smax)
            _ = bg.add_layer(rule^)
    else:
        var rule = BiomeLayerRule.make("rocks", 1, target_count=24, exclusion_radius=Float32(1.6))
        rule.min_slope_deg = Float32(0.0)
        rule.max_slope_deg = Float32(45.0)
        rule.scale_min = Float32(0.4)
        rule.scale_max = Float32(0.9)
        _ = bg.add_layer(rule^)

    var ex_n = doc.object_get(args_node, "exclusions") if args_node >= 0 else -1
    if ex_n >= 0 and doc.nodes[ex_n].kind == 4:
        for ei in range(min(16, doc.array_size(ex_n))):
            var en = doc.at(ex_n, ei)
            if en < 0 or doc.nodes[en].kind != 5:
                continue
            var ek = String(doc.text(doc.object_get(en, "kind"), "disc_xz").strip()).lower()
            if ek == "aabb":
                var mn = _parse_vec3_arg(doc, doc.object_get(en, "min"), Vec3(-1.0, -1.0, -1.0))[1]
                var mx = _parse_vec3_arg(doc, doc.object_get(en, "max"), Vec3(1.0, 1.0, 1.0))[1]
                bg.add_exclusion(BiomeExclusionZone.aabb(mn, mx))
            elif ek == "corridor_xz":
                var st = _parse_vec3_arg(doc, doc.object_get(en, "start"), Vec3(-2.0, 0.0, 0.0))[1]
                var ed = _parse_vec3_arg(doc, doc.object_get(en, "end"), Vec3(2.0, 0.0, 0.0))[1]
                var hw = Float32(doc.number(doc.object_get(en, "half_width"), 1.0))
                bg.add_exclusion(BiomeExclusionZone.corridor_xz(st, ed, hw))
            else:
                var ctr = _parse_vec3_arg(doc, doc.object_get(en, "center"), Vec3(0.0, 0.0, 0.0))[1]
                var rad = Float32(doc.number(doc.object_get(en, "radius"), 1.5))
                bg.add_exclusion(BiomeExclusionZone.disc_xz(ctr, rad))

    var res = bg.evaluate(surf_mesh)
    var spawned_eids = List[Int]()
    if do_spawn and res.total_count() > 0:
        var n_spawn = min(spawn_cap, res.total_count())
        var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
        var prev_ids = studio.selected_entity_ids.copy()
        var prev_primary = studio.selected_entity_id
        var prev_anchor = studio.selection_anchor_id
        var prev_sup = studio._suppress_undo_record
        studio._suppress_undo_record = True
        for ii in range(n_spawn):
            ref inst = res.instances[ii]
            var eid = studio.spawn_entity(
                name="Biome_" + String(inst.species_id) + "_" + String(ii + 1),
                position=inst.pos + Vec3(0.0, inst.scale.y * Float32(0.35), 0.0),
                rotation=inst.rot,
                scale=inst.scale,
                collider_half_extents=Vec3(0.35, 0.35, 0.35),
                base_color=Vec3(0.45, 0.56, 0.36),
                roughness=Float32(0.80),
                metallic=Float32(0.0),
                mesh_id=1,
                record_undo=False,
            )
            if eid >= 0:
                spawned_eids.append(eid)
        studio._suppress_undo_record = prev_sup
        studio._sync_ecs_and_physics()
        studio.invalidate_capture_cache()
        if record_undo and len(spawned_eids) > 0:
            studio._record_world_tx(
                TX_BATCH_EDIT,
                spawned_eids[0],
                spawned_eids.copy(),
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                "Biome Scatter (" + String(len(spawned_eids)) + " props)",
            )

    var eids_json = String("[")
    for i in range(len(spawned_eids)):
        if i > 0:
            eids_json += ","
        eids_json += String(spawned_eids[i])
    eids_json += "]"

    return (
        False,
        '{"ok":true,"seed":' + String(seed)
        + ',"layer_count":' + String(bg.layer_count())
        + ',"total_instances":' + String(res.total_count())
        + ',"spawned_count":' + String(len(spawned_eids))
        + ',"entity_ids":' + eids_json
        + ',"undo_depth":' + String(len(studio.undo_stack))
        + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
    )


@no_inline
def mcp_tool_studio_fit_material_from_image(
    workspace_root: String,
    doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
    record_undo: Bool = True,
) -> Tuple[Bool, String]:
    var raw_img = doc.text(doc.object_get(args_node, "image_path") if args_node >= 0 else -1, "")
    var mname = doc.text(doc.object_get(args_node, "name") if args_node >= 0 else -1, "fitted_pbr")
    var steps = max(4, min(80, doc.integer(doc.object_get(args_node, "steps") if args_node >= 0 else -1, 16)))
    var starts = max(1, min(16, doc.integer(doc.object_get(args_node, "num_starts") if args_node >= 0 else -1, 8)))
    var use_gpu = doc.boolean(doc.object_get(args_node, "use_gpu") if args_node >= 0 else -1, True)
    var reg_tweaks = doc.boolean(doc.object_get(args_node, "register_tweaks") if args_node >= 0 else -1, True)
    var col_r = _parse_vec3_arg(doc, doc.object_get(args_node, "target_color") if args_node >= 0 else -1, Vec3(0.62, 0.44, 0.32))
    if not col_r[0]:
        return (True, '{"ok":false,"error":"invalid target_color"}')

    var fit_w = 64 if use_gpu else 16
    var fit_h = 64 if use_gpu else 16
    var target_rgb = List[Float32](capacity=fit_w * fit_h * 3)
    var source_kind = String("swatch")
    if raw_img.byte_length() > 0:
        var img_abs: String
        try:
            img_abs = sanitize_output_path(workspace_root, raw_img)
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected image_path: " + String(e)) + "}")
        var img_bytes = read_bytes(img_abs)
        var dec = decode_png(img_bytes, 4096)
        if not dec.valid or dec.width <= 0 or dec.height <= 0:
            return (True, '{"ok":false,"error":"failed to decode PNG image_path"}')
        source_kind = String("png")
        for py in range(fit_h):
            var sy = min(dec.height - 1, (py * dec.height) // fit_h)
            for px in range(fit_w):
                var sx = min(dec.width - 1, (px * dec.width) // fit_w)
                var argb = dec.pixels[sy * dec.width + sx]
                target_rgb.append(srgb_u8_to_linear(Int((argb >> UInt32(16)) & UInt32(0xFF))))
                target_rgb.append(srgb_u8_to_linear(Int((argb >> UInt32(8)) & UInt32(0xFF))))
                target_rgb.append(srgb_u8_to_linear(Int(argb & UInt32(0xFF))))
    else:
        for py in range(fit_h):
            for px in range(fit_w):
                var wave = Float32(0.92) + Float32(0.08) * sin(Float32(px + py) * Float32(0.5))
                target_rgb.append(max(Float32(0.0), min(Float32(1.0), col_r[1].x * wave)))
                target_rgb.append(max(Float32(0.0), min(Float32(1.0), col_r[1].y * wave)))
                target_rgb.append(max(Float32(0.0), min(Float32(1.0), col_r[1].z * wave)))

    var cfg = MaterialFitConfig(num_starts=starts, steps=steps, use_gpu=use_gpu)
    var use_scene_sh9 = doc.boolean(doc.object_get(args_node, "use_scene_sh9") if args_node >= 0 else -1, True)
    var sh9_weight = Float32(doc.number(doc.object_get(args_node, "sh9_ibl_weight") if args_node >= 0 else -1, 0.5))
    var sh9_node = doc.object_get(args_node, "scene_sh9") if args_node >= 0 else -1
    var used_scene_sh9 = False
    if sh9_node >= 0 and doc.nodes[sh9_node].kind == 4 and doc.array_size(sh9_node) >= 27:
        var sr = StaticTuple[Float32, 9](fill=Float32(0.0))
        var sg = StaticTuple[Float32, 9](fill=Float32(0.0))
        var sb = StaticTuple[Float32, 9](fill=Float32(0.0))
        comptime for k in range(9):
            sr[k] = Float32(doc.number(doc.at(sh9_node, k), 0.0))
            sg[k] = Float32(doc.number(doc.at(sh9_node, 9 + k), 0.0))
            sb[k] = Float32(doc.number(doc.at(sh9_node, 18 + k), 0.0))
        cfg.set_scene_sh9(sr, sg, sb, sh9_weight)
        used_scene_sh9 = True
    elif use_scene_sh9:
        var sh9 = studio.extract_scene_sh9()
        cfg.set_scene_sh9(sh9[0], sh9[1], sh9[2], sh9_weight)
        used_scene_sh9 = True

    var eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
    var raw_uv_glb = doc.text(doc.object_get(args_node, "glb_path") if args_node >= 0 else -1, "")
    if raw_uv_glb.byte_length() == 0 and args_node >= 0:
        raw_uv_glb = doc.text(doc.object_get(args_node, "mesh_path"), "")
    var uv_mask = List[Float32]()
    var used_uv_atlas_mask = False
    var uv_mask_coverage = Float32(1.0)
    if raw_uv_glb.byte_length() > 0:
        var safe_uv_glb: String
        try:
            safe_uv_glb = _sanitize_workspace_path(workspace_root, raw_uv_glb, allow_root_dir=False)
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected glb_path: " + String(e)) + "}")
        var uv_mdl = load_native_glb(safe_uv_glb)
        if len(uv_mdl.meshes) > 0:
            var uv_mesh = merge_native_model_meshes(uv_mdl)
            uv_mask = rasterize_uv_atlas_mask(uv_mesh, fit_w, fit_h)
    elif eid >= 0 and studio.is_alive_id(eid):
        var rend_uv = studio.app.resources.get_ptr[ScalableRenderer]()
        var mid = studio.entities[eid].mesh_id
        if rend_uv and mid >= 0 and mid < len(rend_uv.value()[unsafe_offset=0].cpu_meshes):
            uv_mask = rasterize_uv_atlas_mask(rend_uv.value()[unsafe_offset=0].cpu_meshes[mid], fit_w, fit_h)
    if len(uv_mask) == fit_w * fit_h:
        var cov = 0
        for mi in range(len(uv_mask)):
            if uv_mask[mi] > Float32(0.0):
                cov += 1
        if cov > 0:
            used_uv_atlas_mask = True
            uv_mask_coverage = Float32(cov) / Float32(len(uv_mask))
        else:
            uv_mask.clear()

    var fit = fit_material_from_rgb(target_rgb, fit_w, fit_h, cfg, mname, uv_mask=uv_mask)
    var rjson = fit.recipe.to_json()
    var ma = fit.recipe.to_material_asset()
    var baked = fit.recipe.bake_to_canvas(64, 64)
    var baked_mat_id = -1
    var albedo_slot = -1
    var normal_slot = -1
    var orm_slot = -1
    var rend_fit = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    if rend_fit:
        ref rf = rend_fit.value()[unsafe_offset=0]
        albedo_slot = rf.upload_procedural_texture(baked.albedo.pixels, baked.albedo.width, baked.albedo.height, 0, srgb=True, generate_mips=True)
        if albedo_slot >= 0:
            ma.set_albedo_slot(albedo_slot)
        normal_slot = rf.upload_procedural_texture(baked.normal.pixels, baked.normal.width, baked.normal.height, 1, srgb=False, generate_mips=True)
        if normal_slot >= 0:
            ma.set_normal_slot(normal_slot)
        orm_slot = rf.upload_procedural_texture(baked.orm.pixels, baked.orm.width, baked.orm.height, 2, srgb=False, generate_mips=True)
        if orm_slot >= 0:
            ma.set_orm_slot(orm_slot)
        baked_mat_id = rf.register_material(ma)

    var tweak_ids = List[Int]()
    if reg_tweaks:
        tweak_ids = fit.recipe.register_tweaks(studio.pie_tweaks, prefix=mname)

    _ensure_memory_store(workspace_root, studio)
    var mem_mat = studio.app.resources.get_ptr_mut[AgentMemoryStore]()
    if mem_mat:
        mem_mat.value()[unsafe_offset=0].save_material_recipe(mname, rjson, raw_img, "diff_material,fitted")

    var assigned = False
    if eid >= 0 and studio.is_alive_id(eid):
        var cur = studio.entities[eid].copy()
        cur.base_color = ma.base_color
        cur.roughness = ma.roughness
        cur.metallic = ma.metallic
        cur.clearcoat = ma.clearcoat
        if baked_mat_id >= 0:
            cur.material_id = baked_mat_id
        var prev_sup = studio._suppress_undo_record
        studio._suppress_undo_record = not record_undo
        assigned = studio.commit_node_edit(eid, cur^, "Fit Material " + mname)
        studio._suppress_undo_record = prev_sup
        studio.invalidate_capture_cache()

    return (
        False,
        '{"ok":true,"name":' + json_quote(mname)
        + ',"source":' + json_quote(source_kind)
        + ',"fit_resolution":' + String(fit_w)
        + ',"requested_gpu":' + ("true" if use_gpu else "false")
        + ',"initial_loss":' + _fmt_json_f64(Float64(fit.initial_loss))
        + ',"final_loss":' + _fmt_json_f64(Float64(fit.final_loss))
        + ',"used_gpu":' + ("true" if fit.used_gpu else "false")
        + ',"used_scene_sh9":' + ("true" if used_scene_sh9 else "false")
        + ',"used_uv_atlas_mask":' + ("true" if used_uv_atlas_mask else "false")
        + ',"uv_mask_coverage":' + _fmt_json_f64(Float64(uv_mask_coverage))
        + ',"material_id":' + String(baked_mat_id)
        + ',"albedo_slot":' + String(albedo_slot)
        + ',"normal_slot":' + String(normal_slot)
        + ',"orm_slot":' + String(orm_slot)
        + ',"textures_baked":true'
        + ',"recipe_bytes":' + String(rjson.byte_length())
        + ',"recipe":' + rjson
        + ',"tweaks_registered":' + String(len(tweak_ids))
        + ',"entity_id":' + String(eid)
        + ',"assigned":' + ("true" if assigned else "false")
        + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
    )


@no_inline
def mcp_tool_studio_preview_neural_transition(
    doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    var dur_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "duration_sec") if args_node >= 0 else -1, Float32(0.6))
    var duration_sec = max(Float32(0.1), min(Float32(5.0), dur_r[1] if dur_r[0] else Float32(0.6)))
    var num_frames = max(4, min(120, doc.integer(doc.object_get(args_node, "num_frames") if args_node >= 0 else -1, 18)))
    var attach = doc.boolean(doc.object_get(args_node, "attach_component") if args_node >= 0 else -1, True)
    var head_x = Float32(1.0)
    var head_z = Float32(0.0)
    if args_node >= 0:
        var hn = doc.object_get(args_node, "heading")
        if hn >= 0 and doc.nodes[hn].kind == 4 and doc.array_size(hn) >= 2:
            head_x = Float32(doc.number(doc.at(hn, 0), 1.0))
            head_z = Float32(doc.number(doc.at(hn, 1), 0.0))

    var comp = NeuralInbetweenComponent()
    var n_joints = 8
    for f in range(NEURAL_CONTEXT_FRAMES):
        var pose = List[MbXform](capacity=n_joints)
        for j in range(n_joints):
            var px = Float32(f) * Float32(0.04) * head_x if j == 0 else Float32(0.0)
            var py = Float32(0.92) if j == 0 else Float32(0.15) * Float32(j)
            var pz = Float32(f) * Float32(0.04) * head_z if j == 0 else Float32(0.0)
            pose.append(MbXform(MbVec3(px, py, pz), MbQuat.identity()))
        comp.push_context_pose(pose)

    var tgt_poses = List[List[MbXform]]()
    var goal_pose = List[MbXform](capacity=n_joints)
    for j in range(n_joints):
        var px = Float32(1.0) * head_x if j == 0 else Float32(0.0)
        var py = Float32(0.92) if j == 0 else Float32(0.15) * Float32(j)
        var pz = Float32(1.0) * head_z if j == 0 else Float32(0.0)
        goal_pose.append(MbXform(MbVec3(px, py, pz), MbQuat.identity()))
    tgt_poses.append(goal_pose^)
    var req_id = comp.enqueue_target(tgt_poses^, desired_heading_x=head_x, desired_heading_z=head_z, priority=2)

    if not studio.app.resources.has[MotionBricksBridgeResource]():
        studio.app.insert_resource(
            MotionBricksBridgeResource(MotionBricksWorker.procedural(make_default_soma_skeleton()))
        )
    var mb_opt = studio.app.resources.get_ptr_mut[MotionBricksBridgeResource]()
    var pumped = False
    if mb_opt:
        pumped = mb_opt.value()[unsafe_offset=0].worker.pump_sync(comp)
    if not pumped:
        var fallback_w = MotionBricksWorker.procedural(make_default_soma_skeleton())
        pumped = fallback_w.pump_sync(comp)
    var swapped = comp.swap_buffers_if_ready(force=True)
    var actual_frames = comp.front_clip.num_frames()
    var from_model = comp.front_clip.from_neural_model
    var samp = comp.sample_current(Float32(1.0) / NEURAL_SAMPLE_RATE)
    var stance = comp.foot_stance_mask(samp.contacts)
    var rem_sec = comp.remaining_seconds()

    var eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
    var attached = False
    if attach and eid >= 0 and studio.is_alive_id(eid):
        var ent = studio.resolve_entity(eid)
        if ent.valid() and studio.app.world.is_alive(ent):
            _ = studio.app.world.register_component[NeuralInbetweenComponent]()
            _ = studio.app.world.insert[NeuralInbetweenComponent](ent, comp^)
            attached = True

    var st_json = String("[")
    for si in range(len(stance)):
        if si > 0:
            st_json += ","
        st_json += "true" if stance[si] else "false"
    st_json += "]"

    return (
        False,
        '{"ok":true,"request_id":' + String(req_id)
        + ',"clip_frames":' + String(actual_frames)
        + ',"requested_frames":' + String(num_frames)
        + ',"duration_sec":' + _fmt_json_f64(Float64(duration_sec))
        + ',"pumped":' + ("true" if pumped else "false")
        + ',"swapped":' + ("true" if swapped else "false")
        + ',"from_neural_model":' + ("true" if from_model else "false")
        + ',"used_neural":' + ("true" if samp.used_neural else "false")
        + ',"remaining_sec":' + _fmt_json_f64(Float64(rem_sec))
        + ',"foot_stance_mask":' + st_json
        + ',"entity_id":' + String(eid)
        + ',"component_attached":' + ("true" if attached else "false") + "}",
    )
