"""Modular VSM, Terrain Clipmap & Indirect Draw-Command Packing Passes (`aaa_pass_vsm.mojo`).

Extracted from `aaa_renderer.mojo` and widened for 16-bit bindless material texture slots (`0..4095`):
  1. `vsm_alphamask_vertex_shader_16bit` & `vsm_alphamask_fragment_shader_16bit`
     (reads `AAA_MATERIAL_WORDS = 28` word `[24]` bits `0..15` instead of legacy 8-bit word `[23]`).
  2. `build_terrain_clipmap_ring_mesh`: GPU terrain clipmap concentric ring + skirt generator.
  3. `pack_alphamask_visbuffer_commands`, `pack_outline_visbuffer_commands`, and
     `pack_vsm_indirect_commands`: CPU frustum/light-space indirect command packers.
"""
from std.math import sqrt
from flint.core.math import Vec3
from flint.assets.model import NativeMesh
from flint.platform.vulkan import VulkanGpu
from flint.render.spirv import (
    AaaSpirvModule,
    MODEL_FRAGMENT,
    MODEL_VERTEX,
    OP_LOAD,
    OP_STORE,
    STORAGE_INPUT,
    STORAGE_OUTPUT,
    emit,
)
from flint.render.aaa_bsdf import AAA_MATERIAL_WORDS, AaaMaterial
from flint.assets.meshlet import AaaGeometryPool
from flint.render.aaa_glass import AaaGlassParams
from flint.render.aaa_npr_cel import AAA_CEL_NO_OUTLINE_MAT, AaaCelParams
from flint.render.aaa_pass_staging import AaaDrawInstance, LinearStagingRing, StagingSlice
from flint.render.aaa_visbuffer import (
    AAA_INSTANCE_WORDS,
    AAA_MAX_BINDLESS,
    AAA_MAX_PACKED_INSTANCES,
    AAA_MAX_PACKED_MESHLET_ID,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_DRAW_PAIRS,
    BIND_AAA_GLOBALS,
    BIND_AAA_INDICES,
    BIND_AAA_INSTANCES,
    BIND_AAA_MATERIALS,
    BIND_AAA_MESHLETS,
    BIND_AAA_VERTICES,
    emit_alpha_cutoff,
    emit_mat4_mul_point,
)
from flint.render.aaa_vsm import (
    VSM_CASCADE_COUNT,
    VSM_CASCADE_PAGES_DIM,
    vsm_cascade_from_virtual_page,
    vsm_cascade_quadrant_origin,
)
from flint.render.material_graph import TerrainClipmapDesc


def vsm_alphamask_vertex_shader_16bit() -> List[UInt32]:
    """Two-Bucket Alpha-Masked VSM Page Vertex Shader using 16-bit bindless `t_alb` (`AAA_MATERIAL_WORDS = 28`, word `[24]`)."""
    var s = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_meshlets = s.buffer(BIND_AAA_MESHLETS)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_draw_pairs = s.buffer(BIND_AAA_DRAW_PAIRS)

    var out_uv = s.add_stage_io(STORAGE_OUTPUT, s.type_vec2, location=0, flat=False)
    var out_talb = s.add_stage_io(STORAGE_OUTPUT, s.type_uint, location=1, flat=True)

    var v_idx = s.vertex_index()
    var draw_slot = s.instance_index()
    var dp_off = s.imul(draw_slot, s.uint(2))
    var inst_id = s.load_word(b_draw_pairs, dp_off)
    var ml_id = s.load_word(b_draw_pairs, s.iadd(dp_off, s.uint(1)))

    var local_prim = s.udiv(v_idx, s.uint(3))
    var corner = s.umod(v_idx, s.uint(3))
    var ml_base = s.imul(ml_id, s.uint(12))
    var first_tri = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(8)))
    var ml_mat = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(11)))

    var inst_base = s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var mat_ov = s.bit_and(s.load_word(b_instances, s.iadd(inst_base, s.uint(34))), s.uint(0xFFFF))
    var final_mat = s.select_u(s.ieq(mat_ov, s.uint(0xFFFF)), ml_mat, mat_ov)
    var m_base = s.imul(final_mat, s.uint(UInt32(AAA_MATERIAL_WORDS)))
    var t_alb = s.bit_and(s.load_word(b_materials, s.iadd(m_base, s.uint(24))), s.uint(0xFFFF))

    var global_tri = s.iadd(first_tri, local_prim)
    var real_vtx = s.load_word(b_indices, s.iadd(s.imul(global_tri, s.uint(3)), corner))
    var v_base = s.imul(real_vtx, s.uint(12))

    var lpx = s.load_float(b_verts, v_base)
    var lpy = s.load_float(b_verts, s.iadd(v_base, s.uint(1)))
    var lpz = s.load_float(b_verts, s.iadd(v_base, s.uint(2)))
    var uv_u = s.load_float(b_verts, s.iadd(v_base, s.uint(9)))
    var uv_v = s.load_float(b_verts, s.iadd(v_base, s.uint(10)))

    var wp = emit_mat4_mul_point(s, b_instances, inst_base, lpx, lpy, lpz)
    var raw_mat_off = s.push_word(4)
    var mat_off = s.select_u(s.ieq(raw_mat_off, s.uint(0)), s.uint(56), raw_mat_off)
    var lclip = emit_mat4_mul_point(s, b_globals, mat_off, wp[0], wp[1], wp[2])

    var sc_x = s.push_float(0)
    var sc_y = s.push_float(1)
    var bi_x = s.push_float(2)
    var bi_y = s.push_float(3)
    var page_cx = s.fma(lclip[0], sc_x, bi_x)
    var page_cy = s.fma(lclip[1], sc_y, bi_y)
    var page_cz = s.nclamp(lclip[2], s.float(0.0), s.float(1.0))
    s.write_clip_position(page_cx, page_cy, page_cz, s.float(1.0))
    emit(s.code, OP_STORE, out_uv[1], s.vec2(uv_u, uv_v))
    var flags = s.load_word(b_instances, s.iadd(inst_base, s.uint(39)))
    emit(s.code, OP_STORE, out_talb[1], s.bit_or(t_alb, s.bit_and(flags, s.uint(0xFFF80000))))
    return s.finish()


def vsm_alphamask_fragment_shader_16bit() -> List[UInt32]:
    """Depth-only Alpha-Cutout VSM Fragment Shader supporting full 16-bit bindless `t_alb` (`0..4095`)."""
    var s = AaaSpirvModule(
        MODEL_FRAGMENT,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        early_depth=False,
    )
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var in_uv = s.add_stage_io(STORAGE_INPUT, s.type_vec2, location=0, flat=False)
    var in_talb = s.add_stage_io(STORAGE_INPUT, s.type_uint, location=1, flat=True)

    var uv_val = s.fresh()
    emit(s.code, OP_LOAD, s.type_vec2, uv_val, in_uv[1])
    var uv_x = s.extract_f(uv_val, 0)
    var uv_y = s.extract_f(uv_val, 1)

    var ddx_u = s.dpdx(uv_x)
    var ddx_v = s.dpdx(uv_y)
    var ddy_u = s.dpdy(uv_x)
    var ddy_v = s.dpdy(uv_y)
    var gx2 = s.fma(ddx_u, ddx_u, s.fmul(ddx_v, ddx_v))
    var gy2 = s.fma(ddy_u, ddy_u, s.fmul(ddy_v, ddy_v))
    var px_foot = s.fmul(s.fsqrt(s.nmax(s.float(1e-8), s.nmax(gx2, gy2))), s.float(512.0))
    var mip_est = s.nclamp(s.log2(s.nmax(s.float(1.0), px_foot)), s.float(0.0), s.float(6.0))

    var packed = s.fresh()
    emit(s.code, OP_LOAD, s.type_uint, packed, in_talb[1])
    var t_alb = s.bit_and(packed, s.uint(0xFFFF))
    var alpha_v = s.fvar(s.float(1.0))
    s.begin_if(s.ult(t_alb, s.uint(UInt32(AAA_MAX_BINDLESS))))
    var rgba = s.sample_bindless_grad(
        bindless_arr,
        t_alb,
        uv_val,
        s.vec2(ddx_u, ddx_v),
        s.vec2(ddy_u, ddy_v),
    )
    var raw_a = s.extract_f(rgba, 3)
    s.store(alpha_v, s.fmul(raw_a, s.fma(mip_est, s.float(0.18), s.float(1.0))))
    s.end_if()

    s.discard_if(s.flt(s.nmin(s.float(1.0), s.load_f(alpha_v)), emit_alpha_cutoff(s, packed)))
    return s.finish()


def build_terrain_clipmap_ring_mesh(ring_idx: Int, desc: TerrainClipmapDesc) -> NativeMesh:
    """Builds a concentric GPU terrain clipmap ring mesh with perimeter skirts."""
    var n = max(16, (desc.grid_dim_per_ring // 2) * 2)
    var cs = desc.ring_cell_size(ring_idx)
    var half_n = Float32(n) * Float32(0.5)
    var mesh = NativeMesh()
    mesh.double_sided = False
    var stride = n + 1
    for iz in range(stride):
        var lz = (Float32(iz) - half_n) * cs
        for ix in range(stride):
            var lx = (Float32(ix) - half_n) * cs
            mesh.positions.append(lx); mesh.positions.append(Float32(0.0)); mesh.positions.append(lz)
            mesh.normals.append(Float32(0.0)); mesh.normals.append(Float32(1.0)); mesh.normals.append(Float32(0.0))
            mesh.texcoords.append(lx * Float32(0.25)); mesh.texcoords.append(lz * Float32(0.25))
            mesh.ao.append(UInt8(255))

    var cut_min = (n // 4) + 1
    var cut_max = (3 * n) // 4 - 2
    for iz in range(n):
        for ix in range(n):
            if ring_idx > 0 and ix >= cut_min and ix <= cut_max and iz >= cut_min and iz <= cut_max:
                continue
            var i00 = iz * stride + ix
            var i10 = iz * stride + ix + 1
            var i01 = (iz + 1) * stride + ix
            var i11 = (iz + 1) * stride + ix + 1
            mesh.indices.append(i00); mesh.indices.append(i01); mesh.indices.append(i11)
            mesh.indices.append(i00); mesh.indices.append(i11); mesh.indices.append(i10)

    var skirt_base = mesh.vertex_count()
    for ix in range(stride):
        mesh.positions.append(mesh.positions[ix * 3 + 0])
        mesh.positions.append(mesh.positions[ix * 3 + 1])
        mesh.positions.append(mesh.positions[ix * 3 + 2])
        mesh.normals.append(Float32(0.0)); mesh.normals.append(Float32(1.0)); mesh.normals.append(Float32(0.0))
        mesh.texcoords.append(mesh.texcoords[ix * 2 + 0]); mesh.texcoords.append(mesh.texcoords[ix * 2 + 1])
        mesh.ao.append(UInt8(251))
    for ix in range(n):
        var top0 = ix; var top1 = ix + 1; var bot0 = skirt_base + ix; var bot1 = skirt_base + ix + 1
        mesh.indices.append(top0); mesh.indices.append(top1); mesh.indices.append(bot1)
        mesh.indices.append(top0); mesh.indices.append(bot1); mesh.indices.append(bot0)

    skirt_base = mesh.vertex_count()
    for ix in range(stride):
        var vi = n * stride + ix
        mesh.positions.append(mesh.positions[vi * 3 + 0])
        mesh.positions.append(mesh.positions[vi * 3 + 1])
        mesh.positions.append(mesh.positions[vi * 3 + 2])
        mesh.normals.append(Float32(0.0)); mesh.normals.append(Float32(1.0)); mesh.normals.append(Float32(0.0))
        mesh.texcoords.append(mesh.texcoords[vi * 2 + 0]); mesh.texcoords.append(mesh.texcoords[vi * 2 + 1])
        mesh.ao.append(UInt8(251))
    for ix in range(n):
        var top0 = n * stride + ix; var top1 = n * stride + ix + 1; var bot0 = skirt_base + ix; var bot1 = skirt_base + ix + 1
        mesh.indices.append(top0); mesh.indices.append(bot1); mesh.indices.append(top1)
        mesh.indices.append(top0); mesh.indices.append(bot0); mesh.indices.append(bot1)

    skirt_base = mesh.vertex_count()
    for iz in range(stride):
        var vi = iz * stride
        mesh.positions.append(mesh.positions[vi * 3 + 0])
        mesh.positions.append(mesh.positions[vi * 3 + 1])
        mesh.positions.append(mesh.positions[vi * 3 + 2])
        mesh.normals.append(Float32(0.0)); mesh.normals.append(Float32(1.0)); mesh.normals.append(Float32(0.0))
        mesh.texcoords.append(mesh.texcoords[vi * 2 + 0]); mesh.texcoords.append(mesh.texcoords[vi * 2 + 1])
        mesh.ao.append(UInt8(251))
    for iz in range(n):
        var top0 = iz * stride; var top1 = (iz + 1) * stride; var bot0 = skirt_base + iz; var bot1 = skirt_base + iz + 1
        mesh.indices.append(top0); mesh.indices.append(bot1); mesh.indices.append(top1)
        mesh.indices.append(top0); mesh.indices.append(bot0); mesh.indices.append(bot1)

    skirt_base = mesh.vertex_count()
    for iz in range(stride):
        var vi = iz * stride + n
        mesh.positions.append(mesh.positions[vi * 3 + 0])
        mesh.positions.append(mesh.positions[vi * 3 + 1])
        mesh.positions.append(mesh.positions[vi * 3 + 2])
        mesh.normals.append(Float32(0.0)); mesh.normals.append(Float32(1.0)); mesh.normals.append(Float32(0.0))
        mesh.texcoords.append(mesh.texcoords[vi * 2 + 0]); mesh.texcoords.append(mesh.texcoords[vi * 2 + 1])
        mesh.ao.append(UInt8(251))
    for iz in range(n):
        var top0 = iz * stride + n; var top1 = (iz + 1) * stride + n; var bot0 = skirt_base + iz; var bot1 = skirt_base + iz + 1
        mesh.indices.append(top0); mesh.indices.append(top1); mesh.indices.append(bot1)
        mesh.indices.append(top0); mesh.indices.append(bot1); mesh.indices.append(bot0)

    return mesh^


@always_inline
def _is_alpha_masked_inst(
    di: AaaDrawInstance,
    mat_final: Int,
    mesh_alpha_masked_flags: List[Bool],
    materials: List[AaaMaterial],
) -> Bool:
    if di.mesh_id >= 0 and di.mesh_id < len(mesh_alpha_masked_flags) and mesh_alpha_masked_flags[di.mesh_id]:
        return True
    if mat_final >= 0 and mat_final < len(materials) and materials[mat_final].is_alpha_masked():
        return True
    return False


@always_inline
def _is_glass_mat(glass_materials: List[AaaGlassParams], mat_id: Int) -> Bool:
    for g in glass_materials:
        if g.material_id == mat_id:
            return True
    return False


@always_inline
def _is_cel_outlined_mat(cel_materials: List[AaaCelParams], mat_id: Int) -> Bool:
    for i in range(len(cel_materials)):
        ref c = cel_materials[i]
        if c.material_id == mat_id and c.outline_width_px > Float32(0.001) and c.outline_material_id < AAA_CEL_NO_OUTLINE_MAT:
            return True
    return False


def pack_alphamask_visbuffer_commands(
    mut vk: VulkanGpu,
    mut staging_ring: LinearStagingRing,
    cur_slot: Int,
    n_inst: Int,
    max_draws: Int,
    render_h: Int,
    near_z: Float32,
    ortho_height: Float32,
    max_lod_error_px: Float32,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    tan_x: Float32,
    tan_y: Float32,
    frame_instances: List[AaaDrawInstance],
    geom: AaaGeometryPool,
    mesh_alpha_masked_flags: List[Bool],
    materials: List[AaaMaterial],
) -> Tuple[Int, StagingSlice, StagingSlice]:
    """Packs frustum-visible alpha-masked meshlets (`VkDrawIndexedIndirectCommand`, stride 20) + `(inst_id, ml_id)` pairs."""
    var cmd_cnt = 0
    if n_inst <= 0:
        return (0, StagingSlice(), StagingSlice())
    var max_cmds = min(16384, max_draws)
    var draw_pairs_base = 2 * max_draws
    var cmds_host = List[UInt32]()
    cmds_host.resize(4, 0)
    var pairs_host = List[UInt32]()
    var sec_x = sqrt(Float32(1.0) + tan_x * tan_x)
    var sec_y = sqrt(Float32(1.0) + tan_y * tan_y)
    var f_h = Float32(render_h)

    for i_idx in range(n_inst):
        ref di = frame_instances[i_idx]
        ref me = geom.meshes[di.mesh_id]
        var mat_final = me.material_id if di.material_override < 0 else di.material_override
        if not _is_alpha_masked_inst(di, mat_final, mesh_alpha_masked_flags, materials) or me.lod0_meshlet_count <= 0:
            continue

        ref wm = di.world_mat.values
        var bc = me.bounds_center
        var wx = wm[0] * bc.x + wm[4] * bc.y + wm[8] * bc.z + wm[12]
        var wy = wm[1] * bc.x + wm[5] * bc.y + wm[9] * bc.z + wm[13]
        var wz = wm[2] * bc.x + wm[6] * bc.y + wm[10] * bc.z + wm[14]
        var wr = me.bounds_radius * di.uniform_scale

        var rcx = wx - cam_pos.x
        var rcy = wy - cam_pos.y
        var rcz = wz - cam_pos.z
        var vz = rcx * cam_fwd.x + rcy * cam_fwd.y + rcz * cam_fwd.z
        if vz + wr < near_z:
            continue
        var vx_c = abs(rcx * cam_right.x + rcy * cam_right.y + rcz * cam_right.z)
        var vy_c = abs(rcx * cam_up.x + rcy * cam_up.y + rcz * cam_up.z)
        var depth_scale = Float32(1.0) if ortho_height > 0 else max(Float32(0.0), vz)
        if vx_c - wr * sec_x > depth_scale * tan_x or vy_c - wr * sec_y > depth_scale * tan_y:
            continue

        var lod_idx = 0
        if me.lod_count > 1 and vz > Float32(1.0):
            var px_per_unit = f_h / (Float32(2.0) * depth_scale * max(Float32(0.05), tan_y))
            for l_cand in range(1, me.lod_count):
                if me.lods[l_cand].object_error * di.uniform_scale * px_per_unit <= max_lod_error_px:
                    lod_idx = l_cand
        var sl = me.lods[lod_idx]
        var first_ml = sl.first_meshlet if sl.meshlet_count > 0 else me.first_meshlet
        var ml_cnt = sl.meshlet_count if sl.meshlet_count > 0 else me.lod0_meshlet_count

        for m_loc in range(ml_cnt):
            if cmd_cnt >= max_cmds:
                break
            var ml_id = first_ml + m_loc
            if i_idx > Int(AAA_MAX_PACKED_INSTANCES) or ml_id > Int(AAA_MAX_PACKED_MESHLET_ID):
                continue
            ref ml = geom.meshlets[ml_id]
            cmds_host.append(UInt32(ml.tri_count * 3))
            cmds_host.append(UInt32(1))
            cmds_host.append(UInt32(ml.first_tri * 3))
            cmds_host.append(UInt32(0))
            cmds_host.append(UInt32(draw_pairs_base + cmd_cnt))
            pairs_host.append(UInt32(i_idx))
            pairs_host.append(UInt32(ml_id))
            cmd_cnt += 1

    if cmd_cnt <= 0:
        return (0, StagingSlice(), StagingSlice())
    cmds_host[0] = UInt32(cmd_cnt)
    var sl_ind = staging_ring.stage_bytes(vk, cur_slot, Int(cmds_host.unsafe_ptr()), len(cmds_host) * 4)
    var sl_pairs = staging_ring.stage_bytes(vk, cur_slot, Int(pairs_host.unsafe_ptr()), len(pairs_host) * 4)
    _ = len(cmds_host)
    _ = len(pairs_host)
    return (cmd_cnt, sl_ind, sl_pairs)


def pack_outline_visbuffer_commands(
    mut vk: VulkanGpu,
    mut staging_ring: LinearStagingRing,
    cur_slot: Int,
    n_inst: Int,
    max_draws: Int,
    render_h: Int,
    near_z: Float32,
    ortho_height: Float32,
    max_lod_error_px: Float32,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    tan_x: Float32,
    tan_y: Float32,
    frame_instances: List[AaaDrawInstance],
    geom: AaaGeometryPool,
    skinned_mesh_flags: List[Bool],
    cel_materials: List[AaaCelParams],
) -> Tuple[Int, StagingSlice, StagingSlice]:
    """Packs frustum-visible cel-outlined meshlets (`VkDrawIndexedIndirectCommand`, stride 20) + `(inst_id, ml_id)` pairs."""
    if len(cel_materials) == 0 or n_inst <= 0:
        return (0, StagingSlice(), StagingSlice())
    var cmd_cnt = 0
    var max_cmds = min(16384, max_draws)
    var draw_pairs_base = 3 * max_draws
    var cmds_host = List[UInt32]()
    cmds_host.resize(4, 0)
    var pairs_host = List[UInt32]()
    var sec_x = sqrt(Float32(1.0) + tan_x * tan_x)
    var sec_y = sqrt(Float32(1.0) + tan_y * tan_y)
    var f_h = Float32(render_h)

    for i_idx in range(n_inst):
        ref di = frame_instances[i_idx]
        ref me = geom.meshes[di.mesh_id]
        var mat_final = me.material_id if di.material_override < 0 else di.material_override
        if not _is_cel_outlined_mat(cel_materials, mat_final) or me.lod0_meshlet_count <= 0:
            continue

        ref wm = di.world_mat.values
        var bc = me.bounds_center
        var wx = wm[0] * bc.x + wm[4] * bc.y + wm[8] * bc.z + wm[12]
        var wy = wm[1] * bc.x + wm[5] * bc.y + wm[9] * bc.z + wm[13]
        var wz = wm[2] * bc.x + wm[6] * bc.y + wm[10] * bc.z + wm[14]
        var wr = me.bounds_radius * di.uniform_scale
        if di.mesh_id >= 0 and di.mesh_id < len(skinned_mesh_flags) and skinned_mesh_flags[di.mesh_id]:
            wr = wr * Float32(4.0) + Float32(4.0)

        var rcx = wx - cam_pos.x
        var rcy = wy - cam_pos.y
        var rcz = wz - cam_pos.z
        var vz = rcx * cam_fwd.x + rcy * cam_fwd.y + rcz * cam_fwd.z
        if vz + wr < near_z:
            continue
        var vx_c = abs(rcx * cam_right.x + rcy * cam_right.y + rcz * cam_right.z)
        var vy_c = abs(rcx * cam_up.x + rcy * cam_up.y + rcz * cam_up.z)
        var depth_scale = Float32(1.0) if ortho_height > 0 else max(Float32(0.0), vz)
        if vx_c - wr * sec_x > depth_scale * tan_x or vy_c - wr * sec_y > depth_scale * tan_y:
            continue

        var lod_idx = 0
        if me.lod_count > 1 and vz > Float32(1.0):
            var px_per_unit = f_h / (Float32(2.0) * depth_scale * max(Float32(0.05), tan_y))
            for l_cand in range(1, me.lod_count):
                if me.lods[l_cand].object_error * di.uniform_scale * px_per_unit <= max_lod_error_px:
                    lod_idx = l_cand
        var sl = me.lods[lod_idx]
        var first_ml = sl.first_meshlet if sl.meshlet_count > 0 else me.first_meshlet
        var ml_cnt = sl.meshlet_count if sl.meshlet_count > 0 else me.lod0_meshlet_count

        for m_loc in range(ml_cnt):
            if cmd_cnt >= max_cmds:
                break
            var ml_id = first_ml + m_loc
            if i_idx > Int(AAA_MAX_PACKED_INSTANCES) or ml_id > Int(AAA_MAX_PACKED_MESHLET_ID):
                continue
            ref ml = geom.meshlets[ml_id]
            cmds_host.append(UInt32(ml.tri_count * 3))
            cmds_host.append(UInt32(1))
            cmds_host.append(UInt32(ml.first_tri * 3))
            cmds_host.append(UInt32(0))
            cmds_host.append(UInt32(draw_pairs_base + cmd_cnt))
            pairs_host.append(UInt32(i_idx))
            pairs_host.append(UInt32(ml_id))
            cmd_cnt += 1

    if cmd_cnt <= 0:
        return (0, StagingSlice(), StagingSlice())
    cmds_host[0] = UInt32(cmd_cnt)
    var sl_ind = staging_ring.stage_bytes(vk, cur_slot, Int(cmds_host.unsafe_ptr()), len(cmds_host) * 4)
    var sl_pairs = staging_ring.stage_bytes(vk, cur_slot, Int(pairs_host.unsafe_ptr()), len(pairs_host) * 4)
    _ = len(cmds_host)
    _ = len(pairs_host)
    return (cmd_cnt, sl_ind, sl_pairs)


def pack_vsm_indirect_commands(
    mut vk: VulkanGpu,
    mut staging_ring: LinearStagingRing,
    cur_slot: Int,
    n_inst: Int,
    max_draws: Int,
    enable_vsm_clipmap_cascades: Bool,
    vsm_ortho_half_extent: Float32,
    vsm_cascade_matrices: List[List[Float32]],
    light_vp: List[Float32],
    vsm_allocs: List[Tuple[Int, Int, Int, Int]],
    frame_instances: List[AaaDrawInstance],
    geom: AaaGeometryPool,
    glass_materials: List[AaaGlassParams],
    mesh_alpha_masked_flags: List[Bool],
    materials: List[AaaMaterial],
) -> Tuple[Int, List[Int], List[Int], List[Int], List[Int], StagingSlice, StagingSlice]:
    """Per-page light-space bounding-sphere culler + QEM coarse shadow LOD packer staged into `LinearStagingRing`."""
    var n_pages = len(vsm_allocs)
    var page_offsets = List[Int](length=n_pages, fill=0)
    var page_counts = List[Int](length=n_pages, fill=0)
    var page_am_offsets = List[Int](length=n_pages, fill=0)
    var page_am_counts = List[Int](length=n_pages, fill=0)
    if n_pages == 0 or n_inst == 0:
        return (0, page_offsets^, page_counts^, page_am_offsets^, page_am_counts^, StagingSlice(), StagingSlice())

    var use_vsm_casc = enable_vsm_clipmap_cascades and len(vsm_cascade_matrices) >= VSM_CASCADE_COUNT
    var base_vsm_ext = max(Float32(1.0), vsm_ortho_half_extent)

    var casc_has_dirty = List[Bool](length=VSM_CASCADE_COUNT, fill=False)
    var casc_min_vx = List[Int](length=VSM_CASCADE_COUNT, fill=127)
    var casc_max_vx = List[Int](length=VSM_CASCADE_COUNT, fill=0)
    var casc_min_vy = List[Int](length=VSM_CASCADE_COUNT, fill=127)
    var casc_max_vy = List[Int](length=VSM_CASCADE_COUNT, fill=0)

    var page_slot = List[Int](length=16384, fill=-1)
    var min_pvx = 127; var max_pvx = 0
    var min_pvy = 127; var max_pvy = 0
    for p_i in range(n_pages):
        var pvx = vsm_allocs[p_i][0]
        var pvy = vsm_allocs[p_i][1]
        if pvx >= 0 and pvx < 128 and pvy >= 0 and pvy < 128:
            page_slot[pvy * 128 + pvx] = p_i
            if pvx < min_pvx: min_pvx = pvx
            if pvx > max_pvx: max_pvx = pvx
            if pvy < min_pvy: min_pvy = pvy
            if pvy > max_pvy: max_pvy = pvy
            if use_vsm_casc:
                var c_idx = vsm_cascade_from_virtual_page(pvx, pvy)
                casc_has_dirty[c_idx] = True
                if pvx < casc_min_vx[c_idx]: casc_min_vx[c_idx] = pvx
                if pvx > casc_max_vx[c_idx]: casc_max_vx[c_idx] = pvx
                if pvy < casc_min_vy[c_idx]: casc_min_vy[c_idx] = pvy
                if pvy > casc_max_vy[c_idx]: casc_max_vy[c_idx] = pvy

    var per_page = List[List[Tuple[UInt32, UInt32, UInt32]]]()
    var per_page_am = List[List[Tuple[UInt32, UInt32, UInt32]]]()
    for _ in range(n_pages):
        per_page.append(List[Tuple[UInt32, UInt32, UInt32]]())
        per_page_am.append(List[Tuple[UInt32, UInt32, UInt32]]())

    var page_scale_single = Float32(64.0) / base_vsm_ext
    var n_casc_pass = VSM_CASCADE_COUNT if use_vsm_casc else 1
    var pass_vps = List[List[Float32]](capacity=n_casc_pass)
    if use_vsm_casc:
        for c_p in range(VSM_CASCADE_COUNT):
            pass_vps.append(vsm_cascade_matrices[c_p].copy())
    else:
        pass_vps.append(light_vp.copy())

    for i_idx in range(n_inst):
        ref di = frame_instances[i_idx]
        ref me = geom.meshes[di.mesh_id]
        if me.lod0_meshlet_count <= 0:
            continue
        var mat_final_v = me.material_id if di.material_override < 0 else di.material_override
        if len(glass_materials) > 0 and _is_glass_mat(glass_materials, mat_final_v):
            continue
        var is_am_v = _is_alpha_masked_inst(di, mat_final_v, mesh_alpha_masked_flags, materials)
        ref wm = di.world_mat.values
        var s0 = wm[0] * wm[0] + wm[1] * wm[1] + wm[2] * wm[2]
        var s1 = wm[4] * wm[4] + wm[5] * wm[5] + wm[6] * wm[6]
        var s2 = wm[8] * wm[8] + wm[9] * wm[9] + wm[10] * wm[10]
        var max_sc = sqrt(max(Float32(1e-6), max(s0, max(s1, s2))))

        var bc = me.bounds_center
        var wx = wm[0] * bc.x + wm[4] * bc.y + wm[8] * bc.z + wm[12]
        var wy = wm[1] * bc.x + wm[5] * bc.y + wm[9] * bc.z + wm[13]
        var wz = wm[2] * bc.x + wm[6] * bc.y + wm[10] * bc.z + wm[14]
        var wr = me.bounds_radius * max_sc

        var lod_idx = 0
        if me.lod_count > 1 and wr < Float32(5.5):
            lod_idx = min(me.lod_count - 1, 2)
        var sl = me.lods[lod_idx]
        var first_ml = sl.first_meshlet if sl.meshlet_count > 0 else me.first_meshlet
        var ml_cnt = sl.meshlet_count if sl.meshlet_count > 0 else me.lod0_meshlet_count

        for c_pass in range(n_casc_pass):
            if use_vsm_casc and not casc_has_dirty[c_pass]:
                continue
            ref cur_vp = pass_vps[c_pass]
            var q_orig = vsm_cascade_quadrant_origin(c_pass) if use_vsm_casc else (0, 0)
            var grid_f = Float32(VSM_CASCADE_PAGES_DIM) if use_vsm_casc else Float32(128.0)
            var page_scale = (
                (Float32(32.0) / (base_vsm_ext * Float32(1 << (2 * c_pass))))
                if use_vsm_casc
                else page_scale_single
            )
            var b_min_vx = casc_min_vx[c_pass] if use_vsm_casc else min_pvx
            var b_max_vx = casc_max_vx[c_pass] if use_vsm_casc else max_pvx
            var b_min_vy = casc_min_vy[c_pass] if use_vsm_casc else min_pvy
            var b_max_vy = casc_max_vy[c_pass] if use_vsm_casc else max_pvy

            var lx = cur_vp[0] * wx + cur_vp[4] * wy + cur_vp[8] * wz + cur_vp[12]
            var ly = cur_vp[1] * wx + cur_vp[5] * wy + cur_vp[9] * wz + cur_vp[13]
            var lz = cur_vp[2] * wx + cur_vp[6] * wy + cur_vp[10] * wz + cur_vp[14]
            if lz < Float32(-0.5) or lz > Float32(1.5):
                continue
            var fx = Float32(q_orig[0]) + (lx * Float32(0.5) + Float32(0.5)) * grid_f
            var fy = Float32(q_orig[1]) + (-ly * Float32(0.5) + Float32(0.5)) * grid_f
            var fr = wr * page_scale + Float32(0.35)

            if (
                fx + fr < Float32(b_min_vx)
                or fx - fr > Float32(b_max_vx + 1)
                or fy + fr < Float32(b_min_vy)
                or fy - fr > Float32(b_max_vy + 1)
            ):
                continue

            var vx0 = max(b_min_vx, Int(fx - fr))
            var vx1 = min(b_max_vx, Int(fx + fr))
            var vy0 = max(b_min_vy, Int(fy - fr))
            var vy1 = min(b_max_vy, Int(fy + fr))
            if vx0 > vx1 or vy0 > vy1:
                continue

            if fr <= Float32(2.5):
                var hit_pages = List[Int]()
                for py_i in range(vy0, vy1 + 1):
                    var row_off = py_i * 128
                    for px_i in range(vx0, vx1 + 1):
                        var ps = page_slot[row_off + px_i]
                        if ps >= 0:
                            hit_pages.append(ps)
                if len(hit_pages) == 0:
                    continue
                for m_loc in range(ml_cnt):
                    var ml_id = first_ml + m_loc
                    if i_idx > Int(AAA_MAX_PACKED_INSTANCES) or ml_id > Int(AAA_MAX_PACKED_MESHLET_ID):
                        continue
                    var v_cnt_u = UInt32(geom.meshlets[ml_id].tri_count * 3)
                    for hp in hit_pages:
                        if is_am_v:
                            per_page_am[hp].append((v_cnt_u, UInt32(i_idx), UInt32(ml_id)))
                        else:
                            per_page[hp].append((v_cnt_u, UInt32(i_idx), UInt32(ml_id)))
            else:
                var any_dirty = False
                for py_i in range(vy0, vy1 + 1):
                    var row_off = py_i * 128
                    for px_i in range(vx0, vx1 + 1):
                        if page_slot[row_off + px_i] >= 0:
                            any_dirty = True
                            break
                    if any_dirty:
                        break
                if not any_dirty:
                    continue
                for m_loc in range(ml_cnt):
                    var ml_id = first_ml + m_loc
                    if i_idx > Int(AAA_MAX_PACKED_INSTANCES) or ml_id > Int(AAA_MAX_PACKED_MESHLET_ID):
                        continue
                    ref ml = geom.meshlets[ml_id]
                    var mc = ml.center
                    var mwx = wm[0] * mc.x + wm[4] * mc.y + wm[8] * mc.z + wm[12]
                    var mwy = wm[1] * mc.x + wm[5] * mc.y + wm[9] * mc.z + wm[13]
                    var mwz = wm[2] * mc.x + wm[6] * mc.y + wm[10] * mc.z + wm[14]
                    var mwr = ml.radius * max_sc
                    var mlx = cur_vp[0] * mwx + cur_vp[4] * mwy + cur_vp[8] * mwz + cur_vp[12]
                    var mly = cur_vp[1] * mwx + cur_vp[5] * mwy + cur_vp[9] * mwz + cur_vp[13]
                    var mfx = Float32(q_orig[0]) + (mlx * Float32(0.5) + Float32(0.5)) * grid_f
                    var mfy = Float32(q_orig[1]) + (-mly * Float32(0.5) + Float32(0.5)) * grid_f
                    var mfr = mwr * page_scale + Float32(0.30)
                    var mvx0 = max(vx0, Int(mfx - mfr))
                    var mvx1 = min(vx1, Int(mfx + mfr))
                    var mvy0 = max(vy0, Int(mfy - mfr))
                    var mvy1 = min(vy1, Int(mfy + mfr))
                    if mvx0 > mvx1 or mvy0 > mvy1:
                        continue
                    var v_cnt_u = UInt32(ml.tri_count * 3)
                    for py_i in range(mvy0, mvy1 + 1):
                        var row_off = py_i * 128
                        for px_i in range(mvx0, mvx1 + 1):
                            var ps = page_slot[row_off + px_i]
                            if ps >= 0:
                                if is_am_v:
                                    per_page_am[ps].append((v_cnt_u, UInt32(i_idx), UInt32(ml_id)))
                                else:
                                    per_page[ps].append((v_cnt_u, UInt32(i_idx), UInt32(ml_id)))

    var cmd_cnt = 0
    var draw_pairs_base = 4 * max_draws
    var vsm_cmds = List[UInt32]()
    var vsm_pairs = List[UInt32]()
    for p_i in range(n_pages):
        page_offsets[p_i] = cmd_cnt
        ref plist = per_page[p_i]
        var written = 0
        for cmd in plist:
            if cmd_cnt >= max_draws:
                break
            vsm_cmds.append(cmd[0])
            vsm_cmds.append(UInt32(1))
            vsm_cmds.append(UInt32(0))
            vsm_cmds.append(UInt32(draw_pairs_base + cmd_cnt))
            vsm_pairs.append(cmd[1])
            vsm_pairs.append(cmd[2])
            cmd_cnt += 1
            written += 1
        page_counts[p_i] = written

        page_am_offsets[p_i] = cmd_cnt
        ref am_list = per_page_am[p_i]
        var written_am = 0
        for cmd in am_list:
            if cmd_cnt >= max_draws:
                break
            vsm_cmds.append(cmd[0])
            vsm_cmds.append(UInt32(1))
            vsm_cmds.append(UInt32(0))
            vsm_cmds.append(UInt32(draw_pairs_base + cmd_cnt))
            vsm_pairs.append(cmd[1])
            vsm_pairs.append(cmd[2])
            cmd_cnt += 1
            written_am += 1
        page_am_counts[p_i] = written_am

    var sl_ind = StagingSlice()
    var sl_pairs = StagingSlice()
    if cmd_cnt > 0:
        sl_ind = staging_ring.stage_bytes(vk, cur_slot, Int(vsm_cmds.unsafe_ptr()), len(vsm_cmds) * 4)
        sl_pairs = staging_ring.stage_bytes(vk, cur_slot, Int(vsm_pairs.unsafe_ptr()), len(vsm_pairs) * 4)
    _ = len(vsm_cmds)
    _ = len(vsm_pairs)
    return (cmd_cnt, page_offsets^, page_counts^, page_am_offsets^, page_am_counts^, sl_ind, sl_pairs)
