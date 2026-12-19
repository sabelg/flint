"""Modular VSM, Terrain Clipmap & Indirect Draw-Command Packing Passes (`aaa_pass_vsm.mojo`).

Extracted from `aaa_renderer.mojo` and unified on 16-bit bindless material texture slots (`0..4095`):
  1. Re-exports `vsm_alphamask_vertex_shader_16bit` & `vsm_alphamask_fragment_shader_16bit` from `aaa_vsm`.
  2. `build_terrain_clipmap_ring_mesh`: GPU terrain clipmap concentric ring + skirt generator.
  3. `pack_alphamask_visbuffer_commands` and `pack_outline_visbuffer_commands`: VisBuffer indirect packers.
"""
from std.math import sqrt
from flint.core.math import Vec3
from flint.assets.model import NativeMesh
from flint.platform.vulkan import VulkanGpu
from flint.render.aaa_bsdf import AaaMaterial
from flint.assets.meshlet import AaaGeometryPool
from flint.render.aaa_glass import AaaGlassParams
from flint.render.aaa_npr_cel import AAA_CEL_NO_OUTLINE_MAT, AaaCelParams
from flint.render.aaa_pass_staging import AaaDrawInstance, LinearStagingRing, StagingSlice
from flint.render.aaa_visbuffer import (
    AAA_MAX_PACKED_INSTANCES,
    AAA_MAX_PACKED_MESHLET_ID,
)
from flint.render.aaa_vsm import (
    vsm_alphamask_fragment_shader_16bit,
    vsm_alphamask_vertex_shader_16bit,
)
from flint.render.material_graph import TerrainClipmapDesc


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


