"""Opt-in Ecology, Biome Scatter & Foliage Field Kit for Guest Sketches (`flint.sketch.kits.ecology`).

Provides `set_foliage_field`, `update_foliage_tramples`, `clear_foliage_field`,
`bind_foliage_to_terrain_field`, and real serialized `scatter_biome` feeding host
`_EcologyStreamEntry` across `SketchHostBridgeV6Ext` (`#104`).
"""
from std.collections import List
from std.math import atan2, max, min, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Mat4, Quat, Vec3
from flint.core.transform import trs
from flint.procedural.biome_scatter import BiomeScatterGraph, BiomeScatterResult
from flint.procedural.terrain_graph import TerrainField
from flint.render.aaa_foliage_field import (
    FoliageFieldDispatch,
    FoliageFieldSystem,
    FoliageInstanceGpu,
    TrampleStamp,
)
from flint.render.stage_material import StageMaterial
from flint.sketch.guest import Stage3D as GuestStage3D, _GUEST_SCATTER_CHUNK
from flint.sketch.stage_ecology import pack_v6_scatter_biome_cmd


def _kit_foliage_blade_mesh() -> NativeMesh:
    """Compact unit arched grass blade mesh (`7` verts, `5` tris) for CPU-fallback foliage instancing."""
    var m = NativeMesh()
    m.name = "foliage_blade"
    m.double_sided = True
    var ys: Array[Float32, 4] = [Float32(0.0), Float32(0.35), Float32(0.72), Float32(1.0)]
    var ws: Array[Float32, 4] = [Float32(0.5), Float32(0.42), Float32(0.24), Float32(0.0)]
    var zs: Array[Float32, 4] = [Float32(0.0), Float32(0.03), Float32(0.10), Float32(0.20)]
    for ri in range(3):
        var hw = ws[ri]
        var y = ys[ri]
        var z = zs[ri]
        m.positions.append(-hw); m.positions.append(y); m.positions.append(z)
        m.normals.append(Float32(0.0)); m.normals.append(Float32(0.25)); m.normals.append(Float32(0.968))
        m.texcoords.append(Float32(0.0)); m.texcoords.append(y)
        m.positions.append(hw); m.positions.append(y); m.positions.append(z)
        m.normals.append(Float32(0.0)); m.normals.append(Float32(0.25)); m.normals.append(Float32(0.968))
        m.texcoords.append(Float32(1.0)); m.texcoords.append(y)
    m.positions.append(Float32(0.0)); m.positions.append(ys[3]); m.positions.append(zs[3])
    m.normals.append(Float32(0.0)); m.normals.append(Float32(0.35)); m.normals.append(Float32(0.936))
    m.texcoords.append(Float32(0.5)); m.texcoords.append(Float32(1.0))
    var tris: Array[Int, 15] = [0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 4, 5, 6]
    for i in range(15):
        m.indices.append(tris[i])
    return m^


def _kit_foliage_blade_mat4(b: FoliageInstanceGpu, stamps: List[TrampleStamp]) -> Mat4:
    var w = max(Float32(0.01), b.width)
    var h = max(Float32(0.05), b.height)
    var max_push = Float32(0.0)
    var push_x = Float32(0.0)
    var push_z = Float32(0.0)
    var yaw = b.yaw_rad
    for si in range(len(stamps)):
        var st = stamps[si]
        var r = max(Float32(0.05), st.radius)
        var dx = b.pos.x - st.center.x
        var dy = b.pos.y - st.center.y
        var dz = b.pos.z - st.center.z
        var d2 = dx * dx + dy * dy + dz * dz
        if d2 < r * r:
            var dist = sqrt(max(Float32(0.0), d2))
            var t = max(Float32(0.0), min(Float32(1.0), dist / r))
            var falloff = Float32(1.0) - t * t * (Float32(3.0) - Float32(2.0) * t)
            var push = falloff * max(Float32(0.0), min(Float32(1.0), st.strength))
            if push > max_push:
                max_push = push
            push_x += (dx + st.velocity_xz.x * Float32(0.35)) * push
            push_z += (dz + st.velocity_xz.y * Float32(0.35)) * push
    var bend_rad = max_push * Float32(1.25)
    var q = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), yaw)
    if bend_rad > Float32(1.0e-4):
        var plen = sqrt(push_x * push_x + push_z * push_z)
        var bend_yaw = atan2(push_x, push_z) if plen > Float32(1.0e-5) else yaw
        var q_bend = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), bend_yaw) * Quat.from_axis_angle(
            Vec3(1.0, 0.0, 0.0), bend_rad
        )
        q = q_bend.normalized()
    return trs(b.pos, q, Vec3(w, h, w))


def set_foliage_field(mut stage: GuestStage3D, disp: FoliageFieldDispatch, sys: FoliageFieldSystem) -> Int:
    stage.clear_foliage_field()
    var total = len(disp.lod0_instances) + len(disp.lod1_instances)
    if total == 0:
        return 0
    var lod0_words = List[UInt32](capacity=len(disp.lod0_instances) * 8)
    for i in range(len(disp.lod0_instances)):
        var w = disp.lod0_instances[i].pack_words()
        for k in range(len(w)):
            lod0_words.append(w[k])
    var lod1_words = List[UInt32](capacity=len(disp.lod1_instances) * 8)
    for i in range(len(disp.lod1_instances)):
        var w = disp.lod1_instances[i].pack_words()
        for k in range(len(w)):
            lod1_words.append(w[k])
    var wind_words = sys.wind.pack_words()
    var trample_words = sys.pack_tramples_words()
    var host_uploaded = stage._v6_set_foliage_field_words(
        lod0_words, len(disp.lod0_instances), lod1_words, len(disp.lod1_instances), wind_words, trample_words
    )
    if host_uploaded > 0:
        return host_uploaded
    var blades = List[FoliageInstanceGpu](capacity=total)
    for i in range(len(disp.lod0_instances)):
        blades.append(disp.lod0_instances[i])
    for i in range(len(disp.lod1_instances)):
        blades.append(disp.lod1_instances[i])
    var blade_mesh = _kit_foliage_blade_mesh()
    var blade_mat = StageMaterial.pbr(Vec3(0.26, 0.48, 0.18), roughness=Float32(0.72), metallic=Float32(0.0))
    var uploaded = 0
    var offset = 0
    while offset < len(blades):
        var end = min(len(blades), offset + _GUEST_SCATTER_CHUNK)
        var mats = List[Mat4](capacity=end - offset)
        for i in range(offset, end):
            mats.append(_kit_foliage_blade_mat4(blades[i], sys.trample_stamps))
        var h = stage.instances(blade_mesh, blade_mat, mats, cast_shadows=False)
        if h >= 0:
            stage._foliage_handles.append(h)
            uploaded += len(mats)
        offset = end
    stage.state_set_i64("__flint_guest_foliage_n", Int64(len(stage._foliage_handles)))
    for hi in range(len(stage._foliage_handles)):
        stage.state_set_i64("__flint_guest_foliage_h_" + String(hi), Int64(stage._foliage_handles[hi]))
    return uploaded if uploaded > 0 else disp.total_visible_blades


def update_foliage_tramples(mut stage: GuestStage3D, sys: FoliageFieldSystem):
    var wind_words = sys.wind.pack_words()
    var trample_words = sys.pack_tramples_words()
    stage._v6_update_foliage_tramples_words(wind_words, trample_words)


def clear_foliage_field(mut stage: GuestStage3D):
    stage.clear_foliage_field()


def bind_foliage_to_terrain_field(
    mut stage: GuestStage3D,
    tf: TerrainField,
    mut fsys: FoliageFieldSystem,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    frustum_cos_limit: Float32 = -0.25,
    min_normal_y: Float32 = 0.65,
    exclusion_threshold: Float32 = 0.15,
) -> Int:
    var disp = fsys.generate_and_cull_on_terrain_field(
        tf,
        cam_pos,
        cam_fwd,
        frustum_cos_limit=frustum_cos_limit,
        min_normal_y=min_normal_y,
        exclusion_threshold=exclusion_threshold,
    )
    var uploaded = set_foliage_field(stage, disp, fsys)
    return uploaded if uploaded > 0 else disp.total_visible_blades


def scatter_biome(
    mut stage: GuestStage3D,
    graph: BiomeScatterGraph,
    surface_mesh: NativeMesh,
    layer_meshes: List[NativeMesh],
    layer_mats: List[StageMaterial],
    parent: Int = -1,
    cast_shadows: Bool = True,
    biome_name: String = "temperate",
    mesh_dist_m: Float32 = Float32(80.0),
    dissolve_dist_m: Float32 = Float32(120.0),
    seed: Int = 42,
) -> Tuple[List[Int], BiomeScatterResult]:
    """Evaluates `BiomeScatterGraph` on `surface_mesh` and sends a serialized `SketchHostBridgeV6Ext`
    `scatter_biome` command feeding host `_EcologyStreamEntry` (`biome_name`, `mesh_dist_m`,
    `dissolve_dist_m`, `seed` preserved end-to-end; `#104`)."""
    var res = graph.evaluate(surface_mesh)
    var payload_words = pack_v6_scatter_biome_cmd(
        res,
        len(graph.layers),
        layer_meshes,
        layer_mats,
        parent,
        cast_shadows,
        biome_name,
        mesh_dist_m,
        dissolve_dist_m,
        seed,
    )
    var dispatched = stage._v6_scatter_biome_cmd(payload_words, parent)
    if dispatched[0]:
        return (dispatched[1].copy(), res^)
    return (List[Int](), res^)
