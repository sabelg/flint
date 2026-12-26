"""Ecology Streaming, Persistent Plant-Indexed LOD/Dissolve & Impostor Batches (`flint.sketch.stage_ecology`).

Extracted from `flint.sketch.stage` to keep `stage.mojo` modular and implement
zero-churn persistent plant-indexed ECS LOD/dissolve streaming (`#079`, `#104`).
"""
from std.collections import List
from std.math import atan2, max, min, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Mat4, Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import Entity, NULL_ENTITY, World
from flint.procedural.biome_scatter import BiomeInstance, BiomeScatterResult
from flint.procedural.botany import (
    BotanySpeciesProfile,
    SPECIES_FOLIAGE_CONIFER,
    SPECIES_FOLIAGE_PALM,
)
from flint.procedural.foliage import (
    EcologyBatchRenderer,
    bake_conifer_needle_sprig_512,
    bake_fissured_bark_256,
    bake_oak_leaf_sprig_512,
    bake_palm_frond_512,
    ecology_age_bin,
)
from flint.procedural.forest_succession import PLANT_LOD_DISSOLVE, PLANT_LOD_IMPOSTOR, PLANT_LOD_MESH
from flint.render.aaa_visbuffer import AAA_IMPOSTOR_MESHLET_SENTINEL
from flint.render.material_graph import MAT_FLAG_ALPHA_MASKED, MaterialAsset
from flint.render.octa_impostor import dir_to_hemi_oct
from flint.render.plugin import MeshRendererComponent
from flint.render.render_world import ScalableRenderer
from flint.render.stage_material import StageMaterial
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, despawn_recursive, set_parent

comptime V6_CMD_SCATTER_BIOME: String = "__flint_v6_cmd__:scatter_biome"
comptime V6_CMD_FIND_INDEXED: String = "__flint_v6_cmd__:find_indexed"
comptime _V6_SCATTER_BIOME_TAG: UInt32 = fourcc("SCBM")
comptime _V6_SCATTER_BIOME_VERSION: Int = 1


def _build_octa_impostor_card_mesh(
    radius: Float32,
    center: Vec3,
    view_dir: Vec3 = Vec3(0.0, 0.35, 1.0),
    grid_n: Int = 4,
) -> NativeMesh:
    """Crossed double-sided alpha-cutout billboard card for distant `PLANT_LOD_IMPOSTOR` instances
    using view-angle hemi-octahedral atlas UV cell selection (`dir_to_hemi_oct`)."""
    var m = NativeMesh()
    m.name = "octa_impostor_card"
    m.double_sided = True
    m.alpha_mode = 1
    m.alpha_cutoff = Float32(0.35)
    var r = max(Float32(0.5), radius)
    var cy = center.y
    var gn = max(2, grid_n)
    var ho = dir_to_hemi_oct(view_dir)
    var cell_x = min(gn - 1, max(0, Int(ho[0] * Float32(gn))))
    var cell_y = min(gn - 1, max(0, Int(ho[1] * Float32(gn))))
    var inv_gn = Float32(1.0) / Float32(gn)
    var u0 = Float32(cell_x) * inv_gn
    var u1 = Float32(cell_x + 1) * inv_gn
    var v0 = Float32(cell_y) * inv_gn
    var v1 = Float32(cell_y + 1) * inv_gn
    var q_pts = [
        Vec3(-r, cy - r, 0.0), Vec3(r, cy - r, 0.0), Vec3(r, cy + r, 0.0), Vec3(-r, cy + r, 0.0),
        Vec3(0.0, cy - r, -r), Vec3(0.0, cy - r, r), Vec3(0.0, cy + r, r), Vec3(0.0, cy + r, -r),
    ]
    var q_nrm = [Vec3(0.0, 0.0, 1.0), Vec3(1.0, 0.0, 0.0)]
    var q_uv = [u0, v1, u1, v1, u1, v0, u0, v0]
    for qi in range(2):
        var base = len(m.positions) // 3
        var n = q_nrm[qi]
        for k in range(4):
            var p = q_pts[qi * 4 + k]
            m.positions.append(p.x); m.positions.append(p.y); m.positions.append(p.z)
            m.normals.append(n.x); m.normals.append(n.y); m.normals.append(n.z)
            m.texcoords.append(q_uv[k * 2]); m.texcoords.append(q_uv[k * 2 + 1])
            m.colors.append(UInt8(230)); m.colors.append(UInt8(235)); m.colors.append(UInt8(225)); m.colors.append(UInt8(255))
        m.indices.append(base); m.indices.append(base + 1); m.indices.append(base + 2)
        m.indices.append(base); m.indices.append(base + 2); m.indices.append(base + 3)
    return m^


struct _EcologyImpostorDraw(Copyable, Movable):
    """Per-frame VisBuffer64 impostor batch queued into `FlintAaaVulkanRenderer.submit_impostor_visbuffer`
    via `upload_impostor_instances` with `AAA_IMPOSTOR_MESHLET_SENTINEL` and `(lod_start, lod_end)`."""

    var mesh_id: Int
    var material_id: Int
    var grid_n: Int
    var radius: Float32
    var albedo_slot: Int
    var normal_slot: Int
    var depth_slot: Int
    var meshlet_id_base: Int
    var lod_start: Float32
    var lod_end: Float32
    var transforms: List[Mat4]
    var scales: List[Float32]
    var tints: List[Vec3]

    def __init__(
        out self,
        mesh_id: Int,
        material_id: Int,
        grid_n: Int,
        radius: Float32,
        albedo_slot: Int,
        normal_slot: Int,
        depth_slot: Int,
        meshlet_id_base: Int,
        var transforms: List[Mat4],
        var scales: List[Float32],
        lod_start: Float32 = Float32(0.0),
        lod_end: Float32 = Float32(0.0),
        var tints: List[Vec3] = List[Vec3](),
    ):
        self.mesh_id = mesh_id
        self.material_id = material_id
        self.grid_n = grid_n
        self.radius = radius
        self.albedo_slot = albedo_slot
        self.normal_slot = normal_slot
        self.depth_slot = depth_slot
        self.meshlet_id_base = meshlet_id_base
        self.lod_start = lod_start
        self.lod_end = lod_end
        self.transforms = transforms^
        self.scales = scales^
        self.tints = tints^

    def __init__(out self, *, copy: Self):
        self.mesh_id = copy.mesh_id
        self.material_id = copy.material_id
        self.grid_n = copy.grid_n
        self.radius = copy.radius
        self.albedo_slot = copy.albedo_slot
        self.normal_slot = copy.normal_slot
        self.depth_slot = copy.depth_slot
        self.meshlet_id_base = copy.meshlet_id_base
        self.lod_start = copy.lod_start
        self.lod_end = copy.lod_end
        self.transforms = copy.transforms.copy()
        self.scales = copy.scales.copy()
        self.tints = copy.tints.copy()


struct _EcologyStreamEntry(Movable):
    """Per-frame camera-driven persistent plant-indexed ecology LOD streamer (`MESH`/`DISSOLVE`/`IMPOSTOR`)
    backed by exclusion-filtered `BiomeScatterResult` and `SpeciesAssetCache` octahedral impostor atlases."""

    var handle: Int
    var biome_name: String
    var scatter: BiomeScatterResult
    var batches: EcologyBatchRenderer
    var mesh_dist_m: Float32
    var dissolve_dist_m: Float32
    var seed: Int
    # Persistent plant-indexed ECS entities (spawned once, updated in-place across camera moves; #079).
    var plant_entities: List[Entity]
    var plant_trunk_entities: List[Entity]
    var plant_leaf_entities: List[Entity]
    var plant_impostor_entities: List[Entity]
    var plant_asset_indices: List[Int]
    # Currently active LOD entity references & tints (aligned 1:1, referencing persistent entities).
    var active_entities: List[Entity]
    var active_instance_tints: List[Vec3]
    var active_mesh_ids: List[Int]
    var cached_trunk_mids: List[Int]
    var cached_leaf_mids: List[Int]
    var cached_impostor_mids: List[Int]
    var cached_custom_mid: Int
    var impostor_draws: List[_EcologyImpostorDraw]
    var impostor_atlas_slots: List[Tuple[Int, Int, Int]]  # (albedo_ao, normal_spread, depth_cov)
    var impostor_mat_ids: List[Int]
    var bark_mat_id: Int
    var oak_mat_id: Int
    var conifer_mat_id: Int
    var palm_mat_id: Int
    var custom_mesh: NativeMesh
    var custom_mat_id: Int
    var cast_shadows: Bool
    var parent_entity: Entity
    var materials_ready: Bool
    var last_cam_pos: Vec3
    var dirty: Bool

    def __init__(
        out self,
        handle: Int,
        biome_name: String,
        var scatter: BiomeScatterResult,
        var batches: EcologyBatchRenderer,
        mesh_dist_m: Float32 = Float32(80.0),
        dissolve_dist_m: Float32 = Float32(120.0),
        seed: Int = 42,
        var custom_mesh: NativeMesh = NativeMesh(),
        custom_mat_id: Int = -1,
        cast_shadows: Bool = True,
        parent_entity: Entity = Entity(),
    ):
        self.handle = handle
        self.biome_name = biome_name
        self.scatter = scatter^
        self.batches = batches^
        self.mesh_dist_m = max(Float32(10.0), mesh_dist_m)
        self.dissolve_dist_m = max(self.mesh_dist_m + Float32(10.0), dissolve_dist_m)
        self.seed = seed
        self.plant_entities = List[Entity]()
        self.plant_trunk_entities = List[Entity]()
        self.plant_leaf_entities = List[Entity]()
        self.plant_impostor_entities = List[Entity]()
        self.plant_asset_indices = List[Int]()
        self.active_entities = List[Entity]()
        self.active_instance_tints = List[Vec3]()
        self.active_mesh_ids = List[Int]()
        self.cached_trunk_mids = List[Int]()
        self.cached_leaf_mids = List[Int]()
        self.cached_impostor_mids = List[Int]()
        self.cached_custom_mid = -1
        self.impostor_draws = List[_EcologyImpostorDraw]()
        self.impostor_atlas_slots = List[Tuple[Int, Int, Int]]()
        self.impostor_mat_ids = List[Int]()
        self.bark_mat_id = -1
        self.oak_mat_id = -1
        self.conifer_mat_id = -1
        self.palm_mat_id = -1
        self.custom_mesh = custom_mesh^
        self.custom_mat_id = custom_mat_id
        self.cast_shadows = cast_shadows
        self.parent_entity = parent_entity
        self.materials_ready = False
        self.last_cam_pos = Vec3(Float32(1.0e9), Float32(1.0e9), Float32(1.0e9))
        self.dirty = True


def _destroy_ecology_stream_entities(
    mut eco: _EcologyStreamEntry,
    mut world: World,
    mut renderer: ScalableRenderer,
    clear_cached_meshes: Bool = True,
):
    """Teardown helper invoked only on `Stage3D.clear()` — never during per-frame streaming updates."""
    for i in range(len(eco.plant_trunk_entities)):
        var e = eco.plant_trunk_entities[i]
        if not e.is_null() and world.is_alive(e):
            _ = despawn_recursive(world, e)
    for i in range(len(eco.plant_leaf_entities)):
        var e = eco.plant_leaf_entities[i]
        if not e.is_null() and world.is_alive(e):
            _ = despawn_recursive(world, e)
    for i in range(len(eco.plant_impostor_entities)):
        var e = eco.plant_impostor_entities[i]
        if not e.is_null() and world.is_alive(e):
            _ = despawn_recursive(world, e)
    eco.plant_entities.clear()
    eco.plant_trunk_entities.clear()
    eco.plant_leaf_entities.clear()
    eco.plant_impostor_entities.clear()
    eco.plant_asset_indices.clear()
    eco.active_entities.clear()
    eco.active_instance_tints.clear()
    for i in range(len(eco.active_mesh_ids)):
        if eco.active_mesh_ids[i] >= 0:
            _ = renderer.remove_mesh(eco.active_mesh_ids[i])
    eco.active_mesh_ids.clear()
    if clear_cached_meshes:
        for i in range(len(eco.cached_trunk_mids)):
            if eco.cached_trunk_mids[i] >= 0:
                _ = renderer.remove_mesh(eco.cached_trunk_mids[i])
        eco.cached_trunk_mids.clear()
        for i in range(len(eco.cached_leaf_mids)):
            if eco.cached_leaf_mids[i] >= 0:
                _ = renderer.remove_mesh(eco.cached_leaf_mids[i])
        eco.cached_leaf_mids.clear()
        for i in range(len(eco.cached_impostor_mids)):
            if eco.cached_impostor_mids[i] >= 0:
                _ = renderer.remove_mesh(eco.cached_impostor_mids[i])
        eco.cached_impostor_mids.clear()
        if eco.cached_custom_mid >= 0:
            _ = renderer.remove_mesh(eco.cached_custom_mid)
            eco.cached_custom_mid = -1
    eco.impostor_draws.clear()


def _ecology_impostor_sprig_atlas(
    prof: BotanySpeciesProfile,
) -> Tuple[List[UInt32], Int, Int]:
    """Extracts the species-matched `(rgba, w, h)` sprig alpha-mask atlas for octahedral impostor baking (`#079`)."""
    if prof.foliage_style == SPECIES_FOLIAGE_CONIFER:
        var c = bake_conifer_needle_sprig_512()
        return (c[0].copy(), 512, 512)
    if prof.foliage_style == SPECIES_FOLIAGE_PALM:
        var p = bake_palm_frond_512()
        return (p[0].copy(), 512, 512)
    var o = bake_oak_leaf_sprig_512()
    return (o[0].copy(), 512, 512)


def _ecology_impostor_bark_atlas() -> Tuple[List[UInt32], Int, Int]:
    """Extracts the `(rgba, w, h)` bark albedo atlas for octahedral impostor trunk baking (`#079`)."""
    var b = bake_fissured_bark_256()
    return (b[0].copy(), 256, 256)


def _register_ecology_pbr_mat(
    mut renderer: ScalableRenderer,
    base_color: Vec3,
    roughness: Float32,
    albedo_px: List[UInt32],
    normal_px: List[UInt32],
    dim: Int,
    alpha_masked: Bool = False,
) -> Int:
    var asset = MaterialAsset(base_color=base_color, roughness=roughness, metallic=Float32(0.0))
    var n_px = dim * dim
    if dim > 0 and len(albedo_px) >= n_px:
        var s_alb = renderer.upload_procedural_texture(albedo_px, dim, dim, 0, srgb=True, generate_mips=True)
        if s_alb >= 0:
            asset.set_albedo_slot(s_alb)
    if dim > 0 and len(normal_px) >= n_px:
        var s_nrm = renderer.upload_procedural_texture(normal_px, dim, dim, 1, srgb=False, generate_mips=True)
        if s_nrm >= 0:
            asset.set_normal_slot(s_nrm)
    if alpha_masked:
        asset.flags |= MAT_FLAG_ALPHA_MASKED
    return max(0, renderer.register_material(asset))


def _ensure_ecology_materials(
    mut eco: _EcologyStreamEntry,
    mut renderer: ScalableRenderer,
):
    if eco.materials_ready:
        return
    eco.batches.cache.ensure_species_atlases()
    eco.bark_mat_id = _register_ecology_pbr_mat(
        renderer,
        Vec3(0.38, 0.29, 0.22),
        Float32(0.88),
        eco.batches.cache.bark_rgba_256,
        eco.batches.cache.bark_normal_rgba_256,
        256,
    )
    eco.oak_mat_id = _register_ecology_pbr_mat(
        renderer,
        Vec3(0.32, 0.50, 0.24),
        Float32(0.68),
        eco.batches.cache.oak_sprig_rgba_512,
        eco.batches.cache.oak_sprig_normal_rgba_512,
        512,
    )
    eco.conifer_mat_id = _register_ecology_pbr_mat(
        renderer,
        Vec3(0.22, 0.38, 0.22),
        Float32(0.72),
        eco.batches.cache.conifer_sprig_rgba_512,
        eco.batches.cache.conifer_sprig_normal_rgba_512,
        512,
    )
    eco.palm_mat_id = _register_ecology_pbr_mat(
        renderer,
        Vec3(0.38, 0.56, 0.24),
        Float32(0.62),
        eco.batches.cache.palm_sprig_rgba_512,
        eco.batches.cache.palm_sprig_normal_rgba_512,
        512,
    )
    eco.materials_ready = True


def _ensure_ecology_asset_gpu_resources(
    mut eco: _EcologyStreamEntry,
    asset_idx: Int,
    has_custom: Bool,
    mut renderer: ScalableRenderer,
):
    """Lazily uploads & caches trunk/leaf/custom/impostor meshes, materials, and 3-channel
    octahedral impostor atlases ONCE per `asset_idx` across camera moves (`#079`)."""
    while len(eco.impostor_atlas_slots) <= asset_idx:
        eco.impostor_atlas_slots.append((-1, -1, -1))
    while len(eco.impostor_mat_ids) <= asset_idx:
        eco.impostor_mat_ids.append(-1)
    while len(eco.cached_trunk_mids) <= asset_idx:
        eco.cached_trunk_mids.append(-1)
    while len(eco.cached_leaf_mids) <= asset_idx:
        eco.cached_leaf_mids.append(-1)
    while len(eco.cached_impostor_mids) <= asset_idx:
        eco.cached_impostor_mids.append(-1)

    ref asset = eco.batches.cache.assets[asset_idx]

    # 1. Impostor 3-channel bindless atlas slots (albedo_ao, normal_spread, depth_cov)
    var slots = eco.impostor_atlas_slots[asset_idx]
    if slots[0] < 0 and asset.impostor_dim > 0:
        var n_px = asset.impostor_dim * asset.impostor_dim
        var s_alb = (
            renderer.upload_procedural_texture(
                asset.impostor_rgba, asset.impostor_dim, asset.impostor_dim, 0, srgb=True, generate_mips=True
            )
            if len(asset.impostor_rgba) >= n_px
            else -1
        )
        var s_nrm = (
            renderer.upload_procedural_texture(
                asset.impostor_normal_rgba,
                asset.impostor_dim,
                asset.impostor_dim,
                1,
                srgb=False,
                generate_mips=True,
            )
            if len(asset.impostor_normal_rgba) >= n_px
            else -1
        )
        var s_dep = (
            renderer.upload_procedural_texture(
                asset.impostor_depth_rgba,
                asset.impostor_dim,
                asset.impostor_dim,
                0,
                srgb=False,
                generate_mips=False,
            )
            if len(asset.impostor_depth_rgba) >= n_px
            else -1
        )
        eco.impostor_atlas_slots[asset_idx] = (s_alb, s_nrm, s_dep)

    # 2. Shared impostor material per species asset
    if eco.impostor_mat_ids[asset_idx] < 0:
        eco.impostor_mat_ids[asset_idx] = _register_ecology_pbr_mat(
            renderer,
            Vec3(Float32(0.34), Float32(0.50), Float32(0.26)),
            Float32(0.82),
            asset.impostor_rgba,
            asset.impostor_normal_rgba,
            asset.impostor_dim,
            alpha_masked=True,
        )

    # 3. Cached impostor card mesh per species asset (registered ONCE, never re-registered on camera moves)
    if eco.cached_impostor_mids[asset_idx] < 0:
        var eff_grid_n = max(2, asset.impostor_grid_n)
        var imp_mesh = _build_octa_impostor_card_mesh(
            asset.impostor_radius, asset.impostor_center, Vec3(0.0, 0.35, 1.0), eff_grid_n
        )
        eco.cached_impostor_mids[asset_idx] = renderer.register_mesh(
            imp_mesh, eco.impostor_mat_ids[asset_idx], build_lods=False
        )

    # 4. Cached trunk / leaf / custom meshes per species asset
    var leaf_mat_id = eco.custom_mat_id if has_custom else eco.oak_mat_id
    if not has_custom:
        if asset.foliage_style == SPECIES_FOLIAGE_CONIFER:
            leaf_mat_id = eco.conifer_mat_id
        elif asset.foliage_style == SPECIES_FOLIAGE_PALM:
            leaf_mat_id = eco.palm_mat_id
    if not has_custom and asset.trunk_mesh.triangle_count() > 0 and eco.cached_trunk_mids[asset_idx] < 0:
        eco.cached_trunk_mids[asset_idx] = renderer.register_mesh(
            asset.trunk_mesh.copy(), eco.bark_mat_id, build_lods=False
        )
    if has_custom:
        if eco.cached_custom_mid < 0:
            eco.cached_custom_mid = renderer.register_mesh(
                eco.custom_mesh.copy(), leaf_mat_id, build_lods=False
            )
    elif asset.leaf_mesh.triangle_count() > 0 and eco.cached_leaf_mids[asset_idx] < 0:
        eco.cached_leaf_mids[asset_idx] = renderer.register_mesh(
            asset.leaf_mesh.copy(), leaf_mat_id, build_lods=False
        )


def _update_entity_xform_and_mrc(
    mut world: World,
    e: Entity,
    lt: LocalTransform,
    gt: GlobalTransform,
    mesh_id: Int,
    material_id: Int,
    cast_shadows: Bool,
    visible: Bool,
    instance_param: Float32,
    instance_tint_rgb: Vec3,
):
    var lt_ptr = world.get_ptr_mut[LocalTransform](e)
    if lt_ptr:
        lt_ptr.value()[unsafe_offset=0] = lt
    var gt_ptr = world.get_ptr_mut[GlobalTransform](e)
    if gt_ptr:
        gt_ptr.value()[unsafe_offset=0] = gt.copy()
    var mrc_ptr = world.get_ptr_mut[MeshRendererComponent](e)
    if mrc_ptr:
        ref mrc = mrc_ptr.value()[unsafe_offset=0]
        mrc.mesh_id = mesh_id
        mrc.material_id = material_id
        mrc.cast_shadows = cast_shadows
        mrc.visible = visible
        mrc.instance_param = instance_param
        mrc.instance_tint_rgb = instance_tint_rgb


def _update_ecology_stream(
    mut eco: _EcologyStreamEntry,
    cam_pos: Vec3,
    mut world: World,
    mut renderer: ScalableRenderer,
):
    """Per-frame camera-driven persistent plant-indexed ecology LOD streamer:
    re-classifies `BiomeScatterResult` into `MESH`/`DISSOLVE`/`IMPOSTOR`, caches
    trunk/leaf/custom/impostor meshes & materials once per species asset, and updates
    persistent ECS plant entities in-place with zero despawn/respawn churn (`#079`)."""
    if not eco.dirty and (cam_pos - eco.last_cam_pos).length_squared() < Float32(6.25):
        return
    eco.last_cam_pos = cam_pos
    eco.dirty = False

    _ensure_ecology_materials(eco, renderer)
    _ = eco.batches.build_batches(
        eco.scatter,
        eco.biome_name,
        cam_pos,
        eco.mesh_dist_m,
        eco.dissolve_dist_m,
        eco.seed,
        True,
    )

    var n_plants = len(eco.scatter.instances)
    var has_custom = (
        eco.custom_mat_id >= 0
        and eco.custom_mesh.vertex_count() >= 3
        and eco.custom_mesh.triangle_count() > 0
    )
    var use_vk = renderer.uses_vulkan() and len(renderer.gpu_slot) > 0
    var md = max(Float32(1.0), eco.mesh_dist_m)
    var dd = max(md + Float32(1.0), eco.dissolve_dist_m)
    var md2 = md * md
    var dd2 = dd * dd

    # Trim excess trailing plant slots only if caller shrunk `eco.scatter.instances`
    while len(eco.plant_entities) > n_plants:
        var idx = len(eco.plant_entities) - 1
        var et = eco.plant_trunk_entities.pop()
        var el = eco.plant_leaf_entities.pop()
        var ei = eco.plant_impostor_entities.pop()
        _ = eco.plant_entities.pop()
        _ = eco.plant_asset_indices.pop()
        if not et.is_null() and world.is_alive(et):
            _ = despawn_recursive(world, et)
        if not el.is_null() and world.is_alive(el):
            _ = despawn_recursive(world, el)
        if not ei.is_null() and world.is_alive(ei):
            _ = despawn_recursive(world, ei)
        _ = idx

    # Reset per-frame view lists (no entity despawn/respawn, no mesh removal!)
    eco.active_entities.clear()
    eco.active_instance_tints.clear()
    eco.impostor_draws.clear()

    # Per-asset accumulators for Vulkan GPU VisBuffer impostor batch submission
    var n_assets = len(eco.batches.cache.assets)
    var gpu_imp_xforms = List[List[Mat4]](capacity=n_assets)
    var gpu_imp_scales = List[List[Float32]](capacity=n_assets)
    var gpu_imp_tints = List[List[Vec3]](capacity=n_assets)
    for _ in range(n_assets):
        gpu_imp_xforms.append(List[Mat4]())
        gpu_imp_scales.append(List[Float32]())
        gpu_imp_tints.append(List[Vec3]())

    for pi in range(n_plants):
        var inst = eco.scatter.instances[pi].copy()
        var ab = ecology_age_bin(inst.age_years)
        var aidx = eco.batches.cache.get_or_build(eco.biome_name, inst.species_role, ab, eco.seed)
        if aidx < 0 or aidx >= len(eco.batches.cache.assets):
            continue
        while len(gpu_imp_xforms) <= aidx:
            gpu_imp_xforms.append(List[Mat4]())
            gpu_imp_scales.append(List[Float32]())
            gpu_imp_tints.append(List[Vec3]())

        _ensure_ecology_asset_gpu_resources(eco, aidx, has_custom, renderer)

        var dx = inst.pos.x - cam_pos.x
        var dy = inst.pos.y - cam_pos.y
        var dz = inst.pos.z - cam_pos.z
        var d2 = dx * dx + dy * dy + dz * dz
        var lod = PLANT_LOD_MESH
        var dissolve_f = Float32(0.0)
        if d2 >= dd2:
            lod = PLANT_LOD_IMPOSTOR
            dissolve_f = Float32(1.0)
        elif d2 >= md2:
            lod = PLANT_LOD_DISSOLVE
            var dist = sqrt(max(Float32(0.0), d2))
            dissolve_f = max(Float32(0.0), min(Float32(1.0), (dist - md) / max(Float32(1.0e-4), dd - md)))

        var fwd = inst.rot.rotate(Vec3(0.0, 0.0, 1.0))
        var yaw = atan2(fwd.x, fwd.z)
        var raw_sc = max(Float32(0.1), (inst.scale.x + inst.scale.y + inst.scale.z) * Float32(0.33333334))
        var sc = max(Float32(0.25), raw_sc)
        var clamped_t = Vec3(
            max(Float32(0.05), min(Float32(2.0), inst.tint.x)),
            max(Float32(0.05), min(Float32(2.0), inst.tint.y)),
            max(Float32(0.05), min(Float32(2.0), inst.tint.z)),
        )
        var lt = LocalTransform(
            inst.pos,
            Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), yaw),
            Vec3(sc, sc, sc),
        )
        var gt = GlobalTransform.from_local(lt)

        var trunk_mid = -1 if has_custom else eco.cached_trunk_mids[aidx]
        var leaf_mid = eco.cached_custom_mid if has_custom else eco.cached_leaf_mids[aidx]
        var imp_mid = eco.cached_impostor_mids[aidx]
        var imp_mat_id = eco.impostor_mat_ids[aidx]
        var leaf_mat_id = eco.custom_mat_id if has_custom else eco.oak_mat_id
        if not has_custom:
            var style = eco.batches.cache.assets[aidx].foliage_style
            if style == SPECIES_FOLIAGE_CONIFER:
                leaf_mat_id = eco.conifer_mat_id
            elif style == SPECIES_FOLIAGE_PALM:
                leaf_mat_id = eco.palm_mat_id

        var slots = eco.impostor_atlas_slots[aidx]
        var has_gpu_imp = use_vk and slots[0] >= 0

        # Allocate persistent entities ONCE per plant index `pi`
        if pi >= len(eco.plant_entities):
            var et = NULL_ENTITY
            if trunk_mid >= 0:
                et = world.spawn()
                _ = world.insert[LocalTransform](et, lt)
                _ = world.insert[GlobalTransform](et, gt.copy())
                if not eco.parent_entity.is_null() and world.is_alive(eco.parent_entity):
                    _ = set_parent(world, et, eco.parent_entity)
                _ = world.insert[MeshRendererComponent](
                    et,
                    MeshRendererComponent(
                        mesh_id=trunk_mid,
                        material_id=eco.bark_mat_id,
                        cast_shadows=eco.cast_shadows,
                        visible=False,
                    ),
                )
            var el = NULL_ENTITY
            if leaf_mid >= 0:
                el = world.spawn()
                _ = world.insert[LocalTransform](el, lt)
                _ = world.insert[GlobalTransform](el, gt.copy())
                if not eco.parent_entity.is_null() and world.is_alive(eco.parent_entity):
                    _ = set_parent(world, el, eco.parent_entity)
                _ = world.insert[MeshRendererComponent](
                    el,
                    MeshRendererComponent(
                        mesh_id=leaf_mid,
                        material_id=leaf_mat_id,
                        cast_shadows=eco.cast_shadows,
                        visible=False,
                        instance_tint_rgb=clamped_t,
                    ),
                )
            var eimp = NULL_ENTITY
            if imp_mid >= 0:
                eimp = world.spawn()
                _ = world.insert[LocalTransform](eimp, lt)
                _ = world.insert[GlobalTransform](eimp, gt.copy())
                if not eco.parent_entity.is_null() and world.is_alive(eco.parent_entity):
                    _ = set_parent(world, eimp, eco.parent_entity)
                _ = world.insert[MeshRendererComponent](
                    eimp,
                    MeshRendererComponent(
                        mesh_id=imp_mid,
                        material_id=imp_mat_id,
                        cast_shadows=False,
                        visible=False,
                        instance_param=Float32(1.0),
                        instance_tint_rgb=clamped_t,
                    ),
                )
            var primary = el if not el.is_null() else (eimp if not eimp.is_null() else et)
            eco.plant_entities.append(primary)
            eco.plant_trunk_entities.append(et)
            eco.plant_leaf_entities.append(el)
            eco.plant_impostor_entities.append(eimp)
            eco.plant_asset_indices.append(aidx)

        var et = eco.plant_trunk_entities[pi]
        var el = eco.plant_leaf_entities[pi]
        var eimp = eco.plant_impostor_entities[pi]
        eco.plant_asset_indices[pi] = aidx

        var is_impostor_only = lod == PLANT_LOD_IMPOSTOR
        var is_dissolve = lod == PLANT_LOD_DISSOLVE
        var show_mesh = not is_impostor_only
        var show_imp_slot = is_impostor_only or is_dissolve
        var mesh_dissolve = dissolve_f if is_dissolve else (Float32(1.0) if is_impostor_only else Float32(0.0))
        var imp_dissolve = dissolve_f if is_dissolve else (Float32(1.0) if is_impostor_only else Float32(0.0))
        var want_shadows = eco.cast_shadows and (not is_dissolve) and show_mesh

        if not et.is_null() and world.is_alive(et):
            _update_entity_xform_and_mrc(
                world, et, lt, gt, trunk_mid, eco.bark_mat_id, want_shadows, show_mesh, mesh_dissolve, Vec3(1.0, 1.0, 1.0)
            )
            if show_mesh:
                eco.active_entities.append(et)
                eco.active_instance_tints.append(Vec3(1.0, 1.0, 1.0))

        if not el.is_null() and world.is_alive(el):
            _update_entity_xform_and_mrc(
                world, el, lt, gt, leaf_mid, leaf_mat_id, want_shadows, show_mesh, mesh_dissolve, clamped_t
            )
            if show_mesh:
                eco.active_entities.append(el)
                eco.active_instance_tints.append(clamped_t)

        if not eimp.is_null() and world.is_alive(eimp):
            var show_fallback_card = show_imp_slot and (not has_gpu_imp)
            _update_entity_xform_and_mrc(
                world, eimp, lt, gt, imp_mid, imp_mat_id, False, show_fallback_card, imp_dissolve, clamped_t
            )
            if show_imp_slot:
                eco.active_entities.append(eimp)
                eco.active_instance_tints.append(clamped_t)
                if has_gpu_imp:
                    gpu_imp_xforms[aidx].append(gt.matrix.copy())
                    gpu_imp_scales[aidx].append(sc)
                    gpu_imp_tints[aidx].append(clamped_t)

    # Queue per-species GPU VisBuffer impostor draw batches (reusing cached `imp_mid` and atlas slots)
    if use_vk:
        for ai in range(len(gpu_imp_xforms)):
            if len(gpu_imp_xforms[ai]) == 0 or ai >= len(eco.batches.cache.assets):
                continue
            ref asset = eco.batches.cache.assets[ai]
            var slots = eco.impostor_atlas_slots[ai]
            if slots[0] < 0 or eco.cached_impostor_mids[ai] < 0:
                continue
            eco.impostor_draws.append(
                _EcologyImpostorDraw(
                    eco.cached_impostor_mids[ai],
                    eco.impostor_mat_ids[ai],
                    max(2, asset.impostor_grid_n),
                    max(Float32(0.5), asset.impostor_radius),
                    slots[0],
                    slots[1],
                    slots[2],
                    Int(AAA_IMPOSTOR_MESHLET_SENTINEL),
                    gpu_imp_xforms[ai].copy(),
                    gpu_imp_scales[ai].copy(),
                    lod_start=eco.mesh_dist_m,
                    lod_end=eco.dissolve_dist_m,
                    tints=gpu_imp_tints[ai].copy(),
                )
            )


def _submit_impostor_draw_batch(
    d: _EcologyImpostorDraw,
    mut renderer: ScalableRenderer,
):
    var n_inst = len(d.transforms)
    if n_inst <= 0 or d.albedo_slot < 0 or not renderer.uses_vulkan() or len(renderer.gpu_slot) == 0:
        return
    ref gpu = renderer.gpu_slot[0]
    var first_inst = gpu.upload_impostor_instances(
        d.transforms, material_override=d.material_id, tints=d.tints
    )
    var uploaded_n = len(gpu.frame_instances) - first_inst
    if uploaded_n <= 0:
        return
    gpu.submit_impostor_visbuffer(
        first_inst,
        uploaded_n,
        d.grid_n,
        d.radius,
        tex_slot=d.albedo_slot,
        meshlet_id_base=Int(AAA_IMPOSTOR_MESHLET_SENTINEL),
        lod_start=d.lod_start,
        lod_end=d.lod_end,
        normal_slot=d.normal_slot,
        depth_slot=d.depth_slot,
    )


def _submit_ecology_impostors_frame(
    ecology_streams: List[_EcologyStreamEntry],
    direct_impostor_draws: List[_EcologyImpostorDraw],
    mut renderer: ScalableRenderer,
):
    """Appends live impostor transforms into `gpu.frame_instances` and queues all active `PLANT_LOD_IMPOSTOR`
    and bridged guest impostor batches into `FlintAaaVulkanRenderer.submit_impostor_visbuffer`."""
    if not renderer.uses_vulkan() or len(renderer.gpu_slot) == 0:
        return
    for ei in range(len(ecology_streams)):
        ref eco = ecology_streams[ei]
        for di in range(len(eco.impostor_draws)):
            _submit_impostor_draw_batch(eco.impostor_draws[di], renderer)
    for di in range(len(direct_impostor_draws)):
        _submit_impostor_draw_batch(direct_impostor_draws[di], renderer)


# ============================================================================
# Serialized Guest -> Host `scatter_biome` V6Ext Command Codec (`#104`)
# ============================================================================

def _bytes_to_u32_words(data: List[UInt8]) -> List[UInt32]:
    var n = len(data)
    var n_words = (n + 3) // 4
    var words = List[UInt32](capacity=n_words + 1)
    words.append(UInt32(n))
    for wi in range(n_words):
        var base = wi * 4
        var b0 = UInt32(data[base]) if base < n else UInt32(0)
        var b1 = UInt32(data[base + 1]) if base + 1 < n else UInt32(0)
        var b2 = UInt32(data[base + 2]) if base + 2 < n else UInt32(0)
        var b3 = UInt32(data[base + 3]) if base + 3 < n else UInt32(0)
        words.append(b0 | (b1 << UInt32(8)) | (b2 << UInt32(16)) | (b3 << UInt32(24)))
    return words^


def _u32_words_to_bytes(words: List[UInt32]) -> List[UInt8]:
    if len(words) == 0:
        return List[UInt8]()
    var byte_len = Int(words[0])
    var max_bytes = (len(words) - 1) * 4
    if byte_len < 0 or byte_len > max_bytes:
        return List[UInt8]()
    var out = List[UInt8](capacity=byte_len)
    for i in range(byte_len):
        var w = words[1 + (i // 4)]
        var shift = UInt32((i % 4) * 8)
        out.append(UInt8((w >> shift) & UInt32(0xFF)))
    return out^


def _write_mesh_bin(mut bw: BlobWriter, mesh: NativeMesh):
    bw.text(mesh.name)
    bw.boolean(mesh.double_sided)
    bw.integer(mesh.alpha_mode)
    bw.f32(mesh.alpha_cutoff)
    bw.integer(len(mesh.positions))
    for i in range(len(mesh.positions)):
        bw.f32(mesh.positions[i])
    bw.integer(len(mesh.normals))
    for i in range(len(mesh.normals)):
        bw.f32(mesh.normals[i])
    bw.integer(len(mesh.texcoords))
    for i in range(len(mesh.texcoords)):
        bw.f32(mesh.texcoords[i])
    bw.integer(len(mesh.indices))
    for i in range(len(mesh.indices)):
        bw.integer(mesh.indices[i])
    bw.integer(len(mesh.colors))
    for i in range(len(mesh.colors)):
        bw.u8(mesh.colors[i])


def _read_mesh_bin(mut br: BlobReader) -> NativeMesh:
    var m = NativeMesh()
    m.name = br.text()
    m.double_sided = br.boolean()
    m.alpha_mode = br.integer()
    m.alpha_cutoff = br.f32()
    var n_pos = max(0, br.integer())
    for _ in range(n_pos):
        m.positions.append(br.f32())
    var n_nrm = max(0, br.integer())
    for _ in range(n_nrm):
        m.normals.append(br.f32())
    var n_uv = max(0, br.integer())
    for _ in range(n_uv):
        m.texcoords.append(br.f32())
    var n_idx = max(0, br.integer())
    for _ in range(n_idx):
        m.indices.append(br.integer())
    var n_col = max(0, br.integer())
    for _ in range(n_col):
        m.colors.append(br.u8())
    return m^


def pack_v6_scatter_biome_cmd(
    res: BiomeScatterResult,
    graph_layer_count: Int,
    layer_meshes: List[NativeMesh],
    layer_mats: List[StageMaterial],
    parent: Int,
    cast_shadows: Bool,
    biome_name: String,
    mesh_dist_m: Float32,
    dissolve_dist_m: Float32,
    seed: Int,
) -> List[UInt32]:
    """Serializes all `scatter_biome` parameters, `BiomeScatterResult`, and per-layer meshes/materials
    into `List[UInt32]` words for transport across `SketchHostBridgeV6Ext`."""
    var bw = BlobWriter()
    bw.begin(_V6_SCATTER_BIOME_TAG, _V6_SCATTER_BIOME_VERSION)
    bw.text(biome_name)
    bw.f32(mesh_dist_m)
    bw.f32(dissolve_dist_m)
    bw.integer(seed)
    bw.integer(parent)
    bw.boolean(cast_shadows)
    bw.integer(graph_layer_count)
    bw.integer(len(res.instances))
    for i in range(len(res.instances)):
        ref inst = res.instances[i]
        bw.vec3(inst.pos)
        bw.quat(inst.rot)
        bw.vec3(inst.scale)
        bw.integer(inst.species_id)
        bw.integer(inst.layer_id)
        bw.integer(inst.parent_index)
        bw.vec3(inst.tint)
        bw.vec3(inst.normal)
        bw.f32(inst.age_years)
        bw.f32(inst.canopy_radius)
        bw.f32(inst.light_exposure)
        bw.integer(inst.species_role)
    var n_layers = min(graph_layer_count, min(len(layer_meshes), len(layer_mats)))
    bw.integer(n_layers)
    for li in range(n_layers):
        _write_mesh_bin(bw, layer_meshes[li])
        ref a = layer_mats[li].asset
        bw.vec3(a.base_color)
        bw.f32(a.roughness)
        bw.f32(a.metallic)
        bw.vec3(a.emissive)
        bw.u32(a.flags)
    bw.end()
    return _bytes_to_u32_words(bw.data)


def unpack_and_apply_v6_scatter_biome_cmd(
    payload_words: List[UInt32],
    parent_entity: Entity,
    active_cam: Vec3,
    mut next_stream_handle: Int,
    mut ecology_streams: List[_EcologyStreamEntry],
    mut world: World,
    mut renderer: ScalableRenderer,
) -> Tuple[Bool, List[Int]]:
    """Host-side decoder for serialized guest `scatter_biome` commands feeding `_EcologyStreamEntry`."""
    var roots = List[Int]()
    var raw = _u32_words_to_bytes(payload_words)
    if len(raw) == 0:
        return (False, roots^)
    var br = BlobReader(raw^)
    try:
        _ = br.enter(_V6_SCATTER_BIOME_TAG, _V6_SCATTER_BIOME_VERSION)
        var biome_name = br.text()
        var mesh_dist_m = br.f32()
        var dissolve_dist_m = br.f32()
        var seed = br.integer()
        var _parent_handle = br.integer()
        var cast_shadows = br.boolean()
        var graph_layer_count = br.integer()
        var n_inst = max(0, br.integer())
        var res = BiomeScatterResult(max(1, graph_layer_count))
        for _ in range(n_inst):
            var pos = br.vec3()
            var rot = br.quat()
            var sc = br.vec3()
            var species_id = br.integer()
            var layer_id = br.integer()
            var parent_index = br.integer()
            var tint = br.vec3()
            var nrm = br.vec3()
            var age_years = br.f32()
            var canopy_radius = br.f32()
            var light_exposure = br.f32()
            var species_role = br.integer()
            res.instances.append(
                BiomeInstance(
                    pos,
                    rot,
                    sc,
                    species_id,
                    layer_id,
                    parent_index,
                    tint,
                    nrm,
                    age_years,
                    canopy_radius,
                    light_exposure,
                    species_role,
                )
            )
        var n_layers = max(0, br.integer())
        var layer_meshes = List[NativeMesh](capacity=n_layers)
        var layer_assets = List[MaterialAsset](capacity=n_layers)
        for _ in range(n_layers):
            layer_meshes.append(_read_mesh_bin(br))
            var bc = br.vec3()
            var rough = br.f32()
            var metal = br.f32()
            var emis = br.vec3()
            var flags = br.u32()
            var ma = MaterialAsset(base_color=bc, roughness=rough, metallic=metal)
            ma.emissive = emis
            ma.flags = flags
            layer_assets.append(ma^)
        br.leave()

        if n_layers == 0:
            if len(res.instances) > 0:
                var eh = next_stream_handle
                next_stream_handle += 1
                var entry = _EcologyStreamEntry(
                    eh,
                    biome_name,
                    res^,
                    EcologyBatchRenderer(),
                    mesh_dist_m,
                    dissolve_dist_m,
                    seed,
                    cast_shadows=cast_shadows,
                    parent_entity=parent_entity,
                )
                _update_ecology_stream(entry, active_cam, world, renderer)
                ecology_streams.append(entry^)
                roots.append(eh)
            return (True, roots^)

        for li in range(n_layers):
            var layer_scatter = BiomeScatterResult(max(1, graph_layer_count))
            for ii in range(len(res.instances)):
                if res.instances[ii].layer_id == li:
                    layer_scatter.instances.append(res.instances[ii].copy())
            if len(layer_scatter.instances) > 0:
                var mat_id = max(0, renderer.register_material(layer_assets[li].copy()))
                var eh = next_stream_handle
                next_stream_handle += 1
                var entry = _EcologyStreamEntry(
                    eh,
                    biome_name,
                    layer_scatter^,
                    EcologyBatchRenderer(),
                    mesh_dist_m,
                    dissolve_dist_m,
                    seed + li,
                    custom_mesh=layer_meshes[li].copy(),
                    custom_mat_id=mat_id,
                    cast_shadows=cast_shadows,
                    parent_entity=parent_entity,
                )
                _update_ecology_stream(entry, active_cam, world, renderer)
                ecology_streams.append(entry^)
                roots.append(eh)
            else:
                roots.append(-1)
        return (True, roots^)
    except:
        return (False, roots^)
