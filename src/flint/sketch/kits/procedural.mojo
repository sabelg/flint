"""Opt-in Procedural PCG Kit for Guest Sketches (`flint.sketch.kits.procedural`).

Provides `add_sdf`, `add_terrain_field`, `add_wfc_settlement`, `add_wfc_settlement_on_terrain`,
and `add_world_recipe` over `flint.sketch.guest.Stage3D` without bloating core guest `.so` builds.
"""
from flint.core.math import Vec3
from flint.procedural.grammar_wfc import (
    WfcGrid3D,
    WfcSolveResult,
    build_wfc_settlement_mesh,
    build_wfc_settlement_mesh_on_terrain,
)
from flint.procedural.sdf import SdfDcConfig, SdfGraph, contour_sdf
from flint.procedural.terrain_graph import TerrainField
from flint.procedural.weathering import WeatheringConfig, analyze_mesh_weathering
from flint.procedural.world_recipe import WorldRecipeGraph, WorldRecipeOutput
from flint.render.stage_material import StageMaterial
from flint.sketch.guest import Stage3D as GuestStage3D


def add_sdf(
    mut stage: GuestStage3D,
    graph: SdfGraph,
    cfg: SdfDcConfig,
    mat: StageMaterial,
    pos: Vec3 = Vec3(0.0, 0.0, 0.0),
    rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
    scale: Vec3 = Vec3(1.0, 1.0, 1.0),
    parent: Int = -1,
    cast_shadows: Bool = True,
    name: String = "sdf_mesh",
    apply_weathering: Bool = False,
    weathering_cfg: WeatheringConfig = WeatheringConfig.default(),
) -> Int:
    var mesh = contour_sdf(graph, cfg)
    if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
        return -1
    if apply_weathering:
        var analysis = analyze_mesh_weathering(mesh, weathering_cfg)
        var splats = analysis.to_splat_weights_u24()
        return stage.add_splat_mesh(
            mesh,
            splats,
            mat,
            pos=pos,
            rot_deg=rot_deg,
            scale=scale,
            parent=parent,
            cast_shadows=cast_shadows,
            name=name,
        )
    return stage.add(
        mesh, mat, pos=pos, rot_deg=rot_deg, scale=scale, parent=parent, cast_shadows=cast_shadows, name=name
    )


def add_terrain_field(
    mut stage: GuestStage3D,
    tf: TerrainField,
    mat: StageMaterial,
    pos: Vec3 = Vec3(0.0, 0.0, 0.0),
    name: String = "terrain_field",
) -> Int:
    var mesh = tf.to_native_mesh()
    if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
        return -1
    return stage.add_splat_mesh(mesh, tf.splat_u24, mat, pos=pos, name=name)


def add_wfc_settlement(
    mut stage: GuestStage3D,
    grid: WfcGrid3D,
    res: WfcSolveResult,
    mat: StageMaterial,
    origin: Vec3 = Vec3(),
    cell_size: Float32 = 6.0,
    story_height: Float32 = 4.0,
    name: String = "wfc_settlement",
) -> Int:
    var mesh = build_wfc_settlement_mesh(grid, res, origin, cell_size, story_height)
    if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
        return -1
    var w_an = analyze_mesh_weathering(mesh, WeatheringConfig.default(origin.y))
    return stage.add_splat_mesh(mesh, w_an.to_splat_weights_u24(), mat, name=name)


def add_wfc_settlement_on_terrain(
    mut stage: GuestStage3D,
    grid: WfcGrid3D,
    res: WfcSolveResult,
    terrain: TerrainField,
    mat: StageMaterial,
    origin: Vec3 = Vec3(),
    cell_size: Float32 = 6.0,
    story_height: Float32 = 4.0,
    max_slope: Float32 = 0.72,
    name: String = "wfc_settlement",
) -> Int:
    var mesh = build_wfc_settlement_mesh_on_terrain(
        grid, res, terrain, origin, cell_size, story_height, max_slope
    )
    if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
        return -1
    var w_an = analyze_mesh_weathering(mesh, WeatheringConfig.default(origin.y))
    return stage.add_splat_mesh(mesh, w_an.to_splat_weights_u24(), mat, name=name)


def add_world_recipe(
    mut stage: GuestStage3D,
    mut recipe: WorldRecipeGraph,
    terrain_mat: StageMaterial,
    road_mat: StageMaterial,
    river_mat: StageMaterial,
    bridge_mat: StageMaterial,
    settlement_mat: StageMaterial,
    sdf_mat: StageMaterial,
    sdf_pos: Vec3 = Vec3(),
) -> WorldRecipeOutput:
    var out = WorldRecipeOutput()
    _ = stage._v6_add_world_recipe_raw(
        Int(Pointer(to=recipe)),
        Int(Pointer(to=out)),
        terrain_mat,
        road_mat,
        river_mat,
        bridge_mat,
        settlement_mat,
        sdf_mat,
        sdf_pos=sdf_pos,
    )
    return out^
