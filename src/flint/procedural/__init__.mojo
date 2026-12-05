"""Flint Engine-Level Pure-Mojo Procedural Surface Modeling, Botanical SSS & Rigged Crowd Forge (`flint.procedural`).

Re-exports all public procedural modeling primitives across:
  - `subd`: Pixar/OpenSubdiv Catmull-Clark Subdivision Surfaces with semi-sharp creases & vehicle/coaster cages
  - `loft_bevel`: Beveled 2D extrusions, lathed 5-spoke wheels/brakes, and Wang Double-Reflection RMF spline lofts
  - `foliage`: `512x512` botanical alpha-cutout leaf/needle/frond atlases, fissured bark, gnarled trees & understory shrubs
  - `crowd_rig`: 3-submesh `16`-bone rigged SubD `Cyber-Enforcer` mech & `12`-pose multi-tone humanoid crowd bank
  - `arch_kit`: Clean back-wall `4x4` WindowBox atlas, `8` `512x512` cyber billboards & emissive-split urban kits
  - `noise`: Pure-Mojo deterministic `simplex2d`/`3d`, `fbm`, `ridged`, `voronoi`, `worley`
  - `shapes`: Parametric primitives, spline/profile generators, and mesh sculpting/composition ops
  - `textures`: `TexCanvas`, pattern/noise generators, PBR map baking, 1-call upload & `mat_*` presets.
"""
from flint.procedural.noise import (
    simplex2d,
    simplex3d,
    fbm2d,
    fbm3d,
    fbm,
    ridged2d,
    ridged3d,
    ridged,
    voronoi2d,
    voronoi3d,
    voronoi,
    worley2d,
    worley3d,
    worley,
)
from flint.procedural.shapes import (
    HeightFn,
    TubeRadiusFn,
    DisplaceFn,
    box,
    sphere,
    icosahedron,
    cylinder,
    cone,
    torus,
    torus_knot,
    capsule,
    disc,
    grid,
    lathe,
    extrude,
    tube,
    tube_var,
    heightfield,
    displace,
    twist,
    bend,
    taper,
    merge,
    recompute_normals,
    subdivide,
)
from flint.procedural.subd import (
    SubdCage,
    creased_subdivide,
    subdivide_to_mesh,
    build_subd_supercar_body_and_glass,
    build_subd_spinner_hovercar_body_and_canopy,
    build_subd_traffic_vehicle,
    build_subd_traffic_vehicle_parts,
    build_subd_coaster_car_shell,
    build_subd_coaster_car_parts,
)
from flint.procedural.loft_bevel import (
    extrude_profile_beveled,
    build_lathed_wheel_assembly,
    compute_rmf_frames,
    sweep_profile_rmf,
    sweep_profile_rmf_banked,
    make_chamfered_girder_profile,
    make_curb_profile,
    sweep_catenary_cable,
)
from flint.procedural.foliage import (
    bake_oak_leaf_sprig_512,
    bake_conifer_needle_sprig_512,
    bake_palm_frond_512,
    bake_fissured_bark_256,
    build_botanical_pine,
    build_botanical_oak,
    build_botanical_palm,
    build_urban_ginkgo_tree,
    build_grass_wildflower_tuft,
    build_manicured_hedge_and_planter,
    build_flowering_bush,
)
from flint.procedural.crowd_rig import (
    ENFORCER_BONE_COUNT,
    SkinnedMeshData,
    build_subd_cyber_enforcer_rigged,
    build_subd_cyber_enforcer_rigged_v3,
    build_articulated_crowd_pose_bank,
)
from flint.procedural.arch_kit import (
    bake_interior_windowbox_atlas_512,
    bake_cyber_billboard_512,
    build_colonnade_arcade_bay,
    build_facade_mullion_spandrel_grid,
    build_rooftop_hvac_chiller,
    build_rooftop_vtol_helipad,
    build_rooftop_vtol_helipad_parts,
    build_street_traffic_cantilever,
    build_street_traffic_cantilever_parts,
    build_street_bollard_and_grate,
    build_street_bollard_and_grate_parts,
    build_transit_shelter,
    build_transit_shelter_parts,
)
from flint.procedural.textures import (
    TEX_KIND_ALBEDO,
    TEX_KIND_NORMAL,
    TEX_KIND_ORM,
    BakedPbrMaps,
    TexCanvas,
    bake_pbr_maps,
    height_to_normal,
    mat_clay,
    mat_clearcoat,
    mat_emissive,
    mat_glass,
    mat_iridescent,
    mat_pbr,
    mat_subsurface,
    mat_toon,
)
from flint.procedural.sdf import (
    SdfSample,
    SdfNode,
    SdfGraph,
    SdfDcConfig,
    SdfBoundingHull,
    contour_sdf,
    mesh_sdf,
    decimate_sdf_mesh,
    build_sdf_lod_chain,
    compute_sdf_bounding_hull,
    decompose_sdf_convex_hulls,
)
from flint.procedural.biome_scatter import (
    BiomeExclusionZone,
    BiomeLayerRule,
    BiomeInstance,
    BiomeScatterResult,
    BiomeScatterGraph,
)
from flint.procedural.weathering import (
    WeatheringConfig,
    WeatheringMaterialWeights,
    WeatheringPalette,
    WeatheringAnalysis,
    compute_vertex_mean_curvature,
    analyze_mesh_weathering,
    bake_weathering_masks,
    bake_weathering_vertex_colors,
)
from flint.procedural.layout_solver import (
    CONSTRAINT_ON_TOP_OF,
    CONSTRAINT_FLUSH_AGAINST,
    CONSTRAINT_DROP_TO_SURFACE,
    CONSTRAINT_FACE_TARGET,
    CONSTRAINT_DISTANCE_RANGE,
    CONSTRAINT_LINE_OF_SIGHT,
    CONSTRAINT_NO_OVERLAP,
    CONSTRAINT_KEEP_WALKABLE_CORRIDOR,
    ARRANGE_NONE,
    ARRANGE_RING_AROUND,
    ARRANGE_GRID_ON,
    ARRANGE_ALONG_PATH,
    ARRANGE_SCATTER_ON,
    LayoutEntityProxy,
    LayoutConstraint,
    LayoutArrangement,
    ConstraintScore,
    SolvedTransform,
    LayoutSolveResult,
    solve_layout,
)
