"""`flint.sketch` — High-Level Creative 3D Scene & Sketch API (`Stage3D`, `StageMaterial`, `scatter`, `mat_*`)."""
from flint.procedural.textures import (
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
from flint.sketch.scatter import (
    ScatterPlacement,
    sample_surface_scatter,
    scatter,
)
from flint.sketch.stage import (
    STAGE_MAT_CEL,
    STAGE_MAT_GLASS,
    STAGE_MAT_PBR,
    STAGE_MAT_SURFACE_SHADER,
    Stage3D,
    StageFrameFn,
    StageMaterial,
    hex_to_linear,
)

from flint.sketch.camera import StageCamera
from flint.render.aaa_3dgs import GaussianSplat3D
from flint.render.sketch_effects import ImageEffectFn, ImageEffectInputs
from flint.sketch._objects_bridge import StageHit
from flint.sketch.behavior import (
    BehaviorScene,
    SketchBehavior,
    TypedStateSchema,
    TypedStateSlot,
    browser_apply_control,
    browser_behavior_scene,
    browser_clear_controls,
    browser_read_control,
    native_behavior_scene,
)
