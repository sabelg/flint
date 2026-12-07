"""Flint Engine v5 Executable VFX Effect-Tree Subsystem (`flint.vfx`).

100% Pure Mojo 1.2 implementation adapted from *3AGameFactory-VFX* (arXiv:2612.03822):
  - `effect_tree`: Closed-vocabulary `.flvfx` Effect Tree schema, 4-phase envelope `w_i(t)`, validator.
  - `asset_bank`: Path-free semantic asset bank (`bank:<class>{attr:val}`).
  - `executor`: Deterministic Flint GPU particle/light/decal/screen compiler, explicit degradation
    report `rho`, and VFX-Bench-style atomic checklist verifier.
  - `recombine`: 10 executable seed `.flvfx` presets & structural Effect-Tree recombination.
  - `plugin`: ECS `VfxPlayerComponent`, character socket anchoring, and `VfxPlugin` (`STAGE_UPDATE`).
"""
from flint.vfx.effect_tree import (
    EffectTree,
    VfxElement,
    VfxEnvelope,
    VfxRelation,
    VfxValidationResult,
    validate_effect_tree,
)
from flint.vfx.asset_bank import ResolvedVfxAsset, VfxAssetBank
from flint.vfx.executor import (
    VfxBenchResult,
    VfxCompiledFrame,
    VfxDegradationEntry,
    VfxDegradationReport,
    VfxScreenFrame,
    evaluate_vfx_checklist,
    execute_effect_tree,
)
from flint.vfx.recombine import (
    recombine_effect_trees,
    vfx_preset_by_name,
    vfx_preset_names,
)
from flint.vfx.plugin import (
    VfxBankResource,
    VfxPlayerComponent,
    VfxPlugin,
    VfxScreenStateResource,
    register_vfx_components,
)
