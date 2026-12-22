"""Opt-in Image Effects, Stylized Lookdev & 3DGS Kit for Guest Sketches (`flint.sketch.kits.render`).

Provides `add_image_effect`, `set_stylized_lookdev`, and `add_gaussian_splats` over
`flint.sketch.guest.Stage3D` without importing `shader_transpile`, `sketch_effects`, or
`aaa_3dgs` into core guest `.so` builds.
"""
from std.benchmark import keep
from std.collections import List
from flint.core.math import Vec3
from flint.render.aaa_3dgs import GaussianSplat3D, pack_3dgs_splats_flat
from flint.render.shader_transpile import emit_image_effect_glsl_es300, emit_image_effect_wgsl
from flint.render.sketch_effects import (
    ImageEffectFn,
    ImageEffectInputs,
    StylizedLookdevConfig,
    compile_image_effect,
    compile_image_effect_ir,
)
from flint.sketch._bridge import GuestStylizedLookdevDesc
from flint.sketch.guest import Stage3D as GuestStage3D


def add_image_effect(mut stage: GuestStage3D, effect: ImageEffectFn, name: String = "effect") -> Bool:
    var words = compile_image_effect(effect)
    var ir = compile_image_effect_ir(effect, name)
    var wgsl = emit_image_effect_wgsl(ir)
    var glsl = emit_image_effect_glsl_es300(ir, include_version_header=True)
    var ok = stage._v6_add_image_effect_desc(name, words, wgsl, glsl, Int(Pointer(to=ir.params)))
    keep(ir)
    keep(words)
    keep(wgsl)
    keep(glsl)
    return ok


def set_stylized_lookdev(mut stage: GuestStage3D, cfg: StylizedLookdevConfig):
    var desc = GuestStylizedLookdevDesc(
        flags=cfg.flags,
        ink_color=cfg.ink_color,
        ink_thickness_px=cfg.ink_thickness_px,
        ink_depth_thresh=cfg.ink_depth_thresh,
        ink_normal_thresh=cfg.ink_normal_thresh,
        ink_strength=cfg.ink_strength,
        ink_use_visbuffer_id=Int32(1) if cfg.ink_use_visbuffer_id else Int32(0),
        kuwahara_radius_px=cfg.kuwahara_radius_px,
        kuwahara_anisotropy=cfg.kuwahara_anisotropy,
        kuwahara_sharpness=cfg.kuwahara_sharpness,
        kuwahara_strength=cfg.kuwahara_strength,
        hatch_density=cfg.hatch_density,
        hatch_strength=cfg.hatch_strength,
        halftone_dot_scale=cfg.halftone_dot_scale,
        halftone_strength=cfg.halftone_strength,
        paper_tint=cfg.paper_tint,
        lut_slot=cfg.lut_slot,
        lut_intensity=cfg.lut_intensity,
    )
    stage._v6_set_stylized_lookdev_desc(desc, cfg.lut_preset)


def add_gaussian_splats(
    mut stage: GuestStage3D,
    splats: List[GaussianSplat3D],
    max_sh_degree: Int = 3,
    pos: Vec3 = Vec3(0.0, 0.0, 0.0),
    rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
    scale: Vec3 = Vec3(1.0, 1.0, 1.0),
    parent: Int = -1,
    name: String = "gaussian_splats",
) -> Int:
    """Register a `GaussianSplat3D` cloud via the host bridge and return its handle (`>= 0`)."""
    if len(splats) == 0:
        return -1
    var flat = pack_3dgs_splats_flat(splats, cloud_id=0)
    return stage._v6_add_gaussian_splats_flat(
        flat,
        len(splats),
        max_sh_degree=max_sh_degree,
        pos=pos,
        rot_deg=rot_deg,
        scale=scale,
        parent=parent,
        name=name,
    )
