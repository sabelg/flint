"""Flint v5 Bet B (Part 1) Test Suite: `ShaderDsl` v2 Multi-Target Compiler
(SPIR-V + Direct WGSL & GLSL ES 3.00), Typed 16-Float `ShaderParamBlock`,
Structured SSA IR, `.cube` `32^3` 3D LUT Suite & Stylized Lookdev Post-FX.
"""
from std.math import abs
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true
from flint.core.math import Vec3
from flint.devtools.tweaks import TweakPanel
from flint.render.aaa_bsdf import (
    AAA_MAT_MAX_TEX_ID,
    AaaMaterial,
    decode_material_tex_ids_cpu,
)
from flint.render.aaa_post_tsr import (
    LUT3D_ATLAS_HEIGHT,
    LUT3D_ATLAS_WIDTH,
    LUT3D_DEFAULT_SIZE,
    aaa_display_tonemap_direct_shader,
    aaa_display_tonemap_shader,
    aaa_lut3d_grade_shader,
    eval_agx_tonemap_cpu,
    eval_display_grade_cpu,
    make_lut3d_anime_pastel,
    make_lut3d_cinematic_teal_orange,
    make_lut3d_identity,
    make_lut3d_preset,
    make_lut3d_warm_filmic,
    parse_cube_lut_3d,
    serialize_cube_lut_3d,
)
from flint.render.shader_dsl import (
    BINDLESS_MAX_SLOTS,
    BINDLESS_TEX_NONE_U16,
    IR_OP_IF_BEGIN,
    IR_OP_IMAGE_LOAD_RGBA,
    IR_OP_IMAGE_STORE_RGBA,
    IR_OP_LOOP_BEGIN,
    IR_OP_MAT4_CONSTRUCT,
    IR_OP_MAT4_MUL_MAT4,
    IR_OP_MAT4_MUL_VEC4,
    IR_OP_PARAM_F32,
    IR_OP_SAMPLE_2D,
    IR_OP_SAMPLE_GRAD,
    IR_OP_SAMPLE_LOD,
    IR_STAGE_COMPUTE,
    IR_STAGE_FRAGMENT,
    IR_STAGE_VERTEX,
    IR_TYPE_F32,
    IR_TYPE_VEC3,
    ShaderIrOutput,
    IR_TYPE_VEC4,
    SHADER_PARAM_MAX_FLOATS,
    GpuF32,
    GpuVec2,
    GpuVec3,
    ShaderDsl,
    ShaderIrBuilder,
    ShaderParamBlock,
    clamp_f,
    cosine_palette,
    fbm,
    fresnel,
    lower_ir_to_spirv,
    mix_vec3,
    noise3d,
    sample_grad,
    select_f,
    sin_f,
    smoothstep,
    triplanar,
    validate_ir,
    voronoi,
)
from flint.render.shader_transpile import (
    emit_glsl_es300,
    emit_wgsl,
    validate_glsl_es300_source,
    validate_wgsl_source,
)
from flint.render.sketch_effects import (
    STYLIZED_FX_CREASE_INK,
    STYLIZED_FX_CROSS_HATCH,
    STYLIZED_FX_HALFTONE,
    STYLIZED_FX_KUWAHARA,
    STYLIZED_FX_LUT3D,
    STYLIZED_FX_NONE,
    PostPassInputs,
    StylizedLookdevConfig,
    camera_raster_fragment_shader,
    compile_post_pass,
    stylized_crease_ink_shader,
    stylized_hatch_halftone_shader,
    stylized_kuwahara_painterly_shader,
)
from flint.render.spirv import IMAGE_OPERANDS_GRAD, OP_IMAGE_SAMPLE_EXPLICIT_LOD
from flint.render.spirv_validate import validate_spirv_module
from flint.render.surface_shader import (
    SURFACE_SHADING_PBR_MULTILOBE,
    SURFACE_SHADING_PBR_STANDARD,
    SURFACE_SHADING_UNLIT,
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)


def _spv_contains_sample_grad(words: List[UInt32]) -> Bool:
    var i = 5
    while i < len(words):
        var h = words[i]
        var wc = Int(h >> UInt32(16))
        var op = h & UInt32(0xFFFF)
        if wc <= 0 or i + wc > len(words):
            break
        if op == OP_IMAGE_SAMPLE_EXPLICIT_LOD and wc >= 8 and words[i + 5] == IMAGE_OPERANDS_GRAD:
            return True
        i += wc
    return False


# ============================================================================
# Test Shaders
# ============================================================================

def _eval_v2_full_shader(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var speed = dsl.param_float("wave.speed", Float32(1.5), Float32(0.0), Float32(5.0), Float32(0.05))
    var tint = dsl.param_color("wave.tint", Vec3(0.20, 0.75, 0.95))
    var drift = dsl.param_vec3("wave.drift", Vec3(0.5, 0.0, -0.25), Float32(-2.0), Float32(2.0))

    var p = inp.world_pos + drift * inp.time
    var n = noise3d(p * Float32(1.2))
    var f = fbm(p * Float32(0.7), octaves=3)
    var v = voronoi(inp.uv * Float32(4.0))
    var fr = fresnel(inp.normal, inp.view_dir, Float32(3.5))
    var tri = triplanar(inp.world_pos, inp.normal, scale=Float32(0.5))
    var sm = smoothstep(Float32(0.15), Float32(0.85), (n + f + tri) * Float32(0.33) + v * Float32(0.2))

    # Exercise both automatic ray-differential sample_grad and explicit 16-bit slot sampling.
    var tex_g = inp.sample_grad(inp.uv)
    var tex_l = inp.sample_texture(inp.uv, dsl.f32(0.0))
    var nrm_s = inp.sample_slot_grad(inp.normal_tex, inp.uv)
    var orm_s = inp.sample_slot_lod(inp.orm_tex, inp.uv, dsl.f32(1.0))

    # Exercise structured control flow (if/else + bounded loop + mutable vars).
    var acc = dsl.var_f32_const(0.0)
    var idx = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var cur = idx.get()
    dsl.break_if(cur.ge(UInt32(3)))
    acc.set(acc.get() + sin_f(inp.time * speed + cur.to_f32()) * Float32(0.1))
    idx.set(cur + UInt32(1))
    dsl.end_loop()

    var boost = dsl.var_f32_const(0.5)
    dsl.if_then(sm.gt(Float32(0.5)))
    boost.set(Float32(1.0) + acc.get())
    dsl.else_branch()
    boost.set(Float32(0.25) + acc.get() * Float32(0.5))
    dsl.end_if()

    var pal = cosine_palette(
        sm + boost.get() * Float32(0.2),
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(1.0, 1.0, 1.0),
        dsl.vec3_const(0.0, 0.33, 0.67),
    )
    var base = mix_vec3(tex_g, tex_l, dsl.f32(0.25)) * pal * tint
    var em = tint * (fr * boost.get() + nrm_s.x() * Float32(0.05))
    var rgh = clamp_f(Float32(0.25) + orm_s.y() * Float32(0.5), Float32(0.05), Float32(0.95))
    return SurfaceShaderOutputs(
        base_color=base,
        roughness=rgh,
        metallic=dsl.f32(0.15),
        emissive=em,
        clearcoat=fr,
        world_pos_offset=dsl.vec3(dsl.f32(0.0), acc.get() * Float32(0.05), dsl.f32(0.0)),
    )


def _eval_golden_minimal(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var gain = dsl.param_float("gain", Float32(0.75), Float32(0.0), Float32(2.0))
    var tint = dsl.param_color("tint", Vec3(0.4, 0.6, 0.8))
    var tex = inp.sample_grad(inp.uv)
    var mask = select_f(inp.uv.x().gt(Float32(0.5)), gain, dsl.f32(0.25))
    var col = tex * tint * mask
    return SurfaceShaderOutputs(base_color=col, roughness=dsl.f32(0.35), metallic=dsl.f32(0.1))


def _custom_post_edge_tint(mut d: ShaderDsl, inp: PostPassInputs) -> GpuVec3:
    var c_r = inp.sample_color_offset(1, 0)
    var d_r = inp.sample_depth_offset(1, 0)
    var n_r = inp.sample_normal_offset(1, 0)
    var oid_r = inp.sample_object_id_offset(1, 0)
    var mid_r = inp.sample_material_id_offset(1, 0)
    var edge = select_f(
        inp.object_id.ne(oid_r) | inp.material_id.ne(mid_r) | (inp.depth - d_r).gt(Float32(0.1)),
        d.f32(1.0),
        d.f32(0.0),
    )
    var n_blend = clamp_f(n_r.x() * Float32(0.05) + Float32(0.5), Float32(0.0), Float32(1.0))
    return mix_vec3(mix_vec3(inp.color, c_r, n_blend * Float32(0.1)), d.vec3_const(0.05, 0.05, 0.08), edge)


# ============================================================================
# 1. 16-Bit Bindless Slots, `sample_grad` & Multi-Model `SurfaceShader` SPIR-V
# ============================================================================

def test_bindless_16bit_and_sample_grad_spirv() raises:
    # Verify 16-bit bindless slot packing > 255 in AaaMaterial (words 24..25)
    var mat = AaaMaterial()
    mat.albedo_tex = 312
    mat.normal_tex = 517
    mat.orm_tex = 1029
    mat.detail_normal_tex = 4095
    var words = List[UInt32]()
    mat.append_words(words)
    var decoded = decode_material_tex_ids_cpu(words)
    assert_equal(decoded[0], 312)
    assert_equal(decoded[1], 517)
    assert_equal(decoded[2], 1029)
    assert_equal(decoded[3], 4095)
    assert_equal(BINDLESS_TEX_NONE_U16, UInt32(0xFFFF))
    assert_equal(Int(BINDLESS_MAX_SLOTS), AAA_MAT_MAX_TEX_ID)

    # Verify SurfaceShader with 16-bit bindless + sample_grad validates in all shading models & RT modes
    var sh_std = SurfaceShader("v2_full_std", _eval_v2_full_shader, shading_model=SURFACE_SHADING_PBR_STANDARD)
    var spv_std = sh_std.compile_spirv(enable_ray_query=False, use_tile_list=True)
    var rep_std = validate_spirv_module(spv_std)
    assert_true(rep_std.valid, "v2 SurfaceShader PBR standard SPIR-V must be valid")
    assert_true(_spv_contains_sample_grad(spv_std), "v2 SurfaceShader must emit OpImageSampleExplicitLod Grad")

    var spv_rt = sh_std.compile_spirv(enable_ray_query=True, use_tile_list=True)
    var rep_rt = validate_spirv_module(spv_rt)
    assert_true(rep_rt.valid, "v2 SurfaceShader ray-query SPIR-V must be valid")

    var sh_multi = SurfaceShader("v2_full_multi", _eval_v2_full_shader, shading_model=SURFACE_SHADING_PBR_MULTILOBE)
    var rep_multi = validate_spirv_module(sh_multi.compile_spirv(enable_ray_query=False, use_tile_list=True))
    assert_true(rep_multi.valid, "v2 SurfaceShader PBR multi-lobe SPIR-V must be valid")

    var sh_unlit = SurfaceShader("v2_full_unlit", _eval_v2_full_shader, shading_model=SURFACE_SHADING_UNLIT)
    var rep_unlit = validate_spirv_module(sh_unlit.compile_spirv(enable_ray_query=False, use_tile_list=True))
    assert_true(rep_unlit.valid, "v2 SurfaceShader Unlit SPIR-V must be valid")

    # Verify standalone free `sample_grad` helper on BindlessTex2D validates in SPIR-V
    var dsl = ShaderDsl(push_words=4, enable_bindless=True)
    var b_tex = dsl.bindless_tex2d(0, 4096)
    var b_out = dsl.buffer[4](1)
    var gid = dsl.global_id_x()
    var uv = dsl.vec2_const(0.25, 0.75)
    var ddx = dsl.vec2_const(0.01, 0.0)
    var ddy = dsl.vec2_const(0.0, 0.01)
    var s4 = sample_grad(dsl, b_tex, dsl.u32(350), uv, ddx, ddy)
    b_out.store_vec4(b_out.base_word(gid), s4)
    var spv_free = dsl.finish()
    var rep_free = validate_spirv_module(spv_free)
    assert_true(rep_free.valid, "standalone sample_grad(dsl, bindless, 350, ...) SPIR-V must be valid")
    assert_true(_spv_contains_sample_grad(spv_free), "standalone sample_grad must emit Grad operand")

    # Verify upgraded 16-bit camera_raster_fragment_shader validates cleanly
    var cam_rep = validate_spirv_module(camera_raster_fragment_shader())
    assert_true(cam_rep.valid, "camera_raster_fragment_shader 16-bit bindless SPIR-V must be valid")


# ============================================================================
# 2. Typed 16-Float `ShaderParamBlock`, F6 `TweakPanel` & JSON Metadata
# ============================================================================

def test_shader_param_block_tweak_panel_and_json() raises:
    var pb = ShaderParamBlock()
    var s0 = pb.param_float("wave.speed", Float32(1.5), Float32(0.0), Float32(5.0), Float32(0.05))
    var s1 = pb.param_color("wave.tint", Vec3(0.2, 0.75, 0.95))
    var s2 = pb.param_vec3("wave.drift", Vec3(0.5, -0.25, 1.0), Float32(-2.0), Float32(2.0))
    assert_equal(s0, 0)
    assert_equal(s1, 1)
    assert_equal(s2, 4)
    assert_equal(pb.used_floats, 7)
    # Re-registering returns existing slot without consuming extra floats
    assert_equal(pb.param_float("wave.speed", Float32(9.0), Float32(0.0), Float32(10.0)), 0)
    assert_equal(pb.used_floats, 7)

    # Fill remaining 9 floats up to exact 16-float cap
    for k in range(9):
        var sk = pb.param_float("extra_" + String(k), Float32(k) * Float32(0.1), Float32(0.0), Float32(2.0))
        assert_equal(sk, 7 + k)
    assert_equal(pb.used_floats, SHADER_PARAM_MAX_FLOATS)
    assert_equal(pb.param_float("overflow_param", Float32(1.0)), -1)
    assert_equal(pb.param_vec3("overflow_vec3", Vec3(0.0, 0.0, 0.0)), -1)

    # Bind into F6 TweakPanel and round-trip live slider/color/vec3 edits
    var panel = TweakPanel()
    var reg_count = pb.register_into_tweak_panel(panel, prefix="shader")
    assert_equal(reg_count, 12)
    assert_true(panel.set("wave.speed", Float32(3.25)))
    assert_true(panel.set_color("wave.tint", Vec3(0.9, 0.3, 0.1)))
    assert_true(panel.set_vec3("wave.drift", Vec3(-1.5, 0.75, 0.25)))

    assert_true(pb.sync_from_tweak_panel(panel, prefix="shader"))
    assert_false(pb.sync_from_tweak_panel(panel, prefix="shader"), "second sync without edits must report False")
    assert_true(abs(pb.get_float("wave.speed") - Float32(3.25)) < Float32(1e-4))
    var tc = pb.get_color("wave.tint")
    assert_true(abs(tc.x - Float32(0.9)) < Float32(1e-4) and abs(tc.y - Float32(0.3)) < Float32(1e-4))
    var td = pb.get_vec3("wave.drift")
    assert_true(abs(td.x - Float32(-1.5)) < Float32(1e-4) and abs(td.z - Float32(0.25)) < Float32(1e-4))

    # Pack 16 floats to GPU UInt32 words
    var words = pb.pack_words()
    assert_equal(len(words), SHADER_PARAM_MAX_FLOATS)
    assert_true(abs(bitcast[DType.float32](words[0]) - Float32(3.25)) < Float32(1e-5))
    assert_true(abs(bitcast[DType.float32](words[1]) - Float32(0.9)) < Float32(1e-5))

    # Serialize metadata JSON for Studio/MCP/web
    var js = pb.to_metadata_json()
    assert_true(js.find('"used_floats":16').or_else(-1) >= 0)
    assert_true(js.find('"max_floats":16').or_else(-1) >= 0)
    assert_true(js.find('"name":"wave.speed"').or_else(-1) >= 0)
    assert_true(js.find('"kind":"float"').or_else(-1) >= 0)
    assert_true(js.find('"kind":"color"').or_else(-1) >= 0)
    assert_true(js.find('"kind":"vec3"').or_else(-1) >= 0)

    # Reset defaults restores initial values cleanly
    pb.reset_defaults()
    assert_true(abs(pb.get_float("wave.speed") - Float32(1.5)) < Float32(1e-5))

    # Verify SurfaceShader.extract_params() automatically discovers inline dsl.param_* declarations
    var sh = SurfaceShader("v2_param_extract", _eval_v2_full_shader)
    var extracted = sh.extract_params()
    assert_equal(extracted.used_floats, 7)
    assert_equal(len(extracted.specs), 3)
    assert_equal(extracted.specs[0].name, "wave.speed")
    assert_equal(extracted.specs[1].name, "wave.tint")
    assert_equal(extracted.specs[2].name, "wave.drift")


# ============================================================================
# 3. Structured SSA IR & Direct WGSL / GLSL ES 3.00 Emission + Golden Tests
# ============================================================================

def test_ssa_ir_and_wgsl_glsl_es300_transpilation() raises:
    var sh_full = SurfaceShader("v2_full_transpile", _eval_v2_full_shader)
    var ir = sh_full.compile_ir()
    assert_true(ir.is_portable, "pure ShaderDsl surface shader must be web-portable: " + ir.non_portable_reason)
    assert_true(ir.uses_texture, "IR must record texture usage")
    assert_true(ir.uses_sample_grad, "IR must record sample_grad usage")
    assert_true(ir.uses_wpo, "IR must record world_pos_offset usage")
    assert_true(ir.inst_count() > 80, "full math/noise/triplanar/loop shader must produce rich SSA IR")
    assert_true(ir.has_op(IR_OP_SAMPLE_GRAD), "IR must contain IR_OP_SAMPLE_GRAD")
    assert_true(ir.has_op(IR_OP_SAMPLE_LOD), "IR must contain IR_OP_SAMPLE_LOD")
    assert_true(ir.has_op(IR_OP_PARAM_F32), "IR must contain IR_OP_PARAM_F32")
    assert_true(ir.has_op(IR_OP_IF_BEGIN), "IR must contain structured if_begin")
    assert_true(ir.has_op(IR_OP_LOOP_BEGIN), "IR must contain structured loop_begin")

    var ir_dump = ir.dump_text()
    assert_true(ir_dump.find("shader_ir v2_full_transpile").or_else(-1) >= 0)
    assert_true(ir_dump.find("sample_grad").or_else(-1) >= 0)
    assert_true(ir_dump.find("param_f32").or_else(-1) >= 0)
    assert_true(ir_dump.find("out base_color.x").or_else(-1) >= 0)

    # Emit WGSL & GLSL ES 3.00 from SSA IR and verify structural validity
    var wgsl = emit_wgsl(ir)
    var glsl = emit_glsl_es300(ir)
    var v_wgsl = validate_wgsl_source(wgsl)
    var v_glsl = validate_glsl_es300_source(glsl)
    assert_true(v_wgsl.valid, "emitted WGSL must validate cleanly: " + v_wgsl.error)
    assert_true(v_glsl.valid, "emitted GLSL ES 3.00 must validate cleanly: " + v_glsl.error)

    # Check key language features in full WGSL output
    assert_true(wgsl.find("textureSampleGrad(flint_albedo_tex, flint_sampler,").or_else(-1) >= 0)
    assert_true(wgsl.find("textureSampleLevel(flint_albedo_tex, flint_sampler,").or_else(-1) >= 0)
    assert_true(wgsl.find("flint_params.data[0u].x").or_else(-1) >= 0)
    assert_true(wgsl.find("inverseSqrt(").or_else(-1) >= 0)
    assert_true(wgsl.find("loop {").or_else(-1) >= 0)
    assert_true(wgsl.find("if (").or_else(-1) >= 0)
    assert_true(wgsl.find("} else {").or_else(-1) >= 0)

    # Check key language features in full GLSL ES 3.00 output
    assert_true(glsl.startswith("#version 300 es\n"))
    assert_true(glsl.find("textureGrad(u_flint_albedo_tex,").or_else(-1) >= 0)
    assert_true(glsl.find("textureLod(u_flint_albedo_tex,").or_else(-1) >= 0)
    assert_true(glsl.find("u_flint_params[0].x").or_else(-1) >= 0)
    assert_true(glsl.find("inversesqrt(").or_else(-1) >= 0)
    assert_true(glsl.find("while (true) {").or_else(-1) >= 0)
    assert_true(glsl.find("fma(").or_else(-1) < 0, "GLSL ES 3.00 must never emit ES 3.20 fma()")

    # Determinism check: identical shaders produce byte-identical WGSL & GLSL ES 3.00
    assert_equal(wgsl, sh_full.compile_wgsl())
    assert_equal(glsl, sh_full.compile_glsl_es300())

    # Deterministic golden-string verification on minimal parametric + sample_grad + select shader
    var sh_min = SurfaceShader("golden_min", _eval_golden_minimal)
    var min_wgsl = sh_min.compile_wgsl()
    var min_glsl = sh_min.compile_glsl_es300()
    var min_glsl_splice = sh_min.compile_glsl_es300(include_version_header=False)
    assert_true(validate_wgsl_source(min_wgsl).valid)
    assert_true(validate_glsl_es300_source(min_glsl).valid)
    assert_true(validate_glsl_es300_source(min_glsl_splice, require_version_header=False).valid)
    assert_true(min_glsl_splice.find("#version 300 es").or_else(-1) < 0)

    # Verify exact golden parameter header & uniform mappings
    assert_true(min_wgsl.find("// Flint Engine v5 ShaderDsl v2 -> WGSL (shader: golden_min)\n").or_else(-1) >= 0)
    assert_true(min_wgsl.find("// param[0] gain (float)\n// param[1] tint (color)\n").or_else(-1) >= 0)
    assert_true(min_wgsl.find("flint_params.data[0u].x; // gain\n").or_else(-1) >= 0)
    assert_true(min_wgsl.find("flint_params.data[0u].y; // tint.r\n").or_else(-1) >= 0)
    assert_true(min_wgsl.find("flint_params.data[0u].z; // tint.g\n").or_else(-1) >= 0)
    assert_true(min_wgsl.find("flint_params.data[0u].w; // tint.b\n").or_else(-1) >= 0)
    # Verify WGSL select(false_val, true_val, cond) vs GLSL (cond ? true_val : false_val)
    assert_true(min_wgsl.find(" = select(").or_else(-1) >= 0)
    assert_true(min_glsl.find(" ? ").or_else(-1) >= 0 and min_glsl.find(" : ").or_else(-1) >= 0)
    assert_true(min_glsl.find("u_flint_params[0].x; // gain\n").or_else(-1) >= 0)
    assert_true(min_glsl.find("u_flint_params[0].y; // tint.r\n").or_else(-1) >= 0)
    assert_true(min_glsl.find("u_flint_params[0].z; // tint.g\n").or_else(-1) >= 0)
    assert_true(min_glsl.find("u_flint_params[0].w; // tint.b\n").or_else(-1) >= 0)


# ============================================================================
# 4. Adobe `.cube` 3D LUT Parser, `32^3` Sampler, Upload Desc & Presets
# ============================================================================

def test_cube_lut_3d_parser_sampler_and_presets() raises:
    # 1. Exact identity 32^3 LUT
    var id_lut = make_lut3d_identity(LUT3D_DEFAULT_SIZE)
    assert_true(id_lut.valid)
    assert_equal(id_lut.size, 32)
    assert_equal(len(id_lut.entries), 32 * 32 * 32)
    var probe = Vec3(0.173, 0.542, 0.889)
    var tri = id_lut.sample_trilinear(probe)
    var tet = id_lut.sample_tetrahedral(probe)
    assert_true(abs(tri.x - probe.x) < Float32(1e-5))
    assert_true(abs(tri.y - probe.y) < Float32(1e-5))
    assert_true(abs(tri.z - probe.z) < Float32(1e-5))
    assert_true(abs(tet.x - probe.x) < Float32(1e-5))
    assert_true(abs(tet.y - probe.y) < Float32(1e-5))
    assert_true(abs(tet.z - probe.z) < Float32(1e-5))

    # 2. Parse a custom .cube 3D LUT with comments, TITLE, DOMAIN_MIN/MAX
    var cube_src = String("# Test 2x2x2 Adobe .cube LUT\n")
    cube_src += 'TITLE "Warm Swap"\n'
    cube_src += "LUT_3D_SIZE 2\n"
    cube_src += "DOMAIN_MIN 0.0 0.0 0.0\n"
    cube_src += "DOMAIN_MAX 1.0 1.0 1.0\n\n"
    cube_src += "0.0 0.0 0.0\n"  # (0,0,0)
    cube_src += "1.0 0.2 0.0\n"  # (1,0,0)
    cube_src += "0.0 1.0 0.1\n"  # (0,1,0)
    cube_src += "1.0 1.0 0.2\n"  # (1,1,0)
    cube_src += "0.0 0.1 1.0\n"  # (0,0,1)
    cube_src += "1.0 0.3 1.0\n"  # (1,0,1)
    cube_src += "0.0 1.0 1.0\n"  # (0,1,1)
    cube_src += "1.0 1.0 1.0\n"  # (1,1,1)
    var parsed = parse_cube_lut_3d(cube_src)
    assert_true(parsed.valid, "valid .cube 3D LUT must parse: " + parsed.error)
    assert_equal(parsed.title, "Warm Swap")
    assert_equal(parsed.size, 2)
    var mid = parsed.sample_trilinear(Vec3(1.0, 0.0, 0.0))
    assert_true(abs(mid.x - Float32(1.0)) < Float32(1e-5) and abs(mid.y - Float32(0.2)) < Float32(1e-5))

    # 3. Round-trip serialize -> parse on resampled 32^3 LUT + upload descriptor
    var resampled = parsed.resample(32)
    assert_true(resampled.valid)
    assert_equal(resampled.size, 32)
    var serialized = serialize_cube_lut_3d(resampled)
    var reparsed = parse_cube_lut_3d(serialized)
    assert_true(reparsed.valid, "serialized 32^3 .cube LUT must re-parse cleanly: " + reparsed.error)
    var c_orig = resampled.sample_trilinear(Vec3(0.6, 0.3, 0.2))
    var c_rt = reparsed.sample_trilinear(Vec3(0.6, 0.3, 0.2))
    assert_true(abs(c_orig.x - c_rt.x) < Float32(1e-4) and abs(c_orig.y - c_rt.y) < Float32(1e-4) and abs(c_orig.z - c_rt.z) < Float32(1e-4))

    var upload = reparsed.build_upload_desc_32()
    assert_equal(upload.size, 32)
    assert_equal(upload.atlas_width, LUT3D_ATLAS_WIDTH)
    assert_equal(upload.atlas_height, LUT3D_ATLAS_HEIGHT)
    assert_equal(len(upload.rgba8_pixels), LUT3D_ATLAS_WIDTH * LUT3D_ATLAS_HEIGHT * 4)
    assert_equal(len(upload.rgba32f_pixels), LUT3D_ATLAS_WIDTH * LUT3D_ATLAS_HEIGHT * 4)
    # Check corner (r=31, g=0, b=0) -> x=31, y=0 matches (1.0, 0.2, 0.0)
    var off_r1 = (0 * LUT3D_ATLAS_WIDTH + 31) * 4
    assert_true(abs(upload.rgba32f_pixels[off_r1] - Float32(1.0)) < Float32(1e-3))
    assert_true(abs(upload.rgba32f_pixels[off_r1 + 1] - Float32(0.2)) < Float32(1e-3))

    # 4. Malformed .cube rejection
    assert_false(parse_cube_lut_3d("LUT_1D_SIZE 32\n0 0 0\n").valid)
    assert_false(parse_cube_lut_3d("LUT_3D_SIZE 4\n0 0 0\n").valid)
    assert_false(parse_cube_lut_3d("TITLE \"Empty\"\n").valid)

    # 5. Built-in zero-asset artistic LUT presets
    var lut_to = make_lut3d_cinematic_teal_orange()
    var lut_wf = make_lut3d_warm_filmic()
    var lut_ap = make_lut3d_anime_pastel()
    assert_true(lut_to.valid and lut_wf.valid and lut_ap.valid)
    var dark_grey = Vec3(0.15, 0.15, 0.15)
    var bright_grey = Vec3(0.80, 0.80, 0.80)
    var to_dark = lut_to.sample_trilinear(dark_grey)
    var to_bright = lut_to.sample_trilinear(bright_grey)
    assert_true(to_dark.z > to_dark.x, "teal-orange shadows should shift cooler (B > R)")
    assert_true(to_bright.x > to_bright.z, "teal-orange highlights should shift warmer (R > B)")
    var wf_bright = lut_wf.sample_trilinear(bright_grey)
    assert_true(wf_bright.x > wf_bright.z, "warm filmic highlights should lean warm (R > B)")
    var ap_dark = lut_ap.sample_trilinear(dark_grey)
    assert_true(ap_dark.y > dark_grey.y, "anime pastel should gently lift shadows")
    assert_equal(make_lut3d_preset("teal_orange").title, lut_to.title)
    assert_equal(make_lut3d_preset("warm_filmic").title, lut_wf.title)
    assert_equal(make_lut3d_preset("anime_pastel").title, lut_ap.title)

    # 6. Validate GPU 32^3 3D LUT + ASC-CDL SPIR-V compute pass & untouched default display shaders
    var lut_spv = aaa_lut3d_grade_shader()
    assert_true(validate_spirv_module(lut_spv).valid, "aaa_lut3d_grade_shader SPIR-V must be valid")
    assert_true(validate_spirv_module(aaa_display_tonemap_shader()).valid)
    assert_true(validate_spirv_module(aaa_display_tonemap_direct_shader()).valid)


# ============================================================================
# 5. Stylized Lookdev Passes & Opt-In Golden Safety (`sketch_effects.mojo`)
# ============================================================================

def test_stylized_lookdev_passes_and_opt_in_defaults() raises:
    # Default StylizedLookdevConfig MUST be strictly OFF (flags == 0)
    var def_cfg = StylizedLookdevConfig()
    assert_equal(def_cfg.flags, STYLIZED_FX_NONE)
    assert_false(def_cfg.is_active())

    var ghibli = StylizedLookdevConfig.preset_ghibli_watercolor()
    assert_true(ghibli.is_active())
    assert_true(ghibli.has_flag(STYLIZED_FX_KUWAHARA))
    assert_true(ghibli.has_flag(STYLIZED_FX_CREASE_INK))
    assert_true(ghibli.has_flag(STYLIZED_FX_LUT3D))
    assert_false(ghibli.has_flag(STYLIZED_FX_HALFTONE))

    var moebius = StylizedLookdevConfig.preset_moebius_ink()
    assert_true(moebius.has_flag(STYLIZED_FX_CREASE_INK))
    assert_true(moebius.has_flag(STYLIZED_FX_CROSS_HATCH))

    var comic = StylizedLookdevConfig.preset_comic_halftone()
    assert_true(comic.has_flag(STYLIZED_FX_CREASE_INK))
    assert_true(comic.has_flag(STYLIZED_FX_HALFTONE))

    # TweakPanel binding round-trip for StylizedLookdevConfig
    var panel = TweakPanel()
    _ = def_cfg.register_into_tweak_panel(panel, prefix="lookdev")
    assert_false(panel.on("lookdev.crease_ink"))
    assert_true(panel.set("lookdev.crease_ink", Float32(1.0)))
    assert_true(panel.set("lookdev.kuwahara", Float32(1.0)))
    assert_true(panel.set("lookdev.ink_strength", Float32(0.75)))
    assert_true(def_cfg.sync_from_tweak_panel(panel, prefix="lookdev"))
    assert_true(def_cfg.has_flag(STYLIZED_FX_CREASE_INK))
    assert_true(def_cfg.has_flag(STYLIZED_FX_KUWAHARA))
    assert_true(abs(def_cfg.ink_strength - Float32(0.75)) < Float32(1e-4))

    # Validate all 3 built-in stylized SPIR-V compute shaders + custom PostPassInputs shader
    var ink_rep = validate_spirv_module(stylized_crease_ink_shader())
    assert_true(ink_rep.valid, "stylized_crease_ink_shader SPIR-V must be valid")
    assert_true(ink_rep.instruction_count > 60)

    var kuw_rep = validate_spirv_module(stylized_kuwahara_painterly_shader())
    assert_true(kuw_rep.valid, "stylized_kuwahara_painterly_shader SPIR-V must be valid")
    assert_true(kuw_rep.instruction_count > 120)

    var hatch_rep = validate_spirv_module(stylized_hatch_halftone_shader())
    assert_true(hatch_rep.valid, "stylized_hatch_halftone_shader SPIR-V must be valid")
    assert_true(hatch_rep.instruction_count > 60)

    var custom_post_rep = validate_spirv_module(compile_post_pass(_custom_post_edge_tint))
    assert_true(custom_post_rep.valid, "custom compile_post_pass SPIR-V must be valid")

    # Verify default AgX + display grade CPU references remain exact/unchanged
    var agx_mid = eval_agx_tonemap_cpu(Vec3(0.18, 0.18, 0.18))
    assert_true(agx_mid.x > Float32(0.25) and agx_mid.x < Float32(0.65))
    var id_grade = eval_display_grade_cpu(agx_mid, Float32(1.0), Float32(1.0))
    assert_true(abs(id_grade.x - agx_mid.x) < Float32(1e-6))
    assert_true(abs(id_grade.y - agx_mid.y) < Float32(1e-6))
    assert_true(abs(id_grade.z - agx_mid.z) < Float32(1e-6))


def test_ir_first_validation_stage_dispatch_and_wpo_slicing() raises:
    # 1. Verify SurfaceShader IR-first compile_spirv + compile_wpo_wgsl / compile_wpo_glsl_es300
    var sh = SurfaceShader("ir_first_wpo_test", _eval_v2_full_shader)
    var ir = sh.compile_ir(optimize=True)
    var vrep = validate_ir(ir)
    assert_true(vrep.valid, "optimized SurfaceShader IR must pass pre-emission validation")

    var wpo_wgsl = sh.compile_wpo_wgsl()
    var wpo_glsl = sh.compile_wpo_glsl_es300()
    assert_true(wpo_wgsl.find("fn flint_eval_wpo").or_else(-1) >= 0)
    assert_true(wpo_glsl.find("vec3 flint_eval_wpo").or_else(-1) >= 0)
    assert_true(validate_wgsl_source(wpo_wgsl).valid, "WPO WGSL must validate")
    assert_true(validate_glsl_es300_source(wpo_glsl).valid, "WPO GLSL ES 3.00 must validate")

    # 2. Verify i32/vector/subgroup IR ops & const folding + stage_kind dispatch across SPIR-V, WGSL, GLSL
    var b = ShaderIrBuilder("ir_v2_vec_i32_compute", stage_kind=IR_STAGE_COMPUTE, workgroup_x=64, workgroup_y=1, workgroup_z=1)
    _ = b.add_storage_buffer(0, "out_buf", read_only=False)
    var gid = b.global_id_x()
    var ci1 = b.const_i32(7)
    var ci2 = b.const_i32(-3)
    var ci_sum = b.sadd(ci1, ci2)  # Folds to 4
    var f_sum = b.s_to_f(ci_sum)
    var v1 = b.vec3(f_sum, b.const_f32(1.0), b.const_f32(0.0))
    var v2 = b.vec3(b.const_f32(0.0), b.const_f32(1.0), b.const_f32(0.0))
    var cr = b.vec_cross(v1, v2)
    var dt = b.vec_dot(v1, cr)
    b.storage_store_f32(UInt32(0), gid, dt)
    var cg = b.build(optimize=True)
    assert_true(validate_ir(cg).valid, "compute IR with i32 + vec_dot + vec_cross must validate")
    var spv_c = lower_ir_to_spirv(cg)
    assert_true(validate_spirv_module(spv_c).valid, "lowered i32/vec compute SPIR-V must validate")
    var wgsl_c = emit_wgsl(cg)
    assert_true(wgsl_c.find("@compute").or_else(-1) >= 0 and wgsl_c.find("cross(").or_else(-1) >= 0 and wgsl_c.find("dot(").or_else(-1) >= 0)
    var glsl_c = emit_glsl_es300(cg)
    assert_true(glsl_c.find("cross(").or_else(-1) >= 0 and glsl_c.find("dot(").or_else(-1) >= 0)

    # 3. Verify vertex stage_kind dispatch across WGSL & GLSL ES 3.00
    var bv = ShaderIrBuilder("ir_v2_vert_stage", stage_kind=IR_STAGE_VERTEX)
    var c1 = bv.const_f32(1.0)
    var v_out = bv.vec3(c1, c1, c1)
    _ = bv.extract(v_out, UInt32(0))
    var vg = bv.build(optimize=False)
    assert_true(emit_wgsl(vg).find("fn flint_eval_wpo").or_else(-1) >= 0)
    assert_true(emit_glsl_es300(vg).find("vec3 flint_eval_wpo").or_else(-1) >= 0)

    # 4. Verify negative pre-emission validation rejects undeclared SSA operands & unmatched control flow
    var bad = ShaderIrBuilder("ir_bad_ssa", stage_kind=IR_STAGE_FRAGMENT)
    bad.if_begin(UInt32(9999))  # Undeclared SSA id + unclosed if_begin
    var bad_g = bad.build(optimize=False)
    var bad_rep = validate_ir(bad_g)
    assert_false(bad_rep.valid, "invalid IR must fail validate_ir()")


def _eval_v7_direct_surface_ir(mut b: ShaderIrBuilder):
    var ux = b.surface_input("uv.x")
    var uy = b.surface_input("uv.y")
    var t = b.surface_input("time")
    var gain = b.surface_param(0, Float32(1.25), "v7.gain")
    var uv = b.vec2(ux, uy)
    var sampled = b.sample_2d(uv, 1)

    # Identity-plus-scale mat4 * vec4 transform directly in ShaderIrGraph v2
    var z = b.const_f32(0.0)
    var one = b.const_f32(1.0)
    var c0 = b.vec4(gain, z, z, z)
    var c1 = b.vec4(z, one, z, z)
    var c2 = b.vec4(z, z, one, z)
    var c3 = b.vec4(z, z, z, one)
    var m = b.mat4_construct(c0, c1, c2, c3)
    var graded = b.mat4_mul_vec4(m, sampled)

    # Straight-line var_f32 -> store -> load to exercise mem2reg promotion
    var tmp_var = b.var_f32()
    var r_ch = b.extract(graded, UInt32(0))
    b.store_var(tmp_var, r_ch)
    var r_loaded = b.load_var(tmp_var, IR_TYPE_F32)
    var g_ch = b.extract(graded, UInt32(1))
    var b_ch = b.extract(graded, UInt32(2))
    var a_ch = b.extract(graded, UInt32(3))

    b.surface_output("base_color.x", r_loaded)
    b.surface_output("base_color.y", g_ch)
    b.surface_output("base_color.z", b_ch)
    b.surface_output("roughness", b.const_f32(0.35))
    b.surface_output("metallic", b.const_f32(0.1))
    b.surface_output("opacity", a_ch)
    # Vertex WPO displacement driven by time & gain
    var wpo_y = b.fmul(t, gain)
    b.surface_output("world_pos_offset.x", z)
    b.surface_output("world_pos_offset.y", wpo_y)
    b.surface_output("world_pos_offset.z", z)


def test_v7_direct_shader_ir_v2_spine() raises:
    # 1. Direct ShaderIrGraph v2 authoring on SurfaceShader (no SPIR-V reverse-lifting!)
    var sh = SurfaceShader.from_ir_builder("v7_direct_surface", _eval_v7_direct_surface_ir)
    var ir = sh.compile_ir(optimize=True)
    assert_true(ir.direct_authored, "SurfaceShader.from_ir_builder must produce direct_authored IR")
    assert_true(ir.uses_wpo, "direct IR with world_pos_offset must set uses_wpo")
    assert_true(ir.has_op(IR_OP_MAT4_CONSTRUCT), "direct IR must retain mat4_construct")
    assert_true(ir.has_op(IR_OP_MAT4_MUL_VEC4), "direct IR must retain mat4_mul_vec4")
    assert_true(ir.has_op(IR_OP_SAMPLE_2D), "direct IR must retain sample_2d")
    var vrep = validate_ir(ir)
    assert_true(vrep.valid, "direct SurfaceShader IR must pass validate_ir")

    # Verify SPIR-V GBuffer, WPO vertex, and forward-alpha lowering all validate cleanly!
    var spv_gbuf = sh.compile_spirv()
    assert_true(validate_spirv_module(spv_gbuf).valid, "direct IR GBuffer SPIR-V must validate")
    var spv_wpo = sh.compile_spirv_wpo_vertex()
    assert_true(validate_spirv_module(spv_wpo).valid, "direct IR WPO vertex SPIR-V must validate")
    var spv_fwd = sh.compile_spirv_forward_alpha()
    assert_true(validate_spirv_module(spv_fwd).valid, "direct IR forward-alpha SPIR-V must validate")

    # Verify WGSL & GLSL ES 3.00 emission for mat4 + sample_2d
    var wgsl = sh.compile_wgsl()
    var glsl = sh.compile_glsl_es300()
    assert_true(validate_wgsl_source(wgsl).valid, "direct IR WGSL must validate: " + validate_wgsl_source(wgsl).error)
    assert_true(validate_glsl_es300_source(glsl).valid, "direct IR GLSL must validate: " + validate_glsl_es300_source(glsl).error)
    assert_true(wgsl.find("mat4x4<f32>(").or_else(-1) >= 0)
    assert_true(glsl.find("mat4(").or_else(-1) >= 0)

    # 2. Verify mem2reg + dominator-scoped CSE pass stats
    var mb = ShaderIrBuilder("v7_mem2reg_cse", stage_kind=IR_STAGE_COMPUTE, workgroup_x=64, workgroup_y=1, workgroup_z=1)
    _ = mb.add_storage_buffer(0, "out_buf", read_only=False)
    var gid = mb.global_id_x()
    var a_val = mb.storage_load_f32(UInt32(0), gid)
    var b_val = mb.const_f32(2.0)
    # Straight-line var promoted by mem2reg
    var v_straight = mb.var_f32()
    var prod1 = mb.fmul(a_val, b_val)
    mb.store_var(v_straight, prod1)
    var loaded1 = mb.load_var(v_straight, IR_TYPE_F32)
    # Duplicate expression in same dominator scope eliminated by CSE
    var prod2 = mb.fmul(a_val, b_val)
    var sum_v = mb.fadd(loaded1, prod2)
    mb.storage_store_f32(UInt32(0), gid, sum_v)
    var mg = mb.build(optimize=False)
    # Sparse external IR must not require an array indexed by its highest SSA ID.
    # Renumbering a constant must preserve both the optimized code and validation.
    var sparse = mg.copy()
    var sparse_id = UInt32(0xFFFFFFE0)
    for i in range(len(sparse.insts)):
        ref ins = sparse.insts[i]
        if ins.result_id == b_val:
            ins.result_id = sparse_id
        if ins.b == b_val:
            ins.b = sparse_id
    assert_true(validate_ir(sparse).valid)
    var broken = sparse.copy()
    for i in range(len(broken.insts)):
        if broken.insts[i].b == sparse_id:
            broken.insts[i].b = sparse_id + 1
            break
    assert_true(not validate_ir(broken).valid)
    assert_equal(len(lower_ir_to_spirv(broken)), 0)
    _ = sparse.optimize_ir()
    var stats = mg.optimize_ir()
    assert_true(stats.mem2reg_promoted >= 1, "mem2reg must promote straight-line var_f32")
    assert_true(stats.cse_eliminated >= 1, "dominator CSE must eliminate duplicate fmul")
    assert_true(validate_ir(mg).valid, "mem2reg+CSE IR must validate")
    assert_true(validate_spirv_module(lower_ir_to_spirv(mg)).valid, "mem2reg+CSE SPIR-V must validate")
    assert_true(lower_ir_to_spirv(sparse) == lower_ir_to_spirv(mg))

    # 3. Verify storage-image load/store + mat4*mat4 in compute IR across SPIR-V, WGSL & GLSL
    var ib = ShaderIrBuilder("v7_img_mat4_compute", stage_kind=IR_STAGE_COMPUTE, workgroup_x=8, workgroup_y=8, workgroup_z=1)
    _ = ib.declare_image(0, "src_img", read_only=True)
    _ = ib.declare_image(1, "dst_img", read_only=False)
    var gx = ib.global_id_x()
    var gy = ib.global_id_y()
    var coord = ib.uvec2(gx, gy)
    var px = ib.image_load_rgba(0, coord)
    var z0 = ib.const_f32(0.0)
    var o1 = ib.const_f32(1.0)
    var ic0 = ib.vec4(o1, z0, z0, z0)
    var ic1 = ib.vec4(z0, o1, z0, z0)
    var ic2 = ib.vec4(z0, z0, o1, z0)
    var ic3 = ib.vec4(z0, z0, z0, o1)
    var m_id = ib.mat4_construct(ic0, ic1, ic2, ic3)
    var m_sq = ib.mat4_mul_mat4(m_id, m_id)
    var out_px = ib.mat4_mul_vec4(m_sq, px)
    ib.image_store_rgba(1, coord, out_px)
    var ig = ib.build(optimize=True)
    assert_true(ig.has_op(IR_OP_IMAGE_LOAD_RGBA) and ig.has_op(IR_OP_IMAGE_STORE_RGBA))
    assert_true(ig.has_op(IR_OP_MAT4_MUL_MAT4))
    assert_true(validate_ir(ig).valid, "storage-image + mat4 compute IR must validate")
    assert_true(validate_spirv_module(lower_ir_to_spirv(ig)).valid, "storage-image + mat4 SPIR-V must validate")
    var img_wgsl = emit_wgsl(ig)
    var img_glsl = emit_glsl_es300(ig)
    assert_true(img_wgsl.find("textureLoad(").or_else(-1) >= 0 and img_wgsl.find("textureStore(").or_else(-1) >= 0)
    assert_true(img_glsl.find("imageLoad(").or_else(-1) >= 0 and img_glsl.find("imageStore(").or_else(-1) >= 0)

    # 4. Verify standalone Stage I/O (`stage_input` / `stage_output`) in WGSL & GLSL ES 3.00
    var sb = ShaderIrBuilder("v7_stage_io_frag", stage_kind=IR_STAGE_FRAGMENT)
    var in_col = sb.stage_input(0, "in_color", IR_TYPE_VEC4)
    sb.stage_output(0, "out_color", in_col, IR_TYPE_VEC4)
    var sg = sb.build(optimize=True)
    assert_true(validate_ir(sg).valid, "stage I/O fragment IR must validate")
    var st_wgsl = emit_wgsl(sg)
    var st_glsl = emit_glsl_es300(sg)
    assert_true(st_wgsl.find("@location(0)").or_else(-1) >= 0 and st_wgsl.find("@fragment").or_else(-1) >= 0)
    assert_true(st_glsl.find("in vec4 in_color;").or_else(-1) >= 0 and st_glsl.find("layout(location = 0) out vec4 out_color;").or_else(-1) >= 0)
    assert_true(validate_wgsl_source(st_wgsl).valid)
    assert_true(validate_glsl_es300_source(st_glsl).valid)

    # 5. Negative validate_ir() checks: cross-nested CFG & operand type mismatches
    var bad_cfg = ShaderIrBuilder("v7_bad_cross_cfg", stage_kind=IR_STAGE_FRAGMENT)
    var cond_t = bad_cfg.const_bool(True)
    bad_cfg.if_begin(cond_t)
    bad_cfg.loop_begin()
    bad_cfg.if_end()    # Cross-nested! Innermost block is LOOP, not IF!
    bad_cfg.loop_end()
    var bad_cfg_rep = validate_ir(bad_cfg.build(optimize=False))
    assert_false(bad_cfg_rep.valid, "validate_ir must reject cross-nested IF/LOOP blocks")

    var bad_ty = ShaderIrBuilder("v7_bad_operand_type", stage_kind=IR_STAGE_FRAGMENT)
    var sf = bad_ty.const_f32(1.0)
    _ = bad_ty.mat4_mul_vec4(sf, sf)  # Wrong types: f32 instead of mat4 & vec4!
    var bad_ty_rep = validate_ir(bad_ty.build(optimize=False))
    assert_false(bad_ty_rep.valid, "validate_ir must reject mismatched mat4_mul_vec4 operand types")


def test_v9_single_path_ir_wgsl_bindings_and_lifo_validation() raises:
    # 1. Verify ShaderDsl records directly into ShaderIrGraph (`build_ir()`) without reverse-lifting
    var dsl = ShaderDsl(UInt32(5), group_width=8, group_height=8, push_words=4, ir_only=True)
    var b_out = dsl.buffer(0)
    var x = dsl.global_id_x()
    var gain = dsl.push_f32(0)
    var v = x.to_f32() * gain + Float32(1.0)
    b_out.store_f32(x, v)
    var direct_ir = dsl.build_ir("v9_direct_compute", List[ShaderIrOutput]())
    assert_true(validate_ir(direct_ir).valid, "v9: direct ShaderDsl.build_ir() must validate")
    assert_true(len(direct_ir.insts) >= 3, "v9: direct ShaderDsl.build_ir() must record IR ops directly")

    # 2. Verify WGSL WPO emission has zero `@group(1) @binding(6)` collision (`flint_audio` vs `flint_orm_tex`)
    var sh = SurfaceShader("v9_wpo_wgsl_bindings", _eval_v2_full_shader)
    var wpo_wgsl = sh.compile_wpo_wgsl()
    var first_b6 = wpo_wgsl.find("@group(1) @binding(6)").or_else(-1)
    if first_b6 >= 0:
        var second_b6 = wpo_wgsl.find("@group(1) @binding(6)", first_b6 + 1).or_else(-1)
        assert_equal(second_b6, -1, "v9: emit_surface_wpo_wgsl must not duplicate @group(1) @binding(6)")
    assert_true(validate_wgsl_source(wpo_wgsl).valid, "v9: WPO WGSL with non-colliding bindings must validate")

    # 3. Verify SurfaceShader upgraded SPIR-V WPO vertex & forward-alpha fragment shaders validate
    var wpo_spv = sh.compile_spirv_wpo_vertex()
    assert_true(validate_spirv_module(wpo_spv).valid, "v9: upgraded WPO vertex SPIR-V must validate")
    var alpha_spv = sh.compile_spirv_forward_alpha()
    assert_true(validate_spirv_module(alpha_spv).valid, "v9: upgraded forward-alpha SPIR-V must validate")

    # 4. Verify spirv_validate rejects non-LIFO / un-dominated merge blocks!
    var bad_spv = List[UInt32]()
    bad_spv.append(UInt32(0x07230203))  # magic
    bad_spv.append(UInt32(0x00010500))  # v1.5
    bad_spv.append(UInt32(0))
    bad_spv.append(UInt32(16))          # bound
    bad_spv.append(UInt32(0))
    bad_spv.append((UInt32(2) << 16) | UInt32(17))  # OpCapability Shader
    bad_spv.append(UInt32(1))
    bad_spv.append((UInt32(3) << 16) | UInt32(14))  # OpMemoryModel Logical GLSL450
    bad_spv.append(UInt32(0))
    bad_spv.append(UInt32(1))
    bad_spv.append((UInt32(5) << 16) | UInt32(15))  # OpEntryPoint GLCompute %4 "m"
    bad_spv.append(UInt32(5))
    bad_spv.append(UInt32(4))
    bad_spv.append(UInt32(0x0000006D))
    bad_spv.append(UInt32(0))
    bad_spv.append((UInt32(2) << 16) | UInt32(19))  # %1 = OpTypeVoid
    bad_spv.append(UInt32(1))
    bad_spv.append((UInt32(3) << 16) | UInt32(33))  # %2 = OpTypeFunction %1
    bad_spv.append(UInt32(2))
    bad_spv.append(UInt32(1))
    bad_spv.append((UInt32(2) << 16) | UInt32(20))  # %3 = OpTypeBool
    bad_spv.append(UInt32(3))
    bad_spv.append((UInt32(3) << 16) | UInt32(41))  # %10 = OpConstantTrue %3
    bad_spv.append(UInt32(3))
    bad_spv.append(UInt32(10))
    bad_spv.append((UInt32(5) << 16) | UInt32(54))  # %4 = OpFunction %1 None %2
    bad_spv.append(UInt32(1))
    bad_spv.append(UInt32(4))
    bad_spv.append(UInt32(0))
    bad_spv.append(UInt32(2))
    # Entry %5: outer OpSelectionMerge %8 -> BranchConditional %10 %6 %7
    bad_spv.append((UInt32(2) << 16) | UInt32(248))  # OpLabel %5
    bad_spv.append(UInt32(5))
    bad_spv.append((UInt32(3) << 16) | UInt32(247))  # OpSelectionMerge %8 None
    bad_spv.append(UInt32(8))
    bad_spv.append(UInt32(0))
    bad_spv.append((UInt32(4) << 16) | UInt32(250))  # OpBranchConditional %10 %6 %7
    bad_spv.append(UInt32(10))
    bad_spv.append(UInt32(6))
    bad_spv.append(UInt32(7))
    # Block %6: inner OpSelectionMerge %9 -> BranchConditional %10 %7 %8 (cross-nested: reaches %8 before %9!)
    bad_spv.append((UInt32(2) << 16) | UInt32(248))  # OpLabel %6
    bad_spv.append(UInt32(6))
    bad_spv.append((UInt32(3) << 16) | UInt32(247))  # OpSelectionMerge %9 None
    bad_spv.append(UInt32(9))
    bad_spv.append(UInt32(0))
    bad_spv.append((UInt32(4) << 16) | UInt32(250))  # OpBranchConditional %10 %7 %8
    bad_spv.append(UInt32(10))
    bad_spv.append(UInt32(7))
    bad_spv.append(UInt32(8))
    # Block %7 -> %8
    bad_spv.append((UInt32(2) << 16) | UInt32(248))  # OpLabel %7
    bad_spv.append(UInt32(7))
    bad_spv.append((UInt32(2) << 16) | UInt32(249))  # OpBranch %8
    bad_spv.append(UInt32(8))
    # Block %8 (outer merge reached before inner merge %9!) -> %9
    bad_spv.append((UInt32(2) << 16) | UInt32(248))  # OpLabel %8
    bad_spv.append(UInt32(8))
    bad_spv.append((UInt32(2) << 16) | UInt32(249))  # OpBranch %9
    bad_spv.append(UInt32(9))
    # Block %9: OpReturn (not dominated by inner header %6!)
    bad_spv.append((UInt32(2) << 16) | UInt32(248))  # OpLabel %9
    bad_spv.append(UInt32(9))
    bad_spv.append((UInt32(1) << 16) | UInt32(253))  # OpReturn
    bad_spv.append((UInt32(1) << 16) | UInt32(56))   # OpFunctionEnd
    var lifo_rep = validate_spirv_module(bad_spv)
    assert_false(lifo_rep.valid, "v9: spirv_validate must reject cross-nested / un-dominated merge blocks")


def _eval_v15_cdlod_wpo_and_rq(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var morph_f = inp.instance_param_f32()
    var dh = (inp.vertex_ao - dsl.f32(0.5)) * dsl.f32(8.0)
    return SurfaceShaderOutputs(
        base_color=inp.color,
        roughness=dsl.f32(0.7),
        metallic=dsl.f32(0.0),
        world_pos_offset=dsl.vec3(dsl.f32(0.0), dh * morph_f, dsl.f32(0.0)),
    )


def test_v15_wpo_vis_vs_forward_transpile_and_ray_query() raises:
    from flint.render.sota_mat_graph import BrushedSpunMetalNode, compile_sota_layered_material_shader

    var sh = SurfaceShader("v15_cdlod_wpo_test", _eval_v15_cdlod_wpo_and_rq)
    var vis_spv = sh.compile_spirv_wpo_vis_vertex()
    var fwd_spv = sh.compile_spirv_wpo_forward_vertex()
    assert_true(validate_spirv_module(vis_spv).valid, "v15: compile_spirv_wpo_vis_vertex validates")
    assert_true(validate_spirv_module(fwd_spv).valid, "v15: compile_spirv_wpo_forward_vertex validates")
    assert_true(len(vis_spv) != len(fwd_spv), "v15: VisBuffer WPO ABI and Forward-Alpha WPO ABI are distinct")

    var wgsl = sh.compile_wpo_wgsl()
    var glsl = sh.compile_wpo_glsl_es300()
    assert_true(wgsl.find("inp.instance_param").or_else(-1) >= 0 and wgsl.find("inp.vertex_ao").or_else(-1) >= 0, "v15: WGSL WPO emits live inp.instance_param & inp.vertex_ao")
    assert_true(glsl.find("inp.instance_param").or_else(-1) >= 0 and glsl.find("inp.vertex_ao").or_else(-1) >= 0, "v15: GLSL WPO emits live inp.instance_param & inp.vertex_ao")
    assert_true(validate_wgsl_source(wgsl).valid, "v15: WGSL WPO with instance_param validates")
    assert_true(validate_glsl_es300_source(glsl).valid, "v15: GLSL WPO with instance_param validates")

    # 7-arg SurfaceMaterialInputs fix in compile_sota_layered_material_shader
    var lay_spv = compile_sota_layered_material_shader(BrushedSpunMetalNode())
    assert_true(validate_spirv_module(lay_spv).valid, "v15: compile_sota_layered_material_shader validates")

    # IR_OP_RAY_QUERY lowering via ShaderIrBuilder -> lower_ir_to_spirv
    var rqb = ShaderIrBuilder("v15_rq_kernel", stage_kind=IR_STAGE_COMPUTE, workgroup_x=64, workgroup_y=1, push_words=4)
    _ = rqb.add_storage_buffer(0, "out", IR_TYPE_F32, False)
    var gid = rqb.global_id_x()
    var orig = rqb.vec3(rqb.const_f32(0.0), rqb.const_f32(2.0), rqb.const_f32(0.0))
    var dir = rqb.vec3(rqb.const_f32(0.0), rqb.const_f32(-1.0), rqb.const_f32(0.0))
    var hit_t = rqb.ray_query_hit_t(orig, dir, rqb.const_f32(0.001), rqb.const_f32(50.0), 23)
    rqb.storage_store_f32(0, gid, hit_t)
    var rq_ir = rqb.build()
    assert_true(validate_ir(rq_ir).valid, "v15: IR_OP_RAY_QUERY validates")
    var rq_spv = lower_ir_to_spirv(rq_ir)
    assert_true(validate_spirv_module(rq_spv).valid, "v15: IR_OP_RAY_QUERY lowers to valid SPIR-V")


def test_v16_strict_ir_only_default_and_surface_shader() raises:
    # #004/#016: ShaderDsl defaults to `ir_only=True` and SurfaceShader.compile_spirv lowers strictly via IR (including enable_ray_query)
    var dsl_def = ShaderDsl(push_words=4)
    assert_true(dsl_def._box[0].ir_only, "v16 #004: ShaderDsl() defaults to ir_only=True")
    var sh_ir = SurfaceShader("v16_strict_ir", _eval_v2_full_shader)
    var spv_no_rq = sh_ir.compile_spirv(enable_ray_query=False)
    var spv_rq = sh_ir.compile_spirv(enable_ray_query=True)
    assert_true(len(spv_no_rq) > 100 and spv_no_rq[0] == UInt32(0x07230203), "v16 #016: SurfaceShader.compile_spirv(enable_ray_query=False) IR SPIR-V valid")
    assert_true(len(spv_rq) > 100 and spv_rq[0] == UInt32(0x07230203), "v16 #016: SurfaceShader.compile_spirv(enable_ray_query=True) IR SPIR-V valid")


def test_v17_use_rq_fix_and_ir_only_svgf_gi() raises:
    from flint.render.aaa_gi_svgf import (
        sota_gi_path_bilateral_upsample_shader,
        sota_gi_path_lowres_resolve_shader,
        svgf_atrous_shader,
        svgf_atrous_shader_specialized,
    )

    # #004: SurfaceShader.compile_spirv honors `use_rq` cleanly on both False and True paths
    var sh17 = SurfaceShader("v17_use_rq_fix", _eval_v2_full_shader)
    var spv_off = sh17.compile_spirv(enable_ray_query=False)
    var spv_on = sh17.compile_spirv(enable_ray_query=True)
    assert_true(validate_spirv_module(spv_off).valid, "v17 #004: SurfaceShader.compile_spirv(False) validates")
    assert_true(validate_spirv_module(spv_on).valid, "v17 #004: SurfaceShader.compile_spirv(True) validates")

    # #010: ir_only=True svgf_atrous_shader_specialized (with z_slope) + reduced-res GI resolve/upsample
    var spv_at_on = svgf_atrous_shader_specialized[True]()
    var spv_at_off = svgf_atrous_shader_specialized[False]()
    var spv_at_def = svgf_atrous_shader()
    assert_true(validate_spirv_module(spv_at_on).valid, "v17 #010: ir_only=True svgf_atrous_shader_specialized[True] validates")
    assert_true(validate_spirv_module(spv_at_off).valid, "v17 #010: ir_only=True svgf_atrous_shader_specialized[False] validates")
    assert_true(len(spv_at_on) > len(spv_at_off) and len(spv_at_on) == len(spv_at_def), "v17 #010: edge-stop z_slope specialization emits distinct IR")

    var spv_gi_res = sota_gi_path_lowres_resolve_shader(enable_ray_query=False)
    var spv_gi_res_rq = sota_gi_path_lowres_resolve_shader(enable_ray_query=True)
    var spv_gi_up = sota_gi_path_bilateral_upsample_shader()
    assert_true(validate_spirv_module(spv_gi_res).valid, "v17 #010: ir_only=True sota_gi_path_lowres_resolve_shader(False) validates")
    assert_true(validate_spirv_module(spv_gi_res_rq).valid, "v17 #010: ir_only=True sota_gi_path_lowres_resolve_shader(True) validates")
    assert_true(validate_spirv_module(spv_gi_up).valid, "v17 #010: ir_only=True sota_gi_path_bilateral_upsample_shader validates")
    assert_true(len(spv_gi_res_rq) > len(spv_gi_res), "v17 #010: RQ low-res resolve emits ray query IR ops")


def test_v18_pack_f16x2_ir_and_svgf_temporal_ir_only() raises:
    from flint.render.shader_dsl import (
        IR_OP_PACK_F16X2,
        IR_OP_UNPACK_F16X2,
        ShaderDsl,
        ShaderIrOutput,
        ir_op_name,
        pack_f16x2,
        unpack_f16x2,
        validate_ir,
    )
    from flint.render.aaa_gi_svgf import svgf_temporal_reproject_shader
    from flint.render.spirv import MODEL_GL_COMPUTE

    # #010: Direct IR_OP_PACK_F16X2 & IR_OP_UNPACK_F16X2 in ir_only=True ShaderDsl
    assert_equal(ir_op_name(IR_OP_PACK_F16X2), "pack_f16x2", "v18 #010: IR_OP_PACK_F16X2 name")
    assert_equal(ir_op_name(IR_OP_UNPACK_F16X2), "unpack_f16x2", "v18 #010: IR_OP_UNPACK_F16X2 name")
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=1, push_words=4, ir_only=True)
    var buf = dsl.buffer[2](0)
    var gid = dsl.global_id_x()
    var a = dsl.push_f32(0)
    var b = dsl.push_f32(1)
    var pk1 = pack_f16x2(a, b)
    var pk2 = pack_f16x2(a, b)  # Pure CSE candidate
    var unp = unpack_f16x2(pk1)
    buf.store_u32(gid * UInt32(2), pk2)
    buf.store_f32(gid * UInt32(2) + UInt32(1), unp[0] + unp[1])
    var graph = dsl.build_ir("v18_pack_f16x2_test", List[ShaderIrOutput]())
    assert_true(graph.has_op(IR_OP_PACK_F16X2), "v18 #010: IR graph contains IR_OP_PACK_F16X2")
    assert_true(graph.has_op(IR_OP_UNPACK_F16X2), "v18 #010: IR graph contains IR_OP_UNPACK_F16X2")
    var vres = validate_ir(graph)
    assert_true(vres.valid, "v18 #010: IR_OP_PACK_F16X2 / IR_OP_UNPACK_F16X2 graph passes SSA validation")
    var spv_pk = dsl.finish()
    assert_true(validate_spirv_module(spv_pk).valid, "v18 #010: pack_f16x2/unpack_f16x2 SPIR-V validates")

    # #010: svgf_temporal_reproject_shader migrated to ir_only=True!
    var spv_reproj = svgf_temporal_reproject_shader()
    assert_true(
        validate_spirv_module(spv_reproj).valid,
        "v18 #010: ir_only=True svgf_temporal_reproject_shader validates cleanly",
    )


def test_v19_sota_mat_graph_ir_only_and_v19a_shaders() raises:
    from flint.render.shader_dsl import (
        IR_OP_ATAN2,
        IR_OP_SPEC_CONST_BOOL,
        IR_OP_SPEC_CONST_U32,
        validate_ir,
    )
    from flint.render.sota_mat_graph import (
        BrushedSpunMetalNode,
        compile_sota_layered_material_ir,
        compile_sota_layered_material_shader,
    )
    from flint.render.aaa_post_tsr import (
        BIND_TSR4_CUR_TEX,
        BIND_TSR4_LOCK_IMG,
        BIND_TSR4_OIT,
        TSR4_STORAGE_COUNT,
        aaa_tsr_v4_pack_inputs_shader,
        tsr_v4_mip_bias,
    )
    from flint.render.aaa_foliage_field import (
        BIND_FOLIAGE_CLUSTERS,
        BIND_FOLIAGE_VSM_ATLAS,
        FOLIAGE_CEL_SLOT_BASE,
        FOLIAGE_STORAGE_COUNT,
        foliage_cel_table_slot,
        foliage_cull_indirect_compute_shader,
        foliage_forward_fragment_shader,
    )
    from flint.render.aaa_gi_svgf import sota_gi_path_lowres_resolve_shader

    # #004: SotaMatGraph ir_only=True + atan2_f + OpSpecConstant + optimize_ir + validate_spirv_module
    var spun = BrushedSpunMetalNode(strength=Float32(0.85), band=Float32(0.42), window_r=Float32(0.15))
    var ir_mat = compile_sota_layered_material_ir(spun, optimize=True)
    assert_equal(ir_mat.non_portable_reason, "", "v19 #004: zero raw_module() escape in SotaMatGraph")
    assert_true(ir_mat.has_op(IR_OP_ATAN2), "v19 #004: BrushedSpunMetalNode emits IR_OP_ATAN2 via atan2_f")
    assert_true(ir_mat.has_op(IR_OP_SPEC_CONST_BOOL), "v19 #004: SotaMatGraph emits IR_OP_SPEC_CONST_BOOL")
    assert_true(ir_mat.has_op(IR_OP_SPEC_CONST_U32), "v19 #004: SotaMatGraph emits IR_OP_SPEC_CONST_U32")
    assert_true(validate_ir(ir_mat).valid, "v19 #004: SotaMatGraph IR passes SSA/CFG validation")
    var spv_mat = compile_sota_layered_material_shader(spun)
    assert_true(len(spv_mat) > 100 and validate_spirv_module(spv_mat).valid, "v19 #004: SotaMatGraph SPIR-V validates")

    # #007: TSR4 OIT reactive binding + native 1.0x mip bias == 0.0
    assert_equal(TSR4_STORAGE_COUNT, 3, "v19 #007: TSR4_STORAGE_COUNT == 3 (HDR, POST, OIT)")
    assert_equal(BIND_TSR4_OIT, 2, "v19 #007: BIND_TSR4_OIT == 2")
    assert_equal(BIND_TSR4_CUR_TEX, 3, "v19 #007: BIND_TSR4_CUR_TEX shifted cleanly to 3")
    assert_equal(BIND_TSR4_LOCK_IMG, 8, "v19 #007: BIND_TSR4_LOCK_IMG shifted cleanly to 8")
    assert_true(validate_spirv_module(aaa_tsr_v4_pack_inputs_shader()).valid, "v19 #007: TSR4 pack shader validates")
    assert_true(
        abs(tsr_v4_mip_bias(Float32(1.0), extra_bias=Float32(-0.42))) < Float32(1e-5),
        "v19 #007: native 1.0x mip bias must be 0.0 even when extra_bias is passed",
    )
    assert_true(
        abs(tsr_v4_mip_bias(Float32(0.5), extra_bias=Float32(-0.42)) - Float32(-1.42)) < Float32(1e-4),
        "v19 #007: sub-native 0.5x mip bias applies log2(0.5) + extra_bias",
    )

    # #015: Stylized foliage clustered lights + non-colliding cel slot base
    assert_equal(FOLIAGE_STORAGE_COUNT, 8, "v19 #015: FOLIAGE_STORAGE_COUNT == 8")
    assert_equal(BIND_FOLIAGE_CLUSTERS, 7, "v19 #015: BIND_FOLIAGE_CLUSTERS == 7")
    assert_equal(BIND_FOLIAGE_VSM_ATLAS, 8, "v19 #015: BIND_FOLIAGE_VSM_ATLAS == 8")
    assert_equal(FOLIAGE_CEL_SLOT_BASE, 3, "v19 #015: FOLIAGE_CEL_SLOT_BASE == 3")
    assert_equal(foliage_cel_table_slot(0, 6), -1, "v19 #015: PBR grass species 0 uses no cel slot")
    assert_equal(foliage_cel_table_slot(3, 3), -1, "v19 #015: cel grass never collides with character slots 0..2")
    assert_equal(foliage_cel_table_slot(3, 5), 3, "v19 #015: species 3 maps to dedicated slot 3")
    assert_equal(foliage_cel_table_slot(4, 5), 4, "v19 #015: species 4 maps to dedicated slot 4")
    assert_true(validate_spirv_module(foliage_cull_indirect_compute_shader()).valid, "v19 #015: foliage cull validates")
    assert_true(validate_spirv_module(foliage_forward_fragment_shader()).valid, "v19 #015: foliage fragment validates")

    # #010: Generalized PATH (scale==1 / accumulate) + WRC resolve shaders validate
    assert_true(validate_spirv_module(sota_gi_path_lowres_resolve_shader(False)).valid, "v19 #010: generalized GI resolve(False) validates")
    assert_true(validate_spirv_module(sota_gi_path_lowres_resolve_shader(True)).valid, "v19 #010: generalized GI resolve(True) validates")


def test_v20a_render_9_of_10_shaders_skinning_and_cluster_dag() raises:
    from flint.assets.meshlet import AaaGeometryPool
    from flint.assets.mesh_builder import MeshBuilder
    from flint.core.math import Vec3
    from flint.render.aaa_gi_svgf import (
        AAA_SHADE_CLASS_STANDARD_PBR,
        aaa_deferred_shade_class_shader,
    )
    from flint.render.aaa_skinning_rt import aaa_dq_skinning_shader
    from flint.render.aaa_visbuffer import BIND_AAA_CLUSTERS, BIND_AAA_SKINNING, BIND_AAA_VERTICES
    from flint.render.material_graph import (
        StandardPbrMaterialNode,
        TriplanarWeatherMaterialNode,
        compile_surface_material_shader,
    )
    from flint.render.octa_impostor import (
        impostor_resolve_normal_ao_shader,
        impostor_visbuffer_resolve_shader,
    )
    from flint.render.sota_geometry_cluster_dag import (
        SOTA_DAG_RECORD_WORDS,
        build_cluster_dag,
        cook_cluster_dag_into_pool,
    )

    # 1. #004: compile_surface_material_shader gated through validate_spirv_module
    var spv_std = compile_surface_material_shader(StandardPbrMaterialNode())
    var spv_tri = compile_surface_material_shader(TriplanarWeatherMaterialNode())
    assert_true(len(spv_std) > 64 and validate_spirv_module(spv_std).valid, "v20 #004: StandardPbrMaterialNode SPIR-V validates")
    assert_true(len(spv_tri) > 64 and validate_spirv_module(spv_tri).valid, "v20 #004: TriplanarWeatherMaterialNode SPIR-V validates")

    # 2. #010: VisBuffer shade shader gates off redundant 2-ray RT AO in SOTA_GI_MODE_PATH
    var spv_shade_rq = aaa_deferred_shade_class_shader(True, AAA_SHADE_CLASS_STANDARD_PBR, False)
    var rep_shade = validate_spirv_module(spv_shade_rq)
    assert_true(rep_shade.valid and rep_shade.has_ray_query, "v20 #010: VisBuffer shade RQ shader validates with SOTA_GI_MODE_PATH AO gate")

    # 3. #015: Impostor resolve shader binds BIND_AAA_CLUSTERS and AaaCelParams cel shading
    var spv_imp = impostor_resolve_normal_ao_shader()
    var spv_imp_alias = impostor_visbuffer_resolve_shader()
    assert_true(validate_spirv_module(spv_imp).valid, "v20 #015: impostor_resolve_normal_ao_shader validates")
    assert_equal(len(spv_imp), len(spv_imp_alias), "v20 #015: impostor_visbuffer_resolve_shader matches resolve shader")
    # Verify OpDecorate <id> Binding BIND_AAA_CLUSTERS (op=71, wc>=4, dec=33, val=12) is emitted!
    var has_clusters_bind = False
    var wi = 5
    while wi < len(spv_imp):
        var hdr = spv_imp[wi]
        var wc = Int(hdr >> UInt32(16))
        var op = Int(hdr & UInt32(0xFFFF))
        if wc <= 0:
            break
        if op == 71 and wc >= 4 and spv_imp[wi + 2] == UInt32(33) and spv_imp[wi + 3] == UInt32(BIND_AAA_CLUSTERS):
            has_clusters_bind = True
            break
        wi += wc
    assert_true(has_clusters_bind, "v20 #015: impostor resolve binds BIND_AAA_CLUSTERS for clustered punctual lights")

    # 4. #046: GPU skinning shader with Gram-Schmidt tangent orthonormalization validates
    var spv_skin = aaa_dq_skinning_shader(BIND_AAA_VERTICES, BIND_AAA_SKINNING)
    assert_true(len(spv_skin) > 100 and validate_spirv_module(spv_skin).valid, "v20 #046: GPU skinning shader with Gram-Schmidt validates")

    # 5. #065: Repaired cook_cluster_dag_into_pool (_record_span, packed_primary, real self/parent error, LOD slices)
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), rings=14, segments=20)
    var sphere = mb^.finish()
    var dag = build_cluster_dag(sphere)
    assert_true(len(dag.clusters) > 0, "v20 #065: build_cluster_dag built clusters")

    # 5a. packed_primary=True mode
    var pool_p = AaaGeometryPool(packed_primary=True)
    var res_p = cook_cluster_dag_into_pool(pool_p, sphere, 3, dag)
    ref ep = res_p[0]
    ref rec_p = res_p[1]
    assert_equal(ep.meshlet_count, len(dag.clusters), "v20 #065: packed_primary cooked all DAG clusters")
    assert_equal(ep.vertex_count, 0, "v20 #065: packed_primary deferred 48 B/vert vertices")
    assert_equal(len(pool_p.vertex_words), 0, "v20 #065: packed_primary left vertex_words empty")
    assert_true(pool_p.packed_primary_deferred_bytes > 0, "v20 #065: tracked deferred bytes")
    assert_equal(len(pool_p.packed_meshlets.meshlets), ep.meshlet_count, "v20 #065: packed_meshlets 1:1 with DAG clusters")
    assert_equal(len(pool_p.mesh_spans), 1, "v20 #065: _record_span recorded span")
    assert_true(pool_p.mesh_spans[0].live and pool_p.mesh_spans[0].packed_meshlet_count == ep.meshlet_count, "v20 #065: span packed count exact")
    assert_equal(len(rec_p), ep.meshlet_count * SOTA_DAG_RECORD_WORDS, "v20 #065: DAG records match cluster count")
    assert_true(ep.lod_count >= 1, "v20 #065: real LOD slices populated")
    if dag.levels >= 2:
        assert_true(ep.lod_count >= 2, "v20 #065: multi-level DAG populated >=2 LOD slices")
    for mi in range(len(pool_p.meshlets)):
        assert_true(
            pool_p.meshlets[mi].self_error <= pool_p.meshlets[mi].parent_error,
            "v20 #065: monotonic self_error <= parent_error packed in meshlet header",
        )

    # Regular (non-DAG) meshes must also report zero unpacked vertices
    # until a pass such as local shadow mapping requests real draw ranges.
    var deferred = AaaGeometryPool(packed_primary=True)
    var first = deferred.append_mesh_reusing(sphere, 3)
    var second = deferred.append_mesh_reusing(sphere, 4)
    assert_equal(first.vertex_count, 0)
    assert_equal(second.vertex_count, 0)
    assert_equal(len(deferred.index_words), 0)
    var unpacked = deferred.materialize_unpacked_vertices()
    assert_true(unpacked > 0)
    assert_equal(deferred.meshes[0].first_index, 0)
    assert_equal(deferred.meshes[1].first_index, 3 * first.triangle_count)
    assert_equal(len(deferred.index_words), 3 * (first.triangle_count + second.triangle_count))
    assert_equal(deferred.materialize_unpacked_vertices(), unpacked)

    # 5b. packed_primary=False (unpacked) mode
    var pool_u = AaaGeometryPool(packed_primary=False)
    var res_u = cook_cluster_dag_into_pool(pool_u, sphere, 3, dag)
    ref eu = res_u[0]
    assert_equal(eu.meshlet_count, len(dag.clusters), "v20 #065: unpacked cooked all DAG clusters")
    assert_equal(eu.vertex_count, len(sphere.positions) // 3, "v20 #065: unpacked populated vertex_count")
    assert_true(len(pool_u.vertex_words) >= eu.vertex_count * 12, "v20 #065: unpacked populated vertex_words")
    assert_equal(len(pool_u.mesh_spans), 1, "v20 #065: unpacked _record_span recorded span")
    assert_equal(pool_u.mesh_spans[0].vertex_count, eu.vertex_count, "v20 #065: unpacked span vertex_count exact")


def _spv_binding_var_id(words: List[UInt32], binding: UInt32) -> UInt32:
    """Returns the SPIR-V variable result-id decorated with `Binding == binding`, or 0 if absent."""
    var i = 5
    while i < len(words):
        var w = words[i]
        var op = w & UInt32(0xFFFF)
        var wc = Int(w >> UInt32(16))
        if wc <= 0 or i + wc > len(words):
            break
        # OpDecorate(71) <target> Binding(33) <binding>
        if op == UInt32(71) and wc >= 4 and words[i + 2] == UInt32(33) and words[i + 3] == binding:
            return words[i + 1]
        i += wc
    return UInt32(0)


def _spv_count_buffer_stores(words: List[UInt32], buf_var_id: UInt32) -> Int:
    """Counts `OpStore` instructions targeting `OpAccessChain` pointers derived from `buf_var_id`."""
    var ptrs = List[UInt32]()
    var stores = 0
    var i = 5
    while i < len(words):
        var w = words[i]
        var op = w & UInt32(0xFFFF)
        var wc = Int(w >> UInt32(16))
        if wc <= 0 or i + wc > len(words):
            break
        # OpAccessChain(65) <type> <res> <base> ...
        if op == UInt32(65) and wc >= 4 and words[i + 3] == buf_var_id:
            ptrs.append(words[i + 2])
        # OpStore(62) <ptr> <obj>
        elif op == UInt32(62) and wc >= 3:
            var dst = words[i + 1]
            for pi in range(len(ptrs)):
                if ptrs[pi] == dst:
                    stores += 1
                    break
        i += wc
    return stores


def _spv_has_buffer_nmax_merge(words: List[UInt32], buf_var_id: UInt32) -> Bool:
    """Verifies a SPIR-V module performs `store(buf, bitcast(NMax(bitcast(load(buf)), val)))`."""
    var buf_ptrs = List[UInt32]()
    var loaded_vals = List[UInt32]()
    var nmax_vals = List[UInt32]()
    var i = 5
    while i < len(words):
        var w = words[i]
        var op = w & UInt32(0xFFFF)
        var wc = Int(w >> UInt32(16))
        if wc <= 0 or i + wc > len(words):
            break
        if op == UInt32(65) and wc >= 4 and words[i + 3] == buf_var_id:
            buf_ptrs.append(words[i + 2])
        elif op == UInt32(61) and wc >= 4:  # OpLoad <ty> <res> <ptr>
            var src = words[i + 3]
            for pi in range(len(buf_ptrs)):
                if buf_ptrs[pi] == src:
                    loaded_vals.append(words[i + 2])
                    break
        elif op == UInt32(124) and wc >= 4:  # OpBitcast <ty> <res> <operand>
            var src = words[i + 3]
            for li in range(len(loaded_vals)):
                if loaded_vals[li] == src:
                    loaded_vals.append(words[i + 2])
                    break
            for ni in range(len(nmax_vals)):
                if nmax_vals[ni] == src:
                    nmax_vals.append(words[i + 2])
                    break
        elif op == UInt32(12) and wc >= 7 and words[i + 4] == UInt32(80):  # OpExtInst GLSL.std.450 NMax(80)
            var op_a = words[i + 5]
            var op_b = words[i + 6]
            var uses_load = False
            for li in range(len(loaded_vals)):
                if loaded_vals[li] == op_a or loaded_vals[li] == op_b:
                    uses_load = True
                    break
            if uses_load:
                nmax_vals.append(words[i + 2])
        elif op == UInt32(62) and wc >= 3:  # OpStore <ptr> <obj>
            var dst = words[i + 1]
            var val = words[i + 2]
            var dst_is_buf = False
            for pi in range(len(buf_ptrs)):
                if buf_ptrs[pi] == dst:
                    dst_is_buf = True
                    break
            if dst_is_buf:
                for ni in range(len(nmax_vals)):
                    if nmax_vals[ni] == val:
                        return True
        i += wc
    return False


def test_v21a_fxaa_tsr4_reactive_max_and_parallel_materials() raises:
    """Verifies v21-A deliverables:
      - #007: FXAA binds `BIND_TSR4_META_TEX` for true linear depth (`tex_meta.z`) & both FXAA and TSR4
              Karis/RCAS store write full upscaled `b_hdr[0..7]` (RGB, depth, velocity, oct normal).
      - #013: Water, RT glass, and HZB SSR glass perform monotonic `max` reactive mask merge on `b_oit`.
      - #080: `PbrMaps.to_periodic_pbr_set` parallel bake & row-parallel `synthesize_micro_material`
              match serial output bit-for-bit across all 8 microstructure materials.
    """
    from flint.render.aaa_post_tsr import (
        BIND_TSR4_CUR_TEX,
        BIND_TSR4_HDR,
        BIND_TSR4_META_TEX,
        BIND_TSR4_OUT_IMG,
        aaa_fxaa_upscale_spatial_fallback_shader,
        aaa_tsr_v4_image_resolve_shader,
    )
    from flint.render.aaa_visbuffer import BIND_AAA_OIT_NODES
    from flint.render.aaa_water import aaa_water_refract_shader
    from flint.render.aaa_glass import aaa_glass_hzb_ssr_refract_shader, aaa_glass_refract_shader
    from flint.ml.diffusion.materials import PbrMaps
    from flint.procedural.micro_materials import micro_material_ids, synthesize_micro_material

    # 1. #007: FXAA spatial fallback binds `BIND_TSR4_META_TEX` & writes full 8-word `b_hdr[0..7]`
    var fxaa_spv = aaa_fxaa_upscale_spatial_fallback_shader()
    assert_true(validate_spirv_module(fxaa_spv).valid, "v21-A #007: FXAA fallback SPIR-V must validate")
    var fxaa_hdr = _spv_binding_var_id(fxaa_spv, UInt32(BIND_TSR4_HDR))
    var fxaa_cur = _spv_binding_var_id(fxaa_spv, UInt32(BIND_TSR4_CUR_TEX))
    var fxaa_meta = _spv_binding_var_id(fxaa_spv, UInt32(BIND_TSR4_META_TEX))
    var fxaa_out = _spv_binding_var_id(fxaa_spv, UInt32(BIND_TSR4_OUT_IMG))
    assert_true(fxaa_hdr != 0 and fxaa_cur != 0 and fxaa_out != 0, "v21-A #007: FXAA binds HDR/CUR/OUT")
    assert_true(fxaa_meta != 0, "v21-A #007: FXAA binds BIND_TSR4_META_TEX for true linear depth + velocity")
    var fxaa_hdr_stores = _spv_count_buffer_stores(fxaa_spv, fxaa_hdr)
    assert_equal(fxaa_hdr_stores, 8, "v21-A #007: FXAA writes all 8 words b_hdr[0..7] (RGB+depth+vel+octN)")

    # 1b. #007: TSR4 image resolve (`emit_tsr4_karis_rcas_store_spv`) writes full 8-word `b_hdr[0..7]`
    var tsr4_spv = aaa_tsr_v4_image_resolve_shader()
    assert_true(validate_spirv_module(tsr4_spv).valid, "v21-A #007: TSR4 image resolve SPIR-V must validate")
    var tsr4_hdr = _spv_binding_var_id(tsr4_spv, UInt32(BIND_TSR4_HDR))
    assert_true(tsr4_hdr != 0, "v21-A #007: TSR4 binds BIND_TSR4_HDR")
    var tsr4_hdr_stores = _spv_count_buffer_stores(tsr4_spv, tsr4_hdr)
    assert_equal(tsr4_hdr_stores, 8, "v21-A #007: TSR4 Karis/RCAS store writes all 8 words b_hdr[0..7]")

    # 2. #013: Monotonic `max` reactive mask merge in water + RT glass + HZB SSR glass
    var w_no_rt = aaa_water_refract_shader(False)
    var w_rt = aaa_water_refract_shader(True)
    var g_rt = aaa_glass_refract_shader()
    var g_hzb = aaa_glass_hzb_ssr_refract_shader()
    assert_true(validate_spirv_module(w_no_rt).valid, "v21-A #013: water(no_rt) SPIR-V valid")
    assert_true(validate_spirv_module(w_rt).valid, "v21-A #013: water(rt) SPIR-V valid")
    assert_true(validate_spirv_module(g_rt).valid, "v21-A #013: RT glass SPIR-V valid")
    assert_true(validate_spirv_module(g_hzb).valid, "v21-A #013: HZB SSR glass SPIR-V valid")
    var w_no_rt_oit = _spv_binding_var_id(w_no_rt, UInt32(BIND_AAA_OIT_NODES))
    var w_rt_oit = _spv_binding_var_id(w_rt, UInt32(BIND_AAA_OIT_NODES))
    var g_rt_oit = _spv_binding_var_id(g_rt, UInt32(BIND_AAA_OIT_NODES))
    var g_hzb_oit = _spv_binding_var_id(g_hzb, UInt32(BIND_AAA_OIT_NODES))
    assert_true(_spv_has_buffer_nmax_merge(w_no_rt, w_no_rt_oit), "v21-A #013: water(no_rt) uses monotonic NMax reactive merge")
    assert_true(_spv_has_buffer_nmax_merge(w_rt, w_rt_oit), "v21-A #013: water(rt) uses monotonic NMax reactive merge")
    assert_true(_spv_has_buffer_nmax_merge(g_rt, g_rt_oit), "v21-A #013: RT glass uses monotonic NMax reactive merge")
    assert_true(_spv_has_buffer_nmax_merge(g_hzb, g_hzb_oit), "v21-A #013: HZB SSR glass uses monotonic NMax reactive merge")

    # 3a. #080: `PbrMaps.to_periodic_pbr_set` parallel vs serial bit-identical parity
    var pm = PbrMaps()
    var p_sz = 32
    var p_n = p_sz * p_sz
    pm.size = p_sz
    pm.basecolor = List[Float32](length=p_n * 3, fill=Float32(0.0))
    pm.normal = List[Float32](length=p_n * 3, fill=Float32(0.5))
    pm.height = List[Float32](length=p_n, fill=Float32(0.5))
    pm.roughness = List[Float32](length=p_n, fill=Float32(0.4))
    pm.metallic = List[Float32](length=p_n, fill=Float32(0.1))
    for y in range(p_sz):
        for x in range(p_sz):
            var idx = y * p_sz + x
            var u = Float32(x) / Float32(p_sz)
            var v = Float32(y) / Float32(p_sz)
            pm.basecolor[idx * 3] = Float32(0.2) + Float32(0.6) * u
            pm.basecolor[idx * 3 + 1] = Float32(0.3) + Float32(0.5) * v
            pm.basecolor[idx * 3 + 2] = Float32(0.4)
            pm.normal[idx * 3] = Float32(0.5)
            pm.normal[idx * 3 + 1] = Float32(0.5)
            pm.normal[idx * 3 + 2] = Float32(1.0)
            pm.height[idx] = Float32(0.25) + Float32(0.5) * (Float32((x ^ y) & 7) / Float32(7.0))
            pm.roughness[idx] = Float32(0.2) + Float32(0.6) * v
            pm.metallic[idx] = Float32(0.8) if ((x + y) & 1) == 0 else Float32(0.0)
    var pbr_par = pm.to_periodic_pbr_set("v21a_diff_test", parallel=True)
    var pbr_ser = pm.to_periodic_pbr_set("v21a_diff_test", parallel=False)
    assert_equal(len(pbr_par.albedo.pixels), p_n, "v21-A #080: PbrMaps parallel size matches")
    for i in range(p_n):
        assert_equal(pbr_par.albedo.pixels[i], pbr_ser.albedo.pixels[i], "v21-A #080: PbrMaps albedo bit-identical")
        assert_equal(pbr_par.normal.pixels[i], pbr_ser.normal.pixels[i], "v21-A #080: PbrMaps normal bit-identical")
        assert_equal(pbr_par.orm.pixels[i], pbr_ser.orm.pixels[i], "v21-A #080: PbrMaps ORM bit-identical")
        assert_equal(pbr_par.bent_normal.pixels[i], pbr_ser.bent_normal.pixels[i], "v21-A #080: PbrMaps bent_normal bit-identical")
        assert_equal(pbr_par.aux.pixels[i], pbr_ser.aux.pixels[i], "v21-A #080: PbrMaps aux bit-identical")
        assert_equal(pbr_par.heights[i], pbr_ser.heights[i], "v21-A #080: PbrMaps heights bit-identical")

    # 3b. #080: `synthesize_micro_material` row-parallel vs serial bit-identical parity across all 8 materials
    var mids = micro_material_ids()
    assert_equal(len(mids), 8, "v21-A #080: 8 specialized microstructure materials")
    var m_res = 48
    var m_n = m_res * m_res
    for mi in range(len(mids)):
        var mid = mids[mi]
        var mp_par = synthesize_micro_material(mid, resolution=m_res, seed=UInt32(101 + mi), parallel=True)
        var mp_ser = synthesize_micro_material(mid, resolution=m_res, seed=UInt32(101 + mi), parallel=False)
        for i in range(m_n):
            assert_equal(mp_par.albedo.pixels[i], mp_ser.albedo.pixels[i], "v21-A #080: micro albedo bit-identical")
            assert_equal(mp_par.normal.pixels[i], mp_ser.normal.pixels[i], "v21-A #080: micro normal bit-identical")
            assert_equal(mp_par.orm.pixels[i], mp_ser.orm.pixels[i], "v21-A #080: micro ORM bit-identical")
            assert_equal(mp_par.bent_normal.pixels[i], mp_ser.bent_normal.pixels[i], "v21-A #080: micro bent_normal bit-identical")
            assert_equal(mp_par.aux.pixels[i], mp_ser.aux.pixels[i], "v21-A #080: micro aux bit-identical")
            assert_equal(mp_par.heights[i], mp_ser.heights[i], "v21-A #080: micro heights bit-identical")


def main() raises:
    print("[Flint v5] ShaderDsl v2 Multi-Target & Stylized Lookdev Suite")
    test_bindless_16bit_and_sample_grad_spirv()
    print("  [PASS] (1) 16-bit bindless slots, sample_grad & multi-model SurfaceShader SPIR-V")
    test_shader_param_block_tweak_panel_and_json()
    print("  [PASS] (2) Typed 16-float ShaderParamBlock, F6 TweakPanel binding & JSON metadata")
    test_ssa_ir_and_wgsl_glsl_es300_transpilation()
    print("  [PASS] (3) Structured SSA IR & direct WGSL / GLSL ES 3.00 emission + golden checks")
    test_cube_lut_3d_parser_sampler_and_presets()
    print("  [PASS] (4) Pure-Mojo .cube 3D LUT parser, 32^3 trilinear/tetrahedral sampler & presets")
    test_stylized_lookdev_passes_and_opt_in_defaults()
    print("  [PASS] (5) Stylized lookdev passes (ink/Kuwahara/hatch/halftone) & opt-in golden safety")
    test_ir_first_validation_stage_dispatch_and_wpo_slicing()
    print("  [PASS] (6) IR-first validation, i32/vec/stage dispatch & dead-output WPO slicing")
    test_v7_direct_shader_ir_v2_spine()
    print("  [PASS] (7) v7 Direct ShaderIrGraph v2 spine (mat4, storage images, stage I/O, mem2reg+CSE, CFG/type validation, WPO+alpha SPIR-V)")
    test_v9_single_path_ir_wgsl_bindings_and_lifo_validation()
    print("  [PASS] (8) v9 Single-path ShaderDsl->IR, zero WGSL binding-6 collision, WPO/alpha SPIR-V & LIFO/dominance validator")
    test_v15_wpo_vis_vs_forward_transpile_and_ray_query()
    print("  [PASS] (9) v15 #077 Split WPO VisBuffer/Forward SPIR-V, WGSL/GLSL instance_param+vertex_ao, 7-arg SotaMatGraph & IR_OP_RAY_QUERY")
    test_v16_strict_ir_only_default_and_surface_shader()
    print("  [PASS] (10) v16 #004/#016 Strict IR-only ShaderDsl default & SurfaceShader.compile_spirv(use_rq) IR lowering")
    test_v17_use_rq_fix_and_ir_only_svgf_gi()
    print("  [PASS] (11) v17 #004/#010 use_rq fix, ir_only=True svgf_atrous z_slope & reduced-res SOTA_GI_MODE_PATH resolve/upsample")
    test_v18_pack_f16x2_ir_and_svgf_temporal_ir_only()
    print("  [PASS] (12) v18 #010 IR_OP_PACK_F16X2/UNPACK_F16X2 lowering & ir_only=True svgf_temporal_reproject_shader")
    test_v19_sota_mat_graph_ir_only_and_v19a_shaders()
    print("  [PASS] (13) v19-A #004/#007/#010/#015 SotaMatGraph ir_only, TSR4 OIT reactive, foliage clusters/cel & generalized GI resolve")
    test_v20a_render_9_of_10_shaders_skinning_and_cluster_dag()
    print("  [PASS] (14) v20-A #004/#010/#015/#046/#065 material SPIR-V gate, PATH AO gate, impostor clusters+cel, Gram-Schmidt skinning & cluster DAG pool")
    test_v21a_fxaa_tsr4_reactive_max_and_parallel_materials()
    print("  [PASS] (15) v21-A #007/#013/#080 FXAA/TSR4 b_hdr[0..7] depth+vel+octN, water/glass monotonic NMax reactive merge & parallel PBR/micro-materials")
    print("[Flint v5] ALL ShaderDsl v2 tests PASSED!")
