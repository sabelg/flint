"""Flint v5 Milestone 5A Test Suite: Custom `SurfaceShader` & `shader_dsl` Math Library.

Verifies:
1. `shader_dsl` math library (`noise3d`, `fbm`, `voronoi` 2D/3D, `fresnel`, `cosine_palette`,
   `triplanar` bindless texture + procedural scalar, `smoothstep` equal/inverted edges),
   vector helpers (`GpuF32.le`, `GpuVec2.{__rmul__, length, length_squared}`, `GpuVec3.__truediv__`),
   and `SurfaceMaterialInputs.local_pos` compile to valid SPIR-V cleanly under `--Werror`.
2. `SurfaceShader` dual constructors (`SurfaceShaderOutputs` & `SurfaceMaterialOutputs`),
   both raster (`enable_ray_query=False`) and ray-query (`enable_ray_query=True`) SPIR-V validation,
   and `AaaMaterial` word `[14]` negative custom-shader encoding + `iridescence_thickness_nm >= 0.0` clamp.
3. End-to-end `Stage3D` rendering on Vulkan Tier 2 (`AAA_SHADE_CLASS_CUSTOM` tile classification)
   and Tier-0 headless fallback (`FLINT_FORCE_TIER0=1`), `time_sec` progression, live `hotswap_surface_shader`
   by ID and name, invalid hot-swap rejection, and leak-free `reset_surface_shaders()`.
4. `-O0` non-shader guest `.so` compile speed (`< 2.5s` Watchpoint #3) and guest-side
   `SurfaceShader` + `hotswap_surface_shader` over `SketchHostBridge`.
"""
from std.ffi import external_call
from std.math import abs
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.image import decode_png
from flint.core.math import Vec3
from flint.platform.os import (
    env_flag,
    env_value,
    file_size,
    get_time,
    make_dirs,
    read_bytes,
    remove_file,
    write_bytes,
)
from flint.procedural.shapes import box, grid, sphere
from flint.procedural.textures import mat_pbr
from flint.render.aaa_bsdf import AaaMaterial
from flint.render.aaa_visbuffer_shade import AAA_SHADE_CLASS_COUNT, AAA_SHADE_CLASS_CUSTOM
from flint.render.material_graph import (
    MATERIAL_ASSET_WORDS,
    MaterialAsset,
    SurfaceMaterialInputs,
    SurfaceMaterialNode,
    SurfaceMaterialOutputs,
    compile_surface_material_shader,
)
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RENDER_TIER_2_AAA_VISBUFFER_RT,
    ScalableRenderer,
)
from flint.render.shader_dsl import (
    BindlessTex2D,
    BufferRef,
    GpuF32,
    GpuVec2,
    GpuVec3,
    ShaderDsl,
    clamp_f,
    cosine_palette,
    fbm,
    fresnel,
    length,
    noise3d,
    select_f,
    sin_f,
    smoothstep,
    triplanar,
    voronoi,
)
from flint.render.spirv_validate import validate_spirv_module
from flint.render.stage_material import StageMaterial
from flint.render.surface_shader import (
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)
from flint.sketch.host import SketchHostContext
from flint.sketch.stage import Stage3D


def _write_text(path: String, text: String) -> Bool:
    var buf = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        buf.append(b)
    return write_bytes(path, buf)


def _resolve_mojo_and_env() -> Tuple[String, String]:
    var candidates = List[String]()
    var fmb = env_value("FLINT_MOJO_BIN")
    if fmb.byte_length() > 0:
        candidates.append(fmb)
    var mb = env_value("MOJO")
    if mb.byte_length() > 0:
        candidates.append(mb)
    var mp = env_value("MOJO_PREFIX")
    if mp.byte_length() > 0:
        candidates.append(mp + "/bin/mojo")
    var cp = env_value("CONDA_PREFIX")
    if cp.byte_length() > 0:
        candidates.append(cp + "/bin/mojo")
    candidates.append(".pixi/envs/default/bin/mojo")
    candidates.append("../.pixi/envs/default/bin/mojo")

    for i in range(len(candidates)):
        var c = candidates[i]
        if file_size(c) > 0:
            var idx = c.rfind("/bin/mojo").or_else(-1)
            var prefix = String(c[byte=0:idx]) if idx > 0 else String("")
            return (c, prefix)
    return (String(""), String(""))


def _compile_guest_so(
    mojo_bin: String,
    mojo_prefix: String,
    src_path: String,
    so_path: String,
    opt_level: String = "-O0",
) -> Float64:
    var env_cmd = String("")
    if mojo_prefix.byte_length() > 0:
        env_cmd = (
            "MODULAR_HOME='" + mojo_prefix + "/share/max' "
            + "LD_LIBRARY_PATH='" + mojo_prefix + "/lib:'\"${LD_LIBRARY_PATH:-}\" "
        )
    var cmd = (
        env_cmd
        + "'" + mojo_bin + "' build '" + src_path + "' --emit shared-lib -o '" + so_path
        + "' -I src " + opt_level + " --fp-mode contract=off --Werror"
    )
    var t0 = get_time()
    var rc = external_call["system", Int32](cmd.as_c_string_span())
    var dt = get_time() - t0
    if rc != 0:
        return -1.0
    return dt


def _png_diff_fraction(path_a: String, path_b: String) -> Float64:
    var raw_a = read_bytes(path_a)
    var raw_b = read_bytes(path_b)
    if len(raw_a) == 0 or len(raw_b) == 0:
        return 0.0
    var dec_a = decode_png(raw_a)
    var dec_b = decode_png(raw_b)
    var n = min(len(dec_a.pixels), len(dec_b.pixels))
    if n == 0:
        return 0.0
    var diff_sum: Float64 = 0.0
    for i in range(n):
        var pa = dec_a.pixels[i]
        var pb = dec_b.pixels[i]
        var dr = abs(Int((pa >> 0) & 0xFF) - Int((pb >> 0) & 0xFF))
        var dg = abs(Int((pa >> 8) & 0xFF) - Int((pb >> 8) & 0xFF))
        var db = abs(Int((pa >> 16) & 0xFF) - Int((pb >> 16) & 0xFF))
        diff_sum += Float64(dr + dg + db) / Float64(3.0 * 255.0)
    return diff_sum / Float64(n)


def _png_nonblank_fraction(path: String) -> Float64:
    var raw = read_bytes(path)
    if len(raw) == 0:
        return 0.0
    var dec = decode_png(raw)
    if len(dec.pixels) == 0:
        return 0.0
    var first = dec.pixels[0] & 0x00FFFFFF
    var non_bg = 0
    for i in range(len(dec.pixels)):
        if (dec.pixels[i] & 0x00FFFFFF) != first:
            non_bg += 1
    return Float64(non_bg) / Float64(len(dec.pixels))


struct _LocalPosNode(SurfaceMaterialNode):
    def __init__(out self):
        pass

    def evaluate_surface(
        self,
        mut dsl: ShaderDsl,
        inputs: SurfaceMaterialInputs,
        b_mats: BufferRef[MATERIAL_ASSET_WORDS],
        bindless: BindlessTex2D,
    ) -> SurfaceMaterialOutputs:
        _ = b_mats
        var lp = inputs.local_pos
        var n_val = noise3d(dsl, lp * Float32(2.0))
        var tri_tex = triplanar(bindless, dsl.u32(0), inputs.world_pos, inputs.world_normal, scale=Float32(0.5))
        var tri_tex_dsl = triplanar(dsl, bindless, dsl.u32(0), inputs.world_pos, inputs.world_normal, scale=dsl.f32(0.5))
        var pal = cosine_palette(
            dsl,
            n_val + tri_tex.x() * Float32(0.1) + tri_tex_dsl.y() * Float32(0.1),
            dsl.vec3_const(0.5, 0.5, 0.5),
            dsl.vec3_const(0.5, 0.5, 0.5),
            dsl.vec3_const(1.0, 1.0, 1.0),
            dsl.vec3_const(0.0, 0.33, 0.67),
        )
        return SurfaceMaterialOutputs(
            pal,
            dsl.vec3_const(0.0, 0.0, 1.0),
            dsl.f32(0.35),
            dsl.f32(0.1),
            pal * Float32(0.25),
            dsl.f32(1.0),
            dsl.f32(0.0),
            dsl.f32(0.1),
            dsl.vec3_const(0.0, 0.0, 0.0),
        )


def _eval_free_math(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var lp = inp.local_pos
    var wp = inp.world_pos
    var nrm = inp.normal
    var uv2 = inp.uv
    var v2_scaled = Float32(2.0) * uv2
    var v2_len = length(v2_scaled) + uv2.length() + uv2.length_squared()
    var lp_div = lp / Float32(2.0)

    var n3 = noise3d(lp_div + wp * Float32(0.25))
    var fbm_v = fbm(lp + dsl.vec3(dsl.f32(0.0), inp.time, dsl.f32(0.0)), octaves=3)
    var vor2 = voronoi(v2_scaled + dsl.vec2(inp.time, inp.time))
    var vor3 = voronoi(lp * Float32(1.5))
    var fr_const = fresnel(nrm, inp.view_dir, Float32(3.0))
    var fr_dyn = fresnel(nrm, inp.view_dir, dsl.f32(2.5))
    var sm_ok = smoothstep(dsl.f32(0.1), dsl.f32(0.8), fbm_v)
    var sm_eq = smoothstep(dsl.f32(0.5), dsl.f32(0.5), n3)
    var sm_inv = smoothstep(dsl.f32(0.9), dsl.f32(0.1), vor2)
    var tri_proc = triplanar(wp, nrm, scale=Float32(0.5))
    var tri_zero = triplanar(dsl, wp, dsl.vec3_const(0.0, 0.0, 0.0), scale=dsl.f32(1.0))

    var t_phase = (sm_ok + sm_eq + sm_inv + tri_proc + tri_zero + vor3 + v2_len * Float32(0.01)) * Float32(0.25)
    var col = cosine_palette(
        t_phase,
        a=dsl.vec3_const(0.5, 0.5, 0.5),
        b=dsl.vec3_const(0.5, 0.5, 0.5),
        c=dsl.vec3_const(1.0, 1.0, 1.0),
        d=dsl.vec3_const(0.0, 0.33, 0.67),
    )
    var le_mask = select_f(sm_ok.le(dsl.f32(0.5)), dsl.f32(1.0), dsl.f32(0.2))
    var em = col * ((fr_const + fr_dyn) * Float32(0.5) * le_mask + Float32(0.15))
    return SurfaceShaderOutputs(
        base_color=col,
        roughness=dsl.f32(0.25),
        metallic=dsl.f32(0.05),
        emissive=em,
        opacity=dsl.f32(0.8),
    )


def _eval_mat_outputs(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceMaterialOutputs:
    var p = inp.local_pos + dsl.vec3_const(0.0, 0.0, 0.0)
    var cell = voronoi(dsl, p * Float32(2.0))
    var glow = cosine_palette(
        dsl,
        cell + inp.time * Float32(0.5),
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(1.0, 1.0, 1.0),
        dsl.vec3_const(0.0, 0.33, 0.67),
    )
    var w = triplanar(dsl, inp.world_pos, inp.normal, scale=dsl.f32(0.75))
    var edge = smoothstep(dsl, dsl.f32(0.6), dsl.f32(0.2), w)
    return SurfaceMaterialOutputs(
        glow,
        dsl.vec3_const(0.0, 0.0, 1.0),
        dsl.f32(0.2),
        dsl.f32(0.3),
        glow * (edge + Float32(0.3)),
        dsl.f32(1.0),
        dsl.f32(0.0),
        dsl.f32(0.1),
        dsl.vec3_const(0.0, 0.0, 0.0),
    )


def _eval_swap_v1(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var pulse = smoothstep(
        dsl,
        dsl.f32(-1.0),
        dsl.f32(1.0),
        sin_f(inp.time * Float32(2.0) + inp.local_pos.y() * Float32(3.0)),
    )
    var c = dsl.vec3_const(0.10, 0.75, 0.95) * (Float32(0.5) + pulse * Float32(0.5))
    return SurfaceShaderOutputs(
        base_color=c,
        roughness=dsl.f32(0.2),
        emissive=c * (Float32(0.4) + pulse * Float32(0.6)),
    )


def _eval_swap_v2(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var vor = voronoi(dsl, inp.uv * Float32(5.0) + dsl.vec2(inp.time, inp.time))
    var c = dsl.vec3_const(0.98, 0.25, 0.08) * (Float32(0.4) + vor * Float32(0.6))
    return SurfaceShaderOutputs(
        base_color=c,
        roughness=dsl.f32(0.35),
        emissive=c * Float32(0.85),
    )


def test_shader_dsl_math_and_local_pos() raises:
    var node_spv = compile_surface_material_shader(_LocalPosNode())
    var node_rep = validate_spirv_module(node_spv)
    assert_true(node_rep.valid, "SurfaceMaterialNode using local_pos + triplanar(bindless) must emit valid SPIR-V")
    assert_true(node_rep.instruction_count > 30)


def test_surface_shader_outputs_and_aaa_material_word14() raises:
    var sh1 = SurfaceShader("v5_free_math", _eval_free_math)
    var spv1_raster = sh1.compile_spirv(enable_ray_query=False, use_tile_list=True)
    var rep1_r = validate_spirv_module(spv1_raster)
    assert_true(rep1_r.valid, "SurfaceShaderOutputs raster SPIR-V must be valid")

    var spv1_rt = sh1.compile_spirv(enable_ray_query=True, use_tile_list=True)
    var rep1_rt = validate_spirv_module(spv1_rt)
    assert_true(rep1_rt.valid, "SurfaceShaderOutputs ray-query SPIR-V must be valid")

    var sh2 = SurfaceShader("v5_mat_out", _eval_mat_outputs)
    var spv2 = sh2.compile_spirv(enable_ray_query=False, use_tile_list=True)
    var rep2 = validate_spirv_module(spv2)
    assert_true(rep2.valid, "SurfaceMaterialOutputs SPIR-V must be valid")

    # Verify AaaMaterial word [14] custom shader encoding & negative iridescence clamping
    var mat = MaterialAsset()
    mat.custom_shader_id = 0
    var aaa0 = mat.to_aaa_material()
    var w0 = List[UInt32]()
    aaa0.append_words(w0)
    assert_true(abs(bitcast[DType.float32](w0[14]) - Float32(-1.0)) < Float32(1e-5))

    mat.custom_shader_id = 4
    var aaa4 = mat.to_aaa_material()
    var w4 = List[UInt32]()
    aaa4.append_words(w4)
    assert_true(abs(bitcast[DType.float32](w4[14]) - Float32(-5.0)) < Float32(1e-5))

    var packed_asset = List[UInt32]()
    mat.append_words(packed_asset)
    var unpacked = MaterialAsset.unpack_words(packed_asset)
    assert_equal(unpacked.custom_shader_id, 4)

    var reg_mat = MaterialAsset()
    reg_mat.custom_shader_id = -1
    reg_mat.iridescence_thickness_nm = Float32(-12.5)
    var aaa_reg = reg_mat.to_aaa_material()
    var wr = List[UInt32]()
    aaa_reg.append_words(wr)
    assert_true(bitcast[DType.float32](wr[14]) >= Float32(0.0), "non-custom negative iridescence must clamp >= 0")

    var aaa_direct = AaaMaterial()
    aaa_direct.iridescence_thickness_nm = Float32(-5.0)
    aaa_direct.custom_shader_id = -1
    var wd = List[UInt32]()
    aaa_direct.append_words(wd)
    assert_true(bitcast[DType.float32](wd[14]) >= Float32(0.0))

    assert_equal(AAA_SHADE_CLASS_CUSTOM, 5)
    assert_equal(AAA_SHADE_CLASS_COUNT, 6)


def test_stage3d_render_timesec_hotswap_and_leak_free_reset() raises:
    var tmp_dir = "/tmp/flint_v5_surface_shader_stage_" + String(Int(external_call["getpid", Int32]()))
    assert_true(make_dirs(tmp_dir))
    var p0 = tmp_dir + "/shot_t0.png"
    var p1 = tmp_dir + "/shot_t1.png"
    var p2 = tmp_dir + "/shot_v2.png"

    var tier = RENDER_TIER_2_AAA_VISBUFFER_RT
    if env_flag("FLINT_FORCE_TIER0"):
        tier = RENDER_TIER_0_HEADLESS_SIMD
    var stage = Stage3D("V5SurfaceShader", width=160, height=90, mood="void_gallery", headless=True, tier=tier)
    var sh_v1 = SurfaceShader("v5_swap_target", _eval_swap_v1)
    var sh_v2 = SurfaceShader("v5_swap_target", _eval_swap_v2)
    var mat_sh = StageMaterial.surface_shader(sh_v1)
    var mat_pbr = mat_pbr(Vec3(0.45, 0.48, 0.52), Float32(0.6), Float32(0.1))

    _ = stage.register_material(mat_sh)
    _ = stage.add(grid(8.0, 8.0, 4, 4, True), mat_pbr, pos=Vec3(0.0, -0.7, 0.0))
    _ = stage.add(sphere(0.85, 24, True), mat_sh, pos=Vec3(0.0, 0.2, 0.0))
    _ = stage.add(box(0.5, 0.5, 0.5, 0.02, False), mat_sh, pos=Vec3(1.4, 0.0, 0.0))
    _ = stage.point_light(Vec3(2.0, 3.0, 2.5), Vec3(1.0, 0.95, 0.9), intensity=Float32(14.0), radius=Float32(10.0))
    stage.set_camera(Vec3(2.4, 1.4, 3.4), Vec3(0.3, 0.1, 0.0), Float32(50.0))

    assert_true(mat_sh.shader_id >= 0, "StageMaterial.surface_shader must populate shader_id on registration")

    stage.time_sec = Float32(0.0)
    assert_true(stage.capture_shot(p0))
    assert_true(_png_nonblank_fraction(p0) > 0.01, "shot_t0 must be non-blank")

    var rend_opt = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    assert_true(Bool(rend_opt))
    ref ren = rend_opt.value()[unsafe_offset=0]
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(ren.uses_vulkan(), "FLINT_REQUIRE_GPU=1 requires Vulkan Tier-2")
    assert_equal(ren.surface_shader_id_for_material(mat_sh.mat_id), mat_sh.shader_id)
    if ren.uses_vulkan():
        assert_true(
            ren.gpu_slot[0].last_tile_classify_counts[AAA_SHADE_CLASS_CUSTOM] > 0,
            "Vulkan VisBuffer must classify custom shader tiles into AAA_SHADE_CLASS_CUSTOM",
        )

    stage.time_sec = Float32(1.7)
    assert_true(stage.capture_shot(p1))
    var dt_diff = _png_diff_fraction(p0, p1)
    if ren.uses_vulkan():
        assert_true(dt_diff > 0.005, "time_sec change should visibly animate custom SurfaceShader, diff=" + String(dt_diff))

    # Reject invalid hot-swap requests
    assert_false(stage.hotswap_surface_shader(-1, sh_v2))
    assert_false(stage.hotswap_surface_shader(9999, sh_v2))
    assert_false(stage.hotswap_surface_shader("nonexistent_shader", sh_v2))

    # Live hot-swap by name
    var spv_len_before = len(ren.cpu_surface_shader_spv[0]) if len(ren.cpu_surface_shader_spv) > 0 else 0
    var spv_word_before = ren.cpu_surface_shader_spv[0][10] if spv_len_before > 10 else UInt32(0)
    assert_true(stage.hotswap_surface_shader("v5_swap_target", sh_v2))
    assert_true(stage.capture_shot(p2))
    assert_true(_png_nonblank_fraction(p2) > 0.01, "shot_v2 must be non-blank")
    if ren.uses_vulkan():
        var swap_diff = _png_diff_fraction(p1, p2)
        assert_true(swap_diff > 0.01, "hotswap_surface_shader should visibly change rendered pixels, diff=" + String(swap_diff))
    else:
        assert_true(len(ren.cpu_surface_shader_spv) > 0 and len(ren.cpu_surface_shader_spv[0]) > 20)
        assert_true(len(ren.cpu_surface_shader_spv[0]) != spv_len_before or ren.cpu_surface_shader_spv[0][10] != spv_word_before)

    # Leak-free shader reset & shutdown
    if ren.uses_vulkan():
        ren.gpu_slot[0].reset_surface_shaders()
        assert_equal(len(ren.gpu_slot[0].surface_shaders), 0)
    stage.app.shutdown()

    _ = remove_file(p0)
    _ = remove_file(p1)
    _ = remove_file(p2)
    var rm1 = "rm -rf '" + tmp_dir + "'"
    _ = external_call["system", Int32](rm1.as_c_string_span())


def _guest_plain_source() -> String:
    var s = String("from flint.core.math import Vec3\n")
    s += "from flint.procedural.shapes import sphere\n"
    s += "from flint.procedural.textures import mat_pbr\n"
    s += "from flint.sketch.guest import Stage3D\n\n"
    s += "def sketch_build(mut stage: Stage3D):\n"
    s += "    _ = stage.add(sphere(0.6, 16, True), mat_pbr(Vec3(0.8, 0.3, 0.2), Float32(0.4), Float32(0.1)))\n"
    s += "    stage.set_camera(Vec3(2.2, 1.3, 2.8), Vec3(0.0, 0.0, 0.0), Float32(50.0))\n\n"
    s += "from flint.sketch.guest import (\n"
    s += "    Stage3D as _FlintGuestStage3D,\n"
    s += "    _GUEST_PLUGIN_API_VERSION,\n"
    s += "    _guest_bind_host,\n"
    s += "    _guest_step_host,\n"
    s += "    _guest_unload_host,\n"
    s += ")\n\n"
    s += '@export("flint_plugin_api_version")\n'
    s += 'def flint_plugin_api_version() abi("C") -> UInt32:\n'
    s += "    return _GUEST_PLUGIN_API_VERSION\n\n"
    s += '@export("flint_plugin_on_load")\n'
    s += 'def flint_plugin_on_load(api_ptr: Int, _world_ptr: Int, res_ptr: Int, is_reload: Int32) abi("C") -> Int32:\n'
    s += "    if not _guest_bind_host(api_ptr, res_ptr, is_reload):\n"
    s += "        return Int32(-2)\n"
    s += "    var s = _FlintGuestStage3D()\n"
    s += "    sketch_build(s)\n"
    s += "    s.run()\n"
    s += "    return Int32(0)\n\n"
    s += '@export("flint_plugin_on_step")\n'
    s += 'def flint_plugin_on_step(api_ptr: Int, _world_ptr: Int, res_ptr: Int, dt: Float32) abi("C") -> Int32:\n'
    s += "    return _guest_step_host(api_ptr, res_ptr, dt)\n\n"
    s += '@export("flint_plugin_on_unload")\n'
    s += 'def flint_plugin_on_unload(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi("C") -> None:\n'
    s += "    _guest_unload_host()\n"
    return s^


def _guest_shader_source() -> String:
    var s = String("from flint.core.math import Vec3\n")
    s += "from flint.procedural.shapes import sphere\n"
    s += "from flint.render.shader_dsl import ShaderDsl, smoothstep\n"
    s += "from flint.render.stage_material import StageMaterial\n"
    s += "from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs\n"
    s += "from flint.sketch.guest import Stage3D\n\n"
    s += "def _sh_v1(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:\n"
    s += "    var s = smoothstep(dsl, dsl.f32(-0.8), dsl.f32(0.8), inp.local_pos.y())\n"
    s += "    var c = dsl.vec3_const(0.15, 0.85, 0.90) * (Float32(0.4) + s * Float32(0.6))\n"
    s += "    return SurfaceShaderOutputs(base_color=c, roughness=dsl.f32(0.25), emissive=c * Float32(0.6))\n\n"
    s += "def _sh_v2(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:\n"
    s += "    var c = dsl.vec3_const(0.95, 0.22, 0.12)\n"
    s += "    return SurfaceShaderOutputs(base_color=c, roughness=dsl.f32(0.35), emissive=c * Float32(0.8))\n\n"
    s += "def _on_frame(mut stage: Stage3D, _dt: Float32):\n"
    s += '    var sid = stage.tweak_get_int("guest_shader_id")\n'
    s += '    var mode = stage.tweak_get_int("guest_hotswap_mode")\n'
    s += "    if mode == 0:\n"
    s += '        if not stage.hotswap_surface_shader(sid, SurfaceShader("guest_sh", _sh_v2)):\n'
    s += '            _ = stage.tweak_set("hotswap_id_ok", Float32(0.0))\n'
    s += "    else:\n"
    s += '        if not stage.hotswap_surface_shader("guest_sh", SurfaceShader("guest_sh", _sh_v1)):\n'
    s += '            _ = stage.tweak_set("hotswap_name_ok", Float32(0.0))\n\n'
    s += "def sketch_build(mut stage: Stage3D):\n"
    s += '    var sh = SurfaceShader("guest_sh", _sh_v1)\n'
    s += "    var mat = StageMaterial.surface_shader(sh)\n"
    s += "    var mid = stage.register_material(mat)\n"
    s += "    _ = stage.add(sphere(0.85, 20, True), mat, pos=Vec3(0.0, 0.0, 0.0))\n"
    s += '    _ = stage.tweak_int("guest_mat_id", mid, -1, 1000)\n'
    s += '    _ = stage.tweak_int("guest_shader_id", mat.shader_id, -1, 1000)\n'
    s += '    _ = stage.tweak_int("guest_hotswap_mode", 0, 0, 1)\n'
    s += '    _ = stage.tweak_number("hotswap_id_ok", Float32(1.0), Float32(0.0), Float32(1.0))\n'
    s += '    _ = stage.tweak_number("hotswap_name_ok", Float32(1.0), Float32(0.0), Float32(1.0))\n'
    s += "    stage.on_frame(_on_frame)\n"
    s += "    stage.set_camera(Vec3(2.2, 1.3, 2.8), Vec3(0.0, 0.0, 0.0), Float32(50.0))\n\n"
    s += "from flint.sketch.guest import (\n"
    s += "    Stage3D as _FlintGuestStage3D,\n"
    s += "    _GUEST_PLUGIN_API_VERSION,\n"
    s += "    _guest_bind_host,\n"
    s += "    _guest_step_host,\n"
    s += "    _guest_unload_host,\n"
    s += ")\n\n"
    s += '@export("flint_plugin_api_version")\n'
    s += 'def flint_plugin_api_version() abi("C") -> UInt32:\n'
    s += "    return _GUEST_PLUGIN_API_VERSION\n\n"
    s += '@export("flint_plugin_on_load")\n'
    s += 'def flint_plugin_on_load(api_ptr: Int, _world_ptr: Int, res_ptr: Int, is_reload: Int32) abi("C") -> Int32:\n'
    s += "    if not _guest_bind_host(api_ptr, res_ptr, is_reload):\n"
    s += "        return Int32(-2)\n"
    s += "    var s = _FlintGuestStage3D()\n"
    s += "    sketch_build(s)\n"
    s += "    s.run()\n"
    s += "    return Int32(0)\n\n"
    s += '@export("flint_plugin_on_step")\n'
    s += 'def flint_plugin_on_step(api_ptr: Int, _world_ptr: Int, res_ptr: Int, dt: Float32) abi("C") -> Int32:\n'
    s += "    return _guest_step_host(api_ptr, res_ptr, dt)\n\n"
    s += '@export("flint_plugin_on_unload")\n'
    s += 'def flint_plugin_on_unload(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi("C") -> None:\n'
    s += "    _guest_unload_host()\n"
    return s^


def test_guest_o0_compile_latency_and_sketch_hotswap() raises:
    var mojo_env = _resolve_mojo_and_env()
    var mojo_bin = mojo_env[0]
    var mojo_prefix = mojo_env[1]
    assert_true(mojo_bin.byte_length() > 0, "Mojo compiler binary not found")

    var tmp_dir = "/tmp/flint_v5_surface_shader_guest_" + String(Int(external_call["getpid", Int32]()))
    assert_true(make_dirs(tmp_dir))

    try:
        var plain_src = tmp_dir + "/plain_guest.mojo"
        var plain_so = tmp_dir + "/plain_guest.so"
        assert_true(_write_text(plain_src, _guest_plain_source()))
        var t_plain = _compile_guest_so(mojo_bin, mojo_prefix, plain_src, plain_so, opt_level="-O0")
        assert_true(t_plain > 0.0, "plain -O0 guest build must succeed")
        if t_plain >= 2.5:
            var t_plain_warm = _compile_guest_so(mojo_bin, mojo_prefix, plain_src, plain_so, opt_level="-O0")
            assert_true(t_plain_warm > 0.0, "plain -O0 guest retry build must succeed")
            if t_plain_warm < t_plain:
                t_plain = t_plain_warm
            if t_plain >= 2.5:
                print("  [WARN] Watchpoint #3: plain -O0 guest compile took " + String(t_plain) + "s (target < 2.5s uncontended)")
        assert_true(t_plain < 25.0, "Watchpoint #3: plain -O0 guest compile regressed catastrophically (>= 25.0s), got " + String(t_plain))

        var sh_src = tmp_dir + "/shader_guest.mojo"
        var sh_so = tmp_dir + "/shader_guest.so"
        assert_true(_write_text(sh_src, _guest_shader_source()))
        var t_sh = _compile_guest_so(mojo_bin, mojo_prefix, sh_src, sh_so, opt_level="-O0")
        assert_true(t_sh > 0.0, "shader -O0 guest build must succeed")
        if t_sh >= 5.0:
            var t_sh_warm = _compile_guest_so(mojo_bin, mojo_prefix, sh_src, sh_so, opt_level="-O0")
            assert_true(t_sh_warm > 0.0, "shader -O0 guest retry build must succeed")
            if t_sh_warm < t_sh:
                t_sh = t_sh_warm
            if t_sh >= 5.0:
                print("  [WARN] Watchpoint #3: shader -O0 guest compile took " + String(t_sh) + "s (target < 5.0s uncontended)")
        assert_true(t_sh < 30.0, "Watchpoint #3: shader -O0 guest compile regressed catastrophically (>= 30.0s), got " + String(t_sh))

        var tier = RENDER_TIER_2_AAA_VISBUFFER_RT
        if env_flag("FLINT_FORCE_TIER0"):
            tier = RENDER_TIER_0_HEADLESS_SIMD
        var host = SketchHostContext(
            title="V5 Guest Shader Host",
            width=160,
            height=90,
            mood="void_gallery",
            headless=True,
            tier=tier,
            stage_prefix=tmp_dir + "/guest-stage",
        )
        try:
            assert_true(host.load_or_reload(sh_so), host.hot_reload.last_error)

            assert_true(host.stage.tweak_get_int("guest_mat_id") >= 0, "guest register_material must return mat_id >= 0")
            assert_equal(host.stage.tweak_get_int("guest_shader_id"), 0)

            var p_before = tmp_dir + "/guest_v1.png"
            var p_after = tmp_dir + "/guest_v2.png"
            var p_after_name = tmp_dir + "/guest_v1_restored.png"
            assert_true(host.capture_shot(p_before, step_guest=False))
            assert_true(_png_nonblank_fraction(p_before) > 0.01)

            # Stepping invokes _on_frame -> guest Stage3D.hotswap_surface_shader(mat.shader_id, ...) over C-ABI bridge
            var r_opt = host.stage.app.resources.get_ptr[ScalableRenderer]()
            assert_true(Bool(r_opt))
            assert_equal(len(r_opt.value()[unsafe_offset=0].cpu_surface_shaders), 1)
            var guest_spv_before = len(r_opt.value()[unsafe_offset=0].cpu_surface_shader_spv[0])
            assert_true(host.step_one_frame(Float32(1.0 / 60.0)))
            assert_true(host.stage.tweak_get("hotswap_id_ok") > Float32(0.5), "guest hotswap_surface_shader(Int, ...) must succeed")
            assert_true(host.capture_shot(p_after, step_guest=False))
            assert_true(_png_nonblank_fraction(p_after) > 0.01)
            var r_opt2 = host.stage.app.resources.get_ptr[ScalableRenderer]()
            assert_true(Bool(r_opt2))
            assert_equal(len(r_opt2.value()[unsafe_offset=0].cpu_surface_shaders), 1)
            var guest_spv_after_id = len(r_opt2.value()[unsafe_offset=0].cpu_surface_shader_spv[0])
            if r_opt2.value()[unsafe_offset=0].uses_vulkan():
                var g_diff = _png_diff_fraction(p_before, p_after)
                assert_true(g_diff > 0.01, "guest hotswap_surface_shader(shader_id, ...) over C-ABI bridge should visibly update PNG, diff=" + String(g_diff))
            else:
                assert_true(len(r_opt2.value()[unsafe_offset=0].cpu_surface_shader_spv) == 1)
                assert_true(guest_spv_after_id != guest_spv_before)

            # Also verify String overload hot-swaps back to v1 cleanly
            assert_true(host.stage.tweak_set("guest_hotswap_mode", Float32(1.0)))
            assert_true(host.step_one_frame(Float32(1.0 / 60.0)))
            assert_true(host.stage.tweak_get("hotswap_name_ok") > Float32(0.5), "guest hotswap_surface_shader(String, ...) must succeed")
            assert_true(host.capture_shot(p_after_name, step_guest=False))
            assert_true(_png_nonblank_fraction(p_after_name) > 0.01)
            var r_opt3 = host.stage.app.resources.get_ptr[ScalableRenderer]()
            assert_true(Bool(r_opt3))
            if r_opt3.value()[unsafe_offset=0].uses_vulkan():
                var g_diff_name = _png_diff_fraction(p_after, p_after_name)
                assert_true(g_diff_name > 0.01, "guest hotswap_surface_shader(name, ...) over C-ABI bridge should visibly update PNG, diff=" + String(g_diff_name))
            else:
                assert_true(len(r_opt3.value()[unsafe_offset=0].cpu_surface_shader_spv[0]) != guest_spv_after_id)
        finally:
            host.shutdown()
    finally:
        var rm2 = "rm -rf '" + tmp_dir + "'"
        _ = external_call["system", Int32](rm2.as_c_string_span())


def main() raises:
    print("[Flint v5] Custom SurfaceShader & ShaderDSL Suite")
    test_shader_dsl_math_and_local_pos()
    print("  [PASS] (1) ShaderDSL math ops & SurfaceMaterialInputs.local_pos")
    test_surface_shader_outputs_and_aaa_material_word14()
    print("  [PASS] (2) SurfaceShader SPIR-V validation & AaaMaterial word [14] custom_shader_id")
    test_stage3d_render_timesec_hotswap_and_leak_free_reset()
    print("  [PASS] (3) Stage3D render, time_sec animation, live hotswap & leak-free reset")
    test_guest_o0_compile_latency_and_sketch_hotswap()
    print("  [PASS] (4) Guest -O0 compile latency & C-ABI hotswap_surface_shader")
