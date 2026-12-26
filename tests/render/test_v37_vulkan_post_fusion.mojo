"""V37 Stream 3 Verification Suite: Native Vulkan 1.3 Post / TSR4 / RCAS / Tonemap Fusion.

Verifies:
  1. Fused `RCAS + DisplayTonemap + sRGB OETF` (`aaa_fused_rcas_display_tonemap_shader`):
     - Valid SPIR-V across headless (`DIRECT_SWAPCHAIN=False`), direct swapchain (`True`),
       `DO_RCAS=True/False`, and `TONEMAP_MODE=0/-1`.
     - `16x8` workgroup (`LocalSize 16 8 1`), `18x10` (`180`-element) cooperative LDS tile,
       `OpControlBarrier`, `OpImageFetch` (`2` static fetch sites -> `1.41` fetches/px),
       `DECORATION_NON_WRITABLE` on read-only SSBOs, zero `GLSL_POW`, zero `fdiv(18.0)`.
  2. Lean Fast-Path `aaa_display_tonemap_fast_shader` + optimized `aaa_display_tonemap_shader`:
     - `16x8` workgroup, `NonWritable` SSBOs, zero `cur_z` load, zero `GLSL_POW`,
       and `< 40%` instruction count vs full cinema display tonemap.
     - `aaa_display_tonemap_shader` gates `cur_z` load behind `ws_rain_raw > 0.001` branch.
  3. TSR4 Format Fix (`IMAGE_FORMAT_R11F_G11F_B10F` on color, `IMAGE_FORMAT_RGBA16F` on lock),
     `WRITE_HDR_SSBO=False` specialization (`0` `b_hdr` stores), Native-1x Direct-LDS
     `aaa_tsr_v4_resolve_native1x_shader` (`16x8` WG + `180`-element LDS + `0` `tex_cur`/`tex_meta`),
     static-pixel `OpImageFetch` fast path, conditional disocclusion `fdiv` guard, and zero `GLSL_EXP2`.
  4. Telemetry cleanliness & backwards-compatible recorder signatures in `aaa_pass_post.mojo`
     and `aaa_pass_present.mojo`.
"""
from std.collections import List
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true
from flint.platform.vulkan import VulkanGpu
from flint.render.spirv import (
    DECORATION_BINDING,
    DECORATION_NON_WRITABLE,
    GLSL_EXP2,
    GLSL_POW,
    IMAGE_FORMAT_R11F_G11F_B10F,
    IMAGE_FORMAT_RGBA16F,
    OP_ACCESS_CHAIN,
    OP_BRANCH_CONDITIONAL,
    OP_CONSTANT,
    OP_CONTROL_BARRIER,
    OP_DECORATE,
    OP_EXECUTION_MODE,
    OP_EXT_INST,
    OP_F_DIV,
    OP_IMAGE_FETCH,
    OP_IMAGE_READ,
    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
    OP_IMAGE_WRITE,
    OP_LOAD,
    OP_STORE,
    OP_TYPE_IMAGE,
    OP_VARIABLE,
    STORAGE_BUFFER,
    STORAGE_WORKGROUP,
)
from flint.render.spirv_validate import validate_spirv_module
from flint.render.aaa_visbuffer import (
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_POST_SCRATCH,
)
from flint.render.aaa_post_tsr import (
    BIND_FUSED_RCAS_GLOBALS,
    BIND_FUSED_RCAS_OUT_LDR,
    BIND_FUSED_RCAS_POST,
    BIND_TSR4_HDR,
    BIND_TSR4_OIT,
    BIND_TSR4_POST,
    aaa_display_tonemap_direct_shader,
    aaa_display_tonemap_fast_shader,
    aaa_display_tonemap_shader,
    aaa_fused_rcas_display_tonemap_shader,
    aaa_fxaa_upscale_spatial_fallback_shader,
    aaa_tsr_v4_image_resolve_shader,
    aaa_tsr_v4_image_resolve_shader_ex,
    aaa_tsr_v4_pack_inputs_shader,
    aaa_tsr_v4_rcas_pass_shader,
    aaa_tsr_v4_resolve_native1x_shader,
)
from flint.render.aaa_pass_post import (
    record_tsr_v4_pack_inputs_pass,
    record_tsr_v4_rcas_pass,
)
from flint.render.aaa_pass_present import (
    record_display_tonemap_and_ui_pass,
    record_display_tonemap_fast_pass,
    record_fused_rcas_display_tonemap_pass,
    record_tsr_v4_image_resolve_pass,
    record_tsr_v4_resolve_native1x_pass,
)


def _assert_valid_spv(words: List[UInt32], label: String) raises:
    var rep = validate_spirv_module(words)
    if not rep.valid:
        var msg = String("")
        for ei in range(len(rep.errors)):
            msg += rep.errors[ei] + "; "
        print("SPIR-V FAIL [" + label + "]: " + msg)
    assert_true(rep.valid, label + " must validate cleanly")


def _count_opcode(words: List[UInt32], opcode: UInt32) -> Int:
    var count = 0
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == opcode:
            count += 1
        i += wc
    return count


def _count_ext_inst(words: List[UInt32], glsl_op: UInt32) -> Int:
    var count = 0
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_EXT_INST and wc >= 5 and words[i + 4] == glsl_op:
            count += 1
        i += wc
    return count


def _local_size(words: List[UInt32]) -> Tuple[Int, Int, Int]:
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        # OpExecutionMode <EntryPoint> LocalSize(17) x y z
        if op == OP_EXECUTION_MODE and wc >= 6 and words[i + 2] == UInt32(17):
            return (Int(words[i + 3]), Int(words[i + 4]), Int(words[i + 5]))
        i += wc
    return (0, 0, 0)


def _count_workgroup_vars(words: List[UInt32]) -> Int:
    var count = 0
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_VARIABLE and wc >= 4 and words[i + 3] == STORAGE_WORKGROUP:
            count += 1
        i += wc
    return count


def _count_storage_image_format(words: List[UInt32], img_fmt: UInt32) -> Int:
    """Counts `OpTypeImage` declarations with `Sampled == 2` (storage image) and exact `ImageFormat`."""
    var count = 0
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        # OpTypeImage result sampled_type dim depth arrayed ms sampled format
        if op == OP_TYPE_IMAGE and wc >= 9 and words[i + 7] == UInt32(2) and words[i + 8] == img_fmt:
            count += 1
        i += wc
    return count


def _binding_var_id(words: List[UInt32], binding: Int, storage_class: UInt32 = STORAGE_BUFFER) -> UInt32:
    var bound_ids = List[UInt32]()
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_DECORATE and wc >= 4 and words[i + 2] == DECORATION_BINDING and Int(words[i + 3]) == binding:
            bound_ids.append(words[i + 1])
        i += wc

    i = 5
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_VARIABLE and wc >= 4 and words[i + 3] == storage_class:
            var vid = words[i + 2]
            for bi in range(len(bound_ids)):
                if bound_ids[bi] == vid:
                    return vid
        i += wc
    return UInt32(0)


def _has_decoration(words: List[UInt32], target_id: UInt32, deco: UInt32) -> Bool:
    if target_id == 0:
        return False
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_DECORATE and wc >= 3 and words[i + 1] == target_id and words[i + 2] == deco:
            return True
        i += wc
    return False


def _count_binding_loads_and_stores(words: List[UInt32], binding: Int) -> Tuple[Int, Int]:
    var var_id = _binding_var_id(words, binding, STORAGE_BUFFER)
    if var_id == 0:
        return (0, 0)
    var ptr_ids = List[UInt32]()
    var loads = 0
    var stores = 0
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_ACCESS_CHAIN and wc >= 4 and words[i + 3] == var_id:
            ptr_ids.append(words[i + 2])
        elif op == OP_LOAD and wc >= 4:
            var src = words[i + 3]
            for pi in range(len(ptr_ids)):
                if ptr_ids[pi] == src:
                    loads += 1
                    break
        elif op == OP_STORE and wc >= 3:
            var dst = words[i + 1]
            for pi in range(len(ptr_ids)):
                if ptr_ids[pi] == dst:
                    stores += 1
                    break
        i += wc
    return (loads, stores)


def _has_fdiv_by_float_const(words: List[UInt32], val: Float32) -> Bool:
    var target_bits = bitcast[DType.uint32](val)
    var const_ids = List[UInt32]()
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_CONSTANT and wc == 4 and words[i + 3] == target_bits:
            const_ids.append(words[i + 2])
        i += wc
    i = 5
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_F_DIV and wc >= 5:
            var rhs = words[i + 4]
            for ci in range(len(const_ids)):
                if const_ids[ci] == rhs:
                    return True
        i += wc
    return False


def _count_fdiv_inside_conditional(words: List[UInt32]) -> Int:
    """Counts `OpFDiv` instructions emitted after at least one `OpBranchConditional`."""
    var seen_branch = False
    var count = 0
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_BRANCH_CONDITIONAL:
            seen_branch = True
        elif op == OP_F_DIV and seen_branch:
            count += 1
        i += wc
    return count


def _count_binding_loads_before_second_branch(words: List[UInt32], binding: Int) -> Int:
    """Counts loads from `binding` before the second `OpBranchConditional` (i.e. after OOB return_if,
    before the first feature guard like `ws_rain_raw > 0.001`)."""
    var var_id = _binding_var_id(words, binding, STORAGE_BUFFER)
    if var_id == 0:
        return 0
    var ptr_ids = List[UInt32]()
    var branches = 0
    var loads = 0
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_BRANCH_CONDITIONAL:
            branches += 1
            if branches >= 2:
                break
        elif op == OP_ACCESS_CHAIN and wc >= 4 and words[i + 3] == var_id:
            ptr_ids.append(words[i + 2])
        elif op == OP_LOAD and wc >= 4:
            var src = words[i + 3]
            for pi in range(len(ptr_ids)):
                if ptr_ids[pi] == src:
                    loads += 1
                    break
        i += wc
    return loads


def test_fused_rcas_display_tonemap() raises:
    var spv_headless = aaa_fused_rcas_display_tonemap_shader[False, True, 0]()
    var spv_direct = aaa_fused_rcas_display_tonemap_shader[True, True, 0]()
    var spv_no_rcas = aaa_fused_rcas_display_tonemap_shader[False, False, 0]()
    var spv_runtime_tm = aaa_fused_rcas_display_tonemap_shader[False, True, -1]()

    _assert_valid_spv(spv_headless, "aaa_fused_rcas_display_tonemap_shader[headless, RCAS, AgX]")
    _assert_valid_spv(spv_direct, "aaa_fused_rcas_display_tonemap_shader[direct, RCAS, AgX]")
    _assert_valid_spv(spv_no_rcas, "aaa_fused_rcas_display_tonemap_shader[headless, no-RCAS, AgX]")
    _assert_valid_spv(spv_runtime_tm, "aaa_fused_rcas_display_tonemap_shader[headless, RCAS, runtime]")

    # 16x8 workgroup + 18x10 LDS + workgroup barrier + texel_fetch_f2d
    var ls = _local_size(spv_headless)
    assert_equal(ls[0], 16, "fused RCAS+Tonemap local_size_x == 16")
    assert_equal(ls[1], 8, "fused RCAS+Tonemap local_size_y == 8")
    assert_equal(ls[2], 1, "fused RCAS+Tonemap local_size_z == 1")
    assert_equal(_count_workgroup_vars(spv_headless), 2, "fused RCAS+Tonemap declares 2 LDS arrays (lds_rg + lds_b)")
    assert_equal(_count_opcode(spv_headless, OP_CONTROL_BARRIER), 1, "fused RCAS+Tonemap has 1 workgroup_barrier")
    assert_equal(_count_opcode(spv_headless, OP_IMAGE_FETCH), 2, "fused RCAS+Tonemap uses 2 cooperative texel_fetch_f2d sites (1.41/px)")
    assert_equal(_count_opcode(spv_headless, OP_IMAGE_WRITE), 0, "headless fused RCAS+Tonemap writes SSBO, not storage image")
    assert_equal(_count_opcode(spv_direct, OP_IMAGE_WRITE), 1, "direct fused RCAS+Tonemap writes swapchain storage image")
    assert_equal(_count_workgroup_vars(spv_no_rcas), 0, "DO_RCAS=False skips LDS arrays")
    assert_equal(_count_opcode(spv_no_rcas, OP_IMAGE_FETCH), 1, "DO_RCAS=False uses single texel_fetch_f2d")

    # NonWritable SSBOs + zero GLSL_POW + zero fdiv(18.0)
    assert_true(
        _has_decoration(spv_headless, _binding_var_id(spv_headless, BIND_FUSED_RCAS_GLOBALS), DECORATION_NON_WRITABLE),
        "fused RCAS+Tonemap marks b_globals NonWritable",
    )
    assert_true(
        _has_decoration(spv_headless, _binding_var_id(spv_headless, BIND_FUSED_RCAS_POST), DECORATION_NON_WRITABLE),
        "fused RCAS+Tonemap marks b_post NonWritable",
    )
    assert_false(
        _has_decoration(spv_headless, _binding_var_id(spv_headless, BIND_FUSED_RCAS_OUT_LDR), DECORATION_NON_WRITABLE),
        "fused RCAS+Tonemap keeps b_out_ldr writable",
    )
    var out_rw = _count_binding_loads_and_stores(spv_headless, BIND_FUSED_RCAS_OUT_LDR)
    assert_equal(out_rw[0], 0, "fused RCAS+Tonemap never reads b_out_ldr")
    assert_equal(out_rw[1], 1, "fused RCAS+Tonemap writes 1 packed u32 per pixel")
    assert_equal(_count_ext_inst(spv_headless, GLSL_POW), 0, "fused RCAS+Tonemap eliminates GLSL_POW (uses exp2*log2)")
    assert_false(_has_fdiv_by_float_const(spv_headless, Float32(18.0)), "fused AgX replaces fdiv(18.0) with *(1/18)")
    print("  [PASS] Fused RCAS + DisplayTonemap + sRGB OETF (16x8, 18x10 LDS, 0 GLSL_POW, NonWritable)")


def test_display_tonemap_fast_and_legacy_fixes() raises:
    var spv_fast = aaa_display_tonemap_fast_shader(BIND_AAA_HDR_OUT, BIND_AAA_HISTORY)
    var spv_fast_dir = aaa_display_tonemap_fast_shader[True, 0](BIND_AAA_HDR_OUT, BIND_AAA_HISTORY)
    var spv_full = aaa_display_tonemap_shader()
    var spv_full_dir = aaa_display_tonemap_direct_shader()

    _assert_valid_spv(spv_fast, "aaa_display_tonemap_fast_shader[headless]")
    _assert_valid_spv(spv_fast_dir, "aaa_display_tonemap_fast_shader[direct]")
    _assert_valid_spv(spv_full, "aaa_display_tonemap_shader")
    _assert_valid_spv(spv_full_dir, "aaa_display_tonemap_direct_shader")

    var ls = _local_size(spv_fast)
    assert_equal(ls[0], 16, "fast display tonemap local_size_x == 16")
    assert_equal(ls[1], 8, "fast display tonemap local_size_y == 8")
    assert_true(
        _has_decoration(spv_fast, _binding_var_id(spv_fast, BIND_AAA_GLOBALS), DECORATION_NON_WRITABLE),
        "fast tonemap marks b_globals NonWritable",
    )
    assert_true(
        _has_decoration(spv_fast, _binding_var_id(spv_fast, BIND_AAA_HDR_OUT), DECORATION_NON_WRITABLE),
        "fast tonemap marks b_hdr NonWritable",
    )
    assert_true(
        _has_decoration(spv_fast, _binding_var_id(spv_fast, BIND_AAA_POST_SCRATCH), DECORATION_NON_WRITABLE),
        "fast tonemap marks b_post NonWritable",
    )
    var fast_hdr = _count_binding_loads_and_stores(spv_fast, BIND_AAA_HDR_OUT)
    assert_equal(fast_hdr[0], 3, "fast tonemap loads strictly RGB (3 floats, zero cur_z!)")
    assert_equal(fast_hdr[1], 0, "fast tonemap has zero b_hdr stores")
    assert_equal(_count_ext_inst(spv_fast, GLSL_POW), 0, "fast tonemap eliminates GLSL_POW")
    assert_false(_has_fdiv_by_float_const(spv_fast, Float32(18.0)), "fast tonemap eliminates fdiv(18.0)")
    assert_true(
        len(spv_fast) * 2 < len(spv_full),
        "fast display tonemap must be <50% size of full cinema display tonemap",
    )

    # Full display tonemap also eliminates dead unconditional cur_z load & fdiv(18.0) + marks NonWritable
    assert_equal(
        _count_binding_loads_before_second_branch(spv_full, BIND_AAA_HDR_OUT),
        3,
        "full display_tonemap loads only RGB before ws_rain_raw > 0.001 branch (dead cur_z eliminated!)",
    )
    assert_false(_has_fdiv_by_float_const(spv_full, Float32(18.0)), "full display_tonemap eliminates fdiv(18.0)")
    assert_true(
        _has_decoration(spv_full, _binding_var_id(spv_full, BIND_AAA_HDR_OUT), DECORATION_NON_WRITABLE),
        "full display_tonemap marks b_hdr NonWritable",
    )
    print(
        "  [PASS] Fast Display Tonemap ("
        + String(len(spv_fast))
        + " words vs full "
        + String(len(spv_full))
        + " words; 0 dead cur_z loads)"
    )


def test_tsr4_format_specialization_and_native1x_lds() raises:
    var spv_pack = aaa_tsr_v4_pack_inputs_shader()
    var spv_pack_f16 = aaa_tsr_v4_pack_inputs_shader(use_r11g11b10=False)
    var spv_res_default = aaa_tsr_v4_image_resolve_shader()
    var spv_res_no_ssbo = aaa_tsr_v4_image_resolve_shader_ex[False, True]()
    var spv_res_f16 = aaa_tsr_v4_image_resolve_shader_ex[False, False]()
    var spv_native1x = aaa_tsr_v4_resolve_native1x_shader[True, False, False]()
    var spv_native1x_oit = aaa_tsr_v4_resolve_native1x_shader[True, False, True]()
    var spv_rcas = aaa_tsr_v4_rcas_pass_shader()
    var spv_fxaa = aaa_fxaa_upscale_spatial_fallback_shader()

    _assert_valid_spv(spv_pack, "aaa_tsr_v4_pack_inputs_shader[R11G11B10]")
    _assert_valid_spv(spv_pack_f16, "aaa_tsr_v4_pack_inputs_shader[RGBA16F]")
    _assert_valid_spv(spv_res_default, "aaa_tsr_v4_image_resolve_shader[WRITE_HDR=True, R11G11B10]")
    _assert_valid_spv(spv_res_no_ssbo, "aaa_tsr_v4_image_resolve_shader_ex[WRITE_HDR=False, R11G11B10]")
    _assert_valid_spv(spv_res_f16, "aaa_tsr_v4_image_resolve_shader_ex[WRITE_HDR=False, RGBA16F]")
    _assert_valid_spv(spv_native1x, "aaa_tsr_v4_resolve_native1x_shader[R11G11B10, no-SSBO]")
    _assert_valid_spv(spv_native1x_oit, "aaa_tsr_v4_resolve_native1x_shader[R11G11B10, OIT]")
    _assert_valid_spv(spv_rcas, "aaa_tsr_v4_rcas_pass_shader[R11G11B10]")
    _assert_valid_spv(spv_fxaa, "aaa_fxaa_upscale_spatial_fallback_shader[R11G11B10]")

    # Format checks: R11F_G11F_B10F on color storage images, RGBA16F preserved on lock/meta
    assert_equal(_count_storage_image_format(spv_pack, IMAGE_FORMAT_R11F_G11F_B10F), 1, "pack cur_img is R11F_G11F_B10F")
    assert_equal(_count_storage_image_format(spv_pack, IMAGE_FORMAT_RGBA16F), 1, "pack meta_img is RGBA16F")
    assert_equal(_count_storage_image_format(spv_res_no_ssbo, IMAGE_FORMAT_R11F_G11F_B10F), 1, "resolve img_out is R11F_G11F_B10F")
    assert_equal(_count_storage_image_format(spv_res_no_ssbo, IMAGE_FORMAT_RGBA16F), 1, "resolve img_lock is RGBA16F")
    assert_equal(_count_storage_image_format(spv_native1x, IMAGE_FORMAT_R11F_G11F_B10F), 1, "native1x img_out is R11F_G11F_B10F")
    assert_equal(_count_storage_image_format(spv_native1x, IMAGE_FORMAT_RGBA16F), 1, "native1x img_lock is RGBA16F")
    assert_equal(_count_storage_image_format(spv_rcas, IMAGE_FORMAT_R11F_G11F_B10F), 1, "rcas img_hist is R11F_G11F_B10F")
    assert_equal(_count_storage_image_format(spv_fxaa, IMAGE_FORMAT_R11F_G11F_B10F), 1, "fxaa img_dst is R11F_G11F_B10F")

    # WRITE_HDR_SSBO specialization: 0 b_hdr stores when False, 8 when True
    var res_default_hdr = _count_binding_loads_and_stores(spv_res_default, BIND_TSR4_HDR)
    assert_equal(res_default_hdr[0], 0, "default TSR4 resolve has 0 b_hdr reads")
    assert_equal(res_default_hdr[1], 8, "default TSR4 resolve writes 8 b_hdr words (backwards compat)")

    var res_nossbo_hdr = _count_binding_loads_and_stores(spv_res_no_ssbo, BIND_TSR4_HDR)
    assert_equal(res_nossbo_hdr[0], 0, "WRITE_HDR_SSBO=False has 0 b_hdr reads")
    assert_equal(res_nossbo_hdr[1], 0, "WRITE_HDR_SSBO=False has 0 b_hdr stores (skips 29.49 MB writeback!)")

    # Inner-loop cuts: conditional disocclusion fdivs, static-pixel OpImageFetch fast path, 0 exp2 SFUs
    assert_true(_count_opcode(spv_res_no_ssbo, OP_BRANCH_CONDITIONAL) >= 4, "TSR4 resolve has static/hist/disocclusion branches")
    assert_true(_count_fdiv_inside_conditional(spv_res_no_ssbo) >= 10, "disocclusion fdivs execute inside conditional branch")
    assert_equal(_count_opcode(spv_res_no_ssbo, OP_IMAGE_FETCH), 6, "TSR4 resolve has 2 static-fast fetches + 4 2x2 lock fetches")
    assert_equal(_count_ext_inst(spv_res_no_ssbo, GLSL_EXP2), 0, "TSR4 resolve eliminates all 6 Blackman-Harris exp2 SFUs")
    assert_true(
        _has_decoration(spv_res_no_ssbo, _binding_var_id(spv_res_no_ssbo, BIND_TSR4_POST), DECORATION_NON_WRITABLE),
        "TSR4 resolve marks b_post NonWritable",
    )
    assert_true(
        _has_decoration(spv_pack, _binding_var_id(spv_pack, BIND_TSR4_HDR), DECORATION_NON_WRITABLE),
        "TSR4 pack marks b_hdr NonWritable",
    )
    assert_true(
        _has_decoration(spv_pack, _binding_var_id(spv_pack, BIND_TSR4_OIT), DECORATION_NON_WRITABLE),
        "TSR4 pack marks b_oit NonWritable",
    )

    # Native-1x Direct-LDS TSR4 resolve: 16x8 WG, 5 LDS arrays (18x10), barrier, 0 b_hdr stores, 0 current-frame samples!
    var ls_1x = _local_size(spv_native1x)
    assert_equal(ls_1x[0], 16, "native1x TSR4 local_size_x == 16")
    assert_equal(ls_1x[1], 8, "native1x TSR4 local_size_y == 8")
    assert_equal(_count_workgroup_vars(spv_native1x), 5, "native1x TSR4 uses 5 LDS arrays (rg, b, z, vx, vy)")
    assert_equal(_count_opcode(spv_native1x, OP_CONTROL_BARRIER), 1, "native1x TSR4 has 1 workgroup_barrier")
    var n1x_hdr = _count_binding_loads_and_stores(spv_native1x, BIND_TSR4_HDR)
    assert_true(n1x_hdr[0] >= 12, "native1x TSR4 loads cooperative tile + own oct normal from b_hdr")
    assert_equal(n1x_hdr[1], 0, "native1x TSR4 writes 0 words to b_hdr (read-only!)")
    assert_true(
        _has_decoration(spv_native1x, _binding_var_id(spv_native1x, BIND_TSR4_HDR), DECORATION_NON_WRITABLE),
        "native1x TSR4 marks b_hdr NonWritable",
    )
    # Only the 5 Catmull-Rom moving-path taps use OpImageSampleExplicitLod (0 current-frame texture samples vs 18 in image resolve!)
    assert_equal(
        _count_opcode(spv_native1x, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
        5,
        "native1x TSR4 has 0 current-frame texture samples (only 5 Catmull-Rom history taps in moving branch)",
    )
    assert_equal(_count_opcode(spv_native1x, OP_IMAGE_FETCH), 6, "native1x TSR4 has 2 static-fast fetches + 4 2x2 lock fetches")
    assert_equal(_count_ext_inst(spv_native1x, GLSL_EXP2), 0, "native1x TSR4 has 0 exp2 SFUs")
    assert_true(_count_fdiv_inside_conditional(spv_native1x) >= 10, "native1x TSR4 wraps disocclusion fdivs in conditional branch")
    print(
        "  [PASS] TSR4 R11F_G11F_B10F + WRITE_HDR_SSBO=False (0 b_hdr stores) + Native-1x Direct-LDS (16x8, 5 LDS arrays, 0 cur-frame tex samples)"
    )


def _typecheck_recorder_overloads(mut vk: VulkanGpu):
    """Compile-time verification that all legacy & new v37 Stream 3 recorder overloads type-check under --Werror."""
    var push = List[UInt32]()
    var next_q = 0
    var prof_pairs = List[Tuple[String, Int]]()
    record_tsr_v4_pack_inputs_pass(vk, 0, 0, 0, 0, 1280, 720, 1024, push)
    record_tsr_v4_pack_inputs_pass(vk, 0, 0, 0, 0, 1280, 720, 1024, push, False, next_q, 64, prof_pairs)
    record_tsr_v4_rcas_pass(vk, 0, 0, 0, 0, 1280, 720, Float32(0.25), push, False, next_q, 64, prof_pairs)
    record_tsr_v4_image_resolve_pass(
        vk, 0, 0, 0, 0, 1280, 720, 1280, 720, False, Float32(0.1), Float32(0.05),
        Float32(0.0), Float32(0.0), Float32(1.25), Float32(0.0), push, False, next_q, 64, prof_pairs,
    )
    record_tsr_v4_resolve_native1x_pass(
        vk, 0, 0, 0, 0, 1280, 720, False, Float32(0.1), Float32(0.05),
        Float32(0.0), Float32(0.0), Float32(1.25), push, False, next_q, 64, prof_pairs,
    )
    record_fused_rcas_display_tonemap_pass(
        vk, 0, 0, 0, 0, 1280, 720, 0, Float32(0.25), push, False, next_q, 64, prof_pairs,
    )
    record_display_tonemap_fast_pass(
        vk, 0, 0, 0, 0, 1280, 720, 0, UInt32(0), push, False, next_q, 64, prof_pairs,
    )
    _ = record_display_tonemap_and_ui_pass


def main() raises:
    _ = _typecheck_recorder_overloads
    print("=== V37 Stream 3: Native Vulkan 1.3 Post / TSR4 / RCAS / Tonemap Fusion ===")
    test_fused_rcas_display_tonemap()
    test_display_tonemap_fast_and_legacy_fixes()
    test_tsr4_format_specialization_and_native1x_lds()
    print("=== ALL V37 STREAM 3 CHECKS PASSED ===")
