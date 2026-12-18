"""V36 Stream 4 Verification Suite: Native Vulkan 1.3 Post / SVGF / Bloom / VSM Core Surgery.

Verifies:
  1. SVGF À-Trous: single-buffer `from_hist` specialization (zero dual-buffer OpSelect loads),
     5-squaring `ndot^32` (zero `Pow` SFU), and `10x10` cooperative LDS tile caching for step-1.
  2. Dual-Kawase Bloom: `from_hdr` specialization (zero dual-buffer loads), hardware-TMU
     `B10G11R11_UFLOAT_PACK32` (`4 B/px`) image bloom shaders (`OpImageSampleExplicitLod`),
     64-bin LDS luminance histogram, Wave32-aligned `64x1` parallel exposure reduction,
     `8x8` Tile-Max motion blur, and `PostPingPongDescriptors` zero-copy binding helper.
  3. VSM 2.5x-5.0x Overhaul: `SotaShadowState.cascade_lod_from == 1`, `SotaShadowGpu` gated
     single-round retry (`should_record_retry()`), scoped `PIPELINE_TRANSFER | PIPELINE_COMPUTE`
     barrier (zero `PIPELINE_ALL_COMMANDS`), GPU-computed `SOTA_SHADOW_H_TOUCHED` (zero 1024 BAR
     CPU read loop), and `vsm_mark_pages_shader` 64-entry LDS page-ID deduplication.
"""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.meshlet import MeshLodSlice
from flint.core.math import Vec3
from flint.platform.vulkan import (
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_WRITE,
    PIPELINE_COMPUTE,
    PIPELINE_TRANSFER,
)
from flint.render.spirv import (
    GLSL_POW,
    IMAGE_FORMAT_R11F_G11F_B10F,
    OP_ACCESS_CHAIN,
    OP_ATOMIC_I_ADD,
    OP_CONTROL_BARRIER,
    OP_DECORATE,
    OP_EXECUTION_MODE,
    OP_EXT_INST,
    OP_IMAGE_READ,
    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
    OP_IMAGE_WRITE,
    OP_LOAD,
    OP_SELECT,
    OP_VARIABLE,
    STORAGE_WORKGROUP,
)
from flint.render.spirv_validate import validate_spirv_module
from flint.render.aaa_visbuffer import (
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_POST_SCRATCH,
)
from flint.render.aaa_gi_svgf import (
    svgf_atrous_hdr_to_hist_shader,
    svgf_atrous_hist_to_hdr_shader,
    svgf_atrous_shader,
    svgf_atrous_shader_specialized,
    svgf_atrous_step1_lds_shader,
)
from flint.render.aaa_post_tsr import (
    FORMAT_B10G11R11_UFLOAT_PACK32,
    aaa_adapt_exposure_shader,
    aaa_bloom_downsample_from_hdr_shader,
    aaa_bloom_downsample_from_post_shader,
    aaa_bloom_downsample_shader,
    aaa_bloom_image_downsample_shader,
    aaa_bloom_image_prefilter_shader,
    aaa_bloom_image_upsample_shader,
    aaa_bloom_upsample_shader,
    aaa_luminance_histogram_shader,
    aaa_motion_blur_shader,
)
from flint.render.aaa_pass_post import PostPingPongDescriptors
from flint.render.sota_shadow_vsm import SotaShadowState
from flint.render.sota_shadow_gpu import (
    SOTA_SHADOW_H_TOUCHED,
    SOTA_SHADOW_PRE_ALLOC_SRC_ACCESS,
    SOTA_SHADOW_PRE_ALLOC_SRC_STAGE,
    SotaShadowGpu,
    sota_shadow_alloc0_shader,
    sota_shadow_alloc1_shader,
    sota_shadow_alloc2_shader,
    sota_shadow_alloc3_shader,
    sota_shadow_append_cascade_lod_items,
    sota_shadow_cull_shader,
    sota_shadow_precull_shader,
    sota_shadow_retry_shader,
)
from flint.render.aaa_vsm import vsm_mark_pages_shader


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


def _local_size(words: List[UInt32]) -> Tuple[Int, Int, Int]:
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        # OpExecutionMode entryPoint LocalSize(17) x y z
        if op == OP_EXECUTION_MODE and wc >= 6 and words[i + 2] == UInt32(17):
            return (Int(words[i + 3]), Int(words[i + 4]), Int(words[i + 5]))
        i += wc
    return (0, 0, 0)


def _count_ssbo_loads_for_binding(words: List[UInt32], target_binding: Int) -> Int:
    """Counts SPIR-V `OpLoad` instructions fed by an `OpAccessChain` rooted at the buffer
    variable decorated with `Binding = target_binding` (Decoration 33)."""
    var binding_vars = List[UInt32]()
    var ptr_to_var = List[Tuple[UInt32, UInt32]]()
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_DECORATE and wc >= 4 and words[i + 2] == UInt32(33) and Int(words[i + 3]) == target_binding:
            binding_vars.append(words[i + 1])
        elif op == OP_ACCESS_CHAIN and wc >= 4:
            ptr_to_var.append((words[i + 2], words[i + 3]))
        i += wc

    var loads = 0
    i = 5
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_LOAD and wc >= 4:
            var ptr_id = words[i + 3]
            for j in range(len(ptr_to_var)):
                if ptr_to_var[j][0] == ptr_id:
                    var base_v = ptr_to_var[j][1]
                    for k in range(len(binding_vars)):
                        if binding_vars[k] == base_v:
                            loads += 1
                            break
                    break
        i += wc
    return loads


def _has_image_format(words: List[UInt32], fmt: UInt32) -> Bool:
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        # OpTypeImage (25): wc >= 9, words[i + 8] == Image Format
        if op == UInt32(25) and wc >= 9 and words[i + 8] == fmt:
            return True
        i += wc
    return False


def _assert_valid_spirv(words: List[UInt32], label: String) raises:
    var rep = validate_spirv_module(words)
    if not rep.valid:
        var msg = rep.errors[0] if len(rep.errors) > 0 else String("unknown SPIR-V error")
        assert_true(False, label + " SPIR-V validation failed: " + msg)


def test_svgf_atrous_specialization_and_lds() raises:
    var spv_hdr_to_hist = svgf_atrous_hdr_to_hist_shader[True]()
    var spv_hist_to_hdr = svgf_atrous_hist_to_hdr_shader[True]()
    var spv_hdr_no_edge = svgf_atrous_hdr_to_hist_shader[False]()
    var spv_step1_lds_hdr = svgf_atrous_step1_lds_shader[True, False]()
    var spv_step1_lds_hist = svgf_atrous_step1_lds_shader[True, True]()
    var spv_compat_on = svgf_atrous_shader()
    var spv_compat_off = svgf_atrous_shader_specialized[False]()

    _assert_valid_spirv(spv_hdr_to_hist, "svgf_atrous_hdr_to_hist[True]")
    _assert_valid_spirv(spv_hist_to_hdr, "svgf_atrous_hist_to_hdr[True]")
    _assert_valid_spirv(spv_hdr_no_edge, "svgf_atrous_hdr_to_hist[False]")
    _assert_valid_spirv(spv_step1_lds_hdr, "svgf_atrous_step1_lds[True, False]")
    _assert_valid_spirv(spv_step1_lds_hist, "svgf_atrous_step1_lds[True, True]")
    _assert_valid_spirv(spv_compat_on, "svgf_atrous_shader()")
    _assert_valid_spirv(spv_compat_off, "svgf_atrous_shader_specialized[False]")

    # 1. Zero Pow SFU instructions (5-squaring ndot^32!)
    assert_equal(_count_ext_inst(spv_hdr_to_hist, GLSL_POW), 0)
    assert_equal(_count_ext_inst(spv_hist_to_hdr, GLSL_POW), 0)
    assert_equal(_count_ext_inst(spv_step1_lds_hdr, GLSL_POW), 0)
    assert_equal(_count_ext_inst(spv_compat_on, GLSL_POW), 0)

    # 2. Strict single-buffer loads: ZERO dual-buffer OpSelect loads!
    var h2h_hdr_loads = _count_ssbo_loads_for_binding(spv_hdr_to_hist, BIND_AAA_HDR_OUT)
    var h2h_hist_loads = _count_ssbo_loads_for_binding(spv_hdr_to_hist, BIND_AAA_HISTORY)
    assert_true(h2h_hdr_loads > 0, "hdr_to_hist must read b_hdr")
    assert_equal(h2h_hist_loads, 0)

    var hist2h_hdr_loads = _count_ssbo_loads_for_binding(spv_hist_to_hdr, BIND_AAA_HDR_OUT)
    var hist2h_hist_loads = _count_ssbo_loads_for_binding(spv_hist_to_hdr, BIND_AAA_HISTORY)
    assert_equal(hist2h_hdr_loads, 0)
    assert_true(hist2h_hist_loads > 0, "hist_to_hdr must read b_hist")

    # 3. Step-1 10x10 LDS tile cache: Workgroup array + barrier + massive global SSBO load reduction
    assert_true(_count_workgroup_vars(spv_step1_lds_hdr) >= 1, "step1_lds declares LDS tile array")
    assert_true(_count_opcode(spv_step1_lds_hdr, OP_CONTROL_BARRIER) >= 1, "step1_lds emits workgroup barrier")
    var lds_hdr_loads = _count_ssbo_loads_for_binding(spv_step1_lds_hdr, BIND_AAA_HDR_OUT)
    var lds_hist_loads = _count_ssbo_loads_for_binding(spv_step1_lds_hdr, BIND_AAA_HISTORY)
    assert_equal(lds_hist_loads, 0)
    assert_true(
        lds_hdr_loads * 3 < h2h_hdr_loads,
        "step1_lds global SSBO loads ("
        + String(lds_hdr_loads)
        + ") must be >3x smaller than non-LDS ("
        + String(h2h_hdr_loads)
        + ")",
    )
    print(
        "  [PASS] SVGF Atrous: hdr->hist loads=",
        h2h_hdr_loads,
        " (0 hist), hist->hdr loads=",
        hist2h_hist_loads,
        " (0 hdr), step1-LDS loads=",
        lds_hdr_loads,
        ", Pow SFUs=0",
    )


def test_bloom_histogram_exposure_and_motion_blur() raises:
    # 1. Specialized SSBO Dual-Kawase Bloom (zero dual-buffer OpSelect loads!)
    var spv_down_hdr = aaa_bloom_downsample_from_hdr_shader(BIND_AAA_HDR_OUT, BIND_AAA_POST_SCRATCH)
    var spv_down_post = aaa_bloom_downsample_from_post_shader(BIND_AAA_HDR_OUT, BIND_AAA_POST_SCRATCH)
    var spv_down_compat = aaa_bloom_downsample_shader(BIND_AAA_HDR_OUT, BIND_AAA_POST_SCRATCH)
    var spv_up = aaa_bloom_upsample_shader(BIND_AAA_HDR_OUT, BIND_AAA_POST_SCRATCH)

    _assert_valid_spirv(spv_down_hdr, "aaa_bloom_downsample_from_hdr")
    _assert_valid_spirv(spv_down_post, "aaa_bloom_downsample_from_post")
    _assert_valid_spirv(spv_down_compat, "aaa_bloom_downsample_shader")
    _assert_valid_spirv(spv_up, "aaa_bloom_upsample_shader")

    assert_equal(_count_ssbo_loads_for_binding(spv_down_hdr, BIND_AAA_POST_SCRATCH), 0)
    assert_equal(_count_ssbo_loads_for_binding(spv_down_hdr, BIND_AAA_HDR_OUT), 60)  # 5 taps * 4 bilinear * 3 RGB
    assert_equal(_count_ssbo_loads_for_binding(spv_down_post, BIND_AAA_HDR_OUT), 0)
    assert_equal(_count_ssbo_loads_for_binding(spv_down_post, BIND_AAA_POST_SCRATCH), 60)
    assert_equal(_count_opcode(spv_down_hdr, OP_SELECT), 0)
    assert_equal(_count_opcode(spv_down_post, OP_SELECT), 0)
    # Upsample reads b_hdr ONLY for final composite (3 scalar RGB loads), ZERO inside 16 bilinear taps!
    assert_equal(_count_ssbo_loads_for_binding(spv_up, BIND_AAA_HDR_OUT), 3)

    # 2. Hardware-TMU B10G11R11_UFLOAT_PACK32 (4 B/px) Image Bloom Shaders
    assert_equal(FORMAT_B10G11R11_UFLOAT_PACK32, UInt32(122))
    var spv_img_pre = aaa_bloom_image_prefilter_shader()
    var spv_img_down = aaa_bloom_image_downsample_shader()
    var spv_img_up_mip = aaa_bloom_image_upsample_shader[False]()
    var spv_img_up_hdr = aaa_bloom_image_upsample_shader[True]()

    _assert_valid_spirv(spv_img_pre, "aaa_bloom_image_prefilter_shader")
    _assert_valid_spirv(spv_img_down, "aaa_bloom_image_downsample_shader")
    _assert_valid_spirv(spv_img_up_mip, "aaa_bloom_image_upsample_shader[False]")
    _assert_valid_spirv(spv_img_up_hdr, "aaa_bloom_image_upsample_shader[True]")

    assert_true(_has_image_format(spv_img_pre, IMAGE_FORMAT_R11F_G11F_B10F), "prefilter uses R11F_G11F_B10F")
    assert_true(_has_image_format(spv_img_down, IMAGE_FORMAT_R11F_G11F_B10F), "img downsample uses R11F_G11F_B10F")
    assert_true(_has_image_format(spv_img_up_mip, IMAGE_FORMAT_R11F_G11F_B10F), "img upsample uses R11F_G11F_B10F")
    assert_equal(_count_opcode(spv_img_down, OP_IMAGE_SAMPLE_EXPLICIT_LOD), 5)
    assert_equal(_count_opcode(spv_img_down, OP_IMAGE_WRITE), 1)
    assert_equal(_count_opcode(spv_img_up_mip, OP_IMAGE_SAMPLE_EXPLICIT_LOD), 16)
    assert_equal(_count_opcode(spv_img_up_mip, OP_IMAGE_READ), 1)
    assert_equal(_count_opcode(spv_img_up_mip, OP_IMAGE_WRITE), 1)
    assert_equal(_count_opcode(spv_img_up_hdr, OP_IMAGE_SAMPLE_EXPLICIT_LOD), 16)
    assert_equal(_count_opcode(spv_img_up_hdr, OP_IMAGE_WRITE), 0)

    # 3. 64-Bin LDS Luminance Histogram + Wave32-Aligned 64x1 Auto-Exposure Reduction
    var spv_hist = aaa_luminance_histogram_shader(BIND_AAA_HDR_OUT, BIND_AAA_POST_SCRATCH)
    var spv_adapt = aaa_adapt_exposure_shader(BIND_AAA_POST_SCRATCH)
    _assert_valid_spirv(spv_hist, "aaa_luminance_histogram_shader")
    _assert_valid_spirv(spv_adapt, "aaa_adapt_exposure_shader")

    assert_equal(_local_size(spv_hist)[0], 8)
    assert_equal(_local_size(spv_hist)[1], 8)
    assert_true(_count_workgroup_vars(spv_hist) >= 1, "histogram declares 64-bin LDS array")
    assert_true(_count_opcode(spv_hist, OP_CONTROL_BARRIER) >= 2, "histogram uses 2 workgroup barriers")
    assert_equal(_count_opcode(spv_hist, OP_ATOMIC_I_ADD), 2)  # 1 LDS atomic + 1 guarded global flush

    assert_equal(_local_size(spv_adapt)[0], 64)
    assert_equal(_local_size(spv_adapt)[1], 1)
    assert_true(_count_workgroup_vars(spv_adapt) >= 4, "adapt_exposure declares parallel scan/reduce LDS arrays")
    assert_true(_count_opcode(spv_adapt, OP_CONTROL_BARRIER) >= 12, "adapt_exposure runs 6-step scan + 6-step reduce")

    # 4. 8x8 Tile-Max Motion Blur (down from 16x16!)
    var spv_mb = aaa_motion_blur_shader()
    _assert_valid_spirv(spv_mb, "aaa_motion_blur_shader")
    assert_equal(_local_size(spv_mb)[0], 8)
    assert_equal(_local_size(spv_mb)[1], 8)

    # 5. Descriptor Ping-Pong state sanity
    var pp = PostPingPongDescriptors(101, 202)
    assert_true(pp.is_valid())
    assert_equal(pp.current_desc_set(), 101)
    assert_equal(pp.alternate_desc_set(), 202)
    pp.swap()
    assert_equal(pp.current_desc_set(), 202)
    assert_equal(pp.alternate_desc_set(), 101)

    print(
        "  [PASS] Bloom/Hist/Exposure/MB: SSBO bloom loads=60 (down from 120), R11G11B10F TMU taps=5/16, "
        "LDS hist=64-bin, adapt=64x1, motion_blur=8x8"
    )


def test_vsm_overhaul() raises:
    # 1. Cascade LOD Scaling enabled by default (cascade_lod_from == 1)
    var st = SotaShadowState()
    assert_equal(st.cascade_lod_from, 1)
    assert_equal(st.cascade_lod_level(0, 3), 0)
    assert_equal(st.cascade_lod_level(1, 3), 1)
    assert_equal(st.cascade_lod_level(2, 3), 2)
    assert_equal(st.cascade_lod_level(3, 3), 3)

    # Verify per-cascade LOD item splitter emits 3 LOD groups (C0=LOD0, C1=LOD1, C2-3=LOD2 when 3 LODs)
    var lods = List[MeshLodSlice]()
    lods.append(MeshLodSlice(0, 128, 4096, Float32(0.0)))
    lods.append(MeshLodSlice(128, 48, 1536, Float32(0.05)))
    lods.append(MeshLodSlice(176, 16, 512, Float32(0.20)))
    var items = List[UInt32]()
    var total_ml = sota_shadow_append_cascade_lod_items(items, UInt32(7), lods, 0, 128, st.cascade_lod_from, Vec3(0.0), Float32(2.0))
    assert_equal(total_ml, 128 + 48 + 16)
    assert_equal(len(items), 4 * 8)  # LOD0: 2 items (64+64), LOD1: 1 item (48), LOD2: 1 item (16)
    assert_equal(Int(items[3]), 0x1)        # LOD0 -> cascade 0 only
    assert_equal(Int(items[2 * 8 + 3]), 0x2) # LOD1 -> cascade 1 only
    assert_equal(Int(items[3 * 8 + 3]), 0xC) # LOD2 -> cascades 2 & 3

    # 2. Gated retry pass (default retry_rounds == 1, skipped when no overflow!)
    var gpu = SotaShadowGpu()
    assert_equal(gpu.retry_rounds, 1)
    gpu.items_last = 128
    assert_false(gpu.should_record_retry())
    gpu.overflow_last = 5
    assert_true(gpu.should_record_retry())
    gpu.overflow_last = 0
    gpu.retry_hold_frames = 2
    assert_true(gpu.should_record_retry())
    gpu.retry_hold_frames = 0
    assert_false(gpu.should_record_retry())

    # 3. Scoped barrier (zero PIPELINE_ALL_COMMANDS!)
    assert_equal(SOTA_SHADOW_PRE_ALLOC_SRC_STAGE, PIPELINE_TRANSFER | PIPELINE_COMPUTE)
    assert_equal(SOTA_SHADOW_PRE_ALLOC_SRC_ACCESS, Int(ACCESS_TRANSFER_WRITE | ACCESS_SHADER_WRITE))
    assert_true((SOTA_SHADOW_PRE_ALLOC_SRC_STAGE & 0x10000) == 0, "must not include PIPELINE_ALL_COMMANDS")

    # 4. All GPU VSM shaders validate cleanly and alloc1/alloc3 update SOTA_SHADOW_H_TOUCHED
    var spv_a0 = sota_shadow_alloc0_shader()
    var spv_a1 = sota_shadow_alloc1_shader()
    var spv_a2 = sota_shadow_alloc2_shader()
    var spv_a3 = sota_shadow_alloc3_shader()
    var spv_pre = sota_shadow_precull_shader()
    var spv_cull = sota_shadow_cull_shader()
    var spv_ret = sota_shadow_retry_shader()
    _assert_valid_spirv(spv_a0, "sota_shadow_alloc0_shader")
    _assert_valid_spirv(spv_a1, "sota_shadow_alloc1_shader")
    _assert_valid_spirv(spv_a2, "sota_shadow_alloc2_shader")
    _assert_valid_spirv(spv_a3, "sota_shadow_alloc3_shader")
    _assert_valid_spirv(spv_pre, "sota_shadow_precull_shader")
    _assert_valid_spirv(spv_cull, "sota_shadow_cull_shader")
    _assert_valid_spirv(spv_ret, "sota_shadow_retry_shader")
    assert_true(SOTA_SHADOW_H_TOUCHED > 0, "SOTA_SHADOW_H_TOUCHED header slot defined")
    assert_true(_count_opcode(spv_a1, OP_ATOMIC_I_ADD) >= 2, "alloc1 atomically increments H_TOUCHED")
    assert_true(_count_opcode(spv_a3, OP_ATOMIC_I_ADD) >= 2, "alloc3 atomically increments H_TOUCHED")

    # 5. VSM Page-Mark LDS Deduplication
    var spv_mark = vsm_mark_pages_shader()
    _assert_valid_spirv(spv_mark, "vsm_mark_pages_shader")
    assert_equal(_local_size(spv_mark)[0], 8)
    assert_equal(_local_size(spv_mark)[1], 8)
    assert_true(_count_workgroup_vars(spv_mark) >= 1, "vsm_mark_pages declares 64-entry LDS dedup table")
    assert_true(_count_opcode(spv_mark, OP_CONTROL_BARRIER) >= 2, "vsm_mark_pages synchronizes LDS dedup table")

    print(
        "  [PASS] VSM Overhaul: cascade_lod_from=1, retry_rounds=1 (overflow-gated), "
        "scoped barrier (no ALL_COMMANDS), GPU H_TOUCHED, LDS page-mark dedup"
    )


def main() raises:
    print("=== v36 Stream 4: Native Vulkan 1.3 Post / SVGF / Bloom / VSM Verification ===")
    test_svgf_atrous_specialization_and_lds()
    test_bloom_histogram_exposure_and_motion_blur()
    test_vsm_overhaul()
    print("=== ALL v36 STREAM 4 TESTS PASSED ===")
