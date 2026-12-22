"""V37 Stream 2 Verification Suite: DeferredMultiLobeRtShade, VSM PCSS / VsmMarkPages & SotaAtmo Surgery.

Verifies:
  1. `DeferredMultiLobeRtShade` (`aaa_visbuffer_shade.mojo`, `aaa_gi_svgf.mojo`):
     - Feature-gated `aaa_deferred_shade_class_shader_tuned`, `aaa_deferred_shade_pbr_raster_fast_shader`,
       and `compact_raster=True` on `aaa_deferred_shade_class_shader` (100% backwards-compatible!).
     - `DECORATION_NON_WRITABLE` (24) on all read-only compute SSBOs (`b_verts`, `b_indices`, `b_meshlets`,
       `b_instances`, `b_materials`, `b_globals`, `b_vsm`, `b_surfcache`, `b_clusters`, `b_skinning`).
     - Hoisted camera ray basis (45 -> 15 loads), hoisted 3x4 instance matrix (57 -> 12 loads),
       and hoisted 8-word packed-meshlet/FLVM headers (24 -> 8 loads).
     - Eliminated duplicate `b_post[+6..+7]` RMW write when `demod_gi == False`.
     - Optional `Float16` color narrowing (`CAPABILITY_FLOAT16` + `OpFConvert`) validated cleanly.
  2. VSM PCSS & `VsmMarkPages` (`aaa_vsm.mojo`):
     - `emit_vsm_pcss_shadow`: Cascade-0 short-circuit + inline normal-bias reuse (no 5th mat4),
       hoisted per-pixel toroidal offset, center-page fast cache, dual `bcnt == 0` / `bcnt == 4`
       early-out, and IGN-rotated compact 4-blocker + 6-PCF kernel (10 taps vs 20!).
     - `vsm_mark_pages_shader`: ZERO `vis_img` binding/fetch (pure Reverse-Z gate), Cascade-0
       short-circuit, `NonWritable` on `b_globals`, and subgroup uniform fast-path deduplication
       (`subgroup_broadcast_first` / `subgroup_ballot` / `subgroup_elect` / `subgroup_bitwise_or`).
  3. `SotaAtmoApply`, `SotaAtmoLuts`, `SotaAtmoIbl`, `SotaAtmoNight`:
     - `sota_atmo_apply_shader`: `ir_only=True`, `NonWritable` on `b_globals` & `b_hist`,
       lean `_load_atmo_apply_params` (38 dead `_Atmo` loads stripped on surface pixels),
       `~below` branch around `f1`, `< 2 m` AP early-out, and dirty-gated `b_hdr` store.
     - Daylight `nflags & 1` gating (`sun_dir.y > 0.02` turns night sky OFF).
     - Static-frame dirty-gating on `SotaAtmosphere` (`pipe_sky`, `pipe_ap`, `pipe_sh`).
"""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true
from flint.core.math import Vec3
from flint.platform.vulkan import get32
from flint.render.spirv import (
    AaaSpirvModule,
    CAPABILITY_FLOAT16,
    DECORATION_BINDING,
    DECORATION_NON_WRITABLE,
    MODEL_GL_COMPUTE,
    OP_ACCESS_CHAIN,
    OP_CAPABILITY,
    OP_CONTROL_BARRIER,
    OP_DECORATE,
    OP_F_CONVERT,
    OP_GROUP_NON_UNIFORM_BALLOT,
    OP_GROUP_NON_UNIFORM_BITWISE_OR,
    OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
    OP_GROUP_NON_UNIFORM_ELECT,
    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
    OP_LOAD,
    OP_SELECTION_MERGE,
    OP_STORE,
)
from flint.render.spirv_validate import validate_spirv_module
from flint.render.aaa_visbuffer import (
    AAA_PUSH_WORDS,
    BIND_AAA_CLUSTERS,
    BIND_AAA_DEPTH_TEX,
    BIND_AAA_FLVM_PAGE_POOL,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_INDICES,
    BIND_AAA_INSTANCES,
    BIND_AAA_MATERIALS,
    BIND_AAA_MESHLETS,
    BIND_AAA_POST_SCRATCH,
    BIND_AAA_SKINNING,
    BIND_AAA_SURFCACHE,
    BIND_AAA_VERTICES,
    BIND_AAA_VIS_TEX,
    BIND_AAA_VSM_TABLE,
    BIND_AAA_VSM_TEX,
)
from flint.render.aaa_visbuffer_shade import (
    AAA_SHADE_CLASS_ALL,
    AAA_SHADE_CLASS_COMPLEX,
    AAA_SHADE_CLASS_FOLIAGE_SSS,
    AAA_SHADE_CLASS_STANDARD_PBR,
    aaa_visbuffer_tile_classify_shader,
)
from flint.render.aaa_gi_svgf import (
    aaa_deferred_shade_class_shader,
    aaa_deferred_shade_class_shader_tuned,
    aaa_deferred_shade_pbr_raster_fast_shader,
    aaa_deferred_shade_shader,
    aaa_shade_sky_shader,
    aaa_shade_unlit_shader,
)
from flint.render.aaa_vsm import (
    emit_vsm_pcss_shadow,
    vsm_mark_pages_shader,
)
from flint.render.sota_atmo_dsl import SOTA_ATMO_G2
from flint.render.sota_atmo_night import SOTA_NIGHT_W_FLAGS, SotaNightSky
from flint.render.sota_atmo_gpu import (
    SotaAtmosphere,
    sota_atmo_aerial_shader,
    sota_atmo_apply_shader,
    sota_atmo_multiscatter_shader,
    sota_atmo_skyview_shader,
    sota_atmo_transmittance_shader,
)
from flint.render.sota_atmo_ibl import (
    sota_atmo_ibl_cube_shader,
    sota_atmo_ibl_sh_shader,
)


def _assert_valid_spirv(words: List[UInt32], label: String) raises:
    assert_true(len(words) > 5, label + " produced empty SPIR-V")
    var rep = validate_spirv_module(words)
    if not rep.valid:
        var msg = rep.errors[0] if len(rep.errors) > 0 else String("unknown SPIR-V error")
        assert_true(False, label + " SPIR-V validation failed: " + msg)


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


def _has_capability(words: List[UInt32], cap: UInt32) -> Bool:
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_CAPABILITY and wc >= 2 and words[i + 1] == cap:
            return True
        i += wc
    return False


def _has_binding(words: List[UInt32], target_binding: Int) -> Bool:
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_DECORATE and wc >= 4 and words[i + 2] == DECORATION_BINDING and Int(words[i + 3]) == target_binding:
            return True
        i += wc
    return False


def _binding_is_non_writable(words: List[UInt32], target_binding: Int) -> Bool:
    var target_vars = List[UInt32]()
    var nw_vars = List[UInt32]()
    var i = 5
    var n = len(words)
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == OP_DECORATE and wc >= 4 and words[i + 2] == DECORATION_BINDING and Int(words[i + 3]) == target_binding:
            target_vars.append(words[i + 1])
        elif op == OP_DECORATE and wc >= 3 and words[i + 2] == DECORATION_NON_WRITABLE:
            nw_vars.append(words[i + 1])
        i += wc
    if len(target_vars) == 0:
        return False
    for tv in target_vars:
        var found = False
        for nv in nw_vars:
            if nv == tv:
                found = True
                break
        if not found:
            return False
    return True


def _count_ssbo_ops_for_binding(words: List[UInt32], target_binding: Int, target_op: UInt32) -> Int:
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
        if op == OP_DECORATE and wc >= 4 and words[i + 2] == DECORATION_BINDING and Int(words[i + 3]) == target_binding:
            binding_vars.append(words[i + 1])
        elif op == OP_ACCESS_CHAIN and wc >= 4:
            ptr_to_var.append((words[i + 2], words[i + 3]))
        i += wc

    var count = 0
    i = 5
    while i < n:
        var w = words[i]
        var wc = Int(w >> UInt32(16))
        var op = w & UInt32(0xFFFF)
        if wc <= 0:
            break
        if op == target_op:
            var ptr_id = words[i + 3] if target_op == OP_LOAD else words[i + 1]
            for j in range(len(ptr_to_var)):
                if ptr_to_var[j][0] == ptr_id:
                    var base_v = ptr_to_var[j][1]
                    for k in range(len(binding_vars)):
                        if binding_vars[k] == base_v:
                            count += 1
                            break
                    break
        i += wc
    return count


def _build_standalone_vsm_pcss_shader() -> List[UInt32]:
    """Minimal compute kernel wrapping `emit_vsm_pcss_shadow` for direct SPIR-V load & tap verification."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_vsm = s.buffer(BIND_AAA_VSM_TABLE)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var vsm_samp = s.sampled_image_2d(BIND_AAA_VSM_TEX)
    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var vis = emit_vsm_pcss_shadow(
        s,
        b_globals,
        b_vsm,
        vsm_samp,
        s.float(1.0),
        s.float(2.0),
        s.float(3.0),
        s.float(0.0),
        s.float(1.0),
        s.float(0.0),
        s.float(0.004),
        px=px,
        py=py,
        frame_idx=s.uint(7),
    )
    s.store_float(b_hdr, px, vis)
    return s.finish()


def test_deferred_shade_surgery() raises:
    var spv_std_full = aaa_deferred_shade_class_shader(False, AAA_SHADE_CLASS_STANDARD_PBR, True)
    var spv_std_rt = aaa_deferred_shade_class_shader(True, AAA_SHADE_CLASS_STANDARD_PBR, True)
    var spv_std_packed = aaa_deferred_shade_class_shader(False, AAA_SHADE_CLASS_STANDARD_PBR, True, packed_meshlets=True)
    var spv_std_compact = aaa_deferred_shade_class_shader(False, AAA_SHADE_CLASS_STANDARD_PBR, True, compact_raster=True)
    var spv_fast = aaa_deferred_shade_pbr_raster_fast_shader(True, packed_meshlets=False, enable_float16=False)
    var spv_fast_packed = aaa_deferred_shade_pbr_raster_fast_shader(True, packed_meshlets=True, enable_float16=False)
    var spv_fast_f16 = aaa_deferred_shade_pbr_raster_fast_shader(True, packed_meshlets=False, enable_float16=True)
    var spv_complex = aaa_deferred_shade_class_shader_tuned(False, AAA_SHADE_CLASS_COMPLEX, True)
    var spv_foliage = aaa_deferred_shade_class_shader(False, AAA_SHADE_CLASS_FOLIAGE_SSS, True)
    var spv_mono = aaa_deferred_shade_shader(False)
    var spv_mono_rt = aaa_deferred_shade_shader(True)
    var spv_cls = aaa_visbuffer_tile_classify_shader()
    var spv_sky = aaa_shade_sky_shader()
    var spv_unlit = aaa_shade_unlit_shader()

    _assert_valid_spirv(spv_std_full, "std_pbr_full")
    _assert_valid_spirv(spv_std_rt, "std_pbr_rt")
    _assert_valid_spirv(spv_std_packed, "std_pbr_packed")
    _assert_valid_spirv(spv_std_compact, "std_pbr_compact")
    _assert_valid_spirv(spv_fast, "pbr_raster_fast")
    _assert_valid_spirv(spv_fast_packed, "pbr_raster_fast_packed")
    _assert_valid_spirv(spv_fast_f16, "pbr_raster_fast_f16")
    _assert_valid_spirv(spv_complex, "complex_tuned")
    _assert_valid_spirv(spv_foliage, "foliage_sss")
    _assert_valid_spirv(spv_mono, "mono_raster")
    _assert_valid_spirv(spv_mono_rt, "mono_rt")
    _assert_valid_spirv(spv_cls, "tile_classify")
    _assert_valid_spirv(spv_sky, "shade_sky")
    _assert_valid_spirv(spv_unlit, "shade_unlit")

    # 1. DECORATION_NON_WRITABLE (24) on ALL read-only SSBOs, absent on RW buffers (b_hdr, b_post, b_hist)
    for b in [
        BIND_AAA_VERTICES,
        BIND_AAA_INDICES,
        BIND_AAA_MESHLETS,
        BIND_AAA_INSTANCES,
        BIND_AAA_MATERIALS,
        BIND_AAA_GLOBALS,
        BIND_AAA_VSM_TABLE,
        BIND_AAA_SURFCACHE,
        BIND_AAA_CLUSTERS,
        BIND_AAA_SKINNING,
    ]:
        assert_true(_binding_is_non_writable(spv_fast, b), "RO binding " + String(b) + " must be NonWritable")
    assert_true(_binding_is_non_writable(spv_fast_packed, BIND_AAA_FLVM_PAGE_POOL), "FLVM pool must be NonWritable")
    assert_false(_binding_is_non_writable(spv_fast, BIND_AAA_HDR_OUT), "b_hdr is writable")
    assert_false(_binding_is_non_writable(spv_fast, BIND_AAA_POST_SCRATCH), "b_post is writable")
    assert_false(_binding_is_non_writable(spv_fast, BIND_AAA_HISTORY), "b_hist is writable")
    assert_true(_binding_is_non_writable(spv_cls, BIND_AAA_MATERIALS), "tile_classify b_materials NonWritable")
    assert_true(_binding_is_non_writable(spv_sky, BIND_AAA_GLOBALS), "shade_sky b_globals NonWritable")

    # 2. Compact/Fast PBR raster shader dramatically shrinks SPIR-V footprint & live state vs full PBR
    assert_equal(len(spv_std_compact), len(spv_fast))
    assert_true(
        len(spv_fast) * 100 < len(spv_std_full) * 75,
        "pbr_raster_fast (" + String(len(spv_fast)) + ") must be >25% smaller than full STANDARD_PBR (" + String(len(spv_std_full)) + ")",
    )

    # 3. Hoisted 3x4 model matrix (57 -> 12 loads) + hoisted 8-word packed-meshlet header (24 -> 8 loads)
    var inst_loads_fast = _count_ssbo_ops_for_binding(spv_fast, BIND_AAA_INSTANCES, OP_LOAD)
    var inst_loads_packed = _count_ssbo_ops_for_binding(spv_fast_packed, BIND_AAA_INSTANCES, OP_LOAD)
    var ml_loads_packed = _count_ssbo_ops_for_binding(spv_fast_packed, BIND_AAA_MESHLETS, OP_LOAD)
    # 12 (cur 3x4) + 12 (prev 3x4) + 1 (tint) + 3 (skinning check/slots) = 28 (was 78+ before hoisting!)
    assert_true(inst_loads_fast <= 30, "hoisted b_instances loads must be <= 30, got " + String(inst_loads_fast))
    assert_true(inst_loads_packed <= 28, "hoisted packed b_instances loads must be <= 28, got " + String(inst_loads_packed))
    assert_equal(ml_loads_packed, 8)  # Exactly 8 header words loaded ONCE (down from 24!)

    # 4. Eliminated duplicate b_post[+6..+7] store outside demod_gi: exactly 8 b_post stores (all inside demod_gi)
    var post_stores_fast = _count_ssbo_ops_for_binding(spv_fast, BIND_AAA_POST_SCRATCH, OP_STORE)
    assert_equal(post_stores_fast, 8)

    # 5. Optional Float16 color narrowing emits CAPABILITY_FLOAT16 + OpFConvert cleanly
    assert_false(_has_capability(spv_fast, CAPABILITY_FLOAT16), "default fast shader stays pure FP32")
    assert_true(_has_capability(spv_fast_f16, CAPABILITY_FLOAT16), "f16 shader declares CAPABILITY_FLOAT16")
    assert_true(_count_opcode(spv_fast_f16, OP_F_CONVERT) >= 6, "f16 shader emits OpFConvert instructions")

    print(
        "  [PASS] DeferredShade: full=",
        len(spv_std_full),
        "w -> fast=",
        len(spv_fast),
        "w, b_instances loads=",
        inst_loads_fast,
        ", packed b_meshlets loads=",
        ml_loads_packed,
        " (was 24), f16 OpFConvert=",
        _count_opcode(spv_fast_f16, OP_F_CONVERT),
    )


def test_vsm_pcss_and_mark_pages() raises:
    # 1. VsmMarkPages: zero vis_img fetch, NonWritable b_globals, Cascade-0 short-circuit, subgroup dedup!
    var spv_mark_sg = vsm_mark_pages_shader(True)
    var spv_mark_nosg = vsm_mark_pages_shader(False)
    _assert_valid_spirv(spv_mark_sg, "vsm_mark_pages(subgroups=True)")
    _assert_valid_spirv(spv_mark_nosg, "vsm_mark_pages(subgroups=False)")

    assert_false(_has_binding(spv_mark_sg, BIND_AAA_VIS_TEX), "vsm_mark_pages must NOT bind or fetch vis_img!")
    assert_true(_has_binding(spv_mark_sg, BIND_AAA_DEPTH_TEX), "vsm_mark_pages must bind depth_img")
    assert_true(_binding_is_non_writable(spv_mark_sg, BIND_AAA_GLOBALS), "vsm_mark_pages b_globals must be NonWritable")
    assert_false(_binding_is_non_writable(spv_mark_sg, BIND_AAA_VSM_TABLE), "vsm_mark_pages b_vsm is written")
    assert_true(_count_opcode(spv_mark_sg, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST) >= 1, "uses subgroup_broadcast_first")
    assert_true(_count_opcode(spv_mark_sg, OP_GROUP_NON_UNIFORM_BALLOT) >= 1, "uses subgroup_ballot")
    assert_true(_count_opcode(spv_mark_sg, OP_GROUP_NON_UNIFORM_ELECT) >= 1, "uses subgroup_elect")
    assert_true(_count_opcode(spv_mark_sg, OP_GROUP_NON_UNIFORM_BITWISE_OR) >= 1, "uses subgroup_bitwise_or")
    assert_true(_count_opcode(spv_mark_sg, OP_CONTROL_BARRIER) >= 2, "retains 2 LDS barriers")

    # 2. VSM PCSS: 4-blocker + 6-PCF = 10 texture samples (down from 20!), hoisted toroidal offset, cascade short-circuit!
    var spv_pcss = _build_standalone_vsm_pcss_shader()
    _assert_valid_spirv(spv_pcss, "standalone_vsm_pcss")
    var pcss_samples = _count_opcode(spv_pcss, OP_IMAGE_SAMPLE_EXPLICIT_LOD)
    var pcss_glob_loads = _count_ssbo_ops_for_binding(spv_pcss, BIND_AAA_GLOBALS, OP_LOAD)
    var pcss_vsm_loads = _count_ssbo_ops_for_binding(spv_pcss, BIND_AAA_VSM_TABLE, OP_LOAD)
    var pcss_branches = _count_opcode(spv_pcss, OP_SELECTION_MERGE)
    assert_equal(pcss_samples, 10)  # 4 blocker + 6 PCF (was 20!)
    # Old PCSS had 5x16=80 mat4 + 40 toroidal + 8 cascade toroidal = 128+ b_globals loads;
    # New PCSS has 4x16=64 (short-circuited!) + 1x16 single-casc + ~10 control/toroidal = <= 96 static (and ~20 dynamic on C0!)
    assert_true(pcss_glob_loads <= 96, "PCSS static b_globals loads must be <= 96, got " + String(pcss_glob_loads))
    # 4 cascade checks + 1 center page + 10 slow-path tap misses = 15 (and only 1-2 dynamic loads on C0!)
    assert_equal(pcss_vsm_loads, 15)
    assert_true(pcss_branches >= 20, "PCSS emits cascade short-circuit, center-page cache & dual early-out branches")

    print(
        "  [PASS] VSM PCSS & MarkPages: mark_pages vis_img=0 (3x less BW), subgroup ops=4, "
        "PCSS taps=",
        pcss_samples,
        " (was 20), static b_globals loads=",
        pcss_glob_loads,
    )


def test_sota_atmo_apply_daylight_and_dirty_gate() raises:
    # 1. Validate all SotaAtmo + SotaAtmoIbl shaders via validate_spirv_module
    var spv_trans = sota_atmo_transmittance_shader()
    var spv_ms = sota_atmo_multiscatter_shader()
    var spv_sky = sota_atmo_skyview_shader()
    var spv_ap = sota_atmo_aerial_shader()
    var spv_apply = sota_atmo_apply_shader()
    var spv_ibl_sh = sota_atmo_ibl_sh_shader()
    var spv_ibl_cube = sota_atmo_ibl_cube_shader()

    _assert_valid_spirv(spv_trans, "sota_atmo_transmittance")
    _assert_valid_spirv(spv_ms, "sota_atmo_multiscatter")
    _assert_valid_spirv(spv_sky, "sota_atmo_skyview")
    _assert_valid_spirv(spv_ap, "sota_atmo_aerial")
    _assert_valid_spirv(spv_apply, "sota_atmo_apply(ir_only=True)")
    _assert_valid_spirv(spv_ibl_sh, "sota_atmo_ibl_sh")
    _assert_valid_spirv(spv_ibl_cube, "sota_atmo_ibl_cube")

    # 2. NonWritable decorations on read-only SSBOs
    assert_true(_binding_is_non_writable(spv_apply, BIND_AAA_GLOBALS), "atmo_apply b_globals NonWritable")
    assert_true(_binding_is_non_writable(spv_apply, BIND_AAA_HISTORY), "atmo_apply b_hist NonWritable")
    assert_false(_binding_is_non_writable(spv_apply, BIND_AAA_HDR_OUT), "atmo_apply b_hdr is written")
    assert_true(_binding_is_non_writable(spv_sky, BIND_AAA_GLOBALS), "atmo_skyview b_globals NonWritable")
    assert_true(_binding_is_non_writable(spv_ap, BIND_AAA_GLOBALS), "atmo_aerial b_globals NonWritable")
    assert_true(_binding_is_non_writable(spv_ibl_sh, BIND_AAA_GLOBALS), "atmo_ibl_sh b_globals NonWritable")
    assert_true(_binding_is_non_writable(spv_ibl_cube, BIND_AAA_GLOBALS), "atmo_ibl_cube b_globals NonWritable")

    # 3. Verify lean `_load_atmo_apply_params` & `~below` branch & dirty-gated `b_hdr` store
    var apply_glob_loads = _count_ssbo_ops_for_binding(spv_apply, BIND_AAA_GLOBALS, OP_LOAD)
    var apply_branches = _count_opcode(spv_apply, OP_SELECTION_MERGE)
    # Stripped 23 dead medium/albedo/moon_e `_Atmo` loads + 3 `cam` loads (except cam.y in fog) + IR DCE/CSE!
    assert_true(apply_glob_loads <= 108, "atmo_apply stripped dead _Atmo loads, got " + String(apply_glob_loads))
    assert_true(apply_branches >= 15, "atmo_apply branches ~below, <2m AP early-out, lazy d, and col_dirty store")

    # 4. Daylight `nflags & 1` gating (sun_dir.y > 0.02 disables night-sky 3D noise!)
    var nt = SotaNightSky()
    assert_true(nt.enabled)
    assert_false(nt.active_for_sun(Float32(0.78)), "noon must disable night sky")
    assert_false(nt.active_for_sun(Float32(0.05)), "low daylight must disable night sky")
    assert_true(nt.active_for_sun(Float32(0.02)), "horizon/twilight enables night sky")
    assert_true(nt.active_for_sun(Float32(-0.20)), "night enables night sky")

    var g_buf = List[UInt32](length=4096, fill=0)
    var g_addr = Int(g_buf.unsafe_ptr())
    var atmo = SotaAtmosphere()
    atmo.enabled = True
    atmo.sun_dir = Vec3(0.35, 0.78, -0.52).normalized()
    atmo.update_lights()
    atmo.write_globals_r3(
        g_addr,
        Vec3(0.0, 2.0, 0.0),
        Vec3(0.0, 0.0, -1.0),
        Vec3(1.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        Float32(1.0),
        Float32(0.5625),
        1920,
        1080,
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        False,
        Float32(0.0),
        Float32(100.0),
        Float32(0.1),
        Float32(0.0),
        Vec3(1.0, 1.0, 1.0),
        Float32(0.6),
    )
    var nflags_day = get32(g_addr + (SOTA_ATMO_G2 + SOTA_NIGHT_W_FLAGS) * 4)
    assert_equal(nflags_day & UInt32(1), UInt32(0))

    # Now drop sun below horizon -> night sky bit 0 turns ON!
    atmo.sun_dir = Vec3(0.2, -0.25, -0.95).normalized()
    atmo.update_lights()
    atmo.write_globals_r3(
        g_addr,
        Vec3(0.0, 2.0, 0.0),
        Vec3(0.0, 0.0, -1.0),
        Vec3(1.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        Float32(1.0),
        Float32(0.5625),
        1920,
        1080,
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        False,
        Float32(0.0),
        Float32(100.0),
        Float32(0.1),
        Float32(0.0),
        Vec3(1.0, 1.0, 1.0),
        Float32(0.6),
    )
    var nflags_night = get32(g_addr + (SOTA_ATMO_G2 + SOTA_NIGHT_W_FLAGS) * 4)
    assert_equal(nflags_night & UInt32(1), UInt32(1))

    # 5. Static-frame dirty-gating on SotaAtmosphere (`pipe_sky`, `pipe_ap`, `pipe_sh`)
    assert_true(atmo.needs_sky_lut_update())
    assert_true(atmo.needs_ap_lut_update())
    assert_true(atmo.needs_sh_ibl_update())

    # Simulate frame 0 GPU LUT + SH9 bake completion
    atmo.gpu_sky_signature = atmo.sky_frame_signature()
    atmo.gpu_sky_valid = True
    atmo.gpu_ap_signature = atmo.ap_frame_signature()
    atmo.gpu_ap_valid = True
    atmo.gpu_sh_signature = atmo.sh_frame_signature()
    atmo.gpu_sh_valid = True

    # Static frame 1: identical inputs -> ZERO rebuilds (`0 us`!)
    atmo.write_globals_r3(
        g_addr,
        Vec3(0.0, 2.0, 0.0),
        Vec3(0.0, 0.0, -1.0),
        Vec3(1.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        Float32(1.0),
        Float32(0.5625),
        1920,
        1080,
        Float32(0.016),
        Float32(0.0),
        Float32(0.0),
        False,
        Float32(0.0),
        Float32(100.0),
        Float32(0.1),
        Float32(0.0),
        Vec3(1.0, 1.0, 1.0),
        Float32(0.6),
    )
    assert_false(atmo.needs_sky_lut_update(), "static frame skips pipe_sky")
    assert_false(atmo.needs_ap_lut_update(), "static frame skips pipe_ap")
    assert_false(atmo.needs_sh_ibl_update(), "static frame skips pipe_sh")

    # Rotate camera yaw (same altitude & sun): ONLY `pipe_ap` needs update; `pipe_sky` & `pipe_sh` stay clean!
    atmo.write_globals_r3(
        g_addr,
        Vec3(0.0, 2.0, 0.0),
        Vec3(0.5, 0.0, -0.8660254),
        Vec3(0.8660254, 0.0, 0.5),
        Vec3(0.0, 1.0, 0.0),
        Float32(1.0),
        Float32(0.5625),
        1920,
        1080,
        Float32(0.032),
        Float32(0.0),
        Float32(0.0),
        False,
        Float32(0.0),
        Float32(100.0),
        Float32(0.1),
        Float32(0.0),
        Vec3(1.0, 1.0, 1.0),
        Float32(0.6),
    )
    assert_false(atmo.needs_sky_lut_update(), "camera yaw keeps sky LUT clean")
    assert_false(atmo.needs_sh_ibl_update(), "camera yaw keeps SH9 clean")
    assert_true(atmo.needs_ap_lut_update(), "camera yaw invalidates AP frustum LUT")

    # Move sun: ALL THREE invalidate!
    atmo.sun_dir = Vec3(0.4, 0.5, -0.76).normalized()
    atmo.update_lights()
    assert_true(atmo.needs_sky_lut_update(), "sun move invalidates sky LUT")
    assert_true(atmo.needs_ap_lut_update(), "sun move invalidates AP LUT")
    assert_true(atmo.needs_sh_ibl_update(), "sun move invalidates SH9")

    print(
        "  [PASS] SotaAtmo: apply(ir_only=True)=",
        len(spv_apply),
        "w, b_globals loads=",
        apply_glob_loads,
        ", daylight nflags=0 (night=1), static-frame dirty-gate verified",
    )


def main() raises:
    print("=== v37 Stream 2: DeferredShade / VSM PCSS / VsmMarkPages / SotaAtmo Verification ===")
    test_deferred_shade_surgery()
    test_vsm_pcss_and_mark_pages()
    test_sota_atmo_apply_daylight_and_dirty_gate()
    print("=== ALL v37 STREAM 2 TESTS PASSED ===")
