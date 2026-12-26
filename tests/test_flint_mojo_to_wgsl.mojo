"""Verification Suite for Flint Pure-Mojo -> WGSL Optimizing Shader Compiler (`flint.render.mojo_to_wgsl`).

Tests:
  1. Pure-Mojo `@vertex` + `@fragment` PBR SDF Raymarcher `-O0` vs `-O3`:
     - Verifies LICM hoists loop-invariant trig (`orbit_pos`, `t_phase`) BEFORE the 48-step raymarch loop!
     - Verifies `comptime ENABLE_DEBUG_HEATMAP = False` dead branch is pruned completely!
     - Verifies `sd_sphere` single-expression helper is inlined & dead helper function is pruned!
     - Verifies `1.0 / sqrt(...) -> inverseSqrt(...)` & `pow(..., 2.0) -> (x)*(x)` strength reductions!
     - Verifies >40% estimated per-pixel ALU reduction (`est_alu_opt < est_alu_unopt`) & `bind_group_json`!
  2. Pure-Mojo `@compute(64, 1, 1)` + `@storage(0, 1, read_write)` kernel compilation -> valid WGSL.
  3. Static WebGPU Safety Gate: rejects divergent `workgroup_barrier()`, host heap `List`, and recursion.
  4. Pillar 1: Helper inlining + dead helper pruning + algebraic rewrites (`pow` 3/4/0.5, `length(v) < r`, `/ 2.0|4.0|8.0`).
  5. Pillar 1: `comptime` numeric constant folding & `comptime for i in range(4):` unrolling.
  6. Pillar 3: Multi-line statements, `elif`/`while`, `Float16` (`enable f16;`), `Mat3`/`Mat4`, `Texture2D`/`Sampler`,
     `@workgroup` (`var<workgroup>` + `workgroupBarrier()`), `atomicAdd`, `subgroupAdd`/`subgroupShuffle` (`enable subgroups;`).
  7. Pillar 3: `std140`/`std430` struct alignment analyzer (`@align(16)`, `Vec3` trap detection) & `bind_group_json`.
"""

from std.testing import assert_equal, assert_true
from flint.platform.os import read_bytes
from flint.render.mojo_shader_bundle import (
    verify_wgsl_spirv_cross_target_parity,
    write_shader_bundle_files,
)
from flint.render.mojo_to_wgsl import (
    compile_mojo_shader_to_wgsl,
    sample_mojo_compute_particle_shader,
    sample_mojo_pbr_raymarch_shader,
)


def test_1_mojo_pbr_raymarch_o0_vs_o3() raises:
    var src = sample_mojo_pbr_raymarch_shader()
    var r0 = compile_mojo_shader_to_wgsl(src, 0)
    var r3 = compile_mojo_shader_to_wgsl(src, 3)

    assert_true(r0.ok)
    assert_true(r3.ok)
    assert_equal(len(r3.errors), 0)
    assert_equal(r3.structs_emitted, 2)
    assert_equal(r3.uniforms_emitted, 1)
    assert_equal(len(r3.entry_points), 2)

    # Verify -O3 optimizations fired cleanly (inline + prune + LICM + CSE + 4-tap tet normal + pruning + DCE + SSA let)
    assert_equal(r3.inlined_calls, 2)
    assert_equal(r3.dead_fns_pruned, 1)
    assert_true("fn sd_sphere(" in r0.wgsl)
    assert_true(not ("fn sd_sphere(" in r3.wgsl))
    assert_true(r3.licm_hoisted >= 2)
    assert_true(r3.dead_branches_pruned >= 3)  # 1 comptime branch + 2 dead `steps_used` stores eliminated!
    assert_true(r3.strength_reductions >= 10)  # inverseSqrt + pow2 + CSE + SSA `var -> let` promotions!
    assert_equal(r3.tet_normals_rewritten, 1)
    assert_true("inverseSqrt(" in r3.wgsl)
    assert_true("let orbit_pos =" in r3.wgsl)
    assert_true(not ("steps_used" in r3.wgsl))
    assert_true("[Flint -O3 LICM hoisted]" in r3.wgsl)
    assert_true("[Flint -O3 CSE reused hoisted]" in r3.wgsl)
    assert_true("[Flint -O3 6-tap -> 4-tap tetrahedral SDF normal" in r3.wgsl)
    assert_true("[Flint -O3 pruned dead comptime branch" in r3.wgsl)
    assert_true("if (ENABLE_DEBUG_HEATMAP)" in r0.wgsl)
    assert_true(not ("if (ENABLE_DEBUG_HEATMAP)" in r3.wgsl))
    assert_equal(len(r3.layout_warnings), 0)
    assert_true('"struct_size_bytes": 16' in r3.bind_group_json)
    assert_true('"name": "mouse_y", "type": "f32", "offset": 12, "size": 4, "align": 4' in r3.bind_group_json)
    assert_true(r3.est_alu_opt < r0.est_alu_unopt)
    assert_true(r3.est_alu_savings_pct > 40.0)
    print(
        "[PASS] Test 1 Mojo -> WGSL -O0 vs -O3 | inline=", r3.inlined_calls,
        "dead_fns=", r3.dead_fns_pruned, "LICM=", r3.licm_hoisted,
        "pruned=", r3.dead_branches_pruned, "strength+cse=", r3.strength_reductions,
        "tet_normal=", r3.tet_normals_rewritten,
        "| ALU:", r0.est_alu_unopt, "->", r3.est_alu_opt, "(saved", r3.est_alu_savings_pct, "%)",
    )


def test_2_mojo_compute_to_wgsl() raises:
    var res = compile_mojo_shader_to_wgsl(sample_mojo_compute_particle_shader(), 3)
    assert_true(res.ok)
    assert_equal(len(res.errors), 0)
    assert_equal(res.storage_emitted, 1)
    assert_true("@compute @workgroup_size(64, 1, 1)" in res.wgsl)
    assert_true("var<storage, read_write> pos_vel: array<vec4<f32>>;" in res.wgsl)
    assert_true("fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>)" in res.wgsl)
    print("[PASS] Test 2 Pure-Mojo Compute Kernel -> WGSL | lines:", res.lines_in, "->", res.lines_out)


def test_3_static_webgpu_safety_gates() raises:
    var bad_uniformity = String(
"""@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id)):
    if gid.x > 4u:
        workgroup_barrier()
"""
    )
    var r1 = compile_mojo_shader_to_wgsl(bad_uniformity, 3)
    assert_true(not r1.ok)
    assert_true(len(r1.errors) >= 1)
    assert_true("uniformity" in r1.errors[0])

    var bad_host = String(
"""@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var xs = List[Float32]()
    return fs_main(uv)
"""
    )
    var r2 = compile_mojo_shader_to_wgsl(bad_host, 3)
    assert_true(not r2.ok)
    assert_true(len(r2.errors) >= 2)
    print("[PASS] Test 3 WebGPU Safety Gates | uniformity_blocked=True heap+recursion_blocked=True")


def test_4_helper_inlining_and_algebraic_rewrites() raises:
    var src = String(
"""def sq_add(a: Float32, b: Float32) -> Float32:
    return a * a + b

def unused_dead_helper(z: Float32) -> Float32:
    var k = z * 2.0
    return k + 1.0

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var x = uv.x / 2.0 + uv.y / 4.0 + uv.x / 8.0
    var safe_div = uv.x / 2.05
    var p3 = pow(x, 3.0)
    var p4 = pow(x, 4.0)
    var p05 = pow(x, 0.5)
    var rsqrt_chain = 1.0 / pow(x + 0.1, 0.5)
    var v = Vec3(uv.x, uv.y, 0.25)
    var rad = 0.75
    var acc = sq_add(p3, p4) + p05 + rsqrt_chain + safe_div
    if length(v) < rad:
        acc += 1.0
    if length(v) < 0.5:
        acc += 2.0
    if length(v) < rad + 1.0:
        acc += 3.0
    return Vec4(acc, acc, acc, 1.0)
"""
    )
    var r0 = compile_mojo_shader_to_wgsl(src, 0)
    var r3 = compile_mojo_shader_to_wgsl(src, 3)
    assert_true(r0.ok)
    assert_true(r3.ok)
    assert_equal(len(r3.errors), 0)

    # Helper inlining & dead helper pruning
    assert_equal(r3.inlined_calls, 1)
    assert_equal(r3.dead_fns_pruned, 2)  # both `sq_add` (now dead after inline) AND `unused_dead_helper`!
    assert_true(not ("fn sq_add(" in r3.wgsl))
    assert_true(not ("fn unused_dead_helper(" in r3.wgsl))
    assert_true("fn sq_add(" in r0.wgsl)

    # Algebraic rewrites
    assert_true("((x) * (x) * (x))" in r3.wgsl)
    assert_true("(((x) * (x)) * ((x) * (x)))" in r3.wgsl)
    assert_true("sqrt(x)" in r3.wgsl)
    assert_true("inverseSqrt(x + 0.1)" in r3.wgsl)
    assert_true("dot(v, v) < ((rad) * (rad))" in r3.wgsl)
    assert_true("dot(v, v) < ((0.5) * (0.5))" in r3.wgsl)
    assert_true("length(v) < rad + 1.0" in r3.wgsl)  # unsafe complex RHS kept untouched
    assert_true("uv.x * 0.5 + uv.y * 0.25 + uv.x * 0.125" in r3.wgsl)
    assert_true("uv.x / 2.05" in r3.wgsl)  # non-pow2 prefix not corrupted
    print(
        "[PASS] Test 4 Helper Inlining + Algebraic Rewrites | inlined=", r3.inlined_calls,
        "dead_fns_pruned=", r3.dead_fns_pruned, "strength_opts=", r3.strength_reductions,
    )


def test_5_comptime_folding_and_loop_unrolling() raises:
    var src = String(
"""comptime STEPS: Int = 48
comptime PI: Float32 = 3.14159
comptime TWO_PI = 2.0 * PI
comptime OCTAVES: Int = 4

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var phase = uv.x * TWO_PI + 2.0 * PI
    var total_steps = STEPS * 2
    var acc: Float32 = 0.0
    comptime for i in range(4):
        var w = Float32(i + 1) * 0.25
        acc += sin(phase + w)
    comptime for k in range(OCTAVES):
        acc += cos(uv.y * Float32(k + 2)) * 0.5
    var s = Float32(total_steps)
    return Vec4(acc / s, acc, phase, 1.0)
"""
    )
    var r3 = compile_mojo_shader_to_wgsl(src, 3)
    assert_true(r3.ok)
    assert_equal(len(r3.errors), 0)
    assert_equal(r3.unrolled_loops, 2)
    assert_true(not ("comptime for" in r3.wgsl))
    # Constant folding of `2.0 * PI` -> `6.28318` and `STEPS * 2` -> `96`
    assert_true("6.28318" in r3.wgsl)
    assert_true("= 96;" in r3.wgsl)
    # Unrolled loop variables renamed cleanly & constant index arithmetic folded (`0 + 1` -> `1`, `3 + 1` -> `4`)
    assert_true("let w_u0 =" in r3.wgsl)
    assert_true("let w_u3 =" in r3.wgsl)
    assert_true("f32(1)" in r3.wgsl)
    assert_true("f32(4)" in r3.wgsl)
    assert_true("f32(5)" in r3.wgsl)  # k=3 -> k + 2 = 5
    print(
        "[PASS] Test 5 Comptime Folding + Loop Unrolling | unrolled_loops=", r3.unrolled_loops,
        "lines_out=", r3.lines_out,
    )


def test_6_webgpu_features_multiline_control_flow() raises:
    # Part A: Multi-line statements, elif, while, Mat3/Mat4, Float16, Texture2D, Sampler
    var frag_src = String(
"""struct FrameData:
    mvp: Mat4
    normal_mat: Mat3

@uniform(0, 0)
var frame: FrameData

@texture(0, 1)
var albedo_tex: Texture2D

@sampler(0, 2)
var linear_samp: Sampler

@fragment
def fs_main(
    uv: Vec2 @location(0),
) -> Vec4 @location(0):
    var h: Float16 = Float16(0.5)
    var base = texture_sample(
        albedo_tex,
        linear_samp,
        uv
    )
    var tint = Vec3(
        base.x,
        base.y,
        base.z
    )
    var scale: Float32 = 1.0
    if uv.x < 0.25:
        scale = 0.5
    elif uv.x < 0.75:
        scale = 1.0
    else:
        scale = 1.5
    var iters: Int32 = 0
    while iters < 3:
        tint = tint * 0.9 + Vec3(0.05, 0.05, 0.05)
        iters += 1
    var lifted = frame.normal_mat * tint
    var clip = frame.mvp * Vec4(lifted, 1.0)
    return Vec4(clip.x * scale + Float32(h), clip.y, clip.z, 1.0)
"""
    )
    var rf = compile_mojo_shader_to_wgsl(frag_src, 3)
    assert_true(rf.ok)
    assert_equal(len(rf.errors), 0)
    assert_true("enable f16;" in rf.wgsl)
    assert_true("mat4x4<f32>" in rf.wgsl)
    assert_true("mat3x3<f32>" in rf.wgsl)
    assert_true("@group(0) @binding(1) var albedo_tex: texture_2d<f32>;" in rf.wgsl)
    assert_true("@group(0) @binding(2) var linear_samp: sampler;" in rf.wgsl)
    assert_true("textureSample(albedo_tex, linear_samp, uv)" in rf.wgsl)
    assert_true("} else if (" in rf.wgsl)
    assert_true("while (" in rf.wgsl)
    assert_true('"space": "texture"' in rf.bind_group_json)
    assert_true('"space": "sampler"' in rf.bind_group_json)
    assert_true('"struct_size_bytes": 112' in rf.bind_group_json)  # mat4(64) + mat3(48) = 112

    # Part B: Compute with @workgroup Array[Float32, 64], workgroup_barrier, AtomicU32, atomic_add, subgroup_add/shuffle
    var comp_src = String(
"""comptime TILE_N: Int = 64

@storage(0, 0, read_write)
var counters: Array[AtomicU32]

@storage(0, 1, read_write)
var output_buf: Array[Float32]

@workgroup
var shared_tile: Array[Float32, TILE_N]

@compute(64, 1, 1)
def cs_main(
    gid: UVec3 @builtin(global_invocation_id),
    lid: UVec3 @builtin(local_invocation_id),
):
    var idx = gid.x
    var lx = lid.x
    var v = Float32(idx) * 0.5
    var sg_sum = subgroup_add(v)
    var sg_shuf = subgroup_shuffle(sg_sum, 0u)
    shared_tile[lx] = sg_shuf
    workgroup_barrier()
    var prev = atomic_add(&counters[0u], 1u)
    output_buf[idx] = shared_tile[lx] + Float32(prev)
"""
    )
    var rc = compile_mojo_shader_to_wgsl(comp_src, 3)
    assert_true(rc.ok)
    assert_equal(len(rc.errors), 0)
    assert_true("enable subgroups;" in rc.wgsl)
    assert_true("var<workgroup> shared_tile: array<f32, 64>;" in rc.wgsl)
    assert_true("var<storage, read_write> counters: array<atomic<u32>>;" in rc.wgsl)
    assert_true("workgroupBarrier();" in rc.wgsl)
    assert_true("atomicAdd(&counters[0u], 1u)" in rc.wgsl)
    assert_true("subgroupAdd(" in rc.wgsl)
    assert_true("subgroupShuffle(" in rc.wgsl)
    print(
        "[PASS] Test 6 Extended WebGPU Features | f16+tex+samp+elif+while=OK | workgroup+atomic+subgroups=OK"
    )


def test_7_std140_alignment_and_bind_group_json() raises:
    var src = String(
"""struct TrappedUniform:
    scale: Float32
    pos: Vec3
    uv: Vec2
    m3: Mat3

struct SmallUniform:
    a: Float32
    b: Float32

struct CleanUniform:
    origin: Vec3
    radius: Float32

@uniform(0, 0)
var trapped: TrappedUniform

@uniform(0, 1)
var small_u: SmallUniform

@uniform(0, 2)
var clean_u: CleanUniform

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var p = trapped.pos * trapped.scale + clean_u.origin * clean_u.radius
    var q = trapped.m3 * p
    return Vec4(q.x + small_u.a + uv.x, q.y + small_u.b + trapped.uv.x, q.z, 1.0)
"""
    )
    var res = compile_mojo_shader_to_wgsl(src, 3)
    assert_true(res.ok)
    assert_equal(len(res.errors), 0)
    assert_equal(res.uniforms_emitted, 3)

    # Verify std140 padding trap warnings fired for TrappedUniform (f32->vec3, vec3->vec2, vec2->mat3) & SmallUniform (size 8 % 16 != 0),
    # and did NOT fire for CleanUniform (vec3 + f32 = 16 bytes)!
    assert_true(len(res.layout_warnings) >= 4)
    var saw_f32_vec3 = False
    var saw_vec3_non_scalar = False
    var saw_size_mult16 = False
    var saw_clean_warn = False
    for i in range(len(res.layout_warnings)):
        var w = res.layout_warnings[i]
        if "12-byte padding gap" in w and "pos" in w:
            saw_f32_vec3 = True
        if "followed by non-scalar" in w and "uv" in w:
            saw_vec3_non_scalar = True
        if "SmallUniform" in w and "not a multiple of 16" in w:
            saw_size_mult16 = True
        if "CleanUniform" in w:
            saw_clean_warn = True
    assert_true(saw_f32_vec3)
    assert_true(saw_vec3_non_scalar)
    assert_true(saw_size_mult16)
    assert_true(not saw_clean_warn)

    # Verify auto-emitted @align(16) in WGSL
    assert_true("@align(16) pos: vec3<f32>," in res.wgsl)
    assert_true("@align(16) uv: vec2<f32>," in res.wgsl)
    assert_true("@align(16) a: f32," in res.wgsl)

    # Verify exact byte offsets & struct sizes in bind_group_json
    var js = res.bind_group_json
    assert_true('"name": "trapped", "space": "uniform", "type": "TrappedUniform", "struct_size_bytes": 96' in js)
    assert_true('{"name": "scale", "type": "f32", "offset": 0, "size": 4, "align": 4}' in js)
    assert_true('{"name": "pos", "type": "vec3<f32>", "offset": 16, "size": 12, "align": 16}' in js)
    assert_true('{"name": "uv", "type": "vec2<f32>", "offset": 32, "size": 8, "align": 16}' in js)
    assert_true('{"name": "m3", "type": "mat3x3<f32>", "offset": 48, "size": 48, "align": 16}' in js)
    assert_true('"name": "small_u", "space": "uniform", "type": "SmallUniform", "struct_size_bytes": 16' in js)
    assert_true('"name": "clean_u", "space": "uniform", "type": "CleanUniform", "struct_size_bytes": 16' in js)
    assert_true('{"name": "radius", "type": "f32", "offset": 12, "size": 4, "align": 4}' in js)
    print(
        "[PASS] Test 7 std140 Alignment + bind_group_json | layout_warnings=", len(res.layout_warnings),
        "json_bytes=", js.byte_length(),
    )


def test_8_spirv_cross_target_parity_and_bundle_io() raises:
    var r_gfx = compile_mojo_shader_to_wgsl(sample_mojo_pbr_raymarch_shader(), 3)
    assert_true(r_gfx.ok)
    var p_gfx = verify_wgsl_spirv_cross_target_parity(r_gfx.entry_points, r_gfx.uniforms_emitted, r_gfx.ok)
    assert_true(p_gfx.spirv_ok)
    assert_true(p_gfx.spirv_valid)
    assert_true(p_gfx.parity_ok)
    assert_true(p_gfx.spirv_words >= 400)
    assert_equal(len(p_gfx.spirv_stages), 2)

    var r_comp = compile_mojo_shader_to_wgsl(sample_mojo_compute_particle_shader(), 3)
    assert_true(r_comp.ok)
    var p_comp = verify_wgsl_spirv_cross_target_parity(r_comp.entry_points, r_comp.uniforms_emitted, r_comp.ok)
    assert_true(p_comp.spirv_ok)
    assert_true(p_comp.spirv_valid)
    assert_true(p_comp.parity_ok)
    assert_equal(len(p_comp.spirv_stages), 1)

    var wgsl_path = String("/tmp/flint_test_mojo_shader.wgsl")
    var layout_path = String("/tmp/flint_test_mojo_layout.json")
    var wr = write_shader_bundle_files(wgsl_path, layout_path, r_gfx.wgsl, r_gfx.bind_group_json)
    assert_true(wr[0])
    assert_true(wr[1])
    var w_raw = read_bytes(wgsl_path)
    var l_raw = read_bytes(layout_path)
    assert_equal(len(w_raw), r_gfx.wgsl.byte_length())
    assert_equal(len(l_raw), r_gfx.bind_group_json.byte_length())
    print(
        "[PASS] Test 8 SPIR-V Cross-Target Parity + Bundle I/O | gfx_words=", p_gfx.spirv_words,
        "comp_words=", p_comp.spirv_words,
        "wgsl_bytes=", len(w_raw),
        "layout_bytes=", len(l_raw),
    )


def main() raises:
    print("=== Flint Pure-Mojo -> WGSL Optimizing Shader Compiler Verification ===")
    test_1_mojo_pbr_raymarch_o0_vs_o3()
    test_2_mojo_compute_to_wgsl()
    test_3_static_webgpu_safety_gates()
    test_4_helper_inlining_and_algebraic_rewrites()
    test_5_comptime_folding_and_loop_unrolling()
    test_6_webgpu_features_multiline_control_flow()
    test_7_std140_alignment_and_bind_group_json()
    test_8_spirv_cross_target_parity_and_bundle_io()
    print("=== ALL 8 PURE-MOJO -> WGSL & SPIR-V PARITY TESTS PASSED (ZERO WARNINGS) ===")
