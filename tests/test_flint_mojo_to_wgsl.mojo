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
  8. SPIR-V cross-target parity and shader bundle I/O.
  9. Round 1 refinements: post-strength constant folding, single-atom paren cleanup, `/ 16.0` & `/ 32.0`,
     clean `for`-loop integer literal bounds, and `-O3` type-safe scalar `fma(a, b, c)` fusion.
  10. Round 2 refinements: Pass 8 dead `const` elimination, algebraic identity simplifications
      (`pow(x, 1.0|0.0)`, `x * 1.0`, `1.0 * x`, `x +/- 0.0` with boundary guards), and `std140`
      `"auto_pack"` field reordering JSON suggestions.
  11. Round 3 refinements: Exact `std140` `primary_uniform_bytes` propagation into SPIR-V 1.5
      parity verification and `.spv` binary write/readback validation (48-byte `CameraParams`).
  12. Rounds 4 & 5: Fast-math hardware rewrites (`clamp->saturate`, `pow(2.0,x)->exp2`,
      `A/sqrt(B)->(A*inverseSqrt(B))`, `mix(a,b,0/1)`), `comptime` numeric comparison branch
      folding, dead-store-before-overwrite cleanup, and `sample_mojo_texture_pbr_shader()`.
  13. Rounds 6 & 7: Built-in `sample_mojo_workgroup_reduce_shader()` (`@workgroup` + `@storage`
      read/read_write + `workgroupBarrier`), static GPU register pressure (`est_vgprs`),
      shared memory bytes (`workgroup_bytes`), theoretical occupancy (`est_occupancy_pct`),
      and feature flags (`uses_texture_sampler`, `uses_workgroup_mem`).
  14. Round 10 Stress: Nested `for` loops (outer LICM invariant + inner loop-dependent var +
      shadowed/mutated outer accumulator + pointer-taken `&counters[0u]` atomic) at `-O3`.
  15. Round 10 Parity Matrix: Full 4-preset (`raymarch`, `compute`, `texture_pbr`,
      `workgroup_reduce`) `-O0` vs `-O3` WGSL + SPIR-V 1.5 image/sampler & workgroup parity
      matrix with `.spv` magic readback verification.
  16. Round 10 Safety Corpus: Negative safety gate (`List[`, `Dict[`, `UnsafePointer`,
      direct recursion, non-uniform `workgroup_barrier()`) and empty/comment-only edge resilience.
  17. Full-Body SPIR-V 1.5 lowering & validation across all 4 presets (`spirv_full_body`,
      `spirv_body_ops >= 50`, `spirv_glsl_ext_ops >= 40` on `raymarch`, `spirv_cfg_blocks >= 10`
      on `raymarch` & `workgroup_reduce`, 0 validation errors).
  18. Typed AST + Struct Methods (`Material.shade` -> `Material_shade`) + Generic `comptime`
      Monomorphization (`scale_sum[4]` -> `scale_sum_4`) + Nested Structs + Source Map JSON round-trip.
  19. Typed Host Bindings (`.ts` + `.mojo`) via `mojo_host_bindings` for Preset 01 & 48B `CameraParams`
      (`writeCameraParams`, `pack_camera_params`, exact float offsets `0, 4, 8, 10`).
  20. Gap 4 WebGPU Features: 3D Indexed Mesh (`@location(0..2)` + `Mat4` + `Material.shade`),
      Hardware Subgroups (`enable subgroups;`, `subgroupAdd`, `32 B` SMEM), and
      `texture_storage_2d<rgba8unorm, write>` (`textureStore` + `Vec2I`).
"""

from std.collections import List
from std.ffi import external_call
from std.memory import bitcast
from std.testing import assert_equal, assert_true
from flint.platform.os import list_directory, make_dirs, read_bytes, remove_file, write_bytes
from flint.render.mojo_host_bindings import (
    generate_mojo_host_bindings,
    generate_ts_host_bindings,
    write_host_binding_files,
)
from flint.render.mojo_shader_ast import build_source_map, map_wgsl_line_to_mojo
from flint.render.mojo_shader_bundle import (
    compile_wgsl_body_to_spirv,
    verify_wgsl_spirv_cross_target_parity,
    write_shader_bundle_files,
    write_spirv_binary_file,
)
from flint.render.mojo_shader_linker import (
    compile_shader_bundle_incremental,
    link_mojo_shader_modules,
    watch_shader_directory_inotify,
)
from flint.render.mojo_ssa_ir import (
    SsaFunction,
    analyze_cfg_uniformity,
    analyze_wgsl_with_ssa_ir,
    inline_multi_stmt_wgsl_helpers,
    run_ssa_cfg_dce,
    run_ssa_gvn,
)
from flint.render.mojo_to_wgsl import (
    compile_mojo_shader_to_wgsl,
    sample_mojo_compute_particle_shader,
    sample_mojo_pbr_raymarch_shader,
    sample_mojo_texture_pbr_shader,
    sample_mojo_workgroup_reduce_shader,
)
from flint.render.mojo_vulkan_exec import (
    run_vulkan_compute_spv_and_verify,
    run_vulkan_graphics_spv_and_verify,
    verify_spirv_module_on_vulkan,
)
from flint.render.spirv_validate import validate_spirv_module


def test_1_mojo_pbr_raymarch_o0_vs_o3() raises:
    var src = sample_mojo_pbr_raymarch_shader()
    var r0 = compile_mojo_shader_to_wgsl(src, 0)
    var r3 = compile_mojo_shader_to_wgsl(src, 3)

    assert_true(r0.ok)
    assert_true(r3.ok)
    assert_equal(len(r3.errors), 0)
    assert_equal(r3.structs_emitted, 2)
    assert_equal(r3.uniforms_emitted, 1)
    assert_equal(r3.primary_uniform_bytes, 16)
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
"""struct GainParams:
    gain: Float32
    pad0: Float32
    pad1: Float32
    pad2: Float32

@uniform(0, 0)
var u: GainParams

def sq_add(a: Float32, b: Float32) -> Float32:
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
    if length(v) < abs(rad):
        acc += 1.0
    if length(v) < 0.5:
        acc += 2.0
    if length(v) < u.gain:
        acc += 2.5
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

    # Algebraic rewrites (with post-strength constant folding, sound nonneg length(), & single-atom paren cleanup)
    assert_true("(x * x * x)" in r3.wgsl)
    assert_true("((x * x) * (x * x))" in r3.wgsl)
    assert_true("sqrt(x)" in r3.wgsl)
    assert_true("inverseSqrt(x + 0.1)" in r3.wgsl)
    assert_true("dot(v, v) < (abs(rad) * abs(rad))" in r3.wgsl)
    assert_true("dot(v, v) < 0.25" in r3.wgsl)
    assert_true("length(v) < u.gain" in r3.wgsl)  # signed runtime uniform MUST NOT be unsafely squared!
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
    assert_equal(rf.primary_uniform_bytes, 112)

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
    assert_equal(rc.primary_uniform_bytes, 16)  # default when no @uniform struct bindings exist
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
    assert_equal(res.primary_uniform_bytes, 96)  # largest @uniform struct (TrappedUniform = 96B)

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


def test_9_post_strength_folding_clean_loops_and_fma() raises:
    var src = String(
"""struct Params:
    n_iters: Int32
    scale: Float32
    pad0: Float32
    pad1: Float32

@uniform(0, 0)
var prm: Params

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var pos = Vec3(uv.x, uv.y, 0.5)
    var inv_r = 1.0 / (uv.x + 1.0)
    var sq = pow(inv_r, 2.0)
    var tau = (2.0 * 3.14159)
    var acc = uv.x / 16.0 + uv.y / 32.0 + sq + tau
    if length(pos) > 1.35:
        acc += 1.0
    for i in range(48):
        acc += Float32(i) * 0.01
    for j in range(-1, 2):
        acc += Float32(j) * 0.1
    for k in range(prm.n_iters):
        acc += Float32(k) * 0.001
    var s_fma = 0.25 + 0.75 * uv.x
    var prec_guard = 0.25 + 0.75 * uv.x * uv.y
    var sub_guard = uv.y - 0.25 + 0.75 * uv.x
    var v_tint = Vec3(0.2, 0.4, 0.6) * (0.1 + 0.9 * prm.scale)
    var v_no_fma = v_tint * 0.5 + Vec3(0.5, 0.5, 0.5)
    return Vec4(acc + s_fma + prec_guard + sub_guard, v_no_fma.x, v_no_fma.y, 1.0)
"""
    )
    var r = compile_mojo_shader_to_wgsl(src, 3)
    assert_true(r.ok)
    assert_equal(len(r.errors), 0)

    # 1. Post-strength constant folding, / 16.0 & / 32.0, single-atom paren cleanup
    assert_true("dot(pos, pos) > 1.8225" in r.wgsl)
    assert_true("uv.x * 0.0625 + uv.y * 0.03125" in r.wgsl)
    assert_true("(inv_r * inv_r)" in r.wgsl)
    assert_true(not ("((inv_r) * (inv_r))" in r.wgsl))
    assert_true("= 6.28318;" in r.wgsl)

    # 2. Clean WGSL for-loop integer literal bounds
    assert_true("for (var i: i32 = 0i; i < 48i; i++)" in r.wgsl)
    assert_true("for (var j: i32 = -1i; j < 2i; j++)" in r.wgsl)
    assert_true("for (var k: i32 = 0i; k < i32(prm.n_iters); k++)" in r.wgsl)
    assert_true(not ("i32(0i)" in r.wgsl))
    assert_true(not ("i32(48)" in r.wgsl))
    assert_true(not ("i32(-1)" in r.wgsl))
    assert_true(not ("i32(2)" in r.wgsl))

    # 3. Type-safe scalar fma() fusion + precedence & sign guards
    assert_true("fma(0.75, uv.x, 0.25)" in r.wgsl)
    assert_true("fma(0.9, prm.scale, 0.1)" in r.wgsl)
    assert_true("0.25 + 0.75 * uv.x * uv.y" in r.wgsl)  # followed by `*`, must NOT fuse
    assert_true("uv.y - 0.25 + 0.75 * uv.x" in r.wgsl)  # preceded by `-`, must NOT fuse
    assert_equal(r.fma_fused, 2)

    # 4. Preset 01 PBR Raymarcher -O0 vs -O3 verification
    var p0 = compile_mojo_shader_to_wgsl(sample_mojo_pbr_raymarch_shader(), 0)
    var p3 = compile_mojo_shader_to_wgsl(sample_mojo_pbr_raymarch_shader(), 3)
    assert_true(p0.ok)
    assert_true(p3.ok)
    assert_equal(len(p3.errors), 0)
    assert_equal(p0.fma_fused, 0)
    assert_true(not ("fma(" in p0.wgsl))
    assert_true("for (var i: i32 = 0i; i < 48i; i++)" in p3.wgsl)
    assert_true(not ("i32(0i)" in p3.wgsl))
    assert_true(not ("i32(48)" in p3.wgsl))
    assert_true(p3.fma_fused >= 2)
    assert_true("fma(0.25, inv_len, 0.85)" in p3.wgsl)
    assert_true("fma(0.5, n.y, 0.5)" in p3.wgsl)
    assert_true("fma(0.92, diff, 0.18)" in p3.wgsl)
    print(
        "[PASS] Test 9 Post-Strength Folding + Clean Loops + FMA Fusion | custom_fma=", r.fma_fused,
        "preset01_fma=", p3.fma_fused,
        "preset01_alu=", p0.est_alu_unopt, "->", p3.est_alu_opt,
        "(saved", p3.est_alu_savings_pct, "%)",
    )


def test_10_dead_consts_identities_and_auto_pack() raises:
    # 1. Preset 01 `-O0` vs `-O3`: dead `const ENABLE_DEBUG_HEATMAP` eliminated in `-O3`, preserved in `-O0`
    var p0 = compile_mojo_shader_to_wgsl(sample_mojo_pbr_raymarch_shader(), 0)
    var p3 = compile_mojo_shader_to_wgsl(sample_mojo_pbr_raymarch_shader(), 3)
    assert_true(p0.ok)
    assert_true(p3.ok)
    assert_equal(len(p3.errors), 0)
    assert_equal(p0.dead_consts_pruned, 0)
    assert_true("const ENABLE_DEBUG_HEATMAP" in p0.wgsl)
    assert_true(p3.dead_consts_pruned >= 1)
    assert_true(not ("const ENABLE_DEBUG_HEATMAP" in p3.wgsl))
    assert_true(not ('"auto_pack"' in p3.bind_group_json))  # Clean 16-byte Uniforms has zero padding!

    # 2. Custom shader: dead consts (pruned) + live const (kept) + identity simplifications + guards + auto_pack JSON
    var src = String(
"""comptime ENABLE_DEBUG_HEATMAP: Bool = False
comptime STEPS: Int = 48
comptime LIVE_TINT = Vec3(0.25, 0.5, 0.75)

struct TrappedUniform:
    scale: Float32
    pos: Vec3
    uv: Vec2
    m3: Mat3

struct TrappedPair:
    scale: Float32
    pos: Vec3

struct CleanPacked:
    pos: Vec3
    scale: Float32

@uniform(0, 0)
var trapped: TrappedUniform

@uniform(0, 1)
var pair_u: TrappedPair

@uniform(0, 2)
var clean_u: CleanPacked

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var x = uv.x + clean_u.scale
    var y = uv.y + pair_u.scale
    var p1 = pow(x, 1.0)
    var p0 = pow(x, 0.0)
    var m_r = x * 1.0
    var m_l = 1.0 * x
    var a0 = x + 0.0
    var s0 = x - 0.0
    var g_dec = 0.1 * x
    var g_num = 21.0 * x
    var g_add = x + 0.05
    var g_prec = x + 0.0 * y
    var g_div = y / 1.0 * x
    var acc: Float32 = 0.0
    for i in range(STEPS):
        acc += Float32(i) * 0.01
    if ENABLE_DEBUG_HEATMAP:
        acc = 99.0
    var col = LIVE_TINT + trapped.m3 * (trapped.pos * trapped.scale + pair_u.pos + clean_u.pos)
    var sum_v = p1 + p0 + m_r + m_l + a0 + s0 + g_dec + g_num + g_add + g_prec + g_div + acc + trapped.uv.x
    return Vec4(col.x + sum_v, col.y, col.z, 1.0)
"""
    )
    var r = compile_mojo_shader_to_wgsl(src, 3)
    assert_true(r.ok)
    assert_equal(len(r.errors), 0)

    # Pass 8: Dead consts pruned, live const preserved
    assert_equal(r.dead_consts_pruned, 2)
    assert_true(not ("const ENABLE_DEBUG_HEATMAP" in r.wgsl))
    assert_true(not ("const STEPS" in r.wgsl))
    assert_true("const LIVE_TINT =" in r.wgsl)

    # Identity simplifications fired cleanly
    assert_true("let p1 = x;" in r.wgsl)
    assert_true("let p0 = 1.0;" in r.wgsl)
    assert_true("let m_r = x;" in r.wgsl)
    assert_true("let m_l = x;" in r.wgsl)
    assert_true("let a0 = x;" in r.wgsl)
    assert_true("let s0 = x;" in r.wgsl)
    assert_true(not ("pow(" in r.wgsl))

    # Boundary & precedence guards preserved unsafe expressions intact
    assert_true("let g_dec = 0.1 * x;" in r.wgsl)
    assert_true("let g_num = 21.0 * x;" in r.wgsl)
    assert_true("let g_add = x + 0.05;" in r.wgsl)
    assert_true("let g_prec = x + 0.0 * y;" in r.wgsl)
    assert_true("let g_div = y / 1.0 * x;" in r.wgsl)

    # std140 auto_pack JSON suggestions on padded @uniform structs
    var js = r.bind_group_json
    assert_true(
        '"auto_pack": {"packed_size_bytes": 80, "bytes_saved": 16, "suggested_order": ["m3", "pos", "scale", "uv"]}'
        in js
    )
    assert_true(
        '"auto_pack": {"packed_size_bytes": 16, "bytes_saved": 16, "suggested_order": ["pos", "scale"]}'
        in js
    )
    # CleanPacked (`pos: Vec3; scale: Float32`) has 0 padding and no auto_pack entry
    assert_true('"name": "clean_u", "space": "uniform", "type": "CleanPacked", "struct_size_bytes": 16, "fields": [{"name": "pos", "type": "vec3<f32>", "offset": 0, "size": 12, "align": 16}, {"name": "scale", "type": "f32", "offset": 12, "size": 4, "align": 4}]}' in js)
    print(
        "[PASS] Test 10 Dead Const Elim + Identity Opts + std140 Auto-Pack | preset01_dead_consts=",
        p3.dead_consts_pruned,
        "custom_dead_consts=", r.dead_consts_pruned,
        "strength_opts=", r.strength_reductions,
        "trapped_saved=16B pair_saved=16B",
    )


def test_11_uniform_bytes_propagation_and_spirv_emit() raises:
    var src = String(
"""struct CameraParams:
    exposure: Float32
    sun_dir: Vec3
    tint_rg: Vec2
    bias: Float32

@uniform(0, 0)
var cam: CameraParams

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var n = normalize(Vec3(uv.x, uv.y, 1.0))
    var l = max(dot(n, normalize(cam.sun_dir)), 0.0) * cam.exposure + cam.bias
    return Vec4(l * cam.tint_rg.x, l * cam.tint_rg.y, l, 1.0)
"""
    )
    var r = compile_mojo_shader_to_wgsl(src, 3)
    assert_true(r.ok)
    assert_equal(len(r.errors), 0)
    assert_equal(r.primary_uniform_bytes, 48)
    assert_true(len(r.layout_warnings) >= 2)
    assert_true('"bytes_saved": 16' in r.bind_group_json)

    var p = verify_wgsl_spirv_cross_target_parity(
        r.entry_points, r.uniforms_emitted, r.ok, r.primary_uniform_bytes
    )
    assert_true(p.spirv_valid)
    assert_true(p.parity_ok)
    assert_equal(p.spirv_uniform_bytes, 48)
    assert_true(len(p.primary_spirv_words) >= 5)

    var spv_path = String("/tmp/flint_test11_48b.spv")
    assert_true(write_spirv_binary_file(spv_path, p.primary_spirv_words))
    var spv_raw = read_bytes(spv_path)
    assert_equal(len(spv_raw), 4 * len(p.primary_spirv_words))
    assert_equal(spv_raw[0], UInt8(0x03))
    assert_equal(spv_raw[1], UInt8(0x02))
    assert_equal(spv_raw[2], UInt8(0x23))
    assert_equal(spv_raw[3], UInt8(0x07))
    print(
        "[PASS] Test 11 Uniform Bytes Propagation + SPIR-V Binary Emit | primary_uniform_bytes=",
        r.primary_uniform_bytes,
        "layout_warnings=", len(r.layout_warnings),
        "spirv_uniform_bytes=", p.spirv_uniform_bytes,
        "spv_words=", len(p.primary_spirv_words),
        "spv_bytes=", len(spv_raw),
    )


def test_12_fast_math_comptime_branches_dead_stores_and_texture_pbr() raises:
    # Part A: Fast-math hardware rewrites, comptime numeric comparison branch folding & dead-store cleanup
    var src = String(
"""comptime QUALITY: Int = 2
comptime THRESH: Float32 = 0.75

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var x = uv.x
    var y = uv.y
    var k = 3.5
    var r2 = x * x + y * y + 0.25
    var sat_v = clamp(x * 1.5 - 0.2, 0.0, 1.0)
    var kept_clamp = clamp(y, 0.1, 0.9)
    var exp_v = pow(2.0, x * 4.0)
    var inv_gen = k / sqrt(r2)
    var inv_unit = 1.0 / sqrt(r2)
    var div_guard = x / k / sqrt(r2)
    var mix0 = mix(x, y, 0.0)
    var mix1 = mix(x, y, 1.0)
    var mix_half = mix(x, y, 0.5)
    var branch_acc: Float32 = 0.0
    if QUALITY >= 2:
        branch_acc += 10.0
    if QUALITY < 2:
        branch_acc += 999.0
    if QUALITY == 2:
        branch_acc += 1.0
    else:
        branch_acc += 888.0
    if QUALITY != 2:
        branch_acc += 777.0
    elif THRESH > 0.5:
        branch_acc += 2.0
    var w: Float32 = 0.0
    if x > 0.5:
        w = 0.25
    w = x * 11.0
    w = y * 7.0
    var g: Float32 = 0.0
    if x > 0.5:
        g = 0.5
    g = x * 3.0
    g = g + y
    var total = sat_v + kept_clamp + exp_v + inv_gen + inv_unit + div_guard + mix0 + mix1 + mix_half + branch_acc + w + g
    return Vec4(total, sat_v, exp_v, 1.0)
"""
    )
    var r2 = compile_mojo_shader_to_wgsl(src, 2)
    var r3 = compile_mojo_shader_to_wgsl(src, 3)
    assert_true(r2.ok)
    assert_true(r3.ok)
    assert_equal(len(r2.errors), 0)
    assert_equal(len(r3.errors), 0)

    # -O2 folds comptime numeric branches, keeps -O3 fast-math off
    assert_equal(r2.saturate_opts, 0)
    assert_true(r2.dead_branches_pruned >= 3)
    assert_true(not ("999.0" in r2.wgsl))
    assert_true(not ("888.0" in r2.wgsl))
    assert_true(not ("777.0" in r2.wgsl))
    assert_true("branch_acc += 10.0;" in r2.wgsl)

    # -O3 Hardware fast-math rewrites
    assert_equal(r3.saturate_opts, 1)
    assert_true("saturate(x * 1.5 - 0.2)" in r3.wgsl)
    assert_true("clamp(y, 0.1, 0.9)" in r3.wgsl)
    assert_true("exp2(x * 4.0)" in r3.wgsl)
    assert_true("(k * inverseSqrt(r2))" in r3.wgsl)
    assert_true("let inv_unit = inverseSqrt(r2);" in r3.wgsl)
    assert_true("x / k / sqrt(r2)" in r3.wgsl)  # left-associative division safety guard
    assert_true("let mix0 = x;" in r3.wgsl)
    assert_true("let mix1 = y;" in r3.wgsl)
    assert_true("mix(x, y, 0.5)" in r3.wgsl)

    # -O3 comptime numeric branch folding (active branches unwrapped without `if`, dead branches pruned)
    assert_true("branch_acc += 10.0;" in r3.wgsl)
    assert_true("branch_acc += 1.0;" in r3.wgsl)
    assert_true("branch_acc += 2.0;" in r3.wgsl)
    assert_true(not ("999.0" in r3.wgsl))
    assert_true(not ("888.0" in r3.wgsl))
    assert_true(not ("777.0" in r3.wgsl))
    assert_true(not ("if (QUALITY" in r3.wgsl))
    assert_true(not ("if (THRESH" in r3.wgsl))
    assert_true(r3.dead_branches_pruned >= 4)  # 3 dead comptime branches + 1 dead store overwrite!

    # -O3 Trivial same-block dead-store-before-overwrite elimination + self-use guard
    assert_true(not ("w = x * 11.0;" in r3.wgsl))
    assert_true("w = y * 7.0;" in r3.wgsl)
    assert_true("g = x * 3.0;" in r3.wgsl)
    assert_true("g = g + y;" in r3.wgsl)

    # Part B: Built-in `sample_mojo_texture_pbr_shader()` (Round 5)
    var tex_src = sample_mojo_texture_pbr_shader()
    var t0 = compile_mojo_shader_to_wgsl(tex_src, 0)
    var t3 = compile_mojo_shader_to_wgsl(tex_src, 3)
    assert_true(t0.ok)
    assert_true(t3.ok)
    assert_equal(len(t3.errors), 0)
    assert_true(t3.uniforms_emitted >= 3)  # @uniform + @texture + @sampler bindings
    assert_equal(t3.uniforms_emitted, 3)
    assert_equal(len(t3.entry_points), 2)
    assert_equal(len(t3.layout_warnings), 0)
    assert_true("saturate(" in t3.wgsl)
    assert_true("exp2(" in t3.wgsl)
    assert_true("textureSample(" in t3.wgsl)
    assert_true(t3.saturate_opts >= 4)
    assert_true(t3.dead_branches_pruned >= 1)
    assert_true(not ("if (QUALITY" in t3.wgsl))
    assert_true(not ("albedo * 0.5" in t3.wgsl))
    assert_true(not ("const QUALITY" in t3.wgsl))
    assert_true(t3.est_alu_opt < t0.est_alu_unopt)

    var tp = verify_wgsl_spirv_cross_target_parity(
        t3.entry_points, t3.uniforms_emitted, t3.ok, t3.primary_uniform_bytes
    )
    assert_true(tp.spirv_valid)
    assert_true(tp.parity_ok)

    print(
        "[PASS] Test 12 Fast-Math + Comptime Numeric Branches + Dead-Store DCE + Texture2D PBR | sat=",
        r3.saturate_opts,
        "tex_sat=", t3.saturate_opts,
        "tex_bindings=", t3.uniforms_emitted,
        "tex_pruned=", t3.dead_branches_pruned,
        "tex_alu=", t0.est_alu_unopt, "->", t3.est_alu_opt,
        "(saved", t3.est_alu_savings_pct, "%)",
    )


def test_13_workgroup_reduce_and_gpu_occupancy_profile() raises:
    # 1. Built-in `@workgroup` parallel tree reduction compute kernel (Round 6)
    var r = compile_mojo_shader_to_wgsl(sample_mojo_workgroup_reduce_shader(), 3)
    assert_true(r.ok)
    assert_equal(len(r.errors), 0)
    assert_equal(len(r.layout_warnings), 0)
    assert_equal(r.storage_emitted, 2)
    assert_equal(r.uniforms_emitted, 3)  # 1 @uniform + 2 @storage bind-group bindings
    assert_equal(r.primary_uniform_bytes, 16)
    assert_true("@group(0) @binding(1) var<storage, read> input_data: array<f32>;" in r.wgsl)
    assert_true("@group(0) @binding(2) var<storage, read_write> partial_sums: array<f32>;" in r.wgsl)
    assert_true("var<workgroup> tile: array<f32, 64>;" in r.wgsl)
    assert_true("workgroupBarrier();" in r.wgsl)
    assert_true("@compute @workgroup_size(64, 1, 1)" in r.wgsl)
    assert_true("fn cs_reduce(" in r.wgsl)
    assert_equal(r.workgroup_bytes, 256)
    assert_true(r.uses_workgroup_mem)
    assert_true(not r.uses_texture_sampler)
    assert_true(r.est_vgprs >= 4)
    assert_true(r.est_occupancy_pct > 0.0)
    assert_true(r.est_occupancy_pct <= 100.0)

    # Verify SPIR-V cross-target parity on 3-binding compute reduction kernel
    var rp = verify_wgsl_spirv_cross_target_parity(
        r.entry_points, r.uniforms_emitted, r.ok, r.primary_uniform_bytes
    )
    assert_true(rp.spirv_valid)
    assert_true(rp.parity_ok)

    # 2. Heavy shared-memory kernel checks exact SMEM-limited occupancy calculation
    var heavy_smem = String(
"""@storage(0, 0, read_write)
var out_buf: Array[Float32]

@workgroup
var big_tile: Array[Vec4, 1024]

@compute(64, 1, 1)
def cs_heavy(lid: UVec3 @builtin(local_invocation_id)):
    big_tile[lid.x] = Vec4(1.0, 2.0, 3.0, 4.0)
    workgroup_barrier()
    out_buf[lid.x] = big_tile[lid.x].x
"""
    )
    var rh = compile_mojo_shader_to_wgsl(heavy_smem, 3)
    assert_true(rh.ok)
    assert_equal(rh.workgroup_bytes, 16384)  # 1024 * 16B
    assert_true(rh.uses_workgroup_mem)
    assert_true(rh.est_occupancy_pct > 12.0 and rh.est_occupancy_pct < 13.0)  # 2/16 = 12.5%

    # 3. Built-in textured PBR shader feature flags (Round 7)
    var t3 = compile_mojo_shader_to_wgsl(sample_mojo_texture_pbr_shader(), 3)
    assert_true(t3.ok)
    assert_true(t3.uses_texture_sampler)
    assert_true(not t3.uses_workgroup_mem)
    assert_equal(t3.workgroup_bytes, 0)
    assert_true(t3.est_vgprs >= 4)
    assert_true(t3.est_occupancy_pct > 0.0 and t3.est_occupancy_pct <= 100.0)

    # 4. Preset 01 `-O0` vs `-O3`: `-O3` has lower-or-equal VGPR pressure and cleaner occupancy
    var p0 = compile_mojo_shader_to_wgsl(sample_mojo_pbr_raymarch_shader(), 0)
    var p3 = compile_mojo_shader_to_wgsl(sample_mojo_pbr_raymarch_shader(), 3)
    assert_true(p0.ok)
    assert_true(p3.ok)
    assert_true(p3.est_vgprs <= p0.est_vgprs)
    assert_true(p3.est_occupancy_pct >= p0.est_occupancy_pct)
    assert_true(not p3.uses_texture_sampler)
    assert_true(not p3.uses_workgroup_mem)
    assert_equal(p3.workgroup_bytes, 0)

    print(
        "[PASS] Test 13 Workgroup Reduce + GPU Occupancy Profile | reduce: vgprs=",
        r.est_vgprs, "smem=", r.workgroup_bytes, "B occ=", r.est_occupancy_pct, "% bindings=", r.uniforms_emitted,
        "| heavy_smem:", rh.workgroup_bytes, "B occ=", rh.est_occupancy_pct, "%",
        "| tex_pbr: vgprs=", t3.est_vgprs, "occ=", t3.est_occupancy_pct, "% tex_samp=", t3.uses_texture_sampler,
        "| preset01 -O0->-O3: vgprs=", p0.est_vgprs, "->", p3.est_vgprs,
        "occ=", p0.est_occupancy_pct, "%->", p3.est_occupancy_pct, "%",
    )


def test_14_nested_loops_shadowing_and_ssa_safety() raises:
    var src = String(
"""struct LoopUniforms:
    time: Float32
    scale: Float32
    pad0: Float32
    pad1: Float32

@uniform(0, 0)
var u: LoopUniforms

@storage(0, 1, read_write)
var counters: Array[AtomicU32]

@storage(0, 2, read_write)
var out_buf: Array[Float32]

@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id)):
    var acc: Float32 = 0.0
    var outer_acc: Float32 = 1.0
    for i in range(4):
        var inv_wave = sin(u.time) * u.scale
        var outer_step = Float32(i) * inv_wave
        for j in range(4):
            var inner_dep = cos(Float32(j) + outer_step) * u.scale
            var local_acc: Float32 = inner_dep + 0.5
            local_acc += Float32(i) * 0.25
            acc += local_acc
        if i > 1:
            var acc: Float32 = outer_step * 2.0
            outer_acc += acc
        outer_acc += outer_step
    var prev = atomic_add(&counters[0u], 1u)
    out_buf[gid.x] = acc + outer_acc + Float32(prev)
"""
    )
    var r = compile_mojo_shader_to_wgsl(src, 3)
    assert_true(r.ok)
    assert_equal(len(r.errors), 0)

    # Outer loop invariant must hoist before outer `for` loop
    assert_true(r.licm_hoisted >= 1)
    assert_true("[Flint -O3 LICM hoisted]" in r.wgsl)
    var pos_outer_for = r.wgsl.find("for (var i: i32 = 0i; i < 4i; i++)").or_else(-1)
    var pos_inner_for = r.wgsl.find("for (var j: i32 = 0i; j < 4i; j++)").or_else(-1)
    var pos_inv_wave = r.wgsl.find("inv_wave").or_else(-1)
    var pos_inner_dep = r.wgsl.find("inner_dep").or_else(-1)
    assert_true(pos_outer_for >= 0)
    assert_true(pos_inner_for > pos_outer_for)
    assert_true(pos_inv_wave >= 0 and pos_inv_wave < pos_outer_for)

    # Inner loop-dependent var MUST remain inside the inner loop (never illegally hoisted!)
    assert_true(pos_inner_dep > pos_inner_for)
    assert_true("inner_dep = cos(" in r.wgsl)

    # Mutated/shadowed accumulators MUST remain `var` (never falsely promoted to `let`)
    assert_true("var acc: f32 = 0.0;" in r.wgsl)
    assert_true("var outer_acc: f32 = 1.0;" in r.wgsl)
    assert_true("var local_acc: f32 =" in r.wgsl)
    assert_true(not ("let acc" in r.wgsl))
    assert_true(not ("let outer_acc" in r.wgsl))
    assert_true(not ("let local_acc" in r.wgsl))

    # Pointer-taken atomic stays valid WGSL
    assert_true("atomicAdd(&counters[0u], 1u)" in r.wgsl)
    assert_true("var<storage, read_write> counters: array<atomic<u32>>;" in r.wgsl)
    print(
        "[PASS] Test 14 Nested Loops + Shadowing + SSA Safety | licm=", r.licm_hoisted,
        "outer_for=", pos_outer_for, "inner_for=", pos_inner_for,
        "inner_dep=", pos_inner_dep,
    )


def test_15_full_4_preset_cross_target_wgsl_spirv_matrix() raises:
    var names = List[String]()
    names.append("raymarch")
    names.append("compute")
    names.append("texture_pbr")
    names.append("workgroup_reduce")

    var srcs = List[String]()
    srcs.append(sample_mojo_pbr_raymarch_shader())
    srcs.append(sample_mojo_compute_particle_shader())
    srcs.append(sample_mojo_texture_pbr_shader())
    srcs.append(sample_mojo_workgroup_reduce_shader())

    var spv_path = String("/tmp/flint_test15.spv")
    var total_spv_words = 0

    for i in range(4):
        var name = names[i]
        var src = srcs[i]
        var r0 = compile_mojo_shader_to_wgsl(src, 0)
        var r3 = compile_mojo_shader_to_wgsl(src, 3)

        assert_true(r0.ok)
        assert_true(r3.ok)
        assert_equal(len(r3.errors), 0)
        assert_true(r3.est_alu_opt <= r0.est_alu_opt)
        assert_true(r3.est_alu_opt <= r0.est_alu_unopt)

        var p = verify_wgsl_spirv_cross_target_parity(
            r3.entry_points,
            r3.uniforms_emitted,
            r3.ok,
            r3.primary_uniform_bytes,
            r3.uses_texture_sampler,
            r3.uses_workgroup_mem,
        )
        assert_true(p.spirv_ok)
        assert_true(p.spirv_valid)
        assert_true(p.parity_ok)
        assert_true(len(p.primary_spirv_words) >= 5)
        total_spv_words += p.spirv_words

        # Write & readback `.spv` binary verifying exact little-endian SPIR-V magic (0x07230203)
        assert_true(write_spirv_binary_file(spv_path, p.primary_spirv_words))
        var spv_raw = read_bytes(spv_path)
        assert_equal(len(spv_raw), 4 * len(p.primary_spirv_words))
        assert_equal(spv_raw[0], UInt8(0x03))
        assert_equal(spv_raw[1], UInt8(0x02))
        assert_equal(spv_raw[2], UInt8(0x23))
        assert_equal(spv_raw[3], UInt8(0x07))

        if name == "texture_pbr":
            assert_true(r3.uses_texture_sampler)
            assert_true(p.spirv_has_image_sampler)
            assert_true(not p.spirv_has_workgroup_mem)
        elif name == "workgroup_reduce":
            assert_true(r3.uses_workgroup_mem)
            assert_true(p.spirv_has_workgroup_mem)
            assert_true(not p.spirv_has_image_sampler)
        else:
            assert_true(not p.spirv_has_image_sampler)
            assert_true(not p.spirv_has_workgroup_mem)

    print(
        "[PASS] Test 15 Full 4-Preset Cross-Target WGSL+SPIR-V Matrix | presets=4 total_spv_words=",
        total_spv_words,
        "tex_pbr_img_samp=True wg_reduce_smem=True spv_magic=0x07230203",
    )


def test_16_negative_safety_corpus_and_edge_resilience() raises:
    # (a1) Heap List[ rejected
    var bad_list = String(
"""@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var vals = List[Float32]()
    return Vec4(uv.x, uv.y, 0.0, 1.0)
"""
    )
    var r_list = compile_mojo_shader_to_wgsl(bad_list, 3)
    assert_true(not r_list.ok)
    assert_true(len(r_list.errors) >= 1)
    assert_true("host heap container" in r_list.errors[0])

    # (a2) Heap Dict[ rejected
    var bad_dict = String(
"""@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var table = Dict[Int, Float32]()
    return Vec4(uv.x, uv.y, 0.0, 1.0)
"""
    )
    var r_dict = compile_mojo_shader_to_wgsl(bad_dict, 3)
    assert_true(not r_dict.ok)
    assert_true(len(r_dict.errors) >= 1)
    assert_true("host heap container" in r_dict.errors[0])

    # (b) UnsafePointer rejected
    var bad_ptr = String(
"""@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id)):
    var p = UnsafePointer[Float32]()
"""
    )
    var r_ptr = compile_mojo_shader_to_wgsl(bad_ptr, 3)
    assert_true(not r_ptr.ok)
    assert_true(len(r_ptr.errors) >= 1)
    assert_true("raw pointer" in r_ptr.errors[0])

    # (c) Direct recursion rejected
    var bad_rec = String(
"""def fib_gpu(n: Float32) -> Float32:
    if n <= 1.0:
        return 1.0
    return fib_gpu(n - 1.0) + 1.0

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var v = fib_gpu(uv.x)
    return Vec4(v, v, v, 1.0)
"""
    )
    var r_rec = compile_mojo_shader_to_wgsl(bad_rec, 3)
    assert_true(not r_rec.ok)
    var saw_rec = False
    for ei in range(len(r_rec.errors)):
        if "recursion" in r_rec.errors[ei]:
            saw_rec = True
            break
    assert_true(saw_rec)

    # (d) Non-uniform workgroup_barrier() inside non-uniform branch rejected
    var bad_barrier = String(
"""@storage(0, 0, read_write)
var data: Array[Float32]

@workgroup
var shared_buf: Array[Float32, 64]

@compute(64, 1, 1)
def cs_main(
    gid: UVec3 @builtin(global_invocation_id),
    lid: UVec3 @builtin(local_invocation_id),
):
    shared_buf[lid.x] = data[gid.x]
    if lid.x < 32u:
        workgroup_barrier()
    data[gid.x] = shared_buf[lid.x]
"""
    )
    var r_bar = compile_mojo_shader_to_wgsl(bad_barrier, 3)
    assert_true(not r_bar.ok)
    var saw_unif = False
    for ei in range(len(r_bar.errors)):
        if "uniformity" in r_bar.errors[ei]:
            saw_unif = True
            break
    assert_true(saw_unif)

    # (e) Empty & comment-only source handled gracefully without crashing
    var r_empty = compile_mojo_shader_to_wgsl(String(""), 3)
    assert_true(not r_empty.ok)
    assert_equal(len(r_empty.entry_points), 0)

    var comment_only = String("# Flint GPU shader placeholder\n# No entry points declared\n   \n")
    var r_comment = compile_mojo_shader_to_wgsl(comment_only, 3)
    assert_true(not r_comment.ok)
    assert_equal(len(r_comment.entry_points), 0)

    print(
        "[PASS] Test 16 Negative Safety Corpus + Edge Resilience | list=blocked dict=blocked ptr=blocked rec=blocked barrier=blocked empty+comment=graceful"
    )


def test_17_full_body_spirv_1_5_all_4_presets() raises:
    var names = List[String]()
    names.append("raymarch")
    names.append("compute")
    names.append("texture_pbr")
    names.append("workgroup_reduce")

    var srcs = List[String]()
    srcs.append(sample_mojo_pbr_raymarch_shader())
    srcs.append(sample_mojo_compute_particle_shader())
    srcs.append(sample_mojo_texture_pbr_shader())
    srcs.append(sample_mojo_workgroup_reduce_shader())

    var total_body_ops = 0
    var total_glsl_ops = 0
    var total_cfg_blocks = 0

    for i in range(4):
        var name = names[i]
        var r = compile_mojo_shader_to_wgsl(srcs[i], 3)
        assert_true(r.ok)
        assert_equal(len(r.errors), 0)

        var p = verify_wgsl_spirv_cross_target_parity(
            r.entry_points,
            r.uniforms_emitted,
            r.ok,
            r.primary_uniform_bytes,
            r.uses_texture_sampler,
            r.uses_workgroup_mem,
            r.wgsl,
        )
        assert_true(p.spirv_ok)
        assert_true(p.spirv_valid)
        assert_true(p.parity_ok)
        assert_true(p.spirv_full_body)
        assert_equal(p.spirv_error.byte_length(), 0)
        assert_true(p.spirv_body_ops >= 50)
        assert_true(len(p.primary_spirv_words) >= 5)
        assert_equal(p.primary_spirv_words[0], UInt32(0x07230203))

        if name == "raymarch":
            assert_true(p.spirv_glsl_ext_ops >= 40)
            assert_true(p.spirv_cfg_blocks >= 10)
        elif name == "workgroup_reduce":
            assert_true(p.spirv_cfg_blocks >= 10)
            assert_true(p.spirv_has_workgroup_mem)
        elif name == "texture_pbr":
            assert_true(p.spirv_has_image_sampler)

        total_body_ops += p.spirv_body_ops
        total_glsl_ops += p.spirv_glsl_ext_ops
        total_cfg_blocks += p.spirv_cfg_blocks

    print(
        "[PASS] Test 17 Full-Body SPIR-V 1.5 All 4 Presets | full_body=True total_body_ops=",
        total_body_ops,
        "total_glsl_ops=", total_glsl_ops,
        "total_cfg_blocks=", total_cfg_blocks,
        "validation_errors=0",
    )


def test_18_typed_ast_methods_generics_nested_structs_and_source_map() raises:
    var src = String(
"""struct LightData:
    dir: Vec3
    intensity: Float32

struct SceneUniforms:
    light: LightData
    exposure: Float32
    pad0: Float32
    pad1: Float32
    pad2: Float32

@uniform(0, 0)
var scene: SceneUniforms

struct Material:
    albedo: Vec3
    roughness: Float32

    def shade(self, n: Vec3, l: Vec3) -> Vec3:
        var ndl = max(dot(n, l), 0.0)
        var diff = self.albedo * (0.2 + 0.8 * ndl)
        return diff * (1.0 - self.roughness * 0.25)

def scale_sum[N: Int](x: Float32) -> Float32:
    var acc: Float32 = 0.0
    for i in range(N):
        acc += x * Float32(i + 1) * 0.1
    return acc

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var n = normalize(Vec3(uv.x, uv.y, 1.0))
    var mat = Material(Vec3(0.25, 0.65, 0.92), 0.35)
    var lit = mat.shade(n, normalize(scene.light.dir)) * scene.light.intensity
    var boost = scale_sum[4](uv.x)
    var col = lit * scene.exposure + Vec3(boost, boost * 0.5, 0.0)
    return Vec4(col, 1.0)
"""
    )
    var r = compile_mojo_shader_to_wgsl(src, 3)
    assert_true(r.ok)
    assert_equal(len(r.errors), 0)
    assert_true(r.methods_lowered >= 1)
    assert_true(r.generics_monomorphized >= 1)
    assert_true(r.nested_structs_found >= 1)
    assert_true("fn Material_shade(" in r.wgsl)
    assert_true("Material_shade(mat," in r.wgsl)
    assert_true("fn scale_sum_4(" in r.wgsl)
    assert_true("scale_sum_4(" in r.wgsl)
    assert_true("i < 4i;" in r.wgsl)

    # Verify source_map_json and Mojo <-> WGSL line mapping round-trip
    assert_true('"version": 1' in r.source_map_json)
    assert_true('"mappings": [' in r.source_map_json)
    assert_true('"wgsl_line":' in r.source_map_json)
    assert_true('"mojo_line":' in r.source_map_json)
    var smap = build_source_map(src, r.wgsl)
    assert_true(len(smap) >= 10)
    var fs_wgsl_line = 1
    var wb = r.wgsl.as_bytes()
    var fs_pos = r.wgsl.find("fn fs_main(").or_else(-1)
    assert_true(fs_pos >= 0)
    for k in range(fs_pos):
        if wb[k] == UInt8(10):
            fs_wgsl_line += 1
    var mapped_mojo = map_wgsl_line_to_mojo(smap, fs_wgsl_line)
    assert_true(mapped_mojo > 0)
    print(
        "[PASS] Test 18 Typed AST + Methods + Generics + Nested Structs + SourceMap | methods=",
        r.methods_lowered,
        "generics=", r.generics_monomorphized,
        "nested=", r.nested_structs_found,
        "smap_entries=", len(smap),
        "fs_main_wgsl_line=", fs_wgsl_line, "->mojo_line=", mapped_mojo,
    )


def test_19_typed_host_bindings_ts_and_mojo() raises:
    # Part A: Preset 01 Raymarcher (16 B Uniforms)
    var r1 = compile_mojo_shader_to_wgsl(sample_mojo_pbr_raymarch_shader(), 3)
    assert_true(r1.ok)
    var ts1 = generate_ts_host_bindings(r1.bind_group_json, "RaymarchShader")
    var mj1 = generate_mojo_host_bindings(r1.bind_group_json, "raymarch_shader")
    assert_true("export const UNIFORMS_BYTE_SIZE = 16;" in ts1)
    assert_true("export function writeUniforms(" in ts1)
    assert_true("out[0] = data.time;" in ts1)
    assert_true("out[3] = data.mouse_y;" in ts1)
    assert_true("RAYMARCH_SHADER_BIND_GROUP_LAYOUT_ENTRIES" in ts1)
    assert_true("comptime UNIFORMS_BYTE_SIZE: Int = 16" in mj1)
    assert_true("def pack_uniforms(" in mj1)
    assert_true("_out_buf[0] = time" in mj1)
    assert_true("_out_buf[3] = mouse_y" in mj1)
    assert_true("comptime BINDING_U_GROUP: Int = 0" in mj1)
    assert_true("comptime BINDING_U_SLOT: Int = 0" in mj1)

    # Part B: 48 B CameraParams with exact std140 float offsets 0, 4, 8, 10
    var cam_src = String(
"""struct CameraParams:
    exposure: Float32
    sun_dir: Vec3
    tint_rg: Vec2
    bias: Float32

@uniform(0, 0)
var cam: CameraParams

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var n = normalize(Vec3(uv.x, uv.y, 1.0))
    var l = max(dot(n, normalize(cam.sun_dir)), 0.0) * cam.exposure + cam.bias
    return Vec4(l * cam.tint_rg.x, l * cam.tint_rg.y, l, 1.0)
"""
    )
    var rc = compile_mojo_shader_to_wgsl(cam_src, 3)
    assert_true(rc.ok)
    assert_equal(rc.primary_uniform_bytes, 48)
    var ts_c = generate_ts_host_bindings(rc.bind_group_json, "CameraShader")
    var mj_c = generate_mojo_host_bindings(rc.bind_group_json, "camera_shader")

    assert_true("export const CAMERA_PARAMS_BYTE_SIZE = 48;" in ts_c)
    assert_true("export const CAMERA_PARAMS_FLOAT_COUNT = 12;" in ts_c)
    assert_true("export interface CameraParamsData {" in ts_c)
    assert_true("export function writeCameraParams(" in ts_c)
    assert_true("out[0] = data.exposure;" in ts_c)
    assert_true("out[4] = data.sun_dir[0];" in ts_c)
    assert_true("out[8] = data.tint_rg[0];" in ts_c)
    assert_true("out[10] = data.bias;" in ts_c)

    assert_true("comptime CAMERA_PARAMS_BYTE_SIZE: Int = 48" in mj_c)
    assert_true("comptime CAMERA_PARAMS_FLOAT_COUNT: Int = 12" in mj_c)
    assert_true("def pack_camera_params(" in mj_c)
    assert_true("_out_buf[0] = exposure" in mj_c)
    assert_true("_out_buf[4] = sun_dir[0]" in mj_c)
    assert_true("_out_buf[8] = tint_rg[0]" in mj_c)
    assert_true("_out_buf[10] = bias" in mj_c)

    var ts_path = String("/tmp/flint_test19_cam.ts")
    var mj_path = String("/tmp/flint_test19_cam.mojo")
    var wr = write_host_binding_files(ts_path, mj_path, ts_c, mj_c)
    assert_true(wr[0])
    assert_true(wr[1])
    assert_equal(len(read_bytes(ts_path)), ts_c.byte_length())
    assert_equal(len(read_bytes(mj_path)), mj_c.byte_length())
    print(
        "[PASS] Test 19 Typed Host Bindings (.ts + .mojo) | preset01_ok=True cam48_offsets=0,4,8,10 ts_bytes=",
        ts_c.byte_length(), "mojo_bytes=", mj_c.byte_length(),
    )


def test_20_mesh_3d_subgroups_and_storage_texture() raises:
    # Part A: 3D Indexed Mesh (@location(0..2) + Mat4 + struct Material method)
    var mesh_src = String(
"""struct MeshUniforms:
    mvp: Mat4
    model: Mat4
    cam_pos: Vec3
    time: Float32

@uniform(0, 0)
var u: MeshUniforms

struct VIn:
    pos: Vec3 @location(0)
    normal: Vec3 @location(1)
    uv: Vec2 @location(2)

struct VOut:
    pos: Vec4 @builtin(position)
    world_pos: Vec3 @location(0)
    world_norm: Vec3 @location(1)
    uv: Vec2 @location(2)

struct Material:
    albedo: Vec3
    roughness: Float32
    metallic: Float32
    ao: Float32

    def shade(self, n: Vec3, v: Vec3, l: Vec3) -> Vec3:
        var h = normalize(l + v)
        var ndl = clamp(dot(n, l), 0.0, 1.0)
        var ndh = clamp(dot(n, h), 0.0, 1.0)
        var spec = pow(ndh, 32.0) * (1.0 - self.roughness)
        return self.albedo * (0.15 * self.ao + 0.85 * ndl) + Vec3(1.0, 0.95, 0.9) * spec * (0.2 + 0.8 * self.metallic)

@vertex
def vs_main(inp: VIn) -> VOut:
    var out: VOut
    var wp = u.model * Vec4(inp.pos, 1.0)
    var wn = u.model * Vec4(inp.normal, 0.0)
    out.pos = u.mvp * Vec4(inp.pos, 1.0)
    out.world_pos = wp.xyz
    out.world_norm = normalize(wn.xyz)
    out.uv = inp.uv
    return out

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var n = normalize(inp.world_norm)
    var v = normalize(u.cam_pos - inp.world_pos)
    var mat = Material(Vec3(0.2, 0.65, 0.95), 0.25, 0.8, 0.9)
    var l = normalize(Vec3(0.6, 0.8, 0.7))
    var col = mat.shade(n, v, l)
    return Vec4(col, 1.0)
"""
    )
    var rm = compile_mojo_shader_to_wgsl(mesh_src, 3)
    assert_true(rm.ok)
    assert_equal(len(rm.errors), 0)
    assert_equal(rm.methods_lowered, 1)
    assert_equal(rm.primary_uniform_bytes, 144)  # 64 + 64 + 12 + 4 = 144 B
    assert_true("fn Material_shade(" in rm.wgsl)
    assert_true("@location(0) pos: vec3<f32>," in rm.wgsl)
    assert_true("@location(1) normal: vec3<f32>," in rm.wgsl)
    assert_true("@location(2) uv: vec2<f32>," in rm.wgsl)
    assert_true("mvp: mat4x4<f32>," in rm.wgsl)

    # Part B: Hardware Subgroups Wave Reduction (enable subgroups;, subgroupAdd, 32 B SMEM)
    var sg_src = String(
"""comptime MAX_SUBGROUPS: Int = 8

struct ReduceUniforms:
    count: UInt32
    time: Float32
    scale: Float32
    pad: UInt32

@uniform(0, 0)
var u: ReduceUniforms

@storage(0, 1, read)
var input_data: Array[Float32]

@storage(0, 2, read_write)
var partial_sums: Array[Float32]

@workgroup
var sg_partials: Array[Float32, MAX_SUBGROUPS]

@compute(64, 1, 1)
def cs_subgroup_reduce(
    gid: UVec3 @builtin(global_invocation_id),
    lid: UVec3 @builtin(local_invocation_id),
    wgid: UVec3 @builtin(workgroup_id),
    sg_inv: UInt32 @builtin(subgroup_invocation_id),
    sg_size: UInt32 @builtin(subgroup_size),
):
    var val: Float32 = 0.0
    if gid.x < u.count:
        val = input_data[gid.x] * u.scale
    var wave_sum = subgroup_add(val)
    var sg_id = lid.x / sg_size
    var num_sgs = min((64u + sg_size - 1u) / sg_size, 8u)
    if sg_inv == 0u and sg_id < 8u:
        sg_partials[sg_id] = wave_sum
    workgroup_barrier()
    var lane_val: Float32 = 0.0
    if lid.x < num_sgs:
        lane_val = sg_partials[lid.x]
    var wg_total = subgroup_add(lane_val)
    if lid.x == 0u:
        partial_sums[wgid.x] = wg_total
"""
    )
    var rsg = compile_mojo_shader_to_wgsl(sg_src, 3)
    assert_true(rsg.ok)
    assert_equal(len(rsg.errors), 0)
    assert_true("enable subgroups;" in rsg.wgsl)
    assert_true("subgroupAdd(" in rsg.wgsl)
    assert_true("@builtin(subgroup_invocation_id) sg_inv: u32" in rsg.wgsl)
    assert_true("@builtin(subgroup_size) sg_size: u32" in rsg.wgsl)
    assert_true("var<workgroup> sg_partials: array<f32, 8>;" in rsg.wgsl)
    assert_equal(rsg.workgroup_bytes, 32)
    assert_true(rsg.uses_workgroup_mem)

    # Part C: Compute-to-Texture (texture_storage_2d<rgba8unorm, write> + textureStore + Vec2I)
    var stex_src = String(
"""struct TexUniforms:
    time: Float32
    aspect: Float32
    mouse_x: Float32
    mouse_y: Float32

@uniform(0, 0)
var u: TexUniforms

@storage_texture(0, 1, rgba8unorm, write)
var out_tex: TextureStorage2D

@compute(8, 8, 1)
def cs_caustics(gid: UVec3 @builtin(global_invocation_id)):
    if gid.x >= 512u or gid.y >= 512u:
        return
    var uv = Vec2(Float32(gid.x) / 512.0, Float32(gid.y) / 512.0)
    var c = 0.5 + 0.5 * sin(uv.x * 6.28318 + u.time)
    texture_store(out_tex, Vec2I(Int32(gid.x), Int32(gid.y)), Vec4(c, uv.y, 0.5, 1.0))
"""
    )
    var rst = compile_mojo_shader_to_wgsl(stex_src, 3)
    assert_true(rst.ok)
    assert_equal(len(rst.errors), 0)
    assert_true("@group(0) @binding(1) var out_tex: texture_storage_2d<rgba8unorm, write>;" in rst.wgsl)
    assert_true("textureStore(out_tex, vec2<i32>(" in rst.wgsl)
    assert_true('"space": "storage_texture"' in rst.bind_group_json)
    assert_true('"type": "texture_storage_2d<rgba8unorm, write>"' in rst.bind_group_json)

    print(
        "[PASS] Test 20 3D Mesh + Subgroups + Storage Texture | mesh_ubo=", rm.primary_uniform_bytes,
        "B method=Material_shade | sg_smem=", rsg.workgroup_bytes, "B | storage_tex=rgba8unorm/write",
    )


def test_bitcast_compound_assign_exponent_and_range_step() raises:
    var src = String(
"""@storage(0, 0, read_write)
var out_buf: Array[Vec4]

@compute(4, 1, 1)
def cs_main(g: UVec3 @builtin(global_invocation_id)):
    var bits = g.x
    bits |= 4u
    var rest = bits
    rest &= rest - 1u
    var turns = bits
    turns <<= 1u
    var tiny = 1e-20 * 2.0
    var unread = 0u
    var y = 0.0
    for k in range(0, 8, 2):
        unread += 1u
        y += f32(k)
    for k in range(8, 0, -3):
        y += f32(k)
    out_buf[g.x] = Vec4(tiny, bitcast[Float32](rest), y, f32(turns))
"""
    )
    for level in range(4):
        var r = compile_mojo_shader_to_wgsl(src, level)
        assert_true(r.ok)
        assert_true("bitcast<f32>(rest)" in r.wgsl)
        assert_true("var bits = " in r.wgsl)
        assert_true("var rest = " in r.wgsl)
        assert_true("var turns = " in r.wgsl)
        assert_true("1e-20 * 2.0" in r.wgsl)
        assert_true("k < 8i; k += 2i" in r.wgsl)
        assert_true(("unread" in r.wgsl) == (level < 2))
        assert_true("k > 0i; k -= 3i" in r.wgsl)

    var never_read = String(
"""@storage(0, 0, read_write)
var count: Array[AtomicU32]

@storage(0, 1, read_write)
var written: Array[Vec4]

def put(i: UInt32) -> Float32:
    written[i] = Vec4(5.0)
    return 1.0

@compute(4, 1, 1)
def cs_main(g: UVec3 @builtin(global_invocation_id)):
    var before = atomic_add(&count[0], 1u)
    var total = 0u
    total += atomic_add(&count[1], 1u)
    var v = Vec4(0.0)
    v.x = 1.0
    var done = 0.0
    done += put(g.x)
"""
    )
    var rn = compile_mojo_shader_to_wgsl(never_read, 3)
    assert_true(rn.ok)
    assert_true("atomicAdd(&count[0], 1u)" in rn.wgsl)
    assert_true("total += atomicAdd(&count[1], 1u)" in rn.wgsl)
    assert_true("var total = 0u" in rn.wgsl)
    assert_true(not ("v.x" in rn.wgsl))
    assert_true("done += put(g.x)" in rn.wgsl)

    var unsupported = [String("x if x > 1.0 else 1.0"), String("7 // 2"), String("x ** 2.0")]
    for i in range(len(unsupported)):
        var bad = String("@compute(4, 1, 1)\ndef cs_main(g: UVec3 @builtin(global_invocation_id)):\n    var x = f32(g.x)\n    var y = ") + unsupported[i] + "\n"
        var r = compile_mojo_shader_to_wgsl(bad, 3)
        assert_true(not r.ok)
        assert_true(r.errors[0].startswith("Line 4: "))
    print("[PASS] bitcast[T] + compound assignment + exponents + range step + unsupported syntax named by line")


def _write_text_file(path: String, s: String) -> Bool:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return write_bytes(path, out)


def test_21_real_vulkan_hardware_spv_execution() raises:
    # Part A: Verify full-body raymarch + compute + workgroup_reduce .spv modules on real Vulkan driver
    var r_rm = compile_mojo_shader_to_wgsl(sample_mojo_pbr_raymarch_shader(), 3)
    assert_true(r_rm.ok)
    var p_rm = verify_wgsl_spirv_cross_target_parity(
        r_rm.entry_points,
        r_rm.uniforms_emitted,
        r_rm.ok,
        r_rm.primary_uniform_bytes,
        r_rm.uses_texture_sampler,
        r_rm.uses_workgroup_mem,
        r_rm.wgsl,
    )
    assert_true(p_rm.parity_ok)
    var vk_rm = verify_spirv_module_on_vulkan(p_rm.primary_spirv_words, "fragment", "fs_main")
    assert_true(vk_rm.vulkan_available)
    assert_true(vk_rm.module_created)
    assert_true(vk_rm.parity_ok)

    var r_cp = compile_mojo_shader_to_wgsl(sample_mojo_compute_particle_shader(), 3)
    assert_true(r_cp.ok)
    var p_cp = verify_wgsl_spirv_cross_target_parity(
        r_cp.entry_points,
        r_cp.uniforms_emitted,
        r_cp.ok,
        r_cp.primary_uniform_bytes,
        r_cp.uses_texture_sampler,
        r_cp.uses_workgroup_mem,
        r_cp.wgsl,
    )
    assert_true(p_cp.parity_ok)
    var vk_cp = verify_spirv_module_on_vulkan(p_cp.primary_spirv_words, "compute", "cs_main")
    assert_true(vk_cp.vulkan_available)
    assert_true(vk_cp.module_created)
    assert_true(vk_cp.pipeline_created)
    assert_true(vk_cp.parity_ok)

    var r_wg = compile_mojo_shader_to_wgsl(sample_mojo_workgroup_reduce_shader(), 3)
    assert_true(r_wg.ok)
    var p_wg = verify_wgsl_spirv_cross_target_parity(
        r_wg.entry_points,
        r_wg.uniforms_emitted,
        r_wg.ok,
        r_wg.primary_uniform_bytes,
        r_wg.uses_texture_sampler,
        r_wg.uses_workgroup_mem,
        r_wg.wgsl,
    )
    assert_true(p_wg.parity_ok)
    var vk_wg = verify_spirv_module_on_vulkan(p_wg.primary_spirv_words, "compute", "cs_reduce")
    assert_true(vk_wg.vulkan_available)
    assert_true(vk_wg.module_created)
    assert_true(vk_wg.pipeline_created)
    assert_true(vk_wg.parity_ok)

    # Part B: Real Vulkan compute dispatch & numerical parity on @compute(64, 1, 1) affine kernel
    var affine_src = String(
"""struct AffineParams:
    scale: Float32
    bias: Float32
    pad0: Float32
    pad1: Float32

@uniform(0, 0)
var u: AffineParams

@storage(0, 1, read)
var in_buf: Array[Float32]

@storage(0, 2, read_write)
var out_buf: Array[Float32]

@compute(64, 1, 1)
def cs_affine(gid: UVec3 @builtin(global_invocation_id)):
    var idx = gid.x
    out_buf[idx] = in_buf[idx] * u.scale + u.bias
"""
    )
    var r_aff = compile_mojo_shader_to_wgsl(affine_src, 3)
    assert_true(r_aff.ok)
    var p_aff = verify_wgsl_spirv_cross_target_parity(
        r_aff.entry_points,
        r_aff.uniforms_emitted,
        r_aff.ok,
        r_aff.primary_uniform_bytes,
        r_aff.uses_texture_sampler,
        r_aff.uses_workgroup_mem,
        r_aff.wgsl,
    )
    assert_true(p_aff.parity_ok)

    var aff_in = List[Float32](capacity=64)
    var aff_exp = List[Float32](capacity=64)
    for i in range(64):
        var x = Float32(i) * 0.25 - 4.0
        aff_in.append(x)
        aff_exp.append(x * 3.0 + 1.5)
    var aff_ubo = List[Float32]()
    aff_ubo.append(Float32(3.0))
    aff_ubo.append(Float32(1.5))
    aff_ubo.append(Float32(0.0))
    aff_ubo.append(Float32(0.0))

    var exec_aff = run_vulkan_compute_spv_and_verify(
        p_aff.primary_spirv_words, aff_in, aff_exp, "cs_affine", aff_ubo, 1
    )
    assert_true(exec_aff.vulkan_available)
    assert_true(exec_aff.module_created)
    assert_true(exec_aff.pipeline_created)
    assert_true(exec_aff.dispatched)
    assert_equal(exec_aff.elements_checked, 64)
    assert_true(exec_aff.max_abs_err < 1e-4)
    assert_true(exec_aff.parity_ok)

    # Part C: Real Vulkan compute dispatch & numerical parity on workgroup_reduce kernel
    var red_in = List[Float32](capacity=64)
    var red_sum: Float32 = 0.0
    for i in range(64):
        var v = Float32(i + 1)
        red_in.append(v)
        red_sum += v * 2.0
    var red_exp = List[Float32]()
    red_exp.append(red_sum)
    var red_ubo = List[Float32]()
    red_ubo.append(bitcast[DType.float32](UInt32(64)))
    red_ubo.append(Float32(0.0))
    red_ubo.append(Float32(2.0))
    red_ubo.append(Float32(0.0))

    var exec_red = run_vulkan_compute_spv_and_verify(
        p_wg.primary_spirv_words, red_in, red_exp, "cs_reduce", red_ubo, 1
    )
    assert_true(exec_red.vulkan_available)
    assert_true(exec_red.dispatched)
    assert_true(exec_red.max_abs_err < 1e-4)
    assert_true(exec_red.parity_ok)

    print(
        "[PASS] Test 21 Real Vulkan Hardware SPIR-V Exec | device=",
        exec_aff.device_name,
        "rm_mod=", vk_rm.module_created,
        "cp_pipe=", vk_cp.pipeline_created,
        "wg_pipe=", vk_wg.pipeline_created,
        "affine_err=", exec_aff.max_abs_err,
        "reduce_err=", exec_red.max_abs_err,
    )


def test_22_unified_ssa_ir_gvn_dce_uniformity_and_multi_inline() raises:
    # Part A: SSA GVN (commutative canonicalization across dominator tree) + CFG-DCE
    var f = SsaFunction("test_gvn_dce")
    var b0 = f.add_block("entry")
    var b1 = f.add_block("body")
    var b_dead = f.add_block("unreachable")
    f.add_edge(b0, b1)

    var p_a = f.add_inst(b0, "Param", "f32", List[Int](), "a")
    var p_b = f.add_inst(b0, "Param", "f32", List[Int](), "b")
    var args_ab = List[Int]()
    args_ab.append(p_a)
    args_ab.append(p_b)
    var sum1 = f.add_inst(b0, "Add", "f32", args_ab^)

    var args_ba = List[Int]()
    args_ba.append(p_b)
    args_ba.append(p_a)
    var sum2 = f.add_inst(b1, "Add", "f32", args_ba^)

    var dead_args = List[Int]()
    dead_args.append(p_a)
    dead_args.append(p_b)
    var unused_mul = f.add_inst(b1, "Mul", "f32", dead_args^)

    var unreach_c = f.add_inst(b_dead, "Const", "f32", List[Int](), "42.0")

    var ret_args = List[Int]()
    ret_args.append(sum2)
    var ret_i = f.add_inst(b1, "Return", "void", ret_args^)

    var gvn_cnt = run_ssa_gvn(f)
    assert_true(gvn_cnt >= 1)
    assert_true(f.insts[sum2].dead)
    assert_equal(f.insts[ret_i].args[0], sum1)

    var dce_cnt = run_ssa_cfg_dce(f)
    assert_true(dce_cnt >= 2)
    assert_true(f.insts[unused_mul].dead)
    assert_true(f.insts[unreach_c].dead)
    assert_true(not f.insts[sum1].dead)

    # Part B: Control-Dependence Uniformity Analysis (valid uniform barrier vs divergent branch barrier)
    var f_ok = SsaFunction("uniform_ok")
    var u0 = f_ok.add_block("entry", branch_uniform=True)
    var u1 = f_ok.add_block("then")
    var u2 = f_ok.add_block("merge")
    f_ok.add_edge(u0, u1)
    f_ok.add_edge(u0, u2)
    f_ok.add_edge(u1, u2)
    var u_cond = f_ok.add_inst(u0, "Param", "bool", List[Int](), "u_flag", is_uniform=True)
    var ubr_args = List[Int]()
    ubr_args.append(u_cond)
    _ = f_ok.add_inst(u0, "BranchCond", "void", ubr_args^, "1,2")
    _ = f_ok.add_inst(u1, "WorkgroupBarrier", "void")
    _ = f_ok.add_inst(u2, "Return", "void")
    var ok_viols = analyze_cfg_uniformity(f_ok)
    assert_equal(len(ok_viols), 0)

    var f_div = SsaFunction("divergent_bad")
    var d0 = f_div.add_block("entry", branch_uniform=False)
    var d1 = f_div.add_block("then")
    var d2 = f_div.add_block("merge")
    f_div.add_edge(d0, d1)
    f_div.add_edge(d0, d2)
    f_div.add_edge(d1, d2)
    var lid_p = f_div.add_inst(d0, "Param", "u32", List[Int](), "local_invocation_id", is_uniform=False)
    var dbr_args = List[Int]()
    dbr_args.append(lid_p)
    _ = f_div.add_inst(d0, "BranchCond", "void", dbr_args^, "1,2", is_uniform=False)
    _ = f_div.add_inst(d1, "WorkgroupBarrier", "void")
    _ = f_div.add_inst(d2, "Return", "void")
    var div_viols = analyze_cfg_uniformity(f_div)
    assert_true(len(div_viols) >= 1)

    # Part C: Multi-statement WGSL helper inliner with alpha-renaming
    var multi_wgsl = String(
"""fn tone_curve(x: f32, gain: f32) -> f32 {
    let scaled = x * gain;
    let biased = scaled + 0.125;
    return biased * biased;
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let c = tone_curve(uv.x, 1.5);
    return vec4<f32>(c, uv.y, 0.5, 1.0);
}
"""
    )
    var inl_cnt = 0
    var inl_wgsl = inline_multi_stmt_wgsl_helpers(multi_wgsl, inl_cnt)
    assert_true(inl_cnt >= 1)
    assert_true("_inl0_" in inl_wgsl)

    # Part D: High-level `analyze_wgsl_with_ssa_ir` on clean & divergent WGSL
    var wg_comp = compile_mojo_shader_to_wgsl(sample_mojo_workgroup_reduce_shader(), 3)
    assert_true(wg_comp.ok)
    var ssa_clean = analyze_wgsl_with_ssa_ir(wg_comp.wgsl)
    assert_true(ssa_clean.ok)
    assert_equal(len(ssa_clean.uniformity_violations), 0)
    assert_true(ssa_clean.blocks_analyzed >= 1)
    assert_true(ssa_clean.insts_analyzed >= 1)

    var bad_wgsl = String(
"""@compute @workgroup_size(64, 1, 1)
fn cs_bad(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x < 32u) {
        workgroupBarrier();
    }
}
"""
    )
    var ssa_bad = analyze_wgsl_with_ssa_ir(bad_wgsl)
    assert_true(not ssa_bad.ok)
    assert_true(len(ssa_bad.uniformity_violations) >= 1)

    print(
        "[PASS] Test 22 Unified SSA IR (GVN + CFG-DCE + Uniformity + Multi-Stmt Inline) | gvn=",
        gvn_cnt, "dce=", dce_cnt, "clean_viols=", len(ok_viols),
        "div_viols=", len(div_viols), "multi_inlined=", inl_cnt,
        "wg_ssa_blocks=", ssa_clean.blocks_analyzed, "wg_ssa_insts=", ssa_clean.insts_analyzed,
    )


def test_23_spirv_matrix_subgroups_storage_tex_and_switch() raises:
    # 1. 3D Mesh (Mat4 * Vec4) -> full-body SPIR-V 1.5 with 0 validator errors
    var mesh_src = String(
"""struct MeshUniforms:
    mvp: Mat4
    model: Mat4
    cam_pos: Vec3
    time: Float32

@uniform(0, 0)
var u: MeshUniforms

struct VIn:
    pos: Vec3 @location(0)
    normal: Vec3 @location(1)
    uv: Vec2 @location(2)

struct VOut:
    pos: Vec4 @builtin(position)
    world_pos: Vec3 @location(0)
    world_norm: Vec3 @location(1)
    uv: Vec2 @location(2)

@vertex
def vs_main(inp: VIn) -> VOut:
    var out: VOut
    var wp = u.model * Vec4(inp.pos, 1.0)
    var wn = u.model * Vec4(inp.normal, 0.0)
    out.pos = u.mvp * Vec4(inp.pos, 1.0)
    out.world_pos = wp.xyz
    out.world_norm = normalize(wn.xyz)
    out.uv = inp.uv
    return out

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var n = normalize(inp.world_norm)
    var l = normalize(Vec3(0.5, 0.8, 0.6))
    var d = max(dot(n, l), 0.1)
    return Vec4(d * inp.uv.x, d * inp.uv.y, d, 1.0)
"""
    )
    var rm = compile_mojo_shader_to_wgsl(mesh_src, 3)
    assert_true(rm.ok)
    var pm = verify_wgsl_spirv_cross_target_parity(
        rm.entry_points, rm.uniforms_emitted, rm.ok, rm.primary_uniform_bytes,
        rm.uses_texture_sampler, rm.uses_workgroup_mem, rm.wgsl,
    )
    assert_true(pm.spirv_valid)
    assert_true(pm.parity_ok)
    assert_true(pm.spirv_full_body)
    var vm = validate_spirv_module(pm.primary_spirv_words)
    assert_true(vm.valid)
    assert_equal(len(vm.errors), 0)

    # 2. Hardware Subgroups (`spirv_has_subgroups == True`) -> 0 validator errors
    var sg_src = String(
"""struct SgUniforms:
    count: UInt32
    scale: Float32
    pad0: UInt32
    pad1: UInt32

@uniform(0, 0)
var u: SgUniforms

@storage(0, 1, read)
var in_data: Array[Float32]

@storage(0, 2, read_write)
var out_data: Array[Float32]

@compute(64, 1, 1)
def cs_sg(
    gid: UVec3 @builtin(global_invocation_id),
    sg_inv: UInt32 @builtin(subgroup_invocation_id),
):
    var v: Float32 = 0.0
    if gid.x < u.count:
        v = in_data[gid.x] * u.scale
    var s = subgroup_add(v)
    if sg_inv == 0u:
        out_data[gid.x] = s
"""
    )
    var rsg = compile_mojo_shader_to_wgsl(sg_src, 3)
    assert_true(rsg.ok)
    var psg = verify_wgsl_spirv_cross_target_parity(
        rsg.entry_points, rsg.uniforms_emitted, rsg.ok, rsg.primary_uniform_bytes,
        rsg.uses_texture_sampler, rsg.uses_workgroup_mem, rsg.wgsl,
    )
    assert_true(psg.spirv_valid)
    assert_true(psg.parity_ok)
    assert_true(psg.spirv_has_subgroups)
    var vsg = validate_spirv_module(psg.primary_spirv_words)
    assert_true(vsg.valid)
    assert_equal(len(vsg.errors), 0)

    # 3. Storage Texture (`spirv_has_storage_texture == True`) -> 0 validator errors
    var st_src = String(
"""struct StUniforms:
    time: Float32
    scale: Float32
    pad0: Float32
    pad1: Float32

@uniform(0, 0)
var u: StUniforms

@storage_texture(0, 1, rgba8unorm, write)
var out_img: TextureStorage2D

@compute(8, 8, 1)
def cs_img(gid: UVec3 @builtin(global_invocation_id)):
    var c = 0.5 + 0.5 * sin(Float32(gid.x) * 0.05 + u.time)
    texture_store(out_img, Vec2I(Int32(gid.x), Int32(gid.y)), Vec4(c, 0.4, 0.8, 1.0))
"""
    )
    var rst = compile_mojo_shader_to_wgsl(st_src, 3)
    assert_true(rst.ok)
    var pst = verify_wgsl_spirv_cross_target_parity(
        rst.entry_points, rst.uniforms_emitted, rst.ok, rst.primary_uniform_bytes,
        rst.uses_texture_sampler, rst.uses_workgroup_mem, rst.wgsl,
    )
    assert_true(pst.spirv_valid)
    assert_true(pst.parity_ok)
    assert_true(pst.spirv_has_storage_texture)
    var vst = validate_spirv_module(pst.primary_spirv_words)
    assert_true(vst.valid)
    assert_equal(len(vst.errors), 0)

    # 4. `switch`/`case`/`default` + `ptr<function, f32>` -> full-body SPIR-V 1.5 with 0 validator errors
    var sw_src = String(
"""struct SwitchUniforms:
    mode: UInt32
    gain: Float32
    pad0: Float32
    pad1: Float32

@uniform(0, 0)
var u: SwitchUniforms

@storage(0, 1, read_write)
var out_buf: Array[Float32]

def apply_bias(mut acc: Float32, delta: Float32):
    *acc = *acc + delta

@compute(64, 1, 1)
def cs_switch(gid: UVec3 @builtin(global_invocation_id)):
    var v: Float32 = Float32(gid.x) * 0.1
    match u.mode:
        case 0u:
            apply_bias(&v, u.gain)
        case 1u:
            v = v * 2.0
        case _:
            v = v + 0.5
    out_buf[gid.x] = v
"""
    )
    var rsw = compile_mojo_shader_to_wgsl(sw_src, 3)
    assert_true(rsw.ok)
    assert_true("switch (u.mode) {" in rsw.wgsl)
    assert_true("acc: ptr<function, f32>" in rsw.wgsl)
    var psw = verify_wgsl_spirv_cross_target_parity(
        rsw.entry_points, rsw.uniforms_emitted, rsw.ok, rsw.primary_uniform_bytes,
        rsw.uses_texture_sampler, rsw.uses_workgroup_mem, rsw.wgsl,
    )
    assert_true(psw.spirv_valid)
    assert_true(psw.parity_ok)
    assert_true(psw.spirv_full_body)
    var vsw = validate_spirv_module(psw.primary_spirv_words)
    assert_true(vsw.valid)
    assert_equal(len(vsw.errors), 0)

    print(
        "[PASS] Test 23 Full-Body SPIR-V (Mat4 + Subgroups + StorageTex + Switch/Ptr) | mesh_ops=",
        pm.spirv_body_ops, "sg=", psg.spirv_has_subgroups,
        "stex=", pst.spirv_has_storage_texture, "switch_blocks=", psw.spirv_cfg_blocks,
        "val_errors=0",
    )


def test_24_multi_file_shader_linker_treeshake_and_incremental_cache() raises:
    # Part A: Virtual stdlib linking (`flint.shader.sdf` + `flint.shader.pbr`) + tree-shaking
    var entry_src = String(
"""from flint.shader.sdf import sd_box, smin
from flint.shader.pbr import fresnel_schlick, aces_tonemap

struct LinkUniforms:
    time: Float32
    aspect: Float32
    pad0: Float32
    pad1: Float32

@uniform(0, 0)
var u: LinkUniforms

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var p = Vec3(uv.x - 0.5, uv.y - 0.5, sin(u.time) * 0.25)
    var d0 = sd_box(p, Vec3(0.3, 0.3, 0.3))
    var d1 = sd_box(p - Vec3(0.15, 0.0, 0.0), Vec3(0.2, 0.2, 0.2))
    var d = smin(d0, d1, 0.1)
    var f = fresnel_schlick(clamp(1.0 - abs(d), 0.0, 1.0), Vec3(0.04, 0.04, 0.04))
    var col = aces_tonemap(f + Vec3(0.2, 0.4, 0.6) * clamp(1.0 - d * 2.0, 0.0, 1.0))
    return Vec4(col, 1.0)
"""
    )
    var linked = link_mojo_shader_modules(entry_src)
    assert_true(linked.ok)
    assert_equal(len(linked.errors), 0)
    assert_equal(linked.symbols_imported, 4)
    assert_true(linked.symbols_shaken >= 4)

    # An imported function that the shader never uses is left out, one that it uses stays
    var unused = link_mojo_shader_modules(
        "from flint.shader.sdf import smin, sd_sphere\n@fragment\ndef fs_main() -> Vec4 @location(0):\n"
        + "    return Vec4(smin(0.1, 0.2, 0.3))\n"
    )
    assert_true(unused.ok)
    assert_true("def smin(" in unused.linked_mojo)
    assert_true(not ("def sd_sphere(" in unused.linked_mojo))
    assert_true("def sd_box(" in linked.linked_mojo)
    assert_true("def smin(" in linked.linked_mojo)
    assert_true("def fresnel_schlick(" in linked.linked_mojo)
    assert_true("def aces_tonemap(" in linked.linked_mojo)
    assert_true(not ("def sd_torus(" in linked.linked_mojo))
    assert_true(not ("def distribution_ggx(" in linked.linked_mojo))

    # Every line of the linked source knows its editor line, 0 for library code
    var entry_text = entry_src.split("\n")
    var linked_text = linked.linked_mojo.split("\n")
    var from_entry = 0
    for i in range(len(linked.entry_lines)):
        if linked.entry_lines[i] > 0:
            from_entry += 1
            assert_equal(String(linked_text[i]), String(entry_text[linked.entry_lines[i] - 1]))
    assert_true(from_entry > 10)
    assert_equal(linked.entry_lines[0], 0)

    var comp = compile_mojo_shader_to_wgsl(linked.linked_mojo, 3)
    assert_true(comp.ok)
    assert_equal(len(comp.errors), 0)
    var par = verify_wgsl_spirv_cross_target_parity(
        comp.entry_points, comp.uniforms_emitted, comp.ok, comp.primary_uniform_bytes,
        comp.uses_texture_sampler, comp.uses_workgroup_mem, comp.wgsl,
    )
    assert_true(par.spirv_valid)
    assert_true(par.parity_ok)

    # Part B: Circular import rejection
    var cyc_dir = String("/tmp/flint_test24_cycle")
    _ = make_dirs(cyc_dir)
    var mod_a_src = String(
"""from .mod_b import helper_b

def helper_a(x: Float32) -> Float32:
    return helper_b(x) + 1.0
"""
    )
    var mod_b_src = String(
"""from .mod_a import helper_a

def helper_b(x: Float32) -> Float32:
    return helper_a(x) + 2.0
"""
    )
    assert_true(_write_text_file(cyc_dir + "/mod_a.mojo", mod_a_src))
    assert_true(_write_text_file(cyc_dir + "/mod_b.mojo", mod_b_src))
    var cyc_entry = String(
"""from .mod_a import helper_a

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var v = helper_a(uv.x)
    return Vec4(v, v, v, 1.0)
"""
    )
    var cyc_res = link_mojo_shader_modules(cyc_entry, cyc_dir)
    assert_true(not cyc_res.ok)
    assert_true(len(cyc_res.errors) >= 1)
    assert_true("Circular" in cyc_res.errors[0] or "circular" in cyc_res.errors[0])

    # Part C: Incremental build cache (cold miss -> hot hit)
    var inc_dir = String("/tmp/flint_test24_inc")
    var out_dir = inc_dir + "/out"
    _ = make_dirs(inc_dir)
    var entry_path = inc_dir + "/scene.mojo"
    assert_true(_write_text_file(entry_path, entry_src))
    # Overwrite any stale hash from a prior interrupted run to ensure deterministic cold miss
    _ = _write_text_file(out_dir + "/scene.hash", String("0000000000000000\n"))

    var cold = compile_shader_bundle_incremental(entry_path, out_dir, 3)
    assert_true(cold.ok)
    assert_true(not cold.cache_hit)
    assert_equal(cold.content_hash.byte_length(), 16)
    assert_true(cold.wgsl_bytes > 0)
    assert_true(cold.spv_bytes > 0)
    assert_true(cold.ts_bytes > 0)

    var hot = compile_shader_bundle_incremental(entry_path, out_dir, 3)
    assert_true(hot.ok)
    assert_true(hot.cache_hit)
    assert_equal(hot.content_hash, cold.content_hash)
    assert_equal(hot.wgsl_bytes, cold.wgsl_bytes)
    assert_equal(hot.spv_bytes, cold.spv_bytes)
    assert_equal(hot.ts_bytes, cold.ts_bytes)

    print(
        "[PASS] Test 24 Multi-File Shader Linker + Tree-Shake + Incremental Cache | imported=",
        linked.symbols_imported, "shaken=", linked.symbols_shaken,
        "cycle_blocked=True cold_miss->hot_hit=True hash=", cold.content_hash,
    )


def test_25_match_switch_depth_shadow_and_mut_params() raises:
    var src = String(
"""struct ShadowUniforms:
    mode: UInt32
    bias: Float32
    gain: Float32
    pad: Float32

@uniform(0, 0)
var u: ShadowUniforms

@depth_texture(0, 1)
var shadow_map: TextureDepth2D

@comparison_sampler(0, 2)
var shadow_samp: ComparisonSampler

def add_bias(mut acc: Float32, delta: Float32):
    *acc = *acc + delta

def scale_acc(val: mut Float32, factor: Float32):
    *val = *val * factor

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var vis = texture_sample_compare(shadow_map, shadow_samp, uv, 0.5)
    var shade: Float32 = vis
    add_bias(&shade, u.bias)
    scale_acc(&shade, u.gain)
    var tint = Vec3(0.0, 0.0, 0.0)
    match u.mode:
        case 0u:
            tint = Vec3(1.0, 0.25, 0.15)
        case 1u:
            tint = Vec3(0.15, 0.85, 0.35)
        case _:
            tint = Vec3(0.2, 0.5, 0.95)
    return Vec4(tint * shade, 1.0)
"""
    )
    var r = compile_mojo_shader_to_wgsl(src, 3)
    assert_true(r.ok)
    assert_equal(len(r.errors), 0)
    assert_equal(r.uniforms_emitted, 3)

    # Depth texture & comparison sampler bindings + textureSampleCompare
    assert_true("@group(0) @binding(1) var shadow_map: texture_depth_2d;" in r.wgsl)
    assert_true("@group(0) @binding(2) var shadow_samp: sampler_comparison;" in r.wgsl)
    assert_true("textureSampleCompare(shadow_map, shadow_samp, uv, 0.5)" in r.wgsl)
    assert_true('"space": "depth_texture"' in r.bind_group_json)
    assert_true('"space": "comparison_sampler"' in r.bind_group_json)

    # `mut` parameter support (both `mut x: T` and `x: mut T` -> `ptr<function, f32>`)
    assert_true("fn add_bias(acc: ptr<function, f32>, delta: f32)" in r.wgsl)
    assert_true("fn scale_acc(val: ptr<function, f32>, factor: f32)" in r.wgsl)
    assert_true("add_bias(&shade, u.bias);" in r.wgsl)
    assert_true("scale_acc(&shade, u.gain);" in r.wgsl)
    # `&shade` MUST keep `shade` as `var` (never promoted to SSA `let`!)
    assert_true("var shade: f32 = vis;" in r.wgsl)
    assert_true(not ("let shade" in r.wgsl))

    # `match`/`case`/`_:` -> WGSL `switch`/`case`/`default`
    assert_true("switch (u.mode) {" in r.wgsl)
    assert_true("case 0u: {" in r.wgsl)
    assert_true("case 1u: {" in r.wgsl)
    assert_true("default: {" in r.wgsl)

    print(
        "[PASS] Test 25 Match/Switch + Depth Shadow Compare + Mut Ptr Params | bindings=",
        r.uniforms_emitted, "wgsl_bytes=", r.wgsl.byte_length(),
        "ptr_fn=True depth_shadow=True switch_default=True",
    )


def _cleanup_temp_dir(dir_path: String):
    var entries = list_directory(dir_path)
    for i in range(len(entries)):
        _ = remove_file(dir_path + "/" + entries[i])
    var p = dir_path
    _ = external_call["rmdir", Int32](p.as_c_string_span())
    _ = p^


def test_26_real_vulkan_graphics_offscreen_render() raises:
    var r = compile_mojo_shader_to_wgsl(sample_mojo_pbr_raymarch_shader(), 3)
    assert_true(r.ok)
    assert_equal(len(r.errors), 0)

    var v_spv = compile_wgsl_body_to_spirv(
        "vertex",
        r.wgsl,
        r.uniforms_emitted,
        r.primary_uniform_bytes,
        r.uses_texture_sampler,
        r.uses_workgroup_mem,
    )
    var f_spv = compile_wgsl_body_to_spirv(
        "fragment",
        r.wgsl,
        r.uniforms_emitted,
        r.primary_uniform_bytes,
        r.uses_texture_sampler,
        r.uses_workgroup_mem,
    )
    var vv = validate_spirv_module(v_spv[0])
    var fv = validate_spirv_module(f_spv[0])
    assert_true(vv.valid)
    assert_equal(len(vv.errors), 0)
    assert_true(fv.valid)
    assert_equal(len(fv.errors), 0)

    var ubo = List[Float32]()
    ubo.append(Float32(1.0))
    ubo.append(Float32(1.0))
    ubo.append(Float32(0.5))
    ubo.append(Float32(0.5))
    var gfx = run_vulkan_graphics_spv_and_verify(v_spv[0], f_spv[0], ubo, 64, 64)
    assert_true(gfx.vulkan_available)
    assert_true(gfx.pipeline_created)
    assert_true(gfx.rendered)
    assert_equal(gfx.non_zero_pixels, 4096)
    var dr = gfx.center_r - gfx.corner_r
    var dg = gfx.center_g - gfx.corner_g
    var db = gfx.center_b - gfx.corner_b
    var diff_l1 = (dr if dr >= 0.0 else -dr) + (dg if dg >= 0.0 else -dg) + (db if db >= 0.0 else -db)
    assert_true(diff_l1 > 0.01)
    assert_true(gfx.parity_ok)

    print(
        "[PASS] Test 26 Real Vulkan Graphics Offscreen Render | device=",
        gfx.device_name, "nonzero_px=", gfx.non_zero_pixels,
        "center_rgb=(", gfx.center_r, gfx.center_g, gfx.center_b, ")",
        "corner_rgb=(", gfx.corner_r, gfx.corner_g, gfx.corner_b, ")",
        "parity_ok=", gfx.parity_ok,
    )


def test_27_active_ssa_ir_codegen_and_inotify_watch() raises:
    # Part A: Active SSA IR Optimizing Codegen (multi-stmt inline + dominating GVN + pure dead-let DCE)
    var ssa_src = String(
"""def tone_curve(x: Float32, gain: Float32) -> Float32:
    var scaled = x * gain
    var biased = scaled + 0.125
    return biased * biased

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var curved = tone_curve(uv.x, 1.5)
    var p1 = sin(uv.x * 3.0) + cos(uv.y * 2.0)
    var p2 = cos(uv.y * 2.0) + sin(uv.x * 3.0)
    var unused_dead_calc = sin(uv.x * 7.0) + cos(uv.y * 5.0)
    return Vec4(curved + p1, p2, uv.y, 1.0)
"""
    )
    var r = compile_mojo_shader_to_wgsl(ssa_src, 3)
    assert_true(r.ok)
    assert_equal(len(r.errors), 0)
    assert_true(r.ssa_multi_inlined >= 1)
    assert_true(r.ssa_gvn_rewritten >= 1)
    assert_true(r.ssa_dce_removed >= 1)
    assert_true("_inl0_" in r.wgsl)
    assert_true("let p2 = p1;" in r.wgsl)
    assert_true(not ("unused_dead_calc" in r.wgsl))

    # Part B: Native Linux `inotify` Watch (bounded idle check with clean temp dir teardown)
    var watch_dir = String("/tmp/flint_test27_inotify")
    var out_dir = watch_dir + "/out"
    _cleanup_temp_dir(out_dir)
    _cleanup_temp_dir(watch_dir)
    assert_true(make_dirs(out_dir))
    assert_true(_write_text_file(watch_dir + "/scene.mojo", sample_mojo_compute_particle_shader()))

    var wr = watch_shader_directory_inotify(watch_dir, out_dir, 3, 1, 50)
    _cleanup_temp_dir(out_dir)
    _cleanup_temp_dir(watch_dir)
    assert_true(wr.ok)
    assert_true(wr.inotify_ok)
    assert_true(wr.initial_built >= 1)

    print(
        "[PASS] Test 27 Active SSA IR Codegen + Linux inotify Watch | ssa_gvn=",
        r.ssa_gvn_rewritten, "ssa_dce=", r.ssa_dce_removed,
        "ssa_multi_inlined=", r.ssa_multi_inlined,
        "inotify_ok=", wr.inotify_ok, "initial_built=", wr.initial_built,
    )


def test_28_adversarial_bugfix_regression_guard() raises:
    # Guard 1 (BUG 1): Sound `length(v) <op> r` — signed runtime vars & negative literals preserved;
    # non-negative float literals & guaranteed non-negative builtins squared cleanly!
    var len_src = String(
"""struct LenUniforms:
    gain: Float32
    rad: Float32
    pad0: Float32
    pad1: Float32

@uniform(0, 0)
var u: LenUniforms

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var v = Vec3(uv.x - 0.5, uv.y - 0.5, 0.25)
    var acc: Float32 = 0.0
    if length(v) < u.gain:
        acc += 0.2
    if length(v) < u.gain + 0.15:
        acc += 0.3
    if length(v) < -0.5:
        acc += 0.4
    if length(v) < 1.35:
        acc += 0.5
    if length(v) < abs(u.rad):
        acc += 0.6
    if length(v) <= saturate(u.rad):
        acc += 0.7
    return Vec4(acc, uv.x, uv.y, 1.0)
"""
    )
    var r_len = compile_mojo_shader_to_wgsl(len_src, 3)
    assert_true(r_len.ok)
    assert_equal(len(r_len.errors), 0)
    assert_true("length(v) < u.gain)" in r_len.wgsl)
    assert_true("length(v) < u.gain + 0.15)" in r_len.wgsl)
    assert_true("length(v) < -0.5)" in r_len.wgsl)
    assert_true("dot(v, v) < 1.8225" in r_len.wgsl)
    assert_true("dot(v, v) < (abs(u.rad) * abs(u.rad))" in r_len.wgsl)
    assert_true("dot(v, v) <= (saturate(u.rad) * saturate(u.rad))" in r_len.wgsl)

    # Guard 2 (BUG 2): Complete `mut` pointer lowering (`(*x)` + `&v` + forwarded ptr + `var` retained)
    var mut_src = String(
"""def bump(mut x: Float32, d: Float32):
    x = x + d

def scale_p(x: mut Float32, f: Float32):
    x = x * f

def forward_mut(mut acc: Float32, d: Float32, f: Float32):
    bump(acc, d)
    scale_p(acc, f)

def twist(mut p: Vec3, k: Float32):
    p.x = p.x + k

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var v: Float32 = uv.x
    var pv = Vec3(uv.x, uv.y, 0.5)
    bump(v, 0.25)
    forward_mut(v, 0.1, 1.5)
    twist(pv, 0.2)
    return Vec4(v, pv.x, pv.y, 1.0)
"""
    )
    var r_mut = compile_mojo_shader_to_wgsl(mut_src, 3)
    assert_true(r_mut.ok)
    assert_equal(len(r_mut.errors), 0)
    assert_true("fn bump(x: ptr<function, f32>, d: f32)" in r_mut.wgsl)
    assert_true("fn scale_p(x: ptr<function, f32>, f: f32)" in r_mut.wgsl)
    assert_true("(*x) = (*x) + d;" in r_mut.wgsl)
    assert_true("(*x) = (*x) * f;" in r_mut.wgsl)
    assert_true("bump(acc, d);" in r_mut.wgsl)
    assert_true("scale_p(acc, f);" in r_mut.wgsl)
    assert_true("(*p).x = (*p).x + k;" in r_mut.wgsl)
    assert_true("bump(&v, 0.25);" in r_mut.wgsl)
    assert_true("forward_mut(&v, 0.1, 1.5);" in r_mut.wgsl)
    assert_true("twist(&pv, 0.2);" in r_mut.wgsl)
    assert_true("var v: f32 = uv.x;" in r_mut.wgsl)
    assert_true(not ("let v" in r_mut.wgsl))
    assert_true("var pv = vec3<f32>(" in r_mut.wgsl)
    assert_true(not ("let pv" in r_mut.wgsl))

    # Guard 3 (BUG 5): Full call-graph 3-color DFS mutual & indirect recursion rejection + DAG allow
    var mutual_src = String(
"""def ping(x: Float32) -> Float32:
    if x <= 0.0:
        return 0.5
    return pong(x - 1.0)

def pong(x: Float32) -> Float32:
    if x <= 0.0:
        return 0.25
    return ping(x - 1.0)

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var v = ping(uv.x * 2.0)
    return Vec4(v, uv.y, 0.5, 1.0)
"""
    )
    var r_mut_rec = compile_mojo_shader_to_wgsl(mutual_src, 3)
    assert_true(not r_mut_rec.ok)
    var saw_mutual = False
    for ei in range(len(r_mut_rec.errors)):
        var em = r_mut_rec.errors[ei]
        if ("recursion cycle detected" in em) and ("ping" in em) and ("pong" in em):
            saw_mutual = True
            break
    assert_true(saw_mutual)

    var tri_src = String(
"""def alpha(x: Float32) -> Float32:
    return beta(x) + 0.1

def beta(x: Float32) -> Float32:
    return gamma(x) + 0.2

def gamma(x: Float32) -> Float32:
    return alpha(x) + 0.3

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var v = alpha(uv.x)
    return Vec4(v, uv.y, 0.5, 1.0)
"""
    )
    var r_tri = compile_mojo_shader_to_wgsl(tri_src, 3)
    assert_true(not r_tri.ok)
    var saw_tri = False
    for ei in range(len(r_tri.errors)):
        var em = r_tri.errors[ei]
        if ("recursion cycle detected" in em) and ("alpha" in em) and ("beta" in em) and ("gamma" in em):
            saw_tri = True
            break
    assert_true(saw_tri)

    var dag_src = String(
"""def leaf(x: Float32) -> Float32:
    return x * 0.5 + 0.1

def left_br(x: Float32) -> Float32:
    return leaf(x) + 0.2

def right_br(x: Float32) -> Float32:
    return leaf(x) * 1.5

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var a = left_br(uv.x)
    var b = right_br(uv.y)
    return Vec4(a, b, a + b, 1.0)
"""
    )
    var r_dag = compile_mojo_shader_to_wgsl(dag_src, 3)
    assert_true(r_dag.ok)
    assert_equal(len(r_dag.errors), 0)

    print(
        "[PASS] Test 28 Adversarial Bug-Fix Regression Guard | sound_length=OK mut_ptr_lower=OK mutual_3cycle_blocked=OK dag_ok=True"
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
    test_9_post_strength_folding_clean_loops_and_fma()
    test_10_dead_consts_identities_and_auto_pack()
    test_11_uniform_bytes_propagation_and_spirv_emit()
    test_12_fast_math_comptime_branches_dead_stores_and_texture_pbr()
    test_13_workgroup_reduce_and_gpu_occupancy_profile()
    test_14_nested_loops_shadowing_and_ssa_safety()
    test_15_full_4_preset_cross_target_wgsl_spirv_matrix()
    test_16_negative_safety_corpus_and_edge_resilience()
    test_17_full_body_spirv_1_5_all_4_presets()
    test_18_typed_ast_methods_generics_nested_structs_and_source_map()
    test_19_typed_host_bindings_ts_and_mojo()
    test_20_mesh_3d_subgroups_and_storage_texture()
    test_bitcast_compound_assign_exponent_and_range_step()
    test_21_real_vulkan_hardware_spv_execution()
    test_22_unified_ssa_ir_gvn_dce_uniformity_and_multi_inline()
    test_23_spirv_matrix_subgroups_storage_tex_and_switch()
    test_24_multi_file_shader_linker_treeshake_and_incremental_cache()
    test_25_match_switch_depth_shadow_and_mut_params()
    test_26_real_vulkan_graphics_offscreen_render()
    test_27_active_ssa_ir_codegen_and_inotify_watch()
    test_28_adversarial_bugfix_regression_guard()
    print("=== ALL 28 PURE-MOJO -> WGSL & SPIR-V PARITY TESTS PASSED (ZERO WARNINGS) ===")
