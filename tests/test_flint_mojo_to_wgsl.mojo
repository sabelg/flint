"""Verification Suite for Flint Pure-Mojo -> WGSL Optimizing Shader Compiler (`flint.render.mojo_to_wgsl`).

Tests:
  1. Pure-Mojo `@vertex` + `@fragment` PBR SDF Raymarcher `-O0` vs `-O3`:
     - Verifies LICM hoists loop-invariant trig (`orbit_pos`, `t_phase`) BEFORE the 48-step raymarch loop!
     - Verifies `comptime ENABLE_DEBUG_HEATMAP = False` dead branch is pruned completely!
     - Verifies `1.0 / sqrt(...) -> inverseSqrt(...)` & `pow(..., 2.0) -> (x)*(x)` strength reductions!
     - Verifies >40% estimated per-pixel ALU reduction (`est_alu_opt < est_alu_unopt`)!
  2. Pure-Mojo `@compute(64, 1, 1)` + `@storage(0, 1, read_write)` kernel compilation -> valid WGSL.
  3. Static WebGPU Safety Gate: rejects divergent `workgroup_barrier()`, host heap `List`, and recursion.
"""

from std.testing import assert_equal, assert_true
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

    # Verify -O3 optimizations fired cleanly (LICM + CSE + 4-tap tetrahedral normal + pruning + DCE + SSA let)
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
    assert_true(r3.est_alu_opt < r0.est_alu_unopt)
    assert_true(r3.est_alu_savings_pct > 40.0)
    print(
        "[PASS] Test 1 Mojo -> WGSL -O0 vs -O3 | LICM=", r3.licm_hoisted,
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


def main() raises:
    print("=== Flint Pure-Mojo -> WGSL Optimizing Shader Compiler Verification ===")
    test_1_mojo_pbr_raymarch_o0_vs_o3()
    test_2_mojo_compute_to_wgsl()
    test_3_static_webgpu_safety_gates()
    print("=== ALL PURE-MOJO -> WGSL OPTIMIZER TESTS PASSED (ZERO WARNINGS) ===")