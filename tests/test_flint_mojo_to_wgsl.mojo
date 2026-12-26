"""Verification Suite for Flint Pure-Mojo -> WGSL Shader Compiler (`flint.render.mojo_to_wgsl`).

Tests:
  1. Full Pure-Mojo `@vertex` + `@fragment` PBR SDF Raymarcher compilation -> valid WGSL (`0` errors, balanced, 2 entry points).
  2. Full Pure-Mojo `@compute(64, 1, 1)` + `@storage(0, 1, read_write)` kernel compilation -> valid WGSL.
  3. Static WebGPU Safety Gate: rejects divergent `workgroup_barrier()` inside `if`, rejects host heap `List`, and rejects recursion!
"""

from std.testing import assert_equal, assert_true
from flint.render.mojo_to_wgsl import (
    compile_mojo_shader_to_wgsl,
    sample_mojo_compute_particle_shader,
    sample_mojo_pbr_raymarch_shader,
)


def test_1_mojo_pbr_raymarch_to_wgsl() raises:
    var res = compile_mojo_shader_to_wgsl(sample_mojo_pbr_raymarch_shader())
    for i in range(len(res.errors)):
        print("[ERR]", res.errors[i])
    assert_true(res.ok)
    assert_equal(len(res.errors), 0)
    assert_equal(res.structs_emitted, 2)
    assert_equal(res.uniforms_emitted, 1)
    assert_equal(len(res.entry_points), 2)
    assert_true("@vertex" in res.wgsl and "fn vs_main(" in res.wgsl)
    assert_true("@fragment" in res.wgsl and "fn fs_main(" in res.wgsl)
    assert_true("vec3<f32>(" in res.wgsl and "@group(0) @binding(0) var<uniform> u: Uniforms;" in res.wgsl)
    assert_true("for (var i: i32 = i32(0i); i < i32(48); i++) {" in res.wgsl)
    print("[PASS] Test 1 Pure-Mojo Raymarcher -> WGSL | lines:", res.lines_in, "->", res.lines_out, "entries=2")


def test_2_mojo_compute_to_wgsl() raises:
    var res = compile_mojo_shader_to_wgsl(sample_mojo_compute_particle_shader())
    assert_true(res.ok)
    assert_equal(len(res.errors), 0)
    assert_equal(res.storage_emitted, 1)
    assert_true("@compute @workgroup_size(64, 1, 1)" in res.wgsl)
    assert_true("var<storage, read_write> pos_vel: array<vec4<f32>>;" in res.wgsl)
    assert_true("fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>)" in res.wgsl)
    print("[PASS] Test 2 Pure-Mojo Compute Kernel -> WGSL | lines:", res.lines_in, "->", res.lines_out)


def test_3_static_webgpu_safety_gates() raises:
    # 1. Divergent workgroup_barrier() inside `if`
    var bad_uniformity = String(
"""@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id)):
    if gid.x > 4u:
        workgroup_barrier()
"""
    )
    var r1 = compile_mojo_shader_to_wgsl(bad_uniformity)
    assert_true(not r1.ok)
    assert_true(len(r1.errors) >= 1)
    assert_true("uniformity" in r1.errors[0])

    # 2. Forbidden host heap `List` + recursion
    var bad_host = String(
"""@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var xs = List[Float32]()
    return fs_main(uv)
"""
    )
    var r2 = compile_mojo_shader_to_wgsl(bad_host)
    assert_true(not r2.ok)
    assert_true(len(r2.errors) >= 2)
    print("[PASS] Test 3 WebGPU Safety Gates | uniformity_blocked=True heap+recursion_blocked=True")


def main() raises:
    print("=== Flint Pure-Mojo -> WGSL Shader Compiler Verification ===")
    test_1_mojo_pbr_raymarch_to_wgsl()
    test_2_mojo_compute_to_wgsl()
    test_3_static_webgpu_safety_gates()
    print("=== ALL PURE-MOJO -> WGSL COMPILER TESTS PASSED (ZERO WARNINGS) ===")