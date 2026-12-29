"""Direct3D-V3 Pure-Mojo 1.2 Native Voxel Diffusion Verification Suite (`test_flint_v5_direct3d_v3.mojo`).

Verifies every component of Flint's MIT-clean Direct3D-V3 port:
  1. Pure-Mojo coarse mesh sparse patch voxelization & `max_tokens` auto-scaling
  2. Exact 3D shifted-window sparse attention partitioning (`calc_window_partition`)
  3. Watertight edge-deduplicated `sparse_marching_cubes` on analytic sphere SDF patches
  4. Pure-Mojo boundary hole detection & repair (`fill_mesh_holes`)
  5. Latent-free `SparseDiT` + `PixelAttentionDecoder` forward pass & `sample_x0` CFG sampler
  6. End-to-end commercial-safe `refine_coarse_mesh` pipeline (+ optional QEM retopo integration)
"""
from std.collections import List
from std.math import abs, sqrt
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.model import NativeMesh
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.core.math import Vec3
from flint.ml.direct3d_v3 import Direct3DRefineOptions, refine_coarse_mesh
from flint.ml.direct3d_v3_dit import (
    Direct3DV3Config,
    GpuSparseDiTRunner,
    SparseDiTWeights,
    sample_x0,
    sample_x0_gpu,
    sparse_dit_forward,
    sparse_dit_forward_gpu,
)
from flint.ml.direct3d_v3_sparse import (
    PatchCoord,
    calc_window_partition,
    fill_mesh_holes,
    sparse_marching_cubes,
    voxelize_mesh_to_patches,
)


def _make_cube(half: Float32 = 0.5) -> NativeMesh:
    var m = NativeMesh()
    var pts = List[Vec3]()
    pts.append(Vec3(-half, -half, -half)); pts.append(Vec3(half, -half, -half))
    pts.append(Vec3(half, half, -half));   pts.append(Vec3(-half, half, -half))
    pts.append(Vec3(-half, -half, half));  pts.append(Vec3(half, -half, half))
    pts.append(Vec3(half, half, half));    pts.append(Vec3(-half, half, half))
    for i in range(8):
        m.positions.append(pts[i].x); m.positions.append(pts[i].y); m.positions.append(pts[i].z)
    var idx = List[Int]()
    idx.append(0); idx.append(2); idx.append(1); idx.append(0); idx.append(3); idx.append(2)
    idx.append(4); idx.append(5); idx.append(6); idx.append(4); idx.append(6); idx.append(7)
    idx.append(0); idx.append(1); idx.append(5); idx.append(0); idx.append(5); idx.append(4)
    idx.append(2); idx.append(3); idx.append(7); idx.append(2); idx.append(7); idx.append(6)
    idx.append(0); idx.append(4); idx.append(7); idx.append(0); idx.append(7); idx.append(3)
    idx.append(1); idx.append(2); idx.append(6); idx.append(1); idx.append(6); idx.append(5)
    m.indices = idx^
    return m^


def test_sparse_voxelization_and_window_partition() raises:
    var cube = _make_cube(0.6)
    var patches = voxelize_mesh_to_patches(cube, resolution=16, patch_size=4, max_tokens=256)
    assert_true(len(patches) > 0)
    assert_true(len(patches) <= 64)

    # Test max_tokens auto-scaling cap
    var capped = voxelize_mesh_to_patches(cube, resolution=16, patch_size=4, max_tokens=16)
    assert_true(len(capped) > 0)
    assert_true(len(capped) <= 16)

    # Verify calc_window_partition builds an exact bijection (fwd/bwd inverse permutation)
    var p0 = calc_window_partition(patches, window_size=2, shift_window=0)
    var p1 = calc_window_partition(patches, window_size=2, shift_window=1)
    assert_equal(len(p0.fwd_indices), len(patches))
    assert_equal(len(p0.bwd_indices), len(patches))
    var total_len = 0
    for i in range(len(p0.window_lens)):
        total_len += p0.window_lens[i]
    assert_equal(total_len, len(patches))
    for i in range(len(patches)):
        assert_equal(p0.fwd_indices[p0.bwd_indices[i]], i)
        assert_equal(p1.fwd_indices[p1.bwd_indices[i]], i)


def test_sparse_marching_cubes_watertight_sphere() raises:
    # Build sparse 4^3 SDF patches around an analytic sphere inside a 16^3 voxel grid
    var res = 16
    var ps = 4
    var grid = res // ps
    var patches = List[PatchCoord]()
    var sdfs = List[Float32]()
    var center = Float32(res - 1) * Float32(0.5)
    var radius = Float32(4.6)

    for px in range(grid):
        for py in range(grid):
            for pz in range(grid):
                # Include all patches whose voxels are near the sphere shell or interior
                var p_vals = List[Float32](capacity=ps * ps * ps)
                var near_surf = False
                for lx in range(ps):
                    for ly in range(ps):
                        for lz in range(ps):
                            var dx = Float32(px * ps + lx) - center
                            var dy = Float32(py * ps + ly) - center
                            var dz = Float32(pz * ps + lz) - center
                            var d = sqrt(dx * dx + dy * dy + dz * dz) - radius
                            p_vals.append(d)
                            if abs(d) < Float32(3.0):
                                near_surf = True
                if near_surf:
                    patches.append(PatchCoord(0, px, py, pz))
                    for k in range(len(p_vals)):
                        sdfs.append(p_vals[k])

    var mesh = sparse_marching_cubes(sdfs, patches, res, ps, mc_threshold=0.0)
    var st = inspect_mesh_topology(mesh)
    assert_true(st.faces > 100)
    assert_true(st.vertices > 50)
    assert_equal(st.boundary_edges, 0)
    assert_equal(st.non_manifold_edges, 0)
    assert_true(st.watertight)

    # Every extracted vertex must lie tightly on the analytic sphere radius (~4.6 / 15 = 0.3067)
    var exp_r = radius / Float32(res - 1)
    for v in range(st.vertices):
        var vx = mesh.positions[v * 3]
        var vy = mesh.positions[v * 3 + 1]
        var vz = mesh.positions[v * 3 + 2]
        var r = sqrt(vx * vx + vy * vy + vz * vz)
        assert_true(abs(r - exp_r) < Float32(0.04))


def test_fill_mesh_holes_closes_open_cube() raises:
    var open_cube = _make_cube(0.5)
    # Remove the top face (2 triangles -> 4-edge open square hole!)
    for _ in range(6):
        _ = open_cube.indices.pop()
    var st_before = inspect_mesh_topology(open_cube)
    assert_false(st_before.watertight)
    assert_equal(st_before.boundary_edges, 4)

    var added = fill_mesh_holes(open_cube)
    assert_equal(added, 4)  # Centroid fan fills 4-edge hole with 4 triangles
    var st_after = inspect_mesh_topology(open_cube)
    assert_true(st_after.watertight)
    assert_equal(st_after.boundary_edges, 0)


def test_sparse_dit_forward_x0_sampler_and_end_to_end() raises:
    # Compact architectural config mirroring exact Direct3D-V3 SparseDiT + PixelAttentionDecoder layout
    var cfg = Direct3DV3Config(
        resolution=8,
        patch_size=2,
        in_channels=1,
        hidden_size=16,
        context_dim=8,
        depth=4,
        num_heads=2,
        decoder_hidden_size=8,
        num_decoder_blocks=2,
        window_size=2,
        shift_window=1,
        time_factor=1000.0,
        qk_norm=True,
    )
    var weights = SparseDiTWeights.init_synthetic(cfg, seed=2026)

    var patches = List[PatchCoord]()
    patches.append(PatchCoord(0, 1, 1, 1))
    patches.append(PatchCoord(0, 2, 1, 1))
    patches.append(PatchCoord(0, 1, 2, 1))
    patches.append(PatchCoord(0, 2, 2, 1))

    var x = List[Float32](length=len(patches) * cfg.patch_dim(), fill=Float32(0.1))
    var cond = List[Float32](length=4 * cfg.context_dim, fill=Float32(0.25))

    # Single forward pass produces exact [N_patches * patch_size^3] clamped in [-1, 1]
    var pred = sparse_dit_forward(weights, x, patches, Float32(0.5), cond, 4)
    assert_equal(len(pred), len(patches) * cfg.patch_dim())
    for i in range(len(pred)):
        assert_true(pred[i] >= Float32(-1.0) and pred[i] <= Float32(1.0))

    # Persistent GPU runner forward + x0 sampler matches CPU reference with zero intermediate host roundtrips
    var gpu_runner = GpuSparseDiTRunner(use_gpu=True)
    gpu_runner.rt.reset_counters()
    var pred_gpu = sparse_dit_forward_gpu(gpu_runner, weights, x, patches, Float32(0.5), cond, 4)
    assert_equal(len(pred_gpu), len(pred))
    for i in range(len(pred)):
        assert_true(abs(pred_gpu[i] - pred[i]) < Float32(1.0e-3))
    if gpu_runner.has_gpu():
        # Strictly 2 input uploads (x_latents, cond_tokens — t_sin generated on GPU!) and 1 final download!
        assert_equal(gpu_runner.rt.host_uploads, 2)
        assert_equal(gpu_runner.rt.host_downloads, 1)
        assert_true(gpu_runner.gpu_resident_ops > 20)
        assert_true(len(gpu_runner.rt.win_table_cache) >= 2, "Window partition tables must be cached by integer key")

    # 100% GPU-resident multi-step CFG x0 sampler: ZERO per-step host uploads/downloads!
    gpu_runner.rt.reset_counters()
    var s_gpu = sample_x0_gpu(gpu_runner, weights, patches, cond, 4, steps=3, guidance_scale=2.0, seed=42)
    assert_equal(len(s_gpu), len(patches) * cfg.patch_dim())
    if gpu_runner.has_gpu():
        # Strictly 3 initial uploads (latents, cond, uncond) and 1 final download across ALL 3 CFG steps!
        assert_equal(gpu_runner.rt.host_uploads, 3)
        assert_equal(gpu_runner.rt.host_downloads, 1)
        assert_true(gpu_runner.gpu_resident_ops > 100)

    # Multi-step x0-prediction CFG sampler runs deterministically
    var s1 = sample_x0(weights, patches, cond, 4, steps=3, guidance_scale=4.0, seed=42)
    var s2 = sample_x0(weights, patches, cond, 4, steps=3, guidance_scale=4.0, seed=42)
    assert_equal(len(s1), len(patches) * cfg.patch_dim())
    for i in range(len(s1)):
        assert_true(abs(s1[i] - s2[i]) < Float32(1.0e-6))

    # End-to-end coarse mesh refinement pipeline (+ retopo integration!)
    var coarse = _make_cube(0.5)
    var res = refine_coarse_mesh(
        coarse,
        cond,
        4,
        weights,
        Direct3DRefineOptions(steps=2, guidance_scale=2.0, max_tokens=16, target_game_faces=24, seed=7),
    )
    assert_true(res.patch_count > 0)
    assert_true(res.to_json(compact=True).find("\"patches\":").or_else(-1) >= 0)

    # Verify SafeTensors checkpoint loader compiles & surfaces clean error on missing path
    var caught_missing = False
    try:
        _ = SparseDiTWeights.load_safetensors("/tmp/nonexistent_direct3d_v3.safetensors", cfg)
    except:
        caught_missing = True
    assert_true(caught_missing)


def main() raises:
    test_sparse_voxelization_and_window_partition()
    test_sparse_marching_cubes_watertight_sphere()
    test_fill_mesh_holes_closes_open_cube()
    test_sparse_dit_forward_x0_sampler_and_end_to_end()
    print("[PASS] test_flint_v5_direct3d_v3 (sparse voxelize, window partition, watertight sparse MC, hole fill, SparseDiT & x0 sampler verified!)")
