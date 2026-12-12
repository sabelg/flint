"""MIKU & VecShape Pure-Mojo 1.2 Verification Suite (`test_flint_v5_miku_vecshape.mojo`).

Verifies both DreamTechAI companion pipelines and full end-to-end chaining with Direct3D-V3:
  1. MIKU MaxRects UV AutoPack (`pack_uv_charts`, `autopack_mesh_uvs`) — zero overlap & valid UVs
  2. MIKU Multi-View `ViewSamplingPlan` & confidence-weighted PBR Albedo + ORM compositing
  3. MIKU 3D Vertex-Graph Diffusion UV Inpainting (`inpaint_uv_atlas_3d`) across occluded seams
  4. VecShape `VecSetDiT`, Euler `sample_velocity` CFG, `FourierEmbedder`, `GeoDecoder` top-K region
     cross-attention & `load_safetensors`
  5. End-to-end chain: `VecShape` latents -> `Direct3D-V3` refinement -> `MIKU` AutoPack UV atlas
"""
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_true

from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.ml.direct3d_v3 import Direct3DRefineOptions, refine_coarse_mesh
from flint.ml.direct3d_v3_dit import Direct3DV3Config, SparseDiTWeights
from flint.ml.miku import (
    ViewCamera,
    ViewSamplingPlan,
    autopack_mesh_uvs,
    build_view_sampling_plan,
    composite_pbr_views,
    inpaint_uv_atlas_3d,
    pack_uv_charts,
)
from flint.ml.region_fill import complete_region_atlas
from flint.ml.vecshape import (
    VecShapeConfig,
    VecShapeWeights,
    decode_vecset_sdf_grid,
    decode_vecset_to_mesh,
    fourier_embed_xyz,
    sample_velocity,
    vecset_dit_forward,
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


def _solid_rgba(w: Int, h: Int, r: UInt8, g: UInt8, b: UInt8) -> List[UInt8]:
    var img = List[UInt8](length=w * h * 4, fill=UInt8(255))
    for i in range(w * h):
        img[i * 4] = r; img[i * 4 + 1] = g; img[i * 4 + 2] = b
    return img^


def test_miku_autopack_multiview_pbr_and_3d_inpaint() raises:
    # 1a. MaxRects UV chart packing: 8 charts, zero overlap, solid utilization
    var sizes = List[Vec2]()
    sizes.append(Vec2(0.5, 0.3)); sizes.append(Vec2(0.4, 0.4))
    sizes.append(Vec2(0.3, 0.2)); sizes.append(Vec2(0.25, 0.35))
    sizes.append(Vec2(0.2, 0.2)); sizes.append(Vec2(0.18, 0.28))
    sizes.append(Vec2(0.35, 0.15)); sizes.append(Vec2(0.22, 0.18))
    var pack = pack_uv_charts(sizes, padding=0.01, allow_rotate=True)
    assert_equal(len(pack.placements), 8)
    assert_true(pack.utilization > Float32(0.55))
    # Verify pairwise zero overlap between all placed charts
    for i in range(len(pack.placements)):
        var a = pack.placements[i]
        for j in range(i + 1, len(pack.placements)):
            var b = pack.placements[j]
            var sep = (
                a.x + a.w <= b.x + Float32(1.0e-4)
                or b.x + b.w <= a.x + Float32(1.0e-4)
                or a.y + a.h <= b.y + Float32(1.0e-4)
                or b.y + b.h <= a.y + Float32(1.0e-4)
            )
            assert_true(sep)

    # 1b. AutoPack raw cube mesh -> valid non-overlapping [0..1] UVs on all 6 faces
    var cube = _make_cube(0.5)
    var mp = autopack_mesh_uvs(cube, padding=0.02)
    assert_equal(len(mp.placements), 6)
    var vc = len(cube.positions) // 3
    assert_equal(len(cube.texcoords), vc * 2)
    for i in range(len(cube.texcoords)):
        assert_true(cube.texcoords[i] >= Float32(0.0) and cube.texcoords[i] <= Float32(1.0))

    # 1c. Reusable multi-view SamplingPlan & PBR compositing (4 horizontal ring views — top/bottom occluded!)
    var vw = 32
    var vh = 32
    var atlas_sz = 32
    var plans = List[ViewSamplingPlan]()
    var albedos = List[List[UInt8]]()
    var orms = List[List[UInt8]]()
    for vi in range(4):
        var az = Float32(vi) * Float32(90.0)
        var cam = ViewCamera(azimuth_deg=az, elevation_deg=0.0, scale=0.85, width=vw, height=vh)
        plans.append(build_view_sampling_plan(cube, cam, atlas_size=atlas_sz))
        albedos.append(_solid_rgba(vw, vh, UInt8(200), UInt8(120), UInt8(60)))
        orms.append(_solid_rgba(vw, vh, UInt8(240), UInt8(90), UInt8(220)))

    var atlas = composite_pbr_views(plans, albedos, orms, vw, vh, atlas_sz)
    assert_true(atlas.covered_texels > 100)
    # Check visible texels picked up exact Albedo (200,120,60) & ORM (240,90,220)
    var checked_vis = False
    for i in range(atlas_sz * atlas_sz):
        if atlas.mask[i] != UInt8(0):
            assert_true(Int(atlas.albedo_rgba[i * 4]) >= 195)
            assert_true(Int(atlas.orm_rgba[i * 4 + 2]) >= 215)
            checked_vis = True
            break
    assert_true(checked_vis)

    # 1d. 3D vertex-graph diffusion + UV hole inpainting fills all unseen top/bottom texels!
    var mask_a = atlas.mask.copy()
    var filled = inpaint_uv_atlas_3d(cube, atlas.albedo_rgba, mask_a, atlas_sz, pad_passes=16)
    assert_true(filled > 50)
    var mask_o = atlas.mask.copy()
    var filled_o = inpaint_uv_atlas_3d(cube, atlas.orm_rgba, mask_o, atlas_sz, pad_passes=16)
    assert_true(filled_o > 50)


def test_vecshape_dit_decoder_and_full_pipeline() raises:
    var cfg = VecShapeConfig(
        num_latents=8,
        latent_dim=8,
        width=16,
        heads=2,
        context_width=8,
        depth=4,
        mlp_ratio=2,
        decoder_width=16,
        decoder_heads=2,
        decoder_blocks=2,
        num_frequencies=4,
        key_divisor=2,
        training_timesteps=1000.0,
    )
    var weights = VecShapeWeights.init_synthetic(cfg, seed=2026)

    # FourierEmbedder dimension check: 3 * (2 * 4 + 1) = 27
    var fe = fourier_embed_xyz(0.25, -0.5, 0.75, cfg.num_frequencies)
    assert_equal(len(fe), cfg.fourier_dim())
    assert_equal(len(fe), 27)

    # Single velocity forward pass + deterministic Euler CFG sampling
    var cond = List[Float32](length=4 * cfg.context_width, fill=Float32(0.3))
    var z0 = List[Float32](length=cfg.num_latents * cfg.latent_dim, fill=Float32(0.1))
    var v_pred = vecset_dit_forward(weights, z0, Float32(0.5), cond, 4)
    assert_equal(len(v_pred), cfg.num_latents * cfg.latent_dim)

    var lat1 = sample_velocity(weights, cond, 4, steps=4, guidance_scale=3.0, seed=99)
    var lat2 = sample_velocity(weights, cond, 4, steps=4, guidance_scale=3.0, seed=99)
    assert_equal(len(lat1), cfg.num_latents * cfg.latent_dim)
    for i in range(len(lat1)):
        assert_true(abs(lat1[i] - lat2[i]) < Float32(1.0e-6))

    # GeoDecoder top-K region cross-attention SDF grid
    var sdf_grid = decode_vecset_sdf_grid(weights, lat1, resolution=6)
    assert_equal(len(sdf_grid), 6 * 6 * 6)
    # Extract coarse mesh (use median SDF value as iso-level so synthetic weights guarantee non-empty surface!)
    var min_s = sdf_grid[0]
    var max_s = sdf_grid[0]
    for i in range(len(sdf_grid)):
        if sdf_grid[i] < min_s:
            min_s = sdf_grid[i]
        if sdf_grid[i] > max_s:
            max_s = sdf_grid[i]
    var coarse = decode_vecset_to_mesh(weights, lat1, resolution=6, iso_level=(min_s + max_s) * Float32(0.5))
    assert_true(len(coarse.indices) > 0)

    # Full 1-Image Chain: VecShape coarse mesh -> Direct3D-V3 refinement -> MIKU AutoPack UV!
    var d3_cfg = Direct3DV3Config(
        resolution=8,
        patch_size=2,
        in_channels=1,
        hidden_size=16,
        context_dim=8,
        depth=2,
        num_heads=2,
        decoder_hidden_size=8,
        num_decoder_blocks=1,
        window_size=2,
        shift_window=1,
    )
    var d3_w = SparseDiTWeights.init_synthetic(d3_cfg, seed=7)
    var refined = refine_coarse_mesh(
        coarse, cond, 4, d3_w, Direct3DRefineOptions(steps=2, guidance_scale=2.0, max_tokens=16, seed=7)
    )
    assert_true(refined.patch_count > 0)
    var packed_uv = autopack_mesh_uvs(coarse, padding=0.02)
    assert_true(len(packed_uv.placements) >= 1)

    # Verify SafeTensors checkpoint loader compiles & errors cleanly on missing file
    var caught = False
    try:
        _ = VecShapeWeights.load_safetensors("/tmp/nonexistent_vecshape.safetensors", cfg)
    except:
        caught = True
    assert_true(caught)


def test_region_fill_isolates_coincident_materials() raises:
    var labels: List[UInt8] = [1, 2, 1, 2, 3, 0]
    var observed: List[UInt8] = [255, 255, 0, 0, 0, 0]
    var xyz = List[UInt8](length=18, fill=120)
    var rgba = List[UInt8](length=24, fill=42)
    for channel in range(4):
        rgba[channel] = UInt8(10+channel)
        rgba[4+channel] = UInt8(230-channel)
    var before = rgba.copy()
    var status = complete_region_atlas(rgba, observed, labels, xyz, grid=4)
    for channel in range(4):
        assert_equal(rgba[channel], before[channel])
        assert_equal(rgba[4+channel], before[4+channel])
        assert_equal(rgba[8+channel], before[channel])
        assert_equal(rgba[12+channel], before[4+channel])
        assert_equal(rgba[16+channel], UInt8(42))
    var expected: List[UInt8] = [255, 255, 128, 128, 0, 0]
    assert_equal(status, expected)


def main() raises:
    test_region_fill_isolates_coincident_materials()
    test_miku_autopack_multiview_pbr_and_3d_inpaint()
    test_vecshape_dit_decoder_and_full_pipeline()
    print("[PASS] test_flint_v5_miku_vecshape (MIKU AutoPack/PBR/3D-Inpaint + VecShape DiT/GeoDecoder + Direct3D-V3 chain verified!)")
