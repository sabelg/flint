"""Flint v5 Regression Suite: Pure-Mojo Virtual-Mesh DAG, 3D-Hilbert `.flvm` Packer & Streaming Arena."""
from std.collections import Dict, List
from std.math import abs, sqrt
from std.testing import assert_equal, assert_true

from flint.assets.virtual_mesh_dag import (
    build_virtual_mesh_dag,
    validate_virtual_mesh_dag,
)
from flint.assets.virtual_mesh_pack import (
    FLVM_PAGE_BYTES,
    decode_flvm_cluster_range,
    decode_oct_snorm8,
    encode_oct_snorm8,
    hilbert3d_encode,
    pack_flvm,
    parse_flvm_toc,
)
from flint.core.math import Vec3
from flint.procedural.shapes import sphere, torus
from flint.render.virtual_mesh_stream import (
    VirtualCamera,
    VirtualMeshArena,
    evaluate_virtual_mesh_cut,
)


def test_virtual_mesh_dag_and_fem_l2_normals() raises:
    var mesh = sphere(Float32(1.0), 24, True)
    assert_true(len(mesh.indices) // 3 >= 500)

    var dag = build_virtual_mesh_dag(mesh, 32, 4, 6)
    var val = validate_virtual_mesh_dag(dag)
    assert_true(val[0], "DAG validation failed: " + val[1])
    assert_true(dag.max_lod >= 2, "Expected multi-level DAG (max_lod >= 2), got " + String(dag.max_lod))
    assert_true(len(dag.groups) >= 2, "Expected multiple cluster groups")
    assert_true(len(dag.root_cluster_ids) >= 1)

    # Verify FEM L2 projected normals on coarse clusters stay aligned with unit sphere outward radial normal
    var dot_sum = Float64(0.0)
    var dot_cnt = 0
    for i in range(len(dag.clusters)):
        ref c = dag.clusters[i]
        if c.lod_level == 0:
            continue
        var nv = c.vertex_count()
        for vi in range(nv):
            var p = Vec3(c.positions[vi * 3], c.positions[vi * 3 + 1], c.positions[vi * 3 + 2])
            var n = Vec3(c.normals[vi * 3], c.normals[vi * 3 + 1], c.normals[vi * 3 + 2])
            var pl = sqrt(p.x * p.x + p.y * p.y + p.z * p.z)
            var nl = sqrt(n.x * n.x + n.y * n.y + n.z * n.z)
            assert_true(nl > Float32(0.95) and nl < Float32(1.05), "Projected normal must be unit length")
            if pl > Float32(0.1):
                var d = (p.x * n.x + p.y * n.y + p.z * n.z) / (pl * nl)
                dot_sum += Float64(d)
                dot_cnt += 1
    assert_true(dot_cnt > 0)
    var mean_dot = dot_sum / Float64(dot_cnt)
    assert_true(mean_dot > 0.85, "FEM L2 projected normals drifted from sphere outward normals: " + String(mean_dot))


def test_hilbert3d_oct_normals_and_flvm_pack_roundtrip() raises:
    # 1. Exact bijectivity of 3D Hilbert curve on [0..7]^3 (512 points -> 512 unique indices in [0..511])
    var seen = Dict[UInt64, Int]()
    for z in range(8):
        for y in range(8):
            for x in range(8):
                var h = hilbert3d_encode(x, y, z, 3)
                assert_true(h < UInt64(512), "Hilbert key out of range")
                assert_true(not (h in seen), "Hilbert key collision")
                seen[h] = 1
    assert_equal(len(seen), 512)

    # 2. Octahedral snorm8x2 normal round-trip accuracy across cardinal & diagonal directions
    var dirs = List[Vec3]()
    dirs.append(Vec3(1.0, 0.0, 0.0))
    dirs.append(Vec3(-1.0, 0.0, 0.0))
    dirs.append(Vec3(0.0, 1.0, 0.0))
    dirs.append(Vec3(0.0, -1.0, 0.0))
    dirs.append(Vec3(0.0, 0.0, 1.0))
    dirs.append(Vec3(0.0, 0.0, -1.0))
    dirs.append(Vec3(0.57735026, 0.57735026, 0.57735026))
    dirs.append(Vec3(-0.57735026, 0.57735026, -0.57735026))
    dirs.append(Vec3(0.26726124, -0.53452248, -0.80178373))
    for i in range(len(dirs)):
        var enc = encode_oct_snorm8(dirs[i])
        var dec = decode_oct_snorm8(enc[0], enc[1])
        var d = dirs[i].x * dec.x + dirs[i].y * dec.y + dirs[i].z * dec.z
        assert_true(d > Float32(0.995), "Octahedral normal decode dot too low: " + String(d))

    # 3. Full .flvm pack -> parse_flvm_toc -> decode_flvm_cluster_range round-trip
    var mesh = sphere(Float32(1.0), 20, True)
    var dag = build_virtual_mesh_dag(mesh, 32, 4, 5)
    var flvm = pack_flvm(dag)
    assert_equal(len(flvm) % FLVM_PAGE_BYTES, 0)
    assert_equal(Int(flvm[0]), 70)  # 'F'
    assert_equal(Int(flvm[1]), 76)  # 'L'
    assert_equal(Int(flvm[2]), 86)  # 'V'
    assert_equal(Int(flvm[3]), 77)  # 'M'

    var parsed = parse_flvm_toc(flvm)
    assert_true(parsed[0], "Failed to parse packed .flvm TOC")
    ref toc = parsed[1]
    assert_equal(len(toc.entries), len(dag.clusters))
    assert_equal(toc.page_size, FLVM_PAGE_BYTES)
    assert_equal(toc.total_bytes, len(flvm))
    assert_equal(toc.payload_offset % FLVM_PAGE_BYTES, 0)

    # Decode every cluster range and check 14-bit quantization accuracy against original DAG cluster
    for k in range(len(toc.entries)):
        ref ent = toc.entries[k]
        var dec = decode_flvm_cluster_range(flvm, ent)
        assert_true(dec[0], "Cluster range decode failed at toc idx " + String(k))
        ref orig = dag.clusters[ent.cluster_id]
        assert_equal(len(dec[1]), len(orig.positions))
        assert_equal(len(dec[2]), len(orig.normals))
        assert_equal(len(dec[3]), len(orig.indices))
        for p_i in range(len(orig.positions)):
            assert_true(abs(dec[1][p_i] - orig.positions[p_i]) < Float32(5e-3), "14-bit quantized position error too large")
        for idx_i in range(len(orig.indices)):
            assert_equal(dec[3][idx_i], orig.indices[idx_i])


def test_bounded_arena_lru_ghost_bypass_and_range_coalescing() raises:
    var mesh = sphere(Float32(1.0), 28, True)
    var dag = build_virtual_mesh_dag(mesh, 32, 4, 6)
    var flvm = pack_flvm(dag)
    var parsed = parse_flvm_toc(flvm)
    assert_true(parsed[0])
    ref toc = parsed[1]

    # Tight budget (24 KB = 6 pages) to exercise both ghost-bypass AND O(1) LRU eviction!
    var arena = VirtualMeshArena(len(toc.entries), 24)
    arena.pin_roots(toc)
    assert_true(arena.used_pages >= 1)
    assert_true(arena.used_pages <= arena.max_pages)

    # Close-up camera requests fine LOD0 clusters (most non-resident initially)
    var cam_close = VirtualCamera.perspective(Vec3(0.0, 0.0, 2.2), Float32(60.0), 1080, Float32(1.0))
    var cut1 = evaluate_virtual_mesh_cut(toc, arena, cam_close, 1)
    assert_true(len(cut1.draw_toc_indices) > 0, "Ghost-bypass must never leave empty/hole draw list")
    assert_true(cut1.ghost_fallback_count > 0, "Cold cache close-up must trigger ghost-bypass fallback")
    assert_true(len(cut1.missing_toc_indices) > 0, "Cold cache close-up must report missing fine clusters")
    assert_true(len(cut1.range_requests) > 0)
    assert_true(
        len(cut1.range_requests) < len(cut1.missing_toc_indices),
        "Hilbert-ordered byte-range coalescing must merge adjacent missing clusters",
    )

    # Stream ranges with generous budget (256 KB) and confirm frame 2 refines smoothly
    var arena_big = VirtualMeshArena(len(toc.entries), 256)
    arena_big.pin_roots(toc)
    var cold = evaluate_virtual_mesh_cut(toc, arena_big, cam_close, 1)
    for ri in range(len(cold.range_requests)):
        ref req = cold.range_requests[ri]
        for ti in range(len(req.toc_indices)):
            var idx = req.toc_indices[ti]
            ref ent = toc.entries[idx]
            var dec = decode_flvm_cluster_range(flvm, ent)
            assert_true(dec[0])
            _ = arena_big.insert(idx, ent.page_count, ent.byte_length, 2, pin_forever=False)
    var warm = evaluate_virtual_mesh_cut(toc, arena_big, cam_close, 2)
    assert_true(warm.draw_triangle_count > cold.draw_triangle_count, "Warm streamed cut must draw higher detail")
    assert_equal(warm.ghost_fallback_count, 0)

    # Exercise strict O(1) LRU eviction under tiny 16 KB (4 pages) arena across multiple frames
    var arena_tiny = VirtualMeshArena(len(toc.entries), 16)
    arena_tiny.pin_roots(toc)
    var frame_num = UInt64(1)
    for k in range(len(toc.entries)):
        ref ent = toc.entries[k]
        if ent.parent_error >= Float32(1.0e20):
            continue
        frame_num += 1
        _ = arena_tiny.insert(k, ent.page_count, ent.byte_length, frame_num, pin_forever=False)
        assert_true(arena_tiny.used_pages <= arena_tiny.max_pages, "Arena exceeded max page budget!")
    assert_true(arena_tiny.total_evictions > 0, "Expected LRU evictions under tiny 16 KB arena")
    # Verify roots remained pinned after all evictions
    for k in range(len(toc.entries)):
        if toc.entries[k].parent_error >= Float32(1.0e20):
            assert_true(arena_tiny.resident[k], "Pinned root cluster was unexpectedly evicted!")


def test_virtual_mesh_determinism() raises:
    var m1 = torus(Float32(1.0), Float32(0.35), 24, 12, True)
    var m2 = torus(Float32(1.0), Float32(0.35), 24, 12, True)
    var b1 = pack_flvm(build_virtual_mesh_dag(m1, 32, 4, 5))
    var b2 = pack_flvm(build_virtual_mesh_dag(m2, 32, 4, 5))
    assert_equal(len(b1), len(b2))
    for i in range(len(b1)):
        assert_equal(Int(b1[i]), Int(b2[i]))


def main() raises:
    test_virtual_mesh_dag_and_fem_l2_normals()
    test_hilbert3d_oct_normals_and_flvm_pack_roundtrip()
    test_bounded_arena_lru_ghost_bypass_and_range_coalescing()
    test_virtual_mesh_determinism()
    print("[PASS] test_flint_v5_virtual_mesh (4/4 tests)")
