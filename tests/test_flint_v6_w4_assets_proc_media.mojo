"""Flint v6 Wave 4 — Assets, NavMesh & Virtual-Mesh DAG Regression Suite (`tests/test_flint_v6_w4_assets_proc_media.mojo`).

Verifies Sprint v22-E regressions:
  1. `#087` NavMesh stable `link_id` across swap-pop in `NavPlugin`, O(1) `StreamingNavTileCache`
     `(tx, tz)` hash index across `ensure_tile` & LRU eviction + `invalidate_aabb`, and
     `StreamingNavTileCacheSet.consume_destruction_queue`.
  2. `#068` `AssetDepGraph.prune_missing` (unit + `cook_workspace` incremental/full save paths),
     `.usda` `@asset@` scanning in `scan_asset_dependencies`, and `AssetWatcher.poll_throttled`
     non-inotify debounce (`QUIET_SECONDS` / `MAX_COALESCE_SECONDS`).
  3. `#065` Spatial-grid `project_fem_l2_normals` exact normal parity + `ClusterDag` ->
     `virtual_mesh_dag_from_cluster_dag` -> `pack_flvm` round-trip.
"""
from std.collections import List
from std.ffi import external_call
from std.math import abs, sqrt
from std.testing import assert_equal, assert_false, assert_true

from flint.app.engine_app import AppConfig, EngineApp, FixedTime
from flint.assets.cooker_v2 import (
    AssetDepGraph,
    DEFAULT_DEP_GRAPH_FILE,
    compute_cook_cache_key,
    cook_workspace,
)
from flint.assets.flpk_v3 import ASSET_KIND_MESH, ASSET_KIND_RAW, AssetMeta
from flint.assets.server import AssetServer
from flint.assets.glb_writer import encode_native_glb
from flint.assets.meshlet import simplify_mesh_qem
from flint.assets.model import NativeMesh, NativeModel
from flint.assets.virtual_mesh_dag import (
    project_fem_l2_normals,
    validate_virtual_mesh_dag,
    virtual_mesh_dag_from_cluster_dag,
)
from flint.assets.virtual_mesh_pack import pack_flvm, parse_flvm_toc
from flint.assets.watcher import (
    AssetWatcher,
    MAX_COALESCE_SECONDS,
    QUIET_SECONDS,
)
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.nav.navmesh import NavMesh, NavMeshConfig, OFFMESH_JUMP
from flint.nav.pathfollow import NavMeshSet
from flint.nav.plugin import (
    NavPlugin,
    NavPluginStateResource,
    OffMeshLinkComponent,
)
from flint.nav.streaming_cache import (
    StreamingNavConfig,
    StreamingNavTileCache,
    StreamingNavTileCacheSet,
)
from flint.physics.destruction import DestructionQueueResource, NavDirtyBoundsEvent
from flint.physics.world import PhysicsWorld
from flint.platform.os import close_fd, make_dirs, remove_file, write_bytes
from flint.procedural.shapes import box, sphere
from flint.render.sota_geometry_cluster_dag import build_cluster_dag, dag_check_monotonic
from flint.render.sota_perf_upload import SOTA_PREP_DAG, SotaPreparedModel
from flint.scene.transform_hierarchy import LocalTransform


def _str_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def _tmp_dir(tag: String) -> String:
    var pid = Int(external_call["getpid", Int32]())
    var d = "/tmp/flint_v22e_" + tag + "_" + String(pid)
    _ = make_dirs(d)
    return d


def test_v22e_nav_stable_link_id_and_o1_streaming_cache() raises:
    print("  [1/3] #087: NavMesh stable link_id across swap-pop, O(1) StreamingNavTileCache & CacheSet.consume_destruction_queue...")
    # 1a. Stable link_id on OffMeshLinkComponent across swap-pop in NavPlugin
    var app = EngineApp(AppConfig(worker_threads=0))
    app.insert_resource[FixedTime](FixedTime(Float32(60.0)))
    var pw = PhysicsWorld(gravity=Float32(0.0))
    _ = pw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(10.0, 0.5, 10.0), Float32(0.0))
    app.insert_resource[PhysicsWorld](pw^)
    NavPlugin(draw_debug=False).build(app)

    var cfg = NavMeshConfig()
    cfg.cell_size = Float32(0.5)
    ref st = app.resources.get_ptr_mut[NavPluginStateResource]().value()[unsafe_offset=0]
    _ = st.bake_from_physics(app.resources.get_ptr[PhysicsWorld]().value()[unsafe_offset=0], cfg)
    assert_true(st.baked and st.navmesh.poly_count() > 0)

    # Spawn 3 OffMeshLinkComponent entities (A, B, C)
    var ea = app.world.spawn()
    _ = app.world.insert(ea, LocalTransform(Vec3(-4.0, 0.0, 0.0)))
    _ = app.world.insert(ea, OffMeshLinkComponent(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 2.0), Float32(0.6), OFFMESH_JUMP))

    var eb = app.world.spawn()
    _ = app.world.insert(eb, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = app.world.insert(eb, OffMeshLinkComponent(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 3.0), Float32(0.6), OFFMESH_JUMP))

    var ec = app.world.spawn()
    _ = app.world.insert(ec, LocalTransform(Vec3(4.0, 0.0, 0.0)))
    _ = app.world.insert(ec, OffMeshLinkComponent(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 4.0), Float32(0.6), OFFMESH_JUMP))

    app.startup()
    app.step_one_frame(Float32(1.0 / 60.0))
    var id_a = app.world.get_ptr[OffMeshLinkComponent](ea).value()[].link_id
    var id_b = app.world.get_ptr[OffMeshLinkComponent](eb).value()[].link_id
    var id_c = app.world.get_ptr[OffMeshLinkComponent](ec).value()[].link_id
    assert_true(id_a > 0 and id_b > 0 and id_c > 0)
    assert_true(id_a != id_b and id_b != id_c and id_a != id_c, "#087: link_ids must be unique monotonic IDs")
    assert_equal(len(st.navmesh.off_mesh_links), 3)

    # Despawn entity A (slot 0) -> swap-pop moves C into slot 0!
    assert_true(app.world.despawn(ea))
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(len(st.navmesh.off_mesh_links), 2, "#087: reaping A must remove link via remove_off_mesh_link_by_id")
    assert_equal(st.navmesh.find_off_mesh_link_by_id(id_a), -1)
    var slot_b = st.navmesh.find_off_mesh_link_by_id(id_b)
    var slot_c = st.navmesh.find_off_mesh_link_by_id(id_c)
    assert_true(slot_b >= 0 and slot_c >= 0 and slot_b != slot_c)

    # Move entity C and toggle entity B enabled -> neither may alias or overwrite the other!
    app.world.get_ptr_mut[LocalTransform](ec).value()[].translation = Vec3(5.0, 0.0, 1.0)
    app.world.get_ptr_mut[OffMeshLinkComponent](eb).value()[].enabled = False
    app.step_one_frame(Float32(1.0 / 60.0))
    slot_b = st.navmesh.find_off_mesh_link_by_id(id_b)
    slot_c = st.navmesh.find_off_mesh_link_by_id(id_c)
    assert_true(slot_b >= 0 and slot_c >= 0 and slot_b != slot_c)
    assert_false(st.navmesh.off_mesh_links[slot_b].enabled, "#087: B must be disabled by stable link_id")
    assert_true(st.navmesh.off_mesh_links[slot_c].enabled, "#087: C must remain enabled across swap-pop")
    assert_true(abs(st.navmesh.off_mesh_links[slot_c].start_pos.x - Float32(5.0)) < Float32(1.0e-3))
    assert_true(abs(st.navmesh.off_mesh_links[slot_b].start_pos.x - Float32(0.0)) < Float32(1.0e-3))

    # 1b. O(1) StreamingNavTileCache (tx, tz) hash index across ensure_tile, LRU eviction, and invalidate_aabb
    var scfg = StreamingNavConfig()
    scfg.tile_world_size = Float32(8.0)
    scfg.max_cached_tiles = 4
    scfg.tile_pad_m = Float32(0.5)
    scfg.nav_cfg.walkable_radius = Float32(0.35)
    var cache = StreamingNavTileCache(scfg)
    cache.frame_index = 1
    var s0 = cache.ensure_tile(-2, -1)
    cache.frame_index = 2
    var s1 = cache.ensure_tile(0, 0)
    cache.frame_index = 3
    var s2 = cache.ensure_tile(1, 0)
    cache.frame_index = 4
    var s3 = cache.ensure_tile(0, 1)
    assert_equal(cache.find_tile(-2, -1), s0)
    assert_equal(cache.find_tile(0, 0), s1)
    assert_equal(cache.find_tile(1, 0), s2)
    assert_equal(cache.find_tile(0, 1), s3)
    assert_equal(cache.find_tile(99, -99), -1)

    # Trigger LRU eviction -> oldest (-2, -1) evicted and replaced by (3, 4); hash index must stay exact!
    cache.frame_index = 5
    var s4 = cache.ensure_tile(3, 4)
    assert_equal(s4, s0, "#087: LRU eviction must reuse oldest tile slot")
    assert_equal(cache.find_tile(-2, -1), -1, "#087: evicted tile must be popped from tile_index")
    assert_equal(cache.find_tile(3, 4), s4, "#087: new tile must be indexed in tile_index")
    assert_equal(len(cache.tile_index), 4)

    # Clear dirty flags, then test O(1) invalidate_aabb touches ONLY overlapping cached tiles
    for ti in range(len(cache.tiles)):
        cache.tiles[ti].dirty = False
    var inv_n = cache.invalidate_aabb(Vec3(1.0, 0.0, 1.0), Vec3(3.0, 1.0, 3.0))
    assert_equal(inv_n, 1, "#087: invalidate_aabb must mark only tile (0, 0) dirty")
    assert_true(cache.tiles[s1].dirty)
    assert_false(cache.tiles[s2].dirty)
    assert_false(cache.tiles[s4].dirty)

    # 1c. StreamingNavTileCacheSet.consume_destruction_queue fans out to all radius caches
    var nset = NavMeshSet()
    nset.radii.append(Float32(0.35))
    nset.meshes.append(NavMesh(cfg))
    nset.radii.append(Float32(0.85))
    nset.meshes.append(NavMesh(cfg))
    var cset = StreamingNavTileCacheSet()
    cset.configure_for_nav_set(nset, scfg)
    var dq = DestructionQueueResource()
    dq.nav_dirty_bounds.append(
        NavDirtyBoundsEvent(Vec3(0.0, 0.0, 0.0), Vec3(2.0, 2.0, 2.0), UInt64(77), 1)
    )
    var consumed = cset.consume_destruction_queue(dq)
    assert_equal(consumed, 1)
    assert_equal(len(dq.nav_dirty_bounds), 0)
    assert_equal(dq.total_nav_invalidations, 1)
    assert_true(cset.caches[0].dirty_tile_count() >= 1 and cset.caches[1].dirty_tile_count() >= 1)
    app.shutdown()


def test_v22e_depgraph_prune_usda_and_watcher_debounce() raises:
    print("  [2/3] #068: AssetDepGraph.prune_missing, .usda @asset@ scan & AssetWatcher.poll_throttled debounce...")
    var root = _tmp_dir("dep_watch")
    var src_dir = root + "/assets"
    var cache_dir = root + "/cook_cache"
    _ = make_dirs(src_dir + "/scenes")
    _ = make_dirs(src_dir + "/textures")
    _ = make_dirs(cache_dir)

    # 2a. .usda @...@ asset-path scanning (ignoring `#` comments and `"..."` strings)
    var usda_text = String(
        '#usda 1.0\n'
        '(\n'
        '    subLayers = [@./base_stage.usda@]\n'
        '    doc = "contact artist@studio.example — not an asset path"\n'
        ')\n'
        '# commented out: @textures/ignored_comment.png@\n'
        'def Material "HeroMat" {\n'
        '    asset inputs:diffuse = @../textures/hero_albedo.png@\n'
        '    asset inputs:normal = @@@../textures/hero_nrm.png@@@\n'
        '}\n'
    )
    var usda_path = src_dir + "/scenes/level.usda"
    var usda_bytes = _str_bytes(usda_text)
    assert_true(write_bytes(usda_path, usda_bytes))

    var dg = AssetDepGraph()
    dg.scan_asset_dependencies(usda_path, "scenes/level.usda")
    var deps = dg.dependencies_of("scenes/level.usda")
    var has_sublayer = False
    var has_albedo = False
    var has_nrm = False
    var has_comment = False
    var has_email = False
    for i in range(len(deps)):
        if deps[i] == "scenes/base_stage.usda": has_sublayer = True
        if deps[i] == "textures/hero_albedo.png": has_albedo = True
        if deps[i] == "textures/hero_nrm.png": has_nrm = True
        if deps[i].find("ignored_comment") >= 0: has_comment = True
        if deps[i].find("studio.example") >= 0: has_email = True
    assert_true(has_sublayer, "#068: .usda scanner must extract @./base_stage.usda@")
    assert_true(has_albedo, "#068: .usda scanner must extract @../textures/hero_albedo.png@")
    assert_true(has_nrm, "#068: .usda scanner must extract @@@../textures/hero_nrm.png@@@")
    assert_false(has_comment, "#068: .usda scanner must ignore # line comments")
    assert_false(has_email, "#068: .usda scanner must ignore @ inside double-quoted strings")
    assert_true(len(dg.dependents_of("textures/hero_albedo.png")) == 1)

    # 2b. AssetDepGraph.prune_missing removes stale keys & reverse edges
    dg.add_edge("deleted_prop.glb", "textures/hero_albedo.png")
    assert_equal(len(dg.dependents_of("textures/hero_albedo.png")), 2)
    var active: List[String] = [String("scenes/level.usda")]
    var pruned = dg.prune_missing(active)
    assert_equal(pruned, 1, "#068: prune_missing must prune deleted_prop.glb")
    assert_equal(len(dg.dependencies_of("deleted_prop.glb")), 0)
    assert_equal(len(dg.dependents_of("textures/hero_albedo.png")), 1)
    assert_false(Bool(dg.edges.get("deleted_prop.glb")))

    # Verify cook_workspace invokes prune_missing when persisting dep_graph.bin across asset deletion
    var cook_src = root + "/cook_src"
    _ = make_dirs(cook_src)
    var m1 = NativeModel()
    m1.meshes.append(box(Float32(1.0), Float32(1.0), Float32(1.0)))
    var m2 = NativeModel()
    m2.meshes.append(sphere(Float32(1.0), 8, True))
    var glb_m1 = encode_native_glb(m1)
    var glb_m2 = encode_native_glb(m2)
    assert_true(write_bytes(cook_src + "/keep.glb", glb_m1))
    assert_true(write_bytes(cook_src + "/gone.glb", glb_m2))
    var pool = JobPool()
    var flpk_out = root + "/out.flpk"
    var rep1 = cook_workspace(cook_src, flpk_out, pool, cache_dir=cache_dir)
    assert_true(rep1.ok)
    var dg_loaded1 = AssetDepGraph.load_bin(cache_dir + "/" + DEFAULT_DEP_GRAPH_FILE)
    assert_true(Bool(dg_loaded1.edges.get("gone.glb")))
    assert_true(remove_file(cook_src + "/gone.glb"))
    var rep2 = cook_workspace(cook_src, flpk_out, pool, cache_dir=cache_dir)
    assert_true(rep2.ok)
    var dg_loaded2 = AssetDepGraph.load_bin(cache_dir + "/" + DEFAULT_DEP_GRAPH_FILE)
    assert_false(Bool(dg_loaded2.edges.get("gone.glb")), "#068: cook_workspace must prune deleted gone.glb from dep_graph.bin")
    assert_true(Bool(dg_loaded2.edges.get("keep.glb")))

    # 2c. AssetWatcher.poll_throttled (fd < 0) debounces through _enqueue_pending / _enqueue_deleted
    var wdir = root + "/watch_dir"
    _ = make_dirs(wdir)
    var wfile = wdir + "/prop.glb"
    var glb_a = encode_native_glb(m1)
    var glb_b = encode_native_glb(m2)
    assert_true(len(glb_a) != len(glb_b))
    assert_true(write_bytes(wfile, glb_a))

    var w = AssetWatcher()
    if w.fd >= 0:
        close_fd(Int(w.fd))
        w.fd = -1
    w.enabled = True
    w.extensions.append(".glb")
    _ = w.watch_recursive(wdir)

    # Seed scan at t = 10.0
    var r0 = w.poll_throttled(10.0)
    assert_equal(len(r0[0]), 0)
    assert_equal(len(r0[1]), 0)

    # Modify file -> detected at t = 10.30, MUST be held in pending_paths (NOT drained before QUIET_SECONDS!)
    assert_true(write_bytes(wfile, glb_b))
    var r_detect = w.poll_throttled(10.30)
    assert_equal(len(r_detect[0]), 0, "#068: poll_throttled must debounce modified event during QUIET_SECONDS")
    assert_equal(len(w.pending_paths), 1)

    # Still within QUIET_SECONDS (0.10 < 0.15) -> stays debounced!
    var r_early = w.poll_throttled(10.40)
    assert_equal(len(r_early[0]), 0, "#068: poll_throttled must not drain before QUIET_SECONDS elapses")

    # Once QUIET_SECONDS (0.15s) elapses -> drains coalesced modified path!
    var r_drain = w.poll_throttled(10.30 + QUIET_SECONDS + 0.02)
    assert_equal(len(r_drain[0]), 1, "#068: poll_throttled must drain once QUIET_SECONDS elapses")
    assert_equal(r_drain[0][0], "prop.glb")

    # Deletion debounce: delete file -> detected at t = 10.60, held until QUIET_SECONDS elapses
    assert_true(remove_file(wfile))
    var r_del_detect = w.poll_throttled(10.60)
    assert_equal(len(r_del_detect[1]), 0, "#068: poll_throttled must debounce delete event during QUIET_SECONDS")
    assert_equal(len(w.pending_deletes), 1)
    var r_del_drain = w.poll_throttled(10.60 + QUIET_SECONDS + 0.02)
    assert_equal(len(r_del_drain[1]), 1, "#068: poll_throttled must drain deleted path after QUIET_SECONDS")
    assert_equal(r_del_drain[1][0], "prop.glb")

    # MAX_COALESCE_SECONDS ceiling prevents starvation under continuous edits
    assert_true(write_bytes(wfile, glb_a))
    _ = w.poll_throttled(11.00)  # first_event_at = 11.00
    assert_equal(len(w.pending_paths), 1)
    assert_true(write_bytes(wfile, glb_b))
    var r_mid = w.poll_throttled(11.30)  # 0.30 < MAX_COALESCE_SECONDS (0.60), last_event_at = 11.30
    assert_equal(len(r_mid[0]), 0, "#068: continuous edit within MAX_COALESCE_SECONDS must stay coalesced")
    assert_true(write_bytes(wfile, glb_a))
    var r_max = w.poll_throttled(11.00 + MAX_COALESCE_SECONDS + 0.05)
    assert_equal(len(r_max[0]), 1, "#068: poll_throttled must drain once MAX_COALESCE_SECONDS elapses")
    assert_equal(r_max[0][0], "prop.glb")


def _brute_force_fem_normals(high_mesh: NativeMesh, mut coarse_mesh: NativeMesh):
    """Exact reference O(c_nt * h_nt) FEM L2 normal projection to verify spatial-grid exactness."""
    var c_nv = len(coarse_mesh.positions) // 3
    var c_nt = len(coarse_mesh.indices) // 3
    var h_nt = len(high_mesh.indices) // 3
    var h_cent = List[Vec3](capacity=h_nt)
    var h_norm = List[Vec3](capacity=h_nt)
    for ti in range(h_nt):
        var i0 = high_mesh.indices[ti * 3]
        var i1 = high_mesh.indices[ti * 3 + 1]
        var i2 = high_mesh.indices[ti * 3 + 2]
        var p0 = Vec3(high_mesh.positions[i0 * 3], high_mesh.positions[i0 * 3 + 1], high_mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(high_mesh.positions[i1 * 3], high_mesh.positions[i1 * 3 + 1], high_mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(high_mesh.positions[i2 * 3], high_mesh.positions[i2 * 3 + 1], high_mesh.positions[i2 * 3 + 2])
        h_cent.append((p0 + p1 + p2) * Float32(1.0 / 3.0))
        var n0 = Vec3(high_mesh.normals[i0 * 3], high_mesh.normals[i0 * 3 + 1], high_mesh.normals[i0 * 3 + 2])
        var n1 = Vec3(high_mesh.normals[i1 * 3], high_mesh.normals[i1 * 3 + 1], high_mesh.normals[i1 * 3 + 2])
        var n2 = Vec3(high_mesh.normals[i2 * 3], high_mesh.normals[i2 * 3 + 1], high_mesh.normals[i2 * 3 + 2])
        var ns = n0 + n1 + n2
        var nl = sqrt(ns.x * ns.x + ns.y * ns.y + ns.z * ns.z)
        h_norm.append(ns * (Float32(1.0) / nl) if nl > Float32(1e-8) else Vec3(0.0, 1.0, 0.0))

    var rx = List[Float32](length=c_nv, fill=Float32(0.0))
    var ry = List[Float32](length=c_nv, fill=Float32(0.0))
    var rz = List[Float32](length=c_nv, fill=Float32(0.0))
    var mass = List[Float32](length=c_nv, fill=Float32(0.0))
    comptime B_HI: Float32 = 2.0 / 3.0
    comptime B_LO: Float32 = 1.0 / 6.0
    for ti in range(c_nt):
        var i0 = coarse_mesh.indices[ti * 3]
        var i1 = coarse_mesh.indices[ti * 3 + 1]
        var i2 = coarse_mesh.indices[ti * 3 + 2]
        var p0 = Vec3(coarse_mesh.positions[i0 * 3], coarse_mesh.positions[i0 * 3 + 1], coarse_mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(coarse_mesh.positions[i1 * 3], coarse_mesh.positions[i1 * 3 + 1], coarse_mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(coarse_mesh.positions[i2 * 3], coarse_mesh.positions[i2 * 3 + 1], coarse_mesh.positions[i2 * 3 + 2])
        var e1 = p1 - p0
        var e2 = p2 - p0
        var cr = Vec3(e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x)
        var area = Float32(0.5) * sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z)
        if area <= Float32(1e-10):
            continue
        var qw = area * Float32(1.0 / 3.0)
        var qpts: Array[Vec3, 3] = [
            p0 * B_HI + p1 * B_LO + p2 * B_LO,
            p0 * B_LO + p1 * B_HI + p2 * B_LO,
            p0 * B_LO + p1 * B_LO + p2 * B_HI,
        ]
        var ids: Array[Int, 3] = [i0, i1, i2]
        for qi in range(3):
            var qp = qpts[qi]
            var best_d2 = Float32(1e30)
            var best_hi = 0
            for hi in range(h_nt):
                var d = qp - h_cent[hi]
                var d2 = d.x * d.x + d.y * d.y + d.z * d.z
                if d2 < best_d2:
                    best_d2 = d2
                    best_hi = hi
            var hn = h_norm[best_hi]
            for ki in range(3):
                var w_k = qw * (B_HI if ki == qi else B_LO)
                var vid = ids[ki]
                rx[vid] += hn.x * w_k
                ry[vid] += hn.y * w_k
                rz[vid] += hn.z * w_k
                mass[vid] += w_k
    coarse_mesh.normals = List[Float32](capacity=c_nv * 3)
    for vi in range(c_nv):
        var m = mass[vi]
        var v = Vec3(rx[vi] / m, ry[vi] / m, rz[vi] / m) if m > Float32(1e-10) else Vec3(0.0, 1.0, 0.0)
        var vl = sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
        var n = v * (Float32(1.0) / vl) if vl > Float32(1e-8) else Vec3(0.0, 1.0, 0.0)
        coarse_mesh.normals.append(n.x)
        coarse_mesh.normals.append(n.y)
        coarse_mesh.normals.append(n.z)


def test_v22e_spatial_grid_fem_normals_and_cluster_dag_flvm() raises:
    print("  [3/3] #065: Spatial-grid project_fem_l2_normals exact parity & ClusterDag -> VirtualMeshDag -> .flvm...")
    var hi_mesh = sphere(Float32(1.5), 24, True)
    assert_true(len(hi_mesh.indices) // 3 > 500)
    var simp = simplify_mesh_qem(hi_mesh, 180, lock_boundaries=False)
    var coarse_grid = simp[0].copy()
    var coarse_ref = simp[0].copy()

    project_fem_l2_normals(hi_mesh, coarse_grid)
    _brute_force_fem_normals(hi_mesh, coarse_ref)
    assert_equal(len(coarse_grid.normals), len(coarse_ref.normals))
    var max_err = Float32(0.0)
    for i in range(len(coarse_grid.normals)):
        var d = abs(coarse_grid.normals[i] - coarse_ref.normals[i])
        if d > max_err:
            max_err = d
    assert_true(max_err < Float32(1.0e-5), "#065: spatial-grid project_fem_l2_normals must match exact nearest-neighbor reference, max_err=" + String(max_err))

    # ClusterDag -> virtual_mesh_dag_from_cluster_dag -> validate_virtual_mesh_dag -> pack_flvm -> parse_flvm_toc
    var cdag = build_cluster_dag(hi_mesh, group_size=4, max_levels=6)
    assert_true(len(cdag.clusters) > 0 and dag_check_monotonic(cdag))
    var vdag = virtual_mesh_dag_from_cluster_dag(hi_mesh, cdag, material_id=2)
    var val = validate_virtual_mesh_dag(vdag)
    assert_true(val[0], "#065: virtual_mesh_dag_from_cluster_dag must pass validate_virtual_mesh_dag: " + val[1])
    assert_equal(len(vdag.clusters), len(cdag.clusters))
    assert_true(len(vdag.root_cluster_ids) > 0)
    var flvm = pack_flvm(vdag)
    var toc = parse_flvm_toc(flvm)
    assert_true(toc[0], "#065: ClusterDag-backed .flvm must parse cleanly")
    assert_equal(len(toc[1].entries), len(vdag.clusters))
    assert_equal(toc[1].total_lod0_tris, cdag.lod0_tris)
    var prep_chk = SotaPreparedModel()
    assert_false(prep_chk.active)
    assert_equal(SOTA_PREP_DAG, 3)


def test_v23d_nav_seed_no_wipeout_usda_ddc_and_delete_invalidation() raises:
    print("  [4/4] v23-D (#087/#068): Pre-seeded StreamingNavTileCache surviving destruction splice, .usda/JSON DDC external-dep hash & AssetServer deletion dependent invalidation...")
    # 1. #087: Pre-seeded StreamingNavTileCache surviving first DestructionQueueResource splice without nav.polys wipeout
    var app = EngineApp(AppConfig(worker_threads=0))
    app.insert_resource[FixedTime](FixedTime(Float32(60.0)))
    app.insert_resource[DestructionQueueResource](DestructionQueueResource())
    var pw = PhysicsWorld(gravity=Float32(0.0))
    # Wide 32m x 32m floor spanning multiple 8m tiles
    _ = pw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(16.0, 0.5, 16.0), Float32(0.0))
    app.insert_resource[PhysicsWorld](pw^)
    NavPlugin(draw_debug=False).build(app)

    var cfg = NavMeshConfig()
    cfg.cell_size = Float32(0.5)
    var cache_ptr = app.resources.get_ptr_mut[StreamingNavTileCache]()
    ref st = app.resources.get_ptr_mut[NavPluginStateResource]().value()[unsafe_offset=0]
    var baked_polys = st.bake_from_physics(
        app.resources.get_ptr[PhysicsWorld]().value()[unsafe_offset=0], cfg, cache_ptr
    )
    assert_true(baked_polys >= 8, "#087: wide floor must bake >= 8 polygons")
    ref sc = app.resources.get_ptr_mut[StreamingNavTileCache]().value()[unsafe_offset=0]
    assert_true(sc.tile_count() >= 4, "#087: bake_from_physics must pre-seed StreamingNavTileCache tiles")
    assert_equal(len(sc.tile_poly_ids), sc.tile_count())
    var far_pt = Vec3(12.0, 0.0, 12.0)
    var far_before = st.navmesh.find_nearest_poly(far_pt, Float32(4.0))
    assert_true(far_before[0] >= 0, "#087: distant floor polygon must exist before destruction")

    # Enqueue a single localized destruction breach near (-12, 0, -12) and step 1 frame
    app.startup()
    ref dq = app.resources.get_ptr_mut[DestructionQueueResource]().value()[unsafe_offset=0]
    dq.nav_dirty_bounds.append(
        NavDirtyBoundsEvent(Vec3(-12.5, 0.0, -12.5), Vec3(-11.5, 2.0, -11.5), UInt64(99), 4)
    )
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(
        st.navmesh.poly_count() >= baked_polys // 2,
        "#087: first destruction splice must NOT wipe out pre-baked nav.polys (before="
        + String(baked_polys)
        + ", after="
        + String(st.navmesh.poly_count())
        + ")",
    )
    var far_after = st.navmesh.find_nearest_poly(far_pt, Float32(4.0))
    assert_true(far_after[0] >= 0, "#087: distant unbreached polygon at (12,0,12) must survive first destruction splice")
    assert_true(sc.incremental_patch_count >= 1, "#087: pre-seeded cache must take incremental O(dirty_tiles) splice path")

    # Also verify unseeded cache auto-hydrates pre-existing baked nav.polys on first destruction splice
    var nav_u = NavMesh.build_from_physics(app.resources.get_ptr[PhysicsWorld]().value()[unsafe_offset=0], cfg)
    var pre_u_polys = nav_u.poly_count()
    var cache_u = StreamingNavTileCache()
    _ = cache_u.notify_breach_bounds(Vec3(-12.5, 0.0, -12.5), Vec3(-11.5, 2.0, -11.5))
    var reb_u = cache_u.step_rebuild_sync(app.resources.get_ptr[PhysicsWorld]().value()[unsafe_offset=0], nav_u)
    assert_true(reb_u >= 1)
    assert_true(nav_u.poly_count() >= pre_u_polys // 2, "#087: unseeded cache must hydrate baked nav.polys without wipeout")
    assert_true(nav_u.find_nearest_poly(far_pt, Float32(4.0))[0] >= 0)

    # 2. #068: .usda @...@ and JSON external-dep content folding in compute_cook_cache_key
    var ddc_dir = _tmp_dir("v23d_ddc")
    var tex_p = ddc_dir + "/albedo.png"
    var usda_p = ddc_dir + "/prop.usda"
    var mat_p = ddc_dir + "/prop.flmat"
    var usda_src = (
        "#usda 1.0\n"
        + 'def Material "M" {\n'
        + '    asset inputs:file = @./albedo.png@\n'
        + "}\n"
    )
    var mat_src = '{"name":"prop","albedo_tex":"albedo.png"}'
    var usda_bytes = _str_bytes(usda_src)
    var mat_bytes = _str_bytes(mat_src)
    var tex_v1 = _str_bytes("TEX_PAYLOAD_V1")
    assert_true(write_bytes(tex_p, tex_v1))
    assert_true(write_bytes(usda_p, usda_bytes))
    assert_true(write_bytes(mat_p, mat_bytes))

    var meta_u = AssetMeta()
    meta_u.asset_kind = ASSET_KIND_MESH
    var meta_m = AssetMeta()
    meta_m.asset_kind = ASSET_KIND_RAW
    var k1_u = compute_cook_cache_key(usda_bytes, meta_u, usda_p)
    var k1_m = compute_cook_cache_key(mat_bytes, meta_m, mat_p)

    # Mutate referenced external albedo.png without touching prop.usda or prop.flmat
    var tex_v2 = _str_bytes("TEX_PAYLOAD_V2_MODIFIED")
    assert_true(write_bytes(tex_p, tex_v2))
    var k2_u = compute_cook_cache_key(usda_bytes, meta_u, usda_p)
    var k2_m = compute_cook_cache_key(mat_bytes, meta_m, mat_p)
    assert_true(k1_u != k2_u, "#068: mutating .usda @...@ external dep must change compute_cook_cache_key")
    assert_true(k1_m != k2_m, "#068: mutating JSON external dep must change compute_cook_cache_key")
    _ = remove_file(tex_p)
    _ = remove_file(usda_p)
    _ = remove_file(mat_p)

    # 3. #068: AssetServer.tick deletion invalidates all dep_graph.dependents_of(del_p)
    var srv_dir = _tmp_dir("v23d_srv_del")
    var dep_tex = srv_dir + "/albedo.png"
    var dep_mat = srv_dir + "/hero.flmat"
    var dt_b = _str_bytes("PNG_DATA_V1")
    var dm_b = _str_bytes('{"name":"hero","albedo_tex":"albedo.png"}')
    assert_true(write_bytes(dep_tex, dt_b))
    assert_true(write_bytes(dep_mat, dm_b))
    var srv = AssetServer()
    _ = srv.watch_loose_directory(srv_dir)
    if srv.watcher.fd >= 0:
        close_fd(Int(srv.watcher.fd))
        srv.watcher.fd = -1
    srv.watcher.enabled = True
    var h_mat = srv.load_raw("hero.flmat")
    assert_true(h_mat.is_valid())
    srv.dep_graph.scan_asset_dependencies(dep_mat, "hero.flmat")
    var deps_chk = srv.dep_graph.dependents_of("albedo.png")
    assert_equal(len(deps_chk), 1)
    assert_equal(deps_chk[0], "hero.flmat")
    _ = srv.tick(Float64(1.0))
    var reloads_before = srv.hot_reloads_applied
    assert_true(remove_file(dep_tex))
    # First poll detects deletion and arms debounce; second poll past QUIET_SECONDS flushes deletion
    _ = srv.tick(Float64(1.5))
    var work_del = srv.tick(Float64(1.5) + QUIET_SECONDS + Float64(0.2))
    assert_true(
        srv.hot_reloads_applied > reloads_before and work_del >= 1,
        "#068: AssetServer.tick deletion of albedo.png must invalidate & reload dependent hero.flmat (before="
        + String(reloads_before)
        + ", after="
        + String(srv.hot_reloads_applied)
        + ")",
    )
    _ = remove_file(dep_mat)


def main() raises:
    print("=== Flint v6 Wave 4 Assets / Nav / Virtual-Mesh DAG Suite (v22-E + v23-D) ===")
    test_v22e_nav_stable_link_id_and_o1_streaming_cache()
    test_v22e_depgraph_prune_usda_and_watcher_debounce()
    test_v22e_spatial_grid_fem_normals_and_cluster_dag_flvm()
    test_v23d_nav_seed_no_wipeout_usda_ddc_and_delete_invalidation()
    print("[PASS] ALL v22-E + v23-D ASSETS / NAV / VIRTUAL-MESH DAG TESTS PASSED!")
