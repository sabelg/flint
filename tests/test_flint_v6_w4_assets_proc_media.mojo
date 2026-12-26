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
from std.math import abs, isfinite, sqrt
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true

from flint.app.engine_app import AppConfig, EngineApp, FixedTime
from flint.assets.cooker_v2 import (
    AssetDepGraph,
    DEFAULT_DEP_GRAPH_FILE,
    compute_cook_cache_key,
    cook_workspace,
)
from flint.assets.flpk_v3 import (
    ASSET_KIND_MESH,
    ASSET_KIND_RAW,
    ASSET_KIND_TEXTURE,
    CHUNK_COMP_CHACHA20_POLY1305,
    CHUNK_COMP_DELTA_PATCH,
    CHUNK_COMP_NONE,
    FLPK_DELTA_MAGIC,
    FLPK_FLAG_SIGNED_ED25519,
    AssetMeta,
    AssetUuid,
    FlpkBuildChunk,
    FlpkV3MappedArchive,
    crc64_ecma,
    encode_flpk_v3,
    flpk_apply_delta_patch,
    flpk_decrypt_chunk_chacha20,
    flpk_encode_delta_patch,
    flpk_encrypt_chunk_chacha20,
    flpk_sign_archive_ed25519,
    flpk_verify_archive_ed25519,
    write_flpk_v3,
)
from flint.assets.image import encode_png
from flint.assets.json import parse_json
from flint.assets.cooker_v2 import cook_png_texture_bundle
from flint.assets.server import AssetServer
from flint.core.crash import (
    MACOS_SA_ONSTACK,
    MACOS_SA_SIGINFO,
    MACOS_SIGACTION_BYTES,
    MACOS_SIGBUS,
    MACOS_SIGINFO_ADDR_OFFSET,
    MACOS_UCONTEXT_MCONTEXT_OFFSET,
    MINIDUMP_EXCEPTION_STREAM_BYTES,
    MINIDUMP_SIGNATURE,
    MINIDUMP_SYSTEM_INFO_BYTES,
    binary_build_id,
    encode_windows_minidump_bytes,
    macho_build_id,
    parse_elf64_dwarf_line,
    parse_elf64_symtab,
    parse_macho64_symtab,
    parse_pe_symtab,
    pe_build_id,
    symbolize_crash_backtrace,
)
from flint.core.cvars import CVarRegistry
from flint.core.profiler import DisplayEvent, ProfileTimeline, format_remote_telemetry_tcp_frame
from flint.devtools.mcp_auth import create_default_mcp_hmac_auth, sign_mcp_envelope, verify_mcp_envelope
from flint.devtools.mcp_transport import (
    MCP_SCOPE_ASSETS_ONLY,
    MCP_SCOPE_FULL_EDITOR,
    MCP_SCOPE_READ_ONLY,
    _build_sockaddr_un_for_os,
    _mcp_tools_list_json,
    format_mcp_http_json_response,
    format_mcp_http_sse_response,
    format_mcp_sse_event,
    mcp_paginate_tools_list_json,
    mcp_scope_allows_tool,
    mcp_scope_allows_tool_call,
    mcp_scope_from_name,
    parse_mcp_http_request,
)
from flint.devtools.safe_fs import MACOS_AT_FDCWD
from flint.ecs.world import comp_hash64
from flint.net.kex import ed25519_public_key
from flint.ai.behavior_tree import BehaviorTree, Blackboard, BtExecutionState
from flint.render.aaa_render_graph import AaaGpuPassTiming, RgAliasingMetrics
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.plugin import flush_asset_vram_mip_releases_for_renderer
from flint.render.render_world import RENDER_TIER_2_AAA_VISBUFFER_RT, ScalableRenderer
from flint.render.shader_dsl import ShaderDsl, validate_ir
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.scene.scene import PrefabInstanceComponent
from flint.studio.graph_inspector_panel import (
    GRAPH_ACT_COMPILE_APPLY,
    GRAPH_ACT_NODE_ADDED,
    GRAPH_ACT_NODE_DELETED,
    GRAPH_MODE_BEHAVIOR_TREE,
    GRAPH_MODE_SHADER_IR,
    GRAPH_MODE_VFX_GRAPH,
    GraphInspectorState,
    SafeGraphParam,
    draw_graph_inspector_panel,
)
from flint.studio.profiler_panel import (
    MAX_HISTORY_SPANS_PER_FRAME,
    PROF_HISTORY_CAP,
    ProfilerPanelState,
    draw_profiler_panel,
)
from flint.vfx.effect_tree import EffectTree, validate_effect_tree
from flint.studio.studio_app import FlintStudioState
from flint.studio.studio_mcp_handlers import McpServerV2
from flint.studio.studio_panels import AssetBrowserPanelState
from flint.studio.studio_pie import PIE_PAUSED, PIE_PLAYING
from flint.ui.context import UiContext
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme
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
        if deps[i].find("ignored_comment").or_else(-1) >= 0: has_comment = True
        if deps[i].find("studio.example").or_else(-1) >= 0: has_email = True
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
    test_pod5_crash_cvars_mcp_profiler_studio_flpk_streaming()
    test_r8_v31_graph_live_recompile_ring_flamegraph_vram_lod()
    test_r10_v33_zero_p0_graph_profiler_assets()
    test_v34_s2_asset_server_vram_mip_release_consumer()
    print("[PASS] ALL v22-E + v23-D + POD 5 + R8 v31 + R10 v33 + v34-s2 TESTS PASSED!")


def test_pod5_crash_cvars_mcp_profiler_studio_flpk_streaming() raises:
    print("  [5/5] Pod 5: Cross-OS Crash, Decoupled CVars, MCP HTTP/Pagination/RBAC, Studio Prefab/Graph/Flamegraph/PIE/Thumbs, flpk v3 Crypto/Delta & AssetServer VRAM/LOD...")
    var pid = Int(external_call["getpid", Int32]())

    # 1. Cross-OS Crash Handler ABI + Mach-O LC_UUID/symtab + PE build-id/symtab + Windows MDMP
    assert_equal(MACOS_SIGBUS, 10)
    assert_equal(MACOS_SA_SIGINFO, 0x40)
    assert_equal(MACOS_SA_ONSTACK, 0x0001)
    assert_equal(MACOS_SIGACTION_BYTES, 16)

    # Synthetic 64-bit Mach-O with LC_UUID + LC_SYMTAB + 1 nlist_64 symbol `_flint_tick` @ 0x4000
    var macho = List[UInt8](length=128, fill=0)
    # mach_header_64 (32B): magic=0xFEEDFACF, ncmds=2, sizeofcmds=48 (24 + 24)
    macho[0] = 0xCF; macho[1] = 0xFA; macho[2] = 0xED; macho[3] = 0xFE
    macho[16] = 2; macho[20] = 48
    # LC_UUID (cmd=0x1B, cmdsize=24) at offset 32
    macho[32] = 0x1B; macho[36] = 24
    for i in range(16):
        macho[40 + i] = UInt8(0xA0 + i)
    # LC_SYMTAB (cmd=0x02, cmdsize=24) at offset 56: symoff=80, nsyms=1, stroff=96, strsize=16
    macho[56] = 0x02; macho[60] = 24
    macho[64] = 80; macho[68] = 1; macho[72] = 96; macho[76] = 16
    # nlist_64 (16B) at offset 80: n_strx=1, n_type=0x0F, n_value=0x4000
    macho[80] = 1; macho[84] = 0x0F
    macho[88] = 0x00; macho[89] = 0x40
    # string table at offset 96: "\0_flint_tick\0"
    var sym_s = String("_flint_tick").as_bytes()
    for i in range(len(sym_s)):
        macho[97 + i] = sym_s[i]
    var mid = macho_build_id(macho)
    assert_equal(mid.byte_length(), 32)
    assert_equal(binary_build_id(macho), mid)
    var msyms = parse_macho64_symtab(macho)
    assert_equal(len(msyms), 1)
    assert_equal(msyms[0].name, "_flint_tick")
    var mbt = symbolize_crash_backtrace(macho, [UInt64(0x4010)], UInt64(0))
    assert_equal(mbt[0], "_flint_tick+0x10")

    # Synthetic PE/COFF with RSDS GUID + COFF symbol `WinMain` @ 0x2000
    var pe = List[UInt8](length=256, fill=0)
    pe[0] = 0x4D; pe[1] = 0x5A  # MZ
    pe[0x3C] = 64               # pe_off = 64
    pe[64] = 0x50; pe[65] = 0x45  # PE\0\0
    # COFF @ 68: PointerToSymbolTable (off+8=76) = 160, NumberOfSymbols (off+12=80) = 1
    pe[76] = 160; pe[80] = 1
    # Embed RSDS signature at offset 120
    pe[120] = 0x52; pe[121] = 0x53; pe[122] = 0x44; pe[123] = 0x53
    for i in range(16):
        pe[124 + i] = UInt8(0x10 + i)
    pe[140] = 1  # age=1
    # COFF symbol at 160 (18 bytes): short name "WinMain\0", value=0x2000, section=1
    var wname = String("WinMain").as_bytes()
    for i in range(len(wname)):
        pe[160 + i] = wname[i]
    pe[168] = 0x00; pe[169] = 0x20  # value=0x2000
    pe[172] = 1                     # section=1
    assert_true(pe_build_id(pe).find("-0x1").or_else(-1) > 0)
    var psyms = parse_pe_symtab(pe)
    assert_equal(len(psyms), 1)
    assert_equal(psyms[0].name, "WinMain")

    var mdmp = encode_windows_minidump_bytes(UInt32(0xC0000005), UInt64(0x7FF600001234), UInt64(0x1000), UInt64(0x1020), "test-id")
    assert_true(len(mdmp) >= 140)
    var mdmp_sig = UInt32(mdmp[0]) | (UInt32(mdmp[1]) << 8) | (UInt32(mdmp[2]) << 16) | (UInt32(mdmp[3]) << 24)
    assert_equal(mdmp_sig, MINIDUMP_SIGNATURE)

    # 2. Decoupled core/cvars.mojo (zero flint.app import cycle, exact RESOURCE_ID parity)
    assert_equal(CVarRegistry.RESOURCE_ID, comp_hash64("flint.core.CVarRegistry"))
    var cv_app = EngineApp(AppConfig(worker_threads=0))
    cv_app.insert_resource[CVarRegistry](CVarRegistry())
    assert_true(cv_app.resources.has[CVarRegistry]())

    # 3. MCP Cross-OS ABI, Streamable HTTP, Pagination, RBAC, HMAC opt-in & Remote Profiler
    assert_equal(Int(MACOS_AT_FDCWD), -2)
    var sun_mac = _build_sockaddr_un_for_os("/tmp/a.sock", True)
    assert_equal(Int(sun_mac[0]), 2 + 11 + 1)  # sun_len
    assert_equal(Int(sun_mac[1]), 1)           # AF_UNIX

    var http_raw = _str_bytes(
        "POST /mcp HTTP/1.1\r\n"
        + "Host: localhost\r\n"
        + "Content-Type: application/json\r\n"
        + "Accept: application/json, text/event-stream\r\n"
        + "Mcp-Session-Id: sess-42\r\n"
        + "Content-Length: 38\r\n\r\n"
        + '{"jsonrpc":"2.0","id":1,"method":"ping"}'
    )
    var hreq = parse_mcp_http_request(http_raw)
    assert_true(hreq.valid and hreq.wants_sse() and hreq.session_id == "sess-42")
    var hresp = format_mcp_http_json_response(200, '{"jsonrpc":"2.0","id":1,"result":{}}', "sess-42")
    assert_true(hresp.find("HTTP/1.1 200 OK").or_else(-1) == 0 and hresp.find("Mcp-Session-Id: sess-42").or_else(-1) > 0)
    var sse_ev = format_mcp_sse_event("message", '{"ok":true}', "evt-1")
    var sse_http = format_mcp_http_sse_response([sse_ev], "sess-42")
    assert_true(sse_http.find("text/event-stream").or_else(-1) > 0 and sse_http.find("event: message").or_else(-1) > 0)

    var full_tools = _mcp_tools_list_json(False)
    var p0 = mcp_paginate_tools_list_json(full_tools, "", 10)
    assert_true(p0.find('"nextCursor":"10"').or_else(-1) > 0)
    var p_end = mcp_paginate_tools_list_json(full_tools, "1000", 10)
    assert_true(p_end.find("nextCursor").or_else(-1) < 0)

    assert_true(mcp_scope_allows_tool(MCP_SCOPE_READ_ONLY, "ecs.query_entities"))
    assert_false(mcp_scope_allows_tool(MCP_SCOPE_READ_ONLY, "ecs.spawn_entity"))
    assert_true(mcp_scope_allows_tool(MCP_SCOPE_ASSETS_ONLY, "asset.import"))
    assert_false(mcp_scope_allows_tool(MCP_SCOPE_ASSETS_ONLY, "ecs.despawn_entity"))
    assert_true(mcp_scope_allows_tool(MCP_SCOPE_FULL_EDITOR, "ecs.despawn_entity"))

    var hmac_pair = create_default_mcp_hmac_auth(True, "0123456789abcdef0123456789abcdef")
    assert_true(hmac_pair[0])
    var signer = hmac_pair[1].copy()
    var verifier = signer.clone_peer()
    var env_s = sign_mcp_envelope(signer, '{"method":"ping"}')
    assert_true(verify_mcp_envelope(verifier, env_s).ok)

    var tl = ProfileTimeline()
    tl.frame = 2
    var telem = tl.export_remote_telemetry_json(10)
    assert_true(telem.find('"schema":"flint.profiler.telemetry.v1"').or_else(-1) >= 0)
    var tframe = format_remote_telemetry_tcp_frame(telem)
    assert_equal(len(tframe), 4 + telem.byte_length())

    # 4. Studio Upgrades: Interactive Graph + .flvfx, Multi-Lane Flamegraph, AssetThumbnailCache, Prefab Workflow, PIE Eject Gizmos & Mixed-Value Bulk Edit
    var gi = GraphInspectorState()
    gi.load_vfx_graph("Fireball", [String("Spawn"), String("Force")], [String("vfx.spawn"), String("vfx.force")], [(0, 1)])
    assert_equal(gi.mode, GRAPH_MODE_VFX_GRAPH)
    var n2 = gi.add_node("Render", "vfx.ribbon")
    assert_equal(n2, 2)
    assert_true(gi.connect_pin(1, 0, 2, 0))
    assert_false(gi.connect_pin(2, 0, 0, 0))  # cycle rejected
    assert_true(gi.disconnect_pin(1, 2, 0, 0))
    assert_true(gi.remove_node(2))
    assert_equal(len(gi.nodes), 2)
    assert_true(gi.to_json().find('"mode":"vfx_graph"').or_else(-1) >= 0)

    var prof_st = ProfilerPanelState()
    var evs = List[DisplayEvent]()
    evs.append(DisplayEvent(0, 0, 0, Float32(0.0), Float32(2.0)))
    evs.append(DisplayEvent(1, 0, 1, Float32(0.2), Float32(1.4)))
    evs.append(DisplayEvent(2, 0, 2, Float32(0.4), Float32(1.0)))  # depth 2 (true stacking, not depth%2!)
    evs.append(DisplayEvent(3, 1, 0, Float32(0.3), Float32(1.5)))  # Worker thread lane
    prof_st.set_cpu_flamegraph(evs, [String("Frame"), String("Physics"), String("Broadphase"), String("Worker.Job")])
    var gpasses = List[AaaGpuPassTiming]()
    gpasses.append(AaaGpuPassTiming("VisBuffer", UInt64(800_000), Float64(0.8)))
    prof_st.push_frame(Float32(2.0), Float32(0.8), gpasses, RgAliasingMetrics(0, 0, 0, Float32(0.0), 0, 0))
    prof_st.set_flame_window(Float32(2.0), Float32(0.1))
    assert_true(abs(prof_st.flame_zoom - Float32(2.0)) < Float32(1e-4))
    prof_st.selected_frame = 0
    assert_equal(len(prof_st.active_cpu_events()), 4)
    var ui_p = UiContext()
    ui_p.mouse_x = Float32(120.0)
    ui_p.mouse_y = Float32(105.0)
    _ = draw_profiler_panel(ui_p, prof_st, RectF(0.0, 0.0, 500.0, 260.0), StudioTheme())
    assert_true(len(ui_p.draw_list.prims) > 0)

    var ab_st = AssetBrowserPanelState()
    var th0 = ab_st.thumbnail_cache.get_or_generate("models/hero.glb", 2)
    var th1 = ab_st.thumbnail_cache.get_or_generate("models/hero.glb", 2)
    assert_equal(th0, th1)
    assert_equal(ab_st.thumbnail_cache.misses, 1)
    assert_equal(ab_st.thumbnail_cache.hits, 1)

    var st = FlintStudioState()
    var e1 = st.spawn_entity("CrateA", Vec3(0.0, 0.0, 0.0))
    var e2 = st.spawn_entity("CrateB", Vec3(4.0, 0.0, 0.0))
    st.select_entity(e1)
    st.select_entity(e2, multi_select=True)
    var mix = st.compute_selection_mixed_flags()
    assert_true(mix[0])  # positions differ -> mixed_pos == True
    assert_false(mix[2]) # scales match -> mixed_scale == False
    assert_true(st.bulk_rotate_selected(Vec3(0.0, 45.0, 0.0)))
    assert_true(st.bulk_scale_selected(Vec3(2.0, 2.0, 2.0)))
    assert_true(abs(st.entities[e1].scale.x - Float32(2.0)) < Float32(1e-3))

    # PIE Eject & PIE Paused gizmo manipulation allowed
    st.pie.mode = PIE_PLAYING
    st.pie_camera_ejected = False
    assert_false(st.gizmo_interactive_allowed())
    st.pie_camera_ejected = True
    assert_true(st.gizmo_interactive_allowed())
    st.pie_camera_ejected = False
    st.pie.mode = PIE_PAUSED
    assert_true(st.gizmo_interactive_allowed())
    st.pie.mode = 0

    # Prefab Workflow: Create -> Edit Stage -> Exit -> Apply -> Revert -> Unpack
    var pf_dir = _tmp_dir("pod5_pf")
    st.project_root = pf_dir
    var pf_rel = "crate.flprefab"
    var pf_path = pf_dir + "/" + pf_rel
    st.select_entity(e1)
    var cpf = st.create_prefab_from_selection(pf_rel, "CratePrefab")
    assert_true(cpf[0] and cpf[1] == pf_path)
    assert_true(st.app.world.has[PrefabInstanceComponent](st.resolve_entity(e1)))
    assert_true(st.enter_prefab_edit_stage(pf_rel))
    assert_true(st.prefab_edit_active)
    assert_true(st.exit_prefab_edit_stage(save_changes=False))
    assert_false(st.prefab_edit_active)
    assert_true(st.apply_prefab_overrides(e1))
    assert_true(st.revert_prefab_overrides(e1))
    assert_true(st.unpack_prefab(e1))
    assert_false(st.app.world.has[PrefabInstanceComponent](st.resolve_entity(e1)))
    _ = remove_file(pf_path)

    # 5. .flpk v3 Ed25519 signing/verification, ChaCha20-Poly1305 chunk AEAD & CHUNK_COMP_DELTA_PATCH
    var seed32 = List[UInt8](capacity=32)
    var key32 = List[UInt8](capacity=32)
    for i in range(32):
        seed32.append(UInt8(i + 1))
        key32.append(UInt8(0xA0 + i))
    var pub32 = ed25519_public_key(seed32)

    var base_blob = List[UInt8](capacity=128)
    var tgt_blob = List[UInt8](capacity=128)
    for i in range(128):
        base_blob.append(UInt8((i * 7 + 3) & 0xFF))
        tgt_blob.append(UInt8(((i * 7 + 3) if (i < 48 or i >= 64) else (i ^ 0x55)) & 0xFF))
    var delta_patch = flpk_encode_delta_patch(base_blob, tgt_blob)
    var applied = flpk_apply_delta_patch(base_blob, delta_patch)
    assert_true(applied[0] and len(applied[1]) == len(tgt_blob))
    for i in range(len(tgt_blob)):
        assert_equal(applied[1][i], tgt_blob[i])

    var enc_uid = AssetUuid.from_path("sec/secret.bin")
    var enc_ct = flpk_encrypt_chunk_chacha20(key32, enc_uid, UInt16(0), tgt_blob)
    var dec_ok = flpk_decrypt_chunk_chacha20(key32, enc_uid, UInt16(0), enc_ct)
    assert_true(dec_ok[0] and len(dec_ok[1]) == len(tgt_blob))
    var bad_key = key32.copy()
    bad_key[0] ^= UInt8(0xFF)
    assert_false(flpk_decrypt_chunk_chacha20(bad_key, enc_uid, UInt16(0), enc_ct)[0])

    var sec_chunks = List[FlpkBuildChunk]()
    sec_chunks.append(FlpkBuildChunk(enc_uid, "sec/secret.bin", UInt16(0), ASSET_KIND_RAW, enc_ct^, CHUNK_COMP_CHACHA20_POLY1305))
    sec_chunks.append(FlpkBuildChunk(AssetUuid.from_path("sec/delta.bin"), "sec/delta.bin", UInt16(0), ASSET_KIND_RAW, delta_patch^, CHUNK_COMP_DELTA_PATCH))
    var raw_flpk = encode_flpk_v3(sec_chunks)
    var signed_flpk = flpk_sign_archive_ed25519(raw_flpk, seed32)
    assert_true(flpk_verify_archive_ed25519(signed_flpk, pub32))
    var tampered = signed_flpk.copy()
    tampered[20] ^= UInt8(0x01)
    assert_false(flpk_verify_archive_ed25519(tampered, pub32))

    var sec_flpk_path = "/tmp/flint_pod5_sec_" + String(pid) + ".flpk"
    assert_true(write_bytes(sec_flpk_path, raw_flpk))
    var mapped = FlpkV3MappedArchive.open(sec_flpk_path)
    assert_true(mapped.valid)
    var idx_enc = mapped.find_by_path("sec/secret.bin", UInt16(0))
    var idx_dlt = mapped.find_by_path("sec/delta.bin", UInt16(0))
    assert_true(idx_enc >= 0 and idx_dlt >= 0)
    var rd_enc = mapped.read_encrypted_entry_bytes(idx_enc, key32)
    assert_true(rd_enc[0] and len(rd_enc[1]) == len(tgt_blob))
    var rd_dlt = mapped.read_delta_entry_bytes(idx_dlt, base_blob)
    assert_true(rd_dlt[0] and len(rd_dlt[1]) == len(tgt_blob))
    _ = remove_file(sec_flpk_path)

    # 6. AssetServer VRAM mip demotion under pressure + is_mesh_lod streaming in tick()
    var tex_px = List[UInt32](length=32 * 32, fill=UInt32(0xFF2288CC))
    var tex_png = encode_png(tex_px, 32, 32)
    var tm = AssetMeta()
    tm.asset_kind = ASSET_KIND_TEXTURE
    tm.generate_mips = True
    tm.tail_first_mip = 3
    var tbundle = cook_png_texture_bundle(tex_png, tm, "tex/vram_test.png", allow_auto_pool=False)
    assert_true(tbundle.valid)
    var t_flpk = "/tmp/flint_pod5_vram_" + String(pid) + ".flpk"
    assert_true(write_flpk_v3(t_flpk, tbundle.chunks))

    var srv = AssetServer(enable_watcher=False)
    assert_true(srv.mount_flpk(t_flpk))
    var ht = srv.load_texture("tex/vram_test.png")
    assert_true(srv.textures.is_loaded(ht))
    # Force all high-res mips resident while holding a strong ref (`ref_count > 0`)
    srv.request_texture_mips(ht, 0)
    for _ in range(8):
        _ = srv.tick()
    var pre_min = srv.textures.get_ptr(ht).value()[unsafe_offset=0].resident_min_mip
    assert_equal(pre_min, 0)
    var demoted = srv.demote_referenced_mips_under_pressure(target_max_bytes=1)
    assert_true(demoted > 0)
    var post_min = srv.textures.get_ptr(ht).value()[unsafe_offset=0].resident_min_mip
    assert_true(post_min > pre_min)
    _ = remove_file(t_flpk)

    # Wire is_mesh_lod streaming in AssetServer.tick()
    var sph_m = NativeModel()
    sph_m.meshes.append(sphere(Float32(1.0), 12, True))
    var glb_b = encode_native_glb(sph_m)
    var glb_dir = _tmp_dir("pod5_lod")
    var glb_p = glb_dir + "/ball.glb"
    assert_true(write_bytes(glb_p, glb_b))
    var srv2 = AssetServer(enable_watcher=False)
    srv2.loose_root = glb_dir
    var hm = srv2.load_mesh("ball.glb")
    assert_true(srv2.meshes.is_loaded(hm))
    assert_true(srv2.request_mesh_lod(hm, 2))
    var worked = srv2.tick()
    assert_true(worked >= 1)
    assert_true(srv2.meshes.get_ptr(hm).value()[unsafe_offset=0].resident_lod >= 1)
    _ = remove_file(glb_p)

    # 7. v25 Pod 5 P0 Adversarial Security & Data-Integrity Regressions
    # 7a. .flpk v3 random 12B nonces, AAD nonce binding, <28B rejection, mandatory pinned Ed25519 + flag, delta zip-bomb cap
    var enc_ct1 = flpk_encrypt_chunk_chacha20(key32, enc_uid, UInt16(0), tgt_blob)
    var enc_ct2 = flpk_encrypt_chunk_chacha20(key32, enc_uid, UInt16(0), tgt_blob)
    assert_equal(len(enc_ct1), 12 + len(tgt_blob) + 16)
    var nonce_diff = False
    for ni in range(12):
        if enc_ct1[ni] != enc_ct2[ni]:
            nonce_diff = True
            break
    assert_true(nonce_diff, "ChaCha20 chunk encryption must generate a fresh CSPRNG 12B nonce every call")
    var bad_nonce_ct = enc_ct1.copy()
    bad_nonce_ct[0] ^= UInt8(0x80)
    assert_false(flpk_decrypt_chunk_chacha20(key32, enc_uid, UInt16(0), bad_nonce_ct)[0], "Tampered nonce must fail AAD auth")
    var short_slab = List[UInt8](length=27, fill=UInt8(0))
    assert_false(flpk_decrypt_chunk_chacha20(key32, enc_uid, UInt16(0), short_slab)[0], "Slabs < 28 bytes must be rejected")

    # Mandatory pinned expected_pub32 & FLPK_FLAG_SIGNED_ED25519 set + valid mapped header CRC64
    var hdr_flags = (
        UInt32(signed_flpk[8])
        | (UInt32(signed_flpk[9]) << 8)
        | (UInt32(signed_flpk[10]) << 16)
        | (UInt32(signed_flpk[11]) << 24)
    )
    assert_true((hdr_flags & FLPK_FLAG_SIGNED_ED25519) != 0, "flpk_sign_archive_ed25519 must set FLPK_FLAG_SIGNED_ED25519")
    assert_false(flpk_verify_archive_ed25519(signed_flpk, List[UInt8]()), "Empty expected_pub32 must fail closed")
    var attacker_seed = List[UInt8](length=32, fill=UInt8(0x77))
    var attacker_signed = flpk_sign_archive_ed25519(raw_flpk, attacker_seed)
    assert_false(flpk_verify_archive_ed25519(attacker_signed, pub32), "Attacker self-signed archive must fail pinned verification")
    var signed_flpk_path = "/tmp/flint_pod5_signed_" + String(pid) + ".flpk"
    assert_true(write_bytes(signed_flpk_path, signed_flpk))
    var mapped_signed = FlpkV3MappedArchive.open(signed_flpk_path)
    assert_true(mapped_signed.valid, "Signed .flpk with updated FLPK_FLAG_SIGNED_ED25519 must keep valid header CRC64")
    _ = remove_file(signed_flpk_path)

    # Hostile 25-byte FDLT zip-bomb claiming 1 GiB target must fail fast without allocating 1 GiB
    var bomb = List[UInt8](length=25, fill=UInt8(0))
    bomb[0] = UInt8(FLPK_DELTA_MAGIC & 0xFF)
    bomb[1] = UInt8((FLPK_DELTA_MAGIC >> 8) & 0xFF)
    bomb[2] = UInt8((FLPK_DELTA_MAGIC >> 16) & 0xFF)
    bomb[3] = UInt8((FLPK_DELTA_MAGIC >> 24) & 0xFF)
    # tgt_len = 1_000_000_000 (0x3B9ACA00)
    bomb[4] = 0x00; bomb[5] = 0xCA; bomb[6] = 0x9A; bomb[7] = 0x3B
    var bcrc = crc64_ecma(base_blob)
    for bi in range(8):
        bomb[8 + bi] = UInt8((bcrc >> UInt64(bi * 8)) & UInt64(0xFF))
    bomb[24] = UInt8(0)  # OP_END
    assert_false(flpk_apply_delta_patch(base_blob, bomb)[0], "Hostile 1 GiB FDLT zip-bomb must be rejected safely")

    # 7b. Crash ABI offsets, standard 168B/56B MDMP streams, ELF64 overflow safety & Profiler JSON escaping
    assert_equal(MACOS_SIGINFO_ADDR_OFFSET, 24)
    assert_equal(MACOS_UCONTEXT_MCONTEXT_OFFSET, 48)
    assert_equal(Int(MINIDUMP_EXCEPTION_STREAM_BYTES), 168)
    assert_equal(Int(MINIDUMP_SYSTEM_INFO_BYTES), 56)
    var mdmp_exc_sz = UInt32(mdmp[36]) | (UInt32(mdmp[37]) << 8) | (UInt32(mdmp[38]) << 16) | (UInt32(mdmp[39]) << 24)
    var mdmp_sys_sz = UInt32(mdmp[48]) | (UInt32(mdmp[49]) << 8) | (UInt32(mdmp[50]) << 16) | (UInt32(mdmp[51]) << 24)
    assert_equal(Int(mdmp_exc_sz), 168)
    assert_equal(Int(mdmp_sys_sz), 56)
    assert_equal(len(mdmp), 32 + 36 + 168 + 56 + String("flint-mdmp build_id=test-id").byte_length() + 1)

    # Hostile ELF64 with 0xFFFFFFFFFFFFFFFF sh_size / sh_offset overflow must not crash or OOB
    var bad_elf = List[UInt8](length=128, fill=UInt8(0))
    bad_elf[0] = 0x7F; bad_elf[1] = 0x45; bad_elf[2] = 0x4C; bad_elf[3] = 0x46
    bad_elf[4] = 2; bad_elf[5] = 1
    bad_elf[40] = 64  # shoff = 64
    bad_elf[58] = 64  # shentsize = 64
    bad_elf[60] = 1   # shnum = 1
    bad_elf[64 + 4] = 2  # SHT_SYMTAB
    for k in range(8):
        bad_elf[64 + 24 + k] = UInt8(0xFF)  # sh_offset = UINT64_MAX
        bad_elf[64 + 32 + k] = UInt8(0xFF)  # sh_size = UINT64_MAX
    assert_equal(len(parse_elf64_symtab(bad_elf)), 0)
    assert_equal(len(parse_elf64_dwarf_line(bad_elf)), 0)

    # Profiler remote telemetry JSON escaping for hostile zone names
    var tl_esc = ProfileTimeline()
    _ = tl_esc.register_zone('bad"zone\\line\nbreak')
    tl_esc.frame = 1
    var telem_esc = tl_esc.export_remote_telemetry_json(5)
    var telem_doc = parse_json(_str_bytes(telem_esc))
    assert_true(telem_doc.valid, "export_remote_telemetry_json must produce valid escaped JSON for special zone names")

    # 7c. MCP HTTP smuggling, CRLF/SSE injection, fail-closed RBAC, per-client scope & 64-char hex HMAC
    assert_false(parse_mcp_http_request(_str_bytes("POST /mcp HTTP/1.1\r\nContent-Length: -5\r\n\r\n{}")).valid)
    assert_false(parse_mcp_http_request(_str_bytes("POST /mcp HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}")).valid)
    assert_false(parse_mcp_http_request(_str_bytes("POST /mcp HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")).valid)
    assert_false(parse_mcp_http_request(_str_bytes("POST /mcp_evil HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}")).valid)
    assert_false(parse_mcp_http_request(_str_bytes("POST /mcp HTTP/9.9\r\nContent-Length: 2\r\n\r\n{}")).valid)
    assert_true(parse_mcp_http_request(_str_bytes("POST /mcp?s=1 HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}")).valid)

    var crlf_json_resp = format_mcp_http_json_response(200, "{}", "good\r\nX-Injected: evil")
    assert_true(crlf_json_resp.find("X-Injected").or_else(-1) < 0, "CRLF-injected session_id must be rejected in HTTP JSON response")
    var crlf_sse_resp = format_mcp_http_sse_response([String("data: {}\n\n")], "good\r\nX-Injected: evil")
    assert_true(crlf_sse_resp.find("X-Injected").or_else(-1) < 0, "CRLF-injected session_id must be rejected in HTTP SSE response")
    var safe_sse = format_mcp_sse_event("bad\nevent:evil", "line1\nevent: forged\r\nline2", "id\nbad")
    assert_true(safe_sse.find("event:evil").or_else(-1) < 0 and safe_sse.find("id: id").or_else(-1) < 0)
    assert_true(safe_sse.find("data: line1\ndata: event: forged\ndata: line2\n\n").or_else(-1) >= 0)

    # Fail-closed RBAC + capture disk-write block + per-client scope isolation
    assert_equal(mcp_scope_from_name("UNKNOWN_TYPO"), MCP_SCOPE_READ_ONLY)
    assert_equal(mcp_scope_from_name("FULL_EDITOR"), MCP_SCOPE_FULL_EDITOR)
    assert_false(mcp_scope_allows_tool_call(MCP_SCOPE_READ_ONLY, "render.capture_viewport", True))
    assert_false(mcp_scope_allows_tool_call(MCP_SCOPE_READ_ONLY, "render.capture_multiview", True))
    assert_false(mcp_scope_allows_tool_call(MCP_SCOPE_READ_ONLY, "render.capture_turntable_gif", True))
    assert_true(mcp_scope_allows_tool_call(MCP_SCOPE_READ_ONLY, "render.capture_multiview", False))
    var mcp_srv = McpServerV2()
    mcp_srv.select_client(1)
    mcp_srv.client_scope = MCP_SCOPE_READ_ONLY
    mcp_srv.select_client(2)
    assert_equal(mcp_srv.client_scope, MCP_SCOPE_FULL_EDITOR, "Client 2 must not inherit Client 1's READ_ONLY scope")
    mcp_srv.select_client(1)
    assert_equal(mcp_srv.client_scope, MCP_SCOPE_READ_ONLY, "Client 1 must retain its READ_ONLY scope across switches")

    # 64-char hex HMAC secret decoded into 32 raw bytes matching run_mcp_connect_stdio
    var hex64 = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
    var hmac_hex = create_default_mcp_hmac_auth(True, hex64)
    assert_true(hmac_hex[0])
    assert_equal(len(hmac_hex[1].secret), 32, "64-char hex secret must decode to 32 raw key bytes")
    assert_equal(Int(hmac_hex[1].secret[0]), 0x00)
    assert_equal(Int(hmac_hex[1].secret[1]), 0x01)
    assert_equal(Int(hmac_hex[1].secret[31]), 0x1F)

    # 7d. Prefab Edit Stage data-loss guards: block Ctrl+S & autosave, confine path, isolate undo, rollback on bad prefab
    var pf_guard_dir = _tmp_dir("pod5_pf_guard")
    var st_pf = FlintStudioState()
    st_pf.project_root = pf_guard_dir
    var main_scene_p = pf_guard_dir + "/main.flscn"
    st_pf.scene_file_path = main_scene_p
    var pe_main = st_pf.spawn_entity("HeroMain", Vec3(1.0, 2.0, 3.0))
    var pe_other = st_pf.spawn_entity("FloorMain", Vec3(0.0, -1.0, 0.0))
    assert_true(st_pf.save_scene_file(main_scene_p))
    assert_equal(st_pf._resolve_prefab_disk_path("../../escape.flprefab"), "")
    assert_equal(st_pf._resolve_prefab_disk_path("/etc/passwd"), "")
    st_pf.select_entity(pe_main)
    var g_pf = st_pf.create_prefab_from_selection("hero.flprefab", "HeroPrefab")
    assert_true(g_pf[0])
    var undo_before = len(st_pf.undo_stack)
    assert_true(st_pf.enter_prefab_edit_stage("hero.flprefab"))
    assert_true(st_pf.prefab_edit_active)
    assert_equal(len(st_pf.undo_stack), 0, "Prefab Edit Stage must isolate undo stack from main scene")
    assert_false(st_pf.save_scene_file(main_scene_p), "save_scene_file must be blocked while Prefab Edit Stage is active")
    assert_false(st_pf.write_autosave(), "write_autosave must be blocked while Prefab Edit Stage is active")
    assert_true(st_pf.exit_prefab_edit_stage(save_changes=True))
    assert_false(st_pf.prefab_edit_active)
    assert_equal(len(st_pf.undo_stack), undo_before, "Main scene undo stack must be restored on Prefab Edit Stage exit")
    assert_equal(st_pf.live_entity_count(), 2, "Both main scene entities must survive Prefab Edit Stage roundtrip")
    # Corrupted prefab instantiation rollback: write a cyclic/invalid prefab JSON that causes instantiate() to raise
    var bad_pf_p = pf_guard_dir + "/broken.flprefab"
    var bad_pf_bytes = _str_bytes(
        '{"name":"Broken","nodes":[{"name":"N0","parent_slot":-1,"components":{"UnknownBogusComponent":{}}}],"nested_refs":[]}'
    )
    assert_true(write_bytes(bad_pf_p, bad_pf_bytes))
    assert_false(st_pf.enter_prefab_edit_stage("broken.flprefab"))
    assert_false(st_pf.prefab_edit_active, "Failed enter_prefab_edit_stage must reset prefab_edit_active=False")
    assert_equal(st_pf.live_entity_count(), 2, "Failed enter_prefab_edit_stage must restore all main scene entities")
    _ = pe_other
    _ = remove_file(g_pf[1])
    _ = remove_file(bad_pf_p)
    _ = remove_file(main_scene_p)


def _r8_test_surface_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var rgh = dsl.param_float("roughness", Float32(0.40), Float32(0.05), Float32(1.0))
    return SurfaceShaderOutputs(base_color=inp.color, roughness=rgh)


def test_r8_v31_graph_live_recompile_ring_flamegraph_vram_lod() raises:
    print("  [6/6] R8 v31: Graph live recompile & .flvfx compile, ring-buffered zero-copy flamegraph pan/tooltip, AssetServer VRAM mip release & mesh LOD slab streaming...")
    var pid = Int(external_call["getpid", Int32]())

    # 1. Node Graph live add_node/connect_pin -> apply_edits_to_shader_ir() -> eject_to_mojo() + compile_vfx_graph_to_flvfx()
    var sh = SurfaceShader("r8_live_mat", _r8_test_surface_eval)
    var ir0 = sh.compile_ir()
    var gi = GraphInspectorState()
    gi.load_shader_ir(ir0)
    assert_equal(gi.mode, GRAPH_MODE_SHADER_IR)
    var base_insts = gi.cached_shader_ir.inst_count()

    # Add a new SSA node (`sin` labeled via add_node) and wire input -> new node -> output
    var sin_idx = gi.add_node("sin", "f32")
    var out_idx = -1
    for i in range(len(gi.nodes)):
        if gi.nodes[i].title.startswith("out."):
            out_idx = i
            break
    assert_true(sin_idx > 0 and out_idx >= 0)
    assert_true(gi.connect_pin(0, 0, sin_idx, 0))
    assert_true(gi.connect_pin(sin_idx, 0, out_idx, 1))
    assert_true(gi.apply_edits_to_shader_ir())
    assert_true(gi.cached_shader_ir.inst_count() > base_insts)
    assert_true(gi.live_compile_count >= 1)
    assert_false(gi.params_dirty)
    var ej = gi.eject_to_mojo()
    assert_true(ej[1].find("sin_f(").or_else(-1) >= 0, "Ejected Mojo source must reflect live added `sin` SSA node using real `sin_f(` API")
    assert_true(ej[1].find("dsl.sin(").or_else(-1) < 0, "Ejected Mojo source must not emit nonexistent `dsl.sin(`")
    assert_true(validate_ir(gi.cached_shader_ir).valid, "Rebuilt Shader IR must pass validate_ir()")

    # Test interactive UI buttons in draw_graph_inspector_panel (VFX tab + [+ Node] + [Compile/Apply] + [Delete])
    var ui_g = UiContext()
    var rect_g = RectF(0.0, 0.0, 560.0, 320.0)
    # Click VFX tab (x0=8, widths: 72+4 + 82+4 + 82+4 = 248 -> VFX tab starts at 256, y=8..30)
    ui_g.mouse_x = Float32(270.0)
    ui_g.mouse_y = Float32(18.0)
    ui_g.mouse_pressed_l = True
    ui_g.mouse_down_l = True
    _ = draw_graph_inspector_panel(ui_g, gi, rect_g, StudioTheme())
    assert_equal(gi.mode, GRAPH_MODE_VFX_GRAPH)
    assert_true(len(gi.nodes) >= 3)

    # Click [+ Node] button (y = 8 + 22 + 5 = 35..55, x = 8..66)
    var n_before_add = len(gi.nodes)
    ui_g.mouse_x = Float32(30.0)
    ui_g.mouse_y = Float32(44.0)
    var act_add = draw_graph_inspector_panel(ui_g, gi, rect_g, StudioTheme())
    assert_equal(act_add.kind, GRAPH_ACT_NODE_ADDED)
    assert_equal(len(gi.nodes), n_before_add + 1)

    # Click [Compile/Apply] in VFX mode -> emits schema-valid .flvfx JSON!
    # x = 8 + 58 + 4 + 52 + 4 = 126..216, y = 35..55
    ui_g.mouse_x = Float32(160.0)
    ui_g.mouse_y = Float32(44.0)
    var act_cmp = draw_graph_inspector_panel(ui_g, gi, rect_g, StudioTheme())
    assert_equal(act_cmp.kind, GRAPH_ACT_COMPILE_APPLY)
    assert_true(act_cmp.ejected_source.find('"format":"flvfx"').or_else(-1) >= 0)
    var parsed_vfx = EffectTree.from_json(act_cmp.ejected_source)
    var vfx_val = validate_effect_tree(parsed_vfx)
    assert_true(vfx_val.valid, "Compiled .flvfx graph must pass validate_effect_tree")
    assert_equal(len(parsed_vfx.elements), len(gi.nodes))

    # Also test direct compile_vfx_graph_to_flvfx() and [Delete] button
    var direct_flvfx = gi.compile_vfx_graph_to_flvfx()
    assert_true(direct_flvfx.find('"format":"flvfx"').or_else(-1) >= 0)
    ui_g.mouse_x = Float32(90.0)  # Delete button x = 70..122
    ui_g.mouse_y = Float32(44.0)
    var act_del = draw_graph_inspector_panel(ui_g, gi, rect_g, StudioTheme())
    assert_equal(act_del.kind, GRAPH_ACT_NODE_DELETED)
    assert_equal(len(gi.nodes), n_before_add)

    # 2. Ring-Buffered Zero-Copy ProfilerPanelState: O(1) push >120 frames, 256-span cap, drag pan & hover tooltip
    var pstate = ProfilerPanelState()
    var znames: List[String] = [String("MainFrame"), String("HotKernel"), String("TinyLeaf")]
    var many_evs = List[DisplayEvent](capacity=512)
    # 510 tiny spans (0.01ms) + 2 hot spans (4.0ms & 3.0ms) -> top-256 cap MUST retain the hot spans!
    many_evs.append(DisplayEvent(0, 0, 0, Float32(0.0), Float32(10.0)))
    many_evs.append(DisplayEvent(1, 0, 1, Float32(1.0), Float32(5.0)))
    for i in range(510):
        var t0 = Float32(i) * Float32(0.015)
        many_evs.append(DisplayEvent(2, 0, 2, t0, t0 + Float32(0.01)))
    pstate.set_cpu_flamegraph(many_evs, znames)
    var g_list = List[AaaGpuPassTiming]()
    g_list.append(AaaGpuPassTiming("DeferredLighting", UInt64(2_000_000), Float64(2.0)))

    # Push 150 frames (> PROF_HISTORY_CAP=120) -> ring wraps in O(1) without pop(0)
    for fi in range(150):
        pstate.push_frame(Float32(10.0), Float32(2.0) + Float32(fi % 5) * Float32(0.1), g_list, RgAliasingMetrics(0, 0, 0, Float32(0.0), 0, 0))
    assert_equal(pstate.frame_count(), PROF_HISTORY_CAP)
    assert_equal(len(pstate.frames), PROF_HISTORY_CAP)
    assert_equal(pstate.ring_head, 30)  # (150 - 120) % 120 == 30
    assert_equal(pstate.frame_at(0).frame_index, 31)
    assert_equal(pstate.frame_at(PROF_HISTORY_CAP - 1).frame_index, 150)

    # Verify per-frame history span cap = MAX_HISTORY_SPANS_PER_FRAME (256) and top-cost spans preserved
    pstate.selected_frame = PROF_HISTORY_CAP - 1
    assert_equal(len(pstate.active_cpu_events_ref()), MAX_HISTORY_SPANS_PER_FRAME)
    assert_equal(pstate.active_cpu_events_ref()[0].zone, 0)
    assert_equal(pstate.active_cpu_events_ref()[1].zone, 1)

    # Verify interactive zoom, horizontal mouse drag pan (`flame_pan_ms`), and hover tooltip with % of frame
    pstate.set_flame_window(Float32(4.0), Float32(0.0))
    var ui_prof = UiContext()
    var prect = RectF(0.0, 0.0, 520.0, 260.0)
    # Press and drag left inside flamegraph track -> advances flame_pan_ms > 0
    ui_prof.mouse_x = Float32(220.0)
    ui_prof.mouse_y = Float32(110.0)
    ui_prof.mouse_pressed_l = True
    ui_prof.mouse_down_l = True
    ui_prof.mouse_delta_x = Float32(-60.0)
    _ = draw_profiler_panel(ui_prof, pstate, prect, StudioTheme())
    assert_true(pstate.is_panning_flame)
    assert_true(pstate.flame_pan_ms > Float32(0.1), "Horizontal drag pan must update flame_pan_ms")

    # Reset zoom/pan and hover over MainFrame (depth 0, y = body_r.y(76) + 20 = 96..107.5, x = track_x(72)..506)
    pstate.reset_flame_window()
    ui_prof.mouse_pressed_l = False
    ui_prof.mouse_down_l = False
    ui_prof.mouse_delta_x = Float32(0.0)
    ui_prof.mouse_x = Float32(140.0)
    ui_prof.mouse_y = Float32(100.0)
    _ = draw_profiler_panel(ui_prof, pstate, prect, StudioTheme())
    assert_true(pstate.hovered_span_tooltip.find("MainFrame").or_else(-1) >= 0)
    assert_true(pstate.hovered_span_tooltip.find("lane=CPU Main").or_else(-1) >= 0)
    assert_true(pstate.hovered_span_tooltip.find("depth=0").or_else(-1) >= 0)
    assert_true(pstate.hovered_span_tooltip.find("% of frame").or_else(-1) >= 0)

    # 3. AssetServer real VRAM mip byte release + pending_vram_mip_releases + Mesh LOD slab streaming
    var vpx = List[UInt32](length=32 * 32, fill=UInt32(0xFF33AA77))
    var vpng = encode_png(vpx, 32, 32)
    var vmeta = AssetMeta()
    vmeta.asset_kind = ASSET_KIND_TEXTURE
    vmeta.generate_mips = True
    vmeta.tail_first_mip = 3
    var vbundle = cook_png_texture_bundle(vpng, vmeta, "tex/r8_vram_release.png", allow_auto_pool=False)
    assert_true(vbundle.valid)
    var v_flpk = "/tmp/flint_r8_v31_vram_" + String(pid) + ".flpk"
    assert_true(write_flpk_v3(v_flpk, vbundle.chunks))

    var asrv = AssetServer(enable_watcher=False)
    assert_true(asrv.mount_flpk(v_flpk))
    var htex = asrv.load_texture("tex/r8_vram_release.png")
    asrv.request_texture_mips(htex, 0)
    for _ in range(8):
        _ = asrv.tick()
    assert_equal(asrv.textures.get_ptr(htex).value()[unsafe_offset=0].resident_min_mip, 0)
    # Seed GPU VRAM residency on the texture slot to verify real VRAM byte decrement & release descriptors
    var init_vram = 65536
    assert_true(asrv.textures.set_slot_vram_bytes(htex, init_vram))
    assert_equal(asrv.textures.vram_live_bytes, init_vram)
    assert_equal(asrv.total_vram_live_bytes(), init_vram)

    var n_dem = asrv.demote_referenced_mips_under_pressure(target_max_bytes=1)
    assert_true(n_dem >= 1)
    assert_true(asrv.textures.vram_live_bytes < init_vram, "Demoting mips must decrement textures.vram_live_bytes")
    assert_true(asrv.total_vram_live_bytes() < init_vram)
    assert_equal(asrv.pending_vram_mip_release_count(), n_dem)
    var releases = asrv.drain_pending_vram_mip_releases()
    assert_equal(len(releases), n_dem)
    assert_equal(asrv.pending_vram_mip_release_count(), 0)
    assert_true(releases[0].released_vram_bytes > 0 and releases[0].new_min_mip > releases[0].released_mip)
    _ = remove_file(v_flpk)

    # Mesh LOD slab streaming updates resident_lod, resident_lod_slab & slot_cpu_bytes (no 2x CPU+VRAM double-counting when headless)
    var lod_model = NativeModel()
    lod_model.meshes.append(sphere(Float32(1.0), 16, True))
    var lod_glb = encode_native_glb(lod_model)
    var lod_dir = _tmp_dir("r8_v31_lod")
    var lod_p = lod_dir + "/orb.glb"
    assert_true(write_bytes(lod_p, lod_glb))
    var msrv = AssetServer(enable_watcher=False)
    msrv.loose_root = lod_dir
    var hmesh = msrv.load_mesh("orb.glb")
    assert_true(msrv.meshes.is_loaded(hmesh))
    assert_true(msrv.request_mesh_lod(hmesh, 0))
    assert_true(msrv.tick() >= 1)
    var cpu_lod0 = msrv.meshes.cpu_live_bytes
    var slab_lod0 = len(msrv.meshes.get_ptr(hmesh).value()[unsafe_offset=0].resident_lod_slab)
    assert_equal(msrv.meshes.vram_live_bytes, 0)
    assert_equal(msrv.meshes.live_bytes, cpu_lod0)
    assert_true(slab_lod0 > 0)

    assert_true(msrv.request_mesh_lod(hmesh, 2))
    assert_true(msrv.tick() >= 1)
    var cpu_lod2 = msrv.meshes.cpu_live_bytes
    var slab_lod2 = len(msrv.meshes.get_ptr(hmesh).value()[unsafe_offset=0].resident_lod_slab)
    assert_true(msrv.meshes.get_ptr(hmesh).value()[unsafe_offset=0].resident_lod >= 1)
    assert_equal(msrv.meshes.vram_live_bytes, 0)
    assert_equal(msrv.meshes.live_bytes, cpu_lod2)
    assert_true(slab_lod2 > 0 and slab_lod2 < slab_lod0 and cpu_lod2 < cpu_lod0)
    _ = remove_file(lod_p)
    _ = lod_dir


def test_r10_v33_zero_p0_graph_profiler_assets() raises:
    print("  [7/7] R10 v33: Zero-P0 Graph IR validation/VFX tab/params, Profiler empty-ring/NaN/Inf hardening & AssetServer gen-guard/no-2x-LOD...")
    var pid = Int(external_call["getpid", Int32]())
    var f32_nan = bitcast[DType.float32](UInt32(0x7FC00000))
    var f32_inf = bitcast[DType.float32](UInt32(0x7F800000))
    var f64_nan = Float64(f32_nan)

    # 1. GraphInspectorState: valid SSA IR with defining input/param insts, no duplicate header nodes, no self-use,
    #    VFX tab clear, owner_node_id preservation/shifting, NaN param guard, cycle check in load_vfx_graph
    var sh = SurfaceShader("r10_valid_mat", _r8_test_surface_eval)
    var ir0 = sh.compile_ir()
    assert_true(validate_ir(ir0).valid)
    var gi = GraphInspectorState()
    gi.load_shader_ir(ir0)
    # No duplicate header IR_OP_INPUT / IR_OP_PARAM_F32 visual nodes
    var input_vis_count = 0
    for i in range(len(gi.nodes)):
        if gi.nodes[i].title == "input" or gi.nodes[i].title == "param_f32":
            input_vis_count += 1
    assert_equal(input_vis_count, 0, "load_shader_ir must not duplicate header input/param insts as extra visual nodes")

    # Add an orphan op node (would have caused self-use before R10) and rebuild -> must still pass validate_ir()!
    var orphan_gi = GraphInspectorState()
    orphan_gi.mode = GRAPH_MODE_SHADER_IR
    _ = orphan_gi.add_node("sin", "f32")
    assert_true(orphan_gi.apply_edits_to_shader_ir())
    assert_true(validate_ir(orphan_gi.cached_shader_ir).valid, "Orphan first op node must never emit self-use SSA")

    # Removing visual node 0 in Shader IR mode must NOT delete ShaderParamBlock slot-0 param!
    var params_before_del = len(gi.params)
    assert_true(params_before_del >= 1)
    assert_true(gi.remove_node(0))
    assert_equal(len(gi.params), params_before_del, "remove_node in GRAPH_MODE_SHADER_IR must not match param slot against nd.id")

    # Re-load Shader IR, switch to VFX tab via UI click -> must clear stale Shader IR nodes and load real 3-node VFX graph!
    gi.load_shader_ir(ir0)
    assert_true(len(gi.nodes) > 3)
    var ui_tab = UiContext()
    ui_tab.mouse_x = Float32(270.0)
    ui_tab.mouse_y = Float32(18.0)
    ui_tab.mouse_pressed_l = True
    ui_tab.mouse_down_l = True
    _ = draw_graph_inspector_panel(ui_tab, gi, RectF(0.0, 0.0, 560.0, 320.0), StudioTheme())
    assert_equal(gi.mode, GRAPH_MODE_VFX_GRAPH)
    assert_equal(len(gi.nodes), 3, "Switching into VFX tab from populated Shader IR must load clean 3-node VFX graph")
    assert_equal(gi.nodes[0].title, "Spawn")
    assert_equal(gi.nodes[1].title, "Force")
    assert_equal(gi.nodes[2].title, "Render")

    # VFX NaN/Inf param guard + cycle check in load_vfx_graph
    gi.load_vfx_graph("CycleTest", [String("Spawn"), String("Render")], [String("vfx.spawn"), String("vfx.ribbon")], [(0, 1), (1, 0)])
    assert_equal(len(gi.edges), 1, "load_vfx_graph must reject cyclic back-edges")
    gi.params.append(SafeGraphParam(0, "spawn_count", f32_nan, Float32(1.0), Float32(100.0)))
    gi.params.append(SafeGraphParam(0, "radius", f32_inf, Float32(0.1), Float32(10.0)))
    var flvfx_safe = gi.compile_vfx_graph_to_flvfx()
    var vfx_doc = EffectTree.from_json(flvfx_safe)
    assert_true(validate_effect_tree(vfx_doc).valid, "compile_vfx_graph_to_flvfx must sanitize NaN/Inf params")

    # BehaviorTree remove_node shifts owner_node_id > node_idx
    var bt = BehaviorTree()
    _ = bt.begin_sequence()
    _ = bt.add_action(1)
    _ = bt.add_wait(Float32(1.5))
    bt.end_composite()
    var bt_gi = GraphInspectorState()
    bt_gi.load_behavior_tree(bt, BtExecutionState(), Blackboard(), "Guard")
    assert_equal(len(bt_gi.params), 1)
    assert_equal(bt_gi.params[0].owner_node_id, 2)  # Sequence=0, Action=1, Wait=2
    assert_true(bt_gi.remove_node(1))
    assert_equal(len(bt_gi.params), 1)
    assert_equal(bt_gi.params[0].owner_node_id, 1, "remove_node in BT mode must decrement owner_node_id > node_idx")

    # 2. ProfilerPanelState: empty-ring frame_at(0) safe, NaN/Inf zoom/pan/events safe, wraparound selected_frame reset,
    #    empty historical frame respected, identify_bottleneck scans active_gpu_passes_ref()
    var empty_prof = ProfilerPanelState()
    assert_equal(empty_prof.frame_at(0).frame_index, 0, "Empty-ring frame_at(0) must safely return sentinel sample")
    assert_equal(empty_prof.frame_at(-5).frame_index, 0)

    var nan_prof = ProfilerPanelState()
    nan_prof.flame_zoom = f32_nan
    nan_prof.flame_pan_ms = f32_inf
    var bad_evs = List[DisplayEvent]()
    bad_evs.append(DisplayEvent(0, 0, 0, Float32(0.0), f32_nan))
    bad_evs.append(DisplayEvent(1, 0, 0, Float32(0.1), Float32(1.2)))
    nan_prof.set_cpu_flamegraph(bad_evs, [String("BadSpan"), String("GoodSpan")])
    var bad_gpu = List[AaaGpuPassTiming]()
    bad_gpu.append(AaaGpuPassTiming("BadPass", UInt64(0), f64_nan))
    bad_gpu.append(AaaGpuPassTiming("RealPass", UInt64(1_500_000), Float64(1.5)))
    nan_prof.push_frame(Float32(2.0), Float32(1.5), bad_gpu, RgAliasingMetrics(0, 0, 0, Float32(0.0), 0, 0))
    var ui_nan = UiContext()
    _ = draw_profiler_panel(ui_nan, nan_prof, RectF(0.0, 0.0, 500.0, 260.0), StudioTheme())
    assert_true(isfinite(nan_prof.flame_zoom) and nan_prof.flame_zoom >= Float32(1.0) and nan_prof.flame_zoom <= Float32(64.0))
    assert_true(isfinite(nan_prof.flame_pan_ms) and nan_prof.flame_pan_ms >= Float32(0.0))
    assert_true(nan_prof.identify_bottleneck().find("RealPass").or_else(-1) >= 0)

    # Ring wraparound resets selected_frame == 0 to -1, and active_gpu_passes_ref / identify_bottleneck track selected frame
    var wrap_prof = ProfilerPanelState()
    var p_early = List[AaaGpuPassTiming]()
    p_early.append(AaaGpuPassTiming("EarlyPass", UInt64(3_000_000), Float64(3.0)))
    var p_late = List[AaaGpuPassTiming]()
    p_late.append(AaaGpuPassTiming("LatePass", UInt64(1_000_000), Float64(1.0)))
    wrap_prof.push_frame(Float32(1.0), Float32(3.0), p_early, RgAliasingMetrics(0, 0, 0, Float32(0.0), 0, 0))
    for _ in range(PROF_HISTORY_CAP - 1):
        wrap_prof.push_frame(Float32(1.0), Float32(1.0), p_late, RgAliasingMetrics(0, 0, 0, Float32(0.0), 0, 0))
    wrap_prof.selected_frame = 0
    assert_true(wrap_prof.identify_bottleneck().find("EarlyPass").or_else(-1) >= 0, "identify_bottleneck must scan selected frame's active_gpu_passes_ref")
    # One more push evicts logical frame 0 -> selected_frame MUST reset to -1!
    wrap_prof.push_frame(Float32(1.0), Float32(1.0), p_late, RgAliasingMetrics(0, 0, 0, Float32(0.0), 0, 0))
    assert_equal(wrap_prof.selected_frame, -1, "Ring wraparound must reset selected_frame==0 to -1")

    # 3. AssetServer: generation-mismatch upload rejected, eviction purges queued uploads & releases,
    #    headless demotion emits zero spurious VRAM releases & drops finer queued mips, no 2x LOD double-counting
    var tpx = List[UInt32](length=32 * 32, fill=UInt32(0xFF4499EE))
    var tpng = encode_png(tpx, 32, 32)
    var tm_a = AssetMeta()
    tm_a.asset_kind = ASSET_KIND_TEXTURE
    tm_a.generate_mips = True
    tm_a.tail_first_mip = 3
    var tb_a = cook_png_texture_bundle(tpng, tm_a, "tex/r10_a.png", allow_auto_pool=False)
    var tb_b = cook_png_texture_bundle(tpng, tm_a, "tex/r10_b.png", allow_auto_pool=False)
    assert_true(tb_a.valid and tb_b.valid)
    var flpk_a = "/tmp/flint_r10_a_" + String(pid) + ".flpk"
    var flpk_b = "/tmp/flint_r10_b_" + String(pid) + ".flpk"
    assert_true(write_flpk_v3(flpk_a, tb_a.chunks))
    assert_true(write_flpk_v3(flpk_b, tb_b.chunks))

    var gsrv = AssetServer(enable_watcher=False)
    assert_true(gsrv.mount_flpk(flpk_a))
    assert_true(gsrv.mount_flpk(flpk_b))
    var ha = gsrv.load_texture("tex/r10_a.png", progressive=True)
    assert_true(gsrv.textures.is_loaded(ha))
    var slot_a = Int(ha.slot())
    var gen_a = ha.generation()
    assert_true(len(gsrv.streamer.upload_queue) > 0)

    # Unload ha -> eviction hook must purge queued uploads for slot_a immediately!
    assert_true(gsrv.textures.unload(ha))
    assert_equal(len(gsrv.streamer.upload_queue), 0, "Evicting texture slot must purge queued uploads for that slot")

    # Load hb into recycled slot_a (bumped generation!), manually inject stale gen_a upload -> tick() MUST reject it!
    var hb = gsrv.load_texture("tex/r10_b.png", progressive=True)
    assert_equal(Int(hb.slot()), slot_a)
    assert_true(hb.generation() != gen_a)
    gsrv.streamer.upload_queue.clear()
    gsrv.queued_upload_gens.clear()
    gsrv.streamer.enqueue_mip_upload(slot_a, 0, 1024, priority=5, is_mesh_lod=False)
    gsrv._record_upload_gen(slot_a, 0, False, gen_a)  # stale generation!
    var stale_work = gsrv.tick()
    assert_equal(stale_work, 0, "tick() must reject mip upload whose generation mismatches current slot generation")
    assert_equal(gsrv.textures.get_ptr(hb).value()[unsafe_offset=0].resident_min_mip, 3)

    # Headless demotion (slot_vram_bytes == 0 and bindless_idx == -1) must NOT leak PendingVramMipRelease
    # and must raise requested_min_mip + drop finer queued uploads
    gsrv.request_texture_mips(hb, 0)
    for _ in range(8):
        _ = gsrv.tick()
    assert_equal(gsrv.textures.get_ptr(hb).value()[unsafe_offset=0].resident_min_mip, 0)
    gsrv.streamer.enqueue_mip_upload(slot_a, 0, 1024, priority=1, is_mesh_lod=False)
    var n_hdem = gsrv.demote_referenced_mips_under_pressure(target_max_bytes=1)
    assert_true(n_hdem >= 1)
    assert_equal(gsrv.pending_vram_mip_release_count(), 0, "Headless CPU-only demotion must not enqueue spurious VRAM releases")
    assert_true(gsrv.streamer.requested_min_mip[slot_a] >= gsrv.textures.get_ptr(hb).value()[unsafe_offset=0].resident_min_mip)
    assert_equal(len(gsrv.streamer.upload_queue), 0, "Demotion must drop finer queued mip uploads < new_min_mip")
    _ = remove_file(flpk_a)
    _ = remove_file(flpk_b)


def test_v34_s2_asset_server_vram_mip_release_consumer() raises:
    print("  [8/8] v34-s2: Live Vulkan GPU AssetServer VRAM mip release consumer (manual flush, tick auto-drain & RenderPlugin hook)...")
    var pid = Int(external_call["getpid", Int32]())

    var px = List[UInt32](length=32 * 32, fill=UInt32(0xFF55BBEE))
    var png = encode_png(px, 32, 32)
    var meta = AssetMeta()
    meta.asset_kind = ASSET_KIND_TEXTURE
    meta.generate_mips = True
    meta.tail_first_mip = 3
    var bundle = cook_png_texture_bundle(png, meta, "tex/v34_s2_gpu_demote.png", allow_auto_pool=False)
    assert_true(bundle.valid)
    var flpk_p = "/tmp/flint_v34_s2_demote_" + String(pid) + ".flpk"
    assert_true(write_flpk_v3(flpk_p, bundle.chunks))

    # Detached server safely returns 0 on flush_pending_vram_mip_releases_to_renderer()
    var srv_det = AssetServer(enable_watcher=False)
    assert_equal(srv_det.flush_pending_vram_mip_releases_to_renderer(), 0)
    srv_det.close()

    var ren = FlintAaaVulkanRenderer(width=96, height=54, tsr_scale=1.0)
    if ren.active:
        var srv = AssetServer(enable_watcher=False)
        assert_true(srv.mount_flpk(flpk_p))
        srv.attach_renderer_residency_bridge(ren)
        var htex = srv.load_texture("tex/v34_s2_gpu_demote.png", progressive=True)
        assert_true(srv.textures.is_loaded(htex))
        srv.request_texture_mips(htex, 0)
        for _ in range(12):
            _ = srv.tick()
        var slot = Int(htex.slot())
        var b_idx = srv.streamer.slot_bindless_idx[slot]
        assert_true(b_idx >= 0, "v34-s2 live GPU: texture uploaded to valid bindless slot")
        assert_equal(srv.textures.get_ptr(htex).value()[unsafe_offset=0].resident_min_mip, 0)
        var orig_view = ren.bindless_images[b_idx].view
        assert_true(orig_view != 0)

        # 1. Explicit flush_pending_vram_mip_releases_to_renderer() consumes queued releases cleanly
        var n_dem = srv.demote_referenced_mips_under_pressure(target_max_bytes=1)
        assert_true(n_dem >= 1, "v34-s2: demote_referenced_mips_under_pressure demoted >= 1 mip")
        assert_equal(srv.pending_vram_mip_release_count(), n_dem)
        var n_flushed = srv.flush_pending_vram_mip_releases_to_renderer()
        assert_equal(n_flushed, n_dem, "v34-s2: flush_pending_vram_mip_releases_to_renderer applied all queued demotions")
        assert_equal(srv.pending_vram_mip_release_count(), 0, "v34-s2: pending_vram_mip_releases drained to 0")
        assert_equal(ren.vram_mip_demotions_applied, n_dem)
        assert_true(ren.vram_mip_bytes_reclaimed > 0)
        assert_true(ren.bindless_min_lod_overrides[b_idx] > 0)
        assert_true(ren.bindless_images[b_idx].view != 0 and ren.bindless_images[b_idx].view != orig_view)

        # 2. Automatic consumption at end of AssetServer.tick() when LRU budget triggers demotion
        srv.request_texture_mips(htex, 0)
        for _ in range(12):
            _ = srv.tick()
        assert_equal(srv.textures.get_ptr(htex).value()[unsafe_offset=0].resident_min_mip, 0)
        assert_equal(ren.bindless_min_lod_overrides[b_idx], 0, "v34-s2: re-promoting mip 0 clears renderer min_lod override")
        var prev_applied = ren.vram_mip_demotions_applied
        srv.lru_max_bytes = 1
        _ = srv.tick()
        assert_equal(srv.pending_vram_mip_release_count(), 0, "v34-s2: tick() automatically drains pending_vram_mip_releases into attached renderer")
        assert_true(ren.vram_mip_demotions_applied > prev_applied, "v34-s2: tick() auto-flush incremented renderer vram_mip_demotions_applied")
        assert_true(ren.bindless_min_lod_overrides[b_idx] > 0, "v34-s2: tick() auto-flush enforced GPU minLod clamp")

        # 3. RenderPlugin helper flushes AssetServer releases into ScalableRenderer
        var sc_ren = ScalableRenderer(tier=RENDER_TIER_2_AAA_VISBUFFER_RT, width=64, height=36, tsr_scale=1.0)
        var srv_rp = AssetServer(enable_watcher=False)
        assert_true(srv_rp.mount_flpk(flpk_p))
        if len(sc_ren.gpu_slot) > 0 and sc_ren.gpu_slot[0].active:
            srv_rp.attach_renderer_residency_bridge(sc_ren.gpu_slot[0])
            var h_rp = srv_rp.load_texture("tex/v34_s2_gpu_demote.png", progressive=True)
            srv_rp.request_texture_mips(h_rp, 0)
            for _ in range(12):
                _ = srv_rp.tick()
            var n_rp_dem = srv_rp.demote_referenced_mips_under_pressure(target_max_bytes=1)
            assert_true(n_rp_dem >= 1 and srv_rp.pending_vram_mip_release_count() == n_rp_dem)
            var n_rp_flushed = flush_asset_vram_mip_releases_for_renderer(srv_rp, sc_ren)
            assert_equal(n_rp_flushed, n_rp_dem, "v34-s2: RenderPlugin flush_asset_vram_mip_releases_for_renderer drains all queued releases")
            assert_equal(srv_rp.pending_vram_mip_release_count(), 0)
            assert_equal(sc_ren.gpu_slot[0].vram_mip_demotions_applied, n_rp_dem)
        srv_rp.close()
        sc_ren.shutdown()

        srv.close()
        ren.shutdown()

    _ = remove_file(flpk_p)
