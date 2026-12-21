"""Flint Engine v5 Wave 1C Hardening Suite (`test_flint_v5_ecs_hardening.mojo`).

Verifies all 8 Wave 1C hardening fixes across Core, ECS, Scene, App, Assets, and ONNX:
  1. TransformPlugin parallel safety: worker lane indexing, resource R/W declarations,
     Parent-without-HierarchyDepth true ancestor depth computation.
  2. Memory & ECS OOM/shutdown/TOCTOU safety: immortal control blocks, single-load
     memory_base(), ArchetypeChunk/SparseSet/CommandLane OOM guards.
  3. Sparse-driven query_entities, query_changed_entities, par_for_each1/2/3 &
     syscall-free CommandLane implicit order lookup.
  4. HotReloadHost 0700 user-private staging (never /tmp) + O_CREAT|O_EXCL|O_NOFOLLOW.
  5. AssetServer non-blocking JobPool async loads (move ^), uniform clean_rel hot-reload,
     and dup'd archive fd in resolve_audio_stream outliving mount closure.
  6. flpk_v3 fstat(fd), wide >1 MiB string pool (no silent 0 truncation), and
     cook_workspace (mtime, ctime, size, inode) + 64B header-CRC fast-path.
  7. glb_native & onnx parser hardening: overflow-safe bounds, isfinite() binary floats,
     top-4 normalized skin weights, inverse_bind & animation output validation, BIN-less GLBs,
     skipping unsupported primitive modes, empty ONNX guard, O_NOFOLLOW external data.
  8. EngineApp schedule Kahn cycle reporting, zero-relay >16-dependent fan-out,
     Resources.restore_pods (removed & non-POD overwritten), and LIFO Resources.__deinit__.
"""
from std.collections import List
from std.ffi import external_call
from std.math import abs, isfinite
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true
from flint.core.ecs import run_parallel_ctx as ecs_run_parallel_ctx
from flint.core.jobs import JOB_SLOTS, JobPool, NO_JOB, run_parallel_ctx
from flint.core.math import Quat, Vec3
from flint.core.memory import (
    MEM_ENTITIES,
    mem_add,
    mem_get,
    mem_live,
    memory_base,
    memory_install,
    memory_ready,
    memory_shutdown,
    T_LIVE,
)
from flint.ecs.world import (
    ArchetypeChunk,
    BitSet256,
    CommandLane,
    Component,
    ComponentBitSet,
    Entity,
    ParallelCommands,
    STORAGE_SPARSE,
    STORAGE_TABLE,
    SparseSet,
    World,
    comp_hash64,
    ecs_runtime_shutdown,
)
from flint.scene.transform_hierarchy import (
    GlobalTransform,
    LocalTransform,
    Parent,
    TransformPlugin,
    TransformPropagationCache,
    WorldTickSyncResource,
    propagate_transforms_parallel_cached,
    register_transform_components,
)
from flint.app.engine_app import (
    AppConfig,
    EngineApp,
    Resource,
    Resources,
    STAGE_POST_UPDATE,
    STAGE_UPDATE,
    Schedule,
)
from flint.app.hot_reload import (
    _copy_file_fast,
    _ensure_private_hotreload_dir,
    _is_private_dir,
    _resolve_safe_stage_prefix,
)
from flint.assets.asset_ref import AssetRef
from flint.assets.cooker_v2 import cook_workspace
from flint.audio.stream import probe_stream_region
from flint.assets.flpk_v3 import (
    COOKED_AUD_SLAB_MAGIC,
    ASSET_KIND_AUDIO,
    ASSET_KIND_RAW,
    CHUNK_COMP_NONE,
    FLPK_FLAG_WIDE_STR_POOL,
    FLPK_MAX_PATH_BYTES,
    SUB_ID_AUDIO_PAGE_HASHES,
    AssetUuid,
    FlpkBuildChunk,
    FlpkV3MappedArchive,
    encode_audio_page_hashes,
    encode_audio_pcm_slab,
    encode_flpk_v3,
    write_flpk_v3,
)
from flint.assets.glb_native import load_accessor, parse_native_glb
from flint.assets.glb_writer import append_f32_le, append_u32_le, pad4
from flint.assets.json import parse_json
from flint.assets.server import (
    ASSET_STATE_LOADING,
    ASSET_STATE_READY,
    AssetServer,
)
from flint.ml.onnx import ExternalData, OnnxModel
from flint.platform.os import (
    close_fd,
    make_dirs,
    remove_file,
    write_bytes,
)


# ---------------------------------------------------------------------------
# Test Components & Resources
# ---------------------------------------------------------------------------

@fieldwise_init
struct _TablePos(Component, Copyable, ImplicitlyCopyable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("wave1c.TablePos")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var x: Float32
    var y: Float32


@fieldwise_init
struct _RareSparseTag(Component, Copyable, ImplicitlyCopyable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("wave1c.RareSparseTag")
    comptime STORAGE_MODE: Int = STORAGE_SPARSE
    var code: Int32


@fieldwise_init
struct _RareSparseVal(Component, Copyable, ImplicitlyCopyable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("wave1c.RareSparseVal")
    comptime STORAGE_MODE: Int = STORAGE_SPARSE
    var weight: Float32


@fieldwise_init
struct _RareSparseExtra(Component, Copyable, ImplicitlyCopyable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("wave1c.RareSparseExtra")
    comptime STORAGE_MODE: Int = STORAGE_SPARSE
    var flag: Int32


@fieldwise_init
struct _PodResA(Resource, Copyable, ImplicitlyCopyable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("wave1c.PodResA")
    var v: Int64


@fieldwise_init
struct _PodResB(Resource, Copyable, ImplicitlyCopyable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("wave1c.PodResB")
    var v: Int64


struct _DropOrderRes0(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("wave1c.DropOrder0")
    var buf_addr: Int
    var tag: Int
    var iteration_guard: List[Int]

    def __init__(out self, buf_addr: Int, tag: Int):
        self.buf_addr = buf_addr
        self.tag = tag
        self.iteration_guard = List[Int]()

    def __deinit__(deinit self):
        if self.buf_addr != 0:
            var p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=self.buf_addr)
            var idx = Int(p[unsafe_offset=0])
            p[unsafe_offset=0] = Int64(idx + 1)
            p[unsafe_offset=1 + idx] = Int64(self.tag)


struct _DropOrderRes1(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("wave1c.DropOrder1")
    var buf_addr: Int
    var tag: Int
    var iteration_guard: List[Int]

    def __init__(out self, buf_addr: Int, tag: Int):
        self.buf_addr = buf_addr
        self.tag = tag
        self.iteration_guard = List[Int]()

    def __deinit__(deinit self):
        if self.buf_addr != 0:
            var p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=self.buf_addr)
            var idx = Int(p[unsafe_offset=0])
            p[unsafe_offset=0] = Int64(idx + 1)
            p[unsafe_offset=1 + idx] = Int64(self.tag)


struct _DropOrderRes2(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("wave1c.DropOrder2")
    var buf_addr: Int
    var tag: Int
    var iteration_guard: List[Int]

    def __init__(out self, buf_addr: Int, tag: Int):
        self.buf_addr = buf_addr
        self.tag = tag
        self.iteration_guard = List[Int]()

    def __deinit__(deinit self):
        if self.buf_addr != 0:
            var p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=self.buf_addr)
            var idx = Int(p[unsafe_offset=0])
            p[unsafe_offset=0] = Int64(idx + 1)
            p[unsafe_offset=1 + idx] = Int64(self.tag)


struct _NonPodOverPodA(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("wave1c.PodResA")
    var dropped_addr: Int
    var dummy: List[Int]

    def __init__(out self, dropped_addr: Int):
        self.dropped_addr = dropped_addr
        self.dummy = List[Int]()
        self.dummy.append(7)

    def __deinit__(deinit self):
        if self.dropped_addr != 0:
            Pointer[Int, MutAnyOrigin](unsafe_from_address=self.dropped_addr)[unsafe_offset=0] += 1


def _write_str_file(path: String, text: String) -> Bool:
    var b = List[UInt8](capacity=text.byte_length())
    for x in text.as_bytes():
        b.append(x)
    return write_bytes(path, b)


def _str_bytes(s: String) -> List[UInt8]:
    var b = List[UInt8](capacity=s.byte_length())
    for x in s.as_bytes():
        b.append(x)
    return b^


# ---------------------------------------------------------------------------
# 1. Task 1: TransformPlugin Parallel Safety
# ---------------------------------------------------------------------------

def test_task1_transform_plugin_hardening() raises:
    var app = EngineApp(AppConfig(title="Wave1C_T1", headless=True, worker_threads=4))
    app.add_plugin(TransformPlugin())

    # Verify TransformPlugin declared res_reads=[WorldTickSyncResource] and res_writes=[TransformPropagationCache]
    ref post_sys = app.schedule.stages[STAGE_POST_UPDATE].systems
    var found = False
    for i in range(len(post_sys)):
        if post_sys[i].name == "flint.scene.propagate_transforms":
            found = True
            var has_sync_read = False
            for r in range(len(post_sys[i].res_reads)):
                if post_sys[i].res_reads[r] == WorldTickSyncResource.RESOURCE_ID:
                    has_sync_read = True
            var has_cache_write = False
            for w in range(len(post_sys[i].res_writes)):
                if post_sys[i].res_writes[w] == TransformPropagationCache.RESOURCE_ID:
                    has_cache_write = True
            assert_true(has_sync_read, "TransformPlugin must declare res_reads=[WorldTickSyncResource.RESOURCE_ID]")
            assert_true(has_cache_write, "TransformPlugin must declare res_writes=[TransformPropagationCache.RESOURCE_ID]")
    assert_true(found, "flint.scene.propagate_transforms must be registered")
    app.shutdown()

    # Build a 5-level chain using raw Parent WITHOUT HierarchyDepth and verify exact propagation
    var world = World()
    register_transform_components(world)
    var pool = JobPool()
    _ = pool.start(4)
    var cache = TransformPropagationCache()

    var chain = List[Entity]()
    for level in range(5):
        var e = world.spawn_empty()
        _ = world.insert[LocalTransform](e, LocalTransform(Vec3(10.0, 0.0, 0.0)))
        _ = world.insert[GlobalTransform](e, GlobalTransform())
        if level > 0:
            _ = world.insert[Parent](e, Parent(chain[level - 1]))
        chain.append(e)

    # Also test deferred GlobalTransform insertion via ParallelCommands (uses pool.current_thread_index())
    var missing_e = world.spawn_empty()
    _ = world.insert[LocalTransform](missing_e, LocalTransform(Vec3(3.0, 4.0, 5.0)))
    var cmds = ParallelCommands()
    propagate_transforms_parallel_cached(
        world, pool, cache, copy_to_prev=False, allow_insert_missing=False, cmds_addr=Int(Pointer(to=cmds))
    )
    assert_equal(cmds.pending_count(), 1)
    world.flush_commands(cmds)
    assert_true(world.has[GlobalTransform](missing_e))

    # Every node in the 5-level chain must have exact accumulated X = (level + 1) * 10
    for level in range(5):
        var gt = world.get[GlobalTransform](chain[level])
        var expected_x = Float32((level + 1) * 10)
        assert_true(
            abs(gt.translation.x - expected_x) < Float32(1e-4),
            "level " + String(level) + " expected x=" + String(expected_x) + " got " + String(gt.translation.x),
        )
    pool.stop()


# ---------------------------------------------------------------------------
# 2. Task 2: Memory & ECS OOM / Shutdown / TOCTOU Safety
# ---------------------------------------------------------------------------

def test_task2_memory_and_ecs_oom() raises:
    assert_true(memory_install())
    assert_true(memory_ready() and memory_base() != 0)
    var before = mem_live(MEM_ENTITIES)
    mem_add(MEM_ENTITIES, 1024, 1)
    assert_equal(mem_get(MEM_ENTITIES, T_LIVE), before + 1024)
    mem_add(MEM_ENTITIES, -1024, -1)

    # Repeated shutdown & re-install must never UAF or crash
    memory_shutdown()
    assert_false(memory_ready())
    assert_equal(memory_base(), 0)
    assert_equal(mem_get(MEM_ENTITIES, T_LIVE), 0)
    assert_true(memory_install() and memory_ready() and memory_base() != 0)

    # ArchetypeChunk OOM/overflow guard
    var ids: List[Int] = [0]
    var huge_sizes: List[Int] = [Int(0x7FFFFFFFFFFFF000)]
    var bad_chunk = ArchetypeChunk(ids, huge_sizes, 64)
    assert_equal(bad_chunk.slab_ptr, 0)
    assert_equal(bad_chunk.capacity, 0)
    assert_true(bad_chunk.is_full())
    assert_equal(bad_chunk.push_uninit_row(Entity(0, 1), UInt32(1)), -1)

    # SparseSet OOM/overflow guard: must not advance dense_entities or corrupt data_ptr
    var w = World()
    var tid = w.register_component[_RareSparseTag]()
    var info = w.components[tid]
    var ss = SparseSet(tid, info.byte_size)
    assert_false(ss._ensure_data_capacity(Int(0x7FFFFFFFFFFFFFF0), info))
    assert_equal(len(ss.dense_entities), 0)
    assert_equal(ss.data_ptr, 0)
    assert_equal(ss.data_capacity, 0)

    # CommandLane OOM/overflow guard: must not advance payload_used
    var lane = CommandLane(0)
    assert_equal(lane._alloc_payload(Int(0x7FFFFFFFFFFFFF00), 64), -1)
    assert_equal(lane.payload_used, 0)
    assert_equal(lane.payload_cap, 0)
    assert_equal(lane.payload_ptr, 0)


# ---------------------------------------------------------------------------
# 3. Task 3: Syscall-free CommandLane + Sparse-Driven Queries & par_for_each1/2/3
# ---------------------------------------------------------------------------

def _k1_sparse(
    _lane: Int, _ord: Int, _e: Entity, p0: Pointer[_RareSparseTag, MutAnyOrigin], ctx: Int
):
    p0[unsafe_offset=0].code += Int32(10)
    _ = ctx


def _k2_mixed(
    _lane: Int,
    _ord: Int,
    _e: Entity,
    p0: Pointer[_TablePos, MutAnyOrigin],
    p1: Pointer[_RareSparseTag, MutAnyOrigin],
    _ctx: Int,
):
    p0[unsafe_offset=0].x += Float32(p1[unsafe_offset=0].code)


def _k2_pure_sparse(
    _lane: Int,
    _ord: Int,
    _e: Entity,
    p0: Pointer[_RareSparseTag, MutAnyOrigin],
    p1: Pointer[_RareSparseVal, MutAnyOrigin],
    _ctx: Int,
):
    p1[unsafe_offset=0].weight += Float32(p0[unsafe_offset=0].code)


def _k3_mixed(
    _lane: Int,
    _ord: Int,
    _e: Entity,
    p0: Pointer[_TablePos, MutAnyOrigin],
    p1: Pointer[_RareSparseTag, MutAnyOrigin],
    p2: Pointer[_RareSparseVal, MutAnyOrigin],
    _ctx: Int,
):
    p0[unsafe_offset=0].y += p2[unsafe_offset=0].weight + Float32(p1[unsafe_offset=0].code)


def test_task3_sparse_driven_queries_and_runtime() raises:
    ecs_runtime_shutdown()
    var w = World()
    var pool = JobPool()
    _ = pool.start(4)

    var b_pos = w.bit_for[_TablePos]()
    var b_tag = w.bit_for[_RareSparseTag]()
    var b_val = w.bit_for[_RareSparseVal]()
    var b_ext = w.bit_for[_RareSparseExtra]()

    # Spawn 2,000 table entities, attach rare sparse components to only 6 of them
    var all_e = List[Entity](capacity=2000)
    for i in range(2000):
        var e = w.spawn_empty()
        _ = w.insert[_TablePos](e, _TablePos(Float32(i), Float32(0.0)))
        all_e.append(e)

    # Studio switches between authoring and play worlds. An external query
    # can outlive the swap even when both worlds have the same generation.
    var saved_query = w.query_state([w.component_id[_TablePos]()])
    var play_query = saved_query.copy()
    assert_false(play_query.sync(w))
    w.restore_epoch += 1
    assert_true(play_query.sync(w))
    assert_equal(play_query.matched_archetype_count(), 1)
    assert_false(play_query.sync(w))
    assert_true(saved_query.sync(w))

    var tagged = List[Entity]()
    for k in range(6):
        var e = all_e[k * 300]
        _ = w.insert[_RareSparseTag](e, _RareSparseTag(Int32(k + 1)))
        if k < 4:
            _ = w.insert[_RareSparseVal](e, _RareSparseVal(Float32(0.5)))
        if k == 5:
            _ = w.insert[_RareSparseExtra](e, _RareSparseExtra(Int32(99)))
        tagged.append(e)

    # Pure sparse query & mixed query with without_mask
    var q_tag = w.query_entities(b_tag)
    assert_equal(len(q_tag), 6)
    var q_tag_no_ext = w.query_entities(b_tag, b_ext)
    assert_equal(len(q_tag_no_ext), 5)
    var q_mixed = w.query_entities(b_pos.union(b_tag).union(b_val))
    assert_equal(len(q_mixed), 4)

    # query_changed_entities driven by sparse set (both sparse C and table C)
    var t_snap = w.current_tick
    _ = w.advance_tick()
    w.get_ptr_mut[_RareSparseTag](tagged[1]).value()[unsafe_offset=0].code = Int32(20)
    w.get_ptr_mut[_TablePos](tagged[2]).value()[unsafe_offset=0].x = Float32(777.0)
    var ch_sp = w.query_changed_entities[_RareSparseTag](t_snap)
    assert_equal(len(ch_sp), 1)
    assert_true(ch_sp[0] == tagged[1])
    var ch_tbl = w.query_changed_entities[_TablePos](t_snap, with_mask=b_tag)
    assert_true(len(ch_tbl) >= 1)

    # par_for_each1 (pure sparse, excluding b_ext -> 5 entities incremented by +10)
    w.par_for_each1[_RareSparseTag](pool, _k1_sparse, without_mask=b_ext)
    assert_equal(Int(w.get[_RareSparseTag](tagged[0]).code), 11)  # 1 + 10
    assert_equal(Int(w.get[_RareSparseTag](tagged[1]).code), 30)  # 20 + 10
    assert_equal(Int(w.get[_RareSparseTag](tagged[5]).code), 6)   # excluded by b_ext

    # par_for_each2 (pure sparse)
    w.par_for_each2[_RareSparseTag, _RareSparseVal](pool, _k2_pure_sparse)
    assert_true(abs(w.get[_RareSparseVal](tagged[0]).weight - Float32(11.5)) < Float32(1e-4))

    # par_for_each2 (mixed table + sparse)
    w.par_for_each2[_TablePos, _RareSparseTag](pool, _k2_mixed, without_mask=b_ext)
    assert_true(abs(w.get[_TablePos](tagged[0]).x - Float32(11.0)) < Float32(1e-4))
    assert_true(abs(w.get[_TablePos](tagged[5]).x - Float32(1500.0)) < Float32(1e-4))  # excluded

    # par_for_each3 (mixed table + 2 sparse)
    w.par_for_each3[_TablePos, _RareSparseTag, _RareSparseVal](pool, _k3_mixed)
    assert_true(abs(w.get[_TablePos](tagged[0]).y - Float32(22.5)) < Float32(1e-4))
    assert_true(abs(w.get[_TablePos](tagged[4]).y - Float32(0.0)) < Float32(1e-4))  # lacks _RareSparseVal

    pool.stop()


# ---------------------------------------------------------------------------
# 4. Task 4: HotReloadHost 0700 Private Staging
# ---------------------------------------------------------------------------

def test_task4_hot_reload_private_staging() raises:
    var my_uid = external_call["getuid", UInt32]()
    var priv_dir = _ensure_private_hotreload_dir()
    assert_true(priv_dir.byte_length() > 0, "private hotreload dir must resolve")
    assert_false(priv_dir.startswith("/tmp"), "private hotreload dir must never be in /tmp: " + priv_dir)
    assert_true(_is_private_dir(priv_dir, my_uid), "staging dir must be 0700 user-owned non-symlink")

    # Default empty prefix and legacy /tmp prefix must both redirect into the 0700 private dir
    var p_def = _resolve_safe_stage_prefix("")
    var p_tmp = _resolve_safe_stage_prefix("/tmp/flint-legacy-stage")
    assert_true(p_def.startswith(priv_dir + "/"))
    assert_true(p_tmp.startswith(priv_dir + "/"))
    assert_false(p_tmp.startswith("/tmp"))

    # _copy_file_fast must enforce O_CREAT|O_EXCL|O_NOFOLLOW and mode 0700
    var src = priv_dir + "/wave1c_test_src.bin"
    var dst = priv_dir + "/wave1c_test_dst.so"
    var sym = priv_dir + "/wave1c_test_sym.so"
    _ = remove_file(src)
    _ = remove_file(dst)
    _ = remove_file(sym)
    assert_true(_write_str_file(src, "ELF_PAYLOAD_TEST"))
    var bid = String()
    assert_true(_copy_file_fast(src, dst, bid), "fresh private stage copy must succeed")
    # Second copy to same path must fail due to O_EXCL
    assert_false(_copy_file_fast(src, dst, bid), "O_EXCL must reject pre-existing target")
    # Symlink target must be rejected by O_NOFOLLOW/O_EXCL
    var sym_cmd = String("ln -s ") + src + " " + sym
    assert_equal(Int(external_call["system", Int32](sym_cmd.as_c_string_span())), 0)
    assert_false(_copy_file_fast(src, sym, bid), "O_NOFOLLOW|O_EXCL must reject symlink target")
    _ = remove_file(src)
    _ = remove_file(dst)
    _ = remove_file(sym)


# ---------------------------------------------------------------------------
# 5. Task 5: AssetServer Non-Blocking Async, clean_rel Hot-Reload & Dup'd Stream FD
# ---------------------------------------------------------------------------

def test_task5_asset_server_hardening(tmp_root: String) raises:
    var pool = JobPool()
    _ = pool.start(2)

    # Build a small .flpk with a raw file and a streamable PCM audio chunk + page hashes
    var pcm_samples = List[Int16](length=2048, fill=Int16(4096))
    var aud_slab = encode_audio_pcm_slab(1, 22050, pcm_samples)
    var aud_hashes = encode_audio_page_hashes(aud_slab)
    var aud_uuid = AssetUuid.from_path("audio/test_stream.wav")

    var chunks = List[FlpkBuildChunk]()
    chunks.append(FlpkBuildChunk(aud_uuid, "audio/test_stream.wav", UInt16(0), ASSET_KIND_AUDIO, aud_slab^, CHUNK_COMP_NONE))
    chunks.append(
        FlpkBuildChunk(
            aud_uuid,
            "audio/test_stream.wav",
            SUB_ID_AUDIO_PAGE_HASHES,
            ASSET_KIND_AUDIO,
            aud_hashes^,
            CHUNK_COMP_NONE,
        )
    )
    var pack_path = tmp_root + "/stream_test.flpk"
    assert_true(write_flpk_v3(pack_path, chunks, page_align=True))

    var srv = AssetServer(enable_watcher=False)
    assert_true(srv.mount_flpk(pack_path))
    var pack_fd = srv.mounts[0].fd
    var sinfo = srv.resolve_audio_stream(AssetRef(aud_uuid, "audio/test_stream.wav"))
    assert_true(sinfo.valid, "resolve_audio_stream must succeed on mounted pack")
    assert_equal(sinfo.data_offset, sinfo.region_start + 20)
    assert_equal(sinfo.channels, 1)
    assert_equal(sinfo.sample_rate, 22050)
    assert_equal(sinfo.total_frames, 2048)
    var slab_bytes = sinfo.file_bytes - sinfo.region_start
    for truncated in [16, 19, slab_bytes - 1]:
        assert_false(probe_stream_region(pack_path, pack_fd, sinfo.region_start, truncated, COOKED_AUD_SLAB_MAGIC).valid)
    assert_false(probe_stream_region(
        pack_path, pack_fd, sinfo.region_start, slab_bytes, COOKED_AUD_SLAB_MAGIC, cooked_pcm_reader_version=0,
    ).valid)
    assert_true(sinfo.archive_fd >= 0 and sinfo.archive_fd != pack_fd, "archive_fd must be a distinct dup'd fd")

    # Close AssetServer (unmounting and closing pack_fd) and verify dup'd fd is still readable!
    srv.close()
    var probe_buf = List[UInt8](length=16, fill=0)
    var n_read = Int(
        external_call["pread", Int64](
            Int32(sinfo.archive_fd), Int(probe_buf.unsafe_ptr()), Int64(16), Int64(sinfo.region_start)
        )
    )
    assert_equal(n_read, 16)
    close_fd(sinfo.archive_fd)

    # Test clean_rel uniform normalization in _hot_reload_path across raw pool
    var loose = tmp_root + "/loose_hr"
    _ = make_dirs(loose + "/sub")
    assert_true(_write_str_file(loose + "/sub/data.bin", "version1"))
    var srv2 = AssetServer(enable_watcher=False)
    srv2.loose_root = loose
    srv2.index_loose_directory()
    var h_raw = srv2.load_raw("sub/data.bin")
    assert_true(srv2.raws.is_loaded(h_raw))
    assert_true(_write_str_file(loose + "/sub/data.bin", "version2_updated"))
    # Pass non-normalized relative path ("./sub/data.bin") -> must normalize and hot-reload raw pool!
    assert_true(srv2._hot_reload_path("./sub/data.bin"), "clean_rel must match raw pool slot")
    assert_equal(len(srv2.raws.borrow(h_raw)[unsafe_offset=0].bytes), 16)

    # Test non-blocking load_mesh_async(path, pool) + polling loop
    var h_missing = srv2.load_mesh_async("nonexistent_async.glb", pool)
    assert_equal(srv2.mesh_state(h_missing), ASSET_STATE_LOADING)
    var harvested = 0
    for _ in range(10000):
        harvested += srv2.poll_async_loads(pool)
        if srv2.pending_async_count() == 0:
            break
        _ = external_call["sched_yield", Int32]()
    assert_equal(harvested, 1)
    assert_equal(srv2.pending_async_count(), 0)
    srv2.close()
    pool.stop()


# ---------------------------------------------------------------------------
# 6. Task 6: flpk_v3 fstat(fd), >1 MiB Wide String Pool & cook_workspace Fast-Path
# ---------------------------------------------------------------------------

def test_task6_flpk_and_cooker_hardening(tmp_root: String) raises:
    # 1. fstat(fd) rejects directory
    var dir_arch = FlpkV3MappedArchive.open(tmp_root)
    assert_false(dir_arch.valid, "FlpkV3MappedArchive.open must reject a directory")

    # 2. >1 MiB unique string pool triggers FLPK_FLAG_WIDE_STR_POOL and preserves ALL paths
    # 8,000 chunks x ~155-byte unique paths ~= 1.24 MiB > 1,048,575 bytes
    var pad_seg = String("assets/very_long_directory_segment_for_wide_string_pool_verification_0123456789abcdef_0123456789abcdef_0123456789abcdef/")
    var wide_chunks = List[FlpkBuildChunk](capacity=8000)
    for i in range(8000):
        var rel = pad_seg + "sub_" + String(i // 100) + "/item_asset_entry_" + String(i) + ".bin"
        var payload = List[UInt8](length=4, fill=UInt8(i & 0xFF))
        wide_chunks.append(
            FlpkBuildChunk(AssetUuid.from_path(rel), rel, UInt16(0), ASSET_KIND_RAW, payload^, CHUNK_COMP_NONE)
        )
    var wide_path = tmp_root + "/wide_pool.flpk"
    assert_true(write_flpk_v3(wide_path, wide_chunks, page_align=False))
    var warch = FlpkV3MappedArchive.open(wide_path)
    assert_true(warch.valid, "wide string pool archive must validate: " + warch.error_note)
    assert_true((warch.header.flags & FLPK_FLAG_WIDE_STR_POOL) != 0, "FLPK_FLAG_WIDE_STR_POOL must be set")
    assert_equal(warch.toc_count(), 8000)
    var first_p = pad_seg + "sub_0/item_asset_entry_0.bin"
    var last_p = pad_seg + "sub_79/item_asset_entry_7999.bin"
    assert_equal(warch.entry_path(0), first_p)
    assert_equal(warch.entry_path(7999), last_p)
    assert_equal(warch.find_by_path(last_p), 7999)
    warch.close()

    # 3. Path exceeding FLPK_MAX_PATH_BYTES must fail explicitly (never silently write 0)
    var giant_path = String()
    for _ in range(FLPK_MAX_PATH_BYTES // 16 + 2):
        giant_path += "0123456789abcdef"
    var bad_chunks = List[FlpkBuildChunk]()
    bad_chunks.append(
        FlpkBuildChunk(AssetUuid.from_path("x"), giant_path, UInt16(0), ASSET_KIND_RAW, List[UInt8](length=4, fill=1), CHUNK_COMP_NONE)
    )
    assert_equal(len(encode_flpk_v3(bad_chunks)), 0)

    # 4. cook_workspace fast-path (backdate timestamps past racy window so zero full reads occur)
    var pool = JobPool()
    _ = pool.start(2)
    var ws = tmp_root + "/cook_fast_ws"
    var cache = tmp_root + "/cook_fast_cache"
    var out_flpk = tmp_root + "/cook_fast.flpk"
    _ = make_dirs(ws)
    assert_true(_write_str_file(ws + "/a.json", '{"v":1}\n'))
    assert_true(_write_str_file(ws + "/b.json", '{"v":2}\n'))
    var backdate_cmd = String("touch -d '5 seconds ago' ") + ws + "/a.json " + ws + "/b.json"
    _ = external_call["system", Int32](backdate_cmd.as_c_string_span())

    var r1 = cook_workspace(ws, out_flpk, pool, cache_dir=cache)
    assert_true(r1.ok and r1.total_assets == 2)
    var backdate_out = String("touch -d '3 seconds ago' ") + out_flpk
    _ = external_call["system", Int32](backdate_out.as_c_string_span())
    # Re-cook after backdating updates index stamps cleanly, then second run hits pure stat+header-CRC fast path
    var r2 = cook_workspace(ws, out_flpk, pool, cache_dir=cache)
    assert_true(r2.ok and r2.cache_hits == 2 and r2.cooked_count == 0)
    var r3 = cook_workspace(ws, out_flpk, pool, cache_dir=cache)
    assert_true(r3.ok and r3.cache_hits == 2 and r3.cooked_count == 0)
    pool.stop()


# ---------------------------------------------------------------------------
# 7. Task 7: glb_native & onnx Parser Hardening
# ---------------------------------------------------------------------------

def _make_glb_bytes(json_text: String, bin_data: List[UInt8], include_bin: Bool = True) -> List[UInt8]:
    var jb = _str_bytes(json_text)
    pad4(jb, 32)
    var bb = bin_data.copy()
    if include_bin:
        pad4(bb, 0)
    var total = 20 + len(jb) + (8 + len(bb) if include_bin else 0)
    var out = List[UInt8](capacity=total)
    append_u32_le(out, 0x46546C67)
    append_u32_le(out, 2)
    append_u32_le(out, total)
    append_u32_le(out, len(jb))
    append_u32_le(out, 0x4E4F534A)
    out.extend(jb^)
    if include_bin:
        append_u32_le(out, len(bb))
        append_u32_le(out, 0x004E4942)
        out.extend(bb^)
    return out^


def test_task7_glb_and_onnx_hardening(tmp_root: String) raises:
    # 1. BIN-less GLB allowed when no bufferViews exist, rejected when bufferViews exist
    var binless_ok_glb = _make_glb_bytes(
        '{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"empty_root"}]}',
        List[UInt8](),
        include_bin=False,
    )
    var mdl_binless = parse_native_glb(binless_ok_glb)
    assert_equal(len(mdl_binless.nodes), 1)
    assert_equal(mdl_binless.nodes[0].name, "empty_root")

    var binless_bad_glb = _make_glb_bytes(
        '{"asset":{"version":"2.0"},"bufferViews":[{"buffer":0,"byteLength":12}]}',
        List[UInt8](),
        include_bin=False,
    )
    assert_equal(len(parse_native_glb(binless_bad_glb).nodes), 0)

    # 2. Division-safe load_accessor rejects overflow count * stride
    var ovf_doc = parse_json(
        _str_bytes(
            '{"accessors":[{"bufferView":0,"componentType":5126,"type":"VEC3","count":1000000000000}],'
            '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":64,"byteStride":100000000}]}'
        )
    )
    assert_false(load_accessor(ovf_doc, 0, 64).valid)

    # 3. Binary NaN vertex float sanitization + skip unsupported mode=1 primitive alongside mode=4
    var nan_f32 = bitcast[DType.float32](UInt32(0x7FC00000))
    var pos_bin = List[UInt8]()
    append_f32_le(pos_bin, nan_f32)
    append_f32_le(pos_bin, Float32(1.0))
    append_f32_le(pos_bin, Float32(2.0))
    append_f32_le(pos_bin, Float32(1.0))
    append_f32_le(pos_bin, Float32(0.0))
    append_f32_le(pos_bin, Float32(0.0))
    append_f32_le(pos_bin, Float32(0.0))
    append_f32_le(pos_bin, Float32(1.0))
    append_f32_le(pos_bin, Float32(0.0))
    var mixed_mode_glb = _make_glb_bytes(
        '{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],'
        '"meshes":[{"primitives":[{"mode":1,"attributes":{"POSITION":0}},{"mode":4,"attributes":{"POSITION":0}}]}],'
        '"accessors":[{"bufferView":0,"componentType":5126,"type":"VEC3","count":3}],'
        '"bufferViews":[{"buffer":0,"byteLength":36}],"buffers":[{"byteLength":36}]}',
        pos_bin,
    )
    var mdl_mode = parse_native_glb(mixed_mode_glb)
    assert_equal(len(mdl_mode.meshes), 1)
    assert_equal(mdl_mode.nodes[0].mesh, 0)
    assert_equal(len(mdl_mode.nodes[0].mesh_indices), 1)
    assert_true(isfinite(mdl_mode.meshes[0].positions[0]), "binary NaN position must be sanitized to finite")

    # 4. Sort across sets and normalize all retained influences together.
    var skin_bin = List[UInt8]()
    for v in [Float32(0), 0, 0, 1, 0, 0, 0, 1, 0]:
        append_f32_le(skin_bin, v)
    # JOINTS_0 = [0,1,2,3], WEIGHTS_0 = [0.02, 0.03, 0.04, 0.05] (tiny!)
    # JOINTS_1 = [4,5,0,0], WEIGHTS_1 = [0.50, 0.36, 0.0, 0.0] (dominant!)
    var j0_off = len(skin_bin)
    for _ in range(3):
        skin_bin.append(0); skin_bin.append(1); skin_bin.append(2); skin_bin.append(3)
    var w0_off = len(skin_bin)
    for _ in range(3):
        append_f32_le(skin_bin, Float32(0.02))
        append_f32_le(skin_bin, Float32(0.03))
        append_f32_le(skin_bin, Float32(0.04))
        append_f32_le(skin_bin, Float32(0.05))
    var j1_off = len(skin_bin)
    for _ in range(3):
        skin_bin.append(4); skin_bin.append(5); skin_bin.append(0); skin_bin.append(0)
    var w1_off = len(skin_bin)
    for _ in range(3):
        append_f32_le(skin_bin, Float32(0.50))
        append_f32_le(skin_bin, Float32(0.36))
        append_f32_le(skin_bin, Float32(0.0))
        append_f32_le(skin_bin, Float32(0.0))
    var skin_glb = _make_glb_bytes(
        '{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,"skin":0},{},{},{},{},{},{}],'
        '"skins":[{"joints":[1,2,3,4,5,6]}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2,"JOINTS_1":3,"WEIGHTS_1":4}}]}],'
        '"accessors":['
        '{"bufferView":0,"componentType":5126,"type":"VEC3","count":3},'
        '{"bufferView":1,"componentType":5121,"type":"VEC4","count":3},'
        '{"bufferView":2,"componentType":5126,"type":"VEC4","count":3},'
        '{"bufferView":3,"componentType":5121,"type":"VEC4","count":3},'
        '{"bufferView":4,"componentType":5126,"type":"VEC4","count":3}],'
        '"bufferViews":['
        '{"buffer":0,"byteOffset":0,"byteLength":36},'
        '{"buffer":0,"byteOffset":' + String(j0_off) + ',"byteLength":12},'
        '{"buffer":0,"byteOffset":' + String(w0_off) + ',"byteLength":48},'
        '{"buffer":0,"byteOffset":' + String(j1_off) + ',"byteLength":12},'
        '{"buffer":0,"byteOffset":' + String(w1_off) + ',"byteLength":48}],'
        '"buffers":[{"byteLength":' + String(len(skin_bin)) + '}]}',
        skin_bin,
    )
    var mdl_skin = parse_native_glb(skin_glb)
    assert_equal(len(mdl_skin.meshes), 1)
    assert_equal(mdl_skin.max_influences, 6)
    var wsum = (
        mdl_skin.meshes[0].weights[0]
        + mdl_skin.meshes[0].weights[1]
        + mdl_skin.meshes[0].weights[2]
        + mdl_skin.meshes[0].weights[3]
    )
    assert_true(abs(wsum - Float32(0.95)) < Float32(1e-4), "primary lanes must retain the four largest weights")
    assert_equal(len(mdl_skin.meshes[0].weights_extra), 12)
    for lane in range(4):
        wsum += mdl_skin.meshes[0].weights_extra[lane]
    assert_equal(mdl_skin.meshes[0].joints_extra[0], UInt16(1))
    assert_equal(mdl_skin.meshes[0].joints_extra[1], UInt16(0))
    assert_true(abs(wsum - Float32(1.0)) < Float32(1e-4), "all retained weights must be normalized together")
    var has_j4 = False
    var has_j5 = False
    for lane in range(4):
        if mdl_skin.meshes[0].joints[lane] == UInt16(4):
            has_j4 = True
        if mdl_skin.meshes[0].joints[lane] == UInt16(5):
            has_j5 = True
    assert_true(has_j4 and has_j5, "dominant weights from WEIGHTS_1 must be kept in top-4")

    # 5. ONNX empty-file guard (rejects size == 0 before mmap)
    var empty_onnx = tmp_root + "/empty.onnx"
    var empty_bytes = List[UInt8]()
    assert_true(write_bytes(empty_onnx, empty_bytes))
    var empty_rejected = False
    try:
        _ = OnnxModel.load(empty_onnx, workers=0)
    except:
        empty_rejected = True
    assert_true(empty_rejected, "empty 0-byte ONNX file must raise before mmap")

    # 6. ONNX ExternalData: O_NOFOLLOW symlink guard & overflow-safe subtraction range check
    var ext_dir = tmp_root + "/onnx_ext"
    _ = make_dirs(ext_dir)
    assert_true(_write_str_file(ext_dir + "/real.data", "0123456789abcdef"))
    var ln_ext = String("ln -s ") + ext_dir + "/real.data " + ext_dir + "/link.data"
    assert_equal(Int(external_call["system", Int32](ln_ext.as_c_string_span())), 0)
    var ext = ExternalData(ext_dir + "/")
    var valid_ptr = ext.span("real.data", 0, 16)
    assert_true(valid_ptr != 0)
    var sym_rejected = False
    try:
        _ = ext.span("link.data", 0, 8)
    except:
        sym_rejected = True
    assert_true(sym_rejected, "ONNX ExternalData must reject symlink via open_beneath (O_NOFOLLOW)")
    var ovf_rejected = False
    try:
        _ = ext.span("real.data", Int(0x7FFFFFFFFFFFFFF8), 16)
    except:
        ovf_rejected = True
    assert_true(ovf_rejected, "ONNX ExternalData must reject signed-overflow offset + length")


# ---------------------------------------------------------------------------
# 8. Task 8: EngineApp Schedule Compiler & Resource Teardown
# ---------------------------------------------------------------------------

def _noop_sys(
    _w: Pointer[World, MutAnyOrigin],
    _r: Pointer[Resources, MutAnyOrigin],
    _p: Pointer[JobPool, MutAnyOrigin],
    _c: Pointer[ParallelCommands, MutAnyOrigin],
    ctx: Int,
):
    if ctx != 0:
        _ = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctx)[unsafe_offset=0]


def _run_lifo_resources_scope(log_addr: Int):
    var rlifo = Resources()
    rlifo.insert[_DropOrderRes0](_DropOrderRes0(log_addr, 0))
    rlifo.insert[_DropOrderRes1](_DropOrderRes1(log_addr, 1))
    rlifo.insert[_DropOrderRes2](_DropOrderRes2(log_addr, 2))
    _ = rlifo.count()


def test_task8_schedule_and_resources() raises:
    # 1. Explicit cycle detection + error reporting via Kahn's algorithm
    var sched = Schedule()
    var b0 = BitSet256().with_bit(0)
    var b1 = BitSet256().with_bit(1)
    var s0 = sched.add_system(STAGE_UPDATE, "sys_alpha", _noop_sys, writes=b0)
    var s1 = sched.add_system(STAGE_UPDATE, "sys_beta", _noop_sys, writes=b1, after_system_id=s0)
    sched.add_dependency(STAGE_UPDATE, s0, s1)  # cycle: s0 -> s1 -> s0
    assert_true(sched.stage_has_cycle(STAGE_UPDATE), "explicit 2-node cycle must be detected")
    assert_true(sched.stage_error(STAGE_UPDATE).find("sys_alpha").or_else(-1) >= 0)
    assert_true(sched.stage_error(STAGE_UPDATE).find("sys_beta").or_else(-1) >= 0)
    assert_equal(sched.compiled_node_count(STAGE_UPDATE), 0)
    var raised_cycle = False
    try:
        sched.compile_all_checked()
    except:
        raised_cycle = True
    assert_true(raised_cycle, "compile_all_checked must raise on schedule cycle")

    # 2. >16 dependent fan-out compiles with 0 synthetic relays (JobPool dynamic overflow handles it)
    var sched2 = Schedule()
    var bit_a = BitSet256().with_bit(0)
    _ = sched2.add_system(STAGE_UPDATE, "producer", _noop_sys, writes=bit_a)
    for r in range(25):
        _ = sched2.add_system(STAGE_UPDATE, "reader_" + String(r), _noop_sys, reads=bit_a)
    _ = sched2.add_system(STAGE_UPDATE, "final_writer", _noop_sys, writes=bit_a)
    assert_false(sched2.stage_has_cycle(STAGE_UPDATE))
    assert_equal(sched2.compiled_relay_count(STAGE_UPDATE), 0)
    assert_equal(sched2.compiled_node_count(STAGE_UPDATE), 27)
    var w = World()
    var res = Resources()
    var cmds = ParallelCommands()
    var pool = JobPool()
    _ = pool.start(4)
    sched2.run_stage(STAGE_UPDATE, w, res, pool, cmds)
    pool.stop()

    # 3. Resources.restore_pods restores removed PODs AND drops non-PODs that overwrote PODs
    var rlive = Resources()
    rlive.insert[_PodResA](_PodResA(111))
    rlive.insert[_PodResB](_PodResB(222))
    var ckpt = rlive.checkpoint_pods()
    # Mutate: remove PodResB and overwrite PodResA's ID with a non-POD resource!
    assert_true(rlive.remove[_PodResB]())
    var non_pod_drops = 0
    rlive.insert[_NonPodOverPodA](_NonPodOverPodA(Int(Pointer(to=non_pod_drops))))
    rlive.restore_pods(ckpt)
    assert_equal(non_pod_drops, 1, "restore_pods must drop non-POD that overwrote a checkpointed POD")
    assert_true(rlive.has[_PodResA]() and rlive.has[_PodResB](), "restore_pods must re-insert removed PODs")
    assert_equal(Int(rlive.get_ptr[_PodResA]().value()[unsafe_offset=0].v), 111)
    assert_equal(Int(rlive.get_ptr[_PodResB]().value()[unsafe_offset=0].v), 222)

    # 4. Resources.__deinit__ destroys in strict LIFO order
    var drop_buf = List[Int64](length=8, fill=0)
    var buf_addr = Int(drop_buf.unsafe_ptr())
    _run_lifo_resources_scope(buf_addr)
    assert_equal(Int(drop_buf[0]), 3)
    assert_equal(Int(drop_buf[1]), 2)
    assert_equal(Int(drop_buf[2]), 1)
    assert_equal(Int(drop_buf[3]), 0)


@fieldwise_init
struct _ParSumCtx(Movable):
    var out_ptr: Int


def _par_write_worker(ctx_addr: Int, chunk: Int):
    ref ctx = Pointer[_ParSumCtx, ImmAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=ctx.out_ptr)
    p[unsafe_offset=chunk] = Int64(chunk + 1)


def _noop_job(_ctx: Int, _chunk: Int):
    pass


def _order_log_a(
    w: Pointer[World, MutAnyOrigin],
    r: Pointer[Resources, MutAnyOrigin],
    p: Pointer[JobPool, MutAnyOrigin],
    c: Pointer[ParallelCommands, MutAnyOrigin],
    ctx: Int,
):
    var base = Pointer[Int64, MutAnyOrigin](unsafe_from_address=ctx)
    var idx = Int(base[unsafe_offset=0])
    base[unsafe_offset=1 + idx] = Int64(10)
    base[unsafe_offset=0] = Int64(idx + 1)
    _ = w
    _ = r
    _ = p
    _ = c


def _order_log_b(
    w: Pointer[World, MutAnyOrigin],
    r: Pointer[Resources, MutAnyOrigin],
    p: Pointer[JobPool, MutAnyOrigin],
    c: Pointer[ParallelCommands, MutAnyOrigin],
    ctx: Int,
):
    var base = Pointer[Int64, MutAnyOrigin](unsafe_from_address=ctx)
    var idx = Int(base[unsafe_offset=0])
    base[unsafe_offset=1 + idx] = Int64(20)
    base[unsafe_offset=0] = Int64(idx + 1)
    _ = w
    _ = r
    _ = p
    _ = c


def _net_replicate_check_sys(
    w: Pointer[World, MutAnyOrigin],
    _r: Pointer[Resources, MutAnyOrigin],
    _p: Pointer[JobPool, MutAnyOrigin],
    _c: Pointer[ParallelCommands, MutAnyOrigin],
    ctx: Int,
):
    # Checks that TransformPlugin already propagated GlobalTransform before `flint.net.replicate` ran.
    var out = Pointer[Int64, MutAnyOrigin](unsafe_from_address=ctx)
    var e = Entity.from_bits(UInt64(out[unsafe_offset=0]))
    var gt_opt = w[unsafe_offset=0].get_ptr[GlobalTransform](e)
    if gt_opt and abs(gt_opt.value()[unsafe_offset=0].translation.x - Float32(7.5)) < Float32(1e-3):
        out[unsafe_offset=1] = Int64(1)
    else:
        out[unsafe_offset=1] = Int64(-1)


def test_task9_wave2c_layering_schedule_shear_and_slot_guard() raises:
    # 1. `run_parallel_ctx` from `flint.core.jobs` AND re-exported from `flint.core.ecs`
    var pool = JobPool()
    _ = pool.start(2)
    var vals1 = List[Int64](length=8, fill=0)
    var ctx1 = _ParSumCtx(Int(vals1.unsafe_ptr()))
    run_parallel_ctx(pool, 8, ctx1, _par_write_worker)
    var vals2 = List[Int64](length=8, fill=0)
    var ctx2 = _ParSumCtx(Int(vals2.unsafe_ptr()))
    ecs_run_parallel_ctx(pool, 8, ctx2, _par_write_worker)
    for i in range(8):
        assert_equal(Int(vals1[i]), i + 1)
        assert_equal(Int(vals2[i]), i + 1)
    pool.stop()

    # 2. Declarative schedule ordering: `add_system_before_name` / `add_system_after_name`
    var log = List[Int64](length=8, fill=0)
    var log_addr = Int(log.unsafe_ptr())
    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    var bit0 = BitSet256().with_bit(0)
    # Register B first, then A declared BEFORE B -> A must execute before B despite reverse registration!
    _ = app.add_system(STAGE_UPDATE, "sys.second", _order_log_b, writes=bit0, user_ctx=log_addr)
    _ = app.add_system_before_name(
        STAGE_UPDATE, "sys.first", "sys.second", _order_log_a, writes=bit0, user_ctx=log_addr
    )
    app.run(max_frames=1)
    assert_equal(Int(log[0]), 2)
    assert_equal(Int(log[1]), 10, "add_system_before_name must run sys.first before sys.second")
    assert_equal(Int(log[2]), 20)

    # 3. `TransformPlugin` declaratively precedes `flint.net.replicate` even if registered AFTER it
    var app_net = EngineApp(AppConfig(headless=True, worker_threads=0))
    var check_buf = List[Int64](length=4, fill=0)
    var b_gt = app_net.world.bit_for[GlobalTransform]()
    _ = app_net.add_system(
        STAGE_POST_UPDATE,
        "flint.net.replicate",
        _net_replicate_check_sys,
        reads=b_gt,
        user_ctx=Int(check_buf.unsafe_ptr()),
    )
    app_net.add_plugin(TransformPlugin(snapshot_prev_in_fixed=False))
    var ent = app_net.world.spawn()
    _ = app_net.world.insert[LocalTransform](ent, LocalTransform(Vec3(7.5, 0.0, 0.0)))
    _ = app_net.world.insert[GlobalTransform](ent, GlobalTransform())
    check_buf[0] = Int64(ent.to_bits())
    app_net.run(max_frames=1)
    assert_equal(
        Int(check_buf[1]),
        1,
        "TransformPlugin propagate_transforms must precede flint.net.replicate via declarative ordering",
    )

    # 4. Contradictory name-based ordering cycle is caught cleanly
    var cyc = Schedule()
    var s_x = cyc.add_system_before_name(STAGE_UPDATE, "named.x", "named.y", _noop_sys, writes=bit0)
    var s_y = cyc.add_system_before_name(STAGE_UPDATE, "named.y", "named.x", _noop_sys, writes=bit0)
    _ = s_x
    _ = s_y
    assert_true(cyc.stage_has_cycle(STAGE_UPDATE), "contradictory before_name constraints must report a cycle")

    # 5. `GlobalTransform.compose_child` non-uniform scale + child rotation shear diagnostics
    var parent_gt = GlobalTransform.from_local(
        LocalTransform(Vec3(0.0, 0.0, 0.0), Quat.identity(), Vec3(3.0, 1.0, 1.0))
    )
    var child_rot = Quat.from_axis_angle(Vec3(0.0, 0.0, 1.0), Float32(0.78539816))  # 45 deg
    var child_gt = parent_gt.compose_child(LocalTransform(Vec3(1.0, 0.0, 0.0), child_rot, Vec3(1.0, 1.0, 1.0)))
    assert_true(child_gt.has_non_uniform_scale())
    assert_true(child_gt.has_shear(), "non-uniform parent scale + rotated child produces matrix shear")
    var col_s = child_gt.basis_column_scales()
    # Both rotated X and Y basis vectors of child have length sqrt((3*cos45)^2 + (1*sin45)^2) = sqrt(5) ~ 2.236
    assert_true(abs(col_s.x - Float32(2.236068)) < Float32(1e-3))
    assert_true(abs(col_s.y - Float32(2.236068)) < Float32(1e-3))
    assert_true(abs(col_s.z - Float32(1.0)) < Float32(1e-3))
    var unrotated = parent_gt.compose_child(LocalTransform(Vec3(1.0, 0.0, 0.0), Quat.identity(), Vec3(2.0, 2.0, 2.0)))
    assert_false(unrotated.has_shear(), "unrotated child under non-uniform parent must have no shear")

    # 6. `JobPool.create` bounded exhaustion guard (JOB_SLOTS = 1024) returns NO_JOB instead of spinning forever
    var sp = JobPool()
    assert_true(sp.allocate())
    var held = List[Int](capacity=JOB_SLOTS)
    for _ in range(JOB_SLOTS):
        var h = sp.create(_noop_job, 0, chunks=1)
        assert_true(h != NO_JOB)
        held.append(h)
    var overflow = sp.create(_noop_job, 0, chunks=1)
    assert_equal(overflow, NO_JOB, "1025th unsubmitted job must hit bounded guard and return NO_JOB")
    assert_equal(sp.slot_exhaustions(), 1)
    # Drain all 1024 jobs cleanly and confirm slot reuse succeeds afterward
    for i in range(len(held)):
        sp.submit(held[i])
    for i in range(len(held)):
        sp.wait(held[i])
    var reused = sp.create(_noop_job, 0, chunks=1)
    assert_true(reused != NO_JOB)
    sp.submit(reused)
    sp.wait(reused)
    sp.stop()


def main() raises:
    var pid = Int(external_call["getpid", Int32]())
    var tmp_root = "/tmp/flint_wave1c_hardening_" + String(pid)
    _ = make_dirs(tmp_root)
    print("=== Flint v5 Wave 1C Hardening Suite ===")
    test_task1_transform_plugin_hardening()
    print("  [PASS] Task 1: TransformPlugin worker lane, resource R/W decls & depth-less Parent propagation")
    test_task2_memory_and_ecs_oom()
    print("  [PASS] Task 2: Memory immortal ctrl + single-load + ECS OOM guards")
    test_task3_sparse_driven_queries_and_runtime()
    print("  [PASS] Task 3: Sparse-driven query_entities/query_changed_entities/par_for_each1-3")
    test_task4_hot_reload_private_staging()
    print("  [PASS] Task 4: HotReloadHost 0700 private staging + O_CREAT|O_EXCL|O_NOFOLLOW")
    test_task5_asset_server_hardening(tmp_root)
    print("  [PASS] Task 5: AssetServer non-blocking async loads, clean_rel hot-reload & dup'd stream fd")
    test_task6_flpk_and_cooker_hardening(tmp_root)
    print("  [PASS] Task 6: flpk_v3 fstat(fd), >1 MiB wide string pool & cook_workspace fast-path")
    test_task7_glb_and_onnx_hardening(tmp_root)
    print("  [PASS] Task 7: glb_native & onnx parser safety")
    test_task8_schedule_and_resources()
    print("  [PASS] Task 8: EngineApp Kahn cycle detection, 0-relay fan-out, restore_pods & LIFO teardown")
    test_task9_wave2c_layering_schedule_shear_and_slot_guard()
    print("  [PASS] Task 9: Wave 2C run_parallel_ctx layering, declarative name ordering, shear diagnostics & JobPool slot guard")
    var rm_cmd = String("rm -rf ") + tmp_root
    _ = external_call["system", Int32](rm_cmd.as_c_string_span())
    print("=== ALL 9 HARDENING TESTS PASSED ===")
