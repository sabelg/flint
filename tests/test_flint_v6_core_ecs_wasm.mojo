"""Flint v6 Initiative #3 Comprehensive Test Suite (`tests/test_flint_v6_core_ecs_wasm.mojo`).

Verifies all 6 pillars under `-I src -I tests -O3 --fp-mode contract=off --Werror`:
  1. Cached `QueryState` + component-to-archetype inverted index + arity-5 `for_each_chunk` &
     `par_for_each_chunk` + `Schedule.replace_system` / `Schedule.remove_plugin_systems`
  2. Pure-Mojo `SlabPageAllocator` + growable TLS `ScratchArena` + slab-backed `JobPool.depend()`
     (48 dependents) + O(1) TLS worker slot lookup + futex-sleeping `JobPool.wait()`
  3. Off-thread `WorldCellStreamer` (async `JobPool` load + off-thread durable eviction save) &
     lock-free per-thread SPSC `Profiler` + async Chrome Trace JSON flush + live `record_gpu`
  4. Cross-ISA `detmath` NaN payload canonicalization, Payne-Hanek `|x| = 1e6`..`1e12` trig
     accuracy, and `Float64` large-world math (`DetVec3f64`, `det_sin_f64`, `det_cos_f64`, `det_sqrt_f64`)
  5. `.flpk` v3 string-pool hash-collision guard + atomic write, strict `AssetManifest.engine_format`
     validation, and atomic schema-evolving Checkpoint v2 (`CheckpointV2Writer`/`CheckpointV2Reader`)
  6. Sandboxed Pure-Mojo Wasm32 `.wasm` runtime (`ModSandboxVm`): signed `.flmod` verification,
     linear-memory execution, fuel exhaustion trap, OOB memory trap, capability denial trap, and
     live handle-indexed ECS mutation + hot-swap + unload wired inside `EngineApp` & `Schedule`.
"""
from std.atomic import Atomic, Ordering
from std.collections import Dict, List
from std.ffi import external_call
from std.math import abs, isfinite
from std.testing import assert_equal, assert_false, assert_true
from flint.app.engine_app import (
    AppConfig,
    EngineApp,
    EnginePlugin,
    FixedTime,
    ModEventsResource,
    ModHostBridgePlugin,
    ModHostBridgeStateResource,
    ModSandboxRegistryResource,
    ModUiOverlayResource,
    PodSchemaRegistryResource,
    Resource,
    Resources,
    STAGE_POST_UPDATE,
    STAGE_PRE_UPDATE,
    STAGE_UPDATE,
    Schedule,
)
from flint.app import HotReloadTrustPolicy
from flint.app.hot_reload import (
    HotReloadHost,
    HotReloadTrustPolicyResource,
    hot_reload_library_sha256,
    read_hot_reload_pubkey_from_toml,
    sign_hot_reload_library,
)
from flint.app.mod_sandbox import (
    MOD_CAP_ALL,
    MOD_CAP_ECS_READ,
    MOD_CAP_ECS_WRITE,
    MOD_CAP_EVENTS,
    MOD_CAP_LOG,
    MOD_CAP_UI,
    ModManifest,
    ModSandboxVm,
    ModUiLabelCmd,
    TRAP_BOUNDS,
    TRAP_CAPABILITY_DENIED,
    TRAP_INT_OVERFLOW,
    TRAP_INVALID_MODULE,
    TRAP_MEMORY_OOB,
    TRAP_NONE,
    TRAP_OUT_OF_FUEL,
    TRAP_SIGNATURE_INVALID,
    WASM_VAL_F32,
    WASM_VAL_F64,
    WASM_VAL_I32,
    WasmVal,
    decode_flmod_package,
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_verify,
    encode_flmod_package,
    sign_flmod_manifest,
    sign_flmod_manifest_ed25519,
    verify_flmod_manifest,
    verify_flmod_manifest_ed25519,
)
from flint.app.game_runtime import (
    GamePresentPlugin,
    GamePresentStateResource,
    GameRuntimeConfig,
    GameUiContextResource,
    HudAccessibilityResource,
    InstalledKitPluginsResource,
    _consume_lifecycle_transition,
    add_game_plugins,
    add_game_plugins_with_kits,
    apply_window_settings,
    attach_renderer_profile_timeline,
    create_game_hot_reload_host,
    drain_mobile_text_commits,
    emit_dev_overlays_ui_primitives,
    emit_mod_ui_overlay_primitives,
    flush_cvars_archive,
    flush_runtime_gamepad_haptics,
    pump_dev_overlays_input,
    register_kit_plugin,
    resolve_hot_reload_trust_policy,
    sync_input_and_ui_cvars,
    sync_ui_context_insets,
)
from flint.audio.server import AudioServer
from flint.core.anchor import (
    FLIGHT_RECORDER_BYTES,
    T_FLIGHT_RECORDER,
    T_STATUS,
    anchor_shutdown,
    get_text,
    install_anchor,
    set_text,
)
from flint.core.build_info import (
    build_commit,
    build_stamp,
    pack_elf_note_flint_stamp,
    parse_elf_note_flint_stamp,
    parse_macho_flint_stamp,
    parse_pe_flint_stamp,
)
from flint.devtools.overlays import (
    KEY_C,
    KEY_F5,
    KEY_GRAVE,
    KEY_LEFT_CTRL,
    KEY_V,
    console_caret_x,
    console_caret_x_font,
)
from flint.render.font import Glyph, SdfFont
from flint.ui.draw_list import UiDrawList
from flint.devtools.tweaks import TWEAK_KEY_TOGGLE, TweakPanel
from flint.input.input_map import (
    ACTION_AXIS1D,
    ACTION_AXIS2D,
    ACTION_BOOL,
    AxisCurve,
    BIND_MOUSE_BUTTON,
    BIND_PAD_AXIS_1D,
    BIND_PAD_BUTTON,
    BIND_PAD_STICK_2D,
    DEADZONE_AXIAL,
    INPUT_DEV_KBM,
    INPUT_DEV_SWITCH,
    InputContext,
    InputMap,
)
from flint.platform.android_window import (
    ANDROID_AUDIOFOCUS_GAIN,
    ANDROID_AUDIOFOCUS_LOSS,
    AndroidWindow,
    _android_cb_on_native_window_resized,
    android_bridge_reset,
    android_keycode_to_unicode_fallback,
    encode_unicode_codepoint_utf8,
    flint_android_on_audio_focus_change,
    flint_android_on_ime_delete_backward,
    flint_android_on_ime_text_commit,
)
from flint.platform.input import (
    InputState,
    PAD_AXIS_LT,
    PAD_LEFT_STICK,
    PAD_RIGHT_STICK,
)
from flint.platform.ios_window import (
    AV_AUDIO_INTERRUPTION_BEGAN,
    AV_AUDIO_INTERRUPTION_ENDED,
    IosWindow,
    _ios_imp_delete_backward,
    ios_bridge_reset,
)
from flint.platform.macos_window import AppleGameControllerHub, CocoaWindow
from flint.input.evdev import EvdevGamepad, EvdevHub
from flint.audio.speech import SpeechQueueResource
from flint.platform.traits import (
    AUDIO_INTERRUPTION_BEGAN,
    AUDIO_INTERRUPTION_ENDED,
    LIFECYCLE_AUDIO_INTERRUPTION,
    LIFECYCLE_SURFACE_RESTORED,
    SafeAreaInsets,
    VirtualKeyboardConfig,
)
from flint.input.plugin import InputStateResource
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, ScalableRenderer
from flint.render.simd_canvas import SimdCanvas
from flint.ui.button_glyphs import (
    BUTTON_LEFT_STICK_PRESS,
    BUTTON_LT,
    BUTTON_RIGHT_STICK,
    BUTTON_RIGHT_STICK_PRESS,
    PAD_LAYOUT_SWITCH,
    resolve_button_glyph_from_input_map,
)
from flint.ui.context import RectF
from flint.ui.hud import COLORBLIND_DEUTAN, COLORBLIND_TRITAN
from flint.wasm.world_runtime import (
    WasmWorldRuntime,
    flint_speech_clear,
    flint_speech_enqueue,
    flint_speech_interrupt_flag,
    flint_speech_poll,
    flint_speech_rate,
    flint_speech_seq,
    flint_world_clear_haptic_rumble,
    flint_world_consume_haptic_rumble,
    flint_world_get_haptic_rumble,
    flint_world_set_haptic_rumble,
)
from flint.app.settings import GameSettings, QUALITY_LOW, QUALITY_ULTRA
from flint.app.window_plugin import WindowStateResource
from flint.assets.checkpoint import (
    CKPT_TYPE_F32,
    CKPT_TYPE_I64,
    CKPT_TYPE_STRING,
    CheckpointV2Reader,
    CheckpointV2Writer,
    TypeTreeSchema,
    UnknownFieldBag,
    ckpt_field_tag,
    load_checkpoint_v2_lz4,
    save_checkpoint_v2_lz4,
    schema_tag,
)
from flint.assets.flpk_v3 import (
    ASSET_KIND_RAW,
    AssetUuid,
    CHUNK_COMP_TOMBSTONE,
    FlpkBuildChunk,
    FlpkStreamWriter,
    FlpkV3MappedArchive,
    TEX_FMT_BC7_SRGB,
    crc64_ecma_ptr,
    decode_audio_pcm_slab,
    decode_bvh8_collider_slab,
    decode_cooked_mesh_slab,
    decode_cooked_rig_slab,
    decode_texture_tail_slab,
    encode_audio_pcm_slab,
    encode_bvh8_collider_slab,
    encode_cooked_mesh_slab,
    encode_cooked_rig_slab,
    encode_flpk_v3,
    encode_texture_tail_slab,
    fnv64_str,
    write_flpk_v3,
)
from flint.core.schema import (
    CKPT_TYPE_SUBRECORD,
    POD_FIELD_F32,
    POD_FIELD_INT,
    PodComponentSchema,
    PodFieldDesc,
    SchemaRegistry,
    SchemaTlvReader,
    SchemaTlvWriter,
    decode_struct_tlv,
    encode_struct_tlv,
    is_tlv_serializable,
    reflect_type_tree,
    schema_field_tag,
)
from flint.physics.bvh import Bvh8MeshCollider
from flint.assets.meshlet import AaaGeometryPool
from flint.assets.manifest import ENGINE_FORMAT, parse_manifest
from flint.assets.server import AssetServer
from flint.core.console import (
    CONSOLE_PANEL_HEIGHT,
    DevConsole,
    KEY_BACKSPACE,
    KEY_DELETE,
    KEY_DOWN,
    KEY_END,
    KEY_ENTER,
    KEY_ESCAPE,
    KEY_HOME,
    KEY_LEFT,
    KEY_RIGHT,
    KEY_TAB,
    KEY_UP,
    LOG_LINES,
    console_visible_log_window,
    register_builtin_console_commands,
    utf8_scalar_count_prefix,
)
from flint.core.cvars import (
    CVAR_DEBUG_DRAW,
    CVAR_DEBUG_RANGE,
    CVAR_FLAG_ARCHIVE,
    CVAR_FLAG_CHEAT,
    CVAR_FLAG_DEV,
    CVAR_FLAG_READONLY,
    CVAR_FLAG_RENDERER,
    CVAR_FLAG_USER_SETTING,
    CVarRegistry,
)
from flint.core.crash import (
    DwarfLineRow,
    ElfSymbol,
    format_profiler_flight_recorder,
    parse_elf64_dwarf_line,
    parse_elf64_symtab,
    resolve_dwarf_line,
    symbolize_address_elf,
    symbolize_crash_backtrace,
    symbolize_crash_log_file,
    update_crash_flight_recorder,
)
from flint.core.detmath import (
    CANONICAL_QNAN_F32_BITS,
    CANONICAL_QNAN_F64_BITS,
    DetVec3f64,
    canonicalize_f32,
    canonicalize_f32x8,
    canonicalize_f64,
    det_acos_f64,
    det_asin_f64,
    det_atan,
    det_cos,
    det_cos_f64,
    det_cos_simd,
    det_exp,
    det_exp_f64,
    det_exp_simd,
    det_log_f64,
    det_log_simd,
    det_pow_f64,
    det_sin,
    det_sin_f64,
    det_sin_simd,
    det_sqrt_f64,
    hash_canonical_f32,
    hash_canonical_f64,
    f32_bits,
    f32_from_bits,
    f64_bits,
    f64_from_bits,
)
from flint.core.detsort import (
    MinHeap,
    f32_to_sortable_u32,
    sortable_u32_to_f32,
    stable_order_f32_into,
    stable_order_f64_into,
    stable_order_into,
)
from flint.core.math import DMat4, DQuat, DVec3
from flint.core.transform import daffine_inverse, dtransform_normal, dtrs
from flint.net.plugin import NetConfigResource
from flint.core.perf_history import format_memory_rss_counter, sample_memory_rss_mb
from flint.core.profiler import read_proc_statm_rss_mb
from flint.devtools.mcp_server import (
    FlintMcpInfo,
    handle_flint_mcp_query,
)
from flint.devtools.overlays import FlintDevOverlays
from flint.core.jobs import JobPool, NO_JOB, run_parallel_ctx
from flint.core.lz4 import address_of, lz4_unpack
from flint.core.memory import (
    FLINT_HEAP_TIER_LARGE,
    FLINT_HEAP_TIER_NONE,
    FLINT_HEAP_TIER_OFFSET,
    FLINT_HEAP_TIER_SLAB,
    FlintHeap,
    MEM_ASSETS,
    MEM_FRAME,
    MEM_MESH,
    MEM_PHYSICS,
    ScratchArena,
    SlabPageAllocator,
    flint_heap_alloc_aligned,
    flint_heap_free_aligned,
    global_flint_heap_addr,
    mem_live,
    memory_install,
    tls_get_worker_slot,
    tls_scratch_alloc,
    tls_scratch_blocks,
    tls_scratch_reset,
    tls_scratch_resets,
    tls_scratch_used,
)
from flint.core.profiler import (
    ACTIVE_RINGS_WORD,
    MAX_RING_SLOTS,
    ProfileTimeline,
    Profiler,
    ZONE_GPU_FRAME,
    ZONE_GPU_RASTER,
    ZONE_MESH,
    ZONE_SIM,
    profile_ticks,
)
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs import (
    ChunkView,
    Component,
    ComponentBitSet,
    Entity,
    NULL_ENTITY,
    ParallelCommands,
    QueryCache,
    QueryState,
    STORAGE_SPARSE,
    STORAGE_TABLE,
    World,
    comp_hash64,
    for_each1,
    for_each2,
    for_each3,
    for_each_cached_chunk,
    for_each_chunk,
    par_for_each_cached_chunk,
    par_for_each_chunk,
)
from flint.core.math import Quat, Vec3
from flint.render.plugin import RenderPluginStateResource
from flint.assets.json import JsonDocument
from flint.platform.win32_window import Win32Window
from flint.platform.os import (
    OsBackgroundJob,
    OsPipeProcess,
    executable_dir,
    executable_path,
    file_size,
    get_time,
    is_directory,
    make_dirs,
    os_sleep_ms,
    read_bytes,
    remove_file,
    write_bytes,
    win32_build_cmdline,
    win32_is_reserved_device_name,
    win32_normalize_canonical_path,
    win32_quote_cmdline_arg,
    win32_resolve_confined_path,
    write_file_durable,
)
from flint.scene.scene import ComponentRegistry, Scene, SerializableComponent
from flint.scene.transform_hierarchy import (
    GlobalTransform,
    LocalTransform,
    Parent,
    PrevGlobalTransform,
    TransformPropagationCache,
    propagate_transforms_parallel_cached,
    register_transform_components,
    set_parent,
    snapshot_prev_global_transforms,
)
from flint.devtools.tweaks import TweakPanel
from flint.scene.world_stream import CellActor, WorldCell, WorldCellStreamer, WorldOrigin


# ============================================================================
# Pillar 1 Helpers: 5 Components + Zero-Indirect-Call Parallel Chunk Kernel
# ============================================================================

@fieldwise_init
struct CompA(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v6.test.CompA")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var v: Float32


@fieldwise_init
struct CompB(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v6.test.CompB")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var v: Float32


@fieldwise_init
struct CompC(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v6.test.CompC")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var v: Float32


@fieldwise_init
struct CompD(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v6.test.CompD")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var v: Float32


@fieldwise_init
struct CompE(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v6.test.CompE")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var v: Float32


@fieldwise_init
struct CompFrozen(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v6.test.CompFrozen")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var tag: Int32


@fieldwise_init
struct CompExtra(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v6.test.CompExtra")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var z: Int32


def _arity5_chunk_kernel(view: ChunkView, _worker_id: Int, ctx_addr: Int):
    var pa = view.col_ptr_const[CompA](0)
    var pb = view.col_ptr_const[CompB](1)
    var pc = view.col_ptr_const[CompC](2)
    var pd = view.col_ptr_const[CompD](3)
    var pe = view.col_ptr[CompE](4)
    var n = view.len()
    for i in range(n):
        pe[unsafe_offset=i].v = pa[unsafe_offset=i].v + pb[unsafe_offset=i].v + pc[unsafe_offset=i].v + pd[unsafe_offset=i].v
    if ctx_addr != 0:
        _ = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0].fetch_add(Int64(n))


def _sched_sys_a(
    _w: Pointer[World, MutAnyOrigin],
    _r: Pointer[Resources, MutAnyOrigin],
    _p: Pointer[JobPool, MutAnyOrigin],
    _c: Pointer[ParallelCommands, MutAnyOrigin],
    log_addr: Int,
):
    ref log = Pointer[List[Int], MutAnyOrigin](unsafe_from_address=log_addr)[unsafe_offset=0]
    log.append(1)


def _sched_sys_b_v1(
    _w: Pointer[World, MutAnyOrigin],
    _r: Pointer[Resources, MutAnyOrigin],
    _p: Pointer[JobPool, MutAnyOrigin],
    _c: Pointer[ParallelCommands, MutAnyOrigin],
    log_addr: Int,
):
    ref log = Pointer[List[Int], MutAnyOrigin](unsafe_from_address=log_addr)[unsafe_offset=0]
    log.append(20)


def _sched_sys_b_v2(
    _w: Pointer[World, MutAnyOrigin],
    _r: Pointer[Resources, MutAnyOrigin],
    _p: Pointer[JobPool, MutAnyOrigin],
    _c: Pointer[ParallelCommands, MutAnyOrigin],
    log_addr: Int,
):
    ref log = Pointer[List[Int], MutAnyOrigin](unsafe_from_address=log_addr)[unsafe_offset=0]
    log.append(200)


def _sched_sys_c(
    _w: Pointer[World, MutAnyOrigin],
    _r: Pointer[Resources, MutAnyOrigin],
    _p: Pointer[JobPool, MutAnyOrigin],
    _c: Pointer[ParallelCommands, MutAnyOrigin],
    log_addr: Int,
):
    ref log = Pointer[List[Int], MutAnyOrigin](unsafe_from_address=log_addr)[unsafe_offset=0]
    log.append(3)


def test_pillar1_cached_ecs_and_schedule_replace() raises:
    var world = World(chunk_rows=32)
    var ta = world.register_component[CompA]()
    var tb = world.register_component[CompB]()
    var tc = world.register_component[CompC]()
    var td = world.register_component[CompD]()
    var te = world.register_component[CompE]()
    var tf = world.register_component[CompFrozen]()

    var live_ents = List[Entity]()
    for i in range(160):
        var e = world.spawn_empty()
        _ = world.insert[CompA](e, CompA(Float32(i)))
        _ = world.insert[CompB](e, CompB(Float32(2 * i)))
        _ = world.insert[CompC](e, CompC(Float32(3 * i)))
        _ = world.insert[CompD](e, CompD(Float32(4 * i)))
        _ = world.insert[CompE](e, CompE(Float32(0.0)))
        live_ents.append(e)

    # Non-matching (excluded by CompFrozen)
    for _ in range(20):
        var ef = world.spawn_empty()
        _ = world.insert[CompA](ef, CompA(Float32(999.0)))
        _ = world.insert[CompB](ef, CompB(Float32(999.0)))
        _ = world.insert[CompC](ef, CompC(Float32(999.0)))
        _ = world.insert[CompD](ef, CompD(Float32(999.0)))
        _ = world.insert[CompE](ef, CompE(Float32(-1.0)))
        _ = world.insert[CompFrozen](ef, CompFrozen(1))

    var req_tids: List[Int] = [ta, tb, tc, td, te]
    var ex_mask = ComponentBitSet().with_bit(tf)
    var qs = QueryState(req_tids, ex_mask)
    assert_equal(qs.cache_rebuilds, 0)
    assert_equal(qs.cache_hits, 0)

    # First sequential for_each_chunk: builds cache via inverted index
    var sum_seq = Float64(0.0)
    def accum_chunk(view: ChunkView) {ref}:
        var pa = view.col_ptr_const[CompA](0)
        for r in range(view.len()):
            sum_seq += Float64(pa[unsafe_offset=r].v)

    var visited1 = world.for_each_chunk(accum_chunk, qs)
    assert_equal(visited1, 160)
    assert_equal(qs.cache_rebuilds, 1)
    assert_equal(qs.cache_hits, 0)
    assert_equal(Int(sum_seq), 160 * 159 // 2)

    # Second call: O(1) cache hit without rebuild!
    var visited2 = world.for_each_chunk(accum_chunk, qs)
    assert_equal(visited2, 160)
    assert_equal(qs.cache_rebuilds, 1)
    assert_equal(qs.cache_hits, 1)

    # Parallel arity-5 par_for_each_chunk across 4 worker threads
    var pool = JobPool()
    assert_true(pool.start(4))
    var atomic_visited = Int64(0)
    var write_mask = ComponentBitSet().with_bit(te)
    var p_visited = world.par_for_each_chunk[_arity5_chunk_kernel](
        qs, pool, Int(Pointer(to=atomic_visited)), write_mask
    )
    assert_equal(p_visited, 160)
    assert_equal(Int(atomic_visited), 160)
    assert_equal(qs.cache_hits, 2)
    assert_equal(qs.cache_rebuilds, 1)

    for i in range(len(live_ents)):
        var pe = world.get_ptr[CompE](live_ents[i])
        assert_true(Bool(pe))
        assert_true(abs(pe.value()[unsafe_offset=0].v - Float32(10 * i)) < Float32(1e-4))

    # Create a brand-new archetype (adding a new tag component) -> auto-invalidates QueryState!
    var gen_before = world.archetype_generation

    var e_new = world.spawn_empty()
    _ = world.insert[CompA](e_new, CompA(1.0))
    _ = world.insert[CompB](e_new, CompB(2.0))
    _ = world.insert[CompC](e_new, CompC(3.0))
    _ = world.insert[CompD](e_new, CompD(4.0))
    _ = world.insert[CompE](e_new, CompE(0.0))
    _ = world.insert[CompExtra](e_new, CompExtra(7))
    assert_true(world.archetype_generation > gen_before)

    var p_visited2 = world.par_for_each_chunk[_arity5_chunk_kernel](qs, pool, 0, write_mask)
    assert_equal(p_visited2, 161)
    assert_equal(qs.cache_rebuilds, 2)
    assert_true(abs(world.get_ptr[CompE](e_new).value()[unsafe_offset=0].v - Float32(10.0)) < Float32(1e-4))

    # Schedule.replace_system & Schedule.remove_plugin_systems
    var sched = Schedule()
    var res = Resources()
    var cmds = ParallelCommands()
    var order_log = List[Int]()
    var log_addr = Int(Pointer(to=order_log))

    var id_a = sched.add_system(STAGE_UPDATE, "sys_a", _sched_sys_a, exclusive=True, user_ctx=log_addr)
    var id_b = sched.add_system(
        STAGE_UPDATE,
        "sys_b",
        _sched_sys_b_v1,
        exclusive=True,
        user_ctx=log_addr,
        after_system_id=id_a,
        plugin_tag="plugin:demo",
    )
    var _id_c = sched.add_system(
        STAGE_UPDATE,
        "sys_c",
        _sched_sys_c,
        exclusive=True,
        user_ctx=log_addr,
        after_system_id=id_b,
    )
    _ = sched.add_system(
        STAGE_POST_UPDATE,
        "sys_b_post",
        _sched_sys_b_v1,
        exclusive=True,
        user_ctx=log_addr,
        plugin_tag="plugin:demo",
    )

    sched.run_stage(STAGE_UPDATE, world, res, pool, cmds)
    assert_equal(len(order_log), 3)
    assert_equal(order_log[0], 1)
    assert_equal(order_log[1], 20)
    assert_equal(order_log[2], 3)

    # Replace sys_b in-place: preserves id_b and A -> B -> C ordering!
    var replaced_id = sched.replace_system(
        STAGE_UPDATE,
        "sys_b",
        _sched_sys_b_v2,
        exclusive=True,
        user_ctx=log_addr,
        plugin_tag="plugin:demo",
    )
    assert_equal(replaced_id, id_b)
    order_log.clear()
    sched.run_stage(STAGE_UPDATE, world, res, pool, cmds)
    assert_equal(len(order_log), 3)
    assert_equal(order_log[0], 1)
    assert_equal(order_log[1], 200)
    assert_equal(order_log[2], 3)

    # Remove all systems tagged "plugin:demo" across stages
    var removed = sched.remove_plugin_systems("plugin:demo")
    assert_equal(removed, 2)
    assert_false(sched.has_system(STAGE_UPDATE, "sys_b"))
    assert_false(sched.has_system(STAGE_POST_UPDATE, "sys_b_post"))
    order_log.clear()
    sched.run_stage(STAGE_UPDATE, world, res, pool, cmds)
    assert_equal(len(order_log), 2)
    assert_equal(order_log[0], 1)
    assert_equal(order_log[1], 3)
    pool.stop()
    print("  [PASS] (1) Cached QueryState, arity-5 par_for_each_chunk & Schedule replace/remove")


# ============================================================================
# Pillar 2 Helpers: TLS ScratchArena, SlabPageAllocator, Depend Overflow & Futex Wait
# ============================================================================

struct _TlsWorkerCtx(Movable):
    var pool_addr: Int
    var slot_seen_ptr: Int
    var scratch_ptrs_ptr: Int

    def __init__(out self, pool_addr: Int, slot_seen_ptr: Int, scratch_ptrs_ptr: Int):
        self.pool_addr = pool_addr
        self.slot_seen_ptr = slot_seen_ptr
        self.scratch_ptrs_ptr = scratch_ptrs_ptr


def _tls_worker_body(ctx_addr: Int, chunk: Int):
    ref ctx = Pointer[_TlsWorkerCtx, ImmAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var slot = tls_get_worker_slot(ctx.pool_addr)
    var buf = tls_scratch_alloc(2048, 64)
    if buf != 0:
        Pointer[Int64, MutAnyOrigin](unsafe_from_address=buf)[unsafe_offset=0] = Int64(chunk + 100)
    Pointer[Int64, MutAnyOrigin](unsafe_from_address=ctx.slot_seen_ptr)[unsafe_offset=chunk] = Int64(slot)
    Pointer[Int64, MutAnyOrigin](unsafe_from_address=ctx.scratch_ptrs_ptr)[unsafe_offset=chunk] = Int64(buf)


def _dep_prereq_body(ctx_addr: Int, _chunk: Int):
    Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0].store[
        ordering=Ordering.release
    ](Int64(1))


def _dep_child_body(ctx_addr: Int, _chunk: Int):
    var words = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=ctx_addr)
    var prereq_done = words[unsafe_offset=0].load[ordering=Ordering.acquire]()
    if prereq_done == 1:
        _ = words[unsafe_offset=1].fetch_add(Int64(1))


def _slow_futex_job(ctx_addr: Int, _chunk: Int):
    _ = external_call["usleep", Int32](UInt32(6000))  # 6 ms -> forces waiter to futex-park
    Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0].store[
        ordering=Ordering.release
    ](Int64(42))


@fieldwise_init
struct _ParkProbe(Copyable, Movable):
    var pool_addr: Int
    var started_addr: Int
    var parks_before: Int


def _wait_for_pool_park(ctx_addr: Int, _chunk: Int):
    ref probe = Pointer[_ParkProbe, MutAnyOrigin](unsafe_from_address=ctx_addr)[]
    ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=probe.pool_addr)[]
    var started = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=probe.started_addr)
    started[].store[ordering=Ordering.release](1)
    var deadline = get_time() + 5.0
    while pool.wait_parks() == probe.parks_before and get_time() < deadline:
        _ = external_call["usleep", Int32](UInt32(100))


def test_pillar2_slab_tls_and_futex_jobpool() raises:
    _ = memory_install()
    # 1. Pure-Mojo SlabPageAllocator across all 8 size classes + oversized direct mmap
    var slab = SlabPageAllocator(MEM_FRAME)
    var ptrs = List[Int]()
    var sizes: List[Int] = [16, 48, 96, 200, 400, 900, 1800, 3500, 12000]
    for i in range(len(sizes)):
        var p = slab.alloc(sizes[i])
        assert_true(p != 0)
        assert_equal(p & 15, 0)  # 16-byte aligned
        Pointer[Int64, MutAnyOrigin](unsafe_from_address=p)[unsafe_offset=0] = Int64(0x12340000 + i)
        ptrs.append(p)
    assert_equal(slab.live_allocations(), len(sizes))
    assert_true(slab.mapped_pages() >= 8)
    for i in range(len(ptrs)):
        assert_equal(
            Pointer[Int64, ImmAnyOrigin](unsafe_from_address=ptrs[i])[unsafe_offset=0],
            Int64(0x12340000 + i),
        )
        assert_true(slab.free(ptrs[i]))
    assert_equal(slab.live_allocations(), 0)
    slab.release()

    # 2. Growable mmap-backed ScratchArena (never returns 0 on overflow!)
    var scratch = ScratchArena(4096, MEM_FRAME)
    var p1 = scratch.alloc(2048, 64)
    var p2 = scratch.alloc(8192, 64)
    var p3 = scratch.alloc(16384, 64)
    assert_true(p1 != 0 and p2 != 0 and p3 != 0)
    assert_equal(p1 & 63, 0)
    assert_equal(p2 & 63, 0)
    assert_equal(p3 & 63, 0)
    assert_true(scratch.block_count >= 2)
    var cap_before_reset = scratch.total_capacity
    scratch.reset()
    assert_equal(scratch.used_bytes, 0)
    var p4 = scratch.alloc(8192, 64)
    assert_true(p4 != 0)
    assert_equal(scratch.total_capacity, cap_before_reset)  # reused warm blocks without new mmap
    scratch.trim()
    assert_equal(scratch.block_count, 1)
    scratch.release()

    # 3. TLS worker slot lookup & per-thread ScratchArena across 4 workers
    var pool = JobPool()
    assert_true(pool.start(4))
    assert_equal(tls_get_worker_slot(pool.address), 0)
    tls_scratch_reset()
    var main_s = tls_scratch_alloc(128, 16)
    assert_true(main_s != 0 and tls_scratch_used() >= 128 and tls_scratch_blocks() >= 1)

    var slots_seen = List[Int64](length=32, fill=-1)
    var scratch_ptrs = List[Int64](length=32, fill=0)
    var tctx = _TlsWorkerCtx(pool.address, Int(slots_seen.unsafe_ptr()), Int(scratch_ptrs.unsafe_ptr()))
    run_parallel_ctx(pool, 32, tctx, _tls_worker_body)
    for i in range(32):
        assert_true(slots_seen[i] >= 0 and slots_seen[i] <= 4)
        assert_true(scratch_ptrs[i] != 0)

    # 4. JobPool.depend() with 48 dependents (> MAX_DEPENDENTS=16 -> Pure-Mojo SlabPageAllocator overflow!)
    var dep_state = List[Int64](length=2, fill=0)
    var dep_addr = Int(dep_state.unsafe_ptr())
    var prereq = pool.create(_dep_prereq_body, dep_addr, chunks=1)
    var sink = pool.create(_dep_prereq_body, dep_addr, chunks=0)
    var children = List[Int]()
    for _ in range(48):
        var ch = pool.create(_dep_child_body, dep_addr, chunks=1)
        assert_true(ch != NO_JOB)
        pool.depend(ch, prereq)
        pool.depend(sink, ch)
        children.append(ch)
    pool.submit(prereq)
    for i in range(len(children)):
        pool.submit(children[i])
    pool.submit(sink)
    pool.wait(sink)
    assert_equal(dep_state[0], 1)
    assert_equal(dep_state[1], 48)
    assert_true(pool.dep_slab.mapped_pages() >= 1)
    assert_equal(pool.dep_slab.live_allocations(), 0)

    # 5. Futex-sleeping JobPool.wait(): slow worker job causes main thread to park on SYS_FUTEX
    var futex_flags = List[Int64](length=3, fill=0)
    var f_base = Int(futex_flags.unsafe_ptr())
    var slow1 = pool.create(_slow_futex_job, f_base, chunks=1)
    var slow2 = pool.create(_slow_futex_job, f_base + 8, chunks=1)
    pool.depend(slow2, slow1)
    pool.submit(slow1)
    pool.submit(slow2)
    pool.wait(slow2)
    assert_equal(futex_flags[0], 42)
    assert_equal(futex_flags[1], 42)
    # Wait until a worker owns the job, then hold it until the caller parks.
    var probe = _ParkProbe(Int(Pointer(to=pool)), f_base + 16, pool.wait_parks())
    var started = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=probe.started_addr)
    var j3 = pool.create(_wait_for_pool_park, Int(Pointer(to=probe)), chunks=1)
    pool.submit(j3)
    var deadline = get_time() + 5.0
    while started[].load[ordering=Ordering.acquire]() == 0 and get_time() < deadline:
        _ = external_call["usleep", Int32](UInt32(100))
    pool.wait(j3)
    assert_equal(futex_flags[2], 1)
    assert_true(pool.wait_parks() > probe.parks_before)
    pool.stop()
    print("  [PASS] (2) Pure-Mojo SlabPageAllocator, TLS ScratchArena, slab depend() & futex wait()")


# ============================================================================
# Pillar 3 Helpers: Off-Thread WorldCellStreamer & Async Lock-Free Profiler
# ============================================================================

def _prof_worker_body(prof_addr: Int, _chunk: Int):
    var prof = Profiler(prof_addr)
    for _ in range(50):
        var t0 = prof.now()
        var t1 = prof.now()
        prof.record(ZONE_MESH, t0, t1)


def test_pillar3_async_world_stream_and_profiler() raises:
    var pid = Int(external_call["getpid", Int32]())
    var base_dir = "/tmp/flint_v6_p3_" + String(pid)
    var save_dir = base_dir + "/saves"
    assert_true(make_dirs(base_dir))
    assert_true(make_dirs(save_dir))

    # Build two real .flscnb cells (with CellActor + LocalTransform + Parent/Children!)
    var reg = ComponentRegistry.with_builtins()
    reg.register[CellActor]()

    var w0 = World()
    var p0 = w0.spawn_empty()
    _ = w0.insert[CellActor](p0, CellActor("root0", ""))
    _ = w0.insert[LocalTransform](p0, LocalTransform(Vec3(1.0, 2.0, 3.0)))
    var c0 = w0.spawn_empty()
    _ = w0.insert[CellActor](c0, CellActor("child0", ""))
    _ = w0.insert[LocalTransform](c0, LocalTransform(Vec3(4.0, 5.0, 6.0)))
    assert_true(set_parent(w0, c0, p0))
    var sc0 = Scene("cell_0_0")
    var bytes0 = sc0.save_flscnb_bytes(w0, reg)
    assert_true(write_file_durable(base_dir + "/cell_0_0.flscnb", bytes0, sync=False))

    var w1 = World()
    var p1 = w1.spawn_empty()
    _ = w1.insert[CellActor](p1, CellActor("root1", ""))
    _ = w1.insert[LocalTransform](p1, LocalTransform(Vec3(10.0, 0.0, 0.0)))
    var sc1 = Scene("cell_5_0")
    var bytes1 = sc1.save_flscnb_bytes(w1, reg)
    assert_true(write_file_durable(base_dir + "/cell_5_0.flscnb", bytes1, sync=False))

    var assets = AssetServer()
    _ = assets.watch_loose_directory(base_dir)
    var streamer = WorldCellStreamer(cell_size=32.0, radius=0, save_directory=save_dir)
    streamer.define_cell(WorldCell("cell_0_0", 0, 0, "cell_0_0.flscnb"))
    streamer.define_cell(WorldCell("cell_5_0", 5, 0, "cell_5_0.flscnb"))

    var pool = JobPool()
    assert_true(pool.start(4))
    var live_world = World()

    # Load cell_0_0 off-thread via JobPool
    var ready = streamer.update_async(
        live_world, reg, assets, pool, Vec3(1.0, 0.0, 1.0), load_budget=2, wait_for_loads=True
    )
    assert_true(ready)
    assert_true(streamer.async_loads_dispatched >= 1)
    assert_equal(streamer.resident_count(), 1)
    var root0_e = streamer.resolve(live_world, "cell_0_0/root0")
    var child0_e = streamer.resolve(live_world, "cell_0_0/child0")
    assert_true(root0_e.valid() and child0_e.valid())
    # Verify Parent hierarchy remapped to live_world handles!
    var par_ptr = live_world.get_ptr[Parent](child0_e)
    assert_true(Bool(par_ptr))
    assert_true(par_ptr.value()[unsafe_offset=0].entity == root0_e)

    # Mutate entity in cell_0_0 and move focus far away -> triggers off-thread durable eviction save!
    live_world.get_ptr_mut[LocalTransform](root0_e).value()[unsafe_offset=0].translation = Vec3(77.0, 88.0, 99.0)
    _ = streamer.update_async(
        live_world, reg, assets, pool, Vec3(165.0, 0.0, 1.0), load_budget=2, wait_for_loads=True
    )
    assert_true(streamer.async_saves_dispatched >= 1)
    assert_equal(streamer.evictions, 1)
    streamer.flush_async_saves(pool)

    # Move focus back to cell_0_0 and verify persisted mutation reloaded from save_dir!
    _ = streamer.update_async(
        live_world, reg, assets, pool, Vec3(1.0, 0.0, 1.0), load_budget=2, wait_for_loads=True
    )
    var reloaded = streamer.resolve(live_world, "cell_0_0/root0")
    assert_true(reloaded.valid())
    var pos = live_world.get_ptr[LocalTransform](reloaded).value()[unsafe_offset=0].translation
    assert_true(abs(pos.x - Float32(77.0)) < Float32(1e-3))
    assert_true(abs(pos.y - Float32(88.0)) < Float32(1e-3))

    # Async Lock-Free Per-Thread SPSC Profiler + Async Chrome Trace JSON + Live record_gpu
    var trace_path = base_dir + "/trace_v6.json"
    var timeline = ProfileTimeline()
    assert_true(timeline.start(trace_path, overlay=False, async_flush=True))
    timeline.begin_frame()
    var t_start = profile_ticks()
    pool.run(_prof_worker_body, timeline.handle.address, chunks=16)
    var t_end = profile_ticks()
    timeline.handle.record_gpu(ZONE_GPU_FRAME, 0, t_start, t_end)
    timeline.handle.record_gpu_ns(ZONE_GPU_RASTER, 0, 1_000_000, 2_500_000, t_start, 1_000_000)
    timeline.handle.record_counter(ZONE_SIM, Int64(123456))
    timeline.end_frame()
    timeline.finish()

    assert_true(timeline.events_total >= 800)
    assert_equal(timeline.handle.dropped(), 0)
    assert_equal(timeline.gpu_spans_ingested, 2)
    assert_equal(timeline.counters_ingested, 1)
    assert_true(timeline.async_flushes_completed() >= 1)

    var trace_bytes = read_bytes(trace_path)
    assert_true(len(trace_bytes) > 200)
    var trace_str = String(unsafe_from_utf8=trace_bytes)
    assert_true("\"ph\":\"X\"" in trace_str)
    assert_true("\"ph\":\"C\"" in trace_str)
    assert_true("\"name\":\"gpu_frame\"" in trace_str)
    assert_true("\"name\":\"gpu_raster\"" in trace_str)

    _ = remove_file(trace_path)
    pool.stop()
    print("  [PASS] (3) Off-thread WorldCellStreamer & lock-free SPSC async Profiler + record_gpu")


# ============================================================================
# Pillar 4: Cross-ISA detmath Hardening
# ============================================================================

def test_pillar4_detmath_hardening() raises:
    # 1. NaN payload canonicalization (f32, f64, 8-lane SIMD)
    var custom_nan32_a = f32_from_bits(0x7FC01234)
    var custom_nan32_b = f32_from_bits(0xFFC0DEAD)
    assert_equal(f32_bits(canonicalize_f32(custom_nan32_a)), CANONICAL_QNAN_F32_BITS)
    assert_equal(f32_bits(canonicalize_f32(custom_nan32_b)), CANONICAL_QNAN_F32_BITS)
    assert_equal(f32_bits(det_atan(custom_nan32_b)), CANONICAL_QNAN_F32_BITS)
    assert_equal(f32_bits(det_exp(custom_nan32_a)), CANONICAL_QNAN_F32_BITS)

    var custom_nan64 = f64_from_bits(0xFFF80000DEADBEEF)
    assert_equal(f64_bits(canonicalize_f64(custom_nan64)), CANONICAL_QNAN_F64_BITS)
    assert_equal(f64_bits(det_sqrt_f64(-4.0)), CANONICAL_QNAN_F64_BITS)

    var v8 = SIMD[DType.float32, 8](1.0, custom_nan32_a, 2.0, custom_nan32_b, 3.0, 4.0, 5.0, 6.0)
    var c8 = canonicalize_f32x8(v8)
    assert_equal(f32_bits(c8[1]), CANONICAL_QNAN_F32_BITS)
    assert_equal(f32_bits(c8[3]), CANONICAL_QNAN_F32_BITS)
    assert_equal(c8[0], Float32(1.0))

    # 2. Payne-Hanek large-angle trig accuracy at |x| = 1_000_000.0 & 1e12!
    # True reference: sin(1e6) = -0.34999350217129294, cos(1e6) = 0.9367521275331447
    var ref_sin_1e6: Float64 = -0.34999350217129294
    var ref_cos_1e6: Float64 = 0.9367521275331447
    var s32 = det_sin(Float32(1_000_000.0))
    var c32 = det_cos(Float32(1_000_000.0))
    assert_true(abs(Float64(s32) - ref_sin_1e6) < 1e-6)
    assert_true(abs(Float64(c32) - ref_cos_1e6) < 1e-6)

    var s64 = det_sin_f64(1_000_000.0)
    var c64 = det_cos_f64(1_000_000.0)
    assert_true(abs(s64 - ref_sin_1e6) < 1e-14)
    assert_true(abs(c64 - ref_cos_1e6) < 1e-14)
    assert_true(abs(det_sin_f64(-1_000_000.0) + ref_sin_1e6) < 1e-14)

    # Ultra-large angle |x| = 1e12: sin^2 + cos^2 == 1 to < 1e-14
    var s12 = det_sin_f64(1.0e12)
    var c12 = det_cos_f64(1.0e12)
    assert_true(abs(s12 * s12 + c12 * c12 - 1.0) < 1e-14)

    # 3. Large-world DetVec3f64 math
    var earth_origin = DetVec3f64(6_371_000.0, 0.0, 0.0)
    var player_pos = DetVec3f64(6_371_003.0, 4.0, 0.0)
    assert_true(abs(earth_origin.distance_to(player_pos) - 5.0) < 1e-12)
    var rel = player_pos.relative_f32(earth_origin)
    assert_true(abs(rel.x - Float32(3.0)) < Float32(1e-6))
    assert_true(abs(rel.y - Float32(4.0)) < Float32(1e-6))
    var ux = DetVec3f64(1.0, 0.0, 0.0)
    var uy = DetVec3f64(0.0, 1.0, 0.0)
    var uz = ux.cross(uy)
    assert_true(uz == DetVec3f64(0.0, 0.0, 1.0))
    print("  [PASS] (4) Cross-ISA detmath NaN canonicalization, Payne-Hanek |x|=1e6 & DetVec3f64")


# ============================================================================
# Pillar 5: Hardened .flpk VFS, Manifest Validation & Schema-Evolving Checkpoint v2
# ============================================================================

def _write_u64_le_buf(mut buf: List[UInt8], off: Int, val: UInt64):
    for i in range(8):
        buf[off + i] = UInt8((val >> UInt64(i * 8)) & 0xFF)


def test_pillar5_vfs_manifest_and_checkpoint_v2() raises:
    var pid = Int(external_call["getpid", Int32]())
    var pack_path = "/tmp/flint_v6_p5_" + String(pid) + ".flpk"
    var spoof_path = "/tmp/flint_v6_p5_collide_" + String(pid) + ".flpk"
    var ckpt_v1_path = "/tmp/flint_v6_p5_v1_" + String(pid) + ".flckpt"
    var ckpt_v2_path = "/tmp/flint_v6_p5_v2_" + String(pid) + ".flckpt"

    # 1. Atomic write_flpk_v3 + byte-exact string-pool verification on find_by_path
    var payload_a = List[UInt8]()
    payload_a.append(0xAA)
    payload_a.append(0xBB)
    var chunks = List[FlpkBuildChunk]()
    chunks.append(FlpkBuildChunk(AssetUuid.from_path("assets/hero.bin"), "assets/hero.bin", 0, ASSET_KIND_RAW, payload_a^))
    assert_true(write_flpk_v3(pack_path, chunks))

    var arch = FlpkV3MappedArchive.open(pack_path)
    assert_true(arch.valid)
    assert_equal(arch.find_by_path("assets/hero.bin"), 0)
    assert_equal(arch.find_by_path("assets/missing.bin"), -1)
    arch.close()

    # Simulate a hostile 64-bit FNV collision: rewrite the path table's FNV64 slot to equal
    # fnv64_str("evil/collision.bin") and re-sign CRC64 so the archive passes header validation.
    # Because the string pool still holds "assets/hero.bin", find_by_path("evil/collision.bin")
    # MUST reject the hash-collision alias and return -1!
    var raw_img = encode_flpk_v3(chunks)
    var target_fnv = fnv64_str("evil/collision.bin")
    var old_fnv = fnv64_str("assets/hero.bin")
    # Locate path_table_offset from header[32..40] and hcap from header[40..44]
    var path_tbl_off = 0
    for i in range(8):
        path_tbl_off |= Int(raw_img[32 + i]) << (i * 8)
    var hcap = (
        Int(raw_img[40])
        | (Int(raw_img[41]) << 8)
        | (Int(raw_img[42]) << 16)
        | (Int(raw_img[43]) << 24)
    )
    var str_bytes = (
        Int(raw_img[44])
        | (Int(raw_img[45]) << 8)
        | (Int(raw_img[46]) << 16)
        | (Int(raw_img[47]) << 24)
    )
    # Clear old path table and place a colliding entry for target_fnv pointing to toc_idx 0
    for s in range(hcap):
        var s_off = path_tbl_off + s * 16
        _write_u64_le_buf(raw_img, s_off, 0)
        raw_img[s_off + 8] = 0xFF
        raw_img[s_off + 9] = 0xFF
        raw_img[s_off + 10] = 0xFF
        raw_img[s_off + 11] = 0xFF
        raw_img[s_off + 12] = 0
        raw_img[s_off + 13] = 0
        raw_img[s_off + 14] = 0
        raw_img[s_off + 15] = 0
    # Compute exact Robin-Hood home slot for (target_fnv, sub_id=0)
    var h = target_fnv ^ (UInt64(0) * UInt64(0x9E3779B97F4A7C15))
    h ^= h >> 33
    h *= 0xFF51AFD7ED558CCD
    h ^= h >> 33
    var home_slot = Int(h) & (hcap - 1)
    var c_off = path_tbl_off + home_slot * 16
    _write_u64_le_buf(raw_img, c_off, target_fnv)
    raw_img[c_off + 8] = 0   # toc_idx = 0 ("assets/hero.bin")
    raw_img[c_off + 9] = 0
    raw_img[c_off + 10] = 0
    raw_img[c_off + 11] = 0
    raw_img[c_off + 12] = 1  # psl = 1
    raw_img[c_off + 13] = 0
    raw_img[c_off + 14] = 0  # sub_id = 0
    raw_img[c_off + 15] = 0
    _ = old_fnv
    var str_end = path_tbl_off + hcap * 16 + str_bytes
    var meta_end = (str_end + 63) & ~63
    var c0 = crc64_ecma_ptr(address_of(raw_img), 56, 0)
    var c1 = crc64_ecma_ptr(address_of(raw_img) + 64, meta_end - 64, c0)
    _write_u64_le_buf(raw_img, 56, c1)
    assert_true(write_file_durable(spoof_path, raw_img, sync=False))

    var spoof_arch = FlpkV3MappedArchive.open(spoof_path)
    assert_true(spoof_arch.valid)
    # Hash matches slot 0, BUT string-pool verification catches the collision and refuses aliasing!
    assert_equal(spoof_arch.find_by_path("evil/collision.bin"), -1)
    spoof_arch.close()

    # 2. Strict AssetManifest.engine_format validation
    var good_json = String("{\"asset\":\"hero\",\"engine_format\":") + String(ENGINE_FORMAT) + String("}")
    var bad_ver_json = String("{\"asset\":\"hero\",\"engine_format\":999}")
    var missing_ver_json = String("{\"asset\":\"hero\"}")
    var good_b = List[UInt8]()
    for b in good_json.as_bytes(): good_b.append(b)
    var bad_b = List[UInt8]()
    for b in bad_ver_json.as_bytes(): bad_b.append(b)
    var miss_b = List[UInt8]()
    for b in missing_ver_json.as_bytes(): miss_b.append(b)

    var m_good = parse_manifest(good_b)
    assert_true(m_good.valid)
    assert_equal(m_good.engine_format, ENGINE_FORMAT)
    var m_bad = parse_manifest(bad_b)
    assert_false(m_bad.valid)
    assert_true("engine_format" in m_bad.error)
    var m_miss = parse_manifest(miss_b)
    assert_false(m_miss.valid)

    # 3. Atomic Schema-Tolerant Checkpoint v2 (forward + backward evolution & field reordering)
    var TAG_TICK = ckpt_field_tag("tick")
    var TAG_SCORE = ckpt_field_tag("score")
    var TAG_PLAYER = ckpt_field_tag("player")
    var TAG_DIFFICULTY = ckpt_field_tag("difficulty")
    var TAG_FUTURE_BLOB = ckpt_field_tag("future_blob")
    var TAG_META_SUB = ckpt_field_tag("meta_sub")

    # Write v1 checkpoint (missing TAG_DIFFICULTY)
    var w_v1 = CheckpointV2Writer(schema_version=1)
    w_v1.write_int(TAG_TICK, 420)
    w_v1.write_f64(TAG_SCORE, 9876.5)
    w_v1.write_string(TAG_PLAYER, "Aria")
    assert_true(save_checkpoint_v2_lz4(ckpt_v1_path, w_v1))

    # Newer v2 reader loads v1 checkpoint -> missing field gracefully defaults!
    var r_v1 = load_checkpoint_v2_lz4(ckpt_v1_path)
    assert_equal(r_v1.schema_version, 1)
    assert_equal(r_v1.read_int(TAG_TICK, -1), 420)
    assert_true(abs(r_v1.read_f64(TAG_SCORE, 0.0) - 9876.5) < 1e-9)
    assert_equal(r_v1.read_string(TAG_PLAYER, ""), "Aria")
    assert_equal(r_v1.read_string(TAG_DIFFICULTY, "normal"), "normal")  # defaulted!

    # Write v2 checkpoint with reordered fields + unknown future field + nested subrecord
    var w_v2 = CheckpointV2Writer(schema_version=2)
    w_v2.write_string(TAG_PLAYER, "Bram")
    w_v2.write_string(TAG_DIFFICULTY, "nightmare")
    w_v2.write_f64(TAG_FUTURE_BLOB, 3.14159265)
    w_v2.write_int(TAG_TICK, 9001)
    w_v2.write_f64(TAG_SCORE, 55.25)
    var sub = CheckpointV2Writer(schema_version=1)
    sub.write_bool(ckpt_field_tag("ironman"), True)
    w_v2.write_subrecord(TAG_META_SUB, sub)
    assert_true(save_checkpoint_v2_lz4(ckpt_v2_path, w_v2))

    # Older v1 reader loads v2 checkpoint -> reads reordered known fields & gracefully skips unknown fields!
    var r_v2 = load_checkpoint_v2_lz4(ckpt_v2_path)
    assert_equal(r_v2.schema_version, 2)
    assert_equal(r_v2.read_int(TAG_TICK, 0), 9001)
    assert_true(abs(r_v2.read_f64(TAG_SCORE, 0.0) - 55.25) < 1e-9)
    assert_equal(r_v2.read_string(TAG_PLAYER, ""), "Bram")
    assert_equal(r_v2.unread_field_count(), 3)  # difficulty, future_blob, meta_sub skipped cleanly!
    var r_sub = r_v2.read_subrecord(TAG_META_SUB)
    assert_true(r_sub.read_bool(ckpt_field_tag("ironman"), False))

    _ = remove_file(pack_path)
    _ = remove_file(spoof_path)
    _ = remove_file(ckpt_v1_path)
    _ = remove_file(ckpt_v2_path)
    print("  [PASS] (5) .flpk hash-collision guard, engine_format validation & atomic Checkpoint v2")


# ============================================================================
# Pillar 6 Helpers: Minimal Wasm32 Binary Encoder + Live ECS Mod Test
# ============================================================================

def _push_uleb(mut out: List[UInt8], val: Int):
    var v = UInt32(val)
    while True:
        var b = UInt8(v & 0x7F)
        v >>= 7
        if v != 0:
            out.append(b | 0x80)
        else:
            out.append(b)
            break


def _push_sleb(mut out: List[UInt8], val: Int):
    var v = val
    var more = True
    while more:
        var b = UInt8(v & 0x7F)
        v >>= 7
        var sign = (b & 0x40) != 0
        if (v == 0 and not sign) or (v == -1 and sign):
            more = False
        else:
            b |= 0x80
        out.append(b)


def _push_str_wasm(mut out: List[UInt8], s: String):
    var raw = s.as_bytes()
    _push_uleb(out, len(raw))
    for i in range(len(raw)):
        out.append(raw[i])


def _push_section(mut out: List[UInt8], sec_id: UInt8, body: List[UInt8]):
    out.append(sec_id)
    _push_uleb(out, len(body))
    for i in range(len(body)):
        out.append(body[i])


def _wasm_header() -> List[UInt8]:
    var out: List[UInt8] = [0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]
    return out^


def _wasm_f32_bytes(mut out: List[UInt8], v: Float32):
    var b = f32_bits(v)
    out.append(UInt8(b & 0xFF))
    out.append(UInt8((b >> 8) & 0xFF))
    out.append(UInt8((b >> 16) & 0xFF))
    out.append(UInt8((b >> 24) & 0xFF))


def _wasm_f64_bytes(mut out: List[UInt8], v: Float64):
    var b = f64_bits(v)
    for i in range(8):
        out.append(UInt8((b >> UInt64(i * 8)) & 0xFF))


def _build_wasm_infinite_loop() -> List[UInt8]:
    """(module (func (export "spin") (loop (br 0))))"""
    var w = _wasm_header()
    var sec_type: List[UInt8] = [1, 0x60, 0, 0]
    _push_section(w, 1, sec_type)
    var sec_func: List[UInt8] = [1, 0]
    _push_section(w, 3, sec_func)
    var sec_exp = List[UInt8]()
    _push_uleb(sec_exp, 1)
    _push_str_wasm(sec_exp, "spin")
    sec_exp.append(0x00)
    sec_exp.append(0)
    _push_section(w, 7, sec_exp)
    # code: 0 locals, loop 0x40, br 0, end, end
    var fn_body: List[UInt8] = [0, 0x03, 0x40, 0x0C, 0, 0x0B, 0x0B]
    var sec_code = List[UInt8]()
    _push_uleb(sec_code, 1)
    _push_uleb(sec_code, len(fn_body))
    for b in fn_body: sec_code.append(b)
    _push_section(w, 10, sec_code)
    return w^


def _build_wasm_oob_memory() -> List[UInt8]:
    """(module (memory 1 1) (func (export "oob") (result i32) (i32.load (i32.const 65536))))"""
    var w = _wasm_header()
    var sec_type: List[UInt8] = [1, 0x60, 0, 1, WASM_VAL_I32]
    _push_section(w, 1, sec_type)
    var sec_func: List[UInt8] = [1, 0]
    _push_section(w, 3, sec_func)
    var sec_mem: List[UInt8] = [1, 1, 1, 1]  # 1 memory, has_max=1, min=1, max=1
    _push_section(w, 5, sec_mem)
    var sec_exp = List[UInt8]()
    _push_uleb(sec_exp, 1)
    _push_str_wasm(sec_exp, "oob")
    sec_exp.append(0x00)
    sec_exp.append(0)
    _push_section(w, 7, sec_exp)
    var fn_body = List[UInt8]()
    fn_body.append(0)     # 0 locals
    fn_body.append(0x41)  # i32.const 65536
    _push_sleb(fn_body, 65536)
    fn_body.append(0x28)  # i32.load align=2 offset=0
    fn_body.append(2)
    fn_body.append(0)
    fn_body.append(0x0B)  # end
    var sec_code = List[UInt8]()
    _push_uleb(sec_code, 1)
    _push_uleb(sec_code, len(fn_body))
    for b in fn_body: sec_code.append(b)
    _push_section(w, 10, sec_code)
    return w^


def _build_wasm_ecs_mod(hp_delta: Float32, label_text: String) -> List[UInt8]:
    """Real Wasm32 module that:
      - Imports flint_ecs_entity_count, flint_ecs_entity_handle, flint_ecs_read_f32,
        flint_ecs_write_f32, flint_emit_event, flint_ui_draw_label, flint_log
      - Has 1 page linear memory with `label_text` stored in a Data segment at offset 0
      - Export `on_step()`: loops over all live entity handles, adds `hp_delta` to component 0
        offset 0 (Float32), emits event (id=7, payload=hp_delta), draws UI label, and logs!
    """
    var w = _wasm_header()
    # Types:
    # 0: () -> ()                  (on_step)
    # 1: () -> i32                 (entity_count)
    # 2: (i32) -> i32              (entity_handle)
    # 3: (i32, i32, i32) -> f32    (read_f32)
    # 4: (i32, i32, i32, f32) -> i32 (write_f32)
    # 5: (i32, f64) -> i32         (emit_event)
    # 6: (i32, i32, f32, f32) -> i32 (ui_draw_label)
    # 7: (i32, i32) -> i32         (log)
    var sec_type = List[UInt8]()
    _push_uleb(sec_type, 8)
    for b in [UInt8(0x60), 0, 0]: sec_type.append(b)
    for b in [UInt8(0x60), 0, 1, WASM_VAL_I32]: sec_type.append(b)
    for b in [UInt8(0x60), 1, WASM_VAL_I32, 1, WASM_VAL_I32]: sec_type.append(b)
    for b in [UInt8(0x60), 3, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_I32, 1, WASM_VAL_F32]: sec_type.append(b)
    for b in [UInt8(0x60), 4, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_F32, 1, WASM_VAL_I32]: sec_type.append(b)
    for b in [UInt8(0x60), 2, WASM_VAL_I32, WASM_VAL_F64, 1, WASM_VAL_I32]: sec_type.append(b)
    for b in [UInt8(0x60), 4, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_F32, WASM_VAL_F32, 1, WASM_VAL_I32]: sec_type.append(b)
    for b in [UInt8(0x60), 2, WASM_VAL_I32, WASM_VAL_I32, 1, WASM_VAL_I32]: sec_type.append(b)
    _push_section(w, 1, sec_type)

    # Imports (func indices 0..6):
    var sec_imp = List[UInt8]()
    _push_uleb(sec_imp, 7)
    var imp_names: List[String] = [
        "flint_ecs_entity_count",
        "flint_ecs_entity_handle",
        "flint_ecs_read_f32",
        "flint_ecs_write_f32",
        "flint_emit_event",
        "flint_ui_draw_label",
        "flint_log",
    ]
    var imp_types: List[Int] = [1, 2, 3, 4, 5, 6, 7]
    for i in range(7):
        _push_str_wasm(sec_imp, "flint")
        _push_str_wasm(sec_imp, imp_names[i])
        sec_imp.append(0x00)
        _push_uleb(sec_imp, imp_types[i])
    _push_section(w, 2, sec_imp)

    # Function 7 (local func 0): type 0 (() -> ())
    var sec_func: List[UInt8] = [1, 0]
    _push_section(w, 3, sec_func)

    # Memory: min=1, max=2
    var sec_mem: List[UInt8] = [1, 1, 1, 2]
    _push_section(w, 5, sec_mem)

    # Export "on_step" -> func 7
    var sec_exp = List[UInt8]()
    _push_uleb(sec_exp, 1)
    _push_str_wasm(sec_exp, "on_step")
    sec_exp.append(0x00)
    _push_uleb(sec_exp, 7)
    _push_section(w, 7, sec_exp)

    # Code for on_step():
    # locals: 0=i (i32), 1=n (i32), 2=handle (i32), 3=hp (f32)
    var body = List[UInt8]()
    _push_uleb(body, 2)         # 2 local decl groups
    _push_uleb(body, 3)         # 3 x i32
    body.append(WASM_VAL_I32)
    _push_uleb(body, 1)         # 1 x f32
    body.append(WASM_VAL_F32)

    # n = flint_ecs_entity_count()
    body.append(0x10); body.append(0)  # call 0
    body.append(0x21); body.append(1)  # local.set 1 (n)
    # i = 0
    body.append(0x41); body.append(0)
    body.append(0x21); body.append(0)

    # block (exit)
    body.append(0x02); body.append(0x40)
    #   loop (cont)
    body.append(0x03); body.append(0x40)
    #     if i >= n -> br 1 (exit block)
    body.append(0x20); body.append(0)  # local.get i
    body.append(0x20); body.append(1)  # local.get n
    body.append(0x4E)                  # i32.ge_s
    body.append(0x0D); body.append(1)  # br_if 1
    #     handle = flint_ecs_entity_handle(i)
    body.append(0x20); body.append(0)
    body.append(0x10); body.append(1)  # call 1
    body.append(0x21); body.append(2)  # local.set handle
    #     hp = flint_ecs_read_f32(handle, 0, 0) + hp_delta
    body.append(0x20); body.append(2)  # handle
    body.append(0x41); body.append(0)  # comp_handle = 0
    body.append(0x41); body.append(0)  # field_offset = 0
    body.append(0x10); body.append(2)  # call 2 (read_f32)
    body.append(0x43); _wasm_f32_bytes(body, hp_delta)  # f32.const hp_delta
    body.append(0x92)                  # f32.add
    body.append(0x21); body.append(3)  # local.set hp
    #     drop(flint_ecs_write_f32(handle, 0, 0, hp))
    body.append(0x20); body.append(2)
    body.append(0x41); body.append(0)
    body.append(0x41); body.append(0)
    body.append(0x20); body.append(3)
    body.append(0x10); body.append(3)  # call 3 (write_f32)
    body.append(0x1A)                  # drop
    #     i = i + 1; br 0 (loop)
    body.append(0x20); body.append(0)
    body.append(0x41); body.append(1)
    body.append(0x6A)                  # i32.add
    body.append(0x21); body.append(0)
    body.append(0x0C); body.append(0)  # br 0
    body.append(0x0B)  # end loop
    body.append(0x0B)  # end block

    # drop(flint_emit_event(7, Float64(hp_delta)))
    body.append(0x41); _push_sleb(body, 7)
    body.append(0x44); _wasm_f64_bytes(body, Float64(hp_delta))
    body.append(0x10); body.append(4)  # call 4 (emit_event)
    body.append(0x1A)

    # drop(flint_ui_draw_label(0, len, 12.0, 24.0))
    var slen = label_text.byte_length()
    body.append(0x41); body.append(0)
    body.append(0x41); _push_sleb(body, slen)
    body.append(0x43); _wasm_f32_bytes(body, Float32(12.0))
    body.append(0x43); _wasm_f32_bytes(body, Float32(24.0))
    body.append(0x10); body.append(5)  # call 5 (ui_draw_label)
    body.append(0x1A)

    # drop(flint_log(0, len))
    body.append(0x41); body.append(0)
    body.append(0x41); _push_sleb(body, slen)
    body.append(0x10); body.append(6)  # call 6 (log)
    body.append(0x1A)

    body.append(0x0B)  # end func

    var sec_code = List[UInt8]()
    _push_uleb(sec_code, 1)
    _push_uleb(sec_code, len(body))
    for b in body: sec_code.append(b)
    _push_section(w, 10, sec_code)

    # Data segment: copy label_text at memory offset 0
    var sec_data = List[UInt8]()
    _push_uleb(sec_data, 1)    # 1 segment
    sec_data.append(0)         # mem 0
    sec_data.append(0x41); sec_data.append(0); sec_data.append(0x0B)  # i32.const 0; end
    _push_str_wasm(sec_data, label_text)
    _push_section(w, 11, sec_data)
    return w^


@fieldwise_init
struct ModHealth(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v6.test.ModHealth")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var hp: Float32
    var bonus: Int32


def test_pillar6_wasm32_sandbox_and_engine_app() raises:
    var secret = String("flint-v6-mod-signing-secret")

    # 1. Fuel exhaustion trap on infinite Wasm32 loop
    var spin_wasm = _build_wasm_infinite_loop()
    var spin_vm = ModSandboxVm(ModManifest("spin-mod", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=250))
    spin_vm.load_wasm(spin_wasm, allow_unsigned=True)
    assert_equal(spin_vm.call_export("spin"), TRAP_OUT_OF_FUEL)
    assert_equal(spin_vm.last_fuel_used, 250)

    # 2. Bounds-checked linear memory OOB trap
    var oob_wasm = _build_wasm_oob_memory()
    var oob_vm = ModSandboxVm(ModManifest("oob-mod", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=1000, max_memory_pages=1))
    oob_vm.load_wasm(oob_wasm, allow_unsigned=True)
    assert_equal(oob_vm.call_export("oob"), TRAP_MEMORY_OOB)

    # 3. Signed .flmod package verification & tamper rejection
    var v1_wasm = _build_wasm_ecs_mod(Float32(10.0), "HUD:v1")
    var m_v1 = ModManifest("heal-mod", "1.0.0", MOD_CAP_ALL, fuel_limit=50000, max_memory_pages=4)
    m_v1.signature_hex = sign_flmod_manifest(m_v1, v1_wasm, secret)
    assert_true(verify_flmod_manifest(m_v1, v1_wasm, secret))
    var pkg = encode_flmod_package(m_v1, v1_wasm)
    var decoded = decode_flmod_package(pkg)
    assert_true(verify_flmod_manifest(decoded[0], decoded[1], secret))

    # Tamper 1 byte -> signature MUST fail!
    var tampered = v1_wasm.copy()
    tampered[len(tampered) - 1] ^= 0xFF
    assert_false(verify_flmod_manifest(m_v1, tampered, secret))
    var sig_rejected = False
    var bad_vm = ModSandboxVm(m_v1.copy())
    try:
        bad_vm.load_wasm(tampered, secret)
    except:
        sig_rejected = True
    assert_true(sig_rejected)
    assert_equal(bad_vm.last_trap, TRAP_SIGNATURE_INVALID)

    # 4. Capability denial trap: run ECS write mod WITHOUT MOD_CAP_ECS_WRITE
    var world_cap = World()
    var hp_tid_cap = world_cap.register_component[ModHealth]()
    var e_cap = world_cap.spawn_empty()
    _ = world_cap.insert[ModHealth](e_cap, ModHealth(Float32(50.0), 0))
    var hp_schema_p6 = PodComponentSchema("ModHealth", 8)
    hp_schema_p6.component_hash = ModHealth.COMPONENT_ID
    assert_true(hp_schema_p6.add_field(PodFieldDesc("hp", POD_FIELD_F32, 0, 4)))
    assert_true(hp_schema_p6.add_field(PodFieldDesc("bonus", POD_FIELD_INT, 4, 4)))
    var ro_vm = ModSandboxVm(ModManifest("ro-mod", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=50000))
    ro_vm.pod_schemas.append(hp_schema_p6.copy())
    ro_vm.load_wasm(v1_wasm, allow_unsigned=True)
    var exposed_cap: List[Int] = [hp_tid_cap]
    assert_equal(ro_vm.call_export_with_world("on_step", world_cap, exposed_cap), TRAP_CAPABILITY_DENIED)
    assert_true(abs(world_cap.get_ptr[ModHealth](e_cap).value()[unsafe_offset=0].hp - Float32(50.0)) < Float32(1e-4))

    # 5. Live ECS entity mutation, UI, Events, Logs + Hot-Swap + Unload inside EngineApp & Schedule!
    var app = EngineApp(AppConfig(title="v6-wasm-test", headless=True, worker_threads=2))
    var hp_tid = app.register_component[ModHealth]()
    var pod_reg_p6 = PodSchemaRegistryResource()
    pod_reg_p6.schemas.append(hp_schema_p6.copy())
    app.insert_resource[PodSchemaRegistryResource](pod_reg_p6^)
    var e1 = app.world.spawn_empty()
    var e2 = app.world.spawn_empty()
    _ = app.world.insert[ModHealth](e1, ModHealth(Float32(100.0), 1))
    _ = app.world.insert[ModHealth](e2, ModHealth(Float32(50.0), 2))

    var rw_mask = ComponentBitSet().with_bit(hp_tid)
    var exposed: List[Int] = [hp_tid]
    var mod_sys_id = app.register_sandboxed_mod(
        "heal-mod",
        STAGE_UPDATE,
        m_v1.copy(),
        v1_wasm,
        "on_step",
        reads=rw_mask,
        writes=rw_mask,
        exposed_comp_tids=exposed,
        secret_key=secret,
    )
    assert_true(mod_sys_id >= 0)
    app.startup()
    app.step_one_frame(Float32(1.0 / 60.0))

    assert_true(abs(app.world.get_ptr[ModHealth](e1).value()[unsafe_offset=0].hp - Float32(110.0)) < Float32(1e-4))
    assert_true(abs(app.world.get_ptr[ModHealth](e2).value()[unsafe_offset=0].hp - Float32(60.0)) < Float32(1e-4))
    var entry_opt = app.get_sandboxed_mod_entry("heal-mod")
    assert_true(Bool(entry_opt))
    ref entry1 = entry_opt.value()[unsafe_offset=0]
    assert_equal(entry1.last_trap, TRAP_NONE)
    assert_equal(entry1.steps_executed, 1)
    assert_equal(len(entry1.vm.emitted_event_records), 1)
    assert_equal(entry1.vm.emitted_event_records[0].event_id, 7)
    assert_equal(len(entry1.vm.ui_labels), 1)
    assert_equal(entry1.vm.ui_labels[0].text, "HUD:v1")
    assert_equal(len(entry1.vm.log_messages), 1)
    assert_equal(entry1.vm.log_messages[0], "HUD:v1")

    # Hot-swap live to v2 (+25.0 hp per frame, label "HUD:v2") via Schedule.replace_system!
    var v2_wasm = _build_wasm_ecs_mod(Float32(25.0), "HUD:v2")
    var m_v2 = ModManifest("heal-mod", "2.0.0", MOD_CAP_ALL, fuel_limit=50000, max_memory_pages=4)
    m_v2.signature_hex = sign_flmod_manifest(m_v2, v2_wasm, secret)
    assert_true(app.hot_swap_mod("heal-mod", m_v2^, v2_wasm, "on_step", secret))
    app.step_one_frame(Float32(1.0 / 60.0))

    assert_true(abs(app.world.get_ptr[ModHealth](e1).value()[unsafe_offset=0].hp - Float32(135.0)) < Float32(1e-4))
    assert_true(abs(app.world.get_ptr[ModHealth](e2).value()[unsafe_offset=0].hp - Float32(85.0)) < Float32(1e-4))
    ref entry2 = app.get_sandboxed_mod_entry("heal-mod").value()[unsafe_offset=0]
    assert_equal(entry2.swap_count, 1)
    assert_equal(entry2.vm.ui_labels[0].text, "HUD:v2")

    # Unload mod via Schedule.remove_plugin_systems -> next frame does NOT mutate entities!
    assert_equal(app.unload_sandboxed_mod("heal-mod"), 1)
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(abs(app.world.get_ptr[ModHealth](e1).value()[unsafe_offset=0].hp - Float32(135.0)) < Float32(1e-4))
    assert_true(abs(app.world.get_ptr[ModHealth](e2).value()[unsafe_offset=0].hp - Float32(85.0)) < Float32(1e-4))
    app.shutdown()
    print("  [PASS] (6) Wasm32 ModSandboxVm (fuel/OOB/cap/HMAC/.flmod) + live ECS mutation & hot-swap")


# ============================================================================
# Pillar 7: Round 2 Hardening (#19, #20, #22, #24, #25)
# ============================================================================

@fieldwise_init
struct R2SparseTag(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v6.r2.R2SparseTag")
    comptime STORAGE_MODE: Int = STORAGE_SPARSE
    var flag: Int32


@fieldwise_init
struct R2SparseBoost(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v6.r2.R2SparseBoost")
    comptime STORAGE_MODE: Int = STORAGE_SPARSE
    var mult: Float32


@fieldwise_init
struct R2TargetLink(SerializableComponent, Copyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v6.r2.R2TargetLink")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "R2TargetLink"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("R2TL")
    comptime SCHEMA_VERSION: Int = 1

    var target: Entity
    var target_slot: Int

    def __init__(out self):
        self.target = NULL_ENTITY
        self.target_slot = -1

    def write_bin(self, mut w: BlobWriter):
        w.integer(self.target_slot)

    @staticmethod
    def read_bin(mut r: BlobReader, version: Int) raises -> Self:
        _ = version
        var slot = r.integer()
        return R2TargetLink(NULL_ENTITY, slot)

    def write_json(self) -> String:
        return "{\"target_slot\": " + String(self.target_slot) + "}"

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var sn = doc.object_get(node, "target_slot")
        var slot = doc.integer(sn, -1) if sn >= 0 else -1
        return R2TargetLink(NULL_ENTITY, slot)


def _r2_link_write_bin_slots(
    world_addr: Int, entity: Entity, ent_to_slot_addr: Int, blob_out_addr: Int
) -> Bool:
    ref world = Pointer[World, ImmAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    ref ent_to_slot = Pointer[List[Int], ImmAnyOrigin](unsafe_from_address=ent_to_slot_addr)[unsafe_offset=0]
    ref out = Pointer[BlobWriter, MutAnyOrigin](unsafe_from_address=blob_out_addr)[unsafe_offset=0]
    var ptr_opt = world.get_ptr[R2TargetLink](entity)
    if not ptr_opt:
        return False
    ref tl = ptr_opt.value()[unsafe_offset=0]
    var slot = tl.target_slot
    if world.is_alive(tl.target) and Int(tl.target.index) < len(ent_to_slot):
        slot = ent_to_slot[Int(tl.target.index)]
    var tmp = R2TargetLink(NULL_ENTITY, slot)
    out.begin(R2TargetLink.SCHEMA_FOURCC, R2TargetLink.SCHEMA_VERSION)
    tmp.write_bin(out)
    out.end()
    return True


def _r2_link_write_json_slots(
    world_addr: Int, entity: Entity, ent_to_slot_addr: Int, str_out_addr: Int
) -> Bool:
    ref world = Pointer[World, ImmAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    ref ent_to_slot = Pointer[List[Int], ImmAnyOrigin](unsafe_from_address=ent_to_slot_addr)[unsafe_offset=0]
    ref s_out = Pointer[String, MutAnyOrigin](unsafe_from_address=str_out_addr)[unsafe_offset=0]
    var ptr_opt = world.get_ptr[R2TargetLink](entity)
    if not ptr_opt:
        return False
    ref tl = ptr_opt.value()[unsafe_offset=0]
    var slot = tl.target_slot
    if world.is_alive(tl.target) and Int(tl.target.index) < len(ent_to_slot):
        slot = ent_to_slot[Int(tl.target.index)]
    s_out = "{\"target_slot\": " + String(slot) + "}"
    return True


def _r2_link_resolve_slots(world_addr: Int, entity: Entity, spawned_addr: Int):
    ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    ref spawned = Pointer[List[Entity], ImmAnyOrigin](unsafe_from_address=spawned_addr)[unsafe_offset=0]
    var tl_opt = world.get_ptr_mut[R2TargetLink](entity)
    if not tl_opt:
        return
    ref tl = tl_opt.value()[unsafe_offset=0]
    if tl.target_slot >= 0 and tl.target_slot < len(spawned):
        tl.target = spawned[tl.target_slot]
        tl.target_slot = -1


def _r2_sparse_chunk_kernel(chunk: ChunkView, worker_id: Int, _ctx: Int):
    _ = worker_id
    for row in range(chunk.len()):
        var pa = chunk.cell_ptr[CompA](0, row)
        var pb = chunk.cell_ptr[R2SparseBoost](1, row)
        pa[unsafe_offset=0].v = pa[unsafe_offset=0].v * pb[unsafe_offset=0].mult


def _r2_par1_kernel(_w: Int, _r: Int, _e: Entity, pa: Pointer[CompA, MutAnyOrigin], _ctx: Int):
    pa[unsafe_offset=0].v += Float32(1.0)


def _r2_par2_kernel(
    _w: Int,
    _r: Int,
    _e: Entity,
    pa: Pointer[CompA, MutAnyOrigin],
    pb: Pointer[CompB, MutAnyOrigin],
    _ctx: Int,
):
    pa[unsafe_offset=0].v += pb[unsafe_offset=0].v


def _r2_par3_kernel(
    _w: Int,
    _r: Int,
    _e: Entity,
    pa: Pointer[CompA, MutAnyOrigin],
    pb: Pointer[CompB, MutAnyOrigin],
    pc: Pointer[CompC, MutAnyOrigin],
    _ctx: Int,
):
    pa[unsafe_offset=0].v += pb[unsafe_offset=0].v + pc[unsafe_offset=0].v


def _r2_register_move_and_destroy_host(
    mut sched: Schedule,
    mut world: World,
    mut res: Resources,
    mut pool: JobPool,
    mut cmds: ParallelCommands,
) -> Int:
    var host1 = HotReloadHost()
    var sid = host1.register_in_schedule(sched, STAGE_UPDATE, "r2_hr_sys", "r2_hr_tag")
    var host2 = host1^
    sched.run_stage(STAGE_UPDATE, world, res, pool, cmds)
    _ = host2.reload_generation
    return sid


def _r2_barrier_scratch_job(ctx: Int, i: Int):
    _ = i
    var seen_zero = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=ctx)
    if tls_scratch_used() == 0:
        _ = seen_zero[unsafe_offset=0].fetch_add[ordering=Ordering.relaxed](1)
    var p = tls_scratch_alloc(128, 16)
    if p != 0:
        Pointer[UInt8, MutAnyOrigin](unsafe_from_address=p)[unsafe_offset=0] = UInt8(0x5A)


def _r2_overflow_profiler_job(ctx_addr: Int, i: Int):
    var prof_addr = Pointer[Int, ImmAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var prof = Profiler(prof_addr)
    var t0 = prof.now()
    var acc = i * 3 + 1
    _ = acc
    var t1 = prof.now()
    prof.record(ZONE_SIM, t0, t1)


def _build_wasm_stack_underflow() -> List[UInt8]:
    """(module (func (export "bad") (i32.add) (drop))) — empty stack underflow."""
    var w = _wasm_header()
    var sec_type: List[UInt8] = [1, 0x60, 0, 0]
    _push_section(w, 1, sec_type)
    var sec_func: List[UInt8] = [1, 0]
    _push_section(w, 3, sec_func)
    var sec_exp = List[UInt8]()
    _push_uleb(sec_exp, 1)
    _push_str_wasm(sec_exp, "bad")
    sec_exp.append(0x00); _push_uleb(sec_exp, 0)
    _push_section(w, 7, sec_exp)
    var fn_body: List[UInt8] = [0x00, 0x6A, 0x1A, 0x0B]  # i32.add on empty stack!
    var sec_code = List[UInt8]()
    _push_uleb(sec_code, 1)
    _push_uleb(sec_code, len(fn_body))
    for b in fn_body:
        sec_code.append(b)
    _push_section(w, 10, sec_code)
    return w^


def _build_wasm_i32_binop_export(op: UInt8, lhs: Int, rhs: Int, out_mem_addr: Int) -> List[UInt8]:
    """(module (memory 1) (func (export "run") (i32.store (i32.const out_mem_addr) (op (i32.const lhs) (i32.const rhs)))))"""
    var w = _wasm_header()
    var sec_type: List[UInt8] = [1, 0x60, 0, 0]
    _push_section(w, 1, sec_type)
    var sec_func: List[UInt8] = [1, 0]
    _push_section(w, 3, sec_func)
    var sec_mem: List[UInt8] = [1, 0x00, 1]
    _push_section(w, 5, sec_mem)
    var sec_exp = List[UInt8]()
    _push_uleb(sec_exp, 1)
    _push_str_wasm(sec_exp, "run")
    sec_exp.append(0x00); _push_uleb(sec_exp, 0)
    _push_section(w, 7, sec_exp)
    var fn_body = List[UInt8]()
    fn_body.append(0x00)  # 0 locals
    fn_body.append(0x41); _push_sleb(fn_body, out_mem_addr)
    fn_body.append(0x41); _push_sleb(fn_body, lhs)
    fn_body.append(0x41); _push_sleb(fn_body, rhs)
    fn_body.append(op)
    fn_body.append(0x36); fn_body.append(0x02); fn_body.append(0x00)  # i32.store align=2 offset=0
    fn_body.append(0x0B)
    var sec_code = List[UInt8]()
    _push_uleb(sec_code, 1)
    _push_uleb(sec_code, len(fn_body))
    for b in fn_body:
        sec_code.append(b)
    _push_section(w, 10, sec_code)
    return w^


def test_pillar7_r2_core_ecs_scene_profiler_wasm_hardening() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. (#22) WorldCellStreamer non-Parent Entity remap (`resolve_entity_slots`) + Scene single-pass merge
    var reg = ComponentRegistry.with_builtins()
    reg.register[CellActor]()
    reg.register[R2TargetLink]()
    reg.set_slot_hooks[R2TargetLink](
        _r2_link_write_bin_slots,
        _r2_link_write_json_slots,
        _r2_link_resolve_slots,
    )
    var src_world = World()
    reg.ensure_registered_in_world(src_world)
    var src_anchor = src_world.spawn_empty()
    var src_follower = src_world.spawn_empty()
    _ = src_world.insert[CellActor](src_anchor, CellActor("anchor", ""))
    _ = src_world.insert[CellActor](src_follower, CellActor("follower", ""))
    _ = src_world.insert[LocalTransform](src_anchor, LocalTransform(Vec3(11.0, 0.0, 0.0)))
    _ = src_world.insert[LocalTransform](src_follower, LocalTransform(Vec3(12.0, 0.0, 0.0)))
    _ = src_world.insert[R2TargetLink](src_follower, R2TargetLink(src_anchor, -1))
    var sc_r2 = Scene("r2_scene")
    var flscn_txt = sc_r2.save_flscn_bytes(src_world, reg)
    var flscnb_bin = sc_r2.save_flscnb_bytes(src_world, reg)

    # Single-pass merge (clear_existing=False) into a non-empty live World (shifts entity indices by +3)
    var merge_world = World()
    reg.ensure_registered_in_world(merge_world)
    var pre0 = merge_world.spawn_empty()
    var pre1 = merge_world.spawn_empty()
    var pre2 = merge_world.spawn_empty()
    _ = merge_world.insert[LocalTransform](pre0, LocalTransform(Vec3(1.0, 0.0, 0.0)))
    _ = merge_world.insert[LocalTransform](pre1, LocalTransform(Vec3(2.0, 0.0, 0.0)))
    _ = merge_world.insert[LocalTransform](pre2, LocalTransform(Vec3(3.0, 0.0, 0.0)))
    var spawned_txt = sc_r2.load_flscn_bytes(merge_world, reg, flscn_txt, clear_existing=False)
    assert_equal(len(spawned_txt), 2)
    assert_true(merge_world.is_alive(pre0) and merge_world.is_alive(pre2))
    var f_txt_link = merge_world.get_ptr[R2TargetLink](spawned_txt[1])
    assert_true(Bool(f_txt_link))
    assert_equal(f_txt_link.value()[unsafe_offset=0].target.index, spawned_txt[0].index)
    assert_true(spawned_txt[0].index >= UInt32(3))

    var spawned_bin = sc_r2.load_flscnb_bytes(merge_world, reg, flscnb_bin, clear_existing=False)
    assert_equal(len(spawned_bin), 2)
    var f_bin_link = merge_world.get_ptr[R2TargetLink](spawned_bin[1])
    assert_true(Bool(f_bin_link))
    assert_equal(f_bin_link.value()[unsafe_offset=0].target.index, spawned_bin[0].index)
    assert_true(spawned_bin[0].index >= UInt32(5))

    # WorldCellStreamer async commit: staging entity indices 0,1 must remap to live indices >= 3!
    var cell_dir = "/tmp/flint_v6_r2_cell_" + String(pid)
    var cell_save_dir = cell_dir + "/saves"
    var cell_path = cell_dir + "/cell_r2.flscnb"
    _ = make_dirs(cell_dir)
    _ = make_dirs(cell_save_dir)
    assert_true(write_file_durable(cell_path, flscnb_bin, sync=False))
    var stream_world = World()
    reg.ensure_registered_in_world(stream_world)
    for _ in range(3):
        var dummy = stream_world.spawn_empty()
        _ = stream_world.insert[LocalTransform](dummy, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    var r2_assets = AssetServer()
    _ = r2_assets.watch_loose_directory(cell_dir)
    var streamer = WorldCellStreamer(cell_size=32.0, radius=0, save_directory=cell_save_dir)
    streamer.define_cell(WorldCell("r2_cell", 0, 0, "cell_r2.flscnb"))
    var stream_pool = JobPool()
    assert_true(stream_pool.start(2))
    var committed_cell = streamer.update_async(
        stream_world, reg, r2_assets, stream_pool, Vec3(1.0, 0.0, 1.0), load_budget=2, wait_for_loads=True
    )
    assert_true(committed_cell)
    var live_anchor = streamer.resolve(stream_world, "r2_cell/anchor")
    var live_follower = streamer.resolve(stream_world, "r2_cell/follower")
    assert_true(live_anchor.valid() and live_follower.valid())
    assert_true(live_anchor.index >= UInt32(3))
    var slink_opt = stream_world.get_ptr[R2TargetLink](live_follower)
    assert_true(Bool(slink_opt))
    assert_equal(slink_opt.value()[unsafe_offset=0].target.index, live_anchor.index)
    assert_equal(slink_opt.value()[unsafe_offset=0].target.generation, live_anchor.generation)
    assert_true(stream_world.is_alive(slink_opt.value()[unsafe_offset=0].target))
    stream_pool.stop()
    _ = remove_file(cell_path)

    # 2. (#19) ECS QueryState STORAGE_SPARSE + top-level flint.ecs exports + par_for_each1/2/3 + transform_hierarchy
    var w = World()
    register_transform_components(w)
    var tid_a = w.register_component[CompA]()
    var tid_b = w.register_component[CompB]()
    var tid_c = w.register_component[CompC]()
    var tid_stag = w.register_component[R2SparseTag]()
    var tid_sboost = w.register_component[R2SparseBoost]()
    var ents = List[Entity]()
    for i in range(64):
        var e = w.spawn_empty()
        _ = w.insert[CompA](e, CompA(Float32(i + 1)))
        _ = w.insert[CompB](e, CompB(Float32(2.0)))
        _ = w.insert[CompC](e, CompC(Float32(3.0)))
        _ = w.insert[LocalTransform](e, LocalTransform(Vec3(Float32(i), 0.0, 0.0)))
        if (i & 1) == 0:
            _ = w.insert[R2SparseBoost](e, R2SparseBoost(Float32(2.0)))
        if (i % 4) == 0:
            _ = w.insert[R2SparseTag](e, R2SparseTag(Int32(1)))
        ents.append(e)

    # Required STORAGE_SPARSE (R2SparseBoost) AND excluded STORAGE_SPARSE (R2SparseTag):
    # Matches indices where i % 2 == 0 and i % 4 != 0 (i.e. i = 2, 6, 10, ..., 62 -> 16 entities)
    var sp_req: List[Int] = [tid_a, tid_sboost]
    var sp_ex = ComponentBitSet().with_bit(tid_stag)
    var sp_q = QueryState(sp_req, sp_ex)
    var q_pool = JobPool()
    assert_true(q_pool.start(2))
    var matched_par = par_for_each_chunk[_r2_sparse_chunk_kernel](w, sp_q, q_pool)
    assert_equal(matched_par, 16)
    assert_true(abs(w.get_ptr[CompA](ents[2]).value()[unsafe_offset=0].v - Float32(6.0)) < Float32(1e-4))
    assert_true(abs(w.get_ptr[CompA](ents[0]).value()[unsafe_offset=0].v - Float32(1.0)) < Float32(1e-4))  # excluded!
    assert_true(abs(w.get_ptr[CompA](ents[1]).value()[unsafe_offset=0].v - Float32(2.0)) < Float32(1e-4))  # missing boost!

    # Migrated par_for_each1/2/3 on top of QueryState + par_for_each_chunk
    w.par_for_each1[CompA](q_pool, _r2_par1_kernel)
    w.par_for_each2[CompA, CompB](q_pool, _r2_par2_kernel)
    w.par_for_each3[CompA, CompB, CompC](q_pool, _r2_par3_kernel)
    # ents[1] started at 2.0 -> +1 +2 +5 = 10.0
    assert_true(abs(w.get_ptr[CompA](ents[1]).value()[unsafe_offset=0].v - Float32(10.0)) < Float32(1e-4))

    # TransformPropagationCache + snapshot_prev_global_transforms using cached QueryStates
    _ = w.insert[PrevGlobalTransform](ents[5], PrevGlobalTransform())
    var tcache = TransformPropagationCache()
    propagate_transforms_parallel_cached(w, q_pool, tcache)
    var gt_e5 = w.get_ptr[GlobalTransform](ents[5])
    assert_true(Bool(gt_e5))
    assert_true(abs(gt_e5.value()[unsafe_offset=0].translation.x - Float32(5.0)) < Float32(1e-4))
    snapshot_prev_global_transforms(w, q_pool)
    var pgt_e5 = w.get_ptr[PrevGlobalTransform](ents[5])
    assert_true(Bool(pgt_e5))
    assert_true(abs(pgt_e5.value()[unsafe_offset=0].value.translation.x - Float32(5.0)) < Float32(1e-4))

    # 3. (#20) SlabPageAllocator TLS tcache magazines, medium-block (>4 KiB) pool tier & JobPool barrier_reset_scratch
    var slab = SlabPageAllocator()
    var sm_ptrs = List[Int]()
    for _ in range(32):
        sm_ptrs.append(slab.alloc(64))
    for i in range(len(sm_ptrs)):
        _ = slab.free(sm_ptrs[i])
    # Reallocate from hot TLS tcache magazine
    var hit_ptrs = List[Int]()
    for _ in range(16):
        hit_ptrs.append(slab.alloc(64))
    assert_true(slab.tcache_hits() >= 16)
    for i in range(len(hit_ptrs)):
        _ = slab.free(hit_ptrs[i])
    # Medium-block slab tier (8 KiB .. 256 KiB, not raw mmap!)
    var m1 = slab.alloc(12 * 1024)
    var m2 = slab.alloc(64 * 1024)
    var m3 = slab.alloc(200 * 1024)
    assert_true(m1 != 0 and m2 != 0 and m3 != 0)
    assert_true(slab.medium_allocations() >= 3)
    _ = slab.free(m1)
    _ = slab.free(m2)
    _ = slab.free(m3)
    assert_equal(slab.live_allocations(), 0)

    var resets_before = tls_scratch_resets()
    var zero_counter = Atomic[Int64](0)
    run_parallel_ctx(q_pool, 8, zero_counter, _r2_barrier_scratch_job)
    _ = q_pool.barrier_reset_scratch()
    assert_equal(q_pool.scratch_epoch(), Int64(1))
    zero_counter.store[ordering=Ordering.sequential](0)
    run_parallel_ctx(q_pool, 8, zero_counter, _r2_barrier_scratch_job)
    assert_true(zero_counter.load[ordering=Ordering.sequential]() >= 1)
    assert_true(tls_scratch_resets() > resets_before)
    q_pool.stop()

    # 4. (#24) Profiler overflow-slot mutex guard beyond MAX_RING_SLOTS - 1
    var ov_tl = ProfileTimeline()
    assert_true(ov_tl.start("", overlay=False, async_flush=False))
    # Saturate active ring counter so fresh workers land on OVERFLOW_RING_SLOT simultaneously
    ov_tl.handle.word(ACTIVE_RINGS_WORD)[unsafe_offset=0].store[ordering=Ordering.sequential](
        Int64(MAX_RING_SLOTS)
    )
    var ov_pool = JobPool()
    assert_true(ov_pool.start(4))
    var ov_ctx = ov_tl.handle.address
    run_parallel_ctx(ov_pool, 64, ov_ctx, _r2_overflow_profiler_job)
    ov_pool.stop()
    ov_tl.end_frame()
    assert_true(ov_tl.events_total >= 64)
    ov_tl.finish()

    # 5. (#25) Wasm32 sandbox hardening (empty key rejection, manifest binding, stack underflow, INT_MIN / -1) + HotReloadHost move safety
    var good_wasm = _build_wasm_infinite_loop()
    var m_empty = ModManifest("unsigned-mod", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=100)
    assert_equal(sign_flmod_manifest(m_empty, good_wasm, ""), "")
    assert_false(verify_flmod_manifest(m_empty, good_wasm, ""))
    var rejected_empty_key = False
    var vm_empty = ModSandboxVm(m_empty.copy())
    try:
        vm_empty.load_wasm(good_wasm, "")
    except:
        rejected_empty_key = True
    assert_true(rejected_empty_key)
    assert_equal(vm_empty.last_trap, TRAP_SIGNATURE_INVALID)

    # Tampering max_events / max_spawns must invalidate signature
    var m_bound = ModManifest("bound-mod", "1.0.0", MOD_CAP_ALL, fuel_limit=1000, max_events=8, max_spawns=4)
    m_bound.signature_hex = sign_flmod_manifest(m_bound, good_wasm, "r2-secret")
    assert_true(verify_flmod_manifest(m_bound, good_wasm, "r2-secret"))
    var m_tampered_ev = m_bound.copy()
    m_tampered_ev.max_events = 9999
    assert_false(verify_flmod_manifest(m_tampered_ev, good_wasm, "r2-secret"))

    # Malformed Wasm operand stack underflow is rejected at load time (TRAP_INVALID_MODULE)
    var uf_vm = ModSandboxVm(ModManifest("uf", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=1000))
    var uf_rejected = False
    try:
        uf_vm.load_wasm(_build_wasm_stack_underflow(), allow_unsigned=True)
    except:
        uf_rejected = True
    assert_true(uf_rejected)
    assert_equal(uf_vm.last_trap, TRAP_INVALID_MODULE)

    # i32.div_s(INT32_MIN, -1) -> TRAP_INT_OVERFLOW; i32.rem_s(INT32_MIN, -1) == 0; -7 / 2 == -3
    var div_ov_vm = ModSandboxVm(ModManifest("divov", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=1000))
    div_ov_vm.load_wasm(_build_wasm_i32_binop_export(0x6D, -2147483648, -1, 0), allow_unsigned=True)
    assert_equal(div_ov_vm.call_export("run"), TRAP_INT_OVERFLOW)

    var rem_ov_vm = ModSandboxVm(ModManifest("remov", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=1000))
    rem_ov_vm.load_wasm(_build_wasm_i32_binop_export(0x6F, -2147483648, -1, 0), allow_unsigned=True)
    assert_equal(rem_ov_vm.call_export("run"), TRAP_NONE)
    var rem_r = rem_ov_vm.mem_read_i32(0)
    assert_true(rem_r[0])
    assert_equal(rem_r[1], Int32(0))

    var trunc_vm = ModSandboxVm(ModManifest("trunc", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=1000))
    trunc_vm.load_wasm(_build_wasm_i32_binop_export(0x6D, -7, 2, 0), allow_unsigned=True)
    assert_equal(trunc_vm.call_export("run"), TRAP_NONE)
    var trunc_r = trunc_vm.mem_read_i32(0)
    assert_true(trunc_r[0])
    assert_equal(trunc_r[1], Int32(-3))

    # HotReloadHost move + destruction safety after register_in_schedule (no dangling Pointer(to=self))
    var hr_sched = Schedule()
    var hr_world = World()
    var hr_res = Resources()
    var hr_pool = JobPool()
    var hr_cmds = ParallelCommands()
    var hr_slot_id = _r2_register_move_and_destroy_host(hr_sched, hr_world, hr_res, hr_pool, hr_cmds)
    assert_true(hr_slot_id >= 0)
    # host2 is now destroyed (generation bumped); running the schedule again MUST be a safe no-op!
    hr_sched.run_stage(STAGE_UPDATE, hr_world, hr_res, hr_pool, hr_cmds)
    print("  [PASS] (7) Round 2 hardening: WorldCellStreamer remap, SPARSE QueryState, TLS tcache/barrier, Profiler overflow, Wasm/HotReload")


def _v7_test_concmd_echo(args: List[String], cvars_ptr: Pointer[CVarRegistry, MutAnyOrigin]) -> String:
    var out = String("echo:")
    for i in range(len(args)):
        out += " " + args[i]
    return out^


def _hex_to_bytes_test(s: String) -> List[UInt8]:
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b) // 2)
    for i in range(0, len(b), 2):
        var c0 = Int(b[i]); var c1 = Int(b[i + 1])
        var h0 = (c0 - 48) if c0 <= 57 else (c0 - 87)
        var h1 = (c1 - 48) if c1 <= 57 else (c1 - 87)
        out.append(UInt8((h0 << 4) | h1))
    return out^


def _bytes_to_hex_test(d: List[UInt8]) -> String:
    var out = List[UInt8](capacity=len(d) * 2)
    for i in range(len(d)):
        var hi = (d[i] >> 4) & 0xF
        var lo = d[i] & 0xF
        out.append(UInt8(48 + hi) if hi < 10 else UInt8(87 + hi))
        out.append(UInt8(48 + lo) if lo < 10 else UInt8(87 + lo))
    return String(unsafe_from_utf8=out)


def _build_wasm_bad_type_add() -> List[UInt8]:
    """Invalid Wasm32: pushes two i32 values and executes f32.add (0x92)."""
    var w = _wasm_header()
    var sec_t = List[UInt8]()
    _push_uleb(sec_t, 1); sec_t.append(0x60); _push_uleb(sec_t, 0); _push_uleb(sec_t, 0)
    _push_section(w, 1, sec_t)
    var sec_f = List[UInt8]()
    _push_uleb(sec_f, 1); _push_uleb(sec_f, 0)
    _push_section(w, 3, sec_f)
    var sec_e = List[UInt8]()
    _push_uleb(sec_e, 1); _push_str_wasm(sec_e, "bad"); sec_e.append(0x00); _push_uleb(sec_e, 0)
    _push_section(w, 7, sec_e)
    var body = List[UInt8]()
    _push_uleb(body, 0)
    body.append(0x41); body.append(1)
    body.append(0x41); body.append(2)
    body.append(0x92)  # f32.add on i32 operands -> type mismatch!
    body.append(0x1A)
    body.append(0x0B)
    var sec_c = List[UInt8]()
    _push_uleb(sec_c, 1); _push_uleb(sec_c, len(body))
    for i in range(len(body)):
        sec_c.append(body[i])
    _push_section(w, 10, sec_c)
    return w^


def _build_wasm_trunc_nan() -> List[UInt8]:
    """Valid Wasm32 that executes i32.trunc_f32_s(NaN) -> must trap with TRAP_INT_OVERFLOW."""
    var w = _wasm_header()
    var sec_t = List[UInt8]()
    _push_uleb(sec_t, 1); sec_t.append(0x60); _push_uleb(sec_t, 0); _push_uleb(sec_t, 1); sec_t.append(WASM_VAL_I32)
    _push_section(w, 1, sec_t)
    var sec_f = List[UInt8]()
    _push_uleb(sec_f, 1); _push_uleb(sec_f, 0)
    _push_section(w, 3, sec_f)
    var sec_e = List[UInt8]()
    _push_uleb(sec_e, 1); _push_str_wasm(sec_e, "nan_trunc"); sec_e.append(0x00); _push_uleb(sec_e, 0)
    _push_section(w, 7, sec_e)
    var body = List[UInt8]()
    _push_uleb(body, 0)
    body.append(0x43)  # f32.const 0x7FC00000 (qNaN)
    body.append(0x00); body.append(0x00); body.append(0xC0); body.append(0x7F)
    body.append(0xA8)  # i32.trunc_f32_s
    body.append(0x0B)
    var sec_c = List[UInt8]()
    _push_uleb(sec_c, 1); _push_uleb(sec_c, len(body))
    for i in range(len(body)):
        sec_c.append(body[i])
    _push_section(w, 10, sec_c)
    return w^


def test_pillar8_v7_core_cvars_wasm_drain_ed25519_schema_origin() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. (#25) 512-Frame Wasm Mod Soft-Lock Fix: 600 ticks emitting UI/event/log EVERY tick!
    var app = EngineApp(AppConfig(title="v7-drain-test", headless=True, worker_threads=2))
    var hp_tid = app.register_component[ModHealth]()
    var pod_reg_p8 = PodSchemaRegistryResource()
    var hp_schema_p8 = PodComponentSchema("ModHealth", 8)
    hp_schema_p8.component_hash = ModHealth.COMPONENT_ID
    assert_true(hp_schema_p8.add_field(PodFieldDesc("hp", POD_FIELD_F32, 0, 4)))
    assert_true(hp_schema_p8.add_field(PodFieldDesc("bonus", POD_FIELD_INT, 4, 4)))
    pod_reg_p8.schemas.append(hp_schema_p8^)
    app.insert_resource[PodSchemaRegistryResource](pod_reg_p8^)
    var e1 = app.world.spawn_empty()
    _ = app.world.insert[ModHealth](e1, ModHealth(Float32(100.0), Int32(0)))
    var wasm_loop = _build_wasm_ecs_mod(Float32(1.0), "HUD:600")
    var manifest = ModManifest("drain-mod", "1.0.0", MOD_CAP_ALL, fuel_limit=50000, max_memory_pages=4)
    var secret = "v7-drain-secret"
    manifest.signature_hex = sign_flmod_manifest(manifest, wasm_loop, secret)
    var rw_mask = ComponentBitSet().with_bit(hp_tid)
    var exposed: List[Int] = [hp_tid]
    assert_true(
        app.register_sandboxed_mod(
            "drain-mod",
            STAGE_UPDATE,
            manifest^,
            wasm_loop,
            "on_step",
            reads=rw_mask,
            writes=rw_mask,
            exposed_comp_tids=exposed,
            secret_key=secret,
        )
        >= 0
    )
    app.startup()
    for _ in range(600):
        app.step_one_frame(Float32(1.0 / 60.0))
    ref d_entry = app.get_sandboxed_mod_entry("drain-mod").value()[unsafe_offset=0]
    assert_equal(d_entry.last_trap, TRAP_NONE)
    assert_equal(d_entry.steps_executed, 600)
    assert_true(abs(app.world.get_ptr[ModHealth](e1).value()[unsafe_offset=0].hp - Float32(700.0)) < Float32(1e-2))
    var reg_opt = app.resources.get_ptr[ModSandboxRegistryResource]()
    assert_true(Bool(reg_opt))
    assert_true(reg_opt.value()[unsafe_offset=0].total_ui_labels_drained >= 599)
    assert_true(reg_opt.value()[unsafe_offset=0].total_events_drained >= 599)
    assert_true(reg_opt.value()[unsafe_offset=0].total_logs_drained >= 599)
    app.shutdown()

    # 2. (#25) Pure-Mojo RFC 8032 Ed25519 Test Vector #1 + `.flmod` Ed25519 + Full Load-Time Validation
    var rfc_seed_hex = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
    var rfc_pub_hex = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    var rfc_sig_hex = "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    var seed_b = _hex_to_bytes_test(rfc_seed_hex)
    var derived_pub = ed25519_public_key_from_seed(seed_b)
    assert_equal(_bytes_to_hex_test(derived_pub), rfc_pub_hex)
    var empty_msg = List[UInt8]()
    var derived_sig = ed25519_sign(seed_b, empty_msg)
    assert_equal(_bytes_to_hex_test(derived_sig), rfc_sig_hex)
    assert_true(ed25519_verify(derived_pub, empty_msg, derived_sig))
    # Tampered signature must fail
    var bad_sig = derived_sig.copy()
    bad_sig[0] ^= UInt8(0x01)
    assert_false(ed25519_verify(derived_pub, empty_msg, bad_sig))

    var m_ed = ModManifest("ed25519-mod", "1.0.0", MOD_CAP_ALL, fuel_limit=50000, max_memory_pages=4)
    m_ed.signature_hex = sign_flmod_manifest_ed25519(m_ed, wasm_loop, rfc_seed_hex)
    assert_true(verify_flmod_manifest_ed25519(m_ed, wasm_loop, rfc_pub_hex))
    var vm_ed = ModSandboxVm(m_ed.copy())
    vm_ed.load_wasm(wasm_loop, ed25519_public_key_hex=rfc_pub_hex)
    assert_true(vm_ed.wasm_loaded)

    # Load-time type mismatch rejection (i32 + i32 passed to f32.add)
    var bad_type_vm = ModSandboxVm(ModManifest("badty", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=1000))
    var bad_type_rejected = False
    try:
        bad_type_vm.load_wasm(_build_wasm_bad_type_add(), allow_unsigned=True)
    except:
        bad_type_rejected = True
    assert_true(bad_type_rejected)
    assert_equal(bad_type_vm.last_trap, TRAP_INVALID_MODULE)

    # Runtime i32.trunc_f32_s(NaN) traps cleanly with TRAP_INT_OVERFLOW
    var nan_vm = ModSandboxVm(ModManifest("nantrunc", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=1000))
    nan_vm.load_wasm(_build_wasm_trunc_nan(), allow_unsigned=True)
    assert_equal(nan_vm.call_export("nan_trunc"), TRAP_INT_OVERFLOW)

    # 3. (#26) Unified CVarRegistry (ECS Resource) + ConCommand + DevConsole + TweakPanel + GameSettings
    var res = Resources()
    res.insert[CVarRegistry](CVarRegistry())
    ref cv = res.get_ptr_mut[CVarRegistry]().value()[unsafe_offset=0]
    var h_exp = cv.register_float("r.exposure", Float32(1.0), Float32(0.1), Float32(4.0), CVAR_FLAG_RENDERER | CVAR_FLAG_ARCHIVE, "exposure")
    var h_god = cv.register_bool("cheat.god", False, CVAR_FLAG_CHEAT, "god mode")
    var h_ver = cv.register_string("engine.tag", "v7", CVAR_FLAG_READONLY, "build tag")
    var ep0 = cv.dirty_epoch(h_exp)
    assert_true(cv.set_float(h_exp, Float32(99.0)))  # clamped to 4.0!
    assert_true(abs(cv.get_float(h_exp) - Float32(4.0)) < Float32(1e-5))
    assert_true(cv.is_dirty_since(h_exp, ep0))
    assert_false(cv.set_bool(h_god, True))  # cheat blocked while cheats_enabled=False
    cv.cheats_enabled = True
    assert_true(cv.set_bool(h_god, True))
    assert_false(cv.set_string(h_ver, "hacked"))  # readonly rejected
    assert_equal(cv.get_string(h_ver), "v7")

    _ = cv.register_command("echo", "echo args", _v7_test_concmd_echo)
    var dc = DevConsole()
    dc.line = "echo Hello_World/123"
    dc.submit(cv)
    assert_equal(dc.log[len(dc.log) - 1], "echo: Hello_World/123")
    # Cursor editing + history navigation (KEY_UP -> KEY_HOME -> KEY_DELETE -> insert)
    dc.key(KEY_UP, cv)
    assert_equal(dc.line, "echo Hello_World/123")
    dc.key(KEY_HOME, cv)
    dc.key(KEY_RIGHT, cv)
    dc.key(KEY_LEFT, cv)
    dc.key(KEY_END, cv)
    dc.key(KEY_BACKSPACE, cv)
    assert_equal(dc.line, "echo Hello_World/12")
    dc.key(KEY_DOWN, cv)
    assert_equal(dc.line, "")

    # Auto-project RENDERER/DEV CVars into TweakPanel & sync bidirectionally
    var tp = TweakPanel()
    var proj_n = tp.sync_cvars(cv, CVAR_FLAG_RENDERER)
    assert_true(proj_n > 0)
    assert_true(tp.find("r.exposure") >= 0)
    assert_true(abs(tp.get("r.exposure") - Float32(4.0)) < Float32(1e-4))
    assert_true(tp.set("r.exposure", Float32(2.25)))
    _ = tp.sync_cvars(cv, CVAR_FLAG_RENDERER)
    assert_true(abs(cv.get_float(h_exp) - Float32(2.25)) < Float32(1e-4))

    # GameSettings -> CVarRegistry + QUALITY_* scalability presets + apply_window(width/height)
    var gs = GameSettings("v7_test")
    gs.width = 1920
    gs.height = 1080
    gs.vsync = False
    gs.quality = QUALITY_ULTRA
    gs.register_and_sync_cvars(cv)
    assert_equal(cv.get_int(cv.find_handle("video.width")), 1920)
    assert_equal(cv.get_int(cv.find_handle("video.height")), 1080)
    assert_false(cv.get_bool(cv.find_handle("video.vsync")))
    assert_equal(cv.get_int(cv.find_handle("r.shadow_resolution")), 4096)
    var win_res = WindowStateResource()
    gs.apply_window(win_res)
    assert_equal(win_res.width, 1920)
    assert_equal(win_res.height, 1080)
    assert_true(win_res.resized)

    # 4. (#20) Multi-Tag TLS TCache (4 simultaneous live SlabPageAllocators all hit TLS tcache!)
    var s0 = SlabPageAllocator(MEM_FRAME)
    var s1 = SlabPageAllocator(MEM_FRAME)
    var s2 = SlabPageAllocator(MEM_FRAME)
    var s3 = SlabPageAllocator(MEM_FRAME)
    var p0 = s0.alloc(64); _ = s0.free(p0); var p0b = s0.alloc(64); _ = s0.free(p0b)
    var p1 = s1.alloc(64); _ = s1.free(p1); var p1b = s1.alloc(64); _ = s1.free(p1b)
    var p2 = s2.alloc(64); _ = s2.free(p2); var p2b = s2.alloc(64); _ = s2.free(p2b)
    var p3 = s3.alloc(64); _ = s3.free(p3); var p3b = s3.alloc(64); _ = s3.free(p3b)
    assert_true(s0.tcache_hits() >= 1)
    assert_true(s1.tcache_hits() >= 1)
    assert_true(s2.tcache_hits() >= 1)
    assert_true(s3.tcache_hits() >= 1)

    # 5. (#22) WorldOrigin Float64 Rebasing
    var wo = WorldOrigin(0.0, 0.0, 0.0, sector_size=512.0, rebase_threshold=512.0)
    var rw = World()
    var re = rw.spawn_empty()
    _ = rw.insert[LocalTransform](re, LocalTransform(Vec3(600.0, 10.0, 1200.0)))
    var wpos_before = wo.local_to_world(Vec3(600.0, 10.0, 1200.0))
    var rb = wo.maybe_rebase(rw, Vec3(600.0, 10.0, 1200.0))
    assert_true(rb[0])
    assert_equal(wo.rebase_count, 1)
    var re_local = rw.get_ptr[LocalTransform](re).value()[unsafe_offset=0].translation
    var wpos_after = wo.local_to_world(re_local)
    assert_true(abs(wpos_before.x - wpos_after.x) < 1e-3 and abs(wpos_before.z - wpos_after.z) < 1e-3)

    # 6. (#23) TypeTreeSchema + UnknownFieldBag + FlpkStreamWriter Tombstones + (#21) Canonical Hashing
    comptime TAG_HP = schema_tag["hp"]()
    comptime TAG_NEW_FUTURE = schema_tag["future_mana"]()
    var schema = TypeTreeSchema("HeroState", schema_version=2, min_reader_version=1)
    schema.add_field_comptime["hp"](CKPT_TYPE_F32, version_added=1)
    schema.add_field_comptime["future_mana"](CKPT_TYPE_I64, version_added=2)
    var cw = CheckpointV2Writer(schema_version=2)
    cw.write_type_tree(schema)
    cw.write_f32(TAG_HP, Float32(85.5))
    cw.write_i64(TAG_NEW_FUTURE, Int64(420))
    var cr = CheckpointV2Reader(cw.finish())
    var dec_schema = cr.read_type_tree()
    assert_equal(dec_schema.type_name, "HeroState")
    assert_equal(len(dec_schema.fields), 2)
    assert_true(abs(cr.read_f32(TAG_HP) - Float32(85.5)) < Float32(1e-4))
    # Older v1 reader doesn't know TAG_NEW_FUTURE -> captures into UnknownFieldBag and re-emits!
    var ubag = cr.extract_unknown_fields()
    assert_equal(ubag.count(), 1)
    var cw2 = CheckpointV2Writer(schema_version=2)
    cw2.write_f32(TAG_HP, Float32(90.0))
    cw2.write_unknown_bag(ubag)
    var cr2 = CheckpointV2Reader(cw2.finish())
    assert_true(abs(cr2.read_f32(TAG_HP) - Float32(90.0)) < Float32(1e-4))
    assert_equal(cr2.read_i64(TAG_NEW_FUTURE), Int64(420))

    # FlpkStreamWriter + Tombstone shadowing across mounts in AssetServer
    var base_pack = "/tmp/flint_v7_base_" + String(pid) + ".flpk"
    var patch_pack = "/tmp/flint_v7_patch_" + String(pid) + ".flpk"
    var u_keep = AssetUuid.from_path("data/keep.bin")
    var u_del = AssetUuid.from_path("data/deleted.bin")
    var pl_keep: List[UInt8] = [1, 2, 3, 4]
    var pl_del: List[UInt8] = [9, 8, 7, 6]
    var sw_base = FlpkStreamWriter(base_pack)
    assert_true(sw_base.add_chunk(u_keep, "data/keep.bin", 0, ASSET_KIND_RAW, pl_keep))
    assert_true(sw_base.add_chunk(u_del, "data/deleted.bin", 0, ASSET_KIND_RAW, pl_del))
    assert_true(sw_base.finish(sync=False))
    var sw_patch = FlpkStreamWriter(patch_pack)
    assert_true(sw_patch.add_tombstone(u_del, "data/deleted.bin", 0, ASSET_KIND_RAW))
    assert_true(sw_patch.finish(sync=False))

    var asrv = AssetServer()
    assert_true(asrv.mount_flpk(base_pack))
    assert_true(asrv.mount_flpk(patch_pack))
    var h_keep = asrv.load_raw("data/keep.bin")
    assert_true(h_keep.is_valid())
    var h_del = asrv.load_raw("data/deleted.bin")
    assert_false(h_del.is_valid())
    _ = remove_file(base_pack)
    _ = remove_file(patch_pack)

    # Canonical normalize_zero hashing (#21)
    assert_equal(hash_canonical_f32(Float32(-0.0)), hash_canonical_f32(Float32(0.0)))
    assert_equal(hash_canonical_f64(-0.0), hash_canonical_f64(0.0))
    assert_equal(hash_canonical_f32(f32_from_bits(0x7FC01234)), hash_canonical_f32(f32_from_bits(0xFFC09999)))
    assert_equal(hash_canonical_f64(f64_from_bits(0x7FF8000000001234)), hash_canonical_f64(f64_from_bits(0xFFF8000000009999)))
    print("  [PASS] (8) Round 3 v7: 600-frame Wasm drain, RFC 8032 Ed25519, Wasm validator, unified CVarRegistry/Console/TweakPanel/Settings, multi-tag TLS tcache, WorldOrigin, TypeTree/UnknownFieldBag, FlpkStreamWriter tombstones")


# ============================================================================
# Pillar 9: Round 4 v8 Cutover — Unified CVars (Zero Shadow Islands),
#           DVec3/DQuat/DMat4 + det_*_f64, Generic MinHeap & stable_order_into,
#           RSS Counter + ELF .symtab + Flight Recorder, Atomic WorldOrigin Rebase
# ============================================================================

def test_pillar9_v8_cvars_detmath_detsort_crash_origin() raises:
    # 1. (#026) Unified CVarRegistry directly driving FlintDevOverlays, MCP server & GameSettings (audio/input/ui/vsync)
    var cv = CVarRegistry()
    var gs = GameSettings("v8_test")
    gs.vsync = False
    gs.master_volume = Float32(0.75)
    gs.mouse_sensitivity = Float32(1.8)
    gs.invert_y = True
    gs.subtitles = False
    gs.caption_size = 24
    gs.register_and_sync_cvars(cv)
    assert_true(abs(cv.get_float(cv.find_handle("audio.master")) - Float32(0.75)) < Float32(1e-4))
    assert_true(abs(cv.get_float(cv.find_handle("input.mouse_sensitivity")) - Float32(1.8)) < Float32(1e-4))
    assert_true(cv.get_bool(cv.find_handle("input.invert_y")))
    assert_false(cv.get_bool(cv.find_handle("ui.subtitles")))
    assert_equal(cv.get_int(cv.find_handle("ui.caption_size")), 24)

    # Mutate audio/input/ui/vsync via CVarRegistry and pull back into GameSettings + apply_window(vsync)
    assert_true(cv.set_float(cv.find_handle("audio.music"), Float32(0.42)))
    assert_true(cv.set_bool(cv.find_handle("ui.subtitles"), True))
    assert_true(cv.set_bool(cv.find_handle("video.vsync"), True))
    var gs2 = GameSettings("v8_test")
    _ = gs2.pull_from_cvars(cv)
    assert_true(abs(gs2.music_volume - Float32(0.42)) < Float32(1e-4))
    assert_true(gs2.subtitles)
    assert_true(gs2.vsync)
    var win_r = WindowStateResource()
    var vsync_out = False
    _ = gs2.apply_window(win_r, vsync_out)
    assert_true(vsync_out)

    # MCP server routes flint_set_cvar / flint_get_cvar directly through CVarRegistry (zero shadow mmap!)
    var mcp_info = FlintMcpInfo()
    var set_resp = handle_flint_mcp_query(
        "flint_set_cvar",
        '{"name":"r.lod_bias","value":1.5}',
        mcp_info,
        cv,
    )
    assert_true("1.5" in set_resp)
    assert_true(abs(cv.get_float(cv.find_handle("r.lod_bias")) - Float32(1.5)) < Float32(1e-4))
    var get_resp = handle_flint_mcp_query(
        "flint_get_cvar",
        '{"name":"r.lod_bias"}',
        mcp_info,
        cv,
    )
    assert_true("1.5" in get_resp)

    # FlintDevOverlays slider list derived from CVarRegistry metadata (no shadow CVarSliderSpec)
    var ov = FlintDevOverlays()
    ov.bind_cvars(cv)
    var slider_idxs = cv.interactive_slider_indices()
    assert_true(len(slider_idxs) >= 2)
    assert_equal(slider_idxs[0], CVAR_DEBUG_DRAW)
    assert_equal(slider_idxs[1], CVAR_DEBUG_RANGE)

    # 2. (#020) Double-precision DVec3 / DQuat / DMat4 & det_*_f64 transcendentals
    assert_true(abs(det_exp_f64(1.0) - 2.718281828459045) < 1e-12)
    assert_true(abs(det_log_f64(2.718281828459045) - 1.0) < 1e-12)
    assert_true(abs(det_pow_f64(2.0, 10.0) - 1024.0) < 1e-9)
    assert_true(abs(det_asin_f64(0.5) - 0.5235987755982989) < 1e-12)
    assert_true(abs(det_acos_f64(0.5) - 1.0471975511965979) < 1e-12)
    var dq = DQuat.from_axis_angle(DVec3(0.0, 1.0, 0.0), 1.5707963267948966)
    var rot_p = dq.rotate(DVec3(1.0, 0.0, 0.0))
    assert_true(abs(rot_p.x) < 1e-10 and abs(rot_p.z + 1.0) < 1e-10)
    var dm = dtrs(DVec3(100000.0, 2.0, -50000.0), dq, DVec3(2.0, 2.0, 2.0))
    var tp_d = dm.transform_point(DVec3(1.0, 0.0, 0.0))
    assert_true(abs(tp_d.x - 100000.0) < 1e-9 and abs(tp_d.z - (-50002.0)) < 1e-9)

    # 3. (#021) Scratch-reusing stable_order_into + generic MinHeap[UInt32, Int] + IEEE-754 sortable float keys
    var fkeys: List[Float32] = [Float32(3.5), Float32(-0.0), Float32(-10.25), Float32(0.0), Float32(1.25)]
    var order_buf = List[Int]()
    var scratch_buf = List[Int]()
    var encoded_buf = List[UInt32]()
    stable_order_f32_into(fkeys, order_buf, scratch_buf, encoded_buf)
    assert_equal(order_buf[0], 2)  # -10.25
    assert_equal(order_buf[4], 0)  # 3.5
    var fheap = MinHeap[UInt32, Int]()
    for i in range(len(fkeys)):
        fheap.push(f32_to_sortable_u32(fkeys[i]), i)
    var first_pop = fheap.pop()
    assert_equal(first_pop.value, 2)
    assert_true(abs(sortable_u32_to_f32(first_pop.key) - Float32(-10.25)) < Float32(1e-5))
    var ikeys: List[Int] = [40, 10, 40, 20]
    stable_order_into[Int](ikeys, order_buf, scratch_buf)
    assert_equal(order_buf[0], 1)
    assert_equal(order_buf[2], 0)  # stability: index 0 precedes index 2 for equal key 40
    assert_equal(order_buf[3], 2)

    # 4. (#024) Profiler RSS memory counter + Crash ELF .symtab offline symbolizer & 30-frame flight recorder
    assert_true(read_proc_statm_rss_mb() >= Float64(0.0))
    assert_true(sample_memory_rss_mb() >= Float64(0.0))
    assert_true("memory_rss_mb=" in format_memory_rss_counter())
    var pt = ProfileTimeline()
    assert_true(pt.start("", overlay=True, async_flush=False))
    pt.begin_frame(); pt.end_frame()
    pt.begin_frame(); pt.end_frame()
    var fr_dump = format_profiler_flight_recorder(pt, max_frames=30)
    assert_true("flight_recorder_frames=" in fr_dump and "memory_rss_mb=" in fr_dump and "frame=" in fr_dump)
    var syms = List[ElfSymbol]()
    syms.append(ElfSymbol("flint_sim_step", UInt64(0x401000), UInt64(0x120)))
    assert_equal(symbolize_address_elf(syms, UInt64(0x401040)), "flint_sim_step+0x40")
    var empty_elf = List[UInt8]()
    var parsed_empty = parse_elf64_symtab(empty_elf)
    assert_equal(len(parsed_empty), 0)

    # 5. (#022) WorldOrigin.maybe_rebase atomically shifts LocalTransform, GlobalTransform.matrix, PrevGlobalTransform & dirty ticks
    var wo2 = WorldOrigin(0.0, 0.0, 0.0, sector_size=512.0, rebase_threshold=512.0)
    var rw2 = World()
    var e2 = rw2.spawn_empty()
    _ = rw2.insert[LocalTransform](e2, LocalTransform(Vec3(700.0, 5.0, 0.0)))
    var gt = GlobalTransform()
    gt.translation = Vec3(700.0, 5.0, 0.0)
    gt.matrix.values[12] = Float32(700.0); gt.matrix.values[13] = Float32(5.0)
    _ = rw2.insert[GlobalTransform](e2, gt^)
    var pgt = PrevGlobalTransform()
    pgt.value.translation = Vec3(698.0, 5.0, 0.0)
    pgt.value.matrix.values[12] = Float32(698.0); pgt.value.matrix.values[13] = Float32(5.0)
    _ = rw2.insert[PrevGlobalTransform](e2, pgt^)
    var tick_before = rw2.current_tick
    var rb2 = wo2.maybe_rebase(rw2, Vec3(700.0, 5.0, 0.0))
    assert_true(rb2[0])
    assert_true(wo2.last_rebase_tick > tick_before)
    assert_true(abs(rw2.get_ptr[GlobalTransform](e2).value()[unsafe_offset=0].matrix.values[12] - Float32(188.0)) < Float32(1e-3))
    assert_true(abs(rw2.get_ptr[PrevGlobalTransform](e2).value()[unsafe_offset=0].value.matrix.values[12] - Float32(186.0)) < Float32(1e-3))
    print("  [PASS] (9) Round 4 v8: Live CVarRegistry (zero shadow islands), DVec3/DQuat/DMat4 + det_*_f64, generic MinHeap/detsort, RSS/ELF symtab/flight recorder, atomic WorldOrigin rebase")


def _build_wasm_call_indirect_table() -> List[UInt8]:
    """Wasm32 module with Table (section 4), Element (section 9), and `call_indirect` (0x11):
      - func 0: (i32) -> i32  => x + 10
      - func 1: (i32) -> i32  => x * 3
      - table 0: funcref [2..2], elem [0, 1] at offset 0
      - export `dispatch(idx: i32, x: i32) -> i32`: calls table[idx](x) via `call_indirect (type 0) 0`
    """
    var w = _wasm_header()
    # Type 0: (i32) -> i32; Type 1: (i32, i32) -> i32
    var sec_type = List[UInt8]()
    _push_uleb(sec_type, 2)
    for b in [UInt8(0x60), 1, WASM_VAL_I32, 1, WASM_VAL_I32]: sec_type.append(b)
    for b in [UInt8(0x60), 2, WASM_VAL_I32, WASM_VAL_I32, 1, WASM_VAL_I32]: sec_type.append(b)
    _push_section(w, 1, sec_type)

    # Funcs: 0->type0, 1->type0, 2->type1
    var sec_func: List[UInt8] = [3, 0, 0, 1]
    _push_section(w, 3, sec_func)

    # Table section (id=4): 1 table, elem_type=0x70 (funcref), limits has_max=1, min=2, max=2
    var sec_table: List[UInt8] = [1, 0x70, 1, 2, 2]
    _push_section(w, 4, sec_table)

    # Export "dispatch" -> func 2
    var sec_exp = List[UInt8]()
    _push_uleb(sec_exp, 1)
    _push_str_wasm(sec_exp, "dispatch")
    sec_exp.append(0x00)
    _push_uleb(sec_exp, 2)
    _push_section(w, 7, sec_exp)

    # Element section (id=9): 1 active segment for table 0, offset i32.const 0, end, 2 func indices [0, 1]
    var sec_elem: List[UInt8] = [1, 0, 0x41, 0, 0x0B, 2, 0, 1]
    _push_section(w, 9, sec_elem)

    # Code section (id=10): 3 bodies
    var f0: List[UInt8] = [0, 0x20, 0, 0x41, 10, 0x6A, 0x0B]  # local.get 0; i32.const 10; i32.add; end
    var f1: List[UInt8] = [0, 0x20, 0, 0x41, 3, 0x6C, 0x0B]   # local.get 0; i32.const 3; i32.mul; end
    # f2(idx=local0, x=local1): local.get 1; local.get 0; call_indirect type=0 table=0; end
    var f2: List[UInt8] = [0, 0x20, 1, 0x20, 0, 0x11, 0, 0, 0x0B]
    var sec_code = List[UInt8]()
    _push_uleb(sec_code, 3)
    _push_uleb(sec_code, len(f0))
    for b in f0: sec_code.append(b)
    _push_uleb(sec_code, len(f1))
    for b in f1: sec_code.append(b)
    _push_uleb(sec_code, len(f2))
    for b in f2: sec_code.append(b)
    _push_section(w, 10, sec_code)
    return w^


def _build_wasm_despawn_first() -> List[UInt8]:
    """Wasm32 module importing `flint_ecs_entity_handle` and `flint_ecs_despawn`, despawning entity 0."""
    var w = _wasm_header()
    var sec_type = List[UInt8]()
    _push_uleb(sec_type, 2)
    for b in [UInt8(0x60), 0, 0]: sec_type.append(b)                         # type 0: () -> ()
    for b in [UInt8(0x60), 1, WASM_VAL_I32, 1, WASM_VAL_I32]: sec_type.append(b)  # type 1: (i32) -> i32
    _push_section(w, 1, sec_type)

    var sec_imp = List[UInt8]()
    _push_uleb(sec_imp, 2)
    _push_str_wasm(sec_imp, "flint"); _push_str_wasm(sec_imp, "flint_ecs_entity_handle"); sec_imp.append(0x00); _push_uleb(sec_imp, 1)
    _push_str_wasm(sec_imp, "flint"); _push_str_wasm(sec_imp, "flint_ecs_despawn"); sec_imp.append(0x00); _push_uleb(sec_imp, 1)
    _push_section(w, 2, sec_imp)

    var sec_func: List[UInt8] = [1, 0]
    _push_section(w, 3, sec_func)

    var sec_exp = List[UInt8]()
    _push_uleb(sec_exp, 1)
    _push_str_wasm(sec_exp, "despawn0")
    sec_exp.append(0x00)
    _push_uleb(sec_exp, 2)
    _push_section(w, 7, sec_exp)

    # body: i32.const 0; call 0 (entity_handle); call 1 (despawn); drop; end
    var body: List[UInt8] = [0, 0x41, 0, 0x10, 0, 0x10, 1, 0x1A, 0x0B]
    var sec_code = List[UInt8]()
    _push_uleb(sec_code, 1)
    _push_uleb(sec_code, len(body))
    for b in body: sec_code.append(b)
    _push_section(w, 10, sec_code)
    return w^


def _build_wasm_read_f32_at_offset(field_offset: Int) -> List[UInt8]:
    """Wasm32 module that calls `flint_ecs_read_f32(entity_handle(0), 0, field_offset)`."""
    var w = _wasm_header()
    var sec_type = List[UInt8]()
    _push_uleb(sec_type, 3)
    for b in [UInt8(0x60), 0, 0]: sec_type.append(b)
    for b in [UInt8(0x60), 1, WASM_VAL_I32, 1, WASM_VAL_I32]: sec_type.append(b)
    for b in [UInt8(0x60), 3, WASM_VAL_I32, WASM_VAL_I32, WASM_VAL_I32, 1, WASM_VAL_F32]: sec_type.append(b)
    _push_section(w, 1, sec_type)

    var sec_imp = List[UInt8]()
    _push_uleb(sec_imp, 2)
    _push_str_wasm(sec_imp, "flint"); _push_str_wasm(sec_imp, "flint_ecs_entity_handle"); sec_imp.append(0x00); _push_uleb(sec_imp, 1)
    _push_str_wasm(sec_imp, "flint"); _push_str_wasm(sec_imp, "flint_ecs_read_f32"); sec_imp.append(0x00); _push_uleb(sec_imp, 2)
    _push_section(w, 2, sec_imp)

    var sec_func: List[UInt8] = [1, 0]
    _push_section(w, 3, sec_func)

    var sec_exp = List[UInt8]()
    _push_uleb(sec_exp, 1)
    _push_str_wasm(sec_exp, "probe")
    sec_exp.append(0x00)
    _push_uleb(sec_exp, 2)
    _push_section(w, 7, sec_exp)

    var body = List[UInt8]()
    body.append(0)
    body.append(0x41); body.append(0)
    body.append(0x10); body.append(0)  # entity_handle(0)
    body.append(0x41); body.append(0)  # comp_handle = 0
    body.append(0x41); _push_sleb(body, field_offset)
    body.append(0x10); body.append(1)  # read_f32
    body.append(0x1A)                  # drop
    body.append(0x0B)
    var sec_code = List[UInt8]()
    _push_uleb(sec_code, 1)
    _push_uleb(sec_code, len(body))
    for b in body: sec_code.append(b)
    _push_section(w, 10, sec_code)
    return w^


def test_pillar10_v9_cutover_wasm_bridge_querycache_heap_schema_origin() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. (#025) Ed25519 signing wired into EngineApp.register_sandboxed_mod & hot_swap_mod + ModHostBridgePlugin
    var ed_seed = List[UInt8](length=32, fill=UInt8(0))
    for i in range(32):
        ed_seed[i] = UInt8((i * 17 + 5) & 0xFF)
    var ed_pub = ed25519_public_key_from_seed(ed_seed)
    var hex_chars = "0123456789abcdef".as_bytes()
    var ed_seed_hex = String()
    var ed_pub_hex = String()
    for i in range(32):
        var sb = Int(ed_seed[i])
        ed_seed_hex += String(chr(Int(hex_chars[(sb >> 4) & 0xF])))
        ed_seed_hex += String(chr(Int(hex_chars[sb & 0xF])))
        var pb = Int(ed_pub[i])
        ed_pub_hex += String(chr(Int(hex_chars[(pb >> 4) & 0xF])))
        ed_pub_hex += String(chr(Int(hex_chars[pb & 0xF])))

    var m1_wasm = _build_wasm_ecs_mod(Float32(5.0), "V9:ED1")
    var m1_man = ModManifest("v9-ed-mod", "1.0.0", MOD_CAP_ALL, fuel_limit=50000, max_memory_pages=4)
    m1_man.signature_hex = sign_flmod_manifest_ed25519(m1_man, m1_wasm, ed_seed_hex)
    assert_true(verify_flmod_manifest_ed25519(m1_man, m1_wasm, ed_pub_hex))

    var app = EngineApp(AppConfig(title="v9-bridge-test", headless=True, worker_threads=2))
    app.add_plugin(ModHostBridgePlugin())
    var hp_tid = app.register_component[ModHealth]()
    var e1 = app.world.spawn_empty()
    _ = app.world.insert[ModHealth](e1, ModHealth(Float32(20.0), 7))

    # Register POD schema in PodSchemaRegistryResource so VM enforces field-type validation
    var pod_reg = PodSchemaRegistryResource()
    var hp_schema = PodComponentSchema("ModHealth", 8)
    hp_schema.component_hash = ModHealth.COMPONENT_ID
    assert_true(hp_schema.add_field(PodFieldDesc("hp", POD_FIELD_F32, 0, 4)))
    assert_true(hp_schema.add_field(PodFieldDesc("bonus", POD_FIELD_INT, 4, 4)))
    pod_reg.schemas.append(hp_schema^)
    app.insert_resource[PodSchemaRegistryResource](pod_reg^)

    var rw_mask = ComponentBitSet().with_bit(hp_tid)
    var exposed: List[Int] = [hp_tid]
    var sid = app.register_sandboxed_mod(
        "v9-ed-mod",
        STAGE_UPDATE,
        m1_man.copy(),
        m1_wasm,
        "on_step",
        reads=rw_mask,
        writes=rw_mask,
        exposed_comp_tids=exposed,
        ed25519_public_key_hex=ed_pub_hex,
    )
    assert_true(sid >= 0)
    app.startup()
    app.step_one_frame(Float32(1.0 / 60.0))

    assert_true(abs(app.world.get_ptr[ModHealth](e1).value()[unsafe_offset=0].hp - Float32(25.0)) < Float32(1e-4))
    # Verify ModHostBridgePlugin drained UI labels, Events, and logs into native Flint resources!
    var ui_ov_opt = app.resources.get_ptr[ModUiOverlayResource]()
    assert_true(Bool(ui_ov_opt))
    assert_equal(len(ui_ov_opt.value()[unsafe_offset=0].labels), 1)
    assert_equal(ui_ov_opt.value()[unsafe_offset=0].labels[0].text, "V9:ED1")
    var ev_res_opt = app.resources.get_ptr[ModEventsResource]()
    assert_true(Bool(ev_res_opt))
    assert_true(ev_res_opt.value()[unsafe_offset=0].events.total_sent >= 1)
    var st_opt = app.resources.get_ptr[ModHostBridgeStateResource]()
    assert_true(Bool(st_opt))
    assert_true(st_opt.value()[unsafe_offset=0].total_labels_forwarded >= 1)
    assert_true(st_opt.value()[unsafe_offset=0].total_events_forwarded >= 1)
    assert_true(st_opt.value()[unsafe_offset=0].total_logs_forwarded >= 1)

    # Hot-swap with Ed25519 public key!
    var m2_wasm = _build_wasm_ecs_mod(Float32(15.0), "V9:ED2")
    var m2_man = ModManifest("v9-ed-mod", "2.0.0", MOD_CAP_ALL, fuel_limit=50000, max_memory_pages=4)
    m2_man.signature_hex = sign_flmod_manifest_ed25519(m2_man, m2_wasm, ed_seed_hex)
    assert_true(app.hot_swap_mod("v9-ed-mod", m2_man^, m2_wasm, "on_step", ed25519_public_key_hex=ed_pub_hex))
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(abs(app.world.get_ptr[ModHealth](e1).value()[unsafe_offset=0].hp - Float32(40.0)) < Float32(1e-4))
    assert_equal(app.resources.get_ptr[ModUiOverlayResource]().value()[unsafe_offset=0].labels[0].text, "V9:ED2")
    app.shutdown()

    # 2. (#025) Wasm32 Table/Element/call_indirect (0x11) + WASM_HOST_ECS_DESPAWN + PodSchema field-type validation
    var ci_wasm = _build_wasm_call_indirect_table()
    var ci_vm = ModSandboxVm(ModManifest("ci-mod", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=10000))
    ci_vm.load_wasm(ci_wasm, allow_unsigned=True)
    var a0: List[WasmVal] = [WasmVal.i32(0), WasmVal.i32(7)]
    assert_equal(ci_vm.call_export("dispatch", a0), TRAP_NONE)
    assert_equal(Int32(UInt32(ci_vm.last_results[0].bits & UInt64(0xFFFFFFFF))), Int32(17))
    var a1: List[WasmVal] = [WasmVal.i32(1), WasmVal.i32(7)]
    assert_equal(ci_vm.call_export("dispatch", a1), TRAP_NONE)
    assert_equal(Int32(UInt32(ci_vm.last_results[0].bits & UInt64(0xFFFFFFFF))), Int32(21))
    var a_oob: List[WasmVal] = [WasmVal.i32(5), WasmVal.i32(7)]
    assert_equal(ci_vm.call_export("dispatch", a_oob), TRAP_BOUNDS)

    # WASM_HOST_ECS_DESPAWN
    var w_desp = World()
    var hp_tid_d = w_desp.register_component[ModHealth]()
    var ed0 = w_desp.spawn_empty()
    _ = w_desp.insert[ModHealth](ed0, ModHealth(Float32(99.0), 1))
    var desp_wasm = _build_wasm_despawn_first()
    var desp_ro = ModSandboxVm(ModManifest("desp-ro", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=10000))
    desp_ro.load_wasm(desp_wasm, allow_unsigned=True)
    assert_equal(desp_ro.call_export_with_world("despawn0", w_desp, [hp_tid_d]), TRAP_CAPABILITY_DENIED)
    assert_true(w_desp.is_alive(ed0))
    var desp_rw = ModSandboxVm(ModManifest("desp-rw", "1.0.0", MOD_CAP_ECS_READ | MOD_CAP_ECS_WRITE, fuel_limit=10000))
    desp_rw.load_wasm(desp_wasm, allow_unsigned=True)
    assert_equal(desp_rw.call_export_with_world("despawn0", w_desp, [hp_tid_d]), TRAP_NONE)
    assert_false(w_desp.is_alive(ed0))

    # PodSchemaRegistryResource field-type validation: offset 0 is F32 (valid), offset 4 is INT (reading F32 must trap!)
    var w_pod = World()
    var tid_pod = w_pod.register_component[ModHealth]()
    var epod = w_pod.spawn_empty()
    _ = w_pod.insert[ModHealth](epod, ModHealth(Float32(42.0), 123))
    var ps = PodComponentSchema("ModHealth", 8)
    ps.component_hash = ModHealth.COMPONENT_ID
    assert_true(ps.add_field(PodFieldDesc("hp", POD_FIELD_F32, 0, 4)))
    assert_true(ps.add_field(PodFieldDesc("bonus", POD_FIELD_INT, 4, 4)))
    var ok_vm = ModSandboxVm(ModManifest("pod-ok", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=10000))
    ok_vm.pod_schemas.append(ps.copy())
    ok_vm.load_wasm(_build_wasm_read_f32_at_offset(0), allow_unsigned=True)
    assert_equal(ok_vm.call_export_with_world("probe", w_pod, [tid_pod]), TRAP_NONE)
    var bad_vm = ModSandboxVm(ModManifest("pod-bad", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=10000))
    bad_vm.pod_schemas.append(ps.copy())
    bad_vm.load_wasm(_build_wasm_read_f32_at_offset(4), allow_unsigned=True)
    assert_equal(bad_vm.call_export_with_world("probe", w_pod, [tid_pod]), TRAP_BOUNDS)

    # 3. (#019) QueryCache hits on par_for_each1 & snapshot_prev_global_transforms + _smallest_sparse_driver fast path
    var w_qc = World()
    register_transform_components(w_qc)
    var tid_a_qc = w_qc.register_component[CompA]()
    var tid_sp_qc = w_qc.register_component[R2SparseBoost]()
    var qc_pool = JobPool()
    assert_true(memory_install())
    var frame_before_pool = mem_live(MEM_FRAME)
    assert_true(qc_pool.allocate())
    assert_true(mem_live(MEM_FRAME) > frame_before_pool)
    assert_true(qc_pool.start(2))
    for i in range(64):
        var e = w_qc.spawn_empty()
        _ = w_qc.insert[CompA](e, CompA(Float32(i)))
        var gt = GlobalTransform(); gt.translation = Vec3(Float32(i), 0.0, 0.0)
        _ = w_qc.insert[GlobalTransform](e, gt^)
        _ = w_qc.insert[PrevGlobalTransform](e, PrevGlobalTransform())
        if i < 3:
            _ = w_qc.insert[R2SparseBoost](e, R2SparseBoost(Float32(2.0)))
    var hits0 = w_qc.query_cache.hit_count()
    w_qc.par_for_each1[CompA](qc_pool, _r2_par1_kernel, 0)
    w_qc.par_for_each1[CompA](qc_pool, _r2_par1_kernel, 0)
    assert_true(w_qc.query_cache.hit_count() > hits0)
    var hits1 = w_qc.query_cache.hit_count()
    snapshot_prev_global_transforms(w_qc, qc_pool)
    snapshot_prev_global_transforms(w_qc, qc_pool)
    assert_true(w_qc.query_cache.hit_count() > hits1)
    # _smallest_sparse_driver fast path: 64 table entities, only 3 sparse entities
    var qs_sp = QueryState([tid_a_qc, tid_sp_qc])
    _ = qs_sp.sync(w_qc)
    assert_true(qs_sp.sparse_driver_sidx >= 0)
    _ = par_for_each_chunk[_r2_sparse_chunk_kernel](w_qc, qs_sp, qc_pool, 0)
    qc_pool.stop()
    assert_equal(mem_live(MEM_FRAME), frame_before_pool)

    # 4. (#020) Tagged 3-tier FlintHeap (Slab <=256KiB, OffsetAllocator 256KiB..16MiB, MemCharge mmap >16MiB)
    var heap = FlintHeap(default_tag=MEM_ASSETS)
    var a_slab = heap.alloc_tagged(512, MEM_MESH)
    var a_off = heap.alloc_tagged(512 * 1024, MEM_MESH)
    var a_lrg = heap.alloc_tagged(17 * 1024 * 1024, MEM_MESH)
    assert_true(a_slab.ok() and a_slab.tier == FLINT_HEAP_TIER_SLAB)
    assert_true(a_off.ok() and a_off.tier == FLINT_HEAP_TIER_OFFSET)
    assert_true(a_lrg.ok() and a_lrg.tier == FLINT_HEAP_TIER_LARGE)
    assert_equal(heap.tier_of(a_slab.ptr), FLINT_HEAP_TIER_SLAB)
    assert_equal(heap.tier_of(a_off.ptr), FLINT_HEAP_TIER_OFFSET)
    assert_equal(heap.tier_of(a_lrg.ptr), FLINT_HEAP_TIER_LARGE)
    assert_true(heap.live_bytes() >= 17 * 1024 * 1024 + 512 * 1024 + 512)
    assert_true(heap.free_alloc(a_slab))
    assert_true(heap.free_alloc(a_off))
    assert_true(heap.free_alloc(a_lrg))
    assert_equal(heap.live_bytes(), 0)

    # 5. (#023/#030) flint.core.schema TLV + UnknownFieldBag + (version, min_reader_version) headers
    # 5a. World.snapshot_blob / restore_blob preserves unknown TLV fields
    var w_snap = World()
    _ = w_snap.register_component[CompA]()
    var es0 = w_snap.spawn_empty()
    _ = w_snap.insert[CompA](es0, CompA(Float32(3.14)))
    var raw_bw = BlobWriter()
    w_snap.snapshot_blob(raw_bw)
    var future_w = SchemaTlvWriter(schema_version=2)
    future_w.write_bytes(schema_tag["ecs2_blob"](), raw_bw.data)
    future_w.write_string(schema_tag["future_v99_tag"](), "kept-intact")
    var w_rest = World()
    _ = w_rest.register_component[CompA]()
    w_rest.restore_blob(future_w.finish())
    assert_equal(w_rest.preserved_unknown_fields.count(), 1)

    # 5b. Scene.save_flscnb_tlv_bytes / load_flscnb_bytes preserves unknown fields
    var reg_s = ComponentRegistry()
    var sc_src = Scene()
    var sw_e = World()
    var sc_tlv = sc_src.save_flscnb_tlv_bytes(sw_e, reg_s)
    var sc_loaded = Scene()
    var sw_dst = World()
    _ = sc_loaded.load_flscnb_bytes(sw_dst, reg_s, sc_tlv)
    assert_equal(sc_loaded.preserved_unknown_fields.count(), 0)

    # 5c. HotReloadHost TLV checkpoint roundtrip with UnknownFieldBag
    var hrh = HotReloadHost()
    var hr_res = Resources()
    var hr_blob = hrh.save_reload_checkpoint_tlv(w_snap, hr_res)
    var w_hr_dst = World()
    _ = w_hr_dst.register_component[CompA]()
    var hr_unk = hrh.restore_reload_checkpoint_tlv(hr_blob, w_hr_dst, hr_res)
    assert_equal(hr_unk.count(), 0)

    # 5d. flpk_v3 (version, min_reader_version) on Mesh/Texture/BVH8/FAUD/FRIG + manifest.mojo
    var gp = AaaGeometryPool()
    var m_slab_ok = encode_cooked_mesh_slab(gp)
    assert_true(decode_cooked_mesh_slab(m_slab_ok)[0])
    var m_slab_future = encode_cooked_mesh_slab(gp, version=99, min_reader_version=99)
    assert_false(decode_cooked_mesh_slab(m_slab_future)[0])

    var t_mips = List[List[UInt8]]()
    t_mips.append(List[UInt8](length=16, fill=UInt8(0xAA)))
    var t_slab_ok = encode_texture_tail_slab(4, 4, TEX_FMT_BC7_SRGB, 0, t_mips)
    assert_true(decode_texture_tail_slab(t_slab_ok)[0])
    var t_slab_future = encode_texture_tail_slab(4, 4, TEX_FMT_BC7_SRGB, 0, t_mips, version=99, min_reader_version=99)
    assert_false(decode_texture_tail_slab(t_slab_future)[0])

    var bvh_empty = Bvh8MeshCollider()
    var b_slab_ok = encode_bvh8_collider_slab(bvh_empty)
    assert_true(decode_bvh8_collider_slab(b_slab_ok)[0])
    var b_slab_future = encode_bvh8_collider_slab(bvh_empty, version=99, min_reader_version=99)
    assert_false(decode_bvh8_collider_slab(b_slab_future)[0])

    var pcm_s: List[Int16] = [Int16(100), Int16(-100)]
    var a_slab_ok = encode_audio_pcm_slab(1, 48000, pcm_s)
    assert_true(decode_audio_pcm_slab(a_slab_ok)[0])
    var a_slab_future = encode_audio_pcm_slab(1, 48000, pcm_s, version=99, min_reader_version=99)
    assert_false(decode_audio_pcm_slab(a_slab_future)[0])

    var rig_raw = List[UInt8]("RIG!".as_bytes())
    var r_slab_ok = encode_cooked_rig_slab(rig_raw)
    assert_true(decode_cooked_rig_slab(r_slab_ok)[0])
    var r_slab_future = encode_cooked_rig_slab(rig_raw, version=99, min_reader_version=99)
    assert_false(decode_cooked_rig_slab(r_slab_future)[0])

    var man_ok_s = '{"asset":"hero","engine_format":' + String(ENGINE_FORMAT + 1) + ',"min_reader_version":' + String(ENGINE_FORMAT) + '}'
    var man_ok = parse_manifest(List[UInt8](man_ok_s.as_bytes()))
    assert_true(man_ok.valid)
    var man_fut_s = '{"asset":"hero","engine_format":99,"min_reader_version":99}'
    var man_future = parse_manifest(List[UInt8](man_fut_s.as_bytes()))
    assert_false(man_future.valid)

    # 6. (#022) WorldOrigin.maybe_rebase invalidates TransformPropagationCache + WorldCellStreamer origin offsets
    var w_orig = World()
    register_transform_components(w_orig)
    var eo = w_orig.spawn_empty()
    _ = w_orig.insert[LocalTransform](eo, LocalTransform(Vec3(650.0, 2.0, 0.0)))
    _ = w_orig.insert[GlobalTransform](eo, GlobalTransform())
    var tcache = TransformPropagationCache()
    var tpool = JobPool()
    propagate_transforms_parallel_cached(w_orig, tpool, tcache)
    assert_true(tcache.last_propagated_tick > 0)
    var wo = WorldOrigin(0.0, 0.0, 0.0, sector_size=512.0, rebase_threshold=512.0)
    var rb_res = wo.maybe_rebase(w_orig, Vec3(650.0, 2.0, 0.0), tcache)
    assert_true(rb_res[0])
    assert_equal(Int(tcache.last_propagated_tick), 0)

    # WorldCellStreamer save/load with non-zero WorldOrigin offset preserves exact world coordinates!
    var cell_dir = "/tmp/flint_v9_stream_origin_" + String(pid)
    _ = make_dirs(cell_dir)
    var ws_world = World()
    register_transform_components(ws_world)
    var reg_ws = ComponentRegistry()
    reg_ws.register[LocalTransform]()
    reg_ws.register[CellActor]()
    var cell_scene_path = cell_dir + "/c_8_0.flscnb"
    var empty_sc = Scene("c_8_0")
    var empty_w = World()
    assert_true(empty_sc.save_flscnb_file(cell_scene_path, empty_w, reg_ws))
    var assets_ws = AssetServer()
    assets_ws.loose_root = cell_dir
    assets_ws.index_loose_directory()
    var streamer = WorldCellStreamer(cell_size=64.0, radius=0, save_directory=cell_dir)
    streamer.define_cell(WorldCell("c_8_0", 8, 0, "c_8_0.flscnb"))
    # Load cell (8,0) at origin (512.0, 0.0) and adopt an actor at local_x=8.0 -> world_x=520.0
    _ = streamer.update(ws_world, reg_ws, assets_ws, Vec3(8.0, 0.0, 0.0), origin_x=512.0, origin_z=0.0)
    assert_equal(streamer.resident_count(), 1)
    var ea = ws_world.spawn_empty()
    _ = ws_world.insert[LocalTransform](ea, LocalTransform(Vec3(8.0, 3.0, 12.0)))
    _ = ws_world.insert[CellActor](ea, CellActor("beacon"))
    streamer.adopt(ws_world, "c_8_0", ea)
    # Move camera far away to evict & durably save with origin_x=512.0
    _ = streamer.update(ws_world, reg_ws, assets_ws, Vec3(-4000.0, 0.0, 0.0), origin_x=512.0, origin_z=0.0)
    assert_equal(streamer.resident_count(), 0)
    assert_true(streamer.saves >= 1)
    # Reload cell (8,0) at origin (0.0, 0.0) -> local_x MUST equal 520.0!
    _ = streamer.update(ws_world, reg_ws, assets_ws, Vec3(520.0, 0.0, 0.0), origin_x=0.0, origin_z=0.0)
    var re_e = streamer.resolve(ws_world, "c_8_0/beacon")
    assert_true(re_e.valid())
    var re_lt = ws_world.get_ptr[LocalTransform](re_e).value()[unsafe_offset=0]
    assert_true(abs(re_lt.translation.x - Float32(520.0)) < Float32(1e-3))
    _ = remove_file(cell_scene_path)
    _ = remove_file(streamer._save_path(0))
    print("  [PASS] (10) Round 5 v9: Ed25519+ModHostBridgePlugin+call_indirect+despawn+PodSchema, QueryCache+FlintHeap+JobPool MEM_FRAME, flint.core.schema TLV/min_reader, WorldOrigin cache+streamer")


def _build_synthetic_elf64_with_dwarf_line(
    sym_name: String, sym_addr: UInt64, sym_size: UInt64, src_file: String, src_line: Int
) -> List[UInt8]:
    """Builds a minimal valid ELF64 binary with `.symtab`, `.strtab`, `.shstrtab`, and DWARF v4 `.debug_line`."""
    var shstr = List[UInt8]()
    shstr.append(UInt8(0))
    var off_shstr_name = len(shstr)
    for b in String(".shstrtab").as_bytes(): shstr.append(b)
    shstr.append(UInt8(0))
    var off_strtab_name = len(shstr)
    for b in String(".strtab").as_bytes(): shstr.append(b)
    shstr.append(UInt8(0))
    var off_symtab_name = len(shstr)
    for b in String(".symtab").as_bytes(): shstr.append(b)
    shstr.append(UInt8(0))
    var off_dline_name = len(shstr)
    for b in String(".debug_line").as_bytes(): shstr.append(b)
    shstr.append(UInt8(0))

    var strtab = List[UInt8]()
    strtab.append(UInt8(0))
    var off_sym_str = len(strtab)
    for b in sym_name.as_bytes(): strtab.append(b)
    strtab.append(UInt8(0))

    # 2 Elf64_Sym entries (null + sym_name) = 48 bytes
    var symtab = List[UInt8](length=48, fill=UInt8(0))
    var s0 = 24
    symtab[s0] = UInt8(off_sym_str & 0xFF)
    symtab[s0 + 1] = UInt8((off_sym_str >> 8) & 0xFF)
    symtab[s0 + 4] = UInt8(0x12)  # STB_GLOBAL | STT_FUNC
    for i in range(8):
        symtab[s0 + 8 + i] = UInt8((sym_addr >> UInt64(i * 8)) & 0xFF)
        symtab[s0 + 16 + i] = UInt8((sym_size >> UInt64(i * 8)) & 0xFF)

    # Build DWARF v4 .debug_line unit:
    # Header body: min_inst_len(1), max_ops(1), default_is_stmt(1), line_base(-5), line_range(14), opcode_base(13)
    var hdr_body = List[UInt8]()
    hdr_body.append(UInt8(1))   # min_inst_len
    hdr_body.append(UInt8(1))   # max_ops_per_inst
    hdr_body.append(UInt8(1))   # default_is_stmt
    hdr_body.append(UInt8(251)) # line_base = -5 (int8)
    hdr_body.append(UInt8(14))  # line_range = 14
    hdr_body.append(UInt8(13))  # opcode_base = 13
    var std_lens: List[UInt8] = [0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]
    for k in range(len(std_lens)):
        hdr_body.append(std_lens[k])
    # include_directories: empty terminator
    hdr_body.append(UInt8(0))
    # file_names: src_file\0 + dir=0 + mtime=0 + size=0 + terminator 0
    for b in src_file.as_bytes(): hdr_body.append(b)
    hdr_body.append(UInt8(0))
    hdr_body.append(UInt8(0)); hdr_body.append(UInt8(0)); hdr_body.append(UInt8(0))
    hdr_body.append(UInt8(0))

    # Line Number Program:
    # 1. DW_LNE_set_address (sym_addr)
    var prog = List[UInt8]()
    prog.append(UInt8(0)); prog.append(UInt8(9)); prog.append(UInt8(2))
    for i in range(8):
        prog.append(UInt8((sym_addr >> UInt64(i * 8)) & 0xFF))
    # 2. DW_LNS_advance_line (src_line - 1) via unsigned 7-bit SLEB128 (valid for small positive deltas)
    var delta = src_line - 1
    prog.append(UInt8(3))
    var more = True
    var v = delta
    while more:
        var b = v & 0x7F
        v >>= 7
        if (v == 0 and (b & 0x40) == 0) or (v == -1 and (b & 0x40) != 0):
            more = False
        else:
            b |= 0x80
        prog.append(UInt8(b))
    # 3. DW_LNS_copy -> emits row at (sym_addr, src_file, src_line)
    prog.append(UInt8(1))
    # 4. DW_LNS_advance_pc (sym_size) + DW_LNE_end_sequence
    prog.append(UInt8(2))
    var adv = sym_size
    while True:
        var b = UInt8(adv & UInt64(0x7F))
        adv >>= 7
        if adv != 0:
            b |= UInt8(0x80)
        prog.append(b)
        if adv == 0:
            break
    prog.append(UInt8(0)); prog.append(UInt8(1)); prog.append(UInt8(1))

    var dline = List[UInt8]()
    var unit_len = 2 + 4 + len(hdr_body) + len(prog)
    for i in range(4): dline.append(UInt8((unit_len >> (i * 8)) & 0xFF))
    dline.append(UInt8(4)); dline.append(UInt8(0))  # DWARF v4
    var hlen = len(hdr_body)
    for i in range(4): dline.append(UInt8((hlen >> (i * 8)) & 0xFF))
    for b in hdr_body: dline.append(b)
    for b in prog: dline.append(b)

    # Assemble ELF64 file: [64B ehdr][shstr][strtab][symtab][dline][5 * 64B shdrs]
    var off_shstr = 64
    var off_strtab = off_shstr + len(shstr)
    var off_symtab = off_strtab + len(strtab)
    var off_dline = off_symtab + len(symtab)
    var off_shdrs = off_dline + len(dline)
    var total = off_shdrs + 5 * 64
    var elf = List[UInt8](length=total, fill=UInt8(0))
    elf[0] = 0x7F; elf[1] = 0x45; elf[2] = 0x4C; elf[3] = 0x46
    elf[4] = 2; elf[5] = 1; elf[6] = 1
    _write_u64_le_buf(elf, 40, UInt64(off_shdrs))
    elf[58] = 64; elf[59] = 0   # e_shentsize
    elf[60] = 5; elf[61] = 0    # e_shnum
    elf[62] = 1; elf[63] = 0    # e_shstrndx = 1
    for i in range(len(shstr)): elf[off_shstr + i] = shstr[i]
    for i in range(len(strtab)): elf[off_strtab + i] = strtab[i]
    for i in range(len(symtab)): elf[off_symtab + i] = symtab[i]
    for i in range(len(dline)): elf[off_dline + i] = dline[i]

    def _put_shdr(mut buf: List[UInt8], idx: Int, sh_base: Int, name_off: Int, sh_type: Int, f_off: Int, f_sz: Int, link: Int, entsz: Int):
        var b = sh_base + idx * 64
        for k in range(4):
            buf[b + k] = UInt8((name_off >> (k * 8)) & 0xFF)
            buf[b + 4 + k] = UInt8((sh_type >> (k * 8)) & 0xFF)
            buf[b + 40 + k] = UInt8((link >> (k * 8)) & 0xFF)
        _write_u64_le_buf(buf, b + 24, UInt64(f_off))
        _write_u64_le_buf(buf, b + 32, UInt64(f_sz))
        _write_u64_le_buf(buf, b + 56, UInt64(entsz))

    _put_shdr(elf, 1, off_shdrs, off_shstr_name, 3, off_shstr, len(shstr), 0, 0)      # SHT_STRTAB (.shstrtab)
    _put_shdr(elf, 2, off_shdrs, off_strtab_name, 3, off_strtab, len(strtab), 0, 0)   # SHT_STRTAB (.strtab)
    _put_shdr(elf, 3, off_shdrs, off_symtab_name, 2, off_symtab, len(symtab), 2, 24)  # SHT_SYMTAB (.symtab)
    _put_shdr(elf, 4, off_shdrs, off_dline_name, 1, off_dline, len(dline), 0, 0)      # SHT_PROGBITS (.debug_line)
    return elf^


def test_pillar11_v10_parametric_detmath_dwarf_profiler_clock_sandbox() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. Parametric det_*_simd[DType.float64, 4] & [DType.float32, 4] bit-exact with scalar + DetVec3f64 == DVec3
    var v64 = SIMD[DType.float64, 4](0.25, 1.5, -2.25, 1_000_000.0)
    var s64 = det_sin_simd[DType.float64, 4](v64)
    var c64 = det_cos_simd[DType.float64, 4](v64)
    for lane in range(4):
        assert_equal(f64_bits(s64[lane]), f64_bits(det_sin_f64(v64[lane])))
        assert_equal(f64_bits(c64[lane]), f64_bits(det_cos_f64(v64[lane])))
    var ve64 = SIMD[DType.float64, 4](-3.5, 0.0, 1.25, 12.75)
    var e64 = det_exp_simd[DType.float64, 4](ve64)
    for lane in range(4):
        assert_equal(f64_bits(e64[lane]), f64_bits(det_exp_f64(ve64[lane])))
    var vl64 = SIMD[DType.float64, 4](0.125, 1.0, 2.718281828459045, 1024.5)
    var l64 = det_log_simd[DType.float64, 4](vl64)
    for lane in range(4):
        assert_equal(f64_bits(l64[lane]), f64_bits(det_log_f64(vl64[lane])))

    # daffine_inverse & dtransform_normal
    var dm = dtrs(DVec3(1000.0, -50.0, 2500.0), DQuat.identity(), DVec3(2.0, 0.5, 4.0))
    var dm_inv = daffine_inverse(dm)
    var pt = DVec3(12.5, -3.25, 7.75)
    var rt_pt = dm_inv.transform_point(dm.transform_point(pt))
    assert_true(rt_pt.distance_to(pt) < 1e-10)
    var dn = dtransform_normal(dm, DVec3(1.0, 1.0, 0.0).normalized())
    assert_true(abs(dn.length() - 1.0) < 1e-12)
    # Non-uniform scale (2, 0.5, 4) -> inverse transpose scales normal by (0.5, 2.0, 0.25) -> y > x
    assert_true(dn.y > dn.x * 3.5)

    # stable_order_f64_into
    var f64_keys: List[Float64] = [3.5, -0.0, 0.0, -10.25, 3.5, 1.0]
    var ord64 = List[Int]()
    var scr64 = List[Int]()
    var enc64 = List[UInt64]()
    stable_order_f64_into(f64_keys, ord64, scr64, enc64)
    assert_equal(ord64[0], 3)  # -10.25
    assert_equal(ord64[4], 0)  # first 3.5 stays before second 3.5 (stable)
    assert_equal(ord64[5], 4)

    # 2. Pure-Mojo DWARF .debug_line state machine inside symbolize_crash_backtrace
    var dwarf_elf = _build_synthetic_elf64_with_dwarf_line("hero_tick", UInt64(0x401000), UInt64(0x80), "src/hero.mojo", 42)
    var d_rows = parse_elf64_dwarf_line(dwarf_elf)
    assert_true(len(d_rows) >= 2)
    var loc_hit = resolve_dwarf_line(d_rows, UInt64(0x401014))
    assert_true(loc_hit[0] and loc_hit[1] == "src/hero.mojo" and loc_hit[2] == 42)
    var bt_syms = symbolize_crash_backtrace(dwarf_elf, [UInt64(0x401014)])
    assert_equal(len(bt_syms), 1)
    assert_equal(bt_syms[0], "hero_tick+0x14 at src/hero.mojo:42")

    # 3. EngineApp.step_one_frame: 1 Hz RSS_MB + FrameTime_us counters, flight recorder cadence, & NetConfigResource clock pacing
    var prof_path = "/tmp/flint_v10_counters_" + String(pid) + ".json"
    var app_p = EngineApp(
        AppConfig(
            title="v10-telemetry-test",
            headless=True,
            worker_threads=1,
            enable_profiler=True,
            profile_path=prof_path,
        )
    )
    app_p.insert_resource(NetConfigResource())
    app_p.startup()
    # Default 1x scale + 1 frame of 1/60s -> 1 fixed tick
    app_p.step_one_frame(Float32(1.0 / 60.0))
    assert_true(app_p.profiler.counters_ingested >= 2)  # RSS_MB + FrameTime_us on frame 1
    assert_true(app_p._flight_recorder_updates >= 1)
    var ticks_after_1 = app_p.resources.get_ptr[FixedTime]().value()[unsafe_offset=0].tick_count
    assert_equal(ticks_after_1, UInt64(1))
    # Pace clock at 2.0x + step_delta=+1 -> 2 + 1 = 3 fixed ticks on next 1/60s frame!
    ref net_cfg = app_p.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0]
    net_cfg.clock_time_scale = Float32(2.0)
    net_cfg.clock_step_delta = 1
    app_p.step_one_frame(Float32(1.0 / 60.0))
    var ticks_after_2 = app_p.resources.get_ptr[FixedTime]().value()[unsafe_offset=0].tick_count
    assert_equal(ticks_after_2 - ticks_after_1, UInt64(3))
    assert_equal(net_cfg.clock_step_delta, 0)  # consumed cleanly
    app_p.shutdown()
    var trace_bytes = read_bytes(prof_path)
    var trace_txt = String(unsafe_from_utf8=trace_bytes)
    assert_true(trace_txt.find('"ph":"C"').or_else(-1) >= 0)
    assert_true(trace_txt.find("RSS_MB").or_else(-1) >= 0)
    assert_true(trace_txt.find("FrameTime_us").or_else(-1) >= 0)
    _ = remove_file(prof_path)

    # 4. ModSandboxVm.require_pod_schema == True by default (blocks unschematized ECS reads)
    var def_vm = ModSandboxVm(ModManifest("def-pod", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=10000))
    assert_true(def_vm.require_pod_schema)
    var w_un = World()
    var tid_un = w_un.register_component[ModHealth]()
    var e_un = w_un.spawn_empty()
    _ = w_un.insert[ModHealth](e_un, ModHealth(Float32(77.0), 1))
    def_vm.load_wasm(_build_wasm_read_f32_at_offset(0), allow_unsigned=True)
    assert_equal(def_vm.call_export_with_world("probe", w_un, [tid_un]), TRAP_BOUNDS)

    # 5. WorldCellStreamer.unload_all threads origin_x / origin_z when checkpointing!
    var u_dir = "/tmp/flint_v10_unload_origin_" + String(pid)
    _ = make_dirs(u_dir)
    var uw = World()
    register_transform_components(uw)
    var ureg = ComponentRegistry()
    ureg.register[LocalTransform]()
    ureg.register[CellActor]()
    var u_sc_path = u_dir + "/c_4_2.flscnb"
    var u_empty_sc = Scene("c_4_2")
    var u_empty_w = World()
    assert_true(u_empty_sc.save_flscnb_file(u_sc_path, u_empty_w, ureg))
    var u_assets = AssetServer()
    u_assets.loose_root = u_dir
    u_assets.index_loose_directory()
    var u_stream = WorldCellStreamer(cell_size=64.0, radius=0, save_directory=u_dir)
    u_stream.define_cell(WorldCell("c_4_2", 4, 2, "c_4_2.flscnb"))
    _ = u_stream.update(uw, ureg, u_assets, Vec3(10.0, 0.0, 5.0), origin_x=256.0, origin_z=128.0)
    var ue = uw.spawn_empty()
    _ = uw.insert[LocalTransform](ue, LocalTransform(Vec3(10.0, 2.0, 5.0)))
    _ = uw.insert[CellActor](ue, CellActor("tower"))
    u_stream.adopt(uw, "c_4_2", ue)
    u_stream.unload_all(uw, ureg, origin_x=256.0, origin_z=128.0)
    assert_equal(u_stream.resident_count(), 0)
    assert_true(u_stream.saves >= 1)
    # Reload at origin (0, 0) -> world coords (266, 2, 133) preserved!
    _ = u_stream.update(uw, ureg, u_assets, Vec3(266.0, 0.0, 133.0), origin_x=0.0, origin_z=0.0)
    var ue2 = u_stream.resolve(uw, "c_4_2/tower")
    assert_true(ue2.valid())
    var ult2 = uw.get_ptr[LocalTransform](ue2).value()[unsafe_offset=0]
    assert_true(abs(ult2.translation.x - Float32(266.0)) < Float32(1e-3))
    assert_true(abs(ult2.translation.z - Float32(133.0)) < Float32(1e-3))
    _ = remove_file(u_sc_path)
    _ = remove_file(u_stream._save_path(0))
    print("  [PASS] (11) Round 6 v10: parametric detmath F64 SIMD, daffine_inverse/dtransform_normal, stable_order_f64_into, DWARF .debug_line, 1Hz RSS/FrameTime/flight-recorder, NetConfig clock pacing, require_pod_schema=True, unload_all origin")


@fieldwise_init
struct _V11cReflectedSave(Copyable, Movable):
    var level: Int
    var health: Float32
    var timestamp: Float64
    var active: Bool
    var hero_name: String
    var pos: Vec3
    var rot: Quat
    var flags: UInt32


@fieldwise_init
struct _V11cHeapWorkerCtx(Copyable, ImplicitlyCopyable, Movable):
    var heap_ptr: Int
    var ok_ptr: Int


def _v11c_heap_mt_worker(ctx_addr: Int, idx: Int):
    ref c = Pointer[_V11cHeapWorkerCtx, ImmAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref heap = Pointer[FlintHeap, ImmAnyOrigin](unsafe_from_address=c.heap_ptr)[unsafe_offset=0]
    var p1 = heap.alloc(256 + (idx & 7) * 64, MEM_MESH)
    var p2 = heap.alloc(300 * 1024, MEM_MESH)
    var ok = (
        p1 != 0
        and p2 != 0
        and heap.tier_of(p1) == FLINT_HEAP_TIER_SLAB
        and heap.tier_of(p2) == FLINT_HEAP_TIER_OFFSET
    )
    var f1 = heap.free(p1)
    var f2 = heap.free(p2)
    Pointer[Int, MutAnyOrigin](unsafe_from_address=c.ok_ptr)[unsafe_offset=idx] = 1 if (ok and f1 and f2) else 0


def test_pillar12_v11c_ecs_heap_schema_crash_modhost() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. (#019) Cached ECS for_each_cached_chunk, QueryCache re-export & fast query_entities
    var w = World()
    var ta = w.register_component[CompA]()
    var tb = w.register_component[CompB]()
    var tc = w.register_component[CompC]()
    var qc_ref = QueryCache()
    assert_equal(qc_ref.entry_count(), 0)
    for i in range(40):
        var e = w.spawn_empty()
        _ = w.insert[CompA](e, CompA(Float32(i + 1)))
        if i % 2 == 0:
            _ = w.insert[CompB](e, CompB(Float32(10.0)))
        if i % 4 == 0:
            _ = w.insert[CompC](e, CompC(Float32(1.0)))
    var req_ab = List[Int]()
    req_ab.append(ta); req_ab.append(tb)
    var ex_c = ComponentBitSet().with_bit(tc)
    var sum1 = Float64(0.0)
    def _accum_ab(view: ChunkView) {ref}:
        var pa = view.col_ptr_const[CompA](0)
        for r in range(view.len()):
            sum1 += Float64(pa[unsafe_offset=r].v)
    var vis1 = for_each_cached_chunk(w, _accum_ab, req_ab, ex_c)
    assert_equal(vis1, 10)  # even i in [0..39] with i%4 != 0 -> 10 entities
    assert_equal(w.query_cache.miss_count(), 1)
    assert_equal(w.query_cache.hit_count(), 0)
    var vis2 = for_each_cached_chunk(w, _accum_ab, req_ab, ex_c)
    assert_equal(vis2, 10)
    assert_equal(w.query_cache.hit_count(), 1)
    assert_true(sum1 > 100.0)

    # Fast query_entities via comp_to_archetypes inverted index matches exact count
    var with_ab = ComponentBitSet().with_bit(ta).with_bit(tb)
    var qe = w.query_entities(with_ab, ex_c)
    assert_equal(len(qe), 10)
    var qe_all = w.query_entities(with_ab)
    assert_equal(len(qe_all), 20)

    # 2. (#020) Thread-safe single-charged FlintHeap (16B inline header, zero Dict, zero double-charge)
    _ = memory_install()
    var assets_before = mem_live(MEM_ASSETS)
    var mesh_before = mem_live(MEM_MESH)
    var heap = FlintHeap(default_tag=MEM_ASSETS)
    var h_off = heap.alloc_tagged(512 * 1024, MEM_MESH)
    assert_true(h_off.ok() and h_off.tier == FLINT_HEAP_TIER_OFFSET)
    # Single-charged: MEM_ASSETS was NOT charged 64 MiB for medium arena!
    assert_equal(mem_live(MEM_ASSETS), assets_before)
    assert_equal(mem_live(MEM_MESH) - mesh_before, h_off.bytes)
    var h_lrg = heap.alloc_tagged(17 * 1024 * 1024, MEM_MESH)
    assert_true(h_lrg.ok() and h_lrg.tier == FLINT_HEAP_TIER_LARGE)
    assert_equal(mem_live(MEM_MESH) - mesh_before, h_off.bytes + h_lrg.bytes)
    assert_equal(heap.tier_of(h_off.ptr), FLINT_HEAP_TIER_OFFSET)
    assert_equal(heap.tier_of(h_lrg.ptr), FLINT_HEAP_TIER_LARGE)
    assert_true(heap.free_alloc(h_off))
    assert_false(heap.free_alloc(h_off))  # double-free cleanly rejected
    assert_equal(heap.tier_of(h_off.ptr), FLINT_HEAP_TIER_NONE)
    assert_true(heap.free_alloc(h_lrg))
    assert_equal(mem_live(MEM_MESH), mesh_before)
    assert_equal(heap.live_bytes(), 0)

    # Multi-threaded concurrent FlintHeap stress across JobPool
    var hpool = JobPool()
    assert_true(hpool.allocate() and hpool.start(4))
    var n_mt = 16
    var mt_ok = List[Int](length=n_mt, fill=0)
    var mt_ctx = _V11cHeapWorkerCtx(Int(Pointer(to=heap)), Int(mt_ok.unsafe_ptr()))
    run_parallel_ctx(hpool, n_mt, mt_ctx, _v11c_heap_mt_worker)
    hpool.stop()
    for i in range(n_mt):
        assert_equal(mt_ok[i], 1)
    assert_equal(heap.live_bytes(), 0)

    # Profiler wired onto FlintHeap + tls_scratch (no raw malloc/free)
    var prof_p = "/tmp/flint_v11c_prof_" + String(pid) + ".json"
    var pt = ProfileTimeline()
    assert_true(pt.start(prof_p, overlay=True, async_flush=False))
    pt.begin_frame()
    pt.handle.record(ZONE_SIM, profile_ticks(), profile_ticks() + UInt64(100))
    pt.end_frame()
    pt.finish()
    assert_equal(pt._heap.live_bytes(), 0)
    assert_true(len(read_bytes(prof_p)) > 0)
    _ = remove_file(prof_p)

    # 3. (#023) SchemaTlv compile-time reflection (encode_struct_tlv / decode_struct_tlv)
    var tt_refl = reflect_type_tree[_V11cReflectedSave](schema_version=2, min_reader_version=1)
    assert_equal(len(tt_refl.fields), 8)
    var orig_save = _V11cReflectedSave(
        42, Float32(87.5), 123456.75, True, "Alder",
        Vec3(Float32(1.5), Float32(-2.25), Float32(9.0)),
        Quat(Float32(0.0), Float32(0.7071), Float32(0.0), Float32(0.7071)),
        UInt32(0xCAFEBABE),
    )
    var extra_unk = UnknownFieldBag()
    var fut_w = SchemaTlvWriter(2)
    fut_w.write_string(schema_tag["v99_future_field"](), "preserved")
    var unk_bag_src = SchemaTlvReader(fut_w.finish()).extract_unknown_fields()
    var encoded_save = encode_struct_tlv(orig_save, schema_version=2, min_reader_version=1, extra_unknown=unk_bag_src)
    var dec_save = _V11cReflectedSave(0, Float32(0.0), 0.0, False, "", Vec3(), Quat(), UInt32(0))
    var unk_out = UnknownFieldBag()
    var n_dec = decode_struct_tlv(encoded_save, dec_save, unk_out, reader_version=2)
    assert_equal(n_dec, 8)
    assert_equal(dec_save.level, 42)
    assert_true(abs(dec_save.health - Float32(87.5)) < Float32(1e-5))
    assert_true(abs(dec_save.timestamp - 123456.75) < 1e-9)
    assert_true(dec_save.active)
    assert_equal(dec_save.hero_name, "Alder")
    assert_true(abs(dec_save.pos.x - Float32(1.5)) < Float32(1e-5) and abs(dec_save.pos.z - Float32(9.0)) < Float32(1e-5))
    assert_true(abs(dec_save.rot.y - Float32(0.7071)) < Float32(1e-4))
    assert_equal(dec_save.flags, UInt32(0xCAFEBABE))
    assert_equal(unk_out.count(), 1)
    _ = extra_unk

    # 4. (#024) symbolize_crash_log_file with DWARF .debug_line + ELF64 .symtab
    var elf_raw = _build_synthetic_elf64_with_dwarf_line("v11c_crash_fn", UInt64(0x401000), UInt64(0x80), "src/demo.mojo", 123)
    var elf_path = "/tmp/flint_v11c_sym_" + String(pid) + ".elf"
    var log_path = "/tmp/flint_v11c_crash_" + String(pid) + ".txt"
    assert_true(write_file_durable(elf_path, elf_raw, sync=False))
    var crash_txt = String(
        "Flint crash report\nexecutable: " + elf_path + "\nbacktrace:\n  #0 0x401014\n  pc 0x401014\nmaps:\nend\n"
    )
    var crash_raw = List[UInt8](capacity=crash_txt.byte_length())
    for b in crash_txt.as_bytes():
        crash_raw.append(b)
    assert_true(write_file_durable(log_path, crash_raw, sync=False))
    var sym_out = symbolize_crash_log_file(log_path, elf_path)
    assert_true(sym_out.find("v11c_crash_fn+0x14").or_else(-1) >= 0)
    assert_true(sym_out.find("at src/demo.mojo:123").or_else(-1) >= 0)
    _ = remove_file(elf_path)
    _ = remove_file(log_path)

    # 5. (#025) Live ModHostBridgePlugin in add_game_plugins + ModUiOverlayResource emission + ModSandboxVm caps
    var gapp = EngineApp(AppConfig(title="v11c-game", headless=True, worker_threads=0))
    add_game_plugins(gapp, GameRuntimeConfig(title="v11c-game", width=160, height=120, headless=True))
    assert_true(gapp.resources.has[ModUiOverlayResource]())
    ref mov = gapp.resources.get_ptr_mut[ModUiOverlayResource]().value()[unsafe_offset=0]
    mov.labels.append(ModUiLabelCmd("HP: 100", Float32(16.0), Float32(20.0)))
    var emitted = emit_mod_ui_overlay_primitives(gapp.resources)
    assert_true(emitted >= 1)
    assert_true(gapp.resources.get_ptr[RenderPluginStateResource]().value()[unsafe_offset=0].ui_draw_list.count() >= 1)
    assert_true(gapp.resources.get_ptr[GamePresentStateResource]().value()[unsafe_offset=0].mod_ui_primitives_emitted >= 1)

    # Generational host handle slots & per-call fuel/memory caps in ModSandboxVm
    var cap_vm = ModSandboxVm(ModManifest("cap-mod", "1.0.0", MOD_CAP_ECS_READ, fuel_limit=10000, max_memory_pages=4))
    cap_vm.load_wasm(_build_wasm_read_f32_at_offset(0), allow_unsigned=True)
    var w_cap = World()
    var tid_cap = w_cap.register_component[ModHealth]()
    assert_equal(cap_vm.active_host_slot_count(), 0)
    # Per-call fuel cap = 1 traps TRAP_OUT_OF_FUEL even though manifest allows 10000
    assert_equal(cap_vm.call_export_with_world("probe", w_cap, [tid_cap], call_fuel_cap=1), TRAP_OUT_OF_FUEL)
    assert_equal(cap_vm.active_host_slot_count(), 0)  # host slot unbound cleanly after trap!
    # Stale host slot handle rejection
    var hh = cap_vm.bind_host_world(w_cap)
    assert_true(hh > 0 and cap_vm.active_host_slot_count() == 1)
    assert_true(cap_vm.unbind_host_world(hh))
    assert_false(cap_vm.unbind_host_world(hh))
    assert_equal(cap_vm.active_host_slot_count(), 0)

    print("  [PASS] (12) v11-C: for_each_cached_chunk/query_entities, thread-safe single-charged FlintHeap+Profiler, SchemaTlv reflection, symbolize_crash_log_file, live ModHostBridgePlugin+ModUiOverlayResource & ModSandboxVm host slots/caps")


def test_pillar13_v12c_ecs_foreach_flintheap_schema_hotreload_runtime() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. (#019) Zero-alloc typed World.for_each1/2/3 & module-level re-exports + fixed-array QueryCache
    var w = World()
    var ta = w.register_component[CompA]()
    var tb = w.register_component[CompB]()
    var tc = w.register_component[CompC]()
    for i in range(30):
        var e = w.spawn_empty()
        _ = w.insert[CompA](e, CompA(Float32(i + 1)))
        if i % 2 == 0:
            _ = w.insert[CompB](e, CompB(Float32(2.0)))
        if i % 3 == 0:
            _ = w.insert[CompC](e, CompC(Float32(3.0)))

    var sum1 = Float64(0.0)
    def _fe1(e: Entity, pa: Pointer[CompA, MutAnyOrigin]) {ref}:
        pa[unsafe_offset=0].v += Float32(1.0)
        sum1 += Float64(pa[unsafe_offset=0].v)
    var n1 = w.for_each1[CompA](_fe1)
    assert_equal(n1, 30)
    assert_equal(w.query_cache.miss_count(), 1)
    assert_equal(w.query_cache.hit_count(), 0)
    # Second call hits cached fixed-array QueryCache with zero misses added
    var n1_hit = for_each1[CompA](w, _fe1)
    assert_equal(n1_hit, 30)
    assert_equal(w.query_cache.hit_count(), 1)
    assert_true(sum1 > 900.0)

    var sum2 = Float64(0.0)
    def _fe2(e: Entity, pa: Pointer[CompA, MutAnyOrigin], pb: Pointer[CompB, MutAnyOrigin]) {ref}:
        sum2 += Float64(pa[unsafe_offset=0].v * pb[unsafe_offset=0].v)
    var ex_c = ComponentBitSet().with_bit(tc)
    var n2 = w.for_each2[CompA, CompB](_fe2, without_mask=ex_c)
    # Even i in 0..29 (15 ents) excluding i%6==0 (5 ents) => 10 ents
    assert_equal(n2, 10)
    var n2_hit = for_each2[CompA, CompB](w, _fe2, without_mask=ex_c)
    assert_equal(n2_hit, 10)
    assert_true(sum2 > 100.0)

    var sum3 = Float64(0.0)
    def _fe3(
        e: Entity,
        pa: Pointer[CompA, MutAnyOrigin],
        pb: Pointer[CompB, MutAnyOrigin],
        pc: Pointer[CompC, MutAnyOrigin],
    ) {ref}:
        pc[unsafe_offset=0].v += Float32(1.0)
        sum3 += Float64(pa[unsafe_offset=0].v + pb[unsafe_offset=0].v + pc[unsafe_offset=0].v)
    var n3 = w.for_each3[CompA, CompB, CompC](_fe3)
    # i % 6 == 0 in 0..29 => 5 ents
    assert_equal(n3, 5)
    var n3_hit = for_each3[CompA, CompB, CompC](w, _fe3)
    assert_equal(n3_hit, 5)
    assert_true(sum3 > 50.0)
    _ = ta; _ = tb

    # 2. (#020) FlintHeap per-tag Tier-2 accounting + aligned alloc + global_flint_heap live cutover
    var heap = FlintHeap(default_tag=MEM_ASSETS)
    var p_m1 = heap.alloc(384 * 1024, MEM_MESH)
    var p_m2 = heap.alloc(512 * 1024, MEM_MESH)
    var p_a1 = heap.alloc(320 * 1024, MEM_ASSETS)
    assert_true(p_m1 != 0 and p_m2 != 0 and p_a1 != 0)
    assert_equal(heap.tier_of(p_m1), FLINT_HEAP_TIER_OFFSET)
    assert_equal(heap.tier_of(p_a1), FLINT_HEAP_TIER_OFFSET)
    assert_true(heap.tier2_live_bytes(MEM_MESH) >= 896 * 1024)
    assert_true(heap.tier2_live_bytes(MEM_ASSETS) >= 320 * 1024)
    assert_equal(heap.tier2_allocs(MEM_MESH), 2)
    assert_equal(heap.tier2_live_count(MEM_MESH), 2)
    assert_equal(heap.tier2_allocs(MEM_ASSETS), 1)
    assert_equal(heap.tier2_live_count(MEM_ASSETS), 1)
    var peak_mesh = heap.tier2_peak_bytes(MEM_MESH)
    assert_true(peak_mesh >= heap.tier2_live_bytes(MEM_MESH))
    assert_true(heap.free(p_m1))
    assert_equal(heap.tier2_live_count(MEM_MESH), 1)
    assert_equal(heap.tier2_peak_bytes(MEM_MESH), peak_mesh)
    assert_true(heap.free(p_m2))
    assert_true(heap.free(p_a1))
    assert_equal(heap.tier2_live_bytes(MEM_MESH), 0)
    assert_equal(heap.tier2_live_bytes(MEM_ASSETS), 0)
    assert_equal(heap.tier2_live_count(MEM_MESH), 0)

    var p_al = heap.alloc_aligned(1024, 64, MEM_MESH)
    assert_true(p_al != 0 and (p_al & 63) == 0)
    assert_true(heap.free_aligned(p_al))
    assert_equal(heap.live_bytes(), 0)

    # Global FlintHeap singleton + live Resources / WorldCellStreamer cutover
    assert_true(global_flint_heap_addr() != 0)
    var g_al = flint_heap_alloc_aligned(2048, 64, MEM_ASSETS)
    assert_true(g_al != 0 and (g_al & 63) == 0)
    assert_true(flint_heap_free_aligned(g_al))

    # 3. (#023) SchemaRegistry automatic field-level TLV codecs with unknown-field preservation
    var sreg = SchemaRegistry()
    var reg_id = sreg.register[_V11cReflectedSave]("v12c.HeroSave", schema_version=3, min_reader_version=1)
    assert_true(reg_id >= 0 and sreg.has("v12c.HeroSave"))
    var tt_reg = sreg.type_tree("v12c.HeroSave")
    assert_true(Bool(tt_reg))
    assert_equal(len(tt_reg.value().fields), 8)
    var save_in = _V11cReflectedSave(
        99, Float32(64.25), 987654.5, True, "Rowan",
        Vec3(Float32(-3.0), Float32(4.5), Float32(12.0)),
        Quat(Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0)),
        UInt32(0x13579BDF),
    )
    var unk_w = SchemaTlvWriter(3)
    unk_w.write_string(schema_tag["v12c_future_tag"](), "keep_me")
    var unk_src = SchemaTlvReader(unk_w.finish()).extract_unknown_fields()
    var enc_reg = sreg.encode_component("v12c.HeroSave", save_in, extra_unknown=unk_src)
    assert_true(len(enc_reg) > 16)
    var save_out = _V11cReflectedSave(0, Float32(0.0), 0.0, False, "", Vec3(), Quat(), UInt32(0))
    var unk_dst = UnknownFieldBag()
    var dec_cnt = sreg.decode_component("v12c.HeroSave", enc_reg, save_out, unk_dst, reader_version=3)
    assert_equal(dec_cnt, 8)
    assert_equal(save_out.level, 99)
    assert_true(abs(save_out.health - Float32(64.25)) < Float32(1e-5))
    assert_equal(save_out.hero_name, "Rowan")
    assert_equal(save_out.flags, UInt32(0x13579BDF))
    assert_equal(unk_dst.count(), 1)

    # 4. (#025) HotReloadTrustPolicy (canonical trusted_roots + Ed25519 .sig fail-closed) & O(1) ModSandboxVm handles
    var hr_dir = "/tmp/flint_v12c_hr_" + String(pid)
    assert_true(make_dirs(hr_dir))
    var fake_so = hr_dir + "/plugin_v12c.so"
    var fake_sig = fake_so + ".sig"
    var fake_bytes = List[UInt8]()
    for b in String("FAKE_ELF_PAYLOAD_V12C").as_bytes():
        fake_bytes.append(b)
    assert_true(write_file_durable(fake_so, fake_bytes, sync=False))

    var seed_hex = String("125a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a9e")
    var seed = List[UInt8](length=32, fill=UInt8(0x5A))
    seed[0] = UInt8(0x12); seed[31] = UInt8(0x9E)
    var pubkey = ed25519_public_key_from_seed(seed)
    var hex_digits = String("0123456789abcdef")
    var pubkey_hex = String()
    for i in range(len(pubkey)):
        var bv = Int(pubkey[i])
        pubkey_hex += String(hex_digits[byte=(bv >> 4) & 0xF])
        pubkey_hex += String(hex_digits[byte=bv & 0xF])
    assert_true(sign_hot_reload_library(fake_so, seed_hex))
    assert_equal(len(hot_reload_library_sha256(fake_bytes)), 32)

    # Fail-closed when trusted_roots is empty and policy is enabled
    var pol_empty = HotReloadTrustPolicy(enabled=True, require_signature=False)
    assert_false(pol_empty.verify_source_path(fake_so)[0])

    # Fail-closed when file is outside trusted_roots
    var pol_wrong = HotReloadTrustPolicy(enabled=True, require_signature=False)
    pol_wrong.add_trusted_root("/var/empty_nonexistent_flint_root")
    assert_false(pol_wrong.verify_source_path(fake_so)[0])

    # Accepted inside trusted_roots + valid Ed25519 signature over staged `.so` SHA-256
    var pol_ok = HotReloadTrustPolicy(enabled=True, require_signature=True, ed25519_public_key_hex=pubkey_hex)
    pol_ok.add_trusted_root(hr_dir)
    assert_true(pol_ok.verify_source_path(fake_so)[0])
    assert_true(pol_ok.verify_staged_signature(fake_so, fake_so)[0])

    # Fail-closed when staged bytes are tampered (TOCTOU protection)
    var tampered_so = hr_dir + "/plugin_v12c_tampered.so"
    var bad_bytes = fake_bytes.copy()
    bad_bytes[0] = UInt8(0xFF)
    assert_true(write_file_durable(tampered_so, bad_bytes, sync=False))
    assert_false(pol_ok.verify_staged_signature(fake_so, tampered_so)[0])

    # HotReloadHost enforces trust policy fail-closed BEFORE dl_open
    var hr_host = HotReloadHost()
    hr_host.set_trust_policy(pol_wrong)
    var w_hr = World()
    var r_hr = Resources()
    assert_false(hr_host.load_or_reload(fake_so, w_hr, r_hr))
    assert_true(hr_host.last_error.find("trusted_roots").or_else(-1) >= 0)

    # Missing `.sig` rejected fail-closed by HotReloadHost
    _ = remove_file(fake_sig)
    hr_host.set_trust_policy(pol_ok)
    assert_false(hr_host.load_or_reload(fake_so, w_hr, r_hr))
    assert_true(hr_host.last_error.find("signature").or_else(-1) >= 0 or hr_host.last_error.find(".sig").or_else(-1) >= 0)
    _ = remove_file(fake_so)
    _ = remove_file(tampered_so)

    # O(1) persistent entity-handle table in ModSandboxVm (no O(entities) rebuild per call)
    var ps_mh = PodComponentSchema("ModHealth", 8, 4)
    ps_mh.component_hash = ModHealth.COMPONENT_ID
    assert_true(ps_mh.add_field(PodFieldDesc("hp", POD_FIELD_F32, 0, 4)))
    assert_true(ps_mh.add_field(PodFieldDesc("bonus", POD_FIELD_INT, 4, 4)))
    var vm_h = ModSandboxVm(ModManifest("handle-mod", "1.0.0", MOD_CAP_ECS_READ | MOD_CAP_ECS_WRITE, fuel_limit=100000))
    vm_h.pod_schemas.append(ps_mh.copy())
    vm_h.load_wasm(_build_wasm_read_f32_at_offset(0), allow_unsigned=True)
    var w_mod = World()
    var tid_mh = w_mod.register_component[ModHealth]()
    var e1 = w_mod.spawn_empty()
    var e2 = w_mod.spawn_empty()
    _ = w_mod.insert[ModHealth](e1, ModHealth(Float32(50.0), Int32(0)))
    _ = w_mod.insert[ModHealth](e2, ModHealth(Float32(75.0), Int32(0)))
    assert_equal(vm_h.call_export_with_world("probe", w_mod, [tid_mh]), TRAP_NONE)
    assert_equal(vm_h._handle_table_full_scans, 1)
    var h1 = vm_h.lookup_entity_handle(e1)
    var h2 = vm_h.lookup_entity_handle(e2)
    assert_true(h1 > 0 and h2 > 0 and h1 != h2)
    # Second & third calls must NOT re-scan the world O(entities)!
    assert_equal(vm_h.call_export_with_world("probe", w_mod, [tid_mh]), TRAP_NONE)
    assert_equal(vm_h.call_export_with_world("probe", w_mod, [tid_mh]), TRAP_NONE)
    assert_equal(vm_h._handle_table_full_scans, 1)
    assert_equal(vm_h.lookup_entity_handle(e1), h1)
    assert_equal(vm_h.lookup_entity_handle(e2), h2)
    # O(1) unregister + slot recycling on new entity registration
    assert_true(vm_h.unregister_entity_handle(e1))
    assert_equal(vm_h.lookup_entity_handle(e1), Int32(0))
    var e3 = w_mod.spawn_empty()
    var h3 = vm_h.register_entity_handle(e3)
    assert_equal(h3, h1)  # recycled free slot O(1)

    # 5. (#026 R8 regression fix, #024, #032) Frame-1 unconditional apply_audio, HudAccessibilityResource, SafeArea/VKB -> UiContext, ProfileTimeline
    var gapp = EngineApp(AppConfig(title="v12c-rt", headless=True, worker_threads=0))
    var gs = GameSettings("v12c-rt")
    gs.master_volume = Float32(0.42)
    gs.music_volume = Float32(0.25)
    gs.subtitles = True
    gs.caption_size = 27
    gapp.insert_resource[GameSettings](gs^)
    gapp.insert_resource[GameUiContextResource](GameUiContextResource())
    add_game_plugins(gapp, GameRuntimeConfig(title="v12c-rt", width=320, height=240, headless=True))
    assert_true(gapp.resources.has[HudAccessibilityResource]())
    assert_true(gapp.resources.has[AudioServer]())

    # Set SafeAreaInsets + VirtualKeyboardConfig + live HUD accessibility CVars before frame 1
    ref cv = gapp.resources.get_ptr_mut[CVarRegistry]().value()[unsafe_offset=0]
    var h_hc = cv.register_bool("ui.high_contrast", True, CVAR_FLAG_ARCHIVE, "high contrast HUD")
    var h_cb = cv.register_int("ui.colorblind_mode", COLORBLIND_TRITAN, 0, 3, CVAR_FLAG_ARCHIVE, "colorblind filter")
    var h_hs = cv.register_float("ui.hud_scale", Float32(1.25), Float32(0.75), Float32(1.75), CVAR_FLAG_ARCHIVE, "HUD scale")
    var h_ts = cv.register_float("ui.text_scale", Float32(1.5), Float32(0.75), Float32(2.0), CVAR_FLAG_ARCHIVE, "text scale")
    _ = cv.set_bool(h_hc, True)
    _ = cv.set_int(h_cb, COLORBLIND_TRITAN)
    _ = cv.set_float(h_hs, Float32(1.25))
    _ = cv.set_float(h_ts, Float32(1.5))

    ref pst = gapp.resources.get_ptr_mut[GamePresentStateResource]().value()[unsafe_offset=0]
    pst.safe_area_insets = SafeAreaInsets(Float32(44.0), Float32(34.0), Float32(16.0), Float32(16.0))
    var vkb_cfg = VirtualKeyboardConfig()
    vkb_cfg.visible = True
    vkb_cfg.inset_height_px = Float32(120.0)
    pst.virtual_keyboard = vkb_cfg

    # Step frame 1: STAGE_STARTUP starts headless AudioServer, STAGE_PRE_UPDATE runs _run_cvar_runtime_sync
    gapp.step_one_frame(Float32(1.0 / 60.0))
    assert_true(gapp.resources.get_ptr[GamePresentStateResource]().value()[unsafe_offset=0].audio_settings_applied)

    # Verify HudAccessibilityResource live sync
    ref a11y = gapp.resources.get_ptr[HudAccessibilityResource]().value()[unsafe_offset=0].config
    assert_true(a11y.subtitles_enabled)
    assert_true(a11y.high_contrast)
    assert_equal(a11y.colorblind_mode, COLORBLIND_TRITAN)
    assert_true(abs(a11y.hud_scale - Float32(1.25)) < Float32(1e-3))
    assert_equal(a11y.caption_size, 27)
    assert_true(abs(a11y.text_scale - Float32(1.5)) < Float32(1e-3))  # independent ui.text_scale (#099)

    # Verify SafeAreaInsets + VirtualKeyboardConfig forwarded into UiContext (#032)
    ref ui_ctx = gapp.resources.get_ptr_mut[GameUiContextResource]().value()[unsafe_offset=0].ui
    ui_ctx.screen_w = Float32(640.0)
    ui_ctx.screen_h = Float32(480.0)
    assert_true(abs(ui_ctx.safe_area.top - Float32(44.0)) < Float32(1e-3))
    assert_true(ui_ctx.virtual_keyboard.visible)
    assert_true(abs(ui_ctx.virtual_keyboard.inset_height_px - Float32(120.0)) < Float32(1e-3))
    var usable = ui_ctx.effective_usable_rect()
    # usable height = 480 - 44 (top) - 34 (bottom) - (120 - 34) (keyboard above bottom) = 316
    assert_true(abs(usable.h - Float32(316.0)) < Float32(1.0))

    # Also verify direct sync_ui_context_insets helper updates UiContext immediately
    var st_snap = GamePresentStateResource()
    st_snap.safe_area_insets = SafeAreaInsets(Float32(20.0), Float32(10.0), Float32(0.0), Float32(0.0))
    sync_ui_context_insets(st_snap, ui_ctx)
    assert_true(abs(ui_ctx.safe_area.top - Float32(20.0)) < Float32(1e-3))

    # Verify attach_renderer_profile_timeline cleanly handles CPU or Vulkan renderer (#024)
    var attached_pt = attach_renderer_profile_timeline(gapp)
    assert_equal(attached_pt, gapp.resources.get_ptr[GamePresentStateResource]().value()[unsafe_offset=0].profile_timeline_attached)
    gapp.shutdown()

    print("  [PASS] (13) v12-C: zero-alloc ECS for_each1/2/3, FlintHeap Tier-2 tags+aligned+cutover, SchemaRegistry TLV, HotReloadTrustPolicy+Ed25519+O(1) ModSandboxVm handles, Frame-1 audio+HudAccessibility+SafeArea/VKB->UiContext")


def _v13c_test_heap_deinit_tier1_release(phys_baseline: Int) raises:
    var tmp_heap = FlintHeap(default_tag=MEM_ASSETS)
    var a1 = tmp_heap.alloc_tagged(1024, MEM_PHYSICS)
    assert_true(a1.ok() and a1.tier == FLINT_HEAP_TIER_SLAB and a1.tag == MEM_PHYSICS)
    assert_equal(mem_live(MEM_PHYSICS), phys_baseline + a1.bytes)
    assert_equal(tmp_heap.tier1_live_bytes(MEM_PHYSICS), a1.bytes)


def test_pillar14_v13c_tier1_tags_entity_epoch_trust_policy_cvars_cfg_vkb_a11y() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. (#020) Per-tag Tier-1 FlintHeap accounting across ALL 3 tiers (no default_tag leakage!)
    _ = memory_install()
    var assets_before = mem_live(MEM_ASSETS)
    var mesh_before = mem_live(MEM_MESH)
    var phys_before = mem_live(MEM_PHYSICS)

    var heap = FlintHeap(default_tag=MEM_ASSETS)
    var t1_small = heap.alloc_tagged(128, MEM_MESH)
    var t1_med = heap.alloc_tagged(16 * 1024, MEM_MESH)
    var t1_phys = heap.alloc_tagged(4096, MEM_PHYSICS)
    var t2_mesh = heap.alloc_tagged(384 * 1024, MEM_MESH)
    var t3_mesh = heap.alloc_tagged(17 * 1024 * 1024, MEM_MESH)

    assert_true(t1_small.ok() and t1_small.tier == FLINT_HEAP_TIER_SLAB and t1_small.tag == MEM_MESH)
    assert_true(t1_med.ok() and t1_med.tier == FLINT_HEAP_TIER_SLAB and t1_med.tag == MEM_MESH)
    assert_true(t1_phys.ok() and t1_phys.tier == FLINT_HEAP_TIER_SLAB and t1_phys.tag == MEM_PHYSICS)
    assert_true(t2_mesh.ok() and t2_mesh.tier == FLINT_HEAP_TIER_OFFSET and t2_mesh.tag == MEM_MESH)
    assert_true(t3_mesh.ok() and t3_mesh.tier == FLINT_HEAP_TIER_LARGE and t3_mesh.tag == MEM_MESH)

    # default_tag (MEM_ASSETS) must NOT be billed for Tier-1 MEM_MESH / MEM_PHYSICS allocations!
    assert_equal(mem_live(MEM_ASSETS), assets_before)
    var expected_t1_mesh = t1_small.bytes + t1_med.bytes
    var expected_all_mesh = expected_t1_mesh + t2_mesh.bytes + t3_mesh.bytes
    assert_equal(mem_live(MEM_MESH) - mesh_before, expected_all_mesh)
    assert_equal(mem_live(MEM_PHYSICS) - phys_before, t1_phys.bytes)
    assert_equal(heap.tier1_live_bytes(MEM_MESH), expected_t1_mesh)
    assert_equal(heap.tier1_peak_bytes(MEM_MESH), expected_t1_mesh)
    assert_equal(heap.tier1_allocs(MEM_MESH), 2)
    assert_equal(heap.tier1_live_count(MEM_MESH), 2)
    assert_equal(heap.tier1_live_bytes(MEM_PHYSICS), t1_phys.bytes)
    assert_equal(heap.tier1_live_count(MEM_PHYSICS), 1)
    assert_equal(heap.tag_live_bytes(MEM_MESH), expected_all_mesh)

    assert_true(heap.free(t1_small.ptr))
    assert_false(heap.free(t1_small.ptr))  # double-free cleanly rejected
    assert_equal(heap.tier1_live_count(MEM_MESH), 1)
    assert_equal(heap.tier1_live_bytes(MEM_MESH), t1_med.bytes)
    assert_equal(heap.tier1_peak_bytes(MEM_MESH), expected_t1_mesh)
    assert_true(heap.free(t1_med.ptr))
    assert_true(heap.free(t1_phys.ptr))
    assert_true(heap.free(t2_mesh.ptr))
    assert_true(heap.free(t3_mesh.ptr))
    assert_equal(mem_live(MEM_MESH), mesh_before)
    assert_equal(mem_live(MEM_PHYSICS), phys_before)
    assert_equal(mem_live(MEM_ASSETS), assets_before)
    assert_equal(heap.tier1_live_bytes(MEM_MESH), 0)
    assert_equal(heap.tier1_live_count(MEM_MESH), 0)
    assert_equal(heap.tag_live_bytes(MEM_MESH), 0)
    assert_equal(heap.live_bytes(), 0)

    # Verify __deinit__ releases unfreed Tier-1 per-tag charges back to baseline
    _v13c_test_heap_deinit_tier1_release(phys_before)
    assert_equal(mem_live(MEM_PHYSICS), phys_before)

    # 2. (#025) O(1) World.entity_topology_epoch + ModSandboxVm recycled free_indices sync
    var w_topo = World()
    assert_equal(w_topo.entity_topology_epoch, UInt64(0))
    var tid_mh = w_topo.register_component[ModHealth]()
    var e_a = w_topo.spawn_empty()
    assert_equal(w_topo.entity_topology_epoch, UInt64(1))
    var e_b = w_topo.spawn_empty()
    assert_equal(w_topo.entity_topology_epoch, UInt64(2))
    _ = w_topo.insert[ModHealth](e_a, ModHealth(Float32(10.0), Int32(0)))
    _ = w_topo.insert[ModHealth](e_b, ModHealth(Float32(20.0), Int32(0)))

    var ps_mh = PodComponentSchema("ModHealth", 8, 4)
    ps_mh.component_hash = ModHealth.COMPONENT_ID
    assert_true(ps_mh.add_field(PodFieldDesc("hp", POD_FIELD_F32, 0, 4)))
    assert_true(ps_mh.add_field(PodFieldDesc("bonus", POD_FIELD_INT, 4, 4)))
    var vm = ModSandboxVm(ModManifest("v13c-mod", "1.0.0", MOD_CAP_ECS_READ | MOD_CAP_ECS_WRITE, fuel_limit=100000))
    vm.pod_schemas.append(ps_mh.copy())
    vm.load_wasm(_build_wasm_read_f32_at_offset(0), allow_unsigned=True)

    assert_equal(vm.call_export_with_world("probe", w_topo, [tid_mh]), TRAP_NONE)
    assert_equal(vm._handle_table_full_scans, 1)
    var ha = vm.lookup_entity_handle(e_a)
    var hb = vm.lookup_entity_handle(e_b)
    assert_true(ha > 0 and hb > 0 and ha != hb)

    # Steady-state call with unchanged topology -> O(1) zero scan
    assert_equal(vm.call_export_with_world("probe", w_topo, [tid_mh]), TRAP_NONE)
    assert_equal(vm._handle_table_full_scans, 1)

    # Despawn e_a and spawn e_recycled into the SAME slot (len(w_topo.entities) stays 2!)
    var len_before_recycle = len(w_topo.entities)
    assert_true(w_topo.despawn(e_a))
    assert_equal(w_topo.entity_topology_epoch, UInt64(3))
    var e_recycled = w_topo.spawn_empty()
    assert_equal(w_topo.entity_topology_epoch, UInt64(4))
    assert_equal(len(w_topo.entities), len_before_recycle)  # len unchanged!
    assert_equal(e_recycled.index, e_a.index)
    assert_true(e_recycled.generation != e_a.generation)
    _ = w_topo.insert[ModHealth](e_recycled, ModHealth(Float32(99.0), Int32(0)))

    # _sync_entity_handles MUST detect entity_topology_epoch change immediately!
    assert_equal(vm.call_export_with_world("probe", w_topo, [tid_mh]), TRAP_NONE)
    assert_equal(vm.lookup_entity_handle(e_a), Int32(0))          # stale e_a pruned
    assert_true(vm.lookup_entity_handle(e_recycled) > Int32(0))   # recycled slot synced
    assert_equal(vm.lookup_entity_handle(e_b), hb)                # surviving e_b handle preserved!
    var scans_after_recycle = vm._handle_table_full_scans

    # Next call with no topology mutation stays O(1)
    assert_equal(vm.call_export_with_world("probe", w_topo, [tid_mh]), TRAP_NONE)
    assert_equal(vm._handle_table_full_scans, scans_after_recycle)

    # Pure tail-append spawn uses O(delta) fast path (zero full scans)
    var e_tail = w_topo.spawn_empty()
    assert_equal(vm.call_export_with_world("probe", w_topo, [tid_mh]), TRAP_NONE)
    assert_equal(vm._handle_table_full_scans, scans_after_recycle)
    assert_true(vm.lookup_entity_handle(e_tail) > Int32(0))

    # 3. (#025) HotReloadTrustPolicy re-exported from flint.app + workspace_default()
    var ws_dir = "/tmp/flint_v13c_ws_" + String(pid)
    var out_dir = "/tmp/flint_v13c_outside_" + String(pid)
    assert_true(make_dirs(ws_dir))
    assert_true(make_dirs(out_dir))
    var in_so = ws_dir + "/game_v13c.so"
    var out_so = out_dir + "/evil_v13c.so"
    var dummy_so = List[UInt8]()
    for b in String("V13C_SO_BYTES").as_bytes():
        dummy_so.append(b)
    assert_true(write_file_durable(in_so, dummy_so, sync=False))
    assert_true(write_file_durable(out_so, dummy_so, sync=False))

    var ws_pol = HotReloadTrustPolicy.workspace_default(ws_dir, require_sig=False)
    assert_true(ws_pol.is_enforced())
    assert_false(ws_pol.requires_sig_check())
    assert_true(ws_pol.verify_source_path(in_so)[0])
    assert_false(ws_pol.verify_source_path(out_so)[0])

    var ws_pol_sig = HotReloadTrustPolicy.workspace_default(ws_dir, require_sig=True)
    assert_true(ws_pol_sig.requires_sig_check())
    assert_false(ws_pol_sig.verify_staged_signature(in_so, in_so)[0])

    var empty_ws_pol = HotReloadTrustPolicy.workspace_default("", require_sig=False)
    assert_false(empty_ws_pol.verify_source_path(in_so)[0])  # fail-closed on empty root
    _ = remove_file(in_so)
    _ = remove_file(out_so)

    # 4. (#026, #099) Live cvars.cfg startup BEFORE FLINT_CVARS + stale cvars.cfg never clobbers USER_SETTING + HUD a11y & locale forwarded onto UiContext
    var proj_dir = "/tmp/flint_v13c_cfg_" + String(pid)
    assert_true(make_dirs(proj_dir))
    var cfg_path = proj_dir + "/cvars.cfg"
    var cfg_text = String(
        "# Flint archived cvars (CVAR_FLAG_ARCHIVE only; USER_SETTING entries must be ignored!)\n"
        + "mem.budget.mesh = 512\n"
        + "mem.budget.assets = 1024\n"
        + "mem.budget.audio = 256\n"
        + "audio.master = 0.35\n"
        + "ui.language = \"ja\"\n"
    )
    var cfg_bytes = List[UInt8](capacity=cfg_text.byte_length())
    for b in cfg_text.as_bytes():
        cfg_bytes.append(b)
    assert_true(write_file_durable(cfg_path, cfg_bytes, sync=False))

    # Set FLINT_CVARS env override: must win over cvars.cfg and apply user/a11y settings cleanly!
    var env_k = String("FLINT_CVARS")
    var env_v = String(
        "mem.budget.mesh=768,audio.master=0.80,ui.language=fr,video.vsync=false,"
        + "ui.hud_scale=1.5,ui.high_contrast=true,ui.colorblind_mode=3,"
        + "ui.subtitles=false,ui.caption_size=27,ui.text_scale=1.5"
    )
    _ = external_call["setenv", Int32](env_k.as_c_string_span(), env_v.as_c_string_span(), Int32(1))

    var gapp = EngineApp(AppConfig(title="v13c-rt", headless=True, worker_threads=0))
    gapp.insert_resource[GameUiContextResource](GameUiContextResource())
    add_game_plugins(
        gapp,
        GameRuntimeConfig(title="v13c-rt", width=320, height=240, headless=True, project_root=proj_dir),
    )
    _ = external_call["unsetenv", Int32](env_k.as_c_string_span())
    _ = remove_file(cfg_path)

    ref cv = gapp.resources.get_ptr_mut[CVarRegistry]().value()[unsafe_offset=0]
    ref pst = gapp.resources.get_ptr_mut[GamePresentStateResource]().value()[unsafe_offset=0]
    # Only the 3 non-USER_SETTING CVAR_FLAG_ARCHIVE entries loaded from cvars.cfg (#026)!
    assert_equal(pst.cvars_cfg_loaded_count, 3)
    # FLINT_CVARS overrides cvars.cfg cleanly
    assert_true(abs(cv.get_float(cv.find_handle("mem.budget.mesh")) - Float32(768.0)) < Float32(1e-2))
    assert_true(abs(cv.get_float(cv.find_handle("mem.budget.assets")) - Float32(1024.0)) < Float32(1e-2))
    assert_true(abs(cv.get_float(cv.find_handle("mem.budget.audio")) - Float32(256.0)) < Float32(1e-2))
    assert_true(abs(cv.get_float(cv.find_handle("audio.master")) - Float32(0.80)) < Float32(1e-3))
    assert_equal(cv.get_string(cv.find_handle("ui.language")), "fr")
    # Remaining user & a11y values survived intact
    assert_false(pst.vsync)
    assert_true(abs(cv.get_float(cv.find_handle("ui.hud_scale")) - Float32(1.5)) < Float32(1e-3))
    assert_true(cv.get_bool(cv.find_handle("ui.high_contrast")))
    assert_equal(cv.get_int(cv.find_handle("ui.colorblind_mode")), COLORBLIND_TRITAN)
    assert_false(cv.get_bool(cv.find_handle("ui.subtitles")))
    assert_equal(cv.get_int(cv.find_handle("ui.caption_size")), 27)

    # Step frame 1 so _run_cvar_runtime_sync forwards HudAccessibilityResource + applied_ui_language onto UiContext
    gapp.step_one_frame(Float32(1.0 / 60.0))
    ref a11y = gapp.resources.get_ptr[HudAccessibilityResource]().value()[unsafe_offset=0].config
    ref ui_res = gapp.resources.get_ptr_mut[GameUiContextResource]().value()[unsafe_offset=0]
    assert_equal(ui_res.ui.catalog.locale, "fr")
    assert_equal(ui_res.applied_locale, "fr")
    assert_false(ui_res.hud_accessibility.subtitles_enabled)
    assert_true(ui_res.hud_accessibility.high_contrast)
    assert_equal(ui_res.hud_accessibility.colorblind_mode, COLORBLIND_TRITAN)
    assert_equal(ui_res.ui.studio_theme.id, "okabe")
    assert_equal(ui_res.ui.theme.text_primary, a11y.text_primary())
    assert_equal(ui_res.ui.theme.border, a11y.panel_border())
    # text_scale = 1.5 (explicit ui.text_scale), hud_scale = 1.5 => effective_text_scale = 2.25 => ui.theme.font_size = 18 * 2.25 = 40.5
    assert_equal(ui_res.hud_accessibility.caption_size, 27)
    assert_true(abs(ui_res.ui.theme.font_size - Float32(40.5)) < Float32(0.1))
    assert_true(abs(ui_res.ui.theme.row_height - Float32(45.0)) < Float32(0.1))

    # Runtime ui.language change propagates via ui.set_locale(...) on next frame
    _ = cv.set_string(cv.find_handle("ui.language"), "es")
    gapp.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(gapp.resources.get_ptr[GameUiContextResource]().value()[unsafe_offset=0].ui.catalog.locale, "es")

    # Also verify CVarRegistry.load_archive handles nonexistent paths cleanly (no duplicate load_cvars_cfg)
    assert_equal(cv.load_archive("/tmp/nonexistent_v13c_cvars_99999.cfg"), 0)

    # 5. (#032) Bidirectional UiContext <-> WindowStateResource / AndroidWindow virtual keyboard sync
    var aw = AndroidWindow()
    _ = aw.initialize(1080, 2400)
    assert_false(aw.virtual_keyboard_visible())
    ref pst2 = gapp.resources.get_ptr_mut[GamePresentStateResource]().value()[unsafe_offset=0]
    pst2.attach_android_window(aw^)
    ref ui2 = gapp.resources.get_ptr_mut[GameUiContextResource]().value()[unsafe_offset=0].ui
    ref win_res = gapp.resources.get_ptr_mut[WindowStateResource]().value()[unsafe_offset=0]

    # Simulate UiContext text input gaining keyboard focus while AndroidWindow.vkb is still False!
    ui2._focused_text_id = UInt64(101)
    ui2.virtual_keyboard.visible = True
    ui2.virtual_keyboard_visible = True
    ui2.text_caret_rect = RectF(Float32(120.0), Float32(340.0), Float32(2.0), Float32(24.0))

    # Run full frame (runs _run_cvar_runtime_sync AND _pump_android_mobile_present):
    # live focus must push request_vkb_show -> WindowStateResource + AndroidWindow without clobbering!
    gapp.step_one_frame(Float32(1.0 / 60.0))
    assert_true(pst2.request_vkb_show)
    assert_true(win_res.text_input_wanted)
    assert_true(pst2.android_windows[0].virtual_keyboard_visible())
    assert_true(pst2.android_windows[0].vkb.inset_height_px > Float32(500.0))
    assert_true(ui2.virtual_keyboard.visible)
    assert_true(ui2.virtual_keyboard.inset_height_px > Float32(500.0))

    # Release text input focus -> bidirectional sync dismisses VKB on WindowStateResource & AndroidWindow
    ui2._focused_text_id = UInt64(0)
    ui2.ime_active = False
    gapp.step_one_frame(Float32(1.0 / 60.0))
    assert_false(pst2.request_vkb_show)
    assert_false(win_res.text_input_wanted)
    assert_false(pst2.android_windows[0].virtual_keyboard_visible())
    assert_false(ui2.virtual_keyboard.visible)
    assert_true(abs(ui2.virtual_keyboard.inset_height_px) < Float32(1e-3))

    gapp.shutdown()
    _ = remove_file(cfg_path)
    print("  [PASS] (14) v13-C: Per-tag Tier-1 FlintHeap across all 3 tiers, World.entity_topology_epoch + ModSandboxVm recycled slot sync, flint.app.HotReloadTrustPolicy.workspace_default, cvars.cfg before FLINT_CVARS + HUD a11y/locale -> UiContext & bidirectional mobile VKB")


def _put_u16_le(mut buf: List[UInt8], off: Int, val: UInt16):
    buf[off] = UInt8(val & 0xFF)
    buf[off + 1] = UInt8((val >> 8) & 0xFF)


def _put_u32_le(mut buf: List[UInt8], off: Int, val: UInt32):
    buf[off] = UInt8(val & 0xFF)
    buf[off + 1] = UInt8((val >> 8) & 0xFF)
    buf[off + 2] = UInt8((val >> 16) & 0xFF)
    buf[off + 3] = UInt8((val >> 24) & 0xFF)


def _put_u64_le(mut buf: List[UInt8], off: Int, val: UInt64):
    _put_u32_le(buf, off, UInt32(val & 0xFFFFFFFF))
    _put_u32_le(buf, off + 4, UInt32((val >> 32) & 0xFFFFFFFF))


def _put_ascii(mut buf: List[UInt8], off: Int, text: String):
    var b = text.as_bytes()
    for i in range(len(b)):
        buf[off + i] = b[i]


def test_pillar15_v14b_stamps_hoisted_ecs_lockfree_heap_cvar_writeback_mobile() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. (#027) Post-link binary stamp parsers: ELF .note.flint.stamp, Mach-O __DATA,__flint_stamp & LC_NOTE, PE .flntstmp
    var elf_note = pack_elf_note_flint_stamp("795e459 mojo 1.2.0")
    assert_equal(parse_elf_note_flint_stamp(elf_note), "795e459 mojo 1.2.0")

    # Minimal 64-bit Mach-O buffer with LC_SEGMENT_64(__DATA) -> __flint_stamp
    var macho = List[UInt8](length=256, fill=UInt8(0))
    _put_u32_le(macho, 0, UInt32(0xFEEDFACF))  # MH_MAGIC_64
    _put_u32_le(macho, 16, UInt32(1))          # ncmds
    _put_u32_le(macho, 20, UInt32(152))        # sizeofcmds = 72 + 80
    _put_u32_le(macho, 32, UInt32(0x19))       # LC_SEGMENT_64
    _put_u32_le(macho, 36, UInt32(152))        # cmdsize
    _put_ascii(macho, 40, "__DATA")
    _put_u32_le(macho, 32 + 64, UInt32(1))     # nsects
    _put_ascii(macho, 32 + 72, "__flint_stamp")
    _put_u64_le(macho, 32 + 72 + 40, UInt64(19))   # sec size
    _put_u32_le(macho, 32 + 72 + 48, UInt32(200))  # sec file offset
    _put_ascii(macho, 200, "mac1234 mojo 1.2.0")
    assert_equal(parse_macho_flint_stamp(macho), "mac1234 mojo 1.2.0")

    # Minimal 64-bit Mach-O buffer with LC_NOTE("FLINT")
    var macho_note = List[UInt8](length=128, fill=UInt8(0))
    _put_u32_le(macho_note, 0, UInt32(0xFEEDFACF))
    _put_u32_le(macho_note, 16, UInt32(1))
    _put_u32_le(macho_note, 20, UInt32(40))
    _put_u32_le(macho_note, 32, UInt32(0x31))      # LC_NOTE
    _put_u32_le(macho_note, 36, UInt32(40))
    _put_ascii(macho_note, 40, "FLINT")
    _put_u64_le(macho_note, 32 + 24, UInt64(80))   # offset
    _put_u64_le(macho_note, 32 + 32, UInt64(20))   # size
    _put_ascii(macho_note, 80, "note777 mojo 1.2.0")
    assert_equal(parse_macho_flint_stamp(macho_note), "note777 mojo 1.2.0")

    # Minimal PE/COFF buffer with `.flntstmp` section via COFF `/4` long-name string table
    var pe = List[UInt8](length=256, fill=UInt8(0))
    pe[0] = UInt8(77)  # 'M'
    pe[1] = UInt8(90)  # 'Z'
    _put_u32_le(pe, 60, UInt32(64))            # e_lfanew = 64
    pe[64] = UInt8(80)  # 'P'
    pe[65] = UInt8(69)  # 'E'
    _put_u16_le(pe, 64 + 6, UInt16(1))         # NumberOfSections
    _put_u32_le(pe, 64 + 12, UInt32(200))      # PointerToSymbolTable (0 symbols -> string table at 200)
    _put_u32_le(pe, 64 + 16, UInt32(0))        # NumberOfSymbols
    _put_u16_le(pe, 64 + 20, UInt16(0))        # SizeOfOptionalHeader
    # Section header at 64 + 24 = 88
    _put_ascii(pe, 88, "/4")
    _put_u32_le(pe, 88 + 16, UInt32(20))       # SizeOfRawData
    _put_u32_le(pe, 88 + 20, UInt32(160))      # PointerToRawData
    _put_ascii(pe, 160, "win9999 mojo 1.2.0")
    _put_u32_le(pe, 200, UInt32(20))           # COFF string table size
    _put_ascii(pe, 204, ".flntstmp")
    assert_equal(parse_pe_flint_stamp(pe), "win9999 mojo 1.2.0")

    # Runtime build_stamp() and build_commit() work cleanly with zero build_stamp.mojo
    assert_true(build_stamp().byte_length() > 0)
    assert_true(build_commit().byte_length() > 0)

    # 2. (#019) Hoisted dense inner loops in World.for_each1 / for_each2 / for_each3 (+ sparse fallback)
    var w = World()
    _ = w.register_component[CompA]()
    _ = w.register_component[CompB]()
    _ = w.register_component[CompC]()
    _ = w.register_component[R2SparseTag]()
    for i in range(16):
        var e = w.spawn_empty()
        _ = w.insert[CompA](e, CompA(Float32(i)))
        _ = w.insert[CompB](e, CompB(Float32(1.0)))
        _ = w.insert[CompC](e, CompC(Float32(10.0)))
        if (i & 1) == 0:
            _ = w.insert[R2SparseTag](e, R2SparseTag(Int32(i + 1)))

    var sum1 = Float32(0.0)
    def _fe1(_e: Entity, p: Pointer[CompA, MutAnyOrigin]) {ref}:
        sum1 += p[unsafe_offset=0].v
    assert_equal(w.for_each1[CompA](_fe1, read_only=True), 16)
    assert_true(abs(sum1 - Float32(120.0)) < Float32(1e-3))

    def _fe2(_e: Entity, p: Pointer[CompA, MutAnyOrigin], v: Pointer[CompB, MutAnyOrigin]) {ref}:
        p[unsafe_offset=0].v += v[unsafe_offset=0].v
    assert_equal(w.for_each2[CompA, CompB](_fe2), 16)

    var sum3 = Float32(0.0)
    def _fe3(
        _e: Entity,
        p: Pointer[CompA, MutAnyOrigin],
        v: Pointer[CompB, MutAnyOrigin],
        m: Pointer[CompC, MutAnyOrigin],
    ) {ref}:
        sum3 += p[unsafe_offset=0].v + v[unsafe_offset=0].v + m[unsafe_offset=0].v
    assert_equal(w.for_each3[CompA, CompB, CompC](_fe3, read_only=True), 16)
    # sum(i+1 for i in 0..15) = 136, plus 16*(1 + 10) = 176 -> 312
    assert_true(abs(sum3 - Float32(312.0)) < Float32(1e-3))

    # Sparse fallback path in for_each2 still works cleanly
    var sparse_sum = 0
    def _fe_sparse(_e: Entity, p: Pointer[CompA, MutAnyOrigin], st: Pointer[R2SparseTag, MutAnyOrigin]) {ref}:
        _ = p[unsafe_offset=0].v
        sparse_sum += Int(st[unsafe_offset=0].flag)
    assert_equal(w.for_each2[CompA, R2SparseTag](_fe_sparse, read_only=True), 8)
    assert_equal(sparse_sum, 1 + 3 + 5 + 7 + 9 + 11 + 13 + 15)

    # 3. (#020) Lock-free atomic Tier-1 tag & live_bytes accounting in FlintHeap
    var heap = FlintHeap(default_tag=MEM_ASSETS)
    var ptrs = List[Int](capacity=32)
    for _ in range(32):
        var a = heap.alloc_tagged(128, MEM_MESH)
        assert_true(a.ok() and a.tier == FLINT_HEAP_TIER_SLAB)
        ptrs.append(a.ptr)
    assert_equal(heap.tier1_live_count(MEM_MESH), 32)
    assert_equal(heap.tier1_allocs(MEM_MESH), 32)
    assert_equal(heap.slab_allocs(), 32)
    assert_true(heap.tier1_live_bytes(MEM_MESH) >= 32 * 128)
    assert_equal(heap.live_bytes(), heap.tier1_live_bytes(MEM_MESH))
    assert_equal(heap.peak_bytes(), heap.tier1_peak_bytes(MEM_MESH))
    for i in range(len(ptrs)):
        assert_true(heap.free(ptrs[i]))
    assert_equal(heap.tier1_live_count(MEM_MESH), 0)
    assert_equal(heap.tier1_live_bytes(MEM_MESH), 0)
    assert_equal(heap.live_bytes(), 0)

    # 4. (#025) Strict HotReloadTrustPolicy.workspace_default(".") refusal + release_default
    var dot_strict = HotReloadTrustPolicy.workspace_default(".")
    assert_true(dot_strict.is_enforced())
    assert_true(dot_strict.requires_sig_check())
    assert_equal(len(dot_strict.trusted_roots), 0)
    assert_false(dot_strict.verify_source_path("tools/flint.sh")[0])

    var dot_dev = HotReloadTrustPolicy.workspace_default(".", require_sig=False, dev_mode=True)
    assert_equal(len(dot_dev.trusted_roots), 1)
    assert_false(dot_dev.requires_sig_check())

    var rel_pol = HotReloadTrustPolicy.release_default("/tmp")
    assert_true(rel_pol.requires_sig_check())
    assert_equal(len(rel_pol.trusted_roots), 1)

    # 5. (#026) DevConsole `save_cvars` command + GamePresentPlugin archive write-back on change & shutdown
    var cfg_dir = "/tmp/flint_v14b_cvar_wb_" + String(pid)
    assert_true(make_dirs(cfg_dir))
    var con_cfg = cfg_dir + "/console_cvars.cfg"
    var cv_con = CVarRegistry()
    cv_con.register_archive_commands(con_cfg)
    var h_arch = cv_con.register_int("user.v14b_vol", 42, 0, 100, CVAR_FLAG_ARCHIVE, "archived volume")
    _ = cv_con.set_int(h_arch, 77)
    var con = DevConsole()
    con.line = "save_cv"
    con.complete(cv_con)
    assert_equal(con.line, "save_cvars ")
    con.line = "save_cvars " + con_cfg
    con.submit(cv_con)
    assert_true(file_size(con_cfg) > 0)
    var cv_reload = CVarRegistry()
    var h_arch2 = cv_reload.register_int("user.v14b_vol", 42, 0, 100, CVAR_FLAG_ARCHIVE, "archived volume")
    assert_true(cv_reload.load_archive(con_cfg) >= 1)
    assert_equal(cv_reload.get_int(h_arch2), 77)
    _ = remove_file(con_cfg)

    var rt_cfg = cfg_dir + "/cvars.cfg"
    _ = remove_file(rt_cfg)
    var gapp = EngineApp(AppConfig(title="v14b-wb", headless=True, worker_threads=0))
    add_game_plugins(
        gapp,
        GameRuntimeConfig(title="v14b-wb", width=320, height=240, headless=True, project_root=cfg_dir),
    )
    gapp.startup()
    ref gcv = gapp.resources.get_ptr_mut[CVarRegistry]().value()[unsafe_offset=0]
    var h_rt_arch = gcv.register_string("dev.v14b_tag", "init", CVAR_FLAG_ARCHIVE, "archived dev tag")
    _ = gcv.set_string(h_rt_arch, "de")
    # Also mutate a CVAR_FLAG_USER_SETTING entry and verify it is NEVER archived into cvars.cfg (#026)
    _ = gcv.set_string(gcv.find_handle("ui.language"), "de")
    gapp.step_one_frame(Float32(1.0 / 60.0))
    assert_true(gapp.resources.get_ptr[GamePresentStateResource]().value()[unsafe_offset=0].cvars_archive_saves >= 1)
    assert_true(file_size(rt_cfg) > 0)
    assert_true(flush_cvars_archive(gapp.resources, force=True))
    # Mutate again right before shutdown -> STAGE_SHUTDOWN flushes via save_archive!
    _ = gcv.set_string(h_rt_arch, "ko")
    var saves_before_sd = gapp.resources.get_ptr[GamePresentStateResource]().value()[unsafe_offset=0].cvars_archive_saves
    gapp.shutdown()
    assert_true(gapp.resources.get_ptr[GamePresentStateResource]().value()[unsafe_offset=0].cvars_archive_saves > saves_before_sd)
    var cv_check = CVarRegistry()
    var h_rt_arch2 = cv_check.register_string("dev.v14b_tag", "init", CVAR_FLAG_ARCHIVE, "archived dev tag")
    var gs_check = GameSettings()
    gs_check.register_and_sync_cvars(cv_check)
    assert_true(cv_check.load_archive(rt_cfg) >= 1)
    assert_equal(cv_check.get_string(h_rt_arch2), "ko")
    assert_equal(cv_check.get_string(cv_check.find_handle("ui.language")), "en")
    _ = remove_file(rt_cfg)

    # 6. (#032) iOS keyboard frame notification (no 0.34 stub), audio interruption & mobile text commit drain
    ios_bridge_reset()
    var iw = IosWindow()
    _ = iw.initialize(1179, 2556)
    iw.set_virtual_keyboard(True)
    # Zero hardcoded 0.34 * height fabrication before UIKeyboardWillChangeFrameNotification arrives!
    assert_true(abs(iw.vkb.inset_height_px) < Float32(1e-3))
    # Deliver real UIKeyboardWillChangeFrameNotification frame (y=560pt, h=292pt on 852pt @3x screen -> 876px)
    iw.on_keyboard_frame_change(Float32(560.0), Float32(292.0), Float32(852.0))
    assert_true(iw.vkb.visible)
    assert_true(iw.keyboard_inset_from_notification)
    assert_true(abs(iw.vkb.inset_height_px - Float32(876.0)) < Float32(1.0))
    # Deliver AVAudioSessionInterruptionNotification begin -> pause + audio_interrupted, then end -> resume
    iw.on_audio_session_interruption(AV_AUDIO_INTERRUPTION_BEGAN)
    assert_true(iw.audio_interrupted)
    assert_true(iw.paused)
    iw.on_audio_session_interruption(AV_AUDIO_INTERRUPTION_ENDED)
    assert_false(iw.audio_interrupted)
    assert_false(iw.paused)
    assert_equal(iw.audio_interruption_count, 2)

    # Mobile text commit draining from both IosWindow and AndroidWindow into InputState
    iw.inject_text_commit("hi")
    var aw = AndroidWindow()
    _ = aw.initialize(1080, 2400)
    aw.inject_text_commit("!")
    aw.inject_delete_backward(2)
    var st_mob = GamePresentStateResource()
    st_mob.attach_ios_window(iw^)
    st_mob.attach_android_window(aw^)
    var inp = InputState()
    var drained = drain_mobile_text_commits(st_mob, inp)
    assert_equal(drained, 5)  # 2 ("hi") + 1 ("!") + 2 (delete_backward)
    assert_equal(inp.text_input_utf8, "hi!")
    assert_equal(inp.ime_commit, "hi!")
    assert_equal(inp.ime_delete_before, 2)
    assert_true(inp.key_down(259))

    print("  [PASS] (15) v14-B: Post-link ELF/Mach-O/PE stamps, hoisted ECS for_each1/2/3, lock-free Tier-1 FlintHeap, strict HotReloadTrustPolicy + despawn drain, CVar archive write-back (DevConsole + GamePresentPlugin), and iOS/Android mobile loop closure")


# ---------------------------------------------------------------------------
# Pillar 16: v15-B Recursive SchemaRegistry TLV (#023), CVar/A11y/Release Trust
# (#025/#026/#099), Batched TLS FlintHeap (#020), Win32/macOS Parity (#030/#031)
# & Compile-Time Flint Kits (#036)
# ---------------------------------------------------------------------------

struct _V15BLeafMeta(Copyable, Defaultable, Movable):
    var code: Int
    var tag_str: String

    def __init__(out self):
        self.code = 11
        self.tag_str = "leaf-default"

    def __init__(out self, code: Int, tag_str: String):
        self.code = code
        self.tag_str = tag_str


struct _V15BInnerV1(Copyable, Defaultable, Movable):
    var weight: Float32
    var label: String
    var leaf: _V15BLeafMeta

    def __init__(out self):
        self.weight = Float32(1.0)
        self.label = "inner-default"
        self.leaf = _V15BLeafMeta()

    def __init__(out self, weight: Float32, label: String, var leaf: _V15BLeafMeta):
        self.weight = weight
        self.label = label
        self.leaf = leaf^


struct _V15BInnerV2(Copyable, Defaultable, Movable):
    var weight: Float32
    var label: String
    var leaf: _V15BLeafMeta
    var bonus_tier: Int

    def __init__(out self):
        self.weight = Float32(1.0)
        self.label = "inner-default"
        self.leaf = _V15BLeafMeta()
        self.bonus_tier = 7

    def __init__(out self, weight: Float32, label: String, var leaf: _V15BLeafMeta, bonus_tier: Int):
        self.weight = weight
        self.label = label
        self.leaf = leaf^
        self.bonus_tier = bonus_tier


struct _V15BQuestCompV1(Component, Copyable, Defaultable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v15b.schema.quest_evolve")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var quest_id: Int
    var progress: Float32
    var title: String
    var detail: _V15BInnerV1

    def __init__(out self):
        self.quest_id = 0
        self.progress = Float32(0.0)
        self.title = "untitled"
        self.detail = _V15BInnerV1()

    def __init__(out self, quest_id: Int, progress: Float32, title: String, var detail: _V15BInnerV1):
        self.quest_id = quest_id
        self.progress = progress
        self.title = title
        self.detail = detail^


struct _V15BQuestCompV2(Component, Copyable, Defaultable, Movable):
    """Evolved V2 schema sharing `COMPONENT_ID` with `_V15BQuestCompV1` but different `size_of`
    (adds `reward_gold` & `detail.bonus_tier`, drops `progress`)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("v15b.schema.quest_evolve")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var quest_id: Int
    var title: String
    var detail: _V15BInnerV2
    var reward_gold: Int64

    def __init__(out self):
        self.quest_id = 0
        self.title = "untitled"
        self.detail = _V15BInnerV2()
        self.reward_gold = Int64(250)

    def __init__(out self, quest_id: Int, title: String, var detail: _V15BInnerV2, reward_gold: Int64):
        self.quest_id = quest_id
        self.title = title
        self.detail = detail^
        self.reward_gold = reward_gold


struct _V15BSparseBadgeV1(Component, Copyable, Defaultable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v15b.schema.sparse_badge")
    comptime STORAGE_MODE: Int = STORAGE_SPARSE
    var rank: Int
    var badge_name: String

    def __init__(out self):
        self.rank = 1
        self.badge_name = "novice"

    def __init__(out self, rank: Int, badge_name: String):
        self.rank = rank
        self.badge_name = badge_name


struct _V15BSparseBadgeV2(Component, Copyable, Defaultable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("v15b.schema.sparse_badge")
    comptime STORAGE_MODE: Int = STORAGE_SPARSE
    var rank: Int
    var badge_name: String
    var gilded: Bool

    def __init__(out self):
        self.rank = 1
        self.badge_name = "novice"
        self.gilded = True

    def __init__(out self, rank: Int, badge_name: String, gilded: Bool):
        self.rank = rank
        self.badge_name = badge_name
        self.gilded = gilded


struct _V15BUnsafeListStruct(Movable):
    var bad_list: List[Int]

    def __init__(out self):
        self.bad_list = List[Int]()


struct _V15BUnsafeDictStruct(Movable):
    var bad_dict: Dict[String, Int]

    def __init__(out self):
        self.bad_dict = Dict[String, Int]()


struct _V15BUnsafePtrStruct(Copyable, Movable):
    var bad_ptr: Optional[Int]

    def __init__(out self):
        self.bad_ptr = None


struct _V15BKitMarkerResource(Resource, Copyable, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("v15b.test.kit_marker")
    var installed_magic: Int

    def __init__(out self, installed_magic: Int = 0):
        self.installed_magic = installed_magic


struct _V15BTestKitPlugin(EnginePlugin, Copyable, Movable):
    var magic: Int

    def __init__(out self, magic: Int = 777):
        self.magic = magic

    def build(self, mut app: EngineApp):
        app.insert_resource[_V15BKitMarkerResource](_V15BKitMarkerResource(self.magic))


def _v15b_comptime_kit_registrar(mut app: EngineApp) -> Int:
    var added = 0
    if register_kit_plugin(app, "kit-v15b-sample", "V15BTestKitPlugin", _V15BTestKitPlugin(909)):
        added += 1
    return added


def test_pillar16_v15b_recursive_tlv_world_scene_cvar_trust_win32_macos_kits() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. (#023) Compile-time non-POD safety guards + recursive CKPT_TYPE_SUBRECORD TLV
    comptime assert is_tlv_serializable[_V15BQuestCompV1]()
    comptime assert is_tlv_serializable[_V15BQuestCompV2]()
    comptime assert not is_tlv_serializable[_V15BUnsafeListStruct]()
    comptime assert not is_tlv_serializable[_V15BUnsafeDictStruct]()
    comptime assert not is_tlv_serializable[_V15BUnsafePtrStruct]()
    comptime assert not is_tlv_serializable[Pointer[Int, MutAnyOrigin]]()

    var tt_q1 = reflect_type_tree[_V15BQuestCompV1](1, 1)
    var saw_subrecord_field = False
    for i in range(len(tt_q1.fields)):
        if tt_q1.fields[i].name == "detail":
            assert_equal(Int(tt_q1.fields[i].type_id), Int(CKPT_TYPE_SUBRECORD))
            saw_subrecord_field = True
    assert_true(saw_subrecord_field)

    # Direct recursive encode/decode + nested forward/backward schema evolution
    var q1_val = _V15BQuestCompV1(
        42,
        Float32(0.75),
        "Alder Pass",
        _V15BInnerV1(Float32(3.5), "lantern", _V15BLeafMeta(99, "amber")),
    )
    var q1_bytes = encode_struct_tlv(q1_val, schema_version=1, min_reader_version=1)
    var q2_from_q1 = _V15BQuestCompV2()
    var q_unk = UnknownFieldBag()
    var q_dec = decode_struct_tlv(q1_bytes, q2_from_q1, q_unk, reader_version=2)
    assert_equal(q_dec, 3)  # quest_id, title, detail
    assert_equal(q2_from_q1.quest_id, 42)
    assert_equal(q2_from_q1.title, "Alder Pass")
    assert_true(abs(q2_from_q1.detail.weight - Float32(3.5)) < Float32(1e-5))
    assert_equal(q2_from_q1.detail.label, "lantern")
    assert_equal(q2_from_q1.detail.leaf.code, 99)
    assert_equal(q2_from_q1.detail.leaf.tag_str, "amber")
    assert_equal(q2_from_q1.detail.bonus_tier, 7)      # defaulted on V1 -> V2!
    assert_equal(q2_from_q1.reward_gold, Int64(250))   # defaulted on V1 -> V2!
    assert_equal(q_unk.count(), 1)                     # removed V1 `progress` preserved!

    # 2. (#023) World.snapshot_blob / restore_blob with mode_tag == 3 (table + sparse) + V1 <-> V2 evolution
    var w_v1 = World()
    _ = w_v1.register_schema[_V15BQuestCompV1]("QuestComp", schema_version=1, min_reader_version=1)
    _ = w_v1.register_schema[_V15BSparseBadgeV1]("SparseBadge", schema_version=1, min_reader_version=1)
    var e1 = w_v1.spawn_empty()
    _ = w_v1.insert[_V15BQuestCompV1](
        e1,
        _V15BQuestCompV1(
            101,
            Float32(0.5),
            "Watchtower",
            _V15BInnerV1(Float32(2.25), "brass", _V15BLeafMeta(55, "sigil")),
        ),
    )
    _ = w_v1.insert[_V15BSparseBadgeV1](e1, _V15BSparseBadgeV1(4, "scout"))
    var snap_v1 = w_v1.snapshot_blob()

    # Forward evolution: V1 snapshot -> V2 World (different component byte sizes!)
    var w_v2 = World()
    _ = w_v2.register_schema[_V15BQuestCompV2]("QuestComp", schema_version=2, min_reader_version=1)
    _ = w_v2.register_schema[_V15BSparseBadgeV2]("SparseBadge", schema_version=2, min_reader_version=1)
    w_v2.restore_blob(snap_v1)
    assert_equal(w_v2.live_entities, 1)
    var q2_ptr = w_v2.get_ptr[_V15BQuestCompV2](e1)
    assert_true(Bool(q2_ptr))
    assert_equal(q2_ptr.value()[unsafe_offset=0].quest_id, 101)
    assert_equal(q2_ptr.value()[unsafe_offset=0].title, "Watchtower")
    assert_equal(q2_ptr.value()[unsafe_offset=0].detail.label, "brass")
    assert_equal(q2_ptr.value()[unsafe_offset=0].detail.leaf.code, 55)
    assert_equal(q2_ptr.value()[unsafe_offset=0].detail.leaf.tag_str, "sigil")
    assert_equal(q2_ptr.value()[unsafe_offset=0].detail.bonus_tier, 7)
    assert_equal(q2_ptr.value()[unsafe_offset=0].reward_gold, Int64(250))
    var b2_ptr = w_v2.get_ptr[_V15BSparseBadgeV2](e1)
    assert_true(Bool(b2_ptr))
    assert_equal(b2_ptr.value()[unsafe_offset=0].rank, 4)
    assert_equal(b2_ptr.value()[unsafe_offset=0].badge_name, "scout")
    assert_true(b2_ptr.value()[unsafe_offset=0].gilded)

    # Backward evolution: V2 snapshot -> V1 World
    w_v2.get_ptr_mut[_V15BQuestCompV2](e1).value()[unsafe_offset=0].title = "Watchtower-V2"
    w_v2.get_ptr_mut[_V15BQuestCompV2](e1).value()[unsafe_offset=0].reward_gold = Int64(999)
    var snap_v2 = w_v2.snapshot_blob()
    var w_back_v1 = World()
    _ = w_back_v1.register_schema[_V15BQuestCompV1]("QuestComp", schema_version=1, min_reader_version=1)
    _ = w_back_v1.register_schema[_V15BSparseBadgeV1]("SparseBadge", schema_version=1, min_reader_version=1)
    w_back_v1.restore_blob(snap_v2)
    var q1_back = w_back_v1.get_ptr[_V15BQuestCompV1](e1)
    assert_true(Bool(q1_back))
    assert_equal(q1_back.value()[unsafe_offset=0].quest_id, 101)
    assert_equal(q1_back.value()[unsafe_offset=0].title, "Watchtower-V2")
    assert_equal(q1_back.value()[unsafe_offset=0].detail.leaf.tag_str, "sigil")
    # v16-B (#023): V1 `progress=0.5` survived V1 -> V2 -> V1 round-trip losslessly via World.component_unknown_fields!
    assert_true(abs(q1_back.value()[unsafe_offset=0].progress - Float32(0.5)) < Float32(1e-5))

    # 3. (#023) Scene.save_flscnb_tlv_bytes / load_flscnb_bytes with SchemaRegistry TLV columns + V1->V2 evolution
    var sc_reg = ComponentRegistry.with_builtins()
    var sc_save = Scene("v15b-tlv-scene")
    var packed_sc = sc_save.save_flscnb_tlv_bytes(w_v1, sc_reg)
    var w_sc_v2 = World()
    _ = w_sc_v2.register_schema[_V15BQuestCompV2]("QuestComp", schema_version=2, min_reader_version=1)
    _ = w_sc_v2.register_schema[_V15BSparseBadgeV2]("SparseBadge", schema_version=2, min_reader_version=1)
    var sc_load = Scene("empty")
    var sc_ents = sc_load.load_flscnb_bytes(w_sc_v2, sc_reg, packed_sc, clear_existing=True)
    assert_equal(len(sc_ents), 1)
    assert_equal(sc_load.name, "v15b-tlv-scene")
    var sq2 = w_sc_v2.get_ptr[_V15BQuestCompV2](sc_ents[0])
    assert_true(Bool(sq2))
    assert_equal(sq2.value()[unsafe_offset=0].quest_id, 101)
    assert_equal(sq2.value()[unsafe_offset=0].title, "Watchtower")
    assert_equal(sq2.value()[unsafe_offset=0].detail.leaf.tag_str, "sigil")
    assert_equal(sq2.value()[unsafe_offset=0].reward_gold, Int64(250))
    var sb2 = w_sc_v2.get_ptr[_V15BSparseBadgeV2](sc_ents[0])
    assert_true(Bool(sb2))
    assert_equal(sb2.value()[unsafe_offset=0].badge_name, "scout")
    assert_true(sb2.value()[unsafe_offset=0].gilded)

    # 4. (#020) Batched TLS FlintHeap slab refills & zero-alloc World.query_entities_into
    var bheap = FlintHeap(default_tag=MEM_ASSETS)
    var pre_refilled = bheap.refill_tls_slab(64, 16)
    assert_true(pre_refilled >= 16)
    assert_true(bheap.tcache_refills() >= 1)
    var batch_ptrs = List[Int](capacity=32)
    var got_batch = bheap.alloc_batch(64, 32, batch_ptrs, MEM_MESH)
    assert_equal(got_batch, 32)
    assert_equal(len(batch_ptrs), 32)
    assert_equal(bheap.tier1_live_count(MEM_MESH), 32)
    assert_true(bheap.tcache_hits() >= 32)
    assert_equal(bheap.free_batch(batch_ptrs), 32)
    assert_equal(bheap.tier1_live_count(MEM_MESH), 0)
    assert_equal(bheap.live_bytes(), 0)

    var q_scratch = List[Entity](capacity=8)
    var q_mask = w_v1.bit_for[_V15BQuestCompV1]()
    w_v1.query_entities_into(q_mask, q_scratch)
    assert_equal(len(q_scratch), 1)
    w_v1.query_entities_into(q_mask, q_scratch)
    assert_equal(len(q_scratch), 1)

    # 5. (#026 & #099) ui.caption_size does NOT overwrite ui.text_scale + CVAR_FLAG_USER_SETTING flushes settings.json
    var cv_a11y = CVarRegistry()
    var gs_a11y = GameSettings("flint_v15b_test_" + String(pid))
    gs_a11y.register_and_sync_cvars(cv_a11y)
    var h_ts = cv_a11y.register_float(
        "ui.text_scale", Float32(1.0), Float32(0.75), Float32(2.0), CVAR_FLAG_ARCHIVE, "text scale"
    )
    _ = cv_a11y.set_float(h_ts, Float32(1.25))
    _ = cv_a11y.set_int(cv_a11y.find_handle("ui.caption_size"), 36)
    var st_a11y = GamePresentStateResource()
    sync_input_and_ui_cvars(cv_a11y, st_a11y)
    assert_equal(st_a11y.hud_accessibility.caption_size, 36)
    assert_true(
        abs(st_a11y.hud_accessibility.text_scale - Float32(1.25)) < Float32(1e-4),
        "ui.caption_size must NOT overwrite ui.text_scale with caption_size / 18.0",
    )

    # Settings.json flush on CVAR_FLAG_USER_SETTING mutation inside live EngineApp
    var set_dir = "/tmp/flint_v15b_settings_" + String(pid)
    assert_true(make_dirs(set_dir))
    var game_id = "flint_v15b_user_cvar_" + String(pid)
    var set_app = EngineApp(AppConfig(title="v15b-cvar-set", headless=True, worker_threads=0))
    set_app.insert_resource[GameSettings](GameSettings(game_id))
    add_game_plugins(
        set_app,
        GameRuntimeConfig(title="v15b-cvar-set", width=320, height=240, headless=True, project_root=set_dir),
    )
    set_app.startup()
    ref scv = set_app.resources.get_ptr_mut[CVarRegistry]().value()[unsafe_offset=0]
    _ = scv.set_int(scv.find_handle("ui.caption_size"), 30)
    _ = scv.set_float(scv.find_handle("ui.text_scale"), Float32(1.4))
    _ = scv.set_float(scv.find_handle("audio.master"), Float32(0.45))
    set_app.step_one_frame(Float32(1.0 / 60.0))
    ref pst = set_app.resources.get_ptr[GamePresentStateResource]().value()[unsafe_offset=0]
    assert_true(pst.settings_json_saves >= 1)
    assert_equal(pst.hud_accessibility.caption_size, 30)
    assert_true(abs(pst.hud_accessibility.text_scale - Float32(1.4)) < Float32(1e-4))
    var reloaded_gs = GameSettings.load(game_id)
    assert_equal(reloaded_gs.caption_size, 30)
    assert_true(abs(reloaded_gs.master_volume - Float32(0.45)) < Float32(1e-2))
    _ = remove_file(reloaded_gs.path())
    _ = remove_file(set_dir + "/cvars.cfg")

    # 6. (#025) HotReloadTrustPolicy.release_default enforced on packaged/non-dev builds
    var pol_res = set_app.resources.get_ptr[HotReloadTrustPolicyResource]()
    assert_true(Bool(pol_res))
    assert_true(pol_res.value()[unsafe_offset=0].release_enforced)
    assert_true(pol_res.value()[unsafe_offset=0].policy.requires_sig_check())
    var fake_so = set_dir + "/unsigned_guest.so"
    var fake_so_bytes = List[UInt8](length=16, fill=UInt8(0x7F))
    assert_true(write_file_durable(fake_so, fake_so_bytes))
    var hr_default = HotReloadHost()  # even a default unconfigured host must inherit release policy from resources!
    assert_false(hr_default.load_or_reload(fake_so, set_app.world, set_app.resources))
    assert_true(hr_default.last_error.find("trust policy").or_else(-1) >= 0 or hr_default.last_error.find("trusted_roots").or_else(-1) >= 0)
    var hr_game = create_game_hot_reload_host(set_app)
    assert_true(hr_game.trust_policy.requires_sig_check())
    _ = remove_file(fake_so)
    set_app.shutdown()

    # 7. (#031) CocoaWindow.resize() & toggle_fullscreen() + Win32Window.resize() wired into apply_window_settings
    var win_res = WindowStateResource(width=800, height=600)
    var cw = CocoaWindow()
    cw.width = 800
    cw.height = 600
    cw.backing_scale = Float32(2.0)
    win_res.macos_windows.append(cw^)
    var ww = Win32Window()
    ww.width = 800
    ww.height = 600
    win_res.win32_windows.append(ww^)
    var gs_win = GameSettings()
    gs_win.width = 1600
    gs_win.height = 900
    gs_win.fullscreen = False
    gs_win.vsync = False
    var vsync_cur = True
    var vs_changed = apply_window_settings(gs_win, win_res, vsync_cur)
    assert_true(vs_changed)
    assert_false(vsync_cur)
    assert_equal(win_res.macos_windows[0].width, 1600)
    assert_equal(win_res.macos_windows[0].height, 900)
    assert_equal(win_res.macos_windows[0].metal_drawable_width, 3200)
    assert_equal(win_res.macos_windows[0].metal_drawable_height, 1800)
    assert_true(win_res.macos_windows[0].metal_sync_count >= 1)
    assert_equal(win_res.win32_windows[0].width, 1600)
    assert_equal(win_res.win32_windows[0].height, 900)
    gs_win.fullscreen = True
    _ = apply_window_settings(gs_win, win_res, vsync_cur)
    assert_true(win_res.macos_windows[0].fullscreen)
    assert_true(win_res.win32_windows[0].fullscreen)

    # 8. (#030) Win32 subprocess quoting, OsPipeProcess, OsBackgroundJob & confined-path canonicalization
    assert_equal(win32_quote_cmdline_arg("plain"), "plain")
    assert_equal(win32_quote_cmdline_arg("hello world"), '"hello world"')
    assert_equal(win32_quote_cmdline_arg('a"b\\'), '"a\\"b\\\\"')
    var wargs = List[String]()
    wargs.append("C:\\Program Files\\flint.exe")
    wargs.append("--name")
    wargs.append("hero 1")
    assert_equal(win32_build_cmdline(wargs), '"C:\\Program Files\\flint.exe" --name "hero 1"')

    assert_true(win32_is_reserved_device_name("CON"))
    assert_true(win32_is_reserved_device_name("nul.txt"))
    assert_true(win32_is_reserved_device_name("COM3"))
    assert_true(win32_is_reserved_device_name("lpt9.log"))
    assert_false(win32_is_reserved_device_name("console.txt"))

    var norm_ok = win32_normalize_canonical_path("\\\\?\\c:/proj/assets/../scenes/main.flscn")
    assert_true(norm_ok[0])
    assert_equal(norm_ok[1], "C:\\proj\\scenes\\main.flscn")
    assert_false(win32_normalize_canonical_path("C:\\proj\\file.txt:secret_ads")[0])
    assert_false(win32_normalize_canonical_path("\\\\evil-host\\share\\a.txt")[0])

    var conf_ok = win32_resolve_confined_path("c:\\GameRoot", "assets/sub/../mesh.glb")
    assert_true(conf_ok[0])
    assert_equal(conf_ok[1], "C:\\GameRoot\\assets\\mesh.glb")
    assert_false(win32_resolve_confined_path("C:\\GameRoot", "..\\outside.txt")[0])
    assert_false(win32_resolve_confined_path("C:\\GameRoot", "D:\\GameRoot\\a.txt")[0])
    assert_false(win32_resolve_confined_path("C:\\GameRoot", "assets\\NUL.txt")[0])
    assert_false(win32_resolve_confined_path("C:\\GameRoot", "assets\\a.txt:ads")[0])

    # Live POSIX OsPipeProcess & OsBackgroundJob execution
    var pp = OsPipeProcess()
    var cat_args = List[String]()
    cat_args.append("/bin/cat")
    assert_true(pp.spawn(cat_args))
    var ping_str = String("v15b-pipe-ok")
    assert_equal(pp.write_stdin(ping_str.as_bytes()), ping_str.byte_length())
    pp.close_stdin()
    var acc = List[UInt8]()
    var exited = False
    var exit_rc = Int32(-1)
    for _ in range(100):
        var chunk = pp.read_stdout_nonblocking(256)
        for bi in range(len(chunk)):
            acc.append(chunk[bi])
        var pe = pp.poll_exit()
        if pe[0]:
            exited = True
            exit_rc = pe[1]
            # Drain any trailing bytes after exit
            var tail = pp.read_stdout_nonblocking(256)
            for bi in range(len(tail)):
                acc.append(tail[bi])
            break
        os_sleep_ms(5)
    assert_true(exited)
    assert_equal(Int(exit_rc), 0)
    assert_equal(String(unsafe_from_utf8=acc), "v15b-pipe-ok")
    pp.close()

    var bj = OsBackgroundJob()
    var slp_args = List[String]()
    slp_args.append("/bin/sleep")
    slp_args.append("30")
    assert_true(bj.start(slp_args))
    assert_true(bj.running)
    bj.cancel()
    assert_false(bj.running)

    # 9. (#036) Compile-time Flint Kits EnginePlugin registration (zero runtime .flint/packages string parsing)
    var kapp = EngineApp(AppConfig(title="v15b-kits", headless=True, worker_threads=0))
    var kit_added = add_game_plugins_with_kits[_v15b_comptime_kit_registrar](
        kapp,
        GameRuntimeConfig(title="v15b-kits", width=128, height=128, headless=True),
    )
    assert_equal(kit_added, 1)
    var kmarker = kapp.resources.get_ptr[_V15BKitMarkerResource]()
    assert_true(Bool(kmarker))
    assert_equal(kmarker.value()[unsafe_offset=0].installed_magic, 909)
    var kreg = kapp.resources.get_ptr[InstalledKitPluginsResource]()
    assert_true(Bool(kreg))
    assert_true(kreg.value()[unsafe_offset=0].compile_time_registered)
    assert_equal(kreg.value()[unsafe_offset=0].installed_plugin_count, 1)
    assert_true(kreg.value()[unsafe_offset=0].has_plugin("V15BTestKitPlugin"))
    kapp.shutdown()

    print("  [PASS] (16) v15-B: Recursive SchemaRegistry TLV (#023), World mode_tag==3 & Scene evolution, batched TLS FlintHeap (#020), CVar settings.json & a11y fix (#026/#099), release trust default (#025), Cocoa/Win32 resize (#031), Win32 subprocess/confined-FS (#030) & compile-time Kits (#036)")


def test_pillar17_v16b_mobile_interruption_ime_unknown_bag_flight_recorder_cvars_trust_a11y() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. (#032) Live Mobile Audio Interruption (iOS + Android) routed through _consume_lifecycle_transition -> AudioServer
    ios_bridge_reset()
    android_bridge_reset()
    var mob_app = EngineApp(AppConfig(title="v16b-mob", headless=True, worker_threads=0))
    add_game_plugins(
        mob_app,
        GameRuntimeConfig(title="v16b-mob", width=320, height=240, headless=True),
    )
    mob_app.startup()
    var audio_ptr = mob_app.resources.get_ptr_mut[AudioServer]()
    assert_true(Bool(audio_ptr))
    ref mob_st = mob_app.resources.get_ptr_mut[GamePresentStateResource]().value()[unsafe_offset=0]
    ref mob_rend = mob_app.resources.get_ptr_mut[ScalableRenderer]().value()[unsafe_offset=0]

    var iw = IosWindow()
    _ = iw.initialize(1179, 2556)
    iw.on_audio_session_interruption(AV_AUDIO_INTERRUPTION_BEGAN)
    var ev_began = iw.poll_lifecycle_event()
    assert_true(ev_began.is_audio_interruption_began())
    assert_equal(ev_began.kind, LIFECYCLE_AUDIO_INTERRUPTION)
    _consume_lifecycle_transition(ev_began, mob_st, mob_rend, audio_ptr)
    assert_true(mob_st.audio_paused)
    assert_true(audio_ptr.value()[unsafe_offset=0].is_audio_interrupted())

    iw.on_audio_session_interruption(AV_AUDIO_INTERRUPTION_ENDED)
    var ev_ended = iw.poll_lifecycle_event()
    assert_true(ev_ended.is_audio_interruption_ended())
    assert_true(ev_ended.should_resume_audio())
    _consume_lifecycle_transition(ev_ended, mob_st, mob_rend, audio_ptr)
    assert_false(mob_st.audio_paused)
    assert_false(audio_ptr.value()[unsafe_offset=0].is_audio_interrupted())

    # Android exported C-ABI audio focus change -> bridge -> poll_lifecycle_event -> AudioServer
    var aw = AndroidWindow()
    _ = aw.initialize(1080, 2400)
    flint_android_on_audio_focus_change(Int32(ANDROID_AUDIOFOCUS_LOSS))
    aw.sync_native_activity_bridge()
    assert_true(aw.audio_interrupted)
    var aev_loss = aw.poll_lifecycle_event()
    assert_true(aev_loss.is_audio_interruption_began())
    _consume_lifecycle_transition(aev_loss, mob_st, mob_rend, audio_ptr)
    assert_true(mob_st.audio_paused)
    assert_true(audio_ptr.value()[unsafe_offset=0].is_audio_interrupted())

    flint_android_on_audio_focus_change(Int32(ANDROID_AUDIOFOCUS_GAIN))
    aw.sync_native_activity_bridge()
    assert_false(aw.audio_interrupted)
    var aev_gain = aw.poll_lifecycle_event()
    assert_true(aev_gain.is_audio_interruption_ended())
    assert_true(aev_gain.should_resume_audio())
    _consume_lifecycle_transition(aev_gain, mob_st, mob_rend, audio_ptr)
    assert_false(mob_st.audio_paused)
    assert_false(audio_ptr.value()[unsafe_offset=0].is_audio_interrupted())
    mob_app.shutdown()

    # 2. (#032) Exported Android IME commit/delete + standalone poll_events() draining on BOTH AndroidWindow & IosWindow
    var commit_bytes = String("ok!").as_bytes()
    flint_android_on_ime_text_commit(UInt64(Int(commit_bytes.unsafe_ptr())), Int32(len(commit_bytes)))
    flint_android_on_ime_delete_backward(Int32(2))
    var a_inp = InputState()
    aw.poll_events(a_inp)
    assert_equal(a_inp.text_input_utf8, "ok!")
    assert_equal(a_inp.ime_commit, "ok!")
    assert_true(a_inp.key_down(259))  # KEY_BACKSPACE

    iw.inject_text_commit("yo")
    _ios_imp_delete_backward(UInt64(0), 0)
    var i_inp = InputState()
    iw.poll_events(i_inp)
    assert_equal(i_inp.text_input_utf8, "yo")
    assert_equal(i_inp.ime_commit, "yo")
    assert_true(i_inp.key_down(259))  # KEY_BACKSPACE

    # Android keycode -> Unicode fallback + UTF-8 multi-byte encoder
    assert_equal(android_keycode_to_unicode_fallback(29, 0), 97)       # 'a'
    assert_equal(android_keycode_to_unicode_fallback(29, 1), 65)       # 'A' (META_SHIFT_ON)
    assert_equal(android_keycode_to_unicode_fallback(62, 0), 32)       # ' '
    var euro = List[UInt8]()
    assert_true(encode_unicode_codepoint_utf8(0x20AC, euro))
    assert_equal(len(euro), 3)
    assert_equal(String(unsafe_from_utf8=euro), "€")

    # 3. (#023) Lossless per-(Entity, comp_hash) -> UnknownFieldBag across World snapshot/restore (table+sparse) AND Scene flscnb
    var w_v2 = World()
    _ = w_v2.register_schema[_V15BQuestCompV2]("QuestComp", schema_version=2, min_reader_version=1)
    _ = w_v2.register_schema[_V15BSparseBadgeV2]("SparseBadge", schema_version=2, min_reader_version=1)
    var e2 = w_v2.spawn_empty()
    _ = w_v2.insert[_V15BQuestCompV2](
        e2,
        _V15BQuestCompV2(
            707,
            "Spire",
            _V15BInnerV2(Float32(4.5), "torch", _V15BLeafMeta(88, "jade"), 13),
            Int64(4200),
        ),
    )
    _ = w_v2.insert[_V15BSparseBadgeV2](e2, _V15BSparseBadgeV2(9, "warden", False))
    var snap_v2 = w_v2.snapshot_blob()

    # Restore V2 snapshot into older V1 World -> unknown V2 fields (reward_gold, gilded) captured in World map!
    var w_v1 = World()
    _ = w_v1.register_schema[_V15BQuestCompV1]("QuestComp", schema_version=1, min_reader_version=1)
    _ = w_v1.register_schema[_V15BSparseBadgeV1]("SparseBadge", schema_version=1, min_reader_version=1)
    w_v1.restore_blob(snap_v2)
    assert_true(w_v1.component_unknown_field_count() >= 2)
    assert_equal(w_v1.get_ptr[_V15BQuestCompV1](e2).value()[unsafe_offset=0].quest_id, 707)
    # Re-snapshot from V1 World and restore back into V2 World -> reward_gold=4200 & gilded=False survive losslessly!
    var snap_roundtrip = w_v1.snapshot_blob()
    var w_v2_rt = World()
    _ = w_v2_rt.register_schema[_V15BQuestCompV2]("QuestComp", schema_version=2, min_reader_version=1)
    _ = w_v2_rt.register_schema[_V15BSparseBadgeV2]("SparseBadge", schema_version=2, min_reader_version=1)
    w_v2_rt.restore_blob(snap_roundtrip)
    var q_rt = w_v2_rt.get_ptr[_V15BQuestCompV2](e2).value()[unsafe_offset=0].copy()
    assert_equal(q_rt.quest_id, 707)
    assert_equal(q_rt.title, "Spire")
    assert_equal(q_rt.reward_gold, Int64(4200))
    var b_rt = w_v2_rt.get_ptr[_V15BSparseBadgeV2](e2).value()[unsafe_offset=0].copy()
    assert_equal(b_rt.rank, 9)
    assert_equal(b_rt.badge_name, "warden")
    assert_false(b_rt.gilded)  # Default is True; surviving False proves unknown TLV field round-tripped!

    # Same lossless forward-compat round-trip through Scene.save_flscnb_tlv_bytes / load_flscnb_bytes!
    var sc_reg = ComponentRegistry.with_builtins()
    var sc_v2 = Scene("v16b_scene")
    var sc_bytes_v2 = sc_v2.save_flscnb_tlv_bytes(w_v2, sc_reg)
    var w_sc_v1 = World()
    _ = w_sc_v1.register_schema[_V15BQuestCompV1]("QuestComp", schema_version=1, min_reader_version=1)
    _ = w_sc_v1.register_schema[_V15BSparseBadgeV1]("SparseBadge", schema_version=1, min_reader_version=1)
    var sc_v1 = Scene("v16b_scene_v1")
    var ents_v1 = sc_v1.load_flscnb_bytes(w_sc_v1, sc_reg, sc_bytes_v2, clear_existing=True)
    assert_equal(len(ents_v1), 1)
    assert_true(sc_v1.component_unknown_field_count() >= 2)
    var sc_bytes_rt = sc_v1.save_flscnb_tlv_bytes(w_sc_v1, sc_reg)
    var w_sc_v2 = World()
    _ = w_sc_v2.register_schema[_V15BQuestCompV2]("QuestComp", schema_version=2, min_reader_version=1)
    _ = w_sc_v2.register_schema[_V15BSparseBadgeV2]("SparseBadge", schema_version=2, min_reader_version=1)
    var sc_v2_rt = Scene("v16b_scene_v2_rt")
    var ents_v2 = sc_v2_rt.load_flscnb_bytes(w_sc_v2, sc_reg, sc_bytes_rt, clear_existing=True)
    assert_equal(len(ents_v2), 1)
    var sq_rt = w_sc_v2.get_ptr[_V15BQuestCompV2](ents_v2[0]).value()[unsafe_offset=0].copy()
    assert_equal(sq_rt.quest_id, 707)
    assert_equal(sq_rt.reward_gold, Int64(4200))
    var sb_rt = w_sc_v2.get_ptr[_V15BSparseBadgeV2](ents_v2[0]).value()[unsafe_offset=0].copy()
    assert_false(sb_rt.gilded)

    # 4. (#024) Dedicated 8 KiB T_FLIGHT_RECORDER area in anchor.mojo (no 640-byte T_STATUS truncation!)
    assert_equal(FLIGHT_RECORDER_BYTES, 8192)
    assert_true(install_anchor())
    set_text(T_STATUS, "status_intact_sentinel")
    var fr_tl = ProfileTimeline()
    assert_true(fr_tl.start("", overlay=True, async_flush=False))
    for _ in range(30):
        fr_tl.begin_frame()
        fr_tl.end_frame()
    update_crash_flight_recorder(fr_tl, 30)
    var got_fr = get_text(T_FLIGHT_RECORDER)
    assert_true(got_fr.byte_length() > 700)  # Strictly exceeds old 640-byte T_STATUS limit!
    assert_equal(get_text(T_STATUS), "status_intact_sentinel")
    anchor_shutdown()

    # 5. (#026) CVar Hygiene: USER_SETTING never archived, stale cvars.cfg cannot clobber settings.json,
    #    path-bound save_cvars/load_cvars ConCommands, and console_caret_x cursor positioning!
    var cvar_dir = "/tmp/flint_v16b_cvar_" + String(pid)
    assert_true(make_dirs(cvar_dir))
    var stale_cfg = cvar_dir + "/cvars.cfg"
    var stale_txt = String('ui.language = "fr"\ndev.v16b_rate = 120\n')
    var stale_bytes = List[UInt8]()
    for b in stale_txt.as_bytes():
        stale_bytes.append(b)
    assert_true(write_bytes(stale_cfg, stale_bytes))

    var cv_hyg = CVarRegistry()
    var h_user_lang = cv_hyg.register_string(
        "ui.language", "ja", CVAR_FLAG_ARCHIVE | CVAR_FLAG_USER_SETTING, "language"
    )
    var h_dev_rate = cv_hyg.register_int("dev.v16b_rate", 60, 1, 240, CVAR_FLAG_ARCHIVE, "dev rate")
    assert_equal(cv_hyg.metas[h_user_lang.index].flags & CVAR_FLAG_ARCHIVE, 0)
    assert_true((cv_hyg.metas[h_user_lang.index].flags & CVAR_FLAG_USER_SETTING) != 0)
    assert_equal(cv_hyg.load_archive(stale_cfg), 1)  # Only dev.v16b_rate loaded; ui.language ignored!
    assert_equal(cv_hyg.get_string(h_user_lang), "ja")
    assert_equal(cv_hyg.get_int(h_dev_rate), 120)

    # Path-bound save_cvars / load_cvars ConCommands
    var cmd_cfg = cvar_dir + "/bound_cvars.cfg"
    _ = remove_file(cmd_cfg)
    cv_hyg.register_archive_commands(cmd_cfg)
    var empty_args = List[String]()
    assert_true(cv_hyg.exec_command("save_cvars", empty_args)[0])
    assert_true(file_size(cmd_cfg) > 0)
    _ = cv_hyg.set_int(h_dev_rate, 30)
    assert_true(cv_hyg.exec_command("load_cvars", empty_args)[0])
    assert_equal(cv_hyg.get_int(h_dev_rate), 120)
    _ = remove_file(cmd_cfg)
    _ = remove_file(stale_cfg)

    # Caret x position moves with self.console.cursor (not stuck at end-of-line "_")
    var cx0 = console_caret_x(18, 0, 11, 2)
    var cx5 = console_caret_x(18, 5, 11, 2)
    var cx11 = console_caret_x(18, 11, 11, 2)
    assert_true(cx0 < cx5 and cx5 < cx11)

    # 6. (#025) [hot_reload] pubkey in flint.toml wired into resolve_hot_reload_trust_policy
    var toml_dir = "/tmp/flint_v16b_toml_" + String(pid)
    assert_true(make_dirs(toml_dir))
    var pk_hex = String("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
    var toml_txt = String('[project]\nname = "demo"\n\n[hot_reload]\npubkey = "' + pk_hex + '"\n')
    var toml_bytes = List[UInt8]()
    for b in toml_txt.as_bytes():
        toml_bytes.append(b)
    assert_true(write_bytes(toml_dir + "/flint.toml", toml_bytes))
    assert_equal(read_hot_reload_pubkey_from_toml(toml_dir), pk_hex)
    var tp_resolved = resolve_hot_reload_trust_policy(
        GameRuntimeConfig(title="v16b-toml", width=128, height=128, headless=True, project_root=toml_dir)
    )
    assert_equal(tp_resolved.ed25519_public_key_hex, pk_hex)

    # 7. (#099) ui.screen_reader in HudAccessibilityConfig + narrate_ui_focus wired into _run_cvar_runtime_sync
    var sr_app = EngineApp(AppConfig(title="v16b-sr", headless=True, worker_threads=0))
    sr_app.insert_resource[GameUiContextResource](GameUiContextResource())
    add_game_plugins(
        sr_app,
        GameRuntimeConfig(title="v16b-sr", width=320, height=240, headless=True),
    )
    sr_app.startup()
    ref sr_cv = sr_app.resources.get_ptr_mut[CVarRegistry]().value()[unsafe_offset=0]
    assert_true(sr_cv.find_handle("ui.screen_reader").index >= 0)
    _ = sr_cv.set_bool(sr_cv.find_handle("ui.screen_reader"), True)
    ref sr_ui = sr_app.resources.get_ptr_mut[GameUiContextResource]().value()[unsafe_offset=0].ui
    sr_ui.focused_id = UInt64(42)
    sr_ui.set_focus_label(UInt64(42), "Play Campaign")
    sr_app.step_one_frame(Float32(1.0 / 60.0))
    var a11y_ptr = sr_app.resources.get_ptr[HudAccessibilityResource]()
    assert_true(Bool(a11y_ptr))
    assert_true(a11y_ptr.value()[unsafe_offset=0].config.screen_reader)
    var sp_ptr = sr_app.resources.get_ptr[SpeechQueueResource]()
    assert_true(Bool(sp_ptr))
    assert_equal(sp_ptr.value()[unsafe_offset=0].last_focus_id, UInt64(42))
    assert_equal(sp_ptr.value()[unsafe_offset=0].last_focus_label, "Play Campaign")
    sr_app.shutdown()

    print("  [PASS] (17) v16-B: Mobile Audio Interruption & IME Parity (#032), Lossless UnknownFieldBag (#023), 8 KiB T_FLIGHT_RECORDER (#024), CVar Hygiene & Caret (#026), flint.toml pubkey (#025) & ui.screen_reader (#099)")


def test_pillar18_v17b_console_a11y_settings_retina_mobile_wasm_glyphs() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. (#026) DevConsole `save_cvars` routes through path-bound `_cmd_save_cvars` (no hardcoded branch / duplicate completion)
    var dir18 = "/tmp/flint_v17b_" + String(pid)
    assert_true(make_dirs(dir18))
    var bound_cfg = dir18 + "/path_bound_cvars.cfg"
    _ = remove_file(bound_cfg)
    var cv18 = CVarRegistry()
    cv18.register_archive_commands(bound_cfg)
    var h_dev_tag = cv18.register_int("dev.v17b_ticks", 10, 1, 500, CVAR_FLAG_ARCHIVE, "v17b dev ticks")
    _ = cv18.set_int(h_dev_tag, 240)
    var con18 = DevConsole()
    con18.line = "save_cv"
    con18.complete(cv18)
    assert_equal(con18.line, "save_cvars ")
    # Submit bare `save_cvars` (NO explicit path arg) -> must write to `bound_cfg`, NOT hardcoded `"cvars.cfg"`!
    con18.line = "save_cvars"
    con18.submit(cv18)
    assert_true(file_size(bound_cfg) > 0)
    var cv18_reload = CVarRegistry()
    var h_dev_tag2 = cv18_reload.register_int("dev.v17b_ticks", 10, 1, 500, CVAR_FLAG_ARCHIVE, "v17b dev ticks")
    assert_true(cv18_reload.load_archive(bound_cfg) >= 1)
    assert_equal(cv18_reload.get_int(h_dev_tag2), 240)
    _ = remove_file(bound_cfg)

    # 2. (#026) GameSettings drops CVAR_FLAG_ARCHIVE, persists all 5 ui.* a11y settings + TweakPanel durable save
    var gs = GameSettings("v17b_a11y_" + String(pid))
    gs.text_scale = Float32(1.5)
    gs.hud_scale = Float32(1.25)
    gs.high_contrast = True
    gs.colorblind_mode = COLORBLIND_DEUTAN
    gs.screen_reader = True
    gs.language = "ja"
    var gs_json = gs.to_json()
    var gs_parsed = GameSettings("v17b_a11y_parsed")
    assert_true(gs_parsed.apply_json(gs_json))
    assert_true(abs(gs_parsed.text_scale - Float32(1.5)) < Float32(1e-3))
    assert_true(abs(gs_parsed.hud_scale - Float32(1.25)) < Float32(1e-3))
    assert_true(gs_parsed.high_contrast)
    assert_equal(gs_parsed.colorblind_mode, COLORBLIND_DEUTAN)
    assert_true(gs_parsed.screen_reader)
    assert_equal(gs_parsed.language, "ja")

    var cv_set = CVarRegistry()
    gs.register_and_sync_cvars(cv_set)
    # Every GameSettings CVar must carry CVAR_FLAG_USER_SETTING and NEVER CVAR_FLAG_ARCHIVE
    for cname in [
        String("video.width"),
        String("audio.master"),
        String("ui.language"),
        String("ui.locale"),
        String("ui.text_scale"),
        String("ui.hud_scale"),
        String("ui.high_contrast"),
        String("ui.colorblind_mode"),
        String("ui.screen_reader"),
    ]:
        var h = cv_set.find_handle(cname)
        assert_true(h.valid())
        assert_equal(cv_set.metas[h.index].flags & CVAR_FLAG_ARCHIVE, 0)
        assert_true((cv_set.metas[h.index].flags & CVAR_FLAG_USER_SETTING) != 0)

    # Mutating all 5 ui.* accessibility CVars pulls cleanly into GameSettings
    _ = cv_set.set_float(cv_set.find_handle("ui.text_scale"), Float32(1.75))
    _ = cv_set.set_float(cv_set.find_handle("ui.hud_scale"), Float32(1.5))
    _ = cv_set.set_bool(cv_set.find_handle("ui.high_contrast"), False)
    _ = cv_set.set_int(cv_set.find_handle("ui.colorblind_mode"), COLORBLIND_TRITAN)
    _ = cv_set.set_bool(cv_set.find_handle("ui.screen_reader"), False)
    _ = cv_set.set_string(cv_set.find_handle("ui.locale"), "de")
    assert_true(gs.pull_from_cvars(cv_set))
    assert_true(abs(gs.text_scale - Float32(1.75)) < Float32(1e-3))
    assert_true(abs(gs.hud_scale - Float32(1.5)) < Float32(1e-3))
    assert_false(gs.high_contrast)
    assert_equal(gs.colorblind_mode, COLORBLIND_TRITAN)
    assert_false(gs.screen_reader)
    assert_equal(gs.language, "de")

    # TweakPanel.save durable write
    var tw_path = dir18 + "/tweaks_durable.cfg"
    _ = remove_file(tw_path)
    var tw = TweakPanel(path=tw_path)
    _ = tw.number("camera.fov", Float32(75.0), Float32(45.0), Float32(110.0))
    assert_true(tw.save())
    assert_true(file_size(tw_path) > 0)
    var tw2 = TweakPanel(path=tw_path)
    _ = tw2.number("camera.fov", Float32(60.0), Float32(45.0), Float32(110.0))
    assert_equal(tw2.load(), 1)
    assert_true(abs(tw2.get("camera.fov") - Float32(75.0)) < Float32(1e-2))
    _ = remove_file(tw_path)

    # 3. (#031) macOS Retina logical-vs-physical resize thrashing fix in GameSettings.apply_window
    var win_res = WindowStateResource(headless=False, width=2560, height=1440, title="retina-test")
    var cocoa = CocoaWindow()
    cocoa.width = 1280
    cocoa.height = 720
    cocoa.backing_scale = Float32(2.0)
    win_res.macos_windows.append(cocoa^)
    var ret_settings = GameSettings("retina")
    ret_settings.width = 1280
    ret_settings.height = 720
    var vsync_flag = True
    _ = ret_settings.apply_window(win_res, vsync_flag)
    assert_equal(win_res.width, 2560)
    assert_equal(win_res.height, 1440)
    assert_false(win_res.resized)
    assert_true(abs(win_res.content_scale - Float32(2.0)) < Float32(1e-3))
    # Resize to 1600x900 logical -> 3200x1800 physical once, then steady on frame 2
    ret_settings.width = 1600
    ret_settings.height = 900
    _ = ret_settings.apply_window(win_res, vsync_flag)
    assert_equal(win_res.width, 3200)
    assert_equal(win_res.height, 1800)
    assert_true(win_res.resized)
    win_res.resized = False
    _ = ret_settings.apply_window(win_res, vsync_flag)
    assert_equal(win_res.width, 3200)
    assert_equal(win_res.height, 1800)
    assert_false(win_res.resized)

    # 4. (#032) Android/iOS clipboard bridges + ANativeWindow resize swapchain recreation signaling
    android_bridge_reset()
    var aw = AndroidWindow()
    aw.set_clipboard("flint-android-clip")
    assert_equal(aw.get_clipboard(), "flint-android-clip")
    aw.on_native_window_created(UInt64(0x1000), 1080, 2400)
    _ = aw.poll_lifecycle_event()
    assert_false(aw.swapchain_needs_recreate)
    aw.on_native_window_resized(UInt64(0x1000), 2400, 1080)
    assert_true(aw.swapchain_needs_recreate)
    assert_equal(aw.resize_event_count, 1)
    assert_equal(aw.width, 2400)
    assert_equal(aw.height, 1080)
    var r_lc = aw.poll_lifecycle_event()
    assert_equal(r_lc.kind, LIFECYCLE_SURFACE_RESTORED)
    assert_equal(r_lc.reason_code, 1)
    assert_true(aw.consume_swapchain_recreate())
    assert_false(aw.consume_swapchain_recreate())
    # Also verify ANativeActivity callback bit 4 dispatches on_native_window_resized
    _android_cb_on_native_window_resized(UInt64(0x2000), UInt64(0x1000))
    aw.sync_native_activity_bridge()
    assert_true(aw.swapchain_needs_recreate)
    assert_equal(aw.resize_event_count, 2)
    android_bridge_reset()

    ios_bridge_reset()
    var iw = IosWindow()
    iw.set_clipboard("flint-ios-pasteboard")
    assert_equal(iw.get_clipboard(), "flint-ios-pasteboard")
    ios_bridge_reset()

    # 5. (#099, #108) WASM WorldRuntime flint_speech_* & flint_world_*_haptic_rumble exports
    var wr = WasmWorldRuntime()
    var wr_ptr = Int(Pointer(to=wr))
    var msg_bytes = String("Focus: Start Game").as_bytes()
    var msg_list = List[UInt8](msg_bytes)
    var qlen = flint_speech_enqueue(
        wr_ptr, Int(msg_list.unsafe_ptr()), Int32(len(msg_list)), Int32(1), Float32(1.25)
    )
    assert_equal(Int(qlen), len(msg_list))
    assert_equal(Int(flint_speech_seq(wr_ptr)), 1)
    assert_equal(Int(flint_speech_interrupt_flag(wr_ptr)), 1)
    assert_true(abs(flint_speech_rate(wr_ptr) - Float32(1.25)) < Float32(1e-3))
    var out_sp = List[UInt8](length=64, fill=UInt8(0))
    var polled = Int(flint_speech_poll(wr_ptr, Int(out_sp.unsafe_ptr()), Int32(64)))
    assert_equal(polled, len(msg_list))
    out_sp.resize(polled, UInt8(0))
    assert_equal(String(unsafe_from_utf8=out_sp), "Focus: Start Game")
    assert_equal(Int(flint_speech_poll(wr_ptr, Int(out_sp.unsafe_ptr()), Int32(64))), 0)
    assert_equal(Int(flint_speech_clear(wr_ptr)), 1)

    assert_equal(Int(flint_world_set_haptic_rumble(wr_ptr, Float32(0.8), Float32(0.4), Float32(150.0))), 1)
    var rbuf = List[Float32](length=3, fill=Float32(0.0))
    assert_equal(Int(flint_world_get_haptic_rumble(wr_ptr, Int(rbuf.unsafe_ptr()))), 1)
    assert_true(abs(rbuf[0] - Float32(0.8)) < Float32(1e-3))
    assert_true(abs(rbuf[1] - Float32(0.4)) < Float32(1e-3))
    assert_true(abs(rbuf[2] - Float32(150.0)) < Float32(1e-2))
    _ = wr.step(Float32(0.05))  # 50 ms step -> ~100 ms remaining
    assert_equal(Int(flint_world_consume_haptic_rumble(wr_ptr, Int(rbuf.unsafe_ptr()))), 1)
    assert_true(rbuf[2] > Float32(80.0) and rbuf[2] < Float32(115.0))
    assert_equal(Int(flint_world_get_haptic_rumble(wr_ptr, Int(rbuf.unsafe_ptr()))), 0)
    assert_equal(Int(flint_world_clear_haptic_rumble(wr_ptr)), 0)

    # 6. (#099, #108) Unified Input Glyphs (Switch LS/RS, MB4/MB5, source_kind) & ui.locale runtime sync
    var im18 = InputMap()
    _ = im18.register_action("sprint", ACTION_BOOL)
    _ = im18.register_action("lock_on", ACTION_BOOL)
    _ = im18.register_action("side_back", ACTION_BOOL)
    _ = im18.register_action("side_fwd", ACTION_BOOL)
    _ = im18.register_action("aim", ACTION_AXIS1D)
    _ = im18.register_action("look", ACTION_AXIS2D)
    var ctx18 = InputContext("game", priority=10)
    ctx18.bind_pad_button("sprint", PAD_LEFT_STICK)
    ctx18.bind_pad_button("lock_on", PAD_RIGHT_STICK)
    ctx18.bind_mouse_button("side_back", 3)
    ctx18.bind_mouse_button("side_fwd", 4)
    ctx18.bind_pad_axis_1d("aim", PAD_AXIS_LT)
    ctx18.bind_pad_stick_2d("look", 1)
    im18.add_context(ctx18^)
    im18.push_context("game")

    im18.active_device = INPUT_DEV_KBM
    var pg_mb4 = im18.prompt_glyph_for("side_back")
    var pg_mb5 = im18.prompt_glyph_for("side_fwd")
    assert_equal(pg_mb4.label, "MB4")
    assert_equal(pg_mb4.source_kind, BIND_MOUSE_BUTTON)
    assert_equal(pg_mb5.label, "MB5")
    assert_equal(pg_mb5.source_kind, BIND_MOUSE_BUTTON)
    assert_equal(resolve_button_glyph_from_input_map(im18, "side_back").label, "MB4")
    assert_equal(resolve_button_glyph_from_input_map(im18, "side_fwd").label, "MB5")

    im18.active_device = INPUT_DEV_SWITCH
    var pg_ls = im18.prompt_glyph_for("sprint")
    var pg_rs = im18.prompt_glyph_for("lock_on")
    var pg_aim = im18.prompt_glyph_for("aim")
    var pg_look = im18.prompt_glyph_for("look")
    assert_equal(pg_ls.label, "LS")
    assert_equal(pg_ls.source_kind, BIND_PAD_BUTTON)
    assert_equal(pg_rs.label, "RS")
    assert_equal(pg_rs.source_kind, BIND_PAD_BUTTON)
    assert_equal(pg_aim.label, "ZL")
    assert_equal(pg_aim.source_kind, BIND_PAD_AXIS_1D)
    assert_equal(pg_look.source_kind, BIND_PAD_STICK_2D)
    var rg_ls = resolve_button_glyph_from_input_map(im18, "sprint", PAD_LAYOUT_SWITCH)
    var rg_rs = resolve_button_glyph_from_input_map(im18, "lock_on", PAD_LAYOUT_SWITCH)
    var rg_aim = resolve_button_glyph_from_input_map(im18, "aim", PAD_LAYOUT_SWITCH)
    var rg_look = resolve_button_glyph_from_input_map(im18, "look", PAD_LAYOUT_SWITCH)
    assert_equal(rg_ls.button_id, BUTTON_LEFT_STICK_PRESS)
    assert_equal(rg_ls.label, "LS")
    assert_equal(rg_rs.button_id, BUTTON_RIGHT_STICK_PRESS)
    assert_equal(rg_rs.label, "RS")
    assert_equal(rg_aim.button_id, BUTTON_LT)
    assert_equal(rg_aim.label, "ZL")
    assert_equal(rg_look.button_id, BUTTON_RIGHT_STICK)

    # Live ui.locale sync in EngineApp + GamePresentPlugin
    var loc_app = EngineApp(AppConfig(title="v17b-locale", headless=True, worker_threads=0))
    loc_app.insert_resource[GameUiContextResource](GameUiContextResource())
    add_game_plugins(
        loc_app,
        GameRuntimeConfig(title="v17b-locale", width=320, height=240, headless=True),
    )
    loc_app.startup()
    ref loc_cv = loc_app.resources.get_ptr_mut[CVarRegistry]().value()[unsafe_offset=0]
    assert_true(loc_cv.find_handle("ui.locale").valid())
    _ = loc_cv.set_string(loc_cv.find_handle("ui.locale"), "fr")
    loc_app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(loc_cv.get_string(loc_cv.find_handle("ui.language")), "fr")
    var loc_ui = loc_app.resources.get_ptr[GameUiContextResource]()
    assert_true(Bool(loc_ui))
    assert_equal(loc_ui.value()[unsafe_offset=0].applied_locale, "fr")
    loc_app.shutdown()

    print("  [PASS] (18) v17-B: Console save_cvars & 5 A11y Settings (#026), Retina Resize (#031), Mobile Clipboard & ANativeWindow Resize (#032), WASM Speech/Haptics & Unified Glyphs/Locale (#099, #108)")


def test_pillar19_v18b_console_concommands_utf8_settings_inputmap_hotreload() raises:
    # 1. (#026) DevConsole full ConCommand cutover (`list`/`log`/`mem`/`reset`/`crash`) & argument Tab-completion
    var cv19 = CVarRegistry()
    var reg_cnt = register_builtin_console_commands(cv19)
    assert_equal(reg_cnt, 5)
    for cname in [String("list"), String("log"), String("mem"), String("reset"), String("crash")]:
        assert_true(cv19.find_command(cname) >= 0)

    var con = DevConsole()
    con.line = "reset debug.r"
    con.complete(cv19)
    assert_equal(con.line, "reset debug.range")

    con.line = "log gp"
    con.complete(cv19)
    assert_equal(con.line, "log gpu ")
    con.line = "log gpu d"
    con.complete(cv19)
    assert_equal(con.line, "log gpu debug")

    con.line = "crash s"
    con.complete(cv19)
    assert_equal(con.line, "crash segv")

    # Mutate debug.range, then reset via registered `reset` ConCommand through DevConsole.submit
    var h_rng = cv19.find_handle("debug.range")
    var default_rng = cv19.get(CVAR_DEBUG_RANGE)
    _ = cv19.set_float(h_rng, Float32(123.0))
    assert_true(abs(cv19.get(CVAR_DEBUG_RANGE) - Float32(123.0)) < Float32(1e-3))
    con.line = "reset debug.range"
    con.submit(cv19)
    assert_true(abs(cv19.get(CVAR_DEBUG_RANGE) - default_rng) < Float32(1e-3))

    # Multi-line `list` and `mem` ConCommands split cleanly into console scrollback lines
    var before_log = len(con.log)
    con.line = "list debug.range"
    con.submit(cv19)
    assert_true(len(con.log) >= before_log + 2)
    con.line = "mem"
    con.submit(cv19)
    assert_true(len(con.log) >= before_log + 3)

    # 2. (#026) FlintDevOverlays UTF-8 text_input_utf8, clipboard paste, tail-windowed scrollback & retired F5->TweakPanel
    var ov = FlintDevOverlays()
    var tw = TweakPanel()
    ov.bind_cvars(cv19)
    ov.bind_tweaks(tw)
    assert_true(ov.has_bound_tweaks())

    # F5 routes cleanly to unified F6 TweakPanel
    var inp = InputState()
    inp.begin_frame()
    inp.set_key(KEY_F5, True)
    assert_false(ov.handle_input(inp, cv19))
    assert_true(tw.visible)
    assert_true(ov.show_cvars)
    inp.begin_frame()
    inp.set_key(KEY_F5, False)
    inp.begin_frame()
    inp.set_key(KEY_F5, True)
    _ = ov.handle_input(inp, cv19)
    assert_false(tw.visible)
    assert_false(ov.show_cvars)

    # Open console and feed UTF-8 text via InputState.push_text_utf8 + UTF-8 Backspace + Ctrl+V clipboard paste
    inp.begin_frame()
    inp.set_key(KEY_F5, False)
    inp.set_key(KEY_GRAVE, True)
    assert_true(ov.handle_input(inp, cv19))
    assert_true(ov.console.open)

    inp.begin_frame()
    inp.set_key(KEY_GRAVE, False)
    inp.push_text_utf8("ui.locale café")
    assert_true(ov.handle_input(inp, cv19))
    assert_equal(ov.console.line, "ui.locale café")

    # Backspace removes the full 2-byte UTF-8 'é' cleanly (not a broken half-byte)
    inp.begin_frame()
    inp.set_key(KEY_BACKSPACE, True)
    assert_true(ov.handle_input(inp, cv19))
    assert_equal(ov.console.line, "ui.locale caf")

    # Clear line, test Ctrl+V clipboard paste (stops at newline, never types 'v')
    ov.console.line = String()
    inp.begin_frame()
    inp.set_key(KEY_BACKSPACE, False)
    inp.set_key(KEY_LEFT_CTRL, True)
    inp.set_key(KEY_V, True)
    assert_true(ov.handle_input(inp, cv19, clipboard_text="debug.range 77\nignored"))
    assert_equal(ov.console.line, "debug.range 77")

    # Tail-windowed scrollback clipping inside ch = 224 (40 lines never overflow below y = 224!)
    for li in range(40):
        ov.console.say("line_" + String(li))
    var win0 = console_visible_log_window(len(ov.console.log), CONSOLE_PANEL_HEIGHT, 0)
    assert_equal(win0[1], len(ov.console.log))
    assert_true((win0[1] - win0[0]) >= 1 and (win0[1] - win0[0]) <= 12)
    ov.console.scroll_log(5)
    var win_up = console_visible_log_window(len(ov.console.log), CONSOLE_PANEL_HEIGHT, ov.console.scroll_offset)
    assert_equal(win_up[1], len(ov.console.log) - 5)

    var canvas = SimdCanvas(640, 320)
    canvas.clear(0x000000, 0x000000)
    ov.render(canvas, cv19)
    # Every pixel strictly below ch = 224 must remain untouched (0x000000) despite 40+ log lines!
    var leaked_below = 0
    for py in range(CONSOLE_PANEL_HEIGHT + 2, 320):
        for px in range(0, 640):
            if (canvas.pixels[py * 640 + px] & 0x00FFFFFF) != 0:
                leaked_below += 1
    assert_equal(leaked_below, 0)

    # 3. (#026) FLINT_CVARS="video.quality=0" triggers sync_quality_preset_cvars in GamePresentPlugin.build
    var env_k = String("FLINT_CVARS")
    var env_v = String("video.quality=0")
    _ = external_call["setenv", Int32](env_k.as_c_string_span(), env_v.as_c_string_span(), Int32(1))
    var q_app = EngineApp(AppConfig(title="v18b-quality", headless=True, worker_threads=0))
    add_game_plugins(
        q_app,
        GameRuntimeConfig(title="v18b-quality", width=320, height=240, headless=True),
    )
    _ = external_call["unsetenv", Int32](env_k.as_c_string_span())
    ref q_cv = q_app.resources.get_ptr[CVarRegistry]().value()[unsafe_offset=0]
    assert_equal(q_cv.get_int(q_cv.find_handle("video.quality")), 0)
    assert_equal(q_cv.get_int(q_cv.find_handle("r.shadow_resolution")), 512)
    assert_false(q_cv.get_bool(q_cv.find_handle("r.ssr")))
    assert_equal(q_cv.get_int(q_cv.find_handle("r.gi_bounces")), 0)
    assert_equal(q_cv.get_int(q_cv.find_handle("r.anisotropy")), 2)
    q_app.shutdown()

    # 4. (#108) InputMap AxisCurve.invert_x / invert_y JSON save/load persistence
    var im_src = InputMap()
    _ = im_src.register_action("look", ACTION_AXIS2D)
    var look_ctx = InputContext("camera", priority=5)
    look_ctx.bind_pad_stick_2d(
        "look",
        1,
        AxisCurve(DEADZONE_AXIAL, Float32(0.10), Float32(0.95), Float32(1.5), Float32(2.0), True, True),
    )
    look_ctx.bind_mouse_look("look", sensitivity=Float32(1.75), invert_y=True)
    im_src.add_context(look_ctx^)
    im_src.push_context("camera")
    var im_json = im_src.save_json()
    assert_true(im_json.find('"invert_x": true').or_else(-1) >= 0)
    assert_true(im_json.find('"invert_y": true').or_else(-1) >= 0)
    var im_dst = InputMap()
    assert_true(im_dst.load_json(im_json))
    assert_equal(len(im_dst.contexts), 1)
    assert_equal(len(im_dst.contexts[0].bindings), 2)
    assert_true(im_dst.contexts[0].bindings[0].curve.invert_x)
    assert_true(im_dst.contexts[0].bindings[0].curve.invert_y)
    assert_false(im_dst.contexts[0].bindings[1].curve.invert_x)
    assert_true(im_dst.contexts[0].bindings[1].curve.invert_y)

    # 5. (#099) sync_input_and_ui_cvars uses HudAccessibilityConfig.from_cvars & guards ui.hud_scale with isfinite
    var cv_nan = CVarRegistry()
    var gs_nan = GameSettings("v18b_nan_guard")
    gs_nan.register_and_sync_cvars(cv_nan)
    var h_hs = cv_nan.find_handle("ui.hud_scale")
    assert_true(h_hs.valid())
    var zero_f = Float32(0.0)
    cv_nan.values[h_hs.index] = zero_f / zero_f  # NaN
    var st_nan = GamePresentStateResource()
    sync_input_and_ui_cvars(cv_nan, st_nan)
    assert_true(isfinite(st_nan.hud_accessibility.hud_scale))
    assert_true(abs(st_nan.hud_accessibility.hud_scale - Float32(1.0)) < Float32(1e-4))

    # 6. (#031) GameSettings.apply_window preserves CocoaWindow user drag-resizes until settings actually change
    var drag_win = WindowStateResource(headless=False, width=2560, height=1440, title="drag-resize-test")
    var drag_cocoa = CocoaWindow()
    drag_cocoa.width = 1280
    drag_cocoa.height = 720
    drag_cocoa.backing_scale = Float32(2.0)
    drag_win.macos_windows.append(drag_cocoa^)
    var drag_gs = GameSettings("drag_macos")
    drag_gs.width = 1280
    drag_gs.height = 720
    var drag_vsync = True
    _ = drag_gs.apply_window(drag_win, drag_vsync)
    assert_equal(drag_win.macos_windows[0].width, 1280)
    assert_equal(drag_win.macos_windows[0].height, 720)
    # User drag-resizes CocoaWindow to 1440x900 logical (2880x1800 physical)
    drag_win.macos_windows[0].resize(1440, 900)
    var syncs_before = drag_win.macos_windows[0].metal_sync_count
    drag_win.resized = False
    _ = drag_gs.apply_window(drag_win, drag_vsync)
    assert_equal(drag_win.macos_windows[0].width, 1440)
    assert_equal(drag_win.macos_windows[0].height, 900)
    assert_equal(drag_win.macos_windows[0].metal_sync_count, syncs_before)
    assert_equal(drag_win.width, 2880)
    assert_equal(drag_win.height, 1800)
    # Only when GameSettings actually changes does apply_window call CocoaWindow.resize again
    drag_gs.width = 1600
    drag_gs.height = 900
    _ = drag_gs.apply_window(drag_win, drag_vsync)
    assert_equal(drag_win.macos_windows[0].width, 1600)
    assert_equal(drag_win.macos_windows[0].height, 900)
    assert_equal(drag_win.width, 3200)
    assert_equal(drag_win.height, 1800)

    # 7. (#025) HotReloadTrustPolicy.add_standard_plugin_roots adds standard subdirs without widening to "."
    var pol19 = HotReloadTrustPolicy.release_default("", "")
    pol19.add_standard_plugin_roots(".")
    assert_equal(len(pol19.trusted_roots), 5)
    pol19.add_standard_plugin_roots(".")  # idempotent
    assert_equal(len(pol19.trusted_roots), 5)
    for ri in range(len(pol19.trusted_roots)):
        assert_true(pol19.trusted_roots[ri] != ".")

    print("  [PASS] (19) v18-B: DevConsole ConCommands/UTF-8/Clip/Tail-Scrollback/F5->TweakPanel & FLINT_CVARS Quality (#026), InputMap invert_x/y (#108), HudA11y isfinite (#099), macOS Drag-Resize (#031) & HotReload Roots (#025)")


def test_pillar20_v19b_devoverlays_autopump_utf8_caret_ios_recreate() raises:
    """Verifies v19-B (#026, #032, #099): LOG_LINES=512 tail scrollback, UTF-8 scalar column
    console_caret_x alignment, GamePresentPlugin auto-pump of FlintDevOverlays & TweakPanel with
    OS clipboard copy/paste and zero-overhead UiDrawList projection, and iOS swapchain recreate."""
    # 1. (#026/#099) LOG_LINES enlarged to 512 with tail scrollback preservation
    assert_equal(LOG_LINES, 512)
    var con = DevConsole()
    for i in range(300):
        con.say("entry_" + String(i))
    assert_equal(len(con.log), 300)
    assert_equal(con.log[0], "entry_0")
    assert_equal(con.log[299], "entry_299")
    for i in range(300, 600):
        con.say("entry_" + String(i))
    assert_equal(len(con.log), 512)
    assert_equal(con.log[0], "entry_88")
    assert_equal(con.log[511], "entry_599")
    var w_tail = console_visible_log_window(len(con.log), CONSOLE_PANEL_HEIGHT, 0)
    assert_equal(w_tail[1], 512)

    # 2. (#026/#099) UTF-8 scalar column console_caret_x (NOT raw UTF-8 byte offset!)
    var s_latin = String("café")  # 5 bytes, 4 scalars
    assert_equal(s_latin.byte_length(), 5)
    assert_equal(utf8_scalar_count_prefix(s_latin, 5), 4)
    assert_equal(console_caret_x(18, s_latin, 5, 2), 18 + (2 + 4) * 12)
    var s_cjk = String("日本語")  # 9 bytes, 3 scalars
    assert_equal(s_cjk.byte_length(), 9)
    assert_equal(utf8_scalar_count_prefix(s_cjk, 6), 2)
    assert_equal(console_caret_x(18, s_cjk, 6, 2), 18 + (2 + 2) * 12)
    var s_emoji = String("🔥a")  # 5 bytes, 2 scalars
    assert_equal(s_emoji.byte_length(), 5)
    assert_equal(utf8_scalar_count_prefix(s_emoji, 4), 1)
    assert_equal(console_caret_x(18, s_emoji, 4, 2), 18 + (2 + 1) * 12)

    con.insert_text(s_cjk)
    assert_equal(con.cursor, 9)
    assert_equal(con.cursor_column(), 3)

    # 3. (#026/#099) GamePresentPlugin auto-pumps FlintDevOverlays & TweakPanel + OS clipboard + UiDrawList
    var app = EngineApp(AppConfig(title="v19b-autopump", headless=True, worker_threads=0))
    add_game_plugins(
        app,
        GameRuntimeConfig(
            title="v19b-autopump",
            width=640,
            height=360,
            headless=True,
            render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        ),
    )
    app.insert_resource[FlintDevOverlays](FlintDevOverlays())
    app.insert_resource[TweakPanel](TweakPanel())
    app.startup()
    # Attach an IosWindow so OS clipboard & mobile orientation recreate are exercised live on EngineApp.step_one_frame
    var iw = IosWindow()
    _ = iw.initialize(640, 360)
    iw.bind_uikit_surface(UInt64(0x1111), UInt64(0x2222), UInt64(0x3333), 640, 360, Float32(2.0))
    _ = iw.consume_swapchain_recreate()
    app.resources.get_ptr_mut[GamePresentStateResource]().value()[unsafe_offset=0].attach_ios_window(iw^)

    # Frame 1 (all overlays closed): pumped once, ZERO UiDrawList primitives emitted
    app.step_one_frame(Float32(1.0 / 60.0))
    var st_p = app.resources.get_ptr[GamePresentStateResource]().value()
    assert_true(st_p[unsafe_offset=0].dev_overlays_pumped_frames >= 1)
    assert_equal(st_p[unsafe_offset=0].dev_overlay_primitives_emitted, 0)

    # Frame 2: press `~` (KEY_GRAVE) -> opens console once (never double-toggled!), emits UiDrawList primitives!
    var inp_p = app.resources.get_ptr_mut[InputStateResource]().value()
    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(KEY_GRAVE, True)
    app.step_one_frame(Float32(1.0 / 60.0))
    var ov_p = app.resources.get_ptr_mut[FlintDevOverlays]().value()
    assert_true(ov_p[unsafe_offset=0].console.open)
    assert_true(st_p[unsafe_offset=0].dev_overlay_primitives_emitted > 0)

    # Frame 3: type UTF-8 command + Ctrl+C copies to OS clipboard (`IosWindow.clipboard_text`)
    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(KEY_GRAVE, False)
    inp_p[unsafe_offset=0].input.push_text_utf8("debug.range 42")
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(ov_p[unsafe_offset=0].console.line, "debug.range 42")

    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(KEY_LEFT_CTRL, True)
    inp_p[unsafe_offset=0].input.set_key(KEY_C, True)
    app.step_one_frame(Float32(1.0 / 60.0))
    var st_mut = app.resources.get_ptr_mut[GamePresentStateResource]().value()
    assert_equal(st_mut[unsafe_offset=0].ios_windows[0].clipboard_get(), "debug.range 42")

    # Frame 4: clear console line, press Ctrl+V -> reads OS clipboard & pastes cleanly, then submit Enter
    ov_p[unsafe_offset=0].console.line = String()
    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(KEY_C, False)
    inp_p[unsafe_offset=0].input.set_key(KEY_LEFT_CTRL, True)
    inp_p[unsafe_offset=0].input.set_key(KEY_V, True)
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(ov_p[unsafe_offset=0].console.line, "debug.range 42")

    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(KEY_LEFT_CTRL, False)
    inp_p[unsafe_offset=0].input.set_key(KEY_V, False)
    inp_p[unsafe_offset=0].input.set_key(KEY_ENTER, True)
    app.step_one_frame(Float32(1.0 / 60.0))
    var cv_p = app.resources.get_ptr[CVarRegistry]().value()
    assert_true(abs(cv_p[unsafe_offset=0].get(CVAR_DEBUG_RANGE) - Float32(42.0)) < Float32(1e-3))

    # Frame 5: close console (Escape), open F6 TweakPanel -> auto-pumped & emits UiDrawList primitives
    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(KEY_ENTER, False)
    inp_p[unsafe_offset=0].input.set_key(KEY_ESCAPE, True)
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_false(ov_p[unsafe_offset=0].console.open)

    var prims_before_tw = st_p[unsafe_offset=0].dev_overlay_primitives_emitted
    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(KEY_ESCAPE, False)
    inp_p[unsafe_offset=0].input.set_key(TWEAK_KEY_TOGGLE, True)
    app.step_one_frame(Float32(1.0 / 60.0))
    var tw_p = app.resources.get_ptr[TweakPanel]().value()
    assert_true(tw_p[unsafe_offset=0].visible)
    assert_true(st_p[unsafe_offset=0].dev_overlay_primitives_emitted > prims_before_tw)
    assert_true(emit_dev_overlays_ui_primitives(app.resources) > 0)
    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(TWEAK_KEY_TOGGLE, False)
    assert_false(pump_dev_overlays_input(app.resources))

    # 4. (#032) iOS orientation/resize triggers consume_swapchain_recreate inside _pump_ios_mobile_present
    assert_true(st_mut[unsafe_offset=0].ios_windows[0].on_bounds_or_scale_changed(400.0, 200.0, Float32(2.0)))
    assert_true(st_mut[unsafe_offset=0].ios_windows[0].swapchain_recreate_needed)
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_false(st_mut[unsafe_offset=0].ios_windows[0].swapchain_recreate_needed)
    var rend_p = app.resources.get_ptr[ScalableRenderer]().value()
    assert_equal(rend_p[unsafe_offset=0].width, 800)
    assert_equal(rend_p[unsafe_offset=0].height, 400)

    app.shutdown()
    print("  [PASS] (20) v19-B: LOG_LINES=512, UTF-8 Scalar Caret, GamePresentPlugin DevOverlays/TweakPanel Auto-Pump + Clipboard + UiDrawList (#026/#099) & iOS Orientation Swapchain Recreate (#032)")


def test_pillar21_v20b_auto_devoverlays_and_runtime_gamepad_rumble() raises:
    """Verifies v20-B (#026, #035):
      1. `GamePresentPlugin.build` auto-inserts `FlintDevOverlays()` & `TweakPanel()` without manual
         boilerplate and immediately binds them to `CVarRegistry` so F1-F6/backtick work out of the box.
      2. `InputStateResource` haptic rumble requests (`player_haptic_pulse` / `set_pad_rumble`) are
         wired inside `GamePresentPlugin` directly to `CocoaWindow.set_gamepad_rumble`,
         `IosWindow.set_gamepad_rumble`, and `AndroidWindow.set_gamepad_rumble` (plus zero-stop).
    """
    var app = EngineApp(AppConfig(title="v20b-auto-overlays", headless=True, worker_threads=0))
    add_game_plugins(
        app,
        GameRuntimeConfig(
            title="v20b-auto-overlays",
            width=640,
            height=360,
            headless=True,
            render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        ),
    )
    # 1. (#026) Auto-inserted & bound immediately inside GamePresentPlugin.build (before startup/frame 1!)
    assert_true(app.resources.has[FlintDevOverlays]())
    assert_true(app.resources.has[TweakPanel]())
    var ov_p = app.resources.get_ptr[FlintDevOverlays]().value()
    var tw_p = app.resources.get_ptr[TweakPanel]().value()
    assert_true(ov_p[unsafe_offset=0]._bound_cvars_addr != 0)
    assert_true(ov_p[unsafe_offset=0]._bound_tweaks_addr != 0)
    assert_true(len(tw_p[unsafe_offset=0].tweaks) > 0)

    app.startup()

    # Pressing `~` (KEY_GRAVE) opens the console out of the box with zero manual resource insertion!
    var inp_p = app.resources.get_ptr_mut[InputStateResource]().value()
    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(KEY_GRAVE, True)
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(ov_p[unsafe_offset=0].console.open)
    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(KEY_GRAVE, False)
    inp_p[unsafe_offset=0].input.set_key(KEY_ESCAPE, True)
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_false(ov_p[unsafe_offset=0].console.open)

    # Pressing F6 (TWEAK_KEY_TOGGLE) opens TweakPanel out of the box!
    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(KEY_ESCAPE, False)
    inp_p[unsafe_offset=0].input.set_key(TWEAK_KEY_TOGGLE, True)
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(tw_p[unsafe_offset=0].visible)

    # 2. (#035) Wire InputStateResource haptic rumble -> CocoaWindow, IosWindow & AndroidWindow live!
    var win_res_p = app.resources.get_ptr_mut[WindowStateResource]().value()
    win_res_p[unsafe_offset=0].macos_windows.clear()
    win_res_p[unsafe_offset=0].macos_windows.append(CocoaWindow())

    var st_p = app.resources.get_ptr_mut[GamePresentStateResource]().value()
    var iw = IosWindow()
    _ = iw.initialize(640, 360)
    st_p[unsafe_offset=0].attach_ios_window(iw^)
    var aw = AndroidWindow()
    _ = aw.initialize(640, 360)
    st_p[unsafe_offset=0].attach_android_window(aw^)

    # Enqueue a player haptic pulse on player 0 -> InputPlugin ticks haptics -> GamePresentPlugin flushes
    # to CocoaWindow, IosWindow, and AndroidWindow on the same frame!
    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(TWEAK_KEY_TOGGLE, False)
    inp_p[unsafe_offset=0].input.pads[0].connected = True
    assert_true(
        inp_p[unsafe_offset=0].input.player_haptic_pulse(0, Float32(0.35), Float32(0.85), Float32(30.0))
    )
    app.step_one_frame(Float32(1.0 / 60.0))

    assert_true(st_p[unsafe_offset=0].haptic_rumble_dispatches >= 1)
    assert_true(abs(win_res_p[unsafe_offset=0].macos_windows[0].game_controllers.rumble_low[0] - Float32(0.85)) < Float32(1e-3))
    assert_true(abs(win_res_p[unsafe_offset=0].macos_windows[0].game_controllers.rumble_high[0] - Float32(0.35)) < Float32(1e-3))
    assert_true(abs(st_p[unsafe_offset=0].ios_windows[0].game_controllers.rumble_low[0] - Float32(0.85)) < Float32(1e-3))
    assert_true(abs(st_p[unsafe_offset=0].ios_windows[0].game_controllers.rumble_high[0] - Float32(0.35)) < Float32(1e-3))
    assert_true(abs(st_p[unsafe_offset=0].android_windows[0].slot_rumble_low[0] - Float32(0.85)) < Float32(1e-3))
    assert_true(abs(st_p[unsafe_offset=0].android_windows[0].slot_rumble_high[0] - Float32(0.35)) < Float32(1e-3))
    assert_true(st_p[unsafe_offset=0].android_windows[0].rumble_dispatch_count >= 1)

    # Step past pulse expiration (30ms -> 2 more frames at 16.67ms) -> dispatches clean (0.0, 0.0, 0) stop!
    app.step_one_frame(Float32(1.0 / 60.0))
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(abs(win_res_p[unsafe_offset=0].macos_windows[0].game_controllers.rumble_low[0]) < Float32(1e-4))
    assert_true(abs(st_p[unsafe_offset=0].ios_windows[0].game_controllers.rumble_low[0]) < Float32(1e-4))
    assert_true(abs(st_p[unsafe_offset=0].android_windows[0].slot_rumble_low[0]) < Float32(1e-4))
    assert_equal(st_p[unsafe_offset=0].android_windows[0].slot_rumble_duration_ms[0], 0)
    # Direct flush helper returns 0 when all slots are idle
    assert_equal(flush_runtime_gamepad_haptics(app.resources), 0)

    app.shutdown()
    print("  [PASS] (21) v20-B: GamePresentPlugin Auto-Inserted FlintDevOverlays/TweakPanel (#026) & Live Runtime Gamepad Rumble -> Cocoa/iOS/Android (#035)")


def _make_v21b_proportional_font() -> SdfFont:
    """Constructs a deterministic proportional `SdfFont` (`i` narrow, `M` wide, `é` mid) for caret tests."""
    var f = SdfFont()
    f.valid = True
    f.bake_px = Float32(20.0)
    f.ascent = Float32(16.0)
    f.descent = Float32(-4.0)
    f.line_height = Float32(22.0)
    f.atlas_width = 64
    f.atlas_height = 64
    f.lookup = List[Int](length=512, fill=-1)
    var codes = List[Int]()
    var advs = List[Float32]()
    codes.append(63); advs.append(Float32(10.0))   # '?' fallback
    codes.append(32); advs.append(Float32(6.0))    # ' '
    codes.append(62); advs.append(Float32(12.0))   # '>'
    codes.append(105); advs.append(Float32(5.0))   # 'i' (narrow)
    codes.append(77); advs.append(Float32(18.0))   # 'M' (wide)
    codes.append(99); advs.append(Float32(10.0))   # 'c'
    codes.append(97); advs.append(Float32(11.0))   # 'a'
    codes.append(102); advs.append(Float32(7.0))   # 'f'
    codes.append(0xE9); advs.append(Float32(11.0)) # 'é' (U+00E9, 2-byte UTF-8)
    for k in range(len(codes)):
        var g = Glyph()
        g.x = k * 4
        g.y = 0
        g.w = 4
        g.h = 12
        g.advance = advs[k]
        f.lookup[codes[k]] = len(f.glyphs)
        f.glyphs.append(g)
    return f^


def test_pillar22_v21b_dev_overlays_opt_out_and_proportional_caret() raises:
    """Verifies v21-B (#026):
      1. `GameRuntimeConfig(..., dev_overlays=False)` and `GamePresentPlugin(..., dev_overlays=False)`
         cleanly opt out of auto-inserted `FlintDevOverlays` / `TweakPanel` for shipping release builds.
      2. `console_caret_x_font(origin_x, line, cursor_byte, font, size_px)` measures proportional UTF-8
         prefix widths via `font.measure(...)`, snaps mid-codepoint offsets safely, falls back to fixed-width
         `console_caret_x` when invalid, and is wired into `FlintDevOverlays.render_ui` when `SdfFont` is active.
    """
    # 1. Shipping opt-out via GameRuntimeConfig(dev_overlays=False)
    var ship_app = EngineApp(AppConfig(title="v21b-ship", headless=True, worker_threads=0))
    add_game_plugins(
        ship_app,
        GameRuntimeConfig(
            title="v21b-ship",
            width=640,
            height=360,
            headless=True,
            render_tier=RENDER_TIER_0_HEADLESS_SIMD,
            dev_overlays=False,
        ),
    )
    assert_false(ship_app.resources.has[FlintDevOverlays]())
    assert_false(ship_app.resources.has[TweakPanel]())
    ship_app.startup()

    # Pressing `~` or F6 in a shipping build MUST NOT open overlays or emit primitives
    var inp_p = ship_app.resources.get_ptr_mut[InputStateResource]().value()
    inp_p[unsafe_offset=0].input.begin_frame()
    inp_p[unsafe_offset=0].input.set_key(KEY_GRAVE, True)
    inp_p[unsafe_offset=0].input.set_key(TWEAK_KEY_TOGGLE, True)
    ship_app.step_one_frame(Float32(1.0 / 60.0))
    var st_p = ship_app.resources.get_ptr[GamePresentStateResource]().value()
    assert_equal(st_p[unsafe_offset=0].dev_overlays_pumped_frames, 0)
    assert_equal(st_p[unsafe_offset=0].dev_overlay_primitives_emitted, 0)
    ship_app.shutdown()

    # Direct GamePresentPlugin(dev_overlays=False) opt-out
    var direct_app = EngineApp(AppConfig(title="v21b-direct", headless=True, worker_threads=0))
    direct_app.add_plugin(GamePresentPlugin(dev_overlays=False))
    assert_false(direct_app.resources.has[FlintDevOverlays]())
    assert_false(direct_app.resources.has[TweakPanel]())
    direct_app.shutdown()

    # 2. Proportional `console_caret_x_font` + UTF-8 snapping + bitmap fallback + render_ui wiring
    var pfont = _make_v21b_proportional_font()
    # "> " = 12 + 6 = 18 px; "> iii" = 18 + 15 = 33 px; "> MMM" = 18 + 54 = 72 px
    var x_empty = console_caret_x_font(18, "iii", 0, pfont, Float32(20.0))
    var x_iii = console_caret_x_font(18, "iii", 3, pfont, Float32(20.0))
    var x_mmm = console_caret_x_font(18, "MMM", 3, pfont, Float32(20.0))
    assert_equal(x_empty, 18 + 18)
    assert_equal(x_iii, 18 + 33)
    assert_equal(x_mmm, 18 + 72)
    assert_true(x_iii < x_mmm)

    # UTF-8 multi-byte "café" (5 bytes): "> café" = 18 + 10 + 11 + 7 + 11 = 57 px; mid-byte 4 snaps to "caf" (46 px)
    var s_cafe = String("café")
    assert_equal(console_caret_x_font(18, s_cafe, 5, pfont, Float32(20.0)), 18 + 57)
    assert_equal(console_caret_x_font(18, s_cafe, 4, pfont, Float32(20.0)), 18 + 46)

    # Invalid SdfFont falls back cleanly to fixed-width `console_caret_x`
    var inv_font = SdfFont()
    assert_equal(
        console_caret_x_font(18, s_cafe, 5, inv_font, Float32(20.0)),
        console_caret_x(18, s_cafe, 5, 2),
    )

    # `FlintDevOverlays.render_ui` with active `SdfFont` emits caret rect at proportional `console_caret_x_font` X!
    var ov = FlintDevOverlays()
    ov.console.open = True
    ov.console.line = String("iii")
    ov.console.cursor = 3
    var ui_prop = UiDrawList()
    _ = ov.render_ui(ui_prop, 640, 360, font_slot=0, font=pfont)
    # Last rect emitted for the console prompt is the 2x16 caret rect
    var found_prop_caret = False
    for pi in range(len(ui_prop.prims)):
        ref pr = ui_prop.prims[pi]
        var pw = pr.x1 - pr.x0
        var ph = pr.y1 - pr.y0
        if abs(pw - Float32(2.0)) < Float32(0.1) and abs(ph - Float32(16.0)) < Float32(0.1):
            assert_true(abs(pr.x0 - Float32(x_iii)) < Float32(0.5))
            found_prop_caret = True
    assert_true(found_prop_caret)

    # Without active `SdfFont`, `render_ui` keeps fixed-width `console_caret_x` fallback
    var ui_bmp = UiDrawList()
    _ = ov.render_ui(ui_bmp, 640, 360, font_slot=-1, font=inv_font)
    var expected_bmp_x = console_caret_x(18, "iii", 3, 2)
    var found_bmp_caret = False
    for pi in range(len(ui_bmp.prims)):
        ref pr = ui_bmp.prims[pi]
        var pw = pr.x1 - pr.x0
        var ph = pr.y1 - pr.y0
        if abs(pw - Float32(2.0)) < Float32(0.1) and abs(ph - Float32(16.0)) < Float32(0.1):
            assert_true(abs(pr.x0 - Float32(expected_bmp_x)) < Float32(0.5))
            found_bmp_caret = True
    assert_true(found_bmp_caret)
    print("  [PASS] (22) v21-B: dev_overlays Shipping Opt-Out & Proportional SdfFont Caret (#026)")


def test_pillar23_v22g_core_scene_platform_haptics() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. (#022) Scene TLV save without double FCK2 + save_flscnb_file preserving STLV & unknown bags
    var w_src = World()
    _ = w_src.register_schema[_V15BQuestCompV1]("QuestComp", schema_version=1, min_reader_version=1)
    _ = w_src.register_schema[_V15BSparseBadgeV1]("SparseBadge", schema_version=1, min_reader_version=1)
    var q_e = w_src.spawn_empty()
    _ = w_src.insert[_V15BQuestCompV1](
        q_e,
        _V15BQuestCompV1(
            303,
            Float32(0.75),
            "Lighthouse",
            _V15BInnerV1(Float32(4.0), "copper", _V15BLeafMeta(88, "beacon")),
        ),
    )
    _ = w_src.insert[_V15BSparseBadgeV1](q_e, _V15BSparseBadgeV1(9, "warden"))

    # Add both scene-level preserved_unknown_fields AND world-level component_unknown_fields
    var sc_reg = ComponentRegistry.with_builtins()
    sc_reg.register[CellActor]()
    var sc_out = Scene("v22g-tlv-disk")
    var scene_unk_val = List[UInt8](capacity=4)
    scene_unk_val.append(UInt8(0xAA))
    scene_unk_val.append(UInt8(0xBB))
    scene_unk_val.append(UInt8(0xCC))
    scene_unk_val.append(UInt8(0xDD))
    sc_out.preserved_unknown_fields.add_raw(
        ckpt_field_tag("future.v22g.scene_meta"), UInt8(6), scene_unk_val
    )

    var comp_bag = UnknownFieldBag()
    var comp_unk_val = List[UInt8](capacity=4)
    comp_unk_val.append(UInt8(0x11))
    comp_unk_val.append(UInt8(0x22))
    comp_unk_val.append(UInt8(0x33))
    comp_unk_val.append(UInt8(0x44))
    comp_bag.add_raw(ckpt_field_tag("future.v22g.comp_extra"), UInt8(6), comp_unk_val)
    w_src.set_component_unknown_fields(q_e, _V15BQuestCompV1.COMPONENT_ID, comp_bag)

    var scene_dir = "/tmp/flint_v22g_scene_" + String(pid)
    assert_true(make_dirs(scene_dir))
    var scene_path = scene_dir + "/tlv_disk.flscnb"
    assert_true(sc_out.save_flscnb_file(scene_path, w_src, sc_reg))

    # Inspect raw bytes on disk: MUST be single FCK2 envelope whose inner flscnb_blob starts with FLSB (NOT double FCK2!)
    var disk_packed = read_bytes(scene_path)
    var disk_raw = lz4_unpack(disk_packed)
    assert_true(len(disk_raw) > 16)
    var r_env = BlobReader(disk_raw.copy())
    assert_equal(r_env.u32(), fourcc("FCK2"))
    var tlv_chk = SchemaTlvReader(disk_raw^)
    comptime TAG_FLSCNB_BLOB_CHK = schema_tag["flscnb_blob"]()
    comptime TAG_SCHEMA_TLV_COLS_CHK = schema_tag["schema_tlv_columns"]()
    var inner_fscn = tlv_chk.read_bytes(TAG_FLSCNB_BLOB_CHK)
    assert_true(len(inner_fscn) >= 4)
    var r_inner = BlobReader(inner_fscn^)
    var inner_magic = r_inner.u32()
    assert_equal(inner_magic, fourcc("FSCN"))
    assert_true(inner_magic != fourcc("FCK2"))
    var stlv_blob = tlv_chk.read_bytes(TAG_SCHEMA_TLV_COLS_CHK)
    assert_true(len(stlv_blob) >= 4)
    var r_stlv = BlobReader(stlv_blob^)
    assert_equal(r_stlv.u32(), fourcc("STLV"))

    # Load from disk into V2 schema world -> both evolved fields AND unknown bags survive!
    var w_dst = World()
    _ = w_dst.register_schema[_V15BQuestCompV2]("QuestComp", schema_version=2, min_reader_version=1)
    _ = w_dst.register_schema[_V15BSparseBadgeV2]("SparseBadge", schema_version=2, min_reader_version=1)
    var sc_in = Scene("empty")
    var loaded_ents = sc_in.load_flscnb_file(scene_path, w_dst, sc_reg, clear_existing=True)
    assert_equal(len(loaded_ents), 1)
    assert_equal(sc_in.name, "v22g-tlv-disk")
    assert_equal(sc_in.preserved_unknown_fields.count(), 1)
    var q2p = w_dst.get_ptr[_V15BQuestCompV2](loaded_ents[0])
    assert_true(Bool(q2p))
    assert_equal(q2p.value()[unsafe_offset=0].quest_id, 303)
    assert_equal(q2p.value()[unsafe_offset=0].title, "Lighthouse")
    assert_equal(q2p.value()[unsafe_offset=0].detail.leaf.tag_str, "beacon")
    var dst_unk = w_dst.get_component_unknown_fields(loaded_ents[0], _V15BQuestCompV2.COMPONENT_ID)
    # Must contain both the dropped V1 `progress` field AND our `future.v22g.comp_extra` tag!
    assert_true(dst_unk.count() >= 2)
    _ = remove_file(scene_path)

    # 2. (#022 + #019) WorldCellStreamer HLOD proxy ring, time-sliced commit/evict & chunk-based WorldOrigin.maybe_rebase
    var stream_dir = "/tmp/flint_v22g_stream_" + String(pid)
    assert_true(make_dirs(stream_dir))
    var full_cell_path = stream_dir + "/cell_0_0.flscnb"
    var hlod_cell_path = stream_dir + "/cell_0_0_hlod.flscnb"
    var manifest_path = stream_dir + "/world.json"

    # Author a full cell with 10 entities so commit_entity_slice=3 takes multiple slices
    var w_full = World()
    register_transform_components(w_full)
    for idx in range(10):
        var fe = w_full.spawn_empty()
        _ = w_full.insert[CellActor](fe, CellActor("actor_" + String(idx), ""))
        _ = w_full.insert[LocalTransform](
            fe, LocalTransform(Vec3(Float32(idx), Float32(0.0), Float32(0.0)), Quat.identity(), Vec3(1.0, 1.0, 1.0))
        )
        _ = w_full.insert[GlobalTransform](fe, GlobalTransform())
    var sc_full = Scene("cell_0_0")
    assert_true(sc_full.save_flscnb_file(full_cell_path, w_full, sc_reg))

    # Author an HLOD proxy cell with 1 lightweight entity
    var w_hlod = World()
    register_transform_components(w_hlod)
    var he = w_hlod.spawn_empty()
    _ = w_hlod.insert[CellActor](he, CellActor("hlod_0_0", ""))
    _ = w_hlod.insert[LocalTransform](
        he, LocalTransform(Vec3(Float32(50.0), Float32(0.0), Float32(0.0)), Quat.identity(), Vec3(1.0, 1.0, 1.0))
    )
    var sc_hlod = Scene("cell_0_0_hlod")
    assert_true(sc_hlod.save_flscnb_file(hlod_cell_path, w_hlod, sc_reg))

    var manifest_json = String(
        '{"format": "flint-world-grid", "version": 1, "cell_size": 100.0, "hlod_radius": 2, "cells": ['
        '{"id": "cell_0_0", "x": 0, "z": 0, "scene": "cell_0_0.flscnb", "hlod_scene": "cell_0_0_hlod.flscnb"}'
        ']}'
    )
    var manifest_bytes = List[UInt8](capacity=manifest_json.byte_length())
    for bi in range(manifest_json.byte_length()):
        manifest_bytes.append(UInt8(ord(manifest_json[byte=bi])))
    assert_true(write_file_durable(manifest_path, manifest_bytes, sync=False))

    var stream_assets = AssetServer()
    _ = stream_assets.watch_loose_directory(stream_dir)
    var streamer = WorldCellStreamer.from_manifest(stream_assets, "world.json", radius=0)
    assert_equal(streamer.hlod_radius, 2)
    assert_equal(streamer.cells[0].hlod_scene, "cell_0_0_hlod.flscnb")
    streamer.commit_entity_slice = 3

    var w_live = World()
    register_transform_components(w_live)
    var stream_jobs = JobPool()
    assert_true(stream_jobs.start(2))

    # Anchor at cell (2, 0): distance 2 is inside hlod_radius=2 -> loads HLOD proxy only!
    _ = streamer.update_async(
        w_live, sc_reg, stream_assets, stream_jobs,
        Vec3(Float32(250.0), Float32(0.0), Float32(0.0)),
        time_budget_ms=50.0, wait_for_loads=True,
    )
    assert_true(streamer.is_hlod_resident("cell_0_0"))
    assert_false(streamer.is_cell_resident("cell_0_0"))
    assert_equal(streamer.hlod_resident_count(), 1)
    assert_equal(streamer.resident_count(), 0)
    assert_equal(w_live.live_entities, 1)

    # Move anchor to cell (0, 0): dispatches full-detail load, then time-slices commits in batches of 3!
    _ = streamer.update_async(
        w_live, sc_reg, stream_assets, stream_jobs,
        Vec3(Float32(50.0), Float32(0.0), Float32(0.0)),
        time_budget_ms=0.0001, wait_for_loads=False,
    )
    var spin_steps = 0
    while not streamer.is_cell_resident("cell_0_0") and spin_steps < 200:
        os_sleep_ms(1)
        _ = streamer.update_async(
            w_live, sc_reg, stream_assets, stream_jobs,
            Vec3(Float32(50.0), Float32(0.0), Float32(0.0)),
            time_budget_ms=0.0001, wait_for_loads=False,
        )
        spin_steps += 1
    assert_true(streamer.is_cell_resident("cell_0_0"))
    assert_false(streamer.is_hlod_resident("cell_0_0"))
    assert_true(streamer.time_sliced_commit_steps >= 2)
    assert_equal(w_live.live_entities, 10)

    # Move anchor far away (cell 5, 0) -> triggers time-sliced eviction queue
    var evict_spins = 0
    while (streamer.resident_count() > 0 or streamer.pending_evictions() > 0) and evict_spins < 50:
        _ = streamer.update_async(
            w_live, sc_reg, stream_assets, stream_jobs,
            Vec3(Float32(550.0), Float32(0.0), Float32(0.0)),
            time_budget_ms=0.0001, wait_for_loads=False,
        )
        evict_spins += 1
    assert_equal(streamer.resident_count(), 0)
    assert_equal(streamer.pending_evictions(), 0)
    assert_true(streamer.time_sliced_evict_steps >= 1)
    assert_equal(w_live.live_entities, 0)
    stream_jobs.stop()
    _ = remove_file(full_cell_path)
    _ = remove_file(hlod_cell_path)
    _ = remove_file(manifest_path)

    # Chunk-based WorldOrigin.maybe_rebase preserves child local offset while shifting root local + all global/prev transforms
    var w_reb = World()
    register_transform_components(w_reb)
    var root_e = w_reb.spawn_empty()
    var child_e = w_reb.spawn_empty()
    _ = w_reb.insert[LocalTransform](
        root_e, LocalTransform(Vec3(Float32(2000.0), Float32(10.0), Float32(-1000.0)), Quat.identity(), Vec3(1.0, 1.0, 1.0))
    )
    _ = w_reb.insert[GlobalTransform](root_e, GlobalTransform())
    _ = w_reb.insert[PrevGlobalTransform](root_e, PrevGlobalTransform())
    _ = w_reb.insert[LocalTransform](
        child_e, LocalTransform(Vec3(Float32(5.0), Float32(2.0), Float32(0.0)), Quat.identity(), Vec3(1.0, 1.0, 1.0))
    )
    _ = w_reb.insert[GlobalTransform](child_e, GlobalTransform())
    _ = w_reb.insert[PrevGlobalTransform](child_e, PrevGlobalTransform())
    assert_true(set_parent(w_reb, child_e, root_e))
    var tf_cache = TransformPropagationCache()
    var tf_jobs = JobPool()
    assert_true(tf_jobs.start(2))
    propagate_transforms_parallel_cached(w_reb, tf_jobs, tf_cache)
    snapshot_prev_global_transforms(w_reb, tf_jobs)
    var origin = WorldOrigin(sector_size=Float64(1000.0), rebase_threshold=Float64(1000.0))
    var reb_res = origin.maybe_rebase(w_reb, Vec3(Float32(2000.0), Float32(0.0), Float32(-1000.0)))
    assert_true(reb_res[0])
    assert_equal(origin.rebase_count, 1)
    var r_lt = w_reb.get_ptr[LocalTransform](root_e).value()[unsafe_offset=0]
    var c_lt = w_reb.get_ptr[LocalTransform](child_e).value()[unsafe_offset=0]
    var c_gt_t = w_reb.get_ptr[GlobalTransform](child_e).value()[unsafe_offset=0].translation
    assert_true(abs(r_lt.translation.x) < Float32(1e-3) and abs(r_lt.translation.z) < Float32(1e-3))
    assert_true(abs(c_lt.translation.x - Float32(5.0)) < Float32(1e-3))
    assert_true(abs(c_gt_t.x - Float32(5.0)) < Float32(1e-3))
    tf_jobs.stop()

    # 3. (#108) executable_path() & executable_dir() return non-empty existing path/directory
    var exe_p = executable_path()
    var exe_d = executable_dir()
    assert_true(exe_p.byte_length() > 0)
    assert_true(exe_d.byte_length() > 0)
    assert_true(is_directory(exe_d))

    # 4. (#026) add_game_plugins packaged default disables dev overlays unless dev_mode=True
    var pkg_app = EngineApp(AppConfig(title="v22g-pkg", headless=True, worker_threads=0))
    add_game_plugins(
        pkg_app,
        GameRuntimeConfig(
            title="v22g-pkg",
            width=320,
            height=240,
            headless=True,
            render_tier=RENDER_TIER_0_HEADLESS_SIMD,
            packaged=True,
            dev_mode=False,
            dev_overlays=True,
        ),
    )
    assert_false(pkg_app.resources.has[FlintDevOverlays]())
    assert_false(pkg_app.resources.has[TweakPanel]())
    pkg_app.shutdown()

    var pkg_dev_app = EngineApp(AppConfig(title="v22g-pkg-dev", headless=True, worker_threads=0))
    add_game_plugins(
        pkg_dev_app,
        GameRuntimeConfig(
            title="v22g-pkg-dev",
            width=320,
            height=240,
            headless=True,
            render_tier=RENDER_TIER_0_HEADLESS_SIMD,
            packaged=True,
            dev_mode=True,
            dev_overlays=True,
        ),
    )
    assert_true(pkg_dev_app.resources.has[FlintDevOverlays]())
    assert_true(pkg_dev_app.resources.has[TweakPanel]())
    pkg_dev_app.shutdown()

    # 5. (#035) Delta-gated EvdevHub.flush_haptics + evdev_hub_owned + AppleGameControllerHub player tracking
    var hub = EvdevHub(enable_hotplug=False)
    hub.pads[0].connected = True
    var inp = InputState()
    hub.pads[0].sync_into_input_state(inp, 0)
    assert_true(inp.pads[0].evdev_hub_owned)

    # First non-zero rumble flushes once; identical frames are delta-gated (0 extra flushes!)
    inp.pads[0].set_rumble(Float32(0.6), Float32(0.4))
    assert_equal(hub.flush_haptics(inp), 1)
    assert_equal(hub.haptic_flush_count, 1)
    assert_equal(hub.flush_haptics(inp), 0)
    assert_equal(hub.haptic_flush_count, 1)

    # Changing rumble value flushes again
    inp.pads[0].set_rumble(Float32(0.9), Float32(0.2))
    assert_equal(hub.flush_haptics(inp), 1)
    assert_equal(hub.haptic_flush_count, 2)

    # Zero-stop calls stop_rumble once; repeating zero is a no-op
    inp.pads[0].stop_rumble()
    assert_equal(hub.flush_haptics(inp), 1)
    assert_equal(hub.haptic_stop_count, 1)
    assert_equal(hub.flush_haptics(inp), 0)
    assert_equal(hub.haptic_stop_count, 1)

    # Active rumble followed by unplug calls stop_rumble once and clears tracking
    inp.pads[0].set_rumble(Float32(0.5), Float32(0.5))
    assert_equal(hub.flush_haptics(inp), 1)
    hub.pads[0].connected = False
    assert_equal(hub.flush_haptics(inp), 1)
    assert_equal(hub.haptic_stop_count, 2)
    assert_equal(hub.flush_haptics(inp), 0)

    # Compile-time + runtime check on AppleGameControllerHub CoreHaptics player release counter
    var gc_hub = AppleGameControllerHub()
    assert_equal(gc_hub.player_release_count, 0)
    gc_hub.stop_and_release_slot_engine(0)
    assert_equal(gc_hub.player_release_count, 0)

    print("  [PASS] (23) v22-G: Scene TLV Save, WorldStream HLOD/Time-Slice, executable_dir, Packaged Overlays & Delta-Gated Haptics")


struct _V23ELeafV1(Copyable, Defaultable, Movable):
    var code: Int

    def __init__(out self):
        self.code = 0

    def __init__(out self, code: Int):
        self.code = code


struct _V23ELeafV2(Copyable, Defaultable, Movable):
    var code: Int
    var leaf_secret: String

    def __init__(out self):
        self.code = 0
        self.leaf_secret = ""

    def __init__(out self, code: Int, leaf_secret: String):
        self.code = code
        self.leaf_secret = leaf_secret


struct _V23EInnerV1(Copyable, Defaultable, Movable):
    var weight: Float32
    var leaf: _V23ELeafV1

    def __init__(out self):
        self.weight = 0.0
        self.leaf = _V23ELeafV1()

    def __init__(out self, weight: Float32, leaf: _V23ELeafV1):
        self.weight = weight
        self.leaf = leaf.copy()


struct _V23EInnerV2(Copyable, Defaultable, Movable):
    var weight: Float32
    var inner_bonus: Int
    var leaf: _V23ELeafV2

    def __init__(out self):
        self.weight = 0.0
        self.inner_bonus = 0
        self.leaf = _V23ELeafV2()

    def __init__(out self, weight: Float32, inner_bonus: Int, leaf: _V23ELeafV2):
        self.weight = weight
        self.inner_bonus = inner_bonus
        self.leaf = leaf.copy()


struct _V23EOuterV1(Copyable, Defaultable, Movable):
    var id: Int
    var inner: _V23EInnerV1

    def __init__(out self):
        self.id = 0
        self.inner = _V23EInnerV1()

    def __init__(out self, id: Int, inner: _V23EInnerV1):
        self.id = id
        self.inner = inner.copy()


struct _V23EOuterV2(Copyable, Defaultable, Movable):
    var id: Int
    var outer_extra: Int
    var inner: _V23EInnerV2

    def __init__(out self):
        self.id = 0
        self.outer_extra = 0
        self.inner = _V23EInnerV2()

    def __init__(out self, id: Int, outer_extra: Int, inner: _V23EInnerV2):
        self.id = id
        self.outer_extra = outer_extra
        self.inner = inner.copy()


def test_pillar24_v23e_scene_atomic_slice_schema_sub_unk_cvar_epoch() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. (#022) Multi-slice _PendingCellCommit atomic WorldOrigin shift, immediate Parent wiring,
    #    mid-commit WorldOrigin rebase, AND component_unknown_fields remap across _snapshot_cell_to_staged + reload!
    var sdir = "/tmp/flint_v23e_stream_" + String(pid)
    var save_dir = sdir + "/saves"
    assert_true(make_dirs(sdir))
    assert_true(make_dirs(save_dir))
    var cell_path = sdir + "/cell_10_5.flscnb"
    var manifest_path = sdir + "/world.json"

    var sc_reg = ComponentRegistry.with_builtins()
    sc_reg.register[CellActor]()

    # Author a 6-entity cell at world cell (10, 5) (world X in [1000..1100), Z in [500..600))
    # Layout designed for commit_entity_slice=2 (3 slices):
    #   Slice 0: slot 0 = root_0 (1010, 0, 520), slot 1 = child_0 (parent=0, local=(5,2,0))
    #   Slice 1: slot 2 = child_late (parent=4, local=(3,1,0)), slot 3 = root_1 (1030, 0, 540)
    #   Slice 2: slot 4 = root_2 (1050, 0, 560), slot 5 = child_1 (parent=3, local=(7,0,0))
    var w_auth = World()
    register_transform_components(w_auth)
    _ = w_auth.register_schema[_V15BQuestCompV1]("QuestComp", schema_version=1, min_reader_version=1)
    var auth_ents = List[Entity]()
    for _ in range(6):
        auth_ents.append(w_auth.spawn_empty())
    var names = List[String]()
    names.append("root_0")
    names.append("child_0")
    names.append("child_late")
    names.append("root_1")
    names.append("root_2")
    names.append("child_1")
    var pos_list = List[Vec3]()
    pos_list.append(Vec3(Float32(1010.0), Float32(0.0), Float32(520.0)))
    pos_list.append(Vec3(Float32(5.0), Float32(2.0), Float32(0.0)))
    pos_list.append(Vec3(Float32(3.0), Float32(1.0), Float32(0.0)))
    pos_list.append(Vec3(Float32(1030.0), Float32(0.0), Float32(540.0)))
    pos_list.append(Vec3(Float32(1050.0), Float32(0.0), Float32(560.0)))
    pos_list.append(Vec3(Float32(7.0), Float32(0.0), Float32(0.0)))
    for i in range(6):
        _ = w_auth.insert[CellActor](auth_ents[i], CellActor(names[i], ""))
        _ = w_auth.insert[LocalTransform](
            auth_ents[i], LocalTransform(pos_list[i], Quat.identity(), Vec3(1.0, 1.0, 1.0))
        )
        _ = w_auth.insert[GlobalTransform](auth_ents[i], GlobalTransform())
        _ = w_auth.insert[PrevGlobalTransform](auth_ents[i], PrevGlobalTransform())
    assert_true(set_parent(w_auth, auth_ents[1], auth_ents[0]))
    assert_true(set_parent(w_auth, auth_ents[2], auth_ents[4]))
    assert_true(set_parent(w_auth, auth_ents[5], auth_ents[3]))
    _ = w_auth.insert[_V15BQuestCompV1](
        auth_ents[0],
        _V15BQuestCompV1(77, Float32(0.5), "Dock", _V15BInnerV1(Float32(1.0), "iron", _V15BLeafMeta(5, "pier"))),
    )
    var sc_cell = Scene("cell_10_5")
    assert_true(sc_cell.save_flscnb_file(cell_path, w_auth, sc_reg))

    var m_json = String(
        '{"format": "flint-world-grid", "version": 1, "cell_size": 100.0, "cells": ['
        '{"id": "cell_10_5", "x": 10, "z": 5, "scene": "cell_10_5.flscnb"}'
        ']}'
    )
    var m_bytes = List[UInt8](capacity=m_json.byte_length())
    for bi in range(m_json.byte_length()):
        m_bytes.append(UInt8(ord(m_json[byte=bi])))
    assert_true(write_file_durable(manifest_path, m_bytes, sync=False))

    var s_assets = AssetServer()
    _ = s_assets.watch_loose_directory(sdir)
    var streamer = WorldCellStreamer.from_manifest(s_assets, "world.json", radius=0, save_directory=save_dir)
    streamer.commit_entity_slice = 2

    var w_live = World()
    register_transform_components(w_live)
    _ = w_live.register_schema[_V15BQuestCompV1]("QuestComp", schema_version=1, min_reader_version=1)
    var wo = WorldOrigin(
        origin_x=Float64(1000.0),
        origin_y=Float64(0.0),
        origin_z=Float64(500.0),
        sector_size=Float64(1000.0),
        rebase_threshold=Float64(1000.0),
    )
    var s_jobs = JobPool()
    assert_true(s_jobs.start(2))

    # Dispatch load at focus_local=(50,0,50) -> world=(1050,0,550) -> cell (10,5), tiny time budget so only 1 slice runs!
    _ = streamer.update_async(
        w_live, sc_reg, s_assets, s_jobs,
        Vec3(Float32(50.0), Float32(0.0), Float32(50.0)),
        time_budget_ms=0.0001, wait_for_loads=False,
        origin_x=wo.origin_x, origin_z=wo.origin_z,
    )
    # Wait until worker finishes and slice 0 commits (2 entities live, commit still in progress!)
    var spins = 0
    while w_live.live_entities == 0 and spins < 200:
        os_sleep_ms(1)
        _ = streamer.update_async(
            w_live, sc_reg, s_assets, s_jobs,
            Vec3(Float32(50.0), Float32(0.0), Float32(50.0)),
            time_budget_ms=0.0001, wait_for_loads=False,
            origin_x=wo.origin_x, origin_z=wo.origin_z,
        )
        spins += 1
    assert_true(w_live.live_entities >= 2)
    assert_false(streamer.is_cell_resident("cell_10_5"), "must still be mid-commit after slice 0")
    assert_equal(streamer.pending_commits(), 1)

    # MID-COMMIT CHECK ON SLICE 0: root_0 MUST already be shifted to (10, 0, 20), and child_0 MUST already have Parent(root_0)!
    var slice0_root = streamer._pending_commits[0].members[0]
    var slice0_child = streamer._pending_commits[0].members[1]
    var r0_lt_mid = w_live.get_ptr[LocalTransform](slice0_root).value()[unsafe_offset=0].translation
    assert_true(
        abs(r0_lt_mid.x - Float32(10.0)) < Float32(1e-3) and abs(r0_lt_mid.z - Float32(20.0)) < Float32(1e-3),
        "slice 0 root must be atomically shifted to live WorldOrigin immediately on merge (#022)",
    )
    var c0_par_mid = w_live.get_ptr[Parent](slice0_child)
    assert_true(Bool(c0_par_mid) and c0_par_mid.value()[unsafe_offset=0].entity == slice0_root)
    var c0_lt_mid = w_live.get_ptr[LocalTransform](slice0_child).value()[unsafe_offset=0].translation
    assert_true(abs(c0_lt_mid.x - Float32(5.0)) < Float32(1e-3) and abs(c0_lt_mid.y - Float32(2.0)) < Float32(1e-3))

    # Advance slice 1 (child_late + root_1), STILL mid-commit!
    if streamer.pending_commits() > 0 and streamer._pending_commits[0].next_slot < 4:
        _ = streamer.update_async(
            w_live, sc_reg, s_assets, s_jobs,
            Vec3(Float32(50.0), Float32(0.0), Float32(50.0)),
            time_budget_ms=0.0001, wait_for_loads=False,
            origin_x=wo.origin_x, origin_z=wo.origin_z,
        )
    assert_false(streamer.is_cell_resident("cell_10_5"))
    var slice1_child_late = streamer._pending_commits[0].members[2]
    var slice1_root1 = streamer._pending_commits[0].members[3]
    var r1_lt_mid = w_live.get_ptr[LocalTransform](slice1_root1).value()[unsafe_offset=0].translation
    assert_true(abs(r1_lt_mid.x - Float32(30.0)) < Float32(1e-3) and abs(r1_lt_mid.z - Float32(40.0)) < Float32(1e-3))

    # Trigger MID-COMMIT WorldOrigin rebase: origin_x shifts 1000 -> 2000 while child_late still awaits root_2 in slice 2!
    var reb = wo.maybe_rebase(w_live, Vec3(Float32(1000.0), Float32(0.0), Float32(0.0)))
    assert_true(reb[0])
    assert_true(abs(wo.origin_x - Float64(2000.0)) < Float64(1e-3))

    # Finish slice 2 at the new origin (2000, 500) with focus_local=(-950, 0, 50) -> world=(1050, 0, 550)
    var fin_spins = 0
    while not streamer.is_cell_resident("cell_10_5") and fin_spins < 20:
        _ = streamer.update_async(
            w_live, sc_reg, s_assets, s_jobs,
            Vec3(Float32(-950.0), Float32(0.0), Float32(50.0)),
            time_budget_ms=0.0001, wait_for_loads=False,
            origin_x=wo.origin_x, origin_z=wo.origin_z,
        )
        fin_spins += 1
    assert_true(streamer.is_cell_resident("cell_10_5"))
    assert_equal(w_live.live_entities, 6)

    # Verify ALL 3 roots match exact world - (2000, 500), and ALL 3 children have exact Parents + untouched LocalTransforms!
    var e_r0 = streamer.resolve(w_live, "cell_10_5/root_0")
    var e_c0 = streamer.resolve(w_live, "cell_10_5/child_0")
    var e_cl = streamer.resolve(w_live, "cell_10_5/child_late")
    var e_r1 = streamer.resolve(w_live, "cell_10_5/root_1")
    var e_r2 = streamer.resolve(w_live, "cell_10_5/root_2")
    var e_c1 = streamer.resolve(w_live, "cell_10_5/child_1")
    assert_true(e_r0.valid() and e_c0.valid() and e_cl.valid() and e_r1.valid() and e_r2.valid() and e_c1.valid())

    var p_r0 = w_live.get_ptr[LocalTransform](e_r0).value()[unsafe_offset=0].translation
    var p_r1 = w_live.get_ptr[LocalTransform](e_r1).value()[unsafe_offset=0].translation
    var p_r2 = w_live.get_ptr[LocalTransform](e_r2).value()[unsafe_offset=0].translation
    assert_true(abs(p_r0.x - Float32(-990.0)) < Float32(1e-3) and abs(p_r0.z - Float32(20.0)) < Float32(1e-3))
    assert_true(abs(p_r1.x - Float32(-970.0)) < Float32(1e-3) and abs(p_r1.z - Float32(40.0)) < Float32(1e-3))
    assert_true(abs(p_r2.x - Float32(-950.0)) < Float32(1e-3) and abs(p_r2.z - Float32(60.0)) < Float32(1e-3))

    assert_equal(w_live.get_ptr[Parent](e_c0).value()[unsafe_offset=0].entity.to_bits(), e_r0.to_bits())
    assert_equal(w_live.get_ptr[Parent](e_cl).value()[unsafe_offset=0].entity.to_bits(), e_r2.to_bits())
    assert_equal(w_live.get_ptr[Parent](e_c1).value()[unsafe_offset=0].entity.to_bits(), e_r1.to_bits())
    var p_cl = w_live.get_ptr[LocalTransform](e_cl).value()[unsafe_offset=0].translation
    assert_true(
        abs(p_cl.x - Float32(3.0)) < Float32(1e-3) and abs(p_cl.y - Float32(1.0)) < Float32(1e-3),
        "child_late LocalTransform must survive mid-commit WorldOrigin rebase uncorrupted (#022)",
    )

    # Unknown bag remap in _snapshot_cell_to_staged AND full eviction save -> reload round-trip!
    var stream_unk = UnknownFieldBag()
    var unk_tag = ckpt_field_tag("future.v23e.stream_unknown")
    var unk_bytes = List[UInt8](capacity=3)
    unk_bytes.append(UInt8(0xCA))
    unk_bytes.append(UInt8(0xFE))
    unk_bytes.append(UInt8(0x23))
    stream_unk.add_raw(unk_tag, UInt8(7), unk_bytes)
    w_live.set_component_unknown_fields(e_r0, _V15BQuestCompV1.COMPONENT_ID, stream_unk)

    var snap_w = World()
    var snap_ents = List[Entity]()
    WorldCellStreamer._snapshot_cell_to_staged(
        w_live, sc_reg, streamer._resident[0].entities, snap_w, snap_ents, wo.origin_x, wo.origin_z
    )
    assert_true(
        snap_w.get_component_unknown_fields(snap_ents[0], _V15BQuestCompV1.COMPONENT_ID).has_tag(unk_tag),
        "_snapshot_cell_to_staged must remap world.component_unknown_fields onto staged entities (#022)",
    )

    # Evict cell (saves to save_dir with remapped unknown bag), flush saves, then stream cell back in!
    _ = streamer.update_async(
        w_live, sc_reg, s_assets, s_jobs,
        Vec3(Float32(5000.0), Float32(0.0), Float32(50.0)),
        time_budget_ms=0.0, wait_for_loads=True,
        origin_x=wo.origin_x, origin_z=wo.origin_z,
    )
    streamer.flush_async_saves(s_jobs)
    assert_equal(streamer.resident_count(), 0)
    assert_true(streamer.saves >= 1)

    _ = streamer.update_async(
        w_live, sc_reg, s_assets, s_jobs,
        Vec3(Float32(-950.0), Float32(0.0), Float32(50.0)),
        time_budget_ms=0.0, wait_for_loads=True,
        origin_x=wo.origin_x, origin_z=wo.origin_z,
    )
    assert_true(streamer.is_cell_resident("cell_10_5"))
    var e_r0_reload = streamer.resolve(w_live, "cell_10_5/root_0")
    assert_true(e_r0_reload.valid())
    var reloaded_unk = w_live.get_component_unknown_fields(e_r0_reload, _V15BQuestCompV1.COMPONENT_ID)
    assert_true(
        reloaded_unk.has_tag(unk_tag),
        "unknown component fields must survive full stream unload -> save -> reload round-trip (#022)",
    )
    s_jobs.stop()
    _ = remove_file(cell_path)
    _ = remove_file(manifest_path)

    # 2. (#023) Nested CKPT_TYPE_SUBRECORD `sub_unk` lossless preservation across 3 levels (Outer -> Inner -> Leaf)
    var orig_v2 = _V23EOuterV2(
        42,
        9001,
        _V23EInnerV2(
            Float32(3.5),
            777,
            _V23ELeafV2(19, "emerald_vault"),
        ),
    )
    var enc_v2 = encode_struct_tlv(orig_v2, schema_version=2, min_reader_version=1)

    # Older V1 reader decodes OuterV2 -> must preserve outer_extra, inner_bonus, AND leaf_secret inside unk_v1!
    var dec_v1 = _V23EOuterV1()
    var unk_v1 = UnknownFieldBag()
    _ = decode_struct_tlv(enc_v2, dec_v1, unk_v1, reader_version=1)
    assert_equal(dec_v1.id, 42)
    assert_true(abs(dec_v1.inner.weight - Float32(3.5)) < Float32(1e-4))
    assert_equal(dec_v1.inner.leaf.code, 19)
    assert_true(unk_v1.has_tag(schema_field_tag("outer_extra")))
    assert_true(unk_v1.has_tag(schema_field_tag("inner")))

    # Older V1 writer re-encodes with `extra_unknown=unk_v1` -> forwards nested sub_unk recursively!
    var reenc_v1 = encode_struct_tlv(dec_v1, schema_version=1, min_reader_version=1, extra_unknown=unk_v1)

    # Newer V2 reader decodes reenc_v1 -> 100% lossless recovery at EVERY nesting level!
    var restored_v2 = _V23EOuterV2()
    var unk_after = UnknownFieldBag()
    _ = decode_struct_tlv(reenc_v1, restored_v2, unk_after, reader_version=2)
    assert_equal(restored_v2.id, 42)
    assert_equal(restored_v2.outer_extra, 9001)
    assert_true(abs(restored_v2.inner.weight - Float32(3.5)) < Float32(1e-4))
    assert_equal(restored_v2.inner.inner_bonus, 777)
    assert_equal(restored_v2.inner.leaf.code, 19)
    assert_equal(restored_v2.inner.leaf.leaf_secret, "emerald_vault")
    assert_equal(unk_after.count(), 0, "all nested sub_unk fields must be re-merged with zero duplicate tags (#023)")

    # 3. (#026) _run_cvar_runtime_sync global_epoch gate skips redundant STAGE_PRE_UPDATE + STAGE_LAST syncs on idle frames
    var ep_app = EngineApp(AppConfig(title="v23e-cvar-epoch", headless=True, worker_threads=0))
    add_game_plugins(
        ep_app,
        GameRuntimeConfig(
            title="v23e-cvar-epoch",
            width=320,
            height=240,
            headless=True,
            render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        ),
    )
    ep_app.startup()
    # Frame 1: STAGE_PRE_UPDATE runs initial CVar sync (runs=1), STAGE_LAST skips (skips=1)
    ep_app.step_one_frame(Float32(1.0 / 60.0))
    ref ep_st1 = ep_app.resources.get_ptr[GamePresentStateResource]().value()[unsafe_offset=0]
    assert_equal(ep_st1.cvar_sync_runs, 1)
    assert_equal(ep_st1.cvar_sync_skips, 1)

    # Frames 2, 3, 4 (3 idle frames -> 6 _run_cvar_runtime_sync calls with unchanged global_epoch): ALL 6 skipped!
    for _ in range(3):
        ep_app.step_one_frame(Float32(1.0 / 60.0))
    ref ep_st4 = ep_app.resources.get_ptr[GamePresentStateResource]().value()[unsafe_offset=0]
    assert_equal(ep_st4.cvar_sync_runs, 1, "idle frames with unchanged global_epoch must skip CVar sync (#026)")
    assert_equal(ep_st4.cvar_sync_skips, 7)

    # Mutate a CVar -> bumps global_epoch -> Frame 5 syncs once in STAGE_PRE_UPDATE and skips in STAGE_LAST!
    ref ep_cv = ep_app.resources.get_ptr_mut[CVarRegistry]().value()[unsafe_offset=0]
    var h_sh = ep_cv.find_handle("r.shadow_resolution")
    assert_true(h_sh.valid())
    _ = ep_cv.set_int(h_sh, 1024)
    ep_app.step_one_frame(Float32(1.0 / 60.0))
    ref ep_st5 = ep_app.resources.get_ptr[GamePresentStateResource]().value()[unsafe_offset=0]
    assert_equal(ep_st5.cvar_sync_runs, 2)
    assert_equal(ep_st5.cvar_sync_skips, 8)
    assert_equal(ep_st5.applied_shadow_resolution, 1024)
    ep_app.shutdown()

    print("  [PASS] (24) v23-E: Atomic Per-Slice WorldOrigin/Parent + Unknown Remap (#022), Nested sub_unk (#023) & CVar Epoch Gate (#026)")


def main() raises:
    print("[Flint v6] Core Runtime, Cached Chunk-Slice ECS, TLS/Slab/Futex, Detmath, VFS & Wasm32 Suite")
    test_pillar1_cached_ecs_and_schedule_replace()
    test_pillar2_slab_tls_and_futex_jobpool()
    test_pillar3_async_world_stream_and_profiler()
    test_pillar4_detmath_hardening()
    test_pillar5_vfs_manifest_and_checkpoint_v2()
    test_pillar6_wasm32_sandbox_and_engine_app()
    test_pillar7_r2_core_ecs_scene_profiler_wasm_hardening()
    test_pillar8_v7_core_cvars_wasm_drain_ed25519_schema_origin()
    test_pillar9_v8_cvars_detmath_detsort_crash_origin()
    test_pillar10_v9_cutover_wasm_bridge_querycache_heap_schema_origin()
    test_pillar11_v10_parametric_detmath_dwarf_profiler_clock_sandbox()
    test_pillar12_v11c_ecs_heap_schema_crash_modhost()
    test_pillar13_v12c_ecs_foreach_flintheap_schema_hotreload_runtime()
    test_pillar14_v13c_tier1_tags_entity_epoch_trust_policy_cvars_cfg_vkb_a11y()
    test_pillar15_v14b_stamps_hoisted_ecs_lockfree_heap_cvar_writeback_mobile()
    test_pillar16_v15b_recursive_tlv_world_scene_cvar_trust_win32_macos_kits()
    test_pillar17_v16b_mobile_interruption_ime_unknown_bag_flight_recorder_cvars_trust_a11y()
    test_pillar18_v17b_console_a11y_settings_retina_mobile_wasm_glyphs()
    test_pillar19_v18b_console_concommands_utf8_settings_inputmap_hotreload()
    test_pillar20_v19b_devoverlays_autopump_utf8_caret_ios_recreate()
    test_pillar21_v20b_auto_devoverlays_and_runtime_gamepad_rumble()
    test_pillar22_v21b_dev_overlays_opt_out_and_proportional_caret()
    test_pillar23_v22g_core_scene_platform_haptics()
    test_pillar24_v23e_scene_atomic_slice_schema_sub_unk_cvar_epoch()
    print("=== ALL FLINT V6 CORE/ECS/WASM PILLARS PASSED ===")
