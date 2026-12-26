"""Flint v5 `<300 ms` Gameplay `.so` Hot-Reload Host & C-ABI Bridge (`flint.app.hot_reload`).

Provides:
- `FLINT_PLUGIN_API_VERSION` (`2`), `FLINT_PLUGIN_API_V2_MAGIC`, `FlintPluginApiV2` (with magic/version/
  `struct_size` validation, ECS/Resource/POD-schema hooks), and `FlintPluginApiV1` (opt-in compat).
- `PodFieldDesc`, `PodComponentSchema`, and `PodSchemaRegistryResource` for runtime gameplay POD schemas
  marshaled by value across the `.so` boundary (zero guest heap/function pointers in host `World`).
- `HotReloadHost`: loads, steps, hot-swaps, and unloads `.so` plugins via `dl_open` / `dl_sym` /
  `dl_close` while keeping `World` and `Resources` 100% intact across reloads.
"""
from std.atomic import Atomic, Ordering
from std.collections import List
from std.ffi import external_call, _Global
from std.math import isfinite, max
from std.sys import get_defined_string, size_of
from std.sys.info import CompilationTarget
from flint.core.crash import elf_build_id
from flint.core.memory import _mmap_anon, _OS_PAGE_BYTES
from flint.core.schema import (
    CKPT_TYPE_BYTES,
    CKPT_TYPE_I64,
    CKPT_TYPE_STRING,
    CKPT_V2_MAGIC,
    POD_FIELD_BOOL,
    POD_FIELD_COLOR_RGB,
    POD_FIELD_F32,
    POD_FIELD_INT,
    POD_FIELD_QUAT,
    POD_FIELD_STRING,
    POD_FIELD_VEC3,
    POD_SCHEMA_BLOB_FOURCC,
    PodComponentSchema,
    PodFieldDesc,
    SchemaTlvReader,
    SchemaTlvWriter,
    TypeTreeSchema,
    UnknownFieldBag,
    schema_tag,
)
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.core.jobs import JobPool
from flint.ecs.world import (
    BitSet256,
    ComponentBitSet,
    Entity,
    ParallelCommands,
    STORAGE_SPARSE,
    STORAGE_TABLE,
    World,
    comp_hash64,
    comp_hash64_str,
)
from flint.app.engine_app import (
    FrameTime,
    PodSchemaRegistryResource,
    Resource,
    Resources,
    Schedule,
)
from flint.net.crypto import sha256
from flint.net.kex import ed25519_sign, ed25519_verify
from flint.platform.dynlib import dl_open, dl_sym, dl_close, dl_error, RTLD_NOW, RTLD_LOCAL
from flint.platform.os import (
    libc_errno,
    close_fd,
    env_now,
    file_size,
    get_time,
    open_path_fd,
    open_read,
    read_bytes,
    real_path,
    remove_file,
    rename_file,
    write_file_durable,
)

comptime FLINT_PLUGIN_API_VERSION: UInt32 = 2
comptime FLINT_PLUGIN_API_V2_MAGIC: UInt32 = 0x32415046  # "FPA2"
# Compile-time pinned Ed25519 public key for packaged/release hot-reload verification (-D FLINT_EMBEDDED_PLUGIN_PUBKEY=...) (#025).
comptime FLINT_EMBEDDED_PLUGIN_PUBKEY = get_defined_string["FLINT_EMBEDDED_PLUGIN_PUBKEY", ""]()


# Host C-ABI vtable function pointer types
comptime ApiSpawnEmptyFn = def(Int) thin abi("C") -> UInt64
comptime ApiDespawnFn = def(Int, UInt64) thin abi("C") -> Int32
comptime ApiIsAliveFn = def(Int, UInt64) thin abi("C") -> Int32
comptime ApiEntityCountFn = def(Int) thin abi("C") -> Int
comptime ApiRegisterCompFn = def(Int, UInt64, Int, Int, Int) thin abi("C") -> Int
comptime ApiInsertCompFn = def(Int, UInt64, Int, Int) thin abi("C") -> Int32
comptime ApiGetCompMutFn = def(Int, UInt64, Int) thin abi("C") -> Int
comptime ApiGuestRowCb = def(UInt64, Int, Float32) thin abi("C") -> None
comptime ApiForEach1Fn = def(Int, Int, ApiGuestRowCb, Float32) thin abi("C") -> Int
comptime ApiUpsertResFn = def(Int, UInt64, Int, Int) thin abi("C") -> Int
comptime ApiGetResFn = def(Int, UInt64) thin abi("C") -> Int
comptime ApiGetCompFn = def(Int, UInt64, Int) thin abi("C") -> Int
comptime ApiHasCompFn = def(Int, UInt64, Int) thin abi("C") -> Int32
comptime ApiRemoveCompFn = def(Int, UInt64, Int) thin abi("C") -> Int32
comptime ApiRegisterPodSchemaFn = def(Int, Int, Int, Int) thin abi("C") -> Int

def _sym_to_fn[FnT: ImplicitlyCopyable & Deinitable](sym_addr: Int) -> FnT:
    var slot = sym_addr
    return Pointer(to=slot).unsafe_bitcast[FnT]()[unsafe_offset=0]
comptime GuestApiVersionFn = def() thin abi("C") -> UInt32
comptime GuestOnLoadFn = def(Int, Int, Int, Int32) thin abi("C") -> Int32
comptime GuestOnStepFn = def(Int, Int, Int, Float32) thin abi("C") -> Int32
comptime GuestOnUnloadFn = def(Int, Int, Int, Int32) thin abi("C") -> None


# ---------------------------------------------------------------------------
# Host-side C-ABI Implementations (all code pages permanently resident in host)
# ---------------------------------------------------------------------------

def _host_spawn_empty(world_addr: Int) abi("C") -> UInt64:
    ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    return world.spawn_empty().to_bits()


def _host_despawn(world_addr: Int, entity_bits: UInt64) abi("C") -> Int32:
    ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    return Int32(1) if world.despawn(Entity.from_bits(entity_bits)) else Int32(0)


def _host_is_alive(world_addr: Int, entity_bits: UInt64) abi("C") -> Int32:
    ref world = Pointer[World, ImmAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    return Int32(1) if world.is_alive(Entity.from_bits(entity_bits)) else Int32(0)


def _host_entity_count(world_addr: Int) abi("C") -> Int:
    ref world = Pointer[World, ImmAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    return world.entity_count()


def _host_register_comp(
    world_addr: Int, comp_hash: UInt64, byte_size: Int, alignment: Int, storage_mode: Int
) abi("C") -> Int:
    ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    return world.register_pod_component(comp_hash, byte_size, alignment, storage_mode)


def _host_insert_comp(world_addr: Int, entity_bits: UInt64, tid: Int, src_ptr: Int) abi("C") -> Int32:
    ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    return Int32(1) if world.insert_raw_pod(Entity.from_bits(entity_bits), tid, src_ptr) else Int32(0)


def _host_get_comp(world_addr: Int, entity_bits: UInt64, tid: Int) abi("C") -> Int:
    ref world = Pointer[World, ImmAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    return world.get_raw_ptr(Entity.from_bits(entity_bits), tid)


def _host_get_comp_mut(world_addr: Int, entity_bits: UInt64, tid: Int) abi("C") -> Int:
    ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    return world.get_raw_ptr_mut(Entity.from_bits(entity_bits), tid)


def _host_has_comp(world_addr: Int, entity_bits: UInt64, tid: Int) abi("C") -> Int32:
    ref world = Pointer[World, ImmAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    return Int32(1) if world.has_by_type_id(Entity.from_bits(entity_bits), tid) else Int32(0)


def _host_remove_comp(world_addr: Int, entity_bits: UInt64, tid: Int) abi("C") -> Int32:
    ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    return Int32(1) if world.remove_by_type_id(Entity.from_bits(entity_bits), tid) else Int32(0)


def _host_for_each1(world_addr: Int, tid: Int, cb: ApiGuestRowCb, dt: Float32) abi("C") -> Int:
    ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    if tid < 0 or tid >= len(world.components):
        return 0
    var mask = BitSet256().with_bit(tid)
    var ents = world.query_entities(mask)
    for i in range(len(ents)):
        var e = ents[i]
        var ptr = world.get_raw_ptr_mut(e, tid)
        if ptr != 0:
            cb(e.to_bits(), ptr, dt)
    return len(ents)


def _host_upsert_res(res_addr: Int, res_id: UInt64, byte_size: Int, src_ptr: Int) abi("C") -> Int:
    ref res = Pointer[Resources, MutAnyOrigin](unsafe_from_address=res_addr)[unsafe_offset=0]
    var idx = res.find_index(res_id)
    if idx >= 0 and not res.slots[idx].is_pod:
        return 0  # an owning engine resource cannot be replaced with guest POD bytes
    return res.insert_pod_raw(res_id, byte_size, src_ptr)


def _host_get_res(res_addr: Int, res_id: UInt64) abi("C") -> Int:
    ref res = Pointer[Resources, ImmAnyOrigin](unsafe_from_address=res_addr)[unsafe_offset=0]
    var idx = res.find_index(res_id)
    if res.gameplay_load_active and idx >= 0 and not res.slots[idx].is_pod:
        return 0  # candidate initialization may mutate only checkpointed resource values
    return res.get_raw_ptr(res_id)


def _host_register_pod_schema(
    world_addr: Int, res_addr: Int, bytes_ptr: Int, bytes_len: Int
) abi("C") -> Int:
    if world_addr == 0 or bytes_ptr == 0 or bytes_len <= 0 or bytes_len > (1 << 20):
        return -1
    var buf = List[UInt8](capacity=bytes_len)
    buf.resize(unsafe_uninit_length=bytes_len)
    var src = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=bytes_ptr)
    for bi in range(bytes_len):
        buf[bi] = src[unsafe_offset=bi]
    try:
        var schema: PodComponentSchema
        var unknown_bag = UnknownFieldBag()
        var is_tlv = (
            bytes_len >= 4
            and (
                UInt32(buf[0])
                | (UInt32(buf[1]) << 8)
                | (UInt32(buf[2]) << 16)
                | (UInt32(buf[3]) << 24)
            )
            == CKPT_V2_MAGIC
        )
        if is_tlv:
            schema = PodComponentSchema.decode_tlv(buf, unknown_bag)
        else:
            schema = PodComponentSchema.decode_bytes(buf^)
        ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
        if res_addr != 0:
            ref res = Pointer[Resources, MutAnyOrigin](unsafe_from_address=res_addr)[unsafe_offset=0]
            if not res.has[PodSchemaRegistryResource]():
                res.insert[PodSchemaRegistryResource](PodSchemaRegistryResource())
            var reg_ptr = res.get_ptr_mut[PodSchemaRegistryResource]()
            if not reg_ptr:
                return -1
            var tid = reg_ptr.value()[unsafe_offset=0].migrate_schema_in_world(world, schema)
            if tid >= 0 and unknown_bag.count() > 0:
                reg_ptr.value()[unsafe_offset=0].set_unknown_bag(schema.name, unknown_bag)
            return tid
        return world.register_pod_component(
            schema.component_hash, schema.byte_size, schema.alignment, schema.storage_mode
        )
    except:
        return -1


@fieldwise_init
struct FlintPluginApiV1(Copyable, ImplicitlyCopyable, Movable):
    """Legacy C-ABI v1 host table for opt-in `allow_v1=True` compatibility."""
    var abi_version: UInt64
    var spawn_empty: ApiSpawnEmptyFn
    var despawn: ApiDespawnFn
    var is_alive: ApiIsAliveFn
    var entity_count: ApiEntityCountFn
    var register_pod_component: ApiRegisterCompFn
    var insert_raw_pod: ApiInsertCompFn
    var get_raw_ptr_mut: ApiGetCompMutFn
    var for_each_pod1: ApiForEach1Fn
    var upsert_pod_resource: ApiUpsertResFn
    var get_resource_ptr: ApiGetResFn

    def __init__(out self):
        self.abi_version = UInt64(1)
        self.spawn_empty = _host_spawn_empty
        self.despawn = _host_despawn
        self.is_alive = _host_is_alive
        self.entity_count = _host_entity_count
        self.register_pod_component = _host_register_comp
        self.insert_raw_pod = _host_insert_comp
        self.get_raw_ptr_mut = _host_get_comp_mut
        self.for_each_pod1 = _host_for_each1
        self.upsert_pod_resource = _host_upsert_res
        self.get_resource_ptr = _host_get_res


@no_inline
def _invoke_register_pod_schema(
    fn_ptr: ApiRegisterPodSchemaFn, world_addr: Int, res_addr: Int, var data: List[UInt8]
) -> Int:
    var tid = fn_ptr(world_addr, res_addr, Int(data.unsafe_ptr()), len(data))
    data.clear()
    return tid


@fieldwise_init
struct FlintPluginApiV2(Copyable, ImplicitlyCopyable, Movable):
    """Validated C-ABI v2 host table passed to hot-reloadable `.so` gameplay plugins."""
    var magic: UInt32
    var version: UInt32
    var struct_size: UInt64
    var spawn_empty: ApiSpawnEmptyFn
    var despawn: ApiDespawnFn
    var is_alive: ApiIsAliveFn
    var entity_count: ApiEntityCountFn
    var register_pod_component: ApiRegisterCompFn
    var insert_raw_pod: ApiInsertCompFn
    var get_raw_ptr_mut: ApiGetCompMutFn
    var for_each_pod1: ApiForEach1Fn
    var upsert_pod_resource: ApiUpsertResFn
    var get_resource_ptr: ApiGetResFn
    var get_raw_ptr: ApiGetCompFn
    var has_component: ApiHasCompFn
    var remove_component: ApiRemoveCompFn
    var register_pod_schema: ApiRegisterPodSchemaFn

    def __init__(out self):
        self.magic = FLINT_PLUGIN_API_V2_MAGIC
        self.version = FLINT_PLUGIN_API_VERSION
        self.struct_size = UInt64(size_of[Self]())
        self.spawn_empty = _host_spawn_empty
        self.despawn = _host_despawn
        self.is_alive = _host_is_alive
        self.entity_count = _host_entity_count
        self.register_pod_component = _host_register_comp
        self.insert_raw_pod = _host_insert_comp
        self.get_raw_ptr_mut = _host_get_comp_mut
        self.for_each_pod1 = _host_for_each1
        self.upsert_pod_resource = _host_upsert_res
        self.get_resource_ptr = _host_get_res
        self.get_raw_ptr = _host_get_comp
        self.has_component = _host_has_comp
        self.remove_component = _host_remove_comp
        self.register_pod_schema = _host_register_pod_schema

    @always_inline
    def is_valid(self) -> Bool:
        return (
            self.magic == FLINT_PLUGIN_API_V2_MAGIC
            and self.version == FLINT_PLUGIN_API_VERSION
            and Int(self.struct_size) == size_of[Self]()
        )

    def register_schema(self, world_addr: Int, res_addr: Int, schema: PodComponentSchema) -> Int:
        return _invoke_register_pod_schema(
            self.register_pod_schema, world_addr, res_addr, schema.encode_bytes()
        )

    def register_schema_in(
        self, mut world: World, mut res: Resources, schema: PodComponentSchema
    ) -> Int:
        var tid = self.register_schema(Int(Pointer(to=world)), Int(Pointer(to=res)), schema)
        world.keep_alive()
        _ = res.find_index(0)
        return tid


comptime _HR_O_WRONLY: Int32 = 1
comptime _HR_O_CREAT: Int32 = 0x200 if CompilationTarget.is_macos() else 0o100
comptime _HR_O_EXCL: Int32 = 0x800 if CompilationTarget.is_macos() else 0o200
comptime _HR_O_CLOEXEC: Int32 = 0x1000000 if CompilationTarget.is_macos() else 0o2000000
comptime _HR_LINUX_O_NOFOLLOW: Int32 = 0o400000 if CompilationTarget.is_x86() else 0o100000
comptime _HR_O_NOFOLLOW: Int32 = 0x100 if CompilationTarget.is_macos() else _HR_LINUX_O_NOFOLLOW
comptime _HR_STAT_MODE_OFF: Int = 4 if CompilationTarget.is_macos() else (24 if CompilationTarget.is_x86() else 16)
comptime _HR_STAT_UID_OFF: Int = 16 if CompilationTarget.is_macos() else (28 if CompilationTarget.is_x86() else 24)
comptime _HR_S_IFMT: UInt32 = 0o170000
comptime _HR_S_IFDIR: UInt32 = 0o040000


def _lstat_mode_uid(path: String) -> Tuple[Bool, UInt32, UInt32]:
    if path.byte_length() == 0:
        return (False, UInt32(0), UInt32(0))
    var owned = path
    var buf = List[UInt8](length=256, fill=0)
    if external_call["lstat", Int32](owned.as_c_string_span(), buf.unsafe_ptr()) != 0:
        _ = len(buf)
        return (False, UInt32(0), UInt32(0))
    var base = Int(buf.unsafe_ptr())
    var mode: UInt32
    comptime if CompilationTarget.is_macos():
        mode = UInt32(Pointer[UInt16, ImmAnyOrigin](unsafe_from_address=base + _HR_STAT_MODE_OFF)[unsafe_offset=0])
    else:
        mode = Pointer[UInt32, ImmAnyOrigin](unsafe_from_address=base + _HR_STAT_MODE_OFF)[unsafe_offset=0]
    var uid = Pointer[UInt32, ImmAnyOrigin](unsafe_from_address=base + _HR_STAT_UID_OFF)[unsafe_offset=0]
    _ = len(buf)
    return (True, mode, uid)


def _is_private_dir(path: String, my_uid: UInt32) -> Bool:
    var st = _lstat_mode_uid(path)
    if not st[0]:
        return False
    return (st[1] & _HR_S_IFMT) == _HR_S_IFDIR and st[2] == my_uid and (st[1] & UInt32(0o077)) == UInt32(0)


def _mkdir_dir_if_missing(path: String, mode: Int32) -> Bool:
    var owned = path
    comptime cwd: Int32 = -2 if CompilationTarget.is_macos() else -100
    var rc = external_call["mkdirat", Int32](cwd, owned.as_c_string_span(), mode)
    if rc == 0:
        return True
    return Int(libc_errno()) == 17  # EEXIST


def _ensure_private_dir(path: String, my_uid: UInt32) -> Bool:
    if not _mkdir_dir_if_missing(path, Int32(0o700)):
        return False
    var st = _lstat_mode_uid(path)
    if not st[0] or (st[1] & _HR_S_IFMT) != _HR_S_IFDIR or st[2] != my_uid:
        return False
    if (st[1] & UInt32(0o077)) != UInt32(0) or (st[1] & UInt32(0o700)) != UInt32(0o700):
        var owned = path
        if external_call["chmod", Int32](owned.as_c_string_span(), UInt32(0o700)) != 0:
            return False
    return _is_private_dir(path, my_uid)


def _strip_trailing_slash(path: String) -> String:
    var cur = path
    while cur.byte_length() > 1 and cur.endswith("/"):
        var trimmed = String(cur[byte=0 : cur.byte_length() - 1])
        cur = trimmed^
    return cur^


def _ensure_private_hotreload_dir() -> String:
    """Returns a verified `0700` user-private staging directory (`$XDG_RUNTIME_DIR/flint-<uid>/hotreload`
    or `$HOME/.cache/flint/hotreload`, never world-writable `/tmp`)."""
    var my_uid = external_call["getuid", UInt32]()
    var xdg = _strip_trailing_slash(env_now("XDG_RUNTIME_DIR"))
    if xdg.byte_length() > 1 and xdg.startswith("/") and xdg != "/tmp" and not xdg.startswith("/tmp/"):
        var xst = _lstat_mode_uid(xdg)
        if xst[0] and (xst[1] & _HR_S_IFMT) == _HR_S_IFDIR:
            var parent = xdg + "/flint-" + String(Int(my_uid))
            var leaf = parent + "/hotreload"
            if _ensure_private_dir(parent, my_uid) and _ensure_private_dir(leaf, my_uid):
                return leaf^
    var home = _strip_trailing_slash(env_now("HOME"))
    if home.byte_length() > 1 and home.startswith("/") and home != "/tmp" and not home.startswith("/tmp/"):
        var hst = _lstat_mode_uid(home)
        if hst[0] and (hst[1] & _HR_S_IFMT) == _HR_S_IFDIR:
            var cache = home + "/.cache"
            if _mkdir_dir_if_missing(cache, Int32(0o700)):
                var cst = _lstat_mode_uid(cache)
                if cst[0] and (cst[1] & _HR_S_IFMT) == _HR_S_IFDIR:
                    var parent = cache + "/flint"
                    var leaf = parent + "/hotreload"
                    if _ensure_private_dir(parent, my_uid) and _ensure_private_dir(leaf, my_uid):
                        return leaf^
    return String("")


def _sanitize_stage_basename(raw_prefix: String) -> String:
    var slash = raw_prefix.rfind("/").or_else(-1)
    var name = String(raw_prefix[byte=slash + 1 : raw_prefix.byte_length()]) if slash >= 0 else raw_prefix
    if name.byte_length() == 0 or name == "." or name == ".." or name.find("..").or_else(-1) >= 0:
        return String("flint-hotreload-gen")
    return name^


def _resolve_safe_stage_prefix(raw_prefix: String) -> String:
    var my_uid = external_call["getuid", UInt32]()
    if raw_prefix.byte_length() > 0 and raw_prefix != "/tmp" and not raw_prefix.startswith("/tmp/"):
        var slash = raw_prefix.rfind("/").or_else(-1)
        if slash > 0:
            var parent = String(raw_prefix[byte=0:slash])
            if _is_private_dir(parent, my_uid):
                return raw_prefix
    var priv_dir = _ensure_private_hotreload_dir()
    if priv_dir.byte_length() == 0:
        return String("")
    return priv_dir + "/" + _sanitize_stage_basename(raw_prefix)


def _copy_file_fast(src_path: String, dst_path: String, mut build_id: String) -> Bool:
    var rfd = open_read(src_path)
    if rfd < 0:
        return False
    var wfd = open_path_fd(
        dst_path,
        _HR_O_WRONLY | _HR_O_CREAT | _HR_O_EXCL | _HR_O_NOFOLLOW | _HR_O_CLOEXEC,
        Int32(0o700),
    )
    if wfd < 0:
        close_fd(rfd)
        return False
    var buf = List[UInt8](length=65536, fill=0)
    var ok = True
    var first_block = True
    while True:
        var n = Int(external_call["read", Int64](Int32(rfd), buf.unsafe_ptr(), Int64(65536)))
        if n < 0:
            ok = False
            break
        if n == 0:
            break
        if first_block:
            # Native Linux toolchains place the GNU build-ID note in the first
            # load segment. Preserve that identity in the crash report's maps.
            build_id = elf_build_id(buf)
            first_block = False
        var off = 0
        while off < n:
            var w = Int(
                external_call["write", Int64](Int32(wfd), buf.unsafe_ptr().unsafe_offset(off), Int64(n - off))
            )
            if w <= 0:
                ok = False
                break
            off += w
        if not ok:
            break
    if ok:
        if external_call["fchmod", Int32](Int32(wfd), UInt32(0o700)) != 0:
            ok = False
    buf.clear()
    close_fd(wfd)
    close_fd(rfd)
    return ok


# ---------------------------------------------------------------------------
# Move-Safe, Generation-Validated Schedule Dispatch Table for HotReloadHost
# ---------------------------------------------------------------------------
# Each slot (4 x Int64 = 32 bytes): [lib_handle, fn_on_step, active_api_addr, generation_and_inuse]
# Packed ctx token: (slot_idx << 32) | gen (gen >= 1). Immune to HotReloadHost moves and UAF!
comptime _HR_DISPATCH_MAX_SLOTS: Int = 128
comptime _HR_SLOT_STRIDE_WORDS: Int = 4
comptime _HR_W_LIB: Int = 0
comptime _HR_W_STEP: Int = 1
comptime _HR_W_API: Int = 2
comptime _HR_W_GEN: Int = 3


def _init_hr_dispatch_table() -> Int:
    return _mmap_anon(_OS_PAGE_BYTES)  # 4096B = 128 * 32B


comptime _HR_DISPATCH_TABLE_GLOBAL = _Global["FLINT_HR_DISPATCH_TABLE_V6", _init_hr_dispatch_table]


@always_inline
def _hr_dispatch_base() -> Int:
    try:
        return _HR_DISPATCH_TABLE_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
    except:
        return 0


@always_inline
def _hr_slot_word(base: Int, slot: Int, field: Int) -> Pointer[Atomic[Int64], MutAnyOrigin]:
    return Pointer[Atomic[Int64], MutAnyOrigin](
        unsafe_from_address=base + (slot * _HR_SLOT_STRIDE_WORDS + field) * 8
    )


def _hr_alloc_dispatch_slot() -> Tuple[Int, Int64]:
    var base = _hr_dispatch_base()
    if base == 0:
        return (-1, Int64(0))
    for slot in range(_HR_DISPATCH_MAX_SLOTS):
        var gw = _hr_slot_word(base, slot, _HR_W_GEN)
        var cur = gw[unsafe_offset=0].load[ordering=Ordering.acquire]()
        # Even gen = free; odd gen = in-use (gen >= 1)
        if (cur & 1) == 0:
            var next_gen = cur + 1
            if gw[unsafe_offset=0].compare_exchange[
                failure_ordering=Ordering.relaxed, success_ordering=Ordering.sequential
            ](cur, next_gen):
                _hr_slot_word(base, slot, _HR_W_LIB)[unsafe_offset=0].store[ordering=Ordering.release](0)
                _hr_slot_word(base, slot, _HR_W_STEP)[unsafe_offset=0].store[ordering=Ordering.release](0)
                _hr_slot_word(base, slot, _HR_W_API)[unsafe_offset=0].store[ordering=Ordering.release](0)
                return (slot, next_gen)
    return (-1, Int64(0))


def _hr_update_dispatch_slot(slot: Int, gen: Int64, lib_handle: Int, fn_on_step: Int, api_addr: Int):
    if slot < 0 or slot >= _HR_DISPATCH_MAX_SLOTS or gen <= 0:
        return
    var base = _hr_dispatch_base()
    if base == 0:
        return
    if _hr_slot_word(base, slot, _HR_W_GEN)[unsafe_offset=0].load[ordering=Ordering.acquire]() != gen:
        return
    _hr_slot_word(base, slot, _HR_W_API)[unsafe_offset=0].store[ordering=Ordering.release](Int64(api_addr))
    _hr_slot_word(base, slot, _HR_W_STEP)[unsafe_offset=0].store[ordering=Ordering.release](Int64(fn_on_step))
    _hr_slot_word(base, slot, _HR_W_LIB)[unsafe_offset=0].store[ordering=Ordering.release](Int64(lib_handle))


def _hr_release_dispatch_slot(slot: Int, gen: Int64):
    if slot < 0 or slot >= _HR_DISPATCH_MAX_SLOTS or gen <= 0:
        return
    var base = _hr_dispatch_base()
    if base == 0:
        return
    var gw = _hr_slot_word(base, slot, _HR_W_GEN)
    if gw[unsafe_offset=0].load[ordering=Ordering.acquire]() == gen:
        _hr_slot_word(base, slot, _HR_W_LIB)[unsafe_offset=0].store[ordering=Ordering.release](0)
        _hr_slot_word(base, slot, _HR_W_STEP)[unsafe_offset=0].store[ordering=Ordering.release](0)
        _hr_slot_word(base, slot, _HR_W_API)[unsafe_offset=0].store[ordering=Ordering.release](0)
        # Advance to next even generation so any stale Schedule token fails generation check cleanly.
        gw[unsafe_offset=0].store[ordering=Ordering.release](gen + 1)


def _hr_hex_nibble(b: UInt8) -> Int:
    if b >= 48 and b <= 57:
        return Int(b - 48)
    if b >= 97 and b <= 102:
        return Int(b - 97 + 10)
    if b >= 65 and b <= 70:
        return Int(b - 65 + 10)
    return -1


def _hr_hex_decode(hex_str: String) -> Tuple[Bool, List[UInt8]]:
    var s = String(hex_str.strip())
    if s.startswith("ed25519:"):
        var trimmed = String(s[byte=8:])
        s = trimmed^
    var raw = s.as_bytes()
    if len(raw) == 0 or (len(raw) & 1) != 0:
        return (False, List[UInt8]())
    var out = List[UInt8](capacity=len(raw) // 2)
    for i in range(0, len(raw), 2):
        var hi = _hr_hex_nibble(raw[i])
        var lo = _hr_hex_nibble(raw[i + 1])
        if hi < 0 or lo < 0:
            return (False, List[UInt8]())
        out.append(UInt8((hi << 4) | lo))
    return (True, out^)


def _hr_hex_encode(data: List[UInt8]) -> String:
    var hex = "0123456789abcdef".as_bytes()
    var out = List[UInt8](capacity=len(data) * 2)
    for i in range(len(data)):
        var b = Int(data[i])
        out.append(hex[(b >> 4) & 0xF])
        out.append(hex[b & 0xF])
    return String(unsafe_from_utf8=out)


def _normalize_canon_separators(path: String) -> String:
    """Normalizes path separators (`\\` -> `/`) for cross-OS canonical prefix comparisons."""
    var raw = path.as_bytes()
    var out = List[UInt8](capacity=len(raw))
    for i in range(len(raw)):
        var b = raw[i]
        out.append(UInt8(47) if b == UInt8(92) else b)
    return String(unsafe_from_utf8=out)


def _canonicalize_path(path: String) -> String:
    """Resolves `path` to a canonical symlink-free absolute path (empty on failure, fail-closed).

    - Linux/macOS: POSIX `realpath(3)`.
    - Windows: Win32 `GetFullPathNameW` + `GetFileAttributesW` via `flint.platform.os.real_path`,
      with `\\` normalized to `/` for uniform root-containment checks (#025).
    """
    if path.byte_length() == 0:
        return String()
    comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
        var owned = path
        var buf = List[UInt8](length=4096, fill=0)
        var res = external_call["realpath", Int](owned.as_c_string_span(), buf.unsafe_ptr())
        if res == 0:
            _ = len(buf)
            return String()
        var n = 0
        while n < 4095 and buf[n] != 0:
            n += 1
        var out = List[UInt8](capacity=n)
        for i in range(n):
            out.append(buf[i])
        return String(unsafe_from_utf8=out)
    else:
        # Windows: fail-closed Win32 GetFullPathNameW + GetFileAttributesW resolution.
        var rp = real_path(path)
        if not rp[0] or rp[1].byte_length() == 0:
            return String()
        return _normalize_canon_separators(rp[1])


def _hr_canonical_path(path: String) -> String:
    """Canonical path resolver delegating to `_canonicalize_path` (POSIX `realpath` / Win32 `GetFullPathNameW`)."""
    return _canonicalize_path(path)


def _hr_path_within_root(canon_path: String, canon_root: String) -> Bool:
    """Returns True iff canonical `canon_path` lies strictly within canonical `canon_root`."""
    if canon_path.byte_length() == 0 or canon_root.byte_length() == 0:
        return False
    var p = _normalize_canon_separators(canon_path)
    var root = _normalize_canon_separators(canon_root)
    if root == "/":
        return p.startswith("/")
    while root.byte_length() > 1 and root.endswith("/"):
        var trimmed_root = String(root[byte=0 : root.byte_length() - 1])
        root = trimmed_root^
    if p == root:
        return True
    if not p.startswith(root):
        return False
    return p.byte_length() > root.byte_length() and p.as_bytes()[root.byte_length()] == 47


def hot_reload_library_sha256(so_bytes: List[UInt8]) -> List[UInt8]:
    """Computes the 32-byte FIPS 180-4 SHA-256 digest over a hot-reload `.so` payload (#025)."""
    return sha256(so_bytes)


def sign_hot_reload_library(so_path: String, ed25519_seed_hex: String) -> Bool:
    """Signs `sha256(so_path)` with RFC 8032 Ed25519 and writes `so_path + ".sig"` (#025)."""
    var raw = read_bytes(so_path)
    if len(raw) == 0:
        return False
    var seed_dec = _hr_hex_decode(ed25519_seed_hex)
    if not seed_dec[0] or len(seed_dec[1]) != 32:
        return False
    var digest = hot_reload_library_sha256(raw)
    var sig = ed25519_sign(seed_dec[1], digest)
    if len(sig) != 64:
        return False
    var sig_text = "ed25519:" + _hr_hex_encode(sig) + "\n"
    var sig_bytes = List[UInt8](capacity=sig_text.byte_length())
    for b in sig_text.as_bytes():
        sig_bytes.append(b)
    return write_file_durable(so_path + ".sig", sig_bytes, sync=False)


struct HotReloadTrustPolicy(Copyable, Movable):
    """Fail-closed trust policy for `HotReloadHost.load_or_reload` (#025).

    Enforces:
    - `trusted_roots`: canonical (`realpath`) directory allowlist rejecting symlinks/escapes outside roots.
    - Optional Ed25519 `.sig` signature verification via `flint.net.kex.ed25519_verify` over the
      staged `.so`'s SHA-256 digest (eliminating TOCTOU between verification and `dl_open`).
    """
    var enabled: Bool
    var trusted_roots: List[String]
    var require_signature: Bool
    var ed25519_public_key_hex: String

    def __init__(
        out self,
        enabled: Bool = False,
        trusted_roots: List[String] = List[String](),
        require_signature: Bool = False,
        ed25519_public_key_hex: String = "",
    ):
        self.enabled = enabled
        self.trusted_roots = trusted_roots.copy()
        self.require_signature = require_signature
        self.ed25519_public_key_hex = ed25519_public_key_hex

    def __init__(out self, *, copy: Self):
        self.enabled = copy.enabled
        self.trusted_roots = copy.trusted_roots.copy()
        self.require_signature = copy.require_signature
        self.ed25519_public_key_hex = copy.ed25519_public_key_hex

    @staticmethod
    def workspace_default(
        root: String,
        require_sig: Bool = True,
        ed25519_public_key_hex: String = "",
        dev_mode: Bool = False,
    ) -> Self:
        """Creates a fail-closed workspace trust policy allowing plugins strictly inside `root` (#025).

        In strict/non-dev mode (`dev_mode=False`, default), refuses to implicitly trust `"."`,
        `"./"`, `".."`, or empty roots, and defaults `require_sig=True` (fail-closed for
        release/production builds). Pass `dev_mode=True, require_sig=False` explicitly for local
        unsigned workspace iteration.
        """
        var pol = Self(
            enabled=True,
            trusted_roots=List[String](),
            require_signature=require_sig,
            ed25519_public_key_hex=ed25519_public_key_hex,
        )
        var clean = _strip_trailing_slash(String(root.strip()))
        var is_ambiguous_rel = (
            clean.byte_length() == 0
            or clean == "."
            or clean == ".."
            or clean.startswith("../")
        )
        if clean.byte_length() > 0 and (dev_mode or not is_ambiguous_rel):
            pol.add_trusted_root(clean)
        return pol^

    @staticmethod
    def release_default(
        root: String,
        ed25519_public_key_hex: String = "",
    ) -> Self:
        """Fail-closed release/production trust policy (`require_signature=True`, never trusts `"."`)."""
        return Self.workspace_default(
            root,
            require_sig=True,
            ed25519_public_key_hex=ed25519_public_key_hex,
            dev_mode=False,
        )

    def add_trusted_root(mut self, root_dir: String):
        if root_dir.byte_length() > 0:
            self.trusted_roots.append(root_dir)
            self.enabled = True

    def add_standard_plugin_roots(mut self, base_dir: String = "."):
        """Adds standard game plugin subdirectories (`build`, `lib`, `plugins`, `bin`,
        `Contents/Frameworks`) relative to `base_dir` without widening trust to `"."` (#025)."""
        var clean = _strip_trailing_slash(String(base_dir.strip()))
        var use_prefix = clean.byte_length() > 0 and clean != "."
        for sub in [
            String("build"),
            String("lib"),
            String("plugins"),
            String("bin"),
            String("Contents/Frameworks"),
        ]:
            var full = (clean + "/" + sub) if use_prefix else sub
            var exists = False
            for i in range(len(self.trusted_roots)):
                if self.trusted_roots[i] == full:
                    exists = True
                    break
            if not exists:
                self.add_trusted_root(full)

    def is_enforced(self) -> Bool:
        return (
            self.enabled
            or len(self.trusted_roots) > 0
            or self.require_signature
            or self.ed25519_public_key_hex.byte_length() > 0
        )

    def requires_sig_check(self) -> Bool:
        return self.require_signature or self.ed25519_public_key_hex.byte_length() > 0

    def verify_source_path(self, so_path: String) -> Tuple[Bool, String]:
        """Fail-closed canonical path allowlist check against `trusted_roots`."""
        if not self.enabled and len(self.trusted_roots) == 0:
            return (True, String())
        if len(self.trusted_roots) == 0:
            return (False, "hot-reload trust policy enabled with empty trusted_roots (fail-closed)")
        var canon_so = _hr_canonical_path(so_path)
        if canon_so.byte_length() == 0:
            return (False, "hot-reload trust policy: failed to canonicalize plugin path: " + so_path)
        for i in range(len(self.trusted_roots)):
            var canon_root = _hr_canonical_path(self.trusted_roots[i])
            if canon_root.byte_length() > 0 and _hr_path_within_root(canon_so, canon_root):
                return (True, String())
        return (False, "hot-reload plugin outside trusted_roots: " + canon_so)

    def verify_staged_signature(self, so_path: String, staged_path: String) -> Tuple[Bool, String]:
        """Fail-closed RFC 8032 Ed25519 verification of `so_path + '.sig'` over `sha256(staged_path)`."""
        if not self.requires_sig_check():
            return (True, String())
        var pub_dec = _hr_hex_decode(self.ed25519_public_key_hex)
        if not pub_dec[0] or len(pub_dec[1]) != 32:
            return (False, "hot-reload trust policy: missing or invalid Ed25519 public key")
        var sig_raw = read_bytes(so_path + ".sig")
        if len(sig_raw) == 0:
            return (False, "hot-reload trust policy: missing required .sig file for " + so_path)
        var sig64: List[UInt8]
        if len(sig_raw) == 64:
            sig64 = sig_raw^
        else:
            var sig_dec = _hr_hex_decode(String(unsafe_from_utf8=sig_raw))
            if not sig_dec[0] or len(sig_dec[1]) != 64:
                return (False, "hot-reload trust policy: malformed Ed25519 .sig file for " + so_path)
            sig64 = sig_dec[1].copy()
        var staged_bytes = read_bytes(staged_path)
        if len(staged_bytes) == 0:
            return (False, "hot-reload trust policy: empty staged shared library")
        var digest = hot_reload_library_sha256(staged_bytes)
        if not ed25519_verify(pub_dec[1], digest, sig64):
            return (False, "hot-reload trust policy: Ed25519 signature verification failed for " + so_path)
        return (True, String())


def _hr_env_is_true(key: String) -> Bool:
    var v = String(env_now(key).strip()).lower()
    return v == "1" or v == "true" or v == "yes" or v == "on"


def _hr_unquote_toml(val: String) -> String:
    var s = String(val.strip())
    var n = s.byte_length()
    if n >= 2:
        var b = s.as_bytes()
        if (b[0] == UInt8(34) and b[n - 1] == UInt8(34)) or (b[0] == UInt8(39) and b[n - 1] == UInt8(39)):
            return String(s[byte=1 : n - 1])
    return s^


def _hr_strip_toml_comment(line: String) -> String:
    var b = line.as_bytes()
    var q: UInt8 = 0
    var esc = False
    for i in range(len(b)):
        var c = b[i]
        if q == 0:
            if c == UInt8(35):  # '#'
                return String(line[byte=0:i])
            if c == UInt8(34) or c == UInt8(39):
                q = c
                esc = False
        elif q == UInt8(34):
            if esc:
                esc = False
            elif c == UInt8(92):
                esc = True
            elif c == UInt8(34):
                q = 0
        elif c == q:
            q = 0
    return line


def read_hot_reload_pubkey_from_toml(project_root: String = ".") -> String:
    """Reads `[hot_reload] pubkey` (or `ed25519_pubkey`) from `<project_root>/flint.toml` (#025)."""
    var root = String(project_root.strip())
    var toml_path = (
        root + "/flint.toml"
        if (root.byte_length() > 0 and root != ".")
        else String("flint.toml")
    )
    var raw = read_bytes(toml_path)
    if len(raw) == 0:
        return String()
    var content = String(unsafe_from_utf8=raw)
    var section = String()
    for raw_line in content.split("\n"):
        var cleaned = String(_hr_strip_toml_comment(String(raw_line)).strip())
        if cleaned.byte_length() == 0:
            continue
        if cleaned.startswith("[") and cleaned.endswith("]") and cleaned.byte_length() >= 2:
            section = String(String(cleaned[byte=1 : cleaned.byte_length() - 1]).strip())
            continue
        if section != "hot_reload":
            continue
        var eq = cleaned.find("=").or_else(-1)
        if eq <= 0:
            continue
        var key = String(String(cleaned[byte=0:eq]).strip())
        if key == "pubkey" or key == "ed25519_pubkey" or key == "ed25519_public_key":
            var val = _hr_unquote_toml(String(cleaned[byte=eq + 1:]))
            if val.byte_length() > 0:
                return val^
    return String()


def resolve_effective_plugin_pubkey(
    explicit_pubkey: String = "",
    project_root: String = ".",
    release_mode: Bool = False,
) -> String:
    """Resolves the Ed25519 hot-reload public key from compile-time `FLINT_EMBEDDED_PLUGIN_PUBKEY`,
    explicit config, `[hot_reload] pubkey` in `flint.toml`, and `FLINT_PLUGIN_ED25519_PUBKEY` (#025).

    In release/packaged mode, a non-empty compile-time `FLINT_EMBEDDED_PLUGIN_PUBKEY` takes highest
    precedence so untrusted environment variables cannot downgrade the pinned signing key.
    """
    var embedded = String(FLINT_EMBEDDED_PLUGIN_PUBKEY)
    var expl = String(explicit_pubkey.strip())
    var env_pub = String(env_now("FLINT_PLUGIN_ED25519_PUBKEY").strip())
    if release_mode:
        if embedded.byte_length() > 0:
            return embedded^
        if expl.byte_length() > 0:
            return expl^
        var toml_pub = read_hot_reload_pubkey_from_toml(project_root)
        if toml_pub.byte_length() > 0:
            return toml_pub^
        return env_pub^
    if expl.byte_length() > 0:
        return expl^
    if env_pub.byte_length() > 0:
        return env_pub^
    var toml_pub = read_hot_reload_pubkey_from_toml(project_root)
    if toml_pub.byte_length() > 0:
        return toml_pub^
    return embedded^


def is_packaged_or_release_runtime(dev_mode: Bool = False, packaged: Bool = False) -> Bool:
    """Returns True for packaged/non-dev builds where fail-closed `HotReloadTrustPolicy.release_default`
    must be enforced (#025)."""
    if packaged or _hr_env_is_true("FLINT_PACKAGED") or _hr_env_is_true("FLINT_RELEASE_MODE"):
        return True
    if String(env_now("FLINT_BUILD_PROFILE").strip()).lower() == "release":
        return True
    return not dev_mode


struct HotReloadTrustPolicyResource(Resource, Copyable, Movable):
    """Engine `Resource` carrying the active runtime `HotReloadTrustPolicy` (`release_default` on
    packaged/non-dev builds, enforced fail-closed by `HotReloadHost.load_or_reload`, #025)."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.HotReloadTrustPolicyResource")
    var policy: HotReloadTrustPolicy
    var release_enforced: Bool

    def __init__(
        out self,
        policy: HotReloadTrustPolicy = HotReloadTrustPolicy.release_default(""),
        release_enforced: Bool = True,
    ):
        self.policy = policy.copy()
        self.release_enforced = release_enforced

    def __init__(out self, *, copy: Self):
        self.policy = copy.policy.copy()
        self.release_enforced = copy.release_enforced


struct HotReloadHost(Movable):
    """Manages `<300 ms` dynamic `.so` gameplay plugin loading, stepping, and state-preserving hot-swap."""
    var api_v1_box: List[FlintPluginApiV1]
    var api_v2_box: List[FlintPluginApiV2]
    var allow_v1: Bool
    var active_api_version: UInt32
    var lib_handle: Int
    var fn_api_version: Int
    var fn_on_load: Int
    var fn_on_step: Int
    var fn_on_unload: Int
    var active_temp_path: String
    var source_path: String
    var reload_generation: Int
    var last_reload_ms: Float64
    var last_error: String
    var stage_prefix: String
    var rollback_count: Int
    var stage_counter: Int
    var _dispatch_slot: Int
    var _dispatch_gen: Int64
    var preserved_unknown_fields: UnknownFieldBag
    var last_checkpoint_tlv: List[UInt8]
    var tlv_checkpoint_count: Int
    var tlv_restore_count: Int
    var trust_policy: HotReloadTrustPolicy

    def __init__(
        out self,
        stage_prefix: String = "",
        allow_v1: Bool = False,
        trust_policy: HotReloadTrustPolicy = HotReloadTrustPolicy(),
    ):
        self.api_v1_box = List[FlintPluginApiV1](capacity=1)
        self.api_v1_box.append(FlintPluginApiV1())
        self.api_v2_box = List[FlintPluginApiV2](capacity=1)
        self.api_v2_box.append(FlintPluginApiV2())
        self.allow_v1 = allow_v1
        self.active_api_version = FLINT_PLUGIN_API_VERSION
        self.lib_handle = 0
        self.fn_api_version = 0
        self.fn_on_load = 0
        self.fn_on_step = 0
        self.fn_on_unload = 0
        self.active_temp_path = ""
        self.source_path = ""
        self.reload_generation = 0
        self.last_reload_ms = 0.0
        self.last_error = ""
        self.stage_prefix = stage_prefix
        self.rollback_count = 0
        self.stage_counter = 0
        self._dispatch_slot = -1
        self._dispatch_gen = 0
        self.preserved_unknown_fields = UnknownFieldBag()
        self.last_checkpoint_tlv = List[UInt8]()
        self.tlv_checkpoint_count = 0
        self.tlv_restore_count = 0
        self.trust_policy = trust_policy.copy()

    def set_trust_policy(mut self, policy: HotReloadTrustPolicy):
        """Installs a fail-closed `HotReloadTrustPolicy` governing subsequent `load_or_reload` calls (#025)."""
        self.trust_policy = policy.copy()

    def __deinit__(deinit self):
        if self._dispatch_slot >= 0:
            _hr_release_dispatch_slot(self._dispatch_slot, self._dispatch_gen)
        if self.lib_handle != 0:
            _ = dl_close(self.lib_handle)
        if self.active_temp_path.byte_length() > 0:
            _ = remove_file(self.active_temp_path)

    def _sync_dispatch_slot(self):
        if self._dispatch_slot >= 0:
            _hr_update_dispatch_slot(
                self._dispatch_slot,
                self._dispatch_gen,
                self.lib_handle,
                self.fn_on_step,
                self._active_api_addr(),
            )

    @always_inline
    def is_loaded(self) -> Bool:
        return self.lib_handle != 0

    @always_inline
    def _active_api_addr(self) -> Int:
        if self.active_api_version == 1:
            return Int(self.api_v1_box.unsafe_ptr())
        return Int(self.api_v2_box.unsafe_ptr())

    def unload(mut self, mut world: World, mut resources: Resources, is_reload: Bool = False) -> Bool:
        if self.lib_handle == 0:
            return True
        if self.fn_on_unload != 0:
            var ufn = _sym_to_fn[GuestOnUnloadFn](self.fn_on_unload)
            ufn(
                self._active_api_addr(),
                Int(Pointer(to=world)),
                Int(Pointer(to=resources)),
                Int32(1) if is_reload else Int32(0),
            )
        var rc = dl_close(self.lib_handle)
        self.lib_handle = 0
        self.fn_api_version = 0
        self.fn_on_load = 0
        self.fn_on_step = 0
        self.fn_on_unload = 0
        self.active_api_version = FLINT_PLUGIN_API_VERSION
        self._sync_dispatch_slot()
        if self.active_temp_path.byte_length() > 0:
            _ = remove_file(self.active_temp_path)
            self.active_temp_path = ""
        if rc != 0:
            self.last_error = dl_error()
            return False
        return True

    def reload(
        mut self, mut world: World, mut resources: Resources, so_path: String = ""
    ) -> Bool:
        """Hot-reloads `so_path` (defaulting to the currently loaded `self.source_path`) with
        automatic TLV checkpoint save before swap and TLV restore on failure/rollback."""
        var target = so_path if so_path.byte_length() > 0 else self.source_path
        return self.load_or_reload(target, world, resources)

    def load_or_reload(mut self, so_path: String, mut world: World, mut resources: Resources) -> Bool:
        """Loads `so_path` (or hot-swaps from a currently loaded `.so`) while keeping `World` and `Resources` intact."""
        if so_path.byte_length() == 0 or file_size(so_path) <= 0:
            self.last_error = "shared library not found or empty: " + so_path
            return False

        # Resolve effective fail-closed trust policy (#025):
        # 1. If `resources` carries a `HotReloadTrustPolicyResource` (e.g., `release_default` installed
        #    by `add_game_plugins` on packaged/non-dev builds), never permit a weaker/disabled host policy.
        # 2. If running under `FLINT_PACKAGED=1` / `FLINT_RELEASE_MODE=1` / `FLINT_BUILD_PROFILE=release`
        #    without an explicit enforced policy, synthesize `HotReloadTrustPolicy.release_default(...)`.
        var eff_policy = self.trust_policy.copy()
        var res_pol_opt = resources.get_ptr[HotReloadTrustPolicyResource]()
        if res_pol_opt:
            ref res_pol = res_pol_opt.value()[unsafe_offset=0]
            if res_pol.policy.is_enforced():
                if not eff_policy.is_enforced():
                    eff_policy = res_pol.policy.copy()
                elif res_pol.release_enforced and res_pol.policy.requires_sig_check() and not eff_policy.requires_sig_check():
                    eff_policy = res_pol.policy.copy()
        if not eff_policy.is_enforced() and is_packaged_or_release_runtime(dev_mode=True, packaged=False):
            eff_policy = HotReloadTrustPolicy.release_default(
                env_now("FLINT_PLUGIN_TRUST_ROOT"),
                resolve_effective_plugin_pubkey("", ".", release_mode=True),
            )

        # Fail-closed trust policy check on canonical source path before staging (#025).
        if eff_policy.is_enforced():
            var path_chk = eff_policy.verify_source_path(so_path)
            if not path_chk[0]:
                self.last_error = path_chk[1]
                return False

        var t0 = get_time()
        var next_gen = self.reload_generation + 1
        var pid = Int(external_call["getpid", Int32]())
        # Unique staged path per attempt: a failed attempt's path may still be cached by the dynamic
        # loader (libraries that cannot really unload), so a retry must never reuse it.
        var safe_prefix = _resolve_safe_stage_prefix(self.stage_prefix)
        if safe_prefix.byte_length() == 0:
            self.last_error = "failed to prepare 0700 user-private hot-reload staging directory"
            return False
        self.stage_counter += 1
        var staged = safe_prefix + "-" + String(pid) + "-" + String(self.stage_counter) + ".so"
        var build_id = String()
        if not _copy_file_fast(so_path, staged, build_id):
            self.last_error = "failed to stage shared library from " + so_path
            _ = remove_file(staged)
            return False

        if build_id.byte_length() > 0:
            var identified = staged + ".build-id-" + build_id
            if not rename_file(staged, identified):
                self.last_error = "failed to name staged gameplay library"
                _ = remove_file(staged)
                return False
            staged = identified

        # Fail-closed Ed25519 signature verification over the STAGED `.so` SHA-256 prior to `dl_open` (#025).
        if eff_policy.requires_sig_check():
            var sig_chk = eff_policy.verify_staged_signature(so_path, staged)
            if not sig_chk[0]:
                self.last_error = sig_chk[1]
                _ = remove_file(staged)
                return False

        var handle = dl_open(staged, RTLD_NOW | RTLD_LOCAL)
        if handle == 0:
            self.last_error = dl_error()
            _ = remove_file(staged)
            return False

        var sym_ver = dl_sym(handle, "flint_plugin_api_version")
        if sym_ver == 0:
            self.last_error = "missing required plugin entrypoints: " + dl_error()
            _ = dl_close(handle)
            _ = remove_file(staged)
            return False
        var sym_step = dl_sym(handle, "flint_plugin_on_step")
        if sym_step == 0:
            self.last_error = "missing required plugin entrypoints: " + dl_error()
            _ = dl_close(handle)
            _ = remove_file(staged)
            return False
        var sym_load = dl_sym(handle, "flint_plugin_on_load")
        var sym_unload = dl_sym(handle, "flint_plugin_on_unload")

        var ver_fn = _sym_to_fn[GuestApiVersionFn](sym_ver)
        var found_ver = ver_fn()
        var ver_ok = (found_ver == FLINT_PLUGIN_API_VERSION) or (self.allow_v1 and found_ver == 1)
        if not ver_ok:
            self.last_error = (
                "plugin ABI mismatch: expected "
                + String(FLINT_PLUGIN_API_VERSION)
                + ", found "
                + String(found_ver)
            )
            _ = dl_close(handle)
            _ = remove_file(staged)
            return False

        # Preserve managed ECS components with their copy constructors. The resource ABI
        # exchanges POD values; owning subsystems (GPU, audio, etc.) stay in place.
        var before_world = World()
        var before_pods = Resources()
        var before_schemas = List[PodComponentSchema]()
        var before_epoch = UInt64(0)
        var had_registry = resources.has[PodSchemaRegistryResource]()
        var has_tlv_ckpt = False
        var before_tlv = List[UInt8]()
        if sym_load != 0:
            try:
                before_world = world.copy_for_reload()
                before_pods = resources.checkpoint_pods()
            except err:
                self.last_error = "could not checkpoint gameplay reload: " + String(err)
                _ = dl_close(handle)
                _ = remove_file(staged)
                return False
            if had_registry:
                ref registry = resources.get_ptr[PodSchemaRegistryResource]().value()[unsafe_offset=0]
                before_schemas = registry.schemas.copy()
                before_epoch = registry.epoch
            try:
                before_tlv = self.save_reload_checkpoint_tlv(world, resources)
                self.last_checkpoint_tlv = before_tlv.copy()
                self.tlv_checkpoint_count += 1
                has_tlv_ckpt = len(before_tlv) > 0
            except:
                # Non-serializable managed ECS components are still protected by `before_world`.
                has_tlv_ckpt = False
        if not had_registry:
            resources.insert[PodSchemaRegistryResource](PodSchemaRegistryResource())

        # Keep the previous plugin mapped until the new one has fully succeeded, so a failing
        # reload (on_load error or schema refusal) can restore it instead of leaving no plugin.
        var was_loaded = self.is_loaded()
        var prev_handle = self.lib_handle
        var prev_fn_api_version = self.fn_api_version
        var prev_fn_on_load = self.fn_on_load
        var prev_fn_on_step = self.fn_on_step
        var prev_fn_on_unload = self.fn_on_unload
        var prev_temp_path = self.active_temp_path
        var prev_source_path = self.source_path
        var prev_api_version = self.active_api_version

        if was_loaded and prev_fn_on_unload != 0:
            var old_ufn = _sym_to_fn[GuestOnUnloadFn](prev_fn_on_unload)
            old_ufn(self._active_api_addr(), Int(Pointer(to=world)), Int(Pointer(to=resources)), Int32(1))

        self.active_api_version = found_ver
        var refusals_before = self._schema_refusals(resources)
        var failure = String("")
        var was_loading = resources.gameplay_load_active
        resources.gameplay_load_active = sym_load != 0
        if sym_load != 0:
            var lfn = _sym_to_fn[GuestOnLoadFn](sym_load)
            var code = lfn(
                self._active_api_addr(),
                Int(Pointer(to=world)),
                Int(Pointer(to=resources)),
                Int32(1) if was_loaded else Int32(0),
            )
            if code != 0:
                failure = "flint_plugin_on_load returned error code " + String(code)
        if failure.byte_length() == 0 and self._schema_refusals(resources) > refusals_before:
            failure = "POD schema refused: " + self._last_schema_refusal(resources)

        if failure.byte_length() > 0:
            # Let the failed plugin release what it acquired, then drop it.
            if sym_unload != 0:
                var new_ufn = _sym_to_fn[GuestOnUnloadFn](sym_unload)
                new_ufn(
                    self._active_api_addr(),
                    Int(Pointer(to=world)),
                    Int(Pointer(to=resources)),
                    Int32(1) if was_loaded else Int32(0),
                )
            _ = dl_close(handle)
            _ = remove_file(staged)
            resources.gameplay_load_active = was_loading
            var tlv_restored = False
            if has_tlv_ckpt:
                try:
                    _ = self.restore_reload_checkpoint_tlv(before_tlv, world, resources)
                    self.tlv_restore_count += 1
                    tlv_restored = True
                except:
                    tlv_restored = False
            if not tlv_restored:
                world = before_world^
            world.restore_epoch += 1
            resources.restore_pods(before_pods)
            if had_registry:
                ref registry = resources.get_ptr_mut[PodSchemaRegistryResource]().value()[unsafe_offset=0]
                registry.schemas = before_schemas^
                registry.epoch = before_epoch
            else:
                _ = resources.remove[PodSchemaRegistryResource]()
            self.active_api_version = prev_api_version
            if not was_loaded:
                self.last_error = failure
                return False
            # Restore the previous plugin: it was told it is being reloaded, so re-run its on_load
            # as a reload to reattach to the preserved World/Resources.
            self.lib_handle = prev_handle
            self.fn_api_version = prev_fn_api_version
            self.fn_on_load = prev_fn_on_load
            self.fn_on_step = prev_fn_on_step
            self.fn_on_unload = prev_fn_on_unload
            self.active_temp_path = prev_temp_path
            self.source_path = prev_source_path
            var restored = True
            if prev_fn_on_load != 0:
                var plfn = _sym_to_fn[GuestOnLoadFn](prev_fn_on_load)
                var rcode = plfn(
                    self._active_api_addr(), Int(Pointer(to=world)), Int(Pointer(to=resources)), Int32(1)
                )
                if rcode != 0:
                    restored = False
                    failure += "; restoring the previous plugin also failed (on_load code " + String(rcode) + ")"
            if restored:
                self._sync_dispatch_slot()
                self.last_error = "hot-reload of " + so_path + " rolled back to the previous plugin: " + failure
            else:
                _ = self.unload(world, resources, is_reload=False)
                self.last_error = "hot-reload of " + so_path + " failed: " + failure
            self.rollback_count += 1
            return False

        resources.gameplay_load_active = was_loading
        # Success: retire the previous plugin now that the new one is live.
        var close_err = String("")
        if was_loaded:
            var rc = dl_close(prev_handle)
            if prev_temp_path.byte_length() > 0:
                _ = remove_file(prev_temp_path)
            if rc != 0:
                close_err = "previous plugin dl_close failed: " + dl_error()
        self.lib_handle = handle
        self.fn_api_version = sym_ver
        self.fn_on_load = sym_load
        self.fn_on_step = sym_step
        self.fn_on_unload = sym_unload
        self.active_temp_path = staged
        self.source_path = so_path
        self.reload_generation = next_gen
        self.active_api_version = found_ver
        self.last_error = close_err
        self._sync_dispatch_slot()

        self.last_reload_ms = (get_time() - t0) * 1000.0
        return True

    @staticmethod
    def _schema_refusals(resources: Resources) -> Int:
        var reg = resources.get_ptr[PodSchemaRegistryResource]()
        return reg.value()[unsafe_offset=0].refusal_count if reg else 0

    @staticmethod
    def _last_schema_refusal(resources: Resources) -> String:
        var reg = resources.get_ptr[PodSchemaRegistryResource]()
        return reg.value()[unsafe_offset=0].last_refusal if reg else String("")

    def save_reload_checkpoint_tlv(self, world: World, resources: Resources) raises -> List[UInt8]:
        """Serializes hot-reload metadata + registered POD schemas into a self-describing TLV frame
        with `TypeTreeSchema` and any preserved `UnknownFieldBag` entries."""
        comptime TAG_GEN = schema_tag["reload_generation"]()
        comptime TAG_SRC = schema_tag["source_path"]()
        comptime TAG_SCHEMA_CNT = schema_tag["pod_schema_count"]()
        comptime TAG_WORLD_BLOB = schema_tag["world_blob"]()
        var tt = TypeTreeSchema("HotReloadCheckpoint", schema_version=2, min_reader_version=1)
        tt.add_field_comptime["reload_generation"](CKPT_TYPE_I64, 1)
        tt.add_field_comptime["source_path"](CKPT_TYPE_STRING, 1)
        tt.add_field_comptime["pod_schema_count"](CKPT_TYPE_I64, 1)
        tt.add_field_comptime["world_blob"](CKPT_TYPE_BYTES, 1)
        var w = SchemaTlvWriter(2)
        w.write_type_tree(tt)
        w.write_int(TAG_GEN, self.reload_generation)
        w.write_string(TAG_SRC, self.source_path)
        var reg = resources.get_ptr[PodSchemaRegistryResource]()
        var n_schemas = len(reg.value()[unsafe_offset=0].schemas) if reg else 0
        w.write_int(TAG_SCHEMA_CNT, n_schemas)
        w.write_bytes(TAG_WORLD_BLOB, world.snapshot_blob())
        if self.preserved_unknown_fields.count() > 0:
            w.write_unknown_bag(self.preserved_unknown_fields)
        return w.finish()

    def restore_reload_checkpoint_tlv(
        mut self,
        raw: List[UInt8],
        mut world: World,
        mut resources: Resources,
        reader_version: Int = 2,
    ) raises -> UnknownFieldBag:
        """Validates `TypeTreeSchema` compatibility, restores world/reload metadata, and captures
        any unread future fields into `self.preserved_unknown_fields`."""
        comptime TAG_GEN = schema_tag["reload_generation"]()
        comptime TAG_SRC = schema_tag["source_path"]()
        comptime TAG_SCHEMA_CNT = schema_tag["pod_schema_count"]()
        comptime TAG_WORLD_BLOB = schema_tag["world_blob"]()
        var r = SchemaTlvReader(raw.copy())
        r.validate_reader_version(reader_version, "HotReloadHost")
        self.reload_generation = r.read_int(TAG_GEN, self.reload_generation)
        self.source_path = r.read_string(TAG_SRC, self.source_path)
        _ = r.read_int(TAG_SCHEMA_CNT, 0)
        var wb = r.read_bytes(TAG_WORLD_BLOB)
        if len(wb) > 0:
            world.restore_blob(wb)
        self.preserved_unknown_fields = r.extract_unknown_fields()
        return self.preserved_unknown_fields.copy()

    def step(mut self, mut world: World, mut resources: Resources, dt: Float32) -> Int32:
        """Invokes `flint_plugin_on_step` in the active `.so` plugin."""
        if self.lib_handle == 0 or self.fn_on_step == 0:
            return -1
        var sfn = _sym_to_fn[GuestOnStepFn](self.fn_on_step)
        return sfn(
            self._active_api_addr(),
            Int(Pointer(to=world)),
            Int(Pointer(to=resources)),
            dt,
        )

    def register_in_schedule(
        mut self,
        mut schedule: Schedule,
        stage: Int,
        system_name: String,
        plugin_tag: String,
        reads: ComponentBitSet = ComponentBitSet(),
        writes: ComponentBitSet = ComponentBitSet(),
        exclusive: Bool = False,
    ) -> Int:
        """Wires or hot-replaces this native plugin inside `schedule`'s parallel conflict DAG using
        a move-safe, generation-validated dispatch slot token (never capturing raw `Pointer(to=self)`)."""
        if self._dispatch_slot < 0:
            var alloc = _hr_alloc_dispatch_slot()
            if alloc[0] < 0:
                return -1
            self._dispatch_slot = alloc[0]
            self._dispatch_gen = alloc[1]
        self._sync_dispatch_slot()
        var token = (self._dispatch_slot << 32) | (Int(self._dispatch_gen) & 0xFFFFFFFF)
        if schedule.has_system(stage, system_name):
            return schedule.replace_system(
                stage,
                system_name,
                _sys_hot_reload_host_step,
                reads=reads,
                writes=writes,
                exclusive=exclusive,
                user_ctx=token,
                plugin_tag=plugin_tag,
            )
        return schedule.add_system(
            stage,
            system_name,
            _sys_hot_reload_host_step,
            reads=reads,
            writes=writes,
            exclusive=exclusive,
            user_ctx=token,
            plugin_tag=plugin_tag,
        )

    def unregister_from_schedule(self, mut schedule: Schedule, plugin_tag: String) -> Int:
        """Removes all systems owned by `plugin_tag` from `schedule`."""
        return schedule.remove_plugin_systems(plugin_tag)


def _sys_hot_reload_host_step(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    dispatch_token: Int,
):
    if dispatch_token == 0:
        return
    var slot = (dispatch_token >> 32) & 0xFFFFFFFF
    var expected_gen = Int64(dispatch_token & 0xFFFFFFFF)
    if slot < 0 or slot >= _HR_DISPATCH_MAX_SLOTS or (expected_gen & 1) == 0:
        return
    var base = _hr_dispatch_base()
    if base == 0:
        return
    if _hr_slot_word(base, slot, _HR_W_GEN)[unsafe_offset=0].load[ordering=Ordering.acquire]() != expected_gen:
        return
    var lib_handle = Int(_hr_slot_word(base, slot, _HR_W_LIB)[unsafe_offset=0].load[ordering=Ordering.acquire]())
    var fn_on_step = Int(_hr_slot_word(base, slot, _HR_W_STEP)[unsafe_offset=0].load[ordering=Ordering.acquire]())
    var api_addr = Int(_hr_slot_word(base, slot, _HR_W_API)[unsafe_offset=0].load[ordering=Ordering.acquire]())
    if lib_handle == 0 or fn_on_step == 0 or api_addr == 0:
        return
    ref resources = res_ptr[unsafe_offset=0]
    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = ft_opt.value()[unsafe_offset=0].delta_seconds
    var sfn = _sym_to_fn[GuestOnStepFn](fn_on_step)
    _ = sfn(api_addr, Int(world_ptr), Int(res_ptr), dt)
