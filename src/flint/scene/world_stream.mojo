"""Stream authored .flscn/.flscnb cells from an AssetServer into a live ECS world.

The manifest lists a cell ID, integer grid coordinates and scene path per cell.
CellActor IDs are local to their cell. Links store cell-id/actor-id and resolve
against the current entity generation whenever the target cell is resident.
With a save directory, changed cell contents are written atomically on eviction
or checkpoint. Scene parent handles remain local to a cell.
"""
from std.atomic import Atomic
from std.collections import Dict, List
from std.math import abs, floor, isfinite
from std.sys import size_of
from std.time import monotonic
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    Resource,
    Resources,
    STAGE_PRE_UPDATE,
)
from flint.assets.asset_ref import normalize_asset_rel_path
from flint.assets.flpk_v3 import AssetUuid, Handle
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote
from flint.assets.server import AssetServer, RawBytesAsset
from flint.core.detmath import DetVec3f64
from flint.core.jobs import JobPool, NO_JOB
from flint.core.math import Vec3
from flint.core.memory import MEM_LEVEL, flint_heap_alloc_aligned, flint_heap_free_aligned
from flint.core.serial import BlobReader, BlobWriter, fnv64, fourcc
from flint.ecs.world import (
    Component,
    Entity,
    NULL_ENTITY,
    ParallelCommands,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.platform.os import file_size, make_dirs, os_sleep_ms, read_bytes, write_file_durable
from flint.scene.scene import ComponentRegistry, Scene
from flint.scene.transform_hierarchy import (
    Children,
    GlobalTransform,
    LocalTransform,
    Parent,
    PrevGlobalTransform,
    SerializableComponent,
    TransformPropagationCache,
    set_parent,
)


struct CellActor(SerializableComponent):
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.scene.CellActor")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "CellActor"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("CACT")
    comptime SCHEMA_VERSION: Int = 1
    var id: String
    var target: String

    def __init__(out self, id: String = "", target: String = ""):
        self.id = id
        self.target = target

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.target = copy.target

    def write_bin(self, mut writer: BlobWriter):
        writer.text(self.id)
        writer.text(self.target)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var id = reader.text()
        var target = reader.text()
        if version != 1 or reader.failed or id.byte_length() == 0:
            raise Error("invalid CellActor")
        return Self(id, target)

    def write_json(self) -> String:
        return "{\"id\":" + json_quote(self.id) + ",\"target\":" + json_quote(self.target) + "}"

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var id = doc.text(doc.object_get(node, "id"), "")
        if id.byte_length() == 0:
            raise Error("CellActor requires an ID")
        return Self(id, doc.text(doc.object_get(node, "target"), ""))


@fieldwise_init
struct WorldCell(Copyable, Movable):
    var id: String
    var x: Int
    var z: Int
    var scene_path: String


@fieldwise_init
struct _ResidentCell(Copyable, Movable):
    var index: Int
    var entities: List[Entity]
    var actor_ids: List[String]
    var baseline: UInt64


def _release_cell_source(mut assets: AssetServer, handle: Handle[RawBytesAsset]):
    _ = assets.raws.release(handle)
    if assets.raws.ref_count(handle) == 0:
        _ = assets.raws.unload(handle)


struct _CellLoadJobCtx(Movable):
    """Heap-boxed worker payload for off-thread cell file I/O + single-pass scene decode."""
    var cell_idx: Int
    var cell_id: String
    var source_disk_path: String
    var raw_bytes: List[UInt8]
    var is_binary: Bool
    var compute_baseline: Bool
    var registry: ComponentRegistry
    var staged_world: World
    var staged_entities: List[Entity]
    var parent_slots: List[Int]
    var baseline: UInt64
    var source_bytes_len: Int
    var error_msg: String
    var ok: Bool
    var job_handle: Int
    var worker_done: Int64

    def __init__(
        out self,
        cell_idx: Int,
        cell_id: String,
        source_disk_path: String,
        var raw_bytes: List[UInt8],
        is_binary: Bool,
        compute_baseline: Bool,
        var registry: ComponentRegistry,
    ):
        self.cell_idx = cell_idx
        self.cell_id = cell_id
        self.source_disk_path = source_disk_path
        self.raw_bytes = raw_bytes^
        self.is_binary = is_binary
        self.compute_baseline = compute_baseline
        self.registry = registry^
        self.staged_world = World()
        self.staged_entities = List[Entity]()
        self.parent_slots = List[Int]()
        self.baseline = 0
        self.source_bytes_len = 0
        self.error_msg = ""
        self.ok = False
        self.job_handle = NO_JOB
        self.worker_done = 0


def _shift_cell_transforms(mut world: World, entities: List[Entity], dx: Float64, dz: Float64):
    """Shifts root `LocalTransform` and all `GlobalTransform`/`PrevGlobalTransform` in `entities` by `(dx, 0, dz)`."""
    if dx == 0.0 and dz == 0.0:
        return
    var shift = Vec3(Float32(dx), Float32(0.0), Float32(dz))
    for i in range(len(entities)):
        var e = entities[i]
        if not world.is_alive(e):
            continue
        if not world.has[Parent](e):
            var lt = world.get_ptr_mut[LocalTransform](e)
            if lt:
                lt.value()[unsafe_offset=0].translation = lt.value()[unsafe_offset=0].translation + shift
        var gt = world.get_ptr_mut[GlobalTransform](e)
        if gt:
            ref g = gt.value()[unsafe_offset=0]
            g.translation = g.translation + shift
            g.matrix.values[12] += shift.x
            g.matrix.values[13] += shift.y
            g.matrix.values[14] += shift.z
        var pgt = world.get_ptr_mut[PrevGlobalTransform](e)
        if pgt:
            ref pg = pgt.value()[unsafe_offset=0].value
            pg.translation = pg.translation + shift
            pg.matrix.values[12] += shift.x
            pg.matrix.values[13] += shift.y
            pg.matrix.values[14] += shift.z


struct WorldOrigin(Resource, Copyable, ImplicitlyCopyable, Movable):
    """Double-precision (`Float64`) floating-origin resource for large open worlds.

    Keeps local physics/render `Vec3` (`Float32`) coordinates near `(0, 0, 0)` while tracking
    exact `Float64` world-space offset `(origin_x, origin_y, origin_z)` and integer sector coords.
    """
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.scene.WorldOrigin")

    var origin_x: Float64
    var origin_y: Float64
    var origin_z: Float64
    var sector_size: Float64
    var rebase_threshold: Float64
    var rebase_count: Int
    var cell_x: Int64
    var cell_z: Int64
    var last_rebase_tick: UInt32

    def __init__(
        out self,
        origin_x: Float64 = 0.0,
        origin_y: Float64 = 0.0,
        origin_z: Float64 = 0.0,
        sector_size: Float64 = 512.0,
        rebase_threshold: Float64 = 512.0,
    ):
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.origin_z = origin_z
        self.sector_size = max(1.0, sector_size)
        self.rebase_threshold = max(1.0, rebase_threshold)
        self.rebase_count = 0
        self.cell_x = Int64(floor(self.origin_x / self.sector_size))
        self.cell_z = Int64(floor(self.origin_z / self.sector_size))
        self.last_rebase_tick = UInt32(0)

    def sector_x(self) -> Int64:
        return Int64(floor(self.origin_x / self.sector_size))

    def sector_z(self) -> Int64:
        return Int64(floor(self.origin_z / self.sector_size))

    def local_to_world(self, local: Vec3) -> DetVec3f64:
        """Converts local `Float32` coordinates into exact `Float64` world-space coordinates."""
        return DetVec3f64(
            self.origin_x + Float64(local.x),
            self.origin_y + Float64(local.y),
            self.origin_z + Float64(local.z),
        )

    def world_to_local(self, world_pos: DetVec3f64) -> Vec3:
        """Converts exact `Float64` world-space coordinates into local `Float32` coordinates."""
        return Vec3(
            Float32(world_pos.x - self.origin_x),
            Float32(world_pos.y - self.origin_y),
            Float32(world_pos.z - self.origin_z),
        )

    def maybe_rebase(
        mut self, mut world: World, focus_local: Vec3, mut cache: TransformPropagationCache
    ) -> Tuple[Bool, Vec3]:
        """Rebases floating origin and invalidates `TransformPropagationCache` on shift."""
        return self.maybe_rebase(world, focus_local, Int(Pointer(to=cache)))

    def maybe_rebase(
        mut self, mut world: World, focus_local: Vec3, cache_addr: Int = 0
    ) -> Tuple[Bool, Vec3]:
        """Atomically rebases `LocalTransform` (roots), `GlobalTransform` (translation + 4x4 matrix),
        `PrevGlobalTransform` (translation + 4x4 matrix), ECS dirty ticks, `TransformPropagationCache`,
        and origin/cell coordinates when `focus_local` drifts beyond `rebase_threshold` on X or Z.
        Returns `(did_rebase, rebased_focus_local)`."""
        if (
            abs(Float64(focus_local.x)) < self.rebase_threshold
            and abs(Float64(focus_local.z)) < self.rebase_threshold
        ):
            return (False, focus_local)
        var sx = floor(Float64(focus_local.x) / self.sector_size) * self.sector_size
        var sz = floor(Float64(focus_local.z) / self.sector_size) * self.sector_size
        if sx == 0.0 and sz == 0.0:
            sx = Float64(focus_local.x)
            sz = Float64(focus_local.z)
        self.origin_x += sx
        self.origin_z += sz
        self.cell_x = Int64(floor(self.origin_x / self.sector_size))
        self.cell_z = Int64(floor(self.origin_z / self.sector_size))
        # Advance world change tick so all shifted transforms receive a strictly newer dirty tick
        self.last_rebase_tick = world.advance_tick()
        var shift = Vec3(Float32(-sx), Float32(0.0), Float32(-sz))
        var lt_mask = world.bit_for[LocalTransform]()
        var lt_ents = world.query_entities(lt_mask)
        for i in range(len(lt_ents)):
            var e = lt_ents[i]
            # Shift only root entities (children inherit parent's translation)
            if not world.has[Parent](e):
                var lt = world.get_ptr_mut[LocalTransform](e)
                if lt:
                    lt.value()[unsafe_offset=0].translation = lt.value()[unsafe_offset=0].translation + shift
        var gt_mask = world.bit_for[GlobalTransform]()
        var gt_ents = world.query_entities(gt_mask)
        for i in range(len(gt_ents)):
            var gt = world.get_ptr_mut[GlobalTransform](gt_ents[i])
            if gt:
                ref g = gt.value()[unsafe_offset=0]
                g.translation = g.translation + shift
                g.matrix.values[12] += shift.x
                g.matrix.values[13] += shift.y
                g.matrix.values[14] += shift.z
        var pgt_mask = world.bit_for[PrevGlobalTransform]()
        var pgt_ents = world.query_entities(pgt_mask)
        for i in range(len(pgt_ents)):
            var pgt = world.get_ptr_mut[PrevGlobalTransform](pgt_ents[i])
            if pgt:
                ref pg = pgt.value()[unsafe_offset=0].value
                pg.translation = pg.translation + shift
                pg.matrix.values[12] += shift.x
                pg.matrix.values[13] += shift.y
                pg.matrix.values[14] += shift.z
        if cache_addr != 0:
            Pointer[TransformPropagationCache, MutAnyOrigin](unsafe_from_address=cache_addr)[
                unsafe_offset=0
            ].invalidate()
        self.rebase_count += 1
        return (True, focus_local + shift)


struct _CellSaveJobCtx(Movable):
    """Heap-boxed worker payload for off-thread cell serialization (`save_flscnb_entities` + `lz4_pack`)
    and durable write (`fsync` + `rename`)."""
    var cell_idx: Int
    var save_dir: String
    var save_path: String
    var cell_id: String
    var staged_world: World
    var staged_entities: List[Entity]
    var baseline: UInt64
    var registry: ComponentRegistry
    var did_write: Bool
    var ok: Bool
    var error_msg: String
    var job_handle: Int
    var worker_done: Int64

    def __init__(
        out self,
        cell_idx: Int,
        save_dir: String,
        save_path: String,
        cell_id: String,
        var staged_world: World,
        var staged_entities: List[Entity],
        baseline: UInt64,
        var registry: ComponentRegistry,
    ):
        self.cell_idx = cell_idx
        self.save_dir = save_dir
        self.save_path = save_path
        self.cell_id = cell_id
        self.staged_world = staged_world^
        self.staged_entities = staged_entities^
        self.baseline = baseline
        self.registry = registry^
        self.did_write = False
        self.ok = False
        self.error_msg = ""
        self.job_handle = NO_JOB
        self.worker_done = 0


def _alloc_load_ctx(var ctx: _CellLoadJobCtx) -> Int:
    var sz = max(64, (size_of[_CellLoadJobCtx]() + 63) & ~63)
    var addr = flint_heap_alloc_aligned(sz, 64, MEM_LEVEL)
    if addr == 0:
        return 0
    var p = Pointer[_CellLoadJobCtx, MutAnyOrigin](unsafe_from_address=addr)
    __get_address_as_uninit_lvalue(p._mlir_value) = ctx^
    return addr


def _free_load_ctx(addr: Int):
    if addr == 0:
        return
    var p = Pointer[_CellLoadJobCtx, MutAnyOrigin](unsafe_from_address=addr)
    var owned = __get_address_as_owned_value(p._mlir_value)
    _ = owned^
    _ = flint_heap_free_aligned(addr)


def _alloc_save_ctx(var ctx: _CellSaveJobCtx) -> Int:
    var sz = max(64, (size_of[_CellSaveJobCtx]() + 63) & ~63)
    var addr = flint_heap_alloc_aligned(sz, 64, MEM_LEVEL)
    if addr == 0:
        return 0
    var p = Pointer[_CellSaveJobCtx, MutAnyOrigin](unsafe_from_address=addr)
    __get_address_as_uninit_lvalue(p._mlir_value) = ctx^
    return addr


def _free_save_ctx(addr: Int):
    if addr == 0:
        return
    var p = Pointer[_CellSaveJobCtx, MutAnyOrigin](unsafe_from_address=addr)
    var owned = __get_address_as_owned_value(p._mlir_value)
    _ = owned^
    _ = flint_heap_free_aligned(addr)


def _world_cell_load_worker(ctx_addr: Int, _chunk: Int):
    """JobPool worker: performs cell disk read + single-pass decode into `staged_world` + baseline hash."""
    ref ctx = Pointer[_CellLoadJobCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var done_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(Pointer(to=ctx.worker_done)))
    try:
        if ctx.source_disk_path.byte_length() > 0:
            ctx.raw_bytes = read_bytes(ctx.source_disk_path)
            if len(ctx.raw_bytes) == 0:
                ctx.error_msg = "missing or unreadable world cell file: " + ctx.source_disk_path
                ctx.ok = False
                done_ptr[unsafe_offset=0].store(Int64(1))
                return
        ctx.source_bytes_len = len(ctx.raw_bytes)
        var scene = Scene(ctx.cell_id)
        if ctx.is_binary:
            ctx.staged_entities = scene.load_flscnb_bytes(
                ctx.staged_world, ctx.registry, ctx.raw_bytes, clear_existing=True, resolve_slots=False
            )
        else:
            ctx.staged_entities = scene.load_flscn_bytes(
                ctx.staged_world, ctx.registry, ctx.raw_bytes, clear_existing=True, resolve_slots=False
            )
        # Snapshot local parent-slot indices so main-thread commit remaps hierarchy links in O(N).
        var n_ents = len(ctx.staged_entities)
        var idx_map = Dict[UInt64, Int]()
        for slot in range(n_ents):
            var se = ctx.staged_entities[slot]
            idx_map[(UInt64(se.index) << 32) | UInt64(se.generation)] = slot
        ctx.parent_slots = List[Int](length=n_ents, fill=-1)
        for slot in range(n_ents):
            var p_opt = ctx.staged_world.get_ptr[Parent](ctx.staged_entities[slot])
            if p_opt:
                var pe = p_opt.value()[unsafe_offset=0].entity
                var hit = idx_map.get((UInt64(pe.index) << 32) | UInt64(pe.generation))
                if hit:
                    ctx.parent_slots[slot] = hit.value()
        var has_slot_hooks = False
        for ci in range(len(ctx.registry.entries)):
            if ctx.registry.entries[ci].has_slot_hooks:
                has_slot_hooks = True
                break
        if ctx.compute_baseline and not has_slot_hooks:
            scene.name = ctx.cell_id
            ctx.baseline = fnv64(scene.save_flscnb_entities(ctx.staged_world, ctx.registry, ctx.staged_entities))
        ctx.raw_bytes.clear()
        ctx.ok = True
    except err:
        ctx.error_msg = String(err)
        ctx.ok = False
    done_ptr[unsafe_offset=0].store(Int64(1))


def _world_cell_save_worker(ctx_addr: Int, _chunk: Int):
    """JobPool worker: runs `save_flscnb_entities` + `lz4_pack` + baseline digest + durable atomic
    write (`fsync` + `rename`) completely off the main thread."""
    ref ctx = Pointer[_CellSaveJobCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var done_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(Pointer(to=ctx.worker_done)))
    var scene = Scene(ctx.cell_id)
    var data = scene.save_flscnb_entities(ctx.staged_world, ctx.registry, ctx.staged_entities)
    var digest = fnv64(data)
    if digest == ctx.baseline:
        ctx.did_write = False
        ctx.ok = True
        done_ptr[unsafe_offset=0].store(Int64(1))
        return
    if not make_dirs(ctx.save_dir) or not write_file_durable(ctx.save_path, data):
        ctx.error_msg = "could not save streamed cell: " + ctx.cell_id
        ctx.ok = False
        done_ptr[unsafe_offset=0].store(Int64(1))
        return
    ctx.did_write = True
    ctx.ok = True
    done_ptr[unsafe_offset=0].store(Int64(1))


struct WorldCellStreamer(Movable):
    var cell_size: Float32
    var radius: Int
    var unload_radius: Int
    var save_directory: String
    var cells: List[WorldCell]
    var _grid: Dict[UInt64, Int]
    var _cell_ids: Dict[String, Int]
    var _resident: List[_ResidentCell]
    var _actors: Dict[String, Entity]
    var _inflight_loads: List[Int]
    var _inflight_saves: List[Int]
    var loads: Int
    var evictions: Int
    var saves: Int
    var async_loads_dispatched: Int
    var async_saves_dispatched: Int
    var peak_cell_source_bytes: Int

    def __init__(
        out self,
        cell_size: Float32 = 32,
        radius: Int = 1,
        save_directory: String = "",
        unload_radius: Int = -1,
    ):
        self.cell_size = cell_size
        self.radius = radius
        self.unload_radius = unload_radius
        self.save_directory = save_directory
        self.cells = List[WorldCell]()
        self._grid = Dict[UInt64, Int]()
        self._cell_ids = Dict[String, Int]()
        self._resident = List[_ResidentCell]()
        self._actors = Dict[String, Entity]()
        self._inflight_loads = List[Int]()
        self._inflight_saves = List[Int]()
        self.loads = 0
        self.evictions = 0
        self.saves = 0
        self.async_loads_dispatched = 0
        self.async_saves_dispatched = 0
        self.peak_cell_source_bytes = 0

    def __deinit__(deinit self):
        for i in range(len(self._inflight_loads)):
            var addr = self._inflight_loads[i]
            if addr != 0:
                ref ctx = Pointer[_CellLoadJobCtx, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0]
                var done_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(Pointer(to=ctx.worker_done)))
                var spins = 0
                while done_ptr[unsafe_offset=0].load() == 0:
                    spins += 1
                    if spins > 2000:
                        os_sleep_ms(1)
            _free_load_ctx(addr)
        for i in range(len(self._inflight_saves)):
            var addr = self._inflight_saves[i]
            if addr != 0:
                ref ctx = Pointer[_CellSaveJobCtx, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0]
                var done_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(Pointer(to=ctx.worker_done)))
                var spins = 0
                while done_ptr[unsafe_offset=0].load() == 0:
                    spins += 1
                    if spins > 2000:
                        os_sleep_ms(1)
            _free_save_ctx(addr)

    def pending_async_loads(self) -> Int:
        return len(self._inflight_loads)

    def pending_async_saves(self) -> Int:
        return len(self._inflight_saves)

    def _effective_unload_radius(self) -> Int:
        return max(self.radius, self.unload_radius) if self.unload_radius >= 0 else self.radius

    @staticmethod
    def _key(x: Int, z: Int) -> UInt64:
        return (UInt64(UInt32(x)) << 32) | UInt64(UInt32(z))

    def define_cell(mut self, var cell: WorldCell) raises:
        var norm = normalize_asset_rel_path(cell.scene_path)
        if (
            cell.id.byte_length() == 0 or "/" in cell.id or not norm[0] or norm[1].byte_length() == 0
            or not (norm[1].endswith(".flscn") or norm[1].endswith(".flscnb"))
            or cell.x < -2147483648 or cell.x > 2147483647 or cell.z < -2147483648 or cell.z > 2147483647
        ):
            raise Error("invalid world cell ID, coordinates or scene path")
        var key = Self._key(cell.x, cell.z)
        if key in self._grid or cell.id in self._cell_ids:
            raise Error("duplicate world cell ID or coordinates")
        cell.scene_path = norm[1]
        self._grid[key] = len(self.cells)
        self._cell_ids[cell.id] = len(self.cells)
        self.cells.append(cell^)

    @staticmethod
    def from_manifest(
        mut assets: AssetServer, path: String, radius: Int = 1, save_directory: String = "",
    ) raises -> Self:
        var handle = assets.load_raw(path)
        var data = assets.raws.get_ptr(handle)
        if not data:
            raise Error("missing world manifest: " + path)
        var doc = parse_json(data.value()[].bytes)
        _release_cell_source(assets, handle)
        var size = Float32(doc.number(doc.object_get(doc.root, "cell_size"), 0))
        var cells = doc.object_get(doc.root, "cells")
        if (
            not doc.valid or doc.text(doc.object_get(doc.root, "format"), "") != "flint-world-grid"
            or doc.integer(doc.object_get(doc.root, "version"), 0) != 1
            or not isfinite(size) or size <= 0 or radius < 0 or cells < 0 or doc.nodes[cells].kind != 4
        ):
            raise Error("invalid world grid manifest")
        var out = Self(size, radius, save_directory)
        for i in range(doc.array_size(cells)):
            var c = doc.at(cells, i)
            out.define_cell(WorldCell(
                doc.text(doc.object_get(c, "id"), ""), doc.integer(doc.object_get(c, "x"), 2147483648),
                doc.integer(doc.object_get(c, "z"), 2147483648), doc.text(doc.object_get(c, "scene"), ""),
            ))
        return out^

    def resident_count(self) -> Int:
        return len(self._resident)

    def resident_entity_count(self, world: World) -> Int:
        var count = 0
        for cell in self._resident:
            for entity in cell.entities:
                count += Int(world.is_alive(entity))
        return count

    def resolve(self, world: World, actor_id: String) -> Entity:
        var found = self._actors.get(actor_id)
        return found.value() if found and world.is_alive(found.value()) else NULL_ENTITY

    def adopt(mut self, world: World, cell_id: String, entity: Entity) raises:
        """Associate a runtime spawn with a resident cell for eviction and save."""
        if not world.is_alive(entity):
            raise Error("cannot adopt a dead entity")
        var index = self._cell_ids.get(cell_id)
        if not index:
            raise Error("unknown world cell: " + cell_id)
        var slot = -1
        for i in range(len(self._resident)):
            if self._resident[i].index == index.value():
                slot = i
            for other in self._resident[i].entities:
                if other == entity:
                    raise Error("entity already belongs to a world cell")
        if slot < 0:
            raise Error("cell is not resident: " + cell_id)
        var actor = world.get_ptr[CellActor](entity)
        if actor:
            var id = cell_id + "/" + actor.value()[].id
            if actor.value()[].id.byte_length() == 0 or self.resolve(world, id).valid():
                raise Error("invalid or duplicate actor ID in cell: " + id)
            self._actors[id] = entity
            self._resident[slot].actor_ids.append(id)
        self._resident[slot].entities.append(entity)

    def _save_path(self, index: Int) -> String:
        return self.save_directory + "/" + AssetUuid.from_path(self.cells[index].id).format() + ".flscnb"

    def _save(
        mut self,
        world: World,
        registry: ComponentRegistry,
        i: Int,
        origin_x: Float64 = 0.0,
        origin_z: Float64 = 0.0,
    ) raises:
        if self.save_directory.byte_length() == 0:
            return
        ref cell = self._resident[i]
        var scene = Scene(self.cells[cell.index].id)
        var data: List[UInt8]
        if origin_x != 0.0 or origin_z != 0.0:
            var staged_w = World()
            var staged_ents = List[Entity]()
            Self._snapshot_cell_to_staged(
                world, registry, cell.entities, staged_w, staged_ents, origin_x, origin_z
            )
            data = scene.save_flscnb_entities(staged_w, registry, staged_ents)
        else:
            data = scene.save_flscnb_entities(world, registry, cell.entities)
        var digest = fnv64(data)
        if digest != cell.baseline:
            if not make_dirs(self.save_directory) or not write_file_durable(self._save_path(cell.index), data):
                raise Error("could not save streamed cell: " + self.cells[cell.index].id)
            cell.baseline = digest
            self.saves += 1

    def checkpoint(
        mut self,
        world: World,
        registry: ComponentRegistry,
        origin_x: Float64 = 0.0,
        origin_z: Float64 = 0.0,
    ) raises:
        """Persist changes in the current window, including a partially completed transition."""
        for i in range(len(self._resident)):
            self._save(world, registry, i, origin_x, origin_z)

    def _unload(mut self, mut world: World, i: Int):
        ref cell = self._resident[i]
        for id in cell.actor_ids:
            _ = self._actors.pop(id, NULL_ENTITY)
        for j in range(len(cell.entities) - 1, -1, -1):
            if world.is_alive(cell.entities[j]):
                _ = world.despawn(cell.entities[j])
        _ = self._resident.pop(i)

    def unload_all(
        mut self,
        mut world: World,
        registry: ComponentRegistry,
        origin_x: Float64 = 0.0,
        origin_z: Float64 = 0.0,
    ) raises:
        self.checkpoint(world, registry, origin_x, origin_z)
        while len(self._resident) > 0:
            self._unload(world, len(self._resident) - 1)
            self.evictions += 1

    def _load(
        mut self,
        mut world: World,
        registry: ComponentRegistry,
        mut assets: AssetServer,
        idx: Int,
        origin_x: Float64 = 0.0,
        origin_z: Float64 = 0.0,
    ) raises:
        var scene = Scene(self.cells[idx].id)
        var members = List[Entity]()
        var saved = self._save_path(idx)
        if self.save_directory.byte_length() > 0 and file_size(saved) >= 0:
            var data = read_bytes(saved)
            self.peak_cell_source_bytes = max(self.peak_cell_source_bytes, len(data))
            members = scene.load_flscnb_bytes(world, registry, data, clear_existing=False)
        else:
            var path = self.cells[idx].scene_path
            var handle = assets.load_raw(path)
            var data = assets.raws.get_ptr(handle)
            if not data:
                raise Error("missing world cell scene: " + path)
            self.peak_cell_source_bytes = max(self.peak_cell_source_bytes, len(data.value()[].bytes))
            try:
                if path.endswith(".flscnb"):
                    members = scene.load_flscnb_bytes(world, registry, data.value()[].bytes, clear_existing=False)
                else:
                    members = scene.load_flscn_bytes(world, registry, data.value()[].bytes, clear_existing=False)
            except err:
                _release_cell_source(assets, handle)
                raise err^
            _release_cell_source(assets, handle)
        var ids = List[String]()
        for entity in members:
            var actor = world.get_ptr[CellActor](entity)
            if actor:
                var id = self.cells[idx].id + "/" + actor.value()[].id
                if id in self._actors:
                    for old in ids:
                        _ = self._actors.pop(old, NULL_ENTITY)
                    for j in range(len(members) - 1, -1, -1):
                        _ = world.despawn(members[j])
                    raise Error("duplicate live world actor: " + id)
                self._actors[id] = entity
                ids.append(id)
        var baseline = UInt64(0)
        if self.save_directory.byte_length() > 0:
            scene.name = self.cells[idx].id
            baseline = fnv64(scene.save_flscnb_entities(world, registry, members))
        # Shift freshly loaded canonical world-space roots into the active local origin frame.
        _shift_cell_transforms(world, members, -origin_x, -origin_z)
        self._resident.append(_ResidentCell(idx, members^, ids^, baseline))

    def update(
        mut self, mut world: World, mut registry: ComponentRegistry, mut assets: AssetServer,
        focus: Vec3, load_budget: Int = 1, time_budget_ms: Float64 = 0,
        origin_x: Float64 = 0.0, origin_z: Float64 = 0.0,
    ) raises -> Bool:
        """Advance the window by at most load_budget synchronous loads. True means ready.
        A positive time budget stops scheduling additional cells once elapsed. The first load
        and final eviction/save work can exceed the budget; each individual scene is atomic.
        """
        if self.radius < 0 or not isfinite(self.cell_size) or self.cell_size <= 0 or load_budget <= 0 or not isfinite(time_budget_ms) or time_budget_ms < 0:
            raise Error("invalid world streaming window or budget")
        var fx = floor((origin_x + Float64(focus.x)) / Float64(self.cell_size))
        var fz = floor((origin_z + Float64(focus.z)) / Float64(self.cell_size))
        if not (fx >= -2147483648 and fx <= 2147483647 and fz >= -2147483648 and fz <= 2147483647):
            raise Error("world streaming focus exceeds grid coordinates")
        var x = Int(fx)
        var z = Int(fz)
        var targets = List[Int]()
        # Wide windows on sparse maps scan the manifest. Typical windows use the coordinate index.
        if self.radius > 1024 or (2 * self.radius + 1) ** 2 > len(self.cells):
            for i in range(len(self.cells)):
                if abs(self.cells[i].x - x) <= self.radius and abs(self.cells[i].z - z) <= self.radius:
                    targets.append(i)
        else:
            for cz in range(max(-2147483648, z - self.radius), min(2147483647, z + self.radius) + 1):
                for cx in range(max(-2147483648, x - self.radius), min(2147483647, x + self.radius) + 1):
                    var hit = self._grid.get(Self._key(cx, cz))
                    if hit:
                        targets.append(hit.value())
        if registry.find_by_fourcc(CellActor.SCHEMA_FOURCC) < 0:
            registry.register[CellActor]()
        var started = monotonic() if time_budget_ms > 0 else 0
        var previous = len(self._resident)
        var pending = 0
        var added = 0
        try:
            for idx in targets:
                var present = False
                for i in range(previous):
                    if self._resident[i].index == idx:
                        present = True
                        break
                if present:
                    continue
                if added == load_budget or (
                    added > 0 and time_budget_ms > 0 and Float64(monotonic() - started) >= time_budget_ms * 1e6
                ):
                    pending += 1
                    continue
                self._load(world, registry, assets, idx, origin_x, origin_z)
                added += 1
            # Make outgoing edits durable before removing a single previous cell.
            for i in range(previous):
                ref cell = self.cells[self._resident[i].index]
                if abs(cell.x - x) > self.radius or abs(cell.z - z) > self.radius:
                    self._save(world, registry, i, origin_x, origin_z)
        except err:
            while len(self._resident) > previous:
                self._unload(world, len(self._resident) - 1)
            raise err^
        for i in range(previous - 1, -1, -1):
            ref cell = self.cells[self._resident[i].index]
            if abs(cell.x - x) > self.radius or abs(cell.z - z) > self.radius:
                self._unload(world, i)
                self.evictions += 1
        self.loads += added
        return pending == 0

    def _is_inflight_load(self, cell_idx: Int) -> Bool:
        for i in range(len(self._inflight_loads)):
            ref ctx = Pointer[_CellLoadJobCtx, ImmutAnyOrigin](unsafe_from_address=self._inflight_loads[i])[unsafe_offset=0]
            if ctx.cell_idx == cell_idx:
                return True
        return False

    def _retire_completed_saves(mut self, mut pool: JobPool, wait_all: Bool = False) raises:
        var i = len(self._inflight_saves) - 1
        var first_err = String("")
        while i >= 0:
            var addr = self._inflight_saves[i]
            ref ctx = Pointer[_CellSaveJobCtx, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0]
            if wait_all:
                pool.wait(ctx.job_handle)
            if pool.finished(ctx.job_handle):
                if not ctx.ok and first_err.byte_length() == 0:
                    first_err = ctx.error_msg
                elif ctx.ok and ctx.did_write:
                    self.saves += 1
                _ = self._inflight_saves.pop(i)
                _free_save_ctx(addr)
            i -= 1
        if first_err.byte_length() > 0:
            raise Error(first_err)

    def _wait_inflight_save_for_cell(mut self, mut pool: JobPool, cell_idx: Int) raises:
        """Waits ONLY for an in-flight save matching `cell_idx` (never stalls on unrelated cells)."""
        var i = len(self._inflight_saves) - 1
        var first_err = String("")
        while i >= 0:
            var addr = self._inflight_saves[i]
            ref ctx = Pointer[_CellSaveJobCtx, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0]
            if ctx.cell_idx == cell_idx:
                pool.wait(ctx.job_handle)
                if not ctx.ok and first_err.byte_length() == 0:
                    first_err = ctx.error_msg
                elif ctx.ok and ctx.did_write:
                    self.saves += 1
                _ = self._inflight_saves.pop(i)
                _free_save_ctx(addr)
            i -= 1
        if first_err.byte_length() > 0:
            raise Error(first_err)

    @staticmethod
    def _snapshot_cell_to_staged(
        world: World,
        registry: ComponentRegistry,
        entities: List[Entity],
        mut staged: World,
        mut staged_ents: List[Entity],
        origin_x: Float64 = 0.0,
        origin_z: Float64 = 0.0,
    ):
        """Fast main-thread entity snapshot into an isolated staging `World` so `save_flscnb_entities`
        and `lz4_pack` execute completely off the main thread. Re-applies `(+origin_x, +origin_z)`
        so persisted cells always use canonical world coordinates."""
        registry.ensure_registered_in_world(staged)
        staged_ents = staged.merge_from_staged(world, entities)
        # Remap intra-cell Parent links from live `world` handles onto `staged_ents`.
        var n_live = len(entities)
        var n_staged = len(staged_ents)
        var live_to_slot = Dict[UInt64, Int]()
        for i in range(n_live):
            var le = entities[i]
            if world.is_alive(le):
                live_to_slot[(UInt64(le.index) << 32) | UInt64(le.generation)] = i
        for i in range(n_staged):
            if staged.has[Parent](staged_ents[i]):
                _ = staged.remove[Parent](staged_ents[i])
            if staged.has[Children](staged_ents[i]):
                _ = staged.remove[Children](staged_ents[i])
        for i in range(min(n_live, n_staged)):
            var p_opt = world.get_ptr[Parent](entities[i])
            if p_opt:
                var pe = p_opt.value()[unsafe_offset=0].entity
                var hit = live_to_slot.get((UInt64(pe.index) << 32) | UInt64(pe.generation))
                if hit and hit.value() < n_staged:
                    _ = set_parent(staged, staged_ents[i], staged_ents[hit.value()])
        _shift_cell_transforms(staged, staged_ents, origin_x, origin_z)

    def flush_async_saves(mut self, mut pool: JobPool) raises:
        """Waits for all off-thread cell eviction saves to complete durably."""
        self._retire_completed_saves(pool, wait_all=True)

    def _commit_loaded_ctx(
        mut self,
        mut world: World,
        registry: ComponentRegistry,
        ctx_addr: Int,
        origin_x: Float64 = 0.0,
        origin_z: Float64 = 0.0,
    ) raises:
        ref ctx = Pointer[_CellLoadJobCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
        if not ctx.ok:
            raise Error(ctx.error_msg if ctx.error_msg.byte_length() > 0 else "async cell load failed")
        self.peak_cell_source_bytes = max(self.peak_cell_source_bytes, ctx.source_bytes_len)
        registry.ensure_registered_in_world(world)
        var members = world.merge_from_staged(ctx.staged_world, ctx.staged_entities)
        # Remap Parent/Children hierarchy links from staged handles to newly committed live handles.
        var n_members = len(members)
        for slot in range(n_members):
            if world.has[Parent](members[slot]):
                _ = world.remove[Parent](members[slot])
            if world.has[Children](members[slot]):
                _ = world.remove[Children](members[slot])
        for slot in range(n_members):
            var p = ctx.parent_slots[slot] if slot < len(ctx.parent_slots) else -1
            if p >= 0 and p < n_members:
                _ = set_parent(world, members[slot], members[p])
        # Remap all non-Parent slot-hooked Entity handles (e.g. BoneSocketComponent) onto live `members`.
        var has_slot_hooks = False
        for ci in range(len(registry.entries)):
            if registry.entries[ci].has_slot_hooks:
                has_slot_hooks = True
                for slot in range(n_members):
                    if registry.has_on_entity(ci, world, members[slot]):
                        registry.resolve_entity_slots(ci, world, members[slot], members)
        var baseline = ctx.baseline
        if ctx.compute_baseline and has_slot_hooks:
            var bscene = Scene(self.cells[ctx.cell_idx].id)
            baseline = fnv64(bscene.save_flscnb_entities(world, registry, members))
        # Shift freshly committed canonical world-space roots into the active local origin frame.
        _shift_cell_transforms(world, members, -origin_x, -origin_z)
        # Register CellActors and rollback cleanly on duplicate actor ID.
        var ids = List[String]()
        for entity in members:
            var actor = world.get_ptr[CellActor](entity)
            if actor:
                var id = self.cells[ctx.cell_idx].id + "/" + actor.value()[].id
                if id in self._actors:
                    for old in ids:
                        _ = self._actors.pop(old, NULL_ENTITY)
                    for j in range(len(members) - 1, -1, -1):
                        _ = world.despawn(members[j])
                    raise Error("duplicate live world actor: " + id)
                self._actors[id] = entity
                ids.append(id)
        self._resident.append(_ResidentCell(ctx.cell_idx, members^, ids^, baseline))
        self.loads += 1

    def update_async(
        mut self,
        mut world: World,
        mut registry: ComponentRegistry,
        mut assets: AssetServer,
        mut pool: JobPool,
        focus: Vec3,
        load_budget: Int = 1,
        time_budget_ms: Float64 = 0,
        wait_for_loads: Bool = False,
        origin_x: Float64 = 0.0,
        origin_z: Float64 = 0.0,
    ) raises -> Bool:
        """Two-phase `JobPool`-backed async world streamer:
        - Worker threads perform cell file I/O, LZ4/JSON/binary single-pass decode into a staged `World`,
          baseline digest calculation, and off-thread eviction serialization (`save_flscnb_entities` +
          `lz4_pack` + durable `fsync` + `rename`).
        - Main thread commits completed staged cells via single-pass `World.merge_from_staged` within
          `time_budget_ms`, using `Float64` `WorldOrigin` offsets for unbounded open-world precision.
        Returns `True` when all cells inside `radius` are resident and no async loads remain pending.
        """
        if (
            self.radius < 0
            or not isfinite(self.cell_size)
            or self.cell_size <= 0
            or load_budget <= 0
            or not isfinite(time_budget_ms)
            or time_budget_ms < 0
        ):
            raise Error("invalid world streaming window or budget")
        var fx = floor((origin_x + Float64(focus.x)) / Float64(self.cell_size))
        var fz = floor((origin_z + Float64(focus.z)) / Float64(self.cell_size))
        if not (fx >= -2147483648 and fx <= 2147483647 and fz >= -2147483648 and fz <= 2147483647):
            raise Error("world streaming focus exceeds grid coordinates")
        var x = Int(fx)
        var z = Int(fz)
        var unload_r = self._effective_unload_radius()

        if registry.find_by_fourcc(CellActor.SCHEMA_FOURCC) < 0:
            registry.register[CellActor]()

        # 1. Retire finished off-thread eviction saves.
        self._retire_completed_saves(pool, wait_all=False)

        # 2. Commit finished off-thread cell loads within `time_budget_ms`.
        var started = monotonic() if time_budget_ms > 0 else 0
        var committed = 0
        var li = 0
        while li < len(self._inflight_loads):
            var addr = self._inflight_loads[li]
            ref ctx = Pointer[_CellLoadJobCtx, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0]
            if wait_for_loads:
                pool.wait(ctx.job_handle)
            if not pool.finished(ctx.job_handle):
                li += 1
                continue
            if committed > 0 and time_budget_ms > 0 and Float64(monotonic() - started) >= time_budget_ms * 1e6:
                break
            _ = self._inflight_loads.pop(li)
            ref cell_meta = self.cells[ctx.cell_idx]
            var still_wanted = abs(cell_meta.x - x) <= unload_r and abs(cell_meta.z - z) <= unload_r
            if still_wanted:
                try:
                    self._commit_loaded_ctx(world, registry, addr, origin_x, origin_z)
                    committed += 1
                except err:
                    _free_load_ctx(addr)
                    raise err^
            _free_load_ctx(addr)

        # 3. Compute target cells inside `radius` and dispatch up to `load_budget` new worker jobs.
        var targets = List[Int]()
        if self.radius > 1024 or (2 * self.radius + 1) ** 2 > len(self.cells):
            for i in range(len(self.cells)):
                if abs(self.cells[i].x - x) <= self.radius and abs(self.cells[i].z - z) <= self.radius:
                    targets.append(i)
        else:
            for cz in range(max(-2147483648, z - self.radius), min(2147483647, z + self.radius) + 1):
                for cx in range(max(-2147483648, x - self.radius), min(2147483647, x + self.radius) + 1):
                    var hit = self._grid.get(Self._key(cx, cz))
                    if hit:
                        targets.append(hit.value())

        _ = pool.allocate()
        var dispatched = 0
        var missing = 0
        for idx in targets:
            var present = False
            for i in range(len(self._resident)):
                if self._resident[i].index == idx:
                    present = True
                    break
            if present or self._is_inflight_load(idx):
                continue
            if dispatched >= load_budget:
                missing += 1
                continue
            var saved = self._save_path(idx)
            var disk_path = String("")
            var raw_bytes = List[UInt8]()
            var is_bin: Bool
            if self.save_directory.byte_length() > 0:
                # Wait ONLY if this specific cell has an in-flight save (no global wait_all stall!).
                self._wait_inflight_save_for_cell(pool, idx)
            if self.save_directory.byte_length() > 0 and file_size(saved) >= 0:
                disk_path = saved
                is_bin = True
            else:
                var rel_path = self.cells[idx].scene_path
                is_bin = rel_path.endswith(".flscnb")
                var loose_candidate = (
                    assets.loose_root + "/" + rel_path if assets.loose_root.byte_length() > 0 else String("")
                )
                if loose_candidate.byte_length() > 0 and file_size(loose_candidate) >= 0:
                    disk_path = loose_candidate
                else:
                    var handle = assets.load_raw(rel_path)
                    var data = assets.raws.get_ptr(handle)
                    if not data:
                        raise Error("missing world cell scene: " + rel_path)
                    raw_bytes = data.value()[].bytes.copy()
                    _release_cell_source(assets, handle)

            var ctx = _CellLoadJobCtx(
                idx,
                self.cells[idx].id,
                disk_path,
                raw_bytes^,
                is_bin,
                self.save_directory.byte_length() > 0,
                registry.copy(),
            )
            var ctx_addr = _alloc_load_ctx(ctx^)
            if ctx_addr == 0:
                raise Error("failed to allocate async world cell load context")
            var job = pool.create(_world_cell_load_worker, ctx_addr, chunks=1)
            if job == NO_JOB:
                _world_cell_load_worker(ctx_addr, 0)
                try:
                    self._commit_loaded_ctx(world, registry, ctx_addr, origin_x, origin_z)
                except err:
                    _free_load_ctx(ctx_addr)
                    raise err^
                _free_load_ctx(ctx_addr)
            else:
                Pointer[_CellLoadJobCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0].job_handle = job
                self._inflight_loads.append(ctx_addr)
                pool.submit(job)
                self.async_loads_dispatched += 1
            dispatched += 1

        if wait_for_loads:
            while len(self._inflight_loads) > 0:
                var addr = self._inflight_loads.pop(0)
                ref ctx = Pointer[_CellLoadJobCtx, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0]
                pool.wait(ctx.job_handle)
                try:
                    self._commit_loaded_ctx(world, registry, addr, origin_x, origin_z)
                except err:
                    _free_load_ctx(addr)
                    raise err^
                _free_load_ctx(addr)

        # 4. Evict cells outside `unload_radius`, offloading `save_flscnb_entities` + `lz4_pack` + `write_file_durable` to `JobPool`.
        for i in range(len(self._resident) - 1, -1, -1):
            var cidx = self._resident[i].index
            ref cell = self.cells[cidx]
            if abs(cell.x - x) > unload_r or abs(cell.z - z) > unload_r:
                if self.save_directory.byte_length() > 0:
                    var staged_w = World()
                    var staged_ents = List[Entity]()
                    Self._snapshot_cell_to_staged(
                        world, registry, self._resident[i].entities, staged_w, staged_ents, origin_x, origin_z
                    )
                    var sctx = _CellSaveJobCtx(
                        cidx,
                        self.save_directory,
                        self._save_path(cidx),
                        cell.id,
                        staged_w^,
                        staged_ents^,
                        self._resident[i].baseline,
                        registry.copy(),
                    )
                    var saddr = _alloc_save_ctx(sctx^)
                    if saddr != 0:
                        var sjob = pool.create(_world_cell_save_worker, saddr, chunks=1)
                        if sjob != NO_JOB:
                            Pointer[_CellSaveJobCtx, MutAnyOrigin](unsafe_from_address=saddr)[
                                unsafe_offset=0
                            ].job_handle = sjob
                            self._inflight_saves.append(saddr)
                            pool.submit(sjob)
                            self.async_saves_dispatched += 1
                        else:
                            _world_cell_save_worker(saddr, 0)
                            ref done_ctx = Pointer[_CellSaveJobCtx, ImmutAnyOrigin](unsafe_from_address=saddr)[
                                unsafe_offset=0
                            ]
                            var ok = done_ctx.ok
                            var wrote = done_ctx.did_write
                            _free_save_ctx(saddr)
                            if not ok:
                                raise Error("could not save streamed cell: " + cell.id)
                            if wrote:
                                self.saves += 1
                self._unload(world, i)
                self.evictions += 1

        return missing == 0 and len(self._inflight_loads) == 0


struct WorldStreamingAnchorComponent(Component, Copyable, ImplicitlyCopyable, Movable):
    """Marks the player/camera entity whose world position drives `WorldStreamingPlugin`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.scene.WorldStreamingAnchorComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var active: Bool
    var priority: Int

    def __init__(out self, active: Bool = True, priority: Int = 0):
        self.active = active
        self.priority = priority


struct WorldStreamingResource(Resource, Movable):
    """ECS `Resource` owning a live `WorldCellStreamer` and per-frame streaming budget."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.scene.WorldStreamingResource")

    var streamer: WorldCellStreamer
    var registry: ComponentRegistry
    var enabled: Bool
    var load_budget_per_frame: Int
    var time_budget_ms: Float64
    var last_focus: Vec3
    var last_error: String
    var updates_executed: Int

    def __init__(
        out self,
        var streamer: WorldCellStreamer = WorldCellStreamer(),
        var registry: ComponentRegistry = ComponentRegistry.with_builtins(),
        load_budget_per_frame: Int = 2,
        time_budget_ms: Float64 = 2.0,
    ):
        self.streamer = streamer^
        self.registry = registry^
        self.enabled = True
        self.load_budget_per_frame = max(1, load_budget_per_frame)
        self.time_budget_ms = max(0.0, time_budget_ms)
        self.last_focus = Vec3()
        self.last_error = ""
        self.updates_executed = 0


def _sys_world_streaming_update(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var ws_opt = resources.get_ptr_mut[WorldStreamingResource]()
    var as_opt = resources.get_ptr_mut[AssetServer]()
    if not ws_opt or not as_opt:
        return
    ref ws = ws_opt.value()[unsafe_offset=0]
    if not ws.enabled or len(ws.streamer.cells) == 0:
        return

    var anchor_mask = world.bit_for[WorldStreamingAnchorComponent]()
    var ents = world.query_entities(anchor_mask)
    var best_prio = -2147483648
    var found_anchor = False
    var focus = ws.last_focus
    for i in range(len(ents)):
        var e = ents[i]
        var a_opt = world.get_ptr[WorldStreamingAnchorComponent](e)
        if not a_opt or not a_opt.value()[unsafe_offset=0].active:
            continue
        var prio = a_opt.value()[unsafe_offset=0].priority
        if not found_anchor or prio >= best_prio:
            var gt_opt = world.get_ptr[GlobalTransform](e)
            if gt_opt:
                focus = gt_opt.value()[unsafe_offset=0].translation
            else:
                var lt_opt = world.get_ptr[LocalTransform](e)
                if lt_opt:
                    focus = lt_opt.value()[unsafe_offset=0].translation
            best_prio = prio
            found_anchor = True
    if not found_anchor:
        return
    var origin_x = 0.0
    var origin_z = 0.0
    var wo_opt = resources.get_ptr_mut[WorldOrigin]()
    if wo_opt:
        ref wo = wo_opt.value()[unsafe_offset=0]
        var tcache_opt = resources.get_ptr_mut[TransformPropagationCache]()
        var tcache_addr = Int(tcache_opt.value()) if tcache_opt else 0
        var rb = wo.maybe_rebase(world, focus, tcache_addr)
        focus = rb[1]
        origin_x = wo.origin_x
        origin_z = wo.origin_z
    ws.last_focus = focus
    try:
        ref pool = _pool_ptr[unsafe_offset=0]
        if pool.allocated():
            _ = ws.streamer.update_async(
                world,
                ws.registry,
                as_opt.value()[unsafe_offset=0],
                pool,
                focus,
                ws.load_budget_per_frame,
                ws.time_budget_ms,
                wait_for_loads=not pool.ready(),
                origin_x=origin_x,
                origin_z=origin_z,
            )
        else:
            _ = ws.streamer.update(
                world,
                ws.registry,
                as_opt.value()[unsafe_offset=0],
                focus,
                ws.load_budget_per_frame,
                ws.time_budget_ms,
                origin_x=origin_x,
                origin_z=origin_z,
            )
        ws.updates_executed += 1
        ws.last_error = ""
    except err:
        ws.last_error = String(err)


struct WorldStreamingPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers `WorldStreamingAnchorComponent`, `CellActor`, `WorldStreamingResource`, and `STAGE_PRE_UPDATE` cell streaming."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        _ = app.world.register_component[CellActor]()
        _ = app.world.register_component[WorldStreamingAnchorComponent]()
        if not app.resources.has[WorldStreamingResource]():
            app.insert_resource[WorldStreamingResource](WorldStreamingResource())
        if not app.resources.has[WorldOrigin]():
            app.insert_resource[WorldOrigin](WorldOrigin())
        if app.has_system(STAGE_PRE_UPDATE, "flint.scene.world_stream"):
            return
        _ = app.add_system(
            STAGE_PRE_UPDATE,
            "flint.scene.world_stream",
            _sys_world_streaming_update,
            exclusive=True,
        )
