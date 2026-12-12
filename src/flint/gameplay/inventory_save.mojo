"""Grid/Slot Inventory & Versioned `BlobWriter`/`BlobReader` Save-Slot Manager (`flint.gameplay.inventory_save`).

Provides:
  - `ItemDef`, `ItemCatalog`, `InventoryComponent` (`SerializableComponent`): 2D spatial
    grid packing (with 90-degree rotation support), stack limits, weight limits, and
    4 equipment slots.
  - `GameplaySaveSnapshot` & `SaveSlotManager`: versioned nested `BlobWriter`/`BlobReader`
    save slots with `hash_list` integrity verification, in-memory fast path + optional
    durable `SaveSlotStore` disk backing.
  - `register_gameplay_codecs(mut ComponentRegistry)`: registers all `flint.gameplay`
    components into Flint's `ComponentRegistry`.
"""
from std.collections import List
from std.math import isfinite, max, min
from flint.core.math import Quat, Vec3
from flint.ecs.world import Component, Entity, STORAGE_TABLE, World, comp_hash64
from flint.core.lz4 import hash_list, lz4_pack, lz4_unpack
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.platform.os import make_dirs, read_bytes, write_file_durable
from flint.scene.transform_hierarchy import SerializableComponent
from flint.scene.scene import ComponentRegistry, Scene
from flint.assets.json import JsonDocument
from flint.app.flow import SaveSlotStore
from flint.gameplay.combat import (
    CombatStateComponent,
    HitboxComponent,
    HurtboxComponent,
)
from flint.gameplay.dialogue_quest import (
    DialogueRunnerComponent,
    QuestLogComponent,
)

comptime EQUIP_SLOT_NONE: Int = -1
comptime EQUIP_SLOT_WEAPON: Int = 0
comptime EQUIP_SLOT_OFFHAND: Int = 1
comptime EQUIP_SLOT_ARMOR: Int = 2
comptime EQUIP_SLOT_ACCESSORY: Int = 3
comptime EQUIP_SLOT_COUNT: Int = 4

comptime SAVE_BLOB_TAG: UInt32 = fourcc("FSAV")
comptime SAVE_BLOB_VERSION: Int = 1
comptime SAVE_BLOB_VERSION_V2: Int = 2
comptime SAVE_BLOB_VERSION_V3: Int = 3  # LZ4-compressed payload via lz4_pack/lz4_unpack
comptime SAVE_META_TAG: UInt32 = fourcc("SMET")
comptime SAVE_PAYLOAD_TAG: UInt32 = fourcc("SPAY")
comptime SAVE_WORLD_ENT_TAG: UInt32 = fourcc("SWEN")
comptime WORLD_SAVE_TAG: UInt32 = fourcc("WSAV")
comptime WORLD_SAVE_VERSION: Int = 1


@fieldwise_init
struct ItemDef(Copyable, Movable):
    var item_id: Int
    var name: String
    var max_stack: Int
    var grid_w: Int
    var grid_h: Int
    var weight: Float32
    var equip_slot: Int

    @staticmethod
    def make(
        item_id: Int,
        name: String,
        max_stack: Int = 1,
        grid_w: Int = 1,
        grid_h: Int = 1,
        weight: Float32 = 1.0,
        equip_slot: Int = EQUIP_SLOT_NONE,
    ) -> Self:
        return Self(
            item_id=item_id,
            name=name,
            max_stack=max(1, max_stack),
            grid_w=max(1, min(8, grid_w)),
            grid_h=max(1, min(8, grid_h)),
            weight=max(Float32(0.0), weight if isfinite(weight) else Float32(1.0)),
            equip_slot=equip_slot,
        )


struct ItemCatalog(Copyable, Movable):
    var items: List[ItemDef]

    def __init__(out self):
        self.items = List[ItemDef]()

    def register(mut self, var item: ItemDef):
        for i in range(len(self.items)):
            if self.items[i].item_id == item.item_id:
                self.items[i] = item^
                return
        self.items.append(item^)

    def find(self, item_id: Int) -> Int:
        for i in range(len(self.items)):
            if self.items[i].item_id == item_id:
                return i
        return -1


@fieldwise_init
struct InventoryItemEntry(Copyable, ImplicitlyCopyable, Movable):
    var item_id: Int
    var quantity: Int
    var grid_x: Int
    var grid_y: Int
    var grid_w: Int
    var grid_h: Int
    var rotated: Bool


struct InventoryComponent(SerializableComponent):
    """2D Grid + Equipment-Slot Inventory (`ComponentRegistry`-serializable)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.gameplay.InventoryComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "InventoryComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("GINV")
    comptime SCHEMA_VERSION: Int = 1

    var grid_cols: Int
    var grid_rows: Int
    var max_weight: Float32
    var currency: Int
    var entries: List[InventoryItemEntry]
    var equipped: Array[Int, EQUIP_SLOT_COUNT]

    def __init__(out self, grid_cols: Int = 8, grid_rows: Int = 6, max_weight: Float32 = 100.0):
        self.grid_cols = max(1, min(32, grid_cols))
        self.grid_rows = max(1, min(32, grid_rows))
        self.max_weight = max(Float32(1.0), max_weight if isfinite(max_weight) else Float32(100.0))
        self.currency = 0
        self.entries = List[InventoryItemEntry]()
        self.equipped = Array[Int, EQUIP_SLOT_COUNT](fill=-1)

    def _cell_occupied(self, cx: Int, cy: Int) -> Bool:
        for i in range(len(self.entries)):
            ref e = self.entries[i]
            if cx >= e.grid_x and cx < e.grid_x + e.grid_w and cy >= e.grid_y and cy < e.grid_y + e.grid_h:
                return True
        return False

    def has_space_at(self, gx: Int, gy: Int, gw: Int, gh: Int) -> Bool:
        if gx < 0 or gy < 0 or gx + gw > self.grid_cols or gy + gh > self.grid_rows:
            return False
        for y in range(gy, gy + gh):
            for x in range(gx, gx + gw):
                if self._cell_occupied(x, y):
                    return False
        return True

    def total_weight(self, catalog: ItemCatalog) -> Float32:
        var w = Float32(0.0)
        for i in range(len(self.entries)):
            var idx = catalog.find(self.entries[i].item_id)
            if idx >= 0:
                w += catalog.items[idx].weight * Float32(self.entries[i].quantity)
        return w

    def count_item(self, item_id: Int) -> Int:
        var total = 0
        for i in range(len(self.entries)):
            if self.entries[i].item_id == item_id:
                total += self.entries[i].quantity
        return total

    def add_item(mut self, catalog: ItemCatalog, item_id: Int, quantity: Int) -> Int:
        """Adds up to `quantity` units respecting stack limits, weight budget, and 2D grid space.
        Returns actual quantity added."""
        if quantity <= 0:
            return 0
        var cidx = catalog.find(item_id)
        if cidx < 0:
            return 0
        ref idef = catalog.items[cidx]
        var remaining = quantity
        var cur_w = self.total_weight(catalog)

        # 1. Fill existing stacks
        if idef.max_stack > 1:
            for i in range(len(self.entries)):
                if remaining <= 0:
                    break
                if self.entries[i].item_id == item_id and self.entries[i].quantity < idef.max_stack:
                    var room = idef.max_stack - self.entries[i].quantity
                    var add_n = min(remaining, room)
                    if idef.weight > Float32(0.0):
                        var max_by_w = Int((self.max_weight - cur_w + Float32(1.0e-4)) / idef.weight)
                        add_n = min(add_n, max(0, max_by_w))
                    if add_n > 0:
                        self.entries[i].quantity += add_n
                        cur_w += idef.weight * Float32(add_n)
                        remaining -= add_n

        # 2. Place new stacks into first free 2D grid rectangle (trying unrotated then 90-deg rotated)
        while remaining > 0:
            var chunk = min(remaining, idef.max_stack)
            if idef.weight > Float32(0.0):
                var max_by_w = Int((self.max_weight - cur_w + Float32(1.0e-4)) / idef.weight)
                chunk = min(chunk, max(0, max_by_w))
            if chunk <= 0:
                break
            var placed = False
            for rot_try in range(2):
                var gw = idef.grid_w if rot_try == 0 else idef.grid_h
                var gh = idef.grid_h if rot_try == 0 else idef.grid_w
                if rot_try == 1 and gw == idef.grid_w and gh == idef.grid_h:
                    break
                for gy in range(self.grid_rows - gh + 1):
                    for gx in range(self.grid_cols - gw + 1):
                        if self.has_space_at(gx, gy, gw, gh):
                            self.entries.append(
                                InventoryItemEntry(item_id, chunk, gx, gy, gw, gh, rot_try == 1)
                            )
                            cur_w += idef.weight * Float32(chunk)
                            remaining -= chunk
                            placed = True
                            break
                    if placed:
                        break
                if placed:
                    break
            if not placed:
                break

        return quantity - remaining

    def remove_item(mut self, item_id: Int, quantity: Int) -> Int:
        if quantity <= 0:
            return 0
        var remaining = quantity
        var i = len(self.entries) - 1
        while i >= 0 and remaining > 0:
            if self.entries[i].item_id == item_id:
                var take = min(remaining, self.entries[i].quantity)
                self.entries[i].quantity -= take
                remaining -= take
                if self.entries[i].quantity <= 0:
                    _ = self.entries.pop(i)
            i -= 1
        return quantity - remaining

    def equip_item(mut self, catalog: ItemCatalog, item_id: Int) -> Bool:
        var cidx = catalog.find(item_id)
        if cidx < 0:
            return False
        var slot = catalog.items[cidx].equip_slot
        if slot < 0 or slot >= EQUIP_SLOT_COUNT or self.count_item(item_id) <= 0:
            return False
        self.equipped[slot] = item_id
        return True

    def unequip_slot(mut self, slot: Int) -> Int:
        if slot < 0 or slot >= EQUIP_SLOT_COUNT:
            return -1
        var prev = self.equipped[slot]
        self.equipped[slot] = -1
        return prev

    def apply_quest_item_deltas(mut self, catalog: ItemCatalog, mut quest_log: QuestLogComponent):
        """Synchronizes pending give/take item rewards emitted by `QuestLogComponent`."""
        for i in range(len(quest_log.pending_item_deltas)):
            var d = quest_log.pending_item_deltas[i]
            if d.delta_qty > 0:
                _ = self.add_item(catalog, d.item_id, d.delta_qty)
            elif d.delta_qty < 0:
                _ = self.remove_item(d.item_id, -d.delta_qty)
        quest_log.pending_item_deltas.clear()

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.grid_cols)
        out.integer(self.grid_rows)
        out.f32(self.max_weight)
        out.integer(self.currency)
        for s in range(EQUIP_SLOT_COUNT):
            out.integer(self.equipped[s])
        out.integer(len(self.entries))
        for i in range(len(self.entries)):
            ref e = self.entries[i]
            out.integer(e.item_id)
            out.integer(e.quantity)
            out.integer(e.grid_x)
            out.integer(e.grid_y)
            out.integer(e.grid_w)
            out.integer(e.grid_h)
            out.boolean(e.rotated)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var cols = max(1, reader.integer())
        var rows = max(1, reader.integer())
        var max_w = max(Float32(1.0), reader.f32())
        var inv = Self(cols, rows, max_w)
        inv.currency = reader.integer()
        for s in range(EQUIP_SLOT_COUNT):
            inv.equipped[s] = reader.integer()
        var n_ent = max(0, reader.integer())
        for _ in range(n_ent):
            var iid = reader.integer()
            var qty = reader.integer()
            var gx = reader.integer()
            var gy = reader.integer()
            var gw = max(1, reader.integer())
            var gh = max(1, reader.integer())
            var rot = reader.boolean()
            inv.entries.append(InventoryItemEntry(iid, qty, gx, gy, gw, gh, rot))
        return inv^

    def write_json(self) -> String:
        var s = String('{"grid_cols":') + String(self.grid_cols)
        s += ',"grid_rows":' + String(self.grid_rows)
        s += ',"max_weight":' + String(Float64(self.max_weight))
        s += ',"currency":' + String(self.currency)
        s += ',"equipped":['
        for i in range(EQUIP_SLOT_COUNT):
            if i > 0:
                s += ","
            s += String(self.equipped[i])
        s += '],"entries":['
        for i in range(len(self.entries)):
            if i > 0:
                s += ","
            ref e = self.entries[i]
            s += '{"id":' + String(e.item_id)
            s += ',"qty":' + String(e.quantity)
            s += ',"x":' + String(e.grid_x)
            s += ',"y":' + String(e.grid_y)
            s += ',"w":' + String(e.grid_w)
            s += ',"h":' + String(e.grid_h)
            s += ',"rot":' + ("true" if e.rotated else "false") + "}"
        s += "]}"
        return s

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var cols = max(1, doc.integer(doc.object_get(node, "grid_cols"), 8))
        var rows = max(1, doc.integer(doc.object_get(node, "grid_rows"), 6))
        var max_w = Float32(doc.number(doc.object_get(node, "max_weight"), 100.0))
        var inv = Self(cols, rows, max_w)
        inv.currency = doc.integer(doc.object_get(node, "currency"), 0)
        var eq_arr = doc.object_get(node, "equipped")
        for i in range(min(EQUIP_SLOT_COUNT, doc.array_size(eq_arr))):
            inv.equipped[i] = doc.integer(doc.at(eq_arr, i), -1)
        var ent_arr = doc.object_get(node, "entries")
        for i in range(doc.array_size(ent_arr)):
            var eo = doc.at(ent_arr, i)
            inv.entries.append(
                InventoryItemEntry(
                    doc.integer(doc.object_get(eo, "id"), 0),
                    doc.integer(doc.object_get(eo, "qty"), 1),
                    doc.integer(doc.object_get(eo, "x"), 0),
                    doc.integer(doc.object_get(eo, "y"), 0),
                    max(1, doc.integer(doc.object_get(eo, "w"), 1)),
                    max(1, doc.integer(doc.object_get(eo, "h"), 1)),
                    doc.boolean(doc.object_get(eo, "rot"), False),
                )
            )
        return inv^


# ---------------------------------------------------------------------------
# Versioned BlobWriter / BlobReader Save-Slot Manager
# ---------------------------------------------------------------------------


struct SavedWorldEntity(Copyable, Movable):
    """Serialized NPC / world entity record persisted inside multi-entity `GameplaySaveSnapshot` v2."""
    var entity_id: Int
    var name: String
    var pos: Vec3
    var rot: Quat
    var has_combat: Bool
    var combat: CombatStateComponent
    var has_quest_log: Bool
    var quest_log: QuestLogComponent
    var has_inventory: Bool
    var inventory: InventoryComponent
    var visited_dialogue_nodes: List[Int]

    def __init__(out self, entity_id: Int = 0, name: String = ""):
        self.entity_id = entity_id
        self.name = name
        self.pos = Vec3()
        self.rot = Quat()
        self.has_combat = False
        self.combat = CombatStateComponent()
        self.has_quest_log = False
        self.quest_log = QuestLogComponent()
        self.has_inventory = False
        self.inventory = InventoryComponent()
        self.visited_dialogue_nodes = List[Int]()

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.name = copy.name
        self.pos = copy.pos
        self.rot = copy.rot
        self.has_combat = copy.has_combat
        self.combat = copy.combat.copy()
        self.has_quest_log = copy.has_quest_log
        self.quest_log = copy.quest_log.copy()
        self.has_inventory = copy.has_inventory
        self.inventory = copy.inventory.copy()
        self.visited_dialogue_nodes = copy.visited_dialogue_nodes.copy()


struct GameplaySaveSnapshot(Copyable, Movable):
    """Versioned v2 gameplay save payload persisting player + multi-entity world/NPC state,
    dialogue history, and narrative flags (100% backwards-compatible with v1 snapshots)."""
    var label: String
    var tick: Int
    var player_pos: Vec3
    var player_rot: Quat
    var combat: CombatStateComponent
    var quest_log: QuestLogComponent
    var inventory: InventoryComponent
    var world_entities: List[SavedWorldEntity]
    var dialogue_visited_nodes: List[Int]
    var narrative_flags: List[String]

    def __init__(out self, label: String = "autosave", tick: Int = 0):
        self.label = label
        self.tick = tick
        self.player_pos = Vec3()
        self.player_rot = Quat()
        self.combat = CombatStateComponent()
        self.quest_log = QuestLogComponent()
        self.inventory = InventoryComponent()
        self.world_entities = List[SavedWorldEntity]()
        self.dialogue_visited_nodes = List[Int]()
        self.narrative_flags = List[String]()

    def __init__(out self, *, copy: Self):
        self.label = copy.label
        self.tick = copy.tick
        self.player_pos = copy.player_pos
        self.player_rot = copy.player_rot
        self.combat = copy.combat.copy()
        self.quest_log = copy.quest_log.copy()
        self.inventory = copy.inventory.copy()
        self.world_entities = copy.world_entities.copy()
        self.dialogue_visited_nodes = copy.dialogue_visited_nodes.copy()
        self.narrative_flags = copy.narrative_flags.copy()

    def add_world_entity(mut self, var ent: SavedWorldEntity):
        self.world_entities.append(ent^)

    def serialize_blob(self, compress: Bool = True) -> List[UInt8]:
        # Encode inner payload first so we can stamp its exact hash_list checksum
        var write_ver = (
            SAVE_BLOB_VERSION_V2
            if (
                len(self.world_entities) > 0
                or len(self.dialogue_visited_nodes) > 0
                or len(self.narrative_flags) > 0
            )
            else SAVE_BLOB_VERSION
        )
        var pay = BlobWriter()
        pay.begin(SAVE_PAYLOAD_TAG, write_ver)
        pay.text(self.label)
        pay.integer(self.tick)
        pay.vec3(self.player_pos)
        pay.quat(self.player_rot)
        pay.begin(CombatStateComponent.SCHEMA_FOURCC, CombatStateComponent.SCHEMA_VERSION)
        self.combat.write_bin(pay)
        pay.end()
        pay.begin(QuestLogComponent.SCHEMA_FOURCC, QuestLogComponent.SCHEMA_VERSION)
        self.quest_log.write_bin(pay)
        pay.end()
        pay.begin(InventoryComponent.SCHEMA_FOURCC, InventoryComponent.SCHEMA_VERSION)
        self.inventory.write_bin(pay)
        pay.end()

        if write_ver >= SAVE_BLOB_VERSION_V2:
            pay.integer(len(self.dialogue_visited_nodes))
            for i in range(len(self.dialogue_visited_nodes)):
                pay.integer(self.dialogue_visited_nodes[i])
            pay.integer(len(self.narrative_flags))
            for i in range(len(self.narrative_flags)):
                pay.text(self.narrative_flags[i])
            pay.integer(len(self.world_entities))
            for i in range(len(self.world_entities)):
                ref we = self.world_entities[i]
                pay.begin(SAVE_WORLD_ENT_TAG, SAVE_BLOB_VERSION_V2)
                pay.integer(we.entity_id)
                pay.text(we.name)
                pay.vec3(we.pos)
                pay.quat(we.rot)
                pay.boolean(we.has_combat)
                if we.has_combat:
                    pay.begin(CombatStateComponent.SCHEMA_FOURCC, CombatStateComponent.SCHEMA_VERSION)
                    we.combat.write_bin(pay)
                    pay.end()
                pay.boolean(we.has_quest_log)
                if we.has_quest_log:
                    pay.begin(QuestLogComponent.SCHEMA_FOURCC, QuestLogComponent.SCHEMA_VERSION)
                    we.quest_log.write_bin(pay)
                    pay.end()
                pay.boolean(we.has_inventory)
                if we.has_inventory:
                    pay.begin(InventoryComponent.SCHEMA_FOURCC, InventoryComponent.SCHEMA_VERSION)
                    we.inventory.write_bin(pay)
                    pay.end()
                pay.integer(len(we.visited_dialogue_nodes))
                for vi in range(len(we.visited_dialogue_nodes)):
                    pay.integer(we.visited_dialogue_nodes[vi])
                pay.end()

        pay.end()

        var stored = lz4_pack(pay.data) if compress else pay.data.copy()
        var outer_ver = SAVE_BLOB_VERSION_V3 if compress else write_ver
        var checksum = hash_list(stored)

        var outer = BlobWriter()
        outer.begin(SAVE_BLOB_TAG, outer_ver)
        outer.begin(SAVE_META_TAG, outer_ver)
        outer.u64(checksum)
        outer.integer(len(stored))
        outer.end()
        for i in range(len(stored)):
            outer.u8(stored[i])
        outer.end()
        return outer.data.copy()

    @staticmethod
    def deserialize_blob(var bytes: List[UInt8]) raises -> Self:
        var reader = BlobReader(bytes^)
        var outer_ver = reader.enter(SAVE_BLOB_TAG, SAVE_BLOB_VERSION_V3)
        _ = reader.enter(SAVE_META_TAG, SAVE_BLOB_VERSION_V3)
        var expected_checksum = reader.u64()
        var payload_len = reader.integer()
        reader.leave()

        if payload_len <= 0 or reader.offset + payload_len > reader.limit():
            raise Error("Corrupt save blob payload length")
        var stored_bytes = List[UInt8](capacity=payload_len)
        for i in range(payload_len):
            stored_bytes.append(reader.data[reader.offset + i])
        var actual_checksum = hash_list(stored_bytes)
        if actual_checksum != expected_checksum:
            raise Error("Save blob checksum mismatch")

        var pay_bytes = (
            lz4_unpack(stored_bytes) if outer_ver >= SAVE_BLOB_VERSION_V3 else stored_bytes^
        )
        if len(pay_bytes) == 0:
            raise Error("Failed to LZ4-decompress save blob payload")

        var pr = BlobReader(pay_bytes^)
        var pay_ver = pr.enter(SAVE_PAYLOAD_TAG, SAVE_BLOB_VERSION_V2)
        var snap = Self()
        snap.label = pr.text()
        snap.tick = pr.integer()
        snap.player_pos = pr.vec3()
        snap.player_rot = pr.quat()
        var cv = pr.enter(CombatStateComponent.SCHEMA_FOURCC, CombatStateComponent.SCHEMA_VERSION)
        snap.combat = CombatStateComponent.read_bin(pr, cv)
        pr.leave()
        var qv = pr.enter(QuestLogComponent.SCHEMA_FOURCC, QuestLogComponent.SCHEMA_VERSION)
        snap.quest_log = QuestLogComponent.read_bin(pr, qv)
        pr.leave()
        var iv = pr.enter(InventoryComponent.SCHEMA_FOURCC, InventoryComponent.SCHEMA_VERSION)
        snap.inventory = InventoryComponent.read_bin(pr, iv)
        pr.leave()

        if pay_ver >= SAVE_BLOB_VERSION_V2 and outer_ver >= SAVE_BLOB_VERSION_V2:
            var n_vis = max(0, pr.integer())
            for _ in range(n_vis):
                snap.dialogue_visited_nodes.append(pr.integer())
            var n_nf = max(0, pr.integer())
            for _ in range(n_nf):
                snap.narrative_flags.append(pr.text())
            var n_we = max(0, pr.integer())
            for _ in range(n_we):
                _ = pr.enter(SAVE_WORLD_ENT_TAG, SAVE_BLOB_VERSION_V2)
                var we = SavedWorldEntity()
                we.entity_id = pr.integer()
                we.name = pr.text()
                we.pos = pr.vec3()
                we.rot = pr.quat()
                we.has_combat = pr.boolean()
                if we.has_combat:
                    var wcv = pr.enter(CombatStateComponent.SCHEMA_FOURCC, CombatStateComponent.SCHEMA_VERSION)
                    we.combat = CombatStateComponent.read_bin(pr, wcv)
                    pr.leave()
                we.has_quest_log = pr.boolean()
                if we.has_quest_log:
                    var wqv = pr.enter(QuestLogComponent.SCHEMA_FOURCC, QuestLogComponent.SCHEMA_VERSION)
                    we.quest_log = QuestLogComponent.read_bin(pr, wqv)
                    pr.leave()
                we.has_inventory = pr.boolean()
                if we.has_inventory:
                    var wiv = pr.enter(InventoryComponent.SCHEMA_FOURCC, InventoryComponent.SCHEMA_VERSION)
                    we.inventory = InventoryComponent.read_bin(pr, wiv)
                    pr.leave()
                var n_ev = max(0, pr.integer())
                for _ in range(n_ev):
                    we.visited_dialogue_nodes.append(pr.integer())
                pr.leave()
                snap.world_entities.append(we^)

        pr.leave()
        return snap^


struct WorldSaveSnapshot(Copyable, Movable):
    """Canonical `ComponentRegistry`-driven ECS World save snapshot stored as raw LZ4 binary (`WSAV`).
    Captures every registered `SerializableComponent` across the entire `World` without bespoke field lists."""
    var label: String
    var tick: Int
    var scene_lz4: List[UInt8]

    def __init__(out self, label: String = "", tick: Int = 0):
        self.label = label
        self.tick = tick
        self.scene_lz4 = List[UInt8]()

    def __init__(out self, *, copy: Self):
        self.label = copy.label
        self.tick = copy.tick
        self.scene_lz4 = copy.scene_lz4.copy()

    @staticmethod
    def capture(
        world: World,
        registry: ComponentRegistry,
        label: String = "",
        tick: Int = 0,
    ) -> Self:
        var snap = Self(label, tick)
        var ser = Scene()
        snap.scene_lz4 = ser.save_flscnb_bytes(world, registry)
        return snap^

    def restore(
        self,
        mut world: World,
        registry: ComponentRegistry,
        clear_existing: Bool = True,
    ) raises -> List[Entity]:
        var ser = Scene()
        return ser.load_flscnb_bytes(world, registry, self.scene_lz4, clear_existing)

    def serialize_blob(self) -> List[UInt8]:
        var pay = BlobWriter()
        pay.begin(WORLD_SAVE_TAG, WORLD_SAVE_VERSION)
        pay.text(self.label)
        pay.integer(self.tick)
        pay.integer(len(self.scene_lz4))
        for i in range(len(self.scene_lz4)):
            pay.u8(self.scene_lz4[i])
        pay.end()
        var packed = lz4_pack(pay.data)
        var csum = hash_list(packed)
        var outer = BlobWriter()
        outer.begin(SAVE_BLOB_TAG, SAVE_BLOB_VERSION_V3)
        outer.begin(SAVE_META_TAG, SAVE_BLOB_VERSION_V3)
        outer.u64(csum)
        outer.integer(len(packed))
        outer.end()
        for i in range(len(packed)):
            outer.u8(packed[i])
        outer.end()
        return outer.data.copy()

    @staticmethod
    def deserialize_blob(var bytes: List[UInt8]) raises -> Self:
        var reader = BlobReader(bytes^)
        _ = reader.enter(SAVE_BLOB_TAG, SAVE_BLOB_VERSION_V3)
        _ = reader.enter(SAVE_META_TAG, SAVE_BLOB_VERSION_V3)
        var expected_csum = reader.u64()
        var plen = reader.integer()
        reader.leave()
        if plen <= 0 or reader.offset + plen > reader.limit():
            raise Error("Corrupt world save blob length")
        var packed = List[UInt8](capacity=plen)
        for i in range(plen):
            packed.append(reader.data[reader.offset + i])
        if hash_list(packed) != expected_csum:
            raise Error("World save blob checksum mismatch")
        var raw = lz4_unpack(packed)
        if len(raw) == 0:
            raise Error("Failed to LZ4-decompress world save blob")
        var pr = BlobReader(raw^)
        _ = pr.enter(WORLD_SAVE_TAG, WORLD_SAVE_VERSION)
        var snap = Self()
        snap.label = pr.text()
        snap.tick = pr.integer()
        var slen = max(0, pr.integer())
        snap.scene_lz4 = List[UInt8](capacity=slen)
        for _ in range(slen):
            snap.scene_lz4.append(pr.u8())
        pr.leave()
        return snap^


struct _MemSaveSlot(Copyable, Movable):
    var name: String
    var blob: List[UInt8]
    var checksum: UInt64

    def __init__(out self, name: String, var blob: List[UInt8], checksum: UInt64):
        self.name = name
        self.blob = blob^
        self.checksum = checksum


struct SaveSlotManager(Copyable, Movable):
    """Manages versioned raw binary LZ4 `BlobWriter`/`BlobReader` & `ComponentRegistry` save slots
    with atomic durable `.flsav` disk persistence (no hex encoding)."""
    var disk_store: SaveSlotStore
    var mem_slots: List[_MemSaveSlot]

    def __init__(out self, base_dir: String = ""):
        self.disk_store = SaveSlotStore(base_dir)
        self.mem_slots = List[_MemSaveSlot]()

    def _find_mem(self, slot_name: String) -> Int:
        for i in range(len(self.mem_slots)):
            if self.mem_slots[i].name == slot_name:
                return i
        return -1

    def _binary_slot_path(self, slot_name: String) -> String:
        return self.disk_store.base_dir + "/" + slot_name + ".flsav"

    def _write_slot_bytes(mut self, slot_name: String, blob: List[UInt8]) -> Bool:
        if not SaveSlotStore._is_valid_slot_name(slot_name):
            return False
        var csum = hash_list(blob)
        var idx = self._find_mem(slot_name)
        if idx >= 0:
            self.mem_slots[idx] = _MemSaveSlot(slot_name, blob.copy(), csum)
        else:
            self.mem_slots.append(_MemSaveSlot(slot_name, blob.copy(), csum))
        if self.disk_store.base_dir.byte_length() > 0:
            _ = make_dirs(self.disk_store.base_dir)
            var blob_mut = blob.copy()
            return write_file_durable(self._binary_slot_path(slot_name), blob_mut)
        return True

    def _read_slot_bytes(self, slot_name: String) raises -> List[UInt8]:
        var idx = self._find_mem(slot_name)
        if idx >= 0:
            return self.mem_slots[idx].blob.copy()
        if self.disk_store.base_dir.byte_length() > 0:
            var raw = read_bytes(self._binary_slot_path(slot_name))
            if len(raw) > 0:
                return raw^
        raise Error("Save slot not found: " + slot_name)

    def save_world_slot(
        mut self,
        slot_name: String,
        world: World,
        registry: ComponentRegistry,
        label: String = "",
        tick: Int = 0,
    ) -> Bool:
        """Captures an entire ECS `World` via `ComponentRegistry` and saves raw LZ4 binary `.flsav`."""
        var snap = WorldSaveSnapshot.capture(world, registry, label, tick)
        return self._write_slot_bytes(slot_name, snap.serialize_blob())

    def load_world_slot(
        self,
        slot_name: String,
        mut world: World,
        registry: ComponentRegistry,
        clear_existing: Bool = True,
    ) raises -> Tuple[WorldSaveSnapshot, List[Entity]]:
        """Loads a canonical binary LZ4 `WorldSaveSnapshot` and restores every registered component."""
        var raw = self._read_slot_bytes(slot_name)
        var snap = WorldSaveSnapshot.deserialize_blob(raw^)
        var ents = snap.restore(world, registry, clear_existing)
        return (snap^, ents^)

    def save_slot(mut self, slot_name: String, snapshot: GameplaySaveSnapshot) -> Bool:
        return self._write_slot_bytes(slot_name, snapshot.serialize_blob())

    def load_slot(self, slot_name: String) raises -> GameplaySaveSnapshot:
        var raw = self._read_slot_bytes(slot_name)
        return GameplaySaveSnapshot.deserialize_blob(raw^)

    def has_slot(self, slot_name: String) -> Bool:
        if self._find_mem(slot_name) >= 0:
            return True
        if self.disk_store.base_dir.byte_length() > 0:
            return len(read_bytes(self._binary_slot_path(slot_name))) > 0
        return False


def register_gameplay_codecs(mut reg: ComponentRegistry):
    """Registers all `flint.gameplay` `SerializableComponent` codecs into Flint's `ComponentRegistry`."""
    reg.register[CombatStateComponent]()
    reg.register[HitboxComponent]()
    reg.register[HurtboxComponent]()
    reg.register[QuestLogComponent]()
    reg.register[InventoryComponent]()
    reg.register[DialogueRunnerComponent]()
