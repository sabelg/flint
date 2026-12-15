"""Grid/Slot Inventory & Canonical ECS `WorldSaveSnapshot` Save-Slot Manager (`flint.gameplay.inventory_save`).

Provides:
  - `ItemDef`, `ItemCatalog`, `InventoryComponent` (`SerializableComponent`): 2D spatial
    grid packing (with 90-degree rotation support), stack limits, weight limits, and
    4 equipment slots.
  - `SaveSlotManager`: canonical binary LZ4 `WorldSaveSnapshot` (`FSAV` v4) save slots
    with `hash_list` integrity verification, in-memory fast path + optional durable
    `SaveSlotStore` disk backing.
  - `register_gameplay_codecs(mut ComponentRegistry)`: registers all `flint.gameplay`
    components into Flint's `ComponentRegistry`.
"""
from std.collections import List
from std.math import isfinite, max, min
from flint.app.engine_app import Resource
from flint.ecs.world import Entity, STORAGE_TABLE, World, comp_hash64
from flint.core.lz4 import hash_list
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.platform.os import make_dirs, read_bytes, write_file_durable
from flint.scene.transform_hierarchy import SerializableComponent
from flint.scene.scene import ComponentRegistry
from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote
from flint.app.flow import (
    SaveSlotStore,
    WorldSaveSnapshot,
)
from flint.gameplay.combat import (
    CombatStateComponent,
    HitboxComponent,
    HurtboxComponent,
)
from flint.gameplay.dialogue_quest import (
    DialogueGraph,
    DialogueRunnerComponent,
    QuestDef,
    QuestLogComponent,
)

comptime EQUIP_SLOT_NONE: Int = -1
comptime EQUIP_SLOT_WEAPON: Int = 0
comptime EQUIP_SLOT_OFFHAND: Int = 1
comptime EQUIP_SLOT_ARMOR: Int = 2
comptime EQUIP_SLOT_ACCESSORY: Int = 3
comptime EQUIP_SLOT_COUNT: Int = 4


struct ItemDef(Copyable, Movable):
    var item_id: Int
    var name: String
    var max_stack: Int
    var grid_w: Int
    var grid_h: Int
    var weight: Float32
    var equip_slot: Int
    var weapon_damage_bonus: Float32
    var armor_mitigation: Float32
    var heal_hp: Float32
    var restore_stamina: Float32
    var damage_buff_mult: Float32
    var damage_buff_sec: Float32
    var consumable: Bool

    def __init__(
        out self,
        item_id: Int,
        var name: String,
        max_stack: Int = 1,
        grid_w: Int = 1,
        grid_h: Int = 1,
        weight: Float32 = 1.0,
        equip_slot: Int = EQUIP_SLOT_NONE,
        weapon_damage_bonus: Float32 = 0.0,
        armor_mitigation: Float32 = 0.0,
        heal_hp: Float32 = 0.0,
        restore_stamina: Float32 = 0.0,
        damage_buff_mult: Float32 = 1.0,
        damage_buff_sec: Float32 = 0.0,
        consumable: Bool = False,
    ):
        self.item_id = item_id
        self.name = name^
        self.max_stack = max_stack
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.weight = weight
        self.equip_slot = equip_slot
        self.weapon_damage_bonus = weapon_damage_bonus
        self.armor_mitigation = armor_mitigation
        self.heal_hp = heal_hp
        self.restore_stamina = restore_stamina
        self.damage_buff_mult = damage_buff_mult
        self.damage_buff_sec = damage_buff_sec
        self.consumable = consumable

    @staticmethod
    def make(
        item_id: Int,
        name: String,
        max_stack: Int = 1,
        grid_w: Int = 1,
        grid_h: Int = 1,
        weight: Float32 = 1.0,
        equip_slot: Int = EQUIP_SLOT_NONE,
        weapon_damage_bonus: Float32 = 0.0,
        armor_mitigation: Float32 = 0.0,
        heal_hp: Float32 = 0.0,
        restore_stamina: Float32 = 0.0,
        damage_buff_mult: Float32 = 1.0,
        damage_buff_sec: Float32 = 0.0,
        consumable: Bool = False,
    ) -> Self:
        var safe_wb = max(Float32(0.0), weapon_damage_bonus if isfinite(weapon_damage_bonus) else Float32(0.0))
        var safe_am = max(Float32(0.0), min(Float32(0.85), armor_mitigation if isfinite(armor_mitigation) else Float32(0.0)))
        var safe_heal = max(Float32(0.0), heal_hp if isfinite(heal_hp) else Float32(0.0))
        var safe_stam = max(Float32(0.0), restore_stamina if isfinite(restore_stamina) else Float32(0.0))
        var safe_bmult = max(Float32(0.0), damage_buff_mult if isfinite(damage_buff_mult) else Float32(1.0))
        var safe_bsec = max(Float32(0.0), damage_buff_sec if isfinite(damage_buff_sec) else Float32(0.0))
        var is_cons = consumable or safe_heal > Float32(0.0) or safe_stam > Float32(0.0) or safe_bsec > Float32(0.0)
        return Self(
            item_id=item_id,
            name=name,
            max_stack=max(1, max_stack),
            grid_w=max(1, min(8, grid_w)),
            grid_h=max(1, min(8, grid_h)),
            weight=max(Float32(0.0), weight if isfinite(weight) else Float32(1.0)),
            equip_slot=equip_slot,
            weapon_damage_bonus=safe_wb,
            armor_mitigation=safe_am,
            heal_hp=safe_heal,
            restore_stamina=safe_stam,
            damage_buff_mult=safe_bmult,
            damage_buff_sec=safe_bsec,
            consumable=is_cons,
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

    def _cell_occupied_except(self, cx: Int, cy: Int, ignore_idx: Int) -> Bool:
        for i in range(len(self.entries)):
            if i == ignore_idx:
                continue
            ref e = self.entries[i]
            if cx >= e.grid_x and cx < e.grid_x + e.grid_w and cy >= e.grid_y and cy < e.grid_y + e.grid_h:
                return True
        return False

    def _cell_occupied(self, cx: Int, cy: Int) -> Bool:
        return self._cell_occupied_except(cx, cy, -1)

    def has_space_at_except(self, gx: Int, gy: Int, gw: Int, gh: Int, ignore_idx: Int) -> Bool:
        if gx < 0 or gy < 0 or gw <= 0 or gh <= 0 or gx + gw > self.grid_cols or gy + gh > self.grid_rows:
            return False
        for y in range(gy, gy + gh):
            for x in range(gx, gx + gw):
                if self._cell_occupied_except(x, y, ignore_idx):
                    return False
        return True

    def has_space_at(self, gx: Int, gy: Int, gw: Int, gh: Int) -> Bool:
        return self.has_space_at_except(gx, gy, gw, gh, -1)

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
        var removed = quantity - remaining
        if removed > 0 and self.count_item(item_id) <= 0:
            for slot in range(EQUIP_SLOT_COUNT):
                if self.equipped[slot] == item_id:
                    self.equipped[slot] = -1
        return removed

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

    def equip_weapon_bonus(self, catalog: ItemCatalog) -> Float32:
        """Returns the total equipped weapon/offhand/accessory attack damage bonus (`#095`)."""
        var total = Float32(0.0)
        for slot in range(EQUIP_SLOT_COUNT):
            var iid = self.equipped[slot]
            if iid < 0 or self.count_item(iid) <= 0:
                continue
            var cidx = catalog.find(iid)
            if cidx >= 0:
                total += max(Float32(0.0), catalog.items[cidx].weapon_damage_bonus)
        return total

    def equip_armor_mitigation(self, catalog: ItemCatalog) -> Float32:
        """Returns the total equipped armor/offhand/accessory damage mitigation clamped to `[0.0, 0.85]` (`#095`)."""
        var total = Float32(0.0)
        for slot in range(EQUIP_SLOT_COUNT):
            var iid = self.equipped[slot]
            if iid < 0 or self.count_item(iid) <= 0:
                continue
            var cidx = catalog.find(iid)
            if cidx >= 0:
                total += max(Float32(0.0), catalog.items[cidx].armor_mitigation)
        return max(Float32(0.0), min(Float32(0.85), total))

    def sync_equipment_to_combat(self, catalog: ItemCatalog, mut combat: CombatStateComponent):
        """Propagates equipped weapon damage bonus and armor mitigation onto `CombatStateComponent` (`#095`)."""
        combat.weapon_damage_bonus = self.equip_weapon_bonus(catalog)
        combat.armor_mitigation = self.equip_armor_mitigation(catalog)

    def use_consumable_item(
        mut self, catalog: ItemCatalog, item_id: Int, mut combat: CombatStateComponent
    ) -> Bool:
        """Consumes 1 unit of `item_id` and applies heal, stamina restore, and/or damage buff to `combat` (`#095`)."""
        if combat.is_dead or self.count_item(item_id) <= 0:
            return False
        var cidx = catalog.find(item_id)
        if cidx < 0:
            return False
        ref idef = catalog.items[cidx]
        if not idef.consumable:
            return False
        if self.remove_item(item_id, 1) <= 0:
            return False
        if idef.heal_hp > Float32(0.0):
            combat.hp = min(combat.max_hp, combat.hp + idef.heal_hp)
        if idef.restore_stamina > Float32(0.0):
            combat.stamina = min(combat.max_stamina, combat.stamina + idef.restore_stamina)
        if idef.damage_buff_sec > Float32(0.0) and idef.damage_buff_mult > Float32(0.0):
            combat.damage_buff_mult = idef.damage_buff_mult
            combat.damage_buff_sec = max(combat.damage_buff_sec, idef.damage_buff_sec)
        return True

    def move_item(mut self, entry_idx: Int, new_x: Int, new_y: Int) -> Bool:
        """Moves `entries[entry_idx]` to `(new_x, new_y)` if bounds & non-overlap checks pass (`#095`)."""
        if entry_idx < 0 or entry_idx >= len(self.entries):
            return False
        var gw = self.entries[entry_idx].grid_w
        var gh = self.entries[entry_idx].grid_h
        if not self.has_space_at_except(new_x, new_y, gw, gh, entry_idx):
            return False
        self.entries[entry_idx].grid_x = new_x
        self.entries[entry_idx].grid_y = new_y
        return True

    def rotate_item(mut self, entry_idx: Int) -> Bool:
        """Rotates `entries[entry_idx]` by 90 degrees in-place (`grid_w <-> grid_h`) if space fits (`#095`)."""
        if entry_idx < 0 or entry_idx >= len(self.entries):
            return False
        var gx = self.entries[entry_idx].grid_x
        var gy = self.entries[entry_idx].grid_y
        var new_w = self.entries[entry_idx].grid_h
        var new_h = self.entries[entry_idx].grid_w
        if not self.has_space_at_except(gx, gy, new_w, new_h, entry_idx):
            return False
        self.entries[entry_idx].grid_w = new_w
        self.entries[entry_idx].grid_h = new_h
        self.entries[entry_idx].rotated = not self.entries[entry_idx].rotated
        return True

    def split_stack(
        mut self,
        entry_idx: Int,
        split_qty: Int,
        dst_x: Int = -1,
        dst_y: Int = -1,
    ) -> Int:
        """Splits `split_qty` units out of `entries[entry_idx]` into a new grid entry (`#095`).
        Places at `(dst_x, dst_y)` if non-negative, otherwise searches the first free grid slot.
        Returns the new entry index on success, or `-1` on failure without mutating source."""
        if entry_idx < 0 or entry_idx >= len(self.entries):
            return -1
        var src_qty = self.entries[entry_idx].quantity
        if split_qty <= 0 or split_qty >= src_qty:
            return -1
        var iid = self.entries[entry_idx].item_id
        var gw = self.entries[entry_idx].grid_w
        var gh = self.entries[entry_idx].grid_h
        var rot = self.entries[entry_idx].rotated
        if dst_x >= 0 and dst_y >= 0:
            if not self.has_space_at(dst_x, dst_y, gw, gh):
                return -1
            self.entries[entry_idx].quantity -= split_qty
            var new_idx = len(self.entries)
            self.entries.append(InventoryItemEntry(iid, split_qty, dst_x, dst_y, gw, gh, rot))
            return new_idx
        for rot_try in range(2):
            var tw = gw if rot_try == 0 else gh
            var th = gh if rot_try == 0 else gw
            var trot = rot if rot_try == 0 else (not rot)
            if rot_try == 1 and tw == gw and th == gh:
                break
            for gy in range(self.grid_rows - th + 1):
                for gx in range(self.grid_cols - tw + 1):
                    if self.has_space_at(gx, gy, tw, th):
                        self.entries[entry_idx].quantity -= split_qty
                        var new_idx = len(self.entries)
                        self.entries.append(InventoryItemEntry(iid, split_qty, gx, gy, tw, th, trot))
                        return new_idx
        return -1

    def transfer_item(
        mut self,
        mut dst: InventoryComponent,
        catalog: ItemCatalog,
        item_id: Int,
        quantity: Int,
    ) -> Int:
        """Atomically transfers up to `quantity` units of `item_id` from `self` into `dst`,
        respecting `dst`'s stack, weight, and 2D grid constraints (`#095`). Returns transferred count."""
        if quantity <= 0:
            return 0
        var avail = min(quantity, self.count_item(item_id))
        if avail <= 0:
            return 0
        var added = dst.add_item(catalog, item_id, avail)
        if added <= 0:
            return 0
        _ = self.remove_item(item_id, added)
        return added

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
    with atomic durable `.flsav` disk persistence (single canonical LZ4 path shared with `GameFlow`)."""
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
        return self.disk_store.binary_slot_path(slot_name)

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

    def has_slot(self, slot_name: String) -> Bool:
        if self._find_mem(slot_name) >= 0:
            return True
        if self.disk_store.base_dir.byte_length() > 0:
            return len(read_bytes(self._binary_slot_path(slot_name))) > 0
        return False


struct GameplayCatalogResource(Resource, Movable):
    """Shared canonical item catalog, quest registry, dialogue graphs, save-slot manager, and
    authoring parse diagnostics for live ECS gameplay."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.gameplay.GameplayCatalogResource")

    var items: ItemCatalog
    var quests: List[QuestDef]
    var dialogues: List[DialogueGraph]
    var saves: SaveSlotManager
    var parse_errors: List[String]

    def __init__(out self, save_dir: String = ""):
        self.items = ItemCatalog()
        self.quests = List[QuestDef]()
        self.dialogues = List[DialogueGraph]()
        self.saves = SaveSlotManager(save_dir)
        self.parse_errors = List[String]()

    def add_parse_error(mut self, msg: String):
        self.parse_errors.append(msg)

    def has_parse_errors(self) -> Bool:
        return len(self.parse_errors) > 0

    def clear_parse_errors(mut self):
        self.parse_errors.clear()

    def add_dialogue(mut self, var graph: DialogueGraph):
        for i in range(len(self.dialogues)):
            if self.dialogues[i].graph_id == graph.graph_id:
                self.dialogues[i] = graph^
                return
        self.dialogues.append(graph^)

    def find_dialogue(self, graph_id: String) -> Int:
        for i in range(len(self.dialogues)):
            if self.dialogues[i].graph_id == graph_id:
                return i
        return -1

    def add_quest(mut self, var quest: QuestDef):
        for i in range(len(self.quests)):
            if self.quests[i].quest_id == quest.quest_id:
                self.quests[i] = quest^
                return
        self.quests.append(quest^)

    def find_quest(self, quest_id: String) -> Int:
        for i in range(len(self.quests)):
            if self.quests[i].quest_id == quest_id:
                return i
        return -1


def _hitbox_write_bin_slots(
    world_addr: Int, entity: Entity, ent_to_slot_addr: Int, writer_addr: Int
) -> Bool:
    ref world = Pointer[World, ImmutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    ref ent_to_slot = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=ent_to_slot_addr)[unsafe_offset=0]
    ref out = Pointer[BlobWriter, MutAnyOrigin](unsafe_from_address=writer_addr)[unsafe_offset=0]
    var ptr_opt = world.get_ptr[HitboxComponent](entity)
    if not ptr_opt:
        return False
    var tmp = ptr_opt.value()[unsafe_offset=0].copy()
    tmp.owner_slot = -1
    if tmp.owner_entity != UInt64(0):
        var oe = Entity.from_bits(tmp.owner_entity)
        if world.is_alive(oe) and Int(oe.index) < len(ent_to_slot):
            tmp.owner_slot = ent_to_slot[Int(oe.index)]
            tmp.owner_entity = UInt64(0)
    out.begin(HitboxComponent.SCHEMA_FOURCC, HitboxComponent.SCHEMA_VERSION)
    tmp.write_bin(out)
    out.end()
    return True


def _hitbox_write_json_slots(
    world_addr: Int, entity: Entity, ent_to_slot_addr: Int, str_out_addr: Int
) -> Bool:
    ref world = Pointer[World, ImmutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    ref ent_to_slot = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=ent_to_slot_addr)[unsafe_offset=0]
    ref s_out = Pointer[String, MutAnyOrigin](unsafe_from_address=str_out_addr)[unsafe_offset=0]
    var ptr_opt = world.get_ptr[HitboxComponent](entity)
    if not ptr_opt:
        return False
    ref hb = ptr_opt.value()[unsafe_offset=0]
    var o_slot = -1
    if hb.owner_entity != UInt64(0):
        var oe = Entity.from_bits(hb.owner_entity)
        if world.is_alive(oe) and Int(oe.index) < len(ent_to_slot):
            o_slot = ent_to_slot[Int(oe.index)]
    s_out = hb.write_json_with_slot(o_slot)
    return True


def _hitbox_resolve_slots(world_addr: Int, entity: Entity, spawned_addr: Int):
    ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    ref spawned = Pointer[List[Entity], ImmutAnyOrigin](unsafe_from_address=spawned_addr)[unsafe_offset=0]
    var hb_opt = world.get_ptr_mut[HitboxComponent](entity)
    if not hb_opt:
        return
    ref hb = hb_opt.value()[unsafe_offset=0]
    if hb.owner_slot >= 0 and hb.owner_slot < len(spawned):
        hb.owner_entity = spawned[hb.owner_slot].to_bits()
        hb.owner_slot = -1


def _hurtbox_write_bin_slots(
    world_addr: Int, entity: Entity, ent_to_slot_addr: Int, writer_addr: Int
) -> Bool:
    ref world = Pointer[World, ImmutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    ref ent_to_slot = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=ent_to_slot_addr)[unsafe_offset=0]
    ref out = Pointer[BlobWriter, MutAnyOrigin](unsafe_from_address=writer_addr)[unsafe_offset=0]
    var ptr_opt = world.get_ptr[HurtboxComponent](entity)
    if not ptr_opt:
        return False
    var tmp = ptr_opt.value()[unsafe_offset=0].copy()
    tmp.owner_slot = -1
    if tmp.owner_entity != UInt64(0):
        var oe = Entity.from_bits(tmp.owner_entity)
        if world.is_alive(oe) and Int(oe.index) < len(ent_to_slot):
            tmp.owner_slot = ent_to_slot[Int(oe.index)]
            tmp.owner_entity = UInt64(0)
    out.begin(HurtboxComponent.SCHEMA_FOURCC, HurtboxComponent.SCHEMA_VERSION)
    tmp.write_bin(out)
    out.end()
    return True


def _hurtbox_write_json_slots(
    world_addr: Int, entity: Entity, ent_to_slot_addr: Int, str_out_addr: Int
) -> Bool:
    ref world = Pointer[World, ImmutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    ref ent_to_slot = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=ent_to_slot_addr)[unsafe_offset=0]
    ref s_out = Pointer[String, MutAnyOrigin](unsafe_from_address=str_out_addr)[unsafe_offset=0]
    var ptr_opt = world.get_ptr[HurtboxComponent](entity)
    if not ptr_opt:
        return False
    ref hrt = ptr_opt.value()[unsafe_offset=0]
    var o_slot = -1
    if hrt.owner_entity != UInt64(0):
        var oe = Entity.from_bits(hrt.owner_entity)
        if world.is_alive(oe) and Int(oe.index) < len(ent_to_slot):
            o_slot = ent_to_slot[Int(oe.index)]
    s_out = hrt.write_json_with_slot(o_slot)
    return True


def _hurtbox_resolve_slots(world_addr: Int, entity: Entity, spawned_addr: Int):
    ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    ref spawned = Pointer[List[Entity], ImmutAnyOrigin](unsafe_from_address=spawned_addr)[unsafe_offset=0]
    var hrt_opt = world.get_ptr_mut[HurtboxComponent](entity)
    if not hrt_opt:
        return
    ref hrt = hrt_opt.value()[unsafe_offset=0]
    if hrt.owner_slot >= 0 and hrt.owner_slot < len(spawned):
        hrt.owner_entity = spawned[hrt.owner_slot].to_bits()
        hrt.owner_slot = -1


def register_gameplay_codecs(mut reg: ComponentRegistry):
    """Registers all `flint.gameplay` `SerializableComponent` codecs into Flint's `ComponentRegistry`,
    including save/load entity-slot remapping hooks for `HitboxComponent.owner_entity` &
    `HurtboxComponent.owner_entity` (`#095`)."""
    reg.register[CombatStateComponent]()
    reg.register[HitboxComponent]()
    reg.set_slot_hooks[HitboxComponent](
        _hitbox_write_bin_slots,
        _hitbox_write_json_slots,
        _hitbox_resolve_slots,
    )
    reg.register[HurtboxComponent]()
    reg.set_slot_hooks[HurtboxComponent](
        _hurtbox_write_bin_slots,
        _hurtbox_write_json_slots,
        _hurtbox_resolve_slots,
    )
    reg.register[QuestLogComponent]()
    reg.register[InventoryComponent]()
    reg.register[DialogueRunnerComponent]()
