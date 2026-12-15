"""Data-Driven Narrative, Quest & Item Systems (`.fldlg`, `.flquest`, `.flitems`) (`flint.narrative.kit`).

100% Pure-Mojo JSON-backed gameplay authoring kit with zero game-specific hardcoding:
  - `.fldlg` `DialogueGraph`: directed conversation nodes with speaker, text, conditional
    choices (`require_flag`), side-effect flags (`set_flag`), and quest triggers (`start_quest`).
  - `.flquest` `QuestLog`: multi-objective quests (`QUEST_INACTIVE -> ACTIVE -> COMPLETED/FAILED`)
    with prerequisites, incremental objective progress (`advance_objective`), and item/flag rewards.
  - `.flitems` `ItemDatabase` & `Inventory`: typed item definitions (max stack, tags, value) with
    stack-merging `add_item` / `remove_item` / `count_item` / `has_tag`.
  - `NarrativePlugin`: compiles `.fldlg`, `.flquest`, and `.flitems` authoring JSON directly
    into the canonical `GameplayCatalogResource` inside `EngineApp`.
"""
from std.collections import Dict, List
from std.math import max, min

from flint.app.engine_app import EngineApp, EnginePlugin
from flint.assets.json import parse_json
from flint.gameplay.dialogue_quest import (
    DialogueChoice as GameplayDialogueChoice,
    DialogueGraph as GameplayDialogueGraph,
    DialogueNode as GameplayDialogueNode,
    GameplayCondition,
    GameplayEffect,
    QUEST_ACTIVE as GP_QUEST_ACTIVE,
    QUEST_COMPLETED as GP_QUEST_COMPLETED,
    QUEST_FAILED as GP_QUEST_FAILED,
    QUEST_LOCKED as GP_QUEST_LOCKED,
    QuestDef as GameplayQuestDef,
    parse_quest_state_name,
)
from flint.gameplay.inventory_save import (
    EQUIP_SLOT_ACCESSORY,
    EQUIP_SLOT_ARMOR,
    EQUIP_SLOT_NONE,
    EQUIP_SLOT_OFFHAND,
    EQUIP_SLOT_WEAPON,
    GameplayCatalogResource,
    ItemCatalog as GameplayItemCatalog,
    ItemDef as GameplayItemDef,
)
from flint.gameplay.plugin import DialogueEntryRegistryResource

comptime QUEST_INACTIVE: Int = 0
comptime QUEST_ACTIVE: Int = 1
comptime QUEST_COMPLETED: Int = 2
comptime QUEST_FAILED: Int = 3


# ---------------------------------------------------------------------------
# .fldlg — Branching Dialogue Graph
# ---------------------------------------------------------------------------

struct DialogueChoice(Copyable, Movable):
    var text: String
    var next_node: String
    var require_flag: String
    var set_flag: String
    var start_quest: String
    var require_item: String
    var require_item_count: Int
    var set_quest_id: String
    var set_quest_state: Int
    var give_item: String
    var give_item_count: Int
    var take_item: String
    var take_item_count: Int
    var add_counter: String
    var add_counter_delta: Int
    var require_quest: String
    var require_quest_state: Int

    def __init__(
        out self,
        text: String = "",
        next_node: String = "",
        require_flag: String = "",
        set_flag: String = "",
        start_quest: String = "",
        require_item: String = "",
        require_item_count: Int = 1,
        set_quest_id: String = "",
        set_quest_state: Int = -1,
        give_item: String = "",
        give_item_count: Int = 1,
        take_item: String = "",
        take_item_count: Int = 1,
        add_counter: String = "",
        add_counter_delta: Int = 1,
        require_quest: String = "",
        require_quest_state: Int = GP_QUEST_COMPLETED,
    ):
        self.text = text
        self.next_node = next_node
        self.require_flag = require_flag
        self.set_flag = set_flag
        self.start_quest = start_quest
        self.require_item = require_item
        self.require_item_count = max(1, require_item_count)
        self.set_quest_id = set_quest_id
        self.set_quest_state = set_quest_state
        self.give_item = give_item
        self.give_item_count = max(1, give_item_count)
        self.take_item = take_item
        self.take_item_count = max(1, take_item_count)
        self.add_counter = add_counter
        self.add_counter_delta = add_counter_delta
        self.require_quest = require_quest
        self.require_quest_state = require_quest_state

    def __init__(out self, *, copy: Self):
        self.text = copy.text
        self.next_node = copy.next_node
        self.require_flag = copy.require_flag
        self.set_flag = copy.set_flag
        self.start_quest = copy.start_quest
        self.require_item = copy.require_item
        self.require_item_count = copy.require_item_count
        self.set_quest_id = copy.set_quest_id
        self.set_quest_state = copy.set_quest_state
        self.give_item = copy.give_item
        self.give_item_count = copy.give_item_count
        self.take_item = copy.take_item
        self.take_item_count = copy.take_item_count
        self.add_counter = copy.add_counter
        self.add_counter_delta = copy.add_counter_delta
        self.require_quest = copy.require_quest
        self.require_quest_state = copy.require_quest_state


struct DialogueNode(Copyable, Movable):
    var id: String
    var speaker: String
    var text: String
    var set_flag: String
    var choices: List[DialogueChoice]

    def __init__(
        out self,
        id: String = "",
        speaker: String = "",
        text: String = "",
        set_flag: String = "",
    ):
        self.id = id
        self.speaker = speaker
        self.text = text
        self.set_flag = set_flag
        self.choices = List[DialogueChoice]()

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.speaker = copy.speaker
        self.text = copy.text
        self.set_flag = copy.set_flag
        self.choices = copy.choices.copy()


struct DialogueGraph(Copyable, Movable):
    """Branching `.fldlg` conversation graph."""
    var id: String
    var entry_node: String
    var nodes: List[DialogueNode]

    def __init__(out self, id: String = "", entry_node: String = "start"):
        self.id = id
        self.entry_node = entry_node
        self.nodes = List[DialogueNode]()

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.entry_node = copy.entry_node
        self.nodes = copy.nodes.copy()

    def find_node(self, node_id: String) -> Int:
        for i in range(len(self.nodes)):
            if self.nodes[i].id == node_id:
                return i
        return -1

    def available_choices(self, node_id: String, flags: Dict[String, Bool]) -> List[Int]:
        var out = List[Int]()
        var idx = self.find_node(node_id)
        if idx < 0:
            return out^
        ref ch = self.nodes[idx].choices
        for i in range(len(ch)):
            var req = ch[i].require_flag
            if req.byte_length() == 0:
                out.append(i)
            else:
                var fv = flags.get(req)
                if fv and fv.value():
                    out.append(i)
        return out^

    @staticmethod
    def from_json(json_str: String) raises -> Self:
        var sb = json_str.as_bytes()
        var buf = List[UInt8](capacity=len(sb))
        for i in range(len(sb)):
            buf.append(sb[i])
        var doc = parse_json(buf)
        if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
            raise Error("DialogueGraph: malformed .fldlg JSON")
        var entry_node = doc.object_get(doc.root, "entry")
        if entry_node < 0:
            entry_node = doc.object_get(doc.root, "entry_node")
        if entry_node < 0:
            entry_node = doc.object_get(doc.root, "entry_node_id")
        var g = Self(
            doc.text(doc.object_get(doc.root, "id"), "dialogue"),
            doc.text(entry_node, "start"),
        )
        var narr = doc.object_get(doc.root, "nodes")
        if narr >= 0 and doc.nodes[narr].kind == 4:
            for ni in range(doc.array_size(narr)):
                var nn = doc.at(narr, ni)
                if nn < 0 or doc.nodes[nn].kind != 5:
                    continue
                var dn = DialogueNode(
                    doc.text(doc.object_get(nn, "id"), ""),
                    doc.text(doc.object_get(nn, "speaker"), ""),
                    doc.text(doc.object_get(nn, "text"), ""),
                    doc.text(doc.object_get(nn, "set_flag"), ""),
                )
                var carr = doc.object_get(nn, "choices")
                if carr >= 0 and doc.nodes[carr].kind == 4:
                    for ci in range(doc.array_size(carr)):
                        var cn = doc.at(carr, ci)
                        if cn < 0 or doc.nodes[cn].kind != 5:
                            continue
                        var gi_node = doc.object_get(cn, "give_item")
                        var give_item = String("")
                        var give_item_count = doc.integer(doc.object_get(cn, "give_item_count"), 1)
                        if gi_node >= 0:
                            if doc.nodes[gi_node].kind == 5:
                                give_item = doc.text(doc.object_get(gi_node, "id"), "")
                                give_item_count = doc.integer(
                                    doc.object_get(gi_node, "count"),
                                    doc.integer(doc.object_get(gi_node, "qty"), 1),
                                )
                            else:
                                give_item = doc.text(gi_node, "")
                        var ti_node = doc.object_get(cn, "take_item")
                        var take_item = String("")
                        var take_item_count = doc.integer(doc.object_get(cn, "take_item_count"), 1)
                        if ti_node >= 0:
                            if doc.nodes[ti_node].kind == 5:
                                take_item = doc.text(doc.object_get(ti_node, "id"), "")
                                take_item_count = doc.integer(
                                    doc.object_get(ti_node, "count"),
                                    doc.integer(doc.object_get(ti_node, "qty"), 1),
                                )
                            else:
                                take_item = doc.text(ti_node, "")
                        var ac_node = doc.object_get(cn, "add_counter")
                        var add_counter = String("")
                        var add_counter_delta = doc.integer(doc.object_get(cn, "add_counter_delta"), 1)
                        if ac_node >= 0:
                            if doc.nodes[ac_node].kind == 5:
                                add_counter = doc.text(
                                    doc.object_get(ac_node, "key"),
                                    doc.text(doc.object_get(ac_node, "id"), ""),
                                )
                                add_counter_delta = doc.integer(
                                    doc.object_get(ac_node, "delta"),
                                    doc.integer(doc.object_get(ac_node, "value"), 1),
                                )
                            else:
                                add_counter = doc.text(ac_node, "")
                        var rq_node = doc.object_get(cn, "require_quest")
                        var require_quest = String("")
                        var rqs_node = doc.object_get(cn, "require_quest_state")
                        var require_quest_state = GP_QUEST_COMPLETED
                        if rqs_node >= 0:
                            if doc.nodes[rqs_node].kind == 3:
                                require_quest_state = parse_quest_state_name(
                                    doc.text(rqs_node, ""), GP_QUEST_COMPLETED
                                )
                            else:
                                require_quest_state = doc.integer(rqs_node, GP_QUEST_COMPLETED)
                        if rq_node >= 0:
                            if doc.nodes[rq_node].kind == 5:
                                require_quest = doc.text(doc.object_get(rq_node, "id"), "")
                                var st_n = doc.object_get(rq_node, "state")
                                if st_n >= 0:
                                    if doc.nodes[st_n].kind == 3:
                                        require_quest_state = parse_quest_state_name(
                                            doc.text(st_n, ""), GP_QUEST_COMPLETED
                                        )
                                    else:
                                        require_quest_state = doc.integer(st_n, GP_QUEST_COMPLETED)
                            else:
                                require_quest = doc.text(rq_node, "")
                        dn.choices.append(
                            DialogueChoice(
                                doc.text(doc.object_get(cn, "text"), ""),
                                doc.text(doc.object_get(cn, "next"), ""),
                                doc.text(doc.object_get(cn, "require_flag"), ""),
                                doc.text(doc.object_get(cn, "set_flag"), ""),
                                doc.text(doc.object_get(cn, "start_quest"), ""),
                                doc.text(doc.object_get(cn, "require_item"), ""),
                                doc.integer(doc.object_get(cn, "require_item_count"), 1),
                                doc.text(doc.object_get(cn, "set_quest_id"), ""),
                                doc.integer(doc.object_get(cn, "set_quest_state"), -1),
                                give_item,
                                give_item_count,
                                take_item,
                                take_item_count,
                                add_counter,
                                add_counter_delta,
                                require_quest,
                                require_quest_state,
                            )
                        )
                g.nodes.append(dn^)
        return g^


# ---------------------------------------------------------------------------
# .flquest — Quest & Objective State Machine
# ---------------------------------------------------------------------------

struct QuestObjective(Copyable, Movable):
    var id: String
    var description: String
    var required_count: Int
    var current_count: Int

    def __init__(
        out self,
        id: String = "",
        description: String = "",
        required_count: Int = 1,
    ):
        self.id = id
        self.description = description
        self.required_count = max(1, required_count)
        self.current_count = 0

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.description = copy.description
        self.required_count = copy.required_count
        self.current_count = copy.current_count

    def is_complete(self) -> Bool:
        return self.current_count >= self.required_count


struct QuestDef(Copyable, Movable):
    var id: String
    var title: String
    var status: Int
    var prereq_quest: String
    var reward_item: String
    var reward_count: Int
    var reward_flag: String
    var objectives: List[QuestObjective]

    def __init__(
        out self,
        id: String = "",
        title: String = "",
        prereq_quest: String = "",
        reward_item: String = "",
        reward_count: Int = 0,
        reward_flag: String = "",
    ):
        self.id = id
        self.title = title
        self.status = QUEST_INACTIVE
        self.prereq_quest = prereq_quest
        self.reward_item = reward_item
        self.reward_count = max(0, reward_count)
        self.reward_flag = reward_flag
        self.objectives = List[QuestObjective]()

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.title = copy.title
        self.status = copy.status
        self.prereq_quest = copy.prereq_quest
        self.reward_item = copy.reward_item
        self.reward_count = copy.reward_count
        self.reward_flag = copy.reward_flag
        self.objectives = copy.objectives.copy()


struct QuestLog(Copyable, Movable):
    """Runtime `.flquest` quest & objective state machine."""
    var quests: List[QuestDef]

    def __init__(out self):
        self.quests = List[QuestDef]()

    def __init__(out self, *, copy: Self):
        self.quests = copy.quests.copy()

    def find_quest(self, quest_id: String) -> Int:
        for i in range(len(self.quests)):
            if self.quests[i].id == quest_id:
                return i
        return -1

    def start_quest(mut self, quest_id: String) -> Bool:
        var qi = self.find_quest(quest_id)
        if qi < 0 or self.quests[qi].status != QUEST_INACTIVE:
            return False
        var pre = self.quests[qi].prereq_quest
        if pre.byte_length() > 0:
            var pi = self.find_quest(pre)
            if pi < 0 or self.quests[pi].status != QUEST_COMPLETED:
                return False
        self.quests[qi].status = QUEST_ACTIVE
        return True

    def advance_objective(mut self, quest_id: String, objective_id: String, delta: Int = 1) -> Bool:
        """Increments `objective_id` on an active quest; auto-completes quest when all objectives finish."""
        var qi = self.find_quest(quest_id)
        if qi < 0 or self.quests[qi].status != QUEST_ACTIVE:
            return False
        var touched = False
        var all_done = True
        for oi in range(len(self.quests[qi].objectives)):
            if self.quests[qi].objectives[oi].id == objective_id:
                self.quests[qi].objectives[oi].current_count = min(
                    self.quests[qi].objectives[oi].required_count,
                    self.quests[qi].objectives[oi].current_count + max(0, delta),
                )
                touched = True
            if not self.quests[qi].objectives[oi].is_complete():
                all_done = False
        if touched and all_done and len(self.quests[qi].objectives) > 0:
            self.quests[qi].status = QUEST_COMPLETED
        return touched

    def load_json(mut self, json_str: String) raises -> Int:
        var sb = json_str.as_bytes()
        var buf = List[UInt8](capacity=len(sb))
        for i in range(len(sb)):
            buf.append(sb[i])
        var doc = parse_json(buf)
        if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
            raise Error("QuestLog: malformed .flquest JSON")
        var qarr = doc.object_get(doc.root, "quests")
        var loaded = 0
        if qarr >= 0 and doc.nodes[qarr].kind == 4:
            for qi in range(doc.array_size(qarr)):
                var qn = doc.at(qarr, qi)
                if qn < 0 or doc.nodes[qn].kind != 5:
                    continue
                var qd = QuestDef(
                    doc.text(doc.object_get(qn, "id"), ""),
                    doc.text(doc.object_get(qn, "title"), ""),
                    doc.text(doc.object_get(qn, "prereq"), ""),
                    doc.text(doc.object_get(qn, "reward_item"), ""),
                    doc.integer(doc.object_get(qn, "reward_count"), 0),
                    doc.text(doc.object_get(qn, "reward_flag"), ""),
                )
                var oarr = doc.object_get(qn, "objectives")
                if oarr >= 0 and doc.nodes[oarr].kind == 4:
                    for oi in range(doc.array_size(oarr)):
                        var on = doc.at(oarr, oi)
                        if on < 0 or doc.nodes[on].kind != 5:
                            continue
                        qd.objectives.append(
                            QuestObjective(
                                doc.text(doc.object_get(on, "id"), ""),
                                doc.text(doc.object_get(on, "desc"), ""),
                                doc.integer(doc.object_get(on, "count"), 1),
                            )
                        )
                self.quests.append(qd^)
                loaded += 1
        return loaded


# ---------------------------------------------------------------------------
# .flitems — Item Database & Stackable Inventory
# ---------------------------------------------------------------------------

struct ItemDef(Copyable, Movable):
    var id: String
    var name: String
    var max_stack: Int
    var value: Int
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
    var tags: List[String]

    def __init__(
        out self,
        id: String = "",
        name: String = "",
        max_stack: Int = 99,
        value: Int = 0,
        grid_w: Int = 1,
        grid_h: Int = 1,
        weight: Float32 = Float32(-1.0),
        equip_slot: Int = -1,
        weapon_damage_bonus: Float32 = Float32(0.0),
        armor_mitigation: Float32 = Float32(0.0),
        heal_hp: Float32 = Float32(0.0),
        restore_stamina: Float32 = Float32(0.0),
        damage_buff_mult: Float32 = Float32(1.0),
        damage_buff_sec: Float32 = Float32(0.0),
        consumable: Bool = False,
    ):
        self.id = id
        self.name = name
        self.max_stack = max(1, max_stack)
        self.value = max(0, value)
        self.grid_w = max(1, grid_w)
        self.grid_h = max(1, grid_h)
        self.weight = weight
        self.equip_slot = equip_slot
        self.weapon_damage_bonus = weapon_damage_bonus
        self.armor_mitigation = armor_mitigation
        self.heal_hp = heal_hp
        self.restore_stamina = restore_stamina
        self.damage_buff_mult = damage_buff_mult
        self.damage_buff_sec = damage_buff_sec
        self.consumable = consumable
        self.tags = List[String]()

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.name = copy.name
        self.max_stack = copy.max_stack
        self.value = copy.value
        self.grid_w = copy.grid_w
        self.grid_h = copy.grid_h
        self.weight = copy.weight
        self.equip_slot = copy.equip_slot
        self.weapon_damage_bonus = copy.weapon_damage_bonus
        self.armor_mitigation = copy.armor_mitigation
        self.heal_hp = copy.heal_hp
        self.restore_stamina = copy.restore_stamina
        self.damage_buff_mult = copy.damage_buff_mult
        self.damage_buff_sec = copy.damage_buff_sec
        self.consumable = copy.consumable
        self.tags = copy.tags.copy()

    def has_tag(self, tag: String) -> Bool:
        for i in range(len(self.tags)):
            if self.tags[i] == tag:
                return True
        return False


def _parse_equip_slot_name(name: String) -> Int:
    if name == "weapon":
        return EQUIP_SLOT_WEAPON
    if name == "offhand" or name == "shield":
        return EQUIP_SLOT_OFFHAND
    if name == "armor":
        return EQUIP_SLOT_ARMOR
    if name == "accessory" or name == "ring":
        return EQUIP_SLOT_ACCESSORY
    if name == "none":
        return EQUIP_SLOT_NONE
    return -1


struct ItemDatabase(Copyable, Movable):
    var items: List[ItemDef]

    def __init__(out self):
        self.items = List[ItemDef]()

    def __init__(out self, *, copy: Self):
        self.items = copy.items.copy()

    def find_item(self, item_id: String) -> Int:
        for i in range(len(self.items)):
            if self.items[i].id == item_id:
                return i
        return -1

    def load_json(mut self, json_str: String) raises -> Int:
        var sb = json_str.as_bytes()
        var buf = List[UInt8](capacity=len(sb))
        for i in range(len(sb)):
            buf.append(sb[i])
        var doc = parse_json(buf)
        if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
            raise Error("ItemDatabase: malformed .flitems JSON")
        var arr = doc.object_get(doc.root, "items")
        var loaded = 0
        if arr >= 0 and doc.nodes[arr].kind == 4:
            for ii in range(doc.array_size(arr)):
                var n = doc.at(arr, ii)
                if n < 0 or doc.nodes[n].kind != 5:
                    continue
                var gw = max(1, doc.integer(doc.object_get(n, "grid_w"), 1))
                var gh = max(1, doc.integer(doc.object_get(n, "grid_h"), 1))
                var w_node = doc.object_get(n, "weight")
                var wt = Float32(doc.number(w_node, -1.0)) if w_node >= 0 else Float32(-1.0)
                var es_node = doc.object_get(n, "equip_slot")
                var es = -1
                if es_node >= 0:
                    if doc.nodes[es_node].kind == 3:
                        es = _parse_equip_slot_name(doc.text(es_node, ""))
                    else:
                        es = doc.integer(es_node, -1)
                var wdb = Float32(doc.number(doc.object_get(n, "weapon_damage_bonus"), 0.0))
                var amit = Float32(doc.number(doc.object_get(n, "armor_mitigation"), 0.0))
                var hhp = Float32(doc.number(doc.object_get(n, "heal_hp"), 0.0))
                var rst = Float32(doc.number(doc.object_get(n, "restore_stamina"), 0.0))
                var dbm = Float32(doc.number(doc.object_get(n, "damage_buff_mult"), 1.0))
                var dbs = Float32(doc.number(doc.object_get(n, "damage_buff_sec"), 0.0))
                var cons_node = doc.object_get(n, "consumable")
                var cons_explicit = doc.boolean(cons_node, False) if cons_node >= 0 else False
                var it = ItemDef(
                    doc.text(doc.object_get(n, "id"), ""),
                    doc.text(doc.object_get(n, "name"), ""),
                    doc.integer(doc.object_get(n, "max_stack"), 99),
                    doc.integer(doc.object_get(n, "value"), 0),
                    grid_w=gw,
                    grid_h=gh,
                    weight=wt,
                    equip_slot=es,
                    weapon_damage_bonus=wdb,
                    armor_mitigation=amit,
                    heal_hp=hhp,
                    restore_stamina=rst,
                    damage_buff_mult=dbm,
                    damage_buff_sec=dbs,
                    consumable=cons_explicit,
                )
                var tarr = doc.object_get(n, "tags")
                if tarr >= 0 and doc.nodes[tarr].kind == 4:
                    for ti in range(doc.array_size(tarr)):
                        it.tags.append(doc.text(doc.at(tarr, ti), ""))
                if cons_node < 0:
                    it.consumable = (
                        it.has_tag("consumable")
                        or hhp > Float32(0.0)
                        or rst > Float32(0.0)
                        or dbs > Float32(0.0)
                    )
                self.items.append(it^)
                loaded += 1
        return loaded


# ---------------------------------------------------------------------------
# Unified ECS Narrative Compiler Plugin (`GameplayCatalogResource`)
# ---------------------------------------------------------------------------


struct NarrativePlugin(EnginePlugin, Copyable, Movable):
    """Compiles `.fldlg`, `.flquest`, and `.flitems` authoring assets directly into the canonical
    `GameplayCatalogResource` on `EngineApp` (including `parse_errors` diagnostics, `#095`)."""
    var inventory_capacity: Int
    var items_jsons: List[String]
    var quests_jsons: List[String]
    var dialogue_jsons: List[String]

    def __init__(out self, inventory_capacity: Int = 32):
        self.inventory_capacity = inventory_capacity
        self.items_jsons = List[String]()
        self.quests_jsons = List[String]()
        self.dialogue_jsons = List[String]()

    def __init__(out self, *, copy: Self):
        self.inventory_capacity = copy.inventory_capacity
        self.items_jsons = copy.items_jsons.copy()
        self.quests_jsons = copy.quests_jsons.copy()
        self.dialogue_jsons = copy.dialogue_jsons.copy()

    def add_items_json(mut self, json_str: String):
        self.items_jsons.append(json_str)

    def add_quests_json(mut self, json_str: String):
        self.quests_jsons.append(json_str)

    def add_dialogue_json(mut self, json_str: String):
        self.dialogue_jsons.append(json_str)

    def build(self, mut app: EngineApp):
        if not app.resources.has[GameplayCatalogResource]():
            app.insert_resource[GameplayCatalogResource](GameplayCatalogResource())
        if not app.resources.has[DialogueEntryRegistryResource]():
            app.insert_resource[DialogueEntryRegistryResource](DialogueEntryRegistryResource())
        var cat_opt = app.resources.get_ptr_mut[GameplayCatalogResource]()
        var entry_reg_opt = app.resources.get_ptr_mut[DialogueEntryRegistryResource]()
        if cat_opt:
            ref cat = cat_opt.value()[unsafe_offset=0]
            for i in range(len(self.items_jsons)):
                try:
                    _ = compile_items_json_to_catalog(self.items_jsons[i], cat)
                except e:
                    var msg = String("[NarrativePlugin] items[") + String(i) + String("] parse error: ") + String(e)
                    print(msg)
                    cat.add_parse_error(msg)
            for i in range(len(self.quests_jsons)):
                try:
                    _ = compile_quests_json_to_catalog(self.quests_jsons[i], cat)
                except e:
                    var msg = String("[NarrativePlugin] quests[") + String(i) + String("] parse error: ") + String(e)
                    print(msg)
                    cat.add_parse_error(msg)
            for i in range(len(self.dialogue_jsons)):
                try:
                    var dg = DialogueGraph.from_json(self.dialogue_jsons[i])
                    var compiled = compile_dialogue_to_gameplay(dg)
                    cat.add_dialogue(compiled[0].copy())
                    if entry_reg_opt:
                        entry_reg_opt.value()[unsafe_offset=0].set_entry_node(
                            compiled[0].graph_id, compiled[1]
                        )
                except e:
                    var msg = String("[NarrativePlugin] dialogue[") + String(i) + String("] parse error: ") + String(e)
                    print(msg)
                    cat.add_parse_error(msg)


# ---------------------------------------------------------------------------
# Unified Bridge: `flint.narrative.kit` (.fldlg / .flquest) -> `flint.gameplay`
# ---------------------------------------------------------------------------


def compile_dialogue_to_gameplay(
    src: DialogueGraph,
) -> Tuple[GameplayDialogueGraph, Int]:
    """Compiles a `.fldlg` JSON `DialogueGraph` into a canonical `flint.gameplay.DialogueGraph`
    backed by `GameplayCondition`/`GameplayEffect` and returns `(compiled_graph, entry_node_id)`."""
    var out = GameplayDialogueGraph(src.id)
    var id_to_int = Dict[String, Int]()
    for i in range(len(src.nodes)):
        id_to_int[src.nodes[i].id] = i
    var entry_id = id_to_int.get(src.entry_node, 0)

    for i in range(len(src.nodes)):
        ref sn = src.nodes[i]
        var gn = GameplayDialogueNode(i, sn.speaker, sn.text)
        if sn.set_flag.byte_length() > 0:
            gn.add_enter_effect(GameplayEffect.set_flag(sn.set_flag))
        for ci in range(len(sn.choices)):
            ref sc = sn.choices[ci]
            var next_id = id_to_int.get(sc.next_node, -1) if sc.next_node.byte_length() > 0 else -1
            var gc = GameplayDialogueChoice(sc.text, next_id)
            if sc.require_flag.byte_length() > 0:
                gc.add_condition(GameplayCondition.flag_true(sc.require_flag))
            if sc.require_item.byte_length() > 0:
                gc.add_condition(
                    GameplayCondition.has_item(
                        _narrative_item_id_hash(sc.require_item), max(1, sc.require_item_count)
                    )
                )
            if sc.require_quest.byte_length() > 0:
                gc.add_condition(
                    GameplayCondition.quest_state(sc.require_quest, sc.require_quest_state)
                )
            if sc.set_flag.byte_length() > 0:
                gc.add_effect(GameplayEffect.set_flag(sc.set_flag))
            if sc.start_quest.byte_length() > 0:
                gc.add_effect(GameplayEffect.set_quest_state(sc.start_quest, GP_QUEST_ACTIVE))
            if sc.set_quest_id.byte_length() > 0 and sc.set_quest_state >= 0:
                gc.add_effect(GameplayEffect.set_quest_state(sc.set_quest_id, sc.set_quest_state))
            if sc.give_item.byte_length() > 0:
                gc.add_effect(
                    GameplayEffect.give_item(
                        _narrative_item_id_hash(sc.give_item), max(1, sc.give_item_count)
                    )
                )
            if sc.take_item.byte_length() > 0:
                gc.add_effect(
                    GameplayEffect.take_item(
                        _narrative_item_id_hash(sc.take_item), max(1, sc.take_item_count)
                    )
                )
            if sc.add_counter.byte_length() > 0:
                gc.add_effect(GameplayEffect.add_counter(sc.add_counter, sc.add_counter_delta))
            gn.add_choice(gc^)
        _ = out.add_node(gn^)
    return (out^, entry_id)


def _narrative_item_id_hash(name: String) -> Int:
    """Deterministic positive 31-bit FNV-1a item ID hash for `.flquest` / `.flitems` names."""
    var h = UInt64(14695981039346656037)
    var bs = name.as_bytes()
    for i in range(len(bs)):
        h ^= UInt64(bs[i])
        h *= UInt64(1099511628211)
    var id = Int(h & UInt64(0x7FFFFFFF))
    return id if id > 0 else 1


def narrative_item_id_hash(name: String) -> Int:
    """Public alias for deterministic `.flquest`/`.flitems` string-to-Int item ID hashing."""
    return _narrative_item_id_hash(name)


def compile_items_to_gameplay(db: ItemDatabase, mut catalog: GameplayItemCatalog) -> Int:
    """Compiles all `.flitems` `ItemDef`s from `ItemDatabase` into a live `flint.gameplay.ItemCatalog`
    using the exact `_narrative_item_id_hash(it.id)` IDs emitted by `compile_quest_to_gameplay`."""
    var added = 0
    for i in range(len(db.items)):
        ref src = db.items[i]
        if src.id.byte_length() == 0:
            continue
        var iid = _narrative_item_id_hash(src.id)
        var equip_slot = src.equip_slot
        if equip_slot < 0:
            equip_slot = EQUIP_SLOT_NONE
            if src.has_tag("weapon"):
                equip_slot = EQUIP_SLOT_WEAPON
            elif src.has_tag("offhand") or src.has_tag("shield"):
                equip_slot = EQUIP_SLOT_OFFHAND
            elif src.has_tag("armor"):
                equip_slot = EQUIP_SLOT_ARMOR
            elif src.has_tag("accessory") or src.has_tag("ring"):
                equip_slot = EQUIP_SLOT_ACCESSORY
        var disp_name = src.name if src.name.byte_length() > 0 else src.id
        var weight = (
            max(Float32(0.0), src.weight)
            if src.weight >= Float32(0.0)
            else (Float32(0.5) if src.has_tag("light") else Float32(1.0))
        )
        catalog.register(
            GameplayItemDef.make(
                item_id=iid,
                name=disp_name,
                max_stack=max(1, src.max_stack),
                grid_w=max(1, src.grid_w),
                grid_h=max(1, src.grid_h),
                weight=weight,
                equip_slot=equip_slot,
                weapon_damage_bonus=src.weapon_damage_bonus,
                armor_mitigation=src.armor_mitigation,
                heal_hp=src.heal_hp,
                restore_stamina=src.restore_stamina,
                damage_buff_mult=src.damage_buff_mult,
                damage_buff_sec=src.damage_buff_sec,
                consumable=src.consumable,
            )
        )
        added += 1
    return added


def compile_items_to_gameplay_catalog(
    db: ItemDatabase, mut catalog: GameplayCatalogResource
) -> Int:
    """Compiles all `.flitems` `ItemDef`s (including weapon/armor/consumable combat stats) from
    `ItemDatabase` directly into `GameplayCatalogResource.items` (`#095`)."""
    return compile_items_to_gameplay(db, catalog.items)


def compile_quest_to_gameplay(src: QuestDef) -> GameplayQuestDef:
    """Compiles a `.flquest` JSON `QuestDef` into a canonical `flint.gameplay.QuestDef`."""
    var out = GameplayQuestDef(src.id, src.title)
    if src.prereq_quest.byte_length() > 0:
        out.add_prerequisite(src.prereq_quest)
    for i in range(len(src.objectives)):
        ref obj = src.objectives[i]
        var counter_key = src.id + ":" + obj.id
        out.add_objective(obj.id, obj.description, counter_key, obj.required_count)
    if src.reward_flag.byte_length() > 0:
        out.add_reward_effect(GameplayEffect.set_flag(src.reward_flag))
    if src.reward_item.byte_length() > 0:
        var qty = src.reward_count if src.reward_count > 0 else 1
        out.add_reward_effect(GameplayEffect.give_item(_narrative_item_id_hash(src.reward_item), qty))
    return out^


def compile_items_json_to_catalog(
    json_str: String, mut catalog: GameplayCatalogResource
) raises -> Int:
    """Parses a `.flitems` JSON document and compiles all items (including combat stats) into `GameplayCatalogResource`."""
    var db = ItemDatabase()
    _ = db.load_json(json_str)
    return compile_items_to_gameplay_catalog(db, catalog)


def compile_quests_json_to_catalog(
    json_str: String, mut catalog: GameplayCatalogResource
) raises -> Int:
    """Parses a `.flquest` JSON document and compiles all quests directly into `GameplayCatalogResource`."""
    var ql = QuestLog()
    _ = ql.load_json(json_str)
    var added = 0
    for i in range(len(ql.quests)):
        catalog.add_quest(compile_quest_to_gameplay(ql.quests[i]))
        added += 1
    return added


def compile_dialogue_json_to_catalog(
    json_str: String, mut catalog: GameplayCatalogResource
) raises -> Int:
    """Parses a `.fldlg` JSON document, compiles it directly into `GameplayCatalogResource`, and returns its entry node ID."""
    var dg = DialogueGraph.from_json(json_str)
    var compiled = compile_dialogue_to_gameplay(dg)
    catalog.add_dialogue(compiled[0].copy())
    return compiled[1]
