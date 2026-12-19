"""Branching Dialogue & Condition/Effect Quest Graph (`flint.gameplay.dialogue_quest`).

Provides deterministic, `ComponentRegistry`-serializable quest progression and
branching NPC dialogue:
  - `GameplayCondition` & `GameplayEffect`: typed flag/counter/quest/item predicates and mutations.
  - `QuestDef` & `QuestLogComponent`: prerequisite-gated multi-objective quest graph with
    automatic completion triggers and inventory delta queue.
  - `DialogueGraph` & `DialogueRunner`: conditional branching dialogue nodes with
    on-enter and choice effects, plus deterministic JSON round-trip.
"""
from std.collections import List
from flint.ecs.world import Component, Entity, STORAGE_TABLE, comp_hash64
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.scene.transform_hierarchy import SerializableComponent
from flint.assets.json import JsonDocument, parse_json

# Condition kinds
comptime COND_FLAG_TRUE: Int = 0
comptime COND_FLAG_FALSE: Int = 1
comptime COND_COUNTER_GTE: Int = 2
comptime COND_COUNTER_EQ: Int = 3
comptime COND_QUEST_STATE: Int = 4
comptime COND_HAS_ITEM: Int = 5

# Effect kinds
comptime EFF_SET_FLAG: Int = 0
comptime EFF_CLEAR_FLAG: Int = 1
comptime EFF_ADD_COUNTER: Int = 2
comptime EFF_SET_QUEST_STATE: Int = 3
comptime EFF_GIVE_ITEM: Int = 4
comptime EFF_TAKE_ITEM: Int = 5

# Quest lifecycle states
comptime QUEST_LOCKED: Int = 0
comptime QUEST_ACTIVE: Int = 1
comptime QUEST_COMPLETED: Int = 2
comptime QUEST_FAILED: Int = 3


def parse_quest_state_name(name: String, default_state: Int = QUEST_COMPLETED) -> Int:
    """Parses a human-readable `.fldlg`/`.flquest` quest state name into `QUEST_*` constants (`#095`)."""
    if name == "locked" or name == "inactive" or name == "LOCKED" or name == "INACTIVE":
        return QUEST_LOCKED
    if name == "active" or name == "ACTIVE" or name == "started":
        return QUEST_ACTIVE
    if name == "completed" or name == "complete" or name == "COMPLETED" or name == "done":
        return QUEST_COMPLETED
    if name == "failed" or name == "FAILED":
        return QUEST_FAILED
    return default_state


def _escape_json(s: String) -> String:
    var out = String('"')
    for b in s.as_bytes():
        if b == 34:
            out += '\\"'
        elif b == 92:
            out += "\\\\"
        elif b == 10:
            out += "\\n"
        else:
            out += chr(Int(b))
    out += '"'
    return out


@fieldwise_init
struct GameplayCondition(Copyable, Movable):
    """Typed condition predicate over flags, counters, quest states, or item counts."""
    var kind: Int
    var key: String
    var int_value: Int
    var item_id: Int

    @staticmethod
    def flag_true(flag: String) -> Self:
        return Self(COND_FLAG_TRUE, flag, 1, -1)

    @staticmethod
    def flag_false(flag: String) -> Self:
        return Self(COND_FLAG_FALSE, flag, 0, -1)

    @staticmethod
    def counter_gte(key: String, min_val: Int) -> Self:
        return Self(COND_COUNTER_GTE, key, min_val, -1)

    @staticmethod
    def quest_state(quest_id: String, expected_state: Int) -> Self:
        return Self(COND_QUEST_STATE, quest_id, expected_state, -1)

    @staticmethod
    def has_item(item_id: Int, min_qty: Int = 1) -> Self:
        return Self(COND_HAS_ITEM, "", min_qty, item_id)


@fieldwise_init
struct GameplayEffect(Copyable, Movable):
    """Typed state mutation applied by dialogue choices or quest completion."""
    var kind: Int
    var key: String
    var int_value: Int
    var item_id: Int

    @staticmethod
    def set_flag(flag: String) -> Self:
        return Self(EFF_SET_FLAG, flag, 1, -1)

    @staticmethod
    def clear_flag(flag: String) -> Self:
        return Self(EFF_CLEAR_FLAG, flag, 0, -1)

    @staticmethod
    def add_counter(key: String, delta: Int) -> Self:
        return Self(EFF_ADD_COUNTER, key, delta, -1)

    @staticmethod
    def set_quest_state(quest_id: String, state: Int) -> Self:
        return Self(EFF_SET_QUEST_STATE, quest_id, state, -1)

    @staticmethod
    def give_item(item_id: Int, qty: Int = 1) -> Self:
        return Self(EFF_GIVE_ITEM, "", max(1, qty), item_id)

    @staticmethod
    def take_item(item_id: Int, qty: Int = 1) -> Self:
        return Self(EFF_TAKE_ITEM, "", max(1, qty), item_id)


@fieldwise_init
struct QuestObjective(Copyable, Movable):
    var id: String
    var description: String
    var counter_key: String
    var target_count: Int
    var optional: Bool


struct QuestDef(Copyable, Movable):
    """Declarative quest definition with prerequisites, counter objectives, and reward effects."""
    var quest_id: String
    var title: String
    var prerequisites: List[String]
    var objectives: List[QuestObjective]
    var on_complete_effects: List[GameplayEffect]

    def __init__(out self, quest_id: String, title: String):
        self.quest_id = quest_id
        self.title = title
        self.prerequisites = List[String]()
        self.objectives = List[QuestObjective]()
        self.on_complete_effects = List[GameplayEffect]()

    def add_prerequisite(mut self, prereq_quest_id: String):
        self.prerequisites.append(prereq_quest_id)

    def add_objective(
        mut self,
        id: String,
        description: String,
        counter_key: String,
        target_count: Int,
        optional: Bool = False,
    ):
        self.objectives.append(QuestObjective(id, description, counter_key, max(1, target_count), optional))

    def add_reward_effect(mut self, var eff: GameplayEffect):
        self.on_complete_effects.append(eff^)


@fieldwise_init
struct PendingItemDelta(Copyable, ImplicitlyCopyable, Movable):
    var item_id: Int
    var delta_qty: Int


struct QuestLogComponent(SerializableComponent):
    """`ComponentRegistry`-serializable quest log, world-state flags, and counters."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.gameplay.QuestLogComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "QuestLogComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("GQLG")
    comptime SCHEMA_VERSION: Int = 2

    var flags: List[String]
    var cleared_flags: List[String]
    var counter_keys: List[String]
    var counter_vals: List[Int]
    var quest_ids: List[String]
    var quest_states: List[Int]
    var pending_item_deltas: List[PendingItemDelta]

    def __init__(out self):
        self.flags = List[String]()
        self.cleared_flags = List[String]()
        self.counter_keys = List[String]()
        self.counter_vals = List[Int]()
        self.quest_ids = List[String]()
        self.quest_states = List[Int]()
        self.pending_item_deltas = List[PendingItemDelta]()

    def has_flag(self, flag: String) -> Bool:
        for i in range(len(self.flags)):
            if self.flags[i] == flag:
                return True
        return False

    def was_flag_cleared(self, flag: String) -> Bool:
        for i in range(len(self.cleared_flags)):
            if self.cleared_flags[i] == flag:
                return True
        return False

    def set_flag(mut self, flag: String):
        for i in range(len(self.cleared_flags)):
            if self.cleared_flags[i] == flag:
                _ = self.cleared_flags.pop(i)
                break
        if not self.has_flag(flag):
            self.flags.append(flag)

    def clear_flag(mut self, flag: String):
        for i in range(len(self.flags)):
            if self.flags[i] == flag:
                _ = self.flags.pop(i)
                break
        if not self.was_flag_cleared(flag):
            self.cleared_flags.append(flag)

    def get_counter(self, key: String) -> Int:
        for i in range(len(self.counter_keys)):
            if self.counter_keys[i] == key:
                return self.counter_vals[i]
        return 0

    def add_counter(mut self, key: String, delta: Int):
        for i in range(len(self.counter_keys)):
            if self.counter_keys[i] == key:
                self.counter_vals[i] += delta
                return
        self.counter_keys.append(key)
        self.counter_vals.append(delta)

    def get_quest_state(self, quest_id: String) -> Int:
        for i in range(len(self.quest_ids)):
            if self.quest_ids[i] == quest_id:
                return self.quest_states[i]
        return QUEST_LOCKED

    def set_quest_state(mut self, quest_id: String, state: Int):
        for i in range(len(self.quest_ids)):
            if self.quest_ids[i] == quest_id:
                self.quest_states[i] = state
                return
        self.quest_ids.append(quest_id)
        self.quest_states.append(state)

    def eval_condition(self, cond: GameplayCondition, item_count: Int = 0) -> Bool:
        if cond.kind == COND_FLAG_TRUE:
            return self.has_flag(cond.key)
        if cond.kind == COND_FLAG_FALSE:
            return not self.has_flag(cond.key)
        if cond.kind == COND_COUNTER_GTE:
            return self.get_counter(cond.key) >= cond.int_value
        if cond.kind == COND_COUNTER_EQ:
            return self.get_counter(cond.key) == cond.int_value
        if cond.kind == COND_QUEST_STATE:
            return self.get_quest_state(cond.key) == cond.int_value
        if cond.kind == COND_HAS_ITEM:
            return item_count >= cond.int_value
        return False

    def apply_effect(mut self, eff: GameplayEffect):
        if eff.kind == EFF_SET_FLAG:
            self.set_flag(eff.key)
        elif eff.kind == EFF_CLEAR_FLAG:
            self.clear_flag(eff.key)
        elif eff.kind == EFF_ADD_COUNTER:
            self.add_counter(eff.key, eff.int_value)
        elif eff.kind == EFF_SET_QUEST_STATE:
            self.set_quest_state(eff.key, eff.int_value)
        elif eff.kind == EFF_GIVE_ITEM:
            self.pending_item_deltas.append(PendingItemDelta(eff.item_id, abs(eff.int_value)))
        elif eff.kind == EFF_TAKE_ITEM:
            self.pending_item_deltas.append(PendingItemDelta(eff.item_id, -abs(eff.int_value)))

    def can_start_quest(self, quest: QuestDef) -> Bool:
        if self.get_quest_state(quest.quest_id) != QUEST_LOCKED:
            return False
        for i in range(len(quest.prerequisites)):
            if self.get_quest_state(quest.prerequisites[i]) != QUEST_COMPLETED:
                return False
        return True

    def advance_quests(mut self, quests: List[QuestDef]) -> List[String]:
        """Checks active quests against objective counters; completes satisfied quests,
        applies their reward effects, and returns newly completed quest IDs."""
        var completed = List[String]()
        for q_idx in range(len(quests)):
            ref q = quests[q_idx]
            if self.get_quest_state(q.quest_id) != QUEST_ACTIVE:
                continue
            var all_done = True
            for o_idx in range(len(q.objectives)):
                ref obj = q.objectives[o_idx]
                if not obj.optional and self.get_counter(obj.counter_key) < obj.target_count:
                    all_done = False
                    break
            if all_done:
                self.set_quest_state(q.quest_id, QUEST_COMPLETED)
                for e_idx in range(len(q.on_complete_effects)):
                    self.apply_effect(q.on_complete_effects[e_idx])
                completed.append(q.quest_id)
        return completed^

    def write_bin(self, mut out: BlobWriter):
        out.integer(len(self.flags))
        for i in range(len(self.flags)):
            out.text(self.flags[i])
        out.integer(len(self.counter_keys))
        for i in range(len(self.counter_keys)):
            out.text(self.counter_keys[i])
            out.integer(self.counter_vals[i])
        out.integer(len(self.quest_ids))
        for i in range(len(self.quest_ids)):
            out.text(self.quest_ids[i])
            out.integer(self.quest_states[i])
        out.integer(len(self.pending_item_deltas))
        for i in range(len(self.pending_item_deltas)):
            out.integer(self.pending_item_deltas[i].item_id)
            out.integer(self.pending_item_deltas[i].delta_qty)
        out.integer(len(self.cleared_flags))
        for i in range(len(self.cleared_flags)):
            out.text(self.cleared_flags[i])

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var ql = Self()
        var n_flags = max(0, reader.integer())
        for _ in range(n_flags):
            ql.flags.append(reader.text())
        var n_cnt = max(0, reader.integer())
        for _ in range(n_cnt):
            ql.counter_keys.append(reader.text())
            ql.counter_vals.append(reader.integer())
        var n_q = max(0, reader.integer())
        for _ in range(n_q):
            ql.quest_ids.append(reader.text())
            ql.quest_states.append(reader.integer())
        var n_pd = max(0, reader.integer())
        for _ in range(n_pd):
            var iid = reader.integer()
            var dqty = reader.integer()
            ql.pending_item_deltas.append(PendingItemDelta(iid, dqty))
        if version >= 2:
            var n_cf = max(0, reader.integer())
            for _ in range(n_cf):
                ql.cleared_flags.append(reader.text())
        return ql^

    def write_json(self) -> String:
        var s = String('{"flags":[')
        for i in range(len(self.flags)):
            if i > 0:
                s += ","
            s += _escape_json(self.flags[i])
        s += '],"cleared_flags":['
        for i in range(len(self.cleared_flags)):
            if i > 0:
                s += ","
            s += _escape_json(self.cleared_flags[i])
        s += '],"counters":['
        for i in range(len(self.counter_keys)):
            if i > 0:
                s += ","
            s += '{"k":' + _escape_json(self.counter_keys[i]) + ',"v":' + String(self.counter_vals[i]) + "}"
        s += '],"quests":['
        for i in range(len(self.quest_ids)):
            if i > 0:
                s += ","
            s += '{"id":' + _escape_json(self.quest_ids[i]) + ',"state":' + String(self.quest_states[i]) + "}"
        s += '],"pending_item_deltas":['
        for i in range(len(self.pending_item_deltas)):
            if i > 0:
                s += ","
            s += (
                '{"id":'
                + String(self.pending_item_deltas[i].item_id)
                + ',"qty":'
                + String(self.pending_item_deltas[i].delta_qty)
                + "}"
            )
        s += "]}"
        return s

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var ql = Self()
        var f_arr = doc.object_get(node, "flags")
        for i in range(doc.array_size(f_arr)):
            ql.flags.append(doc.text(doc.at(f_arr, i), ""))
        var cf_arr = doc.object_get(node, "cleared_flags")
        for i in range(doc.array_size(cf_arr)):
            ql.cleared_flags.append(doc.text(doc.at(cf_arr, i), ""))
        var c_arr = doc.object_get(node, "counters")
        for i in range(doc.array_size(c_arr)):
            var co = doc.at(c_arr, i)
            ql.counter_keys.append(doc.text(doc.object_get(co, "k"), ""))
            ql.counter_vals.append(doc.integer(doc.object_get(co, "v"), 0))
        var q_arr = doc.object_get(node, "quests")
        for i in range(doc.array_size(q_arr)):
            var qo = doc.at(q_arr, i)
            ql.quest_ids.append(doc.text(doc.object_get(qo, "id"), ""))
            ql.quest_states.append(doc.integer(doc.object_get(qo, "state"), QUEST_LOCKED))
        var pd_arr = doc.object_get(node, "pending_item_deltas")
        for i in range(doc.array_size(pd_arr)):
            var pdo = doc.at(pd_arr, i)
            ql.pending_item_deltas.append(
                PendingItemDelta(
                    doc.integer(doc.object_get(pdo, "id"), 0),
                    doc.integer(doc.object_get(pdo, "qty"), 0),
                )
            )
        return ql^


# ---------------------------------------------------------------------------
# Branching Dialogue Graph & Runner
# ---------------------------------------------------------------------------


struct DialogueChoice(Copyable, Movable):
    var text: String
    var next_node_id: Int
    var conditions: List[GameplayCondition]
    var effects: List[GameplayEffect]

    def __init__(out self, text: String, next_node_id: Int = -1):
        self.text = text
        self.next_node_id = next_node_id
        self.conditions = List[GameplayCondition]()
        self.effects = List[GameplayEffect]()

    def add_condition(mut self, var cond: GameplayCondition):
        self.conditions.append(cond^)

    def add_effect(mut self, var eff: GameplayEffect):
        self.effects.append(eff^)


struct DialogueNode(Copyable, Movable):
    var node_id: Int
    var speaker: String
    var text: String
    var choices: List[DialogueChoice]
    var on_enter_effects: List[GameplayEffect]

    def __init__(out self, node_id: Int, speaker: String, text: String):
        self.node_id = node_id
        self.speaker = speaker
        self.text = text
        self.choices = List[DialogueChoice]()
        self.on_enter_effects = List[GameplayEffect]()

    def add_choice(mut self, var choice: DialogueChoice):
        self.choices.append(choice^)

    def add_enter_effect(mut self, var eff: GameplayEffect):
        self.on_enter_effects.append(eff^)


struct DialogueGraph(Copyable, Movable):
    """Collection of branching dialogue nodes addressable by `node_id` with first-class `entry_node_id` (`#095`)."""
    var graph_id: String
    var entry_node_id: Int
    var nodes: List[DialogueNode]

    def __init__(out self, graph_id: String = "default", entry_node_id: Int = -1):
        self.graph_id = graph_id
        self.entry_node_id = entry_node_id
        self.nodes = List[DialogueNode]()

    def resolved_entry_node_id(self) -> Int:
        """Returns explicit `entry_node_id` when `>= 0`, falling back to `nodes[0].node_id` or `0`."""
        if self.entry_node_id >= 0:
            return self.entry_node_id
        if len(self.nodes) > 0:
            return self.nodes[0].node_id
        return 0

    def add_node(mut self, var node: DialogueNode) -> Int:
        var idx = len(self.nodes)
        self.nodes.append(node^)
        return idx

    def find_node(self, node_id: Int) -> Int:
        for i in range(len(self.nodes)):
            if self.nodes[i].node_id == node_id:
                return i
        return -1


def apply_quest_effect_checked(
    mut quest_log: QuestLogComponent,
    eff: GameplayEffect,
    quests: List[QuestDef],
) -> Bool:
    """Applies `eff` to `quest_log`, enforcing `QuestLogComponent.can_start_quest` prerequisites
    whenever `EFF_SET_QUEST_STATE` attempts to activate a registered quest (`#095`)."""
    if eff.kind == EFF_SET_QUEST_STATE and eff.int_value == QUEST_ACTIVE:
        for qi in range(len(quests)):
            if quests[qi].quest_id == eff.key:
                if not quest_log.can_start_quest(quests[qi]):
                    return False
                break
        quest_log.set_quest_state(eff.key, eff.int_value)
        return True
    quest_log.apply_effect(eff)
    return True


struct DialogueRunner(Copyable, Movable):
    """Deterministic branching dialogue runner evaluating conditions and firing effects."""
    var active: Bool
    var current_node_id: Int
    var visited_nodes: List[Int]

    def __init__(out self):
        self.active = False
        self.current_node_id = -1
        self.visited_nodes = List[Int]()

    def start(
        mut self,
        graph: DialogueGraph,
        start_node_id: Int,
        mut quest_log: QuestLogComponent,
        quests: List[QuestDef] = List[QuestDef](),
    ) -> Bool:
        """Enters `start_node_id` and routes all `on_enter_effects` through
        `apply_quest_effect_checked` so quest activations enforce `can_start_quest` (`#095`)."""
        var idx = graph.find_node(start_node_id)
        if idx < 0:
            self.active = False
            self.current_node_id = -1
            return False
        self.active = True
        self.current_node_id = start_node_id
        self.visited_nodes.append(start_node_id)
        ref nd = graph.nodes[idx]
        for i in range(len(nd.on_enter_effects)):
            _ = apply_quest_effect_checked(quest_log, nd.on_enter_effects[i], quests)
        return True

    def available_choice_indices(
        self,
        graph: DialogueGraph,
        quest_log: QuestLogComponent,
        item_id: Int = -1,
        item_count: Int = 0,
    ) -> List[Int]:
        var out = List[Int]()
        if not self.active:
            return out^
        var idx = graph.find_node(self.current_node_id)
        if idx < 0:
            return out^
        ref nd = graph.nodes[idx]
        for c_idx in range(len(nd.choices)):
            ref ch = nd.choices[c_idx]
            var ok = True
            for k in range(len(ch.conditions)):
                ref cond = ch.conditions[k]
                var ic = item_count if (cond.kind == COND_HAS_ITEM and cond.item_id == item_id) else 0
                if not quest_log.eval_condition(cond, ic):
                    ok = False
                    break
            if ok:
                out.append(c_idx)
        return out^

    def select_choice(
        mut self,
        graph: DialogueGraph,
        choice_index: Int,
        mut quest_log: QuestLogComponent,
        item_id: Int = -1,
        item_count: Int = 0,
        quests: List[QuestDef] = List[QuestDef](),
    ) -> Bool:
        if not self.active:
            return False
        var idx = graph.find_node(self.current_node_id)
        if idx < 0:
            return False
        ref nd = graph.nodes[idx]
        if choice_index < 0 or choice_index >= len(nd.choices):
            return False
        ref ch = nd.choices[choice_index]
        for k in range(len(ch.conditions)):
            ref cond = ch.conditions[k]
            var ic = item_count if (cond.kind == COND_HAS_ITEM and cond.item_id == item_id) else 0
            if not quest_log.eval_condition(cond, ic):
                return False
        for e_idx in range(len(ch.effects)):
            _ = apply_quest_effect_checked(quest_log, ch.effects[e_idx], quests)
        if ch.next_node_id < 0:
            self.active = False
            self.current_node_id = -1
            return True
        return self.start(graph, ch.next_node_id, quest_log, quests)


struct DialogueRunnerComponent(SerializableComponent, Copyable, Movable):
    """ECS Component wrapping a live `DialogueRunner` ticked inside `GameplayPlugin`.
    Supports cross-entity NPC dialogue via `interlocutor_entity` / `interlocutor_slot`,
    evaluating/mutating `QuestLogComponent` and `InventoryComponent` on the interlocutor
    (falling back to self when `interlocutor_entity == 0`, `#095`)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.gameplay.DialogueRunnerComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "DialogueRunner"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("DLGR")
    comptime SCHEMA_VERSION: Int = 3

    var graph_id: String
    var runner: DialogueRunner
    var pending_start_node: Int
    var pending_choice_idx: Int
    var choices_executed: Int
    var interlocutor_entity: UInt64
    var interlocutor_slot: Int

    def __init__(
        out self,
        graph_id: String = "default",
        start_node: Int = -1,
        interlocutor_entity: UInt64 = 0,
        interlocutor_slot: Int = -1,
    ):
        self.graph_id = graph_id
        self.runner = DialogueRunner()
        self.pending_start_node = start_node
        self.pending_choice_idx = -1
        self.choices_executed = 0
        self.interlocutor_entity = interlocutor_entity
        self.interlocutor_slot = interlocutor_slot

    def __init__(out self, *, copy: Self):
        self.graph_id = copy.graph_id
        self.runner = copy.runner.copy()
        self.pending_start_node = copy.pending_start_node
        self.pending_choice_idx = copy.pending_choice_idx
        self.choices_executed = copy.choices_executed
        self.interlocutor_entity = copy.interlocutor_entity
        self.interlocutor_slot = copy.interlocutor_slot

    def set_interlocutor(mut self, entity: Entity):
        """Binds this NPC dialogue runner to evaluate/mutate `entity`'s quest log & inventory."""
        self.interlocutor_entity = entity.to_bits()
        self.interlocutor_slot = -1

    def queue_start(mut self, graph_id: String, start_node_id: Int):
        self.graph_id = graph_id
        self.pending_start_node = start_node_id
        self.pending_choice_idx = -1

    def queue_choice(mut self, choice_idx: Int):
        self.pending_choice_idx = choice_idx

    def write_bin(self, mut out: BlobWriter):
        out.text(self.graph_id)
        out.boolean(self.runner.active)
        out.integer(self.runner.current_node_id)
        out.integer(len(self.runner.visited_nodes))
        for i in range(len(self.runner.visited_nodes)):
            out.integer(self.runner.visited_nodes[i])
        out.integer(self.pending_start_node)
        out.integer(self.pending_choice_idx)
        out.integer(self.choices_executed)
        out.u64(self.interlocutor_entity)
        out.integer(self.interlocutor_slot)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var c = Self()
        c.graph_id = reader.text()
        c.runner.active = reader.boolean()
        c.runner.current_node_id = reader.integer()
        var n_vis = max(0, reader.integer())
        for _ in range(n_vis):
            c.runner.visited_nodes.append(reader.integer())
        c.pending_start_node = reader.integer()
        c.pending_choice_idx = reader.integer()
        if version < 2:
            # Skip legacy v1 single-item fields removed in v13 (#095)
            _ = reader.integer()
            _ = reader.integer()
        c.choices_executed = reader.integer()
        if version >= 3:
            c.interlocutor_entity = reader.u64()
            c.interlocutor_slot = reader.integer()
        return c^

    def write_json(self) -> String:
        var s = String('{"graph_id":') + _escape_json(self.graph_id)
        s += ',"active":' + ("true" if self.runner.active else "false")
        s += ',"current_node_id":' + String(self.runner.current_node_id)
        s += ',"visited":['
        for i in range(len(self.runner.visited_nodes)):
            if i > 0:
                s += ","
            s += String(self.runner.visited_nodes[i])
        s += '],"pending_start_node":' + String(self.pending_start_node)
        s += ',"pending_choice_idx":' + String(self.pending_choice_idx)
        s += ',"choices_executed":' + String(self.choices_executed)
        s += ',"interlocutor_entity":' + String(self.interlocutor_entity)
        s += ',"interlocutor_slot":' + String(self.interlocutor_slot) + "}"
        return s

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var c = Self()
        c.graph_id = doc.text(doc.object_get(node, "graph_id"), "default")
        c.runner.active = doc.boolean(doc.object_get(node, "active"), False)
        c.runner.current_node_id = doc.integer(doc.object_get(node, "current_node_id"), -1)
        var v_arr = doc.object_get(node, "visited")
        for i in range(doc.array_size(v_arr)):
            c.runner.visited_nodes.append(doc.integer(doc.at(v_arr, i), -1))
        c.pending_start_node = doc.integer(doc.object_get(node, "pending_start_node"), -1)
        c.pending_choice_idx = doc.integer(doc.object_get(node, "pending_choice_idx"), -1)
        c.choices_executed = doc.integer(doc.object_get(node, "choices_executed"), 0)
        var ie_node = doc.object_get(node, "interlocutor_entity")
        if ie_node >= 0:
            var signed_ie = doc.integer(ie_node, 0)
            c.interlocutor_entity = UInt64(0) if signed_ie < 0 else doc.u64(ie_node, UInt64(0))
        c.interlocutor_slot = doc.integer(doc.object_get(node, "interlocutor_slot"), -1)
        return c^
