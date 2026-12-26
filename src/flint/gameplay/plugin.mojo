"""Flint v5 Action-RPG Gameplay Plugin & Destruction Render/Audio/Nav Bridge (`flint.gameplay.plugin`).

Provides:
- `GameplayEventBus`: `Resource` collecting deterministic `DamageEvent`s and quest/item counts.
- `GameplayCatalogResource`: `Resource` holding `ItemCatalog`, `QuestDef`s, and `SaveSlotManager`.
- `register_gameplay_components(mut world: World)` (paired with `register_gameplay_codecs`).
- `GameplayPlugin`: installs fixed-tick combat stepping (`step_combat_tick`), world-space
  `HitboxComponent` vs `HurtboxComponent` resolution (`evaluate_combat_hit`) with knockback +
  spatial modal foley, `QuestLogComponent.pending_item_deltas` -> `InventoryComponent` sync,
  and live `DestructionQueueResource` flushing (uploading visible Voronoi shard meshes into
  `ScalableRenderer`, hiding intact parent meshes, firing spatial shatter foley, and invalidating
  overlapping `NavMesh` bounds).
"""
from std.collections import List
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FixedTime,
    Resource,
    Resources,
    STAGE_FIXED_UPDATE,
    STAGE_POST_UPDATE,
)
from flint.audio.foley import FOLEY_MAT_STEEL
from flint.audio.server import AudioServer
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.ecs.world import Entity, NULL_ENTITY, ParallelCommands, World, comp_hash64
from flint.gameplay.combat import (
    MAX_DAMAGE_EVENTS,
    CombatStateComponent,
    DamageEvent,
    DamageEventRing,
    HitboxComponent,
    HurtboxComponent,
    evaluate_combat_hit,
    step_combat_tick,
)
from flint.gameplay.dialogue_quest import (
    COND_HAS_ITEM,
    DialogueGraph,
    DialogueRunner,
    DialogueRunnerComponent,
    QuestDef,
    QuestLogComponent,
    apply_quest_effect_checked,
)
from flint.gameplay.inventory_save import (
    GameplayCatalogResource,
    InventoryComponent,
    ItemCatalog,
    SaveSlotManager,
    register_gameplay_codecs,
)
from flint.nav.plugin import NavPluginStateResource
from flint.nav.streaming_cache import StreamingNavTileCache
from flint.physics.destruction import DestructionQueueResource
from flint.physics.plugin import (
    CharacterControllerComponent,
    RigidBodyComponent,
)
from flint.physics.world import PhysicsWorld
from flint.render.material_graph import MaterialAsset
from flint.render.plugin import MeshRendererComponent
from flint.render.render_world import ScalableRenderer
from flint.scene.transform_hierarchy import (
    GlobalTransform,
    LocalTransform,
    Parent,
    SerializableComponent,
)


def _gameplay_bin_write[C: SerializableComponent](comp_addr: Int, writer_addr: Int):
    ref comp = Pointer[C, ImmAnyOrigin](unsafe_from_address=comp_addr)[unsafe_offset=0]
    ref out = Pointer[BlobWriter, MutAnyOrigin](unsafe_from_address=writer_addr)[unsafe_offset=0]
    out.begin(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
    comp.write_bin(out)
    out.end()


def _gameplay_bin_read[C: SerializableComponent](comp_addr: Int, reader_addr: Int) -> Bool:
    ref reader = Pointer[BlobReader, MutAnyOrigin](unsafe_from_address=reader_addr)[unsafe_offset=0]
    try:
        var ver = reader.enter(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
        var val = C.read_bin(reader, ver)
        reader.leave()
        var dst = Pointer[C, MutAnyOrigin](unsafe_from_address=comp_addr)
        dst.unsafe_write(val^)
        return True
    except:
        return False


def _register_gameplay_bin_hooks[C: SerializableComponent](mut world: World):
    var tid = world.register_component[C]()
    if tid >= 0 and not world.components[tid].has_custom_bin:
        world.set_component_binary_hooks(
            tid, _gameplay_bin_write[C], _gameplay_bin_read[C]
        )


def register_gameplay_components(mut world: World):
    """Idempotently registers all `flint.gameplay` ECS components with binary hooks."""
    _register_gameplay_bin_hooks[CombatStateComponent](world)
    _register_gameplay_bin_hooks[HitboxComponent](world)
    _register_gameplay_bin_hooks[HurtboxComponent](world)
    _register_gameplay_bin_hooks[QuestLogComponent](world)
    _register_gameplay_bin_hooks[InventoryComponent](world)
    _register_gameplay_bin_hooks[DialogueRunnerComponent](world)


comptime DIALOGUE_START_AT_ENTRY: Int = -2


def dialogue_entry_node_id(resources: Resources, graph_id: String) -> Int:
    """Returns the first-class `DialogueGraph.entry_node_id` registered in `GameplayCatalogResource`,
    falling back to the first node of the graph or `0` (`#095`)."""
    var cat_opt = resources.get_ptr[GameplayCatalogResource]()
    if cat_opt:
        ref cat = cat_opt.value()[unsafe_offset=0]
        var gidx = cat.find_dialogue(graph_id)
        if gidx >= 0:
            return cat.dialogues[gidx].resolved_entry_node_id()
    return 0


def start_dialogue_at_entry(
    mut world: World,
    entity: Entity,
    resources: Resources,
    graph_id: String,
    interlocutor_entity: UInt64 = 0,
) -> Bool:
    """Queues `entity`'s `DialogueRunnerComponent` to start `graph_id` at its preserved authored `entry_node_id` (`#095`)."""
    var dr_opt = world.get_ptr_mut[DialogueRunnerComponent](entity)
    if not dr_opt:
        return False
    var entry_id = dialogue_entry_node_id(resources, graph_id)
    if interlocutor_entity != UInt64(0):
        dr_opt.value()[unsafe_offset=0].interlocutor_entity = interlocutor_entity
    dr_opt.value()[unsafe_offset=0].queue_start(graph_id, entry_id)
    return True


def _resolve_dialogue_interlocutor(
    world: World, runner_e: Entity, interlocutor_bits: UInt64
) -> Entity:
    """Resolves the target entity whose `QuestLogComponent`/`InventoryComponent` a
    `DialogueRunnerComponent` evaluates and mutates: explicit live `interlocutor_entity` first,
    falling back to `runner_e` when `interlocutor_bits == 0` (`#095`)."""
    if interlocutor_bits != UInt64(0):
        var ie = Entity.from_bits(interlocutor_bits)
        if world.is_alive(ie):
            return ie
        return NULL_ENTITY
    return runner_e


struct GameplayEventBus(Resource, Movable):
    """Stores bounded `DamageEvent`s in a zero-copy `DamageEventRing` across multi-substep frames
    until drained (`#095`), plus gameplay telemetry counters."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.gameplay.GameplayEventBus")

    var damage_ring: DamageEventRing
    var total_hits_resolved: Int
    var total_kills: Int
    var total_staggers: Int
    var total_item_deltas_applied: Int
    var total_quests_completed: Int
    var total_dialogue_steps: Int
    var fixed_ticks_stepped: Int

    def __init__(out self, max_damage_events: Int = MAX_DAMAGE_EVENTS):
        self.damage_ring = DamageEventRing(max_damage_events)
        self.total_hits_resolved = 0
        self.total_kills = 0
        self.total_staggers = 0
        self.total_item_deltas_applied = 0
        self.total_quests_completed = 0
        self.total_dialogue_steps = 0
        self.fixed_ticks_stepped = 0

    def record_damage_event(mut self, ev: DamageEvent):
        """Appends `ev` directly to the bounded `DamageEventRing` in O(1) without per-hit copy (`#095`)."""
        self.damage_ring.push(ev)

    def pending_damage_count(self) -> Int:
        """Returns the number of queued `DamageEvent`s in `damage_ring` without copying."""
        return len(self.damage_ring.events)

    def drain_damage_events(mut self) -> List[DamageEvent]:
        """Zero-copy drains and returns all accumulated bounded `DamageEvent`s across multi-substep frames (`#095`)."""
        return self.damage_ring.drain()


def _resolve_combat_owner_entity(
    world: World, e: Entity, explicit_owner_bits: UInt64
) -> Entity:
    """Resolves the owning combat actor for a bone-socketed `HitboxComponent` or multi-zone `HurtboxComponent`:
    explicit `owner_entity` bits first, then self if carrying `CombatStateComponent`, then `Parent` chain fallback (`#095`)."""
    if explicit_owner_bits != UInt64(0):
        var oe = Entity.from_bits(explicit_owner_bits)
        if world.is_alive(oe):
            return oe
    if world.has[CombatStateComponent](e):
        return e
    var cur = e
    for _ in range(16):
        var par_opt = world.get_ptr[Parent](cur)
        if not par_opt:
            break
        var pe = par_opt.value()[unsafe_offset=0].entity
        if pe.is_null() or not world.is_alive(pe):
            break
        if world.has[CombatStateComponent](pe):
            return pe
        cur = pe
    return e


def _world_point_for_entity(world: World, e: Entity, local_offset: Vec3) -> Vec3:
    var gt_opt = world.get_ptr[GlobalTransform](e)
    if gt_opt:
        ref gt = gt_opt.value()[unsafe_offset=0]
        return gt.translation + gt.rotation.rotate(local_offset)
    var lt_opt = world.get_ptr[LocalTransform](e)
    if lt_opt:
        ref lt = lt_opt.value()[unsafe_offset=0]
        return lt.translation + lt.rotation.rotate(local_offset)
    return local_offset


def _world_forward_for_entity(world: World, e: Entity) -> Vec3:
    """Extracts world-space forward (`+Z`) from `GlobalTransform` (preferred) or `LocalTransform` (`#095`)."""
    var gt_opt = world.get_ptr[GlobalTransform](e)
    if gt_opt:
        return gt_opt.value()[unsafe_offset=0].rotation.normalized().rotate(Vec3(0.0, 0.0, 1.0))
    var lt_opt = world.get_ptr[LocalTransform](e)
    if lt_opt:
        return lt_opt.value()[unsafe_offset=0].rotation.normalized().rotate(Vec3(0.0, 0.0, 1.0))
    return Vec3(0.0, 0.0, 0.0)


def available_dialogue_choices_with_inventory(
    runner: DialogueRunner,
    graph: DialogueGraph,
    quest_log: QuestLogComponent,
    inv: InventoryComponent,
) -> List[Int]:
    """Multi-item inventory dialogue choice filter: evaluates every `COND_HAS_ITEM` against
    `InventoryComponent.count_item(cond.item_id)` instead of a single `held_item_id` (`#095`)."""
    var out = List[Int]()
    if not runner.active:
        return out^
    var idx = graph.find_node(runner.current_node_id)
    if idx < 0:
        return out^
    ref nd = graph.nodes[idx]
    for c_idx in range(len(nd.choices)):
        ref ch = nd.choices[c_idx]
        var ok = True
        for k in range(len(ch.conditions)):
            ref cond = ch.conditions[k]
            var ic = inv.count_item(cond.item_id) if cond.kind == COND_HAS_ITEM else 0
            if not quest_log.eval_condition(cond, ic):
                ok = False
                break
        if ok:
            out.append(c_idx)
    return out^


def select_dialogue_choice_with_inventory(
    mut runner: DialogueRunner,
    graph: DialogueGraph,
    choice_index: Int,
    mut quest_log: QuestLogComponent,
    inv_opt: Optional[Pointer[InventoryComponent, ImmAnyOrigin]],
    quests: List[QuestDef] = List[QuestDef](),
) -> Bool:
    """Executes `choice_index` using canonical multi-item `InventoryComponent` condition lookup and routes
    every effect (including `EFF_SET_QUEST_STATE` on both choices and target node `on_enter_effects`)
    through prerequisite-checked `QuestLogComponent` updates (`#095`)."""
    if not runner.active:
        return False
    var idx = graph.find_node(runner.current_node_id)
    if idx < 0:
        return False
    ref nd = graph.nodes[idx]
    if choice_index < 0 or choice_index >= len(nd.choices):
        return False
    ref ch = nd.choices[choice_index]
    for k in range(len(ch.conditions)):
        ref cond = ch.conditions[k]
        var ic = 0
        if cond.kind == COND_HAS_ITEM and inv_opt:
            ic = inv_opt.value()[unsafe_offset=0].count_item(cond.item_id)
        if not quest_log.eval_condition(cond, ic):
            return False
    for e_idx in range(len(ch.effects)):
        ref eff = ch.effects[e_idx]
        _ = apply_quest_effect_checked(quest_log, eff, quests)
    if ch.next_node_id < 0:
        runner.active = False
        runner.current_node_id = -1
        return True
    return runner.start(graph, ch.next_node_id, quest_log, quests)


struct _ActiveHitboxEntry(Copyable, Movable):
    var entity: Entity
    var owner_entity: Entity
    var hb: HitboxComponent
    var wpos: Vec3
    var prev_wpos: Vec3
    var use_swept: Bool
    var wtip: Vec3
    var use_blade: Bool
    var attacker_id: Int

    def __init__(
        out self,
        entity: Entity,
        owner_entity: Entity,
        var hb: HitboxComponent,
        wpos: Vec3,
        prev_wpos: Vec3,
        use_swept: Bool,
        wtip: Vec3,
        use_blade: Bool,
        attacker_id: Int,
    ):
        self.entity = entity
        self.owner_entity = owner_entity
        self.hb = hb^
        self.wpos = wpos
        self.prev_wpos = prev_wpos
        self.use_swept = use_swept
        self.wtip = wtip
        self.use_blade = use_blade
        self.attacker_id = attacker_id

    def __init__(out self, *, copy: Self):
        self.entity = copy.entity
        self.owner_entity = copy.owner_entity
        self.hb = copy.hb.copy()
        self.wpos = copy.wpos
        self.prev_wpos = copy.prev_wpos
        self.use_swept = copy.use_swept
        self.wtip = copy.wtip
        self.use_blade = copy.use_blade
        self.attacker_id = copy.attacker_id


def use_consumable_item(
    mut world: World, entity: Entity, catalog: ItemCatalog, item_id: Int
) -> Bool:
    """Applies a consumable item from `entity`'s `InventoryComponent` onto its `CombatStateComponent` (`#095`)."""
    var inv_opt = world.get_ptr_mut[InventoryComponent](entity)
    var cs_opt = world.get_ptr_mut[CombatStateComponent](entity)
    if not inv_opt or not cs_opt:
        return False
    return inv_opt.value()[unsafe_offset=0].use_consumable_item(
        catalog, item_id, cs_opt.value()[unsafe_offset=0]
    )


def _sys_gameplay_fixed(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Fixed-tick combat step, bone-socketed hitbox vs multi-zone hurtbox resolution, knockback,
    audio foley, and quest/inventory sync. Uses zero-alloc ECS `world.for_each1/2` iteration across
    all hot passes (`#019`/`#095`)."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var fix_opt = resources.get_ptr[FixedTime]()
    if fix_opt and fix_opt.value()[unsafe_offset=0].dt > Float32(1.0e-6):
        dt = fix_opt.value()[unsafe_offset=0].dt

    var bus_opt = resources.get_ptr_mut[GameplayEventBus]()
    var audio_opt = resources.get_ptr[AudioServer]()
    var phys_opt = resources.get_ptr_mut[PhysicsWorld]()

    # 1. Step all CombatStateComponents via zero-alloc for_each1
    def _step_combat(e: Entity, cs_ptr: Pointer[CombatStateComponent, MutAnyOrigin]) {ref}:
        _ = e
        step_combat_tick(cs_ptr[unsafe_offset=0], dt)

    _ = world.for_each1[CombatStateComponent](_step_combat)

    # 1b. Sync equipped weapon/armor bonuses from InventoryComponent into sibling CombatStateComponent (`#095`)
    var cat_equip_opt = resources.get_ptr[GameplayCatalogResource]()
    if cat_equip_opt:
        var cat_equip_ptr = cat_equip_opt.value()

        ref cat_equip_ptr_ref = cat_equip_ptr[unsafe_offset=0]
        def _sync_equip_cb(
            ee: Entity,
            inv_ptr: Pointer[InventoryComponent, MutAnyOrigin],
            cs_ptr: Pointer[CombatStateComponent, MutAnyOrigin],
        ) {ref}:
            _ = ee
            inv_ptr[unsafe_offset=0].sync_equipment_to_combat(
                cat_equip_ptr_ref.items, cs_ptr[unsafe_offset=0]
            )

        _ = world.for_each2[InventoryComponent, CombatStateComponent](_sync_equip_cb)

    # 2. Collect active HitboxComponents (including bone-socketed weapon hitboxes with `owner_entity` / `Parent`,
    #    swept anti-tunneling previous origin, and optional blade tip segment), then resolve against ALL
    #    HurtboxComponents via `for_each1[HurtboxComponent]` (#095)
    var active_hitboxes = List[_ActiveHitboxEntry]()

    def _collect_hitboxes(ae: Entity, hb_ptr: Pointer[HitboxComponent, MutAnyOrigin]) {ref}:
        ref hb = hb_ptr[unsafe_offset=0]
        var owner_e = _resolve_combat_owner_entity(world, ae, hb.owner_entity)
        var a_cs_opt = world.get_ptr[CombatStateComponent](owner_e)
        if a_cs_opt:
            ref acs = a_cs_opt.value()[unsafe_offset=0]
            if acs.is_attacking and not acs.is_staggered and not acs.is_dead:
                hb.active = hb.is_window_active(acs.attack_tick)
            else:
                hb.active = False
        if not hb.active:
            hb.has_prev_world_pos = False
            return
        var hb_wpos = _world_point_for_entity(world, ae, hb.local_offset)
        var use_swept = hb.has_prev_world_pos and hb.prev_attack_id == hb.attack_id
        var prev_wpos = hb.prev_world_pos if use_swept else hb_wpos
        hb.prev_world_pos = hb_wpos
        hb.prev_attack_id = hb.attack_id
        hb.has_prev_world_pos = True
        var use_blade = hb.tip_offset.length_squared() > Float32(1.0e-6)
        var hb_wtip = (
            _world_point_for_entity(world, ae, hb.local_offset + hb.tip_offset)
            if use_blade
            else hb_wpos
        )
        var hb_copy = hb.copy()
        var attacker_id = Int(owner_e.to_bits() & UInt64(0x7FFFFFFF))
        active_hitboxes.append(
            _ActiveHitboxEntry(ae, owner_e, hb_copy^, hb_wpos, prev_wpos, use_swept, hb_wtip, use_blade, attacker_id)
        )

    _ = world.for_each1[HitboxComponent](_collect_hitboxes)

    if len(active_hitboxes) > 0:
        def _resolve_hurtbox(
            de: Entity,
            hurt_ptr: Pointer[HurtboxComponent, MutAnyOrigin],
        ) {ref}:
            var bus_opt = resources.get_ptr_mut[GameplayEventBus]()
            var audio_opt = resources.get_ptr[AudioServer]()
            var phys_opt = resources.get_ptr_mut[PhysicsWorld]()
            var hurt_copy = hurt_ptr[unsafe_offset=0].copy()
            if not hurt_copy.enabled:
                return
            var def_owner_e = _resolve_combat_owner_entity(
                world, de, hurt_copy.owner_entity
            )
            var d_cs_opt = world.get_ptr_mut[CombatStateComponent](def_owner_e)
            if not d_cs_opt:
                return
            var d_cs_ptr = d_cs_opt.value()
            var hurt_wpos = _world_point_for_entity(world, de, hurt_copy.local_offset)
            var def_fwd = _world_forward_for_entity(world, def_owner_e)
            var defender_id = Int(def_owner_e.to_bits() & UInt64(0x7FFFFFFF))
            for hi in range(len(active_hitboxes)):
                var ae = active_hitboxes[hi].entity
                var att_owner_e = active_hitboxes[hi].owner_entity
                if def_owner_e == att_owner_e or de == ae:
                    continue
                var a_cs_opt = world.get_ptr_mut[CombatStateComponent](att_owner_e)
                var dummy_attacker = CombatStateComponent()
                var has_att_state = Bool(a_cs_opt)
                var res = (
                    evaluate_combat_hit(
                        active_hitboxes[hi].hb,
                        active_hitboxes[hi].wpos,
                        a_cs_opt.value()[unsafe_offset=0],
                        hurt_copy,
                        hurt_wpos,
                        d_cs_ptr[unsafe_offset=0],
                        active_hitboxes[hi].attacker_id,
                        defender_id,
                        prev_hitbox_world_pos=active_hitboxes[hi].prev_wpos,
                        use_swept_hitbox=active_hitboxes[hi].use_swept,
                        hitbox_world_tip=active_hitboxes[hi].wtip,
                        use_blade_segment=active_hitboxes[hi].use_blade,
                        defender_forward=def_fwd,
                    )
                    if has_att_state
                    else evaluate_combat_hit(
                        active_hitboxes[hi].hb,
                        active_hitboxes[hi].wpos,
                        dummy_attacker,
                        hurt_copy,
                        hurt_wpos,
                        d_cs_ptr[unsafe_offset=0],
                        active_hitboxes[hi].attacker_id,
                        defender_id,
                        prev_hitbox_world_pos=active_hitboxes[hi].prev_wpos,
                        use_swept_hitbox=active_hitboxes[hi].use_swept,
                        hitbox_world_tip=active_hitboxes[hi].wtip,
                        use_blade_segment=active_hitboxes[hi].use_blade,
                        defender_forward=def_fwd,
                    )
                )
                if res[0]:
                    var ev = res[1]
                    if ev.was_parried:
                        var a_hb_opt = world.get_ptr_mut[HitboxComponent](ae)
                        if a_hb_opt:
                            a_hb_opt.value()[unsafe_offset=0].active = False
                    if not d_cs_ptr[unsafe_offset=0].is_attacking:
                        var d_hb_opt = world.get_ptr_mut[HitboxComponent](def_owner_e)
                        if d_hb_opt:
                            d_hb_opt.value()[unsafe_offset=0].active = False
                    # Apply knockback velocity to owning defender's CharacterController or RigidBody
                    var kcc_opt = world.get_ptr_mut[CharacterControllerComponent](def_owner_e)
                    if kcc_opt:
                        kcc_opt.value()[unsafe_offset=0].controller.velocity = (
                            kcc_opt.value()[unsafe_offset=0].controller.velocity + ev.knockback_vel
                        )
                    else:
                        var rb_opt = world.get_ptr_mut[RigidBodyComponent](def_owner_e)
                        if rb_opt and phys_opt:
                            var bslot = phys_opt.value()[unsafe_offset=0].find_slot_by_id_any(
                                rb_opt.value()[unsafe_offset=0].body_id
                            )
                            if bslot >= 0:
                                phys_opt.value()[unsafe_offset=0].bodies[bslot].linear_vel = (
                                    phys_opt.value()[unsafe_offset=0].bodies[bslot].linear_vel + ev.knockback_vel
                                )
                    # Spatial modal foley impact
                    if audio_opt:
                        _ = audio_opt.value()[unsafe_offset=0].trigger_foley_impact(
                            FOLEY_MAT_STEEL,
                            max(Float32(1.0), ev.final_damage * Float32(0.12)),
                            max(Float32(2.0), ev.knockback_vel.length()),
                            Float32(1.5),
                            ev.hit_point,
                            True,
                        )
                    if bus_opt:
                        ref bus = bus_opt.value()[unsafe_offset=0]
                        bus.record_damage_event(ev)
                        bus.total_hits_resolved += 1
                        if ev.caused_stagger:
                            bus.total_staggers += 1
                        if ev.caused_kill:
                            bus.total_kills += 1

        _ = world.for_each1[HurtboxComponent](_resolve_hurtbox)

    # 3. Tick live DialogueRunnerComponents, advance QuestLogComponents & drain item deltas
    var cat_opt = resources.get_ptr[GameplayCatalogResource]()

    # 3a. Live DialogueRunnerComponent ticking (resolving QuestLog/Inventory on `interlocutor_entity`
    #     when set, or falling back to the runner entity itself when `interlocutor_entity == 0`, `#095`)
    if cat_opt:
        var cat_ptr = cat_opt.value()

        ref cat_ptr_ref = cat_ptr[unsafe_offset=0]
        def _tick_dialogue(
            de: Entity,
            dr_ptr: Pointer[DialogueRunnerComponent, MutAnyOrigin],
        ) {ref}:
            var bus_opt = resources.get_ptr_mut[GameplayEventBus]()
            ref cat = cat_ptr_ref
            ref dr = dr_ptr[unsafe_offset=0]
            var gidx = cat.find_dialogue(dr.graph_id)
            if gidx < 0:
                return
            var target_e = _resolve_dialogue_interlocutor(
                world, de, dr.interlocutor_entity
            )
            if not world.is_alive(target_e):
                return
            var ql_opt = world.get_ptr_mut[QuestLogComponent](target_e)
            if not ql_opt:
                return
            ref ql = ql_opt.value()[unsafe_offset=0]
            if dr.pending_start_node == DIALOGUE_START_AT_ENTRY:
                var start_nid = cat.dialogues[gidx].resolved_entry_node_id()
                if dr.runner.start(cat.dialogues[gidx], start_nid, ql, cat.quests):
                    if bus_opt:
                        bus_opt.value()[unsafe_offset=0].total_dialogue_steps += 1
                dr.pending_start_node = -1
            elif dr.pending_start_node >= 0:
                if dr.runner.start(cat.dialogues[gidx], dr.pending_start_node, ql, cat.quests):
                    if bus_opt:
                        bus_opt.value()[unsafe_offset=0].total_dialogue_steps += 1
                dr.pending_start_node = -1
            if dr.pending_choice_idx >= 0 and dr.runner.active:
                var inv_opt = world.get_ptr[InventoryComponent](target_e)
                if select_dialogue_choice_with_inventory(
                    dr.runner,
                    cat.dialogues[gidx],
                    dr.pending_choice_idx,
                    ql,
                    inv_opt,
                    cat.quests,
                ):
                    dr.choices_executed += 1
                    if bus_opt:
                        bus_opt.value()[unsafe_offset=0].total_dialogue_steps += 1
                dr.pending_choice_idx = -1

        _ = world.for_each1[DialogueRunnerComponent](_tick_dialogue)

    # 3b. Advance all QuestLogComponents against registered QuestDefs via for_each1
    if cat_opt and len(cat_opt.value()[unsafe_offset=0].quests) > 0:
        var cat_ptr_q = cat_opt.value()

        ref cat_ptr_q_ref = cat_ptr_q[unsafe_offset=0]
        def _advance_quests_cb(
            qe: Entity, ql_ptr: Pointer[QuestLogComponent, MutAnyOrigin]
        ) {ref}:
            var bus_opt = resources.get_ptr_mut[GameplayEventBus]()
            _ = qe
            var done = ql_ptr[unsafe_offset=0].advance_quests(cat_ptr_q_ref.quests)
            if bus_opt and len(done) > 0:
                bus_opt.value()[unsafe_offset=0].total_quests_completed += len(done)

        _ = world.for_each1[QuestLogComponent](_advance_quests_cb)

    # 3c. Drain QuestLogComponent.pending_item_deltas into sibling InventoryComponent via for_each2
    if cat_opt:
        var cat_ptr_i = cat_opt.value()

        ref cat_ptr_i_ref = cat_ptr_i[unsafe_offset=0]
        def _drain_item_deltas_cb(
            qe: Entity,
            ql_ptr: Pointer[QuestLogComponent, MutAnyOrigin],
            inv_ptr: Pointer[InventoryComponent, MutAnyOrigin],
        ) {ref}:
            var bus_opt = resources.get_ptr_mut[GameplayEventBus]()
            _ = qe
            ref ql = ql_ptr[unsafe_offset=0]
            ref inv = inv_ptr[unsafe_offset=0]
            if len(ql.pending_item_deltas) == 0:
                return
            ref catalog = cat_ptr_i_ref.items
            for di in range(len(ql.pending_item_deltas)):
                var pd = ql.pending_item_deltas[di]
                if pd.delta_qty > 0:
                    _ = inv.add_item(catalog, pd.item_id, pd.delta_qty)
                elif pd.delta_qty < 0:
                    _ = inv.remove_item(pd.item_id, -pd.delta_qty)
                if bus_opt:
                    bus_opt.value()[unsafe_offset=0].total_item_deltas_applied += 1
            ql.pending_item_deltas.clear()

        _ = world.for_each2[QuestLogComponent, InventoryComponent](_drain_item_deltas_cb)

    if bus_opt:
        bus_opt.value()[unsafe_offset=0].fixed_ticks_stepped += 1


def flush_destruction_side_effects(mut world: World, mut resources: Resources):
    """Uploads newly detached Voronoi shard meshes into `ScalableRenderer`, attaches visible
    `MeshRendererComponent`s to shard entities, hides intact parent render meshes, fires spatial
    shatter foley into `AudioServer`, and invalidates overlapping `NavMesh` bounds."""
    var dq_opt = resources.get_ptr_mut[DestructionQueueResource]()
    if not dq_opt:
        return
    ref dq = dq_opt.value()[unsafe_offset=0]

    # 1. Upload visible shard meshes & attach MeshRendererComponent (and hide shattered parent mesh)
    if len(dq.pending_render_shards) > 0:
        var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
        var default_mat_id = 0
        if rend_opt:
            ref rend = rend_opt.value()[unsafe_offset=0]
            if len(rend.cpu_mesh_materials) == 0:
                default_mat_id = rend.register_material(
                    MaterialAsset(base_color=Vec3(0.56, 0.54, 0.50), roughness=0.78, metallic=0.0)
                )
        for i in range(len(dq.pending_render_shards)):
            ref rec = dq.pending_render_shards[i]
            var parent_e = Entity.from_bits(rec.parent_entity_bits)
            if world.is_alive(parent_e):
                var pmr_opt = world.get_ptr_mut[MeshRendererComponent](parent_e)
                if pmr_opt:
                    pmr_opt.value()[unsafe_offset=0].visible = False
            var shard_e = Entity.from_bits(rec.shard_entity_bits)
            if not world.is_alive(shard_e):
                continue
            var mat_id = rec.material_id if rec.material_id >= 0 else default_mat_id
            var mesh_id = 0
            if rend_opt and rec.mesh.vertex_count() > 0:
                mesh_id = rend_opt.value()[unsafe_offset=0].register_mesh(
                    rec.mesh, mat_id, build_lods=False
                )
            _ = world.insert[MeshRendererComponent](
                shard_e, MeshRendererComponent(mesh_id, mat_id, cast_shadows=True, visible=True)
            )
            dq.total_render_shards_uploaded += 1
        dq.pending_render_shards.clear()

    # 2. Fire spatial shatter foley impacts into AudioServer
    if len(dq.pending_foley_triggers) > 0:
        var audio_opt = resources.get_ptr[AudioServer]()
        if audio_opt:
            ref srv = audio_opt.value()[unsafe_offset=0]
            for i in range(len(dq.pending_foley_triggers)):
                var t = dq.pending_foley_triggers[i]
                _ = srv.trigger_foley_impact(
                    t.material_id,
                    t.impulse,
                    t.speed,
                    t.mass_kg,
                    t.position,
                    True,
                    Float32(0.0),
                    -1,
                    UInt64(t.shard_id + 1),
                )
        dq.pending_foley_triggers.clear()

    # 3. Apply NavMesh dirty-bounds invalidations (remove parent obstacles, feed StreamingNavTileCache,
    #    bump navmesh epoch, and clear consumed dirty bounds so epoch never leaks per frame)
    if len(dq.nav_dirty_bounds) > 0:
        var nav_opt = resources.get_ptr_mut[NavPluginStateResource]()
        var cache_opt = resources.get_ptr_mut[StreamingNavTileCache]()
        if cache_opt and cache_opt.value()[unsafe_offset=0].tile_count() > 0:
            if nav_opt:
                ref nav = nav_opt.value()[unsafe_offset=0]
                for i in range(len(dq.nav_dirty_bounds)):
                    var ev = dq.nav_dirty_bounds[i]
                    var obs_opt = nav.entity_to_obstacle.get(ev.parent_entity_bits)
                    if obs_opt:
                        nav.navmesh.remove_obstacle(obs_opt.value())
                        _ = nav.entity_to_obstacle.pop(ev.parent_entity_bits, -1)
                        try:
                            _ = nav.entity_obstacle_cache.pop(ev.parent_entity_bits)
                        except:
                            pass
            _ = cache_opt.value()[unsafe_offset=0].consume_destruction_queue(dq)
            if nav_opt and cache_opt.value()[unsafe_offset=0].dirty_tile_count() > 0:
                var pw_opt = resources.get_ptr[PhysicsWorld]()
                if pw_opt:
                    var rebuilt = cache_opt.value()[unsafe_offset=0].step_rebuild_sync(
                        pw_opt.value()[unsafe_offset=0], nav_opt.value()[unsafe_offset=0].navmesh
                    )
                    if rebuilt > 0:
                        ref nav = nav_opt.value()[unsafe_offset=0]
                        nav.last_poly_count = nav.navmesh.poly_count()
                        if nav.last_poly_count > 0:
                            nav.baked = True
        elif nav_opt:
            ref nav = nav_opt.value()[unsafe_offset=0]
            if nav.baked or nav.navmesh.poly_count() > 0 or len(nav.entity_to_obstacle) > 0:
                for i in range(len(dq.nav_dirty_bounds)):
                    var ev = dq.nav_dirty_bounds[i]
                    var obs_opt = nav.entity_to_obstacle.get(ev.parent_entity_bits)
                    if obs_opt:
                        nav.navmesh.remove_obstacle(obs_opt.value())
                        _ = nav.entity_to_obstacle.pop(ev.parent_entity_bits, -1)
                        try:
                            _ = nav.entity_obstacle_cache.pop(ev.parent_entity_bits)
                        except:
                            pass
                    nav.navmesh.epoch += 1
                    dq.total_nav_invalidations += 1
                dq.nav_dirty_bounds.clear()


def _sys_destruction_bridge(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    flush_destruction_side_effects(world_ptr[unsafe_offset=0], res_ptr[unsafe_offset=0])


def _has_gameplay_system(app: EngineApp, stage: Int, name: StaticString) -> Bool:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


struct GameplayPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers Action-RPG gameplay components, resources, combat/quest systems, and destruction bridge."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        register_gameplay_components(app.world)
        if not app.resources.has[GameplayEventBus]():
            app.insert_resource[GameplayEventBus](GameplayEventBus())
        if not app.resources.has[GameplayCatalogResource]():
            app.insert_resource[GameplayCatalogResource](GameplayCatalogResource())

        var b_cs = app.world.bit_for[CombatStateComponent]()
        var b_hb = app.world.bit_for[HitboxComponent]()
        var b_ht = app.world.bit_for[HurtboxComponent]()
        var b_ql = app.world.bit_for[QuestLogComponent]()
        var b_iv = app.world.bit_for[InventoryComponent]()
        var b_dr = app.world.bit_for[DialogueRunnerComponent]()
        var all_g = b_cs.union(b_hb).union(b_ht).union(b_ql).union(b_iv).union(b_dr)

        if not _has_gameplay_system(app, STAGE_FIXED_UPDATE, "flint.gameplay.fixed"):
            _ = app.add_system(
                STAGE_FIXED_UPDATE,
                "flint.gameplay.fixed",
                _sys_gameplay_fixed,
                reads=all_g,
                writes=all_g,
                exclusive=True,
            )
        if not _has_gameplay_system(app, STAGE_POST_UPDATE, "flint.gameplay.destruction_bridge"):
            _ = app.add_system(
                STAGE_POST_UPDATE,
                "flint.gameplay.destruction_bridge",
                _sys_destruction_bridge,
                exclusive=True,
            )
