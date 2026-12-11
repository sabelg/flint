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
from flint.ecs.world import Entity, ParallelCommands, World, comp_hash64
from flint.gameplay.combat import (
    CombatStateComponent,
    DamageEvent,
    HitboxComponent,
    HurtboxComponent,
    evaluate_combat_hit,
    step_combat_tick,
)
from flint.gameplay.dialogue_quest import (
    DialogueGraph,
    DialogueRunnerComponent,
    QuestDef,
    QuestLogComponent,
)
from flint.gameplay.inventory_save import (
    InventoryComponent,
    ItemCatalog,
    SaveSlotManager,
    register_gameplay_codecs,
)
from flint.narrative.kit import (
    NarrativeResource,
    compile_dialogue_to_gameplay,
    compile_quest_to_gameplay,
    sync_narrative_to_quest_log,
    sync_quest_log_to_narrative,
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
    SerializableComponent,
)


def _gameplay_bin_write[C: SerializableComponent](comp_addr: Int, writer_addr: Int):
    ref comp = Pointer[C, ImmutAnyOrigin](unsafe_from_address=comp_addr)[unsafe_offset=0]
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
        __get_address_as_uninit_lvalue(dst._mlir_value) = val^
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
    _ = world.register_component[DialogueRunnerComponent]()


struct GameplayEventBus(Resource, Movable):
    """Stores recent `DamageEvent`s and gameplay telemetry counters across frames."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.gameplay.GameplayEventBus")

    var damage_events: List[DamageEvent]
    var total_hits_resolved: Int
    var total_kills: Int
    var total_staggers: Int
    var total_item_deltas_applied: Int
    var total_quests_completed: Int
    var total_dialogue_steps: Int
    var fixed_ticks_stepped: Int

    def __init__(out self):
        self.damage_events = List[DamageEvent]()
        self.total_hits_resolved = 0
        self.total_kills = 0
        self.total_staggers = 0
        self.total_item_deltas_applied = 0
        self.total_quests_completed = 0
        self.total_dialogue_steps = 0
        self.fixed_ticks_stepped = 0


struct GameplayCatalogResource(Resource, Movable):
    """Shared item catalog, quest registry, dialogue graphs, and save-slot manager for live ECS gameplay."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.gameplay.GameplayCatalogResource")

    var items: ItemCatalog
    var quests: List[QuestDef]
    var dialogues: List[DialogueGraph]
    var saves: SaveSlotManager

    def __init__(out self, save_dir: String = ""):
        self.items = ItemCatalog()
        self.quests = List[QuestDef]()
        self.dialogues = List[DialogueGraph]()
        self.saves = SaveSlotManager(save_dir)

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

    def import_from_narrative(mut self, nar: NarrativeResource):
        """Compiles all `.fldlg` dialogues and `.flquest` quests from `NarrativeResource` into live gameplay assets."""
        for i in range(len(nar.dialogues)):
            var compiled = compile_dialogue_to_gameplay(nar.dialogues[i])
            self.add_dialogue(compiled[0].copy())
        for i in range(len(nar.quests.quests)):
            var cq = compile_quest_to_gameplay(nar.quests.quests[i])
            var exists = False
            for j in range(len(self.quests)):
                if self.quests[j].quest_id == cq.quest_id:
                    exists = True
                    break
            if not exists:
                self.quests.append(cq^)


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


def _sys_gameplay_fixed(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Fixed-tick combat step, hitbox vs hurtbox resolution, knockback, audio foley, and quest/inventory sync."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var fix_opt = resources.get_ptr[FixedTime]()
    if fix_opt and fix_opt.value()[unsafe_offset=0].dt > Float32(1.0e-6):
        dt = fix_opt.value()[unsafe_offset=0].dt

    var bus_opt = resources.get_ptr_mut[GameplayEventBus]()
    var audio_opt = resources.get_ptr[AudioServer]()
    var phys_opt = resources.get_ptr_mut[PhysicsWorld]()

    # 1. Step all CombatStateComponents
    var c_mask = world.bit_for[CombatStateComponent]()
    var c_entities = world.query_entities(c_mask)
    for i in range(len(c_entities)):
        var cs_opt = world.get_ptr_mut[CombatStateComponent](c_entities[i])
        if cs_opt:
            step_combat_tick(cs_opt.value()[unsafe_offset=0], dt)

    # 2. Resolve active HitboxComponents against HurtboxComponents
    var hb_mask = world.bit_for[HitboxComponent]()
    var hurt_mask = world.bit_for[HurtboxComponent]().union(c_mask)
    var hb_entities = world.query_entities(hb_mask)
    var hurt_entities = world.query_entities(hurt_mask)

    for hi in range(len(hb_entities)):
        var ae = hb_entities[hi]
        var hb_opt = world.get_ptr_mut[HitboxComponent](ae)
        if not hb_opt:
            continue
        # Sync hitbox active window automatically when attacker has CombatStateComponent attacking
        var a_cs_opt = world.get_ptr_mut[CombatStateComponent](ae)
        if a_cs_opt and a_cs_opt.value()[unsafe_offset=0].is_attacking:
            var atick = a_cs_opt.value()[unsafe_offset=0].attack_tick
            hb_opt.value()[unsafe_offset=0].active = hb_opt.value()[unsafe_offset=0].is_window_active(atick)
        if not hb_opt.value()[unsafe_offset=0].active:
            continue

        var hb_copy = hb_opt.value()[unsafe_offset=0].copy()
        var hb_wpos = _world_point_for_entity(world, ae, hb_copy.local_offset)
        var attacker_id = Int(ae.to_bits() & UInt64(0x7FFFFFFF))

        for di in range(len(hurt_entities)):
            var de = hurt_entities[di]
            if de == ae:
                continue
            var hurt_opt = world.get_ptr[HurtboxComponent](de)
            var d_cs_opt = world.get_ptr_mut[CombatStateComponent](de)
            if not hurt_opt or not d_cs_opt:
                continue
            var hurt_copy = hurt_opt.value()[unsafe_offset=0].copy()
            var hurt_wpos = _world_point_for_entity(world, de, hurt_copy.local_offset)
            var defender_id = Int(de.to_bits() & UInt64(0x7FFFFFFF))

            var dummy_attacker = CombatStateComponent()
            var has_att_state = Bool(a_cs_opt)
            var res = (
                evaluate_combat_hit(
                    hb_copy,
                    hb_wpos,
                    a_cs_opt.value()[unsafe_offset=0],
                    hurt_copy,
                    hurt_wpos,
                    d_cs_opt.value()[unsafe_offset=0],
                    attacker_id,
                    defender_id,
                )
                if has_att_state
                else evaluate_combat_hit(
                    hb_copy,
                    hb_wpos,
                    dummy_attacker,
                    hurt_copy,
                    hurt_wpos,
                    d_cs_opt.value()[unsafe_offset=0],
                    attacker_id,
                    defender_id,
                )
            )
            if res[0]:
                var ev = res[1]
                # Apply knockback velocity to defender's CharacterController or RigidBody
                var kcc_opt = world.get_ptr_mut[CharacterControllerComponent](de)
                if kcc_opt:
                    kcc_opt.value()[unsafe_offset=0].controller.velocity = (
                        kcc_opt.value()[unsafe_offset=0].controller.velocity + ev.knockback_vel
                    )
                else:
                    var rb_opt = world.get_ptr_mut[RigidBodyComponent](de)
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
                    bus.damage_events.append(ev)
                    bus.total_hits_resolved += 1
                    if ev.caused_stagger:
                        bus.total_staggers += 1
                    if ev.caused_kill:
                        bus.total_kills += 1

    # 3. Tick live DialogueRunnerComponents, advance QuestLogComponents, sync NarrativeResource & drain item deltas
    var cat_opt = resources.get_ptr[GameplayCatalogResource]()
    var nar_opt = resources.get_ptr_mut[NarrativeResource]()

    # 3a. Live DialogueRunnerComponent ticking (start queued graph or execute queued choice)
    if cat_opt:
        ref cat = cat_opt.value()[unsafe_offset=0]
        var dlg_mask = world.bit_for[DialogueRunnerComponent]().union(world.bit_for[QuestLogComponent]())
        var dlg_entities = world.query_entities(dlg_mask)
        for di in range(len(dlg_entities)):
            var de = dlg_entities[di]
            var dr_opt = world.get_ptr_mut[DialogueRunnerComponent](de)
            var ql_opt = world.get_ptr_mut[QuestLogComponent](de)
            if not dr_opt or not ql_opt:
                continue
            ref dr = dr_opt.value()[unsafe_offset=0]
            ref ql = ql_opt.value()[unsafe_offset=0]
            var gidx = cat.find_dialogue(dr.graph_id)
            if gidx < 0:
                continue
            if dr.pending_start_node >= 0:
                if dr.runner.start(cat.dialogues[gidx], dr.pending_start_node, ql):
                    if bus_opt:
                        bus_opt.value()[unsafe_offset=0].total_dialogue_steps += 1
                dr.pending_start_node = -1
            if dr.pending_choice_idx >= 0 and dr.runner.active:
                var hid = dr.held_item_id
                var hcnt = dr.held_item_count
                var inv_opt = world.get_ptr[InventoryComponent](de)
                if inv_opt and hid >= 0:
                    hcnt = inv_opt.value()[unsafe_offset=0].count_item(hid)
                if dr.runner.select_choice(
                    cat.dialogues[gidx], dr.pending_choice_idx, ql, hid, hcnt
                ):
                    dr.choices_executed += 1
                    if bus_opt:
                        bus_opt.value()[unsafe_offset=0].total_dialogue_steps += 1
                dr.pending_choice_idx = -1

    # 3b. Advance all QuestLogComponents against registered QuestDefs & bridge NarrativeResource
    var ql_only_mask = world.bit_for[QuestLogComponent]()
    var ql_entities = world.query_entities(ql_only_mask)
    for qi in range(len(ql_entities)):
        var qe = ql_entities[qi]
        var ql_opt = world.get_ptr_mut[QuestLogComponent](qe)
        if not ql_opt:
            continue
        ref ql = ql_opt.value()[unsafe_offset=0]
        if nar_opt:
            sync_narrative_to_quest_log(nar_opt.value()[unsafe_offset=0], ql)
        if cat_opt and len(cat_opt.value()[unsafe_offset=0].quests) > 0:
            var done = ql.advance_quests(cat_opt.value()[unsafe_offset=0].quests)
            if bus_opt and len(done) > 0:
                bus_opt.value()[unsafe_offset=0].total_quests_completed += len(done)
        if nar_opt:
            sync_quest_log_to_narrative(ql, nar_opt.value()[unsafe_offset=0])

    # 3c. Drain QuestLogComponent.pending_item_deltas into sibling InventoryComponent
    var q_mask = world.bit_for[QuestLogComponent]().union(world.bit_for[InventoryComponent]())
    var q_entities = world.query_entities(q_mask)
    if cat_opt and len(q_entities) > 0:
        ref catalog = cat_opt.value()[unsafe_offset=0].items
        for qi in range(len(q_entities)):
            var qe = q_entities[qi]
            var ql_opt = world.get_ptr_mut[QuestLogComponent](qe)
            var inv_opt = world.get_ptr_mut[InventoryComponent](qe)
            if not ql_opt or not inv_opt:
                continue
            ref ql = ql_opt.value()[unsafe_offset=0]
            ref inv = inv_opt.value()[unsafe_offset=0]
            if len(ql.pending_item_deltas) == 0:
                continue
            for di in range(len(ql.pending_item_deltas)):
                var pd = ql.pending_item_deltas[di]
                if pd.delta_qty > 0:
                    _ = inv.add_item(catalog, pd.item_id, pd.delta_qty)
                elif pd.delta_qty < 0:
                    _ = inv.remove_item(pd.item_id, -pd.delta_qty)
                if bus_opt:
                    bus_opt.value()[unsafe_offset=0].total_item_deltas_applied += 1
            ql.pending_item_deltas.clear()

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
        var all_g = b_cs.union(b_hb).union(b_ht).union(b_ql).union(b_iv)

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
