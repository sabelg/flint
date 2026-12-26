"""Flint v5 ECS VFX Plugin, Character Socket Anchoring & Runtime Playback (`flint.vfx.plugin`).

Provides:
  - `VfxBankResource`: `Resource` wrapping `VfxAssetBank` for semantic `bank:<class>` resolution.
  - `VfxScreenStateResource`: per-frame aggregated `VfxScreenFrame` (`camera_shake`, `camera_punch`,
    `hit_stop_sec`, `time_scale`, `flash`, `vignette`, `chromatic`, `radial_blur`, `shockwave`).
  - `VfxPlayerComponent`: ECS `Component` playing an executable `.flvfx` `EffectTree` on an entity.
  - `VfxPlugin`: registers components/resources and schedules parallel-safe `flint.vfx.update` in
    `STAGE_UPDATE` (`exclusive=False`) plus `flint.vfx.extract` in `STAGE_LAST` (ordered before
    `flint.render.extract_and_draw`), resolving character body anchors (`head`, `chest`, `hand_l`,
    `hand_r`, `feet`, `root`, `orbit_body`) against `SkeletonComponent` + `AnimAssetCache` (with
    calibrated humanoid fallbacks) and submitting compiled `AaaParticleEmitter`s,
    `AaaClusterLight`s, and `GpuDecalVolume`s via `RenderPluginStateResource` (when `RenderPlugin`
    is present, surviving `RenderWorld.clear_frame()`) or directly to `RenderWorld` otherwise.
"""
from std.collections import List
from std.math import isfinite, max, min

from flint.anim.plugin import AnimAssetCache, SkeletonComponent
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FrameTime,
    Resource,
    Resources,
    STAGE_LAST,
    STAGE_UPDATE,
)
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.ecs.world import Component, Entity, ParallelCommands, STORAGE_TABLE, World, comp_hash64
from flint.platform.os import file_stamp, read_bytes
from flint.render.aaa_clustered_lights import AaaClusterLight
from flint.render.aaa_gpu_particles import (
    AAA_MAX_PARTICLE_EMITTERS,
    AaaParticleEmitter,
    GpuMeshParticleInstance,
    GpuRibbonStripDesc,
    GpuSubEmitterRing,
)
from flint.render.aaa_post_tsr import VfxPostFxParams
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.material_graph import GpuDecalVolume
from flint.render.plugin import RenderPluginStateResource
from flint.render.render_world import RenderWorld
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform
from flint.vfx.asset_bank import VfxAssetBank
from flint.vfx.effect_tree import (
    EffectTree,
    VFX_ANCHOR_CHEST,
    VFX_ANCHOR_FEET,
    VFX_ANCHOR_HAND_L,
    VFX_ANCHOR_HAND_R,
    VFX_ANCHOR_HEAD,
    VFX_ANCHOR_NONE,
    VFX_ANCHOR_ORBIT_BODY,
    VFX_ANCHOR_ROOT,
    validate_effect_tree,
)
from flint.vfx.executor import VfxScreenFrame, execute_effect_tree


struct VfxBankResource(Resource, Movable):
    """Shared semantic asset bank resource (`bank:<class>{attr:val}` -> GPU particle/decal slots)."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.vfx.VfxBankResource")
    var bank: VfxAssetBank

    def __init__(out self):
        self.bank = VfxAssetBank()

    def __init__(out self, var bank: VfxAssetBank):
        self.bank = bank^


struct VfxScreenStateResource(Resource, Copyable, Movable):
    """Per-frame aggregated screen-layer & game-feel impulses emitted by active `VfxPlayerComponent`s."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.vfx.VfxScreenStateResource")
    var frame: VfxScreenFrame
    var active_players: Int
    var total_frames_evaluated: Int
    var last_degradation_count: Int

    def __init__(out self):
        self.frame = VfxScreenFrame()
        self.active_players = 0
        self.total_frames_evaluated = 0
        self.last_degradation_count = 0

    def __init__(out self, *, copy: Self):
        self.frame = copy.frame
        self.active_players = copy.active_players
        self.total_frames_evaluated = copy.total_frames_evaluated
        self.last_degradation_count = copy.last_degradation_count


struct VfxRenderQueueResource(Resource, Movable):
    """Per-frame staged VFX render packets populated in `STAGE_UPDATE` and extracted in `STAGE_LAST`."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.vfx.VfxRenderQueueResource")
    var emitters: List[AaaParticleEmitter]
    var lights: List[AaaClusterLight]
    var decals: List[GpuDecalVolume]
    var ribbon_strips: List[GpuRibbonStripDesc]
    var mesh_instances: List[GpuMeshParticleInstance]
    var sub_emitter_ring: GpuSubEmitterRing

    def __init__(out self):
        self.emitters = List[AaaParticleEmitter]()
        self.lights = List[AaaClusterLight]()
        self.decals = List[GpuDecalVolume]()
        self.ribbon_strips = List[GpuRibbonStripDesc]()
        self.mesh_instances = List[GpuMeshParticleInstance]()
        self.sub_emitter_ring = GpuSubEmitterRing()

    def clear(mut self):
        self.emitters.clear()
        self.lights.clear()
        self.decals.clear()
        self.ribbon_strips.clear()
        self.mesh_instances.clear()
        self.sub_emitter_ring = GpuSubEmitterRing()


struct VfxPlayerComponent(Component, Copyable, Movable):
    """ECS component driving an executable `.flvfx` `EffectTree` attached to an entity."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.vfx.VfxPlayerComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var tree: EffectTree
    var playhead_sec: Float32
    var speed: Float32
    var playing: Bool
    var finished: Bool
    var last_emitters: Int
    var last_lights: Int
    var last_decals: Int
    var last_degradations: Int
    var source_path: String
    var source_mtime_ns: Int
    var source_size: Int
    var reload_count: Int

    def __init__(
        out self,
        var tree: EffectTree = EffectTree(),
        playing: Bool = True,
        speed: Float32 = Float32(1.0),
        source_path: String = "",
        source_mtime_ns: Int = 0,
        source_size: Int = 0,
    ):
        self.tree = tree^
        self.playhead_sec = Float32(0.0)
        self.speed = speed
        self.playing = playing
        self.finished = False
        self.last_emitters = 0
        self.last_lights = 0
        self.last_decals = 0
        self.last_degradations = 0
        self.source_path = source_path
        self.source_mtime_ns = source_mtime_ns
        self.source_size = source_size
        self.reload_count = 0

    def __init__(out self, *, copy: Self):
        self.tree = copy.tree.copy()
        self.playhead_sec = copy.playhead_sec
        self.speed = copy.speed
        self.playing = copy.playing
        self.finished = copy.finished
        self.last_emitters = copy.last_emitters
        self.last_lights = copy.last_lights
        self.last_decals = copy.last_decals
        self.last_degradations = copy.last_degradations
        self.source_path = copy.source_path
        self.source_mtime_ns = copy.source_mtime_ns
        self.source_size = copy.source_size
        self.reload_count = copy.reload_count

    @staticmethod
    def from_file(path: String, playing: Bool = True, speed: Float32 = Float32(1.0)) raises -> Self:
        """Loads an executable `.flvfx` `EffectTree` from disk and tracks `(size, mtime_ns)` for live hot-reload."""
        var raw = read_bytes(path)
        if len(raw) == 0:
            raise Error("VfxPlayerComponent.from_file: empty or unreadable file: " + path)
        var text = String(unsafe_from_utf8=raw)
        var parsed = EffectTree.from_json(text)
        var st = file_stamp(path)
        return Self(
            parsed^,
            playing=playing,
            speed=speed,
            source_path=path,
            source_mtime_ns=st[1],
            source_size=st[0],
        )

    def restart(mut self):
        self.playhead_sec = Float32(0.0)
        self.playing = True
        self.finished = False


def apply_vfx_screen_fx_to_post(frame: VfxScreenFrame, mut post: VfxPostFxParams):
    """Maps live `VfxScreenFrame` impulses (`camera_shake`, `camera_punch`, `flash`, `vignette`,
    `chromatic`, `radial_blur`, `shockwave`) into `VfxPostFxParams` consumed by display post-processing."""
    post.camera_shake = max(Float32(0.0), frame.camera_shake) if isfinite(frame.camera_shake) else Float32(0.0)
    post.camera_punch = max(Float32(0.0), frame.camera_punch) if isfinite(frame.camera_punch) else Float32(0.0)
    post.flash = max(Float32(0.0), frame.flash) if isfinite(frame.flash) else Float32(0.0)
    post.vignette = max(Float32(0.0), min(Float32(1.0), frame.vignette)) if isfinite(frame.vignette) else Float32(0.0)
    post.chromatic = max(Float32(0.0), min(Float32(1.0), frame.chromatic)) if isfinite(frame.chromatic) else Float32(0.0)
    post.radial_blur = max(Float32(0.0), min(Float32(1.0), frame.radial_blur)) if isfinite(frame.radial_blur) else Float32(0.0)
    post.shockwave = max(Float32(0.0), min(Float32(1.0), frame.shockwave)) if isfinite(frame.shockwave) else Float32(0.0)


def apply_vfx_screen_fx_to_post(screen_state: VfxScreenStateResource, mut renderer: FlintAaaVulkanRenderer):
    """Couples live `VfxScreenStateResource` directly into `FlintAaaVulkanRenderer`'s post-process uniforms."""
    var post = renderer.vfx_post_fx
    apply_vfx_screen_fx_to_post(screen_state.frame, post)
    renderer.apply_vfx_post_fx(post)


def reload_modified_vfx_effects(mut world: World) -> Int:
    """Polls `file_stamp()` (`size`, `mtime_ns`) on all file-backed `VfxPlayerComponent`s and hot-reloads
    modified `.flvfx` EffectTrees atomically when valid. Returns the count of reloaded effects."""
    var reloaded = 0
    var mask = world.bit_for[VfxPlayerComponent]()
    var ents = world.query_entities(mask)
    for i in range(len(ents)):
        var vp_opt = world.get_ptr_mut[VfxPlayerComponent](ents[i])
        if not vp_opt:
            continue
        ref vp = vp_opt.value()[unsafe_offset=0]
        if vp.source_path.byte_length() == 0:
            continue
        var st = file_stamp(vp.source_path)
        var sz = st[0]
        var mtime_ns = st[1]
        if sz <= 0:
            continue
        if mtime_ns == vp.source_mtime_ns and sz == vp.source_size:
            continue
        var raw = read_bytes(vp.source_path)
        if len(raw) == 0:
            continue
        try:
            var text = String(unsafe_from_utf8=raw)
            var parsed = EffectTree.from_json(text)
            var vr = validate_effect_tree(parsed)
            if vr.valid:
                vp.tree = parsed^
                vp.source_mtime_ns = mtime_ns
                vp.source_size = sz
                vp.reload_count += 1
                if vp.tree.duration_sec > Float32(0.0) and vp.playhead_sec > vp.tree.duration_sec:
                    vp.playhead_sec = Float32(0.0)
                reloaded += 1
        except:
            pass
    return reloaded


def _ascii_lower(s: String) -> String:
    var out = List[UInt8]()
    var b = s.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c >= 65 and c <= 90:
            out.append(c + 32)
        else:
            out.append(c)
    return String(unsafe_from_utf8=out)


def _contains_substr(haystack: String, needle: String) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    var hn = len(hb)
    var nn = len(nb)
    if nn == 0:
        return True
    if nn > hn:
        return False
    for i in range(hn - nn + 1):
        var ok = True
        for j in range(nn):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def _match_anchor_bone_name(anchor: Int, low_name: String) -> Bool:
    if anchor == VFX_ANCHOR_HEAD:
        return _contains_substr(low_name, "head")
    if anchor == VFX_ANCHOR_CHEST:
        return _contains_substr(low_name, "chest") or _contains_substr(low_name, "spine2") or _contains_substr(low_name, "upperchest")
    if anchor == VFX_ANCHOR_HAND_L:
        return (
            _contains_substr(low_name, "hand_l")
            or _contains_substr(low_name, "lefthand")
            or _contains_substr(low_name, "left_hand")
            or _contains_substr(low_name, "hand.l")
        )
    if anchor == VFX_ANCHOR_HAND_R:
        return (
            _contains_substr(low_name, "hand_r")
            or _contains_substr(low_name, "righthand")
            or _contains_substr(low_name, "right_hand")
            or _contains_substr(low_name, "hand.r")
        )
    if anchor == VFX_ANCHOR_FEET:
        return _contains_substr(low_name, "foot") or _contains_substr(low_name, "toe")
    if anchor == VFX_ANCHOR_ROOT:
        return _contains_substr(low_name, "hips") or _contains_substr(low_name, "root")
    return False


def _default_humanoid_anchor_offset(anchor: Int) -> Vec3:
    if anchor == VFX_ANCHOR_FEET:
        return Vec3(0.0, 0.05, 0.0)
    if anchor == VFX_ANCHOR_CHEST:
        return Vec3(0.0, 1.25, 0.0)
    if anchor == VFX_ANCHOR_HEAD:
        return Vec3(0.0, 1.68, 0.0)
    if anchor == VFX_ANCHOR_HAND_L:
        return Vec3(-0.45, 1.05, 0.25)
    if anchor == VFX_ANCHOR_HAND_R:
        return Vec3(0.45, 1.05, 0.25)
    if anchor == VFX_ANCHOR_ORBIT_BODY:
        return Vec3(0.0, 1.0, 0.0)
    return Vec3(0.0, 0.0, 0.0)


def _resolve_anchor_local_offset(
    anchor: Int,
    world: World,
    resources: Resources,
    e: Entity,
) -> Vec3:
    if anchor == VFX_ANCHOR_NONE or anchor == VFX_ANCHOR_ROOT:
        return Vec3()
    var sk_opt = world.get_ptr[SkeletonComponent](e)
    var cache_opt = resources.get_ptr[AnimAssetCache]()
    if sk_opt and cache_opt:
        ref sk = sk_opt.value()[unsafe_offset=0]
        ref cache = cache_opt.value()[unsafe_offset=0]
        var mi = cache.find_model(sk.model_id)
        if mi >= 0:
            ref mdl = cache.models[mi]
            var n = min(len(mdl.nodes), len(sk.skeleton.world_matrices))
            for ni in range(n):
                var low = _ascii_lower(mdl.nodes[ni].name)
                if _match_anchor_bone_name(anchor, low):
                    ref m = sk.skeleton.world_matrices[ni]
                    return Vec3(m.values[12], m.values[13], m.values[14])
    return _default_humanoid_anchor_offset(anchor)


def _entity_world_pose(world: World, e: Entity) -> Tuple[Vec3, Quat]:
    var gt = world.get_ptr[GlobalTransform](e)
    if gt:
        return (gt.value()[unsafe_offset=0].translation, gt.value()[unsafe_offset=0].rotation)
    var lt = world.get_ptr[LocalTransform](e)
    if lt:
        return (lt.value()[unsafe_offset=0].translation, lt.value()[unsafe_offset=0].rotation)
    return (Vec3(), Quat.identity())


def _tree_has_anchors(tree: EffectTree) -> Bool:
    for i in range(len(tree.elements)):
        if tree.elements[i].anchor != VFX_ANCHOR_NONE:
            return True
    return False


def _sys_vfx_update(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        var d = ft_opt.value()[unsafe_offset=0].delta_seconds
        if isfinite(d) and d >= Float32(0.0):
            dt = d

    var bank_opt = resources.get_ptr[VfxBankResource]()
    var fallback_bank = VfxAssetBank()

    var scr_opt = resources.get_ptr_mut[VfxScreenStateResource]()
    if scr_opt:
        ref st = scr_opt.value()[unsafe_offset=0]
        st.frame = VfxScreenFrame()
        st.active_players = 0
        st.last_degradation_count = 0

    var q_opt = resources.get_ptr_mut[VfxRenderQueueResource]()
    if q_opt:
        q_opt.value()[unsafe_offset=0].clear()

    var mask = world.bit_for[VfxPlayerComponent]()
    var ents = world.query_entities(mask)
    for i in range(len(ents)):
        var e = ents[i]
        var vp_opt = world.get_ptr_mut[VfxPlayerComponent](e)
        if not vp_opt:
            continue
        ref vp = vp_opt.value()[unsafe_offset=0]
        if not vp.playing:
            continue

        var pose = _entity_world_pose(world, e)
        var pos = pose[0]
        var rot = pose[1]

        var eval_tree: EffectTree
        if _tree_has_anchors(vp.tree):
            eval_tree = vp.tree.copy()
            var inv_scale = Float32(1.0) / max(Float32(0.01), eval_tree.scale_m)
            for ei in range(len(eval_tree.elements)):
                var anch = eval_tree.elements[ei].anchor
                if anch != VFX_ANCHOR_NONE:
                    var a_off = _resolve_anchor_local_offset(anch, world, resources, e)
                    eval_tree.elements[ei].offset = eval_tree.elements[ei].offset + a_off * inv_scale
        else:
            eval_tree = vp.tree.copy()

        var compiled = execute_effect_tree(
            eval_tree,
            vp.playhead_sec,
            pos,
            rot,
            bank_opt.value()[unsafe_offset=0].bank,
        ) if bank_opt else execute_effect_tree(
            eval_tree,
            vp.playhead_sec,
            pos,
            rot,
            fallback_bank,
        )

        vp.last_emitters = compiled.report.emitters_emitted
        vp.last_lights = compiled.report.lights_emitted
        vp.last_decals = compiled.report.decals_emitted
        vp.last_degradations = len(compiled.report.degradations)

        if scr_opt:
            ref st = scr_opt.value()[unsafe_offset=0]
            st.frame.combine(compiled.screen)
            st.active_players += 1
            st.total_frames_evaluated += 1
            st.last_degradation_count += vp.last_degradations

        if q_opt:
            ref q = q_opt.value()[unsafe_offset=0]
            for ei in range(len(compiled.emitters)):
                if len(q.emitters) < AAA_MAX_PARTICLE_EMITTERS:
                    q.emitters.append(compiled.emitters[ei].copy())
            for li in range(len(compiled.lights)):
                q.lights.append(compiled.lights[li].copy())
            for di in range(len(compiled.decals)):
                q.decals.append(compiled.decals[di].copy())
            for ri in range(len(compiled.ribbon_strips)):
                q.ribbon_strips.append(compiled.ribbon_strips[ri].copy())
            for mi in range(len(compiled.mesh_instances)):
                q.mesh_instances.append(compiled.mesh_instances[mi].copy())
            for si in range(len(compiled.sub_emitter_ring.items)):
                q.sub_emitter_ring.push(compiled.sub_emitter_ring.items[si])

        # Advance playhead
        var next_t = vp.playhead_sec + dt * max(Float32(0.0), vp.speed)
        if vp.tree.loop and vp.tree.duration_sec > Float32(1.0e-5):
            while next_t >= vp.tree.duration_sec:
                next_t -= vp.tree.duration_sec
            vp.playhead_sec = next_t
        elif next_t > vp.tree.duration_sec:
            vp.playhead_sec = vp.tree.duration_sec
            vp.playing = False
            vp.finished = True
        else:
            vp.playhead_sec = next_t


def _sys_vfx_extract(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """STAGE_LAST VFX render extraction: feeds `RenderPluginStateResource` (surviving
    `RenderWorld.clear_frame()` in `flint.render.extract_and_draw`) or populates a standalone
    `RenderWorld` directly when `RenderPlugin` is not installed."""
    ref resources = res_ptr[unsafe_offset=0]
    var q_opt = resources.get_ptr[VfxRenderQueueResource]()
    if not q_opt:
        return
    ref q = q_opt.value()[unsafe_offset=0]
    var scr_opt = resources.get_ptr[VfxScreenStateResource]()

    var rps_opt = resources.get_ptr_mut[RenderPluginStateResource]()
    if rps_opt:
        ref rps = rps_opt.value()[unsafe_offset=0]
        for ei in range(len(q.emitters)):
            if len(rps.extra_particle_emitters) < AAA_MAX_PARTICLE_EMITTERS:
                rps.extra_particle_emitters.append(q.emitters[ei].copy())
        for li in range(len(q.lights)):
            rps.extra_lights.append(q.lights[li].copy())
        for di in range(len(q.decals)):
            rps.extra_decals.append(q.decals[di].copy())
        for ri in range(len(q.ribbon_strips)):
            rps.extra_ribbon_strips.append(q.ribbon_strips[ri].copy())
        for mi in range(len(q.mesh_instances)):
            rps.extra_mesh_particles.append(q.mesh_instances[mi].copy())
        for si in range(len(q.sub_emitter_ring.items)):
            rps.extra_sub_emitter_ring.push(q.sub_emitter_ring.items[si])
        if scr_opt:
            apply_vfx_screen_fx_to_post(scr_opt.value()[unsafe_offset=0].frame, rps.extra_vfx_post_fx)
        return

    var rw_opt = resources.get_ptr_mut[RenderWorld]()
    if rw_opt:
        ref rw = rw_opt.value()[unsafe_offset=0]
        for ei in range(len(q.emitters)):
            if len(rw.particle_emitters) < AAA_MAX_PARTICLE_EMITTERS:
                rw.particle_emitters.append(q.emitters[ei].copy())
        for li in range(len(q.lights)):
            rw.cluster_lights.append(q.lights[li].copy())
        for di in range(len(q.decals)):
            rw.decals.append(q.decals[di].copy())
        for ri in range(len(q.ribbon_strips)):
            rw.ribbon_strips.append(q.ribbon_strips[ri].copy())
        for mi in range(len(q.mesh_instances)):
            rw.mesh_particles.append(q.mesh_instances[mi].copy())
        for si in range(len(q.sub_emitter_ring.items)):
            rw.sub_emitter_ring.push(q.sub_emitter_ring.items[si])
        if scr_opt:
            apply_vfx_screen_fx_to_post(scr_opt.value()[unsafe_offset=0].frame, rw.vfx_post_fx)


def _has_vfx_system(app: EngineApp, stage: Int, name: StaticString) -> Bool:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


def register_vfx_components(mut world: World):
    _ = world.register_component[VfxPlayerComponent]()


struct VfxPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers `VfxPlayerComponent`, `VfxBankResource`, `VfxScreenStateResource`, `VfxRenderQueueResource`,
    `flint.vfx.update` (`STAGE_UPDATE`), and `flint.vfx.extract` (`STAGE_LAST`)."""

    def __init__(out self):
        pass

    @staticmethod
    def reload_modified_effects(mut world: World) -> Int:
        """Hot-reloads any file-backed `.flvfx` `VfxPlayerComponent` whose on-disk mtime/size changed."""
        return reload_modified_vfx_effects(world)

    def build(self, mut app: EngineApp):
        register_vfx_components(app.world)
        if not app.resources.has[VfxBankResource]():
            app.insert_resource[VfxBankResource](VfxBankResource())
        if not app.resources.has[VfxScreenStateResource]():
            app.insert_resource[VfxScreenStateResource](VfxScreenStateResource())
        if not app.resources.has[VfxRenderQueueResource]():
            app.insert_resource[VfxRenderQueueResource](VfxRenderQueueResource())

        var b_vfx = app.world.bit_for[VfxPlayerComponent]()
        var b_gt = app.world.bit_for[GlobalTransform]()
        var b_lt = app.world.bit_for[LocalTransform]()
        var b_sk = app.world.bit_for[SkeletonComponent]()

        if not _has_vfx_system(app, STAGE_UPDATE, "flint.vfx.update"):
            var r_reads = List[UInt64]()
            r_reads.append(FrameTime.RESOURCE_ID)
            r_reads.append(VfxBankResource.RESOURCE_ID)
            r_reads.append(AnimAssetCache.RESOURCE_ID)
            var r_writes = List[UInt64]()
            r_writes.append(VfxScreenStateResource.RESOURCE_ID)
            r_writes.append(VfxRenderQueueResource.RESOURCE_ID)
            _ = app.add_system(
                STAGE_UPDATE,
                "flint.vfx.update",
                _sys_vfx_update,
                reads=b_gt.union(b_lt).union(b_sk),
                writes=b_vfx,
                exclusive=False,
                res_reads=r_reads,
                res_writes=r_writes,
            )

        if not _has_vfx_system(app, STAGE_LAST, "flint.vfx.extract"):
            var ex_reads = List[UInt64]()
            ex_reads.append(VfxRenderQueueResource.RESOURCE_ID)
            ex_reads.append(VfxScreenStateResource.RESOURCE_ID)
            var ex_writes = List[UInt64]()
            ex_writes.append(RenderPluginStateResource.RESOURCE_ID)
            ex_writes.append(RenderWorld.RESOURCE_ID)
            _ = app.add_system_before_name(
                STAGE_LAST,
                "flint.vfx.extract",
                "flint.render.extract_and_draw",
                _sys_vfx_extract,
                exclusive=False,
                res_reads=ex_reads,
                res_writes=ex_writes,
            )
