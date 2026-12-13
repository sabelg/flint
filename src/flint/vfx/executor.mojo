"""Deterministic Flint VFX Executor, Degradation Report `rho`, & VFX-Bench Checklist (`flint.vfx.executor`).

Compiles any closed-vocabulary `.flvfx` `EffectTree` at time `t` into native Flint Engine v5 outputs:
  - `AaaParticleEmitter`s (64K GPU compute particle pipeline)
  - `AaaClusterLight`s (dynamic clustered point lights for `light_source` / `illuminates` elements)
  - `GpuDecalVolume`s (ground scorch / rune / impact OBB decals for `carrier=decal`)
  - `VfxScreenFrame` (camera shake, camera punch, hit-stop, slow-mo, flash, vignette, chromatic,
    radial blur, shockwave post-FX)
  - `VfxDegradationReport` (`rho`): explicitly records every realized count and every unsupported or
    clamped field so silent failures never go unnoticed.
  - `evaluate_vfx_checklist`: VFX-Bench-style atomic per-prompt checklist verifier.
"""
from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin

from flint.core.math import Quat, Vec3
from flint.render.aaa_clustered_lights import AAA_LIGHT_POINT, AaaClusterLight
from flint.render.aaa_gpu_particles import (
    AAA_MAX_PARTICLE_EMITTERS,
    AaaParticleEmitter,
    GpuMeshParticleInstance,
    GpuRibbonStripDesc,
    GpuSubEmitterRing,
    GpuSubEmitterTrigger,
    PARTICLE_FLAG_ADDITIVE,
    PARTICLE_FLAG_DEPTH_SORTED,
    PARTICLE_FLAG_FLIPBOOK,
    PARTICLE_FLAG_LIT,
    PARTICLE_FLAG_STRETCH,
    PARTICLE_FLAG_SUB_EMITTER,
    VFX_FLIPBOOK_SLOT_NONE,
    VFX_GPU_CARRIER_MESH,
    VFX_GPU_CARRIER_SPRITE,
    VFX_GPU_CARRIER_STRIP,
)
from flint.render.material_graph import GpuDecalVolume
from flint.vfx.asset_bank import VfxAssetBank
from flint.vfx.effect_tree import (
    EffectTree,
    VFX_BLEND_ADDITIVE,
    VFX_BLEND_ALPHA,
    VFX_CARRIER_DECAL,
    VFX_CARRIER_LIGHT,
    VFX_CARRIER_MESH,
    VFX_CARRIER_SCREEN,
    VFX_CARRIER_STRIP,
    VFX_CARRIER_VOLUME,
    VFX_KIND_PARTICLE_STRIP,
    VFX_KIND_SCREEN,
    VFX_RATE_BURST,
    VFX_RATE_EVENT_DRIVEN,
    VFX_RATE_PERIODIC_BURST,
    VFX_REL_EMITS,
    VFX_REL_ILLUMINATES,
    VFX_REL_SPAWNS,
    VFX_REL_TRIGGERS,
    VFX_ROLE_LIGHT_SOURCE,
    VFX_SPAWN_ARC_CIRCLE,
    VFX_SPAWN_CONE,
    VFX_SPAWN_RING_STACK,
    VFX_SPAWN_TORUS,
    validate_effect_tree,
)


struct VfxDegradationEntry(Copyable, Movable):
    var element_id: String
    var field: String
    var reason: String

    def __init__(out self, element_id: String = "", field: String = "", reason: String = ""):
        self.element_id = element_id
        self.field = field
        self.reason = reason

    def __init__(out self, *, copy: Self):
        self.element_id = copy.element_id
        self.field = copy.field
        self.reason = copy.reason


struct VfxDegradationReport(Copyable, Movable):
    """Explicit executor report `rho` detailing realized elements and any degraded/clamped fields."""
    var executable: Bool
    var active_elements: Int
    var emitters_emitted: Int
    var strips_emitted: Int
    var meshes_emitted: Int
    var sub_emitters_emitted: Int
    var lights_emitted: Int
    var decals_emitted: Int
    var screen_effects_applied: Int
    var degradations: List[VfxDegradationEntry]

    def __init__(out self):
        self.executable = True
        self.active_elements = 0
        self.emitters_emitted = 0
        self.strips_emitted = 0
        self.meshes_emitted = 0
        self.sub_emitters_emitted = 0
        self.lights_emitted = 0
        self.decals_emitted = 0
        self.screen_effects_applied = 0
        self.degradations = List[VfxDegradationEntry]()

    def __init__(out self, *, copy: Self):
        self.executable = copy.executable
        self.active_elements = copy.active_elements
        self.emitters_emitted = copy.emitters_emitted
        self.strips_emitted = copy.strips_emitted
        self.meshes_emitted = copy.meshes_emitted
        self.sub_emitters_emitted = copy.sub_emitters_emitted
        self.lights_emitted = copy.lights_emitted
        self.decals_emitted = copy.decals_emitted
        self.screen_effects_applied = copy.screen_effects_applied
        self.degradations = copy.degradations.copy()

    def record_degradation(mut self, element_id: String, field: String, reason: String):
        self.degradations.append(VfxDegradationEntry(element_id, field, reason))


struct VfxScreenFrame(Copyable, ImplicitlyCopyable, Movable):
    """Screen-layer post-FX & game-feel impulses produced by an EffectTree on a frame."""
    var camera_shake: Float32
    var camera_punch: Float32
    var hit_stop_sec: Float32
    var time_scale: Float32
    var flash: Float32
    var vignette: Float32
    var chromatic: Float32
    var radial_blur: Float32
    var shockwave: Float32

    def __init__(out self):
        self.camera_shake = Float32(0.0)
        self.camera_punch = Float32(0.0)
        self.hit_stop_sec = Float32(0.0)
        self.time_scale = Float32(1.0)
        self.flash = Float32(0.0)
        self.vignette = Float32(0.0)
        self.chromatic = Float32(0.0)
        self.radial_blur = Float32(0.0)
        self.shockwave = Float32(0.0)

    def combine(mut self, other: Self):
        self.camera_shake = max(self.camera_shake, other.camera_shake)
        self.camera_punch = max(self.camera_punch, other.camera_punch)
        self.hit_stop_sec = max(self.hit_stop_sec, other.hit_stop_sec)
        self.time_scale = min(self.time_scale, other.time_scale)
        self.flash = max(self.flash, other.flash)
        self.vignette = max(self.vignette, other.vignette)
        self.chromatic = max(self.chromatic, other.chromatic)
        self.radial_blur = max(self.radial_blur, other.radial_blur)
        self.shockwave = max(self.shockwave, other.shockwave)

    def has_any_impulse(self) -> Bool:
        return (
            self.camera_shake > Float32(1e-4)
            or self.camera_punch > Float32(1e-4)
            or self.hit_stop_sec > Float32(1e-4)
            or self.time_scale < Float32(0.999)
            or self.flash > Float32(1e-4)
            or self.vignette > Float32(1e-4)
            or self.chromatic > Float32(1e-4)
            or self.radial_blur > Float32(1e-4)
            or self.shockwave > Float32(1e-4)
        )


struct VfxCompiledFrame(Copyable, Movable):
    var emitters: List[AaaParticleEmitter]
    var ribbon_strips: List[GpuRibbonStripDesc]
    var mesh_instances: List[GpuMeshParticleInstance]
    var sub_emitter_ring: GpuSubEmitterRing
    var lights: List[AaaClusterLight]
    var decals: List[GpuDecalVolume]
    var screen: VfxScreenFrame
    var report: VfxDegradationReport

    def __init__(out self):
        self.emitters = List[AaaParticleEmitter]()
        self.ribbon_strips = List[GpuRibbonStripDesc]()
        self.mesh_instances = List[GpuMeshParticleInstance]()
        self.sub_emitter_ring = GpuSubEmitterRing()
        self.lights = List[AaaClusterLight]()
        self.decals = List[GpuDecalVolume]()
        self.screen = VfxScreenFrame()
        self.report = VfxDegradationReport()

    def __init__(out self, *, copy: Self):
        self.emitters = copy.emitters.copy()
        self.ribbon_strips = copy.ribbon_strips.copy()
        self.mesh_instances = copy.mesh_instances.copy()
        self.sub_emitter_ring = copy.sub_emitter_ring.copy()
        self.lights = copy.lights.copy()
        self.decals = copy.decals.copy()
        self.screen = copy.screen
        self.report = copy.report.copy()


def _has_tech(list_s: List[String], target: String) -> Bool:
    for i in range(len(list_s)):
        if list_s[i] == target:
            return True
    return False


def execute_effect_tree(
    tree: EffectTree,
    time_sec: Float32,
    world_origin: Vec3 = Vec3(),
    world_rot: Quat = Quat.identity(),
    bank: VfxAssetBank = VfxAssetBank(),
) -> VfxCompiledFrame:
    """Deterministically compiles `tree` at `time_sec` into Flint GPU emitters, lights, decals,
    screen-layer impulses, and explicit degradation report `rho`."""
    var frame = VfxCompiledFrame()
    var val = validate_effect_tree(tree)
    if not val.valid:
        frame.report.executable = False
        for i in range(len(val.errors)):
            frame.report.record_degradation("root", "schema", val.errors[i])
        return frame^

    var t = time_sec
    if tree.loop and tree.duration_sec > Float32(1.0e-5):
        var cycles = Int(t / tree.duration_sec)
        t = t - Float32(cycles) * tree.duration_sec
        if t < Float32(0.0):
            t += tree.duration_sec

    var n_el = len(tree.elements)
    var env_weights = List[Float32](length=n_el, fill=Float32(0.0))
    for i in range(n_el):
        env_weights[i] = tree.elements[i].envelope.evaluate(t)

    # Apply `triggers` relations: if src triggers dst, dst inherits activation gate when event-driven
    for ri in range(len(tree.relations)):
        ref r = tree.relations[ri]
        if r.rel_type == VFX_REL_TRIGGERS:
            var si = tree.find_element(r.src_id)
            var di = tree.find_element(r.dst_id)
            if si >= 0 and di >= 0 and tree.elements[di].spawn_rate_mode == VFX_RATE_EVENT_DRIVEN:
                env_weights[di] = max(env_weights[di], env_weights[si])

    var q = world_rot.normalized()
    var sc = tree.scale_m

    for i in range(n_el):
        ref el = tree.elements[i]
        var w = env_weights[i]
        if w <= Float32(1.0e-4):
            continue
        frame.report.active_elements += 1

        # Compute element world origin with optional orbit motion
        var local_off = el.offset * sc
        if el.orbit_speed != Float32(0.0) or _has_tech(el.motion_techniques, "orbit"):
            var ang = t * (el.orbit_speed if abs(el.orbit_speed) > Float32(1.0e-4) else Float32(4.5))
            var rad = max(Float32(0.1), el.spawn_radius * sc)
            local_off = local_off + Vec3(cos(ang) * rad, Float32(0.0), sin(ang) * rad)
        var pos = world_origin + q.rotate(local_off)

        # 1. Screen-layer & game-feel impulses (`kind=screen` or `carrier=screen` or camera/hit_stop motions)
        var did_screen = False
        var si = max(Float32(0.0), el.screen_intensity) * w
        if _has_tech(el.motion_techniques, "camera_shake"):
            frame.screen.camera_shake = max(frame.screen.camera_shake, si)
            did_screen = True
        if _has_tech(el.motion_techniques, "camera_punch"):
            frame.screen.camera_punch = max(frame.screen.camera_punch, si)
            did_screen = True
        if _has_tech(el.motion_techniques, "hit_stop"):
            frame.screen.hit_stop_sec = max(frame.screen.hit_stop_sec, min(Float32(0.15), Float32(0.06) * si))
            did_screen = True
        if _has_tech(el.motion_techniques, "slow_mo"):
            frame.screen.time_scale = min(frame.screen.time_scale, max(Float32(0.15), Float32(1.0) - Float32(0.65) * si))
            did_screen = True
        if el.kind == VFX_KIND_SCREEN or el.carrier == VFX_CARRIER_SCREEN:
            if _has_tech(el.appearance_techniques, "flash"):
                frame.screen.flash = max(frame.screen.flash, si)
                did_screen = True
            if _has_tech(el.appearance_techniques, "vignette"):
                frame.screen.vignette = max(frame.screen.vignette, si)
                did_screen = True
            if _has_tech(el.appearance_techniques, "chromatic"):
                frame.screen.chromatic = max(frame.screen.chromatic, si)
                did_screen = True
            if _has_tech(el.appearance_techniques, "radial_blur"):
                frame.screen.radial_blur = max(frame.screen.radial_blur, si)
                did_screen = True
            if _has_tech(el.appearance_techniques, "shockwave"):
                frame.screen.shockwave = max(frame.screen.shockwave, si)
                did_screen = True
            if not did_screen:
                frame.screen.flash = max(frame.screen.flash, si * Float32(0.5))
                did_screen = True
        if did_screen:
            frame.report.screen_effects_applied += 1
        if el.kind == VFX_KIND_SCREEN or el.carrier == VFX_CARRIER_SCREEN:
            continue

        # 2. Dynamic Light carrier (`carrier=light` or `role=light_source`)
        if el.carrier == VFX_CARRIER_LIGHT or el.role == VFX_ROLE_LIGHT_SOURCE:
            var lgt = AaaClusterLight()
            lgt.position = pos
            lgt.radius = max(Float32(0.25), el.light_radius * sc)
            var rad_scale = max(Float32(0.1), el.emissive_boost) * w
            lgt.radiance = el.color_start * rad_scale
            lgt.kind = AAA_LIGHT_POINT
            frame.lights.append(lgt^)
            frame.report.lights_emitted += 1
            if el.carrier == VFX_CARRIER_LIGHT:
                continue

        # 3. Ground/Surface Decal carrier (`carrier=decal`)
        if el.carrier == VFX_CARRIER_DECAL:
            var resolved_d = bank.resolve(el.asset_ref)
            if not resolved_d.found:
                frame.report.record_degradation(el.id, "asset_ref", "unknown bank class '" + resolved_d.asset_class + "', using default")
            var r_m = max(Float32(0.2), el.spawn_radius * sc)
            var dec = GpuDecalVolume(
                center=pos,
                half_extents=Vec3(r_m, Float32(0.5) * sc, r_m),
                rotation=q,
                albedo_slot=resolved_d.decal_slot,
            )
            dec.tint_rgb = el.color_start
            dec.opacity = max(Float32(0.0), min(Float32(1.0), el.alpha_start * w))
            frame.decals.append(dec^)
            frame.report.decals_emitted += 1
            continue

        # 4. Multi-carrier GPU VFX lowering (`STRIP` -> ribbon strips, `MESH` -> instanced meshes,
        #    `BILLBOARD` -> tile-sorted flipbook sprite emitters, `VOLUME` -> logged degradation proxy)
        if el.carrier == VFX_CARRIER_VOLUME:
            frame.report.record_degradation(
                el.id, "carrier", "approximated volume carrier via GPU particle proxy"
            )
        var resolved = bank.resolve(el.asset_ref)
        if not resolved.found:
            frame.report.record_degradation(el.id, "asset_ref", "unknown bank class '" + resolved.asset_class + "', fallback glow_point")

        var vel = q.rotate(el.velocity * sc)
        var eff_count = max(1, Int(Float32(el.spawn_count) * w + Float32(0.5)))
        if el.spawn_rate_mode == VFX_RATE_BURST and t > el.envelope.t_start + max(Float32(0.05), el.envelope.d_appear):
            eff_count = max(1, eff_count // 4)
        elif el.spawn_rate_mode == VFX_RATE_PERIODIC_BURST:
            var pulse = abs(sin(t * Float32(6.28318)))
            eff_count = max(1, Int(Float32(eff_count) * (Float32(0.25) + Float32(0.75) * pulse)))

        # 4a. True connected ribbon strip carrier (`VFX_CARRIER_STRIP` / `VFX_KIND_PARTICLE_STRIP`)
        # Flint v10: Rendered directly via indirect `vk.draw_indirect` ribbon graphics pipeline — no duplicate sprite emitter!
        var is_strip = el.kind == VFX_KIND_PARTICLE_STRIP or el.carrier == VFX_CARRIER_STRIP
        if is_strip:
            var strip = GpuRibbonStripDesc(
                element_id=el.id,
                origin=pos,
                velocity=vel,
                width_start=max(Float32(0.01), el.size_start * resolved.size_scale * sc),
                width_end=max(Float32(0.005), el.size_end * resolved.size_scale * sc),
                segment_count=max(4, min(64, eff_count)),
                color_start=el.color_start * max(Float32(0.25), el.emissive_boost),
                color_end=el.color_end * max(Float32(0.25), el.emissive_boost * Float32(0.5)),
                alpha=max(Float32(0.0), min(Float32(1.0), el.alpha_start * w)),
                flipbook_tex_slot=UInt32(resolved.decal_slot) if resolved.decal_slot != 0xFFFF else VFX_FLIPBOOK_SLOT_NONE,
                flipbook_cols=UInt32(4),
                flipbook_rows=UInt32(1),
                additive=(el.blend == VFX_BLEND_ADDITIVE),
            )
            frame.ribbon_strips.append(strip^)
            frame.report.strips_emitted += 1
            continue

        # 4b. True instanced GPU mesh particle carrier (`VFX_CARRIER_MESH`) — indirect `vk.draw_indexed_indirect`, no duplicate sprite!
        if el.carrier == VFX_CARRIER_MESH:
            var m_inst = GpuMeshParticleInstance(
                element_id=el.id,
                origin=pos,
                velocity=vel,
                scale_start=max(Float32(0.01), el.size_start * resolved.size_scale * sc),
                scale_end=max(Float32(0.005), el.size_end * resolved.size_scale * sc),
                instance_count=eff_count,
                mesh_asset_class=resolved.asset_class,
                spawn_topology=UInt32(max(0, el.spawn_topology)),
                color=el.color_start,
                emissive_boost=el.emissive_boost,
                lifetime=el.lifetime,
            )
            frame.mesh_instances.append(m_inst^)
            frame.report.meshes_emitted += 1
            continue

        var flags = resolved.particle_flags | PARTICLE_FLAG_DEPTH_SORTED
        if el.blend == VFX_BLEND_ADDITIVE:
            flags |= PARTICLE_FLAG_ADDITIVE
        elif el.blend == VFX_BLEND_ALPHA:
            flags = flags & ~PARTICLE_FLAG_ADDITIVE
        if el.lit:
            flags |= PARTICLE_FLAG_LIT
        if is_strip:
            flags |= PARTICLE_FLAG_STRETCH
        if _has_tech(el.appearance_techniques, "flipbook") or _has_tech(el.appearance_techniques, "uv_scroll"):
            flags |= PARTICLE_FLAG_FLIPBOOK

        var has_sub_rel = False
        for ri in range(len(tree.relations)):
            ref rel = tree.relations[ri]
            if rel.src_id == el.id and (rel.rel_type == VFX_REL_EMITS or rel.rel_type == VFX_REL_SPAWNS):
                has_sub_rel = True
                break
        if has_sub_rel:
            flags |= PARTICLE_FLAG_SUB_EMITTER

        var spread = el.velocity_spread * sc
        if _has_tech(el.motion_techniques, "turbulence"):
            spread += max(Float32(0.5), el.turbulence_strength * sc)
        if _has_tech(el.motion_techniques, "gather_scatter"):
            spread += Float32(2.0) * sc
        if el.spawn_topology == VFX_SPAWN_RING_STACK or el.spawn_topology == VFX_SPAWN_TORUS or el.spawn_topology == VFX_SPAWN_ARC_CIRCLE:
            spread = max(spread, Float32(1.2) * sc)
        elif el.spawn_topology == VFX_SPAWN_CONE:
            vel = vel * Float32(1.25)

        if len(frame.emitters) >= AAA_MAX_PARTICLE_EMITTERS:
            frame.report.record_degradation(el.id, "emitters", "clamped at 64 GPU particle emitter cap")
            continue

        var gpu_carrier = VFX_GPU_CARRIER_MESH if el.carrier == VFX_CARRIER_MESH else (
            VFX_GPU_CARRIER_STRIP if is_strip else VFX_GPU_CARRIER_SPRITE
        )
        var fb_cols = UInt32(4) if (flags & PARTICLE_FLAG_FLIPBOOK) != 0 else UInt32(1)
        var fb_rows = UInt32(4) if (flags & PARTICLE_FLAG_FLIPBOOK) != 0 else UInt32(1)
        var em = AaaParticleEmitter(
            origin=pos,
            velocity=vel,
            color=el.color_start * max(Float32(0.25), el.emissive_boost),
            size=max(Float32(0.005), el.size_start * resolved.size_scale * sc),
            lifetime=el.lifetime,
            spawn_count=eff_count,
            archetype=resolved.particle_archetype,
            spawn_radius=max(Float32(0.01), el.spawn_radius * sc),
            velocity_spread=spread,
            gravity_scale=el.gravity_scale,
            drag=max(Float32(0.0), el.drag),
            end_color=el.color_end * max(Float32(0.25), el.emissive_boost * Float32(0.5)),
            end_size=max(Float32(0.002), el.size_end * resolved.size_scale * sc),
            alpha=max(Float32(0.0), min(Float32(1.0), el.alpha_start * w)),
            end_alpha=max(Float32(0.0), min(Float32(1.0), el.alpha_end * w)),
            flags=flags,
            carrier_kind=gpu_carrier,
            spawn_topology=UInt32(max(0, el.spawn_topology)),
            flipbook_tex_slot=UInt32(resolved.decal_slot) if resolved.decal_slot != 0xFFFF else VFX_FLIPBOOK_SLOT_NONE,
            flipbook_cols=fb_cols,
            flipbook_rows=fb_rows,
            strip_width=max(Float32(0.01), el.size_start * resolved.size_scale * sc),
        )
        frame.emitters.append(em^)
        frame.report.emitters_emitted += 1

    # 5. Realize `VFX_REL_EMITS` / `VFX_REL_SPAWNS` into GPU sub-emitter ring triggers
    for ri in range(len(tree.relations)):
        ref r = tree.relations[ri]
        if r.rel_type == VFX_REL_EMITS or r.rel_type == VFX_REL_SPAWNS:
            var si = tree.find_element(r.src_id)
            var di = tree.find_element(r.dst_id)
            if si >= 0 and di >= 0 and env_weights[si] > Float32(0.05):
                ref src_el = tree.elements[si]
                ref dst_el = tree.elements[di]
                var s_pos = world_origin + q.rotate(src_el.offset * sc)
                var s_vel = q.rotate(dst_el.velocity * sc)
                frame.sub_emitter_ring.push(
                    GpuSubEmitterTrigger(
                        src_el.id,
                        dst_el.id,
                        r.rel_type,
                        s_pos,
                        s_vel,
                        max(1, dst_el.spawn_count),
                        env_weights[si],
                    )
                )
                frame.report.sub_emitters_emitted += 1
        elif r.rel_type == VFX_REL_ILLUMINATES and frame.report.lights_emitted == 0:
            var si = tree.find_element(r.src_id)
            if si >= 0 and env_weights[si] > Float32(0.05):
                ref src_el = tree.elements[si]
                var lgt = AaaClusterLight()
                lgt.position = world_origin + q.rotate(src_el.offset * sc)
                lgt.radius = max(Float32(2.0), src_el.light_radius * sc)
                lgt.radiance = src_el.color_start * (src_el.emissive_boost * env_weights[si])
                lgt.kind = AAA_LIGHT_POINT
                frame.lights.append(lgt^)
                frame.report.lights_emitted += 1

    return frame^


# ---------------------------------------------------------------------------
# VFX-Bench-Style Atomic Checklist Verifier (Section 4.2)
# ---------------------------------------------------------------------------

struct VfxBenchResult(Copyable, Movable):
    var executable: Bool
    var checklist_passed: Int
    var checklist_total: Int
    var score: Float32
    var total_degradations: Int
    var peak_emitters: Int
    var peak_strips: Int
    var peak_meshes: Int
    var peak_lights: Int
    var peak_decals: Int
    var has_screen_impulse: Bool
    var failed_items: List[String]

    def __init__(out self):
        self.executable = False
        self.checklist_passed = 0
        self.checklist_total = 0
        self.score = Float32(0.0)
        self.total_degradations = 0
        self.peak_emitters = 0
        self.peak_strips = 0
        self.peak_meshes = 0
        self.peak_lights = 0
        self.peak_decals = 0
        self.has_screen_impulse = False
        self.failed_items = List[String]()

    def __init__(out self, *, copy: Self):
        self.executable = copy.executable
        self.checklist_passed = copy.checklist_passed
        self.checklist_total = copy.checklist_total
        self.score = copy.score
        self.total_degradations = copy.total_degradations
        self.peak_emitters = copy.peak_emitters
        self.peak_strips = copy.peak_strips
        self.peak_meshes = copy.peak_meshes
        self.peak_lights = copy.peak_lights
        self.peak_decals = copy.peak_decals
        self.has_screen_impulse = copy.has_screen_impulse
        self.failed_items = copy.failed_items.copy()


def evaluate_vfx_checklist(
    tree: EffectTree,
    bank: VfxAssetBank = VfxAssetBank(),
    require_light: Bool = False,
    require_decal: Bool = False,
    require_screen_impulse: Bool = False,
    min_elements: Int = 1,
    sample_steps: Int = 12,
) -> VfxBenchResult:
    """Samples `tree` across its full timeline `[0, duration_sec]` and grades atomic VFX-Bench criteria."""
    var res = VfxBenchResult()
    var val = validate_effect_tree(tree)
    res.executable = val.valid
    if not val.valid:
        res.checklist_total = 1
        res.failed_items.append("schema_invalid")
        return res^

    var steps = max(4, sample_steps)
    var saw_appear = False
    var saw_peak = False
    var saw_end_fade = False
    for s in range(steps + 1):
        var frac = Float32(s) / Float32(steps)
        var t = frac * tree.duration_sec
        var fr = execute_effect_tree(tree, t, Vec3(), Quat.identity(), bank)
        if not fr.report.executable:
            res.executable = False
        res.total_degradations += len(fr.report.degradations)
        res.peak_emitters = max(res.peak_emitters, fr.report.emitters_emitted)
        res.peak_strips = max(res.peak_strips, fr.report.strips_emitted)
        res.peak_meshes = max(res.peak_meshes, fr.report.meshes_emitted)
        res.peak_lights = max(res.peak_lights, fr.report.lights_emitted)
        res.peak_decals = max(res.peak_decals, fr.report.decals_emitted)
        if fr.screen.has_any_impulse():
            res.has_screen_impulse = True
        if frac <= Float32(0.35) and fr.report.active_elements > 0:
            saw_appear = True
        if fr.report.active_elements >= min_elements:
            saw_peak = True
        if s == steps and (tree.loop or fr.report.active_elements == 0):
            saw_end_fade = True

    def _check(mut r: VfxBenchResult, name: String, ok: Bool):
        r.checklist_total += 1
        if ok:
            r.checklist_passed += 1
        else:
            r.failed_items.append(name)

    _check(res, "executable", res.executable)
    _check(
        res,
        "has_visible_output",
        res.peak_emitters > 0
        or res.peak_strips > 0
        or res.peak_meshes > 0
        or res.peak_lights > 0
        or res.peak_decals > 0
        or res.has_screen_impulse,
    )
    _check(res, "phase_appear", saw_appear)
    _check(res, "phase_peak_elements", saw_peak)
    _check(res, "phase_dissipate_or_loop", saw_end_fade)
    if require_light:
        _check(res, "has_dynamic_light", res.peak_lights > 0)
    if require_decal:
        _check(res, "has_surface_decal", res.peak_decals > 0)
    if require_screen_impulse:
        _check(res, "has_screen_impulse", res.has_screen_impulse)

    res.score = Float32(res.checklist_passed) / Float32(max(1, res.checklist_total))
    return res^
