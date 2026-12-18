"""Flint Engine v5 Executable VFX Subsystem Verification Suite (`test_flint_v5_vfx.mojo`).

Verifies all 6 capabilities adapted from arXiv:2612.03822 (*3AGameFactory-VFX*):
  1. Closed-vocabulary `.flvfx` schema, 4-phase envelope `w_i(t)`, JSON round-trip & validator
  2. Semantic path-free `VfxAssetBank` & explicit degradation report `rho`
  3. Deterministic Flint executor (`AaaParticleEmitter`, `AaaClusterLight`, `GpuDecalVolume`,
     `VfxScreenFrame`, `triggers` & `illuminates` relations)
  4. All 10 built-in `.flvfx` seed presets + VFX-Bench checklist verifier + structural recombination
  5. Parallel-safe ECS `VfxPlugin` (`STAGE_UPDATE`, `exclusive=False`), character anchor resolution,
     `RenderWorld` submission & `.flvfx` cooker classification
"""
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.app.engine_app import AppConfig, EngineApp, STAGE_UPDATE
from flint.assets.cooker_v2 import _classify_asset_ext
from flint.assets.flpk_v3 import ASSET_KIND_RAW
from flint.core.math import Quat, Vec3
from flint.render.aaa_gpu_particles import (
    PARTICLE_DRIFT_SMOKE,
    PARTICLE_FLAG_ADDITIVE,
    PARTICLE_FLAG_LIT,
    PARTICLE_FLAG_STRETCH,
    PARTICLE_SPARK_STREAK,
)
from flint.render.render_world import RenderWorld
from flint.scene.transform_hierarchy import LocalTransform
from flint.vfx.asset_bank import VfxAssetBank
from flint.vfx.effect_tree import (
    EffectTree,
    VfxElement,
    VfxEnvelope,
    VfxRelation,
    VFX_CARRIER_VOLUME,
    VFX_CURVE_EASE_OUT,
    VFX_CURVE_LINEAR_UP,
    VFX_CURVE_PULSE,
    VFX_KIND_PARTICLE,
    VFX_RATE_EVENT_DRIVEN,
    VFX_REL_ILLUMINATES,
    VFX_REL_TRIGGERS,
    VFX_ROLE_EVENT_BURST,
    VFX_ROLE_MAIN_FORM,
    validate_effect_tree,
)
from flint.vfx.executor import evaluate_vfx_checklist, execute_effect_tree
from flint.vfx.plugin import (
    VfxPlayerComponent,
    VfxPlugin,
    VfxScreenStateResource,
)
from flint.vfx.recombine import (
    recombine_effect_trees,
    vfx_preset_by_name,
    vfx_preset_names,
)


def test_envelope_and_schema_roundtrip() raises:
    # 4-phase envelope w_i(t) (Eq. 2)
    var env = VfxEnvelope(
        t_start=Float32(0.5),
        d_appear=Float32(0.5),
        d_climax=Float32(0.5),
        d_sustain=Float32(0.5),
        d_dissipate=Float32(0.5),
        curve=VFX_CURVE_LINEAR_UP,
    )
    assert_true(abs(env.evaluate(Float32(0.4))) < Float32(1e-5))
    assert_true(abs(env.evaluate(Float32(0.75)) - Float32(0.5)) < Float32(1e-4))
    assert_true(abs(env.evaluate(Float32(1.25)) - Float32(1.0)) < Float32(1e-4))
    assert_true(abs(env.evaluate(Float32(2.25)) - Float32(0.5)) < Float32(1e-4))
    assert_true(abs(env.evaluate(Float32(2.6))) < Float32(1e-5))

    var pulse_env = VfxEnvelope(Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0), VFX_CURVE_PULSE)
    assert_true(pulse_env.evaluate(Float32(0.5)) > Float32(0.99))

    # JSON round-trip on a rich multi-element preset
    var orig = vfx_preset_by_name("lightning_strike")
    var js = orig.to_json()
    var parsed = EffectTree.from_json(js)
    assert_equal(parsed.name, orig.name)
    assert_equal(parsed.category, orig.category)
    assert_equal(len(parsed.elements), len(orig.elements))
    assert_equal(len(parsed.relations), len(orig.relations))
    assert_true(abs(parsed.duration_sec - orig.duration_sec) < Float32(1e-4))
    assert_equal(parsed.elements[0].id, orig.elements[0].id)
    assert_equal(parsed.elements[0].kind, orig.elements[0].kind)
    assert_equal(parsed.elements[0].carrier, orig.elements[0].carrier)

    var v_ok = validate_effect_tree(parsed)
    assert_true(v_ok.valid)
    assert_equal(len(v_ok.errors), 0)

    # Closed-vocabulary rejection checks
    var bad = parsed.copy()
    bad.elements[0].kind = 99
    bad.elements[1].anchor = -1
    bad.relations.append(VfxRelation("main_bolt", "nonexistent_node", VFX_REL_TRIGGERS))
    var v_bad = validate_effect_tree(bad)
    assert_false(v_bad.valid)
    assert_true(len(v_bad.errors) >= 3)


def test_asset_bank_and_degradation_report() raises:
    var bank = VfxAssetBank()
    var r_spark = bank.resolve("bank:spark_streak{len:long}")
    assert_true(r_spark.found)
    assert_equal(r_spark.particle_archetype, PARTICLE_SPARK_STREAK)
    assert_true((r_spark.particle_flags & PARTICLE_FLAG_STRETCH) != 0)
    assert_true((r_spark.particle_flags & PARTICLE_FLAG_ADDITIVE) != 0)

    var r_smoke = bank.resolve("bank:smoke_puff{density:thick}")
    assert_true(r_smoke.found)
    assert_equal(r_smoke.particle_archetype, PARTICLE_DRIFT_SMOKE)
    assert_true((r_smoke.particle_flags & PARTICLE_FLAG_LIT) != 0)

    # Custom class registration
    bank.register_class("custom_plasma", PARTICLE_SPARK_STREAK, PARTICLE_FLAG_ADDITIVE, UInt16(7), Float32(1.5))
    var r_cust = bank.resolve("bank:custom_plasma{v:2}")
    assert_true(r_cust.found)
    assert_equal(Int(r_cust.decal_slot), 7)

    # Explicit degradation report rho for unknown bank class + volume carrier proxy
    var tree = EffectTree("degrade_test", "test", Float32(1.5), False, Float32(1.0))
    var el = VfxElement("vol_el", VFX_KIND_PARTICLE, VFX_ROLE_MAIN_FORM)
    el.carrier = VFX_CARRIER_VOLUME
    el.asset_ref = "bank:unknown_exotic_fx{glow:9}"
    el.envelope = VfxEnvelope(Float32(0.0), Float32(0.1), Float32(0.6), Float32(0.4), Float32(0.3), VFX_CURVE_EASE_OUT)
    tree.elements.append(el^)

    var fr = execute_effect_tree(tree, Float32(0.3), Vec3(), Quat.identity(), bank)
    assert_true(fr.report.executable)
    assert_equal(fr.report.emitters_emitted, 1)
    assert_equal(len(fr.report.degradations), 2)


def test_executor_particles_lights_decals_screen_and_relations() raises:
    var bank = VfxAssetBank()
    var bolt = vfx_preset_by_name("lightning_strike")
    var fr = execute_effect_tree(bolt, Float32(0.12), Vec3(4.0, 0.0, -2.0), Quat.identity(), bank)
    assert_true(fr.report.executable)
    assert_equal(fr.report.strips_emitted, 1)
    assert_equal(fr.report.emitters_emitted, 1)
    assert_true(fr.report.lights_emitted >= 1)
    assert_true(fr.report.decals_emitted >= 1)
    assert_true(fr.report.screen_effects_applied >= 1)
    assert_true(fr.screen.camera_shake > Float32(0.0))
    assert_true(fr.screen.hit_stop_sec > Float32(0.0))
    assert_true(fr.screen.flash > Float32(0.0))
    assert_true(fr.screen.shockwave > Float32(0.0))
    assert_equal(len(fr.report.degradations), 0)

    # Verify `triggers` activates an event-driven element whose own t_start is later
    # and `illuminates` synthesizes a point light when no explicit light carrier exists
    var rel_tree = EffectTree("rel_test", "test", Float32(2.0), False, Float32(1.0))
    var src = VfxElement("src_core", VFX_KIND_PARTICLE, VFX_ROLE_MAIN_FORM)
    src.envelope = VfxEnvelope(Float32(0.0), Float32(0.1), Float32(0.8), Float32(0.5), Float32(0.4), VFX_CURVE_EASE_OUT)
    rel_tree.elements.append(src^)

    var dst = VfxElement("dst_burst", VFX_KIND_PARTICLE, VFX_ROLE_EVENT_BURST)
    dst.spawn_rate_mode = VFX_RATE_EVENT_DRIVEN
    dst.envelope = VfxEnvelope(Float32(1.5), Float32(0.1), Float32(0.2), Float32(0.1), Float32(0.1), VFX_CURVE_EASE_OUT)
    rel_tree.elements.append(dst^)

    rel_tree.relations.append(VfxRelation("src_core", "dst_burst", VFX_REL_TRIGGERS))
    rel_tree.relations.append(VfxRelation("src_core", "dst_burst", VFX_REL_ILLUMINATES))

    var rfr = execute_effect_tree(rel_tree, Float32(0.3), Vec3(), Quat.identity(), bank)
    assert_true(rfr.report.executable)
    assert_equal(rfr.report.emitters_emitted, 2)
    assert_equal(rfr.report.lights_emitted, 1)


def test_all_10_presets_and_recombination() raises:
    var bank = VfxAssetBank()
    var names = vfx_preset_names()
    assert_equal(len(names), 10)
    for i in range(len(names)):
        var t = vfx_preset_by_name(names[i])
        var b = evaluate_vfx_checklist(t, bank=bank)
        assert_true(b.executable)
        assert_equal(len(b.failed_items), 0)
        assert_true(abs(b.score - Float32(1.0)) < Float32(1e-5))
        assert_equal(b.total_degradations, 0)

    # Targeted checklist assertions
    var b_bolt = evaluate_vfx_checklist(
        vfx_preset_by_name("lightning_strike"),
        bank=bank,
        require_light=True,
        require_decal=True,
        require_screen_impulse=True,
    )
    assert_true(b_bolt.executable and len(b_bolt.failed_items) == 0)

    var b_heal = evaluate_vfx_checklist(
        vfx_preset_by_name("healing_aura"),
        bank=bank,
        require_light=True,
        require_decal=True,
    )
    assert_true(b_heal.executable and len(b_heal.failed_items) == 0)

    var b_slam = evaluate_vfx_checklist(
        vfx_preset_by_name("ground_slam"),
        bank=bank,
        require_decal=True,
        require_screen_impulse=True,
    )
    assert_true(b_slam.executable and len(b_slam.failed_items) == 0)

    # Structural Effect-Tree Recombination: portal_vortex + fireball
    var rec1 = recombine_effect_trees(
        vfx_preset_by_name("portal_vortex"),
        vfx_preset_by_name("fireball"),
        seed=UInt64(42),
        bank=bank,
    )
    assert_true(rec1[1].executable)
    assert_true(len(rec1[0].elements) >= 4)
    assert_true(rec1[0].find_element("portal_ring") >= 0)
    assert_true(rec1[0].find_element("donor_flame_trail") >= 0)
    var b_rec1 = evaluate_vfx_checklist(rec1[0], bank=bank, require_light=True)
    assert_true(b_rec1.executable and len(b_rec1.failed_items) == 0)

    # Structural Recombination: fire_tornado + lightning_strike (inherits decal + screen shake!)
    var rec2 = recombine_effect_trees(
        vfx_preset_by_name("fire_tornado"),
        vfx_preset_by_name("lightning_strike"),
        seed=UInt64(7),
        bank=bank,
    )
    assert_true(rec2[1].executable)
    var b_rec2 = evaluate_vfx_checklist(
        rec2[0], bank=bank, require_light=True, require_decal=True, require_screen_impulse=True
    )
    assert_true(b_rec2.executable and len(b_rec2.failed_items) == 0)


def test_ecs_vfx_plugin_and_cooker_registration() raises:
    # 1. Verify `.flvfx` cooker classification
    var cls = _classify_asset_ext("vfx/lightning_strike.flvfx")
    assert_true(cls[0])
    assert_equal(cls[1], ASSET_KIND_RAW)

    # 2. Verify headless ECS VfxPlugin (`STAGE_UPDATE`, `exclusive=False`) + RenderWorld sync
    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    app.add_plugin(VfxPlugin())
    app.insert_resource[RenderWorld](RenderWorld())

    var found_sys = False
    var sys_exclusive = True
    ref stage_sys = app.schedule.stages[STAGE_UPDATE].systems
    for i in range(len(stage_sys)):
        if stage_sys[i].name == "flint.vfx.update":
            found_sys = True
            sys_exclusive = stage_sys[i].exclusive
    assert_true(found_sys)
    assert_false(sys_exclusive)

    var e_bolt = app.world.spawn()
    _ = app.world.insert[LocalTransform](e_bolt, LocalTransform(Vec3(10.0, 0.0, 5.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = app.world.insert[VfxPlayerComponent](e_bolt, VfxPlayerComponent(vfx_preset_by_name("lightning_strike")))

    var e_aura = app.world.spawn()
    _ = app.world.insert[LocalTransform](e_aura, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = app.world.insert[VfxPlayerComponent](e_aura, VfxPlayerComponent(vfx_preset_by_name("healing_aura")))

    # Advance 3 frames to reach climax (~0.10s)
    for _ in range(3):
        var rw_clr = app.resources.get_ptr_mut[RenderWorld]()
        if rw_clr:
            rw_clr.value()[unsafe_offset=0].particle_emitters.clear()
            rw_clr.value()[unsafe_offset=0].ribbon_strips.clear()
            rw_clr.value()[unsafe_offset=0].mesh_particles.clear()
            rw_clr.value()[unsafe_offset=0].cluster_lights.clear()
            rw_clr.value()[unsafe_offset=0].decals.clear()
        app.step_one_frame(Float32(1.0 / 30.0))

    var rw_opt = app.resources.get_ptr[RenderWorld]()
    assert_true(Bool(rw_opt))
    ref rw = rw_opt.value()[unsafe_offset=0]
    assert_true(len(rw.ribbon_strips) >= 1)
    assert_true(len(rw.particle_emitters) + len(rw.ribbon_strips) + len(rw.mesh_particles) >= 4)
    assert_true(len(rw.cluster_lights) >= 2)
    assert_true(len(rw.decals) >= 2)

    # Verify healing_aura chest-anchored light landed near chest height (y ~ 1.25)
    var found_chest_light = False
    for li in range(len(rw.cluster_lights)):
        if abs(rw.cluster_lights[li].position.y - Float32(1.25)) < Float32(0.05):
            found_chest_light = True
    assert_true(found_chest_light)

    var scr_opt = app.resources.get_ptr[VfxScreenStateResource]()
    assert_true(Bool(scr_opt))
    ref st = scr_opt.value()[unsafe_offset=0]
    assert_equal(st.active_players, 2)
    assert_true(st.frame.camera_shake > Float32(0.0))
    assert_equal(st.last_degradation_count, 0)


def main() raises:
    test_envelope_and_schema_roundtrip()
    print("  [PASS] test_envelope_and_schema_roundtrip")
    test_asset_bank_and_degradation_report()
    print("  [PASS] test_asset_bank_and_degradation_report")
    test_executor_particles_lights_decals_screen_and_relations()
    print("  [PASS] test_executor_particles_lights_decals_screen_and_relations")
    test_all_10_presets_and_recombination()
    print("  [PASS] test_all_10_presets_and_recombination")
    test_ecs_vfx_plugin_and_cooker_registration()
    print("  [PASS] test_ecs_vfx_plugin_and_cooker_registration")
    print("ALL 5 VFX EFFECT-TREE TESTS PASSED")
