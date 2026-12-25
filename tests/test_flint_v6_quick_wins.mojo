"""Flint v6 Quick Wins Verification Suite (`test_flint_v6_quick_wins.mojo`).

Verifies all 8 tracks of the 108-expert Flint v5 -> v6 Quick Wins audit:
  1. #10: Live SVGF & ReBLUR octahedral normal decoding (`emit_oct_decode_normal_spv`)
  2. #35: `InputPlugin` wires `InputState.prepare_tick()` so `mash_*` pulses fire
  3. #88/#89/#90: `McpSessionAuth` wired into `McpServerV2`/`AcpClient`, pinned `AgentMemoryStore`
     decisions never evicted, `AgentCritic` derived metrics + disk baseline persistence,
     `DirectorGraph` multi-remediation preservation, and `action_mask` enforcement in `arena`/`game_verify`
  4. #40/#49/#86/#99: `TacticalAiResource.find_cover` EQS seam, `articulated_asset` <-> `joints` enum
     & radian reconciliation, `jacobian_ik` `detmath` determinism, `[btn=...]` dynamic `glyph_from_input_map`
  5. #33/#74/#80: `StageMaterial` PBR metadata/maps forwarding, DXF `LWPOLYLINE.bulges` in bounds/diff/HTML,
     `wasm_world_net_sync` export
  6. #26: Dynamic `register_cvar` entries discoverable/completable/toggleable/settable in `DevConsole`
  7. #55/#57/#63: RT-safe `_retire_ptr` (zero RT `free()`), `PulseClient` pre-allocated RT slabs
  8. #78/#79: `floorplan_to_3d_mesh` carves walkable open doorways with lintels above
"""
from std.collections import List
from std.math import abs, isfinite
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true

from flint.ai.agent_env import (
    AgentEnv,
    EnvMeta,
    EnvStepResult,
    GAME_STATE_FINISHED,
    GAME_STATE_PAUSED,
    GAME_STATE_PLAYING,
    GAME_STATE_READY,
)
from flint.ai.arena import TabularQPolicy, run_arena_benchmark, select_rollout_action
from flint.ai.game_verify import verify_agent_env
from flint.ai.tactical_plugin import TacticalAiResource
from flint.anim.jacobian_ik import IkChain, IkJoint, solve_ik_fabrik, solve_ik_sdls
from flint.app.engine_app import AppConfig, EngineApp
from flint.assets.server import AssetServer
from flint.audio.server import AudioServer, _RETIRE_EMPTY_BOX
from flint.core.console import DevConsole, KEY_ENTER, KEY_TAB
from flint.core.cvars import ConsoleVars
from flint.core.detmath import PI as DET_PI
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec2, Vec3
from flint.core.memory import MEM_AUDIO, flint_heap_alloc_aligned
from flint.devtools.acp_client import AcpClient
from flint.devtools.mcp_auth import (
    MCP_AUTH_ERR_BAD_SIGNATURE,
    MCP_AUTH_ERR_REPLAY_SEQ,
    McpSessionAuth,
    sign_mcp_envelope,
)
from flint.devtools.mcp_v2 import McpServerV2
from flint.input.input_map import (
    INPUT_DEV_KBM,
    INPUT_DEV_SONY,
    INPUT_DEV_XBOX,
    InputContext,
    InputMap,
)
from flint.input.plugin import InputPlugin, InputStateResource, ensure_headless_input_swap_hook
from flint.nav.navmesh import NavMesh, NavMeshConfig
from flint.physics.articulated_asset import (
    JOINT_COMPLIANT,
    JOINT_PRISMATIC as ARTIC_PRISMATIC,
    JOINT_REVOLUTE as ARTIC_REVOLUTE,
    ArticulatedJoint,
)
from flint.physics.joints import (
    JOINT_PRISMATIC as PHYS_PRISMATIC,
    JOINT_REVOLUTE as PHYS_REVOLUTE,
)
from flint.physics.world import PhysicsWorld
from flint.platform.input import InputState, MASH_REPEAT_TICKS, PAD_A, PAD_START, PAD_Y
from flint.platform.pulse import (
    PULSE_ERR_DISCONNECTED,
    PULSE_FRAME_PAYLOAD_CAP,
    PULSE_INCOMING_CAP,
    PULSE_PENDING_OUT_CAP,
    PulseClient,
)
from flint.procedural.dxf import DXF_LWPOLYLINE, DxfDocument, DxfEntity, entity_bounds
from flint.procedural.dxf_diff import diff_dxf_documents
from flint.procedural.floorplan import (
    floorplan_preset_level_hub,
    floorplan_preset_workshop,
    floorplan_to_3d_mesh,
)
from flint.procedural.pbr_atlas import (
    make_stage_material_from_pbr,
    make_stage_material_from_weathered_pbr,
    synthesize_atlas_material,
)
from flint.procedural.pbr_weather import PbrWeatherParams, apply_pbr_weathering
from flint.render.aaa_gi_svgf import (
    svgf_atrous_shader_specialized,
    svgf_temporal_reproject_shader,
)
from flint.render.aaa_sky_atmosphere import OCT_NORMAL_UNPACK_SCALE
from flint.render.aaa_spec_reblur import spec_reblur_atrous_shader
from flint.render.material_graph import (
    MAT_FLAG_IRIDESCENCE,
    MAT_FLAG_ROAD_WETNESS,
    MAT_FLAG_SHEEN,
    MAT_FLAG_SUBSURFACE,
)
from flint.render.spirv_validate import validate_spirv_module
from flint.render.stage_material import stage_material_signature
from flint.studio.agent_critic import (
    AgentCritic,
    CriticMetrics,
    CriticVerdict,
    GATE_STATUS_RED,
    compute_hero_thirds_offset,
)
from flint.studio.agent_director import (
    ARTIFACT_SCENE_DIGEST,
    DIRECTOR_STAGE_LAYOUT,
    DIRECTOR_STAGE_LOOKDEV,
    DirectorArtifact,
    DirectorGraph,
)
from flint.studio.agent_memory import AgentMemoryStore
from flint.studio.dxf_html import export_dxf_viewer_html
from flint.studio.studio_app import FlintStudioState
from flint.text.rich_text import (
    layout_rich,
    layout_rich_shaped,
    parse_rich,
    parse_rich_from_input_map,
)
from flint.platform.os import read_bytes
from flint.ui.context import UiContext
from flint.ui.hud import game_hud_with_input_map, resolve_hud_prompt
from flint.wasm.world_runtime import (
    WasmWorldRuntime,
    apply_world_net_pose_packet,
    pack_world_net_pose_packet,
)


# ---------------------------------------------------------------------------
# 1. #10: Live SVGF / ReBLUR Octahedral Normal Decoding
# ---------------------------------------------------------------------------


def _spirv_contains_f32_const(words: List[UInt32], value: Float32) -> Bool:
    var target_bits = bitcast[DType.uint32](value)
    for i in range(len(words)):
        if words[i] == target_bits:
            return True
    return False


def test_10_svgf_reblur_octahedral_normal_decoding() raises:
    var spv_svgf_on = svgf_atrous_shader_specialized[True]()
    var spv_svgf_off = svgf_atrous_shader_specialized[False]()
    var spv_svgf_temp = svgf_temporal_reproject_shader()
    var spv_reblur = spec_reblur_atrous_shader()

    assert_true(validate_spirv_module(spv_svgf_on).valid)
    assert_true(validate_spirv_module(spv_svgf_off).valid)
    assert_true(validate_spirv_module(spv_svgf_temp).valid)
    assert_true(validate_spirv_module(spv_reblur).valid)

    # Confirm octahedral unpack scale constant (`sqrt(2)`) is embedded in both live à-trous SPIR-V modules
    assert_true(_spirv_contains_f32_const(spv_svgf_on, OCT_NORMAL_UNPACK_SCALE))
    assert_true(_spirv_contains_f32_const(spv_reblur, OCT_NORMAL_UNPACK_SCALE))


# ---------------------------------------------------------------------------
# 2. #35: InputPlugin prepare_tick() Wiring for mash_* Inputs
# ---------------------------------------------------------------------------


def test_35_input_plugin_prepare_tick_mash_wiring() raises:
    var app = EngineApp(AppConfig(headless=True))
    app.add_plugin(InputPlugin(enable_evdev=False))
    ensure_headless_input_swap_hook(app)

    var key_space = 32
    var imap_opt = app.resources.get_ptr_mut[InputMap]()
    assert_true(Bool(imap_opt))
    _ = imap_opt.value()[unsafe_offset=0].register_action("MashJump")
    var gctx = InputContext("Gameplay", 10)
    gctx.bind_key("MashJump", key_space)
    imap_opt.value()[unsafe_offset=0].add_context(gctx^)
    imap_opt.value()[unsafe_offset=0].push_context("Gameplay")

    var in_opt = app.resources.get_ptr_mut[InputStateResource]()
    assert_true(Bool(in_opt))
    in_opt.value()[unsafe_offset=0].input.mash_keys[key_space] = True
    in_opt.value()[unsafe_offset=0].input.set_logical_key(key_space, True)

    var pulse_count = 0
    for _ in range(MASH_REPEAT_TICKS * 2 + 2):
        app.step_one_frame(Float32(1.0 / 60.0))
        var m_ptr = app.resources.get_ptr[InputMap]()
        if m_ptr and m_ptr.value()[unsafe_offset=0].just_pressed("MashJump"):
            pulse_count += 1

    # Expect initial press + at least 2 synthesized mash repeat pulses while held
    assert_true(pulse_count >= 3)


# ---------------------------------------------------------------------------
# 3. #88 / #89 / #90: MCP HMAC Auth, Pinned Memory, Critic Persistence & Masked Arena
# ---------------------------------------------------------------------------


struct MaskedTrapEnv(AgentEnv, Copyable, Movable):
    """Test env where action `0` is ALWAYS masked out; stepping action 0 trips `masked_violations`."""
    var state_lc: Int
    var step_i: Int
    var pos: Int
    var goal: Int
    var score_v: Float32
    var masked_violations: Int

    def __init__(out self):
        self.state_lc = GAME_STATE_READY
        self.step_i = 0
        self.pos = 0
        self.goal = 3
        self.score_v = Float32(0.0)
        self.masked_violations = 0

    def __init__(out self, *, copy: Self):
        self.state_lc = copy.state_lc
        self.step_i = copy.step_i
        self.pos = copy.pos
        self.goal = copy.goal
        self.score_v = copy.score_v
        self.masked_violations = copy.masked_violations

    def meta(self) -> EnvMeta:
        return EnvMeta("masked_trap", "Masked Trap", "test", "reach goal", "avoid masked 0", 2, 4)

    def lifecycle(self) -> Int:
        return self.state_lc

    def _result(self, reward: Float32, won: Bool = False) -> EnvStepResult:
        var r = EnvStepResult()
        r.observation.append(Float32(self.pos))
        r.observation.append(Float32(self.goal))
        r.reward = reward
        r.score = self.score_v
        r.step_index = self.step_i
        r.lifecycle_state = self.state_lc
        r.terminated = self.state_lc == GAME_STATE_FINISHED
        r.won = won
        # Action 0 is ALWAYS illegal!
        r.action_mask.append(False)
        r.action_mask.append(True)
        r.action_mask.append(True)
        r.action_mask.append(True)
        return r^

    def reset(mut self, seed: UInt64) -> EnvStepResult:
        self.state_lc = GAME_STATE_READY
        self.step_i = 0
        self.pos = 0
        self.goal = 3 + Int(seed % UInt64(2))
        self.score_v = Float32(0.0)
        return self._result(Float32(0.0))

    def start_game(mut self) -> EnvStepResult:
        self.state_lc = GAME_STATE_PLAYING
        return self._result(Float32(0.0))

    def pause(mut self) -> Bool:
        if self.state_lc != GAME_STATE_PLAYING:
            return False
        self.state_lc = GAME_STATE_PAUSED
        return True

    def resume(mut self) -> Bool:
        if self.state_lc != GAME_STATE_PAUSED:
            return False
        self.state_lc = GAME_STATE_PLAYING
        return True

    def replay(mut self, seed: UInt64) -> EnvStepResult:
        _ = self.reset(seed)
        return self.start_game()

    def step(mut self, action: Int) -> EnvStepResult:
        if self.state_lc != GAME_STATE_PLAYING:
            return self._result(Float32(0.0))
        self.step_i += 1
        if action == 0:
            self.masked_violations += 1
            self.score_v -= Float32(100.0)
            return self._result(Float32(-100.0))
        var rew = Float32(-1.0)
        if action == 1:
            self.pos += 1
            rew = Float32(10.0)
        elif action == 2:
            self.pos = max(0, self.pos - 1)
            rew = Float32(-2.0)
        self.score_v += rew
        var won = self.pos >= self.goal
        if won:
            self.state_lc = GAME_STATE_FINISHED
            rew += Float32(50.0)
            self.score_v += Float32(50.0)
        elif self.step_i >= 20:
            self.state_lc = GAME_STATE_FINISHED
        return self._result(rew, won=won)

    def heuristic_action(self) -> Int:
        return 1

    def state_bucket(self) -> Int:
        return min(5, max(0, self.pos))

    def num_state_buckets(self) -> Int:
        return 6


def test_89_mcp_hmac_auth_wiring() raises:
    var studio = FlintStudioState()
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(".")
    mcp.configure_hmac_secret(seed_entropy=UInt64(424242))

    var acp = AcpClient()
    acp.configure_studio_mcp_socket_auth("/bin/flint", "/tmp/flint-test.sock", mcp.peer_session_auth())
    assert_true(acp.mcp_hmac_enabled)
    assert_true("FLINT_MCP_AUTH_MODE" in acp.mcp_servers_json)

    var raw_ping = String('{"jsonrpc":"2.0","id":1,"method":"ping"}')

    # 1. Unsigned request must be rejected
    var resp_unauth = mcp.handle_jsonrpc(raw_ping, studio, assets, pool)
    assert_true("Unauthorized" in resp_unauth)
    assert_equal(Int(mcp.hmac_rejected_count), 1)
    assert_false(mcp.is_hmac_authenticated())

    # 2. Properly signed request via AcpClient must succeed
    var env1 = acp.sign_mcp_request(raw_ping)
    var resp_ok = mcp.handle_jsonrpc(env1, studio, assets, pool)
    assert_true('"result":{}' in resp_ok)
    assert_equal(Int(mcp.hmac_verified_count), 1)
    assert_equal(Int(mcp.last_verified_seq), 1)
    assert_true(mcp.is_hmac_authenticated())

    # 3. Replaying identical signed envelope must fail with E_REPLAY_SEQ
    var resp_replay = mcp.handle_jsonrpc(env1, studio, assets, pool)
    assert_true(MCP_AUTH_ERR_REPLAY_SEQ in resp_replay)
    assert_equal(mcp.last_auth_error, MCP_AUTH_ERR_REPLAY_SEQ)

    # 4. Tampering with a fresh signed envelope must fail with E_BAD_SIGNATURE
    var wrong_auth = McpSessionAuth(UInt64(999999))
    var bad_env = sign_mcp_envelope(wrong_auth, raw_ping)
    var resp_bad_sig = mcp.handle_jsonrpc(bad_env, studio, assets, pool)
    assert_true(MCP_AUTH_ERR_BAD_SIGNATURE in resp_bad_sig)

    # 5. Disabling HMAC restores backwards-compatible local dev unsigned mode
    mcp.disable_hmac_auth()
    var resp_dev = mcp.handle_jsonrpc(raw_ping, studio, assets, pool)
    assert_true('"result":{}' in resp_dev)


def test_90_memory_pinned_critic_persistence_and_director_remediations() raises:
    # A) Pinned human rejections are NEVER evicted past 8 items
    var mem = AgentMemoryStore()
    for i in range(10):
        _ = mem.upsert_decision("unpinned_" + String(i), "val_" + String(i), "general", "", "scene", pinned=False)
    _ = mem.record_approval_decision(False, "reject_neon_bloom", "too bright")
    _ = mem.record_approval_decision(False, "reject_glossy_floor", "mirror floor")
    _ = mem.record_approval_decision(False, "reject_floating_crate", "floating")
    mem.style_bible = "Warm Nordic workshop with matte oak timber and soft overcast skylight."

    var digest = mem.build_preamble_digest(1400)
    assert_true("reject_neon_bloom" in digest)
    assert_true("reject_glossy_floor" in digest)
    assert_true("reject_floating_crate" in digest)

    # Even with >8 pinned items, all pinned items survive
    var mem2 = AgentMemoryStore()
    for i in range(10):
        _ = mem2.upsert_decision("pin_rule_" + String(i), "must_keep_" + String(i), "qa", "", "qa", pinned=True)
    var digest2 = mem2.build_preamble_digest(1600)
    assert_true("pin_rule_0" in digest2)
    assert_true("pin_rule_9" in digest2)

    # B) AgentCritic derived metrics (hero_thirds_offset, expected_hash, web_parity_flip) + disk persistence
    var w = 12
    var h = 12
    var img_thirds = List[UInt32](length=w * h, fill=UInt32(0xFF404040))
    # Bright hero patch centered right on the (1/3, 1/3) power point (x=4, y=4)
    img_thirds[4 * w + 4] = UInt32(0xFFFFFFFF)
    var off_thirds = compute_hero_thirds_offset(img_thirds, w, h)
    assert_true(off_thirds < Float32(0.08))

    var img_corner = List[UInt32](length=w * h, fill=UInt32(0xFF404040))
    # Hero stuck in extreme top-left corner (x=0, y=0) -> far from all 4 thirds points
    img_corner[0] = UInt32(0xFFFFFFFF)
    var off_corner = compute_hero_thirds_offset(img_corner, w, h)
    assert_true(off_corner > Float32(0.35))

    var critic = AgentCritic()
    var m_ok = CriticMetrics()
    m_ok.state_hash = UInt64(123456789)
    critic.populate_derived_metrics(m_ok, img_thirds, w, h, img_thirds, w, h, expected_hash=UInt64(123456789))
    assert_true(m_ok.has_web_parity)
    assert_true(m_ok.web_parity_flip < Float64(0.01))
    var v_ok = critic.evaluate(m_ok, img_thirds, w, h)
    assert_true(v_ok.passed)

    # Save baseline to disk and restore into a brand-new AgentCritic instance
    var tmp_dir = "build/test_v6_critic_mem"
    assert_true(critic.save_baselines(tmp_dir))
    var restored = AgentCritic()
    assert_false(restored.has_baseline)
    assert_true(restored.load_baselines(tmp_dir))
    assert_true(restored.has_baseline)
    assert_equal(restored.ratchet_step, critic.ratchet_step)
    assert_equal(restored.baseline_state_hash, UInt64(123456789))
    assert_equal(restored.baseline_w, w)
    assert_equal(restored.baseline_h, h)
    assert_equal(len(restored.baseline_pixels), w * h)

    # Verify expected_hash mismatch & web_parity_flip failure trip RED gates
    var img_white = List[UInt32](length=w * h, fill=UInt32(0xFFFFFFFF))
    var m_bad = CriticMetrics()
    m_bad.state_hash = UInt64(111)
    restored.populate_derived_metrics(m_bad, img_thirds, w, h, img_white, w, h, expected_hash=UInt64(222))
    var v_bad = restored.evaluate(m_bad, img_thirds, w, h)
    assert_false(v_bad.passed)
    assert_equal(v_bad.gameplay_status, GATE_STATUS_RED)
    assert_equal(v_bad.web_status, GATE_STATUS_RED)

    # C) DirectorGraph preserves ALL remediation entries & offending_editor_ids on rollback
    var dg = DirectorGraph.brief_to_playable("build scene", workspace_trusted=True)
    _ = dg.begin_stage(DIRECTOR_STAGE_LAYOUT, UInt64(10), 1)
    var fail_v = CriticVerdict()
    fail_v.passed = False
    fail_v.remediation.append("Fix floating crate")
    fail_v.remediation.append("Fix wall penetration")
    fail_v.offending_editor_ids.append(UInt64(77))
    fail_v.offending_editor_ids.append(UInt64(88))
    var art = DirectorArtifact(ARTIFACT_SCENE_DIGEST, DIRECTOR_STAGE_LAYOUT, DIRECTOR_STAGE_LOOKDEV, "layout", "{}", UInt64(1))
    var comp = dg.complete_stage(DIRECTOR_STAGE_LAYOUT, fail_v, art^)
    assert_false(comp[0])
    assert_true("Fix floating crate" in dg.nodes[0].last_error)
    assert_true("Fix wall penetration" in dg.nodes[0].last_error)
    assert_true("77" in dg.nodes[0].last_error)
    assert_true("88" in dg.nodes[0].last_error)
    assert_equal(len(dg.nodes[0].last_remediations), 2)
    assert_equal(len(dg.nodes[0].last_offending_editor_ids), 2)


def test_88_action_mask_enforced_in_arena_and_game_verify() raises:
    var env = MaskedTrapEnv()
    var vrep = verify_agent_env(env, seeds=6)
    assert_true(vrep.passed)
    assert_equal(env.masked_violations, 0)

    # Force Q-table to strongly prefer illegal action 0 and confirm best_action respects mask!
    var qpol = TabularQPolicy(env.num_state_buckets(), 4)
    qpol.q_table[0] = Float32(999.0)
    qpol.q_table[1] = Float32(1.0)
    var st0 = env.replay(UInt64(123))
    var chosen_q = qpol.best_action(env.state_bucket(), st0.action_mask)
    assert_true(chosen_q != 0)

    var chosen_mc = select_rollout_action(env, horizon=3, rollouts_per_action=2, seed=UInt64(7), action_mask=st0.action_mask)
    assert_true(chosen_mc != 0)

    var env2 = MaskedTrapEnv()
    var arep = run_arena_benchmark(env2, eval_episodes=4, q_train_episodes=20)
    assert_equal(len(arep.policies), 4)
    assert_equal(env2.masked_violations, 0)


# ---------------------------------------------------------------------------
# 4. #40 / #49 / #86 / #99: Seam Bugs
# ---------------------------------------------------------------------------


def test_86_tactical_ai_find_cover_seam() raises:
    var physics = PhysicsWorld()
    _ = physics.add_box(Vec3(0.0, -0.5, 0.0), Vec3(8.0, 0.5, 8.0), 0.0)
    # Solid wall at `z = 0.0` blocking threat at `z = 3.0` from agent at `z = -3.0`
    _ = physics.add_box(Vec3(0.0, 1.0, 0.0), Vec3(2.0, 1.0, 0.3), 0.0)
    var nav = NavMesh.build_from_physics(physics, NavMeshConfig())

    var tac = TacticalAiResource()
    var res = tac.find_cover(Vec3(0.0, 0.0, -3.0), Vec3(0.0, 1.6, 3.0), nav, physics, search_radius=12.0)
    assert_equal(tac.cover_queries_run, 1)
    assert_true(res[0])
    assert_true(res[1].pos.z < Float32(0.0))
    assert_true(res[1].wall_normal.z > Float32(0.5))


def test_40_articulated_asset_joints_reconciliation() raises:
    assert_equal(ARTIC_REVOLUTE, PHYS_REVOLUTE)
    assert_equal(ARTIC_PRISMATIC, PHYS_PRISMATIC)
    assert_equal(JOINT_COMPLIANT, 6)

    var j_deg = ArticulatedJoint.revolute("hinge", "a", "b", Vec3(0, 1, 0), Vec3(0, 1, 0), min_deg=0.0, max_deg=90.0)
    var jd = j_deg.to_joint_def(0, 1)
    assert_equal(jd.kind, PHYS_REVOLUTE)
    assert_true(jd.enable_limit)
    assert_true(abs(jd.upper - DET_PI * Float32(0.5)) < Float32(1e-4))

    var j_rad = ArticulatedJoint.revolute_rad("hinge2", "a", "b", Vec3(0, 1, 0), Vec3(0, 1, 0), min_rad=0.0, max_rad=DET_PI * Float32(0.5))
    assert_true(abs(j_rad.max_limit - Float32(90.0)) < Float32(1e-3))


def test_49_jacobian_ik_detmath_determinism() raises:
    var chain_a = IkChain(Vec3(0.0, 0.0, 0.0))
    chain_a.joints.append(IkJoint.make(Vec3(0.0, 0.0, 1.0), Vec3(1.0, 0.0, 0.0)))
    chain_a.joints.append(IkJoint.make(Vec3(0.0, 0.0, 1.0), Vec3(1.0, 0.0, 0.0)))
    var chain_b = chain_a.copy()

    var tgt = Vec3(1.2, 0.9, 0.0)
    var r_a = solve_ik_sdls(chain_a, tgt, max_iters=40, tol=1e-3)
    var r_b = solve_ik_sdls(chain_b, tgt, max_iters=40, tol=1e-3)
    assert_true(r_a.converged)
    assert_equal(r_a.end_pos.x, r_b.end_pos.x)
    assert_equal(r_a.end_pos.y, r_b.end_pos.y)

    var pts_a = List[Vec3]()
    pts_a.append(Vec3(0.0, 0.0, 0.0))
    pts_a.append(Vec3(1.0, 0.0, 0.0))
    pts_a.append(Vec3(2.0, 0.0, 0.0))
    var pts_b = pts_a.copy()
    var f_a = solve_ik_fabrik(pts_a, tgt, max_cone_deg=110.0, max_iters=64, tol=1e-3)
    var f_b = solve_ik_fabrik(pts_b, tgt, max_cone_deg=110.0, max_iters=64, tol=1e-3)
    assert_true(f_a.converged)
    assert_equal(f_a.end_pos.x, f_b.end_pos.x)
    assert_equal(f_a.end_pos.y, f_b.end_pos.y)
    var ik_src = String(unsafe_from_utf8=read_bytes("src/flint/anim/jacobian_ik.mojo"))
    assert_true("flint.core.detmath" in ik_src)
    assert_true("det_acos(" in ik_src)
    assert_false("acos, cos" in ik_src)


def test_99_rich_text_and_hud_dynamic_button_glyphs() raises:
    var imap = InputMap()
    _ = imap.register_action("Jump")
    _ = imap.register_action("pause")
    var gctx = InputContext("Gameplay", 10)
    gctx.bind_key("Jump", 74)  # 'J'
    gctx.bind_pad_button("Jump", PAD_Y)
    gctx.bind_pad_button("pause", PAD_START)
    imap.add_context(gctx^)
    imap.push_context("Gameplay")

    # KBM mode -> resolves 'J'
    imap.active_device = INPUT_DEV_KBM
    var spans_kbm = parse_rich_from_input_map("Press [btn=Jump]", imap)
    assert_equal(spans_kbm[1].text, "J")

    # Xbox mode -> resolves 'Y' via glyph_from_input_map
    imap.active_device = INPUT_DEV_XBOX
    var spans_xbox = parse_rich_from_input_map("Press [btn=Jump]", imap)
    assert_equal(spans_xbox[1].text, "Y")

    # Sony mode -> resolves empty face label (geometric symbol) via glyph_from_input_map
    imap.active_device = INPUT_DEV_SONY
    var spans_sony = parse_rich_from_input_map("Press [btn=Jump]", imap)
    assert_equal(spans_sony[1].text, "")

    # Built-in [btn=jump] without prompts dict still resolves button_label in layout_rich & layout_rich_shaped
    var ui = UiContext()
    var raw_spans = parse_rich("[btn=jump]")
    var lay_kbm = layout_rich(raw_spans, ui.font, ui.font, 18.0, 0, 0.0, 0, False, False)
    assert_equal(lay_kbm.runs[0].button_label, "Space")
    var lay_sh_kbm = layout_rich_shaped(raw_spans, ui.font, ui.font, 18.0, 0, 0.0, 0, False, False)
    assert_equal(lay_sh_kbm.runs[0].button_label, "Space")
    var lay_sh_xbox = layout_rich_shaped(raw_spans, ui.font, ui.font, 18.0, 0, 0.0, 0, True, False)
    assert_equal(lay_sh_xbox.runs[0].button_label, "A")

    # HUD prompt resolution via glyph_from_input_map
    imap.active_device = INPUT_DEV_XBOX
    var pg_pause = resolve_hud_prompt(imap, "pause", "ESC")
    assert_equal(pg_pause[1], "Menu")
    imap.active_device = INPUT_DEV_SONY
    var pg_pause_sony = resolve_hud_prompt(imap, "pause", "ESC")
    assert_equal(pg_pause_sony[1], "Options")

    var added = game_hud_with_input_map(ui, 75, 100, 1250, imap, 0.0, 0.0, 800.0, 600.0, show_controls_hint=True)
    assert_true(added > 5)


# ---------------------------------------------------------------------------
# 5. #33 / #74 / #80: Boundary Data Stripping Fixes
# ---------------------------------------------------------------------------


def test_80_pbr_stage_material_forwarding() raises:
    var pbr = synthesize_atlas_material("concrete_poured_raw", 16)
    var wp = PbrWeatherParams.clean()
    wp.wet = Float32(0.75)
    var weathered = apply_pbr_weathering(pbr, wp)

    var mat_w = make_stage_material_from_weathered_pbr(weathered, ior=Float32(1.62), projection="triplanar")
    assert_equal(mat_w.pending_bent_normal_w, 16)
    assert_equal(len(mat_w.pending_bent_normal_px), 256)
    assert_equal(mat_w.pending_aux_w, 16)
    assert_equal(len(mat_w.pending_aux_px), 256)
    assert_equal(len(mat_w.pending_heights), 256)
    assert_equal(mat_w.pending_weather_mask_w, 16)
    assert_equal(len(mat_w.pending_weather_mask_px), 256)
    assert_true(abs(mat_w.ior - Float32(1.62)) < Float32(1e-4))
    assert_equal(mat_w.projection, "triplanar")
    assert_true((mat_w.asset.flags & MAT_FLAG_ROAD_WETNESS) != 0)
    assert_true(mat_w.asset.specular_factor > Float32(1.2))  # IOR 1.62 > 1.5 -> higher F0

    var mat_opt = make_stage_material_from_pbr(
        pbr,
        ior=Float32(1.45),
        sheen=Float32(0.5),
        subsurface=Float32(0.3),
        iridescence=Float32(0.8),
    )
    assert_true((mat_opt.asset.flags & MAT_FLAG_SHEEN) != 0)
    assert_true((mat_opt.asset.flags & MAT_FLAG_SUBSURFACE) != 0)
    assert_true((mat_opt.asset.flags & MAT_FLAG_IRIDESCENCE) != 0)
    assert_true(stage_material_signature(mat_w) != stage_material_signature(mat_opt))


def test_74_dxf_bulges_bounds_diff_html() raises:
    # Semicircle bulge = +1.0 from (0, 0) to (10, 0) bows downward to y = -5.0
    var e_arc = DxfEntity(DXF_LWPOLYLINE, "0")
    e_arc.closed = False
    e_arc.points.append(Vec2(0.0, 0.0))
    e_arc.points.append(Vec2(10.0, 0.0))
    e_arc.bulges.append(Float32(1.0))
    e_arc.bulges.append(Float32(0.0))

    var b = entity_bounds(e_arc)
    assert_true(b[0].y < Float32(-4.9))  # True arc apex at y = -5.0, not chord y = 0.0!

    # Diff must detect bulge change even when vertices are identical
    var doc_a = DxfDocument("v1", "mm")
    var e_flat = e_arc.copy()
    e_flat.bulges[0] = Float32(0.0)
    doc_a.entities.append(e_flat^)

    var doc_b = DxfDocument("v2", "mm")
    doc_b.entities.append(e_arc.copy())

    var diff = diff_dxf_documents(doc_a, doc_b)
    assert_equal(diff.unchanged_count, 0)
    assert_true(diff.modified_count + diff.added_count + diff.deleted_count > 0)

    # Offline HTML viewer must include `"bulges":[1`, `bulgeArc`, and `snapWorld`
    var html = export_dxf_viewer_html(doc_b)
    assert_true('"bulges":[1' in html)
    assert_true("bulgeArc(" in html)
    assert_true("snapWorld(" in html)


def test_33_wasm_world_net_sync_exported() raises:
    # Verify quantized pose sync packet round-trip between two WasmWorldRuntime peers
    var w_tx = WasmWorldRuntime()
    var h_tx = w_tx.spawn_body(Int32(1), Int32(0), Float32(3.5), Float32(2.0), Float32(-1.5), Float32(0.5), Float32(0.5), Float32(0.5), Float32(1.0))
    assert_true(h_tx > 0)

    var w_rx = WasmWorldRuntime()
    var h_rx = w_rx.spawn_body(Int32(1), Int32(0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.5), Float32(0.5), Float32(0.5), Float32(1.0))
    assert_equal(h_rx, h_tx)

    var pkt = List[UInt8](length=1024, fill=UInt8(0))
    var ptr = Int(pkt.unsafe_ptr())
    var packed = pack_world_net_pose_packet(w_tx, Int32(1), ptr, Int32(1024))
    assert_true(packed > 12)
    var applied = apply_world_net_pose_packet(w_rx, ptr, packed)
    assert_equal(applied, Int32(1))
    assert_equal(len(pkt), 1024)  # Keep `pkt` alive past raw-pointer reads/writes (ASAP destructor safety)
    var slot = w_rx.resolve_handle(h_rx)
    assert_true(slot >= 0)
    assert_true(abs(w_rx.pos_x[slot] - Float32(3.5)) < Float32(0.05))
    assert_true(abs(w_rx.pos_y[slot] - Float32(2.0)) < Float32(0.05))

    # Verify C-ABI @export("wasm_world_net_sync") & WORLD_RUNTIME_EXPORTS contract
    var wr_src = String(unsafe_from_utf8=read_bytes("src/flint/wasm/world_runtime.mojo"))
    assert_true('@export("wasm_world_net_sync")' in wr_src)
    var py_src = String(unsafe_from_utf8=read_bytes("tools/sketch_wasm.py"))
    assert_true('"wasm_world_net_sync"' in py_src)


# ---------------------------------------------------------------------------
# 6. #26: Dynamic DevConsole CVars
# ---------------------------------------------------------------------------


def test_26_dynamic_devconsole_cvars() raises:
    var cvars = ConsoleVars()
    var idx_num = cvars.register_cvar("game.gravity_scale", Float32(1.0), False, "gravity multiplier")
    var idx_flg = cvars.register_cvar("game.god_mode", Float32(0.0), True, "invincibility toggle")
    assert_true(cvars.is_dynamic(idx_num))
    assert_true(cvars.is_dynamic(idx_flg))

    var console = DevConsole()
    # Tab completion discovers dynamic CVars
    console.line = "game.grav"
    console.key(KEY_TAB, cvars)
    assert_equal(console.line, "game.gravity_scale ")

    # Setting dynamic numeric CVar via DevConsole.submit
    console.line = "game.gravity_scale 2.5"
    console.key(KEY_ENTER, cvars)
    assert_true(abs(cvars.get_by_name("game.gravity_scale") - Float32(2.5)) < Float32(1e-4))

    # Toggling dynamic flag CVar via DevConsole.submit (previously ignored by cvar_entry(index).flag!)
    console.line = "game.god_mode"
    console.key(KEY_ENTER, cvars)
    assert_true(cvars.on(idx_flg))
    console.line = "game.god_mode"
    console.key(KEY_ENTER, cvars)
    assert_false(cvars.on(idx_flg))

    # `list game.` discovers both dynamic CVars
    console.log.clear()
    console.line = "list game."
    console.key(KEY_ENTER, cvars)
    var joined = String("")
    for i in range(len(console.log)):
        joined += console.log[i] + "\n"
    assert_true("game.gravity_scale" in joined)
    assert_true("game.god_mode" in joined)


# ---------------------------------------------------------------------------
# 7. #55: RT Audio Off-Thread Retirement & PulseClient Pre-Allocated Slabs
# ---------------------------------------------------------------------------


def test_55_rt_audio_retire_and_pulse_zero_alloc() raises:
    var srv = AudioServer(sample_rate=48000, quantum_frames=256)
    ref rt = srv._rt_core()[]
    # Retire 1200 raw pointers (> retire_ring 512 + retire_overflow 512) without draining main thread!
    var total_retired = 1200
    for _ in range(total_retired):
        var p = flint_heap_alloc_aligned(16, 64, MEM_AUDIO)
        assert_true(p != 0)
        rt._retire_ptr(_RETIRE_EMPTY_BOX, p)
    # Zero RT-thread frees occurred!
    assert_equal(rt.rt_free_calls, 0)
    assert_equal(rt.retire_deferred_overflow_count, 0)

    # Drain on main/control thread reclaims everything cleanly (including overflow + spill ring)
    var freed = srv.drain_retired()
    rt._flush_retire_overflow()
    freed += srv.drain_retired()
    assert_equal(freed, total_retired)

    # PulseClient pre-allocated slabs & RT-safe error code path
    var pc = PulseClient()
    assert_equal(len(pc.incoming), PULSE_INCOMING_CAP)
    assert_equal(len(pc.frame_payload), PULSE_FRAME_PAYLOAD_CAP)
    assert_equal(len(pc.pending_out), PULSE_PENDING_OUT_CAP)
    assert_false(pc.fail_rt(PULSE_ERR_DISCONNECTED))
    assert_equal(pc.error, "")  # No String alloc on RT path
    assert_equal(pc.rt_error_code, PULSE_ERR_DISCONNECTED)
    assert_equal(pc.last_error(), "sound server disconnected")


# ---------------------------------------------------------------------------
# 8. #78/#79: Walkable Floorplan Doorways with Lintels
# ---------------------------------------------------------------------------


def _tri_intersects_box(
    p0: Vec3, p1: Vec3, p2: Vec3, bmin: Vec3, bmax: Vec3
) -> Bool:
    """Conservative triangle AABB + midpoint check against an axis-aligned doorway probe box."""
    var tmin_x = min(p0.x, min(p1.x, p2.x))
    var tmax_x = max(p0.x, max(p1.x, p2.x))
    if tmax_x <= bmin.x or tmin_x >= bmax.x:
        return False
    var tmin_y = min(p0.y, min(p1.y, p2.y))
    var tmax_y = max(p0.y, max(p1.y, p2.y))
    if tmax_y <= bmin.y or tmin_y >= bmax.y:
        return False
    var tmin_z = min(p0.z, min(p1.z, p2.z))
    var tmax_z = max(p0.z, max(p1.z, p2.z))
    if tmax_z <= bmin.z or tmin_z >= bmax.z:
        return False
    return True


def test_78_floorplan_walkable_doorways_and_lintels() raises:
    var specs = List[String]()
    specs.append("workshop_floor")
    specs.append("level_hub")

    for si in range(len(specs)):
        var spec = floorplan_preset_workshop() if si == 0 else floorplan_preset_level_hub()
        var door_h = Float32(2.2)
        var mesh = floorplan_to_3d_mesh(spec, door_height_m=door_h)
        var n_tris = len(mesh.indices) // 3
        assert_true(n_tris > 20)

        for di in range(len(spec.doors)):
            var d = spec.doors[di]
            var half_clear = d.width_m * Float32(0.35)
            # Span wider than wall half-thickness (`0.5 * wt`) so both front/back wall faces are probed
            var probe_thick = spec.wall_thickness_m * Float32(0.75)
            # Walkable passage probe at chest height Y in [0.2, 2.0]
            var walk_min: Vec3
            var walk_max: Vec3
            var lintel_min: Vec3
            var lintel_max: Vec3
            if d.horizontal:
                walk_min = Vec3(d.x - half_clear, Float32(0.2), d.y - probe_thick)
                walk_max = Vec3(d.x + half_clear, door_h - Float32(0.15), d.y + probe_thick)
                lintel_min = Vec3(d.x - half_clear, door_h + Float32(0.05), d.y - probe_thick)
                lintel_max = Vec3(d.x + half_clear, spec.wall_height_m - Float32(0.05), d.y + probe_thick)
            else:
                walk_min = Vec3(d.x - probe_thick, Float32(0.2), d.y - half_clear)
                walk_max = Vec3(d.x + probe_thick, door_h - Float32(0.15), d.y + half_clear)
                lintel_min = Vec3(d.x - probe_thick, door_h + Float32(0.05), d.y - half_clear)
                lintel_max = Vec3(d.x + probe_thick, spec.wall_height_m - Float32(0.05), d.y + half_clear)

            var blocking_tris = 0
            var lintel_tris = 0
            for ti in range(n_tris):
                var i0 = mesh.indices[ti * 3]
                var i1 = mesh.indices[ti * 3 + 1]
                var i2 = mesh.indices[ti * 3 + 2]
                var v0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
                var v1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
                var v2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
                if _tri_intersects_box(v0, v1, v2, walk_min, walk_max):
                    blocking_tris += 1
                if _tri_intersects_box(v0, v1, v2, lintel_min, lintel_max):
                    lintel_tris += 1

            # Doorway MUST be open (0 blocking triangles) AND topped by a lintel (> 0 lintel triangles)
            assert_equal(blocking_tris, 0)
            assert_true(lintel_tris > 0)


def main() raises:
    test_10_svgf_reblur_octahedral_normal_decoding()
    test_35_input_plugin_prepare_tick_mash_wiring()
    test_89_mcp_hmac_auth_wiring()
    test_90_memory_pinned_critic_persistence_and_director_remediations()
    test_88_action_mask_enforced_in_arena_and_game_verify()
    test_86_tactical_ai_find_cover_seam()
    test_40_articulated_asset_joints_reconciliation()
    test_49_jacobian_ik_detmath_determinism()
    test_99_rich_text_and_hud_dynamic_button_glyphs()
    test_80_pbr_stage_material_forwarding()
    test_74_dxf_bulges_bounds_diff_html()
    test_33_wasm_world_net_sync_exported()
    test_26_dynamic_devconsole_cvars()
    test_55_rt_audio_retire_and_pulse_zero_alloc()
    test_78_floorplan_walkable_doorways_and_lintels()
    print("[PASS] test_flint_v6_quick_wins (all 15 quick-win checks passed!)")
