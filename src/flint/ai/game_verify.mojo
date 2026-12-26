"""Automated Game Harness Verifier (`flint.ai.game_verify`).

100% Pure Mojo 1.2 port of *HKUDS/Game-Anything*'s `ga verify` quality gates (MIT License):
  1. `controls_ok`: enforces `READY -> PLAYING -> PAUSED -> PLAYING -> REPLAY` lifecycle
     (nothing moves on `READY` or while `PAUSED`; `replay(seed)` restores exact initial state).
  2. `determinism_ok`: identical `(seed, actions)` produces bit-exact observations, rewards, and score.
  3. `bounds_ok`: all observations & rewards stay finite and `action_mask` matches `action_count`.
  4. `solvability_ok` & `policy_separation_ok`: multi-seed rollout verifying the domain-informed
     heuristic policy wins consistently (`>= 70%`) and significantly outperforms random play.
"""
from std.collections import List
from std.math import abs, isfinite

from flint.ai.agent_env import (
    ACTION_SPACE_CONTINUOUS,
    ACTION_SPACE_DISCRETE,
    ACTION_SPACE_HYBRID,
    ActionSpec,
    AgentEnv,
    EnvStepResult,
    GAME_STATE_PAUSED,
    GAME_STATE_PLAYING,
    GAME_STATE_READY,
    MultiAgentEnv,
    MultiAgentStepResult,
    env_rand_int,
)


struct GameVerifyReport(Copyable, Movable):
    var passed: Bool
    var env_id: String
    var controls_ok: Bool
    var determinism_ok: Bool
    var bounds_ok: Bool
    var solvability_ok: Bool
    var policy_separation_ok: Bool
    var random_win_rate: Float32
    var heuristic_win_rate: Float32
    var random_mean_reward: Float32
    var heuristic_mean_reward: Float32
    var issues: List[String]

    def __init__(out self, env_id: String = ""):
        self.passed = True
        self.env_id = env_id
        self.controls_ok = True
        self.determinism_ok = True
        self.bounds_ok = True
        self.solvability_ok = True
        self.policy_separation_ok = True
        self.random_win_rate = Float32(0.0)
        self.heuristic_win_rate = Float32(0.0)
        self.random_mean_reward = Float32(0.0)
        self.heuristic_mean_reward = Float32(0.0)
        self.issues = List[String]()

    def __init__(out self, *, copy: Self):
        self.passed = copy.passed
        self.env_id = copy.env_id
        self.controls_ok = copy.controls_ok
        self.determinism_ok = copy.determinism_ok
        self.bounds_ok = copy.bounds_ok
        self.solvability_ok = copy.solvability_ok
        self.policy_separation_ok = copy.policy_separation_ok
        self.random_win_rate = copy.random_win_rate
        self.heuristic_win_rate = copy.heuristic_win_rate
        self.random_mean_reward = copy.random_mean_reward
        self.heuristic_mean_reward = copy.heuristic_mean_reward
        self.issues = copy.issues.copy()


def _obs_equal(a: List[Float32], b: List[Float32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if abs(a[i] - b[i]) > Float32(1e-6):
            return False
    return True


def _mask_allows(action: Int, action_mask: List[Bool]) -> Bool:
    if len(action_mask) == 0:
        return True
    if action < 0 or action >= len(action_mask):
        return False
    return action_mask[action]


def _pick_masked_random_action(mut rng: UInt64, action_mask: List[Bool], n_actions: Int) -> Int:
    var valid = List[Int](capacity=max(1, n_actions))
    for a in range(max(1, n_actions)):
        if _mask_allows(a, action_mask):
            valid.append(a)
    if len(valid) > 0:
        return valid[env_rand_int(rng, 0, len(valid))]
    return env_rand_int(rng, 0, max(1, n_actions))


def _pick_masked_det_action(step_k: Int, action_mask: List[Bool], n_actions: Int) -> Int:
    var valid = List[Int](capacity=max(1, n_actions))
    for a in range(max(1, n_actions)):
        if _mask_allows(a, action_mask):
            valid.append(a)
    if len(valid) > 0:
        return valid[step_k % len(valid)]
    return step_k % max(1, n_actions)


def _check_step_bounds(r: EnvStepResult, expected_obs: Int, expected_acts: Int) -> Bool:
    if len(r.observation) != expected_obs or len(r.action_mask) != expected_acts:
        return False
    if not isfinite(r.reward) or not isfinite(r.score):
        return False
    for i in range(len(r.observation)):
        if not isfinite(r.observation[i]):
            return False
    var any_valid = False
    for i in range(len(r.action_mask)):
        if r.action_mask[i]:
            any_valid = True
    return any_valid


def verify_agent_env[E: AgentEnv](mut env: E, seeds: Int = 16) -> GameVerifyReport:
    """Runs all 4 automated Game-Anything harness verification gates on `env`."""
    var m = env.meta()
    var rep = GameVerifyReport(m.id)

    # Gate 1: Controls & READY / PAUSED / RESUME / REPLAY lifecycle freeze contract
    var r_ready = env.reset(UInt64(42))
    if env.lifecycle() != GAME_STATE_READY or r_ready.lifecycle_state != GAME_STATE_READY:
        rep.controls_ok = False
        rep.issues.append("reset_not_ready")
    var r_frozen_ready = env.step(0)
    if (
        not _obs_equal(r_ready.observation, r_frozen_ready.observation)
        or r_frozen_ready.step_index != 0
        or abs(r_frozen_ready.reward) > Float32(1e-6)
    ):
        rep.controls_ok = False
        rep.issues.append("moved_while_ready")

    var r_start = env.start_game()
    if env.lifecycle() != GAME_STATE_PLAYING:
        rep.controls_ok = False
        rep.issues.append("start_failed")
    var r_step1 = env.step(_pick_masked_det_action(0, r_start.action_mask, m.action_count))
    if r_step1.step_index != 1:
        rep.controls_ok = False
        rep.issues.append("step_did_not_advance")

    if not r_step1.is_done():
        if not env.pause() or env.lifecycle() != GAME_STATE_PAUSED:
            rep.controls_ok = False
            rep.issues.append("pause_failed")
        var r_frozen_pause = env.step(_pick_masked_det_action(0, r_step1.action_mask, m.action_count))
        if (
            not _obs_equal(r_step1.observation, r_frozen_pause.observation)
            or r_frozen_pause.step_index != r_step1.step_index
            or abs(r_frozen_pause.reward) > Float32(1e-6)
        ):
            rep.controls_ok = False
            rep.issues.append("moved_while_paused")
        if not env.resume() or env.lifecycle() != GAME_STATE_PLAYING:
            rep.controls_ok = False
            rep.issues.append("resume_failed")

    var r_rep = env.replay(UInt64(42))
    if not _obs_equal(r_start.observation, r_rep.observation) or r_rep.step_index != 0 or env.lifecycle() != GAME_STATE_PLAYING:
        rep.controls_ok = False
        rep.issues.append("replay_did_not_reset")

    # Gate 2: Determinism across two identical seeded trajectories (mask-respecting)
    var run_a_rew = Float32(0.0)
    var run_b_rew = Float32(0.0)

    var s_a = env.replay(UInt64(777))
    if not _check_step_bounds(s_a, m.obs_dim, m.action_count):
        rep.bounds_ok = False
    for k in range(20):
        if s_a.is_done():
            break
        s_a = env.step(_pick_masked_det_action(k, s_a.action_mask, m.action_count))
        run_a_rew += s_a.reward
        if not _check_step_bounds(s_a, m.obs_dim, m.action_count):
            rep.bounds_ok = False
    var run_a_obs = s_a.observation.copy()

    var s_b = env.replay(UInt64(777))
    for k in range(20):
        if s_b.is_done():
            break
        s_b = env.step(_pick_masked_det_action(k, s_b.action_mask, m.action_count))
        run_b_rew += s_b.reward
    var run_b_obs = s_b.observation.copy()

    if not _obs_equal(run_a_obs, run_b_obs) or abs(run_a_rew - run_b_rew) > Float32(1e-5):
        rep.determinism_ok = False
        rep.issues.append("nondeterministic_rollout")
    if not rep.bounds_ok:
        rep.issues.append("invalid_obs_or_mask_bounds")

    # Gate 3 & 4: Multi-seed solvability & policy separation (Heuristic vs Masked Random)
    var n_seeds = max(4, seeds)
    var rand_wins = 0
    var heur_wins = 0
    var rand_rew_sum = Float32(0.0)
    var heur_rew_sum = Float32(0.0)
    var rng = UInt64(0xC0FFEE1234)

    for si in range(n_seeds):
        var seed_u = UInt64(1000 + si * 37)
        # Random episode (strictly respects action_mask)
        var rs = env.replay(seed_u)
        var r_tot = Float32(0.0)
        for _ in range(120):
            if rs.is_done():
                break
            var act = _pick_masked_random_action(rng, rs.action_mask, m.action_count)
            rs = env.step(act)
            r_tot += rs.reward
            if not _check_step_bounds(rs, m.obs_dim, m.action_count):
                rep.bounds_ok = False
        if rs.won:
            rand_wins += 1
        rand_rew_sum += r_tot

        # Heuristic episode (checks action_mask compliance)
        var hs = env.replay(seed_u)
        var h_tot = Float32(0.0)
        for _ in range(120):
            if hs.is_done():
                break
            var act = env.heuristic_action()
            if not _mask_allows(act, hs.action_mask):
                rep.bounds_ok = False
                act = _pick_masked_det_action(0, hs.action_mask, m.action_count)
            hs = env.step(act)
            h_tot += hs.reward
        if hs.won:
            heur_wins += 1
        heur_rew_sum += h_tot

    rep.random_win_rate = Float32(rand_wins) / Float32(n_seeds)
    rep.heuristic_win_rate = Float32(heur_wins) / Float32(n_seeds)
    rep.random_mean_reward = rand_rew_sum / Float32(n_seeds)
    rep.heuristic_mean_reward = heur_rew_sum / Float32(n_seeds)

    if rep.heuristic_win_rate < Float32(0.70):
        rep.solvability_ok = False
        rep.issues.append("heuristic_win_rate_below_70pct")
    if rep.heuristic_mean_reward <= rep.random_mean_reward + Float32(5.0):
        rep.policy_separation_ok = False
        rep.issues.append("insufficient_policy_separation")

    rep.passed = len(rep.issues) == 0
    return rep^


# =========================================================================
# Multi-Agent Environment Verification Gate (`verify_multi_agent_env`, v7 #88)
# =========================================================================

struct MultiAgentVerifyReport(Copyable, Movable):
    var passed: Bool
    var num_agents: Int
    var action_spec_ok: Bool
    var bounds_ok: Bool
    var joint_determinism_ok: Bool
    var aec_determinism_ok: Bool
    var continuous_ok: Bool
    var zero_sum_ok: Bool
    var seeds_tested: Int
    var mean_joint_steps: Float32
    var issues: List[String]

    def __init__(out self, num_agents: Int = 0):
        self.passed = True
        self.num_agents = num_agents
        self.action_spec_ok = True
        self.bounds_ok = True
        self.joint_determinism_ok = True
        self.aec_determinism_ok = True
        self.continuous_ok = True
        self.zero_sum_ok = True
        self.seeds_tested = 0
        self.mean_joint_steps = Float32(0.0)
        self.issues = List[String]()

    def __init__(out self, *, copy: Self):
        self.passed = copy.passed
        self.num_agents = copy.num_agents
        self.action_spec_ok = copy.action_spec_ok
        self.bounds_ok = copy.bounds_ok
        self.joint_determinism_ok = copy.joint_determinism_ok
        self.aec_determinism_ok = copy.aec_determinism_ok
        self.continuous_ok = copy.continuous_ok
        self.zero_sum_ok = copy.zero_sum_ok
        self.seeds_tested = copy.seeds_tested
        self.mean_joint_steps = copy.mean_joint_steps
        self.issues = copy.issues.copy()


def _check_multi_step_bounds(
    res: MultiAgentStepResult,
    n_agents: Int,
    specs: List[ActionSpec],
    check_zero_sum: Bool,
    mut zero_sum_ok: Bool,
) -> Bool:
    if (
        res.num_agents != n_agents
        or len(res.observations) != n_agents
        or len(res.rewards) != n_agents
        or len(res.terminated) != n_agents
        or len(res.truncated) != n_agents
        or len(res.action_masks) != n_agents
    ):
        return False
    var rew_sum = Float32(0.0)
    for a in range(n_agents):
        if not isfinite(res.rewards[a]):
            return False
        rew_sum += res.rewards[a]
        for k in range(len(res.observations[a])):
            if not isfinite(res.observations[a][k]):
                return False
        if specs[a].kind == ACTION_SPACE_DISCRETE or specs[a].kind == ACTION_SPACE_HYBRID:
            var m = len(res.action_masks[a])
            if m > 0:
                if m != specs[a].num_discrete:
                    return False
                if not (res.terminated[a] or res.truncated[a]):
                    var any_ok = False
                    for j in range(m):
                        if res.action_masks[a][j]:
                            any_ok = True
                    if not any_ok:
                        return False
    if check_zero_sum and abs(rew_sum) > Float32(1.0e-4):
        zero_sum_ok = False
    return True


def _multi_obs_equal(a: List[List[Float32]], b: List[List[Float32]]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if not _obs_equal(a[i], b[i]):
            return False
    return True


def verify_multi_agent_env[M: MultiAgentEnv](
    mut env: M,
    seeds: Int = 8,
    check_zero_sum: Bool = False,
) -> MultiAgentVerifyReport:
    """Automated verification gate for `MultiAgentEnv`: validates `ActionSpec` bounds,
    observation/reward/mask finiteness, simultaneous `step_joint` determinism, turn-based
    `step_aec` determinism, continuous action stepping (when applicable), and optional
    zero-sum reward conservation."""
    var n_agents = env.num_agents()
    var rep = MultiAgentVerifyReport(n_agents)
    var n_seeds = max(2, seeds)
    rep.seeds_tested = n_seeds

    if n_agents < 1:
        rep.action_spec_ok = False
        rep.issues.append("invalid_num_agents")
        rep.passed = False
        return rep^

    # Gate 1: ActionSpec validity per agent
    var specs = List[ActionSpec](capacity=n_agents)
    var has_continuous = False
    for a in range(n_agents):
        var sp = env.action_spec(a)
        if (
            sp.kind != ACTION_SPACE_DISCRETE
            and sp.kind != ACTION_SPACE_CONTINUOUS
            and sp.kind != ACTION_SPACE_HYBRID
        ):
            rep.action_spec_ok = False
        if sp.kind == ACTION_SPACE_DISCRETE or sp.kind == ACTION_SPACE_HYBRID:
            if sp.num_discrete < 1:
                rep.action_spec_ok = False
        if sp.kind == ACTION_SPACE_CONTINUOUS or sp.kind == ACTION_SPACE_HYBRID:
            has_continuous = True
            if (
                sp.continuous_dim < 1
                or len(sp.low) != sp.continuous_dim
                or len(sp.high) != sp.continuous_dim
            ):
                rep.action_spec_ok = False
            else:
                for d in range(sp.continuous_dim):
                    if not isfinite(sp.low[d]) or not isfinite(sp.high[d]) or sp.low[d] > sp.high[d]:
                        rep.action_spec_ok = False
        specs.append(sp^)

    if not rep.action_spec_ok:
        rep.issues.append("invalid_action_spec")

    # Gate 2: Joint stepping determinism, bounds & optional zero-sum conservation
    var total_joint_steps = 0
    for si in range(n_seeds):
        var seed_u = UInt64(5000 + si * 53)
        var sa = env.reset_multi(seed_u)
        if not _check_multi_step_bounds(sa, n_agents, specs, False, rep.zero_sum_ok):
            rep.bounds_ok = False
        var rew_a = List[Float32](length=n_agents, fill=Float32(0.0))
        var steps_a = 0
        for k in range(24):
            if sa.all_done():
                break
            var acts = List[Int](capacity=n_agents)
            for a in range(n_agents):
                var na = max(1, specs[a].num_discrete)
                acts.append(_pick_masked_det_action(k + a, sa.action_masks[a], na))
            sa = env.step_joint(acts)
            steps_a += 1
            for a in range(n_agents):
                if a < len(sa.rewards):
                    rew_a[a] += sa.rewards[a]
            if not _check_multi_step_bounds(sa, n_agents, specs, check_zero_sum, rep.zero_sum_ok):
                rep.bounds_ok = False
        total_joint_steps += steps_a

        var sb = env.reset_multi(seed_u)
        var rew_b = List[Float32](length=n_agents, fill=Float32(0.0))
        for k in range(24):
            if sb.all_done():
                break
            var acts = List[Int](capacity=n_agents)
            for a in range(n_agents):
                var na = max(1, specs[a].num_discrete)
                acts.append(_pick_masked_det_action(k + a, sb.action_masks[a], na))
            sb = env.step_joint(acts)
            for a in range(n_agents):
                if a < len(sb.rewards):
                    rew_b[a] += sb.rewards[a]
        if not _multi_obs_equal(sa.observations, sb.observations) or sa.winner != sb.winner:
            rep.joint_determinism_ok = False
        for a in range(n_agents):
            if abs(rew_a[a] - rew_b[a]) > Float32(1.0e-5):
                rep.joint_determinism_ok = False

    rep.mean_joint_steps = Float32(total_joint_steps) / Float32(n_seeds)

    # Gate 3: Turn-based AEC stepping determinism & bounds
    for si in range(min(4, n_seeds)):
        var seed_u = UInt64(9000 + si * 41)
        var ea = env.reset_multi(seed_u)
        var rewa = List[Float32](length=n_agents, fill=Float32(0.0))
        for k in range(24):
            if ea.all_done():
                break
            var ag = ea.active_agent if (ea.active_agent >= 0 and ea.active_agent < n_agents) else (k % n_agents)
            var na = max(1, specs[ag].num_discrete)
            var act = _pick_masked_det_action(k, ea.action_masks[ag], na)
            ea = env.step_aec(ag, act)
            for a in range(n_agents):
                if a < len(ea.rewards):
                    rewa[a] += ea.rewards[a]
            if not _check_multi_step_bounds(ea, n_agents, specs, check_zero_sum, rep.zero_sum_ok):
                rep.bounds_ok = False

        var eb = env.reset_multi(seed_u)
        var rewb = List[Float32](length=n_agents, fill=Float32(0.0))
        for k in range(24):
            if eb.all_done():
                break
            var ag = eb.active_agent if (eb.active_agent >= 0 and eb.active_agent < n_agents) else (k % n_agents)
            var na = max(1, specs[ag].num_discrete)
            var act = _pick_masked_det_action(k, eb.action_masks[ag], na)
            eb = env.step_aec(ag, act)
            for a in range(n_agents):
                if a < len(eb.rewards):
                    rewb[a] += eb.rewards[a]
        if not _multi_obs_equal(ea.observations, eb.observations):
            rep.aec_determinism_ok = False
        for a in range(n_agents):
            if abs(rewa[a] - rewb[a]) > Float32(1.0e-5):
                rep.aec_determinism_ok = False

    # Gate 4: Continuous stepping check when any agent exposes continuous/hybrid ActionSpec
    if has_continuous:
        var ca = env.reset_multi(UInt64(13579))
        for k in range(12):
            if ca.all_done():
                break
            var ag = k % n_agents
            var cdim = max(1, specs[ag].continuous_dim)
            var vec = List[Float32](capacity=cdim)
            for d in range(cdim):
                var lo = specs[ag].low[d] if d < len(specs[ag].low) else Float32(-1.0)
                var hi = specs[ag].high[d] if d < len(specs[ag].high) else Float32(1.0)
                var frac = Float32(((k + d) % 5)) * Float32(0.25)
                vec.append(lo + (hi - lo) * frac)
            ca = env.step_continuous(ag, vec)
            if not _check_multi_step_bounds(ca, n_agents, specs, check_zero_sum, rep.zero_sum_ok):
                rep.continuous_ok = False
        var cb = env.reset_multi(UInt64(13579))
        for k in range(12):
            if cb.all_done():
                break
            var ag = k % n_agents
            var cdim = max(1, specs[ag].continuous_dim)
            var vec = List[Float32](capacity=cdim)
            for d in range(cdim):
                var lo = specs[ag].low[d] if d < len(specs[ag].low) else Float32(-1.0)
                var hi = specs[ag].high[d] if d < len(specs[ag].high) else Float32(1.0)
                var frac = Float32(((k + d) % 5)) * Float32(0.25)
                vec.append(lo + (hi - lo) * frac)
            cb = env.step_continuous(ag, vec)
        if not _multi_obs_equal(ca.observations, cb.observations):
            rep.continuous_ok = False

    if not rep.bounds_ok:
        rep.issues.append("multi_agent_bounds_violation")
    if not rep.joint_determinism_ok:
        rep.issues.append("joint_nondeterministic")
    if not rep.aec_determinism_ok:
        rep.issues.append("aec_nondeterministic")
    if not rep.continuous_ok:
        rep.issues.append("continuous_step_invalid")
    if check_zero_sum and not rep.zero_sum_ok:
        rep.issues.append("zero_sum_reward_violation")

    rep.passed = len(rep.issues) == 0
    return rep^
