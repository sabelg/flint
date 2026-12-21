"""Pure-Mojo AI Practice Policies & Headless Arena (`flint.ai.arena`).

100% Pure Mojo 1.2 adaptation of *HKUDS/Game-Anything* / AGX AI Practice (MIT License):
  - `TabularQPolicy`: online epsilon-greedy tabular Q-learning trained directly on any `AgentEnv`.
  - `select_rollout_action`: Monte-Carlo Lookahead / Expectimax planner using value-cloned `AgentEnv`s.
  - `run_arena_benchmark`: head-to-head headless tournament comparing `random`, `q_learning`,
    `mc_lookahead`, and `heuristic` policies across deterministic seeds in milliseconds.
"""
from std.atomic import Atomic, Ordering
from std.collections import List
from std.math import abs, exp, log, max, min, sqrt

from flint.core.jobs import JobPool, run_parallel_ctx
from flint.core.memory import MEM_ENTITIES, global_flint_heap
from flint.app.engine_app import EngineApp
from flint.ai.agent_env import (
    AgentEnv,
    EnvMeta,
    EnvStepResult,
    GAME_STATE_FINISHED,
    GAME_STATE_PAUSED,
    GAME_STATE_PLAYING,
    GAME_STATE_READY,
    MultiAgentEnv,
    MultiAgentStepResult,
    env_rand_f32,
    env_rand_int,
)


struct PolicyStats(Copyable, Movable):
    var policy_name: String
    var episodes: Int
    var win_rate: Float32
    var mean_reward: Float32
    var mean_steps: Float32
    var mean_score: Float32

    def __init__(out self, policy_name: String = "policy"):
        self.policy_name = policy_name
        self.episodes = 0
        self.win_rate = Float32(0.0)
        self.mean_reward = Float32(0.0)
        self.mean_steps = Float32(0.0)
        self.mean_score = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self.policy_name = copy.policy_name
        self.episodes = copy.episodes
        self.win_rate = copy.win_rate
        self.mean_reward = copy.mean_reward
        self.mean_steps = copy.mean_steps
        self.mean_score = copy.mean_score


struct ArenaReport(Copyable, Movable):
    var env_id: String
    var policies: List[PolicyStats]

    def __init__(out self, env_id: String = ""):
        self.env_id = env_id
        self.policies = List[PolicyStats]()

    def __init__(out self, *, copy: Self):
        self.env_id = copy.env_id
        self.policies = copy.policies.copy()


def _action_is_allowed(action: Int, action_mask: List[Bool]) -> Bool:
    if len(action_mask) == 0:
        return True
    if action < 0 or action >= len(action_mask):
        return False
    return action_mask[action]


def sample_masked_action(mut rng: UInt64, action_mask: List[Bool], n_actions: Int) -> Int:
    """Uniformly samples a legal action permitted by `action_mask` (falls back to `[0, n_actions)` if empty)."""
    var valid = List[Int](capacity=max(1, n_actions))
    for a in range(max(1, n_actions)):
        if _action_is_allowed(a, action_mask):
            valid.append(a)
    if len(valid) > 0:
        return valid[env_rand_int(rng, 0, len(valid))]
    return env_rand_int(rng, 0, max(1, n_actions))


def _first_valid_action(action_mask: List[Bool], n_actions: Int) -> Int:
    for a in range(max(1, n_actions)):
        if _action_is_allowed(a, action_mask):
            return a
    return 0


# ---------------------------------------------------------------------------
# 1. Tabular Q-Learning Policy
# ---------------------------------------------------------------------------

struct TabularQPolicy(Copyable, Movable):
    var num_buckets: Int
    var num_actions: Int
    var alpha: Float32
    var gamma: Float32
    var q_table: List[Float32]

    def __init__(
        out self,
        num_buckets: Int = 36,
        num_actions: Int = 4,
        alpha: Float32 = 0.25,
        gamma: Float32 = 0.92,
    ):
        self.num_buckets = max(1, num_buckets)
        self.num_actions = max(1, num_actions)
        self.alpha = alpha
        self.gamma = gamma
        self.q_table = List[Float32](length=self.num_buckets * self.num_actions, fill=Float32(0.0))

    def __init__(out self, *, copy: Self):
        self.num_buckets = copy.num_buckets
        self.num_actions = copy.num_actions
        self.alpha = copy.alpha
        self.gamma = copy.gamma
        self.q_table = copy.q_table.copy()

    def _idx(self, bucket: Int, action: Int) -> Int:
        var b = max(0, min(self.num_buckets - 1, bucket))
        var a = max(0, min(self.num_actions - 1, action))
        return b * self.num_actions + a

    def best_action(self, bucket: Int, action_mask: List[Bool] = List[Bool]()) -> Int:
        var best_a = -1
        var best_q = Float32(-1e30)
        for a in range(self.num_actions):
            if not _action_is_allowed(a, action_mask):
                continue
            var q = self.q_table[self._idx(bucket, a)]
            if best_a < 0 or q > best_q:
                best_q = q
                best_a = a
        if best_a < 0:
            return 0
        return best_a

    def max_q(self, bucket: Int, action_mask: List[Bool] = List[Bool]()) -> Float32:
        return self.q_table[self._idx(bucket, self.best_action(bucket, action_mask))]

    def train[E: AgentEnv](mut self, mut env: E, episodes: Int = 200, base_seed: UInt64 = 100):
        var rng = UInt64(0x91E10DA5C79E7B1D) ^ base_seed
        for ep in range(episodes):
            var eps = Float32(0.05) + Float32(0.45) * (Float32(episodes - ep) / Float32(max(1, episodes)))
            var st = env.replay(base_seed + UInt64(ep * 19 + 7))
            for _ in range(120):
                if st.is_done():
                    break
                var s_b = env.state_bucket()
                var act: Int
                if env_rand_f32(rng) < eps:
                    act = sample_masked_action(rng, st.action_mask, self.num_actions)
                else:
                    act = self.best_action(s_b, st.action_mask)
                st = env.step(act)
                var next_q = Float32(0.0) if st.terminated else self.max_q(env.state_bucket(), st.action_mask)
                var idx = self._idx(s_b, act)
                var td = st.reward + self.gamma * next_q - self.q_table[idx]
                self.q_table[idx] += self.alpha * td


# ---------------------------------------------------------------------------
# 2. Monte-Carlo Lookahead / Expectimax Search Policy
# ---------------------------------------------------------------------------

def select_rollout_action[E: AgentEnv](
    env: E,
    horizon: Int = 4,
    rollouts_per_action: Int = 4,
    seed: UInt64 = 1,
    action_mask: List[Bool] = List[Bool](),
) -> Int:
    """Clones `env` per legal candidate action and selects the action with highest average return."""
    var m = env.meta()
    var n_act = m.action_count
    var best_act = _first_valid_action(action_mask, n_act)
    var best_val = Float32(-1e30)
    var rng = seed ^ UInt64(0x55AA55AA11223344)

    for a in range(n_act):
        if not _action_is_allowed(a, action_mask):
            continue
        var sum_ret = Float32(0.0)
        for _ in range(max(1, rollouts_per_action)):
            var sim = env.copy()
            var r = sim.step(a)
            var ret = r.reward
            var gamma = Float32(0.95)
            for _ in range(max(0, horizon - 1)):
                if r.is_done():
                    break
                var next_a = sample_masked_action(rng, r.action_mask, n_act)
                r = sim.step(next_a)
                ret += gamma * r.reward
                gamma *= Float32(0.95)
            sum_ret += ret
        var mean_ret = sum_ret / Float32(max(1, rollouts_per_action))
        if mean_ret > best_val:
            best_val = mean_ret
            best_act = a
    return best_act


# ---------------------------------------------------------------------------
# 3. Head-to-Head Multi-Policy Arena Benchmark
# ---------------------------------------------------------------------------

def run_arena_benchmark[E: AgentEnv](
    mut env: E,
    eval_episodes: Int = 20,
    q_train_episodes: Int = 200,
) -> ArenaReport:
    """Trains Tabular Q-learning and benchmarks `random`, `q_learning`, `mc_lookahead`, and `heuristic`."""
    var m = env.meta()
    var rep = ArenaReport(m.id)
    var n_ep = max(4, eval_episodes)

    # Train Tabular Q policy on disjoint training seeds
    var q_pol = TabularQPolicy(env.num_state_buckets(), m.action_count)
    q_pol.train(env, episodes=max(20, q_train_episodes), base_seed=UInt64(50000))

    var names = ["random", "q_learning", "mc_lookahead", "heuristic"]
    for pi in range(4):
        var st_out = PolicyStats(names[pi])
        st_out.episodes = n_ep
        var wins = 0
        var rew_sum = Float32(0.0)
        var step_sum = 0
        var score_sum = Float32(0.0)
        var rng = UInt64(0xBEEF0001 + pi * 997)

        for ei in range(n_ep):
            var seed_u = UInt64(9000 + ei * 41)
            var res = env.replay(seed_u)
            var ep_rew = Float32(0.0)
            var steps = 0
            for _ in range(120):
                if res.is_done():
                    break
                var act: Int
                if pi == 0:
                    act = sample_masked_action(rng, res.action_mask, m.action_count)
                elif pi == 1:
                    act = q_pol.best_action(env.state_bucket(), res.action_mask)
                elif pi == 2:
                    act = select_rollout_action(
                        env,
                        horizon=3,
                        rollouts_per_action=3,
                        seed=seed_u + UInt64(steps),
                        action_mask=res.action_mask,
                    )
                else:
                    act = env.heuristic_action()
                    if not _action_is_allowed(act, res.action_mask):
                        act = _first_valid_action(res.action_mask, m.action_count)
                res = env.step(act)
                ep_rew += res.reward
                steps += 1
            if res.won:
                wins += 1
            rew_sum += ep_rew
            step_sum += steps
            score_sum += res.score

        st_out.win_rate = Float32(wins) / Float32(n_ep)
        st_out.mean_reward = rew_sum / Float32(n_ep)
        st_out.mean_steps = Float32(step_sum) / Float32(n_ep)
        st_out.mean_score = score_sum / Float32(n_ep)
        rep.policies.append(st_out^)

    return rep^


# ---------------------------------------------------------------------------
# 4. UCT-Guided Masked Rollout Planner
# ---------------------------------------------------------------------------

def select_uct_rollout_action[E: AgentEnv](
    env: E,
    budget_rollouts: Int = 24,
    horizon: Int = 5,
    exploration_c: Float32 = 1.414,
    seed: UInt64 = 1,
    action_mask: List[Bool] = List[Bool](),
) -> Int:
    """Upper-Confidence-Bound (UCT) tree-bandit rollout planner strictly enforcing `action_mask`."""
    var m = env.meta()
    var n_act = max(1, m.action_count)
    var visits = List[Int](length=n_act, fill=0)
    var val_sum = List[Float32](length=n_act, fill=Float32(0.0))
    var rng = seed ^ UInt64(0xC0FFEE123456789A)
    var total_visits = 0
    var budget = max(n_act, budget_rollouts)

    for _ in range(budget):
        var chosen = -1
        var best_ucb = Float32(-1.0e30)
        for a in range(n_act):
            if not _action_is_allowed(a, action_mask):
                continue
            if visits[a] == 0:
                chosen = a
                break
            var mean_v = val_sum[a] / Float32(visits[a])
            var bonus = exploration_c * sqrt(log(Float32(max(1, total_visits))) / Float32(visits[a]))
            var ucb = mean_v + bonus
            if ucb > best_ucb:
                best_ucb = ucb
                chosen = a
        if chosen < 0:
            break
        var sim = env.copy()
        var r = sim.step(chosen)
        var ret = r.reward
        var gamma = Float32(0.95)
        for _ in range(max(0, horizon - 1)):
            if r.is_done():
                break
            var na = sample_masked_action(rng, r.action_mask, n_act)
            r = sim.step(na)
            ret += gamma * r.reward
            gamma *= Float32(0.95)
        visits[chosen] += 1
        val_sum[chosen] += ret
        total_visits += 1

    var best_a = _first_valid_action(action_mask, n_act)
    var best_mean = Float32(-1.0e30)
    for a in range(n_act):
        if visits[a] > 0:
            var mean_v = val_sum[a] / Float32(visits[a])
            if mean_v > best_mean:
                best_mean = mean_v
                best_a = a
    return best_a


# ---------------------------------------------------------------------------
# 5. JobPool-Vectorized Parallel Rollout Runner (`VecAgentEnv`)
# ---------------------------------------------------------------------------

struct VecRolloutBatch(Copyable, Movable):
    """Flat batched rollout output from `VecAgentEnv.step_batch`."""
    var num_envs: Int
    var obs_dim: Int
    var obs: List[Float32]        # [num_envs * obs_dim]
    var final_obs: List[Float32]  # [num_envs * obs_dim] pre-reset obs for time-limit V(s_T) bootstrap (#088)
    var rewards: List[Float32]    # [num_envs]
    var dones: List[Bool]         # [num_envs] terminated or truncated
    var terminateds: List[Bool]   # [num_envs] true absorbing terminal state
    var truncateds: List[Bool]    # [num_envs] horizon/time-limit truncation (bootstrap V(s_T))
    var wins: List[Bool]          # [num_envs]
    var masks: List[List[Bool]]   # per-env legal action mask

    def __init__(out self, num_envs: Int = 0, obs_dim: Int = 0):
        self.num_envs = max(0, num_envs)
        self.obs_dim = max(0, obs_dim)
        self.obs = List[Float32](length=self.num_envs * self.obs_dim, fill=Float32(0.0))
        self.final_obs = List[Float32](length=self.num_envs * self.obs_dim, fill=Float32(0.0))
        self.rewards = List[Float32](length=self.num_envs, fill=Float32(0.0))
        self.dones = List[Bool](length=self.num_envs, fill=False)
        self.terminateds = List[Bool](length=self.num_envs, fill=False)
        self.truncateds = List[Bool](length=self.num_envs, fill=False)
        self.wins = List[Bool](length=self.num_envs, fill=False)
        self.masks = List[List[Bool]](capacity=self.num_envs)
        for _ in range(self.num_envs):
            self.masks.append(List[Bool]())


@fieldwise_init
struct _VecStepCtx[E: AgentEnv](Movable):
    var envs_ptr: Int
    var actions_ptr: Int
    var results_ptr: Int
    var final_obs_ptr: Int
    var seeds_ptr: Int
    var auto_reset: Bool


def _vec_step_worker[E: AgentEnv](ctx_addr: Int, env_idx: Int):
    ref ctx = Pointer[_VecStepCtx[E], origin=MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref envs = Pointer[List[E], origin=MutAnyOrigin](unsafe_from_address=ctx.envs_ptr)[unsafe_offset=0]
    ref actions = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.actions_ptr)[unsafe_offset=0]
    ref results = Pointer[List[EnvStepResult], origin=MutAnyOrigin](unsafe_from_address=ctx.results_ptr)[unsafe_offset=0]
    ref final_obs = Pointer[List[List[Float32]], origin=MutAnyOrigin](unsafe_from_address=ctx.final_obs_ptr)[unsafe_offset=0]
    ref seeds = Pointer[List[UInt64], origin=MutAnyOrigin](unsafe_from_address=ctx.seeds_ptr)[unsafe_offset=0]
    var act = actions[env_idx]
    var res = envs[env_idx].step(act)
    final_obs[env_idx] = res.observation.copy()
    if ctx.auto_reset and res.is_done():
        seeds[env_idx] += UInt64(1315423911)
        var reset_r = envs[env_idx].replay(seeds[env_idx])
        # Keep terminal reward/done/terminated/truncated/win while exposing fresh reset observation & mask
        res.observation = reset_r.observation.copy()
        res.action_mask = reset_r.action_mask.copy()
    results[env_idx] = res^


struct VecAgentEnv[E: AgentEnv](Copyable, Movable):
    """`JobPool`-vectorized parallel rollout runner stepping `N` independent `AgentEnv`
    instances concurrently across CPU worker threads."""
    var envs: List[Self.E]
    var seeds: List[UInt64]
    var obs_dim: Int
    var action_count: Int
    var total_steps: Int

    @staticmethod
    def from_envs(var envs: List[Self.E], base_seed: UInt64 = 1000) -> VecAgentEnv[Self.E]:
        """Constructs a `VecAgentEnv` from pre-built isolated `AgentEnv` instances (e.g. distinct
        per-worker `EngineAppEnvAdapter`s with disjoint `EngineApp` worlds, `#088`)."""
        var out = VecAgentEnv[Self.E]()
        var n = len(envs)
        if n == 0:
            return out^
        var m = envs[0].meta()
        out.obs_dim = max(1, m.obs_dim)
        out.action_count = max(1, m.action_count)
        out.envs = envs^
        out.seeds = List[UInt64](capacity=n)
        for i in range(n):
            var s = base_seed + UInt64(i * 97 + 13)
            _ = out.envs[i].replay(s)
            out.seeds.append(s)
        return out^

    def __init__(out self):
        self.envs = List[Self.E]()
        self.seeds = List[UInt64]()
        self.obs_dim = 1
        self.action_count = 1
        self.total_steps = 0

    def __init__(out self, template_env: Self.E, num_envs: Int = 8, base_seed: UInt64 = 1000):
        var n = max(1, num_envs)
        var m = template_env.meta()
        self.obs_dim = max(1, m.obs_dim)
        self.action_count = max(1, m.action_count)
        self.envs = List[Self.E](capacity=n)
        self.seeds = List[UInt64](capacity=n)
        for i in range(n):
            var e = template_env.copy()
            var s = base_seed + UInt64(i * 97 + 13)
            _ = e.replay(s)
            self.envs.append(e^)
            self.seeds.append(s)
        self.total_steps = 0

    def num_envs(self) -> Int:
        return len(self.envs)

    def reset_all(mut self, base_seed: UInt64) -> VecRolloutBatch:
        var n = len(self.envs)
        var batch = VecRolloutBatch(n, self.obs_dim)
        for i in range(n):
            self.seeds[i] = base_seed + UInt64(i * 97 + 13)
            var r = self.envs[i].replay(self.seeds[i])
            for d in range(min(self.obs_dim, len(r.observation))):
                batch.obs[i * self.obs_dim + d] = r.observation[d]
            batch.masks[i] = r.action_mask.copy()
        return batch^

    def step_batch(
        mut self,
        actions: List[Int],
        pool_address: Int = 0,
        auto_reset: Bool = True,
    ) -> VecRolloutBatch:
        """Steps all `N` environments (in parallel via `JobPool` when `pool_address != 0`)
        and packs observations, rewards, dones, wins, and legal masks into `VecRolloutBatch`."""
        var n = len(self.envs)
        var safe_acts = List[Int](capacity=n)
        for i in range(n):
            safe_acts.append(actions[i] if i < len(actions) else 0)
        var step_res = List[EnvStepResult](capacity=n)
        var final_obs_list = List[List[Float32]](capacity=n)
        for _ in range(n):
            step_res.append(EnvStepResult())
            final_obs_list.append(List[Float32]())

        var ctx = _VecStepCtx[Self.E](
            Int(Pointer(to=self.envs)),
            Int(Pointer(to=safe_acts)),
            Int(Pointer(to=step_res)),
            Int(Pointer(to=final_obs_list)),
            Int(Pointer(to=self.seeds)),
            auto_reset,
        )
        if pool_address != 0 and n >= 2:
            ref pool = Pointer[JobPool, origin=MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
            run_parallel_ctx(pool, n, ctx, _vec_step_worker[Self.E])
        else:
            for i in range(n):
                _vec_step_worker[Self.E](Int(Pointer(to=ctx)), i)
        _ = len(safe_acts)
        _ = len(final_obs_list)

        var batch = VecRolloutBatch(n, self.obs_dim)
        for i in range(n):
            ref r = step_res[i]
            for d in range(min(self.obs_dim, len(r.observation))):
                batch.obs[i * self.obs_dim + d] = r.observation[d]
            ref fobs = final_obs_list[i]
            for d in range(min(self.obs_dim, len(fobs))):
                batch.final_obs[i * self.obs_dim + d] = fobs[d]
            batch.rewards[i] = r.reward
            batch.dones[i] = r.is_done()
            batch.terminateds[i] = r.terminated
            batch.truncateds[i] = r.truncated and (not r.terminated)
            batch.wins[i] = r.won
            batch.masks[i] = r.action_mask.copy()
        self.total_steps += n
        return batch^


# ---------------------------------------------------------------------------
# 6. Elo / Glicko Self-Play League & Matchmaking
# ---------------------------------------------------------------------------

@fieldwise_init
struct LeaguePlayer(Copyable, Movable):
    var name: String
    var strategy_id: Int
    var elo: Float64
    var glicko_rating: Float64
    var glicko_rd: Float64
    var wins: Int
    var losses: Int
    var draws: Int

    def __init__(out self, name: String = "agent", strategy_id: Int = 0, elo: Float64 = 1200.0):
        self.name = name
        self.strategy_id = strategy_id
        self.elo = elo
        self.glicko_rating = elo
        self.glicko_rd = 350.0
        self.wins = 0
        self.losses = 0
        self.draws = 0


def elo_expected_score(rating_a: Float64, rating_b: Float64) -> Float64:
    var diff = (rating_b - rating_a) / 400.0
    # 10^diff = exp(diff * ln(10))
    return 1.0 / (1.0 + exp(diff * 2.302585092994046))


def update_elo_glicko(
    mut a: LeaguePlayer,
    mut b: LeaguePlayer,
    score_a: Float64,
    k_factor: Float64 = 32.0,
):
    """Updates both Elo and Glicko-1 (rating + RD uncertainty reduction) for a match outcome
    `score_a in {1.0 (A wins), 0.5 (draw), 0.0 (B wins)}`."""
    var ea = elo_expected_score(a.elo, b.elo)
    var eb = 1.0 - ea
    var score_b = 1.0 - score_a
    a.elo += k_factor * (score_a - ea)
    b.elo += k_factor * (score_b - eb)

    # Glicko-1 update: q = ln(10) / 400
    comptime _GLICKO_Q: Float64 = 0.005756462732485114
    comptime _PI2: Float64 = 9.869604401089358
    var g_b = 1.0 / sqrt(1.0 + 3.0 * _GLICKO_Q * _GLICKO_Q * b.glicko_rd * b.glicko_rd / _PI2)
    var g_a = 1.0 / sqrt(1.0 + 3.0 * _GLICKO_Q * _GLICKO_Q * a.glicko_rd * a.glicko_rd / _PI2)
    var e_ga = 1.0 / (1.0 + exp(-g_b * (a.glicko_rating - b.glicko_rating) * _GLICKO_Q))
    var e_gb = 1.0 / (1.0 + exp(-g_a * (b.glicko_rating - a.glicko_rating) * _GLICKO_Q))
    var d2_a_inv = _GLICKO_Q * _GLICKO_Q * g_b * g_b * e_ga * (1.0 - e_ga)
    var d2_b_inv = _GLICKO_Q * _GLICKO_Q * g_a * g_a * e_gb * (1.0 - e_gb)
    var inv_rd2_a = (1.0 / max(100.0, a.glicko_rd * a.glicko_rd)) + d2_a_inv
    var inv_rd2_b = (1.0 / max(100.0, b.glicko_rd * b.glicko_rd)) + d2_b_inv
    a.glicko_rating += (_GLICKO_Q / inv_rd2_a) * g_b * (score_a - e_ga)
    b.glicko_rating += (_GLICKO_Q / inv_rd2_b) * g_a * (score_b - e_gb)
    a.glicko_rd = max(30.0, sqrt(1.0 / inv_rd2_a))
    b.glicko_rd = max(30.0, sqrt(1.0 / inv_rd2_b))

    if score_a > 0.75:
        a.wins += 1
        b.losses += 1
    elif score_a < 0.25:
        b.wins += 1
        a.losses += 1
    else:
        a.draws += 1
        b.draws += 1


struct SelfPlayLeague(Copyable, Movable):
    """Self-play matchmaking & Elo/Glicko league manager for multi-agent opponent pools."""
    var players: List[LeaguePlayer]
    var matches_played: Int
    var rng: UInt64

    def __init__(out self, seed: UInt64 = 2026):
        self.players = List[LeaguePlayer]()
        self.matches_played = 0
        self.rng = seed ^ UInt64(0x1EA60E2026)

    def register_player(mut self, name: String, strategy_id: Int, initial_elo: Float64 = 1200.0) -> Int:
        var idx = len(self.players)
        self.players.append(LeaguePlayer(name, strategy_id, initial_elo))
        return idx

    def select_matchmaking_pair(mut self, focal_idx: Int) -> Tuple[Int, Int]:
        """Prioritized fictitious self-play (PFSP) matchmaking selecting the closest-rated
        opponent to `focal_idx` with light exploration jitter."""
        var n = len(self.players)
        if n < 2:
            return (0, 0)
        var a = max(0, min(n - 1, focal_idx))
        var best_b = (a + 1) % n
        var best_score = Float64(1.0e30)
        for b in range(n):
            if b == a:
                continue
            var gap = abs(self.players[a].elo - self.players[b].elo)
            var jitter = Float64(env_rand_f32(self.rng)) * 40.0
            var sc = gap + jitter
            if sc < best_score:
                best_score = sc
                best_b = b
        return (a, best_b)

    def record_match(mut self, idx_a: Int, idx_b: Int, score_a: Float64, k_factor: Float64 = 32.0):
        var n = len(self.players)
        if idx_a < 0 or idx_a >= n or idx_b < 0 or idx_b >= n or idx_a == idx_b:
            return
        var pa = self.players[idx_a].copy()
        var pb = self.players[idx_b].copy()
        update_elo_glicko(pa, pb, score_a, k_factor)
        self.players[idx_a] = pa^
        self.players[idx_b] = pb^
        self.matches_played += 1

    def select_matchmaking_batch(mut self, focal_idx: Int, num_envs: Int) -> List[Int]:
        """Selects `num_envs` Elo-matched opponent indices for vectorized multi-env self-play."""
        var out = List[Int](capacity=max(1, num_envs))
        for _ in range(max(1, num_envs)):
            var pair = self.select_matchmaking_pair(focal_idx)
            out.append(pair[1] if pair[0] == focal_idx else pair[0])
        return out^

    def record_match_batch(
        mut self,
        focal_idx: Int,
        opp_indices: List[Int],
        focal_scores: List[Float64],
        k_factor: Float64 = 32.0,
    ):
        """Records a batch of completed multi-env self-play outcomes in one sweep."""
        var n = min(len(opp_indices), len(focal_scores))
        for i in range(n):
            self.record_match(focal_idx, opp_indices[i], focal_scores[i], k_factor)

    def leader_index(self) -> Int:
        var best = 0
        for i in range(1, len(self.players)):
            if self.players[i].elo > self.players[best].elo:
                best = i
        return best

    def run_duel_tournament[M: MultiAgentEnv](
        mut self,
        mut env: M,
        rounds: Int = 12,
        base_seed: UInt64 = 7000,
    ):
        """Runs a self-play league tournament over `MultiAgentEnv` using built-in strategy IDs:
        0=random_masked, 1=aggressive_striker (advance + heavy/light), 2=passive_retreat."""
        var n = len(self.players)
        if n < 2:
            return
        for r_i in range(max(1, rounds)):
            var pair = self.select_matchmaking_pair(r_i % n)
            var ia = pair[0]
            var ib = pair[1]
            var st = env.reset_multi(base_seed + UInt64(r_i * 53 + 7))
            var strat_a = self.players[ia].strategy_id
            var strat_b = self.players[ib].strategy_id
            for _ in range(60):
                if st.all_done():
                    break
                var acts = List[Int](capacity=2)
                for p in range(2):
                    var sid = strat_a if p == 0 else strat_b
                    ref mask = st.action_masks[p]
                    var act: Int
                    if sid == 1:
                        # Aggressive striker: close distance, prefer heavy strike when unmasked, else light
                        var rel_d = abs(st.observations[p][3]) if len(st.observations[p]) >= 4 else Float32(1.0)
                        if rel_d > Float32(0.45):
                            act = 0
                        elif len(mask) > 3 and mask[3]:
                            act = 3
                        else:
                            act = 2
                    elif sid == 2:
                        act = 1
                    else:
                        act = sample_masked_action(self.rng, mask, max(1, len(mask)))
                    acts.append(act)
                st = env.step_joint(acts)
            var sc_a = 0.5
            if st.winner == 0:
                sc_a = 1.0
            elif st.winner == 1:
                sc_a = 0.0
            self.record_match(ia, ib, sc_a)

    def run_hybrid_duel_tournament[M: MultiAgentEnv](
        mut self,
        mut env: M,
        rounds: Int = 12,
        base_seed: UInt64 = 7100,
    ):
        """Runs a joint discrete+continuous self-play league tournament exercising
        `MultiAgentEnv.step_hybrid(discrete_actions, continuous_actions)` with Elo/Glicko updates."""
        var n = len(self.players)
        if n < 2:
            return
        for r_i in range(max(1, rounds)):
            var pair = self.select_matchmaking_pair(r_i % n)
            var ia = pair[0]
            var ib = pair[1]
            var st = env.reset_multi(base_seed + UInt64(r_i * 59 + 11))
            var strat_a = self.players[ia].strategy_id
            var strat_b = self.players[ib].strategy_id
            for _ in range(60):
                if st.all_done():
                    break
                var disc_acts = List[Int](capacity=2)
                var cont_acts = List[List[Float32]](capacity=2)
                for p in range(2):
                    var sid = strat_a if p == 0 else strat_b
                    ref mask = st.action_masks[p]
                    var spec = env.action_spec(p)
                    var cdim = max(2, spec.continuous_dim)
                    var cvec = List[Float32](length=cdim, fill=Float32(0.0))
                    var act: Int
                    var rel_dx = st.observations[p][3] if len(st.observations[p]) >= 4 else Float32(1.0)
                    var dir_sign = Float32(1.0) if rel_dx >= Float32(0.0) else Float32(-1.0)
                    if sid == 1:
                        # Aggressive hybrid striker: close with continuous micro-lunge & full power strike
                        var rel_d = abs(rel_dx)
                        if rel_d > Float32(0.45):
                            act = 0
                            cvec[0] = dir_sign * Float32(0.9)
                            cvec[1] = Float32(0.5)
                        elif len(mask) > 3 and mask[3]:
                            act = 3
                            cvec[0] = dir_sign * Float32(0.4)
                            cvec[1] = Float32(1.0)
                        else:
                            act = 2
                            cvec[0] = dir_sign * Float32(0.3)
                            cvec[1] = Float32(0.85)
                    elif sid == 2:
                        act = 1
                        cvec[0] = -dir_sign * Float32(0.7)
                        cvec[1] = Float32(-0.5)
                    else:
                        act = sample_masked_action(self.rng, mask, max(1, len(mask)))
                        for ci in range(cdim):
                            cvec[ci] = env_rand_f32(self.rng) * Float32(2.0) - Float32(1.0)
                    disc_acts.append(act)
                    cont_acts.append(cvec^)
                st = env.step_hybrid(disc_acts, cont_acts)
            var sc_a = 0.5
            if st.winner == 0:
                sc_a = 1.0
            elif st.winner == 1:
                sc_a = 0.0
            self.record_match(ia, ib, sc_a)


# ---------------------------------------------------------------------------
# 7. EngineApp -> AgentEnv Adapter & Batched PPO Rollout Collector (#088)
# ---------------------------------------------------------------------------

comptime EngineAppResetFn = def(app_addr: Int, user_ctx: Int, seed: UInt64) thin -> None
comptime EngineAppActionFn = def(app_addr: Int, user_ctx: Int, action: Int) thin -> None
comptime EngineAppObsFn = def(app_addr: Int, user_ctx: Int, mut obs_out: List[Float32]) thin -> None
comptime EngineAppRewardFn = def(app_addr: Int, user_ctx: Int, step_idx: Int) thin -> Tuple[Float32, Bool, Bool, Float32]
comptime EngineAppHeuristicFn = def(app_addr: Int, user_ctx: Int) thin -> Int
comptime EngineAppCloneFn = def(src_app_addr: Int, user_ctx: Int, worker_slot: Int) thin -> Int


def _default_app_reset(_app_addr: Int, _user_ctx: Int, _seed: UInt64):
    pass


def _default_app_action(_app_addr: Int, _user_ctx: Int, _action: Int):
    pass


def _default_app_obs(app_addr: Int, _user_ctx: Int, mut obs_out: List[Float32]):
    for i in range(len(obs_out)):
        obs_out[i] = Float32(0.0)
    if app_addr != 0 and len(obs_out) >= 2:
        ref app = Pointer[EngineApp, MutAnyOrigin](unsafe_from_address=app_addr)[unsafe_offset=0]
        obs_out[0] = Float32(app.world.entity_count())
        obs_out[1] = Float32(app._step_frame_counter)


def _default_app_reward(
    _app_addr: Int, _user_ctx: Int, step_idx: Int
) -> Tuple[Float32, Bool, Bool, Float32]:
    return (Float32(0.0), False, False, Float32(step_idx))


def _default_app_heuristic(_app_addr: Int, _user_ctx: Int) -> Int:
    return 0


def _default_app_clone(_src_app_addr: Int, _user_ctx: Int, _worker_slot: Int) -> Int:
    return 0


# Refcounted 64-byte atomic guard block for `EngineAppEnvAdapter`:
#   [0]: spinlock (0 = unlocked, 1 = locked)
#   [8]: refcount
#   [16]: next_worker_slot cursor
def _app_guard_alloc() -> Int:
    var heap_opt = global_flint_heap()
    if not heap_opt:
        return 0
    var addr = heap_opt.value()[unsafe_offset=0].alloc_tagged(64, MEM_ENTITIES).ptr
    if addr != 0:
        Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + 0)[unsafe_offset=0].store(Int64(0))
        Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + 8)[unsafe_offset=0].store(Int64(1))
        Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + 16)[unsafe_offset=0].store(Int64(0))
    return addr


@always_inline
def _app_guard_retain(addr: Int):
    if addr != 0:
        _ = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + 8)[unsafe_offset=0].fetch_add(Int64(1))


@always_inline
def _app_guard_release(addr: Int):
    if addr != 0:
        var prev = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + 8)[unsafe_offset=0].fetch_sub(Int64(1))
        if prev <= Int64(1):
            var heap_opt = global_flint_heap()
            if heap_opt:
                _ = heap_opt.value()[unsafe_offset=0].free(addr)


@always_inline
def _app_guard_next_slot(addr: Int) -> Int:
    if addr == 0:
        return 0
    return Int(Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + 16)[unsafe_offset=0].fetch_add(Int64(1)))


@always_inline
def _app_guard_lock(addr: Int):
    if addr == 0:
        return
    var p = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + 0)
    while True:
        var expected = Int64(0)
        if p[unsafe_offset=0].compare_exchange[success_ordering=Ordering.acquire, failure_ordering=Ordering.relaxed](expected, Int64(1)):
            return


@always_inline
def _app_guard_unlock(addr: Int):
    if addr == 0:
        return
    Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + 0)[unsafe_offset=0].store[ordering=Ordering.release](Int64(0))


struct EngineAppEnvAdapter(AgentEnv, Copyable, Movable):
    """Wraps any live `EngineApp` / ECS scene as a standard `AgentEnv` (`#088`),
    compatible with `VecAgentEnv[EngineAppEnvAdapter]`, `TabularQPolicy`, `run_arena_benchmark`,
    and `collect_batched_ppo_rollout`.
    Guards against unsynchronized `app_addr` shallow-copy aliasing across `VecAgentEnv` workers:
      - If `worker_app_addrs` or `clone_app_fn` is provided, each copied worker receives its own
        isolated `EngineApp` address (`is_shared_app = False`).
      - Otherwise, copies pointing to a shared `app_addr` serialize all `EngineApp` mutations
        through a refcounted per-app `Atomic[Int64]` spinlock (`guard_addr`, `is_shared_app = True`)
        so parallel `JobPool` rollouts never trigger data races (`#088`)."""
    var env_id: String
    var title: String
    var app_addr: Int
    var user_ctx: Int
    var obs_dim: Int
    var action_count: Int
    var fixed_dt: Float32
    var substeps: Int
    var max_steps: Int
    var state: Int
    var step_idx: Int
    var total_score: Float32
    var rng: UInt64
    var reset_fn: EngineAppResetFn
    var action_fn: EngineAppActionFn
    var obs_fn: EngineAppObsFn
    var reward_fn: EngineAppRewardFn
    var heuristic_fn: EngineAppHeuristicFn
    var clone_app_fn: EngineAppCloneFn
    var worker_app_addrs: List[Int]
    var worker_slot: Int
    var is_shared_app: Bool
    var guard_addr: Int
    var last_obs: List[Float32]

    def __init__(
        out self,
        app_addr: Int = 0,
        obs_dim: Int = 8,
        action_count: Int = 4,
        fixed_dt: Float32 = Float32(1.0 / 60.0),
        substeps: Int = 1,
        max_steps: Int = 256,
        env_id: String = "engine_app_env",
        title: String = "Flint EngineApp Env",
        user_ctx: Int = 0,
        reset_fn: EngineAppResetFn = _default_app_reset,
        action_fn: EngineAppActionFn = _default_app_action,
        obs_fn: EngineAppObsFn = _default_app_obs,
        reward_fn: EngineAppRewardFn = _default_app_reward,
        heuristic_fn: EngineAppHeuristicFn = _default_app_heuristic,
        clone_app_fn: EngineAppCloneFn = _default_app_clone,
        var worker_app_addrs: List[Int] = List[Int](),
    ):
        self.env_id = env_id
        self.title = title
        self.app_addr = app_addr
        self.user_ctx = user_ctx
        self.obs_dim = max(1, obs_dim)
        self.action_count = max(1, action_count)
        self.fixed_dt = fixed_dt if fixed_dt > Float32(0.0) else Float32(1.0 / 60.0)
        self.substeps = max(1, substeps)
        self.max_steps = max(1, max_steps)
        self.state = GAME_STATE_READY
        self.step_idx = 0
        self.total_score = Float32(0.0)
        self.rng = UInt64(1)
        self.reset_fn = reset_fn
        self.action_fn = action_fn
        self.obs_fn = obs_fn
        self.reward_fn = reward_fn
        self.heuristic_fn = heuristic_fn
        self.clone_app_fn = clone_app_fn
        self.worker_app_addrs = worker_app_addrs^
        self.worker_slot = 0
        self.is_shared_app = False
        self.guard_addr = _app_guard_alloc() if (app_addr != 0 or len(self.worker_app_addrs) > 0) else 0
        self.last_obs = List[Float32](length=self.obs_dim, fill=Float32(0.0))

    def __init__(out self, *, copy: Self):
        self.env_id = copy.env_id
        self.title = copy.title
        self.user_ctx = copy.user_ctx
        self.obs_dim = copy.obs_dim
        self.action_count = copy.action_count
        self.fixed_dt = copy.fixed_dt
        self.substeps = copy.substeps
        self.max_steps = copy.max_steps
        self.state = copy.state
        self.step_idx = copy.step_idx
        self.total_score = copy.total_score
        self.rng = copy.rng
        self.reset_fn = copy.reset_fn
        self.action_fn = copy.action_fn
        self.obs_fn = copy.obs_fn
        self.reward_fn = copy.reward_fn
        self.heuristic_fn = copy.heuristic_fn
        self.clone_app_fn = copy.clone_app_fn
        self.worker_app_addrs = copy.worker_app_addrs.copy()
        self.guard_addr = copy.guard_addr
        _app_guard_retain(self.guard_addr)
        var slot = _app_guard_next_slot(self.guard_addr)
        self.worker_slot = slot
        # Isolate per-worker EngineApp when pool addresses or a clone factory are provided;
        # otherwise mark shared so every EngineApp access acquires the refcounted spinlock (`#088`).
        var cloned_addr = copy.clone_app_fn(copy.app_addr, copy.user_ctx, slot)
        if cloned_addr != 0 and cloned_addr != copy.app_addr:
            self.app_addr = cloned_addr
            self.is_shared_app = False
        elif len(self.worker_app_addrs) > 0:
            self.app_addr = self.worker_app_addrs[slot % len(self.worker_app_addrs)]
            self.is_shared_app = slot >= len(self.worker_app_addrs)
        else:
            self.app_addr = copy.app_addr
            self.is_shared_app = copy.app_addr != 0
        self.last_obs = copy.last_obs.copy()

    def __deinit__(deinit self):
        _app_guard_release(self.guard_addr)

    @always_inline
    def _lock_if_shared(self):
        if self.is_shared_app and self.guard_addr != 0:
            _app_guard_lock(self.guard_addr)

    @always_inline
    def _unlock_if_shared(self):
        if self.is_shared_app and self.guard_addr != 0:
            _app_guard_unlock(self.guard_addr)

    def _build_mask(self) -> List[Bool]:
        return List[Bool](length=self.action_count, fill=True)

    def _sample_obs_unlocked(mut self) -> List[Float32]:
        if len(self.last_obs) != self.obs_dim:
            self.last_obs = List[Float32](length=self.obs_dim, fill=Float32(0.0))
        self.obs_fn(self.app_addr, self.user_ctx, self.last_obs)
        return self.last_obs.copy()

    def _sample_obs(mut self) -> List[Float32]:
        self._lock_if_shared()
        var out = self._sample_obs_unlocked()
        self._unlock_if_shared()
        return out^

    def meta(self) -> EnvMeta:
        return EnvMeta(
            self.env_id,
            self.title,
            "engine_app",
            "Control ECS entities inside a live EngineApp simulation",
            "Step EngineApp via fixed-dt frames and maximize episode reward",
            self.obs_dim,
            self.action_count,
        )

    def lifecycle(self) -> Int:
        return self.state

    def reset(mut self, seed: UInt64) -> EnvStepResult:
        self.rng = seed ^ UInt64(0xE11A995EED)
        self.step_idx = 0
        self.total_score = Float32(0.0)
        self.state = GAME_STATE_READY
        self._lock_if_shared()
        self.reset_fn(self.app_addr, self.user_ctx, seed)
        var obs = self._sample_obs_unlocked()
        self._unlock_if_shared()
        var res = EnvStepResult()
        res.observation = obs^
        res.action_mask = self._build_mask()
        res.lifecycle_state = self.state
        return res^

    def start_game(mut self) -> EnvStepResult:
        if self.state == GAME_STATE_READY:
            self.state = GAME_STATE_PLAYING
        var res = EnvStepResult()
        res.observation = self._sample_obs()
        res.action_mask = self._build_mask()
        res.lifecycle_state = self.state
        res.step_index = self.step_idx
        res.score = self.total_score
        return res^

    def pause(mut self) -> Bool:
        if self.state == GAME_STATE_PLAYING:
            self.state = GAME_STATE_PAUSED
            return True
        return False

    def resume(mut self) -> Bool:
        if self.state == GAME_STATE_PAUSED:
            self.state = GAME_STATE_PLAYING
            return True
        return False

    def replay(mut self, seed: UInt64) -> EnvStepResult:
        _ = self.reset(seed)
        return self.start_game()

    def step(mut self, action: Int) -> EnvStepResult:
        var res = EnvStepResult()
        res.action_mask = self._build_mask()
        if self.state != GAME_STATE_PLAYING:
            res.observation = self._sample_obs()
            res.lifecycle_state = self.state
            res.step_index = self.step_idx
            res.score = self.total_score
            res.terminated = self.state == GAME_STATE_FINISHED
            return res^
        var act = max(0, min(self.action_count - 1, action))
        self.step_idx += 1
        self._lock_if_shared()
        self.action_fn(self.app_addr, self.user_ctx, act)
        if self.app_addr != 0:
            ref app = Pointer[EngineApp, MutAnyOrigin](unsafe_from_address=self.app_addr)[unsafe_offset=0]
            for _ in range(self.substeps):
                app.step_one_frame(self.fixed_dt)
        var eval_r = self.reward_fn(self.app_addr, self.user_ctx, self.step_idx)
        var obs = self._sample_obs_unlocked()
        self._unlock_if_shared()
        res.reward = eval_r[0]
        res.terminated = eval_r[1]
        res.won = eval_r[2]
        res.score = eval_r[3]
        self.total_score = eval_r[3]
        res.truncated = (not res.terminated) and (self.step_idx >= self.max_steps)
        if res.terminated or res.truncated:
            self.state = GAME_STATE_FINISHED
        res.step_index = self.step_idx
        res.lifecycle_state = self.state
        res.observation = obs^
        return res^

    def heuristic_action(self) -> Int:
        self._lock_if_shared()
        var a = self.heuristic_fn(self.app_addr, self.user_ctx)
        self._unlock_if_shared()
        return max(0, min(self.action_count - 1, a))

    def state_bucket(self) -> Int:
        var h = 0
        for i in range(min(4, len(self.last_obs))):
            var q = max(-4, min(4, Int(self.last_obs[i] * Float32(2.0)))) + 4
            h = h * 9 + q
        return h % self.num_state_buckets()

    def num_state_buckets(self) -> Int:
        return 6561


comptime PpoPolicyStepFn = def(
    policy_ctx: Int,
    obs_addr: Int,
    obs_dim: Int,
    action_count: Int,
    env_idx: Int,
    mut rng: UInt64,
) thin -> Tuple[Int, Float32, Float32]  # (action, log_prob, value_estimate)


def _uniform_ppo_policy_step(
    _policy_ctx: Int,
    _obs_addr: Int,
    _obs_dim: Int,
    action_count: Int,
    _env_idx: Int,
    mut rng: UInt64,
) -> Tuple[Int, Float32, Float32]:
    var n = max(1, action_count)
    var act = env_rand_int(rng, 0, n)
    var lp = Float32(-log(Float64(n)))
    return (act, lp, Float32(0.0))


struct PpoRolloutBatch(Copyable, Movable):
    """Time-major `[horizon, num_envs, ...]` batched PPO rollout buffer with GAE advantages & returns (`#088`)."""
    var horizon: Int
    var num_envs: Int
    var obs_dim: Int
    var obs: List[Float32]         # [horizon * num_envs * obs_dim]
    var actions: List[Int]         # [horizon * num_envs]
    var log_probs: List[Float32]   # [horizon * num_envs]
    var rewards: List[Float32]     # [horizon * num_envs]
    var dones: List[Bool]          # [horizon * num_envs]
    var values: List[Float32]      # [horizon * num_envs]
    var advantages: List[Float32]  # [horizon * num_envs]
    var returns: List[Float32]     # [horizon * num_envs]
    var total_episodes: Int
    var total_wins: Int
    var mean_reward: Float32

    def __init__(out self, horizon: Int = 0, num_envs: Int = 0, obs_dim: Int = 1):
        var h = max(0, horizon)
        var n = max(0, num_envs)
        var d = max(1, obs_dim)
        var total = h * n
        self.horizon = h
        self.num_envs = n
        self.obs_dim = d
        self.obs = List[Float32](length=total * d, fill=Float32(0.0))
        self.actions = List[Int](length=total, fill=0)
        self.log_probs = List[Float32](length=total, fill=Float32(0.0))
        self.rewards = List[Float32](length=total, fill=Float32(0.0))
        self.dones = List[Bool](length=total, fill=False)
        self.values = List[Float32](length=total, fill=Float32(0.0))
        self.advantages = List[Float32](length=total, fill=Float32(0.0))
        self.returns = List[Float32](length=total, fill=Float32(0.0))
        self.total_episodes = 0
        self.total_wins = 0
        self.mean_reward = Float32(0.0)

    def compute_gae(
        mut self,
        last_values: List[Float32],
        gamma: Float32 = Float32(0.99),
        gae_lambda: Float32 = Float32(0.95),
        normalize_adv: Bool = True,
    ):
        """Computes Generalized Advantage Estimation (GAE-lambda) and discounted returns in-place."""
        var h = self.horizon
        var n = self.num_envs
        if h <= 0 or n <= 0:
            return
        for e in range(n):
            var gae = Float32(0.0)
            var next_v = last_values[e] if e < len(last_values) else Float32(0.0)
            var t = h - 1
            while t >= 0:
                var idx = t * n + e
                var non_term = Float32(0.0) if self.dones[idx] else Float32(1.0)
                var delta = self.rewards[idx] + gamma * next_v * non_term - self.values[idx]
                gae = delta + gamma * gae_lambda * non_term * gae
                self.advantages[idx] = gae
                self.returns[idx] = gae + self.values[idx]
                next_v = self.values[idx]
                t -= 1
        if normalize_adv and len(self.advantages) > 1:
            var mean = Float32(0.0)
            for i in range(len(self.advantages)):
                mean += self.advantages[i]
            mean /= Float32(len(self.advantages))
            var var_acc = Float32(0.0)
            for i in range(len(self.advantages)):
                var diff = self.advantages[i] - mean
                var_acc += diff * diff
            var inv_std = Float32(1.0) / sqrt(var_acc / Float32(len(self.advantages)) + Float32(1.0e-8))
            for i in range(len(self.advantages)):
                self.advantages[i] = (self.advantages[i] - mean) * inv_std


def collect_batched_ppo_rollout[E: AgentEnv](
    mut vec_env: VecAgentEnv[E],
    horizon: Int,
    policy_fn: PpoPolicyStepFn = _uniform_ppo_policy_step,
    policy_ctx: Int = 0,
    base_seed: UInt64 = 12345,
    gamma: Float32 = Float32(0.99),
    gae_lambda: Float32 = Float32(0.95),
    pool_address: Int = 0,
    reset_envs: Bool = True,
) -> PpoRolloutBatch:
    """Collects a batched `[horizon, num_envs]` PPO rollout over any `VecAgentEnv[E]`
    (including `VecAgentEnv[EngineAppEnvAdapter]`) and computes GAE advantages & returns (`#088`)."""
    var n = vec_env.num_envs()
    var h = max(1, horizon)
    var d = max(1, vec_env.obs_dim)
    var ac = max(1, vec_env.action_count)
    var buf = PpoRolloutBatch(h, n, d)
    if n <= 0:
        return buf^
    var cur = vec_env.reset_all(base_seed) if reset_envs else VecRolloutBatch(n, d)
    var rng = base_seed ^ UInt64(0x9902026)
    var acts = List[Int](length=n, fill=0)
    var sum_r = Float32(0.0)

    for t in range(h):
        var obs_base_addr = Int(cur.obs.unsafe_ptr())
        for e in range(n):
            var idx = t * n + e
            for k in range(d):
                buf.obs[idx * d + k] = cur.obs[e * d + k]
            var step_p = policy_fn(policy_ctx, obs_base_addr + e * d * 4, d, ac, e, rng)
            var act = step_p[0]
            if e < len(cur.masks) and not _action_is_allowed(act, cur.masks[e]):
                act = sample_masked_action(rng, cur.masks[e], ac)
            acts[e] = act
            buf.actions[idx] = act
            buf.log_probs[idx] = step_p[1]
            buf.values[idx] = step_p[2]
        _ = len(cur.obs)
        var nxt = vec_env.step_batch(acts, pool_address=pool_address, auto_reset=True)
        for e in range(n):
            var idx = t * n + e
            buf.rewards[idx] = nxt.rewards[e]
            buf.dones[idx] = nxt.dones[e]
            sum_r += nxt.rewards[e]
            if nxt.dones[e]:
                buf.total_episodes += 1
                if nxt.wins[e]:
                    buf.total_wins += 1
        cur = nxt^

    var last_vals = List[Float32](length=n, fill=Float32(0.0))
    var last_obs_addr = Int(cur.obs.unsafe_ptr())
    for e in range(n):
        var pv = policy_fn(policy_ctx, last_obs_addr + e * d * 4, d, ac, e, rng)
        last_vals[e] = pv[2]
    _ = len(cur.obs)
    buf.mean_reward = sum_r / Float32(max(1, h * n))
    buf.compute_gae(last_vals, gamma, gae_lambda, normalize_adv=True)
    return buf^
