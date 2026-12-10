"""Pure-Mojo AI Practice Policies & Headless Arena (`flint.ai.arena`).

100% Pure Mojo 1.2 adaptation of *HKUDS/Game-Anything* / AGX AI Practice (MIT License):
  - `TabularQPolicy`: online epsilon-greedy tabular Q-learning trained directly on any `AgentEnv`.
  - `select_rollout_action`: Monte-Carlo Lookahead / Expectimax planner using value-cloned `AgentEnv`s.
  - `run_arena_benchmark`: head-to-head headless tournament comparing `random`, `q_learning`,
    `mc_lookahead`, and `heuristic` policies across deterministic seeds in milliseconds.
"""
from std.collections import List
from std.math import max

from flint.ai.agent_env import (
    AgentEnv,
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
                var next_q = Float32(0.0) if st.is_done() else self.max_q(env.state_bucket(), st.action_mask)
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
