"""Dual Human + RL Agent Environment Contract & Lifecycle (`flint.ai.agent_env`).

100% Pure Mojo 1.2 adaptation of *HKUDS/Game-Anything*'s dual human/agent harness (MIT License):
  - Standard `AgentEnv` trait shared by human play and headless AI policies (Random, Heuristic,
    Tabular Q-Learning, Monte-Carlo Lookahead / Expectimax).
  - Enforced lifecycle state machine: `READY -> PLAYING -> PAUSED -> FINISHED` guaranteeing
    that nothing moves on the Ready screen or while Paused, and `replay(seed)` performs an exact
    deterministic reset.
  - Deterministic SplitMix64 PRNG helpers (`env_rand_u64`, `env_rand_f32`, `env_rand_int`).
"""
from std.collections import List
from std.math import abs, max, min

comptime GAME_STATE_READY: Int = 0
comptime GAME_STATE_PLAYING: Int = 1
comptime GAME_STATE_PAUSED: Int = 2
comptime GAME_STATE_FINISHED: Int = 3


def game_state_name(s: Int) -> String:
    if s == GAME_STATE_READY: return "ready"
    if s == GAME_STATE_PLAYING: return "playing"
    if s == GAME_STATE_PAUSED: return "paused"
    if s == GAME_STATE_FINISHED: return "finished"
    return "unknown"


@always_inline
def env_rand_u64(mut state: UInt64) -> UInt64:
    state += UInt64(0x9E3779B97F4A7C15)
    var z = state
    z = (z ^ (z >> UInt64(30))) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> UInt64(27))) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> UInt64(31))


@always_inline
def env_rand_f32(mut state: UInt64) -> Float32:
    return Float32(env_rand_u64(state) >> UInt64(40)) / Float32(16777216.0)


@always_inline
def env_rand_int(mut state: UInt64, lo: Int, hi_exclusive: Int) -> Int:
    if hi_exclusive <= lo:
        return lo
    var span = UInt64(hi_exclusive - lo)
    return lo + Int(env_rand_u64(state) % span)


struct EnvMeta(Copyable, Movable):
    var id: String
    var title: String
    var domain: String
    var goal_text: String
    var rules_summary: String
    var obs_dim: Int
    var action_count: Int
    var action_names: List[String]

    def __init__(
        out self,
        id: String = "env",
        title: String = "Env",
        domain: String = "general",
        goal_text: String = "",
        rules_summary: String = "",
        obs_dim: Int = 4,
        action_count: Int = 4,
    ):
        self.id = id
        self.title = title
        self.domain = domain
        self.goal_text = goal_text
        self.rules_summary = rules_summary
        self.obs_dim = obs_dim
        self.action_count = action_count
        self.action_names = List[String]()

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.title = copy.title
        self.domain = copy.domain
        self.goal_text = copy.goal_text
        self.rules_summary = copy.rules_summary
        self.obs_dim = copy.obs_dim
        self.action_count = copy.action_count
        self.action_names = copy.action_names.copy()


struct EnvStepResult(Copyable, Movable):
    var observation: List[Float32]
    var reward: Float32
    var terminated: Bool
    var truncated: Bool
    var won: Bool
    var score: Float32
    var step_index: Int
    var lifecycle_state: Int
    var action_mask: List[Bool]
    var info: String

    def __init__(out self):
        self.observation = List[Float32]()
        self.reward = Float32(0.0)
        self.terminated = False
        self.truncated = False
        self.won = False
        self.score = Float32(0.0)
        self.step_index = 0
        self.lifecycle_state = GAME_STATE_READY
        self.action_mask = List[Bool]()
        self.info = ""

    def __init__(out self, *, copy: Self):
        self.observation = copy.observation.copy()
        self.reward = copy.reward
        self.terminated = copy.terminated
        self.truncated = copy.truncated
        self.won = copy.won
        self.score = copy.score
        self.step_index = copy.step_index
        self.lifecycle_state = copy.lifecycle_state
        self.action_mask = copy.action_mask.copy()
        self.info = copy.info

    def is_done(self) -> Bool:
        return self.terminated or self.truncated


trait AgentEnv(Copyable, Movable, Deinitable):
    """Standard headless & human-playable game environment contract."""
    def meta(self) -> EnvMeta: ...
    def lifecycle(self) -> Int: ...
    def reset(mut self, seed: UInt64) -> EnvStepResult: ...
    def start_game(mut self) -> EnvStepResult: ...
    def pause(mut self) -> Bool: ...
    def resume(mut self) -> Bool: ...
    def replay(mut self, seed: UInt64) -> EnvStepResult: ...
    def step(mut self, action: Int) -> EnvStepResult: ...
    def heuristic_action(self) -> Int: ...
    def state_bucket(self) -> Int: ...
    def num_state_buckets(self) -> Int: ...


# =========================================================================
# Flint v6: Typed ActionSpec & Multi-Agent Joint / AEC / Continuous Contract
# =========================================================================

comptime ACTION_SPACE_DISCRETE: Int = 0
comptime ACTION_SPACE_CONTINUOUS: Int = 1
comptime ACTION_SPACE_HYBRID: Int = 2


struct ActionSpec(Copyable, Movable):
    """Typed action space descriptor supporting discrete masked actions, bounded continuous
    `Float32` action vectors, and hybrid discrete+continuous spaces."""
    var kind: Int
    var num_discrete: Int
    var continuous_dim: Int
    var low: List[Float32]
    var high: List[Float32]

    def __init__(out self):
        self.kind = ACTION_SPACE_DISCRETE
        self.num_discrete = 4
        self.continuous_dim = 0
        self.low = List[Float32]()
        self.high = List[Float32]()

    @staticmethod
    def discrete(num_actions: Int) -> Self:
        var s = Self()
        s.kind = ACTION_SPACE_DISCRETE
        s.num_discrete = max(1, num_actions)
        return s^

    @staticmethod
    def continuous(dim: Int, lo: Float32 = -1.0, hi: Float32 = 1.0) -> Self:
        var s = Self()
        s.kind = ACTION_SPACE_CONTINUOUS
        s.num_discrete = 0
        s.continuous_dim = max(1, dim)
        for _ in range(s.continuous_dim):
            s.low.append(lo)
            s.high.append(hi)
        return s^

    @staticmethod
    def hybrid(num_discrete: Int, cont_dim: Int, lo: Float32 = -1.0, hi: Float32 = 1.0) -> Self:
        var s = Self()
        s.kind = ACTION_SPACE_HYBRID
        s.num_discrete = max(1, num_discrete)
        s.continuous_dim = max(1, cont_dim)
        for _ in range(s.continuous_dim):
            s.low.append(lo)
            s.high.append(hi)
        return s^

    def clamp_continuous(self, action_vec: List[Float32]) -> List[Float32]:
        var out = List[Float32](capacity=self.continuous_dim)
        for i in range(self.continuous_dim):
            var v = action_vec[i] if i < len(action_vec) else Float32(0.0)
            var lo = self.low[i] if i < len(self.low) else Float32(-1.0)
            var hi = self.high[i] if i < len(self.high) else Float32(1.0)
            out.append(max(lo, min(hi, v)))
        return out^

    def validate_discrete(self, action: Int, mask: List[Bool]) -> Int:
        """Returns `action` if legal under `mask`, otherwise the first legal action index."""
        if action >= 0 and action < self.num_discrete:
            if len(mask) == 0 or (action < len(mask) and mask[action]):
                return action
        for a in range(self.num_discrete):
            if len(mask) == 0 or (a < len(mask) and mask[a]):
                return a
        return 0


struct MultiAgentStepResult(Copyable, Movable):
    """Joint or Agent-Environment-Cycle (AEC) multi-agent step output."""
    var num_agents: Int
    var observations: List[List[Float32]]
    var rewards: List[Float32]
    var terminated: List[Bool]
    var truncated: List[Bool]
    var action_masks: List[List[Bool]]
    var active_agent: Int     # for AEC turn-based stepping (-1 when joint/done)
    var step_index: Int
    var winner: Int           # -1 draw/none, else winning agent index

    def __init__(out self, num_agents: Int = 2):
        self.num_agents = max(1, num_agents)
        self.observations = List[List[Float32]](capacity=self.num_agents)
        self.rewards = List[Float32](length=self.num_agents, fill=Float32(0.0))
        self.terminated = List[Bool](length=self.num_agents, fill=False)
        self.truncated = List[Bool](length=self.num_agents, fill=False)
        self.action_masks = List[List[Bool]](capacity=self.num_agents)
        for _ in range(self.num_agents):
            self.observations.append(List[Float32]())
            self.action_masks.append(List[Bool]())
        self.active_agent = 0
        self.step_index = 0
        self.winner = -1

    def all_done(self) -> Bool:
        for i in range(self.num_agents):
            if not (self.terminated[i] or self.truncated[i]):
                return False
        return True


trait MultiAgentEnv(Copyable, Movable, Deinitable):
    """Multi-agent environment contract supporting simultaneous joint stepping, turn-based
    AEC stepping, bounded continuous action vectors, and simultaneous joint hybrid
    (discrete + continuous) self-play stepping."""
    def num_agents(self) -> Int: ...
    def action_spec(self, agent_id: Int) -> ActionSpec: ...
    def reset_multi(mut self, seed: UInt64) -> MultiAgentStepResult: ...
    def step_joint(mut self, actions: List[Int]) -> MultiAgentStepResult: ...
    def step_aec(mut self, agent_id: Int, action: Int) -> MultiAgentStepResult: ...
    def step_continuous(mut self, agent_id: Int, action_vec: List[Float32]) -> MultiAgentStepResult: ...
    def step_hybrid(
        mut self,
        discrete_actions: List[Int],
        continuous_actions: List[List[Float32]],
    ) -> MultiAgentStepResult: ...


struct ZeroSumDuelEnv(MultiAgentEnv):
    """Deterministic 2-agent competitive tactical duel supporting simultaneous joint stepping,
    turn-based AEC stepping, continuous thrust/aim control, and masked special cooldowns."""
    var hp: List[Float32]
    var pos: List[Float32]
    var cooldown: List[Int]
    var active_agent: Int
    var step_idx: Int
    var max_steps: Int
    var rng: UInt64
    var done: Bool

    def __init__(out self, max_steps: Int = 40):
        self.hp = List[Float32](length=2, fill=Float32(10.0))
        self.pos = List[Float32](capacity=2)
        self.pos.append(Float32(-2.0))
        self.pos.append(Float32(2.0))
        self.cooldown = List[Int](length=2, fill=0)
        self.active_agent = 0
        self.step_idx = 0
        self.max_steps = max(4, max_steps)
        self.rng = UInt64(1)
        self.done = False

    def num_agents(self) -> Int:
        return 2

    def action_spec(self, agent_id: Int) -> ActionSpec:
        # Actions: 0=advance, 1=retreat, 2=light_strike, 3=heavy_strike (masked during cooldown)
        return ActionSpec.hybrid(4, 2, Float32(-1.0), Float32(1.0))

    def _build_result(self, r0: Float32, r1: Float32) -> MultiAgentStepResult:
        var res = MultiAgentStepResult(2)
        res.step_index = self.step_idx
        res.active_agent = -1 if self.done else self.active_agent
        res.rewards[0] = r0
        res.rewards[1] = r1
        for a in range(2):
            var o = 1 - a
            var obs = List[Float32](capacity=5)
            obs.append(self.hp[a] * Float32(0.1))
            obs.append(self.hp[o] * Float32(0.1))
            obs.append(self.pos[a] * Float32(0.2))
            obs.append((self.pos[o] - self.pos[a]) * Float32(0.2))
            obs.append(Float32(self.cooldown[a]))
            res.observations[a] = obs^
            var mask = List[Bool](capacity=4)
            mask.append(True)
            mask.append(True)
            mask.append(True)
            mask.append(self.cooldown[a] == 0)
            res.action_masks[a] = mask^
            res.terminated[a] = self.done and (self.hp[0] <= Float32(0.0) or self.hp[1] <= Float32(0.0))
            res.truncated[a] = self.done and (self.step_idx >= self.max_steps) and not res.terminated[a]
        if self.done:
            if self.hp[0] > self.hp[1]:
                res.winner = 0
            elif self.hp[1] > self.hp[0]:
                res.winner = 1
            else:
                res.winner = -1
        return res^

    def reset_multi(mut self, seed: UInt64) -> MultiAgentStepResult:
        self.rng = seed ^ UInt64(0xD0E12026)
        self.hp[0] = Float32(10.0)
        self.hp[1] = Float32(10.0)
        self.pos[0] = Float32(-2.0)
        self.pos[1] = Float32(2.0)
        self.cooldown[0] = 0
        self.cooldown[1] = 0
        self.active_agent = 0
        self.step_idx = 0
        self.done = False
        return self._build_result(Float32(0.0), Float32(0.0))

    def _apply_agent_action(mut self, a: Int, raw_act: Int) -> Float32:
        var o = 1 - a
        var mask = List[Bool](capacity=4)
        mask.append(True); mask.append(True); mask.append(True); mask.append(self.cooldown[a] == 0)
        var act = self.action_spec(a).validate_discrete(raw_act, mask)
        var dir_to_opp = Float32(1.0) if self.pos[o] >= self.pos[a] else Float32(-1.0)
        var dist = abs(self.pos[o] - self.pos[a])
        var dmg = Float32(0.0)
        if act == 0:
            self.pos[a] = max(Float32(-5.0), min(Float32(5.0), self.pos[a] + dir_to_opp * Float32(1.0)))
        elif act == 1:
            self.pos[a] = max(Float32(-5.0), min(Float32(5.0), self.pos[a] - dir_to_opp * Float32(1.0)))
        elif act == 2:
            if dist <= Float32(2.2):
                dmg = Float32(2.0)
        else:
            self.cooldown[a] = 2
            if dist <= Float32(2.6):
                dmg = Float32(4.0)
        self.hp[o] = max(Float32(0.0), self.hp[o] - dmg)
        return dmg

    def step_joint(mut self, actions: List[Int]) -> MultiAgentStepResult:
        if self.done:
            return self._build_result(Float32(0.0), Float32(0.0))
        var a0 = actions[0] if len(actions) > 0 else 0
        var a1 = actions[1] if len(actions) > 1 else 0
        for i in range(2):
            if self.cooldown[i] > 0:
                self.cooldown[i] -= 1
        var d0 = self._apply_agent_action(0, a0)
        var d1 = self._apply_agent_action(1, a1)
        self.step_idx += 1
        if self.hp[0] <= Float32(0.0) or self.hp[1] <= Float32(0.0) or self.step_idx >= self.max_steps:
            self.done = True
        var r0 = d0 - d1
        if self.done:
            if self.hp[0] > self.hp[1]: r0 += Float32(10.0)
            elif self.hp[1] > self.hp[0]: r0 -= Float32(10.0)
        return self._build_result(r0, -r0)

    def step_aec(mut self, agent_id: Int, action: Int) -> MultiAgentStepResult:
        if self.done:
            return self._build_result(Float32(0.0), Float32(0.0))
        var a = max(0, min(1, agent_id))
        if self.cooldown[a] > 0:
            self.cooldown[a] -= 1
        var dmg = self._apply_agent_action(a, action)
        self.active_agent = 1 - a
        self.step_idx += 1
        if self.hp[0] <= Float32(0.0) or self.hp[1] <= Float32(0.0) or self.step_idx >= self.max_steps:
            self.done = True
        var r0 = dmg if a == 0 else -dmg
        if self.done:
            if self.hp[0] > self.hp[1]: r0 += Float32(10.0)
            elif self.hp[1] > self.hp[0]: r0 -= Float32(10.0)
        return self._build_result(r0, -r0)

    def step_continuous(mut self, agent_id: Int, action_vec: List[Float32]) -> MultiAgentStepResult:
        """Continuous action stepping: `action_vec[0]` = horizontal move delta in `[-1, 1]`,
        `action_vec[1]` = strike intensity in `[-1, 1]` (> 0.25 fires a strike)."""
        if self.done:
            return self._build_result(Float32(0.0), Float32(0.0))
        var a = max(0, min(1, agent_id))
        var o = 1 - a
        var clamped = self.action_spec(a).clamp_continuous(action_vec)
        self.pos[a] = max(Float32(-5.0), min(Float32(5.0), self.pos[a] + clamped[0]))
        var dmg = Float32(0.0)
        var dist = abs(self.pos[o] - self.pos[a])
        if clamped[1] > Float32(0.25) and dist <= Float32(2.4):
            dmg = Float32(2.5) * clamped[1]
            self.hp[o] = max(Float32(0.0), self.hp[o] - dmg)
        self.active_agent = 1 - a
        self.step_idx += 1
        if self.hp[0] <= Float32(0.0) or self.hp[1] <= Float32(0.0) or self.step_idx >= self.max_steps:
            self.done = True
        var r0 = dmg if a == 0 else -dmg
        return self._build_result(r0, -r0)

    def step_hybrid(
        mut self,
        discrete_actions: List[Int],
        continuous_actions: List[List[Float32]],
    ) -> MultiAgentStepResult:
        """Simultaneous joint discrete + continuous self-play step:
        - `discrete_actions[a]` selects tactical stance/attack (`0=advance`, `1=retreat`,
          `2=light_strike`, `3=heavy_strike`, validated against cooldown mask).
        - `continuous_actions[a][0]` applies fine horizontal micro-positioning (`[-1, 1] * 0.5`).
        - `continuous_actions[a][1]` modulates strike commitment/power (`0.6..1.4x`) in `[-1, 1]`."""
        if self.done:
            return self._build_result(Float32(0.0), Float32(0.0))
        for i in range(2):
            if self.cooldown[i] > 0:
                self.cooldown[i] -= 1
        var dmg = List[Float32](length=2, fill=Float32(0.0))
        var empty_c = List[Float32]()
        # Phase 1: simultaneous movement & micro-positioning before strike range evaluation
        var acts = List[Int](length=2, fill=0)
        var power = List[Float32](length=2, fill=Float32(1.0))
        for a in range(2):
            var o = 1 - a
            var mask = List[Bool](capacity=4)
            mask.append(True); mask.append(True); mask.append(True); mask.append(self.cooldown[a] == 0)
            var raw_d = discrete_actions[a] if a < len(discrete_actions) else 0
            var spec = self.action_spec(a)
            acts[a] = spec.validate_discrete(raw_d, mask)
            var clamped = (
                spec.clamp_continuous(continuous_actions[a])
                if a < len(continuous_actions)
                else spec.clamp_continuous(empty_c)
            )
            var micro_dx = clamped[0] * Float32(0.5) if len(clamped) > 0 else Float32(0.0)
            var power_v = clamped[1] if len(clamped) > 1 else Float32(0.0)
            power[a] = Float32(1.0) + Float32(0.4) * power_v
            var dir_to_opp = Float32(1.0) if self.pos[o] >= self.pos[a] else Float32(-1.0)
            var move_dx = micro_dx
            if acts[a] == 0:
                move_dx += dir_to_opp * Float32(0.85)
            elif acts[a] == 1:
                move_dx -= dir_to_opp * Float32(0.85)
            self.pos[a] = max(Float32(-5.0), min(Float32(5.0), self.pos[a] + move_dx))

        # Phase 2: simultaneous strike resolution
        var dist = abs(self.pos[1] - self.pos[0])
        for a in range(2):
            var o = 1 - a
            if acts[a] == 2:
                if dist <= Float32(2.3):
                    dmg[a] = Float32(2.0) * power[a]
            elif acts[a] == 3:
                self.cooldown[a] = 2
                if dist <= Float32(2.7):
                    dmg[a] = Float32(4.0) * power[a]
            self.hp[o] = max(Float32(0.0), self.hp[o] - dmg[a])

        self.step_idx += 1
        if self.hp[0] <= Float32(0.0) or self.hp[1] <= Float32(0.0) or self.step_idx >= self.max_steps:
            self.done = True
        var r0 = dmg[0] - dmg[1]
        if self.done:
            if self.hp[0] > self.hp[1]: r0 += Float32(10.0)
            elif self.hp[1] > self.hp[0]: r0 -= Float32(10.0)
        return self._build_result(r0, -r0)
