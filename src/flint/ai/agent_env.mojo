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
