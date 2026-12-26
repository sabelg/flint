"""3 Built-In Rules-Encoded Knowledge-Game Environments (`flint.ai.learning_envs`).

100% Pure Mojo 1.2 playable & agent-trainable learning games adapted from the
*HKUDS/Game-Anything* paradigm (MIT License), all implementing `AgentEnv` + strict
`READY -> PLAYING -> PAUSED -> FINISHED` lifecycle:
  1. `BigOWarehouseEnv` (`big_o_warehouse`): choose Insertion / Merge / Quick / Counting sort
     for incoming crate distributions under a battery-operation budget.
  2. `HarmonyChordBandEnv` (`harmony_chord_band`): choose functional harmony chords (I / IV / V / vi)
     to build tension, avoid retrogressions, and resolve authentic cadences.
  3. `PidRocketLanderEnv` (`pid_rocket_lander`): choose vertical thruster burn levels to achieve
     a soft touchdown (`|vy| <= 2.2 m/s`) before fuel runs out.
"""
from std.collections import List
from std.math import abs, log2, max, min

from flint.ai.agent_env import (
    AgentEnv,
    EnvMeta,
    EnvStepResult,
    GAME_STATE_FINISHED,
    GAME_STATE_PAUSED,
    GAME_STATE_PLAYING,
    GAME_STATE_READY,
    env_rand_f32,
    env_rand_int,
)


def _all_true_mask(n: Int) -> List[Bool]:
    return List[Bool](length=n, fill=True)


# ---------------------------------------------------------------------------
# 1. Big-O Warehouse (Sorting Algorithm Complexity Game)
# ---------------------------------------------------------------------------

struct BigOWarehouseEnv(AgentEnv):
    """Choose the best sorting algorithm for each incoming truck to preserve robot battery."""
    var _state: Int
    var _rng: UInt64
    var _step: Int
    var _max_trucks: Int
    var _battery: Float32
    var _score: Float32
    # Current truck distribution: 0=nearly_sorted, 1=random_large_k, 2=reversed, 3=small_key_range
    var _dist_kind: Int
    var _n_crates: Int
    var _key_range: Int

    def __init__(out self):
        self._state = GAME_STATE_READY
        self._rng = UInt64(1)
        self._step = 0
        self._max_trucks = 8
        self._battery = Float32(100.0)
        self._score = Float32(0.0)
        self._dist_kind = 0
        self._n_crates = 64
        self._key_range = 1000

    def __init__(out self, *, copy: Self):
        self._state = copy._state
        self._rng = copy._rng
        self._step = copy._step
        self._max_trucks = copy._max_trucks
        self._battery = copy._battery
        self._score = copy._score
        self._dist_kind = copy._dist_kind
        self._n_crates = copy._n_crates
        self._key_range = copy._key_range

    def meta(self) -> EnvMeta:
        var m = EnvMeta(
            "big_o_warehouse",
            "Big-O Warehouse",
            "Algorithms & Complexity",
            "Sort all 8 incoming crate trucks before your robot battery hits 0%.",
            "Insertion=O(n) nearly-sorted/O(n^2) reversed; Merge=stable O(n log n); Quick=fast random/O(n^2) adversarial; Counting=O(n+k) small key range.",
            5, 4,
        )
        m.action_names.append("InsertionSort")
        m.action_names.append("MergeSort")
        m.action_names.append("QuickSort")
        m.action_names.append("CountingSort")
        return m^

    def lifecycle(self) -> Int:
        return self._state

    def _spawn_truck(mut self):
        self._dist_kind = env_rand_int(self._rng, 0, 4)
        self._n_crates = env_rand_int(self._rng, 48, 129)
        if self._dist_kind == 3:
            self._key_range = env_rand_int(self._rng, 8, 28)
        else:
            self._key_range = env_rand_int(self._rng, 400, 2000)

    def _make_obs(self) -> List[Float32]:
        var obs = List[Float32]()
        obs.append(self._battery * Float32(0.01))
        obs.append(Float32(self._step) / Float32(self._max_trucks))
        obs.append(Float32(self._dist_kind) / Float32(3.0))
        obs.append(Float32(self._n_crates) / Float32(128.0))
        obs.append(min(Float32(1.0), Float32(self._key_range) / Float32(500.0)))
        return obs^

    def _snapshot(self, reward: Float32, won: Bool, info: String) -> EnvStepResult:
        var r = EnvStepResult()
        r.observation = self._make_obs()
        r.reward = reward
        r.terminated = self._state == GAME_STATE_FINISHED
        r.truncated = False
        r.won = won
        r.score = self._score
        r.step_index = self._step
        r.lifecycle_state = self._state
        r.action_mask = _all_true_mask(4)
        r.info = info
        return r^

    def reset(mut self, seed: UInt64) -> EnvStepResult:
        self._rng = seed if seed != UInt64(0) else UInt64(1337)
        self._state = GAME_STATE_READY
        self._step = 0
        self._battery = Float32(100.0)
        self._score = Float32(0.0)
        self._spawn_truck()
        return self._snapshot(Float32(0.0), False, "ready")

    def start_game(mut self) -> EnvStepResult:
        if self._state == GAME_STATE_READY:
            self._state = GAME_STATE_PLAYING
        return self._snapshot(Float32(0.0), False, "started")

    def pause(mut self) -> Bool:
        if self._state == GAME_STATE_PLAYING:
            self._state = GAME_STATE_PAUSED
            return True
        return False

    def resume(mut self) -> Bool:
        if self._state == GAME_STATE_PAUSED:
            self._state = GAME_STATE_PLAYING
            return True
        return False

    def replay(mut self, seed: UInt64) -> EnvStepResult:
        _ = self.reset(seed)
        return self.start_game()

    def step(mut self, action: Int) -> EnvStepResult:
        if self._state != GAME_STATE_PLAYING:
            return self._snapshot(Float32(0.0), False, "frozen")

        var a = max(0, min(3, action))
        var n = Float32(self._n_crates)
        var k = Float32(self._key_range)
        var nlogn = n * log2(max(Float32(2.0), n))
        var cost: Float32
        if a == 0:
            # InsertionSort: O(n) on nearly_sorted, O(n^2) on random/reversed
            if self._dist_kind == 0:
                cost = n * Float32(0.07)
            else:
                cost = n * n * Float32(0.0045)
        elif a == 1:
            # MergeSort: always reliable O(n log n) with slight merge-buffer cost
            cost = nlogn * Float32(0.017)
        elif a == 2:
            # QuickSort: fastest on random_large_k, worst-case O(n^2) trap on reversed/sorted
            if self._dist_kind == 1:
                cost = nlogn * Float32(0.012)
            elif self._dist_kind == 3:
                cost = nlogn * Float32(0.020)
            else:
                cost = n * n * Float32(0.0042)
        else:
            # CountingSort: blazing O(n + k) on small k, huge cost on large k
            cost = (n + k * Float32(0.65)) * Float32(0.055)

        self._battery = max(Float32(0.0), self._battery - cost)
        self._step += 1
        var reward = Float32(18.0) - cost
        self._score += max(Float32(0.0), reward)

        var won = False
        var info = "sorted"
        if self._battery <= Float32(0.0):
            self._state = GAME_STATE_FINISHED
            reward -= Float32(25.0)
            info = "battery_depleted"
        elif self._step >= self._max_trucks:
            self._state = GAME_STATE_FINISHED
            won = True
            reward += Float32(30.0) + self._battery * Float32(0.5)
            self._score += Float32(30.0) + self._battery * Float32(0.5)
            info = "warehouse_cleared"
        else:
            self._spawn_truck()
        return self._snapshot(reward, won, info)

    def heuristic_action(self) -> Int:
        if self._dist_kind == 0: return 0  # InsertionSort on nearly sorted
        if self._dist_kind == 1: return 2  # QuickSort on random large-k
        if self._dist_kind == 2: return 1  # MergeSort on reversed adversarial
        return 3  # CountingSort on small key range

    def state_bucket(self) -> Int:
        return self._dist_kind

    def num_state_buckets(self) -> Int:
        return 4


# ---------------------------------------------------------------------------
# 2. Harmony Chord Band (Functional Music Theory Game)
# ---------------------------------------------------------------------------

struct HarmonyChordBandEnv(AgentEnv):
    """Guide a 10-bar band progression using functional harmony (I, IV, V, vi)."""
    var _state: Int
    var _rng: UInt64
    var _bar: Int
    var _max_bars: Int
    var _prev_chord: Int  # 0=I, 1=IV, 2=V, 3=vi
    var _repeat_count: Int
    var _energy: Float32
    var _score: Float32
    var _cadence_bar: Bool

    def __init__(out self):
        self._state = GAME_STATE_READY
        self._rng = UInt64(1)
        self._bar = 0
        self._max_bars = 10
        self._prev_chord = 0
        self._repeat_count = 0
        self._energy = Float32(55.0)
        self._score = Float32(0.0)
        self._cadence_bar = False

    def __init__(out self, *, copy: Self):
        self._state = copy._state
        self._rng = copy._rng
        self._bar = copy._bar
        self._max_bars = copy._max_bars
        self._prev_chord = copy._prev_chord
        self._repeat_count = copy._repeat_count
        self._energy = copy._energy
        self._score = copy._score
        self._cadence_bar = copy._cadence_bar

    def meta(self) -> EnvMeta:
        var m = EnvMeta(
            "harmony_chord_band",
            "Street Band Harmony",
            "Music Theory",
            "Build and resolve a 10-bar functional chord progression to reach >= 75 crowd energy.",
            "Authentic cadence V->I gives strong lift; predominant IV->V builds tension; V->IV retrogression and stale repeats drain energy.",
            4, 4,
        )
        m.action_names.append("Tonic_I")
        m.action_names.append("Subdominant_IV")
        m.action_names.append("Dominant_V")
        m.action_names.append("RelativeMinor_vi")
        return m^

    def lifecycle(self) -> Int:
        return self._state

    def _make_obs(self) -> List[Float32]:
        var obs = List[Float32]()
        obs.append(Float32(self._prev_chord) / Float32(3.0))
        obs.append(Float32(self._bar) / Float32(self._max_bars))
        obs.append(self._energy * Float32(0.01))
        obs.append(Float32(1.0) if self._cadence_bar else Float32(0.0))
        return obs^

    def _snapshot(self, reward: Float32, won: Bool, info: String) -> EnvStepResult:
        var r = EnvStepResult()
        r.observation = self._make_obs()
        r.reward = reward
        r.terminated = self._state == GAME_STATE_FINISHED
        r.truncated = False
        r.won = won
        r.score = self._score
        r.step_index = self._bar
        r.lifecycle_state = self._state
        r.action_mask = _all_true_mask(4)
        r.info = info
        return r^

    def reset(mut self, seed: UInt64) -> EnvStepResult:
        self._rng = seed if seed != UInt64(0) else UInt64(2026)
        self._state = GAME_STATE_READY
        self._bar = 0
        self._prev_chord = env_rand_int(self._rng, 0, 4)
        self._repeat_count = 0
        self._energy = Float32(55.0)
        self._score = Float32(0.0)
        self._cadence_bar = False
        return self._snapshot(Float32(0.0), False, "ready")

    def start_game(mut self) -> EnvStepResult:
        if self._state == GAME_STATE_READY:
            self._state = GAME_STATE_PLAYING
        return self._snapshot(Float32(0.0), False, "started")

    def pause(mut self) -> Bool:
        if self._state == GAME_STATE_PLAYING:
            self._state = GAME_STATE_PAUSED
            return True
        return False

    def resume(mut self) -> Bool:
        if self._state == GAME_STATE_PAUSED:
            self._state = GAME_STATE_PLAYING
            return True
        return False

    def replay(mut self, seed: UInt64) -> EnvStepResult:
        _ = self.reset(seed)
        return self.start_game()

    def step(mut self, action: Int) -> EnvStepResult:
        if self._state != GAME_STATE_PLAYING:
            return self._snapshot(Float32(0.0), False, "frozen")

        var ch = max(0, min(3, action))
        var prev = self._prev_chord
        var delta: Float32

        if ch == prev:
            self._repeat_count += 1
            delta = Float32(-6.0) * Float32(self._repeat_count)
        else:
            self._repeat_count = 0
            # Functional harmony transition table (I=0, IV=1, V=2, vi=3)
            if prev == 2 and ch == 0:
                delta = Float32(14.0) if self._cadence_bar else Float32(9.0)  # Authentic V -> I
            elif prev == 1 and ch == 2:
                delta = Float32(8.0)   # Predominant IV -> V
            elif prev == 0 and (ch == 1 or ch == 3):
                delta = Float32(5.0)   # Tonic departure I -> IV / vi
            elif prev == 3 and ch == 1:
                delta = Float32(6.0)   # vi -> IV circle progression
            elif prev == 2 and ch == 3:
                delta = Float32(3.0)   # Deceptive cadence V -> vi
            elif prev == 2 and ch == 1:
                delta = Float32(-10.0) # Retrogression V -> IV
            elif prev == 3 and ch == 2:
                delta = Float32(4.0)   # vi -> V
            else:
                delta = Float32(-2.0)

        self._prev_chord = ch
        self._energy = max(Float32(0.0), min(Float32(100.0), self._energy + delta))
        self._bar += 1
        self._cadence_bar = (self._bar == self._max_bars - 1)
        self._score += max(Float32(0.0), delta)

        var reward = delta
        var won = False
        var info = "played"
        if self._bar >= self._max_bars:
            self._state = GAME_STATE_FINISHED
            won = self._energy >= Float32(75.0)
            reward += Float32(25.0) if won else Float32(-15.0)
            info = "encore" if won else "flat_finish"
        return self._snapshot(reward, won, info)

    def heuristic_action(self) -> Int:
        if self._prev_chord == 2: return 0  # V -> I authentic cadence
        if self._prev_chord == 1: return 2  # IV -> V
        if self._prev_chord == 3: return 1  # vi -> IV
        return 1  # I -> IV

    def state_bucket(self) -> Int:
        return self._prev_chord * 2 + (1 if self._cadence_bar else 0)

    def num_state_buckets(self) -> Int:
        return 8


# ---------------------------------------------------------------------------
# 3. PID Rocket Lander (Feedback Control Physics Game)
# ---------------------------------------------------------------------------

struct PidRocketLanderEnv(AgentEnv):
    """Vertical rocket lander teaching feedback control & braking-distance physics."""
    var _state: Int
    var _rng: UInt64
    var _step: Int
    var _max_steps: Int
    var _alt: Float32
    var _vy: Float32
    var _fuel: Float32
    var _score: Float32

    def __init__(out self):
        self._state = GAME_STATE_READY
        self._rng = UInt64(1)
        self._step = 0
        self._max_steps = 80
        self._alt = Float32(50.0)
        self._vy = Float32(-6.0)
        self._fuel = Float32(100.0)
        self._score = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self._state = copy._state
        self._rng = copy._rng
        self._step = copy._step
        self._max_steps = copy._max_steps
        self._alt = copy._alt
        self._vy = copy._vy
        self._fuel = copy._fuel
        self._score = copy._score

    def meta(self) -> EnvMeta:
        var m = EnvMeta(
            "pid_rocket_lander",
            "PID Rocket Lander",
            "Physics & Control",
            "Touch down safely (|vy| <= 2.2 m/s) while preserving thruster fuel.",
            "Gravity = -9.8 m/s^2. Actions select thrust (0 / 8 / 14 / 22 m/s^2) draining fuel proportionally.",
            4, 4,
        )
        m.action_names.append("Coast")
        m.action_names.append("SoftBurn")
        m.action_names.append("MedBurn")
        m.action_names.append("MaxBurn")
        return m^

    def lifecycle(self) -> Int:
        return self._state

    def _make_obs(self) -> List[Float32]:
        var obs = List[Float32]()
        obs.append(self._alt / Float32(70.0))
        obs.append(self._vy / Float32(20.0))
        obs.append(self._fuel * Float32(0.01))
        obs.append(Float32(self._step) / Float32(self._max_steps))
        return obs^

    def _snapshot(self, reward: Float32, won: Bool, info: String) -> EnvStepResult:
        var r = EnvStepResult()
        r.observation = self._make_obs()
        r.reward = reward
        r.terminated = self._state == GAME_STATE_FINISHED
        r.truncated = (self._step >= self._max_steps and self._alt > Float32(0.0))
        r.won = won
        r.score = self._score
        r.step_index = self._step
        r.lifecycle_state = self._state
        r.action_mask = _all_true_mask(4)
        r.info = info
        return r^

    def reset(mut self, seed: UInt64) -> EnvStepResult:
        self._rng = seed if seed != UInt64(0) else UInt64(777)
        self._state = GAME_STATE_READY
        self._step = 0
        self._alt = Float32(42.0) + env_rand_f32(self._rng) * Float32(22.0)
        self._vy = Float32(-4.0) - env_rand_f32(self._rng) * Float32(4.0)
        self._fuel = Float32(100.0)
        self._score = Float32(0.0)
        return self._snapshot(Float32(0.0), False, "ready")

    def start_game(mut self) -> EnvStepResult:
        if self._state == GAME_STATE_READY:
            self._state = GAME_STATE_PLAYING
        return self._snapshot(Float32(0.0), False, "started")

    def pause(mut self) -> Bool:
        if self._state == GAME_STATE_PLAYING:
            self._state = GAME_STATE_PAUSED
            return True
        return False

    def resume(mut self) -> Bool:
        if self._state == GAME_STATE_PAUSED:
            self._state = GAME_STATE_PLAYING
            return True
        return False

    def replay(mut self, seed: UInt64) -> EnvStepResult:
        _ = self.reset(seed)
        return self.start_game()

    def step(mut self, action: Int) -> EnvStepResult:
        if self._state != GAME_STATE_PLAYING:
            return self._snapshot(Float32(0.0), False, "frozen")

        var a = max(0, min(3, action))
        var thrusts = [Float32(0.0), Float32(8.0), Float32(14.0), Float32(22.0)]
        var burns = [Float32(0.0), Float32(1.4), Float32(2.6), Float32(4.2)]
        var thrust = thrusts[a] if self._fuel > Float32(0.0) else Float32(0.0)
        var burn = burns[a] if self._fuel > Float32(0.0) else Float32(0.0)

        var dt = Float32(0.25)
        var acc = Float32(-9.8) + thrust
        self._alt = self._alt + self._vy * dt + Float32(0.5) * acc * dt * dt
        self._vy = self._vy + acc * dt
        self._fuel = max(Float32(0.0), self._fuel - burn)
        self._step += 1

        # Dense PID tracking feedback reward (teaches continuous velocity error minimization)
        var ideal_vy = -max(Float32(1.1), min(Float32(10.0), max(Float32(0.0), self._alt) * Float32(0.32)))
        var track_err = abs(self._vy - ideal_vy)
        var reward = Float32(1.0) - track_err * Float32(0.35) - burn * Float32(0.04)
        var won = False
        var info = "descending"
        if self._alt <= Float32(0.0):
            self._alt = Float32(0.0)
            self._state = GAME_STATE_FINISHED
            var impact = abs(self._vy)
            if impact <= Float32(2.2):
                won = True
                reward += Float32(60.0) + self._fuel * Float32(0.3) - impact * Float32(5.0)
                self._score = Float32(60.0) + self._fuel * Float32(0.3)
                info = "soft_touchdown"
            else:
                reward -= Float32(25.0) + impact * Float32(2.0)
                self._score = Float32(0.0)
                info = "hard_crash"
        elif self._step >= self._max_steps:
            self._state = GAME_STATE_FINISHED
            reward -= Float32(20.0)
            info = "timeout"
        return self._snapshot(reward, won, info)

    def heuristic_action(self) -> Int:
        # Target descent speed schedule proportional to altitude (PD feedback controller)
        var target_vy = -max(Float32(1.1), min(Float32(10.0), self._alt * Float32(0.32)))
        var err = target_vy - self._vy  # positive => falling too fast, need more thrust
        var desired_a = Float32(9.8) + err * Float32(3.6)
        if desired_a < Float32(4.0): return 0
        if desired_a < Float32(11.0): return 1
        if desired_a < Float32(18.0): return 2
        return 3

    def state_bucket(self) -> Int:
        var ideal_vy = -max(Float32(1.1), min(Float32(10.0), max(Float32(0.0), self._alt) * Float32(0.32)))
        var err = self._vy - ideal_vy  # negative = falling too fast, positive = falling too slow
        var eb = max(0, min(7, Int((err + Float32(6.0)) / Float32(1.5))))
        var ab = max(0, min(2, Int(self._alt / Float32(22.0))))
        return ab * 8 + eb

    def num_state_buckets(self) -> Int:
        return 24
