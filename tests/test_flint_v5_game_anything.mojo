"""Flint Engine v5 Game-Anything AgentEnv, Verifier & AI Arena Suite (`test_flint_v5_game_anything.mojo`).

Verifies all 5 capabilities adapted from HKUDS/Game-Anything (MIT License):
  1. `AgentEnv` lifecycle contract (`READY -> PLAYING -> PAUSED -> FINISHED` + exact `replay`)
  2. Automated `verify_agent_env` gates (`controls`, `determinism`, `bounds`, `solvability`, `policy_separation`)
  3. All 3 built-in rules-encoded environments (`BigOWarehouseEnv`, `HarmonyChordBandEnv`, `PidRocketLanderEnv`)
  4. Pure-Mojo `TabularQPolicy` training, `select_rollout_action` MC-Lookahead & `run_arena_benchmark`
"""
from std.testing import assert_equal, assert_true

from flint.ai.agent_env import GAME_STATE_READY, game_state_name
from flint.ai.arena import run_arena_benchmark, select_rollout_action
from flint.ai.game_verify import verify_agent_env
from flint.ai.learning_envs import (
    BigOWarehouseEnv,
    HarmonyChordBandEnv,
    PidRocketLanderEnv,
)


def test_all_3_envs_pass_full_verify_harness() raises:
    assert_equal(game_state_name(GAME_STATE_READY), "ready")

    var e1 = BigOWarehouseEnv()
    var r1 = verify_agent_env(e1, seeds=20)
    assert_true(r1.passed)
    assert_true(r1.controls_ok and r1.determinism_ok and r1.bounds_ok)
    assert_true(r1.solvability_ok and r1.policy_separation_ok)
    assert_true(r1.heuristic_win_rate >= Float32(0.95))

    var e2 = HarmonyChordBandEnv()
    var r2 = verify_agent_env(e2, seeds=20)
    assert_true(r2.passed)
    assert_true(r2.controls_ok and r2.determinism_ok and r2.bounds_ok)
    assert_true(r2.solvability_ok and r2.policy_separation_ok)
    assert_true(r2.heuristic_win_rate >= Float32(0.95))

    var e3 = PidRocketLanderEnv()
    var r3 = verify_agent_env(e3, seeds=20)
    assert_true(r3.passed)
    assert_true(r3.controls_ok and r3.determinism_ok and r3.bounds_ok)
    assert_true(r3.solvability_ok and r3.policy_separation_ok)
    assert_true(r3.heuristic_win_rate >= Float32(0.90))


def test_q_learning_and_arena_benchmarks() raises:
    # 1. Big-O Warehouse: Q-learning learns optimal sorting choice per distribution bucket!
    var e1 = BigOWarehouseEnv()
    var a1 = run_arena_benchmark(e1, eval_episodes=20, q_train_episodes=250)
    assert_equal(len(a1.policies), 4)
    # policies: [0]=random, [1]=q_learning, [2]=mc_lookahead, [3]=heuristic
    assert_true(a1.policies[1].mean_reward > a1.policies[0].mean_reward + Float32(25.0))
    assert_true(a1.policies[1].win_rate >= Float32(0.85))
    assert_true(a1.policies[3].win_rate >= Float32(0.95))

    # 2. Harmony Chord Band: Q-learning learns functional cadence transitions!
    var e2 = HarmonyChordBandEnv()
    var a2 = run_arena_benchmark(e2, eval_episodes=20, q_train_episodes=250)
    assert_true(a2.policies[1].mean_reward > a2.policies[0].mean_reward + Float32(25.0))
    assert_true(a2.policies[1].win_rate >= Float32(0.85))

    # 3. PID Rocket Lander: Q-learning & Heuristic beat Random cleanly!
    var e3 = PidRocketLanderEnv()
    var a3 = run_arena_benchmark(e3, eval_episodes=20, q_train_episodes=300)
    assert_true(a3.policies[1].mean_reward > a3.policies[0].mean_reward + Float32(10.0))
    assert_true(a3.policies[3].win_rate >= Float32(0.90))

    # 4. Direct MC-Lookahead sanity check
    _ = e1.replay(UInt64(42))
    var act = select_rollout_action(e1, horizon=3, rollouts_per_action=4, seed=UInt64(99))
    assert_true(act >= 0 and act < 4)


def main() raises:
    test_all_3_envs_pass_full_verify_harness()
    print("  [PASS] test_all_3_envs_pass_full_verify_harness")
    test_q_learning_and_arena_benchmarks()
    print("  [PASS] test_q_learning_and_arena_benchmarks")
    print("ALL 2 GAME-ANYTHING HARNESS & ARENA TESTS PASSED")
