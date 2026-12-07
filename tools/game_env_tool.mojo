"""Flint v5 Pure-Mojo Dual Human/Agent Game Harness & AI Practice Arena CLI (`tools/game_env_tool.mojo`).

Subcommands:
  list                                                    List built-in rules-encoded `AgentEnv` games
  verify <big_o_warehouse|harmony_chord_band|pid_rocket_lander> [--seeds N]
                                                          Run automated `controls`/`determinism`/`bounds`/`solvability` gates
  arena <env_id> [--episodes N] [--train N]               Train Tabular Q & benchmark Random / Q / MC-Lookahead / Heuristic
"""
from std.collections import List
from std.sys import argv

from flint.ai.agent_env import AgentEnv
from flint.ai.arena import ArenaReport, run_arena_benchmark
from flint.ai.game_verify import GameVerifyReport, verify_agent_env
from flint.ai.learning_envs import (
    BigOWarehouseEnv,
    HarmonyChordBandEnv,
    PidRocketLanderEnv,
)
from flint.assets.json_write import json_quote


def _parse_int(s: String, fallback: Int) -> Int:
    try:
        return Int(s)
    except:
        return fallback


def _str_list_json(xs: List[String]) -> String:
    var out = String("[")
    for i in range(len(xs)):
        if i > 0:
            out += ","
        out += json_quote(xs[i])
    return out + "]"


def _print_verify_json(rep: GameVerifyReport):
    print(
        '{"ok":' + ("true" if rep.passed else "false")
        + ',"command":"verify","env_id":' + json_quote(rep.env_id)
        + ',"controls_ok":' + ("true" if rep.controls_ok else "false")
        + ',"determinism_ok":' + ("true" if rep.determinism_ok else "false")
        + ',"bounds_ok":' + ("true" if rep.bounds_ok else "false")
        + ',"solvability_ok":' + ("true" if rep.solvability_ok else "false")
        + ',"policy_separation_ok":' + ("true" if rep.policy_separation_ok else "false")
        + ',"random_win_rate":' + String(Float64(rep.random_win_rate))
        + ',"heuristic_win_rate":' + String(Float64(rep.heuristic_win_rate))
        + ',"random_mean_reward":' + String(Float64(rep.random_mean_reward))
        + ',"heuristic_mean_reward":' + String(Float64(rep.heuristic_mean_reward))
        + ',"issues":' + _str_list_json(rep.issues) + "}"
    )


def _print_arena_json(rep: ArenaReport):
    var arr = String("[")
    for i in range(len(rep.policies)):
        if i > 0:
            arr += ","
        ref p = rep.policies[i]
        arr += (
            '{"policy":' + json_quote(p.policy_name)
            + ',"episodes":' + String(p.episodes)
            + ',"win_rate":' + String(Float64(p.win_rate))
            + ',"mean_reward":' + String(Float64(p.mean_reward))
            + ',"mean_steps":' + String(Float64(p.mean_steps))
            + ',"mean_score":' + String(Float64(p.mean_score)) + "}"
        )
    arr += "]"
    print('{"ok":true,"command":"arena","env_id":' + json_quote(rep.env_id) + ',"policies":' + arr + "}")


def _meta_json[E: AgentEnv](env: E) -> String:
    var m = env.meta()
    return (
        '{"id":' + json_quote(m.id)
        + ',"title":' + json_quote(m.title)
        + ',"domain":' + json_quote(m.domain)
        + ',"obs_dim":' + String(m.obs_dim)
        + ',"action_count":' + String(m.action_count)
        + ',"actions":' + _str_list_json(m.action_names) + "}"
    )


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-game <list|verify|arena> [env_id] [flags]"}')
        return

    var cmd = String(args[1])

    if cmd == "list":
        var e1 = BigOWarehouseEnv()
        var e2 = HarmonyChordBandEnv()
        var e3 = PidRocketLanderEnv()
        print(
            '{"ok":true,"command":"list","count":3,"envs":['
            + _meta_json(e1) + "," + _meta_json(e2) + "," + _meta_json(e3) + "]}"
        )
        return

    if cmd == "verify":
        var env_id = String(args[2]) if len(args) >= 3 else String("big_o_warehouse")
        var seeds = 16
        var i = 3
        while i < len(args):
            if String(args[i]) == "--seeds" and i + 1 < len(args):
                seeds = _parse_int(String(args[i + 1]), 16)
                i += 2
            else:
                i += 1
        if env_id == "harmony_chord_band":
            var e = HarmonyChordBandEnv()
            _print_verify_json(verify_agent_env(e, seeds))
        elif env_id == "pid_rocket_lander":
            var e = PidRocketLanderEnv()
            _print_verify_json(verify_agent_env(e, seeds))
        else:
            var e = BigOWarehouseEnv()
            _print_verify_json(verify_agent_env(e, seeds))
        return

    if cmd == "arena":
        var env_id = String(args[2]) if len(args) >= 3 else String("big_o_warehouse")
        var episodes = 20
        var train_ep = 200
        var i = 3
        while i < len(args):
            var a = String(args[i])
            if a == "--episodes" and i + 1 < len(args):
                episodes = _parse_int(String(args[i + 1]), 20)
                i += 2
            elif a == "--train" and i + 1 < len(args):
                train_ep = _parse_int(String(args[i + 1]), 200)
                i += 2
            else:
                i += 1
        if env_id == "harmony_chord_band":
            var e = HarmonyChordBandEnv()
            _print_arena_json(run_arena_benchmark(e, episodes, train_ep))
        elif env_id == "pid_rocket_lander":
            var e = PidRocketLanderEnv()
            _print_arena_json(run_arena_benchmark(e, episodes, train_ep))
        else:
            var e = BigOWarehouseEnv()
            _print_arena_json(run_arena_benchmark(e, episodes, train_ep))
        return

    print('{"ok":false,"error":"unknown subcommand: ' + cmd + '"}')
