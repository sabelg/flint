---
name: flint-game-anything
description: Workflow for turning any learning domain or game concept into a verified dual Human + RL Agent Environment in 100% Pure Mojo 1.2 for Flint Engine v5 (`AgentEnv`, `game_verify`, `arena`, `flint game`).
---

# Flint Game-Anything — Dual Human & AI Practice Game Harness

Adapted from **HKUDS/Game-Anything** (MIT License) for **Flint Engine v5 (100% Pure Mojo 1.2)**.

> CLI examples below use the global `flint` command (fallback if not on `PATH`: `python3 tools/flint_cli.py <cmd>`).

## 1. Core Loop: Learn → Build → Verify → Play → Improve
1. **Encode Domain Rules as Mechanics**: Never write passive multiple-choice quizzes. Embed the real decision tradeoffs (e.g., algorithmic complexity costs, harmonic cadence rules, feedback control physics) directly into state transitions and rewards.
2. **Implement `AgentEnv` (`flint.ai.agent_env`)**:
   - Deterministic seeded `reset(seed)` opening strictly in `GAME_STATE_READY` with clear `goal_text` and `rules_summary`.
   - Enforced `READY -> PLAYING -> PAUSED -> FINISHED` lifecycle: `step()` MUST be a strict no-op (zero state change, zero reward) when in `READY`, `PAUSED`, or `FINISHED`.
   - `replay(seed)` resets to the exact initial `PLAYING` state.
   - Provide a domain-informed `heuristic_action()` baseline and compact `state_bucket()` for tabular RL.

## 2. Mandatory Automated Verification Gate
Run the Pure-Mojo harness verifier before shipping any game:
```bash
flint game verify <env_id> --seeds 24
```
Confirm all 4 gates pass:
- `controls_ok`: ready-freeze, pause-freeze, resume, and exact replay reset.
- `determinism_ok`: identical `(seed, actions)` reproduces bit-exact observations & rewards.
- `bounds_ok`: finite observations/rewards and valid `action_mask`.
- `solvability_ok` & `policy_separation_ok`: domain heuristic beats random baseline cleanly across seeds.

## 3. AI Practice Arena Benchmarking
Train and benchmark `random`, `q_learning`, `mc_lookahead`, and `heuristic` policies head-to-head in milliseconds:
```bash
flint game arena <env_id> --episodes 30 --train 250
```
