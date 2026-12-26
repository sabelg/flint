#!/usr/bin/env python3
"""Flint-Bench: Open Deterministic AI-3D Agent Benchmark Harness (`tools/flint_bench.py`).

100% Python stdlib-only benchmark harness defining deterministic 3D authoring tasks across
4 core modalities (layout, lookdev, gameplay, playtest), scored via Flint Studio MCP v2 metrics:
  - Visual FLIP mean (`studio.ratchet_verify` / `render.capture_multiview`)
  - Semantic zero-floating / zero-penetration geometry checks (`scene.inspect_semantic`)
  - Autonomous RL-policy PIE playtest pass rate (`pie.run_playtest` with `rl_explorer` / `rl_adversarial`)
  - Turn count and wall-clock latency within per-task budgets

Emits reproducible JSON reports (`bench_report.json`) and GitHub-flavored Markdown leaderboards
(`leaderboard.md`) with a deterministic SHA-256 suite digest.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

BENCH_SCHEMA_VERSION = 1
CATEGORIES = ("layout", "lookdev", "gameplay", "playtest")


@dataclasses.dataclass(frozen=True)
class BenchTask:
    """Single deterministic 3D authoring benchmark task specification."""

    task_id: str
    category: str  # layout | lookdev | gameplay | playtest
    title: str
    prompt: str
    seed: int
    max_turns: int
    max_latency_ms: float
    max_flip_mean: float
    max_floating: int
    max_penetrations: int
    require_pie_pass: bool
    mcp_steps: Tuple[Tuple[str, Dict[str, Any]], ...]


def default_bench_tasks() -> List[BenchTask]:
    """Returns the canonical deterministic 8-task Flint-Bench suite across all 4 modalities."""
    return [
        BenchTask(
            task_id="layout_courtyard_composition",
            category="layout",
            title="Courtyard Composition (Zero-Floating)",
            prompt="Compose a grounded stone courtyard with 4 pillars and a central fountain with zero floating or intersecting props.",
            seed=101,
            max_turns=8,
            max_latency_ms=4000.0,
            max_flip_mean=0.18,
            max_floating=0,
            max_penetrations=0,
            require_pie_pass=False,
            mcp_steps=(
                ("ecs.spawn_entity", {"name": "CourtyardFloor", "position": [0.0, 0.0, 0.0], "scale": [16.0, 0.5, 16.0]}),
                ("ecs.spawn_entity", {"name": "PillarNW", "position": [-4.0, 1.5, -4.0], "scale": [1.0, 3.0, 1.0]}),
                ("ecs.spawn_entity", {"name": "PillarNE", "position": [4.0, 1.5, -4.0], "scale": [1.0, 3.0, 1.0]}),
                ("scene.inspect_semantic", {}),
            ),
        ),
        BenchTask(
            task_id="layout_vertical_keep",
            category="layout",
            title="Vertical Keep Blockout",
            prompt="Build a tiered keep entrance using WorldRecipeGraph terrain and grounded battlements.",
            seed=102,
            max_turns=10,
            max_latency_ms=5000.0,
            max_flip_mean=0.20,
            max_floating=0,
            max_penetrations=0,
            require_pie_pass=False,
            mcp_steps=(
                ("world.build_recipe", {"grid_size": 16, "cell_size_m": 2.0, "amplitude_m": 6.0, "seed": 102, "spawn": True}),
                ("scene.inspect_semantic", {}),
            ),
        ),
        BenchTask(
            task_id="lookdev_flook_stylized",
            category="lookdev",
            title="Stylized .flook Lookdev & Wipe Parity",
            prompt="Apply Spider-Verse halftone .flook profile, configure split-wipe curtain at 0.5, and pass quality ratchet.",
            seed=201,
            max_turns=6,
            max_latency_ms=4000.0,
            max_flip_mean=0.14,
            max_floating=0,
            max_penetrations=0,
            require_pie_pass=False,
            mcp_steps=(
                ("flook.set_wipe", {"enabled": True, "wipe_x_norm": 0.5, "preset": "spiderverse"}),
                ("studio.ratchet_verify", {"auto_rollback": False, "width": 96, "height": 64}),
            ),
        ),
        BenchTask(
            task_id="lookdev_arcane_shader_ir",
            category="lookdev",
            title="Arcane Painterly Shader IR Inspection",
            prompt="Apply Arcane painterly lookdev, compile stylized surface shader, and inspect SSA IR cleanly.",
            seed=202,
            max_turns=6,
            max_latency_ms=4000.0,
            max_flip_mean=0.15,
            max_floating=0,
            max_penetrations=0,
            require_pie_pass=False,
            mcp_steps=(
                ("flook.set_wipe", {"enabled": True, "wipe_x_norm": 0.35, "preset": "arcane"}),
                ("studio.inspect_graph", {"mode": "shader_ir", "eject_mojo": True}),
                ("studio.ratchet_verify", {"auto_rollback": False, "width": 96, "height": 64}),
            ),
        ),
        BenchTask(
            task_id="gameplay_combat_arena",
            category="gameplay",
            title="Combat & Destructible Encounter",
            prompt="Author a combat hero with hitbox/hurtbox, quest log, and Voronoi-destructible cover.",
            seed=301,
            max_turns=8,
            max_latency_ms=4500.0,
            max_flip_mean=0.22,
            max_floating=0,
            max_penetrations=0,
            require_pie_pass=True,
            mcp_steps=(
                ("ecs.spawn_entity", {"name": "PlayerHero", "position": [0.0, 0.5, 0.0]}),
                ("gameplay.configure_entity", {"max_hp": 120.0, "base_damage": 25.0, "hitbox": True, "hurtbox": True, "quest_log": True}),
                ("pie.run_playtest", {"mode": "rl_explorer", "rl_arenas": 16, "max_ticks": 30, "seed": 301}),
            ),
        ),
        BenchTask(
            task_id="gameplay_audio_copilot",
            category="gameplay",
            title="Adaptive Cycles & Spatial Audio Mix",
            prompt="Score the level with a Cycles groove and FOA storm soundscape with zero clipping.",
            seed=302,
            max_turns=6,
            max_latency_ms=4000.0,
            max_flip_mean=0.25,
            max_floating=0,
            max_penetrations=0,
            require_pie_pass=False,
            mcp_steps=(
                ("audio.configure_spatial", {"wind": 0.4, "rain": 0.2, "rt60_sec": 1.3, "wet_mix": 0.3}),
                ("audio.eval_cycles_pattern", {"code": 'd1 $ s "bd sn hh*4" # gain 0.75', "bpm": 120.0, "duration_sec": 0.25}),
                ("audio.inspect_spectrum_lufs", {"duration_sec": 0.25, "include_biome": True}),
            ),
        ),
        BenchTask(
            task_id="playtest_rl_explorer_coverage",
            category="playtest",
            title="RL Explorer Coverage & Reachability",
            prompt="Run FlintGym v2 rl_explorer across 32 arenas to verify arena reachability and zero soft-locks.",
            seed=401,
            max_turns=6,
            max_latency_ms=5000.0,
            max_flip_mean=0.22,
            max_floating=0,
            max_penetrations=0,
            require_pie_pass=True,
            mcp_steps=(
                ("ecs.spawn_entity", {"name": "PlayerBot", "position": [0.0, 0.5, 0.0]}),
                ("pie.run_playtest", {"mode": "rl_explorer", "rl_arenas": 32, "max_ticks": 36, "seed": 401}),
            ),
        ),
        BenchTask(
            task_id="playtest_rl_adversarial_zero_escape",
            category="playtest",
            title="RL Adversarial Zero-Escape QA",
            prompt="Run FlintGym v2 rl_adversarial fuzzing and verify zero collision escapes, zero fall-outs, and valid .flrp repro.",
            seed=402,
            max_turns=6,
            max_latency_ms=5000.0,
            max_flip_mean=0.22,
            max_floating=0,
            max_penetrations=0,
            require_pie_pass=True,
            mcp_steps=(
                ("ecs.spawn_entity", {"name": "PlayerFuzz", "position": [0.0, 0.5, 0.0]}),
                ("pie.run_playtest", {"mode": "rl_adversarial", "rl_arenas": 32, "max_ticks": 36, "seed": 402}),
            ),
        ),
    ]


def compute_suite_digest(tasks: Sequence[BenchTask]) -> str:
    """Computes a stable SHA-256 digest over task definitions for reproducible leaderboards."""
    payload = [dataclasses.asdict(t) for t in tasks]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclasses.dataclass
class TaskMetrics:
    """Measured Flint Studio MCP metrics for a single task execution."""

    task_id: str
    category: str
    flip_mean: float = 0.0
    floating_count: int = 0
    penetration_count: int = 0
    pie_passed: bool = True
    pie_violations: int = 0
    turns: int = 1
    tool_calls: int = 1
    latency_ms: float = 0.0
    audio_clipping: bool = False
    error: str = ""


@dataclasses.dataclass
class TaskScore:
    """Deterministic breakdown of a single task's score (`0.0..100.0`)."""

    task_id: str
    category: str
    passed: bool
    total_score: float
    visual_score: float
    semantic_score: float
    playtest_score: float
    efficiency_score: float
    metrics: TaskMetrics


def score_task(task: BenchTask, metrics: TaskMetrics) -> TaskScore:
    """Deterministically scores a task execution in `[0.0, 100.0]` from Flint MCP metrics.

    Weighting:
      - Visual FLIP fidelity: 30 pts
      - Semantic zero-floating / zero-penetration hygiene: 30 pts
      - PIE playtest pass rate & zero violations: 25 pts
      - Efficiency (turns & wall-clock latency within budget): 15 pts
    """
    if metrics.error:
        return TaskScore(
            task_id=task.task_id,
            category=task.category,
            passed=False,
            total_score=0.0,
            visual_score=0.0,
            semantic_score=0.0,
            playtest_score=0.0,
            efficiency_score=0.0,
            metrics=metrics,
        )

    flip = max(0.0, min(1.0, float(metrics.flip_mean)))
    if not math.isfinite(flip):
        flip = 1.0
    visual_ratio = max(0.0, 1.0 - (flip / max(0.05, task.max_flip_mean)) * 0.5) if flip <= task.max_flip_mean else max(0.0, 0.5 * (1.0 - flip))
    visual_score = round(30.0 * visual_ratio, 2)

    float_excess = max(0, metrics.floating_count - task.max_floating)
    pen_excess = max(0, metrics.penetration_count - task.max_penetrations)
    sem_pen = min(30.0, float_excess * 10.0 + pen_excess * 12.0)
    semantic_score = round(max(0.0, 30.0 - sem_pen), 2)

    if task.require_pie_pass:
        if metrics.pie_passed and metrics.pie_violations == 0:
            playtest_score = 25.0
        else:
            playtest_score = round(max(0.0, 10.0 - metrics.pie_violations * 5.0), 2)
    else:
        playtest_score = 25.0 if not metrics.audio_clipping else 15.0

    turn_ratio = min(1.0, float(max(1, task.max_turns)) / float(max(1, metrics.turns))) if metrics.turns > task.max_turns else 1.0
    lat_ratio = min(1.0, float(max(1.0, task.max_latency_ms)) / float(max(1.0, metrics.latency_ms))) if metrics.latency_ms > task.max_latency_ms else 1.0
    efficiency_score = round(15.0 * (0.65 * turn_ratio + 0.35 * lat_ratio), 2)

    total = round(min(100.0, visual_score + semantic_score + playtest_score + efficiency_score), 2)
    passed = (
        flip <= task.max_flip_mean
        and metrics.floating_count <= task.max_floating
        and metrics.penetration_count <= task.max_penetrations
        and (not task.require_pie_pass or (metrics.pie_passed and metrics.pie_violations == 0))
        and not metrics.audio_clipping
        and metrics.turns <= task.max_turns
    )
    return TaskScore(
        task_id=task.task_id,
        category=task.category,
        passed=passed,
        total_score=total,
        visual_score=visual_score,
        semantic_score=semantic_score,
        playtest_score=playtest_score,
        efficiency_score=efficiency_score,
        metrics=metrics,
    )


class McpStdioClient:
    """Stdlib-only JSON-RPC 2.0 MCP v2 stdio client talking to `flint-studio --mcp-stdio`."""

    def __init__(self, command: Sequence[str], cwd: Optional[str] = None, timeout_sec: float = 30.0):
        self.command = list(command)
        self.cwd = cwd
        self.timeout_sec = timeout_sec
        self._proc: Optional[subprocess.Popen[str]] = None
        self._next_id = 1

    def __enter__(self) -> "McpStdioClient":
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=self.cwd,
            bufsize=1,
        )
        self.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "flint-bench", "version": "1.0"},
            },
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                self._proc.kill()
            self._proc = None

    def request(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req_id = self._next_id
        self._next_id += 1
        line = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        raw = self._proc.stdout.readline()
        if not raw:
            err_tail = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"MCP server closed stdout during {method}: {err_tail.strip()}")
        return json.loads(raw)

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        resp = self.request("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp:
            return {"ok": False, "error": str(resp["error"])}
        result = resp.get("result", {})
        content = result.get("content", [])
        if content and isinstance(content, list) and isinstance(content[0], dict) and "text" in content[0]:
            try:
                return json.loads(content[0]["text"])
            except json.JSONDecodeError:
                return {"ok": True, "raw": content[0]["text"]}
        return result


class MockMcpSession:
    """Deterministic in-process MCP session simulator for offline CI & unit testing."""

    def __init__(self, profile: str = "golden"):
        self.profile = profile

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if self.profile == "degraded":
            if name == "scene.inspect_semantic":
                return {"ok": True, "floating_count": 2, "penetration_count": 1}
            if name == "studio.ratchet_verify":
                return {"ok": True, "passed": False, "flip_mean": 0.34, "live_floating": 1, "live_penetrations": 0}
            if name == "pie.run_playtest":
                return {"ok": True, "passed": False, "violation_count": 2, "rl_arenas": int(arguments.get("rl_arenas", 16))}
            if name == "audio.inspect_spectrum_lufs":
                return {"ok": True, "report": {"clipping": True, "integrated_lufs": -5.0}}
            return {"ok": True}

        if self.profile == "fast_baseline":
            if name == "scene.inspect_semantic":
                return {"ok": True, "floating_count": 0, "penetration_count": 0}
            if name == "studio.ratchet_verify":
                return {"ok": True, "passed": True, "flip_mean": 0.11, "live_floating": 0, "live_penetrations": 0}
            if name == "pie.run_playtest":
                return {"ok": True, "passed": True, "violation_count": 0, "rl_arenas": int(arguments.get("rl_arenas", 16)), "coverage_cells": 24}
            if name == "audio.inspect_spectrum_lufs":
                return {"ok": True, "report": {"clipping": False, "integrated_lufs": -16.2}}
            return {"ok": True}

        # Default: deterministic golden profile
        if name == "scene.inspect_semantic":
            return {"ok": True, "floating_count": 0, "penetration_count": 0}
        if name == "studio.ratchet_verify":
            return {"ok": True, "passed": True, "flip_mean": 0.04, "live_floating": 0, "live_penetrations": 0}
        if name == "pie.run_playtest":
            return {"ok": True, "passed": True, "violation_count": 0, "rl_arenas": int(arguments.get("rl_arenas", 32)), "coverage_cells": 42}
        if name == "audio.inspect_spectrum_lufs":
            return {"ok": True, "report": {"clipping": False, "integrated_lufs": -15.8}}
        return {"ok": True}


def run_task_on_session(
    task: BenchTask,
    session: Any,
    clock: Callable[[], float] = time.perf_counter,
) -> TaskScore:
    """Executes `task.mcp_steps` on `session` (live `McpStdioClient` or `MockMcpSession`) and scores metrics."""
    t0 = clock()
    metrics = TaskMetrics(task_id=task.task_id, category=task.category, turns=0, tool_calls=0)
    try:
        for tool_name, tool_args in task.mcp_steps:
            metrics.turns += 1
            metrics.tool_calls += 1
            res = session.call_tool(tool_name, tool_args)
            if not isinstance(res, dict):
                continue
            if res.get("ok") is False and tool_name not in ("studio.ratchet_verify", "pie.run_playtest"):
                metrics.error = str(res.get("error", "tool_failed"))
                break
            if tool_name == "scene.inspect_semantic":
                metrics.floating_count = max(metrics.floating_count, int(res.get("floating_count", 0)))
                metrics.penetration_count = max(metrics.penetration_count, int(res.get("penetration_count", 0)))
            elif tool_name == "studio.ratchet_verify":
                if "flip_mean" in res:
                    metrics.flip_mean = float(res["flip_mean"])
                metrics.floating_count = max(metrics.floating_count, int(res.get("live_floating", res.get("floating_count", 0))))
                metrics.penetration_count = max(metrics.penetration_count, int(res.get("live_penetrations", res.get("penetration_count", 0))))
            elif tool_name == "pie.run_playtest":
                metrics.pie_passed = bool(res.get("passed", False))
                metrics.pie_violations = int(res.get("violation_count", 0))
            elif tool_name in ("audio.inspect_spectrum_lufs", "audio.eval_cycles_pattern"):
                rep = res.get("report", res.get("spectrum_lufs", {}))
                if isinstance(rep, dict) and bool(rep.get("clipping", False)):
                    metrics.audio_clipping = True
    except Exception as exc:
        metrics.error = str(exc)

    metrics.latency_ms = round(max(0.0, (clock() - t0) * 1000.0), 3)
    return score_task(task, metrics)


def aggregate_agent_run(agent_name: str, task_scores: Sequence[TaskScore]) -> Dict[str, Any]:
    """Computes per-category subscores and aggregate leaderboard statistics for one agent."""
    n = max(1, len(task_scores))
    cat_buckets: Dict[str, List[float]] = {c: [] for c in CATEGORIES}
    pie_tasks = [s for s in task_scores if s.category == "playtest" or s.task_id == "gameplay_combat_arena"]
    pie_pass_rate = (
        sum(1 for s in pie_tasks if s.metrics.pie_passed and s.metrics.pie_violations == 0) / float(len(pie_tasks))
        if pie_tasks
        else 1.0
    )
    for s in task_scores:
        cat_buckets.setdefault(s.category, []).append(s.total_score)

    cat_means = {
        c: round(sum(vals) / float(len(vals)), 2) if vals else 0.0
        for c, vals in cat_buckets.items()
    }
    latencies = sorted(s.metrics.latency_ms for s in task_scores)
    p50_lat = latencies[len(latencies) // 2] if latencies else 0.0
    return {
        "agent": agent_name,
        "overall_score": round(sum(s.total_score for s in task_scores) / float(n), 2),
        "pass_rate": round(sum(1 for s in task_scores if s.passed) / float(n), 4),
        "pie_pass_rate": round(pie_pass_rate, 4),
        "mean_flip": round(sum(s.metrics.flip_mean for s in task_scores) / float(n), 4),
        "total_floating": sum(s.metrics.floating_count for s in task_scores),
        "total_penetrations": sum(s.metrics.penetration_count for s in task_scores),
        "mean_turns": round(sum(s.metrics.turns for s in task_scores) / float(n), 2),
        "median_latency_ms": round(p50_lat, 2),
        "category_scores": cat_means,
        "tasks": [
            {
                "task_id": s.task_id,
                "category": s.category,
                "passed": s.passed,
                "total_score": s.total_score,
                "visual_score": s.visual_score,
                "semantic_score": s.semantic_score,
                "playtest_score": s.playtest_score,
                "efficiency_score": s.efficiency_score,
                "metrics": dataclasses.asdict(s.metrics),
            }
            for s in task_scores
        ],
    }


def build_benchmark_report(
    tasks: Sequence[BenchTask],
    agent_runs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Builds the canonical deterministic JSON benchmark report sorted by overall score descending."""
    ranked = sorted(
        agent_runs,
        key=lambda r: (-float(r["overall_score"]), -float(r["pass_rate"]), str(r["agent"])),
    )
    return {
        "schema": "flint-bench",
        "version": BENCH_SCHEMA_VERSION,
        "suite_digest": compute_suite_digest(tasks),
        "task_count": len(tasks),
        "categories": list(CATEGORIES),
        "leaderboard": ranked,
    }


def render_markdown_leaderboard(report: Dict[str, Any]) -> str:
    """Renders a reproducible GitHub-flavored Markdown leaderboard from a `Flint-Bench` report."""
    lines = [
        "# Flint-Bench AI-3D Agent Leaderboard",
        "",
        f"- **Schema**: `flint-bench` v{report['version']}",
        f"- **Suite Digest**: `{report['suite_digest']}` ({report['task_count']} deterministic tasks)",
        "",
        "| Rank | Agent | Overall | Pass % | Layout | Lookdev | Gameplay | Playtest | Mean FLIP | Float/Pen | PIE Pass % | Avg Turns | p50 ms |",
        "| :-: | :--- | --: | --: | --: | --: | --: | --: | --: | :-: | --: | --: | --: |",
    ]
    for idx, row in enumerate(report.get("leaderboard", []), start=1):
        cats = row.get("category_scores", {})
        lines.append(
            f"| {idx} | **{row['agent']}** | {row['overall_score']:.2f} | "
            f"{row['pass_rate'] * 100.0:.1f}% | "
            f"{cats.get('layout', 0.0):.1f} | {cats.get('lookdev', 0.0):.1f} | "
            f"{cats.get('gameplay', 0.0):.1f} | {cats.get('playtest', 0.0):.1f} | "
            f"{row['mean_flip']:.3f} | {row['total_floating']}/{row['total_penetrations']} | "
            f"{row['pie_pass_rate'] * 100.0:.1f}% | {row['mean_turns']:.2f} | {row['median_latency_ms']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_report_artifacts(report: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    """Writes reproducible `bench_report.json` and `leaderboard.md` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "bench_report.json"
    md_path = out_dir / "leaderboard.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_leaderboard(report), encoding="utf-8")
    return json_path, md_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Flint-Bench: Open Deterministic AI-3D Agent Benchmark")
    parser.add_argument("--out-dir", default="build/flint_bench", help="Output directory for JSON/Markdown reports")
    parser.add_argument("--mode", choices=("mock", "live-mcp"), default="mock", help="Run against deterministic mock or live Flint Studio --mcp-stdio")
    parser.add_argument("--studio-cmd", default="build/flint-studio --mcp-stdio", help="Command used in --mode live-mcp")
    parser.add_argument("--agent-name", default="flint-golden", help="Agent label recorded in the leaderboard")
    parser.add_argument("--category", choices=("all",) + CATEGORIES, default="all", help="Filter tasks by category")
    args = parser.parse_args(argv)

    tasks = default_bench_tasks()
    if args.category != "all":
        tasks = [t for t in tasks if t.category == args.category]

    runs: List[Dict[str, Any]] = []
    if args.mode == "mock":
        for name, prof in ((args.agent_name, "golden"), ("baseline-fast", "fast_baseline"), ("baseline-degraded", "degraded")):
            sess = MockMcpSession(profile=prof)
            scores = [run_task_on_session(t, sess) for t in tasks]
            runs.append(aggregate_agent_run(name, scores))
    else:
        cmd_parts = args.studio_cmd.split()
        with McpStdioClient(cmd_parts) as client:
            scores = [run_task_on_session(t, client) for t in tasks]
            runs.append(aggregate_agent_run(args.agent_name, scores))

    report = build_benchmark_report(tasks, runs)
    json_p, md_p = write_report_artifacts(report, Path(args.out_dir))
    print(f"Flint-Bench complete (digest={report['suite_digest']}, tasks={report['task_count']}):")
    print(f"  JSON:     {json_p}")
    print(f"  Markdown: {md_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
