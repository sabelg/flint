#!/usr/bin/env python3
"""Unit tests for Flint-Bench (`tools/flint_bench.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flint_bench as fb  # noqa: E402


class TestFlintBench(unittest.TestCase):
    def test_suite_covers_all_four_modalities_and_digest_is_deterministic(self) -> None:
        tasks = fb.default_bench_tasks()
        self.assertGreaterEqual(len(tasks), 8)
        cats = {t.category for t in tasks}
        self.assertEqual(cats, {"layout", "lookdev", "gameplay", "playtest"})
        d1 = fb.compute_suite_digest(tasks)
        d2 = fb.compute_suite_digest(fb.default_bench_tasks())
        self.assertEqual(d1, d2)
        self.assertEqual(len(d1), 16)

    def test_scoring_rewards_clean_run_and_penalizes_violations(self) -> None:
        task = fb.default_bench_tasks()[0]  # layout_courtyard_composition
        clean = fb.score_task(
            task,
            fb.TaskMetrics(
                task_id=task.task_id,
                category=task.category,
                flip_mean=0.02,
                floating_count=0,
                penetration_count=0,
                pie_passed=True,
                pie_violations=0,
                turns=3,
                tool_calls=4,
                latency_ms=120.0,
            ),
        )
        self.assertTrue(clean.passed)
        self.assertGreater(clean.total_score, 95.0)

        broken = fb.score_task(
            task,
            fb.TaskMetrics(
                task_id=task.task_id,
                category=task.category,
                flip_mean=0.45,
                floating_count=2,
                penetration_count=1,
                pie_passed=False,
                pie_violations=2,
                turns=task.max_turns + 4,
                tool_calls=12,
                latency_ms=task.max_latency_ms * 2.0,
            ),
        )
        self.assertFalse(broken.passed)
        self.assertLess(broken.total_score, clean.total_score - 40.0)

        errored = fb.score_task(
            task,
            fb.TaskMetrics(task_id=task.task_id, category=task.category, error="mcp_timeout"),
        )
        self.assertFalse(errored.passed)
        self.assertEqual(errored.total_score, 0.0)

    def test_mock_session_leaderboard_ranking_and_artifacts(self) -> None:
        tasks = fb.default_bench_tasks()
        t_clock = [0.0]

        def deterministic_clock() -> float:
            t_clock[0] += 0.015
            return t_clock[0]

        golden_scores = [fb.run_task_on_session(t, fb.MockMcpSession("golden"), clock=deterministic_clock) for t in tasks]
        fast_scores = [fb.run_task_on_session(t, fb.MockMcpSession("fast_baseline"), clock=deterministic_clock) for t in tasks]
        deg_scores = [fb.run_task_on_session(t, fb.MockMcpSession("degraded"), clock=deterministic_clock) for t in tasks]

        report = fb.build_benchmark_report(
            tasks,
            [
                fb.aggregate_agent_run("agent-degraded", deg_scores),
                fb.aggregate_agent_run("agent-golden", golden_scores),
                fb.aggregate_agent_run("agent-fast", fast_scores),
            ],
        )
        lb = report["leaderboard"]
        self.assertEqual([r["agent"] for r in lb], ["agent-golden", "agent-fast", "agent-degraded"])
        self.assertEqual(lb[0]["pass_rate"], 1.0)
        self.assertEqual(lb[0]["total_floating"], 0)
        self.assertEqual(lb[0]["total_penetrations"], 0)
        self.assertGreater(lb[2]["total_floating"], 0)
        self.assertLess(lb[2]["pie_pass_rate"], 1.0)

        with tempfile.TemporaryDirectory(prefix="flint_bench_test_") as td:
            json_p, md_p = fb.write_report_artifacts(report, Path(td))
            self.assertTrue(json_p.is_file())
            self.assertTrue(md_p.is_file())
            loaded = json.loads(json_p.read_text(encoding="utf-8"))
            self.assertEqual(loaded["suite_digest"], report["suite_digest"])
            self.assertEqual(len(loaded["leaderboard"]), 3)
            md = md_p.read_text(encoding="utf-8")
            self.assertIn("# Flint-Bench AI-3D Agent Leaderboard", md)
            self.assertIn("agent-golden", md)
            self.assertIn("agent-degraded", md)

    def test_cli_mock_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="flint_bench_cli_") as td:
            rc = fb.main(["--mode", "mock", "--out-dir", td, "--agent-name", "ci-golden"])
            self.assertEqual(rc, 0)
            self.assertTrue((Path(td) / "bench_report.json").is_file())
            self.assertTrue((Path(td) / "leaderboard.md").is_file())


if __name__ == "__main__":
    unittest.main()
