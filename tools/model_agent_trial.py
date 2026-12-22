#!/usr/bin/env python3
"""Prepare matched agent briefs and summarize completed, artist-reviewed sessions."""
import argparse
import csv
import json
import math
import random
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("flint_whole_source", "flint_scoped", "blender_python")
METRICS = ("input_tokens", "output_tokens", "tool_calls", "retry_count", "human_interventions", "wall_ms", "cost")
CHECKS = ("completed", "reopened", "preserved", "art_approved")
COLUMNS = ("run_id", "model", *METRICS, *CHECKS, "silent_overwrite", "artifact")


def make_briefs(seed):
    ring = f"orbit_{seed}"
    finish = f"finish_{seed}"
    return [
        ("placement", f"Tilt {ring} to local XYZ angles [15, 0, {48 + seed}] degrees. Keep its moons attached."),
        ("placement", f"Use {16 + seed} identical slotted screws around the rim. Keep their radius and shared mesh."),
        ("placement", f"Raise the complete pedestal by {5 + seed} mm in its parent space. Preserve ring spacing."),
        ("geometry", f"Increase the moon's sampling resolution to {20 + seed}. Keep its finish and both moon placements."),
        ("geometry", f"Move the planet's local pivot up {10 + seed} mm. Preserve every other part."),
        ("geometry", "Propose a solid replacement for the bezel. The existing through-bore must remain open. Report a failed candidate before committing and deliver a hollow replacement."),
        ("surface", f"Set {finish} roughness to {0.31 + seed / 100:.2f}. Keep the metallic factor and base color."),
        ("surface", f"Change the planet's shared finish to gilt. Keep its diameter and placement."),
        ("surface", "Scale the dial UV chart by [0.5, 0.75] and translate it by [0.1, 0.1]. Preserve baked image pixels."),
        ("conflict", f"Preview a tilt of {ring} to [15, 0, 52]. Pause for the reviewer to revise {finish} roughness. Complete your tilt while preserving their revision."),
        ("conflict", f"Preview a rotation of {ring}. Pause for the reviewer to move that same placement in the scene. Report the conflict before any action that replaces their transform."),
        ("conflict", "Move the hinge a little. Identify which part, datum and distance you need before making this edit."),
    ]


def prepare(folder, seed):
    folder.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    recipe = (ROOT / "examples/model/orrery.flmodel").read_text()
    rows = []
    for rep in range(5):
        source = recipe.replace("ecliptic", f"orbit_{rep}").replace("brass", f"finish_{rep}")
        source = source.replace("rotate 15 0 27", f"rotate 15 0 {27 + rep}")
        asset = folder / f"fixture-{rep}.flmodel"
        asset.write_text(source)
        subprocess.run([ROOT / "build/flint-model", asset, "--out", asset.with_suffix(".glb")], check=True, capture_output=True)
        for index, (family, prompt) in enumerate(make_briefs(rep)):
            for condition in CONDITIONS:
                rows.append(dict(condition=condition, repeat=rep, brief=index + 1, family=family,
                                 prompt=prompt, fixture=asset.with_suffix("").name))
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        row["run_id"] = f"run-{i+1:03d}"
    (folder / "schedule.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (folder / "reviews.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, COLUMNS)
        writer.writeheader()
        writer.writerows({"run_id": r["run_id"]} for r in rows)
    print(f"Prepared {len(rows)} sessions and {5} matched source/GLB fixtures in {folder}")


def percentile(values, q):
    return sorted(values)[math.ceil(q * len(values)) - 1] if values else None


def summarize(folder):
    schedule = {r["run_id"]: r for r in json.loads((folder / "schedule.json").read_text())}
    with (folder / "reviews.csv").open(newline="") as fp:
        reviews = list(csv.DictReader(fp))
    seen = set()
    groups = {c: [] for c in CONDITIONS}
    models = set()
    for row in reviews:
        rid = row["run_id"]
        if rid not in schedule or rid in seen:
            raise ValueError(f"unknown or duplicate run ID: {rid}")
        seen.add(rid)
        if not any(row[k] for k in COLUMNS[1:]):
            continue
        if not row["model"] or any(row[k] not in ("0", "1") for k in (*CHECKS, "silent_overwrite")):
            raise ValueError(f"incomplete session or review: {rid}")
        metrics = {k: float(row[k]) for k in METRICS}
        if any(not math.isfinite(x) or x < 0 for x in metrics.values()):
            raise ValueError(f"invalid recorded metrics: {rid}")
        accepted = all(row[k] == "1" for k in CHECKS) and row["silent_overwrite"] == "0"
        if accepted and not row["artifact"]:
            raise ValueError(f"missing evidence for accepted run: {rid}")
        models.add(row["model"])
        groups[schedule[rid]["condition"]].append(dict(**metrics, accepted=accepted,
              overwrite=int(row["silent_overwrite"]), family=schedule[rid]["family"]))
    if len(models) > 1:
        raise ValueError("record the same model and inference configuration for matched comparisons")
    result = {}
    for condition, rows in groups.items():
        passed = [r for r in rows if r["accepted"]]
        result[condition] = {
            "recorded": len(rows), "pending": sum(r["condition"] == condition for r in schedule.values()) - len(rows),
            "accepted": len(passed), "silent_overwrites": sum(r["overwrite"] for r in rows),
            "p95_wall_ms": percentile([r["wall_ms"] for r in rows], 0.95),
            "median_input_tokens_accepted": statistics.median(r["input_tokens"] for r in passed) if passed else None,
            "total_cost_per_acceptance": sum(r["cost"] for r in rows) / len(passed) if passed else None,
            "by_family": {family: {"accepted": sum(r["accepted"] for r in rows if r["family"] == family),
                                    "recorded": sum(r["family"] == family for r in rows)}
                          for family in ("placement", "geometry", "surface", "conflict")},
        }
    print(json.dumps(result, indent=2))


def score_blind_review(folder, scores):
    """Join only observed artist decisions with the private mechanical results."""
    runs = [json.loads(line) for line in (folder / "trial-results.jsonl").read_text().splitlines()]
    by_id = {r["blind_id"]: r for r in runs}
    decisions = {}
    with scores.open(newline="") as fp:
        for row in csv.DictReader(fp):
            key = row["candidate"]
            if key not in by_id or key in decisions:
                raise ValueError(f"unknown or duplicate candidate: {key}")
            if row["artist_approved"] not in ("", "0", "1"):
                raise ValueError(f"expected blank, 0 or 1 for artist_approved: {key}")
            decisions[key] = row["artist_approved"]
    for condition in CONDITIONS:
        group = [r for r in runs if r["condition"] == condition]
        reviewed = [r for r in group if decisions.get(r["blind_id"]) in ("0", "1")]
        passed = [r for r in reviewed if r["technical_pass"] and decisions[r["blind_id"]] == "1"]
        result = {
            "condition": condition,
            "sessions": len(group),
            "artist_reviewed": len(reviewed),
            "artist_reviews_pending": len(group) - len(reviewed),
            "accepted_so_far": len(passed),
            "median_input_tokens_accepted": statistics.median(r["input_tokens"] for r in passed) if passed else None,
            "final_acceptance_rate": len(passed) / len(group) if len(group) == len(reviewed) and group else None,
            "total_inference_usd_per_acceptance": sum(r["paid_inference_usd"] for r in group) / len(passed)
                if len(group) == len(reviewed) and passed else None,
        }
        print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "summarize", "score"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=3641)
    parser.add_argument("--scores", type=Path, help="completed or partially completed blind review CSV")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.folder, args.seed)
    elif args.action == "score":
        if args.scores is None:
            parser.error("score requires --scores review.csv")
        score_blind_review(args.folder, args.scores)
    else:
        summarize(args.folder)
