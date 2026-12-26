#!/usr/bin/env python3
"""Replay matched model revisions via both live Flint interfaces and compare reopened GLBs."""
import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_studio_model_workshop import MODEL, open_studio


@dataclass(frozen=True)
class Edit:
    kind: str
    key: str
    field: str
    value: object
    old: str
    new: str
    rejects: bool = False


def briefs(i):
    angle = 48 + i
    return [
        Edit("placement", "ecliptic", "rotation_deg", [15, 0, angle], "rotate 15 0 27", f"rotate 15 0 {angle}"),
        Edit("placement", "outer_planet", "position_m", [0.70 + i / 100, 0, 0],
             "at 0.715 0 0", f"at {0.70 + i / 100} 0 0"),
        Edit("pattern", "screw", "count", 14 + i, "slotted_screw 24 1.052", f"slotted_screw {14 + i} 1.052"),
        Edit("pattern", "division", "radius_m", 0.80 + i / 100, "index_stud 36 0.94",
             f"index_stud 36 {0.80 + i / 100}"),
        Edit("part", "moon", "resolution", 20 + i, "part moon material porcelain resolution 16",
             f"part moon material porcelain resolution {20 + i}"),
        Edit("part", "planet", "pivot_m", [0, 0.01 * (1 + i), 0], "part planet material lapis resolution 20",
             f"part planet material lapis resolution 20 pivot 0 {0.01 * (1 + i)} 0"),
        Edit("part", "planet", "material", "gilt", "part planet material lapis", "part planet material gilt"),
        Edit("material", "brass", "roughness", 0.31 + i / 100, "0.15 0.91 0.25",
             f"0.15 0.91 {0.31 + i / 100}"),
        Edit("material", "copper", "metallic", 0.90 + i / 100, "0.10 0.80 0.30",
             f"0.10 {0.90 + i / 100} 0.30"),
        Edit("material", "lapis", "color_linear", [0.03, 0.12 + i / 100, 0.40],
             "lapis 0.022 0.082 0.36", f"lapis 0.03 {0.12 + i / 100} 0.40"),
        Edit("part", "bezel", "geometry", "box 1 1 1",
             "lathe 96 0.96 0 1.11 0 1.13 0.015 1.12 0.04 1.10 0.055 0.98 0.055 0.96 0.035 0.96 0",
             "box 1 1 1", True),
        Edit("pattern", "screw", "count", 0, "slotted_screw 24 1.052", "slotted_screw 0 1.052", True),
    ]


def export_digest(source, path):
    subprocess.run([ROOT / "build/flint-model", "-", "--out", path], input=source,
                   text=True, check=True, capture_output=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(mode, task, original, candidate, folder):
    counts = {"calls": 0, "argument_bytes": 0, "result_bytes": 0}
    binary = ROOT / "build/flint-studio"
    with open_studio(binary, folder / "author") as client:
        model = client.call_tool(MODEL, {"mode": "apply", "recipe": original})
        target = {"target_editor_id": model["editor_id"]}

        def call(args, error=False):
            method = client.call_tool_expect_error if error else client.call_tool
            result = method(MODEL, dict(target, **args))
            counts["calls"] += 1
            for label, data in [("argument_bytes", dict(target, **args)), ("result_bytes", result)]:
                counts[label] += len(json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode())
            return result

        started = time.monotonic()
        if mode == "scoped":
            select = {"kind": task.kind, "key": task.key}
            read = call(dict(mode="read", **select))
            args = dict(**select, field=task.field, value=task.value, expected_revision=read["revision"])
            preview = call(dict(mode="preview_patch", **args), error=task.rejects)
            if not task.rejects:
                response = call(dict(mode="apply_patch", preview_token=preview["preview_token"],
                                     preview_revision=preview["revision"], **args))
                counts["reused_parts_on_commit"] = response["reused_parts"]
        else:
            read = call({"mode": "source"})
            args = {"recipe": read["recipe"].replace(task.old, task.new)}
            call(dict(mode="inspect", **args), error=task.rejects)
            if not task.rejects:
                call(dict(mode="apply", expected_revision=read["revision"], **args))
        counts["edit_wall_ms"] = (time.monotonic() - started) * 1000
        client.call_tool("scene.save", {"path": "candidate.flscn"})

    reader_dir = folder / "reader"
    reader_dir.mkdir()
    (reader_dir / "candidate.flscn").write_bytes((folder / "author/candidate.flscn").read_bytes())
    with open_studio(binary, reader_dir) as client:
        client.call_tool("scene.load", {"path": "candidate.flscn"})
        saved = client.call_tool(MODEL, dict(mode="source", **target))["recipe"]
    expected = original if task.rejects else candidate
    if task.rejects and saved != original:
        raise AssertionError("rejected edit changed the saved source")
    actual_hash = export_digest(saved, folder / "actual.glb")
    if actual_hash != export_digest(expected, folder / "expected.glb"):
        raise AssertionError("reopened scene exported unexpected geometry, hierarchy or finish")
    return dict(counts, export_sha256=actual_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--out", type=Path, default=ROOT / "build/model-edit-bench.json")
    args = parser.parse_args()
    original = (ROOT / "examples/model/orrery.flmodel").read_text()
    order = [(i, t, mode) for i in range(args.repeats) for t in briefs(i) for mode in ("whole_source", "scoped")]
    random.Random(3641).shuffle(order)
    rows = []
    for i, task, mode in order:
        if original.count(task.old) != 1:
            raise ValueError(f"fixture changed: {task.key}/{task.field}")
        with tempfile.TemporaryDirectory(prefix="flint-edit-bench-") as temp:
            metrics = replay(mode, task, original, original.replace(task.old, task.new), Path(temp))
        rows.append(dict(repeat=i, kind=task.kind, key=task.key, field=task.field,
                         expected_rejection=task.rejects, mode=mode, **metrics))
    groups = defaultdict(list)
    for row in rows:
        groups[row["mode"]].append(row)
    summary = {mode: {metric: statistics.median(row[metric] for row in group)
                      for metric in ("calls", "argument_bytes", "result_bytes", "edit_wall_ms")}
               for mode, group in groups.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"method": "scripted MCP replay", "runs": rows, "medians": summary}, indent=2) + "\n")
    print(f"{len(rows)} verified runs; medians: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
