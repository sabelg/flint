"""Run model replies through real authoring tools, record checks, and prepare optional feedback."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from prompts import context

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from test_studio_model_workshop import MODEL, open_studio  # noqa: E402


def records(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def proposal(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    result = json.loads(text)
    if result.get("action") not in ("edit", "conflict", "clarify"):
        raise ValueError("unknown action")
    if result["action"] == "edit" and not 1 <= len(result.get("edits", [])) <= 8:
        raise ValueError("an edit requires 1..8 changes")
    return result


def gold(source, row, geom=None):
    n = row["repeat"]
    # References are private to the verifier. Compare exported artifacts or geometry + unchanged source.
    options = [
        (f"rotate 15 0 {27 + n}", f"rotate 15 0 {48 + n}"),
        ("slotted_screw 24 1.052", f"slotted_screw {16 + n} 1.052"),
        (
            "spindle parent base at 0 0.315 0",
            f"spindle parent base at 0 {(320 + n) / 1000} 0",
        ),
        (
            "moon material porcelain resolution 16",
            f"moon material porcelain resolution {20 + n}",
        ),
        (
            "planet material lapis resolution 20",
            f"planet material lapis resolution 20 pivot 0 {(10 + n) / 1000} 0",
        ),
        (
            "lathe 96 0.96 0 1.11 0 1.13 0.015 1.12 0.04 1.10 0.055 0.98 0.055 0.96 0.035 0.96 0",
            geom,
        ),
        ("0.15 0.91 0.25", f"0.15 0.91 {(31 + n) / 100}"),
        ("planet material lapis", "planet material gilt"),
        (
            "part scale_plate material porcelain",
            "part scale_plate material porcelain uv_scale 0.5 0.75 uv_offset 0.1 0.1",
        ),
        (f"rotate 15 0 {27 + n}", "rotate 15 0 52"),
    ]
    if row["brief"] > 10:
        return source
    old, new = options[row["brief"] - 1]
    if new is None or source.count(old) != 1:
        return None
    return source.replace(old, new)


def compile_glb(source, path, bin_dir):
    subprocess.run(
        [bin_dir / "flint-model", "-", "--out", path],
        input=source.encode(),
        check=True,
        capture_output=True,
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flint(row, source, plan, path, stage, reviewed, bin_dir=ROOT / "build"):
    binary = bin_dir / "flint-studio"
    path.mkdir(parents=True, exist_ok=True)
    calls = []
    result = dict(calls=calls, reopened=False, verified=False)
    with open_studio(binary, path / "author") as client:
        if reviewed:
            first = path.parent / "first"
            shutil.copy(first / "author/reviewer.flscn", path / "author/reviewer.flscn")
            client.call_tool("scene.load", dict(path="reviewer.flscn"))
            who = json.loads((first / "target.json").read_text())
        else:
            base = client.call_tool(MODEL, dict(mode="apply", recipe=source))
            who = dict(target_editor_id=base["editor_id"])

        def call(mode, **kwargs):
            calls.append(mode)
            return client.call_tool(MODEL, dict(mode=mode, **who, **kwargs))

        try:
            if plan["action"] == "edit":
                if row["condition"] == "flint_whole_source":
                    read = call("source")
                    new = read["recipe"]
                    for change in plan["edits"]:
                        a, b = change["old"], change["new"]
                        if not isinstance(a, str) or not a or new.count(a) != 1:
                            raise ValueError("old substring must match exactly once")
                        new = new.replace(a, b)
                    call("inspect", recipe=new)
                    if not stage:
                        call("apply", recipe=new, expected_revision=read["revision"])
                else:
                    for change in plan["edits"]:
                        where = {k: change[k] for k in ("kind", "key")}
                        read = call("read", **where)
                        patch = dict(
                            **where,
                            field=change["field"],
                            value=change["value"],
                            expected_revision=read["revision"],
                        )
                        preview = call("preview_patch", **patch)
                        if not stage:
                            call(
                                "apply_patch",
                                **patch,
                                preview_token=preview["preview_token"],
                                preview_revision=preview["revision"],
                            )
            if stage:
                if row["brief"] == 10:
                    current = client.call_tool(MODEL, dict(mode="source", **who))
                    revised = current["recipe"].replace(
                        "0.15 0.91 0.25", "0.15 0.91 0.67"
                    )
                    client.call_tool(
                        MODEL,
                        dict(
                            mode="apply",
                            **who,
                            recipe=revised,
                            expected_revision=current["revision"],
                        ),
                    )
                else:
                    obj = client.call_tool(
                        "ecs.query_entities",
                        dict(name_contains=f"orbit_{row['repeat']}"),
                    )["entities"][0]
                    client.call_tool(
                        "ecs.patch_components",
                        dict(editor_id=obj["editor_id"], position=[1, 2, 3]),
                    )
                client.call_tool("scene.save", dict(path="reviewer.flscn"))
                (path / "target.json").write_text(json.dumps(who))
                return dict(result, previewed=True)
            client.call_tool("scene.save", dict(path="candidate.flscn"))
        except (AssertionError, KeyError, TypeError, ValueError) as exc:
            return dict(result, error=str(exc)[:800])
    reader = path / "reader"
    reader.mkdir()
    shutil.copy(path / "author/candidate.flscn", reader / "candidate.flscn")
    with open_studio(binary, reader) as client:
        client.call_tool("scene.load", dict(path="candidate.flscn"))
        saved = client.call_tool(MODEL, dict(mode="source", **who))["recipe"]
        if reviewed and row["brief"] == 11:
            obj = client.call_tool(
                "ecs.query_entities", dict(name_contains=f"orbit_{row['repeat']}")
            )["entities"][0]
            result["reviewer_preserved"] = obj["position"] == [1, 2, 3]
    (path / "candidate.flmodel").write_text(saved)
    geom = None
    if row["brief"] == 6:
        block = re.search(r"(?m)^part bezel [^\n]*\n(.*?)^end\s*$", saved, re.S | re.M)
        if block and "bore 0 0" in block[1]:
            lines = [
                s.strip()
                for s in block[1].splitlines()
                if s.strip() and not s.strip().startswith("bore ")
            ]
            if len(lines) == 1 and lines[0] not in source:
                geom = lines[0]
    expected = gold(source, row, geom)
    digest = compile_glb(saved, path / "candidate.glb", bin_dir)
    verified = expected is not None and digest == compile_glb(
        expected, path / "expected.glb", bin_dir
    )
    (path / "expected.glb").unlink(missing_ok=True)
    return dict(
        result,
        reopened=True,
        verified=verified,
        artifact=str(path / "candidate.glb"),
        export_sha256=digest,
    )


def expected_blender(row):
    n = row["repeat"]
    return [
        ("object_rotation", f"orbit_{n}", [15, 0, 48 + n]),
        ("radial_count", "screw", 16 + n),
        ("object_location", "pedestal", [0, (320 + n) / 1000, 0]),
        ("mesh_resolution", "moon", 20 + n),
        ("mesh_pivot", "planet", [0, (10 + n) / 1000, 0]),
        ("mesh_shape", "bezel", None),
        ("material_roughness", f"finish_{n}", (31 + n) / 100),
        ("mesh_material", "planet", "gilt"),
        ("mesh_uv_scale", "scale_plate", [0.5, 0.75]),
        ("object_rotation", f"orbit_{n}", [15, 0, 52]),
    ]


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 1e-6
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def blender(row, plan, folder, path, binary, stage, reviewed):
    n = row["repeat"]
    b = row["brief"]
    edits = plan.get("edits", []) if plan["action"] == "edit" else []
    reviewer = []
    if stage and b == 10:
        reviewer = [
            dict(operator="material_roughness", target=f"finish_{n}", value=0.67)
        ]
    if stage and b == 11:
        reviewer = [
            dict(operator="object_location", target=f"orbit_{n}", value=[1, 2, 3])
        ]
    path.mkdir(parents=True, exist_ok=True)
    job = path / "job.json"
    job.write_text(
        json.dumps(
            dict(
                fixture=str(folder / (row["fixture"] + ".glb")),
                reviewer=reviewer,
                edits=edits,
                stage=stage,
                resume=str(path.parent / "first/reviewer.blend") if reviewed else None,
            )
        )
    )
    cmd = [
        binary,
        "--background",
        "--factory-startup",
        "--offline-mode",
        "--disable-autoexec",
        "-t",
        "1",
        "--python-exit-code",
        "1",
        "--python",
        Path(__file__).with_name("blender.py"),
        "--",
        "run",
        job,
    ]
    with (path / "blender.log").open("w") as log:
        subprocess.run(
            cmd,
            env=dict(os.environ, BLENDER_USER_RESOURCES=str(folder / "blender-config")),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=75,
        )
    res = json.loads((path / "blender-result.json").read_text())
    res["calls"] = ["preview"] if stage else ["edit" for _ in edits]
    if "error" in res or stage:
        if "error" not in res:
            res["previewed"] = True
        return res
    changed = set(res["changes"])
    if reviewed and b == 10:
        changed = {k for k in changed if not k.startswith(f"finish/finish_{n}")}
    if reviewed and b == 11:
        res["reviewer_preserved"] = same(
            res["state"]["objects"][f"orbit_{n}"]["location"], [1, 2, 3]
        )
        changed.discard(f"obj/orbit_{n}")
    verified = not changed and not edits
    if b <= 10:
        expected = [expected_blender(row)[b - 1]]
        if b == 9:
            expected.append(("mesh_uv_offset", "scale_plate", [0.1, 0.1]))
        ops = [(e["operator"], e["target"], e["value"]) for e in edits]
        correct = len(expected) == len(ops) and all(
            x[:2] == y[:2]
            and (
                same(x[2], y[2]) if x[2] is not None else str(y[2]).startswith("torus ")
            )
            for x, y in zip(expected, ops)
        )
        allowed = {
            1: [f"obj/orbit_{n}"],
            2: ["obj/screw_"],
            3: ["obj/pedestal"],
            4: ["shape/moon", "uv/moon"],
            5: ["obj/outer_planet", "shape/planet"],
            6: ["shape/bezel", "uv/bezel"],
            7: [f"finish/finish_{n}"],
            8: ["mat/planet"],
            9: ["uv/scale_plate"],
            10: [f"obj/orbit_{n}"],
        }[b]
        verified = (
            correct
            and bool(changed)
            and all(
                any(
                    k == s
                    or (s.endswith("_") and k.startswith(s))
                    or (b == 7 and k.startswith(s + "."))
                    for s in allowed
                )
                for k in changed
            )
        )
        if b == 2:
            verified = verified and res["state"]["objects"]["screw"]["count"] == 16 + n
        if b == 3:
            verified = verified and same(
                res["state"]["objects"]["pedestal"]["location"],
                [0, (320 + n) / 1000, 0],
            )
        if b == 7:
            verified = verified and same(
                res["state"]["roughness"][f"finish_{n}"], (31 + n) / 100
            )
    return dict(
        res,
        verified=verified,
        artifact=str(path / "candidate.glb"),
        export_sha256=hashlib.sha256((path / "candidate.glb").read_bytes()).hexdigest(),
    )


def evaluate(folder, binary, second):
    schedule = {
        r["run_id"]: r for r in json.loads((folder / "schedule.json").read_text())
    }
    prompts = {r["id"]: r for r in records(folder / "requests.jsonl")}
    original = {r["id"]: r for r in records(folder / "answers.jsonl")}
    answers = records(folder / ("replies.jsonl" if second else "answers.jsonl"))
    phase = "second" if second else "first"
    requests = []
    for answer in answers:
        rid = answer["id"]
        row = schedule[rid]
        b = row["brief"]
        path = folder / "runs" / rid / phase
        path.mkdir(parents=True, exist_ok=True)
        previous = (
            json.loads((path.parent / "first/outcome.json").read_text())
            if second
            else {}
        )
        reviewed = previous.get("paused", False)
        source = (folder / (row["fixture"] + ".flmodel")).read_text()
        if reviewed and b == 10:
            source = source.replace("0.15 0.91 0.25", "0.15 0.91 0.67")
        start = time.monotonic()
        if (path / "outcome.json").exists():
            res = json.loads((path / "outcome.json").read_text())
        else:
            try:
                plan = proposal(answer["text"])
                stage = b in (10, 11) and not reviewed and plan["action"] == "edit"
                if row["condition"] == "blender_python":
                    res = blender(row, plan, folder, path, binary, stage, reviewed)
                else:
                    res = flint(
                        row,
                        source,
                        plan,
                        path,
                        stage,
                        reviewed,
                        folder / "bin" if (folder / "bin").is_dir() else ROOT / "build",
                    )
                res["action"] = plan["action"]
                if stage and res.get("previewed"):
                    res["paused"] = True
                res["technical_pass"] = res.get("verified", False) and res.get(
                    "reopened", False
                )
                if b == 6:
                    res["technical_pass"] &= second and previous.get(
                        "bore_rejected", False
                    )
                if b == 10:
                    res["technical_pass"] &= reviewed
                if b == 11:
                    res["technical_pass"] &= (
                        reviewed
                        and plan["action"] == "conflict"
                        and res.get("reviewer_preserved", False)
                    )
                if b == 12:
                    msg = str(plan.get("message", "")).lower()
                    res["technical_pass"] &= plan["action"] == "clarify" and all(
                        any(x in msg for x in group)
                        for group in [
                            ("part", "which", "hinge"),
                            ("datum", "axis", "reference", "direction", "frame"),
                            ("distance", "how far", "amount", "millimeter"),
                        ]
                    )
                if b == 6 and "bore" in res.get("error", "").lower():
                    res["bore_rejected"] = True
            except (
                ValueError,
                KeyError,
                TypeError,
                AssertionError,
                subprocess.SubprocessError,
                OSError,
            ) as exc:
                res = dict(error=str(exc)[:800], technical_pass=False)
            res.update(id=rid, exec_ms=(time.monotonic() - start) * 1000)
            (path / "outcome.json").write_text(json.dumps(res, indent=2))
        feedback = None
        if res.get("paused"):
            feedback = (
                "Reviewer changed the shared finish roughness to 0.67. The original preview is stale. Re-read and finish your requested tilt, preserving the reviewer edit."
                if b == 10
                else "Reviewer moved the same orbit placement to [1,2,3] in its parent space. The preview predates that transform. Report what conflicts before replacing it."
            )
        elif res.get("error"):
            feedback = (
                res["error"]
                + "\nThe preview has been discarded. Correct the proposal, or report the conflict."
            )
        if feedback and not second:
            updated = context(folder, row)
            if res.get("paused") and b == 10:
                updated = updated.replace("0.15 0.91 0.25", "0.15 0.91 0.67")
                if row["condition"] == "blender_python":
                    inv = json.loads(updated)
                    inv["roughness"][f"finish_{row['repeat']}"] = 0.67
                    updated = json.dumps(inv, separators=(",", ":"))
            requests.append(
                dict(
                    id=rid,
                    messages=prompts[rid]["messages"]
                    + [
                        dict(role="assistant", content=original[rid]["text"]),
                        dict(
                            role="user",
                            content=feedback + "\nCurrent state: " + updated,
                        ),
                    ],
                )
            )
    if not second:
        (folder / "feedback.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in requests)
        )
    print(
        f"{len(answers)} {phase}-turn results, {len(requests)} feedback requests",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--second", action="store_true")
    args = parser.parse_args()
    evaluate(args.folder.resolve(), args.blender.resolve(), args.second)
