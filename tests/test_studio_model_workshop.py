#!/usr/bin/env python3
"""Check source-backed geometry across two independent Studio MCP sessions."""

import json
import math
import struct
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests/e2e_studio/common"))
from mcp_client import McpStdioClient


MODEL = "procedural.eval_sdf"
RECIPE = """# Cold reload fixture
assembly 1
material enamel 0.05 0.3 0.28 0.2 0.15
part spindle material enamel
  lathe 16 0 0 2 0 2 1 0 1
end
place cold_body spindle
place cold_cap spindle parent cold_body at 0 3 0
"""
EDIT = RECIPE.replace("2 0 2 1", "3 0 3 1")


def open_studio(binary, project):
    project.mkdir(exist_ok=True)
    state = project / ".state"
    state.mkdir()
    return McpStdioClient(
        ["env", f"XDG_STATE_HOME={state}", str(binary), "--project", str(project), "--mcp-stdio"],
        cwd=str(project),
        timeout=45,
    )


def placements(client, personalized=True):
    entities = client.call_tool("ecs.query_entities", {"name_contains": "cold_"})["entities"]
    by_name = {item["name"]: item for item in entities}
    assert len(entities) == len(by_name) == 2, entities
    body = by_name["cold_body"]
    cap = by_name["cold_artist_cap" if personalized else "cold_cap"]
    assert cap["parent_id"] == body["entity_id"], entities
    assert cap["mesh_id"] == body["mesh_id"] >= 0, entities
    assert cap["material_id"] == body["material_id"] >= 0, entities
    if personalized:
        assert cap["position"] == [0, 5, 0], cap
    return body, cap


def check_size(client, body, diameter):
    report = client.call_tool(
        "scene.inspect_semantic", {"focus_editor_id": body["editor_id"], "max_relations": 0}
    )
    # Studio derives these values from the actual CPU mesh in the renderer slot.
    match = next(entity for entity in report["entities"] if entity["editor_id"] == body["editor_id"])
    size = match["aabb_size"]
    assert all(math.isclose(a, b, abs_tol=1e-4) for a, b in zip(size, (diameter, 1, diameter), strict=True)), size


def run(binary, temp, scene):
    first, second = temp / "first", temp / "second"
    recipe_path = "spindle.flmodel"
    with open_studio(binary, first) as author:
        (first / recipe_path).write_text(RECIPE, encoding="utf-8")
        model = author.call_tool(MODEL, {"mode": "apply", "name": "Test spindle", "recipe_path": recipe_path})
        body, cap = placements(author, personalized=False)
        assert body["parent_id"] == model["entity_id"], body
        check_size(author, body, 4)
        author.call_tool(
            "ecs.patch_components", {"editor_id": cap["editor_id"], "name": "cold_artist_cap", "position": [0, 5, 0]}
        )
        placements(author)
        author.call_tool("scene.save", {"path": scene})

    # Only the scene crosses the process boundary. Neither renderer cache nor project data is shared.
    second.mkdir()
    shutil.copyfile(first / scene, second / scene)
    with open_studio(binary, second) as reader:
        # Occupy the slot that held the spindle with geometry of a different size.
        reader.call_tool(MODEL, {"mode": "apply", "recipe": "sphere 0.4", "resolution": 12})
        reader.call_tool("scene.load", {"path": scene})
        restored_body, restored_cap = placements(reader)
        assert restored_body["mesh_id"] != body["mesh_id"], (restored_body, body)
        assert restored_body["material_id"] != body["material_id"], (restored_body, body)
        ids = (body["editor_id"], cap["editor_id"])
        assert (restored_body["editor_id"], restored_cap["editor_id"]) == ids
        target = {"target_editor_id": restored_cap["editor_id"]}
        source = reader.call_tool(MODEL, {"mode": "source", **target})
        assert source["recipe_path"] == recipe_path and source["recipe"] == RECIPE, source
        assert source["revision"] == model["revision"], source
        assert source["editor_id"] == model["editor_id"], source
        check_size(reader, restored_body, 4)

        edited = reader.call_tool(
            MODEL, {"mode": "apply", **target, "expected_revision": source["revision"], "recipe": EDIT}
        )
        assert edited["revision"] != source["revision"], edited
        assert reader.call_tool(MODEL, {"mode": "source", **target})["recipe"] == EDIT
        after_body, after_cap = placements(reader)
        assert (after_body["editor_id"], after_cap["editor_id"]) == ids
        check_size(reader, after_body, 6)

        assert reader.call_tool("studio.undo_redo", {"action": "undo"})["applied_steps"] == 1
        assert reader.call_tool(MODEL, {"mode": "source", **target}) == source
        undone_body, undone_cap = placements(reader)
        assert (undone_body["editor_id"], undone_cap["editor_id"]) == ids
        check_size(reader, undone_body, 4)


def test_scoped_model_edits(binary, temp):
    original = (ROOT / "examples/model/orrery.flmodel").read_text()
    with open_studio(binary, temp / "scoped") as client:
        def call(mode, **args):
            return client.call_tool(MODEL, dict(mode=mode, **args))

        def rejected(mode, **args):
            return client.call_tool_expect_error(MODEL, dict(mode=mode, **args))

        created = call("apply", recipe=original)
        target = {"target_editor_id": created["editor_id"]}
        where = dict(**target, kind="placement", key="ecliptic")
        read = call("read", **where)
        assert read["dependent_declarations"] == ["outer_planet", "opposition"]
        args = dict(**where, expected_revision=read["revision"], field="rotation_deg", value=[15, 0, 52])
        preview = call("preview_patch", **args, proof="finish")
        for path in preview["proof"].values():
            assert (temp / "scoped" / path).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert preview["proof"]["before"] != preview["proof"]["after"]
        assert call("source", **target)["recipe"] == original
        receipt = dict(preview_token=preview["preview_token"], preview_revision=preview["revision"])
        rejected("apply_patch", **dict(args, value=[12, 0, 44]), **receipt)
        committed = call("apply_patch", **args, **receipt)
        assert committed["revision"] == preview["revision"]
        assert committed["reused_parts"] == committed["total_parts"] == 16, committed
        revised = call("source", **target)["recipe"]
        assert revised.splitlines() != original.splitlines()
        assert [line for line in revised.splitlines() if line not in original.splitlines()] == [preview["after"]]
        assert call("apply_patch", **args, **receipt)["already_applied"]
        assert client.call_tool("studio.undo_redo", {"action": "undo"})["applied_steps"] == 1
        assert call("source", **target)["recipe"] == original

        # Changing a finish invalidates the definitions using it and keeps independent meshes.
        finish = dict(**target, kind="material", key="brass", field="roughness",
                      expected_revision=read["revision"], value=0.7)
        edited = call("preview_patch", **finish)
        assert 0 < edited["reused_parts"] < 16
        call("apply_patch", **finish, preview_token=edited["preview_token"], preview_revision=edited["revision"])
        assert "stale" in rejected("apply_patch", **args, **receipt)["error"]
        rebased = call("preview_patch", **args, rebase_subject_revision=read["subject_revision"])
        assert rebased["base_revision"] == edited["revision"]
        rejected("preview_patch", **finish, rebase_subject_revision="mismatched-subject")
        member = call("read", **target, kind="placement", key="screw_5")
        assert member["pattern"] == "screw" and member["member_index"] == 5
        page = call("read", **target, kind="pattern", key="screw", offset=16)
        assert page["members"] == [f"screw_{i}" for i in range(16, 24)]

        revision = call("source", **target)["revision"]
        geometry = dict(**target, kind="part", key="bezel", field="geometry", expected_revision=revision)
        assert "bore" in rejected("preview_patch", **geometry, value="box 1 1 1")["error"]
        assert "geometry" in rejected("preview_patch", **geometry, value="end\nplace injected bezel")["error"]
        assert call("source", **target)["revision"] == revision
        pattern = dict(**target, kind="pattern", key="screw", field="count", value=12, expected_revision=revision)
        fewer = call("preview_patch", **pattern)
        assert fewer["reused_parts"] == 16
        call("apply_patch", **pattern, preview_token=fewer["preview_token"], preview_revision=fewer["revision"])

        # A viewport-only transform edit leaves the source revision unchanged.
        args["expected_revision"] = fewer["revision"]
        preview = call("preview_patch", **args)
        entity = client.call_tool("ecs.query_entities", {"name_contains": "ecliptic"})["entities"][0]
        client.call_tool("ecs.patch_components", {"editor_id": entity["editor_id"], "position": [1, 2, 3]})
        failure = rejected("apply_patch", **args, preview_token=preview["preview_token"],
                           preview_revision=preview["revision"])
        assert "override" in failure["error"] and "ecliptic" in failure["error"], failure


def test_motion_candidates(binary, temp):
    project = temp / "motion"
    with open_studio(binary, project) as client:
        def text(value):
            return struct.pack("<I", len(value)) + value

        # One FRIG v1 joint. Use an independent writer to check native-format compatibility.
        body = (text(b"rig") + struct.pack("<I", 1) + text(b"shoulder")
                + struct.pack("<q10fII", -1, 0, 2, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0))
        rig = b"FRIG" + struct.pack("<II", 1, len(body)) + body
        (project / "model.flrig").write_bytes(rig)
        shot = {"format": "flseq", "version": 2, "duration_sec": 4, "fps": 30, "tracks": [
            {"id": 1, "kind": 0, "name": "main", "keyframes": [
                {"label": "in", "t": 0}, {"label": "reveal", "t": 2}, {"label": "out", "t": 4}],
             "artist_note": "keep the camera still"}]}
        (project / "cut.flseq").write_text(json.dumps(shot))
        tool = "asset.revise_motion"
        for select, field, value in [
            ({"path": "model.flrig", "key": "shoulder"}, "translation_m", [0, 2.25, 0]),
            ({"path": "cut.flseq", "track": "main", "key": "reveal"}, "time_sec", 2.5),
        ]:
            base = client.call_tool(tool, dict(mode="read", **select))
            args = dict(**select, field=field, value=value, expected_revision=base["revision"])
            preview = client.call_tool(tool, dict(mode="preview_patch", **args))
            candidate = project / preview["candidate_path"]
            assert not candidate.exists()
            apply = dict(mode="apply_patch", **args, preview_revision=preview["revision"])
            client.call_tool_expect_error(tool, dict(apply, expected_revision="stale"))
            client.call_tool(tool, apply)
            client.call_tool(tool, apply)
            readback = client.call_tool(tool, dict(mode="read", **dict(select, path=preview["candidate_path"])))
            assert readback["revision"] == preview["revision"] and readback["before"] == value
            if select["path"].endswith(".flseq"):
                expected = json.loads(json.dumps(shot))
                expected["tracks"][0]["keyframes"][1]["t"] = value
                assert json.loads(candidate.read_bytes()) == expected
                client.call_tool_expect_error(tool, dict(args, mode="preview_patch", value=4))
                client.call_tool_expect_error(tool, dict(args, mode="preview_patch", value=3.99999999))
        assert (project / "model.flrig").read_bytes() == rig
        assert json.loads((project / "cut.flseq").read_text()) == shot


if __name__ == "__main__":
    studio = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "build/flint-studio"
    for scene_file in ("fixture.flscnb", "fixture.flscn"):
        with tempfile.TemporaryDirectory(prefix="flint-model-cold-") as workspace:
            run(studio, Path(workspace), scene_file)
    with tempfile.TemporaryDirectory(prefix="flint-model-agent-") as workspace:
        test_scoped_model_edits(studio, Path(workspace))
        test_motion_candidates(studio, Path(workspace))
    print("Scoped model edits, part reuse, retry and conflict checks passed.")
    print("Cold Studio model save, reload, edit and undo passed in binary and JSON scenes.")
