"""Create first-turn requests for the matched Flint Model trial."""

import json
import sys
from pathlib import Path

COMMON = """You edit a Y-up orrery using meters, local XYZ rotations in degrees and UV coordinates in GLTF space. Output exactly one JSON object: {"action":"edit","edits":[...]} or {"action":"clarify","message":"..."} or {"action":"conflict","message":"..."}. An edit is previewed before promotion. A reviewer pause or preview rejection returns feedback for a second turn. Preserve other properties. If the first proposal must fail, submit it alone. If given a reviewer revision, re-read the supplied current state and resubmit the change only if appropriate."""
WHOLE = """Each edit has {"old":"exact unique substring of current source","new":"replacement"}. The tool performs substitutions in order, inspects the resulting whole recipe, then applies it against its read revision. Preserve bore and dial_print constraints and unrelated declarations. Operations may span lines. Part settings pivot X Y Z, uv_scale U V and uv_offset U V go on the part declaration line. Geometry operations include sphere R, box W H D, torus MAJOR MINOR and lathe SEGMENTS R Y ... ."""
SCOPED = """Each edit has {"kind":"placement|pattern|part|material","key":"declaration name","field":"field name","value":...}. Supported placement fields position_m or rotation_deg (absolute arrays), pattern count and radius_m, part resolution/material/pivot_m/uv_scale/uv_offset/geometry, material roughness/metallic/color_linear. Geometry is a source string such as 'sphere 1', 'torus 1 0.1' or 'box 1 1 1'. Named edits are read, previewed then promoted against the read revision."""
BLENDER = """You have a fixed Blender Python operator interface on the imported GLB. Each edit has {"operator":"operator name","target":"name","value":...}. Use object_rotation (object name, absolute XYZ degrees), object_location (object name, absolute XYZ meters), radial_count (object name prefix, integer), mesh_resolution (mesh name, sphere samples), mesh_pivot (mesh name, Y-up XYZ delta meters), mesh_shape (mesh name, 'box W H D' or 'torus MAJOR MINOR'), material_roughness (shared material name, scalar), mesh_material (mesh name, material name), mesh_uv_scale or mesh_uv_offset (mesh name, two numbers). The operator layer converts between Blender and glTF coordinates. Constraints are checked at preview. State lists linked meshes and materials; numeric suffixes on equivalent materials from GLB import are handled together."""


def context(folder, row):
    name = row["fixture"]
    recipe = (folder / (name + ".flmodel")).read_text()
    if row["condition"] == "flint_whole_source":
        return recipe
    if row["condition"] == "blender_python":
        return (folder / (name + ".inventory.json")).read_text()
    # Discovery view of named authoring declarations. Detail calls occur at execution.
    return "\n".join(
        s
        for s in recipe.splitlines()
        if s.startswith(("place ", "part ", "material ", "radial ", "linear "))
    )


def main(folder):
    systems = dict(
        flint_whole_source=WHOLE, flint_scoped=SCOPED, blender_python=BLENDER
    )
    requests = []
    for row in json.loads((folder / "schedule.json").read_text()):
        messages = [
            dict(role="system", content=COMMON + "\n" + systems[row["condition"]]),
            dict(
                role="user",
                content=context(folder, row) + "\nRequest: " + row["prompt"],
            ),
        ]
        requests.append(dict(id=row["run_id"], messages=messages))
    (folder / "requests.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in requests)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
