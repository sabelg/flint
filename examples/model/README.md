# Flint Model

Build the Meridian table orrery from the engine checkout. The GLB contains the assembly hierarchy and an embedded dial texture. Both review images use Flint's native GLB reader and CPU renderer.

```sh
bash tools/flint.sh model examples/model/orrery.flmodel \
  --out build/orrery.glb --sheet build/orrery-sheet.png \
  --finish build/orrery-finish.png --timings
```

Omit the output flags to inspect the recipe as JSON. Use `-` in place of a filename to read stdin. A legacy single-solid recipe such as `flange.flmodel` still supports `--preview` and its original four-field report.

## Author an assembly

Start with `assembly 1`. Define materials, then reusable parts. Place each part at least once. Lines can be indented, and `#` starts a comment. Dimensions and positions use metres. Y is up.

```text
assembly 1
material brass 0.72 0.43 0.15 0.91 0.25
part bezel material brass
  lathe 64 0.8 0 1 0 1 0.08 0.8 0.08 0.8 0
  bore 0 0
end
part fastener material brass resolution 24
  cylinder 0.035 0.025
  cut box 0.05 0.016 0.008 at 0 0.012 0
end
place rim bezel
radial screw fastener 24 0.9 parent rim at 0 0.085 0
label rim Instrument bezel
```

| Directive | Behavior |
| --- | --- |
| `material ID R G B METALLIC ROUGHNESS` | Defines an opaque finish. RGB is linear. All five values range from 0 to 1. Flint stores the base color at 8-bit sRGB precision. |
| `part ID [material ID] [resolution N] [pivot X Y Z] [uv_scale U V] [uv_offset U V]` … `end` | Defines geometry in local coordinates. The placement's origin coincides with this pivot. Each definition produces one reusable mesh. |
| `place ID PART` | Creates one placement. Append `parent EARLIER_ID`, `at X Y Z`, or `rotate X Y Z`. Angles use degrees, applied about X, then Y, then Z. Children inherit the parent's transform. |
| `linear PREFIX PART COUNT DX DY DZ` | Places a row at the specified step in parent space. Supports the same placement options. |
| `radial PREFIX PART COUNT RADIUS` | Creates a right-handed ring around +Y starting on +X, rotating each copy with the pattern. Both pattern commands generate keys such as `screw_0`. |
| `label ID Display name` | Gives an existing placement a human-readable name. The GLB stores the stable key in node extras when a label is present. |

Choose one geometry method per definition.

| Geometry | Parameters |
| --- | --- |
| Solid | Start with `box W H D`, `round_box W H D R`, `sphere R`, `cylinder R H` or `torus MAJOR MINOR`. Subsequent lines start with `add`, `cut` or `intersect`. Each shape accepts `at X Y Z`. |
| Turned profile | `lathe SEGMENTS R Y R Y ...` revolves an ordered profile about +Y. Return to the starting point for a closed ring, or set the endpoint radii to zero to close a solid at its axis. |
| Extruded plate | `extrude HEIGHT FILLET CHAMFER X Z X Z ...` builds a beveled extrusion from a simple polygon. The polygon closes automatically. Add `dial_print` to bake 60 instrument graduations onto the upper cap. |
| Swept profile | `sweep U V U V ... path X Y Z X Y Z ...` carries a polygon along an open path using rotation-minimizing frames. Use `loop` for a closed path and omit the repeated endpoint. |
| Required bore | `bore X Z` asserts an enclosed passage through the part along Y at that local coordinate. Flint tests the final indexed triangles and a horizontal section. A blocked or inconclusive bore stops export and identifies the part and line. The probe checks the centerline. |

The report includes world bounds, unique and placed geometry counts, and the local bounds and probes of each part. SDF parts also report their requested and effective resolution and per-axis sample spacing. CLI resolution defaults to 32 and accepts 8–96. Studio uses at most 40. A higher sampling resolution can close a small feature that happened to appear at a lower resolution. A required probe makes that change visible.

## Review and edit

- `--sheet FILE.png` produces equally scaled front, right, top and three-quarter views. Add `--backfaces` to highlight visible back-facing triangles in red.
- `--finish FILE.png` shows opaque base color, metallic, roughness and baked dial markings under fixed lighting. Use `--turn 45` for another orientation with the same camera direction and lights.
- `--timings` adds evaluation, encoding/reimport, rendering and file-write times in milliseconds, and the GLB byte count. Times depend on the machine and the selected outputs.

In Studio’s Assets browser, double-click a `.flmodel` to open its text in the Code Drawer. Drag the file into the viewport to create an assembly. After saving an edit, drop the file onto a model placement’s Inspector to replace the assembly in one undo step.

Studio agents use `procedural.eval_sdf`. Pass a project-relative `.flmodel` path in `recipe_path` or supply inline `recipe` text.

1. Call with `mode: "inspect"` and the proposed recipe to evaluate geometry without registering resources or changing the scene.
2. Call with `mode: "apply"` to create the assembly. Save its returned `editor_id` and `revision`.
3. To edit the stored model, call with `mode: "source"` and `target_editor_id` for the root or any of its placements. Edit the returned text, or edit the project file.
4. Apply the new recipe with the target and `expected_revision`. Keep placement keys when renaming display labels. Those keys identify existing entities during a replacement.
5. Save the Studio scene. The applied source travels with the scene and can be edited after reopening in a fresh process. To incorporate later changes on disk, explicitly apply the file again. Studio undo restores the previous edit.

## Edit a named model declaration

Use the following MCP arguments with `procedural.eval_sdf` to tilt the orrery’s ecliptic ring. Replace the example editor ID with the ID returned by the initial apply. Substitute the exact revision and token strings from the replies.

```json
{"mode":"read","target_editor_id":7,"kind":"placement","key":"ecliptic"}
{"mode":"preview_patch","target_editor_id":7,"kind":"placement","key":"ecliptic","field":"rotation_deg","value":[15,0,52],"expected_revision":"<read.revision>"}
{"mode":"apply_patch","target_editor_id":7,"kind":"placement","key":"ecliptic","field":"rotation_deg","value":[15,0,52],"expected_revision":"<preview.base_revision>","preview_revision":"<preview.revision>","preview_token":"<preview.preview_token>"}
```

| Kind | Fields | Scope |
| --- | --- | --- |
| `placement` | `position_m`, `rotation_deg` | One named placement in parent space. Children inherit the transform. |
| `pattern` | `position_m`, `rotation_deg`, `count`, radial `radius_m`, linear `step_m` | All members of the named pattern. Read its prefix to list members, or read an individual generated placement to discover its prefix. |
| `part` | `material`, `pivot_m`, `resolution`, `geometry`, `uv_scale`, `uv_offset` | Each placement sharing the part. Geometry accepts a multiline profile or CSG body. Existing bore checks and dial bake instructions survive replacement. Positive U/V scales and offsets apply to the generated UV coordinates after baking. |
| `material` | `color_linear`, `metallic`, `roughness` | Each part bound to the material. RGB takes three linear values. Metallic and roughness each take one value in [0, 1]. |

A read returns the declaration and up to 16 direct dependent declarations. Use `offset` for further pages. Reading a placement by its own editor ID can omit the key. A preview evaluates the updated recipe and reports affected source text, the candidate revision and part-cache reuse. Independent geometry and texture bakes reuse a bounded Studio cache. Include `"proof":"finish"` or `"proof":"sheet"` in a preview to obtain before-and-after PNG paths under `captures/model/`. Flint exports and reimports the candidate GLB before rendering.

A matching retry on the committed revision returns `already_applied`. After another source change, read the current state or pass the original read’s `subject_revision` as `rebase_subject_revision` to a new preview. Flint revalidates the candidate against the latest assembly if the selected declaration still matches. A commit always requires the current base revision. A conflicting unsaved viewport transform is reported by placement key. Use `scene.save` to preserve the model and its source. Use Studio undo to revert the transaction.

The workspace cooker accepts `.flmodel` sources directly. A mesh asset in FLPK contains cooked render geometry, optional collision, an exchange GLB (sub-ID 18) and the editable UTF-8 recipe (sub-ID 21). A placement-only change reuses cached mesh and collision slabs during cooking. Publication still writes a complete archive.

### Rig and shot revisions

Use `asset.revise_motion` to read a named joint in a project-relative `.flrig` or a labeled key on a named `.flseq` track. Preview a rig joint’s local `translation_m` vector or a shot key’s `time_sec`. Send the same patch with `mode="apply_patch"`, the original `expected_revision`, and the returned `preview_revision`. Flint publishes the new asset at the content-addressed `candidate_path` and retains the source for comparison. A retry returns the same candidate. Moving a key past its neighbours or outside the shot returns an error.

```json
{"mode":"read","path":"assets/rig.flrig","key":"shoulder"}
{"mode":"preview_patch","path":"shots/reveal.flseq","track":"Camera","key":"Reveal","field":"time_sec","value":2.5,"expected_revision":"<shot read.revision>"}
```

Run `python3 tools/bench_model_edits.py` from the engine checkout to compare whole-source and scoped calls. It runs 12 matched edits through each interface over five fixture variations, reopens each scene, and compares exported GLBs against independently edited source. The report measures JSON payload bytes and wall time for scripted calls.

## Reproduce the study's checks

The full gate builds the model and Studio executables. To run the handoff checks directly after building them, use:

```sh
bash tools/flint.sh build model
python3 tools/test_model_workshop.py
bash tools/flint.sh build studio
python3 tests/test_studio_model_workshop.py
```

For a human pilot, give three prop artists and three technical artists two matched instrument housings. Alternate which tool they use first. Time a shared bolt-circle edit while preserving the central bore. Separately ask each artist to tilt a ring, edit one planet's finish, undo, export, close Studio, and reopen the scene. Count timeouts as incomplete. Record elapsed time and validate each submitted GLB's bore and hinge transform. The proposed thresholds are five of six unassisted completions within 20 minutes, a 25% reduction in median shared-edit time, and intact geometry and pivots for every submitted asset.

To prepare the separate agent-and-artist trial, run `python3 tools/model_agent_trial.py prepare build/model-agent-pilot` in a fresh directory. It creates five source/GLB fixture pairs, a randomized schedule of 180 sessions and an empty review CSV. Present only the assigned brief and fixture to each fresh session. Keep model version, inference settings, hardware and budgets fixed. The reviewer supplies the specified interruption for conflict briefs and records its timing. Review the renders and reopened assets with condition labels hidden. Count clarification as success on the ambiguous brief when the agent asks for the missing datum and leaves the asset untouched.

Enter observed usage and explicit 0/1 outcomes in the review CSV, including failed runs. `python3 tools/model_agent_trial.py summarize build/model-agent-pilot` reports recorded and pending sessions, acceptance by family, silent overwrites, p95 wall time, median input tokens for accepted work and total spend per acceptance. Compare the Blender fixture's editability before running the paired sessions.

The local comparison runner uses a llama.cpp server and a local GGUF. The model sees a whole recipe, a declaration inventory, or an inventory of objects imported through Blender's glTF importer. Each session gets one proposal and one feedback turn if its preview fails or the reviewer changes the scene. A second process reopens each successful Flint candidate. The Blender Python adapter saves, clears its scene and reopens its candidate with scripts disabled. It supports a fixed set of modeling operations in a fresh background process.

With the fixture directory prepared, the following commands reproduce the local run. Set `trial`, `blender`, `server` and `weights` to the fixture directory and the three local executable or model paths. Use the same server options on both inference calls.

```bash
BLENDER_USER_RESOURCES="$trial/blender-config" "$blender" --background --factory-startup --offline-mode --disable-autoexec -t 1 --python-exit-code 1 --python tools/model_trial/blender.py -- inventory "$trial"/fixture-*.glb
python3 tools/model_trial/prompts.py "$trial"
python3 tools/model_trial/infer.py "$server" "$weights" "$trial/requests.jsonl" "$trial/answers.jsonl" --gpu-layers 99 --threads 3
python3 tools/model_trial/evaluate.py "$trial" --blender "$blender"
python3 tools/model_trial/infer.py "$server" "$weights" "$trial/feedback.jsonl" "$trial/replies.jsonl" --gpu-layers 99 --threads 3
python3 tools/model_trial/evaluate.py "$trial" --blender "$blender" --second
pixi run mojo build -I src -I tests -O3 --fp-mode contract=off --Werror tools/model_trial/render.mojo -o "$trial/render"
python3 tools/model_trial/report.py "$trial" --renderer "$trial/render" --out "$trial/report"
```

The report includes per-session technical checks, model transcripts, anonymized renders and a separate packet of editable assets for artist review. The technical pass count uses exported geometry, preserved scene state and conflict behavior. Artist approval requires a completed review.

### December 2026 local trial

The 4B model completed 180 sessions on the orrery fixtures. Across 60 matched briefs per condition, scoped Flint passed all 19 cases that whole-source Flint passed and nine additional cases. The study's proposed release threshold was 54 of 60 accepted cases. Artist scores are pending.

| Condition | Automated passes | Candidates reopened | Median input tokens on technical passes |
| --- | ---: | ---: | ---: |
| Flint named edits | 28/60 | 59 | 1,005 |
| Flint whole source | 19/60 | 36 | 2,456 |
| Blender Python adapter | 20/60 | 53 | 1,172 |

The named interface passed all five roughness edits and all five moon-resolution edits. Across all three conditions, the model missed the screw-count, pedestal-height, hollow-bezel and UV briefs. For example, it changed the screw mesh resolution when the request concerned the number of placements. On the same-placement conflict brief, the model asked for more detail or reported a conflict before the reviewer moved the object. The live Studio regression test exercises the actual stale transform commit and checks the rejection.

The benchmark used Qwen3-4B-Q4_K_M, greedy decoding, 256 output tokens per turn, at most one feedback turn and zero paid inference. The fixtures share an orrery design. The Blender fixture starts as an imported GLB and its adapter exposes fixed Blender Python operations. Concurrent compilation can affect latency. Token medians describe different sets of successful briefs. [Model checkpoint](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b) · [llama.cpp b13034](https://github.com/ggml-org/llama.cpp/releases/tag/b13034)

The [per-run records](../../output/model-trial/trial-results.jsonl), [technical summary](../../output/model-trial/technical-summary.json) and [full transcripts](../../output/model-trial/trial-evidence.zip) accompany the [blind visual review](../../output/model-trial/blind-review.zip) and [native editability review](../../output/model-trial/native-review.zip).

After an artist fills in `artist_approved` in the packet's CSV, run `python3 tools/model_agent_trial.py score output/model-trial --scores review.csv`. It joins the anonymous candidate IDs to the recorded technical checks and reports combined acceptance. Blank ratings stay pending.
