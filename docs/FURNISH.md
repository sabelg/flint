# Furnishing an editable Fern Exchange stall

Run `flint furnish plan` to inspect the default brief. It places two matching lanterns on the upper shelf, a crate under the counter, and preserves a 1.2 m aisle. The JSON lists each unique asset, its source, the requested instance count, and the solved transforms. The browser's **Arrange with an instruction** control previews the same brief and applies it as a single undoable edit.

```bash
flint furnish build --out build/my-stall
python3 -m http.server 8090 --directory build/my-stall
```

Open the server in a browser. A fresh session starts with the exported layout. Use **Save layout** and **Reopen saved** on one device. Use **Download JSON** and **Open JSON**, or **Copy layout link**, to transfer edits between devices with access to the same hosted project. The bundle includes the mobile plate and the prop meshes. Node 22 and the Flint Mojo toolchain are needed for the CLI build.

Use `--layout saved.json` to start with edited placements. Use `--brief` for supported placement instructions or `--brief-file` for JSON.

```json
{
  "requests": [
    {"asset":"lantern","count":2,"relation":"on","target":"upper-shelf"},
    {"asset":"crate","count":1,"relation":"under","target":"counter"}
  ],
  "keepAisle":true
}
```

Matching props share geometry and have independent transforms. Set `distinct` to `true` to request separate variants. The native solver uses the authored supports and measured prop bounds. The editor validates the final positions again before loading them. A failed build leaves the destination uncreated.

## Provider adapters

For missing assets, use `--provider` with a stable provider/account name, `--adapter` with an executable, and `--max-credits` with the permitted total for pending jobs in the build. The default cap is zero. A plan only reads local data. Both commands look up completed assets in the specified provider's cache.

Flint calls the executable with one verb, sends a JSON object on stdin, and reads a JSON object from stdout. Every request includes the provider, an idempotency key, an asset specification, and a staging output path. The optional asset prompt comes from the structured brief. The adapter owns credentials and translates between this interface and its provider.

| Verb | Adapter contract |
|---|---|
| `quote` | Return `{"credits":3,"idempotent":true}` when the provider can guarantee one charged submission per key. |
| `lookup` | Return the existing `job_id` for the key, or `null` for an unused key. |
| `submit` | Submit once for the key, honor `max_credits`, and return the opaque string `job_id`. |
| `collect` | For the supplied `job_id`, return `{"status":"pending"}` while running. On completion write a static, self-contained triangle GLB in metres to `output_path` and return `{"status":"ready"}`. |

The journal records the quote and intent before submission. Rerunning the same build recovers the provider job, even after a lost submit response. Use `--wait-seconds` to control collection time per job. Completed GLBs are centered, grounded, measured and checksummed. Keep the cache directory across restarts. Job recovery was exercised with a local adapter in `tests/test_furnish.py`.

## Reviewing a prop against a reference

Open `examples/art_gallery/fern-stall/review.html` through the gallery server to inspect the Fern lantern and Herbarium reconstruction. In the editor, select a lantern and choose its material finish. Finishes belong to individual instances and survive undo, JSON export, compact market links, and reopening a saved layout.

```bash
cd examples/art_gallery/fern-stall
flint furnish reference --brief review/brief.json --out /tmp/fern-reference
flint furnish finish --source assets/lantern.glb --material brass --roughness .12 --metallic .96 --out /tmp/polished.glb
flint furnish compare --reference /tmp/fern-reference --candidates review/candidates.json --out /tmp/fern-candidates
flint furnish reconstruct --evidence review/herbarium-input/annotations.json --out /tmp/fern-herbarium
```

The capture commands use Pillow, Chromium (`FLINT_CHROME_BIN` can override the path), and Flint's desktop and mobile WebGL plates. An identity records dimensions in metres, defining features, fixed cameras, prop position, light settings, plate and GLB hashes, and reference image checksums. Use a new directory for a new baseline. The bundled reference is the authored Fern mesh. An artist can review the captures before adopting a replacement.

Candidate manifests accept a local GLB (`source`), a named-material revision (`source` plus `finish`), either bundled inspection lantern generator, or a `provider` and `adapter`. Paths are relative to the manifest. Every provider receives the same prompt and reference views, with local paths and hashes in `references`. Use a distinct provider/model identifier for each configuration. Flint checks the combined pending quotes before a submission and resumes through the furnishing job cache. The bundled run uses local procedural recipes only.

The report records file size, acquisition time, quote, silhouette intersection over union, appearance similarity, and median synchronized frame interval. Acquisition includes collection or cache access for provider jobs and excludes compiler startup for local generators. Appearance similarity is one minus the mean absolute RGB error over the combined foreground masks, normalized to 0–1. The numeric gate checks dimensions and each view, including mobile. Inspect the reference sheet for features such as cage rail count or glass appearance. Phone timing uses software WebGL in an emulated viewport.

For photo placement, supply a camera-aligned image of a modeled room, an optional aligned empty plate, and pixel rectangles and base contacts for the objects. The annotation file also records each known asset, support, materials, yaw, visible faces, and inferred faces. The image must match the plate's lens and aspect. Flint intersects each contact ray with the support plane, measures the imported mesh, and compares its projected bounds with the annotation. Layout validation checks supports and collisions. The clean image preserves source pixels outside the marked rectangles, borrowing the hidden background from the empty plate. Without a supplied empty plate it uses the calibrated room renderer. The Herbarium example uses an authored source image and calibrated contacts. The background behind a prop in an independent photograph needs its own evidence.

## Part acceptance, targeted repair, and the second camera

In the Fern review page, drag a rectangle on the reference to redefine a handle, cage, or glass region. Red pixels mark differences above the RGB tolerance. Download the region file to use the same boxes and thresholds in the CLI. Each region must pass both its pixel-change limit and silhouette overlap. A comparison report includes each candidate’s verdict and a difference image.

From `examples/art_gallery/fern-stall`, run the examples with fresh output directories.

```bash
flint furnish parts --candidate review/missing-rail.glb --out /tmp/fern-missing
flint furnish compare --candidates review/candidates.json --regions review/regions.json --out /tmp/fern-parts-compare
flint furnish repair --candidate review/missing-rail.glb --out /tmp/fern-rail-proposal
flint furnish light-study --out /tmp/fern-light-study
flint furnish holdout --source review/herbarium-input/annotations.json --layout review/herbarium/layout.json --annotations review/holdout/observations.json --out /tmp/fern-aisle
```

The first command intentionally fails on the cage and writes the scores. The repair uses the approved lantern as its geometry donor. It checks the brass vertex data and the surviving index sequence before restoring one rail. Open `index.html?example=repair` to preview both states, apply the repair as one edit, undo, or save and reopen it.

The light study renders an unchanged control beside the edited lamp. The moving-light comparison pairs frames from the same light position. Select polished brass or frosted glass to isolate each response.

The holdout uses a saved layout and a second annotated image from an independently staged camera. It reports marked and projected boxes for both cameras, plus centre error in the aisle. Substitute `review/holdout/subtle-trial.json` to reproduce a 6 cm crate displacement that clears the front-view overlap threshold and fails the aisle test. Both reference images in the example are authored renders.

For device timing, open `benchmark.html` from the gallery bundle on the phone, keep it in the foreground, and tap **Run on this device**. The fine and lean lanterns each get three interleaved passes on the same camera path. The downloadable JSON includes fetch and import times, individual frame intervals, draw counts, rendered dimensions, and GPU draw samples when the browser supports timer queries.
