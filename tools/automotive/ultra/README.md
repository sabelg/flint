# Automotive in Flint Studio

The Studio library opens the vehicle at `/?project=tacoma`. Add
`&revision=8a9552ad` for the previous geometry and lighting or `&view=Photo`
for a stock-reference angle. The recovery branch `recovery/tacoma-baseline`
preserves the exact previous source. The live comparison shares current
navigation and export fixes. The stills and video are captures of Studio.

## Scope and evidence

The vehicle is an authored reference. No photographed VIN-specific surface,
defect, equipment condition or mechanical fit has been recovered. The stock
images cited in the manifest informed visual inspection and were not bundled.
The nominal length and axle spacing come from the short-bed specification.
The remaining contours, trim and internal placement are approximate.
Mechanical models are unsuitable for repair or part identification.

The viewer uses Studio's existing WebGL2 host, scene editor, orbit controls,
HDR maps and GLB exporter. The browser package does not change the native
renderer or the Sketch SDK. Its labels describe CPU-authored shapes and
rasterized lighting. No path tracing is used. Preview omits tread blocks.
High adds a reflected floor. Ultra enables transmissive glass. Cinematic
also raises stationary pixel density within a pixel budget. The in-view
counter samples successive active frames and holds the last sample at rest.

## Reuse

- `coachwork.js` builds centred rigid parts, sampled panel surfaces, corner
  deformation and microfinish textures. Its short-range voxel shading is
  baked in the rest pose. Automatic tessellation depends on section count
  and primitive dimensions. The floor reflection uses a separate camera.
- `tacoma.js`, `inspection.js` and `tacoma.json` hold the authored design.
  Frame units are metres, Y up, positive Z forward, positive X driver side.
  The returned root has an identity. Named groups contain motion limits,
  source classification and material names. Keep all independently moving
  regions in separate groups. The Studio adapter holds the named camera
  positions and ground-contact locations. Supply matching placements for a
  new model.
- `vehicle.js` drives independent joints and views. In Studio,
  `window.flintVehicle` exposes `view`, `select`, `articulate`, `lights`,
  `environment`, `quality`, `layer`, `loadObservedGLB`, `lift` and `metrics`.
  The SDK is available while exploring. Edit hands the scene to Studio.
  GLB preserves the static hierarchy and extras. Runtime controls and
  lighting stay in Studio.
- Use `loadObservedGLB(buffer, manifest)` for a reviewed, self-contained GLB.
  Supply the matching `vin`, `source`, `provenance` of Observed or Reconstructed,
  `approval` of Reviewed, a finite row-major 4×4 `matrix` and exact component
  names in `regions`. The caller is responsible for validating source rights,
  scale, registration and region completeness. Reality isolates the input.
  Immersive suppresses complete mapped groups. Articulation is disabled with
  a static capture overlay. Compare against isolated Reality and inspect
  overlap before publishing. Unknown alignment or defects require review.
  Imported layers are session-local.

## Intake

Use the platform Python environment with the dependencies for
`tools/platform/pipelines.py`. Run from the repository root.

```sh
python3 tools/automotive/identity.py 3TMLB5JNXRM033080 --supplement tools/automotive/ultra/tacoma.json
python3 tools/automotive/identity.py "$VIN" --capture "$MEDIA" --review-cache "$CACHE"
python3 tools/automotive/test_identity.py
```

Place original media in separate folders named `exterior-closed`,
`exterior-open`, `interior`, `engine`, `cargo`, `wheels-suspension`,
`underbody` and `details`. Keep the cache outside the source tree.
The command queries NHTSA. Media remain local unless explicitly submitted.
JPEG and PNG batches use Flint's exposure, sharpness and adjacent ORB
correspondence checks. MP4 and MOV files use Flint's bounded frame selection.
Unchanged batches reuse checkpoints. Changing files in one batch invalidates
its review. No automatic semantic sorting or image-only coverage guarantee
is provided. Use registered camera centres with the existing coverage tool
for directional gaps.

To enqueue authorized uploads to an existing private Flint Capture project,
set `FLINT_URL` and `FLINT_KEY_FILE`. Supply `--submit-to PROJECT_ID`,
`--source CREDIT` and `--license TERMS`. Optional `--reconstruct` queues
photo registration for groups with three or more images. Inspect the selected
video frames before submitting them as a group. The CLI streams originals
and retains the returned job IDs in its JSON output. It does not purchase,
publish or modify inventory records.

`intake.register` fits a similarity to at least four non-coplanar landmarks
and rejects reflected or out-of-tolerance fits. Landmark residuals do not
establish surface fidelity. Review alignment with independent points.
Dense, splat and neural reconstruction remain independent processing paths.
No eligible Tacoma sequence was available to validate them on this truck.

## Regression

With Playwright and a local Chrome installation, set `CHROME`, `STUDIO_URL`
and `REVIEW_DIR` to the executable, private project URL and an empty output
directory. Run `node tools/automotive/ultra/review.cjs`. This exercises the
1440 × 900 opening camera, direct door selection, stations, joints, inspection
and lighting. The recorded input sequence includes its own camera motions.
