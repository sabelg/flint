# Automotive capture review

Use the Python environment for Automotive and the existing platform worker.
Run these commands from the repository root. Keep originals and reports outside Git.

`python tools/automotive/identity.py "$VIN" --capture "$INPUT" --review-cache "$CACHE"`
sends the VIN to NHTSA vPIC and checks named groups locally. A supplement must
agree on VIN, make, model and year and cite its specification. The raw decoded
fields remain available. Only submit media to a trusted Capture service using
the explicit submit option, a source and usage permission. Use one vehicle
per project. Keep open and closed panels in separate groups. Use distinct
projects or capture directories for separate articulation states.

Use `python tools/automotive/viewpoints.py < job.json` for either operation.

* A `match` job supplies `pixels` as width and height, at least six
  `landmarks` as X, Y, Z, pixel column, pixel row and an `initial` camera
  with eye X, Y, Z, aim X, Y on Z=0 and focal length in pixels.
  Use metres, Y up and a level horizon. Reject views with poor residuals,
  roll, significant lens distortion, or incompatible body variants.
* A `coverage` job supplies `centres` as registered camera XYZ triples and
  `regions` keyed by component, each with a `center` triple and zero-based
  `visible` camera indices from reviewed masks. Empty sectors flag angles
  for review. Occupancy alone cannot establish surface coverage.

`intake.register` proposes a positive-scale non-mirrored transform using
at least four matching noncoplanar static landmarks. Review residuals and
occlusion masks before combining observations. Never infer condition from
a reference image. This change does not supply training data or media.

Run `python tools/automotive/test_identity.py` and
`python tools/automotive/test_viewpoints.py` for offline synthetic tests.

## Associate sparse landmarks with reviewed components

Run `python tools/automotive/component_tracks.py "$MODEL" --masks "$LABELS"`
on a single COLMAP text model for one stationary articulation state. Each
registered image ID maps to an integer label PNG named after its numeric ID.
Masks must use the exact registered camera image dimensions and the same
label vocabulary. Reserve 0 for background and 255 for unknown. Without
masks the report describes geometric support only.

The report cross-checks both directions of each track. By default a proposed
component requires three labelled views, at least five degrees of angular
separation and at most two pixels of reported reprojection error. Conflicting
or background labels veto assignment. The output refers to original point
IDs. Keep the source reconstruction and label dictionary with the report.
Thresholds are screening heuristics. Review dynamic, reflective and
occluded regions separately. Run `python tools/automotive/test_component_tracks.py`
for a synthetic consensus and rejection test.
