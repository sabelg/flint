# Exploring a registered capture

Open a group to load its completed Ultra volume when present. A version link can include `?project=<flight>&version=exact`. Use the capture options to select a particular version, rendering layer, quality level or calibrated image. Edit opens the ground as an independent design. Save a modified version before returning to the source. No capture geometry is overwritten.

## Controls

- Drag to look or activate Lock mouse. Escape releases pointer lock. The left touch pad and right drag use Aspen Square's shared pointer controls.
- Use WASD or arrows, Shift for sprint and Space for a jump. F switches to flight. Q and E change altitude. A clear descent path is required for landing.
- M opens a north-up orientation map with a local position and camera centers. R returns to the initial view. Options contains speed, field of view and look sensitivity.
- Use the workflow menu for Capture, Edit or Survey. Survey reads the terrain products in a separate review view. Synthetic geometry never enters the survey frame, source graph or GLB export.
- Reality is the default. Immersive is available only for annotated captures. The generated component list supports visibility, horizontal offsets and uniform scale. Changes are local to the browser and flight. Restore item removes an override.

## Data and provenance

The disclosure label marks generated content. A capture with no approved spawn opens in orbit. The ground is an estimated DTM, the DSM is a top surface, the mesh is an estimate from multi-view imagery, and the Gaussian pass is an experimental appearance layer. The mesh support check rejects triangles that stray from the sampled matched points. It is not an accuracy certificate.

`capture_layers.py` derives cameras and matched points in the registered local frame. `support_mesh.py` indexes the uncompressed ODX GLB and caps the embedded texture budget. An optional `frame.json` field named `atlases` lists [byte offset, byte length, width, height] by material for the corresponding private `layers/source.glb`. High and Ultra request one or three close-range atlases via byte ranges. Lower settings retain embedded textures. An incomplete transfer keeps the embedded texture.

Use `python semantics.py frame.json dense.bin review.json staged.json` in the capture environment. Review inputs use the solve's local east, north and elevation axes before the frame offset. Provide a representative field elevation in `base`, an integer `seed`, and approved `stops` as [label, eye, target, optional fly flag]. Both positions are triples. Optional reviewed `features` take kind, center, height and evidence. Check the result before publishing the staged camera manifest. The vegetation rule detects elevated green clusters over locally level terrain. Clusters may join adjacent crowns or mistake green structures for foliage. The reviewed upright is a human-guided hypothesis. The current rules do not perform general neural instance segmentation.

Walking samples an indexed terrain surface and probes nearby reconstructed faces at two heights. Unknown ground interrupts walking in Reality. Procedural terrain, trunk and post collision are approximate. Thin fences, holes and overhead obstructions need particular care. Do not use these contacts as physical safety boundaries. Gaussian appearance has no collision role.

## Requalification

Run `node tools/studio_capture/explore_test.cjs "$PRIVATE_URL"` with Playwright, Chrome and a prepared metric test flight with navigation, contours and generated features. The test exercises walking, flight, visibility, survey isolation, edit and reload. Independently inspect photographs, calibrated views, interactive transitions, and frame presentation times. Keep customer media and geographic details outside the repository.

