# Aster Watch

An original moonlit observatory for Flint. Open the generated **aster-watch.html** directly in Chrome. The single file includes the scenery and direct wasm32 callbacks and works offline.

**Tour** follows six ten-second shots and loops. **Places** jumps straight to the lake, bridge, court, rotunda, rooftop or islands. Use 1, 2 and 3 for tour, free flight and walking. Drag to look and use WASD to move. Shift increases speed. Q and E change altitude in flight. Space pauses, L switches between amber and azure lighting. Touch controls provide drag, forward and back. Flight is a bounded inspection camera that can pass through buildings. Walking has a constrained path across the bridge, around the court and into the central hall.

All scenery is Blender geometry, including the sky, stars and water highlights. The saved master has metric units, 24 painted meshes grouped by location and material, a preview camera and keyframes on the two spinning instruments. The static meshes are batched. Use Edit Mode and Select Linked over a piece to work on an individual lamp, pane or architectural part. The geometry uses vertex paint without external textures. The sky is intentionally open at its poles. The other meshes pass edge manifold and face area checks, which do not test solid intersections or fabrication readiness.

## Build from the supplied GLBs

Use the Flint checkout root for shell commands. The package preserves the example directory structure. The Mojo stage loads four GLBs and sets the camera and lighting. Mojo callbacks animate the Crown, Orrery, Ember and lights. The web companion provides camera controls, collision checks and the interface. Use the web build for the complete experience.

```bash
sketch=examples/sketches/aster_watch
out=build/night-audit
mkdir -p "$out"
bash tools/flint.sh sketch "$sketch/main.mojo" --web --release --out "$out/aster-watch.html"
```

## Edit in Blender

The saved **Aster-Watch.blend** is the editable source. Save a working copy. Keep the three moving collections Crown, Orrery and Ember as single-mesh, single-material assemblies with their existing origins. Apply shape edits in Edit Mode. Static objects belong in the other collections. The web runtime owns movement and placement of rotating assemblies. Preview keyframes in Blender show their pivots and do not drive the browser.

Export the working copy into a staging directory with Blender 5.2.2. The helper reads frame 1, restores local pivots and converts Blender linear vertex paint to Flint tint values in memory. It does not save over your blend file. Review staging before replacing the runtime assets and rerunning the build.

```bash
blender -b --factory-startup --offline-mode --disable-autoexec "$sketch/assets/Aster-Watch.blend" \
  --python-exit-code 1 -P "$PWD/$sketch/export_edits.py" -- "$out/reexport"
for part in Watch Crown Orrery Ember; do
  cmp "$out/reexport/$part.glb" "$sketch/assets/$part.glb"
done
```

The comparison should pass for the unchanged master. After intentional edits expect differences. Copy the reviewed GLBs to the sketch's assets directory before republishing.

To regenerate the original scene from scratch, run the following command. **This replaces the generated master and all four GLBs.** Keep custom edits in a separate file.

```bash
blender -b --factory-startup --offline-mode --disable-autoexec \
  --python-exit-code 1 -P "$PWD/$sketch/author.py"
```

## Verify

See [the performance audit](AUDIT.md) for workload scope, reproduction and timings. The full browser smoke test uses an offline file URL and captures all tour stops, controls and both light settings.
