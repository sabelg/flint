# The Bellkeeper’s Coast

Play a young ferry pilot carrying bread across a tidal harbor. You can call on the lighthouse keeper, row into the flooded foundry and uncover the village quay’s secret. The first chapter ends when you find the old ferry chart.

## Play

Use WASD or the arrow keys to walk and row. Drag the scene to turn the camera, press E to interact and press J to open the journal. On a touchscreen, steer with the thumbstick, drag the harbor to look around and tap the action shown near a bell, berth or discovery.

Walk into a slatted fish box to push it. If it goes over the dock edge, it falls and floats with the tide. Row alongside a striped channel buoy to knock it away from its mooring and watch it swing back.

Open the journal for a harbor map. **Return home** brings you and the skiff back to the village quay. Discoveries and the last safe landing are saved in the current browser.

## Build

From the Flint repository root, run

```sh
bash tools/flint.sh sketch examples/sketches/bellkeepers_coast/main.mojo --web --release --out build/web/bellkeepers-coast.html
```

Run `node examples/sketches/bellkeepers_coast/test_motion.mjs` after the build to exercise the walking and object physics in the exported WebAssembly.

Serve the generated HTML over HTTP to play. The page includes the game code, models and textures.

## Edit the harbor

The [Blender scene](assets/bellkeepers-harbor.blend) contains the original village, lighthouse, foundry, skiff, bells and characters. The playable pilot has a swept dark quiff, rectangular glasses, a printed heather shirt, tattooed forearms and red clogs. The standing and seated versions share the portrait. The separate arm and leg meshes pivot at the shoulders, hips and knees when walking or rowing. The exported GLBs live alongside the Blender scene. Edit the stage in [main.mojo](main.mojo), tide and movement rules in [behavior.mojo](behavior.mojo), and the journal, controls and audio in [main.web.html](main.web.html).
