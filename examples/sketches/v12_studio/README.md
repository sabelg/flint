# Flint V12

An interactive 65° V12 study drawn in Flint. The red cam covers, twin intake trumpets, timing shields and twelve polished header pipes follow the silhouette in [Bee’s engine study](https://x.com/thtbee_/status/2123843882937155607). The meshes, carbon weave, materials and instrument panel are original to this example.

Build the self-contained browser edition from the repository root.

```bash
bash tools/flint.sh sketch examples/sketches/v12_studio/main.mojo --web --release --out build/web/v12-studio.html
```

Open `build/web/v12-studio.html` in a WebGL 2 browser. Start the engine, adjust the throttle, or switch to slow motion to follow a piston through a revolution. Drag to orbit and pinch or scroll to zoom. The **Inspect** menu on a phone contains the assembly views, system selector and camera presets. On a desktop the inspector stays open. Keys **1–5** select a view and **Space** operates the ignition when the canvas has focus.

For a native view of the assembled model, run `bash tools/flint.sh sketch examples/sketches/v12_studio/main.mojo`. The browser edition adds the interactive inspector and Mojo WebAssembly motion. Crank angle spans a 720° four-stroke cycle. The mechanism solves the slider-crank linkage for each piston and eases shaft speed toward the selected RPM. Dimensions and finishes are a visual interpretation of the clip.
