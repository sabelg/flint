# Connect a plate to a gate in Flint Studio

Place two entities in the Studio scene. Put the first origin at the top of the pressure plate and the second at the foot of the gate hinge. Select the plate, then Ctrl-click the gate so it becomes the primary selection. In the Inspector, choose **Export plate and gate sketch**.

Studio writes a numbered folder under the open project's `interactions/` directory. The sketch uses both world positions, including parent transforms. It supplies a rectangular pressure plate, a counterweight and a hinged panel. Re-exporting creates a fresh folder so earlier edits are preserved. Edit the generated meshes in `main.mojo` to change their appearance.

For the first exported pair, run either command from the Flint checkout, substituting the project's absolute path.

```bash
bash tools/flint.sh sketch /path/to/project/interactions/plate-gate-1/main.mojo
bash tools/flint.sh sketch /path/to/project/interactions/plate-gate-1/main.mojo --release --web --out build/plate-gate.html
```

Tap the scene or press Space to release the weight. The gate opens as the weight lands on the plate. The native animation and browser guest both run `step_link` from `motion.mojo`. You can also build this directory's `main.mojo` with its example anchors.
