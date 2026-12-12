# Tidal Loom

Twenty-five hollow enamel vanes turn on a brass axle. A low wave travels from one end to the other, opening gaps between the vanes and closing them again. Five pale shuttles follow a bowed wire across the front.

Press **B** to switch between low and high tide. High tide quickens the wave, widens the sweep, and turns the blue-green enamel toward vermilion. Press **B** again to ease back. Hold the primary pointer and move across the sculpture to fold a band of vanes under your hand. Moving downward deepens the fold.

From the Flint checkout, export the standalone browser piece with

```bash
bash tools/flint.sh sketch examples/sketches/tidal_loom/main.mojo \
  --web-runtime examples/sketches/tidal_loom/behavior.mojo \
  --out build/web/tidal-loom.html --release
```

Open `build/web/tidal-loom.html` in a WebGL 2 browser. The page contains the sculpture and its Mojo-compiled WebAssembly score. `main.mojo` defines the geometry and lights, `behavior.mojo` performs the score, and `score.mojo` keeps their dimensions, palette, and shuttle path in agreement.
