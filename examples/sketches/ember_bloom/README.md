# Ember Bloom

An enamel flower opens above a midnight-blue porcelain foot. Thirty-three folded petals surround an amber seed head and fifteen brass stamens. The browser cuts each petal from indexed triangles and bends its vertices around a creased spine as the flower breathes. A fine brass inlay follows the moving ridges.

Hold the primary pointer to open the flower. Move across the open petals to carry a warm light over their folds. Right-drag to orbit the sculpture, or scroll to zoom. The lamp follows the pointer from the current camera angle and stops at the bloom's rim. Release to let the flower close around the orbiting light.

Hold **Shift** and drag across an enamel petal to gild it. The gold follows the petal when it folds. Paint lasts until the page is reloaded. The brush uses the nearest triangle's texture coordinates, so stamens and brass inlay can interrupt a stroke. The moving petals cast shadows from the gallery sun.

From the engine checkout, export the artwork with

```bash
bash tools/flint.sh sketch examples/sketches/ember_bloom/main.mojo \
  --web-runtime examples/sketches/ember_bloom/behavior.mojo \
  --out build/web/ember-bloom.html --release
```

Open `build/web/ember-bloom.html` directly in a WebGL 2 browser. The native scene supplies the mount, seed head and stamens. The embedded Mojo callback creates the corolla and light during playback.
