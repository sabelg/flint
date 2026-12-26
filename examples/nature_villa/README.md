# Flint Nature Villa 13

A walkable brick and timber villa for Flint v37. The freestanding Mojo 1.2 module generates the building, furniture, street, plants, material maps, lighting data and camera poses. The browser runs the module as WebAssembly SIMD and renders it with Flint WebGPU. The tour needs no external model, photograph, font or Three.js download.

The scene has 13 material groups, eight sets of albedo, normal and ORM maps, a secondary UV lightmap and 28 lights. A voxel visibility pass bakes diffuse occlusion into the vertices. The nine gallery tiles come from live offscreen renders in the current style and lighting. Ordinary views stop submitting frames once they settle.

## Explore

Select **Walk inside**, drag to look around and use WASD or the arrow keys to move. Shift speeds up walking. On a touchscreen use the thumb pad, drag to turn and pinch to zoom. At **Stair Atrium** walk forward to climb. Use the return passage on the right to reach the next flight. The floor buttons take you directly between levels.

The 12 saved views include the street, courtyard, entry, lounge, dining room, stairwell, study, bedroom, balcony and roof pavilion. Press M for destinations, T for materials, P for the plan, G for the gallery, N for dusk and H to hide or restore the controls. Press Escape to dismiss a panel.

Use `?room=3&dusk=1` for the living room at dusk, `?style=1` for Honey Oak, `?clean=1` for an unobstructed view or `?stats=1` for continuous rendering and timing. A simplified Canvas 2D preview is available without WebGPU or with `?fallback=2d`. It does not reproduce the WebGPU materials or shadows.

## Build and verify

From the repository root with the Flint toolchain installed, run the following commands.

```bash
python3 examples/nature_villa/build_wasm.py --simd128
node examples/nature_villa/verify_villa.mjs
python3 examples/nature_villa/package_web.py --out build/villa/dist --standalone build/villa/NatureVilla13.html
python3 -m http.server 43714 --bind 127.0.0.1 --directory build/villa/dist
```

Open [the local tour](http://127.0.0.1:43714/) or open the single HTML export directly in a WebGPU browser. Use HTTPS when serving to another device. The packager writes known files without deleting the rest of its destination, so use an empty folder for deployment.

The Node verifier runs the shipped WASM and checks material coverage, indices, normals, architectural joins, portrait and landscape framing, the entrance route, interrupted walks and both stair flights. An optional Chromium test needs Playwright and a WebGPU-capable browser. Set `CHROME` to an installed Chrome executable if needed.

```bash
node examples/nature_villa/verify_browser.mjs build/villa/NatureVilla13.html
node examples/nature_villa/verify_browser.mjs http://127.0.0.1:43714/
```

## Rendering experiment

`node examples/nature_villa/bench_archviz_vs_three.mjs` uses Playwright and a local Three.js r187 installation. Set `THREE_DIR` to the package root if it is outside Node’s module path. It compares a moving street camera at 1280 × 720 with 28 and 64 lights. Both renderers consume the same generated geometry, vertex colors and 24 material maps. The experiment omits the tour lightmap. Shading, shadow filtering, postprocessing and timestamp collection differ between backends, so results are workload measurements and do not establish equivalent image quality.
