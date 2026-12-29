# Mojo WebAssembly in the Flint browser viewer

## Build and serve a viewer

Use the repository's Mojo binary and a baked sketch scene. The unified build shares an arena between physics and terrain. It caches the compiled objects for physics, terrain and the allocator separately.

```bash
mojo_bin=.pixi/envs/default/bin/mojo
python3 tools/sketch_wasm.py --unified-world-pcg --simd128 \
  "$mojo_bin" src/flint/wasm/world_runtime.mojo build/web
python3 tools/sketch_wasm.py --mode audio-worklet \
  "$mojo_bin" src/flint/audio/wasm_worklet.mojo build/web/audio.wasm
python3 tools/sketch_web.py build/scene.bin build/web/index.html demo.mojo \
  --worker --world-wasm build/web/world_runtime.wasm \
  --pcg-wasm build/web/pcg_runtime.wasm --audio-wasm build/web/audio.wasm
python3 -m http.server --directory build/web 8000
```

Open `http://localhost:8000`. Omit `--simd128` for a scalar build. HTTPS or localhost enables the browser storage and audio worklet APIs.

## Build a web project with one command

```bash
flint web new my_app --template compute      # scaffolds app.mojo, shaders/*.mojo & index.html (starter|compute)
flint web check examples/flint_web_starter   # static preflight: WASM exports, WGSL reserved words, unknown calls & ALU stats
flint web build examples/flint_web_starter   # writes examples/flint_web_starter/dist (--manifest --spirv optional)
flint web dev examples/flint_web_starter     # serves it on localhost:8000 and rebuilds after changes
flint web deploy examples/flint_web_starter --site my-site --prod  # builds & deploys dist/ to Netlify (--dry-run supported)
```

A project is a folder with `app.mojo` for calculations, `shaders/*.mojo` for graphics, and the page itself. Either Mojo part may be left out. The output folder works on any static web host:

- `app.wasm` has the functions of `app.mojo` marked with `@export("name")` and `abi("C")`. It may use `String`, `List`, `Dict` and functions such as `sin`, which come from the page's `Math`.
- `flint_app.js` has the shaders as WGSL and the code that connects the parts. `load()` returns your functions with `alloc`, `free` and typed views of memory. `createRenderPipeline`, `createComputePipeline`, `createBindGroup` and `writeUniforms` use the names from the Mojo shaders. `writeUniforms` accepts numbers and vectors; write matrices and arrays into the buffer yourself.
- Everything else is copied, except `.mojo` files, hidden files and folders named `dist`.

The first build also compiles the shader compiler, which takes about half a minute. The WASM build needs `llc`, `opt` and `wasm-ld`. The build reports what the shader compiler finds and calls to functions that don't exist. It also names variables whose name WGSL reserves, such as `smooth`. Other mistakes, such as mixed types, first show as an error in the browser.

## Run app.mojo without a browser

`flint web run` compiles `app.mojo` to WASM, turns that into machine code with Flint's JIT and calls your functions on this computer. Use it to check results and to time a function:

```bash
flint web run examples/flint_web_starter   # lists the functions
flint web run examples/flint_web_starter "p = f32(24000)" "points_init(p, 6000)" "points_step(p, 6000, 0.016) * 500" "show(p, 8)"
```

- `p = f32(24000)` reserves memory for that many numbers (`f32`, `i32`, `u32` or `u8`); `p = file(data.bin)` fills it from a file.
- `points_step(...) * 500` calls a function 500 times and prints the average time.
- `show(p, 8)` prints the first numbers.

It runs on x86-64 and ARM64. This build has no SIMD, so a browser can be faster. Shaders don't run here.

## Build a module that uses strings and lists

`compile_library` in `tools/sketch_wasm.py` builds Mojo code that uses `String`, `List` or `Dict` into one `.wasm` without host imports. It links the heap in `src/flint/wasm/heap_runtime.mojo`, which grows memory on demand. Mark each entry point with `@export` and `abi("C")`. The page passes data in through `flint_heap_alloc` and `flint_heap_free`, and reads `memory.buffer` again after each call. The code sees `FLINT_NO_FILES` defined, and printed text is discarded.

`Int` has 32 bits in the browser. Use `UInt64` for values such as packed dictionary keys.

The Mojo to WGSL compiler in `examples/flint_mojo_wgsl` is built this way. Rebuild it after changing the compiler:

```bash
python3 examples/flint_mojo_wgsl/build_wasm.py
```

## Edit terrain while the world runs

```js
const params = {0: 888, 1: 63};  // seed and grid resolution
await flintTerrain.cook(params, {workers: 2});
const stopWatching = flintTerrain.watch("/pcg_runtime.wasm", {params, workers: 2});
// Call stopWatching() to end the watch.
```

Rebuild after editing the terrain Mojo source. The viewer stages a changed module in a worker, verifies its shared-storage signature and size, cooks into separate storage, then attaches the new terrain to the live physics world. Use `flintTerrain.reload(url, params, {workers: 2})` to await one swap. A rejected candidate leaves the previous terrain available. The supported counts are 1, 2 and 4. Workers calculate disjoint heightfield rows. The coordinator assembles those rows in order before erosion and scattering. The cook result includes the terrain hash, typed geometry buffers and the combined Wasm linear-memory allocation in bytes.

## Stream and pick buildings

```js
const tiles = flintTerrain.streamTileset("/city/tileset.json", {
  idProperty: "buildingId", concurrency: 2, origin: [0, 0, 0]
});
await tiles.done;
const building = flintViewer.pickAt(0.5, 0.5)?.feature;
console.log(building?.id, building?.properties);
tiles.close();
```

Buildings become pickable as each tile arrives. The camera prioritizes queued requests by distance. A dedicated worker fetches explicit b3dm v1 tiles, parses their embedded GLB, and runs the Mojo geometry decoder. The viewer reads per-building IDs from JSON batch-table arrays. For Earth-fixed coordinates, pass a nearby tileset-space origin. Successfully decoded resources are saved in the origin private file system when available. An unsuccessful request can then use that origin's cached copy. The loader supports explicit triangle content and embedded geometry. Implicit tiling, nested tileset files and binary batch-table property decoding are outside this implementation.

## Inspect GPU culling

The WebGPU opaque pass can cull Mojo-generated triangle clusters and draw them indirectly on adapters with `indirect-first-instance`. Open the same camera view with `?meshlets=off` for the reference indexed draw. Add `profileGpu=1` to the query to measure CPU submission time and, on adapters with timestamp queries, GPU frame time. The following readback reports how many clusters actually drew instances in the last indirect pass.

```js
console.log(flintWebGPURenderer.getStats());
console.log(await flintWebGPURenderer.getMeshletVisibility());
```

## Schedule a Cycles revision

Enable audio in the viewer first. Each row contains cycle position, voice ID, pitch, velocity, pan and duration in seconds. The worklet can stage one full replacement at a time. A newer pending edit supersedes the previous pending edit.

```js
const steps = [[0, 20, 69, 0.8, 0, 0.15], [0.5, 20, 76, 0.6, 0, 0.15]];
flintAudioWorklet.schedulePattern(steps, {period: 1});  // next cycle
// Or choose an absolute AudioContext frame with enough time for message delivery.
flintAudioWorklet.schedulePattern(steps, {frame: flintAudioWorklet.currentFrame + 8192, period: 1});
```

## Verify a build

Run `python3 tools/test_wasm_browser_features.py` with Mojo and Chrome or Chromium installed. The test builds fresh exports, starts an HTTP server, holds a tile response open, and exercises the viewer through Chrome DevTools. Its JSON output includes terrain kernel median and p95, worker cook times, Wasm linear-memory sizes, PCM comparisons, and image and pick comparisons on compatible WebGPU adapters. Those measurements describe the browser and machine running the test.

To run the identical heightfield benchmark on a physical phone, export the benchmark into a fresh directory and serve it over HTTP. Open the printed server port on the workstation’s LAN address in the phone browser, then tap **Measure 64 × 64 terrain**. The page reports its user agent and kernel median and p95 in milliseconds.

```bash
python3 tools/test_wasm_browser_features.py --export-benchmark build/terrain-benchmark
python3 -m http.server --directory build/terrain-benchmark 8000
```

Web sketch callbacks use the direct wasm32 SDK by default and fall back to pinned Mojo 1.3 when the SDK is unavailable or the direct build fails. World, PCG and audio exports still use the pinned compiler by default. Their direct build links relocatable wasm32 objects emitted by Mojo. See the [SDK installation instructions](WASM32_SDK.md).

## Publish cacheable Wasm modules

Build the scalar and SIMD world/PCG exports into separate directories, then pass both pairs to the exporter. With `--wasm-assets` the HTML references SHA-256-named files under `wasm/`. The browser probes SIMD support, compiles the selected modules with streaming compilation when served as `application/wasm`, and passes compiled modules to the worker. Add `?flintWasm=scalar` to exercise the scalar build. For an offline HTML export, omit the three hosted Wasm options.

```bash
python3 tools/sketch_web.py build/scene.bin build/web/index.html demo.mojo --worker \
  --wasm-assets --world-wasm build/scalar/world_runtime.wasm --pcg-wasm build/scalar/pcg_runtime.wasm \
  --simd-world-wasm build/simd/world_runtime.wasm --simd-pcg-wasm build/simd/pcg_runtime.wasm
```

Serve the hashed files with `Cache-Control: public, max-age=31536000, immutable`. The HTML should revalidate so it picks up changed module URLs. Keep older hashed files available for viewers that still reference them. The same options are available through `flint publish web` and `flint sketch --web`.

## Verify terrain compatibility and performance

```bash
python3 docs/research/mojo-wasm/prepare.py build/research/terrain
python3 docs/research/mojo-wasm/verify.py build/research/terrain
python3 tools/test_wasm_browser_features.py
```

The first two commands require Chrome or Chromium, Firefox and geckodriver. They compare an exhaustive scalar control, an exhaustive SIMD control and the production bounded SIMD kernel across 212 recipes. They check the original 120-recipe digest and compare the world hash and active heights, geometry, instances and spline buffers per recipe. To check against older binaries, give `prepare.py` a `--reference-dir` containing `scalar.wasm` and `simd.wasm`.

The viewer test times edits through the first submitted frame with the new terrain installed. It measures a second stream of independent seeds through mesh installation for tiles/s. The result includes the coordinator cook, packing, round trip, attachment, worker reply and mesh installation times. `linearBytes` measures allocated Wasm pages. `copyBytes` counts the explicit copies of collision state, active geometry and height rows on the staging path. It excludes browser messaging internals, renderer format conversion and GPU upload. Linux process-tree RSS and proportional set size cover the whole test browser and are sampled separately.

The unified manifest records features, exported function signatures, memory imports and limits from the linked Wasm. Physics and PCG each expose a compiled descriptor of the shared records. Hot reload compares the descriptor, instantiates the candidate with ordinary worker memory and type-checks candidate exports against the running module before attaching the new tile.


## Build and verify direct wasm32

From the Flint checkout, install the ordinary Pixi environment, then build the experimental SDK. Setup verifies the Modular source archive against a pinned SHA-256, applies Flint’s target patch, builds the matching compiler and standard library with Bazel, and links a checked-array probe before publishing the local launcher. A first build requires network access, a native build toolchain and room for Bazel’s compiler and LLVM cache. Keep the versioned SDK directory and its Bazel outputs available when using the launcher.

```bash
pixi install
pixi run setup-wasm32
python3 tools/sketch_wasm.py --direct-wasm32 --simd128 --unified-world-pcg \
  build/wasm32-sdk/mojo src/flint/wasm/world_runtime.mojo build/direct/simd
python3 tools/sketch_wasm.py --direct-wasm32 --mode audio-worklet \
  build/wasm32-sdk/mojo src/flint/audio/wasm_worklet.mojo build/direct/audio.wasm
```

Mojo emits a wasm32 object for each module, including Flint’s arena allocator. LLD links those objects and checks the same required exports and host import allowlist as the shipping exporter. A failed checked access traps in the freestanding target. The default assertion configuration needs no file descriptors, stderr or host allocator.

Run the following browser comparisons with Chrome or Chromium, Firefox and geckodriver installed. The runtime verifier builds both toolchains' scalar exports, drops a rigid body onto cooked terrain in dedicated workers, compares every step hash and the final transform data, and compares stereo PCM from offline AudioWorklets. The terrain corpus also checks the direct SIMD build against exhaustive scalar and SIMD controls.

```bash
python3 docs/research/mojo-wasm/verify_runtime.py build/research/direct-runtime
python3 docs/research/mojo-wasm/prepare.py build/research/direct-corpus \
  --candidate-wasm build/direct/simd/pcg_runtime.wasm
python3 docs/research/mojo-wasm/verify.py build/research/direct-corpus
```

The ABI probe separately checks 32-bit pointers, nested record layout, an i64 read/write and a deliberate checked Mojo array access. The existing viewer test covers a mixed-compiler terrain hot swap and sample-accurate live revisions in Chrome.

```bash
sdk_source="$(dirname "$(realpath build/wasm32-sdk/mojo)")/source"
python3 docs/research/mojo-wasm/direct_probe.py "$sdk_source" build/research/direct-probe
FLINT_TEST_DIRECT_MOJO="$PWD/build/wasm32-sdk/mojo" python3 tools/test_wasm_browser_features.py
```

### Publish an interactive sketch

The CLI uses the native toolchain to capture the initial Stage3D scene. It prefers the wasm32 SDK to compile the companion behavior and its writable state. The callback owns its zero-initialized state slots, prop records and scratch bytes in each Wasm instance. Use `--pinned-wasm32` to force the pinned build or `--direct-wasm32` to require the direct build. To use a different wasm32 SDK, set `FLINT_WASM32_MOJO` to its executable path.

```bash
flint publish web --project examples/sketches/learn/plate_gate --out build/plate-gate
python3 docs/research/mojo-wasm/verify_callback.py build/research/sketch-callback
```

The verifier publishes both versions, then uses Chrome DevTools and Firefox WebDriver to send a one-tick Space press and a separate mouse press to fresh viewers. It compares WebGL2 framebuffers at eight fixed ticks, including the fall and the settled gate after release. A companion probe checks the optional control and read exports, the final state and prop slots, both ends of the scratch region, and isolation between simultaneous instances. The output directory contains both published sketches and `parity.json` with callback and framebuffer SHA-256 hashes.

### Release gaps

| Priority | Remaining work | Acceptance test |
|---|---|---|
| 1 | Restore incremental object reuse for the direct launcher. The current exporter bypasses that cache because the launcher alone does not identify its compiler and standard library. | Edit one terrain function. Check that only PCG recompiles, that physics and the allocator are reused, and that the linked Wasm matches a clean direct build byte for byte. |
| 2 | Qualify runtime cost and device coverage. The direct SIMD row kernel took longer in the desktop comparison even though full default cooks were comparable or faster. | Repeat same-source row and full-cook timings with fixed workloads, then run the parity corpus and measure startup on Safari and physical mobile targets. |

[Direct object verification](research/mojo-wasm/direct-verification.json) · [Earlier wasm32 IR comparison](research/mojo-wasm/verification.json)
