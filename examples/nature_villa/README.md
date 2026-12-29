# Flint Nature Villa 13

A walkable brick and timber villa for Flint v37. The freestanding Mojo 1.3 module generates the building, furniture, street, plants, material maps, lighting data and camera poses. The browser runs the module as WebAssembly SIMD and renders it with Flint WebGPU. The tour needs no external model, photograph, font or Three.js download.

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

## Frame scheduling and readback

The browser uses the shared WebGPU renderer in [sketch_webgpu.js](../../tools/sketch_webgpu.js). The following APIs work with any scene.

- `const stop = renderer.startFrameLoop(draw)` schedules one synchronous callback per animation frame. Returning `false`, calling `stop()`, or disposing the renderer cancels it. The callback can skip rendering when nothing changes. Nature Villa continues to sample input at rest without submitting GPU work.
- `renderer.captureFrame(view)` takes a view with an explicit single-sample 2D output texture in the preferred canvas format, with `RENDER_ATTACHMENT | COPY_SRC` usage. It appends the copy to the frame encoder and returns a promise for tightly packed RGBA8 pixels in a `Uint8ClampedArray`. A `null` result means all three staging buffers are busy and no work was submitted. Retry that view later. The gallery uses this behavior to retain every thumbnail.
- With `profile: true` and timestamp support, the renderer samples passes into a separate pool of three staging buffers. When that pool fills, it skips profiling for that frame and keeps rendering. `getStats()` reports `profileSamples`, `profileDrops`, `profileErrors`, `profiledFrame`, `captureFrames`, `captureRetries`, and `frameSubmissions`. A late map cannot replace a newer sample. Normal views, gallery views and profiling each use the existing frame submission. Explicit multi-view batches and independent operations such as picking have their own submission boundaries.

### Presentation modes

Flint defaults to `presentation: "direct"`. It renders to the display context in the original submission. This is a good starting point for a tour that draws at most once per display tick. Open Nature Villa with `?presentation=latest` to try decoupled presentation. The package includes both modes.

Use `presentation: "offscreen"` for GPU-only work. Flint reuses a texture without acquiring a canvas image. The latest texture is accessible through `renderer.presentation.getCurrentTexture()` until resize or disposal. For persistent per-frame outputs supply explicit output textures or use `captureFrame`.

Use `presentation: "latest"` when an independent producer can render faster than the display. The final post pass writes directly into a reusable texture. Each completed group replaces the waiting image. A single animation callback copies the newest completed image to the canvas. Intermediate frames still render in full. They can be superseded before presentation. The texture pool is bounded by `maxPresentationBatches` (default 3) plus one waiting image. Increase this option when running with a higher queue limit. Each texture costs roughly width × height × 4 bytes with 8-bit RGBA. Resizing retires the old pool, and late callbacks cannot publish obsolete images.

```js
const renderer = await createFlintWebGPURenderer(canvas, {
  presentation: "latest",
  maxPresentationBatches: 3,
  onPresent(index, submittedAtMs) {
    recordPresentation(index, submittedAtMs);
  },
});
await renderer.runFrames(count, i => renderer.renderFrame(makeView(i)));
console.log(renderer.getSchedulingStats().presentation);
```

`runFrames` reuses the existing group completion promises and includes the final display copy in the drain. If animation callbacks are suspended, the final drain can submit after a 150 ms timeout. The `fallbacks` counter records this. A standalone `renderFrame` in latest mode registers a completion promise without awaiting it. It returns null under backpressure. Before switching from standalone submissions to a bulk run, stop the display loop and await `renderer.presentation.flush()`. The direct and offscreen paths skip display-copy fences. Explicit output textures and capture requests bypass presentation.

`createFlintPresentationContext(canvas, options)` exposes the same target to other WebGPU producers. Set `mode` to `"latest"` or `"offscreen"` and configure it with the device and target format. Pass it as the fourth argument of `createFlintFrameScheduler(queue, globalThis, null, context)` to share completion fences. A caller submitting directly can check `canSubmit()` before rendering, call `submitted()` after submission and call `dispose()` at shutdown.

### Contention and bloom

With adaptive scheduling and latest presentation, `contentionControl` defaults to true. It can also be enabled explicitly in other modes. After a late completion whose service interval exceeds the estimated group GPU time by more than one eighth of the latency budget, a second consecutive late completion can lower the queue cap by one. The controller waits eight retirements between fast reductions and retains the minimum depth and existing sustained-headroom rule for recovery. No display frequency is hard-coded. `contentionReductions` counts these reductions separately from the eight-group controller.

Single-pass bloom keeps the first two reductions in subgroup registers when the adapter reports a minimum subgroup size of 16 or more. This removes the intermediate workgroup array and one barrier while retaining four HDR mip outputs and the existing filter. Devices with smaller or unspecified subgroups use the previous path. `wideBloom: false` selects it explicitly. Uniform packing is reused while size and threshold stay unchanged.

### Bulk rendering

`renderer.runFrames(count, draw, options)` takes a synchronous callback that submits one frame for each zero-based index. Stop any display loop first. The default is **two frames per batch, at most three batches in flight**. The scheduler includes the final drain and handles a short last batch. Only a bounded number of pending groups is retained.

```js
await renderer.runFrames(views.length, i => renderer.renderFrame(views[i]), {
  targetLatencyMs: 1000 / 60,
  onComplete(first, count, delayMs, callbackTimeMs) {
    recordBatch(first, count, delayMs, callbackTimeMs);
  },
});
const timing = renderer.getSchedulingStats();
```

- `framesPerBatch` accepts 1–256. `maxBatchesInFlight` accepts 1–64. `minBatchesInFlight` defaults to two or the cap if it is smaller. The `signal` option cancels further admission and drains work already submitted.
- `adaptive` defaults to true. Every eight retired groups, the scheduler checks callback delays against `targetLatencyMs` (default 16.67 ms). When the stream keeps the GPU busy and misses its budget repeatedly, the scheduler reduces depth by one. It requires two windows of headroom before increasing depth. The target is a tuning input, not a deadline guarantee.
- `pacing` defaults to true. When the estimated busy fraction falls below 50%, an extra midpoint fence lets the next group start as soon as half a slot is free. The remainder waits for the original endpoint. This preserves the frame limit and the original completion samples without sleeps or extra command submissions. The scheduler stops splitting on latency pressure or when occupancy recovers to 65%. Single-frame batches and a one-batch queue do not split.
- With `profile: true` on a device supporting timestamp queries, the renderer supplies recent active GPU pass durations. A caller can seed the estimate with `gpuActiveMs` in milliseconds per frame. Without timing samples, the controller uses callback delays and bursts. To force fixed, whole-batch retirement, set both `adaptive: false` and `pacing: false`. The display loop does not await these bulk retirement promises.

### Timing

`getSchedulingStats()` returns a snapshot of the current or most recent run. It reports depth changes, the lowest limit used, midpoint fences, paced batches and completion delays. `busyFraction` estimates the share of a host observation window spent in this stream's GPU passes. Other applications and driver scheduling also affect that window.

The renderer's asynchronous profiler exposes `getStats().gpuTiming` with active pass time, first-to-last pass span, inter-frame gap and GPU end spacing. `profileReadbackMs` is host time until a mapped timestamp buffer becomes available. A GPU sample on the last frame of a scheduled batch also updates `getSchedulingStats().gpuCompletion` when both its timestamp and queue callback have arrived. Missing samples and unsupported timestamps leave fields null. Late samples cannot overwrite newer results.

`createFlintGpuTimeline()` accepts sequence number, GPU start and end in integer nanoseconds, summed active milliseconds and a host notification time in milliseconds. It keeps each clock's origin separate. `deliveryDeltaMs` is the change in time from the last timestamped pass to the host notification, computed as notification spacing minus GPU end spacing. It includes uninstrumented trailing work, driver delivery and browser scheduling. WebGPU does not expose an absolute browser-only delay. The per-frame notification is a mapping callback, while the per-batch notification is a queue completion callback.

## Rendering experiment

Run from the repository root with Playwright, Chrome with hardware WebGPU timestamp queries, and Three.js r187 installed. Set `THREE_DIR` to the package root if it is outside Node's module path. Set `CHROME` to override the Chrome executable. Use a fresh output folder for each invocation.

```bash
node examples/nature_villa/bench_archviz_vs_three.mjs build/villa/latest
PRESENTATION=direct FIXED_QUEUE=1 node examples/nature_villa/bench_archviz_vs_three.mjs build/villa/direct
PRESENTATION=offscreen node examples/nature_villa/bench_archviz_vs_three.mjs build/villa/offscreen
FIXED_QUEUE=1 QUEUE_DEPTH=3 node examples/nature_villa/bench_archviz_vs_three.mjs build/villa/fixed-six
FIXED_QUEUE=1 QUEUE_DEPTH=4 node examples/nature_villa/bench_archviz_vs_three.mjs build/villa/fixed-eight
```

The benchmark defaults to latest presentation on both engines. Set `PRESENTATION=direct` for the original canvas path or `PRESENTATION=offscreen` for GPU-only rendering. `FIXED_QUEUE=1` disables both admission controllers and staggered refills. `QUEUE_DEPTH` controls the common cap. Set `WIDE_BLOOM=0` to compare the original in-pass reduction.

The 32 pairs cover street and living-room camera turns at dusk, 28 and 64 lights, bloom off and on, and four repetitions. The runner alternates renderer order and starts each arm on a fresh page. Both engines use the same scheduler, a 1280 × 720 target, the Mojo camera, 244,198 source triangles, vertex colors, 24 maps, clustered lighting and cached 1024 × 1024 sun shadows. Three.js uses fixed mesh transforms and `ClusteredLighting` with 80-pixel tiles to match Flint's 16 × 9 × 24 grid. Set `THREE_TILE=32` to check its default tile size. Three.js renders directly without bloom and uses its bloom pipeline when enabled.

Each arm runs two passes over the same camera movement. Each pass resets the camera, warms up for 60 frames, then measures 160 frames. The last 32 warmup frames provide each renderer's median active GPU duration using the same pass instrumentation. The calibration read completes before timing starts. The measured elapsed pass has no timestamp queries or readbacks. The controllers obey the same rules, but can choose different depths based on measured work. In the first pass, elapsed time includes CPU work, queue retirement and final drain, divided by 160. Completion p95 runs from registration of a two-frame completion promise to its callback. Frame p95 begins at each frame's CPU start and ends at its group's callback, so it includes the second frame for the first member of each pair. Neither measures input-to-display latency. In the second pass, WebGPU timestamps cover all render and compute passes. GPU time is the median per-frame span from the first pass start through the last pass end. The benchmark resolves and reads all measurement timestamps after the measured frames. Each trace includes the 80 batch timelines, and both passes record scheduling decisions. Percentiles use nearest rank.

With latest presentation, elapsed time also includes waiting for the final display tick and the GPU copy. `copy_done_p95` starts at CPU preparation of a displayed frame and ends at its copy-completion callback. It excludes physical scanout. Few images reach the display during a short throughput run, so this percentile can equal the sample maximum. `presented` and `superseded` show how many images made it to the canvas and how many were replaced. These counts refer to the wall phase. During the instrumented replay two empty compute passes bracket each copy. The interval between their timestamps includes any intervening driver delays. `gpu_mean_with_copies` sums frame spans and copy intervals and divides by the rendered frame count. The original GPU median remains available separately.

The output includes the schedule, raw frame samples in `runs.jsonl`, all paired results in `pairs.csv` and medians of per-run metrics in `summary.json`. All times are in milliseconds. The runner checks camera samples, scene counts, queue limits, GPU samples, warnings and actual submission counts. The experiment excludes the tour's lightmap, GTAO, adaptive supersampling and UI. Material shading, glass, shadow filtering, exposure and bloom algorithms differ between engines. These results measure the specified workload and cannot establish identical image quality or predict phone frame rates.
