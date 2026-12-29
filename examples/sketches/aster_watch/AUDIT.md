# Aster Watch performance audit

**The most disruptive issue in the linked game is a multi-second pause during the first walk.** It appeared in all three standard runs. A separate trace found the browser waiting for WebGL program information. Normal frames on either side of the pause were typically 16–17 ms apart.

The reference is the production build of [Hogwarts After Dark at 701d5eb](https://github.com/call-me-sensei-app/hogwarts-after-dark/tree/701d5ebb39efd443c7a8e3c9786bd3b6f918fc04). Aster Watch is an original, smaller exploration scene in a local Flint checkout based on f29d65c, with direct wasm32 callbacks. The two experiences share tour, flight and walking modes. Aster Watch has one accessible hall, six viewpoints, a constrained walking area, static water highlights and two lighting presets. It omits the reference's many interiors, activity systems, characters, soundscape, weather and reflection pipeline. The results describe these two builds on this machine. They cannot isolate an engine speedup.

## Chrome at 1280 × 720

Values below are medians of three independent browser launches, except for the worst interval which is the maximum across all three runs. The original Tour canvas was 1280 × 542. Every other canvas was 1280 × 720.

| Build and mode | FPS | p95 ms | Worst ms | Draws per frame | Triangles submitted | JS heap MiB |
|---|---:|---:|---:|---:|---:|---:|
| Reference Tour | 60.0 | 16.9 | 65.8 | 498 | 4,724,565 | 597.7 |
| Reference Fly | 59.2 | 17.0 | 111.5 | 345 | 3,424,569 | 628.8 |
| Reference Walk | 16.2 | 17.0 | 6,244.4 | 475 | 4,136,110 | 633.9 |
| Flint Tour | 60.0 | 17.3 | 23.1 | 35 | 137,631 | 19.1 |
| Flint Fly | 60.0 | 17.3 | 20.5 | 32 | 129,443 | 21.3 |
| Flint Walk | 60.0 | 17.3 | 23.7 | 31 | 126,535 | 20.2 |

**Startup.** The median time from navigation to the first animation callback after a WebGL draw was 8.79 s for the reference (8.13–10.94 s) and 0.477 s for Flint (0.428–0.491 s). This is an early rendering signal. The original blocked for another 5.59–7.14 s in long tasks beginning near this marker. Reaching a first draw is insufficient evidence that controls are responsive. Response bodies observed by that point were 1,740,475 bytes for the reference and 2,675,292 bytes for Flint. Flint embeds the meshes. The original constructs extensive scenery at runtime. The local server applied no HTTP compression.

**Frame pacing.** Reference Walk's three largest per-run intervals were 4,559.7, 6,244.4 and 5,953.5 ms. A single stall affects fewer than 1% of intervals but consumes most of a short run. The 95th percentile alone masks it. Flint had no intervals above 33.34 ms in any of its nine timed windows. Both builds reach the browser's nominal 60 Hz cadence in parts of the test. This measurement cannot estimate uncapped throughput or GPU occupancy.

## 1920 × 1080 spot checks

The reference Tour used 1920 × 865, with all other modes at full height. The first reference run reached the Boathouse on foot and sustained 60.0 FPS there. Its flight timestamps covered only 3.42 s of the intended 6 s, so that flight result is excluded. Flint recorded 58.9, 60.0 and 60.0 FPS in Tour, Fly and Walk respectively.

For the second pair of runs the recorder waited for the first animation callback after the timer deadline to capture a possible final stall. The reference measured 60.0, 59.5 and 38.1 FPS. This time it reached the Viaduct and the worst Walk interval was 3,328.9 ms. Flint measured 60.0 FPS in all three modes, with a worst interval of 23.2 ms. These are single observations per protocol. The differing route and timing prevent attributing a change in performance to resolution alone.

## Findings and next tests

1. **Warm the shader variants used on foot before switching modes.** In a separate run of the stock build, a 6,222 ms long task starting at 29,944.5 ms included 58 calls to getProgramInfoLog taking more than 10 ms each, totaling 5,961 ms (95.8%). A CPU profile also placed the wait under first-use program setup. This identifies a synchronization point. The browser can be waiting for driver work in this call. Simply disabling diagnostics could move the wait elsewhere. Stage [Three's compileAsync](https://github.com/mrdoob/three.js/blob/r187/src/renderers/WebGLRenderer.js#L1505-L1565) for the actual walking materials, lighting and reflection variants, then check first use in a fresh browser. Test the entire transition, including startup, for a displaced stall.
2. **Separate startup from construction of distant districts.** The reference [builds 27 layers in one loop](https://github.com/call-me-sensei-app/hogwarts-after-dark/blob/701d5ebb39efd443c7a8e3c9786bd3b6f918fc04/main.js#L59-L87). Start with the visible district and collision data. Schedule other districts in small batches, or bake static meshes offline. Record time to a visible response to input, long tasks, transfer size and heap after visiting all districts. Flint demonstrates a tradeoff here with its larger initial payload.
3. **Measure the cost of secondary passes and distant detail separately.** The reference's [finish pipeline](https://github.com/call-me-sensei-app/hogwarts-after-dark/blob/701d5ebb39efd443c7a8e3c9786bd3b6f918fc04/finish.js) includes a 4× multisampled half-float target, downsampling, a light field and grading. The main scene has a 4096² shadow map with manual updates. The CPU profile also saw a lake reflection pass. Try a lower-detail reflection list, then vary sample count and post-process resolution independently. Compare GPU timer queries and matched screenshots before adopting a quality change. The draw counts alone do not identify a GPU bottleneck.
4. **Keep Flint batches spatially local as the world grows.** Its 24 painted meshes contain 137,620 triangles. Nearly the entire scene is still submitted in the opening view. Split large batches by visible area if new districts raise costs. Use door-to-door walking, a low flight and distant vistas in regression tests. More aggressive subdivision would also increase draw calls.

## Measurement and reproduction

Ubuntu 24.04.5 on ARM64, NVIDIA GB10 using ANGLE OpenGL ES 3.2, Chrome 157.0.8103.78 headless WebGL2, device scale 1, Node 22.23.5 and playwright-core 1.66.0. Each launch used a new browser profile on loopback, with no HTTP caching. OS and driver caches were not flushed. The same runner selected Tour, Fly and Walk in order, holding W in the latter two. Each mode had 1.8 s to settle and a 6 s timer for requestAnimationFrame sampling. A blocked browser can extend that timer. FPS uses actual elapsed time between the first and last timestamp. Median draw counts and triangle submissions come from a separate 850 ms probe immediately afterward, including instancing and extra passes. Positions can advance between timing and counting. Performance.memory is a JS heap estimate and excludes GPU memory. No instrumentation of WebGL methods was active inside the FPS windows. The first draw, post-window probes and the separate waits run do use wrappers.

From the Flint root after the [web build](README.md), use an unused directory for the reference checkout. CHROME can override the default /usr/bin/google-chrome.

```bash
git clone https://github.com/call-me-sensei-app/hogwarts-after-dark.git build/after-dark-source
git -C build/after-dark-source checkout --detach 701d5ebb39efd443c7a8e3c9786bd3b6f918fc04
(cd build/after-dark-source && npm ci --ignore-scripts && npm run build)
cd build/night-audit
npm install --no-save --ignore-scripts playwright-core@1.66.0
sketch=../../examples/sketches/aster_watch
node "$sketch/bench.mjs" original ../after-dark-source/dist original.json 1280 720 3
node "$sketch/bench.mjs" flint ./aster-watch.html flint.json 1280 720 3
node "$sketch/bench.mjs" waits ../after-dark-source/dist waits.json 1280 720 1
node "$sketch/bench.mjs" original ../after-dark-source/dist original-hd.json 1920 1080 1
node "$sketch/bench.mjs" flint ./aster-watch.html flint-hd.json 1920 1080 1
END_FRAME=1 node "$sketch/bench.mjs" original ../after-dark-source/dist original-tail.json 1920 1080 1
END_FRAME=1 node "$sketch/bench.mjs" flint ./aster-watch.html flint-tail.json 1920 1080 1
node "$sketch/report.mjs" original.json flint.json waits.json original-hd.json flint-hd.json original-tail.json flint-tail.json
node "$sketch/check.mjs" ./aster-watch.html --full-tour
```

The archive includes the JSON traces, topology report and smoke log under build/night-audit. The smoke test opens the standalone HTML offline at 1920 × 1080. It checks all six shots and the loop, mode changes, flight altitude, drag, collision with the parapet and central plinth, both lighting states, wasm handles, pause and resume. All checks passed. Re-exporting the unedited Blender master also produced four byte-identical GLBs. This was a sketch-specific test on one GPU and browser. The full engine gate, other browsers and touch hardware were outside the test matrix.
