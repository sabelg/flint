# Aspen Square walking performance with parallel visibility

20 December 2026 · Flint v37 · NVIDIA GB10 · Chrome 157.0.8103.78

**The revised build reduced long intervals on PC. It did not sustain 60 FPS on all four layouts.** The previous release and this build ran from local HTTP packages on the same machine, with the same geometry, textures, fixed High and Smooth presets, bloom, shadows, live reflections and render sizes. The main remaining risks are long browser interruptions and GPU cost at the larger PC size.

## How walking felt in the test

The same four routes covered the entrance, corridor, suite 215 and courtyard. Each combined forward motion and turns for 3.3 seconds after warmup. Chrome sampled the latest submitted scene at each animation callback. These intervals measure application delivery. They can vary independently of physical scanout. Short runs can produce a callback rate slightly above the display refresh rate.

| Layout | Earlier FPS | Revised FPS | Earlier gaps over 25 ms | Revised gaps over 25 ms | Revised p99 interval | Revised CPU p95 |
|---|---:|---:|---:|---:|---:|---:|
| PC 1920 × 1080 | 59.83 | 60.16 | 11 / 788 | 5 / 792 | 25.0 ms | 9.5 ms |
| PC 2462 × 1385 | 58.29 | 59.54 | 16 / 766 | 3 / 783 | 20.1 ms | 7.5 ms |
| Emulated portrait 568 × 1229 | 59.53 | 59.46 | 4 / 783 | 4 / 782 | 23.4 ms | 6.8 ms |
| Emulated landscape 1229 × 568 | 59.37 | 58.55 | 5 / 781 | 6 / 770 | 24.6 ms | 8.8 ms |

Across all walks, the weighted rate rose from 59.25 to 59.43 FPS. Intervals over 25 ms fell from 36 / 3,118 to 18 / 3,127. The 99th percentile interval fell from 32.0 to 24.7 ms and CPU p95 fell from 8.9 to 8.3 ms. The worst interval increased from 182.9 to 200.8 ms. That pause occurred on the landscape suite 215 walk. The preceding application tick took 4.6 ms, and no intermediate tick was delivered. These measurements cannot identify the specific source of that pause.

Both runs used a temporary 2560 × 1440 display mode at 59.95 Hz. The original 3840 × 2160 mode at 30 Hz was restored and verified. Flint Studio and the desktop remained active throughout. Studio's GPU use varied substantially. The previous build ran first and the revised build followed with route and layout order reversed. These are individual observations under competing load. The [previous nine-gap investigation](ASPEN_WEBGPU_TAIL_V37.md) used different background conditions and is not a matched baseline.

## What changed

- A Web Worker runs a shared Mojo Wasm broad phase over immutable bounds. Its result can skip work only within a verified movement envelope. The main thread selects ordered near and far instances for the current pose. The worker was usable for 1,528 of 1,539 eligible selections during the paced test. The other 11 used the unrestricted precise filter.
- A changed room invalidates only its source offsets, including inactive retained slots. Each draw keeps the three largest gaps between dirty runs, limiting uploads to four calls. Mean uploaded bytes per frame changed by less than 0.3% on each continuous route set. The implementation saves traffic on sparse changes, while dense list shifts remain expensive.
- The secondary-camera filter reused 60,056 of 133,311 batch decisions after checking the original plane envelope. Every reflection still renders with the current camera. The shared bounds follow the old origin and include jitter, clipping and receiver crop.
- Covered opaque draws use the prepass depth with an equality test and no new depth writes. The winning instance key still controls coplanar ordering. Uncovered cutouts keep their depth writes and original comparison. Uniform material groups can specialize the integer material read from the visibility buffer. Repeated draws also reuse the most recent matching pipeline state.
- The queue remains bounded at three. A slot released within four milliseconds of the scheduled tick can trigger one retry. The first comparison exposed a counter mismatch when a newer submission superseded a retry before the observer ran. The revised probe checks IDs and records superseded retries separately. The incomplete run is excluded. Of six queue denials, five expired and one retry finished between samples. It contributed no extra observed frame.

## Independent GPU replay

Each layout ran 792 fixed camera steps with hardware timestamp queries around existing passes and a queue drain every six frames. The GPU span includes gaps between passes. CPU times in this experiment include the phase instrumentation. Replays and interactive runs have different synchronization patterns. The replay was made before splitting the motion-aware Wasm entry point from the original ABI. The kernel and shaders are the same.

| Layout | Earlier GPU p95 | Revised GPU p95 | Revised GPU p99 | Frames above 16.67 ms, earlier → revised | CPU p95, earlier → revised |
|---|---:|---:|---:|---:|---:|
| PC 1080p | 17.82 ms | 14.25 ms | 15.96 ms | 86 → 4 | 7.4 → 7.4 ms |
| Larger PC | 22.50 ms | 20.28 ms | 23.09 ms | 390 → 255 | 7.2 → 7.2 ms |
| Emulated portrait | 8.38 ms | 6.07 ms | 7.70 ms | 0 → 0 | 5.2 → 5.7 ms |
| Emulated landscape | 9.88 ms | 8.14 ms | 10.53 ms | 0 → 0 | 6.8 → 6.2 ms |

At the larger size, average candidate selection fell from 1.01 to 0.80 ms per frame, and reflection filtering from 0.31 to 0.20 ms. Packing increased from 0.45 to 0.48 ms. The 13 ms GPU p95 target remains open on both PC sizes. Background load varied between the sequential passes, so the GPU differences cannot all be attributed to the code.

## Presentation and controls

Four additional traced entrance and suite walks at both PC sizes yielded 5 / 768 application gaps with Chrome's default configuration and 2 / 784 with explicit Wayland. Chromium Viz reported 59 / 767 and 56 / 784 display-feedback gaps respectively. These figures support further testing of the compositor. They do not justify forcing a browser configuration. Browser feedback cannot prove a physical display deadline.

Separate keyboard and mouse runs measured 58.16 FPS at 1080p and 59.63 FPS at the larger size. Two simultaneous emulated touch contacts measured 59.12 FPS in portrait and 59.59 in landscape. Across 3,068 intervals there were 11 over 25 ms. Remote input dispatch can extend a route. This test verifies movement, yaw and fixed quality. It does not measure end-to-end input latency. No physical phone or mobile GPU was available.

## Correctness and reproduction

All four source scene binaries and 549 unchanged web resources matched the earlier build byte for byte. The reference selection loop agreed on 34,988,405 ordered entries in the four-layout walking replay. The final streamed edition also passed 100 suites in each of three layouts, with 22,079,732 additional ordered entries and 662 room evictions. A separate slow-network check passed on desktop and touch, including detection of one intentionally corrupt response in each run.

The final day and winter runs compared 128 pairs of full-resolution images against the earlier portable edition at four poses on each of 16 routes per season. Of 220,147,648 RGB pixels, 14 differed. One pixel changed by more than five levels in one channel, with a peak change of 6 / 255. This is a sample of moving viewpoints, and it does not establish identity at every pose. The dynamic reflection cache also passed 480 comparisons against freshly computed views with changing crop, jitter, lens and clip planes.

The walking-test page exported four routes on desktop and landscape, plus 36 walks in nine rounds on portrait emulation. The portrait run recorded 3,240 intervals over about 142 seconds, including setup between routes. All three exports passed their fixed-size and error checks. These were functional checks after restoring the 30 Hz desktop. They are excluded from the 59.95 Hz results and provide no evidence about phone thermals.

### Run it again

Use the [engine setup and native checks](WEBGPU_FRAME_PACING_V37.md) and the [Aspen build prerequisites](ASPEN_WEBGPU_V37.md). Keep the old HTML and site in a separate directory. The `--web` option requires an existing scene export. The Netlify packager also needs the suite, bedroom and deck verification outputs. For a new project build, create these using the [example instructions](../examples/aspen_square/README.md).

~~~sh
d=examples/aspen_square
build=build/aspen-parallel37
baseline=build/aspen-webgpu-fast37
out="$build/qa"
mkdir -p "$out"
node "$d/compile_gpu.mjs"
ASPEN_OUT="$PWD/$build" bash "$d/build.sh" --web
python3 "$d/package_netlify.py" "$build"
python3 -m http.server 8841 --bind 127.0.0.1 --directory "$build/netlify/site"
~~~

From another terminal with the same variables, use a hardware WebGPU browser with the window visible on a 60 Hz display. Set `CHROME` to the browser executable if necessary. For matched comparisons, serve the earlier package on another port and repeat the tests. Keep GPU queries and image readbacks separate from interactive timing.

~~~sh
url=http://127.0.0.1:8841/
export EXPECT_BACKEND=webgpu
node "$d/check_visibility_ahead.cjs" "$out" "$url"
node "$d/stream_check.cjs" "$build" "$url"
ON_SCREEN=1 CONTROLS=1 FRAME_AUDIT=1 PROFILE_GPU=0 \
  node "$d/profile_present.cjs" "$out/paced" "$url" landscape,touch,large,desktop 2,215,3,0
ON_SCREEN=1 POINTER_PROFILES=desktop,touch,large,landscape \
  node "$d/profile_pointers.cjs" "$out/input" "$url"
PROBE_PATCH="$d/probes/prepare_cost.cjs" \
  node "$d/profile_gpu_stages.cjs" "$out/after" "$build/netlify/site" large,desktop,touch,landscape 0,3,215,2
for season in day winter; do
  CANDIDATE_FLAGS=validateFilter STEPS=84 LIGHTING="$season" CANDIDATE="$PWD/$build/AspenSquare.html" \
    node "$d/probe_parity.cjs" "$out/final-$season" "$baseline/AspenSquare.html" desktop,large,touch,landscape candidate
done
node "$d/device_check.cjs" "$out" "$url"
python3 "$d/summarize_walks.py" "$out"
~~~

For presentation traces set `TRACE=1` with `profile_present.cjs`, then run `diagnose_pacing.py` on the resulting directory. The trace comparison used Chrome defaults and a second launch with `--ozone-platform=wayland`. The walking-test export now supports nine repeats of four short routes, with the first and last FPS for each route, fixed resolution checks and separate counters for queue pressure, worker results and uploads. Run it in both orientations on the target phone. The test measures frame delivery over time and does not read a device temperature sensor.
