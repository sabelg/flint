# Full-detail motion in Flint v37

[Explore Aspen Square](https://flint-aspen-square.netlify.app/?fixed&day) or [run the walking test](https://flint-aspen-square.netlify.app/walking-test.html). Full detail keeps the selected preset in motion. On touch screens the default preset is Smooth. On desktop the default is High. Neither changes its resolution, shadows, reflection frequency, scene geometry, lens settings or textures in response to frame time. Screenshots still accumulate four or eight subpixel samples.

## Release measurements

Netlify release `6b27e948d48a45a7c5c9434f` ran in Chrome 157 on an NVIDIA GB10. The four routes cover the entrance, upper corridor, suite 215 and courtyard. The controller walked and changed direction twice over 3.3 seconds per route. Tests waited for room detail and warmed up for 12 callbacks. The physical runs repeated the route set in reverse order. The virtual profiles ran once each. Frame rates use timestamps of rendered ticks. They cannot confirm actual panel scanout. Separate GPU timings use WebGL elapsed-time queries read after each walk.

| Display and preset | Buffer | Intervals | FPS | p95 / p99 interval (ms) | Over 25 ms | CPU p95 (ms) | GPU p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Physical 1440p at 59.95 Hz, High | 1920 × 1080 | 1,497 | 56.54 | 19.6 / 20.0 | 0 | 4.1 | — |
| Physical 1440p at 59.95 Hz, High | 2462 × 1385 | 1,489 | 56.28 | 19.7 / 20.0 | 2 | 3.7 | — |
| Virtual 60 Hz, High | 1920 × 1080 | 796 | 60.00 | 16.8 / 16.8 | 0 | 3.5 | 13.03 |
| Virtual 60 Hz, High | 2462 × 1385 | 782 | 58.95 | 16.8 / 33.3 | 14 | 3.9 | 16.95 |
| Emulated phone portrait, Smooth | 568 × 1229 | 796 | 60.00 | 16.7 / 16.8 | 0 | 3.0 | 5.28 |
| Emulated phone landscape, Smooth | 1229 × 568 | 796 | 60.00 | 16.8 / 16.8 | 0 | 3.4 | 6.47 |

**A sustained 60 FPS on physical devices remains unverified.** The desktop was restored to its original 3840 × 2160 at 30 Hz after both physical tests. The first build measured 59.77 and 59.87 FPS on the same monitor. Replacing imported floating-point maximum calls with finite comparisons reduced physical-run CPU p95 from 7.5 to 4.1 ms and from 6.9 to 3.7 ms. The second run delivered fewer frames. Blank controls measured 59.93–59.96 Hz in both runs. These separate runs do not isolate the cause of the scheduling difference. Both phone layouts use the workstation's GPU. A real phone is needed for thermal and device-specific results.

The large virtual viewport missed 14 intervals over 25 ms, including 11 at the entrance. The separate large-buffer GPU run reached 17.83 ms p95 at the entrance and 17.19 ms in suite 215, exceeding the 16.67 ms budget. At 1080p every route stayed below that budget at p95. The [previous full-detail release](ASPEN_SQUARE_60FPS.md) averaged 58.76 FPS over two large virtual passes. The small change in the new one-pass result does not establish a repeatable speedup.

On the final physical large-buffer run, retained ranges avoided 7.34% of candidate upload bytes. Independent shadow views uploaded 1.38 MB. Visibility rejected 287,503 instance submissions across 741 updates, and 1,497 moving frames went straight to the canvas. The reflection scissor excluded 12.65% of the full horizontal reflection area, including 34.7% at the entrance. The prior release also used scissoring. These area counters measure coverage against an uncropped target.

**Live inputs.** On the Netlify production release, keyboard movement with mouse dragging and simultaneous emulated joystick and touch dragging both averaged 60 FPS across all four routes on Chrome's virtual display. No interval exceeded 25 ms across 484 desktop and 1,464 touch intervals. The test sends 120 pointer movements per route. Emulated touch dispatch takes longer, so the two profiles do not follow equal-duration paths.

**Image comparison.** The previous full-detail renderer and release agreed exactly across 1,248 sampled frames and 1,767,291,056 pixels. The tests covered 768 moving frames from all 100 suites and 28 views on two layouts, 288 winter camera and lens sweeps, and 192 moving, stopped and restarted frames on three layouts. This verifies the sampled poses. The gallery checks also covered 258 bedroom visits, 420 summer and winter balcony views and 200 door approaches.

## Using the renderer components

1. **Conservative visibility.** Use `flint.render.frame_delivery.plane_hides` for a sphere and an opaque rectangular blocker. The visibility test accounts for motion since the last cull. `hidden_by_rects` checks the regular and mirrored eyes, with the latter clipped to the floor. Supply only faces guaranteed to survive the draw filters. Supply a conservative mesh radius in local coordinates. Bounds use the largest absolute scale component. Skip uncertain models by storing the bitwise complement of their source offset. Aspen excludes doors, moving leaves, glass and potential blockers, and bypasses this optimization for light and vanity views.
2. **Retained instances.** The native `compact_instances` function and `flint_pack_instances` Wasm export share one implementation. `FlintInstanceStream` in `tools/frame_delivery.js` allocates separate retained near and far records in the module's linear memory. Each batch has a Float32 source array and a WebGL buffer. Populate `indices` with float offsets, call `begin(eye, floor, drift)` once per visibility update, offer opaque rectangles, then call `pack(batch, count, unitRadius)` and `upload(gl, batch)`. Omitting the radius disables occlusion. Hold source order stable and call `invalidate(batch)` after updates or buffer replacement. Reserve memory before making other views and avoid growing it while views are live. Use `FlintTransientStream` for independent light views so that updating the shadow atlas leaves the camera cache intact.
3. **Reflection coverage.** Compute a conservative upper row for all reflective receivers. Expand it for distortion, ripples, mip filters and jitter. Apply a scissor and pass `flintReflectionLimit` to the reflected vertex program to reject instances wholly outside the receiver. Use the full height when the bound is uncertain. A moving camera still gets a fresh reflection.
4. **Direct presentation.** `FlintTemporalResolve.begin` permits the post pass to target the canvas on a frame with no usable history. Before overwriting its HDR inputs, the first stationary frame regenerates that history slot using the previous uniforms. Keep those inputs alive until the replay and reset when replacing targets. This saves a full-size copy on moving frames.
5. **Frame pacing.** `FlintFrameClock.due` follows the browser on 30, 60, 90 and 144 Hz displays. It targets 60 FPS on integer multiples such as 120 and 240 Hz, with elapsed time taken from the last rendered frame. `?nativeRate` bypasses the cap. The clock cannot make a 30 Hz connection display 60 distinct frames. The standalone GNOME test helper verifies a requested single-monitor mode, applies it temporarily for one child command, and checks the restored mode in a `finally` block. The walkthrough never changes OS settings.

## Reproduction

Use the v37 Mojo environment, the WebAssembly linker and Chrome with hardware WebGL 2. Set `old` to a preserved portable build and `out` to the new build. Run the checks serially for timings. Set `url` to the release or a local HTTP server serving the packaged site. Use an HTTPS origin or loopback for room integrity checks.

~~~sh
d=examples/aspen_square
old=build/aspen-recon
out=build/aspen-sixty
url=http://127.0.0.1:8796/
ASPEN_OUT="$PWD/$out" bash "$d/build.sh"
mojo build -I src -I tests -O3 --fp-mode contract=off --Werror \
  tests/test_flint_v5_frame_delivery.mojo -o "$out/frame_delivery_test"
"$out/frame_delivery_test"
node tests/js/test_frame_delivery.cjs "$out/walk.wasm"
for suite in collection bedroom balcony; do node "$d/${suite}_check.cjs" "$out"; done
python3 "$d/package_netlify.py" "$out"
# In another terminal, run python3 -m http.server 8796 --bind 127.0.0.1 --directory build/aspen-sixty/netlify/site
ASPEN_SITE="$url" node "$d/fidelity_check.cjs" "$old" "$out" fixed release
ASPEN_SITE="$url" node "$d/fidelity_check.cjs" "$old" "$out" fixed winter --sweep
node "$d/profile_motion.cjs" "$out/final-cadence" "$url" virtual 1 touch,landscape,desktop,large
PROFILE_GPU=1 node "$d/profile_motion.cjs" "$out/final-gpu" "$url" virtual 1 large,desktop,landscape,touch
node "$d/profile_pointers.cjs" "$out" "$url"
node "$d/device_check.cjs" "$out" "$url"
# Verify support without changing the display.
/usr/bin/python3 tools/flint_display.py --check --size 2560x1440 --hz 60
~~~

For the transition comparison serve a directory with `base/` and `new/` pointing to the respective streaming builds and an empty HTML document under `compare/`. Run `node examples/aspen_square/profile_compare.cjs "$out" 8795 new` with the server on loopback port 8795. The historical shader variant experiment used the previous release.

On a single GNOME display with 2× desktop scaling, this optional command runs the physical test and automatically restores the previous mode. It changes the desktop for approximately one minute.

~~~sh
/usr/bin/python3 tools/flint_display.py --size 2560x1440 --hz 60 --log "$out/final-display.json" -- \
  node "$d/profile_motion.cjs" "$out/final-monitor" "$url" physical 2 desktop2x,large2x
~~~
