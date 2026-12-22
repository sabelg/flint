# Aspen Square walking and camera performance

This is the historical profile. See the [updated release results and frame delivery API](FRAME_DELIVERY_V37.md) for the physical 1440p tests, full-detail default and new measurements.

20 December 2026 · Flint v37 · Chrome 157 on NVIDIA GB10 · Netlify release `6b27df2a1e40bdf503e37377`

**The tested PC currently outputs 30 Hz.** A render optimization cannot make that output show 60 distinct frames each second. GNOME reported HDMI-1 at 3840 × 2160 and 30 Hz. The current connection advertises up to 30 Hz at 4K, 59.95 Hz at 2560 × 1440 and 60 Hz at 1920 × 1080. The display mode was left alone. Preserving 4K calls for a 4K60-capable connection and display configuration. This check cannot distinguish a limitation in the port, cable, adapter or display settings.

Use [the full-detail walkthrough](https://flint-aspen-square.netlify.app/?fixed&day) to keep the selected rendering quality while moving. The adaptive mode was the default for this earlier release. The [walking test](https://flint-aspen-square.netlify.app/walking-test.html) measures callback intervals and can export JSON.

## Frame pacing on the deployed site

The route sequence covers Cooper entrance, the Cooper corridor, suite 215 and the pool. The test drives the normal movement controller forward, reversing yaw twice during each 3.3-second route. It waits for the current room, warms up 12 animation callbacks, and checks that every measured frame uses the full selected resolution and a freshly drawn reflection. No GPU queries or pixel reads run during these primary timings. The physical run took one pass. Each virtual profile took two passes, reversing route order on the second.

| Display and preset | Render buffer | Intervals | Callbacks/s | Interval p95 / p99, ms | Over 25 ms | CPU tick p95, ms |
|---|---|---:|---:|---:|---:|---:|
| PC, physical 30 Hz, High | 1920 × 1080 | 398 | 30.00 | 36.3 / 37.3 | 398 | 4.2 |
| PC, virtual 60 Hz, High | 1920 × 1080 | 1,592 | 60.00 | 16.8 / 16.8 | 0 | 3.2 |
| Large PC, virtual 60 Hz, High | 2462 × 1385 | 1,559 | 58.76 | 16.8 / 33.3 | 33 | 3.7 |
| Phone portrait, Smooth | 568 × 1229 | 1,591 | 60.00 | 16.7 / 16.8 | 0 | 3.0 |
| Phone landscape, Smooth | 1229 × 568 | 1,592 | 60.00 | 16.8 / 16.8 | 0 | 2.7 |
| Phone portrait, High | 780 × 1688 | 1,592 | 60.00 | 16.7 / 16.8 | 0 | 3.1 |

Browser animation callbacks [usually follow the refresh rate](https://developer.mozilla.org/en-US/docs/Web/API/Window/requestAnimationFrame). Chrome's virtual 60 Hz display isolates scheduling from the desktop's 30 Hz output. The callback count is not a count of physically presented frames. At 60 Hz the budget is 16.67 ms. A 25 ms threshold separates a normal single interval from a likely skipped refresh. Rounding and timer jitter can put a normal frame at 16.8 ms. The CPU column measures elapsed time in the application's tick, including JavaScript, WASM and graphics submission.

All phone profiles use [Chrome touch emulation](https://developer.chrome.com/docs/devtools/device-mode) on the same GB10. With Chrome's 4× CPU slowdown, Smooth portrait and landscape still gave 60 callbacks/s, with CPU p95 of 7.2 and 8.2 ms respectively over 796 intervals each. This does not simulate a phone GPU, memory bandwidth, heat or battery constraints. No independent hardware phone result is included.

A separate input test drove keyboard and mouse together on desktop and two simultaneous touch contacts on the emulated joystick and view. Both moved and turned on every route, with no intervals over 25 ms across 485 desktop and 1,464 touch intervals. Input dispatch took longer for the emulated contacts, so these runs verify the controls and pacing independently of the fixed-duration comparisons.

**The large desktop entrance was responsible for 23 of 33 long intervals.** Suite 215 accounted for nine and the pool one. The entrance alone ran at 56.68 and 56.38 callbacks/s in the two passes, versus 60 in the corridor. The app's desktop cap is 3.41 million pixels, so the large viewport does not render at 4K. The render buffer at that cap has 64% more pixels than 1080p.

### GPU time during the live walk

A separate virtual-display pass on the public release measured one GPU query per rendered frame. Query results were read only after each route. There were no callback intervals over 25 ms in these three runs.

| Buffer | GPU median, ms | GPU p95, ms | GPU p99, ms |
|---|---:|---:|---:|
| 1920 × 1080 | 7.43 | 12.69 | 14.29 |
| 568 × 1229 | 2.00 | 5.41 | 6.34 |
| 1229 × 568 | 2.78 | 5.54 | 8.33 |

## Where the time went

A separate local run used the packaged geometry, shaders, room pages, camera and textures from this release. It ran 198 fixed simulation steps at 1/60 s per route without display pacing. WebGL elapsed-time queries were collected in batches of six, with separate runs for whole frames and individual passes. No timing query was read until its batch finished. GPU elapsed time can include scheduling or queue stalls. These measurements locate costs under load. Their percentiles cannot be equated with the separate on-screen interval distribution or added to CPU time.

| Buffer | Whole GPU median / p95, ms | Main shading | Reflection shading | Post-processing | Final copy |
|---|---:|---:|---:|---:|---:|
| 1920 × 1080 | 7.97 / 17.12 | 4.24 | 1.82 | 1.59 | 0.76 |
| 2462 × 1385 | 14.00 / 19.99 | 5.78 | 2.17 | 2.89 | 1.17 |
| 568 × 1229 | 1.87 / 6.15 | 1.24 | 0.44 | 0.18 | 0.10 |
| 1229 × 568 | 2.61 / 7.82 | 1.72 | 0.75 | 0.17 | 0.14 |
| 780 × 1688 | 4.10 / 9.93 | 2.00 | 0.80 | 0.99 | 0.56 |

Pass columns show means in milliseconds. At the larger desktop size, the main and reflected shading passes account for 56% of the measured pass time. Post-processing adds about 20%. The glass and effects group, which includes the fountain detail, cost well under 0.1 ms on average across the four routes. CPU visibility work and instance upload recurred on about half the frames. The largest upload in a frame reached 2.82 MB, including any lamp updates.

## Local experiments and release decision

1. **Direct post-processing during movement.** When there are no prior samples, draw the post pass to the canvas directly. If movement stops, regenerate the previous history slot from the retained HDR targets before overwriting them. This reproduced all 307,584,896 pixels in 192 sampled frames across three sizes, including the first two stationary frames and resumed motion.
2. **Compile separate main and reflection fragment programs.** Preserve sample counts but let the compiler remove branches for the other view. This changed six pixels by one channel value in the same comparison. The combined version changed those same six pixels. Both failed strict equality.

The timed comparison alternated baseline, direct output, direct output and baseline at 2462 × 1385. The four routes ran once per trial. GPU results were read after each walk. The direct approach lowered pooled GPU p95 from 17.42 to 16.43 ms. GPU p99 remained at 18.98 ms versus 19.05 ms. The count of GPU samples above 16.67 ms fell from 119 of 1,588 to 71 of 1,581. Animation intervals over 25 ms rose from 4 to 10. Uninstrumented repeats also varied. The experiment does not establish an improvement in delivered smoothness. No candidate was published.

## Next changes to test

1. **Test the actual output path at 60 Hz.** Retain the same pixel count, lighting, materials, bloom, depth of field, and live mirrors. Verify delivered frames on a physical display with compositor timing. Repeat a warm and cold phone run in both orientations. Check the entrance separately.
2. **Reduce invisible shading at the entrance.** Profile opaque geometry, cutout foliage and glazing separately. Use the existing depth prepass to reject occluded work earlier. Cull reflection-only draws against each mirror's visible receiver area with padding for ripples and filter footprints. Preserve every contributing sample. Check doors, windows, mirrors and both seasons.
3. **Reduce long GPU frames and CPU bursts together.** Benchmark the direct path with a stop-frame budget and GPU timing read asynchronously. Reuse unchanged instance ranges between culls, keep a separate lamp draw list, and measure bytes uploaded and preparation time on turns. Avoid inserting a synchronous readback into the live loop.
4. **Qualify on hardware.** Require matched poses, full-size frame equality through starts, turns, stops and stream arrivals, repeatable frame pacing and acceptable long-frame counts on real phones. The current four short routes cannot establish thermal stability or a guarantee across all suites.

## Reproduction

Use the v37 checkout and the packaged site described in [the reconstruction notes](RECONSTRUCTION_V37.md). The tools require Node, Playwright and hardware WebGL 2 in Chrome. A GPU timing run requires `EXT_disjoint_timer_query_webgl2`.

~~~sh
out=build/aspen-profile60
site=build/aspen-recon/netlify/site
d=examples/aspen_square
url=https://flint-aspen-square.netlify.app/
node "$d/profile_motion.cjs" "$out" "$url" physical 1 desktop
node "$d/profile_motion.cjs" "$out" "$url" virtual 2 desktop,touch,landscape,large
node "$d/profile_motion.cjs" "$out" "$url" virtual 2 highTouch
node "$d/profile_pointers.cjs" "$out"
PROFILE_CPU=4 node "$d/profile_motion.cjs" "$out/stress" "$url" virtual 1 touch,landscape
PROFILE_GPU=1 node "$d/profile_motion.cjs" "$out/paced" "$url" virtual 1 desktop,touch,landscape
node "$d/profile_passes.cjs" "$out" "$site" desktop,touch,landscape,large,highTouch 0,3,215,2 198
# Run the next line in a separate terminal while using the local probes below.
node "$d/profile_variants.cjs" "$site" "$out" 8793
node "$d/profile_compare.cjs" "$out" 8793
for k in base1 direct1 direct2 base2; do
  PROFILE_GPU=1 node "$d/profile_motion.cjs" "$out/timed-$k" "http://127.0.0.1:8793/${k%?}/" virtual 1 large 0,215,3,2
done
~~~
