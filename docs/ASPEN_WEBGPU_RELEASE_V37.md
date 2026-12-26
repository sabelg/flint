# Aspen Square WebGPU walking test

20 December 2026 · [Explore Aspen Square](https://flint-aspen-square.netlify.app/) · [Run the walking test](https://flint-aspen-square.netlify.app/walking-test.html) · [Suite directory](https://flint-aspen-square.netlify.app/suites/)

**Close to 60 FPS, with intermittent gaps.** Release `6b27fbaa3f2aaee387d8e2ac` uses the same package tested on draft `6b27fa25262f90be47a9742d`. The previous production release was `6b27f23f9dbef6dc556064dc`. The four [Flint v37 changes](WEBGPU_FRAME_PACING_V37.md) cover frame submission and binding reuse, asynchronous shader specialization, conservative reflection visibility, and post-processing reuse.

## Live WebGPU frame intervals

The earlier production and new draft runs both used Chrome 157.0.8103.78 with default GPU settings on the NVIDIA GB10. The desktop remained open. The monitor was temporarily set to 2560 × 1440 at 59.95 Hz and then restored to 3840 × 2160 at 30 Hz. The mobile rows used Chrome touch emulation on this computer. No physical phone was connected. The PC measurements cannot establish phone performance or sustained thermal behavior.

Each row combines four approximately 3.3-second walks with alternating turns at the entrance, corridor, suite 215 and courtyard. Both builds kept the requested render buffer size and fixed preset with live reflections. GPU timers, CPU probes and Chromium tracing were disabled. FPS is the total number of rendered-frame intervals divided by total time. Percentiles are nearest rank. A gap over 25 ms is a late interval. These counts do not capture every missed refresh.

| Render buffer | Earlier FPS | New FPS | New p95 | New p99 | Longest gap before → after | Gaps over 25 ms before → after |
|---|---:|---:|---:|---:|---:|---:|
| PC 1920 × 1080 High | 57.84 | 59.82 | 19.9 ms | 21.0 ms | 66.8 → 33.5 ms | 19 → 2 |
| PC 2462 × 1385 High | 55.39 | 59.63 | 19.2 ms | 20.3 ms | 88.0 → 33.4 ms | 25 → 4 |
| Emulated portrait 568 × 1229 Smooth | 59.43 | 59.76 | 21.5 ms | 23.4 ms | 50.1 → 35.3 ms | 6 → 2 |
| Emulated landscape 1229 × 568 Smooth | 57.72 | 59.86 | 21.0 ms | 23.6 ms | 133.5 → 34.3 ms | 14 → 1 |

The two short runs recorded **64 / 3,036** and **9 / 3,144** late intervals. Desktop load and route timing varied. The new renderer reused 38,153 copy bindings with no new copy groups created during these walks, issued 257,286 specialized draws and rejected 623.8 million of 3.47 billion potential reflected triangles before submission. The three-slot queue was full on four animation callbacks.

## Direct input and presentation feedback

For a separate run, Playwright sent held-forward keyboard input plus mouse drags or simultaneous joystick and look gestures. Each route used 120 moves. Touch event delivery took longer. Each recorded frame had to retain fixed quality. The first two columns of results below use animation timestamps, so they include browser scheduling effects.

| Controls | Mean FPS | p95 interval | Longest gap | Gaps over 25 ms |
|---|---:|---:|---:|---:|
| Keyboard and mouse, 1080p | 59.46 | 20.0 ms | 53.3 ms | 3 / 487 |
| Keyboard and mouse, larger PC | 59.65 | 19.4 ms | 34.5 ms | 3 / 485 |
| Dual touch, portrait emulation | 59.70 | 22.4 ms | 51.2 ms | 7 / 1,438 |
| Dual touch, landscape emulation | 59.68 | 21.4 ms | 47.9 ms | 6 / 1,460 |

A separate instrumented run measured Chrome Viz display feedback across the four larger PC routes and four emulated landscape routes. It recorded **41 of 1,567** presentation intervals over 25 ms, with a 50.05 ms maximum. The landscape courtyard alone accounted for 21. That signal differs from animation callback timing and cannot directly measure panel scanout. The earlier traced test forced Vulkan and measured more routes, so its total is unsuitable for a direct comparison.

## GPU replay

The local packages ran sequentially with the same forced Vulkan browser configuration, 198 camera steps per route, identical camera coordinates and orientation, timestamps around the existing GPU passes, one drain per six frames and one readback per route. Batch GPU cost is independent of presentation. Each cell compares 792 frames per version.

| Layout | GPU p95 before → after | Frames above 16.67 ms | CPU p95 before → after |
|---|---:|---:|---:|
| PC 1080p | 14.16 → 13.27 ms | 0 → 0 | 4.8 → 6.6 ms |
| Larger PC | 17.58 → 16.49 ms | 86 → 35 | 5.2 → 6.6 ms |
| Emulated portrait | 5.88 → 5.31 ms | 0 → 0 | 4.8 → 3.5 ms |
| Emulated landscape | 7.38 → 7.01 ms | 0 → 0 | 5.3 → 4.0 ms |

The average larger PC reflection pass dropped from 2.52 to 2.09 ms. Its post-processing pass remained about 2.63 ms. The additional visibility and draw processing left less CPU headroom on desktop. The two heaviest large-buffer routes were suite 215 and the entrance, with 17 and 12 remaining GPU budget misses respectively.

## Visual and functional checks

The daylight comparison used nine camera positions per route in all four layouts. Winter at dusk repeated the comparison at 1080p and emulated portrait. Across **216 image pairs and 347,446,296 pixels**, 658 pixels changed. The largest per-channel difference was 4/255 by day and 6/255 in winter. Only one pixel differed by more than five levels. The final version retains the original screen-space reflection depth lookup because reusing a prior value increased an isolated error to 43/255. Pixel samples are close and do not prove identical rendering at every pose.

The native Mojo and Wasm visibility tests, WebGPU queue and binding checks, 100 suite views, 258 bedroom visits, 420 balcony checks, 624 room-detail frames, 24 graphics combinations, navigation and gallery checks passed. The suite and navigation runs started before the final depth-lookup refinement. The final draft received the repeated pixel, performance and gallery checks. On a physical phone, open the walking test, confirm WebGPU, run in a fixed orientation and use **Save data**. Repeat after warmup in the other orientation.

The archive contains the original profile summaries, candidate timestamps, CPU counters, GPU passes, pixel comparison counts and summarized presentation events. Run `python3 examples/aspen_square/summarize_webgpu.py candidate baseline` in the extracted archive to regenerate `candidate/measurements.json`.

The production viewer, suite directory and walking-test responses matched the tested draft byte for byte. The live test completed all four routes and exported valid WebGPU JSON in desktop, portrait and landscape layouts. These last functional checks ran after the desktop returned to 4K at 30 Hz. The files under `candidate/live` demonstrate that the test works and cannot be used to assess 60 Hz.
