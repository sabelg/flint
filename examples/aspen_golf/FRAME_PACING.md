# Aspen Golf Club and Truscott Place · initial frame pacing study

See [the follow-up frame-drop study](FRAME_DROPS.md) for the current Mojo build, page-specific compositor outcomes and the limitations of the earlier display-feedback counts.

[Open the production tour](https://flint-aspen-golf.netlify.app/) · [Run the on-device test](https://flint-aspen-golf.netlify.app/?benchmark=1)

This study predates the shared Mojo compactor and bounded queue. The current live diagnostics are described in [the tour README](README.md#live-webgpu-frame-delivery).

**The desktop build has enough rendering time for 60 FPS on the GB10. It still has occasional presentation gaps.** The current 4K display mode has a separate hard limit of 30 Hz. The 59.95 Hz tests used a temporary 2560 × 1440 mode at the same desktop scale. Both tests restored the original configuration.

The live site runs the Mojo WebAssembly module with WebGPU, 541 destinations and its original resolution caps. The desktop and phone layouts here all ran on the same Linux ARM64 PC, NVIDIA GB10 and headed Chrome 157.0.8103.78. The two touch layouts use phone dimensions, touch input support and the production mobile quality policy. They cannot establish performance on a phone GPU, its operating system, or a thermally constrained device.

## What was presented

Chrome Viz reported these intervals on its display track. A long interval is one over 25 ms, or about one and a half refresh periods. This threshold helps identify hitches without counting small timing variations as missed refreshes. An 88 ms pause counts as one long interval. The numbers do not count the exact number of missed scanouts.

| Layout and render buffer | Mean FPS | p95 | p99 | Worst | Long intervals | Walk and turn | Turn in place |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PC 2004 × 1127 | 58.55 | 19.80 ms | 33.88 ms | 85.71 ms | 23 / 1,071 | 9 / 533 | 14 / 538 |
| Portrait 687 × 1486 | 58.88 | 23.07 ms | 34.02 ms | 88.22 ms | 31 / 1,073 | 15 / 537 | 16 / 536 |
| Landscape 1486 × 687 | 59.74 | 20.42 ms | 25.57 ms | 43.01 ms | 12 / 1,071 | 5 / 539 | 7 / 532 |

Each layout ran the 18th pond, Truscott Place, Red Mountain Grill, Home 001, the seventh tee and the west galleries. Each start was warmed up before 90 walking and turning updates followed by 90 stationary turns. The test feeds the same movement axes as keyboard or touch into the normal animation loop. Display feedback near the transition can reflect earlier input. Trace events on different routes are never joined. Chrome feedback is a proxy for presentation. It does not measure input-to-photon latency.

The Grill accounted for 14 of the 23 long PC intervals. The seventh tee accounted for 11 of 31 in portrait. Both motions hit long frames. No new field pages were uploaded during these warmed sequences. Cold starts and fast travel are separate workloads.

## Where time went

| Layout | Tick through submit p95 | GPU p95 | GPU max | Mean main pass | Mean reflections |
| --- | ---: | ---: | ---: | ---: | ---: |
| PC | 2.00 ms | 3.47 ms | 5.57 ms | 1.55 ms | 0.26 ms |
| Portrait | 2.60 ms | 1.57 ms | 3.54 ms | 0.65 ms | 0.13 ms |
| Landscape | 0.60 ms | 2.88 ms | 4.92 ms | 1.05 ms | 0.25 ms |

The CPU column comes from the presentation trace. GPU timestamps were collected separately on 2,160 frames, with one readback after each 120-frame sample. The GPU span includes active shadow and reflection passes, the main scene, glow and final grading. None exceeded 16.67 ms. The two columns must not be added. Timestamp queries do not include desktop composition or display.

Only five of 3,240 application updates took more than 16.67 ms from the browser's frame timestamp through submission, including callback delay. In the presentation trace, 19 of 66 long gaps overlapped at least 8 ms of a tracked browser graphics task. The overlapping categories include 15 swaps, six WebGPU tasks, three paint tasks and three command-buffer maintenance tasks. The 85.71 ms PC pause coincided with a 34.27 ms WebGPU task and a 35.53 ms swap task. The 88.22 ms portrait pause overlapped a 79.57 ms swap. This is correlation. The other 47 gaps are not explained by this criterion.

A control retained the camera loop, canvas size and submission of a changing WebGPU clear. It produced 10 long intervals out of 1,070 at the pond and Truscott Place, including five that overlapped long swap tasks. This control is diagnostic only. It shows that eliminating scene rendering cannot guarantee perfectly regular presentation. It does not establish a fixed number of unavoidable misses.

## A tested way to cut submission work

The test-only change joins visible spans with the same mesh and adjacent instance ranges. It preserves instance order, material, mesh, layer, draw stream, and culling. No gaps are filled, so no additional geometry is drawn. It leaves the renderer's resolution, shaders, shadows, reflections, foliage, atmosphere and grading unchanged.

Across 108 reset camera comparisons, indexed draws fell **72.3%** and triangle counts matched. No color channel changed in the full-resolution comparisons. These counts include the shadow passes after resets. They are not representative of the exact draw count on every steady frame.

A separate throughput run drained every six frames, with both orders and 96 frames per block, starting from the same poses. Mean elapsed time per frame fell from 3.46 to 3.33 ms on PC and 2.66 to 2.52 ms in landscape, but rose from 2.05 to 2.19 ms in portrait. The GPU-only results were also mixed. The reduction in draw calls does not predict a proportional improvement in frame rate.

For the on-screen comparison, the same three starts and fixed-quality buffers ran in two reversed orders with lighter tracing. Red Mountain Grill, Truscott Place and the seventh tee each had 120 updates per variant per round, split equally between walking with turns and looking in place. The route order and which variant ran first both reversed. The same trace settings were used within each pair. The short runs are sensitive to background activity and operating system scheduling.

| Layout | Original gaps over 25 ms | Merged gaps over 25 ms | Original p99 | Merged p99 |
| --- | ---: | ---: | ---: | ---: |
| PC | 11 / 713 | 2 / 711 | 27.89 ms | 20.20 ms |
| Portrait | 22 / 717 | 11 / 714 | 33.79 ms | 30.79 ms |
| Landscape | 16 / 708 | 13 / 717 | 27.71 ms | 29.61 ms |
| All | 49 / 2,138 | 26 / 2,142 | 31.74 ms | 27.45 ms |

The rate fell from 2.29% to 1.21%. PC and portrait had fewer gaps in both rounds. Landscape had one additional gap on the second round and a higher pooled p99. The first comparison used an unpublished prototype. The first six-route run and this three-route comparison use different tracing overhead, so only compare the variants within the paired test.

## Recommended order of work

1. Start with the tested adjacent-range merge. Implement it in the shared Mojo draw-list builder with an order-preserving fallback. Compare against the prototype and keep per-layout controls until the landscape tail improves on repeat tests.
2. Target submission and presentation stalls. Record sampled queue completion, outstanding submissions and Chrome display feedback together. When work backs up, test a bounded queue that consumes the latest camera input at submission. Avoid a blocking wait on each frame. Compare control latency alongside frame gaps. If late swaps persist with an empty queue, prioritize compositor and driver diagnostics over more scene culling.
3. Measure a physical phone at its own refresh rate in both orientations, including after sustained use. Run the live walking test, tap **Save data**, and retain the phone model, OS and browser. The exported frame intervals come from animation callbacks. Android FrameTimeline or platform display diagnostics are needed for physical presentation evidence. A browser without timestamp support reports null GPU times.
4. Retain the original quality checks. Compare every proposed change at the same poses and resolution. Extend the repeated trials to all six routes, dusk, water-level changes, cold travel and a longer continuous walk. Require a full run at the target refresh rate without multi-refresh gaps before calling 60 FPS locked. The current 4K 30 Hz mode cannot display 60 unique frames per second. A 60 Hz or faster output mode is required.

## Reproduction

Use the v37 worktree with Playwright on the Node module path, a WebGPU-capable Chrome and a verified 60 Hz desktop. The profiler defaults to the public production URL. In this revision the paired test selects the integrated optimizations and reference path. The earlier prototype numbers above are historical. The trace output contains browser timing records. The short X11 adapter probe failed to provide a WebGPU device on this machine. All reported timings used the normal Wayland Chrome backend.

```bash
export OUT="$PWD/build/golf/pacing"
export ONSCREEN=1
TRACE=1 TAG=visible FRAMES=180 node examples/aspen_golf/profile_pacing.cjs
TRACE=1 CLEAR=1 TAG=clear FRAMES=180 IDS=0-0,0-9 node examples/aspen_golf/profile_pacing.cjs
GPU=1 TAG=cost FRAMES=120 node examples/aspen_golf/profile_pacing.cjs
node examples/aspen_golf/profile_merge.cjs
TRACE=1 LITE=1 PAIRED=1 TAG=paired FRAMES=120 ROUNDS=2 IDS=0-5,0-9,1-7 node examples/aspen_golf/profile_pacing.cjs
python3 examples/aspen_golf/analyze_pacing.py "$OUT"
```

The results archive includes the raw frame and GPU samples, summarized traces, display mode checks and profiler source. Full Chrome traces stay in the local build directory. No public files were modified.
