# Aspen Square WebGPU · the nine late frames

20 December 2026 · Flint v37 · [Production walkthrough](https://flint-aspen-square.netlify.app/) · [Walking test](https://flint-aspen-square.netlify.app/walking-test.html)

**The CPU regression and the remaining pauses have different causes.** Visibility work is measurable and a Mojo prototype reduced it. The longer interruptions also occur with an empty queue and a short application tick. The current desktop setting is 4K at 30 Hz. To display 60 distinct frames per second this setup needs the 1440p mode or another 60 Hz display path.

## Where the nine gaps occurred

The original fixed-quality release test recorded nine intervals above 25 ms out of 3,144. These are application timestamps of successive rendered frames. They cannot identify the number of missed physical refreshes or establish what the GPU was doing at that instant. The times below end at the next rendered frame, measured from the first recorded frame of each route.

| Layout and route | Route time | Interval | Queue-full callbacks in the whole route |
|---|---:|---:|---:|
| 1080p corridor | 399 ms | 33.4 ms | 1 total for both gaps |
| 1080p corridor | 432 ms | 33.5 ms | Same route |
| Portrait entrance | 2,451 ms | 33.4 ms | 1 |
| Portrait courtyard | 71 ms | 35.3 ms | 0 |
| Larger PC entrance | 84 ms | 30.6 ms | 1 |
| Larger PC corridor | 1,521 ms | 33.4 ms | 0 |
| Larger PC courtyard | 2,819 ms | 33.3 ms | 1 total for both gaps |
| Larger PC courtyard | 2,866 ms | 30.3 ms | Same route |
| Landscape corridor | 769 ms | 34.3 ms | 0 |

The four queue denials were counted per route. The original run had no per-frame queue or browser trace. I cannot assign those four to specific gaps after the fact. Only two of the nine occurred again within 50 ms of the same route time in either repeat. The pauses did not reliably follow a single camera position.

## What happened during repeats

Two runs of the 16 production walks in opposite orders on Chrome 157.0.8103.78, NVIDIA GB10, 59.95 Hz. The desktop stayed open. Each combined forward movement and turns for 3.3 seconds after warmup. Fixed High and Smooth retained the original dimensions, lighting, bloom and fresh reflections. The mobile layouts run on the GB10, so this does not measure a physical phone.

| Layout | Mean FPS | Gaps over 25 ms | Longest | Queue denials |
|---|---:|---:|---:|---:|
| PC 1920 × 1080 | 59.83 | 2 | 51.9 ms | 0 |
| PC 2462 × 1385 | 59.68 | 7 | 51.0 ms | 2 |
| Emulated portrait 568 × 1229 | 59.69 | 7 | 51.0 ms | 0 |
| Emulated landscape 1229 × 568 | 59.67 | 5 | 45.6 ms | 1 |

- **21 of 6,285 intervals exceeded 25 ms.** Three included a full three-slot queue. The other 18 contained no intermediate application callback, and the frame clock skipped none. All five gaps over 45 ms began with zero outstanding frames at the start of the preceding tick.
- **The previous application tick took 1.8 ms at the median and at most 5.3 ms before these gaps.** In two cases the browser delivered the tick so late that it finished more than 16.67 ms after its scheduled timestamp. A late callback and expensive rendering are distinct failure modes.
- **Completion notifications arrived late.** The median time from the previous submission returning to its existing completion callback was 50.2 ms before a gap, versus 9.2 ms otherwise. It exceeded 25 ms before 15 of 21 gaps, and before 31 of the other 6,264 intervals. This includes scheduling and delivery of the promise in JavaScript. The [WebGPU queue specification](https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone) explains why the callback cannot substitute for GPU timestamps.
- **Chrome's swap path is a concrete lead.** In a separate 12-route trace, three of six late application intervals overlapped 51–57 ms `SkiaOutputSurfaceImplOnGpu::SwapBuffers` tasks on Chrome's GPU thread. The other three did not show the same pattern. Those events alone cannot distinguish driver behavior from desktop composition. Chrome Viz reported 40 of 2,350 display-feedback intervals over 25 ms. This is a different signal from animation timestamps and is not an independent physical scanout measurement. See the [Chromium frame tracing guide](https://chromium.googlesource.com/chromium/src/+/main/docs/speed/debug-janks.md).

## CPU attribution and GPU budget

I instrumented the camera filter, packing and upload calls separately. Two deterministic replays per PC size ran 198 steps per route with timestamp queries around existing passes and one drain every six frames. The replay cost is wall time spent in application and browser calls. It cannot be added to GPU time to predict FPS. The earlier production comparison and this run have different probe overhead.

| Replay CPU p95 | Prior release | Current release | Local Mojo candidate |
|---|---:|---:|---:|
| PC 1080p | 5.75 ms | 6.29 ms | 5.60 ms |
| Larger PC | 5.51 ms | 5.40 ms | 5.17 ms |

The previous 6.6 ms p95 on both PC sizes did not reproduce exactly. Mean CPU time still rose from 2.13 to 2.61 ms at 1080p and from 2.13 to 2.38 ms on the larger buffer. The new independent reflection filter averaged 0.27 and 0.24 ms per frame, respectively. It provides real GPU savings, so disabling it would sacrifice part of the previous improvement.

At each size the renderer rebuilt visibility on 786 of 1,584 frames. Every one of the slowest 79 frames was a rebuild. Their average costs show where to work next.

| Slowest 5% | Candidate selection | Packing and blockers | Upload calls | Secondary view filtering |
|---|---:|---:|---:|---:|
| 1080p | 3.68 ms | 1.49 ms | 1.12 ms | 0.45 ms |
| Larger PC | 3.19 ms | 1.34 ms | 1.02 ms | 0.42 ms |

At 1080p a visibility rebuild averaged 4.17 ms versus 1.07 ms otherwise. Rebuilds uploaded about 1.4 MB. The prototype moved the primary per-instance loop into Mojo compiled to Wasm, retained the same branch conditions and order, and reduced the selection phase of slow frames to 2.27 and 2.04 ms. The camera, renderer, original shader quality and passes stayed intact. The validation pass compared 35,008,783 ordered near and far entries across all four layouts without a mismatch.

**High-resolution GPU headroom is still thin.** The current larger replay had a 16.88 ms GPU p95 with 98 of 1,584 frames over 16.67 ms. The entrance accounted for 41, suite 215 for 23, corridor and courtyard for 17 each. On those frames, main color including glass averaged 8.93 ms, reflection 2.74 ms, visibility coverage 2.42 ms and post 2.39 ms. At 1080p only one GPU span exceeded the budget. These are batched measurements with Vulkan explicitly selected. The interactive results used normal Chrome GPU settings.

## Did the prototype fix stutter?

No. I assigned each route to either the current JavaScript candidate loop or the local Mojo/Wasm prototype, ran the sequence forward and backward, then switched every assignment and repeated it. Both ran in the same instrumented local release package in regular Chrome at 59.95 Hz. Each implementation received 32 walks and 6,278 rendered intervals. They used the same live effects and quality presets.

| Layout | Application CPU p95, JS → Mojo | Gaps over 25 ms, JS → Mojo |
|---|---:|---:|
| 1080p | 6.0 → 5.6 ms | 6 → 6 |
| Larger PC | 4.3 → 5.8 ms | 6 → 5 |
| Portrait emulation | 4.9 → 3.3 ms | 4 → 6 |
| Landscape emulation | 5.0 → 4.3 ms | 8 → 6 |
| Combined | 5.0 → 5.0 ms | 24 → 23 |

Pooled CPU p99 improved from 6.9 to 6.2 ms. The prototype had fewer long gaps in seven comparisons, more in nine and an equal count in sixteen. Mean frame rate moved from 59.66 to 59.69 FPS. This is insufficient evidence of a pacing win. The larger PC p95 regression also warrants another controlled test before adopting this path. No experimental changes were published.

The image check compared the current and prototype portable builds at four early camera positions on all 16 routes. Across 64 image pairs and 110,073,824 pixels, six pixels changed. The maximum channel difference was 4/255. These samples found no visible regression and cannot establish identity at all poses.

## What to try next

1. **Isolate browser presentation first.** Pair Chrome GPU-process thread scheduling and swap traces with compositor and driver timing. Compare the identical 1440p build and fixed render buffer on the default desktop and a direct Wayland Chrome session, under similar load. Use browser display feedback and actual input-to-display latency. Enlarging the queue cannot address the long gaps that occurred with an empty queue.
2. **Keep camera preparation off the critical path.** Test a worker that prepares the next candidate list from immutable spatial pages. Use the union of current and predicted frusta with conservative motion bounds. Submit the newest camera pose. Fall back to exact selection on missed predictions, teleports, room changes and moving doors. Compare ordered candidate lists and rendered pixels throughout. The synchronous Mojo experiment is a useful starting point for this test.
3. **Reduce packing and upload spikes.** Track changed pages, keep stable instance slots and update only the affected ranges. Cache secondary-view bounds with a conservative validity test covering jitter, camera and receiver-plane changes. Keep the live mirror render. The earlier GPU gather experiment saved bytes without improving frame time, so validate tail latency before integrating it.
4. **Leave GPU headroom.** Start with entrance and suite 215. Profile overdraw in main color and coverage, then specialize only verified uniform material groups and reject provably occluded work. Retain the current sample counts, texture sizes, bloom, exposure, shadows and fresh reflections. A useful target is GPU p95 below 13 ms and p99 below 16.67 ms at the larger buffer.
5. **Verify on a physical phone.** Repeat the [walking test](https://flint-aspen-square.netlify.app/walking-test.html) at a 60 Hz refresh rate in both orientations after warming up. Save the JSON with the phone model. On Android, pair it with [Perfetto FrameTimeline](https://perfetto.dev/docs/data-sources/frametimeline) where supported. Emulation cannot determine thermal throttling, mobile GPU cost or physical presentation. For a sustained claim, test longer walks with direct controls, no long gaps and no image regressions over repeated runs.

All temporary display changes were restored to the original 4K mode. The experiment archive includes the measurements, reduced trace events and scripts to regenerate the summaries.
