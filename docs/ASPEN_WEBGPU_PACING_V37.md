# Aspen Square WebGPU frame pacing

20 December 2026 · Flint v37 · [Explore](https://flint-aspen-square.netlify.app/) · [Walking test](https://flint-aspen-square.netlify.app/walking-test.html)

**The live build still misses 60 FPS.** Two problems need separate fixes. At the larger PC resolution, expensive material passes can use the entire 16.67 ms budget. At every resolution, occasional stalls in Chrome's GPU process coincide with much longer gaps. The best tested shader change cut GPU budget misses by 44% over matched large frames. Its effect on actual presentation still needs testing.

## What a visitor experiences

On the live Netlify site I used Chrome 157.0.8103.78 with its default GPU settings, no GPU timers and no Chromium tracing. Each route combined forward motion and alternating turns for about 3.3 seconds after warmup. The four routes start at the entrance, corridor, suite 215 and courtyard. These figures use the application's timestamps for new frames. Physical display feedback was captured separately.

| Fixed render buffer | Mean FPS | p95 interval | p99 interval | Longest | Gaps over 25 ms | Slowest route |
|---|---:|---:|---:|---:|---:|---|
| PC High 1920 × 1080 | 57.84 | 20.2 ms | 39.1 ms | 66.8 ms | 19 / 760 | Corridor 55.71 FPS |
| PC High 2462 × 1385 | 55.39 | 22.1 ms | 49.3 ms | 88.0 ms | 25 / 729 | Courtyard 52.66 FPS |
| Emulated portrait Smooth 568 × 1229 | 59.43 | 19.5 ms | 21.8 ms | 50.1 ms | 6 / 781 | Courtyard 58.74 FPS |
| Emulated landscape Smooth 1229 × 568 | 57.72 | 23.0 ms | 43.0 ms | 133.5 ms | 14 / 766 | Suite 215 at 54.06 FPS |

The 133.5 ms landscape hitch happened at the entrance. A lower mean and the largest individual hitch need not occur on the same route. Rates pool intervals by elapsed time. Percentiles use nearest rank. A gap over 25 ms flags a conspicuous pause and does not count every missed refresh.

A separate input test sent forward movement and mouse drags at 1080p, then simultaneous virtual joystick and swipe gestures in portrait. PC averaged **59.35 FPS** with 5 of 488 intervals over 25 ms and a 35.7 ms maximum. Emulated touch averaged **59.42 FPS** with 12 of 1,464 over 25 ms and a 46.0 ms maximum. Each path used 120 movement events. Browser input delivery made the touch runs longer. Input paths and the scripted routes are different workloads.

All runs used a desktop NVIDIA GB10 with the desktop open. I verified 2560 × 1440 at 59.95 Hz for the on-screen runs and restored 3840 × 2160 at 30 Hz afterward. This display cannot show 60 distinct frames per second in its current 4K mode. Render buffer sizes above are independent of the monitor mode. The mobile rows exercise phone layouts and controls on the GB10. No physical phone result was available, so mobile GPU cost, heat and display cadence remain unknown.

## Why the pauses occur

A second test ran the local release package on the 59.95 Hz display with Chromium tracing and the Linux Vulkan path selected explicitly. This is a diagnostic run with different browser settings. It measures Chrome Viz presentation feedback between route markers, which does not independently measure panel scanout. See [Chromium's frame diagnostic guide](https://chromium.googlesource.com/chromium/src/+/main/docs/speed/debug-janks.md).

- **46 of 3,093 presentation intervals exceeded 25 ms** with GPU timer queries disabled. Of these, 31 overlapped at least 10 ms of a single WebGPU, command-buffer maintenance or swap task. A WebGPU task alone met that threshold in 24. The categories overlap. These timings show correlation and leave 15 gaps unexplained by this test.
- **The longest pause was 167.06 ms in the larger courtyard view.** A Chrome GPU-process `CommandBufferStub::PerformWork` task ran for 142.82 ms and consumed 1.63 ms of thread CPU. The longest Flint tick through submission there took 5.8 ms. Driver waits and OS scheduling remain possible. Chrome's trace alone cannot separate them.
- **The ordinary CPU path had headroom.** Across 3,112 frames the application tick through submission took 5.1 ms at p95. Only two exceeded 16.67 ms. The WebGPU pipeline cache gained no entries during these warm walks. Initial load and room transitions need separate cold tests.
- **Profiling overhead matters.** In a separate eight-route pass with GPU query readbacks enabled, 67 of 1,516 presentation intervals exceeded 25 ms. Large PC GPU p95 ranged from 11.45 to 14.51 ms and emulated portrait from 2.56 to 3.38 ms. The order and route subset changed, so the difference cannot be attributed solely to readbacks. Keep them opt-in.

## What the experiments changed

I replayed 198 deterministic camera steps per route using the published WebGPU shaders and assets. Timestamp pairs surround the existing passes, with a queue drain every six frames and one readback at the end of each route. This measures GPU cost under load, separately from the on-screen runs. No adaptive resolution, motion-quality reduction, stale reflections or omitted effects were allowed. The two comparisons reversed both route order and which implementation ran first.

| GPU p95 in ms | Baseline A | Specialized A | Baseline B | Specialized B |
|---|---:|---:|---:|---:|
| Larger PC | 17.65 | 16.71 | 17.37 | 16.91 |
| PC 1080p | 13.82 | 13.34 | 14.15 | 12.97 |
| Emulated portrait | 5.90 | 5.13 | 5.94 | 5.51 |
| Emulated landscape | 7.24 | — | 7.93 | 6.59 |

**Specialized shaders.** The experiment made pass flags and selected material IDs constant for each eligible draw. At the large size, GPU frames over 16.67 ms fell from 84 to 43 on run A and 78 to 49 on run B, each with 792 frames. Excluding six frames with differing triangle counts in B gives **161 to 90 misses out of 1,578 matched frames** across both runs. This compares matching position, yaw, draw and triangle counts. It does not predict the percentage of visible hitches removed. The prototype builds keys during draws and increased large CPU p95 from 4.6 to 5.9 ms on A and 4.6 to 4.9 ms on B.

**GPU-resident instance data.** Sending indices and gathering records on the GPU reduced mean large instance writes from 694,513 to 92,611 bytes per frame. The additional compute pass left GPU p95 at 17.67 ms versus 17.65 ms. Among 786 matched frames, misses rose from 83 to 84. Defer this version.

**Image check.** Nine camera positions per route across four sizes gave 144 full-resolution RGB comparisons per prototype using the self-contained build. Of 247,666,104 pixels, 471 changed with specialization and 18 with the resident data path. The largest channel delta in either was 4/255. These daylight samples are very close, not bit-identical. Night, changing weather, transitions and sustained motion still need validation before shipping.

## Recommended work in order

1. **Reduce GPU-process stalls.** Cache copy and mip bind groups against existing texture views in `tools/flint_material_gpu.js`. Reuse stable draw commands where possible. Compare two and three reusable upload slots, recycling each by asynchronous completion and sampling the newest camera input just before submission. Keep the queue bounded. Avoid a synchronous fence per frame. Track input latency alongside presentation gaps to detect hidden buffering.
2. **Precompute the shader variants.** Bake fixed material and pass flags, precompute lookup keys and prepare variants asynchronously before first use. Keep a general path for draws whose material varies. In the 20 slowest frames of the large entrance, the main color pass including glass and foliage averaged 10.67 ms, reflection 2.84 ms, coverage 2.17 ms and post 1.64 ms. Main color also cost 10.31 ms in the courtyard. Optimize these materials first.
3. **Target the corridor separately.** Its slow frames spent 5.62 ms in main color, 3.96 ms in reflection, 2.69 ms in coverage and 3.56 ms in post. Test conservative visibility rejection for reflected objects and reuse exact intermediate samples in post. Preserve reflection updates, coverage, lighting, bloom, texture detail and output dimensions.
4. **Validate under sustained input.** Repeat longer warm and cold walks in alternating order with normal Chrome settings. Compare presentation p99, gaps over 25 ms, input latency and image differences. Target GPU p95 below 13 ms for headroom and zero long presentation gaps in repeated 60 Hz tests. Treat this as a proposed release target. For a real phone, use the [walking test](https://flint-aspen-square.netlify.app/walking-test.html), confirm WebGPU and tap **Save data**. Pair with [Android FrameTimeline](https://perfetto.dev/docs/data-sources/frametimeline) where available. Test both orientations after the device warms up.

## Reproducing the measurements

Use Node with Playwright, a WebGPU-capable Chrome and the [v37 build instructions](ASPEN_WEBGPU_V37.md). Run on a verified 60 Hz display. Use a new output directory for each capture. The Linux diagnostic run selected Vulkan using `FLINT_VULKAN=1` and a matching Chrome wrapper for the pass tests. Keep default browser GPU settings for the live control.

~~~sh
d=examples/aspen_square
build=build/aspen-gpu37
out=build/aspen-recheck
live=https://flint-aspen-square.netlify.app/
ON_SCREEN=1 TRACE=0 PROFILE_GPU=0 CONTROLS=0 node "$d/profile_present.cjs" "$out/live" "$live" desktop,touch,large,landscape 0,3,215,2
ON_SCREEN=1 EXPECT_BACKEND=webgpu node "$d/profile_pointers.cjs" "$out/live-gestures" "$live"
# Serve the packaged site on localhost port 8826 in a separate terminal.
# python3 -m http.server 8826 --bind 127.0.0.1 --directory build/aspen-gpu37/netlify/site
ON_SCREEN=1 FLINT_VULKAN=1 TRACE=1 PROFILE_GPU=0 CONTROLS=1 node "$d/profile_present.cjs" "$out/noRead" http://127.0.0.1:8826/ desktop,touch,large,landscape 0,3,215,2
node "$d/profile_gpu_stages.cjs" "$out/base" "$build/netlify/site"
PROBE_PATCH="$d/probes/shader.cjs" node "$d/profile_gpu_stages.cjs" "$out/shader" "$build/netlify/site" large,desktop,touch 0,3,215,2
PROBE_PATCH="$d/probes/resident.cjs" node "$d/profile_gpu_stages.cjs" "$out/resident" "$build/netlify/site"
PROBE_PATCH="$d/probes/shader.cjs" node "$d/profile_gpu_stages.cjs" "$out/shader2" "$build/netlify/site" landscape,large,desktop,touch 2,215,3,0
node "$d/profile_gpu_stages.cjs" "$out/base2" "$build/netlify/site" landscape,large,desktop,touch 2,215,3,0
node "$d/probe_parity.cjs" "$out/parity" "$build/AspenSquare.html" touch,large,desktop,landscape
python3 "$d/diagnose_pacing.py" "$out"/{live,noRead,base,shader,resident,base2,shader2}
~~~

The measurement archive includes the per-frame data, reduced Chromium events, display settings and diagnostic scripts. Run `python3 review.py` in its root to regenerate `overview.json`. Original Chromium traces remain in the local build directory. Both experiments are test-only substitutions. Production rendering and Netlify are unchanged.
