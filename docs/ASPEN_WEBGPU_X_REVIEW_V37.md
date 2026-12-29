# Aspen Square on WebGPU · X research and a controlled rendering experiment

20 December 2026 · Flint v37 · NVIDIA GB10 · Eight specialist reviews

[Implementation and measured results](ASPEN_WEBGPU_VISIBILITY_V37.md) cover the subsequent renderer changes, matched replays, image comparisons and physical-display walks.

**Keep the current renderer as the baseline.** The most useful next work is to capture a long pause with browser and operating-system timing together, split the expensive color pass into measurable parts, and test cheaper shading and tighter live reflections. The extra depth clear was a plausible bandwidth optimization. Our experiment found no consistent benefit on this GPU.

The review covered browser presentation, GPU visibility, mobile hardware, Mojo and instance uploads, reflection geometry, measurement quality, shader cost and an independent correctness review. We read original developer posts on X, checked the claims against specifications, papers and source code, and reanalyzed the [previous walking study](ASPEN_PARALLEL_VISIBILITY_V37.md). This note separates observations on Aspen from other developers’ results and proposed experiments.

## What the 18 long intervals tell us

The original 16 walks used a 59.95 Hz display, fixed rendering settings and four routes. We joined the raw animation ticks, frame IDs, CPU timings, upload counts and queue completions. A gap here means more than 25 ms between two sampled scene timestamps. It is possible for more than one display interval to pass during a single gap.

| Previous and revised runs | Previous | Revised |
|---|---:|---:|
| PC, both sizes | 27 / 1,554 | 8 / 1,575 |
| Emulated portrait and landscape | 9 / 1,564 | 10 / 1,552 |
| Gaps with no intermediate animation callback | 15 | 12 |
| Gaps with an intermediate queue denial | 21 | 5 |
| Gaps with a retry superseded before observation | 0 | 1 |
| Longest interval | 182.9 ms | 200.8 ms |

Two route pairs, the large entrance and the 1080p corridor, account for 13 of the 18 fewer gaps. Only one run per layout and route was available for each build. The runs had variable competing GPU load and slightly different camera paths. A repeatable 50% improvement has yet to be established.

- **The main thread finished the preceding tick within 6.9 ms for every revised gap.** Nine of those ticks uploaded zero instance bytes. None built a new render pipeline. Optimizing CPU selection alone cannot explain the longest pauses.
- **Queue completion callbacks arrived more than 25 ms after submission before 15 of 18 long intervals**, compared with 123 of 3,109 other intervals. The callback includes browser and JavaScript scheduling. Use [WebGPU queue completion](https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone) to recycle resources, and GPU timestamps to measure GPU work.
- **The 200.8 ms pause happened in emulated landscape in suite 215.** It followed a 33.3 ms interval. The two preceding submissions waited about 238 and 211 ms for their completion callbacks. The 200.8 ms interval contained no intermediate animation callback. It was recorded without a synchronized browser trace. Attribution to a particular driver, compositor or shader would be speculative.

### A separate clue from the traced walks

In a different 1080p suite 215 run, a 130.51 ms browser display-feedback gap overlapped a Chrome GPU-process swap lasting 132.27 ms with 5.44 ms of thread CPU time. In an explicit Wayland run at the larger size, a swap lasted 42.92 ms with 42.06 ms of thread CPU time. A scheduler trace can distinguish blocked time from time waiting to run. A CPU stack profile is more useful in the second case. Neither event is the 200.8 ms pause.

[Chromium documents estimated presentation times](https://chromium.googlesource.com/chromium/src/+/refs/heads/main/docs/life_of_a_frame.md) and distinguishes [hardware feedback flags](https://chromium.googlesource.com/chromium/src/+/HEAD/ui/gfx/presentation_feedback.h). Of 59 default and 56 explicit Wayland browser feedback gaps, 47 and 40 respectively bordered an interval shorter than 8.33 ms. Do not treat each event as an independently confirmed display miss. Keep the browser default pending stronger evidence.

## What we learned from X

| Original developer evidence | Implication for Flint |
|---|---|
| [Opi’s WebGPU inn](https://x.com/Opi/status/2129593382146293845) streams hierarchical geometry, uses a depth hierarchy and a visibility buffer, separates transparent meshes, and precomputes lighting. The [later SHIOKAZE comparison](https://x.com/Opi/status/2132403569613840556) reports a smaller download and faster first frame for a Wasm port. Both versions reached the same 60 FPS cap in that author’s test. | The scene is unusually close to Aspen’s subject. It has different lighting, glass and phone settings. Retain live reflections and treat download size, first frame, sustained GPU time and presentation cadence as separate outcomes. The author’s measurements were not independently reproduced. |
| [Sebastian Aaltonen’s alpha-clip test](https://x.com/SebAaltonen/status/2037151233102741977) and [specialization follow-up](https://x.com/SebAaltonen/status/2037546042145550481) found substantial savings from separating opaque work and cutouts in one 6K workload. [Arm’s hardware prepass description](https://developer.arm.com/community/arm-community-blogs/b/mobile-graphics-and-gaming-blog/posts/immortalis-g925-the-fragment-prepass) explains why results depend on GPU architecture. | Try a truly discard-free opaque variant on phones, and measure cutouts separately. Preserve the existing winner-ID test wherever equal-depth identity matters. A generic shader with a runtime flag may still carry discard costs. |
| [Aaltonen on two-phase culling](https://x.com/SebAaltonen/status/1402954450281578501), [Adrian Meredith’s WebGPU prototype](https://x.com/Adriaaaaaaaaanz/status/1950570854871372120) and [Cody Bennett’s WebGL experiment](https://x.com/CodyBennett/status/1730911419707842973) point to complementary directions. See [Niagara’s early and late shader](https://github.com/zeux/niagara/blob/master/src/shaders/drawcull.comp.glsl) and [Bennett’s source](https://github.com/CodyJasonBennett/gpu-culling). | First draw likely occluders, build a current depth hierarchy and recover newly visible geometry before shading. The prior frame can seed a prediction. It must never permanently hide a door, a newly loaded suite or a reflection. |
| [Martin Valigursky’s PlayCanvas CPU result](https://x.com/ValigurskyM/status/2104928791336489433) used 40,000 draw calls. The [persistent storage implementation](https://github.com/playcanvas/engine/pull/9614) excludes hardware instancing and indirect draws. [Babylon’s snapshot mode](https://x.com/babylonjs/status/1866905792768549011) replays bundles. | Aspen averages about 144 host draw calls at the larger size, with some expanding to multiple range draws. Test [typed dynamic offsets](https://github.com/playcanvas/engine/pull/9487) and [bundles for stable groups](https://developer.chrome.com/docs/modern-web-guidance/guides/performance/large-scene-rendering) separately. Rebuilding bundles for changing reflection ranges may add work. |
| [François’s Chrome announcement](https://x.com/quicksave2k/status/2026562073837129923) links to [transient attachments](https://developer.chrome.com/blog/new-in-webgpu-146). Later [validation rules](https://developer.chrome.com/blog/new-in-webgpu-149-150) limit their use. | A texture that must survive a pass split, a later sample or postprocessing cannot be treated as temporary. First test removing unnecessary pass boundaries. That is the experiment below. |

The [JCGT visibility-buffer paper](https://jcgt.org/published/0002/02/04/paper.pdf) stores triangle and instance identity to defer shading. [Aspen’s encoding](../examples/aspen_square/compile_gpu.mjs#L45) stores batch, record ordinal and material. It relies on a second rasterization for interpolants and texture gradients. A full compute shading rewrite would require additional identity and gradient reconstruction. Keep the existing raster path as the control.

## New experiment · remove the standalone depth clear

[Terrain rendering](../examples/aspen_square/terrain.js#L195) ends with a depth clear. [Flint’s WebGPU clear](../tools/flint_material_gpu.js#L409) immediately starts a pass. On the main visibility path, [beginVisibility](../examples/aspen_square/render.js#L253) ends it again before any intervening draw. This opens an otherwise empty render pass that preserves HDR color and writes fresh depth. The experiment attached the depth clear to the winner-ID pass instead. Probe faces, mirrors, fallback paths, scene settings, depth comparisons and shader code stayed fixed. No transient texture was introduced.

**A** was the unchanged local build. **B** was an in-memory patch. We ran A–B–B–A in separate Chrome 157 sessions, reversing route and layout order for the second pair. The profiler measured GPU time from the first pass start to the last pass end, including intervening gaps, with one queue drain per six steps. Each arm covered 6,336 frames. Camera position, yaw, triangle count and host draw counts matched at each paired step. Each cell below pools 1,584 frames. The right column counts lower B p95 values among four routes times two repeats.

| Render buffer | A GPU p95 | B GPU p95 | A → B frames over 16.67 ms | B faster |
|---|---:|---:|---:|---:|
| PC 1920 × 1080 | 10.83 ms | 11.31 ms | 0 → 0 | 2 / 8 |
| PC 2462 × 1385 | 14.72 ms | 14.65 ms | 4 → 3 | 3 / 8 |
| Emulated portrait 568 × 1229 | 4.48 ms | 4.67 ms | 0 → 0 | 1 / 8 |
| Emulated landscape 1229 × 568 | 5.39 ms | 6.10 ms | 0 → 0 | 2 / 8 |

**Keep A.** B improved 8 of 32 paired route p95 values. The 0.07 ms difference at the larger size is too small and inconsistent to recommend a universal change. In separate summer and winter comparisons, 12 of 220,147,648 pixels differed across 128 image pairs. The maximum channel difference was 5 / 255. The experiment used identical scene assets. It did not change the renderer in the workspace or on Netlify.

Studio was absent from the GPU process samples during this experiment. The desktop was running and the original display mode remained unchanged. The same renderer’s large-buffer p95 was 20.28 ms in the previously loaded replay and 14.72 ms in this lighter-load replay. That is a reason to control system contention. The two sessions do not isolate Studio’s effect, and offscreen GPU time alone cannot demonstrate a 60 Hz presentation lock. No physical phone was connected.

## Where the remaining work is

In the earlier loaded replay, 255 of 792 large-buffer frames exceeded the GPU budget. Suite 215 accounted for 89, the corridor 63, the entrance 56 and the courtyard 47. The slowest 40 averaged 21.91 ms. Main color accounted for 9.52 ms, live reflection shading 5.30 ms, postprocessing 2.72 ms, coverage 2.55 ms and between-pass gaps 1.26 ms. The profiler’s `opaque` label also includes the extra clear, glass, weather and residual draws.

A sensitivity calculation recomputed the percentile after scaling individual pass times **inside each recorded frame**. Removing 25% of the main-color cost alone gave 18.48 ms p95. Halving reflection shading alone gave 18.21 ms. Cutting main color, reflection and postprocessing by 25% each gave 16.64 ms, almost no headroom. These are hypothetical targets with zero added overhead. No such speedup was measured.

| Priority | Test | Correctness and decision rule |
|---|---|---|
| 1. Attribute the long pause | Capture Chrome frame tokens, Viz, renderer and GPU thread activity with [Perfetto scheduling events](https://perfetto.dev/docs/data-sources/cpu-scheduling) and [sampled stacks](https://perfetto.dev/docs/case-studies/scheduling-blockages). Repeat suite 215 turns with a minimal WebGPU canvas presenting the same size at the same cadence. | Separate time blocked, runnable and on CPU. Keep queue depth fixed. Compare under matched background load. A similar pause in the control redirects investigation toward the browser or OS. Do not widen the queue based on late callbacks alone. |
| 2. Split main-color cost | Instrument the existing pass boundaries and use diagnostic variants to isolate opaque winners, cutouts, glass, residuals and weather. Specialize only verified material families. Try early exits for [zero-weight local lights](../examples/aspen_square/scene.frag#L1051). | Keep coplanar winner identity, shadow comparisons and cutout ordering. Use [explicit level-zero comparison](https://www.w3.org/TR/WGSL/#texturesamplecomparelevel) where appropriate for single-level shadow maps before introducing divergent control flow. Validate HDR, alpha tags and final output. |
| 3. Tighten live reflection bounds | Extend [the existing upper-row crop](../examples/aspen_square/render.js#L140) to four sides for dry views and wall mirrors. Use the [projected receiver frustum approach](https://forums.unrealengine.com/t/improvements-for-planar-reflections/112726). Keep the viewport fixed. | Include every contributing receiver, normal displacement, smear, jitter and both trilinear footprints. Keep conservative full coverage when water, the spa, a near-plane crossing or an uncertain bound could expose missing samples. Test an independent validity mask through all mip levels. |
| 4. Optimize corridor postprocessing | This route’s large-buffer post p95 was 5.04 ms. Precompute [lens tap directions](../examples/aspen_square/post.frag#L148) once per phase. Skip a bounce texture read only when its weight is exactly zero. Avoid the four depth-neighbor reads beyond 39 m if the normal has no other consumer. | Keep all contributing samples and their order. Check stopped motion, every jitter phase, window edges and defocus boundaries. Reject a variant if register pressure or additional branching costs more than it saves. |
| 5. Test streamed IDs separately | Keep the source record resident and stream one 32-bit source ID per visible instance. Compare with the current 60-byte stream. The previous compute gather greatly reduced bytes but left GPU p95 essentially flat. | Use flat storage or explicit packing per [WGSL layout rules](https://www.w3.org/TR/WGSL/#alignment-and-size). Keep the visibility ordinal separate from the source ID. Account for `firstInstance` exactly once. Verify near/far lists, room evictions and upload-plus-fetch cost. |

### Measurement corrections

- In the paced sample the visibility worker supplied results for 1,528 of 1,539 eligible selections. In the six-step replay only 154 of 1,574 rebuilds used worker results. [The replay loop](../examples/aspen_square/profile_gpu_stages.cjs#L75) advances six poses without yielding to worker message events. The denominators differ slightly. Measure worker impact using instrumented paced walks with and without `?ahead=off`. Keep the batched test for graphics comparisons.
- [The current counter snapshots](../examples/aspen_square/profile_present.cjs#L113) begin before the marked window and end after the final drain. The earlier baseline recorded 29 queue denials in those counters and 27 in the timed ticks. Place the counts at the exact window boundaries. Keep one identifier per accepted frame and report superseded submissions separately.
- Repeat matched routes in randomized A/B and B/A blocks. Report route-level p95 and p99, the worst interruption, intervals above 25, 50 and 100 ms, and the actual display cadence. Keep fixed-pose comparisons separate from mouse and simultaneous touch tests. Use repeated long walks under both light and competing GPU load before making a stability claim.
- Run the same builds on real iOS and Android devices in both orientations through thermal stabilization. Record device, OS, browser, refresh, power state, rendering size and first versus last minute. Use [Safari Web Inspector](https://webkit.org/web-inspector/timelines-tab/) or [Android FrameTimeline](https://perfetto.dev/docs/data-sources/frametimeline) where the target layer is supported. Turn off [remote screencasting](https://developer.chrome.com/docs/devtools/remote-debugging#screencast) for final timing. Keep a clean run without developer tools.

### Reproducing the review

The accompanying research archive contains `research-x/findings.json`, the raw timestamp series, the in-memory variant, image differences, a GPU utilization log and the original application-tick data. Run `python3 research-x/analyze.py` after extraction to recompute the tables. To repeat the GPU experiment in this v37 checkout, use the existing `build/aspen-parallel37` portable and HTTP editions, make the original hardware WebGPU browser and Playwright available, then run the following commands from the repository root.

~~~sh
bash build/aspen-parallel37/research-x/ab.sh
bash build/aspen-parallel37/research-x/parity.sh
python3 build/aspen-parallel37/research-x/analyze.py
~~~
The scripts expect the existing scene and browser harness. Separate browser traces for attribution remain in the original QA folder.
