# Aspen Golf Club and Truscott Place · frame drops

**The GB10 has rendering headroom. The tour still misses frames.** Chrome can report a display event even when the compositor discarded the update. Count successful swaps separately from animation callbacks and WebGPU completions. The earlier mobile comparison measured long feedback intervals. It did not establish a regression on phone hardware.

## Walking and looking

Headed Chrome 157.0.8103.78 ran on Linux ARM64 with NVIDIA GB10 and Wayland at 2560 × 1440, 59.95 Hz. All three layouts used the same PC. The reference for the live build was the SHA-256 manifest of the 30 deployed files. The runs used the local copy to remove network variation. Resolution caps, shading, fog, vegetation, shadows, reflections, glow and grading stayed fixed. A changing solid clear was a separate diagnostic control. No scene or site files changed.

| Layout and render buffer | Callback p95 | Callback gaps >25 ms | Walk + turn discards | Turn in place discards | Total discarded swaps | GPU p95 / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PC 2004 × 1127 | 19.6 ms | 1 / 532 | 0 | 3 | 3 / 529 | 4.26 / 7.47 ms |
| Portrait 687 × 1486 | 22.7 ms | 4 / 548 | 10 | 3 | 13 / 548 | 1.90 / 4.65 ms |
| Landscape 1486 × 687 | 18.4 ms | 1 / 539 | 0 | 0 | 0 / 539 | 2.49 / 4.92 ms |

The input run used actual browser event handlers driven by mouse and W, or a joystick contact and a second contact on the canvas. It covered the 18th pond and Truscott Place. The camera continued turning after the movement control was released. The motion split uses draw start relative to the release marker and has about one frame of uncertainty. All 16 discarded swaps in this run occurred at the pond. Chrome and Wayland agreed on every matched outcome. The PC denominator excludes one display swap with no matched page submission. An animation gap can happen before the application has a frame to present.

GPU timestamps came from a separate replay with 150 submissions per route and layout. It also covered Red Mountain Grill, Home 001, the seventh tee and the west galleries. All 2,700 spans from the first active pass through grading were under 16.67 ms. The main pass averaged 1.94, 0.70 and 1.04 ms respectively. GPU timestamps exclude browser composition, display queues and scanout. Timing samples follow actual submissions, including retries, and use one readback per route.

## Separating the causes

- **Application work.** The six-route replay logged 3,780 animation ticks. Only two callback ends were more than 16.67 ms after the frame timestamp. The pacer deferred 11 ticks, recovered nine and expired two. CPU p95 for the callback was 1.5 ms PC, 0.5 portrait and 1.5 landscape. These numbers do not include GPU execution.
- **Scene and presentation.** Chrome classified 68 of 3,721 page swaps with known outcomes as dropped. On just the three routes shared with the clear control, it classified 45 / 1,864 with the scene and 2 / 1,862 with the clear. The control kept the viewport, camera loop and HUD. The extra work matters even when GPU execution fits the budget. Separate runs cannot identify one pass as the cause.
- **WebGPU queue.** The live build keeps two submissions outstanding at most. A comparison bypassed completion promises and admission while retaining batching and camera sampling. PC discards went from 13 to 1 in one run, then 2 to 10 in another. Removing the limit has no consistent advantage. Three-route comparisons with complete OS feedback counted 0 / 576 live versus 1 / 575 reference in portrait and 0 / 575 versus 1 / 576 in landscape. The latter used a confirmed fullscreen browser window. Earlier portrait rounds varied dramatically in both directions. These small, noisy comparisons give no evidence of a reliable mobile win or loss.
- **Browser queue.** Limiting pending swaps in a separate Chrome process reduced p95 time from sending a swap to creating its Wayland frame callback from 33.1 to 15.4 ms on PC, 35.6 to 18.9 ms in portrait and 29.2 to 15.5 ms in landscape. Discards changed from 3 to 3, 13 to 2 and 0 to 4. This diagnostic browser flag is outside the tour's control. Callback creation precedes presentation.
- **Fullscreen.** At the same 2004 × 1127 buffer, Chrome reported 3 / 747 discards windowed and 1 / 753 using the document fullscreen API. Both still used compositing. Gesture paths varied and this difference is small. A separate fullscreen browser window did receive zero-copy feedback on 479 / 575 live landscape swaps. Document fullscreen does not guarantee zero-copy. The emulated mobile browser denied the document fullscreen request. The incomplete mobile pair is excluded.
- **Input.** Sampling raw pointer events alongside standard pointer movement at render admission yielded a newer event on just 10 / 957 paired touch observations. Synthetic events include automation overhead. Their age cannot estimate physical touch-to-photon latency.

### Repeated touch experiment

The tour registers pointer handlers plus blocking legacy touch listeners on the canvas and joystick. The isolated pointer variant removed just those eight legacy listeners. Both arms streamed two-contact gestures at a target 60 commands per second, then released the stick and turned. Each pair ran in both orders at the pond and Truscott Place. Both arms used the same shader and resolution settings.

| Run with complete Wayland coverage | Standard discards | Pointer-only discards | Standard → pointer-only expired ticks |
| --- | ---: | ---: | ---: |
| Portrait, first | 56 / 890 | 12 / 879 | 1 → 2 |
| Portrait, repeat | 4 / 897 | 41 / 873 | 0 → 7 |
| Landscape, repeat | 28 / 856 | 6 / 883 | 26 → 0 |

The landscape arm improved in both orders of the repeat. The first landscape trial lacked feedback. The portrait result reversed on repeat, with all 41 pointer-only discards in the second order. A universal switch would be premature. The two contact streams and event rates in this experiment differ from the first walking test, which awaited each input acknowledgement.

## What to change next

1. Keep the two-frame limit and full visual quality. Use an output mode of at least 60 Hz. The original 4K mode is limited to 30 Hz and was restored after testing. Keep an explicit fullscreen option on supported devices.
2. Test a pointer-only path on hardware with pointer capture and CSS touch-action support. Preserve separate contacts, tap handling, cancellation, orientation changes and a compatibility fallback. Gate it on repeated tests in both orientations.
3. Separate compositor delay from rendering. Test an equivalent HUD implementation that limits blur work to the controls and keeps static layers reusable. Compare exact pixels at fixed camera poses and require fewer confirmed discards. Do not remove blur or lower scene resolution. Measure the HUD alone before committing to a rewrite.
4. Collect the [live timing export](https://flint-aspen-golf.netlify.app/?diagnostics=1) on actual phones after warm-up and after sustained use. Save each orientation separately. Correlate callback delay, queue completion, deferred ticks and expiry with native display traces. The browser export alone cannot certify presentation. For a lock require repeated sustained walks and stationary turns with no multi-refresh gaps, expired ticks or discarded scene swaps, plus matched visual output.

## Measurement and reproduction

[Chrome's display code](https://raw.githubusercontent.com/chromium/chromium/main/components/viz/service/display/display.cc) records feedback timestamps. [Chrome's frame reporter](https://raw.githubusercontent.com/chromium/chromium/main/cc/metrics/compositor_frame_reporter.cc) distinguishes drops and partial updates. The analyzer joins the page renderer's surface frames to display IDs and backend frame IDs, then checks [Wayland discard events](https://raw.githubusercontent.com/chromium/chromium/main/ui/ozone/platform/wayland/host/wayland_frame_manager.cc) and [presentation flags](https://raw.githubusercontent.com/chromium/chromium/main/ui/gfx/presentation_feedback.h). It excludes unrelated surfaces, deduplicates reporters and flags missing feedback. The original six-route trace recorded Chrome outcomes only. Some later sessions lost Wayland feedback entirely during landscape runs. Those blocks remain in the archive and are excluded from OS comparisons. This was a shared workstation with concurrent builds and substantial memory pressure. Results describe this session.

Use the v37 worktree, headed Chrome, Playwright on NODE_PATH and an active 60 Hz display. Serve the release locally. Start each browser series separately. The optional probes only affect the profiler.

```bash
export URL=http://127.0.0.1:8897/ OUT="$PWD/build/golf/drop-study" ONSCREEN=1
p=examples/aspen_golf/profile_pacing.cjs
c=examples/aspen_golf/profile_controls.cjs
TRACE=1 FRAMES=210 TAG=full node "$p"
TRACE=1 CLEAR=1 FRAMES=210 IDS=0-0,0-9,1-7 TAG=clear node "$p"
WARM=100 GPU=1 FRAMES=150 TAG=cost node "$p"
TAG=regular node "$c"
DOUBLE_BUFFER=1 LAYOUTS=landscape,portrait,pc IDS=0-9,0-0 TAG=limited node "$c"
TRACE=1 CROSSOVER=1 ROUNDS=2 FRAMES=96 WARM=65 LAYOUTS=portrait,landscape IDS=0-0,0-9,1-7 TAG=mobile node "$p"
TRACE=1 CROSSOVER=1 ROUNDS=2 FRAMES=96 WARM=80 FULL_WINDOW=1 LAYOUTS=landscape IDS=0-0,0-9,1-7 TAG=wide node "$p"
PAIRED_TOUCH=1 MOTION_MS=1800 LAYOUTS=portrait,landscape TAG=touch node "$c"
for layout in landscape portrait; do
  PAIRED_TOUCH=1 MOTION_MS=1800 LAYOUTS=$layout TAG=confirm-$layout node "$c"
done
for layout in portrait landscape pc; do
  RAW_PROBE=1 FULL_WINDOW=1 MOTION_MS=2000 LAYOUTS=$layout TAG=raw-$layout node "$c"
done
PAIRED_SCREEN=1 MOTION_MS=1550 LAYOUTS=pc TAG=screen-pc node "$c"
python3 examples/aspen_golf/analyze_feedback.py "$OUT" full clear cost regular limited mobile wide touch screen-pc confirm-landscape confirm-portrait raw-pc raw-portrait raw-landscape
```
