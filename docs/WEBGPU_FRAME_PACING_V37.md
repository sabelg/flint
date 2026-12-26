# WebGPU frame pacing for Flint v37

The material renderer uses a bounded queue, cached copy bindings and asynchronous shader specialization. A Mojo visibility helper builds independent draw ranges for secondary cameras. Aspen Square uses all three and moves the spatially constant focus meter to the full-screen triangle. The default fixed preset retains each view's resolution, material maps, lighting, current reflections, sampling counts and effects.

## Interactive frame submission

Call `gpu.beginFrame()` before reading camera input. A false result means the device was lost or all slots are occupied. Leave input pending, request the next animation callback and compute motion from the last submitted timestamp. Each true result must end in exactly one `gpu.finish()`. The host rotates through three uniform buffers by default. Use `?queue=2` to compare two. Completion callbacks recycle capacity asynchronously. No frame waits for a blocking readback. Offline renderers may use their own explicit drain boundaries and omit admission control.

Within a render pass the backend only rebinds changed viewport, scissor, pipeline, uniform offset, textures, index and vertex buffers. A new pass invalidates these bindings. A weak cache reuses copy and mip bind groups by source view, pipeline and filtering mode. The destination is an attachment and can vary independently. Inspect `stats.backpressure`, `peakInflight`, `copyHits` and `copyBinds` to distinguish queue pressure from resource creation.

When a slot is full, an interactive host can call `onFrameAvailable(deadline, callback)`. The deadline uses the same monotonic clock as `performance.now()`. Call `cancelRetry()` at the start of the next animation tick and check `beginFrame()` again inside the callback. The callback uses the queue's existing completion notification. Aspen allows four milliseconds from the scheduled frame timestamp and cancels requests that would render stale input. `recovered` counts callbacks accepted within the deadline. The screen may never display that submission. The presentation probe tracks retries that a new submission supersedes before the next observation.

## Parallel visibility and incremental uploads

`flint.render.frame_delivery.visibility_ahead` runs on native Mojo and via the `flint_visibility_ahead` Wasm export. The worker needs a module with exported memory and `__heap_base`. Its imports must be supplied by `flintVisibilityWorker`. Pass a dedicated transferable Float32 array of immutable records to `FlintVisibilityAhead`. Each record contains world XYZ, projection support radius and maximum viewing distance. Use a negative limit whenever an object may be exempt from distance culling. Reserve a byte of scratch per record in the main instance before constructing typed views.

Use a unit camera direction. For displacement at most T and direction change at most A in Euclidean norm, projection can increase by at most T + dA for an object initially at distance d. The cone threshold can decrease by at most T times the absolute cone coefficient. The vertical term uses absolute value to include reflection across the horizontal plane. Keep all additional margins in the record extent or global slack. The worker emits a run length for definite rejects, capped at 255. Zero means the exact filter still needs to inspect this record. A missed envelope, changed lens or unavailable worker returns false. Do the full current-camera test in those cases. Disable the worker for views with different exemptions and close it before changing source bounds.

Aspen uses the same ordered near and far lists for its precise Mojo filter, occlusion and rendering. `?ahead=off` isolates the synchronous Mojo path. Use `?filter=js` to force the reference loop and `?validateFilter` to compare every ordered ID in both paths during testing. Room streaming updates only the final six source floats. Call `invalidateOffsets(batch, offsets)` with the changed record offsets in floats. This invalidates matching entries in both retained streams, including dormant entries outside the current prefix. The uploader keeps the three largest clean gaps under a budget of four writes per draw.

## Material variants and post-processing

Call `specializeFragment(program, booleanUniformNames, optionalIntegerVariable)` in the offline material compiler after conversion. It emits WGSL override constants with a dynamic default. Supply an integer `gpu.materialId` only when every instance in the current draw has that exact material. Set it to −1 for mixed or mutable streams. The integer option expects a single translated integer assignment. The compiler checks the expected shader structure before writing the cache.

The renderer uses the ordinary program while compiling a new pipeline asynchronously. Each render state admits up to 64 exact variants. Call `await gpu.warmVariants()` after the initial render before dismissing a load screen. This waits for variants already requested. New material or season combinations can appear later. Check `stats.variantFailures` before drawing performance conclusions. The `?specialize=off` comparison retains the original runtime uniform loads.

Use `liftFrameValue` for a frame-wide expression with a single value at every vertex. Explicit texture levels are required when sampling in a vertex shader. Set the program texture's `vertex` flag and keep the original sampler, format and projection convention. Only the camera focus meter meets this condition in Aspen's depth-of-field calculation. Each fragment still computes local lens radius, occlusion, reflection depth refinement, bloom and exposure with its own inputs.

## Secondary cameras

`flint.render.frame_delivery.view_ranges` tests a contiguous record stream against up to six inward world-space planes with normalized normals. The first six floats of each record are its world center and scale. Supply a unit-space mesh radius that bounds all vertices and world-space padding that bounds deformation. Oversized spheres cost work. Undersized bounds can remove visible geometry.

On WebAssembly, export `flint_view_ranges` alongside `flint_pack_instances`. After uploading a primary draw, call `FlintInstanceStream.setView` with the secondary basis, lens slopes, receiver crop, clipping plane and jitter allowance. Then call `viewRanges` for each packed batch. The shared span array is scratch space and remains valid until the next pack or secondary view. `drawInstanceRanges` submits the retained spans with the original first-instance offsets. Merging small gaps and limiting runs only adds candidates. The original depth and surface clipping tests still apply. Aspen uses the same spans for the reflection mask and color pass. Use `?reflectionCull=off` to bypass this optimization.

The optional `flint_motion_ranges` export adds an origin and turn allowance while preserving the original Wasm ABI. Use `retainedView` in place of `viewRanges` to reuse conservative spans while their packed input remains unchanged. The extra padding is a translation allowance plus each center's L1 distance from the old origin times a per-component normal allowance. Check plane offsets at the old origin and the normal changes against those bounds. The cache compares against the original planes on every hit so small changes cannot accumulate unnoticed. Repacking or replacing the scratch ranges invalidates it. The reflected view is still shaded with the current camera.

## Verification

~~~sh
d=examples/aspen_square
build=build/aspen-parallel37
mojo build -I src -I tests -O3 --fp-mode contract=off --Werror tests/test_flint_v5_frame_delivery.mojo -o "$build/test-native"
"$build/test-native"
node tests/js/test_frame_delivery.cjs "$build/walk.wasm"
node tests/js/test_material_pacing.cjs
~~~

See [Aspen's build instructions](ASPEN_WEBGPU_V37.md) for the shader compiler, scene packaging and release checks. Compare the same rendered output size, lighting and camera path, and keep interactive, traced and batched GPU runs separate. `profile_present.cjs` records queue and cache counters. `profile_pointers.cjs` accepts `POINTER_PROFILES=desktop,touch,large,landscape`. `probe_parity.cjs` accepts the released portable HTML plus `CANDIDATE` pointing to a second portable build and the final argument `candidate`. For the shipped walking test, tap **Save data** to download per-route callback intervals and queue pressure.
