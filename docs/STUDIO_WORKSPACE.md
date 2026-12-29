# Flint Studio workspace qualification · 20 December 2026

## Decision and access

The browser now opens the editable Nature Villa scene in a DOM workspace. WebGL2 renders the editable project locally using the existing platform Three.js stack. The original interactive WebGPU Villa and Aspen tours and WebGL2 Yokohama renderer are also available in Studio. Native Studio still provides the full Vulkan editor. Its desktop starts only on a native request. Reconstruction, frame selection and geospatial processing remain on the workstation.

For the prepared workstation, replace ACCOUNT and WORKSTATION with the SSH account and private address. Run this on the client and leave it open.

```sh
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:8766:/home/ACCOUNT/DroneTerrain/studio.sock ACCOUNT@WORKSTATION ./DroneTerrain/start-studio
```

Open [Studio](http://127.0.0.1:8766/) in Chrome. The exact numeric host and port are checked by the bridge. The new location can coexist with the previous web session. [Native Studio](http://127.0.0.1:8766/native) shares an exclusive desktop lock with the former launcher. Save any old native work and close that SSH session before using Native. Keep the new tunnel open. Closing its terminal stops this session and its optional display. The old launcher, socket, assets and native scene remain available separately.

The deployed shell entry selects the previously qualified native executable and runs `tools/studio_capture/workspace.sh`. No old service or active upload was stopped. Local loopback forwarding verified the new root, native page, model WASM, flight list, terrain review and all three historical reference routes. Client tests used Chrome on the workstation, including simulated device scales. No physical Mac, macOS shortcuts, trackpad or off-site network was available to test.

## Diagnosis and correction

| Layer | Finding | Change |
|---|---|---|
| Desktop | The original script created a fixed 1920 × 1080, depth 24 TigerVNC screen. X11 started a centered native window in windowed mode. No window manager tracked remote resizes. | The optional desktop has its own private display and Unix RFB socket. The session helper fits both X screen and Studio window, including the origin, and sets Xft DPI. It uses the existing Studio content scale path. |
| Transport | RFB 3.8 over a WebSocket relayed to a Unix socket. Server logs show Tight and Tight JPEG rectangles. There is no desktop video encoder. Bundled noVNC requested quality 6 and compression 2. | Quality 9 by default, optional 7 and 5, compression 2. Server update cap 30/s. After a nonblank first frame and inactivity, the client restricts the continuous update rectangle, briefly refreshes every five seconds and restores the full rectangle on input. Use Continuous for animation. High detail can still use substantial bandwidth. |
| Browser | HTML controls rendered at client density. noVNC autoscaled the framebuffer into the remaining area without accounting for device scale. At 1440 × 900 with DPR 2, 1920 × 1080 became 1115 × 627 CSS pixels. At 1280 × 800 DPR 1 the desktop occupied 955 × 537. | The dedicated desktop has no capture sidebar. A debounced ResizeObserver computes the requested physical dimensions. Fullscreen, monitor changes and a 1× override are supported. Limits are 1024 × 640 minimum and 3840 × 2160 maximum. Fractional scales and constrained windows can still interpolate. |
| Input | Computed canvas cursor was none. Original noVNC maps client bounds to scaled display coordinates, forwards keyboard events and accumulates small wheel deltas into discrete RFB steps. | Visible local CSS cursor, noVNC fallback cursor, focus on click, release on blur, Escape and pointer cancellation. The browser editor raycasts from current canvas bounds and uses local OrbitControls and TransformControls. First person uses drag-look and Escape without pointer locking. |

An early resize test had a correct framebuffer size but the native window retained a positive X/Y offset. Inspection of actual screenshots and X11 window coordinates caught the cropping. The final window moves to 0,0. A second cold-start test showed a blank frame when idling immediately after the handshake. Idle suppression now waits for visible pixels. The browser-native editor sends no remote desktop updates.

## Editing and project data

- The scene tree, inspector and asset shelf collapse and resize. The top bar switches between eight task-oriented layouts on the same scene. Animation provides camera keys and playback. Rendering provides actual WebGL buffer sizes for 1080p, 4K and custom PNGs up to 16 MP. These are viewport stills with the selected camera. They do not constitute offline path tracing.
- Select by clicking the scene or tree. Shift adds to a selection. W, E and R choose move, rotate and scale. World/local changes the transform gizmo. Numeric fields are local. Snap uses 0.25 units, 15 degrees and 0.1 scale. F frames the selection and Shift F frames the scene. Context actions, drag reparenting, visibility, duplication and object edit history are supported. Camera presets include top, front, side and isometric. Tab from the viewport toggles focus. Escape leaves fly mode. The hierarchy filters long lists and limits visible unselected rows to 500.
- Save version creates an exclusive JSON document under the project designs directory. Versions record the source key, node edits, hierarchy, duplicates, camera, camera keys, exposure, lighting and shadow settings. Reload via Versions. The immutable source assets must remain available with consistent node order. This is a versioned edit layer over the source, not a native .flscn serializer. Save before opening another project. Browser edit history is session-local and covers object operations. It does not cover every camera or viewport setting.
- GLB exports visible geometry. To Assets also writes a new self-contained GLB under the native project's Assets directory, with a 256 MiB handoff limit. The scratch-project test published the van and saw it in the native Assets panel. **A native placement limitation remains.** The existing `src/flint/studio/studio_app.mojo::activate_asset_entry` takes `mesh_entries[0]` and `material_ids[0]`. The exported test GLB had ten meshes. Native placement showed only one part. Use the browser version for complete multi-part editing. The original and full GLB are retained. The interface warns about this limitation.
- The browser has its own WebGL2 scene graph. It is not a second native physics or reconstruction engine. Browser edits and native editing are not synchronously replicated. Current quality profiles cap pixel ratios at 1, 1.25, 2 and 3, shadow maps at 512, 1024, 2048 and 4096, and texture anisotropy at 2, 4, 8 and 16. The interactive view is also capped at nine megapixels. Original source textures are preserved.

## Visual source integration

| Project | Reused evidence and implementation | Boundaries |
|---|---|---|
| Nature Villa | `examples/nature_villa/nature_villa.wasm`, `tools/sketch_wasm_math.js`, original street camera, 13 material batches, positions, UVs, normals, vertex lighting, generated material maps, leaf cutouts and secondary lightmap UVs. | Editable by material batch. The original tour retains its own WebGPU pipeline, GTAO, light response and camera paths. Browser PBR is visibly different. |
| Aspen Square | Actual v37 research `build/aspen-recon/layout.glb` with 4,750 scene nodes, plus the original `build/aspen-parallel37/AspenSquare.html` running in an embedded interactive view. | The editable layout exposes geometry. The richly shaded original uses its specialized renderer and assets. Edits do not propagate into the tour. |
| Alder Pass | Restored the authored GLB and HDR lighting, historical overlook camera and `native-landscape.js` from platform revision 6ca069f. The adapter converts authored vertex tints and restores emission and distance haze. | The first generic framing showed the sky sphere. The recovered opening pose shows the mountain landscape. |
| Yokohama | 147 SHA-256-checked files from local PLATEAU results, including 97 editable geometry chunks. Adapted Flint gallery 54601db through the platform's original WebGL2 waterfront renderer for atmospheric lighting, animated water and reflection passes. | The editable chunk view omits the dedicated tour effects. Attribution is MLIT Project PLATEAU 2024 Yokohama City (14100) LOD3, CC BY 4.0, and Poly Haven CC0. |
| Car Concept, White Room, building survey and postal van | Local platform GLBs, the existing Three.js HDR environment loader, platform camera values, directional contact-shadow receiver and `examples/sketches/pocket_post/assets/postal-van.glb`. The White Room is by Jay-Artist, CC BY 3.0, via the Tungsten conversion. Car Concept retains its embedded Khronos notices. | Staged private assets are excluded from Git. The studio lighting rig is display-only. Shader hooks and lights need separate validation in other GLB consumers. |

Source-backed project thumbnails are navigation aids. Every tested project loaded interactive geometry. The original tours rendered and responded to camera changes. No numerical parity with those tours is claimed for the editable renderer. The native engineering scene is still available through Native.

## Reality Capture and terrain

Capture uses the existing flight service and the same workstation job roots. The panel exposes resumable transfer bytes, missing media, input sufficiency, stage, job state, log, cancellation, resubmission and ready products. Stage labels use actual ODX markers when present. Logs can advance between polls. Import accepts photos, videos, matching telemetry, camera metadata and optional control observations. Selection is part of Analyze and reconstruct. Refinement currently consists of inspecting quality, correcting source sets in a new flight and editing derived geometry. It is not a manual tie-point editor.

An existing 1,581,040,769-byte MP4 initially existed only as a growing partial file. Build was correctly unavailable while the file was incomplete. The original bridge showed little explanation and did not refresh a pending transfer on a different session unless processing was active. The revised client polls during idle, reports pending bytes and verifies that usable source media exists. The real transfer finished on the prior session. The new workspace showed one file, Ready to reconstruct and an enabled action. No processing was initiated for that file. Readiness indicates upload completeness and format eligibility, not decoder or reconstruction success.

Completed models appear in the shelf and can be opened with Edit a copy. Ground review retains estimated DTM contours, registered cameras, elevation, slope, profiles, raycast ground follow and exports. DSM, LAZ and orthophotos remain distinct downloadable products. A DTM has gaps and can suppress vegetation and structures. First-person collision is limited to displayed surfaces. No survey validation, complete obstacle physics, new hybrid Gaussian alignment or additional field reconstruction is claimed. See [the earlier reconstruction results](STUDIO_CAPTURE_MILESTONE.md) and [field card](PARK_CAPTURE.md).

## Measurements and acceptance

Workstation Chrome used NVIDIA GB10 via ANGLE OpenGL for WebGL2 and the original WebGPU backends for the architecture tours. The earlier desktop remained active during these tests. Local browser simulation cannot measure macOS compositor behavior or the user's physical network.

| Test | Observed result |
|---|---|
| 1440 × 900 DPR 2 | Native 2880 × 1716 in 1440 × 858 CSS pixels. Fullscreen 2880 × 1800. After resizing to 1360 × 890, native 2720 × 1696. Computed cursor default. |
| 1280 × 800 DPR 1 | Native 1280 × 758 and 1280 × 800 fullscreen. Both prior and revised screenshots use the same browser viewport and device scale. |
| Web editing | Center click selected Brick at 1440 × 900 DPR 1 and 2 and 1280 × 800 DPR 1. Corresponding editor buffers were 972 × 644, 1944 × 1288 and 812 × 544. |
| Input | Four local remote-desktop click-to-changed-pixel observations were 148.5, 74.6, 58.9 and 78.8 ms. Median 76.7 ms. This includes the browser polling frame. Mouse, wheel, text entry, context actions, range input, pan/orbit and Escape were exercised. Physical Mac trackpad gestures were not verified. |
| Versions and output | Duplicate, multi-select, numeric edits, undo/redo, reload, gizmo drag, panel collapse and resize, focus, perspective and orthographic controls, fly and Escape, 3840 × 2160 PNG dimensions and GLB header passed. A real gizmo drag changed X from 0 to 5.667. |
| Transport | 1.8-second idle samples before the change were 4.71 MB/s at DPR 2 and 4.75 MB/s at DPR 1. Final short samples were 0 and 1.05 MB/s respectively. Quiet intervals vary with periodic refresh. A native motion sample reached 9.67 MB/s. These are WebSocket payloads before SSH overhead. Fine detail can be bandwidth-heavy. |
| Upload and recovery | A separate test MP4 reached Ready to reconstruct. Partial upload restart, conflicting data, incomplete-build rejection, stale lease and detached checkpoint recovery passed. The copied export matched the existing geometry and contour files byte for byte. |
| Regressions | The original full gate ended with signal status 143 before completion. A second gate started on the workspace branch. Structural, import, signature and orphan checks passed. The full gate was still running when this report was prepared. No complete release pass is implied. |

Web motion measurements used a 1440 × 900 browser at DPR 2, High, warm models, a repeated 3.8-second pointer sweep and instrumented WebGL default-framebuffer clears. These are draw submission rates, not separately measured display presentation FPS. JavaScript heap excludes native and GPU allocations.

| Scene | Draws/s | Frame interval p50 / p95 | JS heap |
|---|---:|---:|---:|
| Nature Villa | 30.0 | 33.5 / 35.7 ms | 29.7 MiB |
| Car Concept | 26.5 | 35.4 / 67.6 ms | 66.1 MiB |
| Alder Pass | 28.4 | 34.1 / 62.9 ms | 197.3 MiB |

Device-wide utilization was 52–78%, median 70%. GB10 reported dedicated memory usage as unavailable. Other active GPU workloads prevent attribution to this editor alone. Browser motion used 0–210 response-body bytes per sampled interval after loading, from job polling. No continuous remote desktop transport is required for this path. Neither a stable 30 FPS across all projects nor 60 FPS has been established.

## Reproduction and collaboration

The dedicated branch builds on PR 5 at fd65bfe. Reviewed the five open pull requests and refreshed upstream. The shared base stayed c860b78. The older platform provided the lighting and navigation context, calibrated opening views, Alder correction and original waterfront renderer. No broad branch merge was performed. The pre-change recovery includes a verified source bundle, a fresh connectivity-checked clone, compared launcher and a new archive of the 15 changed Aspen Golf paths supplementing the earlier research archive. Existing ignored datasets remain in place.

The runtime expects the earlier [capture prerequisites](STUDIO_CAPTURE_MILESTONE.md), plus xrandr, xwininfo, xrdb and the system X11 client for the external virtual desktop helper. No engine dependency was added. Use the existing Three.js r187 staging script. An authorized deployment also supplies `build/park/library` with car, alder, aspen, room, city and van GLBs, workshop, river and day HDRs and preview JPEGs. `build/park/yokohama` contains the PLATEAU chunks, textures, manifest and original platform plateau.js with English UI strings and the local navigation import. Browser routes expose an explicit resource list. Raw deployments, recordings and personal data stay outside Git.

Run `python3 tools/studio_capture/test_capture.py` in the prepared environment. The browser test `node tools/studio_capture/workspace_test.cjs OUTPUT_DIRECTORY` expects a test bridge forwarded on 127.0.0.1 port 8765, Chrome and Playwright. Use an isolated project because this test saves versions. Private operation defaults to 8766. The evidence package contains the paired screenshots, live browser recording and measurement logs. The recording uses timestamped Chrome screencast frames and a 30 fps playback container. Its frame rate does not measure renderer throughput.
