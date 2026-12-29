# Studio capture milestone · 20 December 2026

This is an opt-in deployment on a prepared Linux workstation. It connects the existing remote native Flint Studio, a local capture worker and a WebGL2 inspection view. It does not convert the two WebGPU architecture tours into native Studio scenes. Read the [park capture card](PARK_CAPTURE.md) before field use.

## Access and workflow

On the configured workstation the new launcher is `~/DroneTerrain/start-park`. The original `~/DroneTerrain/start` remains available. Both take the same single-session display lock. End one SSH session before starting the other. From a Mac with private network access, replace the example host and account path with the workstation values.

```sh
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:/home/ACCOUNT/DroneTerrain/park.sock ACCOUNT@WORKSTATION ./DroneTerrain/start-park
```

Wait for the ready message. Open [Studio](http://127.0.0.1:8765/) in Chrome. Use this precise loopback address and port for the bridge's origin check. The header opens [Nature Villa](http://127.0.0.1:8765/reference/villa) and [Aspen Square](http://127.0.0.1:8765/reference/aspen?fixed&day). Choose a Ready flight and **Explore terrain and contours**. Download products from its sidebar. For native editing, refresh Assets, click the GLB once, press F and scroll back. A default Studio scene includes its own example objects. Use a separate scene for proposals. Preserve any autosave from a previous session.

The private desktop uses a 1920 × 1080 X11 display with local Unix sockets and no public VNC listener. Processing and native rendering run on the workstation. Browser terrain inspection and architecture tours use the client GPU. Native Studio is a separate renderer from the Three.js inspection layer. The browser does not stream a 4K desktop. Ctrl+C ends the desktop and bridge. A submitted processing worker runs in a detached session. Reopen to monitor it. The on-demand launcher, desktop connection, native asset placement and local forwarding were tested on the workstation. No independent Mac login was available.

## Preservation and reuse

- Started from the existing audit, notably RECONSTRUCTION.md, FIELD_EVIDENCE.md, the branch comparison and issue inventory. Fetched and reviewed upstream before integration. The isolated worktree branches from `origin/tweak-panel` at `c860b78`, including all nine BIM commits above `8915859`. That keeps the other developer's browser authoring, grids, daylight, certification and integrity work intact. No claim of testing every BIM feature.
- The pre-change recovery set includes a verified seven-ref Git bundle and an archive of 566 changed, untracked and supporting paths with a hash or link manifest. A fresh no-checkout clone recovered `codex/v37-integration` at `8915859` and passed the connectivity check. Ignored datasets and large generated research outputs remain in place. This is a source and working-change recovery point, not a full workstation image.
- Re-created the missing platform checkout at the revision reported by the existing API, `6ca069f`. The API continued to respond. Existing processes with deleted working directories still require a coordinated handoff. No existing service was restarted or repointed. The new launch path bypasses that dependency.
- `bb81c17` adds a shared Mojo quality policy, native integration, tests and the English standard. `ab7d81b` adds reference replay and native capture probes. `5f2c50e` adapts the v37 Drone Studio `tools/drone/capture.py::keyframes` approach, ODX adapters, the workstation raster exporter and platform contour computation. `2ac486b` connects the remote workspace, leases, uploads, camera and terrain inspection using platform navigation and cartography. The platform's existing engines and experimental splat work remain available separately. No generated scene, private capture, cache, dependency bundle or credential belongs in the source change.

## Graphics results

### Native Studio

The previous `FlintStudioState.render_viewport_capture` independently clamped both axes to 2048. Reproduced on the pre-existing workstation binary using `render.capture_viewport` and the material orb preset. A request for 3840 × 2160 produced a square 2048 × 2048 PNG with the tree and building cropped. The new cinematic run returned 3840 × 2160 and retained the side framing. Matched 1920 × 1080 captures before and after scored grayscale SSIM 1.000000. The updated 4K output downsampled to 1080p with area filtering scored 0.990597 against updated 1080p. These are actual viewport outputs. No upscaling step was used. They do not measure real-time 4K performance.

`src/flint/render/capture_quality.mojo` and `src/flint/studio/studio_app.mojo` pass explicit import caps to the existing native model material and upload paths. Previously those Studio calls used the renderer default of 2048, discarding detail from eligible larger textures. Use `FLINT_STUDIO_QUALITY` before launch. The values are ceilings in pixels. Loader, source and memory limits still apply.

| Profile | Imported texture | Offline long edge |
|---|---:|---:|
| performance | 1024 | 1280 |
| balanced or unset in engine | 2048 | 2048 |
| high, remote launcher default | 4096 | 2560 |
| ultra | 4096 | 3200 |
| cinematic | 4096 | 3840 |

Interactive scale, existing shaders and temporal policy were left intact. `src/flint/render/render_world.mojo::try_enable_headless_vulkan` already configures VSM cascades, optional ray-query GI, shadows and reflections, SVGF and AgX for lazy Vulkan initialization. The smoke image and dimensions do not independently prove each effect ran. No new claims for path tracing, automotive clearcoat, water, refraction, vegetation or streaming.

### Historical scene replay

Nature Villa uses `examples/nature_villa/nature_villa_wasm.mojo`, the shipped WASM, `index.html` and `package_web.py` from the shared tree. The Street view reported 244,198 triangles, Atelier materials, day lighting, GTAO and alpha-cutout shadows. Aspen uses the v37 Villa research worktree's original `build/aspen-parallel37/AspenSquare.html`. Supporting files include `examples/aspen_square/app.js`, `render.js`, `materials.wgsl.gz`, `bake_lighting.cjs` and `build_walk.py`. The dedicated lighting, reflections, room detail, camera routes and material assets explain why a default Studio scene or a ground surface cannot establish visual parity. The public Aspen link returned HTTP 500 during inspection. The local package was used. Neither the research tree's Git tip alone nor the hosted site identifies these exact bytes.

| Original package | SHA-256 |
|---|---|
| Villa | `dc42f20c9596fd3a715b1b796a448876e504d7362ea988c6c84e000d82e8233b` |
| Aspen | `05bc001e78aaaefe7f437ee8d5ee9d2670de943c5f958516b560c081e891defb` |

The reference and the copy downloaded through the bridge used identical hashes, same camera, materials, fixed day conditions and original exposure. Only the pixel ceilings were lifted in offline test copies to permit full 4K canvases. The harness rejects a non-NVIDIA adapter, failed page, wrong canvas or wrong backend. Chrome 157.0.8103.78 on NVIDIA WebGPU produced the following results.

| Scene | Static SSIM | Laplacian variance, both runs | Replay animation p50 / p95 ms | JS heap MiB |
|---|---:|---:|---:|---:|
| Villa 1080p | 1.000000 | 2144.41 | 33.4 / 33.4 | 24.8 |
| Villa 2160p | 1.000000 | 1548.48 | 33.4 / 33.4 | 24.8 |
| Aspen 1080p | 1.000000 | 532.69 | 33.3 / 33.5 | 68.9 |
| Aspen 2160p | 1.000000 | 368.49 | 33.4 / 33.4 | 68.9 |

These scores establish repeatability of the same WebGPU implementation. Compare sharpness only within a matched scene and resolution. The camera test uses the Villa room 3 transition and Aspen shot zero translated 0.025 units per step for 30 steps. Both changed the frame. Villa transition timing can vary. Browser animation intervals include display pacing. JS heap excludes GPU and native memory. Manual inspection confirmed scene content and the corrected native framing. No matched native Villa/Aspen port, per-effect perceptual scoring, motion ghosting qualification, GPU-memory benchmark, 6K reference, Yokohama or Alder Pass regression result is included.

## Reconstruction evidence

Used the existing authorized 18-image Brighton Beach set. `segments_test.py` encoded two ten-second 1920 × 1080, 6 fps files with two overlapping views, separate SRTs and a 20 mm equivalent focal prior. These are repeated stills, not continuous real flight. Five files were replayed through the bridge. All original SHA-256 values matched after transfer.

- `prepare.py` reads MP4/MOV with OpenCV in the pinned ODX image. It decodes sequentially, examines about three samples/s, scores Laplacian sharpness, unclipped fraction and bidirectional Lucas–Kanade flow, compares small grayscale signatures with ten recent views, and selects high scoring observations. Candidate tracking resets at clip boundaries. JPEGs at quality 96 are derivatives. Source files mount read-only. Original photos are copied unchanged. SRT is clip-relative and GPX requires a start clock. The JSON preserves local timestamps, concatenated sequence time, absolute time when available, gap and fallback indicators.
- The undated fixture ordered DJI_9 before DJI_10. From 120 frames the selector retained 10 + 8 views, rejecting 40 duplicate candidates. Two other sampled candidates were superseded in scoring. GPS was present for 18/18. Fifteen views had weak feature retention under the 25% diagnostic threshold. This discontinuous fixture is unsuitable for inferring true motion quality. Separate dated copies verified all 18 selected timestamps and SRT associations, both continuous and with a deliberate three-second clock gap. A separate 3840 × 2160 MP4 made from four source photos plus one untouched still passed mixed input selection. It was not reconstructed again.
- ODX ran with four workers, medium point-cloud quality, DTM and DSM enabled and full 3D object meshing skipped. OpenSfM registered 18 cameras and 2,998 sparse points. Recorded stage times include 10.73 s for OpenSfM and 58.69 s for OpenMVS. The orthomosaic, DSM, DTM and georeferenced LAZ were exported. The textured terrain GLB has 37,885 vertices and 71,806 triangles. A first fixture with distorted aspect and missing focal prior gave implausible relief. Its outputs were preserved separately and excluded. The corrected geometry still has no independent accuracy validation.
- A projected EPSG:32615 ground raster (2,599 × 2,574) was sampled at 1,536 × 1,521 for 1,559 masked DTM isolines spaced 0.25 m. Elevations span approximately 152.73–166.39 m. Vertical datum is unverified. Coordinates in the GLB are east, up and negative north relative to the recorded origin. GeoJSON lines use geographic longitude/latitude and an estimated elevation property. Display intervals filter multiples of the base set. No contour generation for unknown scale. A small interval does not imply equivalent accuracy.
- The browser uses the textured GLB, with a maximum 321-sample ground grid long edge and a 4096 texture ceiling. It offers orthophoto, relief, slope, elevation, contours, mesh samples and projected camera centers. The cloud download contains the LAZ. Displayed point mode samples the mesh. Measurements give 3D chord length, plan area and endpoint height change. The profile samples the last segment at up to 97 points and preserves gaps in the CSV. No validated volumes or independent checkpoints. Camera centers and weak tracks help inspect coverage but cannot establish complete visibility.
- Ground follow raycasts against displayed triangles. It stops at missing ground and large steps. It is a camera constraint without full rigid-body gravity or obstacle collision. The aerial-only test showed holes and soft eye-level imagery. Tree trunks, under-canopy detail, vertical surfaces and buildings need additional observations. There is no aligned Gaussian appearance layer, native character collision integration or automatic design-variant manager in this milestone.

## Recovery, deployment and repeatability

`tools/studio_capture/display.sh` expects the existing workstation runtime at `~/.local/share/flint-remote` with its Xtigervnc, noVNC, aiohttp libraries and a local digest-pinned ODX image named by `odx-image`. The worker uses Docker without networking or pulls and a sibling `flint-platform-env` Python with rasterio, NumPy and scikit-image. No installation is implicit. The fixture used ODX digest `sha256:94b08d2dfa6a2970f816625b6867ebd6961f05f95de08d36f8e6e834dc497ec7`. The visual checks use Chrome, Playwright and OpenCV. Stage once in a clean worktree with an authorized portable Aspen and local Three.js r187 directory. The existing Farm link expects the original project preview.

```sh
bash tools/flint.sh build studio
bash tools/studio_capture/stage.sh "$ASPEN_HTML" "$THREE_DIR"
FLINT_STUDIO_QUALITY=cinematic python3 tools/studio_capture/native_probe.py build/flint-studio build/park/native-run
node tools/studio_capture/visual.cjs build/park/scenes build/park/frames
# While the tunnel is connected, save both packages in a separate folder.
mkdir -p build/park/served
for s in villa aspen; do
  curl -fsS "http://127.0.0.1:8765/reference/$s" -o "build/park/served/$s.html"
done
node tools/studio_capture/visual.cjs build/park/served build/park/replay
python3 tools/studio_capture/compare.py build/park/frames build/park/replay
python3 tools/studio_capture/test_capture.py
python3 tools/studio_capture/check_resume.py "$COMPLETED_FLIGHT_DIRECTORY"
CHECK_DESKTOP=1 node tools/studio_capture/review_test.cjs "$BRIGHTON_FLIGHT_ID" build/park
```

For disposable test flights only, mount the scripts read-only at `/scripts`, original DJI photos at `/input` and an empty output at `/out` in the pinned image. Set PYTHONPATH to /code. Run `python3 /scripts/segments_test.py /input /out`. Mount that generated fixture read-only at /source for `python3 /scripts/test_timing.py`. The host command `python3 tools/studio_capture/exercise.py "$SOCKET" "$FIXTURE_DIRECTORY"` creates a real job, cancels it and resubmits. Check its status in Studio. The browser acceptance script uses fixture-specific screen coordinates.

Verified 8 MiB chunk replay across a bridge restart, conflicting data rejection, incomplete-upload refusal, stale lease detection, cancellation, resubmission and recovery after the submitting process exited. A copied completed export resumed with byte-identical GLB and GeoJSON. Leases prevent concurrent new capture jobs. A failed phase can repeat work inside that phase. A live orphaned container, legacy processing outside these leases, loss of disk or user-session shutdown is outside the tested recovery envelope. The local store protects originals through the upload workflow. It is not archival write-once storage.

The profile unit test passed with Mojo warnings treated as errors. Native Studio built and saved a 1280 × 720 smoke frame. Chrome connected through the loopback forward, switched layers, displayed camera centers, downloaded a profile and entered and exited ground follow. A separate scratch native project placed the GLB and displayed terrain after zooming out. The full `bash tools/flint.sh gate` was started before commits. Its initial structural checks and several web suites passed. It was still running at reporting time. This is a draft for review. The real park dataset, sustained large transfers, actual 4K/6K drone codecs, GCP performance, geodetic accuracy and full engine regression suite remain unqualified.
