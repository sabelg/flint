# Where Dawn Lands

The full cut runs for 1,039 frames at 24 fps. Use the following commands from the Flint root with the repository's Pixi environment installed. The MP4 packaging step uses FFmpeg on PATH or the executable named by FFMPEG. Without the optional audio file the output is silent.

```sh
bash examples/films/where_dawn_lands/render.sh rig
bash examples/films/where_dawn_lands/render.sh orbit
bash examples/films/where_dawn_lands/render.sh film /path/to/reference.mp4
```

The default destination is `build/dawn/rebuild`. Set OUT or JOBS to change the directory or number of simultaneous rendering processes. Allow about 12 GB for the full-resolution PNG sequence. The renderer accepts a half-open frame interval and a width divisible by 16. For example, after building the film, render the casting shot with

```sh
build/dawn/rebuild/render build/dawn/rebuild/traveler.glb 183 231 1920 build/dawn/rebuild film
```

## Third cut

The movie and turntable use the exported GLB animation. The six closed mesh primitives share a 90-joint hierarchy in metres, +X forward and +Y up. The face includes sculpted eye sockets, cheek relief and weighted lids, brows, jaw, gaze, cheeks and mouth corners. The head mesh carries sampled vertex colors. The movie also shades the moving surface with two expression maps. The GLB contains neither the maps' time-varying changes nor the scene.

- `skeleton.mojo` bakes motion in source frame order. Three articulated cloak chains use inertia, distance constraints, gravity, wind, torso exclusion and a ground plane. Spring controls drive the hood, mantle edges and six groups of fine hair. The collision proxies are approximate. Rapid poses can still cause cloth overlap.
- `tailor.mojo` and `bake_rig.mojo` build and check mesh topology, assembly, animation bounds, every skin influence and all 1,039 poses. The skeleton has 1,040 keys including the final timestamp.
- `landscape.mojo` builds a shared-vertex hill mesh, rock clusters, foreground flower cups and wind-driven clouds. The cloud pass integrates approximate optical thickness through ellipsoids. The film uses no captured background plates. The older 16-second study in `main.mojo` remains separate.
- `performance.mojo` builds the light-space depth map and shades the skin with a warm transmission approximation. `gouache.mojo` applies edge-following strokes. `shots.mojo` projects the paint sphere out of finger contacts and integrates connected droplets with drag, gravity and ground impacts. This is a particle approximation of paint.
- The cameras, body staging, guardian movement and hidden geometry were authored by eye. The motion tracks are partial observations of a stylized film. In particular the fingers are animated from hand targets and authored curls, and facial controls are joint deformations rather than a full anatomical muscle simulation.

## Refit from reference frames

The source archive includes the measured motion, shape and fitted calibration used for the third cut. No external ML packages are required for normal rendering. The optional analysis archive contains the standalone CharBaby adapter, observations and nine source captures. Use its `frames` directory for the following command.

```sh
bash examples/films/where_dawn_lands/render.sh fit /path/to/frames
FIT=build/dawn/rebuild/calibration.txt bash examples/films/where_dawn_lands/render.sh film
```

The fitter builds an uncalibrated GLB, reprojects the near eye and chin when available, and renders the head repeatedly at 480×270. Three coordinate-descent sweeps adjust hair volume and pigment, camera translation and zoom. `refine.mojo` compares a warm-color mask, RGB residuals and measured landmark offsets. Frame 212 has no accepted facial landmarks. Its zero landmark term means absent data. Frame IDs 136, 212 and 900 tune the fit. Six neighboring frames check the aggregate loss before the command writes a new calibration in the output directory. The metrics are local diagnostics, not a similarity percentage for the whole character or movie. The crops, time windows, segmentation and joint mapping are specific to this film.

For a new source, update the shot ranges, wrist seeds and reference anchors in the optional adapter. `motion.txt` contains 12 numbers per frame, in order of relative yaw, roll, normalized lip opening, brow raise, blink, frown, horizontal and vertical wrist displacement, then eye and chin XY in the source's 1920×1080 coordinates. Zero positions indicate missing measurements. `shape.txt` contains skull half-width, lateral eye corner, nose, lip, chin and cheek depths.

The optional reference audio is used only at MP4 packaging. The engine code and animation path remain pure Mojo. Use reference material only with the appropriate rights.
