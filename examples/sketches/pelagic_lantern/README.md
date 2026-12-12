# Pelagic Lantern

Two imaginary medusae drift through a shaft of blue light. The near animal's bell is transparent. Its rings of luminous pores are painted on the skin, and six folded arms catch warm light beneath it. The bell leads each pulse. The long gold threads follow with a delay that grows toward their tips.

![Pelagic Lantern rendered in Flint](pelagic_lantern.png)

[Watch the four-second motion study](pelagic_lantern.webm)

From the Flint checkout, run the sketch and drag to orbit. Open F6 and change `pulse` to adjust its frequency in cycles per second. Zero holds the current pose. The `near warmth` and `near shimmer` controls adjust the nearer animal’s pleated tissue. Both animals use the same shader program.

```bash
bash tools/flint.sh sketch examples/sketches/pelagic_lantern/main.mojo
```

To render the 1440 × 1000 still with the release guest and Vulkan, run

```bash
FLINT_REQUIRE_GPU=1 bash tools/flint.sh sketch examples/sketches/pelagic_lantern/main.mojo --release --shots --out build/shots/pelagic_lantern.png
```

The default pulse runs at 0.25 Hz. To export one four-second cycle at 24 fps,
use a new or empty output directory. The 96 PNGs sample the motion from time
zero through 95/24 seconds. Loop playback returns to the first frame.

```bash
FLINT_REQUIRE_GPU=1 bash tools/flint.sh sketch examples/sketches/pelagic_lantern/main.mojo --release --frames 96 --fps 24 --out build/shots/pelagic_cycle
```

With GStreamer installed, this command encodes the PNGs into the 864 × 600 WebM shown above.

```bash
gst-launch-1.0 -q multifilesrc location=build/shots/pelagic_cycle/frame-%06d.png \
  start-index=0 stop-index=95 caps='image/png,framerate=(fraction)24/1' ! \
  pngdec ! videoconvert ! videoscale ! video/x-raw,format=I420,width=864,height=600 ! \
  vp9enc deadline=100000 cpu-used=3 threads=6 target-bitrate=3000000 ! \
  webmmux ! filesink location=build/shots/pelagic_lantern.webm
```

## Three.js references

| Work | What shaped the study |
| --- | --- |
| Jérémie Boulay, *Animated Mesh Lines* | A line can carry the motion of an entire composition. This was the starting point for drawing the tentacles individually and delaying the wave down each thread. [Artist's breakdown](https://tympanus.net/codrops/2019/01/08/animated-mesh-lines/) |
| Chiro Visuals, *Geometry Painter* | The luminous reef stays legible against a quiet surface. Here, the repeated dots belong to the animal's anatomy and the strongest warm light stays inside the bell. [Artist's breakdown](https://tympanus.net/codrops/2026/08/11/exploring-procedural-geometry-with-three-js-and-webgpu/) |
| Clément Grellier, *Unwoven* | Independent ribbons can briefly read as a single surface. Six pleated arms gather into one coral-colored mass and separate when viewed from another angle. [Artist's breakdown](https://tympanus.net/codrops/2026/09/05/building-an-infinite-loom-unravelling-images-into-threads-with-three-js/) |
| Matt DesLauriers and the NFB team, *Wayfinder* | Slow discovery is part of the art direction. A second, distant animal gives the eye somewhere to travel between pulses. [NFB project](https://collection.nfb.ca/interactive/wayfinder) · [Artist interview on the three.js implementation](https://www.commarts.com/webpicks/wayfinder) |

## What building it changed

- Each bell carries 3,600 luminous pores and specks in one painted glass material. This removed four point-cloud meshes and 57,600 triangles across the two animals. The glass renderer now checks for opaque objects between the entry and exit surfaces, so anatomy inside a closed shell appears at the correct depth.
- The six moving gold threads taper from two pixels to one. Parenting them to the bell keeps their roots attached as the bell contracts. The larger, static bundles use world-space tubes so their silhouettes still change as the camera moves.
- The sketch looks up animated nodes by name. Flint indexes names as nodes are created, renamed and removed. Rebuilding the sketch reapplies the saved phase even when the pulse is set to zero.

## Remaining limits

The glass surface map drives both surface color and emission. Independently animated emission, opacity, and transmission per texel would give the animal more expressive skin. The moving threads are opaque ribbons with mitered joints. The suspended particles still use solid geometry. A soft radial falloff would let them dissolve at the edge of the light shaft. Sequence capture exports PNGs, and encoding the WebM is a separate step.
