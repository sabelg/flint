# The Last Negative

A short photographic encounter in the Sunprint Atrium. Play as Ione Vale and make three glass negatives of Vellum, a paper heron about to molt. The encounter has six plates. A mistimed or out-of-focus exposure costs one.

Move the lens slider into its green band, watch the bird and expose when the rings align. The left and right arrows or A and D focus the camera. Space releases the shutter, and Escape pauses. Each developed plate is taken from the live rendered view and added to the final contact sheet.

## Build

From the Flint checkout, run:

```sh
bash tools/flint.sh sketch examples/sketches/last_negative/main.mojo --release --web --out build/web/last-negative.html
```

The exported HTML includes the game, art and synthesized audio. The original editable character and environment scenes are in `assets/cast/last-negative-cast.blend` and `assets/atrium/atrium.blend`. Ione’s opening portrait uses the editable cast’s six-second Observe animation. The neck and shoulders have separate pivots, and four eyelid surfaces share a blink. Her face, field coat, scarf and leather carry packed pigment maps. The Blender authoring scripts and the original sky-lighting probe are included. The Mojo behavior implements lens error, pose timing, scoring, animation, pause and replay. The web presentation composes the three exposures, prints the proof sheet and plays original synthesized paper, glass and shutter sounds.
