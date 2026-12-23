# Studio component surfaces

The optional browser module uses the existing platform viewer import map
for three and its BufferGeometryUtils addon. It does not change the native
renderer, install dependencies or supply vehicle assets.

Create a workshop and add named rigid parts with pivots in metres. Author the
geometry in the common rest pose with Y up and positive Z forward. Keep parts
unrotated and at unit scale until finish. Supply independent geometry per mesh.
Use rectangular sheet grids for smooth stamped panels and pass false as the last
argument for creases. Keep a single vertex layout per material within each
part. Finish once to convert the geometry to non-indexed local batches. A
child follows its parent while preserving its own pivot and provenance.
Use taper only with a positive local Jacobian. Bake occlusion before any
movement. This is a local, static approximation. Thin or moving surfaces
can need separate treatment. Decals and procedural normal maps need a DOM.

Run the synthetic geometry regression using Node 22 with the viewer's
three package available in the module search path.

```sh
node --experimental-default-type=module tools/automotive/ultra/coachwork_test.mjs
```
