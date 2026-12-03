# Saltline

An original three-lap anti-gravity sprint for Flint. The circuit follows an elevated, banked causeway through a flooded salt quarry. Three CPU pilots share the racing surface.

From the Flint root, build the standalone game with:

```bash
bash tools/flint.sh sketch examples/sketches/saltline/main.mojo --web --release --out build/web/saltline.html
```

Open the exported HTML in Chrome or another WebGL 2 browser. To share a playable link, serve that one file from a static web host.

The craft accelerates automatically. Steer with **A/D** or **←/→**. Hold **S** or **↓** to airbrake and turn more tightly. Press **Space** for a charged boost. Mint chevrons on the track give a short burst and refill the charge. Contact with a barrier or another pilot costs speed. **P** or **Escape** pauses and resumes. Phones have independent steering, brake and boost buttons. The sound toggle enables the motor, countdown, boost, contact, lap and finish cues. The quickest completed lap is saved locally when the race finishes.

`main.mojo` builds the course, scenery and ships with Stage3D. `course.mojo` defines the centerline, banking and boost positions shared with the simulation. `behavior.mojo` runs the race at a fixed 120 Hz in WebAssembly. `main.web.html` connects that simulation to the chase camera, input, instruments and sound.


## Airframes

| Pilot | Airframe | Editable source | Runtime export |
| --- | --- | --- | --- |
| Player | Tern R-07, twin ceramic engine pods | [Blender](assets/tern-r07.blend) | [GLB](assets/tern-r07.glb) |
| Kite | No. 12, swept foils and short forward canards | [Blender](assets/kite.blend) | [GLB](assets/kite.glb) |
| Beacon | No. 38, broad hull and dorsal heat exchangers | [Blender](assets/beacon.blend) | [GLB](assets/beacon.glb) |
| Violet | No. 64, forked rails and tall canted stabilizers | [Blender](assets/violet.blend) | [GLB](assets/violet.glb) |

Each Blender file contains named component vertex groups, packed livery and a panel-normal map. Export the selected airframe as a Y-up GLB with its origin at the center of the craft. The simulation moves each model’s material primitives around the same pivot. The two exhaust centers are 1.16 m either side of center, 0.065 m below the origin and 2.32 m aft.

## Quarry and circuit

Edit the raceway cross-section, paint, crossheads, terraced rock and turbines in `main.mojo`. The bridge lattice, sector boards, marshal tree, evaporation pans, separators and pipework live in `quarry.mojo`. The four sign bands in `assets/course-signs.jpg` are ordered from start/finish through High Ridge. The far skyline uses an original generated panorama. The road grain, quarry strata and brine surface use tileable raster textures. All runtime art and sound travel inside the exported HTML.
