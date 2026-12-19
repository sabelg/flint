# 2005 Hilux Double Cab

An interactive Flint study of the UK-launch HL3 Double Cab 4WD, with a 2.5-litre 2KD-FTV diesel and five-speed manual transmission. The browser inspector exposes all 509 modeled components across 17 systems.

From the Flint repository root, build the self-contained browser edition with

```sh
bash tools/flint.sh sketch examples/sketches/hilux_2005/main.mojo --web --release --out build/web/hilux-2005.html
```

Open the resulting HTML in a WebGL 2 browser. On a phone, open **Parts & controls**. Tap the truck to select a visible surface, or search the catalogue for a buried component such as **Piston 1**. Selecting a catalogue entry isolates it. **Locate in truck** shows the component inside a translucent assembled truck. The view controls also include a cutaway, an exploded view and an underbody camera.

Choose **Engine bay** to raise the bonnet and look down on the installed diesel. The same view opens directly with `?view=engine`. Tap the ribbed cylinder head cover, or hide the timing belt guard to inspect the belt and pulleys behind it. The catalogue also includes the injector leak-off pipe, glow plugs, brake vacuum pump, clutch hydraulics and power steering lines.

In **Engine bay**, choose a work light position to inspect the left wing, centre or right wing. Toggle its shadow to see which parts block the lamp.

The browser export includes the procedural surface textures. For close-ups, search **Front right tyre casing** for the molded lettering, **Right front seat cushion insert** for the woven fabric, or **Engine coolant temperature sensor** for the brass body and plastic plug. Orbit the assembled truck to see the clear coat reflect the workshop lights.

In **Rolling road**, start the diesel, select a gear and add throttle. The meters show signed speed, engine RPM and accumulated distance. Try braking to a stop, selecting reverse or comparing acceleration with a loaded bed. Slow motion helps when inspecting the pistons, connecting rods and camshafts with the engine running.

In **Diagnostics**, enter a DTC or open the page with `?code=P0118`. The coolant-temperature circuit supports P0117 and P0118. The fuel-rail pressure sensor circuit supports P0192 and P0193. Tap a component to isolate it or choose a cause to reproduce the signal. A virtual known-good sensor allows comparison of an internal sensor failure with a wiring fault. Selecting **Healthy baseline** restores the circuit. Looking up another code starts a fresh case.

The virtual circuit bench uses sample readings for a warm engine at idle. It accepts codes by hand. Readings are generated locally. An active fuel-pressure signal fault also halves the modeled drive torque on the rolling road to illustrate power limitation. The reduction and immediate recovery are teaching assumptions. For shop work, verify the monitor, wiring and test specifications against service data for the vehicle’s VIN and ECU. The circuit examples use Toyota’s Argentina-market 2KD-FTV manual, sections [05–114 (coolant)](https://toyotamanuals.gitlab.io/hiluxoct2010/rm/dr201e/m_05_0114.pdf) and [05–70 (fuel)](https://toyotamanuals.gitlab.io/hiluxoct2010/rm/dr201e/m_05_0070.pdf).

The rolling road uses published gear and final-drive ratios, the torque plateau, wheelbase, track, tire size, kerb mass and payload limit. It estimates intermediate engine torque, clutch engagement, low-range reduction, drag, rolling resistance and tire grip. It models longitudinal motion and steering geometry. Terrain, suspension articulation and engine thermodynamics are outside its scope.

The meshes are original procedural approximations. Some assemblies are represented as a single component. Factory fasteners, wiring detail, service part numbers and differences between markets would require an OEM catalogue for the specific vehicle.

Vehicle specifications come from [Toyota GB’s 2005 Hilux launch pack](https://media.toyota.co.uk/wp-content/uploads/sites/5/pdf/Hilux-gen7-UK-launch-pack-2005.pdf).


## Share a workshop exercise

Under **Parts & controls**, **Part visibility edits** imports or exports hidden parts. Undo and redo include bulk restore and import. Files reference the authored system and part path, so different devices can reproduce the same cutaway. Hidden parts persist locally across reloads.

In the repair shop, enter an unsigned 32-bit **Practice case seed** and select **Run case**. The seed deterministically selects one of the four supported diagnostic codes and one of its two simulated causes. Share the resulting `?seed=` URL to replay it with the same circuit links and baseline. Seed `12345` selects P0118 and its open-sensor case. Substitution and component inspection use the existing workshop controls.

## Inspection lighting

Select **Engine bay**, then move **Work light** between the left wing, centre and right wing. Use **Shadows** to see where hoses and covers block the lamp. Selecting **Off** or leaving the engine bay switches the lamp off. The truck's paint, glazing and grille reflect the baked workshop panorama.

The comparison sketch `finish_reference.mojo` uses the truck's enamel, windscreen glazing and grille chrome. To reproduce the 640 × 360 comparison, run these commands from the repository root.

```sh
bash tools/flint.sh sketch examples/sketches/hilux_2005/finish_reference.mojo --release --shots --out build/finish-native.png
bash tools/flint.sh sketch examples/sketches/hilux_2005/finish_reference.mojo --release --web-preview --out build/finish-reference.html
blender --background --factory-startup --python tests/e2e_creative_3d/common/hilux_finish_blender.py -- build/finish-reference.html examples/sketches/learn/work_light/workshop.hdr build/finish-blender.png
python3 tests/e2e_creative_3d/common/hilux_finish_check.py build/finish-reference.html build/finish-native.png build/finish-browser.png --cycles build/finish-blender.png
```

All three renderers see the same 38-degree camera, captured surface meshes and textures, panorama and directional light. The check measures the location and peak blue value of the cool strip reflected in each material. Cycles rendered brighter overall in the reference capture. The browser approximates the native HDR composition of thin glazing by preserving the specular contribution separately when blending the display color.

On the reference machine the blue-channel peaks were as follows (8-bit display values). The cool highlight centres stayed within 0.4 pixels horizontally and vertically across all three renderers.

| Finish | Flint Vulkan | Flint WebGL 2 | Blender Cycles |
|---|---:|---:|---:|
| Enamel | 178 | 189 | 221 |
| Windscreen glazing | 143 | 134 | 152 |
| Grille chrome | 189 | 200 | 226 |
