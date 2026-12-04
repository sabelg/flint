# Maroon’s Glade

At Bell Crossing, carry a stone or your imported model to the winch on the near bank. Press **E** or tap **Set weight** to lower the deck. Cross the stream, approach the bell, and use it to ring it. The pressure plate drops as the winch turns and pays out the hoist line. Beyond the bell, follow the pale stones upstream to Alder Mill. Release the brass ball and watch it roll down the timber race onto a second pressure plate, raising the sluice. Throw a crate into the stream away from the bridge to see it float. Dense balls and rocks sink.

The browser plays positional bells, impacts and four recorded surfaces after the first interaction. Wood, gravel, stone and water samples are embedded in the standalone HTML. The Hilux ignition and the farm planning tank also use the camera-relative emitter. See [footstep credits](../../art_gallery/deepsong-assets/footsteps/CREDITS.txt). **Remix quest** saves a bell location and optional GLB counterweight on this device. The gallery’s **Remix this quest** link reopens the editor.

Walk with WASD and jump with Space. In the browser, the arrow keys also move Maroon. Walk up to one of the six granite boulders. Press **E** to lift it overhead, turn by walking, then press **E** again to throw. Press **F** to smash a nearby or carried rock. Jump onto a boulder to use it as a platform. Thrown rocks shatter against the ground, trunks, or other boulders. Walk through settled rubble to kick the loose pieces. The forest is walkable, and foreground trees clear the view as Maroon passes behind them. Press **R** to restore all six.

On a touchscreen, move with the stick and tap **Lift**, **Throw**, **Smash**, or **Jump** with the other thumb. **Reset rocks** restores the trail.

Choose **Add GLB** or drop a self-contained GLB onto the browser page. The model appears beside Maroon. Open **Object physics** to choose a crate, rolling ball, or breakable rock and set the longest dimension in metres and mass in kilograms. **Stack a copy** places a movable crate on a fixed copy once it settles. A rock fractures on a hard impact or when Maroon smashes it, and **Restore object** puts it back beside him. Heavier objects have a shorter throw. Reopening the same GLB restores its physics settings on this device, including after a filename change. Walk up, lift it and throw it. A model with several clips has an animation selector. **Remove** brings back the wooden parcel. The physics settings store only the model fingerprint and your choices locally.

Run the native sketch from the Flint root.

```sh
bash tools/flint.sh sketch examples/sketches/maroon_glade/main.mojo --release
```

Build the self-contained browser edition.

```sh
bash tools/flint.sh sketch examples/sketches/maroon_glade/main.mojo --release --web --out build/art-gallery/maroon-glade.html
```

Both targets use the same textured GLB and the locomotion in `motion.mojo`, and the rock collisions, ballistic flight and debris bounces in `rocks.mojo`. The model includes Maroon’s Blender-authored idle, walk, jump, carry, throw and punch clips. Carrying while walking uses the walk cycle’s leg tracks with the overhead carry pose. To regenerate it from DeepSong’s separate mesh and animation exports, run `python3 examples/sketches/maroon_glade/prepare_model.py`. This maps animation channels to the target skeleton by node name and retains the mesh, materials and textures. [Asset credits](../../art_gallery/deepsong-assets/CREDITS.txt)

The browser callback calls `flint.sketch.browser.crossfade_clip(find_draw("Maroon"), name, seconds, loop)` on a state change. The exporter samples each skinned primitive’s native bone transforms at 24 Hz. The WebGL viewer interpolates the samples, skins positions and normals, and owns a playback clock for each instance. The same clip player supports shape-key animation and rigid props parented to animated joints. Individual bone editing remains a native authoring operation.

### Authoring the crossing

Run Blender with `--factory-startup -b -P examples/sketches/maroon_glade/crossing/build.py` to regenerate the stream, bridge, and mill parts. Run the same command with `build_contacts.py` to bake the original rig's carry and walk variants. The bake solves both elbows for three object widths and both knees across the authored stride. The native game and gallery select the grip from the prop width. The original seven-clip GLB is still available to import independently.

The creek wheel turns on its own axle. The stationary mill race has a dark waterline on each pier, and the bell tower above the bridge carries a copper wind vane. From the far bank, use **View bell tower** to look back through the clearing. Walking returns the camera to Maroon. In the native sketch, hold **V** for this view. To rebuild just the route art, pass `-- mill creek-wheel route-belfry` after the Blender build script.

Both puzzles call `PressurePlate.pressed(body)` and `step_gate(open_fraction,seconds,dt)` from `flint.sketch.mechanisms`. The shared solver also supplies `water_acceleration(body,surface_y,relative_density)`.

The timber overlook on the east bank climbs 16 cm per metre. The Blender bake solves Maroon’s ankles against that grade for four headings in both the idle and walking clips. The gallery chooses the nearest heading as he turns. Other terrain grades would need their own contact targets.
