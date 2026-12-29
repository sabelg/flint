# Rain Room

An original apartment above a record shop, built for Flint v37. Open **RainRoom.html** in a current WebGL 2 browser. All geometry, shaders, the Mojo WebAssembly controller and room thumbnails are inside the file. Sound starts on the first room gesture. The sound button or **M** mutes everything.

## Walk through the apartment

- Walk with WASD or the touch stick. Hold Shift to move faster. Drag to look or use the arrow keys. Scroll to adjust the lens and double-click to reset it.
- **Views** opens nine camera positions. The number keys 1–9 jump directly. The bracket keys move through the list. **H** hides controls and Escape restores them.
- **L** switches the lamps, **R** changes rain on the window and **M** toggles sound. **Save photo** captures the scene without the interface.
- For a smaller framebuffer use the URL option `?low`. The inspection options `?clay`, `?nobloom`, `?view=3` (zero-based) and `?capture` are available for development. Capture mode freezes time and hides controls.

## Listen in the apartment

- Choose **Rain window** (7). Tap the centre panes, the opening or the **Open window** / **Close window** button. Press **O** from anywhere, or use the same action in the sound mixer. Tap again during a slide to reverse it. The window stays where you left it when you change views. With reduced motion the panes move instantly.
- Closed glass softens the rain and thunder. As the panes slide apart, fine rain comes through the opening and both the crack and the rolling thunder sound louder and clearer. Moving the window during a storm leaves the arrival time unchanged. The bedroom divider still filters the weather and the speakers. Use `?view=6&rain-only` to start without the clock or storm.
- Select the title under the Rain Room logo to adjust rain, wind, thunder, clock and stereo levels. **Rain only** pauses the record, mutes ticking and wind, and restores rainfall.
- In **Record wall** (2), click or tap one of the six jackets to play its original composition. In **Turntable** (8), use the vinyl or either speaker to play or pause and the receiver to advance. **E** plays or pauses, **N** selects the next side. With the pointer locked, **E** uses the device under the centre of the view.
- **Wall clock** (9) follows the device’s local time. Select its face or press **T** to toggle ticking. The still capture mode uses a fixed time.
- Everything is synthesized locally with Web Audio. No microphone, remote streams or external music files are needed. The browser test in `check_sound.cjs` measures the separate audio outputs, checks the clock hands and turntable, and interacts directly with the scene on PC and simulated touch.

## Wind at the window

In **Rain window** (7), open the window to hear the air rush in and watch the curtain folds and fern. In **Listening room** (1) you can see both curtains and the larger plant. The breeze rises with the gap and stops as the panels meet. **R** lets you listen to wind without rain. The **Wind** slider affects sound only. It starts at zero in **Rain only** mode and with the `?rain-only` option.

The same gusts change the pressure and tone of the wind at the opening, push the fabric away from its hanging rings and bend leaves and stalks relative to the soil. Distance and the bedroom divider soften the sound. Reduced motion keeps the fabric and plants still while preserving wind audio. The browser check in `check_wind.cjs` verifies audio levels and samples positions from the actual vertex shader.

## Thunderstorms

Open the listening room or **Rain window** (7). Tap the scene to start room sound. The first storm usually arrives within a few seconds. Select the title under the logo to adjust thunder volume, switch **Thunderstorm** off, or trigger a strike with **Strike now**. **B** also triggers a strike. Strikes have a seven-second cooldown. **R** turns the rain and storm together off or back on.

The lightning channel stays in the city as the camera moves. Window bars, blinds, furniture, and floor reflections shape how its light reaches the apartment. Each strike has a simulated distance between 490 and 2,260 metres. With sound travelling at 343 m/s, the first thunder arrives about 1.4 to 6.6 seconds later. More distant strikes sound softer and less sharp. Changing views does not restart the delay. Hiding the tab or turning off a storm cancels outstanding thunder.

**Rain only** and the `?rain-only` link disable lightning and thunder. With reduced motion enabled in the system, storms start off and can be enabled manually. Capture mode stays free of flashes.

The storm test uses an audio worklet to measure the first non-silent sample of each test strike. It compares that time with the distance-based delay and also compares room, sofa and window renders with and without the flash. Run `node examples/rain_room/check_storm.cjs <output-directory> [site-root-url]` to repeat these checks.

The window test measures rain and thunder separately in Web Audio, including the high frequencies lost through closed glass. It also checks the sliding geometry, a reversal, changing rooms, the mixer, mute and reduced motion. Run `node examples/rain_room/check_window.cjs <output-directory> [site-root-url]` for PC and simulated touch.

## PC edition

Open **RainRoomPC.html** in a desktop WebGL 2 browser. Press **G** for graphics and mouse sensitivity, **F** for full screen and **P** for mouse look. Escape releases the mouse. Dragging and the arrow keys also work. Use the wheel to zoom, double-click to reset the lens, and hold Shift while walking to move faster.

The PC edition starts on Balanced. Performance uses smaller shadow maps and reflections. Ultra increases both and allows up to 3840 × 2160 on a 16:9 screen. The display panel reports the actual render dimensions. The browser remembers the selected quality and sensitivity locally when storage is available. Use `?low` to start in Performance if a previous selection is too demanding.

Both editions use the same scene and Mojo movement controller. For static hosting, put the phone edition at `index.html` and the PC edition at `pc/index.html`. The verification build also runs the desktop controls and 4K checks. To check a deployment, pass the output directory and public PC URL to `node examples/rain_room/check_pc.cjs`.

## Rebuild

The build uses Mojo 1.3 with the pinned Flint WebAssembly linker. A complete build also needs Node, Playwright, Sharp and Chrome. Set CHROME to the browser executable if needed. Running the page needs no package manager or external service.

```sh
bash examples/rain_room/build.sh --minimal
bash examples/rain_room/build.sh --verify
bash examples/rain_room/build.sh --native
```

The minimal option builds the room without thumbnails or browser dependencies. The default also captures views and reconstructs the image study. Verify additionally tests camera fitting, GLB loading, collision, offline browser behavior and measurement editing. Native adds three Vulkan keyframes for geometry inspection. Output defaults to `build/rain_room` and can be changed with RAIN_OUT.

## Source and validation

The [multi-view workflow](../../docs/multiview.md) drives two distinct studies.

- `room.views` contains an original calibrated design exercise. Eight landmarks set the apartment envelope and window opening. The layout checks independent projections, mask IoU, closed collision volumes, floor and ceiling seams and a sampled walking route.
- `objects.views` uses pixels marked by hand in four images captured from the completed room. Three views fit the points. The fourth checks them. `window.panels` reconstructs a textured patch of the central glazing. The scene was authored in Mojo from the design dimensions. The point study demonstrates how to measure an existing scene.

The main experience uses Flint NativeMesh instancing, a static voxel field, a freestanding Mojo camera, Flint touch controls and a dedicated WebGL 2 presentation shader. It includes four cached shadow cubes, surface grain, planar floor reflections, rain refraction, a layered procedural skyline, light through the blinds, screen-space occlusion and bloom. The sky and the wet-window effects are shader-based. Collision uses simplified envelopes. The native Stage3D keyframes use the same mesh library and placements with simpler inspection materials. Their appearance differs from the browser edition. The apartment, pictures, city and sounds are original. No movie frames or third-party models ship in it.
