# Ion Ribbon

Fly two laps around Pelagos Observatory. The skiff accelerates automatically. Steer with A/D or the arrow keys, brake with S or Down, and hold Space for thrust. The eight turquoise induction gates per lap restore charge. Touch devices have steering, brake and thrust buttons. Finishing records your best time in this browser.

The closed racing line, rail contact, hover suspension, gate detection and thrust meter run in Mojo compiled to WebAssembly. The original skiff is editable in [Blender](assets/skiff.blend). The banded curtain-wall towers, four signed timing gantries and receiver dishes are editable in the [Pelagos Blender scene](assets/pelagos.blend). The [tidal circuit Blender scene](assets/tidal-circuit.blend) contains the banked race deck, eight split induction coils, service piers, heliostat, ocean, atmospheric panorama and ringed gas giant. Its image textures are packed into the editable file. Flint varies the twin exhaust plumes with throttle. The time trial takes inspiration from [HexGL](https://github.com/BKcore/HexGL). Its course, art and runtime are authored for Flint.

From the repository root:

```sh
bash tools/flint.sh sketch examples/sketches/ion_ribbon/main.mojo --release --web --out build/art-gallery/ion-ribbon.html
```
