# Switchyard

Walk a freight yard, enter its forklift and stow three pallets. The cargo colours and stripe counts match the painted bays. Loose cargo slides when pushed, and the forklift moves more slowly while carrying a load.

Move with WASD, arrow keys or the touch pad. Use **E** or the action button to enter a nearby forklift, lift a nearby pallet, or lower the current load. **F** or **Exit** leaves an empty forklift. Lowering a load outside its bay leaves it available to pick up again.

From the Flint root, build the standalone browser game with:

```sh
bash tools/flint.sh sketch examples/sketches/switchyard/main.mojo --release --web --out build/art-gallery/switchyard.html
```

The editable Blender scene is `assets/loading-depot.blend`. Its collections contain the electric forklift and moving carriage, a foreman with articulated limbs and a separate seated driving pose, three different palletized loads, freight sheds, containers, detailed loading bays, the gantry, railway and flatcar. The adjacent GLBs are the runtime assets. Flint Mojo animates the worker and forks and handles pushing, carrying, delivery and replay. The walk-to-drive interaction takes inspiration from Sketchbook.
