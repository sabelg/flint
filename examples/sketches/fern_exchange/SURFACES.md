# Surface photography

The court paving uses Rob Tuytel’s photographed stone. The bake aligns its color, tangent-space relief and packed occlusion/roughness maps, then adds localized runoff, warm daylight passing between the roof ribs and contact beneath the fixed nursery beds. [Pavement 01](https://polyhaven.com/a/pavement_01)

The painted iron uses a crop from Rob Tuytel’s steel panel. Desaturating the albedo preserves the painted colors of individual Flint components. [Blue Metal Plate](https://polyhaven.com/a/blue_metal_plate)

The lighting probe and reflected glasshouse roof in the rolled windows use Andreas Mischok’s panorama. The window bake adds ripples and soft tree silhouettes. [Abandoned Greenhouse](https://polyhaven.com/a/abandoned_greenhouse)

Poly Haven publishes these source assets under CC0. The finished maps ship with the sketch. To regenerate them, run `python3 examples/sketches/fern_exchange/paving.py` with NumPy, Pillow, and curl installed. The script verifies the source file checksums and accepts `--cache DIR` for downloads. [Asset license](https://polyhaven.com/license)

### Fern Exchange iron patina

Save `{"patina_amount": 0.85, "seed": 184}` as `fern-patina.json` and run the following from the repository root.

```bash
python3 tools/art_landscape.py patina fern-patina.json build/fern-patina
```

Open `build/fern-patina/preview.png` to see the finish on the native conservatory ironwork under the opening camera and light rig. The new directory includes the color, packed occlusion/roughness/metalness, oxidation mask, normalized recipe, and a receipt with image hashes. The oxidation amount ranges from zero to one. Set `FLINT_FERN_PATINA_DIR="$PWD/build/fern-patina"` in the native sketch's environment to load the variant during a walkthrough.
