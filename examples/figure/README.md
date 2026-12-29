# Characters written as tables

Each `.flfig` here is a complete rigged character in one text file: body and limb cross-sections, hair, clothing, a skeleton and clips. No Blender, generated mesh or GPU is needed.

- **Wren** (`wren.flfig`) is a lamplighter with a walk and an idle clip.

```bash
python3 tools/flint_cli.py figure build examples/figure/wren.flfig --out build/wren.glb --sheet build/wren.png
python3 examples/figure/package.py build/wren.glb examples/figure/wren.json build/wren.html
```

`figure build` writes a GLB, and with `--sheet` a picture of seven views. `package.py` writes a page that opens in any WebGL 2 browser, where you can turn the character, zoom in, play the clips, try the faces, and switch between an anime look with ink lines, painted shading and plain clay.

The page settings in `wren.json` also accept `faces`, `sky`, `next` (the clip to play after another) and `pace` (metres per second for a walking clip, so that the floor moves with the feet). If a clip has `shot` rows, save what `figure build` prints and pass it with `--report`, and the camera follows them.

Change one number and build again to see how it works. In Wren, `param HEAD` resizes the whole head, the `Coat` rows set the cut of the coat, and `strand` rows shape the hair.

The format and a step-by-step way to model your own character are in the [flint-figure skill](../../.agents/skills/flint-figure/SKILL.md).
