# Characters written as tables

`wren.flfig` is a complete rigged character in one text file: body and limb cross-sections, typed hair strands, clothing shells, a skeleton and two clips. No Blender, generated mesh or GPU is needed.

```bash
python3 tools/flint_cli.py figure build examples/figure/wren.flfig --out build/wren.glb --sheet build/wren.png
python3 examples/figure/package.py build/wren.glb build/wren.html
```

The first command writes a GLB and a sheet of seven views. The second writes a page that opens in any WebGL 2 browser, where you can turn Wren, zoom in, play her clips, and switch between an anime look with ink lines, painted shading and plain clay.

Change one number and build again to see how it works. `param HEAD` resizes the whole head, the `Coat` rows set the cut of the coat, and `strand` rows shape the hair.

The format and a step-by-step way to model your own character are in the [flint-figure skill](../../.agents/skills/flint-figure/SKILL.md).
