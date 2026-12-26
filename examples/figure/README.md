# Characters written as tables

Each `.flfig` here is a complete rigged character in one text file: body and limb cross-sections, hair, clothing, a skeleton and clips. No Blender, generated mesh or GPU is needed.

- **Wren** (`wren.flfig`) is a lamplighter with a walk and an idle clip.
- **Tavi** (`tavi.flfig`) is a storm kite dancer with seven expressions and a filmed entrance. Flint's spring solver moves her hair, sash and kite ribbons.
- **Vesna** (`vesna.flfig`) is a comet duelist with a catwalk strut and a standing pose. Her steps were solved from foot paths, so her feet hold the runway. `pace` in `vesna.json` is the speed of the runway in metres per second.

```bash
python3 tools/flint_cli.py figure build examples/figure/wren.flfig --out build/wren.glb --sheet build/wren.png
python3 examples/figure/package.py build/wren.glb examples/figure/wren.json build/wren.html

python3 tools/flint_cli.py figure build examples/figure/tavi.flfig --out build/tavi.glb --look anime > build/tavi.json
python3 examples/figure/package.py build/tavi.glb examples/figure/tavi.json build/tavi.html --report build/tavi.json
```

`figure build` writes a GLB, and with `--sheet` a picture of seven views. `package.py` writes a page that opens in any WebGL 2 browser, where you can turn the character, zoom in, play the clips, try the faces, and switch between an anime look with ink lines, painted shading and plain clay. The report from the build carries the camera shots, so the page can film Tavi's entrance.

Change one number and build again to see how it works. In Wren, `param HEAD` resizes the whole head, the `Coat` rows set the cut of the coat, and `strand` rows shape the hair. In Tavi, the `spring` rows set how her hair and ribbons answer the wind.

The format and a step-by-step way to model your own character are in the [flint-figure skill](../../.agents/skills/flint-figure/SKILL.md).
