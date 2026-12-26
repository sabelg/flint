---
name: flint-taper
description: Author, revise, inspect, and deliver parametric `.taper` solid designs in Flint Engine v6 (`flint.procedural.taper_dsl`). Use for photo-to-CAD reconstruction, declarative named assemblies with physical units (`mm`/`cm`/`in`), hierarchical overrides, watertight audits, and single-command atomic delivery (`view.glb`, AP242 `solid.step`, mm `print.stl`, studio `preview.ppm`, `inspect.json`).
---

# Flint Taper — Declarative Parametric Solid Modeling for AI Agents

Use this skill when building or iterating on clean, parametric multi-part CAD designs with physical units and named component hierarchies inside Flint Engine v6 (zero external CAD/Node/Blender dependencies).

## 1. `.taper` Language Quick Reference
```taper
design Instrument
param knob = 18mm
param slider = 4mm

part chassis = box(340mm, 170mm, 26mm) |> round(4mm) |> color(#24272B)

component Dial(d, ink) {
  bezel = cylinder(d + 4mm, 1.5mm) |> round(0.4mm) |> color(#B3AE9F)
  grip  = cylinder(d, 14mm) |> round(1mm) |> at(0mm, 0mm, 1.5mm) |> color(ink)
}

instances dials = Dial(knob, #232429) grouped at {
  gain:(-146mm, 56mm, 32mm),
  tone:(-111mm, 56mm, 32mm),
  level:(77mm, 56mm, 32mm)
}
override dials.gain.grip { color #FF5417 }

instances keys = Key(21mm) at [(-154mm + 22mm * i, -39mm, 26mm) for i in range(15)]
```

- **Units**: `mm` (canonical), `cm` (`×10`), `m` (`×1000`), `in` (`×25.4`).
- **Primitives**: `box(w, d, h)`, `cylinder(diameter, h)`, `sphere(diameter)`, `cone(d0, d1, h)`.
- **Modifiers (`|>`)**: `round(r)`, `chamfer(c)`, `at(x, y, z)`, `rot(rx, ry, rz)`, `scale(s)`, `color(#RRGGBB)`, `metal(0..1)`, `rough(0.05..1)`.
- **Overrides**: `override <inst>.<member>.<subpart> { color #RRGGBB }` lets you style individual instances without duplicating component definitions.

## 2. Iterative Build & Verification Workflow
1. **Define key physical parameters first (`param`)**: Always anchor repeating dimensions (housing width/depth/height, knob diameter, pitch spacing) as top-level `param` declarations so downstream edits propagate cleanly.
2. **Validate via Flint Native CLI / MCP**:
   ```bash
   ./build/flint-cad-v6 taper-inspect
   ./build/flint-cad-v6 taper-deliver
   ```
3. **Verify Engineering Quality Gates**:
   - `watertight == true` and `open_edges == 0` across every part.
   - Check `bbox_mm`, `volume_cm3`, and `contacts` against the target physical dimensions or reference photo.
   - Verify parameter propagation (e.g., changing `knob` updates every dial bezel `d + 4mm` while keeping centers fixed).
4. **Deliver Atomic Artifacts**:
   - `taper_deliver(scene)` produces `view_glb` (named multi-part glTF 2.0), `solid_step` (ISO 10303-21 AP242 + `STYLED_ITEM` + `NAUO`), `print_stl` (mm Binary STL), `preview_ppm` (zero-Blender studio preview), and `inspect_json`.
