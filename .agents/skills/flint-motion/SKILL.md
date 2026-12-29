---
name: flint-motion
description: Pure-Mojo 1.2 Unified Motion Engine (Anime.js v4-inspired easings, cubic-bezier, perceptual springs, 1D/2D grid staggers, relative-offset & additive timelines, FLIP layout animator, inertia draggables & arc-length path morphing) for Flint UI, 3D ECS, and Programmatic Video.
---

# Flint Unified Motion Engine (`flint-motion`)

> Declarative animation API concepts adapted from MIT-licensed [juliangarnier/anime](https://github.com/juliangarnier/anime) (Anime.js v4), implemented natively in 100% Pure Mojo 1.2 ([`flint.core.anime`](file:///home/user/flint-scan-cad/src/flint/core/anime.mojo)) with zero JavaScript/Node dependencies.

## Studio MCP Tools & CLI

1. **Easings, Perceptual Springs & 1D/2D Staggers (`motion.eval_ease`)**
   - Supports 11 families × 4 directions (`in`/`out`/`inOut`/`outIn`), `cubicBezier(x1,y1,x2,y2)`, perceptual `spring(duration_s, bounce)`, physical `spring(mass, stiffness, damping, velocity)`, `steps(n)`, and `irregular(n, rand)`.
   - Example: `motion.eval_ease({"ease": "spring(0.6,0.3)", "stagger_count": 9, "grid_cols": 3, "grid_rows": 3, "stagger_from": "center", "out_svg": "outputs/spring.svg"})`.
2. **Composable Multi-Track Timeline (`motion.timeline_bake`)**
   - Relative positions (`"+=0.2"`, `"-=0.1"`, `"<<"`, `"label+=0.3"`), `loop_count`, `alternate` (yoyo), and `replace` vs `additive` composition so overlapping animations blend smoothly.
3. **3D Grid-Staggered Entity Choreography (`motion.stagger_entities`)**
   - Apply radial/axis-staggered TRS waves directly onto live Flint Studio 3D entities with Undo/Redo.
4. **Arc-Length Motion Paths, Morphing & Drawable Strokes (`motion.path_morph`)**
   - Uniform-arclength polyline morphing (`square` ↔ `star` ↔ `hexagon` ↔ `circle`) and `[start_t, end_t]` stroke draw-on slicing.
5. **CLI**: `flint motion <eases|spring|stagger|timeline|morph>`.
