---
name: flint-char-studio
description: Pure-Mojo 1.2 Character Groom (.cbhair v3 / .cbbind v1), Cosserat Hair Dynamics, Multi-Layer Wardrobe Conforming, Occluded Body Culling, Bone Collision Capsule Auto-Fitting & Binary GLB Character Conformance Guard in Flint Engine.
---

# Flint Character Studio (`flint-char-studio`)

> 5-layer canonical groom separation (`.cbhair` v3 / `.cbbind` v1), wardrobe conforming/body-culling, bone capsule auto-fitting, and read-only GLB conformance guard adapted from MIT-licensed [directed-games/charbaby](https://github.com/directed-games/charbaby), implemented cleanly in 100% Pure Mojo 1.2 (Apache-2.0, zero Blender/PyTorch/Rust deps).

## Workflows

### 1. Canonical Reusable Hair Groom & Barycentric Scalp Binding
Bind a character-independent groom (`platinum_bob`, `spiky_crop`, `layered_wave`, `side_part_swept`, or workspace `.cbhair`) to any target head mesh with automatic topology-hash invalidation:
```json
char.groom_bind({
  "preset": "platinum_bob", "character_id": "hero",
  "num_guides": 96, "trim_m": 0.02, "part_x_norm": 0.15,
  "out_cbhair": "outputs/bob.cbhair", "out_cbbind": "outputs/hero.cbbind",
  "out_glb": "outputs/hero_hair.glb", "spawn": true
})
```
Then settle with Cosserat/XPBD inextensible guide-strand dynamics + head capsule collision:
```json
char.groom_sim({"steps": 16, "wind": [1.8, 0.0, 0.4], "out_glb": "outputs/hero_hair_wind.glb"})
```

### 2. Multi-Layer Wardrobe Conforming & Occluded Body Culling
Eliminate garment-body pokethrough (BVH outward push + Laplacian smoothing + safety clamp) and cull hidden under-garment triangles while protecting head, hands, and feet:
```json
char.wardrobe_conform({
  "body_glb": "assets/body.glb", "garment_glb": "assets/jacket.glb",
  "offset_m": 0.005, "cull_occluded": true,
  "out_garment_glb": "outputs/jacket_fit.glb", "out_body_glb": "outputs/body_culled.glb",
  "spawn": true
})
```

### 3. Bone Collision Capsules & Independent GLB Conformance Guard
* Fit per-bone collision capsules from skinned weights: `char.fit_capsules({"glb_path": "assets/hero.glb"})`.
* Audit single-BIN GLB 2.0 invariants, accessors, skins, morphs, and role triangle budgets (`hero <= 120k`, `npc <= 45k`, `crowd <= 12k`):
  `char.audit_glb({"glb_path": "outputs/hero_hair.glb", "role": "hero"})`.
* Headless CLI: `flint char <groom-presets|groom-bind|wardrobe-demo|fit-capsules|audit-glb>`.
