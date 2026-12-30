---
name: flint-character-foundry
description: Complete Pure-Mojo 3D character creation, garment sewing & drape, 64-clip hand gestures, text-to-motion, rig cleanup, dual-LOD 93-morph base bodies, and curve-drawn anime characters (`flint charstudio`, `flint merita`, `flint sotai`, `flint foundry`, `flint animepilot`, `flint joehigan`, `flint anim`; Studio MCP v2 `character.studio_pipeline`, `character.merita_cleanup`, `character.shared_base_body`, `character.foundry_pipeline`, `character.anime_pilot`, `character.joe_higan_bust`, `anim.neko_animator`).
---

# Flint Unified Character Foundry & Anime Rigging Suite (`flint-character-foundry`)

Use this skill whenever building, clothing, rigging, cleaning up, or animating realistic or anime 3D characters end-to-end in 100% Pure Mojo 1.3 (zero Blender required), outputting game-ready binary glTF 2.0 (`.glb`) assets.

## Engine Subsystems, CLI & Studio MCP v2

| Capability | CLI Command | Studio MCP v2 Tool | Pure-Mojo Module |
|---|---|---|---|
| **7-Pillar Character Studio** (ECON d-BiNI cloth fusion, Gaussian Haircut 3DGS, DECA dynamic wrinkles, HaMeR 15-joint hand IK, WHAM foot-lock, Keemap retargeting & 28-bone Vesper `.glb`) | `flint charstudio <econ\|haircut\|deca\|hamer\|wham\|keemap\|export\|all> [--dir DIR]` | `character.studio_pipeline` | [character_studio.mojo](file:///home/user/flint-unified/src/flint/anim/character_studio.mojo) |
| **Rig-Cleanup, Video Motion Repair & Living Head** (`MeRiTA` parity: crotch/hem/arm clearance, level-pose, unseen-legs, toe-roll, hand-touch, 28 teeth + 3-seg tongue + eyeballs `.glb`, neck seam & big-hair guard) | `flint merita <garment\|motion\|head\|all> [--dir DIR]` | `character.merita_cleanup` | [merita_rig_cleanup.mojo](file:///home/user/flint-unified/src/flint/anim/merita_rig_cleanup.mojo) |
| **Dual-LOD 93-Morph Shared Base Body** (`Sotai` parity: PC `16,704` / Mobile `3,500` tris, `66` `Shrink_*` + `27` `Body_*` sparse glTF morphs, calibrated neck socket, `0` poke-through outfit QA) | `flint sotai <pc\|mobile\|qa\|all> [--dir DIR]` | `character.shared_base_body` | [shared_base_body.mojo](file:///home/user/flint-unified/src/flint/anim/shared_base_body.mojo) |
| **Unified Character Foundry** (`GarmentCode` 10-panel 2D sewing + 12-seam XPBD drape, `Handcraft` 64-clip 15-DOF hand gestures, `Kimodo` text-to-motion prompt compiler, Mira `.glb` & `.svg`) | `flint foundry <garment\|handcraft\|kimodo\|mira\|all> [--dir DIR]` | `character.foundry_pipeline` | [character_foundry.mojo](file:///home/user/flint-unified/src/flint/anim/character_foundry.mojo) |
| **Anime Pilot Engine** (Catmull-Rom curve-drawn eyes/blink/sliding glisten, 2-tone tinted cel + constant-width outlines, 6-pace `Stroll->Sprint` gait, popliteal anti-collapse `Knees`, coupled coat/hair springs & `.glb`/`.ppm`) | `flint animepilot <face\|gait\|knees\|springs\|all> [--dir DIR]` | `character.anime_pilot` | [anime_pilot.mojo](file:///home/user/flint-unified/src/flint/anim/anime_pilot.mojo) |
| **Stylized Anime Character Bust** (`Joe Higan` 7-part bust, 84 faceted hair blades, 272-guide groom, `.glb`/`.obj`/`.ppm`) | `flint joehigan <bust\|export\|qa\|all> [--dir DIR]` | `character.joe_higan_bust` | [joe_higan_bust.mojo](file:///home/user/flint-unified/src/flint/procedural/joe_higan_bust.mojo) |
| **6-Ecosystem Auto-Rig & 2-Bone IK Timeline** (`Neko-Animator` parity: 8 presets, IK pins, `.glb`) | `flint anim <presets\|ik\|export\|all>` | `anim.neko_animator` | [neko_animator.mojo](file:///home/user/flint-unified/src/flint/anim/neko_animator.mojo) |

## Quality Gate
- Always combine with **`flint-cv-qa`** (`flint cvqa`) for 4-view + 3-view Holdout anti-overfitting visual QA, hair-off `peek` checks, and 12-tile contact-sheet verification.
- Verify `Y_min = 0.00000 m`, `0` NaNs, `0` cloth poke-throughs, `0` foot slide during stance, and outward triangle winding.
