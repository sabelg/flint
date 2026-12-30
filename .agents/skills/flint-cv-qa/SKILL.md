---
name: flint-cv-qa
description: Autonomous local Computer-Vision 3D visual QA loop in 100% Pure Mojo (`flint.render.cv_visual_qa`, `flint cvqa`, MCP `render.cv_visual_qa`). Performs zero-token 4-view training + 3-view Holdout anti-overfitting split, hair-off `peek` occlusion checks, 4x zoomed Before/After defect crops, Jet gap heatmaps, anti-cheat camera-hash lock, 12-tile composite `.ppm` sheet export, and strict multi-view Pareto auto-rollback.
---

# Flint Autonomous CV-QA Loop (`flint-cv-qa`)

Use this skill whenever an agent needs to iteratively refine a 3D mesh, character bust, or CAD asset **unattended** without burning vision-LLM tokens on every turn—and without overfitting to canonical angles or hiding defects behind hair/camera tricks.

## 5-Rule Autonomous Refinement Contract

### Rule 1 — 4-View Training Checkup + Anti-Cheat Camera-Hash Lock (Zero Vision Tokens)
Capture 4 fixed orthographic training views (`Front +Z`, `Right Profile +X`, `Back -Z`, `3/4 Hero`) and lock the full 7-camera rig (pose, ortho scale, and key light vectors) with a deterministic 64-bit FNV-1a digest (`camera_lock_hash`):
- **Silhouette IoU** (`>= 0.985`), **Bidirectional Contour Chamfer Distance** (`< 0.25 px`), **Hu Shape Moments** ($\phi_1, \phi_2$), **Foreground Depth RMSE** (`< 0.005`).
- **Anti-Cheat Camera Lock:** Any attempt to shift camera angle, zoom, or lighting to game IoU fails `verify_camera_lock` immediately (`camera_cheat_caught = true`).

### Rule 2 — Targeted Region-First Repair + 4x Zoomed Local Defect Crop
- Locate the worst anatomical band (`hair_crown`, `head_face`, `neck_collar`, `shoulders_torso`) **and** extract the tightest `16x16` error window (`defect_crop_box`) for **4x zoomed Before vs. After** verification with callout reticles.
- Edit **only** the offending region instead of regenerating the full asset.

### Rule 3 — Part-Isolation / Hair-Off `peek` Mode & Seam-Gap Check
- Strip occluding parts (`include_hair = False`) to score the underlying head, jawline, and neck (`peek_final_iou > 0.985`), catching hidden undercuts masked by hair (`hair_occlusion_defect_caught = true`).
- Render an OpenCV Jet-colormap depth/seam-gap heatmap (`seam_gap_final_mm`) + Part-ID segmentation map.

### Rule 4 — Multi-View Pareto Non-Regression & Auto-Rollback
After every edit, re-evaluate **all 4 training views** against the historical best checkpoint:
- **Accept** only if mean composite error strictly decreases **and** no individual view worsens by `> 0.015`.
- **Reject & Rollback** automatically whenever fixing `Front` degrades `Profile` or `Back`.

### Rule 5 — Unseen Holdout Validation Split & Single 12-Tile Composite Sheet
- **Holdout Split (Anti-Overfitting Gate):** 3 unseen oblique camera views (`-42/+18 deg`, `+128/-14 deg`, `-145/+12 deg`) with distinct lighting are **never** read inside the optimization loop and scored only at final acceptance (`holdout_mean_iou > 0.980`, `overfit_gap < 0.025`).
- **1-Image Token Budget:** Export **one** 12-tile composite `.ppm` sheet (`cv_qa_12tile_sheet.ppm`: 4 turnaround views, B/W silhouette diff, Jet gap heatmap, Part-ID map, Hair-Off `peek`, 4x Zoom BEFORE/AFTER, and 2 Holdout views) whenever a VLM needs a visual check.

## CLI & Studio MCP Commands
```bash
# Run full CV-QA v2 & export 12-tile contact sheet + 4-view heatmap (.ppm) + report (.json)
flint cvqa all --dir /tmp/cv_qa_out

# Focused modes
flint cvqa checkup
flint cvqa holdout --dir /tmp/cv_qa_out
flint cvqa sheet --dir /tmp/cv_qa_out
```
- **Studio MCP v2 Tool:** `render.cv_visual_qa` (`{"mode": "all"|"checkup"|"repair"|"holdout"|"peek"|"sheet", "out_dir": "..."}`)
- **Pure-Mojo Core:** [cv_visual_qa.mojo](file:///home/user/flint-unified/src/flint/render/cv_visual_qa.mojo)
