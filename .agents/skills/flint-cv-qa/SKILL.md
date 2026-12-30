---
name: flint-cv-qa
description: Autonomous local Computer-Vision 3D visual QA loop in 100% Pure Mojo (`flint.render.cv_visual_qa`, `flint cvqa`, MCP `render.cv_visual_qa`). Performs zero-token 4-view silhouette/depth/Chamfer/Hu-moment checkups, regional anomaly localization, diff-heatmap `.ppm` export, and strict multi-view non-regression auto-rollback.
---

# Flint Autonomous CV-QA Loop (`flint-cv-qa`)

Use this skill whenever an agent needs to iteratively refine a 3D mesh, character bust, or CAD asset **unattended** without burning vision-LLM tokens on every turn.

## 3-Stage Autonomous Refinement Contract

### Stage 1 — Multi-View Local CV Checkup (Zero LLM Vision Tokens)
Capture 4 fixed orthographic views (`Front +Z`, `Right Profile +X`, `Back -Z`, `3/4 Hero`) containing binary silhouettes + linear depth maps and score quantitatively via `flint.render.cv_visual_qa`:
- **Silhouette IoU** (`>= 0.985` pass target)
- **Bidirectional Contour Chamfer Distance** (`< 0.25 px` via 2-pass Chamfer Distance Transform)
- **Hu Shape Moment Invariants** ($\phi_1, \phi_2$)
- **Foreground Depth RMSE** (`< 0.005`)
- **Regional Anomaly Localization**: pinpoints worst anatomical band (`hair_crown`, `head_face`, `neck_collar`, `shoulders_torso`) + overshoot/undercut pixel counts.

### Stage 2 — Targeted Region-First Repair
Edit **only** the parameter or geometry region mapped to `worst_region_id` instead of regenerating the full asset.

### Stage 3 — Multi-View Pareto Non-Regression & Auto-Rollback
After every edit, re-evaluate **all 4 views** and compare against the historical best checkpoint:
- **Accept** only if mean composite error strictly decreases **and** no individual view worsens by more than `0.015`.
- **Reject & Rollback** automatically whenever improving one view (e.g. `Front`) causes another view (e.g. `Profile`) to regress.
- Stop cleanly when `composite_err < error_threshold`, `iterations == max_iters`, or patience is exhausted.

## CLI & Studio MCP Commands
```bash
# Run full 3-stage autonomous CV-QA & export 4-view diff heatmap (.ppm) + report (.json)
flint cvqa all --dir /tmp/cv_qa_out

# Quick checkup mode
flint cvqa checkup
```
- **Studio MCP v2 Tool:** `render.cv_visual_qa` (`{"mode": "all"|"checkup"|"repair", "out_dir": "..."}`)
- **Pure-Mojo Core:** [cv_visual_qa.mojo](file:///home/user/flint-unified/src/flint/render/cv_visual_qa.mojo)
