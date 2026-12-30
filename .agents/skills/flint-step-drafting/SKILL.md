---
name: flint-step-drafting
description: Pure-Mojo STEP-to-Three-View engineering drafting workflow (`flint.procedural.step_three_view`, `flint threeview`, MCP `cad.step_three_view`). Converts STEP solids into dual `quote` (machining RFQ) or `professional` (GB/T 4458.4-2003 First-Angle + axial `A-A` bore section) A3 editable `.dxf`/`.svg` drawings with SHA-256 model hashing, collision-checked Sheet-2 supplement routing, edge-handle associative dimensioning, and `review.json` engineering audit reports.
---

# Flint STEP-to-Three-View Engineering Drafting (`flint-step-drafting`)

Use this skill whenever an engineer or agent needs to turn a 3D `STEP` solid into an editable, standards-compliant 2D mechanical drawing without manual CAD tracing.

## Two Purpose-Built Workflows

### 1. Machining Quote Workflow (`quote`)
Best for rapid RFQ, CAM quoting, and purchasing handoff:
- Computes exact net volume ($V\text{ in mm}^3$), bounding stock blank volume, and Material Removal Ratio (`MRR %`).
- Summarizes hole counts (`4xØ6.50`), keyway slots, and envelope dimensions (`Ø63.00`, `3.00`, `1.93`, `(4.93)`).

### 2. Professional Drafting Workflow (`professional` — GB/T 4458.4-2003)
Best for shop-floor & formal mechanical drawing review:
- **First-Angle Projection (`第一角投影`, A3 `420 x 297 mm`, scale `1:2`):** Aligned `Front` (`主视图`), `Left` (`左视图` right of Front), `Top` (`俯视图` below Front), plus an **axial `A-A` bore section** retaining visible rear edges and 45° solid-only hatching.
- **GB/T Styling & Precision:** `0.50 mm` thick visible outlines, `0.25 mm` thin hidden/hatch/dim lines, `4.00 mm` arrowheads, 2-decimal half-up rounding, and a bottom-right title block embedding exact **FIPS 180-4 SHA-256** source STEP hash + net volume.
- **Collision Guard & Sheet-2 Supplement Routing:** Automatically resolves overlapping callouts by routing secondary details (`2xR1.50`, keyway detail) to `supplement.svg` so Sheet 1 has `0` overlaps.
- **Independent DXF Readback & `review.json`:** Re-parses exported ASCII `.dxf` bytes independently and outputs `review.json` (`draft_state`, `gap_count`, `unplaced_count`, `derived_count`, `manual_review_required = true`, `next_action`).

## Associative Edge-Handle Dimensioning
Query stable handles (`E_FRONT_001`..`E_SEC_AA_006`) via `extract_projection_edges` and verify spans with `attach_associative_dimension` (unknown handles are rejected safely).

## CLI & Studio MCP Commands
```bash
# Full Professional GB/T First-Angle A3 drawing + DXF + SVG + Sheet-2 supplement + review.json
flint threeview professional --dir /tmp/three_view_out

# Machining Quote workflow
flint threeview quote --dir /tmp/three_view_quote
```
- **Studio MCP v2 Tool:** `cad.step_three_view` (`{"mode": "quote"|"professional"|"all", "out_dir": "..."}`)
- **Pure-Mojo Core:** [step_three_view.mojo](file:///home/user/flint-unified/src/flint/procedural/step_three_view.mojo)
