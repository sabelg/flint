---
name: flint-saturncad
description: Evidence-driven 2D CAD drafting and independent Objective Quality Assurance (OQA) for editable ASCII `.DXF` and Vector `.PDF` 1.4 engineering drawings in Flint Engine v6 (`flint.procedural.saturn_drafting`). Use when generating or auditing dimensioned mechanical, architectural, civil, structural, or landscape drawings with mixed-unit fidelity, aligned dimension chains, hatch collision avoidance, and SHA-256 readback verification.
---

# Flint SaturnCAD — Evidence-Driven 2D Engineering Drafting & OQA

Core principle: **Don't just draw — verify from exported bytes.** Hard errors cannot be offset by high scores, and missing readback evidence remains unverified.

## 1. Native CLI & MCP Workflow
```bash
# Generate constrained stepped shaft / bossed flange DXF + Vector PDF 1.4
./build/flint-cad-v6 saturn-draft

# Run independent DXF/PDF readback OQA (mixed-unit fidelity, 16-span chain alignment, tamper gate, SHA-256)
./build/flint-cad-v6 saturn-oqa
```

## 2. Mandatory OQA Hard-Error Gates
Every delivered 2D drawing MUST pass `saturn_oqa_verify_bytes(dxf_text, pdf_bytes)` with `verdict == "PASS"` and `hard_errors == 0`:
1. **Dimension Fidelity (`dim_reading_mismatches == 0`)**: Re-parse every `DIMENSION` entity from the exported `.DXF` bytes and verify `|dist(witness1, witness2) * unit_factor - displayed_label| < 0.05 mm` — including mixed-unit sheets (e.g., `0.20 m × 0.10 m` modeled in meters displaying `200.00 mm` and `100.00 mm`).
2. **Constrained Dimension Chains (`chain_tier_jumps == 0`)**: Run `saturn_layout_dimensions(sheet)` before exporting so every multi-span chain shares a single clean tier height and overall spans stack neatly on an outer tier.
3. **Hatch & Text Legibility (`text_hatch_overlaps == 0`)**: Ensure zero dimension text boxes overlap `ANSI31` cross-hatch regions or part outlines.
4. **Sheet Ink-Bounds (`ink_out_of_bounds == 0`)**: All lines, circles, and views stay strictly within the ISO/GB `A4`/`A3`/`A2`/`A1` printable margin.
5. **Vector PDF & Tamper-Evident Hashes**: Confirm valid `%PDF-1.4` / `xref` / `%%EOF` structure and record `dxf_sha256` & `pdf_sha256` in the delivery summary.
