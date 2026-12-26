# Architectural Practice & Governance Rules (`flint-arch-studio`)

*Adapted from MIT-licensed [AlpacaLabsLLC/skills-for-architects](https://github.com/AlpacaLabsLLC/skills-for-architects) (`rules/`), tailored for Flint Engine's Pure-Mojo CAD, Floorplan, and Scan-to-CAD workflows.*

## 1. Units & Measurements
- State units explicitly on every dimension, area, and volume (`m`, `mm`, `m²`, `m³`; optionally dual-annotated in `ft` / `sf` when requested).
- Flint world coordinates are **right-handed Y-up metres**; STEP AP214 defaults to **millimetres Z-up**; DXF exports are **millimetres**.
- Never fabricate unmeasured geometry or round away code-minimum clearances.

## 2. Requirements Before Modeling
- Declare governing constraints (lot dimensions, setbacks, sky-exposure stepbacks, max height, FAR, min ceiling height, ADA clear door width, target room areas) with their **source or code citation** before generating or accepting massing/floorplans.
- Run `arch.verify_requirements` after modeling and report any failed check verbatim rather than silently adjusting criteria.

## 3. CSI MasterFormat Formatting
- Classify BOM takeoff line items using CSI MasterFormat 6-digit division groups (`03 00 00 Concrete`, `05 00 00 Metals`, `06 00 00 Wood/Composites`, `08 00 00 Openings`, `09 00 00 Finishes`, `12 00 00 Furnishings`).
- Every modeled instance must appear in **exactly one** BOM line (`accounted_instances == total_instances`).
- Always report unmodeled assemblies (fasteners, sealants, MEP rough-ins, hardware) in an explicit `unmodeled_items` section.

## 4. Code Citations & Professional Disclaimer
- Cite the specific code/table basis used for preliminary calculations (e.g., `IBC Table 1004.5`, `IBC 1005.3`, `IBC 1006.2.1`, `IBC 1208.2`, `ADA 404.2.3`).
- Preserve the mandatory professional-review notice on all zoning, occupancy, code, and quantity outputs:
  > *FOR PRELIMINARY DESIGN AND COORDINATION ONLY: Zoning, building-code, occupancy, and quantity outputs require independent verification and sign-off by a licensed architect or engineer of record for the governing jurisdiction.*

## 5. Attribution (MIT License)
Workflow concepts and practice rules in `.agents/skills/flint-arch-studio/` are adapted from `AlpacaLabsLLC/skills-for-architects` under the MIT License. All Pure-Mojo code in `src/flint/` is clean-room Apache-2.0.
