#!/usr/bin/env python3
"""Flint v6 Zero-Dependency 4-Tool CAD MCP Server (`tools/flint_cad_mcp.py`).

Ultra-compact Forma-style JSON-RPC 2.0 Model Context Protocol (MCP) server
exposing exactly 4 high-leverage CAD tools over stdio:
  1. `eval`    — Evaluate Forma-Pipe or build123d CAD scripts via Pure-Mojo WASM
                 (`examples/flint_forma123/flint_forma123.wasm` + `node`) with
                 a deterministic pure-Python geometry fallback, returning compact
                 craftsmanship lint metrics (`tris`, `parts`, `genus`, `watertight`,
                 `contacts`, `eval_ms`) with 0-token clean lint.
  2. `inspect` — Return bounding box, volume, surface area, Euler genus, pairwise
                 3D contact graph (`INTERSECTING`/`CONTACT`/`NEAR_GAP`/`DISJOINT`),
                 and optional 2D cross-section area/segments at `y_cut`.
  3. `tx`      — Transactional workspace snapshots (`begin`, `commit`, `rollback`,
                 `status`) with a multi-level undo stack.
  4. `export`  — Batched export to `.glb` (glTF 2.0), `.step` (ISO 10303-21 AP242 +
                 `STYLED_ITEM` + PMI), `.stl`, `.obj`, and `.svg` blueprint.

Usage:
  python3 tools/flint_cad_mcp.py              # Run JSON-RPC 2.0 MCP server on stdio
  python3 tools/flint_cad_mcp.py --self-test  # Run full 4-tool MCP verification suite
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WASM_PATH = REPO_ROOT / "examples" / "flint_forma123" / "flint_forma123.wasm"

CONTACT_NAMES = ("INTERSECTING", "CONTACT", "NEAR_GAP", "DISJOINT")

PRESET_META = [
    {"id": 0, "name": "Steel Flange Plate", "parts": ["Flange Plate", "Machined Collar", "Hex Bolt #1", "Hex Bolt #2", "Hex Bolt #3", "Hex Bolt #4", "Hex Bolt #5", "Hex Bolt #6"]},
    {"id": 1, "name": "build123d Slotted Bracket", "parts": ["Hull Bracket", "Mount Wall", "Brass Bushing"]},
    {"id": 2, "name": "Titanium Threaded Bolt", "parts": ["Titanium Bolt", "Bronze Hex Nut"]},
    {"id": 3, "name": "Copper Loft Duct", "parts": ["Square Base Flange", "Copper Loft Shell", "Outlet Collar"]},
    {"id": 4, "name": "Revolved Brass Pulley", "parts": ["V-Belt Pulley", "Drive Shaft"]},
    {"id": 5, "name": "Beveled Enclosure", "parts": ["Aluminum Shell", "PCB Standoffs", "Removable Lid"]},
    {"id": 6, "name": "G2 Rolling-Ball + Gregory Block", "parts": ["G2 Gregory Block", "Calibration Puck"]},
    {"id": 7, "name": "Trimmed NURBS Saddle + SSI", "parts": ["Bicubic NURBS Saddle", "Analytic Cylinder"]},
]

# Ultra-compact 4-tool MCP schema (Forma idiom)
MCP_TOOLS = [
    {
        "name": "eval",
        "description": "Evaluate a Forma-Pipe or build123d CAD script, updating workspace state and returning compact craftsmanship lint metrics (0-token clean lint).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Forma-Pipe or build123d CAD script source."},
                "preset_id": {"type": "integer", "minimum": 0, "maximum": 7, "description": "Optional explicit preset override (0..7)."},
                "p0": {"type": "number", "description": "Primary width/size scale (0.5..2.0)."},
                "p1": {"type": "number", "description": "Height/extrusion scale (0.5..2.0)."},
                "p2": {"type": "number", "description": "Bore/wall/fillet parameter (0.5..2.0)."},
                "p3": {"type": "number", "description": "Hole/turn/segment count (3..12)."},
                "y_cut": {"type": "number", "minimum": 0.05, "maximum": 0.95, "description": "Normalized Y section height (0.05..0.95)."},
                "gap_mm": {"type": "number", "description": "Mating clearance/interference offset in mm."},
            },
            "required": ["code"],
        },
    },
    {
        "name": "inspect",
        "description": "Inspect current CAD model: bounding box, volume, Euler genus, pairwise contact graph (INTERSECTING/CONTACT/NEAR_GAP/DISJOINT), and optional 2D section area at y_cut.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "y_cut": {"type": "number", "minimum": 0.05, "maximum": 0.95, "description": "Optional normalized Y section height (0.05..0.95)."},
            },
        },
    },
    {
        "name": "tx",
        "description": "Transactional snapshot manager with multi-level undo stack (begin, commit, rollback, status).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["begin", "commit", "rollback", "status"]},
                "label": {"type": "string", "description": "Optional label for begin."},
                "steps": {"type": "integer", "minimum": 1, "description": "Optional rollback depth (default 1)."},
            },
            "required": ["action"],
        },
    },
    {
        "name": "export",
        "description": "Batch export current CAD model to .glb, .step (ISO 10303-21 AP242 + STYLED_ITEM + PMI), .stl, .obj, and .svg blueprint.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "formats": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["glb", "step", "stl", "obj", "svg"]},
                    "description": "Formats to export (default: all 5).",
                },
                "out_dir": {"type": "string", "description": "Output directory path."},
                "prefix": {"type": "string", "description": "Output filename prefix (default: flint_cad)."},
            },
        },
    },
]

_NODE_WASM_RUNNER = r"""
const fs = require("fs");
const [wasmPath, presetId, p0, p1, p2, p3, yCut, gapMm, includeMesh] = process.argv.slice(1);
const raw = fs.readFileSync(wasmPath);
const mathEnv = {
  sinf: Math.sin, cosf: Math.cos, tanf: Math.tan, asinf: Math.asin, acosf: Math.acos,
  atanf: Math.atan, atan2f: Math.atan2, sqrtf: Math.sqrt, expf: Math.exp, logf: Math.log,
  powf: Math.pow, floorf: Math.floor, ceilf: Math.ceil, roundf: Math.round, fabsf: Math.abs,
  fminf: Math.min, fmaxf: Math.max, fmaf: (a, b, c) => a * b + c, fmodf: (a, b) => a % b,
};
WebAssembly.instantiate(raw, { env: mathEnv }).then(({ instance }) => {
  const w = instance.exports;
  const sz = w.cad_state_size();
  const hb = w.__heap_base ? w.__heap_base.value : 65536;
  const ptr = (hb + 15) & ~15;
  const need = ptr + sz + 65536;
  if (need > w.memory.buffer.byteLength) {
    w.memory.grow(Math.ceil((need - w.memory.buffer.byteLength) / 65536));
  }
  const t0 = performance.now();
  w.cad_set_params(ptr, +presetId, +p0, +p1, +p2, +p3, +yCut, +gapMm);
  const evalMs = performance.now() - t0;

  const vCnt = w.cad_get_vert_count(ptr);
  const tCnt = w.cad_get_tri_count(ptr);
  const pCnt = w.cad_get_part_count(ptr);
  const sCnt = w.cad_get_sec_seg_count(ptr);
  const buf = w.memory.buffer;

  const maxParts = 16;
  const aabbsF32 = new Float32Array(buf, w.cad_aabbs_ptr(ptr), maxParts * 6);
  const cDist = new Float32Array(buf, w.cad_contact_dist_ptr(ptr), maxParts * maxParts);
  const cState = new Int32Array(buf, w.cad_contact_state_ptr(ptr), maxParts * maxParts);

  const partAabbs = [];
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < pCnt; i++) {
    const o = i * 6;
    const b = [aabbsF32[o], aabbsF32[o+1], aabbsF32[o+2], aabbsF32[o+3], aabbsF32[o+4], aabbsF32[o+5]];
    partAabbs.push(b);
    if (b[0] < minX) minX = b[0];
    if (b[1] < minY) minY = b[1];
    if (b[2] < minZ) minZ = b[2];
    if (b[3] > maxX) maxX = b[3];
    if (b[4] > maxY) maxY = b[4];
    if (b[5] > maxZ) maxZ = b[5];
  }
  if (!Number.isFinite(minX)) { minX = minY = minZ = maxX = maxY = maxZ = 0; }

  const contacts = [];
  const names = ["INTERSECTING", "CONTACT", "NEAR_GAP", "DISJOINT"];
  for (let i = 0; i < pCnt; i++) {
    for (let j = i + 1; j < pCnt; j++) {
      const idx = i * maxParts + j;
      const st = cState[idx];
      contacts.push({
        a: i,
        b: j,
        state: names[st] || "DISJOINT",
        dist_mm: +Number(cDist[idx]).toFixed(3),
      });
    }
  }

  const out = {
    backend: "wasm",
    verts_count: vCnt,
    tris: tCnt,
    parts: pCnt,
    watertight: !!w.cad_get_watertight(ptr),
    genus: w.cad_get_genus(ptr),
    volume_cm3: +Number(w.cad_get_volume_cm3(ptr)).toFixed(4),
    area_cm2: +Number(w.cad_get_area_cm2(ptr)).toFixed(4),
    sec_area_cm2: +Number(w.cad_get_sec_area_cm2(ptr)).toFixed(4),
    sec_seg_count: sCnt,
    y_cut_world: +Number(w.cad_get_y_cut(ptr)).toFixed(5),
    bbox: {
      min_mm: [+(minX * 100).toFixed(3), +(minY * 100).toFixed(3), +(minZ * 100).toFixed(3)],
      max_mm: [+(maxX * 100).toFixed(3), +(maxY * 100).toFixed(3), +(maxZ * 100).toFixed(3)],
      size_mm: [
        +(w.cad_get_bbox_dim(ptr, 0) * 100).toFixed(3),
        +(w.cad_get_bbox_dim(ptr, 1) * 100).toFixed(3),
        +(w.cad_get_bbox_dim(ptr, 2) * 100).toFixed(3),
      ],
    },
    part_aabbs: partAabbs,
    contacts,
    eval_ms: +evalMs.toFixed(3),
  };

  if (includeMesh === "1") {
    const vf = new Float32Array(buf, w.cad_verts_ptr(ptr), vCnt * 12);
    const sf = new Float32Array(buf, w.cad_sec_segs_ptr(ptr), sCnt * 4);
    out.verts_b64 = Buffer.from(vf.buffer, vf.byteOffset, vf.byteLength).toString("base64");
    out.sec_segs = Array.from(sf);
  }
  process.stdout.write(JSON.stringify(out));
}).catch((err) => {
  process.stderr.write(String(err));
  process.exit(1);
});
"""


def parse_cad_script(code: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract syntax dialect, preset ID, and parametric controls from Forma-Pipe or build123d code."""
    ov = overrides or {}
    low = code.lower()
    is_b123 = any(
        tok in code
        for tok in ("RectangleRounded", "JernArc", "PolarLine", "RegularPolygon", "GridLocations", "Pos(", "extrude(", "SCurveLaw", "NurbsSurface")
    )
    syntax = "build123d" if is_b123 else "forma"

    if "preset_id" in ov and ov["preset_id"] is not None:
        preset_id = max(0, min(7, int(ov["preset_id"])))
    elif any(k in low for k in ("nurbs_saddle", "trim_ssi", "nurbssurface")):
        preset_id = 7
    elif any(k in low for k in ("fillet_g2", "gregory", "scurvelaw")):
        preset_id = 6
    elif any(k in low for k in ("standoff", "enclosure", "gridlocations", 'open="top"')):
        preset_id = 5
    elif any(k in low for k in ("pulley", "revolve", "groove_v")):
        preset_id = 4
    elif any(k in low for k in ("duct", "loft")):
        preset_id = 3
    elif any(k in low for k in ("flange", "rectanglerounded", "pattern_bolts")):
        preset_id = 0
    elif any(k in low for k in ("hex_prism", "sweep_helix", "thread(")) or re.search(r"\bbolt\b", low):
        preset_id = 2
    elif any(k in low for k in ("bracket", "jernarc", "hull_arc", "make_hull")):
        preset_id = 1
    else:
        preset_id = 0

    p0 = 1.0
    p1 = 1.0
    p2 = 1.0
    p3 = 6.0 if preset_id == 2 else 4.0
    y_cut = 0.50
    gap_mm = 0.0

    m_gap = re.search(r"(?:gap|offset)\s*=\s*(-?\d+(?:\.\d+)?)", code, re.IGNORECASE)
    if m_gap:
        gap_mm = max(-10.0, min(40.0, float(m_gap.group(1))))

    m_p3 = re.search(r"(?:turns|pattern_bolts)\s*=?\s*\(?(\d+)", code, re.IGNORECASE)
    if m_p3:
        p3 = float(max(3, min(12, int(m_p3.group(1)))))

    m_y = re.search(r"y\s*=\s*(\d+(?:\.\d+)?)%", code, re.IGNORECASE)
    if m_y:
        y_cut = max(0.05, min(0.95, float(m_y.group(1)) / 100.0))

    if "p0" in ov and ov["p0"] is not None:
        p0 = max(0.4, min(2.5, float(ov["p0"])))
    if "p1" in ov and ov["p1"] is not None:
        p1 = max(0.4, min(2.5, float(ov["p1"])))
    if "p2" in ov and ov["p2"] is not None:
        p2 = max(0.4, min(2.5, float(ov["p2"])))
    if "p3" in ov and ov["p3"] is not None:
        p3 = max(3.0, min(12.0, float(ov["p3"])))
    if "y_cut" in ov and ov["y_cut"] is not None:
        y_cut = max(0.05, min(0.95, float(ov["y_cut"])))
    if "gap_mm" in ov and ov["gap_mm"] is not None:
        gap_mm = max(-10.0, min(40.0, float(ov["gap_mm"])))

    return {
        "syntax": syntax,
        "preset_id": preset_id,
        "p0": p0,
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "y_cut": y_cut,
        "gap_mm": gap_mm,
    }


def _box_tris_12f(
    x0: float, y0: float, z0: float, x1: float, y1: float, z1: float,
    rgb: tuple[float, float, float], met: float, rough: float, pid: int,
) -> list[float]:
    """Generate a watertight 12-triangle axis-aligned box in 12-float-per-vertex format."""
    faces = [
        # (nrm, 4 corners CCW)
        ((0, 0, 1), ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))),
        ((0, 0, -1), ((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0))),
        ((1, 0, 0), ((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1))),
        ((-1, 0, 0), ((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0))),
        ((0, 1, 0), ((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0))),
        ((0, -1, 0), ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))),
    ]
    out: list[float] = []
    r, g, b = rgb
    for (nx, ny, nz), (c0, c1, c2, c3) in faces:
        for tri in ((c0, c1, c2), (c0, c2, c3)):
            for vx, vy, vz in tri:
                out.extend((vx, vy, vz, float(nx), float(ny), float(nz), r, g, b, met, rough, float(pid)))
    return out


def _aabb_contact_mm(a: list[float], b: list[float]) -> tuple[str, float]:
    """Classify pairwise 3D AABB clearance in mm (world units = 100 mm)."""
    dx = max(0.0, max(a[0] - b[3], b[0] - a[3]))
    dy = max(0.0, max(a[1] - b[4], b[1] - a[4]))
    dz = max(0.0, max(a[2] - b[5], b[2] - a[5]))
    sep_mm = math.sqrt(dx * dx + dy * dy + dz * dz) * 100.0
    if sep_mm > 0.0:
        if sep_mm <= 0.15:
            return ("CONTACT", round(sep_mm, 3))
        if sep_mm <= 5.0:
            return ("NEAR_GAP", round(sep_mm, 3))
        return ("DISJOINT", round(sep_mm, 3))
    ox = min(a[3], b[3]) - max(a[0], b[0])
    oy = min(a[4], b[4]) - max(a[1], b[1])
    oz = min(a[5], b[5]) - max(a[2], b[2])
    pen_mm = min(ox, oy, oz) * 100.0
    if pen_mm > 0.25:
        return ("INTERSECTING", round(-pen_mm, 3))
    return ("CONTACT", 0.0)


def eval_pure_python(params: dict[str, Any], include_mesh: bool = False) -> dict[str, Any]:
    """Deterministic pure-Python fallback CAD evaluator (watertight 2-part B-Rep assembly)."""
    t0 = time.perf_counter()
    p0 = float(params["p0"])
    p1 = float(params["p1"])
    p2 = float(params["p2"])
    y_cut = float(params["y_cut"])
    gap_mm = float(params["gap_mm"])

    # World unit = 100 mm (matching flint_forma123_wasm.mojo)
    w = 2.0 * p0
    d = 1.2 * p0
    h0 = 0.42 * p1
    gap_w = gap_mm / 100.0
    cw = 0.84 * p2
    ch = 0.45 * p1

    aabb0 = [-w, 0.0, -d, w, h0, d]
    aabb1 = [-cw, h0 + gap_w, -cw, cw, h0 + gap_w + ch, cw]
    part_aabbs = [aabb0, aabb1]

    min_x = min(aabb0[0], aabb1[0])
    min_y = min(aabb0[1], aabb1[1])
    min_z = min(aabb0[2], aabb1[2])
    max_x = max(aabb0[3], aabb1[3])
    max_y = max(aabb0[4], aabb1[4])
    max_z = max(aabb0[5], aabb1[5])

    # Exact volume & surface area in cm^3 / cm^2 (1 world unit = 10 cm)
    vol0 = (2 * w) * h0 * (2 * d) * 1000.0
    vol1 = (2 * cw) * ch * (2 * cw) * 1000.0
    area0 = 2.0 * ((2 * w) * h0 + (2 * w) * (2 * d) + h0 * (2 * d)) * 100.0
    area1 = 2.0 * ((2 * cw) * ch + (2 * cw) * (2 * cw) + ch * (2 * cw)) * 100.0

    y_world = min_y + y_cut * (max_y - min_y)
    sec_segs: list[float] = []
    sec_area_cm2 = 0.0
    for bb in part_aabbs:
        if bb[1] <= y_world <= bb[4]:
            x0, z0, x1, z1 = bb[0], bb[2], bb[3], bb[5]
            sec_segs.extend((x0, z0, x1, z0, x1, z0, x1, z1, x1, z1, x0, z1, x0, z1, x0, z0))
            sec_area_cm2 += (x1 - x0) * (z1 - z0) * 100.0

    st, dist_mm = _aabb_contact_mm(aabb0, aabb1)
    contacts = [{"a": 0, "b": 1, "state": st, "dist_mm": dist_mm}]

    verts_list: list[float] = []
    if include_mesh:
        verts_list.extend(_box_tris_12f(*aabb0, (0.62, 0.72, 0.86), 0.88, 0.24, 0))
        verts_list.extend(_box_tris_12f(*aabb1, (0.85, 0.68, 0.32), 0.90, 0.22, 1))

    eval_ms = (time.perf_counter() - t0) * 1000.0
    res: dict[str, Any] = {
        "backend": "python-fallback",
        "verts_count": 72,
        "tris": 24,
        "parts": 2,
        "watertight": True,
        "genus": 0,
        "volume_cm3": round(vol0 + vol1, 4),
        "area_cm2": round(area0 + area1, 4),
        "sec_area_cm2": round(sec_area_cm2, 4),
        "sec_seg_count": len(sec_segs) // 4,
        "y_cut_world": round(y_world, 5),
        "bbox": {
            "min_mm": [round(min_x * 100, 3), round(min_y * 100, 3), round(min_z * 100, 3)],
            "max_mm": [round(max_x * 100, 3), round(max_y * 100, 3), round(max_z * 100, 3)],
            "size_mm": [round((max_x - min_x) * 100, 3), round((max_y - min_y) * 100, 3), round((max_z - min_z) * 100, 3)],
        },
        "part_aabbs": part_aabbs,
        "contacts": contacts,
        "eval_ms": round(eval_ms, 3),
    }
    if include_mesh:
        res["verts_floats"] = verts_list
        res["sec_segs"] = sec_segs
    return res


def eval_geometry(params: dict[str, Any], include_mesh: bool = False, force_fallback: bool = False) -> dict[str, Any]:
    """Evaluate CAD parameters using Node + Pure-Mojo WASM when available, else Python fallback."""
    node_bin = None if force_fallback else shutil.which("node")
    if node_bin and WASM_PATH.is_file():
        cmd = [
            node_bin,
            "-e",
            _NODE_WASM_RUNNER,
            str(WASM_PATH),
            str(int(params["preset_id"])),
            str(float(params["p0"])),
            str(float(params["p1"])),
            str(float(params["p2"])),
            str(float(params["p3"])),
            str(float(params["y_cut"])),
            str(float(params["gap_mm"])),
            "1" if include_mesh else "0",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=15)
            data = json.loads(proc.stdout)
            if include_mesh and "verts_b64" in data:
                import base64
                raw_bytes = base64.b64decode(data.pop("verts_b64"))
                n_floats = len(raw_bytes) // 4
                data["verts_floats"] = list(struct.unpack(f"<{n_floats}f", raw_bytes))
            return data
        except Exception:
            pass
    return eval_pure_python(params, include_mesh=include_mesh)


# ============================================================================
# Exporters: GLB (glTF 2.0), STEP AP242 + STYLED_ITEM + PMI, STL, OBJ, SVG
# ============================================================================


def _write_glb(path: Path, verts: list[float], name: str) -> int:
    v_cnt = len(verts) // 12
    pos = bytearray(v_cnt * 12)
    nrm = bytearray(v_cnt * 12)
    col = bytearray(v_cnt * 12)
    min_v = [float("inf"), float("inf"), float("inf")]
    max_v = [float("-inf"), float("-inf"), float("-inf")]
    for i in range(v_cnt):
        o = i * 12
        x, y, z = verts[o], verts[o + 1], verts[o + 2]
        struct.pack_into("<3f", pos, i * 12, x, y, z)
        struct.pack_into("<3f", nrm, i * 12, verts[o + 3], verts[o + 4], verts[o + 5])
        struct.pack_into("<3f", col, i * 12, verts[o + 6], verts[o + 7], verts[o + 8])
        if x < min_v[0]: min_v[0] = x
        if y < min_v[1]: min_v[1] = y
        if z < min_v[2]: min_v[2] = z
        if x > max_v[0]: max_v[0] = x
        if y > max_v[1]: max_v[1] = y
        if z > max_v[2]: max_v[2] = z
    if v_cnt == 0:
        min_v = [0.0, 0.0, 0.0]
        max_v = [0.0, 0.0, 0.0]

    bin_body = bytes(pos) + bytes(nrm) + bytes(col)
    bin_pad = (4 - (len(bin_body) % 4)) % 4
    bin_chunk = bin_body + (b"\x00" * bin_pad)

    gltf = {
        "asset": {"version": "2.0", "generator": "Flint v6 CAD MCP"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "materials": [{"pbrMetallicRoughness": {"metallicFactor": 0.85, "roughnessFactor": 0.25}}],
        "meshes": [{"primitives": [{"mode": 4, "material": 0, "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}}]}],
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos), "byteLength": len(nrm), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos) + len(nrm), "byteLength": len(col), "target": 34962},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": v_cnt, "type": "VEC3", "min": min_v, "max": max_v},
            {"bufferView": 1, "componentType": 5126, "count": v_cnt, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": v_cnt, "type": "VEC3"},
        ],
    }
    json_raw = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_raw) % 4)) % 4
    json_chunk = json_raw + (b" " * json_pad)

    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    header = struct.pack("<3I", 0x46546C67, 2, total_len)
    j_hdr = struct.pack("<2I", len(json_chunk), 0x4E4F534A)
    b_hdr = struct.pack("<2I", len(bin_chunk), 0x004E4942)
    payload = header + j_hdr + json_chunk + b_hdr + bin_chunk
    path.write_bytes(payload)
    return len(payload)


def _write_step_ap242(path: Path, verts: list[float], name: str, bbox_mm: list[float]) -> int:
    v_cnt = len(verts) // 12
    safe = re.sub(r"[^A-Za-z0-9_]", "_", name)
    bw = bbox_mm[0] if bbox_mm else 0.0
    lines = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('Flint v6 CAD MCP ISO 10303-21 AP242 + STYLED_ITEM + PMI'),'2;1');",
        f"FILE_NAME('{safe}_ap242.step','2026-12-24',('Flint Engine'),('Flint v6 CAD MCP'),'','','');",
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));",
        "ENDSEC;",
        "DATA;",
        "#1=APPLICATION_CONTEXT('managed model based 3d engineering');",
        "#2=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');",
        f"#3=PRODUCT('{safe}','{safe}','',());",
        "#4=COLOUR_RGB('PartAlbedo',0.620000,0.720000,0.860000);",
        "#5=FILL_AREA_STYLE_COLOUR('SurfaceFill',#4);",
        "#6=FILL_AREA_STYLE('FillStyle',(#5));",
        "#7=SURFACE_STYLE_FILL_AREA(#6);",
        "#8=SURFACE_SIDE_STYLE('SideStyle',(#7));",
        "#9=SURFACE_STYLE_USAGE(.BOTH.,#8);",
    ]
    eid = 20
    face_ids: list[str] = []
    for t in range(0, v_cnt - 2, 3):
        o0, o1, o2 = t * 12, (t + 1) * 12, (t + 2) * 12
        p0, p1, p2, lp, fb, af = eid, eid + 1, eid + 2, eid + 3, eid + 4, eid + 5
        eid += 6
        lines.append(f"#{p0}=CARTESIAN_POINT('',({verts[o0]*100:.6f},{verts[o0+2]*100:.6f},{verts[o0+1]*100:.6f}));")
        lines.append(f"#{p1}=CARTESIAN_POINT('',({verts[o1]*100:.6f},{verts[o1+2]*100:.6f},{verts[o1+1]*100:.6f}));")
        lines.append(f"#{p2}=CARTESIAN_POINT('',({verts[o2]*100:.6f},{verts[o2+2]*100:.6f},{verts[o2+1]*100:.6f}));")
        lines.append(f"#{lp}=POLY_LOOP('',(#{p0},#{p1},#{p2}));")
        lines.append(f"#{fb}=FACE_OUTER_BOUND('',#${lp},.T.);".replace("#$", "#"))
        lines.append(f"#{af}=FACE_SURFACE('',(#{fb}),$,.T.);")
        face_ids.append(f"#{af}")
    sh, br, st, df, dm, fl = eid, eid + 1, eid + 2, eid + 3, eid + 4, eid + 5
    lines.append(f"#{sh}=CLOSED_SHELL('',({','.join(face_ids)}));")
    lines.append(f"#{br}=FACETED_BREP('{safe}',#{sh});")
    lines.append(f"#{st}=STYLED_ITEM('PartStyle',(#9),#{br});")
    lines.append(f"#{df}=DATUM_FEATURE('A','Primary Datum Plane',#{br},.T.);")
    lines.append(f"#{dm}=DIMENSIONAL_SIZE(#{br},'EnvelopeWidth={bw:.3f}mm +/-0.05mm');")
    lines.append(f"#{fl}=FLATNESS_TOLERANCE('DatumA_Flatness','0.02mm',$,#{br});")
    lines.append("ENDSEC;")
    lines.append("END-ISO-10303-21;")
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def _write_stl(path: Path, verts: list[float], name: str) -> int:
    v_cnt = len(verts) // 12
    safe = re.sub(r"[^A-Za-z0-9_]", "_", name)
    lines = [f"solid {safe}"]
    for t in range(0, v_cnt - 2, 3):
        o0, o1, o2 = t * 12, (t + 1) * 12, (t + 2) * 12
        lines.append(f"  facet normal {verts[o0+3]:.5f} {verts[o0+4]:.5f} {verts[o0+5]:.5f}")
        lines.append("    outer loop")
        lines.append(f"      vertex {verts[o0]*100:.4f} {verts[o0+1]*100:.4f} {verts[o0+2]*100:.4f}")
        lines.append(f"      vertex {verts[o1]*100:.4f} {verts[o1+1]*100:.4f} {verts[o1+2]*100:.4f}")
        lines.append(f"      vertex {verts[o2]*100:.4f} {verts[o2+1]*100:.4f} {verts[o2+2]*100:.4f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {safe}")
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def _write_obj(path: Path, verts: list[float], name: str) -> int:
    v_cnt = len(verts) // 12
    lines = [f"# Flint v6 CAD MCP Wavefront OBJ ({name})"]
    for i in range(v_cnt):
        o = i * 12
        lines.append(f"v {verts[o]:.4f} {verts[o+1]:.4f} {verts[o+2]:.4f} {verts[o+6]:.3f} {verts[o+7]:.3f} {verts[o+8]:.3f}")
    for i in range(v_cnt):
        o = i * 12
        lines.append(f"vn {verts[o+3]:.4f} {verts[o+4]:.4f} {verts[o+5]:.4f}")
    for t in range(0, v_cnt - 2, 3):
        lines.append(f"f {t+1}//{t+1} {t+2}//{t+2} {t+3}//{t+3}")
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def _write_svg_blueprint(path: Path, state: dict[str, Any], sec_segs: list[float], name: str) -> int:
    size_mm = state["bbox"]["size_mm"]
    seg_cnt = len(sec_segs) // 4
    xs = [sec_segs[i * 4 + k] for i in range(seg_cnt) for k in (0, 2)]
    zs = [sec_segs[i * 4 + k] for i in range(seg_cnt) for k in (1, 3)]
    if xs and zs:
        span = max(0.25, max(max(xs) - min(xs), max(zs) - min(zs)))
        cx = 0.5 * (min(xs) + max(xs))
        cz = 0.5 * (min(zs) + max(zs))
    else:
        span, cx, cz = 4.0, 0.0, 0.0
    sc = 320.0 / span
    ox, oy = 420.0, 260.0
    seg_elems = []
    for i in range(seg_cnt):
        x0 = ox + (sec_segs[i * 4 + 0] - cx) * sc
        y0 = oy - (sec_segs[i * 4 + 1] - cz) * sc
        x1 = ox + (sec_segs[i * 4 + 2] - cx) * sc
        y1 = oy - (sec_segs[i * 4 + 3] - cz) * sc
        seg_elems.append(f'  <line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}" stroke="#38bdf8" stroke-width="2.2"/>')
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 520" width="840" height="520">\n'
        '  <rect width="840" height="520" fill="#07101c"/>\n'
        '  <rect x="20" y="20" width="800" height="480" fill="none" stroke="#1e3a5f" stroke-width="1.5"/>\n'
        + "\n".join(seg_elems)
        + ("\n" if seg_elems else "")
        + f'  <text x="36" y="48" fill="#e2e8f0" font-family="monospace" font-size="14" font-weight="700">FLINT V6 BLUEPRINT :: {name}</text>\n'
        + f'  <text x="36" y="486" fill="#94a3b8" font-family="monospace" font-size="12">'
        + f'BBOX {size_mm[0]:.1f} x {size_mm[1]:.1f} x {size_mm[2]:.1f} mm | VOL {state["volume_cm3"]:.2f} cm3 | SEC {state["sec_area_cm2"]:.2f} cm2 | GENUS {state["genus"]}</text>\n'
        + "</svg>\n"
    )
    path.write_text(svg, encoding="utf-8")
    return len(svg.encode("utf-8"))


# ============================================================================
# Stateful 4-Tool CAD MCP Workspace & JSON-RPC 2.0 Server
# ============================================================================


class FlintCadMcpServer:
    """Zero-dependency stateful 4-tool CAD MCP engine (`eval`, `inspect`, `tx`, `export`)."""

    def __init__(self, force_fallback: bool = False) -> None:
        self.force_fallback = force_fallback
        self.state: dict[str, Any] | None = None
        self.tx_stack: list[dict[str, Any]] = []
        self.committed_history: list[dict[str, Any]] = []
        self.tx_counter: int = 0
        self.state_rev: int = 0

    def _compact_contacts(self, contacts: list[dict[str, Any]]) -> dict[str, int]:
        counts = {"INTERSECTING": 0, "CONTACT": 0, "NEAR_GAP": 0, "DISJOINT": 0}
        for c in contacts:
            st = c.get("state", "DISJOINT")
            if st in counts:
                counts[st] += 1
        return counts

    def tool_eval(self, args: dict[str, Any]) -> dict[str, Any]:
        code = str(args.get("code", ""))
        params = parse_cad_script(code, args)
        res = eval_geometry(params, include_mesh=False, force_fallback=self.force_fallback)
        self.state_rev += 1
        self.state = {
            "rev": self.state_rev,
            "code": code,
            "params": params,
            "metrics": res,
        }
        contact_summary = self._compact_contacts(res["contacts"])
        lint_issues: list[str] = []
        if not res["watertight"]:
            lint_issues.append("non_watertight_manifold")
        if contact_summary["INTERSECTING"] > 0:
            lint_issues.append(f"intersecting_pairs:{contact_summary['INTERSECTING']}")

        # 0-token clean lint: emit zero lint commentary when the model is clean
        out: dict[str, Any] = {
            "tris": res["tris"],
            "parts": res["parts"],
            "genus": res["genus"],
            "watertight": res["watertight"],
            "contacts": contact_summary,
            "eval_ms": res["eval_ms"],
            "backend": res["backend"],
            "ok": True,
        }
        if lint_issues:
            out["lint"] = lint_issues
        return out

    def tool_inspect(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.state is None:
            return {"ok": False, "error": "no_evaluated_model"}
        params = copy.deepcopy(self.state["params"])
        res = self.state["metrics"]
        if "y_cut" in args and args["y_cut"] is not None:
            new_y = max(0.05, min(0.95, float(args["y_cut"])))
            if abs(new_y - params["y_cut"]) > 1e-6:
                params["y_cut"] = new_y
                res = eval_geometry(params, include_mesh=False, force_fallback=self.force_fallback)

        pid = params["preset_id"]
        meta = PRESET_META[pid] if 0 <= pid < len(PRESET_META) else PRESET_META[0]
        return {
            "ok": True,
            "preset": meta["name"],
            "syntax": params["syntax"],
            "bbox": res["bbox"],
            "volume_cm3": res["volume_cm3"],
            "area_cm2": res["area_cm2"],
            "genus": res["genus"],
            "watertight": res["watertight"],
            "parts": res["parts"],
            "contacts": res["contacts"],
            "section": {
                "y_cut": params["y_cut"],
                "y_cut_world": res["y_cut_world"],
                "area_cm2": res["sec_area_cm2"],
                "segments": res["sec_seg_count"],
            },
        }

    def tool_tx(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "status"))
        if action == "begin":
            self.tx_counter += 1
            tx_id = f"tx-{self.tx_counter}"
            label = str(args.get("label", ""))
            self.tx_stack.append({
                "tx_id": tx_id,
                "label": label,
                "snapshot": copy.deepcopy(self.state),
            })
            return {
                "ok": True,
                "action": "begin",
                "tx_id": tx_id,
                "depth": len(self.tx_stack),
                "committed_rev": len(self.committed_history),
            }
        if action == "commit":
            if not self.tx_stack:
                return {"ok": False, "action": "commit", "error": "no_open_transaction", "depth": 0}
            top = self.tx_stack.pop()
            self.committed_history.append({
                "tx_id": top["tx_id"],
                "label": top["label"],
                "snapshot": copy.deepcopy(self.state),
            })
            return {
                "ok": True,
                "action": "commit",
                "tx_id": top["tx_id"],
                "depth": len(self.tx_stack),
                "committed_rev": len(self.committed_history),
            }
        if action == "rollback":
            steps = max(1, int(args.get("steps", 1)))
            if not self.tx_stack:
                return {"ok": False, "action": "rollback", "error": "no_open_transaction", "depth": 0}
            popped = None
            for _ in range(min(steps, len(self.tx_stack))):
                popped = self.tx_stack.pop()
            assert popped is not None
            self.state = copy.deepcopy(popped["snapshot"])
            return {
                "ok": True,
                "action": "rollback",
                "restored_tx_id": popped["tx_id"],
                "depth": len(self.tx_stack),
                "state_rev": self.state["rev"] if self.state else 0,
            }
        if action == "status":
            return {
                "ok": True,
                "action": "status",
                "depth": len(self.tx_stack),
                "open_txs": [t["tx_id"] for t in self.tx_stack],
                "committed_rev": len(self.committed_history),
                "has_state": self.state is not None,
                "state_rev": self.state["rev"] if self.state else 0,
            }
        return {"ok": False, "error": f"unknown_tx_action:{action}"}

    def tool_export(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.state is None:
            return {"ok": False, "error": "no_evaluated_model"}
        formats = args.get("formats") or ["glb", "step", "stl", "obj", "svg"]
        out_dir = Path(args.get("out_dir") or tempfile.mkdtemp(prefix="flint_cad_export_"))
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = re.sub(r"[^A-Za-z0-9_\-]", "_", str(args.get("prefix", "flint_cad")))

        params = self.state["params"]
        mesh_data = eval_geometry(params, include_mesh=True, force_fallback=self.force_fallback)
        verts: list[float] = mesh_data.get("verts_floats", [])
        sec_segs: list[float] = mesh_data.get("sec_segs", [])
        pid = params["preset_id"]
        meta = PRESET_META[pid] if 0 <= pid < len(PRESET_META) else PRESET_META[0]
        name = meta["name"]

        written: list[dict[str, Any]] = []
        for fmt in formats:
            f = str(fmt).lower()
            target = out_dir / f"{prefix}.{f}"
            if f == "glb":
                nbytes = _write_glb(target, verts, name)
            elif f == "step":
                nbytes = _write_step_ap242(target, verts, name, mesh_data["bbox"]["size_mm"])
            elif f == "stl":
                nbytes = _write_stl(target, verts, name)
            elif f == "obj":
                nbytes = _write_obj(target, verts, name)
            elif f == "svg":
                nbytes = _write_svg_blueprint(target, mesh_data, sec_segs, name)
            else:
                return {"ok": False, "error": f"unsupported_format:{f}"}
            written.append({"format": f, "path": str(target), "bytes": nbytes})

        return {
            "ok": True,
            "out_dir": str(out_dir),
            "count": len(written),
            "files": written,
        }

    def handle_jsonrpc(self, req: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 MCP message and return response dict (or None for notifications)."""
        method = req.get("method", "")
        req_id = req.get("id")
        params = req.get("params") or {}

        if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "flint-cad-mcp", "version": "6.0.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            dispatch = {
                "eval": self.tool_eval,
                "inspect": self.tool_inspect,
                "tx": self.tool_tx,
                "export": self.tool_export,
            }
            if tool_name not in dispatch:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                }
            res = dispatch[tool_name](tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, separators=(",", ":"))}],
                    "isError": not bool(res.get("ok", False)),
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def serve_stdio() -> None:
    """Serve JSON-RPC 2.0 MCP over stdin/stdout (supports both NDJSON and Content-Length framing)."""
    server = FlintCadMcpServer()
    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer

    while True:
        line = stdin_buf.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue

        use_cl = False
        if stripped.lower().startswith(b"content-length:"):
            use_cl = True
            cl = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stdin_buf.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            raw_body = stdin_buf.read(cl)
        else:
            raw_body = stripped

        try:
            req = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            payload = json.dumps(err, separators=(",", ":")).encode("utf-8")
            stdout_buf.write(payload + b"\n")
            stdout_buf.flush()
            continue

        resp = server.handle_jsonrpc(req)
        if resp is None:
            continue
        payload = json.dumps(resp, separators=(",", ":")).encode("utf-8")
        if use_cl:
            stdout_buf.write(f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload)
        else:
            stdout_buf.write(payload + b"\n")
        stdout_buf.flush()


def _call_mcp_tool(srv: FlintCadMcpServer, rid: int, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    resp = srv.handle_jsonrpc({
        "jsonrpc": "2.0",
        "id": rid,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })
    assert resp is not None and "result" in resp, f"MCP error: {resp}"
    return json.loads(resp["result"]["content"][0]["text"])


def run_self_test() -> int:
    """Verify full JSON-RPC 2.0 protocol + all 4 MCP tools + all 5 export formats + fallback."""
    print("=== Flint v6 4-Tool CAD MCP Server Self-Test ===")
    srv = FlintCadMcpServer()

    # 1. MCP initialize & tools/list (exact 4 tools: eval, inspect, tx, export)
    init_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "flint-cad-mcp"
    list_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert tool_names == ["eval", "inspect", "tx", "export"], f"Unexpected tools: {tool_names}"
    print(f"[PASS] MCP initialize + tools/list -> {tool_names}")

    # 2. Tool 1: eval (Forma-Pipe clean lint -> 0-token clean lint, no 'lint' key!)
    forma_code = (
        'units("mm")\n'
        'flange = box(400, 240, 42) | bevel(35, "vertical") | cut(cyl(52, 120)) | pattern_bolts(4)\n'
        'collar = cyl(84, 45) | on(flange, gap=0.0)\n'
        'section(flange, y=50%)\n'
    )
    ev1 = _call_mcp_tool(srv, 3, "eval", {"code": forma_code})
    assert ev1["ok"] is True
    assert ev1["tris"] > 0 and ev1["parts"] >= 2 and ev1["watertight"] is True
    assert "lint" not in ev1, f"Expected 0-token clean lint, got {ev1}"
    print(f"[PASS] Tool 1 eval (Forma-Pipe) -> tris={ev1['tris']} parts={ev1['parts']} genus={ev1['genus']} backend={ev1['backend']} eval_ms={ev1['eval_ms']}")

    # 3. Tool 2: inspect (bbox, volume, genus, pairwise contacts, optional y_cut section)
    insp1 = _call_mcp_tool(srv, 4, "inspect", {"y_cut": 0.35})
    assert insp1["ok"] is True
    assert insp1["volume_cm3"] > 0.0 and len(insp1["bbox"]["size_mm"]) == 3
    assert len(insp1["contacts"]) >= 1
    assert all(c["state"] in CONTACT_NAMES for c in insp1["contacts"])
    assert insp1["section"]["y_cut"] == 0.35 and insp1["section"]["area_cm2"] >= 0.0
    print(f"[PASS] Tool 2 inspect -> vol={insp1['volume_cm3']}cm3 sec={insp1['section']['area_cm2']}cm2 contacts={len(insp1['contacts'])}")

    # 4. Tool 3: tx multi-level undo stack (begin -> edit1 -> begin -> edit2 -> rollback -> rollback -> begin -> commit -> status)
    tx_b1 = _call_mcp_tool(srv, 5, "tx", {"action": "begin", "label": "try-bracket"})
    assert tx_b1["ok"] and tx_b1["depth"] == 1
    b123_code = (
        "line = Line((0, -125), (260, -125))\n"
        "line += JernArc(line @ 1, line % 1, radius=125, arc_size=180)\n"
        "part = extrude(make_hull(line.edges()), amount=90) # gap=-3.0\n"
    )
    ev2 = _call_mcp_tool(srv, 6, "eval", {"code": b123_code})
    assert ev2["ok"] and ev2["tris"] > 0
    tx_b2 = _call_mcp_tool(srv, 7, "tx", {"action": "begin", "label": "try-pulley"})
    assert tx_b2["ok"] and tx_b2["depth"] == 2
    ev3 = _call_mcp_tool(srv, 8, "eval", {"code": 'pulley = revolve([], segs=32) | groove_v(depth=47) | mat("machined_brass")'})
    assert ev3["ok"] and ev3["tris"] > 0

    # Rollback level 2 -> restores bracket (rev 2)
    tx_rb1 = _call_mcp_tool(srv, 9, "tx", {"action": "rollback"})
    assert tx_rb1["ok"] and tx_rb1["depth"] == 1 and tx_rb1["state_rev"] == 2
    # Rollback level 1 -> restores flange (rev 1)
    tx_rb2 = _call_mcp_tool(srv, 10, "tx", {"action": "rollback"})
    assert tx_rb2["ok"] and tx_rb2["depth"] == 0 and tx_rb2["state_rev"] == 1
    insp_restored = _call_mcp_tool(srv, 11, "inspect", {})
    assert insp_restored["preset"] == "Steel Flange Plate"

    # Begin + commit + status
    _ = _call_mcp_tool(srv, 12, "tx", {"action": "begin", "label": "release-v1"})
    tx_cm = _call_mcp_tool(srv, 13, "tx", {"action": "commit"})
    assert tx_cm["ok"] and tx_cm["depth"] == 0 and tx_cm["committed_rev"] == 1
    tx_st = _call_mcp_tool(srv, 14, "tx", {"action": "status"})
    assert tx_st["ok"] and tx_st["depth"] == 0 and tx_st["committed_rev"] == 1 and tx_st["has_state"] is True
    print(f"[PASS] Tool 3 tx (2-level rollback + commit + status) -> committed_rev={tx_st['committed_rev']}")

    # 5. Tool 4: batched export (.glb, .step AP242 + STYLED_ITEM + PMI, .stl, .obj, .svg)
    tmp_dir = Path(tempfile.mkdtemp(prefix="flint_cad_mcp_selftest_"))
    try:
        exp = _call_mcp_tool(srv, 15, "export", {
            "formats": ["glb", "step", "stl", "obj", "svg"],
            "out_dir": str(tmp_dir),
            "prefix": "flange_v6",
        })
        assert exp["ok"] is True and exp["count"] == 5
        by_fmt = {f["format"]: Path(f["path"]) for f in exp["files"]}

        glb_bytes = by_fmt["glb"].read_bytes()
        assert glb_bytes[:4] == b"glTF" and struct.unpack("<I", glb_bytes[4:8])[0] == 2

        step_txt = by_fmt["step"].read_text(encoding="utf-8")
        assert "ISO-10303-21;" in step_txt
        assert "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF" in step_txt
        assert "STYLED_ITEM" in step_txt
        assert "DIMENSIONAL_SIZE" in step_txt and "FLATNESS_TOLERANCE" in step_txt and "DATUM_FEATURE" in step_txt

        stl_txt = by_fmt["stl"].read_text(encoding="utf-8")
        assert stl_txt.startswith("solid ") and "facet normal" in stl_txt and "endsolid" in stl_txt

        obj_txt = by_fmt["obj"].read_text(encoding="utf-8")
        assert "\nv " in obj_txt and "\nvn " in obj_txt and "\nf " in obj_txt

        svg_txt = by_fmt["svg"].read_text(encoding="utf-8")
        assert "<svg " in svg_txt and "FLINT V6 BLUEPRINT" in svg_txt and "</svg>" in svg_txt

        sizes = ", ".join(f"{f['format']}={f['bytes']}B" for f in exp["files"])
        print(f"[PASS] Tool 4 export (5 formats) -> {sizes}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 6. Verify pure-Python fallback path independently (including contact state transitions)
    fb_srv = FlintCadMcpServer(force_fallback=True)
    fb_ok = _call_mcp_tool(fb_srv, 20, "eval", {"code": "flange = box(400,240,42) | on(base, gap=0.0)"})
    assert fb_ok["ok"] and fb_ok["backend"] == "python-fallback" and fb_ok["contacts"]["CONTACT"] == 1
    fb_int = _call_mcp_tool(fb_srv, 21, "eval", {"code": "flange = box(400,240,42) | on(base, gap=-2.0)"})
    assert fb_int["ok"] and fb_int["contacts"]["INTERSECTING"] == 1 and "lint" in fb_int
    fb_gap = _call_mcp_tool(fb_srv, 22, "eval", {"code": "flange = box(400,240,42) | on(base, gap=2.5)"})
    assert fb_gap["ok"] and fb_gap["contacts"]["NEAR_GAP"] == 1
    fb_dis = _call_mcp_tool(fb_srv, 23, "eval", {"code": "flange = box(400,240,42) | on(base, gap=15.0)"})
    assert fb_dis["ok"] and fb_dis["contacts"]["DISJOINT"] == 1
    print("[PASS] Pure-Python fallback + all 4 contact states (INTERSECTING/CONTACT/NEAR_GAP/DISJOINT)")

    print("=== ALL 4 MCP TOOLS & PROTOCOL CHECKS PASSED (EXIT 0) ===")
    return 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return run_self_test()
    serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
