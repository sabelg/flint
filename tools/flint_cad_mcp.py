#!/usr/bin/env python3
"""Flint v6 Zero-Dependency 4-Tool CAD MCP Server (`tools/flint_cad_mcp.py`).

Ultra-compact Forma-style JSON-RPC 2.0 Model Context Protocol (MCP) server
exposing exactly 4 high-leverage CAD tools over stdio:
  1. `eval`    — Evaluate Forma-Pipe or build123d CAD scripts (presets 0..7 or
                 live custom AST program preset 8 via WASM `cad_op_buf_ptr` +
                 `cad_exec_program` + `cad_set_feature_opts`) with a
                 deterministic pure-Python geometry fallback, returning compact
                 craftsmanship lint metrics (`tris`, `parts`, `genus`, `watertight`,
                 `contacts`, `eval_ms`) with 0-token clean lint.
  2. `inspect` — Return bounding box, volume, surface area, Euler genus, pairwise
                 3D contact graph (`INTERSECTING`/`CONTACT`/`NEAR_GAP`/`DISJOINT`),
                 optional 2D cross-section at `y_cut`, OR inspect an ISO 10303-21
                 `.step` file/text (`step_path` / `step_text`).
  3. `tx`      — Transactional workspace snapshots (`begin`, `commit`, `rollback`,
                 `status`) with a multi-level undo stack.
  4. `export`  — Batched export to `.glb` (glTF 2.0), `.step` (valid ISO 10303-21
                 AP242 `PLANE`+`AXIS2_PLACEMENT_3D`+`ADVANCED_FACE`+`CLOSED_SHELL`
                 +`MANIFOLD_SOLID_BREP`+`STYLED_ITEM`+PMI), `.stl`, `.obj`, and
                 `.svg` HLR engineering blueprint (Top Plan + Front Elevation + Section A-A).

Usage:
  python3 tools/flint_cad_mcp.py              # Run JSON-RPC 2.0 MCP server on stdio
  python3 tools/flint_cad_mcp.py --self-test  # Run full 4-tool MCP verification suite
"""

from __future__ import annotations

import ast
import base64
import copy
import datetime
import io
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, BinaryIO

REPO_ROOT = Path(__file__).resolve().parent.parent
WASM_PATH = REPO_ROOT / "examples" / "flint_forma123" / "flint_forma123.wasm"
NATIVE_CAD_BIN = REPO_ROOT / "build" / "flint-cad-v6"
SUPPORTED_NATIVE_OPS = (
    "info",
    "gcs-demo",
    "fillet-demo",
    "ap242-demo",
    "gpu-bench",
    "boolean-demo",
    "feature-tree-demo",
    "hlr-demo",
    "shapefix-demo",
    "step-import",
    "sweep-demo",
    "fillet-solid-demo",
    "shell-solid-demo",
    "shells-demo",
    "step-assembly",
    "curved-hlr",
    "cells-demo",
    "var-fillet-demo",
    "plate-fill-demo",
    "iges-pmi-demo",
    "sheet-metal-demo",
    "export-3mf-demo",
    "joints-pdf-demo",
    "polybrush-demo",
    "hair-groom-demo",
    "sculpt-clay-demo",
    "print-prep-demo",
    "taper-inspect",
    "taper-deliver",
    "saturn-draft",
    "saturn-oqa",
    "orbitscan-metrology",
    "orbitscan-printkit",
    "map-pmtiles-demo",
    "map-frame-plan",
    "mojo-wgsl",
    "threert-hybrid",
    "cad-agent",
    "neko-anim",
    "uspace-stream",
    "vibe-qa",
    "luxcore-pt",
    "mitsuba-diff",
    "appleseed-vfx",
    "ospray-scivis",
    "depth-pro2",
    "open3d-geom",
    "sections-sdf",
    "joe-higan",
    "char-studio",
    "merita-cleanup",
    "sotai-body",
    "cv-qa",
    "char-foundry",
    "anime-pilot",
    "gis-terrain",
    "step-three-view",
)

CONTACT_NAMES = ("INTERSECTING", "CONTACT", "NEAR_GAP", "DISJOINT")
SUPPORTED_EXPORT_FORMATS = frozenset(("glb", "step", "stl", "obj", "svg"))
MAX_PARTS = 16
MAX_CONTENT_LENGTH = 64 * 1024 * 1024

PRESET_META = [
    {"id": 0, "name": "Steel Flange Plate", "parts": ["Flange Plate", "Machined Collar", "Hex Bolt #1", "Hex Bolt #2", "Hex Bolt #3", "Hex Bolt #4", "Hex Bolt #5", "Hex Bolt #6"]},
    {"id": 1, "name": "build123d Slotted Bracket", "parts": ["Hull Bracket", "Mount Wall", "Brass Bushing"]},
    {"id": 2, "name": "Titanium Threaded Bolt", "parts": ["Titanium Bolt", "Bronze Hex Nut"]},
    {"id": 3, "name": "Copper Loft Duct", "parts": ["Square Base Flange", "Copper Loft Shell", "Outlet Collar"]},
    {"id": 4, "name": "Revolved Brass Pulley", "parts": ["V-Belt Pulley", "Drive Shaft"]},
    {"id": 5, "name": "Beveled Enclosure", "parts": ["Aluminum Shell", "PCB Standoffs", "Removable Lid"]},
    {"id": 6, "name": "G2 Rolling-Ball + Gregory Block", "parts": ["G2 Gregory Block", "Calibration Puck"]},
    {"id": 7, "name": "Trimmed NURBS Saddle + SSI", "parts": ["Bicubic NURBS Saddle", "Analytic Cylinder"]},
    {"id": 8, "name": "Custom AST Program", "parts": ["Base Plate", "Copper Loft", "Top Collar", "Hex Nut #1", "Hex Nut #2", "Hex Nut #3", "Hex Nut #4", "Hex Nut #5", "Hex Nut #6"]},
    {"id": 9, "name": "T-Pipe Saddle + RMF Sweep", "parts": ["Main Manifold Pipe", "Branch Pipe + Viviani Saddle", "G2 Saddle Fillet Collar", "Bishop RMF S-Bend Pipe"]},
    {"id": 10, "name": "Sheet-Metal K-Factor Enclosure", "parts": ["Base Plate + Bend Lines", "Front/Back Bends", "Side Relief Flanges", "PEM Standoffs"]},
    {"id": 11, "name": "Kinematic Suspension & Caliper", "parts": ["Subframe", "Double-Wishbone Arms", "Upright + Coilover", "Carbon-Ceramic Rotor", "6-Piston Red Caliper"]},
]

MAT_PALETTE: dict[str, list[float]] = {
    "steel": [0.64, 0.74, 0.86, 0.90, 0.24],
    "brushed_steel": [0.64, 0.74, 0.86, 0.90, 0.24],
    "chrome_steel": [0.78, 0.84, 0.92, 0.94, 0.16],
    "brass": [0.90, 0.68, 0.28, 0.94, 0.20],
    "machined_brass": [0.90, 0.68, 0.28, 0.94, 0.20],
    "copper": [0.90, 0.52, 0.34, 0.94, 0.22],
    "polished_copper": [0.90, 0.52, 0.34, 0.94, 0.22],
    "titanium": [0.76, 0.80, 0.86, 0.94, 0.20],
    "teal": [0.18, 0.72, 0.76, 0.78, 0.26],
    "anodized_teal": [0.18, 0.72, 0.76, 0.78, 0.26],
    "anodized_cyan": [0.22, 0.72, 0.88, 0.82, 0.20],
    "slate": [0.36, 0.44, 0.56, 0.76, 0.32],
    "anodized_slate": [0.36, 0.44, 0.56, 0.76, 0.32],
}

# Ultra-compact 4-tool MCP schema (Forma idiom)
MCP_TOOLS = [
    {
        "name": "eval",
        "description": "Evaluate a Forma-Pipe or build123d CAD script (presets 0..7 or custom AST preset 8 with FeatureTree rollback & draft taper), updating workspace state and returning compact craftsmanship lint metrics (0-token clean lint).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Forma-Pipe or build123d CAD script source."},
                "preset_id": {"type": "integer", "minimum": 0, "maximum": 11, "description": "Optional explicit preset override (0..7 & 9..11 built-in presets, 8 = live custom AST program)."},
                "p0": {"type": "number", "description": "Primary width/size scale (0.5..2.0)."},
                "p1": {"type": "number", "description": "Height/extrusion scale (0.5..2.0)."},
                "p2": {"type": "number", "description": "Bore/wall/fillet parameter (0.5..2.0)."},
                "p3": {"type": "number", "description": "Hole/turn/segment count (3..12)."},
                "y_cut": {"type": "number", "minimum": 0.05, "maximum": 0.95, "description": "Normalized Y section height (0.05..0.95)."},
                "gap_mm": {"type": "number", "description": "Mating clearance/interference offset in mm."},
                "feature_step": {"type": "integer", "minimum": 1, "maximum": 4, "description": "FeatureTree rollback step (1..4)."},
                "draft_deg": {"type": "number", "minimum": 0.0, "maximum": 12.0, "description": "Injection-molding draft taper angle in degrees (0..12)."},
            },
            "required": ["code"],
        },
    },
    {
        "name": "inspect",
        "description": "Inspect current CAD model (bbox, volume, Euler genus, pairwise contact graph, optional 2D section at y_cut), inspect an ISO 10303-21 STEP file/text via step_path or step_text, OR query the native Pure-Mojo `build/flint-cad-v6` B-Rep/GPU kernel via native_op.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "y_cut": {"type": "number", "minimum": 0.05, "maximum": 0.95, "description": "Optional normalized Y section height (0.05..0.95)."},
                "step_path": {"type": "string", "description": "Optional path to an ISO 10303-21 .step/.stp file to inspect."},
                "step_text": {"type": "string", "description": "Optional raw ISO 10303-21 Part-21 STEP text to inspect."},
                "native_op": {"type": "string", "enum": list(SUPPORTED_NATIVE_OPS), "description": "Optional native Pure-Mojo `build/flint-cad-v6` kernel op (all 40 CLI commands) to execute directly."},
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
        "description": "Batch export current CAD model to .glb, .step (valid ISO 10303-21 AP242 PLANE+ADVANCED_FACE+CLOSED_SHELL+MANIFOLD_SOLID_BREP+STYLED_ITEM+PMI), .stl, .obj, and .svg HLR blueprint.",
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
const req = JSON.parse(fs.readFileSync(0, "utf8"));
const raw = fs.readFileSync(req.wasm_path);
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
  const featureStep = Math.max(1, Math.min(4, Math.round(+req.feature_step || 4)));
  const draftDeg = Math.max(0.0, Math.min(12.0, +req.draft_deg || 0.0));
  const ops = Array.isArray(req.ast_ops) ? req.ast_ops : [];
  const useAst = ops.length > 0 && (+req.preset_id === 8 || !!req.use_ast);

  const t0 = performance.now();
  let executedOps = 0;
  if (useAst && typeof w.cad_op_buf_ptr === "function" && typeof w.cad_exec_program === "function") {
    if (typeof w.cad_set_feature_state === "function") {
      w.cad_set_feature_state(ptr, featureStep, draftDeg);
    } else if (typeof w.cad_set_feature_opts === "function") {
      w.cad_set_feature_opts(ptr, featureStep, draftDeg);
    }
    const totalOps = Math.min(32, ops.length);
    const opBuf = new Float32Array(w.memory.buffer, w.cad_op_buf_ptr(ptr), 512);
    opBuf.fill(0);
    for (let i = 0; i < totalOps; i++) {
      const row = ops[i];
      for (let k = 0; k < Math.min(16, row.length); k++) {
        opBuf[i * 16 + k] = +row[k];
      }
    }
    w.cad_exec_program(ptr, totalOps, +req.y_cut);
    executedOps = featureStep >= 4
      ? totalOps
      : (totalOps === 0 ? 0 : Math.max(1, Math.floor((totalOps * featureStep + 3) / 4)));
  } else {
    const pid = Math.max(0, Math.min(11, +req.preset_id || 0));
    if (typeof w.cad_set_feature_state === "function") {
      w.cad_set_feature_state(ptr, featureStep, draftDeg);
      w.cad_set_params(ptr, pid, +req.p0, +req.p1, +req.p2, +req.p3, +req.y_cut, +req.gap_mm);
    } else {
      w.cad_set_params(ptr, pid, +req.p0, +req.p1, +req.p2, +req.p3, +req.y_cut, +req.gap_mm);
      if (typeof w.cad_set_feature_opts === "function") {
        w.cad_set_feature_opts(ptr, featureStep, draftDeg);
      }
    }
  }
  const evalMs = performance.now() - t0;

  const vCnt = w.cad_get_vert_count(ptr);
  const tCnt = w.cad_get_tri_count(ptr);
  const eCnt = typeof w.cad_get_edge_vert_count === "function" ? w.cad_get_edge_vert_count(ptr) : 0;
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
    backend: useAst ? "wasm-ast" : "wasm",
    ast_ops_executed: executedOps,
    feature_step: featureStep,
    draft_deg: +draftDeg.toFixed(3),
    verts_count: vCnt,
    edge_verts_count: eCnt,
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

  if (req.include_mesh) {
    const vf = new Float32Array(buf, w.cad_verts_ptr(ptr), vCnt * 12);
    const sf = new Float32Array(buf, w.cad_sec_segs_ptr(ptr), sCnt * 4);
    out.verts_b64 = Buffer.from(vf.buffer, vf.byteOffset, vf.byteLength).toString("base64");
    if (eCnt > 0 && typeof w.cad_edges_ptr === "function") {
      const ef = new Float32Array(buf, w.cad_edges_ptr(ptr), eCnt * 7);
      out.edges_b64 = Buffer.from(ef.buffer, ef.byteOffset, ef.byteLength).toString("base64");
    }
    out.sec_segs = Array.from(sf);
  }
  process.stdout.write(JSON.stringify(out));
}).catch((err) => {
  process.stderr.write(String(err));
  process.exit(1);
});
"""


# ============================================================================
# Strict JSON & Numeric Parameter Validation Helpers
# ============================================================================


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {val}")


def _strict_json_loads(s: str) -> Any:
    return json.loads(s, parse_constant=_reject_json_constant)


def _strict_json_dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def _require_float(name: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"invalid_number:{name}")
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"non_finite_number:{name}")
    return fv


def _require_int(name: str, v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"invalid_integer:{name}")
    return int(v)


# ============================================================================
# Forma-Pipe / build123d Live Custom AST Compiler -> 16-float WASM op_buf rows
# ============================================================================


def _eval_scalar_expr(expr: str, vars_map: dict[str, float]) -> float | None:
    """Safely evaluate arithmetic expressions (+, -, *, /, unary +/-, parens, scalar variables)."""
    s = str(expr).strip()
    if not s:
        return None
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("non-numeric constant")
            v = float(node.value)
            if not math.isfinite(v):
                raise ValueError("non-finite constant")
            return v
        if isinstance(node, ast.Name):
            if node.id in vars_map:
                return vars_map[node.id]
            raise ValueError(f"unknown var: {node.id}")
        if isinstance(node, ast.UnaryOp):
            operand = _eval_node(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError("unsupported unary op")
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if abs(right) < 1e-18:
                    raise ValueError("division by zero")
                return left / right
            raise ValueError("unsupported bin op")
        raise ValueError("unsupported ast node")

    try:
        val = _eval_node(tree)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _split_call_args(inner: str) -> list[str]:
    """Split comma-separated call arguments respecting nested parentheses/quotes."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    quote: str | None = None
    for ch in inner:
        if quote is not None:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            cur.append(ch)
        elif ch in ("(", "["):
            depth += 1
            cur.append(ch)
        elif ch in (")", "]"):
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            tok = "".join(cur).strip()
            if tok:
                parts.append(tok)
            cur = []
        else:
            cur.append(ch)
    tok = "".join(cur).strip()
    if tok:
        parts.append(tok)
    return parts


def _match_call_args(text: str, pattern: str, flags: int = 0) -> tuple[str, str] | None:
    """Find call matching regex ending with `(` and return `(matched_name, balanced_inner_args)`."""
    m = re.search(pattern, text, flags)
    if not m:
        return None
    start = m.end()
    depth = 1
    quote: str | None = None
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if quote is not None:
            if ch == quote:
                quote = None
        else:
            if ch in ("'", '"'):
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return (m.group(0)[:-1], text[start:i])
        i += 1
    return None


def compile_script_to_ops(code: str) -> list[list[float]]:
    """Compile Forma-Pipe / build123d scripts (in parity with app.js) into WASM `cad_op_buf_ptr` 16-float opcodes."""
    ops: list[list[float]] = []
    vars_map: dict[str, float] = {}
    var_top_y: dict[str, float] = {}
    sc = 0.01  # mm -> WASM world units (1 world unit = 100 mm)

    # Join multi-line `|` pipe continuations into logical statements
    stmts: list[str] = []
    for raw in code.splitlines():
        cleaned = re.sub(r"#.*$", "", raw).strip()
        if not cleaned:
            continue
        if (cleaned.startswith("|") or (stmts and stmts[-1].endswith("|"))) and stmts:
            stmts[-1] = stmts[-1] + " " + cleaned
        else:
            stmts.append(cleaned)

    pid = 0
    prev_max_y = 0.0

    def num_val(s: str) -> float | None:
        return _eval_scalar_expr(s, vars_map)

    for line in stmts:
        if line.startswith(("units(", "section(", "from ", "import ")):
            continue

        # Scalar variable assignment: `w = 380` or `h = w * 0.25`
        var_name = ""
        rhs = line
        assign_m = re.match(r"^([A-Za-z_]\w*)\s*=\s*(.+)$", line)
        if assign_m:
            cand = num_val(assign_m.group(2))
            if cand is not None:
                vars_map[assign_m.group(1)] = cand
                continue
            var_name = assign_m.group(1)
            rhs = assign_m.group(2).strip()

        mat_m = re.search(r'mat\(\s*["\']([a-z_]+)["\']\s*\)', rhs, re.IGNORECASE)
        mat = MAT_PALETTE.get((mat_m.group(1) if mat_m else "steel").lower(), MAT_PALETTE["steel"])

        gap_m = re.search(r"\bgap\s*=\s*([^,)]+)", rhs, re.IGNORECASE)
        gap_val = num_val(gap_m.group(1)) if gap_m else None
        gap_mm = gap_val if gap_val is not None else 0.0

        on_call = _match_call_args(rhs, r"\bon\(", re.IGNORECASE)
        on_prev = 0.0
        cy = 0.0
        if on_call is not None:
            on_args = _split_call_args(on_call[1])
            target = ""
            for a in on_args:
                if "=" not in a:
                    target = a.strip()
                    break
            if target and target in var_top_y:
                cy = var_top_y[target]
                on_prev = 0.0  # explicit named target top Y
            else:
                on_prev = 1.0

        cx = 0.0
        cz = 0.0
        pos_call = _match_call_args(rhs, r"\bPos\(", re.IGNORECASE)
        at_call = _match_call_args(rhs, r"\bat\(", re.IGNORECASE)
        if pos_call is not None:
            parts = _split_call_args(pos_call[1])
            has_kw = any("=" in p for p in parts)
            if has_kw:
                for p in parts:
                    kv = re.match(r"^([xyzXYZ])\s*=\s*(.+)$", p)
                    if not kv:
                        continue
                    v = num_val(kv.group(2))
                    if v is None:
                        continue
                    k = kv.group(1).lower()
                    # build123d Z-up: X -> cx, Y -> cz (depth), Z -> cy (vertical height)
                    if k == "x":
                        cx = v * sc
                    elif k == "y":
                        cz = v * sc
                    elif k == "z":
                        cy = v * sc
            else:
                vals = [num_val(p) for p in parts]
                if len(vals) >= 2 and vals[0] is not None and vals[1] is not None:
                    cx = vals[0] * sc
                    cz = vals[1] * sc
                    if len(vals) >= 3 and vals[2] is not None:
                        cy = vals[2] * sc
        elif at_call is not None:
            parts = _split_call_args(at_call[1])
            has_kw = any("=" in p for p in parts)
            if has_kw:
                for p in parts:
                    kv = re.match(r"^([xyzXYZ])\s*=\s*(.+)$", p)
                    if not kv:
                        continue
                    v = num_val(kv.group(2))
                    if v is None:
                        continue
                    k = kv.group(1).lower()
                    if k == "x":
                        cx = v * sc
                    elif k == "y":
                        cy = v * sc
                    elif k == "z":
                        cz = v * sc
            else:
                vals = [num_val(p) for p in parts]
                if len(vals) >= 2 and vals[0] is not None and vals[1] is not None:
                    cx = vals[0] * sc
                    if len(vals) >= 3 and vals[2] is not None:
                        cy = vals[1] * sc
                        cz = vals[2] * sc
                    else:
                        cz = vals[1] * sc

        bore_m = re.search(r"\bbore\s*=\s*([^,)]+)", rhs, re.IGNORECASE) or re.search(
            r"cut\(\s*(?:cyl|Cylinder)\(\s*([^,)]+)", rhs, re.IGNORECASE
        )
        bore_val = num_val(bore_m.group(1)) if bore_m else None
        r_bore = (bore_val * sc) if bore_val is not None else 0.0

        chamf_call = _match_call_args(rhs, r"\b(?:chamfer|fillet|bevel)\(", re.IGNORECASE)
        chamf = 0.0
        if chamf_call is not None:
            c_args = [x for x in _split_call_args(chamf_call[1]) if "=" not in x]
            c_val = num_val(c_args[0]) if c_args else None
            if c_val is not None:
                chamf = c_val * sc

        wall_m = re.search(r"\bwall\s*=\s*([^,)]+)", rhs, re.IGNORECASE)
        wall_val = num_val(wall_m.group(1)) if wall_m else None
        wall_arg = (wall_val * sc) if wall_val is not None else 0.14

        ext_call = _match_call_args(rhs, r"\bextrude\(", re.IGNORECASE)
        ext_pipe_h: float | None = None
        ext_sketch_h: float | None = None
        if ext_call is not None:
            e_args = _split_call_args(ext_call[1])
            e_pos = [x for x in e_args if "=" not in x]
            if len(e_pos) >= 2 and e_pos[0].lower() == "sketch":
                ext_sketch_h = num_val(e_pos[1])
            elif len(e_pos) >= 1:
                ext_pipe_h = num_val(e_pos[0])
            for ea in e_args:
                kv = re.match(r"^(?:amount|height)\s*=\s*(.+)$", ea, re.IGNORECASE)
                if kv and ext_pipe_h is None:
                    ext_pipe_h = num_val(kv.group(1))

        def _pos_nums(call_res: tuple[str, str] | None) -> list[float] | None:
            if call_res is None:
                return None
            raw_pos = [x for x in _split_call_args(call_res[1]) if "=" not in x]
            out_v: list[float] = []
            for x in raw_pos:
                v = num_val(x)
                if v is None:
                    return None
                out_v.append(v)
            return out_v

        base_op: list[float] | None = None
        op_height = 0.0

        plate_c = _match_call_args(rhs, r"\bplate\(", re.IGNORECASE)
        rr_c = _match_call_args(rhs, r"\bRectangleRounded\(", re.IGNORECASE)
        shell_c = _match_call_args(rhs, r"\bshell\(", re.IGNORECASE)
        rev_c = _match_call_args(rhs, r"\brevolve\(", re.IGNORECASE)
        box_c = _match_call_args(rhs, r"\b(?:box|Box)\(")
        cyl_c = _match_call_args(rhs, r"\b(?:cyl|Cylinder)\(")
        hex_c = _match_call_args(rhs, r"\b(?:hex|hex_prism|RegularPolygon)\(", re.IGNORECASE)
        loft_c = _match_call_args(rhs, r"\bloft\(", re.IGNORECASE)

        if plate_c is not None:
            a = _pos_nums(plate_c)
            if a is not None and len(a) >= 3:
                op_height = a[2] * sc
                base_op = [4.0, cx, cy, cz, a[0] * sc, a[1] * sc, op_height, r_bore, *mat, float(pid), on_prev, gap_mm]
        elif rr_c is not None:
            a = _pos_nums(rr_c)
            h = ext_pipe_h if ext_pipe_h is not None else 34.0
            if a is not None and len(a) >= 2:
                op_height = h * sc
                base_op = [4.0, cx, cy, cz, a[0] * sc, a[1] * sc, op_height, r_bore, *mat, float(pid), on_prev, gap_mm]
        elif shell_c is not None:
            a = _pos_nums(shell_c)
            if a is not None and len(a) >= 3:
                op_height = a[2] * sc
                base_op = [8.0, cx, cy, cz, a[0] * sc, op_height, a[1] * sc, wall_arg, *mat, float(pid), on_prev, gap_mm]
        elif rev_c is not None:
            a = _pos_nums(rev_c)
            if a is not None and len(a) >= 3:
                op_height = a[2] * sc
                groove = a[3] * sc if len(a) >= 4 else (a[0] - a[1]) * sc * 0.35
                base_op = [7.0, cx, cy, cz, a[0] * sc, a[1] * sc, op_height, groove, *mat, float(pid), on_prev, gap_mm]
        elif box_c is not None:
            a = _pos_nums(box_c)
            if a is not None and len(a) >= 3:
                op_height = a[2] * sc
                if r_bore > 0.01:
                    base_op = [4.0, cx, cy, cz, a[0] * sc, a[1] * sc, op_height, r_bore, *mat, float(pid), on_prev, gap_mm]
                else:
                    base_op = [1.0, cx, cy, cz, a[0] * sc, op_height, a[1] * sc, chamf, *mat, float(pid), on_prev, gap_mm]
        elif cyl_c is not None:
            a = _pos_nums(cyl_c)
            if a is not None and len(a) >= 2:
                op_height = a[1] * sc
                base_op = [2.0, cx, cy, cz, a[0] * sc, r_bore, op_height, max(0.03, chamf), *mat, float(pid), on_prev, gap_mm]
        elif hex_c is not None:
            a = _pos_nums(hex_c)
            if a is not None and len(a) >= 1:
                if ext_pipe_h is not None:
                    h = ext_pipe_h
                elif hex_c[0].lower() == "regularpolygon":
                    h = 22.0
                else:
                    h = a[1] if len(a) >= 2 else 22.0
                op_height = h * sc
                base_op = [3.0, cx, cy, cz, a[0] * sc, r_bore, op_height, max(0.03, chamf), *mat, float(pid), on_prev, gap_mm]
        elif loft_c is not None:
            a = _pos_nums(loft_c)
            if a is not None and len(a) >= 3:
                op_height = a[2] * sc
                base_op = [6.0, cx, cy, cz, a[0] * sc, a[1] * sc, op_height, wall_arg, *mat, float(pid), on_prev, gap_mm]
        elif ext_sketch_h is not None:
            op_height = ext_sketch_h * sc
            base_op = [5.0, cx, cy, cz, op_height, 0.0, 0.0, 0.0, *mat, float(pid), on_prev, gap_mm]

        if base_op is None:
            continue

        eff_y0 = (prev_max_y + gap_mm * sc) if on_prev == 1.0 else (cy + gap_mm * sc)
        eff_top_y = eff_y0 + op_height
        if var_name:
            var_top_y[var_name] = eff_top_y
        prev_max_y = eff_top_y

        rad_c = _match_call_args(rhs, r"\b(?:pattern_radial|PolarLocations)\(", re.IGNORECASE)
        grid_c = _match_call_args(rhs, r"\b(?:pattern_grid|GridLocations)\(", re.IGNORECASE)
        if rad_c is not None:
            raw_args = _split_call_args(rad_c[1])
            n = 6
            rad = 1.2
            py = eff_y0 if on_prev == 1.0 else cy
            pos_vals = [num_val(x) for x in raw_args if "=" not in x]
            if rad_c[0].lower() == "polarlocations":
                if len(pos_vals) >= 1 and pos_vals[0] is not None:
                    rad = pos_vals[0] * sc
                if len(pos_vals) >= 2 and pos_vals[1] is not None:
                    n = max(2, min(12, int(round(pos_vals[1]))))
            else:
                if len(pos_vals) >= 1 and pos_vals[0] is not None:
                    n = max(2, min(12, int(round(pos_vals[0]))))
                if len(pos_vals) >= 2 and pos_vals[1] is not None:
                    rad = pos_vals[1] * sc
            for a_str in raw_args:
                rkv = re.match(r"^(?:r|radius)\s*=\s*(.+)$", a_str, re.IGNORECASE)
                ykv = re.match(r"^(?:y|z)\s*=\s*(.+)$", a_str, re.IGNORECASE)
                if rkv:
                    v = num_val(rkv.group(1))
                    if v is not None:
                        rad = v * sc
                if ykv:
                    v = num_val(ykv.group(1))
                    if v is not None:
                        py = v * sc
            for k in range(n):
                ang = (2.0 * math.pi * k) / n
                op_copy = list(base_op)
                op_copy[1] = math.cos(ang) * rad
                op_copy[2] = py
                op_copy[3] = math.sin(ang) * rad
                op_copy[13] = float(min(MAX_PARTS - 1, pid + k))
                op_copy[14] = 0.0
                ops.append(op_copy)
            pid = min(MAX_PARTS - 1, pid + n)
        elif grid_c is not None:
            raw_args = _split_call_args(grid_c[1])
            pos_vals = [num_val(x) for x in raw_args if "=" not in x]
            py = eff_y0 if on_prev == 1.0 else cy
            for a_str in raw_args:
                ykv = re.match(r"^(?:y|z)\s*=\s*(.+)$", a_str, re.IGNORECASE)
                if ykv:
                    v = num_val(ykv.group(1))
                    if v is not None:
                        py = v * sc
            if grid_c[0].lower() == "gridlocations":
                # build123d GridLocations(x_spacing, y_spacing, x_count, y_count)
                sx = (pos_vals[0] if len(pos_vals) >= 1 and pos_vals[0] is not None else 140.0) * sc
                sz = (pos_vals[1] if len(pos_vals) >= 2 and pos_vals[1] is not None else 120.0) * sc
                nx = max(1, min(4, int(round(pos_vals[2] if len(pos_vals) >= 3 and pos_vals[2] is not None else 2.0))))
                nz = max(1, min(4, int(round(pos_vals[3] if len(pos_vals) >= 4 and pos_vals[3] is not None else 2.0))))
            else:
                # Forma-Pipe pattern_grid(nx, nz, sx, sz)
                nx = max(1, min(4, int(round(pos_vals[0] if len(pos_vals) >= 1 and pos_vals[0] is not None else 2.0))))
                nz = max(1, min(4, int(round(pos_vals[1] if len(pos_vals) >= 2 and pos_vals[1] is not None else 2.0))))
                sx = (pos_vals[2] if len(pos_vals) >= 3 and pos_vals[2] is not None else 140.0) * sc
                sz = (pos_vals[3] if len(pos_vals) >= 4 and pos_vals[3] is not None else 120.0) * sc
            k = 0
            for ix in range(nx):
                for iz in range(nz):
                    op_copy = list(base_op)
                    op_copy[1] = (ix - (nx - 1) * 0.5) * sx
                    op_copy[2] = py
                    op_copy[3] = (iz - (nz - 1) * 0.5) * sz
                    op_copy[13] = float(min(MAX_PARTS - 1, pid + k))
                    op_copy[14] = 0.0
                    ops.append(op_copy)
                    k += 1
            pid = min(MAX_PARTS - 1, pid + k)
        else:
            ops.append(base_op)
            pid = min(MAX_PARTS - 1, pid + 1)

    return ops[:32]


def _default_custom_ast_ops(p0: float, p1: float, p2: float, p3: float, gap_mm: float) -> list[list[float]]:
    n_nuts = max(3, min(12, int(round(p3))))
    code = (
        f'base = plate({380*p0:.0f}, {320*p0:.0f}, {34*p1:.0f}, bore={44*p2:.0f}) | mat("steel")\n'
        f'duct = loft(78, 56, {110*p1:.0f}) | on(base, gap={gap_mm:.1f}) | mat("copper")\n'
        f'cap  = cyl(72, {26*p1:.0f}, bore={44*p2:.0f}) | on(duct) | mat("titanium")\n'
        f'nuts = hex(18, 22) | pattern_radial({n_nuts}, r=138, y=34) | mat("brass")\n'
    )
    return compile_script_to_ops(code)


def parse_cad_script(code: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract syntax dialect, preset ID (0..8), custom AST ops, FeatureTree & draft controls."""
    ov = overrides or {}
    low = code.lower()
    is_b123 = any(
        tok in code
        for tok in ("RectangleRounded", "JernArc", "PolarLine", "RegularPolygon", "GridLocations", "Pos(", "extrude(", "SCurveLaw", "NurbsSurface")
    )
    syntax = "build123d" if is_b123 else "forma"

    ast_ops = compile_script_to_ops(code)
    has_explicit_custom_prim = any(
        k in low for k in (
            "plate(",
            "pattern_radial(",
            "polarlocations(",
            "pattern_grid(",
            "extrude(sketch",
            "regularpolygon(",
        )
    ) or bool(re.search(r"loft\(\s*\d", low)) or (
        bool(re.search(r"\bhex\(\s*\d", low)) and not any(k in low for k in ("bolt", "thread(", "sweep_helix"))
    ) or (
        bool(re.search(r"\b(?:revolve|shell)\(\s*\d", low))
    )

    matched_preset: int | None = None
    if any(k in low for k in ("t_pipe", "viviani", "rmf_sweep", "fillet_saddle")):
        matched_preset = 9
    elif any(k in low for k in ("nurbs_saddle", "trim_ssi", "nurbssurface")):
        matched_preset = 7
    elif any(k in low for k in ("fillet_g2", "gregory", "scurvelaw")):
        matched_preset = 6
    elif any(k in low for k in ("standoff", "enclosure", 'open="top"')) or ("gridlocations" in low and not ast_ops):
        matched_preset = 5
    elif any(k in low for k in ("pulley", "revolve", "groove_v")):
        matched_preset = 4
    elif any(k in low for k in ("duct", "loft([")):
        matched_preset = 3
    elif any(k in low for k in ("flange", "rectanglerounded", "pattern_bolts")):
        matched_preset = 0
    elif any(k in low for k in ("hex_prism", "sweep_helix", "thread(")) or re.search(r"\bbolt\b", low):
        matched_preset = 2
    elif any(k in low for k in ("bracket", "jernarc", "hull_arc", "make_hull")):
        matched_preset = 1

    use_ast = False
    if "preset_id" in ov and ov["preset_id"] is not None:
        preset_id = max(0, min(11, _require_int("preset_id", ov["preset_id"])))
        use_ast = preset_id == 8
    elif has_explicit_custom_prim and ast_ops:
        preset_id = 8
        use_ast = True
    elif matched_preset is not None:
        preset_id = matched_preset
    elif ast_ops:
        # Pure custom Forma-Pipe/build123d primitives (box/cyl/hex/loft/GridLocations) without a preset keyword
        preset_id = 8
        use_ast = True
    else:
        preset_id = 0

    p0 = 1.0
    p1 = 1.0
    p2 = 1.0
    p3 = 6.0 if preset_id in (2, 8) else 4.0
    y_cut = 0.50
    gap_mm = 0.0
    feature_step = 4
    draft_deg = 0.0

    m_gap = re.search(r"(?:gap|offset)\s*=\s*(-?\d+(?:\.\d+)?)", code, re.IGNORECASE)
    if m_gap:
        gap_mm = max(-10.0, min(40.0, float(m_gap.group(1))))

    m_p3 = re.search(r"(?:turns|pattern_bolts)\s*=?\s*\(?(\d+)", code, re.IGNORECASE)
    if m_p3:
        p3 = float(max(3, min(12, int(m_p3.group(1)))))

    m_y = re.search(r"y\s*=\s*(\d+(?:\.\d+)?)%", code, re.IGNORECASE)
    if m_y:
        y_cut = max(0.05, min(0.95, float(m_y.group(1)) / 100.0))

    m_draft = re.search(r"(?:draft_deg|draft)\s*[=(]\s*(\d+(?:\.\d+)?)", code, re.IGNORECASE)
    if m_draft:
        draft_deg = max(0.0, min(12.0, float(m_draft.group(1))))

    if "p0" in ov and ov["p0"] is not None:
        p0 = max(0.4, min(2.5, _require_float("p0", ov["p0"])))
    if "p1" in ov and ov["p1"] is not None:
        p1 = max(0.4, min(2.5, _require_float("p1", ov["p1"])))
    if "p2" in ov and ov["p2"] is not None:
        p2 = max(0.4, min(2.5, _require_float("p2", ov["p2"])))
    if "p3" in ov and ov["p3"] is not None:
        p3 = max(3.0, min(12.0, _require_float("p3", ov["p3"])))
    if "y_cut" in ov and ov["y_cut"] is not None:
        y_cut = max(0.05, min(0.95, _require_float("y_cut", ov["y_cut"])))
    if "gap_mm" in ov and ov["gap_mm"] is not None:
        gap_mm = max(-10.0, min(40.0, _require_float("gap_mm", ov["gap_mm"])))
    if "feature_step" in ov and ov["feature_step"] is not None:
        feature_step = max(1, min(4, _require_int("feature_step", ov["feature_step"])))
    if "draft_deg" in ov and ov["draft_deg"] is not None:
        draft_deg = max(0.0, min(12.0, _require_float("draft_deg", ov["draft_deg"])))

    if use_ast and not ast_ops:
        ast_ops = _default_custom_ast_ops(p0, p1, p2, p3, gap_mm)

    return {
        "syntax": syntax,
        "preset_id": preset_id,
        "use_ast": use_ast,
        "ast_ops": ast_ops if use_ast else [],
        "p0": p0,
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "y_cut": y_cut,
        "gap_mm": gap_mm,
        "feature_step": feature_step,
        "draft_deg": draft_deg,
    }


def _box_tris_12f(
    x0: float, y0: float, z0: float, x1: float, y1: float, z1: float,
    rgb: tuple[float, float, float], met: float, rough: float, pid: int,
    draft_deg: float = 0.0, y_ref: float = 0.0,
) -> list[float]:
    """Generate a watertight 12-triangle box (with optional draft taper) in 12-float-per-vertex format."""
    k_draft = math.sin(math.radians(draft_deg)) * 0.65 if draft_deg > 0.05 else 0.0

    def _taper(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
        if k_draft <= 0.0:
            return (vx, vy, vz)
        sc = max(0.55, 1.0 - k_draft * max(0.0, vy - y_ref))
        return (vx * sc, vy, vz * sc)

    faces = [
        ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)),
        ((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)),
        ((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)),
        ((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)),
        ((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)),
        ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)),
    ]
    out: list[float] = []
    r, g, b = rgb
    for c0, c1, c2, c3 in faces:
        tc0, tc1, tc2, tc3 = _taper(*c0), _taper(*c1), _taper(*c2), _taper(*c3)
        for a, b_pt, c in ((tc0, tc1, tc2), (tc0, tc2, tc3)):
            ux, uy, uz = b_pt[0] - a[0], b_pt[1] - a[1], b_pt[2] - a[2]
            vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            nl = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            nx, ny, nz = nx / nl, ny / nl, nz / nl
            for px, py, pz in (a, b_pt, c):
                out.extend((px, py, pz, nx, ny, nz, r, g, b, met, rough, float(pid)))
    return out


def _box_edges_7f(
    x0: float, y0: float, z0: float, x1: float, y1: float, z1: float,
    draft_deg: float = 0.0, y_ref: float = 0.0,
) -> list[float]:
    """Generate 12 wireframe edge segments (24 verts * 7 floats) matching WASM `cad_edges_ptr` layout."""
    k_draft = math.sin(math.radians(draft_deg)) * 0.65 if draft_deg > 0.05 else 0.0

    def _taper(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
        if k_draft <= 0.0:
            return (vx, vy, vz)
        sc = max(0.55, 1.0 - k_draft * max(0.0, vy - y_ref))
        return (vx * sc, vy, vz * sc)

    segs = [
        ((x0, y0, z0), (x1, y0, z0)), ((x1, y0, z0), (x1, y0, z1)),
        ((x1, y0, z1), (x0, y0, z1)), ((x0, y0, z1), (x0, y0, z0)),
        ((x0, y1, z0), (x1, y1, z0)), ((x1, y1, z0), (x1, y1, z1)),
        ((x1, y1, z1), (x0, y1, z1)), ((x0, y1, z1), (x0, y1, z0)),
        ((x0, y0, z0), (x0, y1, z0)), ((x1, y0, z0), (x1, y1, z0)),
        ((x1, y0, z1), (x1, y1, z1)), ((x0, y0, z1), (x0, y1, z1)),
    ]
    out: list[float] = []
    for p0, p1 in segs:
        a = _taper(*p0)
        b = _taper(*p1)
        out.extend((a[0], a[1], a[2], 0.08, 0.14, 0.20, 0.55))
        out.extend((b[0], b[1], b[2], 0.08, 0.14, 0.20, 0.55))
    return out


def _aabb_contact_mm(a: list[float], b: list[float]) -> tuple[str, float]:
    """Classify pairwise 3D AABB clearance in mm (aligned to WASM: 0.05 mm INTERSECTING threshold)."""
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
    if pen_mm > 0.05:
        return ("INTERSECTING", round(-pen_mm, 3))
    return ("CONTACT", 0.0)


def eval_pure_python(
    params: dict[str, Any],
    include_mesh: bool = False,
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    """Deterministic pure-Python fallback CAD evaluator (supports custom AST ops, feature_step & draft_deg)."""
    t0 = time.perf_counter()
    p0 = float(params["p0"])
    p1 = float(params["p1"])
    p2 = float(params["p2"])
    y_cut = float(params["y_cut"])
    gap_mm = float(params["gap_mm"])
    feature_step = max(1, min(4, int(params.get("feature_step", 4))))
    draft_deg = max(0.0, min(12.0, float(params.get("draft_deg", 0.0))))
    ast_ops: list[list[float]] = list(params.get("ast_ops") or [])
    use_ast = bool(params.get("use_ast")) and len(ast_ops) > 0

    part_aabbs: list[list[float]] = []
    part_mats: list[tuple[tuple[float, float, float], float, float]] = []
    genus = 0

    if use_ast:
        total_cnt = min(32, len(ast_ops))
        max_ops = (
            max(1, (total_cnt * feature_step + 3) // 4)
            if feature_step < 4
            else total_cnt
        )
        prev_max_y = 0.0
        for row in ast_ops[:max_ops]:
            op = int(row[0])
            cx, cy, cz = float(row[1]), float(row[2]), float(row[3])
            a0 = max(0.05, float(row[4]))
            a1 = max(0.0, float(row[5]))
            a2 = max(0.05, float(row[6]))
            a3 = float(row[7])
            rgb = (float(row[8]), float(row[9]), float(row[10]))
            met, rough = float(row[11]), float(row[12])
            on_prev = int(row[14])
            gap_w = float(row[15]) * 0.01
            y0 = (prev_max_y + gap_w) if on_prev == 1 else (cy + gap_w)
            if op in (1, 8):  # OP_BOX / OP_SHELL_BOX
                sy = max(0.05, a1)
                bb = [cx - 0.5 * a0, y0, cz - 0.5 * a2, cx + 0.5 * a0, y0 + sy, cz + 0.5 * a2]
                prev_max_y = y0 + sy
            elif op in (2, 3):  # OP_CYL / OP_HEX
                bb = [cx - a0, y0, cz - a0, cx + a0, y0 + a2, cz + a0]
                if a1 > 0.02:
                    genus += 1
                prev_max_y = y0 + a2
            elif op == 4:  # OP_ROUNDED_PLATE
                d = max(0.1, a1)
                bb = [cx - 0.5 * a0, y0, cz - 0.5 * d, cx + 0.5 * a0, y0 + a2, cz + 0.5 * d]
                if a3 > 0.02:
                    genus += 1
                prev_max_y = y0 + a2
            elif op in (6, 7):  # OP_LOFT / OP_REVOLVE_PULLEY
                r_max = max(a0, max(0.2, a1))
                bb = [cx - r_max, y0, cz - r_max, cx + r_max, y0 + a2, cz + r_max]
                genus += 1
                prev_max_y = y0 + a2
            else:
                bb = [cx - 0.5 * a0, y0, cz - 0.5 * a0, cx + 0.5 * a0, y0 + a0, cz + 0.5 * a0]
                prev_max_y = y0 + a0
            part_aabbs.append(bb)
            part_mats.append((rgb, met, rough))
    else:
        w = 2.0 * p0
        d = 1.2 * p0
        h0 = 0.42 * p1
        gap_w = gap_mm / 100.0
        cw = 0.84 * p2
        ch = 0.45 * p1
        part_aabbs.append([-w, 0.0, -d, w, h0, d])
        part_mats.append(((0.62, 0.72, 0.86), 0.88, 0.24))
        if feature_step >= 2:
            part_aabbs.append([-cw, h0 + gap_w, -cw, cw, h0 + gap_w + ch, cw])
            part_mats.append(((0.85, 0.68, 0.32), 0.90, 0.22))

    min_x = min(bb[0] for bb in part_aabbs)
    min_y = min(bb[1] for bb in part_aabbs)
    min_z = min(bb[2] for bb in part_aabbs)
    max_x = max(bb[3] for bb in part_aabbs)
    max_y = max(bb[4] for bb in part_aabbs)
    max_z = max(bb[5] for bb in part_aabbs)

    # Exact signed volume & surface area via mesh triangles (reflects draft_deg accurately!)
    verts_list: list[float] = []
    edges_list: list[float] = []
    for idx, (bb, (rgb, met, rough)) in enumerate(zip(part_aabbs, part_mats)):
        verts_list.extend(_box_tris_12f(*bb, rgb, met, rough, idx, draft_deg=draft_deg, y_ref=min_y))
        if include_mesh:
            edges_list.extend(_box_edges_7f(*bb, draft_deg=draft_deg, y_ref=min_y))

    n_verts = len(verts_list) // 12
    n_tris = n_verts // 3
    vol_cm3 = 0.0
    area_cm2 = 0.0
    for t in range(n_tris):
        o0, o1, o2 = (t * 3) * 12, (t * 3 + 1) * 12, (t * 3 + 2) * 12
        ax, ay, az = verts_list[o0], verts_list[o0 + 1], verts_list[o0 + 2]
        bx, by, bz = verts_list[o1], verts_list[o1 + 1], verts_list[o1 + 2]
        cx2, cy2, cz2 = verts_list[o2], verts_list[o2 + 1], verts_list[o2 + 2]
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx2 - ax, cy2 - ay, cz2 - az
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        area_cm2 += 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz) * 100.0
        vol_cm3 += (ax * (by * cz2 - bz * cy2) + ay * (bz * cx2 - bx * cz2) + az * (bx * cy2 - by * cx2)) / 6.0 * 1000.0
    vol_cm3 = abs(vol_cm3)

    y_world = min_y + y_cut * (max_y - min_y)
    sec_segs: list[float] = []
    sec_area_cm2 = 0.0
    for bb in part_aabbs:
        if bb[1] <= y_world <= bb[4]:
            x0, z0, x1, z1 = bb[0], bb[2], bb[3], bb[5]
            sec_segs.extend((x0, z0, x1, z0, x1, z0, x1, z1, x1, z1, x0, z1, x0, z1, x0, z0))
            sec_area_cm2 += (x1 - x0) * (z1 - z0) * 100.0

    contacts: list[dict[str, Any]] = []
    for i in range(len(part_aabbs)):
        for j in range(i + 1, len(part_aabbs)):
            st, dist_mm = _aabb_contact_mm(part_aabbs[i], part_aabbs[j])
            contacts.append({"a": i, "b": j, "state": st, "dist_mm": dist_mm})

    eval_ms = (time.perf_counter() - t0) * 1000.0
    res: dict[str, Any] = {
        "backend": "python-fallback",
        "fallback_reason": fallback_reason or "python_fallback",
        "ast_ops_executed": len(part_aabbs) if use_ast else 0,
        "feature_step": feature_step,
        "draft_deg": round(draft_deg, 3),
        "verts_count": n_verts,
        "edge_verts_count": len(edges_list) // 7 if include_mesh else len(part_aabbs) * 24,
        "tris": n_tris,
        "parts": len(part_aabbs),
        "watertight": True,
        "genus": genus,
        "volume_cm3": round(vol_cm3, 4),
        "area_cm2": round(area_cm2, 4),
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
        res["edges_floats"] = edges_list
        res["sec_segs"] = sec_segs
    return res


def eval_geometry(params: dict[str, Any], include_mesh: bool = False, force_fallback: bool = False) -> dict[str, Any]:
    """Evaluate CAD parameters using Node + Pure-Mojo WASM when available, else Python fallback with reason."""
    if force_fallback:
        return eval_pure_python(params, include_mesh=include_mesh, fallback_reason="forced_fallback")
    node_bin = shutil.which("node")
    if not node_bin:
        return eval_pure_python(params, include_mesh=include_mesh, fallback_reason="node_not_found")
    if not WASM_PATH.is_file():
        return eval_pure_python(params, include_mesh=include_mesh, fallback_reason="wasm_binary_missing")

    runner_req = {
        "wasm_path": str(WASM_PATH),
        "preset_id": int(params["preset_id"]),
        "use_ast": bool(params.get("use_ast", False)),
        "ast_ops": params.get("ast_ops") or [],
        "p0": float(params["p0"]),
        "p1": float(params["p1"]),
        "p2": float(params["p2"]),
        "p3": float(params["p3"]),
        "y_cut": float(params["y_cut"]),
        "gap_mm": float(params["gap_mm"]),
        "feature_step": int(params.get("feature_step", 4)),
        "draft_deg": float(params.get("draft_deg", 0.0)),
        "include_mesh": bool(include_mesh),
    }
    try:
        proc = subprocess.run(
            [node_bin, "-e", _NODE_WASM_RUNNER],
            input=_strict_json_dumps(runner_req),
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        data = _strict_json_loads(proc.stdout)
        if include_mesh:
            if "verts_b64" in data:
                raw_bytes = base64.b64decode(data.pop("verts_b64"))
                n_floats = len(raw_bytes) // 4
                data["verts_floats"] = list(struct.unpack(f"<{n_floats}f", raw_bytes))
            if "edges_b64" in data:
                raw_edges = base64.b64decode(data.pop("edges_b64"))
                n_ef = len(raw_edges) // 4
                data["edges_floats"] = list(struct.unpack(f"<{n_ef}f", raw_edges))
        return data
    except subprocess.TimeoutExpired:
        reason = "wasm_timeout"
    except subprocess.CalledProcessError as exc:
        err_snip = (exc.stderr or "").strip().splitlines()[:1]
        reason = f"wasm_exit_{exc.returncode}:{err_snip[0]}" if err_snip else f"wasm_exit_{exc.returncode}"
    except Exception as exc:
        reason = f"wasm_error:{type(exc).__name__}:{exc}"
    return eval_pure_python(params, include_mesh=include_mesh, fallback_reason=reason)


# ============================================================================
# ISO 10303-21 STEP Part-21 Inspector (for `inspect(step_path=...|step_text=...)`)
# ============================================================================


def _run_native_cad_v6(op: str, extra_arg: str | None = None) -> dict[str, Any]:
    """Delegate directly to the compiled Pure-Mojo `build/flint-cad-v6` B-Rep/GPU kernel binary."""
    if op not in SUPPORTED_NATIVE_OPS:
        return {"ok": False, "mode": "native-cad-v6", "error": f"unsupported_native_op:{op}"}
    if not NATIVE_CAD_BIN.is_file():
        return {"ok": False, "mode": "native-cad-v6", "error": f"native_binary_missing:{NATIVE_CAD_BIN}"}
    cmd = [str(NATIVE_CAD_BIN), op]
    if extra_arg is not None and str(extra_arg).strip():
        cmd.append(str(extra_arg))
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return {"ok": False, "mode": "native-cad-v6", "op": op, "error": "native_timeout"}
    except OSError as exc:
        return {"ok": False, "mode": "native-cad-v6", "op": op, "error": f"native_exec_error:{exc}"}
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    parsed_json: Any = None
    if lines:
        try:
            parsed_json = _strict_json_loads(lines[-1])
        except Exception:
            parsed_json = None
    out: dict[str, Any] = {
        "ok": proc.returncode == 0,
        "mode": "native-cad-v6",
        "binary": str(NATIVE_CAD_BIN),
        "op": op,
        "returncode": proc.returncode,
        "elapsed_ms": elapsed_ms,
        "output_lines": lines[:40],
        "stderr": (proc.stderr or "").strip()[:400],
    }
    if parsed_json is not None:
        out["result"] = parsed_json
    return out


def _inspect_step_text(step_text: str, source: str = "inline") -> dict[str, Any]:
    """Parse ISO 10303-21 Part-21 STEP text and return unit scale, entity breakdown, bbox & triangle count."""
    cleaned = re.sub(r"/\*.*?\*/", " ", step_text, flags=re.DOTALL)
    if "ISO-10303-21" not in cleaned and "DATA;" not in cleaned:
        return {"ok": False, "error": "invalid_step_header", "source": source}

    schema_m = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", cleaned, re.IGNORECASE)
    schema_name = schema_m.group(1) if schema_m else "UNKNOWN"

    # Parse DATA section statements `#id = ... ;`
    data_m = re.search(r"\bDATA\s*;(.*?)\bENDSEC\s*;", cleaned, flags=re.IGNORECASE | re.DOTALL)
    body = data_m.group(1) if data_m else cleaned

    entity_counts: dict[str, int] = {}
    points_raw: list[tuple[float, float, float]] = []
    total_entities = 0
    edge_loop_sizes: dict[int, int] = {}
    poly_loop_sizes: dict[int, int] = {}
    face_bound_loop: dict[int, int] = {}
    face_bounds_map: list[list[int]] = []

    unit_name = "METRE"
    unit_scale_m = 1.0
    found_conv_length_unit = False
    si_length_scale: float | None = None
    si_length_name: str | None = None

    for stmt_m in re.finditer(r"#(\d+)\s*=\s*(.*?)\s*;", body, flags=re.DOTALL):
        eid = int(stmt_m.group(1))
        rhs = stmt_m.group(2).strip()
        if not rhs:
            continue
        total_entities += 1

        # Identify entity type(s) — handle both simple `TYPE(...)` and complex `( TYPE1(...) TYPE2(...) )`
        if rhs.startswith("("):
            sub_types = re.findall(r"([A-Z][A-Z0-9_]*)\s*\(", rhs)
            for st in sub_types:
                entity_counts[st] = entity_counts.get(st, 0) + 1
            upper_rhs = rhs.upper()
            # Complex unit parsing
            if "CONVERSION_BASED_UNIT" in upper_rhs and ("LENGTH_UNIT" in upper_rhs or "PLANE_ANGLE_UNIT" not in upper_rhs):
                cm = re.search(r"CONVERSION_BASED_UNIT\s*\(\s*'([^']+)'", rhs, re.IGNORECASE)
                if cm:
                    cname = cm.group(1).strip().upper()
                    if cname in ("INCH", "INCHES", "IN"):
                        unit_name, unit_scale_m, found_conv_length_unit = "INCH", 0.0254, True
                    elif cname in ("FOOT", "FEET", "FT"):
                        unit_name, unit_scale_m, found_conv_length_unit = "FOOT", 0.3048, True
                    elif cname in ("MILLIMETRE", "MILLIMETER", "MM"):
                        unit_name, unit_scale_m, found_conv_length_unit = "MILLIMETRE", 0.001, True
                    elif cname in ("CENTIMETRE", "CENTIMETER", "CM"):
                        unit_name, unit_scale_m, found_conv_length_unit = "CENTIMETRE", 0.01, True
            if "SI_UNIT" in upper_rhs and "LENGTH_UNIT" in upper_rhs and "PLANE_ANGLE_UNIT" not in upper_rhs:
                sm = re.search(r"SI_UNIT\s*\(\s*(\.[A-Z]+\.|\$)\s*,\s*\.METRE\.\s*\)", rhs, re.IGNORECASE)
                if sm:
                    pref = sm.group(1).upper()
                    if pref == ".MILLI.":
                        si_length_name, si_length_scale = "MILLIMETRE", 0.001
                    elif pref == ".CENTI.":
                        si_length_name, si_length_scale = "CENTIMETRE", 0.01
                    elif pref == ".MICRO.":
                        si_length_name, si_length_scale = "MICROMETRE", 1e-6
                    else:
                        si_length_name, si_length_scale = "METRE", 1.0
            continue

        tm = re.match(r"([A-Z][A-Z0-9_]*)\s*\((.*)\)\s*$", rhs, flags=re.DOTALL | re.IGNORECASE)
        if not tm:
            continue
        etype = tm.group(1).upper()
        eargs = tm.group(2)
        entity_counts[etype] = entity_counts.get(etype, 0) + 1

        if etype == "CARTESIAN_POINT":
            pm = re.search(
                r"\(\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s*,\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)(?:\s*,\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?))?\s*\)",
                eargs,
            )
            if pm:
                px = float(pm.group(1))
                py = float(pm.group(2))
                pz = float(pm.group(3)) if pm.group(3) is not None else 0.0
                points_raw.append((px, py, pz))
        elif etype == "CONVERSION_BASED_UNIT":
            cm = re.match(r"\s*'([^']+)'", eargs)
            if cm:
                cname = cm.group(1).strip().upper()
                if cname in ("INCH", "INCHES", "IN"):
                    unit_name, unit_scale_m, found_conv_length_unit = "INCH", 0.0254, True
                elif cname in ("FOOT", "FEET", "FT"):
                    unit_name, unit_scale_m, found_conv_length_unit = "FOOT", 0.3048, True
                elif cname in ("MILLIMETRE", "MILLIMETER", "MM"):
                    unit_name, unit_scale_m, found_conv_length_unit = "MILLIMETRE", 0.001, True
        elif etype == "SI_UNIT":
            sm = re.search(r"(\.[A-Z]+\.|\$)\s*,\s*\.METRE\.", eargs, re.IGNORECASE)
            if sm:
                pref = sm.group(1).upper()
                if pref == ".MILLI.":
                    si_length_name, si_length_scale = "MILLIMETRE", 0.001
                elif pref == ".CENTI.":
                    si_length_name, si_length_scale = "CENTIMETRE", 0.01
                elif pref == ".MICRO.":
                    si_length_name, si_length_scale = "MICROMETRE", 1e-6
                else:
                    si_length_name, si_length_scale = "METRE", 1.0
        elif etype == "EDGE_LOOP":
            refs = re.findall(r"#(\d+)", eargs)
            edge_loop_sizes[eid] = len(refs)
        elif etype == "POLY_LOOP":
            refs = re.findall(r"#(\d+)", eargs)
            poly_loop_sizes[eid] = len(refs)
        elif etype in ("FACE_OUTER_BOUND", "FACE_BOUND"):
            refs = re.findall(r"#(\d+)", eargs)
            if refs:
                face_bound_loop[eid] = int(refs[0])
        elif etype in ("ADVANCED_FACE", "FACE_SURFACE"):
            bm = re.search(r"\(([^)]*)\)", eargs)
            if bm:
                face_bounds_map.append([int(x) for x in re.findall(r"#(\d+)", bm.group(1))])

    if not found_conv_length_unit and si_length_scale is not None and si_length_name is not None:
        unit_name = si_length_name
        unit_scale_m = si_length_scale

    # Estimate triangle count from face loops
    tri_count = 0
    for bounds in face_bounds_map:
        face_tris = 0
        for bid in bounds:
            lid = face_bound_loop.get(bid)
            if lid is not None:
                n_e = edge_loop_sizes.get(lid) or poly_loop_sizes.get(lid) or 0
                if n_e >= 3:
                    face_tris = max(face_tris, n_e - 2)
        tri_count += max(1, face_tris)
    if tri_count == 0:
        tri_count = entity_counts.get("ADVANCED_FACE", 0) + entity_counts.get("FACE_SURFACE", 0)

    # Bounding box in mm
    scale_to_mm = unit_scale_m * 1000.0
    if points_raw:
        xs = [p[0] * scale_to_mm for p in points_raw]
        ys = [p[1] * scale_to_mm for p in points_raw]
        zs = [p[2] * scale_to_mm for p in points_raw]
        min_mm = [round(min(xs), 3), round(min(ys), 3), round(min(zs), 3)]
        max_mm = [round(max(xs), 3), round(max(ys), 3), round(max(zs), 3)]
        size_mm = [round(max_mm[i] - min_mm[i], 3) for i in range(3)]
    else:
        min_mm = [0.0, 0.0, 0.0]
        max_mm = [0.0, 0.0, 0.0]
        size_mm = [0.0, 0.0, 0.0]

    bspline_count = (
        entity_counts.get("B_SPLINE_SURFACE", 0)
        + entity_counts.get("B_SPLINE_SURFACE_WITH_KNOTS", 0)
        + entity_counts.get("RATIONAL_B_SPLINE_SURFACE", 0)
    )
    key_entities = {
        "CARTESIAN_POINT": entity_counts.get("CARTESIAN_POINT", 0),
        "ADVANCED_FACE": entity_counts.get("ADVANCED_FACE", 0),
        "CYLINDRICAL_SURFACE": entity_counts.get("CYLINDRICAL_SURFACE", 0),
        "B_SPLINE_SURFACE": bspline_count,
        "CONVERSION_BASED_UNIT": entity_counts.get("CONVERSION_BASED_UNIT", 0),
        "SI_UNIT": entity_counts.get("SI_UNIT", 0),
        "STYLED_ITEM": entity_counts.get("STYLED_ITEM", 0),
        "NAUO": entity_counts.get("NEXT_ASSEMBLY_USAGE_OCCURRENCE", 0),
    }

    return {
        "ok": True,
        "mode": "step",
        "source": source,
        "schema": schema_name,
        "unit": unit_name,
        "unit_scale_m": unit_scale_m,
        "total_entities": total_entities,
        "entities": key_entities,
        "entity_counts": entity_counts,
        "bbox": {"min_mm": min_mm, "max_mm": max_mm, "size_mm": size_mm},
        "triangle_count": tri_count,
    }


# ============================================================================
# Exporters: GLB (glTF 2.0), valid STEP AP242, STL, OBJ, HLR SVG Blueprint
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
    json_raw = _strict_json_dumps(gltf).encode("utf-8")
    json_pad = (4 - (len(json_raw) % 4)) % 4
    json_chunk = json_raw + (b" " * json_pad)

    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    header = struct.pack("<3I", 0x46546C67, 2, total_len)
    j_hdr = struct.pack("<2I", len(json_chunk), 0x4E4F534A)
    b_hdr = struct.pack("<2I", len(bin_chunk), 0x004E4942)
    payload = header + j_hdr + json_chunk + b_hdr + bin_chunk
    path.write_bytes(payload)
    return len(payload)


def _norm3(x: float, y: float, z: float, fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    l = math.sqrt(x * x + y * y + z * z)
    if l < 1e-12:
        return fallback
    return (x / l, y / l, z / l)


def _write_step_ap242(path: Path, verts: list[float], name: str, bbox_mm: list[float]) -> int:
    """Write valid ISO 10303-21 AP242 STEP with outward CCW PLANE + AXIS2_PLACEMENT_3D + DIRECTION +
    ADVANCED_FACE + CLOSED_SHELL + MANIFOLD_SOLID_BREP + STYLED_ITEM + valid AP242 PMI."""
    v_cnt = len(verts) // 12
    safe = re.sub(r"[^A-Za-z0-9_]", "_", name)
    bw = bbox_mm[0] if bbox_mm else 0.0
    iso_now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    lines = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('Flint v6 CAD MCP ISO 10303-21 AP242 + STYLED_ITEM + PMI'),'2;1');",
        f"FILE_NAME('{safe}_ap242.step','{iso_now}',('Flint Engine'),('Flint v6 CAD MCP'),'','','');",
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));",
        "ENDSEC;",
        "DATA;",
        "#1=APPLICATION_CONTEXT('managed model based 3d engineering');",
        "#2=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');",
        "#3=PRODUCT_CONTEXT('',#1,'mechanical');",
        f"#4=PRODUCT('{safe}','{safe}','',(#3));",
        "#5=PRODUCT_DEFINITION_FORMATION('','',#4);",
        "#6=PRODUCT_DEFINITION('design','',#5,#2);",
        "#7=PRODUCT_DEFINITION_SHAPE('','',#6);",
        "#8=COLOUR_RGB('PartAlbedo',0.620000,0.720000,0.860000);",
        "#9=FILL_AREA_STYLE_COLOUR('SurfaceFill',#8);",
        "#10=FILL_AREA_STYLE('FillStyle',(#9));",
        "#11=SURFACE_STYLE_FILL_AREA(#10);",
        "#12=SURFACE_SIDE_STYLE('SideStyle',(#11));",
        "#13=SURFACE_STYLE_USAGE(.BOTH.,#12);",
        "#14=PRESENTATION_STYLE_ASSIGNMENT((#13));",
        "#15=( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );",
        "#16=( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) );",
        "#17=( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() );",
        "#18=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.0E-5),#15,'distance_accuracy_value','');",
        "#19=( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#18)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#15,#16,#17)) REPRESENTATION_CONTEXT('3D','MM') );",
    ]
    eid = 20
    face_ids: list[str] = []
    for t in range(0, v_cnt - 2, 3):
        o0, o1, o2 = t * 12, (t + 1) * 12, (t + 2) * 12
        # CAD Z-up coordinates in mm: (x, z, y) * 100.
        # Because (x, y, z) -> (x, z, y) is a reflection (det = -1), swap (p1, p2)
        # so triangle winding stays CCW and computed face normals `dn` point OUTWARD.
        a = (verts[o0] * 100.0, verts[o0 + 2] * 100.0, verts[o0 + 1] * 100.0)
        b = (verts[o2] * 100.0, verts[o2 + 2] * 100.0, verts[o2 + 1] * 100.0)
        c = (verts[o1] * 100.0, verts[o1 + 2] * 100.0, verts[o1 + 1] * 100.0)
        e01 = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        e12 = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
        e20 = (a[0] - c[0], a[1] - c[1], a[2] - c[2])
        e02 = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
        l01 = math.sqrt(e01[0] ** 2 + e01[1] ** 2 + e01[2] ** 2)
        l12 = math.sqrt(e12[0] ** 2 + e12[1] ** 2 + e12[2] ** 2)
        l20 = math.sqrt(e20[0] ** 2 + e20[1] ** 2 + e20[2] ** 2)
        if l01 < 1e-9 or l12 < 1e-9 or l20 < 1e-9:
            continue

        nx = e01[1] * e02[2] - e01[2] * e02[1]
        ny = e01[2] * e02[0] - e01[0] * e02[2]
        nz = e01[0] * e02[1] - e01[1] * e02[0]
        if math.sqrt(nx * nx + ny * ny + nz * nz) < 1e-12:
            continue
        dn = _norm3(nx, ny, nz, (0.0, 0.0, 1.0))
        d01 = (e01[0] / l01, e01[1] / l01, e01[2] / l01)
        d12 = (e12[0] / l12, e12[1] / l12, e12[2] / l12)
        d20 = (e20[0] / l20, e20[1] / l20, e20[2] / l20)

        p0, p1, p2 = eid, eid + 1, eid + 2
        vp0, vp1, vp2 = eid + 3, eid + 4, eid + 5
        dr01, v01, ln01, ec01, oe01 = eid + 6, eid + 7, eid + 8, eid + 9, eid + 10
        dr12, v12, ln12, ec12, oe12 = eid + 11, eid + 12, eid + 13, eid + 14, eid + 15
        dr20, v20, ln20, ec20, oe20 = eid + 16, eid + 17, eid + 18, eid + 19, eid + 20
        el, fb, dir_n, dir_r, ax, pl, af = eid + 21, eid + 22, eid + 23, eid + 24, eid + 25, eid + 26, eid + 27
        eid += 28

        lines.append(f"#{p0}=CARTESIAN_POINT('',({a[0]:.6f},{a[1]:.6f},{a[2]:.6f}));")
        lines.append(f"#{p1}=CARTESIAN_POINT('',({b[0]:.6f},{b[1]:.6f},{b[2]:.6f}));")
        lines.append(f"#{p2}=CARTESIAN_POINT('',({c[0]:.6f},{c[1]:.6f},{c[2]:.6f}));")
        lines.append(f"#{vp0}=VERTEX_POINT('',#{p0});")
        lines.append(f"#{vp1}=VERTEX_POINT('',#{p1});")
        lines.append(f"#{vp2}=VERTEX_POINT('',#{p2});")
        lines.append(f"#{dr01}=DIRECTION('',({d01[0]:.6f},{d01[1]:.6f},{d01[2]:.6f}));")
        lines.append(f"#{v01}=VECTOR('',#{dr01},{l01:.6f});")
        lines.append(f"#{ln01}=LINE('',#{p0},#{v01});")
        lines.append(f"#{ec01}=EDGE_CURVE('',#{vp0},#{vp1},#{ln01},.T.);")
        lines.append(f"#{oe01}=ORIENTED_EDGE('',*,*,#{ec01},.T.);")
        lines.append(f"#{dr12}=DIRECTION('',({d12[0]:.6f},{d12[1]:.6f},{d12[2]:.6f}));")
        lines.append(f"#{v12}=VECTOR('',#{dr12},{l12:.6f});")
        lines.append(f"#{ln12}=LINE('',#{p1},#{v12});")
        lines.append(f"#{ec12}=EDGE_CURVE('',#{vp1},#{vp2},#{ln12},.T.);")
        lines.append(f"#{oe12}=ORIENTED_EDGE('',*,*,#{ec12},.T.);")
        lines.append(f"#{dr20}=DIRECTION('',({d20[0]:.6f},{d20[1]:.6f},{d20[2]:.6f}));")
        lines.append(f"#{v20}=VECTOR('',#{dr20},{l20:.6f});")
        lines.append(f"#{ln20}=LINE('',#{p2},#{v20});")
        lines.append(f"#{ec20}=EDGE_CURVE('',#{vp2},#{vp0},#{ln20},.T.);")
        lines.append(f"#{oe20}=ORIENTED_EDGE('',*,*,#{ec20},.T.);")
        lines.append(f"#{el}=EDGE_LOOP('',(#{oe01},#{oe12},#{oe20}));")
        lines.append(f"#{fb}=FACE_OUTER_BOUND('',#{el},.T.);")
        lines.append(f"#{dir_n}=DIRECTION('',({dn[0]:.6f},{dn[1]:.6f},{dn[2]:.6f}));")
        lines.append(f"#{dir_r}=DIRECTION('',({d01[0]:.6f},{d01[1]:.6f},{d01[2]:.6f}));")
        lines.append(f"#{ax}=AXIS2_PLACEMENT_3D('',#{p0},#{dir_n},#{dir_r});")
        lines.append(f"#{pl}=PLANE('',#{ax});")
        lines.append(f"#{af}=ADVANCED_FACE('',(#{fb}),#{pl},.T.);")
        face_ids.append(f"#{af}")

    sh, br, rep, sdr, st = eid, eid + 1, eid + 2, eid + 3, eid + 4
    sa, df, dm, lmw_w, dcr, lmw_f, fl = eid + 5, eid + 6, eid + 7, eid + 8, eid + 9, eid + 10, eid + 11
    lines.append(f"#{sh}=CLOSED_SHELL('',({','.join(face_ids)}));")
    lines.append(f"#{br}=MANIFOLD_SOLID_BREP('{safe}',#{sh});")
    lines.append(f"#{rep}=ADVANCED_BREP_SHAPE_REPRESENTATION('{safe}',(#{br}),#19);")
    lines.append(f"#{sdr}=SHAPE_DEFINITION_REPRESENTATION(#7,#{rep});")
    lines.append(f"#{st}=STYLED_ITEM('PartStyle',(#14),#{br});")
    lines.append(f"#{sa}=SHAPE_ASPECT('PrimaryDatumSurface','',#7,.T.);")
    lines.append(f"#{df}=DATUM_FEATURE('A','Primary Datum Plane',#7,.T.);")
    lines.append(f"#{dm}=DIMENSIONAL_SIZE(#{sa},'EnvelopeWidth');")
    lines.append(f"#{lmw_w}=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({bw:.6f}),#15);")
    lines.append(f"#{dcr}=DIMENSIONAL_CHARACTERISTIC_REPRESENTATION(#{dm},#{lmw_w});")
    lines.append(f"#{lmw_f}=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.020000),#15);")
    lines.append(f"#{fl}=FLATNESS_TOLERANCE('DatumA_Flatness','',#{lmw_f},#{sa});")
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


def _extract_sharp_edges_from_verts(verts: list[float]) -> list[float]:
    """Fallback sharp-edge extractor (dihedral > 20 deg or boundary) when WASM edges buffer is absent."""
    n_tri = (len(verts) // 12) // 3
    edge_map: dict[tuple[tuple[int, int, int], tuple[int, int, int]], list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]] = {}
    for t in range(n_tri):
        pts = []
        o0 = (t * 3) * 12
        nrm = (verts[o0 + 3], verts[o0 + 4], verts[o0 + 5])
        for k in range(3):
            o = (t * 3 + k) * 12
            pts.append((verts[o], verts[o + 1], verts[o + 2]))
        for i in range(3):
            a, b = pts[i], pts[(i + 1) % 3]
            ka = (round(a[0] * 1000), round(a[1] * 1000), round(a[2] * 1000))
            kb = (round(b[0] * 1000), round(b[1] * 1000), round(b[2] * 1000))
            key = (ka, kb) if ka <= kb else (kb, ka)
            edge_map.setdefault(key, []).append((a, b, nrm))
    out: list[float] = []
    for entries in edge_map.values():
        keep = len(entries) == 1
        if not keep and len(entries) >= 2:
            n0, n1 = entries[0][2], entries[1][2]
            if n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2] < 0.94:
                keep = True
        if keep:
            a, b, _ = entries[0]
            out.extend((a[0], a[1], a[2], 0.08, 0.14, 0.20, 0.55))
            out.extend((b[0], b[1], b[2], 0.08, 0.14, 0.20, 0.55))
    return out


def _hlr_project_view(
    verts: list[float],
    edges: list[float],
    u_fn: Any,
    v_fn: Any,
    d_fn: Any,
    cx: float,
    cy: float,
    scale: float,
) -> tuple[str, str, int, int]:
    """Grid-accelerated exact triangle-depth Hidden-Line Removal (returns visible_path, hidden_path, vis_cnt, hid_cnt)."""
    n_tri = (len(verts) // 12) // 3
    tris_2d: list[tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float]] = []
    g_min_x = float("inf")
    g_max_x = float("-inf")
    g_min_y = float("inf")
    g_max_y = float("-inf")

    for t in range(n_tri):
        o0, o1, o2 = (t * 3) * 12, (t * 3 + 1) * 12, (t * 3 + 2) * 12
        ax, ay, az = u_fn(verts[o0], verts[o0 + 1], verts[o0 + 2]), v_fn(verts[o0], verts[o0 + 1], verts[o0 + 2]), d_fn(verts[o0], verts[o0 + 1], verts[o0 + 2])
        bx, by, bz = u_fn(verts[o1], verts[o1 + 1], verts[o1 + 2]), v_fn(verts[o1], verts[o1 + 1], verts[o1 + 2]), d_fn(verts[o1], verts[o1 + 1], verts[o1 + 2])
        cx2, cy2, cz2 = u_fn(verts[o2], verts[o2 + 1], verts[o2 + 2]), v_fn(verts[o2], verts[o2 + 1], verts[o2 + 2]), d_fn(verts[o2], verts[o2 + 1], verts[o2 + 2])
        denom = (by - cy2) * (ax - cx2) + (cx2 - bx) * (ay - cy2)
        if abs(denom) <= 1e-7:
            continue
        min_x = min(ax, bx, cx2)
        max_x = max(ax, bx, cx2)
        min_y = min(ay, by, cy2)
        max_y = max(ay, by, cy2)
        if min_x < g_min_x: g_min_x = min_x
        if max_x > g_max_x: g_max_x = max_x
        if min_y < g_min_y: g_min_y = min_y
        if max_y > g_max_y: g_max_y = max_y
        tris_2d.append((ax, ay, az, bx, by, bz, cx2, cy2, cz2, min_x, max_x, min_y, max_y, 1.0 / denom))

    # Build 16x16 2D uniform grid for fast O(1)-cell triangle depth queries
    grid_n = 16
    span_x = max(1e-4, g_max_x - g_min_x) if tris_2d else 1.0
    span_y = max(1e-4, g_max_y - g_min_y) if tris_2d else 1.0
    inv_dx = grid_n / span_x
    inv_dy = grid_n / span_y
    grid: list[list[int]] = [[] for _ in range(grid_n * grid_n)]
    for ti, tr in enumerate(tris_2d):
        ix0 = max(0, min(grid_n - 1, int((tr[9] - g_min_x) * inv_dx)))
        ix1 = max(0, min(grid_n - 1, int((tr[10] - g_min_x) * inv_dx)))
        iy0 = max(0, min(grid_n - 1, int((tr[11] - g_min_y) * inv_dy)))
        iy1 = max(0, min(grid_n - 1, int((tr[12] - g_min_y) * inv_dy)))
        for iy in range(iy0, iy1 + 1):
            row_off = iy * grid_n
            for ix in range(ix0, ix1 + 1):
                grid[row_off + ix].append(ti)

    def _is_occluded(px: float, py: float, pz: float) -> bool:
        if not tris_2d:
            return False
        if px < g_min_x or px > g_max_x or py < g_min_y or py > g_max_y:
            return False
        ix = max(0, min(grid_n - 1, int((px - g_min_x) * inv_dx)))
        iy = max(0, min(grid_n - 1, int((py - g_min_y) * inv_dy)))
        for ti in grid[iy * grid_n + ix]:
            tr = tris_2d[ti]
            if px < tr[9] or px > tr[10] or py < tr[11] or py > tr[12]:
                continue
            l0 = ((tr[4] - tr[7]) * (px - tr[6]) + (tr[6] - tr[3]) * (py - tr[7])) * tr[13]
            l1 = ((tr[7] - tr[1]) * (px - tr[6]) + (tr[0] - tr[6]) * (py - tr[7])) * tr[13]
            l2 = 1.0 - l0 - l1
            if l0 >= -1e-4 and l1 >= -1e-4 and l2 >= -1e-4:
                z_tri = l0 * tr[2] + l1 * tr[5] + l2 * tr[8]
                if z_tri > pz + 0.012:
                    return True
        return False

    vis: list[str] = []
    hid: list[str] = []
    n_edge = (len(edges) // 7) // 2
    for e in range(n_edge):
        o0 = (e * 2) * 7
        o1 = (e * 2 + 1) * 7
        # Skip cyan cross-section loop edges (drawn separately in Section A-A)
        if edges[o0 + 5] > 0.9 and edges[o0 + 4] > 0.85:
            continue
        x0, y0, z0 = u_fn(edges[o0], edges[o0 + 1], edges[o0 + 2]), v_fn(edges[o0], edges[o0 + 1], edges[o0 + 2]), d_fn(edges[o0], edges[o0 + 1], edges[o0 + 2])
        x1, y1, z1 = u_fn(edges[o1], edges[o1 + 1], edges[o1 + 2]), v_fn(edges[o1], edges[o1 + 1], edges[o1 + 2]), d_fn(edges[o1], edges[o1 + 1], edges[o1 + 2])
        if math.hypot(x1 - x0, y1 - y0) < 1e-4:
            continue
        mx, my, mz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        seg = f"M{cx + x0 * scale:.1f},{cy - y0 * scale:.1f}L{cx + x1 * scale:.1f},{cy - y1 * scale:.1f}"
        if _is_occluded(mx, my, mz):
            hid.append(seg)
        else:
            vis.append(seg)

    return ("".join(vis), "".join(hid), len(vis), len(hid))


def _write_svg_blueprint(
    path: Path,
    state: dict[str, Any],
    verts: list[float],
    edges: list[float],
    sec_segs: list[float],
    name: str,
) -> int:
    """Write a 1200x900 HLR engineering blueprint SVG (Top Plan + Front Elevation + Section A-A)."""
    size_mm = state["bbox"]["size_mm"]
    min_mm = state["bbox"]["min_mm"]
    max_mm = state["bbox"]["max_mm"]
    bw, bh, bd = float(size_mm[0]), float(size_mm[1]), float(size_mm[2])
    y_mid_w = 0.5 * (float(min_mm[1]) + float(max_mm[1])) / 100.0
    x_mid_w = 0.5 * (float(min_mm[0]) + float(max_mm[0])) / 100.0
    z_mid_w = 0.5 * (float(min_mm[2]) + float(max_mm[2])) / 100.0

    use_edges = edges if len(edges) >= 14 else _extract_sharp_edges_from_verts(verts)
    max_dim_w = max(0.5, max(bw, bh, bd) / 100.0)
    scale = min(130.0, 290.0 / max_dim_w)

    top_vis, top_hid, top_vc, top_hc = _hlr_project_view(
        verts, use_edges,
        lambda x, y, z: x - x_mid_w,
        lambda x, y, z: -(z - z_mid_w),
        lambda x, y, z: y,
        310.0, 245.0, scale,
    )
    front_vis, front_hid, front_vc, front_hc = _hlr_project_view(
        verts, use_edges,
        lambda x, y, z: x - x_mid_w,
        lambda x, y, z: y - y_mid_w,
        lambda x, y, z: z,
        890.0, 250.0, scale,
    )

    seg_cnt = len(sec_segs) // 4
    sec_parts: list[str] = []
    for i in range(seg_cnt):
        x0 = 310.0 + (sec_segs[i * 4 + 0] - x_mid_w) * scale
        z0 = 675.0 + (sec_segs[i * 4 + 1] - z_mid_w) * scale
        x1 = 310.0 + (sec_segs[i * 4 + 2] - x_mid_w) * scale
        z1 = 675.0 + (sec_segs[i * 4 + 3] - z_mid_w) * scale
        sec_parts.append(f"M{x0:.1f},{z0:.1f}L{x1:.1f},{z1:.1f}")
    sec_path = "".join(sec_parts)

    y_cut_w = float(state.get("y_cut_world", y_mid_w))
    y_cut_svg = 250.0 - (y_cut_w - y_mid_w) * scale
    safe_name = name.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 900" width="1200" height="900">\n'
        '  <rect width="1200" height="900" fill="#07101c"/>\n'
        '  <rect x="18" y="18" width="1164" height="864" fill="none" stroke="#1e3a5f" stroke-width="2"/>\n'
        '  <line x1="600" y1="18" x2="600" y2="882" stroke="#162840" stroke-width="1" stroke-dasharray="6 4"/>\n'
        '  <line x1="18" y1="455" x2="1182" y2="455" stroke="#162840" stroke-width="1" stroke-dasharray="6 4"/>\n'
        f'  <text x="34" y="46" fill="#38bdf8" font-family="monospace" font-size="14" font-weight="700">TOP PLAN HLR (+Y) · {top_vc} VIS / {top_hc} HIDDEN</text>\n'
        f'  <text x="618" y="46" fill="#38bdf8" font-family="monospace" font-size="14" font-weight="700">FRONT ELEVATION HLR (+Z) · {front_vc} VIS / {front_hc} HIDDEN</text>\n'
        f'  <text x="34" y="484" fill="#34d399" font-family="monospace" font-size="14" font-weight="700">SECTION A-A @ Y = {y_cut_w * 100.0:.1f} mm ({seg_cnt} SEGS)</text>\n'
        f'  <path id="top-hidden" d="{top_hid}" fill="none" stroke="#475569" stroke-width="1.1" stroke-dasharray="5 4"/>\n'
        f'  <path id="top-visible" d="{top_vis}" fill="none" stroke="#7dd3fc" stroke-width="1.65" stroke-linecap="round"/>\n'
        f'  <path id="front-hidden" d="{front_hid}" fill="none" stroke="#475569" stroke-width="1.1" stroke-dasharray="5 4"/>\n'
        f'  <path id="front-visible" d="{front_vis}" fill="none" stroke="#7dd3fc" stroke-width="1.65" stroke-linecap="round"/>\n'
        f'  <line x1="650" y1="{y_cut_svg:.1f}" x2="1115" y2="{y_cut_svg:.1f}" stroke="#34d399" stroke-width="1.8" stroke-dasharray="10 5"/>\n'
        f'  <text x="644" y="{y_cut_svg + 4:.1f}" fill="#34d399" text-anchor="end" font-family="monospace" font-size="12">A-A</text>\n'
        f'  <path id="section-aa" d="{sec_path}" fill="none" stroke="#22d3ee" stroke-width="2.4" stroke-linecap="round"/>\n'
        '  <rect x="620" y="495" width="540" height="365" rx="8" fill="#0c1626" stroke="#223a5e" stroke-width="1.5"/>\n'
        f'  <text x="644" y="534" fill="#e2e8f0" font-family="monospace" font-size="18" font-weight="700">FLINT V6 BLUEPRINT :: {safe_name}</text>\n'
        f'  <text x="644" y="576" fill="#94a3b8" font-family="monospace" font-size="13">BBOX {bw:.1f} x {bh:.1f} x {bd:.1f} mm | VOL {state["volume_cm3"]:.2f} cm3 | SEC {state["sec_area_cm2"]:.2f} cm2 | GENUS {state["genus"]}</text>\n'
        '  <text x="644" y="616" fill="#7dd3fc" font-family="monospace" font-size="12">SOLID = VISIBLE HLR EDGES · DASHED (5 4) = HIDDEN OCCLUDED EDGES</text>\n'
        '</svg>\n'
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
        if "code" not in args or not isinstance(args.get("code"), str) or not args["code"].strip():
            return {"ok": False, "error": "missing_required_param:code"}
        code = args["code"]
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
            "preset_id": params["preset_id"],
            "feature_step": res.get("feature_step", params["feature_step"]),
            "draft_deg": res.get("draft_deg", params["draft_deg"]),
            "ok": True,
        }
        if res.get("ast_ops_executed"):
            out["ast_ops"] = res["ast_ops_executed"]
        if res.get("fallback_reason"):
            out["fallback_reason"] = res["fallback_reason"]
        if lint_issues:
            out["lint"] = lint_issues
        return out

    def tool_inspect(self, args: dict[str, Any]) -> dict[str, Any]:
        native_op = args.get("native_op")
        step_path = args.get("step_path")
        step_text = args.get("step_text")
        if native_op is not None and str(native_op).strip():
            op_name = str(native_op).strip()
            extra = str(step_path).strip() if (op_name in ("step-import", "step-assembly", "iges-pmi-demo") and step_path is not None) else None
            return _run_native_cad_v6(op_name, extra_arg=extra)
        if step_path is not None and str(step_path).strip():
            p = Path(str(step_path))
            if not p.is_file():
                return {"ok": False, "error": f"step_file_not_found:{p}"}
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                return {"ok": False, "error": f"step_read_error:{exc}"}
            res = _inspect_step_text(txt, source=str(p))
            if res.get("ok") and NATIVE_CAD_BIN.is_file():
                nat = _run_native_cad_v6("step-import", extra_arg=str(p))
                if nat.get("ok"):
                    res["native_step"] = nat.get("result") or nat["output_lines"]
            return res
        if step_text is not None and str(step_text).strip():
            return _inspect_step_text(str(step_text), source="inline")

        if self.state is None:
            return {"ok": False, "error": "no_evaluated_model"}
        params = copy.deepcopy(self.state["params"])
        res = self.state["metrics"]
        if "y_cut" in args and args["y_cut"] is not None:
            new_y = max(0.05, min(0.95, _require_float("y_cut", args["y_cut"])))
            if abs(new_y - params["y_cut"]) > 1e-6:
                params["y_cut"] = new_y
                res = eval_geometry(params, include_mesh=False, force_fallback=self.force_fallback)

        pid = params["preset_id"]
        meta = PRESET_META[pid] if 0 <= pid < len(PRESET_META) else PRESET_META[0]
        return {
            "ok": True,
            "preset": meta["name"],
            "preset_id": pid,
            "syntax": params["syntax"],
            "feature_step": res.get("feature_step", params.get("feature_step", 4)),
            "draft_deg": res.get("draft_deg", params.get("draft_deg", 0.0)),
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
            raw_steps = args.get("steps", 1)
            steps = 1 if raw_steps is None else _require_int("steps", raw_steps)
            if steps < 1:
                return {
                    "ok": False,
                    "action": "rollback",
                    "error": "invalid_steps:must_be_>=_1",
                    "depth": len(self.tx_stack),
                }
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

        raw_formats = args.get("formats")
        if raw_formats is None:
            norm_formats = ["glb", "step", "stl", "obj", "svg"]
        else:
            if not isinstance(raw_formats, list) or len(raw_formats) == 0:
                return {"ok": False, "error": "invalid_formats:expected_non_empty_list"}
            norm_formats = []
            for fmt in raw_formats:
                if not isinstance(fmt, str):
                    return {"ok": False, "error": f"unsupported_format:{fmt}"}
                f = fmt.lower().strip()
                if f not in SUPPORTED_EXPORT_FORMATS:
                    return {"ok": False, "error": f"unsupported_format:{f}"}
                if f not in norm_formats:
                    norm_formats.append(f)

        out_dir = Path(args.get("out_dir") or tempfile.mkdtemp(prefix="flint_cad_export_"))
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = re.sub(r"[^A-Za-z0-9_\-]", "_", str(args.get("prefix", "flint_cad"))) or "flint_cad"

        params = self.state["params"]
        mesh_data = eval_geometry(params, include_mesh=True, force_fallback=self.force_fallback)
        verts: list[float] = mesh_data.get("verts_floats", [])
        edges: list[float] = mesh_data.get("edges_floats", [])
        sec_segs: list[float] = mesh_data.get("sec_segs", [])
        pid = params["preset_id"]
        meta = PRESET_META[pid] if 0 <= pid < len(PRESET_META) else PRESET_META[0]
        name = meta["name"]

        written: list[dict[str, Any]] = []
        for f in norm_formats:
            target = out_dir / f"{prefix}.{f}"
            if f == "glb":
                nbytes = _write_glb(target, verts, name)
            elif f == "step":
                nbytes = _write_step_ap242(target, verts, name, mesh_data["bbox"]["size_mm"])
            elif f == "stl":
                nbytes = _write_stl(target, verts, name)
            elif f == "obj":
                nbytes = _write_obj(target, verts, name)
            else:  # svg
                nbytes = _write_svg_blueprint(target, mesh_data, verts, edges, sec_segs, name)
            written.append({"format": f, "path": str(target), "bytes": nbytes})

        out: dict[str, Any] = {
            "ok": True,
            "out_dir": str(out_dir),
            "count": len(written),
            "files": written,
        }
        if mesh_data.get("fallback_reason"):
            out["fallback_reason"] = mesh_data["fallback_reason"]
        return out

    def handle_jsonrpc(self, req: Any) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 MCP message and return response dict (or None for notifications)."""
        if not isinstance(req, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
            }
        method = req.get("method")
        is_notification = "id" not in req
        req_id = req.get("id")
        if not isinstance(method, str) or not method:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: missing method"},
            }

        raw_params = req.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: expected object"},
            }

        if is_notification or method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "flint-cad-mcp", "version": "6.1.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            raw_args = params.get("arguments")
            if raw_args is None:
                tool_args: dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                tool_args = raw_args
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: arguments must be an object"},
                }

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
            try:
                res = dispatch[tool_name](tool_args)
            except Exception as exc:
                res = {"ok": False, "error": f"tool_exception:{type(exc).__name__}:{exc}"}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": _strict_json_dumps(res)}],
                    "isError": not bool(res.get("ok", False)),
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def _write_rpc_frame(stdout_buf: BinaryIO, obj: dict[str, Any], use_cl: bool) -> None:
    payload = _strict_json_dumps(obj).encode("utf-8")
    if use_cl:
        stdout_buf.write(f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload)
    else:
        stdout_buf.write(payload + b"\n")
    stdout_buf.flush()


def _read_exact(stdin_buf: BinaryIO, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stdin_buf.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def serve_stdio(
    stdin_buf: BinaryIO | None = None,
    stdout_buf: BinaryIO | None = None,
    server: FlintCadMcpServer | None = None,
) -> None:
    """Serve JSON-RPC 2.0 MCP over stdin/stdout (supports NDJSON and multi-header Content-Length framing)."""
    srv = server if server is not None else FlintCadMcpServer()
    in_b = stdin_buf if stdin_buf is not None else sys.stdin.buffer
    out_b = stdout_buf if stdout_buf is not None else sys.stdout.buffer

    while True:
        line = in_b.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue

        use_cl = False
        low_stripped = stripped.lower()
        is_header_line = (
            low_stripped.startswith(b"content-length:")
            or low_stripped.startswith(b"content-type:")
        )
        if is_header_line:
            use_cl = True
            headers: dict[str, bytes] = {}
            first_k, first_v = stripped.split(b":", 1)
            headers[first_k.strip().lower()] = first_v.strip()
            while True:
                hdr = in_b.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
                hs = hdr.strip()
                if b":" in hs:
                    hk, hv = hs.split(b":", 1)
                    headers[hk.strip().lower()] = hv.strip()

            cl_raw = headers.get(b"content-length")
            if cl_raw is None:
                _write_rpc_frame(
                    out_b,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error: missing Content-Length header"}},
                    use_cl=True,
                )
                continue
            try:
                cl = int(cl_raw.decode("ascii"))
                if cl < 0 or cl > MAX_CONTENT_LENGTH:
                    raise ValueError("Content-Length out of bounds")
            except Exception as exc:
                _write_rpc_frame(
                    out_b,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: invalid Content-Length ({exc})"}},
                    use_cl=True,
                )
                continue

            raw_body = _read_exact(in_b, cl)
            if len(raw_body) < cl:
                _write_rpc_frame(
                    out_b,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: truncated body ({len(raw_body)}/{cl} bytes)"}},
                    use_cl=True,
                )
                break
        else:
            raw_body = stripped

        try:
            req = _strict_json_loads(raw_body.decode("utf-8"))
        except Exception as exc:
            _write_rpc_frame(
                out_b,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                use_cl=use_cl,
            )
            continue

        if not isinstance(req, dict):
            _write_rpc_frame(
                out_b,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: expected JSON object"}},
                use_cl=use_cl,
            )
            continue

        try:
            resp = srv.handle_jsonrpc(req)
        except Exception as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": req.get("id"),
                "error": {"code": -32603, "message": f"Internal error: {exc}"},
            }
        if resp is None:
            continue
        _write_rpc_frame(out_b, resp, use_cl=use_cl)


def _call_mcp_tool(srv: FlintCadMcpServer, rid: int, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    resp = srv.handle_jsonrpc({
        "jsonrpc": "2.0",
        "id": rid,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })
    assert resp is not None and "result" in resp, f"MCP error: {resp}"
    return json.loads(resp["result"]["content"][0]["text"])


def _parse_cl_stream(raw: bytes) -> list[dict[str, Any]]:
    """Decode one or more Content-Length framed JSON-RPC responses from a byte buffer."""
    out: list[dict[str, Any]] = []
    pos = 0
    while pos < len(raw):
        sep = raw.find(b"\r\n\r\n", pos)
        assert sep != -1, f"Expected Content-Length framing in stream: {raw[pos:]!r}"
        hdr_block = raw[pos:sep].decode("ascii")
        m = re.search(r"Content-Length:\s*(\d+)", hdr_block, re.IGNORECASE)
        assert m is not None, f"Missing Content-Length header in {hdr_block!r}"
        cl = int(m.group(1))
        body_start = sep + 4
        body = raw[body_start:body_start + cl]
        assert len(body) == cl
        out.append(json.loads(body.decode("utf-8")))
        pos = body_start + cl
    return out


def run_self_test() -> int:
    """Verify full JSON-RPC 2.0 protocol, custom AST, FeatureTree/Draft, valid AP242 STEP, HLR SVG, STEP inspect & error recovery."""
    print("=== Flint v6 4-Tool CAD MCP Server Self-Test ===")
    srv = FlintCadMcpServer()

    # 1. MCP initialize & tools/list (exact 4 tools: eval, inspect, tx, export)
    init_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "flint-cad-mcp"
    list_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert tool_names == ["eval", "inspect", "tx", "export"], f"Unexpected tools: {tool_names}"
    eval_props = list_resp["result"]["tools"][0]["inputSchema"]["properties"]
    assert eval_props["preset_id"]["maximum"] == 11
    assert "feature_step" in eval_props and "draft_deg" in eval_props
    assert eval_props["draft_deg"]["maximum"] == 12.0
    insp_props = list_resp["result"]["tools"][1]["inputSchema"]["properties"]
    assert "step_path" in insp_props and "step_text" in insp_props and "native_op" in insp_props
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

    # 2b. Live Custom AST eval (preset_id == 8, Preset 8 b123Code >= 8 ops, variables, continuations, Pos/GridLocations)
    custom_ast_code = (
        'base = plate(380, 320, 34, bore=44) | mat("steel")\n'
        'duct = loft(78, 56, 110) | on(base, gap=0.0) | mat("copper")\n'
        'cap  = cyl(72, 26, bore=44) | on(duct) | mat("titanium")\n'
        'nuts = hex(18, 22) | pattern_radial(6, r=138, y=34) | mat("brass")\n'
    )
    ev_ast = _call_mcp_tool(srv, 30, "eval", {"code": custom_ast_code, "preset_id": 8})
    assert ev_ast["ok"] is True and ev_ast["preset_id"] == 8
    assert ev_ast["tris"] > 0 and ev_ast["parts"] >= 4 and ev_ast.get("ast_ops", 0) == 9
    ev_ast_auto = _call_mcp_tool(srv, 301, "eval", {"code": 'base = box(200, 160, 30) | mat("steel")\npost = cyl(45, 70) | on(base, gap=0.0) | mat("copper")\n'})
    assert ev_ast_auto["ok"] is True and ev_ast_auto["preset_id"] == 8 and ev_ast_auto.get("ast_ops", 0) == 2

    # Preset 8 b123Code parity: scalar vars, RectangleRounded, extrude, named on(base), RegularPolygon, PolarLocations
    preset8_b123 = (
        "# Live build123d AST — real build123d ops, variables & PolarLocations!\n"
        "w = 380\n"
        "d = 320\n"
        'base = RectangleRounded(w, d, 40)\n'
        '  | extrude(34, bore=44)\n'
        '  | mat("steel")\n'
        'hub  = Cylinder(74, 90, bore=44) | on(base, gap=0.0) | mat("teal")\n'
        'bolts = RegularPolygon(18, 6) | extrude(24) | PolarLocations(138, 6, y=34) | mat("brass")\n'
    )
    b123_ops = compile_script_to_ops(preset8_b123)
    assert len(b123_ops) == 8, f"Expected Preset 8 b123Code to compile to 8 ops, got {len(b123_ops)}"
    assert abs(b123_ops[1][2] - 0.34) < 1e-6 and b123_ops[1][14] == 0.0, "Named on(base) must resolve base top Y=0.34"
    ev_b123 = _call_mcp_tool(srv, 302, "eval", {"code": preset8_b123})
    assert ev_b123["ok"] is True and ev_b123["preset_id"] == 8 and ev_b123.get("ast_ops") == 8
    assert ev_b123["tris"] > 0 and ev_b123["parts"] == 8

    # Single-truncation feature_step=2 accuracy on 8-op program (must run 4 ops, NOT double-truncated to 2!)
    ev_b123_s2 = _call_mcp_tool(srv, 303, "eval", {"code": preset8_b123, "preset_id": 8, "feature_step": 2})
    assert ev_b123_s2["ok"] is True and ev_b123_s2.get("ast_ops") == 4
    assert ev_b123_s2["parts"] == 4, f"Expected 4 parts at feature_step=2 (single truncation), got {ev_b123_s2['parts']}"

    # Verify GridLocations(sx, sy, nx, ny) vs pattern_grid(nx, nz, sx, sz), Pos(X=,Y=,Z=), revolve, shell, chamfer
    adv_code = (
        "s = 100 + 20\n"
        'encl = shell(s * 2, 180, 60, wall=10) | mat("slate")\n'
        'pul  = revolve(80, 25, 40) | Pos(X=10, Y=20, Z=75) | mat("brass")\n'
        'cham = box(50, 40, 30) | chamfer(6) | on(encl) | mat("steel")\n'
        'g1   = cyl(10, 20) | GridLocations(160, 120, 2, 3) | mat("copper")\n'
        'g2   = cyl(10, 20) | pattern_grid(3, 2, 160, 120) | mat("titanium")\n'
    )
    adv_ops = compile_script_to_ops(adv_code)
    assert len(adv_ops) == 15, f"Expected 1+1+1+6+6=15 ops, got {len(adv_ops)}"
    assert adv_ops[0][0] == 8.0 and abs(adv_ops[0][4] - 2.40) < 1e-6  # shell with scalar expr s*2=240mm
    assert adv_ops[1][0] == 7.0 and abs(adv_ops[1][1] - 0.10) < 1e-6 and abs(adv_ops[1][2] - 0.75) < 1e-6 and abs(adv_ops[1][3] - 0.20) < 1e-6  # Pos Z->cy!
    assert adv_ops[2][0] == 1.0 and abs(adv_ops[2][7] - 0.06) < 1e-6 and abs(adv_ops[2][2] - 0.60) < 1e-6  # chamfer & named on(encl)
    # GridLocations(160, 120, 2, 3): 2 columns in X (x = +/-0.80), 3 rows in Z (z = -1.2, 0, +1.2)
    g1_xs = sorted({round(op[1], 3) for op in adv_ops[3:9]})
    g1_zs = sorted({round(op[3], 3) for op in adv_ops[3:9]})
    assert g1_xs == [-0.8, 0.8] and g1_zs == [-1.2, 0.0, 1.2], f"GridLocations arg order wrong: xs={g1_xs} zs={g1_zs}"
    # pattern_grid(3, 2, 160, 120): 3 columns in X (x = -1.6, 0, +1.6), 2 rows in Z (z = +/-0.60)
    g2_xs = sorted({round(op[1], 3) for op in adv_ops[9:15]})
    g2_zs = sorted({round(op[3], 3) for op in adv_ops[9:15]})
    assert g2_xs == [-1.6, 0.0, 1.6] and g2_zs == [-0.6, 0.6], f"pattern_grid arg order wrong: xs={g2_xs} zs={g2_zs}"
    print(f"[PASS] Tool 1 eval (Live Custom AST + Preset 8 b123Code 8 ops + step2=4 single-truncation + Pos/GridLocations) -> backend={ev_b123['backend']}")

    # 2c. FeatureTree rollback (`feature_step`) + injection-molding `draft_deg`
    ev_step4 = _call_mcp_tool(srv, 31, "eval", {"code": forma_code, "feature_step": 4, "draft_deg": 0.0})
    insp_nodraft = _call_mcp_tool(srv, 311, "inspect", {})
    ev_step1 = _call_mcp_tool(srv, 32, "eval", {"code": forma_code, "feature_step": 1, "draft_deg": 0.0})
    assert ev_step4["ok"] and ev_step1["ok"]
    assert ev_step1["parts"] < ev_step4["parts"] or ev_step1["tris"] < ev_step4["tris"]
    ev_draft = _call_mcp_tool(srv, 33, "eval", {"code": forma_code, "feature_step": 4, "draft_deg": 8.0})
    insp_draft = _call_mcp_tool(srv, 331, "inspect", {})
    assert ev_draft["ok"] and ev_draft["draft_deg"] == 8.0
    assert insp_draft["section"]["area_cm2"] < insp_nodraft["section"]["area_cm2"]
    ev_draft_clamp = _call_mcp_tool(srv, 332, "eval", {"code": forma_code, "feature_step": 4, "draft_deg": 15.0})
    assert ev_draft_clamp["ok"] and ev_draft_clamp["draft_deg"] == 12.0, f"Expected draft_deg clamped to 12.0, got {ev_draft_clamp['draft_deg']}"
    print(f"[PASS] FeatureTree rollback (step1 parts={ev_step1['parts']} < step4 parts={ev_step4['parts']}) + draft_deg=8.0 & clamp 15->12")

    # 2d. Round-6 Preset 9 (T-Pipe Viviani Saddle + G2 Fillet + Bishop RMF S-Bend) + Native Kernel Bridge
    ev_p9_s1 = _call_mcp_tool(srv, 334, "eval", {"code": 't_pipe = cyl(76, 235) | fillet_saddle(r=18) | rmf_sweep()', "preset_id": 9, "feature_step": 1})
    ev_p9_s4 = _call_mcp_tool(srv, 335, "eval", {"code": 't_pipe = cyl(76, 235) | fillet_saddle(r=18) | rmf_sweep()', "preset_id": 9, "feature_step": 4})
    assert ev_p9_s1["ok"] and ev_p9_s4["ok"] and ev_p9_s4["preset_id"] == 9
    assert ev_p9_s1["parts"] == 1 and ev_p9_s4["parts"] == 4 and ev_p9_s4["tris"] > ev_p9_s1["tris"]
    if NATIVE_CAD_BIN.is_file():
        nat_info = _call_mcp_tool(srv, 336, "inspect", {"native_op": "info"})
        assert nat_info["ok"] is True and nat_info["mode"] == "native-cad-v6"
        assert nat_info.get("result", {}).get("module_count") == 14
        nat_assy = _call_mcp_tool(srv, 337, "inspect", {"native_op": "step-assembly"})
        assert nat_assy["ok"] is True and nat_assy.get("result", {}).get("watertight_bodies") == 2
        nat_cells = _call_mcp_tool(srv, 338, "inspect", {"native_op": "cells-demo"})
        assert nat_cells["ok"] is True and nat_cells.get("result", {}).get("cells") == 7
        nat_iges = _call_mcp_tool(srv, 339, "inspect", {"native_op": "iges-pmi-demo"})
        assert nat_iges["ok"] is True and nat_iges.get("result", {}).get("pmi_tols") == 2 and nat_iges.get("result", {}).get("bezier_vis", 0) > 0
        nat_sm = _call_mcp_tool(srv, 340, "inspect", {"native_op": "sheet-metal-demo"})
        assert nat_sm["ok"] is True and nat_sm.get("result", {}).get("bends") == 4
        nat_3mf = _call_mcp_tool(srv, 341, "inspect", {"native_op": "export-3mf-demo"})
        assert nat_3mf["ok"] is True and nat_3mf.get("result", {}).get("items") == 3
        nat_jp = _call_mcp_tool(srv, 342, "inspect", {"native_op": "joints-pdf-demo"})
        assert nat_jp["ok"] is True and nat_jp.get("result", {}).get("pdf_holes") == 2 and nat_jp.get("result", {}).get("collisions") == 0
        nat_trt = _call_mcp_tool(srv, 343, "inspect", {"native_op": "threert-hybrid"})
        assert nat_trt["ok"] is True and nat_trt.get("result", {}).get("wgsl_ok") is True and nat_trt.get("result", {}).get("spirv_valid") is True
        nat_ca = _call_mcp_tool(srv, 344, "inspect", {"native_op": "cad-agent"})
        assert nat_ca["ok"] is True and nat_ca.get("result", {}).get("tools_ok") is True
        nat_na = _call_mcp_tool(srv, 345, "inspect", {"native_op": "neko-anim"})
        assert nat_na["ok"] is True and nat_na.get("result", {}).get("presets", {}).get("preset_count") == 8
        nat_us = _call_mcp_tool(srv, 346, "inspect", {"native_op": "uspace-stream"})
        assert nat_us["ok"] is True and nat_us.get("result", {}).get("streamlink", {}).get("future_leaks") == 0
        nat_vq = _call_mcp_tool(srv, 347, "inspect", {"native_op": "vibe-qa"})
        assert nat_vq["ok"] is True and nat_vq.get("result", {}).get("report", {}).get("all_ok") is True
        nat_lx = _call_mcp_tool(srv, 348, "inspect", {"native_op": "luxcore-pt"})
        assert nat_lx["ok"] is True and nat_lx.get("result", {}).get("report", {}).get("all_ok") is True
        nat_mi = _call_mcp_tool(srv, 349, "inspect", {"native_op": "mitsuba-diff"})
        assert nat_mi["ok"] is True and nat_mi.get("result", {}).get("report", {}).get("all_ok") is True
        nat_as = _call_mcp_tool(srv, 350, "inspect", {"native_op": "appleseed-vfx"})
        assert nat_as["ok"] is True and nat_as.get("result", {}).get("report", {}).get("all_ok") is True
        nat_os = _call_mcp_tool(srv, 351, "inspect", {"native_op": "ospray-scivis"})
        assert nat_os["ok"] is True and nat_os.get("result", {}).get("report", {}).get("all_ok") is True
        nat_dp = _call_mcp_tool(srv, 352, "inspect", {"native_op": "depth-pro2"})
        assert nat_dp["ok"] is True and nat_dp.get("result", {}).get("report", {}).get("all_ok") is True
        nat_o3 = _call_mcp_tool(srv, 353, "inspect", {"native_op": "open3d-geom"})
        assert nat_o3["ok"] is True and nat_o3.get("result", {}).get("report", {}).get("all_ok") is True
        nat_sc = _call_mcp_tool(srv, 354, "inspect", {"native_op": "sections-sdf"})
        assert nat_sc["ok"] is True and nat_sc.get("result", {}).get("report", {}).get("all_ok") is True
        nat_jh = _call_mcp_tool(srv, 355, "inspect", {"native_op": "joe-higan"})
        assert nat_jh["ok"] is True and nat_jh.get("result", {}).get("report", {}).get("all_ok") is True
        nat_cs = _call_mcp_tool(srv, 356, "inspect", {"native_op": "char-studio"})
        assert nat_cs["ok"] is True and nat_cs.get("result", {}).get("report", {}).get("all_ok") is True
        nat_mr = _call_mcp_tool(srv, 357, "inspect", {"native_op": "merita-cleanup"})
        assert nat_mr["ok"] is True and nat_mr.get("result", {}).get("report", {}).get("all_ok") is True
        nat_sb = _call_mcp_tool(srv, 358, "inspect", {"native_op": "sotai-body"})
        assert nat_sb["ok"] is True and nat_sb.get("result", {}).get("report", {}).get("all_ok") is True
        nat_cv = _call_mcp_tool(srv, 359, "inspect", {"native_op": "cv-qa"})
        assert nat_cv["ok"] is True and nat_cv.get("result", {}).get("report", {}).get("all_ok") is True
        nat_cf = _call_mcp_tool(srv, 360, "inspect", {"native_op": "char-foundry"})
        assert nat_cf["ok"] is True and nat_cf.get("result", {}).get("report", {}).get("all_ok") is True
        nat_ap = _call_mcp_tool(srv, 361, "inspect", {"native_op": "anime-pilot"})
        assert nat_ap["ok"] is True and nat_ap.get("result", {}).get("report", {}).get("all_ok") is True
        nat_gis = _call_mcp_tool(srv, 362, "inspect", {"native_op": "gis-terrain"})
        assert nat_gis["ok"] is True and nat_gis.get("result", {}).get("report", {}).get("all_ok") is True
        nat_stv = _call_mcp_tool(srv, 363, "inspect", {"native_op": "step-three-view"})
        assert nat_stv["ok"] is True and nat_stv.get("result", {}).get("report", {}).get("all_ok") is True
        print(f"[PASS] Preset 9..11 + native 57-cmd bridge (info={nat_info['elapsed_ms']}ms, threert={nat_trt['elapsed_ms']}ms, cad-agent={nat_ca['elapsed_ms']}ms, neko-anim={nat_na['elapsed_ms']}ms, uspace={nat_us['elapsed_ms']}ms, vibe-qa={nat_vq['elapsed_ms']}ms, luxcore={nat_lx['elapsed_ms']}ms, mitsuba={nat_mi['elapsed_ms']}ms, appleseed={nat_as['elapsed_ms']}ms, ospray={nat_os['elapsed_ms']}ms, depthpro={nat_dp['elapsed_ms']}ms, open3d={nat_o3['elapsed_ms']}ms, sections={nat_sc['elapsed_ms']}ms, joehigan={nat_jh['elapsed_ms']}ms, charstudio={nat_cs['elapsed_ms']}ms, merita={nat_mr['elapsed_ms']}ms, sotai={nat_sb['elapsed_ms']}ms, cvqa={nat_cv['elapsed_ms']}ms, foundry={nat_cf['elapsed_ms']}ms, animepilot={nat_ap['elapsed_ms']}ms, gis={nat_gis['elapsed_ms']}ms, threeview={nat_stv['elapsed_ms']}ms)")
    else:
        print(f"[PASS] Preset 9 T-Pipe+RMF (parts 1->4, tris={ev_p9_s4['tris']}; native binary not prebuilt)")

    # Restore flange as active model for tx & export checks
    _ = _call_mcp_tool(srv, 34, "eval", {"code": forma_code})
    flange_rev = srv.state["rev"] if srv.state else 0

    # 3. Tool 2: inspect (bbox, volume, genus, pairwise contacts, optional y_cut section)
    insp1 = _call_mcp_tool(srv, 4, "inspect", {"y_cut": 0.35})
    assert insp1["ok"] is True
    assert insp1["volume_cm3"] > 0.0 and len(insp1["bbox"]["size_mm"]) == 3
    assert len(insp1["contacts"]) >= 1
    assert all(c["state"] in CONTACT_NAMES for c in insp1["contacts"])
    assert insp1["section"]["y_cut"] == 0.35 and insp1["section"]["area_cm2"] >= 0.0
    print(f"[PASS] Tool 2 inspect -> vol={insp1['volume_cm3']}cm3 sec={insp1['section']['area_cm2']}cm2 contacts={len(insp1['contacts'])}")

    # 3b. Tool 2: inspect(step_text=...) commercial Part-21 entities
    sample_step = (
        "ISO-10303-21;\nHEADER;\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nDATA;\n"
        "#10=( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );\n"
        "#11=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#10);\n"
        "#13=( CONVERSION_BASED_UNIT('INCH',#11) LENGTH_UNIT() NAMED_UNIT(*) );\n"
        "#20=CARTESIAN_POINT('',(0.0,0.0,0.0));\n"
        "#21=CARTESIAN_POINT('',(2.0,0.0,0.0));\n"
        "#22=CARTESIAN_POINT('',(2.0,1.0,0.5));\n"
        "#23=CYLINDRICAL_SURFACE('Bore',#20,0.5);\n"
        "#24=( BOUNDED_SURFACE() B_SPLINE_SURFACE(1,1,((#20,#21)),.UNSPECIFIED.,.F.,.F.,.F.) SURFACE() );\n"
        "#25=ADVANCED_FACE('F1',(),#23,.T.);\n"
        "#26=STYLED_ITEM('S1',(),#25);\n"
        "#27=NEXT_ASSEMBLY_USAGE_OCCURRENCE('1','Part-1','',#1,#2,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    insp_step = _call_mcp_tool(srv, 35, "inspect", {"step_text": sample_step})
    assert insp_step["ok"] is True and insp_step["mode"] == "step"
    assert insp_step["unit"] == "INCH" and abs(insp_step["unit_scale_m"] - 0.0254) < 1e-12
    assert insp_step["entities"]["CARTESIAN_POINT"] == 3
    assert insp_step["entities"]["ADVANCED_FACE"] == 1
    assert insp_step["entities"]["CYLINDRICAL_SURFACE"] == 1
    assert insp_step["entities"]["B_SPLINE_SURFACE"] >= 1
    assert insp_step["entities"]["CONVERSION_BASED_UNIT"] == 1
    assert insp_step["entities"]["SI_UNIT"] == 1
    assert insp_step["entities"]["STYLED_ITEM"] == 1
    assert insp_step["entities"]["NAUO"] == 1
    assert abs(insp_step["bbox"]["size_mm"][0] - 50.8) < 1e-2
    assert insp_step["triangle_count"] >= 1
    print(f"[PASS] Tool 2 inspect(step_text) -> unit={insp_step['unit']} scale_m={insp_step['unit_scale_m']} entities={insp_step['entities']}")

    # 4. Tool 3: tx multi-level undo stack
    tx_b1 = _call_mcp_tool(srv, 5, "tx", {"action": "begin", "label": "try-bracket"})
    assert tx_b1["ok"] and tx_b1["depth"] == 1
    b123_code = (
        "line = Line((0, -125), (260, -125))\n"
        "line += JernArc(line @ 1, line % 1, radius=125, arc_size=180)\n"
        "part = extrude(make_hull(line.edges()), amount=90) # gap=-3.0\n"
    )
    ev2 = _call_mcp_tool(srv, 6, "eval", {"code": b123_code})
    assert ev2["ok"] and ev2["tris"] > 0
    bracket_rev = srv.state["rev"] if srv.state else 0
    tx_b2 = _call_mcp_tool(srv, 7, "tx", {"action": "begin", "label": "try-pulley"})
    assert tx_b2["ok"] and tx_b2["depth"] == 2
    ev3 = _call_mcp_tool(srv, 8, "eval", {"code": 'pulley = revolve([], segs=32) | groove_v(depth=47) | mat("machined_brass")'})
    assert ev3["ok"] and ev3["tris"] > 0

    tx_rb1 = _call_mcp_tool(srv, 9, "tx", {"action": "rollback"})
    assert tx_rb1["ok"] and tx_rb1["depth"] == 1 and tx_rb1["state_rev"] == bracket_rev
    tx_rb2 = _call_mcp_tool(srv, 10, "tx", {"action": "rollback"})
    assert tx_rb2["ok"] and tx_rb2["depth"] == 0 and tx_rb2["state_rev"] == flange_rev
    insp_restored = _call_mcp_tool(srv, 11, "inspect", {})
    assert insp_restored["preset"] == "Steel Flange Plate"

    _ = _call_mcp_tool(srv, 12, "tx", {"action": "begin", "label": "release-v1"})
    tx_cm = _call_mcp_tool(srv, 13, "tx", {"action": "commit"})
    assert tx_cm["ok"] and tx_cm["depth"] == 0 and tx_cm["committed_rev"] == 1
    tx_st = _call_mcp_tool(srv, 14, "tx", {"action": "status"})
    assert tx_st["ok"] and tx_st["depth"] == 0 and tx_st["committed_rev"] == 1 and tx_st["has_state"] is True
    print(f"[PASS] Tool 3 tx (2-level rollback + commit + status) -> committed_rev={tx_st['committed_rev']}")

    # 5. Tool 4: batched export (.glb, valid .step AP242, .stl, .obj, HLR .svg) + format validation
    tmp_dir = Path(tempfile.mkdtemp(prefix="flint_cad_mcp_selftest_"))
    try:
        bad_dir = tmp_dir / "should_not_exist"
        bad_exp = _call_mcp_tool(srv, 36, "export", {
            "formats": ["glb", "invalid_fmt"],
            "out_dir": str(bad_dir),
            "prefix": "bad",
        })
        assert bad_exp["ok"] is False and "unsupported_format:invalid_fmt" in bad_exp["error"]
        assert not bad_dir.exists(), "export must validate formats before creating dirs or writing files"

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
        assert "PLANE(" in step_txt and "AXIS2_PLACEMENT_3D(" in step_txt and "DIRECTION(" in step_txt
        assert "ADVANCED_FACE(" in step_txt and "CLOSED_SHELL(" in step_txt and "MANIFOLD_SOLID_BREP(" in step_txt
        assert "STYLED_ITEM(" in step_txt
        assert "PRODUCT_DEFINITION_SHAPE(" in step_txt and "SHAPE_ASPECT(" in step_txt
        assert "LENGTH_MEASURE_WITH_UNIT(" in step_txt and "DIMENSIONAL_CHARACTERISTIC_REPRESENTATION(" in step_txt
        assert "DIMENSIONAL_SIZE(" in step_txt and "FLATNESS_TOLERANCE(" in step_txt and "DATUM_FEATURE(" in step_txt
        assert "$,.T." not in step_txt, "STEP AP242 must never emit null surface `$,.T.`!"
        assert "FACE_SURFACE(" not in step_txt, "STEP AP242 should emit valid ADVANCED_FACE+PLANE!"
        # Verify PMI entities reference SHAPE_ASPECT / PRODUCT_DEFINITION_SHAPE, NOT MANIFOLD_SOLID_BREP (#br)!
        br_m = re.search(r"#(\d+)=MANIFOLD_SOLID_BREP\(", step_txt)
        assert br_m is not None
        br_ref = f"#{br_m.group(1)}"
        for pmi_ent in ("DATUM_FEATURE(", "DIMENSIONAL_SIZE(", "FLATNESS_TOLERANCE("):
            pmi_line = next(ln for ln in step_txt.splitlines() if pmi_ent in ln)
            assert br_ref not in pmi_line, f"Invalid AP242 PMI references MANIFOLD_SOLID_BREP {br_ref}: {pmi_line}"

        # Verify STEP AP242 outward CCW triangle winding & outward PLANE normals (signed volume > 0!)
        step_pts: dict[int, tuple[float, float, float]] = {}
        step_dirs: dict[int, tuple[float, float, float]] = {}
        for ln in step_txt.splitlines():
            pm = re.match(r"#(\d+)=CARTESIAN_POINT\('',\(([^,]+),([^,]+),([^)]+)\)\);", ln)
            if pm:
                step_pts[int(pm.group(1))] = (float(pm.group(2)), float(pm.group(3)), float(pm.group(4)))
            dm = re.match(r"#(\d+)=DIRECTION\('',\(([^,]+),([^,]+),([^)]+)\)\);", ln)
            if dm:
                step_dirs[int(dm.group(1))] = (float(dm.group(2)), float(dm.group(3)), float(dm.group(4)))
        signed_vol6 = 0.0
        checked_faces = 0
        for ln in step_txt.splitlines():
            axm = re.match(r"#\d+=AXIS2_PLACEMENT_3D\('',#(\d+),#(\d+),#\d+\);", ln)
            if axm:
                p0_id, dn_id = int(axm.group(1)), int(axm.group(2))
                if p0_id in step_pts and (p0_id + 1) in step_pts and (p0_id + 2) in step_pts and dn_id in step_dirs:
                    pa, pb, pc = step_pts[p0_id], step_pts[p0_id + 1], step_pts[p0_id + 2]
                    dn = step_dirs[dn_id]
                    ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
                    vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
                    cx_n, cy_n, cz_n = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
                    assert cx_n * dn[0] + cy_n * dn[1] + cz_n * dn[2] > 0.0, "STEP PLANE normal disagrees with CCW loop"
                    signed_vol6 += pa[0] * (pb[1] * pc[2] - pb[2] * pc[1]) + pa[1] * (pb[2] * pc[0] - pb[0] * pc[2]) + pa[2] * (pb[0] * pc[1] - pb[1] * pc[0])
                    checked_faces += 1
        assert checked_faces > 0 and signed_vol6 > 0.0, f"STEP mesh has inverted inward normals! signed_vol6={signed_vol6}"

        # Round-trip inspect on the exported STEP file via step_path
        insp_file = _call_mcp_tool(srv, 37, "inspect", {"step_path": str(by_fmt["step"])})
        assert insp_file["ok"] is True and insp_file["unit"] == "MILLIMETRE"
        assert insp_file["entities"]["ADVANCED_FACE"] > 0 and insp_file["triangle_count"] > 0

        stl_txt = by_fmt["stl"].read_text(encoding="utf-8")
        assert stl_txt.startswith("solid ") and "facet normal" in stl_txt and "endsolid" in stl_txt

        obj_txt = by_fmt["obj"].read_text(encoding="utf-8")
        assert "\nv " in obj_txt and "\nvn " in obj_txt and "\nf " in obj_txt

        svg_txt = by_fmt["svg"].read_text(encoding="utf-8")
        assert "<svg " in svg_txt and "FLINT V6 BLUEPRINT" in svg_txt and "</svg>" in svg_txt
        assert "TOP PLAN HLR" in svg_txt and "FRONT ELEVATION HLR" in svg_txt and "SECTION A-A" in svg_txt
        assert 'id="top-visible"' in svg_txt and 'id="top-hidden"' in svg_txt
        assert 'stroke-dasharray="5 4"' in svg_txt
        assert 'id="front-visible" d="M' in svg_txt, "Expected visible HLR edges in Front Elevation"
        assert 'id="top-hidden" d="M' in svg_txt or 'id="front-hidden" d="M' in svg_txt, "Expected hidden HLR edges"

        sizes = ", ".join(f"{f['format']}={f['bytes']}B" for f in exp["files"])
        print(f"[PASS] Tool 4 export (5 formats + valid AP242 STEP + HLR SVG) -> {sizes}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 6. Pure-Python fallback path (aligned 0.05 mm INTERSECTING threshold + fallback_reason)
    fb_srv = FlintCadMcpServer(force_fallback=True)
    fb_ok = _call_mcp_tool(fb_srv, 20, "eval", {"code": "flange = box(400,240,42) | on(base, gap=0.0)"})
    assert fb_ok["ok"] and fb_ok["backend"] == "python-fallback" and fb_ok["fallback_reason"] == "forced_fallback"
    assert fb_ok["contacts"]["CONTACT"] == 1
    fb_int_01 = _call_mcp_tool(fb_srv, 21, "eval", {"code": "flange = box(400,240,42) | on(base, gap=-0.10)"})
    assert fb_int_01["ok"] and fb_int_01["contacts"]["INTERSECTING"] == 1 and "lint" in fb_int_01
    fb_gap = _call_mcp_tool(fb_srv, 22, "eval", {"code": "flange = box(400,240,42) | on(base, gap=2.5)"})
    assert fb_gap["ok"] and fb_gap["contacts"]["NEAR_GAP"] == 1
    fb_dis = _call_mcp_tool(fb_srv, 23, "eval", {"code": "flange = box(400,240,42) | on(base, gap=15.0)"})
    assert fb_dis["ok"] and fb_dis["contacts"]["DISJOINT"] == 1
    print("[PASS] Pure-Python fallback + 0.05mm INTERSECTING alignment + fallback_reason")

    # 7. Rock-solid JSON-RPC 2.0 error handling & Content-Length framing recovery
    miss_code = srv.handle_jsonrpc({
        "jsonrpc": "2.0", "id": 40, "method": "tools/call",
        "params": {"name": "eval", "arguments": {"p0": 1.2}},
    })
    assert miss_code is not None and miss_code["result"]["isError"] is True
    assert "missing_required_param:code" in miss_code["result"]["content"][0]["text"]

    bad_type = srv.handle_jsonrpc({
        "jsonrpc": "2.0", "id": 41, "method": "tools/call",
        "params": {"name": "eval", "arguments": {"code": "box(10,10,10)", "p0": "not_a_float"}},
    })
    assert bad_type is not None and bad_type["result"]["isError"] is True
    assert "tool_exception" in bad_type["result"]["content"][0]["text"]

    # Reject JSON booleans for numeric/int fields and reject steps < 1 on tx(rollback)
    bad_bool_f = srv.handle_jsonrpc({
        "jsonrpc": "2.0", "id": 42, "method": "tools/call",
        "params": {"name": "eval", "arguments": {"code": "box(10,10,10)", "p0": True}},
    })
    assert bad_bool_f is not None and bad_bool_f["result"]["isError"] is True
    assert "invalid_number:p0" in bad_bool_f["result"]["content"][0]["text"]

    bad_bool_i = srv.handle_jsonrpc({
        "jsonrpc": "2.0", "id": 43, "method": "tools/call",
        "params": {"name": "eval", "arguments": {"code": "box(10,10,10)", "feature_step": False}},
    })
    assert bad_bool_i is not None and bad_bool_i["result"]["isError"] is True
    assert "invalid_integer:feature_step" in bad_bool_i["result"]["content"][0]["text"]

    bad_steps0 = _call_mcp_tool(srv, 44, "tx", {"action": "rollback", "steps": 0})
    assert bad_steps0["ok"] is False and "invalid_steps" in bad_steps0["error"]
    bad_steps_neg = _call_mcp_tool(srv, 45, "tx", {"action": "rollback", "steps": -2})
    assert bad_steps_neg["ok"] is False and "invalid_steps" in bad_steps_neg["error"]
    bad_steps_bool = srv.handle_jsonrpc({
        "jsonrpc": "2.0", "id": 46, "method": "tools/call",
        "params": {"name": "tx", "arguments": {"action": "rollback", "steps": True}},
    })
    assert bad_steps_bool is not None and bad_steps_bool["result"]["isError"] is True

    # JSON-RPC 2.0 Notification silence: ANY request object without `"id"` MUST return None!
    assert srv.handle_jsonrpc({"jsonrpc": "2.0", "method": "ping"}) is None
    assert srv.handle_jsonrpc({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert srv.handle_jsonrpc({"jsonrpc": "2.0", "method": "unknown/notify", "params": {}}) is None

    # NDJSON stream test: reject NaN/Infinity, arbitrary `:` non-header line does NOT hang, notification stays silent
    ndjson_in = (
        b'{"jsonrpc":"2.0","method":"ping"}\n'
        b'foo: bar\n'
        b'{"jsonrpc":"2.0","id":201,"method":"tools/call","params":{"name":"eval","arguments":{"code":"box(10,10,10)","p0":NaN}}}\n'
        b'{"jsonrpc":"2.0","id":202,"method":"ping"}\n'
    )
    nd_out = io.BytesIO()
    serve_stdio(stdin_buf=io.BytesIO(ndjson_in), stdout_buf=nd_out, server=FlintCadMcpServer())
    nd_lines = [ln for ln in nd_out.getvalue().decode("utf-8").splitlines() if ln.strip()]
    assert len(nd_lines) == 3, f"Expected 3 NDJSON responses (notification silent), got {len(nd_lines)}: {nd_lines}"
    nd_objs = [_strict_json_loads(ln) for ln in nd_lines]
    assert nd_objs[0]["error"]["code"] == -32700  # `foo: bar` rejected cleanly without hanging
    assert nd_objs[1]["error"]["code"] == -32700  # `NaN` rejected strictly
    assert nd_objs[2]["id"] == 202 and "result" in nd_objs[2]

    # Stream framing test: Content-Type before Content-Length + bad Content-Length + bad JSON + non-dict JSON
    msg_ping = b'{"jsonrpc":"2.0","id":101,"method":"ping"}'
    msg_bad_json = b"{broken json"
    msg_non_dict = b"[1,2,3]"
    msg_ping2 = b'{"jsonrpc":"2.0","id":102,"method":"ping"}'
    stream_in = (
        f"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\nContent-Length: {len(msg_ping)}\r\n\r\n".encode("ascii")
        + msg_ping
        + b"Content-Length: abc\r\n\r\n"
        + f"Content-Length: {len(msg_bad_json)}\r\n\r\n".encode("ascii")
        + msg_bad_json
        + f"Content-Length: {len(msg_non_dict)}\r\n\r\n".encode("ascii")
        + msg_non_dict
        + f"Content-Length: {len(msg_ping2)}\r\n\r\n".encode("ascii")
        + msg_ping2
    )
    out_stream = io.BytesIO()
    serve_stdio(stdin_buf=io.BytesIO(stream_in), stdout_buf=out_stream, server=FlintCadMcpServer())
    frames = _parse_cl_stream(out_stream.getvalue())
    assert len(frames) == 5, f"Expected 5 Content-Length frames, got {len(frames)}: {frames}"
    assert frames[0]["id"] == 101 and "result" in frames[0]
    assert frames[1]["error"]["code"] == -32700
    assert frames[2]["error"]["code"] == -32700
    assert frames[3]["error"]["code"] == -32600
    assert frames[4]["id"] == 102 and "result" in frames[4]
    print("[PASS] JSON-RPC 2.0 multi-header framing, NaN/bool/steps=0 validation, outward STEP normals, valid AP242 PMI & notification silence")

    print("=== ALL 4 MCP TOOLS & PROTOCOL CHECKS PASSED (EXIT 0) ===")
    return 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return run_self_test()
    serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
