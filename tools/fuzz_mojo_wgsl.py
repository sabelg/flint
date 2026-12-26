#!/usr/bin/env python3
"""Differential Shader Fuzzer & Native SPIR-V Verification Gate for Flint MojoGPU -> WGSL.

Verifies two independent guarantees on deterministic seeded Pure-Mojo 1.3 shaders:
  1. Differential `-O0` vs `-O3` Semantic Equivalence (Node + `examples/flint_mojo_wgsl/app.js`):
     - Generates diverse fragment and compute Pure-Mojo 1.3 shaders exercising fast-math rewrites,
       comptime constants/branches/unrolling, dead stores, dead consts, helper inlining, LICM/CSE,
       and randomized `@uniform` struct layouts.
     - Compiles every shader at `-O0` and `-O3`, verifies `ok === true` and zero ALU regressions.
     - Transpiles BOTH resulting `-O0` and `-O3` WGSL bodies into sandboxed JS math evaluators
       and compares outputs across 8 distinct random input vectors `(u.time, uv.x, uv.y)`.
     - Asserts finite outputs and `max_abs_err < 1e-4` across all evaluations.
  2. Native Pure-Mojo CLI + Full-Body SPIR-V 1.5 Fuzz Batch (`./build/flint-cad-v6 mojo-wgsl`):
     - Compiles a batch of generated shaders with `--opt 0` and `--opt 3 --check-spirv --emit-spirv`.
     - Asserts `ok == true`, `spirv_valid == true`, `parity_ok == true`, `spirv_full_body == true`,
       `spirv_body_ops > 0`, and exact `.spv` little-endian magic `0x03, 0x02, 0x23, 0x07`.
     - Runs `spirv-val` on emitted `.spv` binaries if available on `PATH`.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_JS = REPO_ROOT / "examples" / "flint_mojo_wgsl" / "app.js"
CLI_BIN = REPO_ROOT / "build" / "flint-cad-v6"
SPIRV_MAGIC_BYTES = b"\x03\x02\x23\x07"


# ── Deterministic Seeded Pure-Mojo 1.3 Shader Generator ───────────────────────


def _fmt_f(val: float) -> str:
    s = f"{val:.4f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    if s == "-0.0":
        s = "0.0"
    return s


def _rand_f(rng: random.Random, lo: float, hi: float) -> str:
    return _fmt_f(rng.uniform(lo, hi))


def _build_uniform_layout(
    rng: random.Random, is_compute: bool
) -> tuple[list[tuple[str, str]], list[str]]:
    """Builds a randomized `@uniform(0, 0)` struct layout with Float32/Vec2/Vec3/Vec4."""
    fields: list[tuple[str, str]] = [("time", "Float32")]
    if is_compute:
        fields.append(("uv_x", "Float32"))
        fields.append(("uv_y", "Float32"))

    pool: list[tuple[str, str]] = [
        ("gain", "Float32"),
        ("bias", "Float32"),
        ("offset2", "Vec2"),
        ("scale2", "Vec2"),
        ("tint", "Vec3"),
        ("light_dir", "Vec3"),
        ("params", "Vec4"),
        ("weights", "Vec4"),
    ]
    n_extra = rng.randint(2, 4)
    chosen = rng.sample(pool, n_extra)
    # Shuffle all extra fields to test diverse std140 orderings (including Vec3/Vec2/Vec4 mixes)
    rng.shuffle(chosen)
    fields.extend(chosen)

    lines = ["struct Uniforms:"]
    for fname, ftype in fields:
        lines.append(f"    {fname}: {ftype}")
    lines.append("")
    lines.append("@uniform(0, 0)")
    lines.append("var u: Uniforms")
    return fields, lines


def _uniform_scalar_expr(fields: list[tuple[str, str]], rng: random.Random) -> str:
    """Produces a bounded positive-ish scalar expression referencing a random extra uniform field."""
    extras = [(n, t) for (n, t) in fields if n not in ("time", "uv_x", "uv_y")]
    if not extras:
        return "0.5"
    fname, ftype = rng.choice(extras)
    if ftype == "Float32":
        return f"u.{fname}"
    if ftype == "Vec2":
        return f"(u.{fname}.x + u.{fname}.y * 0.5)"
    if ftype == "Vec3":
        return f"(u.{fname}.x * 0.4 + u.{fname}.y * 0.3 + u.{fname}.z * 0.3)"
    return f"(u.{fname}.x * 0.25 + u.{fname}.y * 0.25 + u.{fname}.z * 0.25 + u.{fname}.w * 0.25)"


def _generate_helper(
    rng: random.Random, idx: int
) -> tuple[str, list[str], str]:
    """Generates a single-expression inlineable Pure-Mojo helper function."""
    name = f"helper_{idx}"
    k1 = _rand_f(rng, 0.15, 0.85)
    k2 = _rand_f(rng, 0.2, 0.9)
    div_p2 = rng.choice(["2.0", "4.0", "8.0", "16.0"])
    mix_sel = rng.choice(["0.0", "1.0"])
    kind = rng.randint(0, 5)
    if kind == 0:
        body = f"clamp(a * {k1} + b * {k2}, 0.0, 1.0) + a / {div_p2}"
    elif kind == 1:
        body = f"pow(abs(a) + 0.25, 2.0) * {k1} + b * 1.0 + 0.0 - 0.0"
    elif kind == 2:
        body = f"a / sqrt(abs(b) + 0.5) + mix(a, b, {mix_sel}) * {k1}"
    elif kind == 3:
        body = f"1.0 / sqrt(a * a + b * b + 0.5) + pow(2.0, clamp(b * 0.5, -1.0, 1.0)) * {k2}"
    elif kind == 4:
        body = f"pow(abs(a) + 0.2, 0.5) * {k1} + sin(b * {k2}) * 0.25"
    else:
        body = f"pow(abs(b) + 0.2, 3.0) * 0.2 + a / {div_p2} + {k1}"
    lines = [
        f"def {name}(a: Float32, b: Float32) -> Float32:",
        f"    return {body}",
    ]
    return name, lines, f"helper_kind_{kind}"


def generate_shader(rng: random.Random, case_idx: int) -> dict[str, Any]:
    """Generates one deterministic, syntactically & type-valid Pure-Mojo 1.3 shader."""
    # Ensure both fragment and compute stages are well-represented in both first 20 and all 100 cases
    is_compute = (case_idx % 4 == 3) or (case_idx >= 20 and rng.random() < 0.22)
    use_vout = (not is_compute) and (rng.random() < 0.45)

    enable_dbg = rng.choice([False, False, True])
    qual = rng.choice([0, 1, 2, 3])
    n_taps = rng.choice([2, 3, 4])
    dead_int = rng.randint(7, 99)
    dead_flt = _rand_f(rng, 1.25, 9.75)

    features: set[str] = set()
    lines: list[str] = []

    # 1. Comptime bool/int constants + dead consts
    lines.append(f"comptime ENABLE_DBG: Bool = {'True' if enable_dbg else 'False'}")
    lines.append(f"comptime QUAL: Int = {qual}")
    lines.append(f"comptime N_TAPS: Int = {n_taps}")
    lines.append(f"comptime DEAD_CONST_INT: Int = {dead_int}")
    if rng.random() < 0.7:
        lines.append(f"comptime DEAD_CONST_FLT: Float32 = {dead_flt}")
    lines.append("")
    features.add("comptime_consts")

    # 2. Randomized @uniform struct layout
    uniform_fields, u_lines = _build_uniform_layout(rng, is_compute)
    lines.extend(u_lines)
    lines.append("")
    features.add("uniform_layout")

    # 3. Compute storage buffer or Vertex stage VOut
    if is_compute:
        lines.append("@storage(0, 1, read_write)")
        lines.append("var out_buf: Array[Vec4]")
        lines.append("")
    elif use_vout:
        lines.extend(
            [
                "struct VOut:",
                "    pos: Vec4 @builtin(position)",
                "    uv: Vec2 @location(0)",
                "",
                "@vertex",
                "def vs_main(vid: UInt32 @builtin(vertex_index)) -> VOut:",
                "    var out: VOut",
                "    var vx = Float32(Int32(vid & 1u) * 4 - 1)",
                "    var vy = Float32(Int32(vid & 2u) * 2 - 1)",
                "    out.pos = Vec4(vx, vy, 0.0, 1.0)",
                "    out.uv = Vec2(vx * 0.5 + 0.5, vy * 0.5 + 0.5)",
                "    return out",
                "",
            ]
        )

    # 4. Random single-expression helper functions (+ optional dead helper)
    n_helpers = rng.randint(1, 2)
    helper_names: list[str] = []
    for hi in range(n_helpers):
        hname, hlines, _ = _generate_helper(rng, hi)
        helper_names.append(hname)
        lines.extend(hlines)
        lines.append("")
    features.add("inline_helper")

    if rng.random() < 0.65:
        dk = _rand_f(rng, 0.3, 1.7)
        lines.extend(
            [
                "def dead_unused_helper(z: Float32) -> Float32:",
                f"    var q = z * {dk} + 1.0",
                "    return q * 0.5",
                "",
            ]
        )
        features.add("dead_helper")

    # 5. Entry point signature
    if is_compute:
        lines.append("@compute(64, 1, 1)")
        lines.append("def cs_main(gid: UVec3 @builtin(global_invocation_id)):")
        lines.append("    var idx = gid.x")
        lines.append("    var uv = Vec2(u.uv_x + Float32(idx) * 0.01, u.uv_y + Float32(gid.y) * 0.01)")
    elif use_vout:
        lines.append("@fragment")
        lines.append("def fs_main(inp: VOut) -> Vec4 @location(0):")
        lines.append("    var uv = inp.uv")
    else:
        lines.append("@fragment")
        lines.append("def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):")

    # 6. Safe positive base variables + scalar FMA-friendly names (`inv_len`, `diff`, `rim`, `t`)
    u_extra = _uniform_scalar_expr(uniform_fields, rng)
    c_t = _rand_f(rng, 0.4, 1.6)
    lines.append(f"    var u_mix: Float32 = {u_extra}")
    lines.append("    var px: Float32 = abs(uv.x) + 0.25")
    lines.append("    var py: Float32 = abs(uv.y) + 0.30")
    lines.append(f"    var t: Float32 = sin(u.time * {c_t}) * 0.45 + 0.75")
    lines.append("    var inv_len: Float32 = 1.0 / sqrt(px * px + py * py + 0.35)")
    lines.append(f"    var diff: Float32 = clamp(uv.x * {_rand_f(rng, 0.4, 1.2)} + uv.y * {_rand_f(rng, 0.3, 0.9)}, 0.0, 1.0)")
    lines.append(f"    var rim: Float32 = clamp(1.0 - py * 0.45, 0.0, 1.0)")
    features.update(["rsqrt", "clamp_saturate"])

    # 7. Dead store before overwrite
    if rng.random() < 0.85:
        ds_k1 = _rand_f(rng, 0.5, 2.5)
        ds_k2 = _rand_f(rng, 0.2, 0.9)
        lines.append(f"    var ds_tmp: Float32 = pow(px, 3.0) * {ds_k1} + sin(u.time)")
        lines.append(f"    ds_tmp = cos(px * {ds_k2}) * 0.4 + py * 0.25")
        features.add("dead_store")
    else:
        lines.append("    var ds_tmp: Float32 = px * 0.25 + py * 0.25")

    # 8. Randomized fast-math & arithmetic sub-expressions (all 10 patterns covered)
    all_ops = [
        "clamp_01",
        "pow2_exp2",
        "pow_int_half",
        "rsqrt_one",
        "rsqrt_num",
        "fma_scalar",
        "div_pow2",
        "mix_edge",
        "alg_identity",
        "length_cmp",
    ]
    n_ops = rng.randint(5, 8)
    chosen_ops = rng.sample(all_ops, n_ops)

    lines.append("    var math_r: Float32 = 0.0")
    lines.append("    var math_g: Float32 = 0.0")
    lines.append("    var math_b: Float32 = 0.0")

    for op_i, op in enumerate(chosen_ops):
        vn = f"e_{op_i}"
        features.add(op)
        if op == "clamp_01":
            k = _rand_f(rng, 0.3, 1.3)
            lines.append(f"    var {vn}: Float32 = clamp(uv.x * {k} + t * 0.35 - 0.2, 0.0, 1.0)")
            lines.append(f"    math_r += {vn}")
        elif op == "pow2_exp2":
            k = _rand_f(rng, 0.3, 0.8)
            lines.append(f"    var {vn}: Float32 = pow(2.0, clamp(uv.x * {k} - uv.y * 0.4, -1.25, 1.25))")
            lines.append(f"    math_g += {vn} * 0.25")
        elif op == "pow_int_half":
            exp_val = rng.choice(["2.0", "3.0", "4.0", "0.5"])
            base_v = rng.choice(["px", "py", "t"])
            lines.append(f"    var {vn}: Float32 = pow({base_v}, {exp_val})")
            lines.append(f"    math_b += {vn} * 0.2")
        elif op == "rsqrt_one":
            c = _rand_f(rng, 0.2, 1.2)
            lines.append(f"    var {vn}: Float32 = 1.0 / sqrt(px * py + {c})")
            lines.append(f"    math_r += {vn} * 0.4")
        elif op == "rsqrt_num":
            c = _rand_f(rng, 0.25, 1.0)
            num = rng.choice(["px", "py", "diff", "t", "u_mix"])
            lines.append(f"    var {vn}: Float32 = {num} / sqrt(t + {c})")
            lines.append(f"    math_g += {vn} * 0.35")
        elif op == "fma_scalar":
            k1 = _rand_f(rng, 0.1, 0.9)
            k2 = _rand_f(rng, 0.15, 0.85)
            sv = rng.choice(["uv.x", "uv.y", "inv_len", "diff", "rim", "t"])
            if rng.random() < 0.5:
                lines.append(f"    var {vn}: Float32 = {k1} + {k2} * {sv}")
            else:
                lines.append(f"    var {vn}: Float32 = {k1} + {sv} * {k2}")
            lines.append(f"    math_b += {vn} * 0.5")
        elif op == "div_pow2":
            d1 = rng.choice(["2.0", "4.0", "8.0", "16.0"])
            d2 = rng.choice(["2.0", "4.0", "8.0", "16.0"])
            lines.append(f"    var {vn}: Float32 = px / {d1} + py / {d2}")
            lines.append(f"    math_r += {vn}")
        elif op == "mix_edge":
            sel = rng.choice(["0.0", "1.0"])
            lines.append(f"    var {vn}: Float32 = mix(px * 0.5 + 0.1, py * 0.6 + 0.2, {sel})")
            lines.append(f"    math_g += {vn}")
        elif op == "alg_identity":
            lines.append(f"    var {vn}: Float32 = (1.0 * px) * 1.0 + 0.0 - 0.0 + py / 1.0")
            lines.append(f"    math_b += {vn} * 0.3")
        elif op == "length_cmp":
            cmp_op = rng.choice(["<", ">"])
            rad = _rand_f(rng, 0.45, 1.25)
            vz = _rand_f(rng, 0.15, 0.55)
            lines.append(f"    var probe_{op_i} = Vec3(uv.x, uv.y, {vz})")
            lines.append(f"    var {vn}: Float32 = 0.15")
            lines.append(f"    if length(probe_{op_i}) {cmp_op} {rad}:")
            lines.append(f"        {vn} = 0.65")
            lines.append(f"    math_r += {vn}")

    # 9. Call single-expression helpers (outside loops for clean ALU accounting)
    lines.append(f"    var h_res: Float32 = {helper_names[0]}(px, diff)")
    if len(helper_names) > 1:
        lines.append(f"    h_res += {helper_names[1]}(rim, py) * 0.5")

    # 10. Loop with loop-invariant expressions (LICM + optional CSE)
    l_c1 = _rand_f(rng, 0.5, 1.8)
    l_c2 = _rand_f(rng, 0.2, 0.7)
    l_c3 = _rand_f(rng, 0.4, 1.4)
    l_c4 = _rand_f(rng, 0.15, 0.55)
    inv_expr = f"sin(u.time * {l_c1}) * {l_c2} + cos(uv.x * {l_c3})"
    lines.append("    var loop_acc: Float32 = 0.0")
    lines.append("    for i in range(8):")
    lines.append(f"        var licm_wave = {inv_expr}")
    lines.append(f"        var licm_shift = u.time * {l_c4} + 0.25")
    lines.append("        loop_acc += (licm_wave + licm_shift * 0.2) * (Float32(i) * 0.08 + 0.35)")
    features.add("licm_loop")

    if rng.random() < 0.7:
        lines.append(f"    var cse_wave = {inv_expr}")
        lines.append("    loop_acc += cse_wave * 0.25")
        features.add("cse")

    # 11. comptime for unrolled loop
    tap_c = _rand_f(rng, 0.15, 0.45)
    lines.append("    var tap_acc: Float32 = 0.0")
    lines.append("    comptime for t_idx in range(N_TAPS):")
    lines.append(f"        var tap_w = Float32(t_idx + 1) * {tap_c}")
    lines.append("        tap_acc += sin(px + tap_w) * 0.2 + tap_w / 4.0")
    features.add("comptime_for")

    # 12. comptime bool/int branches
    lines.append("    var branch_acc: Float32 = 0.0")
    lines.append("    if QUAL >= 2:")
    lines.append("        var q_hi = clamp(diff + rim * 0.5, 0.0, 1.0)")
    lines.append("        branch_acc += pow(q_hi + 0.1, 2.0) * 0.4")
    lines.append("    if QUAL < 1:")
    lines.append("        branch_acc += px * 0.25 + py * 0.25")
    lines.append("    if ENABLE_DBG:")
    lines.append("        branch_acc += inv_len * 0.5 + 0.1")
    if rng.random() < 0.5:
        lines.append("    else:")
        lines.append("        branch_acc += diff * 0.3 + 0.05")
    features.add("comptime_branch")

    # 13. Combine into a 4-channel Vec4 output
    lines.append("    var col = Vec3(math_r + h_res * 0.25 + ds_tmp * 0.3, math_g + loop_acc * 0.15 + tap_acc * 0.4, math_b + branch_acc + u_mix * 0.2)")
    lines.append("    var tone = col / (abs(col) + Vec3(1.0, 1.0, 1.0))")
    lines.append("    var alpha = clamp(0.5 + inv_len * 0.25 + diff * 0.25, 0.0, 1.0)")
    if is_compute:
        lines.append("    out_buf[idx] = Vec4(tone.x, tone.y, tone.z, alpha)")
    else:
        lines.append("    return Vec4(tone.x, tone.y, tone.z, alpha)")

    return {
        "id": case_idx,
        "kind": "compute" if is_compute else "fragment",
        "has_vout": use_vout,
        "uniform_fields": uniform_fields,
        "features": sorted(features),
        "source": "\n".join(lines) + "\n",
    }


def generate_input_vectors(
    rng: random.Random, n_inputs: int, uniform_fields: list[tuple[str, str]]
) -> list[dict[str, Any]]:
    """Generates `n_inputs` distinct deterministic random input vectors `(u.time, uv.x, uv.y)`."""
    vecs: list[dict[str, Any]] = []
    for _ in range(n_inputs):
        t_val = round(rng.uniform(0.1, 6.2), 5)
        uvx = round(rng.uniform(0.05, 0.95), 5)
        uvy = round(rng.uniform(0.05, 0.95), 5)
        u_vals: dict[str, Any] = {}
        for fname, ftype in uniform_fields:
            if fname == "time":
                u_vals[fname] = t_val
            elif fname == "uv_x":
                u_vals[fname] = uvx
            elif fname == "uv_y":
                u_vals[fname] = uvy
            elif ftype == "Float32":
                u_vals[fname] = round(rng.uniform(0.2, 1.4), 5)
            elif ftype == "Vec2":
                u_vals[fname] = [round(rng.uniform(0.1, 1.2), 5) for _ in range(2)]
            elif ftype == "Vec3":
                u_vals[fname] = [round(rng.uniform(0.1, 1.2), 5) for _ in range(3)]
            elif ftype == "Vec4":
                u_vals[fname] = [round(rng.uniform(0.1, 1.2), 5) for _ in range(4)]
        vecs.append({"time": t_val, "uvx": uvx, "uvy": uvy, "uniforms": u_vals})
    return vecs


# ── Node Differential `-O0` vs `-O3` Compiler + Sandboxed WGSL Evaluator ─────


NODE_EVAL_HARNESS = r"""
"use strict";
const fs = require("fs");
const vm = require("vm");

const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const appCode = fs.readFileSync(payload.appJsPath, "utf8");

// Load compileMojoToWGSL from examples/flint_mojo_wgsl/app.js in an isolated context
const compilerSandbox = {
  console, Math, Number, String, Boolean, Array, Object, Map, Set, RegExp, JSON,
  Float32Array, Uint32Array, Int32Array, Uint8Array, ArrayBuffer, DataView,
  parseInt, parseFloat, isNaN, isFinite,
  TextEncoder, TextDecoder, WebAssembly,
};
vm.createContext(compilerSandbox);
vm.runInContext(appCode + "\nthis.__EXPORTS__ = { compileMojoToWGSL, installMojoCompiler };", compilerSandbox);
const { compileMojoToWGSL } = compilerSandbox.__EXPORTS__;
// The compiler is Flint's own Mojo, built to WASM beside app.js
compilerSandbox.__EXPORTS__.installMojoCompiler(new WebAssembly.Module(
  fs.readFileSync(payload.appJsPath.replace(/app\.js$/, "flint_mojo_wgsl.wasm"))
));

// ── Minimal, Exact WGSL -> Sandboxed JS Transpiler (Recursive Descent) ───────

function lexWgsl(src) {
  const tokens = [];
  let i = 0;
  const n = src.length;
  const twoChar = new Set(["+=", "-=", "*=", "/=", "++", "--", "<=", ">=", "==", "!=", "&&", "||", "->", "<<", ">>"]);
  while (i < n) {
    const ch = src[i];
    if (ch === " " || ch === "\t" || ch === "\r" || ch === "\n") { i++; continue; }
    if (ch === "/" && src[i + 1] === "/") {
      i += 2;
      while (i < n && src[i] !== "\n") i++;
      continue;
    }
    if (ch === "/" && src[i + 1] === "*") {
      i += 2;
      while (i + 1 < n && !(src[i] === "*" && src[i + 1] === "/")) i++;
      i += 2;
      continue;
    }
    if ((ch >= "0" && ch <= "9") || (ch === "." && i + 1 < n && src[i + 1] >= "0" && src[i + 1] <= "9")) {
      let j = i;
      while (j < n && ((src[j] >= "0" && src[j] <= "9") || src[j] === ".")) j++;
      if (j < n && (src[j] === "e" || src[j] === "E")) {
        j++;
        if (j < n && (src[j] === "+" || src[j] === "-")) j++;
        while (j < n && src[j] >= "0" && src[j] <= "9") j++;
      }
      const rawNum = src.slice(i, j);
      if (j < n && (src[j] === "f" || src[j] === "i" || src[j] === "u" || src[j] === "h")) j++;
      tokens.push({ kind: "num", val: rawNum });
      i = j;
      continue;
    }
    if ((ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_") {
      let j = i;
      while (j < n && /[A-Za-z0-9_]/.test(src[j])) j++;
      tokens.push({ kind: "id", val: src.slice(i, j) });
      i = j;
      continue;
    }
    if (i + 1 < n && twoChar.has(src.slice(i, i + 2))) {
      tokens.push({ kind: "op", val: src.slice(i, i + 2) });
      i += 2;
      continue;
    }
    tokens.push({ kind: "op", val: ch });
    i++;
  }
  tokens.push({ kind: "eof", val: "" });
  return tokens;
}

const VEC_CTORS = new Set(["vec2", "vec3", "vec4"]);

function transpileWgslToJs(wgsl) {
  const toks = lexWgsl(wgsl);
  let pos = 0;
  const peek = (k = 0) => toks[Math.min(pos + k, toks.length - 1)];
  const next = () => toks[pos++];
  const match = (val) => {
    if (peek().val === val) { pos++; return true; }
    return false;
  };
  const expect = (val) => {
    const t = next();
    if (t.val !== val) throw new Error(`WGSL parse error: expected '${val}', got '${t.val}' (${t.kind}) at token ${pos}`);
    return t;
  };

  function skipAttr() {
    while (peek().val === "@") {
      next(); // @
      next(); // attr name
      if (peek().val === "(") {
        let d = 0;
        do {
          const t = next();
          if (t.val === "(") d++;
          else if (t.val === ")") d--;
        } while (d > 0 && peek().kind !== "eof");
      }
    }
  }

  function skipType() {
    skipAttr();
    if (peek().kind === "id") next();
    if (peek().val === "<") {
      let d = 0;
      do {
        const t = next();
        if (t.val === "<") d++;
        else if (t.val === ">") d--;
      } while (d > 0 && peek().kind !== "eof");
    }
  }

  function parseTypeName() {
    skipAttr();
    let name = peek().kind === "id" ? next().val : "f32";
    if (peek().val === "<") {
      let d = 0;
      do {
        const t = next();
        if (t.val === "<") d++;
        else if (t.val === ">") d--;
      } while (d > 0 && peek().kind !== "eof");
    }
    return name;
  }

  function parseExpr() { return parseLogicalOr(); }
  function parseLogicalOr() {
    let left = parseLogicalAnd();
    while (match("||")) {
      const right = parseLogicalAnd();
      left = `(${left} || ${right})`;
    }
    return left;
  }
  function parseLogicalAnd() {
    let left = parseBitOr();
    while (match("&&")) {
      const right = parseBitOr();
      left = `(${left} && ${right})`;
    }
    return left;
  }
  function parseBitOr() {
    let left = parseBitXor();
    while (match("|")) {
      const right = parseBitXor();
      left = `((${left} | 0) | (${right} | 0))`;
    }
    return left;
  }
  function parseBitXor() {
    let left = parseBitAnd();
    while (match("^")) {
      const right = parseBitAnd();
      left = `((${left} | 0) ^ (${right} | 0))`;
    }
    return left;
  }
  function parseBitAnd() {
    let left = parseEquality();
    while (match("&")) {
      const right = parseEquality();
      left = `((${left} | 0) & (${right} | 0))`;
    }
    return left;
  }
  function parseEquality() {
    let left = parseRelational();
    while (peek().val === "==" || peek().val === "!=") {
      const op = next().val;
      const right = parseRelational();
      left = op === "==" ? `_eq(${left}, ${right})` : `_ne(${left}, ${right})`;
    }
    return left;
  }
  function parseRelational() {
    let left = parseShift();
    while (peek().val === "<" || peek().val === "<=" || peek().val === ">" || peek().val === ">=") {
      const op = next().val;
      const right = parseShift();
      const fn = op === "<" ? "_lt" : op === "<=" ? "_le" : op === ">" ? "_gt" : "_ge";
      left = `${fn}(${left}, ${right})`;
    }
    return left;
  }
  function parseShift() {
    let left = parseAdditive();
    while (peek().val === "<<" || peek().val === ">>") {
      const op = next().val;
      const right = parseAdditive();
      left = op === "<<" ? `((${left} | 0) << (${right} | 0))` : `((${left} | 0) >> (${right} | 0))`;
    }
    return left;
  }
  function parseAdditive() {
    let left = parseMultiplicative();
    while (peek().val === "+" || peek().val === "-") {
      const op = next().val;
      const right = parseMultiplicative();
      left = op === "+" ? `_add(${left}, ${right})` : `_sub(${left}, ${right})`;
    }
    return left;
  }
  function parseMultiplicative() {
    let left = parseUnary();
    while (peek().val === "*" || peek().val === "/" || peek().val === "%") {
      const op = next().val;
      const right = parseUnary();
      left = op === "*" ? `_mul(${left}, ${right})` : op === "/" ? `_div(${left}, ${right})` : `_mod(${left}, ${right})`;
    }
    return left;
  }
  function parseUnary() {
    if (match("-")) return `_neg(${parseUnary()})`;
    if (match("!")) return `(!(${parseUnary()}))`;
    if (match("+")) return parseUnary();
    return parsePostfix();
  }
  function parsePostfix() {
    let expr = parsePrimary();
    while (true) {
      if (match(".")) {
        const prop = next().val;
        expr = `_get(${expr}, ${JSON.stringify(prop)})`;
      } else if (match("[")) {
        const idx = parseExpr();
        expect("]");
        expr = `_idx(${expr}, ${idx})`;
      } else {
        break;
      }
    }
    return expr;
  }
  function parsePrimary() {
    const t = peek();
    if (t.kind === "num") { next(); return t.val; }
    if (t.val === "true" || t.val === "false") { next(); return t.val; }
    if (match("(")) {
      const inner = parseExpr();
      expect(")");
      return `(${inner})`;
    }
    if (t.kind === "id") {
      const name = next().val;
      // Generic vector/scalar type constructor like vec3<f32>(...)
      if (VEC_CTORS.has(name) && peek().val === "<") {
        let d = 0;
        do {
          const gt = next();
          if (gt.val === "<") d++;
          else if (gt.val === ">") d--;
        } while (d > 0 && peek().kind !== "eof");
        expect("(");
        const args = [];
        if (peek().val !== ")") {
          args.push(parseExpr());
          while (match(",")) {
            if (peek().val === ")") break;
            args.push(parseExpr());
          }
        }
        expect(")");
        return `${name}(${args.join(", ")})`;
      }
      if (match("(")) {
        const args = [];
        if (peek().val !== ")") {
          args.push(parseExpr());
          while (match(",")) {
            if (peek().val === ")") break;
            args.push(parseExpr());
          }
        }
        expect(")");
        return `${name}(${args.join(", ")})`;
      }
      return name;
    }
    throw new Error(`WGSL unexpected token '${t.val}' (${t.kind}) at ${pos}`);
  }

  function parseLValue() {
    const base = next().val;
    const steps = [];
    while (true) {
      if (match(".")) steps.push({ kind: "prop", name: next().val });
      else if (match("[")) { const idx = parseExpr(); expect("]"); steps.push({ kind: "idx", expr: idx }); }
      else break;
    }
    return { base, steps };
  }

  function lvalRead(lv) {
    let e = lv.base;
    for (const s of lv.steps) {
      if (s.kind === "prop") e = `_get(${e}, ${JSON.stringify(s.name)})`;
      else e = `_idx(${e}, ${s.expr})`;
    }
    return e;
  }

  function lvalWrite(lv, rhs) {
    if (lv.steps.length === 0) return `${lv.base} = _clone(${rhs})`;
    let target = lv.base;
    for (let k = 0; k < lv.steps.length - 1; k++) {
      const s = lv.steps[k];
      target = s.kind === "prop" ? `_get(${target}, ${JSON.stringify(s.name)})` : `_idx(${target}, ${s.expr})`;
    }
    const last = lv.steps[lv.steps.length - 1];
    if (last.kind === "prop") return `_setProp(${target}, ${JSON.stringify(last.name)}, ${rhs})`;
    return `_setIdx(${target}, ${last.expr}, ${rhs})`;
  }

  function parseBlock() {
    expect("{");
    const stmts = [];
    while (peek().val !== "}" && peek().kind !== "eof") {
      stmts.push(parseStmt());
    }
    expect("}");
    return `{\n${stmts.join("\n")}\n}`;
  }

  function parseSimpleInitOrStep() {
    if (peek().val === "var" || peek().val === "let") {
      const kw = next().val === "var" ? "let" : "const";
      const vn = next().val;
      let ty = "f32";
      if (match(":")) ty = parseTypeName();
      if (match("=")) {
        const rhs = parseExpr();
        return `${kw} ${vn} = _clone(${rhs})`;
      }
      return `${kw} ${vn} = _default(${JSON.stringify(ty)})`;
    }
    const lv = parseLValue();
    if (match("++")) return `${lvalWrite(lv, `_add(${lvalRead(lv)}, 1)`)}`;
    if (match("--")) return `${lvalWrite(lv, `_sub(${lvalRead(lv)}, 1)`)}`;
    if (match("=")) return lvalWrite(lv, parseExpr());
    if (match("+=")) return lvalWrite(lv, `_add(${lvalRead(lv)}, ${parseExpr()})`);
    if (match("-=")) return lvalWrite(lv, `_sub(${lvalRead(lv)}, ${parseExpr()})`);
    if (match("*=")) return lvalWrite(lv, `_mul(${lvalRead(lv)}, ${parseExpr()})`);
    if (match("/=")) return lvalWrite(lv, `_div(${lvalRead(lv)}, ${parseExpr()})`);
    return lvalRead(lv);
  }

  function parseStmt() {
    if (peek().val === "{") return parseBlock();
    if (match("return")) {
      if (match(";")) return "return;";
      const e = parseExpr();
      expect(";");
      return `return _clone(${e});`;
    }
    if (match("break")) { expect(";"); return "break;"; }
    if (match("continue")) { expect(";"); return "continue;"; }
    if (match("if")) {
      let cond;
      if (match("(")) { cond = parseExpr(); expect(")"); }
      else { cond = parseExpr(); }
      const thenBlk = parseBlock();
      let code = `if (${cond}) ${thenBlk}`;
      while (match("else")) {
        if (match("if")) {
          let ec;
          if (match("(")) { ec = parseExpr(); expect(")"); }
          else { ec = parseExpr(); }
          const eb = parseBlock();
          code += ` else if (${ec}) ${eb}`;
        } else {
          code += ` else ${parseBlock()}`;
          break;
        }
      }
      return code;
    }
    if (match("for")) {
      expect("(");
      const init = peek().val !== ";" ? parseSimpleInitOrStep() : "";
      expect(";");
      const cond = peek().val !== ";" ? parseExpr() : "true";
      expect(";");
      const step = peek().val !== ")" ? parseSimpleInitOrStep() : "";
      expect(")");
      const body = parseBlock();
      return `{ let __guard = 0; for (${init}; ${cond}; ${step}) { if (++__guard > 10000) throw new Error("loop guard exceeded"); ${body} } }`;
    }
    if (match("while")) {
      let cond;
      if (match("(")) { cond = parseExpr(); expect(")"); }
      else { cond = parseExpr(); }
      const body = parseBlock();
      return `{ let __guard = 0; while (${cond}) { if (++__guard > 10000) throw new Error("loop guard exceeded"); ${body} } }`;
    }
    if (peek().val === "var" || peek().val === "let" || peek().val === "const") {
      const origKw = next().val;
      const jsKw = origKw === "var" ? "let" : "const";
      const vn = next().val;
      let ty = "f32";
      if (match(":")) ty = parseTypeName();
      if (match("=")) {
        const rhs = parseExpr();
        expect(";");
        return `${jsKw} ${vn} = _clone(${rhs});`;
      }
      expect(";");
      return `${jsKw} ${vn} = _default(${JSON.stringify(ty)});`;
    }
    // Assignment or call statement
    const save = pos;
    if (peek().kind === "id") {
      const lv = parseLValue();
      const op = peek().val;
      if (op === "=" || op === "+=" || op === "-=" || op === "*=" || op === "/=" || op === "++" || op === "--") {
        next();
        let code;
        if (op === "++") code = lvalWrite(lv, `_add(${lvalRead(lv)}, 1)`);
        else if (op === "--") code = lvalWrite(lv, `_sub(${lvalRead(lv)}, 1)`);
        else if (op === "=") code = lvalWrite(lv, parseExpr());
        else if (op === "+=") code = lvalWrite(lv, `_add(${lvalRead(lv)}, ${parseExpr()})`);
        else if (op === "-=") code = lvalWrite(lv, `_sub(${lvalRead(lv)}, ${parseExpr()})`);
        else if (op === "*=") code = lvalWrite(lv, `_mul(${lvalRead(lv)}, ${parseExpr()})`);
        else code = lvalWrite(lv, `_div(${lvalRead(lv)}, ${parseExpr()})`);
        expect(";");
        return `${code};`;
      }
      pos = save;
    }
    const expr = parseExpr();
    expect(";");
    return `${expr};`;
  }

  const topOut = [];
  const fnNames = [];
  while (peek().kind !== "eof") {
    skipAttr();
    if (peek().kind === "eof") break;
    if (match("enable")) {
      while (peek().val !== ";" && peek().kind !== "eof") next();
      match(";");
      continue;
    }
    if (match("struct")) {
      next(); // struct name
      expect("{");
      let d = 1;
      while (d > 0 && peek().kind !== "eof") {
        const t = next();
        if (t.val === "{") d++;
        else if (t.val === "}") d--;
      }
      match(";");
      continue;
    }
    if (match("const")) {
      const cn = next().val;
      if (match(":")) skipType();
      expect("=");
      const rhs = parseExpr();
      expect(";");
      topOut.push(`const ${cn} = _clone(${rhs});`);
      continue;
    }
    if (match("var")) {
      // Module-level binding var<uniform> u: Uniforms; -> provided by sandbox
      if (peek().val === "<") {
        let d = 0;
        do {
          const t = next();
          if (t.val === "<") d++;
          else if (t.val === ">") d--;
        } while (d > 0 && peek().kind !== "eof");
      }
      while (peek().val !== ";" && peek().kind !== "eof") next();
      match(";");
      continue;
    }
    if (match("fn")) {
      const fnName = next().val;
      fnNames.push(fnName);
      expect("(");
      const params = [];
      while (peek().val !== ")" && peek().kind !== "eof") {
        skipAttr();
        const pn = next().val;
        if (match(":")) skipType();
        params.push(pn);
        match(",");
      }
      expect(")");
      if (match("->")) skipType();
      const body = parseBlock();
      topOut.push(`function ${fnName}(${params.join(", ")}) ${body}`);
      continue;
    }
    next();
  }
  return { jsCode: topOut.join("\n"), fnNames };
}

// ── Sandboxed WGSL Math Runtime for JS Evaluation ────────────────────────────

function createWgslRuntime() {
  const isVec = (x) => x !== null && typeof x === "object" && Array.isArray(x._v);
  const mkVec = (arr) => ({ _v: arr, n: arr.length });
  const flattenNums = (args, expected) => {
    const out = [];
    for (const a of args) {
      if (isVec(a)) {
        for (const c of a._v) out.push(c);
      } else {
        out.push(Number(a));
      }
    }
    if (out.length === 1 && expected > 1) {
      const v = out[0];
      return new Array(expected).fill(v);
    }
    if (out.length === 0) return new Array(expected).fill(0);
    return out.slice(0, expected);
  };
  const vec2 = (...args) => mkVec(flattenNums(args, 2));
  const vec3 = (...args) => mkVec(flattenNums(args, 3));
  const vec4 = (...args) => mkVec(flattenNums(args, 4));
  const _clone = (x) => {
    if (isVec(x)) return mkVec(x._v.slice());
    if (x !== null && typeof x === "object") return { ...x };
    return x;
  };
  const _default = (ty) => {
    if (ty === "vec2") return vec2(0, 0);
    if (ty === "vec3") return vec3(0, 0, 0);
    if (ty === "vec4") return vec4(0, 0, 0, 0);
    if (ty === "bool") return false;
    if (ty === "VOut") return { pos: vec4(0, 0, 0, 1), uv: vec2(0, 0) };
    return 0;
  };
  const SWZ_MAP = { x: 0, y: 1, z: 2, w: 3, r: 0, g: 1, b: 2, a: 3 };
  const _get = (obj, prop) => {
    if (isVec(obj)) {
      if (prop.length === 1 && prop in SWZ_MAP) return obj._v[SWZ_MAP[prop]];
      if (prop.length >= 2 && prop.length <= 4) {
        const arr = [];
        for (const ch of prop) arr.push(obj._v[SWZ_MAP[ch]]);
        return mkVec(arr);
      }
    }
    return obj[prop];
  };
  const _setProp = (obj, prop, val) => {
    if (isVec(obj) && prop.length === 1 && prop in SWZ_MAP) {
      obj._v[SWZ_MAP[prop]] = Number(val);
      return;
    }
    obj[prop] = _clone(val);
  };
  const _idx = (arr, i) => {
    const k = i | 0;
    if (isVec(arr)) return arr._v[k];
    return arr[k];
  };
  const _setIdx = (arr, i, val) => {
    const k = i | 0;
    if (isVec(arr)) arr._v[k] = Number(val);
    else arr[k] = _clone(val);
  };

  const binOp = (a, b, fn) => {
    if (isVec(a) && isVec(b)) return mkVec(a._v.map((x, i) => fn(x, b._v[i])));
    if (isVec(a)) return mkVec(a._v.map((x) => fn(x, b)));
    if (isVec(b)) return mkVec(b._v.map((y) => fn(a, y)));
    return fn(a, b);
  };
  const unOp = (a, fn) => (isVec(a) ? mkVec(a._v.map(fn)) : fn(a));
  const triOp = (a, b, c, fn) => {
    const n = isVec(a) ? a.n : isVec(b) ? b.n : isVec(c) ? c.n : 0;
    if (n === 0) return fn(a, b, c);
    const out = [];
    for (let i = 0; i < n; i++) {
      const av = isVec(a) ? a._v[i] : a;
      const bv = isVec(b) ? b._v[i] : b;
      const cv = isVec(c) ? c._v[i] : c;
      out.push(fn(av, bv, cv));
    }
    return mkVec(out);
  };

  const _add = (a, b) => binOp(a, b, (x, y) => x + y);
  const _sub = (a, b) => binOp(a, b, (x, y) => x - y);
  const _mul = (a, b) => binOp(a, b, (x, y) => x * y);
  const _div = (a, b) => binOp(a, b, (x, y) => x / y);
  const _mod = (a, b) => binOp(a, b, (x, y) => x % y);
  const _neg = (a) => unOp(a, (x) => -x);
  const _lt = (a, b) => a < b;
  const _le = (a, b) => a <= b;
  const _gt = (a, b) => a > b;
  const _ge = (a, b) => a >= b;
  const _eq = (a, b) => a === b;
  const _ne = (a, b) => a !== b;

  const dot = (a, b) => {
    let s = 0;
    for (let i = 0; i < a._v.length; i++) s += a._v[i] * b._v[i];
    return s;
  };
  const length = (v) => (isVec(v) ? Math.sqrt(dot(v, v)) : Math.abs(v));
  const distance = (a, b) => length(_sub(a, b));
  const normalize = (v) => {
    const l = length(v);
    return _div(v, l);
  };
  const clamp = (x, lo, hi) => triOp(x, lo, hi, (xv, lv, hv) => Math.min(Math.max(xv, lv), hv));
  const saturate = (x) => unOp(x, (v) => Math.min(Math.max(v, 0.0), 1.0));
  const fma = (a, b, c) => triOp(a, b, c, (av, bv, cv) => av * bv + cv);
  const mix = (a, b, t) => triOp(a, b, t, (av, bv, tv) => av * (1.0 - tv) + bv * tv);
  const smoothstep = (e0, e1, x) =>
    triOp(e0, e1, x, (a, b, xv) => {
      const t = Math.min(Math.max((xv - a) / (b - a), 0.0), 1.0);
      return t * t * (3.0 - 2.0 * t);
    });
  const step = (e, x) => binOp(e, x, (ev, xv) => (xv < ev ? 0.0 : 1.0));

  return {
    vec2, vec3, vec4, _clone, _default, _get, _setProp, _idx, _setIdx,
    _add, _sub, _mul, _div, _mod, _neg, _lt, _le, _gt, _ge, _eq, _ne,
    f32: (x) => Number(x),
    f16: (x) => Number(x),
    i32: (x) => (x | 0),
    u32: (x) => (x >>> 0),
    sin: (x) => unOp(x, Math.sin),
    cos: (x) => unOp(x, Math.cos),
    tan: (x) => unOp(x, Math.tan),
    asin: (x) => unOp(x, Math.asin),
    acos: (x) => unOp(x, Math.acos),
    atan: (x) => unOp(x, Math.atan),
    atan2: (y, x) => binOp(y, x, Math.atan2),
    sqrt: (x) => unOp(x, Math.sqrt),
    inverseSqrt: (x) => unOp(x, (v) => 1.0 / Math.sqrt(v)),
    pow: (a, b) => binOp(a, b, Math.pow),
    exp: (x) => unOp(x, Math.exp),
    exp2: (x) => unOp(x, (v) => Math.pow(2.0, v)),
    log: (x) => unOp(x, Math.log),
    log2: (x) => unOp(x, Math.log2),
    abs: (x) => unOp(x, Math.abs),
    floor: (x) => unOp(x, Math.floor),
    ceil: (x) => unOp(x, Math.ceil),
    round: (x) => unOp(x, Math.round),
    trunc: (x) => unOp(x, Math.trunc),
    fract: (x) => unOp(x, (v) => v - Math.floor(v)),
    sign: (x) => unOp(x, Math.sign),
    min: (a, b) => binOp(a, b, Math.min),
    max: (a, b) => binOp(a, b, Math.max),
    clamp, saturate, fma, mix, smoothstep, step,
    dot, length, distance, normalize,
  };
}

function buildUniformObj(uMap, rt) {
  const obj = {};
  for (const [k, v] of Object.entries(uMap)) {
    if (Array.isArray(v)) {
      if (v.length === 2) obj[k] = rt.vec2(...v);
      else if (v.length === 3) obj[k] = rt.vec3(...v);
      else obj[k] = rt.vec4(...v);
    } else {
      obj[k] = Number(v);
    }
  }
  return obj;
}

function evaluateWgsl(wgsl, kind, hasVout, inputs) {
  const { jsCode } = transpileWgslToJs(wgsl);
  const outputs = [];
  for (let ii = 0; ii < inputs.length; ii++) {
    const inp = inputs[ii];
    const rt = createWgslRuntime();
    const outBuf = Array.from({ length: 16 }, () => rt.vec4(0, 0, 0, 0));
    const sandbox = {
      ...rt,
      u: buildUniformObj(inp.uniforms, rt),
      out_buf: outBuf,
      __INP_UV__: rt.vec2(inp.uvx, inp.uvy),
      __INP_VOUT__: { pos: rt.vec4(inp.uvx, inp.uvy, 0.0, 1.0), uv: rt.vec2(inp.uvx, inp.uvy) },
      __INP_GID__: rt.vec3(ii % 8, 0, 0),
    };
    vm.createContext(sandbox);
    const callExpr =
      kind === "compute"
        ? "cs_main(__INP_GID__); out_buf[__INP_GID__._v[0]];"
        : hasVout
          ? "fs_main(__INP_VOUT__);"
          : "fs_main(__INP_UV__);";
    const res = vm.runInContext(jsCode + "\n" + callExpr, sandbox, { timeout: 2000 });
    if (!res || !Array.isArray(res._v) || res._v.length !== 4) {
      throw new Error(`Expected vec4 output, got ${JSON.stringify(res)}`);
    }
    outputs.push(res._v.slice());
  }
  return outputs;
}

// ── Run All Cases ────────────────────────────────────────────────────────────

const results = [];
for (const c of payload.cases) {
  const rec = {
    id: c.id,
    kind: c.kind,
    o0_ok: false,
    o3_ok: false,
    alu_o0: 0,
    alu_o3_unopt: 0,
    alu_o3: 0,
    alu_regression: false,
    eval_ok: false,
    max_abs_err: 0,
    stats: {},
    error: "",
  };
  try {
    const r0 = compileMojoToWGSL(c.source, 0);
    const r3 = compileMojoToWGSL(c.source, 3);
    rec.o0_ok = Boolean(r0.ok);
    rec.o3_ok = Boolean(r3.ok);
    rec.alu_o0 = r0.aluUnopt;
    rec.alu_o3_unopt = r3.aluUnopt;
    rec.alu_o3 = r3.aluOpt;
    rec.stats = r3.stats || {};
    if (!r0.ok) {
      rec.error = `O0 compile failed: ${(r0.errors || []).join("; ")}`;
      results.push(rec);
      continue;
    }
    if (!r3.ok) {
      rec.error = `O3 compile failed: ${(r3.errors || []).join("; ")}`;
      results.push(rec);
      continue;
    }
    if (r3.aluOpt > r0.aluUnopt || r3.aluOpt > r3.aluUnopt) {
      rec.alu_regression = true;
      rec.error = `ALU regression: O0=${r0.aluUnopt}, O3_pre=${r3.aluUnopt}, O3=${r3.aluOpt}`;
    }

    const out0 = evaluateWgsl(r0.wgsl, c.kind, c.has_vout, c.inputs);
    const out3 = evaluateWgsl(r3.wgsl, c.kind, c.has_vout, c.inputs);

    let maxErr = 0;
    for (let k = 0; k < out0.length; k++) {
      for (let ch = 0; ch < 4; ch++) {
        const a = out0[k][ch];
        const b = out3[k][ch];
        if (!Number.isFinite(a) || !Number.isFinite(b)) {
          throw new Error(`Non-finite output on input ${k} ch ${ch}: O0=${a}, O3=${b}`);
        }
        const err = Math.abs(a - b);
        if (err > maxErr) maxErr = err;
      }
    }
    rec.max_abs_err = maxErr;
    rec.eval_ok = maxErr < payload.tol && !rec.alu_regression;
    if (maxErr >= payload.tol) {
      rec.error = `Semantic mismatch: max_abs_err=${maxErr} >= ${payload.tol}`;
    }
  } catch (e) {
    rec.error = String(e && e.message ? e.message : e);
  }
  results.push(rec);
}

process.stdout.write(JSON.stringify({ results }));
"""


def run_node_differential_fuzz(
    cases: list[dict[str, Any]], tol: float
) -> list[dict[str, Any]]:
    payload = {
        "appJsPath": str(APP_JS),
        "tol": tol,
        "cases": cases,
    }
    proc = subprocess.run(
        ["node", "-e", NODE_EVAL_HARNESS],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Node differential harness failed (rc={proc.returncode}):\n"
            f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout[:1000]}"
        )
    data = json.loads(proc.stdout)
    return data["results"]


# ── Native Pure-Mojo CLI + Full-Body SPIR-V 1.5 Fuzz Batch ──────────────────


def run_native_spirv_batch(
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    spirv_val_bin = shutil.which("spirv-val")
    tmpdir = Path(tempfile.mkdtemp(prefix="flint_fuzz_mojo_"))
    batch_results: list[dict[str, Any]] = []
    try:
        for c in cases:
            cid = c["id"]
            mojo_path = tmpdir / f"fuzz_case_{cid:03d}.mojo"
            spv_path = tmpdir / f"fuzz_case_{cid:03d}.spv"
            mojo_path.write_text(c["source"], encoding="utf-8")

            rec: dict[str, Any] = {
                "id": cid,
                "kind": c["kind"],
                "o0_ok": False,
                "o3_ok": False,
                "spirv_valid": False,
                "parity_ok": False,
                "spirv_full_body": False,
                "spirv_body_ops": 0,
                "spirv_words": 0,
                "magic_ok": False,
                "spirv_val_ok": None,
                "pass": False,
                "error": "",
            }

            # 1. Native -O0 compilation
            p0 = subprocess.run(
                [str(CLI_BIN), "mojo-wgsl", str(mojo_path), "--opt", "0"],
                capture_output=True,
                text=True,
                check=False,
            )
            if p0.returncode != 0 or not p0.stdout.strip():
                rec["error"] = f"native -O0 rc={p0.returncode}: {p0.stderr.strip() or p0.stdout.strip()}"
                batch_results.append(rec)
                continue
            j0 = json.loads(p0.stdout.strip().splitlines()[-1])
            rec["o0_ok"] = bool(j0.get("ok", False))
            if not rec["o0_ok"]:
                rec["error"] = f"native -O0 ok=false: {j0}"
                batch_results.append(rec)
                continue

            # 2. Native -O3 + --check-spirv + --emit-spirv
            p3 = subprocess.run(
                [
                    str(CLI_BIN),
                    "mojo-wgsl",
                    str(mojo_path),
                    "--opt",
                    "3",
                    "--check-spirv",
                    "--emit-spirv",
                    str(spv_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if p3.returncode != 0 or not p3.stdout.strip():
                rec["error"] = f"native -O3 rc={p3.returncode}: {p3.stderr.strip() or p3.stdout.strip()}"
                batch_results.append(rec)
                continue
            j3 = json.loads(p3.stdout.strip().splitlines()[-1])
            rec["o3_ok"] = bool(j3.get("ok", False))
            rec["spirv_valid"] = bool(j3.get("spirv_valid", False))
            rec["parity_ok"] = bool(j3.get("parity_ok", False))
            rec["spirv_full_body"] = bool(j3.get("spirv_full_body", False))
            rec["spirv_body_ops"] = int(j3.get("spirv_body_ops", 0))
            rec["spirv_words"] = int(j3.get("spirv_words", 0))

            # 3. Verify .spv binary magic 0x03, 0x02, 0x23, 0x07
            if spv_path.exists():
                spv_bytes = spv_path.read_bytes()
                rec["magic_ok"] = len(spv_bytes) >= 20 and spv_bytes[:4] == SPIRV_MAGIC_BYTES
            else:
                rec["magic_ok"] = False

            # 4. Optional external spirv-val verification if installed on PATH
            if spirv_val_bin and spv_path.exists():
                pv = subprocess.run(
                    [spirv_val_bin, str(spv_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                rec["spirv_val_ok"] = pv.returncode == 0
                if pv.returncode != 0:
                    rec["error"] = f"spirv-val failed: {(pv.stderr or pv.stdout).strip()}"

            ok_all = (
                rec["o0_ok"]
                and rec["o3_ok"]
                and rec["spirv_valid"]
                and rec["parity_ok"]
                and rec["spirv_full_body"]
                and rec["spirv_body_ops"] > 0
                and rec["magic_ok"]
                and (rec["spirv_val_ok"] is not False)
            )
            rec["pass"] = ok_all
            if not ok_all and not rec["error"]:
                rec["error"] = (
                    f"gate failed: o0={rec['o0_ok']} o3={rec['o3_ok']} "
                    f"spirv_valid={rec['spirv_valid']} parity_ok={rec['parity_ok']} "
                    f"full_body={rec['spirv_full_body']} body_ops={rec['spirv_body_ops']} "
                    f"magic_ok={rec['magic_ok']}"
                )
            batch_results.append(rec)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    return {
        "spirv_val_bin": spirv_val_bin,
        "results": batch_results,
    }


# ── Main CLI & Scorecard ─────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Flint MojoGPU -> WGSL Differential Shader Fuzzer (-O0 vs -O3) + Native SPIR-V 1.5 Gate"
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--cases", type=int, default=100, help="Number of differential JS cases (default: 100)")
    parser.add_argument(
        "--native-cases",
        type=int,
        default=20,
        help="Number of native CLI + SPIR-V 1.5 cases (default: 20)",
    )
    parser.add_argument(
        "--inputs-per-case",
        type=int,
        default=8,
        help="Random input vectors (u.time, uv.x, uv.y) per shader (default: 8)",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-4,
        help="Max absolute error tolerance between -O0 and -O3 outputs (default: 1e-4)",
    )
    parser.add_argument("--verbose", action="store_true", help="Print per-case telemetry")
    args = parser.parse_args()

    if not APP_JS.exists():
        print(f"[ERROR] Missing browser compiler: {APP_JS}", file=sys.stderr)
        return 1
    if args.native_cases > 0 and not CLI_BIN.exists():
        print(f"[ERROR] Missing native CLI binary: {CLI_BIN}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    n_total = max(args.cases, args.native_cases)

    generated: list[dict[str, Any]] = []
    for i in range(n_total):
        shader = generate_shader(rng, i)
        shader["inputs"] = generate_input_vectors(rng, args.inputs_per_case, shader["uniform_fields"])
        generated.append(shader)

    frag_count = sum(1 for c in generated[: args.cases] if c["kind"] == "fragment")
    comp_count = sum(1 for c in generated[: args.cases] if c["kind"] == "compute")

    # Phase 1: Differential -O0 vs -O3 semantic equivalence in Node
    t_node_0 = time.perf_counter()
    diff_results = run_node_differential_fuzz(generated[: args.cases], args.tol)
    t_node_ms = (time.perf_counter() - t_node_0) * 1000.0

    # Phase 2: Native Pure-Mojo CLI + Full-Body SPIR-V 1.5 batch
    t_nat_0 = time.perf_counter()
    native_info = run_native_spirv_batch(generated[: args.native_cases])
    t_nat_ms = (time.perf_counter() - t_nat_0) * 1000.0
    native_results = native_info["results"]
    spirv_val_bin = native_info["spirv_val_bin"]

    # Aggregate Differential Metrics
    diff_pass = sum(1 for r in diff_results if r["o0_ok"] and r["o3_ok"] and r["eval_ok"] and not r["alu_regression"])
    o0_ok_cnt = sum(1 for r in diff_results if r["o0_ok"])
    o3_ok_cnt = sum(1 for r in diff_results if r["o3_ok"])
    alu_reg_cnt = sum(1 for r in diff_results if r["alu_regression"])
    total_alu_o0 = sum(r["alu_o0"] for r in diff_results)
    total_alu_o3 = sum(r["alu_o3"] for r in diff_results)
    avg_alu_savings = (
        100.0 * (total_alu_o0 - total_alu_o3) / total_alu_o0 if total_alu_o0 > 0 else 0.0
    )
    global_max_err = max((r["max_abs_err"] for r in diff_results), default=0.0)
    total_evals = args.cases * args.inputs_per_case

    stat_keys = ["licm", "cse", "inlined", "unrolled", "pruned", "deadConstsPruned", "strength", "fmaFused", "ssa"]
    stat_totals = {k: sum(int(r.get("stats", {}).get(k, 0)) for r in diff_results) for k in stat_keys}

    # Aggregate Native + SPIR-V Metrics
    nat_pass = sum(1 for r in native_results if r["pass"])
    nat_o0_ok = sum(1 for r in native_results if r["o0_ok"])
    nat_o3_ok = sum(1 for r in native_results if r["o3_ok"])
    nat_spv_valid = sum(1 for r in native_results if r["spirv_valid"])
    nat_parity_ok = sum(1 for r in native_results if r["parity_ok"])
    nat_full_body = sum(1 for r in native_results if r["spirv_full_body"])
    nat_magic_ok = sum(1 for r in native_results if r["magic_ok"])
    body_ops_list = [r["spirv_body_ops"] for r in native_results if r["spirv_body_ops"] > 0]
    min_body_ops = min(body_ops_list) if body_ops_list else 0
    max_body_ops = max(body_ops_list) if body_ops_list else 0
    total_body_ops = sum(body_ops_list)
    total_spv_words = sum(r["spirv_words"] for r in native_results)

    if args.verbose:
        for r in diff_results:
            st = "PASS" if (r["o0_ok"] and r["o3_ok"] and r["eval_ok"]) else "FAIL"
            print(
                f"  [DIFF #{r['id']:03d} {r['kind']:8s}] {st} | "
                f"ALU {r['alu_o0']} -> {r['alu_o3']} | max_err={r['max_abs_err']:.3e}"
                + (f" | {r['error']}" if r["error"] else "")
            )
        for r in native_results:
            st = "PASS" if r["pass"] else "FAIL"
            print(
                f"  [NAT  #{r['id']:03d} {r['kind']:8s}] {st} | "
                f"spv_words={r['spirv_words']} body_ops={r['spirv_body_ops']} magic={r['magic_ok']}"
                + (f" | {r['error']}" if r["error"] else "")
            )

    diff_failures = [r for r in diff_results if not (r["o0_ok"] and r["o3_ok"] and r["eval_ok"] and not r["alu_regression"])]
    nat_failures = [r for r in native_results if not r["pass"]]

    total_ms = (time.perf_counter() - t0) * 1000.0
    print("=" * 78)
    print("  Flint MojoGPU -> WGSL Differential Shader Fuzzer & SPIR-V 1.5 Gate")
    print("=" * 78)
    print(f"  Seed / Corpus          : seed={args.seed} | {args.cases} shaders ({frag_count} fragment, {comp_count} compute)")
    print(f"  Differential Compiler  : O0 ok={o0_ok_cnt}/{args.cases} | O3 ok={o3_ok_cnt}/{args.cases} | ALU regressions={alu_reg_cnt}")
    print(f"  ALU Footprint (-O0->O3): {total_alu_o0} -> {total_alu_o3} ({avg_alu_savings:.2f}% aggregate reduction)")
    print(
        f"  -O3 Opts Fired (total) : strength={stat_totals['strength']} fma={stat_totals['fmaFused']} "
        f"inline={stat_totals['inlined']} licm={stat_totals['licm']} cse={stat_totals['cse']} "
        f"unroll={stat_totals['unrolled']} pruned={stat_totals['pruned']} "
        f"dead_const={stat_totals['deadConstsPruned']} ssa={stat_totals['ssa']}"
    )
    print(
        f"  Semantic Equivalence   : {diff_pass}/{args.cases} PASS "
        f"({total_evals} evals, max_abs_err={global_max_err:.3e} < {args.tol:.1e}) [{t_node_ms:.1f} ms]"
    )
    print("-" * 78)
    print(
        f"  Native Mojo + SPIR-V   : {nat_pass}/{args.native_cases} PASS "
        f"(O0={nat_o0_ok}/{args.native_cases}, O3={nat_o3_ok}/{args.native_cases}, "
        f"spirv_valid={nat_spv_valid}/{args.native_cases}, parity_ok={nat_parity_ok}/{args.native_cases})"
    )
    print(
        f"  Full-Body SPIR-V 1.5   : full_body={nat_full_body}/{args.native_cases} | "
        f"magic 03 02 23 07={nat_magic_ok}/{args.native_cases} | "
        f"body_ops={total_body_ops} (min={min_body_ops}, max={max_body_ops}) | "
        f"words={total_spv_words} [{t_nat_ms:.1f} ms]"
    )
    if spirv_val_bin:
        sv_pass = sum(1 for r in native_results if r["spirv_val_ok"] is True)
        print(f"  External spirv-val     : {sv_pass}/{args.native_cases} PASS ({spirv_val_bin})")
    else:
        print("  External spirv-val     : not installed on PATH (skipped; native SPIR-V 1.5 validator passed)")
    print(f"  Total Wall Time        : {total_ms:.1f} ms")
    print("=" * 78)

    if diff_failures or nat_failures:
        for r in diff_failures[:10]:
            print(f"[FAIL][DIFF case #{r['id']}] {r['error']}", file=sys.stderr)
        for r in nat_failures[:10]:
            print(f"[FAIL][NATIVE case #{r['id']}] {r['error']}", file=sys.stderr)
        print(
            f"[FAIL] Differential fuzzer failed (diff={diff_pass}/{args.cases}, native={nat_pass}/{args.native_cases})",
            file=sys.stderr,
        )
        return 1

    print(
        f"[PASS] Flint Differential Shader Fuzzer: {diff_pass}/{args.cases} semantic equivalence PASS "
        f"({total_evals} evals, max_err={global_max_err:.3e}) & {nat_pass}/{args.native_cases} native Mojo + SPIR-V 1.5 PASS"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
