#!/usr/bin/env python3
"""100-Round Adversarial Compiler, Real NVIDIA GB10 Vulkan & Mojo<->JS Parity Audit Harness.

Runs 10 distinct adversarial categories x 10 rounds each = 100 rounds (10 cases/round = 1,000 tests)
against BOTH:
  - Browser/Node JS compiler (`examples/flint_mojo_wgsl/app.js`)
  - Native Pure-Mojo 1.3 CLI + SPIR-V 1.5 + Real NVIDIA GB10 Vulkan driver (`./build/flint-cad-v6`)

Categories:
  Rounds  1-10 : Precedence & Fast-Math Torture (-O0 vs -O3 & native)
  Rounds 11-20 : Control-Flow, Nesting, Shadowing, match/case & Early Return Torture
  Rounds 21-30 : comptime Folding, Unrolling & Dead-const Elimination Torture
  Rounds 31-40 : Helper Inlining & `mut` Pointer Aliasing (`&v` never `let`/DCE) Torture
  Rounds 41-50 : std140/std430 Exotic Struct Packing, auto_pack & Self-Hosting TS Execution
  Rounds 51-60 : Typed AST Struct Methods & Generic comptime Monomorphization (JS + Native)
  Rounds 61-70 : Multi-File Virtual Imports & Tree-Shaking (flint.shader.sdf/pbr)
  Rounds 71-80 : Negative Safety-Gate & WGSL §14 Divergent Uniformity (100% REJECTED)
  Rounds 81-90 : Real NVIDIA GB10 Vulkan Hardware Compilation (vk_module_ok & vk_parity_ok)
  Rounds 91-100: Cross-Engine Mojo <-> JS Parity + Full Semantic Differential Torture

Exits 0 ONLY if 100/100 rounds pass; exits 1 if ANY round fails.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import re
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

CATEGORIES = [
    (1, "Precedence & Fast-Math Torture"),
    (2, "Control-Flow, Nesting & Shadowing"),
    (3, "comptime Folding, Unroll & Dead-const"),
    (4, "Helper Inlining & mut Pointer Aliasing"),
    (5, "std140/std430 Pack & TS Execution"),
    (6, "Typed AST Methods & Generic Monomorph"),
    (7, "Virtual Imports & Tree-Shaking"),
    (8, "Negative Safety-Gate & WGSL Uniformity"),
    (9, "Real NVIDIA GB10 Vulkan Hardware"),
    (10, "Cross-Engine Mojo<->JS Parity + Diff"),
]


# ── Helpers ───────────────────────────────────────────────────────────────────


def _fmt_f(val: float) -> str:
    s = f"{val:.4f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    if s == "-0.0":
        s = "0.0"
    return s


def _rf(rng: random.Random, lo: float, hi: float) -> str:
    return _fmt_f(rng.uniform(lo, hi))


def _make_inputs(
    rng: random.Random,
    n_inputs: int,
    uniform_fields: list[tuple[str, str]],
    allow_negative_gain: bool = False,
) -> list[dict[str, Any]]:
    vecs: list[dict[str, Any]] = []
    for ii in range(n_inputs):
        # Spread uv.x across [0.05..0.95] so match/branch buckets are hit
        uvx = round((ii + 0.5) / max(1, n_inputs) * 0.9 + 0.05 + rng.uniform(-0.03, 0.03), 5)
        uvx = min(0.97, max(0.03, uvx))
        uvy = round(rng.uniform(0.05, 0.95), 5)
        t_val = round(rng.uniform(0.15, 6.1), 5)
        u_vals: dict[str, Any] = {}
        for fname, ftype in uniform_fields:
            if fname == "time":
                u_vals[fname] = t_val
            elif fname == "uv_x":
                u_vals[fname] = uvx
            elif fname == "uv_y":
                u_vals[fname] = uvy
            elif fname == "gain" and allow_negative_gain:
                # Alternate positive and negative gain to expose length(v) < r bugs!
                u_vals[fname] = round(-rng.uniform(0.25, 0.95) if (ii % 2 == 0) else rng.uniform(0.25, 1.35), 5)
            elif fname == "count":
                u_vals[fname] = 64
            elif ftype == "Float32":
                u_vals[fname] = round(rng.uniform(0.2, 1.4), 5)
            elif ftype == "Int32":
                u_vals[fname] = rng.randint(0, 4)
            elif ftype == "UInt32":
                u_vals[fname] = rng.randint(1, 16)
            elif ftype == "Vec2":
                u_vals[fname] = [round(rng.uniform(0.1, 1.2), 5) for _ in range(2)]
            elif ftype == "Vec3":
                u_vals[fname] = [round(rng.uniform(0.1, 1.2), 5) for _ in range(3)]
            elif ftype == "Vec4":
                u_vals[fname] = [round(rng.uniform(0.1, 1.2), 5) for _ in range(4)]
            elif ftype == "Mat3":
                u_vals[fname] = [round(rng.uniform(-1.0, 1.0), 4) for _ in range(9)]
            elif ftype == "Mat4":
                u_vals[fname] = [round(rng.uniform(-1.0, 1.0), 4) for _ in range(16)]
            else:
                u_vals[fname] = 1.0
        vecs.append({"time": t_val, "uvx": uvx, "uvy": uvy, "uniforms": u_vals})
    return vecs


# ── Category 1: Precedence & Fast-Math Torture (Rounds 1-10) ──────────────────


def gen_cat1_precedence_fastmath(rng: random.Random, round_idx: int, case_idx: int) -> dict[str, Any]:
    fields = [
        ("time", "Float32"),
        ("gain", "Float32"),
        ("bias", "Float32"),
        ("scale", "Float32"),
    ]
    k1, k2, k3 = _rf(rng, 0.25, 1.4), _rf(rng, 0.3, 1.3), _rf(rng, 0.15, 0.9)
    r_pos = _rf(rng, 0.35, 1.15)
    r_neg = "-" + _rf(rng, 0.25, 0.95)
    variant = (round_idx + case_idx) % 5

    lines = [
        "struct Uniforms:",
        "    time: Float32",
        "    gain: Float32",
        "    bias: Float32",
        "    scale: Float32",
        "",
        "@uniform(0, 0)",
        "var u: Uniforms",
        "",
        "@fragment",
        "def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):",
        f"    var x: Float32 = uv.x * {k1} + 0.35",
        f"    var y: Float32 = uv.y * {k2} + 0.45",
        f"    var z: Float32 = sin(u.time * {k3}) * 0.4 + 0.75",
        "    var a: Float32 = x + 0.2",
        "    var b: Float32 = y * y + 0.5",
        "    var c: Float32 = z + 0.6",
        # Precedence trap 1: unary minus before multiply/add
        "    var p1: Float32 = -x * y + z",
        "    var p2: Float32 = -(x + y) * 0.5 + z * 0.3",
        # Precedence trap 2: chained divisions with sqrt & powers of two
        "    var d1: Float32 = a / sqrt(b) / c",
        "    var d2: Float32 = 1.0 / sqrt(a * a + 1.0)",
        "    var d3: Float32 = x / 2.0 / 4.0",
        "    var d4: Float32 = (a + c) / 2.0 / 4.0 + b / 8.0 / 2.0",
        # pow(2.0, a+b) & pow(x, 3/4/0.5) including compound base expressions
        "    var pw2: Float32 = pow(2.0, clamp(a * 0.4 + b * 0.2 - 0.5, -1.5, 1.5))",
        "    var pw345: Float32 = pow(x, 3.0) * 0.15 + pow(y, 4.0) * 0.1 + pow(z, 0.5) * 0.4",
        "    var pw_expr: Float32 = pow(x + 0.25, 2.0) * 0.2 + pow(y + 0.15, 3.0) * 0.1",
        # clamp(mix(a, b, 0.0/1.0), 0.0, 1.0) & algebraic identities
        f"    var cm0: Float32 = clamp(mix(a * 0.5, b * 0.5, {'0.0' if variant % 2 == 0 else '1.0'}), 0.0, 1.0)",
        "    var id1: Float32 = x * 1.0 + 0.0 - 0.0 + (1.0 * y) / 1.0 - 0.0",
        # FMA vs division/subtraction precedence traps
        f"    var fm1: Float32 = {k1} + {k2} * x / 2.0",
        f"    var fm2: Float32 = {k3} - {k1} * y + z * 0.25",
        # length(v) < r with non-trivial expression AND negative/signed radius!
        "    var v = Vec3(uv.x - 0.4, uv.y - 0.5, z * 0.3)",
        "    var l_acc: Float32 = 0.0",
        f"    if length(v) < {r_pos}:",
        "        l_acc += 0.35",
    ]
    if variant == 0:
        # Negative literal radius: length(v) < -r is ALWAYS false!
        lines.extend([
            f"    if length(v) < {r_neg}:",
            "        l_acc += 0.95",
        ])
    elif variant == 1:
        # Negative literal radius: length(v) > -r is ALWAYS true!
        lines.extend([
            f"    if length(v) > {r_neg}:",
            "        l_acc += 0.45",
        ])
    elif variant == 2:
        # Runtime radius that can be negative (u.gain alternates +/-)
        lines.extend([
            "    if length(v) < u.gain:",
            "        l_acc += 0.55",
        ])
    elif variant == 3:
        # Non-trivial vector expression inside length(...) with signed runtime radius
        lines.extend([
            "    if length(v + Vec3(0.1, -0.1, 0.05)) > u.gain:",
            "        l_acc += 0.50",
        ])
    else:
        # Compound expression on RHS of length comparison
        lines.extend([
            "    if length(v) < u.gain + 0.15:",
            "        l_acc += 0.60",
        ])

    lines.extend([
        "    var r_ch: Float32 = p1 + d1 + d2 + l_acc",
        "    var g_ch: Float32 = p2 + d3 + d4 + pw2 + cm0",
        "    var b_ch: Float32 = pw345 + pw_expr + id1 + fm1 + fm2",
        "    var col = Vec3(r_ch, g_ch, b_ch)",
        "    var tone = col / (abs(col) + Vec3(1.0, 1.0, 1.0))",
        "    return Vec4(tone.x, tone.y, tone.z, 1.0)",
    ])
    return {
        "cat": 1,
        "round": round_idx,
        "case": case_idx,
        "kind": "fragment",
        "has_vout": False,
        "uniform_fields": fields,
        "source": "\n".join(lines) + "\n",
        "inputs": _make_inputs(rng, 6, fields, allow_negative_gain=True),
        "meta": {"variant": variant},
    }


# ── Category 2: Control-Flow, Nesting & Shadowing Torture (Rounds 11-20) ──────


def gen_cat2_controlflow(rng: random.Random, round_idx: int, case_idx: int) -> dict[str, Any]:
    fields = [("time", "Float32"), ("gain", "Float32"), ("bias", "Float32"), ("scale", "Float32")]
    k1, k2 = _rf(rng, 0.25, 0.9), _rf(rng, 0.3, 1.1)
    n_for = rng.randint(5, 8)
    n_while = rng.randint(4, 7)
    early_thresh = _rf(rng, 0.12, 0.22)

    lines = [
        "struct Uniforms:",
        "    time: Float32",
        "    gain: Float32",
        "    bias: Float32",
        "    scale: Float32",
        "",
        "@uniform(0, 0)",
        "var u: Uniforms",
        "",
        "def classify_early(x: Float32, y: Float32) -> Float32:",
        f"    if x < {early_thresh}:",
        f"        return y * {k1} + 0.15",
        "    elif x < 0.55:",
        f"        var inner_t: Float32 = x * {k2} + y * 0.25",
        "        return inner_t",
        "    else:",
        "        var inner_t: Float32 = y * 0.5 - x * 0.15 + 0.4",
        "        return inner_t",
        "",
        "@fragment",
        "def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):",
        "    var acc: Float32 = 0.1",
        "    var tag: Float32 = 0.0",
        # Early return in entry point for very low uv.x & uv.y
        "    if uv.x < 0.06 and uv.y < 0.25:",
        "        return Vec4(0.25, 0.5, 0.75, 1.0)",
        # Nested if/elif/else inside for with break & continue + shadowing
        f"    for i in range({n_for}):",
        "        var fi: Float32 = Float32(i)",
        "        if i == 1:",
        "            acc += 0.07",
        "            continue",
        "        elif i == 4:",
        "            var tmp: Float32 = fi * 0.12 + uv.x",
        "            acc += tmp * 0.25",
        "            if uv.y > 0.45:",
        "                break",
        "        else:",
        "            var tmp: Float32 = sin(fi * 0.6 + u.time * 0.3) * 0.15 + 0.2",
        "            acc += tmp",
        # Sibling loop reusing same shadowed local variable name `tmp`
        "    var w_step: Int32 = 0",
        "    var w_acc: Float32 = 0.0",
        f"    while w_step < {n_while}:",
        "        w_step += 1",
        "        var tmp: Float32 = Float32(w_step) * 0.15 + uv.y * 0.3",
        "        if w_step == 2:",
        "            continue",
        "        if tmp > 0.85:",
        "            w_acc += tmp * 0.5",
        "            break",
        "        w_acc += tmp * 0.3",
        # Sibling blocks shadowing `shadow_v`
        "    var shadow_v: Float32 = uv.x * 0.5 + 0.2",
        "    if uv.x > 0.35:",
        "        var shadow_v: Float32 = uv.y * 0.7 + 0.1",
        "        tag += shadow_v",
        "    if uv.y > 0.35:",
        "        var shadow_v: Float32 = u.gain * 0.4 + 0.05",
        "        tag += shadow_v",
        "    tag += shadow_v",
        # match / case / _: statement with sibling local vars
        "    var mode: Int32 = Int32(floor(uv.x * 4.0))",
        "    var m_out: Float32 = 0.0",
        "    match mode:",
        "        case 0:",
        "            var branch_v: Float32 = uv.y * 0.6 + 0.1",
        "            m_out = branch_v + acc * 0.2",
        "        case 1, 2:",
        "            var branch_v: Float32 = uv.x * 0.5 + w_acc * 0.3",
        "            m_out = branch_v + 0.25",
        "        case _:",
        "            var branch_v: Float32 = (uv.x + uv.y) * 0.35",
        "            m_out = branch_v + 0.4",
        "    var e_val: Float32 = classify_early(uv.x, uv.y)",
        "    var col = Vec3(acc + m_out, w_acc + tag, e_val + shadow_v)",
        "    var tone = col / (abs(col) + Vec3(1.0, 1.0, 1.0))",
        "    return Vec4(tone.x, tone.y, tone.z, 1.0)",
    ]
    return {
        "cat": 2,
        "round": round_idx,
        "case": case_idx,
        "kind": "fragment",
        "has_vout": False,
        "uniform_fields": fields,
        "source": "\n".join(lines) + "\n",
        "inputs": _make_inputs(rng, 6, fields),
        "meta": {},
    }


# ── Category 3: comptime Folding, Unrolling & Dead-const (Rounds 21-30) ───────


def gen_cat3_comptime(rng: random.Random, round_idx: int, case_idx: int) -> dict[str, Any]:
    fields = [("time", "Float32"), ("gain", "Float32"), ("bias", "Float32"), ("scale", "Float32")]
    a_val = rng.randint(2, 4)
    b_val = rng.randint(2, 4)
    sum_ab = a_val + b_val
    n_unroll = rng.randint(2, 5)
    dead_i1 = rng.randint(10, 50)
    dead_f1 = _rf(rng, 1.5, 9.5)
    scale_f = _rf(rng, 0.15, 0.45)

    lines = [
        f"comptime A: Int = {a_val}",
        f"comptime B: Int = {b_val}",
        "comptime C: Int = A + B",
        f"comptime N_LOOP: Int = {n_unroll}",
        f"comptime CT_SCALE: Float32 = {scale_f}",
        f"comptime DEAD_CHAIN_1: Int = {dead_i1}",
        "comptime DEAD_CHAIN_2: Int = DEAD_CHAIN_1 + 7",
        "comptime DEAD_BOOL: Bool = False",
        f"comptime DEAD_FLT: Float32 = {dead_f1}",
        "",
        "struct Uniforms:",
        "    time: Float32",
        "    gain: Float32",
        "    bias: Float32",
        "    scale: Float32",
        "",
        "@uniform(0, 0)",
        "var u: Uniforms",
        "",
        "@fragment",
        "def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):",
        "    var acc: Float32 = 0.0",
        "    var px: Float32 = uv.x + 0.25",
        "    var py: Float32 = uv.y + 0.3",
        # True comptime branch on numeric chain
        f"    if A + B >= {sum_ab}:",
        "        acc += px * CT_SCALE + Float32(C) * 0.05",
        "    else:",
        "        acc += Float32(DEAD_CHAIN_2) * DEAD_FLT",
        # False comptime branch with elif/else
        "    if A > A + B:",
        "        acc += DEAD_FLT * 10.0",
        "    elif B > A + B:",
        "        acc += Float32(DEAD_CHAIN_1)",
        "    else:",
        "        acc += py * 0.4 + 0.1",
        # False comptime bool branch
        "    if DEAD_BOOL:",
        "        acc += 99.0",
        # comptime for nested with runtime expressions and inner runtime if
        "    var unroll_sum: Float32 = 0.0",
        "    comptime for i in range(N_LOOP):",
        "        var w: Float32 = Float32(i + 1) * CT_SCALE",
        "        if px > 0.45:",
        "            unroll_sum += sin(px + w + u.time * 0.2) * 0.25",
        "        else:",
        "            unroll_sum += cos(py + w) * 0.25",
        "    var col = Vec3(acc, unroll_sum + 0.5, (acc + unroll_sum) * 0.5)",
        "    var tone = col / (abs(col) + Vec3(1.0, 1.0, 1.0))",
        "    return Vec4(tone.x, tone.y, tone.z, 1.0)",
    ]
    return {
        "cat": 3,
        "round": round_idx,
        "case": case_idx,
        "kind": "fragment",
        "has_vout": False,
        "uniform_fields": fields,
        "source": "\n".join(lines) + "\n",
        "inputs": _make_inputs(rng, 6, fields),
        "meta": {
            "dead_consts": ["DEAD_CHAIN_1", "DEAD_CHAIN_2", "DEAD_BOOL", "DEAD_FLT"],
        },
    }


# ── Category 4: Helper Inlining & mut Pointer Aliasing (Rounds 31-40) ─────────


def gen_cat4_inlining_mut(rng: random.Random, round_idx: int, case_idx: int) -> dict[str, Any]:
    fields = [("time", "Float32"), ("gain", "Float32"), ("bias", "Float32"), ("scale", "Float32")]
    k1, k2, k3 = _rf(rng, 0.2, 0.8), _rf(rng, 0.3, 1.1), _rf(rng, 0.15, 0.65)
    use_vec_mut = (case_idx % 2 == 1)

    lines = [
        "struct Uniforms:",
        "    time: Float32",
        "    gain: Float32",
        "    bias: Float32",
        "    scale: Float32",
        "",
        "@uniform(0, 0)",
        "var u: Uniforms",
        "",
        # Single-expression helper
        "def leaf_expr(a: Float32, b: Float32) -> Float32:",
        f"    return a * {k1} + b * {k2} + 0.1",
        "",
        # Multi-statement helper calling single-expression helper
        "def mid_helper(a: Float32, b: Float32) -> Float32:",
        "    var t1: Float32 = leaf_expr(a, b)",
        f"    var t2: Float32 = sin(t1 + {k3}) * 0.35 + t1 * 0.5",
        "    return t2",
        "",
        # Prefix `mut x: Float32` pointer mutation
        "def bump_prefix(mut x: Float32, delta: Float32):",
        "    var inc: Float32 = leaf_expr(x, delta)",
        "    x = x + inc * 0.4",
        "",
        # Postfix `x: mut Float32` pointer mutation
        "def scale_postfix(x: mut Float32, factor: Float32):",
        "    x = x * factor + 0.12",
        "",
        # Forwarding `mut` param through a helper chain
        "def chain_mut(mut acc: Float32, d: Float32, f: Float32):",
        "    bump_prefix(acc, d)",
        "    scale_postfix(acc, f)",
        "",
    ]
    if use_vec_mut:
        lines.extend([
            "def twist_vec(mut p: Vec3, k: Float32):",
            "    p.x = p.x + k * 0.25",
            "    p.y = p.y * 0.85 + 0.1",
            "",
        ])

    lines.extend([
        "@fragment",
        "def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):",
        # CRITICAL: `v1` and `v2` are NEVER directly assigned after init — ONLY mutated via `&v1` / `&v2`!
        "    var v1: Float32 = uv.x * 0.6 + 0.2",
        "    var v2: Float32 = uv.y * 0.5 + 0.3",
        "    var v3: Float32 = mid_helper(uv.x, uv.y)",
        "    bump_prefix(v1, u.gain * 0.3)",
        "    scale_postfix(v2, 1.15)",
        "    chain_mut(v1, v2 * 0.2, 1.05)",
    ])
    if use_vec_mut:
        lines.extend([
            "    var p = Vec3(v1, v2, v3)",
            "    twist_vec(p, u.bias)",
            "    var col = p",
        ])
    else:
        lines.extend([
            "    var col = Vec3(v1, v2, v3)",
        ])
    lines.extend([
        "    var tone = col / (abs(col) + Vec3(1.0, 1.0, 1.0))",
        "    return Vec4(tone.x, tone.y, tone.z, 1.0)",
    ])
    return {
        "cat": 4,
        "round": round_idx,
        "case": case_idx,
        "kind": "fragment",
        "has_vout": False,
        "uniform_fields": fields,
        "source": "\n".join(lines) + "\n",
        "inputs": _make_inputs(rng, 6, fields),
        "meta": {"mut_vars": ["v1", "v2"] + (["p"] if use_vec_mut else [])},
    }


# ── Category 5: std140/std430 Exotic Struct Packing & TS Execution (Rounds 41-50)


def gen_cat5_std140_ts(rng: random.Random, round_idx: int, case_idx: int) -> dict[str, Any]:
    type_pool = ["Float32", "Vec2", "Vec3", "Vec4", "Mat3", "Mat4"]
    n_fields = rng.randint(5, 8)
    # Deliberately mix small and large aligned fields so padding/autoPack triggers heavily
    chosen_types = [rng.choice(type_pool) for _ in range(n_fields)]
    if "Float32" not in chosen_types:
        chosen_types[0] = "Float32"
    if "Vec3" not in chosen_types:
        chosen_types[1] = "Vec3"
    if "Mat3" not in chosen_types and (case_idx % 2 == 0):
        chosen_types[-1] = "Mat3"
    if "Mat4" not in chosen_types and (case_idx % 2 == 1):
        chosen_types[-1] = "Mat4"
    rng.shuffle(chosen_types)

    u_fields = [(f"f_{i}", ty) for i, ty in enumerate(chosen_types)]
    include_storage = (case_idx % 2 == 0)

    lines = ["struct ExoticUniforms:"]
    for fname, ftype in u_fields:
        lines.append(f"    {fname}: {ftype}")
    lines.append("")
    lines.append("@uniform(0, 0)")
    lines.append("var u: ExoticUniforms")
    lines.append("")

    s_fields: list[tuple[str, str]] = []
    if include_storage:
        s_types = rng.sample(["Float32", "Vec2", "Vec3", "Vec4", "Mat3"], 4)
        s_fields = [(f"s_{i}", ty) for i, ty in enumerate(s_types)]
        lines.append("struct StorageItem:")
        for fname, ftype in s_fields:
            lines.append(f"    {fname}: {ftype}")
        lines.append("")
        lines.append("@storage(0, 1, read)")
        lines.append("var items: Array[StorageItem]")
        lines.append("")

    # Build a valid fragment shader referencing all fields so bindings are active
    lines.append("@fragment")
    lines.append("def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):")
    lines.append("    var acc: Float32 = uv.x + uv.y")
    for fname, ftype in u_fields:
        if ftype == "Float32":
            lines.append(f"    acc += u.{fname}")
        elif ftype == "Vec2":
            lines.append(f"    acc += u.{fname}.x + u.{fname}.y")
        elif ftype == "Vec3":
            lines.append(f"    acc += u.{fname}.x + u.{fname}.z")
        elif ftype == "Vec4":
            lines.append(f"    acc += u.{fname}.x + u.{fname}.w")
        elif ftype == "Mat3":
            lines.append(f"    var mv3_{fname} = u.{fname} * Vec3(uv.x, uv.y, 1.0)")
            lines.append(f"    acc += mv3_{fname}.x")
        elif ftype == "Mat4":
            lines.append(f"    var mv4_{fname} = u.{fname} * Vec4(uv.x, uv.y, 0.5, 1.0)")
            lines.append(f"    acc += mv4_{fname}.x")
    if include_storage:
        lines.append("    var it = items[0]")
        f0_name, f0_ty = s_fields[0]
        if f0_ty == "Float32":
            lines.append(f"    acc += it.{f0_name}")
        elif f0_ty in ("Vec2", "Vec3", "Vec4"):
            lines.append(f"    acc += it.{f0_name}.x")
        else:
            lines.append(f"    acc += (it.{f0_name} * Vec3(1.0, 0.0, 0.0)).x")
    lines.append("    var t = acc / (abs(acc) + 1.0)")
    lines.append("    return Vec4(t, t * 0.5, 0.5, 1.0)")

    return {
        "cat": 5,
        "round": round_idx,
        "case": case_idx,
        "kind": "fragment",
        "has_vout": False,
        "uniform_fields": u_fields,
        "source": "\n".join(lines) + "\n",
        "inputs": [],
        "meta": {
            "u_fields": u_fields,
            "s_fields": s_fields,
        },
    }


# ── Category 6: Typed AST Struct Methods & Generics (Rounds 51-60) ────────────


def gen_cat6_methods_generics(rng: random.Random, round_idx: int, case_idx: int) -> dict[str, Any]:
    fields = [("time", "Float32"), ("gain", "Float32"), ("bias", "Float32"), ("scale", "Float32")]
    k1 = rng.choice([2, 3])
    k2 = rng.choice([4, 5])
    k3 = rng.choice([6, 7])
    use_nested = (case_idx % 2 == 0)
    c_eval = _rf(rng, 0.25, 0.85)

    lines = [
        "struct Uniforms:",
        "    time: Float32",
        "    gain: Float32",
        "    bias: Float32",
        "    scale: Float32",
        "",
        "@uniform(0, 0)",
        "var u: Uniforms",
        "",
        "struct Mat:",
        "    roughness: Float32",
        "    gain: Float32",
        "    tint: Vec3",
        f"    def eval(self, x: Float32) -> Float32:",
        f"        return clamp(x * self.gain + self.roughness * {c_eval}, 0.0, 1.0)",
        "    def combine(self, x: Float32, y: Float32) -> Float32:",
        "        return self.eval(x) * 0.6 + self.eval(y) * 0.4 + self.tint.x * 0.2",
        "",
    ]
    if use_nested:
        lines.extend([
            "struct Surface:",
            "    mat: Mat",
            "    boost: Float32",
            "    def shade(self, x: Float32, y: Float32) -> Float32:",
            "        return self.mat.combine(x, y) * self.boost",
            "",
        ])

    lines.extend([
        "def tap[K: Int](x: Float32, freq: Float32) -> Float32:",
        "    var acc: Float32 = 0.0",
        "    comptime for i in range(K):",
        "        acc += sin(x * freq + Float32(i) * 0.45) * 0.15",
        "    return acc",
        "",
        "@fragment",
        "def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):",
        "    var m: Mat = Mat(0.35, u.gain, Vec3(0.4, 0.6, 0.8))",
        "    var r_m: Float32 = m.combine(uv.x, uv.y)",
    ])
    if use_nested:
        lines.extend([
            "    var surf: Surface = Surface(m, u.scale)",
            "    var r_s: Float32 = surf.shade(uv.x, uv.y)",
        ])
    else:
        lines.append("    var r_s: Float32 = m.eval(uv.x + uv.y)")

    lines.extend([
        f"    var t_lo: Float32 = tap[{k1}](uv.x, 1.5)",
        f"    var t_md: Float32 = tap[{k2}](uv.y, 2.0)",
        f"    var t_hi: Float32 = tap[{k3}](uv.x + uv.y, 1.2)",
        "    var col = Vec3(r_m + t_lo, r_s + t_md, t_hi + m.eval(u.bias))",
        "    var tone = col / (abs(col) + Vec3(1.0, 1.0, 1.0))",
        "    return Vec4(tone.x, tone.y, tone.z, 1.0)",
    ])
    return {
        "cat": 6,
        "round": round_idx,
        "case": case_idx,
        "kind": "fragment",
        "has_vout": False,
        "uniform_fields": fields,
        "source": "\n".join(lines) + "\n",
        "inputs": _make_inputs(rng, 6, fields),
        "meta": {"ks": [k1, k2, k3], "use_nested": use_nested},
    }


# ── Category 7: Virtual Imports & Tree-Shaking (Rounds 61-70) ─────────────────


def gen_cat7_virtual_imports(rng: random.Random, round_idx: int, case_idx: int) -> dict[str, Any]:
    fields = [("time", "Float32"), ("gain", "Float32"), ("bias", "Float32"), ("scale", "Float32")]
    sdf_all = ["sd_sphere", "sd_box", "sd_torus", "smin"]
    pbr_all = ["fresnel_schlick", "aces_tonemap", "distribution_ggx"]

    # Choose 1-2 used SDF symbols and 1-2 used PBR symbols, plus intentionally unused/unimported ones
    used_sdf = rng.sample(["sd_sphere", "sd_box", "smin"], rng.randint(1, 2))
    used_pbr = rng.sample(["fresnel_schlick", "aces_tonemap"], rng.randint(1, 2))

    # Sometimes import an extra unused symbol to verify tree-shaking strips imported-but-unused helpers!
    unused_sdf_pool = [s for s in sdf_all if s not in used_sdf]
    unused_pbr_pool = [s for s in pbr_all if s not in used_pbr]
    extra_unused_sdf = [unused_sdf_pool[0]] if (case_idx % 2 == 0 and unused_sdf_pool) else []
    extra_unused_pbr = [unused_pbr_pool[0]] if (case_idx % 3 == 0 and unused_pbr_pool) else []

    imp_sdf = used_sdf + extra_unused_sdf
    imp_pbr = used_pbr + extra_unused_pbr
    must_be_absent = [s for s in (sdf_all + pbr_all) if s not in used_sdf and s not in used_pbr]

    lines = [
        f"from flint.shader.sdf import {', '.join(imp_sdf)}",
        f"from flint.shader.pbr import {', '.join(imp_pbr)}",
        "",
        "struct Uniforms:",
        "    time: Float32",
        "    gain: Float32",
        "    bias: Float32",
        "    scale: Float32",
        "",
        "@uniform(0, 0)",
        "var u: Uniforms",
        "",
        "@fragment",
        "def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):",
        "    var p = Vec3(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, 0.35)",
        "    var d: Float32 = 0.25",
    ]
    if "sd_sphere" in used_sdf:
        lines.append("    var ds: Float32 = sd_sphere(p, 0.45)")
        lines.append("    d = ds")
    if "sd_box" in used_sdf:
        lines.append("    var db: Float32 = sd_box(p, Vec3(0.3, 0.25, 0.3))")
        lines.append("    d = min(d, db)")
    if "smin" in used_sdf:
        lines.append("    d = smin(d, length(p) - 0.35, 0.2)")

    lines.append("    var col = Vec3(abs(d) + 0.2, uv.x * 0.6 + 0.2, uv.y * 0.5 + 0.2)")
    if "fresnel_schlick" in used_pbr:
        lines.append("    var fr = fresnel_schlick(clamp(uv.x, 0.0, 1.0), Vec3(0.04, 0.08, 0.12))")
        lines.append("    col = col + fr * 0.5")
    if "aces_tonemap" in used_pbr:
        lines.append("    col = aces_tonemap(col * 1.4)")
    else:
        lines.append("    col = col / (abs(col) + Vec3(1.0, 1.0, 1.0))")
    lines.append("    return Vec4(col.x, col.y, col.z, 1.0)")

    return {
        "cat": 7,
        "round": round_idx,
        "case": case_idx,
        "kind": "fragment",
        "has_vout": False,
        "uniform_fields": fields,
        "source": "\n".join(lines) + "\n",
        "inputs": _make_inputs(rng, 6, fields),
        "meta": {
            "used": used_sdf + used_pbr,
            "must_be_absent": must_be_absent,
        },
    }


# ── Category 8: Negative Safety-Gate & WGSL §14 Uniformity (Rounds 71-80) ────


def gen_cat8_negative_safety(rng: random.Random, round_idx: int, case_idx: int) -> dict[str, Any]:
    # Cycle cleanly through ALL 8 illegal violation classes across every round!
    kinds = [
        "heap_list",
        "heap_dict",
        "unsafe_pointer",
        "direct_recursion",
        "mutual_recursion",
        "divergent_workgroup_barrier",
        "divergent_subgroup_add",
        "early_return_before_barrier",
        "nested_divergent_barrier",
        "exceptions_raises",
    ]
    viol = kinds[case_idx % len(kinds)]
    tag = rng.randint(10, 99)

    if viol == "heap_list":
        src = f"""struct U:
    time: Float32
    pad0: Float32
    pad1: Float32
    pad2: Float32

@uniform(0, 0)
var u: U

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var bad = List[Float32]()
    return Vec4(uv.x, uv.y, Float32({tag}) * 0.01, 1.0)
"""
    elif viol == "heap_dict":
        src = f"""struct U:
    time: Float32
    pad0: Float32
    pad1: Float32
    pad2: Float32

@uniform(0, 0)
var u: U

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var tbl = Dict[Int, Float32]()
    return Vec4(uv.x, uv.y, Float32({tag}) * 0.01, 1.0)
"""
    elif viol == "unsafe_pointer":
        src = f"""struct U:
    time: Float32
    pad0: Float32
    pad1: Float32
    pad2: Float32

@uniform(0, 0)
var u: U

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var ptr = UnsafePointer[Float32]()
    return Vec4(uv.x, uv.y, Float32({tag}) * 0.01, 1.0)
"""
    elif viol == "direct_recursion":
        src = f"""def rec_fn_{tag}(x: Float32) -> Float32:
    if x <= 0.0:
        return 1.0
    return rec_fn_{tag}(x - 1.0) * 0.5

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var v = rec_fn_{tag}(uv.x * 3.0)
    return Vec4(v, uv.y, 0.5, 1.0)
"""
    elif viol == "mutual_recursion":
        src = f"""def ping_{tag}(x: Float32) -> Float32:
    if x <= 0.0:
        return 0.5
    return pong_{tag}(x - 1.0)

def pong_{tag}(x: Float32) -> Float32:
    if x <= 0.0:
        return 0.25
    return ping_{tag}(x - 1.0)

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    var v = ping_{tag}(uv.x * 2.0)
    return Vec4(v, uv.y, 0.5, 1.0)
"""
    elif viol == "divergent_workgroup_barrier":
        src = f"""struct U:
    count: UInt32
    pad0: UInt32
    pad1: UInt32
    pad2: UInt32

@uniform(0, 0)
var u: U

@storage(0, 1, read_write)
var out_buf: Array[Float32]

@workgroup
var tile: Array[Float32, 64]

@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id), lid: UVec3 @builtin(local_invocation_id)):
    if gid.x < u.count:
        tile[lid.x] = Float32(gid.x) * 0.01 + Float32({tag}) * 0.001
        workgroup_barrier()
        out_buf[gid.x] = tile[lid.x]
"""
    elif viol == "divergent_subgroup_add":
        src = f"""struct U:
    count: UInt32
    pad0: UInt32
    pad1: UInt32
    pad2: UInt32

@uniform(0, 0)
var u: U

@storage(0, 1, read_write)
var out_buf: Array[Float32]

@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id)):
    var v: Float32 = Float32(gid.x) * 0.1
    if gid.x < u.count:
        var s = subgroup_add(v)
        out_buf[gid.x] = s
"""
    elif viol == "early_return_before_barrier":
        src = f"""struct U:
    count: UInt32
    pad0: UInt32
    pad1: UInt32
    pad2: UInt32

@uniform(0, 0)
var u: U

@storage(0, 1, read_write)
var out_buf: Array[Float32]

@workgroup
var tile: Array[Float32, 64]

@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id), lid: UVec3 @builtin(local_invocation_id)):
    if gid.x >= u.count:
        return
    tile[lid.x] = Float32(gid.x) * 0.02
    workgroup_barrier()
    out_buf[gid.x] = tile[lid.x]
"""
    elif viol == "nested_divergent_barrier":
        src = f"""struct U:
    count: UInt32
    pad0: UInt32
    pad1: UInt32
    pad2: UInt32

@uniform(0, 0)
var u: U

@storage(0, 1, read_write)
var out_buf: Array[Float32]

@workgroup
var tile: Array[Float32, 64]

@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id), lid: UVec3 @builtin(local_invocation_id)):
    if gid.x < u.count:
        for k in range(2):
            tile[lid.x] = Float32(k)
            workgroup_barrier()
        out_buf[gid.x] = tile[lid.x]
"""
    else:  # exceptions_raises
        src = f"""def bad_raises(x: Float32) raises -> Float32:
    return x + 1.0

@fragment
def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):
    return Vec4(uv.x, uv.y, 0.0, 1.0)
"""

    return {
        "cat": 8,
        "round": round_idx,
        "case": case_idx,
        "kind": "negative",
        "has_vout": False,
        "uniform_fields": [],
        "source": src,
        "inputs": [],
        "meta": {"violation": viol},
    }


# ── Category 9: Real NVIDIA GB10 Vulkan Hardware Torture (Rounds 81-90) ───────


def gen_cat9_vulkan_hw(rng: random.Random, round_idx: int, case_idx: int) -> dict[str, Any]:
    # Alternate diverse Fragment + Compute shaders exercising loops, branches, trig, fma,
    # saturate, exp2, workgroupBarrier, and SSBOs on real NVIDIA GB10 Vulkan driver!
    mode = case_idx % 3  # 0=fragment+vertex, 1=compute+SSBO, 2=compute+workgroupBarrier+SSBO
    k1, k2, k3 = _rf(rng, 0.25, 1.35), _rf(rng, 0.2, 0.9), _rf(rng, 0.3, 1.2)
    n_iters = rng.randint(4, 8)

    if mode == 0:
        src = f"""struct VkFragU:
    time: Float32
    gain: Float32
    bias: Float32
    scale: Float32

@uniform(0, 0)
var u: VkFragU

struct VOut:
    pos: Vec4 @builtin(position)
    uv: Vec2 @location(0)

@vertex
def vs_main(vid: UInt32 @builtin(vertex_index)) -> VOut:
    var out: VOut
    var vx = Float32(Int32(vid & 1u) * 4 - 1)
    var vy = Float32(Int32(vid & 2u) * 2 - 1)
    out.pos = Vec4(vx, vy, 0.0, 1.0)
    out.uv = Vec2(vx * 0.5 + 0.5, vy * 0.5 + 0.5)
    return out

def wave_eval(a: Float32, b: Float32) -> Float32:
    return clamp(a * {k1} + b * {k2}, 0.0, 1.0) + pow(2.0, clamp(a - 0.5, -1.0, 1.0)) * 0.25

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var uv = inp.uv
    var acc: Float32 = 0.0
    var inv_r: Float32 = 1.0 / sqrt(uv.x * uv.x + uv.y * uv.y + 0.25)
    for i in range({n_iters}):
        var fi: Float32 = Float32(i)
        var s: Float32 = sin(uv.x * {k3} + fi * 0.4 + u.time * 0.5)
        var c: Float32 = cos(uv.y * {k1} - fi * 0.3)
        if s > 0.0:
            acc += {k2} + s * inv_r * 0.25
        else:
            acc += clamp(c * 0.5 + 0.5, 0.0, 1.0) * 0.2
    var w: Float32 = wave_eval(uv.x, uv.y)
    var e2: Float32 = pow(2.0, clamp(u.bias * 0.3, -1.0, 1.0))
    var r: Float32 = clamp(acc * 0.2 + w * 0.4, 0.0, 1.0)
    var g: Float32 = clamp(e2 * 0.3 + inv_r * 0.2, 0.0, 1.0)
    var b: Float32 = clamp(atan2(uv.y - 0.5, uv.x - 0.5) * 0.2 + 0.5, 0.0, 1.0)
    return Vec4(r, g, b, 1.0)
"""
        kind = "fragment"
    elif mode == 1:
        src = f"""struct VkCompU:
    time: Float32
    gain: Float32
    count: UInt32
    pad: UInt32

@uniform(0, 0)
var u: VkCompU

@storage(0, 1, read)
var in_buf: Array[Vec4]

@storage(0, 2, read_write)
var out_buf: Array[Vec4]

@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id)):
    var idx = gid.x
    if idx >= u.count:
        return
    var src_v = in_buf[idx]
    var px: Float32 = abs(src_v.x) + 0.2
    var py: Float32 = abs(src_v.y) + 0.25
    var inv_l: Float32 = 1.0 / sqrt(px * px + py * py + 0.5)
    var acc: Float32 = 0.0
    for i in range({n_iters}):
        var fi: Float32 = Float32(i)
        var t_val: Float32 = sin(u.time * {k1} + fi * 0.35) * {k2}
        if t_val >= 0.0:
            acc += {k3} + t_val * inv_l
        else:
            acc += pow(2.0, clamp(t_val, -1.0, 1.0)) * 0.25
    var s0: Float32 = clamp(acc * 0.15 + src_v.z * 0.5, 0.0, 1.0)
    var s1: Float32 = clamp(cos(px + u.time) * 0.5 + 0.5, 0.0, 1.0)
    out_buf[idx] = Vec4(s0, s1, inv_l, 1.0)
"""
        kind = "compute"
    else:
        src = f"""comptime WG_N: Int = 64

struct VkRedU:
    count: UInt32
    time: Float32
    scale: Float32
    pad: UInt32

@uniform(0, 0)
var u: VkRedU

@storage(0, 1, read)
var in_data: Array[Float32]

@storage(0, 2, read_write)
var out_data: Array[Float32]

@workgroup
var tile: Array[Float32, WG_N]

@compute(64, 1, 1)
def cs_reduce(gid: UVec3 @builtin(global_invocation_id), lid: UVec3 @builtin(local_invocation_id)):
    var val: Float32 = 0.0
    if gid.x < u.count:
        var x: Float32 = in_data[gid.x]
        var w: Float32 = sin(u.time * {k1} + Float32(gid.x) * 0.05) * {k2} + 0.5
        val = clamp(x * w + 0.1, 0.0, 1.0) + pow(2.0, clamp(w - 0.5, -1.0, 1.0)) * 0.2
    tile[lid.x] = val
    workgroup_barrier()
    var stride: UInt32 = 32u
    while stride > 0u:
        if lid.x < stride:
            tile[lid.x] = tile[lid.x] + tile[lid.x + stride]
        workgroup_barrier()
        stride = stride / 2u
    if lid.x == 0u:
        out_data[gid.x / 64u] = tile[0] * u.scale
"""
        kind = "compute"

    return {
        "cat": 9,
        "round": round_idx,
        "case": case_idx,
        "kind": kind,
        "has_vout": (mode == 0),
        "uniform_fields": [],
        "source": src,
        "inputs": [],
        "meta": {"vk_mode": ["frag_vert", "comp_ssbo", "comp_wg_barrier"][mode]},
    }


# ── Category 10: Cross-Engine Mojo <-> JS Parity + Full Diff (Rounds 91-100) ──


def gen_cat10_parity_diff(rng: random.Random, round_idx: int, case_idx: int) -> dict[str, Any]:
    is_compute = (case_idx % 3 == 2)
    use_vout = (not is_compute) and (case_idx % 2 == 0)
    deliberately_unaligned = (case_idx % 2 == 1)

    if deliberately_unaligned:
        # Triggers std140 padding warning in BOTH Mojo and JS
        fields: list[tuple[str, str]] = [
            ("time", "Float32"),
            ("tint", "Vec3"),
            ("gain", "Float32"),
        ]
        if is_compute:
            fields.extend([("uv_x", "Float32"), ("uv_y", "Float32"), ("pad0", "Float32")])
    else:
        # Cleanly 16B-aligned (0 std140 warnings in BOTH Mojo and JS)
        fields = [
            ("time", "Float32"),
            ("gain", "Float32"),
            ("uv_x", "Float32"),
            ("uv_y", "Float32"),
            ("params", "Vec4"),
        ]

    k1, k2 = _rf(rng, 0.25, 0.95), _rf(rng, 0.2, 0.85)
    n_taps = rng.choice([2, 3, 4])
    en_dbg = rng.choice([True, False])

    lines = [
        f"comptime N_TAPS: Int = {n_taps}",
        f"comptime EN_DBG: Bool = {'True' if en_dbg else 'False'}",
        "comptime UNUSED_K: Int = 42",
        "",
        "struct ParityU:",
    ]
    for fn, ft in fields:
        lines.append(f"    {fn}: {ft}")
    lines.append("")
    lines.append("@uniform(0, 0)")
    lines.append("var u: ParityU")
    lines.append("")

    if is_compute:
        lines.extend([
            "@storage(0, 1, read_write)",
            "var out_buf: Array[Vec4]",
            "",
        ])
    elif use_vout:
        lines.extend([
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
        ])

    lines.extend([
        "def mix_helper(a: Float32, b: Float32) -> Float32:",
        f"    return clamp(a * {k1} + b * {k2}, 0.0, 1.0) + a / 4.0",
        "",
    ])

    if is_compute:
        lines.extend([
            "@compute(64, 1, 1)",
            "def cs_main(gid: UVec3 @builtin(global_invocation_id)):",
            "    var idx = gid.x",
            "    var uv = Vec2(u.uv_x + Float32(idx) * 0.01, u.uv_y + Float32(gid.y) * 0.01)",
        ])
    elif use_vout:
        lines.extend([
            "@fragment",
            "def fs_main(inp: VOut) -> Vec4 @location(0):",
            "    var uv = inp.uv",
        ])
    else:
        lines.extend([
            "@fragment",
            "def fs_main(uv: Vec2 @location(0)) -> Vec4 @location(0):",
        ])

    extra_u = "u.tint.x" if deliberately_unaligned else "u.params.x"
    lines.extend([
        "    var px: Float32 = abs(uv.x) + 0.25",
        "    var py: Float32 = abs(uv.y) + 0.3",
        "    var inv_l: Float32 = 1.0 / sqrt(px * px + py * py + 0.4)",
        "    var acc: Float32 = mix_helper(px, py)",
        "    for i in range(6):",
        f"        var licm_v = sin(u.time * {k1}) * {k2} + cos(uv.x * 0.9)",
        "        acc += licm_v * (Float32(i) * 0.05 + 0.2)",
        "    comptime for k in range(N_TAPS):",
        "        acc += pow(px + Float32(k) * 0.1, 2.0) * 0.1",
        "    if EN_DBG:",
        "        acc += inv_l * 0.3",
        f"    var e2: Float32 = pow(2.0, clamp(uv.x - 0.5, -1.0, 1.0)) * 0.25 + {extra_u} * 0.2",
        "    var col = Vec3(acc * 0.3, e2 + u.gain * 0.2, inv_l)",
        "    var tone = col / (abs(col) + Vec3(1.0, 1.0, 1.0))",
    ])
    if is_compute:
        lines.append("    out_buf[idx] = Vec4(tone.x, tone.y, tone.z, 1.0)")
    else:
        lines.append("    return Vec4(tone.x, tone.y, tone.z, 1.0)")

    return {
        "cat": 10,
        "round": round_idx,
        "case": case_idx,
        "kind": "compute" if is_compute else "fragment",
        "has_vout": use_vout,
        "uniform_fields": fields,
        "source": "\n".join(lines) + "\n",
        "inputs": _make_inputs(rng, 6, fields),
        "meta": {"deliberately_unaligned": deliberately_unaligned},
    }


GENERATORS = {
    1: gen_cat1_precedence_fastmath,
    2: gen_cat2_controlflow,
    3: gen_cat3_comptime,
    4: gen_cat4_inlining_mut,
    5: gen_cat5_std140_ts,
    6: gen_cat6_methods_generics,
    7: gen_cat7_virtual_imports,
    8: gen_cat8_negative_safety,
    9: gen_cat9_vulkan_hw,
    10: gen_cat10_parity_diff,
}


# ── Node.js Comprehensive Compiler + WGSL Evaluator + TS Packer Harness ───────


NODE_AUDIT_JS = r"""
"use strict";
const fs = require("fs");
const vm = require("vm");
const mod = require("module");

const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const appCode = fs.readFileSync(payload.appJsPath, "utf8");

// Load compiler & layout/host-glue APIs from examples/flint_mojo_wgsl/app.js
const compSandbox = {
  console, Math, Number, String, Boolean, Array, Object, Map, Set, RegExp, JSON,
  Float32Array, Uint32Array, Int32Array, Uint8Array, ArrayBuffer, DataView,
  parseInt, parseFloat, isNaN, isFinite,
  TextEncoder, TextDecoder, WebAssembly,
};
vm.createContext(compSandbox);
vm.runInContext(
  appCode +
    "\nthis.__EXPORTS__ = { compileMojoToWGSL, installMojoCompiler, generateHostGlue, autoPackMojoSource };",
  compSandbox
);
const { compileMojoToWGSL, generateHostGlue, autoPackMojoSource } = compSandbox.__EXPORTS__;
// The compiler is Flint's own Mojo, built to WASM beside app.js
compSandbox.__EXPORTS__.installMojoCompiler(new WebAssembly.Module(
  fs.readFileSync(payload.appJsPath.replace(/app\.js$/, "flint_mojo_wgsl.wasm"))
));

// ── Full-Featured WGSL -> JS Transpiler (switch, pointers, structs, alpha-renaming) ──

function lexWgsl(src) {
  const tokens = [];
  let i = 0;
  const n = src.length;
  const twoChar = new Set([
    "+=", "-=", "*=", "/=", "%=", "++", "--", "<=", ">=", "==", "!=", "&&", "||", "->", "<<", ">>"
  ]);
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

const VEC_OR_MAT_CTORS = new Set([
  "vec2", "vec3", "vec4", "mat2x2", "mat3x3", "mat4x4", "array"
]);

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
    if (t.val !== val) {
      throw new Error(`WGSL parse error: expected '${val}', got '${t.val}' (${t.kind}) at tok ${pos}`);
    }
    return t;
  };

  // Scope stack for faithful WGSL shadowing without JS TDZ bugs
  const scopes = [new Map()];
  let alphaSeq = 0;
  const pushScope = () => scopes.push(new Map());
  const popScope = () => scopes.pop();
  const resolveId = (name) => {
    for (let s = scopes.length - 1; s >= 0; s--) {
      if (scopes[s].has(name)) return scopes[s].get(name);
    }
    return name;
  };
  const declareLocal = (name) => {
    let existsOuter = false;
    for (let s = scopes.length - 1; s >= 0; s--) {
      if (scopes[s].has(name)) { existsOuter = true; break; }
    }
    const mapped = existsOuter ? `${name}__s${++alphaSeq}` : name;
    scopes[scopes.length - 1].set(name, mapped);
    return mapped;
  };

  const structDefs = new Map(); // name -> [{ name, ty }]

  function skipAttr() {
    while (peek().val === "@") {
      next();
      next();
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

  function parseTypeName() {
    skipAttr();
    let name = peek().kind === "id" ? next().val : "f32";
    if (peek().val === "<") {
      let d = 0;
      do {
        const t = next();
        if (t.val === "<") d++;
        else if (t.val === "<<") d += 2;
        else if (t.val === ">") d--;
        else if (t.val === ">>") d -= 2;
      } while (d > 0 && peek().kind !== "eof");
    }
    return name;
  }

  function parseExpr() { return parseLogicalOr(); }
  function parseLogicalOr() {
    let left = parseLogicalAnd();
    while (match("||")) left = `(${left} || ${parseLogicalAnd()})`;
    return left;
  }
  function parseLogicalAnd() {
    let left = parseBitOr();
    while (match("&&")) left = `(${left} && ${parseBitOr()})`;
    return left;
  }
  function parseBitOr() {
    let left = parseBitXor();
    while (match("|")) left = `((${left} | 0) | (${parseBitXor()} | 0))`;
    return left;
  }
  function parseBitXor() {
    let left = parseBitAnd();
    while (match("^")) left = `((${left} | 0) ^ (${parseBitAnd()} | 0))`;
    return left;
  }
  function parseBitAnd() {
    let left = parseEquality();
    while (match("&")) left = `((${left} | 0) & (${parseEquality()} | 0))`;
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
    if (match("*")) return `_deref(${parseUnary()})`;
    if (match("&")) {
      const lv = parseLValue();
      const getter = lvalRead(lv);
      const setter = lvalWrite(lv, "__ref_v");
      return `_mkRef(() => (${getter}), (__ref_v) => { ${setter}; })`;
    }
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
      if (VEC_OR_MAT_CTORS.has(name) && peek().val === "<") {
        let d = 0;
        do {
          const gt = next();
          if (gt.val === "<") d++;
          else if (gt.val === "<<") d += 2;
          else if (gt.val === ">") d--;
          else if (gt.val === ">>") d -= 2;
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
      return resolveId(name);
    }
    throw new Error(`WGSL unexpected token '${t.val}' (${t.kind}) at tok ${pos}`);
  }

  function parseLValue() {
    let deref = false;
    let base = "";
    if (peek().val === "(" && peek(1).val === "*" && peek(2).kind === "id" && peek(3).val === ")") {
      next(); next();
      base = resolveId(next().val);
      expect(")");
      deref = true;
    } else if (match("*")) {
      if (match("(")) {
        base = resolveId(next().val);
        expect(")");
      } else {
        base = resolveId(next().val);
      }
      deref = true;
    } else {
      base = resolveId(next().val);
    }
    const steps = [];
    while (true) {
      if (match(".")) steps.push({ kind: "prop", name: next().val });
      else if (match("[")) { const idx = parseExpr(); expect("]"); steps.push({ kind: "idx", expr: idx }); }
      else break;
    }
    return { deref, base, steps };
  }

  function lvalRead(lv) {
    let e = lv.deref ? `_deref(${lv.base})` : lv.base;
    for (const s of lv.steps) {
      e = s.kind === "prop" ? `_get(${e}, ${JSON.stringify(s.name)})` : `_idx(${e}, ${s.expr})`;
    }
    return e;
  }

  function lvalWrite(lv, rhs) {
    if (lv.steps.length === 0) {
      if (lv.deref) return `${lv.base}.set(${rhs})`;
      return `${lv.base} = _clone(${rhs})`;
    }
    let target = lv.deref ? `_deref(${lv.base})` : lv.base;
    for (let k = 0; k < lv.steps.length - 1; k++) {
      const s = lv.steps[k];
      target = s.kind === "prop" ? `_get(${target}, ${JSON.stringify(s.name)})` : `_idx(${target}, ${s.expr})`;
    }
    const last = lv.steps[lv.steps.length - 1];
    if (last.kind === "prop") return `_setProp(${target}, ${JSON.stringify(last.name)}, ${rhs})`;
    return `_setIdx(${target}, ${last.expr}, ${rhs})`;
  }

  function parseBlock(ownScope = true) {
    expect("{");
    if (ownScope) pushScope();
    const stmts = [];
    while (peek().val !== "}" && peek().kind !== "eof") {
      stmts.push(parseStmt());
    }
    if (ownScope) popScope();
    expect("}");
    return `{\n${stmts.join("\n")}\n}`;
  }

  function parseSimpleInitOrStep() {
    if (peek().val === "var" || peek().val === "let") {
      const kw = next().val === "var" ? "let" : "const";
      const rawVn = next().val;
      let ty = "f32";
      if (match(":")) ty = parseTypeName();
      if (match("=")) {
        const rhs = parseExpr();
        const vn = declareLocal(rawVn);
        return `${kw} ${vn} = _clone(${rhs})`;
      }
      const vn = declareLocal(rawVn);
      return `${kw} ${vn} = _default(${JSON.stringify(ty)})`;
    }
    const lv = parseLValue();
    if (match("++")) return lvalWrite(lv, `_add(${lvalRead(lv)}, 1)`);
    if (match("--")) return lvalWrite(lv, `_sub(${lvalRead(lv)}, 1)`);
    if (match("=")) return lvalWrite(lv, parseExpr());
    if (match("+=")) return lvalWrite(lv, `_add(${lvalRead(lv)}, ${parseExpr()})`);
    if (match("-=")) return lvalWrite(lv, `_sub(${lvalRead(lv)}, ${parseExpr()})`);
    if (match("*=")) return lvalWrite(lv, `_mul(${lvalRead(lv)}, ${parseExpr()})`);
    if (match("/=")) return lvalWrite(lv, `_div(${lvalRead(lv)}, ${parseExpr()})`);
    return lvalRead(lv);
  }

  function parseStmt() {
    if (peek().val === "{") return parseBlock(true);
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
      else cond = parseExpr();
      const thenBlk = parseBlock(true);
      let code = `if (${cond}) ${thenBlk}`;
      while (match("else")) {
        if (match("if")) {
          let ec;
          if (match("(")) { ec = parseExpr(); expect(")"); }
          else ec = parseExpr();
          code += ` else if (${ec}) ${parseBlock(true)}`;
        } else {
          code += ` else ${parseBlock(true)}`;
          break;
        }
      }
      return code;
    }
    if (match("switch")) {
      let sel;
      if (match("(")) { sel = parseExpr(); expect(")"); }
      else sel = parseExpr();
      expect("{");
      const arms = [];
      while (peek().val !== "}" && peek().kind !== "eof") {
        if (match("default")) {
          match(":");
          arms.push(`default: ${parseBlock(true)} break;`);
        } else if (match("case")) {
          const labels = [];
          let isDef = false;
          while (peek().val !== ":" && peek().val !== "{" && peek().kind !== "eof") {
            if (match("default")) isDef = true;
            else labels.push(parseExpr());
            match(",");
          }
          match(":");
          const blk = parseBlock(true);
          const lblCode = labels.map((l) => `case (${l} | 0):`).join(" ") + (isDef ? " default:" : "");
          arms.push(`${lblCode} ${blk} break;`);
        } else {
          throw new Error(`WGSL switch unexpected token '${peek().val}' at tok ${pos}`);
        }
      }
      expect("}");
      return `switch ((${sel}) | 0) {\n${arms.join("\n")}\n}`;
    }
    if (match("for")) {
      expect("(");
      pushScope();
      const init = peek().val !== ";" ? parseSimpleInitOrStep() : "";
      expect(";");
      const cond = peek().val !== ";" ? parseExpr() : "true";
      expect(";");
      const step = peek().val !== ")" ? parseSimpleInitOrStep() : "";
      expect(")");
      const body = parseBlock(true);
      popScope();
      return `{ let __guard = 0; for (${init}; ${cond}; ${step}) { if (++__guard > 10000) throw new Error("loop guard exceeded"); ${body} } }`;
    }
    if (match("while")) {
      let cond;
      if (match("(")) { cond = parseExpr(); expect(")"); }
      else cond = parseExpr();
      const body = parseBlock(true);
      return `{ let __guard = 0; while (${cond}) { if (++__guard > 10000) throw new Error("loop guard exceeded"); ${body} } }`;
    }
    if (peek().val === "var" || peek().val === "let" || peek().val === "const") {
      const origKw = next().val;
      const jsKw = origKw === "var" ? "let" : "const";
      const rawVn = next().val;
      let ty = "f32";
      if (match(":")) ty = parseTypeName();
      if (match("=")) {
        const rhs = parseExpr();
        expect(";");
        const vn = declareLocal(rawVn);
        return `${jsKw} ${vn} = _clone(${rhs});`;
      }
      expect(";");
      const vn = declareLocal(rawVn);
      return `${jsKw} ${vn} = _default(${JSON.stringify(ty)});`;
    }
    // Assignment (including pointer deref `(*x) = ...` / `*x = ...`) or call statement
    const save = pos;
    const startsLVal =
      peek().kind === "id" ||
      peek().val === "*" ||
      (peek().val === "(" && peek(1).val === "*" && peek(2).kind === "id" && peek(3).val === ")");
    if (startsLVal) {
      try {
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
      } catch (_) {}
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
      const sName = next().val;
      expect("{");
      const sFields = [];
      while (peek().val !== "}" && peek().kind !== "eof") {
        skipAttr();
        if (peek().val === "}") break;
        const fName = next().val;
        expect(":");
        const fTy = parseTypeName();
        sFields.push({ name: fName, ty: fTy });
        match(",");
      }
      expect("}");
      match(";");
      structDefs.set(sName, sFields);
      // Emit struct constructor function
      const ctorParams = sFields.map((f) => f.name).join(", ");
      const ctorBody = sFields
        .map((f) => `${f.name}: ${f.name} !== undefined ? _clone(${f.name}) : _default(${JSON.stringify(f.ty)})`)
        .join(", ");
      topOut.push(`function ${sName}(${ctorParams}) { return { ${ctorBody} }; }`);
      topOut.push(`__STRUCT_DEFAULTS__[${JSON.stringify(sName)}] = () => ({ ${sFields.map((f) => `${f.name}: _default(${JSON.stringify(f.ty)})`).join(", ")} });`);
      continue;
    }
    if (match("const")) {
      const cn = next().val;
      if (match(":")) parseTypeName();
      expect("=");
      const rhs = parseExpr();
      expect(";");
      topOut.push(`const ${cn} = _clone(${rhs});`);
      continue;
    }
    if (match("var")) {
      let space = "";
      if (peek().val === "<") {
        next();
        space = next().val;
        while (peek().val !== ">" && peek().kind !== "eof") next();
        match(">");
      }
      const vName = peek().kind === "id" ? next().val : "";
      if (space === "workgroup" && vName) {
        while (peek().val !== ";" && peek().kind !== "eof") next();
        match(";");
        topOut.push(`const ${vName} = new Array(256).fill(0);`);
        continue;
      }
      while (peek().val !== ";" && peek().kind !== "eof") next();
      match(";");
      continue;
    }
    if (match("fn")) {
      const fnName = next().val;
      fnNames.push(fnName);
      expect("(");
      pushScope();
      const params = [];
      while (peek().val !== ")" && peek().kind !== "eof") {
        skipAttr();
        const pn = next().val;
        if (match(":")) parseTypeName();
        const mapped = declareLocal(pn);
        params.push(mapped);
        match(",");
      }
      expect(")");
      if (match("->")) parseTypeName();
      const body = parseBlock(false);
      popScope();
      topOut.push(`function ${fnName}(${params.join(", ")}) ${body}`);
      continue;
    }
    next();
  }
  return { jsCode: topOut.join("\n"), fnNames };
}

// ── Sandboxed WGSL Math Runtime ──────────────────────────────────────────────

function createWgslRuntime() {
  const __STRUCT_DEFAULTS__ = {};
  const isVec = (x) => x !== null && typeof x === "object" && Array.isArray(x._v);
  const mkVec = (arr) => ({ _v: arr, n: arr.length });
  const _mkRef = (get, set) => ({ _ref: true, get, set });
  const _deref = (p) => (p && p._ref ? p.get() : p);

  const flattenNums = (args, expected) => {
    const out = [];
    for (const a of args) {
      if (isVec(a)) {
        for (const c of a._v) out.push(c);
      } else {
        out.push(Number(a));
      }
    }
    if (out.length === 1 && expected > 1) return new Array(expected).fill(out[0]);
    if (out.length === 0) return new Array(expected).fill(0);
    return out.slice(0, expected);
  };
  const vec2 = (...args) => mkVec(flattenNums(args, 2));
  const vec3 = (...args) => mkVec(flattenNums(args, 3));
  const vec4 = (...args) => mkVec(flattenNums(args, 4));

  const _clone = (x) => {
    if (x === null || typeof x !== "object") return x;
    if (x._ref) return x;
    if (isVec(x)) return mkVec(x._v.slice());
    if (Array.isArray(x)) return x.map(_clone);
    const copy = {};
    for (const [k, v] of Object.entries(x)) copy[k] = _clone(v);
    return copy;
  };
  const _default = (ty) => {
    if (ty === "vec2") return vec2(0, 0);
    if (ty === "vec3") return vec3(0, 0, 0);
    if (ty === "vec4") return vec4(0, 0, 0, 0);
    if (ty === "bool") return false;
    if (__STRUCT_DEFAULTS__[ty]) return __STRUCT_DEFAULTS__[ty]();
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
    return isVec(arr) ? arr._v[k] : arr[k];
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
      out.push(fn(isVec(a) ? a._v[i] : a, isVec(b) ? b._v[i] : b, isVec(c) ? c._v[i] : c));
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
  const normalize = (v) => _div(v, length(v));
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
  const select = (f, t, cond) => (cond ? t : f);

  return {
    __STRUCT_DEFAULTS__,
    vec2, vec3, vec4, _clone, _default, _get, _setProp, _idx, _setIdx, _mkRef, _deref,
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
    clamp, saturate, fma, mix, smoothstep, step, select,
    dot, length, distance, normalize,
    workgroupBarrier: () => {},
    storageBarrier: () => {},
  };
}

function buildUniformObj(uMap, rt) {
  const obj = {};
  for (const [k, v] of Object.entries(uMap || {})) {
    if (Array.isArray(v)) {
      if (v.length === 2) obj[k] = rt.vec2(...v);
      else if (v.length === 3) obj[k] = rt.vec3(...v);
      else if (v.length === 4) obj[k] = rt.vec4(...v);
      else obj[k] = v.slice();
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

function compareOutputs(outA, outB, tol) {
  let maxErr = 0;
  for (let k = 0; k < outA.length; k++) {
    for (let ch = 0; ch < 4; ch++) {
      const a = outA[k][ch], b = outB[k][ch];
      if (!Number.isFinite(a) || !Number.isFinite(b)) {
        return { ok: false, maxErr: Infinity, err: `Non-finite output on input ${k} ch ${ch}: A=${a}, B=${b}` };
      }
      const d = Math.abs(a - b);
      if (d > maxErr) maxErr = d;
    }
  }
  if (maxErr >= tol) {
    return { ok: false, maxErr, err: `Semantic mismatch: max_abs_err=${maxErr.toExponential(3)} >= ${tol}` };
  }
  return { ok: true, maxErr, err: "" };
}

// ── Static WGSL Invariant Checks ─────────────────────────────────────────────

function stripComments(wgsl) {
  return wgsl.split("\n").map((l) => l.split("//")[0]).join("\n");
}

function checkDeadConstLeaks(wgsl, deadNames) {
  const code = stripComments(wgsl);
  const leaked = [];
  for (const name of deadNames) {
    if (new RegExp(`\\bconst\\s+${name}\\b`).test(code)) leaked.push(name);
  }
  return leaked;
}

function checkAddrOfNotLetOrDce(wgsl, expectedMutVars) {
  const code = stripComments(wgsl);
  const issues = [];
  // Check any `&varName` actually present in WGSL
  const addrVars = new Set(expectedMutVars || []);
  const reAddr = /&([A-Za-z_][A-Za-z0-9_]*)\b/g;
  let m;
  while ((m = reAddr.exec(code)) !== null) addrVars.add(m[1]);

  for (const vn of addrVars) {
    if (new RegExp(`\\blet\\s+${vn}\\b`).test(code)) {
      issues.push(`&${vn} target falsely promoted to 'let ${vn}' (illegal in WGSL)`);
    }
    if (!new RegExp(`\\bvar\\s+${vn}\\b`).test(code) && new RegExp(`&${vn}\\b`).test(code)) {
      issues.push(`&${vn} declaration was dead-eliminated while '&${vn}' is still used`);
    }
  }
  return issues;
}

function checkStd140Alignment(layout) {
  const errs = [];
  const expectedAlign = (ty) => {
    if (ty === "f32" || ty === "i32" || ty === "u32") return [4, 4];
    if (ty.startsWith("vec2<")) return [8, 8];
    if (ty.startsWith("vec3<")) return [16, 12];
    if (ty.startsWith("vec4<")) return [16, 16];
    if (ty.startsWith("mat2x2<")) return [8, 16];
    if (ty.startsWith("mat3x3<")) return [16, 48];
    if (ty.startsWith("mat4x4<")) return [16, 64];
    return [4, 4];
  };
  for (const s of (layout.structs || [])) {
    if (s.kind === "stage_io") continue;
    let prevEnd = 0;
    for (const f of (s.fields || [])) {
      const [reqAlign, reqSize] = expectedAlign(f.type);
      if (f.offset % reqAlign !== 0) {
        errs.push(`${s.name}.${f.name} (${f.type}) offset ${f.offset} not aligned to ${reqAlign}B`);
      }
      if (f.size !== reqSize) {
        errs.push(`${s.name}.${f.name} (${f.type}) size ${f.size} != expected ${reqSize}B`);
      }
      if (f.offset < prevEnd) {
        errs.push(`${s.name}.${f.name} offset ${f.offset} overlaps previous end ${prevEnd}`);
      }
      prevEnd = f.offset + f.size;
    }
    if (s.sizeBytes < prevEnd) {
      errs.push(`${s.name} sizeBytes ${s.sizeBytes} < last field end ${prevEnd}`);
    }
    if (s.layoutRule === "std140" && (s.uniformMinBindingSize % 16 !== 0 || s.uniformMinBindingSize < s.sizeBytes)) {
      errs.push(`${s.name} uniformMinBindingSize ${s.uniformMinBindingSize} invalid for std140 (sizeBytes=${s.sizeBytes})`);
    }
  }
  return errs;
}

function testTsPackerExecution(layout, entries) {
  const glue = generateHostGlue(layout, entries, "AuditCat5");
  const tsCode = glue.tsCode || glue.ts || "";
  if (!tsCode.includes("export function write")) {
    return { ok: false, err: "generateHostGlue produced no write* TS packer function" };
  }
  // Use Node 22 native TypeScript type stripping!
  let jsCode;
  try {
    jsCode = mod.stripTypeScriptTypes(tsCode).replace(/\bexport\s+/g, "");
  } catch (e) {
    return { ok: false, err: `stripTypeScriptTypes failed: ${e.message}` };
  }
  const sb = {
    DataView, ArrayBuffer, Float32Array, Int32Array, Uint32Array, Uint8Array, Math, Number,
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 },
  };
  vm.createContext(sb);
  const exportsCapture = (layout.structs || [])
    .filter((s) => s.kind !== "stage_io" && s.fields && s.fields.length > 0)
    .map((s) => `this.__WRITERS__[${JSON.stringify(s.name)}] = write${s.name};`);
  try {
    vm.runInContext(
      `this.__WRITERS__ = {};\n${jsCode}\n${exportsCapture.join("\n")}`,
      sb,
      { timeout: 2000 }
    );
  } catch (e) {
    return { ok: false, err: `TS packer JS exec failed: ${e.message}` };
  }

  for (const s of (layout.structs || [])) {
    if (s.kind === "stage_io" || !s.fields || s.fields.length === 0) continue;
    const writer = sb.__WRITERS__[s.name];
    if (typeof writer !== "function") {
      return { ok: false, err: `Missing TS writer function write${s.name}` };
    }
    const byteSize = s.layoutRule === "std140" ? (s.uniformMinBindingSize || s.sizeBytes) : s.sizeBytes;
    const baseOff = 16; // Test non-zero baseOffset too!
    const buf = new ArrayBuffer(baseOff + byteSize);
    const view = new DataView(buf);
    const data = {};
    let seed = 1.25;
    const nxt = () => { seed += 0.375; return Math.fround(seed); };
    for (const f of s.fields) {
      const ty = f.type.trim();
      if (ty === "f32" || ty === "f16") data[f.name] = nxt();
      else if (ty.startsWith("vec2<")) data[f.name] = [nxt(), nxt()];
      else if (ty.startsWith("vec3<")) data[f.name] = [nxt(), nxt(), nxt()];
      else if (ty.startsWith("vec4<")) data[f.name] = [nxt(), nxt(), nxt(), nxt()];
      else if (ty === "mat3x3<f32>") data[f.name] = Array.from({ length: 9 }, nxt);
      else if (ty === "mat4x4<f32>") data[f.name] = Array.from({ length: 16 }, nxt);
      else data[f.name] = nxt();
    }
    writer(view, data, baseOff);
    // Verify every single float landed at its exact std140/std430 byte offset!
    for (const f of s.fields) {
      const ty = f.type.trim();
      const off = baseOff + f.offset;
      if (ty === "f32") {
        const got = view.getFloat32(off, true);
        if (Math.abs(got - data[f.name]) > 1e-5) {
          return { ok: false, err: `TS packer ${s.name}.${f.name} @${f.offset}: got ${got}, exp ${data[f.name]}` };
        }
      } else if (/^vec([234])<f32>$/.test(ty)) {
        const n = parseInt(ty[3], 10);
        for (let k = 0; k < n; k++) {
          const got = view.getFloat32(off + k * 4, true);
          if (Math.abs(got - data[f.name][k]) > 1e-5) {
            return { ok: false, err: `TS packer ${s.name}.${f.name}[${k}] @${f.offset + k * 4}: got ${got}, exp ${data[f.name][k]}` };
          }
        }
      } else if (ty === "mat3x3<f32>") {
        for (let col = 0; col < 3; col++) {
          for (let row = 0; row < 3; row++) {
            const got = view.getFloat32(off + col * 16 + row * 4, true);
            const exp = data[f.name][col * 3 + row];
            if (Math.abs(got - exp) > 1e-5) {
              return { ok: false, err: `TS packer ${s.name}.${f.name}[c${col},r${row}]: got ${got}, exp ${exp}` };
            }
          }
        }
      } else if (ty === "mat4x4<f32>") {
        for (let k = 0; k < 16; k++) {
          const got = view.getFloat32(off + k * 4, true);
          if (Math.abs(got - data[f.name][k]) > 1e-5) {
            return { ok: false, err: `TS packer ${s.name}.${f.name}[${k}]: got ${got}, exp ${data[f.name][k]}` };
          }
        }
      }
    }
  }
  return { ok: true, err: "" };
}

function summarizeBindings(res) {
  let bindings = 0;
  if (res.layout && Array.isArray(res.layout.bindGroupLayouts)) {
    for (const g of res.layout.bindGroupLayouts) {
      if (Array.isArray(g.entries)) bindings += g.entries.length;
    }
  }
  return {
    ok: Boolean(res.ok),
    entries: Array.isArray(res.entries) ? res.entries.length : 0,
    bindings,
    std140_warnings: res.layout ? (res.layout.warningsCount || 0) : -1,
  };
}

// ── Mode 1: Run all 1,000 JS cases; Mode 2: Evaluate native WGSLs vs JS -O0 ──

if (payload.mode === "audit_js") {
  const out = [];
  for (const c of payload.cases) {
    const rec = {
      id: c.id,
      cat: c.cat,
      round: c.round,
      case: c.case,
      js_pass: false,
      max_abs_err: 0,
      error: "",
      js0_out: null,
      js3_summary: null,
    };
    try {
      if (c.cat === 8) {
        // Negative Safety Gate: MUST REJECT (ok === false)
        const r3 = compileMojoToWGSL(c.source, 3);
        rec.js3_summary = summarizeBindings(r3);
        if (r3.ok) {
          rec.js_pass = false;
          rec.error = `JS safety-gate ESCAPE: illegal '${c.meta.violation}' shader was ACCEPTED (ok=true, errors=0)`;
        } else {
          rec.js_pass = true;
        }
        out.push(rec);
        continue;
      }

      if (c.cat === 9) {
        // Vulkan HW category: also sanity-check JS compilation succeeds cleanly
        const r3 = compileMojoToWGSL(c.source, 3);
        rec.js3_summary = summarizeBindings(r3);
        rec.js_pass = Boolean(r3.ok);
        if (!r3.ok) rec.error = `JS -O3 compile failed on Vulkan shader: ${(r3.errors || []).join("; ")}`;
        out.push(rec);
        continue;
      }

      if (c.cat === 5) {
        // std140/std430 alignment + autoPack + self-hosting TS execution
        const r3 = compileMojoToWGSL(c.source, 3);
        rec.js3_summary = summarizeBindings(r3);
        if (!r3.ok) {
          rec.error = `JS -O3 compile failed: ${(r3.errors || []).join("; ")}`;
          out.push(rec);
          continue;
        }
        const alignErrs = checkStd140Alignment(r3.layout);
        if (alignErrs.length > 0) {
          rec.error = `std140/std430 alignment violation: ${alignErrs[0]}`;
          out.push(rec);
          continue;
        }
        const tsCheck = testTsPackerExecution(r3.layout, r3.entries);
        if (!tsCheck.ok) {
          rec.error = tsCheck.err;
          out.push(rec);
          continue;
        }
        // Test autoPackMojoSource
        const packed = autoPackMojoSource(c.source, r3.layout);
        if (packed.packed && packed.packed.length > 0) {
          const rPacked = compileMojoToWGSL(packed.src, 3);
          if (!rPacked.ok) {
            rec.error = `autoPack produced uncompilable Mojo: ${(rPacked.errors || []).join("; ")}`;
            out.push(rec);
            continue;
          }
          const pAlignErrs = checkStd140Alignment(rPacked.layout);
          if (pAlignErrs.length > 0) {
            rec.error = `autoPack corrupted alignment: ${pAlignErrs[0]}`;
            out.push(rec);
            continue;
          }
          const origU = (r3.layout.structs || []).find((s) => s.name === "ExoticUniforms");
          const packU = (rPacked.layout.structs || []).find((s) => s.name === "ExoticUniforms");
          if (!origU || !packU) {
            rec.error = "autoPack lost ExoticUniforms struct";
            out.push(rec);
            continue;
          }
          if (packU.sizeBytes > origU.sizeBytes || packU.uniformMinBindingSize > origU.uniformMinBindingSize) {
            rec.error = `autoPack increased size: ${origU.sizeBytes}B -> ${packU.sizeBytes}B`;
            out.push(rec);
            continue;
          }
          if (packU.fields.length !== origU.fields.length) {
            rec.error = `autoPack field count mismatch: ${origU.fields.length} -> ${packU.fields.length}`;
            out.push(rec);
            continue;
          }
          const tsPacked = testTsPackerExecution(rPacked.layout, rPacked.entries);
          if (!tsPacked.ok) {
            rec.error = `autoPack TS packer failed: ${tsPacked.err}`;
            out.push(rec);
            continue;
          }
        }
        rec.js_pass = true;
        out.push(rec);
        continue;
      }

      // Differential -O0 vs -O3 categories: 1, 2, 3, 4, 6, 7, 10
      const r0 = compileMojoToWGSL(c.source, 0);
      const r3 = compileMojoToWGSL(c.source, 3);
      rec.js3_summary = summarizeBindings(r3);
      if (!r0.ok) {
        rec.error = `JS -O0 compile failed: ${(r0.errors || []).join("; ")}`;
        out.push(rec);
        continue;
      }
      if (!r3.ok) {
        rec.error = `JS -O3 compile failed: ${(r3.errors || []).join("; ")}`;
        out.push(rec);
        continue;
      }

      // Category-specific static WGSL checks
      if (c.cat === 3) {
        const leaked = checkDeadConstLeaks(r3.wgsl, c.meta.dead_consts || []);
        if (leaked.length > 0) {
          rec.error = `JS -O3 dead const leak: ${leaked.join(", ")}`;
          out.push(rec);
          continue;
        }
      } else if (c.cat === 4) {
        const mutIssues = checkAddrOfNotLetOrDce(r3.wgsl, c.meta.mut_vars || []);
        if (mutIssues.length > 0) {
          rec.error = `JS -O3 mut pointer bug: ${mutIssues[0]}`;
          out.push(rec);
          continue;
        }
      } else if (c.cat === 6) {
        const code3 = stripComments(r3.wgsl);
        if (/\bself\./.test(code3)) {
          rec.error = "JS -O3 left unresolved 'self.' method access in WGSL";
          out.push(rec);
          continue;
        }
        if (/\btap\s*\[/.test(code3)) {
          rec.error = "JS -O3 left unmonomorphized 'tap[...]' in WGSL";
          out.push(rec);
          continue;
        }
        if ((r3.stats && r3.stats.monomorphized || 0) < 3) {
          rec.error = `JS -O3 expected >=3 monomorphizations, got ${r3.stats ? r3.stats.monomorphized : 0}`;
          out.push(rec);
          continue;
        }
      } else if (c.cat === 7) {
        const code0 = stripComments(r0.wgsl);
        const code3 = stripComments(r3.wgsl);
        for (const sym of (c.meta.must_be_absent || [])) {
          if (new RegExp(`\\bfn\\s+${sym}\\s*\\(`).test(code0) || new RegExp(`\\bfn\\s+${sym}\\s*\\(`).test(code3)) {
            rec.error = `JS tree-shaking failed: unimported/unused helper '${sym}' present in WGSL`;
            break;
          }
        }
        if (rec.error) { out.push(rec); continue; }
      }

      // Numerical semantic differential evaluation (-O0 vs -O3)
      const out0 = evaluateWgsl(r0.wgsl, c.kind, c.has_vout, c.inputs);
      const out3 = evaluateWgsl(r3.wgsl, c.kind, c.has_vout, c.inputs);
      if (c.save_o0_out) rec.js0_out = out0;
      const cmp = compareOutputs(out0, out3, payload.tol);
      rec.max_abs_err = Number.isFinite(cmp.maxErr) ? cmp.maxErr : 999999;
      if (!cmp.ok) {
        rec.error = `JS -O0 vs -O3 ${cmp.err}`;
        out.push(rec);
        continue;
      }
      rec.js_pass = true;
    } catch (e) {
      rec.error = `JS eval exception: ${e && e.message ? e.message : String(e)}`;
    }
    out.push(rec);
  }
  process.stdout.write(JSON.stringify({ results: out }));
} else if (payload.mode === "eval_native_wgsl") {
  const out = [];
  for (const item of payload.items) {
    const rec = { id: item.id, ok: false, max_abs_err: 0, error: "" };
    try {
      if (item.cat === 3) {
        const leaked = checkDeadConstLeaks(item.wgsl, item.meta.dead_consts || []);
        if (leaked.length > 0) {
          rec.error = `Native -O3 dead const leak: ${leaked.join(", ")}`;
          out.push(rec);
          continue;
        }
      } else if (item.cat === 4) {
        const mutIssues = checkAddrOfNotLetOrDce(item.wgsl, item.meta.mut_vars || []);
        if (mutIssues.length > 0) {
          rec.error = `Native -O3 mut pointer bug: ${mutIssues[0]}`;
          out.push(rec);
          continue;
        }
      } else if (item.cat === 6) {
        const code = stripComments(item.wgsl);
        if (/\bself\./.test(code)) {
          rec.error = "Native -O3 left unresolved 'self.' in WGSL";
          out.push(rec);
          continue;
        }
        if (/\btap\s*\[/.test(code)) {
          rec.error = "Native -O3 left unmonomorphized 'tap[...]' in WGSL";
          out.push(rec);
          continue;
        }
      } else if (item.cat === 7) {
        const code = stripComments(item.wgsl);
        for (const sym of (item.meta.must_be_absent || [])) {
          if (new RegExp(`\\bfn\\s+${sym}\\s*\\(`).test(code)) {
            rec.error = `Native tree-shaking failed: unused helper '${sym}' present in WGSL`;
            break;
          }
        }
        if (rec.error) { out.push(rec); continue; }
      }

      if (item.js0_out && item.inputs && item.inputs.length > 0) {
        const natOut = evaluateWgsl(item.wgsl, item.kind, item.has_vout, item.inputs);
        const cmp = compareOutputs(item.js0_out, natOut, payload.tol);
        rec.max_abs_err = Number.isFinite(cmp.maxErr) ? cmp.maxErr : 999999;
        if (!cmp.ok) {
          rec.error = `Native -O3 vs JS -O0 ${cmp.err}`;
          out.push(rec);
          continue;
        }
      }
      rec.ok = true;
    } catch (e) {
      rec.error = `Native WGSL parse/eval error: ${e && e.message ? e.message : String(e)}`;
    }
    out.push(rec);
  }
  process.stdout.write(JSON.stringify({ results: out }));
}
"""


def run_node(payload: dict[str, Any]) -> dict[str, Any]:
    proc = subprocess.run(
        ["node", "--no-warnings", "-e", NODE_AUDIT_JS],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Node harness failed (rc={proc.returncode}):\nstderr:\n{proc.stderr}\nstdout:\n{proc.stdout[:1000]}"
        )
    return json.loads(proc.stdout)


# ── Native CLI + Real NVIDIA GB10 Vulkan Execution ────────────────────────────


def invoke_native_cli(
    mojo_path: Path,
    wgsl_out: Path | None,
    verify_vulkan: bool = False,
    ssa_analyze: bool = False,
    check_spirv: bool = False,
    opt_level: int = 3,
) -> tuple[int, dict[str, Any] | None, str, str]:
    cmd = [str(CLI_BIN), "mojo-wgsl", str(mojo_path), "--opt", str(opt_level)]
    if wgsl_out is not None:
        cmd.extend(["--out", str(wgsl_out)])
    if check_spirv:
        cmd.append("--check-spirv")
    if verify_vulkan:
        cmd.append("--verify-vulkan")
    if ssa_analyze:
        cmd.append("--ssa-analyze")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    raw_out = proc.stdout.strip()
    parsed: dict[str, Any] | None = None
    if raw_out:
        last_line = raw_out.splitlines()[-1].strip()
        try:
            parsed = json.loads(last_line)
        except json.JSONDecodeError:
            parsed = None
    wgsl_text = wgsl_out.read_text(encoding="utf-8") if (wgsl_out and wgsl_out.exists()) else ""
    return proc.returncode, parsed, wgsl_text, proc.stderr.strip()


def run_native_task(task: dict[str, Any]) -> dict[str, Any]:
    cid = task["id"]
    cat = task["cat"]
    mojo_path: Path = task["mojo_path"]
    wgsl_out: Path | None = task["wgsl_out"]
    verify_vk: bool = task["verify_vulkan"]
    ssa: bool = task["ssa_analyze"]
    chk_spv: bool = task["check_spirv"]

    rec: dict[str, Any] = {
        "id": cid,
        "cat": cat,
        "round": task["round"],
        "case": task["case"],
        "verify_vulkan": verify_vk,
        "native_pass": False,
        "vk_checked": verify_vk,
        "vk_ok": False,
        "vk_device": "",
        "error": "",
        "json": None,
        "wgsl": "",
    }
    try:
        rc, j, wgsl_text, stderr = invoke_native_cli(
            mojo_path,
            wgsl_out,
            verify_vulkan=verify_vk,
            ssa_analyze=ssa,
            check_spirv=chk_spv,
            opt_level=3,
        )
        rec["json"] = j
        rec["wgsl"] = wgsl_text

        if cat == 8:
            # Negative safety-gate: MUST be rejected (`ok == False`)!
            if j is None:
                # Non-JSON crash or non-zero exit? Check if crash vs rejection
                rec["error"] = f"Native CLI returned non-JSON (rc={rc}): {stderr[:200]}"
                return rec
            if j.get("ok", False):
                ssa_u = j.get("ssa_uniformity_ok", None)
                rec["error"] = (
                    f"Native safety-gate ESCAPE: illegal '{task['meta']['violation']}' shader ACCEPTED "
                    f"(ok=true, errors={j.get('errors')}, ssa_uniformity_ok={ssa_u})"
                )
                return rec
            rec["native_pass"] = True
            return rec

        if j is None:
            rec["error"] = f"Native CLI returned non-JSON (rc={rc}): {stderr[:200]}"
            return rec
        if not j.get("ok", False):
            rec["error"] = f"Native -O3 failed (ok=false, errors={j.get('errors')}, rc={rc})"
            return rec

        if cat == 6:
            ml = int(j.get("methods_lowered", 0))
            gm = int(j.get("generics_monomorphized", 0))
            if ml < 2:
                rec["error"] = f"Native methods_lowered={ml} < 2"
                return rec
            if gm < 3:
                rec["error"] = f"Native generics_monomorphized={gm} < 3"
                return rec

        if cat == 9:
            spv_ok = bool(j.get("spirv_valid", False))
            par_ok = bool(j.get("parity_ok", False))
            full_ok = bool(j.get("spirv_full_body", False))
            uni_ok = bool(j.get("ssa_uniformity_ok", True))
            if not (spv_ok and par_ok and full_ok):
                rec["error"] = (
                    f"Native SPIR-V check failed: spirv_valid={spv_ok} parity_ok={par_ok} full_body={full_ok}"
                )
                return rec
            if not uni_ok:
                rec["error"] = "Native ssa_uniformity_ok=false on valid Vulkan shader"
                return rec
            if verify_vk:
                vk_avail = bool(j.get("vk_available", False))
                vk_dev = str(j.get("vk_device", ""))
                vk_mod = bool(j.get("vk_module_ok", False))
                vk_par = bool(j.get("vk_parity_ok", False))
                rec["vk_device"] = vk_dev
                rec["vk_ok"] = vk_avail and vk_mod and vk_par and spv_ok
                if not rec["vk_ok"]:
                    rec["error"] = (
                        f"NVIDIA GB10 Vulkan failed: vk_available={vk_avail} device={vk_dev!r} "
                        f"vk_module_ok={vk_mod} vk_parity_ok={vk_par} spirv_valid={spv_ok}"
                    )
                    return rec

        if cat == 10:
            js3 = task["js3_summary"]
            if js3 is None:
                rec["error"] = "Missing JS summary for parity comparison"
                return rec
            mj_ok = bool(j.get("ok", False))
            js_ok = bool(js3.get("ok", False))
            mj_ep = int(j.get("entry_points", -1))
            js_ep = int(js3.get("entries", -2))
            mj_bnd = int(j.get("uniforms", -1))
            js_bnd = int(js3.get("bindings", -2))
            mj_w = int(j.get("layout_warnings", -1))
            js_w = int(js3.get("std140_warnings", -2))
            if mj_ok != js_ok:
                rec["error"] = f"Parity ok mismatch: mojo={mj_ok} vs js={js_ok}"
                return rec
            if mj_ep != js_ep:
                rec["error"] = f"Parity entry_points mismatch: mojo={mj_ep} vs js={js_ep}"
                return rec
            if mj_bnd != js_bnd:
                rec["error"] = f"Parity bindings mismatch: mojo={mj_bnd} vs js={js_bnd}"
                return rec
            if (mj_w > 0) != (js_w > 0):
                rec["error"] = f"Parity std140 warning status mismatch: mojo={mj_w} vs js={js_w}"
                return rec

        rec["native_pass"] = True
    except Exception as exc:
        rec["error"] = f"Native invocation exception: {exc}"
    return rec


def minimal_snippet(src: str, max_lines: int = 16) -> str:
    lines = [l for l in src.splitlines() if l.strip()]
    if len(lines) <= max_lines:
        return "\n".join(f"      {l}" for l in lines)
    head = lines[: max_lines - 4]
    tail = lines[-3:]
    out = [f"      {l}" for l in head]
    out.append(f"      ... ({len(lines) - len(head) - len(tail)} lines omitted) ...")
    out.extend(f"      {l}" for l in tail)
    return "\n".join(out)


# ── Main 100-Round Driver ─────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser(
        description="100-Round Adversarial Compiler, NVIDIA GB10 Vulkan & Mojo<->JS Parity Audit"
    )
    parser.add_argument("--rounds", type=int, default=100, help="Total rounds (default: 100)")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed (default: 2026)")
    parser.add_argument("--per-round", type=int, default=10, help="Adversarial cases per round (default: 10)")
    parser.add_argument("--tol", type=float, default=1e-4, help="Max abs numerical error tolerance (default: 1e-4)")
    parser.add_argument(
        "--native-per-round",
        type=int,
        default=3,
        help="Native CLI sampled cases per round for Cats 1-5 & 7 (default: 3; Cats 6,8,9,10 run ALL)",
    )
    parser.add_argument(
        "--vulkan-per-round",
        type=int,
        default=3,
        help="Real NVIDIA GB10 --verify-vulkan compiles per round in Cat 9 (default: 3)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel threads for non-Vulkan CLI calls (default: 4)")
    parser.add_argument("--verbose", action="store_true", help="Print per-round diagnostics")
    args = parser.parse_args()

    if not APP_JS.exists():
        print(f"[ERROR] Missing JS compiler: {APP_JS}", file=sys.stderr)
        return 1
    if not CLI_BIN.exists():
        print(f"[ERROR] Missing native CLI binary: {CLI_BIN}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    rng = random.Random(args.seed)

    # Map rounds 1..N evenly across the 10 categories (for 100 rounds: exactly 10 rounds/category)
    round_cats: list[tuple[int, int]] = []
    for r in range(1, args.rounds + 1):
        cat_id = min(10, ((r - 1) * 10) // args.rounds + 1)
        round_cats.append((r, cat_id))

    # 1. Deterministically generate all rounds x per_round adversarial cases
    cases: list[dict[str, Any]] = []
    cid = 0
    for r_num, cat_id in round_cats:
        gen_fn = GENERATORS[cat_id]
        for ci in range(args.per_round):
            c = gen_fn(rng, r_num, ci)
            c["id"] = cid
            # Decide whether this case also gets native CLI verification
            if cat_id in (6, 8, 9, 10):
                c["run_native"] = True
            else:
                c["run_native"] = ci < min(args.native_per_round, args.per_round)
            # In Cat 9, pick diverse cases (frag_vert, comp_ssbo, comp_wg_barrier) for real GB10 Vulkan
            c["run_vulkan"] = (cat_id == 9) and (ci < min(args.vulkan_per_round, args.per_round))
            # Save JS -O0 numerical output for native WGSL differential comparison
            c["save_o0_out"] = c["run_native"] and (cat_id in (1, 2, 3, 4, 6, 7, 10))
            cases.append(c)
            cid += 1

    # 2. Run ALL cases in Node.js (JS compiler, differential -O0/-O3, std140/autoPack/TS exec, safety)
    t_js0 = time.perf_counter()
    node_payload = {
        "mode": "audit_js",
        "appJsPath": str(APP_JS),
        "tol": args.tol,
        "cases": [
            {
                "id": c["id"],
                "cat": c["cat"],
                "round": c["round"],
                "case": c["case"],
                "kind": c["kind"],
                "has_vout": c["has_vout"],
                "source": c["source"],
                "inputs": c["inputs"],
                "meta": c["meta"],
                "save_o0_out": c["save_o0_out"],
            }
            for c in cases
        ],
    }
    js_res_list = run_node(node_payload)["results"]
    js_by_id = {r["id"]: r for r in js_res_list}
    t_js_s = time.perf_counter() - t_js0

    # 3. Run Native Pure-Mojo CLI (fast parallel batch) + Real NVIDIA GB10 Vulkan (sequential)
    t_nat0 = time.perf_counter()
    tmpdir = Path(tempfile.mkdtemp(prefix="flint_audit100_"))
    native_by_id: dict[int, dict[str, Any]] = {}
    try:
        fast_tasks: list[dict[str, Any]] = []
        vk_tasks: list[dict[str, Any]] = []

        for c in cases:
            if not c["run_native"]:
                continue
            mojo_p = tmpdir / f"r{c['round']:03d}_c{c['case']:02d}_id{c['id']:04d}.mojo"
            mojo_p.write_text(c["source"], encoding="utf-8")
            need_wgsl = c["cat"] in (1, 2, 3, 4, 6, 7, 10)
            wgsl_p = (tmpdir / f"r{c['round']:03d}_c{c['case']:02d}_id{c['id']:04d}.wgsl") if need_wgsl else None
            task = {
                "id": c["id"],
                "cat": c["cat"],
                "round": c["round"],
                "case": c["case"],
                "mojo_path": mojo_p,
                "wgsl_out": wgsl_p,
                "verify_vulkan": c["run_vulkan"],
                "ssa_analyze": c["cat"] in (8, 9),
                "check_spirv": c["cat"] in (1, 9),
                "meta": c["meta"],
                "js3_summary": js_by_id[c["id"]]["js3_summary"],
            }
            if c["run_vulkan"]:
                vk_tasks.append(task)
            else:
                fast_tasks.append(task)

        # Parallel fast native CLI calls
        if fast_tasks:
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                for res in pool.map(run_native_task, fast_tasks):
                    native_by_id[res["id"]] = res

        # Sequential real NVIDIA GB10 Vulkan driver calls (zero driver contention)
        t_vk0 = time.perf_counter()
        for vt in vk_tasks:
            res = run_native_task(vt)
            native_by_id[res["id"]] = res
        t_vk_s = time.perf_counter() - t_vk0

        # 4. Numerically evaluate native -O3 WGSLs against JS -O0 outputs & check native invariants
        nat_eval_items = []
        for c in cases:
            cid_k = c["id"]
            nr = native_by_id.get(cid_k)
            jr = js_by_id[cid_k]
            if nr and nr["native_pass"] and nr["wgsl"] and c["cat"] in (1, 2, 3, 4, 6, 7, 10):
                nat_eval_items.append(
                    {
                        "id": cid_k,
                        "cat": c["cat"],
                        "kind": c["kind"],
                        "has_vout": c["has_vout"],
                        "wgsl": nr["wgsl"],
                        "inputs": c["inputs"],
                        "meta": c["meta"],
                        "js0_out": jr["js0_out"],
                    }
                )
        nat_eval_by_id: dict[int, dict[str, Any]] = {}
        if nat_eval_items:
            ev_res = run_node(
                {
                    "mode": "eval_native_wgsl",
                    "appJsPath": str(APP_JS),
                    "tol": args.tol,
                    "items": nat_eval_items,
                }
            )["results"]
            nat_eval_by_id = {r["id"]: r for r in ev_res}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    t_nat_s = time.perf_counter() - t_nat0

    # 5. Collate per-case, per-round, and per-category verdicts
    cat_names = dict(CATEGORIES)
    round_status: dict[int, dict[str, Any]] = {}
    all_failures: list[dict[str, Any]] = []

    for r_num, cat_id in round_cats:
        round_status[r_num] = {
            "round": r_num,
            "cat": cat_id,
            "pass_cases": 0,
            "total_cases": 0,
            "native_pass": 0,
            "native_total": 0,
            "vk_pass": 0,
            "vk_total": 0,
            "max_err": 0.0,
            "failures": [],
        }

    vk_devices: set[str] = set()
    for c in cases:
        cid_k = c["id"]
        r_num = c["round"]
        rs = round_status[r_num]
        rs["total_cases"] += 1

        jr = js_by_id[cid_k]
        nr = native_by_id.get(cid_k)
        er = nat_eval_by_id.get(cid_k)

        case_errs: list[str] = []
        if not jr["js_pass"]:
            case_errs.append(jr["error"] or "JS check failed")
        if jr["max_abs_err"] > rs["max_err"]:
            rs["max_err"] = float(jr["max_abs_err"])

        if nr is not None:
            rs["native_total"] += 1
            if nr["vk_checked"]:
                rs["vk_total"] += 1
                if nr["vk_device"]:
                    vk_devices.add(nr["vk_device"])
                if nr["vk_ok"]:
                    rs["vk_pass"] += 1
            if not nr["native_pass"]:
                case_errs.append(nr["error"] or "Native check failed")
            else:
                if er is not None and not er["ok"]:
                    case_errs.append(er["error"] or "Native WGSL eval failed")
                else:
                    rs["native_pass"] += 1
                    if er is not None and er["max_abs_err"] > rs["max_err"]:
                        rs["max_err"] = float(er["max_abs_err"])

        if not case_errs:
            rs["pass_cases"] += 1
        else:
            fail_rec = {
                "round": r_num,
                "case": c["case"],
                "cat": c["cat"],
                "cat_name": cat_names[c["cat"]],
                "root_cause": " | ".join(case_errs),
                "source": c["source"],
            }
            rs["failures"].append(fail_rec)
            all_failures.append(fail_rec)

    # 6. Build per-category 10-round summary table
    rows: list[tuple[str, str, str, str, str, str, str]] = []
    total_rounds_pass = 0
    total_cases_pass = 0
    total_cases_all = len(cases)
    total_nat_pass = 0
    total_nat_all = 0
    total_vk_pass = 0
    total_vk_all = 0

    for cat_id, cat_name in CATEGORIES:
        cat_rounds = [rs for rs in round_status.values() if rs["cat"] == cat_id]
        if not cat_rounds:
            continue
        r_min = min(rs["round"] for rs in cat_rounds)
        r_max = max(rs["round"] for rs in cat_rounds)
        r_pass = sum(1 for rs in cat_rounds if rs["pass_cases"] == rs["total_cases"])
        c_pass = sum(rs["pass_cases"] for rs in cat_rounds)
        c_tot = sum(rs["total_cases"] for rs in cat_rounds)
        n_pass = sum(rs["native_pass"] for rs in cat_rounds)
        n_tot = sum(rs["native_total"] for rs in cat_rounds)
        v_pass = sum(rs["vk_pass"] for rs in cat_rounds)
        v_tot = sum(rs["vk_total"] for rs in cat_rounds)
        c_max_err = max((rs["max_err"] for rs in cat_rounds), default=0.0)

        total_rounds_pass += r_pass
        total_cases_pass += c_pass
        total_nat_pass += n_pass
        total_nat_all += n_tot
        total_vk_pass += v_pass
        total_vk_all += v_tot

        if cat_id == 9:
            metric = f"GB10 VK {v_pass}/{v_tot}"
        elif cat_id == 8:
            metric = f"Rejected {c_pass}/{c_tot}"
        elif cat_id == 5:
            metric = f"TS+Pack {c_pass}/{c_tot}"
        else:
            metric = f"err={c_max_err:.2e}" if c_max_err < 1e5 else "err=INF/FAIL"

        status = "PASS" if r_pass == len(cat_rounds) else "FAIL"
        rows.append(
            (
                f"Rounds {r_min:2d}-{r_max:3d}",
                cat_name,
                f"{r_pass:2d}/{len(cat_rounds):2d}",
                f"{c_pass:3d}/{c_tot:3d}",
                f"{n_pass:3d}/{n_tot:3d}",
                metric,
                status,
            )
        )

    total_s = time.perf_counter() - t0
    headers = ("Rounds", "Adversarial Category", "Rounds", "Cases", "Native", "Key Metric", "Status")
    widths = [len(h) for h in headers]
    for r in rows:
        for i, col in enumerate(r):
            widths[i] = max(widths[i], len(col))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"

    print("=" * len(sep))
    print(f"  Flint MojoGPU -> WGSL 100-Round Adversarial Audit (seed={args.seed}, {args.rounds}x{args.per_round}={total_cases_all} tests)")
    print("=" * len(sep))
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        print(fmt.format(*r))
    print(sep)
    vk_dev_str = ", ".join(sorted(vk_devices)) if vk_devices else "n/a"
    print(
        f"  Summary : Rounds={total_rounds_pass}/{args.rounds} | Cases={total_cases_pass}/{total_cases_all} | "
        f"Native CLI={total_nat_pass}/{total_nat_all} | Vulkan ({vk_dev_str})={total_vk_pass}/{total_vk_all}"
    )
    print(
        f"  Timing  : Total={total_s:.2f}s (Node JS={t_js_s:.2f}s | Native+Eval={t_nat_s:.2f}s | Real GB10 Vulkan={t_vk_s:.2f}s)"
    )
    print("=" * len(sep))

    if args.verbose:
        for r_num, _ in round_cats:
            rs = round_status[r_num]
            st = "PASS" if rs["pass_cases"] == rs["total_cases"] else "FAIL"
            print(
                f"  [Round {r_num:03d} Cat {rs['cat']:02d}] {st} "
                f"cases={rs['pass_cases']}/{rs['total_cases']} native={rs['native_pass']}/{rs['native_total']} "
                f"max_err={rs['max_err']:.2e}"
            )

    if all_failures:
        # Per-category failure breakdown so no failing category is hidden behind the first 20 failures
        print("\n=== FAILURE BREAKDOWN BY CATEGORY ===")
        for cat_id, cat_name in CATEGORIES:
            cat_fails = [f for f in all_failures if f["cat"] == cat_id]
            if not cat_fails:
                continue
            counts: dict[str, int] = {}
            for cf in cat_fails:
                # Normalize numeric error magnitudes for grouping
                sig = re.sub(r"max_abs_err=[0-9.eE+-]+", "max_abs_err=<ERR>", cf["root_cause"])
                counts[sig] = counts.get(sig, 0) + 1
            print(f"  Cat {cat_id:2d} ({cat_name}): {len(cat_fails)} failing cases")
            for sig, cnt in sorted(counts.items(), key=lambda kv: -kv[1])[:6]:
                print(f"      - [{cnt:3d}x] {sig}")

        # Print exact first 20 failures with round #, category, root cause, and minimal failing Mojo snippet
        print(f"\n=== FIRST {min(20, len(all_failures))} FAILURES (out of {len(all_failures)} total failing cases) ===")
        for idx, f in enumerate(all_failures[:20], start=1):
            print(f"\n[{idx:02d}] Round {f['round']} Case #{f['case']} | Cat {f['cat']}: {f['cat_name']}")
            print(f"     Root Cause: {f['root_cause']}")
            print("     Minimal Failing Mojo Snippet:")
            print(minimal_snippet(f["source"], max_lines=22))
        print(f"\n[FAIL] Audit FAILED: {total_rounds_pass}/{args.rounds} rounds passed ({len(all_failures)} failing cases).")
        return 1

    print(f"\n[PASS] ALL {total_rounds_pass}/{args.rounds} ROUNDS PASSED ({total_cases_pass}/{total_cases_all} adversarial tests, 0 failures)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
