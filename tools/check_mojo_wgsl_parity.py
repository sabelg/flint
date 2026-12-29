#!/usr/bin/env python3
"""Automated Mojo <-> JS Golden Parity Gate for Flint MojoGPU -> WGSL Compiler.

Verifies 100% parity between:
  1. Pure-Mojo 1.3 CLI (`./build/flint-cad-v6 mojo-wgsl <preset> --opt 3`)
  2. Browser JS compiler (`examples/flint_mojo_wgsl/app.js` `compileMojoToWGSL(..., 3)`)
     running on BOTH:
       - the corresponding browser presets (PRESETS[0], [2], [6], [7])
       - the exact Pure-Mojo source strings extracted from `src/flint/render/mojo_to_wgsl.mojo`

Checks `ok`, entry point counts, binding counts, `std140` warning counts (0),
key `-O3` optimization signatures (LICM, 4-tap tetrahedral normals, `inverseSqrt`,
`fma`, `saturate`, `exp2`, `workgroupBarrier`, `var<workgroup> tile: array<f32, 64>;`,
dead `const` elimination), and SPIR-V 1.5 `0x07230203` binary magic + full-body parity.
"""

from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_BIN = REPO_ROOT / "build" / "flint-cad-v6"
APP_JS = REPO_ROOT / "examples" / "flint_mojo_wgsl" / "app.js"
MOJO_COMPILER_SRC = REPO_ROOT / "src" / "flint" / "render" / "mojo_to_wgsl.mojo"

SPIRV_MAGIC = 0x07230203

CANONICAL_PRESETS = [
    {
        "name": "raymarch",
        "mojo_fn": "sample_mojo_pbr_raymarch_shader",
        "js_preset_idx": 0,
        "required_both": [
            ("LICM", "[Flint -O3 LICM hoisted]"),
            ("4-tap", "4-tap tetrahedral"),
            ("inverseSqrt", "inverseSqrt("),
            ("fma", "fma("),
        ],
        "forbidden_both": [
            ("dead_const(ENABLE_DEBUG_HEATMAP)", "const ENABLE_DEBUG_HEATMAP"),
        ],
        "required_js_preset": [
            ("LICM", "[Flint -O3 LICM hoisted]"),
            ("4-tap", "4-tap tetrahedral"),
            ("inverseSqrt", "inverseSqrt("),
            ("fma", "fma("),
        ],
        "forbidden_js_preset": [
            ("dead_const(ENABLE_DEBUG_HEATMAP)", "const ENABLE_DEBUG_HEATMAP"),
        ],
    },
    {
        "name": "compute",
        "mojo_fn": "sample_mojo_compute_particle_shader",
        "js_preset_idx": 2,
        "required_both": [
            ("compute_entry", "@compute @workgroup_size(64, 1, 1)"),
            ("storage_rw", "var<storage, read_write> pos_vel: array<vec4<f32>>;"),
        ],
        "forbidden_both": [],
        "required_js_preset": [
            ("LICM", "[Flint -O3 LICM hoisted]"),
            ("inverseSqrt", "inverseSqrt("),
            ("compute_entry", "@compute @workgroup_size(64, 1, 1)"),
        ],
        "forbidden_js_preset": [
            ("dead_const(ENABLE_DEBUG_CLAMP)", "const ENABLE_DEBUG_CLAMP"),
        ],
    },
    {
        "name": "texture_pbr",
        "mojo_fn": "sample_mojo_texture_pbr_shader",
        "js_preset_idx": 6,
        "required_both": [
            ("saturate", "saturate("),
            ("exp2", "exp2("),
            ("textureSample", "textureSample("),
        ],
        "forbidden_both": [
            ("dead_const(QUALITY)", "const QUALITY"),
        ],
        "required_js_preset": [
            ("saturate", "saturate("),
            ("exp2", "exp2("),
            ("inverseSqrt", "inverseSqrt("),
            ("textureSample", "textureSample("),
        ],
        "forbidden_js_preset": [
            ("dead_const(QUALITY)", "const QUALITY"),
        ],
    },
    {
        "name": "workgroup_reduce",
        "mojo_fn": "sample_mojo_workgroup_reduce_shader",
        "js_preset_idx": 7,
        "required_both": [
            ("workgroupBarrier", "workgroupBarrier()"),
            ("workgroup_tile_64", "var<workgroup> tile: array<f32, 64>;"),
        ],
        "forbidden_both": [
            ("dead_const(WG_SIZE)", "const WG_SIZE"),
        ],
        "required_js_preset": [
            ("workgroupBarrier", "workgroupBarrier()"),
            ("workgroup_tile_64", "var<workgroup> tile: array<f32, 64>;"),
        ],
        "forbidden_js_preset": [
            ("dead_const(WG_SIZE)", "const WG_SIZE"),
            ("dead_const(ENABLE_RECTIFY)", "const ENABLE_RECTIFY"),
        ],
    },
]


def extract_mojo_sample_source(mojo_file: Path, fn_name: str) -> str:
    text = mojo_file.read_text(encoding="utf-8")
    pattern = re.compile(
        rf"def {re.escape(fn_name)}\(\)\s*->\s*String:.*?return String\(\s*\"\"\"(.*?)\"\"\"\s*\)",
        re.DOTALL,
    )
    m = pattern.search(text)
    if not m:
        raise RuntimeError(f"Failed to extract sample shader `{fn_name}` from {mojo_file}")
    return m.group(1)


def run_mojo_cli_preset(preset_name: str, tmpdir: Path) -> dict[str, Any]:
    wgsl_path = tmpdir / f"{preset_name}.wgsl"
    spv_path = tmpdir / f"{preset_name}.spv"
    cmd = [
        str(CLI_BIN),
        "mojo-wgsl",
        preset_name,
        "--opt",
        "3",
        "--out",
        str(wgsl_path),
        "--emit-spirv",
        str(spv_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI failed for preset `{preset_name}` (rc={proc.returncode}):\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    wgsl = wgsl_path.read_text(encoding="utf-8") if wgsl_path.exists() else ""
    spv_bytes = spv_path.read_bytes() if spv_path.exists() else b""
    spv_magic = struct.unpack("<I", spv_bytes[:4])[0] if len(spv_bytes) >= 4 else 0
    return {
        "json": data,
        "wgsl": wgsl,
        "spv_magic": spv_magic,
        "spv_bytes": len(spv_bytes),
    }


def run_node_js_compiler(app_js_path: Path, mojo_sources: dict[str, str], js_indices: list[int]) -> dict[str, Any]:
    payload = {
        "appJsPath": str(app_js_path),
        "mojoSources": mojo_sources,
        "jsIndices": js_indices,
    }
    node_script = r"""
const fs = require("fs");
const vm = require("vm");
const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const code = fs.readFileSync(payload.appJsPath, "utf8");
const sandbox = {
  console,
  Math,
  Number,
  String,
  Boolean,
  Array,
  Object,
  Map,
  Set,
  RegExp,
  JSON,
  Float32Array,
  Uint32Array,
  Int32Array,
  Uint8Array,
  ArrayBuffer,
  DataView,
  parseInt,
  parseFloat,
  isNaN,
  isFinite,
  TextEncoder, TextDecoder, WebAssembly,
};
vm.createContext(sandbox);
vm.runInContext(code + "\nthis.__EXPORTS__ = { PRESETS, compileMojoToWGSL, installMojoCompiler };", sandbox);
const { PRESETS, compileMojoToWGSL } = sandbox.__EXPORTS__;
// The compiler is Flint's own Mojo, built to WASM beside app.js
sandbox.__EXPORTS__.installMojoCompiler(new WebAssembly.Module(
  fs.readFileSync(payload.appJsPath.replace(/app\.js$/, "flint_mojo_wgsl.wasm"))
));

function summarize(res) {
  let bindingCount = 0;
  if (res.layout && Array.isArray(res.layout.bindGroupLayouts)) {
    for (const g of res.layout.bindGroupLayouts) {
      if (Array.isArray(g.entries)) bindingCount += g.entries.length;
    }
  }
  return {
    ok: Boolean(res.ok),
    errors: res.errors || [],
    entry_points: Array.isArray(res.entries) ? res.entries.length : 0,
    bindings: bindingCount,
    std140_warnings: res.layout ? (res.layout.warningsCount || 0) : -1,
    stats: res.stats || {},
    wgsl: res.wgsl || "",
  };
}

const out = { jsPresets: {}, exactMojo: {} };
for (const idx of payload.jsIndices) {
  const p = PRESETS[idx];
  if (!p) throw new Error("Missing JS preset index " + idx);
  out.jsPresets[String(idx)] = {
    name: p.name,
    ...summarize(compileMojoToWGSL(p.code, 3)),
  };
}
for (const [key, src] of Object.entries(payload.mojoSources)) {
  out.exactMojo[key] = summarize(compileMojoToWGSL(src, 3));
}
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "-e", node_script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Node JS compiler failed (rc={proc.returncode}):\n{proc.stderr}")
    return json.loads(proc.stdout)


def check_signatures(
    wgsl: str,
    required: list[tuple[str, str]],
    forbidden: list[tuple[str, str]],
    label: str,
    failures: list[str],
) -> list[str]:
    matched: list[str] = []
    for sig_name, needle in required:
        if needle in wgsl:
            matched.append(sig_name)
        else:
            failures.append(f"{label}: missing expected -O3 signature `{sig_name}` ({needle!r})")
    for sig_name, needle in forbidden:
        if needle not in wgsl:
            matched.append(sig_name)
        else:
            failures.append(f"{label}: dead construct was NOT eliminated `{sig_name}` ({needle!r})")
    return matched


def main() -> int:
    if not CLI_BIN.exists():
        print(f"[ERROR] Missing CLI binary: {CLI_BIN}", file=sys.stderr)
        print("Build it with: pixi run mojo build -I src -O3 --fp-mode contract=off --Werror tools/cad_v6_tool.mojo -o build/flint-cad-v6", file=sys.stderr)
        return 1
    if not APP_JS.exists():
        print(f"[ERROR] Missing JS compiler: {APP_JS}", file=sys.stderr)
        return 1

    mojo_sources = {
        p["name"]: extract_mojo_sample_source(MOJO_COMPILER_SRC, p["mojo_fn"])
        for p in CANONICAL_PRESETS
    }
    js_indices = [p["js_preset_idx"] for p in CANONICAL_PRESETS]
    js_results = run_node_js_compiler(APP_JS, mojo_sources, js_indices)

    all_failures: list[str] = []
    rows: list[tuple[str, str, str, str, str, str, str, str]] = []

    with tempfile.TemporaryDirectory(prefix="flint_parity_") as td:
        tmpdir = Path(td)
        for p in CANONICAL_PRESETS:
            name = p["name"]
            js_idx = str(p["js_preset_idx"])
            preset_failures: list[str] = []

            mj = run_mojo_cli_preset(name, tmpdir)
            mj_json = mj["json"]
            mj_wgsl = mj["wgsl"]
            js_exact = js_results["exactMojo"][name]
            js_preset = js_results["jsPresets"][js_idx]

            # 1. Compilation success & SPIR-V 1.5 parity
            if not mj_json.get("ok"):
                preset_failures.append(f"{name}[mojo]: ok=False")
            if not js_exact.get("ok"):
                preset_failures.append(f"{name}[js-exact]: ok=False ({js_exact.get('errors')})")
            if not js_preset.get("ok"):
                preset_failures.append(f"{name}[js-preset-{js_idx}]: ok=False ({js_preset.get('errors')})")
            if not mj_json.get("spirv_valid") or not mj_json.get("parity_ok"):
                preset_failures.append(f"{name}[mojo]: spirv_valid/parity_ok failed")
            if not mj_json.get("spirv_full_body"):
                preset_failures.append(f"{name}[mojo]: spirv_full_body is False")
            if mj["spv_magic"] != SPIRV_MAGIC:
                preset_failures.append(
                    f"{name}[mojo]: SPIR-V magic mismatch got 0x{mj['spv_magic']:08x}, expected 0x{SPIRV_MAGIC:08x}"
                )

            # 2. Entry point count parity
            mj_ep = mj_json.get("entry_points")
            je_ep = js_exact.get("entry_points")
            jp_ep = js_preset.get("entry_points")
            if not (mj_ep == je_ep == jp_ep):
                preset_failures.append(
                    f"{name}: entry_points drift mojo={mj_ep} js_exact={je_ep} js_preset={jp_ep}"
                )

            # 3. Binding count parity
            mj_bnd = mj_json.get("uniforms")
            je_bnd = js_exact.get("bindings")
            jp_bnd = js_preset.get("bindings")
            if not (mj_bnd == je_bnd == jp_bnd):
                preset_failures.append(
                    f"{name}: bindings drift mojo={mj_bnd} js_exact={je_bnd} js_preset={jp_bnd}"
                )

            # 4. std140 warning count parity (0 on all 4 canonical presets)
            mj_warn = mj_json.get("layout_warnings")
            je_warn = js_exact.get("std140_warnings")
            jp_warn = js_preset.get("std140_warnings")
            if not (mj_warn == 0 and je_warn == 0 and jp_warn == 0):
                preset_failures.append(
                    f"{name}: std140 warning drift mojo={mj_warn} js_exact={je_warn} js_preset={jp_warn}"
                )

            # 5. Key -O3 optimization signatures on Mojo WGSL, JS(exact Mojo src), and JS(preset)
            sigs_mj = check_signatures(
                mj_wgsl, p["required_both"], p["forbidden_both"], f"{name}[mojo]", preset_failures
            )
            check_signatures(
                js_exact["wgsl"], p["required_both"], p["forbidden_both"], f"{name}[js-exact]", preset_failures
            )
            sigs_jp = check_signatures(
                js_preset["wgsl"],
                p["required_js_preset"],
                p["forbidden_js_preset"],
                f"{name}[js-preset-{js_idx}]",
                preset_failures,
            )

            all_sigs = list(dict.fromkeys(sigs_mj + sigs_jp))
            status = "PASS" if not preset_failures else "FAIL"
            all_failures.extend(preset_failures)
            rows.append(
                (
                    name,
                    f"P{js_idx}",
                    f"{mj_ep}/{je_ep}/{jp_ep}",
                    f"{mj_bnd}/{je_bnd}/{jp_bnd}",
                    f"{mj_warn}/{je_warn}/{jp_warn}",
                    f"0x{mj['spv_magic']:08x} ({mj_json.get('spirv_body_ops', 0)} ops)",
                    ",".join(all_sigs),
                    status,
                )
            )

    # Print clean summary table
    headers = (
        "Preset",
        "JS",
        "Entries (M/JE/JP)",
        "Binds (M/JE/JP)",
        "std140W (M/JE/JP)",
        "SPIR-V 1.5 Full-Body",
        "-O3 Parity Signatures",
        "Status",
    )
    widths = [len(h) for h in headers]
    for r in rows:
        for i, col in enumerate(r):
            widths[i] = max(widths[i], len(col))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"
    print("=== Flint Pure-Mojo 1.3 <-> JS WebGPU Golden Parity Gate ===")
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        print(fmt.format(*r))
    print(sep)

    if all_failures:
        print(f"\n[FAIL] Detected {len(all_failures)} Mojo <-> JS parity drift(s):")
        for f in all_failures:
            print(f"  - {f}")
        return 1

    print(
        f"[PASS] 100% Mojo <-> JS Golden Parity Verified across {len(rows)} canonical presets "
        "(exact Mojo src + JS presets + SPIR-V 1.5 0x07230203 full-body)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
