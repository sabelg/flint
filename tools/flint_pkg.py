#!/usr/bin/env python3
"""Pure-Mojo Decentralized Package Registry, Lockfile & VSIX Packager (`tools/flint_pkg.py`).

100% stdlib-only Python 3.8+ (zero npm, zero Cargo, zero vcpkg, zero C/C++ wrapper deps).
Implements:
  - `flint pkg search`  — Search 6 seeded official pure-Mojo `flint-kits` or a local/JSON registry.
  - `flint pkg add`     — Install a kit (seeded official, `path:<dir>`, or `git+<url>[@ref]`) into
                          `.flint/packages/<name>/`, update `flint-pkg.toml` + SHA-256 `flint-lock.toml`,
                          and regenerate `.flint/packages/flint_kits_registry.mojo`.
  - `flint pkg remove`  — Remove an installed package and prune `flint-pkg.toml` + `flint-lock.toml`.
  - `flint pkg update`  — Re-resolve installed packages and refresh SHA-256 `flint-lock.toml` digests.
  - `flint pkg verify`  — Verify SHA-256 lockfile integrity, enforce `zero_c_deps = true` (zero
                          forbidden C/C++ wrappers or native blobs), and compile-verify kits under
                          `mojo build -I src -I .flint/packages -O1 --fp-mode contract=off --Werror`.
  - `package_vsix()`    — Zero-npm stdlib ZIP packager for `tools/ide_companion/` -> `.vsix`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as xml_escape

ROOT = Path(__file__).resolve().parent.parent
LOCKFILE_NAME = "flint-lock.toml"
MANIFEST_NAME = "flint-pkg.toml"

# Forbidden C/C++ wrapper libraries & FFI artifacts when `zero_c_deps = true`
FORBIDDEN_C_DEP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("SDL/GLFW/OpenGL", re.compile(r"\b(libSDL|SDL2|SDL3|glfw3?|libGL|glew|glad)\b", re.IGNORECASE)),
    ("C++ Physics (Box2D/Jolt/PhysX/Bullet)", re.compile(r"\b(box2d|joltphysics|physx|btBullet|libbullet)\b", re.IGNORECASE)),
    ("C++ Audio (FMOD/Wwise/miniaudio)", re.compile(r"\b(fmod|wwise|miniaudio|openal)\b", re.IGNORECASE)),
    ("C++ Mesh/Nav (Assimp/Recast/Detour)", re.compile(r"\b(libassimp|assimp|RecastDetour|libdetour)\b", re.IGNORECASE)),
    ("C++ UI/Net (ImGui/ENet/OpenSSL/libgit2)", re.compile(r"\b(cimgui|dear_imgui|libenet|libssl|libcrypto|libgit2)\b", re.IGNORECASE)),
    ("C++ Shader/Font (shaderc/freetype)", re.compile(r"\b(libshaderc|shaderc_compile|libfreetype|FT_Init_FreeType)\b", re.IGNORECASE)),
    ("External C FFI call", re.compile(r"\bexternal_call\s*\[", re.IGNORECASE)),
    ("Raw dlopen C wrapper", re.compile(r"\bOwnedDLHandle\s*\(\s*[\"'][^\"']*(sdl|glfw|fmod|physx|jolt|assimp|imgui|enet|ssl)", re.IGNORECASE)),
)

FORBIDDEN_NATIVE_EXTENSIONS = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".so", ".a", ".dylib", ".dll", ".lib"})
FORBIDDEN_BUILD_FILES = frozenset({"CMakeLists.txt", "Makefile", "Cargo.toml", "package.json", "vcpkg.json", "meson.build"})


# ---------------------------------------------------------------------------
# 6 Seeded Official Pure-Mojo `flint-kits` Manifests
# ---------------------------------------------------------------------------

OFFICIAL_FLINT_KITS: Dict[str, Dict[str, Any]] = {
    "kit-stylized-shaders": {
        "name": "kit-stylized-shaders",
        "version": "5.0.0",
        "license": "Apache-2.0",
        "flint_version": ">=5.0.0",
        "zero_c_deps": True,
        "targets": ["native", "webgpu", "studio"],
        "entry": "src/kit_stylized_shaders.mojo",
        "description": "Portable .flook lookdev presets, ShaderDsl v2 painterly/ink/halftone surfaces, and SPIR-V/WGSL parity helpers.",
        "tags": ["shaders", "lookdev", "flook", "stylized", "wgsl"],
        "exports_plugins": ["StylizedShadersKit"],
        "source": "official://flint-kits/kit-stylized-shaders@5.0.0",
        "mojo_source": '''"""Official Flint Kit: `kit-stylized-shaders` (100% Pure Mojo 1.3)."""
from flint.app.engine_app import EngineApp, EnginePlugin
from flint.core.math import Vec3
from flint.render.sketch_effects import (
    FlookLookdevProfile,
    STYLIZED_FX_CHROMATIC_SHADOW,
    STYLIZED_FX_CREASE_INK,
    STYLIZED_FX_OBJECT_ANCHORED_HATCH,
)


struct StylizedShadersKit(EnginePlugin, Copyable, Movable):
    """Compile-time `EnginePlugin` for `kit-stylized-shaders` (#036)."""
    var ink_strength: Float32

    def __init__(out self, ink_strength: Float32 = 0.45):
        self.ink_strength = ink_strength

    def build(self, mut app: EngineApp):
        _ = app
        _ = make_nordic_ink_flook(self.ink_strength)


def make_nordic_ink_flook(ink_strength: Float32 = 0.45) -> FlookLookdevProfile:
    var p = FlookLookdevProfile("kit_nordic_ink")
    p.config.flags = STYLIZED_FX_CREASE_INK | STYLIZED_FX_OBJECT_ANCHORED_HATCH | STYLIZED_FX_CHROMATIC_SHADOW
    p.config.ink_strength = ink_strength
    p.shadow_tint = Vec3(0.36, 0.48, 0.78)
    p.shadow_tint_strength = Float32(0.35)
    p.rim_tint = Vec3(1.0, 0.72, 0.38)
    return p^


def kit_verify_self() -> Bool:
    var p = make_nordic_ink_flook()
    var js = p.to_flook_json()
    return js.byte_length() > 64 and js.byte_length() < 4096
''',
    },
    "kit-vehicle-arcade": {
        "name": "kit-vehicle-arcade",
        "version": "5.0.0",
        "license": "Apache-2.0",
        "flint_version": ">=5.0.0",
        "zero_c_deps": True,
        "targets": ["native", "wasm", "studio"],
        "entry": "src/kit_vehicle_arcade.mojo",
        "description": "Arcade-sim Ackermann VehicleChassis tuning presets, drift assist, and biome surface grip curves.",
        "tags": ["vehicle", "physics", "drift", "arcade", "racing"],
        "exports_plugins": ["VehicleArcadeKit"],
        "source": "official://flint-kits/kit-vehicle-arcade@5.0.0",
        "mojo_source": '''"""Official Flint Kit: `kit-vehicle-arcade` (100% Pure Mojo 1.3)."""
from std.math import max, min
from flint.app.engine_app import EngineApp, EnginePlugin
from flint.core.math import Vec3


@fieldwise_init
struct ArcadeDriftConfig(Copyable, ImplicitlyCopyable, Movable):
    var max_steer_rad: Float32
    var handbrake_slip_mult: Float32
    var counter_steer_assist: Float32
    var mud_grip_mult: Float32

    @staticmethod
    def scout_buggy() -> Self:
        return Self(Float32(0.58), Float32(1.45), Float32(0.35), Float32(0.68))


struct VehicleArcadeKit(EnginePlugin, Copyable, Movable):
    """Compile-time `EnginePlugin` for `kit-vehicle-arcade` (#036)."""
    var cfg: ArcadeDriftConfig

    def __init__(out self):
        self.cfg = ArcadeDriftConfig.scout_buggy()

    def build(self, mut app: EngineApp):
        _ = app
        _ = compute_arcade_drift_yaw(Float32(0.5), Float32(8.0), False, self.cfg)


def compute_arcade_drift_yaw(steer_input: Float32, speed_mps: Float32, handbrake: Bool, cfg: ArcadeDriftConfig) -> Float32:
    var clamped = max(Float32(-1.0), min(Float32(1.0), steer_input))
    var slip = cfg.handbrake_slip_mult if handbrake else Float32(1.0)
    return clamped * cfg.max_steer_rad * slip * min(Float32(1.0), speed_mps / Float32(12.0))


def kit_verify_self() -> Bool:
    var cfg = ArcadeDriftConfig.scout_buggy()
    var yaw = compute_arcade_drift_yaw(Float32(0.8), Float32(10.0), True, cfg)
    return yaw > Float32(0.1)
''',
    },
    "kit-character-locomotion": {
        "name": "kit-character-locomotion",
        "version": "5.0.0",
        "license": "Apache-2.0",
        "flint_version": ">=5.0.0",
        "zero_c_deps": True,
        "targets": ["native", "studio"],
        "entry": "src/kit_character_locomotion.mojo",
        "description": "Coyote-time + jump-buffered character locomotion presets wired to ParkourSolver vaults, mantles, and wall-runs.",
        "tags": ["character", "parkour", "traversal", "locomotion"],
        "exports_plugins": ["CharacterLocomotionKit"],
        "source": "official://flint-kits/kit-character-locomotion@5.0.0",
        "mojo_source": '''"""Official Flint Kit: `kit-character-locomotion` (100% Pure Mojo 1.3)."""
from flint.app.engine_app import EngineApp, EnginePlugin
from flint.traversal.parkour import ParkourConfig, ParkourSolver


struct CharacterLocomotionKit(EnginePlugin, Copyable, Movable):
    """Compile-time `EnginePlugin` for `kit-character-locomotion` (#036)."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        _ = app
        _ = make_agile_parkour_solver()


def make_agile_parkour_solver() -> ParkourSolver:
    var cfg = ParkourConfig()
    cfg.min_vault_height = Float32(0.45)
    cfg.max_vault_height = Float32(1.40)
    cfg.max_ledge_height = Float32(2.75)
    cfg.vault_duration = Float32(0.36)
    return ParkourSolver(cfg)


def kit_verify_self() -> Bool:
    var s = make_agile_parkour_solver()
    return s.cfg.max_ledge_height > Float32(2.0) and not s.active
''',
    },
    "kit-voxel-blocks": {
        "name": "kit-voxel-blocks",
        "version": "5.0.0",
        "license": "Apache-2.0",
        "flint_version": ">=5.0.0",
        "zero_c_deps": True,
        "targets": ["native", "wasm", "studio"],
        "entry": "src/kit_voxel_blocks.mojo",
        "description": "Pure-Mojo SDF Dual-Contouring block builder & watertight Voronoi destructible masonry helpers.",
        "tags": ["voxel", "sdf", "destruction", "procedural", "blocks"],
        "exports_plugins": ["VoxelBlocksKit"],
        "source": "official://flint-kits/kit-voxel-blocks@5.0.0",
        "mojo_source": '''"""Official Flint Kit: `kit-voxel-blocks` (100% Pure Mojo 1.3)."""
from flint.app.engine_app import EngineApp, EnginePlugin
from flint.core.math import Vec3
from flint.procedural.sdf import SdfDcConfig, SdfGraph, contour_sdf


struct VoxelBlocksKit(EnginePlugin, Copyable, Movable):
    """Compile-time `EnginePlugin` for `kit-voxel-blocks` (#036)."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        _ = app


def build_sculpted_block_mesh(size: Float32 = 1.0) -> Int:
    var g = SdfGraph()
    var b = g.round_box(Vec3(size * Float32(0.5), size * Float32(0.5), size * Float32(0.5)), radius=Float32(0.08))
    var cut = g.sphere(size * Float32(0.28), Vec3(0.0, size * Float32(0.35), 0.0))
    g.set_root(g.smooth_subtract(b, cut, Float32(0.05)))
    var cfg = SdfDcConfig.default(Vec3(-size, -size, -size), Vec3(size, size, size), resolution=10)
    var mesh = contour_sdf(g, cfg)
    return mesh.vertex_count()


def kit_verify_self() -> Bool:
    return build_sculpted_block_mesh(Float32(1.0)) > 0
''',
    },
    "kit-cycles-packs": {
        "name": "kit-cycles-packs",
        "version": "5.0.0",
        "license": "Apache-2.0",
        "flint_version": ">=5.0.0",
        "zero_c_deps": True,
        "targets": ["native", "wasm", "studio"],
        "entry": "src/kit_cycles_packs.mojo",
        "description": "Zero-WAV Cycles live pattern packs, FOA coastal/forest BiomeWeatherState presets, and modal foley palettes.",
        "tags": ["audio", "cycles", "synth", "foa", "soundscape"],
        "exports_plugins": ["CyclesPacksKit"],
        "source": "official://flint-kits/kit-cycles-packs@5.0.0",
        "mojo_source": '''"""Official Flint Kit: `kit-cycles-packs` (100% Pure Mojo 1.3)."""
from flint.app.engine_app import EngineApp, EnginePlugin
from flint.audio.biome_soundscape import BiomeWeatherState
from flint.audio.foley import FOLEY_MAT_STONE
from flint.core.math import Vec3


struct CyclesPacksKit(EnginePlugin, Copyable, Movable):
    """Compile-time `EnginePlugin` for `kit-cycles-packs` (#036)."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        _ = app
        _ = make_fjord_storm_weather()


def make_fjord_storm_weather() -> BiomeWeatherState:
    var w = BiomeWeatherState()
    w.wind_speed_mps = Float32(14.0)
    w.wind_dir = Vec3(0.8, 0.0, 0.6).normalized()
    w.gustiness = Float32(0.65)
    w.rain_intensity = Float32(0.55)
    w.wetness = Float32(0.75)
    w.surface_material_id = FOLEY_MAT_STONE
    return w


def kit_verify_self() -> Bool:
    var w = make_fjord_storm_weather()
    return w.wind_speed_mps > Float32(10.0) and w.rain_intensity > Float32(0.5)
''',
    },
    "kit-mcp-director": {
        "name": "kit-mcp-director",
        "version": "5.0.0",
        "license": "Apache-2.0",
        "flint_version": ">=5.0.0",
        "zero_c_deps": True,
        "targets": ["native", "studio"],
        "entry": "src/kit_mcp_director.mojo",
        "description": "Closed-loop ACP Director stage templates, quality-gate budget presets, and .flint/memory/ checklists.",
        "tags": ["mcp", "acp", "director", "ai", "studio"],
        "exports_plugins": ["McpDirectorKit"],
        "source": "official://flint-kits/kit-mcp-director@5.0.0",
        "mojo_source": '''"""Official Flint Kit: `kit-mcp-director` (100% Pure Mojo 1.3)."""
from flint.app.engine_app import EngineApp, EnginePlugin


@fieldwise_init
struct DirectorStagePreset(Copyable, Movable):
    var stage_name: String
    var role: String
    var max_turns: Int
    var max_flip_error: Float32

    @staticmethod
    def vertical_slice_gate() -> Self:
        return Self("vertical_slice_verify", "critic", 6, Float32(0.08))


struct McpDirectorKit(EnginePlugin, Copyable, Movable):
    """Compile-time `EnginePlugin` for `kit-mcp-director` (#036)."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        _ = app
        _ = DirectorStagePreset.vertical_slice_gate()


def kit_verify_self() -> Bool:
    var p = DirectorStagePreset.vertical_slice_gate()
    return p.max_turns == 6 and p.max_flip_error < Float32(0.1)
''',
    },
}


# ---------------------------------------------------------------------------
# Minimal TOML Helpers & Deterministic SHA-256 Tree Digest
# ---------------------------------------------------------------------------

def _toml_quote(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _toml_list(items: Sequence[str]) -> str:
    return "[" + ", ".join(_toml_quote(str(x)) for x in items) + "]"


def compute_tree_sha256(directory: Path) -> str:
    """Computes a deterministic SHA-256 over all files in `directory` (excluding `.git`)."""
    h = hashlib.sha256()
    base = directory.resolve()
    files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in (".git", "__pycache__", ".pixi"))
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.is_file():
                files.append(p)
    files.sort(key=lambda p: p.relative_to(base).as_posix())
    for p in files:
        rel = p.relative_to(base).as_posix().encode("utf-8")
        data = p.read_bytes()
        h.update(rel)
        h.update(b"\x00")
        h.update(str(len(data)).encode("ascii"))
        h.update(b"\x00")
        h.update(data)
        h.update(b"\n")
    return h.hexdigest()


def parse_flint_pkg_toml(path: Path) -> Dict[str, Any]:
    """Parses `flint-pkg.toml` into structured package metadata and `[dependencies]`."""
    out: Dict[str, Any] = {
        "package": {},
        "dependencies": {},
        "exports": {},
    }
    if not path.is_file():
        return out
    cur = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = line[1:-1].strip()
            out.setdefault(cur, {})
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val_raw = v.strip()
        val: Any = val_raw
        if val_raw.lower() == "true":
            val = True
        elif val_raw.lower() == "false":
            val = False
        elif val_raw.startswith("[") and val_raw.endswith("]"):
            inner = val_raw[1:-1].strip()
            if not inner:
                val = []
            else:
                val = [tok.strip().strip('"').strip("'") for tok in inner.split(",") if tok.strip()]
        elif len(val_raw) >= 2 and val_raw[0] == val_raw[-1] and val_raw[0] in ('"', "'"):
            val = val_raw[1:-1]
        out.setdefault(cur, {})[key] = val
    return out


def write_flint_pkg_toml(path: Path, data: Dict[str, Any]) -> None:
    """Writes a clean canonical `flint-pkg.toml` manifest."""
    pkg = data.get("package", {})
    deps = data.get("dependencies", {})
    exports = data.get("exports", {})

    lines: List[str] = ["[package]"]
    ordered_pkg_keys = ("name", "version", "license", "flint_version", "zero_c_deps", "targets", "entry", "description")
    emitted = set()
    for k in ordered_pkg_keys:
        if k in pkg:
            emitted.add(k)
            v = pkg[k]
            if isinstance(v, bool):
                lines.append(f"{k} = {'true' if v else 'false'}")
            elif isinstance(v, list):
                lines.append(f"{k} = {_toml_list(v)}")
            else:
                lines.append(f"{k} = {_toml_quote(str(v))}")
    for k in sorted(pkg.keys()):
        if k not in emitted:
            v = pkg[k]
            if isinstance(v, bool):
                lines.append(f"{k} = {'true' if v else 'false'}")
            elif isinstance(v, list):
                lines.append(f"{k} = {_toml_list(v)}")
            else:
                lines.append(f"{k} = {_toml_quote(str(v))}")

    if exports:
        lines.append("")
        lines.append("[exports]")
        for k in sorted(exports.keys()):
            v = exports[k]
            if isinstance(v, list):
                lines.append(f"{k} = {_toml_list(v)}")
            else:
                lines.append(f"{k} = {_toml_quote(str(v))}")

    lines.append("")
    lines.append("[dependencies]")
    for k in sorted(deps.keys()):
        lines.append(f"{k} = {_toml_quote(str(deps[k]))}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_lockfile(path: Path) -> Dict[str, Any]:
    """Parses `flint-lock.toml` into `{"lock_version": 1, "packages": [...]}`."""
    result: Dict[str, Any] = {"lock_version": 1, "packages": []}
    if not path.is_file():
        return result
    cur_pkg: Optional[Dict[str, Any]] = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line == "[[package]]":
            if cur_pkg is not None:
                result["packages"].append(cur_pkg)
            cur_pkg = {}
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val_raw = v.strip()
        val: Any = val_raw
        if val_raw.lower() == "true":
            val = True
        elif val_raw.lower() == "false":
            val = False
        elif val_raw.isdigit():
            val = int(val_raw)
        elif val_raw.startswith("[") and val_raw.endswith("]"):
            inner = val_raw[1:-1].strip()
            val = [tok.strip().strip('"').strip("'") for tok in inner.split(",") if tok.strip()] if inner else []
        elif len(val_raw) >= 2 and val_raw[0] == val_raw[-1] and val_raw[0] in ('"', "'"):
            val = val_raw[1:-1]
        if cur_pkg is None:
            result[key] = val
        else:
            cur_pkg[key] = val
    if cur_pkg is not None:
        result["packages"].append(cur_pkg)
    return result


def write_lockfile(path: Path, packages: Sequence[Dict[str, Any]]) -> None:
    """Writes deterministic SHA-256 `flint-lock.toml` sorted by package name."""
    sorted_pkgs = sorted(packages, key=lambda p: str(p.get("name", "")))
    lines = [
        "# Generated by `flint pkg` — deterministic SHA-256 lockfile (do not hand-edit).",
        "lock_version = 1",
    ]
    for pkg in sorted_pkgs:
        lines.append("")
        lines.append("[[package]]")
        lines.append(f"name = {_toml_quote(str(pkg['name']))}")
        lines.append(f"version = {_toml_quote(str(pkg.get('version', '0.1.0')))}")
        lines.append(f"source = {_toml_quote(str(pkg.get('source', '')))}")
        lines.append(f"sha256 = {_toml_quote(str(pkg.get('sha256', '')))}")
        lines.append(f"zero_c_deps = {'true' if pkg.get('zero_c_deps', True) else 'false'}")
        lines.append(f"entry = {_toml_quote(str(pkg.get('entry', '')))}")
        lines.append(f"targets = {_toml_list(pkg.get('targets', ['native']))}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Zero-C-Dep Static Audit
# ---------------------------------------------------------------------------

def check_zero_c_deps(pkg_dir: Path) -> Dict[str, Any]:
    """Audits a package directory to guarantee 100% pure Mojo with zero C/C++ wrappers."""
    violations: List[str] = []
    manifest_path = pkg_dir / MANIFEST_NAME
    if manifest_path.is_file():
        m = parse_flint_pkg_toml(manifest_path)
        if m.get("package", {}).get("zero_c_deps") is False:
            violations.append("flint-pkg.toml explicitly sets zero_c_deps = false")

    for dirpath, dirnames, filenames in os.walk(pkg_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in (".git", "__pycache__"))
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            rel = p.relative_to(pkg_dir).as_posix()
            if fn in FORBIDDEN_BUILD_FILES:
                violations.append(f"Forbidden native/external build file: {rel}")
            if p.suffix.lower() in FORBIDDEN_NATIVE_EXTENSIONS:
                violations.append(f"Forbidden C/C++/native wrapper artifact: {rel}")
            if p.suffix.lower() == ".mojo":
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for label, rx in FORBIDDEN_C_DEP_PATTERNS:
                    if rx.search(txt):
                        violations.append(f"{rel}: forbidden {label} reference")
    return {
        "ok": len(violations) == 0,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Registry Loading, Search, Materialization & Lockfile Operations
# ---------------------------------------------------------------------------

def load_registry_index(registry_path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Loads the 6 official seeded pure-Mojo `flint-kits` merged with any decentralized JSON index."""
    index: Dict[str, Dict[str, Any]] = {}
    for k, v in OFFICIAL_FLINT_KITS.items():
        index[k] = dict(v)

    extra_path = registry_path
    if extra_path is None and os.environ.get("FLINT_PKG_REGISTRY"):
        extra_path = Path(os.environ["FLINT_PKG_REGISTRY"])
    if extra_path is not None and extra_path.is_file():
        raw = json.loads(extra_path.read_text(encoding="utf-8"))
        entries = raw.get("packages", raw) if isinstance(raw, dict) else raw
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and entry.get("name"):
                    index[str(entry["name"])] = dict(entry)
        elif isinstance(entries, dict):
            for name, entry in entries.items():
                if isinstance(entry, dict):
                    e = dict(entry)
                    e.setdefault("name", str(name))
                    index[str(name)] = e
    return index


def search_packages(query: str = "", registry_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Searches official seeded `flint-kits` and any decentralized registry index."""
    q = query.strip().lower()
    idx = load_registry_index(registry_path)
    matches: List[Dict[str, Any]] = []
    for name in sorted(idx.keys()):
        item = idx[name]
        hay = " ".join(
            [
                str(item.get("name", "")),
                str(item.get("description", "")),
                " ".join(str(t) for t in item.get("tags", [])),
            ]
        ).lower()
        if not q or q in hay:
            matches.append(
                {
                    "name": item["name"],
                    "version": item.get("version", "5.0.0"),
                    "license": item.get("license", "Apache-2.0"),
                    "zero_c_deps": bool(item.get("zero_c_deps", True)),
                    "targets": list(item.get("targets", ["native"])),
                    "description": item.get("description", ""),
                    "source": item.get("source", ""),
                }
            )
    return matches


def _materialize_official_kit(kit: Dict[str, Any], dest_dir: Path) -> None:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    entry_rel = str(kit.get("entry", f"src/{kit['name'].replace('-', '_')}.mojo"))
    entry_path = dest_dir / entry_rel
    entry_path.parent.mkdir(parents=True, exist_ok=True)
    entry_path.write_text(str(kit["mojo_source"]), encoding="utf-8")

    write_flint_pkg_toml(
        dest_dir / MANIFEST_NAME,
        {
            "package": {
                "name": kit["name"],
                "version": kit.get("version", "5.0.0"),
                "license": kit.get("license", "Apache-2.0"),
                "flint_version": kit.get("flint_version", ">=5.0.0"),
                "zero_c_deps": True,
                "targets": kit.get("targets", ["native"]),
                "entry": entry_rel,
                "description": kit.get("description", ""),
            },
            "exports": {
                "plugins": kit.get("exports_plugins", []),
            },
            "dependencies": {},
        },
    )


def _parse_semver(ver: str) -> Tuple[int, int, int]:
    """Parses `MAJOR.MINOR.PATCH` (tolerating leading `v` or prerelease suffix) into a 3-tuple."""
    raw = ver.strip().lstrip("vV")
    raw = raw.split("-", 1)[0].split("+", 1)[0]
    parts = [p for p in raw.split(".") if p.isdigit()]
    major = int(parts[0]) if len(parts) > 0 else 0
    minor = int(parts[1]) if len(parts) > 1 else 0
    patch = int(parts[2]) if len(parts) > 2 else 0
    return (major, minor, patch)


def semver_satisfies(version: str, constraint: str) -> bool:
    """Checks whether `version` satisfies a semver constraint (`*`, `>=`, `^`, `~`, `==`, or exact)."""
    c = constraint.strip()
    if not c or c == "*" or c.startswith("path:") or c.startswith("git+"):
        return True
    v = _parse_semver(version)
    for clause in c.split(","):
        cl = clause.strip()
        if not cl or cl == "*":
            continue
        if cl.startswith(">="):
            if v < _parse_semver(cl[2:]):
                return False
        elif cl.startswith("<="):
            if v > _parse_semver(cl[2:]):
                return False
        elif cl.startswith(">"):
            if v <= _parse_semver(cl[1:]):
                return False
        elif cl.startswith("<"):
            if v >= _parse_semver(cl[1:]):
                return False
        elif cl.startswith("=="):
            if v != _parse_semver(cl[2:]):
                return False
        elif cl.startswith("^"):
            base = _parse_semver(cl[1:])
            upper = (base[0] + 1, 0, 0) if base[0] > 0 else (0, base[1] + 1, 0)
            if not (base <= v < upper):
                return False
        elif cl.startswith("~"):
            base = _parse_semver(cl[1:])
            upper = (base[0], base[1] + 1, 0)
            if not (base <= v < upper):
                return False
        else:
            if v < _parse_semver(cl):
                return False
    return True


def _collect_installed_kit_plugins(project_dir: Path, locked_pkgs: Sequence[Dict[str, Any]]) -> List[str]:
    """Collects unique exported plugin identifiers across all installed kits in deterministic order."""
    plugins: List[str] = []
    seen: set = set()
    pkgs_dir = project_dir / ".flint" / "packages"
    for p in sorted(locked_pkgs, key=lambda x: str(x.get("name", ""))):
        pname = str(p.get("name", ""))
        if not pname:
            continue
        pdir = pkgs_dir / pname
        exported: List[str] = []
        mpath = pdir / MANIFEST_NAME
        if mpath.is_file():
            meta = parse_flint_pkg_toml(mpath)
            raw_pl = meta.get("exports", {}).get("plugins", [])
            if isinstance(raw_pl, list):
                exported = [str(x).strip() for x in raw_pl if str(x).strip()]
            elif isinstance(raw_pl, str) and raw_pl.strip():
                exported = [raw_pl.strip()]
        if not exported and pname in OFFICIAL_FLINT_KITS:
            exported = [str(x) for x in OFFICIAL_FLINT_KITS[pname].get("exports_plugins", [])]
        if not exported:
            exported = [pname]
        for pl in exported:
            if pl not in seen:
                seen.add(pl)
                plugins.append(pl)
    return plugins


def _sanitize_mojo_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = "_" + cleaned
    return cleaned


_VALID_MOJO_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def collect_kit_include_paths(project_dir: Path) -> List[Path]:
    """Returns `.flint/packages` plus per-kit module include directories
    (`.flint/packages/<kit>/src`, or `.flint/packages/<kit>` when root `.mojo` files exist)
    in deterministic sorted order so multi-file kits resolve cleanly without flattening (#036)."""
    proj = project_dir.resolve()
    pkgs_dir = proj / ".flint" / "packages"
    out: List[Path] = []
    seen: set = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp.is_dir() and rp not in seen:
            seen.add(rp)
            out.append(rp)

    if not pkgs_dir.is_dir():
        return out
    _add(pkgs_dir)
    for child in sorted(pkgs_dir.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child.name == "__pycache__":
            continue
        src_dir = child / "src"
        if src_dir.is_dir():
            _add(src_dir)
        elif any(f.is_file() and f.name != "__init__.mojo" for f in child.glob("*.mojo")):
            _add(child)
    return out


def _resolve_kit_module_spec(pkgs_dir: Path, pdir: Path, entry_file: Path) -> Tuple[Optional[Path], str]:
    """Computes `(include_root, dotted_module_import)` for a kit entry `.mojo` file without flattening (#036)."""
    ep = entry_file.resolve()
    src_dir = (pdir / "src").resolve()
    pdir_r = pdir.resolve()
    pkgs_r = pkgs_dir.resolve()

    inc_root: Optional[Path] = None
    rel_parts: List[str] = []
    try:
        rel = ep.relative_to(src_dir)
        inc_root = src_dir
        rel_parts = list(rel.parent.parts) if rel.name == "__init__.mojo" else list(rel.with_suffix("").parts)
    except ValueError:
        try:
            rel = ep.relative_to(pdir_r)
            if rel.name == "__init__.mojo" and len(rel.parts) == 1:
                inc_root = pkgs_r
                rel_parts = [pdir_r.name]
            else:
                inc_root = pdir_r
                rel_parts = list(rel.parent.parts) if rel.name == "__init__.mojo" else list(rel.with_suffix("").parts)
        except ValueError:
            return (None, "")

    if not rel_parts or not all(_VALID_MOJO_IDENT_RE.match(seg) for seg in rel_parts):
        return (None, "")
    return (inc_root, ".".join(rel_parts))


def _discover_compiled_kit_plugins(
    project_dir: Path, locked_pkgs: Sequence[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Inspects installed kits under `.flint/packages/` and discovers real `EnginePlugin` structs
    with per-kit `-I .flint/packages/<kit>/src` module imports (preserving multi-file kits, #036)."""
    pkgs_dir = project_dir / ".flint" / "packages"
    discovered: List[Dict[str, Any]] = []
    seen_plugins: set = set()
    plugin_struct_re = re.compile(r"^\s*struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\bEnginePlugin\b[^)]*\)\s*:", re.MULTILINE)

    for p in sorted(locked_pkgs, key=lambda x: str(x.get("name", ""))):
        pname = str(p.get("name", ""))
        if not pname:
            continue
        pdir = pkgs_dir / pname
        entry_rel = str(p.get("entry", ""))
        exported: List[str] = []
        mpath = pdir / MANIFEST_NAME
        if mpath.is_file():
            meta = parse_flint_pkg_toml(mpath)
            if not entry_rel:
                entry_rel = str(meta.get("package", {}).get("entry", ""))
            raw_pl = meta.get("exports", {}).get("plugins", [])
            if isinstance(raw_pl, list):
                exported = [str(x).strip() for x in raw_pl if str(x).strip()]
            elif isinstance(raw_pl, str) and raw_pl.strip():
                exported = [raw_pl.strip()]
        if not exported and pname in OFFICIAL_FLINT_KITS:
            exported = [str(x) for x in OFFICIAL_FLINT_KITS[pname].get("exports_plugins", [])]

        entry_file: Optional[Path] = None
        if entry_rel and (pdir / entry_rel).is_file():
            entry_file = pdir / entry_rel
        elif (pdir / "__init__.mojo").is_file():
            entry_file = pdir / "__init__.mojo"
        elif (pdir / "src").is_dir():
            cands = sorted((pdir / "src").glob("*.mojo"))
            if not cands:
                cands = sorted((pdir / "src").rglob("plugin.mojo"))
            if cands:
                entry_file = cands[0]

        found_structs: List[str] = []
        if entry_file is not None and entry_file.is_file():
            src_txt = entry_file.read_text(encoding="utf-8", errors="replace")
            found_structs = plugin_struct_re.findall(src_txt)

        if not exported:
            exported = list(found_structs) if found_structs else [pname]

        mod_import = ""
        inc_root: Optional[Path] = None
        if entry_file is not None and found_structs:
            inc_root, mod_import = _resolve_kit_module_spec(pkgs_dir, pdir, entry_file)

        for pl in exported:
            short_sym = pl.rsplit(".", 1)[-1]
            if pl in seen_plugins:
                continue
            seen_plugins.add(pl)
            is_compiled = bool(mod_import and short_sym in found_structs)
            discovered.append(
                {
                    "kit": pname,
                    "plugin_name": pl,
                    "struct_name": short_sym if is_compiled else "",
                    "module_import": mod_import if is_compiled else "",
                    "include_dir": str(inc_root) if (is_compiled and inc_root is not None) else "",
                    "compiled": is_compiled,
                }
            )
    return discovered


def _regenerate_kits_registry_mojo(project_dir: Path, locked_pkgs: Sequence[Dict[str, Any]]) -> Path:
    """Generates compile-time `.flint/packages/flint_kits_registry.mojo` using per-kit
    `-I .flint/packages/<kit>/src` module imports (zero single-file flattening, #036)."""
    pkgs_dir = project_dir / ".flint" / "packages"
    reg_path = pkgs_dir / "flint_kits_registry.mojo"
    pkgs_dir.mkdir(parents=True, exist_ok=True)
    # Remove any legacy single-file flattened `_flint_kit_*.mojo` artifacts.
    names = sorted(str(p["name"]) for p in locked_pkgs)
    for old_alias in pkgs_dir.glob("_flint_kit_*.mojo"):
        old_alias.unlink(missing_ok=True)

    discovered = _discover_compiled_kit_plugins(project_dir, locked_pkgs)
    plugins = [d["plugin_name"] for d in discovered]
    compiled_entries = [d for d in discovered if d["compiled"]]

    lines = [
        '"""Auto-generated by `flint pkg` — compile-time pure-Mojo Flint Kits `EnginePlugin` registry (#036)."""',
        "from std.collections import List",
        "from flint.app.engine_app import EngineApp",
    ]
    if compiled_entries:
        lines.append("from flint.app.game_runtime import InstalledKitPluginsResource, register_kit_plugin")
    else:
        lines.append("from flint.app.game_runtime import InstalledKitPluginsResource")
    seen_imports: set = set()
    for d in compiled_entries:
        imp_key = (d["module_import"], d["struct_name"])
        if imp_key not in seen_imports:
            seen_imports.add(imp_key)
            lines.append(f"from {d['module_import']} import {d['struct_name']}")

    lines.extend(
        [
            "",
            f"comptime INSTALLED_FLINT_KIT_COUNT: Int = {len(names)}",
            f"comptime INSTALLED_FLINT_KIT_PLUGIN_COUNT: Int = {len(plugins)}",
            f"comptime COMPILED_FLINT_KIT_PLUGIN_COUNT: Int = {len(compiled_entries)}",
            "",
            "def installed_flint_kit_names() -> List[String]:",
            "    var out = List[String]()",
        ]
    )
    for n in names:
        lines.append(f'    out.append(String("{n}"))')
    lines.append("    return out^")
    lines.append("")
    lines.append("def installed_flint_kit_plugin_names() -> List[String]:")
    lines.append("    var out = List[String]()")
    for pl in plugins:
        lines.append(f'    out.append(String("{pl}"))')
    lines.append("    return out^")
    lines.append("")
    lines.append("def installed_flint_kit_plugin_count() -> Int:")
    lines.append("    return INSTALLED_FLINT_KIT_PLUGIN_COUNT")
    lines.append("")
    lines.append("def register_installed_kit_plugins(mut app: EngineApp) -> Int:")
    lines.append('    """Installs all compiled Flint Kit `EnginePlugin`s onto `app` at compile time (#036)."""')
    lines.append("    var added = 0")
    lines.append("    if not app.resources.has[InstalledKitPluginsResource]():")
    lines.append("        app.insert_resource[InstalledKitPluginsResource](InstalledKitPluginsResource())")
    for d in compiled_entries:
        lines.append(
            f'    if register_kit_plugin(app, "{d["kit"]}", "{d["plugin_name"]}", {d["struct_name"]}()):'
        )
        lines.append("        added += 1")
    meta_only = [d for d in discovered if not d["compiled"]]
    if meta_only or not compiled_entries:
        lines.append("    var res_opt = app.resources.get_ptr_mut[InstalledKitPluginsResource]()")
        lines.append("    if res_opt:")
        lines.append("        ref reg = res_opt.value()[unsafe_offset=0]")
        lines.append("        reg.registry_loaded = True")
        lines.append("        reg.compile_time_registered = True")
        for n in names:
            lines.append(f'        _ = reg.add_kit("{n}")')
        for d in meta_only:
            lines.append(f'        if reg.add_plugin("{d["plugin_name"]}"):')
            lines.append("            added += 1")
    lines.append("    return added")
    lines.append("")
    lines.append("def register_installed_kit_plugins(mut registered: List[String]) -> Int:")
    lines.append('    """Appends all installed Flint Kit plugin identifiers into `registered` (deduplicated)."""')
    lines.append("    var added = 0")
    lines.append("    var names = installed_flint_kit_plugin_names()")
    lines.append("    for i in range(len(names)):")
    lines.append("        var exists = False")
    lines.append("        for j in range(len(registered)):")
    lines.append("            if registered[j] == names[i]:")
    lines.append("                exists = True")
    lines.append("                break")
    lines.append("        if not exists:")
    lines.append("            registered.append(names[i])")
    lines.append("            added += 1")
    lines.append("    return added")
    reg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return reg_path


def register_installed_kit_plugins(project_dir: Path) -> Dict[str, Any]:
    """Discovers all installed Flint Kits in `project_dir`, emits `.flint/packages/flint_kits_registry.mojo`
    with `register_installed_kit_plugins(...)`, and returns the registered plugin metadata."""
    proj = project_dir.resolve()
    lock = parse_lockfile(proj / LOCKFILE_NAME)
    locked_pkgs = list(lock.get("packages", []))
    plugins = _collect_installed_kit_plugins(proj, locked_pkgs)
    reg_mojo = _regenerate_kits_registry_mojo(proj, locked_pkgs)
    return {
        "ok": True,
        "kits": sorted(str(p.get("name", "")) for p in locked_pkgs if p.get("name")),
        "plugins": plugins,
        "plugin_count": len(plugins),
        "registry_mojo": str(reg_mojo),
        "include_paths": [str(p) for p in collect_kit_include_paths(proj)],
    }


def ensure_plugin_kit_scaffold(project_dir: Path) -> Dict[str, Any]:
    """Ensures a scaffolded `plugin-kit` project emits `entry`, `[exports]`, defaultable
    `EnginePlugin.__init__`, and `kit_verify_self()` cleanly in `flint-pkg.toml` and `plugin.mojo` (#036)."""
    proj = project_dir.resolve()
    manifest_path = proj / MANIFEST_NAME
    if not manifest_path.is_file():
        return {"ok": False, "updated": False, "error": f"Missing {MANIFEST_NAME} in {proj}"}

    meta = parse_flint_pkg_toml(manifest_path)
    pkg_sec = meta.setdefault("package", {})
    exp_sec = meta.setdefault("exports", {})

    entry_rel = str(pkg_sec.get("entry", "")).strip()
    plugin_file: Optional[Path] = (proj / entry_rel) if entry_rel and (proj / entry_rel).is_file() else None
    if plugin_file is None and (proj / "src").is_dir():
        cands = sorted((proj / "src").rglob("plugin.mojo"))
        if cands:
            plugin_file = cands[0]
            entry_rel = plugin_file.relative_to(proj).as_posix()

    updated = False
    plugin_structs: List[str] = []
    if plugin_file is not None and plugin_file.is_file():
        txt = plugin_file.read_text(encoding="utf-8")
        plugin_re = re.compile(
            r"^\s*struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\bEnginePlugin\b[^)]*\)\s*:", re.MULTILINE
        )
        plugin_structs = plugin_re.findall(txt)
        new_txt = txt
        # Replace `@fieldwise_init` single-field `KitPlugin` with defaultable `__init__(out self, enabled: Bool = True)`
        # so both `KitPlugin(True)` and zero-arg `KitPlugin()` in `flint_kits_registry.mojo` compile cleanly.
        if (
            "@fieldwise_init\nstruct KitPlugin(Copyable, Movable, EnginePlugin):\n    var enabled: Bool\n" in new_txt
            and "def __init__(" not in new_txt
        ):
            new_txt = new_txt.replace(
                "@fieldwise_init\nstruct KitPlugin(Copyable, Movable, EnginePlugin):\n    var enabled: Bool\n",
                "struct KitPlugin(Copyable, Movable, EnginePlugin):\n"
                "    var enabled: Bool\n\n"
                "    def __init__(out self, enabled: Bool = True):\n"
                "        self.enabled = enabled\n",
                1,
            )
        if "def kit_verify_self(" not in new_txt:
            primary = plugin_structs[0] if plugin_structs else "KitPlugin"
            if primary == "KitPlugin":
                verify_fn = (
                    "\n\ndef kit_verify_self() -> Bool:\n"
                    "    var p = KitPlugin(True)\n"
                    "    return p.enabled and p.name().byte_length() > 0\n"
                )
            else:
                verify_fn = (
                    "\n\ndef kit_verify_self() -> Bool:\n"
                    f"    _ = {primary}()\n"
                    "    return True\n"
                )
            new_txt = new_txt.rstrip() + verify_fn
        if new_txt != txt:
            plugin_file.write_text(new_txt, encoding="utf-8")
            updated = True

    if entry_rel and pkg_sec.get("entry") != entry_rel:
        pkg_sec["entry"] = entry_rel
        updated = True
    existing_plugins = exp_sec.get("plugins", [])
    if not existing_plugins and plugin_structs:
        exp_sec["plugins"] = list(plugin_structs)
        updated = True
    if updated:
        write_flint_pkg_toml(manifest_path, meta)

    return {
        "ok": True,
        "updated": updated,
        "entry": str(pkg_sec.get("entry", "")),
        "exports_plugins": list(exp_sec.get("plugins", [])),
        "manifest": str(manifest_path),
        "plugin_file": str(plugin_file) if plugin_file is not None else "",
    }


def _ensure_project_manifest(project_dir: Path) -> Dict[str, Any]:
    mpath = project_dir / MANIFEST_NAME
    if mpath.is_file():
        return parse_flint_pkg_toml(mpath)
    data = {
        "package": {
            "name": project_dir.resolve().name,
            "version": "0.1.0",
            "license": "Apache-2.0",
            "flint_version": ">=5.0.0",
            "zero_c_deps": True,
        },
        "dependencies": {},
    }
    write_flint_pkg_toml(mpath, data)
    return data


def _install_from_spec(
    project_dir: Path,
    spec: str,
    *,
    registry_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Resolves and installs one package from official kits, `path:<dir>`, or `git+<url>[@ref]`."""
    pkgs_dir = project_dir / ".flint" / "packages"
    pkgs_dir.mkdir(parents=True, exist_ok=True)
    idx = load_registry_index(registry_path)

    # 1. Local path spec (`path:/abs/or/rel` or existing directory)
    local_dir: Optional[Path] = None
    if spec.startswith("path:"):
        local_dir = Path(spec[len("path:"):]).expanduser()
        if not local_dir.is_absolute():
            local_dir = (project_dir / local_dir).resolve()
    elif Path(spec).expanduser().is_dir():
        local_dir = Path(spec).expanduser().resolve()

    if local_dir is not None:
        if not local_dir.is_dir():
            raise FileNotFoundError(f"Local package directory not found: {local_dir}")
        meta = parse_flint_pkg_toml(local_dir / MANIFEST_NAME)
        pkg_sec = meta.get("package", {})
        name = str(pkg_sec.get("name") or local_dir.name)
        version = str(pkg_sec.get("version") or "0.1.0")
        entry = str(pkg_sec.get("entry") or "")
        targets = pkg_sec.get("targets", ["native"])
        if not isinstance(targets, list):
            targets = [str(targets)]
        dest = pkgs_dir / name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(local_dir, dest, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pixi", "build"))
        audit = check_zero_c_deps(dest)
        if not audit["ok"]:
            shutil.rmtree(dest, ignore_errors=True)
            raise ValueError(f"Package '{name}' failed zero_c_deps check: {'; '.join(audit['violations'])}")
        sha = compute_tree_sha256(dest)
        return {
            "name": name,
            "version": version,
            "source": f"path:{local_dir}",
            "sha256": sha,
            "zero_c_deps": True,
            "entry": entry,
            "targets": targets,
            "install_dir": str(dest),
            "dependencies": dict(meta.get("dependencies", {})),
            "manifest_dir": str(local_dir),
        }

    # 2. Git URL spec (`git+https://...[@tag]`, `git+file://...[@ref]`)
    if spec.startswith("git+"):
        url_body = spec[len("git+"):]
        ref = ""
        if "@" in url_body and not url_body.endswith("@"):
            url_part, ref_part = url_body.rsplit("@", 1)
            if "://" in url_part or url_part.startswith("/"):
                url_body, ref = url_part, ref_part
        with tempfile.TemporaryDirectory(prefix="flint-pkg-git-") as tmp:
            clone_dir = Path(tmp) / "repo"
            cmd = ["git", "clone", "--depth", "1"]
            if ref:
                cmd.extend(["--branch", ref])
            cmd.extend([url_body, str(clone_dir)])
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"git clone failed for '{spec}': {res.stderr.strip()}")
            meta = parse_flint_pkg_toml(clone_dir / MANIFEST_NAME)
            pkg_sec = meta.get("package", {})
            name = str(pkg_sec.get("name") or Path(url_body.rstrip("/")).stem)
            version = str(pkg_sec.get("version") or (ref or "0.1.0"))
            entry = str(pkg_sec.get("entry") or "")
            targets = pkg_sec.get("targets", ["native"])
            if not isinstance(targets, list):
                targets = [str(targets)]
            dest = pkgs_dir / name
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(clone_dir, dest, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            audit = check_zero_c_deps(dest)
            if not audit["ok"]:
                shutil.rmtree(dest, ignore_errors=True)
                raise ValueError(f"Package '{name}' failed zero_c_deps check: {'; '.join(audit['violations'])}")
            sha = compute_tree_sha256(dest)
            return {
                "name": name,
                "version": version,
                "source": spec,
                "sha256": sha,
                "zero_c_deps": True,
                "entry": entry,
                "targets": targets,
                "install_dir": str(dest),
                "dependencies": dict(meta.get("dependencies", {})),
                "manifest_dir": str(dest),
            }

    # 3. Official seeded `flint-kits` or decentralized registry entry
    pkg_name = spec.split("@", 1)[0].strip()
    if pkg_name not in idx:
        available = ", ".join(sorted(idx.keys()))
        raise KeyError(f"Unknown Flint package '{spec}'. Available official kits: {available}")
    kit = idx[pkg_name]
    dest = pkgs_dir / pkg_name
    if "mojo_source" in kit:
        _materialize_official_kit(kit, dest)
    elif kit.get("path"):
        return _install_from_spec(project_dir, f"path:{kit['path']}", registry_path=registry_path)
    elif kit.get("git"):
        return _install_from_spec(project_dir, f"git+{kit['git']}", registry_path=registry_path)
    else:
        raise ValueError(f"Registry entry '{pkg_name}' lacks 'mojo_source', 'path', or 'git'.")

    audit = check_zero_c_deps(dest)
    if not audit["ok"]:
        shutil.rmtree(dest, ignore_errors=True)
        raise ValueError(f"Kit '{pkg_name}' failed zero_c_deps check: {'; '.join(audit['violations'])}")
    sha = compute_tree_sha256(dest)
    return {
        "name": pkg_name,
        "version": str(kit.get("version", "5.0.0")),
        "source": str(kit.get("source", f"official://flint-kits/{pkg_name}@{kit.get('version', '5.0.0')}")),
        "sha256": sha,
        "zero_c_deps": True,
        "entry": str(kit.get("entry", "")),
        "targets": list(kit.get("targets", ["native"])),
        "install_dir": str(dest),
        "dependencies": dict(kit.get("dependencies", {})),
        "manifest_dir": str(dest),
    }


def _install_with_transitive_deps(
    project_dir: Path,
    spec: str,
    *,
    registry_path: Optional[Path] = None,
    visiting: Optional[set] = None,
    resolved: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Installs `spec` and recursively resolves & installs its transitive `[dependencies]` with semver & cycle checks."""
    if visiting is None:
        visiting = set()
    if resolved is None:
        resolved = {}

    root_rec = _install_from_spec(project_dir, spec, registry_path=registry_path)
    root_name = str(root_rec["name"])
    if root_name in visiting:
        raise ValueError(f"Cyclic package dependency detected involving '{root_name}'")
    visiting.add(root_name)
    resolved[root_name] = root_rec

    dep_map = root_rec.get("dependencies") or {}
    base_dir = Path(root_rec.get("manifest_dir") or project_dir)
    for dep_name, dep_val in dep_map.items():
        constraint = str(dep_val).strip()
        if constraint.startswith("path:"):
            raw_rel = Path(constraint[len("path:"):]).expanduser()
            dep_path = raw_rel if raw_rel.is_absolute() else (base_dir / raw_rel).resolve()
            dep_spec = f"path:{dep_path}"
        elif constraint.startswith("git+"):
            dep_spec = constraint
        else:
            dep_spec = str(dep_name)

        if dep_name in resolved:
            existing_ver = str(resolved[dep_name].get("version", "0.0.0"))
            if not semver_satisfies(existing_ver, constraint):
                raise ValueError(
                    f"Dependency version conflict for '{dep_name}': installed {existing_ver} does not satisfy '{constraint}' required by '{root_name}'"
                )
            continue

        dep_rec, _ = _install_with_transitive_deps(
            project_dir,
            dep_spec,
            registry_path=registry_path,
            visiting=visiting,
            resolved=resolved,
        )
        if not semver_satisfies(str(dep_rec.get("version", "0.0.0")), constraint):
            raise ValueError(
                f"Dependency '{dep_name}' resolved to {dep_rec.get('version')}, which does not satisfy '{constraint}' required by '{root_name}'"
            )

    visiting.discard(root_name)
    return root_rec, list(resolved.values())


def pkg_add(
    project_dir: Path,
    spec: str,
    *,
    registry_path: Optional[Path] = None,
) -> Dict[str, Any]:
    proj = project_dir.resolve()
    manifest = _ensure_project_manifest(proj)
    installed, all_installed = _install_with_transitive_deps(proj, spec, registry_path=registry_path)

    manifest.setdefault("dependencies", {})[installed["name"]] = (
        installed["source"] if (spec.startswith("path:") or spec.startswith("git+")) else installed["version"]
    )
    write_flint_pkg_toml(proj / MANIFEST_NAME, manifest)

    lock_path = proj / LOCKFILE_NAME
    lock = parse_lockfile(lock_path)
    installed_names = {str(item["name"]) for item in all_installed}
    pkgs = [p for p in lock.get("packages", []) if p.get("name") not in installed_names]
    for item in all_installed:
        pkgs.append(
            {
                "name": item["name"],
                "version": item["version"],
                "source": item["source"],
                "sha256": item["sha256"],
                "zero_c_deps": True,
                "entry": item["entry"],
                "targets": item["targets"],
            }
        )
    write_lockfile(lock_path, pkgs)
    reg_mojo = _regenerate_kits_registry_mojo(proj, pkgs)
    return {
        "ok": True,
        "action": "add",
        "package": installed,
        "transitive_dependencies": [p["name"] for p in all_installed if p["name"] != installed["name"]],
        "lockfile": str(lock_path),
        "registry_mojo": str(reg_mojo),
    }


def pkg_remove(project_dir: Path, name: str) -> Dict[str, Any]:
    proj = project_dir.resolve()
    dest = proj / ".flint" / "packages" / name
    removed_dir = False
    if dest.exists():
        shutil.rmtree(dest)
        removed_dir = True

    mpath = proj / MANIFEST_NAME
    if mpath.is_file():
        manifest = parse_flint_pkg_toml(mpath)
        manifest.setdefault("dependencies", {}).pop(name, None)
        write_flint_pkg_toml(mpath, manifest)

    lock_path = proj / LOCKFILE_NAME
    lock = parse_lockfile(lock_path)
    before = len(lock.get("packages", []))
    pkgs = [p for p in lock.get("packages", []) if p.get("name") != name]
    write_lockfile(lock_path, pkgs)
    reg_mojo = _regenerate_kits_registry_mojo(proj, pkgs)
    return {
        "ok": removed_dir or (len(pkgs) < before),
        "action": "remove",
        "name": name,
        "removed_dir": removed_dir,
        "remaining": len(pkgs),
        "registry_mojo": str(reg_mojo),
    }


def pkg_update(
    project_dir: Path,
    name: str = "",
    *,
    registry_path: Optional[Path] = None,
) -> Dict[str, Any]:
    proj = project_dir.resolve()
    lock_path = proj / LOCKFILE_NAME
    lock = parse_lockfile(lock_path)
    existing = list(lock.get("packages", []))
    updated: List[Dict[str, Any]] = []
    lock_by_name: Dict[str, Dict[str, Any]] = {}

    for entry in existing:
        pname = str(entry.get("name", ""))
        if not pname:
            continue
        lock_by_name[pname] = dict(entry)

    for entry in existing:
        pname = str(entry.get("name", ""))
        if name and pname != name:
            continue
        src = str(entry.get("source", ""))
        spec = src if (src.startswith("path:") or src.startswith("git+")) else pname
        rec, all_recs = _install_with_transitive_deps(proj, spec, registry_path=registry_path)
        updated.append(rec)
        for item in all_recs:
            lock_by_name[str(item["name"])] = {
                "name": item["name"],
                "version": item["version"],
                "source": item["source"],
                "sha256": item["sha256"],
                "zero_c_deps": True,
                "entry": item["entry"],
                "targets": item["targets"],
            }

    new_lock_entries = list(lock_by_name.values())
    write_lockfile(lock_path, new_lock_entries)
    reg_info = register_installed_kit_plugins(proj)
    return {
        "ok": True,
        "action": "update",
        "updated_count": len(updated),
        "updated": [u["name"] for u in updated],
        "lockfile": str(lock_path),
        "registry_mojo": reg_info["registry_mojo"],
        "plugins": reg_info["plugins"],
    }


def _resolve_mojo_for_pkg(root: Path = ROOT) -> Tuple[Optional[str], Dict[str, str]]:
    tools_dir = str(root / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        import flint_cli
        return flint_cli._resolve_mojo_env(root)
    except Exception:
        return (None, os.environ.copy())


def pkg_verify(
    project_dir: Path,
    *,
    name: str = "",
    compile_werror: bool = True,
    root: Path = ROOT,
) -> Dict[str, Any]:
    """Verifies SHA-256 lockfile digests, `zero_c_deps` compliance, and `--Werror` Mojo compilation
    (using per-kit `-I .flint/packages/<kit>/src` module imports, #036). Also supports verifying a
    standalone `plugin-kit` directory directly when `flint-pkg.toml` has `[package].entry`."""
    proj = project_dir.resolve()
    lock_path = proj / LOCKFILE_NAME
    manifest_path = proj / MANIFEST_NAME
    mojo_bin: Optional[str] = None
    mojo_env: Dict[str, str] = os.environ.copy()
    if compile_werror:
        mojo_bin, mojo_env = _resolve_mojo_for_pkg(root)

    # Standalone plugin-kit verification when no `flint-lock.toml` is present yet.
    if not lock_path.is_file():
        if manifest_path.is_file():
            meta = parse_flint_pkg_toml(manifest_path)
            pkg_sec = meta.get("package", {})
            entry_rel = str(pkg_sec.get("entry", "")).strip()
            if entry_rel:
                pname = str(pkg_sec.get("name") or proj.name)
                errors: List[str] = []
                audit = check_zero_c_deps(proj)
                zero_c_ok = bool(audit["ok"])
                if not zero_c_ok:
                    errors.extend(audit["violations"])
                compile_ok = True
                entry_file = proj / entry_rel
                if not entry_file.is_file():
                    compile_ok = False
                    errors.append(f"Kit entry file not found: {entry_file}")
                elif compile_werror:
                    if mojo_bin is None:
                        compile_ok = False
                        errors.append("Mojo 1.3 compiler not found for --Werror verification")
                    else:
                        inc_root, mod_import = _resolve_kit_module_spec(proj.parent, proj, entry_file)
                        if inc_root is None or not mod_import:
                            inc_root = entry_file.parent
                            mod_import = entry_file.stem
                        with tempfile.TemporaryDirectory(prefix="flint-pkg-verify-") as tmp:
                            harness = Path(tmp) / "verify_kit.mojo"
                            out_bin = Path(tmp) / "verify_kit"
                            harness.write_text(
                                f"from {mod_import} import kit_verify_self\n"
                                "def main() raises:\n"
                                "    if not kit_verify_self():\n"
                                '        raise Error("kit_verify_self failed")\n',
                                encoding="utf-8",
                            )
                            cmd = [
                                mojo_bin,
                                "build",
                                str(harness),
                                "-o",
                                str(out_bin),
                                "-I",
                                str(root / "src"),
                                "-I",
                                str(inc_root),
                            ]
                            for kit_inc in collect_kit_include_paths(proj):
                                if kit_inc != inc_root.resolve():
                                    cmd.extend(["-I", str(kit_inc)])
                            cmd.extend(["-O1", "--fp-mode", "contract=off", "--Werror"])
                            res = subprocess.run(cmd, env=mojo_env, capture_output=True, text=True, check=False)
                            if res.returncode != 0:
                                compile_ok = False
                                errors.append(f"--Werror compile failed: {(res.stderr or res.stdout).strip()[:400]}")
                            else:
                                run_r = subprocess.run([str(out_bin)], env=mojo_env, capture_output=True, text=True, check=False)
                                if run_r.returncode != 0:
                                    compile_ok = False
                                    errors.append(f"kit_verify_self runtime failed: {(run_r.stderr or run_r.stdout).strip()[:200]}")
                pkg_ok = zero_c_ok and compile_ok and len(errors) == 0
                return {
                    "ok": pkg_ok,
                    "action": "verify",
                    "verified_count": 1,
                    "results": [
                        {
                            "name": pname,
                            "version": str(pkg_sec.get("version", "")),
                            "ok": pkg_ok,
                            "sha256_ok": True,
                            "zero_c_deps_ok": zero_c_ok,
                            "werror_compile_ok": compile_ok,
                            "errors": errors,
                        }
                    ],
                }
        return {"ok": False, "error": f"Missing {LOCKFILE_NAME} in {proj}", "results": []}

    lock = parse_lockfile(lock_path)
    pkgs_dir = proj / ".flint" / "packages"
    kit_inc_paths = collect_kit_include_paths(proj)

    results: List[Dict[str, Any]] = []
    all_ok = True

    for entry in lock.get("packages", []):
        pname = str(entry.get("name", ""))
        if name and pname != name:
            continue
        pdir = pkgs_dir / pname
        errors: List[str] = []
        sha_ok = False
        zero_c_ok = False
        compile_ok = True

        if not pdir.is_dir():
            errors.append(f"Package directory missing: {pdir}")
        else:
            actual_sha = compute_tree_sha256(pdir)
            expected_sha = str(entry.get("sha256", ""))
            sha_ok = (actual_sha == expected_sha and len(expected_sha) == 64)
            if not sha_ok:
                errors.append(f"SHA-256 mismatch: expected {expected_sha[:16]}..., got {actual_sha[:16]}...")

            audit = check_zero_c_deps(pdir)
            zero_c_ok = bool(audit["ok"])
            if not zero_c_ok:
                errors.extend(audit["violations"])

            entry_rel = str(entry.get("entry", ""))
            entry_file = (pdir / entry_rel) if entry_rel else None
            if compile_werror and entry_file is not None and entry_file.is_file():
                if mojo_bin is None:
                    compile_ok = False
                    errors.append("Mojo 1.3 compiler not found for --Werror verification")
                else:
                    inc_root, mod_import = _resolve_kit_module_spec(pkgs_dir, pdir, entry_file)
                    if inc_root is None or not mod_import:
                        inc_root = entry_file.parent
                        mod_import = entry_file.stem
                    with tempfile.TemporaryDirectory(prefix="flint-pkg-verify-") as tmp:
                        harness = Path(tmp) / "verify_kit.mojo"
                        out_bin = Path(tmp) / "verify_kit"
                        harness.write_text(
                            f"from {mod_import} import kit_verify_self\n"
                            "def main() raises:\n"
                            "    if not kit_verify_self():\n"
                            '        raise Error("kit_verify_self failed")\n',
                            encoding="utf-8",
                        )
                        cmd = [
                            mojo_bin,
                            "build",
                            str(harness),
                            "-o",
                            str(out_bin),
                            "-I",
                            str(root / "src"),
                            "-I",
                            str(inc_root),
                        ]
                        for kit_inc in kit_inc_paths:
                            if kit_inc != inc_root.resolve():
                                cmd.extend(["-I", str(kit_inc)])
                        cmd.extend([
                            "-O1",
                            "--fp-mode",
                            "contract=off",
                            "--Werror",
                        ])
                        res = subprocess.run(cmd, env=mojo_env, capture_output=True, text=True, check=False)
                        if res.returncode != 0:
                            compile_ok = False
                            errors.append(f"--Werror compile failed: {(res.stderr or res.stdout).strip()[:400]}")
                        else:
                            run_r = subprocess.run([str(out_bin)], env=mojo_env, capture_output=True, text=True, check=False)
                            if run_r.returncode != 0:
                                compile_ok = False
                                errors.append(f"kit_verify_self runtime failed: {(run_r.stderr or run_r.stdout).strip()[:200]}")

        pkg_ok = sha_ok and zero_c_ok and compile_ok and len(errors) == 0
        if not pkg_ok:
            all_ok = False
        results.append(
            {
                "name": pname,
                "version": str(entry.get("version", "")),
                "ok": pkg_ok,
                "sha256_ok": sha_ok,
                "zero_c_deps_ok": zero_c_ok,
                "werror_compile_ok": compile_ok,
                "errors": errors,
            }
        )

    return {
        "ok": all_ok and len(results) > 0,
        "action": "verify",
        "verified_count": len(results),
        "results": results,
    }


# ---------------------------------------------------------------------------
# Pure-Python `.vsix` Packaging Helper (Zero npm / Zero vsce!)
# ---------------------------------------------------------------------------

def package_vsix(
    ide_companion_dir: Path,
    out_vsix: Path,
    *,
    version_override: str = "",
) -> Dict[str, Any]:
    """Packages `tools/ide_companion/` into a valid Open VSX / VS Code `.vsix` ZIP archive
    using 100% Python stdlib (zero npm/vsce dependency) and emits its SHA-256 digest."""
    src_dir = ide_companion_dir.resolve()
    pkg_json_path = src_dir / "package.json"
    if not pkg_json_path.is_file():
        raise FileNotFoundError(f"Missing package.json in {src_dir}")

    pkg_meta = json.loads(pkg_json_path.read_text(encoding="utf-8"))
    ext_name = str(pkg_meta.get("name", "flint-engine-companion"))
    publisher = str(pkg_meta.get("publisher", "flint-engine"))
    display_name = str(pkg_meta.get("displayName", "Flint Engine v5 Companion"))
    description = str(pkg_meta.get("description", "Flint Engine v5 IDE Companion"))
    version = version_override.strip() or str(pkg_meta.get("version", "5.0.0"))
    license_id = str(pkg_meta.get("license", "Apache-2.0"))

    if version_override.strip():
        pkg_meta["version"] = version

    content_types_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension=".json" ContentType="application/json"/>\n'
        '  <Default Extension=".js" ContentType="application/javascript"/>\n'
        '  <Default Extension=".md" ContentType="text/markdown"/>\n'
        '  <Default Extension=".toml" ContentType="text/plain"/>\n'
        '  <Default Extension=".vsixmanifest" ContentType="text/xml"/>\n'
        "</Types>\n"
    )

    vsix_manifest_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011">\n'
        "  <Metadata>\n"
        f'    <Identity Language="en-US" Id="{xml_escape(ext_name)}" Version="{xml_escape(version)}" Publisher="{xml_escape(publisher)}"/>\n'
        f"    <DisplayName>{xml_escape(display_name)}</DisplayName>\n"
        f"    <Description xml:space=\"preserve\">{xml_escape(description)}</Description>\n"
        f"    <License>{xml_escape(license_id)}</License>\n"
        "    <Categories>Visualization,Programming Languages,Debuggers</Categories>\n"
        "  </Metadata>\n"
        "  <Installation>\n"
        '    <InstallationTarget Id="Microsoft.VisualStudio.Code"/>\n'
        "  </Installation>\n"
        "  <Dependencies/>\n"
        "  <Assets>\n"
        '    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/>\n'
        '    <Asset Type="Microsoft.VisualStudio.Services.Content.Details" Path="extension/README.md" Addressable="true"/>\n'
        "  </Assets>\n"
        "</PackageManifest>\n"
    )

    dest = out_vsix.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    packaged_files: List[str] = []

    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("extension.vsixmanifest", vsix_manifest_xml)
        packaged_files.extend(["[Content_Types].xml", "extension.vsixmanifest"])

        for file_path in sorted(src_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(src_dir).as_posix()
            arc = f"extension/{rel}"
            if rel == "package.json":
                zf.writestr(arc, json.dumps(pkg_meta, indent=2) + "\n")
            else:
                zf.write(file_path, arcname=arc)
            packaged_files.append(arc)

    sha256 = hashlib.sha256(dest.read_bytes()).hexdigest()
    return {
        "ok": True,
        "vsix_path": str(dest),
        "publisher": publisher,
        "name": ext_name,
        "version": version,
        "size_bytes": dest.stat().st_size,
        "sha256": sha256,
        "files": packaged_files,
    }


# ---------------------------------------------------------------------------
# Mobile Packaging Targets: `android-apk` & `ios-ipa` (#032)
# ---------------------------------------------------------------------------

def _sanitize_mobile_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", raw.strip().lower()).strip("_")
    if not cleaned:
        return "flint_app"
    if cleaned[0].isdigit():
        cleaned = "app_" + cleaned
    return cleaned


def _bundle_mobile_flpk(
    dest_flpk: Path,
    *,
    project_dir: Path,
    assets_dir: Optional[Path] = None,
    flpk_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """Bundles an existing `.flpk` archive or packs loose assets into a deterministic `FLPK` v3 container."""
    dest_flpk.parent.mkdir(parents=True, exist_ok=True)
    source_flpk: Optional[Path] = None
    if flpk_override is not None and flpk_override.is_file():
        source_flpk = flpk_override.resolve()
    else:
        for cand in (
            project_dir / "build" / "assets.flpk",
            project_dir / "assets.flpk",
        ):
            if cand.is_file():
                source_flpk = cand.resolve()
                break

    if source_flpk is not None:
        shutil.copy2(source_flpk, dest_flpk)
        raw = dest_flpk.read_bytes()
        return {
            "mode": "copied",
            "source": str(source_flpk),
            "path": str(dest_flpk),
            "size_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "asset_count": -1,
            "magic_ok": raw[:4] == b"FLPK",
        }

    src_assets = assets_dir.resolve() if assets_dir is not None else (project_dir / "assets").resolve()
    files: List[Tuple[str, bytes]] = []
    if src_assets.is_dir():
        for p in sorted(src_assets.rglob("*")):
            if p.is_file():
                rel = p.relative_to(src_assets).as_posix()
                files.append((rel, p.read_bytes()))

    # Deterministic FLPK v3-magic header (64 bytes) + length-prefixed asset entries.
    # Header: magic(4)="FLPK", version(4)=3, flags(4)=0, entry_count(4), reserved(48)
    buf = bytearray()
    buf.extend(struct.pack("<4sIII", b"FLPK", 3, 0, len(files)))
    buf.extend(b"\x00" * (64 - len(buf)))
    for rel, data in files:
        rel_b = rel.encode("utf-8")
        buf.extend(struct.pack("<II", len(rel_b), len(data)))
        buf.extend(rel_b)
        buf.extend(data)
    dest_flpk.write_bytes(bytes(buf))
    return {
        "mode": "packed",
        "source": str(src_assets) if src_assets.is_dir() else "",
        "path": str(dest_flpk),
        "size_bytes": len(buf),
        "sha256": hashlib.sha256(buf).hexdigest(),
        "asset_count": len(files),
        "magic_ok": buf[:4] == b"FLPK",
    }


def _find_android_build_tool(name: str, sdk_path: Optional[Path]) -> str:
    """Finds an Android SDK build-tool (`aapt2`, `zipalign`, `apksigner`) on `PATH` or under `ANDROID_HOME/build-tools/*/`."""
    found = shutil.which(name)
    if found:
        return found
    if sdk_path is not None and (sdk_path / "build-tools").is_dir():
        for ver_dir in sorted((sdk_path / "build-tools").iterdir(), reverse=True):
            cand = ver_dir / name
            if cand.is_file():
                return str(cand)
            cand_exe = ver_dir / f"{name}.exe"
            if cand_exe.is_file():
                return str(cand_exe)
    return ""


def _find_android_platform_jar(sdk_path: Optional[Path], target_sdk: int = 34) -> str:
    """Finds `android.jar` under `ANDROID_HOME/platforms/android-*/` (preferring `target_sdk`)."""
    if sdk_path is None or not (sdk_path / "platforms").is_dir():
        return ""
    exact = sdk_path / "platforms" / f"android-{int(target_sdk)}" / "android.jar"
    if exact.is_file():
        return str(exact)
    best_api = -1
    best_path = ""
    for plat in sorted((sdk_path / "platforms").iterdir()):
        jar = plat / "android.jar"
        if not jar.is_file():
            continue
        m = re.match(r"android-(\d+)", plat.name)
        api = int(m.group(1)) if m else 0
        if api > best_api:
            best_api = api
            best_path = str(jar)
    return best_path


def _find_keytool() -> str:
    found = shutil.which("keytool")
    if found:
        return found
    java_home = os.environ.get("JAVA_HOME", "")
    if java_home:
        for nm in ("keytool", "keytool.exe"):
            cand = Path(java_home) / "bin" / nm
            if cand.is_file():
                return str(cand)
    return ""


def _find_moltenvk_framework(explicit: Optional[Path] = None) -> str:
    """Discovers `MoltenVK.framework` (or `ios-arm64/MoltenVK.framework` inside `.xcframework`) (#032)."""
    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_mvk = os.environ.get("MOLTENVK_FRAMEWORK", "").strip()
    if env_mvk:
        candidates.append(Path(env_mvk))
    vk_sdk = os.environ.get("VULKAN_SDK", "").strip()
    if vk_sdk:
        vk_p = Path(vk_sdk)
        candidates.extend([
            vk_p / ".." / "MoltenVK" / "MoltenVK.xcframework" / "ios-arm64" / "MoltenVK.framework",
            vk_p / "MoltenVK" / "MoltenVK.xcframework" / "ios-arm64" / "MoltenVK.framework",
            vk_p / "lib" / "MoltenVK.framework",
            vk_p / "Frameworks" / "MoltenVK.framework",
        ])
    candidates.extend([
        Path("/opt/homebrew/opt/molten-vk/Frameworks/MoltenVK.framework"),
        Path("/usr/local/opt/molten-vk/Frameworks/MoltenVK.framework"),
        Path("/Library/Frameworks/MoltenVK.framework"),
    ])
    for cand in candidates:
        p = cand.expanduser()
        if p.name.endswith(".xcframework") and p.is_dir():
            for slice_name in ("ios-arm64", "ios-arm64_x86_64-simulator", "macos-arm64_x86_64"):
                inner = p / slice_name / "MoltenVK.framework"
                if inner.exists():
                    return str(inner.resolve())
        if p.exists():
            return str(p.resolve())
    return ""


def detect_android_sdk(target_sdk: int = 34) -> Dict[str, Any]:
    """Probes Android NDK/SDK environment variables and packaging tools (`aapt2`, `zipalign`, `apksigner`)."""
    ndk_home = os.environ.get("ANDROID_NDK_HOME") or os.environ.get("ANDROID_NDK_ROOT") or ""
    sdk_home = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT") or ""
    ndk_path = Path(ndk_home) if ndk_home else None
    sdk_path = Path(sdk_home) if sdk_home else None
    ndk_valid = bool(ndk_path and ndk_path.is_dir())
    sdk_valid = bool(sdk_path and sdk_path.is_dir())
    if not ndk_valid and sdk_valid and sdk_path is not None and (sdk_path / "ndk").is_dir():
        for cand_ndk in sorted((sdk_path / "ndk").iterdir(), reverse=True):
            if cand_ndk.is_dir():
                ndk_path = cand_ndk
                ndk_home = str(cand_ndk)
                ndk_valid = True
                break
    aapt2 = _find_android_build_tool("aapt2", sdk_path)
    zipalign = _find_android_build_tool("zipalign", sdk_path)
    apksigner = _find_android_build_tool("apksigner", sdk_path)
    android_jar = _find_android_platform_jar(sdk_path, target_sdk=target_sdk)
    keytool = _find_keytool()
    ndk_clang = ""
    if ndk_valid and ndk_path is not None:
        for cand in sorted(ndk_path.glob("toolchains/llvm/prebuilt/*/bin/aarch64-linux-android*-clang")):
            if cand.is_file():
                ndk_clang = str(cand)
                break
    return {
        "ndk_home": ndk_home,
        "sdk_home": sdk_home,
        "ndk_available": ndk_valid,
        "sdk_available": sdk_valid,
        "ndk_clang": ndk_clang,
        "aapt2": aapt2,
        "zipalign": zipalign,
        "apksigner": apksigner,
        "android_jar": android_jar,
        "keytool": keytool,
        "build_tools_available": bool(aapt2 and zipalign and apksigner),
        "ready": ndk_valid and bool(ndk_clang),
    }


def detect_ios_sdk() -> Dict[str, Any]:
    """Probes macOS Xcode, `iphoneos` SDK, `codesign`, and `MoltenVK.framework` availability."""
    is_darwin = sys.platform == "darwin"
    xcrun = shutil.which("xcrun") or ""
    codesign = shutil.which("codesign") or ""
    lipo = shutil.which("lipo") or ""
    moltenvk = _find_moltenvk_framework()
    sdk_path = ""
    if is_darwin and xcrun:
        proc = subprocess.run(
            [xcrun, "--sdk", "iphoneos", "--show-sdk-path"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            sdk_path = proc.stdout.strip()
    return {
        "is_darwin": is_darwin,
        "xcrun": xcrun,
        "codesign": codesign,
        "lipo": lipo,
        "iphoneos_sdk": sdk_path,
        "moltenvk_framework": moltenvk,
        "ready": is_darwin and bool(sdk_path),
    }


def _load_project_mobile_meta(project_dir: Path) -> Dict[str, str]:
    toml_path = project_dir / "flint.toml"
    out = {"name": project_dir.resolve().name, "version": "1.0.0", "entry": "src/main.mojo", "bundle_id": ""}
    if toml_path.is_file():
        parsed = parse_flint_pkg_toml(toml_path)
        proj = parsed.get("project", {})
        mob = parsed.get("mobile", {})
        if isinstance(proj, dict):
            if proj.get("name"):
                out["name"] = str(proj["name"])
            if proj.get("version"):
                out["version"] = str(proj["version"])
            if proj.get("entry"):
                out["entry"] = str(proj["entry"])
        if isinstance(mob, dict):
            if mob.get("bundle_id"):
                out["bundle_id"] = str(mob["bundle_id"])
            elif mob.get("package_id"):
                out["bundle_id"] = str(mob["package_id"])
    return out


def render_android_manifest_xml(
    *,
    package_id: str,
    app_label: str,
    lib_name: str,
    version_name: str = "1.0.0",
    version_code: int = 1,
    min_sdk: int = 26,
    target_sdk: int = 34,
) -> str:
    """Renders a valid Android `NativeActivity` + Vulkan 1.1 `AndroidManifest.xml` (#032)."""
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<manifest xmlns:android="http://schemas.android.com/apk/res/android"\n'
        f'    package="{xml_escape(package_id)}"\n'
        f'    android:versionCode="{int(version_code)}"\n'
        f'    android:versionName="{xml_escape(version_name)}">\n'
        f'  <uses-sdk android:minSdkVersion="{int(min_sdk)}" android:targetSdkVersion="{int(target_sdk)}" />\n'
        '  <uses-feature android:name="android.hardware.vulkan.level" android:version="1" android:required="true" />\n'
        '  <uses-feature android:name="android.hardware.vulkan.version" android:version="0x401000" android:required="true" />\n'
        '  <uses-feature android:name="android.hardware.touchscreen" android:required="false" />\n'
        f'  <application android:label="{xml_escape(app_label)}" android:hasCode="false" android:extractNativeLibs="true">\n'
        '    <activity android:name="android.app.NativeActivity"\n'
        f'        android:label="{xml_escape(app_label)}"\n'
        '        android:exported="true"\n'
        '        android:screenOrientation="sensorLandscape"\n'
        '        android:configChanges="orientation|screenSize|screenLayout|keyboardHidden|smallestScreenSize">\n'
        f'      <meta-data android:name="android.app.lib_name" android:value="{xml_escape(lib_name)}" />\n'
        '      <intent-filter>\n'
        '        <action android:name="android.intent.action.MAIN" />\n'
        '        <category android:name="android.intent.category.LAUNCHER" />\n'
        '      </intent-filter>\n'
        '    </activity>\n'
        '  </application>\n'
        '</manifest>\n'
    )


def render_ios_info_plist(
    *,
    bundle_id: str,
    app_name: str,
    executable_name: str,
    version: str = "1.0.0",
    build_number: str = "1",
    min_ios: str = "15.0",
) -> bytes:
    """Renders a valid Apple XML `Info.plist` for iOS Metal/MoltenVK + 120Hz ProMotion apps (#032)."""
    plist_obj = {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleDisplayName": app_name,
        "CFBundleExecutable": executable_name,
        "CFBundleIdentifier": bundle_id,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": app_name,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": str(build_number),
        "LSRequiresIPhoneOS": True,
        "MinimumOSVersion": min_ios,
        "UIRequiresFullScreen": True,
        "UIStatusBarHidden": True,
        "CADisableMinimumFrameDurationOnPhone": True,
        "UIRequiredDeviceCapabilities": ["arm64", "metal"],
        "UISupportedInterfaceOrientations": [
            "UIInterfaceOrientationLandscapeLeft",
            "UIInterfaceOrientationLandscapeRight",
        ],
    }
    return plistlib.dumps(plist_obj, fmt=plistlib.FMT_XML, sort_keys=True)


_ANDROID_NS = "http://schemas.android.com/apk/res/android"
_ANDROID_ATTR_RES_IDS: Dict[str, int] = {
    "label": 0x01010001,
    "name": 0x01010003,
    "hasCode": 0x0101000C,
    "exported": 0x01010010,
    "screenOrientation": 0x0101001E,
    "configChanges": 0x0101001F,
    "value": 0x01010024,
    "minSdkVersion": 0x0101020C,
    "versionCode": 0x0101021B,
    "versionName": 0x0101021C,
    "targetSdkVersion": 0x01010270,
    "required": 0x0101028E,
    "extractNativeLibs": 0x010104EA,
    "version": 0x01010519,
}
_ANDROID_SCREEN_ORIENTATION_ENUM: Dict[str, int] = {
    "unspecified": -1,
    "landscape": 0,
    "portrait": 1,
    "sensorLandscape": 6,
    "sensorPortrait": 7,
    "fullSensor": 10,
}
_ANDROID_CONFIG_CHANGES_FLAGS: Dict[str, int] = {
    "keyboard": 0x0010,
    "keyboardHidden": 0x0020,
    "orientation": 0x0080,
    "screenLayout": 0x0100,
    "screenSize": 0x0400,
    "smallestScreenSize": 0x0800,
}


def _encode_android_manifest_axml(manifest_xml: str) -> bytes:
    """Pure-Python Android Binary XML (AXML / `RES_XML_TYPE = 0x0003`) encoder fallback (#032).

    Produces a standards-compliant binary `AndroidManifest.xml` with UTF-16LE string pool,
    `RES_XML_RESOURCE_MAP_TYPE` (`0x0180`) attribute IDs, namespace start/end chunks, and
    typed attribute values (`TYPE_STRING`, `TYPE_INT_DEC`, `TYPE_INT_HEX`, `TYPE_INT_BOOLEAN`).
    """
    root = ET.fromstring(manifest_xml)

    # Place android:* resource-ID attributes first so indices 0..N-1 match RES_XML_RESOURCE_MAP_TYPE.
    strings: List[str] = []
    str_idx: Dict[str, int] = {}
    res_ids: List[int] = []

    def _add_res_attr(local_name: str) -> int:
        if local_name in str_idx:
            return str_idx[local_name]
        idx = len(strings)
        strings.append(local_name)
        str_idx[local_name] = idx
        res_ids.append(_ANDROID_ATTR_RES_IDS[local_name])
        return idx

    def _add_str(val: str) -> int:
        if val in str_idx:
            return str_idx[val]
        idx = len(strings)
        strings.append(val)
        str_idx[val] = idx
        return idx

    def _split_qname(qname: str) -> Tuple[str, str]:
        if qname.startswith("{") and "}" in qname:
            end = qname.index("}")
            return (qname[1:end], qname[end + 1 :])
        return ("", qname)

    # Pass 1: collect all android:* attribute names with known resource IDs first
    def _collect_res_attrs(elem: ET.Element) -> None:
        for k in elem.attrib.keys():
            ns, loc = _split_qname(k)
            if ns == _ANDROID_NS and loc in _ANDROID_ATTR_RES_IDS:
                _add_res_attr(loc)
        for child in elem:
            _collect_res_attrs(child)

    _collect_res_attrs(root)

    # Pass 2: collect namespace strings, element tags, attribute names, and string values
    ns_prefix_idx = _add_str("android")
    ns_uri_idx = _add_str(_ANDROID_NS)

    def _collect_rest(elem: ET.Element) -> None:
        ns, tag = _split_qname(elem.tag)
        if ns:
            _add_str(ns)
        _add_str(tag)
        for k, v in elem.attrib.items():
            ans, aloc = _split_qname(k)
            if ans:
                _add_str(ans)
            _add_str(aloc)
            _add_str(v)
        for child in elem:
            _collect_rest(child)

    _collect_rest(root)

    # Build RES_STRING_POOL_TYPE (0x0001) with UTF-16LE entries
    offsets: List[int] = []
    pool_blob = bytearray()
    for s in strings:
        offsets.append(len(pool_blob))
        u16 = s.encode("utf-16-le")
        char_len = len(u16) // 2
        if char_len >= 0x8000:
            pool_blob.extend(struct.pack("<HH", 0x8000 | (char_len >> 16), char_len & 0xFFFF))
        else:
            pool_blob.extend(struct.pack("<H", char_len))
        pool_blob.extend(u16)
        pool_blob.extend(b"\x00\x00")
    while len(pool_blob) % 4 != 0:
        pool_blob.append(0)

    sp_header_size = 28
    strings_start = sp_header_size + 4 * len(strings)
    sp_chunk_size = strings_start + len(pool_blob)
    sp_chunk = bytearray()
    sp_chunk.extend(
        struct.pack(
            "<HHIIIIIII",
            0x0001,          # RES_STRING_POOL_TYPE
            sp_header_size,  # headerSize
            sp_chunk_size,   # size
            len(strings),    # stringCount
            0,               # styleCount
            0,               # flags (UTF-16LE)
            strings_start,   # stringsStart
            0,               # stylesStart
            0,               # placeholder removed below
        )[:28]
    )
    for off in offsets:
        sp_chunk.extend(struct.pack("<I", off))
    sp_chunk.extend(pool_blob)

    # Build RES_XML_RESOURCE_MAP_TYPE (0x0180)
    rm_size = 8 + 4 * len(res_ids)
    rm_chunk = bytearray(struct.pack("<HHI", 0x0180, 8, rm_size))
    for rid in res_ids:
        rm_chunk.extend(struct.pack("<I", rid))

    # Build XML node stream
    nodes = bytearray()
    # Start namespace (0x0100): header(16) + prefix(4) + uri(4) = 24 bytes
    nodes.extend(struct.pack("<HHIIIIII", 0x0100, 16, 24, 1, 0xFFFFFFFF, ns_prefix_idx, ns_uri_idx, 0)[:24])

    def _encode_attr_value(ans: str, aloc: str, raw_val: str) -> Tuple[int, int, int]:
        """Returns `(raw_str_idx, value_type, value_data)`."""
        if ans == _ANDROID_NS:
            if raw_val in ("true", "false"):
                return (0xFFFFFFFF, 0x12, 0xFFFFFFFF if raw_val == "true" else 0)
            if aloc == "screenOrientation" and raw_val in _ANDROID_SCREEN_ORIENTATION_ENUM:
                return (0xFFFFFFFF, 0x10, _ANDROID_SCREEN_ORIENTATION_ENUM[raw_val] & 0xFFFFFFFF)
            if aloc == "configChanges":
                bits = 0
                all_known = True
                for tok in raw_val.split("|"):
                    t = tok.strip()
                    if t in _ANDROID_CONFIG_CHANGES_FLAGS:
                        bits |= _ANDROID_CONFIG_CHANGES_FLAGS[t]
                    elif t:
                        all_known = False
                        break
                if all_known and bits:
                    return (0xFFFFFFFF, 0x11, bits)
            if raw_val.startswith("0x") or raw_val.startswith("0X"):
                try:
                    return (0xFFFFFFFF, 0x11, int(raw_val, 16) & 0xFFFFFFFF)
                except ValueError:
                    pass
            if aloc in ("versionCode", "minSdkVersion", "targetSdkVersion", "version"):
                try:
                    return (0xFFFFFFFF, 0x10, int(raw_val) & 0xFFFFFFFF)
                except ValueError:
                    pass
        sidx = str_idx[raw_val]
        return (sidx, 0x03, sidx)

    line_no = [2]

    def _emit_elem(elem: ET.Element) -> None:
        cur_line = line_no[0]
        line_no[0] += 1
        ens, etag = _split_qname(elem.tag)
        ens_idx = str_idx[ens] if ens else 0xFFFFFFFF
        etag_idx = str_idx[etag]
        attrs = list(elem.attrib.items())
        # Sort android:* attributes by resource ID as Android's AssetManager expects
        attrs.sort(
            key=lambda kv: (
                0 if _split_qname(kv[0])[0] == _ANDROID_NS else 1,
                _ANDROID_ATTR_RES_IDS.get(_split_qname(kv[0])[1], 0xFFFFFFFF),
                kv[0],
            )
        )
        start_size = 36 + 20 * len(attrs)
        nodes.extend(
            struct.pack(
                "<HHIIIIIHHHHHH",
                0x0102,         # RES_XML_START_ELEMENT_TYPE
                16,             # headerSize
                start_size,     # size
                cur_line,       # lineNumber
                0xFFFFFFFF,     # comment
                ens_idx,        # ns
                etag_idx,       # name
                20,             # attributeStart
                20,             # attributeSize
                len(attrs),     # attributeCount
                0,              # idIndex
                0,              # classIndex
                0,              # styleIndex
            )
        )
        for k, v in attrs:
            ans, aloc = _split_qname(k)
            ans_idx = str_idx[ans] if ans else 0xFFFFFFFF
            aloc_idx = str_idx[aloc]
            raw_sidx, vtype, vdata = _encode_attr_value(ans, aloc, v)
            nodes.extend(
                struct.pack(
                    "<IIIHBB I".replace(" ", ""),
                    ans_idx,
                    aloc_idx,
                    raw_sidx,
                    8,      # Res_value.size
                    0,      # Res_value.res0
                    vtype,  # Res_value.dataType
                    vdata,  # Res_value.data
                )
            )
        for child in elem:
            _emit_elem(child)
        # End element (0x0103): 24 bytes
        nodes.extend(struct.pack("<HHIIIII", 0x0103, 16, 24, line_no[0], 0xFFFFFFFF, ens_idx, etag_idx))
        line_no[0] += 1

    _emit_elem(root)
    # End namespace (0x0101): 24 bytes
    nodes.extend(struct.pack("<HHIIIII", 0x0101, 16, 24, line_no[0], 0xFFFFFFFF, ns_prefix_idx, ns_uri_idx))

    body = bytes(sp_chunk) + bytes(rm_chunk) + bytes(nodes)
    total_size = 8 + len(body)
    return struct.pack("<HHI", 0x0003, 8, total_size) + body


def _stage_project_assets_and_packages(
    proj: Path,
    dest_assets_dir: Path,
    *,
    assets_dir: Optional[Path] = None,
) -> Tuple[List[str], List[str]]:
    """Stages multi-file loose assets and `.flint/packages` into `dest_assets_dir` (#032)."""
    staged_assets: List[str] = []
    staged_packages: List[str] = []
    src_assets = assets_dir.resolve() if assets_dir is not None else (proj / "assets").resolve()
    if src_assets.is_dir():
        for p in sorted(src_assets.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src_assets).as_posix()
            if rel == "assets.flpk":
                continue
            dst = dest_assets_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            staged_assets.append(rel)

    pkgs_src = proj / ".flint" / "packages"
    if pkgs_src.is_dir():
        for p in sorted(pkgs_src.rglob("*")):
            if not p.is_file():
                continue
            if any(part in (".git", "__pycache__", ".pixi") for part in p.parts):
                continue
            if p.suffix in (".opt",) or p.name.endswith(".deps.sha256"):
                continue
            rel = p.relative_to(pkgs_src).as_posix()
            dst = dest_assets_dir / "flint_packages" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            staged_packages.append(rel)
    return (staged_assets, staged_packages)


_ANDROID_EXPORT_RE = re.compile(r"""@export\s*\(\s*["']flint_android_main["']\s*\)""")
_IOS_APP_MAIN_RE = re.compile(r"\brun_ios_application_main\b")
_MAIN_RAISES_RE = re.compile(r"^\s*def\s+main\s*\([^)]*\)\s*raises\b", re.MULTILINE)


def _resolve_mobile_entry_import(proj: Path, entry_path: Path) -> Tuple[Optional[Path], str]:
    """Resolves `(extra_include_dir, dotted_module_name)` to import `main` from `entry_path` (#032)."""
    ep = entry_path.resolve()
    src_dir = (proj / "src").resolve()
    try:
        rel = ep.relative_to(src_dir)
        parts = list(rel.parent.parts) if rel.name == "__init__.mojo" else list(rel.with_suffix("").parts)
        if parts and all(_VALID_MOJO_IDENT_RE.match(seg) for seg in parts):
            return (None, ".".join(parts))
    except ValueError:
        pass
    stem = ep.stem
    if _VALID_MOJO_IDENT_RE.match(stem):
        return (ep.parent, stem)
    return (ep.parent, _sanitize_mojo_ident(stem))


def _generate_android_entry_shim(
    entry_path: Path,
    staging_dir: Path,
    project_dir: Path,
) -> Tuple[Path, bool, Optional[Path]]:
    """Generates a Pure-Mojo Android NDK bootstrap shim (`@export("flint_android_main")` +
    `ANativeActivity_onCreate` bridge via `flint.platform.android_window`) wrapping standard
    `def main():` user projects, skipping only if the user source already defines
    `@export("flint_android_main")` (#032)."""
    if not entry_path.is_file():
        return (entry_path, False, None)
    src_text = entry_path.read_text(encoding="utf-8", errors="ignore")
    if _ANDROID_EXPORT_RE.search(src_text):
        return (entry_path, False, None)
    extra_inc, user_mod = _resolve_mobile_entry_import(project_dir, entry_path)
    main_raises = bool(_MAIN_RAISES_RE.search(src_text))
    call_block = (
        "    try:\n        _flint_user_main()\n    except:\n        pass"
        if main_raises
        else "    _flint_user_main()"
    )
    shim_source = (
        '"""Auto-generated Pure-Mojo Android NDK bootstrap shim (`flint_android_entry_shim.mojo`, #032)."""\n'
        "from flint.platform.android_window import ANativeActivity_onCreate, register_android_main_entry\n"
        f"from {user_mod} import main as _flint_user_main\n"
        "\n\n"
        "def _flint_android_fn_addr[F: AnyType](f: F) -> Int:\n"
        "    return Int(Pointer(to=f).unsafe_bitcast[UInt64]()[unsafe_offset=0])\n"
        "\n\n"
        '@export("flint_android_main")\n'
        'def flint_android_main(activity_ptr: Int) abi("C"):\n'
        "    _ = activity_ptr\n"
        "    var _keep_on_create = _flint_android_fn_addr(ANativeActivity_onCreate)\n"
        "    _ = _keep_on_create\n"
        f"{call_block}\n"
        "\n\n"
        "def flint_android_register_bootstrap():\n"
        "    register_android_main_entry(_flint_android_fn_addr(flint_android_main))\n"
    )
    shim_path = staging_dir / "flint_android_entry_shim.mojo"
    shim_path.parent.mkdir(parents=True, exist_ok=True)
    shim_path.write_text(shim_source, encoding="utf-8")
    return (shim_path, True, extra_inc)


def _generate_ios_entry_shim(
    entry_path: Path,
    staging_dir: Path,
    project_dir: Path,
) -> Tuple[Path, bool, Optional[Path]]:
    """Generates a Pure-Mojo iOS UIKit bootstrap shim wrapping standard `def main():` inside
    `run_ios_application_main` via `flint.platform.ios_window`, skipping only if the user source
    already invokes `run_ios_application_main` (#032)."""
    if not entry_path.is_file():
        return (entry_path, False, None)
    src_text = entry_path.read_text(encoding="utf-8", errors="ignore")
    if _IOS_APP_MAIN_RE.search(src_text):
        return (entry_path, False, None)
    extra_inc, user_mod = _resolve_mobile_entry_import(project_dir, entry_path)
    main_raises = bool(_MAIN_RAISES_RE.search(src_text))
    call_block = (
        "    try:\n        _flint_user_main()\n    except:\n        pass"
        if main_raises
        else "    _flint_user_main()"
    )
    shim_source = (
        '"""Auto-generated Pure-Mojo iOS UIKit bootstrap shim (`flint_ios_entry_shim.mojo`, #032)."""\n'
        "from flint.platform.ios_window import run_ios_application_main\n"
        f"from {user_mod} import main as _flint_user_main\n"
        "\n\n"
        "def _flint_ios_fn_addr[F: AnyType](f: F) -> Int:\n"
        "    return Int(Pointer(to=f).unsafe_bitcast[UInt64]()[unsafe_offset=0])\n"
        "\n\n"
        'def _flint_ios_entry_callback(app_ctx: Int) abi("C"):\n'
        "    _ = app_ctx\n"
        f"{call_block}\n"
        "\n\n"
        "def main():\n"
        "    _ = run_ios_application_main(\n"
        "        main_entry_fn=_flint_ios_fn_addr(_flint_ios_entry_callback),\n"
        "    )\n"
    )
    shim_path = staging_dir / "flint_ios_entry_shim.mojo"
    shim_path.parent.mkdir(parents=True, exist_ok=True)
    shim_path.write_text(shim_source, encoding="utf-8")
    return (shim_path, True, extra_inc)


def package_android_apk(
    project_dir: Path,
    out_dir: Path,
    *,
    app_name: str = "",
    package_id: str = "",
    version: str = "",
    version_code: int = 1,
    min_sdk: int = 26,
    target_sdk: int = 34,
    abi: str = "arm64-v8a",
    entry: str = "",
    assets_dir: Optional[Path] = None,
    flpk_path: Optional[Path] = None,
    keystore: Optional[Path] = None,
    ks_pass: str = "",
    ks_key_alias: str = "",
    require_signed: bool = False,
    dry_run: bool = False,
    root: Path = ROOT,
) -> Dict[str, Any]:
    """Stages, compiles (`aapt2 link` -> binary AXML), aligns (`zipalign -p 4`), and signs
    (`apksigner sign`) an Android `.apk` package (`AndroidManifest.xml`, `assets/assets.flpk`,
    multi-file `assets/`, `.flint/packages`, and `lib/<abi>/lib<name>.so`, #032)."""
    proj = project_dir.resolve()
    meta = _load_project_mobile_meta(proj)
    eff_name = app_name.strip() or meta["name"]
    eff_ver = version.strip() or meta["version"]
    eff_entry = entry.strip() or meta["entry"]
    lib_name = _sanitize_mobile_id(eff_name)
    eff_pkg_id = package_id.strip() or meta["bundle_id"] or f"com.flint.{lib_name}"

    out_root = out_dir.resolve()
    staging_dir = out_root / "android-staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    (staging_dir / "assets").mkdir(parents=True, exist_ok=True)
    (staging_dir / "lib" / abi).mkdir(parents=True, exist_ok=True)
    (staging_dir / "META-INF").mkdir(parents=True, exist_ok=True)

    manifest_xml = render_android_manifest_xml(
        package_id=eff_pkg_id,
        app_label=eff_name,
        lib_name=lib_name,
        version_name=eff_ver,
        version_code=version_code,
        min_sdk=min_sdk,
        target_sdk=target_sdk,
    )
    # Validate well-formed XML via stdlib ElementTree
    ET.fromstring(manifest_xml)
    manifest_path = staging_dir / "AndroidManifest.xml"
    manifest_path.write_text(manifest_xml, encoding="utf-8")

    flpk_info = _bundle_mobile_flpk(
        staging_dir / "assets" / "assets.flpk",
        project_dir=proj,
        assets_dir=assets_dir,
        flpk_override=flpk_path,
    )
    staged_assets, staged_packages = _stage_project_assets_and_packages(
        proj, staging_dir / "assets", assets_dir=assets_dir
    )

    # Stage any prebuilt native .so libraries in project `lib/<abi>/` or `build/android/<abi>/`
    staged_libs: List[str] = []
    for lib_src_dir in (proj / "lib" / abi, proj / "build" / "android" / abi):
        if lib_src_dir.is_dir():
            for lib_f in sorted(lib_src_dir.glob("*.so")):
                if lib_f.is_file():
                    shutil.copy2(lib_f, staging_dir / "lib" / abi / lib_f.name)
                    if lib_f.name not in staged_libs:
                        staged_libs.append(lib_f.name)

    sdk_info = detect_android_sdk(target_sdk=target_sdk)
    triple = "aarch64-unknown-linux-android" if abi == "arm64-v8a" else "x86_64-unknown-linux-android"
    so_path = staging_dir / "lib" / abi / f"lib{lib_name}.so"
    entry_path = Path(eff_entry) if Path(eff_entry).is_absolute() else (proj / eff_entry)
    compile_entry, shim_generated, shim_extra_inc = _generate_android_entry_shim(entry_path, staging_dir, proj)
    shim_path_str = str(compile_entry) if shim_generated else ""
    kit_incs = collect_kit_include_paths(proj)
    cross_cmd = [
        "mojo",
        "build",
        str(compile_entry),
        "--emit",
        "shared-lib",
        "--target",
        triple,
        "-I",
        str(root / "src"),
        "-I",
        str(proj / "src"),
    ]
    if shim_extra_inc is not None and shim_extra_inc.resolve() != (proj / "src").resolve():
        cross_cmd.extend(["-I", str(shim_extra_inc)])
    for kit_inc in kit_incs:
        cross_cmd.extend(["-I", str(kit_inc)])
    cross_cmd.extend([
        "-O3",
        "--fp-mode",
        "contract=off",
        "--Werror",
        "-o",
        str(so_path),
    ])

    compiled_native = False
    compile_error = ""
    if not dry_run:
        if not sdk_info["ready"]:
            compile_error = (
                "Android NDK toolchain not found (set ANDROID_NDK_HOME or pass --dry-run to validate staging)."
            )
        else:
            mojo_bin, mojo_env = _resolve_mojo_for_pkg(root)
            if not mojo_bin:
                compile_error = "Mojo 1.3 compiler not found for Android cross-compilation."
            elif not entry_path.is_file():
                compile_error = f"Entry source file not found: {entry_path}"
            else:
                real_cmd = [mojo_bin] + cross_cmd[1:]
                proc = subprocess.run(real_cmd, env=mojo_env, capture_output=True, text=True, check=False)
                if proc.returncode == 0 and so_path.is_file():
                    compiled_native = True
                    if so_path.name not in staged_libs:
                        staged_libs.append(so_path.name)
                else:
                    compile_error = f"Android cross-compile failed: {(proc.stderr or proc.stdout).strip()[:400]}"

    meta_mf = (
        "Manifest-Version: 1.0\n"
        "Created-By: Flint Engine v5 Mobile Packager\n"
        f"Flint-Target: android-apk ({abi})\n"
        f"Flint-Package-Id: {eff_pkg_id}\n"
        f"Flint-Dry-Run: {'true' if dry_run else 'false'}\n"
    )
    (staging_dir / "META-INF" / "MANIFEST.MF").write_text(meta_mf, encoding="utf-8")

    # Step 1: Compile AndroidManifest.xml to binary AXML via real `aapt2 link` when available,
    # falling back to the pure-Python AXML encoder otherwise (#032).
    binary_axml = False
    axml_encoder = "python_axml"
    axml_bytes: bytes = b""
    resources_arsc: Optional[bytes] = None
    packaging_errors: List[str] = []

    aapt2_bin = str(sdk_info.get("aapt2", ""))
    android_jar = str(sdk_info.get("android_jar", ""))
    if aapt2_bin:
        aapt2_out = staging_dir / f"{lib_name}.aapt2.apk"
        aapt2_cmd = [
            aapt2_bin,
            "link",
            "-o",
            str(aapt2_out),
            "--manifest",
            str(manifest_path),
            "--min-sdk-version",
            str(int(min_sdk)),
            "--target-sdk-version",
            str(int(target_sdk)),
            "--version-code",
            str(int(version_code)),
            "--version-name",
            eff_ver,
        ]
        if android_jar:
            aapt2_cmd.extend(["-I", android_jar])
        proc_aapt2 = subprocess.run(aapt2_cmd, capture_output=True, text=True, check=False)
        if proc_aapt2.returncode == 0 and aapt2_out.is_file():
            try:
                with zipfile.ZipFile(aapt2_out, "r") as azf:
                    if "AndroidManifest.xml" in azf.namelist():
                        axml_bytes = azf.read("AndroidManifest.xml")
                        if axml_bytes[:4] == b"\x03\x00\x08\x00":
                            binary_axml = True
                            axml_encoder = "aapt2"
                    if "resources.arsc" in azf.namelist():
                        resources_arsc = azf.read("resources.arsc")
            except zipfile.BadZipFile:
                packaging_errors.append("aapt2 link produced an unreadable APK archive.")
        else:
            err_tail = (proc_aapt2.stderr or proc_aapt2.stdout).strip()[:300]
            packaging_errors.append(f"aapt2 link failed (rc={proc_aapt2.returncode}): {err_tail}")

    if not binary_axml:
        axml_bytes = _encode_android_manifest_axml(manifest_xml)
        binary_axml = axml_bytes[:4] == b"\x03\x00\x08\x00"
        axml_encoder = "python_axml"

    unaligned_apk = staging_dir / f"{lib_name}.unaligned.apk"
    aligned_apk = staging_dir / f"{lib_name}.aligned.apk"
    signed_apk = staging_dir / f"{lib_name}.signed.apk"
    apk_path = out_root / f"{lib_name}.apk"

    plan_path = staging_dir / "build-plan.json"
    plan = {
        "target": "android-apk",
        "dry_run": dry_run,
        "require_signed": require_signed,
        "app_name": eff_name,
        "package_id": eff_pkg_id,
        "lib_name": lib_name,
        "version": eff_ver,
        "version_code": version_code,
        "min_sdk": min_sdk,
        "target_sdk": target_sdk,
        "abi": abi,
        "triple": triple,
        "entry": str(entry_path),
        "compile_entry": str(compile_entry),
        "shim_generated": shim_generated,
        "shim_path": shim_path_str,
        "cross_compile_cmd": cross_cmd,
        "compiled_native": compiled_native,
        "binary_axml": binary_axml,
        "axml_encoder": axml_encoder,
        "staged_assets": staged_assets,
        "staged_packages": staged_packages,
        "staged_libs": staged_libs,
        "sdk": sdk_info,
        "flpk": flpk_info,
    }
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    packaged_entries: List[str] = []
    with zipfile.ZipFile(unaligned_apk, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("AndroidManifest.xml", axml_bytes)
        packaged_entries.append("AndroidManifest.xml")
        if resources_arsc is not None:
            zf.writestr("resources.arsc", resources_arsc, compress_type=zipfile.ZIP_STORED)
            packaged_entries.append("resources.arsc")
        zf.write(staging_dir / "assets" / "assets.flpk", arcname="assets/assets.flpk", compress_type=zipfile.ZIP_STORED)
        packaged_entries.append("assets/assets.flpk")
        for rel in staged_assets:
            arc = f"assets/{rel}"
            zf.write(staging_dir / "assets" / rel, arcname=arc)
            packaged_entries.append(arc)
        for rel in staged_packages:
            arc = f"assets/flint_packages/{rel}"
            zf.write(staging_dir / "assets" / "flint_packages" / rel, arcname=arc)
            packaged_entries.append(arc)
        zf.write(staging_dir / "META-INF" / "MANIFEST.MF", arcname="META-INF/MANIFEST.MF")
        packaged_entries.append("META-INF/MANIFEST.MF")
        for lib_file in sorted((staging_dir / "lib" / abi).glob("*.so")):
            arc_so = f"lib/{abi}/{lib_file.name}"
            zf.write(lib_file, arcname=arc_so, compress_type=zipfile.ZIP_STORED)
            packaged_entries.append(arc_so)
        if not so_path.is_file():
            zf.writestr("META-INF/flint-build-plan.json", plan_path.read_text(encoding="utf-8"))
            packaged_entries.append("META-INF/flint-build-plan.json")

    active_apk = unaligned_apk

    # Step 2: `zipalign -p 4` when Android SDK build-tools `zipalign` is available
    zipaligned = False
    zipalign_bin = str(sdk_info.get("zipalign", ""))
    if zipalign_bin:
        proc_za = subprocess.run(
            [zipalign_bin, "-f", "-p", "4", str(active_apk), str(aligned_apk)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc_za.returncode == 0 and aligned_apk.is_file():
            zipaligned = True
            active_apk = aligned_apk
        else:
            err_tail = (proc_za.stderr or proc_za.stdout).strip()[:300]
            packaging_errors.append(f"zipalign -p 4 failed (rc={proc_za.returncode}): {err_tail}")
    elif require_signed:
        packaging_errors.append("Android SDK `zipalign` not found on PATH or under ANDROID_HOME/build-tools.")

    # Step 3: `apksigner sign` (with provided --keystore or auto-generated debug.keystore via keytool)
    signed = False
    used_release_keystore = False
    apksigner_bin = str(sdk_info.get("apksigner", ""))
    keytool_bin = str(sdk_info.get("keytool", ""))
    if apksigner_bin:
        ks_path: Optional[Path] = None
        eff_ks_pass = ks_pass if ks_pass else "android"
        eff_ks_alias = ks_key_alias.strip()
        if keystore is not None:
            ks_cand = Path(keystore).resolve()
            if ks_cand.is_file():
                ks_path = ks_cand
                used_release_keystore = True
            else:
                packaging_errors.append(f"Android keystore not found: {ks_cand}")
        else:
            debug_ks = staging_dir / "debug.keystore"
            eff_ks_alias = eff_ks_alias or "androiddebugkey"
            if keytool_bin:
                kt_cmd = [
                    keytool_bin,
                    "-genkeypair",
                    "-v",
                    "-keystore",
                    str(debug_ks),
                    "-storepass",
                    eff_ks_pass,
                    "-alias",
                    eff_ks_alias,
                    "-keypass",
                    eff_ks_pass,
                    "-keyalg",
                    "RSA",
                    "-keysize",
                    "2048",
                    "-validity",
                    "10000",
                    "-dname",
                    "CN=Flint Debug,O=FlintEngine,C=US",
                ]
                proc_kt = subprocess.run(kt_cmd, capture_output=True, text=True, check=False)
                if proc_kt.returncode == 0 and debug_ks.is_file():
                    ks_path = debug_ks
                else:
                    err_tail = (proc_kt.stderr or proc_kt.stdout).strip()[:300]
                    packaging_errors.append(f"keytool debug keystore generation failed: {err_tail}")
            else:
                packaging_errors.append("`keytool` not found to generate Android debug keystore (install JDK or pass --keystore).")

        if ks_path is not None:
            sign_cmd = [
                apksigner_bin,
                "sign",
                "--ks",
                str(ks_path),
                "--ks-pass",
                f"pass:{eff_ks_pass}",
            ]
            if eff_ks_alias:
                sign_cmd.extend(["--ks-key-alias", eff_ks_alias])
            sign_cmd.extend(["--out", str(signed_apk), str(active_apk)])
            proc_sign = subprocess.run(sign_cmd, capture_output=True, text=True, check=False)
            if proc_sign.returncode == 0 and signed_apk.is_file():
                signed = True
                active_apk = signed_apk
            else:
                err_tail = (proc_sign.stderr or proc_sign.stdout).strip()[:300]
                packaging_errors.append(f"apksigner sign failed (rc={proc_sign.returncode}): {err_tail}")
    elif require_signed:
        packaging_errors.append("Android SDK `apksigner` not found on PATH or under ANDROID_HOME/build-tools.")

    shutil.copy2(active_apk, apk_path)
    packaging_mode = (
        "release_signed"
        if (signed and used_release_keystore)
        else ("debug_signed" if signed else "staging_unsigned")
    )

    plan["zipaligned"] = zipaligned
    plan["signed"] = signed
    plan["packaging_mode"] = packaging_mode
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Refresh packaged entries from final APK archive
    with zipfile.ZipFile(apk_path, "r") as final_zf:
        packaged_entries = final_zf.namelist()

    apk_sha = hashlib.sha256(apk_path.read_bytes()).hexdigest()
    sign_ok = (not require_signed) or (binary_axml and zipaligned and signed)
    ok = (dry_run or compiled_native) and flpk_info["magic_ok"] and sign_ok
    final_error = compile_error
    if require_signed and not sign_ok:
        missing_msg = "; ".join(packaging_errors) if packaging_errors else (
            f"require_signed=True failed (binary_axml={binary_axml}, zipaligned={zipaligned}, signed={signed}); "
            "install Android SDK build-tools (aapt2, zipalign, apksigner) and JDK keytool or pass --keystore."
        )
        final_error = f"{final_error}; {missing_msg}" if final_error else missing_msg

    res: Dict[str, Any] = {
        "ok": ok,
        "target": "android-apk",
        "dry_run": dry_run,
        "require_signed": require_signed,
        "compiled_native": compiled_native,
        "shim_generated": shim_generated,
        "shim_path": shim_path_str,
        "sdk_available": sdk_info["ready"],
        "binary_axml": binary_axml,
        "axml_encoder": axml_encoder,
        "zipaligned": zipaligned,
        "signed": signed,
        "packaging_mode": packaging_mode,
        "staged_assets": staged_assets,
        "staged_packages": staged_packages,
        "staged_libs": staged_libs,
        "app_name": eff_name,
        "package_id": eff_pkg_id,
        "abi": abi,
        "staging_dir": str(staging_dir),
        "manifest_path": str(manifest_path),
        "flpk_path": flpk_info["path"],
        "flpk_sha256": flpk_info["sha256"],
        "apk_path": str(apk_path),
        "apk_sha256": apk_sha,
        "apk_entries": packaged_entries,
        "build_plan": str(plan_path),
    }
    if final_error:
        res["error"] = final_error
    return res


def package_ios_ipa(
    project_dir: Path,
    out_dir: Path,
    *,
    app_name: str = "",
    bundle_id: str = "",
    version: str = "",
    build_number: str = "1",
    min_ios: str = "15.0",
    entry: str = "",
    assets_dir: Optional[Path] = None,
    flpk_path: Optional[Path] = None,
    moltenvk_framework: Optional[Path] = None,
    sign_identity: str = "",
    require_signed: bool = False,
    dry_run: bool = False,
    root: Path = ROOT,
) -> Dict[str, Any]:
    """Stages, bundles `MoltenVK.framework`, signs (`codesign`), and packs an iOS `.ipa` package
    (`Payload/<App>.app/Info.plist`, `Frameworks/MoltenVK.framework`, `assets/assets.flpk`, #032)."""
    proj = project_dir.resolve()
    meta = _load_project_mobile_meta(proj)
    eff_name = app_name.strip() or meta["name"]
    eff_ver = version.strip() or meta["version"]
    eff_entry = entry.strip() or meta["entry"]
    exec_name = _sanitize_mobile_id(eff_name)
    eff_bundle_id = bundle_id.strip() or meta["bundle_id"] or f"com.flint.{exec_name}"

    out_root = out_dir.resolve()
    staging_dir = out_root / "ios-staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    app_bundle_dir = staging_dir / "Payload" / f"{exec_name}.app"
    (app_bundle_dir / "assets").mkdir(parents=True, exist_ok=True)
    (app_bundle_dir / "Frameworks").mkdir(parents=True, exist_ok=True)

    plist_bytes = render_ios_info_plist(
        bundle_id=eff_bundle_id,
        app_name=eff_name,
        executable_name=exec_name,
        version=eff_ver,
        build_number=build_number,
        min_ios=min_ios,
    )
    # Validate XML plist round-trip via stdlib plistlib
    parsed_plist = plistlib.loads(plist_bytes)
    assert parsed_plist["CFBundleIdentifier"] == eff_bundle_id
    plist_path = app_bundle_dir / "Info.plist"
    plist_path.write_bytes(plist_bytes)

    flpk_info = _bundle_mobile_flpk(
        app_bundle_dir / "assets" / "assets.flpk",
        project_dir=proj,
        assets_dir=assets_dir,
        flpk_override=flpk_path,
    )
    staged_assets, staged_packages = _stage_project_assets_and_packages(
        proj, app_bundle_dir / "assets", assets_dir=assets_dir
    )

    sdk_info = detect_ios_sdk()
    triple = "arm64-apple-ios"
    bin_path = app_bundle_dir / exec_name
    entry_path = Path(eff_entry) if Path(eff_entry).is_absolute() else (proj / eff_entry)
    compile_entry, shim_generated, shim_extra_inc = _generate_ios_entry_shim(entry_path, staging_dir, proj)
    shim_path_str = str(compile_entry) if shim_generated else ""
    kit_incs = collect_kit_include_paths(proj)
    cross_cmd = [
        "mojo",
        "build",
        str(compile_entry),
        "--target",
        triple,
        "-I",
        str(root / "src"),
        "-I",
        str(proj / "src"),
    ]
    if shim_extra_inc is not None and shim_extra_inc.resolve() != (proj / "src").resolve():
        cross_cmd.extend(["-I", str(shim_extra_inc)])
    for kit_inc in kit_incs:
        cross_cmd.extend(["-I", str(kit_inc)])
    cross_cmd.extend([
        "-O3",
        "--fp-mode",
        "contract=off",
        "--Werror",
        "-o",
        str(bin_path),
    ])

    compiled_native = False
    compile_error = ""
    if not dry_run:
        if not sdk_info["ready"]:
            compile_error = (
                "macOS Xcode iOS SDK (iphoneos) not found (run on macOS with Xcode or pass --dry-run to validate staging)."
            )
        else:
            mojo_bin, mojo_env = _resolve_mojo_for_pkg(root)
            if not mojo_bin:
                compile_error = "Mojo 1.3 compiler not found for iOS cross-compilation."
            elif not entry_path.is_file():
                compile_error = f"Entry source file not found: {entry_path}"
            else:
                real_cmd = [mojo_bin] + cross_cmd[1:]
                proc = subprocess.run(real_cmd, env=mojo_env, capture_output=True, text=True, check=False)
                if proc.returncode == 0 and bin_path.is_file():
                    compiled_native = True
                else:
                    compile_error = f"iOS cross-compile failed: {(proc.stderr or proc.stdout).strip()[:400]}"

    # Step 1: Discover and bundle `MoltenVK.framework` into `Payload/<App>.app/Frameworks/MoltenVK.framework`
    mvk_src_str = _find_moltenvk_framework(moltenvk_framework)
    moltenvk_bundled = False
    mvk_dest = app_bundle_dir / "Frameworks" / "MoltenVK.framework"
    packaging_errors: List[str] = []
    if mvk_src_str:
        mvk_src = Path(mvk_src_str)
        if mvk_src.is_dir():
            shutil.copytree(mvk_src, mvk_dest, dirs_exist_ok=True)
            moltenvk_bundled = True
        elif mvk_src.is_file():
            mvk_dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mvk_src, mvk_dest / mvk_src.name)
            moltenvk_bundled = True
    elif require_signed:
        packaging_errors.append(
            "MoltenVK.framework not found (set MOLTENVK_FRAMEWORK, VULKAN_SDK, or pass --moltenvk-framework)."
        )

    # Step 2: Code-sign bundled framework and `.app` bundle via `codesign` when available
    signed = False
    eff_sign_identity = sign_identity.strip() or "-"
    codesign_bin = str(sdk_info.get("codesign", ""))
    if codesign_bin:
        sign_failed = False
        if moltenvk_bundled:
            proc_fw = subprocess.run(
                [codesign_bin, "--force", "--sign", eff_sign_identity, str(mvk_dest)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc_fw.returncode != 0:
                sign_failed = True
                err_tail = (proc_fw.stderr or proc_fw.stdout).strip()[:300]
                packaging_errors.append(f"codesign MoltenVK.framework failed (rc={proc_fw.returncode}): {err_tail}")
        if not sign_failed:
            proc_app = subprocess.run(
                [codesign_bin, "--force", "--deep", "--sign", eff_sign_identity, str(app_bundle_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc_app.returncode == 0:
                signed = True
            else:
                err_tail = (proc_app.stderr or proc_app.stdout).strip()[:300]
                packaging_errors.append(f"codesign app bundle failed (rc={proc_app.returncode}): {err_tail}")
    elif require_signed:
        packaging_errors.append("Apple `codesign` tool not found on PATH (run on macOS with Xcode Command Line Tools).")

    packaging_mode = (
        "release_signed"
        if (signed and sign_identity.strip() and sign_identity.strip() != "-")
        else ("debug_signed" if signed else "staging_unsigned")
    )

    plan = {
        "target": "ios-ipa",
        "dry_run": dry_run,
        "require_signed": require_signed,
        "app_name": eff_name,
        "bundle_id": eff_bundle_id,
        "executable": exec_name,
        "version": eff_ver,
        "build_number": build_number,
        "min_ios": min_ios,
        "triple": triple,
        "frameworks": ["UIKit", "QuartzCore", "Metal", "CoreMotion", "AVFAudio", "GameController", "CoreHaptics", "MoltenVK"],
        "entry": str(entry_path),
        "compile_entry": str(compile_entry),
        "shim_generated": shim_generated,
        "shim_path": shim_path_str,
        "cross_compile_cmd": cross_cmd,
        "compiled_native": compiled_native,
        "moltenvk_bundled": moltenvk_bundled,
        "moltenvk_source": mvk_src_str,
        "signed": signed,
        "sign_identity": eff_sign_identity if signed else "",
        "packaging_mode": packaging_mode,
        "staged_assets": staged_assets,
        "staged_packages": staged_packages,
        "sdk": sdk_info,
        "flpk": flpk_info,
    }
    plan_path = staging_dir / "build-plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    ipa_path = out_root / f"{exec_name}.ipa"
    app_prefix = f"Payload/{exec_name}.app"
    packaged_entries: List[str] = []
    with zipfile.ZipFile(ipa_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(plist_path, arcname=f"{app_prefix}/Info.plist")
        packaged_entries.append(f"{app_prefix}/Info.plist")
        zf.write(
            app_bundle_dir / "assets" / "assets.flpk",
            arcname=f"{app_prefix}/assets/assets.flpk",
            compress_type=zipfile.ZIP_STORED,
        )
        packaged_entries.append(f"{app_prefix}/assets/assets.flpk")
        for rel in staged_assets:
            arc = f"{app_prefix}/assets/{rel}"
            zf.write(app_bundle_dir / "assets" / rel, arcname=arc)
            packaged_entries.append(arc)
        for rel in staged_packages:
            arc = f"{app_prefix}/assets/flint_packages/{rel}"
            zf.write(app_bundle_dir / "assets" / "flint_packages" / rel, arcname=arc)
            packaged_entries.append(arc)
        if moltenvk_bundled and mvk_dest.is_dir():
            for fw_file in sorted(mvk_dest.rglob("*")):
                if fw_file.is_file():
                    rel_fw = fw_file.relative_to(app_bundle_dir).as_posix()
                    arc_fw = f"{app_prefix}/{rel_fw}"
                    zf.write(fw_file, arcname=arc_fw)
                    packaged_entries.append(arc_fw)
        cs_dir = app_bundle_dir / "_CodeSignature"
        if cs_dir.is_dir():
            for cs_file in sorted(cs_dir.rglob("*")):
                if cs_file.is_file():
                    rel_cs = cs_file.relative_to(app_bundle_dir).as_posix()
                    arc_cs = f"{app_prefix}/{rel_cs}"
                    zf.write(cs_file, arcname=arc_cs)
                    packaged_entries.append(arc_cs)
        if bin_path.is_file():
            zf.write(bin_path, arcname=f"{app_prefix}/{exec_name}")
            packaged_entries.append(f"{app_prefix}/{exec_name}")
        else:
            zf.writestr(f"{app_prefix}/flint-build-plan.json", plan_path.read_text(encoding="utf-8"))
            packaged_entries.append(f"{app_prefix}/flint-build-plan.json")

    ipa_sha = hashlib.sha256(ipa_path.read_bytes()).hexdigest()
    sign_ok = (not require_signed) or (signed and moltenvk_bundled)
    ok = (dry_run or compiled_native) and flpk_info["magic_ok"] and sign_ok
    final_error = compile_error
    if require_signed and not sign_ok:
        missing_msg = "; ".join(packaging_errors) if packaging_errors else (
            f"require_signed=True failed (moltenvk_bundled={moltenvk_bundled}, signed={signed}); "
            "provide MoltenVK.framework and macOS codesign."
        )
        final_error = f"{final_error}; {missing_msg}" if final_error else missing_msg

    res: Dict[str, Any] = {
        "ok": ok,
        "target": "ios-ipa",
        "dry_run": dry_run,
        "require_signed": require_signed,
        "compiled_native": compiled_native,
        "shim_generated": shim_generated,
        "shim_path": shim_path_str,
        "sdk_available": sdk_info["ready"],
        "moltenvk_bundled": moltenvk_bundled,
        "moltenvk_source": mvk_src_str,
        "signed": signed,
        "sign_identity": eff_sign_identity if signed else "",
        "packaging_mode": packaging_mode,
        "staged_assets": staged_assets,
        "staged_packages": staged_packages,
        "app_name": eff_name,
        "bundle_id": eff_bundle_id,
        "staging_dir": str(staging_dir),
        "plist_path": str(plist_path),
        "flpk_path": flpk_info["path"],
        "flpk_sha256": flpk_info["sha256"],
        "ipa_path": str(ipa_path),
        "ipa_sha256": ipa_sha,
        "ipa_entries": packaged_entries,
        "build_plan": str(plan_path),
    }
    if final_error:
        res["error"] = final_error
    return res


# ---------------------------------------------------------------------------
# CLI Entrypoint (`flint pkg <add|remove|update|search|verify>`)
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="flint pkg",
        description="Pure-Mojo decentralized package registry, SHA-256 lockfile & zero-C-dep verifier.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="Search seeded official flint-kits or a decentralized registry.")
    p_search.add_argument("query", nargs="?", default="", help="Optional keyword filter.")
    p_search.add_argument("--registry", type=Path, default=None, help="Optional local JSON registry index.")
    p_search.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_add = sub.add_parser("add", help="Install a kit/package and update flint-pkg.toml + flint-lock.toml.")
    p_add.add_argument("spec", help="Kit name (e.g. kit-stylized-shaders), path:<dir>, or git+<url>[@ref].")
    p_add.add_argument("--project", "-p", type=Path, default=Path("."), help="Target project directory.")
    p_add.add_argument("--registry", type=Path, default=None, help="Optional local JSON registry index.")
    p_add.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_rm = sub.add_parser("remove", help="Remove an installed package and update flint-lock.toml.")
    p_rm.add_argument("name", help="Installed package name.")
    p_rm.add_argument("--project", "-p", type=Path, default=Path("."), help="Target project directory.")
    p_rm.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_up = sub.add_parser("update", help="Re-resolve packages and refresh SHA-256 flint-lock.toml.")
    p_up.add_argument("name", nargs="?", default="", help="Optional single package name to update.")
    p_up.add_argument("--project", "-p", type=Path, default=Path("."), help="Target project directory.")
    p_up.add_argument("--registry", type=Path, default=None, help="Optional local JSON registry index.")
    p_up.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_ver = sub.add_parser("verify", help="Verify SHA-256 lockfile, zero-C-deps, and --Werror compilation.")
    p_ver.add_argument("name", nargs="?", default="", help="Optional single package name to verify.")
    p_ver.add_argument("--project", "-p", type=Path, default=Path("."), help="Target project directory.")
    p_ver.add_argument("--skip-compile", action="store_true", help="Skip mojo build --Werror compile check.")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_apk = sub.add_parser("android-apk", help="Stage/build an Android APK bundle with AndroidManifest.xml & .flpk assets.")
    p_apk.add_argument("--project", "-p", type=Path, default=Path("."), help="Target project directory.")
    p_apk.add_argument("--out", "-o", type=Path, default=None, help="Output directory (default: <project>/build/android-apk).")
    p_apk.add_argument("--name", default="", help="Override application display name.")
    p_apk.add_argument("--package-id", default="", help="Android package ID (e.g. com.example.game).")
    p_apk.add_argument("--version", default="", help="Version name (e.g. 1.0.0).")
    p_apk.add_argument("--version-code", type=int, default=1, help="Android integer versionCode.")
    p_apk.add_argument("--min-sdk", type=int, default=26, help="Android minSdkVersion (default 26).")
    p_apk.add_argument("--target-sdk", type=int, default=34, help="Android targetSdkVersion (default 34).")
    p_apk.add_argument("--abi", default="arm64-v8a", help="Android native ABI (default arm64-v8a).")
    p_apk.add_argument("--entry", default="", help="Entry .mojo file override.")
    p_apk.add_argument("--assets", type=Path, default=None, help="Loose assets directory.")
    p_apk.add_argument("--flpk", type=Path, default=None, help="Prebuilt .flpk asset pack path.")
    p_apk.add_argument("--keystore", type=Path, default=None, help="Android signing keystore (.jks/.keystore) for release signing.")
    p_apk.add_argument("--ks-pass", default="", help="Android keystore password (defaults to 'android' for debug keystore).")
    p_apk.add_argument("--ks-key-alias", default="", help="Key alias inside the Android keystore.")
    p_apk.add_argument("--require-signed", action="store_true", help="Fail closed unless binary AXML, zipalign -p 4, and apksigner sign all succeed.")
    p_apk.add_argument("--dry-run", action="store_true", help="Stage & validate AndroidManifest.xml/.flpk/.apk without NDK.")
    p_apk.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_ipa = sub.add_parser("ios-ipa", help="Stage/build an iOS IPA bundle with Info.plist & .flpk assets.")
    p_ipa.add_argument("--project", "-p", type=Path, default=Path("."), help="Target project directory.")
    p_ipa.add_argument("--out", "-o", type=Path, default=None, help="Output directory (default: <project>/build/ios-ipa).")
    p_ipa.add_argument("--name", default="", help="Override application display name.")
    p_ipa.add_argument("--bundle-id", default="", help="iOS CFBundleIdentifier (e.g. com.example.game).")
    p_ipa.add_argument("--version", default="", help="CFBundleShortVersionString (e.g. 1.0.0).")
    p_ipa.add_argument("--build-number", default="1", help="CFBundleVersion build number.")
    p_ipa.add_argument("--min-ios", default="15.0", help="MinimumOSVersion (default 15.0).")
    p_ipa.add_argument("--entry", default="", help="Entry .mojo file override.")
    p_ipa.add_argument("--assets", type=Path, default=None, help="Loose assets directory.")
    p_ipa.add_argument("--flpk", type=Path, default=None, help="Prebuilt .flpk asset pack path.")
    p_ipa.add_argument("--moltenvk-framework", type=Path, default=None, help="Path to MoltenVK.framework or MoltenVK.xcframework.")
    p_ipa.add_argument("--sign-identity", default="", help="Apple codesign identity (default '-' ad-hoc when codesign is available).")
    p_ipa.add_argument("--require-signed", action="store_true", help="Fail closed unless MoltenVK.framework is bundled and codesign succeeds.")
    p_ipa.add_argument("--dry-run", action="store_true", help="Stage & validate Info.plist/.flpk/.ipa without Xcode SDK.")
    p_ipa.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_fin = sub.add_parser("finalize-kit", help="Ensure plugin-kit flint-pkg.toml has entry/[exports] and plugin.mojo has kit_verify_self().")
    p_fin.add_argument("project", type=Path, nargs="?", default=Path("."), help="Target plugin-kit directory.")
    p_fin.add_argument("--json", action="store_true", help="Emit JSON output.")

    args = p.parse_args(argv)
    try:
        if args.command == "finalize-kit":
            rep = ensure_plugin_kit_scaffold(args.project)
            if args.json:
                print(json.dumps(rep, indent=2))
            else:
                print(f"[flint pkg] finalize-kit ok={rep['ok']} entry={rep.get('entry', '')}")
            return 0 if rep["ok"] else 1

        if args.command == "search":
            hits = search_packages(args.query, registry_path=args.registry)
            if args.json:
                print(json.dumps({"ok": True, "count": len(hits), "packages": hits}, indent=2))
            else:
                for h in hits:
                    print(f"  {h['name']:<26} v{h['version']:<7} [zero-C] {h['description']}")
            return 0

        if args.command == "add":
            rep = pkg_add(args.project, args.spec, registry_path=args.registry)
            if args.json:
                print(json.dumps(rep, indent=2))
            else:
                pkg = rep["package"]
                print(f"[flint pkg] Added {pkg['name']}@{pkg['version']} (sha256={pkg['sha256'][:16]}...)")
            return 0

        if args.command == "remove":
            rep = pkg_remove(args.project, args.name)
            if args.json:
                print(json.dumps(rep, indent=2))
            else:
                print(f"[flint pkg] Removed {args.name} (remaining={rep['remaining']})")
            return 0 if rep["ok"] else 1

        if args.command == "update":
            rep = pkg_update(args.project, args.name, registry_path=args.registry)
            if args.json:
                print(json.dumps(rep, indent=2))
            else:
                print(f"[flint pkg] Updated {rep['updated_count']} package(s) -> {rep['lockfile']}")
            return 0

        if args.command == "verify":
            rep = pkg_verify(args.project, name=args.name, compile_werror=not args.skip_compile)
            if args.json:
                print(json.dumps(rep, indent=2))
            else:
                for r in rep.get("results", []):
                    tag = "PASS" if r["ok"] else "FAIL"
                    print(f"  [{tag}] {r['name']}@{r['version']} sha256={r['sha256_ok']} zero_c={r['zero_c_deps_ok']} werror={r['werror_compile_ok']}")
                    for e in r.get("errors", []):
                        print(f"        ! {e}")
            return 0 if rep["ok"] else 1

        if args.command == "android-apk":
            out_dir = args.out if args.out is not None else (args.project / "build" / "android-apk")
            rep = package_android_apk(
                args.project,
                out_dir,
                app_name=args.name,
                package_id=args.package_id,
                version=args.version,
                version_code=args.version_code,
                min_sdk=args.min_sdk,
                target_sdk=args.target_sdk,
                abi=args.abi,
                entry=args.entry,
                assets_dir=args.assets,
                flpk_path=args.flpk,
                keystore=args.keystore,
                ks_pass=args.ks_pass,
                ks_key_alias=args.ks_key_alias,
                require_signed=args.require_signed,
                dry_run=args.dry_run,
            )
            if args.json:
                print(json.dumps(rep, indent=2))
            else:
                tag = "DRY-RUN OK" if rep["dry_run"] and rep["ok"] else ("OK" if rep["ok"] else "FAILED")
                print(f"[flint pkg android-apk] {tag}: {rep['apk_path']} (pkg={rep['package_id']}, sha256={rep['apk_sha256'][:16]}...)")
                if rep.get("error"):
                    sys.stderr.write(f"[flint pkg android-apk] {rep['error']}\n")
            return 0 if rep["ok"] else 1

        if args.command == "ios-ipa":
            out_dir = args.out if args.out is not None else (args.project / "build" / "ios-ipa")
            rep = package_ios_ipa(
                args.project,
                out_dir,
                app_name=args.name,
                bundle_id=args.bundle_id,
                version=args.version,
                build_number=args.build_number,
                min_ios=args.min_ios,
                entry=args.entry,
                assets_dir=args.assets,
                flpk_path=args.flpk,
                moltenvk_framework=args.moltenvk_framework,
                sign_identity=args.sign_identity,
                require_signed=args.require_signed,
                dry_run=args.dry_run,
            )
            if args.json:
                print(json.dumps(rep, indent=2))
            else:
                tag = "DRY-RUN OK" if rep["dry_run"] and rep["ok"] else ("OK" if rep["ok"] else "FAILED")
                print(f"[flint pkg ios-ipa] {tag}: {rep['ipa_path']} (bundle={rep['bundle_id']}, sha256={rep['ipa_sha256'][:16]}...)")
                if rep.get("error"):
                    sys.stderr.write(f"[flint pkg ios-ipa] {rep['error']}\n")
            return 0 if rep["ok"] else 1
    except Exception as exc:
        sys.stderr.write(f"[flint pkg] ERROR: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
