#!/usr/bin/env python3
"""Auto-generator and CI parity checker for `Stage3D` <-> `guest.mojo` / `_bridge.mojo` / `host.mojo`.

Eliminates manual bridge drift between `src/flint/sketch/stage.mojo` and the hot-reload C-ABI
boundary (`_bridge.mojo`, `guest.mojo`, `host.mojo`) and enforces native `BehaviorScene` parity
in `src/flint/sketch/behavior.mojo`.

Usage:
  python3 tools/gen_sketch_bridge.py --check [--json]
  python3 tools/gen_sketch_bridge.py --write
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent

STAGE_PATH = ROOT / "src" / "flint" / "sketch" / "stage.mojo"
GUEST_PATH = ROOT / "src" / "flint" / "sketch" / "guest.mojo"
BRIDGE_PATH = ROOT / "src" / "flint" / "sketch" / "_bridge.mojo"
HOST_PATH = ROOT / "src" / "flint" / "sketch" / "host.mojo"
BEHAVIOR_PATH = ROOT / "src" / "flint" / "sketch" / "behavior.mojo"
BROWSER_PATH = ROOT / "src" / "flint" / "sketch" / "browser.mojo"
OBJECTS_PATH = ROOT / "src" / "flint" / "sketch" / "objects.mojo"
KITS_DIR = ROOT / "src" / "flint" / "sketch" / "kits"

BEGIN_MARKER = "# BEGIN GENERATED SKETCH BRIDGE V6 (tools/gen_sketch_bridge.py)"
END_MARKER = "# END GENERATED SKETCH BRIDGE V6"

# Lightweight POD/String/Vec3/NativeMesh/StageMaterial Stage3D methods auto-generated on
# `guest.Stage3D` across `_bridge.mojo`, `guest.mojo`, and `host.mojo`.
V6_BRIDGED_METHODS: Tuple[str, ...] = (
    "set_hdri",
    "set_clouds",
    "set_path_tracer",
    "add_3dtiles_tileset",
    "add_virtual_mesh",
    "streaming_stats",
    "streaming_loaded_mesh_ids",
    "resident_cluster_ids",
    "resident_tile_uris",
    "clear",
    "set_cdl_grade",
    "set_lut3d_preset",
    "clear_lut3d",
    "export_flscn",
    "export_web_tweaks_json",
    "enable_audio",
    "play_cycles",
    "set_room_convolution",
    "hotswap_surface_shader_spirv",
    "set_surface_shader_params",
    "set_surface_shader_params_by_id",
    "clear_foliage_field",
    "add_splat_mesh",
    "capture_turntable_gif",
    "submit_impostor_visbuffer",
)

# Heavy domain Stage3D methods extracted into opt-in `src/flint/sketch/kits/<kit>.mojo` modules
# so `guest.mojo` stays free of physics/WFC/SDF/3DGS/foliage/shader-transpile imports (#104).
KIT_BRIDGED_METHODS: Dict[str, str] = {
    "add_sdf": "procedural",
    "add_terrain_field": "procedural",
    "add_wfc_settlement": "procedural",
    "add_wfc_settlement_on_terrain": "procedural",
    "add_world_recipe": "procedural",
    "add_cloth": "physics",
    "update_cloth": "physics",
    "add_rope": "physics",
    "update_rope": "physics",
    "add_xpbd_cloth": "physics",
    "update_xpbd_cloth": "physics",
    "add_xpbd_rope": "physics",
    "update_xpbd_rope": "physics",
    "add_image_effect": "render",
    "set_stylized_lookdev": "render",
    "add_gaussian_splats": "render",
    "set_foliage_field": "ecology",
    "update_foliage_tramples": "ecology",
    "bind_foliage_to_terrain_field": "ecology",
    "scatter_biome": "ecology",
}

FORBIDDEN_GUEST_HEAVY_IMPORTS: Tuple[str, ...] = (
    "flint.physics.plugin",
    "flint.procedural.biome_scatter",
    "flint.procedural.grammar_wfc",
    "flint.procedural.sdf",
    "flint.procedural.terrain_graph",
    "flint.procedural.weathering",
    "flint.procedural.world_recipe",
    "flint.render.aaa_3dgs",
    "flint.render.aaa_foliage_field",
    "flint.render.shader_transpile",
    "flint.render.sketch_effects",
)

# Host-only Stage3D methods that intentionally stay out of lightweight `.so` guests because they
# take or return heavy engine/ECS/procedural/renderer-internal types (documented with rationale).
# Adding any NEW public method to `Stage3D` without either bridging it or documenting it here
# immediately fails `--check`.
HOST_ONLY_STAGE3D_METHODS: Dict[str, str] = {
    "add_normal_decal": "Takes engine-internal DecalNormalBlendDesc from flint.render.decal",
    "area_light": "Native softbox light for the Vulkan path tracer (no guest bridge yet)",
    "capture_ab_comparison": "Host framebuffer pixel buffer comparison helper",
    "capture_pixels": "Host GPU readback returning raw full-frame pixel array",
    "clear_area_lights": "Clears the native softbox lights added by area_light",
    "entity_of": "Returns raw ECS Entity (guest exposes entity_of_raw -> UInt64)",
    "handle_for": "Takes raw ECS Entity handle (host-side ECS lookup)",
    "latest_audio_telemetry": "Returns AudioReactiveTelemetry from audio subsystem",
    "pick_3dtiles_feature_at": "Host-side 3D Tiles 1.1 _BATCHID/BatchTable feature pick returning TileFeaturePickHit",
    "set_audio_telemetry": "Takes AudioReactiveTelemetry from audio subsystem",
    "set_biome_weather": "Takes BiomeWeatherState from audio/weather subsystem",
    "set_lut3d": "Takes CubeLut3D volume buffer (guests use set_lut3d_preset)",
    "sync_audio_telemetry": "Takes host AudioServer reference",
    "tweaks": "Returns direct ref[self] TweakPanel (guests use tweak_* methods)",
}


def extract_struct_public_methods(path: Path, struct_name: str = "Stage3D") -> List[str]:
    """Extracts ordered public `def` method names from `struct <struct_name>`."""
    text = path.read_text(encoding="utf-8")
    m = re.search(
        rf"^struct {re.escape(struct_name)}\b[^\n]*:\n(.*?)(?=\n(?:struct |def |comptime )|\Z)",
        text,
        re.M | re.S,
    )
    if not m:
        return []
    body = m.group(1)
    methods = re.findall(r"^[ \t]+def[ \t]+([A-Za-z0-9_]+)[ \t]*\(", body, re.M)
    seen: Set[str] = set()
    out: List[str] = []
    for name in methods:
        if not name.startswith("_") and name not in seen:
            seen.add(name)
            out.append(name)
    return out


# Pre-existing legacy default mismatch in `guest.mojo` tracked explicitly until regenerated via `--write`.
# Any other parameter or default-argument drift between `stage.mojo` and `guest.mojo` fails `--check`.
KNOWN_DEFAULT_DRIFT_ALLOWLIST: Dict[Tuple[str, str], Tuple[str, str]] = {}


def _split_top_level_params(params_raw: str) -> List[str]:
    params: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in params_raw:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            tok = "".join(cur).strip()
            if tok:
                params.append(tok)
            cur = []
        else:
            cur.append(ch)
    tok = "".join(cur).strip()
    if tok:
        params.append(tok)
    return params


def _normalize_default_expr(expr: str) -> str:
    s = re.sub(r"\s+", " ", expr).strip()
    # Normalize `Float32(1.0)` vs `1.0` when written identically after stripping spaces around parens.
    s = re.sub(r"\s*\(\s*", "(", s)
    s = re.sub(r"\s*\)\s*", ")", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return s


def extract_struct_method_signatures(
    path: Path, struct_name: str = "Stage3D"
) -> Dict[str, List[List[Tuple[str, Optional[str]]]]]:
    """Extracts `{method_name: [[(param_name, default_expr_or_None), ...], ...]}` for overloads."""
    text = path.read_text(encoding="utf-8")
    m = re.search(
        rf"^struct {re.escape(struct_name)}\b[^\n]*:\n(.*?)(?=\n(?:struct |def |comptime )|\Z)",
        text,
        re.M | re.S,
    )
    if not m:
        return {}
    body = m.group(1)
    sigs: Dict[str, List[List[Tuple[str, Optional[str]]]]] = {}
    for m_def in re.finditer(r"^[ \t]+def[ \t]+([A-Za-z0-9_]+)[ \t]*\((.*?)\)", body, re.M | re.S):
        name = m_def.group(1)
        if name.startswith("_"):
            continue
        parsed: List[Tuple[str, Optional[str]]] = []
        for raw_p in _split_top_level_params(m_def.group(2)):
            p = re.sub(r"\s+", " ", raw_p).strip()
            if p in ("self", "mut self", "var self", "out self", "/", "*") or p.startswith("self:"):
                continue
            if "=" in p:
                lhs, rhs = p.split("=", 1)
                pname = lhs.split(":", 1)[0].strip().split()[-1]
                parsed.append((pname, _normalize_default_expr(rhs)))
            else:
                pname = p.split(":", 1)[0].strip().split()[-1]
                parsed.append((pname, None))
        sigs.setdefault(name, []).append(parsed)
    return sigs


def extract_kit_function_signatures(
    kits_dir: Path,
) -> Dict[str, List[List[Tuple[str, Optional[str]]]]]:
    """Extracts top-level public `def` signatures from `src/flint/sketch/kits/*.mojo` (skipping leading `stage` param)."""
    sigs: Dict[str, List[List[Tuple[str, Optional[str]]]]] = {}
    if not kits_dir.exists():
        return sigs
    for mod_path in sorted(kits_dir.glob("*.mojo")):
        if mod_path.name == "__init__.mojo":
            continue
        text = mod_path.read_text(encoding="utf-8")
        for m_def in re.finditer(r"^def[ \t]+([A-Za-z0-9_]+)[ \t]*\((.*?)\)", text, re.M | re.S):
            name = m_def.group(1)
            if name.startswith("_"):
                continue
            parsed: List[Tuple[str, Optional[str]]] = []
            raw_params = _split_top_level_params(m_def.group(2))
            for idx, raw_p in enumerate(raw_params):
                p = re.sub(r"\s+", " ", raw_p).strip()
                if p in ("/", "*"):
                    continue
                if "=" in p:
                    lhs, rhs = p.split("=", 1)
                    pname = lhs.split(":", 1)[0].strip().split()[-1]
                    if idx == 0 and pname == "stage":
                        continue
                    parsed.append((pname, _normalize_default_expr(rhs)))
                else:
                    pname = p.split(":", 1)[0].strip().split()[-1]
                    if idx == 0 and pname == "stage":
                        continue
                    parsed.append((pname, None))
            sigs.setdefault(name, []).append(parsed)
    return sigs


def check_default_arg_parity(
    stage_path: Path, guest_path: Path, kits_dir: Optional[Path] = None
) -> Tuple[List[str], List[str]]:
    """Checks parameter-name and default-argument parity for every shared `Stage3D` method
    across both `guest.mojo` and `flint.sketch.kits.*`.

    Returns `(errors, allowlisted_notes)`.
    """
    stage_sigs = extract_struct_method_signatures(stage_path, "Stage3D")
    guest_sigs = extract_struct_method_signatures(guest_path, "Stage3D")
    kit_sigs = extract_kit_function_signatures(kits_dir if kits_dir is not None else stage_path.parent / "kits")
    combined_sigs: Dict[str, List[List[Tuple[str, Optional[str]]]]] = dict(guest_sigs)
    for k, v in kit_sigs.items():
        if k not in combined_sigs:
            combined_sigs[k] = v
    errors: List[str] = []
    notes: List[str] = []

    for name in sorted(set(stage_sigs) & set(combined_sigs)):
        s_overloads = stage_sigs[name]
        g_overloads = combined_sigs[name]
        if len(s_overloads) != len(g_overloads):
            errors.append(
                f"{name}: overload count mismatch (stage={len(s_overloads)}, guest/kit={len(g_overloads)})"
            )
            continue
        for ov_idx, (s_params, g_params) in enumerate(zip(s_overloads, g_overloads)):
            if len(s_params) != len(g_params):
                errors.append(
                    f"{name}[{ov_idx}]: parameter count mismatch (stage={len(s_params)}, guest/kit={len(g_params)})"
                )
                continue
            for (sp_name, sp_def), (gp_name, gp_def) in zip(s_params, g_params):
                if sp_name != gp_name:
                    errors.append(f"{name}: parameter name mismatch (stage='{sp_name}', guest/kit='{gp_name}')")
                    continue
                if sp_def != gp_def:
                    allowed = KNOWN_DEFAULT_DRIFT_ALLOWLIST.get((name, sp_name))
                    if allowed is not None and allowed == (sp_def, gp_def):
                        notes.append(f"{name}.{sp_name}: tracked legacy default drift (stage={sp_def}, guest/kit={gp_def})")
                    else:
                        errors.append(
                            f"{name}.{sp_name}: default argument mismatch (stage={sp_def!r}, guest/kit={gp_def!r})"
                        )
    return errors, notes


def render_bridge_block() -> str:
    return f"""{BEGIN_MARKER}
@fieldwise_init
struct GuestStreamingStats(Copyable, ImplicitlyCopyable, Movable):
    \"\"\"POD mirror of `StageStreamingStats` returned across `SketchHostBridgeV6Ext`.\"\"\"

    var tileset_count: Int
    var virtual_mesh_count: Int
    var resident_tile_count: Int
    var resident_cluster_count: Int
    var total_tile_loads: Int
    var total_tile_evictions: Int
    var total_cluster_loads: Int
    var total_cluster_evictions: Int
    var bytes_resident: Int
    var active_draw_meshes: Int
    var last_cut_frame: Int

    def __init__(out self):
        self.tileset_count = 0
        self.virtual_mesh_count = 0
        self.resident_tile_count = 0
        self.resident_cluster_count = 0
        self.total_tile_loads = 0
        self.total_tile_evictions = 0
        self.total_cluster_loads = 0
        self.total_cluster_evictions = 0
        self.bytes_resident = 0
        self.active_draw_meshes = 0
        self.last_cut_frame = 0


@fieldwise_init
struct GuestStylizedLookdevDesc(Copyable, ImplicitlyCopyable, Movable):
    \"\"\"POD mirror of `StylizedLookdevConfig` passed across `SketchHostBridgeV6Ext`.\"\"\"

    var flags: UInt32
    var ink_color: Vec3
    var ink_thickness_px: Float32
    var ink_depth_thresh: Float32
    var ink_normal_thresh: Float32
    var ink_strength: Float32
    var ink_use_visbuffer_id: Int32
    var kuwahara_radius_px: Int
    var kuwahara_anisotropy: Float32
    var kuwahara_sharpness: Float32
    var kuwahara_strength: Float32
    var hatch_density: Float32
    var hatch_strength: Float32
    var halftone_dot_scale: Float32
    var halftone_strength: Float32
    var paper_tint: Vec3
    var lut_slot: Int
    var lut_intensity: Float32


@fieldwise_init
struct GuestTurntableConfig(Copyable, ImplicitlyCopyable, Movable):
    \"\"\"POD mirror of `TurntableConfig` for lightweight guest `.so` sketches.\"\"\"

    var frame_count: Int
    var fps: Int
    var target: Vec3
    var radius: Float32
    var elevation_rad: Float32
    var start_yaw_rad: Float32
    var sweep_rad: Float32
    var fov_deg: Float32
    var near_z: Float32
    var far_z: Float32
    var exposure: Float32
    var step_dt: Float32

    @staticmethod
    def default(
        frame_count: Int = 24,
        fps: Int = 12,
        target: Vec3 = Vec3(0.0, 0.0, 0.0),
        radius: Float32 = 4.0,
        elevation_rad: Float32 = 0.35,
    ) -> GuestTurntableConfig:
        var safe_frames = frame_count if frame_count >= 1 else 1
        var safe_fps = fps if fps >= 1 else 1
        if safe_fps > 60:
            safe_fps = 60
        return GuestTurntableConfig(
            frame_count=safe_frames,
            fps=safe_fps,
            target=target,
            radius=radius if radius >= Float32(0.1) else Float32(0.1),
            elevation_rad=elevation_rad,
            start_yaw_rad=Float32(0.0),
            sweep_rad=Float32(6.283185307179586),
            fov_deg=Float32(45.0),
            near_z=Float32(0.05),
            far_z=Float32(500.0),
            exposure=Float32(1.0),
            step_dt=Float32(1.0) / Float32(safe_fps),
        )


@fieldwise_init
struct SketchHostBridgeV6Ext(Copyable, ImplicitlyCopyable, Movable):
    \"\"\"Auto-generated v6/v7 C-ABI vtable extension closing Stage3D <-> guest parity gaps.\"\"\"

    var set_hdri: def(Int, Pointer[UInt8, ImmAnyOrigin], Int, Float32, Float32, Int32) thin abi("C") -> Int32
    var set_clouds: def(Int, Float32, Vec3, Float32) thin abi("C") -> Int32
    var set_path_tracer: def(Int, Int32, Int, Int, Float32, Float32, Float32) thin abi("C") -> Int32
    var add_3dtiles_tileset: def(Int, Pointer[UInt8, ImmAnyOrigin], Int, Float32, Int) thin abi("C") -> Int
    var add_virtual_mesh: def(Int, Pointer[UInt8, ImmAnyOrigin], Int, Int, Float32) thin abi("C") -> Int
    var streaming_stats: def(Int, Pointer[GuestStreamingStats, MutAnyOrigin]) thin abi("C") -> None
    var streaming_loaded_mesh_ids: def(Int, Pointer[Int, MutAnyOrigin], Int) thin abi("C") -> Int
    var resident_cluster_ids: def(Int, Int, Pointer[Int, MutAnyOrigin], Int) thin abi("C") -> Int
    var resident_tile_uris: def(Int, Int, Pointer[UInt8, MutAnyOrigin], Int) thin abi("C") -> Int
    var clear: def(Int) thin abi("C") -> None
    var set_cdl_grade: def(Int, Vec3, Vec3, Vec3, Int32) thin abi("C") -> None
    var set_lut3d_preset: def(Int, Pointer[UInt8, ImmAnyOrigin], Int, Float32) thin abi("C") -> Int
    var clear_lut3d: def(Int) thin abi("C") -> None
    var export_flscn: def(Int, Pointer[UInt8, ImmAnyOrigin], Int) thin abi("C") -> Int32
    var export_web_tweaks_json: def(Int, Pointer[UInt8, MutAnyOrigin], Int) thin abi("C") -> Int
    var enable_audio: def(Int, Int32, Int, Int) thin abi("C") -> Int32
    var play_cycles: def(Int, Pointer[UInt8, ImmAnyOrigin], Int, Float32, Int) thin abi("C") -> Int
    var set_room_convolution: def(Int, Float32, Float32, Float32) thin abi("C") -> Int32
    var hotswap_surface_shader_spirv: def(
        Int,
        Pointer[UInt8, ImmAnyOrigin],
        Int,
        Int,
        Pointer[UInt32, ImmAnyOrigin],
        Int,
        Pointer[UInt32, ImmAnyOrigin],
        Int,
    ) thin abi("C") -> Int32
    var set_surface_shader_params_by_id: def(Int, Int, Pointer[Float32, ImmAnyOrigin]) thin abi("C") -> Int32
    var set_foliage_field: def(
        Int,
        Pointer[UInt32, ImmAnyOrigin],
        Int,
        Pointer[UInt32, ImmAnyOrigin],
        Int,
        Optional[Pointer[UInt32, ImmAnyOrigin]],
        Pointer[UInt32, ImmAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var update_foliage_tramples: def(
        Int,
        Optional[Pointer[UInt32, ImmAnyOrigin]],
        Pointer[UInt32, ImmAnyOrigin],
        Int,
    ) thin abi("C") -> None
    var clear_foliage_field: def(Int) thin abi("C") -> None
    var add_splat_mesh: def(
        Int,
        Pointer[GuestMeshSpan, MutAnyOrigin],
        Pointer[UInt32, ImmAnyOrigin],
        Int,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Vec3,
        Vec3,
        Vec3,
        Int,
        Int32,
        Pointer[UInt8, ImmAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var set_stylized_lookdev: def(
        Int,
        Pointer[GuestStylizedLookdevDesc, ImmAnyOrigin],
        Pointer[UInt8, ImmAnyOrigin],
        Int,
    ) thin abi("C") -> None
    var capture_turntable_gif: def(
        Int,
        Pointer[UInt8, ImmAnyOrigin],
        Int,
        Pointer[GuestTurntableConfig, ImmAnyOrigin],
        Pointer[UInt8, ImmAnyOrigin],
        Int,
    ) thin abi("C") -> Int32
    var add_tearable_cloth: def(
        Int,
        Pointer[UInt8, ImmAnyOrigin],
        Int,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Int,
        Int32,
        Pointer[UInt8, ImmAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var update_tearable_cloth: def(
        Int,
        Int,
        Pointer[UInt8, ImmAnyOrigin],
        Int,
    ) thin abi("C") -> Int32
    var add_tearable_rope: def(
        Int,
        Pointer[UInt8, ImmAnyOrigin],
        Int,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Int,
        Int,
        Int32,
        Pointer[UInt8, ImmAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var update_tearable_rope: def(
        Int,
        Int,
        Pointer[UInt8, ImmAnyOrigin],
        Int,
        Int,
    ) thin abi("C") -> Int32
    var submit_impostor_visbuffer: def(
        Int,
        Pointer[Mat4, ImmAnyOrigin],
        Int,
        Float32,
        Int,
        Pointer[UInt32, ImmAnyOrigin],
        Int,
        Pointer[UInt32, ImmAnyOrigin],
        Int,
        Pointer[UInt32, ImmAnyOrigin],
        Int,
        Int,
        Vec3,
        Int,
    ) thin abi("C") -> Int
    var add_world_recipe: def(
        Int,
        Int,
        Int,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Vec3,
    ) thin abi("C") -> Int32
{END_MARKER}"""


def render_guest_block() -> str:
    return f"""    {BEGIN_MARKER}
    def set_hdri(
        mut self,
        path: String,
        rotation_deg: Float32 = 0.0,
        intensity: Float32 = 1.0,
        show_background: Bool = True,
    ) -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(path)
        var ok = self._bridge()[unsafe_offset=0].v6_ext.set_hdri(
            self._host_ctx, sp[0], sp[1], rotation_deg, intensity, Int32(1) if show_background else Int32(0)
        ) != 0
        keep(path)
        return ok

    def set_clouds(
        mut self,
        coverage: Float32,
        wind_velocity: Vec3 = Vec3(12.0, 0.0, 4.0),
        altitude_km: Float32 = 1.8,
    ) -> Bool:
        if not self._valid():
            return False
        return (
            self._bridge()[unsafe_offset=0].v6_ext.set_clouds(
                self._host_ctx, coverage, wind_velocity, altitude_km
            )
            != 0
        )

    def set_path_tracer(
        mut self,
        enabled: Bool,
        samples_per_pixel: Int = 16,
        max_bounces: Int = 4,
        aperture_fstop: Float32 = 2.8,
        focus_distance_m: Float32 = 10.0,
        shutter_seconds: Float32 = 0.02,
    ) -> Bool:
        if not self._valid():
            return False
        return (
            self._bridge()[unsafe_offset=0].v6_ext.set_path_tracer(
                self._host_ctx,
                Int32(1) if enabled else Int32(0),
                samples_per_pixel,
                max_bounces,
                aperture_fstop,
                focus_distance_m,
                shutter_seconds,
            )
            != 0
        )

    def add_3dtiles_tileset(
        mut self,
        tileset_path: String,
        sse_threshold_px: Float32 = 16.0,
        max_resident_tiles: Int = 32,
    ) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(tileset_path)
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_3dtiles_tileset(
            self._host_ctx, sp[0], sp[1], sse_threshold_px, max_resident_tiles
        )
        keep(tileset_path)
        return h

    def add_virtual_mesh(
        mut self,
        flvm_path: String,
        budget_bytes: Int = 64 * 1024 * 1024,
        error_threshold_px: Float32 = 2.0,
    ) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(flvm_path)
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_virtual_mesh(
            self._host_ctx, sp[0], sp[1], budget_bytes, error_threshold_px
        )
        keep(flvm_path)
        return h

    def streaming_stats(self) -> GuestStreamingStats:
        var out = GuestStreamingStats()
        if not self._valid():
            return out
        self._bridge()[unsafe_offset=0].v6_ext.streaming_stats(
            self._host_ctx, Pointer[GuestStreamingStats, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=out)))
        )
        return out

    def streaming_loaded_mesh_ids(self) -> List[Int]:
        var out = List[Int]()
        if not self._valid():
            return out^
        var buf = List[Int](length=1024, fill=0)
        var n = self._bridge()[unsafe_offset=0].v6_ext.streaming_loaded_mesh_ids(
            self._host_ctx, Pointer[Int, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr())), len(buf)
        )
        keep(buf)
        if n <= 0:
            return out^
        var lim = min(n, len(buf))
        for i in range(lim):
            out.append(buf[i])
        return out^

    def resident_cluster_ids(self, vm_handle: Int) -> List[Int]:
        var out = List[Int]()
        if not self._valid():
            return out^
        var buf = List[Int](length=1024, fill=0)
        var n = self._bridge()[unsafe_offset=0].v6_ext.resident_cluster_ids(
            self._host_ctx,
            vm_handle,
            Pointer[Int, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr())),
            len(buf),
        )
        keep(buf)
        if n <= 0:
            return out^
        var lim = min(n, len(buf))
        for i in range(lim):
            out.append(buf[i])
        return out^

    def clear(mut self):
        if self._valid():
            self._bridge()[unsafe_offset=0].v6_ext.clear(self._host_ctx)

    def set_cdl_grade(
        mut self,
        slope: Vec3 = Vec3(1.0, 1.0, 1.0),
        offset: Vec3 = Vec3(0.0, 0.0, 0.0),
        power: Vec3 = Vec3(1.0, 1.0, 1.0),
        enabled: Bool = True,
    ):
        if self._valid():
            self._bridge()[unsafe_offset=0].v6_ext.set_cdl_grade(
                self._host_ctx, slope, offset, power, Int32(1) if enabled else Int32(0)
            )

    def set_lut3d_preset(mut self, preset_name: String, intensity: Float32 = 1.0) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(preset_name)
        var slot = self._bridge()[unsafe_offset=0].v6_ext.set_lut3d_preset(
            self._host_ctx, sp[0], sp[1], intensity
        )
        keep(preset_name)
        return slot

    def clear_lut3d(mut self):
        if self._valid():
            self._bridge()[unsafe_offset=0].v6_ext.clear_lut3d(self._host_ctx)

    def export_flscn(mut self, path: String) raises -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(path)
        var ok = self._bridge()[unsafe_offset=0].v6_ext.export_flscn(self._host_ctx, sp[0], sp[1]) != 0
        keep(path)
        return ok

    def export_web_tweaks_json(self) -> String:
        if not self._valid():
            return String("[]")
        var buf = List[UInt8](length=16384, fill=0)
        var n = self._bridge()[unsafe_offset=0].v6_ext.export_web_tweaks_json(
            self._host_ctx,
            Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr())),
            len(buf),
        )
        keep(buf)
        if n <= 0:
            return String("[]")
        buf.resize(min(n, len(buf)), 0)
        return String(unsafe_from_utf8=buf)

    def enable_audio(
        mut self,
        start_rt: Bool = False,
        sample_rate: Int = 48000,
        quantum_frames: Int = 256,
    ) -> Bool:
        if not self._valid():
            return False
        return (
            self._bridge()[unsafe_offset=0].v6_ext.enable_audio(
                self._host_ctx, Int32(1) if start_rt else Int32(0), sample_rate, quantum_frames
            )
            != 0
        )

    def play_cycles(
        mut self,
        code: String,
        gain: Float32 = 0.85,
        bus_id: Int = BUS_MUSIC,
    ) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(code)
        var h = self._bridge()[unsafe_offset=0].v6_ext.play_cycles(
            self._host_ctx, sp[0], sp[1], gain, bus_id
        )
        keep(code)
        return h

    def set_room_convolution(
        mut self,
        rt60_sec: Float32 = 1.4,
        predelay_ms: Float32 = 12.0,
        wet_mix: Float32 = 0.22,
    ) -> Bool:
        if not self._valid():
            return False
        return (
            self._bridge()[unsafe_offset=0].v6_ext.set_room_convolution(
                self._host_ctx, rt60_sec, predelay_ms, wet_mix
            )
            != 0
        )

    def hotswap_surface_shader_spirv(
        mut self,
        name: String,
        shader_id: Int,
        spv_words: List[UInt32],
        spv_rt_words: List[UInt32] = List[UInt32](),
    ) -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(name)
        var spv_ptr = Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=Int(spv_words.unsafe_ptr())
        )
        var rt_ptr = Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=Int(spv_rt_words.unsafe_ptr())
        )
        var ok = self._bridge()[unsafe_offset=0].v6_ext.hotswap_surface_shader_spirv(
            self._host_ctx, sp[0], sp[1], shader_id, spv_ptr, len(spv_words), rt_ptr, len(spv_rt_words)
        ) != 0
        keep(name)
        keep(spv_words)
        keep(spv_rt_words)
        return ok

    def set_surface_shader_params_by_id(mut self, shader_id: Int, params: ShaderParamBlock) -> Bool:
        if not self._valid():
            return False
        var raw = List[Float32](length=16, fill=Float32(0.0))
        for i in range(16):
            raw[i] = params.values[i]
        var ok = self._bridge()[unsafe_offset=0].v6_ext.set_surface_shader_params_by_id(
            self._host_ctx,
            shader_id,
            Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(raw.unsafe_ptr())),
        ) != 0
        keep(raw)
        return ok

    def set_surface_shader_params(mut self, mat: StageMaterial, params: ShaderParamBlock) -> Bool:
        return self.set_surface_shader_params_by_id(mat.shader_id, params)

    def _v6_set_foliage_field_words(
        mut self,
        lod0_words: List[UInt32],
        lod0_count: Int,
        lod1_words: List[UInt32],
        lod1_count: Int,
        wind_words: List[UInt32],
        trample_words: List[UInt32],
    ) -> Int:
        if not self._valid():
            return 0
        var p0 = Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=Int(lod0_words.unsafe_ptr())
        )
        var p1 = Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=Int(lod1_words.unsafe_ptr())
        )
        var pw = Optional[Pointer[UInt32, ImmAnyOrigin]](None)
        # The host reads the first nine words whenever a wind record is present.
        if len(wind_words) >= 9:
            pw = Pointer[UInt32, ImmAnyOrigin](unsafe_from_address=Int(wind_words.unsafe_ptr()))
        var pt = Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=Int(trample_words.unsafe_ptr())
        )
        # Each blade occupies eight words on the wire.
        var n0 = min(max(lod0_count, 0), len(lod0_words) // 8)
        var n1 = min(max(lod1_count, 0), len(lod1_words) // 8)
        var uploaded = self._bridge()[unsafe_offset=0].v6_ext.set_foliage_field(
            self._host_ctx, p0, n0, p1, n1, pw, pt, len(trample_words)
        )
        keep(lod0_words)
        keep(lod1_words)
        keep(wind_words)
        keep(trample_words)
        return uploaded

    def _v6_update_foliage_tramples_words(
        mut self,
        wind_words: List[UInt32],
        trample_words: List[UInt32],
    ):
        if not self._valid():
            return
        var pw = Optional[Pointer[UInt32, ImmAnyOrigin]](None)
        # The host reads the first nine words whenever a wind record is present.
        if len(wind_words) >= 9:
            pw = Pointer[UInt32, ImmAnyOrigin](unsafe_from_address=Int(wind_words.unsafe_ptr()))
        var pt = Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=Int(trample_words.unsafe_ptr())
        )
        self._bridge()[unsafe_offset=0].v6_ext.update_foliage_tramples(
            self._host_ctx, pw, pt, len(trample_words)
        )
        keep(wind_words)
        keep(trample_words)

    def clear_foliage_field(mut self):
        var bridged_n = Int(self.state_get_i64("__flint_guest_foliage_n", Int64(0)))
        for hi in range(max(0, bridged_n)):
            var bh = Int(self.state_get_i64("__flint_guest_foliage_h_" + String(hi), Int64(-1)))
            if bh >= 0:
                _ = self.remove(bh)
                self.state_set_i64("__flint_guest_foliage_h_" + String(hi), Int64(-1))
        self.state_set_i64("__flint_guest_foliage_n", Int64(0))
        for i in range(len(self._foliage_handles)):
            _ = self.remove(self._foliage_handles[i])
        self._foliage_handles.clear()
        if self._valid():
            self._bridge()[unsafe_offset=0].v6_ext.clear_foliage_field(self._host_ctx)

    def _v6_scatter_biome_cmd(
        mut self,
        payload_words: List[UInt32],
        parent: Int = -1,
    ) -> Tuple[Bool, List[Int]]:
        var roots = List[Int]()
        if not self._valid() or len(payload_words) == 0:
            return (False, roots^)
        var cmd = _V6_CMD_SCATTER_BIOME
        var csp = _str_span(cmd)
        var rt = List[UInt32](capacity=1)
        if parent >= 0:
            rt.append(UInt32(parent))
        var p_ptr = Pointer[UInt32, ImmAnyOrigin](unsafe_from_address=Int(payload_words.unsafe_ptr()))
        var rt_ptr = Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=Int(rt.unsafe_ptr())
        )
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.hotswap_surface_shader_spirv(
                self._host_ctx, csp[0], csp[1], -1, p_ptr, len(payload_words), rt_ptr, len(rt)
            )
            != 0
        )
        keep(cmd)
        keep(payload_words)
        keep(rt)
        if not ok:
            return (False, roots^)
        var count = max(0, Int(self.state_get_i64("__flint_v6_eco_root_count", Int64(0))))
        for ri in range(count):
            roots.append(Int(self.state_get_i64("__flint_v6_eco_root_" + String(ri), Int64(-1))))
        return (True, roots^)

    def resident_tile_uris(self, tileset_handle: Int) -> List[String]:
        var out = List[String]()
        if not self._valid():
            return out^
        var buf = List[UInt8](length=32768, fill=0)
        var n = self._bridge()[unsafe_offset=0].v6_ext.resident_tile_uris(
            self._host_ctx,
            tileset_handle,
            Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr())),
            len(buf),
        )
        keep(buf)
        if n <= 0:
            return out^
        var lim = min(n, len(buf))
        var cur = List[UInt8]()
        for i in range(lim):
            if buf[i] == UInt8(10):
                if len(cur) > 0:
                    out.append(String(unsafe_from_utf8=cur))
                    cur.clear()
            else:
                cur.append(buf[i])
        if len(cur) > 0:
            out.append(String(unsafe_from_utf8=cur))
        return out^

    def add_splat_mesh(
        mut self,
        mesh: NativeMesh,
        splat_weights_u24: List[UInt32],
        mat: StageMaterial,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "splat_mesh",
    ) -> Int:
        if not self._valid():
            return -1
        var mspan = GuestMeshSpan()
        _fill_mesh_span(mesh, mspan)
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var sp = _str_span(name)
        var splat_ptr = Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=Int(splat_weights_u24.unsafe_ptr())
        )
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_splat_mesh(
            self._host_ctx,
            Pointer(to=mspan).unsafe_origin_cast[MutAnyOrigin](),
            splat_ptr,
            len(splat_weights_u24),
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            pos,
            rot_deg,
            scale,
            parent,
            Int32(1) if cast_shadows else Int32(0),
            sp[0],
            sp[1],
        )
        keep(mspan)
        keep(mdesc)
        keep(mesh)
        keep(splat_weights_u24)
        keep(mat)
        keep(name)
        return h

    def _v6_set_stylized_lookdev_desc(mut self, desc: GuestStylizedLookdevDesc, lut_preset: String):
        if not self._valid():
            return
        var d_local = desc
        var sp = _str_span(lut_preset)
        self._bridge()[unsafe_offset=0].v6_ext.set_stylized_lookdev(
            self._host_ctx,
            Pointer[GuestStylizedLookdevDesc, ImmAnyOrigin](unsafe_from_address=Int(Pointer(to=d_local))),
            sp[0],
            sp[1],
        )
        keep(d_local)
        keep(lut_preset)

    def capture_turntable_gif(
        mut self,
        gif_path: String,
        cfg: TurntableConfig = TurntableConfig.default(),
        out_dir: String = "",
    ) -> Bool:
        if not self._valid():
            return False
        var gsp = _str_span(gif_path)
        var osp = _str_span(out_dir)
        var cfg_local = cfg
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.capture_turntable_gif(
                self._host_ctx,
                gsp[0],
                gsp[1],
                Pointer[GuestTurntableConfig, ImmAnyOrigin](unsafe_from_address=Int(Pointer(to=cfg_local))),
                osp[0],
                osp[1],
            )
            != 0
        )
        keep(cfg_local)
        keep(gif_path)
        keep(out_dir)
        return ok

    def _v6_add_world_recipe_raw(
        mut self,
        recipe_addr: Int,
        out_addr: Int,
        terrain_mat: StageMaterial,
        road_mat: StageMaterial,
        river_mat: StageMaterial,
        bridge_mat: StageMaterial,
        settlement_mat: StageMaterial,
        sdf_mat: StageMaterial,
        sdf_pos: Vec3 = Vec3(),
    ) -> Bool:
        if not self._valid():
            return False
        var d_ter = GuestMaterialDesc(); _fill_mat_desc(terrain_mat, d_ter)
        var d_rd = GuestMaterialDesc(); _fill_mat_desc(road_mat, d_rd)
        var d_rv = GuestMaterialDesc(); _fill_mat_desc(river_mat, d_rv)
        var d_br = GuestMaterialDesc(); _fill_mat_desc(bridge_mat, d_br)
        var d_st = GuestMaterialDesc(); _fill_mat_desc(settlement_mat, d_st)
        var d_sd = GuestMaterialDesc(); _fill_mat_desc(sdf_mat, d_sd)
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.add_world_recipe(
                self._host_ctx,
                recipe_addr,
                out_addr,
                Pointer(to=d_ter).unsafe_origin_cast[MutAnyOrigin](),
                Pointer(to=d_rd).unsafe_origin_cast[MutAnyOrigin](),
                Pointer(to=d_rv).unsafe_origin_cast[MutAnyOrigin](),
                Pointer(to=d_br).unsafe_origin_cast[MutAnyOrigin](),
                Pointer(to=d_st).unsafe_origin_cast[MutAnyOrigin](),
                Pointer(to=d_sd).unsafe_origin_cast[MutAnyOrigin](),
                sdf_pos,
            )
            != 0
        )
        keep(d_ter); keep(d_rd); keep(d_rv); keep(d_br); keep(d_st); keep(d_sd)
        return ok

    def _v6_add_cloth_bytes(
        mut self,
        data: List[UInt8],
        mat: StageMaterial,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "tearable_cloth",
    ) -> Int:
        if not self._valid() or len(data) == 0:
            return -1
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var sp = _str_span(name)
        var bptr = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_tearable_cloth(
            self._host_ctx,
            bptr,
            len(data),
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            parent,
            Int32(1) if cast_shadows else Int32(0),
            sp[0],
            sp[1],
        )
        keep(data)
        keep(mdesc)
        keep(mat)
        keep(name)
        return h

    def _v6_update_cloth_bytes(mut self, handle: Int, data: List[UInt8]) -> Bool:
        if not self._valid() or len(data) == 0:
            return False
        var bptr = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.update_tearable_cloth(
                self._host_ctx,
                handle,
                bptr,
                len(data),
            )
            != 0
        )
        keep(data)
        return ok

    def _v6_add_rope_bytes(
        mut self,
        data: List[UInt8],
        mat: StageMaterial,
        sides: Int = 6,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "tearable_rope",
    ) -> Int:
        if not self._valid() or len(data) == 0:
            return -1
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var sp = _str_span(name)
        var bptr = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_tearable_rope(
            self._host_ctx,
            bptr,
            len(data),
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            sides,
            parent,
            Int32(1) if cast_shadows else Int32(0),
            sp[0],
            sp[1],
        )
        keep(data)
        keep(mdesc)
        keep(mat)
        keep(name)
        return h

    def _v6_update_rope_bytes(mut self, handle: Int, data: List[UInt8], sides: Int = 6) -> Bool:
        if not self._valid() or len(data) == 0:
            return False
        var bptr = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.update_tearable_rope(
                self._host_ctx,
                handle,
                bptr,
                len(data),
                sides,
            )
            != 0
        )
        keep(data)
        return ok

    def submit_impostor_visbuffer(
        mut self,
        transforms: List[Mat4],
        radius: Float32,
        grid_n: Int,
        albedo_px: List[UInt32],
        normal_px: List[UInt32],
        depth_px: List[UInt32],
        atlas_dim: Int,
        center: Vec3 = Vec3(),
        meshlet_id_base: Int = 0,
    ) -> Int:
        if not self._valid() or len(transforms) == 0:
            return -1
        var t_ptr = Pointer[Mat4, ImmAnyOrigin](unsafe_from_address=Int(transforms.unsafe_ptr()))
        var alb_ptr = Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=Int(albedo_px.unsafe_ptr())
        )
        var nrm_ptr = Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=Int(normal_px.unsafe_ptr())
        )
        var dep_ptr = Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=Int(depth_px.unsafe_ptr())
        )
        var h = self._bridge()[unsafe_offset=0].v6_ext.submit_impostor_visbuffer(
            self._host_ctx,
            t_ptr,
            len(transforms),
            radius,
            grid_n,
            alb_ptr,
            len(albedo_px),
            nrm_ptr,
            len(normal_px),
            dep_ptr,
            len(depth_px),
            atlas_dim,
            center,
            meshlet_id_base,
        )
        keep(transforms)
        keep(albedo_px)
        keep(normal_px)
        keep(depth_px)
        return h
    {END_MARKER}"""


def render_host_block() -> str:
    return f"""{BEGIN_MARKER}
def _c_v6_set_hdri(
    host_ctx: Int,
    path_ptr: Pointer[UInt8, ImmAnyOrigin],
    path_len: Int,
    rotation_deg: Float32,
    intensity: Float32,
    show_background: Int32,
) abi("C") -> Int32:
    var p = _read_c_str(path_ptr, path_len)
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_hdri(
        p, rotation_deg=rotation_deg, intensity=intensity, show_background=show_background != 0
    ) else Int32(0)


def _c_v6_set_clouds(
    host_ctx: Int, coverage: Float32, wind_velocity: Vec3, altitude_km: Float32
) abi("C") -> Int32:
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_clouds(
        coverage, wind_velocity=wind_velocity, altitude_km=altitude_km
    ) else Int32(0)


def _c_v6_set_path_tracer(
    host_ctx: Int,
    enabled: Int32,
    samples_per_pixel: Int,
    max_bounces: Int,
    aperture_fstop: Float32,
    focus_distance_m: Float32,
    shutter_seconds: Float32,
) abi("C") -> Int32:
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_path_tracer(
        enabled != 0,
        samples_per_pixel=samples_per_pixel,
        max_bounces=max_bounces,
        aperture_fstop=aperture_fstop,
        focus_distance_m=focus_distance_m,
        shutter_seconds=shutter_seconds,
    ) else Int32(0)


def _c_v6_add_3dtiles_tileset(
    host_ctx: Int,
    path_ptr: Pointer[UInt8, ImmAnyOrigin],
    path_len: Int,
    sse_threshold_px: Float32,
    max_resident_tiles: Int,
) abi("C") -> Int:
    var p = _read_c_str(path_ptr, path_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_3dtiles_tileset(
        p, sse_threshold_px=sse_threshold_px, max_resident_tiles=max_resident_tiles
    )


def _c_v6_add_virtual_mesh(
    host_ctx: Int,
    path_ptr: Pointer[UInt8, ImmAnyOrigin],
    path_len: Int,
    budget_bytes: Int,
    error_threshold_px: Float32,
) abi("C") -> Int:
    var p = _read_c_str(path_ptr, path_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_virtual_mesh(
        p, budget_bytes=budget_bytes, error_threshold_px=error_threshold_px
    )


def _c_v6_streaming_stats(host_ctx: Int, out_ptr: Pointer[GuestStreamingStats, MutAnyOrigin]) abi("C") -> None:
    if Int(out_ptr) == 0:
        return
    var st = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.streaming_stats()
    out_ptr[unsafe_offset=0] = GuestStreamingStats(
        tileset_count=st.tileset_count,
        virtual_mesh_count=st.virtual_mesh_count,
        resident_tile_count=st.resident_tile_count,
        resident_cluster_count=st.resident_cluster_count,
        total_tile_loads=st.total_tile_loads,
        total_tile_evictions=st.total_tile_evictions,
        total_cluster_loads=st.total_cluster_loads,
        total_cluster_evictions=st.total_cluster_evictions,
        bytes_resident=st.bytes_resident,
        active_draw_meshes=st.active_draw_meshes,
        last_cut_frame=st.last_cut_frame,
    )


def _c_v6_streaming_loaded_mesh_ids(
    host_ctx: Int, out_ptr: Pointer[Int, MutAnyOrigin], out_cap: Int
) abi("C") -> Int:
    var ids = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.streaming_loaded_mesh_ids()
    if Int(out_ptr) == 0 or out_cap <= 0:
        return len(ids)
    var n = min(len(ids), out_cap)
    for i in range(n):
        out_ptr[unsafe_offset=i] = ids[i]
    return n


def _c_v6_resident_cluster_ids(
    host_ctx: Int, vm_handle: Int, out_ptr: Pointer[Int, MutAnyOrigin], out_cap: Int
) abi("C") -> Int:
    var ids = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.resident_cluster_ids(vm_handle)
    if Int(out_ptr) == 0 or out_cap <= 0:
        return len(ids)
    var n = min(len(ids), out_cap)
    for i in range(n):
        out_ptr[unsafe_offset=i] = ids[i]
    return n


def _c_v6_clear(host_ctx: Int) abi("C") -> None:
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.clear()


def _c_v6_set_cdl_grade(
    host_ctx: Int, slope: Vec3, offset: Vec3, power: Vec3, enabled: Int32
) abi("C") -> None:
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_cdl_grade(
        slope=slope, offset=offset, power=power, enabled=enabled != 0
    )


def _c_v6_set_lut3d_preset(
    host_ctx: Int, name_ptr: Pointer[UInt8, ImmAnyOrigin], name_len: Int, intensity: Float32
) abi("C") -> Int:
    var name = _read_c_str(name_ptr, name_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_lut3d_preset(name, intensity=intensity)


def _c_v6_clear_lut3d(host_ctx: Int) abi("C") -> None:
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.clear_lut3d()


def _c_v6_export_flscn(
    host_ctx: Int, path_ptr: Pointer[UInt8, ImmAnyOrigin], path_len: Int
) abi("C") -> Int32:
    var p = _read_c_str(path_ptr, path_len)
    try:
        return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.export_flscn(p) else Int32(0)
    except:
        return Int32(0)


def _c_v6_export_web_tweaks_json(
    host_ctx: Int, out_ptr: Pointer[UInt8, MutAnyOrigin], out_cap: Int
) abi("C") -> Int:
    var js = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.export_web_tweaks_json()
    var b = js.as_bytes()
    if Int(out_ptr) == 0 or out_cap <= 0:
        return len(b)
    var n = min(len(b), out_cap)
    for i in range(n):
        out_ptr[unsafe_offset=i] = b[i]
    return n


def _c_v6_enable_audio(
    host_ctx: Int, start_rt: Int32, sample_rate: Int, quantum_frames: Int
) abi("C") -> Int32:
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.enable_audio(
        start_rt=start_rt != 0, sample_rate=sample_rate, quantum_frames=quantum_frames
    ) else Int32(0)


def _c_v6_play_cycles(
    host_ctx: Int,
    code_ptr: Pointer[UInt8, ImmAnyOrigin],
    code_len: Int,
    gain: Float32,
    bus_id: Int,
) abi("C") -> Int:
    var code = _read_c_str(code_ptr, code_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.play_cycles(code, gain=gain, bus_id=bus_id)


def _c_v6_set_room_convolution(
    host_ctx: Int, rt60_sec: Float32, predelay_ms: Float32, wet_mix: Float32
) abi("C") -> Int32:
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_room_convolution(
        rt60_sec=rt60_sec, predelay_ms=predelay_ms, wet_mix=wet_mix
    ) else Int32(0)


def _c_v6_hotswap_surface_shader_spirv(
    host_ctx: Int,
    name_ptr: Pointer[UInt8, ImmAnyOrigin],
    name_len: Int,
    shader_id: Int,
    spv_ptr: Pointer[UInt32, ImmAnyOrigin],
    spv_len: Int,
    rt_ptr: Pointer[UInt32, ImmAnyOrigin],
    rt_len: Int,
) abi("C") -> Int32:
    var name = _read_c_str(name_ptr, name_len)
    var spv = List[UInt32](capacity=max(0, spv_len))
    if Int(spv_ptr) != 0 and spv_len > 0:
        for i in range(spv_len):
            spv.append(spv_ptr[unsafe_offset=i])
    var rt = List[UInt32](capacity=max(0, rt_len))
    if Int(rt_ptr) != 0 and rt_len > 0:
        for i in range(rt_len):
            rt.append(rt_ptr[unsafe_offset=i])
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.hotswap_surface_shader_spirv(
        name, shader_id, spv, rt
    ) else Int32(0)


def _c_v6_set_surface_shader_params_by_id(
    host_ctx: Int, shader_id: Int, params_ptr: Pointer[Float32, ImmAnyOrigin]
) abi("C") -> Int32:
    if Int(params_ptr) == 0:
        return Int32(0)
    var block = ShaderParamBlock()
    for i in range(16):
        block.values[i] = params_ptr[unsafe_offset=i]
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_surface_shader_params_by_id(
        shader_id, block
    ) else Int32(0)


def _unpack_foliage_wind_and_tramples(
    wind_ptr: Optional[Pointer[UInt32, ImmAnyOrigin]],
    trample_ptr: Pointer[UInt32, ImmAnyOrigin],
    trample_word_len: Int,
) -> FoliageFieldSystem:
    var sys = FoliageFieldSystem()
    if wind_ptr:
        var words = wind_ptr.value()
        sys.wind = WindFieldState(
            direction_xz=Vec2(
                bitcast[DType.float32](words[unsafe_offset=0]),
                bitcast[DType.float32](words[unsafe_offset=1]),
            ),
            speed_mps=bitcast[DType.float32](words[unsafe_offset=2]),
            gust_strength=bitcast[DType.float32](words[unsafe_offset=3]),
            gust_frequency_hz=bitcast[DType.float32](words[unsafe_offset=4]),
            gust_wavelength_m=bitcast[DType.float32](words[unsafe_offset=5]),
            turbulence=bitcast[DType.float32](words[unsafe_offset=6]),
            time_s=bitcast[DType.float32](words[unsafe_offset=7]),
            prev_time_s=bitcast[DType.float32](words[unsafe_offset=8]),
        )
    if Int(trample_ptr) != 0 and trample_word_len >= 1:
        var n_stamps = Int(trample_ptr[unsafe_offset=0])
        var max_fit = (trample_word_len - 1) // FOLIAGE_TRAMPLE_WORDS
        var count = min(max(0, n_stamps), max_fit)
        for i in range(count):
            var off = 1 + i * FOLIAGE_TRAMPLE_WORDS
            var cx = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 0])
            var cy = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 1])
            var cz = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 2])
            var rad = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 3])
            var vx = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 4])
            var vz = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 5])
            var strength = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 6])
            sys.trample_stamps.append(TrampleStamp.make(Vec3(cx, cy, cz), rad, strength, Vec2(vx, vz)))
    return sys^


def _c_v6_set_foliage_field(
    host_ctx: Int,
    lod0_ptr: Pointer[UInt32, ImmAnyOrigin],
    lod0_count: Int,
    lod1_ptr: Pointer[UInt32, ImmAnyOrigin],
    lod1_count: Int,
    wind_ptr: Optional[Pointer[UInt32, ImmAnyOrigin]],
    trample_ptr: Pointer[UInt32, ImmAnyOrigin],
    trample_word_len: Int,
) abi("C") -> Int:
    if host_ctx == 0:
        return 0
    var disp = FoliageFieldDispatch()
    if Int(lod0_ptr) != 0 and lod0_count > 0:
        var w0 = List[UInt32](capacity=lod0_count * FOLIAGE_INSTANCE_WORDS)
        for i in range(lod0_count * FOLIAGE_INSTANCE_WORDS):
            w0.append(lod0_ptr[unsafe_offset=i])
        for i in range(lod0_count):
            disp.lod0_instances.append(FoliageInstanceGpu.unpack_words(w0, i * FOLIAGE_INSTANCE_WORDS))
    if Int(lod1_ptr) != 0 and lod1_count > 0:
        var w1 = List[UInt32](capacity=lod1_count * FOLIAGE_INSTANCE_WORDS)
        for i in range(lod1_count * FOLIAGE_INSTANCE_WORDS):
            w1.append(lod1_ptr[unsafe_offset=i])
        for i in range(lod1_count):
            disp.lod1_instances.append(FoliageInstanceGpu.unpack_words(w1, i * FOLIAGE_INSTANCE_WORDS))
    disp.total_visible_blades = len(disp.lod0_instances) + len(disp.lod1_instances)
    var sys = _unpack_foliage_wind_and_tramples(wind_ptr, trample_ptr, trample_word_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_foliage_field(disp, sys)


def _c_v6_update_foliage_tramples(
    host_ctx: Int,
    wind_ptr: Optional[Pointer[UInt32, ImmAnyOrigin]],
    trample_ptr: Pointer[UInt32, ImmAnyOrigin],
    trample_word_len: Int,
) abi("C") -> None:
    if host_ctx == 0:
        return
    var sys = _unpack_foliage_wind_and_tramples(wind_ptr, trample_ptr, trample_word_len)
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.update_foliage_tramples(sys)


def _c_v6_clear_foliage_field(host_ctx: Int) abi("C") -> None:
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.clear_foliage_field()


def _c_v6_resident_tile_uris(
    host_ctx: Int, tileset_handle: Int, out_ptr: Pointer[UInt8, MutAnyOrigin], out_cap: Int
) abi("C") -> Int:
    var uris = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.resident_tile_uris(tileset_handle)
    var joined = String("")
    for i in range(len(uris)):
        if i > 0:
            joined += "\\n"
        joined += uris[i]
    var b = joined.as_bytes()
    if Int(out_ptr) == 0 or out_cap <= 0:
        return len(b)
    var n = min(len(b), out_cap)
    for i in range(n):
        out_ptr[unsafe_offset=i] = b[i]
    return n


def _c_v6_add_splat_mesh(
    host_ctx: Int,
    mesh_span_ptr: Pointer[GuestMeshSpan, MutAnyOrigin],
    splat_ptr: Pointer[UInt32, ImmAnyOrigin],
    splat_len: Int,
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    pos: Vec3,
    rot_deg: Vec3,
    scale: Vec3,
    parent: Int,
    cast_shadows: Int32,
    name_ptr: Pointer[UInt8, ImmAnyOrigin],
    name_len: Int,
) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    var mesh = _mesh_from_span(mesh_span_ptr)
    var mat = _mat_from_desc(mat_desc_ptr)
    var splats = List[UInt32](capacity=max(0, splat_len))
    if Int(splat_ptr) != 0 and splat_len > 0:
        for i in range(splat_len):
            splats.append(splat_ptr[unsafe_offset=i])
    var name = _read_c_str(name_ptr, name_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_splat_mesh(
        mesh,
        splats,
        mat,
        pos=pos,
        rot_deg=rot_deg,
        scale=scale,
        parent=parent,
        cast_shadows=(cast_shadows != 0),
        name=name,
    )


def _c_v6_set_stylized_lookdev(
    host_ctx: Int,
    desc_ptr: Pointer[GuestStylizedLookdevDesc, ImmAnyOrigin],
    lut_preset_ptr: Pointer[UInt8, ImmAnyOrigin],
    lut_preset_len: Int,
) abi("C") -> None:
    if host_ctx == 0 or Int(desc_ptr) == 0:
        return
    var d = desc_ptr[unsafe_offset=0]
    var cfg = StylizedLookdevConfig()
    cfg.flags = d.flags
    cfg.ink_color = d.ink_color
    cfg.ink_thickness_px = d.ink_thickness_px
    cfg.ink_depth_thresh = d.ink_depth_thresh
    cfg.ink_normal_thresh = d.ink_normal_thresh
    cfg.ink_strength = d.ink_strength
    cfg.ink_use_visbuffer_id = d.ink_use_visbuffer_id != 0
    cfg.kuwahara_radius_px = d.kuwahara_radius_px
    cfg.kuwahara_anisotropy = d.kuwahara_anisotropy
    cfg.kuwahara_sharpness = d.kuwahara_sharpness
    cfg.kuwahara_strength = d.kuwahara_strength
    cfg.hatch_density = d.hatch_density
    cfg.hatch_strength = d.hatch_strength
    cfg.halftone_dot_scale = d.halftone_dot_scale
    cfg.halftone_strength = d.halftone_strength
    cfg.paper_tint = d.paper_tint
    cfg.lut_slot = d.lut_slot
    cfg.lut_intensity = d.lut_intensity
    cfg.lut_preset = _read_c_str(lut_preset_ptr, lut_preset_len)
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_stylized_lookdev(cfg)


def _c_v6_capture_turntable_gif(
    host_ctx: Int,
    gif_path_ptr: Pointer[UInt8, ImmAnyOrigin],
    gif_path_len: Int,
    cfg_ptr: Pointer[GuestTurntableConfig, ImmAnyOrigin],
    out_dir_ptr: Pointer[UInt8, ImmAnyOrigin],
    out_dir_len: Int,
) abi("C") -> Int32:
    if host_ctx == 0 or Int(cfg_ptr) == 0:
        return Int32(0)
    var gif_path = _read_c_str(gif_path_ptr, gif_path_len)
    var out_dir = _read_c_str(out_dir_ptr, out_dir_len)
    var g = cfg_ptr[unsafe_offset=0]
    var cfg = TurntableConfig(
        frame_count=g.frame_count,
        fps=g.fps,
        target=g.target,
        radius=g.radius,
        elevation_rad=g.elevation_rad,
        start_yaw_rad=g.start_yaw_rad,
        sweep_rad=g.sweep_rad,
        fov_deg=g.fov_deg,
        near_z=g.near_z,
        far_z=g.far_z,
        exposure=g.exposure,
        step_dt=g.step_dt,
    )
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.capture_turntable_gif(
        gif_path, cfg=cfg, out_dir=out_dir
    ) else Int32(0)


def _c_v6_add_tearable_cloth(
    host_ctx: Int,
    blob_ptr: Pointer[UInt8, ImmAnyOrigin],
    blob_len: Int,
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    parent: Int,
    cast_shadows: Int32,
    name_ptr: Pointer[UInt8, ImmAnyOrigin],
    name_len: Int,
) abi("C") -> Int:
    if host_ctx == 0 or Int(blob_ptr) == 0 or blob_len <= 0:
        return -1
    var buf = List[UInt8](capacity=blob_len)
    for i in range(blob_len):
        buf.append(blob_ptr[unsafe_offset=i])
    var br = BlobReader(buf^)
    try:
        var comp = TearableClothComponent.read_bin(br, TearableClothComponent.SCHEMA_VERSION)
        var mat = _mat_from_desc(mat_desc_ptr)
        var name = _read_c_str(name_ptr, name_len)
        return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_cloth(
            comp, mat, parent=parent, cast_shadows=(cast_shadows != 0), name=name
        )
    except:
        return -1


def _c_v6_update_tearable_cloth(
    host_ctx: Int,
    handle: Int,
    blob_ptr: Pointer[UInt8, ImmAnyOrigin],
    blob_len: Int,
) abi("C") -> Int32:
    if host_ctx == 0 or Int(blob_ptr) == 0 or blob_len <= 0:
        return Int32(0)
    var buf = List[UInt8](capacity=blob_len)
    for i in range(blob_len):
        buf.append(blob_ptr[unsafe_offset=i])
    var br = BlobReader(buf^)
    try:
        var comp = TearableClothComponent.read_bin(br, TearableClothComponent.SCHEMA_VERSION)
        return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.update_cloth(handle, comp) else Int32(0)
    except:
        return Int32(0)


def _c_v6_add_tearable_rope(
    host_ctx: Int,
    blob_ptr: Pointer[UInt8, ImmAnyOrigin],
    blob_len: Int,
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    sides: Int,
    parent: Int,
    cast_shadows: Int32,
    name_ptr: Pointer[UInt8, ImmAnyOrigin],
    name_len: Int,
) abi("C") -> Int:
    if host_ctx == 0 or Int(blob_ptr) == 0 or blob_len <= 0:
        return -1
    var buf = List[UInt8](capacity=blob_len)
    for i in range(blob_len):
        buf.append(blob_ptr[unsafe_offset=i])
    var br = BlobReader(buf^)
    try:
        var comp = TearableRopeComponent.read_bin(br, TearableRopeComponent.SCHEMA_VERSION)
        var mat = _mat_from_desc(mat_desc_ptr)
        var name = _read_c_str(name_ptr, name_len)
        return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_rope(
            comp, mat, sides=sides, parent=parent, cast_shadows=(cast_shadows != 0), name=name
        )
    except:
        return -1


def _c_v6_update_tearable_rope(
    host_ctx: Int,
    handle: Int,
    blob_ptr: Pointer[UInt8, ImmAnyOrigin],
    blob_len: Int,
    sides: Int,
) abi("C") -> Int32:
    if host_ctx == 0 or Int(blob_ptr) == 0 or blob_len <= 0:
        return Int32(0)
    var buf = List[UInt8](capacity=blob_len)
    for i in range(blob_len):
        buf.append(blob_ptr[unsafe_offset=i])
    var br = BlobReader(buf^)
    try:
        var comp = TearableRopeComponent.read_bin(br, TearableRopeComponent.SCHEMA_VERSION)
        return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.update_rope(handle, comp, sides=sides) else Int32(0)
    except:
        return Int32(0)


def _c_v6_submit_impostor_visbuffer(
    host_ctx: Int,
    transforms_ptr: Pointer[Mat4, ImmAnyOrigin],
    transforms_len: Int,
    radius: Float32,
    grid_n: Int,
    albedo_ptr: Pointer[UInt32, ImmAnyOrigin],
    albedo_len: Int,
    normal_ptr: Pointer[UInt32, ImmAnyOrigin],
    normal_len: Int,
    depth_ptr: Pointer[UInt32, ImmAnyOrigin],
    depth_len: Int,
    atlas_dim: Int,
    center: Vec3,
    meshlet_id_base: Int,
) abi("C") -> Int:
    if host_ctx == 0 or transforms_len <= 0:
        return -1
    var xforms = List[Mat4](capacity=transforms_len)
    for i in range(transforms_len):
        xforms.append(transforms_ptr[unsafe_offset=i].copy())
    var alb = List[UInt32](capacity=max(0, albedo_len))
    if albedo_len > 0 and Int(albedo_ptr) != 0:
        for i in range(albedo_len):
            alb.append(albedo_ptr[unsafe_offset=i])
    var nrm = List[UInt32](capacity=max(0, normal_len))
    if normal_len > 0 and Int(normal_ptr) != 0:
        for i in range(normal_len):
            nrm.append(normal_ptr[unsafe_offset=i])
    var dep = List[UInt32](capacity=max(0, depth_len))
    if depth_len > 0 and Int(depth_ptr) != 0:
        for i in range(depth_len):
            dep.append(depth_ptr[unsafe_offset=i])
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.submit_impostor_visbuffer(
        xforms, radius, grid_n, alb, nrm, dep, atlas_dim, center, meshlet_id_base
    )


def _c_v6_add_world_recipe(
    host_ctx: Int,
    recipe_addr: Int,
    out_addr: Int,
    terrain_mat_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    road_mat_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    river_mat_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    bridge_mat_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    settlement_mat_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    sdf_mat_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    sdf_pos: Vec3,
) abi("C") -> Int32:
    if host_ctx == 0 or recipe_addr == 0 or out_addr == 0:
        return Int32(0)
    ref recipe = Pointer[WorldRecipeGraph, MutAnyOrigin](unsafe_from_address=recipe_addr)[unsafe_offset=0]
    ref out = Pointer[WorldRecipeOutput, MutAnyOrigin](unsafe_from_address=out_addr)[unsafe_offset=0]
    var res = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_world_recipe(
        recipe,
        _mat_from_desc(terrain_mat_ptr),
        _mat_from_desc(road_mat_ptr),
        _mat_from_desc(river_mat_ptr),
        _mat_from_desc(bridge_mat_ptr),
        _mat_from_desc(settlement_mat_ptr),
        _mat_from_desc(sdf_mat_ptr),
        sdf_pos=sdf_pos,
    )
    out = res^
    return Int32(1)


def _build_v6_ext() -> SketchHostBridgeV6Ext:
    return SketchHostBridgeV6Ext(
        set_hdri=_c_v6_set_hdri,
        set_clouds=_c_v6_set_clouds,
        set_path_tracer=_c_v6_set_path_tracer,
        add_3dtiles_tileset=_c_v6_add_3dtiles_tileset,
        add_virtual_mesh=_c_v6_add_virtual_mesh,
        streaming_stats=_c_v6_streaming_stats,
        streaming_loaded_mesh_ids=_c_v6_streaming_loaded_mesh_ids,
        resident_cluster_ids=_c_v6_resident_cluster_ids,
        resident_tile_uris=_c_v6_resident_tile_uris,
        clear=_c_v6_clear,
        set_cdl_grade=_c_v6_set_cdl_grade,
        set_lut3d_preset=_c_v6_set_lut3d_preset,
        clear_lut3d=_c_v6_clear_lut3d,
        export_flscn=_c_v6_export_flscn,
        export_web_tweaks_json=_c_v6_export_web_tweaks_json,
        enable_audio=_c_v6_enable_audio,
        play_cycles=_c_v6_play_cycles,
        set_room_convolution=_c_v6_set_room_convolution,
        hotswap_surface_shader_spirv=_c_v6_hotswap_surface_shader_spirv,
        set_surface_shader_params_by_id=_c_v6_set_surface_shader_params_by_id,
        set_foliage_field=_c_v6_set_foliage_field,
        update_foliage_tramples=_c_v6_update_foliage_tramples,
        clear_foliage_field=_c_v6_clear_foliage_field,
        add_splat_mesh=_c_v6_add_splat_mesh,
        set_stylized_lookdev=_c_v6_set_stylized_lookdev,
        capture_turntable_gif=_c_v6_capture_turntable_gif,
        add_tearable_cloth=_c_v6_add_tearable_cloth,
        update_tearable_cloth=_c_v6_update_tearable_cloth,
        add_tearable_rope=_c_v6_add_tearable_rope,
        update_tearable_rope=_c_v6_update_tearable_rope,
        submit_impostor_visbuffer=_c_v6_submit_impostor_visbuffer,
        add_world_recipe=_c_v6_add_world_recipe,
    )
{END_MARKER}"""


def _extract_marked_block(text: str) -> Optional[str]:
    start = text.find(BEGIN_MARKER)
    if start < 0:
        return None
    # Include leading spaces on the marker line so indentation checks are exact.
    line_start = text.rfind("\n", 0, start) + 1
    end = text.find(END_MARKER, start)
    if end < 0:
        return None
    end += len(END_MARKER)
    return text[line_start:end]


def _replace_marked_block(path: Path, new_block: str) -> bool:
    text = path.read_text(encoding="utf-8")
    start = text.find(BEGIN_MARKER)
    if start < 0:
        raise RuntimeError(f"Missing marker '{BEGIN_MARKER}' in {path}")
    line_start = text.rfind("\n", 0, start) + 1
    end = text.find(END_MARKER, start)
    if end < 0:
        raise RuntimeError(f"Missing end marker '{END_MARKER}' in {path}")
    end += len(END_MARKER)
    updated = text[:line_start] + new_block + text[end:]
    if updated == text:
        return False
    path.write_text(updated, encoding="utf-8")
    return True


BEHAVIOR_REQUIRED_METHODS: Tuple[str, ...] = (
    "find",
    "set_pos",
    "set_rot",
    "set_scale",
    "set_visible",
    "set_color",
    "set_emission",
    "set_surface",
    "crossfade_clip",
    "seek_clip",
    "set_clip_rate",
    "orbit_controls",
    "tweak_float",
    "tweak_bool",
    "tweak_choice",
    "key_down",
    "pointer_down",
    "pointer_x",
    "pointer_y",
)


def check_behavior_parity(
    behavior_path: Path = BEHAVIOR_PATH,
    browser_path: Path = BROWSER_PATH,
    objects_path: Path = OBJECTS_PATH,
    stage_path: Path = STAGE_PATH,
) -> List[str]:
    """Verifies full `BehaviorScene[is_browser]` native/browser parity across all scene, material, clip,
    orbit-control, and indexed `find` methods (`#104`)."""
    issues: List[str] = []
    text = behavior_path.read_text(encoding="utf-8")
    m_struct = re.search(
        r"^struct BehaviorScene\b[^\n]*:\n(.*?)(?=\n(?:struct |def |comptime )|\Z)",
        text,
        re.M | re.S,
    )
    if not m_struct:
        return [f"struct BehaviorScene not found in {behavior_path}"]
    struct_body = m_struct.group(1)

    for fn_name in BEHAVIOR_REQUIRED_METHODS:
        m = re.search(
            rf"^[ \t]+def[ \t]+{fn_name}\((.*?)\).*?\n(.*?)(?=\n[ \t]+def[ \t]+|\Z)",
            struct_body,
            re.M | re.S,
        )
        if not m:
            issues.append(f"BehaviorScene.{fn_name} not found in {behavior_path}")
            continue
        params = m.group(1)
        body = m.group(2)
        if "comptime if Self.is_browser:" not in body or "else:" not in body:
            issues.append(f"BehaviorScene.{fn_name} must implement both `comptime if Self.is_browser:` and native `else:` branches")
        if fn_name in ("set_color", "set_emission", "set_surface"):
            if "_ = handle" in body:
                issues.append(f"BehaviorScene.{fn_name} is still a silent no-op on native branch")
            if "set_material" not in body:
                issues.append(f"BehaviorScene.{fn_name} does not forward to Stage3D.set_material on native branch")
            if "_existing_material_asset" not in body and "ren.materials" not in body:
                issues.append(
                    f"BehaviorScene.{fn_name} overwrites MaterialAsset instead of preserving existing material properties"
                )
        if fn_name == "find":
            if "index" not in params:
                issues.append("BehaviorScene.find must accept `index: Int = 0`")
            if ".find(String(name), index)" not in body:
                issues.append("BehaviorScene.find native branch drops `index` instead of forwarding to Stage3D.find(name, index)")
        if fn_name in ("crossfade_clip", "seek_clip", "set_clip_rate"):
            if f"_browser_{fn_name}" not in body:
                issues.append(f"BehaviorScene.{fn_name} browser branch does not call _browser_{fn_name}")
            if f".{fn_name}(" not in body:
                issues.append(f"BehaviorScene.{fn_name} native branch does not forward to Stage3D.{fn_name}")
        if fn_name == "orbit_controls":
            if "_browser_orbit_controls" not in body:
                issues.append("BehaviorScene.orbit_controls browser branch does not call _browser_orbit_controls")
            if "set_camera_controls" not in body:
                issues.append("BehaviorScene.orbit_controls native branch does not forward to Stage3D.set_camera_controls")

    if browser_path.exists():
        btext = browser_path.read_text(encoding="utf-8")
        for bfn in ("set_surface", "crossfade_clip", "seek_clip", "set_clip_rate", "orbit_controls", "find_draw"):
            if not re.search(rf"^def[ \t]+{bfn}\(", btext, re.M):
                issues.append(f"flint.sketch.browser missing expected function `{bfn}`")

    if objects_path.exists():
        otext = objects_path.read_text(encoding="utf-8")
        if not re.search(r"def[ \t]+find\(self,\s*world:\s*World,\s*name:\s*String,\s*index:\s*Int\s*=\s*0\)", otext):
            issues.append("StageObjects.find must accept `index: Int = 0`")

    if stage_path.exists():
        stext = stage_path.read_text(encoding="utf-8")
        if not re.search(r"def[ \t]+find\(self,\s*name:\s*String,\s*index:\s*Int\s*=\s*0\)", stext):
            issues.append("Stage3D.find must accept `index: Int = 0`")

    return issues


def check_guest_heavy_imports(guest_path: Path = GUEST_PATH) -> List[str]:
    """Ensures `guest.mojo` stays free of heavy domain kit imports extracted into `flint.sketch.kits.*`."""
    text = guest_path.read_text(encoding="utf-8")
    issues: List[str] = []
    for mod in FORBIDDEN_GUEST_HEAVY_IMPORTS:
        if re.search(rf"^\s*(?:from|import)\s+{re.escape(mod)}\b", text, re.M):
            issues.append(f"guest.mojo still imports heavy kit module `{mod}` (must live in flint.sketch.kits.*)")
    return issues


def run_check(root: Path = ROOT) -> Dict[str, object]:
    stage_p = root / "src" / "flint" / "sketch" / "stage.mojo"
    guest_p = root / "src" / "flint" / "sketch" / "guest.mojo"
    bridge_p = root / "src" / "flint" / "sketch" / "_bridge.mojo"
    host_p = root / "src" / "flint" / "sketch" / "host.mojo"
    behavior_p = root / "src" / "flint" / "sketch" / "behavior.mojo"
    browser_p = root / "src" / "flint" / "sketch" / "browser.mojo"
    objects_p = root / "src" / "flint" / "sketch" / "objects.mojo"
    kits_dir = root / "src" / "flint" / "sketch" / "kits"

    stage_methods = extract_struct_public_methods(stage_p, "Stage3D")
    guest_methods = set(extract_struct_public_methods(guest_p, "Stage3D"))
    kit_sigs = extract_kit_function_signatures(kits_dir)
    kit_methods = set(kit_sigs.keys())

    uncategorized_missing = [
        m
        for m in stage_methods
        if m not in guest_methods and m not in kit_methods and m not in HOST_ONLY_STAGE3D_METHODS
    ]
    missing_v6_bridged = [m for m in V6_BRIDGED_METHODS if m not in guest_methods]
    missing_kit_bridged = [
        f"{m} (expected in kits/{mod}.mojo)"
        for m, mod in KIT_BRIDGED_METHODS.items()
        if m not in kit_methods
    ]

    drift_files: List[str] = []
    for path, expected in (
        (bridge_p, render_bridge_block()),
        (guest_p, render_guest_block()),
        (host_p, render_host_block()),
    ):
        actual = _extract_marked_block(path.read_text(encoding="utf-8"))
        if actual != expected:
            drift_files.append(path.relative_to(root).as_posix())

    default_arg_issues, default_arg_allowlisted = check_default_arg_parity(stage_p, guest_p, kits_dir)
    behavior_issues = check_behavior_parity(behavior_p, browser_p, objects_p, stage_p)
    heavy_import_issues = check_guest_heavy_imports(guest_p)
    ok = (
        len(uncategorized_missing) == 0
        and len(missing_v6_bridged) == 0
        and len(missing_kit_bridged) == 0
        and len(drift_files) == 0
        and len(default_arg_issues) == 0
        and len(behavior_issues) == 0
        and len(heavy_import_issues) == 0
    )
    return {
        "ok": ok,
        "stage_public_methods": len(stage_methods),
        "guest_public_methods": len(guest_methods),
        "kit_bridged_methods": len(KIT_BRIDGED_METHODS),
        "v6_bridged_methods": len(V6_BRIDGED_METHODS),
        "host_only_allowlisted": len(HOST_ONLY_STAGE3D_METHODS),
        "uncategorized_missing": uncategorized_missing,
        "missing_v6_bridged": missing_v6_bridged,
        "missing_kit_bridged": missing_kit_bridged,
        "drift_files": drift_files,
        "default_arg_issues": default_arg_issues,
        "default_arg_allowlisted": default_arg_allowlisted,
        "behavior_issues": behavior_issues,
        "heavy_import_issues": heavy_import_issues,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail non-zero if any Stage3D/guest/host/behavior drift exists.")
    parser.add_argument("--write", "--generate", dest="write", action="store_true", help="Regenerate marked V6 bridge blocks.")
    parser.add_argument("--json", action="store_true", help="Emit JSON parity report.")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)

    if args.write:
        changed = []
        for path, block in (
            (args.root / "src" / "flint" / "sketch" / "_bridge.mojo", render_bridge_block()),
            (args.root / "src" / "flint" / "sketch" / "guest.mojo", render_guest_block()),
            (args.root / "src" / "flint" / "sketch" / "host.mojo", render_host_block()),
        ):
            if _replace_marked_block(path, block):
                changed.append(path.relative_to(args.root).as_posix())
        if not args.check:
            print(f"[gen_sketch_bridge] Updated {len(changed)} file(s): {', '.join(changed) or '(already up-to-date)'}")
            return 0

    report = run_check(args.root)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(
            f"[gen_sketch_bridge] {status}: Stage3D={report['stage_public_methods']} "
            f"guest={report['guest_public_methods']} kits={report['kit_bridged_methods']} "
            f"v6_bridged={report['v6_bridged_methods']} "
            f"host_only={report['host_only_allowlisted']} default_arg_issues={len(report['default_arg_issues'])}"
        )
        if report["uncategorized_missing"]:
            print("  Uncategorized missing Stage3D methods:", ", ".join(report["uncategorized_missing"]))
        if report["missing_v6_bridged"]:
            print("  Missing V6 bridged methods:", ", ".join(report["missing_v6_bridged"]))
        if report["missing_kit_bridged"]:
            print("  Missing kit bridged methods:", ", ".join(report["missing_kit_bridged"]))
        if report["drift_files"]:
            print("  Generated block drift in:", ", ".join(report["drift_files"]))
        if report["default_arg_issues"]:
            for issue in report["default_arg_issues"]:
                print("  Default-arg parity issue:", issue)
        if report["behavior_issues"]:
            for issue in report["behavior_issues"]:
                print("  BehaviorScene parity issue:", issue)
        if report["heavy_import_issues"]:
            for issue in report["heavy_import_issues"]:
                print("  Guest heavy import issue:", issue)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
