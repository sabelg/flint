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

BEGIN_MARKER = "# BEGIN GENERATED SKETCH BRIDGE V6 (tools/gen_sketch_bridge.py)"
END_MARKER = "# END GENERATED SKETCH BRIDGE V6"

# High-value Stage3D methods auto-generated across `_bridge.mojo`, `guest.mojo`, and `host.mojo`.
# Every method here uses POD/String/Vec3/List[Int]/List[UInt32]/ShaderParamBlock/StageMaterial
# types so guest `.so` sketches stay free of heavy engine/renderer/ECS imports (<2s compile).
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
    "set_foliage_field",
    "update_foliage_tramples",
    "clear_foliage_field",
    "bind_foliage_to_terrain_field",
    "scatter_biome",
    "add_splat_mesh",
    "set_stylized_lookdev",
    "capture_turntable_gif",
    "add_sdf",
    "add_terrain_field",
    "add_wfc_settlement",
    "add_wfc_settlement_on_terrain",
    "add_world_recipe",
    "add_cloth",
    "update_cloth",
    "add_rope",
    "update_rope",
    "add_xpbd_cloth",
    "update_xpbd_cloth",
    "add_xpbd_rope",
    "update_xpbd_rope",
    "submit_impostor_visbuffer",
)

# Host-only Stage3D methods that intentionally stay out of lightweight `.so` guests because they
# take or return heavy engine/ECS/procedural/renderer-internal types (documented with rationale).
# Adding any NEW public method to `Stage3D` without either bridging it or documenting it here
# immediately fails `--check`.
HOST_ONLY_STAGE3D_METHODS: Dict[str, str] = {
    "add_normal_decal": "Takes engine-internal DecalNormalBlendDesc from flint.render.decal",
    "capture_ab_comparison": "Host framebuffer pixel buffer comparison helper",
    "capture_pixels": "Host GPU readback returning raw full-frame pixel array",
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


def check_default_arg_parity(stage_path: Path, guest_path: Path) -> Tuple[List[str], List[str]]:
    """Checks parameter-name and default-argument parity for every shared `Stage3D` method.

    Returns `(errors, allowlisted_notes)`.
    """
    stage_sigs = extract_struct_method_signatures(stage_path, "Stage3D")
    guest_sigs = extract_struct_method_signatures(guest_path, "Stage3D")
    errors: List[str] = []
    notes: List[str] = []

    for name in sorted(set(stage_sigs) & set(guest_sigs)):
        s_overloads = stage_sigs[name]
        g_overloads = guest_sigs[name]
        if len(s_overloads) != len(g_overloads):
            errors.append(
                f"{name}: overload count mismatch (stage={len(s_overloads)}, guest={len(g_overloads)})"
            )
            continue
        for ov_idx, (s_params, g_params) in enumerate(zip(s_overloads, g_overloads)):
            if len(s_params) != len(g_params):
                errors.append(
                    f"{name}[{ov_idx}]: parameter count mismatch (stage={len(s_params)}, guest={len(g_params)})"
                )
                continue
            for (sp_name, sp_def), (gp_name, gp_def) in zip(s_params, g_params):
                if sp_name != gp_name:
                    errors.append(f"{name}: parameter name mismatch (stage='{sp_name}', guest='{gp_name}')")
                    continue
                if sp_def != gp_def:
                    allowed = KNOWN_DEFAULT_DRIFT_ALLOWLIST.get((name, sp_name))
                    if allowed is not None and allowed == (sp_def, gp_def):
                        notes.append(f"{name}.{sp_name}: tracked legacy default drift (stage={sp_def}, guest={gp_def})")
                    else:
                        errors.append(
                            f"{name}.{sp_name}: default argument mismatch (stage={sp_def!r}, guest={gp_def!r})"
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

    var set_hdri: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32, Float32, Int32) thin abi("C") -> Int32
    var set_clouds: def(Int, Float32, Vec3, Float32) thin abi("C") -> Int32
    var set_path_tracer: def(Int, Int32, Int, Int, Float32, Float32, Float32) thin abi("C") -> Int32
    var add_3dtiles_tileset: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32, Int) thin abi("C") -> Int
    var add_virtual_mesh: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Int, Float32) thin abi("C") -> Int
    var streaming_stats: def(Int, Pointer[GuestStreamingStats, MutAnyOrigin]) thin abi("C") -> None
    var streaming_loaded_mesh_ids: def(Int, Pointer[Int, MutAnyOrigin], Int) thin abi("C") -> Int
    var resident_cluster_ids: def(Int, Int, Pointer[Int, MutAnyOrigin], Int) thin abi("C") -> Int
    var resident_tile_uris: def(Int, Int, Pointer[UInt8, MutAnyOrigin], Int) thin abi("C") -> Int
    var clear: def(Int) thin abi("C") -> None
    var set_cdl_grade: def(Int, Vec3, Vec3, Vec3, Int32) thin abi("C") -> None
    var set_lut3d_preset: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32) thin abi("C") -> Int
    var clear_lut3d: def(Int) thin abi("C") -> None
    var export_flscn: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> Int32
    var export_web_tweaks_json: def(Int, Pointer[UInt8, MutAnyOrigin], Int) thin abi("C") -> Int
    var enable_audio: def(Int, Int32, Int, Int) thin abi("C") -> Int32
    var play_cycles: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32, Int) thin abi("C") -> Int
    var set_room_convolution: def(Int, Float32, Float32, Float32) thin abi("C") -> Int32
    var hotswap_surface_shader_spirv: def(
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
        Int,
        Pointer[UInt32, ImmutAnyOrigin],
        Int,
        Pointer[UInt32, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int32
    var set_surface_shader_params_by_id: def(Int, Int, Pointer[Float32, ImmutAnyOrigin]) thin abi("C") -> Int32
    var clear_foliage_field: def(Int) thin abi("C") -> None
    var add_splat_mesh: def(
        Int,
        Pointer[GuestMeshSpan, MutAnyOrigin],
        Pointer[UInt32, ImmutAnyOrigin],
        Int,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Vec3,
        Vec3,
        Vec3,
        Int,
        Int32,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var set_stylized_lookdev: def(
        Int,
        Pointer[GuestStylizedLookdevDesc, ImmutAnyOrigin],
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> None
    var capture_turntable_gif: def(
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
        Pointer[GuestTurntableConfig, ImmutAnyOrigin],
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int32
    var add_tearable_cloth: def(
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Int,
        Int32,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var update_tearable_cloth: def(
        Int,
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int32
    var add_tearable_rope: def(
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Int,
        Int,
        Int32,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var update_tearable_rope: def(
        Int,
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
        Int,
    ) thin abi("C") -> Int32
    var add_xpbd_cloth: def(
        Int,
        Pointer[Vec3, ImmutAnyOrigin],
        Int,
        Pointer[Int, ImmutAnyOrigin],
        Pointer[Int, ImmutAnyOrigin],
        Int,
        Int,
        Int,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Int,
        Int32,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var update_xpbd_cloth: def(
        Int,
        Int,
        Pointer[Vec3, ImmutAnyOrigin],
        Int,
        Pointer[Int, ImmutAnyOrigin],
        Pointer[Int, ImmutAnyOrigin],
        Int,
        Int,
        Int,
    ) thin abi("C") -> Int32
    var add_xpbd_rope: def(
        Int,
        Pointer[Vec3, ImmutAnyOrigin],
        Int,
        Float32,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Int,
        Int,
        Int32,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var update_xpbd_rope: def(
        Int,
        Int,
        Pointer[Vec3, ImmutAnyOrigin],
        Int,
        Float32,
        Int,
    ) thin abi("C") -> Int32
    var submit_impostor_visbuffer: def(
        Int,
        Pointer[Mat4, ImmutAnyOrigin],
        Int,
        Float32,
        Int,
        Pointer[UInt32, ImmutAnyOrigin],
        Int,
        Pointer[UInt32, ImmutAnyOrigin],
        Int,
        Pointer[UInt32, ImmutAnyOrigin],
        Int,
        Int,
        Vec3,
        Int,
    ) thin abi("C") -> Int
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
        var spv_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(spv_words.unsafe_ptr()) if len(spv_words) > 0 else 0
        )
        var rt_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(spv_rt_words.unsafe_ptr()) if len(spv_rt_words) > 0 else 0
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
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(raw.unsafe_ptr())),
        ) != 0
        keep(raw)
        return ok

    def set_surface_shader_params(mut self, mat: StageMaterial, params: ShaderParamBlock) -> Bool:
        return self.set_surface_shader_params_by_id(mat.shader_id, params)

    def set_foliage_field(mut self, disp: FoliageFieldDispatch, sys: FoliageFieldSystem) -> Int:
        self.clear_foliage_field()
        var total = len(disp.lod0_instances) + len(disp.lod1_instances)
        if total == 0:
            return 0
        self._foliage_blades = List[FoliageInstanceGpu](capacity=total)
        for i in range(len(disp.lod0_instances)):
            self._foliage_blades.append(disp.lod0_instances[i])
        for i in range(len(disp.lod1_instances)):
            self._foliage_blades.append(disp.lod1_instances[i])
        var blade_mesh = _guest_foliage_blade_mesh()
        var blade_mat = StageMaterial.pbr(Vec3(0.26, 0.48, 0.18), roughness=Float32(0.72), metallic=Float32(0.0))
        var uploaded = 0
        var offset = 0
        while offset < len(self._foliage_blades):
            var end = min(len(self._foliage_blades), offset + _GUEST_SCATTER_CHUNK)
            var mats = List[Mat4](capacity=end - offset)
            for i in range(offset, end):
                mats.append(_guest_foliage_blade_mat4(self._foliage_blades[i], sys.trample_stamps))
            var h = self.instances(blade_mesh, blade_mat, mats, cast_shadows=False)
            if h >= 0:
                self._foliage_handles.append(h)
                uploaded += len(mats)
            offset = end
        # Persist guest foliage handles in host StageStateResource across `_borrowed` frame ticks & hot-reloads
        self.state_set_i64("__flint_guest_foliage_n", Int64(len(self._foliage_handles)))
        for hi in range(len(self._foliage_handles)):
            self.state_set_i64("__flint_guest_foliage_h_" + String(hi), Int64(self._foliage_handles[hi]))
        return uploaded if uploaded > 0 else disp.total_visible_blades

    def update_foliage_tramples(mut self, sys: FoliageFieldSystem):
        if len(self._foliage_blades) == 0:
            return
        var bridged_n = Int(self.state_get_i64("__flint_guest_foliage_n", Int64(0)))
        for hi in range(max(0, bridged_n)):
            var bh = Int(self.state_get_i64("__flint_guest_foliage_h_" + String(hi), Int64(-1)))
            if bh >= 0:
                _ = self.remove(bh)
        for i in range(len(self._foliage_handles)):
            _ = self.remove(self._foliage_handles[i])
        self._foliage_handles.clear()
        var blade_mesh = _guest_foliage_blade_mesh()
        var blade_mat = StageMaterial.pbr(Vec3(0.26, 0.48, 0.18), roughness=Float32(0.72), metallic=Float32(0.0))
        var offset = 0
        while offset < len(self._foliage_blades):
            var end = min(len(self._foliage_blades), offset + _GUEST_SCATTER_CHUNK)
            var mats = List[Mat4](capacity=end - offset)
            for i in range(offset, end):
                mats.append(_guest_foliage_blade_mat4(self._foliage_blades[i], sys.trample_stamps))
            var h = self.instances(blade_mesh, blade_mat, mats, cast_shadows=False)
            if h >= 0:
                self._foliage_handles.append(h)
            offset = end
        self.state_set_i64("__flint_guest_foliage_n", Int64(len(self._foliage_handles)))
        for hi in range(len(self._foliage_handles)):
            self.state_set_i64("__flint_guest_foliage_h_" + String(hi), Int64(self._foliage_handles[hi]))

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
        self._foliage_blades.clear()
        if self._valid():
            self._bridge()[unsafe_offset=0].v6_ext.clear_foliage_field(self._host_ctx)

    def bind_foliage_to_terrain_field(
        mut self,
        tf: TerrainField,
        mut fsys: FoliageFieldSystem,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        frustum_cos_limit: Float32 = -0.25,
        min_normal_y: Float32 = 0.65,
        exclusion_threshold: Float32 = 0.15,
    ) -> Int:
        var disp = fsys.generate_and_cull_on_terrain_field(
            tf,
            cam_pos,
            cam_fwd,
            frustum_cos_limit=frustum_cos_limit,
            min_normal_y=min_normal_y,
            exclusion_threshold=exclusion_threshold,
        )
        var uploaded = self.set_foliage_field(disp, fsys)
        return uploaded if uploaded > 0 else disp.total_visible_blades

    def scatter_biome(
        mut self,
        graph: BiomeScatterGraph,
        surface_mesh: NativeMesh,
        layer_meshes: List[NativeMesh],
        layer_mats: List[StageMaterial],
        parent: Int = -1,
        cast_shadows: Bool = True,
    ) -> Tuple[List[Int], BiomeScatterResult]:
        var res = graph.evaluate(surface_mesh)
        var roots = List[Int]()
        var n_layers = min(len(graph.layers), min(len(layer_meshes), len(layer_mats)))
        for li in range(n_layers):
            var mats_list = List[Mat4]()
            for ii in range(len(res.instances)):
                if res.instances[ii].layer_id == li:
                    mats_list.append(res.instances[ii].to_mat4())
            if len(mats_list) > 0:
                var h = self.instances(
                    layer_meshes[li], layer_mats[li], mats_list, parent=parent, cast_shadows=cast_shadows
                )
                roots.append(h)
            else:
                roots.append(-1)
        return (roots^, res^)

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
        var splat_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(splat_weights_u24.unsafe_ptr()) if len(splat_weights_u24) > 0 else 0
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

    def set_stylized_lookdev(mut self, cfg: StylizedLookdevConfig):
        if not self._valid():
            return
        var desc = GuestStylizedLookdevDesc(
            flags=cfg.flags,
            ink_color=cfg.ink_color,
            ink_thickness_px=cfg.ink_thickness_px,
            ink_depth_thresh=cfg.ink_depth_thresh,
            ink_normal_thresh=cfg.ink_normal_thresh,
            ink_strength=cfg.ink_strength,
            ink_use_visbuffer_id=Int32(1) if cfg.ink_use_visbuffer_id else Int32(0),
            kuwahara_radius_px=cfg.kuwahara_radius_px,
            kuwahara_anisotropy=cfg.kuwahara_anisotropy,
            kuwahara_sharpness=cfg.kuwahara_sharpness,
            kuwahara_strength=cfg.kuwahara_strength,
            hatch_density=cfg.hatch_density,
            hatch_strength=cfg.hatch_strength,
            halftone_dot_scale=cfg.halftone_dot_scale,
            halftone_strength=cfg.halftone_strength,
            paper_tint=cfg.paper_tint,
            lut_slot=cfg.lut_slot,
            lut_intensity=cfg.lut_intensity,
        )
        var sp = _str_span(cfg.lut_preset)
        self._bridge()[unsafe_offset=0].v6_ext.set_stylized_lookdev(
            self._host_ctx,
            Pointer[GuestStylizedLookdevDesc, ImmutAnyOrigin](unsafe_from_address=Int(Pointer(to=desc))),
            sp[0],
            sp[1],
        )
        keep(desc)
        keep(cfg)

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
                Pointer[GuestTurntableConfig, ImmutAnyOrigin](unsafe_from_address=Int(Pointer(to=cfg_local))),
                osp[0],
                osp[1],
            )
            != 0
        )
        keep(cfg_local)
        keep(gif_path)
        keep(out_dir)
        return ok

    def add_sdf(
        mut self,
        graph: SdfGraph,
        cfg: SdfDcConfig,
        mat: StageMaterial,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "sdf_mesh",
        apply_weathering: Bool = False,
        weathering_cfg: WeatheringConfig = WeatheringConfig.default(),
    ) -> Int:
        var mesh = contour_sdf(graph, cfg)
        if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
            return -1
        if apply_weathering:
            var analysis = analyze_mesh_weathering(mesh, weathering_cfg)
            var splats = analysis.to_splat_weights_u24()
            return self.add_splat_mesh(
                mesh,
                splats,
                mat,
                pos=pos,
                rot_deg=rot_deg,
                scale=scale,
                parent=parent,
                cast_shadows=cast_shadows,
                name=name,
            )
        return self.add(
            mesh, mat, pos=pos, rot_deg=rot_deg, scale=scale, parent=parent, cast_shadows=cast_shadows, name=name
        )

    def add_terrain_field(
        mut self,
        tf: TerrainField,
        mat: StageMaterial,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        name: String = "terrain_field",
    ) -> Int:
        var mesh = tf.to_native_mesh()
        if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
            return -1
        return self.add_splat_mesh(mesh, tf.splat_u24, mat, pos=pos, name=name)

    def add_wfc_settlement(
        mut self,
        grid: WfcGrid3D,
        res: WfcSolveResult,
        mat: StageMaterial,
        origin: Vec3 = Vec3(),
        cell_size: Float32 = 6.0,
        story_height: Float32 = 4.0,
        name: String = "wfc_settlement",
    ) -> Int:
        var mesh = build_wfc_settlement_mesh(grid, res, origin, cell_size, story_height)
        if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
            return -1
        var w_an = analyze_mesh_weathering(mesh, WeatheringConfig.default(origin.y))
        return self.add_splat_mesh(mesh, w_an.to_splat_weights_u24(), mat, name=name)

    def add_wfc_settlement_on_terrain(
        mut self,
        grid: WfcGrid3D,
        res: WfcSolveResult,
        terrain: TerrainField,
        mat: StageMaterial,
        origin: Vec3 = Vec3(),
        cell_size: Float32 = 6.0,
        story_height: Float32 = 4.0,
        max_slope: Float32 = 0.72,
        name: String = "wfc_settlement",
    ) -> Int:
        var mesh = build_wfc_settlement_mesh_on_terrain(
            grid, res, terrain, origin, cell_size, story_height, max_slope
        )
        if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
            return -1
        var w_an = analyze_mesh_weathering(mesh, WeatheringConfig.default(origin.y))
        return self.add_splat_mesh(mesh, w_an.to_splat_weights_u24(), mat, name=name)

    def add_world_recipe(
        mut self,
        mut recipe: WorldRecipeGraph,
        terrain_mat: StageMaterial,
        road_mat: StageMaterial,
        river_mat: StageMaterial,
        bridge_mat: StageMaterial,
        settlement_mat: StageMaterial,
        sdf_mat: StageMaterial,
        sdf_pos: Vec3 = Vec3(),
    ) -> WorldRecipeOutput:
        var out = recipe.evaluate()
        if out.terrain_mesh.vertex_count() >= 3 and out.terrain_mesh.triangle_count() > 0:
            if len(out.terrain_splats) == out.terrain_mesh.vertex_count():
                _ = self.add_splat_mesh(out.terrain_mesh, out.terrain_splats, terrain_mat, name="recipe_terrain")
            else:
                _ = self.add(out.terrain_mesh, terrain_mat, name="recipe_terrain")
        if out.road_mesh.vertex_count() >= 3 and out.road_mesh.triangle_count() > 0:
            _ = self.add(out.road_mesh, road_mat, name="recipe_road")
        if out.river_mesh.vertex_count() >= 3 and out.river_mesh.triangle_count() > 0:
            _ = self.add(out.river_mesh, river_mat, name="recipe_river")
        if out.bridge_mesh.vertex_count() >= 3 and out.bridge_mesh.triangle_count() > 0:
            _ = self.add(out.bridge_mesh, bridge_mat, name="recipe_bridge")
        if out.settlement_mesh.vertex_count() >= 3 and out.settlement_mesh.triangle_count() > 0:
            if len(out.settlement_splats) == out.settlement_mesh.vertex_count():
                _ = self.add_splat_mesh(
                    out.settlement_mesh, out.settlement_splats, settlement_mat, name="recipe_settlement"
                )
            else:
                _ = self.add(out.settlement_mesh, settlement_mat, name="recipe_settlement")
        if out.urban_block_mesh.vertex_count() >= 3 and out.urban_block_mesh.triangle_count() > 0:
            _ = self.add(out.urban_block_mesh, settlement_mat, name="recipe_urban_block")
        if out.urban_block.windowbox_facade_mesh.triangle_count() > 0 and len(out.urban_block.windowbox_albedo_512) >= 512 * 512:
            var wb_mat = StageMaterial.pbr(Vec3(0.85, 0.88, 0.92), roughness=Float32(0.24), metallic=Float32(0.12))
            wb_mat.pending_albedo_px = out.urban_block.windowbox_albedo_512.copy()
            wb_mat.pending_albedo_w = 512
            wb_mat.pending_albedo_h = 512
            if len(out.urban_block.windowbox_normal_512) >= 512 * 512:
                wb_mat.pending_normal_px = out.urban_block.windowbox_normal_512.copy()
                wb_mat.pending_normal_w = 512
                wb_mat.pending_normal_h = 512
            if len(out.urban_block.windowbox_orm_512) >= 512 * 512:
                wb_mat.pending_orm_px = out.urban_block.windowbox_orm_512.copy()
                wb_mat.pending_orm_w = 512
                wb_mat.pending_orm_h = 512
            if len(out.urban_block.windowbox_emissive_512) >= 512 * 512:
                wb_mat.pending_emissive_px = out.urban_block.windowbox_emissive_512.copy()
                wb_mat.pending_emissive_w = 512
                wb_mat.pending_emissive_h = 512
                wb_mat.asset.emissive = Vec3(1.0, 0.92, 0.78) * Float32(1.4)
            _ = self.add(out.urban_block.windowbox_facade_mesh, wb_mat, name="recipe_urban_windowboxes")
        if out.urban_block.billboard_sign_mesh.triangle_count() > 0 and len(out.urban_block.billboard_rgba_512) >= 512 * 512:
            var bb_mat = StageMaterial.pbr(Vec3(1.0, 1.0, 1.0), roughness=Float32(0.30), metallic=Float32(0.20))
            bb_mat.pending_albedo_px = out.urban_block.billboard_rgba_512.copy()
            bb_mat.pending_albedo_w = 512
            bb_mat.pending_albedo_h = 512
            bb_mat.pending_emissive_px = out.urban_block.billboard_rgba_512.copy()
            bb_mat.pending_emissive_w = 512
            bb_mat.pending_emissive_h = 512
            bb_mat.asset.emissive = Vec3(1.0, 1.0, 1.0) * Float32(1.8)
            _ = self.add(out.urban_block.billboard_sign_mesh, bb_mat, name="recipe_urban_billboards")
        if out.city_program_mesh.vertex_count() >= 3 and out.city_program_mesh.triangle_count() > 0:
            _ = self.add(out.city_program_mesh, settlement_mat, name="recipe_city_program")
        if len(out.brush_level_material_meshes) > 0:
            for bi in range(len(out.brush_level_material_meshes)):
                ref bm = out.brush_level_material_meshes[bi]
                if bm.vertex_count() >= 3 and bm.triangle_count() > 0:
                    var mname = (
                        out.brush_level_material_names[bi]
                        if bi < len(out.brush_level_material_names)
                        else String(bi)
                    )
                    _ = self.add(bm, settlement_mat, name="recipe_brush_" + mname)
        elif out.brush_level_mesh.vertex_count() >= 3 and out.brush_level_mesh.triangle_count() > 0:
            _ = self.add(out.brush_level_mesh, settlement_mat, name="recipe_brush_level")
        if out.sdf_prop_mesh.vertex_count() >= 3 and out.sdf_prop_mesh.triangle_count() > 0:
            if len(out.sdf_splats) == out.sdf_prop_mesh.vertex_count():
                _ = self.add_splat_mesh(
                    out.sdf_prop_mesh, out.sdf_splats, sdf_mat, pos=sdf_pos, name="recipe_sdf_prop"
                )
            else:
                _ = self.add(out.sdf_prop_mesh, sdf_mat, pos=sdf_pos, name="recipe_sdf_prop")
        var eco_scatter = out.scatter_result.copy()
        var eco_biome = out.ecology_result.biome_name if out.ecology_result.biome_name.byte_length() > 0 else String("temperate")
        if len(eco_scatter.instances) == 0 and len(out.ecology_result.plants) > 0:
            eco_scatter = BiomeScatterResult(4)
            for pi in range(len(out.ecology_result.plants)):
                ref p = out.ecology_result.plants[pi]
                eco_scatter.instances.append(
                    BiomeInstance(
                        Vec3(p.x, p.y, p.z),
                        Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), p.yaw_rad),
                        Vec3(p.scale, p.scale, p.scale),
                        p.species_role,
                        p.species_role,
                        -1,
                        Vec3(1.0, 1.0, 1.0),
                        Vec3(0.0, 1.0, 0.0),
                        p.age_years,
                        p.canopy_radius,
                        p.light_exposure,
                        p.species_role,
                    )
                )
        if len(eco_scatter.instances) > 0:
            var prev_eco_n = Int(self.state_get_i64("__flint_guest_eco_n", Int64(0)))
            for eh in range(max(0, prev_eco_n)):
                var old_h = Int(self.state_get_i64("__flint_guest_eco_h_" + String(eh), Int64(-1)))
                if old_h >= 0:
                    _ = self.remove(old_h)
            var active_cam = self.camera_eye()
            _ = out.ecology_batches.build_batches(
                eco_scatter,
                eco_biome,
                active_cam,
                Float32(80.0),
                Float32(120.0),
                42,
                True,
            )
            var bark_mat = StageMaterial.pbr(Vec3(0.38, 0.29, 0.22), roughness=Float32(0.88), metallic=Float32(0.0))
            if len(out.ecology_batches.cache.bark_rgba_256) >= 256 * 256:
                bark_mat.pending_albedo_px = out.ecology_batches.cache.bark_rgba_256.copy()
                bark_mat.pending_albedo_w = 256
                bark_mat.pending_albedo_h = 256
            if len(out.ecology_batches.cache.bark_normal_rgba_256) >= 256 * 256:
                bark_mat.pending_normal_px = out.ecology_batches.cache.bark_normal_rgba_256.copy()
                bark_mat.pending_normal_w = 256
                bark_mat.pending_normal_h = 256
            var oak_mat = StageMaterial.pbr(Vec3(0.32, 0.50, 0.24), roughness=Float32(0.68), metallic=Float32(0.0))
            if len(out.ecology_batches.cache.oak_sprig_rgba_512) >= 512 * 512:
                oak_mat.pending_albedo_px = out.ecology_batches.cache.oak_sprig_rgba_512.copy()
                oak_mat.pending_albedo_w = 512
                oak_mat.pending_albedo_h = 512
            if len(out.ecology_batches.cache.oak_sprig_normal_rgba_512) >= 512 * 512:
                oak_mat.pending_normal_px = out.ecology_batches.cache.oak_sprig_normal_rgba_512.copy()
                oak_mat.pending_normal_w = 512
                oak_mat.pending_normal_h = 512
            var conifer_mat = StageMaterial.pbr(Vec3(0.22, 0.38, 0.22), roughness=Float32(0.72), metallic=Float32(0.0))
            if len(out.ecology_batches.cache.conifer_sprig_rgba_512) >= 512 * 512:
                conifer_mat.pending_albedo_px = out.ecology_batches.cache.conifer_sprig_rgba_512.copy()
                conifer_mat.pending_albedo_w = 512
                conifer_mat.pending_albedo_h = 512
            if len(out.ecology_batches.cache.conifer_sprig_normal_rgba_512) >= 512 * 512:
                conifer_mat.pending_normal_px = out.ecology_batches.cache.conifer_sprig_normal_rgba_512.copy()
                conifer_mat.pending_normal_w = 512
                conifer_mat.pending_normal_h = 512
            var palm_mat = StageMaterial.pbr(Vec3(0.38, 0.56, 0.24), roughness=Float32(0.62), metallic=Float32(0.0))
            if len(out.ecology_batches.cache.palm_sprig_rgba_512) >= 512 * 512:
                palm_mat.pending_albedo_px = out.ecology_batches.cache.palm_sprig_rgba_512.copy()
                palm_mat.pending_albedo_w = 512
                palm_mat.pending_albedo_h = 512
            if len(out.ecology_batches.cache.palm_sprig_normal_rgba_512) >= 512 * 512:
                palm_mat.pending_normal_px = out.ecology_batches.cache.palm_sprig_normal_rgba_512.copy()
                palm_mat.pending_normal_w = 512
                palm_mat.pending_normal_h = 512
            var spawned_eco = List[Int]()
            for bi in range(len(out.ecology_batches.batches)):
                ref batch = out.ecology_batches.batches[bi]
                if batch.asset_idx < 0 or batch.asset_idx >= len(out.ecology_batches.cache.assets) or len(batch.instances) == 0:
                    continue
                ref asset = out.ecology_batches.cache.assets[batch.asset_idx]
                var mats_list = List[Mat4](capacity=len(batch.instances))
                for ii in range(len(batch.instances)):
                    var tr = batch.instances[ii]
                    var sc = max(Float32(0.25), tr.scale)
                    mats_list.append(
                        trs(
                            Vec3(tr.x, tr.y, tr.z),
                            Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), tr.yaw_rad),
                            Vec3(sc, sc, sc),
                        )
                    )
                if batch.lod_state == PLANT_LOD_IMPOSTOR:
                    var eff_grid_n = max(2, asset.impostor_grid_n)
                    var ih = self.submit_impostor_visbuffer(
                        mats_list,
                        asset.impostor_radius,
                        eff_grid_n,
                        asset.impostor_rgba,
                        asset.impostor_normal_rgba,
                        asset.impostor_depth_rgba,
                        asset.impostor_dim,
                        asset.impostor_center,
                        batch.asset_idx,
                    )
                    if ih >= 0:
                        spawned_eco.append(ih)
                else:
                    var leaf_mat = oak_mat.copy()
                    if asset.foliage_style == SPECIES_FOLIAGE_CONIFER:
                        leaf_mat = conifer_mat.copy()
                    elif asset.foliage_style == SPECIES_FOLIAGE_PALM:
                        leaf_mat = palm_mat.copy()
                    if asset.trunk_mesh.triangle_count() > 0:
                        var th = self.instances(asset.trunk_mesh, bark_mat, mats_list)
                        if th >= 0:
                            spawned_eco.append(th)
                    if asset.leaf_mesh.triangle_count() > 0:
                        # Propagate `EcologyInstanceTransform.tint` into quantized guest foliage materials (#079)
                        var tint_keys = List[Int]()
                        var tint_rgb = List[Vec3]()
                        var tint_buckets = List[List[Mat4]]()
                        for ii in range(len(batch.instances)):
                            var tr = batch.instances[ii]
                            var t_r = max(Float32(0.05), min(Float32(2.0), tr.tint.x))
                            var t_g = max(Float32(0.05), min(Float32(2.0), tr.tint.y))
                            var t_b = max(Float32(0.05), min(Float32(2.0), tr.tint.z))
                            var rq = Int(t_r * Float32(16.0) + Float32(0.5))
                            var gq = Int(t_g * Float32(16.0) + Float32(0.5))
                            var bq = Int(t_b * Float32(16.0) + Float32(0.5))
                            var tkey = (rq << 16) | (gq << 8) | bq
                            var b_found = -1
                            for ti in range(len(tint_keys)):
                                if tint_keys[ti] == tkey:
                                    b_found = ti
                                    break
                            if b_found < 0:
                                b_found = len(tint_keys)
                                tint_keys.append(tkey)
                                tint_rgb.append(Vec3(t_r, t_g, t_b))
                                tint_buckets.append(List[Mat4]())
                            tint_buckets[b_found].append(mats_list[ii].copy())
                        for ti in range(len(tint_buckets)):
                            var tinted_leaf = leaf_mat.copy()
                            var tcol = tint_rgb[ti]
                            tinted_leaf.base_color = Vec3(
                                min(Float32(4.0), tinted_leaf.base_color.x * tcol.x),
                                min(Float32(4.0), tinted_leaf.base_color.y * tcol.y),
                                min(Float32(4.0), tinted_leaf.base_color.z * tcol.z),
                            )
                            var lh = self.instances(asset.leaf_mesh, tinted_leaf, tint_buckets[ti])
                            if lh >= 0:
                                spawned_eco.append(lh)
            self.state_set_i64("__flint_guest_eco_n", Int64(len(spawned_eco)))
            for eh in range(len(spawned_eco)):
                self.state_set_i64("__flint_guest_eco_h_" + String(eh), Int64(spawned_eco[eh]))
        return out^

    def add_cloth(
        mut self,
        cloth: TearableClothComponent,
        mat: StageMaterial,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "tearable_cloth",
    ) -> Int:
        if not self._valid() or len(cloth.cloth.position) < 3:
            return -1
        var bw = BlobWriter()
        cloth.write_bin(bw)
        if len(bw.data) == 0:
            return -1
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var sp = _str_span(name)
        var bptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(bw.data.unsafe_ptr()))
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_tearable_cloth(
            self._host_ctx,
            bptr,
            len(bw.data),
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            parent,
            Int32(1) if cast_shadows else Int32(0),
            sp[0],
            sp[1],
        )
        keep(bw)
        keep(mdesc)
        keep(mat)
        keep(name)
        return h

    def update_cloth(mut self, handle: Int, cloth: TearableClothComponent) -> Bool:
        if not self._valid() or len(cloth.cloth.position) < 3:
            return False
        var bw = BlobWriter()
        cloth.write_bin(bw)
        if len(bw.data) == 0:
            return False
        var bptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(bw.data.unsafe_ptr()))
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.update_tearable_cloth(
                self._host_ctx,
                handle,
                bptr,
                len(bw.data),
            )
            != 0
        )
        keep(bw)
        return ok

    def add_rope(
        mut self,
        rope: TearableRopeComponent,
        mat: StageMaterial,
        sides: Int = 6,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "tearable_rope",
    ) -> Int:
        if not self._valid() or len(rope.rope.position) < 2:
            return -1
        var bw = BlobWriter()
        rope.write_bin(bw)
        if len(bw.data) == 0:
            return -1
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var sp = _str_span(name)
        var bptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(bw.data.unsafe_ptr()))
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_tearable_rope(
            self._host_ctx,
            bptr,
            len(bw.data),
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            sides,
            parent,
            Int32(1) if cast_shadows else Int32(0),
            sp[0],
            sp[1],
        )
        keep(bw)
        keep(mdesc)
        keep(mat)
        keep(name)
        return h

    def update_rope(mut self, handle: Int, rope: TearableRopeComponent, sides: Int = 6) -> Bool:
        if not self._valid() or len(rope.rope.position) < 2:
            return False
        var bw = BlobWriter()
        rope.write_bin(bw)
        if len(bw.data) == 0:
            return False
        var bptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(bw.data.unsafe_ptr()))
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.update_tearable_rope(
                self._host_ctx,
                handle,
                bptr,
                len(bw.data),
                sides,
            )
            != 0
        )
        keep(bw)
        return ok

    def add_xpbd_cloth(
        mut self,
        cloth: TearableClothComponent,
        mat: StageMaterial,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "xpbd_cloth",
    ) -> Int:
        return self.add_cloth(cloth, mat, parent=parent, cast_shadows=cast_shadows, name=name)

    def add_xpbd_cloth(
        mut self,
        cloth: ClothMeshComponent,
        mat: StageMaterial,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "xpbd_cloth",
    ) -> Int:
        if not self._valid() or len(cloth.mesh.position) < 3:
            return -1
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var sp = _str_span(name)
        var pos_ptr = Pointer[Vec3, ImmutAnyOrigin](unsafe_from_address=Int(cloth.mesh.position.unsafe_ptr()))
        var n_links = min(len(cloth.mesh.link_a), len(cloth.mesh.link_b))
        var la_ptr = Pointer[Int, ImmutAnyOrigin](
            unsafe_from_address=Int(cloth.mesh.link_a.unsafe_ptr()) if n_links > 0 else 0
        )
        var lb_ptr = Pointer[Int, ImmutAnyOrigin](
            unsafe_from_address=Int(cloth.mesh.link_b.unsafe_ptr()) if n_links > 0 else 0
        )
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_xpbd_cloth(
            self._host_ctx,
            pos_ptr,
            len(cloth.mesh.position),
            la_ptr,
            lb_ptr,
            n_links,
            cloth.grid_cols,
            cloth.grid_rows,
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            parent,
            Int32(1) if cast_shadows else Int32(0),
            sp[0],
            sp[1],
        )
        keep(mdesc)
        keep(cloth)
        keep(mat)
        keep(name)
        return h

    def update_xpbd_cloth(mut self, handle: Int, cloth: TearableClothComponent) -> Bool:
        return self.update_cloth(handle, cloth)

    def update_xpbd_cloth(mut self, handle: Int, cloth: ClothMeshComponent) -> Bool:
        if not self._valid() or len(cloth.mesh.position) < 3:
            return False
        var pos_ptr = Pointer[Vec3, ImmutAnyOrigin](unsafe_from_address=Int(cloth.mesh.position.unsafe_ptr()))
        var n_links = min(len(cloth.mesh.link_a), len(cloth.mesh.link_b))
        var la_ptr = Pointer[Int, ImmutAnyOrigin](
            unsafe_from_address=Int(cloth.mesh.link_a.unsafe_ptr()) if n_links > 0 else 0
        )
        var lb_ptr = Pointer[Int, ImmutAnyOrigin](
            unsafe_from_address=Int(cloth.mesh.link_b.unsafe_ptr()) if n_links > 0 else 0
        )
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.update_xpbd_cloth(
                self._host_ctx,
                handle,
                pos_ptr,
                len(cloth.mesh.position),
                la_ptr,
                lb_ptr,
                n_links,
                cloth.grid_cols,
                cloth.grid_rows,
            )
            != 0
        )
        keep(cloth)
        return ok

    def add_xpbd_rope(
        mut self,
        rope: TearableRopeComponent,
        mat: StageMaterial,
        sides: Int = 6,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "xpbd_rope",
    ) -> Int:
        return self.add_rope(rope, mat, sides=sides, parent=parent, cast_shadows=cast_shadows, name=name)

    def add_xpbd_rope(
        mut self,
        rope: RopeChainComponent,
        mat: StageMaterial,
        sides: Int = 6,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "xpbd_rope",
    ) -> Int:
        if not self._valid() or len(rope.chain.position) < 2:
            return -1
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var sp = _str_span(name)
        var pos_ptr = Pointer[Vec3, ImmutAnyOrigin](unsafe_from_address=Int(rope.chain.position.unsafe_ptr()))
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_xpbd_rope(
            self._host_ctx,
            pos_ptr,
            len(rope.chain.position),
            rope.visual_radius,
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            sides,
            parent,
            Int32(1) if cast_shadows else Int32(0),
            sp[0],
            sp[1],
        )
        keep(mdesc)
        keep(rope)
        keep(mat)
        keep(name)
        return h

    def update_xpbd_rope(mut self, handle: Int, rope: TearableRopeComponent, sides: Int = 6) -> Bool:
        return self.update_rope(handle, rope, sides=sides)

    def update_xpbd_rope(mut self, handle: Int, rope: RopeChainComponent, sides: Int = 6) -> Bool:
        if not self._valid() or len(rope.chain.position) < 2:
            return False
        var pos_ptr = Pointer[Vec3, ImmutAnyOrigin](unsafe_from_address=Int(rope.chain.position.unsafe_ptr()))
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.update_xpbd_rope(
                self._host_ctx,
                handle,
                pos_ptr,
                len(rope.chain.position),
                rope.visual_radius,
                sides,
            )
            != 0
        )
        keep(rope)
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
        var t_ptr = Pointer[Mat4, ImmutAnyOrigin](unsafe_from_address=Int(transforms.unsafe_ptr()))
        var alb_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(albedo_px.unsafe_ptr()) if len(albedo_px) > 0 else 0
        )
        var nrm_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(normal_px.unsafe_ptr()) if len(normal_px) > 0 else 0
        )
        var dep_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(depth_px.unsafe_ptr()) if len(depth_px) > 0 else 0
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
    path_ptr: Pointer[UInt8, ImmutAnyOrigin],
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
    path_ptr: Pointer[UInt8, ImmutAnyOrigin],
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
    path_ptr: Pointer[UInt8, ImmutAnyOrigin],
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
    host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int, intensity: Float32
) abi("C") -> Int:
    var name = _read_c_str(name_ptr, name_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_lut3d_preset(name, intensity=intensity)


def _c_v6_clear_lut3d(host_ctx: Int) abi("C") -> None:
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.clear_lut3d()


def _c_v6_export_flscn(
    host_ctx: Int, path_ptr: Pointer[UInt8, ImmutAnyOrigin], path_len: Int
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
    code_ptr: Pointer[UInt8, ImmutAnyOrigin],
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
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
    shader_id: Int,
    spv_ptr: Pointer[UInt32, ImmutAnyOrigin],
    spv_len: Int,
    rt_ptr: Pointer[UInt32, ImmutAnyOrigin],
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
    host_ctx: Int, shader_id: Int, params_ptr: Pointer[Float32, ImmutAnyOrigin]
) abi("C") -> Int32:
    if Int(params_ptr) == 0:
        return Int32(0)
    var block = ShaderParamBlock()
    for i in range(16):
        block.values[i] = params_ptr[unsafe_offset=i]
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_surface_shader_params_by_id(
        shader_id, block
    ) else Int32(0)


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
    splat_ptr: Pointer[UInt32, ImmutAnyOrigin],
    splat_len: Int,
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    pos: Vec3,
    rot_deg: Vec3,
    scale: Vec3,
    parent: Int,
    cast_shadows: Int32,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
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
    desc_ptr: Pointer[GuestStylizedLookdevDesc, ImmutAnyOrigin],
    lut_preset_ptr: Pointer[UInt8, ImmutAnyOrigin],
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
    gif_path_ptr: Pointer[UInt8, ImmutAnyOrigin],
    gif_path_len: Int,
    cfg_ptr: Pointer[GuestTurntableConfig, ImmutAnyOrigin],
    out_dir_ptr: Pointer[UInt8, ImmutAnyOrigin],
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


def _reconstruct_particle_mesh(
    pos_ptr: Pointer[Vec3, ImmutAnyOrigin],
    pos_len: Int,
    link_a_ptr: Pointer[Int, ImmutAnyOrigin],
    link_b_ptr: Pointer[Int, ImmutAnyOrigin],
    link_len: Int,
) -> ParticleMesh:
    var pm = ParticleMesh()
    if Int(pos_ptr) != 0 and pos_len > 0:
        for i in range(pos_len):
            var p = pos_ptr[unsafe_offset=i]
            pm.position.append(p)
            pm.previous.append(p)
            pm.velocity.append(Vec3(0.0, 0.0, 0.0))
            pm.inv_mass.append(Float32(1.0))
            pm.radius.append(Float32(0.0))
            pm.floor.append(Float32(-1.0e9))
            pm.target.append(p)
            pm.power.append(Float32(0.0))
            pm.accel.append(Vec3(0.0, 0.0, 0.0))
    if Int(link_a_ptr) != 0 and Int(link_b_ptr) != 0 and link_len > 0:
        for i in range(link_len):
            pm.link_a.append(link_a_ptr[unsafe_offset=i])
            pm.link_b.append(link_b_ptr[unsafe_offset=i])
    return pm^


def _c_v6_add_tearable_cloth(
    host_ctx: Int,
    blob_ptr: Pointer[UInt8, ImmutAnyOrigin],
    blob_len: Int,
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    parent: Int,
    cast_shadows: Int32,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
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
    blob_ptr: Pointer[UInt8, ImmutAnyOrigin],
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
    blob_ptr: Pointer[UInt8, ImmutAnyOrigin],
    blob_len: Int,
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    sides: Int,
    parent: Int,
    cast_shadows: Int32,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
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
    blob_ptr: Pointer[UInt8, ImmutAnyOrigin],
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


def _c_v6_add_xpbd_cloth(
    host_ctx: Int,
    pos_ptr: Pointer[Vec3, ImmutAnyOrigin],
    pos_len: Int,
    link_a_ptr: Pointer[Int, ImmutAnyOrigin],
    link_b_ptr: Pointer[Int, ImmutAnyOrigin],
    link_len: Int,
    grid_cols: Int,
    grid_rows: Int,
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    parent: Int,
    cast_shadows: Int32,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
) abi("C") -> Int:
    if host_ctx == 0 or pos_len < 3:
        return -1
    var pm = _reconstruct_particle_mesh(pos_ptr, pos_len, link_a_ptr, link_b_ptr, link_len)
    var comp = ClothMeshComponent(pm^, grid_cols=grid_cols, grid_rows=grid_rows)
    var mat = _mat_from_desc(mat_desc_ptr)
    var name = _read_c_str(name_ptr, name_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_xpbd_cloth(
        comp, mat, parent=parent, cast_shadows=(cast_shadows != 0), name=name
    )


def _c_v6_update_xpbd_cloth(
    host_ctx: Int,
    handle: Int,
    pos_ptr: Pointer[Vec3, ImmutAnyOrigin],
    pos_len: Int,
    link_a_ptr: Pointer[Int, ImmutAnyOrigin],
    link_b_ptr: Pointer[Int, ImmutAnyOrigin],
    link_len: Int,
    grid_cols: Int,
    grid_rows: Int,
) abi("C") -> Int32:
    if host_ctx == 0 or pos_len < 3:
        return Int32(0)
    var pm = _reconstruct_particle_mesh(pos_ptr, pos_len, link_a_ptr, link_b_ptr, link_len)
    var comp = ClothMeshComponent(pm^, grid_cols=grid_cols, grid_rows=grid_rows)
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.update_xpbd_cloth(handle, comp) else Int32(0)


def _reconstruct_particle_chain(pos_ptr: Pointer[Vec3, ImmutAnyOrigin], pos_len: Int) -> ParticleChain:
    var pc = ParticleChain()
    if Int(pos_ptr) != 0 and pos_len > 0:
        for i in range(pos_len):
            var p = pos_ptr[unsafe_offset=i]
            pc.position.append(p)
            pc.previous.append(p)
            pc.velocity.append(Vec3(0.0, 0.0, 0.0))
            pc.inv_mass.append(Float32(1.0))
    return pc^


def _c_v6_add_xpbd_rope(
    host_ctx: Int,
    pos_ptr: Pointer[Vec3, ImmutAnyOrigin],
    pos_len: Int,
    visual_radius: Float32,
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    sides: Int,
    parent: Int,
    cast_shadows: Int32,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
) abi("C") -> Int:
    if host_ctx == 0 or pos_len < 2:
        return -1
    var pc = _reconstruct_particle_chain(pos_ptr, pos_len)
    var comp = RopeChainComponent(pc^, visual_radius=visual_radius)
    var mat = _mat_from_desc(mat_desc_ptr)
    var name = _read_c_str(name_ptr, name_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_xpbd_rope(
        comp, mat, sides=sides, parent=parent, cast_shadows=(cast_shadows != 0), name=name
    )


def _c_v6_update_xpbd_rope(
    host_ctx: Int,
    handle: Int,
    pos_ptr: Pointer[Vec3, ImmutAnyOrigin],
    pos_len: Int,
    visual_radius: Float32,
    sides: Int,
) abi("C") -> Int32:
    if host_ctx == 0 or pos_len < 2:
        return Int32(0)
    var pc = _reconstruct_particle_chain(pos_ptr, pos_len)
    var comp = RopeChainComponent(pc^, visual_radius=visual_radius)
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.update_xpbd_rope(handle, comp, sides=sides) else Int32(0)


def _c_v6_submit_impostor_visbuffer(
    host_ctx: Int,
    transforms_ptr: Pointer[Mat4, ImmutAnyOrigin],
    transforms_len: Int,
    radius: Float32,
    grid_n: Int,
    albedo_ptr: Pointer[UInt32, ImmutAnyOrigin],
    albedo_len: Int,
    normal_ptr: Pointer[UInt32, ImmutAnyOrigin],
    normal_len: Int,
    depth_ptr: Pointer[UInt32, ImmutAnyOrigin],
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
        clear_foliage_field=_c_v6_clear_foliage_field,
        add_splat_mesh=_c_v6_add_splat_mesh,
        set_stylized_lookdev=_c_v6_set_stylized_lookdev,
        capture_turntable_gif=_c_v6_capture_turntable_gif,
        add_tearable_cloth=_c_v6_add_tearable_cloth,
        update_tearable_cloth=_c_v6_update_tearable_cloth,
        add_tearable_rope=_c_v6_add_tearable_rope,
        update_tearable_rope=_c_v6_update_tearable_rope,
        add_xpbd_cloth=_c_v6_add_xpbd_cloth,
        update_xpbd_cloth=_c_v6_update_xpbd_cloth,
        add_xpbd_rope=_c_v6_add_xpbd_rope,
        update_xpbd_rope=_c_v6_update_xpbd_rope,
        submit_impostor_visbuffer=_c_v6_submit_impostor_visbuffer,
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


def check_behavior_parity(behavior_path: Path = BEHAVIOR_PATH) -> List[str]:
    """Ensures native `BehaviorScene.set_color` and `set_emission` forward to `set_material` and preserve existing materials."""
    issues: List[str] = []
    text = behavior_path.read_text(encoding="utf-8")
    for fn_name in ("set_color", "set_emission"):
        m = re.search(
            rf"^[ \t]+def[ \t]+{fn_name}\(.*?\n(.*?)(?=\n[ \t]+def[ \t]+|\Z)",
            text,
            re.M | re.S,
        )
        if not m:
            issues.append(f"BehaviorScene.{fn_name} not found in {behavior_path}")
            continue
        body = m.group(1)
        if "_ = handle" in body and "_ = rgb" in body:
            issues.append(f"BehaviorScene.{fn_name} is still a silent no-op on native branch")
        if "set_material" not in body:
            issues.append(f"BehaviorScene.{fn_name} does not forward to Stage3D.set_material on native branch")
        if "_existing_material_asset" not in body and "ren.materials" not in body:
            issues.append(
                f"BehaviorScene.{fn_name} overwrites MaterialAsset instead of preserving existing material properties"
            )
    return issues


def run_check(root: Path = ROOT) -> Dict[str, object]:
    stage_p = root / "src" / "flint" / "sketch" / "stage.mojo"
    guest_p = root / "src" / "flint" / "sketch" / "guest.mojo"
    bridge_p = root / "src" / "flint" / "sketch" / "_bridge.mojo"
    host_p = root / "src" / "flint" / "sketch" / "host.mojo"
    behavior_p = root / "src" / "flint" / "sketch" / "behavior.mojo"

    stage_methods = extract_struct_public_methods(stage_p, "Stage3D")
    guest_methods = set(extract_struct_public_methods(guest_p, "Stage3D"))

    uncategorized_missing = [
        m for m in stage_methods if m not in guest_methods and m not in HOST_ONLY_STAGE3D_METHODS
    ]
    missing_v6_bridged = [m for m in V6_BRIDGED_METHODS if m not in guest_methods]

    drift_files: List[str] = []
    for path, expected in (
        (bridge_p, render_bridge_block()),
        (guest_p, render_guest_block()),
        (host_p, render_host_block()),
    ):
        actual = _extract_marked_block(path.read_text(encoding="utf-8"))
        if actual != expected:
            drift_files.append(path.relative_to(root).as_posix())

    default_arg_issues, default_arg_allowlisted = check_default_arg_parity(stage_p, guest_p)
    behavior_issues = check_behavior_parity(behavior_p)
    ok = (
        len(uncategorized_missing) == 0
        and len(missing_v6_bridged) == 0
        and len(drift_files) == 0
        and len(default_arg_issues) == 0
        and len(behavior_issues) == 0
    )
    return {
        "ok": ok,
        "stage_public_methods": len(stage_methods),
        "guest_public_methods": len(guest_methods),
        "v6_bridged_methods": len(V6_BRIDGED_METHODS),
        "host_only_allowlisted": len(HOST_ONLY_STAGE3D_METHODS),
        "uncategorized_missing": uncategorized_missing,
        "missing_v6_bridged": missing_v6_bridged,
        "drift_files": drift_files,
        "default_arg_issues": default_arg_issues,
        "default_arg_allowlisted": default_arg_allowlisted,
        "behavior_issues": behavior_issues,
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
            f"guest={report['guest_public_methods']} v6_bridged={report['v6_bridged_methods']} "
            f"host_only={report['host_only_allowlisted']} default_arg_issues={len(report['default_arg_issues'])}"
        )
        if report["uncategorized_missing"]:
            print("  Uncategorized missing Stage3D methods:", ", ".join(report["uncategorized_missing"]))
        if report["missing_v6_bridged"]:
            print("  Missing V6 bridged methods:", ", ".join(report["missing_v6_bridged"]))
        if report["drift_files"]:
            print("  Generated block drift in:", ", ".join(report["drift_files"]))
        if report["default_arg_issues"]:
            for issue in report["default_arg_issues"]:
                print("  Default-arg parity issue:", issue)
        if report["behavior_issues"]:
            for issue in report["behavior_issues"]:
                print("  BehaviorScene parity issue:", issue)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
