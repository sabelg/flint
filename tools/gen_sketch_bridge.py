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
)

# Host-only Stage3D methods that intentionally stay out of lightweight `.so` guests because they
# take or return heavy engine/ECS/procedural/renderer-internal types (documented with rationale).
# Adding any NEW public method to `Stage3D` without either bridging it or documenting it here
# immediately fails `--check`.
HOST_ONLY_STAGE3D_METHODS: Dict[str, str] = {
    "add_normal_decal": "Takes engine-internal DecalNormalBlendDesc from flint.render.decal",
    "add_sdf": "Takes heavy procedural SdfGraph/SdfDcConfig/WeatheringConfig",
    "add_splat_mesh": "Host-side multi-layer terrain splat mesh upload",
    "add_terrain_field": "Takes heavy procedural TerrainField",
    "add_wfc_settlement": "Takes heavy procedural WfcGrid3D/WfcSolveResult",
    "add_wfc_settlement_on_terrain": "Takes heavy procedural WfcGrid3D/WfcSolveResult/TerrainField",
    "add_world_recipe": "Takes/returns heavy procedural WorldRecipeGraph/WorldRecipeOutput",
    "add_xpbd_cloth": "Takes physics ClothMeshComponent",
    "add_xpbd_rope": "Takes physics RopeChainComponent",
    "bind_foliage_to_terrain_field": "Takes procedural TerrainField & FoliageFieldSystem",
    "capture_ab_comparison": "Host framebuffer pixel buffer comparison helper",
    "capture_pixels": "Host GPU readback returning raw full-frame pixel array",
    "capture_turntable_gif": "Takes stage_capture.TurntableConfig host capture runner",
    "entity_of": "Returns raw ECS Entity (guest exposes entity_of_raw -> UInt64)",
    "handle_for": "Takes raw ECS Entity handle (host-side ECS lookup)",
    "latest_audio_telemetry": "Returns AudioReactiveTelemetry from audio subsystem",
    "resident_tile_uris": "Host-side 3D Tiles URI list inspection",
    "scatter_biome": "Takes/returns heavy procedural BiomeScatterGraph/BiomeScatterResult",
    "set_audio_telemetry": "Takes AudioReactiveTelemetry from audio subsystem",
    "set_biome_weather": "Takes BiomeWeatherState from audio/weather subsystem",
    "set_foliage_field": "Takes FoliageFieldDispatch/FoliageFieldSystem",
    "set_lut3d": "Takes CubeLut3D volume buffer (guests use set_lut3d_preset)",
    "set_stylized_lookdev": "Takes StylizedLookdevConfig from render.stylized_lookdev",
    "sync_audio_telemetry": "Takes host AudioServer reference",
    "tweaks": "Returns direct ref[self] TweakPanel (guests use tweak_* methods)",
    "update_foliage_tramples": "Takes FoliageFieldSystem",
    "update_xpbd_cloth": "Takes physics ClothMeshComponent",
    "update_xpbd_rope": "Takes physics RopeChainComponent",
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
KNOWN_DEFAULT_DRIFT_ALLOWLIST: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("play_cycles", "bus_id"): ("BUS_MUSIC", "1"),
}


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
struct SketchHostBridgeV6Ext(Copyable, ImplicitlyCopyable, Movable):
    \"\"\"Auto-generated v6 C-ABI vtable extension closing Stage3D <-> guest parity gaps.\"\"\"

    var set_hdri: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32, Float32, Int32) thin abi("C") -> Int32
    var set_clouds: def(Int, Float32, Vec3, Float32) thin abi("C") -> Int32
    var set_path_tracer: def(Int, Int32, Int, Int, Float32, Float32, Float32) thin abi("C") -> Int32
    var add_3dtiles_tileset: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32, Int) thin abi("C") -> Int
    var add_virtual_mesh: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Int, Float32) thin abi("C") -> Int
    var streaming_stats: def(Int, Pointer[GuestStreamingStats, MutAnyOrigin]) thin abi("C") -> None
    var streaming_loaded_mesh_ids: def(Int, Pointer[Int, MutAnyOrigin], Int) thin abi("C") -> Int
    var resident_cluster_ids: def(Int, Int, Pointer[Int, MutAnyOrigin], Int) thin abi("C") -> Int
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
        bus_id: Int = 1,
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

    def clear_foliage_field(mut self):
        if self._valid():
            self._bridge()[unsafe_offset=0].v6_ext.clear_foliage_field(self._host_ctx)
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
