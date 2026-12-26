"""Compile a freestanding Mojo frame callback for the offline sketch viewer."""
import argparse
import ctypes as C
import ctypes.util
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import tokenize

import sketch_wasm_abi as wasm_abi

ROOT = Path(__file__).resolve().parents[1]
TRIPLE = b"wasm32-unknown-unknown"
TRIPLE_STR = "wasm32-unknown-unknown"
SCENE_IMPORTS = (
    "flint_crossfade_clip flint_seek_clip flint_set_clip_rate flint_set_rotation flint_set_position flint_set_scale flint_set_color "
    "flint_key_down flint_pointer_down flint_pointer_x flint_pointer_y "
    "flint_set_emission flint_set_surface flint_create_mesh flint_set_vertex "
    "flint_set_triangle flint_mesh_vertex_count flint_vertex_component flint_remove_mesh "
    "flint_copy_material flint_set_uv flint_set_vertex_color flint_pointer_ray "
    "flint_add_point_light flint_set_point_light flint_remove_point_light flint_set_sun_shadow flint_set_spot_shadow flint_set_spot_pose flint_set_spot_radiance flint_set_controls flint_find_draw flint_group_control flint_orbit_controls "
    "flint_set_positions flint_set_uvs flint_set_vertex_colors flint_set_triangles flint_pick_ray "
    "flint_create_texture flint_clone_albedo_texture flint_set_albedo_texture flint_texture_extent "
    "flint_fill_texture_rect flint_write_texture_region flint_remove_texture "
    "flint_ghost_record flint_ghost_sample flint_audio_note_on flint_audio_set_param "
    "flint_gamepad_connected flint_gamepad_axis flint_gamepad_button flint_gamepad_rumble "
    "flint_touch_count flint_touch_x flint_touch_y flint_touch_id "
    "flint_virtual_stick_x flint_virtual_stick_y flint_enable_virtual_controls "
    "flint_gyro_quat flint_haptic_pulse "
    "flint_net_join_room flint_net_poll flint_net_send flint_net_recv flint_net_peer_id flint_net_state"
).split()
MATH_IMPORTS = "sin cos tan asin acos atan atan2 pow exp exp2 expm1 log log2 log10 log1p fmod hypot fmin fmax fma".split()
AUDIO_EXTRA_MATH_IMPORTS = "sqrt floor ceil fabs copysign trunc round rint".split()
LINKED_MATH_EXPORTS = tuple(name + suffix for name in MATH_IMPORTS + ["round"] if name not in ("fmin", "fmax")
                            for suffix in ("", "f"))
AUDIO_WORKLET_EXPORTS = (
    "flint_audio_engine_size",
    "flint_audio_init",
    "flint_audio_render_128",
    "flint_audio_note_on",
    "flint_audio_set_param",
    "flint_audio_feed_qoa",
    "flint_audio_get_telemetry",
)
AUDIO_WORKLET_OPTIONAL_EXPORTS = (
    "flint_audio_schedule_pattern",
    "flint_audio_clear_pattern",
    "flint_audio_add_step",
    "flint_audio_foley_hit",
    "flint_audio_set_listener_quat",
    "flint_audio_set_biome",
    "flint_audio_set_vehicle",
    "flint_audio_foley_3d",
    "flint_audio_set_room_rt60",
)
PCG_RUNTIME_EXPORTS = (
    "flint_pcg_layout_ptr",
    "flint_decode_accessor", "flint_meshlet_bounds",
    "flint_pcg_rows_into", "flint_pcg_rows", "flint_pcg_grid_res", "flint_pcg_finish_rows",
    "flint_pcg_world_size",
    "flint_pcg_params_size",
    "flint_pcg_init",
    "flint_pcg_params_ptr",
    "flint_pcg_set_param",
    "flint_pcg_cook",
    "flint_pcg_vertex_ptr",
    "flint_pcg_vertex_count",
    "flint_pcg_index_ptr",
    "flint_pcg_index_count",
    "flint_pcg_instance_ptr",
    "flint_pcg_instance_count",
    "flint_pcg_river_spline_ptr",
    "flint_pcg_road_spline_ptr",
    "flint_pcg_sample_height",
    "flint_pcg_eval_sdf",
    "flint_pcg_world_hash",
)
ARENA_ALLOC_EXPORTS = (
    "flint_arena_size",
    "flint_arena_init",
    "flint_arena_alloc",
    "flint_arena_free",
    "flint_arena_used_bytes",
)
HEAP_EXPORTS = (
    "flint_heap_alloc",
    "flint_heap_free",
    "KGEN_CompilerRT_AlignedAlloc",
    "KGEN_CompilerRT_AlignedFree",
)
WORLD_RUNTIME_EXPORTS = (
    "flint_world_layout_ptr",
    "flint_world_size",
    "flint_world_init",
    "flint_world_spawn_body",
    "flint_world_despawn",
    "flint_world_set_velocity",
    "flint_world_apply_impulse",
    "flint_world_attach_vehicle",
    "flint_world_set_vehicle_input",
    "flint_world_add_joint",
    "flint_world_set_input",
    "flint_world_set_virtual_stick",
    "flint_world_set_touch",
    "flint_world_step",
    "flint_world_sync_transforms_ptr",
    "flint_world_sync_transform_count",
    "flint_world_state_hash",
    "flint_world_alive_count",
    "flint_world_get_body_pos",
    "flint_world_get_body_rot",
    "wasm_world_net_sync",
    "flint_world_attach_pcg",
    "flint_world_spawn_character",
    "flint_world_step_character",
    "flint_world_sample_terrain_height",
    "flint_world_eval_sdf",
    "flint_world_broadphase_checks",
    "flint_world_set_haptic_rumble",
    "flint_world_get_haptic_rumble",
    "flint_world_consume_haptic_rumble",
    "flint_world_clear_haptic_rumble",
    "flint_speech_enqueue",
    "flint_speech_poll",
    "flint_speech_clear",
    "flint_speech_seq",
    "flint_speech_rate",
    "flint_speech_interrupt_flag",
)
WORLD_NET_HOST_IMPORTS = (
    "flint_net_join_room",
    "flint_net_poll",
    "flint_net_send",
    "flint_net_recv",
    "flint_net_peer_id",
    "flint_net_state",
)

_FLOAT_LITERAL_BODY = r"f0x[0-9A-Fa-f]{8}\b|[+-](?:inf|qnan|snan|nan)\b|-?\d+\.\d+(?:[Ee][-+]?\d+)?"
_EXPLICIT_FLOAT_RE = re.compile(r"(?<![A-Za-z0-9_$.])(float\s+)(" + _FLOAT_LITERAL_BODY + r")")
_F0X_DOUBLE_RE = re.compile(r"(?<![A-Za-z0-9_$.])f(0x[0-9A-Fa-f]{16})\b")
_INF_NAN_RE = re.compile(r"(?<![A-Za-z0-9_$.])([+-])(inf|qnan|snan|nan)\b")
_F0X_RE = re.compile(r"(?<![A-Za-z0-9_$.])(f0x[0-9A-Fa-f]{8})\b")
_FLOAT_INST_RE = re.compile(
    r"^\s*(?:%[^=\s]+\s*=\s*)?(?:(?:fadd|fsub|fmul|fdiv|frem|fneg|fcmp\s+\w+)(?:\s+(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc))*|phi)\s+float\b"
)
_BARE_FLOAT_LIT_RE = re.compile(r"(?<![A-Za-z0-9_$.])(" + _FLOAT_LITERAL_BODY + r")")
_STRING_OR_COMMENT_RE = re.compile(r'"(?:\\.|[^"\\])*"|;[^\n]*')


def _inf_nan_to_llvm_hex(sign: str, kind: str) -> str:
    if kind == "inf":
        return "0xFFF0000000000000" if sign == "-" else "0x7FF0000000000000"
    return "0xFFF8000000000000" if sign == "-" else "0x7FF8000000000000"


def _f32_token_to_llvm_hex(token: str) -> str:
    """Convert any LLVM 20-24 single-precision literal token into exact IEEE-754 double hex."""
    cleaned = token.replace("qnan", "nan").replace("snan", "nan")
    if cleaned.startswith("f0x"):
        bits = bytes.fromhex(cleaned[3:])
    else:
        try:
            bits = struct.pack(">f", float(cleaned))
        except OverflowError:
            bits = struct.pack(">f", float("-inf" if cleaned.startswith("-") else "inf"))
    (value,) = struct.unpack(">f", bits)
    return "0x" + struct.pack(">d", value).hex().upper()


def _normalize_code_segment(segment: str, *, all_float_operands: bool) -> str:
    """Normalize unsupported single/double-precision float literals within a non-string IR code slice."""
    segment = _F0X_DOUBLE_RE.sub(lambda m: m.group(1).upper().replace("0X", "0x"), segment)
    segment = _EXPLICIT_FLOAT_RE.sub(lambda m: m.group(1) + _f32_token_to_llvm_hex(m.group(2)), segment)
    segment = _F0X_RE.sub(lambda m: _f32_token_to_llvm_hex(m.group(1)), segment)
    segment = _INF_NAN_RE.sub(lambda m: _inf_nan_to_llvm_hex(m.group(1), m.group(2)), segment)
    if all_float_operands:
        # Stop before trailing metadata attachments (e.g. `, !dbg !12`).
        meta_idx = segment.find(", !")
        head = segment if meta_idx < 0 else segment[:meta_idx]
        tail = "" if meta_idx < 0 else segment[meta_idx:]
        head = _BARE_FLOAT_LIT_RE.sub(lambda m: _f32_token_to_llvm_hex(m.group(1)), head)
        segment = head + tail
    return segment


def normalize_ir_line_floats(line: str) -> str:
    """Single-pass O(N) float literal normalizer that never touches quoted strings or comments."""
    if not line or line.lstrip().startswith(";"):
        return line
    all_float_operands = bool(_FLOAT_INST_RE.match(line))
    if not all_float_operands and "float" not in line and "f0x" not in line and "inf" not in line and "nan" not in line:
        return line
    out = []
    pos = 0
    for match in _STRING_OR_COMMENT_RE.finditer(line):
        start, end = match.span()
        if start > pos:
            out.append(_normalize_code_segment(line[pos:start], all_float_operands=all_float_operands))
        out.append(line[start:end])
        pos = end
    if pos < len(line):
        out.append(_normalize_code_segment(line[pos:], all_float_operands=all_float_operands))
    return "".join(out)


def _pixi_bin_dirs(mojo=None):
    """Return candidate pinned `.pixi/envs/default/bin` directories in priority order."""
    candidates = []
    if mojo:
        candidates.append(Path(mojo).resolve().parent)
    # A compiler wrapper can live outside its toolchain.
    if prefix := os.environ.get("MOJO_PREFIX"):
        candidates.append(Path(prefix) / "bin")
    candidates.append(ROOT / ".pixi" / "envs" / "default" / "bin")
    # Support git worktrees sharing the parent repository's `.pixi` environment.
    git_entry = ROOT / ".git"
    if git_entry.is_file():
        try:
            text = git_entry.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"gitdir:\s*(.+)", text)
            if m:
                gitdir = Path(m.group(1).strip())
                if not gitdir.is_absolute():
                    gitdir = (ROOT / gitdir).resolve()
                common = gitdir / "commondir"
                if common.is_file():
                    common_dir = (gitdir / common.read_text(encoding="utf-8").strip()).resolve()
                    candidates.append(common_dir.parent / ".pixi" / "envs" / "default" / "bin")
        except OSError:
            pass
    seen = set()
    unique = []
    for d in candidates:
        key = str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _resolve_pinned_tool(env_var: str, names, mojo=None, *, fallback_path: bool = False):
    override = os.environ.get(env_var)
    if override:
        p = Path(override)
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise ValueError(f"{env_var} points to a missing or non-executable binary: {override}")
        return p
    for directory in _pixi_bin_dirs(mojo):
        for name in names:
            cand = directory / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    if fallback_path:
        for name in names:
            found = shutil.which(name)
            if found:
                return Path(found)
    return None


def resolve_wasm_linker(mojo) -> list[str]:
    """Locate the pinned WASM linker (`FLINT_WASM_LD`, `.pixi/envs/default/bin/{wasm-ld,lld}`, or PATH)."""
    tool = _resolve_pinned_tool("FLINT_WASM_LD", ("wasm-ld", "lld"), mojo=mojo, fallback_path=True)
    if not tool:
        raise ValueError(
            "WebAssembly linker not found. Install Mojo via 'pixi install' (providing .pixi/envs/default/bin/lld), "
            "install 'lld'/'wasm-ld', or set FLINT_WASM_LD=/path/to/wasm-ld."
        )
    if tool.name == "lld" or tool.name.startswith("lld-"):
        return [str(tool), "-flavor", "wasm"]
    return [str(tool)]


def load_llvm(mojo=None):
    library = os.environ.get("FLINT_WEB_LLVM")
    if library:
        return C.CDLL(library)
    for bin_dir in _pixi_bin_dirs(mojo):
        lib_dir = bin_dir.parent / "lib"
        if lib_dir.is_dir():
            for major in range(24, 19, -1):
                for pattern in (f"libLLVM-{major}.so*", f"libLLVM.so.{major}*"):
                    matches = sorted(lib_dir.glob(pattern))
                    if matches:
                        return C.CDLL(str(matches[0]))
    for major in range(24, 19, -1):
        found = ctypes.util.find_library(f"LLVM-{major}")
        if found:
            return C.CDLL(found)
    raise ValueError(
        "WebAssembly backend not found. Provide one of:\n"
        "  1) Pinned LLVM CLI: .pixi/envs/default/bin/llc (or set FLINT_WASM_LLC=/path/to/llc)\n"
        "  2) Shared libLLVM 20–24 with WebAssembly target (e.g. 'sudo apt install libllvm20' or set FLINT_WEB_LLVM=/path/to/libLLVM.so)"
    )


def _check_flint_frame_signature_ir(source: str):
    """Fast IR-level ABI check for `define ... void @flint_frame(float ..., float ...)`."""
    m = re.search(r"^\s*define\b[^\n]*@flint_frame\(([^)]*)\)", source, re.MULTILINE)
    if not m:
        raise ValueError('Export flint_frame(dt: Float32, time: Float32) with abi("C") and no return value.')
    header_line = m.group(0)
    params = [p.strip() for p in m.group(1).split(",") if p.strip()]
    # Return type before `@flint_frame` must be `void`, default C calling convention, and exactly 2 `float` params.
    before_name = header_line.split("@flint_frame", 1)[0]
    if not re.search(r"\bvoid\s*$", before_name):
        raise ValueError('Export flint_frame(dt: Float32, time: Float32) with abi("C") and no return value.')
    if re.search(r"\b(?:fastcc|coldcc|cc\s+\d+)\b", before_name):
        raise ValueError('Export flint_frame(dt: Float32, time: Float32) with abi("C") and no return value.')
    if len(params) != 2 or not all(p.startswith("float") for p in params):
        raise ValueError('Export flint_frame(dt: Float32, time: Float32) with abi("C") and no return value.')


def wasm_target_features(*, simd128: bool = False, atomics: bool = False) -> str:
    """Builds the LLVM `-mattr` WebAssembly feature string (`+bulk-memory`, optional `+simd128` / `+atomics`)."""
    feats = ["+bulk-memory"]
    if simd128:
        feats.append("+simd128")
    if atomics:
        feats.append("+atomics")
    return ",".join(feats)


def build_worker_manifest(
    modules: dict[str, str],
    *,
    simd128: bool = False,
    worker: bool = True,
    atomics: bool = False,
) -> dict:
    """Builds a unified multi-module / Web Worker WASM bootstrap manifest."""
    return {
        "schema": "flint.wasm.manifest.v2",
        "triple": TRIPLE_STR,
        "features": wasm_target_features(simd128=simd128, atomics=atomics).split(","),
        "simd128": bool(simd128),
        "worker": bool(worker),
        "atomics": bool(atomics),
        "modules": {k: str(v) for k, v in modules.items() if v},
    }


def linked_worker_manifest(modules, binaries, *, worker=True):
    manifest = build_worker_manifest(modules, worker=worker)
    records = {key: wasm_abi.inspect(Path(path).read_bytes())[0] for key,path in binaries.items()}
    features = sorted({feature for record in records.values() for feature in record["features"]})
    manifest.update(abi=records, features=features, simd128="+simd128" in features,
                    atomics="+atomics" in features and any(m["shared"] for r in records.values() for m in r["memories"]))
    return manifest


def generate_worker_bootstrap_js(manifest: dict) -> str:
    """Emits a zero-dependency Dedicated Web Worker + SharedArrayBuffer / double-buffered transform-slab host."""
    manifest_json = json.dumps(manifest, separators=(",", ":"))
    worker_body = r"""
let worldEx = null, worldPtr = 0, worldScratchPtr = 0;
let pcgEx = null, pcgPtr = 0;
let sharedWasmMem = null;
let sharedMemoryBound = false;
let pcgAttached = false;
let sharedCtrl = null, sharedSlabs = null;
let clusterScratch = 0;
let slabMaxFloats = 256 * 12;
const _utf8 = typeof TextDecoder !== "undefined" ? new TextDecoder() : null;
const _netState = { connected: false, connecting: false, rtcActive: false, peerId: 1, roomCode: "", relayUrl: "", rxQueue: [] };

function _activeWasmMem() {
  return sharedWasmMem || (worldEx && worldEx.memory) || (pcgEx && pcgEx.memory) || null;
}

function _readWasmUtf8(ptr, len) {
  const mem = _activeWasmMem();
  const start = ptr >>> 0;
  if (!mem || len <= 0 || start + len > mem.buffer.byteLength) return "";
  const bytes = new Uint8Array(mem.buffer, start, len);
  if (_utf8) {
    const view = typeof SharedArrayBuffer !== "undefined" && bytes.buffer instanceof SharedArrayBuffer ? bytes.slice() : bytes;
    return _utf8.decode(view);
  }
  let out = "";
  for (let i = 0; i < bytes.length; i++) out += String.fromCharCode(bytes[i]);
  return out;
}

/* FLINT_MATH_IMPORTS */
const _mathEnv = (() => {
  const env = {
    ...flintWasmMathImports(),
    flint_net_join_room: (codePtr, codeLen, relayPtr, relayLen) => {
      const code = _readWasmUtf8(codePtr, codeLen);
      const relay = relayLen > 0 ? _readWasmUtf8(relayPtr, relayLen) : "";
      if (!code) return 0;
      _netState.roomCode = code;
      _netState.relayUrl = relay;
      _netState.connecting = true;
      self.postMessage({ type: "netJoinRoom", code, relay });
      return 1;
    },
    flint_net_poll: () => _netState.rxQueue.length | 0,
    flint_net_send: (ptr, len) => {
      const mem = _activeWasmMem();
      const start = ptr >>> 0;
      if (!mem || len <= 0 || start + len > mem.buffer.byteLength) return 0;
      const copy = new Uint8Array(mem.buffer, start, len).slice();
      self.postMessage({ type: "netSend", payload: copy.buffer }, [copy.buffer]);
      return len | 0;
    },
    flint_net_recv: (outPtr, maxBytes) => {
      const mem = _activeWasmMem();
      if (!mem || maxBytes <= 0 || _netState.rxQueue.length === 0) return 0;
      const pkt = _netState.rxQueue.shift();
      if (!pkt || pkt.byteLength === 0) return 0;
      const start = outPtr >>> 0;
      const n = Math.min(maxBytes | 0, pkt.byteLength);
      if (start + n > mem.buffer.byteLength) return 0;
      new Uint8Array(mem.buffer, start, n).set(pkt.subarray(0, n));
      return n;
    },
    flint_net_peer_id: () => _netState.peerId | 0,
    flint_net_state: () => (_netState.connected ? (_netState.rtcActive ? 3 : 2) : (_netState.connecting ? 1 : 0)),
  };
  return env;
})();

function _moduleImportsMemory(mod) {
  try {
    return WebAssembly.Module.imports(mod).some((imp) => imp.kind === "memory");
  } catch (_) {
    return false;
  }
}

function _ensureWasmMemCapacity(mem, neededBytes) {
  const cur = mem.buffer.byteLength;
  if (neededBytes > cur) {
    mem.grow(Math.ceil((neededBytes - cur) / 65536));
  }
}

/* FLINT_TERRAIN_WORKER */
self.onmessage = ({data: msg}) => {
  if (msg.type === "cookPcg" || msg.type === "reloadTerrain") {
    terrainQueue = terrainQueue.then(() => handleMessage(msg));
  } else {
    handleMessage(msg);
  }
};
async function handleMessage(msg) {
  try {
    if (msg.type === "tileEye") { tileEye = msg.eye; return; }
    if (msg.type === "streamTiles") { await streamTiles(msg); return; }
    if (msg.type === "prepareTerrain") { await prepareTerrain(msg); return; }
    if (msg.type === "init") {
      if (msg.sharedBuffer) {
        sharedCtrl = new Int32Array(msg.sharedBuffer, 0, 8);
        slabMaxFloats = msg.slabFloats || (256 * 12);
        sharedSlabs = [
          new Float32Array(msg.sharedBuffer, 32, slabMaxFloats),
          new Float32Array(msg.sharedBuffer, 32 + slabMaxFloats * 4, slabMaxFloats),
        ];
      }
      const worldMod = msg.worldBytes instanceof WebAssembly.Module ? msg.worldBytes :
        msg.worldBytes ? await WebAssembly.compile(msg.worldBytes) : null;
      const pcgMod = msg.pcgBytes instanceof WebAssembly.Module ? msg.pcgBytes :
        msg.pcgBytes ? await WebAssembly.compile(msg.pcgBytes) : null;
      const worldImportsMem = worldMod ? _moduleImportsMemory(worldMod) : false;
      const pcgImportsMem = pcgMod ? _moduleImportsMemory(pcgMod) : false;
      sharedWasmMem = null;
      sharedMemoryBound = false;
      pcgAttached = false;

      if (worldImportsMem || pcgImportsMem) {
        const initPages = Math.max(256, msg.initialPages | 0);
        const maxPages = Math.max(initPages, (msg.maxPages | 0) || 4096);
        const memDesc = { initial: initPages, maximum: maxPages };
        if (FLINT_WASM_MANIFEST.atomics) memDesc.shared = true;
        sharedWasmMem = new WebAssembly.Memory(memDesc);
        sharedMemoryBound = Boolean(worldImportsMem && (!pcgMod || pcgImportsMem));
      }

      let sharedCursor = 131072; // 128 KiB safe base above both modules' static data/stack
      let arenaPtr = 0;
      let arenaEx = null;
      let arenaAllocated = false;
      function _initSharedArena(ex, mem, minBase) {
        if (arenaEx || !ex || typeof ex.flint_arena_init !== "function" || typeof ex.flint_arena_alloc !== "function") {
          return false;
        }
        const aSize = typeof ex.flint_arena_size === "function" ? (ex.flint_arena_size() | 0) : 2048;
        const aPtr = (Math.max(sharedCursor, minBase) + 63) & ~63;
        const poolBase = (aPtr + aSize + 63) & ~63;
        const poolCap = Math.max(8 * 1024 * 1024, (mem.buffer.byteLength - poolBase));
        _ensureWasmMemCapacity(mem, poolBase + poolCap);
        const rc = ex.flint_arena_init(aPtr, poolBase, poolCap | 0);
        if (rc === 0) {
          arenaPtr = aPtr;
          arenaEx = ex;
          sharedCursor = poolBase + poolCap;
          return true;
        }
        return false;
      }
      function _allocFromSharedArena(mem, sizeBytes, minBase) {
        if (arenaEx && arenaPtr) {
          const ptr = arenaEx.flint_arena_alloc(arenaPtr, sizeBytes | 0, 64) >>> 0;
          if (ptr > 0) {
            arenaAllocated = true;
            _ensureWasmMemCapacity(mem, ptr + sizeBytes + 4096);
            return ptr;
          }
        }
        const ptr = (Math.max(sharedCursor, minBase) + 63) & ~63;
        _ensureWasmMemCapacity(mem, ptr + sizeBytes + 4096);
        sharedCursor = (ptr + sizeBytes + 4096 + 63) & ~63;
        return ptr;
      }
      if (worldMod) {
        const wEnv = worldImportsMem ? { ..._mathEnv, memory: sharedWasmMem } : _mathEnv;
        const instance = await WebAssembly.instantiate(worldMod, { env: wEnv });
        worldEx = instance.exports;
      }
      if (pcgMod) {
        const pEnv = pcgImportsMem ? { ..._mathEnv, memory: sharedWasmMem } : _mathEnv;
        const instance = await WebAssembly.instantiate(pcgMod, { env: pEnv });
        pcgEx = instance.exports;
      }
      const worldHb = worldEx ? Number(worldEx.__heap_base?.value ?? worldEx.__heap_base ?? 65536) : 65536;
      const pcgHb = pcgEx ? Number(pcgEx.__heap_base?.value ?? pcgEx.__heap_base ?? 65536) : 65536;
      const pcgGlobalBase = Number(FLINT_WASM_MANIFEST.pcg_global_base || 0);
      if (sharedMemoryBound && worldEx && pcgEx && pcgGlobalBase > 0 && worldHb > pcgGlobalBase) {
        throw Error("Shared linear memory overlap: world __heap_base (" + worldHb + ") > pcg_global_base (" + pcgGlobalBase + ")");
      }
      const sharedHeapBase = Math.max(worldHb, pcgHb);
      sharedCursor = Math.max(sharedCursor, sharedHeapBase);
      if (sharedMemoryBound && (worldEx || pcgEx)) {
        _initSharedArena(worldEx || pcgEx, sharedWasmMem, sharedHeapBase);
      }
      if (worldEx) {
        const wMem = worldImportsMem ? sharedWasmMem : worldEx.memory;
        const sz = worldEx.flint_world_size();
        if (worldImportsMem) {
          if (!arenaEx) _initSharedArena(worldEx, wMem, sharedHeapBase);
          worldPtr = _allocFromSharedArena(wMem, sz + 4096, sharedHeapBase);
        } else {
          worldPtr = (Math.max(65536, worldHb) + 63) & ~63;
          _ensureWasmMemCapacity(wMem, worldPtr + sz + 4096);
        }
        worldEx.flint_world_init(worldPtr, msg.gravityY ?? -9.81);
        worldScratchPtr = (worldPtr + sz + 15) & ~15;
      }
      if (pcgEx) {
        const pMem = pcgImportsMem ? sharedWasmMem : pcgEx.memory;
        const sz = pcgEx.flint_pcg_world_size();
        if (pcgImportsMem) {
          if (!arenaEx) _initSharedArena(pcgEx, pMem, sharedHeapBase);
          pcgPtr = _allocFromSharedArena(pMem, sz + 4096, sharedHeapBase);
        } else {
          pcgPtr = (Math.max(65536, pcgHb) + 63) & ~63;
          _ensureWasmMemCapacity(pMem, pcgPtr + sz + 4096);
        }
        terrainModule = pcgMod;
        terrainABI = layoutBytes(pcgMod);
        terrainScript = msg.script;
        const worldABI = worldMod && layoutBytes(worldMod);
        if (worldMod && pcgImportsMem && worldImportsMem && !sameBytes(worldABI,terrainABI))
          throw Error("Physics and terrain exports have incompatible layouts");
        if (worldMod && pcgImportsMem && worldImportsMem && terrainABI && pcgEx.flint_pcg_layout_ptr && arenaEx) {
          checkCompiledLayout(worldEx,sharedWasmMem,"flint_world_layout_ptr",terrainABI);
          checkCompiledLayout(pcgEx,pMem,"flint_pcg_layout_ptr",terrainABI);
          const [calls] = WebAssembly.Module.customSections(pcgMod,"flint.pcg.calls");
          terrainCalls = await WebAssembly.compile(calls);
          new WebAssembly.Instance(terrainCalls,{guest:pcgEx});
          terrainMinPages = Math.max(1,Math.ceil(pcgHb/65536));
          clusterScratch = arenaEx.flint_arena_alloc(arenaPtr, 8192, 64) >>> 0;
          if (!clusterScratch) {
            clusterScratch = _allocFromSharedArena(pMem, 8192, sharedHeapBase);
          }
          terrainStandby = arenaEx.flint_arena_alloc(arenaPtr, sz + 4096, 64) >>> 0;
          if (!terrainStandby) {
            terrainStandby = _allocFromSharedArena(pMem, sz + 4096, sharedHeapBase);
          }
          if (!clusterScratch || !terrainStandby) {
            throw Error("Failed to allocate shared arena scratch/standby buffers");
          }
        }
        pcgEx.flint_pcg_init(pcgPtr, (msg.seed ?? 1337) >>> 0);
      }
      // Attach PCG directly to World over the unified shared linear memory when both import `env.memory`!
      if (sharedMemoryBound && worldEx && pcgEx && typeof worldEx.flint_world_attach_pcg === "function") {
        worldEx.flint_world_attach_pcg(worldPtr, pcgPtr);
        pcgAttached = true;
      }
      self.postMessage({
        type: "ready",
        id: msg.id,
        hasWorld: Boolean(worldEx),
        hasPcg: Boolean(pcgEx),
        shared: Boolean(sharedCtrl),
        sharedWasmMemory: sharedMemoryBound,
        pcgAttached,
        arenaPtr,
        arenaAllocated,
        worldPtr,
        pcgPtr,
      });
      return;
    }
    if (msg.type === "attachPcg" && worldEx && pcgEx) {
      if (sharedMemoryBound && typeof worldEx.flint_world_attach_pcg === "function") {
        worldEx.flint_world_attach_pcg(worldPtr, pcgPtr);
        pcgAttached = true;
      }
      self.postMessage({ type: "pcgAttached", id: msg.id, attached: pcgAttached, sharedWasmMemory: sharedMemoryBound, worldPtr, pcgPtr });
      return;
    }
    if (msg.type === "spawnBody" && worldEx && typeof worldEx.flint_world_spawn_body === "function") {
      const handle = worldEx.flint_world_spawn_body(
        worldPtr, msg.drawId | 0, msg.shape | 0,
        Number(msg.x || 0), Number(msg.y || 0), Number(msg.z || 0),
        Number(msg.hx || 0.5), Number(msg.hy || 0.5), Number(msg.hz || 0.5),
        Number(msg.mass ?? 1.0)
      );
      self.postMessage({ type: "spawnedBody", id: msg.id, handle });
      return;
    }
    if (msg.type === "spawnCharacter" && worldEx && typeof worldEx.flint_world_spawn_character === "function") {
      const handle = worldEx.flint_world_spawn_character(
        worldPtr, msg.drawId | 0,
        Number(msg.x || 0), Number(msg.y || 1.5), Number(msg.z || 0),
        Number(msg.radius ?? 0.4), Number(msg.halfHeight ?? 0.9),
        Number(msg.moveSpeed ?? 6.5), Number(msg.jumpVel ?? 7.2)
      );
      self.postMessage({ type: "spawnedCharacter", id: msg.id, handle });
      return;
    }
    if (msg.type === "stepCharacter" && worldEx && typeof worldEx.flint_world_step_character === "function") {
      const ok = worldEx.flint_world_step_character(worldPtr, msg.handle | 0, Number(msg.dt ?? (1 / 60)));
      self.postMessage({ type: "steppedCharacter", id: msg.id, ok: Boolean(ok) });
      return;
    }
    if (msg.type === "sampleTerrainHeight" && worldEx && typeof worldEx.flint_world_sample_terrain_height === "function") {
      const height = worldEx.flint_world_sample_terrain_height(worldPtr, Number(msg.x || 0), Number(msg.z || 0));
      self.postMessage({ type: "terrainHeight", id: msg.id, height });
      return;
    }
    if (msg.type === "worldStateHash" && worldEx) {
      const hash = BigInt.asUintN(64, worldEx.flint_world_state_hash(worldPtr)).toString(16);
      self.postMessage({type:"worldStateHash", id:msg.id, hash});
      return;
    }
    if (msg.type === "step" && worldEx) {
      if (msg.input && typeof worldEx.flint_world_set_input === "function") {
        const inp = msg.input;
        worldEx.flint_world_set_input(
          worldPtr, inp.lx || 0, inp.ly || 0, inp.rx || 0, inp.ry || 0, inp.buttons | 0,
          inp.gx || 0, inp.gy || 0, inp.gz || 0, inp.gw ?? 1
        );
      }
      const count = worldEx.flint_world_step(worldPtr, msg.dt ?? (1 / 60));
      const ptr = worldEx.flint_world_sync_transforms_ptr(worldPtr) >>> 0;
      const nFloats = Math.min(slabMaxFloats, Math.max(0, count) * 12);
      const wMem = sharedWasmMem || worldEx.memory;
      const src = new Float32Array(wMem.buffer, ptr, nFloats);
      const hashRaw = typeof worldEx.flint_world_state_hash === "function" ? worldEx.flint_world_state_hash(worldPtr) : 0;
      const hash = typeof hashRaw === "bigint" ? BigInt.asUintN(64,hashRaw).toString(16) : String(hashRaw >>> 0);
      const broadphaseChecks = typeof worldEx.flint_world_broadphase_checks === "function" ? worldEx.flint_world_broadphase_checks(worldPtr) : 0;
      let haptic = null;
      if (worldScratchPtr && typeof worldEx.flint_world_consume_haptic_rumble === "function") {
        if ((worldEx.flint_world_consume_haptic_rumble(worldPtr, worldScratchPtr) | 0) > 0) {
          const hv = new Float32Array(wMem.buffer, worldScratchPtr, 3);
          if (hv[2] > 0) haptic = { low: hv[0], high: hv[1], durationMs: hv[2] };
        }
      }
      let speech = null;
      if (worldScratchPtr && typeof worldEx.flint_speech_poll === "function") {
        const spPtr = worldScratchPtr + 16;
        const spRate = typeof worldEx.flint_speech_rate === "function" ? Number(worldEx.flint_speech_rate(worldPtr)) : 1.0;
        const spInt = typeof worldEx.flint_speech_interrupt_flag === "function" ? (worldEx.flint_speech_interrupt_flag(worldPtr) | 0) : 0;
        const spLen = worldEx.flint_speech_poll(worldPtr, spPtr, 512) | 0;
        if (spLen > 0) {
          const text = _readWasmUtf8(spPtr, spLen);
          if (text) speech = { text, interrupt: spInt, rate: spRate };
        }
      }
      if (sharedCtrl && sharedSlabs) {
        const nextIdx = (Atomics.load(sharedCtrl, 0) ^ 1) & 1;
        sharedSlabs[nextIdx].set(src);
        const seq0 = Atomics.load(sharedCtrl, 2);
        const oddSeq = (seq0 + 1) | 1;
        Atomics.store(sharedCtrl, 2, oddSeq);
        Atomics.store(sharedCtrl, 1, count);
        Atomics.store(sharedCtrl, 0, nextIdx);
        Atomics.store(sharedCtrl, 2, oddSeq + 1);
        Atomics.notify(sharedCtrl, 0);
        self.postMessage({ type: "stepped", id: msg.id, count, activeBuf: nextIdx, hash, broadphaseChecks, haptic, speech, shared: true });
      } else {
        const copy = new Float32Array(src);
        self.postMessage({ type: "stepped", id: msg.id, count, slab: copy.buffer, hash, broadphaseChecks, haptic, speech, shared: false }, [copy.buffer]);
      }
      return;
    }
    if (msg.type === "netState") {
      if (msg.connected !== undefined) _netState.connected = Boolean(msg.connected);
      if (msg.connecting !== undefined) _netState.connecting = Boolean(msg.connecting);
      if (msg.rtcActive !== undefined) _netState.rtcActive = Boolean(msg.rtcActive);
      if (msg.peerId !== undefined) _netState.peerId = msg.peerId | 0;
      if (msg.id) self.postMessage({ type: "netStateAck", id: msg.id, state: _mathEnv.flint_net_state(), peerId: _netState.peerId });
      return;
    }
    if (msg.type === "netRecv") {
      if (msg.payload) {
        const bytes = msg.payload instanceof Uint8Array ? msg.payload : new Uint8Array(msg.payload);
        if (bytes.byteLength > 0) _netState.rxQueue.push(bytes);
      }
      if (msg.id) self.postMessage({ type: "netRecvAck", id: msg.id, queued: _netState.rxQueue.length });
      return;
    }
    if ((msg.type === "cookPcg" || msg.type === "reloadTerrain") && pcgEx) {
      if (![1,2,4].includes(msg.workers ?? 1)) throw Error("Choose one, two or four terrain workers");
      const staged = msg.type === "reloadTerrain" || msg.workers > 1 || !!terrainStandby || useReplacement;
      const prepared = staged ? await stageTerrain(msg) : null;
      const linearBytes = prepared?.linearBytes ?? (sharedWasmMem || pcgEx.memory).buffer.byteLength;
      if (!staged && msg.params && typeof msg.params === "object") {
        for (const [pid, val] of Object.entries(msg.params)) {
          pcgEx.flint_pcg_set_param(pcgPtr, Number(pid) | 0, Number(val));
        }
      }
      const triCount = staged ? pcgEx.flint_pcg_index_count(pcgPtr) / 3 : pcgEx.flint_pcg_cook(pcgPtr);
      const vCount = pcgEx.flint_pcg_vertex_count(pcgPtr);
      const iCount = pcgEx.flint_pcg_index_count(pcgPtr);
      const instCount = pcgEx.flint_pcg_instance_count(pcgPtr);
      const pMem = sharedWasmMem || pcgEx.memory;
      const verts = prepared?.verts ?? new Float32Array(pMem.buffer, pcgEx.flint_pcg_vertex_ptr(pcgPtr) >>> 0, vCount * 12).slice();
      const idxs = prepared?.idxs ?? new Uint32Array(pMem.buffer, pcgEx.flint_pcg_index_ptr(pcgPtr) >>> 0, iCount).slice();
      let meshlets = new Float32Array(0);
      if (clusterScratch > 0 && pcgEx.flint_meshlet_bounds && Math.ceil(iCount/192)*32 <= 8192) {
        const n = pcgEx.flint_meshlet_bounds(pcgEx.flint_pcg_vertex_ptr(pcgPtr),12,vCount,pcgEx.flint_pcg_index_ptr(pcgPtr),iCount,clusterScratch);
        if (n > 0) meshlets = new Float32Array(pMem.buffer,clusterScratch,n*8).slice();
      }
      const insts = prepared?.insts ?? new Float32Array(pMem.buffer, pcgEx.flint_pcg_instance_ptr(pcgPtr) >>> 0, instCount * 12).slice();
      const hashRaw = typeof pcgEx.flint_pcg_world_hash === "function" ? pcgEx.flint_pcg_world_hash(pcgPtr) : 0;
      const worldHash = typeof hashRaw === "bigint" ? BigInt.asUintN(64,hashRaw).toString(16) : String(hashRaw >>> 0);
      if (sharedMemoryBound && worldEx && typeof worldEx.flint_world_attach_pcg === "function") {
        worldEx.flint_world_attach_pcg(worldPtr, pcgPtr);
        pcgAttached = true;
      }
      self.postMessage(
        { type: "pcgCooked", id: msg.id, triCount, vertexCount: vCount, indexCount: iCount, instanceCount: instCount, worldHash, pcgAttached, linearBytes, copyBytes:prepared?.copyBytes, phases:prepared?.phases, meshlets, vertices: verts.buffer, indices: idxs.buffer, instances: insts.buffer },
        [meshlets.buffer, verts.buffer, idxs.buffer, insts.buffer]
      );
      return;
    }
    self.postMessage({ type: "error", id: msg.id, error: "Unsupported message or uninitialized module: " + msg.type });
  } catch (err) {
    self.postMessage({ type: "error", id: msg.id, error: String(err && err.message ? err.message : err) });
  }
};
"""
    scripts = ("sketch_terrain_worker.js", "vendor/meshopt_reference.js", "sketch_glb.js", "sketch_tile_worker.js")
    worker_body = worker_body.replace("/* FLINT_TERRAIN_WORKER */", "\n".join(
        (Path(__file__).parent / name).read_text(encoding="utf-8") for name in scripts))
    worker_body = worker_body.replace("/* FLINT_MATH_IMPORTS */", Path(__file__).with_name("sketch_wasm_math.js").read_text())
    worker_body = f"const FLINT_WASM_MANIFEST = {manifest_json};\n" + worker_body
    worker_source_json = json.dumps(worker_body)
    return (
        "// Flint Engine v6 Dedicated WASM Worker + SharedArrayBuffer / Transferable Slab Bootstrap\n"
        f"const FLINT_WASM_MANIFEST = {manifest_json};\n"
        f"const FLINT_WASM_WORKER_SOURCE = {worker_source_json};\n"
        "function flintDetectWasmSimd128() {\n"
        "  try {\n"
        "    const probe = new Uint8Array([\n"
        "      0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,10,1,8,0,65,0,253,15,253,98,11\n"
        "    ]);\n"
        "    return typeof WebAssembly !== 'undefined' && WebAssembly.validate(probe);\n"
        "  } catch (_) { return false; }\n"
        "}\n"
        "function createFlintUnifiedWasmWorker(options = {}) {\n"
        "  const simdSupported = flintDetectWasmSimd128();\n"
        "  const useWorker = Boolean(FLINT_WASM_MANIFEST.worker && typeof Worker !== 'undefined' && options.worker !== false);\n"
        "  const sharedMemorySupported = Boolean(typeof SharedArrayBuffer !== 'undefined' && (typeof crossOriginIsolated === 'undefined' || crossOriginIsolated));\n"
        "  const slabFloats = Math.max(12, (options.maxEntities || 256) * 12);\n"
        "  let worker = null;\n"
        "  let workerUrl = null;\n"
        "  let sharedBuffer = null;\n"
        "  let sharedCtrl = null;\n"
        "  let sharedSlabs = null;\n"
        "  let latestSlab = new Float32Array(0);\n"
        "  let latestCount = 0;\n"
        "  let _lastVerifiedSlab = { count: 0, tick: 0, slab: new Float32Array(0) };\n"
        "  let nextReqId = 1;\n"
        "  const pending = new Map();\n"
        "\n"
        "  function _send(msg, transfers = []) {\n"
        "    if (!worker) return Promise.reject(new Error('Flint WASM Worker not started'));\n"
        "    const id = nextReqId++;\n"
        "    msg.id = id;\n"
        "    return new Promise((resolve, reject) => {\n"
        "      pending.set(id, { resolve, reject });\n"
        "      worker.postMessage(msg, transfers);\n"
        "    });\n"
        "  }\n"
        "\n"
        "  async function start(initOpts = {}) {\n"
        "    if (!useWorker) return { workerStarted: false, shared: false };\n"
        "    if (worker) return { workerStarted: true, shared: Boolean(sharedBuffer) };\n"
        "    const blob = new Blob([FLINT_WASM_WORKER_SOURCE], { type: 'application/javascript' });\n"
        "    workerUrl = URL.createObjectURL(blob);\n"
        "    worker = new Worker(workerUrl);\n"
        "    worker.onmessage = (ev) => {\n"
        "      const d = ev.data || {};\n"
        "      if (d.type === 'netJoinRoom') {\n"
        "        const client = options.roomClient || (typeof globalThis !== 'undefined' ? globalThis.flintRoomClient : null);\n"
        "        if (client && typeof client.join === 'function') client.join(d.code, d.relay || undefined);\n"
        "        if (typeof options.onNetJoinRoom === 'function') options.onNetJoinRoom(d.code, d.relay || '');\n"
        "        return;\n"
        "      }\n"
        "      if (d.type === 'netSend') {\n"
        "        const bytes = d.payload ? new Uint8Array(d.payload) : new Uint8Array(0);\n"
        "        const client = options.roomClient || (typeof globalThis !== 'undefined' ? globalThis.flintRoomClient : null);\n"
        "        if (client && typeof client.sendBinary === 'function' && bytes.byteLength > 0) client.sendBinary(bytes);\n"
        "        if (typeof options.onNetSend === 'function') options.onNetSend(bytes);\n"
        "        return;\n"
        "      }\n"
        "      if (d.type === 'stepped') {\n"
        "        latestCount = d.count || 0;\n"
        "        if (d.shared && sharedSlabs) {\n"
        "          latestSlab = sharedSlabs[d.activeBuf & 1].subarray(0, latestCount * 12);\n"
        "        } else if (d.slab) {\n"
        "          latestSlab = new Float32Array(d.slab);\n"
        "        }\n"
        "      }\n"
        "      const p = pending.get(d.id);\n"
        "      if (p) {\n"
        "        pending.delete(d.id);\n"
        "        if (d.type === 'error') p.reject(new Error(d.error || 'Worker error'));\n"
        "        else p.resolve(d);\n"
        "      }\n"
        "    };\n"
        "    if (sharedMemorySupported && options.sharedMemory !== false) {\n"
        "      sharedBuffer = new SharedArrayBuffer(32 + slabFloats * 4 * 2);\n"
        "      sharedCtrl = new Int32Array(sharedBuffer, 0, 8);\n"
        "      sharedSlabs = [\n"
        "        new Float32Array(sharedBuffer, 32, slabFloats),\n"
        "        new Float32Array(sharedBuffer, 32 + slabFloats * 4, slabFloats),\n"
        "      ];\n"
        "    }\n"
        "    return _send({\n"
        "      type: 'init', script: blob,\n"
        "      sharedBuffer,\n"
        "      shared: Boolean(FLINT_WASM_MANIFEST.atomics),\n"
        "      slabFloats,\n"
        "      worldBytes: initOpts.worldBytes || null,\n"
        "      pcgBytes: initOpts.pcgBytes || null,\n"
        "      gravityY: initOpts.gravityY ?? -9.81,\n"
        "      seed: initOpts.seed ?? 1337,\n"
        "    });\n"
        "  }\n"
        "\n"
        "  function syncNetState(state = {}) {\n"
        "    if (!worker) return Promise.resolve({ state: 0, peerId: 1 });\n"
        "    return _send({ type: 'netState', ...state });\n"
        "  }\n"
        "\n"
        "  function pushNetRecv(bytes) {\n"
        "    if (!worker || !bytes) return Promise.resolve({ queued: 0 });\n"
        "    const u8 = bytes instanceof Uint8Array ? bytes.slice() : new Uint8Array(bytes).slice();\n"
        "    return _send({ type: 'netRecv', payload: u8.buffer }, [u8.buffer]);\n"
        "  }\n"
        "\n"
        "  function pumpRoomClient() {\n"
        "    const client = options.roomClient || (typeof globalThis !== 'undefined' ? globalThis.flintRoomClient : null);\n"
        "    if (!worker || !client) return;\n"
        "    if (typeof client.getState === 'function') {\n"
        "      const st = client.getState() || {};\n"
        "      worker.postMessage({ type: 'netState', connected: Boolean(st.connected), connecting: Boolean(st.connecting), rtcActive: Boolean(st.rtcActive), peerId: st.peerId ?? 1 });\n"
        "    }\n"
        "    if (typeof client.recvBinary === 'function') {\n"
        "      for (let i = 0; i < 16; i++) {\n"
        "        const pkt = client.recvBinary();\n"
        "        if (!pkt || pkt.byteLength === 0) break;\n"
        "        const u8 = new Uint8Array(pkt).slice();\n"
        "        worker.postMessage({ type: 'netRecv', payload: u8.buffer }, [u8.buffer]);\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "\n"
        "  function step(dt = 1 / 60, input = null) {\n"
        "    pumpRoomClient();\n"
        "    return _send({ type: 'step', dt, input });\n"
        "  }\n"
        "\n"
        "  async function cookPcg(params = {}, {workers = 1, bytes = null} = {}) {\n"
        "    const res = await _send({ type: bytes ? 'reloadTerrain' : 'cookPcg', params, bytes, workers });\n"
        "    return {\n"
        "      ...res,\n"
        "      vertices: res && res.vertices ? new Float32Array(res.vertices) : new Float32Array(0),\n"
        "      indices: res && res.indices ? new Uint32Array(res.indices) : new Uint32Array(0),\n"
        "      instances: res && res.instances ? new Float32Array(res.instances) : new Float32Array(0),\n"
        "    };\n"
        "  }\n"
        "\n"
        "  function attachPcg() {\n"
        "    return _send({ type: 'attachPcg' });\n"
        "  }\n"
        "\n"
        "  function spawnBody(drawId, shape = 2, x = 0, y = 2, z = 0, hx = 0.5, hy = 0.5, hz = 0.5, mass = 1.0) {\n"
        "    return _send({ type: 'spawnBody', drawId, shape, x, y, z, hx, hy, hz, mass });\n"
        "  }\n"
        "\n"
        "  function spawnCharacter(drawId, x = 0, y = 1.5, z = 0, radius = 0.4, halfHeight = 0.9, moveSpeed = 6.5, jumpVel = 7.2) {\n"
        "    return _send({ type: 'spawnCharacter', drawId, x, y, z, radius, halfHeight, moveSpeed, jumpVel });\n"
        "  }\n"
        "\n"
        "  function stepCharacter(handle, dt = 1 / 60) {\n"
        "    return _send({ type: 'stepCharacter', handle, dt });\n"
        "  }\n"
        "\n"
        "  function sampleTerrainHeight(x = 0, z = 0) {\n"
        "    return _send({ type: 'sampleTerrainHeight', x, z });\n"
        "  }\n"
        "\n"
        "  function readLatestSlab() {\n"
        "    if (sharedCtrl && sharedSlabs) {\n"
        "      const maxEnts = Math.floor(slabFloats / 12);\n"
        "      for (let attempt = 0; attempt < 8; attempt++) {\n"
        "        const seq1 = Atomics.load(sharedCtrl, 2);\n"
        "        if ((seq1 & 1) !== 0) continue;\n"
        "        const idx = Atomics.load(sharedCtrl, 0) & 1;\n"
        "        const cnt = Math.max(0, Math.min(maxEnts, Atomics.load(sharedCtrl, 1)));\n"
        "        const snap = sharedSlabs[idx].slice(0, cnt * 12);\n"
        "        const seq2 = Atomics.load(sharedCtrl, 2);\n"
        "        if (seq1 === seq2) {\n"
        "          _lastVerifiedSlab = { count: cnt, tick: seq2 >>> 1, slab: snap };\n"
        "          return _lastVerifiedSlab;\n"
        "        }\n"
        "      }\n"
        "      return _lastVerifiedSlab;\n"
        "    }\n"
        "    return { count: latestCount, tick: 0, slab: latestSlab };\n"
        "  }\n"
        "\n"
        "  function terminate() {\n"
        "    if (worker) { worker.terminate(); worker = null; }\n"
        "    if (workerUrl) { URL.revokeObjectURL(workerUrl); workerUrl = null; }\n"
        "    for (const request of pending.values()) request.reject(Error('Worker terminated'));\n"
        "    pending.clear();\n"
        "  }\n"
        "\n"
        "  return {\n"
        "    manifest: FLINT_WASM_MANIFEST,\n"
        "    simd128Supported: simdSupported,\n"
        "    simd128Requested: Boolean(FLINT_WASM_MANIFEST.simd128),\n"
        "    workerEnabled: useWorker,\n"
        "    sharedMemorySupported,\n"
        "    modules: Object.keys(FLINT_WASM_MANIFEST.modules || {}),\n"
        "    start,\n"
        "    step,\n"
        "    cookPcg,\n"
        "    attachPcg,\n"
        "    syncNetState,\n"
        "    pushNetRecv,\n"
        "    pumpRoomClient,\n"
        "    spawnBody,\n"
        "    spawnCharacter,\n"
        "    stepCharacter,\n"
        "    getWorldStateHash: () => _send({type: 'worldStateHash'}),\n"
        "    sampleTerrainHeight,\n"
        "    readLatestSlab,\n"
        "    terminate,\n"
        "  };\n"
        "}\n"
        "if (typeof globalThis !== 'undefined') {\n"
        "  globalThis.FLINT_WASM_MANIFEST = FLINT_WASM_MANIFEST;\n"
        "  globalThis.FLINT_WASM_WORKER_SOURCE = FLINT_WASM_WORKER_SOURCE;\n"
        "  globalThis.flintDetectWasmSimd128 = flintDetectWasmSimd128;\n"
        "  globalThis.createFlintUnifiedWasmWorker = createFlintUnifiedWasmWorker;\n"
        "}\n"
    )


class DirectMojoBackend:
    """Mojo emits the relocatable Wasm object itself."""

    def __init__(self, simd128, atomics):
        self.simd128 = simd128
        self.mattr = wasm_target_features(simd128=simd128, atomics=atomics)


class CliWasmBackend:
    """Use pinned `llc` (and optional `opt`) from `.pixi/envs/default/bin` or `FLINT_WASM_LLC`."""

    def __init__(self, llc: Path, opt: Path | None = None, *, simd128: bool = False, atomics: bool = False):
        self.llc = llc
        self.opt = opt
        self.simd128 = bool(simd128)
        self.atomics = bool(atomics)
        self.mattr = wasm_target_features(simd128=self.simd128, atomics=self.atomics)

    def object(self, source: str, output: Path, *, callback: bool = False):
        if callback:
            _check_flint_frame_signature_ir(source)
        work_dir = output.parent
        ir_in = work_dir / (output.stem + ".portable.ll")
        ir_in.write_text(source, encoding="utf-8")
        target_ir = ir_in
        if self.opt is not None:
            ir_opt = work_dir / (output.stem + ".opt.bc")
            subprocess.run(
                [
                    str(self.opt),
                    f"-mtriple={TRIPLE_STR}",
                    f"-mattr={self.mattr}",
                    "-passes=default<O2>",
                    str(ir_in),
                    "-o",
                    str(ir_opt),
                ],
                check=True,
            )
            target_ir = ir_opt
        subprocess.run(
            [
                str(self.llc),
                f"-mtriple={TRIPLE_STR}",
                "-mcpu=generic",
                f"-mattr={self.mattr}",
                "-O2",
                "-filetype=obj",
                str(target_ir),
                "-o",
                str(output),
            ],
            check=True,
        )


class WasmBackend:
    """Use LLVM's C API at build time (single-pass IR parse). The distributed HTML needs only a browser."""

    def __init__(self, mojo=None, *, simd128: bool = False, atomics: bool = False):
        self.lib = load_llvm(mojo=mojo)
        self.simd128 = bool(simd128)
        self.atomics = bool(atomics)
        self.mattr = wasm_target_features(simd128=self.simd128, atomics=self.atomics)
        ptr, string, integer = C.c_void_p, C.c_char_p, C.c_int
        out_ptr, out_msg = C.POINTER(ptr), C.POINTER(string)
        for part in ("TargetInfo", "Target", "TargetMC", "AsmPrinter"):
            self.bind("LLVMInitializeWebAssembly" + part, None)()
        self.bind("LLVMGetTargetFromTriple", integer, string, out_ptr, out_msg)
        self.bind("LLVMCreateTargetMachine", ptr, ptr, string, string, string, integer, integer, integer)
        self.bind("LLVMCreateTargetDataLayout", ptr, ptr)
        self.bind("LLVMContextCreate", ptr)
        self.bind("LLVMCreateMemoryBufferWithMemoryRangeCopy", ptr, string, C.c_size_t, string)
        self.bind("LLVMParseIRInContext", integer, ptr, ptr, out_ptr, out_msg)
        self.bind("LLVMVerifyModule", integer, ptr, integer, out_msg)
        self.bind("LLVMDisposeMessage", None, ptr)
        self.bind("LLVMDisposeModule", None, ptr)
        self.bind("LLVMSetTarget", None, ptr, string)
        self.bind("LLVMSetModuleDataLayout", None, ptr, ptr)
        self.bind("LLVMGetNamedFunction", ptr, ptr, string)
        self.bind("LLVMIsDeclaration", integer, ptr)
        self.bind("LLVMGlobalGetValueType", ptr, ptr)
        self.bind("LLVMPrintTypeToString", ptr, ptr)
        self.bind("LLVMGetFunctionCallConv", C.c_uint, ptr)
        self.bind("LLVMCreatePassBuilderOptions", ptr)
        self.bind("LLVMDisposePassBuilderOptions", None, ptr)
        self.bind("LLVMRunPasses", ptr, ptr, string, ptr, ptr)
        self.bind("LLVMGetErrorMessage", ptr, ptr)
        self.bind("LLVMDisposeErrorMessage", None, ptr)
        self.bind("LLVMTargetMachineEmitToFile", integer, ptr, ptr, string, integer, out_msg)
        target, message = ptr(), string()
        if self.lib.LLVMGetTargetFromTriple(TRIPLE, C.byref(target), C.byref(message)):
            raise ValueError(self.take_message(message))
        # LLVMCodeGenLevelAggressive, default relocation and code model.
        self.machine = self.lib.LLVMCreateTargetMachine(
            target, TRIPLE, b"generic", self.mattr.encode("ascii"), 3, 0, 0
        )
        self.layout = self.lib.LLVMCreateTargetDataLayout(self.machine)
        self.context = self.lib.LLVMContextCreate()

    def bind(self, name, result, *arguments):
        function = getattr(self.lib, name)
        function.restype, function.argtypes = result, arguments
        return function

    def take_message(self, message):
        text = C.string_at(message).decode()
        self.lib.LLVMDisposeMessage(message)
        return text

    def object(self, source, output, *, callback=False):
        # Single-pass parse: `portable_ir` already normalized all float literals in O(N).
        data = source.encode("utf-8")
        buffer = self.lib.LLVMCreateMemoryBufferWithMemoryRangeCopy(data, len(data), b"Flint browser module")
        module, message = C.c_void_p(), C.c_char_p()
        if self.lib.LLVMParseIRInContext(self.context, buffer, C.byref(module), C.byref(message)):
            raise ValueError(self.take_message(message))
        try:
            self.emit(module, output, callback)
        finally:
            self.lib.LLVMDisposeModule(module)

    def emit(self, module, output, callback):
        message = C.c_char_p()
        self.lib.LLVMSetTarget(module, TRIPLE)
        self.lib.LLVMSetModuleDataLayout(module, self.layout)
        # Report incompatible IR before the optimization pipeline can abort.
        invalid = self.lib.LLVMVerifyModule(module, 2, C.byref(message))
        diagnostic = self.take_message(message) if message else ""
        if invalid:
            raise ValueError(diagnostic)
        if callback:
            frame = self.lib.LLVMGetNamedFunction(module, b"flint_frame")
            if (
                not frame
                or self.lib.LLVMIsDeclaration(frame)
                or self.lib.LLVMGetFunctionCallConv(frame)
                or self.take_message(self.lib.LLVMPrintTypeToString(self.lib.LLVMGlobalGetValueType(frame)))
                != "void (float, float)"
            ):
                raise ValueError('Export flint_frame(dt: Float32, time: Float32) with abi("C") and no return value.')
        options = self.lib.LLVMCreatePassBuilderOptions()
        error = self.lib.LLVMRunPasses(module, b"default<O2>", self.machine, options)
        self.lib.LLVMDisposePassBuilderOptions(options)
        if error:
            message = self.lib.LLVMGetErrorMessage(error)
            diagnostic = C.string_at(message).decode()
            self.lib.LLVMDisposeErrorMessage(message)
            raise ValueError(diagnostic)
        if self.lib.LLVMTargetMachineEmitToFile(self.machine, module, os.fsencode(output), 1, C.byref(message)):
            raise ValueError(self.take_message(message))


def create_wasm_backend(mojo=None, *, simd128: bool = False, atomics: bool = False, target=None):
    """Select Mojo object emission or the x32 LLVM lowering backend."""
    if (target or os.environ.get("FLINT_MOJO_WASM_TARGET")) == "direct":
        return DirectMojoBackend(simd128, atomics)
    llc = _resolve_pinned_tool("FLINT_WASM_LLC", ("llc",), mojo=mojo, fallback_path=False)
    if llc is not None:
        opt = _resolve_pinned_tool("FLINT_WASM_OPT", ("opt",), mojo=mojo, fallback_path=False)
        return CliWasmBackend(llc, opt=opt, simd128=simd128, atomics=atomics)
    return WasmBackend(mojo=mojo, simd128=simd128, atomics=atomics)


def portable_ir(text):
    """Single-pass O(N) deterministic LLVM IR normalizer for wasm32 lowering.

    Strips native CPU target attributes, abort stderr reporting, and LLVM 24-only
    lifetime/attribute syntax, and pre-converts all single-precision float literals
    to exact IEEE-754 hex constants so LLVM 20–24 parse the module in one pass.
    """
    triple = "x86_64-unknown-linux-gnux32"
    if f'target triple = "{triple}"' not in text or "p:32:32" not in text:
        raise ValueError("Mojo did not emit the required 32-bit pointer layout.")
    lines = []
    original = text.splitlines()
    used_trap = False
    for index, line in enumerate(original):
        stripped = line.lstrip()
        # Optional unwraps and bounds failures can report to native stderr before
        # trapping. Preserve the trap in Wasm, where no file descriptors exist.
        if (
            stripped.startswith('call void @"std::os::os::_abort_report[')
            and index + 1 < len(original)
            and original[index + 1].strip().startswith("call void @llvm.trap()")
        ):
            continue
        # The failed branch of a checked Mojo array access invokes this helper
        # solely to abort with a formatted diagnostic. Retain bounds checks.
        if stripped.startswith('call void @"std::builtin::debug_assert::_debug_assert_fail_format['):
            lines.append("  call void @llvm.trap()")
            used_trap = True
            continue
        # LLVM 24 changed the signature of these optional stack-liveness hints.
        # Omitting them preserves storage lifetime on older code generators.
        if re.match(r"^\s*(?:declare|(?:(?:tail|notail) )?call) void @llvm\.lifetime\.(?:start|end)\.p\d+\(", line):
            continue
        if line.startswith("attributes #"):
            line = re.sub(r'"target-(?:cpu|features)"="[^"]*"', "", line)
            # Optional optimizer hint introduced after LLVM 20.
            line = re.sub(r"\bnocreateundeforpoison\b", "", line)
            line = re.sub(r"\{\s*\}", '{ "target-cpu"="generic" }', line)
            lines.append(line)
            continue
        if re.search(r'\basm\s+(?:sideeffect\s+)?"|@llvm\.(?:x86|aarch64)\.', line):
            raise ValueError("The callback uses native assembly or a CPU-specific intrinsic.")
        lines.append(normalize_ir_line_floats(line))
    if used_trap and not any(line.startswith("declare void @llvm.trap()") for line in lines):
        lines.append("declare void @llvm.trap()")
    return "\n".join(lines) + "\n"


def _mojo_subprocess_env(mojo) -> dict[str, str]:
    """Ensure MODULAR_HOME and LD_LIBRARY_PATH are set when invoking a pixi/conda mojo binary directly."""
    env = os.environ.copy()
    mojo_path = Path(str(mojo)).resolve()
    if mojo_path.parent.name == "bin":
        prefix = mojo_path.parent.parent
        share_max = prefix / "share" / "max"
        lib_dir = prefix / "lib"
        if share_max.is_dir() and not env.get("MODULAR_HOME"):
            env["MODULAR_HOME"] = str(share_max)
        if lib_dir.is_dir():
            prev = env.get("LD_LIBRARY_PATH", "")
            lib_s = str(lib_dir)
            if lib_s not in prev.split(":"):
                env["LD_LIBRARY_PATH"] = f"{lib_s}:{prev}" if prev else lib_s
    return env


def direct_sdk_compiler():
    configured = os.environ.get("FLINT_WASM32_MOJO")
    candidates = [Path(configured).expanduser()] if configured else [
        ROOT / "build/wasm32-sdk/mojo", Path.home() / ".local/flint-wasm32/bin/mojo",
    ]
    return next((path for path in candidates if path.is_file() and os.access(path, os.X_OK)), None)


def compile_callback(mojo, source, destination, *, simd128=False, atomics=False, target=None):
    """Prefer the installed SDK. Forced backend selections never switch compilers."""
    policy = target or os.environ.get("FLINT_MOJO_WASM_TARGET") or "auto"
    if policy not in ("auto", "pinned", "direct"):
        raise ValueError(f"Unknown callback target {policy!r}. Choose auto, direct or pinned.")
    if policy == "auto":
        sdk = direct_sdk_compiler()
        if sdk is not None:
            try:
                _compile_callback(sdk, source, destination, simd128, "direct", atomics=atomics)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                print(f"[Flint Web Runtime] Direct compilation failed ({error}). Retrying with pinned Mojo.", file=sys.stderr)
            else:
                print("[Flint Web Runtime] Callback backend: direct", file=sys.stderr)
                return
        else:
            print("[Flint Web Runtime] Direct SDK unavailable. Using pinned Mojo.", file=sys.stderr)
        policy = "pinned"
    _compile_callback(mojo, source, destination, simd128, policy, atomics=atomics)
    print(f"[Flint Web Runtime] Callback backend: {policy}", file=sys.stderr)


def _compile_callback(mojo, source, destination, simd128, target, *, atomics=False):
    source = source.resolve(strict=True)
    # Callback exports its own linear memory (`--export-memory`); `--shared-memory` requires `--import-memory`.
    backend = create_wasm_backend(mojo=mojo, simd128=simd128, atomics=False, target=target)
    linker_cmd = resolve_wasm_linker(mojo)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flint-sketch-wasm-", dir=destination.parent) as tmp:
        work = Path(tmp).resolve()
        callback = _runtime_object(mojo, backend, work, source, "callback", (), callback=True)
        state = work / "state.o"
        if isinstance(backend, DirectMojoBackend):
            state = _runtime_object(mojo, backend, work, Path(__file__).with_name("sketch_state.mojo"), "state", ())
        else:
            backend.object(Path(__file__).with_name("sketch_state.ll").read_text(), state)
        allowed = SCENE_IMPORTS + MATH_IMPORTS + [name + "f" for name in MATH_IMPORTS]
        (work / "imports").write_text("\n".join(allowed) + "\n")
        subprocess.run(
            [
                *linker_cmd,
                "--no-entry",
                "--export=flint_frame",
                "--export-if-defined=flint_control",
                "--export-if-defined=flint_read",
                "--export-if-defined=flint_sync_transforms_ptr",
                "--export-if-defined=flint_sync_transform_count",
                "--export=__heap_base",
                "--export-memory",
                "--fatal-warnings",
                "--strip-debug",
                f"--allow-undefined-file={work / 'imports'}",
                callback,
                state,
                "-o",
                work / "behavior.wasm",
            ],
            check=True,
        )
        linked = work / "behavior.wasm"
        abi, _, _ = wasm_abi.inspect(linked.read_bytes())
        if abi["exports"].get("flint_frame") != [["f32", "f32"], []]:
            raise ValueError('Export flint_frame(dt: Float32, time: Float32) with abi("C") and no return value.')
        os.replace(linked, destination)


def compile_audio_worklet(mojo, source: Path, destination: Path, *, simd128: bool = False, atomics: bool = False):
    """Compiles `src/flint/audio/wasm_worklet.mojo` into a freestanding `wasm32` AudioWorklet `.wasm`."""
    source = source.resolve(strict=True)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # AudioWorklet exports its own linear memory (`--export-memory`); never pair with `--shared-memory`.
    backend = create_wasm_backend(mojo=mojo, simd128=simd128, atomics=False)
    linker_cmd = resolve_wasm_linker(mojo)
    with tempfile.TemporaryDirectory(prefix="flint-audio-wasm-") as tmp:
        work = Path(tmp)
        obj = _runtime_object(mojo, backend, work, source, "audio_worklet", AUDIO_WORKLET_EXPORTS)
        math_syms = MATH_IMPORTS + AUDIO_EXTRA_MATH_IMPORTS
        allowed = math_syms + [name + "f" for name in math_syms] + list(WORLD_NET_HOST_IMPORTS)
        (work / "imports").write_text("\n".join(allowed) + "\n", encoding="utf-8")
        link_args = [
            *linker_cmd,
            "--no-entry",
            "--gc-sections",
            "--export-memory",
            "--export=__heap_base",
            *[f"--export={sym}" for sym in AUDIO_WORKLET_EXPORTS],
            *[f"--export-if-defined={sym}" for sym in AUDIO_WORKLET_OPTIONAL_EXPORTS],
            "--fatal-warnings",
            "--strip-debug",
            # Remove LEB padding left for relocations in the linked worklet.
            "--compress-relocations",
            f"--allow-undefined-file={work / 'imports'}",
            str(obj),
            "-o",
            str(destination),
        ]
        subprocess.run(link_args, check=True)


def _runtime_object(mojo, backend, work, source, name, exports, *, callback=False, defines=(), plain_fma=False):
    source = Path(source).resolve(strict=True)
    ir = work / (name + ".ll")
    obj = work / (name + ".o")
    direct = isinstance(backend, DirectMojoBackend)
    subprocess.run([
        str(mojo), "build", str(source), "-I", str(ROOT / "src"), "-I", str(source.parent),
        "-O3", "--fp-mode", "contract=off", "--Werror",
        "--target-triple", TRIPLE_STR if direct else "x86_64-unknown-linux-gnux32",
        "--target-cpu", "generic" if direct else "x86-64",
        *(["--target-features", backend.mattr] if direct else []),
        *(["-D", "FLINT_WASM_SIMD=1"] if backend.simd128 and not callback else []),
        *(arg for define in defines for arg in ("-D", define)),
        "--emit", "object" if direct else "llvm", "-o", str((obj if direct else ir).resolve()),
    ], env=_mojo_subprocess_env(mojo), check=True)
    if direct:
        return obj  # LLD checks all required exports and the host import allowlist.
    ir_text = portable_ir(ir.read_text(encoding="utf-8"))
    if "flint_speech_poll" in exports or "flint_world_consume_haptic_rumble" in exports:
        # Resolve direct push imports as internal no-op stubs inside world_runtime.o so
        # haptics & speech flow exclusively via the pull/poll exports on both main thread
        # and Dedicated Web Workers without adding extra mandatory WASM host imports or `.o` files.
        ir_text = re.sub(
            r"^\s*declare\b[^\n]*@(flint_gamepad_rumble|flint_haptic_pulse|flint_speech_speak|flint_speech_cancel)\(([^)]*)\)[^\n]*$",
            r"define internal i32 @\1(\2) {\n  ret i32 0\n}",
            ir_text,
            flags=re.MULTILINE,
        )
    for sym in exports:
        if not re.search(rf"^\s*define\b[^\n]*@{re.escape(sym)}\(", ir_text, re.MULTILINE):
            raise ValueError(f'{name} must export {sym} with abi("C").')
    if plain_fma:
        # WebAssembly has no fused multiply-add, so each one would be a call out of the module.
        ir_text = ir_text.replace("@llvm.fma.", "@llvm.fmuladd.")
    backend.object(ir_text, obj, callback=callback)
    return obj


def _arena_source():
    return ROOT / "src/flint/wasm/arena_alloc.mojo"


def _wasm_heap_base(wasm_path: Path) -> int:
    """Reads the exported `__heap_base` global value from a linked wasm32 module (0 if absent)."""
    data = Path(wasm_path).read_bytes()
    r = wasm_abi.Reader(data)
    if r.take(8) != b"\0asm\1\0\0\0":
        return 0
    imported_globals = 0
    globals_i32: list[int | None] = []
    heap_base_idx: int | None = None
    while r.pos < len(data):
        kind = r.byte()
        sec = wasm_abi.Reader(r.take(r.uint()))
        if kind == 2:  # Import
            for _ in range(sec.uint()):
                sec.name(); sec.name()
                tag = sec.byte()
                if tag == 0:
                    sec.uint()
                elif tag == 1:
                    sec.byte(); wasm_abi.limits(sec)
                elif tag == 2:
                    wasm_abi.limits(sec)
                elif tag == 3:
                    sec.take(2)
                    imported_globals += 1
        elif kind == 6:  # Global
            for _ in range(sec.uint()):
                sec.take(2)  # valtype, mut
                op = sec.byte()
                val: int | None = None
                if op == 0x41:  # i32.const (signed LEB128)
                    res, shift, b = 0, 0, 0
                    for _ in range(5):
                        b = sec.byte()
                        res |= (b & 0x7F) << shift
                        shift += 7
                        if (b & 0x80) == 0:
                            break
                    if shift < 32 and (b & 0x40):
                        res |= -(1 << shift)
                    val = res & 0xFFFFFFFF
                elif op == 0x42:
                    for _ in range(10):
                        if (sec.byte() & 0x80) == 0:
                            break
                elif op == 0x43:
                    sec.take(4)
                elif op == 0x44:
                    sec.take(8)
                while sec.pos < len(sec.data) and sec.byte() != 0x0B:
                    pass
                globals_i32.append(val)
        elif kind == 7:  # Export
            for _ in range(sec.uint()):
                name, tag, idx = sec.name(), sec.byte(), sec.uint()
                if tag == 3 and name == "__heap_base":
                    heap_base_idx = idx
    if heap_base_idx is None:
        return 0
    local_idx = heap_base_idx - imported_globals
    if 0 <= local_idx < len(globals_i32) and globals_i32[local_idx] is not None:
        return int(globals_i32[local_idx])
    return 0


def _compile_direct_world_stubs(mojo, backend: DirectMojoBackend, work: Path) -> Path:
    """Emits a freestanding `.o` with C-ABI no-op stubs for world_runtime push-hook imports under `--direct-wasm32`."""
    stub_src = work / "_world_direct_stubs.mojo"
    stub_src.write_text(
        '@export("flint_speech_speak")\n'
        'def flint_speech_speak(text_ptr: Int, text_len: Int32, interrupt: Int32, rate: Float32) abi("C") -> Int32:\n'
        '    return Int32(0)\n\n'
        '@export("flint_speech_cancel")\n'
        'def flint_speech_cancel() abi("C") -> Int32:\n'
        '    return Int32(0)\n\n'
        '@export("flint_gamepad_rumble")\n'
        'def flint_gamepad_rumble(pad_idx: Int32, low: Float32, high: Float32, duration_ms: Float32) abi("C") -> Int32:\n'
        '    return Int32(0)\n\n'
        '@export("flint_haptic_pulse")\n'
        'def flint_haptic_pulse(duration_ms: Int32) abi("C") -> Int32:\n'
        '    return Int32(0)\n',
        encoding="utf-8",
    )
    return _runtime_object(mojo, backend, work, stub_src, "_world_direct_stubs", ())


def _link_runtime(
    mojo,
    work,
    destination,
    obj,
    exports,
    arena_object,
    import_memory,
    global_base,
    *,
    atomics: bool = False,
    extra_objects: tuple[Path, ...] = (),
):
    objects = [str(obj)]
    for extra in extra_objects:
        objects.append(str(extra))
    symbols = list(exports)
    if arena_object is not None:
        objects.append(str(arena_object))
        symbols.extend(ARENA_ALLOC_EXPORTS)
    math_syms = MATH_IMPORTS + AUDIO_EXTRA_MATH_IMPORTS
    allowed = math_syms + [name + "f" for name in math_syms] + list(WORLD_NET_HOST_IMPORTS)
    imports = work / "imports"
    imports.write_text("\n".join(allowed) + "\n", encoding="utf-8")
    mem_flags = (
        ["--import-memory", f"--global-base={int(global_base)}", "-z", "stack-size=32768"]
        if import_memory
        else ["--export-memory"]
    )
    if atomics and import_memory:
        mem_flags.extend(["--shared-memory", "--max-memory=268435456"])
    subprocess.run([
        *resolve_wasm_linker(mojo), "--no-entry", "--gc-sections", *mem_flags, "--export=__heap_base",
        *[f"--export={sym}" for sym in symbols], "--fatal-warnings", "--strip-debug",
        f"--allow-undefined-file={imports}", *objects, "-o", str(destination),
    ], check=True)
    if import_memory:
        _, layout, shim = wasm_abi.inspect(Path(destination).read_bytes())
        if not layout:
            raise ValueError("Linked runtime is missing its compiled PCG layout")
        with Path(destination).open("ab") as output:
            output.write(wasm_abi.custom("flint.pcg.calls", shim))
            output.write(wasm_abi.custom("flint.pcg.layout", layout))


def _standalone_runtime(mojo, source, destination, name, exports, simd128, import_memory,
                        global_base, link_arena, arena_object, cache_dir, incremental, atomics=False):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    use_atomics = bool(atomics and import_memory)
    backend = create_wasm_backend(mojo=mojo, simd128=simd128, atomics=use_atomics)
    with tempfile.TemporaryDirectory(prefix="flint-runtime-wasm-") as tmp:
        work = Path(tmp)
        toolchain = _toolchain_key(mojo, backend) if incremental else None
        obj = _cached_runtime_object(mojo, backend, work, source, name, exports, cache_dir, toolchain)
        extra_objects: tuple[Path, ...] = ()
        if isinstance(backend, DirectMojoBackend) and (
            "flint_speech_poll" in exports or "flint_world_consume_haptic_rumble" in exports
        ):
            extra_objects = (_compile_direct_world_stubs(mojo, backend, work),)
        if link_arena and arena_object is None:
            arena_object = _cached_runtime_object(
                mojo, backend, work, _arena_source(), "arena_alloc", ARENA_ALLOC_EXPORTS, cache_dir, toolchain,
            )
        _link_runtime(
            mojo,
            work,
            destination,
            obj,
            exports,
            arena_object,
            import_memory,
            global_base,
            atomics=use_atomics,
            extra_objects=extra_objects,
        )


def compile_world_runtime(mojo, source: Path, destination: Path, *, simd128: bool = False,
                          atomics: bool = False, import_memory: bool = False, global_base: int = 32768,
                          link_arena: bool = False, arena_object: Path | None = None,
                          cache_dir: Path | None = None, incremental: bool = True):
    _standalone_runtime(mojo, source, destination, "world_runtime", WORLD_RUNTIME_EXPORTS,
                        simd128, import_memory, global_base, link_arena, arena_object, cache_dir, incremental, atomics=atomics)


def compile_pcg_runtime(mojo, source: Path, destination: Path, *, simd128: bool = False,
                        atomics: bool = False, import_memory: bool = False, global_base: int = 262144,
                        link_arena: bool = False, arena_object: Path | None = None,
                        cache_dir: Path | None = None, incremental: bool = True):
    _standalone_runtime(mojo, source, destination, "pcg_runtime", PCG_RUNTIME_EXPORTS,
                        simd128, import_memory, global_base, link_arena, arena_object, cache_dir, incremental, atomics=atomics)


def compile_library(mojo, source: Path, destination: Path, exports, *, simd128: bool = True,
                    stack_size: int = 1 << 22, math: str = "none") -> Path:
    """Builds a Mojo module that uses `String` and `List` into one `.wasm` without host imports.

    Links `flint.wasm.heap_runtime` for memory. Its `flint_heap_alloc` and `flint_heap_free` exports
    let the page pass data in. Memory grows on demand, so the page must read `memory.buffer` again
    after each call. `math` says where functions such as `sin` come from: "host" imports them from the
    page's `Math`, "linked" adds `flint.wasm.math_runtime` to the module. With "host", a fused
    multiply-add becomes a multiplication and an addition inside the module, because calling the page
    for each one is several times slower.
    """
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    backend = create_wasm_backend(mojo=mojo, simd128=simd128, target="pinned")
    with tempfile.TemporaryDirectory(prefix="flint-library-wasm-") as tmp:
        work = Path(tmp)
        obj = _runtime_object(mojo, backend, work, source, "library", tuple(exports),
                              defines=("FLINT_NO_FILES=1",), plain_fma=math == "host")
        heap = _runtime_object(mojo, backend, work, ROOT / "src/flint/wasm/heap_runtime.mojo", "heap", HEAP_EXPORTS)
        libc = work / "libc.o"
        backend.object(Path(__file__).with_name("wasm_libc.ll").read_text(encoding="utf-8"), libc)
        names = [name + suffix for name in MATH_IMPORTS + AUDIO_EXTRA_MATH_IMPORTS for suffix in ("", "f")]
        imports = work / "imports"
        imports.write_text("\n".join(names if math == "host" else []) + "\n", encoding="utf-8")
        objects = [obj, heap, libc]
        if math == "linked":
            objects.append(_runtime_object(mojo, backend, work, ROOT / "src/flint/wasm/math_runtime.mojo", "math",
                                           LINKED_MATH_EXPORTS))
        subprocess.run([
            *resolve_wasm_linker(mojo), "--no-entry", "--gc-sections", "--export-memory", "--stack-first",
            "-z", f"stack-size={int(stack_size)}", *[f"--export={sym}" for sym in (*exports, *HEAP_EXPORTS[:2])],
            f"--allow-undefined-file={imports}",
            "--fatal-warnings", "--strip-debug", *map(str, objects), "-o", str(destination),
        ], check=True)
    return destination


def _toolchain_key(mojo, backend):
    """Identify the compiler, installed standard library, LLVM backend, flags and IR lowering."""
    if isinstance(backend, DirectMojoBackend):
        # A Bazel launcher's executable and stdlib live in external runfiles.
        return None
    env = _mojo_subprocess_env(mojo)
    compiler = Path(shutil.which(str(mojo)) or mojo).resolve(strict=True)
    config = Path(env.get("MODULAR_HOME", compiler.parent.parent / "share/max")) / "modular.cfg"
    prefix = compiler.parent.parent
    tools = [compiler]
    if isinstance(backend, CliWasmBackend):
        tools.extend(p for p in (backend.llc, backend.opt) if p)
    else:
        library = Path(backend.lib._name)
        if not library.is_file():
            # dlopen can resolve a soname through the system dynamic loader.
            maps = Path("/proc/self/maps")
            if not maps.is_file():
                return None
            library = next((Path(line.split(None, 5)[5]) for line in maps.read_text().splitlines()
                            if line.endswith("/" + library.name)), None)
            if library is None:
                return None
        tools.append(library)
    config_text = config.read_text() if config.is_file() else ""
    import_path = re.search(r"(?m)^import_path\s*=\s*(.+)$", config_text)
    std = Path(import_path[1].strip()) if import_path else prefix / "lib/mojo"
    if not (std / "std.mojoc").is_file():
        return None
    tools.extend(sorted(std.glob("*.mojoc")))
    identities = []
    for tool in tools:
        path = tool.resolve(strict=True)
        stat = path.stat()
        identities.append((str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns))
    settings = {k: v for k, v in env.items() if k.startswith(("MOJO_", "MODULAR_", "LD_", "DYLD_"))}
    return [hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), str(ROOT.resolve()),
            backend.mattr, identities, config_text, settings, os.environ.get("FLINT_MOJO_WASM_TARGET")]


def _source_key(source):
    """Follow freestanding from-imports. Bypass reuse when resolution is ambiguous."""
    source = Path(source).resolve(strict=True)
    roots = [source.parent, ROOT / "src", Path.cwd()]
    pending = [source]
    inputs = {}
    while pending:
        path = pending.pop()
        if path in inputs:
            continue
        data = path.read_bytes()
        inputs[path] = hashlib.sha256(data).hexdigest()
        # The freestanding kernels use absolute from-imports of specific source modules.
        # Delegate other import forms to Mojo without caching their object.
        try:
            tokens = list(tokenize.tokenize(io.BytesIO(data).readline))
        except (tokenize.TokenError, IndentationError):
            return None
        for i, token in enumerate(tokens):
            if token.type != tokenize.NAME or token.string != "import":
                continue
            j = i - 1
            while j >= 0 and (tokens[j].type == tokenize.NAME or tokens[j].string == "."):
                if tokens[j].string == "from":
                    break
                j -= 1
            if j < 0 or tokens[j].string != "from":
                return None
            module = "".join(t.string for t in tokens[j + 1:i])
            if not re.fullmatch(r"\w+(?:\.\w+)*", module):
                return None
            parts = module.split(".")
            roots_here = set(roots + [path.parent])
            if parts[0] == "std":
                if any((root / "std").exists() or (root / "std.mojoc").exists()
                       or (root / "std.mojo").exists() for root in roots_here):
                    return None
                continue
            candidates = set()
            for root in roots_here:
                leaf = root.joinpath(*parts)
                if leaf.is_dir() or leaf.with_suffix(".mojoc").exists():
                    return None
                if leaf.with_suffix(".mojo").is_file():
                    candidates.add(leaf.with_suffix(".mojo").resolve())
                    for depth in range(1, len(parts)):
                        init = root.joinpath(*parts[:depth], "__init__.mojo")
                        if init.is_file():
                            pending.append(init.resolve())
            if len(candidates) != 1:
                return None
            pending.extend(candidates)
    return sorted((str(p), digest) for p, digest in inputs.items())


def _cached_runtime_object(mojo, backend, work, source, name, exports, cache_dir, toolchain):
    inputs = _source_key(source) if toolchain is not None else None
    if inputs is None:
        print(f"[Flint Wasm] compile {name}", file=sys.stderr)
        return _runtime_object(mojo, backend, work, source, name, exports)
    key = hashlib.sha256(json.dumps([name, str(Path(source).resolve()), inputs, toolchain],
                                    sort_keys=True).encode()).hexdigest()
    base = Path(cache_dir) if cache_dir is not None else ROOT / "build/wasm-objects"
    directory = base / name / key
    directory.mkdir(parents=True, exist_ok=True)
    for obj in directory.glob("*.o"):
        if hashlib.sha256(obj.read_bytes()).hexdigest() == obj.stem:
            print(f"[Flint Wasm] reuse {name}", file=sys.stderr)
            return obj
    print(f"[Flint Wasm] compile {name}", file=sys.stderr)
    obj = _runtime_object(mojo, backend, work, source, name, exports)
    if inputs == _source_key(source):
        # Publish complete, verified objects even if multiple exports share this cache.
        data = obj.read_bytes()
        destination = directory / (hashlib.sha256(data).hexdigest() + ".o")
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(destination)
    return obj


@contextmanager
def _export_lock(directory):
    """Serialize the short final rename sequence for writers targeting the same export."""
    if os.name == "nt":
        import msvcrt
        with (directory / ".flint-export.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fd = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


def compile_unified_world_pcg(
    mojo,
    world_source: Path,
    pcg_source: Path,
    out_dir: Path,
    *,
    simd128: bool = False,
    atomics: bool = False,
    cache_dir: Path | None = None,
    incremental: bool = True,
) -> dict:
    """Compiles both `world_runtime.wasm` and `pcg_runtime.wasm` linked with `arena_alloc.mojo`
    using `--import-memory` and disjoint static segments so they share ONE linear `WebAssembly.Memory`
    inside `createFlintUnifiedWasmWorker` (enabling zero-copy `flint_world_attach_pcg`)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    world_wasm = out_dir / "world_runtime.wasm"
    pcg_wasm = out_dir / "pcg_runtime.wasm"
    with tempfile.TemporaryDirectory(prefix=".flint-unified-", dir=out_dir) as tmp:
        backend = create_wasm_backend(mojo=mojo, simd128=simd128, atomics=atomics)
        work = Path(tmp)
        toolchain = _toolchain_key(mojo, backend) if incremental else None
        arena_object = _cached_runtime_object(
            mojo, backend, work, _arena_source(), "arena_alloc", ARENA_ALLOC_EXPORTS, cache_dir, toolchain,
        )
        world_extra: tuple[Path, ...] = ()
        if isinstance(backend, DirectMojoBackend):
            world_extra = (_compile_direct_world_stubs(mojo, backend, work),)
        world_obj = _cached_runtime_object(
            mojo, backend, work, world_source, world_wasm.stem, WORLD_RUNTIME_EXPORTS, cache_dir, toolchain
        )
        _link_runtime(
            mojo, work, work / world_wasm.name, world_obj, WORLD_RUNTIME_EXPORTS,
            arena_object, True, 32768, atomics=atomics, extra_objects=world_extra,
        )
        world_hb = _wasm_heap_base(work / world_wasm.name)
        pcg_global_base = max(262144, ((world_hb + 65535) // 65536) * 65536)
        if world_hb > pcg_global_base:
            raise ValueError(
                f"Unified shared linear memory overlap: world __heap_base ({world_hb}) > pcg_global_base ({pcg_global_base})"
            )
        pcg_obj = _cached_runtime_object(
            mojo, backend, work, pcg_source, pcg_wasm.stem, PCG_RUNTIME_EXPORTS, cache_dir, toolchain
        )
        _link_runtime(
            mojo, work, work / pcg_wasm.name, pcg_obj, PCG_RUNTIME_EXPORTS,
            arena_object, True, pcg_global_base, atomics=atomics,
        )
        files = {"world_runtime": world_wasm.name, "pcg_runtime": pcg_wasm.name}
        manifest = linked_worker_manifest(files, {k:work/name for k,name in files.items()})
        manifest["shared_linear_memory"] = True
        manifest["arena_allocator"] = True
        manifest["world_heap_base"] = world_hb
        manifest["pcg_global_base"] = pcg_global_base
        manifest_path = out_dir / "unified.manifest.json"
        worker_js_path = out_dir / "unified.worker.js"
        (work / manifest_path.name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (work / worker_js_path.name).write_text(generate_worker_bootstrap_js(manifest), encoding="utf-8")
        # Stage every output before publishing, including failed or concurrent rebuilds.
        with _export_lock(out_dir):
            for destination in (world_wasm, pcg_wasm, manifest_path, worker_js_path):
                (work / destination.name).replace(destination)
    return {
        "world_wasm": world_wasm,
        "pcg_wasm": pcg_wasm,
        "manifest": manifest_path,
        "worker_js": worker_js_path,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("sketch", "audio-worklet", "world-runtime", "pcg-runtime", "unified-world-pcg"),
        default="sketch",
        help="Compilation target mode (default: sketch).",
    )
    parser.add_argument(
        "--unified-world-pcg",
        action="store_true",
        help="Compile unified world_runtime.wasm + pcg_runtime.wasm linked with arena_alloc.mojo and --import-memory.",
    )
    parser.add_argument("--cache-dir", type=Path, help="World and PCG build object cache (default: build/wasm-objects).")
    parser.add_argument("--no-cache", action="store_true", help="Build world and PCG runtimes without reading or writing cached objects.")
    parser.add_argument(
        "--pcg-source",
        type=Path,
        default=ROOT / "src" / "flint" / "wasm" / "pcg_runtime.mojo",
        help="PCG Mojo source for --unified-world-pcg mode.",
    )
    parser.add_argument(
        "--simd128",
        action="store_true",
        help="Enable WebAssembly SIMD128 (+simd128) target feature during LLVM lowering.",
    )
    parser.add_argument(
        "--atomics",
        action="store_true",
        help="Enable WebAssembly shared-memory atomics (+atomics) for SharedArrayBuffer Web Workers.",
    )
    parser.add_argument(
        "--import-memory",
        action="store_true",
        help="Link with --import-memory (`env.memory`) so world + PCG modules share one linear memory.",
    )
    parser.add_argument(
        "--worker",
        action="store_true",
        help="Emit sidecar Dedicated Web Worker + SharedArrayBuffer bootstrap (<dest>.manifest.json + <dest>.worker.js).",
    )
    parser.add_argument("mojo")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--pinned-wasm32", action="store_true", help="Use the pinned x32 LLVM callback exporter.")
    targets.add_argument("--direct-wasm32", action="store_true", help="Link native Mojo wasm32 objects (SDK: pixi run setup-wasm32).")
    args = parser.parse_args()
    if args.pinned_wasm32 and (args.mode != "sketch" or args.unified_world_pcg):
        parser.error("--pinned-wasm32 selects the sketch callback backend")
    if args.direct_wasm32:
        os.environ["FLINT_MOJO_WASM_TARGET"] = "direct"
    try:
        if args.unified_world_pcg or args.mode == "unified-world-pcg":
            compile_unified_world_pcg(
                args.mojo, args.source, args.pcg_source, args.destination, simd128=args.simd128,
                atomics=args.atomics, cache_dir=args.cache_dir, incremental=not args.no_cache
            )
            sys.exit(0)
        if args.mode == "audio-worklet":
            compile_audio_worklet(args.mojo, args.source, args.destination, simd128=args.simd128, atomics=args.atomics)
        elif args.mode == "world-runtime":
            compile_world_runtime(
                args.mojo,
                args.source,
                args.destination,
                simd128=args.simd128,
                atomics=args.atomics,
                import_memory=args.import_memory,
                link_arena=args.import_memory,
                cache_dir=args.cache_dir, incremental=not args.no_cache,
            )
        elif args.mode == "pcg-runtime":
            compile_pcg_runtime(
                args.mojo,
                args.source,
                args.destination,
                simd128=args.simd128,
                atomics=args.atomics,
                import_memory=args.import_memory,
                link_arena=args.import_memory,
                cache_dir=args.cache_dir, incremental=not args.no_cache,
            )
        else:
            compile_callback(args.mojo, args.source, args.destination, simd128=args.simd128,
                             atomics=args.atomics, target="pinned" if args.pinned_wasm32 else None)
        if args.worker:
            manifest = linked_worker_manifest({args.mode: args.destination.name}, {args.mode: args.destination})
            args.destination.with_suffix(".manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            args.destination.with_suffix(".worker.js").write_text(
                generate_worker_bootstrap_js(manifest), encoding="utf-8"
            )
    except (AttributeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"[Flint Web Runtime] {error}")
