"""Publish the native mesh take as one offline-capable HTML file."""
import argparse
import base64
import hashlib
import html
import json
import os
import re
import shutil
import tempfile
import zlib
from pathlib import Path

CORE_RUNTIME_FILES = (
    "sketch_lights.js",
    "sketch_geometry.js",
    "sketch_terrain.js",
    "sketch_textures.js",
    "vendor/meshopt_reference.js",
    "sketch_glb.js",
    "sketch_models.js",
    "sketch_groups.js",
    "sketch_shadows.js",
    "sketch_camera.js",
    "sketch_pick.js",
    "sketch_ray_queries.js",
    "sketch_draws.js",
    "sketch_walk.js",
    "sketch_edits.js",
    "sketch_embed_bridge.js",
    "sketch_contacts.js",
    "sketch_audio_worklet.js",
    "sketch_meshlets.js",
    "sketch_gpu_scene.js",
    "sketch_webgpu.js",
    "sketch_webgpu_compute.js",
)

PUBLIC_RUNTIME_SYMBOLS = (
    "createFlintScene",
    "makeFlintGeometry",
    "createFlintTerrain",
    "createFlintCamera",
    "evaluateFlintCameraSpline",
    "createFlintPicker",
    "createFlintTextures",
    "createFlintModels",
    "createFlintShadows",
    "createFlintRayQueries",
    "createFlintDrawPlanner",
    "flintSceneryDetail",
    "flintAdaptiveResolution",
    "flintClipPlanes",
    "attachFlintViewer",
    "mountFlintContactReview",
    "createFlintWalkControls",
    "createFlintSpatialAudio",
    "createFlintAudioWorklet",
    "createFlintWebGPURenderer",
    "createFlintGpuSurface",
    "createFlintDrawPlan",
    "flintInstanceRuns",
    "createFlintWebGPUComputeEngine",
    "probeWebGPUBackend",
    "buildWebGPUSurfaceModule",
    "parseCubeLut3D",
    "unpackWasmTransformSlab",
    "flintAudioCamera",
    "createFlintLights",
    "loadFlintRuntime",
    "loadFlintWorldRuntime",
    "loadFlintWorldWorkerRuntime",
    "loadFlintPcgWasm",
    "createFlintClips",
    "FlintSceneEdits",
)

COMPAT_WINDOW_SYMBOLS = (
    "createFlintSpatialAudio",
    "createFlintAudioWorklet",
    "createFlintWebGPURenderer",
    "probeWebGPUBackend",
    "buildWebGPUSurfaceModule",
    "parseCubeLut3D",
    "createFlintWalkControls",
    "loadFlintWorldRuntime",
    "loadFlintWorldWorkerRuntime",
    "loadFlintPcgWasm",
    "flintAudioCamera",
    "FlintSceneEdits",
)


def wrap_scoped_runtime(body: str, *, include_compat: bool = True) -> str:
    """Wrap concatenated runtime scripts in a strict IIFE exposing `window.FlintWebRuntime`."""
    export_lines = "\n".join(
        f'  if (typeof {name} === "function") exported.{name} = {name};'
        for name in PUBLIC_RUNTIME_SYMBOLS
    )
    compat_lines = (
        "\n".join(
            f'  if (typeof {name} === "function") globalThis.{name} = {name};'
            for name in COMPAT_WINDOW_SYMBOLS
        )
        if include_compat
        else ""
    )
    parts = [
        '"use strict";',
        "(() => {",
        body,
        "  const exported = Object.assign({}, globalThis.FlintWebRuntime || {});",
        export_lines,
        "  globalThis.FlintWebRuntime = Object.freeze(exported);",
    ]
    if compat_lines:
        parts.append(compat_lines)
    parts.append("})();")
    return "\n".join(parts)


def _safe_script_json(payload) -> str:
    return json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")


def _load_meta(source: Path) -> dict:
    meta_path = Path(str(source) + ".meta.json")
    default_meta = {
        "version": 1,
        "handedness": "right",
        "lookdev": {},
        "supported_catalog": [
            "iridescence",
            "subsurface",
            "custom-shader",
            "detail-normal",
            "glass",
            "toon",
            "water",
            "particles",
            "fog",
            "bloom",
            "camera-texture",
        ],
        "downgrades": [],
        "gaussian_splats": [],
        "gaussian_splats_count": 0,
        "tweaks": {"version": 1, "controls": []},
    }
    if not meta_path.is_file():
        return default_meta
    try:
        parsed = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            merged = dict(default_meta)
            merged.update(parsed)
            return merged
    except Exception as error:
        print(f"[Flint Sketch Web] Warning: could not parse metadata manifest {meta_path}: {error}")
    return default_meta


def _has_custom_glsl_es300(meta: dict) -> bool:
    """Returns True when metadata carries at least one non-empty GLSL ES 3.00 snippet."""
    direct = meta.get("custom_shader_glsl")
    if isinstance(direct, str) and direct.strip():
        return True
    shaders = meta.get("custom_shaders")
    if isinstance(shaders, list):
        for entry in shaders:
            if isinstance(entry, dict):
                code = entry.get("glsl_es300") or entry.get("glsl") or ""
                if isinstance(code, str) and code.strip():
                    return True
    elif isinstance(shaders, dict):
        for entry in shaders.values():
            if isinstance(entry, str) and entry.strip():
                return True
            if isinstance(entry, dict):
                code = entry.get("glsl_es300") or entry.get("glsl") or ""
                if isinstance(code, str) and code.strip():
                    return True
    return False


def _is_custom_shader_downgrade(item) -> bool:
    if isinstance(item, str):
        return item.strip().upper() == "DOWNGRADE_CUSTOM_SHADER" or item.strip().lower() == "custom-shader"
    if isinstance(item, dict):
        code = str(item.get("code", "")).strip().upper()
        feat = str(item.get("feature", "")).strip().lower()
        return code == "DOWNGRADE_CUSTOM_SHADER" or feat in ("custom-shader", "custom_shader", "downgrade_custom_shader")
    return False


def _has_custom_wgsl(meta: dict) -> bool:
    """Returns True when metadata carries at least one non-empty WGSL snippet (from `emit_wgsl()`)."""
    direct = meta.get("custom_shader_wgsl")
    if isinstance(direct, str) and direct.strip():
        return True
    shaders = meta.get("custom_shaders")
    if isinstance(shaders, list):
        for entry in shaders:
            if isinstance(entry, dict):
                code = entry.get("wgsl") or ""
                if isinstance(code, str) and code.strip():
                    return True
    elif isinstance(shaders, dict):
        for entry in shaders.values():
            if isinstance(entry, dict):
                code = entry.get("wgsl") or ""
                if isinstance(code, str) and code.strip():
                    return True
    return False


def resolve_custom_shaders(
    meta: dict,
    custom_shader_path: Path | None = None,
    custom_wgsl_path: Path | None = None,
) -> dict:
    """Injects optional GLSL ES 3.00 and WGSL custom shaders and updates native parity flags."""
    updated = dict(meta)
    if custom_shader_path is not None:
        glsl_src = custom_shader_path.read_text(encoding="utf-8").strip()
        if glsl_src:
            shaders = list(updated.get("custom_shaders") or [])
            shaders.append({"id": 0, "name": custom_shader_path.stem, "glsl_es300": glsl_src})
            updated["custom_shaders"] = shaders
            if not updated.get("custom_shader_glsl"):
                updated["custom_shader_glsl"] = glsl_src
    if custom_wgsl_path is not None:
        wgsl_src = custom_wgsl_path.read_text(encoding="utf-8").strip()
        if wgsl_src:
            shaders = list(updated.get("custom_shaders") or [])
            if shaders and isinstance(shaders[-1], dict) and not shaders[-1].get("wgsl"):
                shaders[-1] = dict(shaders[-1], wgsl=wgsl_src)
            else:
                shaders.append({"id": len(shaders), "name": custom_wgsl_path.stem, "wgsl": wgsl_src})
            updated["custom_shaders"] = shaders
            if not updated.get("custom_shader_wgsl"):
                updated["custom_shader_wgsl"] = wgsl_src
    if _has_custom_glsl_es300(updated):
        downgrades = updated.get("downgrades") or []
        updated["downgrades"] = [item for item in downgrades if not _is_custom_shader_downgrade(item)]
        updated["custom_shader_native_webgl2"] = True
    if _has_custom_wgsl(updated):
        updated["custom_shader_native_webgpu"] = True
    return updated


def build_opengraph_tags(
    title: str,
    description: str = "",
    og_image: str = "",
    og_url: str = "",
) -> str:
    """Builds escaped OpenGraph and Twitter Card meta tags for social preview cards."""
    safe_title = html.escape(title, quote=True)
    desc_text = description.strip() or f"{title} — Interactive 3D WebGL2 + WASM experience built with Flint Engine v5."
    safe_desc = html.escape(desc_text, quote=True)
    lines = [
        '    <meta property="og:type" content="website" />',
        f'    <meta property="og:title" content="{safe_title}" />',
        f'    <meta property="og:description" content="{safe_desc}" />',
    ]
    if og_url.strip():
        lines.append(f'    <meta property="og:url" content="{html.escape(og_url.strip(), quote=True)}" />')
    if og_image.strip():
        safe_img = html.escape(og_image.strip(), quote=True)
        lines.append(f'    <meta property="og:image" content="{safe_img}" />')
        lines.append('    <meta name="twitter:card" content="summary_large_image" />')
        lines.append(f'    <meta name="twitter:image" content="{safe_img}" />')
    else:
        lines.append('    <meta name="twitter:card" content="summary" />')
    lines.append(f'    <meta name="twitter:title" content="{safe_title}" />')
    lines.append(f'    <meta name="twitter:description" content="{safe_desc}" />')
    return "\n".join(lines)


def _prepare_og_image(og_image_arg: str | None, destination: Path) -> str:
    """Resolves `--og-image` URL or copies a local image alongside `destination`."""
    if not og_image_arg:
        return ""
    raw = og_image_arg.strip()
    if not raw:
        return ""
    if raw.startswith(("http://", "https://", "data:")):
        return raw
    candidate = Path(raw)
    if candidate.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        target_name = candidate.name
        target_path = destination.parent / target_name
        if candidate.resolve() != target_path.resolve():
            shutil.copy2(candidate, target_path)
        return target_name
    return raw


def _wasm_asset(content: bytes, destination: Path) -> str:
    digest = hashlib.sha256(content).hexdigest()
    target = destination.parent / "wasm" / (digest + ".wasm")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
            out.write(content)
        os.chmod(out.name, 0o644)
        os.replace(out.name, target)
    return "wasm/" + target.name


def _print_downgrade_manifest(meta: dict) -> None:
    downgrades = meta.get("downgrades") or []
    tweaks = (meta.get("tweaks") or {}).get("controls") or []
    handedness = meta.get("handedness", "right")
    custom_note = ", custom_glsl_es300=native" if meta.get("custom_shader_native_webgl2") else ""
    if not downgrades:
        print(
            f"[Flint Sketch Web] Feature manifest: handedness={handedness}, "
            f"tweaks={len(tweaks)}{custom_note}, downgrades=0 (full WebGL2 parity)."
        )
        return
    print(
        f"[Flint Sketch Web] Feature manifest: handedness={handedness}, "
        f"tweaks={len(tweaks)}{custom_note}, downgrades={len(downgrades)}:"
    )
    for item in downgrades:
        if isinstance(item, dict):
            feat = item.get("feature", "unknown")
            tier = item.get("tier", "fallback")
            reason = item.get("reason", "")
            print(f"  - {feat} ({tier}): {reason}")


def _resolve_unified_mojo(explicit_mojo: str | None = None) -> str:
    if explicit_mojo:
        return str(explicit_mojo)
    import flint_cli

    mojo_bin, _env = flint_cli._resolve_mojo_env()
    return str(mojo_bin)


def export_web_bundle(
    source: Path,
    destination: Path,
    entry: Path,
    runtime: Path | None = None,
    *,
    ui: Path | None = None,
    hosted: bool = False,
    wasm_assets: bool = False,
    simd_world_wasm: Path | None = None,
    simd_pcg_wasm: Path | None = None,
    og_image: str = "",
    og_description: str = "",
    og_url: str = "",
    embed_origins: str = "*",
    custom_shader: Path | None = None,
    custom_wgsl: Path | None = None,
    audio_wasm: Path | None = None,
    world_wasm: Path | None = None,
    pcg_wasm: Path | None = None,
    unified_world_pcg: bool = False,
    world_source: Path | None = None,
    pcg_source: Path | None = None,
    mojo: str | None = None,
    worker: bool = False,
    simd128: bool = False,
    room: str = "",
    relay: str = "",
    write_manifest: bool = False,
) -> Path:
    """Export helper wrapping `sketch_web.main()` with `unified_world_pcg: bool = False` (#033)."""
    argv: list[str] = [str(source), str(destination), str(entry)]
    if runtime is not None:
        argv.append(str(runtime))
    if ui is not None:
        argv.extend(["--ui", str(ui)])
    if hosted:
        argv.append("--hosted")
    if wasm_assets:
        argv.append("--wasm-assets")
    if simd_world_wasm is not None:
        argv.extend(["--simd-world-wasm", str(simd_world_wasm)])
    if simd_pcg_wasm is not None:
        argv.extend(["--simd-pcg-wasm", str(simd_pcg_wasm)])
    if og_image:
        argv.extend(["--og-image", og_image])
    if og_description:
        argv.extend(["--og-description", og_description])
    if og_url:
        argv.extend(["--og-url", og_url])
    if embed_origins and embed_origins != "*":
        argv.extend(["--embed-origins", embed_origins])
    if custom_shader is not None:
        argv.extend(["--custom-shader", str(custom_shader)])
    if custom_wgsl is not None:
        argv.extend(["--custom-wgsl", str(custom_wgsl)])
    if audio_wasm is not None:
        argv.extend(["--audio-wasm", str(audio_wasm)])
    if world_wasm is not None:
        argv.extend(["--world-wasm", str(world_wasm)])
    if pcg_wasm is not None:
        argv.extend(["--pcg-wasm", str(pcg_wasm)])
    if unified_world_pcg:
        argv.append("--unified-world-pcg")
    if world_source is not None:
        argv.extend(["--world-source", str(world_source)])
    if pcg_source is not None:
        argv.extend(["--pcg-source", str(pcg_source)])
    if mojo:
        argv.extend(["--mojo", str(mojo)])
    if worker:
        argv.append("--worker")
    if simd128:
        argv.append("--simd128")
    if room:
        argv.extend(["--room", room])
    if relay:
        argv.extend(["--relay", relay])
    if write_manifest:
        argv.append("--write-manifest")
    main(argv)
    return Path(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "destination", "entry"):
        parser.add_argument(key, type=Path)
    parser.add_argument("runtime", type=Path, nargs="?")
    parser.add_argument("--ui", type=Path)
    parser.add_argument("--hosted", action="store_true")
    parser.add_argument("--wasm-assets", action="store_true", help="Serve content-addressed Wasm modules instead of embedding them.")
    parser.add_argument("--simd-world-wasm", type=Path, help="Optional hosted SIMD variant of --world-wasm.")
    parser.add_argument("--simd-pcg-wasm", type=Path, help="Optional hosted SIMD variant of --pcg-wasm.")
    parser.add_argument("--og-image", default="", help="OpenGraph/Twitter preview image path or URL.")
    parser.add_argument("--og-description", default="", help="OpenGraph/Twitter card description.")
    parser.add_argument("--og-url", default="", help="Canonical OpenGraph URL.")
    parser.add_argument("--embed-origins", default="*", help="Comma-separated allowed parent origins for <flint-stage> RPC.")
    parser.add_argument("--custom-shader", type=Path, default=None, help="Optional GLSL ES 3.00 custom surface shader snippet file.")
    parser.add_argument("--custom-wgsl", type=Path, default=None, help="Optional WGSL custom surface shader snippet file (from emit_wgsl()).")
    parser.add_argument("--audio-wasm", type=Path, default=None, help="Optional compiled wasm32 AudioWorklet .wasm module to embed.")
    parser.add_argument("--world-wasm", type=Path, default=None, help="Optional compiled wasm32 6-DOF WorldRuntime .wasm module to embed.")
    parser.add_argument("--pcg-wasm", type=Path, default=None, help="Optional compiled wasm32 Procedural World PCG .wasm module to embed.")
    parser.add_argument(
        "--unified-world-pcg",
        action="store_true",
        help="Compile and bundle unified shared-memory world_runtime.wasm + pcg_runtime.wasm via sketch_wasm.compile_unified_world_pcg().",
    )
    parser.add_argument("--world-source", type=Path, default=None, help="Optional world_runtime.mojo override for --unified-world-pcg.")
    parser.add_argument("--pcg-source", type=Path, default=None, help="Optional pcg_runtime.mojo override for --unified-world-pcg.")
    parser.add_argument("--mojo", default=None, help="Optional Mojo compiler path for --unified-world-pcg.")
    parser.add_argument("--worker", action="store_true", help="Enable unified Web Worker bootstrap manifest for embedded WASM modules.")
    parser.add_argument("--simd128", action="store_true", help="Record +simd128 feature capability in the embedded WASM manifest.")
    parser.add_argument("--room", default="", help="Optional 6-char multiplayer room code for <flint-stage room=...>.")
    parser.add_argument("--relay", default="", help="Optional WebSocket relay URL for crossplay rooms.")
    parser.add_argument("--write-manifest", action="store_true", help="Write sidecar <stem>.publish.json metadata.")
    args = parser.parse_args(argv)
    source, destination, entry = args.source, args.destination, args.entry
    name = entry.parent.name if entry.stem == "main" else entry.stem
    raw_title = name.replace("_", " ").replace("-", " ").title()
    title = html.escape(raw_title)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    take = source.read_bytes()
    meta = resolve_custom_shaders(_load_meta(source), args.custom_shader, args.custom_wgsl)
    preview_dir = os.environ.get("FLINT_GALLERY_PREVIEW_DIR")
    if preview_dir:
        from scene_stream.take import export_take
        export_take(take, meta, Path(preview_dir) / (destination.name + ".scene"))
    assets = []
    wasm = args.runtime.read_bytes() if args.runtime else b""
    # A guest can synchronously clone original texels on its first frame.
    # Preserve original resolution for that ABI even in a hosted package.
    if args.hosted and b"flint_clone_albedo_texture" not in wasm:
        from sketch_hosted import MOBILE_DEFAULT_TEXTURE_CAP, has_wasm_imports, split_assets
        # Clip skinning, morph weights and pointer hits depend on authored vertex
        # and triangle IDs. These guests can still refine their textures.
        try:
            mobile_cap = int(os.environ.get("FLINT_MOBILE_TEXTURE_CAP", MOBILE_DEFAULT_TEXTURE_CAP))
        except ValueError:
            parser.error("FLINT_MOBILE_TEXTURE_CAP must be a nonnegative integer")
        if mobile_cap < 0:
            parser.error("FLINT_MOBILE_TEXTURE_CAP must be a nonnegative integer")
        take, assets = split_assets(
            take, destination, not has_wasm_imports(wasm), mobile_cap=mobile_cap,
            planar_textures=os.environ.get("FLINT_PLANAR_TEXTURES") == "1",
        )
    og_image_resolved = _prepare_og_image(args.og_image or meta.get("og_image", ""), destination)
    og_desc = args.og_description or str(meta.get("og_description", ""))
    og_url = args.og_url or str(meta.get("og_url", ""))
    og_tags = build_opengraph_tags(raw_title, og_desc, og_image_resolved, og_url)
    embed_origins = html.escape((args.embed_origins or "*").strip() or "*", quote=True)

    page = template.replace("@FLINT_SCENE@", base64.b64encode(zlib.compress(take)).decode("ascii"))
    page = page.replace("@FLINT_STREAMED_ASSETS@", json.dumps(assets, separators=(",", ":")))
    page = page.replace("@FLINT_TWEAKS@", _safe_script_json(meta.get("tweaks") or {"version": 1, "controls": []}))
    page = page.replace("@FLINT_TITLE@", title)
    page = page.replace("@FLINT_OG_META@", og_tags)
    page = page.replace("@FLINT_EMBED_ORIGINS@", embed_origins)
    if b"flint_crossfade_clip" in wasm:
        clips_path = Path(str(source) + ".clips")
        if clips_path.is_file():
            clips = clips_path.read_bytes()
            encoded = base64.b64encode(zlib.compress(clips)).decode("ascii")
            player = wrap_scoped_runtime(Path(__file__).with_name("sketch_clips.js").read_text(), include_compat=False)
            page = page.replace(
                "<!-- FLINT_WASM_RUNTIME -->",
                f'<script id="flint-clips" type="application/octet-stream">{encoded}</script>\n'
                f"<script>{player}</script>\n<!-- FLINT_WASM_RUNTIME -->",
            )
        else:
            print(
                f"[Flint Sketch Web] Warning: runtime references flint_crossfade_clip but "
                f"sidecar {clips_path} was not found; skipping embedded clip bundle."
            )
    if (args.simd_world_wasm or args.simd_pcg_wasm) and not args.wasm_assets:
        parser.error("SIMD alternatives require --wasm-assets")
    simd_features = {}
    alternatives = {"world": args.simd_world_wasm, "pcg": args.simd_pcg_wasm}
    unified_tmp = None
    try:
        world_wasm_path = args.world_wasm
        pcg_wasm_path = args.pcg_wasm
        use_worker = bool(args.worker)
        if args.unified_world_pcg:
            from sketch_wasm import compile_unified_world_pcg

            root_dir = Path(__file__).resolve().parent.parent
            w_src = args.world_source or (root_dir / "src" / "flint" / "wasm" / "world_runtime.mojo")
            p_src = args.pcg_source or (root_dir / "src" / "flint" / "wasm" / "pcg_runtime.mojo")
            mojo_bin = _resolve_unified_mojo(args.mojo)
            unified_tmp = tempfile.TemporaryDirectory(prefix="flint-sketch-web-unified-")
            uni_root = Path(unified_tmp.name)
            # With --wasm-assets, build scalar baseline (plus optional SIMD128 alternative if --simd128).
            # With inline embedding, honor --simd128 directly on the single embedded unified pair.
            primary = compile_unified_world_pcg(
                mojo_bin,
                w_src,
                p_src,
                uni_root / "primary",
                simd128=bool(args.simd128 and not args.wasm_assets),
            )
            world_wasm_path = primary["world_wasm"]
            pcg_wasm_path = primary["pcg_wasm"]
            use_worker = True
            if args.wasm_assets and args.simd128 and not alternatives["world"] and not alternatives["pcg"]:
                simd_pair = compile_unified_world_pcg(
                    mojo_bin,
                    w_src,
                    p_src,
                    uni_root / "simd",
                    simd128=True,
                )
                alternatives["world"] = simd_pair["world_wasm"]
                alternatives["pcg"] = simd_pair["pcg_wasm"]

        if args.wasm_assets:
            loader = Path(__file__).with_name("sketch_wasm_loader.js").read_text()
            page = page.replace("<!-- FLINT_WASM_RUNTIME -->", f"<script>{loader}</script>\n<!-- FLINT_WASM_RUNTIME -->")

        def wasm_tag(name, path):
            tag = "flint-wasm" if name == "sketch" else f"flint-{name}-wasm"
            data = path.read_bytes()
            if not args.wasm_assets:
                payload = base64.b64encode(data).decode("ascii")
                return f'<script id="{tag}" type="application/octet-stream">{payload}</script>'
            from sketch_wasm_abi import inspect
            attributes = f'data-url="{_wasm_asset(data, destination)}"'
            alternative = alternatives.get(name)
            if alternative:
                accelerated = alternative.read_bytes()
                a, b = inspect(data)[0], inspect(accelerated)[0]
                if ("+simd128" in a["features"] or "+simd128" not in b["features"] or
                    any(a.get(k) != b.get(k) for k in ("exports", "memories", "layout"))):
                    parser.error(f"Incompatible scalar and SIMD {name} modules")
                simd_features[name] = b["features"]
                attributes += f' data-simd="{_wasm_asset(accelerated, destination)}"'
            return f'<script id="{tag}" type="application/octet-stream" {attributes}></script>'

        audio_wasm_path = args.audio_wasm
        if audio_wasm_path is None:
            env_audio = os.environ.get("FLINT_AUDIO_WASM", "").strip()
            if env_audio:
                audio_wasm_path = Path(env_audio)
        if audio_wasm_path and audio_wasm_path.is_file():
            page = page.replace(
                "<!-- FLINT_WASM_RUNTIME -->",
                f'{wasm_tag("audio", audio_wasm_path)}\n<!-- FLINT_WASM_RUNTIME -->',
            )
        if world_wasm_path is None:
            env_world = os.environ.get("FLINT_WORLD_WASM", "").strip()
            if env_world:
                world_wasm_path = Path(env_world)
        has_world_wasm = bool(world_wasm_path and world_wasm_path.is_file())
        if has_world_wasm:
            page = page.replace(
                "<!-- FLINT_WASM_RUNTIME -->",
                f'{wasm_tag("world", world_wasm_path)}\n<!-- FLINT_WASM_RUNTIME -->',
            )
        if pcg_wasm_path is None:
            env_pcg = os.environ.get("FLINT_PCG_WASM", "").strip()
            if env_pcg:
                pcg_wasm_path = Path(env_pcg)
        has_pcg_wasm = bool(pcg_wasm_path and pcg_wasm_path.is_file())
        if has_pcg_wasm:
            # `sketch_webgpu_compute.js` is already bundled once in CORE_RUNTIME_FILES;
            # do not inject a duplicate <script> tag here.
            page = page.replace(
                "<!-- FLINT_WASM_RUNTIME -->",
                f'{wasm_tag("pcg", pcg_wasm_path)}\n'
                f"<!-- FLINT_WASM_RUNTIME -->",
            )
        if (alternatives.get("world") and not has_world_wasm) or (alternatives.get("pcg") and not has_pcg_wasm):
            parser.error("Each SIMD alternative requires its scalar module")
        if use_worker or args.simd128 or has_pcg_wasm or has_world_wasm or args.runtime:
            from sketch_wasm import linked_worker_manifest, generate_worker_bootstrap_js

            wasm_modules = {}
            if args.runtime:
                wasm_modules["sketch"] = "flint-wasm"
            if has_world_wasm:
                wasm_modules["world"] = "flint-world-wasm"
            if has_pcg_wasm:
                wasm_modules["pcg"] = "flint-pcg-wasm"
            if audio_wasm_path and audio_wasm_path.is_file():
                wasm_modules["audio"] = "flint-audio-wasm"
            paths = {"sketch": args.runtime, "world": world_wasm_path, "pcg": pcg_wasm_path, "audio": audio_wasm_path}
            manifest = linked_worker_manifest(wasm_modules, {k: paths[k] for k in wasm_modules}, worker=use_worker)
            if args.unified_world_pcg:
                manifest["shared_linear_memory"] = True
                manifest["arena_allocator"] = True
                manifest["unified_world_pcg"] = True
            if simd_features:
                manifest["simdFeatures"] = simd_features
            meta["wasm_worker"] = use_worker
            meta["wasm_world"] = bool(has_world_wasm)
            meta["wasm_pcg"] = bool(has_pcg_wasm)
            meta["wasm_unified_world_pcg"] = bool(args.unified_world_pcg)
            meta["pcg_live_instances"] = bool(has_pcg_wasm)
            meta["pcg_live_remix"] = bool(has_pcg_wasm)
            manifest_script = (
                f'<script id="flint-wasm-manifest" type="application/json">{_safe_script_json(manifest)}</script>\n'
                f"<script>{generate_worker_bootstrap_js(manifest)}</script>\n"
            )
            page = page.replace(
                "<!-- FLINT_WASM_RUNTIME -->",
                f"{manifest_script}<!-- FLINT_WASM_RUNTIME -->",
            )
        if args.runtime or has_world_wasm or has_pcg_wasm:
            adapter = wrap_scoped_runtime(
                "\n".join(
                    Path(__file__).with_name(script_name).read_text()
                    for script_name in ("sketch_runtime.js",)
                ),
                include_compat=False,
            )
            if args.runtime:
                page = page.replace(
                    "<!-- FLINT_WASM_RUNTIME -->",
                    f'{wasm_tag("sketch", args.runtime)}\n'
                    f"<script>{adapter}</script>",
                )
            else:
                page = page.replace(
                    "<!-- FLINT_WASM_RUNTIME -->",
                    f"<script>{adapter}</script>",
                )
    finally:
        if unified_tmp is not None:
            unified_tmp.cleanup()
    page = page.replace("@FLINT_META@", _safe_script_json(meta))
    ui = args.ui or entry.with_suffix(".web.html")
    fragment = ui.read_text() if args.ui or ui.is_file() else ""
    ui_root = ui.parent.resolve()

    def embed_audio(match):
        samples = json.loads(match.group(2))
        if not isinstance(samples, dict):
            raise ValueError("flint-audio-bank must be a JSON object")
        bank = {}
        for key, path in samples.items():
            if not isinstance(path, str) or not path:
                raise ValueError(f"Invalid audio bank path for {key!r}")
            rel = Path(path)
            resolved = (ui_root / rel).resolve()
            if rel.is_absolute() or not resolved.is_relative_to(ui_root):
                raise ValueError(f"Audio bank path escapes UI directory: {path!r}")
            bank[key] = base64.b64encode(resolved.read_bytes()).decode("ascii")
        return match.group(1) + json.dumps(bank, separators=(",", ":")) + "</script>"

    fragment = re.sub(
        r'(<script type="application/json" id="flint-audio-bank">)(.*?)</script>',
        embed_audio,
        fragment,
        flags=re.DOTALL,
    )
    groups_raw = "\n".join((Path(__file__).parent / script_name).read_text() for script_name in CORE_RUNTIME_FILES)
    if "createFlintSpatialAudio(" in fragment:
        groups_raw += "\n" + Path(__file__).with_name("sketch_spatial_audio.js").read_text()
    groups = wrap_scoped_runtime(groups_raw, include_compat=True)
    page = page.replace("<!-- FLINT_PRESENTATION -->", f"<script>{groups}</script>\n{fragment}", 1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as out:
            temp = Path(out.name)
            out.write(page)
        temp.chmod(0o644)
        os.replace(temp, destination)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    _print_downgrade_manifest(meta)
    if args.write_manifest:
        from sketch_hosted import build_embed_snippet, write_hosted_manifest
        if args.hosted:
            viewer_src = Path(__file__).with_name("flint-viewer.mjs")
            viewer_dst = destination.parent / "flint-viewer.mjs"
            if viewer_src.is_file() and (not viewer_dst.exists() or viewer_src.resolve() != viewer_dst.resolve()):
                shutil.copy2(viewer_src, viewer_dst)
        snippet = build_embed_snippet(
            destination.name,
            poster=og_image_resolved or None,
            title=raw_title,
            room=args.room or None,
            relay=args.relay or None,
        )
        write_hosted_manifest(
            destination,
            assets=assets,
            meta=meta,
            title=raw_title,
            og_image=og_image_resolved or None,
            embed_snippet=snippet,
        )
    print(f"[Flint Sketch] Browser preview written to {destination}")


if __name__ == "__main__":
    main()
