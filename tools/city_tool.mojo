"""Flint v5 Pure-Mojo GIS/PLATEAU City World, Twilight Skyline, Spline Flyover & Sunset Clouds CLI (`tools/city_tool.mojo`).

Subcommands:
  import-gis <file.geojson|file.gml|file.b3dm> [--glb FILE] [--metadata-out FILE]
                                                                Ingest GeoJSON, CityGML, or 3D Tiles .b3dm into Flint ENU meters & optional .glb
  inspect-metadata <file.b3dm|file.i3dm|file.pnts|file.cmpt> [--out FILE.json]
                                                                Inspect OGC 3D Tiles `_BATCHID` & `EXT_structural_metadata` JSON (full multi-child `.cmpt`)
  inspect-subtree <file.subtree> [--scheme quadtree|octree] [--levels N] [--template URI] [--out FILE.json]
                                                                Inspect OGC 3D Tiles 1.1 `implicitTiling` `.subtree` availability & expanded URIs
  build-demo [--buildings 2559] [--glb FILE]                    Generate real-scale Yokohama bay skyline (default 2,559 buildings) & optional .glb
  flyover [--buildings 256] [--width 256] [--height 144]        Render 4-beat banked drone spline flyover with sunset clouds, bay water & motion blur
          [--frames 16] [--fps 24] [--gif FILE] [--y4m FILE] [--png FILE]
  facade-atlas [--size 256] [--albedo-png FILE] [--emissive-png FILE]
  export-clouds-glsl [--out FILE]                               Export Vulkan GLSL sunset cumulus cloud sky shader
  web-export [--buildings 2559] [--gis FILE] [--b3dm-meta FILE] [--out FILE]
                                                                Export self-contained 60 FPS WebGL2 twilight flyover HTML
"""
from std.collections import List
from std.ffi import external_call
from std.math import isfinite, max, min
from std.sys import argv

from flint.assets.city_gis import (
    CityDataset,
    SUBTREE_SCHEME_OCTREE,
    SUBTREE_SCHEME_QUADTREE,
    TileBatchMetadata,
    build_yokohama_bay_demo_city,
    parse_3dtiles_subtree,
    parse_b3dm_with_metadata,
    parse_b3dm_with_metadata_origin,
    parse_citygml_buildings,
    parse_citygml_lod2_surfaces,
    parse_cmpt_payload,
    parse_geojson_buildings,
    parse_i3dm_payload,
    parse_pnts_payload,
)
from flint.assets.glb_writer import encode_native_glb
from flint.assets.json_write import json_quote
from flint.assets.model import NativeModel
from flint.camera.spline_sequencer import build_waterfront_flyover_path
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_file_durable
from flint.procedural.urban_twilight import (
    TwilightFacadeConfig,
    build_ferris_wheel_mesh,
    export_twilight_facade_pngs,
    extrude_city_buildings_mesh,
)
from flint.render.city_web_export import (
    export_3dtiles_cmpt_metadata_json,
    export_3dtiles_metadata_json,
    export_plateau_twilight_web_html,
    export_twilight_city_web_html,
)
from flint.render.sunset_clouds import (
    export_sunset_clouds_glsl,
    render_twilight_city_flyover,
)


def _fail(msg: String):
    print('{"ok":false,"error":' + json_quote(msg) + "}")
    external_call["exit", NoneType](Int32(1))


def _validate_flags(args: List[String], start_idx: Int, allowed_flags: List[String]):
    var i = start_idx
    while i < len(args):
        var tok = args[i]
        var ok = False
        for fi in range(len(allowed_flags)):
            if tok == allowed_flags[fi]:
                ok = True
                break
        if not ok:
            _fail("unknown argument: " + tok)
            return
        if i + 1 >= len(args):
            _fail("missing value for " + tok)
            return
        i += 2


def _parse_int_opt(args: List[String], start_idx: Int, flag: String, default_val: Int) -> Int:
    var out = default_val
    var i = start_idx
    while i + 1 < len(args):
        if args[i] == flag:
            try:
                out = Int(args[i + 1])
            except:
                _fail("invalid integer value for " + flag + ": " + args[i + 1])
        i += 2
    return out


def _parse_str_opt(args: List[String], start_idx: Int, flag: String, default_val: String) -> String:
    var out = default_val
    var i = start_idx
    while i + 1 < len(args):
        if args[i] == flag:
            out = args[i + 1]
        i += 2
    return out


def _parse_strict_f64_opt(args: List[String], start_idx: Int, flag: String, default_val: Float64) -> Tuple[Bool, Float64]:
    var found = False
    var out = default_val
    var i = start_idx
    while i < len(args):
        if args[i] == flag:
            if i + 1 >= len(args):
                _fail("missing value for " + flag)
            try:
                var v = Float64(args[i + 1])
                if not isfinite(v):
                    _fail("non-finite value for " + flag + ": " + args[i + 1])
                found = True
                out = v
            except:
                _fail("invalid numeric value for " + flag + ": " + args[i + 1])
        i += 2
    return (found, out)


def _write_bytes_out(path: String, mut data: List[UInt8]) -> Bool:
    var pdir = parent_directory(path)
    if pdir.byte_length() > 0:
        _ = make_dirs(pdir)
    return write_file_durable(path, data)


def _cmd_import_gis(args: List[String]):
    if len(args) < 3:
        _fail("usage: city import-gis <file.geojson|file.gml|file.b3dm> [--glb FILE]")
    var path = args[2]
    if path.startswith("--"):
        _fail("missing GIS file path before flag: " + path)
    if path.lower().endswith(".b3dm"):
        _validate_flags(args, 3, ["--glb", "--metadata-out", "--origin-lat", "--origin-lon", "--origin-alt"])
    else:
        _validate_flags(args, 3, ["--glb"])
    var glb_out = _parse_str_opt(args, 3, "--glb", "")
    var meta_out = _parse_str_opt(args, 3, "--metadata-out", "")
    var data = read_bytes(path)
    if len(data) == 0:
        _fail("failed to read GIS file: " + path)

    if path.lower().endswith(".b3dm"):
        var lat_opt = _parse_strict_f64_opt(args, 3, "--origin-lat", 0.0)
        var lon_opt = _parse_strict_f64_opt(args, 3, "--origin-lon", 0.0)
        var alt_opt = _parse_strict_f64_opt(args, 3, "--origin-alt", 0.0)
        if lat_opt[0] != lon_opt[0]:
            _fail("both --origin-lat and --origin-lon are required")
        if alt_opt[0] and not lat_opt[0]:
            _fail("--origin-alt requires --origin-lat and --origin-lon")
        var has_origin = lat_opt[0] and lon_opt[0]
        var b3 = (
            parse_b3dm_with_metadata_origin(
                data,
                True,
                lat_opt[1],
                lon_opt[1],
                alt_opt[1],
                path,
            )
            if has_origin
            else parse_b3dm_with_metadata(data, path)
        )
        if not b3[0]:
            _fail("invalid .b3dm tile payload: " + path)
        var nv_b = 0
        var nt_b = 0
        for mi in range(len(b3[1].meshes)):
            nv_b += len(b3[1].meshes[mi].positions) // 3
            nt_b += len(b3[1].meshes[mi].indices) // 3
        var wrote_b = False
        if glb_out.byte_length() > 0:
            var glb_b = encode_native_glb(b3[1])
            wrote_b = _write_bytes_out(glb_out, glb_b)
            if not wrote_b:
                _fail("failed to write .glb output: " + glb_out)
        var wrote_meta = False
        if meta_out.byte_length() > 0:
            var mjson = export_3dtiles_metadata_json(b3[2])
            var mb = mjson.as_bytes()
            var mbuf = List[UInt8](capacity=len(mb))
            for i in range(len(mb)):
                mbuf.append(mb[i])
            wrote_meta = _write_bytes_out(meta_out, mbuf)
            if not wrote_meta:
                _fail("failed to write metadata JSON output: " + meta_out)
        print(
            '{"ok":true,"format":"b3dm","file":' + json_quote(path)
            + ',"meshes":' + String(len(b3[1].meshes))
            + ',"vertices":' + String(nv_b)
            + ',"triangles":' + String(nt_b)
            + ',"metadata_features":' + String(b3[2].feature_count)
            + ',"vertex_batch_ids":' + String(len(b3[2].vertex_batch_ids))
            + ',"wrote_glb":' + ("true" if wrote_b else "false")
            + ',"wrote_metadata":' + ("true" if wrote_meta else "false") + "}"
        )
        return

    var txt = String(unsafe_from_utf8=data)
    if path.endswith(".gml") or path.endswith(".xml") or path.endswith(".GML"):
        var lod2 = parse_citygml_lod2_surfaces(txt, 0.0, 0.0)
        if lod2[1] > 0:
            var nv2 = len(lod2[0].positions) // 3
            var nt2 = len(lod2[0].indices) // 3
            var w2 = False
            if glb_out.byte_length() > 0:
                var mdl2 = NativeModel()
                mdl2.meshes.append(lod2[0].copy())
                var glb2 = encode_native_glb(mdl2)
                w2 = _write_bytes_out(glb_out, glb2)
                if not w2:
                    _fail("failed to write .glb output: " + glb_out)
            print(
                '{"ok":true,"format":"citygml_lod2","file":' + json_quote(path)
                + ',"surfaces":' + String(lod2[1])
                + ',"vertices":' + String(nv2)
                + ',"triangles":' + String(nt2)
                + ',"wrote_glb":' + ("true" if w2 else "false") + "}"
            )
            return

    var ds: CityDataset
    if path.endswith(".gml") or path.endswith(".xml") or path.endswith(".GML"):
        ds = parse_citygml_buildings(txt, 0.0, 0.0, path)
    else:
        ds = parse_geojson_buildings(txt, 0.0, 0.0, path)
    if len(ds.buildings) == 0:
        _fail("no buildings parsed from GIS file: " + path)

    var built = extrude_city_buildings_mesh(ds, len(ds.buildings))
    var nv = len(built[0].positions) // 3
    var nt = len(built[0].indices) // 3
    var wrote_glb = False
    if glb_out.byte_length() > 0:
        var mdl = NativeModel()
        mdl.meshes.append(built[0].copy())
        var glb = encode_native_glb(mdl)
        wrote_glb = _write_bytes_out(glb_out, glb)
        if not wrote_glb:
            _fail("failed to write .glb output: " + glb_out)

    print(
        '{"ok":true,"file":' + json_quote(path)
        + ',"buildings":' + String(len(ds.buildings))
        + ',"beacons":' + String(len(built[1]))
        + ',"vertices":' + String(nv)
        + ',"triangles":' + String(nt)
        + ',"origin_lat":' + String(ds.origin_lat)
        + ',"origin_lon":' + String(ds.origin_lon)
        + ',"wrote_glb":' + ("true" if wrote_glb else "false") + "}"
    )


def _cmd_build_demo(args: List[String]):
    _validate_flags(args, 2, ["--buildings", "--glb"])
    var count = max(8, min(5000, _parse_int_opt(args, 2, "--buildings", 2559)))
    var glb_out = _parse_str_opt(args, 2, "--glb", "")
    var ds = build_yokohama_bay_demo_city(count)
    var built = extrude_city_buildings_mesh(ds, count)
    var wheel = build_ferris_wheel_mesh()
    var nv = len(built[0].positions) // 3 + len(wheel.positions) // 3
    var nt = len(built[0].indices) // 3 + len(wheel.indices) // 3
    var wrote_glb = False
    if glb_out.byte_length() > 0:
        var mdl = NativeModel()
        mdl.meshes.append(built[0].copy())
        mdl.meshes.append(wheel^)
        var glb = encode_native_glb(mdl)
        wrote_glb = _write_bytes_out(glb_out, glb)
        if not wrote_glb:
            _fail("failed to write .glb output: " + glb_out)

    print(
        '{"ok":true,"city":' + json_quote(ds.name)
        + ',"buildings":' + String(len(ds.buildings))
        + ',"aviation_beacons":' + String(len(built[1]))
        + ',"vertices":' + String(nv)
        + ',"triangles":' + String(nt)
        + ',"wrote_glb":' + ("true" if wrote_glb else "false") + "}"
    )


def _cmd_flyover(args: List[String]):
    _validate_flags(args, 2, ["--buildings", "--width", "--height", "--frames", "--fps", "--gif", "--y4m", "--png"])
    var count = max(8, min(2559, _parse_int_opt(args, 2, "--buildings", 256)))
    var w = max(64, min(640, _parse_int_opt(args, 2, "--width", 224)))
    var h = max(48, min(360, _parse_int_opt(args, 2, "--height", 126)))
    var frames = max(2, min(120, _parse_int_opt(args, 2, "--frames", 12)))
    var fps = max(5, min(60, _parse_int_opt(args, 2, "--fps", 24)))
    var gif_out = _parse_str_opt(args, 2, "--gif", "")
    var y4m_out = _parse_str_opt(args, 2, "--y4m", "")
    var png_out = _parse_str_opt(args, 2, "--png", "")

    var ds = build_yokohama_bay_demo_city(count)
    var path = build_waterfront_flyover_path()
    var r = render_twilight_city_flyover(ds, path, w, h, frames, fps, gif_out, y4m_out, png_out)
    var ok = r[0]
    if gif_out.byte_length() > 0 and not r[2]:
        ok = False
    if y4m_out.byte_length() > 0 and not r[3]:
        ok = False
    if png_out.byte_length() > 0 and not r[4]:
        ok = False
    print(
        '{"ok":' + ("true" if ok else "false")
        + ',"buildings":' + String(len(ds.buildings))
        + ',"frames_rendered":' + String(r[1])
        + ',"duration_sec":' + String(Float64(path.duration_sec()))
        + ',"wrote_gif":' + ("true" if r[2] else "false")
        + ',"wrote_y4m":' + ("true" if r[3] else "false")
        + ',"wrote_png":' + ("true" if r[4] else "false") + "}"
    )
    if not ok:
        external_call["exit", NoneType](Int32(1))


def _cmd_facade_atlas(args: List[String]):
    _validate_flags(args, 2, ["--size", "--albedo-png", "--emissive-png"])
    var sz = max(32, min(512, _parse_int_opt(args, 2, "--size", 256)))
    var alb_out = _parse_str_opt(args, 2, "--albedo-png", "")
    var emi_out = _parse_str_opt(args, 2, "--emissive-png", "")
    var pngs = export_twilight_facade_pngs(sz, sz, TwilightFacadeConfig.default_cfg())
    var p_alb = pngs[0].copy()
    var p_emi = pngs[1].copy()
    var w_alb = _write_bytes_out(alb_out, p_alb) if alb_out.byte_length() > 0 else False
    var w_emi = _write_bytes_out(emi_out, p_emi) if emi_out.byte_length() > 0 else False
    if alb_out.byte_length() > 0 and not w_alb:
        _fail("failed to write albedo png: " + alb_out)
    if emi_out.byte_length() > 0 and not w_emi:
        _fail("failed to write emissive png: " + emi_out)
    print(
        '{"ok":true,"size":' + String(sz)
        + ',"albedo_png_bytes":' + String(len(p_alb))
        + ',"emissive_png_bytes":' + String(len(p_emi))
        + ',"wrote_albedo":' + ("true" if w_alb else "false")
        + ',"wrote_emissive":' + ("true" if w_emi else "false") + "}"
    )


def _cmd_export_clouds_glsl(args: List[String]):
    _validate_flags(args, 2, ["--out"])
    var out_path = _parse_str_opt(args, 2, "--out", "")
    var glsl = export_sunset_clouds_glsl()
    if out_path.byte_length() > 0:
        var b = glsl.as_bytes()
        var buf = List[UInt8](capacity=len(b))
        for i in range(len(b)):
            buf.append(b[i])
        var ok = _write_bytes_out(out_path, buf)
        print('{"ok":' + ("true" if ok else "false") + ',"bytes":' + String(glsl.byte_length()) + ',"out":' + json_quote(out_path) + "}")
        if not ok:
            external_call["exit", NoneType](Int32(1))
    else:
        print(glsl)


def _load_3dtiles_metadata_json(path: String) -> Tuple[Bool, String, String, Int]:
    """Parses `.b3dm`, `.i3dm`, `.pnts`, or `.cmpt` metadata into JSON via `export_3dtiles_metadata_json`."""
    var data = read_bytes(path)
    if len(data) == 0:
        return (False, "unknown", "", 0)
    var low = path.lower()
    if low.endswith(".b3dm"):
        var r = parse_b3dm_with_metadata(data, path)
        if not r[0]:
            return (False, "b3dm", "", 0)
        return (True, "b3dm", export_3dtiles_metadata_json(r[2]), r[2].feature_count)
    if low.endswith(".i3dm"):
        var r = parse_i3dm_payload(data, path)
        if not r[0]:
            return (False, "i3dm", "", 0)
        return (True, "i3dm", export_3dtiles_metadata_json(r[3]), r[3].feature_count)
    if low.endswith(".pnts"):
        var r = parse_pnts_payload(data, path)
        if not r[0]:
            return (False, "pnts", "", 0)
        return (True, "pnts", export_3dtiles_metadata_json(r[2]), r[2].feature_count)
    if low.endswith(".cmpt"):
        var r = parse_cmpt_payload(data, path)
        if not r[0]:
            return (False, "cmpt", "", 0)
        var total_f = 0
        for i in range(len(r[2])):
            total_f += r[2][i].feature_count
        return (True, "cmpt", export_3dtiles_cmpt_metadata_json(r[2]), total_f)
    return (False, "unknown", "", 0)


def _cmd_inspect_subtree(args: List[String]):
    if len(args) < 3 or args[2] == "--help" or args[2] == "-h":
        print(
            '{"ok":true,"usage":"city inspect-subtree <file.subtree> [--scheme quadtree|octree] [--levels N] [--template URI] [--out FILE.json]"}'
        )
        return
    var path = args[2]
    if path.startswith("--"):
        _fail("missing .subtree file path before flag: " + path)
    _validate_flags(args, 3, ["--scheme", "--levels", "--template", "--out"])
    var scheme_str = _parse_str_opt(args, 3, "--scheme", "quadtree").lower()
    var scheme = SUBTREE_SCHEME_OCTREE if scheme_str == "octree" else SUBTREE_SCHEME_QUADTREE
    var levels = max(1, min(10, _parse_int_opt(args, 3, "--levels", 2)))
    var tmpl = _parse_str_opt(
        args,
        3,
        "--template",
        "tiles/{level}/{x}/{y}/{z}.glb" if scheme == SUBTREE_SCHEME_OCTREE else "tiles/{level}/{x}/{y}.glb",
    )
    var out_path = _parse_str_opt(args, 3, "--out", "")
    var data = read_bytes(path)
    if len(data) == 0:
        _fail("failed to read .subtree file: " + path)
    var sub = parse_3dtiles_subtree(data, scheme, levels)
    if not sub.valid:
        _fail("invalid OGC 3D Tiles 1.1 .subtree file: " + path)
    var uris = sub.expand_available_uris(tmpl)
    var child_avail_cnt = 0
    for i in range(len(sub.child_subtree_availability)):
        if sub.child_subtree_availability[i]:
            child_avail_cnt += 1
    var payload = String('{"ok":true,"format":"subtree","file":') + json_quote(path)
    payload += ',"scheme":' + json_quote("octree" if scheme == SUBTREE_SCHEME_OCTREE else "quadtree")
    payload += ',"subtree_levels":' + String(sub.subtree_levels)
    payload += ',"available_tile_count":' + String(sub.available_tile_count)
    payload += ',"available_content_count":' + String(sub.available_content_count)
    payload += ',"available_child_subtree_count":' + String(child_avail_cnt)
    payload += ',"uris":['
    for i in range(len(uris)):
        if i > 0:
            payload += ","
        payload += json_quote(uris[i])
    payload += "]}"
    if out_path.byte_length() > 0:
        var mb = payload.as_bytes()
        var buf = List[UInt8](capacity=len(mb))
        for i in range(len(mb)):
            buf.append(mb[i])
        var ok = _write_bytes_out(out_path, buf)
        print(
            '{"ok":' + ("true" if ok else "false")
            + ',"format":"subtree","file":' + json_quote(path)
            + ',"available_content_count":' + String(sub.available_content_count)
            + ',"bytes":' + String(payload.byte_length())
            + ',"out":' + json_quote(out_path) + "}"
        )
        if not ok:
            external_call["exit", NoneType](Int32(1))
    else:
        print(payload)


def _cmd_inspect_metadata(args: List[String]):
    if len(args) < 3 or args[2] == "--help" or args[2] == "-h":
        print('{"ok":true,"usage":"city inspect-metadata <file.b3dm|file.i3dm|file.pnts|file.cmpt> [--out FILE.json]"}')
        return
    var path = args[2]
    if path.startswith("--"):
        _fail("missing 3D Tiles file path before flag: " + path)
    _validate_flags(args, 3, ["--out"])
    var out_path = _parse_str_opt(args, 3, "--out", "")
    var loaded = _load_3dtiles_metadata_json(path)
    if not loaded[0]:
        _fail("failed to inspect 3D Tiles metadata from: " + path)
    if out_path.byte_length() > 0:
        var mb = loaded[2].as_bytes()
        var buf = List[UInt8](capacity=len(mb))
        for i in range(len(mb)):
            buf.append(mb[i])
        var ok = _write_bytes_out(out_path, buf)
        print(
            '{"ok":' + ("true" if ok else "false")
            + ',"format":' + json_quote(loaded[1])
            + ',"file":' + json_quote(path)
            + ',"features":' + String(loaded[3])
            + ',"bytes":' + String(loaded[2].byte_length())
            + ',"out":' + json_quote(out_path) + "}"
        )
        if not ok:
            external_call["exit", NoneType](Int32(1))
    else:
        print(loaded[2])


def _cmd_web_export(args: List[String]):
    _validate_flags(args, 2, ["--buildings", "--gis", "--plateau-manifest", "--b3dm-meta", "--out", "--title", "--og-image"])
    var count = max(8, min(5000, _parse_int_opt(args, 2, "--buildings", 2559)))
    var gis_path = _parse_str_opt(args, 2, "--gis", "")
    var plateau_manifest = _parse_str_opt(args, 2, "--plateau-manifest", "")
    var b3dm_meta_path = _parse_str_opt(args, 2, "--b3dm-meta", "")
    var out_path = _parse_str_opt(args, 2, "--out", "build/web-yokohama/index.html")
    var title = _parse_str_opt(args, 2, "--title", "Yokohama Minato Mirai · Real PLATEAU LOD3 · Flint Engine v5")
    var og_image = _parse_str_opt(
        args, 2, "--og-image", "https://flint-yokohama-twilight.netlify.app/og-preview.png"
    )
    var tiles_meta_json = String("")
    if b3dm_meta_path.byte_length() > 0:
        var loaded = _load_3dtiles_metadata_json(b3dm_meta_path)
        if not loaded[0]:
            _fail("failed to load 3D Tiles metadata from: " + b3dm_meta_path)
        tiles_meta_json = loaded[2]

    if plateau_manifest.byte_length() > 0:
        var phtml = export_plateau_twilight_web_html(plateau_manifest, title, og_image, tiles_meta_json)
        var pb = phtml.as_bytes()
        var pbuf = List[UInt8](capacity=len(pb))
        for i in range(len(pb)):
            pbuf.append(pb[i])
        var pok = _write_bytes_out(out_path, pbuf)
        print(
            '{"ok":' + ("true" if pok else "false")
            + ',"mode":"plateau_lod3"'
            + ',"manifest":' + json_quote(plateau_manifest)
            + ',"embedded_metadata":' + ("true" if tiles_meta_json.byte_length() > 0 else "false")
            + ',"bytes":' + String(phtml.byte_length())
            + ',"out":' + json_quote(out_path) + "}"
        )
        if not pok:
            external_call["exit", NoneType](Int32(1))
        return

    var ds: CityDataset
    if gis_path.byte_length() > 0:
        var raw = read_bytes(gis_path)
        if len(raw) == 0:
            _fail("failed to read GIS file: " + gis_path)
        var txt = String(unsafe_from_utf8=raw)
        if gis_path.endswith(".gml") or gis_path.endswith(".xml") or gis_path.endswith(".GML"):
            ds = parse_citygml_buildings(txt, 0.0, 0.0, gis_path)
        else:
            ds = parse_geojson_buildings(txt, 0.0, 0.0, gis_path)
    else:
        ds = build_yokohama_bay_demo_city(count)

    var path = build_waterfront_flyover_path()
    var html = export_twilight_city_web_html(ds, path, title, og_image, tiles_meta_json)
    var b = html.as_bytes()
    var buf = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        buf.append(b[i])
    var ok = _write_bytes_out(out_path, buf)
    print(
        '{"ok":' + ("true" if ok else "false")
        + ',"buildings":' + String(len(ds.buildings))
        + ',"embedded_metadata":' + ("true" if tiles_meta_json.byte_length() > 0 else "false")
        + ',"bytes":' + String(html.byte_length())
        + ',"out":' + json_quote(out_path) + "}"
    )
    if not ok:
        external_call["exit", NoneType](Int32(1))


def main():
    var raw = argv()
    var args = List[String](capacity=len(raw))
    for i in range(len(raw)):
        args.append(String(raw[i]))
    if len(args) < 2:
        _fail("usage: city <import-gis|inspect-metadata|inspect-subtree|build-demo|flyover|facade-atlas|export-clouds-glsl|web-export> ...")
    var cmd = args[1]
    if cmd == "import-gis":
        _cmd_import_gis(args)
    elif cmd == "inspect-metadata":
        _cmd_inspect_metadata(args)
    elif cmd == "inspect-subtree":
        _cmd_inspect_subtree(args)
    elif cmd == "build-demo":
        _cmd_build_demo(args)
    elif cmd == "flyover":
        _cmd_flyover(args)
    elif cmd == "facade-atlas":
        _cmd_facade_atlas(args)
    elif cmd == "export-clouds-glsl":
        _cmd_export_clouds_glsl(args)
    elif cmd == "web-export":
        _cmd_web_export(args)
    else:
        _fail("unknown subcommand: " + cmd)
