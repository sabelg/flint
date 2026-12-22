"""Offline creative media exports using Flint's native image, PBR, atmosphere, audio and film writers."""
from std.math import sin, cos, min, max, isfinite
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote
from flint.assets.image import write_png, decode_png
from flint.assets.hdr_image import encode_radiance_hdr
from flint.core.math import Vec3
from flint.platform.audio import decode_wav
from flint.platform.os import (
    read_bytes,
    file_size,
    env_value,
    write_file_durable,
    run_process_redirected,
    real_path,
    is_directory,
)
from flint.procedural.pbr_atlas import (
    export_pbr_bundle,
    synthesize_atlas_material,
    get_pbr_atlas,
)
from flint.render.aaa_sky_atmosphere import (
    BrunetonAtmosphereParams,
    BrunetonSkyLuts,
)
from flint.studio.creative_review import creative_material, compare_bundle
from flint.studio.creative_models import generate_with_flint_model
from flint.studio.video_render import (
    build_video_frame,
    is_valid_video_preset,
    write_beat_wav,
    synthesize_beat_pcm_i16,
)
from flint.studio.video_canvas import rasterize_frame_argb
from flint.studio.video_timeline import FrameClock
from flint.studio.mp4_muxer import write_mp4_avc1_video


def save_creative_text(path: String, text: String) raises:
    var bytes = List[UInt8]()
    for b in text.as_bytes():
        bytes.append(b)
    if not write_file_durable(path, bytes):
        raise Error("Could not write " + path)


def _integer(
    d: JsonDocument, node: Int, key: String, fallback: Int, lo: Int, hi: Int
) raises -> Int:
    var pos = d.object_get(node, key)
    if pos < 0:
        return fallback
    var n = d.integer(pos, lo - 1)
    if n < lo or n > hi or Float64(n) != d.number(pos):
        raise Error(
            key + " must be an integer from " + String(lo) + " to " + String(hi)
        )
    return n


def _film(
    d: JsonDocument, node: Int, dir: String, film: Bool, project: String
) raises:
    var w = _integer(d, node, "width", 320, 32, 1280)
    var h = _integer(d, node, "height", 180, 32, 720)
    var fps = _integer(d, node, "fps", 24, 1, 60)
    var bpm = _integer(d, node, "bpm", 120, 20, 300)
    if w % 2 or h % 2:
        raise Error("Movie dimensions must be even")
    var shots = d.object_get(node, "shots")
    var count = d.array_size(shots) if film else 1
    if count < 1 or count > 64:
        raise Error("Provide between 1 and 64 shots")
    var frames = List[List[UInt32]]()
    for i in range(count):
        var shot = d.at(shots, i) if film else node
        var n = _integer(d, shot, "frames", 24, 1, 480)
        if (len(frames) + n) * w * h > 32_000_000:
            raise Error("Shot list exceeds the 32 megapixel frame budget")
        var preset = d.text(
            d.object_get(shot, "preset"), "signal_lab_explainer"
        )
        var source = d.text(d.object_get(shot, "image"))
        var pixels = List[UInt32]()
        var zoom = Float32(d.number(d.object_get(shot, "end_zoom"), 1))
        var pan = Float32(d.number(d.object_get(shot, "pan"), 0))
        if (
            not isfinite(zoom)
            or zoom < 1
            or zoom > 8
            or not isfinite(pan)
            or pan < -1
            or pan > 1
        ):
            raise Error("Shot end_zoom must be 1..8 and pan must be -1..1")
        if source:
            var file = real_path(project + "/" + source)
            var base = real_path(project)
            if (
                not file[0]
                or not base[0]
                or not file[1].startswith(base[1] + "/")
            ):
                raise Error("Shot reference must be a project PNG")
            var img = decode_png(read_bytes(file[1]), 4096)
            if not img.valid:
                raise Error("Invalid shot PNG")
            var crop_width = min(img.width, max(1, img.height * w // h))
            var crop_height = min(img.height, max(1, img.width * h // w))
            var left = (img.width - crop_width) // 2
            var top = (img.height - crop_height) // 2
            for y in range(h):
                var sy = top + y * crop_height // h
                for x in range(w):
                    pixels.append(
                        img.pixels[sy * img.width + left + x * crop_width // w]
                    )
        elif not is_valid_video_preset(preset):
            raise Error("Unknown video preset: " + preset)
        for fi in range(n):
            if source:
                var t = Float32(fi) / Float32(max(1, n - 1))
                var scale = 1 + t * (zoom - 1)
                var motion = List[UInt32](capacity=w * h)
                for y in range(h):
                    var sy = min(
                        h - 1,
                        max(
                            0,
                            Int(
                                (Float32(y) + 0.5 - Float32(h) * 0.5) / scale
                                + Float32(h) * 0.5
                            ),
                        ),
                    )
                    for x in range(w):
                        var sx = min(
                            w - 1,
                            max(
                                0,
                                Int(
                                    (Float32(x) + 0.5 - Float32(w) * 0.5)
                                    / scale
                                    + Float32(w)
                                    * 0.5
                                    * (1 + pan * (1 - 1 / scale))
                                ),
                            ),
                        )
                        motion.append(pixels[sy * w + sx])
                frames.append(motion^)
            else:
                var canvas = build_video_frame(
                    preset, FrameClock(fi, fps, n), w, h, Float32(bpm)
                )
                frames.append(rasterize_frame_argb(canvas))
    var cover = frames[0].copy()
    if not write_png(dir + "/preview.png", cover, w, h, False):
        raise Error("Could not write movie preview")
    var pcm = synthesize_beat_pcm_i16(
        Float32(len(frames)) / Float32(fps), Float32(bpm), 22050
    )
    var rate = 22050
    var audio = d.text(d.object_get(node, "audio"))
    if audio:
        var src = real_path(project + "/" + audio)
        if not src[0] or not src[1].startswith(project + "/"):
            raise Error("Select an audio file from this project")
        var clip = decode_wav(read_bytes(src[1]))
        if not clip.valid:
            raise Error("Film soundtrack must be PCM WAV")
        rate = clip.sample_rate
        pcm.clear()
        for i in range((len(frames) * rate + fps - 1) // fps):
            var value = 0
            if i < clip.frame_count():
                for ch in range(clip.channels):
                    value += Int(clip.samples[i * clip.channels + ch])
            pcm.append(Int16(value // clip.channels))
    if not write_mp4_avc1_video(
        dir + "/movie.mp4", frames, w, h, fps, pcm, rate, False
    )[0]:
        raise Error("Could not encode H.264 movie")


def creative_worker(
    key: String, d: JsonDocument, options: Int, dir: String, project: String
) raises -> String:
    if key == "audio":
        var seconds = _integer(d, options, "duration", 4, 1, 120)
        var bpm = _integer(d, options, "bpm", 120, 20, 300)
        if not write_beat_wav(
            dir + "/sound.wav", Float32(seconds), Float32(bpm)
        ):
            raise Error("Could not write waveform")
        return "sound.wav"
    if key == "video" or key == "film":
        _film(d, options, dir, key == "film", project)
        return "movie.mp4"
    if key == "material":
        var id = d.text(
            d.object_get(options, "preset"), "patinated_verdigris_bronze"
        )
        var found = False
        for spec in get_pbr_atlas():
            if spec.id == id:
                found = True
        if not found:
            raise Error("Unknown PBR atlas material: " + id)
        var pbr = synthesize_atlas_material(
            id, _integer(d, options, "size", 128, 16, 1024)
        )
        if not export_pbr_bundle(pbr, dir)[0]:
            raise Error("Could not export PBR maps")
        var cover = read_bytes(dir + "/albedo.png")
        if not write_file_durable(dir + "/preview.png", cover):
            raise Error("Could not save material preview")
        creative_material(
            dir,
            dir + "/albedo.png",
            dir + "/normal_gl.png",
            dir + "/orm.png",
            project,
        )
        return "material.flmat"
    if key == "environment":
        var w = _integer(d, options, "width", 256, 32, 1024)
        var h = w // 2
        var rad = Float32(0.01745329252)
        var el = (
            Float32(_integer(d, options, "sun_elevation", 28, -90, 90)) * rad
        )
        var az = (
            Float32(_integer(d, options, "sun_azimuth", 45, -360, 360)) * rad
        )
        var sky = BrunetonSkyLuts(
            BrunetonAtmosphereParams(
                sun_dir=Vec3(cos(el) * cos(az), sin(el), cos(el) * sin(az)),
                turbidity=Float32(_integer(d, options, "turbidity", 2, 1, 10)),
            )
        )
        var hdr = List[Vec3]()
        var image = List[UInt32]()
        for y in range(h):
            var lat = (0.5 - (Float32(y) + 0.5) / Float32(h)) * Float32(
                3.14159265
            )
            for x in range(w):
                var lon = ((Float32(x) + 0.5) / Float32(w) - 0.5) * Float32(
                    6.2831853
                )
                var col = sky.sample_sky(
                    Vec3(cos(lat) * cos(lon), sin(lat), cos(lat) * sin(lon)),
                    True,
                )
                hdr.append(col)
                var r = UInt32(max(0, min(255, Int(255 * col.x / (1 + col.x)))))
                var g = UInt32(max(0, min(255, Int(255 * col.y / (1 + col.y)))))
                var b = UInt32(max(0, min(255, Int(255 * col.z / (1 + col.z)))))
                image.append(0xFF000000 | (r << 16) | (g << 8) | b)
        var bytes = encode_radiance_hdr(hdr, w, h)
        if not write_file_durable(
            dir + "/environment.hdr", bytes
        ) or not write_png(dir + "/preview.png", image, w, h, False):
            raise Error("Could not save HDR panorama")
        return "environment.hdr"
    if key == "review":
        compare_bundle(
            project,
            dir,
            d.text(d.object_get(options, "manifest")),
            _integer(d, options, "view", 0, 0, 100000),
            _integer(d, options, "candidate", 0, 0, 100000),
        )
        return "material.flmat"
    if key == "trained-material":
        var artifact = generate_with_flint_model(key, d, options, project, dir)
        creative_material(
            dir,
            dir + "/material_basecolor.png",
            dir + "/material_normal.png",
            dir + "/material_orm.png",
            project,
        )
        return artifact
    if (
        key == "text-layout"
        or key == "text-image"
        or key == "text-video"
        or key == "image-mesh"
        or key == "music"
        or key == "speech"
        or key == "upscale"
    ):
        return generate_with_flint_model(key, d, options, project, dir)
    if key == "model":
        var adapter = env_value("FLINT_CREATIVE_PROVIDER")
        if not adapter:
            raise Error(
                "Set FLINT_CREATIVE_PROVIDER to the installed model adapter"
            )
        var args = List[String]()
        args.append(adapter)
        args.append(dir + "/request.json")
        args.append(dir.copy())
        if (
            run_process_redirected(
                args, cwd=project, log_path=dir + "/provider.log"
            )
            != 0
        ):
            raise Error("Model provider failed. See provider.log")
        var response = parse_json(read_bytes(dir + "/output.json"))
        var asset = response.text(
            response.object_get(response.root, "artifact")
        )
        if (
            not response.valid
            or not asset
            or ("/" in asset)
            or asset == "."
            or asset == ".."
            or file_size(dir + "/" + asset) <= 0
        ):
            raise Error("Provider did not return a nonempty saved artifact")
        return asset
    raise Error("Unknown offline workflow")
