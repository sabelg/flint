"""Offline comparison and reproducible model + frame benchmarks for the CLI."""
from std.ffi import external_call
from flint.core.json import JsonDocument
from flint.core.json_write import json_quote
from flint.platform.os import (
    executable_path,
    parent_directory,
    file_size,
    real_path,
    make_dirs,
    run_process_redirected,
    read_bytes,
    get_time,
)
from flint.prisma.scene import fields, count, document
from flint.prisma.studio import Studio, parse
from flint.prisma.accel import pack_scene
from flint.prisma.comparison import compare_files
from flint.prisma.exchange import xyz, digest, compact, export_glb, export_obj
from flint.prisma.geometry import require
from flint.prisma.render import render, develop
from flint.prisma.files import save_new


def timed_report(var times: List[Float64]) -> String:
    var text = List[String]()
    for i in range(len(times)):
        var value = times[i]
        text.append(String(value))
        var j = i
        while j > 0 and times[j - 1] > value:
            times[j] = times[j - 1]
            j -= 1
        times[j] = value
    var n = len(times)
    return (
        '"ms":[' + ",".join(text) + '],"median_ms":' + String((times[n // 2] + times[(n - 1) // 2]) * 0.5)
    )


def suite(opts: JsonDocument) raises -> String:
    var root = opts.root
    fields(opts, root, "width spp workers runs backend batch")
    var workers = count(opts, root, "workers", 0, 128)
    var backend = opts.text(opts.object_get(root, "backend"), "cpu" if workers else "max")
    require(backend == "cpu" or (backend == "max" and workers == 0), "Invalid suite backend or workers")
    var runs = count(opts, root, "runs", 3, 20)
    var batch = count(opts, root, "batch", 8, 65536)
    var records = List[String]()
    for name in ["knot", "turn", "amber", "marine", "alloy", "lens"]:
        var model = String("knot") if name == "turn" else name.copy()
        var rig = String("grid") if name == "lens" else model.copy()
        var frames = 48 if name == "turn" else 1
        var width = count(opts, root, "width", 512 if name == "knot" else 320 if frames > 1 else 256, 4096)
        var spp = count(opts, root, "spp", 8 if name == "knot" else 4 if frames > 1 else 16, 65536)
        var src = read_bytes("examples/prisma/" + model + ".json")
        var cfg = read_bytes("examples/prisma/" + rig + "-photo.json")
        var times = List[Float64]()
        var expected = String()
        for run in range(-1, runs):
            var start = get_time()
            var st = Studio(document(src))
            var photo = document(cfg)
            var hashes = digest("", export_obj(st.scene), 0)
            for i in range(frames):
                if i > 0:
                    st.scene.pose(Float32(i) * 4 / Float32(frames))
                    st.mode = st.tree.build(st.scene)
                var data = pack_scene(st.scene, st.tree, photo)
                var film = render(data, width, spp, backend == "max", batch, workers)
                hashes += digest("", develop(film, width, spp, data[21], data[24] > 0, "ppm"), 0)
            var elapsed = (get_time() - start) * 1000
            var check = digest("", List[UInt8](hashes.as_bytes()), 0)
            if run < 0:
                expected = check
            else:
                require(check == expected, "Non-deterministic suite output " + name)
                times.append(elapsed)
        records.append(
            '{"case":'
            + json_quote(name)
            + ',"width":'
            + String(width)
            + ',"spp":'
            + String(spp)
            + ',"frames":'
            + String(frames)
            + ',"sha256":'
            + json_quote(expected)
            + ","
            + timed_report(times^)
            + "}"
        )
    return '{"ok":true,"backend":' + json_quote(backend) + ',"cases":[' + ",".join(records) + "]}"


def cycles(st: Studio, opts: JsonDocument) raises -> String:
    """Run the optional external Blender control separately from the renderer."""
    var root = opts.root
    fields(opts, root, "width spp workers runs backend photo out blender")
    var dest = opts.text(opts.object_get(root, "out"))
    var exe = opts.text(opts.object_get(root, "blender"))
    var backend = opts.text(opts.object_get(root, "backend"), "cpu")
    require(backend == "max" or backend == "cpu", "Invalid backend")
    var w = count(opts, root, "width", 384, 4096)
    var spp = count(opts, root, "spp", 64, 65536)
    var workers = count(opts, root, "workers", 3, 128)
    var runs = count(opts, root, "runs", 3, 20)
    require(
        exe.startswith("/") and exe.find("\x00").or_else(-1) < 0 and file_size(exe) > 0,
        "Supply an absolute --blender executable",
    )
    require(
        dest != "" and dest.find("\x00").or_else(-1) < 0 and st.scene.time == 0,
        "Use an unposed scene and a new output directory",
    )
    var cfg = opts.object_get(root, "photo")
    fields(opts, cfg, "gain ev floor floor_radius floor_rough bounces lights")
    var settings = compact(opts, cfg)
    var data = pack_scene(st.scene, st.tree, parse(settings))
    require(
        data[19] == 1 and data[21] == 1 and data[17] > 0,
        "Cycles control requires a floor and neutral gain and exposure",
    )
    for k in ["lights", "floor", "floor_radius", "floor_rough", "bounces"]:
        require(opts.object_get(cfg, k) >= 0, "Missing control field " + k)
    var job = (
        '{"width":'
        + String(w)
        + ',"workers":'
        + String(workers)
        + ',"spp":'
        + String(spp)
        + ',"runs":'
        + String(runs)
        + ',"eye":['
        + xyz(st.scene.eye)
        + '],"target":['
        + xyz(st.scene.target)
        + '],"fov":'
        + String(st.scene.fov)
        + ',"photo":'
        + settings
        + "}"
    )
    var glb = export_glb(st.scene, st.source)
    require(
        make_dirs(parent_directory(dest))
        and external_call["mkdir", Int32](dest.as_c_string_span(), UInt32(0o700)) == 0,
        "Choose a new control output folder",
    )
    var folder = real_path(dest)
    require(folder[0], "Cannot resolve control directory")
    var base = folder[1] + "/"
    save_new(base + "scene.glb", glb^)
    save_new(base + "job.json", List[UInt8](job.as_bytes()))
    var adapter = (
        parent_directory(parent_directory(executable_path())) + "/examples/prisma/cycles_control.py"
    )
    var args: List[String] = [
        exe.copy(),
        String("--background"),
        String("--factory-startup"),
        String("--disable-autoexec"),
        String("--python-exit-code"),
        String("1"),
        String("--python"),
        adapter^,
        String("--"),
        folder[1].copy(),
    ]
    require(
        run_process_redirected(args, folder[1], base + "blender.log") == 0,
        "Cycles failed, see " + base + "blender.log",
    )
    var report = document(read_bytes(base + "cycles.json"))
    var times = List[Float64]()
    for i in range(-1, runs):
        var start = get_time()
        var raw = render(data, w, spp, backend == "max", 8, workers if backend == "cpu" else 0)
        var body = develop(raw, w, spp, 1, False, "exr")
        save_new(base + "flint" + String(i + 1) + ".exr", body^)
        if i >= 0:
            times.append((get_time() - start) * 1000)
    var error = compare_files(
        base + "cycles" + String(runs) + ".exr", base + "flint" + String(runs) + ".exr"
    )
    var result = (
        '{"ok":true,"backend":'
        + json_quote(backend)
        + ',"flint":{'
        + timed_report(times^)
        + '},"cycles":'
        + compact(report, report.root)
        + ',"error":'
        + error
        + "}"
    )
    save_new(base + "comparison.json", List[UInt8](result.as_bytes()))
    return result^
