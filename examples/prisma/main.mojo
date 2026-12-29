"""Native Flint Prisma Studio. One-shot and JSON Lines use the same actions."""
from std.sys import argv
from bench import cycles, suite
from browser import webgpu_capture
from flint.prisma.comparison import compare_files
from std.ffi import external_call
from flint.core.json import JsonDocument
from flint.core.math import Vec3
from flint.core.json_write import json_quote
from flint.platform.os import (
    read_bytes,
    file_size,
    get_time,
    file_mode,
    last_errno,
    make_dirs,
    real_path,
    parent_directory,
)
from flint.prisma.accel import pack_scene, put3
from flint.prisma.exchange import inspect_scene, export_glb, export_obj, compact, recover, glb_json, digest
from flint.prisma.geometry import require
from flint.prisma.scene import document, fields, num, opt, count, vec
from flint.prisma.studio import Studio, diff, parse
from flint.prisma.render import render, develop, channel, average, display
from flint.assets.media_enc import encode_animated_gif
from flint.prisma.particles import mist, impact
from flint.prisma.nectar import flow
from flint.prisma.files import save_new
from flint.prisma.viewer import view
from flint.camera.tour_path import TourPath, load_tour
from flint.prisma.tour import position_camera
from flint.prisma.web import web_page, gallery_page
from flint.assets.image import encode_png
from flint.prisma.portrait import groom, chart

comptime HELP = """Flint Prisma Studio
  prisma validate|inspect|live SCENE.json [--time SECONDS]
  prisma set SCENE.json PATH JSON_VALUE --out EDIT.json
  prisma diff SCENE.json OTHER.json
  prisma export SCENE.json --out MODEL.glb|MODEL.obj [--time SECONDS]
  prisma import MODEL.glb --out SCENE.json
  prisma preview|render SCENE.json --out SHOT.png|SHOT.ppm|SHOT.exr [options]
  prisma animate SCENE.json --out LOOP.gif [--frames N] [--delay CENTISECONDS] [options]
  prisma lab mist|flow|water --out FRAME.png [--time SECONDS] [--width PIXELS]
  prisma gallery --out GALLERY.html [--reference cpu|max|none] [--width N] [--spp N]
  prisma web SCENE.json --out VIEWER.html [--reference cpu|max|none] [options]
  prisma view SCENE.json [--headless] [--frames N] [--out FRAME.png] [options]
  prisma benchmark SCENE.json [--runs N] [options]
  prisma suite [--backend max|cpu] [--runs N] [--width N] [--spp N]
  prisma compare IMAGE.exr IMAGE.png
  prisma cycles SCENE.json --photo CONTROL.json --blender /path/to/blender --out FOLDER

Render options
  --backend max|cpu|webgpu  --workers N (CPU)  --width PIXELS  --spp SAMPLES
  --tour ROUTE.json [--at SECONDS]  --time SECONDS  --depth N  --photo SETTINGS.json  --vapor JSON
  --progressive FOLDER (MAX or WebGPU)  --batch N  --guide CHART.ppm (portrait)
All output filenames must be new. Photo paths resolve from the working directory.
"""


def load_json(path: String) raises -> JsonDocument:
    require(
        path.find("\x00").or_else(-1) < 0 and 0 < file_size(path) <= 1048576,
        "Invalid scene or settings file " + path,
    )
    return document(read_bytes(path))


def publish(st: Studio, path: String, var data: List[UInt8]) raises -> String:
    var size = len(data)
    save_new(path, data^)
    var status = st.status()
    return (
        String(status[byte = 0 : status.byte_length() - 1])
        + ',"path":'
        + json_quote(path)
        + ',"bytes":'
        + String(size)
        + "}"
    )


def number_option(d: JsonDocument, k: String, default: Int, low: Int, high: Int) raises -> Int:
    var i = d.object_get(d.root, k)
    if i < 0:
        return default
    var n = d.integer(i, -1)
    require(low <= n <= high and String(n) == d.number_text(i), "Invalid integer " + k)
    return n


def shot(
    st: Studio,
    opts: JsonDocument,
    draft: Bool,
    benchmark: Bool = False,
    viewer: Bool = False,
    web: Bool = False,
) raises -> String:
    var root = opts.root
    if web:
        fields(opts, root, "out width spp depth batch photo vapor reference tour")
    elif viewer:
        fields(opts, root, "out width spp depth photo vapor frames headless tour at")
    else:
        fields(opts, root, "out width spp backend workers depth batch photo vapor progressive runs tour at")
    var path = opts.text(opts.object_get(root, "out"))
    var kind = String("png")
    if web:
        require(
            path.endswith(".html") and path.find("\x00").or_else(-1) < 0 and file_mode(path) < 0,
            "Choose a new HTML file",
        )
    elif not benchmark and (not viewer or path != ""):
        require(not viewer or path.endswith(".png"), "Viewer captures PNG only")
        require(
            path.find("\x00").or_else(-1) < 0 and file_mode(path) < 0, "Output exists or invalid filename"
        )
        require(
            path.endswith(".png") or path.endswith(".ppm") or path.endswith(".exr"),
            "Choose PNG, PPM or EXR",
        )
        kind = String(path[byte = path.byte_length() - 3 :])
    var width = count(opts, root, "width", 512 if draft else 2048, 4096)
    var spp = count(opts, root, "spp", 128 if viewer else (32 if web else (1 if draft else 16)), 65536)
    var depth = number_option(opts, "depth", 1 if draft else 2, 0, 31)
    var workers = number_option(opts, "workers", 0, 0, 128)
    var batch = count(opts, root, "batch", 1 if web else 8, 65536)
    var backend = opts.text(opts.object_get(root, "backend"), "cpu" if workers > 0 else "max")
    require(backend == "max" or backend == "cpu" or backend == "webgpu", "Choose max, cpu or webgpu")
    if backend == "webgpu":
        require(
            not benchmark and workers == 0 and kind != "exr",
            "WebGPU supports PNG or PPM stills without CPU worker options",
        )
    var folder_id = opts.object_get(root, "progressive")
    var folder = opts.text(folder_id)
    if folder_id >= 0:
        require(
            folder != ""
            and folder.find("\x00").or_else(-1) < 0
            and not benchmark
            and backend != "cpu"
            and spp > 1,
            "Invalid checkpoint options",
        )
        require(make_dirs(folder) and make_dirs(parent_directory(path)), "Invalid checkpoint directory")
        var dir = real_path(folder)
        var dest = real_path(parent_directory(path))
        require(dir[0] and dest[0], "Cannot resolve output directories")
        for n in [1, 4, 16, 64]:
            if n >= spp:
                break
            var name = String("00" if n < 10 else "0") + String(n) + ".ppm"
            require(file_mode(folder + "/" + name) < 0, "Checkpoint already exists")
            require(
                dir[1] != dest[1] or (path != name and not path.endswith("/" + name)),
                "Checkpoint conflicts with final image",
            )
    require(not benchmark or (folder == "" and path == ""), "Benchmark renders in memory")
    var photo = JsonDocument()
    var index = opts.object_get(root, "photo")
    if index >= 0:
        require(opts.object_get(root, "depth") < 0, "Use bounces in the photo settings")
        photo = parse(compact(opts, index))
    var data = pack_scene(st.scene, st.tree, photo, depth)
    var tour_index = opts.object_get(root, "tour")
    var route = load_tour(opts, tour_index) if tour_index >= 0 else TourPath()
    var target = st.scene.target
    var at = opt(opts, root, "at", 0, 0, 86400)
    if len(route.names):
        target = position_camera(data, route, at)
    else:
        require(opts.object_get(root, "at") < 0, "--at needs --tour")
    var plume = opts.object_get(root, "vapor")
    if plume >= 0:
        fields(opts, plume, "base height density seconds")
        put3(data, 40, vec(opts, opts.object_get(plume, "base")))
        data[43] = num(opts, opts.object_get(plume, "height"), 1, 5000)
        data[44] = num(opts, opts.object_get(plume, "density"), 0, 10)
        data[45] = opt(opts, plume, "seconds", st.scene.time, 0, 3600)
    if web:
        var reference = opts.text(opts.object_get(root, "reference"), "none")
        return publish(st, path, web_page(data, target, width, spp, batch, reference, route))
    var runs = number_option(opts, "runs", 5, 2, 100) if benchmark else 1
    require(benchmark or opts.object_get(root, "runs") < 0, "--runs is for benchmark")
    var status = st.status()
    var label = (
        String(status[byte = 0 : status.byte_length() - 1])
        + ',"integrator":'
        + json_quote("photoreal" if index >= 0 else "fast")
        + ',"backend":'
        + json_quote(backend)
        + ',"width":'
        + String(width)
        + ',"spp":'
        + String(spp)
    )
    if backend == "webgpu":
        var image = webgpu_capture(data, target, width, spp, batch, kind, folder)
        var n = len(image)
        save_new(path, image^)
        return label + ',"path":' + json_quote(path) + ',"bytes":' + String(n) + "}"
    if viewer:
        var frames = number_option(opts, "frames", 0, 1, spp)
        var pixels = view(
            data, target, width, spp, frames, opts.boolean(opts.object_get(root, "headless")), route, at
        )
        if path != "":
            return publish(st, path, encode_png(pixels, width, width, "Flint Prisma"))
        return st.status()
    var times = List[Float64]()
    var hash = String()
    var samples = List[String]()
    for run in range(-1 if benchmark else 0, runs):
        var start = get_time()
        var raw = render(data, width, spp, backend == "max", batch, workers, folder)
        var traced = get_time()
        var body = develop(raw, width, spp, data[21], data[24] > 0, kind, data[16] > 0)
        var elapsed = (get_time() - start) * 1000
        if not benchmark:
            var n = len(body)
            save_new(path, body^)
            return (
                label
                + ',"path":'
                + json_quote(path)
                + ',"bytes":'
                + String(n)
                + ',"trace_ms":'
                + String((traced - start) * 1000)
                + ',"total_ms":'
                + String((get_time() - start) * 1000)
                + "}"
            )
        var check = digest("", body, 0)
        if run < 0:
            hash = check
            continue
        require(check == hash, "Non-deterministic benchmark")
        samples.append(String(elapsed))
        times.append(elapsed)
        var i = len(times) - 1
        while i > 0 and elapsed < times[i - 1]:
            times[i] = times[i - 1]
            i -= 1
        times[i] = elapsed
    return (
        label
        + ',"sha256":'
        + json_quote(hash)
        + ',"ms":['
        + ",".join(samples)
        + '],"median_ms":'
        + String((times[runs // 2] + times[(runs - 1) // 2]) * 0.5)
        + "}"
    )


def action(mut st: Studio, cmd: JsonDocument) raises -> String:
    var root = cmd.root
    fields(cmd, root, "set time inspect save export render preview")
    if cmd.object_get(root, "set") >= 0 or cmd.object_get(root, "time") >= 0:
        st.update(cmd)
        return st.status()
    require(len(cmd.nodes[root].keys) == 1, "Expected one action")
    var key = cmd.nodes[root].keys[0]
    var value = cmd.nodes[root].children[0]
    if key == "inspect":
        require(cmd.boolean(value), "Set inspect to true")
        return inspect_scene(st.scene)
    var path = cmd.text(value)
    if key == "save":
        return publish(st, path, List[UInt8](compact(st.source, st.source.root).as_bytes()))
    if key == "export":
        require(path.endswith(".glb") or path.endswith(".obj"), "Choose GLB or OBJ")
        if path.endswith(".obj"):
            return publish(st, path, export_obj(st.scene))
        return publish(st, path, export_glb(st.scene, st.source))
    return shot(st, parse(compact(cmd, value)), key == "preview")


def emit(s: String) raises:
    var bytes = List[UInt8]((s + "\n").as_bytes())
    var i = 0
    while i < len(bytes):
        var n = external_call["write", Int](Int32(1), bytes.unsafe_ptr().unsafe_offset(i), len(bytes) - i)
        if n < 0 and last_errno() == 4:
            continue
        require(n > 0, "Output closed")
        i += n


def failure(e: Error) -> String:
    return '{"ok":false,"error":' + json_quote(String(e)) + "}"


def live(mut st: Studio) raises:
    emit(st.status())
    var line = List[UInt8]()
    var input = List[UInt8](length=8192, fill=0)
    while True:
        var n = external_call["read", Int](Int32(0), input.unsafe_ptr(), len(input))
        if n < 0 and last_errno() == 4:
            continue
        require(n >= 0, "Cannot read standard input")
        if n == 0 and not line:
            break
        for i in range(max(1, n)):
            if n == 0 or input[i] == 10:
                try:
                    emit(action(st, document(line)))
                except e:
                    emit(failure(e))
                line.clear()
            elif len(line) <= 1048576:
                line.append(input[i])
        if n == 0:
            break


def animate(mut st: Studio, opts: JsonDocument) raises -> String:
    """Sample authored motion at the exact playback interval of the GIF."""
    var root = opts.root
    fields(opts, root, "out width spp frames delay backend workers depth photo batch")
    var path = opts.text(opts.object_get(root, "out"))
    require(
        path.endswith(".gif") and path.find("\x00").or_else(-1) < 0 and file_mode(path) < 0,
        "Choose a new GIF",
    )
    var frames = number_option(opts, "frames", 50, 2, 1200)
    var delay = number_option(opts, "delay", 8, 2, 1000)
    var width = count(opts, root, "width", 320, 4096)
    var spp = count(opts, root, "spp", 4, 65536)
    var depth = number_option(opts, "depth", 2, 0, 31)
    var workers = number_option(opts, "workers", 0, 0, 128)
    var batch = count(opts, root, "batch", 8, 65536)
    var backend = opts.text(opts.object_get(root, "backend"), "cpu" if workers > 0 else "max")
    require(backend == "max" or backend == "cpu", "Choose max or cpu")
    var start = st.scene.time
    require(
        frames * width * width <= 67108864 and start + Float32((frames - 1) * delay) / 100 <= 3600,
        "Animation exceeds frame or time budget",
    )
    var photo = JsonDocument()
    var index = opts.object_get(root, "photo")
    if index >= 0:
        require(opts.object_get(root, "depth") < 0, "Use bounces in the photo settings")
        photo = parse(compact(opts, index))
    var loop = List[List[UInt32]](capacity=frames)
    for i in range(frames):
        if i > 0:
            st.scene.pose(start + Float32(i * delay) / 100)
            st.mode = st.tree.build(st.scene)
        var data = pack_scene(st.scene, st.tree, photo, depth)
        var raw = render(data, width, spp, backend == "max", batch, workers)
        loop.append(display(average(raw, width, spp), raw, width, spp, data[21], data[24] > 0, index >= 0))
    var gif = encode_animated_gif(loop, width, width, delay)
    save_new(path, gif^)
    return (
        '{"ok":true,"frames":'
        + String(frames)
        + ',"delay_cs":'
        + String(delay)
        + ',"backend":'
        + json_quote(backend)
        + ',"path":'
        + json_quote(path)
        + "}"
    )


def lab(name: String, opts: JsonDocument, t: Float32) raises -> String:
    fields(opts, opts.root, "width out")
    var path = opts.text(opts.object_get(opts.root, "out"))
    require(path.endswith(".png") and file_mode(path) < 0, "Choose a new PNG")
    var w = count(opts, opts.root, "width", 540, 4096)
    var points: List[Vec3]
    var radius: Float32 = 0.00265
    if name == "water":
        require(t <= 0.8, "Water spans 0 to 0.8 seconds")
        points = impact(Int(t * 120 + 0.5))
        radius = 0.018
    else:
        require(name == "mist" or name == "flow", "Choose mist, flow, or water")
        points = flow(85000, t, name == "mist")
    var film = mist(points, w, radius)
    var pixels = List[UInt32](capacity=w * w)
    for v in film:
        var c = channel(v, False)
        pixels.append(0xFF000000 | (c << 16) | (c << 8) | c)
    save_new(path, encode_png(pixels, w, w, "Flint Prisma Lab 01"))
    return (
        '{"ok":true,"backend":"cpu","particles":'
        + String(len(points))
        + ',"path":'
        + json_quote(path)
        + "}"
    )


def run() raises:
    var args = argv()
    if len(args) < 2 or args[1] == "--help" or args[1] == "-h":
        print(HELP)
        return
    var job = args[1]
    require(len(args) >= 3 or job == "suite" or job == "gallery", "Expected a scene path")
    var path = String(args[2]) if len(args) > 2 else String()
    if job == "compare":
        require(len(args) == 4, "Pass two image paths")
        emit(compare_files(path, String(args[3])))
        return
    var i = 5 if job == "set" else 4 if job == "diff" else 3
    if job == "suite" or job == "gallery":
        i = 2
    require(len(args) >= i, "Missing positional argument")
    var options = List[String]()
    var dest = String()
    var guide = String()
    var t: Float32 = 0
    var seen = Dict[String, Int]()
    while i < len(args):
        var flag = String(args[i])
        if (job == "preview" or job == "render") and flag == "--webgpu":
            require("--backend" not in seen, "Duplicate backend")
            seen["--backend"] = 1
            options.append('"backend":"webgpu"')
            i += 1
            continue
        if job == "view" and flag == "--headless":
            require(flag not in seen, "Duplicate option")
            seen[flag] = 1
            options.append('"headless":true')
            i += 1
            continue
        require(
            i + 1 < len(args) and flag.startswith("--") and flag not in seen,
            "Missing value or duplicate option " + flag,
        )
        seen[flag] = 1
        var k = String(flag[byte=2:])
        var value = String(args[i + 1])
        i += 2
        if k == "time":
            require(
                job != "import"
                and job != "diff"
                and job != "set"
                and job != "cycles"
                and job != "suite"
                and job != "gallery",
                "Unexpected time",
            )
            var td = parse(value)
            t = num(td, td.root, 0, 3600)
            continue
        if k == "guide":
            require(
                job == "render"
                or job == "preview"
                or job == "benchmark"
                or job == "view"
                or job == "animate"
                or job == "web",
                "Guides apply to renders only",
            )
            guide = value
            continue
        if k == "out":
            dest = value
            if job == "import" or job == "set" or job == "export":
                continue
        require(
            job == "render"
            or job == "preview"
            or job == "benchmark"
            or job == "view"
            or job == "animate"
            or job == "lab"
            or job == "web"
            or job == "cycles"
            or job == "suite"
            or job == "gallery",
            "Unexpected option " + flag,
        )
        var encoded: String
        if k == "blender" or k == "out" or k == "reference" or k == "backend" or k == "progressive":
            encoded = json_quote(value)
        elif k == "photo" or k == "tour":
            var photo = load_json(value)
            encoded = compact(photo, photo.root)
        else:
            var v = parse(value)
            encoded = compact(v, v.root)
        options.append(json_quote(k) + ":" + encoded)
    if job == "gallery":
        var opts = parse("{" + ",".join(options) + "}")
        var root = opts.root
        fields(opts, root, "out reference width spp batch")
        require(
            dest.endswith(".html") and dest.find("\x00").or_else(-1) < 0 and file_mode(dest) < 0,
            "Choose a new HTML file",
        )
        var width = count(opts, root, "width", 384, 2048)
        var spp = count(opts, root, "spp", 16, 65536)
        var batch = count(opts, root, "batch", 1, 65536)
        var reference = opts.text(opts.object_get(root, "reference"), "cpu")
        save_new(dest, gallery_page(width, spp, batch, reference))
        emit('{"ok":true,"scenes":5,"path":' + json_quote(dest) + "}")
        return
    if job == "suite":
        emit(suite(parse("{" + ",".join(options) + "}")))
        return
    if job == "lab":
        emit(lab(path, parse("{" + ",".join(options) + "}"), t))
        return
    var source: JsonDocument
    if job == "import":
        require(0 < file_size(path) <= 96 * 1048576, "Invalid GLB size")
        var data = read_bytes(path)
        source = recover(data)
        var header = glb_json(data)
        var info = header.object_get(header.object_get(header.root, "extras"), "prismaStudio")
        t = num(header, header.object_get(info, "pose"), 0, 3600)
    else:
        source = load_json(path)
    var st = Studio(source^, t)
    if guide != "":
        var image = chart(guide)
        var parts = st.source.object_get(st.source.root, "parts")
        var found = False
        for key in st.source.nodes[parts].keys:
            var node = st.source.object_get(parts, key)
            if st.source.text(st.source.object_get(node, "shape")) != "fibers":
                continue
            require(key in st.scene.lookup, "Use one strand group per guide")
            var index = st.scene.parts[st.scene.lookup[key]].mesh
            var strand = groom(image, count(st.source, node, "steps", 1500, 6000))
            ref old = st.scene.meshes[index]
            st.scene.triangles += (len(strand.indices) - len(old.indices)) // 3
            st.scene.vertices += len(strand.points) - len(old.points)
            require(st.scene.triangles <= 1000000 and st.scene.vertices <= 1500000, "Guided mesh too large")
            old = strand^
            found = True
        require(found, "No fibers in this scene")
        st.mode = st.tree.build(st.scene)
    if job == "cycles":
        emit(cycles(st, parse("{" + ",".join(options) + "}")))
    elif job == "animate":
        emit(animate(st, parse("{" + ",".join(options) + "}")))
    elif job == "live":
        live(st)
    elif job == "validate":
        emit(st.status())
    elif job == "inspect":
        emit(inspect_scene(st.scene))
    elif job == "diff":
        var other = load_json(args[3])
        _ = Studio(other.copy())
        var changed = List[String]()
        diff(st.source, st.source.root, other, other.root, "", changed)
        emit('{"ok":true,"changed":[' + ",".join(changed) + "]}")
    elif job == "import" or job == "set" or job == "export":
        if job == "set":
            var v = parse(args[4])
            st.update(parse('{"set":{' + json_quote(args[3]) + ":" + compact(v, v.root) + "}}"))
        var key = String("export" if job == "export" else "save")
        emit(action(st, parse("{" + json_quote(key) + ":" + json_quote(dest) + "}")))
    elif job == "preview" or job == "render" or job == "benchmark" or job == "view" or job == "web":
        emit(
            shot(
                st,
                parse("{" + ",".join(options) + "}"),
                job != "render",
                job == "benchmark",
                job == "view",
                job == "web",
            )
        )
    else:
        raise Error("Unknown Prisma command " + job)


def main() raises:
    try:
        run()
    except e:
        emit(failure(e))
        external_call["exit", NoneType](Int32(1))
