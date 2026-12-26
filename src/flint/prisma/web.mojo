"""Pack a single-file WebGPU viewer from the same scene buffer consumed by MAX."""
from flint.core.lz4 import lz4_bound, lz4_compress_into
from flint.net.ws_transport import ws_base64_encode
from flint.platform.os import executable_path, parent_directory, read_bytes
from flint.core.math import Vec3
from flint.camera.tour_path import TourPath
from flint.prisma.tour import studio_tour
from flint.prisma.accel import HEADER, NODE, TRI, MATERIAL, LIGHT
from flint.prisma.geometry import require
from flint.prisma.accel import pack_scene
from flint.prisma.scene import document
from flint.prisma.studio import Studio
from flint.prisma.exchange import xyz
from flint.prisma.render import render, develop


def source(path: String) raises -> String:
    var bytes = read_bytes(path)
    require(len(bytes) > 0, "Missing web resource " + path)
    return String(unsafe_from_utf8=bytes)


def scene_config(
    data: List[Float32],
    target: Vec3,
    width: Int,
    spp: Int,
    batch: Int,
    reference: String,
    route: TourPath = TourPath(),
) raises -> String:
    require(
        reference == "none" or reference == "max" or reference == "cpu", "Choose reference none, cpu or max"
    )
    require(
        1 <= width <= 4096 and 1 <= spp <= 65536 and 1 <= batch <= 65536 and len(data) > HEADER,
        "Invalid web parameters",
    )
    var size = len(data) * 4
    require(size <= 256 * 1024 * 1024, "Web scene exceeds 256 MiB")
    var block = List[UInt8](capacity=lz4_bound(size))
    block.resize(unsafe_uninit_length=lz4_bound(size))
    var n = lz4_compress_into(Int(data.unsafe_ptr()), size, Int(block.unsafe_ptr()))
    require(n > 0, "Scene compression failed")
    block.resize(unsafe_uninit_length=n)
    var poster = String()
    if reference != "none":
        var film = render(data, width, spp, reference == "max", batch)
        poster = ws_base64_encode(develop(film, width, spp, data[21], data[24] > 0, "png", data[16] > 0))
    # Only numeric constants, enumerated strings and base64 cross into markup.
    var cfg = (
        '{"tour":'
        + route.web_json()
        + ',"width":'
        + String(width)
        + ',"spp":'
        + String(spp)
        + ',"bytes":'
        + String(size)
        + ',"batch":'
        + String(batch)
        + ',"target":['
        + xyz(target)
        + '],"triangles":'
        + String(Int(data[28]))
        + ',"reference":"'
        + reference
        + '","poster":"'
        + poster
        + '","scene":"'
        + ws_base64_encode(block)
        + '"}'
    )
    return cfg^


def viewer_page(scenes: List[String]) raises -> List[UInt8]:
    var root = parent_directory(parent_directory(executable_path()))
    var folder = root + "/examples/prisma/web/"
    var runtime = read_bytes(root + "/build/prisma/runtime.wasm")
    require(
        len(runtime) > 8
        and runtime[0] == 0
        and runtime[1] == 97
        and runtime[2] == 115
        and runtime[3] == 109,
        "Build the browser runtime with flint prisma web",
    )
    var markup = source(folder + "viewer.html")
    var shader = (
        "const HEADER = "
        + String(HEADER)
        + "u;\nconst NODE = "
        + String(NODE)
        + "u;\nconst TRI = "
        + String(TRI)
        + "u;\nconst MATERIAL = "
        + String(MATERIAL)
        + "u;\nconst LIGHT = "
        + String(LIGHT)
        + "u;\n"
    )
    shader += source(folder + "trace.wgsl")
    var html = markup.replace("/* SHADER */", shader).replace("/* BRIDGE */", source(folder + "bridge.js"))
    var cfg = '{"wasm":"' + ws_base64_encode(runtime) + '","scenes":[' + ",".join(scenes) + "]}"
    var full = html.replace("/* CONFIG */", cfg)
    return List[UInt8](full.as_bytes())


def web_page(
    data: List[Float32],
    target: Vec3,
    width: Int,
    spp: Int,
    batch: Int,
    reference: String,
    route: TourPath = TourPath(),
) raises -> List[UInt8]:
    var scenes = List[String]()
    scenes.append(scene_config(data, target, width, spp, batch, reference, route))
    return viewer_page(scenes)


def gallery_page(width: Int, spp: Int, batch: Int, reference: String) raises -> List[UInt8]:
    """The five original compute preview subjects in one offline file."""
    var scenes = List[String]()
    for item in ["knot", "amber", "marine", "alloy", "lens"]:
        var path = "examples/prisma/" + item
        var st = Studio(document(read_bytes(path + ".json")))
        var rig = String("examples/prisma/grid") if item == "lens" else path.copy()
        var data = pack_scene(st.scene, st.tree, document(read_bytes(rig + "-photo.json")))
        scenes.append(
            scene_config(
                data, st.scene.target, width, spp, batch, reference, studio_tour(data, st.scene.target)
            )
        )
    return viewer_page(scenes)
