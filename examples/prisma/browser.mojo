"""Optional Chromium capture. Scene preparation, validation and image IO stay in Mojo."""
from std.ffi import external_call
from flint.core.math import Vec3
from flint.assets.image import decode_png
from flint.platform.os import (
    executable_path,
    parent_directory,
    _current_process_id,
    read_bytes,
    run_process_redirected,
    remove_file,
    file_size,
    last_errno,
)
from flint.prisma.geometry import require
from flint.prisma.files import save_new
from flint.prisma.web import web_page


def capture_dir() raises -> String:
    var prefix = "/tmp/flint-prisma-" + String(_current_process_id()) + "-"
    for i in range(100):
        var dir = prefix + String(i)
        if external_call["mkdir", Int32](dir.as_c_string_span(), UInt32(0o700)) == 0:
            return dir^
        require(last_errno() == 17, "Cannot create private browser workspace")
    raise Error("No available browser workspace")


def frame(dir: String, sample: Int, width: Int, kind: String) raises -> List[UInt8]:
    var path = dir + "/" + String(sample) + ".png"
    require(0 < file_size(path) <= width * width * 6 + 1048576, "Invalid browser capture")
    var raw = read_bytes(path)
    var image = decode_png(raw, width)
    require(
        image.valid and image.width == width and image.height == width, "Unexpected browser capture size"
    )
    if kind == "png":
        return raw^
    var header = "P6\n" + String(width) + " " + String(width) + "\n255\n"
    var ppm = List[UInt8](header.as_bytes())
    for p in image.pixels:
        ppm.append(UInt8((p >> 16) & 255))
        ppm.append(UInt8((p >> 8) & 255))
        ppm.append(UInt8(p & 255))
    return ppm^


def webgpu_capture(
    data: List[Float32], target: Vec3, width: Int, spp: Int, batch: Int, kind: String, folder: String
) raises -> List[UInt8]:
    require(kind == "png" or kind == "ppm", "WebGPU captures display PNG and PPM")
    var page = web_page(data, target, width, spp, batch, "none")
    var dir = capture_dir()
    try:
        save_new(dir + "/scene.html", page^)
        var driver = parent_directory(parent_directory(executable_path())) + "/examples/prisma/capture.mjs"
        var cmd: List[String] = [
            String("/usr/bin/env"),
            String("node"),
            driver^,
            dir.copy(),
            String(spp),
            String(Int(folder != "")),
        ]
        require(
            run_process_redirected(cmd, dir, dir + "/browser.log") == 0,
            "WebGPU capture failed. Check the Chromium adapter, CHROME, Node and Playwright. See "
            + dir
            + "/browser.log",
        )
        var image = frame(dir, spp, width, kind)
        if folder != "":
            for n in [1, 4, 16, 64]:
                if n >= spp:
                    break
                var name = String("00" if n < 10 else "0") + String(n) + ".ppm"
                save_new(folder + "/" + name, frame(dir, n, width, "ppm"))
        _ = remove_file(dir + "/browser.log")
        return image^
    finally:
        _ = remove_file(dir + "/scene.html")
        _ = remove_file(dir + "/" + String(spp) + ".png")
        for n in [1, 4, 16, 64]:
            _ = remove_file(dir + "/" + String(n) + ".png")
        _ = external_call["rmdir", Int32](dir.as_c_string_span())
