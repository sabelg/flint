"""Photograph a Prisma Studio scene with Flint's ray-traced renderer.

    pixi run mojo build -I src -O3 --fp-mode contract=off examples/prisma/flint_render.mojo -o build/flint-studio-photo
    build/flint-studio-photo examples/prisma/takes/studio.json examples/prisma/takes/studio-photo.json build/shot.png 768 256

Arguments: model, photo settings, PNG, width (square), samples, an optional glass dispersion (0.02 is a dense flint)
and an optional "raw". Without "raw" the picture is cleaned by Open Image Denoise when `flint/render/oidn.mojo` finds
it, and 16 to 64 samples are enough.
"""
from std.sys import argv
from flint.assets.image import write_png
from flint.core.math import Vec3
from flint.platform.os import get_time, read_bytes
from flint.prisma.render import channel
from flint.prisma.scene import document
from flint.prisma.stage_scene import add_studio
from flint.render.oidn import denoised_photo
from flint.render.render_world import ScalableRenderer
from flint.sketch import Stage3D


def main() raises:
    var args = argv()
    if len(args) < 6:
        raise Error("Usage: flint-studio-photo MODEL.json PHOTO.json OUT.png WIDTH SAMPLES [DISPERSION] [raw]")
    var width = Int(String(args[4]))
    var spp = Int(String(args[5]))
    var spread = Float32(atof(String(args[6]))) if len(args) > 6 else Float32(-1)
    var out = String(args[3])
    var stage = Stage3D("studio photo", width=width, height=width, headless=True)
    var renderer = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    if not (stage.uses_vulkan() and renderer and renderer.value()[unsafe_offset=0].gpu_slot[0].vk.has_ray_query):
        raise Error("This needs a Vulkan GPU with ray queries")
    ref gpu = renderer.value()[unsafe_offset=0].gpu_slot[0]
    gpu.enable_auto_exposure = False
    var view = add_studio(
        stage, document(read_bytes(String(args[1]))), document(read_bytes(String(args[2]))), out + ".sky.hdr", dispersion=spread
    )
    if not stage.set_path_tracer(True, spp, max(view.bounces, 8), view.f_stop, max(view.focus, Float32(0.1)), 0):
        raise Error("Invalid path tracer settings")
    var start = get_time()
    var shot = stage.capture_pixels()
    if not shot[0]:
        raise Error("Capture failed")
    print(width, "x", width, spp, "samples", get_time() - start, "s")
    var image = gpu.readback_resolved_hdr()
    if len(args) < 8 or String(args[7]) != "raw":
        start = get_time()
        try:
            image = denoised_photo(gpu)
            print("denoised", get_time() - start, "s")
        except e:
            print("not denoised:", e)
    var pixels = List[UInt32](capacity=len(image))
    for v in image:
        var c = v * view.exposure
        pixels.append(0xFF000000 | (channel(c.x, True) << 16) | (channel(c.y, True) << 8) | channel(c.z, True))
    if not write_png(out, pixels, width, width):
        raise Error("Cannot write " + out)
    stage.app.shutdown()
