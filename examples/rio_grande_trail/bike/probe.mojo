"""How fast and how good is the trail when drawn live? Usage: `probe FOLDER OUT W H MODE`."""
from std.sys import argv
from flint.assets.image import write_png
from flint.core.serial import BlobReader
from flint.platform.os import get_time, read_bytes
from flint.render.render_world import ScalableRenderer
from flint.sketch import Stage3D
from scene import load, vec


def main() raises:
    var a = argv()
    var w = Int(String(a[3]))
    var h = Int(String(a[4]))
    var mode = String(a[5])
    var stage = Stage3D("probe", width=w, height=h, headless=True)
    var ren = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    ref gpu = ren.value()[unsafe_offset=0].gpu_slot[0]
    var t = load(stage, String(a[1]), String(a[6]))
    var v = BlobReader(read_bytes(String(a[1]) + "film.bin"))
    _ = vec(v)
    _ = vec(v)
    _ = v.u32()
    if mode == "pt":
        _ = stage.set_path_tracer(True, 1, 4, 0, 5, 0)
        gpu.pt_reuse = True
        gpu.pt_cache = True
    for i in range(24):
        var eye = vec(v)
        var aim = vec(v)
        var fov = v.f32()
        _ = v.f32()
        _ = v.f32()
        _ = vec(v)
        _ = vec(v)
        var c = get_time()
        stage.set_camera(eye, aim, fov)
        if not stage.app.started:
            stage.app.startup()
        stage.app.step_one_frame(1.0 / 60.0)
        print(i, "frame ms", (get_time() - c) * 1000)
    for p in gpu.get_gpu_pass_timings():
        if p.gpu_ms > 0.2:
            print("   ", p.pass_name, p.gpu_ms)
    var cap = stage.capture_pixels() if mode != "pt" else (True, gpu.readback_pixels(), w, h)
    _ = write_png(String(a[2]), cap[1], w, h)
    _ = len(t.mats)
    stage.app.shutdown()
