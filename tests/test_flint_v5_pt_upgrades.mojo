"""Photon caustics, frosted, cloudy and brushed materials, path reuse and the radiance cache of the path tracer.

    build/test-pt-upgrades               check (needs Vulkan ray queries; FLINT_REQUIRE_GPU=1 forbids skipping)
    build/test-pt-upgrades --measure     print every ratio, never fail

Each check compares two renders that physics says are equal, so no reference image is stored:
  clear_pane    photons through glass with index 1 light the floor like the sun does without it
  window_pane   photons through window glass agree with the straight-line estimate
  metal_wall    sunlight mirrored by polished metal: photons agree with plain paths
  furnace_*     frosted glass, cloudy glass and brushed metal lose little or no light in a uniform sky
  room_reuse    a small closed room after a camera move: reused paths keep the brightness of plain ones. A lamp close
                to the ceiling and a shelf facing it make this sensitive to how the connecting rays are aimed.
  room_cache    the same with long paths ending in the radiance cache, which may be off by a percent
  room_dimmed   the lamp drops to a tenth in live mode: the next frame must not remember the old light
"""
from std.collections import List
from std.math import abs
from std.sys import argv
from std.testing import assert_true
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.core.transform import Quat, trs
from flint.platform.os import env_flag
from flint.render.aaa_clustered_lights import AaaClusterLight
from flint.render.aaa_glass import AaaGlassParams
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.render_world import ScalableRenderer
from flint.sketch import Stage3D
from test_flint_v5_pt_optics import matte, slab, uniform_sky

comptime W: Int = 320
comptime H: Int = 180


struct Shot(Copyable, Movable):
    var eye: Vec3
    var target: Vec3
    var fov: Float32
    var meshes: List[Int]
    var lights: List[AaaClusterLight]

    def __init__(out self, eye: Vec3, target: Vec3, fov: Float32):
        self.eye = eye
        self.target = target
        self.fov = fov
        self.meshes = List[Int]()
        self.lights = List[AaaClusterLight]()


struct Report(Movable):
    var measure: Bool
    var failed: Int

    def __init__(out self, measure: Bool):
        self.measure = measure
        self.failed = 0

    def check(mut self, name: String, value: Float64, want: Float64, tolerance: Float64) raises:
        var ok = abs(value - want) <= tolerance
        print(name, value, "want", want, "+-", tolerance, "ok" if ok else "OUTSIDE")
        if not ok:
            self.failed += 1
        assert_true(ok or self.measure, name)


def draw(mut gpu: FlintAaaVulkanRenderer, s: Shot, step: Vec3 = Vec3(0, 0, 0)) raises:
    gpu.begin_frame(s.eye + step, s.target, fov_y_deg=s.fov)
    for l in s.lights:
        gpu.add_cluster_light(l)
    for m in s.meshes:
        gpu.draw_instance(m, trs(Vec3(0, 0, 0), Quat(), Vec3(1, 1, 1)))
    _ = gpu.render_frame()


def brightness(mut gpu: FlintAaaVulkanRenderer, half: Int = 0) raises -> Float64:
    """Mean green of the picture, or of the middle square."""
    var px = gpu.readback_resolved_hdr()
    var sum: Float64 = 0
    var x0 = W // 2 - half if half > 0 else 0
    var y0 = H // 2 - half if half > 0 else 0
    for y in range(y0, H - y0):
        for x in range(x0, W - x0):
            sum += Float64(px[y * W + x].y)
    return sum / Float64((W - 2 * x0) * (H - 2 * y0))


def photo(mut gpu: FlintAaaVulkanRenderer, s: Shot, spp: Int, bounces: Int, half: Int = 0) raises -> Float64:
    _ = gpu.set_path_tracer(True, spp, bounces, aperture_fstop=0.0, focus_distance_m=5.0, shutter_seconds=0.0)
    gpu.pt_freeze_accum_reset = True
    for i in range(spp):
        gpu.pt_sample_index = i
        draw(gpu, s)
    gpu.pt_freeze_accum_reset = False
    return brightness(gpu, half)


def after_moves(mut gpu: FlintAaaVulkanRenderer, s: Shot, bounces: Int) raises -> Float64:
    """Mean brightness of the last single-sample frame of many short camera moves."""
    _ = gpu.set_path_tracer(True, 1, bounces, aperture_fstop=0.0, focus_distance_m=5.0, shutter_seconds=0.0)
    var sum: Float64 = 0
    for _ in range(40):
        gpu.pt_reuse_ready = False
        for i in range(31):
            draw(gpu, s, Vec3(Float32(30 - i) * 0.01, 0, 0))
        sum += brightness(gpu)
    return sum / 40


def body(mut gpu: FlintAaaVulkanRenderer, material: Int) raises -> Int:
    var mb = MeshBuilder(base_color=0xFFFFFFFF, roughness=1.0, metallic=0.0)
    mb.add_ellipsoid(Vec3(0, 1, 0), Vec3(0.8, 0.8, 0.8), rings=128, segments=256)
    return gpu.add_mesh(mb^.finish(), material).mesh_id


def glass(rough: Float32, ior: Float32 = 1.5, scatter: Float32 = 0.0) -> AaaGlassParams:
    return AaaGlassParams(0, ior=ior, tint=Vec3(1, 1, 1), opacity=0.0, density=0.0, roughness=rough, scatter=scatter)


def dark(mut gpu: FlintAaaVulkanRenderer) raises:
    _ = gpu.set_hdri_environment(uniform_sky(Vec3(0, 0, 0)), show_background=True)
    gpu.ibl_intensity = 0


def check_caustics(mut gpu: FlintAaaVulkanRenderer, mut r: Report) raises:
    dark(gpu)
    gpu.sun_dir = Vec3(0.0, 1.0, 0.0)
    gpu.sun_radiance = Vec3(3, 3, 3)
    gpu.sun_angular_radius = 0.005
    var floor = gpu.add_mesh(slab(Vec3(-60, -0.2, -60), Vec3(60, 0, 60)).finish(), gpu.add_material(matte(Vec3(0.6, 0.6, 0.6)))).mesh_id
    var clear = gpu.add_mesh(slab(Vec3(-3, 2.0, -3), Vec3(3, 2.3, 3)).finish(), gpu.add_glass_material(glass(0.02, 1.0))).mesh_id
    var window = gpu.add_mesh(slab(Vec3(-3, 2.0, -3), Vec3(3, 2.3, 3)).finish(), gpu.add_glass_material(glass(0.02))).mesh_id
    var s = Shot(Vec3(0.0, 1.5, -3.0), Vec3(0, 0, 0), 12.0)
    s.meshes = [floor]
    var bare = photo(gpu, s, 64, 4)
    s.meshes = [floor, clear]
    r.check("clear_pane", photo(gpu, s, 64, 4) / bare, 1.0, 0.01)
    s.meshes = [floor, window]
    var photons = photo(gpu, s, 64, 4)
    gpu.pt_caustics = False
    r.check("window_pane", photons / photo(gpu, s, 64, 4), 1.0, 0.01)
    gpu.pt_caustics = True
    gpu.sun_dir = Vec3(-0.6, 0.8, 0.0)
    var wall = gpu.add_mesh(slab(Vec3(0.5, 0.0, -1.5), Vec3(0.7, 1.2, 1.5)).finish(), gpu.add_material(matte(Vec3(0.9, 0.8, 0.6), 0.15, 1.0))).mesh_id
    s = Shot(Vec3(-0.3, 1.5, -3.0), Vec3(-0.1, 0, 0), 5.0)
    s.meshes = [floor, wall]
    photons = photo(gpu, s, 128, 4, 60)
    gpu.pt_caustics = False
    r.check("metal_wall", photons / photo(gpu, s, 4096, 4, 60), 1.0, 0.02)
    gpu.pt_caustics = True


def check_furnace(mut gpu: FlintAaaVulkanRenderer, mut r: Report) raises:
    gpu.sun_radiance = Vec3(0, 0, 0)
    _ = gpu.set_hdri_environment(uniform_sky(Vec3(1, 1, 1)), show_background=True)
    gpu.ibl_intensity = 1
    var s = Shot(Vec3(0, 1.0, -4.0), Vec3(0, 1.0, 0), 14.0)
    s.meshes = [body(gpu, gpu.add_glass_material(glass(0.3)))]
    r.check("furnace_frosted", photo(gpu, s, 128, 12, 25), 0.99, 0.015)
    s.meshes = [body(gpu, gpu.add_glass_material(glass(0.02, 1.3, 10.0)))]
    r.check("furnace_cloudy", photo(gpu, s, 128, 12, 25), 0.995, 0.015)
    var brushed = matte(Vec3(1, 1, 1), 0.35, 1.0)
    brushed.anisotropy = 0.5
    s.meshes = [body(gpu, gpu.add_material(brushed))]
    r.check("furnace_brushed", photo(gpu, s, 256, 12, 25), 0.99, 0.02)


def lamp(level: Float32) -> AaaClusterLight:
    return AaaClusterLight.rect_ltc(
        Vec3(0.6, 2.58, 0.4), Vec3(1, 0, 0), Vec3(0, 0, 1), 0.5, 0.3, Vec3(14, 12.5, 10) * level, range_radius=1.0e6
    )


def check_room(mut gpu: FlintAaaVulkanRenderer, mut r: Report) raises:
    dark(gpu)
    gpu.sun_radiance = Vec3(0, 0, 0)
    var white = gpu.add_material(matte(Vec3(0.82, 0.80, 0.76)))
    var red = gpu.add_material(matte(Vec3(0.75, 0.16, 0.10)))
    var wood = gpu.add_material(matte(Vec3(0.45, 0.27, 0.14), 0.35))
    var s = Shot(Vec3(0.1, 1.45, -3.6), Vec3(0, 1.1, 1.0), 62.0)
    s.lights = [lamp(1.0)]
    s.meshes = [
        gpu.add_mesh(slab(Vec3(-2.6, -0.1, -4), Vec3(2.6, 0, 4)).finish(), wood).mesh_id,
        gpu.add_mesh(slab(Vec3(-2.6, 2.6, -4), Vec3(2.6, 2.7, 4)).finish(), white).mesh_id,
        gpu.add_mesh(slab(Vec3(-2.7, 0, -4), Vec3(-2.6, 2.6, 4)).finish(), red).mesh_id,
        gpu.add_mesh(slab(Vec3(2.6, 0, -4), Vec3(2.7, 2.6, 4)).finish(), white).mesh_id,
        gpu.add_mesh(slab(Vec3(-2.7, 0, 4), Vec3(2.7, 2.6, 4.1)).finish(), white).mesh_id,
        gpu.add_mesh(slab(Vec3(-2.7, 0, -4.1), Vec3(2.7, 2.6, -4)).finish(), white).mesh_id,
        gpu.add_mesh(slab(Vec3(-1.3, 0, 0.8), Vec3(-0.3, 1.5, 2.0)).finish(), white).mesh_id,
        gpu.add_mesh(slab(Vec3(-0.9, 1.9, -0.6), Vec3(2.1, 1.96, 1.4)).finish(), white).mesh_id,
    ]
    var truth = photo(gpu, s, 4096, 12)
    gpu.pt_reuse = True
    gpu.pt_cache = False
    r.check("room_reuse", after_moves(gpu, s, 12) / truth, 1.0, 0.006)
    gpu.pt_cache = True
    r.check("room_cache", after_moves(gpu, s, 12) / truth, 1.0, 0.015)
    var sum: Float64 = 0
    for _ in range(30):  # one frame each, right after ten frames with the bright lamp
        s.lights = [lamp(1.0)]
        for k in range(10):
            draw(gpu, s, Vec3(Float32(k) * 0.01, 0, 0))
        s.lights = [lamp(0.1)]
        draw(gpu, s)
        sum += brightness(gpu)
    r.check("room_dimmed", sum / 30 / truth, 0.1, 0.004)


def main() raises:
    var measure = False
    for a in argv():
        measure = measure or a == "--measure"
    var stage = Stage3D("pt_upgrades", width=W, height=H, headless=True)
    var slot = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    var ready = stage.uses_vulkan() and Bool(slot) and slot.value()[unsafe_offset=0].gpu_slot[0].vk.has_ray_query
    if not ready:
        assert_true(not env_flag("FLINT_REQUIRE_GPU"), "Path tracer checks need Vulkan ray queries")
        print("[SKIP] no Vulkan ray queries")
        stage.app.shutdown()
        return
    ref gpu = slot.value()[unsafe_offset=0].gpu_slot[0]
    gpu.enable_auto_exposure = False
    gpu.cloud_coverage = 0
    var report = Report(measure)
    check_caustics(gpu, report)
    check_furnace(gpu, report)
    check_room(gpu, report)
    stage.app.shutdown()
    print("[PASS] test_flint_v5_pt_upgrades" if report.failed == 0 else "[MEASURED] " + String(report.failed) + " outside tolerance")
