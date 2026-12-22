"""Path tracer light transport against scenes whose answer is known without a second renderer.

    build/test-pt-optics                 check (needs Vulkan ray queries; FLINT_REQUIRE_GPU=1 forbids skipping)
    build/test-pt-optics --measure       print every ratio, never fail
    build/test-pt-optics --images DIR    also write the look-dev frames

Each check compares two renders that physics says are equal, so no reference image is stored:
  last_bounce   a convex body under a uniform sky looks the same with one bounce as with six
  clear_slab    glass with index 1 and no tint changes nothing below it (uniform sky)
  area_sky      a one-sided light covering the whole sky equals a uniform sky of the same radiance
  area_factor   a finite light directly above a matte floor against its closed-form view factor
  lit_slab      the clear slab again, with an area light above it
  furnace       a solid glass ball vanishes in a uniform sky
  sun_patch     a sky with one small bright patch: sampling the sky alone agrees with the full estimate, at low noise
"""
from std.collections import List
from std.math import abs, atan, max, min, sqrt
from std.sys import argv
from std.testing import assert_true
from flint.assets.hdr_image import HdrImage
from flint.assets.image import write_png
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.core.transform import Quat, trs
from flint.platform.os import env_flag
from flint.render.aaa_bsdf import AaaMaterial
from flint.render.aaa_clustered_lights import AaaClusterLight
from flint.render.aaa_glass import AaaGlassParams
from flint.render.aaa_post_tsr import AAA_DISPLAY_LINEAR_SRGB
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.render_world import ScalableRenderer
from flint.sketch import Stage3D

comptime W: Int = 96
comptime H: Int = 96


def uniform_sky(level: Vec3) -> HdrImage:
    var img = HdrImage()
    img.valid = True
    img.width = 64
    img.height = 32
    img.pixels = List[Vec3](length=64 * 32, fill=level)
    return img^


def matte(color: Vec3, rough: Float32 = 1.0, metal: Float32 = 0.0) -> AaaMaterial:
    var m = AaaMaterial(base_color=color, roughness=rough, metallic=metal)
    m.specular_factor = Float32(1.0)
    return m^


def slab(lo: Vec3, hi: Vec3) -> MeshBuilder:
    """Closed box with outward faces."""
    var mb = MeshBuilder(base_color=0xFFFFFFFF, roughness=1.0, metallic=0.0)

    def face(mut mb: MeshBuilder, a: Vec3, b: Vec3, c: Vec3, d: Vec3, n: Vec3):
        var i = mb.add_vertex(a, n, 0.0, 0.0)
        var j = mb.add_vertex(b, n, 1.0, 0.0)
        var k = mb.add_vertex(c, n, 1.0, 1.0)
        var l = mb.add_vertex(d, n, 0.0, 1.0)
        if (b - a).cross(c - a).dot(n) > 0:
            mb.add_quad(i, j, k, l)
        else:
            mb.add_quad(i, l, k, j)

    face(mb, Vec3(lo.x, hi.y, lo.z), Vec3(hi.x, hi.y, lo.z), Vec3(hi.x, hi.y, hi.z), Vec3(lo.x, hi.y, hi.z), Vec3(0, 1, 0))
    face(mb, Vec3(lo.x, lo.y, lo.z), Vec3(hi.x, lo.y, lo.z), Vec3(hi.x, lo.y, hi.z), Vec3(lo.x, lo.y, hi.z), Vec3(0, -1, 0))
    face(mb, Vec3(lo.x, lo.y, lo.z), Vec3(hi.x, lo.y, lo.z), Vec3(hi.x, hi.y, lo.z), Vec3(lo.x, hi.y, lo.z), Vec3(0, 0, -1))
    face(mb, Vec3(lo.x, lo.y, hi.z), Vec3(hi.x, lo.y, hi.z), Vec3(hi.x, hi.y, hi.z), Vec3(lo.x, hi.y, hi.z), Vec3(0, 0, 1))
    face(mb, Vec3(lo.x, lo.y, lo.z), Vec3(lo.x, lo.y, hi.z), Vec3(lo.x, hi.y, hi.z), Vec3(lo.x, hi.y, lo.z), Vec3(-1, 0, 0))
    face(mb, Vec3(hi.x, lo.y, lo.z), Vec3(hi.x, lo.y, hi.z), Vec3(hi.x, hi.y, hi.z), Vec3(hi.x, hi.y, lo.z), Vec3(1, 0, 0))
    return mb^


def ball(center: Vec3, r: Float32) -> MeshBuilder:
    var mb = MeshBuilder(base_color=0xFFFFFFFF, roughness=1.0, metallic=0.0)
    mb.add_ellipsoid(center, Vec3(r, r, r), rings=96, segments=160)
    return mb^


struct Setup(Copyable, Movable):
    var meshes: List[Int]
    var lights: List[AaaClusterLight]
    var eye: Vec3
    var target: Vec3
    var fov: Float32

    def __init__(out self, eye: Vec3, target: Vec3, fov: Float32):
        self.meshes = List[Int]()
        self.lights = List[AaaClusterLight]()
        self.eye = eye
        self.target = target
        self.fov = fov


def render(mut gpu: FlintAaaVulkanRenderer, s: Setup, spp: Int, bounces: Int) raises -> List[Vec3]:
    """Accumulate `spp` samples from a fresh start and return linear radiance."""
    assert_true(gpu.set_path_tracer(True, spp, bounces, aperture_fstop=0.0, focus_distance_m=5.0, shutter_seconds=0.0))
    for _ in range(spp):
        gpu.begin_frame(s.eye, s.target, fov_y_deg=s.fov)
        for l in s.lights:
            gpu.add_cluster_light(l)
        for m in s.meshes:
            gpu.draw_instance(m, trs(Vec3(0, 0, 0), Quat(), Vec3(1, 1, 1)))
        assert_true(gpu.render_frame(), "render_frame failed")
    return gpu.readback_resolved_hdr()


def center(px: List[Vec3], half: Int) -> Vec3:
    """Mean radiance of the middle of the frame."""
    var c = Vec3(0, 0, 0)
    for y in range(H // 2 - half, H // 2 + half):
        for x in range(W // 2 - half, W // 2 + half):
            c = c + px[y * W + x]
    return c * (Float32(1.0) / Float32(4 * half * half))


def view_factor(hw: Float32, hh: Float32, d: Float32) -> Float32:
    """From a point to a parallel rectangle centred above it."""
    var x = hw / d
    var y = hh / d
    var a = sqrt(1 + x * x)
    var b = sqrt(1 + y * y)
    return Float32(2.0 / 3.14159265) * (x / a * atan(y / a) + y / b * atan(x / b))


struct Report(Movable):
    var strict: Bool
    var failed: Int

    def __init__(out self, strict: Bool):
        self.strict = strict
        self.failed = 0

    def check(mut self, name: String, got: Vec3, want: Vec3, tolerance: Float32):
        var worst = max(abs(got.x / want.x - 1), max(abs(got.y / want.y - 1), abs(got.z / want.z - 1)))
        var ok = worst <= tolerance
        self.failed += 0 if ok else 1
        print(
            "ok  " if ok else "FAIL", name, " got", got.x, got.y, got.z, " want", want.x, want.y, want.z,
            " ratio", got.y / want.y,
        )


    def bound(mut self, name: String, got: Float32, most: Float32):
        self.failed += 0 if got <= most else 1
        print("ok  " if got <= most else "FAIL", name, " got", got, " at most", most)


def sky(mut gpu: FlintAaaVulkanRenderer, level: Float32) raises:
    assert_true(gpu.set_hdri_environment(uniform_sky(Vec3(level, level, level)), show_background=True))


def down(eye_y: Float32 = 3.0) -> Setup:
    """Oblique view of the origin on the floor, from under anything placed above 3 m."""
    return Setup(Vec3(0.0, eye_y * 0.5, -eye_y), Vec3(0, 0, 0), 12.0)


def checks(mut gpu: FlintAaaVulkanRenderer, mut r: Report) raises:
    var floor_mesh = gpu.add_mesh(slab(Vec3(-60, -0.2, -60), Vec3(60, 0, 60)).finish(), gpu.add_material(matte(Vec3(0.6, 0.6, 0.6)))).mesh_id
    var gloss_mesh = gpu.add_mesh(
        slab(Vec3(-60, -0.2, -60), Vec3(60, 0, 60)).finish(), gpu.add_material(matte(Vec3(0.9, 0.7, 0.4), 0.35, 1.0))
    ).mesh_id
    var clear = gpu.add_glass_material(AaaGlassParams(0, ior=1.0, tint=Vec3(1, 1, 1), opacity=0.0, density=0.0, roughness=0.02))
    var solid = gpu.add_glass_material(AaaGlassParams(0, ior=1.5, tint=Vec3(1, 1, 1), opacity=0.0, density=0.0, roughness=0.02))
    var pane = gpu.add_mesh(slab(Vec3(-60, 2.0, -60), Vec3(60, 2.3, 60)).finish(), clear).mesh_id
    var lens = gpu.add_mesh(ball(Vec3(0, 1.0, 0), 0.8).finish(), solid).mesh_id

    # Uniform sky.
    sky(gpu, 1.0)
    var s = down()
    s.meshes = [floor_mesh]
    var one = center(render(gpu, s, 256, 1), 24)
    var six = center(render(gpu, s, 256, 6), 24)
    r.check("last_bounce matte", one, six, 0.02)
    var g = down()
    g.meshes = [gloss_mesh]
    var gone = center(render(gpu, g, 256, 1), 24)
    var gsix = center(render(gpu, g, 256, 6), 24)
    r.check("last_bounce gloss", gone, gsix, 0.02)

    s.meshes = [floor_mesh, pane]
    r.check("clear_slab", center(render(gpu, s, 512, 6), 24), six, 0.03)

    var f = Setup(Vec3(0, 1.0, -4.0), Vec3(0, 1.0, 0), 20.0)
    f.meshes = [lens]
    r.check("furnace", center(render(gpu, f, 256, 12), 20), Vec3(1, 1, 1), 0.02)

    # A small sun in the panorama, rotated by 70 degrees.
    var patch = uniform_sky(Vec3(0.1, 0.1, 0.1))
    patch.width = 512
    patch.height = 256
    patch.pixels = List[Vec3](length=512 * 256, fill=Vec3(0.1, 0.1, 0.1))
    for y in range(60, 64):
        for x in range(140, 144):
            patch.pixels[y * 512 + x] = Vec3(4000, 4000, 4000)
    assert_true(gpu.set_hdri_environment(patch, rotation_deg=70.0, show_background=True))
    s.meshes = [floor_mesh]
    var direct = render(gpu, s, 64, 1)
    var full = center(render(gpu, s, 2048, 6), 24)
    r.check("sun_patch", center(direct, 24), full, 0.04)
    assert_true(full.x > 0.8, "The small sun is missing")
    var spread: Float32 = 0
    for y in range(H // 2 - 24, H // 2 + 24):
        for x in range(W // 2 - 24, W // 2 + 24):
            var d = direct[y * W + x].y - full.y
            spread += d * d
    var noise = sqrt(spread / Float32(48 * 48)) / full.y
    r.bound("sun_patch noise at 64 samples", noise, 0.5)

    # The same radiance from a light instead of the sky.
    sky(gpu, 0.0)
    gpu.ibl_intensity = Float32(0.0)
    var cover = AaaClusterLight.rect_ltc(
        Vec3(0, 4, 0), Vec3(1, 0, 0), Vec3(0, 0, 1), 4000.0, 4000.0, Vec3(1, 1, 1), range_radius=1.0e6
    )
    var a = down()
    a.meshes = [floor_mesh]
    a.lights = [cover.copy()]
    r.check("area_sky matte", center(render(gpu, a, 512, 6), 24), six, 0.04)
    a.meshes = [gloss_mesh]
    r.check("area_sky gloss", center(render(gpu, a, 512, 6), 24), gsix, 0.04)

    # Finite light: scale the matte result by the exact view factor.
    var panel = AaaClusterLight.rect_ltc(
        Vec3(0, 4, 0), Vec3(1, 0, 0), Vec3(0, 0, 1), 1.0, 0.6, Vec3(1, 1, 1), range_radius=1.0e6
    )
    var b = Setup(Vec3(0.0, 1.5, -3.0), Vec3(0, 0, 0), 2.0)
    b.meshes = [floor_mesh]
    b.lights = [panel.copy()]
    var lit = center(render(gpu, b, 512, 6), 24)
    var k = view_factor(1.0, 0.6, 4.0)
    r.check("area_factor", lit, six * k, 0.08)
    b.meshes = [floor_mesh, pane]
    r.check("lit_slab", center(render(gpu, b, 4096, 6), 40), lit, 0.08)


def main() raises:
    var measure = False
    for a in argv():
        measure = measure or a == "--measure"
    var stage = Stage3D("pt_optics", width=W, height=H, headless=True)
    var ren_ptr = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    var ready = stage.uses_vulkan() and Bool(ren_ptr) and ren_ptr.value()[unsafe_offset=0].gpu_slot[0].vk.has_ray_query
    if not ready:
        assert_true(not env_flag("FLINT_REQUIRE_GPU"), "Path tracer checks need Vulkan ray queries")
        print("[SKIP] no Vulkan ray queries")
        stage.app.shutdown()
        return
    ref gpu = ren_ptr.value()[unsafe_offset=0].gpu_slot[0]
    print("GPU", gpu.vk.device_name)
    for a in argv():
        if a == "--adaptive":  # the default before early stopping became opt-in
            gpu.pt_adaptive_sem_tol = Float32(0.015)
    gpu.display_mode = AAA_DISPLAY_LINEAR_SRGB
    gpu.enable_auto_exposure = False
    gpu.exposure = Float32(1.0)
    gpu.sun_radiance = Vec3(0, 0, 0)
    gpu.cloud_coverage = Float32(0.0)
    var report = Report(not measure)
    checks(gpu, report)
    stage.app.shutdown()
    assert_true(measure or report.failed == 0, String(report.failed) + " path tracer checks failed")
    print("[PASS] test_flint_v5_pt_optics" if report.failed == 0 else "[MEASURED] " + String(report.failed) + " outside tolerance")
