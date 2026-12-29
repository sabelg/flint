"""Thin leaves in the path tracer, distance readback, and scenes past the old mesh and object limits.

    build/test-pt-big-scenes               check (needs Vulkan ray queries; FLINT_REQUIRE_GPU=1 forbids skipping)

  leaf_furnace   a white leaf in a uniform white sky vanishes: what crosses it is neither lost nor added
  leaf_backlit   lit from behind, a leaf that lets half the light through is as bright as from the front
  leaf_opaque    without subsurface the same sheet is black from behind
  depth          the distance picture reads d / (d + 300)
  last_of_many   600 meshes and 40,000 objects: the last one drawn is still there, and the Radeon still answers
"""
from std.collections import List
from std.math import abs
from std.testing import assert_true
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.core.transform import Quat, trs
from flint.platform.os import env_flag
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.render_world import ScalableRenderer
from flint.sketch import Stage3D
from test_flint_v5_pt_optics import matte, slab, uniform_sky

comptime W: Int = 320
comptime H: Int = 180


def check(name: String, value: Float64, want: Float64, tolerance: Float64) raises:
    print(name, value, "want", want, "+-", tolerance)
    assert_true(abs(value - want) <= tolerance, name)


def sheet(mut gpu: FlintAaaVulkanRenderer, share: Float32, color: Float32) raises -> Int:
    """A two-sided square facing the camera along z."""
    var mb = MeshBuilder(base_color=0xFFFFFFFF, roughness=1.0, metallic=0.0, double_sided=True)
    var n = Vec3(0, 0, -1)
    var a = mb.add_vertex(Vec3(-2, -2, 0), n, 0.0, 0.0)
    var b = mb.add_vertex(Vec3(2, -2, 0), n, 1.0, 0.0)
    var c = mb.add_vertex(Vec3(2, 2, 0), n, 1.0, 1.0)
    var d = mb.add_vertex(Vec3(-2, 2, 0), n, 0.0, 1.0)
    mb.add_quad(a, d, c, b)
    var m = matte(Vec3(color, color, color))
    m.specular_factor = 0
    m.subsurface_amount = share
    m.subsurface_color = Vec3(1, 1, 1)
    return gpu.add_mesh(mb^.finish(), gpu.add_material(m)).mesh_id


def middle(mut gpu: FlintAaaVulkanRenderer, mesh: Int, spp: Int, bounces: Int) raises -> Float64:
    _ = gpu.set_path_tracer(True, spp, bounces, aperture_fstop=0.0, focus_distance_m=5.0, shutter_seconds=0.0)
    gpu.pt_freeze_accum_reset = True
    for i in range(spp):
        gpu.pt_sample_index = i
        gpu.begin_frame(Vec3(0, 0, -6), Vec3(0, 0, 0), fov_y_deg=20.0)
        gpu.draw_instance(mesh, trs(Vec3(0, 0, 0), Quat(), Vec3(1, 1, 1)))
        assert_true(gpu.render_frame(), "render_frame")
    gpu.pt_freeze_accum_reset = False
    var px = gpu.readback_resolved_hdr()
    var sum: Float64 = 0
    for y in range(H // 2 - 20, H // 2 + 20):
        for x in range(W // 2 - 20, W // 2 + 20):
            sum += Float64(px[y * W + x].y)
    return sum / 1600


def check_leaves(mut gpu: FlintAaaVulkanRenderer) raises:
    gpu.sun_radiance = Vec3(0, 0, 0)
    _ = gpu.set_hdri_environment(uniform_sky(Vec3(1, 1, 1)), show_background=True)
    gpu.ibl_intensity = 1
    check("leaf_furnace", middle(gpu, sheet(gpu, 0.5, 1.0), 256, 4), 1.0, 0.03)
    var z = gpu.readback_path_depth()[H // 2 * W + W // 2]
    check("depth", Float64(z), 6.0 / 306.0, 1.0e-4)
    _ = gpu.set_hdri_environment(uniform_sky(Vec3(0, 0, 0)), show_background=True)
    gpu.ibl_intensity = 0
    gpu.sun_radiance = Vec3(3, 3, 3)
    gpu.sun_angular_radius = 0.005
    var half = sheet(gpu, 0.5, 0.98)
    gpu.sun_dir = Vec3(0, 0.6, -0.8)
    var front = middle(gpu, half, 256, 2)
    gpu.sun_dir = Vec3(0, 0.6, 0.8)
    var back = middle(gpu, half, 256, 2)
    check("leaf_backlit", back / front, 1.0, 0.05)
    check("leaf_opaque", middle(gpu, sheet(gpu, 0.0, 0.98), 64, 2) / front, 0.0, 0.001)


def check_many(mut gpu: FlintAaaVulkanRenderer) raises:
    var grey = gpu.add_material(matte(Vec3(0.5, 0.5, 0.5)))
    var ids = List[Int]()
    for i in range(600):
        var mb = MeshBuilder(base_color=0xFFFFFFFF, roughness=1.0, metallic=0.0)
        mb.add_ellipsoid(Vec3(0, 0, 0), Vec3(0.3, 0.3, 0.3), rings=6 + i % 40, segments=8 + i % 60)
        ids.append(gpu.add_mesh(mb^.finish(), grey).mesh_id)
    _ = gpu.set_path_tracer(True, 4, 2, aperture_fstop=0.0, focus_distance_m=5.0, shutter_seconds=0.0)
    gpu.sun_dir = Vec3(0, 0.6, -0.8)
    for _ in range(6):  # compaction happens over the first frames
        gpu.begin_frame(Vec3(0, 0, -6), Vec3(0, 0, 0), fov_y_deg=8.0)
        for i in range(40000):
            gpu.draw_instance(ids[i % 600], trs(Vec3(Float32(i % 200) - 100, -5 - Float32(i // 200), 40), Quat(), Vec3(1, 1, 1)))
        gpu.draw_instance(ids[599], trs(Vec3(0, 0, 0), Quat(), Vec3(3, 3, 3)))
        assert_true(gpu.render_frame(), "render_frame")
    var px = gpu.readback_resolved_hdr()
    print("last_of_many", px[H // 2 * W + W // 2].y)
    assert_true(px[H // 2 * W + W // 2].y > 0.05, "last_of_many")


def main() raises:
    var stage = Stage3D("pt_big_scenes", width=W, height=H, headless=True)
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
    check_leaves(gpu)
    check_many(gpu)
    stage.app.shutdown()
    print("[PASS] test_flint_v5_pt_big_scenes")
