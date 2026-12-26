"""Flint's path tracer against Prisma's, on the same Studio scenes, and GNM heads in a stage.

    build/test-prisma-stage [--max] [--images DIR] [--measure]

The two tracers share the scene file and nothing else: Prisma walks its own BVH on MAX or the CPU, Flint uses Vulkan ray
queries. Prisma's per-sample cap is off, so both estimate the same light. Prisma spends bounces on glass surfaces and
Flint does not, so the scene allows 32. Two more choices keep the comparison exact:
  - no sky: Prisma's area lights hide the sky behind them, Flint's do not (test_flint_v5_pt_optics.mojo covers skies)
  - smooth metal: Prisma's single-scattering GGX loses 10% at roughness 0.42 and 58% at 1, Flint's compensates
"""
from std.collections import List
from std.math import abs, max, min
from std.sys import argv
from std.testing import assert_equal, assert_true
from flint.assets.image import write_png
from flint.core.json import JsonDocument
from flint.core.math import Vec3
from flint.ml.gnm_shape import EXPR_SURPRISE, ExpressionSampler, GnmHeadModel
from flint.sketch.gnm_stage import GnmLook, GnmStageHead, gnm_part_meshes
from flint.platform.os import env_flag, read_bytes
from flint.prisma.accel import pack_scene
from flint.prisma.render import average, channel, render
from flint.prisma.stage_scene import StudioView, add_studio
from flint.prisma.studio import Studio, parse
from flint.render.render_world import ScalableRenderer
from flint.sketch import Stage3D

comptime W: Int = 128
comptime PHOTO = """{"gain":0,"floor":[0.38,0.36,0.35],"floor_radius":10000,"floor_rough":0.6,"bounces":32,"clamp":0,
"lights":[{"pos":[-430,440,280],"target":[0,60,0],"size":[320,510],"radiance":[4.5,4.3,4]},
{"pos":[340,270,-310],"target":[0,60,0],"size":[155,480],"radiance":[3.3,3.45,3.6]}]}"""


def scene(material: String) -> String:
    return (
        '{"version":1,"camera":{"eye":[90,190,420],"target":[0,45,0],"fov":26},"materials":{"m":'
        + material
        + '},"parts":{"ball":{"shape":"sphere","radius":50,"sides":128,"material":"m","pos":[-45,50.5,0]},'
        + '"block":{"shape":"box","size":[70,70,70],"corner":6,"bevel":3,"material":"m","pos":[52,35.5,-20],"rot":[0,28,0]}}}'
    )


def shapes(material: String) raises -> JsonDocument:
    return parse(scene(material))


def flint_image(mut stage: Stage3D, view: StudioView, spp: Int) raises -> List[Vec3]:
    assert_true(
        stage.set_path_tracer(
            True, spp, view.bounces, aperture_fstop=view.f_stop, focus_distance_m=view.focus, shutter_seconds=0
        )
    )
    var shot = stage.capture_pixels()
    assert_true(shot[0], "Flint capture failed")
    var renderer = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    return renderer.value()[unsafe_offset=0].gpu_slot[0].readback_resolved_hdr()


def save(folder: String, name: String, image: List[Vec3], w: Int, gain: Float32) raises:
    if folder == "":
        return
    var pixels = List[UInt32](capacity=len(image))
    for v in image:
        var c = v * gain
        pixels.append(0xFF000000 | (channel(c.x, True) << 16) | (channel(c.y, True) << 8) | channel(c.z, True))
    assert_true(write_png(folder + "/" + name + ".png", pixels, w, len(image) // w))


def blocks(image: List[Vec3]) -> List[Vec3]:
    """8 x 8 means, so noise and single-pixel edges do not decide the comparison."""
    var out = List[Vec3](length=(W // 8) * (W // 8), fill=Vec3())
    for y in range(W):
        for x in range(W):
            var i = (y // 8) * (W // 8) + x // 8
            out[i] = out[i] + image[y * W + x] * (1.0 / 64)
    return out^


def compare(name: String, a: List[Vec3], b: List[Vec3], tolerance: Float32, measure: Bool) raises:
    var p = blocks(a)
    var q = blocks(b)
    var error: Float32 = 0
    var total: Float32 = 0
    var bias: Float32 = 0
    for i in range(len(p)):
        var d = q[i] - p[i]
        error += abs(d.x) + abs(d.y) + abs(d.z)
        bias += d.x + d.y + d.z
        total += p[i].x + p[i].y + p[i].z
    print(name, " block difference", error / total, " brightness", 1 + bias / total)
    assert_true(measure or error / total < tolerance, name + " differs from Prisma")


def stage_for(name: String, w: Int) raises -> Stage3D:
    var stage = Stage3D(name, width=w, height=w, headless=True)
    var renderer = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    if stage.uses_vulkan() and renderer:
        ref gpu = renderer.value()[unsafe_offset=0].gpu_slot[0]
        gpu.enable_auto_exposure = False
    stage.sun(0, 45, Vec3(1, 1, 1), 0)
    return stage^


def ray_tracing(mut stage: Stage3D) -> Bool:
    var renderer = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    return stage.uses_vulkan() and Bool(renderer) and renderer.value()[unsafe_offset=0].gpu_slot[0].vk.has_ray_query


def test_against_prisma(max_gpu: Bool, folder: String, measure: Bool) raises:
    var names = ["matte", "satin_metal", "glass", "amber_glass"]
    var materials = [
        String('{"color":[0.62,0.3,0.18],"metal":0,"rough":0.8}'),
        String('{"color":[0.83,0.46,0.144],"metal":1,"rough":0.2}'),
        String('{"color":[1,1,1],"metal":0,"rough":0,"ior":1.5}'),
        String('{"color":[0.6,0.2,0.02],"metal":0,"rough":0,"ior":1.5}'),
    ]
    var limits: List[Float32] = [0.015, 0.03, 0.03, 0.03]
    var photo = parse(PHOTO)
    for i in range(len(names)):
        var stage = stage_for("prisma_" + names[i], W)
        if not ray_tracing(stage):
            stage.app.shutdown()
            assert_true(not env_flag("FLINT_REQUIRE_GPU"), "Cross-check needs Vulkan ray queries")
            print("[SKIP] no Vulkan ray queries")
            return
        var view = add_studio(stage, shapes(materials[i]), photo, "build/prisma-sky.hdr")
        var ours = flint_image(stage, view, 1024)
        stage.app.shutdown()
        var studio = Studio(shapes(materials[i]))
        var theirs = average(render(pack_scene(studio.scene, studio.tree, photo), W, 4096, gpu=max_gpu), W, 4096)
        save(folder, names[i] + "_flint", ours, W, view.exposure)
        save(folder, names[i] + "_prisma", theirs, W, view.exposure)
        compare(names[i], theirs, ours, limits[i], measure)


def test_stage_sky_sampling(measure: Bool) raises:
    """One bounce sees the sky only by sampling it, so a missing table shows up as a black floor."""
    var text = String(PHOTO).replace('"gain":0', '"gain":5').replace("4.5,4.3,4", "0,0,0").replace("3.3,3.45,3.6", "0,0,0")
    var stage = stage_for("prisma_sky", W)
    if not ray_tracing(stage):
        stage.app.shutdown()
        return
    var view = add_studio(
        stage, shapes('{"color":[0.62,0.3,0.18],"metal":0,"rough":0.8}'), parse(text), "build/prisma-sky.hdr"
    )
    var corner = List[Float32]()
    for bounces in [1, 8]:
        view.bounces = bounces
        var image = flint_image(stage, view, 256)
        var mean: Float32 = 0
        for y in range(W - 12, W - 4):
            for x in range(4, 12):
                mean += image[y * W + x].y / 64
        corner.append(mean)
    stage.app.shutdown()
    print("stage sky, floor corner: one bounce", corner[0], " eight", corner[1])
    assert_true(measure or (corner[0] > 0.85 * corner[1] and corner[0] < 1.01 * corner[1]), "Stage sky sampling is off")


def test_gnm_head(folder: String) raises:
    var model = GnmHeadModel.create_synthetic(rings=96, sectors=128, identity_dim=16, expression_dim=16)
    var meshes = gnm_part_meshes(model, model.template_vertex_positions)
    var triangles = 0
    for m in meshes:
        triangles += len(m.indices) // 3
    assert_equal(len(meshes), 7)
    assert_equal(triangles, model.num_triangles())
    var stage = stage_for("gnm_stage", 256)
    var head = GnmStageHead(stage, model, GnmLook(), scale=10)
    _ = stage.area_light(Vec3(-3, 3, 4), Vec3(0, 0, 0), 2, 3, Vec3(1, 0.95, 0.9), 8)
    _ = stage.area_light(Vec3(4, 1, 1), Vec3(0, 0, 0), 1, 3, Vec3(0.8, 0.9, 1), 6)
    stage.set_camera(Vec3(0.6, 0.1, 4), Vec3(0, -0.05, 0), 38)
    var view = StudioView(Vec3(), Vec3(), 0, 1, 0, 4, 6, List[Int]())
    if not ray_tracing(stage):
        stage.app.shutdown()
        return
    var neutral = flint_image(stage, view, 64)
    save(folder, "gnm_neutral", neutral, 256, 1)
    _ = model.init_gpu(max_batch=1)
    var expression = ExpressionSampler.create_synthetic(16).sample_expression(EXPR_SURPRISE, 7)
    var turned = List[Float32](length=model.num_joints * 3, fill=0)
    turned[7] = 0.5  # head joint, about y
    head.pose(stage, model, List[Float32](length=16, fill=0), expression, turned)
    var posed = flint_image(stage, view, 64)
    save(folder, "gnm_posed", posed, 256, 1)
    stage.app.shutdown()
    var moved: Float32 = 0
    var lit: Float32 = 0
    for i in range(len(posed)):
        moved += abs(posed[i].y - neutral[i].y)
        lit += neutral[i].y
    print("gnm lit", lit / Float32(len(posed)), " moved", moved / lit)
    assert_true(lit > 0 and moved / lit > 0.02, "The posed head must differ from the neutral head")


def main() raises:
    var max_gpu = False
    var measure = False
    var folder = String()
    var args = argv()
    for i in range(1, len(args)):
        max_gpu = max_gpu or args[i] == "--max"
        measure = measure or args[i] == "--measure"
        if args[i] == "--images" and i + 1 < len(args):
            folder = String(args[i + 1])
    test_against_prisma(max_gpu, folder, measure)
    test_stage_sky_sampling(measure)
    test_gnm_head(folder)
    print("[PASS] test_flint_v5_prisma_stage")
