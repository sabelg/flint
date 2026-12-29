from std.testing import assert_equal, assert_true
from flint.core.math import Vec2, Vec3
from flint.render.unrender_fit import UnrenderCamera, project_world_to_pixel
from flint.render.multiview_fit import PixelMatch, triangulate_landmark, fit_reference_camera


def main() raises:
    var cams = List[UnrenderCamera]()
    var obs = List[PixelMatch]()
    var pt = Vec3(0.35, 1.8, -2)
    for i in range(5):
        var cam = UnrenderCamera(1280, 720, 55, Vec3(Float32(i) - 2, 1.55, 4), 5, -2, 3)
        cams.append(cam)
        var px = project_world_to_pixel(cam, pt)[1]
        if i == 2:
            px.y += 72
        obs.append(PixelMatch(i, px))
    var fit = triangulate_landmark(cams, obs)
    assert_equal(len(fit.accepted), 4)
    assert_true(fit.errors_px[2] > 70)
    assert_true((fit.position - pt).length() < 0.0001)
    var flat: List[PixelMatch] = [PixelMatch(0, Vec2(640,360)), PixelMatch(1, Vec2(640,360))]
    assert_true(triangulate_landmark(cams, flat).reason != "")
    flat[0].xy.x = 540
    assert_true(triangulate_landmark(cams, flat).reason != "")
    flat[0].view = 1
    var rejected = False
    try:
        _ = triangulate_landmark(cams, flat)
    except:
        rejected = True
    assert_true(rejected)
    var anchors = List[Vec3]()
    var pixels = List[Vec2]()
    for i in range(8):
        var v = Vec3(Float32(i % 2)*2-1, Float32(i//2%2)+1, -Float32(i//4)*2)
        anchors.append(v)
        pixels.append(project_world_to_pixel(cams[2], v)[1])
    var init = cams[2]
    init.yaw_deg += 2
    init.eye.x += 0.13
    pixels[1].x += 60
    var solved = fit_reference_camera(init, anchors, pixels)
    assert_true((solved.eye - cams[2].eye).length() < 0.003)
    print("PASS triangulation, outlier, behind-camera, parallax, duplicates, robust pose")
