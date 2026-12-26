from std.sys import argv
from std.math import sin, cos, sqrt, min, max, abs
from flint.assets.glb_native import load_native_glb
from flint.assets.image import encode_png
from flint.platform.os import write_bytes
from flint.core.math import Vec3, Mat4
from main import Scene, traveler, heart, ease, mix, TAU, rnd, pigment, turn, height
from skeleton import FRAMES, BONES, slide, pulse
from shots import poppy_closeup, camera_cut, guardian_time, orb_center, paint, flecks, wash
from flint.assets.image import decode_png
from flint.platform.os import read_bytes
from landscape import landscape, foreground
from gouache import gouache
from capture import measurements
from correspondence import track_camera, calibration, adjust_camera
from performance import local, look, pose, joint, actor


def review(mut sc: Scene, frame: Int, world: List[Mat4]):
    var root = joint(world, 0)
    var angle = TAU * Float32(frame) / 144
    var target = root + Vec3(0, 0.065, 0)
    var distance = Float32(3.8)
    if frame >= 144:
        target = joint(world, 4) + Vec3(0, 0.09, 0)
        distance = 1.34
    look(sc, target + local(Vec3(cos(angle) * distance, 0.02, -sin(angle) * distance)), target, 35)
    for y in range(sc.h):
        var ink = mix(Vec3(38, 54, 73), Vec3(174, 169, 141), Float32(y) / Float32(sc.h))
        for x in range(sc.w):
            sc.color[y * sc.w + x] = ink
    for i in range(32):
        var a = Float32(i) * TAU / 32
        var b = Float32(i + 1) * TAU / 32
        var o = Vec3(root.x, traveler().y, root.z)
        sc.tri(
            o, o + Vec3(cos(a), 0, sin(a)) * 0.83, o + Vec3(cos(b), 0, sin(b)) * 0.83, Vec3(98, 95, 80)
        )


def main() raises:
    var args = argv()
    if len(args) != 7 and len(args) != 8:
        raise Error("film TRAVELER.glb START END WIDTH OUTPUT_DIR film|orbit [FIT.txt]")
    var model = load_native_glb(String(args[1]))
    var start = Int(String(args[2]))
    var end = Int(String(args[3]))
    var width = Int(String(args[4]))
    var orbit = String(args[6]) == "orbit"
    if not orbit and String(args[6]) != "film":
        raise Error("Expected film or orbit")
    if (
        len(model.skins) != 1
        or len(model.skins[0].joints) != BONES
        or len(model.animations) != 1
        or start < 0
        or end > FRAMES
        or start >= end
        or width < 160
        or width % 16 != 0
    ):
        raise Error("Invalid rig or render range")
    var surprised = decode_png(read_bytes("examples/films/where_dawn_lands/surprise.png"), 2048)
    var anxious = decode_png(read_bytes("examples/films/where_dawn_lands/worried.png"), 2048)
    if (
        surprised.width != 440
        or surprised.height != 500
        or anxious.width != 680
        or anxious.height != 680
    ):
        raise Error("Invalid portrait maps")
    var controls = measurements()
    var fit = calibration(String(args[7])) if len(args) == 8 else calibration()
    for frame in range(start, end):
        var t = Float32(frame) / 24
        if orbit:
            t = 0.54 + 0.67 * t if frame < 144 else 5.47 + 0.042 * (t - 6)
        var world = pose(model, t)
        var scene = Scene(width, t)
        if orbit:
            review(scene, frame, world)
            actor(scene, model, world, surprised, anxious)
        else:
            var orb = orb_center(t, world)
            var focus = camera_cut(scene, t, world, orb)
            var gt = guardian_time(t)
            var core = heart(gt)
            scene.dawn = ease(35, 37, t)
            track_camera(scene, world, controls, frame)
            adjust_camera(scene, fit, frame)
            landscape(scene)
            if not ((t >= 4.625 and t < 11.625) or (t >= 36.209 and t < 38.209)):
                if t >= 3.625 and t < 4.625:
                    poppy_closeup(scene, t, focus)
                if t < 34.47:
                    var slam = (
                        pulse(0.74, 1.46, 2.29, 3.39, t)
                        + pulse(10.87, 11.78, 12.65, 13.51, t)
                        + pulse(18.5, 19.47, 20.11, 21.01, t)
                    )
                    var arms = 0.34 + 0.63 * ease(21.71, 26.18, t) - 0.24 * ease(31.8, 34.13, t)
                    var eye = scene.eye
                    if t < 2.667:
                        var far = 1 - ease(0.47, 1.44, t)
                        scene.eye = eye - local(
                            Vec3(
                                13 * far,
                                -1.21 * far + 2.64 * pulse(0.54, 1.02, 1.17, 1.52, t),
                                -0.77 * far,
                            )
                        )
                    scene.guardian(core - Vec3(0, 1.4 * slam, 0), arms, ease(31.04, 33.7, t), gt, slam)
                    scene.eye = eye
            if t >= 38.209:
                var foot = (joint(world, 8) + joint(world, 31)) * 0.5
                foot.y -= 0.077
                for layer in range(5):
                    var scale = Float32(layer) * 0.045
                    var ink = Vec3(103, 96, 37) * (1 - 0.084 * Float32(layer))
                    scene.oval(
                        foot - local(Vec3(0.26, 0.015, 0)),
                        Vec3(0.63 - scale, 0.016 + scale * 0.057, 0.33 - scale),
                        ink,
                    )
            actor(scene, model, world, surprised, anxious)
            flecks(scene, t)
            wash(scene, t)
            if t >= 20.28 and t < 22.48:
                var rise = pulse(20.28, 20.85, 20.95, 21.98, t)
                for y in range(scene.h):
                    var v = Float32(y) / Float32(scene.h)
                    for x in range(scene.w):
                        var k = y * scene.w + x
                        if scene.depth[k] < 0.01:
                            var u = Float32(x) / Float32(scene.w)
                            var edge = 0.45 * rise - v - 0.96 * (u - 0.5) * (u - 0.5)
                            var a = ease(0, 0.15, edge + 0.017 * cos(31 * u) + 0.02 * sin(68 * u))
                            scene.color[k] = mix(
                                scene.color[k], Vec3(31, 65, 151) + Vec3(86, 87, 91) * v, a
                            )
            paint(scene, t, orb)
            if t >= 7.625 and t < 9.625:
                foreground(scene, t, focus)
            scene.rack(focus, Float32(0.0058 if t < 38.2 else 0.002))
        gouache(scene)
        var pixels = scene.finish()
        var png = encode_png(pixels, scene.w, scene.h, "Flint | Where Dawn Lands")
        if not write_bytes(String(args[5]) + "/" + String(frame) + ".png", png):
            raise Error("Frame write failed")
