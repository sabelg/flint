"""Short, depth-aware strokes follow the local luminance contour."""
from std.math import min, max, abs, sqrt, sin, cos
from flint.core.math import Vec3
from flint.procedural.noise import simplex2d
from main import Scene, ease, mix, rnd


def gouache(mut sc: Scene):
    var pixels = sc.color.copy()
    var w = sc.w
    var span = max(1, w // 640)
    var luma = Vec3(0.30, 0.59, 0.11)
    for y in range(2 * span, sc.h - 2 * span):
        for x in range(2 * span, w - 2 * span):
            var k = y * w + x
            var gx = (pixels[k + span] - pixels[k - span]).dot(luma)
            var gy = (pixels[k + w * span] - pixels[k - w * span]).dot(luma)
            var slope = abs(gx) + abs(gy)
            var step = 1 if abs(gy) > abs(gx) else w
            if min(abs(gx), abs(gy)) > 0.48 * max(abs(gx), abs(gy)):
                step = w + Int(1 if gx * gy < 0 else -1)
            var stroke = (pixels[k - step * span] + pixels[k + step * span]) * 0.32 + (
                pixels[k - 2 * step * span] + pixels[k + 2 * step * span]
            ) * 0.18
            var c = pixels[k]
            var contrast = abs((stroke - c).dot(luma))
            var amt = 0.53 * ease(46, 7, contrast)
            var result = mix(c, stroke, amt)
            var pigment = result.dot(luma)
            var shadow = ease(114, 32, pigment)
            var paper = ease(137, 226, pigment)
            var fibre = simplex2d(Float32(x) * 0.036 + Float32(y) * 0.059, Float32(y) * 0.12)
            var tone = 1 + 0.029 * fibre - 0.041 * ease(18, 88, slope)
            sc.color[k] = result * tone + Vec3(3, 1, 4) * shadow + Vec3(3, 2, -1) * paper
