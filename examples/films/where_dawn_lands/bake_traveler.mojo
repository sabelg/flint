"""Rebuild the painted atlas and scenery from the two 1920x1080 reference frames.

Pass the directory of extracted frames and an existing output directory.
The contours are authored in source pixels for the two specific camera views.
The matching depth atlas uses the first 640 columns of each 960x540 depth
estimate, front followed by profile, at 128 codes per scene unit.
"""
from std.sys import argv
from flint.assets.image import decode_png, encode_png
from flint.platform.os import read_bytes, write_bytes
from flint.core.math import Vec2


def main() raises:
    var args = argv()
    if len(args) != 3:
        raise Error("Usage: bake_traveler FRAME_DIRECTORY OUTPUT_DIRECTORY")
    var root = String(args[1]) + "/"
    var dest = String(args[2]) + "/"
    var face: List[Vec2] = [
        Vec2(756, 317),
        Vec2(783, 255),
        Vec2(718, 246),
        Vec2(752, 178),
        Vec2(829, 137),
        Vec2(870, 83),
        Vec2(936, 46),
        Vec2(1143, 14),
        Vec2(1170, 264),
        Vec2(1113, 317),
        Vec2(1080, 355),
        Vec2(1079, 446),
        Vec2(1071, 474),
        Vec2(1094, 535),
        Vec2(1157, 591),
        Vec2(1195, 687),
        Vec2(1187, 751),
        Vec2(1244, 837),
        Vec2(1252, 946),
        Vec2(1237, 952),
        Vec2(1250, 1080),
        Vec2(478, 1080),
        Vec2(475, 1043),
        Vec2(521, 964),
        Vec2(569, 822),
        Vec2(536, 792),
        Vec2(412, 793),
        Vec2(389, 847),
        Vec2(394, 867),
        Vec2(293, 1016),
        Vec2(314, 1080),
        Vec2(173, 1080),
        Vec2(184, 1000),
        Vec2(232, 882),
        Vec2(273, 792),
        Vec2(228, 788),
        Vec2(205, 767),
        Vec2(190, 747),
        Vec2(154, 776),
        Vec2(67, 800),
        Vec2(89, 733),
        Vec2(108, 698),
        Vec2(98, 617),
        Vec2(110, 543),
        Vec2(179, 431),
        Vec2(213, 371),
        Vec2(282, 329),
        Vec2(414, 341),
        Vec2(507, 409),
        Vec2(580, 366),
        Vec2(549, 317),
        Vec2(512, 296),
        Vec2(515, 268),
        Vec2(564, 254),
        Vec2(577, 307),
        Vec2(606, 354),
        Vec2(701, 318),
    ]
    var side: List[Vec2] = [
        Vec2(732, 229),
        Vec2(707, 59),
        Vec2(1083, 0),
        Vec2(1116, 198),
        Vec2(1034, 292),
        Vec2(989, 325),
        Vec2(1001, 357),
        Vec2(986, 366),
        Vec2(944, 421),
        Vec2(926, 426),
        Vec2(881, 405),
        Vec2(840, 418),
        Vec2(879, 478),
        Vec2(857, 510),
        Vec2(874, 580),
        Vec2(888, 565),
        Vec2(909, 599),
        Vec2(947, 544),
        Vec2(955, 461),
        Vec2(965, 454),
        Vec2(976, 467),
        Vec2(969, 552),
        Vec2(1007, 464),
        Vec2(1022, 451),
        Vec2(1031, 462),
        Vec2(1025, 484),
        Vec2(998, 550),
        Vec2(1075, 499),
        Vec2(1089, 506),
        Vec2(1085, 519),
        Vec2(1024, 577),
        Vec2(1038, 581),
        Vec2(1095, 571),
        Vec2(1101, 581),
        Vec2(1092, 591),
        Vec2(1019, 614),
        Vec2(984, 661),
        Vec2(1019, 717),
        Vec2(919, 788),
        Vec2(969, 808),
        Vec2(1027, 860),
        Vec2(1047, 1080),
        Vec2(377, 1080),
        Vec2(384, 930),
        Vec2(456, 721),
        Vec2(341, 711),
        Vec2(265, 778),
        Vec2(186, 807),
        Vec2(92, 932),
        Vec2(0, 915),
        Vec2(0, 516),
        Vec2(117, 512),
        Vec2(193, 475),
        Vec2(338, 446),
        Vec2(469, 430),
        Vec2(516, 337),
        Vec2(399, 288),
        Vec2(417, 265),
        Vec2(488, 201),
        Vec2(551, 119),
        Vec2(599, 135),
        Vec2(613, 124),
        Vec2(629, 159),
        Vec2(698, 191),
    ]
    var atlas = List[UInt32](length=2560 * 1080, fill=0)
    for side_view in range(2):
        var name = "0212-profile" if side_view == 1 else "0136-face"
        var tex = decode_png(read_bytes(root + name + ".png"), 2048)
        if not tex.valid or tex.width != 1920 or tex.height != 1080:
            raise Error("Expected a 1920x1080 capture for " + name)
        var contour = side.copy() if side_view == 1 else face.copy()
        for y in range(1080):
            var inside = False
            var crossing = List[Bool](length=1280, fill=False)
            for k in range(len(contour)):
                var a = contour[k]
                var b = contour[(k + 1) % len(contour)]
                if (a.y > Float32(y)) != (b.y > Float32(y)):
                    var x = Int(a.x + (Float32(y) - a.y) * (b.x - a.x) / (b.y - a.y))
                    crossing[x] = not crossing[x]
            for x in range(1280):
                if crossing[x]:
                    inside = not inside
                if not inside:
                    continue
                var color = tex.pixels[y * 1920 + x]
                var red = Int((color >> 16) & 255)
                var green = Int((color >> 8) & 255)
                var blue = Int(color & 255)
                if y < 340 and red < blue + 7:
                    continue
                if y < 450 and x > 980 and blue > red + 6:
                    continue
                if (
                    side_view == 1
                    and y > 432
                    and y < 612
                    and x >= 890
                    and (blue > red or green < 84 and red > 150)
                ):
                    continue
                atlas[y * 2560 + side_view * 1280 + x] = color
    var png = encode_png(atlas, 2560, 1080, "Flint | traveler", alpha=True)
    if not write_bytes(dest + "traveler.png", png):
        raise Error("Could not bake UV maps")
    # A clear strip to the right of the actor supplies distant scenery.
    var env = List[UInt32]()
    var front = decode_png(read_bytes(root + "0136-face.png"), 2048)
    if not front.valid or front.width != 1920 or front.height != 1080:
        raise Error("Missing front capture")
    for y in range(1080):
        for x in range(1264, 1920):
            env.append(front.pixels[y * 1920 + x])
    var sky = encode_png(env, 656, 1080, "Flint | meadow")
    if not write_bytes(dest + "meadow.png", sky):
        raise Error("Could not bake distant scenery")
