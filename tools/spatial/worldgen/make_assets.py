"""Prepare the texture assets the generated twin uses and write their licence register.

Leaf sprigs are drawn here (no photograph of the property is used as a texture). Ground,
bark and sky come from CC0 Poly Haven sets that are downloaded once into a source folder
outside the repository; this tool resizes them and records where each came from.

    python make_assets.py <source folder> <output folder> [--leaf-rgb R G B] [--fetch]
"""
import argparse
import json
import math
import urllib.request
from pathlib import Path

import cv2
import numpy as np

POLYHAVEN = "https://dl.polyhaven.org/file/ph-assets"
TEXTURES = {  # output name -> Poly Haven asset
    "ground_dry": "withered_grass",
    "ground_green": "grass_ground",
    "soil": "red_laterite_soil_stones",
    "bark": "bark_brown_02",
}
SKY = "kloofendal_48d_partly_cloudy_puresky"  # sun about 48 degrees high, as on the site near midday in December
NEUTRAL = ("ground_dry", "ground_green", "soil")  # used as detail under a tint, so their own colour is removed


def fetch(source: Path):
    source.mkdir(parents=True, exist_ok=True)
    for asset in TEXTURES.values():
        for kind in ("diff", "nor_gl", "arm"):
            target = source / f"{asset}_{kind}_1k.jpg"
            if not target.exists():
                urllib.request.urlretrieve(f"{POLYHAVEN}/Textures/jpg/1k/{asset}/{asset}_{kind}_1k.jpg", target)
    target = source / f"{SKY}_1k.hdr"
    if not target.exists():
        urllib.request.urlretrieve(f"{POLYHAVEN}/HDRIs/hdr/1k/{SKY}_1k.hdr", target)
    target = source / f"{SKY}.jpg"
    if not target.exists():
        urllib.request.urlretrieve(f"{POLYHAVEN}/HDRIs/extra/Tonemapped%20JPG/{SKY}.jpg", target)


def leaf_outline(length, width, tip=0.75, n=40):
    """Elliptic leaf with a short pointed tip, base at the origin, pointing along +y."""
    t = np.linspace(0, 1, n)
    half = width * 0.5 * np.sin(np.pi * t ** tip) ** 0.85
    return np.concatenate([np.stack([half, t * length], 1), np.stack([-half, t * length], 1)[::-1]])


def draw_leaf(canvas, alpha, base, angle, length, width, rgb, rng, scale):
    """One leaf: blade split along the midrib (one half darker), veins and a soft gloss streak."""
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    pts = leaf_outline(length, width) @ rot.T + base
    mask = np.zeros(alpha.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(pts * scale).astype(np.int32)], 255, lineType=cv2.LINE_AA)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return
    local = (np.stack([xs, ys], 1) / scale - base) @ rot  # x across the blade, y along it
    side = np.where(local[:, 0] > 0, 1.0, 0.82)
    along = np.clip(local[:, 1] / length, 0, 1)
    shade = side * (0.86 + 0.2 * along) * rng.uniform(0.9, 1.1)
    vein = np.abs(((local[:, 1] + np.abs(local[:, 0]) * 0.9) / length * 9) % 1 - 0.5) < 0.06
    shade = np.where(vein, shade * 1.07, shade)
    gloss = np.exp(-((local[:, 0] / (width * 0.5) - 0.35) ** 2) * 14) * 0.16 * np.sin(np.pi * along)
    col = np.clip(np.array(rgb)[None, :] * shade[:, None] + 255 * gloss[:, None], 0, 255)
    midrib = np.abs(local[:, 0]) < width * 0.03
    col[midrib] = np.clip(col[midrib] * 1.25 + 12, 0, 255)
    a = mask[ys, xs].astype(np.float32)[:, None] / 255
    canvas[ys, xs] = canvas[ys, xs] * (1 - a) + col * a
    alpha[ys, xs] = np.maximum(alpha[ys, xs], mask[ys, xs])


def sprig(path, rgb, leaves, leaf_len, leaf_wid, seed, twig_rgb=(96, 108, 52), size=(512, 1024), flush=0.25, spread=1.0):
    """A shoot with alternate leaves. The base of the shoot is at the bottom centre of the image.

    Texture v runs from the base (v = 0, first image row after the flip below) to the tip.
    """
    rng = np.random.default_rng(seed)
    w, h = size
    k = 2  # supersampling
    canvas = np.zeros((h * k, w * k, 3), np.float32)
    canvas[:] = np.array(rgb) * 0.8  # colour under the transparent area, so mip maps do not fringe
    alpha = np.zeros((h * k, w * k), np.uint8)
    # twig: gentle curve from the base upwards, in unit coordinates (x 0..1, y 0..2)
    ts = np.linspace(0, 1, 60)
    bend = rng.uniform(-0.06, 0.06)
    twig = np.stack([0.5 + bend * np.sin(ts * 2.6), 0.03 + ts * 1.62], 1)
    scale = w * k
    for i in range(len(twig) - 1):
        thick = max(1, int(scale * 0.012 * (1 - 0.6 * ts[i])))
        cv2.line(canvas, tuple(np.round(twig[i] * scale).astype(int)), tuple(np.round(twig[i + 1] * scale).astype(int)), twig_rgb, thick, cv2.LINE_AA)
        cv2.line(alpha, tuple(np.round(twig[i] * scale).astype(int)), tuple(np.round(twig[i + 1] * scale).astype(int)), 255, thick, cv2.LINE_AA)
    for i in range(leaves):
        t = 0.1 + 0.88 * (i + rng.uniform(-0.2, 0.2)) / max(1, leaves - 1)
        t = min(max(t, 0.05), 1.0)
        base = twig[min(len(twig) - 1, int(t * (len(twig) - 1)))]
        side = 1 if i % 2 else -1
        tip_leaf = i == leaves - 1
        angle = (0 if tip_leaf else -side * spread * rng.uniform(0.75, 1.15)) + rng.uniform(-0.12, 0.12)
        size_f = rng.uniform(0.78, 1.08) * (0.72 + 0.28 * math.sin(math.pi * min(1, t * 1.05)))
        young = t > 1 - flush
        col = np.array(rgb, np.float32) * rng.uniform(0.86, 1.12)
        if young:  # new flush is lighter and yellower
            col = col * np.array([1.28, 1.2, 0.9]) + np.array([18, 22, 0])
        draw_leaf(canvas, alpha, base, angle, leaf_len * size_f, leaf_wid * size_f, np.clip(col, 0, 255), rng, scale)
    canvas = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
    rgba = np.dstack([np.clip(canvas, 0, 255).astype(np.uint8)[:, :, ::-1], alpha])  # BGR + A for OpenCV
    cv2.imwrite(str(path), rgba)


def tufts(path, seed, size=1024):
    """A 2 x 2 atlas of grass tufts drawn as blades fanning from a base (bottom of each cell)."""
    rng = np.random.default_rng(seed)
    k = 2
    canvas = np.zeros((size * k, size * k, 3), np.float32)
    canvas[:] = (150, 150, 150)
    alpha = np.zeros((size * k, size * k), np.uint8)
    cell = size * k // 2
    for cy in range(2):
        for cx in range(2):
            ox, oy = cx * cell + cell // 2, (cy + 1) * cell - 6
            blades = rng.integers(70, 110)
            for _ in range(blades):
                ang = rng.normal(0, 0.34)
                length = cell * rng.uniform(0.22, 0.93) * (1 - 0.35 * min(1.0, abs(ang)))
                curve = rng.normal(0, 0.35)
                x0 = ox + rng.normal(0, cell * 0.17)
                pts = []
                for t in np.linspace(0, 1, 9):
                    a = ang + curve * t
                    pts.append((x0 + math.sin(a) * length * t, oy - math.cos(a) * length * t))
                g = rng.uniform(150, 235)
                for i in range(8):
                    width = max(2, int(cell * 0.009 * (1 - i / 8) + 1))
                    shade = g * (0.62 + 0.38 * i / 8)
                    p, q = (int(pts[i][0]), int(pts[i][1])), (int(pts[i + 1][0]), int(pts[i + 1][1]))
                    cv2.line(canvas, p, q, (shade, shade, shade), width, cv2.LINE_AA)
                    cv2.line(alpha, p, q, 255, width, cv2.LINE_AA)
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, (size, size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), np.dstack([np.clip(canvas, 0, 255).astype(np.uint8), alpha]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--leaf-rgb", type=int, nargs=3, default=[72, 124, 44], help="leaf colour, taken from the scene evidence")
    ap.add_argument("--canopy-rgb", type=int, nargs=3, default=[58, 96, 40])
    ap.add_argument("--sun-bearing", type=float, default=160, help="compass bearing of the sun, degrees")
    ap.add_argument("--sun-limit", type=float, default=24, help="largest radiance kept in the environment map")
    ap.add_argument("--fetch", action="store_true", help="download missing source textures (about 17 MB)")
    args = ap.parse_args()
    if args.fetch:
        fetch(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    register = []
    for name, asset in TEXTURES.items():
        for kind, suffix, quality in (("diff", "", 86), ("nor_gl", "-normal", 84)):
            image = cv2.imread(str(args.source / f"{asset}_{kind}_1k.jpg"))
            if kind == "diff" and name in NEUTRAL:
                # Keep the texture's detail, drop its hue and bring its mean to a light grey: the colour comes from the site.
                linear = (image.astype(np.float32) / 255) ** 2.2
                linear = linear / linear.reshape(-1, 3).mean(0)
                grey = linear.mean(2, keepdims=True)
                linear = np.clip(grey ** 1.5 * (0.6 + 0.4 * linear / np.maximum(grey, 1e-4)), 0, None)  # more relief, a little of its own hue
                linear = linear / linear.reshape(-1, 3).mean(0) * 0.55
                image = np.clip(linear ** (1 / 2.2) * 255, 0, 255).astype(np.uint8)
            cv2.imwrite(str(args.out / f"{name}{suffix}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        register.append({"files": [f"{name}.jpg", f"{name}-normal.jpg"], "source": f"https://polyhaven.com/a/{asset}", "author": "Poly Haven", "licence": "CC0 1.0", "change": "1k maps recompressed"})
    # Sky: turn the panorama so its sun stands at the wanted compass bearing, limit the sun disc (the scene has its
    # own sun light) and keep a sharp display copy; the sun's direction goes to the world compiler.
    hdr = cv2.imread(str(args.source / f"{SKY}_1k.hdr"), cv2.IMREAD_UNCHANGED)
    soft = cv2.GaussianBlur(hdr.sum(2), (0, 0), 3)
    row, col = np.unravel_index(soft.argmax(), soft.shape)
    elevation = 90 - 180 * (row + 0.5) / hdr.shape[0]
    bearing = math.radians(args.sun_bearing)
    wanted = math.atan2(math.cos(bearing), math.sin(bearing)) / (2 * math.pi) + 0.5  # x east, z north; u as flint samples it
    shift = int(round(wanted * hdr.shape[1] - (col + 0.5)))
    cv2.imwrite(str(args.out / "sky.hdr"), np.minimum(np.roll(hdr, shift, axis=1), args.sun_limit))
    display = cv2.imread(str(args.source / f"{SKY}.jpg"))
    display = cv2.resize(display, (4096, 2048), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(args.out / "sky.jpg"), np.roll(display, int(round(shift * 4096 / hdr.shape[1])), axis=1), [cv2.IMWRITE_JPEG_QUALITY, 86])
    (args.out / "sky.json").write_text(json.dumps({"sun_bearing_deg": args.sun_bearing, "sun_elevation_deg": round(float(elevation), 1), "sun_azimuth_stage_deg": round(args.sun_bearing, 1)}) + "\n")
    register.append({"files": ["sky.hdr", "sky.jpg"], "source": f"https://polyhaven.com/a/{SKY}", "author": "Poly Haven", "licence": "CC0 1.0", "change": "1k HDR and tonemapped JPG turned so the sun stands at the site bearing; sun disc limited; JPG resized to 4096 x 2048"})
    sprig(args.out / "citrus-sprig.png", args.leaf_rgb, leaves=7, leaf_len=0.5, leaf_wid=0.25, seed=5)
    sprig(args.out / "broadleaf-sprig.png", args.canopy_rgb, leaves=13, leaf_len=0.3, leaf_wid=0.15, seed=9, twig_rgb=(92, 78, 54), flush=0.1, spread=0.9)
    tufts(args.out / "tufts.png", seed=3)
    register.append({"files": ["citrus-sprig.png", "broadleaf-sprig.png", "tufts.png"], "source": "drawn by tools/spatial/worldgen/make_assets.py", "author": "Flint Spatial", "licence": "project", "change": f"leaf colour {args.leaf_rgb} and canopy colour {args.canopy_rgb} sampled from the site photographs' masks"})
    (args.out / "ASSETS.json").write_text(json.dumps(register, indent=1) + "\n")
    print(f"{args.out}: {len(register)} asset groups")


if __name__ == "__main__":
    main()
