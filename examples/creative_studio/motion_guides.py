"""Render the two LTX motion storyboards used by the Creative Studio example."""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image


def unit(v):
    return v / np.linalg.norm(v)


def cup_distance(u, v, a):
    """Hollow ceramic cylinder and an elliptical loop handle."""
    r = np.hypot(u, v)
    outer = np.maximum(r - 0.62, np.abs(a) - 0.69)
    body = np.maximum(outer, -np.maximum(r - 0.53, -a - 0.57))
    handle = np.hypot((np.hypot((u - .68) / .44, a / .51) - 1) * .44, v) - .091
    return np.minimum(body, handle)


def pose(kind, f):
    if kind == "ball":
        hit = .52
        y = .42 + (2.25 * (1 - (f / hit) ** 2) if f < hit else
                   1.65 * (1 - ((f - .87) / (.87 - hit)) ** 2))
        return np.array([-2.05 + 3.85 * f, y, 0]), 0
    angle = math.pi / 2 - 4.65 * f
    # The projecting handle lifts the body as it crosses the tabletop.
    height = max(.62, -(.68 * math.sin(angle) - .44 * abs(math.sin(angle))) + .091)
    return np.array([-1.65 + .62 * 4.65 * f, height, 0]), angle


def render(kind, width, height, fraction):
    center, angle = pose(kind, fraction)
    scale = 6.35
    right = np.array([1., 0., 0.])
    up = unit(np.array([0., 1., -.19]))
    direction = np.cross(up, right)
    sx, sy = np.meshgrid((np.arange(width) + .5) / width - .5,
                         .5 - (np.arange(height) + .5) / height)
    origin = ((np.array([0., 1.4, 0.]) - 7 * direction) +
              sx[..., None] * scale * right + sy[..., None] * scale * height / width * up)
    floor_t = -origin[..., 1] / direction[1]
    floor = origin + floor_t[..., None] * direction
    x, z = floor[..., 0], floor[..., 2]
    if kind == "rolling":
        grain = .023 * np.sin(24 * z + 1.8 * np.sin(.8 * x) + .7 * np.sin(3 * z))
        grain += .013 * np.sin(67 * z + 2 * np.sin(.7 * x + z))
        tone = .96 + grain + .028 * np.cos(3.8 * z)
        base = np.array([.76, .60, .44])
    else:
        tone = .92 + .07 * np.tanh(-.13 * z)
        base = np.array([.75, .81, .85])
    shadow = np.exp(-((x-center[0]-.12)**2 / .63 + (z-.14)**2 / .55))
    tone *= 1 - shadow * (.26 if kind == "rolling" else .3 / (1 + center[1]))
    rgb = tone[..., None] * base
    axial = unit(np.array([.84, 0., 1.]))
    across = np.array([axial[2], 0., -axial[0]])
    radial = across * np.cos(angle) + np.array([0., np.sin(angle), 0.])
    tangent = -across * np.sin(angle) + np.array([0., np.cos(angle), 0.])

    def coords(p):
        q = p - center
        return q @ radial, q @ tangent, q @ axial

    def distance(p):
        return (np.linalg.norm(p - center, axis=-1) - .42 if kind == "ball"
                else cup_distance(*coords(p)))

    # Intersect a conservative sphere before marching the small object region.
    q = origin - center
    b = q @ direction
    disc = b*b - (q*q).sum(axis=-1) + 1.52**2
    mask = disc >= 0
    ray = origin[mask]
    start = -b[mask] - np.sqrt(disc[mask])
    t = start.copy()
    for _ in range(110):
        active = (t <= start + 3.04) & (t < floor_t[mask])
        if not active.any():
            break
        d = distance(ray[active] + t[active, None] * direction)
        step = np.maximum(d * .90, 0)
        if (step < .0005).all():
            break
        t[active] += step
    p = ray + t[:, None] * direction
    hit = (distance(p) < .003) & (t < floor_t[mask])
    p = p[hit]
    eps = np.eye(3) * .001
    normal = np.stack([distance(p+e) - distance(p-e) for e in eps], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), .00001)
    light = unit(np.array([-.58, .72, .74]))
    shade = .48 + .49 * np.maximum(normal @ light, 0)
    spec = np.maximum(normal @ unit(light - direction), 0) ** 42
    material = np.tile([.90, .14, .09] if kind == "ball" else [.10, .31, .64], (len(p), 1))
    if kind == "rolling":
        u, v, a = coords(p)
        # A single pale stripe makes the angle of the round lip observable.
        radius = np.hypot(u, v)
        rim = (a > .665) & (radius >= .525) & (radius <= .63)
        inner = (radius < .545) & (a < .667)
        material[rim] = [.53, .73, .88]
        shade[inner] *= .27 + .5 * np.clip((a[inner] + .57) / 1.24, 0, 1)
        index = (u > .47) & (np.abs(v) < .115) & (radius < .627) & (a > -.58)
        material[index] = [.96, .84, .56]
    result = rgb[mask]
    result[hit] = material * shade[:, None] + spec[:, None] * .34
    rgb[mask] = result
    return Image.fromarray((np.clip(rgb, 0, 1) * 255 + .5).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=33)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=192)
    args = parser.parse_args()
    if args.frames < 9 or args.frames > 65 or (args.frames - 1) % 8:
        parser.error("Use 8n+1 frames from 9 to 65")
    if any(n % 32 or not 64 <= n <= 512 for n in (args.width, args.height)):
        parser.error("Use dimensions divisible by 32 from 64 to 512")
    args.output.mkdir(parents=True, exist_ok=True)
    cols = math.ceil(math.sqrt(args.frames))
    for kind in ("rolling", "ball"):
        sheet = Image.new("RGB", (cols * args.width, math.ceil(args.frames / cols) * args.height))
        for f in range(args.frames):
            image = render(kind, args.width * 2, args.height * 2, f / (args.frames - 1))
            image = image.resize((args.width, args.height), Image.Resampling.LANCZOS)
            sheet.paste(image, (f % cols * args.width, f // cols * args.height))
        sheet.save(args.output / (kind + "-guide.png"))


if __name__ == "__main__":
    main()
