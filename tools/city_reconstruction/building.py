"""Editable architectural recipes and deterministic placement of their semantic parts."""

import math
import re

BASE = {
    "spacing": 3.6,
    "glazing": 0.55,
    "sill": 0.28,
    "head": 0.81,
    "depth": 0.20,
    "trim": 0.08,
    "wall": "#bcab91",
    "frame": "#665641",
    "glass": "#608897",
    "ornaments": [],
}
BOUNDS = {
    "spacing": (1.5, 12),
    "glazing": (0.18, 0.82),
    "sill": (0.12, 0.48),
    "head": (0.60, 0.92),
    "depth": (0.09, 0.55),
    "trim": (0.025, 0.17),
}


def number(n, lo, hi, label):
    if type(n) not in (int, float) or not math.isfinite(n) or not lo <= n <= hi:
        raise ValueError(f"{label} must be between {lo} and {hi}")
    return n


def color(s):
    if not isinstance(s, str) or not re.fullmatch("#[0-9a-fA-F]{6}", s):
        raise ValueError("expected #rrggbb material")
    return 0xFF000000 | int(s[1:], 16)


def style(params):
    if not isinstance(params, dict) or set(params) - BASE.keys():
        raise ValueError("unknown facade parameters")
    value = {**BASE, **params}
    for k, (lo, hi) in BOUNDS.items():
        number(value[k], lo, hi, k)
    for k in ("wall", "glass", "frame"):
        color(value[k])
    ornaments = value["ornaments"]
    if not isinstance(ornaments, list) or len(ornaments) > 12:
        raise ValueError("expected up to 12 ornament shapes per bay")
    seen = set()
    for o in ornaments:
        if (
            set(o) - {"profile"} != {"name", "u", "v", "width", "height", "projection"}
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", o["name"])
            or o["name"] in seen
        ):
            raise ValueError(
                "ornaments need unique names and normalized bay coordinates"
            )
        seen.add(o["name"])
        if "profile" in o:
            loops = o["profile"]
            if not isinstance(loops, list) or not 1 <= len(loops) <= 16:
                raise ValueError("invalid ornament profile")
            for loop in loops:
                if not 3 <= len(loop) <= 256 or abs(area(loop)) < 0.0001:
                    raise ValueError("degenerate ornament profile")
                for pt in loop:
                    if len(pt) != 2:
                        raise ValueError("profile requires XY points")
                    for coord in pt:
                        number(coord, -0.5, 0.5, "normalized profile coordinate")
        for key in ("width", "height", "u", "v"):
            number(o[key], 0.005, 1, key)
        number(o["projection"], 0.02, 1.2, "projection")
        if not (
            o["width"] / 2 <= o["u"] <= 1 - o["width"] / 2
            and o["height"] / 2 <= o["v"] <= 1 - o["height"] / 2
        ):
            raise ValueError("ornament extends outside bay")
    return value


def area(points):
    return (
        sum(x * v - u * z for (x, z), (u, v) in zip(points, points[1:] + points[:1]))
        * 0.5
    )


def compile_building(spec, recipe):
    if not isinstance(recipe, dict) or set(recipe) - {
        "facade",
        "faces",
        "zones",
        "entrance",
    }:
        raise ValueError("expected facade, faces, zones and entrance")
    default = style(recipe.get("facade", {}))
    rings = spec["rings"]
    entrance = recipe.get("entrance", 0)
    if type(entrance) != int or not 0 <= entrance < len(rings[0]):
        raise ValueError("invalid entrance edge")
    faces = recipe.get("faces", {})
    if not isinstance(faces, dict) or set(faces) - {
        str(i) for i in range(len(rings[0]))
    }:
        raise ValueError("invalid facade edge")
    face_styles = {k: style({**default, **v}) for k, v in faces.items()}
    height, levels = spec["height"], spec["levels"]
    zones = recipe.get("zones", [{"levels": levels, "height": height, "scale": 1}])
    if not isinstance(zones, list) or not 1 <= len(zones) <= levels:
        raise ValueError("invalid storey bands")
    total = 0
    count = 0
    previous = 1
    for z in zones:
        if set(z) != {"levels", "height", "scale"} or type(z["levels"]) != int:
            raise ValueError("invalid zone")
        n = number(z["levels"], 1, levels, "storeys")
        number(z["height"] / n, 2.25, 12, "storey height")
        previous = number(z["scale"], 0.2, previous, "setback")
        count += n
        total += z["height"]
    if count != levels or abs(total - height) > 0.001 or zones[0]["scale"] != 1:
        raise ValueError(
            "storey bands must preserve surveyed footprint, height and floor count"
        )
    cx = sum(x for x, _ in rings[0]) / len(rings[0])
    cz = sum(z for _, z in rings[0]) / len(rings[0])
    parts = []

    def part(name, kind, pivot, yaw, size, offset, tint, **kw):
        if min(size) <= 0 or not all(
            math.isfinite(v) for v in [*pivot, yaw, *size, *offset]
        ):
            raise ValueError("invalid geometry at " + name)
        parts.append(
            dict(
                id=name,
                kind=kind,
                pivot=pivot,
                yaw=yaw,
                size=size,
                offset=offset,
                color=color(tint),
                **kw,
            )
        )

    y = 0.0
    level = 0
    openings = 0
    for zone in zones:
        scale = zone["scale"]
        h = zone["height"] / zone["levels"]
        contours = [
            [[cx + (x - cx) * scale, cz + (z - cz) * scale] for x, z in ring]
            for ring in rings
        ]
        if scale < 1 and (
            len(rings) > 1 or any(not inside(p, rings[0]) for p in contours[0])
        ):
            raise ValueError("setback falls outside its site or crosses a courtyard")
        for _ in range(zone["levels"]):
            part(
                f"floor_{level}",
                "floor",
                [0, y, 0],
                0,
                [1, 0.12, 1],
                [0, 0, 0],
                "#998d7a",
                rings=contours,
            )
            for ri, ring in enumerate(contours):
                for edge, ((x, z), (ex, ez)) in enumerate(
                    zip(ring, ring[1:] + ring[:1])
                ):
                    length = math.hypot(ex - x, ez - z)
                    f = face_styles.get(str(edge), default) if ri == 0 else default
                    depth = f["depth"]
                    bays = max(1, math.floor(length / f["spacing"] + 0.5))
                    span = length / bays
                    dx, dz = (ex - x) / length, (ez - z) / length
                    yaw = math.atan2(-dz, dx)
                    for bay in range(bays):
                        prefix = f"l{level}_r{ri}_e{edge}_b{bay}_"

                        def block(
                            label,
                            kind,
                            u,
                            v,
                            w,
                            t,
                            d,
                            material,
                            out=0,
                            joint=None,
                            limit=0,
                            hinge=False,
                        ):
                            px = x + dx * (bay * span + u) - dz * out
                            pz = z + dz * (bay * span + u) + dx * out
                            kw = {"joint": joint, "limit": limit} if joint else {}
                            part(
                                prefix + label,
                                kind,
                                [px, v + y, pz],
                                yaw,
                                [w, t, d],
                                [w / 2 if hinge else 0, 0, 0],
                                material,
                                **kw,
                            )

                        door = (
                            level == 0
                            and ri == 0
                            and edge == entrance
                            and bay == bays // 2
                        )
                        if span < 1.2:
                            if door:
                                raise ValueError(
                                    "choose an entrance edge at least 1.2 m wide"
                                )
                            block(
                                "wall",
                                "wall",
                                span / 2,
                                h / 2,
                                span,
                                h,
                                depth,
                                f["wall"],
                            )
                            continue
                        w = min(span * 0.83, 1.28) if door else span * f["glazing"]
                        sill = 0.12 if door else h * f["sill"]
                        top = min(h - 0.2, 2.25) if door else h * f["head"]
                        side = (span - w) / 2
                        mid = span / 2
                        gap = top - sill
                        tr = min(f["trim"], side * 0.6)
                        for label, u in [
                            ("left", side / 2),
                            ("right", span - side / 2),
                        ]:
                            block(label, "pier", u, h / 2, side, h, depth, f["wall"])
                        block("base", "wall", mid, sill / 2, w, sill, depth, f["wall"])
                        block(
                            "head",
                            "lintel",
                            mid,
                            (top + h) / 2,
                            w,
                            h - top,
                            depth,
                            f["wall"],
                        )
                        block(
                            "trim",
                            "cornice",
                            mid,
                            top + tr / 2,
                            w + tr * 2,
                            tr,
                            depth + 0.1,
                            f["frame"],
                        )
                        clear = 0.015
                        if door:
                            block(
                                "door",
                                "door",
                                side + clear,
                                (sill + top) / 2,
                                w - 2 * clear,
                                gap - 2 * clear,
                                0.045,
                                f["frame"],
                                -depth / 2 - 0.03,
                                "revolute",
                                math.pi * 0.49,
                                True,
                            )
                        else:
                            block(
                                "upper",
                                "fixed_sash",
                                mid,
                                top - gap / 4,
                                w - 2 * clear,
                                gap / 2 - clear,
                                0.035,
                                f["glass"],
                                -0.043,
                            )
                            block(
                                "lower",
                                "sliding_sash",
                                mid,
                                sill + gap / 4,
                                w - 2 * clear,
                                gap / 2 - clear,
                                0.045,
                                f["glass"],
                                0.043,
                                "prismatic",
                                gap / 2,
                            )
                            block(
                                "sill",
                                "sill",
                                mid,
                                sill - tr / 2,
                                w + tr * 2,
                                tr,
                                depth + 0.16,
                                f["frame"],
                            )
                        for o in f["ornaments"]:
                            u, v = o["u"] * span, o["v"] * h
                            ow, oh = o["width"] * span, o["height"] * h
                            if (
                                u + ow / 2 > side
                                and u - ow / 2 < span - side
                                and v + oh / 2 > sill
                                and v - oh / 2 < top
                            ):
                                raise ValueError(
                                    o["name"] + " obstructs opening " + prefix
                                )
                            block(
                                o["name"] + "_ornament",
                                "ornament",
                                u,
                                v,
                                ow,
                                oh,
                                o["projection"],
                                f["frame"],
                                (depth + o["projection"]) / 2,
                            )
                            if "profile" in o:
                                parts[-1]["profile"] = o["profile"]
                        openings += 1
            y += h
            level += 1
    part(
        "roof",
        "roof",
        [0, y - 0.12, 0],
        0,
        [1, 0.12, 1],
        [0, 0, 0],
        "#6d7472",
        rings=contours,
    )
    if not any(p.get("joint") == "revolute" for p in parts):
        raise ValueError("no operable entrance")
    verify_movement(parts)
    return {
        "version": 1,
        "parts": parts,
        "checks": {
            "height": height,
            "levels": level,
            "openings": openings,
            "joint_samples": 5,
            "moving_parts": sum("joint" in p for p in parts),
        },
    }


def inside(point, ring):
    x, y = point
    odd = False
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        if (b > y) != (d > y) and x < (c - a) * (y - b) / (d - b) + a:
            odd = not odd
    return odd


def crosses(a, b, c, d):
    def sign(p, q, r):
        v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return 1 if v > 1e-8 else -1 if v < -1e-8 else 0

    def within(p, q, r):
        return all(
            min(p[k], q[k]) - 1e-8 <= r[k] <= max(p[k], q[k]) + 1e-8 for k in (0, 1)
        )

    i, j, k, l = sign(a, b, c), sign(a, b, d), sign(c, d, a), sign(c, d, b)
    return (
        i * j < 0
        and k * l < 0
        or not i
        and within(a, b, c)
        or not j
        and within(a, b, d)
        or not k
        and within(c, d, a)
        or not l
        and within(c, d, b)
    )


def validate_rings(rings):
    def edges(r):
        return list(zip(r, r[1:] + r[:1]))

    for i, ring in enumerate(rings):
        pairs = edges(ring)
        for j, (a, b) in enumerate(pairs):
            for k in range(j + 2, len(pairs)):
                if j == 0 and k == len(pairs) - 1:
                    continue
                if crosses(a, b, *pairs[k]):
                    raise ValueError("self-intersecting footprint")
        for j in range(i):
            if any(crosses(a, b, c, d) for a, b in pairs for c, d in edges(rings[j])):
                raise ValueError("footprint rings intersect")
        if i and (
            not inside(ring[0], rings[0])
            or any(
                inside(ring[0], hole) or inside(hole[0], ring) for hole in rings[1:i]
            )
        ):
            raise ValueError("courtyard outside footprint or nested")


def verify_movement(parts):
    """Sample moving leaf bounds against nearby architecture with oriented rectangle tests."""
    from collections import defaultdict

    fixed = [p for p in parts if "rings" not in p]

    def bounds(p, t):
        a = p["yaw"] + (t * p["limit"] if p.get("joint") == "revolute" else 0)
        si, co = math.sin(a), math.cos(a)
        x, y, z = p["pivot"]
        ox, oy, oz = p["offset"]
        if p.get("joint") == "prismatic":
            y += t * p["limit"]
        w, h, d = p["size"]
        return (
            x + ox * co + oz * si,
            y + oy,
            z - ox * si + oz * co,
            w / 2,
            h / 2,
            d / 2,
            co,
            si,
        )

    def cells(b):
        x, y, z, w, h, d, c, s = b
        dx = w * abs(c) + d * abs(s)
        dz = w * abs(s) + d * abs(c)
        return (
            (u, v, k)
            for u in range(math.floor((x - dx) / 4), math.floor((x + dx) / 4) + 1)
            for v in range(math.floor((z - dz) / 4), math.floor((z + dz) / 4) + 1)
            for k in range(math.floor((y - h) / 4), math.floor((y + h) / 4) + 1)
        )

    def overlap(a, b):
        x, y, z, w, h, d, c, s = a
        X, Y, Z, W, H, D, C, S = b
        if abs(y - Y) >= h + H - 0.002:
            return False
        for u, v in ((c, -s), (s, c), (C, -S), (S, C)):
            total = (
                w * abs(u * c - v * s)
                + d * abs(u * s + v * c)
                + W * abs(u * C - v * S)
                + D * abs(u * S + v * C)
            )
            if abs((X - x) * u + (Z - z) * v) >= total - 0.002:
                return False
        return True

    for t in (0, 0.25, 0.5, 0.75, 1):
        boxes = [bounds(p, t) for p in fixed]
        grid = defaultdict(list)
        for i, b in enumerate(boxes):
            for cell in cells(b):
                grid[cell].append(i)
        for i, p in enumerate(fixed):
            if "joint" not in p:
                continue
            candidates = {k for cell in cells(boxes[i]) for k in grid[cell]}
            for k in candidates:
                if k != i and overlap(boxes[i], boxes[k]):
                    raise ValueError(
                        f"{p['id']} collides with {fixed[k]['id']} at {t:.0%} travel"
                    )
