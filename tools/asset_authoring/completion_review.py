"""Compare registered front, side and back renders for each lighting setup."""

import numpy as np
from PIL import Image, ImageDraw


def render_scores(folder, methods):
    sheet = Image.new("RGB", (6 * 200, (len(methods) + 1) * 228 + 30), "white")
    draw = ImageDraw.Draw(sheet)
    scores = {m: {} for m in methods}
    for light, lighting in enumerate(("daylight", "side light")):
        for angle, name in enumerate(("front", "side", "back")):
            x = (light * 3 + angle) * 200
            draw.text((x + 5, 7), f"{lighting} / {name}", fill="black")
            frame = f"{light}-{angle}.png"
            with Image.open(folder / "reference" / frame) as im:
                ref = np.array(im.convert("RGB"), dtype="float32")
            for row, method in enumerate(("reference", *methods)):
                with Image.open(folder / method / frame) as im:
                    rgb = im.convert("RGB")
                    if method in scores:
                        scores[method][f"{lighting}/{name}"] = float(
                            np.abs(np.asarray(rgb) - ref).mean()
                        )
                    y = 30 + row * 228
                    sheet.paste(
                        rgb.resize((200, 200), Image.Resampling.LANCZOS), (x, y)
                    )
                    draw.text((x + 5, y + 204), method, fill="black")
    sheet.save(folder / "views.jpg", quality=93)
    return scores


def material_response(atlas, target, candidate, hidden):
    """Direct GGX response on held-out texels with shared albedo and surface normals."""
    from .fit_capture import linear, norm, srgb

    if not hidden.any():
        return {}
    normal = norm(atlas.surface_normals()[hidden].astype(float) / 127.5 - 1)
    base = linear(target[0][hidden, :3].astype(float) / 255)
    ref, fitted = (
        values[hidden, 1:3].astype(float) / 255 for values in (target[1], candidate[1])
    )
    scores = {}
    # Both neutral lights are reserved for evaluation. The completion kernels only see maps.
    for name, direction in (("raking", (1, 0.25, -0.65)), ("high", (-0.45, 1, -0.8))):
        light, view = norm(np.array(direction)), norm(np.array((0.2, 0.15, -1)))
        h = norm(light + view)
        nl = normal @ light
        nv = normal @ view
        take = (nl > 0.05) & (nv > 0.05)
        if not take.any():
            continue
        nl, nv = nl[take, None], nv[take, None]
        nh = np.maximum(0, normal[take] @ h)[:, None]
        color = base[take]

        def shade(rough, metal):
            rough, metal = rough[take, None], metal[take, None]
            a2 = np.maximum(0.05, rough) ** 4
            distribution = a2 / (np.pi * (nh * nh * (a2 - 1) + 1) ** 2)
            geometry = (
                4
                * nl
                * nv
                / (
                    (nl + np.sqrt(nl * nl * (1 - a2) + a2))
                    * (nv + np.sqrt(nv * nv * (1 - a2) + a2))
                )
            )
            f0 = 0.04 * (1 - metal) + color * metal
            fresnel = f0 + (1 - f0) * (1 - view @ h) ** 5
            response = nl * (1 - metal) * (
                1 - fresnel
            ) * color / np.pi + distribution * geometry * fresnel / (4 * nv)
            return 255 * srgb(np.clip(response, 0, 1))

        truth = shade(ref[:, 0], ref[:, 1])

        def mae(rough, metal):
            return float(np.abs(shade(rough, metal) - truth).mean())

        scores[name] = dict(
            texels=int(take.sum()),
            roughness_only=mae(fitted[:, 0], ref[:, 1]),
            metallic_only=mae(ref[:, 0], fitted[:, 1]),
            both=mae(fitted[:, 0], fitted[:, 1]),
        )
    return scores
