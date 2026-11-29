"""Cut a subject out of a plain near-white background into an RGBA image.

Flood fill from the border through near-white pixels marks the background, then grows
through soft neutral shadows and takes in large, almost pure-white enclosed pockets.
Small or off-white enclosed details survive. A soft alpha ramp over the boundary band,
colour decontamination against white, and removal of small detached specks follow.
Intended for generated images of one subject on a plain white backdrop.
"""
from flint.assets.image import NativeImage


def _whiteness(p: UInt32) -> Int:
    """Distance from pure white: 255 minus the darkest channel."""
    var r = Int((p >> 16) & 255)
    var g = Int((p >> 8) & 255)
    var b = Int(p & 255)
    return 255 - min(r, min(g, b))


def _chroma(p: UInt32) -> Int:
    var r = Int((p >> 16) & 255)
    var g = Int((p >> 8) & 255)
    var b = Int(p & 255)
    return max(r, max(g, b)) - min(r, min(g, b))


def _gradient(pixels: List[UInt32], w: Int, h: Int, i: Int) -> Int:
    """Largest channel difference to the 4-neighbours."""
    var x = i % w
    var y = i // w
    var best = 0
    var p = pixels[i]
    for k in range(4):
        if (k == 0 and x == 0) or (k == 1 and x + 1 == w) or (k == 2 and y == 0) or (k == 3 and y + 1 == h):
            continue
        var q = pixels[i - 1 if k == 0 else (i + 1 if k == 1 else (i - w if k == 2 else i + w))]
        comptime for c in range(3):
            var a = Int((p >> UInt32(8 * c)) & 255)
            var b = Int((q >> UInt32(8 * c)) & 255)
            best = max(best, abs(a - b))
    return best


def white_background_cutout(
    image: NativeImage,
    threshold: Int = 24,
    soft: Int = 48,
    min_component: Float32 = 0.01,
    shadow_max: Int = 80,
    shadow_chroma: Int = 32,
    shadow_gradient: Int = 8,
    hole_area: Float32 = 0.0002,
    hole_whiteness: Int = 6,
) raises -> NativeImage:
    """RGBA cutout of `image`. Pixels within `threshold` of white and connected to the
    border are background; pixels up to `soft` from white that touch the background
    get partial alpha. Light grey, neutral, smooth regions reachable from the
    background (soft ground shadows, up to `shadow_max` from white) are removed too.
    Enclosed near-white pockets of at least `hole_area` of the image whose mean
    distance from white is at most `hole_whiteness` count as background. Foreground
    islands smaller than `min_component` of the largest one are dropped. Set
    `shadow_max <= threshold` or `hole_area > 1` to disable those passes."""
    var w = image.width
    var h = image.height
    if not image.valid or w < 2 or h < 2 or len(image.pixels) != w * h:
        raise Error("Invalid image for background removal")
    if threshold < 0 or soft <= threshold or soft > 255:
        raise Error("Expected 0 <= threshold < soft <= 255")
    var n = w * h
    var dist = List[Int](length=n, fill=0)
    for i in range(n):
        dist[i] = _whiteness(image.pixels[i])
    # 1. Background: border-connected near-white pixels (4-connected).
    var bg = List[Bool](length=n, fill=False)
    var stack = List[Int]()
    for x in range(w):
        stack.append(x)
        stack.append((h - 1) * w + x)
    for y in range(h):
        stack.append(y * w)
        stack.append(y * w + w - 1)
    while len(stack):
        var p = stack.pop()
        if bg[p] or dist[p] > threshold:
            continue
        bg[p] = True
        var x = p % w
        var y = p // w
        if x > 0:
            stack.append(p - 1)
        if x + 1 < w:
            stack.append(p + 1)
        if y > 0:
            stack.append(p - w)
        if y + 1 < h:
            stack.append(p + w)
    # 1b. Soft contact shadows: grow from the background through light, neutral and
    #     smooth pixels. Object outlines have strong local gradients and stop the growth.
    if shadow_max > threshold:
        for p in range(n):
            if bg[p]:
                stack.append(p)
        while len(stack):
            var p = stack.pop()
            var x = p % w
            var y = p // w
            for k in range(4):
                if (k == 0 and x == 0) or (k == 1 and x + 1 == w) or (k == 2 and y == 0) or (k == 3 and y + 1 == h):
                    continue
                var q = p - 1 if k == 0 else (p + 1 if k == 1 else (p - w if k == 2 else p + w))
                if bg[q] or dist[q] > shadow_max or _chroma(image.pixels[q]) > shadow_chroma:
                    continue
                if _gradient(image.pixels, w, h, q) > shadow_gradient:
                    continue
                bg[q] = True
                stack.append(q)
    # 1c. Enclosed background: large near-white pockets that the subject closes off
    #     (between a bowstring and the body, under an arm) are almost pure white.
    var pocket = List[Int](length=n, fill=-1)
    var pocket_min = max(16, Int(Float32(n) * hole_area))
    for s in range(n):
        if bg[s] or pocket[s] >= 0 or dist[s] > threshold:
            continue
        var members = List[Int]()
        var total = 0
        stack.append(s)
        pocket[s] = s
        while len(stack):
            var p = stack.pop()
            members.append(p)
            total += dist[p]
            var x = p % w
            var y = p // w
            for k in range(4):
                if (k == 0 and x == 0) or (k == 1 and x + 1 == w) or (k == 2 and y == 0) or (k == 3 and y + 1 == h):
                    continue
                var q = p - 1 if k == 0 else (p + 1 if k == 1 else (p - w if k == 2 else p + w))
                if not bg[q] and pocket[q] < 0 and dist[q] <= threshold:
                    pocket[q] = s
                    stack.append(q)
        if len(members) >= pocket_min and total <= hole_whiteness * len(members):
            for p in members:
                bg[p] = True
    # 2. Keep the large foreground components only.
    var label = List[Int](length=n, fill=-1)
    var sizes = List[Int]()
    for s in range(n):
        if bg[s] or label[s] >= 0:
            continue
        var id = len(sizes)
        var count = 0
        stack.append(s)
        label[s] = id
        while len(stack):
            var p = stack.pop()
            count += 1
            var x = p % w
            var y = p // w
            for k in range(4):
                var q = p - 1 if k == 0 else (p + 1 if k == 1 else (p - w if k == 2 else p + w))
                if (k == 0 and x == 0) or (k == 1 and x + 1 == w) or (k == 2 and y == 0) or (k == 3 and y + 1 == h):
                    continue
                if not bg[q] and label[q] < 0:
                    label[q] = id
                    stack.append(q)
        sizes.append(count)
    if len(sizes) == 0:
        raise Error("Background removal found no subject (the image is all near-white)")
    var largest = 0
    for s in sizes:
        largest = max(largest, s)
    var keep_min = Int(Float32(largest) * min_component)
    for i in range(n):
        if not bg[i] and sizes[label[i]] < keep_min:
            bg[i] = True
    # 3. Soft edge: foreground pixels next to the background ramp in by whiteness, then
    #    a 3x3 average smooths the alpha along the boundary only.
    var alpha = List[Int](length=n, fill=0)
    for i in range(n):
        if bg[i]:
            continue
        var x = i % w
        var y = i // w
        var edge = (
            (x > 0 and bg[i - 1])
            or (x + 1 < w and bg[i + 1])
            or (y > 0 and bg[i - w])
            or (y + 1 < h and bg[i + w])
        )
        if edge and dist[i] < soft:
            alpha[i] = max(32, (dist[i] - threshold) * 255 // (soft - threshold))
        else:
            alpha[i] = 255
    var out = NativeImage()
    out.valid = True
    out.width = w
    out.height = h
    out.pixels = List[UInt32](length=n, fill=0)
    for i in range(n):
        var x = i % w
        var y = i // w
        var a = alpha[i]
        var band = False
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                var xx = x + dx
                var yy = y + dy
                if xx >= 0 and xx < w and yy >= 0 and yy < h and (alpha[yy * w + xx] != 255) != (alpha[i] != 255):
                    band = True
        if band and a > 0:
            var total = 0
            var cnt = 0
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    var xx = x + dx
                    var yy = y + dy
                    if xx >= 0 and xx < w and yy >= 0 and yy < h:
                        total += alpha[yy * w + xx]
                        cnt += 1
            a = total // cnt
        if a <= 0:
            continue
        var p = image.pixels[i]
        var v = UInt32(a) << 24
        comptime for c in range(3):
            var col = Int((p >> UInt32(8 * c)) & 255)
            if a < 255:
                # Composite model: col = a * fg + (1 - a) * white.
                col = (col * 255 - (255 - a) * 255 + a // 2) // a
                col = max(0, min(255, col))
            v |= UInt32(col) << UInt32(8 * c)
        out.pixels[i] = v
    return out^
