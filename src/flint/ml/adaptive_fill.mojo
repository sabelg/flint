"""Select spatial detail and material color limits on withheld observed patches."""
from flint.ml.surface_fill import complete_surface_color


def _bounds(
    rgba: List[UInt8], known: List[UInt8], regions: List[UInt8]
) -> List[UInt8]:
    # Robust per-channel interval, estimated from this fold's training samples.
    var hist = List[Int](length=256 * 3 * 256, fill=0)
    var counts = List[Int](length=256, fill=0)
    for i in range(len(known)):
        var label = Int(regions[i])
        if known[i] and label:
            counts[label] += 1
            for c in range(3):
                hist[(label * 3 + c) * 256 + Int(rgba[4 * i + c])] += 1
    var bounds = List[UInt8](length=256 * 6, fill=0)
    for label in range(1, 256):
        if not counts[label]:
            continue
        for c in range(3):
            var cumulative = 0
            for k in range(256):
                var old = cumulative
                cumulative += hist[(label * 3 + c) * 256 + k]
                if old <= counts[label] // 20 < cumulative:
                    bounds[label * 6 + 2 * c] = UInt8(k)
                if old <= (counts[label] - 1) * 19 // 20 < cumulative:
                    bounds[label * 6 + 2 * c + 1] = UInt8(k)
    return bounds^


def _value(
    raw: UInt8, bounds: List[UInt8], label: Int, c: Int, bounded: Int
) -> Int:
    var offset = label * 6 + 2 * c
    if bounded:
        return Int(max(bounds[offset], min(bounds[offset + 1], raw)))
    return Int(raw)


def complete_adaptive_color(
    mut rgba: List[UInt8],
    known: List[UInt8],
    regions: List[UInt8],
    xyz: List[UInt8],
    normals: List[UInt8],
    mut choices: List[UInt8],
) raises -> List[UInt8]:
    var n = len(regions)
    if (
        len(known) != n
        or len(rgba) != 4 * n
        or len(xyz) != 3 * n
        or len(normals) != 3 * n
    ):
        raise Error("Invalid adaptive atlas dimensions")
    # Each checkerboard cell spans 1/8 of the object's bounding cube. Coincident
    # UV samples always stay together. Fit from one half, validate on the other.
    var present = List[Bool](length=256, fill=False)
    var folds = List[Int](length=n, fill=0)
    for i in range(n):
        present[Int(regions[i])] = True
        folds[i] = (
            Int(xyz[3 * i]) // 32
            + Int(xyz[3 * i + 1]) // 32
            + Int(xyz[3 * i + 2]) // 32
        ) % 2
    # Physically adjacent held-out samples test the sign and location of edges.
    # Status is identical within a seeded label, so one mask serves all fits.
    var neighbor = List[Bool](length=n, fill=False)
    for i in range(1, n):
        if (
            known[i]
            and known[i - 1]
            and folds[i] == folds[i - 1]
            and regions[i] == regions[i - 1]
        ):
            var gap = 0
            for axis in range(3):
                gap += abs(
                    Int(xyz[3 * i + axis]) - Int(xyz[3 * (i - 1) + axis])
                )
            neighbor[i] = 0 < gap <= 8
    var widths: List[Int] = [128, 0, 256]
    var losses = List[Int64](length=256 * 6, fill=0)
    var samples = List[Int](length=256 * 2, fill=0)
    for fold in range(2):
        var train = known.copy()
        for i in range(n):
            if folds[i] == fold:
                train[i] = 0
        var bounds = _bounds(rgba, train, regions)
        for scale in range(3):
            var candidate = rgba.copy()
            var status = complete_surface_color(
                candidate, train, regions, xyz, normals, widths[scale]
            )
            for i in range(n):
                var label = Int(regions[i])
                if not known[i] or folds[i] != fold or status[i] != 128:
                    continue
                if scale == 0:
                    samples[2 * label + fold] += 1
                for bounded in range(2):
                    var slot = 6 * label + scale * 2 + bounded
                    for c in range(3):
                        var err = _value(
                            candidate[4 * i + c], bounds, label, c, bounded
                        ) - Int(rgba[4 * i + c])
                        losses[slot] += Int64(abs(err))
                        if neighbor[i]:
                            var previous = _value(
                                candidate[4 * (i - 1) + c],
                                bounds,
                                label,
                                c,
                                bounded,
                            ) - Int(rgba[4 * (i - 1) + c])
                            losses[slot] += Int64(abs(err - previous))
    choices = List[UInt8](length=256, fill=0)
    var used = List[Bool](length=3, fill=False)
    for label in range(1, 256):
        if present[label]:
            var best = 0
            if min(samples[2 * label], samples[2 * label + 1]) >= 32:
                for slot in range(1, 6):
                    if losses[6 * label + slot] < losses[6 * label + best]:
                        best = slot
            choices[label] = UInt8(best)
            used[best // 2] = True
    var bounds = _bounds(rgba, known, regions)
    var result = rgba.copy()
    var status = List[UInt8](length=n, fill=0)
    for scale in range(3):
        if not used[scale]:
            continue
        var candidate = rgba.copy()
        status = complete_surface_color(
            candidate, known, regions, xyz, normals, widths[scale]
        )
        for i in range(n):
            var label = Int(regions[i])
            var selected = Int(choices[label])
            if status[i] == 128 and selected // 2 == scale:
                for c in range(3):
                    result[4 * i + c] = UInt8(
                        _value(
                            candidate[4 * i + c], bounds, label, c, selected % 2
                        )
                    )
    rgba = result^
    return status^
