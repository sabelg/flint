"""Choose a material estimator by predicting contiguous visible sides."""
from flint.ml.adaptive_fill import complete_adaptive_color
from flint.ml.periodic_detail import periodic_detail
from flint.ml.surface_fill import complete_surface_color
from flint.ml.region_fill import complete_region_atlas


def _folds(
    known: List[UInt8], region: List[UInt8], xyz: List[UInt8]
) -> List[UInt8]:
    var hist = List[Int](length=256 * 3 * 256, fill=0)
    var counts = List[Int](length=256, fill=0)
    for i in range(len(known)):
        if known[i]:
            var label = Int(region[i])
            counts[label] += 1
            for axis in range(3):
                hist[(label * 3 + axis) * 256 + Int(xyz[3 * i + axis])] += 1
    var axes = List[Int](length=256, fill=0)
    var cuts = List[Int](length=256, fill=0)
    for label in range(1, 256):
        var widest = -1
        for axis in range(3):
            var total = 0
            var lo = 0
            var hi = 0
            var middle = 0
            for k in range(256):
                total += hist[(label * 3 + axis) * 256 + k]
                if total * 10 < counts[label]:
                    lo = k + 1
                if total * 2 < counts[label]:
                    middle = k + 1
                if total * 10 < counts[label] * 9:
                    hi = k + 1
            if hi - lo > widest:
                widest = hi - lo
                axes[label] = axis
                cuts[label] = middle
    var folds = List[UInt8](length=len(known), fill=0)
    for i in range(len(known)):
        var label = Int(region[i])
        folds[i] = UInt8(Int(xyz[3 * i + axes[label]]) > cuts[label])
    return folds^


def complete_selective(
    mut rgba: List[UInt8],
    known: List[UInt8],
    region: List[UInt8],
    xyz: List[UInt8],
    normals: List[UInt8],
    mut choices: List[UInt8],
    material_channels: Bool,
    mut repeat: List[UInt8],
) raises -> List[UInt8]:
    var n = len(region)
    if (
        len(rgba) != 4 * n
        or len(known) != n
        or len(xyz) != 3 * n
        or len(normals) != 3 * n
    ):
        raise Error("Invalid selective atlas dimensions")
    var folds = _folds(known, region, xyz)
    var loss = List[Int64](length=256 * 5, fill=0)
    var counts = List[Int](length=256 * 2, fill=0)
    var methods = 3 if material_channels else 5
    choices = List[UInt8](length=256, fill=0)
    var result = rgba.copy()
    var status = List[UInt8](length=n, fill=0)
    for fold in range(3):
        var train = known.copy()
        if fold < 2:
            for i in range(n):
                if Int(folds[i]) == fold:
                    train[i] = 0
        else:
            for label in range(1, 256):
                if min(counts[2 * label], counts[2 * label + 1]) >= 32:
                    for m in range(1, methods):
                        if (
                            loss[5 * label + m]
                            < loss[5 * label + Int(choices[label])]
                        ):
                            choices[label] = UInt8(m)
        var used = List[Bool](length=methods, fill=fold < 2)
        if fold == 2:
            for i in range(n):
                if region[i]:
                    used[Int(choices[Int(region[i])])] = True
            if methods > 3 and used[3]:
                used[2] = True
        repeat = List[UInt8](length=256 * 4, fill=0)
        var smooth = List[UInt8]()
        for method in range(methods):
            if not used[method]:
                continue
            var candidate = rgba.copy()
            if method == 0:
                status = complete_region_atlas(candidate, train, region, xyz)
            elif method == 4:
                var nested_choices = List[UInt8]()
                status = complete_adaptive_color(
                    candidate, train, region, xyz, normals, nested_choices
                )
            elif method == 3:
                candidate = smooth.copy()
                periodic_detail(candidate, rgba, train, region, xyz, repeat)
            else:
                status = complete_surface_color(
                    candidate,
                    train,
                    region,
                    xyz,
                    normals,
                    128 if method == 1 else 0,
                )
                if method == 2:
                    smooth = candidate.copy()
            for i in range(n):
                if status[i] != 128:
                    continue
                var label = Int(region[i])
                if fold == 2:
                    if Int(choices[label]) == method:
                        for c in range(1 if material_channels else 0, 3):
                            result[4 * i + c] = candidate[4 * i + c]
                elif known[i]:
                    if method == 0:
                        counts[2 * label + fold] += 1
                    for c in range(1 if material_channels else 0, 3):
                        loss[label * 5 + method] += Int64(
                            abs(
                                Int(candidate[4 * i + c]) - Int(rgba[4 * i + c])
                            )
                        )
    rgba = result^
    return status^
