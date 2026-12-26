"""User-authored elliptical through-cut along Z in TripoSG model coordinates."""
from std.math import isfinite, sqrt
from flint.ml.triposg import SdfGrid, TG_BOUND


def cut_opening(mut grid: SdfGrid, spec: String) raises:
    var fields = spec.split(",")
    if len(fields) != 4:
        raise Error(
            "Expected opening center X, center Y, radius X and radius Y"
        )
    var cx = Float32(Float64(String(fields[0])))
    var cy = Float32(Float64(String(fields[1])))
    var rx = Float32(Float64(String(fields[2])))
    var ry = Float32(Float64(String(fields[3])))
    if not (
        isfinite(cx)
        and isfinite(cy)
        and rx > 0
        and ry > 0
        and abs(cx) + rx <= TG_BOUND
        and abs(cy) + ry <= TG_BOUND
    ):
        raise Error("The opening must fit within the reconstruction grid")
    var n = grid.res + 1
    var cell = 2 * TG_BOUND / Float32(grid.res)
    for i in range(n):
        var dx = (cell * Float32(i) - TG_BOUND - cx) / rx
        for j in range(n):
            var dy = (cell * Float32(j) - TG_BOUND - cy) / ry
            # Positive logits are empty space. Offset in cell units to localize
            # the zero crossing and leave the field beyond the rim untouched.
            var clearance = (1 - sqrt(dx * dx + dy * dy)) * min(rx, ry) / cell
            if clearance >= -1:
                var start = (i * n + j) * n
                for k in range(n):
                    grid.values[start + k] = max(
                        grid.values[start + k], clearance
                    )
