"""Measure repeat phase on observed material in quantized object coordinates."""


def _coordinate(xyz: List[UInt8], i: Int, direction: Int) -> Int:
    var x = Int(xyz[3 * i])
    var y = Int(xyz[3 * i + 1])
    var z = Int(xyz[3 * i + 2])
    if direction < 3:
        return Int(xyz[3 * i + direction])
    var first = x if direction < 7 else y
    var second = y if direction < 5 else z
    return first + (second if direction % 2 else 255 - second)


def periodic_detail(
    mut prediction: List[UInt8],
    observed: List[UInt8],
    known: List[UInt8],
    regions: List[UInt8],
    xyz: List[UInt8],
    mut repeat: List[UInt8],
):
    # Learn a repeating RGB residual, after removing the local mean finish.
    # Estimate each phase independently on alternating cycles. Isolated markings
    # and unsupported phases do not provide repeat evidence.
    var groups = List[List[Int]]()
    for _ in range(256):
        groups.append(List[Int]())
    for i in range(len(known)):
        if regions[i]:
            groups[Int(regions[i])].append(i)
    for label in range(1, 256):
        ref pixels = groups[label]
        if not len(pixels):
            continue
        var profiles = List[SIMD[DType.float32, 4]](length=9 * 33, fill=0)
        var scores = List[Float32](length=9, fill=0)
        var periods = List[Int](length=9, fill=1)
        for direction in range(9):
            var bins = List[SIMD[DType.float32, 4]](length=511, fill=0)
            for i in pixels:
                if known[i]:
                    var t = _coordinate(xyz, i, direction)
                    bins[t] += SIMD[DType.float32, 4](
                        Float32(observed[4 * i]),
                        Float32(observed[4 * i + 1]),
                        Float32(observed[4 * i + 2]),
                        1,
                    )
            var prefix = List[SIMD[DType.float32, 4]](length=512, fill=0)
            for t in range(511):
                prefix[t + 1] = prefix[t]
                if bins[t][3]:
                    bins[t] /= bins[t][3]
                    prefix[t + 1] += bins[t]
            var valid = List[Int]()
            var power = Float32(0)
            for t in range(511):
                var window = prefix[min(511, t + 17)] - prefix[max(0, t - 16)]
                if bins[t][3] and window[3] >= 8:
                    bins[t] -= window / window[3]
                    bins[t][3] = 1
                    power += (bins[t] * bins[t]).reduce_add() - 1
                    valid.append(t)
            if power < Float32(len(valid)) * 6 or len(valid) < 12:
                continue
            for period in range(2, min(33, len(valid) // 4 + 1)):
                var phases = List[SIMD[DType.float32, 4]](
                    length=2 * period, fill=0
                )
                for t in valid:
                    phases[t % (2 * period)] += bins[t]
                var agreement = Float32(0)
                var supported = True
                for phase in range(period):
                    var a = phases[phase]
                    var b = phases[period + phase]
                    if min(a[3], b[3]) < 2:
                        supported = False
                        break
                    var count = a[3] + b[3]
                    a /= a[3]
                    b /= b[3]
                    agreement += ((a * b).reduce_add() - 1) * count
                if not supported:
                    continue
                var strength = agreement / power
                if strength > max(Float32(0.30), scores[direction] + 0.015):
                    scores[direction] = strength
                    periods[direction] = period
                    for phase in range(period):
                        var value = phases[phase] + phases[phase + period]
                        profiles[direction * 33 + phase] = value / value[3]
        var best = 0
        for j in range(1, 9):
            if scores[j] > scores[best]:
                best = j
        if not scores[best]:
            continue
        # An axis-aligned weave can carry a second independent thread family.
        var other = -1
        if best < 3:
            for j in range(3):
                if (
                    j != best
                    and scores[j] > 0
                    and (other < 0 or scores[j] > scores[other])
                ):
                    other = j
        repeat[label * 4] = UInt8(best + 1)
        repeat[label * 4 + 1] = UInt8(periods[best])
        if other >= 0:
            repeat[label * 4 + 2] = UInt8(other + 1)
            repeat[label * 4 + 3] = UInt8(periods[other])
        for i in pixels:
            if known[i]:
                continue
            var delta = profiles[
                best * 33 + _coordinate(xyz, i, best) % periods[best]
            ]
            if other >= 0:
                delta += profiles[
                    other * 33 + _coordinate(xyz, i, other) % periods[other]
                ]
            for c in range(3):
                prediction[4 * i + c] = UInt8(
                    Int(
                        max(
                            Float32(0),
                            min(
                                Float32(255),
                                Float32(prediction[4 * i + c])
                                + max(Float32(-64), min(Float32(64), delta[c])),
                            ),
                        )
                        + 0.5
                    )
                )
