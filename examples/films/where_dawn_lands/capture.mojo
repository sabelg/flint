"""Offline interchange for the measured performance, in source frame order."""
from flint.platform.os import read_bytes
from std.math import isfinite


def numbers(path: String, count: Int) raises -> List[Float32]:
    var data = String(unsafe_from_utf8=read_bytes(path))
    var out = List[Float32]()
    for token in data.split():
        var value = Float32(atof(String(token)))
        if not isfinite(value):
            raise Error("Nonfinite track sample")
        out.append(value)
    if len(out) != count:
        raise Error("Invalid capture dimensions in " + path)
    return out^


def measurements() raises -> List[Float32]:
    return numbers("examples/films/where_dawn_lands/motion.txt", 1040 * 12)
