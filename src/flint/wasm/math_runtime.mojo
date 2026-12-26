"""Math library for `wasm32` modules that run outside a browser (`flint.wasm.math_runtime`).

A page supplies `sin` and the like from JavaScript's `Math`. `sketch_wasm.compile_library(math="linked")`
links this module instead, so the `.wasm` needs nothing from its host. Results come from
`flint.core.detmath` and are the same on every computer.
"""

from std.math import copysign, sqrt, trunc
from flint.core.detmath import (
    det_acos_f64,
    det_asin_f64,
    det_atan2_f64,
    det_atan_f64,
    det_cos_f64,
    det_exp_f64,
    det_log_f64,
    det_pow_f64,
    det_sin_f64,
    det_tan_f64,
    is_finite64,
    is_nan_f64,
    quiet_nan_f64,
)

comptime _LN2: Float64 = 0.6931471805599453
comptime _LN10: Float64 = 2.302585092994046


def _expm1(x: Float64) -> Float64:
    if abs(x) > 1e-3:
        return det_exp_f64(x) - 1.0
    return x * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x / 24.0)))


def _log1p(x: Float64) -> Float64:
    var u = 1.0 + x
    if u == 1.0 or not is_finite64(u) or u <= 0.0:
        return x if u == 1.0 else det_log_f64(u)
    return det_log_f64(u) - ((u - 1.0) - x) / u


def _hypot(x: Float64, y: Float64) -> Float64:
    var big = max(abs(x), abs(y))
    var small = min(abs(x), abs(y))
    if big == 0.0 or not is_finite64(big):
        return big
    var r = small / big
    return big * sqrt(1.0 + r * r)


def _fmod(x: Float64, y: Float64) -> Float64:
    if y == 0.0 or not is_finite64(x) or is_nan_f64(y):
        return quiet_nan_f64()
    var rest = abs(x)
    var by = abs(y)
    while rest >= by:
        var part = by
        while part * 2.0 <= rest:
            part *= 2.0
        rest -= part
    return copysign(rest, x)


def _round(x: Float64) -> Float64:
    var whole = trunc(x)
    return whole + copysign(1.0, x) if abs(x - whole) >= 0.5 else whole


def _fma(a: Float64, b: Float64, c: Float64) -> Float64:
    """`a * b + c` with the rounding error of the product carried along (Dekker)."""
    var product = a * b
    if not is_finite64(product) or abs(a) > 1e150 or abs(b) > 1e150:
        return product + c
    var sa = a * 134217729.0
    var sb = b * 134217729.0
    var ah = sa - (sa - a)
    var bh = sb - (sb - b)
    var al = a - ah
    var bl = b - bh
    var lost = ((ah * bh - product) + ah * bl + al * bh) + al * bl
    var total = product + c
    var t = total - product
    return total + (((product - (total - t)) + (c - t)) + lost)


@export("sin")
def _export_sin(x: Float64) abi("C") -> Float64:
    return det_sin_f64(x)


@export("sinf")
def _export_sinf(x: Float32) abi("C") -> Float32:
    return Float32(det_sin_f64(Float64(x)))


@export("cos")
def _export_cos(x: Float64) abi("C") -> Float64:
    return det_cos_f64(x)


@export("cosf")
def _export_cosf(x: Float32) abi("C") -> Float32:
    return Float32(det_cos_f64(Float64(x)))


@export("tan")
def _export_tan(x: Float64) abi("C") -> Float64:
    return det_tan_f64(x)


@export("tanf")
def _export_tanf(x: Float32) abi("C") -> Float32:
    return Float32(det_tan_f64(Float64(x)))


@export("asin")
def _export_asin(x: Float64) abi("C") -> Float64:
    return det_asin_f64(x)


@export("asinf")
def _export_asinf(x: Float32) abi("C") -> Float32:
    return Float32(det_asin_f64(Float64(x)))


@export("acos")
def _export_acos(x: Float64) abi("C") -> Float64:
    return det_acos_f64(x)


@export("acosf")
def _export_acosf(x: Float32) abi("C") -> Float32:
    return Float32(det_acos_f64(Float64(x)))


@export("atan")
def _export_atan(x: Float64) abi("C") -> Float64:
    return det_atan_f64(x)


@export("atanf")
def _export_atanf(x: Float32) abi("C") -> Float32:
    return Float32(det_atan_f64(Float64(x)))


@export("exp")
def _export_exp(x: Float64) abi("C") -> Float64:
    return det_exp_f64(x)


@export("expf")
def _export_expf(x: Float32) abi("C") -> Float32:
    return Float32(det_exp_f64(Float64(x)))


@export("exp2")
def _export_exp2(x: Float64) abi("C") -> Float64:
    return det_pow_f64(2.0, x)


@export("exp2f")
def _export_exp2f(x: Float32) abi("C") -> Float32:
    return Float32(det_pow_f64(2.0, Float64(x)))


@export("expm1")
def _export_expm1(x: Float64) abi("C") -> Float64:
    return _expm1(x)


@export("expm1f")
def _export_expm1f(x: Float32) abi("C") -> Float32:
    return Float32(_expm1(Float64(x)))


@export("log")
def _export_log(x: Float64) abi("C") -> Float64:
    return det_log_f64(x)


@export("logf")
def _export_logf(x: Float32) abi("C") -> Float32:
    return Float32(det_log_f64(Float64(x)))


@export("log2")
def _export_log2(x: Float64) abi("C") -> Float64:
    return det_log_f64(x) / _LN2


@export("log2f")
def _export_log2f(x: Float32) abi("C") -> Float32:
    return Float32(det_log_f64(Float64(x)) / _LN2)


@export("log10")
def _export_log10(x: Float64) abi("C") -> Float64:
    return det_log_f64(x) / _LN10


@export("log10f")
def _export_log10f(x: Float32) abi("C") -> Float32:
    return Float32(det_log_f64(Float64(x)) / _LN10)


@export("log1p")
def _export_log1p(x: Float64) abi("C") -> Float64:
    return _log1p(x)


@export("log1pf")
def _export_log1pf(x: Float32) abi("C") -> Float32:
    return Float32(_log1p(Float64(x)))


@export("round")
def _export_round(x: Float64) abi("C") -> Float64:
    return _round(x)


@export("roundf")
def _export_roundf(x: Float32) abi("C") -> Float32:
    return Float32(_round(Float64(x)))


@export("atan2")
def _export_atan2(x: Float64, y: Float64) abi("C") -> Float64:
    return det_atan2_f64(x, y)


@export("atan2f")
def _export_atan2f(x: Float32, y: Float32) abi("C") -> Float32:
    return Float32(det_atan2_f64(Float64(x), Float64(y)))


@export("pow")
def _export_pow(x: Float64, y: Float64) abi("C") -> Float64:
    return det_pow_f64(x, y)


@export("powf")
def _export_powf(x: Float32, y: Float32) abi("C") -> Float32:
    return Float32(det_pow_f64(Float64(x), Float64(y)))


@export("fmod")
def _export_fmod(x: Float64, y: Float64) abi("C") -> Float64:
    return _fmod(x, y)


@export("fmodf")
def _export_fmodf(x: Float32, y: Float32) abi("C") -> Float32:
    return Float32(_fmod(Float64(x), Float64(y)))


@export("hypot")
def _export_hypot(x: Float64, y: Float64) abi("C") -> Float64:
    return _hypot(x, y)


@export("hypotf")
def _export_hypotf(x: Float32, y: Float32) abi("C") -> Float32:
    return Float32(_hypot(Float64(x), Float64(y)))


@export("fma")
def _export_fma(x: Float64, y: Float64, z: Float64) abi("C") -> Float64:
    return _fma(x, y, z)


@export("fmaf")
def _export_fmaf(x: Float32, y: Float32, z: Float32) abi("C") -> Float32:
    return Float32(Float64(x) * Float64(y) + Float64(z))
