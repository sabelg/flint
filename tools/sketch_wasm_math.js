function flintWasmMathImports() {
  const m = Math;
  const ops = {
    sin: m.sin, cos: m.cos, tan: m.tan, asin: m.asin, acos: m.acos, atan: m.atan, atan2: m.atan2,
    pow: m.pow, exp: m.exp, exp2: (x) => m.pow(2, x), expm1: m.expm1, log: m.log, log2: m.log2,
    log10: m.log10, log1p: m.log1p, sqrt: m.sqrt, floor: m.floor, ceil: m.ceil, fabs: m.abs,
    fmod: (a, b) => a % b, hypot: m.hypot, fmin: m.min, fmax: m.max,
    copysign: (x, y) => (y < 0 || (y === 0 && 1 / y < 0) ? -m.abs(x) : m.abs(x)),
    fma: (a, b, c) => a * b + c, trunc: m.trunc, round: m.round, rint: m.round,
  };
  const env = {};
  for (const [k, fn] of Object.entries(ops)) { env[k] = fn; env[k + "f"] = fn; }
  return env;
}
