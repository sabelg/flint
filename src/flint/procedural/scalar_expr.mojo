"""Shared deterministic scalar arithmetic & parameter expression evaluator (`flint.procedural.scalar_expr`).

Used uniformly across `model_recipe.mojo`, `model_assembly.mojo`, and `model_edit.mojo`
so parametric expressions (`+`, `-`, `*`, `/`, unary `+/-`, parentheses, scientific notation,
and named `param` references) evaluate identically everywhere.
"""
from std.collections import Dict
from std.math import abs, isfinite, max, min, sqrt


def _number(word: String) raises -> Float32:
    var value: Float32
    try:
        value = Float32(Float64(word))
    except:
        raise Error("expected a number, got '" + word + "'")
    if not isfinite(value):
        raise Error("expected a finite number, got '" + word + "'")
    return value


struct _ExprParser:
    var src: String
    var pos: Int
    var n: Int

    def __init__(out self, src: String):
        self.src = src
        self.pos = 0
        self.n = src.byte_length()

    def _skip_ws(mut self):
        var bs = self.src.as_bytes()
        while self.pos < self.n:
            var b = bs[self.pos]
            if b == 32 or b == 9 or b == 13 or b == 10:
                self.pos += 1
            else:
                break

    def _peek(mut self) -> UInt8:
        self._skip_ws()
        if self.pos >= self.n:
            return UInt8(0)
        return self.src.as_bytes()[self.pos]

    def parse_expr(mut self, params: Dict[String, Float32]) raises -> Float32:
        var v = self.parse_term(params)
        while True:
            var c = self._peek()
            if c == 43:  # '+'
                self.pos += 1
                v += self.parse_term(params)
            elif c == 45:  # '-'
                self.pos += 1
                v -= self.parse_term(params)
            else:
                break
        return v

    def parse_term(mut self, params: Dict[String, Float32]) raises -> Float32:
        var v = self.parse_factor(params)
        while True:
            var c = self._peek()
            if c == 42:  # '*'
                self.pos += 1
                v *= self.parse_factor(params)
            elif c == 47:  # '/'
                self.pos += 1
                var d = self.parse_factor(params)
                if abs(d) < Float32(1.0e-12):
                    raise Error("division by zero in param expression")
                v /= d
            else:
                break
        return v

    def parse_factor(mut self, params: Dict[String, Float32]) raises -> Float32:
        var c = self._peek()
        if c == 45:  # unary '-'
            self.pos += 1
            return -self.parse_factor(params)
        if c == 43:  # unary '+'
            self.pos += 1
            return self.parse_factor(params)
        if c == 40:  # '('
            self.pos += 1
            var v = self.parse_expr(params)
            if self._peek() != 41:
                raise Error("unclosed '(' in param expression")
            self.pos += 1
            return v
        var start = self.pos
        var bs = self.src.as_bytes()
        if (c >= 48 and c <= 57) or c == 46:
            while self.pos < self.n:
                var b = bs[self.pos]
                if (b >= 48 and b <= 57) or b == 46:
                    self.pos += 1
                elif b == 101 or b == 69:  # 'e' or 'E'
                    self.pos += 1
                    if self.pos < self.n and (bs[self.pos] == 43 or bs[self.pos] == 45):
                        self.pos += 1
                else:
                    break
            return _number(String(self.src[byte=start:self.pos]))
        if (c >= 65 and c <= 90) or (c >= 97 and c <= 122) or c == 95:
            while self.pos < self.n:
                var b = bs[self.pos]
                if (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or (b >= 48 and b <= 57) or b == 95:
                    self.pos += 1
                else:
                    break
            var ident = String(self.src[byte=start:self.pos])
            if self._peek() == 40:  # function call
                self.pos += 1
                var a = self.parse_expr(params)
                if ident == "abs":
                    if self._peek() != 41:
                        raise Error("expected ')' after abs(...)")
                    self.pos += 1
                    return abs(a)
                if ident == "sqrt":
                    if self._peek() != 41:
                        raise Error("expected ')' after sqrt(...)")
                    self.pos += 1
                    if a < Float32(0.0):
                        raise Error("sqrt domain error in param expression")
                    return sqrt(a)
                if ident == "min" or ident == "max":
                    if self._peek() != 44:  # ','
                        raise Error("expected ',' in " + ident + "(a, b)")
                    self.pos += 1
                    var b_val = self.parse_expr(params)
                    if self._peek() != 41:
                        raise Error("expected ')' after " + ident + "(a, b)")
                    self.pos += 1
                    return min(a, b_val) if ident == "min" else max(a, b_val)
                raise Error("unknown function in param expression: " + ident)
            if ident not in params:
                raise Error("unknown param identifier: " + ident)
            return params[ident]
        raise Error("unexpected token in param expression: " + self.src)


def eval_scalar_expr(expr: String, params: Dict[String, Float32]) raises -> Float32:
    """Evaluates a bounded arithmetic scalar expression against named `params`."""
    var p = _ExprParser(expr)
    var val = p.parse_expr(params)
    if p._peek() != 0:
        raise Error("unexpected trailing characters in param expression: " + expr)
    if not isfinite(val):
        raise Error("non-finite param expression result")
    return val


def eval_scalar_expr(expr: String) raises -> Float32:
    """Evaluates a constant arithmetic scalar expression with an empty parameter table."""
    var empty = Dict[String, Float32]()
    return eval_scalar_expr(expr, empty)
