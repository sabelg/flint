"""Independent tests for the strict-comparison sign analysis."""
from std.testing import assert_equal, assert_false, assert_true
from flint.core.detmath import f64_from_bits
from flint.wasm_jit.arm64_sign import SignGuard, sign_guard


struct _Graph(Movable):
    var op: List[Int]
    var lhs: List[Int]
    var rhs: List[Int]
    var immediates: List[UInt64]

    def __init__(out self):
        self.op = List[Int]()
        self.lhs = List[Int]()
        self.rhs = List[Int]()
        self.immediates = List[UInt64]()

    def node(mut self, op: Int, a: Int = -1, b: Int = -1, bits: UInt64 = 0) -> Int:
        self.op.append(op)
        self.lhs.append(a)
        self.rhs.append(b)
        self.immediates.append(bits)
        return len(self.op) - 1

    def analyze(self, left: Int, right: Int, cmp: Int = 0x63) -> SignGuard:
        return sign_guard(self.op, self.lhs, self.rhs, self.immediates, cmp, left, right)


def test_guards() raises:
    # An opaque affine expression, two weighted absolute values and a shared
    # sum. Weights are the only local guards. The slope may have either sign.
    var g = _Graph()
    var slope = g.node(0x20, bits=91)
    var x = g.node(0x2B)
    var y = g.node(0x2B)
    var product = g.node(0xA2, slope, x)
    var d = g.node(0xA0, product, y)
    var abs_x = g.node(0x99, x)
    var abs_y = g.node(0x99, y)
    var weight = g.node(0x20, bits=7)
    var second = g.node(0x20, bits=23)
    var p = g.node(0xA2, abs_x, weight)
    var q = g.node(0xA2, second, abs_y)
    var r = g.node(0xA0, p, q)
    var left = g.node(0xA0, d, r)
    var scale = g.node(0x44, bits=0x3FD0_0000_0000_0000)
    var extra = g.node(0x20, bits=7)
    var sum = g.node(0xA0, extra, r)
    var scaled = g.node(0xA2, scale, sum)
    var e = g.node(0xA0, scaled, scale)
    var right = g.node(0x9A, e)
    for reverse in range(2):
        var plan = g.analyze(left, right) if reverse == 0 else g.analyze(right, left, 0x64)
        assert_true(plan.valid)
        assert_equal(len(plan.invariant), 2)
        assert_equal(len(plan.varying), 1)
        assert_equal(plan.varying[0], d)
        var a = g.immediates[plan.invariant[0]]
        var b = g.immediates[plan.invariant[1]]
        assert_true((a == 7 and b == 23) or (a == 23 and b == 7))

    # Ignoring a negative weight would suppress a true comparison.
    assert_true(Float64(0.5) - 1.0 < Float64(-0.25))
    for cmp in [0x61, 0x62, 0x65, 0x66]:
        assert_false(g.analyze(left, right, cmp).valid)


def test_signs() raises:
    var g = _Graph()
    var x = g.node(0x2B)
    var y = g.node(0x2B)
    var square = g.node(0xA2, x, x)
    var root = g.node(0x9F, y)
    var neg = g.node(0x9A, root)
    var diff = g.node(0xA1, square, neg)
    var plus = g.node(0xA2, neg, neg)
    var minus = g.node(0xA2, neg, square)
    for left in [diff, plus]:
        var static_plan = g.analyze(left, minus)
        assert_true(static_plan.valid)
        assert_equal(len(static_plan.invariant) + len(static_plan.varying), 0)
    # The negation permits a test on an otherwise unknown right operand.
    var neg_y = g.node(0x9A, y)
    var guarded = g.analyze(square, neg_y)
    assert_true(guarded.valid)
    assert_equal(len(guarded.varying), 1)
    assert_equal(guarded.varying[0], y)
    assert_false(g.analyze(square, y).valid)

    var one = g.node(0x44, bits=0x3FF0_0000_0000_0000)
    var neg_zero = g.node(0x44, bits=0x8000_0000_0000_0000)
    var quotient = g.node(0xA3, one, neg_zero)
    var plan = g.analyze(quotient, neg_zero)
    assert_true(plan.valid)
    assert_equal(len(plan.varying), 1)
    assert_equal(plan.varying[0], quotient)
    var neg_inf = g.node(0x44, bits=0xFFF0_0000_0000_0000)
    assert_false(g.analyze(neg_inf, neg_zero).valid)
    var nan = g.node(0x44, bits=0xFFF8_0000_0000_0001)
    assert_true(g.analyze(nan, neg_zero).valid)
    assert_true(g.analyze(neg_zero, nan).valid)


def test_malformed() raises:
    var g = _Graph()
    assert_false(g.analyze(0, 0).valid)
    var x = g.node(0x20)
    var y = g.node(0x99, x)
    assert_false(g.analyze(-1, y).valid)
    assert_false(g.analyze(y, 2).valid)
    var z = g.node(0x9A, y)
    assert_true(g.analyze(y, z).valid)
    g.lhs[y] = y
    assert_false(g.analyze(y, z).valid)
    g.lhs[y] = x
    g.rhs[y] = x
    assert_false(g.analyze(y, z).valid)
    g.rhs[y] = -1
    g.op[y] = 0x10
    assert_false(g.analyze(y, z).valid)
    g.op[y] = 0x99
    _ = g.immediates.pop()
    assert_false(g.analyze(y, z).valid)


def test_rounded_values() raises:
    # Check the guard returned for (x + k * abs(y)) < -abs(y).
    var g = _Graph()
    var x = g.node(0x2B)
    var y = g.node(0x2B)
    var weight = g.node(0x20)
    var magnitude = g.node(0x99, y)
    var scaled = g.node(0xA2, weight, magnitude)
    var sum = g.node(0xA0, x, scaled)
    var neg = g.node(0x9A, magnitude)
    var plan = g.analyze(sum, neg)
    assert_true(plan.valid)
    assert_equal(len(plan.invariant), 1)
    assert_equal(plan.invariant[0], weight)
    assert_equal(len(plan.varying), 1)
    assert_equal(plan.varying[0], x)
    var bits: List[UInt64] = [
        0,
        0x8000_0000_0000_0000,
        1,
        0x8000_0000_0000_0001,
        0x3FF0_0000_0000_0000,
        0xBFF0_0000_0000_0000,
        0x7FEF_FFFF_FFFF_FFFF,
        0x7FF0_0000_0000_0000,
        0xFFF0_0000_0000_0000,
        0x7FF8_0000_0000_0001,
        0x7FF0_0000_0000_0001,
    ]
    var hits = 0
    for i in range(len(bits)):
        var a = f64_from_bits(bits[i])
        for j in range(len(bits)):
            var k = f64_from_bits(bits[j])
            for h in range(len(bits)):
                var b = f64_from_bits(bits[h])
                if a >= 0 and k >= 0:
                    hits += 1
                    assert_false(a + k * abs(b) < -abs(b))
    assert_equal(hits, 396)


def main() raises:
    test_guards()
    test_signs()
    test_malformed()
    test_rounded_values()
    print("ARM64 sign proof tests passed")
