"""Find sufficient sign tests for skipping a strict, ordered f64 comparison.

The caller supplies a topologically ordered, pure expression DAG. All loads
must be safe, local.get leaves must be invariant for the lifetime of their
guards, and the skipped values must have no other observable uses. Only the
comparison can be replaced. Its surrounding control and fuel charges remain.
"""


struct SignGuard(Movable):
    """A valid plan proves the comparison false if all listed nodes are >= 0.

    Both lists contain graph node IDs. Test invariant local.get values once
    per loop invocation and varying expressions in every active lane. Evaluate
    guarded expressions in their original grouping. On a miss use the full DAG.
    """

    var valid: Bool
    var invariant: List[Int]
    var varying: List[Int]

    def __init__(out self):
        self.valid = False
        self.invariant = List[Int]()
        self.varying = List[Int]()


# Each property allows NaN. All operations used in the proof propagate NaN,
# and either unordered operand makes a strict ordered comparison false.
# Both signed zeroes satisfy both properties.
comptime _NONNEG = 1
comptime _NONPOS = 2


def _negate(signs: Int) -> Int:
    return ((signs & _NONNEG) << 1) | ((signs & _NONPOS) >> 1)


def _constant(bits: UInt64) -> Int:
    var magnitude = bits & 0x7FFF_FFFF_FFFF_FFFF
    if magnitude == 0 or magnitude > 0x7FF0_0000_0000_0000:
        return _NONNEG | _NONPOS
    return _NONNEG if (bits >> 63) == 0 else _NONPOS


def sign_guard(
    op: List[Int],
    lhs: List[Int],
    rhs: List[Int],
    immediates: List[UInt64],
    compare: Int,
    left: Int,
    right: Int,
) -> SignGuard:
    """Analyze f64.lt or f64.gt. Unused links must be -1.

    immediates are local indices or f64 bit patterns. Loads are opaque varying
    leaves. A valid plan with empty lists is unconditional. The caller chooses
    profitability and rejects plans it cannot lower without observable effects.
    """
    var n = len(op)
    if (
        n == 0
        or n > 256
        or len(lhs) != n
        or len(rhs) != n
        or len(immediates) != n
        or left < 0
        or left >= n
        or right < 0
        or right >= n
        or (compare != 0x63 and compare != 0x64)
    ):
        return SignGuard()

    # Forward pass: what would be true if every invariant were nonnegative?
    # Do not infer a quotient sign from these facts. A denominator of -0.0
    # satisfies both sign tests but can turn a positive numerator into -inf.
    var facts = List[Int](length=n, fill=0)
    for i in range(n):
        var code = op[i]
        var a = lhs[i]
        var b = rhs[i]
        if code == 0x20 or code == 0x2B or code == 0x44:
            if a != -1 or b != -1:
                return SignGuard()
            if code == 0x20:
                facts[i] = _NONNEG
            elif code == 0x44:
                facts[i] = _constant(immediates[i])
        elif code == 0x99 or code == 0x9A or code == 0x9F:
            if a < 0 or a >= i or b != -1:
                return SignGuard()
            # abs and sqrt produce nonnegative numbers or NaN.
            facts[i] = _negate(facts[a]) if code == 0x9A else _NONNEG
        elif code >= 0xA0 and code <= 0xA3:
            if a < 0 or a >= i or b < 0 or b >= i:
                return SignGuard()
            if code == 0xA0:
                facts[i] = facts[a] & facts[b]
            elif code == 0xA1:
                facts[i] = facts[a] & _negate(facts[b])
            elif code == 0xA2:
                if a == b or (facts[a] & facts[b]) != 0:
                    facts[i] |= _NONNEG
                if (facts[a] & _negate(facts[b])) != 0:
                    facts[i] |= _NONPOS
        else:
            return SignGuard()

    # To disprove x < y we need x >= 0 and y <= 0, or an unordered
    # operand. Trace only facts used by this proof back to actual guards.
    var plan = SignGuard()
    var need = List[Int](length=n, fill=0)
    need[left] = _NONNEG if compare == 0x63 else _NONPOS
    need[right] |= _NONPOS if compare == 0x63 else _NONNEG
    for i in range(n - 1, -1, -1):
        if need[i] == 0:
            continue
        var code = op[i]
        var a = lhs[i]
        var b = rhs[i]
        for goal in range(1, 3):
            if (need[i] & goal) == 0:
                continue
            var proven = (facts[i] & goal) != 0
            if code == 0x44 or code == 0x99 or code == 0x9F:
                if not proven:
                    return SignGuard()
                continue
            if code == 0x20 and proven:
                var seen = False
                for j in range(len(plan.invariant)):
                    if immediates[plan.invariant[j]] == immediates[i]:
                        seen = True
                        break
                if not seen:
                    plan.invariant.append(i)
                continue
            if code == 0x9A and (proven or goal == _NONPOS):
                need[a] |= _negate(goal)
                continue
            if code == 0xA0 or code == 0xA1:
                var other = goal if code == 0xA0 else _negate(goal)
                # If neither child has a sign proof, guard the exact sum
                # instead of imposing stronger tests on its individual terms.
                if (facts[a] & goal) != 0 or (facts[b] & other) != 0:
                    need[a] |= goal
                    need[b] |= other
                    continue
            if code == 0xA2 and proven:
                if a == b and goal == _NONNEG:
                    continue
                var choices = facts[b] if goal == _NONNEG else _negate(facts[b])
                var first = _NONNEG if (facts[a] & choices & _NONNEG) != 0 else _NONPOS
                need[a] |= first
                need[b] |= first if goal == _NONNEG else _negate(first)
                continue
            # The interface can express nonnegative tests only. Fail closed
            # when a nonpositive fact would require a new kind of guard.
            if goal != _NONNEG:
                return SignGuard()
            plan.varying.append(i)
    plan.valid = True
    return plan^
