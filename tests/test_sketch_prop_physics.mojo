"""Native collision and carry behavior used by playable sketches."""
from std.testing import assert_equal, assert_true
from flint.core.math import Vec3
from flint.sketch.prop_physics import PropBody, BALL


def test_sketch_prop_physics() raises:
    var half = Vec3(.25, .5, .25)
    var floor_normal = Vec3(0, 1, 0)
    var gravity = Vec3(0, -10, 0)
    var body = PropBody(Vec3(0, 2, 0), half, 2, .5)
    var first_impact = Float32(0)
    for _ in range(360):
        body.advance(Float32(1) / 120, gravity)
        if body.plane(Vec3(), floor_normal, 17) and first_impact == 0:
            first_impact = body.impact
            assert_true(body.velocity.y > 0)
        assert_true(body.center.y >= half.y - .00001)
    assert_true(first_impact > 10)
    assert_equal(body.contact, 17)
    assert_true(abs(body.center.y - half.y) < .00001 and abs(body.velocity.y) < .00001)

    # The slope lifts an upright box by its projected half extents. Restitution
    # changes only its normal speed, and leaves travel along the slope intact.
    var normal = Vec3(.6, .8, 0)
    var tangent = Vec3(.8, -.6, 0)
    var slope = PropBody(normal * .4, half, 2, .5)
    slope.velocity = normal * -4 + tangent * 2
    assert_true(slope.plane(Vec3(), normal, 4))
    assert_true(abs(slope.center.dot(normal) - .55) < .00001)
    assert_true(abs(slope.velocity.dot(normal) - 2) < .00001)
    assert_true(abs(slope.velocity.dot(tangent) - 2) < .00001)
    assert_equal(slope.contact, 4)
    assert_true(abs(slope.impact - 8) < .00001)

    # A thrown prop rebounds off a stationary boulder, with momentum scaled by mass.
    var prop = PropBody(Vec3(.6, 0, 0), half, 2, .5)
    prop.apply_impulse(Vec3(-8, 0, 0))
    assert_equal(prop.velocity.x, Float32(-4))
    assert_true(prop.sphere(Vec3(), .5, 23))
    assert_true(abs(prop.center.x - .75) < .00001)
    assert_true(abs(prop.velocity.x - 2) < .00001)
    assert_equal(prop.contact, 23)
    assert_equal(prop.impact, Float32(8))
    assert_true(not prop.sphere(Vec3(5, 0, 0), .5, 24))

    # Restitution uses closing speed relative to the moving collider. A
    # glancing push preserves tangent velocity, and separation adds no impulse.
    var pushed = PropBody(Vec3(.6, 0, 0), half, 2, .5)
    pushed.velocity = Vec3(1, 0, 3)
    assert_true(pushed.sphere(Vec3(), .5, 24, Vec3(5, 0, -2)))
    assert_true(abs(pushed.velocity.x - 7) < .00001)
    assert_equal(pushed.velocity.z, Float32(3))
    assert_equal(pushed.contact, 24)
    assert_true(abs(pushed.impact - 8) < .00001)
    assert_true(pushed.sphere(Vec3(.01, 0, 0), .5, 25, Vec3(5, 0, -2)))
    assert_true(abs(pushed.velocity.x - 7) < .00001)
    assert_equal(pushed.contact, 24)

    # Equal-mass elastic contacts exchange velocities. A heavier target gets
    # a smaller share and the two momenta sum to the original after contact.
    var extent=Vec3(.25,.25,.25)
    for kind_a in range(2):
        for kind_b in range(2):
            for target_mass in [Float32(2),Float32(6)]:
                var a=PropBody(Vec3(0,2,0),extent,2,1)
                var b=PropBody(Vec3(.45,2,0),extent,target_mass,1)
                a.preset=kind_a
                b.preset=kind_b
                a.velocity=Vec3(4,0,0)
                var reverse_a=a.copy()
                var reverse_b=b.copy()
                assert_true(a.collide(b,27,28) and reverse_b.collide(reverse_a,28,27))
                var expected=Float32(16)/(2+target_mass)
                assert_true(abs(b.velocity.x-expected)<.001)
                assert_true(abs(2*a.velocity.x+target_mass*b.velocity.x-8)<.001)
                assert_true((reverse_a.velocity-a.velocity).length()<.001)
                assert_true((reverse_b.center-b.center).length()<.001)
                assert_equal(a.contact,28)
                assert_equal(b.contact,27)
                assert_true(b.center.x-a.center.x>=.4999)

    var anchor = Vec3(1, 2, 3)
    prop.attach(anchor)
    prop.apply_impulse(Vec3(9, 8, 7))
    prop.advance(.5, gravity)
    assert_true(not prop.plane(anchor, floor_normal, 9))
    assert_true(not prop.sphere(anchor, .5, 9))
    assert_true(prop.carried and (prop.center - anchor).length_squared() == 0)
    assert_equal(prop.velocity.length_squared(), Float32(0))
    assert_equal(prop.contact, -1)
    assert_equal(prop.impact, Float32(0))
    var restored = PropBody.restore(prop.words())
    assert_true(restored.carried)
    restored.release(Vec3(4, 8, 0))
    assert_true(not restored.carried)
    restored.advance(.5, gravity)
    assert_true((restored.center - Vec3(2, 2.75, 3)).length_squared() < .00001)
    assert_true((restored.velocity - Vec3(2, -1, 0)).length_squared() < .00001)


def main() raises:
    test_sketch_prop_physics()
    print("Passed prop floor, slope, sphere collision, impulse, carry and throw checks.")
