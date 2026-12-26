"""Compare vector and reference integration including guarded and tail particles."""
from std.testing import assert_equal
from std.time import perf_counter_ns
from flint.core.math import Vec3
from flint.physics.xpbd import ParticleMesh, ChainCollider

def make_mesh(n: Int) -> ParticleMesh:
    var m = ParticleMesh()
    for i in range(n):
        var x = Float32(i) * 0.017
        _ = m.add_particle(Vec3(x, 3.0 + x, -x), 1.0)
        m.velocity[i] = Vec3(x, -x, 0.5)
        m.accel[i] = Vec3(0.004, x * 0.097, -0.03)
    return m^

def same(a: Vec3, b: Vec3) raises:
    assert_equal(a.x, b.x)
    assert_equal(a.y, b.y)
    assert_equal(a.z, b.z)

def main() raises:
    for n in range(40):
        var a = make_mesh(n)
        var wind = List[Vec3]()
        if n >= 10:
            a.inv_mass[1] = 0
            a.power[6] = 0.2
            a.wind_drag = 0.8
            for _ in range(3):
                wind.append(Vec3(0, 1, 0))
        if n >= 22:
            var nan = Float32(0) / Float32(0)
            a.accel[8].x = nan
            a.velocity[12].y = nan
            a.position[16].z = nan
        var b = a.copy()
        for _ in range(5):
            a._predict_particles(0.013, 9.81, wind)
            b._predict_particles[False](0.013, 9.81, wind)
            for i in range(n):
                same(a.previous[i], b.previous[i])
                same(a.velocity[i], b.velocity[i])
                same(a.position[i], b.position[i])
    print("PASS predictions 0..39, pins, partial wind, targets, nonfinite fields")
    var m = make_mesh(32768)
    var wind = List[Vec3]()
    var copy = m.copy()
    for trial in range(8):
        for k in range(2):
            var vector = (k + trial) % 2 == 0
            var begin = perf_counter_ns()
            for _ in range(100):
                if vector:
                    m._predict_particles(0.008, 9.81, wind)
                else:
                    copy._predict_particles[False](0.008, 9.81, wind)
            print("vector", vector, "ns", perf_counter_ns()-begin)
    for i in range(m.count()):
        same(m.position[i], copy.position[i])
        same(m.velocity[i], copy.velocity[i])
    # Exercise all four mask positions and full-width drag loads.
    for pin in range(4):
        var sample = make_mesh(21)
        var air = List[Vec3]()
        for i in range(21):
            air.append(Vec3(0.13, -0.3, Float32(i)*0.4))
            if i % 4 == pin:
                sample.inv_mass[i] = 0
        sample.wind_drag = 1.3
        var baseline = sample.copy()
        for _ in range(7):
            sample._predict_particles(0.02, 9.81, air)
            baseline._predict_particles[False](0.02, 9.81, air)
        for i in range(21):
            same(sample.velocity[i], baseline.velocity[i])
            same(sample.position[i], baseline.position[i])
    # A permutation of independent links forces scalar projection.
    var links = make_mesh(16)
    var scalar = links.copy()
    var order: Array[Int, 8] = [1, 3, 5, 7, 0, 2, 4, 6]
    for i in range(8):
        links.add_link(i, i+8, 0.0003)
        scalar.add_link(order[i], order[i]+8, 0.0003)
    for _ in range(32):
        links.step(0.008, 2, 9.81, wind, List[ChainCollider]())
        scalar.step(0.008, 2, 9.81, wind, List[ChainCollider]())
        for i in range(16):
            same(links.position[i],scalar.position[i])
            same(links.velocity[i],scalar.velocity[i])
    # Include a substep through the regular solver.
    m.step(0.016, 1, 9.81, wind, List[ChainCollider]())
