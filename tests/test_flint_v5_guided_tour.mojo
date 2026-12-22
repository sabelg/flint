"""Portable guided tours, jump-free camera handoff, reduced motion and safe keyframes."""
from std.math import abs
from std.testing import assert_true, assert_equal
from flint.core.math import Vec3
from flint.core.json import parse_json
from flint.camera.tour_path import TourPath, load_tour
from flint.camera.guided_tour import (
    TourCursor,
    TOUR_DOWN,
    TOUR_MOVE,
    TOUR_UP,
    TOUR_STEP,
    TOUR_SEEK,
    TOUR_PLAY,
    TOUR_TICK,
    TOUR_PAUSE,
    TOUR_SCRUB,
)


def main() raises:
    var fixture = String(
        """{"stops":[
      {"name":"Door","at":0,"eye":[0,2,6],"target":[0,1,0],"fov":56,"hold":1},
      {"name":"Hall","at":3,"eye":[0,2,3],"target":[0,1,0],"fov":40}
    ]}"""
    )
    var source = parse_json(List[UInt8](fixture.as_bytes()))
    var authored = load_tour(source, source.root)
    var cursor = TourCursor()
    _ = authored.update(cursor, TOUR_SEEK, 2)
    var pose = authored.pose(cursor)
    assert_true(pose.stop == 0 and pose.eye.z == 4.5 and pose.target.y == 1)
    assert_true(pose.fov_deg > 48 and pose.fov_deg < 49)
    var slab = List[Float32](length=16, fill=0)
    assert_equal(authored.sample_into(cursor, slab), 0)
    assert_true(slab == authored.sample(cursor))
    for bad in ['"at":3,"at":5', '"at":"5"', '"at":3,"extra":0', '"at":0']:
        var broken = fixture.replace('"at":3', bad)
        var invalid = parse_json(List[UInt8](broken.as_bytes()))
        var rejected = False
        try:
            _ = load_tour(invalid, invalid.root)
        except:
            rejected = True
        assert_true(rejected)
    var route = TourPath()
    route.add("Entrance", 0, Vec3(0, 1, 6), Vec3(0, 1, 0), 60, 1)
    route.add("Lobby", 3, Vec3(4, 1, 4), Vec3(1, 1, 0), 48, 0.5)
    route.add("Roof </script>", 6, Vec3(6, 8, 2), Vec3(1, 0, 1), 70)
    route.validate()
    assert_true(route.web_json().find("</script>").or_else(-1) < 0)
    var c = TourCursor()
    var first = route.sample(c)
    assert_equal(first[2], Float32(6))
    _ = route.update(c, TOUR_SEEK, 0.9)
    assert_true(first == route.sample(c))
    _ = route.update(c, TOUR_SEEK, 2)
    var half = route.sample(c)
    assert_equal(half[0], Float32(2))
    assert_equal(half[2], Float32(5))
    var f = Vec3(half[3], half[4], half[5])
    var r = Vec3(half[6], half[7], half[8])
    var u = Vec3(half[9], half[10], half[11])
    assert_true(abs(f.length() - 1) < 0.00001 and abs(r.dot(u)) < 1e-6 and (r.cross(f) - u).length() < 1e-5)
    _ = route.update(c, TOUR_STEP, 1)
    assert_true(c.seconds == 2 and c.goal == 3)
    _ = route.update(c, TOUR_TICK, 0.016)
    assert_true(c.seconds > 2 and c.seconds < 3)
    _ = route.update(c, TOUR_STEP, 1, reduced=True)
    assert_equal(c.seconds, Float32(6))
    _ = route.update(c, TOUR_STEP, -1, reduced=True)
    assert_equal(c.seconds, Float32(3))
    _ = route.update(c, TOUR_DOWN, 0.2, 0.6, 81)
    _ = route.update(c, TOUR_MOVE, 0.2, 0.35, 82)
    assert_equal(c.seconds, Float32(3))
    _ = route.update(c, TOUR_MOVE, 0.2, 0.35, 81)
    assert_equal(c.seconds, Float32(4.5))
    _ = route.update(c, TOUR_UP, pointer=-1)
    assert_true(not route.update(c, TOUR_MOVE, 0.2, 0.12, 81))
    _ = route.update(c, TOUR_SCRUB, 3, reduced=True)
    assert_equal(c.seconds, route.duration())
    _ = route.update(c, TOUR_PLAY)
    assert_true(c.playing and c.seconds == 0)
    _ = route.update(c, TOUR_TICK, 0.04)
    assert_true(c.seconds > 0)
    _ = route.update(c, TOUR_PAUSE)
    assert_true(not c.playing and not route.update(c, TOUR_TICK, 0.04))
    for invalid in range(5):
        var failed = False
        try:
            var path = TourPath()
            path.add("Entry", 0, Vec3(0, 1, 1), Vec3(), 60, 1)
            path.add(
                String("Entry" if invalid == 0 else "B"),
                Float32(1 if invalid == 1 else 2),
                Vec3(0, 0, Float32(-1 if invalid == 2 else 2)),
                Vec3(),
                Float32(180 if invalid == 3 else 60),
                Float32(1 if invalid == 4 else 0),
            )
            path.validate()
        except:
            failed = True
        assert_true(failed)
    print("PASS guided tour timing, holds, controls, camera basis and invalid routes")
