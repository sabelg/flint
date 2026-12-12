"""Apply the engine's support, separation and walkway constraints to prop bounds."""
from std.sys import argv
from flint.core.math import Vec3
from flint.procedural.layout_solver import LayoutEntityProxy, LayoutConstraint, solve_layout


def vector(args: List[String], i: Int) raises -> Vec3:
    return Vec3(Float32(Float64(args[i])), Float32(Float64(args[i+1])), Float32(Float64(args[i+2])))


def main() raises:
    var args = List[String]()
    for value in argv():
        args.append(String(value))
    var proxies = List[LayoutEntityProxy]()
    var constraints = List[LayoutConstraint]()
    var i = 1
    while i < len(args):
        if args[i] == "aisle":
            constraints.append(LayoutConstraint.keep_walkable_corridor(
                vector(args, i+1), vector(args, i+4), Float32(Float64(args[i+7]))
            ))
            i += 8
        else:
            var id = len(proxies)
            var target = Int(args[i])
            proxies.append(LayoutEntityProxy(entity_id=id, position=vector(args,i+1),
                local_half_extents=vector(args,i+4), movable=target >= 0))
            if target >= 0:
                constraints.append(LayoutConstraint.on_top_of(target, id))
                constraints.append(LayoutConstraint.no_overlap(0.0, id))
            i += 7
    var result = solve_layout(proxies,constraints)
    if not result.ok or not result.corridor_clear:
        raise Error("cannot satisfy the requested layout")
    for score in result.scores:
        if not score.satisfied:
            raise Error(score.kind + ": " + score.explanation)
    for t in result.transforms:
        print(t.entity_id, t.position.x, t.position.y, t.position.z)
