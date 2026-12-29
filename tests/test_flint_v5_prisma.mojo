"""Prisma native regressions. Pass --max on a supported GPU for cross-device checks."""
from std.math import abs, isfinite
from std.sys import argv
from std.os import getenv
from flint.assets.image import NativeImage
from flint.prisma.comparison import metrics
from flint.prisma.controls import Controls
from std.testing import assert_equal, assert_true
from flint.core.json import JsonDocument
from flint.core.math import Vec3
from flint.platform.os import read_bytes
from flint.prisma.scene import Scene, document
from flint.prisma.studio import Studio, parse
from flint.prisma.accel import pack_scene
from flint.prisma.exchange import compact, export_glb, glb_json, recover
from flint.prisma.render import render, develop, channel
from flint.prisma.viewer import Orbit, view
from flint.platform.input import InputState
from flint.prisma.particles import mist, impact
from flint.prisma.lab_models import coins, ruby
from flint.prisma.optics import dielectric
from flint.prisma.portrait import Reference, Profile, Section, Root, ribbon
from flint.prisma.geometry import Solid
from flint.prisma.nectar import recipe, flow, nectar
from flint.prisma.lab import Fluid, Sphere, sphere_depth


def source(name: String) raises -> JsonDocument:
    return document(read_bytes("examples/prisma/" + name + ".json"))


def test_authoring() raises:
    var st = Studio(source("espresso"))
    assert_equal(st.scene.solids, 150)
    assert_equal(st.scene.triangles, 55626)
    assert_equal(st.scene.holes, 91)
    assert_equal(len(st.scene.meshes), 88)
    var glb = export_glb(st.scene, st.source)
    var d = glb_json(glb)
    assert_equal(d.array_size(d.object_get(d.root, "materials")), 16)
    var back = recover(glb)
    assert_equal(compact(back, back.root), compact(st.source, st.source.root))
    glb[len(glb) - 1] ^= 1
    var rejected = False
    try:
        _ = recover(glb)
    except:
        rejected = True
    assert_true(rejected)
    var a = st.scene.parts[st.scene.lookup["lever"]].world.q
    st.update(parse('{"time":2.5}'))
    assert_equal(st.mode, "refit")
    assert_true(abs(a.dot(st.scene.parts[st.scene.lookup["lever"]].world.q)) < 0.9999)
    st.update(parse('{"set":{"parts.boiler.material":"enamel"}}'))
    assert_equal(st.mode, "reuse")
    var old = compact(st.source, st.source.root)
    for cmd in [
        '{"set":{"parts.tray.rows":6,"camera.fov":0}}',
        '{"set":{"parts.tower.parent":"tower"}}',
        '{"time":1,"time":2}',
        '{"set":{"camera.eye.7":0}}',
    ]:
        rejected = False
        try:
            st.update(parse(cmd))
        except:
            rejected = True
        assert_true(rejected)
        assert_equal(compact(st.source, st.source.root), old)
        assert_equal(st.scene.holes, 91)
    st.update(parse('{"set":{"parts.tray.rows":6}}'))
    assert_equal(st.mode, "build")
    assert_equal(st.scene.holes, 78)
    var dial = Scene(source("dial"))
    assert_equal(dial.solids, 174)
    assert_equal(dial.triangles, 16828)
    assert_equal(Scene(source("knot")).triangles, 24576)
    assert_equal(Scene(source("takes/morning")).solids, 418)
    assert_equal(Scene(source("takes/studio")).solids, 410)
    assert_equal(Scene(source("takes/macro")).solids, 410)
    print("PASS Studio transactions, motion, scene counts and editable GLB")


def test_bore() raises:
    var s = Scene(source("bracket"))
    ref m = s.meshes[0]
    var vertices = Dict[String, Int]()
    var ids = List[Int]()
    for p in m.points:
        var key = String(p.x) + "," + String(p.y) + "," + String(p.z)
        if key not in vertices:
            vertices[key] = len(vertices)
        ids.append(vertices[key])
    var edges = Dict[Int, Int]()
    var n = len(vertices)
    for j in range(0, len(m.indices), 3):
        for u in range(3):
            var a = ids[m.indices[j + u]]
            var b = ids[m.indices[j + (u + 1) % 3]]
            assert_true(a != b and a * n + b not in edges)
            edges[a * n + b] = 1
    for k in edges:
        assert_true((k % n) * n + k // n in edges)
    assert_equal(n - len(edges) // 2 + len(m.indices) // 3, 0)
    print("PASS nested boolean with one through-hole and paired edges")


def test_lab() raises:
    assert_equal(len(coins().indices), 37620 * 3)
    assert_equal(len(ruby(False).indices), 72268 * 3)
    assert_equal(len(ruby(True).indices), 8448 * 3)
    var drops = impact(1)
    assert_equal(len(drops), 7918)
    var cloudy = mist(drops, 64, 0.018)
    assert_true(cloudy == mist(impact(1, 3, False), 64, 0.018))
    var brightest: Float32 = 0
    for v in cloudy:
        brightest = max(brightest, v)
    assert_true(brightest > 0.1)
    print("PASS Lab 01 mesh counts, water impact and shadowed particle splats")
    assert_equal(len(recipe()), 101)
    assert_equal(len(nectar("fruit").indices), 136956 * 3)
    assert_equal(len(nectar("styles").indices), 26390 * 3)
    assert_equal(len(nectar("down").indices), 147513 * 3)
    assert_equal(len(flow(200, 0.5)), 200)
    var normal = Vec3(0, 1, 0)
    var split = dielectric(-normal, normal, 1, 1.5)
    assert_true(abs(split.reflection - 0.04) < 1e-5)
    assert_equal(dielectric(Vec3(0.8, -0.6, 0), normal, 1.5, 1).reflection, Float32(1))
    var depth = List[Float64](length=100, fill=-1)
    sphere_depth([Sphere(0, 0, 0, 0.25), Sphere(0, 0, -1, 0.25)], depth, 10, 10)
    assert_equal(depth[55], Float64(0.5))
    assert_equal(depth[0], Float64(-1))
    var p = List[Vec3]()
    for i in range(64):
        p.append(Vec3(Float32(i % 4), Float32((i // 4) % 4), Float32(i // 16)) * 0.006)
    var q = p.copy()
    var v = List[Vec3](length=64, fill=Vec3())
    var w = v.copy()
    var cached = Fluid(0.04, True)
    var direct = Fluid(0.04)
    for _ in range(3):
        var a = cached.step(p, v, 0.005, 3)
        var b = direct.step(q, w, 0.005, 3)
        assert_equal(a.before, b.before)
        assert_true(isfinite(a.after))
        for i in range(64):
            assert_equal((p[i] - q[i]).length(), Float32(0))
    var image = List[Vec3]()
    for i in range(121):
        image.append(Vec3(Float32(i % 11) / 10, 0, 0))
    var ref_image = Reference(11, 11, image^)
    assert_true(ref_image.direction(5, 5, Vec3(0.5, -1, 0)).y < -0.999)
    var head = Profile([Section(0, -2, 2, 0, 3), Section(3, -3, 3, 0, 4), Section(6, -2, 2, 0, 3)])
    assert_true(head.attach(0, 3).n.z > 0.999)
    var hair = Solid()
    ribbon(
        hair, [Root(Vec3(), Vec3(0, 0, 1)), Root(normal, normal), Root(normal * 2, Vec3(0, 0, 1))], 0.5, 0.1
    )
    assert_equal(len(hair.indices), 12)
    assert_true(abs((hair.points[5] - hair.points[4]).length() - 0.1) < 1e-5)
    print("PASS dielectric, sphere depth, neighbor overflow, profile and ribbons")


def test_pixels(gpu: Bool) raises:
    var s = Studio(source("espresso"))
    var data = pack_scene(s.scene, s.tree, source("studio"))
    var orbit = Orbit()
    var keys = InputState()
    keys.set_key(262, True)
    assert_true(orbit.update(keys, 512))
    var rotated = orbit.camera(data, s.scene.target)
    var moved = Vec3(rotated[0], rotated[1], rotated[2])
    assert_true((moved - s.scene.eye).length() > 1)
    assert_true(abs((moved - s.scene.target).length() - (s.scene.eye - s.scene.target).length()) < 0.001)
    orbit.controls.change(10, 0.4, 0, 0, 0)
    assert_equal(orbit.controls.zoom, Float32(5))
    assert_true(abs(orbit.controls.x - 0.32) < 0.0001)
    keys.begin_frame()
    keys.set_key(82, True)
    assert_true(orbit.update(keys, 512))
    var reset = orbit.camera(data, s.scene.target)
    for i in range(13):
        assert_equal(reset[i], data[i])
    print("PASS viewer camera orbit, anchored zoom and reset")
    var w = 64
    var spp = 8
    var cpu = render(data, w, spp, False, workers=1)
    var parallel = render(data, w, spp, False, workers=3)
    assert_true(cpu == parallel)
    var exr = develop(cpu, w, spp, 1, False, "exr")
    assert_true(exr == develop(cpu, w, spp, 4, True, "exr"))
    assert_equal(Int(exr[0]), 118)
    var png = develop(cpu, w, spp, data[21], True, "png")
    assert_equal(Int(png[0]), 137)
    print("PASS serial and parallel CPU parity, linear EXR and PNG")
    if gpu:
        var device = render(data, w, spp, True, 3)
        var single = render(data, w, spp, True, 8)
        assert_true(device == single)
        var frame = view(data, s.scene.target, w, spp, 0, True)
        for i in range(len(frame)):
            for j in range(3):
                var c = channel(single[9 * i + j] * data[21] / Float32(spp), True)
                var measured = (frame[i] >> UInt32(16 - 8 * j)) & 255
                assert_true(abs(Int(measured) - Int(c)) <= 1)
        print("PASS progressive MAX viewer vs offline display curve")
        var delta: Float64 = 0
        var sum: Float64 = 0
        for i in range(len(cpu)):
            if i % 9 < 3:
                delta += Float64(abs(cpu[i] - device[i]))
                sum += Float64(abs(cpu[i]))
        assert_true(sum > 0 and delta / sum < 0.01)
        print("PASS MAX batch invariance and CPU relative L1", delta / sum)


def test_web_controls() raises:
    var c = Controls()
    assert_true(not c.event(0, 7, -0.25, 0, 0))
    assert_true(not c.event(0, 8, 0.25, 0, 0))
    assert_true(not c.event(0, 9, 0.5, 0.5, 0))
    assert_true(not c.event(1, 9, 0.5, 0.6, 0))
    assert_true(c.event(1, 8, 0.75, 0, 0))
    assert_equal(c.zoom, Float32(2))
    # The first contact stays over its original point as finger two moves.
    assert_equal(c.x - 0.25 / c.zoom, Float32(-0.25))
    assert_true(not c.event(2, 7, 0, 0, 0))
    assert_true(c.event(1, 8, 0.8, 0, 0))
    assert_true(c.yaw < 0)
    _ = c.event(6, 0, 0, 0, 0)
    assert_true(not c.event(1, 8, 0.1, 0, 0))
    c.change(0.001, 0, 0, 0, 0)
    assert_equal(c.zoom, Float32(0.5))
    _ = c.event(4, 0, 0, 0, 0)
    assert_true(c.zoom == 1 and c.yaw == 0 and c.x == 0 and c.b.id < 0)
    print("PASS touch capture, pinch anchor, release, cancel, zoom limits and reset")


def test_comparison() raises:
    var a = NativeImage()
    a.valid = True
    a.width = 10
    a.height = 10
    a.pixels = List[UInt32](length=100, fill=0)
    var b = a.copy()
    b.pixels[0] = 0x00FFFFFF
    var result = parse(metrics(a, b))
    assert_true(abs(result.number(result.object_get(result.root, "display_rgb_mae_255")) - 2.55) < 0.0001)
    assert_equal(result.number(result.object_get(result.root, "crop_mae_255")), Float64(0))
    b.width = 11
    var rejected = False
    try:
        _ = metrics(a, b)
    except:
        rejected = True
    assert_true(rejected)
    var st = Studio(source("lens"))
    var buffer = pack_scene(st.scene, st.tree, source("grid-photo"))
    assert_true(buffer[36] == 4 and buffer[17] == 0)
    rejected = False
    try:
        _ = pack_scene(st.scene, st.tree, parse('{"backdrop":"grid","floor_radius":100}'))
    except:
        rejected = True
    assert_true(rejected)
    print("PASS reference crop, size rejection and Atelier light settings")


def main() raises:
    test_web_controls()
    test_comparison()
    test_authoring()
    test_bore()
    test_lab()
    var args = argv()
    test_pixels(getenv("FLINT_REQUIRE_GPU", "0") == "1" or (len(args) > 1 and args[1] == "--max"))
