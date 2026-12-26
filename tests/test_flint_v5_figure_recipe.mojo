"""Character recipes: closed parts, outward faces, weights, mirrors, coverage, clips and clear errors."""
from std.math import abs, isfinite
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import write_native_glb
from flint.assets.model import NativeMesh
from flint.platform.os import make_dirs, read_bytes
from flint.procedural.figure_recipe import Figure, build_figure_source
from flint.render.figure_review import FigureView, figure_clip_ground, render_figure_sheet, render_figure_view

comptime BASE = """figure Test
param K = 1.5
color red #cc2211 rough=0.4
joint root - 0 0 0
joint chest root 0 1 0
joint arm.L chest 0.2 1 0
joint hand.L arm.L 0.6 1 0
joint leg.L root 0.1 0.4 0
"""


def _build(rows: String) raises -> Figure:
    return build_figure_source(String(BASE) + rows)


def _volume(mesh: NativeMesh) -> Float64:
    """Positive when faces point outward."""
    var total = Float64(0)
    for t in range(0, len(mesh.indices), 3):
        var p = List[Float64]()
        for k in range(3):
            for c in range(3):
                p.append(Float64(mesh.positions[mesh.indices[t + k] * 3 + c]))
        total += p[0] * (p[4] * p[8] - p[5] * p[7]) - p[1] * (p[3] * p[8] - p[5] * p[6]) + p[2] * (p[3] * p[7] - p[4] * p[6])
    return total / 6


def _find(figure: Figure, name: String) raises -> Int:
    for i in range(len(figure.model.meshes)):
        if figure.model.meshes[i].name == name:
            return i
    raise Error("missing part " + name)


comptime ALL = """body Trunk color=red joints=root,chest
  ring 0 0.10 0.08
  ring 0.5 0.16 0.12 0.10 0.01 2.6
  ring 1.1 0.06
  bumps 0.05 0.5 0.12 0.05 0.02
  paint 0 0.5 0.14 0.05 #0000ff
limb Arm.L joints=arm.L,hand.L mirror
  ring -0.35 0.05
  ring 1 0.03 0.04
shell Open over=Trunk gap=0.01 thick=0.005 from=20 to=340 folds=6 sway=leg
  ring 0.1 0.12 0.10 0.10 0 2 0 0.01
  ring 0.9 0.14
shell Closed thick=0.004
  ring 0.2 0.30
  ring 0.4 0.28
ball Eye.L at=chest pos=0.1,0.1,0 size=0.04,0.03,0.03 turn=0,20,10 mirror
tube Strap joint=chest
  point 0 0.8 0.1 0.01 0.02
  point 0 1.0 0.1 0.02
tube Loop joint=chest closed
  point 0.2 0.9 0 0.01
  point 0 0.9 0.2 0.01
  point -0.2 0.9 0 0.01
  point 0 0.9 -0.2 0.01
hair Hair at=chest joint=chest pos=0,0.1,0 size=0.08 fill=2
  strand 0,0.08,0.01 0,0,0.01 0,-0.2,0.02
  strand 50,0.08,0.01 50,0,0.01 50,-0.2,0.02
  gap
  strand 180,0.08,0.01 180,0,0.01
clip Wave 2
  key 0 arm.L 0 0 0
  key 1 arm.L 0 0 60
  key 2 arm.L 0 0 0
  move 0 root 0 0 0
  move 2 root 0 0.1 0
"""


def test_every_block_is_closed_and_faces_outward() raises:
    var figure = _build(ALL)
    assert_true(figure.report.ok(), figure.report.to_json())
    assert_equal(figure.report.parts, 10)
    for mesh in figure.model.meshes:
        assert_true(_volume(mesh) > 0, mesh.name + " is inside out")


def test_weights_are_complete_and_bend_at_the_joint() raises:
    var figure = _build(ALL)
    for mesh in figure.model.meshes:
        for i in range(mesh.vertex_count()):
            var sum = Float32(0)
            for k in range(4):
                sum += mesh.weights[4 * i + k]
                if mesh.weights[4 * i + k] == 0:
                    assert_equal(Int(mesh.joints[4 * i + k]), 0)
            assert_true(abs(sum - 1) < 1e-4, mesh.name)
    # Joints: root 0, chest 1, arm.L 2, arm.R 3, hand.L 4. The shoulder belongs to the arm, the wrist is shared.
    ref arm = figure.model.meshes[_find(figure, "Arm.L")]
    var shoulder = False
    var wrist = False
    for i in range(arm.vertex_count()):
        if arm.positions[3 * i] < 0.3:
            assert_equal(Int(arm.joints[4 * i]), 2)
            assert_true(arm.weights[4 * i] > 0.99)
            shoulder = True
        for k in range(4):
            if Int(arm.joints[4 * i + k]) == 4 and arm.weights[4 * i + k] > 0.3:
                wrist = True
    assert_true(shoulder and wrist)


def test_mirror_reflects_points_and_joints() raises:
    var figure = _build(ALL)
    ref left = figure.model.meshes[_find(figure, "Arm.L")]
    ref right = figure.model.meshes[_find(figure, "Arm.R")]
    assert_equal(left.vertex_count(), right.vertex_count())
    for i in range(left.vertex_count()):
        assert_equal(left.positions[3 * i], -right.positions[3 * i])
        assert_equal(left.positions[3 * i + 1], right.positions[3 * i + 1])
    assert_equal(figure.model.nodes[3].name, "arm.R")
    assert_equal(figure.model.nodes[3].translation.x, Float32(-0.2))


def test_a_shell_stays_outside_its_body() raises:
    var figure = _build("body Trunk\n  ring 0 0.2\n  ring 1 0.2\nshell Shirt over=Trunk gap=0.02\n  ring 0.2 0.1\n  ring 0.8 0.1\n")
    ref shirt = figure.model.meshes[_find(figure, "Shirt")]
    for i in range(shirt.vertex_count()):
        var x = shirt.positions[3 * i]
        var z = shirt.positions[3 * i + 2]
        assert_true(x * x + z * z >= 0.2199 * 0.2199)
    assert_equal(len(figure.report.notes) > 0, True)


def test_parameters_scale_and_placement() raises:
    var figure = _build("body Box at=chest scale=K cap=0\n  ring 0 0.1 0.1 0.1 0 8\n  ring 0.2 0.1 0.1 0.1 0 8\nbody Base\n  ring 0 0.3\n  ring 1.05 0.1*K\n")
    ref box = figure.model.meshes[0]
    var low = Float32(9)
    var high = Float32(-9)
    for i in range(box.vertex_count()):
        low = min(low, box.positions[3 * i + 1])
        high = max(high, box.positions[3 * i + 1])
    assert_true(abs(low - 1) < 1e-4 and abs(high - 1.3) < 1e-4)


def test_floating_parts_are_reported() raises:
    var figure = _build("body A\n  ring 0 0.1\n  ring 0.5 0.1\nball B pos=1,2,0 size=0.05\n")
    assert_false(figure.report.ok())
    assert_true("B floats" in figure.report.problems[0] or "B floats" in figure.report.to_json())


def test_clips_and_export() raises:
    var figure = _build(ALL)
    assert_equal(len(figure.model.animations), 1)
    assert_equal(len(figure.model.animations[0].channels), 2)
    var ground = figure_clip_ground(figure.model, 0, 4)
    assert_equal(len(ground), 4)
    # The root rises 0.1 m in two seconds, so half way through it is 0.05 m up.
    assert_true(abs((ground[2] - ground[0]) - 0.05) < 0.002)
    _ = make_dirs("build")
    assert_true(write_native_glb("build/test-figure.glb", figure.model))
    var back = load_native_glb("build/test-figure.glb")
    assert_equal(len(back.meshes), len(figure.model.meshes))
    assert_equal(len(back.skins), 1)
    assert_equal(len(back.skins[0].joints), figure.report.joints)
    assert_equal(len(back.animations), 1)


def test_review_pictures() raises:
    var figure = _build(ALL)
    assert_true(len(render_figure_sheet(figure.model)) > 10000)
    var a = render_figure_view(figure.model, FigureView(20), 160, 200, 0, 0)
    var b = render_figure_view(figure.model, FigureView(20), 160, 200, 0, 1)
    assert_true(a != b, "the clip did not change the picture")


def _error(rows: String) -> String:
    try:
        _ = _build(rows)
    except e:
        return String(e)
    return "no error"


def _expect(rows: String, text: String) raises:
    var message = _error(rows)
    assert_true(text in message, "expected '" + text + "' in: " + message)


def test_errors_name_the_line() raises:
    # The base recipe has eight lines.
    _expect("body A\n  ring 0 0.1\n  ring 0 0.2\n", "line 11: rows run upward")
    _expect("body A\n  ring 0 -1\n", "line 10: widths and depths")
    _expect("body A colour=red\n", "line 9: body has no option 'colour'")
    _expect("body A color=green\n  ring 0 1\n  ring 1 1\n", "no color named 'green'")
    _expect("limb A joints=arm.L,foot.L\n  ring 0 1\n  ring 1 1\n", "no joint named 'foot.L'")
    _expect("shell A\n  paint 0 0 0 1 red\n", "a shell takes only")
    _expect("shell A over=Coat\n  ring 0 1\n  ring 1 1\n", "written above this shell")
    _expect("clip A 1\n  key 2 root 0 0 0\n", "line 10: the time is outside the clip")
    _expect("body A\n  ring 0 1\n  ring 1 1\nbody A\n  ring 0 1\n  ring 1 1\n", "two parts are named 'A'")
    _expect("", "no parts")


def test_wren() raises:
    var data = read_bytes("examples/figure/wren.flfig")
    assert_true(len(data) > 0, "run from the repository root")
    var figure = build_figure_source(String(from_utf8_lossy=data))
    assert_true(figure.report.ok(), figure.report.to_json())
    assert_equal(len(figure.report.notes), 0)
    assert_true(abs(figure.report.low.y) < 0.002)
    assert_true(figure.report.high.y > 1.6 and figure.report.high.y < 1.8)
    var walk = figure_clip_ground(figure.model, 1)
    for low in walk:
        assert_true(isfinite(low) and abs(low) < 0.004, "Wren's feet leave the ground")


def main() raises:
    test_every_block_is_closed_and_faces_outward()
    test_weights_are_complete_and_bend_at_the_joint()
    test_mirror_reflects_points_and_joints()
    test_a_shell_stays_outside_its_body()
    test_parameters_scale_and_placement()
    test_floating_parts_are_reported()
    test_clips_and_export()
    test_review_pictures()
    test_errors_name_the_line()
    test_wren()
    print("PASS character recipes: 10 checks")
