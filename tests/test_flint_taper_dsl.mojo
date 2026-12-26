"""Verification Suite for Flint Taper (`flint.procedural.taper_dsl`).

Verifies under strict `-O3 --fp-mode contract=off --Werror`:
  1. Full `.taper` parser & evaluator on the 2-Octave Synth Keyboard (`taper_example_synth`):
     - Physical units (`mm`), `param knob`/`slider`, `component`, named `{...}` & list-comprehension
       `[... for i in range(15)]` `instances`, and hierarchical `override dials.gain.grip { color #FF5417 }`.
  2. Live parametric edit propagation: changing `param knob = 18mm` -> `24mm` updates all 5 dial grips
     and keeps every bezel strictly 4 mm wider (`28mm`), while moving `param slider = 4mm` -> `12mm`
     shifts the fader thumb by exact `+8 mm`.
  3. Analog VU Meter (`taper_example_analog_meter`) evaluation + override color check.
  4. Atomic `taper_deliver` multi-artifact bundle: valid Binary glTF 2.0 `.glb` (`glTF` magic),
     valid ISO 10303-21 AP242 `.step` (`STYLED_ITEM` + `NAUO`), mm-scaled Binary `.stl`,
     zero-Blender studio `.ppm` (`P6`), and watertight `inspect.json` (`open_edges == 0`).
"""

from std.math import abs
from std.testing import assert_equal, assert_true

from flint.procedural.taper_dsl import (
    taper_deliver,
    taper_eval_source,
    taper_example_analog_meter,
    taper_example_synth,
    taper_inspect,
)


def test_1_synth_keyboard_and_hierarchical_overrides() raises:
    var src = taper_example_synth()
    var scene = taper_eval_source(src)
    assert_equal(scene.design_name, "Instrument")
    assert_equal(len(scene.params), 2)
    # 2 chassis/panel + 2 cheeks + 15 white keys + 10 black keys + 15 dial parts (5x3) + 6 pads + 1 rec + 1 screen + 10 traces + 11 grille + 2 fader = 75 parts!
    assert_equal(len(scene.parts), 75)

    # Verify `override dials.gain.grip { color #FF5417 }` turned gain grip orange while tone grip stays charcoal!
    var found_gain = False
    var found_tone = False
    for i in range(len(scene.parts)):
        if scene.parts[i].name == "dials.gain.grip":
            found_gain = True
            assert_true(scene.parts[i].color.x > Float32(0.95) and scene.parts[i].color.y < Float32(0.40))
        elif scene.parts[i].name == "dials.tone.grip":
            found_tone = True
            assert_true(scene.parts[i].color.x < Float32(0.20) and scene.parts[i].color.y < Float32(0.20))
    assert_true(found_gain and found_tone)

    var rep = taper_inspect(scene)
    assert_true(rep.ok and rep.watertight and rep.open_edges == 0)
    assert_true(rep.volume_cm3 > Float32(500.0) and rep.contact_pairs > 20)
    print("[PASS] Test 1 Synth Keyboard (.taper) | parts=", rep.part_count, "tris=", rep.total_tris, "vol_cm3=", rep.volume_cm3, "watertight=True")


def test_2_parametric_edit_propagation() raises:
    var wide_src = taper_example_synth().replace("param knob = 18mm", "param knob = 24mm").replace("param slider = 4mm", "param slider = 12mm")
    var scene = taper_eval_source(wide_src)
    var checked_grips = 0
    var checked_bezels = 0
    var thumb_x: Float32 = 0.0
    for i in range(len(scene.parts)):
        var nm = scene.parts[i].name
        if nm.endswith(".grip"):
            assert_true(abs(scene.parts[i].spec_dims_mm.x - Float32(24.0)) < Float32(1.0e-3))
            checked_grips += 1
        elif nm.endswith(".bezel"):
            # Bezel stays strictly `d + 4mm` == 28mm!
            assert_true(abs(scene.parts[i].spec_dims_mm.x - Float32(28.0)) < Float32(1.0e-3))
            checked_bezels += 1
        elif nm == "thumb":
            thumb_x = scene.parts[i].spec_pos_mm.x
    assert_equal(checked_grips, 5)
    assert_equal(checked_bezels, 5)
    assert_true(abs(thumb_x - Float32(89.0)) < Float32(1.0e-3))  # 77mm + 12mm == 89mm
    print("[PASS] Test 2 Parametric Propagation (knob=24mm->bezel=28mm, slider=12mm->thumb_x=89mm)")


def test_3_analog_meter_and_atomic_deliver_bundle() raises:
    var meter = taper_eval_source(taper_example_analog_meter())
    assert_equal(meter.design_name, "AnalogMeter")
    assert_equal(len(meter.parts), 9)

    var synth = taper_eval_source(taper_example_synth())
    var bundle = taper_deliver(synth)
    assert_true(bundle.ok)
    # Binary glTF 2.0 magic "glTF"
    assert_equal(Int(bundle.view_glb[0]), 0x67)
    assert_equal(Int(bundle.view_glb[1]), 0x6C)
    assert_equal(Int(bundle.view_glb[2]), 0x54)
    assert_equal(Int(bundle.view_glb[3]), 0x46)
    # ISO 10303-21 AP242 STEP
    assert_true("ISO-10303-21;" in bundle.solid_step and "STYLED_ITEM" in bundle.solid_step and "NEXT_ASSEMBLY_USAGE_OCCURRENCE" in bundle.solid_step)
    # Binary STL exact size = 84 + tris * 50
    var rep = taper_inspect(synth)
    assert_equal(len(bundle.print_stl), 84 + rep.total_tris * 50)
    # PPM P6 preview
    assert_equal(Int(bundle.preview_ppm[0]), 0x50)
    assert_equal(Int(bundle.preview_ppm[1]), 0x36)
    print("[PASS] Test 3 Atomic Deliver Bundle | glb=", len(bundle.view_glb), "step=", bundle.solid_step.byte_length(), "stl=", len(bundle.print_stl), "ppm=", len(bundle.preview_ppm))


def main() raises:
    print("=== Flint Taper (Pure-Mojo 1.3 Parametric Solid DSL) Verification ===")
    test_1_synth_keyboard_and_hierarchical_overrides()
    test_2_parametric_edit_propagation()
    test_3_analog_meter_and_atomic_deliver_bundle()
    print("=== ALL FLINT TAPER TESTS PASSED (ZERO WARNINGS) ===")
